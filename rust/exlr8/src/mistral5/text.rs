//! CPU-only text reference. Layer weights are streamed from local files.
//! Uses stored BF16 values without runtime FP8 quantization.
use super::{
    attention::{DIM, HEADS, INDEX_DIM, INDEX_HEADS},
    ffn::{squared_relu, HIDDEN, LATENT},
    gdp,
    residual::DENSE,
    Connection, FfnInputs, GdpState, Layout, MqaCache, MqaWeights, Readout, Sublayer, EXPERTS,
};
use crate::{invalid, DenseShard, ExpertFiles, Manifest};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Result, Seek};
use std::path::Path;

pub const VOCAB: usize = 262144;
pub const MAX_CONTEXT: usize = 1 << 20;
type Dense = DenseShard<File>;

struct ReadWeights {
    logits: [f32; 3],
    gain: Vec<f32>,
}

fn three(dense: &mut Dense, name: &str) -> Result<[f32; 3]> {
    dense
        .read_f32(name, &[3])?
        .try_into()
        .map_err(|_| invalid("expected three residual streams"))
}

impl ReadWeights {
    fn load(dense: &mut Dense, name: &str, norm: &str) -> Result<Self> {
        Ok(Self {
            logits: three(dense, name)?,
            gain: dense.read_f32(norm, &[HIDDEN])?,
        })
    }

    fn readout(&self) -> Readout<'_> {
        Readout {
            logits: self.logits,
            gain: &self.gain,
        }
    }
}

struct Link {
    sublayer: Sublayer,
    read: ReadWeights,
    write_logits: [f32; 3],
    retention_logits: [f32; 3],
    shortcut: Option<ReadWeights>,
}

impl Link {
    fn load(d: &mut Dense, sublayer: Sublayer) -> Result<Self> {
        let (layer, role) = match sublayer {
            Sublayer::Gdp(id) | Sublayer::SparseMqa(id) => (id, "attention"),
            Sublayer::Routed(id) | Sublayer::Dense(id) => (id, "ffn"),
        };
        let prefix = format!("layers.{layer}.{role}");
        let shortcut = if matches!(sublayer, Sublayer::Routed(_)) {
            Some(ReadWeights::load(
                d,
                &format!("layers.{layer}.shortcut_moe_reader.read_logit"),
                &format!("layers.{layer}.shortcut_moe_pre_norm.weight"),
            )?)
        } else {
            None
        };
        Ok(Self {
            sublayer,
            read: ReadWeights::load(
                d,
                &format!("{prefix}_connection.reader.read_logit"),
                &format!("{prefix}_norm.weight"),
            )?,
            write_logits: three(d, &format!("{prefix}_connection.writer.write_logit"))?,
            retention_logits: three(
                d,
                &format!("{prefix}_connection.writer.discount.retention_logit"),
            )?,
            shortcut,
        })
    }

    fn connection(&self) -> Connection<'_> {
        Connection {
            sublayer: self.sublayer,
            read: self.read.readout(),
            write_logits: self.write_logits,
            retention_logits: self.retention_logits,
            shortcut: self.shortcut.as_ref().map(ReadWeights::readout),
        }
    }
}

// The published matrices store output rows. The reference math takes x W.
struct Weights<'a>(&'a mut Dense, u32);

impl Weights<'_> {
    fn matrix(&mut self, name: &str, out: usize, input: usize) -> Result<Vec<f32>> {
        self.0
            .read_transposed_f32(&format!("layers.{}.{name}.weight", self.1), [out, input])
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.0
            .read_f32(&format!("layers.{}.{name}", self.1), &[len])
    }

    fn taps(&mut self, letter: &str, channels: usize) -> Result<Vec<f32>> {
        self.0.read_f32(
            &format!("layers.{}.attention.{letter}_conv1d.weight", self.1),
            &[channels, 4],
        )
    }

    fn project(&mut self, name: &str, x: &[f32], out: usize) -> Result<Vec<f32>> {
        self.0
            .project(&format!("layers.{}.{name}.weight", self.1), x, out, 0.0)
    }

    fn gdp(&mut self, state: &mut GdpState, x: &[f32]) -> Result<Vec<f32>> {
        let heads = gdp::mix_heads(
            state,
            [
                self.project("attention.wq", x, gdp::Q)?,
                self.project("attention.wk", x, gdp::K)?,
                self.project("attention.wv", x, gdp::V)?,
            ],
            [
                self.taps("q", gdp::Q)?.as_chunks::<4>().0,
                self.taps("k", gdp::K)?.as_chunks::<4>().0,
                self.taps("v", gdp::V)?.as_chunks::<4>().0,
            ],
            [
                self.project("attention.wo_gate", x, gdp::O)?,
                self.project("attention.w_beta", x, gdp::HEADS * 3)?,
                self.project("attention.w_decay", x, gdp::HEADS)?,
            ],
            [
                &self.vector("attention.decay.A_log", gdp::HEADS)?,
                &self.vector("attention.decay.dt_bias", gdp::HEADS)?,
                &self.vector("attention.o_norm.weight", gdp::O)?,
            ],
        )?;
        self.project("attention.wo", &heads, HIDDEN)
    }

    fn mqa(&mut self, state: &mut MqaCache, position: usize, x: &[f32]) -> Result<Vec<f32>> {
        state.step(
            position,
            x,
            MqaWeights {
                wq: &self.matrix("attention.wq", HEADS * DIM, HIDDEN)?,
                wk: &self.matrix("attention.wk", DIM, HIDDEN)?,
                wv: &self.matrix("attention.wv", DIM, HIDDEN)?,
                wo: &self.matrix("attention.wo", HIDDEN, HEADS * DIM)?,
                index_wq: &self.matrix(
                    "attention.indexer.wq_b",
                    INDEX_HEADS * INDEX_DIM,
                    HIDDEN,
                )?,
                index_wk: &self.matrix("attention.indexer.wk", INDEX_DIM, HIDDEN)?,
                weights_proj: &self.matrix(
                    "attention.indexer.weights_proj",
                    INDEX_HEADS,
                    HIDDEN,
                )?,
                q_gain: &self.vector("attention.indexer.q_input_norm.weight", HIDDEN)?,
                q_bias: &self.vector("attention.indexer.q_input_norm.bias", HIDDEN)?,
                k_gain: &self.vector("attention.indexer.k_norm.weight", INDEX_DIM)?,
                k_bias: &self.vector("attention.indexer.k_norm.bias", INDEX_DIM)?,
            },
        )
    }
}

// Iterator::sum on the original vocabulary rows starts at -0.0. Keep the
// sign bit when every product is negative zero, including in logits hashes.
fn logits<R: Read + Seek>(vocab: &mut DenseShard<R>, x: &[f32], rows: usize) -> Result<Vec<f32>> {
    vocab.project("output.weight", x, rows, -0.0)
}

#[derive(Default)]
struct Prefix {
    position: usize,
    gdp: BTreeMap<u32, GdpState>,
    mqa: BTreeMap<u32, MqaCache>,
}

/// A single-sequence, non-speculative Mistral 5 Nano CPU reference.
/// Keeps file descriptors and context state, rereading projections per token.
pub struct Nano {
    layout: Layout,
    manifest: Manifest,
    dense: Dense,
    vocab: Dense,
    links: Vec<Link>,
    readout: ReadWeights,
    experts: BTreeMap<u32, ExpertFiles>,
    prefix: Prefix,
}

impl Nano {
    /// Open verified local files under dense/ and experts/. The caller checks
    /// the release hashes. Only selected units are checksum-verified on use.
    pub fn open(root: &Path, layout: Layout, manifest: Manifest) -> Result<Self> {
        layout.check_experts(&manifest)?;
        let open = |kind: &str| {
            DenseShard::open(File::open(
                root.join(format!("dense/exlr8-{kind}.safetensors")),
            )?)
        };
        let mut dense = open("dense")?;
        let mut vocab = open("vocab")?;
        let readout = ReadWeights::load(
            &mut vocab,
            "wide_residual_readout.read_logit",
            "norm.weight",
        )?;
        let links = layout
            .sublayers()
            .iter()
            .map(|&layer| Link::load(&mut dense, layer))
            .collect::<Result<_>>()?;
        let dir = root.join("experts");
        let mut experts = BTreeMap::new();
        for &id in layout.routed_layers() {
            experts.insert(id, manifest.open_experts(&dir, id)?);
        }
        Ok(Self {
            layout,
            manifest,
            dense,
            vocab,
            links,
            readout,
            experts,
            prefix: Prefix::default(),
        })
    }

    /// Start a new sequence without reopening the checkpoint.
    pub fn reset(&mut self) {
        self.prefix = Prefix::default();
    }

    /// Advance one token and return the next token logits in vocabulary order.
    pub fn step(&mut self, id: u32) -> Result<Vec<f32>> {
        self.prefill(&[id])
    }

    /// Append tokens and compute logits only for the final row. A failed call
    /// clears the whole prefix, so a retry must supply the complete sequence.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let result = self.append(ids);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn append(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty()
            || ids.len() > MAX_CONTEXT - self.prefix.position
            || ids.iter().any(|&t| t as usize >= VOCAB)
        {
            return Err(invalid(
                "empty input, context limit or token outside the Nano vocabulary",
            ));
        }
        let connections: Vec<_> = self.links.iter().map(Link::connection).collect();
        let mut last = Vec::new();
        for &id in ids {
            let pos = self.prefix.position;
            let row = id as usize;
            let embedding =
                self.vocab
                    .read_rows_f32("tok_embeddings.weight", [VOCAB, HIDDEN], row..row + 1)?;
            last = self.layout.wide_row(
                &embedding,
                &connections,
                self.readout.readout(),
                |sub, x, shortcut| match sub {
                    Sublayer::Gdp(id) => {
                        Weights(&mut self.dense, id).gdp(self.prefix.gdp.entry(id).or_default(), x)
                    }
                    Sublayer::SparseMqa(id) => Weights(&mut self.dense, id).mqa(
                        self.prefix.mqa.entry(id).or_default(),
                        pos,
                        x,
                    ),
                    Sublayer::Dense(id) => {
                        let mut w = Weights(&mut self.dense, id);
                        let mut y = w.project("ffn.ffn.w1", x, DENSE)?;
                        for a in &mut y {
                            *a = squared_relu(*a);
                        }
                        w.project("ffn.ffn.w2", &y, HIDDEN)
                    }
                    Sublayer::Routed(id) => {
                        let mut w = Weights(&mut self.dense, id);
                        let files = self
                            .experts
                            .get_mut(&id)
                            .ok_or_else(|| invalid("missing expert files"))?;
                        self.layout.exlr8_ffn(
                            &self.manifest,
                            id,
                            &mut files.index,
                            &mut files.codes,
                            FfnInputs {
                                hidden: x,
                                shortcut: shortcut.ok_or_else(|| invalid("missing shortcut"))?,
                                router: &w.matrix("gate", EXPERTS, HIDDEN)?,
                                score_bias: &w.vector("router_biases", EXPERTS)?,
                                down_proj: &w.matrix("routed_expert_down_proj", LATENT, HIDDEN)?,
                                routed_norm: &w.vector("routed_expert_norm.weight", LATENT)?,
                                up_proj: &w.matrix("routed_expert_up_proj", HIDDEN, LATENT)?,
                            },
                        )
                    }
                },
            )?;
            self.prefix.position += 1;
        }
        logits(&mut self.vocab, &last, VOCAB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn vocabulary_head_keeps_row_order_across_batches() -> Result<()> {
        // Three BF16 values per row cross the 128 KiB batch boundary.
        let n = 22_001;
        let header = serde_json::json!({
            "__metadata__":{"format":"exlr8-v4","contents":"vocab"},
            "output.weight":{"dtype":"BF16","shape":[n,3],"data_offsets":[0,n*6]}
        });
        let mut bytes = 65528u64.to_le_bytes().to_vec();
        serde_json::to_writer(&mut bytes, &header)?;
        bytes.resize(65536, b' ');
        for i in 0..n {
            for x in [(i % 37) as f32, (i % 127) as f32, -1.] {
                bytes.extend_from_slice(&x.to_le_bytes()[2..]);
            }
        }
        let mut vocab = DenseShard::open(Cursor::new(bytes))?;
        let y = logits(&mut vocab, &[-1., 2., 4.], n)?;
        assert_eq!(y.len(), n);
        for (i, a) in y.iter().enumerate() {
            assert_eq!(*a, 2. * (i % 127) as f32 - (i % 37) as f32 - 4.);
        }
        // The first row is [0, 0, -1]. Its products here are all negative zero.
        let y = logits(&mut vocab, &[-1., -1., 0.], n)?;
        assert_eq!(y[0].to_bits(), (-0.0f32).to_bits());
        Ok(())
    }

    #[test]
    fn stored_f32_rows_preserve_input_order_and_reject_nonfinite_results() -> Result<()> {
        let header = serde_json::json!({
            "__metadata__":{"format":"exlr8-v4","contents":"dense"},
            "w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}
        });
        let mut bytes = 65528u64.to_le_bytes().to_vec();
        serde_json::to_writer(&mut bytes, &header)?;
        bytes.resize(65536, b' ');
        for v in [1e9f32, 1., -1e9, 1., 3., -2.] {
            bytes.extend(v.to_le_bytes());
        }
        let mut shard = DenseShard::open(Cursor::new(&bytes))?;
        assert_eq!(shard.project("w", &[1.; 3], 2, 0.)?, [1., 2.]);
        assert!(shard.project("w", &[1.; 2], 3, 0.).is_err());
        assert!(shard.project("w", &[f32::MAX, 0., 0.], 2, 0.).is_err());
        bytes[65556..].copy_from_slice(&f32::NAN.to_le_bytes());
        let mut bad = DenseShard::open(Cursor::new(bytes))?;
        let err = bad.project("w", &[1., 1., 0.], 2, 0.).unwrap_err();
        assert!(err.to_string().contains("nonfinite tensor value"));
        Ok(())
    }
}
