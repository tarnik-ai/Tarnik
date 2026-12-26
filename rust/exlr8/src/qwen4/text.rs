//! One unpadded Qwen4-35B-A3B sequence, using local v3-32g files.
use super::{attention::Attention, check_layer, gdn::Delta, hyper, ple::Ple, DenseLayer, Vocab};
use crate::{invalid, DenseShard, ExpertFiles, Manifest};
use std::{fs::File, io::Result, path::Path};

pub const VOCAB: usize = 248_320;
pub const MAX_CONTEXT: usize = 1 << 20;
const SET: &str = "f9b974b08b73ed36a45ae21c38b8aac67e6ae2448dd8740d1144eac30fa506d1";

enum Mixer {
    Linear(Delta),
    Full(Box<Attention>),
}

impl Mixer {
    fn new(layer: u32) -> Self {
        if layer % 4 == 3 {
            Self::Full(Box::default())
        } else {
            Self::Linear(Delta::default())
        }
    }
}

/// Slow, deterministic CPU text reference. The caller verifies the release
/// hashes before opening and keeps the files unchanged while the model is live.
pub struct Qwen4 {
    manifest: Manifest,
    vocab: Vocab,
    dense: DenseShard<File>,
    ple: Ple,
    layers: Vec<(Mixer, ExpertFiles)>,
    position: usize,
}

impl Qwen4 {
    /// Open the v3-32g override, BF16 PLE and all selected expert files.
    /// Projection payloads are checked as they are read.
    pub fn open(root: &Path, manifest: Manifest) -> Result<Self> {
        if manifest.qwen_dense != Some("v3-healed-32g")
            || !manifest.qwen_ple_bf16
            || manifest.set_id() != SET
            || !manifest.layers().eq(0..40)
        {
            return Err(invalid("expected Qwen4 v3-32g with 40 layers and BF16 PLE"));
        }
        let vocab = Vocab::open(root, &manifest)?;
        let path = root.join("dense/v3-healed-32g/exlr8-dense.safetensors");
        let mut dense = DenseShard::open_qwen4(File::open(path)?, "v3-healed-32g")?;
        let ple = Ple::open(root, &mut dense)?;
        let dir = root.join("experts");
        let mut layers = Vec::with_capacity(40);
        for id in manifest.layers() {
            check_layer(&manifest, id)?;
            layers.push((Mixer::new(id), manifest.open_experts(&dir, id)?));
        }
        Ok(Self {
            manifest,
            vocab,
            dense,
            ple,
            layers,
            position: 0,
        })
    }

    /// Discard the prefix, keeping the same model files open.
    pub fn reset(&mut self) {
        self.position = 0;
        self.ple.reset();
        for (id, (mixer, _)) in self.layers.iter_mut().enumerate() {
            *mixer = Mixer::new(id as u32);
        }
    }

    /// Advance one position and return all next-token logits in vocabulary order.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.prefill(&[token])
    }

    /// Append a nonempty sequence, computing the vocabulary head only at its end.
    /// Any error clears the full prefix. Retry with the entire sequence.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let result = self.append(ids);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn append(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty()
            || ids.len() > MAX_CONTEXT - self.position
            || ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err(invalid(
                "empty input, context limit or token outside the Qwen4 vocabulary",
            ));
        }
        let mut streams = Vec::new();
        for &token in ids {
            streams = self.vocab.embedding(token)?.repeat(4);
            for (id, (mixer, files)) in self.layers.iter_mut().enumerate() {
                let layer = id as u32;
                if layer == 1 {
                    self.ple.step(&mut self.dense, token, &mut streams)?;
                }
                let (x, gains) = hyper::mix(&mut self.dense, &streams, Some((layer, "attn")))?;
                let attention = match mixer {
                    Mixer::Linear(m) => m.step(&mut self.dense, layer, &x)?,
                    Mixer::Full(m) => m.step(&mut self.dense, layer, &x)?,
                };
                hyper::inject(&mut streams, gains, &attention)?;

                let (x, gains) = hyper::mix(&mut self.dense, &streams, Some((layer, "mlp")))?;
                let mlp = DenseLayer::load(&mut self.dense, &self.manifest, layer)?;
                let y = mlp.mix(&mut files.index, &mut files.codes, &x)?;
                hyper::inject(&mut streams, gains, &y)?;
            }
            self.position += 1;
        }
        let (x, _) = hyper::mix(&mut self.dense, &streams, None)?;
        self.vocab.logits(&x)
    }
}
