//! Incremental BF16 per-layer embedding for Qwen4 v3-32g, before layer 1 attention.
use super::{rms, sigmoid};
use crate::{invalid, DenseShard};
use std::fs::File;
use std::io::Result;
use std::path::Path;

const PREFIX: &str = "model.language_model.layers.1.ple.";
const EOS: i64 = 248_044;
const VOCAB: u32 = 248_320;
const ROWS: usize = 1_250_028;
const WIDTH: usize = 2048;
const CHANNELS: usize = 4 * WIDTH;

fn stream_gate(score: f32) -> f32 {
    // The public model uses sign(0) = 0, even with the magnitude clamp.
    if score == 0. {
        0.5
    } else {
        sigmoid(score.abs().max(1e-6).sqrt().copysign(score))
    }
}

pub(super) struct Ple {
    tables: Vec<DenseShard<File>>,
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    taps: Vec<f32>,
    previous: [i64; 2],
    history: [Vec<f32>; 9],
}

impl Ple {
    pub(super) fn open(root: &Path, dense: &mut DenseShard<File>) -> Result<Self> {
        let mut ids = |tag: &str, n| dense.read_i64(&format!("{PREFIX}ple_embedding.{tag}"), n);
        let multipliers = ids("layer_multipliers", 3)?;
        let offsets = ids("ngram_heads_offsets", 16)?;
        let sizes = ids("ngram_heads_vocab_sizes", 16)?;
        if multipliers
            .iter()
            .any(|m| m.checked_mul(i64::from(VOCAB - 1)).is_none())
            || offsets
                .iter()
                .zip(&sizes)
                .any(|(&off, &size)| size <= 0 || off < 0 || off > (128 * ROWS) as i64 - size)
        {
            return Err(invalid("invalid Qwen4 PLE hash ranges"));
        }
        let mut weight =
            |tag: &str, shape: &[usize]| dense.read_f32(&format!("{PREFIX}{tag}.weight"), shape);
        let mut tables = Vec::with_capacity(12);
        for file in 0..12 {
            let path = root.join(format!("ple/bf16/exlr8-ple-{file:03}.safetensors"));
            tables.push(DenseShard::open_qwen4_ple(File::open(path)?, file)?);
        }
        Ok(Self {
            norm_key: weight("norm_key", &[CHANNELS])?,
            norm_query: weight("norm_query", &[CHANNELS])?,
            norm_conv: weight("norm_conv", &[CHANNELS])?,
            taps: weight("conv1d", &[CHANNELS, 1, 4])?,
            tables,
            multipliers,
            offsets,
            sizes,
            previous: [EOS; 2],
            history: std::array::from_fn(|_| vec![0.; CHANNELS]),
        })
    }

    pub(super) fn reset(&mut self) {
        self.previous = [EOS; 2];
        for row in &mut self.history {
            row.fill(0.);
        }
    }

    fn embedding(&mut self, token: i64) -> Result<Vec<f32>> {
        let mut mixed = (token * self.multipliers[0]) ^ (self.previous[1] * self.multipliers[1]);
        let mut x = Vec::with_capacity(WIDTH);
        for h in 0..16 {
            if h == 8 {
                mixed ^= self.previous[0] * self.multipliers[2];
            }
            let index = (self.offsets[h] + mixed.rem_euclid(self.sizes[h])) as usize;
            let shard = index / ROWS;
            let local = index % ROWS;
            // The first eight files carry eleven logical shards each, the last four ten.
            let file = if shard < 88 {
                shard / 11
            } else {
                8 + (shard - 88) / 10
            };
            let name = format!("{PREFIX}ple_embedding.ngram_embedding.shard_{shard}.weight");
            x.extend(self.tables[file].read_rows_f32(&name, [ROWS, 128], local..local + 1)?);
        }
        Ok(x)
    }

    /// Add one token's PLE update to the four unnormalized streams.
    /// Errors leave both hidden and the sequence history unchanged.
    pub(super) fn step(
        &mut self,
        dense: &mut DenseShard<File>,
        token: u32,
        hidden: &mut [f32],
    ) -> Result<()> {
        if token >= VOCAB || hidden.len() != CHANNELS || hidden.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid Qwen4 PLE token or hidden state"));
        }
        let token = i64::from(token);
        let x = self.embedding(token)?;
        let mut key = dense.project(&format!("{PREFIX}key_proj.weight"), &x, CHANNELS, 0.)?;
        let value = dense.project(&format!("{PREFIX}value_proj.weight"), &x, WIDTH, 0.)?;
        let mut out = hidden.to_vec();
        // Reuse key for the normalized input to the causal convolution.
        for s in 0..4 {
            let r = s * WIDTH..(s + 1) * WIDTH;
            let k = &mut key[r.clone()];
            let q = &mut out[r.clone()];
            rms(k, &self.norm_key[r.clone()], 1.);
            rms(q, &self.norm_query[r.clone()], 1.);
            let dot = k
                .iter()
                .zip(q.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            let g = (dot / (WIDTH as f64).sqrt()) as f32;
            if !g.is_finite() {
                return Err(invalid("nonfinite Qwen4 PLE gate"));
            }
            let gate = stream_gate(g);
            for (y, &v) in q.iter_mut().zip(&value) {
                *y = gate * v;
            }
            k.copy_from_slice(q);
            rms(k, &self.norm_conv[r], 1.);
        }
        for (i, &[a, b, c, d]) in self.taps.as_chunks::<4>().0.iter().enumerate() {
            let z = a.mul_add(
                self.history[0][i],
                b.mul_add(
                    self.history[3][i],
                    c.mul_add(self.history[6][i], d * key[i]),
                ),
            );
            out[i] = hidden[i] + (out[i] + z * sigmoid(z));
            if !out[i].is_finite() || !key[i].is_finite() {
                return Err(invalid("nonfinite Qwen4 PLE update"));
            }
        }
        hidden.copy_from_slice(&out);
        self.history.rotate_left(1);
        self.history[8] = key;
        // EOS cuts the n-gram context for the following token, not the convolution.
        self.previous = if token == EOS {
            [EOS; 2]
        } else {
            [self.previous[1], token]
        };
        Ok(())
    }
}

#[test]
fn zero_gate_and_signed_magnitude_floor() {
    for sign in [-1., 1.] {
        assert_eq!(stream_gate(sign * 0.), 0.5);
        assert_eq!(stream_gate(sign * 1e-12), sigmoid(sign * 1e-3));
        assert_eq!(stream_gate(sign * 4.), sigmoid(sign * 2.));
    }
}
