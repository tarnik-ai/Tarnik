//! Single-token gated DeltaNet for the Qwen4 v3-32g BF16 projections.
use super::{rms, sigmoid};
use crate::{invalid, DenseShard};
use std::fs::File;
use std::io::Result;

const D: usize = 128;
const HEADS: usize = 32;
const V: usize = D * HEADS;
const Q: usize = V / 2;

pub(super) struct Delta {
    // One contiguous key vector per value channel.
    state: Vec<[f32; D]>,
    history: Vec<[f32; 3]>,
}

impl Default for Delta {
    fn default() -> Self {
        Self {
            state: vec![[0.; D]; V],
            history: vec![[0.; 3]; Q * 2 + V],
        }
    }
}

fn normalize(x: &mut [f32; D], scale: f32) {
    let sum = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let inv = scale / (sum + 1e-6).sqrt() as f32;
    for v in x {
        *v *= inv;
    }
}

fn update(
    state: &mut [[f32; D]],
    q: &[f32; D],
    k: &[f32; D],
    value: &mut [f32],
    beta: f32,
    decay: f32,
) {
    for (row, v) in state.iter_mut().zip(value) {
        let mut predicted = 0.;
        for (w, key) in row.iter_mut().zip(k) {
            *w *= decay;
            predicted += *w * key;
        }
        let delta = (*v - predicted) * beta;
        *v = 0.;
        for ((w, key), query) in row.iter_mut().zip(k).zip(q) {
            *w += delta * key;
            *v += *w * query;
        }
    }
}

impl Delta {
    // The owning sequence drops all layer states if any projection fails.
    pub(super) fn step(
        &mut self,
        dense: &mut DenseShard<File>,
        layer: u32,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let prefix = format!("model.language_model.layers.{layer}.linear_attn");
        let mut project = |part: &str, rows| {
            dense.project(&format!("{prefix}.in_proj_{part}.weight"), x, rows, 0.)
        };
        let mut qkv = project("qkv", 2 * Q + V)?;
        let z = project("z", V)?;
        let b = project("b", HEADS)?;
        let a = project("a", HEADS)?;
        let taps = dense.read_f32(&format!("{prefix}.conv1d.weight"), &[qkv.len(), 1, 4])?;
        let norm = dense.read_f32(&format!("{prefix}.norm.weight"), &[D])?;
        let dt = dense.read_f32(&format!("{prefix}.dt_bias"), &[HEADS])?;
        let log = dense.read_f32(&format!("{prefix}.A_log"), &[HEADS])?;

        for ((v, past), w) in qkv
            .iter_mut()
            .zip(&mut self.history)
            .zip(taps.as_chunks::<4>().0)
        {
            let [l, m, r] = *past;
            let y = w[0] * l + w[1] * m + w[2] * r + w[3] * *v;
            *past = [m, r, *v];
            *v = y * sigmoid(y);
        }
        let (q, kv) = qkv.split_at_mut(Q);
        let (k, values) = kv.split_at_mut(Q);
        let q = q.as_chunks_mut::<D>().0;
        let k = k.as_chunks_mut::<D>().0;
        for (q, k) in q.iter_mut().zip(k.iter_mut()) {
            normalize(q, (D as f32).sqrt().recip());
            normalize(k, 1.);
        }

        for (h, row) in values.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            let t = a[h] + dt[h];
            let softplus = t.max(0.) + (-t.abs()).exp().ln_1p();
            let log_decay = -log[h].exp() * softplus;
            if !t.is_finite() || !log_decay.is_finite() {
                return Err(invalid("nonfinite Qwen4 DeltaNet decay"));
            }
            // Two consecutive value heads share one Q/K head.
            update(
                &mut self.state[h * D..(h + 1) * D],
                &q[h / 2],
                &k[h / 2],
                row,
                sigmoid(b[h]),
                log_decay.exp(),
            );
            rms(row, &norm, 0.);
            for (v, &gate) in row.iter_mut().zip(&z[h * D..]) {
                *v *= gate * sigmoid(gate);
            }
        }
        dense.project(&format!("{prefix}.out_proj.weight"), values, 2048, 0.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_precedes_prediction_and_query_reads_the_update() {
        let mut state = [[0.; D]; 2];
        state[0][0] = 2.;
        state[0][1] = 4.;
        state[1][1] = -2.;
        let mut q = [0.; D];
        q[0] = 0.5;
        q[1] = -0.25;
        let mut k = [0.; D];
        k[1] = 1.;
        let mut values = [6., 7.];
        update(&mut state, &q, &k, &mut values, 0.25, 0.5);
        assert_eq!(&state[0][..2], [1., 3.]);
        assert_eq!(&state[1][..2], [0., 1.]);
        assert_eq!(values, [-0.25, -0.25]);
    }
}
