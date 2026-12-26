//! Qwen4-35B-A3B full attention for one unpadded text sequence.
use super::{rms, sigmoid};
use crate::{invalid, DenseShard};
use std::fs::File;
use std::io::Result;

struct Row {
    k: Vec<f32>,
    v: Vec<f32>,
}

#[derive(Default)]
pub(super) struct Attention {
    rows: Vec<Row>,
    groups: Vec<[f32; 128]>,
    pending: Option<[f64; 128]>,
}

// The three text coordinates coincide. Rotate only the first 64 channels
// using the same frequency table for 256-wide attention and 128-wide QSA.
fn normalize(x: &mut [f32], gain: &[f32], pos: usize) -> Result<()> {
    rms(x, gain, 1.);
    for j in 0..32 {
        let angle = pos as f64 / 10_000_000f64.powf(j as f64 / 32.);
        let (s, c) = angle.sin_cos();
        let (a, b) = (f64::from(x[j]), f64::from(x[j + 32]));
        x[j] = (a * c - b * s) as f32;
        x[j + 32] = (b * c + a * s) as f32;
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite Qwen4 attention normalization"));
    }
    Ok(())
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

// Rank complete groups, including a group that just closed. Ties favor
// earlier groups. Accumulate attention in physical order, including the tail.
fn select<'a>(n: usize, groups: impl Iterator<Item = &'a [f32; 128]>, q: &[f32]) -> Vec<usize> {
    if n / 4 <= 512 {
        return (0..n).collect();
    }
    let mut ranked = Vec::with_capacity(n / 4);
    for (id, k) in groups.enumerate() {
        let score = q
            .as_chunks::<128>()
            .0
            .iter()
            .fold(0., |v, h| v + dot(h, k).max(0.));
        // The positive 1/sqrt(128) factor cannot affect the ordering.
        ranked.push((score, id));
    }
    ranked.select_nth_unstable_by(512, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.truncate(512);
    ranked.sort_unstable_by_key(|&(_, id)| id);
    ranked
        .into_iter()
        .flat_map(|(_, id)| 4 * id..4 * id + 4)
        .chain(n - n % 4..n)
        .collect()
}

impl Attention {
    fn attend(&self, q_gate: &[f32], current: &Row, selected: &[usize]) -> Vec<f32> {
        let mut out = Vec::with_capacity(4096);
        for (h, pair) in q_gate.as_chunks::<512>().0.iter().enumerate() {
            let (q, gate) = pair.split_at(256);
            let start = (h / 8) * 256;
            let mut peak = f64::NEG_INFINITY;
            let mut mass = 0.;
            let mut weighted = [0.; 256];
            for &id in selected {
                let row = self.rows.get(id).unwrap_or(current);
                let score = dot(q, &row.k[start..start + 256]) / 16.;
                let next = score.max(peak);
                let keep = (peak - next).exp();
                let p = (score - next).exp();
                peak = next;
                mass = keep * mass + p;
                for (acc, &v) in weighted.iter_mut().zip(&row.v[start..start + 256]) {
                    *acc = keep * *acc + p * f64::from(v);
                }
            }
            out.extend(
                weighted
                    .into_iter()
                    .zip(gate)
                    .map(|(v, &g)| (v / mass) as f32 * sigmoid(g)),
            );
        }
        out
    }

    pub(super) fn step(
        &mut self,
        dense: &mut DenseShard<File>,
        layer: u32,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let pos = self.rows.len();
        if layer >= 40 || layer % 4 != 3 || x.len() != 2048 || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid Qwen4 full attention layer or input"));
        }
        let name = |s: &str| format!("model.language_model.layers.{layer}.self_attn.{s}.weight");
        let mut q_gate = dense.project(&name("q_proj"), x, 8192, 0.)?;
        let mut row = Row {
            k: dense.project(&name("k_proj"), x, 512, 0.)?,
            v: dense.project(&name("v_proj"), x, 512, 0.)?,
        };
        let q_norm = dense.read_f32(&name("q_norm"), &[256])?;
        let k_norm = dense.read_f32(&name("k_norm"), &[256])?;
        for pair in q_gate.as_chunks_mut::<512>().0 {
            normalize(&mut pair[..256], &q_norm, pos)?;
        }
        for k in row.k.as_chunks_mut::<256>().0 {
            normalize(k, &k_norm, pos)?;
        }

        let mut index = dense.project(&name("indexer.index_qk_proj"), x, 640, 0.)?;
        let (q, raw) = index.split_at_mut(512);
        let q_gain = dense.read_f32(&name("indexer.q_layernorm"), &[128])?;
        let k_gain = dense.read_f32(&name("indexer.k_layernorm"), &[128])?;
        for h in q.as_chunks_mut::<128>().0 {
            normalize(h, &q_gain, pos)?;
        }
        let mut sum = self.pending.unwrap_or([0.; 128]);
        for (v, k) in sum.iter_mut().zip(raw) {
            *v += f64::from(*k);
        }
        let group = if pos % 4 == 3 {
            let mut key = sum.map(|v| (v * 0.25) as f32);
            normalize(&mut key, &k_gain, pos - 3)?;
            Some(key)
        } else {
            None
        };

        let selected = select(pos + 1, self.groups.iter().chain(&group), q);
        let heads = self.attend(&q_gate, &row, &selected);
        let out = dense.project(&name("o_proj"), &heads, 2048, 0.)?;
        // Commit only after every projection succeeds. An unselected row
        // remains eligible for future queries.
        self.rows.push(row);
        self.pending = if let Some(key) = group {
            self.groups.push(key);
            None
        } else {
            Some(sum)
        };
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complete_groups_spend_the_budget() {
        let mut keys = vec![[0.; 128]; 513];
        let mut q = [0.; 512];
        q[0] = 1.;
        q[128] = -2.;
        assert_eq!(
            select(2051, keys[..512].iter(), &q),
            (0..2051).collect::<Vec<_>>()
        );
        // All tied. The just-completed group can lose.
        assert_eq!(select(2052, keys.iter(), &q), (0..2048).collect::<Vec<_>>());
        keys[512][0] = 1.;
        // ReLU is applied per head, before summation. Group 511 loses.
        let expected: Vec<_> = (0..2044).chain(2048..2055).collect();
        assert_eq!(select(2055, keys.iter(), &q), expected);
    }

    #[test]
    fn eight_queries_share_each_kv_head_before_gating() {
        let mut state = Attention::default();
        state.rows.push(Row {
            k: vec![0.; 512],
            v: vec![0.; 512],
        });
        let mut row = Row {
            k: vec![0.; 512],
            v: vec![1.; 512],
        };
        row.k[0] = 16.;
        row.k[256] = -16.;
        let mut q_gate = [0.; 8192];
        for head in q_gate.as_chunks_mut::<512>().0 {
            head[0] = 1.;
            head[257] = 3f32.ln();
        }
        let out = state.attend(&q_gate, &row, &[0, 1]);
        assert_eq!(out.len(), 4096);
        for (h, head) in out.as_chunks::<256>().0.iter().enumerate() {
            let p = if h < 8 { 0.7310586 } else { 0.26894143 };
            assert!((head[0] - p * 0.5).abs() < 1e-6);
            assert!((head[1] - p * 0.75).abs() < 1e-6);
        }
    }
}
