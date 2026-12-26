//! NoPE sparse selection and multi-query attention for one text position.
use super::ffn::{dense, HIDDEN};
use crate::invalid;
use std::io::Result;

pub(super) const HEADS: usize = 16;
pub(super) const DIM: usize = 256;
pub(super) const TOP_K: usize = 2048;
pub(super) const INDEX_HEADS: usize = 4;
pub(super) const INDEX_DIM: usize = 128;
pub(super) const INDEX_EPS: f32 = 1e-6;

/// Rank one ordinary causal prefix for [`sparse_mqa_row`]. Inputs are the
/// projected index query, normalized index keys and unscaled signed head
/// weights. Return up to 2048 absolute positions, best first, ties by lower ID.
/// Future keys are ignored. Active inputs and intermediate scores must be finite.
pub fn sparse_index_row(
    query: &[[f32; INDEX_DIM]; INDEX_HEADS],
    keys: &[[f32; INDEX_DIM]],
    head_weights: &[f32; INDEX_HEADS],
    position: usize,
) -> Result<Vec<usize>> {
    if position >= keys.len() {
        return Err(invalid("index position outside key cache"));
    }
    let scale = ((INDEX_HEADS * INDEX_DIM) as f32).sqrt().recip();
    let weights = head_weights.map(|w| w * scale);
    let order = |a: &(f32, usize), b: &(f32, usize)| {
        b.0.partial_cmp(&a.0)
            .expect("finite scores")
            .then(a.1.cmp(&b.1))
    };
    let mut ranked = Vec::with_capacity((position + 1).min(2 * TOP_K));
    for (id, key) in keys[..=position].iter().enumerate() {
        let mut score = 0.0;
        for (q, weight) in query.iter().zip(weights) {
            let dot = q.iter().zip(key).map(|(x, y)| x * y).sum::<f32>();
            // Check before max, which can turn a NaN into zero.
            if !dot.is_finite() {
                return Err(invalid("nonfinite index dot product"));
            }
            score += dot.max(0.0) * weight;
        }
        if !score.is_finite() {
            return Err(invalid("nonfinite index score"));
        }
        ranked.push((score, id));
        // Once K rows outrank a candidate, later rows cannot bring it back.
        if ranked.len() == 2 * TOP_K {
            ranked.select_nth_unstable_by(TOP_K, order);
            ranked.truncate(TOP_K);
        }
    }
    ranked.sort_unstable_by(order);
    Ok(ranked.iter().take(TOP_K).map(|&(_, id)| id).collect())
}

/// Apply scaled causal attention to externally selected KV rows, before wo.
/// Q, K and V are projected, dequantized inputs. KV rows and selected indices
/// use zero-based absolute positions in one sequence. The current row is visible.
/// Selection order is immaterial. Duplicate or out-of-range indices are errors.
pub fn sparse_mqa_row(
    query: &[[f32; DIM]; HEADS],
    keys: &[[f32; DIM]],
    values: &[[f32; DIM]],
    position: usize,
    selected: &[usize],
) -> Result<[[f32; DIM]; HEADS]> {
    if keys.len() != values.len() || position >= keys.len() {
        return Err(invalid("inconsistent MQA cache or position"));
    }
    if selected.is_empty() || selected.len() > TOP_K {
        return Err(invalid("expected 1 to 2048 MQA indices"));
    }
    let mut rows = selected.to_vec();
    rows.sort_unstable();
    if rows.iter().any(|&i| i >= keys.len()) || rows.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid("invalid or repeated MQA index"));
    }
    rows.retain(|&i| i <= position);
    if rows.is_empty() {
        return Err(invalid("no causally visible MQA row"));
    }
    let visible = rows.iter().flat_map(|&i| keys[i].iter().chain(&values[i]));
    if query
        .iter()
        .flatten()
        .chain(visible)
        .any(|x| !x.is_finite())
    {
        return Err(invalid("nonfinite MQA input"));
    }

    let scale = (DIM as f64).sqrt().recip();
    let mut output = [[0.0; DIM]; HEADS];
    for (q, out) in query.iter().zip(&mut output) {
        let mut peak = f64::NEG_INFINITY;
        let mut mass = 0.0;
        let mut weighted = [0.0; DIM];
        for &i in &rows {
            let score = q
                .iter()
                .zip(&keys[i])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * scale;
            // Online softmax. Rebase the accumulated numerator and denominator
            // together when the next score raises the maximum.
            let next = peak.max(score);
            let old = (peak - next).exp();
            let weight = (score - next).exp();
            mass = mass * old + weight;
            for (sum, &v) in weighted.iter_mut().zip(&values[i]) {
                *sum = *sum * old + weight * f64::from(v);
            }
            peak = next;
        }
        for (y, sum) in out.iter_mut().zip(weighted) {
            *y = (sum / mass) as f32;
        }
    }
    Ok(output)
}

/// Already dequantized weights for one Nano sparse MQA layer. Dense matrices
/// are row-major [input, output]. Norm gain and bias are supplied separately.
#[derive(Clone, Copy)]
pub struct MqaWeights<'a> {
    /// Main Q [3072, 4096], K/V [3072, 256] and output [4096, 3072].
    pub wq: &'a [f32],
    pub wk: &'a [f32],
    pub wv: &'a [f32],
    pub wo: &'a [f32],
    /// Index query [3072, 512], index key [3072, 128] and head weights [3072, 4].
    pub index_wq: &'a [f32],
    pub index_wk: &'a [f32],
    pub weights_proj: &'a [f32],
    /// Index query input LayerNorm parameters `[3072]`.
    pub q_gain: &'a [f32],
    pub q_bias: &'a [f32],
    /// Projected index key LayerNorm parameters `[128]`.
    pub k_gain: &'a [f32],
    pub k_bias: &'a [f32],
}

/// F32 causal prefix for a single layer and sequence. All three vectors
/// hold the same consecutive positions, starting at zero.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct MqaCache {
    pub keys: Vec<[f32; DIM]>,
    pub values: Vec<[f32; DIM]>,
    pub index_keys: Vec<[f32; INDEX_DIM]>,
}

fn index_norm(x: &[f32], gain: &[f32], bias: &[f32]) -> Result<Vec<f32>> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let variance = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let inv = (variance + f64::from(INDEX_EPS)).sqrt().recip();
    let out: Vec<_> = x
        .iter()
        .zip(gain)
        .zip(bias)
        .map(|((&v, &g), &b)| ((f64::from(v) - mean) * inv * f64::from(g) + f64::from(b)) as f32)
        .collect();
    if out.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite index LayerNorm result"));
    }
    Ok(out)
}

fn fixed<T, const N: usize>(x: &[T]) -> Result<&[T; N]> {
    x.try_into()
        .map_err(|_| invalid("unexpected projected row length"))
}

impl MqaCache {
    /// Append the next position and return the 3072-value update after Wo.
    /// Pass the normalized mixer input supplied by Layout::wide_row.
    /// Errors leave the prefix unchanged, including failures after selection.
    pub fn step(&mut self, position: usize, x: &[f32], w: MqaWeights<'_>) -> Result<Vec<f32>> {
        if self.keys.len() != position
            || self.values.len() != position
            || self.index_keys.len() != position
        {
            return Err(invalid(
                "expected the next position in one contiguous MQA prefix",
            ));
        }
        if x.len() != HIDDEN
            || w.wq.len() != HIDDEN * HEADS * DIM
            || w.wk.len() != HIDDEN * DIM
            || w.wv.len() != HIDDEN * DIM
            || w.wo.len() != HEADS * DIM * HIDDEN
            || w.index_wq.len() != HIDDEN * INDEX_HEADS * INDEX_DIM
            || w.index_wk.len() != HIDDEN * INDEX_DIM
            || w.weights_proj.len() != HIDDEN * INDEX_HEADS
            || w.q_gain.len() != HIDDEN
            || w.q_bias.len() != HIDDEN
            || w.k_gain.len() != INDEX_DIM
            || w.k_bias.len() != INDEX_DIM
        {
            return Err(invalid("Mistral 5 Nano MQA shape mismatch"));
        }
        let q = dense(x, w.wq, HEADS * DIM)?;
        let k = dense(x, w.wk, DIM)?;
        let v = dense(x, w.wv, DIM)?;
        let q_in = index_norm(x, w.q_gain, w.q_bias)?;
        let iq = dense(&q_in, w.index_wq, INDEX_HEADS * INDEX_DIM)?;
        let ik = index_norm(&dense(x, w.index_wk, INDEX_DIM)?, w.k_gain, w.k_bias)?;
        let weights = dense(x, w.weights_proj, INDEX_HEADS)?;
        let (key, value, index_key) = (*fixed(&k)?, *fixed(&v)?, *fixed(&ik)?);

        self.keys.push(key);
        self.values.push(value);
        self.index_keys.push(index_key);
        let result = (|| {
            let selected = sparse_index_row(
                fixed(iq.as_chunks::<INDEX_DIM>().0)?,
                &self.index_keys,
                fixed(&weights)?,
                position,
            )?;
            let heads = sparse_mqa_row(
                fixed(q.as_chunks::<DIM>().0)?,
                &self.keys,
                &self.values,
                position,
                &selected,
            )?;
            dense(heads.as_flattened(), w.wo, HIDDEN)
        })();
        if result.is_err() {
            self.keys.pop();
            self.values.pop();
            self.index_keys.pop();
        }
        result
    }
}
