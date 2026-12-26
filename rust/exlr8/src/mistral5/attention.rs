//! NoPE sparse selection and multi-query attention for one text position.
use crate::invalid;
use std::io::Result;

pub(super) const HEADS: usize = 16;
pub(super) const DIM: usize = 256;
pub(super) const TOP_K: usize = 2048;
pub(super) const INDEX_HEADS: usize = 4;
pub(super) const INDEX_DIM: usize = 128;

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
