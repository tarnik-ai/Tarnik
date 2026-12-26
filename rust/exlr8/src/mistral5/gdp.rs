//! Gated DeltaProduct for the Mistral 5 Nano text trunk.
use super::ffn::{dense, EPS, HIDDEN};
use crate::invalid;
use std::io::Result;

const DK: usize = 128;
const DV: usize = 64;
const QK_EPS: f32 = 1e-6 / DK as f32;

/// One token and one of 24 heads. Q, K and V follow depthwise convolution
/// and SiLU. Beta, decay and output gate are raw projection results.
pub struct GdpHeadInput {
    pub query: [f32; DK],
    pub keys: [[f32; DK]; 3],
    pub values: [[f32; DV]; 3],
    pub beta_logits: [f32; 3],
    pub decay_logit: f32,
    pub gate: [f32; DV],
}

fn rms<const N: usize>(row: &[f32; N], eps: f32) -> Result<[f32; N]> {
    let sum = row.iter().map(|x| x * x).sum::<f32>();
    if !sum.is_finite() {
        return Err(invalid("nonfinite GDP squared norm"));
    }
    let inv = (sum / N as f32 + eps).sqrt().recip();
    Ok(row.map(|x| x * inv))
}

fn read(state: &[[f32; DV]; DK], direction: &[f32; DK]) -> [f32; DV] {
    let mut out = [0.; DV];
    for (row, &x) in state.iter().zip(direction) {
        for (y, &v) in out.iter_mut().zip(row) {
            *y += x * v;
        }
    }
    out
}

/// Advance one [GDP head](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L329-L393)
/// and return its gated, normalized output before the final projection.
/// The caller starts a fresh sequence with zero `[key, value]` state and calls
/// once per token in order. All arithmetic is f32. Errors leave state intact.
pub fn gdp_head_step(
    state: &mut [[f32; DV]; DK],
    input: &GdpHeadInput,
    a_log: f32,
    dt_bias: f32,
    o_norm: &[f32; DV],
) -> Result<[f32; DV]> {
    let dt = input.decay_logit + dt_bias;
    let softplus = dt.max(0.) + (-dt.abs()).exp().ln_1p();
    let log_decay = -a_log.exp() * softplus;
    if !dt.is_finite()
        || !a_log.is_finite()
        || !log_decay.is_finite()
        || input.beta_logits.iter().any(|x| !x.is_finite())
    {
        return Err(invalid("nonfinite GDP decay or rate"));
    }
    let decay = log_decay.exp();
    let mut next = *state;
    for x in next.iter_mut().flatten() {
        *x *= decay;
    }
    // Each update reads the state left by the preceding Householder step.
    for m in 0..3 {
        let key = rms(&input.keys[m], QK_EPS)?.map(|x| x * (DK as f32).sqrt().recip());
        let beta = 1. / (1. + (-input.beta_logits[m]).exp());
        let mut delta = read(&next, &key);
        for (d, &v) in delta.iter_mut().zip(&input.values[m]) {
            *d = (v - *d) * beta;
        }
        for (row, &k) in next.iter_mut().zip(&key) {
            for (x, &d) in row.iter_mut().zip(&delta) {
                *x += k * d;
            }
        }
    }

    let query = rms(&input.query, QK_EPS)?.map(|x| x / DK as f32);
    let mut output = read(&next, &query);
    for (o, &gate) in output.iter_mut().zip(&input.gate) {
        *o *= gate / (1. + (-gate).exp());
    }
    output = rms(&output, EPS)?;
    for (o, &weight) in output.iter_mut().zip(o_norm) {
        *o *= weight;
        if !o.is_finite() {
            return Err(invalid("nonfinite GDP output"));
        }
    }
    *state = next;
    Ok(output)
}

pub(super) const HEADS: usize = 24;
pub(super) const Q: usize = HEADS * DK;
pub(super) const K: usize = Q * 3;
pub(super) const O: usize = HEADS * DV;
pub(super) const V: usize = O * 3;

/// Dequantized [GDP weights](https://github.com/kindlingai/tessera/blob/3ae1425dcf58d968fb1e45e8431691d161acd114/engine/models/moe/src/mistral5/parts.rs#L260-L289).
/// Matrices use row-major [input, output] order. Outputs are head-major,
/// with three consecutive K/V/beta updates per head. Taps run oldest first.
#[derive(Clone, Copy)]
pub struct GdpWeights<'a> {
    pub wq: &'a [f32],
    pub wk: &'a [f32],
    pub wv: &'a [f32],
    pub wo_gate: &'a [f32],
    pub w_beta: &'a [f32],
    pub w_decay: &'a [f32],
    pub q_conv1d: &'a [[f32; 4]],
    pub k_conv1d: &'a [[f32; 4]],
    pub v_conv1d: &'a [[f32; 4]],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub o_norm: &'a [f32],
    pub wo: &'a [f32],
}

/// One layer and one sequence. Start with zero state via `Default`.
#[derive(Clone)]
pub struct GdpState {
    heads: Vec<[[f32; DV]; DK]>,
    q: Vec<[f32; 3]>,
    k: Vec<[f32; 3]>,
    v: Vec<[f32; 3]>,
}

impl Default for GdpState {
    fn default() -> Self {
        Self {
            heads: vec![[[0.; DV]; DK]; HEADS],
            q: vec![[0.; 3]; Q],
            k: vec![[0.; 3]; K],
            v: vec![[0.; 3]; V],
        }
    }
}

// The cached row path adds the current tap first. Keep raw projections in history.
fn conv(mut x: Vec<f32>, taps: &[[f32; 4]], history: &mut [[f32; 3]]) -> Vec<f32> {
    for ((v, w), past) in x.iter_mut().zip(taps).zip(history) {
        let [a, b, c] = *past;
        let y = *v * w[3] + a * w[0] + b * w[1] + c * w[2];
        *past = [b, c, *v];
        *v = y / (1. + (-y).exp());
    }
    x
}

/// One normalized 3072-value input from `Layout::wide_row` to the projected
/// mixer update. Advance once per token in sequence order. Errors leave this
/// layer untouched. Dense projections accumulate in f64, other math in f32.
pub fn gdp_row(state: &mut GdpState, x: &[f32], w: GdpWeights<'_>) -> Result<Vec<f32>> {
    if x.len() != HIDDEN
        || w.wq.len() != HIDDEN * Q
        || w.wk.len() != HIDDEN * K
        || w.wv.len() != HIDDEN * V
        || w.wo_gate.len() != HIDDEN * O
        || w.w_beta.len() != HIDDEN * HEADS * 3
        || w.w_decay.len() != HIDDEN * HEADS
        || w.q_conv1d.len() != Q
        || w.k_conv1d.len() != K
        || w.v_conv1d.len() != V
        || w.a_log.len() != HEADS
        || w.dt_bias.len() != HEADS
        || w.o_norm.len() != O
        || w.wo.len() != O * HIDDEN
    {
        return Err(invalid("Mistral 5 Nano GDP shape mismatch"));
    }
    let mut next = state.clone();

    let heads = mix_heads(
        &mut next,
        [dense(x, w.wq, Q)?, dense(x, w.wk, K)?, dense(x, w.wv, V)?],
        [w.q_conv1d, w.k_conv1d, w.v_conv1d],
        [
            dense(x, w.wo_gate, O)?,
            dense(x, w.w_beta, HEADS * 3)?,
            dense(x, w.w_decay, HEADS)?,
        ],
        [w.a_log, w.dt_bias, w.o_norm],
    )?;
    let output = dense(&heads, w.wo, HIDDEN)?;
    *state = next;
    Ok(output)
}

// Both callers verify the projection shapes. The public API stages the state
// in a clone. Nano resets its entire prefix after a failed token.
pub(super) fn mix_heads(
    next: &mut GdpState,
    [q, k, v]: [Vec<f32>; 3],
    [qt, kt, vt]: [&[[f32; 4]]; 3],
    [gate, beta, decay]: [Vec<f32>; 3],
    [a_log, dt_bias, o_norm]: [&[f32]; 3],
) -> Result<Vec<f32>> {
    let q = conv(q, qt, &mut next.q);
    let k = conv(k, kt, &mut next.k);
    let v = conv(v, vt, &mut next.v);
    let mut heads = Vec::with_capacity(O);
    for (h, head) in next.heads.iter_mut().enumerate() {
        let row = GdpHeadInput {
            query: q.as_chunks::<DK>().0[h],
            keys: k.as_chunks::<DK>().0.as_chunks::<3>().0[h],
            values: v.as_chunks::<DV>().0.as_chunks::<3>().0[h],
            beta_logits: beta.as_chunks::<3>().0[h],
            decay_logit: decay[h],
            gate: gate.as_chunks::<DV>().0[h],
        };
        let y = gdp_head_step(
            head,
            &row,
            a_log[h],
            dt_bias[h],
            &o_norm.as_chunks::<DV>().0[h],
        )?;
        heads.extend_from_slice(&y);
    }

    Ok(heads)
}
