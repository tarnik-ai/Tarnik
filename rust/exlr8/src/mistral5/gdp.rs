//! One Gated DeltaProduct head for the Mistral 5 Nano text trunk.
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
    output = rms(&output, 1e-5)?;
    for (o, &weight) in output.iter_mut().zip(o_norm) {
        *o *= weight;
        if !o.is_finite() {
            return Err(invalid("nonfinite GDP output"));
        }
    }
    *state = next;
    Ok(output)
}
