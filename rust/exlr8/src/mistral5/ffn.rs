//! Single-token latent MoE after the two stream readouts and their norms.
use super::{route, Layout, EXPERTS};
use crate::{invalid, Encoding, Expert, Manifest, Projection, Shard};
use std::collections::BTreeMap;
use std::io::{Read, Result, Seek};

pub(super) const HIDDEN: usize = 3072;
pub(super) const LATENT: usize = 768;
const INNER: usize = 4096;
pub(super) const CLAMP: f32 = 16.;
pub(super) const EPS: f32 = 1e-5;

/// Dequantized f32 inputs. Matrices are row-major [input, output] for x W.
#[derive(Clone, Copy)]
pub struct FfnInputs<'a> {
    /// Normalized pre-mixer shortcut, 3072 values.
    pub shortcut: &'a [f32],
    /// Independently normalized post-mixer FFN input, 3072 values.
    pub hidden: &'a [f32],
    /// Router [3072, 512] and selection-only bias `[512]`.
    pub router: &'a [f32],
    pub score_bias: &'a [f32],
    /// Latent down projection [3072, 768].
    pub down_proj: &'a [f32],
    /// RMSNorm gain `[768]` for the weighted latent output.
    pub routed_norm: &'a [f32],
    /// Latent up projection [768, 3072].
    pub up_proj: &'a [f32],
}

pub(super) fn dense(x: &[f32], weights: &[f32], width: usize) -> Result<Vec<f32>> {
    let mut y = vec![0.0f64; width];
    for (&v, row) in x.iter().zip(weights.chunks_exact(width)) {
        for (a, &w) in y.iter_mut().zip(row) {
            *a += f64::from(v) * f64::from(w);
        }
    }
    y.into_iter()
        .map(|v| {
            let v = v as f32;
            if v.is_finite() {
                Ok(v)
            } else {
                Err(invalid("nonfinite dense projection"))
            }
        })
        .collect()
}

pub(super) fn squared_relu(x: f32) -> f32 {
    let r = (CLAMP * (x / CLAMP).tanh()).max(0.);
    r * r
}

pub(super) fn rms_norm(x: &[f64], gain: &[f32]) -> Result<Vec<f32>> {
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + f64::from(EPS)).sqrt();
    let out: Vec<_> = x
        .iter()
        .zip(gain)
        .map(|(v, &g)| (v / rms * f64::from(g)) as f32)
        .collect();
    if out.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite RMSNorm result"));
    }
    Ok(out)
}

/// Compute the routed FFN update before the residual write. The callback
/// fills one unweighted up or down projection for the requested expert.
pub fn ffn(
    x: FfnInputs<'_>,
    mut project: impl FnMut(Expert, Projection, &[f32], &mut [f32]) -> Result<()>,
) -> Result<Vec<f32>> {
    if x.shortcut.len() != HIDDEN
        || x.hidden.len() != HIDDEN
        || x.router.len() != HIDDEN * EXPERTS
        || x.score_bias.len() != EXPERTS
        || x.down_proj.len() != HIDDEN * LATENT
        || x.routed_norm.len() != LATENT
        || x.up_proj.len() != LATENT * HIDDEN
    {
        return Err(invalid("Mistral 5 Nano FFN shape mismatch"));
    }
    if x.hidden.iter().chain(x.routed_norm).any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite FFN input or norm gain"));
    }
    let logits = dense(x.shortcut, x.router, EXPERTS)?;
    let picks = route(&logits, x.score_bias)?;
    let latent = dense(x.shortcut, x.down_proj, LATENT)?;
    let mut expert = |id, input: &[f32]| -> Result<Vec<f32>> {
        let mut inner = vec![f32::NAN; INNER];
        project(id, Projection::Up, input, &mut inner)?;
        for a in &mut inner {
            if !a.is_finite() {
                return Err(invalid("nonfinite expert up projection"));
            }
            *a = squared_relu(*a);
        }
        let mut y = vec![f32::NAN; input.len()];
        project(id, Projection::Down, &inner, &mut y)?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite expert down projection"));
        }
        Ok(y)
    };

    let mut mixed = vec![0.0f64; LATENT];
    for pick in picks {
        let y = expert(Expert::Routed(pick.expert), &latent)?;
        for (a, v) in mixed.iter_mut().zip(y) {
            *a += f64::from(pick.weight) * f64::from(v);
        }
    }
    let normalized = rms_norm(&mixed, x.routed_norm)?;
    let mut output = dense(&normalized, x.up_proj, HIDDEN)?;
    for (v, shared) in output.iter_mut().zip(expert(Expert::Shared, x.hidden)?) {
        *v += shared;
        if !v.is_finite() {
            return Err(invalid("nonfinite FFN output"));
        }
    }
    Ok(output)
}

impl Layout {
    /// Check the Nano expert layout, then read ten routed experts and the
    /// shared expert from one layer's EXLR8 index and open width files.
    pub fn exlr8_ffn<I: Read + Seek, C: Read + Seek>(
        &self,
        manifest: &Manifest,
        layer: u32,
        index: &mut Shard<I>,
        codes: &mut BTreeMap<Encoding, Shard<C>>,
        input: FfnInputs<'_>,
    ) -> Result<Vec<f32>> {
        self.check_experts(manifest)?;
        if !self.routed.contains(&layer) {
            return Err(invalid("expected a routed mixer layer"));
        }
        ffn(input, |id, p, x, y| {
            let m = manifest.matrix(layer, id, p)?;
            let shard = codes
                .get_mut(&m.encoding())
                .ok_or_else(|| invalid(format!("missing {} width shard", m.encoding().tag())))?;
            m.matvec(index, shard, x, y)
        })
    }
}
