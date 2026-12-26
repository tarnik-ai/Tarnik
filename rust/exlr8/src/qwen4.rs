//! Qwen4-35B-A3B CPU reference for EXLR8 text inference and isolated MoE blocks.

use crate::{invalid, Encoding, Expert, Manifest, Matrix, Projection, Shard};
use std::collections::BTreeMap;
use std::io::{Read, Result, Seek};

mod attention;
mod dense;
mod gdn;
mod hyper;
mod ple;
mod text;
pub use crate::shard::Vocab;
pub use dense::DenseLayer;
pub use text::{Qwen4, MAX_CONTEXT, VOCAB};

fn sigmoid(x: f32) -> f32 {
    let z = (-x.abs()).exp();
    if x < 0.0 {
        z / (1.0 + z)
    } else {
        1.0 / (1.0 + z)
    }
}

// Unpacked Qwen4 RMS gains use 1 + weight, except for the gated DeltaNet norm.
fn rms(x: &mut [f32], weight: &[f32], offset: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let sum = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let scale = (sum / x.len() as f64 + 1e-6).sqrt().recip() as f32;
    for (v, w) in x.iter_mut().zip(weight) {
        *v *= scale;
        *v *= offset + w;
    }
}

fn activate(gate: &mut [f32], up: Vec<f32>) -> Result<()> {
    for (g, u) in gate.iter_mut().zip(up) {
        *g = *g * sigmoid(*g) * u;
        if !g.is_finite() {
            return Err(invalid("nonfinite SwiGLU activation"));
        }
    }
    Ok(())
}

impl Manifest {
    /// Compute one unweighted expert as down(SiLU(gate(x)) * up(x)).
    /// Each projection selects its own width file for the same layer.
    /// Any error leaves output unchanged.
    pub fn swiglu<I: Read + Seek, C: Read + Seek>(
        &self,
        layer: u32,
        expert: Expert,
        index: &mut Shard<I>,
        codes: &mut BTreeMap<Encoding, Shard<C>>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let gate = self.matrix(layer, expert, Projection::Gate)?;
        let up = self.matrix(layer, expert, Projection::Up)?;
        let down = self.matrix(layer, expert, Projection::Down)?;
        let (h, i) = gate.shape();
        if input.len() != h || output.len() != h {
            return Err(invalid("SwiGLU shape mismatch"));
        }
        let mut run = |m: Matrix<'_>, x: &[f32], y: &mut [f32]| {
            let shard = codes
                .get_mut(&m.encoding())
                .ok_or_else(|| invalid(format!("missing {} width shard", m.encoding().tag())))?;
            m.matvec(index, shard, x, y)
        };
        let mut g = vec![0.; i];
        let mut u = vec![0.; i];
        run(gate, input, &mut g)?;
        run(up, input, &mut u)?;
        activate(&mut g, u)?;
        run(down, &g, output)
    }
}

/// Softmax over 256 logits, select eight probabilities with lower IDs
/// winning ties, then renormalize only the selected probabilities.
pub fn route(logits: &[f32]) -> Result<[(usize, f32); 8]> {
    if logits.len() != 256 || logits.iter().any(|x| !x.is_finite()) {
        return Err(invalid("expected 256 finite Qwen4 router logits"));
    }
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: [f32; 256] = std::array::from_fn(|j| (logits[j] - peak).exp());
    let sum: f32 = p.iter().sum();
    for v in &mut p {
        *v /= sum;
    }
    let mut selected = [(0, 0.); 8];
    let mut total = 0.;
    for pair in &mut selected {
        let mut best = 0;
        for j in 1..p.len() {
            if p[j] > p[best] {
                best = j;
            }
        }
        *pair = (best, p[best]);
        total += p[best];
        p[best] = -1.;
    }
    for (_, weight) in &mut selected {
        *weight /= total;
    }
    Ok(selected)
}

/// Single-token values from the same layer. Neither branch is pre-weighted.
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    /// Mixed hidden state consumed by each routed expert.
    pub hidden: &'a [f32],
    /// Dense router output before softmax.
    pub logits: &'a [f32],
    /// Dense shared expert output after its down projection.
    pub shared: &'a [f32],
    /// Dot product of the shared gate vector with the hidden state, before sigmoid.
    pub shared_gate: f32,
}

fn check_layer(manifest: &Manifest, layer: u32) -> Result<()> {
    if layer >= 40
        || manifest.num_experts() != 256
        || manifest.has_shared()
        || manifest
            .matrix(layer, Expert::Routed(0), Projection::Gate)?
            .shape()
            != (2048, 512)
    {
        return Err(invalid("expected Qwen4-35B-A3B routed layer"));
    }
    Ok(())
}

/// Compute eight weighted routed experts plus the sigmoid-gated shared result.
/// This checks the selected layer's geometry. The caller identifies the model.
pub fn mix<I: Read + Seek, C: Read + Seek>(
    manifest: &Manifest,
    layer: u32,
    index: &mut Shard<I>,
    codes: &mut BTreeMap<Encoding, Shard<C>>,
    input: Inputs<'_>,
) -> Result<Vec<f32>> {
    check_layer(manifest, layer)?;
    if input.hidden.len() != 2048 || input.shared.len() != 2048 {
        return Err(invalid(
            "expected Qwen4-35B-A3B routed layer and dense shared output",
        ));
    }
    if !input.shared_gate.is_finite()
        || input
            .hidden
            .iter()
            .chain(input.shared)
            .any(|x| !x.is_finite())
    {
        return Err(invalid("nonfinite Qwen4 MoE input"));
    }
    let mut output = vec![0.; 2048];
    let mut expert = vec![0.; 2048];
    for (id, weight) in route(input.logits)? {
        manifest.swiglu(
            layer,
            Expert::Routed(id),
            index,
            codes,
            input.hidden,
            &mut expert,
        )?;
        for (y, &v) in output.iter_mut().zip(&expert) {
            *y += weight * v;
        }
    }
    let gate = sigmoid(input.shared_gate);
    for (y, &v) in output.iter_mut().zip(input.shared) {
        *y += gate * v;
        if !y.is_finite() {
            return Err(invalid("nonfinite Qwen4 MoE result"));
        }
    }
    Ok(output)
}
