//! Three residual streams for one text token, ending before the vocabulary head.
use super::ffn::{dense, rms_norm, squared_relu, HIDDEN};
use super::Layout;
use crate::invalid;
use std::io::Result;

pub(super) const DENSE: usize = 12288;
pub(super) const MAX_FORGET: f32 = 0.1;

/// A sublayer and the source ID of its weights. Routed experts share their
/// mixer's ID. Dense FFNs use their own sublayer number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sublayer {
    Gdp(u32),
    SparseMqa(u32),
    Dense(u32),
    Routed(u32),
}

/// Three independent read logits and a 3072-element RMSNorm gain.
#[derive(Clone, Copy)]
pub struct Readout<'a> {
    pub logits: [f32; 3],
    pub gain: &'a [f32],
}

/// Parameters for a single update. Only routed FFNs require a shortcut read.
#[derive(Clone, Copy)]
pub struct Connection<'a> {
    pub sublayer: Sublayer,
    pub read: Readout<'a>,
    pub write_logits: [f32; 3],
    pub retention_logits: [f32; 3],
    pub shortcut: Option<Readout<'a>>,
}

fn sigmoid(x: f32) -> f64 {
    1. / (1. + (-f64::from(x)).exp())
}

impl Readout<'_> {
    fn valid(&self) -> bool {
        self.gain.len() == HIDDEN && self.logits.iter().chain(self.gain).all(|v| v.is_finite())
    }

    fn normalized(&self, streams: &[Vec<f32>; 3]) -> Result<Vec<f32>> {
        let mut sum = vec![0.; HIDDEN];
        for (row, weight) in streams.iter().zip(self.logits.map(sigmoid)) {
            for (a, &v) in sum.iter_mut().zip(row) {
                *a += f64::from(v) * weight;
            }
        }
        rms_norm(&sum, self.gain)
    }
}

impl Layout {
    /// Execution order of all 72 mixer and FFN sublayers.
    pub fn sublayers(&self) -> &[Sublayer] {
        &self.sublayers
    }

    /// Run one token from its embedding through the normalized final readout.
    /// The callback takes a normalized input and, for routed FFNs, the saved
    /// pre-mixer shortcut. Return 3072 values after the output projection.
    /// The caller owns any mixer state the callback updates.
    pub fn wide_row(
        &self,
        embedding: &[f32],
        connections: &[Connection<'_>],
        final_read: Readout<'_>,
        mut update: impl FnMut(Sublayer, &[f32], Option<&[f32]>) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        if embedding.len() != HIDDEN
            || embedding.iter().any(|v| !v.is_finite())
            || connections.len() != self.sublayers.len()
            || !final_read.valid()
        {
            return Err(invalid(
                "invalid wide residual input, sublayer count or final readout",
            ));
        }
        // Check all connections before invoking any stateful mixer.
        for (i, (c, &expected)) in connections.iter().zip(&self.sublayers).enumerate() {
            if c.sublayer != expected
                || c.shortcut.is_some() != matches!(expected, Sublayer::Routed(_))
                || !c.read.valid()
                || c.shortcut.is_some_and(|r| !r.valid())
                || c.write_logits
                    .iter()
                    .chain(&c.retention_logits)
                    .any(|v| !v.is_finite())
            {
                return Err(invalid(format!(
                    "invalid residual connection at sublayer {i}"
                )));
            }
        }
        let mut streams = std::array::from_fn(|_| embedding.to_vec());
        let mut saved = None;
        for (i, c) in connections.iter().enumerate() {
            let input = c.read.normalized(&streams)?;
            let shortcut = saved.take();
            // Capture the next routed FFN's shortcut before this mixer writes.
            if let Some(read) = connections.get(i + 1).and_then(|next| next.shortcut) {
                saved = Some(read.normalized(&streams)?);
            }
            let y = update(c.sublayer, &input, shortcut.as_deref())?;
            if y.len() != HIDDEN || y.iter().any(|v| !v.is_finite()) {
                return Err(invalid(format!("invalid update at sublayer {i}")));
            }
            for (s, row) in streams.iter_mut().enumerate() {
                let add = 2. * sigmoid(c.write_logits[s]);
                let keep = 1. - f64::from(MAX_FORGET) * sigmoid(-c.retention_logits[s]);
                for (v, &delta) in row.iter_mut().zip(&y) {
                    *v = (keep * f64::from(*v) + add * f64::from(delta)) as f32;
                    if !v.is_finite() {
                        return Err(invalid(format!("residual overflow at sublayer {i}")));
                    }
                }
            }
        }
        final_read.normalized(&streams)
    }
}

/// Dense FFN for a '-' sublayer. Supply dequantized row-major [input, output]
/// matrices of shape [3072, 12288] and [12288, 3072].
pub fn dense_ffn(x: &[f32], w1: &[f32], w2: &[f32]) -> Result<Vec<f32>> {
    if x.len() != HIDDEN || w1.len() != HIDDEN * DENSE || w2.len() != DENSE * HIDDEN {
        return Err(invalid("Mistral 5 Nano dense FFN shape mismatch"));
    }
    let mut y = dense(x, w1, DENSE)?;
    for v in &mut y {
        *v = squared_relu(*v);
    }
    dense(&y, w2, HIDDEN)
}
