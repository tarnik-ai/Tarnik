//! Reduce the four residual streams for one branch or the final output.
use super::{rms, sigmoid};
use crate::{invalid, DenseShard};
use std::{fs::File, io::Result};

const WIDTH: usize = 2048;
const STREAMS: usize = 4;

pub(super) fn mix(
    dense: &mut DenseShard<File>,
    streams: &[f32],
    branch: Option<(u32, &str)>,
) -> Result<(Vec<f32>, [f32; STREAMS])> {
    let prefix = match branch {
        Some((layer, name)) => {
            format!("model.language_model.layers.{layer}.{name}_hyper_connection")
        }
        None => "model.language_model.hyper_connection_mixer".into(),
    };
    let norm = dense.read_f32(&format!("{prefix}.hc_norm.weight"), &[WIDTH * STREAMS])?;
    let mut x = streams.to_vec();
    for (s, w) in x
        .as_chunks_mut::<WIDTH>()
        .0
        .iter_mut()
        .zip(norm.as_chunks::<WIDTH>().0)
    {
        rms(s, w, 1.);
    }

    let mut down = dense.project(
        &format!("{prefix}.input_mix_weight_down.weight"),
        &x,
        256,
        0.,
    )?;
    for v in &mut down {
        *v /= STREAMS as f32;
        *v *= sigmoid(*v);
    }
    let up = dense.project(
        &format!("{prefix}.input_mix_weight_up.weight"),
        &down,
        WIDTH * STREAMS,
        0.,
    )?;
    let mut mixed = vec![0.; WIDTH];
    for (s, w) in x
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .zip(up.as_chunks::<WIDTH>().0)
    {
        for ((y, a), &b) in mixed.iter_mut().zip(s).zip(w) {
            *y += a * sigmoid(b) / STREAMS as f32;
        }
    }
    let mut gains = [0.; STREAMS];
    if branch.is_some() {
        let inject = dense.project(
            &format!("{prefix}.block_inject_weight.weight"),
            &x,
            STREAMS,
            0.,
        )?;
        for (gain, v) in gains.iter_mut().zip(inject) {
            *gain = 2. * sigmoid(v / STREAMS as f32);
        }
    }
    Ok((mixed, gains))
}

pub(super) fn inject(streams: &mut [f32], gains: [f32; STREAMS], output: &[f32]) -> Result<()> {
    debug_assert_eq!(streams.len(), WIDTH * STREAMS);
    debug_assert_eq!(output.len(), WIDTH);
    for (stream, gain) in streams.as_chunks_mut::<WIDTH>().0.iter_mut().zip(gains) {
        for (v, y) in stream.iter_mut().zip(output) {
            *v += gain * y;
            if !v.is_finite() {
                return Err(invalid("nonfinite Qwen4 residual stream"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inject_broadcasts_only_the_branch_update() -> Result<()> {
        let mut streams = vec![3.; WIDTH * STREAMS];
        let mut output = vec![0.; WIDTH];
        output[WIDTH - 1] = -2.;
        inject(&mut streams, [0., 0.25, 1., 1.5], &output)?;
        for (s, last) in streams.as_chunks::<WIDTH>().0.iter().zip([3., 2.5, 1., 0.]) {
            assert!(s[..WIDTH - 1].iter().all(|&x| x == 3.));
            assert_eq!(s[WIDTH - 1], last);
        }
        output[0] = f32::MAX;
        assert!(inject(&mut streams, [1.5; STREAMS], &output).is_err());
        Ok(())
    }
}
