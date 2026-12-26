//! CPU-only one-token comparison with an independent f64 calculation.
use std::io::{ErrorKind, Result};
use tarnik_exlr8::mistral5::{ffn, FfnInputs};
use tarnik_exlr8::{Expert, Projection};

const H: usize = 3072;
const L: usize = 768;
const I: usize = 4096;
const E: usize = 512;
const PICKS: [usize; 10] = [511, 0, 231, 6, 382, 104, 13, 47, 1, 9];

/// Sparse non-symmetric matrices in dense input-major buffers. The selected
/// logits, projections and resulting norm are easy to compute independently.
pub(super) fn with_input(test: impl FnOnce(FfnInputs<'_>) -> Result<()>) -> Result<()> {
    let mut shortcut: Vec<_> = (0..H).map(|i| (i % 19) as f32 / 8. - 1.).collect();
    shortcut[0] = 1.;
    let hidden: Vec<_> = (0..H).map(|i| (i % 13) as f32 / 8. - 0.75).collect();
    let mut router = vec![0.; H * E];
    for (i, v) in router[..E].iter_mut().enumerate() {
        *v = i as f32 / 128. - 2.;
    }
    let mut bias = vec![0.; E];
    for &id in &PICKS {
        bias[id] = 1.25;
    }
    let mut down = vec![0.; H * L];
    for j in 0..L {
        down[(j + 1) * L + j] = 12.;
        down[(j + L + 7) * L + j] = -8.;
    }
    let gain: Vec<_> = (0..L).map(|j| 0.25 + (j % 11) as f32 / 8.).collect();
    let mut up = vec![0.; L * H];
    for j in 0..H {
        up[(j % L) * H + j] = 1.;
        up[((j + 1) % L) * H + j] = -0.125;
    }
    test(FfnInputs {
        shortcut: &shortcut,
        hidden: &hidden,
        router: &router,
        score_bias: &bias,
        down_proj: &down,
        routed_norm: &gain,
        up_proj: &up,
    })
}

fn reference(x: FfnInputs<'_>) -> Vec<f64> {
    let act = |v: f64| {
        if v <= 0. {
            0.
        } else {
            256. * (v / 16.).tanh().powi(2)
        }
    };
    let scores = PICKS.map(|id| 1. / (1. + (2. - id as f64 / 128.).exp()));
    let total: f64 = scores.iter().sum();
    let mut z = vec![0.; L];
    for (id, score) in PICKS.into_iter().zip(scores) {
        for (j, v) in z.iter_mut().enumerate() {
            let a = ((7 * j + id) % I) % L;
            let h = 12. * f64::from(x.shortcut[a + 1]) - 8. * f64::from(x.shortcut[a + L + 7]);
            *v += (3.16 * score / total) * act(h * (1. + (id % 5) as f64 / 4.)) / 131072.;
        }
    }
    let inv = (z.iter().map(|v| v * v).sum::<f64>() / L as f64 + 1e-5)
        .sqrt()
        .recip();
    let n = |j: usize| z[j % L] * inv * f64::from(x.routed_norm[j % L]);
    (0..H)
        .map(|j| {
            let shared = act(12. * f64::from(x.hidden[((3 * j + 1) % I) % H])) / 64.;
            n(j) - n(j + 1) / 8. + shared
        })
        .collect()
}

#[test]
fn ten_latent_experts_and_independent_shared_input() -> Result<()> {
    with_input(|x| {
        let mut calls = 0;
        let actual = ffn(x, |id, projection, src, dst| {
            calls += 1;
            for (j, v) in dst.iter_mut().enumerate() {
                *v = match (id, projection) {
                    (Expert::Routed(e), Projection::Up) => src[j % L] * (1. + (e % 5) as f32 / 4.),
                    (Expert::Routed(e), Projection::Down) => src[(7 * j + e) % I] / 131072.,
                    (Expert::Shared, Projection::Up) => src[j % H] * 12.,
                    (Expert::Shared, Projection::Down) => src[(3 * j + 1) % I] / 64.,
                    (_, Projection::Gate) => panic!("unexpected gate"),
                };
            }
            Ok(())
        })?;
        assert_eq!((calls, actual.len()), (22, H));
        let expected = reference(x);
        let mut max = 0.0f64;
        for (&v, target) in actual.iter().zip(expected) {
            let diff = (f64::from(v) - target).abs();
            assert!(diff < 2e-6, "{v} vs {target}");
            max = max.max(diff);
        }
        println!("Nano FFN {H} outputs max_abs={max:.8e}");
        Ok(())
    })
}

#[test]
fn invalid_inputs_and_incomplete_projections_fail() -> Result<()> {
    with_input(|x| {
        let reject = |input| {
            assert!(ffn(input, |_, _, _, _| panic!(
                "projection reached despite invalid input"
            ))
            .is_err());
        };
        reject(FfnInputs {
            up_proj: &x.up_proj[1..],
            ..x
        });
        reject(FfnInputs {
            score_bias: &[f32::NAN; E],
            ..x
        });
        reject(FfnInputs {
            routed_norm: &[f32::INFINITY; L],
            ..x
        });
        reject(FfnInputs {
            shortcut: &[f32::NAN; H],
            ..x
        });
        assert!(ffn(x, |_, _, _, _| Ok(())).is_err());
        let err = ffn(x, |id, p, _, y| {
            if (id, p) == (Expert::Shared, Projection::Down) {
                return Err(ErrorKind::UnexpectedEof.into());
            }
            y.fill(0.);
            Ok(())
        })
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
        Ok(())
    })
}
