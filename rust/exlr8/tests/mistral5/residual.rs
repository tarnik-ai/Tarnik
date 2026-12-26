//! Four periodic coordinates keep the independent f64 stream oracle small.
use super::{ffn::with_input, params, Layout};
use std::io::{ErrorKind, Result};
use tarnik_exlr8::mistral5::{
    dense_ffn, ffn, sparse_index_row, sparse_mqa_row, Connection, FfnInputs, Readout, Sublayer::*,
};

const H: usize = 3072;
const D: usize = 12288;

fn layout() -> Layout {
    Layout::from_params(&serde_json::to_vec(&params()).unwrap()).unwrap()
}

fn plan<'a>(layout: &Layout, gain: &'a [f32]) -> Vec<Connection<'a>> {
    layout
        .sublayers()
        .iter()
        .enumerate()
        .map(|(i, &sublayer)| Connection {
            sublayer,
            read: Readout {
                logits: [-1.25, 0.5, 1.75],
                gain,
            },
            write_logits: [-0.5, (i % 3) as f32 - 1., 1.25],
            retention_logits: [0.5, -2., 1.],
            shortcut: matches!(sublayer, Routed(_)).then_some(Readout {
                logits: [1.5, -1., -0.25],
                gain,
            }),
        })
        .collect()
}

type Streams = [[f64; 4]; 3];

fn read(r: Readout<'_>, s: Streams) -> [f64; 4] {
    let logits = r.logits.map(|x| 0.5 + 0.5 * (f64::from(x) / 2.).tanh());
    let mut y = [0.; 4];
    for (j, v) in y.iter_mut().enumerate() {
        *v = (0..3).map(|a| s[a][j] * logits[a]).sum();
    }
    let rms = (y.iter().map(|x| x * x).sum::<f64>() / 4. + 1e-5).sqrt();
    std::array::from_fn(|j| y[j] * f64::from(r.gain[j]) / rms)
}

#[test]
fn all_sublayers_read_the_correct_stream_snapshot() -> Result<()> {
    let layout = layout();
    let steps = layout.sublayers();
    assert_eq!(steps.len(), 72);
    assert_eq!(&steps[..4], &[Gdp(0), Dense(1), Gdp(2), Dense(3)]);
    assert_eq!(&steps[48..50], &[SparseMqa(48), Routed(48)]);
    assert_eq!(&steps[70..], &[Gdp(70), Gdp(71)]);
    let gain = [1., 0.75, -0.625, 1.125].repeat(H / 4);
    let connections = plan(&layout, &gain);
    let final_read = Readout {
        logits: [2., 0., -3.],
        gain: &gain,
    };
    let embedding = [0.0002, -0.0005, 0.0015, -0.002f32];
    let mut streams = [embedding.map(f64::from); 3];
    let mut before = streams;
    let mut i = 0;
    let mut seen = 0;
    let mut worst = 0.0f64;
    let mut compare = |actual: &[f32], expected: [f64; 4]| {
        assert_eq!(actual.len(), H);
        for (j, v) in actual.iter().enumerate() {
            let diff = (f64::from(*v) - expected[j % 4]).abs();
            assert!(diff < 3e-6, "{v} vs {}", expected[j % 4]);
            worst = worst.max(diff);
        }
        seen += actual.len();
    };
    let out = layout.wide_row(
        &embedding.repeat(H / 4),
        &connections,
        final_read,
        |step, x, shortcut| {
            let c = connections[i];
            assert_eq!(step, c.sublayer);
            compare(x, read(c.read, streams));
            if let Some(r) = c.shortcut {
                compare(shortcut.unwrap(), read(r, before));
            } else {
                assert!(shortcut.is_none());
            }
            before = streams;
            let y = [
                0.012,
                -0.001 * (i % 9) as f32,
                0.003 * (i % 4) as f32,
                -0.008,
            ];
            for (s, row) in streams.iter_mut().enumerate() {
                let keep = 0.95 + 0.05 * (f64::from(c.retention_logits[s]) / 2.).tanh();
                let add = 1.0 + (f64::from(c.write_logits[s]) / 2.).tanh();
                for (v, delta) in row.iter_mut().zip(y) {
                    *v = keep * *v + add * f64::from(delta);
                }
            }
            i += 1;
            Ok(y.repeat(H / 4))
        },
    )?;
    compare(&out, read(final_read, streams));
    assert_eq!((i, seen), (72, 101 * H));
    println!("wide residual values={seen} max_abs={worst:.9e}");
    Ok(())
}

#[test]
fn rejects_bad_plans_before_updates_and_stops_on_bad_results() {
    let layout = layout();
    let gain = vec![1.; H];
    let mut ops = plan(&layout, &gain);
    let final_read = ops[0].read;
    let reject = |steps: &[Connection<'_>]| {
        assert!(layout
            .wide_row(&gain, steps, final_read, |_, _, _| panic!("early callback"))
            .is_err());
    };
    reject(&ops[1..]);
    ops.swap(70, 71);
    reject(&ops);
    ops.swap(70, 71);
    ops[71].read.gain = &gain[1..];
    reject(&ops);
    ops[71].read = final_read;
    let saved = ops[49].shortcut.take();
    reject(&ops);
    ops[49].shortcut = saved;
    ops[48].shortcut = saved;
    reject(&ops);
    ops[48].shortcut = None;
    ops[71].retention_logits[1] = f32::INFINITY;
    reject(&ops);
    ops[71].retention_logits[1] = 0.;
    for result in [vec![0.; H - 1], vec![f32::NAN; H], vec![f32::MAX; H]] {
        let mut n = 0;
        assert!(layout
            .wide_row(&gain, &ops, final_read, |_, _, _| {
                n += 1;
                Ok(result.clone())
            })
            .is_err());
        assert_eq!(n, 1);
    }
    let err = layout
        .wide_row(&gain, &ops, final_read, |_, _, _| {
            Err(ErrorKind::UnexpectedEof.into())
        })
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    assert!(dense_ffn(&gain, &[], &[]).is_err());
}

#[test]
fn connects_dense_sparse_mqa_and_routed_updates() -> Result<()> {
    let layout = layout();
    let gain = vec![1.; H];
    let ops = plan(&layout, &gain);
    let embedding = [0.75f32, -1.25, 0.25, -0.125].repeat(H / 4);
    let mut visits = [0; 3];
    with_input(|expert| {
        let out = layout.wide_row(
            &embedding,
            &ops,
            ops[0].read,
            |layer, x, short| match layer {
                Dense(1) => {
                    visits[0] += 1;
                    // Two sparse synthetic maps in native dense buffers.
                    let mut w1 = vec![0.; H * D];
                    let mut w2 = vec![0.; D * H];
                    // The input repeats every four lanes. Exercise both ends
                    // of each matrix while writing only a few pages.
                    for (row, mid) in [(0, 0), (1, 1), (2, 2), (H - 1, D - 1)] {
                        w1[row * D + mid] = 16.;
                        for j in (row % 4..H).step_by(4) {
                            w2[mid * H + (j + 1) % H] = 1. / 128.;
                        }
                    }
                    let y = dense_ffn(x, &w1, &w2)?;
                    let mut max = 0.0f64;
                    for (j, &v) in x.iter().enumerate() {
                        let expected = 2. * f64::from(v).max(0.).tanh().powi(2);
                        max = max.max((expected - f64::from(y[(j + 1) % H])).abs());
                    }
                    println!("dense FFN {H} outputs max_abs={max:.9e}");
                    assert!(max < 1e-6);
                    Ok(y)
                }
                SparseMqa(48) => {
                    visits[1] += 1;
                    let positions = sparse_index_row(&[[0.; 128]; 4], &[[0.; 128]], &[1.; 4], 0)?;
                    let values = [x[..256].try_into().unwrap()];
                    let heads =
                        sparse_mqa_row(&[[0.; 256]; 16], &[[0.; 256]], &values, 0, &positions)?;
                    // Synthetic output projection selects the first 3072 lanes.
                    Ok(heads.as_flattened()[..H].to_vec())
                }
                Routed(48) => {
                    visits[2] += 1;
                    let input = FfnInputs {
                        shortcut: short.unwrap(),
                        hidden: x,
                        ..expert
                    };
                    ffn(input, |_, _, src, dst| {
                        for (i, v) in dst.iter_mut().enumerate() {
                            *v = src[i % src.len()] / 8.;
                        }
                        Ok(())
                    })
                }
                _ => Ok(vec![0.; H]),
            },
        )?;
        assert!(out.iter().all(|v| v.is_finite()));
        assert_eq!(visits, [1, 1, 1]);
        Ok(())
    })
}
