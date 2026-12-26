use std::array::from_fn;
use tarnik_exlr8::mistral5::{gdp_head_step, GdpHeadInput};

fn sample(t: usize) -> GdpHeadInput {
    let x = |i: usize| (((i + 17) * (t + 7) % 103) as f32 - 51.) / 53.;
    GdpHeadInput {
        query: from_fn(x),
        keys: from_fn(|n| from_fn(|i| x(i + 23 * n + 3))),
        values: from_fn(|n| from_fn(|j| x(7 * j + 19 * n))),
        beta_logits: from_fn(|n| x(9 * n) * 3.),
        decay_logit: x(2),
        gate: from_fn(|i| x(3 * i + 5)),
    }
}

#[test]
fn recurrent_state_matches_explicit_f64_matrix_products() {
    let mut state = [[0.; 64]; 128];
    let mut dense = vec![[0.0f64; 64]; 128];
    let norm = from_fn(|j| (j as f32 - 29.) / 31.);
    let (a_log, bias) = (-0.5, 0.125);
    let (mut max_state, mut max_out) = (0.0f64, 0.0f64);
    for t in 0..6 {
        let x = sample(t);
        let actual = gdp_head_step(&mut state, &x, a_log, bias, &norm).unwrap();
        let dt = f64::from(x.decay_logit) + f64::from(bias);
        let fade = (-f64::from(a_log).exp() * dt.exp().ln_1p()).exp();
        for v in dense.iter_mut().flatten() {
            *v *= fade;
        }
        for m in 0..3 {
            // Multiply (I - beta k k^T) S, then add beta k v^T.
            let raw = x.keys[m].map(f64::from);
            let length = (raw.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
            let k = raw.map(|v| v / length);
            let beta = 1. / (1. + (-f64::from(x.beta_logits[m])).exp());
            let mut product = vec![[0.; 64]; 128];
            for (i, row) in product.iter_mut().enumerate() {
                for (n, old) in dense.iter().enumerate() {
                    let factor = f64::from(i == n) - beta * k[i] * k[n];
                    for j in 0..64 {
                        row[j] += factor * old[j];
                    }
                }
                for (v, &z) in row.iter_mut().zip(&x.values[m]) {
                    *v += beta * k[i] * f64::from(z);
                }
            }
            dense = product;
        }
        for (&v, &expected) in state.iter().flatten().zip(dense.iter().flatten()) {
            let error = (f64::from(v) - expected).abs();
            assert!(error < 1e-6, "token {t} state error {error}");
            max_state = max_state.max(error);
        }
        let q = x.query.map(f64::from);
        let divisor = (128. * (q.iter().map(|v| v * v).sum::<f64>() + 1e-6)).sqrt();
        let mut gated = [0.; 64];
        for (j, y) in gated.iter_mut().enumerate() {
            let dot = (0..128).map(|i| q[i] * dense[i][j]).sum::<f64>();
            let g = f64::from(x.gate[j]);
            *y = dot / divisor * g / (1. + (-g).exp());
        }
        let denom = (gated.iter().map(|v| v * v).sum::<f64>() / 64. + 1e-5).sqrt();
        for j in 0..64 {
            let expected = gated[j] * f64::from(norm[j]) / denom;
            let error = (f64::from(actual[j]) - expected).abs();
            assert!(error < 5e-6, "token {t} output {j} error {error}");
            max_out = max_out.max(error);
        }
    }
    println!("6 GDP rows, max_abs state={max_state:e} output={max_out:e}");
}

#[test]
fn three_updates_on_one_axis_apply_decay_once() {
    // A single 0.001 component gives squared length equal to the L2 epsilon.
    // Thus k=1/sqrt(2), q_scaled=1/16 and beta=1/2 for every update.
    let mut x = GdpHeadInput {
        query: [0.; 128],
        keys: [[0.; 128]; 3],
        values: [[0.; 64]; 3],
        beta_logits: [0.; 3],
        decay_logit: 0.,
        gate: [-1.; 64],
    };
    x.query[0] = 0.001;
    for (n, v) in [1., -2., 3.].into_iter().enumerate() {
        x.keys[n][0] = 0.001;
        x.values[n][0] = v;
    }
    let mut state = [[0.; 64]; 128];
    state[0][0] = 4.;
    state[127][63] = 6.;
    let y = gdp_head_step(&mut state, &x, 0., 0., &[2.; 64]).unwrap();
    let s = 2. * 0.75f32.powi(3) + (0.75f32.powi(2) - 1.5 + 3.) / (2. * 2f32.sqrt());
    assert!((state[0][0] - s).abs() < 1e-6);
    assert_eq!(state[127][63], 3.);
    let gated = -s / 16. / (1. + 1f32.exp());
    assert!((y[0] - 2. * gated / (gated * gated / 64. + 1e-5).sqrt()).abs() < 2e-6);
    assert_eq!(y[1..], [0.; 63]);
}

#[test]
fn f32_column_reductions_preserve_key_order() {
    let mut x = sample(0);
    x.query.fill(1.);
    x.keys = [[0.; 128]; 3];
    x.decay_logit = -1000.;
    x.gate.fill(1.);
    let mut state = [[0.; 64]; 128];
    state[0][0] = 67_108_864.;
    state[1][0] = 1.;
    state[2][0] = -state[0][0];
    // The small middle term is lost in f32. A wider sum would retain it.
    assert_eq!(
        gdp_head_step(&mut state, &x, 0., 0., &[1.; 64]).unwrap(),
        [0.; 64]
    );
    // A very large positive decay logit must fade the state without overflowing softplus.
    x.decay_logit = 1000.;
    gdp_head_step(&mut state, &x, 0., 0., &[1.; 64]).unwrap();
    assert_eq!(state, [[0.; 64]; 128]);
}

#[test]
fn invalid_steps_do_not_change_the_cache() {
    let mut state = [[0.25; 64]; 128];
    let mut x = sample(4);
    let mut norm = [1.; 64];
    let before = state;
    for (a, b) in [(f32::NEG_INFINITY, 0.), (0., f32::NAN), (100., 1.)] {
        assert!(gdp_head_step(&mut state, &x, a, b, &norm).is_err());
    }
    x.beta_logits[2] = f32::INFINITY;
    assert!(gdp_head_step(&mut state, &x, 0., 0., &norm).is_err());
    x = sample(4);
    x.keys[2][127] = f32::MAX;
    assert!(gdp_head_step(&mut state, &x, 0., 0., &norm).is_err());
    x = sample(4);
    x.values[2][63] = f32::NAN;
    assert!(gdp_head_step(&mut state, &x, 0., 0., &norm).is_err());
    norm[63] = f32::INFINITY;
    assert!(gdp_head_step(&mut state, &sample(4), 0., 0., &norm).is_err());
    assert_eq!(state, before);
}
