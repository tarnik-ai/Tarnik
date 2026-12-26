//! Analytic f64 reference for sparse maps stored in native-size dense matrices.
use std::io::Result;
use tarnik_exlr8::mistral5::{MqaCache, MqaWeights};
const H: usize = 3072;
const Q: usize = 4096;

fn fixture(test: impl FnOnce(MqaWeights<'_>) -> Result<()>) -> Result<()> {
    let mut wq = vec![0.; H * Q];
    let mut wk = vec![0.; H * 256];
    let mut wv = vec![0.; H * 256];
    let mut wo = vec![0.; Q * H];
    for h in 0..16 {
        wq[h * 256] = (h + 1) as f32 / 2.;
        wq[(H - 1) * Q + h * 256 + 255] = -0.5;
    }
    wk[256] = 1.;
    wk[2 * 256 + 255] = 1.;
    wv[3 * 256] = 1.;
    wv[8 * 256 + 255] = 1.;
    for j in 0..H {
        let row = (j % 16) * 256 + (j / 16 % 2) * 255;
        wo[row * H + j] = 1.;
    }

    let mut index_wq = vec![0.; H * 512];
    let mut index_wk = vec![0.; H * 128];
    let mut weights_proj = vec![0.; H * 4];
    for h in 0..4 {
        index_wq[(4 + h) * 512 + h * 128 + h] = 1.;
        weights_proj[(12 + h) * 4 + h] = 1.;
    }
    for j in 0..128 {
        index_wk[9 * 128 + j] = ((j % 7) as f32 - 3.) / 2048.;
        index_wk[10 * 128 + j] = 1. / 512.;
    }
    test(MqaWeights {
        wq: &wq,
        wk: &wk,
        wv: &wv,
        wo: &wo,
        index_wq: &index_wq,
        index_wk: &index_wk,
        weights_proj: &weights_proj,
        q_gain: &[0.75; H],
        q_bias: &[0.25; H],
        k_gain: &[0.5; 128],
        k_bias: &[-0.25; 128],
    })
}

fn input(t: usize) -> Vec<f32> {
    let mut x: Vec<_> = (0..H)
        .map(|i| ((i * 7 + t * 5) % 29) as f32 / 8. - 0.5)
        .collect();
    x[4..8].copy_from_slice(&[1.5, -0.5, 0.25, 1.75]);
    x[12..16].copy_from_slice(&[1., -0.75, 1.25, -1.]);
    x
}

// Independent variance from first and second moments.
fn norm(x: &[f64], gain: f64, bias: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| v * v).sum::<f64>() / n - mean * mean;
    x.iter()
        .map(|v| (v - mean) * gain / (var + 1e-6).sqrt() + bias)
        .collect()
}

fn expected(cache: &MqaCache, x: &[f32]) -> Vec<f64> {
    let x: Vec<_> = x.iter().copied().map(f64::from).collect();
    let q = norm(&x, 0.75, 0.25);
    let mut scores: Vec<_> = cache
        .index_keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let score = (0..4)
                .map(|h| (q[4 + h] * f64::from(k[h])).max(0.) * x[12 + h])
                .sum::<f64>();
            (i, score)
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores.truncate(2048);
    let heads: [[f64; 2]; 16] = std::array::from_fn(|h| {
        let mut sum = [0.; 2];
        let mut z = 0.;
        for &(id, _) in &scores {
            let key = cache.keys[id];
            let attention =
                (x[0] * (h + 1) as f64 * f64::from(key[0]) - x[H - 1] * f64::from(key[255])) / 32.;
            let a = attention.exp();
            z += a;
            sum[0] += a * f64::from(cache.values[id][0]);
            sum[1] += a * f64::from(cache.values[id][255]);
        }
        sum.map(|v| v / z)
    });
    (0..H).map(|i| heads[i % 16][i / 16 % 2]).collect()
}

fn check(cache: &mut MqaCache, w: MqaWeights<'_>, t: usize) -> Result<()> {
    let x = input(t);
    let y = cache.step(t, &x, w)?;
    assert_eq!(
        (cache.keys.len(), cache.values.len(), cache.index_keys.len()),
        (t + 1, t + 1, t + 1)
    );
    let mut key = [0.; 256];
    key[0] = x[1];
    key[255] = x[2];
    let mut value = [0.; 256];
    value[0] = x[3];
    value[255] = x[8];
    assert_eq!(cache.keys[t], key);
    assert_eq!(cache.values[t], value);
    let ik: Vec<_> = (0..128)
        .map(|j| f64::from(x[9]) * ((j % 7) as f64 - 3.) / 2048. + f64::from(x[10]) / 512.)
        .collect();
    let compare = |values: &[f32], reference: Vec<f64>| {
        assert_eq!(values.len(), reference.len());
        let mut worst = 0f64;
        for (&a, b) in values.iter().zip(reference) {
            let error = (f64::from(a) - b).abs();
            assert!(error < 1e-6, "t={t} {a} vs {b}");
            worst = worst.max(error);
        }
        worst
    };
    let index = compare(&cache.index_keys[t], norm(&ik, 0.5, -0.25));
    let output = compare(&y, expected(cache, &x));
    println!("MQA position={t} index_max_abs={index:.8e} output_max_abs={output:.8e}");
    Ok(())
}

#[test]
fn native_projections_append_and_select_the_causal_prefix() -> Result<()> {
    fixture(|w| {
        let mut cache = MqaCache::default();
        for t in 0..4 {
            check(&mut cache, w, t)?;
        }
        // Seed projected rows across the sparse cutoff without thousands
        // of unrelated dense products. Vary keys and values independently.
        const LAST: usize = 2062;
        for i in 4..LAST {
            let mut key = [0.; 256];
            key[0] = (i % 7) as f32 / 4.;
            key[255] = (i % 5) as f32 / 2.;
            let mut value = [0.; 256];
            value[0] = (i % 31) as f32 - 15.;
            value[255] = (i % 17) as f32 - 8.;
            let mut index = [0.; 128];
            for (d, v) in index[..4].iter_mut().enumerate() {
                *v = ((i * (73 + 19 * d) + 57 * d) % 2081) as f32 / 512. - 2.;
            }
            cache.keys.push(key);
            cache.values.push(value);
            cache.index_keys.push(index);
        }
        check(&mut cache, w, LAST)
    })
}

#[test]
fn rejects_failed_steps_without_changing_any_cached_row() -> Result<()> {
    fixture(|w| {
        let mut cache = MqaCache::default();
        cache.step(0, &input(0), w)?;
        let prefix = cache.clone();
        let x = input(1);
        assert!(cache.step(0, &x, w).is_err());
        assert!(cache.step(2, &x, w).is_err());
        assert!(cache.step(1, &x[1..], w).is_err());
        assert!(cache.step(1, &x, MqaWeights { q_bias: &[], ..w }).is_err());
        // Force an error after all three current rows have been appended.
        let mut bad = vec![0.; H * Q];
        bad[0] = f32::NAN;
        let err = cache.step(1, &x, MqaWeights { wo: &bad, ..w }).unwrap_err();
        assert!(err.to_string().contains("nonfinite"), "{err}");
        assert_eq!(cache, prefix);
        check(&mut cache, w, 1)?;
        cache.values.pop();
        assert!(cache.step(2, &input(2), w).is_err());
        Ok(())
    })
}
