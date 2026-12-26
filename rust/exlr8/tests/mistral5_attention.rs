//! Synthetic, already projected rows. No checkpoint is involved.
use tarnik_exlr8::mistral5::{sparse_index_row, sparse_mqa_row};

type Head = [f32; 256];

#[test]
fn indexer_matches_dense_scores_and_stable_order() {
    let query =
        std::array::from_fn(|h| std::array::from_fn(|d| ((d * (h + 3) + h) % 11) as f32 - 5.));
    // Nineteen distinct scores repeated across the cutoff, including negative scores.
    let keys: Vec<[f32; 128]> = (0..6213)
        .map(|i| std::array::from_fn(|d| ((i * (d + 5) + d) % 19) as f32 - 9.))
        .collect();
    let weights = [3., -2., 5., -7.];
    let mut scores = vec![0.0f64; keys.len()];
    for h in 0..4 {
        for (i, key) in keys.iter().enumerate() {
            let mut dot = 0.0f64;
            for d in 0..128 {
                dot += f64::from(query[h][d]) * f64::from(key[d]);
            }
            if dot > 0. {
                scores[i] += f64::from(weights[h]) * dot / 512f64.sqrt();
            }
        }
    }
    let mut order: Vec<_> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    for pos in [0, 7, 2047, 2048, 2070, 4095, 6212] {
        let expected: Vec<_> = order
            .iter()
            .copied()
            .filter(|&i| i <= pos)
            .take(2048)
            .collect();
        let prefill = sparse_index_row(&query, &keys, &weights, pos).unwrap();
        let decode = sparse_index_row(&query, &keys[..=pos], &weights, pos).unwrap();
        assert_eq!(prefill, expected);
        assert_eq!(decode, expected);
    }
}

#[test]
fn indexer_rejects_invalid_inputs_and_nonfinite_active_scores() {
    let mut q = [[0.; 128]; 4];
    let mut keys = [[1.; 128]; 2];
    let w = [f32::MAX, 0., 0., 0.];
    assert!(sparse_index_row(&q, &[], &w, 0).is_err());
    assert!(sparse_index_row(&q, &keys, &w, usize::MAX).is_err());
    assert!(sparse_index_row(&q, &keys, &[f32::NAN; 4], 0).is_err());
    keys[1][127] = f32::NEG_INFINITY;
    assert!(sparse_index_row(&q, &keys, &w, 1).is_err());
    // The head weight is scaled before multiplication. sqrt(512) lies in (22, 23).
    q[0][0] = 22.;
    assert_eq!(sparse_index_row(&q, &keys, &w, 0).unwrap(), [0]);
    q[0][0] = 23.;
    assert!(sparse_index_row(&q, &keys, &w, 0).is_err());
    q[0][0] = f32::NAN;
    assert!(sparse_index_row(&q, &keys, &w, 0).is_err());
}

#[test]
fn prefill_and_cached_decode_match_a_dense_mask() {
    // Small bounded inputs allow a direct dense softmax in f64, independently
    // of the sparse implementation's running maximum and selected-row loop.
    let row = |i: usize| -> Head {
        std::array::from_fn(|d| (((i + 5) * (d + 7) % 37) as f32 - 18.) / 18.)
    };
    let query = std::array::from_fn(|i| row(i + 1));
    let keys: Vec<_> = (0..9).map(|i| row(i + 11)).collect();
    let values: Vec<_> = (0..9).map(|i| row(2 * i + 17)).collect();
    let selected = [8, 0, 5, 3, 6];
    let mut max_error = 0.0f64;
    for pos in 0..keys.len() {
        let prefill = sparse_mqa_row(&query, &keys, &values, pos, &selected).unwrap();
        let picks: Vec<_> = selected.into_iter().rev().filter(|&i| i <= pos).collect();
        let decode = sparse_mqa_row(&query, &keys[..=pos], &values[..=pos], pos, &picks).unwrap();
        assert_eq!(prefill, decode);
        for (q, y) in query.iter().zip(prefill) {
            let scores: Vec<_> = keys
                .iter()
                .enumerate()
                .map(|(i, key)| {
                    if i > pos || !selected.contains(&i) {
                        return 0.;
                    }
                    let mut logit = 0.;
                    for d in 0..256 {
                        logit += f64::from(q[d]) * f64::from(key[d]) / 16.;
                    }
                    logit.exp()
                })
                .collect();
            let mass = scores.iter().sum::<f64>();
            for (d, actual) in y.into_iter().enumerate() {
                let expected = (0..keys.len())
                    .map(|i| (scores[i] / mass) * f64::from(values[i][d]))
                    .sum::<f64>();
                let error = (f64::from(actual) - expected).abs();
                assert!(error < 1e-7, "position {pos} dimension {d} error {error}");
                max_error = max_error.max(error);
            }
        }
    }
    println!("dense mask, 9 rows × 16 heads × 256 values, max_abs={max_error:e}");
}

#[test]
fn query_heads_share_one_kv_and_extreme_logits_stay_finite() {
    let mut query = [[0.; 256]; 16];
    query[0][0] = 16.;
    query[1][0] = -16.;
    query[2][1] = f32::MAX;
    query[3][1] = -f32::MAX;
    let mut keys = [[0.; 256]; 2];
    keys[1][0] = 1.;
    keys[1][1] = f32::MAX;
    let values = [[0.; 256], [1.; 256]];
    let y = sparse_mqa_row(&query, &keys, &values, 1, &[1, 0]).unwrap();
    assert!((y[0][0] - 0.7310586).abs() < 1e-7);
    assert!((y[1][0] - 0.26894143).abs() < 1e-7);
    assert_eq!(y[2], values[1]);
    assert_eq!(y[3], values[0]);
    assert_eq!(y[4], [0.5; 256]);
}

#[test]
fn bounds_the_selected_count_not_the_cache_length() {
    let query = [[0.; 256]; 16];
    let keys = vec![[0.; 256]; 2049];
    let mut values = keys.clone();
    values[0].fill(1e6); // deliberately not selected
    values[2048].fill(2048.);
    let mut index_keys = vec![[0.; 128]; 2049];
    for (i, row) in index_keys.iter_mut().enumerate() {
        row[0] = i as f32;
    }
    let mut ids = sparse_index_row(&[[1.; 128]; 4], &index_keys, &[1.; 4], 2048).unwrap();
    assert!(ids.iter().copied().eq((1..=2048).rev()));
    let y = sparse_mqa_row(&query, &keys, &values, 2048, &ids).unwrap();
    assert_eq!(y, [[1.; 256]; 16]);
    ids.push(0);
    assert!(sparse_mqa_row(&query, &keys, &values, 2048, &ids).is_err());
}

#[test]
fn malformed_or_nonfinite_active_rows_are_rejected() {
    let mut q = [[0.; 256]; 16];
    let mut kv = [[1.; 256]; 2];
    for ids in [&[][..], &[1], &[0, 0], &[0, 2], &[usize::MAX]] {
        assert!(sparse_mqa_row(&q, &kv, &kv, 0, ids).is_err());
    }
    assert!(sparse_mqa_row(&q, &kv, &kv, 2, &[0]).is_err());
    assert!(sparse_mqa_row(&q, &kv, &kv[..1], 0, &[0]).is_err());
    assert!(sparse_mqa_row(&q, &[], &[], 0, &[0]).is_err());
    kv[1][15] = f32::NAN;
    assert!(sparse_mqa_row(&q, &kv, &kv, 0, &[0, 1]).is_ok());
    assert!(sparse_mqa_row(&q, &kv, &kv, 1, &[0]).is_ok());
    assert!(sparse_mqa_row(&q, &kv, &kv, 1, &[1]).is_err());
    q[15][255] = f32::INFINITY;
    assert!(sparse_mqa_row(&q, &kv, &kv, 0, &[0]).is_err());
}
