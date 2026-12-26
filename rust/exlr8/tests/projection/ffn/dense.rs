//! Compact synthetic dense overrides with real router and shared FFN dimensions.
use super::*;
use tarnik_exlr8::qwen4::DenseLayer;

fn fixture(root: &std::path::Path, size: &str, bad: bool) -> Result<()> {
    let dir = root.join("dense").join(format!("v3-healed-{size}"));
    fs::create_dir_all(&dir)?;
    let mut header = json!({"__metadata__":{"format":"exlr8-v2","contents":"dense"}});
    let meta = &mut header["__metadata__"];
    if size == "24g" {
        meta["scheme"] = json!("exlr8-e4m3-v2");
        meta["model_type"] = json!("qwen4_moe");
        meta["tensor_prefix"] = json!("model.language_model.layers.");
        meta["matrices"] = json!("{}");
    } else {
        meta["source"] = json!("Qwen/Qwen4-35B-A3B");
    }
    let mut data = vec![0; 8];
    // Unrelated non-BF16 metadata in the same physical file.
    header["other"] = json!({"dtype":"I64","shape":[1],"data_offsets":[0,8]});
    let mut add = |key: &str, shape: [usize; 2], entries: &[(usize, f32)]| {
        let start = data.len();
        let end = start + shape[0] * shape[1] * 2;
        data.resize(end, 0u8);
        for &(j, v) in entries {
            let off = start + j * 2;
            data[off..off + 2].copy_from_slice(&v.to_le_bytes()[2..]);
        }
        let dtype = if bad && key == "gate" { "F16" } else { "BF16" };
        header[format!("model.language_model.layers.5.mlp.{key}.weight")] =
            json!({"shape":shape, "dtype":dtype, "data_offsets":[start,end]});
    };
    let router = IDS
        .iter()
        .enumerate()
        .map(|(i, &id)| (id * H, (i + 1) as f32))
        .collect::<Vec<_>>();
    add("gate", [N, H], &router);
    add("shared_expert_gate", [1, H], &[(1, -1.)]);
    add("shared_expert.gate_proj", [I, H], &[(H + 1, 2.)]);
    add("shared_expert.up_proj", [I, H], &[(H + 2, -0.5)]);
    add("shared_expert.down_proj", [H, I], &[(I * 3 + 1, 1.5)]);
    let mut bytes = serde_json::to_vec(&header)?;
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    let mut file = fs::File::create(dir.join("exlr8-dense.safetensors"))?;
    file.write_all(&(bytes.len() as u64).to_le_bytes())?;
    file.write_all(&bytes)?;
    file.write_all(&data)
}

#[test]
fn dense_overrides_feed_the_routed_block() -> Result<()> {
    for (size, plan) in [("24g", HALF), ("32g", &[[5., 5., 6.]][..])] {
        let root = tempfile::tempdir()?;
        let mut files = layer(plan)?;
        fs::create_dir(root.path().join("dense"))?;
        fs::write(root.path().join("dense/exlr8-dense.safetensors"), b"")?;
        assert!(matches!(
            DenseLayer::open(root.path(), &files.manifest, 5),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound
        ));
        fixture(root.path(), size, false)?;
        let dense = DenseLayer::open(root.path(), &files.manifest, 5)?;
        let mut x: Vec<_> = (0..H).map(activation).collect();
        x[..3].copy_from_slice(&[1., 0.5, -1.]);
        let out = dense.mix(&mut files.index, &mut files.codes, &x)?;
        let mut expected = vec![0.; H];
        let total: f64 = (1..=8).map(|i| f64::from(i).exp()).sum();
        for (i, id) in IDS.into_iter().enumerate() {
            let routed = dense_expert(&files.manifest, id, &x);
            let weight = ((i + 1) as f64).exp() / total;
            for (y, v) in expected.iter_mut().zip(routed) {
                *y += weight * v;
            }
        }
        expected[3] += 1.5 * 0.5 / (1. + (-1f64).exp()) / (1. + 0.5f64.exp());
        compare(size, &out, &expected);
        assert!(dense
            .mix(&mut files.index, &mut files.codes, &x[1..])
            .is_err());
        fixture(root.path(), size, true)?;
        assert!(DenseLayer::open(root.path(), &files.manifest, 5).is_err());
    }
    Ok(())
}
