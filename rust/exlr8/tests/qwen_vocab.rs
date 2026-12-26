//! Full vocabulary dimensions in a sparse synthetic file. No model weights.
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Result, Seek, SeekFrom, Write};
use std::path::Path;
use tarnik_exlr8::{qwen4::Vocab, Manifest};
use xxhash_rust::xxh64::xxh64;

const ROWS: usize = 248320;
const H: usize = 2048;
const EMB: &str = "model.language_model.embed_tokens";
const HEAD: &str = "lm_head";

fn profile(size: &str) -> Result<Manifest> {
    Manifest::parse(&serde_json::to_vec(&json!({
        "format":"exlr8-v4-manifest", "set_id":"a".repeat(64),
        "model":"Qwen4MoeForConditionalGeneration", "name":format!("v3-{size}"),
        "dense":{"overrides":[format!("v3-healed-{size}")]},
        "hidden_size":H, "moe_intermediate_size":512, "nh":4, "num_experts":256,
        "requires":{"trellis":["k5 mul1-f16","k6 mul1-f16"],"mixing":"per_projection","stores":[]},
        "layers":{"0":{"gate":5,"up":5,"down":6}}
    }))?)
}

struct Fixture {
    file: File,
    header: Value,
    base: u64,
}

impl Fixture {
    fn new(root: &Path, size: &str) -> Result<Self> {
        let dir = root.join(format!("dense/v3-healed-{size}"));
        fs::create_dir_all(&dir)?;
        let mut file = File::create_new(dir.join("exlr8-vocab.safetensors"))?;
        let mut matrices = json!({
            EMB: {"format":"fp8 row","side":"replicated","solve":"rtn"},
            HEAD: {"format":"int8 g32","side":"replicated","solve":"hessian"}
        });
        if size == "24g" {
            matrices[HEAD] = json!({
                "format":"trellis k6","side":"replicated","rotation":"own","solve":"hessian"
            });
        }
        let mut header = json!({"__metadata__":{
            "format":"exlr8-v2","contents":"vocab","model_type":"qwen4_moe",
            "scheme":"exlr8-e4m3-v2","tensor_prefix":"model.language_model.layers.",
            "matrices":matrices.to_string()
        }});
        let mut end = 0;
        for (name, codes, scales) in [(EMB, "fp8", "scale"), (HEAD, "q8", "s8")] {
            let mut add = |part: &str, dtype: &str, shape: &[usize], size: usize| {
                let start = end;
                end += shape.iter().product::<usize>() * size;
                header[format!("{name}.{part}")] =
                    json!({"dtype":dtype,"shape":shape,"data_offsets":[start,end]});
            };
            add("record", "I64", &[8], 8);
            add("checksum", "U64", &[ROWS / 128], 8);
            if size == "24g" && name == HEAD {
                add("trellis.mul1-f16", "U8", &[ROWS / 128, 196608], 1);
                add("suh", "F16", &[H], 2);
                add("svh", "F16", &[ROWS], 2);
                continue;
            }
            add(codes, if name == EMB { "U8" } else { "I8" }, &[ROWS, H], 1);
            if name == EMB {
                add(scales, "F32", &[ROWS], 4);
            } else {
                add(scales, "F16", &[ROWS, H / 32], 2);
            }
        }
        let mut bytes = serde_json::to_vec(&header)?;
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        file.write_all(&(bytes.len() as u64).to_le_bytes())?;
        file.write_all(&bytes)?;
        let base = file.stream_position()?;
        file.set_len(base + end as u64)?;
        let mut f = Self { file, header, base };
        for name in [EMB, HEAD] {
            f.put(name, "record", 8, &(ROWS as i64).to_le_bytes())?;
            f.put(name, "record", 16, &(H as i64).to_le_bytes())?;
        }
        f.put(EMB, "record", 0, &5i64.to_le_bytes())?;
        if size == "24g" {
            f.put(HEAD, "record", 0, &1i64.to_le_bytes())?;
            f.put(HEAD, "record", 24, &6i64.to_le_bytes())?;
        }
        f.put(HEAD, "record", 56, &1i64.to_le_bytes())?;
        Ok(f)
    }

    fn put(&mut self, name: &str, part: &str, offset: usize, data: &[u8]) -> Result<()> {
        let at = self.header[format!("{name}.{part}")]["data_offsets"][0]
            .as_u64()
            .unwrap();
        self.file
            .seek(SeekFrom::Start(self.base + at + offset as u64))?;
        self.file.write_all(data)
    }

    fn block(&mut self, name: &str, n: usize, data: &[u8]) -> Result<()> {
        let (codes, scales) = if name == EMB {
            ("fp8", "scale")
        } else {
            ("q8", "s8")
        };
        let (q, s) = data.split_at(128 * H);
        self.put(name, codes, n * q.len(), q)?;
        self.put(name, scales, n * s.len(), s)?;
        self.put(name, "checksum", n * 8, &xxh64(data, 0).to_le_bytes())
    }
}

#[test]
fn embeddings_and_streamed_head() -> Result<()> {
    let root = tempfile::tempdir()?;
    let mut f = Fixture::new(root.path(), "32g")?;
    let manifest = profile("32g")?;
    assert!(Vocab::open(root.path(), &profile("24g")?).is_err());
    let mut emb = vec![0; 128 * (H + 4)];
    emb[127 * H..127 * H + 6].copy_from_slice(&[0x01, 0x08, 0x38, 0xc0, 0x7e, 0xfe]);
    emb[128 * H + 127 * 4..].copy_from_slice(&0.5f32.to_le_bytes());
    f.block(EMB, 0, &emb)?;
    let mut head = vec![0; 128 * (H + 128)];
    let checksums = xxh64(&head, 0).to_le_bytes().repeat(ROWS / 128);
    f.put(HEAD, "checksum", 0, &checksums)?;
    head[31] = (-2i8) as u8;
    head[32] = 3;
    head[128 * H..128 * H + 4].copy_from_slice(&[0, 0x38, 0, 0x40]); // 0.5, 2
    f.block(HEAD, 1, &head)?;
    let mut v = Vocab::open(root.path(), &manifest)?;
    assert_eq!(
        &v.embedding(127)?[..6],
        &[1. / 1024., 1. / 128., 0.5, -1., 224., -224.]
    );
    assert!(v.embedding(ROWS as u32).is_err());
    assert!(v.logits(&[0.; H - 1]).is_err());
    let mut x = vec![0.; H];
    x[31] = 3.;
    x[32] = -1.;
    let logits = v.logits(&x)?;
    assert_eq!(logits.len(), ROWS);
    assert_eq!(logits[128], -9.);
    assert_eq!(logits.iter().filter(|&&a| a != 0.).count(), 1);
    f.put(EMB, "fp8", 0, &[1])?;
    assert!(v.embedding(127).is_err());
    f.put(HEAD, "s8", 0, &[1])?;
    assert!(v.logits(&x).is_err());
    fs::rename(
        root.path().join("dense/v3-healed-32g"),
        root.path().join("dense/v3-healed-24g"),
    )?;
    assert!(Vocab::open(root.path(), &profile("24g")?).is_err());
    Ok(())
}

#[test]
fn invalid_records_and_values() -> Result<()> {
    let root = tempfile::tempdir()?;
    let mut f = Fixture::new(root.path(), "32g")?;
    let manifest = profile("32g")?;
    let mut x = vec![0; 128 * (H + 128)];
    let mut bad = vec![0; 128 * (H + 4)];
    bad[0] = 0x7f;
    f.block(EMB, 0, &bad)?;
    x[0] = 128;
    f.block(HEAD, 0, &x)?;
    let mut v = Vocab::open(root.path(), &manifest)?;
    assert!(v.embedding(0).is_err());
    assert!(v.logits(&[0.; H]).unwrap_err().to_string().contains("code"));
    x[0] = 0;
    for bits in [0xbc00u16, 0x7c00, 0x7e00] {
        x[128 * H..128 * H + 2].copy_from_slice(&bits.to_le_bytes());
        f.block(HEAD, 0, &x)?;
        let mut v = Vocab::open(root.path(), &manifest)?;
        assert!(v
            .logits(&[0.; H])
            .unwrap_err()
            .to_string()
            .contains("scale"));
    }
    f.put(HEAD, "record", 0, &11i64.to_le_bytes())?;
    assert!(Vocab::open(root.path(), &manifest).is_err());
    f.put(HEAD, "record", 0, &0i64.to_le_bytes())?;
    f.put(EMB, "record", 8, &1i64.to_le_bytes())?;
    assert!(Vocab::open(root.path(), &manifest).is_err());
    Ok(())
}

#[test]
fn trellis_head_checks_scales_record_and_profile() -> Result<()> {
    let root = tempfile::tempdir()?;
    let mut f = Fixture::new(root.path(), "24g")?;
    let manifest = profile("24g")?;
    // All-zero K6 codes decode to a constant. Two normalized Hadamards leave
    // only the first element of each 128-channel block, multiplied by 128.
    let mut suh = vec![0; 2 * H];
    suh[256..258].copy_from_slice(&0xbc00u16.to_le_bytes());
    let mut svh = vec![0; 256];
    svh[..2].copy_from_slice(&0x3800u16.to_le_bytes());
    let hash = xxh64(&[vec![0; 196608], svh.clone(), suh.clone()].concat(), 0);
    f.put(HEAD, "checksum", 0, &hash.to_le_bytes().repeat(ROWS / 128))?;
    f.put(HEAD, "suh", 0, &suh)?;
    f.put(HEAD, "svh", 0, &svh.repeat(ROWS / 128))?;
    let mut v = Vocab::open(root.path(), &manifest)?;
    let mut x = vec![0.; H];
    x[128] = 1.;
    let y = v.logits(&x)?;
    assert_eq!(y.len(), ROWS);
    for row in y.as_chunks::<128>().0 {
        assert!((row[0] - 510. * 887. / 2048.).abs() < 0.001);
        assert!(row[1..].iter().all(|&v| v == 0.));
    }
    f.put(HEAD, "suh", 0, &[1])?;
    assert!(v.logits(&x).unwrap_err().to_string().contains("checksum"));
    f.put(HEAD, "record", 24, &5i64.to_le_bytes())?;
    assert!(Vocab::open(root.path(), &manifest).is_err());
    f.put(HEAD, "record", 24, &0i64.to_le_bytes())?;
    Vocab::open(root.path(), &manifest)?;
    fs::rename(
        root.path().join("dense/v3-healed-24g"),
        root.path().join("dense/v3-healed-32g"),
    )?;
    assert!(Vocab::open(root.path(), &profile("32g")?).is_err());
    Ok(())
}
