use std::fs::{self, File};
use std::io::{BufRead, Read};
#[cfg(target_os = "linux")]
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::Command;
use tarnik_hostio::{Format, ModelFile, PLE_TENSOR, preflight};

struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Self {
        let mut path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&path).unwrap();
        path.push(format!("hostio-{}-{name}", std::process::id()));
        File::create_new(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn put<const N: usize>(data: &mut [u8], at: usize, raw: [u8; N]) {
    data[at..at + N].copy_from_slice(&raw);
}

// Binary-equivalent to the two-entry Q4IQ fixture in tests/test_gguf_trunk.cpp.
fn flat() -> Vec<u8> {
    let mut v = vec![0; 576];
    put(&mut v, 0, 0x31514934514E434Eu64.to_le_bytes());
    put(&mut v, 8, 1u32.to_le_bytes());
    put(&mut v, 12, 2u32.to_le_bytes());
    put(&mut v, 16, 448u64.to_le_bytes());
    put(&mut v, 24, 576u64.to_le_bytes());
    for (base, name, pos, size, dtype, rows) in [
        (32, "matrix", 448u64, 34u64, 8u32, 1u64),
        (216, "L0.moe.blobs", 512, 64, 18, 2),
    ] {
        v[base..base + name.len()].copy_from_slice(name.as_bytes());
        put(&mut v, base + 128, pos.to_le_bytes());
        put(&mut v, base + 136, size.to_le_bytes());
        put(&mut v, base + 144, dtype.to_le_bytes());
        put(&mut v, base + 148, 2u32.to_le_bytes());
        put(&mut v, base + 152, rows.to_le_bytes());
        put(&mut v, base + 160, 32u64.to_le_bytes());
    }
    for (i, b) in v[448..].iter_mut().enumerate() {
        *b = i as u8;
    }
    v
}

fn iq_cases() -> Vec<Vec<u8>> {
    let mut cases = vec![flat()];
    for (at, value) in [
        (0, 0u64),
        (16, 399),
        (24, 577),
        (160, 447),
        (160, u64::MAX),
        (168, u64::MAX),
        (184, u64::MAX),
        (184, i64::MAX as u64),
        (192, 31),
        (168, 35),
    ] {
        let mut v = flat();
        put(&mut v, at, value.to_le_bytes());
        cases.push(v);
    }
    for (at, value) in [
        (8, 2u32),
        (12, u32::MAX),
        (12, 0),
        (180, 5),
        (176, u32::MAX),
    ] {
        let mut v = flat();
        put(&mut v, at, value.to_le_bytes());
        cases.push(v);
    }
    for name in ["", "L0.moe.blobs", "L0.moe.meta", "cvec.scales"] {
        let mut v = flat();
        v[32..160].fill(0);
        v[32..32 + name.len()].copy_from_slice(name.as_bytes());
        cases.push(v);
    }
    let mut v = flat();
    v[32..160].fill(b'x');
    cases.push(v);
    cases
}

#[test]
fn flat_table_bounds_and_quantized_rows() {
    let tmp = Temp::new("iq");
    for (n, data) in iq_cases().into_iter().enumerate() {
        fs::write(&tmp.0, data).unwrap();
        let parsed = ModelFile::open(&tmp.0);
        if n != 0 {
            assert!(parsed.is_err(), "accepted malformed case {n}");
            continue;
        }
        let mut m = parsed.unwrap();
        assert_eq!(m.format(), Format::Q4IQ);
        assert_eq!(m.tensor("matrix").unwrap().row_bytes, Some(34));
        let mut row = [0; 32];
        m.read_row("L0.moe.blobs", 1, &mut row).unwrap();
        assert_eq!(row, std::array::from_fn(|i| (96 + i) as u8));
        assert!(m.read_row("matrix", 0, &mut row).is_err());
        assert!(m.read_row("L0.moe.blobs", 2, &mut row).is_err());
        assert!(m.read_row("L0.moe.blobs", u64::MAX, &mut row).is_err());
        assert!(m.read_tensor_at("matrix", 33, &mut [0; 2]).is_err());
        assert!(m.read_tensor_at("missing", 0, &mut []).is_err());
        m.read_tensor_at("matrix", 34, &mut []).unwrap();
    }
}

#[test]
fn q4b_uses_distinct_dtype_codes_and_checks_actual_extent() {
    let tmp = Temp::new("q4b");
    let mut data = flat();
    put(&mut data, 0, 0x314234514A53434Eu64.to_le_bytes());
    put(&mut data, 176, 0u32.to_le_bytes()); // BF16
    put(&mut data, 192, 17u64.to_le_bytes());
    put(&mut data, 216 + 144, 3u32.to_le_bytes()); // packed NVFP4 bytes
    fs::write(&tmp.0, &data).unwrap();
    let mut m = ModelFile::open(&tmp.0).unwrap();
    assert_eq!(m.format(), Format::Q4B);
    let mut bytes = [0; 2];
    m.read_tensor_at("matrix", 32, &mut bytes).unwrap();
    assert_eq!(bytes, [32, 33]);
    drop(m);
    // A zero-rank scale in a Q4B container still has one element.
    put(&mut data, 168, 2u64.to_le_bytes());
    put(&mut data, 180, 0u32.to_le_bytes());
    fs::write(&tmp.0, &data).unwrap();
    let mut scalar = ModelFile::open(&tmp.0).unwrap();
    scalar.read_row("matrix", 0, &mut bytes).unwrap();
    assert_eq!(bytes, [0, 1]);
    drop(scalar);
    // An aligned header cannot make an unaligned device tensor safe.
    put(&mut data, 160, 449u64.to_le_bytes());
    fs::write(&tmp.0, &data).unwrap();
    assert!(ModelFile::open(&tmp.0).is_err());
    put(&mut data, 160, 448u64.to_le_bytes());
    put(&mut data, 216 + 128, 448u64.to_le_bytes());
    fs::write(&tmp.0, &data).unwrap();
    assert!(ModelFile::open(&tmp.0).is_err());
}

fn gguf(name: &str, version: u32, dtype: u32, rows: u64) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    v.extend(version.to_le_bytes());
    v.extend(1u64.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    v.extend((name.len() as u64).to_le_bytes());
    v.extend(name.as_bytes());
    v.extend(2u32.to_le_bytes());
    v.extend(128u64.to_le_bytes());
    v.extend(rows.to_le_bytes());
    v.extend(dtype.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    v.resize(v.len().div_ceil(32) * 32, 0);
    v
}

#[test]
fn rejects_invalid_gguf_rank_lengths_and_nested_metadata() {
    let tmp = Temp::new("bad-gguf");
    let rejects = |bytes: &[u8]| {
        fs::write(&tmp.0, bytes).unwrap();
        assert!(ModelFile::open(&tmp.0).is_err());
    };
    let mut valid = gguf("x", 3, 8, 1);
    valid.extend([0; 136]);
    let mut rank_five = valid.clone();
    put(&mut rank_five, 33, 5u32.to_le_bytes());
    rejects(&rank_five);
    for n in [0, 3, 10, 24, 33, 40, 64, valid.len() - 1] {
        rejects(&valid[..n]);
    }
    for (offset, value) in [
        (8, u64::MAX),
        (24, u64::MAX),
        (37, 0),
        (45, u64::MAX),
        (57, u64::MAX),
    ] {
        let mut bad = valid.clone();
        put(&mut bad, offset, value.to_le_bytes());
        rejects(&bad);
    }
    let mut nested = valid[..24].to_vec();
    put(&mut nested, 16, 1u64.to_le_bytes());
    nested.extend(1u64.to_le_bytes());
    nested.push(b'z');
    for _ in 0..17 {
        nested.extend(9u32.to_le_bytes());
        nested.extend(1u64.to_le_bytes());
    }
    nested.extend(4u32.to_le_bytes());
    nested.extend([0; 4]);
    nested.extend(&valid[24..]);
    rejects(&nested);
}

#[test]
fn explicit_flags_preserve_native_defaults_and_report_the_path() {
    let tmp = Temp::new("flags");
    let path = tmp.0.to_string_lossy().into_owned();
    preflight(&["engine".into(), "--expert-profile".into(), "missing".into()]).unwrap();
    for flag in [
        "--model",
        "--ple-gguf",
        "--ple-dir",
        "--cvec",
        "--dflash",
        "--mmproj",
    ] {
        let err = preflight(&["engine".into(), flag.into(), path.clone()])
            .unwrap_err()
            .to_string();
        assert!(err.contains(flag) && err.contains(&path));
    }
    assert!(preflight(&["engine".into(), format!("--dflash={path}")]).is_err());
    assert!(preflight(&["engine".into(), "--model".into()]).is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn last_ple_row_beyond_four_gib_and_truncation() {
    use std::os::unix::fs::MetadataExt;
    let tmp = Temp::new("large");
    let rows = 160_003_584;
    for (dtype, width) in [(20, 72), (8, 136), (30, 256)] {
        let mut file = File::create(&tmp.0).unwrap();
        let header = gguf(PLE_TENSOR, 2, dtype, rows);
        file.write_all(&header).unwrap();
        let end = header.len() as u64 + rows * width;
        file.seek(SeekFrom::Start(end - width)).unwrap();
        let bytes = vec![42; width as usize];
        file.write_all(&bytes).unwrap();
        assert!(file.metadata().unwrap().blocks() * 512 < 1 << 20);
        let path = tmp.0.to_string_lossy().into_owned();
        preflight(&[
            "engine".into(),
            "--ple-gguf".into(),
            "old".into(),
            "--ple-gguf".into(),
            path,
        ])
        .unwrap();
        let mut table = ModelFile::open_ple(&tmp.0).unwrap();
        let mut got = vec![0; width as usize];
        table.read_row(PLE_TENSOR, rows - 1, &mut got).unwrap();
        assert_eq!(got, bytes);
        file.set_len(end - 1).unwrap();
        assert!(table.read_row(PLE_TENSOR, rows - 1, &mut got).is_err());
        assert!(ModelFile::open_ple(&tmp.0).is_err());
    }
}

#[test]
#[ignore = "build tests/reference.cpp and generate synthetic PLE tables as described in README"]
fn native_differential() {
    let dir =
        PathBuf::from(std::env::var_os("TARNIK_FIXTURES").expect("TARNIK_FIXTURES is required"));
    let reference = dir.join("reference");
    let tmp = Temp::new("native");
    let cases = iq_cases();
    for data in &cases {
        fs::write(&tmp.0, data).unwrap();
        let output = Command::new(&reference)
            .arg("flat")
            .arg(&tmp.0)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(if ModelFile::open(&tmp.0).is_ok() {
                0
            } else {
                1
            })
        );
    }
    let mut tables = 0;
    for entry in fs::read_dir(dir.join("ple")).unwrap() {
        let file = entry.unwrap().path();
        if file.extension().is_none_or(|ext| ext != "gguf") {
            continue;
        }
        let cpp = Command::new(&reference)
            .arg("ple")
            .arg(&file)
            .output()
            .unwrap();
        let parsed = ModelFile::open_ple(&file);
        assert_eq!(
            cpp.status.code(),
            Some(if parsed.is_ok() { 0 } else { 1 }),
            "{}",
            file.display()
        );
        if let Ok(m) = parsed {
            let t = m.tensor(PLE_TENSOR).unwrap();
            let values = format!("{} {} {}", t.offset, t.shape[0], t.row_bytes.unwrap());
            assert_eq!(cpp.stdout, values.as_bytes());
        }
        tables += 1;
    }
    assert_eq!(tables, 10);
    let cpp = Command::new(&reference)
        .arg("tiny")
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        cpp.status.success(),
        "{}",
        String::from_utf8_lossy(&cpp.stderr)
    );
    assert!(ModelFile::open(dir.join("short.gguf")).is_err());
    for (file, n) in [
        ("one.gguf", 1),
        ("two-00001-of-00002.gguf", 2),
        ("two-00002-of-00002.gguf", 2),
    ] {
        let mut m = ModelFile::open(dir.join(file)).unwrap();
        assert_eq!(m.shard_count(), n);
        assert_eq!(m.ple_metadata().multipliers, [100, 200, 300]);
        assert_eq!(m.ple_metadata().offsets, [0, 5000]);
        assert_eq!(m.ple_metadata().vocab_sizes, [5000, 2500]);
        let mut data = cpp.stdout.as_slice();
        let mut tensors = 0;
        let mut total = 0;
        while !data.is_empty() {
            let mut line = String::new();
            data.read_line(&mut line).unwrap();
            let mut fields = line.split_ascii_whitespace();
            let name = fields.next().unwrap();
            let t = m.tensor(name).unwrap();
            assert_eq!(t.dtype, fields.next().unwrap().parse::<u32>().unwrap());
            let len = fields.next().unwrap().parse::<usize>().unwrap();
            assert_eq!(t.nbytes, Some(len as u64));
            let mut expected = vec![0; len];
            data.read_exact(&mut expected).unwrap();
            let mut got = vec![0; len];
            m.read_tensor_at(name, 0, &mut got).unwrap();
            assert_eq!(got, expected, "{name}");
            tensors += 1;
            total += len;
        }
        assert_eq!(tensors, m.tensor_count());
        println!("{file}: {tensors} tensors, {total} raw bytes matched");
    }
    println!(
        "{} Q4IQ cases and {tables} PLE files agreed with native readers",
        cases.len()
    );
}
