//! Sparse FP8 PLE files with real logical dimensions, no weight data.
#![cfg(target_os = "linux")]

use std::fs::File;
use std::io::Write;
use std::path::Path;
use tarnik_hostio::preflight;

const BYTES: u64 = 1_250_028 * 128;

fn header(first: usize, count: usize) -> String {
    let mut entries = vec![r#""__metadata__":{"format":"pt"}"#.to_string()];
    for slot in 0..count {
        let id = first + count - 1 - slot;
        let (start, end) = (slot as u64 * BYTES, (slot as u64 + 1) * BYTES);
        entries.push(format!(
            r#""model.ple.ngram_embedding.shard_{id}.weight":{{"dtype":"F8_E4M3","shape":[1250028,128],"data_offsets":[{start},{end}]}}"#
        ));
    }
    format!("{{{}}}", entries.join(","))
}

fn write(path: &Path, header: &str, bytes: u64) {
    let mut file = File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + bytes).unwrap();
}

#[test]
fn validates_all_fp8_ple_shards_before_loading() {
    let dir = tempfile::tempdir().unwrap();
    let args = [
        "engine".into(),
        "--ple-dir".into(),
        dir.path().display().to_string(),
    ];
    let path = dir.path().join("last.safetensors");
    write(&path, "{}", 0);
    assert!(preflight(&args).is_err(), "empty directory entry");
    for i in 0..4 {
        let name = dir.path().join(format!("group{i}.safetensors"));
        write(&name, &header(i * 27, 27), BYTES * 27);
    }
    let last = header(108, 20);
    write(&path, &last, 20 * BYTES);
    preflight(&args).unwrap();
    let shards = tarnik_hostio::fp8_ple(dir.path()).unwrap();
    assert_eq!(shards.len(), 128);
    // The headers deliberately list shards in descending ID order.
    assert_eq!(
        shards[0].offset,
        8 + header(0, 27).len() as u64 + 26 * BYTES
    );
    assert_eq!(shards[127].offset, 8 + last.len() as u64);
    assert!(std::sync::Arc::ptr_eq(&shards[0].file, &shards[26].file));
    drop(shards);
    let first = BYTES.to_string();
    let second = (2 * BYTES).to_string();
    for (change, bad) in [
        ("missing", header(108, 19)),
        ("duplicate", last.replace("shard_127.", "shard_108.")),
        (
            "duplicate across files",
            last.replace("shard_127.", "shard_0."),
        ),
        ("range", last.replace("shard_127.", "shard_128.")),
        ("dtype", last.replace("F8_E4M3", "F8_E5M2")),
        ("shape", last.replace("1250028,128", "128,1250028")),
        ("extent", last.replacen(&first, "10", 1)),
        (
            "overlap",
            last.replace(&format!("[{first},{second}]"), &format!("[0,{first}]")),
        ),
        ("invalid JSON", format!("{last} trailing")),
    ] {
        write(&path, &bad, 20 * BYTES);
        assert!(preflight(&args).is_err(), "{change}");
    }
    write(&path, &last, 20 * BYTES - 1);
    assert!(preflight(&args).is_err(), "final byte missing");
}
