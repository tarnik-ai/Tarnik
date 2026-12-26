//! Synthetic plain EXLR8 shards. No model files required.
use serde_json::{json, Value};
use std::io::Cursor;
use tarnik_exlr8::{DenseShard, Shard};

const BLOCK: usize = 65536;
const GATE: &str = "layers.5.gate.weight";
const BIAS: &str = "layers.5.router_biases";

fn dense(edit: impl FnOnce(&mut Value)) -> Cursor<Vec<u8>> {
    let mut header = json!({
        "__metadata__":{"format":"exlr8-v4","contents":"dense","tensor_prefix":"layers."},
        GATE:{"dtype":"BF16","shape":[3,2],"data_offsets":[0,12]},
        "__pad.0":{"dtype":"U8","shape":[BLOCK-12],"data_offsets":[12,BLOCK]},
        BIAS:{"dtype":"F32","shape":[3],"data_offsets":[BLOCK,BLOCK+12]},
    });
    edit(&mut header);
    let mut bytes = ((3 * BLOCK - 8) as u64).to_le_bytes().to_vec();
    serde_json::to_writer(&mut bytes, &header).unwrap();
    bytes.resize(3 * BLOCK, b' ');
    for bits in [0x3f80u16, 0xc000, 0x4040, 0x4080, 0x3f00, 0x8000] {
        bytes.extend(bits.to_le_bytes());
    }
    bytes.resize(4 * BLOCK, 0);
    for bias in [-0.5f32, 0.1, 1.] {
        bytes.extend(bias.to_le_bytes());
    }
    Cursor::new(bytes)
}

#[test]
fn raw_rows_and_input_major_projection() {
    let mut shard = DenseShard::open(dense(|_| {})).unwrap();
    let all = shard.read_f32(GATE, &[3, 2]).unwrap();
    assert_eq!(all, [1., -2., 3., 4., 0.5, -0.]);
    assert_eq!(all[5].to_bits(), (-0.0f32).to_bits());
    assert_eq!(shard.read_rows_f32(GATE, [3, 2], 1..3).unwrap(), all[2..]);
    assert_eq!(
        shard.read_transposed_f32(GATE, [3, 2]).unwrap(),
        [1., 3., 0.5, -2., 4., -0.]
    );
    assert_eq!(shard.read_f32(BIAS, &[3]).unwrap(), [-0.5, 0.1, 1.]);
    assert!(shard.read_rows_f32(GATE, [2, 3], 0..1).is_err());
    assert!(shard.read_rows_f32(GATE, [3, 2], 2..4).is_err());
    assert!(shard.read_f32("__pad.0", &[BLOCK - 12]).is_err());
    assert!(shard.read_f32("missing", &[1]).is_err());
}

#[test]
fn transpose_keeps_the_last_partial_batch() {
    let mut data = dense(|h| {
        h[BIAS]["shape"] = json!([17, 3]);
        h[BIAS]["data_offsets"] = json!([BLOCK, BLOCK + 51 * 4]);
    })
    .into_inner();
    data.truncate(4 * BLOCK);
    for i in 0..51 {
        data.extend((i as f32).to_le_bytes());
    }
    let mut f = DenseShard::open(Cursor::new(data)).unwrap();
    let output = f.read_transposed_f32(BIAS, [17, 3]).unwrap();
    assert_eq!(output.len(), 51);
    for (i, v) in output.iter().enumerate() {
        assert_eq!(*v, (i % 17 * 3 + i / 17) as f32);
    }
}

#[test]
fn vocabulary_reads_only_requested_rows() {
    let header = json!({
        "__metadata__":{"format":"exlr8-v4","contents":"vocab"},
        "tok_embeddings.weight":{"dtype":"BF16","shape":[6,3072],"data_offsets":[0,36864]},
    });
    let name = "tok_embeddings.weight";
    let mut data = ((BLOCK - 8) as u64).to_le_bytes().to_vec();
    serde_json::to_writer(&mut data, &header).unwrap();
    data.resize(BLOCK, b' ');
    // Nonfinite entries outside the selected rows must not be decoded.
    for b in [0x7fc0u16, 0x3f80, 0x4000, 0x4040, 0x4080, 0x7f80] {
        for _ in 0..3072 {
            data.extend(b.to_le_bytes());
        }
    }
    let mut f = DenseShard::open(Cursor::new(data)).unwrap();
    let rows = f.read_rows_f32(name, [6, 3072], 1..5).unwrap();
    assert_eq!(rows.len(), 4 * 3072);
    assert!(rows
        .iter()
        .enumerate()
        .all(|(i, &v)| v == (1 + i / 3072) as f32));
    assert!(f.read_f32(name, &[6, 3072]).is_err());
}

#[test]
fn reject_misidentified_or_damaged_files() {
    assert!(Shard::open(dense(|_| {})).is_err());
    assert!(DenseShard::open(dense(|h| h["__metadata__"]["contents"] = json!("experts"))).is_err());
    assert!(DenseShard::open(dense(|h| h["__metadata__"]["matrices"] = json!("{}"))).is_err());
    assert!(DenseShard::open(dense(|h| h[GATE]["dtype"] = json!("F16"))).is_err());
    assert!(DenseShard::open(dense(|h| h[BIAS]["data_offsets"] = json!([0, 12]))).is_err());
    let mut truncated = dense(|_| {});
    truncated.get_mut().pop();
    assert!(DenseShard::open(truncated).is_err());
}
