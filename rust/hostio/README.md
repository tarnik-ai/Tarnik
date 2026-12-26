# Tarnik host model I/O

This Rust 2024 library uses the standard library for read-only file I/O
and Serde for safetensors headers. It requires no CUDA, Metal or Python.

## Worker integration

Call `tarnik_hostio::preflight(&argv)?` with the complete built-in worker
command, including the executable at index zero, in the worker's current
directory. Only explicit paths are checked. Native defaults, device checks,
optional expert profiles and custom worker commands stay with the caller.

| Flag | Checks before launch |
| --- | --- |
| `--model` | Qwen4 35B-A3B, 40 layers, PLE metadata arrays and head ranges. A v3 GGUF trunk must supply the 881 expected tensor names with compatible dimensions and conversion types. Q4IQ and Q4B v1 require the native binding names, embedding and output head layouts. Q4IQ expert offsets and strides and the six NVFP4 banks per Q4B layer are checked. |
| `--ple-gguf` | A separate GGUF v2 or v3 PLE table with 160,003,584 rows and 128 columns in IQ4_NL, Q8_0 or BF16. Backend restrictions still apply. |
| `--ple-dir` | NVFP4 safetensors headers with 128 unique FP8 PLE shards in any number of files. Checks F8_E4M3, dimensions 1,250,028 × 128, non-overlap between PLE shards and full in-file extents. |
| `--dflash`, `--dflash=` | Five DFlash2 layers and selector codebook names in the matching Q4IQ or Q4B family. |
| `--cvec`, `--mmproj` | Q4IQ control vector names and byte lengths, or a readable GGUF projection container. |

These checks do not validate all packed or draft tensor dimensions, vision
semantics, numerical contents or model quality. They cannot certify a file
that changes between the check and native loading.

## Raw reads

`ModelFile::open(path)` reads descriptors without requiring a specific model
architecture. It detects Q4IQ, Q4B and little-endian GGUF v2/v3 by magic.
It opens existing siblings of `*-00001-of-00002.gguf` and uses the supplied
shard for PLE metadata. A GSQ-RCO file can contain the complete trunk in
its first shard. Completeness is checked by tensor names in `preflight`.

`tensor(name)` returns the original dtype code, outermost-first dimensions,
shard number, absolute byte offset and encoded lengths. `read_tensor_at`
takes a tensor-relative offset and fills the supplied buffer exactly.
`read_row` flattens leading dimensions and requires an exact row buffer.
Unknown optional GGML layouts have no readable extent. Packed NVFP4 and
expert data stay packed. There is no dequantization or device transfer.

```rust
use tarnik_hostio::{ModelFile, PLE_TENSOR};

fn ple_row(path: &std::path::Path, index: u64) -> std::io::Result<Vec<u8>> {
    let mut table = ModelFile::open_ple(path)?;
    let width = table.tensor(PLE_TENSOR).unwrap().row_bytes.unwrap();
    let mut row = vec![0; width as usize];
    table.read_row(PLE_TENSOR, index, &mut row)?;
    Ok(row)
}
```

## CPU checks

Run `cargo test -p tarnik-hostio` in this crate. The Linux test writes
only a header and the last row of each sparse PLE fixture. Use a filesystem
that supports sparse files and logical sizes up to 41 GB.

For the opt-in native differential test, run these commands in
`rust/hostio` with a C++17 compiler and Python 3 installed.

```sh
set -eu
TARNIK_ROOT="$(cd ../.. && pwd)"
TARNIK_FIXTURES="$(mktemp -d)"
export TARNIK_FIXTURES
g++ -std=c++17 -O2 -pthread -I"$TARNIK_ROOT/tests" -I"$TARNIK_ROOT/csrc" \
  tests/reference.cpp -o "$TARNIK_FIXTURES/reference"
python3 -B "$TARNIK_ROOT/tools/ple_row_golden.py" --write-fixtures "$TARNIK_FIXTURES/ple"
cargo test -p tarnik-hostio --test host -- --include-ignored --nocapture
```

The comparison reuses `tests/test_gguf_trunk.cpp`, `csrc/model_format_iq.hpp`
and `csrc/ple_table_iq.hpp` to check raw single and split GGUF payloads,
Q4IQ acceptance and PLE offsets, row widths and rejection cases. The temporary
directory holds synthetic fixtures and the test executable only.
