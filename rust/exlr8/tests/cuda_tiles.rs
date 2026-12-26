// SPDX-License-Identifier: Apache-2.0
//! CPU and opt-in device parity with the published EXLR8 v4 vectors.
//! https://github.com/kindlingai/exlr8/blob/cac5cff57d3967e3367728e60ed5b463bc9cdfee/FORMAT.md#L341-L359
use sha2::{Digest, Sha256};
use std::{env, process::Command};
use tarnik_exlr8::{Codebook::*, Encoding};

#[test]
#[ignore = "requires tests/check_exlr8_tiles.sh to build the C++ probe"]
fn decode_tiles() {
    let mut probe = Command::new(env::var_os("TARNIK_EXLR8_PROBE").unwrap());
    let gpu = env::var("TARNIK_EXLR8_TEST_GPU").as_deref() == Ok("1");
    if gpu {
        probe.arg("--gpu");
    }
    let output = probe.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut bytes = output.stdout.as_slice();
    for (length, expected) in [
        (
            2 << 16,
            "85abd370a7531193db8b9df21a70a0a4dd870464ea74d7f33fff5db3213b929b",
        ),
        (
            4 << 20,
            "1371509153e88d27e56616f2aadff81a2c3e3c5043f8fd1829606198cc9cd9a8",
        ),
    ] {
        let table = bytes.split_off(..length).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(table)), expected);
    }
    let mut count = 0;
    for book in [Mul1F16, Pmul1xF16] {
        for k in 1..=12 {
            let Ok(encoding) = Encoding::new(book, k) else {
                continue;
            };
            let stride = encoding.tile_bytes();
            let n = 3 + stride * 8 + 64;
            let raw = bytes.split_off(..n * stride).unwrap();
            let decoded = bytes.split_off(..n * 1024).unwrap();
            let prefix = match (book, k) {
                (Mul1F16, 12) => Some("8194763e86479b2e"),
                (Pmul1xF16, 11) => Some("77a36b43b71e4c6b"),
                (Pmul1xF16, 12) => Some("aebf5b38d2a71e33"),
                _ => None,
            };
            if let Some(prefix) = prefix {
                assert!(format!("{:x}", Sha256::digest(&decoded[..1024])).starts_with(prefix));
            }
            for (tile, input) in raw.chunks_exact(stride).enumerate() {
                let reference = encoding.decode_tile(input).unwrap();
                for (i, value) in reference.iter().enumerate() {
                    let pos = (tile * 256 + i) * 4;
                    assert_eq!(
                        decoded[pos..pos + 4],
                        value.to_le_bytes(),
                        "{encoding:?} tile {tile} element {i}"
                    );
                }
            }
            count += n;
        }
    }
    assert!(bytes.is_empty());
    let backend = if gpu { "CUDA" } else { "CPU" };
    eprintln!(
        "{backend} {count} tiles, {} exact fp32 comparisons",
        count * 256
    );
}
