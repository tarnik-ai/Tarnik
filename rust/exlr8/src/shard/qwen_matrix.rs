//! Packed matrices in the two Qwen4 v3 overrides.
use super::{accumulate, halves, invalid, rotate, BTreeMap, Header, Read, Result, Seek, SeekFrom};
use crate::{unique_map, Codebook, Encoding};
use serde::Deserialize;
use serde_json::{json, Value};
use xxhash_rust::xxh64::{xxh64, Xxh64};

const BLOCK: usize = 128;

#[derive(Deserialize)]
pub(super) struct Descriptions(
    #[serde(deserialize_with = "unique_map")] pub BTreeMap<String, Value>,
);

pub(super) enum Kind {
    Embedding,
    Int8Rtn,
    Int8,
    Out(u8),
    In,
    Head,
}

pub(super) struct Table {
    shape: [usize; 2],
    codes: u64,
    scales: u64,
    trellis: Option<(u64, Encoding, bool)>,
    checksums: Vec<u8>,
}

fn read(file: &mut (impl Read + Seek), at: u64, dst: &mut [u8]) -> Result<()> {
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(dst)
}

impl Table {
    pub(super) fn open(
        file: &mut (impl Read + Seek),
        header: &Header,
        descriptions: &Descriptions,
        name: &str,
        [out, input]: [usize; 2],
        kind: Kind,
    ) -> Result<Self> {
        use Kind::*;
        let start = |part: &str, dtype: &str, shape: &[usize]| {
            header.start(&format!("{name}.{part}"), dtype, shape)
        };
        let (format, k, side, solve) = match kind {
            Embedding => (5, 0, 0, 0),
            Int8Rtn => (0, 0, 0, 0),
            Int8 => (0, 0, 0, 1),
            Out(k) => (1, i64::from(k), 1, 1),
            In => (1, 6, 2, 1),
            Head => (1, 6, 0, 1),
        };
        let mut desc = json!({
            "format": match format { 5 => "fp8 row".into(), 1 => format!("trellis k{k}"), _ => "int8 g32".into() },
            "side": (["replicated","out","in"][side as usize]),
            "solve": if solve==1 { "hessian" } else { "rtn" }
        });
        if side != 0 {
            desc["unit"] = json!(BLOCK);
        }
        if format == 1 {
            desc["rotation"] = json!(if side == 1 { "attn_in" } else { "own" });
        }
        if descriptions.0.get(name) != Some(&desc) {
            return Err(invalid(format!("wrong Qwen4 description for {name}")));
        }
        let mut raw = [0; 64];
        read(file, start("record", "I64", &[8])?, &mut raw)?;
        let unit = if side == 0 { 0 } else { BLOCK as i64 };
        let legacy = [
            format,
            out as i64,
            input as i64,
            k,
            side,
            unit,
            i64::from(side == 1),
            solve,
        ];
        for (i, (&b, expected)) in raw.as_chunks::<8>().0.iter().zip(legacy).enumerate() {
            // Legacy zero fields are allowed except for the two dimensions.
            let value = i64::from_le_bytes(b);
            if value != expected && (value != 0 || matches!(i, 1 | 2)) {
                return Err(invalid(format!("invalid Qwen4 record for {name}")));
            }
        }
        let down = side == 2;
        let (blocks, width) = if down {
            (input / BLOCK, out)
        } else {
            (out / BLOCK, input)
        };
        let (codes, scales, trellis) = match kind {
            Embedding => (
                start("fp8", "U8", &[out, input])?,
                start("scale", "F32", &[out])?,
                None,
            ),
            Int8 | Int8Rtn => (
                start("q8", "I8", &[out, input])?,
                start("s8", "F16", &[out, input / 32])?,
                None,
            ),
            _ => (
                start(
                    "trellis.mul1-f16",
                    "U8",
                    &[blocks, BLOCK * width * k as usize / 8],
                )?,
                start("svh", "F16", &[out])?,
                Some((
                    start("suh", "F16", &[input])?,
                    Encoding::new(Codebook::Mul1F16, k as u8 * 2)?,
                    down,
                )),
            ),
        };
        let mut checksums = vec![0; blocks * 8];
        read(file, start("checksum", "U64", &[blocks])?, &mut checksums)?;
        Ok(Self {
            shape: [out, input],
            codes,
            scales,
            trellis,
            checksums,
        })
    }

    pub(super) fn block(
        &self,
        file: &mut (impl Read + Seek),
        n: usize,
        buf: &mut [u8],
    ) -> Result<()> {
        let (q, s) = buf.split_at_mut(BLOCK * self.shape[1]);
        read(file, self.codes + (n * q.len()) as u64, q)?;
        read(file, self.scales + (n * s.len()) as u64, s)?;
        if xxh64(buf, 0).to_le_bytes() != self.checksums[8 * n..8 * n + 8] {
            return Err(invalid(format!("Qwen4 checksum mismatch at block {n}")));
        }
        Ok(())
    }

    pub(super) fn project(
        &self,
        file: &mut (impl Read + Seek),
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        if self.shape != [rows, x.len()] {
            return Err(invalid("wrong Qwen4 packed projection shape"));
        }
        if let Some((suh, encoding, down)) = self.trellis {
            return self.trellis(file, x, suh, encoding, down);
        }
        let width = x.len();
        let mut output = Vec::with_capacity(rows);
        let mut buf = vec![0; BLOCK * (width + width / 32 * 2)];
        for n in 0..rows / BLOCK {
            self.block(file, n, &mut buf)?;
            let (codes, raw) = buf.split_at(BLOCK * width);
            let scales = halves(raw)?;
            if codes.contains(&128) || scales.iter().any(|&s| s < 0.) {
                return Err(invalid("invalid INT8 code or scale"));
            }
            for (row, s) in codes
                .chunks_exact(width)
                .zip(scales.chunks_exact(width / 32))
            {
                let y = row
                    .iter()
                    .zip(x)
                    .enumerate()
                    .map(|(j, (&q, &v))| f64::from(q as i8) * f64::from(s[j / 32]) * f64::from(v))
                    .sum::<f64>() as f32;
                if !y.is_finite() {
                    return Err(invalid("nonfinite Qwen4 projection"));
                }
                output.push(y);
            }
        }
        Ok(output)
    }

    fn trellis(
        &self,
        file: &mut (impl Read + Seek),
        hidden: &[f32],
        suh: u64,
        encoding: Encoding,
        down: bool,
    ) -> Result<Vec<f32>> {
        let [out, cols] = self.shape;
        let mut input = vec![0; cols * 2];
        let mut output = vec![0; out * 2];
        read(file, suh, &mut input)?;
        read(file, self.scales, &mut output)?;
        let mut x = halves(&input)?;
        for (v, a) in x.iter_mut().zip(hidden) {
            *v *= a;
        }
        rotate(&mut x);
        let mut y = vec![0.; out];
        // One 128-channel segment on the sharded side, the entire opposite side.
        let (own, other) = if down {
            (&input, &output)
        } else {
            (&output, &input)
        };
        let mut bytes = vec![0; other.len() / 2 * BLOCK / 256 * encoding.tile_bytes()];
        file.seek(SeekFrom::Start(self.codes))?;
        for (u, sum) in self.checksums.as_chunks::<8>().0.iter().enumerate() {
            file.read_exact(&mut bytes)?;
            let mut hash = Xxh64::new(0);
            hash.update(&bytes);
            hash.update(&own[u * BLOCK * 2..(u + 1) * BLOCK * 2]);
            hash.update(other);
            if hash.digest().to_le_bytes() != *sum {
                return Err(invalid(format!(
                    "Qwen4 trellis checksum mismatch at block {u}"
                )));
            }
            accumulate(encoding, &bytes, u, down, &x, &mut y)?;
        }
        rotate(&mut y);
        for (v, scale) in y.iter_mut().zip(halves(&output)?) {
            *v *= scale;
            if !v.is_finite() {
                return Err(invalid("nonfinite Qwen4 projection"));
            }
        }
        Ok(y)
    }
}

#[test]
fn trellis_input_and_output_block_order() -> Result<()> {
    use std::io::Cursor;
    // Each of two entries has one 128x128 block. All-zero and all-one streams
    // hash to -510 and -96. The two Sylvester transforms leave one nonzero.
    for down in [false, true] {
        let (out, input, k) = if down { (128, 256, 6) } else { (256, 128, 5) };
        let bytes = 2048 * k;
        let own = [
            0x3800_u16.to_le_bytes().repeat(128),
            0xbc00_u16.to_le_bytes().repeat(128),
        ];
        let other = 0x3c00_u16.to_le_bytes().repeat(128);
        let codes = [vec![0; bytes], vec![255; bytes]];
        let mut sums = Vec::new();
        for i in 0..2 {
            let data = [&codes[i][..], &own[i], &other].concat();
            sums.extend(xxh64(&data, 0).to_le_bytes());
        }
        let mut payload = codes.concat();
        let own_at = payload.len() as u64;
        payload.extend(own.concat());
        let other_at = payload.len() as u64;
        payload.extend(other);
        let (suh, scales) = if down {
            (own_at, other_at)
        } else {
            (other_at, own_at)
        };
        let mut file = Cursor::new(payload);
        let encoding = Encoding::new(Codebook::Mul1F16, k as u8 * 2)?;
        let t = Table {
            shape: [out, input],
            codes: 0,
            scales,
            trellis: Some((suh, encoding, down)),
            checksums: sums,
        };
        let x = vec![1.; input];
        let y = t.project(&mut file, &x, out)?;
        let unit = 887. / 1024.;
        let expected = if down {
            vec![-159. * unit]
        } else {
            vec![-255. * unit, 96. * unit]
        };
        for (block, value) in y.as_chunks::<128>().0.iter().zip(expected) {
            assert!((block[0] - value).abs() < 0.001);
            assert!(block[1..].iter().all(|&v| v == 0.));
        }
        file.get_mut()[t.codes as usize + bytes] ^= 1;
        assert!(t
            .project(&mut file, &x, out)
            .unwrap_err()
            .to_string()
            .contains("block 1"));
    }
    Ok(())
}
