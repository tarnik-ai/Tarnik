//! The Qwen4 v3 vocab overrides have v4 matrix descriptions in a v2 container.
use super::{
    accumulate, halves, invalid, rotate, File, Header, Layout, Path, Read, Result, Seek, SeekFrom,
};
use crate::{Codebook, Encoding, Manifest};
use xxhash_rust::xxh64::{xxh64, Xxh64};

const ROWS: usize = 248320;
const H: usize = 2048;
const BLOCK: usize = 128;
const EMB: &str = "model.language_model.embed_tokens";
const HEAD: &str = "lm_head";

struct Table {
    codes: u64,
    scales: u64,
    suh: Option<u64>,
    checksums: Vec<u8>,
}

fn read(file: &mut File, at: u64, dst: &mut [u8]) -> Result<()> {
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(dst)
}

impl Table {
    fn open(file: &mut File, header: &Header, name: &str, trellis: bool) -> Result<Self> {
        let start = |part: &str, dtype: &str, shape: &[usize]| {
            header.start(&format!("{name}.{part}"), dtype, shape)
        };
        let mut raw = [0; 64];
        read(file, start("record", "I64", &[8])?, &mut raw)?;
        let fields = raw.as_chunks::<8>().0;
        let [format, out, input, k, side, unit, rotation, solve] =
            std::array::from_fn(|i| i64::from_le_bytes(fields[i]));
        // With a description, each legacy field is zero or agrees with that entry.
        // int8 g32 has no legacy format code.
        let kind = if name == EMB { 5 } else { i64::from(trellis) };
        if [out, input, side, unit, rotation] != [ROWS as i64, H as i64, 0, 0, 0]
            || (format != 0 && format != kind)
            || (k != 0 && !(trellis && k == 6))
            || (solve != 0 && !(name == HEAD && solve == 1))
        {
            return Err(invalid(format!("invalid Qwen4 vocab record for {name}")));
        }
        let (codes, scales, suh) = if name == EMB {
            (
                start("fp8", "U8", &[ROWS, H])?,
                start("scale", "F32", &[ROWS])?,
                None,
            )
        } else if trellis {
            (
                start("trellis.mul1-f16", "U8", &[ROWS / BLOCK, BLOCK * H * 6 / 8])?,
                start("svh", "F16", &[ROWS])?,
                Some(start("suh", "F16", &[H])?),
            )
        } else {
            (
                start("q8", "I8", &[ROWS, H])?,
                start("s8", "F16", &[ROWS, H / 32])?,
                None,
            )
        };
        let mut checksums = vec![0; ROWS / BLOCK * 8];
        read(
            file,
            start("checksum", "U64", &[ROWS / BLOCK])?,
            &mut checksums,
        )?;
        Ok(Self {
            codes,
            scales,
            suh,
            checksums,
        })
    }

    fn block(&self, file: &mut File, n: usize, buf: &mut [u8]) -> Result<()> {
        let (q, s) = buf.split_at_mut(BLOCK * H);
        read(file, self.codes + (n * q.len()) as u64, q)?;
        read(file, self.scales + (n * s.len()) as u64, s)?;
        if xxh64(buf, 0).to_le_bytes() != self.checksums[8 * n..8 * n + 8] {
            return Err(invalid(format!(
                "Qwen4 vocab checksum mismatch at block {n}"
            )));
        }
        Ok(())
    }
}

// E4M3FN uses a bias of 7. Both signs of exponent 15, fraction 7 encode NaN.
fn e4m3(code: u8) -> f32 {
    let sign = u32::from(code & 128) << 24;
    let bits = match u32::from(code & 127) {
        m @ 0..=7 => (m as f32 / 512.).to_bits(),
        127 => f32::NAN.to_bits(),
        m => (120 << 23) + (m << 20),
    };
    f32::from_bits(sign | bits)
}

/// A local Qwen4 v3 FP8 embedding and K6 trellis (24g) or INT8 g32 (32g) head.
pub struct Vocab {
    file: File,
    embedding: Table,
    head: Table,
}

impl Vocab {
    /// Validate both matrix descriptions, records and spans before reading rows.
    pub fn open(root: &Path, manifest: &Manifest) -> Result<Self> {
        let profile = manifest
            .qwen_dense
            .ok_or_else(|| invalid("expected Qwen4 v3 vocab override"))?;
        let trellis = profile == "v3-healed-24g";
        let head = if trellis {
            serde_json::json!({"format":"trellis k6","side":"replicated","rotation":"own","solve":"hessian"})
        } else {
            serde_json::json!({"format":"int8 g32","side":"replicated","solve":"hessian"})
        };
        let mut file = File::open(
            root.join("dense")
                .join(profile)
                .join("exlr8-vocab.safetensors"),
        )?;
        let (header, len) = Header::read(&mut file, 65536)?;
        let matrices: serde_json::Value = serde_json::from_str(header.field("matrices")?)?;
        if header.field("format")? != "exlr8-v2"
            || header.field("contents")? != "vocab"
            || header.field("scheme")? != "exlr8-e4m3-v2"
            || header.field("model_type")? != "qwen4_moe"
            || header.field("tensor_prefix")? != "model.language_model.layers."
            || header.tensors.len() != 8 + usize::from(trellis)
            || matrices
                != serde_json::json!({
                    EMB: {"format":"fp8 row","side":"replicated","solve":"rtn"},
                    HEAD: head
                })
        {
            return Err(invalid("wrong Qwen4 v3 vocabulary layout"));
        }
        header.validate_spans(len - header.data_start, Layout::QwenDense)?;
        let embedding = Table::open(&mut file, &header, EMB, false)?;
        let head = Table::open(&mut file, &header, HEAD, trellis)?;
        Ok(Self {
            file,
            embedding,
            head,
        })
    }

    /// Return one 2048-value embedding after checking its complete 128-row block.
    pub fn embedding(&mut self, token: u32) -> Result<Vec<f32>> {
        let token = token as usize;
        if token >= ROWS {
            return Err(invalid("Qwen4 token outside vocabulary"));
        }
        let mut buf = vec![0; BLOCK * (H + 4)];
        self.embedding
            .block(&mut self.file, token / BLOCK, &mut buf)?;
        let row = token % BLOCK;
        let scale = f32::from_le_bytes(buf[BLOCK * H..].as_chunks::<4>().0[row]);
        let values: Vec<_> = buf[row * H..(row + 1) * H]
            .iter()
            .map(|&b| e4m3(b) * scale)
            .collect();
        if values.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite Qwen4 embedding"));
        }
        Ok(values)
    }

    /// Project one 2048-value final mixed state to 248320 logits in token ID order.
    pub fn logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        if hidden.len() != H || hidden.iter().any(|x| !x.is_finite()) {
            return Err(invalid("expected 2048 finite Qwen4 output values"));
        }
        if let Some(suh) = self.head.suh {
            return self.trellis_logits(suh, hidden);
        }
        let mut output = Vec::with_capacity(ROWS);
        let mut buf = vec![0; BLOCK * (H + H / 32 * 2)];
        for n in 0..ROWS / BLOCK {
            self.head.block(&mut self.file, n, &mut buf)?;
            let (codes, raw) = buf.split_at(BLOCK * H);
            let scales = halves(raw)?;
            if codes.contains(&128) || scales.iter().any(|&s| s < 0.) {
                return Err(invalid("invalid INT8 head code or scale"));
            }
            let rows = codes.as_chunks::<H>().0;
            let groups = scales.as_chunks::<{ H / 32 }>().0;
            for (row, s) in rows.iter().zip(groups) {
                let y = row
                    .iter()
                    .zip(hidden)
                    .enumerate()
                    .map(|(j, (&q, &x))| f64::from(q as i8) * f64::from(s[j / 32]) * f64::from(x))
                    .sum::<f64>() as f32;
                if !y.is_finite() {
                    return Err(invalid("nonfinite Qwen4 output logit"));
                }
                output.push(y);
            }
        }
        Ok(output)
    }

    fn trellis_logits(&mut self, suh: u64, hidden: &[f32]) -> Result<Vec<f32>> {
        let encoding = Encoding::new(Codebook::Mul1F16, 12)?;
        let mut input = vec![0; H * 2];
        let mut output = vec![0; ROWS * 2];
        read(&mut self.file, suh, &mut input)?;
        read(&mut self.file, self.head.scales, &mut output)?;
        let mut x = halves(&input)?;
        for (v, a) in x.iter_mut().zip(hidden) {
            *v *= a;
        }
        rotate(&mut x);
        let mut y = vec![0.; ROWS];
        let mut bytes = vec![0; BLOCK * H * 6 / 8];
        self.file.seek(SeekFrom::Start(self.head.codes))?;
        for (u, sum) in self.head.checksums.as_chunks::<8>().0.iter().enumerate() {
            self.file.read_exact(&mut bytes)?;
            // A replicated matrix hashes the output slice followed by all input scales.
            let mut hash = Xxh64::new(0);
            hash.update(&bytes);
            hash.update(&output[u * BLOCK * 2..(u + 1) * BLOCK * 2]);
            hash.update(&input);
            if hash.digest().to_le_bytes() != *sum {
                return Err(invalid(format!(
                    "Qwen4 trellis checksum mismatch at block {u}"
                )));
            }
            accumulate(encoding, &bytes, u, false, &x, &mut y)?;
        }
        rotate(&mut y);
        for (v, scale) in y.iter_mut().zip(halves(&output)?) {
            *v *= scale;
            if !v.is_finite() {
                return Err(invalid("nonfinite Qwen4 output logit"));
            }
        }
        Ok(y)
    }
}
