//! The Qwen4 v3-32g vocab override has v4 matrix descriptions in a v2 container.
use super::{halves, invalid, File, Header, Layout, Path, Read, Result, Seek, SeekFrom};
use crate::Manifest;
use xxhash_rust::xxh64::xxh64;

const ROWS: usize = 248320;
const H: usize = 2048;
const BLOCK: usize = 128;
const EMB: &str = "model.language_model.embed_tokens";
const HEAD: &str = "lm_head";

struct Table {
    codes: u64,
    scales: u64,
    checksums: Vec<u8>,
}

fn read(file: &mut File, at: u64, dst: &mut [u8]) -> Result<()> {
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(dst)
}

impl Table {
    fn open(file: &mut File, header: &Header, name: &str) -> Result<Self> {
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
        if [out, input, k, side, unit, rotation] != [ROWS as i64, H as i64, 0, 0, 0, 0]
            || (format != 0 && !(name == EMB && format == 5))
            || (solve != 0 && !(name == HEAD && solve == 1))
        {
            return Err(invalid(format!("invalid Qwen4 vocab record for {name}")));
        }
        let (codes, scales) = if name == EMB {
            (
                start("fp8", "U8", &[ROWS, H])?,
                start("scale", "F32", &[ROWS])?,
            )
        } else {
            (
                start("q8", "I8", &[ROWS, H])?,
                start("s8", "F16", &[ROWS, H / 32])?,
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

/// A local Qwen4 v3-32g FP8 embedding and INT8 g32 vocabulary head.
pub struct Vocab {
    file: File,
    embedding: Table,
    head: Table,
}

impl Vocab {
    /// Validate both matrix descriptions, records and spans before reading rows.
    pub fn open(root: &Path, manifest: &Manifest) -> Result<Self> {
        if manifest.qwen_dense != Some("v3-healed-32g") {
            return Err(invalid("expected Qwen4 v3-32g vocab override"));
        }
        let mut file = File::open(root.join("dense/v3-healed-32g/exlr8-vocab.safetensors"))?;
        let (header, len) = Header::read(&mut file, 65536)?;
        let matrices: serde_json::Value = serde_json::from_str(header.field("matrices")?)?;
        if header.field("format")? != "exlr8-v2"
            || header.field("contents")? != "vocab"
            || header.field("scheme")? != "exlr8-e4m3-v2"
            || header.field("model_type")? != "qwen4_moe"
            || header.field("tensor_prefix")? != "model.language_model.layers."
            || header.tensors.len() != 8
            || matrices
                != serde_json::json!({
                    EMB: {"format":"fp8 row","side":"replicated","solve":"rtn"},
                    HEAD: {"format":"int8 g32","side":"replicated","solve":"hessian"}
                })
        {
            return Err(invalid("wrong Qwen4 v3-32g vocabulary layout"));
        }
        header.validate_spans(len - header.data_start, Layout::QwenDense)?;
        let embedding = Table::open(&mut file, &header, EMB)?;
        let head = Table::open(&mut file, &header, HEAD)?;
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
}
