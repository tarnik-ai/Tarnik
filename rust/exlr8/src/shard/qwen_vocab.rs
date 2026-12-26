//! The Qwen4 v3 vocab overrides have v4 matrix descriptions in a v2 container.
use super::qwen_matrix::{Descriptions, Kind, Table};
use super::{invalid, File, Header, Layout, Path, Result};
use crate::Manifest;

const ROWS: usize = 248320;
const H: usize = 2048;
const BLOCK: usize = 128;
const EMB: &str = "model.language_model.embed_tokens";
const HEAD: &str = "lm_head";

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
        let mut file = File::open(
            root.join("dense")
                .join(profile)
                .join("exlr8-vocab.safetensors"),
        )?;
        let (header, len) = Header::read(&mut file, 65536)?;
        let matrices: Descriptions = serde_json::from_str(header.field("matrices")?)?;
        if header.field("format")? != "exlr8-v2"
            || header.field("contents")? != "vocab"
            || header.field("scheme")? != "exlr8-e4m3-v2"
            || header.field("model_type")? != "qwen4_moe"
            || header.field("tensor_prefix")? != "model.language_model.layers."
            || header.tensors.len() != 8 + usize::from(trellis)
            || matrices.0.len() != 2
            || header.meta.contains_key("rotations")
        {
            return Err(invalid("wrong Qwen4 v3 vocabulary layout"));
        }
        header.validate_spans(len - header.data_start, Layout::QwenDense)?;
        let embedding = Table::open(
            &mut file,
            &header,
            &matrices,
            EMB,
            [ROWS, H],
            Kind::Embedding,
        )?;
        let kind = if trellis { Kind::Head } else { Kind::Int8 };
        let head = Table::open(&mut file, &header, &matrices, HEAD, [ROWS, H], kind)?;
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
        self.head.project(&mut self.file, hidden, ROWS)
    }
}
