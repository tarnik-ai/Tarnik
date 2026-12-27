//! Named BF16 and F32 tensors in selected EXLR8 dense and vocabulary files.
use super::qwen_matrix::{Descriptions, Kind, Table};
use super::{invalid, BTreeMap, Header, Layout, Read, Result, Seek, SeekFrom, ALIGN};
use std::ops::Range;

/// A single seekable file of named BF16 and F32 tensors in storage order.
pub struct DenseShard<R> {
    source: R,
    header: Header,
    packed: BTreeMap<String, Table>,
}

impl<R: Read + Seek> DenseShard<R> {
    /// Read only the header. The Mistral 5 Nano dense header spans three 64 KiB blocks.
    pub fn open(mut source: R) -> Result<Self> {
        let (header, len) = Header::read(&mut source, 8 << 20)?;
        if header.data_start % ALIGN as u64 != 0
            || header.field("format")? != "exlr8-v4"
            || !matches!(header.field("contents")?, "dense" | "vocab")
            || header.meta.contains_key("scheme")
            || header.meta.contains_key("matrices")
        {
            return Err(invalid("expected plain EXLR8 v4 dense or vocab tensors"));
        }
        header.validate_spans(len - header.data_start, Layout::Plain)?;
        Ok(Self {
            source,
            header,
            packed: BTreeMap::new(),
        })
    }

    // The isolated MoE reader only needs BF16. The text path also opens packed projections.
    pub(crate) fn open_qwen4(mut source: R, profile: &str, text: bool) -> Result<Self> {
        let (mut header, len) = Header::read(&mut source, 8 << 20)?;
        let matches_profile = match profile {
            "v3-healed-24g" => {
                header.field("model_type")? == "qwen4_moe"
                    && header.field("scheme")? == "exlr8-e4m3-v2"
                    && header.field("tensor_prefix")? == "model.language_model.layers."
            }
            "v3-healed-32g" => {
                header.field("source")? == "Qwen/Qwen4-35B-A3B"
                    && !header.meta.contains_key("matrices")
                    && !header.meta.contains_key("scheme")
            }
            _ => false,
        };
        if !matches_profile
            || header.field("format")? != "exlr8-v2"
            || header.field("contents")? != "dense"
        {
            return Err(invalid("wrong Qwen4 dense override"));
        }
        header.validate_spans(len - header.data_start, Layout::QwenDense)?;
        let packed = if text && profile == "v3-healed-24g" {
            projections(&mut source, &header)?
        } else {
            BTreeMap::new()
        };
        header.tensors.retain(|_, t| {
            t.dtype == "BF16" && (1..=3).contains(&t.shape.len())
                || t.dtype == "I64" && t.shape.len() == 1
        });
        Ok(Self {
            source,
            header,
            packed,
        })
    }

    // The first eight files have one extra logical shard.
    pub(crate) fn open_qwen4_ple(mut source: R, file: usize) -> Result<Self> {
        let (header, len) = Header::read(&mut source, ALIGN as u64)?;
        let count = if file < 8 { 11 } else { 10 };
        if file >= 12
            || header.field("format")? != "exlr8-ple-bf16"
            || header.field("ple_row_dim")? != "128"
            || header.tensors.len() != count
        {
            return Err(invalid("wrong Qwen4 BF16 PLE file"));
        }
        header.validate_spans(len - header.data_start, Layout::QwenDense)?;
        let first = 10 * file + file.min(8);
        for id in first..first + count {
            let name = format!(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{id}.weight"
            );
            header.start(&name, "BF16", &[1_250_028, 128])?;
        }
        Ok(Self {
            source,
            header,
            packed: BTreeMap::new(),
        })
    }

    pub(crate) fn read_i64<const N: usize>(&mut self, name: &str) -> Result<[i64; N]> {
        let start = self.header.start(name, "I64", &[N])?;
        self.source.seek(SeekFrom::Start(start))?;
        let mut values = [0; N];
        for value in &mut values {
            let mut bytes = [0; 8];
            self.source.read_exact(&mut bytes)?;
            *value = i64::from_le_bytes(bytes);
        }
        Ok(values)
    }

    /// Read a tensor by its exact stored name and shape, without applying scales.
    pub fn read_f32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.read(name, shape, 0..shape.first().copied().unwrap_or(0), false)
    }

    /// Read consecutive rows of a matrix. Shape is the full [rows, columns] on disk.
    pub fn read_rows_f32(
        &mut self,
        name: &str,
        shape: [usize; 2],
        rows: Range<usize>,
    ) -> Result<Vec<f32>> {
        self.read(name, &shape, rows, false)
    }

    /// Convert a stored [out, in] projection directly to row-major [in, out].
    pub fn read_transposed_f32(&mut self, name: &str, shape: [usize; 2]) -> Result<Vec<f32>> {
        self.read(name, &shape, 0..shape[0], true)
    }

    fn seek_rows(
        &mut self,
        name: &str,
        shape: &[usize],
        rows: &Range<usize>,
    ) -> Result<(usize, usize)> {
        let t = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| invalid(format!("missing {name}")))?;
        if t.shape != shape
            || rows.is_empty()
            || rows.end > t.shape[0]
            || name.starts_with("__pad.")
        {
            return Err(invalid(format!(
                "invalid dense tensor shape or rows for {name}"
            )));
        }
        let width = shape[1..]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| invalid("dense row width overflow"))?;
        let size = match t.dtype.as_str() {
            "BF16" => 2,
            "F32" => 4,
            _ => {
                return Err(invalid(format!(
                    "expected a floating point tensor for {name}"
                )))
            }
        };
        // Opening verified the entire byte range and element count.
        let start = self.header.data_start
            + t.data_offsets[0]
            + rows.start as u64 * width as u64 * size as u64;
        self.source.seek(SeekFrom::Start(start))?;
        Ok((size, width))
    }

    /// Evaluate a stored [out, in] matrix one batch of output rows at a time.
    /// Visit inputs in increasing order to preserve the dense f64 reduction.
    pub(crate) fn project(
        &mut self,
        name: &str,
        x: &[f32],
        rows: usize,
        initial: f64,
    ) -> Result<Vec<f32>> {
        if let Some(table) = self.packed.get(name) {
            return table.project(&mut self.source, x, rows);
        }
        let (size, _) = self.seek_rows(name, &[rows, x.len()], &(0..rows))?;
        let stride = x.len() * size;
        let budget = if cfg!(feature = "parallel") {
            1024 * 1024
        } else {
            128 * 1024
        };
        let batch = (budget / stride).clamp(1, rows);
        let mut buffer = vec![0; batch * stride];
        let mut y = vec![0.; rows];
        for part in y.chunks_mut(batch) {
            let bytes = &mut buffer[..part.len() * stride];
            self.source.read_exact(bytes)?;
            super::rows(part, |(i, out)| {
                let row = &bytes[i * stride..(i + 1) * stride];
                let mut acc = initial;
                let mut add = |v: f32, w: f32| -> Result<()> {
                    if !w.is_finite() {
                        return Err(invalid(format!("nonfinite tensor value in {name}")));
                    }
                    acc += f64::from(v) * f64::from(w);
                    Ok(())
                };
                if size == 2 {
                    for (&v, &[lo, hi]) in x.iter().zip(row.as_chunks::<2>().0) {
                        add(v, f32::from_le_bytes([0, 0, lo, hi]))?;
                    }
                } else {
                    for (&v, &b) in x.iter().zip(row.as_chunks::<4>().0) {
                        add(v, f32::from_le_bytes(b))?;
                    }
                }
                *out = acc as f32;
                if !out.is_finite() {
                    return Err(invalid(format!("nonfinite projection from {name}")));
                }
                Ok(())
            })?;
        }
        Ok(y)
    }

    fn read(
        &mut self,
        name: &str,
        shape: &[usize],
        rows: Range<usize>,
        transpose: bool,
    ) -> Result<Vec<f32>> {
        let (size, width) = self.seek_rows(name, shape, &rows)?;
        let count = rows
            .len()
            .checked_mul(width)
            .ok_or_else(|| invalid("dense shape overflow"))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| invalid("dense tensor too large"))?;
        values.resize(count, 0.);
        // Transpose a small batch of rows directly into contiguous output runs.
        // For storage order, treat the entire selection as a single column.
        let (stride, batch) = if transpose { (width, 16) } else { (1, 8192) };
        let height = count / stride;
        let mut buffer = vec![0; batch.min(height) * stride * size];
        for pos in (0..height).step_by(batch) {
            let n = (height - pos).min(batch);
            let bytes = &mut buffer[..n * stride * size];
            self.source.read_exact(bytes)?;
            for (col, dst) in values.chunks_exact_mut(height).enumerate() {
                let src = bytes[col * size..].chunks_exact(size).step_by(stride);
                for (b, v) in src.zip(&mut dst[pos..pos + n]) {
                    *v = if size == 2 {
                        f32::from_le_bytes([0, 0, b[0], b[1]])
                    } else {
                        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
                    };
                    if !v.is_finite() {
                        return Err(invalid(format!("nonfinite tensor value in {name}")));
                    }
                }
            }
        }
        Ok(values)
    }
}

// Exact projection inventory of the 24g override. In particular, no fallback to
// a plain BF16 .weight is possible if a compressed record is missing.
fn projections(file: &mut (impl Read + Seek), header: &Header) -> Result<BTreeMap<String, Table>> {
    use Kind::*;
    let names: Descriptions = serde_json::from_str(header.field("matrices")?)?;
    if header.meta.contains_key("rotations") || header.meta.contains_key("source") {
        return Err(invalid("unexpected Qwen4 24g header"));
    }
    let mut tables = BTreeMap::new();
    let mut add = |prefix: &str, name: &str, shape, kind| -> Result<()> {
        let key = format!("model.language_model.{prefix}.{name}");
        let table = Table::open(file, header, &names, &key, shape, kind)?;
        tables.insert(format!("{key}.weight"), table);
        Ok(())
    };
    let mut hyper = |prefix: &str| -> Result<()> {
        add(prefix, "input_mix_weight_down", [256, 8192], Int8Rtn)?;
        add(prefix, "input_mix_weight_up", [8192, 256], Int8Rtn)
    };
    hyper("hyper_connection_mixer")?;
    for i in 0..40 {
        hyper(&format!("layers.{i}.attn_hyper_connection"))?;
        hyper(&format!("layers.{i}.mlp_hyper_connection"))?;
    }
    add("layers.1.ple", "key_proj", [8192, 2048], Int8)?;
    add("layers.1.ple", "value_proj", [2048, 2048], Int8)?;
    for i in 0..40 {
        if i % 4 == 3 {
            let p = &format!("layers.{i}.self_attn");
            add(p, "indexer.index_qk_proj", [640, 2048], Int8)?;
            add(p, "k_proj", [512, 2048], Int8)?;
            add(p, "v_proj", [512, 2048], Int8)?;
            add(p, "q_proj", [8192, 2048], Out(6))?;
            add(p, "o_proj", [2048, 4096], In)?;
        } else {
            let p = &format!("layers.{i}.linear_attn");
            add(p, "in_proj_qkv", [8192, 2048], Out(5))?;
            add(p, "in_proj_z", [4096, 2048], Out(5))?;
            add(p, "out_proj", [2048, 4096], In)?;
        }
    }
    if names.0.len() != tables.len() || header.tensors.len() != 1914 {
        return Err(invalid("wrong Qwen4 24g matrix inventory"));
    }
    Ok(tables)
}

#[test]
fn qwen_vectors_convolution_taps_and_hash_parameters() -> Result<()> {
    let header = serde_json::json!({
        "__metadata__":{"format":"exlr8-v2","contents":"dense","source":"Qwen/Qwen4-35B-A3B"},
        "bias":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
        "conv":{"dtype":"BF16","shape":[2,1,4],"data_offsets":[4,20]},
        "offsets":{"dtype":"I64","shape":[2],"data_offsets":[20,36]}
    });
    let mut raw = serde_json::to_vec(&header)?;
    raw.resize(raw.len().next_multiple_of(8), b' ');
    let mut data = (raw.len() as u64).to_le_bytes().to_vec();
    data.extend(raw);
    for n in -2..8 {
        data.extend(&(n as f32).to_le_bytes()[2..]);
    }
    data.extend(8i64.to_le_bytes());
    data.extend((1i64 << 41).to_le_bytes());
    let mut d = DenseShard::open_qwen4(std::io::Cursor::new(data), "v3-healed-32g", true)?;
    assert_eq!(d.read_f32("bias", &[2])?, [-2., -1.]);
    assert_eq!(
        d.read_f32("conv", &[2, 1, 4])?,
        [0., 1., 2., 3., 4., 5., 6., 7.]
    );
    assert_eq!(d.read_i64::<2>("offsets")?, [8, 1 << 41]);
    assert!(d.read_f32("conv", &[2, 4]).is_err());
    assert!(d.read_f32("offsets", &[2]).is_err());
    assert!(d.read_i64::<2>("bias").is_err());
    Ok(())
}
