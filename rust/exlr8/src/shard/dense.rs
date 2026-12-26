//! Named BF16 and F32 tensors in selected EXLR8 dense and vocabulary files.
use super::{invalid, Header, Layout, Read, Result, Seek, SeekFrom, ALIGN};
use std::ops::Range;

/// A single seekable file of named BF16 and F32 tensors in storage order.
pub struct DenseShard<R> {
    source: R,
    header: Header,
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
        Ok(Self { source, header })
    }

    // Qwen4 v3 stores plain BF16 MoE weights alongside unrelated packed tensors.
    pub(crate) fn open_qwen4(mut source: R, profile: &str) -> Result<Self> {
        let (mut header, len) = Header::read(&mut source, 8 << 20)?;
        let matches_profile = match profile {
            "v3-healed-24g" => {
                header.field("model_type")? == "qwen4_moe"
                    && header.field("scheme")? == "exlr8-e4m3-v2"
                    && header.field("tensor_prefix")? == "model.language_model.layers."
            }
            "v3-healed-32g" => header.field("source")? == "Qwen/Qwen4-35B-A3B",
            _ => false,
        };
        if !matches_profile
            || header.field("format")? != "exlr8-v2"
            || header.field("contents")? != "dense"
        {
            return Err(invalid("wrong Qwen4 dense override"));
        }
        header.validate_spans(len - header.data_start, Layout::QwenDense)?;
        header.tensors.retain(|_, t| {
            t.dtype == "BF16" && (1..=3).contains(&t.shape.len())
                || t.dtype == "I64" && t.shape.len() == 1
        });
        Ok(Self { source, header })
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
        Ok(Self { source, header })
    }

    pub(crate) fn read_i64(&mut self, name: &str, len: usize) -> Result<Vec<i64>> {
        let start = self.header.start(name, "I64", &[len])?;
        self.source.seek(SeekFrom::Start(start))?;
        (0..len)
            .map(|_| {
                let mut bytes = [0; 8];
                self.source.read_exact(&mut bytes)?;
                Ok(i64::from_le_bytes(bytes))
            })
            .collect()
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
        let (size, _) = self.seek_rows(name, &[rows, x.len()], &(0..rows))?;
        let stride = x.len() * size;
        let batch = (128 * 1024 / stride).clamp(1, rows);
        let mut buffer = vec![0; batch * stride];
        let mut y = vec![0.; rows];
        for part in y.chunks_mut(batch) {
            let bytes = &mut buffer[..part.len() * stride];
            self.source.read_exact(bytes)?;
            for (out, row) in part.iter_mut().zip(bytes.chunks_exact(stride)) {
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
            }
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
    let mut d = DenseShard::open_qwen4(std::io::Cursor::new(data), "v3-healed-32g")?;
    assert_eq!(d.read_f32("bias", &[2])?, [-2., -1.]);
    assert_eq!(
        d.read_f32("conv", &[2, 1, 4])?,
        [0., 1., 2., 3., 4., 5., 6., 7.]
    );
    assert_eq!(d.read_i64("offsets", 2)?, [8, 1 << 41]);
    assert!(d.read_f32("conv", &[2, 4]).is_err());
    assert!(d.read_f32("offsets", &[2]).is_err());
    assert!(d.read_i64("bias", 2).is_err());
    Ok(())
}
