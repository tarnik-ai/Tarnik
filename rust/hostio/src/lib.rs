//! Read-only, little-endian Q4IQ, Q4B and GGUF model I/O.
#![forbid(unsafe_code)]

mod fp8;
mod gguf;
mod preflight;

pub use fp8::{FP8_SHARD_BYTES, Fp8Shard, fp8_ple};
pub use gguf::general_name;
pub use preflight::preflight;

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::path::Path;

pub const PLE_TENSOR: &str = "per_layer_token_embd.weight";
pub const PLE_EOS_ID: i64 = 248_044;

/// Qwen4 PLE rows for one token. History is [t-2, t-1]. Callers validate
/// positive sizes and in-table offset ranges once when opening the model.
#[inline]
pub fn ple_rows<'a>(
    token: i64,
    [older, last]: [i64; 2],
    mult: &[i64; 3],
    offsets: &'a [i64; 16],
    sizes: &'a [i64; 16],
) -> impl Iterator<Item = i64> + 'a {
    let older = if last == PLE_EOS_ID { last } else { older };
    let two = token.wrapping_mul(mult[0]) ^ last.wrapping_mul(mult[1]);
    let three = two ^ older.wrapping_mul(mult[2]);
    (0..16).map(move |h| {
        let mixed = if h < 8 { two } else { three };
        let rem = mixed % sizes[h];
        offsets[h] + if rem < 0 { rem + sizes[h] } else { rem }
    })
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Format {
    Q4IQ,
    Q4B,
    Gguf(u32),
}

/// Shapes are outermost first. Offsets are absolute within the containing shard.
/// Unknown GGML types in optional GGUF tensors have no readable extent.
#[derive(Debug)]
pub struct Tensor {
    pub dtype: u32,
    pub shape: Vec<u64>,
    pub shard: usize,
    pub offset: u64,
    pub nbytes: Option<u64>,
    pub row_bytes: Option<u64>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct PleMetadata {
    pub multipliers: Vec<i64>,
    pub offsets: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
}

#[derive(Debug)]
pub struct ModelFile {
    format: Format,
    files: Vec<File>,
    packed_data: std::ops::Range<u64>,
    tensors: HashMap<String, Tensor>,
    first: String,
    ple: PleMetadata,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, message.into())
}

fn product(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("tensor or metadata size overflow"))
}

// (elements per block, bytes per block) from csrc/model_format_iq.hpp.
fn ggml(dtype: u32) -> Option<(u64, u64)> {
    Some(match dtype {
        0 => (1, 4),
        1 | 30 => (1, 2),
        27 => (1, 8),
        2 | 20 => (32, 18),
        8 => (32, 34),
        9 => (32, 36),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        29 => (256, 56),
        _ => return None,
    })
}

fn flat(
    r: &mut impl Read,
    format: Format,
    size: u64,
    data: &mut std::ops::Range<u64>,
) -> Result<Vec<(String, Tensor)>> {
    // Magic and version are already consumed.
    let mut header = [0; 20];
    r.read_exact(&mut header)?;
    let count = u32::from_le_bytes(header[..4].try_into().unwrap());
    let start = u64::from_le_bytes(header[4..12].try_into().unwrap());
    let declared = u64::from_le_bytes(header[12..].try_into().unwrap());
    if count == 0 || declared != size || start > size || 32 + u64::from(count) * 184 > start {
        return Err(invalid("invalid packed tensor table or total file length"));
    }
    *data = start..size;
    // Grow only as entries are validated. Never reserve an untrusted count.
    let mut entries = Vec::new();
    for _ in 0..count {
        let mut raw = [0; 184];
        r.read_exact(&mut raw)?;
        let end = raw[..128]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| invalid("unterminated tensor name"))?;
        let name = std::str::from_utf8(&raw[..end]).map_err(|_| invalid("invalid tensor name"))?;
        let word = |pos| u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
        let offset = word(128);
        let nbytes = word(136);
        let dtype = u32::from_le_bytes(raw[144..148].try_into().unwrap());
        let rank = u32::from_le_bytes(raw[148..152].try_into().unwrap()) as usize;
        if name.is_empty()
            || offset < start
            || (format == Format::Q4B && !(offset - start).is_multiple_of(64))
            || offset > size
            || nbytes == 0
            || nbytes > size - offset
            || rank > 4
            || (rank == 0 && format == Format::Q4IQ)
        {
            return Err(invalid(format!("invalid packed tensor {name}")));
        }
        let shape: Vec<_> = (0..rank).map(|i| word(152 + i * 8)).collect();
        if shape.iter().any(|&d| d == 0 || d > i64::MAX as u64) {
            return Err(invalid(format!("invalid dimensions for {name}")));
        }
        let (block, bytes) = if format == Format::Q4B {
            // Q4B stores packed NVFP4 as U8 and scale tables as separate tensors.
            (
                1,
                match dtype {
                    0 => 2,
                    1 => 4,
                    2 | 3 => 1,
                    4 => 8,
                    _ => return Err(invalid("unknown Q4B dtype")),
                },
            )
        } else {
            let layout = ggml(dtype).ok_or_else(|| invalid("unknown Q4IQ dtype"))?;
            if (name == "cvec.dirs" && nbytes != 40 * 2048 * 4)
                || (name == "cvec.scales" && nbytes != 40 * 4)
                || (name.ends_with(".moe.meta") && nbytes != 7 * 8)
            {
                return Err(invalid(format!("wrong host buffer size for {name}")));
            }
            // The last dimension counts padded bytes per expert.
            if name.ends_with(".moe.blobs") {
                (1, 1)
            } else {
                layout
            }
        };
        let width = shape.last().copied().unwrap_or(1);
        let row = product(width / block, bytes)?;
        let rows = shape
            .iter()
            .rev()
            .skip(1)
            .try_fold(1, |n, &d| product(n, d))?;
        if width % block != 0 || product(row, rows)? != nbytes {
            return Err(invalid(format!(
                "byte count disagrees with shape for {name}"
            )));
        }
        entries.push((
            name.to_owned(),
            Tensor {
                dtype,
                shape,
                shard: 0,
                offset,
                nbytes: Some(nbytes),
                row_bytes: Some(row),
            },
        ));
    }
    Ok(entries)
}

impl ModelFile {
    /// Detect the format by magic and include existing numbered GGUF siblings.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::load(path.as_ref(), false)
    }

    /// Validate one PLE table without opening a similarly named trunk shard.
    /// The worker preflight also checks the fixed Qwen4 row count.
    pub fn open_ple(path: impl AsRef<Path>) -> Result<Self> {
        let file = Self::load(path.as_ref(), true)?;
        let t = file.require(PLE_TENSOR)?;
        if !matches!(file.format, Format::Gguf(_))
            || file.first != PLE_TENSOR
            || !matches!(t.shape.as_slice(), [_, 128])
            || !matches!(t.dtype, 8 | 20 | 30)
            || file.tensors.values().any(|t| t.row_bytes.is_none())
        {
            return Err(invalid(
                "expected a first IQ4_NL, Q8_0 or BF16 GGUF PLE tensor with 128 columns",
            ));
        }
        Ok(file)
    }

    fn load(path: &Path, ple_only: bool) -> Result<Self> {
        let mut model = Self {
            format: Format::Q4IQ,
            files: Vec::new(),
            packed_data: 0..0,
            tensors: HashMap::new(),
            first: String::new(),
            ple: PleMetadata::default(),
        };
        model.add_file(path, ple_only)?;
        if matches!(model.format, Format::Gguf(_)) && !ple_only {
            for sibling in gguf::siblings(path) {
                model.add_file(&sibling, false)?;
            }
        }
        if !matches!(model.format, Format::Gguf(_)) && model.tensor("ple.multipliers").is_some() {
            let mut read = |key: &str, n: usize| -> Result<Vec<i64>> {
                let t = model.require(key)?;
                let ty = if model.format == Format::Q4B { 4 } else { 27 };
                if t.dtype != ty || t.nbytes != Some((8 * n) as u64) {
                    return Err(invalid(format!("invalid {key}")));
                }
                let mut buf = [0; 128];
                model.read_tensor_at(key, 0, &mut buf[..8 * n])?;
                Ok(buf.as_chunks::<8>().0[..n]
                    .iter()
                    .copied()
                    .map(i64::from_le_bytes)
                    .collect())
            };
            model.ple = PleMetadata {
                multipliers: read("ple.multipliers", 3)?,
                offsets: read("ple.offsets", 16)?,
                vocab_sizes: read("ple.vocab_sizes", 16)?,
            };
        }
        Ok(model)
    }

    fn add_file(&mut self, path: &Path, ple_only: bool) -> Result<()> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(invalid("expected a regular model file"));
        }
        let size = metadata.len();
        let mut r = BufReader::new(file);
        let mut magic = [0; 8];
        r.read_exact(&mut magic)?;
        let format = if &magic[..4] == b"GGUF" {
            let v = u32::from_le_bytes(magic[4..].try_into().unwrap());
            if !(2..=3).contains(&v) {
                return Err(invalid("unsupported GGUF version"));
            }
            Format::Gguf(v)
        } else {
            let mut version = [0; 4];
            r.read_exact(&mut version)?;
            if u32::from_le_bytes(version) != 1 {
                return Err(invalid("unsupported packed model version"));
            }
            match u64::from_le_bytes(magic) {
                0x3151_4934_514E_434E => Format::Q4IQ,
                0x3142_3451_4A53_434E => Format::Q4B,
                _ => return Err(invalid("unknown model file magic")),
            }
        };
        if !self.files.is_empty() && self.format != format {
            return Err(invalid(format!("incompatible shard {}", path.display())));
        }
        self.format = format;
        let mut entries = match format {
            Format::Gguf(_) => gguf::parse(
                &mut r,
                size,
                ple_only,
                self.files.is_empty().then_some(&mut self.ple),
            )?,
            _ => flat(&mut r, format, size, &mut self.packed_data)?,
        };
        if self.files.is_empty() {
            self.first = entries
                .first()
                .ok_or_else(|| invalid("empty tensor table"))?
                .0
                .clone();
        }
        entries.sort_unstable_by_key(|(_, t)| t.offset);
        let mut end = 0;
        for (name, mut t) in entries {
            if t.offset < end {
                return Err(invalid(format!("tensor overlap at {name}")));
            }
            end = t.offset + t.nbytes.unwrap_or(0);
            t.shard = self.files.len();
            if self.tensors.insert(name, t).is_some() {
                return Err(invalid(format!("duplicate tensor in {}", path.display())));
            }
        }
        self.files.push(r.into_inner());
        Ok(())
    }

    pub fn format(&self) -> Format {
        self.format
    }
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }
    /// The same open file and full payload range used by the native Q4B upload.
    pub fn q4b_data(&self) -> Option<(&File, std::ops::Range<u64>)> {
        (self.format == Format::Q4B).then(|| (&self.files[0], self.packed_data.clone()))
    }
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors.iter().map(|(name, t)| (name.as_str(), t))
    }
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
    /// Borrow the validated descriptor for positional I/O, without reopening a path.
    pub fn shard_file(&self, index: usize) -> Option<&File> {
        self.files.get(index)
    }
    pub fn shard_count(&self) -> usize {
        self.files.len()
    }
    pub fn ple_metadata(&self) -> &PleMetadata {
        &self.ple
    }

    fn require(&self, name: &str) -> Result<&Tensor> {
        self.tensor(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    /// Read exactly out.len() raw bytes at a tensor-relative offset.
    pub fn read_tensor_at(&mut self, name: &str, relative: u64, out: &mut [u8]) -> Result<()> {
        let t = self.require(name)?;
        let bytes = t
            .nbytes
            .ok_or_else(|| Error::new(ErrorKind::Unsupported, "unknown GGML type"))?;
        if relative > bytes || out.len() as u64 > bytes - relative {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("read exceeds {name}"),
            ));
        }
        let position = t.offset + relative;
        let shard = t.shard;
        let file = &mut self.files[shard];
        file.seek(SeekFrom::Start(position))?;
        file.read_exact(out)
    }

    /// Read a raw, block-aligned row. Leading dimensions are flattened.
    pub fn read_row(&mut self, name: &str, row: u64, out: &mut [u8]) -> Result<()> {
        let size = self
            .require(name)?
            .row_bytes
            .ok_or_else(|| Error::new(ErrorKind::Unsupported, "no independent encoded row"))?;
        if out.len() as u64 != size {
            return Err(invalid("row buffer has wrong length"));
        }
        self.read_tensor_at(name, product(row, size)?, out)
    }
}
