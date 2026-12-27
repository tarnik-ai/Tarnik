use crate::{invalid, unique_map, Encoding, Expert, Manifest, Matrix, Projection};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Result, Seek, SeekFrom};
use std::path::Path;
use xxhash_rust::xxh64::Xxh64;

mod dense;
mod qwen_matrix;
mod qwen_vocab;
pub use dense::DenseShard;
pub use qwen_vocab::Vocab;

const ALIGN: usize = 65536;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Expert,
    Plain,
    QwenDense,
}
// Only this Nano release uses the historical scheme label with
// metadata constants omitted and explicit -f16 tensor keys. It is not a general alias.
const NANO_SCHEME: &str = "exlr8-e4m3-v2";
const NANO_WEIGHTS: &str = "c72be3f5c5f7b41c0ed8fff15e244dd24895ea5dc9e9e2259085eb599b2de7c5";
const NANO_SET: &str = "967cb28e8232d1a98b910fce99e8600f0ef1f1ca0fd117570abf43c45738868d";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct Header {
    #[serde(skip)]
    data_start: u64,
    #[serde(rename = "__metadata__", deserialize_with = "unique_map")]
    meta: BTreeMap<String, String>,
    #[serde(flatten, deserialize_with = "unique_map")]
    tensors: BTreeMap<String, Tensor>,
}

impl Header {
    fn read<R: Read + Seek>(source: &mut R, max: u64) -> Result<(Self, u64)> {
        let file_len = source.seek(SeekFrom::End(0))?;
        source.rewind()?;
        let mut len = [0; 8];
        source.read_exact(&mut len)?;
        let start = u64::from_le_bytes(len)
            .checked_add(8)
            .filter(|&n| n <= file_len && n <= max && n % 8 == 0)
            .ok_or_else(|| invalid("invalid EXLR8 header length"))?;
        let mut json = vec![0; start as usize - 8];
        source.read_exact(&mut json)?;
        let mut header: Header = serde_json::from_slice(&json)?;
        header.data_start = start;
        Ok((header, file_len))
    }

    fn field(&self, key: &str) -> Result<&str> {
        self.meta
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| invalid(format!("missing metadata {key}")))
    }

    fn validate(&self, file_len: u64) -> Result<()> {
        if self.field("format")? != "exlr8-v4" {
            return Err(invalid("unsupported EXLR8 format"));
        }
        match self.field("scheme")? {
            "exlr8-trellis-v4" => {
                if self.data_start != ALIGN as u64 && self.field("contents")? != "index" {
                    return Err(invalid("only index files can use compact headers"));
                }
            }
            NANO_SCHEME
                if self.data_start == ALIGN as u64
                    && self.field("weights_id")? == NANO_WEIGHTS
                    && self.field("pad_halves")? == "false" =>
            {
                match (self.field("contents")?, self.field("codebook")?) {
                    ("index", "routed=pmul1x-f16,shared=mul1-f16")
                    | ("trellis", "pmul1x-f16" | "mul1-f16") => (),
                    _ => return Err(invalid("unexpected Nano codebook")),
                }
            }
            _ => return Err(invalid("unsupported EXLR8 scheme or weights ID")),
        }
        self.validate_spans(file_len - self.data_start, Layout::Expert)
    }

    fn validate_spans(&self, payload: u64, layout: Layout) -> Result<()> {
        let dense = layout == Layout::Plain;
        let aligned = dense || (layout == Layout::Expert && self.data_start == ALIGN as u64);
        let mut spans = Vec::new();
        for (name, t) in &self.tensors {
            let pad = name.starts_with("__pad.");
            let size: u64 = match (dense, t.dtype.as_str()) {
                (_, "U8") if pad => 1,
                (false, "I8" | "U8") => 1,
                (false, "F16") => 2,
                (_, "BF16") if layout != Layout::Expert => 2,
                (_, "F32") | (false, "I32") => 4,
                (false, "U64" | "I64") => 8,
                _ => return Err(invalid(format!("unsupported dtype for {name}"))),
            };
            let [a, b] = t.data_offsets;
            let bytes = t
                .shape
                .iter()
                .try_fold(size, |n, &d| n.checked_mul(d as u64));
            if b <= a
                || bytes != Some(b - a)
                || (dense && !(1..=2).contains(&t.shape.len()))
                || (pad && t.dtype != "U8")
                || (!pad && aligned && a % ALIGN as u64 != 0)
            {
                return Err(invalid(format!("invalid tensor span for {name}")));
            }
            spans.push((a, b));
        }
        spans.sort_unstable();
        let mut end = 0;
        for (a, b) in spans {
            if a != end {
                return Err(invalid("overlapping tensors or undeclared gaps"));
            }
            end = b;
        }
        if end == 0 || end != payload {
            return Err(invalid("tensor spans disagree with file length"));
        }
        Ok(())
    }

    fn start(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<u64> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| invalid(format!("missing {name}")))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(invalid(format!("wrong type or shape for {name}")));
        }
        Ok(self.data_start + t.data_offsets[0])
    }

    // Offsets refer to a single row of a shape-checked tensor.
    fn row(&self, name: &str, dtype: &str, shape: &[usize], row: usize, len: usize) -> Result<u64> {
        Ok(self.start(name, dtype, shape)? + (row * len) as u64)
    }

    fn check_layer(&self, matrix: &Matrix<'_>, role: &str) -> Result<()> {
        if self.field("layer")?.parse::<u32>().ok() != Some(matrix.layer)
            || self.meta.get("contents").is_some_and(|s| s != role)
            || (self.field("scheme")? == NANO_SCHEME && matrix.set_id != NANO_SET)
            || self.meta.get("set_id").is_some_and(|s| s != matrix.set_id)
        {
            return Err(invalid("shard does not match the manifest layer or set"));
        }
        Ok(())
    }

    fn codes(&self, m: &Matrix<'_>, prefix: &str) -> Result<(u64, usize)> {
        let book = m.encoding.codebook();
        let text = self.field("codebook")?.to_ascii_lowercase();
        let fields: Vec<_> = text
            .split(|c: char| c.is_whitespace() || c == ',')
            .collect();
        let nano = self.field("scheme")? == NANO_SCHEME;
        if nano {
            let valid = match m.expert {
                Expert::Shared => {
                    m.hidden == 3072 && m.encoding.twice_k() == 12 && book.name() == "mul1-f16"
                }
                Expert::Routed(_) => {
                    m.hidden == 768
                        && m.experts == 512
                        && matches!(m.encoding.twice_k(), 3 | 4 | 6)
                        && book.name() == "pmul1x-f16"
                }
            };
            if m.gated || m.intermediate != 4096 || !valid {
                return Err(invalid("unexpected Nano expert layout"));
            }
        }
        if fields[0] != book.name()
            || (!nano
                && book
                    .multipliers()
                    .iter()
                    .any(|n| !fields.contains(&format!("0x{n:08x}").as_str())))
            || self.field("k")?.parse::<f64>().ok() != Some(f64::from(m.encoding.twice_k()) / 2.)
            || self.field("gate_up_order")? != "grouped"
            || self.field("down_order")? != "item128"
        {
            return Err(invalid(
                "width, codebook or tile order disagrees with the requested projection",
            ));
        }
        for key in self.tensors.keys() {
            let name = key.strip_prefix("shared.").unwrap_or(key);
            if let Some(suffix) = name.strip_prefix("trellis.") {
                if suffix.split_once('.').map(|(_, s)| s) != Some(book.name()) {
                    return Err(invalid("missing or conflicting codebook suffix"));
                }
            }
        }
        let size = m.unit_bytes();
        let stride = match self.field("pad_halves")? {
            "true" => size.div_ceil(ALIGN) * ALIGN,
            "false" => size,
            _ => return Err(invalid("invalid pad_halves")),
        };
        let total = stride
            .checked_mul(m.intermediate / 128)
            .and_then(|n| n.checked_mul(m.experts))
            .ok_or_else(|| invalid("padded codes size overflow"))?;
        let name = format!("{prefix}trellis.{}.{}", m.projection.name(), book.name());
        Ok((self.start(&name, "U8", &[total])?, stride))
    }
}

/// Seekable index or width file. Opening reads only the header (at most 64 KiB).
pub struct Shard<R> {
    source: R,
    header: Header,
}

impl<R: Read + Seek> Shard<R> {
    pub fn open(mut source: R) -> Result<Self> {
        let (header, file_len) = Header::read(&mut source, ALIGN as u64)?;
        header.validate(file_len)?;
        Ok(Self { source, header })
    }

    fn read_at(&mut self, at: u64, len: usize) -> Result<Vec<u8>> {
        let mut bytes = vec![0; len];
        self.source.seek(SeekFrom::Start(at))?;
        self.source.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

fn halves(bytes: &[u8]) -> Result<Vec<f32>> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| {
            let bits = u32::from(u16::from_le_bytes(*b));
            let sign = (bits & 0x8000) << 16;
            let frac = bits & 0x3ff;
            let mag = match (bits >> 10) & 31 {
                0 => (frac as f32 / 16_777_216.).to_bits(),
                31 => return Err(invalid("nonfinite half scale")),
                exp => ((exp + 112) << 23) | (frac << 13),
            };
            Ok(f32::from_bits(sign | mag))
        })
        .collect()
}

fn rotate(vector: &mut [f32]) {
    for block in vector.as_chunks_mut::<128>().0 {
        let mut span = 1;
        while span < 128 {
            for pair in block.chunks_exact_mut(span * 2) {
                let (l, r) = pair.split_at_mut(span);
                for (x, y) in l.iter_mut().zip(r) {
                    (*x, *y) = (*x + *y, *x - *y);
                }
            }
            span *= 2;
        }
        for x in block {
            *x /= 128_f32.sqrt();
        }
    }
}

// Each output has exactly one writer. Keep the input reduction order unchanged.
fn rows<T: Send>(
    part: &mut [T],
    project: impl Fn((usize, &mut T)) -> Result<()> + Send + Sync,
) -> Result<()> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        part.par_iter_mut().enumerate().try_for_each(project)
    }
    #[cfg(not(feature = "parallel"))]
    part.iter_mut().enumerate().try_for_each(project)
}

// Trellis projections have one 128-channel segment on the sharded side of
// each unit. Bound buffering even on the vocabulary head.
fn trellis(
    encoding: Encoding,
    down: bool,
    x: &[f32],
    y: &mut [f32],
    mut read: impl FnMut(usize, &mut [u8]) -> Result<()>,
) -> Result<()> {
    let x = x.as_chunks::<128>().0;
    let y = y.as_chunks_mut::<128>().0;
    let (units, width) = if down {
        (x.len(), y.len())
    } else {
        (y.len(), x.len())
    };
    let block = 64 * encoding.tile_bytes();
    let stride = width * block;
    let batch = if cfg!(feature = "parallel") {
        (2 * 1024 * 1024 / stride).clamp(1, units)
    } else {
        1
    };
    let mut bytes = vec![0; batch * stride];
    for base in (0..units).step_by(batch) {
        let n = batch.min(units - base);
        let buf = &mut bytes[..n * stride];
        for (i, unit) in buf.chunks_exact_mut(stride).enumerate() {
            read(base + i, unit)?;
        }
        // Units partition inputs for down and outputs for gate/up.
        let (inputs, outputs, input_stride, output_stride) = if down {
            (&x[base..base + n], &mut y[..], stride, block)
        } else {
            (x, &mut y[base..base + n], block, stride)
        };
        rows(outputs, |(i, out)| {
            for (j, input) in inputs.iter().enumerate() {
                let start = i * output_stride + j * input_stride;
                accumulate(encoding, &buf[start..start + block], input, out)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn accumulate(encoding: Encoding, bytes: &[u8], x: &[f32; 128], y: &mut [f32; 128]) -> Result<()> {
    for (t, raw) in bytes.chunks_exact(encoding.tile_bytes()).enumerate() {
        let tile = encoding.decode_tile(raw)?;
        let src = 16 * (t / 8);
        let dst = 16 * (t % 8);
        for (v, row) in x[src..src + 16].iter().zip(tile.as_chunks::<16>().0) {
            for (out, weight) in y[dst..dst + 16].iter_mut().zip(row) {
                *out += v * weight;
            }
        }
    }
    Ok(())
}

/// One checked projection for a caller that needs all units at once.
/// Scales are signed, expanded to the input and output dimensions.
/// Padding follows the shard stride but is always filled with zeroes.
#[derive(Debug)]
pub struct PackedProjection {
    pub codes: Vec<u8>,
    pub unit_stride: usize,
    pub input_scale: Vec<f32>,
    pub output_scale: Vec<f32>,
    pub encoding: Encoding,
    pub projection: Projection,
}

struct Prepared {
    input_scale: Vec<f32>,
    output_scale: Vec<f32>,
    start: u64,
    stride: usize,
    channels: Vec<u8>,
    blocks: Vec<u8>,
    sums: Vec<u8>,
    name: String,
}

impl Prepared {
    fn read_unit<C: Read + Seek>(
        &self,
        codes: &mut Shard<C>,
        u: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        codes
            .source
            .seek(SeekFrom::Start(self.start + (u * self.stride) as u64))?;
        codes.source.read_exact(dst)?;
        let mut hash = Xxh64::new(0);
        hash.update(dst);
        hash.update(&self.channels[u * 256..(u + 1) * 256]);
        hash.update(&self.blocks);
        if hash.digest() != u64::from_le_bytes(self.sums.as_chunks::<8>().0[u]) {
            return Err(invalid(format!(
                "checksum mismatch for {}, unit {u}",
                self.name
            )));
        }
        Ok(())
    }
}

struct Offsets {
    locations: u64,
    sums: u64,
    channels: u64,
    blocks: u64,
    signs: u64,
    start: u64,
    stride: usize,
    name: String,
}

impl Matrix<'_> {
    fn offsets(&self, index: &Header, codes: &Header) -> Result<Offsets> {
        index.check_layer(self, "index")?;
        codes.check_layer(self, "trellis")?;
        if index.field("scheme")? != codes.field("scheme")?
            || index.meta.get("weights_id") != codes.meta.get("weights_id")
            || index
                .meta
                .get("pad_halves")
                .is_some_and(|v| Some(v) != codes.meta.get("pad_halves"))
        {
            return Err(invalid("mismatched index and width shard"));
        }
        let (prefix, expert) = match self.expert {
            Expert::Routed(e) => ("", e),
            Expert::Shared => ("shared.", 0),
        };
        let (start, stride) = codes.codes(self, prefix)?;
        let tag = format!("{prefix}{}", self.encoding.tag());
        let p = self.projection.name();
        let down = self.projection == Projection::Down;
        let count = if self.gated { 3 } else { 2 };
        // Gate, up, down occupy slots 0, 1, 2. Without a gate, up and down are 0, 1.
        let slot = count * expert + self.projection as usize - usize::from(!self.gated);
        let (n, h, i) = (self.experts, self.hidden, self.intermediate);
        let units = i / 128;
        let locations = index.row(
            &format!("{tag}.index"),
            "I64",
            &[n, count, units, 2],
            slot,
            units * 16,
        )?;
        let sums = index.row(
            &format!("{tag}.checksum"),
            "U64",
            &[n, count, units],
            slot,
            units * 8,
        )?;
        let (chan, block, sign) = if down {
            ("suh", "sv_block", "out")
        } else {
            ("svh", "su_block", "in")
        };
        let channels = index.row(&format!("{tag}.{p}.{chan}"), "F16", &[n, i], expert, i * 2)?;
        let blocks = index.row(
            &format!("{tag}.{p}.{block}"),
            "F16",
            &[n, h / 128],
            expert,
            h / 64,
        )?;
        let mut sign_key = format!("{prefix}signs.{sign}");
        if !index.tensors.contains_key(&sign_key) {
            sign_key = format!("signs.{sign}");
        }
        let signs = index.row(&sign_key, "I8", &[h], 0, h)?;
        Ok(Offsets {
            locations,
            sums,
            channels,
            blocks,
            signs,
            start: start + (expert * units * stride) as u64,
            stride,
            name: format!("{tag}.{p}"),
        })
    }

    fn prepare<I: Read + Seek, C>(
        &self,
        index: &mut Shard<I>,
        codes: &Shard<C>,
    ) -> Result<Prepared> {
        let pos = self.offsets(&index.header, &codes.header)?;
        let (h, i) = (self.hidden, self.intermediate);
        let units = i / 128;
        let down = self.projection == Projection::Down;
        let locations = index.read_at(pos.locations, units * 16)?;
        let sums = index.read_at(pos.sums, units * 8)?;
        let channels = index.read_at(pos.channels, i * 2)?;
        let blocks = index.read_at(pos.blocks, h / 64)?;
        let signs = index.read_at(pos.signs, h)?;
        let scales = halves(&blocks)?;
        let mut hidden = Vec::with_capacity(h);
        for (j, b) in signs.into_iter().enumerate() {
            let v = scales[j / 128];
            hidden.push(match b {
                1 => v,
                255 => -v,
                _ => return Err(invalid("expected signs of +/-1")),
            });
        }
        let inner = halves(&channels)?;
        let (input_scale, output_scale) = if down {
            (inner, hidden)
        } else {
            (hidden, inner)
        };
        let (start, stride) = (pos.start, pos.stride);
        let locations = locations.as_chunks::<8>().0;
        for u in 0..units {
            let off = u64::from_le_bytes(locations[2 * u]);
            let len = u64::from_le_bytes(locations[2 * u + 1]);
            if off != start + (u * stride) as u64
                || len != self.unit_bytes() as u64
                || off > i64::MAX as u64
            {
                return Err(invalid(format!(
                    "bad index range for {}, unit {u}",
                    pos.name
                )));
            }
        }
        Ok(Prepared {
            input_scale,
            output_scale,
            start,
            stride,
            channels,
            blocks,
            sums,
            name: pos.name,
        })
    }

    /// Read a single expert projection into owned buffers for a native operator.
    /// No compressed bytes are returned unless every selected unit verifies.
    pub fn pack<I: Read + Seek, C: Read + Seek>(
        &self,
        index: &mut Shard<I>,
        codes: &mut Shard<C>,
    ) -> Result<PackedProjection> {
        let data = self.prepare(index, codes)?;
        // Header::codes checked the padded span for all experts.
        let size = data.stride * (self.intermediate / 128);
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(std::io::Error::other)?;
        bytes.resize(size, 0);
        for (u, unit) in bytes.chunks_exact_mut(data.stride).enumerate() {
            data.read_unit(codes, u, &mut unit[..self.unit_bytes()])?;
        }
        Ok(PackedProjection {
            codes: bytes,
            unit_stride: data.stride,
            input_scale: data.input_scale,
            output_scale: data.output_scale,
            encoding: self.encoding,
            projection: self.projection,
        })
    }

    /// Compute x W in verified units, batched for parallel CPU projection.
    /// A custom projector gets one checked matrix. On error output is unchanged.
    pub fn matvec<I: Read + Seek, C: Read + Seek>(
        &self,
        index: &mut Shard<I>,
        codes: &mut Shard<C>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        if (input.len(), output.len()) != self.shape() {
            return Err(invalid("matvec shape mismatch"));
        }
        if let Some(project) = self.projector {
            if input.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite matvec input"));
            }
            let packed = self.pack(index, codes)?;
            let mut y = vec![f32::NAN; output.len()];
            project(&packed, input, &mut y)?;
            if y.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite matvec result"));
            }
            output.copy_from_slice(&y);
            return Ok(());
        }
        let mut data = self.prepare(index, codes)?;
        let mut x = std::mem::take(&mut data.input_scale);
        for (v, a) in x.iter_mut().zip(input) {
            *v *= a;
        }
        rotate(&mut x);
        let down = self.projection == Projection::Down;
        let mut y = vec![0.; output.len()];
        trellis(self.encoding, down, &x, &mut y, |u, unit| {
            data.read_unit(codes, u, unit)
        })?;
        rotate(&mut y);
        for (v, scale) in y.iter_mut().zip(data.output_scale) {
            *v *= scale;
            if !v.is_finite() {
                return Err(invalid("nonfinite matvec result"));
            }
        }
        output.copy_from_slice(&y);
        Ok(())
    }
}

/// Index and required width shards for one layer in a local experts directory.
/// Only headers are read. Offsets inside index rows and payload checksums are
/// verified on demand by Matrix::matvec or Matrix::pack.
pub struct ExpertFiles {
    pub index: Shard<File>,
    pub codes: BTreeMap<Encoding, Shard<File>>,
}

impl Manifest {
    /// Open every width needed by this layer, checking each projection layout.
    pub fn open_experts(&self, dir: &Path, layer: u32) -> Result<ExpertFiles> {
        use std::collections::btree_map::Entry;
        let open = |tag: &str| {
            let path = dir.join(format!("exlr8-layer-{layer:03}.{tag}.safetensors"));
            File::open(&path)
                .and_then(Shard::open)
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))
        };
        let index = open("index")?;
        let mut codes = BTreeMap::new();
        let experts = (0..self.num_experts())
            .map(Expert::Routed)
            .chain(self.has_shared().then_some(Expert::Shared));
        let mut checked = std::collections::BTreeSet::new();
        for id in experts {
            let up = self.matrix(layer, id, Projection::Up)?;
            for p in [Projection::Up, Projection::Down, Projection::Gate] {
                if p == Projection::Gate && !up.gated {
                    continue;
                }
                let m = self.matrix(layer, id, p)?;
                // The tensor shape covers all routed experts at this width.
                if !checked.insert((id == Expert::Shared, p as u8, m.encoding)) {
                    continue;
                }
                let shard = match codes.entry(m.encoding) {
                    Entry::Occupied(e) => e.into_mut(),
                    Entry::Vacant(e) => e.insert(open(&m.encoding.tag())?),
                };
                m.offsets(&index.header, &shard.header)?;
            }
        }
        Ok(ExpertFiles { index, codes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary16_side_data() {
        let vals = halves(&[1, 0, 1, 128, 0, 188, 255, 123]).unwrap();
        assert_eq!(vals, [2f32.powi(-24), -2f32.powi(-24), -1., 65504.]);
        assert!(halves(&[0, 124]).is_err());
        assert!(halves(&[1, 124]).is_err());
    }
}
