use super::{PleMetadata, Tensor, ggml, invalid, product};
use std::fs::File;
use std::io::{BufReader, Read, Result};
use std::path::{Path, PathBuf};

pub(super) fn siblings(path: &Path) -> Vec<PathBuf> {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return vec![];
    };
    let Some((prefix, total)) = name
        .strip_suffix(".gguf")
        .and_then(|s| s.rsplit_once("-of-"))
    else {
        return vec![];
    };
    let Some((base, index)) = prefix.rsplit_once('-') else {
        return vec![];
    };
    if ![index, total]
        .iter()
        .all(|s| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()))
    {
        return vec![];
    }
    let count = total.parse::<u32>().unwrap();
    let current = index.parse::<u32>().unwrap();
    if count > 9999 {
        return vec![];
    }
    // A GSQ-RCO first shard can contain the complete trunk on its own.
    (1..=count)
        .filter(|&n| n != current)
        .map(|n| path.with_file_name(format!("{base}-{n:05}-of-{total}.gguf")))
        .filter(|p| p.is_file())
        .collect()
}

struct Header<'a> {
    r: &'a mut BufReader<File>,
    pos: u64,
    limit: u64,
}

impl Header<'_> {
    fn advance(&mut self, len: u64) -> Result<()> {
        if len > self.limit - self.pos {
            return Err(invalid("truncated or oversized GGUF header"));
        }
        self.pos += len;
        Ok(())
    }

    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.advance(N as u64)?;
        let mut raw = [0; N];
        self.r.read_exact(&mut raw)?;
        Ok(raw)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }

    fn name(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len == 0 || len > 64 << 20 {
            return Err(invalid("invalid GGUF name length"));
        }
        self.advance(len)?;
        let mut bytes = vec![0; len as usize];
        self.r.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| invalid("non-UTF8 GGUF name"))
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        self.advance(n)?;
        self.r
            .seek_relative(i64::try_from(n).map_err(|_| invalid("GGUF seek overflow"))?)
    }

    fn value(
        &mut self,
        ty: u32,
        count: u64,
        depth: u8,
        mut capture: Option<&mut Vec<i64>>,
    ) -> Result<()> {
        let width = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 | 9 => {
                if ty == 9 && depth >= 16 {
                    return Err(invalid("GGUF arrays nested too deeply"));
                }
                if count > (self.limit - self.pos) / 8 {
                    return Err(invalid("GGUF array too large"));
                }
                for _ in 0..count {
                    if ty == 8 {
                        let bytes = self.u64()?;
                        self.skip(bytes)?;
                    } else {
                        let elem = self.u32()?;
                        let n = self.u64()?;
                        self.value(elem, n, depth + 1, capture.take())?;
                    }
                }
                return Ok(());
            }
            _ => return Err(invalid("unknown GGUF metadata type")),
        };
        // Only keep the three small Qwen4 PLE arrays. Skip tokenizer tables and
        // all other fixed-width metadata in one bounded seek.
        if let Some(values) = capture.filter(|_| depth == 1 && count <= 16 && !matches!(ty, 6 | 12))
        {
            for _ in 0..count {
                values.push(match ty {
                    0 | 7 => u8::from_le_bytes(self.read()?) as i64,
                    1 => i8::from_le_bytes(self.read()?) as i64,
                    2 => u16::from_le_bytes(self.read()?) as i64,
                    3 => i16::from_le_bytes(self.read()?) as i64,
                    4 => self.u32()? as i64,
                    5 => i32::from_le_bytes(self.read()?) as i64,
                    _ => i64::from_le_bytes(self.read()?),
                });
            }
            Ok(())
        } else {
            self.skip(product(count, width)?)
        }
    }
}

pub(super) fn parse(
    r: &mut BufReader<File>,
    size: u64,
    ple_only: bool,
    mut ple: Option<&mut PleMetadata>,
) -> Result<Vec<(String, Tensor)>> {
    let mut head = Header {
        r,
        pos: 8,
        limit: if ple_only { size } else { size.min(64 << 20) },
    };
    let nt = head.u64()?;
    let nk = head.u64()?;
    if nt > 1 << 20 || nk > 1 << 20 {
        return Err(invalid("implausible GGUF entry count"));
    }
    let mut alignment = 32;
    for _ in 0..nk {
        let key = head.name()?;
        let kind = head.u32()?;
        if key == "general.alignment" {
            if kind != 4 {
                return Err(invalid("general.alignment must be U32"));
            }
            alignment = u64::from(head.u32()?);
            continue;
        }
        let capture = ple.as_deref_mut().and_then(|p| match key.as_str() {
            "qwen4exp.ple.layer_multipliers" => Some(&mut p.multipliers),
            "qwen4exp.ple.head_offsets" => Some(&mut p.offsets),
            "qwen4exp.ple.head_vocab_sizes" => Some(&mut p.vocab_sizes),
            _ => None,
        });
        head.value(kind, 1, 0, capture)?;
    }
    if alignment == 0
        || (ple_only && alignment % 8 != 0)
        || (!ple_only && (!alignment.is_power_of_two() || alignment > 1 << 20))
    {
        return Err(invalid("invalid GGUF alignment"));
    }
    let mut entries = Vec::new();
    for _ in 0..nt {
        let name = head.name()?;
        let rank = head.u32()?;
        if rank > 4 {
            return Err(invalid(format!("unsupported tensor rank for {name}")));
        }
        let mut shape = Vec::new();
        let mut elements = 1;
        for _ in 0..rank {
            let d = head.u64()?;
            if d == 0 {
                return Err(invalid(format!("zero dimension in {name}")));
            }
            elements = product(elements, d)?;
            shape.push(d);
        }
        shape.reverse();
        let dtype = head.u32()?;
        let offset = head.u64()?;
        if ple_only && offset % alignment != 0 {
            return Err(invalid("misaligned PLE tensor"));
        }
        let mut tensor = Tensor {
            shape,
            dtype,
            offset,
            shard: 0,
            nbytes: None,
            row_bytes: None,
        };
        if let Some((block, bytes)) = ggml(dtype) {
            if elements % block != 0 {
                return Err(invalid(format!("partial GGML block in {name}")));
            }
            tensor.nbytes = Some(product(elements / block, bytes)?);
            let width = tensor.shape.last().copied().unwrap_or(1);
            if width % block == 0 {
                tensor.row_bytes = Some(product(width / block, bytes)?);
            }
        }
        entries.push((name, tensor));
    }
    let base = head
        .pos
        .checked_add((alignment - head.pos % alignment) % alignment)
        .ok_or_else(|| invalid("GGUF base offset overflow"))?;
    if base > size {
        return Err(invalid("GGUF data starts past end of file"));
    }
    for (name, t) in &mut entries {
        if t.offset > size - base || t.nbytes.unwrap_or(0) > size - base - t.offset {
            return Err(invalid(format!("GGUF tensor {name} exceeds file length")));
        }
        t.offset += base;
    }
    Ok(entries)
}
