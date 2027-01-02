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
        self.bounded_name(64 << 20)
    }

    fn bounded_name(&mut self, max: u64) -> Result<String> {
        let len = self.u64()?;
        if len == 0 || len > max {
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

pub fn general_name(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let file = File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    if size < 24 {
        return None;
    }
    let mut reader = BufReader::new(file);
    let mut head = Header {
        r: &mut reader,
        pos: 0,
        limit: size.min(64 << 20),
    };
    if head.read::<4>().ok()? != *b"GGUF" || !(2..=3).contains(&head.u32().ok()?) {
        return None;
    }
    let tensors = head.u64().ok()?;
    let entries = head.u64().ok()?;
    if tensors > 1 << 20 || entries > 1 << 20 {
        return None;
    }
    for _ in 0..entries {
        let key = head.bounded_name(4096).ok()?;
        let kind = head.u32().ok()?;
        if key == "general.name" {
            if kind != 8 {
                return None;
            }
            return head
                .bounded_name(4096)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty() && !s.contains(char::is_control));
        }
        head.value(kind, 1, 0, None).ok()?;
    }
    None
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

#[cfg(test)]
mod tests {
    use super::general_name;
    use std::io::Write;

    fn write_gguf(path: &std::path::Path, kvs: &[(&str, Option<&str>)]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, value) in kvs {
            buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            match value {
                Some(text) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
                    buf.extend_from_slice(text.as_bytes());
                }
                None => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                }
            }
        }
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&buf).unwrap();
    }

    #[test]
    fn general_name_reads_gguf_metadata_and_skips_other_entries() {
        let dir = tempfile::Builder::new()
            .prefix("gguf-name-")
            .tempdir()
            .unwrap();
        let path = dir.path().join("m.gguf");
        write_gguf(
            &path,
            &[
                ("general.architecture", Some("qwen4exp")),
                ("general.name", Some("Agent Venus 35BA3B")),
                ("general.alignment", None),
            ],
        );
        assert_eq!(general_name(&path).as_deref(), Some("Agent Venus 35BA3B"));
    }

    #[test]
    fn general_name_returns_none_without_the_key_or_on_non_gguf() {
        let dir = tempfile::Builder::new()
            .prefix("gguf-name-")
            .tempdir()
            .unwrap();
        let path = dir.path().join("m.gguf");
        write_gguf(&path, &[("general.alignment", None)]);
        assert_eq!(general_name(&path), None);
        for value in [None, Some("   "), Some("invalid\0id")] {
            write_gguf(&path, &[("general.name", value)]);
            assert_eq!(general_name(&path), None);
        }
        let plain = dir.path().join("plain.gguf");
        std::fs::write(&plain, b"not a gguf file").unwrap();
        assert_eq!(general_name(&plain), None);
        assert_eq!(general_name(&dir.path().join("absent.gguf")), None);
    }
}
