//! Qwen4 NVFP4 keeps a separate row-major FP8 PLE table in safetensors.
use super::invalid;
use serde::de::{Error, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::fs::{self, File};
use std::io::{BufReader, Read, Result};
use std::path::Path;
use std::sync::Arc;

const COUNT: usize = 128;
const SHAPE: [u64; 2] = [1_250_028, 128];
pub const FP8_SHARD_BYTES: u64 = SHAPE[0] * SHAPE[1];

pub struct Fp8Shard {
    pub file: Arc<File>,
    pub offset: u64,
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: [u64; 2],
    data_offsets: [u64; 2],
}

// Visit each key before a map could silently coalesce duplicate shard names.
struct Header<'a> {
    slots: &'a mut [Option<Fp8Shard>],
    file: &'a Arc<File>,
    base: u64,
    payload: u64,
}

impl<'de> Visitor<'de> for Header<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a safetensors header")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut entries: M) -> std::result::Result<(), M::Error> {
        let mut ranges = Vec::new();
        while let Some(name) = entries.next_key::<String>()? {
            let Some((_, suffix)) = name.rsplit_once("ngram_embedding.shard_") else {
                entries.next_value::<IgnoredAny>()?;
                continue;
            };
            let id = suffix.strip_suffix(".weight").unwrap_or(suffix);
            let slot = id
                .parse::<usize>()
                .ok()
                .and_then(|i| self.slots.get_mut(i))
                .ok_or_else(|| M::Error::custom(format!("invalid PLE shard {id}")))?;
            if slot.is_some() {
                return Err(M::Error::custom(format!("duplicate PLE shard {id}")));
            }
            let entry = entries.next_value::<Entry>()?;
            let [start, end] = entry.data_offsets;
            if entry.dtype != "F8_E4M3"
                || entry.shape != SHAPE
                || end > self.payload
                || end.checked_sub(start) != Some(FP8_SHARD_BYTES)
            {
                return Err(M::Error::custom(format!("invalid PLE tensor {name}")));
            }
            ranges.push((start, end));
            *slot = Some(Fp8Shard {
                file: Arc::clone(self.file),
                offset: self.base + start,
            });
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(M::Error::custom("overlapping PLE shards"));
        }
        Ok(())
    }
}

/// Open each physical file once and return all logical shards in row order.
/// The handles remain open so the reader uses exactly the files it checked.
pub fn fp8_ple(dir: impl AsRef<Path>) -> Result<Vec<Fp8Shard>> {
    let mut slots: [Option<Fp8Shard>; COUNT] = std::array::from_fn(|_| None);
    for item in fs::read_dir(dir)? {
        let path = item?.path();
        if path.extension().is_none_or(|ext| ext != "safetensors") || !path.is_file() {
            continue;
        }
        let file = Arc::new(File::open(path)?);
        let mut reader = &*file;
        let mut len = [0; 8];
        reader.read_exact(&mut len)?;
        let len = u64::from_le_bytes(len);
        if len > 256 << 20 {
            return Err(invalid("FP8 PLE header too large"));
        }
        let base = 8 + len;
        let payload = file
            .metadata()?
            .len()
            .checked_sub(base)
            .ok_or_else(|| invalid("truncated FP8 PLE header"))?;
        let mut json = serde_json::Deserializer::from_reader(BufReader::new(reader.take(len)));
        json.deserialize_map(Header {
            slots: &mut slots,
            file: &file,
            base,
            payload,
        })?;
        json.end()?;
    }
    slots
        .into_iter()
        .enumerate()
        .map(|(i, slot)| slot.ok_or_else(|| invalid(format!("missing FP8 PLE shard {i}"))))
        .collect()
}
