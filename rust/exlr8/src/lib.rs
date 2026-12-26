//! CPU reference for EXLR8 v4 expert projections. See README for the supported subset.
#![forbid(unsafe_code)]

mod manifest;
pub mod mistral5;
pub mod qwen4;
mod shard;
mod tile;

pub use manifest::{Expert, Manifest, Matrix, Projection};
pub use shard::{DenseShard, ExpertFiles, PackedProjection, Shard};
pub use tile::{Codebook, Encoding};

use std::io::{Error, ErrorKind};

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, message.into())
}

// A repeated layer or tensor name must not silently supersede an earlier value.
fn unique_map<'de, D, K, V>(deserializer: D) -> Result<std::collections::BTreeMap<K, V>, D::Error>
where
    D: serde::Deserializer<'de>,
    K: serde::Deserialize<'de> + Ord,
    V: serde::Deserialize<'de>,
{
    use serde::de::{Error, MapAccess, Visitor};
    use std::collections::BTreeMap;
    use std::marker::PhantomData;
    struct Unique<K, V>(PhantomData<(K, V)>);
    impl<'de, K: serde::Deserialize<'de> + Ord, V: serde::Deserialize<'de>> Visitor<'de>
        for Unique<K, V>
    {
        type Value = BTreeMap<K, V>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a map with distinct keys")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((key, value)) = map.next_entry()? {
                if out.insert(key, value).is_some() {
                    return Err(A::Error::custom("duplicate object key"));
                }
            }
            Ok(out)
        }
    }
    deserializer.deserialize_map(Unique(PhantomData))
}
