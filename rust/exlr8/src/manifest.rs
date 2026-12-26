use crate::{invalid, unique_map, Codebook, Encoding, PackedProjection};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Result;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Expert {
    Routed(usize),
    Shared,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Projection {
    Gate,
    Up,
    Down,
}

impl Projection {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

type Projector = fn(&PackedProjection, &[f32], &mut [f32]) -> Result<()>;

/// One validated expert projection. All its 128-channel units share one encoding.
#[derive(Debug, Clone, Copy)]
pub struct Matrix<'a> {
    pub(crate) set_id: &'a str,
    pub(crate) layer: u32,
    pub(crate) expert: Expert,
    pub(crate) experts: usize,
    pub(crate) projection: Projection,
    pub(crate) gated: bool,
    pub(crate) hidden: usize,
    pub(crate) intermediate: usize,
    pub(crate) encoding: Encoding,
    pub(crate) projector: Option<Projector>,
}

impl Matrix<'_> {
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// (input, output) dimensions.
    pub fn shape(&self) -> (usize, usize) {
        if self.projection == Projection::Down {
            (self.intermediate, self.hidden)
        } else {
            (self.hidden, self.intermediate)
        }
    }

    pub fn unit_bytes(&self) -> usize {
        self.hidden * self.encoding.tile_bytes() / 2
    }
}

#[derive(Deserialize)]
struct Document {
    format: String,
    set_id: String,
    #[serde(default)]
    model: Value,
    #[serde(default)]
    name: Value,
    #[serde(default)]
    dense: Value,
    #[serde(default)]
    ple: Value,
    hidden_size: usize,
    shared_hidden_size: Option<usize>,
    moe_intermediate_size: usize,
    nh: usize,
    num_experts: usize,
    #[serde(default)]
    shared_expert: bool,
    requires: Requirements,
    #[serde(deserialize_with = "unique_map")]
    layers: BTreeMap<u32, Layer>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Requirements {
    trellis: Vec<String>,
    stores: Vec<String>,
    mixing: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    gate: Option<Value>,
    up: Value,
    down: Value,
    shared: Option<Box<Layer>>,
}

// Empty gate = two projections. Scalars are kept as a single entry.
type Widths = [Vec<Encoding>; 3];

/// The expert portion of a v4 JSON manifest and recognized Qwen4 dense overrides.
#[derive(Debug)]
pub struct Manifest {
    set_id: String,
    projector: Option<Projector>,
    pub(crate) qwen_dense: Option<&'static str>,
    pub(crate) qwen_ple_bf16: bool,
    hidden: usize,
    shared_hidden: Option<usize>,
    intermediate: usize,
    experts: usize,
    layers: BTreeMap<u32, (Widths, Option<Widths>)>,
}

fn check_dimensions(h: usize, i: usize, e: usize) -> Result<()> {
    if h == 0 || i == 0 || e == 0 || h % 128 != 0 || i % 128 != 0 {
        return Err(invalid(
            "expected nonzero dimensions and multiples of 128 for H and I",
        ));
    }
    // Bound the largest unpadded payload and index calculations, including all experts.
    h.checked_mul(i)
        .and_then(|n| n.checked_mul(e))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| invalid("expert dimensions overflow"))?;
    Ok(())
}

fn declarations(req: &Requirements) -> Result<BTreeMap<u8, Encoding>> {
    if !req.stores.is_empty()
        || !matches!(
            req.mixing.as_str(),
            "uniform" | "per_projection" | "per_expert"
        )
    {
        return Err(invalid("unsupported EXLR8 store or mixing mode"));
    }
    let mut out = BTreeMap::new();
    for item in &req.trellis {
        let (tag, name) = item
            .split_once(' ')
            .ok_or_else(|| invalid("bad trellis declaration"))?;
        let book = match name {
            "mul1-f16" => Codebook::Mul1F16,
            "pmul1x-f16" => Codebook::Pmul1xF16,
            _ => return Err(invalid(format!("unsupported codebook {name}"))),
        };
        let e = (1..=12)
            .filter_map(|k| Encoding::new(book, k).ok())
            .find(|e| e.tag() == tag)
            .ok_or_else(|| invalid("invalid trellis width"))?;
        if out.insert(e.twice_k(), e).is_some() {
            return Err(invalid("multiple declarations for one width"));
        }
    }
    Ok(out)
}

impl Manifest {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let doc: Document = serde_json::from_slice(bytes)?;
        if doc.format != "exlr8-v4-manifest"
            || doc.set_id.len() != 64
            || !doc.set_id.bytes().all(|b| b.is_ascii_hexdigit())
            || doc.layers.is_empty()
            || doc.nh != doc.moe_intermediate_size / 128
            || doc.shared_expert != doc.shared_hidden_size.is_some()
        {
            return Err(invalid("invalid EXLR8 manifest metadata"));
        }
        check_dimensions(doc.hidden_size, doc.moe_intermediate_size, doc.num_experts)?;
        if let Some(h) = doc.shared_hidden_size {
            check_dimensions(h, doc.moe_intermediate_size, 1)?;
        }
        let available = declarations(&doc.requires)?;
        let mut used = BTreeSet::new();
        let mut parse = |entry: &Layer, count: usize| -> Result<Widths> {
            let mut out = Widths::default();
            for (dest, value) in
                out.iter_mut()
                    .zip([entry.gate.as_ref(), Some(&entry.up), Some(&entry.down)])
            {
                let Some(v) = value else { continue };
                let values = match v.as_array() {
                    Some(list) if doc.requires.mixing == "per_expert" && list.len() == count => {
                        list.as_slice()
                    }
                    Some(_) => return Err(invalid("unexpected width array or wrong expert count")),
                    None => std::slice::from_ref(v),
                };
                for value in values {
                    let k = value
                        .as_f64()
                        .ok_or_else(|| invalid("expected numeric expert width"))?;
                    let e = available
                        .values()
                        .find(|e| f64::from(e.twice_k()) == k * 2.)
                        .ok_or_else(|| invalid("undeclared expert width"))?;
                    used.insert(e.twice_k());
                    dest.push(*e);
                }
            }
            if doc.requires.mixing == "uniform" && out.iter().flatten().any(|v| v != &out[1][0]) {
                return Err(invalid("uniform projections have differing widths"));
            }
            Ok(out)
        };
        let mut layers = BTreeMap::new();
        for (id, layer) in doc.layers {
            if layer.shared.is_some() != doc.shared_expert
                || layer.shared.as_ref().is_some_and(|s| s.shared.is_some())
            {
                return Err(invalid("shared expert layout disagrees with manifest"));
            }
            let routed = parse(&layer, doc.num_experts)?;
            let shared = layer.shared.as_ref().map(|s| parse(s, 1)).transpose()?;
            layers.insert(id, (routed, shared));
        }
        if used.len() != available.len() {
            return Err(invalid("unused trellis declaration"));
        }
        // Only fixed profile/override pairs select a local dense file.
        let qwen_dense = [("v3-24g", "v3-healed-24g"), ("v3-32g", "v3-healed-32g")]
            .into_iter()
            .find(|&(name, dir)| {
                doc.model == "Qwen4MoeForConditionalGeneration"
                    && doc.name == name
                    && doc.dense == serde_json::json!({"overrides":[dir]})
            })
            .map(|(_, dir)| dir);
        Ok(Self {
            set_id: doc.set_id,
            projector: None,
            qwen_dense,
            qwen_ple_bf16: doc.ple == "bf16",
            hidden: doc.hidden_size,
            shared_hidden: doc.shared_hidden_size,
            intermediate: doc.moe_intermediate_size,
            experts: doc.num_experts,
            layers,
        })
    }

    /// Replace the streaming multiply for all expert matrices of this model.
    /// The function must finish writing the entire output before returning.
    pub fn with_projector(mut self, project: Projector) -> Self {
        self.projector = Some(project);
        self
    }

    pub fn set_id(&self) -> &str {
        &self.set_id
    }

    pub fn layers(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.layers.keys().copied()
    }

    pub fn num_experts(&self) -> usize {
        self.experts
    }

    pub fn has_shared(&self) -> bool {
        self.shared_hidden.is_some()
    }

    /// Count routed projections without expanding a scalar width per expert.
    pub fn routed_counts(&self) -> BTreeMap<Encoding, u128> {
        let mut counts = BTreeMap::new();
        for (routed, _) in self.layers.values() {
            for widths in routed {
                let count = if widths.len() == 1 { self.experts } else { 1 };
                for e in widths {
                    *counts.entry(*e).or_default() += count as u128;
                }
            }
        }
        counts
    }

    pub fn matrix(&self, layer: u32, expert: Expert, projection: Projection) -> Result<Matrix<'_>> {
        let (routed, shared) = self
            .layers
            .get(&layer)
            .ok_or_else(|| invalid("missing layer"))?;
        let (widths, hidden, experts, index) = match expert {
            Expert::Routed(i) if i < self.experts => (routed, self.hidden, self.experts, i),
            Expert::Routed(_) => return Err(invalid("expert out of bounds")),
            Expert::Shared => (
                shared
                    .as_ref()
                    .ok_or_else(|| invalid("missing shared expert"))?,
                self.shared_hidden.unwrap(),
                1,
                0,
            ),
        };
        let values = &widths[projection as usize];
        let encoding = values
            .get(if values.len() == 1 { 0 } else { index })
            .ok_or_else(|| invalid("projection absent from manifest"))?;
        Ok(Matrix {
            set_id: &self.set_id,
            layer,
            expert,
            experts,
            projection,
            gated: !widths[0].is_empty(),
            hidden,
            intermediate: self.intermediate,
            encoding: *encoding,
            projector: self.projector,
        })
    }
}
