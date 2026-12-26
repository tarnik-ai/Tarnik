use super::{activate, check_layer, mix, Inputs};
use crate::{invalid, DenseShard, Encoding, Manifest, Shard};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Result, Seek};
use std::path::Path;

/// Five BF16 matrices from the same Qwen4 v3 dense override, expanded once to f32.
pub struct DenseLayer<'a> {
    manifest: &'a Manifest,
    layer: u32,
    router: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    shared_gate: Vec<f32>,
}

fn dot(row: &[f32], x: &[f32]) -> f32 {
    row.iter()
        .zip(x)
        .map(|(&w, &v)| f64::from(w) * f64::from(v))
        .sum::<f64>() as f32
}

fn project(weights: &[f32], x: &[f32]) -> Vec<f32> {
    weights
        .chunks_exact(x.len())
        .map(|row| dot(row, x))
        .collect()
}

impl<'a> DenseLayer<'a> {
    /// Resolve the selected dense file under a local v3-24g or v3-32g release root.
    pub fn open(root: &Path, manifest: &'a Manifest, layer: u32) -> Result<Self> {
        check_layer(manifest, layer)?;
        let profile = manifest
            .qwen_dense
            .ok_or_else(|| invalid("expected Qwen4 v3-24g or v3-32g dense override"))?;
        let path = root
            .join("dense")
            .join(profile)
            .join("exlr8-dense.safetensors");
        let mut shard = DenseShard::open_qwen4(File::open(path)?, profile, false)?;
        Self::load(&mut shard, manifest, layer)
    }

    pub(super) fn load(
        shard: &mut DenseShard<File>,
        manifest: &'a Manifest,
        layer: u32,
    ) -> Result<Self> {
        let mut read = |name: &str, shape: [usize; 2]| {
            shard.read_f32(
                &format!("model.language_model.layers.{layer}.mlp.{name}.weight"),
                &shape,
            )
        };
        Ok(Self {
            manifest,
            layer,
            router: read("gate", [256, 2048])?,
            gate: read("shared_expert.gate_proj", [512, 2048])?,
            up: read("shared_expert.up_proj", [512, 2048])?,
            down: read("shared_expert.down_proj", [2048, 512])?,
            shared_gate: read("shared_expert_gate", [1, 2048])?,
        })
    }

    /// Apply router and shared FFN to the same mixed hidden state as the routed experts.
    pub fn mix<I: Read + Seek, C: Read + Seek>(
        &self,
        index: &mut Shard<I>,
        codes: &mut BTreeMap<Encoding, Shard<C>>,
        hidden: &[f32],
    ) -> Result<Vec<f32>> {
        if hidden.len() != 2048 || hidden.iter().any(|x| !x.is_finite()) {
            return Err(invalid("expected 2048 finite Qwen4 hidden values"));
        }
        let mut gate = project(&self.gate, hidden);
        activate(&mut gate, project(&self.up, hidden))?;
        mix(
            self.manifest,
            self.layer,
            index,
            codes,
            Inputs {
                hidden,
                logits: &project(&self.router, hidden),
                shared: &project(&self.down, &gate),
                shared_gate: dot(&self.shared_gate, hidden),
            },
        )
    }
}
