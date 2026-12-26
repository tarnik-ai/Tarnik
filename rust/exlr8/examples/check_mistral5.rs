//! Check local Nano JSON metadata. An optional route input demonstrates
//! how one token's selected expert IDs map to individual projection files.
use serde::Deserialize;
use serde_json::{json, Value};
mod common;
use common::read;
use std::{env, io, path::PathBuf, process::ExitCode};
use tarnik_exlr8::{mistral5::route, Expert, Manifest, Projection};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    layer: u32,
    logits: Vec<f32>,
    score_bias: Vec<f32>,
}

fn plan(m: &Manifest, input: Input) -> io::Result<Value> {
    let layer = input.layer;
    let prefix = format!("experts/exlr8-layer-{layer:03}");
    let matrix = |expert, proj| -> io::Result<Value> {
        let mat = m.matrix(layer, expert, proj)?;
        let width = mat.encoding().tag();
        Ok(json!({"shape": mat.shape(), "file": format!("{prefix}.{width}.safetensors")}))
    };
    let mut routed = Vec::new();
    for pick in route(&input.logits, &input.score_bias)? {
        let id = Expert::Routed(pick.expert);
        routed.push(json!({
            "expert": pick.expert, "weight": pick.weight,
            "up": matrix(id, Projection::Up)?, "down": matrix(id, Projection::Down)?,
        }));
    }
    Ok(json!({
        "layer": layer, "index": format!("{prefix}.index.safetensors"), "routed": routed,
        "shared": {
            "up": matrix(Expert::Shared, Projection::Up)?,
            "down": matrix(Expert::Shared, Projection::Down)?,
        }
    }))
}

fn run() -> Result<Value, String> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    if !(2..=3).contains(&args.len()) {
        return Err("usage: check_mistral5 PARAMS.json MANIFEST.json [ROUTE.json]".into());
    }
    let (model, manifest, name) = common::metadata(&args[0], &args[1])?;
    let mut output = json!({
        "scope": "metadata_only", "model": "Mistral-5-Nano-95B-A7B-Preview",
        "profile": name, "set_id": manifest.set_id(), "layers": model.routed_layers(),
        "binary_scheme_verified": false, "tokenizer_verified": false, "inference_supported": false,
    });
    if let Some(path) = args.get(2) {
        let input = serde_json::from_slice(&read(path)?).map_err(|e| format!("[route] {e}"))?;
        output["route"] = plan(&manifest, input).map_err(|e| format!("[route] {e}"))?;
    }
    Ok(output)
}

fn main() -> ExitCode {
    match run() {
        Ok(value) => {
            println!("{value}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
