//! Check local Nano JSON metadata. An optional route input demonstrates
//! how one token's selected expert IDs map to individual projection files.
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::ExitCode,
};
use tarnik_exlr8::{
    mistral5::{route, Layout},
    Expert, Manifest, Projection,
};

// SHA256SUMS at kindlingai/mistral-5-nano-95b-exlr8 revision 413fc8f7.
const PARAMS: &str = "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297";
const PROFILES: [(&str, &str); 6] = [
    (
        "k1p5",
        "0ccc88ae874d0b66a98dae77646a703acedc24f2ff6b16533c7f9ab84a9d7f00",
    ),
    (
        "k2",
        "445e94da48e10274d914d6c98d5428fc72486677349ae62073ca75d9825eb0ec",
    ),
    (
        "k3",
        "f1fb1923b1850cec46405d4da996d17df9833f5de0cad858b3a30a6b22c906cd",
    ),
    (
        "bit225",
        "84b82fa8eb5b8fbafbbdeeecca211365f2f5a18a5f87db675b796e389e58fc1a",
    ),
    (
        "bit250",
        "7d68d76da5e07b4956c7920f700054dcb1b9060d7c6b88cfa1a7ddf530054ecd",
    ),
    (
        "bit275",
        "5d00c738a0b6688b19693f83ff24eaae1188149df3331de9ef5ad6ead93d458a",
    ),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    layer: u32,
    logits: Vec<f32>,
    score_bias: Vec<f32>,
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    let failed = |e| format!("[input] {}: {e}", path.display());
    let metadata = fs::metadata(path).map_err(failed)?;
    if !metadata.is_file() || metadata.len() > 1 << 20 {
        return Err(format!(
            "[input] expected a JSON file up to 1 MiB at {}",
            path.display()
        ));
    }
    fs::read(path).map_err(failed)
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
    let config = read(&args[0])?;
    let model = Layout::from_params(&config).map_err(|e| format!("[model] {e}"))?;
    if format!("{:x}", Sha256::digest(&config)) != PARAMS {
        return Err("[identity] unrecognized params.json bytes".into());
    }
    let profile = read(&args[1])?;
    let manifest = Manifest::parse(&profile).map_err(|e| format!("[format] {e}"))?;
    model
        .check_experts(&manifest)
        .map_err(|e| format!("[compatibility] {e}"))?;
    let hash = format!("{:x}", Sha256::digest(&profile));
    let (name, _) = PROFILES
        .iter()
        .find(|(_, expected)| hash == *expected)
        .ok_or("[identity] unrecognized JSON manifest bytes")?;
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
