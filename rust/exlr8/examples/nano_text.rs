//! Slow local CPU check for the pinned Nano preview, with no model download.
mod common;
use clap::Parser;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
};
use tarnik_exlr8::mistral5::{Nano, MAX_CONTEXT, VOCAB};
use tarnik_tekken::{chat::Chat, SpecialPolicy, Tekken};

#[derive(Parser)]
#[command(about = "CPU-only reference for a locally verified Mistral 5 Nano release")]
struct Args {
    /// Directory containing params.json, dense/, experts/ and optionally tekken.json
    root: PathBuf,
    /// Path to one of the six JSON expert profiles
    manifest: PathBuf,
    /// Read an array of token IDs from stdin instead of a text Chat object
    #[arg(long)]
    ids: bool,
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
    max_new_tokens: u32,
    /// Save the final logits in a new file as little-endian f32 values
    #[arg(long)]
    logits_out: Option<PathBuf>,
}

fn greedy(logits: &[f32]) -> usize {
    (1..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best })
}

fn run(args: Args) -> Result<Value, Box<dyn std::error::Error>> {
    let (layout, manifest, profile) =
        common::metadata(&args.root.join("params.json"), &args.manifest)?;
    let input = io::stdin().lock();
    let (ids, tokenizer, eos) = if args.ids {
        (serde_json::from_reader::<_, Vec<u32>>(input)?, None, None)
    } else {
        let chat: Chat = serde_json::from_reader(input)?;
        let bytes = fs::read(args.root.join("tekken.json"))?;
        if format!("{:x}", Sha256::digest(&bytes))
            != "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
        {
            return Err("unrecognized Nano tekken.json bytes".into());
        }
        let tok = Tekken::from_json(&bytes)?;
        let stop = tok
            .special("</s>")
            .filter(|s| s.is_control)
            .ok_or("missing EOS")?
            .rank;
        (tok.encode_chat(&chat)?, Some(tok), Some(stop))
    };
    let limit = args.max_new_tokens as usize;
    if ids.is_empty()
        || ids.iter().any(|&id| id as usize >= VOCAB)
        || ids.len() > MAX_CONTEXT
        || limit > MAX_CONTEXT - ids.len()
    {
        return Err("invalid Nano prompt or generation limit".into());
    }
    let mut model = Nano::open(&args.root, layout, manifest)?;
    let mut logits = model.prefill(&ids)?;
    let mut generated = Vec::new();
    let mut scores = Vec::new();
    let mut stop_reason = "length";
    for step in 0..limit {
        let id = greedy(&logits);
        scores.push(logits[id]);
        generated.push(id as u32);
        if Some(id as u32) == eos {
            stop_reason = "eos";
            break;
        }
        if step + 1 < limit {
            logits = model.step(id as u32)?;
        }
    }
    let bytes: Vec<_> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
    if let Some(path) = args.logits_out {
        fs::File::create_new(path)?.write_all(&bytes)?;
    }
    let mut result = json!({"profile":profile,"input_tokens":ids.len(),"generated_ids":generated,
        "selected_logits":scores,"stop_reason":stop_reason,
        "final_logits_sha256":format!("{:x}",Sha256::digest(&bytes))});
    if let Some(tok) = tokenizer {
        result["text"] = json!(tok.decode(&generated, SpecialPolicy::Ignore)?);
    }
    Ok(result)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("{}", run(Args::parse())?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires explicitly supplied Nano model and profile"]
    fn prefill_matches_steps_and_an_error_discards_the_prefix(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let root = PathBuf::from(std::env::var_os("TARNIK_NANO_DIR").ok_or("set TARNIK_NANO_DIR")?);
        let path = PathBuf::from(
            std::env::var_os("TARNIK_NANO_PROFILE").ok_or("set TARNIK_NANO_PROFILE")?,
        );
        let (layout, manifest, _) = common::metadata(&root.join("params.json"), &path)?;
        let mut model = Nano::open(&root, layout, manifest)?;
        let together = model.prefill(&[17, 29])?;
        model.reset();
        let first = model.step(17)?;
        assert_eq!(together, model.step(29)?);
        assert!(model.step(VOCAB as u32).is_err());
        assert_eq!(first, model.step(17)?);
        Ok(())
    }

    #[test]
    fn greedy_ties_and_positive_budget() {
        assert_eq!(greedy(&[-1., -0.2, -0.2, -1.]), 1);
        assert!(Args::try_parse_from([
            "nano_text",
            "root",
            "profile",
            "--ids",
            "--max-new-tokens",
            "0"
        ])
        .is_err());
    }
}
