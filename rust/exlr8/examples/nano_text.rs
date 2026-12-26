//! Slow local CPU check for the pinned Nano preview, with no model download.
mod common;
mod greedy;
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, io, path::PathBuf};
use tarnik_exlr8::mistral5::{Nano, MAX_CONTEXT, VOCAB};
use tarnik_tekken::{
    chat::{Chat, NANO_SHA256},
    SpecialPolicy, Tekken,
};

const DEFAULT_STOPS: &[u32] = &[2]; // </s> in the pinned Tekken v15 vocabulary

#[derive(Parser)]
#[command(
    version,
    about = "Text reference for a locally verified Mistral 5 Nano release"
)]
struct Args {
    /// Directory containing params.json, dense/, experts/ and optionally tekken.json
    root: PathBuf,
    /// Path to one of the six JSON expert profiles
    manifest: PathBuf,
    /// Read an array of token IDs from stdin instead of a text Chat object
    #[arg(long, conflicts_with_all = ["serve_stdin", "dump_logits"])]
    ids: bool,
    #[command(flatten)]
    decode: greedy::Decode,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    args.decode.with_workspace(|| run(&args))
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let (layout, manifest, profile) =
        common::metadata(&args.root.join("params.json"), &args.manifest)?;
    let open = || Nano::open(&args.root, layout, args.decode.configure(manifest));
    if let Some(path) = &args.decode.dump_logits {
        return Ok(greedy::dump(
            path,
            io::stdin().lock(),
            open,
            Nano::step,
            Nano::reset,
        )?);
    }
    if args.decode.serve_stdin {
        return Ok(args.decode.serve(
            &format!("Mistral 5 Nano {profile}"),
            open()?,
            Nano::prefill,
            Nano::reset,
        )?);
    }
    let input = io::stdin().lock();
    let (ids, tokenizer, eos) = if args.ids {
        (serde_json::from_reader::<_, Vec<u32>>(input)?, None, None)
    } else {
        let chat: Chat = serde_json::from_reader(input)?;
        let bytes = fs::read(args.root.join("tekken.json"))?;
        if format!("{:x}", Sha256::digest(&bytes)) != NANO_SHA256 {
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
    let limit = args.decode.max_new_tokens as usize;
    if ids.is_empty()
        || ids.iter().any(|&id| id as usize >= VOCAB)
        || ids.len() > MAX_CONTEXT
        || limit > MAX_CONTEXT - ids.len()
    {
        return Err("invalid Nano prompt or generation limit".into());
    }
    let mut model = open()?;
    let logits = model.prefill(&ids)?;
    let (mut result, generated) = args
        .decode
        .run(profile, ids.len(), logits, eos, |id| model.step(id))?;
    if let Some(tok) = tokenizer {
        result["text"] = json!(tok.decode(&generated, SpecialPolicy::Ignore)?);
    }
    println!("{result}");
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
    fn stdin_worker_has_one_input_format() {
        let base = ["nano_text", "root", "profile", "--serve-stdin"];
        assert!(Args::try_parse_from(base).is_ok());
        assert!(Args::try_parse_from(base.into_iter().chain(["--ids"])).is_err());
    }

    #[test]
    fn corpus_export_excludes_generation_options() {
        let base = ["nano_text", "root", "profile", "--dump-logits", "out"];
        assert!(Args::try_parse_from(base).is_ok());
        for flag in [
            "--ids",
            "--serve-stdin",
            "--logits-out=x",
            "--max-new-tokens=2",
        ] {
            assert!(Args::try_parse_from(base.into_iter().chain([flag])).is_err());
        }
    }

    #[test]
    fn rejects_zero_budget() {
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
