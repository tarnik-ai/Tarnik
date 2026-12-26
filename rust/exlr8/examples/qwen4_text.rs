//! Offline greedy Qwen4 check. Input is a JSON array of token IDs on stdin.
mod greedy;
#[path = "qwen4/worker.rs"]
mod worker;
use clap::Parser;
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};
use tarnik_exlr8::{
    qwen4::{Qwen4, MAX_CONTEXT, VOCAB},
    Manifest,
};

#[derive(Parser)]
#[command(
    version,
    about = "Qwen4 v3-32g reference. Read a JSON array of token IDs on stdin."
)]
struct Args {
    /// Local directory with config.json, manifests/, dense/, ple/ and experts/
    root: PathBuf,
    /// Serve independent greedy GEN nospec requests over stdin
    #[arg(long, conflicts_with_all = ["max_new_tokens", "logits_out"])]
    serve_stdin: bool,
    /// Worker context including the 16-token native reserve
    #[arg(long, requires = "serve_stdin", default_value_t=65536, value_parser=clap::value_parser!(u32).range(18..=MAX_CONTEXT as i64))]
    max_seq: u32,
    #[command(flatten)]
    decode: greedy::Decode,
}

// Pin metadata to the v3-32g files at revision 05f3b69a. The caller verifies
// the selected model payloads against the same release.
fn profile(root: &Path) -> io::Result<Manifest> {
    let checked = |name: &str, size, hash: &str| {
        let path = root.join(name);
        let info = fs::metadata(&path)?;
        if info.is_file() && info.len() == size {
            let bytes = fs::read(path)?;
            if format!("{:x}", Sha256::digest(&bytes)) == hash {
                return Ok(bytes);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unrecognized Qwen4 {name}"),
        ))
    };
    checked(
        "config.json",
        3831,
        "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    )?;
    let bytes = checked(
        "manifests/exlr8-manifest-v3-32g.json",
        3321,
        "0bd67c6855143df495bd896e48fc5eca6b3c086eff442a22bb8ea1a846ae1d81",
    )?;
    Manifest::parse(&bytes)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let open = || Qwen4::open(&args.root, args.decode.configure(profile(&args.root)?));
    if args.serve_stdin {
        return Ok(worker::serve(
            open()?,
            args.max_seq as usize,
            args.decode.operator(),
        )?);
    }
    let ids: Vec<u32> = serde_json::from_reader(io::stdin().lock())?;
    if ids.is_empty()
        || ids.iter().any(|&id| id as usize >= VOCAB)
        || ids.len() > MAX_CONTEXT
        || args.decode.max_new_tokens as usize > MAX_CONTEXT - ids.len()
    {
        return Err("invalid Qwen4 prompt or generation limit".into());
    }
    let mut model = open()?;
    let logits = model.prefill(&ids)?;
    let (result, _) = args
        .decode
        .run("v3-32g", ids.len(), logits, None, |id| model.step(id))?;
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_needs_room_for_an_input_and_a_generated_token() {
        let command = ["worker", "root", "--serve-stdin", "--max-seq"];
        assert!(Args::try_parse_from(command.into_iter().chain(["17"])).is_err());
        assert!(Args::try_parse_from(command.into_iter().chain(["18"])).is_ok());
        assert!(Args::try_parse_from(["worker", "root", "--max-seq", "18"]).is_err());
        assert!(
            Args::try_parse_from(["worker", "root", "--serve-stdin", "--logits-out", "out"])
                .is_err()
        );
    }

    #[test]
    #[ignore = "requires an explicitly supplied local Qwen4 v3-32g release"]
    fn incremental_and_batched_prefill_match() -> io::Result<()> {
        let root =
            PathBuf::from(std::env::var_os("TARNIK_QWEN4_DIR").expect("set TARNIK_QWEN4_DIR"));
        let mut model = Qwen4::open(&root, profile(&root)?)?;
        let together = model.prefill(&[17, 29, 41, 53])?;
        model.reset();
        let first = model.step(17)?;
        model.step(29)?;
        model.step(41)?;
        assert_eq!(model.step(53)?, together);
        assert!(model.step(VOCAB as u32).is_err());
        assert_eq!(model.step(17)?, first);
        Ok(())
    }
}
