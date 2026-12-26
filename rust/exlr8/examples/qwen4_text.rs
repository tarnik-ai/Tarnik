//! Offline greedy Qwen4 check. Input is a JSON array of token IDs on stdin.
mod greedy;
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

const DEFAULT_STOPS: &[u32] = &[248046, 248044];

#[derive(Parser)]
#[command(
    version,
    about = "Qwen4 v3 reference. Read a JSON array of token IDs on stdin."
)]
struct Args {
    /// Local directory with config.json, manifests/, dense/, ple/ and experts/
    root: PathBuf,
    /// Select one matching expert, vocabulary and dense release
    #[arg(long, default_value="v3-32g", value_parser=["v3-32g","v3-24g"])]
    profile: String,
    #[command(flatten)]
    decode: greedy::Decode,
}

// Pin metadata to the v3 files at revision 05f3b69a. The caller verifies
// the selected model payloads against the same release.
fn profile(root: &Path, name: &str) -> io::Result<Manifest> {
    let checked = |name: &str, size, hash: &str| {
        let path = root.join(name);
        let info =
            fs::metadata(&path).map_err(|e| io::Error::new(e.kind(), format!("{name}: {e}")))?;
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
    let (size, hash) = match name {
        "v3-32g" => (
            3321,
            "0bd67c6855143df495bd896e48fc5eca6b3c086eff442a22bb8ea1a846ae1d81",
        ),
        "v3-24g" => (
            285690,
            "71d14fc70dafc5e50b654c8d4f45c9174050f4eb8ed669b8c6b48ff0ee0512d8",
        ),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unknown Qwen4 profile",
            ))
        }
    };
    let bytes = checked(&format!("manifests/exlr8-manifest-{name}.json"), size, hash)?;
    Manifest::parse(&bytes)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    args.decode.with_workspace(|| run(&args))
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let open = || {
        Qwen4::open(
            &args.root,
            args.decode.configure(profile(&args.root, &args.profile)?),
        )
    };
    if let Some(path) = &args.decode.dump_logits {
        return Ok(greedy::dump(
            path,
            io::stdin().lock(),
            open,
            Qwen4::step,
            Qwen4::reset,
        )?);
    }
    if args.decode.serve_stdin {
        return Ok(args.decode.serve(
            &format!("Qwen4 {}", args.profile),
            open()?,
            Qwen4::prefill,
            Qwen4::reset,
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
        .run(&args.profile, ids.len(), logits, None, |id| model.step(id))?;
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
    fn only_verified_profiles_are_selectable() {
        assert_eq!(
            Args::try_parse_from(["qwen", "root"]).unwrap().profile,
            "v3-32g"
        );
        assert!(Args::try_parse_from(["qwen", "root", "--profile", "v3-24g"]).is_ok());
        assert!(Args::try_parse_from(["qwen", "root", "--profile", "v3"]).is_err());
    }

    #[test]
    #[ignore = "requires an explicitly supplied local Qwen4 v3 release"]
    fn incremental_and_batched_prefill_match() -> io::Result<()> {
        let root =
            PathBuf::from(std::env::var_os("TARNIK_QWEN4_DIR").expect("set TARNIK_QWEN4_DIR"));
        let name = std::env::var("TARNIK_QWEN4_PROFILE").unwrap_or_else(|_| "v3-32g".to_owned());
        let mut model = Qwen4::open(&root, profile(&root, &name)?)?;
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
