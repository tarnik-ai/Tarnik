//! Inspect local manifests. Optionally check the required expert file headers.
use std::{env, fs, io, path::PathBuf};
use tarnik_exlr8::Manifest;

fn main() -> io::Result<()> {
    let mut paths = env::args_os().skip(1).peekable();
    let experts = if paths.next_if(|a| a == "--experts").is_some() {
        Some(PathBuf::from(paths.next().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "supply the experts directory")
        })?))
    } else {
        None
    };
    if paths.peek().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "supply at least one manifest path",
        ));
    }
    for path in paths {
        let manifest = Manifest::parse(&fs::read(&path)?)?;
        if let Some(dir) = &experts {
            let mut count = 0;
            for layer in manifest.layers() {
                let files = manifest.open_experts(dir, layer)?;
                count += 1 + files.codes.len();
            }
            println!(
                "{}  verified_headers={count} payloads_checked=false",
                path.to_string_lossy()
            );
        }
        let counts: Vec<_> = manifest
            .routed_counts()
            .into_iter()
            .map(|(e, count)| format!("{} {}={count}", e.tag(), e.codebook().name()))
            .collect();
        println!(
            "{}  layers={} experts={} shared={} routed=[{}]",
            path.to_string_lossy(),
            manifest.layers().len(),
            manifest.num_experts(),
            manifest.has_shared(),
            counts.join(", ")
        );
    }
    Ok(())
}
