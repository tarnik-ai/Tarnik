//! Inspect selected expert widths from local JSON files without opening any shards.
use std::{env, fs, io};
use tarnik_exlr8::Manifest;

fn main() -> io::Result<()> {
    let mut paths = env::args_os().skip(1).peekable();
    if paths.peek().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "supply at least one manifest path",
        ));
    }
    for path in paths {
        let manifest = Manifest::parse(&fs::read(&path)?)?;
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
