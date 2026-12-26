//! Encode UTF-8 text on stdin without adding any special IDs.
use std::{
    env, fs,
    io::{self, ErrorKind, Read},
};
use tarnik_tekken::Tekken;

fn main() -> io::Result<()> {
    let path = env::args_os().nth(1).ok_or_else(|| {
        io::Error::new(ErrorKind::InvalidInput, "supply a local tekken.json path")
    })?;
    let tokenizer = Tekken::from_json(&fs::read(path)?)?;
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    println!("{}", serde_json::to_string(&tokenizer.encode(&text)?)?);
    Ok(())
}
