//! Read a text-only Nano conversation from stdin and write its input IDs.
use std::{
    env, fs,
    io::{self, ErrorKind},
};
use tarnik_tekken::{Tekken, chat::Chat};

fn main() -> io::Result<()> {
    let path = env::args_os().nth(1).ok_or_else(|| {
        io::Error::new(ErrorKind::InvalidInput, "supply a local tekken.json path")
    })?;
    let chat: Chat = serde_json::from_reader(io::stdin().lock())?;
    let tokenizer = Tekken::from_json(&fs::read(path)?)?;
    println!("{}", serde_json::to_string(&tokenizer.encode_chat(&chat)?)?);
    Ok(())
}
