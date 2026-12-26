//! Teacher forcing with the same sequence boundaries as tools/eval_kld.py.
use crate::{MAX_CONTEXT, VOCAB};
use serde::Deserialize;
use std::{
    io::{self, Error, ErrorKind, Read, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Corpus {
    total_tokens: Option<u32>,
    vocab_size: Option<usize>,
    sequences: Vec<Sequence>,
}

#[derive(Deserialize)]
struct Sequence {
    n_tokens: Option<usize>,
    ids: Vec<u32>,
}

pub fn dump<M>(
    path: &Path,
    input: impl Read,
    open: impl FnOnce() -> io::Result<M>,
    step: fn(&mut M, u32) -> io::Result<Vec<f32>>,
    reset: fn(&mut M),
) -> io::Result<()> {
    if path.try_exists()? {
        return Err(Error::new(
            ErrorKind::AlreadyExists,
            "output already exists",
        ));
    }
    let corpus: Corpus = serde_json::from_reader(input)?;
    if corpus.vocab_size.is_some_and(|n| n != VOCAB) {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "wrong corpus vocabulary",
        ));
    }
    let mut rows = 0u32;
    for seq in &corpus.sequences {
        let len = seq.ids.len();
        if !(1..=MAX_CONTEXT).contains(&len)
            || seq.n_tokens.is_some_and(|n| n != len)
            || seq.ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "invalid corpus sequence",
            ));
        }
        rows = rows
            .checked_add(len as u32)
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "too many Q4LG rows"))?;
    }
    if rows == 0 || corpus.total_tokens.is_some_and(|n| n != rows) {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "invalid corpus token count",
        ));
    }

    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(b"Q4LG")?;
    for value in [rows, VOCAB as u32, 32] {
        file.write_all(&value.to_le_bytes())?;
    }
    let mut model = open()?;
    let mut bytes = Vec::with_capacity(VOCAB * 4);
    for seq in corpus.sequences {
        for id in seq.ids {
            let logits = step(&mut model, id)?;
            if logits.len() != VOCAB || !logits.iter().all(|v| v.is_finite()) {
                return Err(Error::new(ErrorKind::InvalidData, "invalid Q4LG row"));
            }
            bytes.clear();
            bytes.extend(logits.into_iter().flat_map(f32::to_le_bytes));
            file.write_all(&bytes)?;
        }
        reset(&mut model);
    }
    file.as_file().sync_all()?;
    file.persist_noclobber(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accumulate(state: &mut u32, id: u32) -> io::Result<Vec<f32>> {
        *state += id;
        let mut row = vec![0.; VOCAB];
        row[0] = *state as f32;
        row[VOCAB - 1] = if id == 0 { f32::NAN } else { -(id as f32) };
        Ok(row)
    }

    #[test]
    fn every_token_has_a_little_endian_row_and_sequences_reset() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("scores");
        let meta =
            br#"{"total_tokens":3,"sequences":[{"ids":[3,5],"eval_positions":[0]},{"ids":[7]}]}"#;
        let write = || dump(&out, &meta[..], || Ok(0), accumulate, |s| *s = 0);
        write()?;
        assert_eq!(write().unwrap_err().kind(), ErrorKind::AlreadyExists);
        let buf = std::fs::read(out)?;
        assert_eq!(buf.len(), 16 + 3 * VOCAB * 4);
        assert_eq!(&buf[..8], b"Q4LG\x03\0\0\0");
        assert_eq!(&buf[8..12], &(VOCAB as u32).to_le_bytes());
        assert_eq!(&buf[12..16], &[32, 0, 0, 0]);
        for (i, (first, last)) in [(3f32, -3f32), (8., -5.), (7., -7.)]
            .into_iter()
            .enumerate()
        {
            let pos = 16 + i * VOCAB * 4;
            let end = pos + VOCAB * 4;
            assert_eq!(buf[pos..pos + 4], first.to_le_bytes());
            assert_eq!(buf[end - 4..end], last.to_le_bytes());
        }
        Ok(())
    }

    #[test]
    fn bad_metadata_or_a_late_nonfinite_row_leaves_no_dump() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("scores");
        for bad in [
            r#"{"sequences":[]}"#,
            r#"{"sequences":[{"ids":[]}]}"#,
            r#"{"sequences":[{"ids":[262144]}]}"#,
            r#"{"vocab_size":8,"sequences":[{"ids":[1]}]}"#,
            r#"{"sequences":[{"ids":[3],"n_tokens":2}]}"#,
            r#"{"total_tokens":2,"sequences":[{"ids":[1]}]}"#,
        ] {
            assert!(dump(
                &out,
                bad.as_bytes(),
                || panic!("invalid metadata opened the model"),
                accumulate,
                |_| {}
            )
            .is_err());
        }
        let late = br#"{"sequences":[{"ids":[3,0]}]}"#;
        assert!(dump(&out, &late[..], || Ok(0), accumulate, |_| {}).is_err());
        assert_eq!(dir.path().read_dir()?.count(), 0);
        Ok(())
    }
}
