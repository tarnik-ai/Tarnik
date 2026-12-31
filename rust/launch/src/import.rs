//! Import a single literal launch command. Never run a shell or expand variables.
use crate::{Args, Config};
use clap::CommandFactory;
use std::{io::Read, path::Path};

pub fn script(path: &Path) -> Result<Config, String> {
    let mut source = String::new();
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(65537)
        .read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    if source.len() > 65536 {
        return Err("script exceeds 64 KiB".into());
    }
    let mut config = parse(&source)?;
    config.resolve_paths(path.parent().ok_or("missing script directory")?)?;
    Ok(config)
}

fn parse(source: &str) -> Result<Config, String> {
    let source = source
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace("\\\n", " ")
        .replace("^\n", " ")
        .replace("`\n", " ");
    let mut lines = source
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#') && !s.eq_ignore_ascii_case("@echo off"));
    let line = lines.next().ok_or("missing launch command")?;
    if lines.next().is_some()
        || line.contains(['$', '`', '|', ';', '&', '<', '>', '%', '!', '^', '\0'])
    {
        return Err("only one literal launch command is supported".into());
    }
    // Preserve Windows paths even when the import runs on a Unix desktop.
    let words = shlex::split(&line.replace('\\', "\\\\")).ok_or("invalid quoting")?;
    let mut words = words.iter().map(String::as_str).peekable();
    words.next_if_eq(&"exec");
    let basename = |s: &str| {
        s.rsplit(['/', '\\'])
            .next()
            .unwrap_or_default()
            .trim_end_matches(".exe")
            .to_owned()
    };
    let program = basename(words.next().ok_or("missing program")?);
    match program.as_str() {
        "python" | "python3" | "py" if words.next().is_some_and(|w| basename(w) == "serve.py") => {}
        "qwen4" | "tarnik" if words.next() == Some("serve") => {
            words.next_if_eq(&"--rust");
        }
        "serve.py" | "tarnik-server" => (),
        _ => {
            return Err(
                "expected a serve.py, qwen4 serve, tarnik serve or tarnik-server command".into(),
            );
        }
    }
    let matches = Args::command()
        .try_get_matches_from(std::iter::once("server").chain(words))
        .map_err(|_| "unsupported or invalid arguments in script")?;
    let config = Config::explicit(&matches);
    // Every explicit flag must survive the allowlist round trip, even operational flags.
    let safe = Args::command()
        .try_get_matches_from(config.to_args())
        .map_err(|_| "invalid settings")?;
    for key in matches.ids().map(|id| id.as_str()) {
        use clap::parser::ValueSource::CommandLine;
        if matches.value_source(key) == Some(CommandLine)
            && (key == "no_config" || safe.value_source(key) != Some(CommandLine))
        {
            return Err(
                "remove credentials, custom commands and operational flags before import".into(),
            );
        }
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imports_only_literal_arguments() {
        let config = parse("#!/bin/sh\nexec python3 tools/serve.py --model 'a b.gguf' \\\n --ctx-size 32k --pf-chunk 8192 --prefix-cache-slots 0").unwrap();
        assert_eq!(config.iq_model, Some("a b.gguf".into()));
        assert_eq!(config.max_seq, Some(32768));
        assert_eq!(config.prefix_cache_slots, Some(0));
        let win = parse(r#"tarnik-server.exe --model "D:\model files\m.gguf""#).unwrap();
        assert_eq!(win.iq_model, Some(r"D:\model files\m.gguf".into()));
        for args in [
            "--port $(id)",
            "--port 12\nid",
            "--engine-cmd private",
            "--api-key=private",
            "--host $HOST",
            "--port 80 >file",
            "--config private",
            "--unknown private",
        ] {
            let err = parse(&format!("qwen4 serve {args}")).unwrap_err();
            assert!(!err.contains("private"));
        }
    }
}
