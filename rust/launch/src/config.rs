//! Typed, non-executable settings shared by the CLI and desktop launcher.
use crate::Args;
use clap::{ArgMatches, Parser, parser::ValueSource};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

// Only these options may cross the file/import boundary. In particular, never
// persist an API key, an opaque worker command or operational switches.
macro_rules! settings {
    ($($key:ident: $ty:tt),+ $(,)?) => {
        #[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
        #[serde(default, deny_unknown_fields)]
        pub struct Config {
            pub standalone: bool,
            $(pub $key: Option<$ty>,)+
        }
        impl Config {
            pub(crate) fn explicit(matches: &ArgMatches) -> Self {
                Self {
                    standalone: false,
                    $($key: if supplied(matches, stringify!($key)) {
                        matches.get_one::<$ty>(stringify!($key)).cloned()
                    } else { None },)+
                }
            }

            fn merge(&mut self, overlay: Self) {
                if overlay.standalone { *self = overlay; return; }
                self.clear_opposites(&overlay);
                $(if overlay.$key.is_some() { self.$key = overlay.$key; })+
            }

            fn arguments(&self, skip: impl Fn(&str) -> bool) -> Vec<String> {
                let mut args = Vec::new();
                $(if let Some(value) = &self.$key && !skip(stringify!($key)) {
                    let flag = format!("--{}", stringify!($key).replace('_', "-"));
                    settings!(@push args flag value $ty);
                })+
                args
            }
        }
    };
    (@push $args:ident $flag:ident $v:ident bool) => { if *$v { $args.push($flag); } };
    (@push $args:ident $flag:ident $v:ident PathBuf) => { $args.push(format!("{}={}", $flag, $v.display())); };
    (@push $args:ident $flag:ident $v:ident $ty:tt) => { $args.push(format!("{}={}", $flag, $v)); };
}

settings! {
    host: String, port: u16, auto_port: bool, cors: String, model_id: String,
    tokenizer: PathBuf, models_dir: PathBuf, engine_dir: PathBuf,
    track: String, iq_model: PathBuf, ple: PathBuf, draft: PathBuf, ple_io: String,
    cvec: PathBuf, no_cvec: bool, fp4: bool, fp6: bool, mmproj: PathBuf, vision_cpu: bool, no_vision: bool,
    expert_profile: PathBuf, max_seq: u32, kv: String, kv_resident: u32,
    kv_swap_slots: u32, kv_swap_mb: u32, kv_grow: bool,
    pf_chunk: String, vram_reserve_mb: u32, prefix_cache_slots: i32,
    mode: String, reasoning_effort: String, max_tokens: u32, thinking_budget: usize,
    thinking_answer_reserve: usize, thinking_budget_note: String, no_thinking_loop_guard: bool,
    allow_sampling: bool, no_sampling: bool, default_temp: f64, default_top_p: f64,
    default_top_k: u32, default_presence_penalty: f64, default_frequency_penalty: f64,
    default_repetition_penalty: f64, default_min_p: f64,
}

fn supplied(matches: &ArgMatches, key: &str) -> bool {
    matches.value_source(key) == Some(ValueSource::CommandLine)
}

impl Config {
    fn clear_opposites(&mut self, higher: &Self) {
        if higher.mmproj.is_some() {
            self.no_vision = None;
        }
        if higher.no_vision == Some(true) {
            self.mmproj = None;
            self.vision_cpu = None;
        }
        if higher.cvec.is_some() {
            self.no_cvec = None;
        }
        if higher.no_cvec == Some(true) {
            self.cvec = None;
        }
        if higher.fp4 == Some(true) {
            self.fp6 = None;
        }
        if higher.fp6 == Some(true) {
            self.fp4 = None;
        }
        if higher.no_sampling == Some(true) {
            self.allow_sampling = None;
        }
        if higher.allow_sampling == Some(true) {
            self.no_sampling = None;
        }
    }

    pub(crate) fn defaults_for(mut self, matches: &ArgMatches) -> Vec<String> {
        self.clear_opposites(&Self::explicit(matches));
        self.arguments(|key| supplied(matches, key))
    }

    pub fn to_args(&self) -> Vec<String> {
        let mut args = vec!["tarnik-server".into(), "--no-config".into()];
        args.extend(self.arguments(|_| false));
        args
    }

    pub fn args(&self) -> Result<Args, String> {
        Args::try_parse_from(self.to_args()).map_err(|e| e.to_string())
    }

    pub fn load(base: Option<&Path>, profile: Option<&str>) -> Result<Self, String> {
        Self::load_stack(base, profile, true)
    }

    pub(crate) fn load_stack(
        base: Option<&Path>,
        profile: Option<&str>,
        use_default: bool,
    ) -> Result<Self, String> {
        let dir = base
            .and_then(Path::parent)
            .map(Path::to_owned)
            .or_else(config_dir);
        let mut config = if let Some(path) = base {
            read(path)?
        } else if use_default
            && let Some(dir) = &dir
            && dir
                .join("config.toml")
                .try_exists()
                .map_err(|e| e.to_string())?
        {
            read(&dir.join("config.toml"))?
        } else {
            Self::default()
        };
        if let Some(name) = profile {
            config.merge(read(&profile_path(dir, name)?)?);
        }
        config.args()?;
        Ok(config)
    }

    pub fn profile_file(name: &str) -> Result<PathBuf, String> {
        profile_path(config_dir(), name)
    }

    pub fn save_profile(&self, name: &str) -> Result<PathBuf, String> {
        self.args()?;
        let path = Self::profile_file(name)?;
        let dir = path.parent().ok_or("profile path has no directory")?;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let mut snapshot = self.clone();
        snapshot.standalone = true;
        snapshot.resolve_paths(Path::new("."))?;
        let text = toml::to_string_pretty(&snapshot).map_err(|e| e.to_string())?;
        let mut tmp = NamedTempFile::new_in(dir).map_err(|e| e.to_string())?;
        std::io::Write::write_all(&mut tmp, text.as_bytes()).map_err(|e| e.to_string())?;
        tmp.as_file().sync_all().map_err(|e| e.to_string())?;
        tmp.persist(&path).map_err(|e| e.error.to_string())?;
        Ok(path)
    }

    pub fn list_profiles() -> Result<Vec<String>, String> {
        let Some(dir) = config_dir().map(|dir| dir.join("profiles")) else {
            return Ok(Vec::new());
        };
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("cannot read {}: {e}", dir.display())),
        };
        let mut names = Vec::new();
        for entry in entries {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.extension().is_some_and(|ext| ext == "toml")
                && path.is_file()
                && let Some(name) = path.file_stem().and_then(|s| s.to_str())
                && valid_name(name)
            {
                names.push(name.to_owned());
            }
        }
        names.sort();
        Ok(names)
    }

    pub(crate) fn resolve_paths(&mut self, base: &Path) -> Result<(), String> {
        let base = std::path::absolute(base).map_err(|e| e.to_string())?;
        for path in [
            &mut self.tokenizer,
            &mut self.models_dir,
            &mut self.engine_dir,
            &mut self.iq_model,
            &mut self.ple,
            &mut self.draft,
            &mut self.cvec,
            &mut self.mmproj,
            &mut self.expert_profile,
        ]
        .into_iter()
        .flatten()
        {
            if path.as_os_str().is_empty() {
                return Err("empty resource path".into());
            }
            if let Ok(rest) = path.strip_prefix("~") {
                *path = std::env::home_dir()
                    .ok_or("cannot find home directory")?
                    .join(rest);
            } else if path.is_relative() {
                *path = base.join(&*path);
            }
        }
        Ok(())
    }
}

pub fn config_dir() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Some(path.join("tarnik"));
    }
    #[cfg(windows)]
    let root = std::env::var_os("APPDATA").map(PathBuf::from);
    #[cfg(target_os = "macos")]
    let root = std::env::home_dir().map(|p| p.join("Library/Application Support"));
    #[cfg(not(any(windows, target_os = "macos")))]
    let root = std::env::home_dir().map(|p| p.join(".config"));
    root.map(|path| path.join("tarnik"))
}

fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}

fn profile_path(dir: Option<PathBuf>, name: &str) -> Result<PathBuf, String> {
    if !valid_name(name) {
        return Err("profile name must use 1-64 ASCII letters, numbers, '_' or '-'".into());
    }
    Ok(dir
        .ok_or("cannot locate the user configuration directory")?
        .join("profiles")
        .join(format!("{name}.toml")))
}

fn read(path: &Path) -> Result<Config, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    // TOML's formatted diagnostics include the offending source line, possibly a key.
    let mut config: Config = toml::from_str(&text).map_err(|e: toml::de::Error| {
        let line = e
            .span()
            .map_or(1, |s| text[..s.start].lines().count().max(1));
        format!(
            "invalid configuration {} near line {line}: {}",
            path.display(),
            e.message().lines().next().unwrap_or("invalid field")
        )
    })?;
    config.resolve_paths(path.parent().ok_or("missing configuration directory")?)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layers_preserve_false_zero_and_source_directories() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let base = dir.join("base config.toml");
        std::fs::write(&base, "port = 9000\nauto_port = true\nmmproj = 'vision'\nvision_cpu = true\nmodels_dir = 'my models'\nprefix_cache_slots = 4").unwrap();
        std::fs::create_dir(dir.join("profiles")).unwrap();
        std::fs::write(dir.join("profiles/code.toml"), "port = 9001\nauto_port = false\nno_vision = true\nprefix_cache_slots = 0\nple = 'table'").unwrap();
        let config = Config::load(Some(&base), Some("code")).unwrap();
        assert_eq!(config.port, Some(9001));
        let args = Args::try_parse_with_config_from([
            "server",
            "--config",
            base.to_str().unwrap(),
            "--profile",
            "code",
            "--port",
            "9002",
            "--mmproj",
            "other",
        ])
        .unwrap();
        assert_eq!(args.port, 9002);
        assert!(!args.auto_port && !args.no_vision);
        assert_eq!(args.mmproj, Some("other".into()));
        assert_eq!(args.prefix_cache_slots, 0);
        assert_eq!(args.models_dir, Some(dir.join("my models")));
        assert_eq!(args.ple, Some(dir.join("profiles/table")));
        assert!(config.args().unwrap().mmproj.is_none());
        assert!(!config.args().unwrap().vision_cpu);
        assert!(
            Config::load(Some(&base), None)
                .unwrap()
                .args()
                .unwrap()
                .vision_cpu
        );
        assert!(
            Args::try_parse_with_config_from([
                "server",
                "--config",
                base.to_str().unwrap(),
                "--profile",
                "code",
                "--engine-cmd",
                "other"
            ])
            .is_err()
        );
    }

    #[test]
    fn profiles_reject_path_components_and_sensitive_options() {
        for name in ["", ".", "..", "../escape", "with space"] {
            assert!(!valid_name(name));
        }
        for key in ["api_key", "engine_cmd", "profile", "config"] {
            assert!(toml::from_str::<Config>(&format!("{key} = 'secret'")).is_err());
        }
    }
}
