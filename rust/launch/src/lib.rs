//! Resolve one worker command for preview and startup.
pub mod config;
pub mod device;
pub mod import;
pub use config::Config;

use crate::device::Device;
use clap::{CommandFactory, FromArgMatches, Parser};
use serde_json::{Value, json};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Best-effort API model name for a main model file: the GGUF `general.name`
/// metadata when present, otherwise the historical engine default.
pub fn auto_model_id(iq_model: Option<&Path>) -> String {
    iq_model
        .and_then(tarnik_hostio::general_name)
        .unwrap_or_else(|| "qwen4-35b-a3b".to_owned())
}

pub fn context_size(value: &str) -> Result<u32, String> {
    let (digits, unit) = value
        .strip_suffix(['k', 'K'])
        .map_or((value, 1), |s| (s, 1024));
    digits
        .parse::<u32>()
        .ok()
        .and_then(|n| n.checked_mul(unit))
        .filter(|n| (17..=i32::MAX as u32).contains(n))
        .ok_or_else(|| "expected 17..2147483647 tokens, optionally with a k suffix".into())
}

#[derive(Parser, serde::Serialize)]
#[command(
    name = "tarnik-server",
    version,
    about = "Tarnik AI Inference Engine HTTP server for a persistent native worker"
)]
pub struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8080, allow_negative_numbers = true)]
    pub port: u16,
    #[arg(long)]
    pub auto_port: bool,
    /// Open the Qwen chat UI in a desktop browser after the worker is ready
    #[arg(long, conflicts_with = "mistral_nano")]
    pub open: bool,
    /// Append server diagnostics and worker stderr to this file (default: stderr only)
    #[arg(long, default_value = "")]
    pub log_file: String,
    /// Disable the file mirror even if --log-file is set
    #[arg(long)]
    pub no_log_file: bool,
    #[arg(
        long,
        env = "QWEN4_API_KEY",
        hide_env_values = true,
        default_value = ""
    )]
    #[serde(skip)]
    pub api_key: String,
    /// Cross-origin API access requires a key. Use '*' (default on 0.0.0.0), 'none' or comma-separated HTTP(S) origins.
    #[arg(long, env = "QWEN4_CORS_ORIGINS", hide_env_values = true)]
    pub cors: Option<String>,
    #[arg(
        long,
        default_value = "",
        default_value_if("mistral_nano", "true", "mistral-5-nano")
    )]
    /// Model name reported by the API. Empty derives from the main model file's
    /// GGUF `general.name`, falling back to qwen4-35b-a3b.
    pub model_id: String,
    /// Serve greedy Mistral 5 Nano text chats using DIR/tekken.json and an explicit stdin worker.
    #[arg(long, requires_all = ["engine_cmd", "tokenizer"], conflicts_with_all = [
        "track", "mmproj", "no_vision", "ple", "draft", "cvec", "ple_io", "fp4", "fp6", "expert_profile", "kv", "prefix_cache_slots",
        "reasoning_effort", "thinking_budget", "thinking_answer_reserve", "thinking_budget_note",
        "no_thinking_loop_guard", "allow_sampling", "default_top_p", "default_top_k",
        "default_presence_penalty", "default_frequency_penalty", "default_repetition_penalty",
        "default_min_p",
    ])]
    pub mistral_nano: bool,
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    #[arg(
        long,
        default_value = ".",
        env = "_TARNIK_LAUNCHER_ROOT",
        hide_env = true,
        help = "Directory with native executables and profiles"
    )]
    pub engine_dir: PathBuf,
    #[arg(long, conflicts_with_all=["iq_model", "ple", "draft", "cvec", "ple_io", "no_vision", "no_cvec", "kv_resident", "pf_chunk", "vram_reserve_mb"], help="Override worker argv without a shell")]
    pub engine_cmd: Option<String>,
    #[arg(long,default_value="auto",value_parser=["auto","metal","nvfp4","iq3_xxs","ud_iq4_xs"])]
    pub track: String,
    /// Main model file (GGUF or Q4IQ for IQ, Q4B for NVFP4)
    #[arg(long, visible_alias = "model")]
    pub iq_model: Option<PathBuf>,
    /// PLE GGUF file, or the FP8 PLE directory for NVFP4
    #[arg(long)]
    pub ple: Option<PathBuf>,
    #[arg(long)]
    pub draft: Option<PathBuf>,
    #[arg(long, value_parser = ["ram", "direct"])]
    pub ple_io: Option<String>,
    #[arg(long, conflicts_with = "no_cvec")]
    pub cvec: Option<PathBuf>,
    #[arg(long)]
    pub no_cvec: bool,
    #[arg(long, conflicts_with = "fp6")]
    pub fp4: bool,
    #[arg(long)]
    pub fp6: bool,
    #[arg(long, conflicts_with = "no_vision")]
    pub mmproj: Option<PathBuf>,
    /// Encode images on CPU instead of CUDA. Requires --mmproj in the resolved configuration.
    #[arg(long, conflicts_with_all = ["engine_cmd", "no_vision", "mistral_nano"])]
    pub vision_cpu: bool,
    #[arg(long, conflicts_with = "mmproj")]
    pub no_vision: bool,
    #[arg(long)]
    pub expert_profile: Option<PathBuf>,
    #[arg(long, visible_alias = "ctx-size", value_parser = context_size)]
    pub max_seq: Option<u32>,
    #[arg(long,value_parser=["bf16","fp8","int8","int4","k8v4"])]
    pub kv: Option<String>,
    #[arg(long)]
    pub kv_resident: Option<u32>,
    /// Register host KV pages as requests grow (Linux CUDA IQ streaming only).
    #[arg(long, conflicts_with = "engine_cmd")]
    pub kv_grow: bool,
    /// Experimental host snapshots for interleaved text conversations (CUDA IQ only).
    #[arg(long, value_parser=clap::value_parser!(u32).range(..=32), conflicts_with="engine_cmd")]
    pub kv_swap_slots: Option<u32>,
    #[arg(long, value_parser=clap::value_parser!(u32).range(1..=2147483647))]
    pub kv_swap_mb: Option<u32>,
    #[arg(long,value_parser=["4096","8192"])]
    pub pf_chunk: Option<String>,
    #[arg(long,value_parser=clap::value_parser!(u32).range(..=2147483391))]
    pub vram_reserve_mb: Option<u32>,
    /// Prefix cache slots (-1 for auto, 0 for off, up to 32 on CUDA IQ)
    #[arg(long,default_value_t=-1,allow_hyphen_values=true)]
    pub prefix_cache_slots: i32,
    #[arg(long,default_value="hybrid",default_value_if("mistral_nano","true","nospec"),value_parser=["hybrid","dflash2","nospec"])]
    pub mode: String,
    #[arg(long,default_value="high",value_parser=["off","low","high","xhigh"])]
    pub reasoning_effort: String,
    #[arg(long,default_value_t=32768,value_parser=clap::value_parser!(u32).range(1..=2147483647))]
    pub max_tokens: u32,
    #[arg(long, default_value_t = 0)]
    pub thinking_budget: usize,
    #[arg(long, default_value_t = 512)]
    pub thinking_answer_reserve: usize,
    #[arg(long, default_value = "I have thought enough; I will act now.")]
    pub thinking_budget_note: String,
    #[arg(long)]
    pub no_thinking_loop_guard: bool,
    #[arg(long)]
    pub allow_sampling: bool,
    #[arg(long)]
    pub no_sampling: bool,
    #[arg(long)]
    pub default_temp: Option<f64>,
    #[arg(long, default_value_t = 0.95)]
    pub default_top_p: f64,
    #[arg(long, default_value_t = 20)]
    pub default_top_k: u32,
    #[arg(long, default_value_t = 0., allow_hyphen_values = true)]
    pub default_presence_penalty: f64,
    #[arg(long, default_value_t = 0., allow_hyphen_values = true)]
    pub default_frequency_penalty: f64,
    #[arg(long, default_value_t = 1.)]
    pub default_repetition_penalty: f64,
    #[arg(long, default_value_t = 0.)]
    pub default_min_p: f64,
    #[arg(long)]
    pub dry_run: bool,
    #[arg(
        long,
        conflicts_with = "engine_cmd",
        help = "Check built-in model headers before startup or dry-run output"
    )]
    pub validate_models: bool,
    #[arg(long, requires = "dry_run")]
    pub json: bool,
    /// Use a TOML base file in place of the user configuration
    #[arg(long, value_name = "FILE", conflicts_with = "no_config")]
    pub config: Option<PathBuf>,
    #[arg(long, value_name = "NAME")]
    pub profile: Option<String>,
    /// Skip the default user configuration
    #[arg(long, conflicts_with = "config")]
    pub no_config: bool,
    #[arg(long, hide = true)]
    pub shutdown_on_stdin_close: bool,
    #[arg(long, hide = true)]
    pub user_config: bool,
}

pub struct Launch {
    pub argv: Vec<String>,
    pub track: String,
    pub tokenizer: PathBuf,
    pub max_seq: usize,
    pub sampling: bool,
    pub vision: bool,
    pub slots: usize,
    pub device: Option<String>,
    pub models: PathBuf,
}

/// Existing installations stay in place until Studio migrates their data.
pub fn data_dir(home: &Path) -> PathBuf {
    let legacy = home.join(".qwen4_fast");
    if (legacy.exists() || legacy.is_symlink()) && !home.join(".tarnik/migrated-v1").is_file() {
        legacy
    } else {
        home.join(".tarnik")
    }
}

pub fn server_path() -> Result<PathBuf, String> {
    let server = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .with_file_name(format!("tarnik-server{}", std::env::consts::EXE_SUFFIX));
    if !server.is_file() {
        return Err(format!("missing server executable: {}", server.display()));
    }
    Ok(server)
}

impl Launch {
    /// Use the resolved main file, including a backend-selected default.
    pub fn model_id(&self, args: &Args) -> String {
        if !args.model_id.trim().is_empty() {
            return args.model_id.trim().to_owned();
        }
        if args.mistral_nano {
            return "mistral-5-nano".into();
        }
        let model = if args.engine_cmd.is_none() {
            param(&self.argv, "--model").map(Path::new)
        } else {
            None
        };
        auto_model_id(model)
    }

    pub fn preflight(&self) -> Result<(), String> {
        tarnik_hostio::preflight(&self.argv)
            .map_err(|e| format!("model validation failed: {e}"))?;
        if self.track != "mistral-nano" {
            for name in ["tokenizer.json", "chat_template.jinja"] {
                let path = self.tokenizer.join(name);
                if !path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
                    return Err(format!(
                        "missing or empty {} (use --tokenizer)",
                        path.display()
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn kv(&self) -> Option<&str> {
        param(&self.argv, "--kv")
    }

    pub fn preview(&self, custom: bool) -> Value {
        let field = |name| {
            if custom {
                None
            } else {
                param(&self.argv, name)
            }
        };
        let mut plan = json!({"schema_version":1,"backend": if custom {"custom"} else {&self.track}, "tokenizer": self.tokenizer,
            "model":field("--model"), "ple":field("--ple-gguf").or_else(|| field("--ple-dir")),
            "draft":field("--dflash"), "kv":field("--kv"),
            "max_seq": self.max_seq, "sampling": self.sampling, "prefix_cache_slots": self.slots,
            "argv": (!custom).then_some(&self.argv)});
        if !custom && self.vision {
            let cpu = self.argv.iter().any(|arg| arg == "--vision-cpu");
            // VisionTower::load at 48x48 patches: ~180.3 MiB including scratch,
            // bias and RoPE buffers. CPU allocates its splice output on first use.
            plan["vision_device"] = json!(if cpu { "cpu" } else { "cuda" });
            plan["vision_startup_vram_mib_estimate"] = json!(if cpu { 0 } else { 181 });
        }
        plan
    }
}

#[cfg(unix)]
fn split(command: &str) -> Option<Vec<String>> {
    shlex::split(command)
}

#[cfg(windows)]
fn split(command: &str) -> Option<Vec<String>> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    use windows_sys::Win32::{Foundation::LocalFree, UI::Shell::CommandLineToArgvW};
    let wide: Vec<u16> = command.trim().encode_utf16().chain([0]).collect();
    let mut count = 0;
    // SAFETY: the OS returns count NUL-terminated strings in a single LocalAlloc block.
    unsafe {
        let args = CommandLineToArgvW(wide.as_ptr(), &mut count);
        if args.is_null() {
            return None;
        }
        let result = std::slice::from_raw_parts(args, count as usize)
            .iter()
            .map(|&ptr| {
                let len = (0..).take_while(|&i| *ptr.add(i) != 0).count();
                OsString::from_wide(std::slice::from_raw_parts(ptr, len))
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        LocalFree(args.cast());
        Some(result)
    }
}

fn capabilities(path: &Path) -> io::Result<(bool, bool)> {
    if !path.is_file() {
        return Ok((false, false));
    }
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0; 256 * 1024];
    let (mut sampling, mut slots, mut tail) = (false, false, 0);
    while !(sampling && slots) {
        let n = file.read(&mut buf[tail..])?;
        if n == 0 {
            break;
        }
        let bytes = &buf[..tail + n];
        sampling |= memchr::memmem::find(bytes, b"GEN_S").is_some();
        slots |= memchr::memmem::find(bytes, b"--prefix-cache-slots").is_some();
        let len = bytes.len();
        tail = len.min(19);
        buf.copy_within(len - tail..len, 0);
    }
    Ok((sampling, slots))
}

fn param<'a>(cmd: &'a [String], key: &str) -> Option<&'a str> {
    let mut args = cmd.iter().skip(1).map(String::as_str);
    while let Some(arg) = args.next() {
        if arg == key {
            return args.next();
        }
        if let Some(value) = arg.strip_prefix(key).and_then(|s| s.strip_prefix('=')) {
            return Some(value);
        }
    }
    None
}

fn exe(root: &Path, name: &str) -> PathBuf {
    root.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

fn worker_limits(argv: &[String], custom: bool) -> Result<(usize, usize), &'static str> {
    let context = |s: &str| {
        s.parse::<usize>()
            .ok()
            .filter(|n| (17..=i32::MAX as usize).contains(n))
            .ok_or("invalid native --max-seq")
    };
    let name = Path::new(&argv[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let name = name.strip_suffix(".exe").unwrap_or(name);
    let (mut seq, max_slots) = match (custom, name) {
        (true, "qwen4_fast") => (262144, i32::MAX as usize),
        (true, "tarnik_iq" | "qwen4_fast_iq") => (65536, 32),
        (true, "qwen4_fast_metal") => (16384, 0),
        _ => {
            let seq = context(param(argv, "--max-seq").unwrap_or("65536"))?;
            let slots = param(argv, "--prefix-cache-slots")
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
            return Ok((seq, slots));
        }
    };
    // Native workers consume separate values in order. Keep opaque commands private.
    let mut slots = 0;
    let mut args = argv.iter().skip(1).map(String::as_str);
    while let Some(flag) = args.next() {
        match flag {
            "--max-seq" => seq = context(args.next().unwrap_or(""))?,
            "--no-prefix-cache" => slots = 0,
            "--prefix-cache-slots" => {
                slots = args
                    .next()
                    .filter(|v| {
                        !matches!(name, "tarnik_iq" | "qwen4_fast_iq") || !v.starts_with('+')
                    })
                    .and_then(|v| v.parse().ok())
                    .filter(|n| *n <= max_slots)
                    .ok_or("invalid native --prefix-cache-slots")?;
            }
            _ if flag.starts_with("--max-seq=") || flag.starts_with("--prefix-cache-slots=") => {
                return Err("pass --max-seq and --prefix-cache-slots as separate arguments");
            }
            _ => {}
        }
    }
    Ok((seq, slots))
}

fn iq_name(bin: &Path) -> &'static str {
    if !exe(bin, "tarnik_iq").exists() && exe(bin, "qwen4_fast_iq").is_file() {
        "qwen4_fast_iq"
    } else {
        "tarnik_iq"
    }
}

fn paired_sm86(bin: &Path) -> io::Result<bool> {
    use sha2::{Digest, Sha256};
    let stamp = match std::fs::read_to_string(bin.join(".tarnik-sm86")) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        other => other?,
    };
    let version = env!("CARGO_PKG_VERSION");
    if stamp.lines().next() != Some(version) {
        return Ok(false);
    }
    let mut expected = format!("{version}\n");
    for name in ["tarnik", "tarnik-server", iq_name(bin)] {
        let mut digest = Sha256::new();
        io::copy(&mut std::fs::File::open(bin.join(name))?, &mut digest)?;
        expected.push_str(&format!("{:x}  {name}\n", digest.finalize()));
    }
    if stamp != expected {
        return Err(io::Error::other("mismatched SM86 executables"));
    }
    Ok(true)
}

fn setting(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(format!("TARNIK_{name}")).or_else(|_| std::env::var(format!("QWEN4_{name}")))
}

impl Args {
    pub fn parse_with_config() -> Self {
        Self::try_parse_with_config_from(std::env::args_os()).unwrap_or_else(|error| error.exit())
    }

    pub fn try_parse_with_config_from<I, T>(input: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let mut argv: Vec<_> = input.into_iter().map(Into::into).collect();
        let mut matches = Self::command().try_get_matches_from(&argv)?;
        let mut args = Self::from_arg_matches(&matches)?;
        if args.profile.is_some()
            || (!args.no_config && (args.user_config || args.config.is_some()))
        {
            let defaults = Config::load_stack(
                args.config.as_deref(),
                args.profile.as_deref(),
                !args.no_config,
            )
            .map_err(|e| clap::Error::raw(clap::error::ErrorKind::ValueValidation, e))?
            .defaults_for(&matches);
            if !defaults.is_empty() {
                // Revalidate the combined argv, including conflicts across layers.
                argv.extend(defaults.into_iter().map(std::ffi::OsString::from));
                matches = Self::command().try_get_matches_from(argv)?;
                args = Self::from_arg_matches(&matches)?;
            }
        }
        // Tarnik: resolve public aliases only after the profile and explicit flags.
        let fallback =
            |name: &str| matches.value_source(name) != Some(clap::parser::ValueSource::CommandLine);
        if fallback("host")
            && let Ok(host) = setting("HOST")
        {
            args.host = host;
        }
        if fallback("api_key")
            && let Ok(key) = setting("API_KEY")
        {
            args.api_key = key;
        }
        if fallback("cors")
            && let Ok(cors) = setting("CORS_ORIGINS")
        {
            args.cors = Some(cors);
        }
        if fallback("port")
            && let Ok(port) = setting("PORT").or_else(|_| std::env::var("_TARNIK_DEFAULT_PORT"))
        {
            args.port = port.parse().map_err(|_| {
                clap::Error::raw(
                    clap::error::ErrorKind::ValueValidation,
                    "invalid QWEN4_PORT",
                )
            })?;
        }
        if args.models_dir.is_none() {
            args.models_dir = std::env::var_os("TARNIK_MODELS_DIR")
                .or_else(|| std::env::var_os("QWEN4_MODELS_DIR"))
                .filter(|dir| !dir.is_empty())
                .map(PathBuf::from);
        }
        if cfg!(target_os = "linux")
            && matches.value_source("engine_dir") != Some(clap::parser::ValueSource::CommandLine)
            && args.engine_cmd.is_none()
            && matches!(args.track.as_str(), "auto" | "iq3_xxs" | "ud_iq4_xs")
            && let Ok(server) = std::env::current_exe()
            && let Some(bin) = server.parent()
            && paired_sm86(bin).map_err(|e| {
                clap::Error::raw(
                    clap::error::ErrorKind::ValueValidation,
                    format!("{e}. Rebuild with bash tools/tarnik-linux-sm86.sh build"),
                )
            })?
        {
            args.engine_dir = bin.to_owned();
        }
        Ok(args)
    }

    pub async fn bind_ip(&self) -> Result<std::net::IpAddr, String> {
        let host = self.host.trim_start_matches('[').trim_end_matches(']');
        let ip = tokio::net::lookup_host((host, self.port))
            .await
            .map_err(|e| e.to_string())?
            .next()
            .ok_or("host has no address")?
            .ip();
        if !ip.to_canonical().is_loopback() && self.api_key.trim().is_empty() {
            return Err("non-loopback binding requires --api-key or QWEN4_API_KEY".into());
        }
        Ok(ip)
    }

    /// Resolve the same model and companions with automatic KV and context choices.
    pub fn recommendation(mut self, gpu: Device) -> Result<(String, usize, String), String> {
        if gpu.mib == 0 || self.engine_cmd.is_some() {
            return Err("device information and a built-in backend are required".into());
        }
        self.kv = (self.kv_resident.unwrap_or_default() != 0).then(|| "int8".into());
        self.max_seq = None;
        let launch = self.resolve_for(gpu)?;
        let kv = param(&launch.argv, "--kv")
            .ok_or("no KV choice")?
            .to_owned();
        Ok((launch.track, launch.max_seq, kv))
    }

    pub async fn resolve(&self) -> Result<Launch, String> {
        let metal = self.track == "metal" || cfg!(target_os = "macos");
        let gpu = if self.engine_cmd.is_some() {
            Device::default()
        } else {
            device::probe(metal, None).await
        };
        self.resolve_for(gpu)
    }

    fn resolve_for(&self, gpu: Device) -> Result<Launch, String> {
        if self.vision_cpu && self.mmproj.is_none() {
            return Err("--vision-cpu requires --mmproj".into());
        }
        // The slot count and budget can come from different configuration layers.
        if self.kv_swap_mb.is_some() && self.kv_swap_slots.is_none() {
            return Err("--kv-swap-mb requires --kv-swap-slots".into());
        }
        let root = self.engine_dir.canonicalize().map_err(|e| e.to_string())?;
        // The paired SM86 build keeps its binaries separate from models and profiles.
        let resources = root
            .ancestors()
            .nth(3)
            .filter(|project| {
                root.ends_with("rust/target/release") && project.join("rust/Cargo.toml").is_file()
            })
            .unwrap_or(&root);
        let nv = exe(&root, "qwen4_fast");
        let iq = exe(&root, iq_name(&root));
        let custom = self.engine_cmd.is_some();
        let metal = self.track == "metal" || cfg!(target_os = "macos") && !custom;
        if metal && !custom && !matches!(self.track.as_str(), "auto" | "metal") {
            return Err("CUDA tracks require a CUDA platform".into());
        }
        let mut track = if metal { "metal" } else { &self.track[..] };
        if let Some(model) = &self.iq_model {
            let ext = model
                .extension()
                .unwrap_or_default()
                .to_string_lossy()
                .to_ascii_lowercase();
            if !model.is_file() {
                return Err(format!("--model file missing: {}", model.display()));
            }
            track = match (track, ext.as_str()) {
                ("auto" | "nvfp4", "q4b") => "nvfp4",
                ("auto", "gguf" | "q4iq") => "iq3_xxs",
                ("iq3_xxs" | "ud_iq4_xs", "gguf" | "q4iq") | ("metal", "q4iq") => track,
                _ => return Err(format!("unsupported --model format for {track}: {ext}")),
            };
        }
        let has_tokenizer = |dir: &Path| {
            self.tokenizer.is_some()
                || (dir.join("tokenizer-compat/tokenizer.json").is_file()
                    && dir.join("tokenizer-compat/chat_template.jinja").is_file())
        };
        let prefer_nvfp4 = gpu.compute == (12, 0) && gpu.mib >= 28000;
        let models = self.models_dir.clone().unwrap_or_else(|| {
            // Prefer companions from the selected model's own standard layout.
            if let Some(parent) = self.iq_model.as_deref().and_then(Path::parent) {
                let adjacent = match parent.file_name().and_then(|n| n.to_str()) {
                    Some("iq3_xxs" | "ud_iq4_xs" | "nvfp4") => parent.parent().unwrap_or(parent),
                    _ => parent,
                };
                if has_tokenizer(adjacent) {
                    return adjacent.to_owned();
                }
            }
            let local = resources.join("models");
            let Some(home) = std::env::home_dir() else {
                return local;
            };
            let data = data_dir(&home);
            let saved = std::fs::read(data.join("state.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|v| v["models_dir"].as_str().map(PathBuf::from))
                .filter(|dir| dir.is_absolute());
            let candidates = [data.join("models"), local, home.join("qwen4_fast/models")];
            let priority: &[&str] = match track {
                "auto" if prefer_nvfp4 => &["nvfp4", "ud_iq4_xs", "iq3_xxs"],
                "auto" if gpu.mib >= 22000 => &["ud_iq4_xs", "iq3_xxs"],
                "auto" | "metal" => &["iq3_xxs"],
                other => &[other],
            };
            for t in priority {
                if let Some(dir) = saved
                    .iter()
                    .chain(&candidates)
                    .find(|d| d.join(t).exists() && has_tokenizer(d))
                {
                    return dir.clone();
                }
            }
            data.join("models")
        });
        let models = std::path::absolute(models).map_err(|e| e.to_string())?;
        let tokenizer = self
            .tokenizer
            .clone()
            .unwrap_or_else(|| models.join("tokenizer-compat"));
        if !tokenizer.is_dir() {
            return Err(format!(
                "tokenizer directory missing: {}",
                tokenizer.display()
            ));
        }
        let reserve = match (self.vram_reserve_mb, setting("VRAM_RESERVE_MB")) {
            (None, Ok(s)) if !self.mistral_nano && !s.trim().is_empty() => Some(
                s.trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|n| *n <= 2147483391)
                    .ok_or("invalid QWEN4_VRAM_RESERVE_MB")?,
            ),
            (n, _) => n,
        };
        let mut argv = if let Some(command) = &self.engine_cmd {
            if reserve.is_some() {
                return Err("put --vram-reserve-mb inside --engine-cmd".into());
            }
            let argv = split(command)
                .filter(|c| !command.trim().is_empty() && c.first().is_some_and(|v| !v.is_empty()))
                .ok_or("invalid --engine-cmd")?;
            if Path::new(&argv[0])
                .file_stem()
                .is_some_and(|s| s == "qwen4_fast_metal")
            {
                track = "metal";
            } else if track == "auto" {
                track = "custom";
            }
            argv
        } else {
            if self.prefix_cache_slots < -1 {
                return Err(
                    "--prefix-cache-slots expects -1 for auto or a nonnegative integer".into(),
                );
            }
            let ud = models.join("ud_iq4_xs/qwen4_ud_iq4xs.q4iq");
            let folder = models.join("iq3_xxs");
            let base = folder.join("qwen4_iq.q4iq");
            let blackwell = models.join("nvfp4/qwen4_gpu.q4b");
            if track == "auto" {
                let has_nv = nv.is_file() && blackwell.is_file();
                let has_ud = iq.is_file() && ud.is_file();
                track = if prefer_nvfp4 && has_nv {
                    "nvfp4"
                } else if gpu.mib >= 22000 && has_ud {
                    "ud_iq4_xs"
                } else if iq.is_file() && base.is_file() {
                    "iq3_xxs"
                } else if has_ud {
                    "ud_iq4_xs"
                } else if has_nv {
                    if !matches!(gpu.compute, (0, 0) | (12, 0)) {
                        return Err("The NVFP4 release targets sm_120a (compute capability 12.0). Install IQ weights or use --track nvfp4 with a compatible custom build.".into());
                    }
                    "nvfp4"
                } else if gpu.mib >= 22000 {
                    "ud_iq4_xs"
                } else {
                    "iq3_xxs"
                };
            }
            let black = track == "nvfp4";
            let wide = track == "ud_iq4_xs";
            if black && self.track == "auto" && !matches!(gpu.compute, (0, 0) | (12, 0)) {
                return Err("NVFP4 requires compute capability 12.0 or an explicit compatible --track nvfp4 build".into());
            }
            if !black && (self.fp4 || self.fp6) {
                return Err("--fp4 and --fp6 require NVFP4".into());
            }
            if black && (self.cvec.is_some() || self.expert_profile.is_some()) {
                return Err("--cvec and --expert-profile require IQ or Metal".into());
            }
            let bin = if black {
                nv
            } else if metal {
                exe(&root, "qwen4_fast_metal")
            } else {
                iq
            };
            if !bin.is_file() {
                return Err(format!("worker missing: {}", bin.display()));
            }
            if (metal || black)
                && (self.kv_resident.unwrap_or_default() != 0
                    || self.pf_chunk.is_some()
                    || reserve.is_some()
                    || self.ple_io.is_some()
                    || self.mmproj.is_some())
            {
                return Err("IQ options require a CUDA IQ worker".into());
            }
            let kv = self.kv.as_deref().unwrap_or(if black {
                "fp8"
            } else if gpu.mib
                >= if metal {
                    32768
                } else if wide {
                    32000
                } else {
                    22000
                }
            {
                "bf16"
            } else {
                "int8"
            });
            if ((black || metal) && kv == "k8v4")
                || (black && kv == "int8")
                || (!black && kv == "fp8")
            {
                return Err(format!("unsupported --kv mode for {track}"));
            }
            if self.kv_resident.unwrap_or_default() != 0 && kv != "int8" {
                return Err("--kv-resident requires --kv int8".into());
            }
            let seq = self.max_seq.unwrap_or(if black {
                262144
            } else if metal && gpu.mib < 24576 {
                16384
            } else if !metal && (1..11000).contains(&gpu.mib) {
                32768
            } else {
                65536
            });
            let model = self.iq_model.as_ref().unwrap_or(if black {
                &blackwell
            } else if wide {
                &ud
            } else {
                &base
            });
            let path = |p: &Path| p.to_string_lossy().into_owned();
            let mut cmd = vec![path(&bin), "--model".into(), path(model)];
            if black {
                cmd.extend([
                    "--dflash".into(),
                    path(
                        self.draft
                            .as_deref()
                            .unwrap_or(&models.join("nvfp4/dflash2.q4b")),
                    ),
                    "--ple-dir".into(),
                    path(self.ple.as_deref().unwrap_or(&models.join("nvfp4/ple_fp8"))),
                    if self.fp4 { "--fp4" } else { "--fp6" }.into(),
                ]);
            } else {
                cmd.extend([
                    "--ple-gguf".into(),
                    path(
                        self.ple
                            .as_deref()
                            .unwrap_or(&folder.join("Qwen4-35B-A3B-ngram-IQ4_NL.gguf")),
                    ),
                    "--dflash".into(),
                    path(
                        self.draft
                            .as_deref()
                            .unwrap_or(&folder.join("dflash2_q4.q4iq")),
                    ),
                ]);
                if let Some(io) = &self.ple_io {
                    cmd.extend(["--ple-io".into(), io.clone()]);
                }
                if let Some(p) = &self.cvec {
                    cmd.extend(["--cvec".into(), path(p)]);
                }
            }
            cmd.extend([
                "--max-seq".into(),
                seq.to_string(),
                "--kv".into(),
                kv.into(),
                "--serve-stdin".into(),
            ]);
            if !black {
                if !metal {
                    if self.prefix_cache_slots > 32 {
                        return Err("--prefix-cache-slots accepts at most 32 on CUDA IQ".into());
                    }
                    if let Some(n) = self.kv_resident {
                        if n > seq || n % 4 != 0 {
                            return Err(format!(
                                "--kv-resident expects a multiple of 4 between 0 and --max-seq={seq}"
                            ));
                        }
                        cmd.extend(["--kv-resident".into(), n.to_string()]);
                    }
                    if let Some(n) = &self.pf_chunk {
                        cmd.extend(["--pf-chunk".into(), n.clone()]);
                    }
                    if let Some(n) = reserve {
                        cmd.extend(["--vram-reserve-mb".into(), n.to_string()]);
                    }
                }
                let auto = metal || (1..if wide { 22000 } else { 15000 }).contains(&gpu.mib);
                let profile = self.expert_profile.clone().or_else(|| {
                    [resources.join("profiles"), folder]
                        .iter()
                        .map(|p| p.join("expert_profile_q4ep.bin"))
                        .find(|p| auto && p.is_file())
                });
                if let Some(p) = profile {
                    cmd.extend(["--expert-profile".into(), path(&p)]);
                }
                if let Some(p) = &self.mmproj {
                    cmd.extend(["--mmproj".into(), path(p)]);
                    if self.vision_cpu {
                        cmd.push("--vision-cpu".into());
                    }
                }
            }
            cmd
        };
        // The Nano worker accepts only plain GEN. Never append flags found by
        // scanning the custom executable for Qwen-specific protocol strings.
        if self.mistral_nano {
            let greedy = "Mistral 5 Nano requires a greedy text worker and nospec mode";
            if self.mode != "nospec" || self.default_temp.unwrap_or_default() != 0. {
                return Err(greedy.into());
            }
            let context = "Mistral 5 Nano requires 18 <= context <= worker limit <= 1048576";
            let mut limit = None;
            let mut args = argv.iter().skip(1).map(String::as_str);
            while let Some(arg) = args.next() {
                let mut parts = arg.splitn(2, '=');
                match parts.next().unwrap() {
                    "--max-seq" if limit.is_some() => {
                        return Err("duplicate worker --max-seq".into());
                    }
                    "--max-seq" => {
                        limit = Some(parts.next().or_else(|| args.next()).ok_or(context)?)
                    }
                    "--mmproj" | "--allow-sampling" | "--temp" | "--prefix-cache-slots" => {
                        return Err(greedy.into());
                    }
                    _ => {}
                }
            }
            let worker = limit
                .unwrap_or("65536")
                .parse::<usize>()
                .map_err(|_| context)?;
            let max_seq = self.max_seq.map_or(worker, |n| n as usize);
            if !(18..=worker).contains(&max_seq) || worker > 1 << 20 {
                return Err(context.into());
            }
            return Ok(Launch {
                argv,
                track: "mistral-nano".into(),
                tokenizer,
                max_seq,
                sampling: false,
                vision: false,
                slots: 0,
                device: None,
                models,
            });
        }
        let (gen_s, cache) = capabilities(Path::new(&argv[0])).unwrap_or_default();
        let flags = argv
            .iter()
            .any(|s| matches!(s.as_str(), "--allow-sampling" | "--temp"));
        if track == "metal"
            && (self.allow_sampling
                || flags
                || self.default_temp.unwrap_or_default() != 0.
                || self.default_presence_penalty != 0.
                || self.default_frequency_penalty != 0.
                || self.default_repetition_penalty != 1.
                || self.default_min_p != 0.)
        {
            return Err("Metal supports greedy decoding only".into());
        }
        let sampling =
            track != "metal" && !self.no_sampling && (flags || self.allow_sampling || gen_s);
        if sampling && !flags {
            argv.push("--allow-sampling".into());
        }
        if cache
            && self.prefix_cache_slots != 0
            && !argv
                .iter()
                .any(|s| matches!(s.as_str(), "--prefix-cache-slots" | "--no-prefix-cache"))
        {
            let n = if self.prefix_cache_slots < 0 {
                4
            } else {
                self.prefix_cache_slots
            };
            argv.extend(["--prefix-cache-slots".into(), n.to_string()]);
        }
        let (max_seq, slots) = worker_limits(&argv, custom)?;
        if self.kv_grow {
            if !cfg!(target_os = "linux")
                || !matches!(track, "iq3_xxs" | "ud_iq4_xs")
                || self.kv_resident.unwrap_or(0) == 0
                || param(&argv, "--kv") != Some("int8")
            {
                return Err("--kv-grow requires Linux CUDA IQ, --kv int8 and explicit positive --kv-resident".into());
            }
            argv.push("--kv-grow".into());
        }
        if let Some(n) = self.kv_swap_slots.filter(|n| *n > 0) {
            if !matches!(track, "iq3_xxs" | "ud_iq4_xs")
                || slots == 0
                || param(&argv, "--kv") != Some("int8")
                || self.kv_resident.unwrap_or(u32::from(max_seq >= 65536)) != 0
            {
                return Err("--kv-swap-slots requires CUDA IQ prefix caching, --kv int8 and --kv-resident 0".into());
            }
            argv.extend([
                "--kv-swap-slots".into(),
                n.to_string(),
                "--kv-swap-mb".into(),
                self.kv_swap_mb.unwrap_or(1024).to_string(),
            ]);
        }
        Ok(Launch {
            vision: argv.iter().any(|arg| arg == "--mmproj"),
            argv,
            track: track.into(),
            tokenizer,
            max_seq,
            sampling,
            slots,
            device: gpu.index,
            models,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn auto_model_id_prefers_gguf_name_and_falls_back() {
        let dir = tempfile::Builder::new()
            .prefix("auto-id-")
            .tempdir()
            .unwrap();
        let path = dir.path().join("venus.gguf");
        std::fs::write(&path, []).unwrap();
        let root = dir.path().to_str().unwrap();
        std::fs::write(exe(dir.path(), "tarnik_iq"), []).unwrap();
        let mut args = Args::try_parse_from([
            "server",
            "--track",
            "iq3_xxs",
            "--iq-model",
            path.to_str().unwrap(),
            "--engine-dir",
            root,
            "--tokenizer",
            root,
            "--models-dir",
            root,
        ])
        .unwrap();
        let launch = args.resolve_for(Device::default()).unwrap();
        assert_eq!(launch.model_id(&args), "qwen4-35b-a3b");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        let key = "general.name";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let name = "Agent Venus 35BA3B";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        std::fs::write(&path, &buf).unwrap();
        assert_eq!(launch.model_id(&args), "Agent Venus 35BA3B");
        args.model_id = "agent-venus-35b-a3b".into();
        assert_eq!(launch.model_id(&args), "agent-venus-35b-a3b");
    }

    #[test]
    fn custom_worker_context_accepts_both_clap_forms() {
        for flag in ["--max-seq 256", "--max-seq=256"] {
            let command = format!("qwen4_text model --serve-stdin {flag}");
            let args =
                Args::try_parse_from(["server", "--tokenizer", ".", "--engine-cmd", &command])
                    .unwrap();
            assert_eq!(args.resolve_for(Device::default()).unwrap().max_seq, 256);
        }
    }

    #[test]
    fn nano_limits_follow_the_explicit_worker() {
        let mut args = Args::try_parse_from([
            "server",
            "--mistral-nano",
            "--tokenizer",
            ".",
            "--engine-cmd",
            "worker --serve-stdin --max-seq=33",
        ])
        .unwrap();
        let resolve = |args: &Args| args.resolve_for(Device::default());
        let launch = resolve(&args).unwrap();
        assert_eq!((launch.max_seq, launch.slots), (33, 0));
        assert!(!launch.vision && !launch.sampling);
        assert_eq!(args.mode, "nospec");
        args.max_seq = Some(32);
        assert_eq!(resolve(&args).unwrap().max_seq, 32);
        args.max_seq = Some(34);
        assert!(resolve(&args).is_err());
        args.max_seq = None;
        for flags in [
            "--max-seq 17",
            "--max-seq 33 --max-seq=32",
            "--max-seq",
            "--max-seq=1048577",
            "--allow-sampling",
            "--mmproj=vision",
        ] {
            args.engine_cmd = Some(format!("worker {flags}"));
            assert!(resolve(&args).is_err(), "{flags}");
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvfp4_release_requires_exact_compute_capability() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let path = root.to_str().unwrap();
        let mut args = Args::try_parse_from([
            "server",
            "--engine-dir",
            path,
            "--tokenizer",
            path,
            "--models-dir",
            path,
        ])
        .unwrap();
        for name in ["qwen4_fast", "tarnik_iq"] {
            std::fs::write(exe(root, name), b"").unwrap();
        }
        let iq = root.join("ud_iq4_xs/qwen4_ud_iq4xs.q4iq");
        for model in [root.join("nvfp4/qwen4_gpu.q4b"), iq.clone()] {
            std::fs::create_dir(model.parent().unwrap()).unwrap();
            std::fs::write(model, b"").unwrap();
        }
        let gpu = |compute| Device {
            compute,
            mib: 32000,
            ..Device::default()
        };
        assert_eq!(args.resolve_for(gpu((12, 0))).unwrap().track, "nvfp4");
        assert_eq!(args.resolve_for(gpu((12, 1))).unwrap().track, "ud_iq4_xs");
        std::fs::remove_file(iq).unwrap();
        assert!(matches!(args.resolve_for(gpu((12, 1))), Err(e) if e.contains("sm_120a")));
        assert_eq!(args.resolve_for(Device::default()).unwrap().track, "nvfp4");
        args.track = "nvfp4".into();
        assert_eq!(args.resolve_for(gpu((12, 1))).unwrap().track, "nvfp4");
        assert_eq!(
            args.recommendation(gpu((12, 0))).unwrap(),
            ("nvfp4".into(), 262144, "fp8".into())
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sm86_source_build_keeps_project_resources() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let bin = root.join("rust/target/release");
        for path in [
            &bin,
            &root.join("models/tokenizer-compat"),
            &root.join("profiles"),
        ] {
            std::fs::create_dir_all(path).unwrap();
        }
        std::fs::write(root.join("rust/Cargo.toml"), b"").unwrap();
        std::fs::write(exe(&bin, "qwen4_fast_iq"), b"GEN_S").unwrap();
        let profile = root.join("profiles/expert_profile_q4ep.bin");
        std::fs::write(&profile, b"").unwrap();
        let args = Args::try_parse_from([
            "server",
            "--engine-dir",
            bin.to_str().unwrap(),
            "--models-dir",
            root.join("models").to_str().unwrap(),
            "--track",
            "iq3_xxs",
        ])
        .unwrap();
        let launch = args
            .resolve_for(Device {
                mib: 12000,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(launch.models, root.join("models"));
        assert_eq!(param(&launch.argv, "--expert-profile"), profile.to_str());
        assert!(launch.sampling);
    }

    #[test]
    fn vision_budget_follows_encoder_and_keeps_user_reserve() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_str().unwrap();
        std::fs::write(exe(dir.path(), "tarnik_iq"), b"").unwrap();
        let mut args = Args::try_parse_from([
            "server",
            "--engine-dir",
            path,
            "--tokenizer",
            path,
            "--models-dir",
            path,
            "--track",
            "iq3_xxs",
            "--vram-reserve-mb",
            "192",
        ])
        .unwrap();
        let preview = |args: &Args| args.resolve_for(Device::default()).unwrap().preview(false);
        assert!(preview(&args).get("vision_device").is_none());
        args.mmproj = Some("vision.gguf".into());
        let gpu = preview(&args);
        assert_eq!(gpu["vision_device"], "cuda");
        assert_eq!(gpu["vision_startup_vram_mib_estimate"], 181);
        args.vision_cpu = true;
        let cpu = preview(&args);
        assert_eq!(cpu["vision_device"], "cpu");
        assert_eq!(cpu["vision_startup_vram_mib_estimate"], 0);
        assert!(
            cpu["argv"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a == "--vision-cpu")
        );
        for plan in [gpu, cpu] {
            let argv = plan["argv"].as_array().unwrap();
            assert!(
                argv.windows(2)
                    .any(|pair| pair == ["--vram-reserve-mb", "192"])
            );
        }
        args.mmproj = None;
        assert!(args.resolve_for(Device::default()).is_err());
    }

    #[test]
    fn opaque_preview_and_iq_options() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_str().unwrap();
        let args = Args::try_parse_from([
            "server",
            "--tokenizer",
            path,
            "--engine-cmd",
            "worker secret",
            "--api-key",
            "secret",
        ])
        .unwrap();
        let preview = args.resolve_for(Device::default()).unwrap().preview(true);
        assert!(!preview.to_string().contains("secret"));
        assert!(preview["argv"].is_null());
        if cfg!(target_os = "macos") {
            return;
        }
        std::fs::write(
            exe(dir.path(), "qwen4_fast_iq"),
            b"GEN_S --prefix-cache-slots",
        )
        .unwrap();
        let mut args = Args::try_parse_from([
            "server",
            "--engine-dir",
            path,
            "--tokenizer",
            path,
            "--models-dir",
            path,
            "--kv",
            "int8",
            "--pf-chunk",
            "8192",
            "--vram-reserve-mb",
            "0",
        ])
        .unwrap();
        let plan = args.resolve_for(Device::default()).unwrap();
        assert_eq!(param(&plan.argv, "--pf-chunk"), Some("8192"));
        assert_eq!(param(&plan.argv, "--vram-reserve-mb"), Some("0"));
        assert!(plan.sampling);
        assert_eq!(plan.slots, 4);
        args.track = "metal".into();
        std::fs::write(exe(dir.path(), "qwen4_fast_metal"), b"").unwrap();
        assert!(args.resolve_for(Device::default()).is_err());
    }
}
