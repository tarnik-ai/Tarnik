//! Resolve one worker command for preview and startup.
use clap::Parser;
use serde_json::{Value, json};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Parser)]
#[command(version, about = "Tarnik HTTP server for a persistent native worker")]
pub struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    #[arg(long)]
    pub auto_port: bool,
    #[arg(
        long,
        env = "QWEN4_API_KEY",
        hide_env_values = true,
        default_value = ""
    )]
    pub api_key: String,
    #[arg(long, default_value = "qwen4-35b-a3b")]
    pub model_id: String,
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
    #[arg(
        long,
        default_value = ".",
        help = "Directory with native executables and profiles"
    )]
    pub engine_dir: PathBuf,
    #[arg(long,conflicts_with_all=["iq_model","kv_resident","pf_chunk","vram_reserve_mb"],help="Override worker argv without a shell")]
    pub engine_cmd: Option<String>,
    #[arg(long,default_value="auto",value_parser=["auto","metal","nvfp4","iq3_xxs","ud_iq4_xs"])]
    pub track: String,
    #[arg(long,conflicts_with_all=["fp4","fp6"])]
    pub iq_model: Option<PathBuf>,
    #[arg(long, conflicts_with = "fp6")]
    pub fp4: bool,
    #[arg(long)]
    pub fp6: bool,
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    #[arg(long)]
    pub expert_profile: Option<PathBuf>,
    #[arg(long,value_parser=clap::value_parser!(u32).range(17..=2147483647))]
    pub max_seq: Option<u32>,
    #[arg(long,value_parser=["bf16","fp8","int8","int4"])]
    pub kv: Option<String>,
    #[arg(long)]
    pub kv_resident: Option<u32>,
    #[arg(long,value_parser=["4096","8192"])]
    pub pf_chunk: Option<String>,
    #[arg(long,value_parser=clap::value_parser!(u32).range(..=2147483391))]
    pub vram_reserve_mb: Option<u32>,
    #[arg(long,default_value_t=-1,allow_hyphen_values=true)]
    pub prefix_cache_slots: i32,
    #[arg(long,default_value="hybrid",value_parser=["hybrid","dflash2","nospec"])]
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
    #[arg(long, requires = "dry_run")]
    pub json: bool,
}

pub struct Launch {
    pub argv: Vec<String>,
    pub track: String,
    pub tokenizer: PathBuf,
    pub max_seq: usize,
    pub sampling: bool,
    pub slots: usize,
    pub device: Option<String>,
    pub models: PathBuf,
}

impl Launch {
    pub fn preview(&self, custom: bool) -> Value {
        json!({"backend": if custom {"custom"} else {&self.track}, "tokenizer": self.tokenizer,
            "max_seq": self.max_seq, "sampling": self.sampling, "prefix_cache_slots": self.slots,
            "argv": (!custom).then_some(&self.argv)})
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

#[derive(Default)]
struct Device {
    index: Option<String>,
    mib: u32,
    compute: u32,
}

fn select_gpu(csv: &str, visible: &str) -> Device {
    let rows: Vec<_> = csv
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            Some((
                fields.next()?,
                fields.next()?.parse().ok()?,
                fields.next()?.split('.').next()?.parse().ok()?,
            ))
        })
        .collect();
    let first = visible.split(',').next().unwrap_or("").trim();
    match rows
        .iter()
        .find(|r| r.0 == first)
        .or_else(|| rows.iter().max_by_key(|r| (r.1, r.2)))
    {
        Some(&(id, mib, compute)) => Device {
            index: (visible.is_empty() && rows.len() > 1 && id != "0").then(|| id.into()),
            mib,
            compute,
        },
        None => Device::default(),
    }
}

fn detect_device(metal: bool) -> Device {
    if metal {
        let bytes = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        return Device {
            mib: (bytes >> 20) as u32,
            ..Device::default()
        };
    }
    let mut probe = Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        probe.creation_flags(0x08000000);
    }
    let output = probe
        .args([
            "--query-gpu=index,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .env_remove("QWEN4_API_KEY")
        .output();
    let Ok(output) = output else {
        return Device::default();
    };
    select_gpu(
        &String::from_utf8_lossy(&output.stdout),
        &std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default(),
    )
}

fn capabilities(path: &Path) -> io::Result<(bool, bool)> {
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
    cmd.windows(2).find(|p| p[0] == key).map(|p| p[1].as_str())
}

fn exe(root: &Path, name: &str) -> PathBuf {
    root.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

impl Args {
    pub fn resolve(&self) -> Result<Launch, String> {
        let metal = self.track == "metal" || cfg!(target_os = "macos");
        let gpu = if self.engine_cmd.is_some() {
            Device::default()
        } else {
            detect_device(metal)
        };
        self.resolve_for(gpu)
    }

    fn resolve_for(&self, gpu: Device) -> Result<Launch, String> {
        let root = self.engine_dir.canonicalize().map_err(|e| e.to_string())?;
        let nv = exe(&root, "qwen4_fast");
        let iq = exe(&root, "qwen4_fast_iq");
        let custom = self.engine_cmd.is_some();
        let metal = self.track == "metal" || cfg!(target_os = "macos") && !custom;
        let mut track = if metal { "metal" } else { &self.track[..] };
        let models = self.models_dir.clone().unwrap_or_else(|| {
            let local = root.join("models");
            let Some(home) = std::env::home_dir() else {
                return local;
            };
            let candidates = [
                home.join(".qwen4_fast/models"),
                local.clone(),
                home.join("qwen4_fast/models"),
            ];
            let priority: &[&str] = match track {
                "auto" if gpu.compute >= 12 && gpu.mib >= 28000 => {
                    &["nvfp4", "ud_iq4_xs", "iq3_xxs"]
                }
                "auto" if gpu.mib >= 22000 => &["ud_iq4_xs", "iq3_xxs"],
                "auto" | "metal" => &["iq3_xxs"],
                other => &[other],
            };
            for t in priority {
                if let Some(dir) = candidates.iter().find(|d| {
                    d.join(t).exists() && d.join("tokenizer-compat/tokenizer.json").is_file()
                }) {
                    return dir.clone();
                }
            }
            local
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
        let reserve = match (self.vram_reserve_mb, std::env::var("QWEN4_VRAM_RESERVE_MB")) {
            (None, Ok(s)) if !s.trim().is_empty() => Some(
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
            let ud = models.join("ud_iq4_xs/qwen4_ud_iq4xs.q4iq");
            let folder = models.join("iq3_xxs");
            let base = folder.join("qwen4_iq.q4iq");
            let blackwell = models.join("nvfp4/qwen4_gpu.q4b");
            if let Some(model) = &self.iq_model {
                let ext = model
                    .extension()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_ascii_lowercase();
                if metal
                    || track == "nvfp4"
                    || !model.is_file()
                    || !matches!(&*ext, "q4iq" | "gguf")
                {
                    return Err(
                        "--iq-model requires an existing CUDA IQ .gguf or .q4iq file".into(),
                    );
                }
                if track == "auto" {
                    track = "iq3_xxs";
                }
            }
            if track == "auto" {
                let has_nv = nv.is_file() && blackwell.is_file();
                let has_ud = iq.is_file() && ud.is_file();
                track = if gpu.compute >= 12 && gpu.mib >= 28000 && has_nv {
                    "nvfp4"
                } else if gpu.mib >= 22000 && has_ud {
                    "ud_iq4_xs"
                } else if iq.is_file() && base.is_file() {
                    "iq3_xxs"
                } else if has_ud {
                    "ud_iq4_xs"
                } else if has_nv {
                    "nvfp4"
                } else if gpu.mib >= 22000 {
                    "ud_iq4_xs"
                } else {
                    "iq3_xxs"
                };
            }
            let black = track == "nvfp4";
            let wide = track == "ud_iq4_xs";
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
            if (black && kv == "int8")
                || (!black && kv == "fp8")
                || (self.kv_resident.unwrap_or_default() != 0 && kv != "int8")
            {
                return Err(format!("unsupported KV settings for {track}"));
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
                    path(&models.join("nvfp4/dflash2.q4b")),
                    "--ple-dir".into(),
                    path(&models.join("nvfp4/ple_fp8")),
                    if self.fp4 { "--fp4" } else { "--fp6" }.into(),
                ]);
            } else {
                cmd.extend([
                    "--ple-gguf".into(),
                    path(&folder.join("Qwen4-35B-A3B-ngram-IQ4_NL.gguf")),
                    "--dflash".into(),
                    path(&folder.join("dflash2_q4.q4iq")),
                ]);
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
                    if let Some(n) = self.kv_resident {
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
                    [root.join("profiles"), folder]
                        .iter()
                        .map(|p| p.join("expert_profile_q4ep.bin"))
                        .find(|p| auto && p.is_file())
                });
                if let Some(p) = profile {
                    cmd.extend(["--expert-profile".into(), path(&p)]);
                }
                if let Some(p) = &self.mmproj {
                    cmd.extend(["--mmproj".into(), path(p)]);
                }
            }
            cmd
        };
        let max_seq = param(&argv, "--max-seq")
            .unwrap_or("65536")
            .parse::<usize>()
            .ok()
            .filter(|n| (17..=i32::MAX as usize).contains(n))
            .ok_or("invalid native --max-seq")?;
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
        let slots = param(&argv, "--prefix-cache-slots")
            .and_then(|n| n.parse().ok())
            .unwrap_or(0);
        Ok(Launch {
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

    #[test]
    fn visibility_and_worker_selection() {
        let devices = "0, 11000, 8.6\n1, 32000, 12.0";
        let selected = select_gpu(devices, "0");
        assert_eq!(
            (selected.index, selected.mib, selected.compute),
            (None, 11000, 8)
        );
        assert_eq!(select_gpu(devices, "").index.as_deref(), Some("1"));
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
