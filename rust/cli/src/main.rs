use std::{env, path::Path, process::Command};
use tarnik_launch::{Config, device, import, server_path};

const HELP: &str = "Tarnik AI Inference Engine launcher
  tarnik serve [--rust|--python] [OPTIONS]   Run in the foreground
  tarnik preview [OPTIONS]   Resolve the same launch without starting a worker
  tarnik profiles            List user profiles
  tarnik import SCRIPT       Print TOML for one literal legacy launch command
  tarnik hardware            Probe the selected device
  tarnik api | chat | opencode   Start or reuse a background server
  tarnik connect TOOL [--write] [--check]   Configure a client
  tarnik status | stop | doctor | update    Manage this installation
Use tarnik serve --help for settings and --validate-models for header checks.
Management commands and --python require the Python launcher.";

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}

fn execute(mut command: Command) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(command.exec().to_string())
    }
    #[cfg(windows)]
    std::process::exit(
        command
            .status()
            .map_err(|e| e.to_string())?
            .code()
            .unwrap_or(1),
    );
}

fn project_root(exe: &Path) -> Option<&Path> {
    // Resolve from the executable, never from the caller's working directory.
    let bin = exe.parent()?;
    let root = if bin.ends_with("rust/target/release") || bin.ends_with("rust/target/debug") {
        bin.ancestors().nth(3)?
    } else {
        bin
    };
    root.join("tools/scaffold.py").is_file().then_some(root)
}

fn manage() -> Result<(), String> {
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let root = project_root(&exe).ok_or(
        "Management commands need tools/scaffold.py. Run the CLI from a Tarnik source installation.",
    )?;
    let interpreter = if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    };
    let python = env::var_os("QWEN4_PYTHON")
        .filter(|p| !p.is_empty())
        .or_else(|| {
            [
                Some(root.join(".venv")),
                env::home_dir().map(|p| tarnik_launch::data_dir(&p).join("venv")),
            ]
            .into_iter()
            .flatten()
            .map(|p| p.join(interpreter))
            .find(|p| p.is_file())
            .map(|p| p.into_os_string())
        })
        .unwrap_or_else(|| if cfg!(windows) { "python" } else { "python3" }.into());
    let mut command = Command::new(python);
    command
        .arg(root.join("tools/scaffold.py"))
        .args(env::args_os().skip(1));
    execute(command)
        .map_err(|e| format!("Cannot start the Python launcher ({e}). Set QWEN4_PYTHON."))
}

fn run() -> Result<(), String> {
    let mut argv = env::args_os().skip(1).peekable();
    let sub = argv.next();
    match sub.as_deref().and_then(|s| s.to_str()) {
        Some("serve") if argv.peek().is_some_and(|s| s == "--python") => return manage(),
        Some(action @ ("preview" | "serve")) => {
            let path = server_path()?;
            let mut server = Command::new(&path);
            if let Some(root) = project_root(&path) {
                server.env("_TARNIK_LAUNCHER_ROOT", root);
            }
            if action == "preview" {
                server.arg("--dry-run");
            } else {
                argv.next_if(|s| s == "--rust");
            }
            server.arg("--user-config").args(argv);
            execute(server)?;
        }
        Some("profiles") if argv.len() == 0 => {
            for name in Config::list_profiles()? {
                println!("{name}");
            }
        }
        Some("import") if argv.len() == 1 => {
            let config = import::script(Path::new(&argv.next().unwrap()))?;
            print!(
                "{}",
                toml::to_string_pretty(&config).map_err(|e| e.to_string())?
            );
        }
        Some("hardware") if argv.len() == 0 => {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            let gpu = runtime.block_on(device::probe(cfg!(target_os = "macos"), None));
            if gpu.mib == 0 {
                println!("Device information unavailable");
            } else {
                println!("{} ({} MiB {})", gpu.name, gpu.mib, gpu.memory);
            }
        }
        Some("--version" | "-V") => println!("tarnik {}", env!("CARGO_PKG_VERSION")),
        Some("help" | "--help" | "-h") => println!("{HELP}"),
        None if sub.is_none() => {
            // Keep the interactive startup of the installed Python entry points.
            if env::current_exe().is_ok_and(|p| p.with_file_name(".tarnik-sm86").is_file()) {
                return manage();
            }
            println!("{HELP}");
        }
        Some("profiles" | "import" | "hardware") => return Err(HELP.into()),
        _ => return manage(),
    }
    Ok(())
}
