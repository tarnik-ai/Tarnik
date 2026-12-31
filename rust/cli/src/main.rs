use std::{path::Path, process::Command};
use tarnik_launch::{Config, device, import, server_path};

const HELP: &str = "Tarnik launcher
  tarnik serve [OPTIONS]     Run the adjacent tarnik-server in the foreground
  tarnik preview [OPTIONS]   Resolve the same launch without starting a worker
  tarnik profiles            List user profiles
  tarnik import SCRIPT       Print TOML for one literal legacy launch command
  tarnik hardware            Probe the selected device
Use tarnik serve --help for settings and --validate-models for header checks.";

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let mut argv = std::env::args_os().skip(1);
    let sub = argv.next();
    match sub.as_deref().and_then(|s| s.to_str()) {
        Some(action @ ("preview" | "serve")) => {
            let mut server = Command::new(server_path()?);
            if action == "preview" {
                server.arg("--dry-run");
            }
            server.arg("--user-config").args(argv);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                return Err(server.exec().to_string());
            }
            #[cfg(windows)]
            std::process::exit(
                server
                    .status()
                    .map_err(|e| e.to_string())?
                    .code()
                    .unwrap_or(1),
            );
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
        Some("--help" | "-h") => println!("{HELP}"),
        None if sub.is_none() => println!("{HELP}"),
        _ => return Err(HELP.into()),
    }
    Ok(())
}
