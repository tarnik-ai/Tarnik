//! Device selection and optional live telemetry. Missing probes never block startup.
use serde_json::{Value, json};
use std::time::Duration;
use tokio::{process::Command, time::timeout};

#[derive(Default)]
pub struct Device {
    pub index: Option<String>,
    pub mib: u32,
    pub compute: (u32, u32),
    pub name: String,
    pub used: Option<u32>,
    pub util: Option<u32>,
    pub temperature: Option<i32>,
    pub memory: &'static str,
    pub live: Value,
}

async fn output(cmd: &str, flags: &[&str]) -> String {
    let mut probe = Command::new(cmd);
    #[cfg(windows)]
    probe.creation_flags(0x08000000);
    let run = probe
        .args(flags)
        .env_remove("QWEN4_API_KEY")
        .kill_on_drop(true)
        .output();
    match timeout(Duration::from_secs(2), run).await {
        Ok(Ok(raw)) if raw.status.success() => String::from_utf8_lossy(&raw.stdout).trim().into(),
        _ => String::new(),
    }
}

fn select_gpu(csv: &str, visible: &str) -> Device {
    let mut devices: Vec<_> = csv
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            let id = fields.next()?;
            let mib = fields.next()?.parse().ok()?;
            let (major, minor) = fields.next()?.split_once('.')?;
            let gpu = Device {
                index: None,
                mib,
                compute: (major.parse().ok()?, minor.parse().ok()?),
                name: fields.next().unwrap_or_default().into(),
                used: fields.next().and_then(|s| s.parse().ok()),
                util: fields.next().and_then(|s| s.parse().ok()),
                // Newer drivers return fractional degrees even with nounits.
                temperature: fields
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|n| n.is_finite())
                    .map(|n| n as i32),
                memory: "vram",
                live: Value::Null,
            };
            Some((id, fields.next().unwrap_or_default(), gpu))
        })
        .collect();
    let first = visible.split(',').next().unwrap_or("").trim();
    let pos = if visible.is_empty() || visible == "all" {
        devices
            .iter()
            .enumerate()
            .rev()
            .max_by_key(|(_, (_, _, d))| (d.mib, d.compute.0))
            .map(|(i, _)| i)
    } else {
        let mut matches = devices.iter().enumerate().filter(|(_, (id, uuid, _))| {
            *id == first || (first.starts_with("GPU-") && uuid.starts_with(first))
        });
        let found = matches.next().map(|(i, _)| i);
        found.filter(|_| matches.next().is_none())
    };
    let Some(pos) = pos else {
        return Device::default();
    };
    let (id, _, mut gpu) = devices.swap_remove(pos);
    if visible.is_empty() && !devices.is_empty() && id != "0" {
        gpu.index = Some(id.to_owned());
    }
    gpu
}

fn mac_used(stats: &str) -> Option<u32> {
    let size = stats
        .split_once("page size of ")
        .and_then(|(_, rest)| rest.split_whitespace().next()?.parse::<u64>().ok())
        .unwrap_or(16384);
    let mut pages = None;
    for (key, value) in stats.lines().filter_map(|s| s.split_once(':')) {
        if matches!(
            key,
            "Pages active" | "Pages wired down" | "Pages occupied by compressor"
        ) {
            let count = value.trim().trim_end_matches('.').parse::<u64>().ok()?;
            pages = Some(pages.unwrap_or(0u64).checked_add(count)?);
        }
    }
    u32::try_from(pages?.checked_mul(size)? >> 20).ok()
}

pub async fn probe(metal: bool, selected: Option<&str>) -> Device {
    if metal {
        let (total, name, stats) = tokio::join!(
            output("sysctl", &["-n", "hw.memsize"]),
            output("sysctl", &["-n", "machdep.cpu.brand_string"]),
            output("vm_stat", &[]),
        );
        let Ok(bytes) = total.parse::<u64>() else {
            return Device::default();
        };
        return Device {
            mib: (bytes >> 20) as u32,
            name: if name.is_empty() {
                "Apple Silicon".into()
            } else {
                name
            },
            used: mac_used(&stats),
            memory: "unified",
            ..Device::default()
        };
    }
    let env = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let visible = selected.or(env.as_deref()).map(str::trim);
    if matches!(visible, Some("" | "-1")) {
        return Device::default();
    }
    let report = output("nvidia-smi", &[
        "--query-gpu=index,memory.total,compute_cap,name,memory.used,utilization.gpu,temperature.gpu,uuid",
        "--format=csv,noheader,nounits",
    ]).await;
    select_gpu(&report, visible.unwrap_or_default())
}

fn pcie(fields: &[&str], live: &mut Value) {
    let link = |i: usize| {
        let generation = fields.get(i)?.parse::<u8>().ok()?;
        let width = fields.get(i + 1)?.parse::<u8>().ok()?;
        (generation > 0 && matches!(width, 1 | 2 | 4 | 8 | 12 | 16 | 32))
            .then_some((generation, width))
    };
    let Some((generation, width)) = link(0) else {
        return;
    };
    let mut label = format!("Gen{generation} x{width}");
    if let Some((g, w)) = link(2)
        && (g, w) != (generation, width)
    {
        label.push_str(&format!(" (max Gen{g} x{w})"));
    }
    live["pcie"] = json!(label);
    // One direction, decimal GB/s after link encoding (not measured throughput).
    if let Some(rate) = [2.5, 5., 8., 16., 32.].get(usize::from(generation - 1)) {
        let efficiency = if generation < 3 { 0.8 } else { 128. / 130. };
        let bandwidth = rate * efficiency * f64::from(width) / 8.;
        live["pcie_gb_s"] = json!((bandwidth * 100.).round() / 100.);
    }
}

// Keep the launcher's VRAM-based selection policy out of runtime measurements.
fn measured_gpu(csv: &str, uuid: Option<&str>, visible: Option<&str>) -> Device {
    let single = csv.lines().count() == 1;
    let first = visible.and_then(|v| v.split(',').next()).map(str::trim);
    let mut rows = csv.lines().filter_map(|line| {
        let f: Vec<_> = line.split(',').map(str::trim).collect();
        let index = f.first()?.parse::<u32>().ok()?;
        let id = f.get(11).copied().unwrap_or("");
        let matches = match (uuid, first) {
            (Some(worker), _) => id.strip_prefix("GPU-")?.replace('-', "").eq_ignore_ascii_case(worker),
            (_, Some(v)) if v.starts_with("GPU-") => id.starts_with(v),
            (_, None | Some("all")) => single,
            (_, Some(v)) => single && f[0] == v,
        };
        if !matches || f.len() < 4 { return None; }
        let watts = |i: usize| f.get(i)?.parse::<f64>().ok().filter(|w| w.is_finite() && *w >= 0.);
        let mut gpu = select_gpu(line, f[0]);
        if gpu.mib == 0 { return None; }
        gpu.live = json!({
            "gpu_index":index, "gpu_compute_capability":f[2],
            "gpu_vram_free_mb":f.get(7).and_then(|v| v.parse::<u32>().ok()),
            "gpu_power_w":watts(8), "gpu_power_limit_w":watts(9),
            "gpu_driver_version":f.get(10).filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'.')),
        });
        if uuid.is_some() {
            pcie(&f[12..], &mut gpu.live);
        }
        Some(gpu)
    });
    match (rows.next(), rows.next()) {
        (Some(gpu), None) => gpu,
        _ => Device::default(),
    }
}

pub async fn telemetry(metal: bool, selected: Option<&str>, uuid: Option<&str>) -> Device {
    if metal {
        return probe(true, selected).await;
    }
    let env = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let visible = selected.or(env.as_deref());
    let base = "--query-gpu=index,memory.total,compute_cap,name,memory.used,utilization.gpu,temperature.gpu,memory.free,power.draw,power.limit,driver_version,uuid";
    let format = "--format=csv,noheader,nounits";
    let extended = format!(
        "{base},pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max"
    );
    let mut report = output("nvidia-smi", &[&extended, format]).await;
    if report.is_empty() {
        // Older drivers reject the entire query if a PCIe field is unsupported.
        report = output("nvidia-smi", &[base, format]).await;
    }
    measured_gpu(&report, uuid, visible)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_link_is_bound_to_one_worker_device() {
        let row = "0, 12288, 8.6, A, 5, 2, 20, 12283, 10, 200, 600, GPU-aa-bb";
        for (generation, bandwidth) in [(1, 4.), (2, 8.), (3, 15.75), (4, 31.51), (5, 63.02)] {
            let csv = format!("{row}, {generation}, 16, 5, 16");
            let gpu = measured_gpu(&csv, Some("aabb"), None);
            assert_eq!(gpu.live["pcie_gb_s"], bandwidth);
        }
        for fields in ["", ", N/A, 16, 4, 16", ", 4, 0", ", 6, 16"] {
            let gpu = measured_gpu(&format!("{row}{fields}"), Some("aabb"), None);
            assert_eq!(gpu.mib, 12288);
            assert!(gpu.live.get("pcie_gb_s").is_none());
        }
        for csv in [
            String::new(),
            format!("{row}\n{row}"),
            row.replace("aa-bb", "cc-dd"),
        ] {
            assert!(measured_gpu(&csv, Some("aabb"), Some("0")).live.is_null());
        }
    }

    #[test]
    fn visibility_and_worker_selection() {
        let csv = "0, 11000, 8.6, A, 512, 45, 50\n1, 32000, 12.0, B, 1234, N/A, N/A";
        let gpu = select_gpu(csv, "0,1");
        assert_eq!((gpu.index, gpu.mib, gpu.compute), (None, 11000, (8, 6)));
        assert_eq!(
            (gpu.used, gpu.util, gpu.temperature),
            (Some(512), Some(45), Some(50))
        );
        let gpu = select_gpu(csv, "");
        assert_eq!(gpu.index.as_deref(), Some("1"));
        assert_eq!(gpu.util, None);
        assert_eq!(gpu.name, "B");
        assert_eq!(select_gpu("0, 12288, 8.0\n1, 12288, 8.0", "").index, None);
        assert_eq!(select_gpu("N/A", "").used, None);
        let ids = "0, 8192, 8.6, A, 1, 1, 30, GPU-aa01\n1, 32000, 12.0, B, 2, 2, 31, GPU-aa02";
        assert_eq!(select_gpu(ids, "GPU-aa01,1").mib, 8192);
        for mask in ["GPU-aa", "GPU-b", "3", "-1"] {
            assert_eq!(select_gpu(ids, mask).mib, 0, "{mask}");
        }
    }

    #[test]
    fn unified_memory_excludes_inactive_pages() {
        let sample = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages active: 1024.\nPages wired down: 512.\nPages occupied by compressor: 256.\nPages inactive: 8192.";
        assert_eq!(mac_used(sample), Some(7));
        assert_eq!(mac_used(""), None);
    }
}
