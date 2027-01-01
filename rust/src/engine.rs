//! One persistent native --serve-stdin process. See docs/native-stdin.md.
use serde_json::{Value, json};
use std::fmt::{self, Write as _};
use std::io;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdout, Command};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

#[derive(Debug)]
pub enum EngineError {
    InvalidRequest(String),
    Server(String),
    /// Accepted tokens before cancellation, without final worker timings.
    Cancelled(usize),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(s) | Self::Server(s) => f.write_str(s),
            Self::Cancelled(_) => f.write_str("request cancelled"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<io::Error> for EngineError {
    fn from(err: io::Error) -> Self {
        Self::Server(format!("engine I/O: {err}"))
    }
}

use EngineError::{Cancelled, InvalidRequest, Server};

#[derive(Clone, Debug)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub seed: u64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
    pub min_p: f64,
}

pub struct Generation<'a> {
    pub prompt: &'a [u32],
    pub mode: &'a str,
    pub max_new: usize,
    pub stops: &'a [u32],
    pub sampling: Option<&'a Sampling>,
    pub history: usize,
    pub draws: usize,
    /// Complete IMG/IMG2 records, without line terminators.
    pub images: &'a [Vec<u8>],
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub completion_tokens: usize,
    /// Number committed by the worker. A cancelled speculative batch can overshoot.
    pub native_tokens: Option<usize>,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub avg_accept: f64,
    pub reused: Option<usize>,
    pub prefilled: Option<usize>,
    pub prefill_ms: Option<f64>,
    pub decode_ms: Option<f64>,
}

fn stats(record: &str) -> Option<Stats> {
    fn rate(s: &str) -> Option<f64> {
        s.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0)
    }
    let mut fields = record.split_ascii_whitespace();
    let mut result = Stats {
        completion_tokens: fields.next()?.parse().ok()?,
        prefill_tps: rate(fields.next().unwrap_or("0"))?,
        decode_tps: rate(fields.next().unwrap_or("0"))?,
        avg_accept: rate(fields.next().unwrap_or("1"))?,
        ..Stats::default()
    };
    result.native_tokens = Some(result.completion_tokens);
    for (key, value) in fields.filter_map(|s| s.split_once('=')) {
        match key {
            "reused" => result.reused = value.parse().ok(),
            "prefilled" => result.prefilled = value.parse().ok(),
            "prefill_ms" => result.prefill_ms = rate(value),
            "decode_ms" => result.decode_ms = rate(value),
            _ => {}
        }
    }
    Some(result)
}

fn csv(line: &mut String, ids: &[u32]) {
    if ids.is_empty() {
        line.push('-');
        return;
    }
    for id in ids {
        write!(line, "{id},").unwrap();
    }
    line.pop();
}

/// Published only after READY. The device UUID never goes into the HTTP response.
#[derive(Clone, Default)]
pub struct WorkerInfo {
    pub version: String,
    pub gpu_uuid: Option<String>,
    pub live: std::sync::Arc<std::sync::Mutex<Option<(std::time::Instant, usize)>>>,
    pub fields: Value,
}

impl WorkerInfo {
    fn iq_config(&mut self, record: &str) {
        let parts: Vec<_> = record.split(' ').collect();
        let [
            drafter @ ("dflash2" | "off"),
            reserve,
            profile @ ("0" | "1"),
            ple @ ("ram" | "direct"),
        ] = parts.as_slice()
        else {
            return;
        };
        let Ok(mib) = reserve.parse::<u32>() else {
            return;
        };
        if self.fields["dflash_enabled"] != (*drafter != "off") || mib > i32::MAX as u32 {
            return;
        }
        self.fields["drafter"] = json!((*drafter != "off").then_some(drafter));
        self.fields["vram_reserve_mib"] = json!(mib);
        self.fields["expert_profile"] = json!(*profile == "1");
        self.fields["ple_io"] = json!(ple);
    }

    fn iq(record: &str) -> Option<Self> {
        let pattern = regex::Regex::new(concat!(
            r"^(rust|cpp) ([a-f0-9]{40}|-) (true|false|-) (IQ3_XXS|IQ4_XS|-) ",
            r"(bf16|int8|int4|k8v4) ([0-9]{1,9}) ([1-9][0-9]{0,8}) ([0-9]{1,2}) ",
            r"(off|cpu|cuda) ([01]) ([0-9]{1,2}\.[0-9]) ([0-9a-f]{32})$"
        ))
        .unwrap();
        let c = pattern.captures(record)?;
        let slots = c[8].parse::<u8>().ok()?;
        if slots > 32 {
            return None;
        }
        let commit = (&c[2] != "-").then_some(&c[2]);
        Some(Self {
            gpu_uuid: Some(c[12].to_owned()),
            fields: json!({
                "engine_name":"Tarnik", "host_runtime":&c[1], "engine_build":commit,
                "git_commit":commit, "git_dirty":c[3].parse::<bool>().ok(),
                "quantization":(&c[4] != "-").then_some(&c[4]), "kv_type":&c[5],
                "kv_resident_tokens":c[6].parse::<u32>().ok()?,
                "prefill_chunk_size":c[7].parse::<u32>().ok()?,
                "prefix_cache_enabled":slots > 0, "prefix_cache_slots":slots,
                "vision_enabled":&c[9] != "off", "vision_device":(&c[9] != "off").then_some(&c[9]),
                "dflash_enabled":&c[10] == "1", "gpu_compute_capability":&c[11],
            }),
            ..Self::default()
        })
    }
}

#[cfg(target_os = "linux")]
fn executable_digest(pid: u32) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(format!("/proc/{pid}/exe")).ok()?;
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash).ok()?;
    Some(format!("{:x}", hash.finalize()))
}

struct Process {
    info: tokio::sync::watch::Sender<WorkerInfo>,
    child: Child,
    stdout: BufReader<ChildStdout>,
    stderr: Option<tokio::task::JoinHandle<()>>,
    #[cfg(target_os = "linux")]
    cancel: io::PipeWriter,
}

#[cfg(target_os = "linux")]
fn cancel_pipe(cmd: &mut Command) -> io::Result<io::PipeWriter> {
    use std::os::fd::AsRawFd;
    let (reader, writer) = io::pipe()?;
    for fd in [reader.as_raw_fd(), writer.as_raw_fd()] {
        // SAFETY: both descriptors are live, newly created pipes owned here.
        if unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    cmd.env("QWEN4_CANCEL_FD", reader.as_raw_fd().to_string());
    // SAFETY: only the child clears CLOEXEC. fcntl is async-signal-safe after fork.
    unsafe {
        cmd.pre_exec(move || {
            if libc::fcntl(reader.as_raw_fd(), libc::F_SETFD, 0) < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(writer)
}

impl Drop for Process {
    fn drop(&mut self) {
        self.info.send_replace(WorkerInfo::default());
    }
}

impl Process {
    async fn line<'a>(
        &mut self,
        buf: &'a mut Vec<u8>,
        limit: Duration,
    ) -> Result<&'a str, EngineError> {
        // read_until preserves already-read bytes when a disconnect wins select!.
        let mut reader = (&mut self.stdout).take((1 << 20) - buf.len() as u64);
        timeout(limit, reader.read_until(b'\n', buf))
            .await
            .map_err(|_| Server("engine read timed out".into()))??;
        if !buf.ends_with(b"\n") {
            return Err(Server(
                "engine closed or returned an incomplete record".into(),
            ));
        }
        std::str::from_utf8(buf)
            .map(str::trim)
            .map_err(|_| Server("invalid engine output".into()))
    }

    async fn send(&mut self, images: &[Vec<u8>], line: &str) -> io::Result<()> {
        let stdin = self.child.stdin.as_mut().expect("piped stdin");
        for image in images {
            stdin.write_all(image).await?;
            stdin.write_all(b"\n").await?;
        }
        stdin.write_all(line.as_bytes()).await
    }

    async fn kill(&mut self) {
        let _ = self.child.kill().await;
        self.drain().await;
    }

    async fn drain(&mut self) {
        // A helper process can hold the inherited pipe open after the worker exits.
        if let Some(mut task) = self.stderr.take()
            && timeout(Duration::from_millis(500), &mut task)
                .await
                .is_err()
        {
            task.abort();
        }
    }
}

pub struct Worker {
    cmd: Vec<String>,
    device: Option<String>,
    mistral_nano: bool,
    process: Option<Process>,
    caps: String,
    previous: Vec<u32>,
    request_id: u64,
    timeout: Duration,
    info: tokio::sync::watch::Sender<WorkerInfo>,
    pub version: String,
}

impl Worker {
    // A worker can exit between requests, before generate() observes the exit.
    pub fn is_running(&mut self) -> bool {
        self.process
            .as_mut()
            .is_some_and(|p| matches!(p.child.try_wait(), Ok(None)))
    }

    pub fn info(&self) -> tokio::sync::watch::Receiver<WorkerInfo> {
        self.info.subscribe()
    }

    pub async fn spawn(cmd: Vec<String>) -> Result<Self, EngineError> {
        Self::spawn_on(cmd, None).await
    }

    pub async fn spawn_on(cmd: Vec<String>, device: Option<String>) -> Result<Self, EngineError> {
        Self::spawn_until(cmd, device, false, std::future::pending()).await
    }

    /// Stop and reap the child if shutdown is requested before READY.
    pub async fn spawn_until(
        cmd: Vec<String>,
        device: Option<String>,
        mistral_nano: bool,
        shutdown: impl Future<Output = ()>,
    ) -> Result<Self, EngineError> {
        if cmd.first().is_none_or(String::is_empty) {
            return Err(Server("missing engine command".into()));
        }
        let timeout = std::env::var("QWEN4_ENGINE_READ_TIMEOUT").unwrap_or_else(|_| "1800".into());
        let timeout = timeout
            .parse()
            .ok()
            .and_then(|n| Duration::try_from_secs_f64(n).ok())
            .filter(|t| !t.is_zero())
            .ok_or_else(|| {
                Server("QWEN4_ENGINE_READ_TIMEOUT must be finite and positive".into())
            })?;
        let mut worker = Self {
            cmd,
            device,
            mistral_nano,
            process: None,
            timeout,
            request_id: 0,
            caps: String::new(),
            info: tokio::sync::watch::Sender::new(WorkerInfo::default()),
            version: String::new(),
            previous: Vec::new(),
        };
        worker.start(shutdown).await?;
        Ok(worker)
    }

    async fn start(&mut self, cancelled: impl Future<Output = ()>) -> Result<(), EngineError> {
        self.previous.clear();
        self.caps.clear();
        self.version.clear();
        let mut cmd = Command::new(&self.cmd[0]);
        if let Some(index) = &self.device {
            cmd.env("CUDA_VISIBLE_DEVICES", index);
        }
        #[cfg(windows)]
        cmd.creation_flags(0x08000000);
        cmd.args(&self.cmd[1..])
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .env_remove("QWEN4_API_KEY")
            .env_remove("QWEN4_CANCEL_FD");
        if crate::diagnostics::enabled() {
            cmd.stderr(Stdio::piped());
        }
        #[cfg(target_os = "linux")]
        let cancel = cancel_pipe(&mut cmd)?;
        let mut child = cmd.spawn()?;
        drop(cmd);
        let mut process = Process {
            info: self.info.clone(),
            stdout: BufReader::new(child.stdout.take().expect("piped stdout")),
            stderr: child.stderr.take().map(|mut stream| {
                tokio::spawn(async move {
                    let mut bytes = [0; 8192];
                    while let Ok(n @ 1..) = stream.read(&mut bytes).await {
                        crate::diagnostics::write(&bytes[..n]);
                    }
                })
            }),
            child,
            #[cfg(target_os = "linux")]
            cancel,
        };
        let ready = tokio::select! {
            biased;
            _ = cancelled => Err(Cancelled(0)),
            ready = self.wait_ready(&mut process) => ready,
        };
        if let Err(err) = ready {
            process.kill().await;
            return Err(err);
        }
        self.process = Some(process);
        Ok(())
    }

    async fn wait_ready(&mut self, process: &mut Process) -> Result<(), EngineError> {
        let mut info = WorkerInfo::default();
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let line = process.line(&mut buf, self.timeout).await?;
            if line == "READY" {
                // Only our EXLR8 workers identify their tokenizer in the version banner.
                if let Some((_, model)) = self
                    .version
                    .strip_prefix("tarnik-exlr8 ")
                    .and_then(|v| v.split_once(' '))
                {
                    if self.mistral_nano && model.starts_with("Qwen4 ") {
                        return Err(Server("remove --mistral-nano for a Qwen4 worker".into()));
                    }
                    if !self.mistral_nano && model.starts_with("Mistral 5 Nano ") {
                        return Err(Server("use --mistral-nano and the matching Tekken tokenizer for a Mistral 5 Nano worker".into()));
                    }
                }
                info.version = self.version.clone();
                if self.version.starts_with("tarnik-") {
                    info.fields["engine_name"] = json!("Tarnik");
                }
                #[cfg(target_os = "linux")]
                if info.fields["engine_name"] == "Tarnik"
                    && let Some(pid) = process.child.id()
                    && let Ok(Some(hash)) =
                        tokio::task::spawn_blocking(move || executable_digest(pid)).await
                {
                    info.fields["binary_sha256"] = json!(hash);
                    info.fields["engine_binary_sha256"] = json!(hash);
                }
                self.info.send_replace(info);
                return Ok(());
            }
            if let Some(record) = line.strip_prefix("TARNIK_IQ_V1 ") {
                info = WorkerInfo::iq(record).unwrap_or_default();
            } else if let Some(record) = line.strip_prefix("TARNIK_IQ_CONFIG_V1 ") {
                info.iq_config(record);
            } else if let Some(version) = line.strip_prefix("version:") {
                self.version = version.trim().to_owned();
            } else if let Some(caps) = line.strip_prefix("CAPS ") {
                self.caps = caps.to_owned();
            }
        }
    }

    pub async fn stop(&mut self) {
        if let Some(mut p) = self.process.take() {
            let quit = async {
                p.send(&[], "QUIT\n").await?;
                p.child.wait().await
            };
            if !matches!(timeout(Duration::from_secs(5), quit).await, Ok(Ok(_))) {
                p.kill().await;
            } else {
                p.drain().await;
            }
        }
    }

    fn has(&self, capability: &str) -> bool {
        self.caps
            .split_ascii_whitespace()
            .any(|cap| cap == capability)
    }

    pub fn supports_history(&self) -> bool {
        self.has("sample_penalties") && self.has("sample_history")
    }

    pub fn supports_rng_resume(&self) -> bool {
        self.supports_history() && self.has("sample_rng_resume")
    }

    fn tagged(&self) -> bool {
        cfg!(target_os = "linux") && self.has("cancel_id")
    }

    fn signal(&self, process: &mut Process) {
        #[cfg(not(unix))]
        let _ = process;
        #[cfg(target_os = "linux")]
        if self.tagged() {
            use std::io::Write;
            let _ = process
                .cancel
                .write_all(format!("{}\n", self.request_id).as_bytes());
            return;
        }
        #[cfg(unix)]
        if self.has("cancel_sigusr1")
            && let Some(pid) = process.child.id()
        {
            // SAFETY: this unreaped child explicitly advertised SIGUSR1 cancellation.
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGUSR1);
            }
        }
    }

    fn command(
        &mut self,
        r: &Generation<'_>,
        prefix: usize,
    ) -> Result<(String, bool), EngineError> {
        if r.prompt.is_empty()
            || r.max_new == 0
            || r.max_new > i32::MAX as usize
            || !matches!(r.mode, "nospec" | "dflash2" | "hybrid")
            || r.history > r.prompt.len()
            || r.draws > r.history
            || r.draws > 1_048_576
            || r.images.iter().any(|image| {
                !(image.starts_with(b"IMG ") || image.starts_with(b"IMG2 "))
                    || image.contains(&b'\n')
                    || image.contains(&b'\r')
            })
        {
            return Err(InvalidRequest("invalid generation request".into()));
        }
        let mut line = String::new();
        if self.tagged() {
            self.request_id += 1;
            write!(line, "REQ {} ", self.request_id).unwrap();
        }
        line.push_str(if prefix == 0 { "GEN" } else { "GEN_D" });
        let mut resume = false;
        if let Some(s) = r.sampling {
            resume = self.supports_rng_resume() && (s.temperature > 0.0 || r.draws > 0);
            let output_penalty = s.presence_penalty != 0.0 || s.frequency_penalty != 0.0;
            let history = resume || (r.history > 0 && output_penalty);
            let penalties =
                history || output_penalty || s.repetition_penalty != 1.0 || s.min_p != 0.0;
            if r.draws > 0 && !resume {
                return Err(Server("engine requires sample_rng_resume".into()));
            }
            if history && !self.supports_history() {
                return Err(Server("engine requires sample_history".into()));
            }
            if penalties && !self.has("sample_penalties") {
                return Err(InvalidRequest(
                    "engine does not support sampling penalties".into(),
                ));
            }
            line.push_str(if prefix == 0 { "_S" } else { "S" });
            if penalties {
                line.push('P');
            }
            if history {
                line.push('C');
            }
            if resume {
                line.push('R');
            }
            // Six significant digits, matching the Python server's native float precision.
            write!(
                line,
                " {} {} {:.5e} {:.5e} {} {}",
                r.mode, r.max_new, s.temperature, s.top_p, s.top_k, s.seed
            )
            .unwrap();
            if penalties {
                write!(
                    line,
                    " {:.5e} {:.5e} {:.5e} {:.5e}",
                    s.presence_penalty, s.frequency_penalty, s.repetition_penalty, s.min_p
                )
                .unwrap();
            }
            if history {
                write!(line, " {}", r.history).unwrap();
            }
            if resume {
                write!(line, " {}", r.draws).unwrap();
            }
        } else {
            if r.draws != 0 {
                return Err(InvalidRequest("draw offset without sampling".into()));
            }
            write!(line, " {} {}", r.mode, r.max_new).unwrap();
        }
        line.push(' ');
        csv(&mut line, r.stops);
        line.push(' ');
        if prefix > 0 {
            let mut crc = crc32fast::Hasher::new();
            // The native CRC covers little-endian i64s. Batch updates on the stack.
            let mut packed = [[0u8; 8]; 256];
            for part in r.prompt[..prefix].chunks(packed.len()) {
                for (slot, &id) in packed.iter_mut().zip(part) {
                    *slot = u64::from(id).to_le_bytes();
                }
                crc.update(packed[..part.len()].as_flattened());
            }
            write!(line, "{prefix} {:08x} ", crc.finalize()).unwrap();
        }
        csv(&mut line, &r.prompt[prefix..]);
        line.push('\n');
        Ok((line, resume))
    }

    /// Deliver (token ID, RNG draw, end of the accepted native record).
    pub async fn generate<F: Future<Output = bool> + Send>(
        &mut self,
        request: Generation<'_>,
        cancel: &CancellationToken,
        mut on_token: impl FnMut(u32, bool, bool) -> F + Send,
    ) -> Result<Stats, EngineError> {
        let mut retry_pipe = true;
        loop {
            if cancel.is_cancelled() {
                return Err(Cancelled(0));
            }
            if let Some(p) = &mut self.process
                && p.child.try_wait()?.is_some()
            {
                p.drain().await;
                self.process = None;
            }
            if self.process.is_none() {
                self.start(cancel.cancelled()).await?;
            }
            let mut prefix = 0;
            if request.images.is_empty() && self.previous.len() >= 64 {
                prefix = self
                    .previous
                    .iter()
                    .zip(request.prompt)
                    .take_while(|(a, b)| a == b)
                    .count();
                if prefix < 64 {
                    prefix = 0;
                }
            }
            let (line, resume) = self.command(&request, prefix)?;
            // A dropped request future must never put a half-read pipe back in circulation.
            let mut process = self.process.take().expect("started worker");
            self.previous.clear();
            let sent = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(Cancelled(0)),
                sent = timeout(self.timeout, process.send(request.images, &line)) =>
                    sent.map_err(|_| Server("engine write timed out".into()))?,
            };
            if let Err(err) = sent {
                process.kill().await;
                if retry_pipe && err.kind() == io::ErrorKind::BrokenPipe {
                    retry_pipe = false;
                    continue;
                }
                return Err(err.into());
            }
            if self.has("delta_prompt") {
                self.previous.extend_from_slice(request.prompt);
            }
            let result = self
                .receive(&mut process, request.max_new, resume, cancel, &mut on_token)
                .await;
            *self.info.borrow().live.lock().unwrap() = None;
            if result.is_err() {
                self.previous.clear();
            }
            // An IMG error can leave the subsequent GEN response queued behind it.
            if matches!(result, Err(Server(_)))
                || (!request.images.is_empty() && matches!(result, Err(InvalidRequest(_))))
            {
                process.kill().await;
            } else if process.child.id().is_some() {
                self.process = Some(process);
            }
            if prefix > 0 && matches!(&result, Err(InvalidRequest(e)) if e == "prefix_mismatch") {
                continue;
            }
            return result;
        }
    }

    async fn receive<F: Future<Output = bool> + Send>(
        &mut self,
        process: &mut Process,
        max_new: usize,
        resume: bool,
        cancel: &CancellationToken,
        on_token: &mut (impl FnMut(u32, bool, bool) -> F + Send),
    ) -> Result<Stats, EngineError> {
        let mut buf = Vec::new();
        let mut count = 0;
        let mut draining = false;
        // Bound the whole drain, even when an uninterruptible worker keeps
        // emitting tokens after a stop string, loop guard or disconnect.
        let grace = self.timeout.min(Duration::from_secs(2));
        let mut timer = std::pin::pin!(tokio::time::sleep(Duration::ZERO));
        let mut diagnostic = None;
        loop {
            buf.clear();
            let line = loop {
                tokio::select! {
                    biased;
                    _ = &mut timer, if draining => {
                        if cancel.is_cancelled() {
                            return Err(Server("worker failed to stop after cancellation".into()));
                        }
                        self.previous.clear();
                        process.kill().await;
                        return Ok(Stats { completion_tokens: count, ..Stats::default() });
                    }
                    _ = cancel.cancelled(), if !draining => {
                        draining = true;
                        self.signal(process);
                        timer.as_mut().reset(tokio::time::Instant::now() + grace);
                    }
                    line = process.line(&mut buf, self.timeout) => break line?,
                }
            };
            let (kind, rest) = line.split_once(' ').unwrap_or((line, ""));
            if draining {
                match kind {
                    "CANCEL_STATS" if self.tagged() => {
                        if let Some((id, values)) = rest.split_once(' ')
                            && id.parse().ok() == Some(self.request_id)
                        {
                            diagnostic = stats(values);
                        }
                        continue;
                    }
                    "CANCELLED" if self.tagged() && rest.parse().ok() == Some(self.request_id) => {}
                    "DONE" => diagnostic = stats(rest),
                    "ERR" => {}
                    _ => continue,
                }
                self.previous.clear();
                if cancel.is_cancelled() {
                    return Err(Cancelled(count));
                }
                // Speculative overshoot is not timed output for the accepted prefix.
                let mut result = diagnostic.unwrap_or_default();
                if result.completion_tokens != count {
                    result.completion_tokens = count;
                    result.decode_tps = 0.0;
                }
                return Ok(result);
            }
            match kind {
                "DONE" => {
                    return stats(rest)
                        .filter(|s| s.completion_tokens == count)
                        .ok_or_else(|| Server("invalid engine DONE record".into()));
                }
                // Only a rejected prefix before any output can safely be replayed.
                "ERR" if count > 0 && rest == "prefix_mismatch" => {
                    return Err(Server("late prefix mismatch".into()));
                }
                "ERR" => return Err(InvalidRequest(rest.to_owned())),
                "CANCELLED" if self.tagged() && rest.parse().ok() == Some(self.request_id) => {
                    return Err(Cancelled(count));
                }
                "T" | "TR" => {
                    let bad = || Server("invalid engine token record or draw mask".into());
                    let (mask, ids) = match (kind, resume) {
                        ("TR", true) => rest.split_once(' ').ok_or_else(bad)?,
                        ("T", false) => ("", rest),
                        _ => return Err(bad()),
                    };
                    let ids = ids
                        .split(',')
                        .map(str::parse::<u32>)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| bad())?;
                    if resume
                        && (mask.len() != ids.len()
                            || !mask.bytes().all(|b| b == b'0' || b == b'1'))
                    {
                        return Err(bad());
                    }
                    let accepted = ids.len().min(max_new - count);
                    let received = std::time::Instant::now();
                    for (index, id) in ids.into_iter().enumerate() {
                        let drew = resume && mask.as_bytes()[index] == b'1';
                        let keep = if count < max_new {
                            count += 1;
                            if index + 1 == accepted {
                                let info = self.info.borrow();
                                info.live.lock().unwrap().get_or_insert((received, 0)).1 = count;
                            }
                            tokio::select! {
                                biased;
                                _ = cancel.cancelled() => false,
                                keep = on_token(id, drew, index + 1 == accepted) => keep,
                            }
                        } else {
                            false
                        };
                        if !keep {
                            self.signal(process);
                            draining = true;
                            timer.as_mut().reset(tokio::time::Instant::now() + grace);
                            break;
                        }
                    }
                }
                _ => {} // Native diagnostics may share stdout.
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::ready;

    fn request(prompt: &[u32]) -> Generation<'_> {
        Generation {
            prompt,
            mode: "nospec",
            max_new: 8,
            stops: &[],
            sampling: None,
            history: 0,
            draws: 0,
            images: &[],
        }
    }

    async fn fixture(script: &str) -> Worker {
        let python = if cfg!(windows) { "python" } else { "python3" };
        let mut worker = Worker::spawn(
            [python, "-I", "-S", "-u", "-c", script]
                .map(str::to_owned)
                .into(),
        )
        .await
        .unwrap();
        worker.timeout = Duration::from_secs(3);
        worker
    }

    #[test]
    fn config_requires_a_matching_snapshot() {
        let mut info = WorkerInfo::default();
        info.iq_config("dflash2 192 1 ram");
        assert!(info.fields.is_null());
        info = WorkerInfo::iq(&format!(
            "rust - - - bf16 0 128 0 off 1 8.6 {}",
            "a".repeat(32)
        ))
        .unwrap();
        let before = info.fields.clone();
        for invalid in [
            "off 123 0 ram",
            "dflash2 123 1",
            "dflash2 -1 1 ram",
            "other 123 1 ram",
            "dflash2 123 1 ram /private",
            "dflash2 123 2 direct",
        ] {
            info.iq_config(invalid);
            assert_eq!(info.fields, before);
        }
        info.iq_config("dflash2 0 0 direct");
        assert_eq!(info.fields["drafter"], "dflash2");
        assert_eq!(info.fields["expert_profile"], false);
        assert_eq!(info.fields["vram_reserve_mib"], 0);
        assert_eq!(info.fields["ple_io"], "direct");
    }

    #[tokio::test]
    async fn worker_snapshot_tracks_restarts() {
        let mut worker = fixture("print('version: first\\nTARNIK_IQ_V1 cpp - - - int8 0 256 3 cpu 1 8.6 ' + 'a'*32 + '\\nTARNIK_IQ_CONFIG_V1 dflash2 192 1 ram\\nREADY'); input()").await;
        let info = worker.info();
        assert_eq!(info.borrow().fields["prefix_cache_slots"], 3);
        assert_eq!(info.borrow().fields["drafter"], "dflash2");
        worker.stop().await;
        assert!(info.borrow().fields.is_null());
        *worker.cmd.last_mut().unwrap() = "print('version: second\\nREADY'); input()".into();
        worker.start(std::future::pending()).await.unwrap();
        assert_eq!(info.borrow().version, "second");
        assert!(info.borrow().gpu_uuid.is_none());
        assert!(info.borrow().fields.is_null());
        worker.stop().await;
    }

    #[tokio::test]
    async fn exlr8_worker_must_match_the_selected_tokenizer() {
        let python = if cfg!(windows) { "python" } else { "python3" };
        for (name, nano) in [("Qwen4 v3-32g", false), ("Mistral 5 Nano k1p5", true)] {
            let script =
                format!("print('version: tarnik-exlr8 0.1.0 {name} CPU\\nREADY'); input()");
            let cmd: Vec<_> = [python, "-I", "-S", "-u", "-c", &script]
                .map(str::to_owned)
                .into();
            let start = |mode| Worker::spawn_until(cmd.clone(), None, mode, std::future::pending());
            assert!(matches!(start(!nano).await, Err(Server(e)) if e.contains("--mistral-nano")));
            start(nano).await.unwrap().stop().await;
        }
    }

    #[tokio::test]
    async fn sampling_delta_retry_preserves_history_seed_and_draws() {
        let mut worker = fixture(
            r#"
import os, struct, zlib
assert 'QWEN4_API_KEY' not in os.environ
print('version: fixture')
print('CAPS delta_prompt sample_penalties sample_history sample_rng_resume')
print('READY')
first = input().split()
assert first[0] == 'GEN_SPCR' and first[11:14] == ['0', '0', '-']
print('TR 01 65,66\nDONE 2 100 10 1 reused=0 prefilled=513 prefill_ms=2.5 decode_ms=1')
delta = input().split()
assert delta[0] == 'GEN_DSPCR' and delta[11:15] == ['2', '1', '-', '513']
assert int(delta[15],16) == zlib.crc32(struct.pack('<513q', *range(513)))
assert delta[-1] == '65,66'
print('ERR prefix_mismatch')
retry = input().split()
assert retry[0] == 'GEN_SPCR' and retry[1:14] == delta[1:14]
assert retry[-1] == first[-1] + ',65,66'
print('TR 1 67\nDONE 1')
assert input() == 'QUIT'
"#,
        )
        .await;
        assert_eq!(worker.version, "fixture");
        assert!(worker.supports_rng_resume());
        let sampling = Sampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            seed: u64::MAX,
            presence_penalty: 0.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            min_p: 0.0,
        };
        let mut prompt: Vec<u32> = (0..513).collect();
        let mut got = Vec::new();
        for (history, draws) in [(0, 0), (2, 1)] {
            let req = Generation {
                history,
                draws,
                sampling: Some(&sampling),
                ..request(&prompt)
            };
            let stats = worker
                .generate(req, &CancellationToken::new(), |id, drew, last| {
                    got.push((id, drew, last));
                    ready(true)
                })
                .await
                .unwrap();
            if history == 0 {
                assert_eq!(stats.prefill_ms, Some(2.5));
                assert_eq!(stats.prefilled, Some(513));
                prompt.extend([65, 66]);
            }
        }
        assert_eq!(
            got,
            [(65, false, false), (66, true, true), (67, true, true)]
        );
        worker.stop().await;
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn stop_and_disconnect_drain_matching_id_before_reuse() {
        let mut worker = fixture(
            r#"
import os, select
fd = int(os.environ['QWEN4_CANCEL_FD'])
assert not os.get_blocking(fd)
print('CAPS cancel_id delta_prompt\nREADY')
for n in (1,2):
    assert input().startswith(f'REQ {n} GEN nospec ')
    print('T 1,2')
    assert select.select([fd],[],[],2)[0] and os.read(fd,100) == f'{n}\n'.encode()
    print('CANCELLED 99\nT 99')
    print(f'CANCEL_STATS {n} 2 100 10 1\nCANCELLED {n}')
assert input() == 'IMG synthetic'
assert input().startswith('REQ 3 GEN nospec ')
print('T 7\nDONE 1')
assert input() == 'QUIT'
"#,
        )
        .await;
        let token = CancellationToken::new();
        let stats = worker
            .generate(request(&[42; 70]), &token, |_, _, _| ready(false))
            .await
            .unwrap();
        assert_eq!(stats.completion_tokens, 1);
        assert_eq!(stats.decode_tps, 0.0);
        let result = worker
            .generate(request(&[42; 70]), &token, |_, _, _| {
                token.cancel();
                std::future::pending()
            })
            .await;
        assert!(matches!(result, Err(Cancelled(1))));
        let req = Generation {
            images: &[b"IMG synthetic".to_vec()],
            ..request(&[42; 70])
        };
        worker
            .generate(req, &CancellationToken::new(), |id, _, _| {
                assert_eq!(id, 7);
                ready(true)
            })
            .await
            .unwrap();
        worker.stop().await;
    }

    #[tokio::test]
    async fn early_stop_bounds_the_whole_drain_and_restarts_without_delta() {
        let mut worker = fixture(
            r#"
import time
print('CAPS delta_prompt\nREADY')
cmd = input()
assert cmd.startswith('GEN nospec ')
if cmd.endswith(',2'):
    print('T 9\nDONE 1')
    assert input() == 'QUIT'
else:
    print('T 7,8')
    for _ in range(6):
        time.sleep(.08)
        print('T 42')
    print('DONE 8 100 10 1')
"#,
        )
        .await;
        worker.timeout = Duration::from_millis(250);
        let mut prompt = [1; 65];
        let token = CancellationToken::new();
        let stats = worker
            .generate(request(&prompt), &token, |id, _, _| ready(id != 8))
            .await
            .unwrap();
        assert_eq!(stats.completion_tokens, 2);
        assert_eq!(stats.native_tokens, None);
        assert!(worker.previous.is_empty());
        assert!(worker.process.is_none());
        worker.timeout = Duration::from_secs(3);
        prompt[64] = 2;
        let next = worker
            .generate(request(&prompt), &token, |id, _, _| {
                assert_eq!(id, 9);
                ready(true)
            })
            .await
            .unwrap();
        assert_eq!(next.completion_tokens, 1);
        worker.stop().await;
    }

    #[tokio::test]
    async fn partial_timeout_and_malformed_output_restart_cleanly() {
        let mut worker = fixture(
            r#"
import sys, time
print('READY')
for cmd in sys.stdin:
    if cmd == 'QUIT\n': break
    if cmd.endswith(' 1\n'):
        print('T 4',end='')
        time.sleep(10)
    elif cmd.endswith(' 2\n'): print('TR 101 8\nDONE 1')
    elif cmd.endswith(' 3\n'): print('ERR missing_dflash')
    else: print('T 4\nDONE 1')
"#,
        )
        .await;
        let cancel = CancellationToken::new();
        worker.timeout = Duration::from_millis(150);
        for prompt in [1, 2, 3, 4] {
            let result = worker
                .generate(request(&[prompt]), &cancel, |_, _, _| ready(true))
                .await;
            match prompt {
                1 | 2 => assert!(matches!(result, Err(Server(_)))),
                3 => assert!(matches!(result, Err(InvalidRequest(_)))),
                _ => assert_eq!(result.unwrap().completion_tokens, 1),
            }
            assert_eq!(worker.process.is_some(), prompt >= 3);
            worker.timeout = Duration::from_secs(3);
        }
        worker.stop().await;
    }

    #[tokio::test]
    #[ignore = "set TARNIK_SAMPLE_WORKER to the compiled tests/sample_stream_fixture.cpp"]
    async fn cpp_sample_stream() {
        async fn generate(
            worker: &mut Worker,
            prompt_len: usize,
            seed: u64,
            sizes: &[usize],
        ) -> Vec<u32> {
            let sampling = Sampling {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                seed,
                presence_penalty: 0.5,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                min_p: 0.0,
            };
            let mut prompt = vec![42; prompt_len];
            let mut draws = 0;
            for &max_new in sizes {
                let mut ids = Vec::new();
                let req = Generation {
                    sampling: Some(&sampling),
                    max_new,
                    draws,
                    history: prompt.len() - prompt_len,
                    ..request(&prompt)
                };
                let stats = worker
                    .generate(req, &CancellationToken::new(), |id, drew, _| {
                        draws += drew as usize;
                        ids.push(id);
                        ready(true)
                    })
                    .await
                    .unwrap();
                assert_eq!(stats.completion_tokens, max_new);
                prompt.extend(ids);
            }
            prompt[prompt_len..].to_vec()
        }

        let binary = std::env::var("TARNIK_SAMPLE_WORKER").expect("missing TARNIK_SAMPLE_WORKER");
        let mut worker = Worker::spawn(vec![binary]).await.unwrap();
        assert!(worker.supports_rng_resume());
        worker.timeout = Duration::from_secs(3);
        for n in [1, 63, 64, 70, 8192, 32768] {
            for seed in [0, 42, u64::MAX, (-42i64) as u64] {
                let expected = generate(&mut worker, n, seed, &[100]).await;
                for split in [1, 2, 9, 19, 50, 99] {
                    assert_eq!(
                        expected,
                        generate(&mut worker, n, seed, &[split, 100 - split]).await
                    );
                }
            }
        }
        #[cfg(target_os = "linux")]
        {
            let expected = generate(&mut worker, 70, 42, &[100]).await;
            for _ in 0..30 {
                let token = CancellationToken::new();
                let timer = token.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(12)).await;
                    timer.cancel();
                });
                let result = worker
                    .generate(request(&[88; 70]), &token, |_, _, _| async {
                        panic!("cancelled prefill emitted a token")
                    })
                    .await;
                assert!(matches!(result, Err(Cancelled(0))));
                assert_eq!(expected, generate(&mut worker, 70, 42, &[9, 91]).await);
            }
        }
        worker.stop().await;
    }
}
