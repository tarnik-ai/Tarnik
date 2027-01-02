//! Local, opt-in Rust HTTP frontend for the existing Tarnik native worker.
mod cors;
mod info;
mod search;
use axum::{
    Json, Router,
    body::{Body, Bytes, to_bytes},
    extract::{ConnectInfo, Request, State},
    http::{HeaderMap, Method, StatusCode, header, uri::Authority},
    response::{Html, IntoResponse, Response},
};
use clap::CommandFactory;
use cors::{Cors, Origin};
use futures_util::stream;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use tarnik_server::{
    device::Device,
    diagnostics,
    engine::{EngineError, Worker, WorkerInfo},
    generate::{Input, Runtime, Sender, Tokens, nano::Nano},
    launch::{Args, Launch},
    media, messages,
    options::{Api, Options},
    tokenizer::Tokenizer,
};
use tokio::{
    net::TcpListener,
    sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore, mpsc},
    time::timeout,
};
use tokio_util::sync::CancellationToken;

enum Text {
    Qwen(Box<(Tokenizer, Tokens)>),
    Nano(Box<Nano>),
}

struct Server {
    args: Args,
    cors: Cors,
    launch: Launch,
    address: SocketAddr,
    text: Text,
    worker: AsyncMutex<Worker>,
    info: tokio::sync::watch::Receiver<WorkerInfo>,
    stats: Mutex<info::Stats>,
    device: AsyncMutex<Option<(Instant, tokio::sync::watch::Receiver<WorkerInfo>, Device)>>,
    started: Instant,
    modified: String,
    shutdown: CancellationToken,
    admission: Arc<Semaphore>,
}

fn error(api: Api, code: StatusCode, kind: &str, reason: &str) -> Response {
    let mut body = json!({"error":{"type":kind,"message":reason}});
    if api.anthropic() {
        body["type"] = json!("error");
    }
    (code, Json(body)).into_response()
}

fn invalid(api: Api, reason: &str) -> Response {
    error(
        api,
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        reason,
    )
}

fn local_host(headers: &HeaderMap, peer: SocketAddr, port: u16) -> bool {
    if !peer.ip().to_canonical().is_loopback() || headers.get_all("host").iter().count() != 1 {
        return false;
    }
    let Some(host) = headers.get("host").and_then(|h| h.to_str().ok()) else {
        return false;
    };
    let Ok(authority) = host.parse::<Authority>() else {
        return false;
    };
    if host.contains('@') || authority.port_u16().unwrap_or(80) != port {
        return false;
    }
    let name = authority.host();
    let ip = name.trim_matches(['[', ']']).parse::<IpAddr>();
    (name.eq_ignore_ascii_case("localhost") || ip.is_ok_and(|ip| ip.is_loopback()))
        && (host.eq_ignore_ascii_case(&format!("{name}:{port}"))
            || port == 80 && host.eq_ignore_ascii_case(name))
}

fn has_key(headers: &HeaderMap, key: &str) -> bool {
    if key.trim().is_empty() {
        return false;
    }
    let equals = |name: &str, prefix: &[u8]| {
        headers
            .get(name)
            .and_then(|v| v.as_bytes().strip_prefix(prefix))
            .is_some_and(|v| bool::from(v.ct_eq(key.as_bytes())))
    };
    equals("authorization", b"Bearer ") || equals("x-api-key", b"")
}

async fn handle(
    State(app): State<Arc<Server>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: Request,
) -> Response {
    let origin = app.cors.classify(req.headers());
    let mut res = dispatch(app, peer, req, &origin).await;
    if let Origin::Cross(allow) = origin {
        let h = res.headers_mut();
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, allow);
        h.append(header::VARY, "Origin".parse().unwrap());
        h.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            "GET, POST, OPTIONS".parse().unwrap(),
        );
        h.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            "Authorization, Content-Type, X-Requested-With, x-api-key, anthropic-version"
                .parse()
                .unwrap(),
        );
    }
    res
}

async fn dispatch(app: Arc<Server>, peer: SocketAddr, req: Request, origin: &Origin) -> Response {
    let path = req.uri().path();
    let headers = req.headers();
    let method = req.method();
    let key = has_key(headers, &app.args.api_key);
    let authorized = match origin {
        Origin::Direct => key || local_host(headers, peer, app.address.port()),
        Origin::Cross(_) => key,
        Origin::Denied => false,
    };
    let length = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(0);
    if headers.contains_key(header::TRANSFER_ENCODING)
        || headers.get_all(header::CONTENT_LENGTH).iter().count() > 1
        || method != Method::POST && length != 0
    {
        return invalid(Api::Chat, "Invalid or unsupported request framing");
    }
    if app.args.mistral_nano
        && !matches!(
            path,
            "/chat/completions"
                | "/v1/chat/completions"
                | "/models"
                | "/v1/models"
                | "/health"
                | "/api/health"
                | "/v1/health"
                | "/metrics"
                | "/metrics.json"
                | "/version"
                | "/api/version"
        )
    {
        return error(
            Api::Chat,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Not found",
        );
    }
    // Public UI and liveness responses must not grant anonymous CORS access.
    if method == Method::GET && (key || !matches!(origin, Origin::Cross(_))) {
        match path {
            "/" | "/index.html" => {
                return Html(include_str!("../../tools/chat_ui.html")).into_response();
            }
            "/favicon.ico" => return StatusCode::NO_CONTENT.into_response(),
            "/manifest.webmanifest" => {
                return Json(
                    json!({"name":"Tarnik AI Inference Engine Local Chat","short_name":"Tarnik","start_url":"/",
                "display":"standalone","background_color":"#0a0a0b","theme_color":"#0a0a0b"}),
                )
                .into_response();
            }
            "/health" | "/api/health" | "/v1/health" => {
                return Json(app.health(authorized, key)).into_response();
            }
            _ => {}
        }
    }
    if matches!(origin, Origin::Denied) {
        return error(
            Api::Chat,
            StatusCode::FORBIDDEN,
            "forbidden_error",
            "Origin not allowed",
        );
    }
    if method == Method::OPTIONS {
        return StatusCode::NO_CONTENT.into_response();
    }
    if !authorized {
        return error(
            Api::Chat,
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Unauthorized — include Authorization: Bearer <token>",
        );
    }
    if method == Method::GET {
        return app.get(path, req.uri().query()).await;
    }
    if method != Method::POST {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    let show = path == "/api/show";
    let search = matches!(path, "/v1/search" | "/search");
    let api = match path {
        _ if search || show => Api::Chat,
        "/chat/completions" | "/v1/chat/completions" => Api::Chat,
        "/responses" | "/v1/responses" => Api::Responses,
        "/messages" | "/v1/messages" => Api::Anthropic,
        "/messages/count_tokens" | "/v1/messages/count_tokens" => Api::Count,
        _ => {
            return error(
                Api::Chat,
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "Not found",
            );
        }
    };
    let cap = if show || search {
        65536
    } else {
        64 * 1024 * 1024
    };
    if length > cap {
        return if show {
            invalid(api, "body too large")
        } else {
            error(
                api,
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                "Request body too large",
            )
        };
    }
    let Ok(permit) = app.admission.clone().try_acquire_owned() else {
        return error(
            api,
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "Worker queue full",
        );
    };
    let Ok(Ok(bytes)) = timeout(Duration::from_secs(30), to_bytes(req.into_body(), cap)).await
    else {
        return invalid(api, "Invalid or incomplete request body");
    };
    if length != bytes.len() {
        return invalid(api, "Incomplete request body");
    }
    if show {
        return app.show(&bytes);
    }
    if search {
        let body = if bytes.is_empty() {
            json!({})
        } else if let Ok(v) = serde_json::from_slice(&bytes) {
            v
        } else {
            return invalid(api, "Invalid JSON body");
        };
        return match search::search(body).await {
            Ok(value) => Json(value).into_response(),
            Err(reason) => invalid(api, &reason),
        };
    }
    let app2 = app.clone();
    // Keep the admission slot until CPU and media work actually finishes.
    let prepared = tokio::task::spawn_blocking(move || (app2.prepare(api, bytes), permit)).await;
    let (mut input, permit) = match prepared {
        Ok((Ok(input), permit)) => (input, permit),
        Ok((Err(message), _)) => return invalid(api, &message),
        Err(_) => {
            return error(
                api,
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "Tokenization failed",
            );
        }
    };
    let prompt = input.ids.len();
    if api == Api::Count {
        return Json(json!({"input_tokens":prompt})).into_response();
    }
    let available = app.launch.max_seq.saturating_sub(prompt + 16);
    if available == 0 {
        let param = if api == Api::Responses {
            "input"
        } else {
            "messages"
        };
        let reason = format!(
            "This model's maximum context length is {} tokens. However, your {param} resulted in {prompt} tokens.",
            app.launch.max_seq
        );
        let mut body = json!({"error": {
            "message": reason, "type": "invalid_request_error", "code": "context_length_exceeded"
        }});
        if api.anthropic() {
            body["type"] = json!("error");
        } else {
            body["error"]["param"] = json!(param);
        }
        return (StatusCode::BAD_REQUEST, Json(body)).into_response();
    }
    let limited = input.options.max_tokens > available;
    input.options.max_tokens = input.options.max_tokens.min(available);
    app.run(input, permit, limited).await
}

impl Server {
    fn prepare(&self, api: Api, bytes: Bytes) -> Result<Input, String> {
        let tokenizer = match &self.text {
            Text::Nano(nano) => return nano.prepare(&bytes, &self.args),
            Text::Qwen(qwen) => &qwen.0,
        };
        let mut body: Value =
            serde_json::from_slice(&bytes).map_err(|e| format!("Invalid JSON body: {e}"))?;
        drop(bytes);
        let (mut msgs, tools) = messages::convert(api.name(), &mut body)?;
        let options = Options::parse(
            api,
            &body,
            &self.args,
            self.launch.sampling,
            self.launch.track == "metal",
        )?;
        drop(body);
        if api == Api::Count && msgs.is_empty() {
            return Ok(Input {
                options,
                ids: vec![],
                images: vec![],
                tools,
            });
        }
        let media = media::prepare(&mut msgs, self.launch.vision)?;
        let msgs = messages::normalize(msgs)?;
        let prompt = tokenizer.render(
            &msgs,
            &tools,
            options.enable_thinking,
            options.effort.as_deref(),
            options.preserve_thinking,
        )?;
        let mut ids = tokenizer.encode(&prompt)?;
        let pad = tokenizer.token_id("<|image_pad|>").unwrap_or(248056);
        let images = media.expand(&mut ids, pad, |text| tokenizer.encode(text))?;
        if ids.is_empty() && api != Api::Count {
            return Err("empty tokenized prompt".into());
        }
        Ok(Input {
            options,
            ids,
            images,
            tools,
        })
    }

    async fn run(
        self: Arc<Self>,
        input: Input,
        permit: OwnedSemaphorePermit,
        limited: bool,
    ) -> Response {
        let api = input.options.api;
        let prompt = input.ids.len();
        let stream = input.options.stream;
        let cancel = self.shutdown.child_token();
        let guard = cancel.clone().drop_guard();
        let (tx, rx) = mpsc::channel::<Vec<u8>>(8);
        self.stats.lock().unwrap().begin();
        // The task owns the pipe until cancellation has drained its terminal record.
        let task = tokio::spawn(async move {
            let _permit = permit;
            let mut result = self.generate(input, stream.then_some(&tx), &cancel).await;
            if let Ok((_, report)) = &mut result
                && limited
                && report.stop_reason == "max_tokens"
            {
                report.stop_reason = "context_limit";
            }
            self.stats.lock().unwrap().end(prompt, &result);
            if stream
                && let Err(e) = &result
                && !cancel.is_cancelled()
            {
                let kind = if api.anthropic() {
                    "api_error"
                } else {
                    "server_error"
                };
                let mut payload = json!({"error":{"message":e.to_string(),"type":kind}});
                let event = if api == Api::Chat {
                    format!("data: {payload}\n\n")
                } else {
                    payload["type"] = json!("error");
                    format!("event: error\ndata: {payload}\n\n")
                };
                let _ = timeout(Duration::from_secs(5), tx.send(event.into_bytes())).await;
            }
            result.map(|(json, _)| json)
        });
        if stream {
            let body = stream::unfold((rx, guard), |(mut rx, guard)| async move {
                rx.recv()
                    .await
                    .map(|bytes| (Ok::<_, Infallible>(Bytes::from(bytes)), (rx, guard)))
            });
            return (
                [
                    (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
                    (header::CACHE_CONTROL, "no-cache"),
                ],
                Body::from_stream(body),
            )
                .into_response();
        }
        let result = task.await;
        drop(guard);
        match result {
            Ok(Ok(json)) => Json(json).into_response(),
            Ok(Err(e)) => {
                let (status, kind, msg) = describe(&e);
                error(api, status, kind, msg)
            }
            Err(_) => error(
                api,
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "Generation task failed",
            ),
        }
    }

    async fn generate(
        &self,
        input: Input,
        tx: Option<&Sender>,
        cancel: &CancellationToken,
    ) -> Result<(Value, tarnik_server::reply::Report), EngineError> {
        let mut worker = tokio::select! {
            biased;
            _=cancel.cancelled()=>return Err(EngineError::Cancelled(0)),
            worker=self.worker.lock()=>worker,
        };
        let (tokenizer, tokens) = match &self.text {
            Text::Nano(nano) => return nano.generate(&mut worker, input, tx, cancel).await,
            Text::Qwen(qwen) => qwen.as_ref(),
        };
        let runtime = Runtime {
            args: &self.args,
            tokenizer,
            tokens,
        };
        runtime.generate(&mut worker, input, tx, cancel).await
    }
}

fn describe(err: &EngineError) -> (StatusCode, &'static str, &str) {
    match err {
        EngineError::InvalidRequest(msg) => (StatusCode::BAD_REQUEST, "invalid_request_error", msg),
        EngineError::Server(msg) => (StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg),
        EngineError::Cancelled(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "Generation cancelled",
        ),
    }
}

async fn shutdown(watch_stdin: bool) {
    if !watch_stdin {
        return signal().await;
    }
    // A private pipe also closes when the desktop launcher crashes. A detached
    // reader keeps the runtime free to finish shutdown after an OS signal.
    let (closed, eof) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
        let _ = closed.send(());
    });
    tokio::select! { _ = signal() => (), _ = eof => () }
}

async fn signal() {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("SIGTERM");
        tokio::select! {_=term.recv()=>(),_=tokio::signal::ctrl_c()=>()}
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn open_chat(mut address: SocketAddr) {
    if address.ip().is_unspecified() {
        address.set_ip(if address.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        });
    }
    let url = format!("http://{address}");
    #[cfg(not(windows))]
    {
        use std::process::Stdio;
        let opener = if cfg!(target_os = "macos") {
            "open"
        } else if ["DISPLAY", "WAYLAND_DISPLAY"]
            .iter()
            .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
        {
            "xdg-open"
        } else {
            return;
        };
        if std::process::Command::new(opener)
            .env_remove("TARNIK_API_KEY")
            .env_remove("QWEN4_API_KEY")
            .arg(&url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return;
        }
    }
    #[cfg(windows)]
    {
        use std::ptr::{null, null_mut};
        use windows_sys::Win32::{
            System::Com::{
                COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize,
            },
            UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL},
        };
        let wide: Vec<_> = url.encode_utf16().chain([0]).collect();
        // SAFETY: use COM on this dedicated thread only. The URL is a terminated
        // UTF-16 string built from the bound socket, with no shell arguments.
        unsafe {
            if CoInitializeEx(
                null(),
                (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
            ) >= 0
            {
                let result = ShellExecuteW(
                    null_mut(),
                    null(),
                    wide.as_ptr(),
                    null(),
                    null(),
                    SW_SHOWNORMAL,
                );
                CoUninitialize();
                if result as isize > 32 {
                    return;
                }
            }
        }
    }
    diagnostics::line(format_args!(
        "[serve] cannot open chat automatically, visit {url}"
    ));
}

async fn serve(mut args: Args) -> Result<(), String> {
    let ip = args.bind_ip().await?;
    let cors = Cors::parse(
        args.cors.as_deref(),
        &args.host,
        !args.api_key.trim().is_empty(),
    )?;
    let mut launch = args.resolve().await?;
    args.model_id = launch.model_id(&args);
    let nano = args
        .mistral_nano
        .then(|| Nano::load(&launch.tokenizer))
        .transpose()?;
    if args.validate_models {
        launch.preflight()?;
    }
    if args.dry_run {
        let mut plan = launch.preview(args.engine_cmd.is_some());
        plan["model_id"] = json!(args.model_id);
        if args.mistral_nano {
            plan["track"] = json!(launch.track);
            plan["model"] = json!(args.model_id);
            plan["mode"] = json!(args.mode);
        }
        if args.validate_models {
            plan["validated_model_headers"] = json!(true);
        }
        println!(
            "{}",
            if args.json {
                plan.to_string()
            } else {
                format!("{plan:#}")
            }
        );
        return Ok(());
    }
    let mut port = args.port;
    let listener = loop {
        match TcpListener::bind((ip, port)).await {
            Ok(l) => break l,
            Err(e)
                if args.auto_port
                    && port < args.port.saturating_add(15)
                    && e.kind() == std::io::ErrorKind::AddrInUse =>
            {
                port += 1
            }
            Err(e) => return Err(format!("cannot bind {ip} port {port}: {e}")),
        }
    };
    let address = listener.local_addr().map_err(|e| e.to_string())?;
    let text = if let Some(nano) = nano {
        Text::Nano(Box::new(nano))
    } else {
        let tokenizer = Tokenizer::load(&launch.tokenizer)?;
        let tokens = Tokens::new(&tokenizer, &args)?;
        Text::Qwen(Box::new((tokenizer, tokens)))
    };
    let cmd = std::mem::take(&mut launch.argv);
    // Capture the resolved settings before `args`/`launch` move into `Server`.
    let mut config = serde_json::to_value(&args).unwrap_or_else(|_| json!({}));
    config["api_key_set"] = json!(!args.api_key.trim().is_empty());
    config["cors"] = json!(args.cors);
    config["launch_argv"] = json!(cmd);
    let mut stop = Box::pin(shutdown(args.shutdown_on_stdin_close));
    let worker =
        match Worker::spawn_until(cmd, launch.device.clone(), args.mistral_nano, &mut stop).await {
            Ok(worker) => worker,
            Err(EngineError::Cancelled(_)) => return Ok(()),
            Err(e) => return Err(e.to_string()),
        };
    let info = worker.info();
    let shutdown = CancellationToken::new();
    let app = Arc::new(Server {
        args,
        cors,
        launch,
        address,
        text,
        worker: AsyncMutex::new(worker),
        info,
        stats: Mutex::default(),
        device: AsyncMutex::default(),
        started: Instant::now(),
        modified: time::OffsetDateTime::now_utc()
            .replace_nanosecond(0)
            .unwrap()
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap(),
        shutdown: shutdown.clone(),
        admission: Arc::new(Semaphore::new(16)),
    });
    let router = Router::new().fallback(handle).with_state(app.clone());
    if app.args.open {
        // A desktop opener may block until the browser closes.
        std::thread::spawn(move || open_chat(address));
    }
    diagnostics::line(format_args!(
        "[serve] Tarnik AI Inference Engine listening on http://{address} ({})",
        app.version()
    ));
    // One resolved setting per line, ending in a trailing backslash, so the
    // block diffs and pastes cleanly. Secrets stay out via serde(skip).
    match serde_json::to_string_pretty(&config) {
        Ok(pretty) => {
            let lines: Vec<_> = pretty.lines().collect();
            let last = lines.len().saturating_sub(1);
            for (i, setting) in lines.iter().enumerate() {
                let tail = if i == last { "" } else { " \\" };
                diagnostics::line(format_args!("[config] {setting}{tail}"));
            }
        }
        Err(_) => diagnostics::line(format_args!("[config] {{}}")),
    }
    let server = axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        stop.await;
        shutdown.cancel();
    });
    // A client that has stopped reading cannot finish a graceful HTTP drain.
    let result = tokio::select! {
        result = server => result,
        _ = async {
            app.shutdown.cancelled().await;
            tokio::time::sleep(Duration::from_secs(3)).await;
        } => Ok(()),
    };
    let _ = timeout(Duration::from_secs(7), async {
        app.worker.lock().await.stop().await
    })
    .await;
    result.map_err(|e| e.to_string())
}

fn preview_error(code: &str, message: &str) {
    // Never echo values from clap, TOML, or an opaque worker command.
    let command = Args::command();
    let option = message.split_whitespace().find_map(|word| {
        let flag = word.trim_start_matches(['\'', '"']).strip_prefix("--")?;
        let name = flag
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
            .next()?;
        command
            .get_arguments()
            .any(|arg| arg.get_long() == Some(name))
            .then(|| format!("--{name}"))
    });
    let message = if message.starts_with("model validation failed: --model") {
        "model validation failed: --model"
    } else {
        "Invalid launch configuration"
    };
    eprintln!(
        "{}",
        json!({"schema_version":1,"error":{"code":code,"option":option,"message":message}})
    );
}

#[tokio::main]
async fn main() {
    let argv: Vec<_> = std::env::args_os().collect();
    let preview = argv.iter().any(|v| v == "--dry-run") && argv.iter().any(|v| v == "--json");
    let args = Args::try_parse_with_config_from(argv).unwrap_or_else(|e| {
        if preview && e.use_stderr() {
            preview_error("arguments", &e.to_string());
            std::process::exit(2);
        }
        e.exit()
    });
    if !args.dry_run
        && !args.no_log_file
        && !args.log_file.is_empty()
        && let Err(e) = diagnostics::open(args.log_file.as_ref())
    {
        diagnostics::line(format_args!(
            "[serve] cannot open log file, using stderr only ({e})"
        ));
    }
    if let Err(e) = serve(args).await {
        if preview {
            preview_error("resolution", &e);
        } else {
            diagnostics::line(format_args!("Tarnik: {e}"));
        }
        std::process::exit(1);
    }
}
