//! Discovery and accounting from the selected worker and completed requests.
use crate::Server;
use axum::{
    Json,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::fmt::Write;
use std::time::{Duration, Instant};
use tarnik_server::{device, engine::EngineError, reply::Report};

const LEGACY: &str = "Qwen4-35B-A3B";

#[derive(Default)]
pub struct Stats {
    requests: u64,
    active: usize,
    prompt: usize,
    output: usize,
    decode: usize,
    prompt_seconds: f64,
    decode_seconds: f64,
    timed_decode_steps: usize,
    timed_decode_seconds: f64,
    last: Report,
}

impl Stats {
    pub fn begin(&mut self) {
        self.requests += 1;
        self.active += 1;
    }
    pub fn end(&mut self, prompt: usize, result: &Result<(Value, Report), EngineError>) {
        self.active -= 1;
        self.prompt += prompt;
        self.last = match result {
            Ok((_, report)) => report.clone(),
            Err(EngineError::Cancelled(count)) => Report {
                prompt,
                completion: *count,
                finish_reason: "cancelled",
                stop_reason: "client_disconnect",
                details: json!({"timing_complete": false}),
                ..Default::default()
            },
            Err(_) => Report {
                prompt,
                finish_reason: "error",
                stop_reason: "error",
                ..Default::default()
            },
        };
        self.timed_decode_steps += self.last.timed_decode_steps;
        self.timed_decode_seconds += self.last.timed_decode_seconds;
        self.output += self.last.completion;
        self.decode += self.last.completion.saturating_sub(1);
        self.prompt_seconds += self.last.details["prompt_ms"].as_f64().unwrap_or(0.) / 1000.;
        self.decode_seconds += self.last.details["predicted_ms"].as_f64().unwrap_or(0.) / 1000.;
    }

    fn prometheus(&self) -> String {
        let mut text = String::new();
        let mut emit = |name: &str, kind: &str, value: f64| {
            writeln!(text, "# TYPE {name} {kind}\n{name} {value}").unwrap();
        };
        let mut metric = |name: &str, kind: &str, value: f64| {
            emit(&format!("llamacpp:{name}"), kind, value);
        };
        metric("prompt_tokens_total", "counter", self.prompt as f64);
        metric("tokens_predicted_total", "counter", self.output as f64);
        metric("prompt_seconds_total", "counter", self.prompt_seconds);
        metric(
            "tokens_predicted_seconds_total",
            "counter",
            self.decode_seconds,
        );
        metric("n_decode_total", "counter", self.decode as f64);
        metric("requests_total", "counter", self.requests as f64);
        metric("requests_processing", "gauge", self.active as f64);
        metric(
            "requests_deferred",
            "gauge",
            self.active.saturating_sub(1) as f64,
        );
        metric(
            "n_busy_slots_per_decode",
            "gauge",
            self.active.min(1) as f64,
        );
        if let Some(rate) = self.last.prefill {
            metric("prompt_tokens_seconds", "gauge", rate);
        }
        if let Some(rate) = self.last.decode {
            metric("predicted_tokens_seconds", "gauge", rate);
        }
        emit(
            "tarnik_timed_decode_steps_total",
            "counter",
            self.timed_decode_steps as f64,
        );
        emit(
            "tarnik_timed_decode_seconds_total",
            "counter",
            self.timed_decode_seconds,
        );
        let last = &self.last;
        for (key, name) in [
            ("timing_complete", "tarnik_last_decode_timing_complete"),
            (
                "think_loop_guard_hit",
                "tarnik_last_thinking_loop_guard_hit",
            ),
            (
                "think_budget_exhausted",
                "tarnik_last_thinking_budget_exhausted",
            ),
        ] {
            if let Some(value) = last.details[key].as_bool() {
                emit(name, "gauge", u8::from(value).into());
            }
        }
        if let Some(coverage) = last.coverage() {
            emit(
                "tarnik_last_decode_timing_coverage_ratio",
                "gauge",
                coverage,
            );
        }
        if let Some(rate) = last.scoped_decode() {
            emit(
                &format!(
                    "tarnik_last_{}_decode_tokens_per_second",
                    last.timing_scope()
                ),
                "gauge",
                rate,
            );
        }
        text
    }
}

impl Server {
    fn identity(&self) -> (&'static str, &str) {
        if self.args.mistral_nano {
            ("tarnik", "custom")
        } else {
            ("qwen4_fast", &self.launch.track)
        }
    }

    fn models(&self) -> Vec<&str> {
        let mut ids = vec![self.args.model_id.as_str()];
        if !self.args.mistral_nano && ids[0] != LEGACY {
            ids.push(LEGACY);
        }
        ids
    }

    pub fn health(&self, full: bool, valid_key: bool) -> Value {
        let (service, backend) = self.identity();
        if !full {
            return json!({"status":"ok","service":service});
        }
        let arg = &self.args;
        let plan = &self.launch;
        let custom = arg.engine_cmd.is_some();
        let vision = plan.vision;
        let precision =
            (!custom && plan.track == "nvfp4").then_some(if arg.fp4 { "fp4" } else { "fp6" });
        json!({"status":"ok","service":service,"server":"rust","model":arg.model_id,"max_seq":plan.max_seq,
            "track":plan.track,"backend":backend,"models_dir":(!custom).then_some(&plan.models),
            "precision":precision,"kv":(!custom).then(|| plan.kv()),"host":self.address.ip().to_string(),"api_key_valid":valid_key,
            "mode":arg.mode,"sampling_enabled":plan.sampling,"vision":vision,
            "features":if arg.mistral_nano {vec!["chat"]} else if vision{vec!["search","vision"]}else{vec!["search"]},"pid":std::process::id()})
    }

    pub fn version(&self) -> String {
        let current = self.info.borrow();
        if !current.version.is_empty() {
            current.version.clone()
        } else if self.args.mistral_nano {
            "mistral-nano (unversioned)".into()
        } else {
            "Tarnik AI Inference Engine (unversioned)".into()
        }
    }

    async fn telemetry(&self) -> Value {
        let mut cache = self.device.lock().await;
        // The watch version changes even when a replacement worker uses the same GPU.
        let mut rx = self.info.clone();
        let mut worker = rx.borrow_and_update().clone();
        if self.args.mistral_nano
            || (worker.gpu_uuid.is_none()
                && !matches!(self.launch.track.as_str(), "metal" | "nvfp4"))
        {
            *cache = None;
        } else if cache.as_ref().is_none_or(|(at, snapshot, _)| {
            snapshot.has_changed().unwrap_or(true) || at.elapsed() >= Duration::from_secs(2)
        }) {
            let metal = self.launch.track == "metal" || cfg!(target_os = "macos");
            let gpu = device::telemetry(
                metal,
                self.launch.device.as_deref(),
                worker.gpu_uuid.as_deref(),
            )
            .await;
            if rx.has_changed().unwrap_or(true) {
                *cache = None;
                worker = rx.borrow().clone();
            } else {
                *cache = Some((Instant::now(), rx, gpu));
            }
        }
        if let Ok(mut idle) = self.worker.try_lock()
            && !idle.is_running()
        {
            *cache = None;
            worker = Default::default();
        }
        let stats = self.stats.lock().unwrap();
        let last = &stats.last;
        let (service, backend) = self.identity();
        let mut v = json!({"status":"ok","service":service,"model":self.args.model_id,
            "backend":backend,"track":self.launch.track,"max_seq":self.launch.max_seq,
            "mode":self.args.mode,"sampling_enabled":self.launch.sampling,
            "sampling_candidate_limit":self.launch.sampling.then_some(64),
            "default_temp":self.args.default_temp.unwrap_or(if self.launch.sampling{1.}else{0.}),
            "default_top_p":(!self.args.mistral_nano).then_some(self.args.default_top_p),
            "default_top_k":(!self.args.mistral_nano).then_some(self.args.default_top_k),
            "default_reasoning_effort":self.args.reasoning_effort,"pid":std::process::id(),
            "uptime_sec":self.started.elapsed().as_secs_f64(),
            "requests_total":stats.requests,"active_requests":stats.active,
            "last_prompt_tokens":last.prompt,"last_completion_tokens":last.completion,
            "last_timing_complete":last.details["timing_complete"],"last_finish_reason":last.finish_reason,
            "last_stop_reason":last.stop_reason,"last_response_id":last.response_id});
        let scope = last.timing_scope();
        v["last_timing_scope"] = json!(scope);
        for key in [
            "timing_coverage_pct",
            "timed_tokens",
            "untimed_tokens",
            "injected_tokens",
            "think_end_reason",
            "think_budget_exhausted",
            "think_loop_guard_hit",
            "think_forced_close",
            "phase1_limit",
        ] {
            if let Some(value) = last.details.get(key) {
                v[format!("last_{key}")] = value.clone();
            }
        }
        if let Some(rate) = last.scoped_decode() {
            v[format!("last_{scope}_decode_tps")] = json!(rate);
            if let Some(accept) = last.accept {
                v[format!("last_{scope}_avg_accept")] = json!(accept);
            }
        }
        if let Some((first, count)) = *worker.live.lock().unwrap() {
            v["live_tokens"] = json!(count);
            let seconds = first.elapsed().as_secs_f64();
            if count > 1 && seconds >= 0.05 {
                v["live_decode_tps"] = json!((count - 1) as f64 / seconds);
            }
        }
        v["server_runtime"] = json!("rust");
        v["model_id"] = json!(self.args.model_id);
        v["model_aliases"] = json!(&self.models()[1..]);
        if !worker.version.is_empty()
            && worker.version != "unknown"
            && worker.version.len() <= 160
            && worker
                .version
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b".-_+".contains(&b))
        {
            v["build_info"] = json!(worker.version);
            v["engine_version"] = json!(worker.version);
        }
        if let Some((_, _, gpu)) = cache.as_ref() {
            if let Some(live) = gpu.live.as_object() {
                v.as_object_mut().unwrap().extend(live.clone());
            }
            let total = (gpu.mib > 0).then_some(gpu.mib);
            v["vram_used_mb"] = json!(gpu.used);
            v["vram_total_mb"] = json!(total);
            v["gpu_vram_used_mb"] = json!(gpu.used);
            v["gpu_vram_total_mb"] = json!(total);
            v["gpu_name"] = json!(gpu.name);
            v["gpu_util_pct"] = json!(gpu.util);
            v["gpu_temp_c"] = json!(gpu.temperature);
            v["memory_type"] = json!(gpu.memory);
        }
        if !self.args.mistral_nano {
            v["reasoning_budget_tokens"] = json!(if self.args.reasoning_effort == "off" {
                0
            } else {
                self.args.thinking_budget
            });
        }
        if let Value::Object(mut fields) = worker.fields {
            if fields.contains_key("dflash_enabled") {
                v["speculative_mode"] = json!(self.args.mode);
                // IQ V1 identifies the complete binding of this single-device worker.
                v["gpu_count"] = json!(worker.gpu_uuid.as_slice().len());
                if self.args.mode == "nospec" {
                    v["spec"] = json!("off");
                    fields.insert("drafter".into(), Value::Null);
                } else if let Some(drafter) = fields.get("drafter") {
                    v["spec"] = drafter.clone();
                }
            }
            v.as_object_mut().unwrap().extend(fields);
        }
        for (k, n) in [
            ("last_prefill_tps", last.prefill),
            ("last_decode_tps", last.decode),
            ("last_avg_accept", last.accept),
        ] {
            if let Some(n) = n {
                v[k] = json!(n);
            }
        }
        v
    }

    fn details(&self) -> Value {
        let quant = match self.launch.track.as_str() {
            "iq3_xxs" => "IQ3_XXS",
            "ud_iq4_xs" => "IQ4_XS",
            other => other,
        };
        json!({"parent_model":"","format":"q4iq","family":"qwen4","families":["qwen4"],"parameter_size":"35B","quantization_level":quant})
    }

    pub fn show(&self, bytes: &[u8]) -> Response {
        let body: Value = serde_json::from_slice(bytes).unwrap_or_default();
        let name = body
            .get("model")
            .unwrap_or(&body["name"])
            .as_str()
            .unwrap_or("")
            .trim();
        if name.is_empty() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":"Invalid request: expected a model name"})),
            )
                .into_response();
        }
        if !self
            .models()
            .iter()
            .any(|&id| id == name || Some(id) == name.strip_suffix(":latest"))
        {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error":format!("model '{name}' not found")})),
            )
                .into_response();
        }
        let mut caps = vec!["completion", "tools", "thinking"];
        if self.launch.vision {
            caps.push("vision");
        }
        Json(json!({"parameters":format!("num_ctx {}",self.launch.max_seq),"details":self.details(),
            "model_info":{"general.architecture":"qwen4","qwen4.context_length":self.launch.max_seq},
            "capabilities":caps})).into_response()
    }

    pub async fn get(&self, path: &str, query: Option<&str>) -> Response {
        let model = &self.args.model_id;
        let max = self.launch.max_seq;
        let vision = self.launch.vision;
        let ids = self.models();
        let value = match path {
            "/version" | "/api/version" => json!({"version":self.version()}),
            "/metrics" => {
                return (
                    [(
                        header::CONTENT_TYPE,
                        "text/plain; version=0.0.4; charset=utf-8",
                    )],
                    self.stats.lock().unwrap().prometheus(),
                )
                    .into_response();
            }
            "/v1/telemetry"
            | "/telemetry"
            | "/metrics.json"
            | "/v1/status"
            | "/api/inference/status"
            | "/api/usage/token"
            | "/server_info"
            | "/get_server_info" => {
                let mut names = form_urlencoded::parse(query.unwrap_or_default().as_bytes())
                    .filter(|(key, _)| matches!(key.as_ref(), "model" | "model_id"))
                    .map(|(_, value)| value);
                if let Some(name) = names.next() {
                    if name.is_empty() || names.any(|other| other != name) {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({"error":"Invalid model selector"})),
                        )
                            .into_response();
                    }
                    if !ids.contains(&name.as_ref()) {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({"error":"Model not loaded"})),
                        )
                            .into_response();
                    }
                }
                self.telemetry().await
            }
            "/props" | "/v1/props" => {
                json!({"default_generation_settings":{"n_ctx":max},"model_alias":model,
                "modalities":{"vision":vision},"build_info":self.version()})
            }
            "/api/ps" => json!({"models":[{"name":model,"model":model,"details":self.details()}]}),
            "/api/tags" => json!({"models":ids.iter().map(|id|json!({"name":id,"model":id,
                "modified_at":self.modified,"details":self.details()})).collect::<Vec<_>>()}),
            "/api/v1/models" => {
                let default = &self.args.reasoning_effort;
                let mut caps = json!({"vision":vision,"trained_for_tool_use":true});
                if default != "xhigh" {
                    caps["reasoning"] =
                        json!({"allowed_options":["off","low","high"],"default":default});
                }
                json!({"models":ids.iter().map(|id|json!({"key":id,"display_name":id,"type":"llm",
                    "loaded_instances":[{"id":model,"config":{"context_length":max}}],"capabilities":caps,
                    "qwen4_fast":{"reasoning":{"allowed_options":["off","low","high","xhigh"],"default":default}}
                })).collect::<Vec<_>>()})
            }
            "/v1/models" | "/models" | "/api/v0/models" => {
                json!({"object":"list","data":ids.iter().map(|id|json!({
                "id":id,"object":"model","created":time::OffsetDateTime::now_utc().unix_timestamp(),
                "owned_by":self.identity().0,"context_length":max,"max_model_len":max})).collect::<Vec<_>>()})
            }
            _ => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error":{"message":"Not found","type":"invalid_request_error"}})),
                )
                    .into_response();
            }
        };
        Json(value).into_response()
    }
}
