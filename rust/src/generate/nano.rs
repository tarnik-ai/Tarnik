//! Greedy text-only Mistral 5 Nano chat via the ordinary GEN protocol.
use super::{
    Args, CancellationToken, EngineError, Generation, Input, Options, Phase, Reply, Report, Sender,
    Value, Worker, send, send_final, timings,
};
use crate::options::Api;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, num::NonZeroU32, path::Path};
use tarnik_tekken::{
    Tekken,
    chat::{Chat, Message, NANO_SHA256, ReasoningEffort},
};

pub struct Nano {
    tokenizer: Tekken,
    eos: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: Option<String>,
    messages: Vec<Message>,
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<NonZeroU32>,
    temperature: Option<f64>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

impl Nano {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("tekken.json");
        let error = |e| format!("{}: {e}", path.display());
        if fs::metadata(&path).map_err(error)?.len() != 33_528_416 {
            return Err("wrong size for Mistral 5 Nano tekken.json".into());
        }
        let bytes = fs::read(&path).map_err(error)?;
        if format!("{:x}", Sha256::digest(&bytes)) != NANO_SHA256 {
            return Err("wrong SHA-256 for Mistral 5 Nano tekken.json".into());
        }
        let tokenizer = Tekken::from_json(&bytes).map_err(error)?;
        let eos = tokenizer
            .special("</s>")
            .filter(|s| s.is_control)
            .ok_or("missing Nano EOS")?
            .rank;
        Ok(Self { tokenizer, eos })
    }

    pub fn prepare(&self, body: &[u8], args: &Args) -> Result<Input, String> {
        let req: Request = serde_json::from_slice(body).map_err(|e| e.to_string())?;
        if req.model.is_some_and(|model| model != args.model_id) {
            return Err("unknown Mistral 5 Nano model".into());
        }
        if req.temperature.unwrap_or_default() != 0. {
            return Err("Mistral 5 Nano supports only temperature 0".into());
        }
        if req.stream_options.is_some() && !req.stream {
            return Err("stream_options requires stream".into());
        }
        let ids = self
            .tokenizer
            .encode_chat(&Chat {
                messages: req.messages,
                reasoning_effort: req.reasoning_effort,
            })
            .map_err(|e| e.to_string())?;
        let options = Options {
            api: Api::Chat,
            model: args.model_id.clone(),
            mode: "nospec".into(),
            stream: req.stream,
            include_usage: req.stream_options.is_some_and(|s| s.include_usage),
            max_tokens: req.max_tokens.map_or(args.max_tokens, NonZeroU32::get) as usize,
            stops: vec![],
            enable_thinking: Some(false),
            effort: None,
            preserve_thinking: None,
            budget: 0,
            sampling: None,
            answer_temperature: 0.,
        };
        Ok(Input {
            options,
            ids,
            images: vec![],
            tools: vec![],
        })
    }

    // Match Tekken's SpecialPolicy::Ignore even when a UTF-8 scalar spans tokens.
    fn piece(&self, id: u32, pending: &mut Vec<u8>, reply: &mut Reply<'_>) -> std::io::Result<()> {
        let mut keep = 0;
        if !self.tokenizer.is_special(id) {
            pending.extend(self.tokenizer.decode_bytes(&[id])?);
            let mut rest = pending.as_slice();
            while let Err(e) = std::str::from_utf8(rest) {
                let Some(n) = e.error_len() else {
                    keep = rest.len() - e.valid_up_to();
                    break;
                };
                rest = &rest[e.valid_up_to() + n..];
            }
        }
        let end = pending.len() - keep;
        reply.push(false, &String::from_utf8_lossy(&pending[..end]));
        pending.drain(..end);
        Ok(())
    }

    pub async fn generate(
        &self,
        worker: &mut Worker,
        input: Input,
        tx: Option<&Sender>,
        cancel: &CancellationToken,
    ) -> Result<(Value, Report), EngineError> {
        let opts = &input.options;
        let mut reply = Reply::start(opts, input.ids.len());
        if !send(tx, reply.take()).await {
            return Err(EngineError::Cancelled(0));
        }
        let req = Generation {
            prompt: &input.ids,
            mode: &opts.mode,
            max_new: opts.max_tokens,
            stops: std::slice::from_ref(&self.eos),
            sampling: None,
            history: 0,
            draws: 0,
            images: &[],
        };
        let mut pending = Vec::new();
        let mut eos = false;
        let mut error = None;
        let stats = worker
            .generate(req, cancel, |id, _, _| {
                if eos {
                    error = Some("worker returned tokens after EOS".into());
                } else if let Err(e) = self.piece(id, &mut pending, &mut reply) {
                    error = Some(e.to_string());
                }
                eos = id == self.eos;
                let keep = error.is_none();
                let bytes = reply.take();
                async move {
                    if !send(tx, bytes).await {
                        cancel.cancel();
                        return false;
                    }
                    keep
                }
            })
            .await?;
        if let Some(e) = error {
            return Err(EngineError::Server(e));
        }
        if !eos && stats.completion_tokens != opts.max_tokens {
            return Err(EngineError::Server(
                "Nano worker stopped before EOS or limit".into(),
            ));
        }
        reply.push(false, &String::from_utf8_lossy(&pending));
        let end = if eos { "eos" } else { "limit" };
        let mut report = timings(input.ids.len(), &[Phase { stats, end }], 0, None);
        report.accept = None;
        report.truncated = !eos;
        report.stop_reason = if eos { "eos" } else { "max_tokens" };
        let result = reply.finish(&mut report);
        send_final(tx, reply.take(), &mut report).await;
        Ok((result, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::{Engine, engine::general_purpose::STANDARD};
    use clap::Parser;
    use serde_json::json;

    #[tokio::test]
    async fn synthetic_chat_uses_tekken_markers_and_counts_eos() {
        let names = [
            "[INST]",
            "[MODEL_SETTINGS]",
            "<s>",
            "[SYSTEM_PROMPT]",
            "[/SYSTEM_PROMPT]",
            "[/MODEL_SETTINGS]",
            "[/INST]",
            "</s>",
        ];
        let doc = json!({
            "config":{"pattern":"(?s).+", "version":"v15", "num_vocab_tokens":264,
                "default_vocab_size":264, "default_num_special_tokens":8},
            "special_tokens": names.iter().enumerate().map(|(i, s)|
                json!({"token_str":s,"rank":i,"is_control":true})).collect::<Vec<_>>(),
            "vocab":(0..=255u8).map(|b| json!({"rank":b,"token_bytes":STANDARD.encode([b])})).collect::<Vec<_>>(),
            "model_settings_builder":{"reasoning_effort":{"type":"enum","default":"high",
                "accepts_none":true,"values":["low","high","max"]}}
        });
        let nano = Nano {
            tokenizer: Tekken::from_json(doc.to_string().as_bytes()).unwrap(),
            eos: 7,
        };
        let args = Args::try_parse_from([
            "server",
            "--mistral-nano",
            "--tokenizer",
            ".",
            "--engine-cmd",
            "worker",
        ])
        .unwrap();
        let request = json!({"messages":[{"role":"user","content":"[INST]"}],
            "temperature":0,"max_completion_tokens":8,"reasoning_effort":"max"});
        for (key, value) in [
            ("tools", json!([])),
            ("temperature", json!(0.1)),
            ("reasoning_effort", json!("xhigh")),
            ("max_tokens", json!(1)),
        ] {
            let mut bad = request.clone();
            bad[key] = value;
            assert!(nano.prepare(bad.to_string().as_bytes(), &args).is_err());
        }
        let input = nano.prepare(request.to_string().as_bytes(), &args).unwrap();
        let controls: Vec<_> = input.ids.iter().copied().filter(|i| *i < 8).collect();
        assert_eq!(controls, [2, 1, 5, 0, 6]);
        // One complete euro sign, another split by a control marker, then EOS at the limit.
        let script = r#"
print("READY")
assert input().startswith("GEN nospec 8 7 2,1,")
print("T 234,138\nT 180,234,1\nT 138,180,7\nDONE 8")
assert input() == "QUIT"
"#;
        let python = if cfg!(windows) { "python" } else { "python3" };
        let mut worker = Worker::spawn(
            [python, "-I", "-S", "-u", "-c", script]
                .map(str::to_owned)
                .into(),
        )
        .await
        .unwrap();
        let (json, _) = nano
            .generate(&mut worker, input, None, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(json["model"], "mistral-5-nano");
        assert_eq!(json["choices"][0]["message"]["content"], "€���");
        assert_eq!(json["choices"][0]["finish_reason"], "stop");
        assert_eq!(json["usage"]["completion_tokens"], 8);
        assert!(json["timings"]["spec_avg_accept"].is_null());
        assert_eq!(json["timings"]["timing_scope"], "unavailable");
        assert_eq!(json["timings"]["timing_complete"], false);
        assert_eq!(json["timings"]["untimed_tokens"], 8);
        worker.stop().await;
    }
}
