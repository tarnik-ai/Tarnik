//! Keep each response's IDs, JSON and SSE order together.
use crate::options::{Api, Options};
use serde_json::{Value, json};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

fn id(prefix: &str, n: usize) -> String {
    format!("{prefix}{}", &Uuid::new_v4().simple().to_string()[..n])
}

#[derive(Clone, Default)]
pub struct Report {
    pub response_id: String,
    pub finish_reason: &'static str,
    pub stop_reason: &'static str,
    pub prompt: usize,
    pub completion: usize,
    pub cached: Option<usize>,
    pub prefill: Option<f64>,
    pub decode: Option<f64>,
    pub accept: Option<f64>,
    // Matched decode work only, excluding the first token of each generation.
    pub timed_decode_steps: usize,
    pub timed_decode_seconds: f64,
    pub details: Value,
    pub truncated: bool,
    pub stop: Option<String>,
}

impl Report {
    pub fn timing_scope(&self) -> &'static str {
        if self.timed_decode_steps == 0 {
            "unavailable"
        } else if self.details["timing_complete"] == true {
            "full"
        } else {
            "partial"
        }
    }

    pub fn coverage(&self) -> Option<f64> {
        let timed = self.details["timed_tokens"].as_u64()?;
        let total = timed + self.details["untimed_tokens"].as_u64()?;
        if total == 0 {
            return None;
        }
        Some(timed as f64 / total as f64)
    }

    pub fn scoped_decode(&self) -> Option<f64> {
        if self.timed_decode_steps == 0 {
            return None;
        }
        Some(
            self.decode
                .filter(|v| *v > 0.)
                .unwrap_or(self.timed_decode_steps as f64 / self.timed_decode_seconds),
        )
    }

    fn add_timing_fields(&mut self) {
        let scope = self.timing_scope();
        self.details["timing_scope"] = json!(scope);
        if let Some(fraction) = self.coverage() {
            self.details["timing_coverage_pct"] = json!((fraction * 1000.).round_ties_even() / 10.);
        }
        if let Some(rate) = self.scoped_decode() {
            self.details[format!("{scope}_decode_tokens_per_second")] =
                json!((rate * 100.).round_ties_even() / 100.);
            if let Some(accept) = self.accept {
                self.details[format!("{scope}_spec_avg_accept")] =
                    json!((accept * 100.).round_ties_even() / 100.);
            }
        }
    }

    pub(crate) fn rates(&self) -> String {
        let show = |value: Option<f64>, precision, suffix: &str| {
            value
                .map(|v| format!("{v:.precision$}{suffix}"))
                .unwrap_or_else(|| "n/a".into())
        };
        let scope = self.timing_scope();
        let full = scope == "full";
        let mut rates = format!(
            "prefill={} tok/s decode={} tok/s accept={}",
            show(self.prefill, 0, ""),
            show(self.scoped_decode().filter(|_| full), 1, ""),
            show(self.accept.filter(|_| full), 2, "x")
        );
        if scope == "partial" {
            rates.push_str(&format!(
                " decode_partial={} tok/s accept_partial={}",
                show(self.scoped_decode(), 1, ""),
                show(self.accept, 2, "x")
            ));
        }
        rates.push_str(&format!(
            " timing_scope={scope} timing_coverage_pct={}",
            show(self.coverage().map(|v| v * 100.), 1, "")
        ));
        let d = &self.details;
        if let Some(reason) = d["think_end_reason"].as_str() {
            rates.push_str(&format!(" think_end_reason={reason}"));
        }
        if let Some(complete) = d["timing_complete"].as_bool() {
            rates.push_str(&format!(
                " timing_complete={} timed_tokens={} untimed_tokens={} injected_tokens={}",
                u8::from(complete),
                d["timed_tokens"],
                d["untimed_tokens"],
                d["injected_tokens"]
            ));
        }
        rates
    }

    fn usage(&self, api: Api) -> Value {
        let (prompt, completion, total) =
            (self.prompt, self.completion, self.prompt + self.completion);
        let mut usage = match api {
            Api::Chat => {
                json!({"prompt_tokens":prompt,"completion_tokens":completion,"total_tokens":total})
            }
            Api::Responses => {
                json!({"input_tokens":prompt,"output_tokens":completion,"total_tokens":total})
            }
            _ => json!({"input_tokens":prompt,"output_tokens":completion}),
        };
        if let Some(n) = self.cached {
            match api {
                Api::Chat => usage["prompt_tokens_details"] = json!({"cached_tokens":n}),
                Api::Responses => usage["input_tokens_details"] = json!({"cached_tokens":n}),
                _ => usage["cache_read_input_tokens"] = json!(n),
            }
        }
        usage
    }

    fn chat_timings(&self) -> Value {
        let mut timing = self.details.clone();
        timing["prompt_tokens"] = json!(self.prompt);
        timing["completion_tokens"] = json!(self.completion);
        for (key, rate) in [
            ("prefill_tokens_per_second", self.prefill),
            ("decode_tokens_per_second", self.decode),
            ("spec_avg_accept", self.accept),
        ] {
            if let Some(n) = rate {
                timing[key] = json!((n * 100.).round_ties_even() / 100.);
            }
        }
        timing
    }
}

struct Block {
    reasoning: bool,
    id: String,
    text: String,
}

pub struct Reply<'a> {
    options: &'a Options,
    pub id: String,
    created: u64,
    pub text: String,
    reasoning: String,
    calls: Vec<Value>,
    items: Vec<Value>,
    current: Option<Block>,
    pending: Vec<u8>,
}

impl<'a> Reply<'a> {
    pub fn start(options: &'a Options, prompt: usize) -> Self {
        let api = options.api;
        let mut reply = Self {
            options,
            id: match api {
                Api::Chat => id("chatcmpl-", 24),
                Api::Responses => id("resp_", 24),
                _ => id("msg_", 24),
            },
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            text: String::new(),
            reasoning: String::new(),
            calls: vec![],
            items: vec![],
            current: None,
            pending: vec![],
        };
        if options.stream {
            match api {
                Api::Chat=>reply.event("",reply.chunk(json!({"role":"assistant","content":""}),None)),
                Api::Responses=>reply.event("response.created",json!({"response":{"id":reply.id,"object":"response","created_at":reply.created,"status":"in_progress","model":options.model,"output":[]}})),
                _=>reply.event("message_start",json!({"message":{"id":reply.id,"type":"message","role":"assistant","model":options.model,
                    "content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":prompt,"output_tokens":0}}})),
            }
        }
        reply
    }

    fn chunk(&self, delta: Value, reason: Option<&str>) -> Value {
        json!({"id":self.id,"object":"chat.completion.chunk","created":self.created,"model":self.options.model,
            "choices":[{"index":0,"delta":delta,"finish_reason":reason}]})
    }

    fn event(&mut self, name: &str, mut data: Value) {
        if !self.options.stream {
            return;
        }
        if !name.is_empty() {
            self.pending
                .extend_from_slice(format!("event: {name}\n").as_bytes());
            data["type"] = json!(name);
        }
        self.pending.extend_from_slice(b"data: ");
        serde_json::to_writer(&mut self.pending, &data).expect("JSON value to byte buffer");
        self.pending.extend_from_slice(b"\n\n");
    }

    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending)
    }

    fn close(&mut self) {
        let Some(block) = self.current.take() else {
            return;
        };
        let index = self.items.len();
        let Block {
            reasoning,
            id,
            text,
        } = block;
        if self.options.api == Api::Responses {
            let item = if reasoning {
                let text = text.trim();
                self.event(
                    "response.reasoning_summary_text.done",
                    json!({"item_id":id,"output_index":index,"summary_index":0,"text":text}),
                );
                let summary = if text.is_empty() {
                    vec![]
                } else {
                    vec![json!({"type":"summary_text","text":text})]
                };
                json!({"id":id,"type":"reasoning","status":"completed","summary":summary})
            } else {
                self.event(
                    "response.output_text.done",
                    json!({"item_id":id,"output_index":index,"content_index":0,"text":text}),
                );
                json!({"id":id,"type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":text,"annotations":[]}]})
            };
            self.event(
                "response.output_item.done",
                json!({"output_index":index,"item":item}),
            );
            self.items.push(item);
        } else {
            self.event("content_block_stop", json!({"index":index}));
            self.items.push(if reasoning {
                json!({"type":"thinking","thinking":text})
            } else {
                json!({"type":"text","text":text})
            });
        }
    }

    pub fn push(&mut self, reasoning: bool, piece: &str) {
        if piece.is_empty() {
            return;
        }
        let api = self.options.api;
        if !reasoning {
            self.text.push_str(piece);
        }
        // Synchronous Messages collects one leading thought. Only tools split text.
        if api == Api::Anthropic && !self.options.stream && reasoning {
            self.reasoning.push_str(piece);
            return;
        }
        if api == Api::Chat {
            if reasoning {
                self.reasoning.push_str(piece);
            }
            if self.options.stream {
                let delta = if reasoning {
                    json!({"reasoning_content":piece})
                } else {
                    json!({"content":piece})
                };
                self.event("", self.chunk(delta, None));
            }
            return;
        }
        if self
            .current
            .as_ref()
            .is_some_and(|b| b.reasoning != reasoning)
        {
            self.close();
        }
        let index = self.items.len();
        if self.current.is_none() {
            let item_id = if reasoning {
                id("rs_", 16)
            } else {
                id("msg_", 20)
            };
            if api == Api::Responses {
                let item = if reasoning {
                    json!({"id":item_id,"type":"reasoning","status":"in_progress","summary":[]})
                } else {
                    json!({"id":item_id,"type":"message","status":"in_progress","role":"assistant","content":[]})
                };
                self.event(
                    "response.output_item.added",
                    json!({"output_index":index,"item":item}),
                );
            } else {
                let block = if reasoning {
                    json!({"type":"thinking","thinking":""})
                } else {
                    json!({"type":"text","text":""})
                };
                self.event(
                    "content_block_start",
                    json!({"index":index,"content_block":block}),
                );
            }
            self.current = Some(Block {
                reasoning,
                id: item_id,
                text: String::new(),
            });
        }
        let current = self.current.as_mut().unwrap();
        current.text.push_str(piece);
        if !self.options.stream {
            return;
        }
        if api == Api::Responses {
            let mut data = json!({"item_id":current.id,"output_index":index,"delta":piece});
            let kind = if reasoning {
                data["summary_index"] = json!(0);
                "response.reasoning_summary_text.delta"
            } else {
                data["content_index"] = json!(0);
                "response.output_text.delta"
            };
            self.event(kind, data);
        } else {
            let delta = if reasoning {
                json!({"type":"thinking_delta","thinking":piece})
            } else {
                json!({"type":"text_delta","text":piece})
            };
            self.event("content_block_delta", json!({"index":index,"delta":delta}));
        }
    }

    pub fn tool(&mut self, call: Value) {
        self.close();
        let index = self.items.len();
        let f = &call["function"];
        match self.options.api {
            Api::Chat => {
                if self.options.stream {
                    let mut entry = call.clone();
                    entry["index"] = json!(self.calls.len());
                    self.event("", self.chunk(json!({"tool_calls":[entry]}), None));
                }
            }
            Api::Responses => {
                let item = json!({"id":id("fc_",16),"type":"function_call","status":"completed",
                    "call_id":call["id"],"name":f["name"],"arguments":f["arguments"]});
                self.event(
                    "response.output_item.added",
                    json!({"output_index":index,"item":item}),
                );
                self.event(
                    "response.function_call_arguments.done",
                    json!({"item_id":item["id"],"output_index":index,"arguments":f["arguments"]}),
                );
                self.event(
                    "response.output_item.done",
                    json!({"output_index":index,"item":item}),
                );
                self.items.push(item);
            }
            _ => {
                let mut item =
                    json!({"type":"tool_use","id":call["id"],"name":f["name"],"input":{}});
                self.event(
                    "content_block_start",
                    json!({"index":index,"content_block":item}),
                );
                self.event("content_block_delta",json!({"index":index,"delta":{"type":"input_json_delta","partial_json":f["arguments"]}}));
                self.event("content_block_stop", json!({"index":index}));
                item["input"] = serde_json::from_str(f["arguments"].as_str().unwrap_or("{}"))
                    .unwrap_or(json!({}));
                self.items.push(item);
            }
        }
        self.calls.push(call);
    }

    fn visible_text(&self) -> &str {
        if self.options.api == Api::Chat
            && !self.options.stream
            && !self.reasoning.trim().is_empty()
        {
            self.text.trim_start_matches('\n')
        } else {
            &self.text
        }
    }

    pub(crate) fn output_counts(&self) -> (usize, usize) {
        (self.visible_text().chars().count(), self.calls.len())
    }

    pub fn finish(&mut self, report: &mut Report) -> Value {
        self.close();
        let has_tools = !self.calls.is_empty();
        let mut usage = report.usage(self.options.api);
        let model = &self.options.model;
        report.response_id = self.id.clone();
        report.add_timing_fields();
        match self.options.api {
            Api::Chat => {
                let reason = if has_tools {
                    "tool_calls"
                } else if report.truncated {
                    "length"
                } else {
                    "stop"
                };
                report.finish_reason = reason;
                let timings = report.chat_timings();
                if self.options.stream {
                    let mut last = self.chunk(json!({}), Some(reason));
                    if self.options.include_usage {
                        last["usage"] = usage;
                    }
                    last["timings"] = timings;
                    self.event("", last);
                    self.pending.extend_from_slice(b"data: [DONE]\n\n");
                    return Value::Null;
                }
                let reasoning = self.reasoning.trim();
                let text = self.visible_text();
                let mut message = json!({"role":"assistant","content": (!text.is_empty() || !has_tools).then_some(text)});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning);
                }
                if has_tools {
                    message["tool_calls"] = json!(self.calls);
                }
                json!({"id":self.id,"object":"chat.completion","created":self.created,"model":model,
                    "choices":[{"index":0,"message":message,"finish_reason":reason}],"usage":usage,"timings":timings})
            }
            Api::Responses => {
                let status = if report.truncated {
                    "incomplete"
                } else {
                    "completed"
                };
                report.finish_reason = if report.truncated {
                    "length"
                } else if has_tools {
                    "tool_calls"
                } else {
                    "completed"
                };
                let mut response = json!({"id":self.id,"object":"response","created_at":self.created,"status":status,"model":model,
                    "output":self.items,"output_text":self.text,"usage":usage,"timings":report.details});
                // A legacy four-column DONE has always produced {} on Responses.
                if report.stop.is_none()
                    && [
                        "cache_n",
                        "prompt_n",
                        "prompt_ms",
                        "predicted_ms",
                        "phases",
                        "think_end_reason",
                    ]
                    .iter()
                    .all(|key| report.details.get(key).is_none())
                {
                    response["timings"] = json!({});
                }
                if report.truncated {
                    response["incomplete_details"] = json!({"reason":"max_output_tokens"});
                }
                if self.options.stream {
                    self.event(&format!("response.{status}"), json!({"response":response}));
                }
                response
            }
            _ => {
                let reason = if report.stop.is_some() {
                    "stop_sequence"
                } else if has_tools {
                    "tool_use"
                } else if report.truncated {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                report.finish_reason = reason;
                if self.options.stream {
                    usage.as_object_mut().unwrap().remove("input_tokens");
                    self.event("message_delta",json!({"delta":{"stop_reason":reason,"stop_sequence":report.stop},"usage":usage}));
                    self.event("message_stop", json!({}));
                    return Value::Null;
                }
                if !self.reasoning.is_empty() {
                    self.items
                        .insert(0, json!({"type":"thinking","thinking":self.reasoning}));
                }
                if self.items.is_empty() {
                    self.items.push(json!({"type":"text","text":""}));
                }
                json!({"id":self.id,"type":"message","role":"assistant","model":model,"content":self.items,
                    "stop_reason":reason,"stop_sequence":report.stop,"usage":usage})
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::Args;
    use clap::Parser;

    #[test]
    fn stream_items_keep_identity_and_order() {
        let args = Args::parse_from(["server"]);
        let opts =
            Options::parse(Api::Responses, &json!({"stream":true}), &args, false, false).unwrap();
        let mut reply = Reply::start(&opts, 4);
        reply.push(true, "why");
        reply.push(false, "a");
        reply.push(false, "b");
        reply.tool(json!({"id":"call_a","function":{"name":"next","arguments":"{}"}}));
        let mut report = Report {
            prompt: 4,
            completion: 7,
            cached: Some(2),
            details: json!({}),
            ..Default::default()
        };
        let response = reply.finish(&mut report);
        assert_eq!(response["output_text"], "ab");
        assert_eq!(
            response["usage"]["input_tokens_details"]["cached_tokens"],
            2
        );
        let events: Vec<Value> = std::str::from_utf8(&reply.take())
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        assert_eq!(events.last().unwrap()["response"], response);
        for event in events.iter().filter(|e| e["item_id"].is_string()) {
            let index = event["output_index"].as_u64().unwrap() as usize;
            assert_eq!(event["item_id"], response["output"][index]["id"]);
        }
    }
}
