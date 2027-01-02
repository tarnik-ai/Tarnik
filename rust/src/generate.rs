//! One generation at a time on the native worker, including any budget continuation.
use crate::engine::{EngineError, Generation, Stats, Worker};
use crate::launch::Args;
use crate::options::{Api, Options};
use crate::reply::{Reply, Report};
use crate::tokenizer::Tokenizer;
use crate::toolcalls::{self, Reject};
use serde_json::{Value, json};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub mod nano;

pub struct Input {
    pub options: Options,
    pub ids: Vec<u32>,
    pub images: Vec<Vec<u8>>,
    pub tools: Vec<Value>,
}

pub struct Tokens {
    stops: Vec<u32>,
    think: u32,
    end: u32,
    tool: u32,
    tool_end: u32,
    note: Vec<u32>,
    loop_note: Vec<u32>,
}

impl Tokens {
    pub fn new(tokenizer: &Tokenizer, args: &Args) -> Result<Self, String> {
        let id = |s, n| tokenizer.token_id(s).unwrap_or(n);
        let mut stops = vec![id("<|im_end|>", 248046), id("<|endoftext|>", 248044)];
        stops.sort_unstable();
        stops.dedup();
        let note = if args.thinking_budget_note.is_empty() {
            vec![]
        } else {
            tokenizer.encode(&format!("\n\n{}", args.thinking_budget_note))?
        };
        Ok(Self {
            stops,
            think: id("<think>", 248068),
            end: id("</think>", 248069),
            tool: id(toolcalls::START, 248058),
            tool_end: id(toolcalls::END, 248059),
            note,
            loop_note: tokenizer.encode(
                "\n\nI am repeating myself; let me stop thinking and give a direct answer now.",
            )?,
        })
    }
}

fn cycle(ids: &[u32], min: usize, max: usize, total: usize) -> bool {
    let n = ids.len();
    if n < total {
        return false;
    }
    (min..=max.min(n / 4)).any(|p| {
        let len = p * 4.max(total.div_ceil(p));
        len <= n
            && ids[n - 1] == ids[n - 1 - p]
            && ids[n - 1] == ids[n - 1 - 2 * p]
            && ids[n - len..n - p] == ids[n - len + p..]
    })
}

#[derive(Default)]
struct Stop {
    held: String,
    matched: Option<String>,
}

impl Stop {
    fn feed(&mut self, stops: &[String], piece: &str, last: bool) -> String {
        if self.matched.is_some() {
            return String::new();
        }
        let mut text = std::mem::take(&mut self.held);
        text.push_str(piece);
        if let Some((i, s)) = stops
            .iter()
            .filter_map(|s| text.find(s).map(|i| (i, s)))
            .min_by_key(|p| p.0)
        {
            self.matched = Some(s.clone());
            text.truncate(i);
        } else if !last {
            let mut hold = 0;
            for stop in stops {
                let max = text.len().min(stop.len().saturating_sub(1));
                if let Some(n) = (hold + 1..=max)
                    .rev()
                    .find(|&n| text.as_bytes().ends_with(&stop.as_bytes()[..n]))
                {
                    hold = n;
                }
            }
            if hold > 0 {
                self.held = text.split_off(text.len() - hold);
            }
        }
        text
    }
}

struct Decoder<'a> {
    tokenizer: &'a Tokenizer,
    tokens: &'a Tokens,
    opts: &'a Options,
    tools: &'a [Value],
    reply: Reply<'a>,
    think: bool,
    newline: bool,
    partial: Vec<u32>,
    tool: Option<Vec<u32>>,
    eos: bool,
    stop: Stop,
    literal: usize,
    malformed: (usize, usize),
    undeclared: (usize, usize),
}

impl Decoder<'_> {
    fn content(&mut self, mut piece: &str, final_piece: bool) {
        if self.newline {
            piece = piece.trim_start_matches('\n');
            if !piece.is_empty() {
                self.newline = false;
            }
        }
        if self.opts.stops.is_empty() {
            self.reply.push(false, piece);
        } else {
            let visible = self.stop.feed(&self.opts.stops, piece, final_piece);
            self.reply.push(false, &visible);
        }
    }

    fn flush(&mut self, force: bool) -> Result<(), String> {
        if !self.partial.is_empty() {
            let text = self.tokenizer.decode(&self.partial)?;
            if !force && text.ends_with('\u{fffd}') && self.partial.len() < 8 {
                return Ok(());
            }
            self.partial.clear();
            if self.think {
                self.reply.push(true, &text);
            } else {
                self.content(&text, false);
            }
        }
        Ok(())
    }

    fn finish_tool(&mut self, closed: bool) -> Result<(), String> {
        let Some(ids) = self.tool.take() else {
            return Ok(());
        };
        let inner = self.tokenizer.decode(&ids)?;
        let parsed = if closed {
            toolcalls::classify(&inner, self.tools)
        } else {
            Err(Reject::Malformed)
        };
        match parsed {
            Ok(call) => {
                self.content("", true);
                self.reply.tool(call);
            }
            Err(why) => {
                let tail = if closed { toolcalls::END } else { "" };
                let raw = format!("{}{inner}{tail}", toolcalls::START);
                let (count, chars) = match why {
                    Reject::Malformed => &mut self.malformed,
                    Reject::Undeclared => &mut self.undeclared,
                };
                *count += 1;
                *chars += raw.chars().count();
                self.content(&raw, false);
            }
        }
        Ok(())
    }

    fn token(&mut self, id: u32) -> Result<(), String> {
        if self.eos {
            return Ok(());
        }
        if self.tokens.stops.contains(&id) {
            self.flush(true)?;
            self.eos = true;
        } else if let Some(tool) = &mut self.tool {
            if id == self.tokens.tool_end {
                self.finish_tool(true)?;
            } else {
                tool.push(id);
            }
        } else if id == self.tokens.think {
            self.flush(true)?;
            self.content("", true);
            self.think = true;
        } else if id == self.tokens.end && self.think {
            self.flush(true)?;
            self.think = false;
            // Without a stop filter, synchronous Chat trims only the assembled answer.
            self.newline =
                self.opts.api != Api::Chat || self.opts.stream || !self.opts.stops.is_empty();
        } else if id == self.tokens.tool && !self.tools.is_empty() {
            self.flush(true)?;
            self.tool = Some(vec![]);
        } else {
            if id == self.tokens.tool {
                self.literal += 1;
            }
            self.partial.push(id);
            self.flush(false)?;
        }
        Ok(())
    }

    fn log(&self, report: &Report) {
        use crate::diagnostics::line;
        let id = &self.reply.id;
        let (text, calls) = self.reply.output_counts();
        for (kind, (count, chars)) in [
            ("tool_call_text_without_tools", (self.literal, text)),
            ("tool_call_undeclared_fn", self.undeclared),
            ("tool_call_parse_failed", self.malformed),
        ] {
            if count != 0 {
                line(format_args!(
                    "[warn] {kind} req={id} count={count} text_chars={chars}"
                ));
            }
        }
        let tools = self
            .tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect::<std::collections::HashSet<_>>()
            .len();
        let api = match self.opts.api {
            Api::Responses => "responses-",
            Api::Anthropic => "anthropic-",
            _ => "",
        };
        let mode = if self.opts.stream { "stream" } else { "sync" };
        line(format_args!(
            "[gen] {api}{mode} prompt={} comp={} {} finish={} stop_reason={} engine_done=1 tools={tools} text_chars={text} \
             tool_calls={calls} tool_parse_failed={} tc_text_no_tools={} tc_undeclared_fn={} id={id}",
            report.prompt,
            report.completion,
            report.rates(),
            report.finish_reason,
            report.stop_reason,
            self.malformed.0,
            self.literal,
            self.undeclared.0
        ));
    }
}

struct Phase {
    stats: Stats,
    end: &'static str,
}

fn timings(prompt: usize, phases: &[Phase], injected: usize, stop: Option<String>) -> Report {
    let first = &phases[0].stats;
    let n: usize = phases.iter().map(|p| p.stats.completion_tokens).sum();
    let mut report = Report {
        prompt,
        completion: n + injected,
        details: json!({}),
        stop,
        ..Default::default()
    };
    let data = &mut report.details;
    if report.stop.is_some() {
        *data = json!({"timing_complete":false,"timed_tokens":0,"untimed_tokens":n,"injected_tokens":injected});
        return report;
    }
    if phases.iter().all(|p| p.stats.reused.is_some()) {
        report.cached = first.reused;
        data["cache_n"] = json!(first.reused);
    }
    if let Some(count) = first.prefilled {
        data["prompt_n"] = json!(count);
    }
    if let Some(ms) = first.prefill_ms {
        data["prompt_ms"] = json!(ms);
    }
    if first.native_tokens.is_some() {
        report.prefill = Some(first.prefill_tps);
    }
    let decode_seconds = |s: &Stats, steps: usize| match s.decode_ms {
        Some(ms) if ms > 0. => ms / 1000.,
        _ if s.decode_tps > 0. => steps as f64 / s.decode_tps,
        _ => 0.,
    };
    if phases.len() == 1 && phases[0].end != "loop_guard" && first.native_tokens == Some(n) {
        report.decode = Some(first.decode_tps);
        report.accept = Some(first.avg_accept);
        if let Some(ms) = first.decode_ms {
            data["predicted_ms"] = json!(ms);
        }
        let steps = n.saturating_sub(1);
        let seconds = decode_seconds(first, steps);
        let timed = steps > 0 && seconds > 0.;
        if timed {
            report.timed_decode_steps = steps;
            report.timed_decode_seconds = seconds;
        }
        data["timing_complete"] = json!(timed);
        data["timed_tokens"] = json!(if timed { n } else { 0 });
        data["untimed_tokens"] = json!(if timed { 0 } else { n });
        data["injected_tokens"] = json!(injected);
        return report;
    }
    let (mut timed, mut decoded, mut seconds, mut accepted) = (0, 0, 0., 0.);
    let (mut missing, mut untimed) = (0, 0);
    let mut details = Vec::new();
    for phase in phases {
        let s = &phase.stats;
        let k = s.completion_tokens;
        let steps = k.saturating_sub(1);
        let elapsed = decode_seconds(s, steps);
        let valid = s.native_tokens == Some(k) && (steps == 0 || elapsed > 0.);
        let mut item = json!({"tokens":k,"end":phase.end,"timed":valid});
        let extra = s.native_tokens.is_some_and(|native| native != k);
        if extra {
            item["native_tokens"] = json!(s.native_tokens);
        }
        for (key, ms) in [("decode_ms", s.decode_ms), ("prefill_ms", s.prefill_ms)] {
            if let Some(ms) = ms {
                item[if extra {
                    format!("native_{key}")
                } else {
                    key.to_owned()
                }] = json!(ms);
            }
        }
        if valid {
            timed += k;
            accepted += k as f64 * s.avg_accept;
            if steps > 0 {
                decoded += steps;
                seconds += elapsed;
            }
        } else if !extra {
            // A discarded native tail has timings, but for a different token count.
            missing += 1;
            untimed += k;
        }
        details.push(item);
    }
    if missing != 0 {
        crate::diagnostics::line(format_args!(
            "[warn] phase_stats_missing phases={missing}/{} tokens={untimed}",
            phases.len()
        ));
    }
    report.timed_decode_steps = decoded;
    report.timed_decode_seconds = seconds;
    data["timing_complete"] = json!(timed == n && decoded > 0);
    data["timed_tokens"] = json!(timed);
    data["untimed_tokens"] = json!(n - timed);
    data["injected_tokens"] = json!(injected);
    data["phases"] = json!(phases.len());
    data["phase_details"] = Value::Array(details);
    if timed > 0 {
        report.decode = Some(if seconds > 0. {
            decoded as f64 / seconds
        } else {
            0.
        });
        report.accept = Some(accepted / timed as f64);
    }
    if timed == n
        && let Some(ms) = phases
            .iter()
            .map(|p| p.stats.decode_ms)
            .sum::<Option<f64>>()
    {
        data["predicted_ms"] = json!(ms);
    }
    if phases.len() > 1
        && first.prefill_ms.is_some()
        && let Some(ms) = phases[1..]
            .iter()
            .map(|p| p.stats.prefill_ms)
            .sum::<Option<f64>>()
    {
        data["reprefill_ms"] = json!(ms);
    }
    report
}

/// A full channel backpressures the worker. A dropped or stalled reader cancels its request.
pub type Sender = mpsc::Sender<Vec<u8>>;

async fn send(tx: Option<&Sender>, bytes: Vec<u8>) -> bool {
    if bytes.is_empty() {
        return true;
    }
    let Some(tx) = tx else {
        return true;
    };
    matches!(
        tokio::time::timeout(Duration::from_secs(30), tx.send(bytes)).await,
        Ok(Ok(()))
    )
}

// DONE was received. A failed final enqueue changes delivery status, not engine accounting.
async fn send_final(tx: Option<&Sender>, bytes: Vec<u8>, report: &mut Report) {
    if !send(tx, bytes).await {
        report.finish_reason = "cancelled";
        report.stop_reason = "client_disconnect";
    }
}

pub struct Runtime<'a> {
    pub args: &'a Args,
    pub tokenizer: &'a Tokenizer,
    pub tokens: &'a Tokens,
}

impl Runtime<'_> {
    pub async fn generate(
        &self,
        worker: &mut Worker,
        input: Input,
        tx: Option<&Sender>,
        cancel: &CancellationToken,
    ) -> Result<(Value, Report), EngineError> {
        let Input {
            options: opts,
            mut ids,
            images,
            tools,
        } = input;
        let prompt = ids.len();
        let tokens = self.tokens;
        let mut decoder = Decoder {
            tokenizer: self.tokenizer,
            tokens,
            opts: &opts,
            tools: &tools,
            reply: Reply::start(&opts, prompt),
            think: opts.thinking(),
            newline: false,
            partial: Vec::new(),
            tool: None,
            eos: false,
            stop: Stop::default(),
            literal: 0,
            malformed: (0, 0),
            undeclared: (0, 0),
        };
        if !send(tx, decoder.reply.take()).await {
            return Err(EngineError::Cancelled(0));
        }
        let mut sampling = opts.sampling.clone();
        let room = opts.max_tokens;
        let first_limit = opts.first_limit(room, self.args.thinking_answer_reserve);
        let mut limit = first_limit;
        let guard = opts.thinking() && !self.args.no_thinking_loop_guard;
        let guarded_answer = opts.thinking() && (guard || opts.budget > 0 || limit < room);
        let mut phases = vec![];
        let mut draws = 0;
        let mut injected = 0;
        let mut thinking = vec![];
        let mut answer = vec![];
        let mut interrupted = false;
        let mut exhausted = false;
        loop {
            let history = ids.len() - prompt;
            let req = Generation {
                prompt: &ids,
                mode: &opts.mode,
                max_new: limit,
                stops: &tokens.stops,
                sampling: sampling.as_ref(),
                history,
                draws,
                images: &images,
            };
            let mut written = vec![];
            let mut batch_start = 0;
            let mut loop_hit = false;
            let mut answer_loop = false;
            let mut decode_error = None;
            let stats = worker
                .generate(req, cancel, |id, drew, last| {
                    written.push(id);
                    draws += drew as usize;
                    if let Err(err) = decoder.token(id) {
                        decode_error = Some(err);
                    }
                    if guard
                        && decoder.think
                        && injected == 0
                        && !decoder.eos
                        && decoder.tool.is_none()
                        && id != tokens.tool
                        && id != tokens.tool_end
                        && id != tokens.think
                        && id != tokens.end
                    {
                        thinking.push(id);
                    }
                    // DFlash can commit a natural close or EOS in the same
                    // record as a repeated tail. Judge only the accepted batch.
                    if last && !decoder.eos {
                        loop_hit =
                            guard && decoder.think && injected == 0 && cycle(&thinking, 6, 128, 96);
                        if guarded_answer && !decoder.think && decoder.tool.is_none() {
                            answer.extend_from_slice(&written[batch_start..]);
                            answer_loop = cycle(&answer, 1, 256, 512);
                        }
                        batch_start = written.len();
                    }
                    let keep = !loop_hit
                        && !answer_loop
                        && decoder.stop.matched.is_none()
                        && decode_error.is_none();
                    let bytes = decoder.reply.take();
                    async move {
                        if !send(tx, bytes).await {
                            cancel.cancel();
                            return false;
                        }
                        keep
                    }
                })
                .await
                .map_err(|err| match err {
                    EngineError::Cancelled(n) => EngineError::Cancelled(history + n),
                    other => other,
                })?;
            if let Some(err) = decode_error {
                return Err(EngineError::Server(err));
            }
            let n = written.len();
            let stopped = decoder.eos || decoder.stop.matched.is_some() || answer_loop;
            let end = if loop_hit {
                "loop_guard"
            } else if stopped {
                "eos"
            } else if n == limit {
                "limit"
            } else {
                "engine_stop"
            };
            if phases.is_empty() {
                exhausted = decoder.think && end == "limit" && first_limit == opts.budget;
            }
            phases.push(Phase { stats, end });
            let left = room - history - n;
            if stopped || left == 0 || (!loop_hit && (n < limit || limit == room - history)) {
                break;
            }
            if loop_hit && left <= 1 {
                interrupted = true;
                break;
            }
            ids.extend(written);
            if decoder.think && injected == 0 && left > 1 {
                let note = if loop_hit {
                    &tokens.loop_note
                } else {
                    &tokens.note
                };
                let note = if left > note.len() + 1 {
                    &note[..]
                } else {
                    &[]
                };
                injected = note.len() + 1;
                for &id in note.iter().chain([&tokens.end]) {
                    ids.push(id);
                    decoder.token(id).map_err(EngineError::Server)?;
                }
                if !send(tx, decoder.reply.take()).await {
                    return Err(EngineError::Cancelled(ids.len() - prompt));
                }
                if let Some(s) = &mut sampling {
                    s.temperature = opts.answer_temperature;
                }
            }
            limit = room - (ids.len() - prompt);
        }
        let unclosed = decoder.tool.is_some();
        decoder.finish_tool(false).map_err(EngineError::Server)?;
        decoder.flush(true).map_err(EngineError::Server)?;
        decoder.content("", true);
        let mut report = timings(prompt, &phases, injected, decoder.stop.matched.take());
        let loop_guard = phases.iter().any(|p| p.end == "loop_guard");
        let forced = injected > 0;
        let reason = if loop_guard {
            Some("loop_guard")
        } else if exhausted {
            Some("budget_exhausted")
        } else if forced {
            Some("answer_reserve")
        } else if opts.thinking() && !decoder.think {
            Some("natural")
        } else {
            None
        };
        if opts.thinking() || forced {
            report.details["think_budget_exhausted"] = json!(exhausted);
            report.details["think_loop_guard_hit"] = json!(loop_guard);
            report.details["think_forced_close"] = json!(forced);
            report.details["phase1_limit"] = json!(first_limit);
            if let Some(reason) = reason {
                report.details["think_end_reason"] = json!(reason);
            }
        }
        if phases.len() > 1 {
            let first = phases[0].stats.completion_tokens;
            let last = &phases.last().unwrap().stats;
            let budget = if opts.budget == 0 && first_limit < room {
                first_limit
            } else {
                opts.budget
            };
            crate::diagnostics::line(format_args!(
                "[gen] thinking-budget think_budget_hit={} phase1_hit_max_new={} budget={budget} room={room} \
                 phase1={first} close={injected} phase2={} phase2_prefill={:.0} tok/s \
                 think_end_reason={} think_budget_exhausted={} think_loop_guard_hit={} think_forced_close={} phase1_limit={first_limit}",
                u8::from(forced),
                u8::from(first >= first_limit),
                last.completion_tokens,
                last.prefill_tps,
                reason.unwrap_or("unknown"),
                u8::from(exhausted),
                u8::from(loop_guard),
                u8::from(forced)
            ));
        }
        report.truncated = interrupted
            || (unclosed && opts.api == Api::Responses)
            || (!decoder.eos && report.stop.is_none() && report.completion >= room);
        if opts.api == Api::Responses {
            report.stop_reason = if decoder.eos {
                "eos"
            } else if report.truncated {
                "max_tokens"
            } else {
                "unknown"
            };
        }
        let result = decoder.reply.finish(&mut report);
        send_final(tx, decoder.reply.take(), &mut report).await;
        decoder.log(&report);
        Ok((result, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn failed_final_write_preserves_engine_stats() {
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let mut report = Report {
            response_id: "resp_test".into(),
            completion: 1,
            details: json!({"prompt_ms":12}),
            ..Default::default()
        };
        send_final(Some(&tx), vec![1], &mut report).await;
        assert_eq!(
            (report.finish_reason, report.stop_reason),
            ("cancelled", "client_disconnect")
        );
        assert_eq!(
            (report.response_id.as_str(), report.completion),
            ("resp_test", 1)
        );
        assert_eq!(report.details["prompt_ms"], 12);
    }

    #[test]
    fn split_stop_does_not_leak() {
        let mut filter = Stop::default();
        let stops = vec!["✓end".into(), "end".into()];
        assert_eq!(filter.feed(&stops, "go✓e", false), "go");
        assert_eq!(filter.feed(&stops, "nd more", false), "");
        assert_eq!(filter.matched.as_deref(), Some("✓end"));
        assert_eq!(filter.feed(&stops, "x", true), "");
        let mut filter = Stop::default();
        assert_eq!(filter.feed(&stops, "✓", false), "");
        assert_eq!(filter.feed(&stops, "", true), "✓");
    }

    #[test]
    fn exact_loop_thresholds() {
        assert!(!cycle(&[1; 95], 6, 128, 96));
        assert!(cycle(&[1; 96], 6, 128, 96));
        assert!(!cycle(&[1; 511], 1, 256, 512));
        assert!(cycle(&[1; 512], 1, 256, 512));
        assert!(!cycle(&(0..5000).collect::<Vec<_>>(), 6, 128, 96));
    }

    #[test]
    fn partial_rates_exclude_untimed_and_injected_tokens() {
        for (missing, timed, rate, accept, percent) in [
            (581, 214, 428.1, 5.63, 26.9),
            (13640, 656, 180.0, 2.15, 4.6),
            (13583, 861, 194.2, 2.26, 6.0),
        ] {
            let phases = [
                Phase {
                    stats: Stats {
                        completion_tokens: missing,
                        native_tokens: Some(missing + 1),
                        decode_ms: Some(100.),
                        ..Stats::default()
                    },
                    end: "loop_guard",
                },
                Phase {
                    stats: Stats {
                        completion_tokens: timed,
                        native_tokens: Some(timed),
                        decode_tps: rate,
                        avg_accept: accept,
                        ..Stats::default()
                    },
                    end: "eos",
                },
            ];
            let result = timings(1, &phases, 18, None);
            assert_eq!(result.completion, missing + timed + 18);
            assert_eq!(result.timed_decode_steps, timed - 1);
            assert_eq!(result.timing_scope(), "partial");
            let rates = result.rates();
            assert!(rates.contains("decode=n/a tok/s accept=n/a"));
            assert!(rates.contains(&format!(
                "decode_partial={rate:.1} tok/s accept_partial={accept:.2}x"
            )));
            assert!(rates.contains(&format!("timing_coverage_pct={percent:.1}")));
        }
    }

    #[test]
    fn phases_count_decode_steps_without_first_or_injected_tokens() {
        let phase = |n, native, ms| Phase {
            stats: Stats {
                completion_tokens: n,
                native_tokens: Some(native),
                prefill_ms: Some(1.),
                decode_ms: Some(ms),
                ..Stats::default()
            },
            end: "loop_guard",
        };
        let result = timings(34, &[phase(96, 96, 40.), phase(31, 31, 20.)], 1, None);
        assert_eq!(result.completion, 128);
        assert!((result.decode.unwrap() - 125. / 0.06).abs() < 0.0001);
        assert_eq!(result.details["timed_tokens"], 127);
        assert_eq!(result.timing_scope(), "full");
        let result = timings(34, &[phase(96, 100, 40.), phase(31, 31, 20.)], 1, None);
        assert_eq!(result.details["timed_tokens"], 31);
        assert_eq!(result.details["untimed_tokens"], 96);
        assert_eq!(result.details["phase_details"][0]["native_tokens"], 100);
        assert!(result.details.get("predicted_ms").is_none());
    }
}
