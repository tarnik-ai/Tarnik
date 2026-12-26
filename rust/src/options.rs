//! Request controls shared by all wire formats.
use crate::{engine::Sampling, launch::Args};
use serde_json::Value;
use uuid::Uuid;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Api {
    Chat,
    Responses,
    Anthropic,
    Count,
}

impl Api {
    pub fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Responses => "responses",
            Self::Anthropic => "anthropic",
            Self::Count => "count",
        }
    }

    pub fn anthropic(self) -> bool {
        matches!(self, Self::Anthropic | Self::Count)
    }
}

pub struct Options {
    pub api: Api,
    pub model: String,
    pub mode: String,
    pub stream: bool,
    pub include_usage: bool,
    pub stops: Vec<String>,
    pub max_tokens: usize,
    pub enable_thinking: Option<bool>,
    pub effort: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub budget: usize,
    pub sampling: Option<Sampling>,
    pub answer_temperature: f64,
}

fn integer(v: &Value, key: &str, min: i128, max: i128) -> Result<i128, String> {
    let n = if let Some(n) = v.as_number().and_then(|n| n.as_i128()) {
        n
    } else if let Some(n) = v.as_f64().filter(|n| v.is_f64() && n.fract() == 0.) {
        n as i128
    } else {
        return Err(format!("{key} must be an integer"));
    };
    if !(min..=max).contains(&n) {
        return Err(format!("{key} must be between {min} and {max}"));
    }
    Ok(n)
}

fn number(body: &Value, key: &str, default: f64, min: f64, max: f64) -> Result<f64, String> {
    let v = &body[key];
    let n = if v.is_null() {
        Some(default)
    } else {
        v.as_f64()
    };
    n.filter(|v| (min..=max).contains(v))
        .ok_or_else(|| format!("{key} must be between {min} and {max}"))
}

impl Options {
    pub fn thinking(&self) -> bool {
        self.enable_thinking != Some(false)
    }

    pub fn parse(
        api: Api,
        body: &Value,
        args: &Args,
        sampling: bool,
        metal: bool,
    ) -> Result<Self, String> {
        let length_fields: &[&str] = match api {
            Api::Responses => &["max_output_tokens", "max_tokens"],
            Api::Chat => &["max_completion_tokens", "max_tokens"],
            _ => &["max_tokens"],
        };
        let mut max_tokens = args.max_tokens as usize;
        for key in length_fields {
            if !body[key].is_null() {
                max_tokens = integer(&body[key], key, 1, usize::MAX as i128)? as usize;
                break;
            }
        }
        let template = &body["chat_template_kwargs"];
        let raw = [
            &body["reasoning_effort"],
            &template["reasoning_effort"],
            &body["reasoning"]["effort"],
        ]
        .into_iter()
        .filter_map(Value::as_str)
        .find(|s| !s.is_empty())
        .unwrap_or("")
        .trim()
        .to_lowercase();
        let enable = template["enable_thinking"].as_bool();
        let (enable_thinking, effort) = match raw.as_str() {
            _ if enable == Some(false) => (Some(false), None),
            "off" | "none" => (Some(false), None),
            "minimal" | "low" => (None, Some("low")),
            "medium" | "high" => (None, Some("high")),
            "xhigh" => (None, Some("xhigh")),
            _ if enable == Some(true) => (Some(true), None),
            _ if args.reasoning_effort == "off" => (Some(false), None),
            _ => (None, Some(args.reasoning_effort.as_str())),
        };
        let thinking = enable_thinking != Some(false);
        let mut budget = None;
        for (key, value) in [
            ("thinking_budget", &body["thinking_budget"]),
            ("thinking_token_budget", &body["thinking_token_budget"]),
            ("reasoning_budget_tokens", &body["reasoning_budget_tokens"]),
            ("reasoning.max_tokens", &body["reasoning"]["max_tokens"]),
            (
                "chat_template_kwargs.thinking_budget",
                &template["thinking_budget"],
            ),
            (
                "chat_template_kwargs.reasoning_budget_tokens",
                &template["reasoning_budget_tokens"],
            ),
            ("thinking.budget_tokens", &body["thinking"]["budget_tokens"]),
        ] {
            if value.is_null() {
                continue;
            }
            // Only positive JSON integers enable a budget. A large integer
            // still takes the explicit-budget path, capped by first_limit.
            let tokens = match value.as_number() {
                Some(n) if n.as_str().contains(['.', 'e', 'E']) => {
                    if !n.is_f64() {
                        return Err(format!("{key} must be finite"));
                    }
                    0
                }
                Some(n) if !n.as_str().starts_with('-') => n.as_str().parse().unwrap_or(usize::MAX),
                _ => 0,
            };
            budget.get_or_insert(tokens);
        }
        let budget = if thinking {
            budget.unwrap_or(args.thinking_budget)
        } else {
            0
        };

        let default_temperature = |thinking| {
            args.default_temp.unwrap_or(if !sampling {
                0.
            } else if thinking {
                1.
            } else {
                0.7
            })
        };
        let temperature = number(
            body,
            "temperature",
            default_temperature(thinking),
            0.,
            f32::MAX as f64,
        )?;
        let answer_temperature = if body["temperature"].is_null() {
            default_temperature(false)
        } else {
            temperature
        };
        let top_p = number(body, "top_p", args.default_top_p, 0., 1.)?;
        let top_k = if body["top_k"].is_null() {
            args.default_top_k as usize
        } else {
            integer(&body["top_k"], "top_k", 0, i32::MAX as i128)? as usize
        };
        let presence_penalty = number(
            body,
            "presence_penalty",
            args.default_presence_penalty,
            -2.,
            2.,
        )?;
        let frequency_penalty = number(
            body,
            "frequency_penalty",
            args.default_frequency_penalty,
            -2.,
            2.,
        )?;
        let repetition_penalty = number(
            body,
            "repetition_penalty",
            args.default_repetition_penalty,
            0.,
            10.,
        )?;
        if repetition_penalty == 0. {
            return Err("repetition_penalty must be positive".into());
        }
        let min_p = number(body, "min_p", args.default_min_p, 0., 1.)?;
        let seed = if body["seed"].is_null() || body["seed"] == "" {
            if sampling {
                Uuid::new_v4().as_u128() as u64
            } else {
                0
            }
        } else {
            integer(&body["seed"], "seed", i64::MIN as i128, u64::MAX as i128)? as u64
        };
        if metal
            && api != Api::Count
            && (temperature != 0.
                || !body["top_p"].is_null() && top_p != 1.
                || !body["top_k"].is_null() && top_k > 1
                || presence_penalty != 0.
                || frequency_penalty != 0.
                || repetition_penalty != 1.
                || min_p != 0.)
        {
            return Err("Metal supports greedy decoding only".into());
        }
        let sampling = sampling.then_some(Sampling {
            temperature,
            top_p,
            top_k,
            seed,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            min_p,
        });
        let raw_mode = if body["qwen4_mode"].is_null() {
            &body["mode"]
        } else {
            &body["qwen4_mode"]
        };
        let mode = raw_mode
            .as_str()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| matches!(s.as_str(), "nospec" | "hybrid" | "dflash2"))
            .unwrap_or_else(|| args.mode.clone());
        let stop = match api {
            Api::Chat => &body["stop"],
            Api::Anthropic => &body["stop_sequences"],
            _ => &Value::Null,
        };
        let stops = stop
            .as_array()
            .map_or_else(|| std::slice::from_ref(stop), Vec::as_slice)
            .iter()
            .filter_map(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        Ok(Self {
            api,
            model: body["model"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or(&args.model_id)
                .into(),
            mode,
            stream: body["stream"].as_bool() == Some(true),
            include_usage: body["stream_options"]["include_usage"].as_bool() == Some(true),
            stops,
            max_tokens,
            enable_thinking,
            effort: effort.map(str::to_owned),
            preserve_thinking: template["preserve_thinking"].as_bool(),
            budget,
            sampling,
            answer_temperature,
        })
    }

    pub fn first_limit(&self, room: usize, reserve: usize) -> usize {
        if self.budget > 0 {
            self.budget
                .min(room.saturating_sub(2048).max(room / 2))
                .max(1)
        } else if self.thinking() && room > 64 {
            room - reserve.min(64.max(room / 3))
        } else {
            room
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use serde_json::json;

    #[test]
    fn limits_and_budget_precedence() {
        let args = Args::parse_from(["server", "--thinking-budget", "8192"]);
        let body = json!({"max_tokens":20,"max_completion_tokens":65,"thinking_budget":0,"reasoning":{"max_tokens":1},"seed":-1});
        let opt = Options::parse(Api::Chat, &body, &args, true, false).unwrap();
        assert_eq!(opt.max_tokens, 65);
        assert_eq!(opt.sampling.as_ref().unwrap().seed, u64::MAX);
        assert_eq!(opt.answer_temperature, 0.7);
        for (room, want) in [(64, 64), (65, 1), (512, 342), (32768, 32256)] {
            assert_eq!(opt.first_limit(room, 512), want);
        }
        let opt = Options::parse(
            Api::Responses,
            &json!({"max_output_tokens":32768,"max_tokens":1}),
            &args,
            false,
            false,
        )
        .unwrap();
        assert_eq!(opt.max_tokens, 32768);
        assert_eq!(opt.first_limit(32768, 512), 8192);
        assert_eq!(opt.first_limit(8, 512), 4);
    }

    #[test]
    fn invalid_numbers_are_not_defaults() {
        let args = Args::parse_from(["server"]);
        for v in [
            json!({"max_tokens":0}),
            json!({"max_tokens":true}),
            json!({"seed":"4"}),
            json!({"seed":-9223372036854775809i128}),
            json!({"top_k":3.1}),
            json!({"temperature":-1}),
            json!({"top_p":1.1}),
            json!({"presence_penalty":-3}),
            json!({"repetition_penalty":0}),
        ] {
            assert!(
                Options::parse(Api::Chat, &v, &args, false, false).is_err(),
                "{v}"
            );
        }
    }
}
