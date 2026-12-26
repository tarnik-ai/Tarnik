//! Text-only Mistral 5 Nano chat input for generation after a user turn.
use crate::{Tekken, invalid};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Result;

/// SHA-256 of the published Nano 95B preview and EXLR8 profile's tekken.json.
pub const NANO_SHA256: &str = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c";

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chat {
    pub messages: Vec<Message>,
    pub reasoning_effort: Option<ReasoningEffort>,
}

// This formatter handles one profile of v15 settings. Other vocabularies
// can still be used for ordinary text.
pub(super) fn supports_settings(builder: &Value) -> bool {
    let effort = &builder["reasoning_effort"];
    effort["type"] == "enum"
        && effort["default"] == "high"
        && effort["accepts_none"] == true
        && effort["values"] == json!(["low", "high", "max"])
        && builder["json_schema"]["default"].is_null()
        && builder.as_object().is_some_and(|b| {
            b.keys()
                .all(|k| matches!(k.as_str(), "reasoning_effort" | "json_schema"))
        })
}

impl Tekken {
    /// Format a text conversation. All marker IDs come from the tokenizer.
    /// Message content always goes through ordinary encoding.
    pub fn encode_chat(&self, chat: &Chat) -> Result<Vec<u32>> {
        if !self.nano_chat {
            return Err(invalid("expected the Nano v15 reasoning settings profile"));
        }
        if chat.messages.last().is_none_or(|m| m.role != Role::User) {
            return Err(invalid("text generation requires a final user message"));
        }
        let control = |name: &str| {
            self.special(name)
                .filter(|m| m.is_control)
                .map(|m| m.rank)
                .ok_or_else(|| invalid(format!("missing control marker {name}")))
        };
        let mut ids = vec![control("<s>")?];
        let mut first_user = true;
        let mut previous = None;
        for run in chat
            .messages
            .chunk_by(|a, b| a.role == b.role && a.role != Role::System)
        {
            let role = run[0].role;
            // Normalize before BPE so a merge can span a message boundary.
            let text = run
                .iter()
                .map(|m| m.content.as_str())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            match role {
                Role::System => {
                    if previous == Some(Role::Assistant) {
                        return Err(invalid("system cannot immediately follow assistant"));
                    }
                    ids.push(control("[SYSTEM_PROMPT]")?);
                    ids.extend(self.encode(&text)?);
                    ids.push(control("[/SYSTEM_PROMPT]")?);
                }
                Role::User => {
                    if first_user {
                        let effort = match chat.reasoning_effort {
                            Some(ReasoningEffort::Low) => "low",
                            None | Some(ReasoningEffort::High) => "high",
                            Some(ReasoningEffort::Max) => "max",
                        };
                        // The space after the colon is part of the v15 input.
                        let settings = format!(r#"{{"reasoning_effort": "{effort}"}}"#);
                        ids.push(control("[MODEL_SETTINGS]")?);
                        ids.extend(self.encode(&settings)?);
                        ids.push(control("[/MODEL_SETTINGS]")?);
                        first_user = false;
                    }
                    ids.push(control("[INST]")?);
                    ids.extend(self.encode(&text)?);
                    ids.push(control("[/INST]")?);
                }
                Role::Assistant => {
                    if text.is_empty() {
                        return Err(invalid("missing assistant content"));
                    }
                    // v15 strips trailing ASCII spaces only, after joining
                    // the assistant messages and checking for empty content.
                    ids.extend(self.encode(text.trim_end_matches(' '))?);
                    ids.push(control("</s>")?);
                }
            }
            previous = Some(role);
        }
        Ok(ids)
    }
}
