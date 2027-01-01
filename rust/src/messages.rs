//! Normalize request histories for the same chat template across all APIs.
use crate::{
    media::{has_media, is_media, is_vision},
    tokenizer::python_json,
    toolcalls::parse_json,
};
use serde_json::{Value, json};
use uuid::Uuid;

const MEDIA_ERROR: &str = "unsupported media type or location";

fn invalid_images(item: &Value, kind: &str) -> bool {
    has_media(item)
        && (item.get("type").is_some_and(|v| v != "message")
            || item.get("role").is_some_and(|v| v != "user")
            || !item["content"].as_array().is_some_and(|parts| {
                parts.iter().all(|part| {
                    !has_media(part) || (part["type"] == kind && !has_media(&part["content"]))
                })
            }))
}

fn check_blocks(blocks: &[Value], nested: bool) -> Result<(), String> {
    for part in blocks {
        if part.is_string() {
            continue;
        }
        if !part.is_object() {
            return Err("content blocks must be strings or objects".into());
        }
        let kind = part["type"].as_str().unwrap_or("");
        if is_media(kind) && (nested || !is_vision(kind)) {
            return Err("unsupported media type or location".into());
        }
        if kind == "tool_result" && part.get("is_error").is_some_and(|v| !v.is_boolean()) {
            return Err("tool_result.is_error must be a boolean".into());
        }
        let text = &part["text"];
        if !text.is_string()
            && (!text.is_null() || matches!(kind, "text" | "input_text" | "output_text"))
        {
            return Err("text must be a string".into());
        }
        if let Some(parts) = part["content"].as_array() {
            check_blocks(parts, true)?;
        }
    }
    Ok(())
}

fn checked_messages<'a>(body: &'a Value, kind: &str) -> Result<&'a [Value], String> {
    let messages: &[Value] = match &body["messages"] {
        Value::Null if kind != "chat" => &[],
        Value::Array(items) => items,
        _ => return Err("messages must be a list".into()),
    };
    if kind != "count" && messages.is_empty() {
        return Err("messages must be a non-empty list".into());
    }
    for m in messages {
        if !m.is_object() {
            return Err("message must be an object".into());
        }
        if !m["role"].is_null() && !m["role"].is_string() {
            return Err("role must be a string".into());
        }
        match &m["content"] {
            Value::Null | Value::String(_) => {}
            Value::Array(parts) => check_blocks(parts, false)?,
            _ => return Err("content must be a string, list, or null".into()),
        }
    }
    Ok(messages)
}

fn function_tools(value: &Value) -> Result<Vec<Value>, String> {
    if value.is_null() {
        return Ok(vec![]);
    }
    let tools = value.as_array().ok_or("tools must be a list")?;
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        let wrapped = !tool["function"].is_null();
        let function = if wrapped { &tool["function"] } else { tool };
        let mut fields = function
            .as_object()
            .ok_or("tools entries must be objects")?
            .clone();
        if !(tool["type"].is_null()
            || tool["type"] == "function"
            || (tool["type"] == "custom" && tool.get("input_schema").is_some()))
        {
            return Err("only function tools are supported".into());
        }
        if function["name"]
            .as_str()
            .is_none_or(|name| name.trim().is_empty())
        {
            return Err("tool function name must be a non-empty string".into());
        }
        for key in ["parameters", "input_schema"] {
            if !function[key].is_null() && !function[key].is_object() {
                return Err(format!("tool {key} must be an object"));
            }
        }
        // Preserve insertion order because the template serializes the whole declaration.
        let mut wrapper = if wrapped {
            tool.clone()
        } else {
            fields.shift_remove("type");
            json!({})
        };
        let schema = fields.shift_remove("input_schema");
        if function["parameters"].is_null() {
            fields.insert(
                "parameters".into(),
                schema
                    .filter(Value::is_object)
                    .unwrap_or_else(|| json!({"type":"object","properties":{}})),
            );
        }
        wrapper["type"] = "function".into();
        wrapper["function"] = Value::Object(fields);
        out.push(wrapper);
    }
    Ok(out)
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn call(id: &Value, name: Option<&Value>, arguments: String) -> Value {
    let id = if truthy(id) {
        id.clone()
    } else {
        format!("call_{}", &Uuid::new_v4().simple().to_string()[..12]).into()
    };
    json!({"id": id, "type":"function",
           "function":{"name":name.cloned().unwrap_or_else(||"".into()),"arguments":arguments}})
}

// Anthropic tool results with object content use str(dict) in the reference.
fn repr(value: &Value) -> String {
    fn quoted(text: &str) -> String {
        let debug = format!("{text:?}");
        if text.contains('\'') && !text.contains('"') {
            return debug;
        }
        let inner = debug[1..debug.len() - 1]
            .replace("\\\"", "\"")
            .replace('\'', "\\'");
        format!("'{inner}'")
    }
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => python_json(n).unwrap_or_else(|_| n.to_string()),
        Value::String(s) => quoted(s),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(obj) => {
            let fields: Vec<_> = obj
                .iter()
                .map(|(k, v)| format!("{}: {}", quoted(k), repr(v)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
    }
}

fn text_blocks(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|b| b["type"] == "text")
            .filter_map(|b| b["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        _ => repr(value),
    }
}

fn anthropic(body: &mut Value, kind: &str) -> Result<Vec<Value>, String> {
    let messages = checked_messages(body, kind)?;
    let system = &body["system"];
    match system {
        Value::Array(parts) => check_blocks(parts, false)?,
        Value::Null | Value::String(_) => {}
        _ => return Err("system must be a string or list".into()),
    }
    if messages.iter().any(|item| invalid_images(item, "image")) || has_media(system) {
        return Err(MEDIA_ERROR.into());
    }
    if kind == "anthropic"
        && let Some(stops) = body.get("stop_sequences")
        && !stops.as_array().is_some_and(|items| {
            items
                .iter()
                .all(|s| s.as_str().is_some_and(|s| !s.is_empty()))
        })
    {
        return Err("stop_sequences must be a list of non-empty strings".into());
    }
    let mut out = Vec::new();
    let system = text_blocks(system);
    if !system.is_empty() {
        out.push(json!({"role":"system","content":system}));
    }
    for m in messages {
        let role = m.get("role").cloned().unwrap_or_else(|| "user".into());
        let Some(blocks) = m["content"].as_array() else {
            let content = match m.get("content") {
                Some(Value::Null) => "None",
                Some(Value::String(s)) => s,
                _ => "",
            };
            out.push(json!({"role":role,"content":content}));
            continue;
        };
        let mut text = vec![];
        let mut calls = vec![];
        let before = out.len();
        for b in blocks {
            match b["type"].as_str().unwrap_or("") {
                "text" => text.push(b["text"].as_str().unwrap_or("")),
                "thinking" | "redacted_thinking" => {
                    if let Some(s) = b["thinking"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .or_else(|| b["text"].as_str())
                        && !s.is_empty()
                    {
                        text.push(s);
                    }
                }
                "tool_use" if role == "assistant" => {
                    let args = match b.get("input") {
                        Some(v) => python_json(v)?,
                        None => "{}".into(),
                    };
                    calls.push(call(&b["id"], b.get("name"), args));
                }
                "tool_result" if role != "assistant" => {
                    let mut msg = json!({"role":"tool",
                        "tool_call_id":b.get("tool_use_id").cloned().unwrap_or_else(||"".into()),
                        "content":text_blocks(&b["content"])});
                    if let Some(value) = b.get("is_error") {
                        msg["is_error"] = value.clone();
                    }
                    out.push(msg);
                }
                _ => {}
            }
        }
        if has_media(m) {
            let parts: Vec<_> = blocks
                .iter()
                .filter(|part| part["type"] != "tool_result")
                .collect();
            out.push(json!({"role":role,"content":parts}));
        } else if !text.is_empty() || before == out.len() {
            let mut msg = json!({"role":role,"content":text.join("\n")});
            if !calls.is_empty() {
                msg["tool_calls"] = calls.into();
            }
            out.push(msg);
        }
    }
    match body["thinking"]["type"].as_str() {
        Some("disabled") => body["reasoning_effort"] = "off".into(),
        Some("enabled") => body["reasoning_effort"] = "high".into(),
        _ => {}
    }
    Ok(out)
}

fn history_text(value: &Value) -> Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) if parts.iter().all(|p| p["text"].is_string()) => Ok(parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n")),
        _ => python_json(value),
    }
}

fn assistant(messages: &mut Vec<Value>, separate: bool) -> &mut Value {
    if messages.last().is_none_or(|m| {
        m["role"] != "assistant" || (separate && (m["content"] != "" || !m["tool_calls"].is_null()))
    }) {
        messages.push(json!({"role":"assistant","content":""}));
    }
    messages.last_mut().unwrap()
}

fn responses(body: &Value) -> Result<Vec<Value>, String> {
    let mut out = vec![];
    match &body["instructions"] {
        Value::Null => {}
        Value::String(s) => {
            if !s.is_empty() {
                out.push(json!({"role":"system","content":s}));
            }
        }
        _ => return Err("instructions must be a string".into()),
    }
    let items = match body.get("input") {
        None => {
            out.push(json!({"role":"user","content":""}));
            return Ok(out);
        }
        Some(Value::String(s)) => {
            out.push(json!({"role":"user","content":s}));
            return Ok(out);
        }
        Some(Value::Null) => &[][..],
        Some(Value::Array(values)) => values.as_slice(),
        _ => return Err("`input` must be a string or list".into()),
    };
    for item in items {
        if item.is_object() && (item["type"].is_null() || item["type"] == "message") {
            match &item["content"] {
                Value::Null | Value::String(_) => {}
                Value::Array(blocks) => check_blocks(blocks, false)?,
                _ => return Err("content must be a string or list".into()),
            }
        }
    }
    if items.iter().any(|item| invalid_images(item, "input_image")) {
        return Err(MEDIA_ERROR.into());
    }
    for item in items.iter().filter(|v| v.is_object()) {
        match item["type"].as_str().unwrap_or("message") {
            "reasoning" => {
                let Some(source) = [&item["content"], &item["summary"]]
                    .into_iter()
                    .find(|v| truthy(v))
                else {
                    continue;
                };
                let text = history_text(source)?;
                if !text.is_empty() {
                    let msg = assistant(&mut out, true);
                    let previous = msg["reasoning_content"].as_str().unwrap_or("");
                    msg["reasoning_content"] = format!("{previous}{text}").into();
                }
            }
            "function_call" => {
                let args = match item.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(v) => python_json(v)?,
                    None => "{}".into(),
                };
                let id = if truthy(&item["call_id"]) {
                    &item["call_id"]
                } else {
                    &item["id"]
                };
                let msg = assistant(&mut out, false);
                if msg["tool_calls"].is_null() {
                    msg["tool_calls"] = json!([]);
                }
                msg["tool_calls"]
                    .as_array_mut()
                    .unwrap()
                    .push(call(id, item.get("name"), args));
            }
            "function_call_output" => out.push(json!({"role":"tool",
                "tool_call_id":item.get("call_id").cloned().unwrap_or_else(||"".into()),
                "content":history_text(&item["output"])?})),
            _ => {
                let role = item.get("role").cloned().unwrap_or_else(|| "user".into());
                if has_media(item) {
                    out.push(json!({"role":role,"content":item["content"]}));
                    continue;
                }
                let text = history_text(&item["content"])?;
                if role == "assistant" {
                    assistant(&mut out, true)["content"] = text.into();
                } else {
                    let mut msg = json!({"role":role,"content":text});
                    if role == "tool"
                        && let Some(id) = item.get("tool_call_id")
                    {
                        msg["tool_call_id"] = id.clone();
                    }
                    out.push(msg);
                }
            }
        }
    }
    if out.is_empty() {
        return Err("`input` is empty".into());
    }
    Ok(out)
}

/// Validate and map the message fields. The HTTP layer validates sampling
/// and length settings separately and handles Chat media before normalization.
pub fn convert(kind: &str, body: &mut Value) -> Result<(Vec<Value>, Vec<Value>), String> {
    if !body.is_object() {
        return Err("request body must be a JSON object".into());
    }
    if !body["model"].is_null() && !body["model"].is_string() {
        return Err("model must be a string".into());
    }
    let tools = function_tools(&body["tools"])?;
    let messages = match kind {
        "chat" => {
            if !body["stream_options"].is_null() && !body["stream_options"].is_object() {
                return Err("stream_options must be an object".into());
            }
            checked_messages(body, kind)?.to_vec()
        }
        "responses" => responses(body)?,
        "anthropic" | "count" => anthropic(body, kind)?,
        _ => return Err("unknown request type".into()),
    };
    Ok((messages, tools))
}

fn normalize_part(mut part: Value) -> Option<Value> {
    let kind = part["type"].as_str().unwrap_or("");
    if part.is_string() {
        return Some(json!({"type":"text","text":part}));
    }
    if kind == "input_image" {
        part["type"] = "image_url".into();
        return Some(part);
    }
    if is_vision(kind) || matches!(kind, "audio" | "audio_url") {
        return Some(part);
    }
    if matches!(kind, "text" | "input_text" | "output_text") || part.get("text").is_some() {
        return Some(json!({"type":"text","text":part["text"].as_str().unwrap_or("")}));
    }
    None
}

pub fn normalize(mut messages: Vec<Value>) -> Result<Vec<Value>, String> {
    for m in &mut messages {
        if !m.is_object() {
            return Err("message must be an object".into());
        }
        if m["content"].is_null() {
            m["content"] = "".into();
        }
        if let Some(parts) = m["content"].as_array_mut() {
            let converted: Vec<_> = std::mem::take(parts)
                .into_iter()
                .filter_map(normalize_part)
                .collect();
            m["content"] = if converted.is_empty() {
                "".into()
            } else {
                converted.into()
            };
        }
        if m["role"] != "assistant" || !truthy(&m["tool_calls"]) {
            continue;
        }
        for call in m["tool_calls"]
            .as_array_mut()
            .ok_or("tool_calls must be a list")?
        {
            if !call.is_object() {
                return Err("tool call must be an object".into());
            }
            if call["function"].is_null() {
                call["function"] = json!({});
            }
            let function = &mut call["function"];
            if !function.is_object() {
                return Err("tool call function must be an object".into());
            }
            let args = &mut function["arguments"];
            match args {
                Value::Null => *args = json!({}),
                Value::String(raw) => {
                    let text = raw.trim();
                    *args = if text.is_empty() {
                        json!({})
                    } else {
                        match parse_json(text) {
                            Some(v) if v.is_object() => v,
                            Some(v) => json!({"value":v}),
                            None => json!({"raw":text}),
                        }
                    };
                }
                _ => {}
            }
        }
    }
    Ok(messages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_media_survives_until_preprocessing() {
        let mut body = json!({"messages":[{"role":"user","content":["a",{"type":"input_image","image_url":"data:,img"}]}]});
        let (raw, _) = convert("chat", &mut body).unwrap();
        assert_eq!(raw[0]["content"][1]["type"], "input_image");
        let normalized = normalize(raw).unwrap();
        assert_eq!(
            normalized[0]["content"],
            json!([{"type":"text","text":"a"},{"type":"image_url","image_url":"data:,img"}])
        );
        assert_eq!(convert("count", &mut body).unwrap_err(), MEDIA_ERROR);
    }

    #[test]
    fn anthropic_count_and_messages_share_tool_history() {
        let mut body = json!({"thinking":{"type":"disabled"},
            "tools":[{"name":"f","input_schema":{"type":"object"}}],
            "messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"plan"},
                {"type":"tool_use","id":"call_1","name":"f","input":{"q":"中文"}}]},
                {"role":"user","content":[{"type":"text","text":"next"},
                    {"type":"tool_result","tool_use_id":"call_1","is_error":true,"content":{"ok":false}}]}]});
        let result = convert("count", &mut body.clone()).unwrap();
        assert_eq!(result, convert("anthropic", &mut body).unwrap());
        assert_eq!(body["reasoning_effort"], "off");
        let (messages, tools) = result;
        assert_eq!(
            tools[0],
            json!({"type":"function","function":{"name":"f","parameters":{"type":"object"}}})
        );
        assert_eq!(
            messages[1],
            json!({"role":"tool","tool_call_id":"call_1","content":"{'ok': False}","is_error":true})
        );
        assert_eq!(messages[2]["content"], "next");
        assert_eq!(
            normalize(messages).unwrap()[0]["tool_calls"][0]["function"]["arguments"],
            json!({"q":"中文"})
        );
    }

    #[test]
    fn responses_keep_parallel_calls_and_out_of_order_results() {
        let mut body = json!({"input":[
            {"type":"reasoning","content":[{"text":""}],"summary":"unused"},
            {"type":"reasoning","summary":"plan"},
            {"type":"function_call","name":"a","id":"x","arguments":"{\"x\":1,\"x\":2}"},
            {"type":"function_call","name":"b","call_id":"y","arguments":{"type":"image"}},
            {"type":"function_call_output","call_id":"y","output":"two"},
            {"type":"function_call_output","call_id":"x","output":"one"}]});
        let (raw, _) = convert("responses", &mut body).unwrap();
        let msgs = normalize(raw).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["reasoning_content"], "plan");
        assert_eq!(
            msgs[0]["tool_calls"][0]["function"]["arguments"],
            json!({"raw":"{\"x\":1,\"x\":2}"})
        );
        assert_eq!(msgs[0]["tool_calls"][1]["id"], "y");
        assert_eq!(msgs[1]["tool_call_id"], "y");
        assert_eq!(msgs[2]["tool_call_id"], "x");
    }

    #[test]
    #[ignore = "set PYTHONPATH to the repository root for the original server"]
    fn python_message_contract() {
        let python = if cfg!(windows) { "python" } else { "python3" };
        let reference = std::process::Command::new(python)
            .args(["-B","-X","utf8","-c", r#"
import io, json, unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stderr
from tools import serve
from tests import test_serve_anthropic_convert as anthropic, test_serve_validation as val
from tests import test_serve_responses_order as responses

cases = []
validate = serve._validate_body
def capture(body, kind):
    cases.append((kind,body))
    return validate(body,kind)

def response_handler(ctx):
    cls = serve.make_handler(ctx)
    original = cls._handle_openai_responses
    def record(self, body):
        cases.append(("responses",body))
        return original(self,body)
    cls._handle_openai_responses = record
    return cls

suite = unittest.TestSuite(val.ValidationTests("test_"+name) for name in (
    "non_object_body_400_all_apis", "invalid_message_structure_400", "responses_invalid_input_400",
    "anthropic_invalid_system_400", "reject_media_by_block_type_before_encoding",
    "invalid_tools_model_stream_options_400", "invalid_tool_entries_400", "valid_tool_shapes_preserved",
    "valid_compat_preserved"))
suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(responses.ResponsesHistoryTests))
with redirect_stderr(io.StringIO()), patch.object(serve,"_validate_body",capture), \
        patch.object(responses,"make_handler",response_handler):
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log).run(suite)
    if not result.wasSuccessful() or not cases:
        raise RuntimeError(log.getvalue())

for kind in ("count", "anthropic"):
    for thinking in ({"type":"disabled"}, {"type":"enabled"}, None):
        cases.append((kind,dict(anthropic.BODY, thinking=thinking, reasoning_effort="xhigh")))
    cases.append((kind,dict(anthropic.BODY, stop_sequences=[""])))
cases.append(("chat",{"messages":[{"role":"assistant", "tool_calls":[
    {"function":{"name":"f","arguments":v}} for v in ('{"x":1e400}', '{"x":[{"k":1,"k":2}]}',
    "", " [1,2] ", "null", "false", '"hi"', '{"x":-0}', "not json")]}]}))
cases.append(("responses",{"input":[{"role":"user","content":"query"},
    {"type":"function_call","name":"f","call_id":"x","arguments":{"type":"image"}},
    {"type":"function_call_output","call_id":"x","output":{"ok":True}}]}))
cases.append(("count",{}))
cases.append(("responses",{}))
cases.append(("responses",{"input":[]}))

def ref(kind, body):
    err = validate(body,kind)
    if err:
        return err
    if kind == "chat":
        msgs,tools,options = body["messages"],serve._function_tools(body.get("tools")),body
    else:
        # Capture the live handler's arguments before inference.
        ctx = val.make_server_ctx()
        ctx.encode_chat = Mock(side_effect=ValueError("captured"))
        handler = Mock()
        handlers = serve.make_handler(ctx)
        {"responses":handlers._handle_openai_responses,
         "count":handlers._handle_anthropic_count_tokens,
         "anthropic":handlers._handle_anthropic_messages}[kind](handler,body)
        if ctx.encode_chat.called:
            msgs,tools,options = ctx.encode_chat.call_args.args
        else:
            code,out = handler._send_json.call_args.args
            if code != 200:
                return out["error"]["message"]
            assert kind == "count" and out == {"input_tokens":0}
            msgs,tools,options = serve.anthropic_to_openai(body)
    return [msgs,tools or [],serve.normalize_messages_for_qwen4(msgs),options.get("reasoning_effort")]

cases.append(("responses",{"input":[{"type":"reasoning","content":[{"text":""}],"summary":"skip"},
    {"type":"reasoning","content":False,"summary":"fallback"}]}))
cases.append(("anthropic",{"messages":[{"role":"user","content":[{"type":"tool_result",
    "tool_use_id":"x","content":{"ok":True,"data":[1,None,"文"]}}]}]}))
for kind,body in cases:
    print(json.dumps([kind,body,ref(kind,body)]))
"#]).output().unwrap();
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let stdout = String::from_utf8(reference.stdout).unwrap();
        assert!(!stdout.is_empty());
        for line in stdout.lines() {
            let (kind, mut body, expected): (String, Value, Value) =
                serde_json::from_str(line).unwrap();
            // The non-Chat reference handlers prepare media before encode_chat.
            let actual = match convert(&kind, &mut body).and_then(|(mut messages, tools)| {
                if kind != "chat" {
                    crate::media::prepare(&mut messages, false)?;
                }
                Ok((messages, tools))
            }) {
                Ok((messages, tools)) => {
                    let normalized = normalize(messages.clone()).unwrap();
                    json!([messages, tools, normalized, body["reasoning_effort"]])
                }
                Err(error) => Value::String(error),
            };
            // Object member order affects rendered prompts, so compare serialized values.
            assert_eq!(actual.to_string(), expected.to_string(), "{line}");
        }
        eprintln!("matched {} reference requests", stdout.lines().count());
    }
}
