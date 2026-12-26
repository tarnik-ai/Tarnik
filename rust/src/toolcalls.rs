//! Only complete calls to explicitly declared functions may leave the text stream.
use crate::tokenizer::python_json;
use serde::de::{self, Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::{Value, json, value::RawValue};
use std::collections::HashSet;
use uuid::Uuid;

pub const START: &str = "<tool_call>";
pub const END: &str = "</tool_call>";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reject {
    Undeclared,
    Malformed,
}

// Check duplicate keys before Value deserialization loses them.
struct Object;

impl<'de> Visitor<'de> for Object {
    type Value = Vec<(String, &'de RawValue)>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("tool arguments")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut entries = Vec::new();
        let mut names = HashSet::new();
        while let Some((name, value)) = map.next_entry::<String, &'de RawValue>()? {
            if !names.insert(name.clone()) {
                return Err(de::Error::custom("duplicate tool argument"));
            }
            entries.push((name, value));
        }
        Ok(entries)
    }
}

fn object(text: &str) -> Option<Vec<(String, &RawValue)>> {
    let mut parser = serde_json::Deserializer::from_str(text);
    let fields = parser.deserialize_map(Object).ok()?;
    parser.end().ok()?;
    Some(fields)
}

fn pair(key: &str, value: String) -> Option<String> {
    Some(format!("{}: {value}", python_json(&key).ok()?))
}

fn canonical(raw: &RawValue, depth: usize) -> Option<String> {
    if depth > 128 {
        return None;
    }
    let text = raw.get();
    match text.as_bytes()[0] {
        b'{' => {
            let mut fields = vec![];
            for (key, value) in object(text)? {
                fields.push(pair(&key, canonical(value, depth + 1)?)?);
            }
            Some(format!("{{{}}}", fields.join(", ")))
        }
        b'[' => {
            let values = serde_json::from_str::<Vec<&RawValue>>(text).ok()?;
            let mut items = vec![];
            for value in values {
                items.push(canonical(value, depth + 1)?);
            }
            Some(format!("[{}]", items.join(", ")))
        }
        b'"' => python_json(&serde_json::from_str::<String>(text).ok()?).ok(),
        b'-' | b'0'..=b'9' if text.contains(['.', 'e', 'E']) => finite(text.parse().ok()?),
        _ => Some(if text == "-0" { "0" } else { text }.to_owned()),
    }
}

fn finite(n: f64) -> Option<String> {
    if !n.is_finite() {
        return None;
    }
    python_json(&n).ok()
}

/// Apply the same duplicate-key and finite-number checks to calls in history.
pub fn parse_json(text: &str) -> Option<Value> {
    let raw = serde_json::from_str::<&RawValue>(text).ok()?;
    serde_json::from_str(&canonical(raw, 0)?).ok()
}

// Python reports a duplicate or nonfinite argument even if a later syntax
// error would otherwise let the XML parameter fall back to plain text.
fn invalid_argument(text: &str, error: &serde_json::Error) -> bool {
    if text.starts_with(['[', '{']) {
        let mut prefix = serde_json::Deserializer::from_str(text).into_iter::<&RawValue>();
        if let Some(Ok(value)) = prefix.next() {
            return canonical(value, 0).is_none();
        }
    }
    let rest = text
        .splitn(error.line().max(1), '\n')
        .last()
        .and_then(|s| s.get(error.column().saturating_sub(1)..))
        .unwrap_or("");
    // Arbitrary-precision JSON accepts 1e600. Check the complete scalars
    // before the syntax error, skipping quoted strings as a single value.
    let mut scan = text;
    while scan.len() > rest.len() {
        scan = scan.trim_start_matches(['{', '}', '[', ']', ':', ',', ' ', '\n', '\r', '\t']);
        let Ok(raw) = <&RawValue>::deserialize(&mut serde_json::Deserializer::from_str(scan))
        else {
            break;
        };
        let value = raw.get();
        if matches!(value.as_bytes()[0], b'-' | b'0'..=b'9') && canonical(raw, 0).is_none() {
            return true;
        }
        scan = &scan[value.len()..];
    }
    (error.to_string().starts_with("expected value")
        && (rest.starts_with("NaN") || rest.starts_with("Infinity")))
        || (error.to_string().starts_with("invalid number") && rest.starts_with("Infinity"))
}

fn decimal(text: &str) -> String {
    let digits = text
        .chars()
        .map(|ch| match ch {
            '０'..='９' => char::from(b'0' + (ch as u32 - '０' as u32) as u8),
            _ => ch,
        })
        .collect::<String>();
    if digits.match_indices('_').all(|(i, _)| {
        digits[..i].ends_with(|c: char| c.is_ascii_digit())
            && digits[i + 1..].starts_with(|c: char| c.is_ascii_digit())
    }) {
        digits.replace('_', "")
    } else {
        digits
    }
}

fn coerce(raw: &str, kind: &Value) -> Option<String> {
    let val = raw.trim();
    let kind = if kind.is_null() {
        None
    } else {
        Some(kind.as_str().unwrap_or(""))
    };
    match kind {
        Some("string") => return python_json(&raw).ok(),
        Some("boolean") => {
            return val
                .to_ascii_lowercase()
                .parse::<bool>()
                .ok()
                .map(|b| b.to_string());
        }
        Some("integer") => {
            let digits = decimal(val);
            let magnitude = digits.strip_prefix(['-', '+']).unwrap_or(&digits);
            if !magnitude.is_empty() && magnitude.bytes().all(|c| c.is_ascii_digit()) {
                let nonzero = magnitude.trim_start_matches('0');
                let sign = if digits.starts_with('-') { "-" } else { "" };
                return Some(if nonzero.is_empty() {
                    "0".to_owned()
                } else {
                    format!("{sign}{nonzero}")
                });
            }
        }
        _ => {}
    }
    match serde_json::from_str::<&RawValue>(val) {
        Ok(value) => {
            let result = canonical(value, 0)?;
            let first = val.as_bytes()[0];
            match kind {
                None if !matches!(first, b'"' | b'n') => return Some(result),
                Some("number") if matches!(first, b'-' | b'0'..=b'9') => return Some(result),
                Some("array") if first == b'[' => return Some(result),
                Some("object") if first == b'{' => return Some(result),
                _ => {}
            }
        }
        Err(error) if invalid_argument(val, &error) => return None,
        Err(_) if kind == Some("number") => {
            if let Ok(n) = decimal(val).parse() {
                return finite(n);
            }
        }
        _ => {}
    }
    if matches!(kind, Some("object" | "array")) {
        return None;
    }
    python_json(&raw).ok()
}

fn declaration<'a>(name: &str, tools: &'a [Value]) -> Option<&'a Value> {
    tools
        .iter()
        .rev()
        .map(|tool| {
            tool.get("function")
                .filter(|f| f.is_object())
                .unwrap_or(tool)
        })
        .find(|f| !name.is_empty() && f["name"].as_str() == Some(name))
}

fn named_tag<'a>(input: &'a str, tag: &str) -> Option<(&'a str, &'a str)> {
    let (name, tail) = input.strip_prefix(tag)?.split_once('>')?;
    if name.is_empty() || name.contains('<') || name.contains(char::is_whitespace) {
        return None;
    }
    Some((name, tail))
}

fn xml_arguments(body: &str, function: &Value) -> Option<String> {
    let schema = function
        .get("parameters")
        .filter(|v| v.as_object().is_some_and(|p| !p.is_empty()))
        .unwrap_or(&function["input_schema"]);
    let mut rest = body.strip_suffix("</function>").unwrap_or(body).trim();
    let mut args = Vec::new();
    let mut keys = HashSet::new();
    while !rest.is_empty() {
        let (key, tail) = named_tag(rest, "<parameter=")?;
        let (raw, after) = tail.split_once("</parameter>")?;
        if raw.contains("<parameter=") || !keys.insert(key) {
            return None;
        }
        let raw = raw.strip_prefix('\r').unwrap_or(raw);
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        let kind = &schema["properties"][key]["type"];
        args.push(pair(key, coerce(raw, kind)?)?);
        rest = after.trim_start();
    }
    Some(format!("{{{}}}", args.join(", ")))
}

fn json_call(text: &str) -> Option<(String, String)> {
    let mut name: Option<String> = None;
    let mut arguments = "{}".to_owned();
    for (key, raw) in object(text)? {
        match key.as_str() {
            "name" => name = serde_json::from_str(raw.get()).ok(),
            "arguments" if raw.get().starts_with('"') => {
                arguments = serde_json::from_str(raw.get()).ok()?;
                let nested: &RawValue = serde_json::from_str(&arguments).ok()?;
                if !nested.get().starts_with('{') {
                    return None;
                }
                canonical(nested, 0)?;
            }
            "arguments" if raw.get().starts_with('{') => arguments = canonical(raw, 0)?,
            "arguments" => return None,
            _ => {
                canonical(raw, 0)?;
            }
        }
    }
    Some((name.filter(|n| !n.is_empty())?, arguments))
}

/// Classify only after the closing special token arrives. Preserve rejected
/// blocks verbatim and use the rejection kind for the request's warning counters.
pub fn classify(inner: &str, tools: &[Value]) -> Result<Value, Reject> {
    let text = inner.trim();
    let (name, args) = if let Some((name, body)) = named_tag(text, "<function=") {
        let function = declaration(name, tools);
        let args =
            xml_arguments(body, function.unwrap_or(&Value::Null)).ok_or(Reject::Malformed)?;
        function.ok_or(Reject::Undeclared)?;
        (name.to_owned(), args)
    } else {
        let (name, args) = json_call(text).ok_or(Reject::Malformed)?;
        declaration(&name, tools).ok_or(Reject::Undeclared)?;
        (name, args)
    };
    let id = Uuid::new_v4().simple().to_string();
    Ok(
        json!({"id": format!("call_{}", &id[..24]), "type": "function",
              "function": {"name": name, "arguments": args}}),
    )
}

#[cfg(test)]
pub fn parse_call(inner: &str, tools: &[Value]) -> Option<Value> {
    classify(inner, tools).ok()
}

#[cfg(test)]
pub fn parse(text: &str, tools: &[Value]) -> (String, Vec<Value>) {
    if tools.is_empty() {
        return (text.to_owned(), vec![]);
    }
    let mut content = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((before, tail)) = rest.split_once(START) {
        let Some((body, after)) = tail.split_once(END) else {
            break;
        };
        content.push_str(before);
        if let Some(call) = parse_call(body, tools) {
            calls.push(call);
        } else {
            content.push_str(START);
            content.push_str(body);
            content.push_str(END);
        }
        rest = after;
    }
    content.push_str(rest);
    (content, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_rejections_in_order() {
        let tools = [json!({"name":"demo"})];
        let accepted = format!("{START}<function=demo>{END}");
        let rejected = format!("{START}<function=Demo>{END}");
        let open = format!("{START}<function=demo>");
        let text = format!("before{accepted}a{rejected}b{accepted}{open}");
        assert_eq!(parse(&text, &[]), (text.clone(), vec![]));
        let (content, calls) = parse(&text, &tools);
        assert_eq!(content, format!("beforea{rejected}b{open}"));
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(calls[0]["id"].as_str().unwrap().len(), 29);
        assert_eq!(calls[0]["function"]["arguments"], "{}");
        assert_eq!(classify("<function=Demo>", &tools), Err(Reject::Undeclared));
    }

    #[test]
    fn reject_ambiguous_or_incomplete_parameters() {
        assert!(parse_json(r#"{"x":[{"k":1,"k":2}]}"#).is_none());
        assert!(parse_json(r#"{"x":1e700}"#).is_none());
        assert_eq!(parse_json("[1,2]"), Some(json!([1, 2])));
        let tools = [json!({"name":"f","input_schema":{"properties":{"x":{"type":"object"}}}})];
        for body in [
            "<function=f><parameter=x><parameter=y>1</parameter>",
            "<function=f><parameter=x>1</parameter>",
            "<function=f><parameter=y>1</parameter><parameter=y>1</parameter>",
            r#"{"name":"f","name":"f"}"#,
            r#"{"name":"f","arguments":{"x":[{"k":1,"k":2}]}}"#,
            r#"{"name":"f","arguments":"{\"x\":1e700}"}"#,
            r#"{"name":"f","arguments":[1]}"#,
        ] {
            assert_eq!(classify(body, &tools), Err(Reject::Malformed), "{body}");
        }
    }

    #[test]
    fn preserve_parameter_types_and_precision() {
        let tools = [
            json!({"type":"function","function":{"name":"f","parameters":{"properties":{
                "enabled":{"type":"boolean"},"n":{"type":"number"},"s":{"type":"string"}
            }}}}),
        ];
        let call = parse_call(
            concat!(
                "<function=f><parameter=enabled> TRUE </parameter>",
                "<parameter=n>.5</parameter><parameter=s>\r\n NaN \n</parameter>",
                "<parameter=ids>[18446744073709551619,-0]</parameter></function>"
            ),
            &tools,
        )
        .unwrap();
        assert_eq!(
            call["function"]["arguments"],
            r#"{"enabled": true, "n": 0.5, "s": " NaN ", "ids": [18446744073709551619, 0]}"#
        );
        let call = parse_call(r#"{"name":"f","arguments":" {\"x\":1} "}"#, &tools).unwrap();
        assert_eq!(call["function"]["arguments"], r#" {"x":1} "#);
    }

    #[test]
    #[ignore = "set PYTHONPATH to the repository root for the original server"]
    fn python_tool_contract() {
        let reference = std::process::Command::new("python3")
            .args(["-B", "-c", r#"
from tools import serve
from tests import test_serve_tool_call_contract as cases, test_audit_trust_boundaries as audit
import io, json, unittest
rows = []
def save(inner, tools, closed, parsed, raw, rejection):
    text = serve.TAG_TC_START + inner + (serve.TAG_TC_END if closed else "")
    rows.append([text, tools, raw, parsed, rejection, inner, closed])

gate_parse = serve.ToolCallGate.parse
def capture(self, inner_text, closed=True):
    prev = self.counts["tc_undeclared_fn"]
    parsed, raw = gate_parse(self, inner_text, closed)
    save(inner_text, self.tools, closed, parsed, raw, self.counts["tc_undeclared_fn"] > prev)
    return parsed, raw
serve.ToolCallGate.parse = capture

# The audit tests import the reference via a different path.
def audited(inner, tools):
    return serve.ToolCallGate(tools).parse(inner)[0]
audit.serve.parse_qwen4_tool_call = audited
loader = unittest.defaultTestLoader
suite = loader.loadTestsFromModule(cases)
suite.addTests(loader.loadTestsFromTestCase(audit.ToolMarkerTests))
log = io.StringIO()
run = unittest.TextTestRunner(stream=log).run(suite)
if not run.wasSuccessful() or not rows:
    raise RuntimeError(log.getvalue())

for kind in (None, "string", "boolean", "number", "integer", "array", "object", ["number","null"]):
    gate = serve.ToolCallGate([{"name": "f", "input_schema": {"properties": {"x": {"type": kind}}}}])
    for value in ("true", "false", " True ", "NaN", "[NaN]", "-Infinity", ".5", "+1", "1e400",
                  "4_5", "１２", "null", '"name"', "[]", "{}", '{"k":1,"k":2}', '{"k":-0}',
                  "[18446744073709551619]", '{"x":1,"x":2}bad', '{"u":1e600,"v":1,}',
                  '{"text":"1e600","v":1,}', '{"n":\n1e600,}', '[1, "1e600", null,]'):
        gate.parse("<function=f><parameter=x>" + value + "</parameter></function>")
for row in rows:
    print(json.dumps(row))
"#]).output().unwrap();
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let stdout = String::from_utf8(reference.stdout).unwrap();
        assert!(!stdout.is_empty());
        for line in stdout.lines() {
            let (text, tools, raw, expected, undeclared, inner, closed): (
                String,
                Vec<Value>,
                String,
                Option<Value>,
                bool,
                String,
                bool,
            ) = serde_json::from_str(line).unwrap();
            let (content, calls) = parse(&text, &tools);
            assert_eq!(content, raw, "{line}");
            assert_eq!(calls.len(), usize::from(expected.is_some()), "{line}");
            if let Some(call) = expected {
                assert_eq!(calls[0]["type"], call["type"]);
                assert_eq!(calls[0]["function"], call["function"], "{line}");
            } else if closed {
                let rejection = if undeclared {
                    Reject::Undeclared
                } else {
                    Reject::Malformed
                };
                assert_eq!(classify(&inner, &tools), Err(rejection), "{line}");
            }
        }
        eprintln!("matched {} reference tool blocks", stdout.lines().count());
    }
}
