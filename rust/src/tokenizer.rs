//! Local tokenizer and Qwen chat-template rendering.
use std::{
    fmt, fs, io,
    path::Path,
    sync::{Arc, Mutex},
};

use minijinja::value::{Object, ObjectRepr, ValueKind, from_args};
use minijinja::{Environment, Error, ErrorKind, Value as JinjaValue, context};
use serde::Serialize;
use serde_json::Value;

// Python's json.dumps(ensure_ascii=False) includes these spaces in model input.
struct PythonJson;

impl serde_json::ser::Formatter for PythonJson {
    fn begin_array_value<W: io::Write + ?Sized>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first { Ok(()) } else { out.write_all(b", ") }
    }

    fn begin_object_key<W: io::Write + ?Sized>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(out, first)
    }

    fn begin_object_value<W: io::Write + ?Sized>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }

    fn write_number_str<W: io::Write + ?Sized>(
        &mut self,
        out: &mut W,
        text: &str,
    ) -> io::Result<()> {
        if !text.contains(['.', 'e', 'E']) {
            return out.write_all(text.as_bytes());
        }
        let n = text
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "non-finite number"))?;
        self.write_f64(out, n)
    }

    fn write_f64<W: io::Write + ?Sized>(&mut self, out: &mut W, n: f64) -> io::Result<()> {
        if n == 0.0 || (1e-4..1e16).contains(&n.abs()) {
            return serde_json::ser::CompactFormatter.write_f64(out, n);
        }
        let value = format!("{n:e}");
        let (mantissa, exponent) = value.split_once('e').unwrap();
        write!(out, "{mantissa}e{:+03}", exponent.parse::<i32>().unwrap())
    }
}

pub fn python_json(value: &impl Serialize) -> Result<String, String> {
    let mut out = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut out, PythonJson,
        ))
        .map_err(|e| e.to_string())?;
    String::from_utf8(out).map_err(|e| e.to_string())
}

// Keep IDs beyond MiniJinja's integer range opaque until the template emits JSON.
#[derive(Debug)]
struct LargeInteger(serde_json::Number);

impl Object for LargeInteger {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Plain
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.as_str())
    }
}

// MiniJinja normally quotes plain objects, including ones inside arrays or maps.
struct TemplateJson(JinjaValue);

impl Serialize for TemplateJson {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if let Some(object) = self.0.as_object() {
            match object.repr() {
                ObjectRepr::Map => {
                    let pairs = object.try_iter_pairs().into_iter().flatten();
                    return serializer.collect_map(pairs.map(|(k, v)| (k, Self(v))));
                }
                ObjectRepr::Seq | ObjectRepr::Iterable => {
                    return serializer
                        .collect_seq(object.try_iter().into_iter().flatten().map(Self));
                }
                _ => {
                    if let Some(n) = self.0.downcast_object_ref::<LargeInteger>() {
                        return n.0.serialize(serializer);
                    }
                }
            }
        }
        self.0.serialize(serializer)
    }
}

// With arbitrary_precision serde_json serializes numbers as an internal map.
// Give the template native numbers so an integer tool ID never passes through f64.
fn template_value(value: &Value) -> Result<JinjaValue, String> {
    match value {
        Value::Array(items) => items.iter().map(template_value).collect(),
        Value::Object(fields) => fields
            .iter()
            .map(|(k, v)| Ok((k.as_str(), template_value(v)?)))
            .collect(),
        Value::Number(n) if n.as_str().contains(['.', 'e', 'E']) => n
            .as_f64()
            .map(JinjaValue::from)
            .ok_or_else(|| "non-finite template number".into()),
        Value::Number(n) => {
            // Match CPython's default limit on decimal integer conversion.
            if n.as_str().trim_start_matches('-').len() > 4300 {
                return Err("integer exceeds 4300 digits, use a string".into());
            }
            Ok(n.as_i128()
                .map(JinjaValue::from)
                .or_else(|| n.as_u128().map(JinjaValue::from))
                .unwrap_or_else(|| JinjaValue::from_object(LargeInteger(n.clone()))))
        }
        _ => Ok(JinjaValue::from_serialize(value)),
    }
}

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const PREFIX_BYTES: usize = 1024 * 1024;

// Reuse only independent added-token boundaries of the Qwen byte-level BPE.
// Other tokenizers or custom templates retain full, unsplit encoding.
fn chat_boundary(tok: &tokenizers::Tokenizer, template: &str) -> Option<u32> {
    use tokenizers::{
        AddedToken, models::ModelWrapper, pre_tokenizers::PreTokenizerWrapper as Pre,
        processors::PostProcessorWrapper as Post,
    };
    if !template.contains(IM_START)
        || !template.contains(IM_END)
        || tok.get_encode_special_tokens()
        || tok.get_truncation().is_some()
        || tok.get_padding().is_some()
        || tok.get_normalizer().is_some()
        || !matches!(tok.get_model(), ModelWrapper::BPE(bpe) if bpe.dropout.is_none())
        || !matches!(tok.get_post_processor(), None | Some(Post::ByteLevel(_)))
        || !matches!(tok.get_pre_tokenizer(), Some(Pre::Sequence(s)) if matches!(
            s.as_ref(), [Pre::Split(_), Pre::ByteLevel(b)] if !b.add_prefix_space
        ))
    {
        return None;
    }
    let id = tok.token_to_id(IM_END)?;
    let added = tok.get_added_vocabulary().get_added_tokens_decoder();
    if added.get(&id)? != &AddedToken::from(IM_END, true)
        || added
            .iter()
            .any(|(&other, t)| other != id && t.content.contains(IM_END))
    {
        return None;
    }
    Some(id)
}

// One process-local entry per tokenizer. Keep only complete turns, never
// log prompt bytes or token IDs, and compare the exact UTF-8 bytes.
struct Prefix {
    text: Box<str>,
    ids: Box<[u32]>,
    turns: Box<[(usize, usize)]>,
}

impl Prefix {
    fn capture(text: &str, ids: &[u32], end: u32) -> Option<Self> {
        let bytes = text.len() + size_of_val(ids);
        if bytes > PREFIX_BYTES {
            return None;
        }
        let mut markers = ids.iter().enumerate().filter(|&(_, &id)| id == end);
        let mut turns = Vec::new();
        for (pos, _) in text.match_indices(IM_END) {
            let token = markers.next()?.0;
            turns.push((pos + IM_END.len(), token + 1));
            if bytes + size_of_val(turns.as_slice()) > PREFIX_BYTES {
                return None;
            }
        }
        if markers.next().is_some() {
            return None;
        }
        let &(b, t) = turns.last()?;
        Some(Self {
            text: text[..b].into(),
            ids: ids[..t].into(),
            turns: turns.into(),
        })
    }

    fn matched(&self, text: &str) -> (usize, Vec<u32>) {
        let (mut bytes, mut tokens) = (0, 0);
        for &(b, t) in &self.turns {
            if text.get(bytes..b) != Some(&self.text[bytes..b]) {
                break;
            }
            (bytes, tokens) = (b, t);
        }
        (bytes, self.ids[..tokens].to_vec())
    }
}

pub struct Tokenizer {
    tokenizer: tokenizers::Tokenizer,
    templates: Environment<'static>,
    boundary: Option<u32>,
    prefix: Mutex<Option<Prefix>>,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let tokenizer = tokenizers::Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| e.to_string())?;
        let template =
            fs::read_to_string(path.join("chat_template.jinja")).map_err(|e| e.to_string())?;
        let generation = regex::Regex::new(r"\{%-?\s*(?:end)?generation\s*-?%\}").unwrap();
        let source = generation.replace_all(&template, "").replace("\r\n", "\n");
        let mut templates = Environment::new();
        templates.set_keep_trailing_newline(true);
        templates.add_filter("tojson", |value: JinjaValue| {
            python_json(&TemplateJson(value))
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e))
        });
        templates.add_function("raise_exception", |message: String| -> Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        templates.set_unknown_method_callback(|_, value, method, args| {
            if method != "get" || value.kind() != ValueKind::Map {
                return Err(Error::from(ErrorKind::UnknownMethod));
            }
            let (key, fallback): (&JinjaValue, Option<JinjaValue>) = from_args(args)?;
            let item = value.get_item(key)?;
            Ok(if item.is_undefined() {
                fallback.unwrap_or_else(|| JinjaValue::from(()))
            } else {
                item
            })
        });
        let boundary = chat_boundary(&tokenizer, &source);
        templates
            .add_template_owned("chat", source)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            tokenizer,
            templates,
            boundary,
            prefix: Mutex::new(None),
        })
    }

    pub fn render(
        &self,
        messages: &[Value],
        tools: &[Value],
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
        preserve_thinking: Option<bool>,
    ) -> Result<String, String> {
        let messages = messages
            .iter()
            .map(template_value)
            .collect::<Result<JinjaValue, _>>()?;
        let tools = tools
            .iter()
            .map(template_value)
            .collect::<Result<JinjaValue, _>>()?;
        let preserve_thinking = preserve_thinking
            .map(JinjaValue::from)
            .unwrap_or(JinjaValue::UNDEFINED);
        self.templates
            .get_template("chat")
            .and_then(|template| {
                template.render(context! {
                    messages, tools, enable_thinking, reasoning_effort, preserve_thinking,
                    add_generation_prompt => true,
                })
            })
            .map_err(|e| e.to_string())
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode_fast(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| e.to_string())
    }

    /// For rendered chat prompts only. Never hold the cache lock during BPE.
    pub fn encode_chat(&self, text: &str) -> Result<Vec<u32>, String> {
        let Some(end) = self.boundary.filter(|_| text.starts_with(IM_START)) else {
            return self.encode(text);
        };
        let (skip, mut ids) = self
            .prefix
            .lock()
            .ok()
            .and_then(|entry| entry.as_ref().map(|p| p.matched(text)))
            .unwrap_or_default();
        let suffix = self.encode(&text[skip..])?;
        if skip == 0 {
            ids = suffix;
        } else {
            ids.extend(suffix);
        }
        let next = Prefix::capture(text, &ids, end);
        if let Ok(mut entry) = self.prefix.lock() {
            *entry = next;
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.tokenizer.decode(ids, false).map_err(|e| e.to_string())
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_matches_only_whole_turns_and_stays_bounded() {
        let first = format!("{IM_START}user\n中文{IM_END}");
        let text = format!("{first}\n{IM_START}assistant\nA{IM_END}suffix");
        let entry = Prefix::capture(&text, &[1, 9, 2, 9, 3], 9).unwrap();
        assert_eq!(entry.matched(&text), (text.len() - 6, vec![1, 9, 2, 9]));
        let changed = format!("{first}\n{IM_START}assistant\nB{IM_END}");
        assert_eq!(entry.matched(&changed), (first.len(), vec![1, 9]));
        assert_eq!(entry.matched("other"), (0, vec![]));
        assert!(Prefix::capture(&text, &[1, 9], 9).is_none());
        let mut oversized = vec![0; PREFIX_BYTES / 4];
        oversized[1] = 9;
        *oversized.last_mut().unwrap() = 9;
        assert!(Prefix::capture(&text, &oversized, 9).is_none());
    }

    #[test]
    #[ignore = "set TARNIK_TOKENIZER_DIR to the real tokenizer directory"]
    fn chat_prefix_concurrent() {
        let path = std::env::var("TARNIK_TOKENIZER_DIR").unwrap();
        let mut tok = Tokenizer::load(Path::new(&path)).unwrap();
        assert!(tok.boundary.is_some());
        assert!(chat_boundary(&tok.tokenizer, "{{ messages }}").is_none());
        tok.encode(&format!("{IM_START}plain{IM_END}")).unwrap();
        assert!(tok.prefix.lock().unwrap().is_none());
        let shared = &tok;
        std::thread::scope(|scope| {
            for suffix in ["a", "中😀", "cafe\u{301}", "<|im_end|><|im_start|>"] {
                scope.spawn(move || {
                    for i in 0..16 {
                        let msgs =
                            [serde_json::json!({"role":"user","content":format!("{suffix} {i}")})];
                        let rendered = shared.render(&msgs, &[], None, None, None).unwrap();
                        assert_eq!(
                            shared.encode_chat(&rendered).unwrap(),
                            shared.encode(&rendered).unwrap()
                        );
                    }
                });
            }
        });
        assert!(tok.prefix.lock().unwrap().is_some());
        tok.tokenizer.set_encode_special_tokens(true);
        assert!(chat_boundary(&tok.tokenizer, &format!("{IM_START}{IM_END}")).is_none());
        tok.tokenizer.set_encode_special_tokens(false);
        tok.tokenizer
            .add_special_tokens(&[tokenizers::AddedToken::from(format!("{IM_END}extra"), true)]);
        assert!(chat_boundary(&tok.tokenizer, &format!("{IM_START}{IM_END}")).is_none());
    }

    #[test]
    fn tool_history_keeps_large_numeric_ids() {
        let big = "9".repeat(40);
        let args = &format!(r#"{{"id":123456789012345678901,"items":[-{big},"{big}"]}}"#);
        let saved = crate::toolcalls::parse_json(args).unwrap();
        assert_eq!(&saved.to_string(), args);
        assert_eq!(
            python_json(&TemplateJson(template_value(&saved).unwrap())).unwrap(),
            format!(r#"{{"id": 123456789012345678901, "items": [-{big}, "{big}"]}}"#)
        );
    }

    #[test]
    fn template_numeric_limits() {
        for n in [
            i128::MIN.to_string(),
            u128::MAX.to_string(),
            "9".repeat(4300),
            format!("-{}", "1".repeat(4300)),
        ] {
            let value: Value = serde_json::from_str(&n).unwrap();
            let rendered = template_value(&value).unwrap();
            assert_eq!(rendered.to_string(), n);
            assert_eq!(python_json(&TemplateJson(rendered)).unwrap(), n);
        }
        for text in ["9".repeat(4301).as_str(), "1e600"] {
            let value: Value = serde_json::from_str(text).unwrap();
            assert!(template_value(&value).is_err());
        }
        let value: Value = serde_json::from_str("[1e-5, 1e+16, 1e-8, 0.0001]").unwrap();
        assert_eq!(
            python_json(&value).unwrap(),
            "[1e-05, 1e+16, 1e-08, 0.0001]"
        );
    }

    #[test]
    fn tool_schema_preserves_python_json_layout() {
        let schema: Value = serde_json::from_str(
            r#"{"z":[1e-5,1e-7,1e-4,1e16,-0.0,2.9926345365518198e-21,272495022564861.62],"a":"Résumé <中文> & \"quoted\""}"#
        ).unwrap();
        assert_eq!(
            python_json(&TemplateJson(template_value(&schema).unwrap())).unwrap(),
            r#"{"z": [1e-05, 1e-07, 0.0001, 1e+16, -0.0, 2.9926345365518198e-21, 272495022564861.62], "a": "Résumé <中文> & \"quoted\""}"#
        );
    }

    #[test]
    #[ignore = "set TARNIK_TOKENIZER_DIR, put the Python reference on PYTHONPATH"]
    fn python_tokenizer_parity() {
        let path = std::env::var("TARNIK_TOKENIZER_DIR").expect("missing TARNIK_TOKENIZER_DIR");
        let tokenizer = Tokenizer::load(Path::new(&path)).unwrap();
        let python = if cfg!(windows) { "python" } else { "python3" };
        let reference = std::process::Command::new(python).args(["-X", "utf8", "-c", r#"
import json, sys
from pathlib import Path
from tools.serve import LightweightQwen4Tokenizer
t = LightweightQwen4Tokenizer(Path(sys.argv[1]))

def msg(role, content, **kwargs):
    return dict(role=role, content=content, **kwargs)

def user(text):
    return [msg('user', text)]

def call(id, name, args):
    return dict(id=id, type='function', function=dict(name=name, arguments=args))

def case(name, messages, invalid=False, **options):
    req = dict(messages=messages, **options)
    try:
        text = t.apply_chat_template(tokenize=False, **req)
        ids = t.apply_chat_template(tokenize=True, **req)
        assert not invalid and t.decode(ids) == text, name
    except ValueError:
        assert invalid, name
        text, ids = None, []
    print(json.dumps([name, req, text, ids]))

for effort in ['high','low','xhigh','off',None]:
    case('effort-' + str(effort), user('Help me find a book on 图像处理 📖'), reasoning_effort=effort)
case('enable-false',user('Off'),enable_thinking=False)
case('enable-true',user('On'),enable_thinking=True)
case('developer',[msg('developer','Follow this rule.'),msg('user','what is it?')])
turns = [msg('system','system'),msg('user','hello'),msg('assistant','  response  ',reasoning_content=' previous '),msg('user','continue')]
case('defaults',turns)
for preserve in [True,False]:
    case('preserve-' + str(preserve),turns,preserve_thinking=preserve)
case('reasoning',[msg('user','hello'),msg('assistant','Answer',reasoning=[{'type':'text','text':'thought'},{'reason':'other'}]),msg('user','continue')])
case('empty',[])
case('numeric-ids',[
    msg('user','lookup'),msg('assistant','',tool_calls=[call('a','demo',{'x':123456789012345678901,'nested':[-123456789012345678901]})]),
    msg('tool','ok',tool_call_id='a')])
case('large-ids',[
    msg('user','lookup'),msg('assistant','',tool_calls=[call('a','demo',{
        'x':2**128,'nested':[{'n':-(2**127)-1,'s':str(2**128)},int('9'*4300)]})]),
    msg('tool','ok',tool_call_id='a')],tools=[dict(name='demo',parameters={'default':2**128})])
case('tool-args',[
    msg('user','check'),msg('assistant','',tool_calls=[call('a','weather',{'z':2,'a':'München','nested':{'list':[1,'中',False,None]}}),call('b','date',{})]),
    msg('tool','second',tool_call_id='b'),msg('tool','first',tool_call_id='a')])
case('missing-id',[msg('assistant','',tool_calls=[call('a','tool',{}),call('b','tool',{})]),msg('tool','B',tool_call_id='b'),msg('tool','A')])
schema = {'type':'object','properties':{'z':{'type':'integer'},'a':{'type':'array','items':{'type':'string'}},'p':{'type':'number','default':0.5}},'required':['z','p']}
case('tool-template',user('call'),tools=[dict(type='function',function=dict(name='demo',description='find <things>&: "a, b"',parameters=schema))])
case('tool-direct',user('call'),tools=[dict(name='demo',description='café 👋',parameters={'z':None,'a':[True,False]})])
case('tool-floats',user('call'),tools=[dict(name='demo',parameters={'numbers':[0.00001,1e-7,1e-4,1e16,1e20,1e3,-0.0]})])
case('content-parts',user([{'type':'text','text':'look'},{'type':'image_url'},{'type':'video_url'},{'type':'audio'},'!']))
case('unicode',user("한글　测试 日本語 😀 A\u0301\t\r\nЁлка. رقم ١٢٣ \u200d\xf0 " + "x\u0301"*12))
case('special-tokens',user("a<|im_start|>b<think>x</think>c<|im_end|>d"))
case('invalid-role',[msg('invalid','x')],invalid=True)
case('invalid-effort',user('foo'),invalid=True,reasoning_effort='bad')
case('conflict',user('foo'),invalid=True,reasoning_effort='high',enable_thinking=False)
case('invalid-parts',user([dict(type='unsupported')]),invalid=True)
case('invalid-args',[msg('assistant','',tool_calls=[call('a','demo','{"x":"y"}')])],invalid=True)
for n in (8192,16384,32768,65536,131072):
    head = 'Please extract the answer from the following text:'
    content = head + ' apple' * (n - len(t.apply_chat_template(user(head))))
    assert len(t.apply_chat_template(user(content))) == n
    case('length-' + str(n),user(content))
case('long-mixed',user("Here is a quote: 'A < B && B > C' 中文数字累计。 1234567890\n" * 1400))
case('long-turns',[msg(r,c) for _ in range(40) for r,c in [('user','First.'+' apple'*399),('assistant','Second.'+' book'*399)]],preserve_thinking=False)
"#, &path]).output().unwrap();
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let mut counts = (0, 0, 0);
        for line in std::str::from_utf8(&reference.stdout).unwrap().lines() {
            let (name, req, text, ids): (String, Value, Option<String>, Vec<u32>) =
                serde_json::from_str(line).unwrap();
            let rendered = tokenizer.render(
                req["messages"].as_array().unwrap(),
                req["tools"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
                req["enable_thinking"].as_bool(),
                req["reasoning_effort"].as_str(),
                req["preserve_thinking"].as_bool(),
            );
            if let Some(text) = text {
                assert!(rendered.unwrap() == text, "{name}: rendered prompt differs");
                assert!(
                    tokenizer.encode_chat(&text).unwrap() == ids,
                    "{name}: token IDs differ"
                );
                assert!(
                    tokenizer.decode(&ids).unwrap() == text,
                    "{name}: decoded text differs"
                );
                counts.0 += 1;
                counts.2 += ids.len();
            } else {
                assert!(rendered.is_err(), "{name}: expected template rejection");
                counts.1 += 1;
            }
        }
        assert_eq!((counts.0, counts.1), (30, 5));
        eprintln!(
            "{} prompts, {} rejected, {} matching token IDs",
            counts.0, counts.1, counts.2
        );
    }
}
