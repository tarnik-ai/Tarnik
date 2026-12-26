//! Local tokenizer and Qwen chat-template rendering.
use std::{fs, io, path::Path};

use minijinja::value::{ValueKind, from_args};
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

pub struct Tokenizer {
    tokenizer: tokenizers::Tokenizer,
    templates: Environment<'static>,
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
        templates.add_filter("tojson", |value: &JinjaValue| {
            python_json(value).map_err(|e| Error::new(ErrorKind::InvalidOperation, e))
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
        templates
            .add_template_owned("chat", source)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            tokenizer,
            templates,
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
    fn tool_schema_preserves_python_json_layout() {
        let schema: Value = serde_json::from_str(
            r#"{"z":[1e-5,1e-7,1e-4,1e16,-0.0,2.9926345365518198e-21,272495022564861.62],"a":"Résumé <中文> & \"quoted\""}"#
        ).unwrap();
        assert_eq!(
            python_json(&JinjaValue::from_serialize(schema)).unwrap(),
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
                    tokenizer.encode(&text).unwrap() == ids,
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
        assert_eq!((counts.0, counts.1), (28, 5));
        eprintln!(
            "{} prompts, {} rejected, {} matching token IDs",
            counts.0, counts.1, counts.2
        );
    }
}
