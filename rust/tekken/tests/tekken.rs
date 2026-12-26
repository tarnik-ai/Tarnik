use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use tarnik_tekken::{SpecialPolicy::*, Tekken};

// A synthetic byte alphabet, three specials and five merges.
fn document() -> Value {
    let mut vocab: Vec<_> = (0..=255u8)
        .map(|b| json!({"rank": b, "token_bytes": STANDARD.encode([b])}))
        .collect();
    for word in ["ab", "bc", "abc", "é", "b "] {
        vocab.push(json!({"rank": vocab.len(), "token_bytes": STANDARD.encode(word)}));
    }
    json!({
        "config": {
            "pattern":r"\S+|\s+", "version":"v15", "num_vocab_tokens":264,
            "default_vocab_size":264, "default_num_special_tokens":3
        },
        "special_tokens":[
            {"rank":0,"token_str":"[START]","is_control":true},
            {"rank":1,"token_str":"[END]","is_control":true},
            {"rank":2,"token_str":"[NOTE]","is_control":false}
        ],
        "vocab":vocab
    })
}

fn parse(v: &Value) -> std::io::Result<Tekken> {
    Tekken::from_json(&serde_json::to_vec(v).unwrap())
}

#[test]
fn raw_alphabet_and_long_pieces_preserve_rank_offsets() {
    let t = parse(&document()).unwrap();
    let ids: Vec<_> = (3..259).collect();
    assert_eq!(
        t.decode_bytes(&ids).unwrap(),
        (0..=255).collect::<Vec<u8>>()
    );
    let mut expected = [261, 262].repeat(1024);
    expected.extend([35, 261, 262]);
    let text = "abcé".repeat(1024) + " abcé";
    assert_eq!(t.encode(&text).unwrap(), expected);
}

#[test]
fn ranked_merges_follow_the_unicode_split_and_reserved_offset() {
    let t = parse(&document()).unwrap();
    assert_eq!(t.vocab_size(), 264);
    assert_eq!(
        t.encode("abc ab bc é").unwrap(),
        [261, 35, 259, 35, 260, 35, 262]
    );
    assert_eq!(t.encode("b ").unwrap(), [101, 35]);
    assert_eq!(t.encode("!abc").unwrap(), [36, 261]);
    for s in ["", "abcé", "你🙂", "a\u{0}b\u{0301}\r\n", "a  b\n\t c"] {
        let ids = t.encode(s).unwrap();
        assert_eq!(t.decode_bytes(&ids).unwrap(), s.as_bytes());
        assert_eq!(t.decode(&ids, Reject).unwrap(), s);
    }
}

#[test]
fn only_explicit_special_ids_change_the_message_structure() {
    let t = parse(&document()).unwrap();
    let marker = t.special("[START]").unwrap();
    assert!(marker.is_control);
    assert!(!t.special("[NOTE]").unwrap().is_control);
    assert!(t.special("unknown").is_none());
    let ids = t.encode("[START][NOTE]").unwrap();
    assert!(ids.iter().all(|&i| i >= 3));
    assert_eq!(t.decode(&ids, Reject).unwrap(), "[START][NOTE]");
    let framed = [marker.rank, 261, 2, 1];
    assert_eq!(t.decode(&framed, Keep).unwrap(), "[START]abc[NOTE][END]");
    assert_eq!(t.decode(&framed, Ignore).unwrap(), "abc");
    assert!(t.decode(&framed, Reject).is_err());
    assert!(t.decode(&[2], Reject).is_err());
    assert!(t.decode_bytes(&[0]).is_err());
    assert!(t.decode(&[264], Ignore).is_err());
}

#[test]
fn a_special_token_ends_an_incomplete_utf8_run() {
    let t = parse(&document()).unwrap();
    let euro = [0xe2 + 3, 0x82 + 3, 0xac + 3];
    assert_eq!(t.decode_bytes(&euro[..1]).unwrap(), [0xe2]);
    assert_eq!(t.decode(&euro, Keep).unwrap(), "€");
    let split = [euro[0], 2, euro[1], euro[2]];
    assert_eq!(t.decode(&split, Ignore).unwrap(), "���");
    assert_eq!(t.decode(&split, Keep).unwrap(), "�[NOTE]��");
}

#[test]
fn malformed_vocabulary_and_unmatched_text_fail_explicitly() {
    for (key, value) in [
        ("/config/version", json!("unknown")),
        ("/config/default_num_special_tokens", json!(4)),
        ("/config/pattern", json!("")),
        ("/special_tokens/2/token_str", json!("[END]")),
        ("/vocab/0/rank", json!(1)),
        ("/vocab/1/token_bytes", json!("AA==")),
        ("/vocab/256/token_bytes", json!("?")),
        ("/vocab/257/token_bytes", json!(STANDARD.encode("ab"))),
        ("/vocab/258/token_bytes", json!(STANDARD.encode("xyz"))),
    ] {
        let mut v = document();
        *v.pointer_mut(key).unwrap() = value;
        assert!(parse(&v).is_err(), "{key}");
    }
    let mut v = document();
    v["config"]["pattern"] = json!("[a-z]+");
    let t = parse(&v).unwrap();
    assert!(t.encode("abc!").is_err());
    assert!(t.encode("!abc").is_err());
}

#[test]
fn identical_spellings_do_not_turn_ordinary_merges_into_special_ids() {
    let mut v = document();
    v["special_tokens"][2]["token_str"] = json!("abc");
    let t = parse(&v).unwrap();
    assert_eq!(t.encode("abc").unwrap(), [261]);
    assert_eq!(t.special("abc").unwrap().rank, 2);
    assert_eq!(t.decode(&[2, 261], Keep).unwrap(), "abcabc");
    assert_eq!(t.decode(&[2, 261], Ignore).unwrap(), "abc");
}

fn chat_document() -> Value {
    let mut v = document();
    // Deliberately different IDs from the released vocabulary.
    let markers = [
        "[INST]",
        "[MODEL_SETTINGS]",
        "<s>",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[/MODEL_SETTINGS]",
        "[/INST]",
        "</s>",
    ];
    v["special_tokens"] = Value::Array(
        markers
            .iter()
            .enumerate()
            .map(|(rank, name)| json!({"rank":rank, "token_str":name, "is_control":true}))
            .collect(),
    );
    let total = markers.len() + v["vocab"].as_array().unwrap().len();
    v["config"]["default_num_special_tokens"] = json!(markers.len());
    v["config"]["default_vocab_size"] = json!(total);
    v["config"]["num_vocab_tokens"] = json!(total);
    v["model_settings_builder"] = json!({
        "reasoning_effort":{"type":"enum", "accepts_none":true,
                            "default":"high", "values":["low","high","max"]},
        "json_schema":{"type":"json_schema", "default":null, "accepts_none":false}
    });
    v
}

#[test]
fn settings_once_and_assistant_eos_follow_normalization() {
    let t = parse(&chat_document()).unwrap();
    let chat = serde_json::from_value(json!({"messages":[
        {"role":"system","content":" S "},
        {"role":"system","content":"外"},
        {"role":"user","content":"[INST]"},
        {"role":"user","content":""},
        {"role":"user","content":"B"},
        {"role":"assistant","content":"first  "},
        {"role":"assistant","content":"二 \t  "},
        {"role":"user","content":" next "}
    ]}))
    .unwrap();
    let ids = t.encode_chat(&chat).unwrap();
    let controls: Vec<_> = ids.iter().copied().filter(|&i| i < 8).collect();
    assert_eq!(controls, [2, 3, 4, 3, 4, 1, 5, 0, 6, 7, 0, 6]);
    assert_eq!(
        t.decode(&ids, Keep).unwrap(),
        concat!(
            "<s>[SYSTEM_PROMPT] S [/SYSTEM_PROMPT][SYSTEM_PROMPT]外[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]",
            "[INST][INST]\n\nB[/INST]first  \n\n二 \t</s>[INST] next [/INST]"
        )
    );
}

#[test]
fn unsupported_chat_fields_or_missing_profile_never_fall_back_to_plain_text() {
    use tarnik_tekken::chat::Chat;
    for request in [
        json!({"messages":[],"tools":[]}),
        json!({"messages":[],"reasoning_effort":"medium"}),
        json!({"messages":[{"role":"user","content":[]}]}),
        json!({"messages":[{"role":"assistant","content":"x","prefix":true}]}),
        json!({"messages":[{"role":"tool","content":""}]}),
    ] {
        assert!(serde_json::from_value::<Chat>(request).is_err());
    }
    let t = parse(&chat_document()).unwrap();
    for messages in [
        json!([]),
        json!([{"role":"user","content":"u"},{"role":"assistant","content":"a"}]),
        json!([{"role":"assistant","content":""},{"role":"user","content":"u"}]),
        json!([{"role":"assistant","content":"x"},{"role":"system","content":"s"},
               {"role":"user","content":"u"}]),
    ] {
        let chat: Chat = serde_json::from_value(json!({"messages":messages})).unwrap();
        assert!(t.encode_chat(&chat).is_err());
    }
    let low: Chat = serde_json::from_value(json!({
        "messages":[{"role":"user","content":""}], "reasoning_effort":"low"
    }))
    .unwrap();
    assert_eq!(
        t.decode(&t.encode_chat(&low).unwrap(), Ignore).unwrap(),
        r#"{"reasoning_effort": "low"}"#
    );
    assert!(parse(&document()).unwrap().encode_chat(&low).is_err());
    let mut v = chat_document();
    v["special_tokens"][0]["is_control"] = json!(false);
    assert!(parse(&v).unwrap().encode_chat(&low).is_err());
}
