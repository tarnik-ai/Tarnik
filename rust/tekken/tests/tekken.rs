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
