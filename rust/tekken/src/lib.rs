//! CPU-only Tekken v15 tokenizer. Text never activates a message marker.
#![forbid(unsafe_code)]

pub mod chat;

use base64::{Engine, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::HashSet;
use std::io::{Error, ErrorKind, Result};
use tokenizers::{
    models::bpe::{BPE, BpeConfig, Vocab},
    pipeline::Tokenize,
};

#[derive(Deserialize)]
struct Config {
    pattern: String,
    version: String,
    num_vocab_tokens: usize,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct Entry<'a> {
    rank: u32,
    token_bytes: &'a str,
}

#[derive(Deserialize)]
struct Document<'a> {
    config: Config,
    #[serde(borrow)]
    vocab: Vec<Entry<'a>>,
    special_tokens: Vec<SpecialToken>,
    #[serde(default)]
    model_settings_builder: serde_json::Value,
}

#[derive(Deserialize, Debug)]
pub struct SpecialToken {
    pub rank: u32,
    pub token_str: String,
    pub is_control: bool,
}

/// How to decode reserved IDs, including non-control specials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialPolicy {
    Keep,
    Ignore,
    Reject,
}

pub struct Tekken {
    pattern: Regex,
    model: BPE,
    decoded: Vec<Box<[u8]>>, // Original bytes in ordinary rank order.
    specials: Vec<SpecialToken>,
    nano_chat: bool,
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}

// Map bytes to distinct single characters without treating tokens as UTF-8.
// The BPE model sees these characters only after the Unicode regex split.
fn byte_string(bytes: &[u8]) -> String {
    bytes.iter().copied().map(char::from).collect()
}

impl Tekken {
    /// Load a complete, contiguous Tekken v15 vocabulary from local JSON.
    pub fn from_json(json: &[u8]) -> Result<Self> {
        let Document {
            config,
            vocab,
            special_tokens,
            model_settings_builder,
        } = serde_json::from_slice(json)?;
        let offset = special_tokens.len();
        if config.version != "v15"
            || config.pattern.is_empty()
            || config.default_vocab_size != config.num_vocab_tokens
            || config.default_num_special_tokens != offset
            || config.default_vocab_size != vocab.len() + offset
            || config.default_vocab_size > u32::MAX as usize
            || vocab.len() < 256
        {
            return Err(invalid("expected a complete Tekken v15 vocabulary"));
        }
        let mut names = HashSet::new();
        for (id, token) in special_tokens.iter().enumerate() {
            if token.rank as usize != id
                || token.token_str.is_empty()
                || !names.insert(&token.token_str)
            {
                return Err(invalid(format!("invalid special token at rank {id}")));
            }
        }
        let pattern = Regex::new(&config.pattern).map_err(|e| invalid(e.to_string()))?;
        let mut words = Vocab::with_capacity(vocab.len());
        let mut decoded = Vec::with_capacity(vocab.len());
        let mut merges = Vec::new();
        for (rank, entry) in vocab.into_iter().enumerate() {
            let bytes = STANDARD
                .decode(entry.token_bytes)
                .map_err(|_| invalid(format!("invalid base64 at rank {rank}")))?;
            if entry.rank as usize != rank
                || bytes.is_empty()
                || (rank < 256 && bytes != [rank as u8])
            {
                return Err(invalid(format!("invalid byte token at rank {rank}")));
            }
            let word = byte_string(&bytes);
            let before = merges.len();
            // Tekken gives ranks for concatenated bytes. Register every
            // earlier pair producing this rank before moving to the next.
            for (at, _) in word.char_indices().skip(1) {
                let (left, right) = word.split_at(at);
                if words.contains_key(left) && words.contains_key(right) {
                    merges.push((left.to_owned(), right.to_owned()));
                }
            }
            if (rank >= 256 && merges.len() == before)
                || words.insert(word, (rank + offset) as u32).is_some()
            {
                return Err(invalid(format!(
                    "duplicate or unreachable token at rank {rank}"
                )));
            }
            decoded.push(bytes.into_boxed_slice());
        }
        let mut bpe = BpeConfig::default();
        bpe.vocab = words;
        bpe.merges = merges;
        bpe.ignore_merges = true;
        bpe.cache_capacity = 0; // Avoid allocating a new word cache for every encode.
        let model = BPE::from_config(bpe).map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            pattern,
            model,
            decoded,
            specials: special_tokens,
            nano_chat: chat::supports_settings(&model_settings_builder),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoded.len() + self.specials.len()
    }

    /// Whether this ID ends an ordinary UTF-8 run, including non-control specials.
    pub fn is_special(&self, id: u32) -> bool {
        (id as usize) < self.specials.len()
    }

    /// Only call this for a known marker chosen by the message formatter.
    pub fn special(&self, marker: &str) -> Option<&SpecialToken> {
        self.specials.iter().find(|s| s.token_str == marker)
    }

    /// Encode text with no BOS, EOS, template or special-token recognition.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut scratch = self.model.init_scratch();
        let mut tokens = Vec::new();
        let mut cursor = 0;
        for item in self.pattern.find_iter(text) {
            let m = item.map_err(|e| invalid(e.to_string()))?;
            if m.start() != cursor || m.end() == cursor {
                return Err(invalid(
                    "Tekken pattern skipped input or matched an empty string",
                ));
            }
            let piece = byte_string(m.as_str().as_bytes());
            self.model
                .tokenize(&piece, &mut scratch, &mut tokens)
                .map_err(|e| invalid(e.to_string()))?;
            cursor = m.end();
        }
        if cursor != text.len() {
            return Err(invalid("Tekken pattern did not cover the full input"));
        }
        Ok(tokens.into_iter().map(|t| t.id()).collect())
    }

    /// Return raw bytes for ordinary IDs. Useful when a UTF-8 scalar spans
    /// several tokens. Special IDs must be handled by the message layer.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(ids.len());
        for &id in ids {
            let word = (id as usize)
                .checked_sub(self.specials.len())
                .and_then(|rank| self.decoded.get(rank))
                .ok_or_else(|| invalid(format!("expected ordinary token ID, got {id}")))?;
            bytes.extend_from_slice(word);
        }
        Ok(bytes)
    }

    /// Decode consecutive ordinary tokens together. A special ID always
    /// ends the current UTF-8 run, even when its marker is omitted.
    pub fn decode(&self, ids: &[u32], policy: SpecialPolicy) -> Result<String> {
        let mut text = String::new();
        for run in ids.chunk_by(|&a, &b| self.is_special(a) == self.is_special(b)) {
            if !self.is_special(run[0]) {
                text.push_str(&String::from_utf8_lossy(&self.decode_bytes(run)?));
                continue;
            }
            match policy {
                SpecialPolicy::Keep => {
                    for &id in run {
                        text.push_str(&self.specials[id as usize].token_str);
                    }
                }
                SpecialPolicy::Ignore => {}
                SpecialPolicy::Reject => {
                    return Err(invalid(format!("unexpected special ID {}", run[0])));
                }
            }
        }
        Ok(text)
    }
}
