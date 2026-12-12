//! Pure-Rust Hugging Face `tokenizer.json` pre-tokenizer pipeline (`DQ-149`).

// DD:DQ-149 — Implements Hugging Face PreTokenizer variants (Bert, Whitespace, Metaspace, ByteLevel, Sequence) in pure Rust.

use serde_json::Value;
use stanza_infra::{Result, StanzaError};

/// Parsed Hugging Face pre-tokenizer.
#[derive(Debug, Clone)]
pub(crate) enum HfPreTokenizer {
    /// Identity (keeps input piece intact).
    Identity,
    /// BERT pre-tokenizer: splits on whitespace and isolates ASCII/Unicode punctuation.
    Bert,
    /// Splits on whitespace and isolates punctuation (`Whitespace`).
    Whitespace,
    /// Splits strictly on Unicode whitespace (`WhitespaceSplit`).
    WhitespaceSplit,
    /// SentencePiece metaspace pre-tokenizer (replaces spaces with `replacement`, default `▁`).
    Metaspace {
        replacement: char,
        add_prefix_space: bool,
    },
    /// GPT-2 / RoBERTa byte-level BPE pre-tokenizer.
    ByteLevel { add_prefix_space: bool },
    /// Isolates punctuation characters into standalone tokens.
    Punctuation,
    /// Isolates digit characters or runs.
    Digits { individual_digits: bool },
    /// Ordered sequence of pre-tokenizers.
    Sequence(Vec<HfPreTokenizer>),
}

impl HfPreTokenizer {
    /// Parses a `pre_tokenizer` JSON field (returns `Identity` when `null`).
    pub(crate) fn from_json(value: &Value) -> Result<Self> {
        if value.is_null() {
            return Ok(Self::Identity);
        }
        let obj = value.as_object().ok_or_else(|| {
            StanzaError::model(
                "subword",
                "tokenizer.json 'pre_tokenizer' must be an object or null",
            )
        })?;
        let pre_type = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            StanzaError::model(
                "subword",
                "tokenizer.json pre_tokenizer missing 'type' field",
            )
        })?;

        match pre_type {
            "BertPreTokenizer" => Ok(Self::Bert),
            "Whitespace" => Ok(Self::Whitespace),
            "WhitespaceSplit" => Ok(Self::WhitespaceSplit),
            "Metaspace" => {
                let replacement = obj
                    .get("replacement")
                    .and_then(Value::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or('\u{2581}');
                let add_prefix_space = match obj.get("add_prefix_space").and_then(Value::as_bool) {
                    Some(v) => v,
                    None => match obj.get("prepend_scheme").and_then(Value::as_str) {
                        Some("never") => false,
                        Some("always") | Some("first") | None => true,
                        Some(_) => true,
                    },
                };
                Ok(Self::Metaspace {
                    replacement,
                    add_prefix_space,
                })
            }
            "ByteLevel" => {
                let add_prefix_space = obj
                    .get("add_prefix_space")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                Ok(Self::ByteLevel { add_prefix_space })
            }
            "Punctuation" => Ok(Self::Punctuation),
            "Digits" => {
                let individual_digits = obj
                    .get("individual_digits")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                Ok(Self::Digits { individual_digits })
            }
            "Sequence" => {
                let items = obj
                    .get("pretokenizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        StanzaError::model(
                            "subword",
                            "Sequence pre_tokenizer missing 'pretokenizers' array",
                        )
                    })?;
                let mut children = Vec::with_capacity(items.len());
                for item in items {
                    children.push(Self::from_json(item)?);
                }
                Ok(Self::Sequence(children))
            }
            other => Err(StanzaError::model(
                "subword",
                format!("unsupported tokenizer.json pre_tokenizer type '{other}'"),
            )),
        }
    }

    /// Pre-tokenizes a single pre-tokenized word into pieces prior to subword model encoding.
    ///
    /// `is_first_word` indicates whether this word is the first word in the sentence (relevant
    /// for `ByteLevel` and `Metaspace` prefix-space handling).
    pub(crate) fn pre_tokenize_word(&self, word: &str, is_first_word: bool) -> Vec<String> {
        match self {
            Self::Identity => {
                if word.is_empty() {
                    Vec::new()
                } else {
                    vec![word.to_string()]
                }
            }
            Self::Bert => split_bert_pieces(word),
            Self::Whitespace => split_bert_pieces(word),
            Self::WhitespaceSplit => word.split_whitespace().map(str::to_string).collect(),
            Self::Metaspace {
                replacement,
                add_prefix_space,
            } => {
                if word.is_empty() {
                    return Vec::new();
                }
                let mut pieces = Vec::new();
                for (idx, part) in word.split_whitespace().enumerate() {
                    let mut piece = String::with_capacity(part.len() + 3);
                    if *add_prefix_space || !is_first_word || idx > 0 {
                        piece.push(*replacement);
                    }
                    piece.push_str(part);
                    pieces.push(piece);
                }
                pieces
            }
            Self::ByteLevel { add_prefix_space } => {
                if word.is_empty() {
                    return Vec::new();
                }
                let prefixed = if (*add_prefix_space || !is_first_word) && !word.starts_with(' ') {
                    format!(" {word}")
                } else {
                    word.to_string()
                };
                vec![bytes_to_gpt2_unicode(prefixed.as_bytes())]
            }
            Self::Punctuation => split_punctuation(word),
            Self::Digits { individual_digits } => split_digits(word, *individual_digits),
            Self::Sequence(children) => {
                let mut current = vec![word.to_string()];
                for child in children {
                    let mut next = Vec::new();
                    for (idx, piece) in current.iter().enumerate() {
                        next.extend(child.pre_tokenize_word(piece, is_first_word && idx == 0));
                    }
                    current = next;
                }
                current
            }
        }
    }
}

fn split_bert_pieces(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    for ws_part in input.split_whitespace() {
        out.extend(split_punctuation(ws_part));
    }
    out
}

fn split_punctuation(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for ch in input.chars() {
        if is_bert_punctuation(ch) {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
            }
            out.push(ch.to_string());
        } else {
            buf.push(ch);
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

fn split_digits(input: &str, individual: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut in_digits = false;
    for ch in input.chars() {
        let is_d = ch.is_ascii_digit();
        if is_d && individual {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
            }
            out.push(ch.to_string());
            in_digits = false;
        } else if is_d != in_digits {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
            }
            buf.push(ch);
            in_digits = is_d;
        } else {
            buf.push(ch);
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

pub(crate) fn is_bert_punctuation(ch: char) -> bool {
    let cp = ch as u32;
    matches!(cp, 33..=47 | 58..=64 | 91..=96 | 123..=126) || ch.is_ascii_punctuation()
}

/// Converts raw UTF-8 bytes into the deterministic GPT-2 / RoBERTa byte-level Unicode alphabet.
pub(crate) fn bytes_to_gpt2_unicode(bytes: &[u8]) -> String {
    let table = gpt2_byte_to_char_table();
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(table[b as usize]);
    }
    out
}

fn gpt2_byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut assigned = [false; 256];
    for b in 33u8..=126 {
        table[b as usize] = char::from(b);
        assigned[b as usize] = true;
    }
    for b in 161u8..=172 {
        table[b as usize] = char::from(b);
        assigned[b as usize] = true;
    }
    for b in 174u8..=255 {
        table[b as usize] = char::from(b);
        assigned[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0usize..256 {
        if !assigned[b] {
            let code = 256 + extra;
            // INVARIANT: 256 + extra is in 256..=323, all valid Unicode scalar values.
            table[b] = char::from_u32(code).expect("valid Unicode scalar in 256..=323");
            extra += 1;
        }
    }
    table
}
