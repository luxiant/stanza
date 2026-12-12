//! Pure-Rust Hugging Face `tokenizer.json` normalizer pipeline (`DQ-149`).

// DD:DQ-149 — Implements Hugging Face Normalizer variants (BertNormalizer, Lowercase, Strip, Replace, Sequence) in pure Rust.

use serde_json::Value;
use stanza_infra::{Result, StanzaError};

/// Parsed Hugging Face text normalizer.
#[derive(Debug, Clone)]
pub(crate) enum HfNormalizer {
    /// BERT text normalizer (clean control chars, CJK spacing, accent stripping, lowercasing).
    Bert {
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: bool,
        lowercase: bool,
    },
    /// Unicode lowercasing.
    Lowercase,
    /// Leading/trailing whitespace stripping.
    Strip { left: bool, right: bool },
    /// Literal pattern replacement.
    Replace { pattern: String, content: String },
    /// Identity / pass-through normalizer (for NFC/NFKC/Precompiled without external tables).
    Identity,
    /// Strip combining diacritical marks (NFD/StripAccents).
    StripAccents,
    /// Ordered composition of child normalizers.
    Sequence(Vec<HfNormalizer>),
}

impl HfNormalizer {
    /// Parses a `normalizer` JSON field (returns `Identity` when `null`).
    pub(crate) fn from_json(value: &Value) -> Result<Self> {
        if value.is_null() {
            return Ok(Self::Identity);
        }
        let obj = value.as_object().ok_or_else(|| {
            StanzaError::model(
                "subword",
                "tokenizer.json 'normalizer' must be an object or null",
            )
        })?;
        let norm_type = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            StanzaError::model("subword", "tokenizer.json normalizer missing 'type' field")
        })?;

        match norm_type {
            "BertNormalizer" => {
                let clean_text = obj
                    .get("clean_text")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let handle_chinese_chars = obj
                    .get("handle_chinese_chars")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let lowercase = obj
                    .get("lowercase")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let strip_accents = obj
                    .get("strip_accents")
                    .and_then(Value::as_bool)
                    .unwrap_or(lowercase);
                Ok(Self::Bert {
                    clean_text,
                    handle_chinese_chars,
                    strip_accents,
                    lowercase,
                })
            }
            "Lowercase" => Ok(Self::Lowercase),
            "Strip" => {
                let left = obj
                    .get("strip_left")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let right = obj
                    .get("strip_right")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                Ok(Self::Strip { left, right })
            }
            "Replace" => {
                let content = obj
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let pattern = match obj.get("pattern") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Object(p)) => p
                        .get("String")
                        .and_then(Value::as_str)
                        .or_else(|| p.get("Regex").and_then(Value::as_str))
                        .unwrap_or("")
                        .to_string(),
                    _ => String::new(),
                };
                Ok(Self::Replace { pattern, content })
            }
            "StripAccents" | "NFD" | "NFKD" => Ok(Self::StripAccents),
            "NFC" | "NFKC" | "Precompiled" => Ok(Self::Identity),
            "Sequence" => {
                let items = obj
                    .get("normalizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        StanzaError::model(
                            "subword",
                            "Sequence normalizer missing 'normalizers' array",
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
                format!("unsupported tokenizer.json normalizer type '{other}'"),
            )),
        }
    }

    /// Applies this normalizer deterministically to `input`.
    pub(crate) fn normalize(&self, input: &str) -> String {
        match self {
            Self::Identity => input.to_string(),
            Self::Lowercase => input.to_lowercase(),
            Self::Strip { left, right } => {
                let mut s = input;
                if *left {
                    s = s.trim_start();
                }
                if *right {
                    s = s.trim_end();
                }
                s.to_string()
            }
            Self::Replace { pattern, content } => {
                if pattern.is_empty() {
                    input.to_string()
                } else if pattern == "\\s+" || pattern == " {2,}" {
                    collapse_whitespace(input, content)
                } else {
                    input.replace(pattern.as_str(), content.as_str())
                }
            }
            Self::StripAccents => strip_accents_basic(input),
            Self::Bert {
                clean_text,
                handle_chinese_chars,
                strip_accents,
                lowercase,
            } => {
                let mut out = String::with_capacity(input.len());
                for ch in input.chars() {
                    if *clean_text {
                        if ch == '\0' || ch == '\u{FFFD}' || is_bert_control(ch) {
                            continue;
                        }
                        if is_bert_whitespace(ch) {
                            out.push(' ');
                            continue;
                        }
                    }
                    if *handle_chinese_chars && is_cjk_char(ch) {
                        out.push(' ');
                        out.push(ch);
                        out.push(' ');
                    } else {
                        out.push(ch);
                    }
                }
                if *lowercase {
                    out = out.to_lowercase();
                }
                if *strip_accents {
                    out = strip_accents_basic(&out);
                }
                out
            }
            Self::Sequence(children) => {
                let mut current = input.to_string();
                for child in children {
                    current = child.normalize(&current);
                }
                current
            }
        }
    }
}

fn collapse_whitespace(input: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_ws = false;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push_str(replacement);
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

fn is_bert_whitespace(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r') || ch.is_whitespace()
}

fn is_bert_control(ch: char) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    let cp = ch as u32;
    ch.is_control()
        || matches!(
            cp,
            0x00AD | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
        )
}

pub(crate) fn is_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

fn strip_accents_basic(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let cp = ch as u32;
        if matches!(cp, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0xFE20..=0xFE2F) {
            continue;
        }
        out.push(fold_precomposed_latin(ch));
    }
    out
}

fn fold_precomposed_latin(ch: char) -> char {
    match ch {
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'A',
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'Ç' => 'C',
        'ç' => 'c',
        'È' | 'É' | 'Ê' | 'Ë' => 'E',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'Ì' | 'Í' | 'Î' | 'Ï' => 'I',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'Ñ' => 'N',
        'ñ' => 'n',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => 'O',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'Ù' | 'Ú' | 'Û' | 'Ü' => 'U',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'Ý' | 'Ÿ' => 'Y',
        'ý' | 'ÿ' => 'y',
        other => other,
    }
}
