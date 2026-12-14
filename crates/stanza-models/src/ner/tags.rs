//! BIO / BIOES tag scheme conversions, singleton repair, multi-NER span merging,
//! and legacy `NERTagger` state-dict remapping (`DQ-152`, `STOP-0` ruling 3).

// DD:DQ-152 — Mirrors stanza/models/ner/{utils.py, trainer.py} BIO/BIOES conversion, fix_singleton_tags, merge_tags, and legacy key remapping.

use std::collections::BTreeMap;

use stanza_infra::{Result, StanzaError};
use stanza_nn::Tensor;

/// Returns `true` when `tags` uses the basic (unprefixed) tagging scheme (no `B-`/`I-`/`S-`/`E-`).
pub fn is_basic_scheme(tags: &[&str]) -> bool {
    for &tag in tags {
        if tag.len() > 2
            && matches!(
                &tag[..2],
                "B-" | "I-" | "S-" | "E-" | "B_" | "I_" | "S_" | "E_"
            )
        {
            return false;
        }
    }
    true
}

/// Returns `true` when every non-empty, non-`O` tag uses `B-`/`I-` (or `B_`/`I_`) prefixes.
pub fn is_bio_scheme(tags: &[&str]) -> bool {
    for &tag in tags {
        if is_empty_or_o(tag) {
            continue;
        }
        if tag.len() > 2 && matches!(&tag[..2], "B-" | "I-" | "B_" | "I_") {
            continue;
        }
        return false;
    }
    true
}

/// Converts a BIO or BIO2 sequence to BIO2 (promoting leading or type-changing `I-` to `B-`).
pub fn to_bio2(tags: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tags.len());
    for (i, tag) in tags.iter().enumerate() {
        if is_empty_or_o(tag) {
            out.push(tag.clone());
        } else if tag.starts_with('I') && tag.len() > 1 {
            let prev_matches = i > 0
                && tags[i - 1] != "O"
                && tags[i - 1].len() > 1
                && tags[i - 1][1..] == tag[1..];
            if prev_matches {
                out.push(tag.clone());
            } else {
                out.push(format!("B{}", &tag[1..]));
            }
        } else {
            out.push(tag.clone());
        }
    }
    out
}

/// Converts a basic (unprefixed) tag sequence into BIO2 format.
pub fn basic_to_bio(tags: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tags.len());
    for (i, tag) in tags.iter().enumerate() {
        if is_empty_or_o(tag) {
            out.push(tag.clone());
        } else if i == 0 || tags[i - 1] == "O" || tags[i - 1] != *tag {
            out.push(format!("B-{tag}"));
        } else {
            out.push(format!("I-{tag}"));
        }
    }
    out
}

/// Converts a BIO2 tag sequence into BIOES format.
pub fn bio2_to_bioes(tags: &[String]) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(tags.len());
    for (i, tag) in tags.iter().enumerate() {
        if is_empty_or_o(tag) {
            out.push(tag.clone());
            continue;
        }
        if tag.len() < 2 {
            return Err(StanzaError::model(
                "ner",
                format!("invalid BIO2 tag '{tag}'"),
            ));
        }
        let next_is_i = i + 1 < tags.len()
            && tags[i + 1].len() >= 2
            && matches!(&tags[i + 1][..2], "I-" | "I_");
        match &tag[..2] {
            "I-" | "I_" => {
                if next_is_i {
                    out.push(format!("I-{}", &tag[2..]));
                } else {
                    out.push(format!("E-{}", &tag[2..]));
                }
            }
            "B-" | "B_" => {
                if next_is_i {
                    out.push(format!("B-{}", &tag[2..]));
                } else {
                    out.push(format!("S-{}", &tag[2..]));
                }
            }
            _ => {
                return Err(StanzaError::model(
                    "ner",
                    format!("invalid IOB tag '{tag}'"),
                ));
            }
        }
    }
    Ok(out)
}

/// Repairs dangling `I-`, `B-`, and `E-` BIOES tags into well-formed BIOES spans
/// (exact parity with `stanza/models/ner/trainer.py::fix_singleton_tags`).
pub fn fix_singleton_tags(tags: &[String]) -> Vec<String> {
    let mut new_tags = tags.to_vec();
    let len = new_tags.len();

    // Pass 1: promote dangling `I-` at span end/start to `E-` or `B-`.
    for idx in 0..len {
        if let Some(ty) = new_tags[idx].strip_prefix("I-").map(str::to_string) {
            let next_continues = idx + 1 < len
                && (new_tags[idx + 1] == format!("I-{ty}")
                    || new_tags[idx + 1] == format!("E-{ty}"));
            if !next_continues {
                new_tags[idx] = format!("E-{ty}");
            }
        }
        if let Some(ty) = new_tags[idx].strip_prefix("I-").map(str::to_string) {
            let prev_continues = idx > 0
                && (new_tags[idx - 1] == format!("B-{ty}")
                    || new_tags[idx - 1] == format!("I-{ty}"));
            if !prev_continues {
                new_tags[idx] = format!("B-{ty}");
            }
        }
    }

    // Pass 2: convert singleton `B-` and `E-` into `S-`.
    for idx in 0..len {
        if let Some(ty) = new_tags[idx].strip_prefix("B-").map(str::to_string) {
            let next_continues = idx + 1 < len
                && (new_tags[idx + 1] == format!("I-{ty}")
                    || new_tags[idx + 1] == format!("E-{ty}"));
            if !next_continues {
                new_tags[idx] = format!("S-{ty}");
            }
        }
        if let Some(ty) = new_tags[idx].strip_prefix("E-").map(str::to_string) {
            let prev_continues = idx > 0
                && (new_tags[idx - 1] == format!("B-{ty}")
                    || new_tags[idx - 1] == format!("I-{ty}"));
            if !prev_continues {
                new_tags[idx] = format!("S-{ty}");
            }
        }
    }

    new_tags
}

/// Merges multiple BIOES tag sequences for the same sentence with earlier-model precedence
/// (exact parity with `stanza/models/ner/utils.py::merge_tags`).
///
/// Only `'O'` positions in the accumulated sequence are overwritten:
/// - `S-*` overwrites index `i` if `tags[i] == "O"`.
/// - `B-* ... E-*` overwrites `[start..end]` atomically ONLY if every position in
///   `tags[start..end]` is `"O"`.
pub fn merge_tags(sequences: &[Vec<String>]) -> Result<Vec<String>> {
    if sequences.is_empty() {
        return Ok(Vec::new());
    }
    let expected_len = sequences[0].len();
    for (model_idx, seq) in sequences.iter().enumerate().skip(1) {
        if seq.len() != expected_len {
            return Err(StanzaError::model(
                "ner",
                format!(
                    "NER model #{model_idx} predicted {} tags, expected {expected_len}",
                    seq.len()
                ),
            ));
        }
    }

    let mut merged = sequences[0].clone();
    for seq in &sequences[1..] {
        let mut idx = 0usize;
        while idx < seq.len() {
            let tag = seq[idx].as_str();
            if tag == "O" {
                idx += 1;
                continue;
            }
            if tag.starts_with("S-") {
                if merged[idx] == "O" {
                    merged[idx] = seq[idx].clone();
                }
                idx += 1;
                continue;
            }
            let Some(ty) = tag.strip_prefix("B-") else {
                return Err(StanzaError::model(
                    "ner",
                    format!("unexpected BIOES tag '{tag}' at index {idx} during multi-NER merge"),
                ));
            };
            let start = idx;
            let mut end = start + 1;
            while end < seq.len() {
                let next = seq[end].as_str();
                if next.len() <= 2 || &next[2..] != ty {
                    return Err(StanzaError::model(
                        "ner",
                        format!(
                            "mismatched entity type '{next}' at index {end} while closing 'B-{ty}'"
                        ),
                    ));
                }
                if next.starts_with("E-") {
                    break;
                }
                if !next.starts_with("I-") {
                    return Err(StanzaError::model(
                        "ner",
                        format!("unexpected tag '{next}' inside span starting at {start}"),
                    ));
                }
                end += 1;
            }
            if end == seq.len() {
                return Err(StanzaError::model(
                    "ner",
                    format!("unclosed 'B-{ty}' entity span starting at index {start}"),
                ));
            }
            let span_end = end + 1;
            if merged[start..span_end].iter().all(|t| t == "O") {
                merged[start..span_end].clone_from_slice(&seq[start..span_end]);
            }
            idx = span_end;
        }
    }
    Ok(merged)
}

pub(crate) fn map_ner_state_dict_key(key: &str) -> String {
    match key {
        "crit._transitions" => "crits.0._transitions".to_string(),
        "tag_clf.weight" => "tag_clfs.0.weight".to_string(),
        "tag_clf.bias" => "tag_clfs.0.bias".to_string(),
        _ => {
            if let Some(rest) = key.strip_prefix("taggerlstm.lstm.") {
                format!("taggerlstm.{rest}")
            } else {
                key.to_string()
            }
        }
    }
}

/// Remaps legacy single-column `NERTagger` parameter keys (`crit._transitions`, `tag_clf.*`)
/// onto canonical `v1.15.1` multi-column keys (`crits.0._transitions`, `tag_clfs.0.*`),
/// and normalizes upstream `PackedLSTM` keys (`taggerlstm.lstm.*` -> `taggerlstm.*`).
pub fn remap_legacy_ner_state_dict(tensors: &BTreeMap<String, Tensor>) -> BTreeMap<String, Tensor> {
    let mut out = BTreeMap::new();
    for (k, v) in tensors {
        out.insert(map_ner_state_dict_key(k), v.clone());
    }
    out
}

fn is_empty_or_o(tag: &str) -> bool {
    matches!(tag, "_" | "-" | "" | "O")
}
