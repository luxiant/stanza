//! Pure-Rust Hugging Face subword model algorithms: WordPiece, BPE, and Unigram (`DQ-149`).

// DD:DQ-149 — Implements WordPiece greedy longest-match, BPE merge-rank encoding, and Unigram Viterbi segmentation.

use std::collections::BTreeMap;

use serde_json::Value;
use stanza_infra::{Result, StanzaError};

/// Parsed subword segmentation model from `tokenizer.json`'s `"model"` object.
#[derive(Debug, Clone)]
pub(crate) enum HfSubwordModel {
    /// Greedy longest-match WordPiece tokenizer (`##` continuation prefix).
    WordPiece {
        vocab: BTreeMap<String, u32>,
        unk_id: u32,
        continuing_subword_prefix: String,
        max_input_chars_per_word: usize,
    },
    /// Byte-Pair Encoding tokenizer with merge rank table.
    Bpe {
        vocab: BTreeMap<String, u32>,
        merges: BTreeMap<(String, String), usize>,
        unk_id: Option<u32>,
        continuing_subword_prefix: Option<String>,
        end_of_word_suffix: Option<String>,
        byte_fallback: bool,
    },
    /// SentencePiece / Hugging Face Unigram language model with Viterbi decoding.
    Unigram {
        vocab: BTreeMap<String, u32>,
        scores: Vec<f64>,
        unk_id: u32,
        byte_fallback: bool,
    },
}

impl HfSubwordModel {
    /// Parses the required `"model"` section of a Hugging Face `tokenizer.json`.
    pub(crate) fn from_json(value: &Value) -> Result<Self> {
        let obj = value.as_object().ok_or_else(|| {
            StanzaError::model("subword", "tokenizer.json missing required 'model' object")
        })?;
        let model_type = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            StanzaError::model(
                "subword",
                "tokenizer.json 'model' missing required 'type' field",
            )
        })?;

        match model_type {
            "WordPiece" => Self::parse_wordpiece(obj),
            "BPE" => Self::parse_bpe(obj),
            "Unigram" => Self::parse_unigram(obj),
            other => Err(StanzaError::model(
                "subword",
                format!("unsupported tokenizer.json model.type '{other}'"),
            )),
        }
    }

    fn parse_wordpiece(obj: &serde_json::Map<String, Value>) -> Result<Self> {
        let vocab_obj = obj.get("vocab").and_then(Value::as_object).ok_or_else(|| {
            StanzaError::model("subword", "WordPiece model missing 'vocab' object")
        })?;
        let vocab = parse_vocab_object(vocab_obj)?;
        if vocab.is_empty() {
            return Err(StanzaError::model(
                "subword",
                "WordPiece model vocabulary cannot be empty",
            ));
        }
        let unk_token = obj
            .get("unk_token")
            .and_then(Value::as_str)
            .unwrap_or("[UNK]")
            .to_string();
        let unk_id = vocab.get(&unk_token).copied().ok_or_else(|| {
            StanzaError::model(
                "subword",
                format!("WordPiece unk_token '{unk_token}' not found in vocab"),
            )
        })?;
        let continuing_subword_prefix = obj
            .get("continuing_subword_prefix")
            .and_then(Value::as_str)
            .unwrap_or("##")
            .to_string();
        let max_input_chars_per_word = obj
            .get("max_input_chars_per_word")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(100);
        Ok(Self::WordPiece {
            vocab,
            unk_id,
            continuing_subword_prefix,
            max_input_chars_per_word,
        })
    }

    fn parse_bpe(obj: &serde_json::Map<String, Value>) -> Result<Self> {
        let vocab_obj = obj
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| StanzaError::model("subword", "BPE model missing 'vocab' object"))?;
        let vocab = parse_vocab_object(vocab_obj)?;
        if vocab.is_empty() {
            return Err(StanzaError::model(
                "subword",
                "BPE model vocabulary cannot be empty",
            ));
        }
        let merges_arr = obj
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| StanzaError::model("subword", "BPE model missing 'merges' array"))?;
        let mut merges = BTreeMap::new();
        for (rank, entry) in merges_arr.iter().enumerate() {
            match entry {
                Value::String(s) => {
                    let mut parts = s.splitn(2, ' ');
                    let left = parts.next().ok_or_else(|| {
                        StanzaError::model("subword", format!("malformed BPE merge entry '{s}'"))
                    })?;
                    let right = parts.next().ok_or_else(|| {
                        StanzaError::model("subword", format!("malformed BPE merge entry '{s}'"))
                    })?;
                    merges.insert((left.to_string(), right.to_string()), rank);
                }
                Value::Array(pair) if pair.len() == 2 => {
                    let left = pair[0].as_str().ok_or_else(|| {
                        StanzaError::model("subword", "BPE merge pair element 0 must be a string")
                    })?;
                    let right = pair[1].as_str().ok_or_else(|| {
                        StanzaError::model("subword", "BPE merge pair element 1 must be a string")
                    })?;
                    merges.insert((left.to_string(), right.to_string()), rank);
                }
                _ => {
                    return Err(StanzaError::model(
                        "subword",
                        format!("invalid BPE merge entry at rank {rank}"),
                    ));
                }
            }
        }
        let unk_id = obj
            .get("unk_token")
            .and_then(Value::as_str)
            .and_then(|tok| vocab.get(tok).copied());
        let continuing_subword_prefix = obj
            .get("continuing_subword_prefix")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let end_of_word_suffix = obj
            .get("end_of_word_suffix")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let byte_fallback = obj
            .get("byte_fallback")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(Self::Bpe {
            vocab,
            merges,
            unk_id,
            continuing_subword_prefix,
            end_of_word_suffix,
            byte_fallback,
        })
    }

    fn parse_unigram(obj: &serde_json::Map<String, Value>) -> Result<Self> {
        let vocab_arr = obj
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or_else(|| StanzaError::model("subword", "Unigram model missing 'vocab' array"))?;
        if vocab_arr.is_empty() {
            return Err(StanzaError::model(
                "subword",
                "Unigram model vocabulary cannot be empty",
            ));
        }
        let mut vocab = BTreeMap::new();
        let mut scores = Vec::with_capacity(vocab_arr.len());
        for (idx, item) in vocab_arr.iter().enumerate() {
            let pair = item.as_array().ok_or_else(|| {
                StanzaError::model(
                    "subword",
                    format!("Unigram vocab entry {idx} must be a [token, score] array"),
                )
            })?;
            if pair.len() != 2 {
                return Err(StanzaError::model(
                    "subword",
                    format!("Unigram vocab entry {idx} must have length 2"),
                ));
            }
            let tok = pair[0].as_str().ok_or_else(|| {
                StanzaError::model(
                    "subword",
                    format!("Unigram vocab entry {idx} token must be a string"),
                )
            })?;
            let score = pair[1].as_f64().ok_or_else(|| {
                StanzaError::model(
                    "subword",
                    format!("Unigram vocab entry {idx} score must be a number"),
                )
            })?;
            if !score.is_finite() {
                return Err(StanzaError::model(
                    "subword",
                    format!("Unigram vocab entry {idx} has non-finite score"),
                ));
            }
            vocab.insert(tok.to_string(), idx as u32);
            scores.push(score);
        }
        let unk_id = obj
            .get("unk_id")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .ok_or_else(|| {
                StanzaError::model("subword", "Unigram model missing integer 'unk_id'")
            })?;
        if (unk_id as usize) >= scores.len() {
            return Err(StanzaError::model(
                "subword",
                format!(
                    "Unigram unk_id ({unk_id}) out of bounds for vocab size {}",
                    scores.len()
                ),
            ));
        }
        let byte_fallback = obj
            .get("byte_fallback")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(Self::Unigram {
            vocab,
            scores,
            unk_id,
            byte_fallback,
        })
    }

    /// Looks up a token string in the base vocabulary.
    pub(crate) fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::WordPiece { vocab, .. }
            | Self::Bpe { vocab, .. }
            | Self::Unigram { vocab, .. } => vocab.get(token).copied(),
        }
    }

    /// Returns the base vocabulary size.
    pub(crate) fn vocab_size(&self) -> usize {
        match self {
            Self::WordPiece { vocab, .. }
            | Self::Bpe { vocab, .. }
            | Self::Unigram { vocab, .. } => vocab.len(),
        }
    }

    /// Returns the model's unknown token ID when configured.
    pub(crate) fn unk_id(&self) -> Option<u32> {
        match self {
            Self::WordPiece { unk_id, .. } | Self::Unigram { unk_id, .. } => Some(*unk_id),
            Self::Bpe { unk_id, .. } => *unk_id,
        }
    }

    /// Encodes a single pre-tokenized piece into one or more token IDs.
    pub(crate) fn encode_piece(&self, piece: &str) -> Vec<u32> {
        if piece.is_empty() {
            return Vec::new();
        }
        match self {
            Self::WordPiece {
                vocab,
                unk_id,
                continuing_subword_prefix,
                max_input_chars_per_word,
            } => encode_wordpiece(
                piece,
                vocab,
                *unk_id,
                continuing_subword_prefix,
                *max_input_chars_per_word,
            ),
            Self::Bpe {
                vocab,
                merges,
                unk_id,
                continuing_subword_prefix,
                end_of_word_suffix,
                byte_fallback,
            } => encode_bpe(
                piece,
                vocab,
                merges,
                *unk_id,
                continuing_subword_prefix.as_deref(),
                end_of_word_suffix.as_deref(),
                *byte_fallback,
            ),
            Self::Unigram {
                vocab,
                scores,
                unk_id,
                byte_fallback,
            } => encode_unigram(piece, vocab, scores, *unk_id, *byte_fallback),
        }
    }
}

fn parse_vocab_object(obj: &serde_json::Map<String, Value>) -> Result<BTreeMap<String, u32>> {
    let mut vocab = BTreeMap::new();
    for (tok, id_val) in obj {
        let id = id_val.as_u64().ok_or_else(|| {
            StanzaError::model("subword", format!("vocab token '{tok}' has non-integer ID"))
        })?;
        let id_u32 = u32::try_from(id).map_err(|_| {
            StanzaError::model("subword", format!("vocab token '{tok}' ID overflows u32"))
        })?;
        vocab.insert(tok.clone(), id_u32);
    }
    Ok(vocab)
}

fn encode_wordpiece(
    piece: &str,
    vocab: &BTreeMap<String, u32>,
    unk_id: u32,
    prefix: &str,
    max_chars: usize,
) -> Vec<u32> {
    let chars: Vec<char> = piece.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    if chars.len() > max_chars {
        return vec![unk_id];
    }
    let mut ids = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = chars.len();
        let mut matched: Option<(u32, usize)> = None;
        while start < end {
            let sub: String = chars[start..end].iter().collect();
            let candidate = if start == 0 {
                sub
            } else {
                format!("{prefix}{sub}")
            };
            if let Some(&id) = vocab.get(&candidate) {
                matched = Some((id, end));
                break;
            }
            end -= 1;
        }
        if let Some((id, next_start)) = matched {
            ids.push(id);
            start = next_start;
        } else {
            return vec![unk_id];
        }
    }
    ids
}

fn encode_bpe(
    piece: &str,
    vocab: &BTreeMap<String, u32>,
    merges: &BTreeMap<(String, String), usize>,
    unk_id: Option<u32>,
    continuing_prefix: Option<&str>,
    end_suffix: Option<&str>,
    byte_fallback: bool,
) -> Vec<u32> {
    let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
    if symbols.is_empty() {
        return Vec::new();
    }
    if let Some(suffix) = end_suffix
        && let Some(last) = symbols.last_mut()
    {
        last.push_str(suffix);
    }

    while symbols.len() >= 2 {
        let mut best_rank: Option<usize> = None;
        let mut best_idx: Option<usize> = None;
        for i in 0..symbols.len() - 1 {
            let key = (symbols[i].clone(), symbols[i + 1].clone());
            if let Some(&rank) = merges.get(&key)
                && best_rank.is_none_or(|cur| rank < cur)
            {
                best_rank = Some(rank);
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
        symbols[idx] = merged;
        symbols.remove(idx + 1);
    }

    let mut ids = Vec::with_capacity(symbols.len());
    for (idx, sym) in symbols.iter().enumerate() {
        let lookup = if idx > 0
            && let Some(pref) = continuing_prefix
        {
            format!("{pref}{sym}")
        } else {
            sym.clone()
        };
        if let Some(&id) = vocab.get(&lookup) {
            ids.push(id);
        } else if byte_fallback {
            for &b in sym.as_bytes() {
                let hex_tok = format!("<0x{b:02X}>");
                if let Some(&id) = vocab.get(&hex_tok) {
                    ids.push(id);
                } else if let Some(u) = unk_id {
                    ids.push(u);
                }
            }
        } else if let Some(u) = unk_id {
            ids.push(u);
        }
    }
    ids
}

fn encode_unigram(
    piece: &str,
    vocab: &BTreeMap<String, u32>,
    scores: &[f64],
    unk_id: u32,
    byte_fallback: bool,
) -> Vec<u32> {
    let char_offsets: Vec<usize> = piece.char_indices().map(|(i, _)| i).collect();
    let n = char_offsets.len();
    if n == 0 {
        return Vec::new();
    }
    let mut byte_bounds = char_offsets;
    byte_bounds.push(piece.len());

    // Viterbi DP: best_score[i] = optimal log-prob for prefix piece[0..byte_bounds[i]].
    let unk_penalty = scores
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .min(-10.0)
        - 10.0;

    let mut best_score = vec![f64::NEG_INFINITY; n + 1];
    let mut back_start = vec![0usize; n + 1];
    let mut back_id = vec![unk_id; n + 1];
    best_score[0] = 0.0;

    for i in 0..n {
        if !best_score[i].is_finite() {
            continue;
        }
        let mut matched_single = false;
        for j in (i + 1)..=n {
            let sub = &piece[byte_bounds[i]..byte_bounds[j]];
            if let Some(&id) = vocab.get(sub) {
                let cand_score = best_score[i] + scores[id as usize];
                if cand_score > best_score[j] {
                    best_score[j] = cand_score;
                    back_start[j] = i;
                    back_id[j] = id;
                }
                if j == i + 1 {
                    matched_single = true;
                }
            }
        }
        if !matched_single {
            let cand_score = best_score[i] + unk_penalty;
            if cand_score > best_score[i + 1] {
                best_score[i + 1] = cand_score;
                back_start[i + 1] = i;
                back_id[i + 1] = unk_id;
            }
        }
    }

    let mut rev_ids = Vec::new();
    let mut cur = n;
    while cur > 0 {
        let prev = back_start[cur];
        let id = back_id[cur];
        if id == unk_id && byte_fallback {
            let sub = &piece[byte_bounds[prev]..byte_bounds[cur]];
            let mut byte_ids = Vec::new();
            for &b in sub.as_bytes() {
                let hex_tok = format!("<0x{b:02X}>");
                byte_ids.push(vocab.get(&hex_tok).copied().unwrap_or(unk_id));
            }
            for &bid in byte_ids.iter().rev() {
                rev_ids.push(bid);
            }
        } else {
            rev_ids.push(id);
        }
        cur = prev;
    }
    rev_ids.reverse();
    rev_ids
}
