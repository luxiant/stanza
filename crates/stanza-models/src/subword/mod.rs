//! Pure-Rust Hugging Face `tokenizer.json` subword tokenizer (`HfSubwordTokenizer`) and
//! local Hugging Face configuration/weights loader (`DQ-149`, `DQ-150`).
//!
//! Implements layer-5 [`stanza_nn::SubwordTokenizer`] without any external C/Oniguruma or
//! `tokenizers` crates, supporting `Normalizer`, `PreTokenizer`, `WordPiece`, `BPE`, `Unigram`,
//! `added_tokens`, `post_processor`, and upstream `fix_blank_tokens` (`"-"`) alignment safety.

// DD:DQ-149 — Implements pure-Rust HfSubwordTokenizer for WordPiece, BPE, and Unigram tokenizer.json files with E406 validation.
// DD:DQ-148 — Keeps serde_json strictly private and guarantees Send + Sync public API.

pub(crate) mod hf_loader;
mod model;
mod normalizer;
mod pretokenizer;

use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::Path;

use serde_json::Value;
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    ComputeDevice, SubwordBatch, SubwordTokenizer, Tensor, TokenizedSentence, TransformerConfig,
    VocabSubwordTokenizer,
};

use crate::subword::model::HfSubwordModel;
use crate::subword::normalizer::HfNormalizer;
use crate::subword::pretokenizer::HfPreTokenizer;

/// Loads and validates a [`TransformerConfig`] from a local Hugging Face `config.json` file.
pub fn load_hf_transformer_config(path: impl AsRef<Path>) -> Result<TransformerConfig> {
    hf_loader::load_hf_config(path.as_ref()).map(|spec| spec.config)
}

/// Pure-Rust Hugging Face `tokenizer.json` runner implementing [`SubwordTokenizer`].
///
/// Guarantees deterministic subword ID generation and aligned `word_spans` across WordPiece,
/// BPE, and Unigram tokenizers while strictly rejecting corrupt JSON or unsupported
/// `model.type` values with [`StanzaError::Model`] (`E406`).
#[derive(Debug, Clone)]
pub struct HfSubwordTokenizer {
    normalizer: HfNormalizer,
    pre_tokenizer: HfPreTokenizer,
    model: HfSubwordModel,
    added_tokens: BTreeMap<String, u32>,
    pad_id: u32,
    cls_id: Option<u32>,
    sep_id: Option<u32>,
    unk_id: u32,
    tokenized_template: TokenizedSentence,
}

impl HfSubwordTokenizer {
    /// Loads and validates an [`HfSubwordTokenizer`] from a `tokenizer.json` file on disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref).map_err(|err| {
            StanzaError::io(
                "read Hugging Face tokenizer.json",
                Some(path_ref.to_path_buf()),
                err,
            )
        })?;
        Self::from_json_str(&raw)
    }

    /// Parses and validates an [`HfSubwordTokenizer`] from a `tokenizer.json` UTF-8 string.
    pub fn from_json_str(json_str: &str) -> Result<Self> {
        // DD:DQ-149 — Rejects corrupt JSON, missing required sections, or unsupported model.type with E406.
        let root: Value = serde_json::from_str(json_str).map_err(|err| {
            StanzaError::model("subword", format!("corrupt tokenizer.json payload: {err}"))
        })?;
        let obj = root.as_object().ok_or_else(|| {
            StanzaError::model("subword", "tokenizer.json root must be a JSON object")
        })?;

        let model_val = obj.get("model").ok_or_else(|| {
            StanzaError::model("subword", "tokenizer.json missing required 'model' section")
        })?;
        let model = HfSubwordModel::from_json(model_val)?;

        let normalizer = match obj.get("normalizer") {
            Some(v) => HfNormalizer::from_json(v)?,
            None => HfNormalizer::Identity,
        };
        let pre_tokenizer = match obj.get("pre_tokenizer") {
            Some(v) => HfPreTokenizer::from_json(v)?,
            None => HfPreTokenizer::Identity,
        };

        let mut added_tokens = BTreeMap::new();
        if let Some(arr) = obj.get("added_tokens").and_then(Value::as_array) {
            for item in arr {
                if let Some(tok_obj) = item.as_object()
                    && let (Some(content), Some(id_u64)) = (
                        tok_obj.get("content").and_then(Value::as_str),
                        tok_obj.get("id").and_then(Value::as_u64),
                    )
                    && let Ok(id_u32) = u32::try_from(id_u64)
                {
                    added_tokens.insert(content.to_string(), id_u32);
                }
            }
        }

        let lookup_token = |tok: &str| -> Option<u32> {
            added_tokens
                .get(tok)
                .copied()
                .or_else(|| model.token_to_id(tok))
        };

        let (mut cls_id, mut sep_id) = match obj.get("post_processor") {
            Some(pp) if !pp.is_null() => extract_post_processor_bounds(pp, &lookup_token)?,
            _ => (None, None),
        };
        if cls_id.is_none() {
            cls_id = lookup_token("[CLS]").or_else(|| lookup_token("<s>"));
        }
        if sep_id.is_none() {
            sep_id = lookup_token("[SEP]").or_else(|| lookup_token("</s>"));
        }

        let pad_id = obj
            .get("padding")
            .and_then(Value::as_object)
            .and_then(|p| p.get("pad_id").and_then(Value::as_u64))
            .and_then(|id| u32::try_from(id).ok())
            .or_else(|| lookup_token("[PAD]"))
            .or_else(|| lookup_token("<pad>"))
            .unwrap_or(0);

        let unk_id = model
            .unk_id()
            .or_else(|| lookup_token("[UNK]"))
            .or_else(|| lookup_token("<unk>"))
            .unwrap_or(pad_id);

        let tokenized_template =
            VocabSubwordTokenizer::from_tokens(["_"], 0, 0)?.tokenize_sentence(&[])?;

        Ok(Self {
            normalizer,
            pre_tokenizer,
            model,
            added_tokens,
            pad_id,
            cls_id,
            sep_id,
            unk_id,
            tokenized_template,
        })
    }

    /// Returns the total vocabulary size (including added tokens with IDs beyond base vocab).
    pub fn vocab_size(&self) -> usize {
        let max_added = self
            .added_tokens
            .values()
            .copied()
            .max()
            .map(|id| id as usize + 1)
            .unwrap_or(0);
        self.model.vocab_size().max(max_added)
    }

    /// Looks up a token string in added tokens or the base model vocabulary.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.added_tokens
            .get(token)
            .copied()
            .or_else(|| self.model.token_to_id(token))
    }

    /// Returns the unknown token ID.
    pub const fn unk_token_id(&self) -> u32 {
        self.unk_id
    }

    /// Tokenizes a batch of pre-tokenized sentences into a padded [`SubwordBatch`] and
    /// per-sentence aligned word spans.
    pub fn encode_batch(
        &self,
        sentences: &[Vec<String>],
        device: &ComputeDevice,
    ) -> Result<(SubwordBatch, Vec<Vec<Range<usize>>>)> {
        if sentences.is_empty() {
            return Err(StanzaError::model(
                "subword",
                "cannot build SubwordBatch from an empty sentence slice",
            ));
        }
        let mut tokenized = Vec::with_capacity(sentences.len());
        let mut max_len = 1usize;
        for sent in sentences {
            let tok = self.tokenize_sentence(sent)?;
            max_len = max_len.max(tok.input_ids.len());
            tokenized.push(tok);
        }

        let batch_size = tokenized.len();
        let mut ids_flat = vec![self.pad_id; batch_size * max_len];
        let mut mask_flat = vec![0u8; batch_size * max_len];
        let mut spans = Vec::with_capacity(batch_size);

        for (b, tok) in tokenized.into_iter().enumerate() {
            for (t, id) in tok.input_ids.iter().copied().enumerate() {
                ids_flat[b * max_len + t] = id;
                mask_flat[b * max_len + t] = 1;
            }
            spans.push(tok.word_spans);
        }

        let input_ids = Tensor::from_slice_u32(&ids_flat, [batch_size, max_len], device)?;
        let attention_mask = Tensor::from_slice_u8(&mask_flat, [batch_size, max_len], device)?;
        let batch = SubwordBatch::new(input_ids, attention_mask, None)?;
        Ok((batch, spans))
    }

    fn encode_single_word_raw(&self, word: &str, is_first_word: bool) -> Vec<u32> {
        if let Some(&id) = self.added_tokens.get(word) {
            return vec![id];
        }
        let normalized = self.normalizer.normalize(word);
        if normalized.is_empty() {
            return Vec::new();
        }
        if let Some(&id) = self.added_tokens.get(&normalized) {
            return vec![id];
        }
        let pieces = self
            .pre_tokenizer
            .pre_tokenize_word(&normalized, is_first_word);
        let mut ids = Vec::new();
        for piece in pieces {
            if let Some(&id) = self.added_tokens.get(&piece) {
                ids.push(id);
            } else {
                ids.extend(self.model.encode_piece(&piece));
            }
        }
        ids
    }

    /// Encodes a single word while applying upstream `fix_blank_tokens` (`"-"`) fallback
    /// whenever a word vaporizes to zero subword pieces.
    fn encode_word_non_empty(&self, word: &str, is_first_word: bool) -> Vec<u32> {
        let ids = self.encode_single_word_raw(word, is_first_word);
        if !ids.is_empty() {
            return ids;
        }
        // Mirror bert_embedding.py::fix_blank_tokens: replace vaporized words with "-".
        let dash_ids = self.encode_single_word_raw("-", is_first_word);
        if !dash_ids.is_empty() {
            return dash_ids;
        }
        vec![self.unk_id]
    }

    /// Encodes a single word for `coref` (`models/coref/model.py::build_doc`), applying
    /// upstream `TOKENIZER_MAPS` (`roberta-large`) and `TOKENIZER_FILTERS` (`albert-*-v2`),
    /// and falling back to non-empty encoding so `WordEncoder` never receives a blank span.
    pub(crate) fn encode_word_for_coref(
        &self,
        word: &str,
        is_first_word: bool,
        bert_model_name: &str,
    ) -> Vec<u32> {
        // Upstream TOKENIZER_MAPS for roberta-large.
        if bert_model_name.contains("roberta-large")
            && matches!(word, "." | "," | "!" | "?" | ":" | ";" | "'s")
            && let Some(id) = self.token_to_id(word)
        {
            return vec![id];
        }

        let mut ids = self.encode_single_word_raw(word, is_first_word);

        // Upstream TOKENIZER_FILTERS for albert-xxlarge-v2 / albert-large-v2: drop standalone U+2581.
        if (bert_model_name.contains("albert-xxlarge-v2")
            || bert_model_name.contains("albert-large-v2"))
            && let Some(sp_id) = self.token_to_id("\u{2581}")
        {
            ids.retain(|&id| id != sp_id);
        }

        if !ids.is_empty() {
            return ids;
        }
        self.encode_word_non_empty(word, is_first_word)
    }
}

impl SubwordTokenizer for HfSubwordTokenizer {
    fn tokenize_sentence(&self, words: &[String]) -> Result<TokenizedSentence> {
        let mut input_ids = Vec::new();
        if let Some(cls) = self.cls_id {
            input_ids.push(cls);
        }
        let mut word_spans = Vec::with_capacity(words.len());
        for (idx, word) in words.iter().enumerate() {
            let start = input_ids.len();
            let sub_ids = self.encode_word_non_empty(word, idx == 0);
            input_ids.extend_from_slice(&sub_ids);
            let end = input_ids.len();
            word_spans.push(start..end);
        }
        if let Some(sep) = self.sep_id {
            input_ids.push(sep);
        }
        if input_ids.is_empty() {
            input_ids.push(self.pad_id);
        }
        let mut tok = self.tokenized_template.clone();
        tok.input_ids = input_ids;
        tok.word_spans = word_spans;
        // Ensure every span is strictly non-empty and in bounds.
        for span in &tok.word_spans {
            if span.start >= span.end || span.end > tok.input_ids.len() {
                return Err(StanzaError::model(
                    "subword",
                    "internal error: produced invalid subword word_span",
                ));
            }
        }
        Ok(tok)
    }

    fn pad_token_id(&self) -> u32 {
        self.pad_id
    }

    fn cls_token_id(&self) -> Option<u32> {
        self.cls_id
    }

    fn sep_token_id(&self) -> Option<u32> {
        self.sep_id
    }
}

fn extract_post_processor_bounds<F>(
    value: &Value,
    lookup_token: &F,
) -> Result<(Option<u32>, Option<u32>)>
where
    F: Fn(&str) -> Option<u32>,
{
    let obj = value.as_object().ok_or_else(|| {
        StanzaError::model(
            "subword",
            "tokenizer.json 'post_processor' must be an object or null",
        )
    })?;
    let pp_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
    match pp_type {
        "BertProcessing" | "RobertaProcessing" => {
            let cls = parse_tuple_token_id(obj.get("cls"), lookup_token);
            let sep = parse_tuple_token_id(obj.get("sep"), lookup_token);
            Ok((cls, sep))
        }
        "TemplateProcessing" => {
            let mut special_map: BTreeMap<String, u32> = BTreeMap::new();
            if let Some(specials) = obj.get("special_tokens").and_then(Value::as_object) {
                for (name, spec) in specials {
                    if let Some(id_val) = spec
                        .get("ids")
                        .and_then(Value::as_array)
                        .and_then(|arr| arr.first())
                        .and_then(Value::as_u64)
                        && let Ok(id_u32) = u32::try_from(id_val)
                    {
                        special_map.insert(name.clone(), id_u32);
                    }
                }
            }
            let mut cls = None;
            let mut sep = None;
            let mut seen_seq = false;
            if let Some(single) = obj.get("single").and_then(Value::as_array) {
                for item in single {
                    if item.get("Sequence").is_some() {
                        seen_seq = true;
                    } else if let Some(sp) = item.get("SpecialToken").and_then(Value::as_object)
                        && let Some(sp_name) = sp.get("id").and_then(Value::as_str)
                    {
                        let resolved = special_map
                            .get(sp_name)
                            .copied()
                            .or_else(|| lookup_token(sp_name));
                        if !seen_seq && cls.is_none() {
                            cls = resolved;
                        } else if seen_seq && sep.is_none() {
                            sep = resolved;
                        }
                    }
                }
            }
            Ok((cls, sep))
        }
        "Sequence" => {
            if let Some(processors) = obj.get("processors").and_then(Value::as_array) {
                let mut cls = None;
                let mut sep = None;
                for child in processors {
                    let (c, s) = extract_post_processor_bounds(child, lookup_token)?;
                    if cls.is_none() {
                        cls = c;
                    }
                    if sep.is_none() {
                        sep = s;
                    }
                }
                return Ok((cls, sep));
            }
            Ok((None, None))
        }
        "ByteLevel" => Ok((None, None)),
        _ => Ok((None, None)),
    }
}

fn parse_tuple_token_id<F>(value: Option<&Value>, lookup_token: &F) -> Option<u32>
where
    F: Fn(&str) -> Option<u32>,
{
    let arr = value?.as_array()?;
    if arr.len() >= 2
        && let Some(id_u64) = arr[1].as_u64()
        && let Ok(id_u32) = u32::try_from(id_u64)
    {
        return Some(id_u32);
    }
    arr.first().and_then(Value::as_str).and_then(lookup_token)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn hf_subword_tokenizer_is_send_and_sync() {
        assert_send_sync::<HfSubwordTokenizer>();
    }

    #[test]
    fn wordpiece_normalization_alignment_and_blank_token_fallback() {
        let json = r###"{
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": true,
                "lowercase": true
            },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 1,
                    "[CLS]": 2,
                    "[SEP]": 3,
                    "cafe": 4,
                    "un": 5,
                    "##known": 6,
                    "-": 7,
                    "!": 8
                }
            },
            "added_tokens": [
                { "id": 0, "content": "[PAD]", "special": true },
                { "id": 2, "content": "[CLS]", "special": true },
                { "id": 3, "content": "[SEP]", "special": true }
            ],
            "post_processor": {
                "type": "BertProcessing",
                "cls": ["[CLS]", 2],
                "sep": ["[SEP]", 3]
            }
        }"###;

        let tok = HfSubwordTokenizer::from_json_str(json).unwrap();
        assert_eq!(tok.pad_token_id(), 0);
        assert_eq!(tok.cls_token_id(), Some(2));
        assert_eq!(tok.sep_token_id(), Some(3));

        // Soft hyphen "\u{00AD}" vaporizes under BertNormalizer; fix_blank_tokens maps it to "-".
        let words = vec![
            "Café".to_string(),
            "Unknown!".to_string(),
            "\u{00AD}".to_string(),
        ];
        let encoded = tok.tokenize_sentence(&words).unwrap();
        assert_eq!(encoded.input_ids, vec![2, 4, 5, 6, 8, 7, 3]);
        assert_eq!(encoded.word_spans, vec![1..2, 2..5, 5..6]);

        let (batch, spans) = tok.encode_batch(&[words], &ComputeDevice::cpu()).unwrap();
        assert_eq!(batch.batch_size(), 1);
        assert_eq!(batch.seq_len(), 7);
        assert_eq!(spans[0], vec![1..2, 2..5, 5..6]);
    }

    #[test]
    fn bpe_byte_level_and_end_of_word_suffix_segmentation() {
        let json = r#"{
            "normalizer": null,
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": true },
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<s>": 0,
                    "<pad>": 1,
                    "</s>": 2,
                    "<unk>": 3,
                    "Ġ": 4,
                    "h": 5,
                    "i": 6,
                    "Ġh": 7,
                    "Ġhi": 8,
                    "Ġc": 9,
                    "a": 10,
                    "t": 11,
                    "at": 12,
                    "Ġcat": 13,
                    "-": 14,
                    "Ġ-": 15
                },
                "merges": [
                    "Ġ h",
                    "Ġh i",
                    "a t",
                    "Ġ c",
                    "Ġc at"
                ]
            },
            "post_processor": {
                "type": "RobertaProcessing",
                "cls": ["<s>", 0],
                "sep": ["</s>", 2]
            }
        }"#;

        let tok = HfSubwordTokenizer::from_json_str(json).unwrap();
        assert_eq!(tok.pad_token_id(), 1);
        assert_eq!(tok.cls_token_id(), Some(0));
        assert_eq!(tok.sep_token_id(), Some(2));

        let words = vec!["hi".to_string(), "cat".to_string()];
        let out = tok.tokenize_sentence(&words).unwrap();
        assert_eq!(out.input_ids, vec![0, 8, 13, 2]);
        assert_eq!(out.word_spans, vec![1..2, 2..3]);
    }

    #[test]
    fn unigram_viterbi_metaspace_segmentation() {
        let json = r#"{
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    { "type": "Strip", "strip_left": true, "strip_right": true },
                    { "type": "Lowercase" }
                ]
            },
            "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "add_prefix_space": true },
            "model": {
                "type": "Unigram",
                "unk_id": 3,
                "vocab": [
                    ["<s>", 0.0],
                    ["<pad>", 0.0],
                    ["</s>", 0.0],
                    ["<unk>", 0.0],
                    ["▁", -5.0],
                    ["▁un", -1.0],
                    ["happy", -1.0],
                    ["▁unhappy", -4.5],
                    ["u", -3.0],
                    ["n", -3.0],
                    ["h", -3.0],
                    ["a", -3.0],
                    ["p", -3.0],
                    ["y", -3.0]
                ]
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": "<s>", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "</s>", "type_id": 0 } }
                ],
                "special_tokens": {
                    "<s>": { "id": "<s>", "ids": [0], "tokens": ["<s>"] },
                    "</s>": { "id": "</s>", "ids": [2], "tokens": ["</s>"] }
                }
            }
        }"#;

        let tok = HfSubwordTokenizer::from_json_str(json).unwrap();
        // Viterbi picks "▁un" (-1.0) + "happy" (-1.0) = -2.0 over "▁unhappy" (-4.5).
        let out = tok.tokenize_sentence(&["Unhappy".to_string()]).unwrap();
        assert_eq!(out.input_ids, vec![0, 5, 6, 2]);
        assert_eq!(out.word_spans, vec![1..3]);
    }

    #[test]
    fn corrupt_json_and_unsupported_model_type_fail_with_e406() {
        let err_json = HfSubwordTokenizer::from_json_str("{not valid json").unwrap_err();
        assert_eq!(err_json.code(), "E406");

        let err_missing = HfSubwordTokenizer::from_json_str(r#"{"version":"1.0"}"#).unwrap_err();
        assert_eq!(err_missing.code(), "E406");

        let err_type =
            HfSubwordTokenizer::from_json_str(r#"{"model":{"type":"WordLevel","vocab":{"a":0}}}"#)
                .unwrap_err();
        assert_eq!(err_type.code(), "E406");
    }
}
