//! Shared checkpoint configuration extraction, vocabulary adapters, bundle I/O,
//! deterministic batching utilities, and differentiable loss helpers for layer-6 models.

// DD:DQ-138 — Implements ConfigReader, vocab adapters (including TokenVocab, Seq2SeqVocab, DeltaVocab), bundle I/O, and batching utilities.
// DD:DQ-136 — Avoids external concrete types in public APIs and guarantees Send + Sync value types.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::vocab::{
    CharVocab, CompositeVocab, EMPTY_ID, MultiVocab, PAD, UNK, VOCAB_PREFIX, Vocab, VocabEntry,
};
use stanza_resf_infra::serde as infra_serde;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    ComputeDevice, DType, ParamStore, Tensor, load_checkpoint, save_checkpoint,
};

/// Padding symbol ID in [`TokenVocab`] (`0`).
pub const TOKEN_PAD_ID: usize = 0;

/// Unknown symbol ID in [`TokenVocab`] (`1`).
pub const TOKEN_UNK_ID: usize = 1;

/// Fixed 2-entry prefix used by Python Stanza's `tokenization/vocab.py`.
pub const TOKEN_VOCAB_PREFIX: [&str; 2] = [PAD, UNK];

/// Start-of-sequence special token string used by Seq2Seq models (`MWT`, `Lemma`).
pub const SEQ2SEQ_SOS: &str = "<SOS>";

/// End-of-sequence special token string used by Seq2Seq models (`MWT`, `Lemma`).
pub const SEQ2SEQ_EOS: &str = "<EOS>";

/// Padding symbol ID in [`Seq2SeqVocab`] (`0`).
pub const SEQ2SEQ_PAD_ID: usize = 0;

/// Unknown symbol ID in [`Seq2SeqVocab`] (`1`).
pub const SEQ2SEQ_UNK_ID: usize = 1;

/// Start-of-sequence symbol ID in [`Seq2SeqVocab`] (`2`).
pub const SEQ2SEQ_SOS_ID: usize = 2;

/// End-of-sequence symbol ID in [`Seq2SeqVocab`] (`3`).
pub const SEQ2SEQ_EOS_ID: usize = 3;

/// Fixed 4-entry prefix used by Python Stanza's `seq2seq_constant.py` (`MWT`, `Lemma`).
pub const SEQ2SEQ_VOCAB_PREFIX: [&str; 4] = [PAD, UNK, SEQ2SEQ_SOS, SEQ2SEQ_EOS];

/// Strongly typed reader over a checkpoint hyperparameter map (`BTreeMap<String, CheckpointValue>`).
#[derive(Debug, Clone, Copy)]
pub struct ConfigReader<'a> {
    model_name: &'a str,
    map: &'a BTreeMap<String, CheckpointValue>,
}

impl<'a> ConfigReader<'a> {
    /// Creates a new [`ConfigReader`] for `model_name` over `map`.
    pub const fn new(model_name: &'a str, map: &'a BTreeMap<String, CheckpointValue>) -> Self {
        Self { model_name, map }
    }

    /// Returns the raw [`CheckpointValue`] for `key`, if present.
    pub fn get_raw(&self, key: &str) -> Option<&'a CheckpointValue> {
        self.map.get(key)
    }

    /// Returns `true` if `key` exists and is not [`CheckpointValue::Null`].
    pub fn has_non_null(&self, key: &str) -> bool {
        matches!(self.map.get(key), Some(v) if !matches!(v, CheckpointValue::Null))
    }

    /// Reads a required boolean configuration entry.
    pub fn required_bool(&self, key: &str) -> Result<bool> {
        self.optional_bool(key)?.ok_or_else(|| {
            StanzaError::model(
                self.model_name,
                format!("missing required boolean config key '{key}'"),
            )
        })
    }

    /// Reads an optional boolean configuration entry (`Null` treated as `None`).
    pub fn optional_bool(&self, key: &str) -> Result<Option<bool>> {
        match self.map.get(key) {
            None | Some(CheckpointValue::Null) => Ok(None),
            Some(CheckpointValue::Bool(v)) => Ok(Some(*v)),
            Some(other) => Err(StanzaError::model(
                self.model_name,
                format!(
                    "config key '{key}' expected bool, got {}",
                    checkpoint_value_kind(other)
                ),
            )),
        }
    }

    /// Reads an optional boolean entry, falling back to `default` when absent or `Null`.
    pub fn bool_or(&self, key: &str, default: bool) -> Result<bool> {
        Ok(self.optional_bool(key)?.unwrap_or(default))
    }

    /// Reads a required non-negative `usize` configuration entry.
    pub fn required_usize(&self, key: &str) -> Result<usize> {
        self.optional_usize(key)?.ok_or_else(|| {
            StanzaError::model(
                self.model_name,
                format!("missing required integer config key '{key}'"),
            )
        })
    }

    /// Reads an optional non-negative `usize` configuration entry (`Null` treated as `None`).
    pub fn optional_usize(&self, key: &str) -> Result<Option<usize>> {
        match self.map.get(key) {
            None | Some(CheckpointValue::Null) => Ok(None),
            Some(CheckpointValue::Int(v)) => {
                if *v < 0 {
                    return Err(StanzaError::model(
                        self.model_name,
                        format!("config key '{key}' must be non-negative, got {v}"),
                    ));
                }
                usize::try_from(*v).map(Some).map_err(|_| {
                    StanzaError::model(
                        self.model_name,
                        format!("config key '{key}' integer {v} overflows usize"),
                    )
                })
            }
            Some(other) => Err(StanzaError::model(
                self.model_name,
                format!(
                    "config key '{key}' expected non-negative int, got {}",
                    checkpoint_value_kind(other)
                ),
            )),
        }
    }

    /// Reads an optional `usize` entry, falling back to `default` when absent or `Null`.
    pub fn usize_or(&self, key: &str, default: usize) -> Result<usize> {
        Ok(self.optional_usize(key)?.unwrap_or(default))
    }

    /// Reads a required signed `i64` configuration entry.
    pub fn required_i64(&self, key: &str) -> Result<i64> {
        self.optional_i64(key)?.ok_or_else(|| {
            StanzaError::model(
                self.model_name,
                format!("missing required integer config key '{key}'"),
            )
        })
    }

    /// Reads an optional signed `i64` configuration entry (`Null` treated as `None`).
    pub fn optional_i64(&self, key: &str) -> Result<Option<i64>> {
        match self.map.get(key) {
            None | Some(CheckpointValue::Null) => Ok(None),
            Some(CheckpointValue::Int(v)) => Ok(Some(*v)),
            Some(other) => Err(StanzaError::model(
                self.model_name,
                format!(
                    "config key '{key}' expected int, got {}",
                    checkpoint_value_kind(other)
                ),
            )),
        }
    }

    /// Reads an optional `i64` entry, falling back to `default` when absent or `Null`.
    pub fn i64_or(&self, key: &str, default: i64) -> Result<i64> {
        Ok(self.optional_i64(key)?.unwrap_or(default))
    }

    /// Reads a required finite floating-point configuration entry (accepts integer values).
    pub fn required_f64(&self, key: &str) -> Result<f64> {
        self.optional_f64(key)?.ok_or_else(|| {
            StanzaError::model(
                self.model_name,
                format!("missing required float config key '{key}'"),
            )
        })
    }

    /// Reads an optional finite floating-point entry (`Null` treated as `None`).
    pub fn optional_f64(&self, key: &str) -> Result<Option<f64>> {
        let parsed = match self.map.get(key) {
            None | Some(CheckpointValue::Null) => return Ok(None),
            Some(CheckpointValue::Float(v)) => *v,
            Some(CheckpointValue::Int(v)) => *v as f64,
            Some(other) => {
                return Err(StanzaError::model(
                    self.model_name,
                    format!(
                        "config key '{key}' expected float, got {}",
                        checkpoint_value_kind(other)
                    ),
                ));
            }
        };
        if !parsed.is_finite() {
            return Err(StanzaError::model(
                self.model_name,
                format!("config key '{key}' must be finite, got {parsed}"),
            ));
        }
        Ok(Some(parsed))
    }

    /// Reads an optional float entry, falling back to `default` when absent or `Null`.
    pub fn f64_or(&self, key: &str, default: f64) -> Result<f64> {
        Ok(self.optional_f64(key)?.unwrap_or(default))
    }

    /// Reads a required UTF-8 string configuration entry.
    pub fn required_str(&self, key: &str) -> Result<&'a str> {
        self.optional_str(key)?.ok_or_else(|| {
            StanzaError::model(
                self.model_name,
                format!("missing required string config key '{key}'"),
            )
        })
    }

    /// Reads an optional UTF-8 string configuration entry (`Null` treated as `None`).
    pub fn optional_str(&self, key: &str) -> Result<Option<&'a str>> {
        match self.map.get(key) {
            None | Some(CheckpointValue::Null) => Ok(None),
            Some(CheckpointValue::String(s)) => Ok(Some(s.as_str())),
            Some(other) => Err(StanzaError::model(
                self.model_name,
                format!(
                    "config key '{key}' expected string, got {}",
                    checkpoint_value_kind(other)
                ),
            )),
        }
    }

    /// Reads an optional string entry, falling back to `default` when absent or `Null`.
    pub fn str_or(&self, key: &str, default: &'a str) -> Result<&'a str> {
        Ok(self.optional_str(key)?.unwrap_or(default))
    }

    /// Reads an optional list of strings (accepting either a JSON/Pickle list of strings
    /// or a comma-separated string).
    pub fn optional_string_list(&self, key: &str) -> Result<Option<Vec<String>>> {
        match self.map.get(key) {
            None | Some(CheckpointValue::Null) => Ok(None),
            Some(CheckpointValue::List(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        CheckpointValue::String(s) => out.push(s.clone()),
                        other => {
                            return Err(StanzaError::model(
                                self.model_name,
                                format!(
                                    "config key '{key}' list item expected string, got {}",
                                    checkpoint_value_kind(other)
                                ),
                            ));
                        }
                    }
                }
                Ok(Some(out))
            }
            Some(CheckpointValue::String(raw)) => {
                let items: Vec<String> = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                Ok(Some(items))
            }
            Some(other) => Err(StanzaError::model(
                self.model_name,
                format!(
                    "config key '{key}' expected string list, got {}",
                    checkpoint_value_kind(other)
                ),
            )),
        }
    }
}

fn checkpoint_value_kind(value: &CheckpointValue) -> &'static str {
    match value {
        CheckpointValue::Null => "null",
        CheckpointValue::Bool(_) => "bool",
        CheckpointValue::Int(_) => "int",
        CheckpointValue::Float(_) => "float",
        CheckpointValue::String(_) => "string",
        CheckpointValue::Bytes(_) => "bytes",
        CheckpointValue::List(_) => "list",
        CheckpointValue::Map(_) => "map",
        _ => "unknown",
    }
}

/// 2-prefix character vocabulary matching Python Stanza's `tokenization/vocab.py`.
///
/// Indices `0` and `1` are permanently reserved for `<PAD>` and `<UNK>` so embedding rows
/// align 1:1 with upstream PyTorch `.pt` tokenizer checkpoints without remapping offsets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenVocab {
    lang: String,
    id2unit: Vec<String>,
    unit2id: BTreeMap<String, usize>,
    lang_replaces_spaces: bool,
}

impl TokenVocab {
    /// Creates an empty [`TokenVocab`] containing only `<PAD>` (0) and `<UNK>` (1).
    pub fn new(lang: impl Into<String>) -> Self {
        let lang = lang.into();
        let lang_replaces_spaces = language_replaces_spaces(&lang);
        let mut id2unit = Vec::with_capacity(TOKEN_VOCAB_PREFIX.len());
        let mut unit2id = BTreeMap::new();
        for (idx, sym) in TOKEN_VOCAB_PREFIX.iter().enumerate() {
            let owned = (*sym).to_string();
            unit2id.insert(owned.clone(), idx);
            id2unit.push(owned);
        }
        Self {
            lang,
            id2unit,
            unit2id,
            lang_replaces_spaces,
        }
    }

    /// Constructs a [`TokenVocab`] from an ordered iterator of units appended after `<PAD>`/`<UNK>`.
    pub fn from_units<I, S>(units: I, lang: impl Into<String>) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut vocab = Self::new(lang);
        for raw in units {
            let unit = raw.into();
            if TOKEN_VOCAB_PREFIX.contains(&unit.as_str()) {
                continue;
            }
            vocab.append(unit);
        }
        vocab
    }

    /// Appends `unit` if not already present, returning its integer ID.
    pub fn append(&mut self, unit: impl Into<String>) -> usize {
        let unit = unit.into();
        if let Some(&existing) = self.unit2id.get(&unit) {
            return existing;
        }
        let idx = self.id2unit.len();
        self.unit2id.insert(unit.clone(), idx);
        self.id2unit.push(unit);
        idx
    }

    /// Returns the language identifier.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns `true` for CJK languages (`zh`, `ja`, `ko`) where spaces inside tokens are stripped.
    pub const fn lang_replaces_spaces(&self) -> bool {
        self.lang_replaces_spaces
    }

    /// Maps `unit` to its integer ID, returning [`TOKEN_UNK_ID`] (`1`) when absent.
    pub fn unit2id(&self, unit: &str) -> usize {
        self.unit2id.get(unit).copied().unwrap_or(TOKEN_UNK_ID)
    }

    /// Maps a character to its integer ID, returning [`TOKEN_UNK_ID`] (`1`) when absent.
    pub fn char2id(&self, ch: char) -> usize {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        self.unit2id(s)
    }

    /// Looks up the string unit for `id`.
    pub fn id2unit(&self, id: usize) -> Result<&str> {
        self.id2unit.get(id).map(String::as_str).ok_or_else(|| {
            StanzaError::vocab(format!(
                "token vocabulary ID {id} out of bounds (len {})",
                self.id2unit.len()
            ))
        })
    }

    /// Maps a slice of units into IDs.
    pub fn map<I, S>(&self, units: I) -> Vec<usize>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        units
            .into_iter()
            .map(|u| self.unit2id(u.as_ref()))
            .collect()
    }

    /// Unmaps a slice of IDs into unit string references.
    pub fn unmap(&self, ids: &[usize]) -> Result<Vec<&str>> {
        ids.iter().map(|&id| self.id2unit(id)).collect()
    }

    /// Normalizes a raw accumulated token string following `tokenization/vocab.py::normalize_token`.
    pub fn normalize_token(&self, token: &str) -> String {
        let trimmed = token.trim_start();
        let mut out = String::with_capacity(trimmed.len());
        for ch in trimmed.chars() {
            if ch.is_whitespace() {
                if !self.lang_replaces_spaces {
                    out.push(' ');
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    /// Returns the total vocabulary size including `<PAD>` and `<UNK>`.
    pub fn len(&self) -> usize {
        self.id2unit.len()
    }

    /// Returns `true` if the vocabulary has zero entries.
    pub fn is_empty(&self) -> bool {
        self.id2unit.is_empty()
    }

    /// Returns all units in ID order.
    pub fn units(&self) -> &[String] {
        &self.id2unit
    }

    /// Serializes to deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        infra_serde::to_json_string_pretty(self)
    }

    /// Deserializes from JSON and validates prefix and index invariants.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let parsed: Self = infra_serde::from_json_str(input)?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Converts this vocabulary to a [`CheckpointValue::Map`] compatible with Stanza `.pt` layout.
    pub fn to_checkpoint_value(&self) -> CheckpointValue {
        let mut map = BTreeMap::new();
        map.insert(
            "lang".to_string(),
            CheckpointValue::String(self.lang.clone()),
        );
        map.insert("idx".to_string(), CheckpointValue::Int(0));
        map.insert("cutoff".to_string(), CheckpointValue::Int(0));
        map.insert("lower".to_string(), CheckpointValue::Bool(false));
        map.insert(
            "_id2unit".to_string(),
            CheckpointValue::List(
                self.id2unit
                    .iter()
                    .cloned()
                    .map(CheckpointValue::String)
                    .collect(),
            ),
        );
        let mut u2i = BTreeMap::new();
        for (k, &v) in &self.unit2id {
            u2i.insert(k.clone(), CheckpointValue::Int(v as i64));
        }
        map.insert("_unit2id".to_string(), CheckpointValue::Map(u2i));
        CheckpointValue::Map(map)
    }

    /// Restores a [`TokenVocab`] from a PyTorch `.pt` or canonical metadata [`CheckpointValue`].
    pub fn from_checkpoint_value(value: &CheckpointValue) -> Result<Self> {
        let map = expect_checkpoint_map("TokenVocab", value)?;
        let lang = match map.get("lang") {
            Some(CheckpointValue::String(s)) => s.clone(),
            None | Some(CheckpointValue::Null) => String::new(),
            Some(_) => {
                return Err(StanzaError::vocab("TokenVocab 'lang' must be a string"));
            }
        };
        let id2unit = extract_string_list("TokenVocab._id2unit", map.get("_id2unit"))?;
        Self::from_exact_id2unit(lang, id2unit)
    }

    fn from_exact_id2unit(lang: String, id2unit: Vec<String>) -> Result<Self> {
        if id2unit.len() < TOKEN_VOCAB_PREFIX.len()
            || id2unit[TOKEN_PAD_ID] != PAD
            || id2unit[TOKEN_UNK_ID] != UNK
        {
            return Err(StanzaError::vocab(
                "TokenVocab _id2unit must start with ['<PAD>', '<UNK>']",
            ));
        }
        let mut unit2id = BTreeMap::new();
        for (idx, unit) in id2unit.iter().enumerate() {
            if unit2id.insert(unit.clone(), idx).is_some() {
                return Err(StanzaError::vocab(format!(
                    "duplicate unit '{unit}' in TokenVocab"
                )));
            }
        }
        let lang_replaces_spaces = language_replaces_spaces(&lang);
        Ok(Self {
            lang,
            id2unit,
            unit2id,
            lang_replaces_spaces,
        })
    }

    fn validate(&self) -> Result<()> {
        let rebuilt = Self::from_exact_id2unit(self.lang.clone(), self.id2unit.clone())?;
        if rebuilt.unit2id != self.unit2id {
            return Err(StanzaError::vocab(
                "TokenVocab _unit2id does not match _id2unit",
            ));
        }
        Ok(())
    }
}

fn language_replaces_spaces(lang: &str) -> bool {
    let lower = lang.to_ascii_lowercase();
    lower.starts_with("zh") || lower.starts_with("ja") || lower.starts_with("ko")
}

/// 4-prefix Seq2Seq vocabulary matching Python Stanza's `seq2seq_constant.py` (`MWT`, `Lemma`).
///
/// Indices `0..4` are permanently reserved for `<PAD>`, `<UNK>`, `<SOS>`, and `<EOS>` so
/// embedding rows align 1:1 with upstream PyTorch `.pt` MWT and Lemma checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Seq2SeqVocab {
    lang: String,
    id2unit: Vec<String>,
    unit2id: BTreeMap<String, usize>,
}

impl Seq2SeqVocab {
    /// Creates an empty [`Seq2SeqVocab`] containing only `<PAD>`, `<UNK>`, `<SOS>`, and `<EOS>`.
    pub fn new(lang: impl Into<String>) -> Self {
        let mut id2unit = Vec::with_capacity(SEQ2SEQ_VOCAB_PREFIX.len());
        let mut unit2id = BTreeMap::new();
        for (idx, sym) in SEQ2SEQ_VOCAB_PREFIX.iter().enumerate() {
            let owned = (*sym).to_string();
            unit2id.insert(owned.clone(), idx);
            id2unit.push(owned);
        }
        Self {
            lang: lang.into(),
            id2unit,
            unit2id,
        }
    }

    /// Constructs a [`Seq2SeqVocab`] from an ordered iterator of units appended after the 4-symbol prefix.
    pub fn from_units<I, S>(units: I, lang: impl Into<String>) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut vocab = Self::new(lang);
        for raw in units {
            let unit = raw.into();
            if SEQ2SEQ_VOCAB_PREFIX.contains(&unit.as_str()) {
                continue;
            }
            vocab.add_unit(unit);
        }
        vocab
    }

    /// Inserts `unit` if not already present, returning its integer ID.
    pub fn add_unit(&mut self, unit: impl Into<String>) -> usize {
        let unit = unit.into();
        if let Some(&existing) = self.unit2id.get(&unit) {
            return existing;
        }
        let idx = self.id2unit.len();
        self.unit2id.insert(unit.clone(), idx);
        self.id2unit.push(unit);
        idx
    }

    /// Returns the language identifier.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Maps `unit` to its integer ID, returning [`SEQ2SEQ_UNK_ID`] (`1`) when absent.
    pub fn unit2id(&self, unit: &str) -> usize {
        self.unit2id.get(unit).copied().unwrap_or(SEQ2SEQ_UNK_ID)
    }

    /// Maps a character to its integer ID, returning [`SEQ2SEQ_UNK_ID`] (`1`) when absent.
    pub fn char2id(&self, ch: char) -> usize {
        let mut buf = [0u8; 4];
        self.unit2id(ch.encode_utf8(&mut buf))
    }

    /// Returns `true` if `unit` is present in the vocabulary.
    pub fn contains(&self, unit: &str) -> bool {
        self.unit2id.contains_key(unit)
    }

    /// Looks up the string unit for `id`.
    pub fn id2unit(&self, id: usize) -> Result<&str> {
        self.id2unit.get(id).map(String::as_str).ok_or_else(|| {
            StanzaError::vocab(format!(
                "seq2seq vocabulary ID {id} out of bounds (len {})",
                self.id2unit.len()
            ))
        })
    }

    /// Maps an iterator of units into IDs.
    pub fn map<I, S>(&self, units: I) -> Vec<usize>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        units
            .into_iter()
            .map(|u| self.unit2id(u.as_ref()))
            .collect()
    }

    /// Unmaps a slice of IDs into unit string references.
    pub fn unmap(&self, ids: &[usize]) -> Result<Vec<&str>> {
        ids.iter().map(|&id| self.id2unit(id)).collect()
    }

    /// Returns the total vocabulary size including the 4 prefix symbols.
    pub fn len(&self) -> usize {
        self.id2unit.len()
    }

    /// Returns `true` if the vocabulary has zero entries.
    pub fn is_empty(&self) -> bool {
        self.id2unit.is_empty()
    }

    /// Returns all units in ID order.
    pub fn units(&self) -> &[String] {
        &self.id2unit
    }

    /// Serializes to deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        infra_serde::to_json_string_pretty(self)
    }

    /// Deserializes from JSON and validates prefix and index invariants.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let parsed: Self = infra_serde::from_json_str(input)?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Converts this vocabulary to a [`CheckpointValue::Map`] compatible with Stanza `.pt` layout.
    pub fn to_checkpoint_value(&self) -> CheckpointValue {
        let mut map = BTreeMap::new();
        map.insert(
            "lang".to_string(),
            CheckpointValue::String(self.lang.clone()),
        );
        map.insert("idx".to_string(), CheckpointValue::Int(0));
        map.insert("cutoff".to_string(), CheckpointValue::Int(0));
        map.insert("lower".to_string(), CheckpointValue::Bool(false));
        map.insert(
            "_id2unit".to_string(),
            CheckpointValue::List(
                self.id2unit
                    .iter()
                    .cloned()
                    .map(CheckpointValue::String)
                    .collect(),
            ),
        );
        let mut u2i = BTreeMap::new();
        for (k, &v) in &self.unit2id {
            u2i.insert(k.clone(), CheckpointValue::Int(v as i64));
        }
        map.insert("_unit2id".to_string(), CheckpointValue::Map(u2i));
        CheckpointValue::Map(map)
    }

    /// Restores a [`Seq2SeqVocab`] from a PyTorch `.pt` or canonical metadata [`CheckpointValue`].
    pub fn from_checkpoint_value(value: &CheckpointValue) -> Result<Self> {
        let map = expect_checkpoint_map("Seq2SeqVocab", value)?;
        let lang = match map.get("lang") {
            Some(CheckpointValue::String(s)) => s.clone(),
            None | Some(CheckpointValue::Null) => String::new(),
            Some(_) => {
                return Err(StanzaError::vocab("Seq2SeqVocab 'lang' must be a string"));
            }
        };
        let id2unit = extract_string_list("Seq2SeqVocab._id2unit", map.get("_id2unit"))?;
        Self::from_exact_id2unit(lang, id2unit)
    }

    fn from_exact_id2unit(lang: String, id2unit: Vec<String>) -> Result<Self> {
        if id2unit.len() < SEQ2SEQ_VOCAB_PREFIX.len()
            || id2unit[SEQ2SEQ_PAD_ID] != PAD
            || id2unit[SEQ2SEQ_UNK_ID] != UNK
            || id2unit[SEQ2SEQ_SOS_ID] != SEQ2SEQ_SOS
            || id2unit[SEQ2SEQ_EOS_ID] != SEQ2SEQ_EOS
        {
            return Err(StanzaError::vocab(
                "Seq2SeqVocab _id2unit must start with ['<PAD>', '<UNK>', '<SOS>', '<EOS>']",
            ));
        }
        let mut unit2id = BTreeMap::new();
        for (idx, unit) in id2unit.iter().enumerate() {
            if unit2id.insert(unit.clone(), idx).is_some() {
                return Err(StanzaError::vocab(format!(
                    "duplicate unit '{unit}' in Seq2SeqVocab"
                )));
            }
        }
        Ok(Self {
            lang,
            id2unit,
            unit2id,
        })
    }

    fn validate(&self) -> Result<()> {
        let rebuilt = Self::from_exact_id2unit(self.lang.clone(), self.id2unit.clone())?;
        if rebuilt.unit2id != self.unit2id {
            return Err(StanzaError::vocab(
                "Seq2SeqVocab _unit2id does not match _id2unit",
            ));
        }
        Ok(())
    }
}

/// Inference-time vocabulary extension matching `stanza/models/common/vocab.py::DeltaVocab`.
///
/// Starts from an immutable [`Seq2SeqVocab`] and deterministically appends sorted unseen
/// characters observed in an inference batch so copy-enabled decoders can emit OOV characters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaVocab {
    orig_size: usize,
    id2unit: Vec<String>,
    unit2id: BTreeMap<String, usize>,
}

impl DeltaVocab {
    /// Builds a [`DeltaVocab`] over `base` by appending all unseen characters in `texts`
    /// in deterministic lexicographical order.
    pub fn from_texts<I, S>(base: &Seq2SeqVocab, texts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut unseen = BTreeSet::new();
        for text in texts {
            for ch in text.as_ref().chars() {
                let s = ch.to_string();
                if !base.contains(&s) {
                    unseen.insert(s);
                }
            }
        }
        let mut id2unit = base.units().to_vec();
        let mut unit2id = BTreeMap::new();
        for (idx, unit) in id2unit.iter().enumerate() {
            unit2id.insert(unit.clone(), idx);
        }
        for unit in unseen {
            let idx = id2unit.len();
            unit2id.insert(unit.clone(), idx);
            id2unit.push(unit);
        }
        Self {
            orig_size: base.len(),
            id2unit,
            unit2id,
        }
    }

    /// Returns the base vocabulary size prior to temporary OOV expansion.
    pub const fn orig_vocab_size(&self) -> usize {
        self.orig_size
    }

    /// Returns the total expanded vocabulary size.
    pub fn len(&self) -> usize {
        self.id2unit.len()
    }

    /// Returns `true` if the vocabulary has zero entries.
    pub fn is_empty(&self) -> bool {
        self.id2unit.is_empty()
    }

    /// Maps `unit` to its expanded integer ID, falling back to [`SEQ2SEQ_UNK_ID`].
    pub fn unit2id(&self, unit: &str) -> usize {
        self.unit2id.get(unit).copied().unwrap_or(SEQ2SEQ_UNK_ID)
    }

    /// Maps a character to its expanded integer ID.
    pub fn char2id(&self, ch: char) -> usize {
        let mut buf = [0u8; 4];
        self.unit2id(ch.encode_utf8(&mut buf))
    }

    /// Looks up the string unit for `id`.
    pub fn id2unit(&self, id: usize) -> Result<&str> {
        self.id2unit.get(id).map(String::as_str).ok_or_else(|| {
            StanzaError::vocab(format!(
                "delta vocabulary ID {id} out of bounds (len {})",
                self.id2unit.len()
            ))
        })
    }

    /// Unmaps a slice of IDs into string units.
    pub fn unmap(&self, ids: &[usize]) -> Result<Vec<&str>> {
        ids.iter().map(|&id| self.id2unit(id)).collect()
    }
}

/// Thin adapter wrapping a layer-2 [`Vocab`] with upstream `pos/vocab.py::WordVocab` `ignore` rules.
///
/// When `ignore` is non-empty, units listed in `ignore` map to [`EMPTY_ID`] (`2`), and
/// unmapping [`EMPTY_ID`] returns `"_"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordVocabAdapter {
    vocab: Vocab,
    ignore: BTreeSet<String>,
}

impl WordVocabAdapter {
    /// Creates a [`WordVocabAdapter`] from `vocab` and an optional list of ignored units.
    pub fn new<I, S>(vocab: Vocab, ignore: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let ignore = ignore.into_iter().map(Into::into).collect();
        Self { vocab, ignore }
    }

    /// Returns the underlying layer-2 [`Vocab`].
    pub const fn inner(&self) -> &Vocab {
        &self.vocab
    }

    /// Returns the ignored unit set.
    pub const fn ignore(&self) -> &BTreeSet<String> {
        &self.ignore
    }

    /// Maps `unit` to its vocabulary ID, routing ignored units to [`EMPTY_ID`].
    pub fn unit2id(&self, unit: &str) -> usize {
        if !self.ignore.is_empty() && self.ignore.contains(unit) {
            return EMPTY_ID;
        }
        self.vocab.unit2id(unit)
    }

    /// Maps `id` to its string unit, returning `"_"` for [`EMPTY_ID`] when `ignore` is non-empty.
    pub fn id2unit(&self, id: usize) -> Result<&str> {
        if !self.ignore.is_empty() && id == EMPTY_ID {
            return Ok("_");
        }
        self.vocab.id2unit(id)
    }

    /// Returns the vocabulary size.
    pub fn len(&self) -> usize {
        self.vocab.len()
    }

    /// Returns `true` if the vocabulary has zero entries.
    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty()
    }
}

/// Restores a layer-2 [`Vocab`] from a PyTorch `.pt` `BaseVocab.state_dict()` [`CheckpointValue`].
pub fn extract_vocab(value: &CheckpointValue) -> Result<Vocab> {
    let (vocab, _) = extract_word_vocab_with_ignore(value)?;
    Ok(vocab)
}

/// Restores a layer-2 [`Vocab`] and optional `WordVocab.ignore` entries from a [`CheckpointValue`].
pub fn extract_word_vocab_with_ignore(value: &CheckpointValue) -> Result<(Vocab, Vec<String>)> {
    let map = expect_checkpoint_map("Vocab", value)?;
    let lang = optional_string_field("Vocab.lang", map.get("lang"))?.unwrap_or_else(String::new);
    let lower = optional_bool_field("Vocab.lower", map.get("lower"))?.unwrap_or(false);
    let id2unit = extract_string_list("Vocab._id2unit", map.get("_id2unit"))?;
    validate_standard_prefix("Vocab", &id2unit)?;
    let ignore = match map.get("ignore") {
        None | Some(CheckpointValue::Null) => Vec::new(),
        Some(other) => extract_string_list("Vocab.ignore", Some(other))?,
    };
    let vocab = Vocab::from_units(id2unit.iter().skip(VOCAB_PREFIX.len()), lang, lower);
    if vocab.len() != id2unit.len() {
        return Err(StanzaError::vocab(format!(
            "Vocab reconstruction length mismatch: expected {}, got {} (check duplicate or case-conflicting entries)",
            id2unit.len(),
            vocab.len()
        )));
    }
    Ok((vocab, ignore))
}

/// Restores a layer-2 [`CharVocab`] from a PyTorch `.pt` `CharVocab.state_dict()` [`CheckpointValue`].
pub fn extract_char_vocab(value: &CheckpointValue) -> Result<CharVocab> {
    let vocab = extract_vocab(value)?;
    Ok(CharVocab::from_vocab(vocab))
}

/// Restores a layer-2 [`CompositeVocab`] from a PyTorch `.pt` `CompositeVocab.state_dict()` [`CheckpointValue`].
pub fn extract_composite_vocab(value: &CheckpointValue) -> Result<CompositeVocab> {
    let map = expect_checkpoint_map("CompositeVocab", value)?;
    let lang =
        optional_string_field("CompositeVocab.lang", map.get("lang"))?.unwrap_or_else(String::new);
    let sep =
        optional_string_field("CompositeVocab.sep", map.get("sep"))?.unwrap_or_else(String::new);
    let keyed = optional_bool_field("CompositeVocab.keyed", map.get("keyed"))?.unwrap_or(false);
    let sub_map = expect_checkpoint_map(
        "CompositeVocab._id2unit",
        map.get("_id2unit")
            .ok_or_else(|| StanzaError::vocab("CompositeVocab missing required '_id2unit' map"))?,
    )?;

    if keyed {
        let mut keyed_vocabs = BTreeMap::new();
        for (slot_key, list_val) in sub_map {
            let units = extract_string_list("CompositeVocab slot", Some(list_val))?;
            validate_standard_prefix("CompositeVocab", &units)?;
            let v = Vocab::from_units(units.iter().skip(VOCAB_PREFIX.len()), lang.clone(), false);
            if v.len() != units.len() {
                return Err(StanzaError::vocab(format!(
                    "CompositeVocab keyed slot '{slot_key}' duplicate units"
                )));
            }
            keyed_vocabs.insert(slot_key.clone(), v);
        }
        CompositeVocab::from_keyed_vocabs(lang, sep, keyed_vocabs)
    } else {
        let mut indexed: Vec<(usize, Vocab)> = Vec::with_capacity(sub_map.len());
        for (slot_key, list_val) in sub_map {
            let slot_idx = slot_key.parse::<usize>().map_err(|_| {
                StanzaError::vocab(format!(
                    "positional CompositeVocab slot key '{slot_key}' is not a valid non-negative integer"
                ))
            })?;
            let units = extract_string_list("CompositeVocab positional slot", Some(list_val))?;
            validate_standard_prefix("CompositeVocab", &units)?;
            let v = Vocab::from_units(units.iter().skip(VOCAB_PREFIX.len()), lang.clone(), false);
            if v.len() != units.len() {
                return Err(StanzaError::vocab(format!(
                    "CompositeVocab positional slot {slot_idx} contains duplicate units"
                )));
            }
            indexed.push((slot_idx, v));
        }
        indexed.sort_by_key(|(idx, _)| *idx);
        let vocabs: Vec<Vocab> = indexed.into_iter().map(|(_, v)| v).collect();
        CompositeVocab::from_positional_vocabs(lang, sep, vocabs)
    }
}

/// Restores a layer-2 [`MultiVocab`] from a PyTorch `.pt` `MultiVocab.state_dict()` [`CheckpointValue`].
///
/// Uses `_key2class` when present (`WordVocab`, `CharVocab`, `XPOSVocab`, `FeatureVocab`) and
/// infers composite vs flat vocabularies from the `_id2unit` shape when `_key2class` is absent.
pub fn extract_multi_vocab(value: &CheckpointValue) -> Result<MultiVocab> {
    let map = expect_checkpoint_map("MultiVocab", value)?;
    let key2class: BTreeMap<String, String> = match map.get("_key2class") {
        None | Some(CheckpointValue::Null) => BTreeMap::new(),
        Some(other) => {
            let raw = expect_checkpoint_map("MultiVocab._key2class", other)?;
            let mut parsed = BTreeMap::new();
            for (k, v) in raw {
                match v {
                    CheckpointValue::String(cls) => {
                        parsed.insert(k.clone(), cls.clone());
                    }
                    _ => {
                        return Err(StanzaError::vocab(format!(
                            "MultiVocab._key2class entry '{k}' must be a string"
                        )));
                    }
                }
            }
            parsed
        }
    };

    let mut multi = MultiVocab::new();
    for (name, sub_val) in map {
        if name == "_key2class" {
            continue;
        }
        let entry = if let Some(class_name) = key2class.get(name) {
            match class_name.as_str() {
                "CharVocab" => VocabEntry::Char(extract_char_vocab(sub_val)?),
                "WordVocab" | "PretrainedWordVocab" | "Vocab" | "BaseVocab" => {
                    VocabEntry::Base(extract_vocab(sub_val)?)
                }
                "XPOSVocab" | "FeatureVocab" | "CompositeVocab" => {
                    VocabEntry::Composite(extract_composite_vocab(sub_val)?)
                }
                other => {
                    return Err(StanzaError::vocab(format!(
                        "unsupported MultiVocab class '{other}' for key '{name}'"
                    )));
                }
            }
        } else {
            let sub_map = expect_checkpoint_map(name, sub_val)?;
            match sub_map.get("_id2unit") {
                Some(CheckpointValue::Map(_)) => {
                    VocabEntry::Composite(extract_composite_vocab(sub_val)?)
                }
                Some(CheckpointValue::List(_)) => {
                    if name == "char" {
                        VocabEntry::Char(extract_char_vocab(sub_val)?)
                    } else {
                        VocabEntry::Base(extract_vocab(sub_val)?)
                    }
                }
                _ => {
                    return Err(StanzaError::vocab(format!(
                        "MultiVocab entry '{name}' missing valid '_id2unit'"
                    )));
                }
            }
        };
        multi.insert(name.clone(), entry);
    }
    Ok(multi)
}

/// Converts a layer-2 [`Vocab`] into a Stanza-compatible [`CheckpointValue::Map`].
pub fn vocab_to_checkpoint_value(vocab: &Vocab, ignore: &[String]) -> CheckpointValue {
    let mut map = BTreeMap::new();
    map.insert(
        "lang".to_string(),
        CheckpointValue::String(vocab.lang().to_string()),
    );
    map.insert("idx".to_string(), CheckpointValue::Int(0));
    map.insert("cutoff".to_string(), CheckpointValue::Int(0));
    map.insert("lower".to_string(), CheckpointValue::Bool(false));
    map.insert(
        "_id2unit".to_string(),
        CheckpointValue::List(
            vocab
                .units()
                .iter()
                .cloned()
                .map(CheckpointValue::String)
                .collect(),
        ),
    );
    let mut u2i = BTreeMap::new();
    for (idx, u) in vocab.units().iter().enumerate() {
        u2i.insert(u.clone(), CheckpointValue::Int(idx as i64));
    }
    map.insert("_unit2id".to_string(), CheckpointValue::Map(u2i));
    if !ignore.is_empty() {
        map.insert(
            "ignore".to_string(),
            CheckpointValue::List(
                ignore
                    .iter()
                    .cloned()
                    .map(CheckpointValue::String)
                    .collect(),
            ),
        );
    }
    CheckpointValue::Map(map)
}

/// Converts a layer-2 [`CompositeVocab`] into a Stanza-compatible [`CheckpointValue::Map`].
pub fn composite_vocab_to_checkpoint_value(vocab: &CompositeVocab) -> CheckpointValue {
    let mut map = BTreeMap::new();
    map.insert(
        "lang".to_string(),
        CheckpointValue::String(vocab.lang().to_string()),
    );
    map.insert(
        "sep".to_string(),
        CheckpointValue::String(vocab.sep().to_string()),
    );
    let keys = vocab.keys();
    let is_keyed = !keys.is_empty();
    map.insert("keyed".to_string(), CheckpointValue::Bool(is_keyed));
    let mut id2unit = BTreeMap::new();
    if is_keyed {
        for key in keys {
            if let Some(sub) = vocab.get_vocab(key) {
                id2unit.insert(
                    key.to_string(),
                    CheckpointValue::List(
                        sub.units()
                            .iter()
                            .cloned()
                            .map(CheckpointValue::String)
                            .collect(),
                    ),
                );
            }
        }
    } else {
        for slot in 0..vocab.len() {
            if let Some(sub) = vocab.get_positional_vocab(slot) {
                id2unit.insert(
                    slot.to_string(),
                    CheckpointValue::List(
                        sub.units()
                            .iter()
                            .cloned()
                            .map(CheckpointValue::String)
                            .collect(),
                    ),
                );
            }
        }
    }
    map.insert("_id2unit".to_string(), CheckpointValue::Map(id2unit));
    CheckpointValue::Map(map)
}

/// Converts a layer-2 [`MultiVocab`] into a Stanza-compatible [`CheckpointValue::Map`] with `_key2class`.
pub fn multi_vocab_to_checkpoint_value(multi: &MultiVocab) -> CheckpointValue {
    let mut map = BTreeMap::new();
    let mut key2class = BTreeMap::new();
    for (name, entry) in multi.iter() {
        match entry {
            VocabEntry::Base(v) => {
                map.insert(name.to_string(), vocab_to_checkpoint_value(v, &[]));
                key2class.insert(
                    name.to_string(),
                    CheckpointValue::String("WordVocab".to_string()),
                );
            }
            VocabEntry::Char(c) => {
                let mut inner = BTreeMap::new();
                let mut units = Vec::with_capacity(c.len());
                for idx in 0..c.len() {
                    if let Ok(u) = c.id2unit(idx) {
                        units.push(CheckpointValue::String(u.to_string()));
                    }
                }
                inner.insert("_id2unit".to_string(), CheckpointValue::List(units));
                map.insert(name.to_string(), CheckpointValue::Map(inner));
                key2class.insert(
                    name.to_string(),
                    CheckpointValue::String("CharVocab".to_string()),
                );
            }
            VocabEntry::Composite(comp) => {
                map.insert(name.to_string(), composite_vocab_to_checkpoint_value(comp));
                let cls = if comp.keys().is_empty() {
                    "XPOSVocab"
                } else {
                    "FeatureVocab"
                };
                key2class.insert(name.to_string(), CheckpointValue::String(cls.to_string()));
            }
            _ => {}
        }
    }
    map.insert("_key2class".to_string(), CheckpointValue::Map(key2class));
    CheckpointValue::Map(map)
}

fn expect_checkpoint_map<'a>(
    context: &str,
    value: &'a CheckpointValue,
) -> Result<&'a BTreeMap<String, CheckpointValue>> {
    match value {
        CheckpointValue::Map(map) => Ok(map),
        other => Err(StanzaError::vocab(format!(
            "{context} expected map, got {}",
            checkpoint_value_kind(other)
        ))),
    }
}

fn optional_string_field(context: &str, value: Option<&CheckpointValue>) -> Result<Option<String>> {
    match value {
        None | Some(CheckpointValue::Null) => Ok(None),
        Some(CheckpointValue::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(StanzaError::vocab(format!(
            "{context} expected string, got {}",
            checkpoint_value_kind(other)
        ))),
    }
}

fn optional_bool_field(context: &str, value: Option<&CheckpointValue>) -> Result<Option<bool>> {
    match value {
        None | Some(CheckpointValue::Null) => Ok(None),
        Some(CheckpointValue::Bool(b)) => Ok(Some(*b)),
        Some(other) => Err(StanzaError::vocab(format!(
            "{context} expected bool, got {}",
            checkpoint_value_kind(other)
        ))),
    }
}

fn extract_string_list(context: &str, value: Option<&CheckpointValue>) -> Result<Vec<String>> {
    let Some(val) = value else {
        return Err(StanzaError::vocab(format!(
            "{context} missing required string list"
        )));
    };
    let CheckpointValue::List(items) = val else {
        return Err(StanzaError::vocab(format!(
            "{context} expected list, got {}",
            checkpoint_value_kind(val)
        )));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            CheckpointValue::String(s) => out.push(s.clone()),
            other => {
                return Err(StanzaError::vocab(format!(
                    "{context} item expected string, got {}",
                    checkpoint_value_kind(other)
                )));
            }
        }
    }
    Ok(out)
}

fn validate_standard_prefix(context: &str, id2unit: &[String]) -> Result<()> {
    if id2unit.len() < VOCAB_PREFIX.len() {
        return Err(StanzaError::vocab(format!(
            "{context} _id2unit length {} is shorter than standard 4-symbol prefix",
            id2unit.len()
        )));
    }
    for (idx, expected) in VOCAB_PREFIX.iter().enumerate() {
        if id2unit[idx] != *expected {
            return Err(StanzaError::vocab(format!(
                "{context} _id2unit[{idx}] expected '{expected}', got '{}'",
                id2unit[idx]
            )));
        }
    }
    Ok(())
}

/// Saves a task model's parameters, hyperparameter config, extras, and optional [`MultiVocab`]
/// into a canonical layer-5 `safetensors` bundle directory.
pub fn save_model_bundle(
    dir: impl AsRef<Path>,
    model_kind: &str,
    store: &ParamStore,
    config: BTreeMap<String, CheckpointValue>,
    extras: BTreeMap<String, CheckpointValue>,
    vocab: Option<MultiVocab>,
) -> Result<()> {
    let mut metadata = CheckpointMetadata::new().with_model_kind(model_kind);
    metadata.config = config;
    metadata.extras = extras;

    let mut checkpoint =
        Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(metadata);
    let exported = store.export_tensors()?;
    for (name, tensor) in exported {
        checkpoint.insert_tensor(name, tensor);
    }
    if let Some(v) = vocab {
        checkpoint = checkpoint.with_vocab(v);
    }
    save_checkpoint(dir, &checkpoint)
}

/// Loads a model checkpoint from any supported format (`safetensors` file/bundle, PyTorch ZIP `.pt`,
/// or PyTorch legacy sequential `.pt`) onto `device`.
pub fn load_model_bundle(
    path: impl AsRef<Path>,
    device: &ComputeDevice,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    let opts = options.clone().with_device(device.clone());
    load_checkpoint(path, &opts)
}

/// Deterministically sorts `items` by descending length (breaking ties by ascending original index).
///
/// Returns `(sorted_items, orig_indices)` where `orig_indices[new_pos]` is the original index
/// of `sorted_items[new_pos]`, suitable for passing to [`unsort_vec`].
pub fn sort_by_length_desc<T, F>(items: Vec<T>, mut len_fn: F) -> (Vec<T>, Vec<usize>)
where
    F: FnMut(&T) -> usize,
{
    let mut indexed: Vec<(usize, usize, T)> = items
        .into_iter()
        .enumerate()
        .map(|(idx, item)| {
            let len = len_fn(&item);
            (idx, len, item)
        })
        .collect();
    indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut sorted = Vec::with_capacity(indexed.len());
    let mut orig_indices = Vec::with_capacity(indexed.len());
    for (idx, _, item) in indexed {
        orig_indices.push(idx);
        sorted.push(item);
    }
    (sorted, orig_indices)
}

/// Restores `items` into their original order using `orig_indices` returned by [`sort_by_length_desc`].
///
/// Validates that `orig_indices` is a valid permutation of `0..items.len()`, returning
/// [`StanzaError::Model`] (`E406`) on length mismatch, out-of-bounds index, or duplicate index.
pub fn unsort_vec<T>(items: Vec<T>, orig_indices: &[usize]) -> Result<Vec<T>> {
    if items.len() != orig_indices.len() {
        return Err(StanzaError::model(
            "common",
            format!(
                "unsort_vec length mismatch: {} items vs {} original indices",
                items.len(),
                orig_indices.len()
            ),
        ));
    }
    let n = items.len();
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for (item, &orig_idx) in items.into_iter().zip(orig_indices.iter()) {
        let Some(slot) = slots.get_mut(orig_idx) else {
            return Err(StanzaError::model(
                "common",
                format!("unsort_vec index {orig_idx} out of bounds for len {n}"),
            ));
        };
        if slot.is_some() {
            return Err(StanzaError::model(
                "common",
                format!("unsort_vec duplicate original index {orig_idx}"),
            ));
        }
        *slot = Some(item);
    }
    let mut out = Vec::with_capacity(n);
    for (idx, slot) in slots.into_iter().enumerate() {
        let Some(value) = slot else {
            return Err(StanzaError::model(
                "common",
                format!("unsort_vec missing item for original index {idx}"),
            ));
        };
        out.push(value);
    }
    Ok(out)
}

/// Groups item indices `0..lengths.len()` into batches respecting both `max_batch_size` and
/// `max_tokens` (0 disables the token budget).
///
/// Any single item longer than `max_tokens` is placed into its own singleton batch so no item is
/// dropped, matching Python Stanza's `LengthLimitedBatchSampler`.
pub fn chunk_by_max_tokens(
    lengths: &[usize],
    max_batch_size: usize,
    max_tokens: usize,
) -> Result<Vec<Vec<usize>>> {
    if max_batch_size == 0 {
        return Err(StanzaError::model(
            "common",
            "chunk_by_max_tokens max_batch_size must be positive",
        ));
    }
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_tokens = 0usize;

    for (idx, &len) in lengths.iter().enumerate() {
        if max_tokens > 0 && len > max_tokens {
            if !current.is_empty() {
                batches.push(std::mem::take(&mut current));
                current_tokens = 0;
            }
            batches.push(vec![idx]);
            continue;
        }
        let exceeds_count = current.len() >= max_batch_size;
        let exceeds_tokens = max_tokens > 0
            && !current.is_empty()
            && current_tokens.saturating_add(len) > max_tokens;
        if exceeds_count || exceeds_tokens {
            batches.push(std::mem::take(&mut current));
            current_tokens = 0;
        }
        current.push(idx);
        current_tokens = current_tokens.saturating_add(len);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    Ok(batches)
}

/// Computes numerically stable elementwise `log(sigmoid(x)) = -softplus(-x)` while preserving autograd.
pub fn log_sigmoid(x: &Tensor) -> Result<Tensor> {
    // log(sigmoid(x)) = -log(1 + exp(-x)) = min(x, 0) - log(1 + exp(-|x|))
    let zeros = x.zeros_like()?;
    let min_x_zero = x.minimum(&zeros)?;
    let neg_abs = x.abs()?.neg()?;
    let one_plus = neg_abs.exp()?.affine(1.0, 1.0)?;
    min_x_zero.sub(&one_plus.log()?)
}

/// Computes differentiable mean negative log-likelihood loss over `[N, C]` log-probabilities
/// and `[N]` signed integer targets, ignoring entries equal to `ignore_index`.
///
/// Returns a differentiable scalar `0.0` tensor when all entries are ignored.
pub fn nll_loss_with_ignore(
    log_probs: &Tensor,
    targets: &[i64],
    ignore_index: i64,
) -> Result<Tensor> {
    let (sum_loss, valid_count) = nll_loss_with_ignore_sum(log_probs, targets, ignore_index)?;
    if valid_count == 0 {
        return Ok(sum_loss);
    }
    sum_loss.affine(1.0 / (valid_count as f64), 0.0)
}

/// Computes differentiable sum negative log-likelihood loss and valid token count over `[N, C]`
/// log-probabilities and `[N]` signed targets, ignoring entries equal to `ignore_index`.
pub fn nll_loss_with_ignore_sum(
    log_probs: &Tensor,
    targets: &[i64],
    ignore_index: i64,
) -> Result<(Tensor, usize)> {
    let dims = log_probs.dims();
    if dims.len() != 2 {
        return Err(StanzaError::model(
            "common",
            format!(
                "nll_loss_with_ignore expects 2D [N, C] log_probs, got {}",
                log_probs.shape()
            ),
        ));
    }
    let (n, c) = (dims[0], dims[1]);
    if targets.len() != n {
        return Err(StanzaError::model(
            "common",
            format!(
                "nll_loss_with_ignore target count {} does not match N={n}",
                targets.len()
            ),
        ));
    }
    if c == 0 {
        return Err(StanzaError::model(
            "common",
            "nll_loss_with_ignore requires at least 1 class",
        ));
    }

    let mut valid_rows = Vec::new();
    let mut valid_classes = Vec::new();
    for (row, &tgt) in targets.iter().enumerate() {
        if tgt == ignore_index {
            continue;
        }
        let class_idx = usize::try_from(tgt).map_err(|_| {
            StanzaError::model(
                "common",
                format!("negative target class {tgt} is not equal to ignore_index {ignore_index}"),
            )
        })?;
        if class_idx >= c {
            return Err(StanzaError::model(
                "common",
                format!("target class {class_idx} out of bounds for num_classes {c}"),
            ));
        }
        valid_rows.push(row as u32);
        valid_classes.push(class_idx as u32);
    }

    let device = log_probs.device();
    if valid_rows.is_empty() {
        // Keep a trivial zero connected to the device without NaN.
        let zero = Tensor::scalar_f32(0.0, &device)?;
        return Ok((zero, 0));
    }

    let valid_count = valid_rows.len();
    let row_idx = Tensor::from_slice_u32(&valid_rows, [valid_count], &device)?;
    let selected_rows = log_probs.index_select(&row_idx, 0)?; // [V, C]
    let class_idx = Tensor::from_slice_u32(&valid_classes, [valid_count, 1], &device)?;
    let gathered = selected_rows.gather(&class_idx, 1)?; // [V, 1]
    let sum_loss = gathered.neg()?.sum_all()?;
    Ok((sum_loss, valid_count))
}

/// Computes differentiable mean cross-entropy loss over `[N, C]` unnormalized logits and
/// `[N]` signed targets, ignoring entries equal to `ignore_index`.
pub fn cross_entropy_with_ignore(
    logits: &Tensor,
    targets: &[i64],
    ignore_index: i64,
) -> Result<Tensor> {
    let log_probs = logits.log_softmax(1)?;
    nll_loss_with_ignore(&log_probs, targets, ignore_index)
}

/// Computes differentiable sum cross-entropy loss and valid count over `[N, C]` logits.
pub fn cross_entropy_with_ignore_sum(
    logits: &Tensor,
    targets: &[i64],
    ignore_index: i64,
) -> Result<(Tensor, usize)> {
    let log_probs = logits.log_softmax(1)?;
    nll_loss_with_ignore_sum(&log_probs, targets, ignore_index)
}

/// Creates a 1-D `U32` index tensor from `usize` slice after checking bounds against `u32::MAX`.
pub(crate) fn usize_slice_to_u32_tensor(
    values: &[usize],
    shape: impl Into<stanza_resf_nn::Shape>,
    device: &ComputeDevice,
) -> Result<Tensor> {
    let mut converted = Vec::with_capacity(values.len());
    for &v in values {
        let u = u32::try_from(v).map_err(|_| {
            StanzaError::model("common", format!("index value {v} exceeds u32::MAX"))
        })?;
        converted.push(u);
    }
    Tensor::from_slice_u32(&converted, shape, device)
}

/// Creates a default F32 [`ParamStore`] on `device`.
pub(crate) fn new_param_store(device: &ComputeDevice) -> ParamStore {
    ParamStore::new(device.clone(), DType::F32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_common_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn common_types_are_send_and_sync() {
        assert_send_sync::<TokenVocab>();
        assert_send_sync::<Seq2SeqVocab>();
        assert_send_sync::<DeltaVocab>();
        assert_send_sync::<WordVocabAdapter>();
    }

    #[test]
    fn config_reader_validates_required_keys_and_types() {
        let mut cfg = BTreeMap::new();
        cfg.insert("hidden_dim".to_string(), CheckpointValue::Int(64));
        cfg.insert("negative".to_string(), CheckpointValue::Int(-3));
        cfg.insert("dropout".to_string(), CheckpointValue::Float(0.25));
        cfg.insert("use_mwt".to_string(), CheckpointValue::Bool(true));
        cfg.insert(
            "lang".to_string(),
            CheckpointValue::String("en".to_string()),
        );
        cfg.insert(
            "feats".to_string(),
            CheckpointValue::String("space_before, capitalized".to_string()),
        );

        let reader = ConfigReader::new("tokenize", &cfg);
        assert_eq!(reader.required_usize("hidden_dim").unwrap(), 64);
        assert_eq!(reader.required_f64("dropout").unwrap(), 0.25);
        assert!(reader.required_bool("use_mwt").unwrap());
        assert_eq!(reader.required_str("lang").unwrap(), "en");
        assert_eq!(
            reader.optional_string_list("feats").unwrap().unwrap(),
            vec!["space_before".to_string(), "capitalized".to_string()]
        );

        assert_eq!(reader.required_usize("missing").unwrap_err().code(), "E406");
        assert_eq!(
            reader.required_usize("negative").unwrap_err().code(),
            "E406"
        );
        assert_eq!(
            reader.required_bool("hidden_dim").unwrap_err().code(),
            "E406"
        );
    }

    #[test]
    fn token_vocab_and_seq2seq_vocab_preserve_exact_prefix_ids() {
        let tv = TokenVocab::from_units(["a", "b", " "], "zh-hans");
        assert_eq!(tv.unit2id(PAD), TOKEN_PAD_ID);
        assert_eq!(tv.unit2id(UNK), TOKEN_UNK_ID);
        assert_eq!(tv.unit2id("a"), 2);
        assert_eq!(tv.unit2id("b"), 3);
        assert!(tv.lang_replaces_spaces());
        assert_eq!(tv.normalize_token("  a b "), "ab");

        let tv_json = tv.to_json_string_pretty().unwrap();
        assert_eq!(TokenVocab::from_json_str(&tv_json).unwrap(), tv);
        assert_eq!(
            TokenVocab::from_checkpoint_value(&tv.to_checkpoint_value()).unwrap(),
            tv
        );

        let sv = Seq2SeqVocab::from_units(["a", "b"], "en");
        assert_eq!(sv.unit2id(PAD), SEQ2SEQ_PAD_ID);
        assert_eq!(sv.unit2id(UNK), SEQ2SEQ_UNK_ID);
        assert_eq!(sv.unit2id(SEQ2SEQ_SOS), SEQ2SEQ_SOS_ID);
        assert_eq!(sv.unit2id(SEQ2SEQ_EOS), SEQ2SEQ_EOS_ID);
        assert_eq!(sv.unit2id("a"), 4);

        let delta = DeltaVocab::from_texts(&sv, ["ãb", "ç"]);
        assert_eq!(delta.orig_vocab_size(), sv.len());
        assert_eq!(delta.len(), sv.len() + 2);
        assert_eq!(delta.unit2id("ã"), sv.len());
        assert_eq!(delta.unit2id("ç"), sv.len() + 1);
    }

    #[test]
    fn extract_multi_vocab_and_word_ignore_adapter_roundtrip() {
        let word = Vocab::from_units(["the", "cat"], "en", false);
        let upos = Vocab::from_units(["DET", "NOUN"], "en", false);
        let feats = CompositeVocab::build_keyed(["Number=Sing|Case=Nom"], "en", "|").unwrap();
        let xpos = CompositeVocab::build_positional(["N-S", "V-P"], "en", "-");

        let mut multi = MultiVocab::new();
        multi.insert("word", VocabEntry::Base(word.clone()));
        multi.insert("upos", VocabEntry::Base(upos));
        multi.insert("feats", VocabEntry::Composite(feats));
        multi.insert("xpos", VocabEntry::Composite(xpos));
        multi.insert(
            "char",
            VocabEntry::Char(CharVocab::build_from_texts(["cat"], "en", 0, false)),
        );

        let ckpt_val = multi_vocab_to_checkpoint_value(&multi);
        let restored = extract_multi_vocab(&ckpt_val).unwrap();
        assert_eq!(restored.len(), multi.len());
        assert!(matches!(
            restored.get("feats"),
            Some(VocabEntry::Composite(_))
        ));
        assert!(matches!(
            restored.get("xpos"),
            Some(VocabEntry::Composite(_))
        ));
        assert!(matches!(restored.get("char"), Some(VocabEntry::Char(_))));

        let adapter = WordVocabAdapter::new(word, ["_"]);
        assert_eq!(adapter.unit2id("_"), EMPTY_ID);
        assert_eq!(adapter.id2unit(EMPTY_ID).unwrap(), "_");
    }

    #[test]
    fn batching_sort_unsort_and_token_chunking_are_deterministic() {
        let items = vec!["a", "bbb", "cc", "ddd"];
        let (sorted, orig_idx) = sort_by_length_desc(items.clone(), |s| s.len());
        assert_eq!(sorted, vec!["bbb", "ddd", "cc", "a"]);
        assert_eq!(orig_idx, vec![1, 3, 2, 0]);
        assert_eq!(unsort_vec(sorted, &orig_idx).unwrap(), items);

        let chunks = chunk_by_max_tokens(&[3, 4, 12, 2, 2], 2, 10).unwrap();
        assert_eq!(chunks, vec![vec![0, 1], vec![2], vec![3, 4]]);
    }

    #[test]
    fn bundle_save_load_and_ignored_loss_backward_work() {
        let device = ComputeDevice::cpu();
        let store = new_param_store(&device);
        let w = Tensor::from_slice_f32(&[0.5, -0.25, 0.75, 0.1], [2, 2], &device).unwrap();
        store.insert_tensor("w", w, true).unwrap();

        let dir = temp_dir("bundle");
        let mut cfg = BTreeMap::new();
        cfg.insert("hidden_dim".to_string(), CheckpointValue::Int(2));
        save_model_bundle(&dir, "test_model", &store, cfg, BTreeMap::new(), None).unwrap();

        let loaded = load_model_bundle(&dir, &device, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(loaded.metadata.model_kind.as_deref(), Some("test_model"));
        assert!(loaded.get_tensor("w").is_some());
        let _ = std::fs::remove_dir_all(&dir);

        let logits_param = store.get("w").unwrap().unwrap();
        let loss = cross_entropy_with_ignore(&logits_param.as_tensor(), &[1, -1], -1).unwrap();
        let grads = loss.backward().unwrap();
        let grad_w = grads.get(&logits_param.as_tensor()).unwrap();
        assert!(grad_w.is_all_finite().unwrap());
    }

    #[test]
    fn extract_multi_vocab_accepts_pretrained_word_vocab() {
        // DD:DQ-252 — Offline synthetic regression test for D-4 (PretrainedWordVocab in MultiVocab).
        let base_vocab = Vocab::from_units(["hello", "world"], "en", false);
        let mut mv = MultiVocab::new();
        mv.insert("word", VocabEntry::Base(base_vocab));
        let mut raw = multi_vocab_to_checkpoint_value(&mv);
        if let CheckpointValue::Map(top) = &mut raw
            && let Some(CheckpointValue::Map(k2c)) = top.get_mut("_key2class")
        {
            k2c.insert(
                "word".to_string(),
                CheckpointValue::String("PretrainedWordVocab".to_string()),
            );
        }
        let parsed = extract_multi_vocab(&raw).expect("PretrainedWordVocab must be accepted");
        let Some(VocabEntry::Base(word_entry)) = parsed.get("word") else {
            panic!("expected VocabEntry::Base for 'word'");
        };
        assert_eq!(word_entry.unit2id("hello"), 4);
        assert_eq!(word_entry.unit2id("world"), 5);
    }
}

#[cfg(test)]
pub(crate) mod pt_test_helpers {
    use std::collections::BTreeMap;
    use std::path::Path;

    use stanza_resf_nn::{CheckpointValue, ComputeDevice, DType, Tensor};

    fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
        let bytes = s.as_bytes();
        buf.push(b'X');
        buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(bytes);
    }

    fn push_short_binbytes(buf: &mut Vec<u8>, data: &[u8]) {
        buf.push(b'B');
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(data);
    }

    fn push_int(buf: &mut Vec<u8>, val: i64) {
        if (0..=255).contains(&val) {
            buf.push(b'K');
            buf.push(val as u8);
        } else if (i32::MIN as i64..=i32::MAX as i64).contains(&val) {
            buf.push(b'J');
            buf.extend_from_slice(&(val as i32).to_le_bytes());
        } else {
            buf.push(0x8a);
            let le = val.to_le_bytes();
            buf.push(8);
            buf.extend_from_slice(&le);
        }
    }

    fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
        buf.push(b'c');
        buf.extend_from_slice(module.as_bytes());
        buf.push(b'\n');
        buf.extend_from_slice(name.as_bytes());
        buf.push(b'\n');
    }

    fn push_checkpoint_value(buf: &mut Vec<u8>, val: &CheckpointValue) {
        match val {
            CheckpointValue::Null => buf.push(b'N'),
            CheckpointValue::Bool(true) => buf.push(0x88),
            CheckpointValue::Bool(false) => buf.push(0x89),
            CheckpointValue::Int(i) => push_int(buf, *i),
            CheckpointValue::Float(f) => {
                buf.push(b'G');
                buf.extend_from_slice(&f.to_be_bytes());
            }
            CheckpointValue::String(s) => push_binunicode(buf, s),
            CheckpointValue::Bytes(b) => push_short_binbytes(buf, b),
            CheckpointValue::List(items) => {
                buf.push(b']');
                buf.push(b'(');
                for item in items {
                    push_checkpoint_value(buf, item);
                }
                buf.push(b'e');
            }
            CheckpointValue::Map(map) => {
                buf.push(b'}');
                buf.push(b'(');
                for (k, v) in map {
                    push_binunicode(buf, k);
                    push_checkpoint_value(buf, v);
                }
                buf.push(b'u');
            }
            _ => buf.push(b'N'),
        }
    }

    fn push_tensor_entry(
        buf: &mut Vec<u8>,
        storage_key: &str,
        tensor: &Tensor,
        storages: &mut Vec<(String, Vec<f32>)>,
    ) {
        let cpu_f32 = tensor
            .to_device(&ComputeDevice::cpu())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let dims = cpu_f32.dims().to_vec();
        let vals = cpu_f32.to_vec_f32().unwrap();
        let numel = vals.len();
        let mut strides = vec![1usize; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }

        push_global(buf, "torch._utils", "_rebuild_tensor_v2");
        buf.push(b'(');
        buf.push(b'(');
        push_binunicode(buf, "storage");
        push_global(buf, "torch", "FloatStorage");
        push_binunicode(buf, storage_key);
        push_binunicode(buf, "cpu");
        push_int(buf, numel as i64);
        buf.push(b't');
        buf.push(b'Q');
        push_int(buf, 0);
        buf.push(b'(');
        for &d in &dims {
            push_int(buf, d as i64);
        }
        buf.push(b't');
        buf.push(b'(');
        for &st in &strides {
            push_int(buf, st as i64);
        }
        buf.push(b't');
        buf.push(0x89);
        push_global(buf, "collections", "OrderedDict");
        buf.push(b')');
        buf.push(b'R');
        buf.push(b't');
        buf.push(b'R');

        storages.push((storage_key.to_string(), vals));
    }

    fn build_pt_pickle(
        weight_key: &str,
        tensors: &BTreeMap<String, Tensor>,
        top_entries: &BTreeMap<String, CheckpointValue>,
    ) -> (Vec<u8>, Vec<(String, Vec<f32>)>) {
        let mut pkl = Vec::new();
        let mut storages = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);

        push_binunicode(&mut pkl, weight_key);
        pkl.extend_from_slice(b"}(");
        for (next_storage, (name, tensor)) in tensors.iter().enumerate() {
            push_binunicode(&mut pkl, name);
            let key = next_storage.to_string();
            push_tensor_entry(&mut pkl, &key, tensor, &mut storages);
        }
        pkl.push(b'u');

        for (k, v) in top_entries {
            push_binunicode(&mut pkl, k);
            push_checkpoint_value(&mut pkl, v);
        }

        pkl.push(b'u');
        pkl.push(b'.');
        (pkl, storages)
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn write_store_zip(path: &Path, entries: &[(&str, &[u8])]) {
        let mut out = Vec::new();
        let mut central_dir = Vec::new();
        for &(name, data) in entries {
            let local_offset = out.len() as u32;
            let crc = crc32_ieee(data);
            let size = data.len() as u32;
            let name_bytes = name.as_bytes();
            let name_len = name_bytes.len() as u16;

            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central_dir.extend_from_slice(&20u16.to_le_bytes());
            central_dir.extend_from_slice(&20u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&crc.to_le_bytes());
            central_dir.extend_from_slice(&size.to_le_bytes());
            central_dir.extend_from_slice(&size.to_le_bytes());
            central_dir.extend_from_slice(&name_len.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u32.to_le_bytes());
            central_dir.extend_from_slice(&local_offset.to_le_bytes());
            central_dir.extend_from_slice(name_bytes);
        }
        let cd_offset = out.len() as u32;
        let cd_size = central_dir.len() as u32;
        let count = entries.len() as u16;
        out.extend_from_slice(&central_dir);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        std::fs::write(path, out).unwrap();
    }

    pub(crate) fn write_zip_pt(
        path: &Path,
        weight_key: &str,
        tensors: &BTreeMap<String, Tensor>,
        top_entries: &BTreeMap<String, CheckpointValue>,
    ) {
        let (pkl, storages) = build_pt_pickle(weight_key, tensors, top_entries);
        let mut storage_bytes: Vec<(String, Vec<u8>)> = Vec::with_capacity(storages.len());
        for (key, vals) in storages {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            storage_bytes.push((format!("archive/data/{key}"), raw));
        }
        let mut entries: Vec<(&str, &[u8])> = Vec::with_capacity(storage_bytes.len() + 2);
        entries.push(("archive/data.pkl", &pkl));
        entries.push(("archive/version", b"3\n"));
        for (name, bytes) in &storage_bytes {
            entries.push((name.as_str(), bytes.as_slice()));
        }
        write_store_zip(path, &entries);
    }

    pub(crate) fn write_legacy_pt(
        path: &Path,
        weight_key: &str,
        tensors: &BTreeMap<String, Tensor>,
        top_entries: &BTreeMap<String, CheckpointValue>,
    ) {
        let (root_pkl, storages) = build_pt_pickle(weight_key, tensors, top_entries);
        let mut stream = Vec::new();
        stream.extend_from_slice(&[0x80, 0x02, 0x8a, 10]);
        stream.extend_from_slice(&[0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19]);
        stream.push(b'.');
        stream.extend_from_slice(&[0x80, 0x02, b'M']);
        stream.extend_from_slice(&1001u16.to_le_bytes());
        stream.push(b'.');
        stream.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
        push_binunicode(&mut stream, "little_endian");
        stream.push(0x88);
        stream.extend_from_slice(b"u.");
        stream.extend_from_slice(&root_pkl);
        stream.extend_from_slice(&[0x80, 0x02, b']', b'(']);
        for (key, _) in &storages {
            push_binunicode(&mut stream, key);
        }
        stream.extend_from_slice(b"e.");
        for (_, vals) in storages {
            stream.extend_from_slice(&(vals.len() as i64).to_le_bytes());
            for v in vals {
                stream.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, stream).unwrap();
    }
}
