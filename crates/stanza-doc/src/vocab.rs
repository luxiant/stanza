//! Deterministic vocabulary hierarchy and JSON persistence for Rust Stanza.
//!
//! Replaces Python Stanza's `BaseVocab` inheritance tree and pickle-based
//! `state_dict` persistence with `Send + Sync` composition (`Vocab`,
//! `CharVocab`, `CompositeVocab`, `VocabEntry`, `MultiVocab`) and an open,
//! versioned, deterministic JSON format.

// DD:DQ-15 — Routes JSON serialization through layer-1 stanza_resf_infra::serde helpers.
// DD:DQ-21 — Maintains Send + Sync value semantics without external concrete types in public APIs.
// DD:DQ-36 — Implements deterministic BTreeMap/Vec Vocab with standard PAD/UNK/EMPTY/ROOT constants.
// DD:DQ-37 — Replaces BaseVocab inheritance with composition (CharVocab, CompositeVocab, VocabEntry, MultiVocab).
// DD:DQ-38 — Uses versioned, kind-tagged deterministic JSON with E104 integrity validation instead of Pickle.
// DD:DQ-44 — Fixes PAD/UNK/EMPTY/ROOT IDs 0..4, ascending tie-breaking, and Vec<Vocab> positional slots in CompositeVocab.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::serde as infra_serde;
use stanza_resf_infra::{Result, StanzaError};

/// Padding special token string (`ID = 0`).
pub const PAD: &str = "<PAD>";
/// Fixed vocabulary ID for [`PAD`].
pub const PAD_ID: usize = 0;

/// Unknown / out-of-vocabulary special token string (`ID = 1`).
pub const UNK: &str = "<UNK>";
/// Fixed vocabulary ID for [`UNK`].
pub const UNK_ID: usize = 1;

/// Empty / absent slot special token string (`ID = 2`).
pub const EMPTY: &str = "<EMPTY>";
/// Fixed vocabulary ID for [`EMPTY`].
pub const EMPTY_ID: usize = 2;

/// Root special token string (`ID = 3`).
pub const ROOT: &str = "<ROOT>";
/// Fixed vocabulary ID for [`ROOT`].
pub const ROOT_ID: usize = 3;

/// Standard four-entry special-symbol prefix placed at indices `0..4` of every [`Vocab`].
pub const VOCAB_PREFIX: [&str; 4] = [PAD, UNK, EMPTY, ROOT];

/// Number of fixed special-symbol prefix entries (`4`).
pub const VOCAB_PREFIX_SIZE: usize = VOCAB_PREFIX.len();

/// Schema version tag written to all serialized vocabulary JSON payloads.
pub const VOCAB_SCHEMA_VERSION: u32 = 1;

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to Vocab.
/// Deterministic bidirectional mapping between string units and dense integer IDs.
///
/// Indices `0..4` are permanently reserved for [`VOCAB_PREFIX`]
/// (`<PAD>`, `<UNK>`, `<EMPTY>`, `<ROOT>`).
///
/// # Thread Safety
///
/// `Vocab` is an immutable-when-shared, `Send + Sync` value type backed by `BTreeMap` and `Vec`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Corresponds to `stanza.models.common.vocab.BaseVocab`, guaranteeing deterministic insertion
/// and serialization order across platforms and runs.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::{Vocab, vocab::UNK_ID};
///
/// let vocab = Vocab::from_units(["Cat", "Dog"], "en", true);
/// assert!(vocab.contains("cat"));
/// assert_eq!(vocab.unit2id("unknown"), UNK_ID);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocab {
    lang: String,
    cutoff: usize,
    lower: bool,
    id2unit: Vec<String>,
    unit2id: BTreeMap<String, usize>,
}

impl Vocab {
    /// Creates an empty [`Vocab`] initialized with [`VOCAB_PREFIX`].
    pub fn new(lang: impl Into<String>, cutoff: usize, lower: bool) -> Self {
        let mut id2unit = Vec::with_capacity(VOCAB_PREFIX_SIZE);
        let mut unit2id = BTreeMap::new();
        for (idx, symbol) in VOCAB_PREFIX.iter().enumerate() {
            let owned = (*symbol).to_string();
            unit2id.insert(owned.clone(), idx);
            id2unit.push(owned);
        }
        Self {
            lang: lang.into(),
            cutoff,
            lower,
            id2unit,
            unit2id,
        }
    }

    /// Constructs a [`Vocab`] from an ordered sequence of units appended after [`VOCAB_PREFIX`].
    ///
    /// Units are normalized according to `lower`; duplicate units and already-registered
    /// prefix symbols are skipped while preserving first-seen order.
    pub fn from_units<I, S>(units: I, lang: impl Into<String>, lower: bool) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut vocab = Self::new(lang, 0, lower);
        for raw in units {
            let owned = raw.into();
            if VOCAB_PREFIX.contains(&owned.as_str()) {
                continue;
            }
            let normalized = vocab.normalize_unit(&owned);
            if !vocab.unit2id.contains_key(&normalized) {
                let next_id = vocab.id2unit.len();
                vocab.unit2id.insert(normalized.clone(), next_id);
                vocab.id2unit.push(normalized);
            }
        }
        vocab
    }

    /// Builds a deterministic [`Vocab`] from `(unit, count)` pairs.
    ///
    /// Counts for units that normalize to the same string are summed. Entries with
    /// total count `< cutoff` are dropped. Remaining entries are ordered by frequency
    /// descending, breaking ties lexicographically ascending by unit string.
    pub fn build_from_counts<I, S>(
        counts: I,
        lang: impl Into<String>,
        cutoff: usize,
        lower: bool,
    ) -> Self
    where
        I: IntoIterator<Item = (S, usize)>,
        S: Into<String>,
    {
        let mut vocab = Self::new(lang, cutoff, lower);
        let mut aggregated: BTreeMap<String, usize> = BTreeMap::new();
        for (raw, count) in counts {
            let owned = raw.into();
            if VOCAB_PREFIX.contains(&owned.as_str()) {
                continue;
            }
            let normalized = vocab.normalize_unit(&owned);
            if VOCAB_PREFIX.contains(&normalized.as_str()) {
                continue;
            }
            *aggregated.entry(normalized).or_insert(0) += count;
        }

        let mut ranked: Vec<(String, usize)> = aggregated
            .into_iter()
            .filter(|(_, count)| *count >= cutoff)
            .collect();
        ranked.sort_by(|(unit_a, count_a), (unit_b, count_b)| {
            count_b.cmp(count_a).then_with(|| unit_a.cmp(unit_b))
        });

        for (unit, _) in ranked {
            let next_id = vocab.id2unit.len();
            vocab.unit2id.insert(unit.clone(), next_id);
            vocab.id2unit.push(unit);
        }
        vocab
    }

    /// Returns the language or treebank shorthand associated with this vocabulary.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the minimum frequency cutoff used when building this vocabulary.
    pub const fn cutoff(&self) -> usize {
        self.cutoff
    }

    /// Returns `true` if incoming units are lowercased during normalization.
    pub const fn is_lower(&self) -> bool {
        self.lower
    }

    /// Normalizes a unit according to this vocabulary's case-folding setting.
    ///
    /// Special prefix symbols (`<PAD>`, `<UNK>`, `<EMPTY>`, `<ROOT>`) are always
    /// returned verbatim even when `lower == true`.
    pub fn normalize_unit(&self, unit: &str) -> String {
        if VOCAB_PREFIX.contains(&unit) {
            return unit.to_string();
        }
        if self.lower {
            unit.to_lowercase()
        } else {
            unit.to_string()
        }
    }

    /// Looks up the integer ID of `unit`, returning [`UNK_ID`] when absent.
    pub fn unit2id(&self, unit: &str) -> usize {
        self.try_unit2id(unit).unwrap_or(UNK_ID)
    }

    /// Looks up the integer ID of `unit`, returning `None` when absent.
    pub fn try_unit2id(&self, unit: &str) -> Option<usize> {
        let normalized = self.normalize_unit(unit);
        self.unit2id.get(&normalized).copied()
    }

    /// Resolves an integer ID back to its string unit.
    ///
    /// Returns [`StanzaError::Vocab`] (`E104`) when `id >= self.len()`.
    pub fn id2unit(&self, id: usize) -> Result<&str> {
        self.id2unit.get(id).map(String::as_str).ok_or_else(|| {
            StanzaError::vocab(format!(
                "vocabulary ID {id} is out of bounds (len = {})",
                self.id2unit.len()
            ))
        })
    }

    /// Maps a sequence of units into integer IDs, replacing unseen items with [`UNK_ID`].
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

    /// Maps a slice of integer IDs back to their string units.
    ///
    /// Returns [`StanzaError::Vocab`] (`E104`) if any ID is out of bounds.
    pub fn unmap(&self, ids: &[usize]) -> Result<Vec<&str>> {
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            out.push(self.id2unit(id)?);
        }
        Ok(out)
    }

    /// Returns `true` if `unit` (after normalization) exists in this vocabulary.
    pub fn contains(&self, unit: &str) -> bool {
        self.try_unit2id(unit).is_some()
    }

    /// Returns the total number of entries in this vocabulary (including [`VOCAB_PREFIX`]).
    pub fn len(&self) -> usize {
        self.id2unit.len()
    }

    /// Returns `true` if this vocabulary has zero entries.
    pub fn is_empty(&self) -> bool {
        self.id2unit.is_empty()
    }

    /// Returns all registered units ordered by their integer ID.
    pub fn units(&self) -> &[String] {
        &self.id2unit
    }

    /// Serializes this vocabulary to deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        infra_serde::to_json_string_pretty(&self.to_wire())
    }

    /// Deserializes and validates a [`Vocab`] from a JSON string.
    ///
    /// Returns [`StanzaError::Vocab`] (`E104`) if the schema version, kind tag,
    /// special-symbol prefix, or unit uniqueness constraints are violated.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let wire: VocabWire = infra_serde::from_json_str(input)?;
        Self::from_wire(wire)
    }

    /// Writes this vocabulary to a deterministic pretty-printed JSON file.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        infra_serde::write_json_pretty(path.as_ref(), &self.to_wire())
    }

    /// Loads and validates a [`Vocab`] from a JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let wire: VocabWire = infra_serde::read_json(path.as_ref())?;
        Self::from_wire(wire)
    }

    fn to_body(&self) -> VocabBodyWire {
        VocabBodyWire {
            lang: self.lang.clone(),
            cutoff: self.cutoff,
            lower: self.lower,
            units: self.id2unit.clone(),
        }
    }

    fn from_body(body: VocabBodyWire) -> Result<Self> {
        if body.units.len() < VOCAB_PREFIX_SIZE {
            return Err(StanzaError::vocab(format!(
                "vocabulary must contain at least {VOCAB_PREFIX_SIZE} prefix symbols, found {}",
                body.units.len()
            )));
        }
        for (idx, expected) in VOCAB_PREFIX.iter().enumerate() {
            if body.units[idx] != *expected {
                return Err(StanzaError::vocab(format!(
                    "expected special symbol '{expected}' at index {idx}, found '{}'",
                    body.units[idx]
                )));
            }
        }
        let mut unit2id = BTreeMap::new();
        for (idx, unit) in body.units.iter().enumerate() {
            if unit2id.insert(unit.clone(), idx).is_some() {
                return Err(StanzaError::vocab(format!(
                    "duplicate vocabulary unit '{unit}' at index {idx}"
                )));
            }
        }
        Ok(Self {
            lang: body.lang,
            cutoff: body.cutoff,
            lower: body.lower,
            id2unit: body.units,
            unit2id,
        })
    }

    fn to_wire(&self) -> VocabWire {
        VocabWire {
            schema_version: VOCAB_SCHEMA_VERSION,
            kind: KIND_BASE.to_string(),
            vocab: self.to_body(),
        }
    }

    fn from_wire(wire: VocabWire) -> Result<Self> {
        validate_schema_version(wire.schema_version)?;
        validate_kind(&wire.kind, KIND_BASE)?;
        Self::from_body(wire.vocab)
    }
}

/// Character-level vocabulary built by composition over [`Vocab`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharVocab {
    inner: Vocab,
}

impl CharVocab {
    /// Creates an empty [`CharVocab`] initialized with [`VOCAB_PREFIX`].
    pub fn new(lang: impl Into<String>, cutoff: usize, lower: bool) -> Self {
        Self {
            inner: Vocab::new(lang, cutoff, lower),
        }
    }

    /// Wraps an existing [`Vocab`] as a [`CharVocab`].
    pub const fn from_vocab(vocab: Vocab) -> Self {
        Self { inner: vocab }
    }

    /// Builds a deterministic [`CharVocab`] from an iterator of text strings.
    ///
    /// Characters meeting `cutoff` are ordered by frequency descending, breaking
    /// ties lexicographically ascending by character string.
    pub fn build_from_texts<I, S>(
        texts: I,
        lang: impl Into<String>,
        cutoff: usize,
        lower: bool,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for text in texts {
            for ch in text.as_ref().chars() {
                *counts.entry(ch.to_string()).or_insert(0) += 1;
            }
        }
        Self {
            inner: Vocab::build_from_counts(counts, lang, cutoff, lower),
        }
    }

    /// Builds a deterministic [`CharVocab`] from character frequency counts.
    pub fn build_from_counts<I>(
        counts: I,
        lang: impl Into<String>,
        cutoff: usize,
        lower: bool,
    ) -> Self
    where
        I: IntoIterator<Item = (char, usize)>,
    {
        let converted = counts
            .into_iter()
            .map(|(ch, count)| (ch.to_string(), count));
        Self {
            inner: Vocab::build_from_counts(converted, lang, cutoff, lower),
        }
    }

    /// Returns a reference to the underlying [`Vocab`].
    pub const fn vocab(&self) -> &Vocab {
        &self.inner
    }

    /// Looks up the ID of a single character, returning [`UNK_ID`] if unseen.
    pub fn char2id(&self, ch: char) -> usize {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        self.inner.unit2id(s)
    }

    /// Looks up the string unit for `id`, returning [`StanzaError::Vocab`] (`E104`) on out-of-bounds.
    pub fn id2unit(&self, id: usize) -> Result<&str> {
        self.inner.id2unit(id)
    }

    /// Maps every Unicode scalar value in `text` to its character vocabulary ID.
    pub fn map_str(&self, text: &str) -> Vec<usize> {
        text.chars().map(|ch| self.char2id(ch)).collect()
    }

    /// Maps a slice of character IDs back into a concatenated `String`.
    pub fn unmap_to_string(&self, ids: &[usize]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            out.push_str(self.inner.id2unit(id)?);
        }
        Ok(out)
    }

    /// Returns `true` if `ch` (after normalization) exists in this vocabulary.
    pub fn contains_char(&self, ch: char) -> bool {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        self.inner.contains(s)
    }

    /// Returns the total number of entries in this character vocabulary.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if this character vocabulary has zero entries.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Serializes this character vocabulary to deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        infra_serde::to_json_string_pretty(&self.to_wire())
    }

    /// Deserializes and validates a [`CharVocab`] from a JSON string.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let wire: VocabWire = infra_serde::from_json_str(input)?;
        Self::from_wire(wire)
    }

    /// Writes this character vocabulary to a deterministic pretty-printed JSON file.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        infra_serde::write_json_pretty(path.as_ref(), &self.to_wire())
    }

    /// Loads and validates a [`CharVocab`] from a JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let wire: VocabWire = infra_serde::read_json(path.as_ref())?;
        Self::from_wire(wire)
    }

    fn to_wire(&self) -> VocabWire {
        VocabWire {
            schema_version: VOCAB_SCHEMA_VERSION,
            kind: KIND_CHAR.to_string(),
            vocab: self.inner.to_body(),
        }
    }

    fn from_wire(wire: VocabWire) -> Result<Self> {
        validate_schema_version(wire.schema_version)?;
        validate_kind(&wire.kind, KIND_CHAR)?;
        Ok(Self {
            inner: Vocab::from_body(wire.vocab)?,
        })
    }
}

// DD:DQ-44 — Stores positional composite slots in Vec<Vocab> to prevent lexicographical inversion beyond slot 9.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CompositeSlots {
    Keyed(BTreeMap<String, Vocab>),
    Positional(Vec<Vocab>),
}

/// Composite vocabulary for structured multi-part annotations such as UD `FEATS`
/// (`keyed = true`, `sep = "|"`) and compositional positional `XPOS`
/// (`keyed = false`, `sep = ""` or custom delimiter).
///
/// Keyed slots are stored in alphabetical key order via [`BTreeMap`]; positional
/// slots are stored in exact numeric slot order via [`Vec`] so indices beyond `9`
/// never suffer lexicographical inversion (`"10" < "2"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositeVocab {
    lang: String,
    sep: String,
    slots: CompositeSlots,
}

impl CompositeVocab {
    /// Builds a keyed [`CompositeVocab`] (e.g., `Case=Nom|Number=Sing`) from composite strings.
    ///
    /// Empty or `"_"` entries produce no key updates; if all inputs are empty, a
    /// single dummy key `"_"` initialized with [`VOCAB_PREFIX`] is created to match
    /// upstream Stanza. Returns [`StanzaError::Vocab`] (`E104`) on malformed `key=value` parts.
    pub fn build_keyed<I, S>(
        units: I,
        lang: impl Into<String>,
        sep: impl Into<String>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let lang = lang.into();
        let sep = sep.into();
        let mut key_values: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for unit in units {
            let parts = split_keyed_parts(unit.as_ref(), &sep)?;
            for (k, v) in parts {
                key_values.entry(k).or_default().insert(v);
            }
        }

        let mut vocabs = BTreeMap::new();
        if key_values.is_empty() {
            vocabs.insert("_".to_string(), Vocab::new(&lang, 0, false));
        } else {
            for (key, values) in key_values {
                vocabs.insert(key, Vocab::from_units(values, &lang, false));
            }
        }

        Ok(Self {
            lang,
            sep,
            slots: CompositeSlots::Keyed(vocabs),
        })
    }

    /// Builds a positional [`CompositeVocab`] (e.g., positional XPOS tags) from composite strings.
    ///
    /// When `sep` is `""`, each Unicode character forms a positional slot; otherwise
    /// strings are split by `sep`. If all inputs are `"_"` or empty, creates a single
    /// positional slot at index `0` initialized with [`VOCAB_PREFIX`].
    pub fn build_positional<I, S>(units: I, lang: impl Into<String>, sep: impl Into<String>) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let lang = lang.into();
        let sep = sep.into();
        let mut parsed_rows: Vec<Vec<String>> = Vec::new();
        let mut max_len = 0usize;

        for unit in units {
            let parts = split_positional_parts(unit.as_ref(), &sep);
            max_len = max_len.max(parts.len());
            parsed_rows.push(parts);
        }

        if max_len == 0 {
            return Self {
                lang: lang.clone(),
                sep,
                slots: CompositeSlots::Positional(vec![Vocab::new(lang, 0, false)]),
            };
        }

        let mut slot_values: Vec<BTreeSet<String>> = vec![BTreeSet::new(); max_len];
        for parts in parsed_rows {
            for (idx, val) in parts.into_iter().enumerate() {
                slot_values[idx].insert(val);
            }
        }

        let vocabs = slot_values
            .into_iter()
            .map(|vals| Vocab::from_units(vals, &lang, false))
            .collect();

        Self {
            lang,
            sep,
            slots: CompositeSlots::Positional(vocabs),
        }
    }

    /// Constructs a keyed [`CompositeVocab`] from prebuilt sub-vocabularies.
    ///
    /// Returns [`StanzaError::Vocab`] (`E104`) if `vocabs` is empty or contains an empty key.
    pub fn from_keyed_vocabs(
        lang: impl Into<String>,
        sep: impl Into<String>,
        vocabs: BTreeMap<String, Vocab>,
    ) -> Result<Self> {
        if vocabs.is_empty() {
            return Err(StanzaError::vocab(
                "keyed CompositeVocab requires at least one feature key",
            ));
        }
        if vocabs.contains_key("") {
            return Err(StanzaError::vocab(
                "keyed CompositeVocab must not contain an empty feature key",
            ));
        }
        Ok(Self {
            lang: lang.into(),
            sep: sep.into(),
            slots: CompositeSlots::Keyed(vocabs),
        })
    }

    /// Constructs a positional [`CompositeVocab`] from prebuilt sub-vocabularies.
    ///
    /// Returns [`StanzaError::Vocab`] (`E104`) if `vocabs` is empty.
    pub fn from_positional_vocabs(
        lang: impl Into<String>,
        sep: impl Into<String>,
        vocabs: Vec<Vocab>,
    ) -> Result<Self> {
        if vocabs.is_empty() {
            return Err(StanzaError::vocab(
                "positional CompositeVocab requires at least one positional slot",
            ));
        }
        Ok(Self {
            lang: lang.into(),
            sep: sep.into(),
            slots: CompositeSlots::Positional(vocabs),
        })
    }

    /// Returns the language or treebank shorthand associated with this composite vocabulary.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the separator string used to split and join composite parts.
    pub fn sep(&self) -> &str {
        &self.sep
    }

    /// Returns `true` if this composite vocabulary uses `key=value` named feature slots.
    pub const fn is_keyed(&self) -> bool {
        matches!(self.slots, CompositeSlots::Keyed(_))
    }

    /// Returns the number of sub-vocabularies (feature keys or positional slots).
    pub fn len(&self) -> usize {
        match &self.slots {
            CompositeSlots::Keyed(map) => map.len(),
            CompositeSlots::Positional(vec) => vec.len(),
        }
    }

    /// Returns `true` if this composite vocabulary has zero sub-vocabularies.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the size of each sub-vocabulary in deterministic slot order.
    pub fn lens(&self) -> Vec<usize> {
        match &self.slots {
            CompositeSlots::Keyed(map) => map.values().map(Vocab::len).collect(),
            CompositeSlots::Positional(vec) => vec.iter().map(Vocab::len).collect(),
        }
    }

    /// Returns the alphabetically sorted feature keys for a keyed composite vocabulary,
    /// or an empty vector for a positional composite vocabulary.
    pub fn keys(&self) -> Vec<&str> {
        match &self.slots {
            CompositeSlots::Keyed(map) => map.keys().map(String::as_str).collect(),
            CompositeSlots::Positional(_) => Vec::new(),
        }
    }

    /// Looks up a sub-vocabulary by feature key (or decimal slot index for positional vocabs).
    pub fn get_vocab(&self, key: &str) -> Option<&Vocab> {
        match &self.slots {
            CompositeSlots::Keyed(map) => map.get(key),
            CompositeSlots::Positional(vec) => {
                let idx = key.parse::<usize>().ok()?;
                vec.get(idx)
            }
        }
    }

    /// Looks up a positional sub-vocabulary by 0-based numeric slot index.
    ///
    /// Returns `None` for keyed composite vocabularies or out-of-bounds indices.
    pub fn get_positional_vocab(&self, index: usize) -> Option<&Vocab> {
        match &self.slots {
            CompositeSlots::Keyed(_) => None,
            CompositeSlots::Positional(vec) => vec.get(index),
        }
    }

    /// Maps a composite string (such as `"Case=Nom|Number=Sing"` or `"_"`) into a
    /// fixed-length vector of integer IDs (one per sub-vocabulary).
    ///
    /// Absent slots map to [`EMPTY_ID`]; unseen values for present slots map to [`UNK_ID`].
    /// Returns [`StanzaError::Vocab`] (`E104`) if a keyed unit contains malformed `key=value` entries.
    pub fn map_composite(&self, unit: &str) -> Result<Vec<usize>> {
        match &self.slots {
            CompositeSlots::Keyed(map) => {
                let parts = split_keyed_parts(unit, &self.sep)?;
                let ids = map
                    .iter()
                    .map(|(k, vocab)| match parts.get(k) {
                        Some(val) => vocab.unit2id(val),
                        None => EMPTY_ID,
                    })
                    .collect();
                Ok(ids)
            }
            CompositeSlots::Positional(vec) => {
                let parts = split_positional_parts(unit, &self.sep);
                let ids = vec
                    .iter()
                    .enumerate()
                    .map(|(idx, vocab)| match parts.get(idx) {
                        Some(val) => vocab.unit2id(val),
                        None => EMPTY_ID,
                    })
                    .collect();
                Ok(ids)
            }
        }
    }

    /// Maps a slice of composite slot IDs back into a canonical composite string.
    ///
    /// Slots holding [`EMPTY_ID`] are omitted; when all slots are empty, returns `"_"`.
    /// Returns [`StanzaError::Vocab`] (`E104`) on slot count mismatch or out-of-bounds IDs.
    pub fn unmap_composite(&self, ids: &[usize]) -> Result<String> {
        if ids.len() != self.len() {
            return Err(StanzaError::vocab(format!(
                "CompositeVocab expected {} slot IDs, got {}",
                self.len(),
                ids.len()
            )));
        }
        let mut items = Vec::new();
        match &self.slots {
            CompositeSlots::Keyed(map) => {
                for (&id, (key, vocab)) in ids.iter().zip(map.iter()) {
                    if id == EMPTY_ID {
                        continue;
                    }
                    let val = vocab.id2unit(id)?;
                    items.push(format!("{key}={val}"));
                }
            }
            CompositeSlots::Positional(vec) => {
                for (&id, vocab) in ids.iter().zip(vec.iter()) {
                    if id == EMPTY_ID {
                        continue;
                    }
                    let val = vocab.id2unit(id)?;
                    items.push(val.to_string());
                }
            }
        }
        if items.is_empty() {
            Ok("_".to_string())
        } else {
            Ok(items.join(&self.sep))
        }
    }

    /// Serializes this composite vocabulary to deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        infra_serde::to_json_string_pretty(&self.to_wire())
    }

    /// Deserializes and validates a [`CompositeVocab`] from a JSON string.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let wire: CompositeVocabWire = infra_serde::from_json_str(input)?;
        Self::from_wire(wire)
    }

    /// Writes this composite vocabulary to a deterministic pretty-printed JSON file.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        infra_serde::write_json_pretty(path.as_ref(), &self.to_wire())
    }

    /// Loads and validates a [`CompositeVocab`] from a JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let wire: CompositeVocabWire = infra_serde::read_json(path.as_ref())?;
        Self::from_wire(wire)
    }

    fn to_body(&self) -> CompositeBodyWire {
        match &self.slots {
            CompositeSlots::Keyed(map) => CompositeBodyWire {
                lang: self.lang.clone(),
                sep: self.sep.clone(),
                keyed: true,
                keyed_vocabs: Some(map.iter().map(|(k, v)| (k.clone(), v.to_body())).collect()),
                positional_vocabs: None,
            },
            CompositeSlots::Positional(vec) => CompositeBodyWire {
                lang: self.lang.clone(),
                sep: self.sep.clone(),
                keyed: false,
                keyed_vocabs: None,
                positional_vocabs: Some(vec.iter().map(Vocab::to_body).collect()),
            },
        }
    }

    fn from_body(body: CompositeBodyWire) -> Result<Self> {
        if body.keyed {
            if body.positional_vocabs.is_some() {
                return Err(StanzaError::vocab(
                    "keyed CompositeVocab payload must not contain positional_vocabs",
                ));
            }
            let Some(raw_map) = body.keyed_vocabs else {
                return Err(StanzaError::vocab(
                    "keyed CompositeVocab payload is missing keyed_vocabs",
                ));
            };
            let mut vocabs = BTreeMap::new();
            for (key, sub_body) in raw_map {
                if key.is_empty() {
                    return Err(StanzaError::vocab(
                        "keyed CompositeVocab contains an empty feature key",
                    ));
                }
                vocabs.insert(key, Vocab::from_body(sub_body)?);
            }
            Self::from_keyed_vocabs(body.lang, body.sep, vocabs)
        } else {
            if body.keyed_vocabs.is_some() {
                return Err(StanzaError::vocab(
                    "positional CompositeVocab payload must not contain keyed_vocabs",
                ));
            }
            let Some(raw_vec) = body.positional_vocabs else {
                return Err(StanzaError::vocab(
                    "positional CompositeVocab payload is missing positional_vocabs",
                ));
            };
            let mut vocabs = Vec::with_capacity(raw_vec.len());
            for sub_body in raw_vec {
                vocabs.push(Vocab::from_body(sub_body)?);
            }
            Self::from_positional_vocabs(body.lang, body.sep, vocabs)
        }
    }

    fn to_wire(&self) -> CompositeVocabWire {
        CompositeVocabWire {
            schema_version: VOCAB_SCHEMA_VERSION,
            kind: KIND_COMPOSITE.to_string(),
            composite: self.to_body(),
        }
    }

    fn from_wire(wire: CompositeVocabWire) -> Result<Self> {
        validate_schema_version(wire.schema_version)?;
        validate_kind(&wire.kind, KIND_COMPOSITE)?;
        Self::from_body(wire.composite)
    }
}

/// Heterogeneous vocabulary entry stored inside a [`MultiVocab`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VocabEntry {
    /// Standard word, lemma, UPOS, or relation vocabulary.
    Base(Vocab),
    /// Character-level vocabulary.
    Char(CharVocab),
    /// Composite multi-part feature or positional tag vocabulary.
    Composite(CompositeVocab),
}

impl VocabEntry {
    /// Returns the underlying [`Vocab`] if this entry is [`VocabEntry::Base`].
    pub const fn as_base(&self) -> Option<&Vocab> {
        match self {
            Self::Base(v) => Some(v),
            Self::Char(_) | Self::Composite(_) => None,
        }
    }

    /// Returns the underlying [`CharVocab`] if this entry is [`VocabEntry::Char`].
    pub const fn as_char(&self) -> Option<&CharVocab> {
        match self {
            Self::Char(v) => Some(v),
            Self::Base(_) | Self::Composite(_) => None,
        }
    }

    /// Returns the underlying [`CompositeVocab`] if this entry is [`VocabEntry::Composite`].
    pub const fn as_composite(&self) -> Option<&CompositeVocab> {
        match self {
            Self::Composite(v) => Some(v),
            Self::Base(_) | Self::Char(_) => None,
        }
    }

    /// Returns the stable serialized kind tag for this entry.
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Base(_) => KIND_BASE,
            Self::Char(_) => KIND_CHAR,
            Self::Composite(_) => KIND_COMPOSITE,
        }
    }

    fn to_wire(&self) -> VocabEntryWire {
        match self {
            Self::Base(v) => VocabEntryWire {
                kind: KIND_BASE.to_string(),
                vocab: Some(v.to_body()),
                composite: None,
            },
            Self::Char(v) => VocabEntryWire {
                kind: KIND_CHAR.to_string(),
                vocab: Some(v.inner.to_body()),
                composite: None,
            },
            Self::Composite(v) => VocabEntryWire {
                kind: KIND_COMPOSITE.to_string(),
                vocab: None,
                composite: Some(v.to_body()),
            },
        }
    }

    fn from_wire(wire: VocabEntryWire) -> Result<Self> {
        match wire.kind.as_str() {
            KIND_BASE => {
                if wire.composite.is_some() {
                    return Err(StanzaError::vocab(
                        "base vocabulary entry must not contain composite payload",
                    ));
                }
                let Some(body) = wire.vocab else {
                    return Err(StanzaError::vocab(
                        "base vocabulary entry is missing vocab payload",
                    ));
                };
                Ok(Self::Base(Vocab::from_body(body)?))
            }
            KIND_CHAR => {
                if wire.composite.is_some() {
                    return Err(StanzaError::vocab(
                        "char vocabulary entry must not contain composite payload",
                    ));
                }
                let Some(body) = wire.vocab else {
                    return Err(StanzaError::vocab(
                        "char vocabulary entry is missing vocab payload",
                    ));
                };
                Ok(Self::Char(CharVocab::from_vocab(Vocab::from_body(body)?)))
            }
            KIND_COMPOSITE => {
                if wire.vocab.is_some() {
                    return Err(StanzaError::vocab(
                        "composite vocabulary entry must not contain base vocab payload",
                    ));
                }
                let Some(body) = wire.composite else {
                    return Err(StanzaError::vocab(
                        "composite vocabulary entry is missing composite payload",
                    ));
                };
                Ok(Self::Composite(CompositeVocab::from_body(body)?))
            }
            other => Err(StanzaError::vocab(format!(
                "unknown vocabulary entry kind '{other}'"
            ))),
        }
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to MultiVocab.
/// Deterministic container holding multiple named [`VocabEntry`] instances
/// (such as `word`, `char`, `upos`, `xpos`, `feats`, and `deprel`).
///
/// # Thread Safety
///
/// `MultiVocab` is `Send + Sync` and stores entries in a `BTreeMap` for stable serialization.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Corresponds to `stanza.models.common.vocab.MultiVocab`, replacing subclass inheritance with
/// composition over [`VocabEntry`].
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::{MultiVocab, Vocab, VocabEntry};
///
/// let mut multi = MultiVocab::new();
/// multi.insert("upos", VocabEntry::Base(Vocab::new("en", 0, false)));
/// assert!(multi.get("upos").is_some());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MultiVocab {
    vocabs: BTreeMap<String, VocabEntry>,
}

impl MultiVocab {
    /// Creates an empty [`MultiVocab`].
    pub fn new() -> Self {
        Self {
            vocabs: BTreeMap::new(),
        }
    }

    /// Inserts or replaces a named vocabulary entry.
    pub fn insert(&mut self, name: impl Into<String>, entry: VocabEntry) -> Option<VocabEntry> {
        self.vocabs.insert(name.into(), entry)
    }

    /// Returns a reference to the named [`VocabEntry`], if present.
    pub fn get(&self, name: &str) -> Option<&VocabEntry> {
        self.vocabs.get(name)
    }

    /// Returns a mutable reference to the named [`VocabEntry`], if present.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut VocabEntry> {
        self.vocabs.get_mut(name)
    }

    /// Removes a named [`VocabEntry`], returning it if present.
    pub fn remove(&mut self, name: &str) -> Option<VocabEntry> {
        self.vocabs.remove(name)
    }

    /// Returns `true` if a vocabulary named `name` is present.
    pub fn contains_key(&self, name: &str) -> bool {
        self.vocabs.contains_key(name)
    }

    /// Iterates over the sorted vocabulary names.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.vocabs.keys().map(String::as_str)
    }

    /// Iterates over `(name, entry)` pairs in deterministic sorted key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &VocabEntry)> {
        self.vocabs.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Returns the number of vocabularies stored in this container.
    pub fn len(&self) -> usize {
        self.vocabs.len()
    }

    /// Returns `true` if this container holds no vocabularies.
    pub fn is_empty(&self) -> bool {
        self.vocabs.is_empty()
    }

    /// Serializes this [`MultiVocab`] to deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        infra_serde::to_json_string_pretty(&self.to_wire())
    }

    /// Deserializes and validates a [`MultiVocab`] from a JSON string.
    ///
    /// Returns [`StanzaError::Vocab`] (`E104`) on schema version mismatch, unknown
    /// kind tags, missing prefix symbols, duplicate units, or composite mode mismatch.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let wire: MultiVocabWire = infra_serde::from_json_str(input)?;
        Self::from_wire(wire)
    }

    /// Writes this [`MultiVocab`] to a deterministic pretty-printed JSON file.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        infra_serde::write_json_pretty(path.as_ref(), &self.to_wire())
    }

    /// Loads and validates a [`MultiVocab`] from a JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let wire: MultiVocabWire = infra_serde::read_json(path.as_ref())?;
        Self::from_wire(wire)
    }

    fn to_wire(&self) -> MultiVocabWire {
        MultiVocabWire {
            schema_version: VOCAB_SCHEMA_VERSION,
            kind: KIND_MULTI.to_string(),
            vocabs: self
                .vocabs
                .iter()
                .map(|(k, v)| (k.clone(), v.to_wire()))
                .collect(),
        }
    }

    fn from_wire(wire: MultiVocabWire) -> Result<Self> {
        validate_schema_version(wire.schema_version)?;
        validate_kind(&wire.kind, KIND_MULTI)?;
        let mut vocabs = BTreeMap::new();
        for (name, entry_wire) in wire.vocabs {
            if name.is_empty() {
                return Err(StanzaError::vocab(
                    "MultiVocab must not contain an empty vocabulary name",
                ));
            }
            vocabs.insert(name, VocabEntry::from_wire(entry_wire)?);
        }
        Ok(Self { vocabs })
    }
}

const KIND_BASE: &str = "base";
const KIND_CHAR: &str = "char";
const KIND_COMPOSITE: &str = "composite";
const KIND_MULTI: &str = "multi";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VocabBodyWire {
    lang: String,
    cutoff: usize,
    lower: bool,
    units: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VocabWire {
    schema_version: u32,
    kind: String,
    #[serde(flatten)]
    vocab: VocabBodyWire,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompositeBodyWire {
    lang: String,
    sep: String,
    keyed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    keyed_vocabs: Option<BTreeMap<String, VocabBodyWire>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    positional_vocabs: Option<Vec<VocabBodyWire>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompositeVocabWire {
    schema_version: u32,
    kind: String,
    #[serde(flatten)]
    composite: CompositeBodyWire,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VocabEntryWire {
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vocab: Option<VocabBodyWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    composite: Option<CompositeBodyWire>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MultiVocabWire {
    schema_version: u32,
    kind: String,
    vocabs: BTreeMap<String, VocabEntryWire>,
}

fn validate_schema_version(version: u32) -> Result<()> {
    if version != VOCAB_SCHEMA_VERSION {
        return Err(StanzaError::vocab(format!(
            "unsupported vocabulary schema_version {version}; expected {VOCAB_SCHEMA_VERSION}"
        )));
    }
    Ok(())
}

fn validate_kind(actual: &str, expected: &str) -> Result<()> {
    if actual != expected {
        return Err(StanzaError::vocab(format!(
            "expected vocabulary kind '{expected}', found '{actual}'"
        )));
    }
    Ok(())
}

fn split_keyed_parts(unit: &str, sep: &str) -> Result<BTreeMap<String, String>> {
    if unit.is_empty() || unit == "_" {
        return Ok(BTreeMap::new());
    }
    let raw_parts: Vec<String> = if sep.is_empty() {
        unit.chars().map(|c| c.to_string()).collect()
    } else {
        unit.split(sep).map(ToOwned::to_owned).collect()
    };
    if raw_parts.len() == 1 && raw_parts[0] == "_" {
        return Ok(BTreeMap::new());
    }

    let mut map = BTreeMap::new();
    for piece in raw_parts {
        let mut split = piece.split('=');
        let Some(key) = split.next() else {
            return Err(StanzaError::vocab(format!(
                "invalid keyed composite part '{piece}' in '{unit}': expected key=value"
            )));
        };
        let Some(val) = split.next() else {
            return Err(StanzaError::vocab(format!(
                "invalid keyed composite part '{piece}' in '{unit}': expected key=value"
            )));
        };
        if split.next().is_some() || key.is_empty() || val.is_empty() {
            return Err(StanzaError::vocab(format!(
                "invalid keyed composite part '{piece}' in '{unit}': expected single non-empty key=value"
            )));
        }
        map.insert(key.to_string(), val.to_string());
    }
    Ok(map)
}

fn split_positional_parts(unit: &str, sep: &str) -> Vec<String> {
    if unit.is_empty() || unit == "_" {
        return Vec::new();
    }
    if sep.is_empty() {
        unit.chars().map(|c| c.to_string()).collect()
    } else {
        unit.split(sep).map(ToOwned::to_owned).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::fs;
    use std::process;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn all_vocab_types_are_send_and_sync() {
        assert_send_sync::<Vocab>();
        assert_send_sync::<CharVocab>();
        assert_send_sync::<CompositeVocab>();
        assert_send_sync::<VocabEntry>();
        assert_send_sync::<MultiVocab>();
    }

    #[test]
    fn vocab_prefix_tie_breaking_normalization_and_bounds_errors() {
        let vocab = Vocab::build_from_counts(
            [
                ("zebra", 3),
                ("Apple", 2),
                ("apple", 1),
                ("banana", 3),
                ("rare", 1),
            ],
            "en",
            2,
            true,
        );

        assert_eq!(vocab.id2unit(PAD_ID).unwrap(), PAD);
        assert_eq!(vocab.id2unit(UNK_ID).unwrap(), UNK);
        assert_eq!(vocab.id2unit(EMPTY_ID).unwrap(), EMPTY);
        assert_eq!(vocab.id2unit(ROOT_ID).unwrap(), ROOT);
        // All three surviving words have count 3, so tie-breaking is ascending lexicographical.
        assert_eq!(
            vocab.units(),
            &[
                "<PAD>", "<UNK>", "<EMPTY>", "<ROOT>", "apple", "banana", "zebra"
            ]
        );
        assert_eq!(vocab.len(), 7);
        assert!(!vocab.is_empty());
        assert!(vocab.contains("APPLE"));
        assert!(!vocab.contains("rare"));
        assert_eq!(vocab.unit2id("BANANA"), 5);
        assert_eq!(vocab.unit2id("unseen"), UNK_ID);
        assert_eq!(vocab.try_unit2id("unseen"), None);
        assert_eq!(vocab.map(["Apple", "unseen", "ZEBRA"]), vec![4, UNK_ID, 6]);
        assert_eq!(
            vocab.unmap(&[4, UNK_ID, 6]).unwrap(),
            vec!["apple", "<UNK>", "zebra"]
        );

        let oob = vocab.id2unit(99).unwrap_err();
        assert_eq!(oob.code(), "E104");
        assert!(matches!(oob, StanzaError::Vocab { .. }));
    }

    #[test]
    fn char_vocab_and_composite_vocab_keyed_and_12_slot_positional_order() {
        let chars = CharVocab::build_from_texts(["ba", "ab", "a"], "en", 1, false);
        assert_eq!(chars.id2unit(VOCAB_PREFIX_SIZE).unwrap(), "a");
        assert_eq!(chars.id2unit(VOCAB_PREFIX_SIZE + 1).unwrap(), "b");
        let mapped = chars.map_str("abz");
        assert_eq!(mapped, vec![4, 5, UNK_ID]);
        assert_eq!(chars.unmap_to_string(&mapped).unwrap(), "ab<UNK>");

        // Keyed CompositeVocab (UD FEATS).
        let feats =
            CompositeVocab::build_keyed(["Number=Sing|Case=Nom", "Tense=Past", "_"], "en", "|")
                .unwrap();
        assert!(feats.is_keyed());
        assert_eq!(feats.keys(), vec!["Case", "Number", "Tense"]);
        assert_eq!(feats.lens(), vec![5, 5, 5]);
        assert!(feats.get_vocab("Case").is_some());
        assert!(feats.get_positional_vocab(0).is_none());

        let ids = feats.map_composite("Number=Sing|Case=Nom").unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[2], EMPTY_ID);
        assert_eq!(feats.unmap_composite(&ids).unwrap(), "Case=Nom|Number=Sing");

        let empty_ids = feats.map_composite("_").unwrap();
        assert_eq!(empty_ids, vec![EMPTY_ID, EMPTY_ID, EMPTY_ID]);
        assert_eq!(feats.unmap_composite(&empty_ids).unwrap(), "_");

        // Malformed keyed part returns E104.
        let bad = feats.map_composite("NotKeyValue").unwrap_err();
        assert_eq!(bad.code(), "E104");

        // Positional CompositeVocab with > 10 slots (12 slots) preserves numeric order 0..12.
        let xpos =
            CompositeVocab::build_positional(["ABCDEFGHIJKL", "abcdefghijkl", "_"], "cs", "");
        assert!(!xpos.is_keyed());
        assert_eq!(xpos.len(), 12);
        assert_eq!(xpos.lens(), vec![6; 12]);
        assert_eq!(xpos.get_positional_vocab(10).unwrap().units()[4], "K");
        assert_eq!(xpos.get_positional_vocab(11).unwrap().units()[4], "L");
        assert_eq!(xpos.get_vocab("10").unwrap().units()[4], "K");

        let pos_ids = xpos.map_composite("ABCDEFGHIJKL").unwrap();
        assert_eq!(pos_ids.len(), 12);
        assert_eq!(xpos.unmap_composite(&pos_ids).unwrap(), "ABCDEFGHIJKL");

        let short_ids = xpos.map_composite("AB").unwrap();
        assert_eq!(short_ids[2], EMPTY_ID);
        assert_eq!(xpos.unmap_composite(&short_ids).unwrap(), "AB");
    }

    #[test]
    fn multi_vocab_json_roundtrip_is_deterministic_and_rejects_corrupt_payloads() {
        let mut mv = MultiVocab::new();
        mv.insert(
            "word",
            VocabEntry::Base(Vocab::from_units(["cat", "dog"], "en", true)),
        );
        mv.insert(
            "char",
            VocabEntry::Char(CharVocab::build_from_texts(["cat", "dog"], "en", 1, false)),
        );
        mv.insert(
            "feats",
            VocabEntry::Composite(
                CompositeVocab::build_keyed(["Number=Sing|Case=Nom"], "en", "|").unwrap(),
            ),
        );
        mv.insert(
            "xpos",
            VocabEntry::Composite(CompositeVocab::build_positional(["0123456789AB"], "cs", "")),
        );

        let json1 = mv.to_json_string_pretty().unwrap();
        assert!(json1.contains("\"schema_version\": 1"));
        assert!(json1.contains("\"kind\": \"multi\""));
        let restored = MultiVocab::from_json_str(&json1).unwrap();
        assert_eq!(restored, mv);
        let json2 = restored.to_json_string_pretty().unwrap();
        assert_eq!(json1, json2);

        // File round-trip.
        let tmp_path = env::temp_dir().join(format!("stanza_vocab_test_{}.json", process::id()));
        mv.save_json(&tmp_path).unwrap();
        let from_file = MultiVocab::load_json(&tmp_path).unwrap();
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(from_file, mv);

        // Schema version mismatch -> E104.
        let bad_ver = json1.replace("\"schema_version\": 1", "\"schema_version\": 99");
        assert_eq!(
            MultiVocab::from_json_str(&bad_ver).unwrap_err().code(),
            "E104"
        );

        // Duplicate unit -> E104.
        let dup_vocab = r#"{
            "schema_version": 1,
            "kind": "base",
            "lang": "en",
            "cutoff": 0,
            "lower": false,
            "units": ["<PAD>", "<UNK>", "<EMPTY>", "<ROOT>", "cat", "cat"]
        }"#;
        assert_eq!(Vocab::from_json_str(dup_vocab).unwrap_err().code(), "E104");

        // Missing or misplaced special symbol -> E104.
        let bad_prefix = r#"{
            "schema_version": 1,
            "kind": "base",
            "lang": "en",
            "cutoff": 0,
            "lower": false,
            "units": ["<PAD>", "<EMPTY>", "<UNK>", "<ROOT>"]
        }"#;
        assert_eq!(Vocab::from_json_str(bad_prefix).unwrap_err().code(), "E104");

        // Composite keyed/positional payload mismatch -> E104.
        let bad_composite = r#"{
            "schema_version": 1,
            "kind": "composite",
            "lang": "en",
            "sep": "|",
            "keyed": true,
            "positional_vocabs": [
                {"lang": "en", "cutoff": 0, "lower": false, "units": ["<PAD>", "<UNK>", "<EMPTY>", "<ROOT>"]}
            ]
        }"#;
        assert_eq!(
            CompositeVocab::from_json_str(bad_composite)
                .unwrap_err()
                .code(),
            "E104"
        );
    }
}
