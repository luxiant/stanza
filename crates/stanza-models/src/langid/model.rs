//! Character-level BiLSTM language identification model (`LangIdModel`).
//!
//! Exact architecture matching `stanza/models/langid/model.py` (`LangIDBiLSTM`):
//! `char_embeds` (`Embedding`) → multi-layer bidirectional `lstm` (`BiLstm`) →
//! `hidden_to_tag` (`Linear(hidden_dim * 2, tagset_size)`) → timestep summation (`sum_dim(1)`).
//! Supports canonical `safetensors` bundles and PyTorch `.pt` checkpoints (`model_state_dict`,
//! `char_to_idx`, `tag_to_idx`, `num_layers`, `embedding_dim`, `hidden_dim`, optional
//! `loss_train.weight`).

// DD:DQ-154 — Implements LangIDBiLSTM parity, pure-std clean_text, (5-2) lang_subset intersection filtering, and empty-text <PAD> safety.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus PyTorch .pt checkpoints.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::constants::normalize_lang_code;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{
    BiLstm, Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata,
    CheckpointValue, ComputeDevice, DeterministicRng, Embedding, ExecutionMode, Linear, LstmConfig,
    ParamStore, Tensor, save_checkpoint,
};
use stanza_resf_resources::canonicalize_lang;

use crate::common::{
    ConfigReader, load_model_bundle, new_param_store, nll_loss_with_ignore,
    usize_slice_to_u32_tensor,
};

/// Default sentence/document batch size for [`LangIdModel`] (upstream `LangIDProcessor`).
pub const DEFAULT_LANGID_BATCH_SIZE: usize = 64;

/// Default maximum character sequence length for [`LangIdModel`] (upstream `MAX_SEQ_LENGTH_DEFAULT`).
pub const DEFAULT_LANGID_MAX_SEQ_LENGTH: usize = 1000;

/// Padding symbol used in `char_to_idx` by upstream `LangIDBiLSTM`.
pub const LANGID_PAD_TOKEN: &str = "<PAD>";

/// Unknown character symbol used in `char_to_idx` by upstream `LangIDBiLSTM`.
pub const LANGID_UNK_TOKEN: &str = "UNK";

/// Normalizes a language identifier using layer-3 [`canonicalize_lang`] first, falling back
/// to layer-1 [`normalize_lang_code`] when the identifier is not in the static catalog.
pub fn normalize_langid_code(raw: &str) -> Result<String> {
    if let Some(canonical) = canonicalize_lang(raw) {
        return Ok(canonical);
    }
    normalize_lang_code(raw)
}

/// Cleans text for language identification using pure `std` without external regex or emoji crates.
///
/// Mirrors upstream `LangIDProcessor.clean_text` by replacing:
/// 1. Shortened URLs matching `https?://t.co/[a-zA-Z0-9]+` with `" "`
/// 2. User handles matching `@[a-zA-Z0-9_]+` with `" "`
/// 3. Hashtags matching `#[a-zA-Z]+` with `" "`
/// 4. Runs of `!` and `.` matching `[!.]+` with `" "`
/// 5. Unicode emoji and pictograph code points with `" "`
///
/// Leading and trailing whitespace is trimmed from the cleaned output.
pub fn clean_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        // 1. https?://t.co/[a-zA-Z0-9]+
        if let Some(after_prefix) = match_tco_prefix(bytes, i) {
            let mut end = after_prefix;
            while end < len && bytes[end].is_ascii_alphanumeric() {
                end += 1;
            }
            if end > after_prefix {
                out.push(' ');
                i = end;
                continue;
            }
        }

        // 2. @[a-zA-Z0-9_]+
        if bytes[i] == b'@' {
            let mut end = i + 1;
            while end < len && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            if end > i + 1 {
                out.push(' ');
                i = end;
                continue;
            }
        }

        // 3. #[a-zA-Z]+
        if bytes[i] == b'#' {
            let mut end = i + 1;
            while end < len && bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            if end > i + 1 {
                out.push(' ');
                i = end;
                continue;
            }
        }

        // 4. [!.]+
        if bytes[i] == b'!' || bytes[i] == b'.' {
            let mut end = i + 1;
            while end < len && (bytes[end] == b'!' || bytes[end] == b'.') {
                end += 1;
            }
            out.push(' ');
            i = end;
            continue;
        }

        // 5. Decode next UTF-8 char and replace emoji/pictograph code points with ' '.
        let ch = match text[i..].chars().next() {
            Some(c) => c,
            None => break,
        };
        if is_emoji_or_pictograph(ch) {
            out.push(' ');
        } else {
            out.push(ch);
        }
        i += ch.len_utf8();
    }

    out.trim().to_string()
}

fn match_tco_prefix(bytes: &[u8], pos: usize) -> Option<usize> {
    const HTTPS_TCO: &[u8] = b"https://t.co/";
    const HTTP_TCO: &[u8] = b"http://t.co/";
    if bytes[pos..].starts_with(HTTPS_TCO) {
        Some(pos + HTTPS_TCO.len())
    } else if bytes[pos..].starts_with(HTTP_TCO) {
        Some(pos + HTTP_TCO.len())
    } else {
        None
    }
}

fn is_emoji_or_pictograph(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1F300..=0x1F5FF
            | 0x1F600..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F700..=0x1F77F
            | 0x1F780..=0x1F7FF
            | 0x1F800..=0x1F8FF
            | 0x1F900..=0x1F9FF
            | 0x1FA00..=0x1FAFF
            | 0x1F1E6..=0x1F1FF
            | 0x1F170..=0x1F251
            | 0x1F004
            | 0x1F0CF
            | 0x2600..=0x26FF
            | 0x2700..=0x27BF
            | 0x231A..=0x231B
            | 0x23E9..=0x23F3
            | 0x23F8..=0x23FA
            | 0x25AA..=0x25AB
            | 0x25B6
            | 0x25C0
            | 0x25FB..=0x25FE
            | 0x2B05..=0x2B07
            | 0x2B1B..=0x2B1C
            | 0x2B50
            | 0x2B55
            | 0x3030
            | 0x303D
            | 0x3297
            | 0x3299
            | 0xFE0E..=0xFE0F
            | 0x200D
            | 0x20E3
    )
}

/// Hyperparameter configuration for [`LangIdModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LangIdConfig {
    /// Number of stacked bidirectional LSTM layers (upstream default `2`).
    pub num_layers: usize,
    /// Character embedding dimension (upstream default `150`).
    pub embedding_dim: usize,
    /// LSTM hidden dimension per direction (upstream default `150`).
    pub hidden_dim: usize,
    /// Dropout probability (upstream default `0.0`).
    pub dropout: f64,
    /// Default inference batch size (upstream default `64`).
    pub batch_size: usize,
    /// Optional maximum character sequence length (upstream default `Some(1000)`).
    pub max_seq_length: Option<usize>,
    /// Whether to apply [`clean_text`] prior to character encoding (default `false`).
    pub clean_text: bool,
    /// Optional restricted subset of candidate language codes.
    pub lang_subset: Option<Vec<String>>,
}

impl Default for LangIdConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LangIdConfig {
    /// Creates a [`LangIdConfig`] with upstream `LangIDBiLSTM` defaults.
    pub const fn new() -> Self {
        Self {
            num_layers: 2,
            embedding_dim: 150,
            hidden_dim: 150,
            dropout: 0.0,
            batch_size: DEFAULT_LANGID_BATCH_SIZE,
            max_seq_length: Some(DEFAULT_LANGID_MAX_SEQ_LENGTH),
            clean_text: false,
            lang_subset: None,
        }
    }

    /// Parses a [`LangIdConfig`] from checkpoint `config` and/or `extras` maps.
    ///
    /// Upstream PyTorch `.pt` checkpoints store `num_layers`, `embedding_dim`, and
    /// `hidden_dim` at top level (`metadata.extras`), while canonical `safetensors`
    /// bundles store them in `metadata.config`. Both layouts are accepted transparently.
    pub fn from_checkpoint_metadata(metadata: &CheckpointMetadata) -> Result<Self> {
        let cfg_reader = ConfigReader::new("langid", &metadata.config);
        let ext_reader = ConfigReader::new("langid", &metadata.extras);

        let num_layers = cfg_reader
            .optional_usize("num_layers")?
            .or(ext_reader.optional_usize("num_layers")?)
            .unwrap_or(2);
        let embedding_dim = cfg_reader
            .optional_usize("embedding_dim")?
            .or(ext_reader.optional_usize("embedding_dim")?)
            .unwrap_or(150);
        let hidden_dim = cfg_reader
            .optional_usize("hidden_dim")?
            .or(ext_reader.optional_usize("hidden_dim")?)
            .unwrap_or(150);
        let dropout = cfg_reader
            .optional_f64("dropout")?
            .or(ext_reader.optional_f64("dropout")?)
            .unwrap_or(0.0);
        let batch_size = cfg_reader
            .optional_usize("batch_size")?
            .or(ext_reader.optional_usize("batch_size")?)
            .unwrap_or(DEFAULT_LANGID_BATCH_SIZE);
        let max_seq_length = if cfg_reader.has_non_null("max_seq_length") {
            cfg_reader.optional_usize("max_seq_length")?
        } else if metadata.config.contains_key("max_seq_length") {
            None
        } else if ext_reader.has_non_null("max_seq_length") {
            ext_reader.optional_usize("max_seq_length")?
        } else {
            Some(DEFAULT_LANGID_MAX_SEQ_LENGTH)
        };
        let clean_text = cfg_reader
            .optional_bool("clean_text")?
            .or(ext_reader.optional_bool("clean_text")?)
            .unwrap_or(false);
        let lang_subset = cfg_reader
            .optional_string_list("lang_subset")?
            .or(ext_reader.optional_string_list("lang_subset")?);

        Ok(Self {
            num_layers,
            embedding_dim,
            hidden_dim,
            dropout,
            batch_size,
            max_seq_length,
            clean_text,
            lang_subset,
        })
    }

    /// Serializes hyperparameters into a checkpoint metadata config map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "num_layers".to_string(),
            CheckpointValue::Int(self.num_layers as i64),
        );
        map.insert(
            "embedding_dim".to_string(),
            CheckpointValue::Int(self.embedding_dim as i64),
        );
        map.insert(
            "hidden_dim".to_string(),
            CheckpointValue::Int(self.hidden_dim as i64),
        );
        map.insert("dropout".to_string(), CheckpointValue::Float(self.dropout));
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        match self.max_seq_length {
            Some(v) => {
                map.insert("max_seq_length".to_string(), CheckpointValue::Int(v as i64));
            }
            None => {
                map.insert("max_seq_length".to_string(), CheckpointValue::Null);
            }
        }
        map.insert(
            "clean_text".to_string(),
            CheckpointValue::Bool(self.clean_text),
        );
        if let Some(ref subset) = self.lang_subset {
            map.insert(
                "lang_subset".to_string(),
                CheckpointValue::List(
                    subset
                        .iter()
                        .map(|s| CheckpointValue::String(s.clone()))
                        .collect(),
                ),
            );
        }
        map
    }
}

/// Single-struct inference and training character-level BiLSTM language identifier.
#[derive(Debug)]
pub struct LangIdModel {
    config: LangIdConfig,
    device: ComputeDevice,
    store: ParamStore,
    char_to_idx: BTreeMap<String, usize>,
    tag_to_idx: BTreeMap<String, usize>,
    idx_to_tag: Vec<String>,
    pad_idx: usize,
    unk_idx: usize,
    char_embeds: Embedding,
    lstm: BiLstm,
    hidden_to_tag: Linear,
    /// Optional class weight vector (`loss_train.weight`) loaded from upstream checkpoints.
    loss_weights: Option<Vec<f32>>,
    /// Precomputed allowed-language boolean mask when `lang_subset` is active.
    allowed_lang_mask: Option<Vec<bool>>,
}

impl LangIdModel {
    /// Initializes a new [`LangIdModel`] with deterministic random weights.
    pub fn new(
        config: LangIdConfig,
        char_to_idx: BTreeMap<String, usize>,
        tag_to_idx: BTreeMap<String, usize>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        Self::new_with_weights(config, char_to_idx, tag_to_idx, None, device, rng)
    }

    /// Initializes a new [`LangIdModel`] with optional per-language cross-entropy class weights.
    pub fn new_with_weights(
        config: LangIdConfig,
        char_to_idx: BTreeMap<String, usize>,
        tag_to_idx: BTreeMap<String, usize>,
        loss_weights: Option<Vec<f32>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if config.num_layers == 0 || config.embedding_dim == 0 || config.hidden_dim == 0 {
            return Err(StanzaError::model(
                "langid",
                "num_layers, embedding_dim, and hidden_dim must all be positive",
            ));
        }

        let pad_idx = *char_to_idx.get(LANGID_PAD_TOKEN).ok_or_else(|| {
            StanzaError::model("langid", "char_to_idx missing required '<PAD>' entry")
        })?;
        let unk_idx = *char_to_idx.get(LANGID_UNK_TOKEN).ok_or_else(|| {
            StanzaError::model("langid", "char_to_idx missing required 'UNK' entry")
        })?;

        let vocab_size = validate_index_map("char_to_idx", &char_to_idx)?;
        let idx_to_tag = build_idx_to_tag(&tag_to_idx)?;
        let tagset_size = idx_to_tag.len();

        if let Some(ref w) = loss_weights
            && w.len() != tagset_size
        {
            return Err(StanzaError::model(
                "langid",
                format!(
                    "loss_train.weight length ({}) does not match tagset_size ({tagset_size})",
                    w.len()
                ),
            ));
        }

        let allowed_lang_mask =
            build_allowed_lang_mask(&idx_to_tag, config.lang_subset.as_deref())?;

        let store = new_param_store(&device);
        let root = store.scope("");

        let char_embeds = Embedding::new(
            &root.push("char_embeds"),
            vocab_size,
            config.embedding_dim,
            Some(pad_idx),
            rng,
        )?;
        let lstm_cfg = LstmConfig::new(config.embedding_dim, config.hidden_dim)
            .with_num_layers(config.num_layers)
            .with_bidirectional(true)
            .with_dropout(0.0);
        let lstm = BiLstm::new(&root.push("lstm"), lstm_cfg, rng)?;
        let hidden_to_tag = Linear::new(
            &root.push("hidden_to_tag"),
            config.hidden_dim * 2,
            tagset_size,
            true,
            rng,
        )?;

        Ok(Self {
            config,
            device,
            store,
            char_to_idx,
            tag_to_idx,
            idx_to_tag,
            pad_idx,
            unk_idx,
            char_embeds,
            lstm,
            hidden_to_tag,
            loss_weights,
            allowed_lang_mask,
        })
    }

    /// Loads a [`LangIdModel`] from a canonical `safetensors` bundle or PyTorch `.pt` checkpoint.
    pub fn load(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
    ) -> Result<Self> {
        Self::load_with_subset(path, device, options, None)
    }

    /// Loads a [`LangIdModel`] from a checkpoint and applies an optional runtime `lang_subset`
    /// override using the `(5-2)` normalized intersection policy.
    pub fn load_with_subset(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
        lang_subset_override: Option<Vec<String>>,
    ) -> Result<Self> {
        let ckpt = load_model_bundle(path, &device, options)?;
        Self::from_checkpoint(&ckpt, device, lang_subset_override)
    }

    /// Constructs a [`LangIdModel`] from an already-loaded [`Checkpoint`].
    pub fn from_checkpoint(
        ckpt: &Checkpoint,
        device: ComputeDevice,
        lang_subset_override: Option<Vec<String>>,
    ) -> Result<Self> {
        let mut config = LangIdConfig::from_checkpoint_metadata(&ckpt.metadata)?;
        if let Some(subset) = lang_subset_override {
            config.lang_subset = Some(subset);
        }

        let char_to_idx = extract_index_map(&ckpt.metadata, "char_to_idx")?;
        let tag_to_idx = extract_index_map(&ckpt.metadata, "tag_to_idx")?;

        let mut filtered_tensors: BTreeMap<String, Tensor> = BTreeMap::new();
        let mut loss_weights: Option<Vec<f32>> = None;

        for (name, tensor) in &ckpt.tensors {
            let clean_name = name
                .strip_prefix("model_state_dict.")
                .unwrap_or(name)
                .to_string();
            if clean_name == "loss_train.weight" {
                loss_weights = Some(tensor.to_vec_f32()?);
                continue;
            }
            filtered_tensors.insert(clean_name, tensor.clone());
        }

        let mut rng = DeterministicRng::from_u64(0);
        let model = Self::new_with_weights(
            config,
            char_to_idx,
            tag_to_idx,
            loss_weights,
            device,
            &mut rng,
        )?;
        model.store.load_tensors(&filtered_tensors, true)?;
        Ok(model)
    }

    /// Exports this [`LangIdModel`] into a canonical `safetensors` bundle [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new().with_model_kind("langid");
        meta.config = self.config.to_checkpoint_map();
        meta.extras.insert(
            "char_to_idx".to_string(),
            index_map_to_checkpoint_value(&self.char_to_idx),
        );
        meta.extras.insert(
            "tag_to_idx".to_string(),
            index_map_to_checkpoint_value(&self.tag_to_idx),
        );

        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(meta);
        for (name, tensor) in self.store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        if let Some(ref weights) = self.loss_weights {
            let w_tensor = Tensor::from_slice_f32(weights, [weights.len()], &self.device)?;
            ckpt.insert_tensor("loss_train.weight", w_tensor);
        }
        Ok(ckpt)
    }

    /// Saves this [`LangIdModel`] as a canonical `safetensors` bundle directory.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Returns the model configuration.
    pub const fn config(&self) -> &LangIdConfig {
        &self.config
    }

    /// Returns the active [`ComputeDevice`].
    pub const fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the underlying [`ParamStore`].
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the character-to-index map (`char_to_idx`).
    pub const fn char_to_idx(&self) -> &BTreeMap<String, usize> {
        &self.char_to_idx
    }

    /// Returns the language-tag-to-index map (`tag_to_idx`).
    pub const fn tag_to_idx(&self) -> &BTreeMap<String, usize> {
        &self.tag_to_idx
    }

    /// Returns the ordered index-to-language-tag table (`idx_to_tag`).
    pub fn idx_to_tag(&self) -> &[String] {
        &self.idx_to_tag
    }

    /// Updates the active `lang_subset` filter using the `(5-2)` normalized intersection policy.
    ///
    /// Returns [`StanzaError::Model`] (`E406`) when `Some(vec![])` is supplied or when the
    /// normalized subset has an empty intersection with the model's language vocabulary.
    pub fn set_lang_subset(&mut self, lang_subset: Option<Vec<String>>) -> Result<()> {
        let mask = build_allowed_lang_mask(&self.idx_to_tag, lang_subset.as_deref())?;
        self.allowed_lang_mask = mask;
        self.config.lang_subset = lang_subset;
        Ok(())
    }

    /// Runs the forward pass on equal-length character ID tensor `char_ids` of shape `[B, T]`
    /// and returns unmasked language logits of shape `[B, num_langs]`.
    pub fn forward(
        &self,
        char_ids: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dims = char_ids.dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
            return Err(StanzaError::model(
                "langid",
                format!(
                    "char_ids must be non-empty 2D [B, T], got shape {}",
                    char_ids.shape()
                ),
            ));
        }
        let embedded = self.char_embeds.forward(char_ids, mode)?;
        let (lstm_out, _) = self.lstm.forward(&embedded, None, mode, rng)?;
        let tag_space = self.hidden_to_tag.forward(&lstm_out, mode)?;
        tag_space.sum_dim(1)
    }

    /// Computes inference logits `[B, num_langs]` with `-inf` applied to languages excluded by
    /// `lang_subset` (mirrors `LangIDBiLSTM.prediction_scores` before argmax).
    pub fn prediction_scores(&self, char_ids: &Tensor) -> Result<Tensor> {
        let logits = self.forward(char_ids, ExecutionMode::Eval, None)?;
        let Some(ref allowed) = self.allowed_lang_mask else {
            return Ok(logits);
        };
        let batch_size = logits.dims()[0];
        let num_langs = self.idx_to_tag.len();
        let mut mask_data = Vec::with_capacity(batch_size * num_langs);
        for _ in 0..batch_size {
            for &is_allowed in allowed {
                mask_data.push(if is_allowed {
                    0.0f32
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
        let mask_t = Tensor::from_slice_f32(&mask_data, [batch_size, num_langs], &self.device)?;
        logits.add(&mask_t)
    }

    /// Encodes a batch of equal-length strings into a `[B, T]` `u32` tensor.
    ///
    /// Empty strings are encoded as a single `<PAD>` token so LSTM execution never fails on
    /// zero-length sequences.
    pub fn encode_equal_length_texts(&self, texts: &[&str]) -> Result<Tensor> {
        if texts.is_empty() {
            return Err(StanzaError::model(
                "langid",
                "encode_equal_length_texts requires at least one text",
            ));
        }
        let mut encoded_rows: Vec<Vec<usize>> = Vec::with_capacity(texts.len());
        let mut expected_len: Option<usize> = None;
        for &text in texts {
            let ids = self.encode_single_text(text);
            if let Some(exp) = expected_len {
                if ids.len() != exp {
                    return Err(StanzaError::model(
                        "langid",
                        format!(
                            "encode_equal_length_texts length mismatch: expected {exp}, got {}",
                            ids.len()
                        ),
                    ));
                }
            } else {
                expected_len = Some(ids.len());
            }
            encoded_rows.push(ids);
        }
        let seq_len = expected_len.unwrap_or(1);
        let mut flat = Vec::with_capacity(texts.len() * seq_len);
        for row in encoded_rows {
            flat.extend(row);
        }
        usize_slice_to_u32_tensor(&flat, [texts.len(), seq_len], &self.device)
    }

    fn encode_single_text(&self, text: &str) -> Vec<usize> {
        let mut ids: Vec<usize> = text
            .chars()
            .map(|c| {
                let mut buf = [0u8; 4];
                let s = c.encode_utf8(&mut buf);
                self.char_to_idx.get(s).copied().unwrap_or(self.unk_idx)
            })
            .collect();
        if ids.is_empty() {
            ids.push(self.pad_idx);
        }
        ids
    }

    /// Predicts language codes for `texts` using the model's configured `clean_text`,
    /// `batch_size`, and `max_seq_length` settings.
    pub fn predict_languages(&self, texts: &[&str]) -> Result<Vec<String>> {
        self.predict_languages_with_options(
            texts,
            self.config.clean_text,
            self.config.batch_size.max(1),
            self.config.max_seq_length,
        )
    }

    /// Predicts language codes for `texts` with explicit preprocessing and batching overrides.
    ///
    /// Texts are optionally cleaned via [`clean_text`], truncated to `max_seq_length` Unicode
    /// scalar values, bucketed deterministically by exact encoded length (empty strings map to
    /// a single `<PAD>` token), scored in batches of at most `batch_size`, and restored to the
    /// original input order.
    pub fn predict_languages_with_options(
        &self,
        texts: &[&str],
        do_clean_text: bool,
        batch_size: usize,
        max_seq_length: Option<usize>,
    ) -> Result<Vec<String>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let eff_batch = batch_size.max(1);

        // Group original indices by encoded character length in deterministic BTreeMap order.
        let mut buckets: BTreeMap<usize, Vec<(usize, Vec<usize>)>> = BTreeMap::new();
        for (orig_idx, &raw_text) in texts.iter().enumerate() {
            let cleaned_owned;
            let text_ref: &str = if do_clean_text {
                cleaned_owned = clean_text(raw_text);
                &cleaned_owned
            } else {
                raw_text
            };
            let mut ids = self.encode_single_text(text_ref);
            if let Some(max_len) = max_seq_length
                && max_len > 0
                && ids.len() > max_len
            {
                ids.truncate(max_len);
            }
            let seq_len = ids.len();
            buckets.entry(seq_len).or_default().push((orig_idx, ids));
        }

        let mut predictions = vec![String::new(); texts.len()];
        let num_langs = self.idx_to_tag.len();

        for (seq_len, entries) in buckets {
            for chunk in entries.chunks(eff_batch) {
                let bsz = chunk.len();
                let mut flat = Vec::with_capacity(bsz * seq_len);
                for (_, ids) in chunk {
                    flat.extend_from_slice(ids);
                }
                let batch_t = usize_slice_to_u32_tensor(&flat, [bsz, seq_len], &self.device)?;
                let scores = self.prediction_scores(&batch_t)?;
                let score_vals = scores.to_vec_f32()?;
                for (row_idx, (orig_idx, _)) in chunk.iter().enumerate() {
                    let start = row_idx * num_langs;
                    let row = &score_vals[start..start + num_langs];
                    let best_idx =
                        argmax_allowed(row, self.allowed_lang_mask.as_deref(), num_langs)?;
                    predictions[*orig_idx] = self.idx_to_tag[best_idx].clone();
                }
            }
        }

        Ok(predictions)
    }

    /// Computes differentiable cross-entropy training loss over equal-length `char_ids` `[B, T]`
    /// and gold language indices `[B]` (respecting optional `loss_train.weight` class weights).
    pub fn forward_loss(
        &self,
        char_ids: &Tensor,
        target_lang_ids: &[i64],
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let logits = self.forward(char_ids, ExecutionMode::Train, rng)?;
        let log_probs = logits.log_softmax(1)?;
        let Some(ref weights) = self.loss_weights else {
            return nll_loss_with_ignore(&log_probs, target_lang_ids, -100);
        };

        let bsz = logits.dims()[0];
        let num_langs = logits.dims()[1];
        if target_lang_ids.len() != bsz {
            return Err(StanzaError::model(
                "langid",
                format!(
                    "target_lang_ids length ({}) does not match batch size ({bsz})",
                    target_lang_ids.len()
                ),
            ));
        }
        let mut row_ids = Vec::with_capacity(bsz);
        let mut class_ids = Vec::with_capacity(bsz);
        let mut sample_weights = Vec::with_capacity(bsz);
        let mut weight_sum = 0.0f64;

        for (row, &tgt) in target_lang_ids.iter().enumerate() {
            if tgt == -100 {
                continue;
            }
            let cls = usize::try_from(tgt).map_err(|_| {
                StanzaError::model("langid", format!("negative target class id {tgt}"))
            })?;
            if cls >= num_langs {
                return Err(StanzaError::model(
                    "langid",
                    format!("target class id {cls} out of bounds for num_langs {num_langs}"),
                ));
            }
            let w = weights[cls];
            row_ids.push(row as u32);
            class_ids.push(cls as u32);
            sample_weights.push(w);
            weight_sum += f64::from(w);
        }

        if row_ids.is_empty() || weight_sum == 0.0 {
            return Tensor::scalar_f32(0.0, &self.device);
        }
        let v = row_ids.len();
        let row_t = Tensor::from_slice_u32(&row_ids, [v], &self.device)?;
        let cls_t = Tensor::from_slice_u32(&class_ids, [v, 1], &self.device)?;
        let w_t = Tensor::from_slice_f32(&sample_weights, [v, 1], &self.device)?;
        let selected = log_probs.index_select(&row_t, 0)?;
        let gathered = selected.gather(&cls_t, 1)?;
        let weighted_nll = gathered.neg()?.mul(&w_t)?.sum_all()?;
        weighted_nll.affine(1.0 / weight_sum, 0.0)
    }
}

fn validate_index_map(name: &str, map: &BTreeMap<String, usize>) -> Result<usize> {
    if map.is_empty() {
        return Err(StanzaError::model(
            "langid",
            format!("{name} must not be empty"),
        ));
    }
    let max_idx = map.values().copied().max().unwrap_or(0);
    let expected_len = max_idx + 1;
    let mut seen = vec![false; expected_len];
    for (token, &idx) in map {
        if seen[idx] {
            return Err(StanzaError::model(
                "langid",
                format!("{name} contains duplicate index {idx} for token '{token}'"),
            ));
        }
        seen[idx] = true;
    }
    Ok(expected_len)
}

fn build_idx_to_tag(tag_to_idx: &BTreeMap<String, usize>) -> Result<Vec<String>> {
    let size = validate_index_map("tag_to_idx", tag_to_idx)?;
    let mut slots: Vec<Option<String>> = vec![None; size];
    for (tag, &idx) in tag_to_idx {
        slots[idx] = Some(tag.clone());
    }
    let mut out = Vec::with_capacity(size);
    for (idx, slot) in slots.into_iter().enumerate() {
        let Some(tag) = slot else {
            return Err(StanzaError::model(
                "langid",
                format!("tag_to_idx is non-contiguous: missing index {idx}"),
            ));
        };
        out.push(tag);
    }
    Ok(out)
}

/// Builds the `(5-2)` normalized intersection mask over `idx_to_tag`.
fn build_allowed_lang_mask(
    idx_to_tag: &[String],
    lang_subset: Option<&[String]>,
) -> Result<Option<Vec<bool>>> {
    let Some(subset) = lang_subset else {
        return Ok(None);
    };
    if subset.is_empty() {
        return Err(StanzaError::model(
            "langid",
            "lang_subset must not be empty when explicitly provided",
        ));
    }

    let mut normalized_requested: BTreeSet<String> = BTreeSet::new();
    for entry in subset {
        let norm = normalize_langid_code(entry)?;
        normalized_requested.insert(norm);
    }

    let mut mask = Vec::with_capacity(idx_to_tag.len());
    let mut allowed_count = 0usize;
    for tag in idx_to_tag {
        let norm_tag = normalize_langid_code(tag).unwrap_or_else(|_| tag.to_lowercase());
        let allowed =
            normalized_requested.contains(&norm_tag) || normalized_requested.contains(tag);
        if allowed {
            allowed_count += 1;
        }
        mask.push(allowed);
    }

    if allowed_count == 0 {
        return Err(StanzaError::model(
            "langid",
            format!(
                "lang_subset {subset:?} has empty intersection with model language vocabulary ({} languages)",
                idx_to_tag.len()
            ),
        ));
    }
    Ok(Some(mask))
}

fn argmax_allowed(
    scores: &[f32],
    allowed_mask: Option<&[bool]>,
    num_langs: usize,
) -> Result<usize> {
    if scores.len() != num_langs || num_langs == 0 {
        return Err(StanzaError::model(
            "langid",
            format!(
                "prediction score width ({}) does not match num_langs ({num_langs})",
                scores.len()
            ),
        ));
    }
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in scores.iter().enumerate() {
        if let Some(mask) = allowed_mask
            && !mask[idx]
        {
            continue;
        }
        let is_better = match best_idx {
            None => true,
            Some(_) => val > best_val,
        };
        if is_better {
            best_idx = Some(idx);
            best_val = val;
        }
    }
    best_idx.ok_or_else(|| {
        StanzaError::model(
            "langid",
            "no allowed candidate language available for argmax",
        )
    })
}

fn extract_index_map(metadata: &CheckpointMetadata, key: &str) -> Result<BTreeMap<String, usize>> {
    let raw = metadata
        .extras
        .get(key)
        .or_else(|| metadata.config.get(key))
        .ok_or_else(|| {
            StanzaError::model(
                "langid",
                format!("checkpoint metadata missing required '{key}' mapping"),
            )
        })?;
    let CheckpointValue::Map(entries) = raw else {
        return Err(StanzaError::model(
            "langid",
            format!("checkpoint metadata '{key}' must be a map"),
        ));
    };
    let mut out = BTreeMap::new();
    for (k, v) in entries {
        match v {
            CheckpointValue::Int(i) if *i >= 0 => {
                let idx = usize::try_from(*i).map_err(|_| {
                    StanzaError::model(
                        "langid",
                        format!("'{key}' index {i} for '{k}' overflows usize"),
                    )
                })?;
                out.insert(k.clone(), idx);
            }
            _ => {
                return Err(StanzaError::model(
                    "langid",
                    format!("'{key}' entry '{k}' must be a non-negative integer"),
                ));
            }
        }
    }
    Ok(out)
}

fn index_map_to_checkpoint_value(map: &BTreeMap<String, usize>) -> CheckpointValue {
    let mut out = BTreeMap::new();
    for (k, &v) in map {
        out.insert(k.clone(), CheckpointValue::Int(v as i64));
    }
    CheckpointValue::Map(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_nn::{Adam, Optimizer, ParityReport, Tolerance, compare_tensor};

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_langid_model() -> LangIdModel {
        let mut char_to_idx = BTreeMap::new();
        char_to_idx.insert(LANGID_PAD_TOKEN.to_string(), 0);
        char_to_idx.insert(LANGID_UNK_TOKEN.to_string(), 1);
        for (i, ch) in "abcdefghijklmnopqrstuvwxyz éàç".chars().enumerate() {
            char_to_idx.insert(ch.to_string(), i + 2);
        }
        let mut tag_to_idx = BTreeMap::new();
        tag_to_idx.insert("en".to_string(), 0);
        tag_to_idx.insert("fr".to_string(), 1);
        tag_to_idx.insert("zh-hans".to_string(), 2);

        let mut cfg = LangIdConfig::new();
        cfg.num_layers = 2;
        cfg.embedding_dim = 8;
        cfg.hidden_dim = 12;

        let mut rng = DeterministicRng::from_u64(2026);
        LangIdModel::new(cfg, char_to_idx, tag_to_idx, ComputeDevice::cpu(), &mut rng).unwrap()
    }

    #[test]
    fn langid_model_is_send_and_sync() {
        assert_send_sync::<LangIdConfig>();
        assert_send_sync::<LangIdModel>();
    }

    #[test]
    fn clean_text_strips_urls_handles_hashtags_punct_and_emoji() {
        let raw = "Hello!! Check https://t.co/Ab12Cd @alice_99 #NLP... 😀🚀 world!";
        let cleaned = clean_text(raw);
        assert!(!cleaned.contains("https://t.co/Ab12Cd"));
        assert!(!cleaned.contains("@alice_99"));
        assert!(!cleaned.contains("#NLP"));
        assert!(!cleaned.contains('!'));
        assert!(!cleaned.contains('.'));
        assert!(!cleaned.contains('😀'));
        assert!(!cleaned.contains('🚀'));
        assert!(cleaned.contains("Hello"));
        assert!(cleaned.contains("Check"));
        assert!(cleaned.contains("world"));

        assert_eq!(clean_text("!!! https://t.co/xyz @bob 😀"), "");
    }

    #[test]
    fn empty_text_and_cleaned_empty_text_predict_deterministically() {
        let mut model = sample_langid_model();
        model.config.clean_text = true;
        let preds = model.predict_languages(&["", "!!! @user 😀"]).unwrap();
        assert_eq!(preds.len(), 2);
        assert_eq!(preds[0], preds[1]);
        assert!(model.idx_to_tag().contains(&preds[0]));
    }

    #[test]
    fn lang_subset_5_2_intersection_masking_and_e406_rejection() {
        let mut model = sample_langid_model();

        // Explicit empty subset -> E406.
        let err_empty = model
            .set_lang_subset(Some(vec![]))
            .expect_err("empty lang_subset must fail with E406");
        assert_eq!(err_empty.code(), "E406");

        // Disjoint subset -> E406.
        let err_disjoint = model
            .set_lang_subset(Some(vec!["de".to_string(), "es".to_string()]))
            .expect_err("disjoint lang_subset must fail with E406");
        assert_eq!(err_disjoint.code(), "E406");

        // Intersection with alias ("zh" -> "zh-hans") and unknown ("de") succeeds and restricts to "zh-hans".
        model
            .set_lang_subset(Some(vec!["zh".to_string(), "de".to_string()]))
            .unwrap();
        let preds = model.predict_languages(&["hello world", ""]).unwrap();
        assert_eq!(preds, vec!["zh-hans".to_string(), "zh-hans".to_string()]);
    }

    #[test]
    fn langid_bundle_roundtrip_parity_and_training_step() {
        let model = sample_langid_model();
        let batch = model
            .encode_equal_length_texts(&["hello", "salut"])
            .unwrap();
        let logits_before = model.forward(&batch, ExecutionMode::Eval, None).unwrap();

        let dir = std::env::temp_dir().join(format!("stanza_langid_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        model.save(&dir).unwrap();
        let reloaded =
            LangIdModel::load(&dir, ComputeDevice::cpu(), &CheckpointLoadOptions::new()).unwrap();
        let logits_after = reloaded.forward(&batch, ExecutionMode::Eval, None).unwrap();

        let mut report = ParityReport::new();
        report.insert(
            compare_tensor(
                "langid.logits",
                &logits_before,
                &logits_after,
                Tolerance::forward_f32(),
            )
            .unwrap(),
        );
        assert!(report.all_passed(), "parity report failed: {report:?}");

        // Training step: forward_loss + backward + Adam step.
        let before_w = model
            .param_store()
            .export_tensors()
            .unwrap()
            .get("hidden_to_tag.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let loss = model.forward_loss(&batch, &[0, 1], None).unwrap();
        let loss_val = loss.to_scalar_f32().unwrap();
        assert!(loss_val.is_finite() && loss_val >= 0.0);
        let grads = loss.backward().unwrap();
        let mut optim = Adam::new(1e-2).unwrap();
        optim.step(model.param_store(), &grads).unwrap();
        let after_w = model
            .param_store()
            .export_tensors()
            .unwrap()
            .get("hidden_to_tag.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_ne!(before_w, after_w);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
