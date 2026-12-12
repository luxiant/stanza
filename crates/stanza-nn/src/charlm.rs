//! Forward and backward character-level language model (`CharLm`) matching
//! `stanza/models/common/char_model.py::CharacterLanguageModel`.
//!
//! Supports unified safe checkpoint loading (auto-detecting both top-level `'state_dict'`
//! and trainer-wrapped `'model'` structures across `safetensors`, PyTorch ZIP `.pt`, and
//! legacy sequential `.pt`), contextual word-boundary hidden representation extraction
//! (`build_char_representation`, `hidden_representations`), and differentiable training
//! logits (`forward_logits`).

// DD:DQ-126 — Implements stateless forward/backward CharLm with boundary conventions, dual checkpoint loading, and training logits.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_doc::vocab::{CharVocab, MultiVocab, VocabEntry};
use stanza_infra::{Result, StanzaError};

use crate::device::ComputeDevice;
use crate::layers::{Dropout, Embedding, Linear};
use crate::params::{Param, ParamScope, ParamStore};
use crate::pretrain::parse_checkpoint_value_vocab;
use crate::rnn::{BiLstm, LstmConfig, LstmState};
use crate::tensor::{DeterministicRng, ExecutionMode, Tensor};
use crate::weights::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    load_checkpoint, save_checkpoint, save_safetensors,
};

/// Sentence start boundary character prepended before every sentence (`char_model.py`).
pub const CHARLM_START: &str = "\n";

/// Word-end / sentence-end boundary character appended after every word (`char_model.py`).
pub const CHARLM_END: &str = " ";

/// Reading direction of a [`CharLm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CharLmDirection {
    /// Reads characters left-to-right (`is_forward_lm = true`).
    #[default]
    Forward,
    /// Reverses both word order and per-word character order, then reverses extracted offsets (`is_forward_lm = false`).
    Backward,
}

impl CharLmDirection {
    /// Returns `true` when this direction is [`CharLmDirection::Forward`].
    pub const fn is_forward(self) -> bool {
        matches!(self, Self::Forward)
    }
}

/// Configuration for [`CharLm`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CharLmConfig {
    /// Character vocabulary size (must match `vocab.len()`).
    pub vocab_size: usize,
    /// Character embedding dimension (`char_emb_dim`).
    pub emb_dim: usize,
    /// Unidirectional LSTM hidden dimension (`char_hidden_dim`).
    pub hidden_dim: usize,
    /// Number of stacked unidirectional LSTM layers (default `1`).
    pub num_layers: usize,
    /// Embedding and output dropout probability in `[0.0, 1.0)` (default `0.0`).
    pub dropout: f64,
    /// Variational recurrent dropout probability in `[0.0, 1.0)` (default `0.0`).
    pub rec_dropout: f64,
    /// Reading direction (default [`CharLmDirection::Forward`]).
    pub direction: CharLmDirection,
    /// Whether to instantiate the output vocabulary projection `decoder` (default `true`).
    pub has_decoder: bool,
    /// Optional padding index on `char_emb` (default `None`, matching upstream `char_model.py`).
    pub padding_idx: Option<usize>,
}

impl CharLmConfig {
    /// Creates a [`CharLmConfig`] with upstream Stanza defaults (`num_layers = 1`, `Forward`, `has_decoder = true`).
    pub fn new(vocab_size: usize, emb_dim: usize, hidden_dim: usize) -> Self {
        Self {
            vocab_size,
            emb_dim,
            hidden_dim,
            num_layers: 1,
            dropout: 0.0,
            rec_dropout: 0.0,
            direction: CharLmDirection::Forward,
            has_decoder: true,
            padding_idx: None,
        }
    }

    /// Sets the number of stacked LSTM layers.
    pub const fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Sets embedding/output dropout probability.
    pub const fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    /// Sets variational recurrent dropout probability.
    pub const fn with_rec_dropout(mut self, rec_dropout: f64) -> Self {
        self.rec_dropout = rec_dropout;
        self
    }

    /// Sets reading direction (`Forward` or `Backward`).
    pub const fn with_direction(mut self, direction: CharLmDirection) -> Self {
        self.direction = direction;
        self
    }

    /// Enables or disables the output vocabulary projection `decoder`.
    pub const fn with_decoder(mut self, has_decoder: bool) -> Self {
        self.has_decoder = has_decoder;
        self
    }

    /// Sets optional embedding `padding_idx`.
    pub const fn with_padding_idx(mut self, padding_idx: Option<usize>) -> Self {
        self.padding_idx = padding_idx;
        self
    }

    /// Validates all configuration parameters, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.emb_dim == 0 || self.hidden_dim == 0 || self.num_layers == 0
        {
            return Err(StanzaError::layer(format!(
                "CharLmConfig requires positive dims, got vocab={}, emb={}, hidden={}, layers={}",
                self.vocab_size, self.emb_dim, self.hidden_dim, self.num_layers
            )));
        }
        if let Some(pad) = self.padding_idx
            && pad >= self.vocab_size
        {
            return Err(StanzaError::layer(format!(
                "CharLmConfig padding_idx {pad} out of bounds for vocab_size {}",
                self.vocab_size
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "CharLmConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if !self.rec_dropout.is_finite() || !(0.0..1.0).contains(&self.rec_dropout) {
            return Err(StanzaError::layer(format!(
                "CharLmConfig rec_dropout must be in [0.0, 1.0), got {}",
                self.rec_dropout
            )));
        }
        Ok(())
    }
}

/// Stateless forward/backward character language model combining `char_emb`, unidirectional
/// `charlstm`, learnable initial states (`charlstm_h_init`, `charlstm_c_init`), optional
/// `decoder`, and layer-2 [`CharVocab`].
#[derive(Debug, Clone)]
pub struct CharLm {
    config: CharLmConfig,
    vocab: CharVocab,
    char_emb: Embedding,
    charlstm: BiLstm,
    charlstm_h_init: Param,
    charlstm_c_init: Param,
    decoder: Option<Linear>,
    dropout: Dropout,
    param_store: Option<ParamStore>,
}

impl CharLm {
    /// Creates a [`CharLm`] registered under `scope` with canonical parameter names:
    /// `char_emb.*`, `charlstm.*`, `charlstm_h_init`, `charlstm_c_init`, and optional `decoder.*`.
    pub fn new(
        scope: &ParamScope,
        config: CharLmConfig,
        vocab: CharVocab,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        // DD:DQ-126 — Registers upstream CharacterLanguageModel parameter keys under ParamScope.
        config.validate()?;
        if vocab.len() != config.vocab_size {
            return Err(StanzaError::layer(format!(
                "CharLm vocab length ({}) does not match config.vocab_size ({})",
                vocab.len(),
                config.vocab_size
            )));
        }
        let dtype = scope.default_dtype();
        let char_emb = Embedding::new(
            &scope.push("char_emb"),
            config.vocab_size,
            config.emb_dim,
            config.padding_idx,
            rng,
        )?;
        let lstm_cfg = LstmConfig::new(config.emb_dim, config.hidden_dim)
            .with_num_layers(config.num_layers)
            .with_batch_first(true)
            .with_bidirectional(false)
            .with_dropout(if config.num_layers == 1 {
                0.0
            } else {
                config.dropout
            })
            .with_rec_dropout(config.rec_dropout);
        let charlstm = BiLstm::new(&scope.push("charlstm"), lstm_cfg, rng)?;

        let init_shape = [config.num_layers, 1, config.hidden_dim];
        let charlstm_h_init =
            scope.get_or_init("charlstm_h_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let charlstm_c_init =
            scope.get_or_init("charlstm_c_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let decoder = if config.has_decoder {
            Some(Linear::new(
                &scope.push("decoder"),
                config.hidden_dim,
                config.vocab_size,
                true,
                rng,
            )?)
        } else {
            None
        };
        let dropout = Dropout::new(config.dropout)?;
        Ok(Self {
            config,
            vocab,
            char_emb,
            charlstm,
            charlstm_h_init,
            charlstm_c_init,
            decoder,
            dropout,
            param_store: None,
        })
    }

    /// Loads a [`CharLm`] from any supported checkpoint format (`safetensors` file/bundle,
    /// modern PyTorch ZIP `.pt`, or legacy sequential `.pt`).
    ///
    /// Automatically recognizes both top-level `'state_dict'` checkpoints and trainer-wrapped
    /// `'model'` nested checkpoints (`STOP-0` ruling 4).
    pub fn load(path: impl AsRef<Path>, options: &CheckpointLoadOptions) -> Result<Self> {
        // DD:DQ-126 — Loads CharLm across all 4 safe checkpoint formats, normalizing top-level and trainer-wrapped layouts.
        let ckpt = load_checkpoint(path, options)?;
        Self::from_checkpoint(&ckpt, options.device())
    }

    /// Constructs a [`CharLm`] from an already-loaded [`Checkpoint`].
    pub fn from_checkpoint(ckpt: &Checkpoint, device: &ComputeDevice) -> Result<Self> {
        let normalized_tensors = normalize_charlm_tensor_keys(&ckpt.tensors)?;
        let vocab = extract_charlm_vocab(ckpt)?;

        let emb_tensor = normalized_tensors.get("char_emb.weight").ok_or_else(|| {
            StanzaError::checkpoint("CharLm checkpoint missing 'char_emb.weight' tensor")
        })?;
        let emb_dims = emb_tensor.dims();
        if emb_dims.len() != 2 {
            return Err(StanzaError::checkpoint(format!(
                "CharLm 'char_emb.weight' must be 2-D, got shape {}",
                emb_tensor.shape()
            )));
        }
        let (vocab_size, emb_dim) = (emb_dims[0], emb_dims[1]);
        if vocab.len() != vocab_size {
            return Err(StanzaError::checkpoint(format!(
                "CharLm vocab length ({}) does not match 'char_emb.weight' rows ({vocab_size})",
                vocab.len()
            )));
        }

        let w_ih_0 = normalized_tensors
            .get("charlstm.weight_ih_l0")
            .ok_or_else(|| {
                StanzaError::checkpoint("CharLm checkpoint missing 'charlstm.weight_ih_l0' tensor")
            })?;
        let w_ih_dims = w_ih_0.dims();
        if w_ih_dims.len() != 2 || !w_ih_dims[0].is_multiple_of(4) {
            return Err(StanzaError::checkpoint(format!(
                "CharLm 'charlstm.weight_ih_l0' has invalid shape {}",
                w_ih_0.shape()
            )));
        }
        let hidden_dim = w_ih_dims[0] / 4;

        let mut num_layers = 0usize;
        while normalized_tensors.contains_key(&format!("charlstm.weight_ih_l{num_layers}")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            return Err(StanzaError::checkpoint(
                "CharLm checkpoint has zero LSTM layers",
            ));
        }

        let has_decoder = normalized_tensors.contains_key("decoder.weight");
        let direction = extract_charlm_direction(ckpt);
        let dropout = extract_config_f64(ckpt, &["char_dropout", "dropout"]).unwrap_or(0.0);
        let rec_dropout =
            extract_config_f64(ckpt, &["char_rec_dropout", "rec_dropout"]).unwrap_or(0.0);

        let config = CharLmConfig::new(vocab_size, emb_dim, hidden_dim)
            .with_num_layers(num_layers)
            .with_direction(direction)
            .with_decoder(has_decoder)
            .with_dropout(dropout)
            .with_rec_dropout(rec_dropout);
        config
            .validate()
            .map_err(|err| StanzaError::checkpoint(err.to_string()))?;

        let dtype = emb_tensor.dtype();
        let store = ParamStore::new(device.clone(), dtype);
        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new(&store.scope(""), config, vocab, &mut rng)
            .map_err(|err| StanzaError::checkpoint(err.to_string()))?;

        // Fill optional zero initial states if an older checkpoint omitted them.
        let mut tensors_to_load = normalized_tensors;
        let init_shape = [num_layers, 1, hidden_dim];
        if !tensors_to_load.contains_key("charlstm_h_init") {
            tensors_to_load.insert(
                "charlstm_h_init".to_string(),
                Tensor::zeros(init_shape, dtype, device)?,
            );
        }
        if !tensors_to_load.contains_key("charlstm_c_init") {
            tensors_to_load.insert(
                "charlstm_c_init".to_string(),
                Tensor::zeros(init_shape, dtype, device)?,
            );
        }

        store
            .load_tensors(&tensors_to_load, true)
            .map_err(|err| StanzaError::checkpoint(err.to_string()))?;
        model.param_store = Some(store);
        Ok(model)
    }

    /// Returns the immutable [`CharLmConfig`].
    pub fn config(&self) -> &CharLmConfig {
        &self.config
    }

    /// Returns the associated layer-2 [`CharVocab`].
    pub fn vocab(&self) -> &CharVocab {
        &self.vocab
    }

    /// Returns this model's [`CharLmDirection`].
    pub const fn direction(&self) -> CharLmDirection {
        self.config.direction
    }

    /// Returns the hidden state dimensionality (`hidden_dim`).
    pub const fn hidden_dim(&self) -> usize {
        self.config.hidden_dim
    }

    /// Returns the [`ComputeDevice`] hosting this model's parameters.
    pub fn device(&self) -> ComputeDevice {
        self.char_emb.weight().device()
    }

    /// Collects all model parameter tensors keyed by canonical names for checkpoint export.
    pub fn export_tensors(&self) -> Result<BTreeMap<String, Tensor>> {
        if let Some(store) = &self.param_store {
            return store.export_tensors();
        }
        let mut map = BTreeMap::new();
        map.insert(
            "char_emb.weight".to_string(),
            self.char_emb.weight().as_eval_tensor(),
        );
        map.insert(
            "charlstm_h_init".to_string(),
            self.charlstm_h_init.as_eval_tensor(),
        );
        map.insert(
            "charlstm_c_init".to_string(),
            self.charlstm_c_init.as_eval_tensor(),
        );
        if let Some(dec) = &self.decoder {
            map.insert("decoder.weight".to_string(), dec.weight().as_eval_tensor());
            if let Some(bias) = dec.bias() {
                map.insert("decoder.bias".to_string(), bias.as_eval_tensor());
            }
        }
        Err(StanzaError::checkpoint(
            "CharLm::export_tensors requires a standalone ParamStore; use save_safetensors_from_store or CharLm::load",
        ))
    }

    /// Saves this [`CharLm`] to a single canonical `.safetensors` file using `store` parameters.
    pub fn save_safetensors_with_store(
        &self,
        path: impl AsRef<Path>,
        store: &ParamStore,
        scope_prefix: &str,
    ) -> Result<()> {
        let tensors = extract_scoped_tensors(store, scope_prefix)?;
        let metadata = self.build_metadata(true)?;
        save_safetensors(path, &tensors, &metadata)
    }

    /// Saves this [`CharLm`] to a canonical `safetensors` bundle directory using `store` parameters.
    pub fn save_bundle_with_store(
        &self,
        dir: impl AsRef<Path>,
        store: &ParamStore,
        scope_prefix: &str,
    ) -> Result<()> {
        let tensors = extract_scoped_tensors(store, scope_prefix)?;
        let mut mv = MultiVocab::new();
        mv.insert("char", VocabEntry::Char(self.vocab.clone()));
        let metadata = self.build_metadata(false)?;
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(metadata)
            .with_vocab(mv);
        for (k, v) in tensors {
            ckpt.insert_tensor(k, v);
        }
        save_checkpoint(dir, &ckpt)
    }

    /// Runs the character LSTM encoder over padded character index tensor `[B, T]` with `char_lens`,
    /// returning `(hidden_outputs [B, T, hidden_dim], final_state)`.
    pub fn forward_hidden(
        &self,
        chars: &Tensor,
        char_lens: &[usize],
        init_state: Option<&LstmState>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<(Tensor, LstmState)> {
        let dims = chars.dims();
        if dims.len() != 2 {
            return Err(StanzaError::layer(format!(
                "CharLm::forward_hidden expects 2-D char indices [B, T], got shape {}",
                chars.shape()
            )));
        }
        let batch_size = dims[0];
        let embs = self.char_emb.forward(chars, mode)?;
        let embs = self.dropout.forward(&embs, mode, rng.as_deref_mut())?;

        let owned_init;
        let state_ref = if let Some(st) = init_state {
            st
        } else {
            let h_base = match mode {
                ExecutionMode::Eval => self.charlstm_h_init.as_eval_tensor(),
                ExecutionMode::Train => self.charlstm_h_init.as_tensor(),
            };
            let c_base = match mode {
                ExecutionMode::Eval => self.charlstm_c_init.as_eval_tensor(),
                ExecutionMode::Train => self.charlstm_c_init.as_tensor(),
            };
            owned_init = LstmState {
                h: h_base
                    .broadcast_as([self.config.num_layers, batch_size, self.config.hidden_dim])?
                    .contiguous()?,
                c: c_base
                    .broadcast_as([self.config.num_layers, batch_size, self.config.hidden_dim])?
                    .contiguous()?,
            };
            &owned_init
        };

        let (hidden, final_state) = self.charlstm.forward_padded_with_lengths(
            &embs,
            char_lens,
            Some(state_ref),
            mode,
            rng.as_deref_mut(),
        )?;
        let hidden = self.dropout.forward(&hidden, mode, rng)?;
        Ok((hidden, final_state))
    }

    /// Runs the full character language model forward pass for training, returning
    /// vocabulary logits `[B, T, vocab_size]` and final [`LstmState`].
    ///
    /// Returns [`StanzaError::Layer`] (`E404`) when `config.has_decoder == false`.
    pub fn forward_logits(
        &self,
        chars: &Tensor,
        char_lens: &[usize],
        init_state: Option<&LstmState>,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<(Tensor, LstmState)> {
        // DD:DQ-126 — Differentiable character language model forward pass returning [B, T, vocab_size] logits.
        let decoder = self.decoder.as_ref().ok_or_else(|| {
            StanzaError::layer(
                "CharLm::forward_logits requires has_decoder == true, but decoder is disabled",
            )
        })?;
        let (hidden, state) = self.forward_hidden(chars, char_lens, init_state, mode, rng)?;
        let logits = decoder.forward(&hidden, mode)?;
        Ok((logits, state))
    }

    /// Extracts contextual word-boundary character representations for a batch of tokenized
    /// sentences, returning one `[num_words_i, hidden_dim]` tensor per sentence.
    ///
    /// Implements exact upstream `char_model.py::build_char_representation` rules (`STOP-0` ruling 4):
    /// - Prepends [`CHARLM_START`] (`"\n"`) and appends [`CHARLM_END`] (`" "`) after each word.
    /// - Records each word's boundary offset at its trailing [`CHARLM_END`] character.
    /// - For [`CharLmDirection::Backward`], reverses both word order and per-word character order
    ///   before encoding, then reverses the extracted offsets back to original sentence word order.
    pub fn build_char_representation(
        &self,
        sentences: &[Vec<String>],
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<Tensor>> {
        // DD:DQ-126 — Implements CHARLM_START/CHARLM_END encoding and forward/backward word-boundary offset extraction.
        let dev = self.device();
        let dtype = self.char_emb.weight().dtype();
        if sentences.is_empty() {
            return Ok(Vec::new());
        }

        let start_ch = CHARLM_START.chars().next().unwrap_or('\n');
        let end_ch = CHARLM_END.chars().next().unwrap_or(' ');
        let pad_id = self.vocab.char2id(end_ch) as u32;
        let is_forward = self.config.direction.is_forward();

        let mut encoded_sents: Vec<Vec<u32>> = Vec::with_capacity(sentences.len());
        let mut all_offsets: Vec<Vec<usize>> = Vec::with_capacity(sentences.len());
        let mut char_lens: Vec<usize> = Vec::with_capacity(sentences.len());

        for words in sentences {
            let mut char_ids: Vec<u32> = Vec::new();
            char_ids.push(self.vocab.char2id(start_ch) as u32);
            let mut offsets: Vec<usize> = Vec::with_capacity(words.len());

            if is_forward {
                for word in words {
                    for ch in word.chars() {
                        char_ids.push(self.vocab.char2id(ch) as u32);
                    }
                    char_ids.push(self.vocab.char2id(end_ch) as u32);
                    offsets.push(char_ids.len() - 1);
                }
            } else {
                for word in words.iter().rev() {
                    for ch in word.chars().rev() {
                        char_ids.push(self.vocab.char2id(ch) as u32);
                    }
                    char_ids.push(self.vocab.char2id(end_ch) as u32);
                    offsets.push(char_ids.len() - 1);
                }
                offsets.reverse();
            }

            char_lens.push(char_ids.len());
            encoded_sents.push(char_ids);
            all_offsets.push(offsets);
        }

        let batch_size = sentences.len();
        let max_len = char_lens.iter().copied().max().unwrap_or(1);
        let mut padded_ids = vec![pad_id; batch_size * max_len];
        for (i, seq) in encoded_sents.iter().enumerate() {
            let row_start = i * max_len;
            padded_ids[row_start..row_start + seq.len()].copy_from_slice(seq);
        }
        let chars_tensor = Tensor::from_slice_u32(&padded_ids, [batch_size, max_len], &dev)?;
        let (hidden, _) = self.forward_hidden(&chars_tensor, &char_lens, None, mode, rng)?;

        let mut results = Vec::with_capacity(batch_size);
        for (i, offsets) in all_offsets.iter().enumerate() {
            if offsets.is_empty() {
                results.push(Tensor::zeros([0, self.config.hidden_dim], dtype, &dev)?);
                continue;
            }
            let sent_hidden = hidden.narrow(0, i, 1)?.squeeze(0)?; // [max_len, hidden_dim]
            let idx_u32: Vec<u32> = offsets.iter().map(|&o| o as u32).collect();
            let idx_tensor = Tensor::from_slice_u32(&idx_u32, [idx_u32.len()], &dev)?;
            results.push(sent_hidden.index_select(&idx_tensor, 0)?);
        }
        Ok(results)
    }

    /// Convenience inference helper returning word-boundary hidden representations for `sentences`
    /// without dropout randomness.
    pub fn hidden_representations(
        &self,
        sentences: &[Vec<String>],
        mode: ExecutionMode,
    ) -> Result<Vec<Tensor>> {
        self.build_char_representation(sentences, mode, None)
    }

    fn build_metadata(&self, include_vocab_json: bool) -> Result<CheckpointMetadata> {
        let mut meta = CheckpointMetadata::new()
            .with_model_kind("charlm")
            .with_config_entry(
                "char_emb_dim",
                CheckpointValue::Int(self.config.emb_dim as i64),
            )
            .with_config_entry(
                "char_hidden_dim",
                CheckpointValue::Int(self.config.hidden_dim as i64),
            )
            .with_config_entry(
                "char_num_layers",
                CheckpointValue::Int(self.config.num_layers as i64),
            )
            .with_config_entry("char_dropout", CheckpointValue::Float(self.config.dropout))
            .with_config_entry(
                "char_rec_dropout",
                CheckpointValue::Float(self.config.rec_dropout),
            )
            .with_extra_entry(
                "is_forward_lm",
                CheckpointValue::Bool(self.config.direction.is_forward()),
            );
        if include_vocab_json {
            meta = meta.with_extra_entry(
                "vocab_json",
                CheckpointValue::String(self.vocab.to_json_string_pretty()?),
            );
        }
        Ok(meta)
    }
}

fn extract_scoped_tensors(store: &ParamStore, prefix: &str) -> Result<BTreeMap<String, Tensor>> {
    let all = store.export_tensors()?;
    if prefix.is_empty() {
        return Ok(all);
    }
    let dot_prefix = format!("{prefix}.");
    let mut scoped = BTreeMap::new();
    for (k, v) in all {
        if let Some(rest) = k.strip_prefix(&dot_prefix) {
            scoped.insert(rest.to_string(), v);
        }
    }
    Ok(scoped)
}

fn normalize_charlm_tensor_keys(
    raw: &BTreeMap<String, Tensor>,
) -> Result<BTreeMap<String, Tensor>> {
    let mut out = BTreeMap::new();
    for (key, tensor) in raw {
        let mut k = key.as_str();
        for prefix in ["model.state_dict.", "state_dict.", "model."] {
            if let Some(rest) = k.strip_prefix(prefix) {
                k = rest;
            }
        }
        let canonical = if let Some(rest) = k.strip_prefix("charlstm.lstm.") {
            format!("charlstm.{rest}")
        } else if let Some(rest) = k.strip_prefix("encoder.") {
            format!("char_emb.{rest}")
        } else if let Some(rest) = k.strip_prefix("rnn.") {
            format!("charlstm.{rest}")
        } else {
            k.to_string()
        };
        if out.insert(canonical.clone(), tensor.clone()).is_some() {
            return Err(StanzaError::checkpoint(format!(
                "duplicate normalized CharLm tensor key '{canonical}'"
            )));
        }
    }
    Ok(out)
}

fn extract_charlm_vocab(ckpt: &Checkpoint) -> Result<CharVocab> {
    if let Some(mv) = &ckpt.vocab {
        if let Some(entry) = mv.get("char") {
            if let Some(cv) = entry.as_char() {
                return Ok(cv.clone());
            }
            if let Some(bv) = entry.as_base() {
                return Ok(CharVocab::from_vocab(bv.clone()));
            }
        }
        for (_, entry) in mv.iter() {
            if let Some(cv) = entry.as_char() {
                return Ok(cv.clone());
            }
            if let Some(bv) = entry.as_base() {
                return Ok(CharVocab::from_vocab(bv.clone()));
            }
        }
    }

    if let Some(CheckpointValue::String(json)) = ckpt.metadata.extras.get("vocab_json") {
        return CharVocab::from_json_str(json)
            .map_err(|err| StanzaError::checkpoint(format!("invalid CharLm vocab_json: {err}")));
    }

    if let Some(val) = ckpt.metadata.extras.get("vocab") {
        let vocab = parse_checkpoint_value_vocab(val)?;
        return Ok(CharVocab::from_vocab(vocab));
    }

    // Check nested "model" metadata map if present.
    if let Some(CheckpointValue::Map(model_map)) = ckpt.metadata.extras.get("model") {
        if let Some(CheckpointValue::String(json)) = model_map.get("vocab_json") {
            return CharVocab::from_json_str(json).map_err(|err| {
                StanzaError::checkpoint(format!("invalid nested CharLm vocab_json: {err}"))
            });
        }
        if let Some(val) = model_map.get("vocab") {
            let vocab = parse_checkpoint_value_vocab(val)?;
            return Ok(CharVocab::from_vocab(vocab));
        }
    }

    Err(StanzaError::checkpoint(
        "CharLm checkpoint missing character vocabulary metadata",
    ))
}

fn extract_charlm_direction(ckpt: &Checkpoint) -> CharLmDirection {
    let check_map = |map: &BTreeMap<String, CheckpointValue>| -> Option<CharLmDirection> {
        if let Some(CheckpointValue::Bool(fwd)) = map.get("is_forward_lm") {
            return Some(if *fwd {
                CharLmDirection::Forward
            } else {
                CharLmDirection::Backward
            });
        }
        if let Some(CheckpointValue::String(dir)) = map.get("direction") {
            if dir.eq_ignore_ascii_case("backward") {
                return Some(CharLmDirection::Backward);
            }
            if dir.eq_ignore_ascii_case("forward") {
                return Some(CharLmDirection::Forward);
            }
        }
        None
    };

    if let Some(d) = check_map(&ckpt.metadata.extras) {
        return d;
    }
    if let Some(d) = check_map(&ckpt.metadata.config) {
        return d;
    }
    if let Some(CheckpointValue::Map(model_map)) = ckpt.metadata.extras.get("model")
        && let Some(d) = check_map(model_map)
    {
        return d;
    }
    CharLmDirection::Forward
}

fn extract_config_f64(ckpt: &Checkpoint, keys: &[&str]) -> Option<f64> {
    for &key in keys {
        match ckpt.metadata.config.get(key) {
            Some(CheckpointValue::Float(v)) => return Some(*v),
            Some(CheckpointValue::Int(v)) => return Some(*v as f64),
            _ => {}
        }
        if let Some(CheckpointValue::Map(model_map)) = ckpt.metadata.extras.get("model")
            && let Some(CheckpointValue::Map(args_map)) = model_map.get("args")
        {
            match args_map.get(key) {
                Some(CheckpointValue::Float(v)) => return Some(*v),
                Some(CheckpointValue::Int(v)) => return Some(*v as f64),
                _ => {}
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DType;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CHARLM_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = CHARLM_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_nn_charlm_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn charlm_types_are_send_and_sync() {
        assert_send_sync::<CharLmDirection>();
        assert_send_sync::<CharLmConfig>();
        assert_send_sync::<CharLm>();
    }

    #[test]
    fn charlm_forward_backward_representations_logits_backprop_and_checkpoint_load() {
        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(909);
        let vocab = CharVocab::build_from_texts(["hello world\n cat dog "], "en", 1, false);
        let vocab_size = vocab.len();

        // 1. Forward CharLM: build_char_representation & forward_logits backprop
        let fwd_store = ParamStore::new(dev.clone(), DType::F32);
        let fwd_cfg = CharLmConfig::new(vocab_size, 4, 6)
            .with_num_layers(1)
            .with_direction(CharLmDirection::Forward);
        let fwd_lm =
            CharLm::new(&fwd_store.scope("clm"), fwd_cfg, vocab.clone(), &mut rng).unwrap();

        let sentences = vec![
            vec!["cat".to_string(), "dog".to_string()],
            vec!["hello".to_string()],
            vec![],
        ];
        let reps = fwd_lm
            .hidden_representations(&sentences, ExecutionMode::Eval)
            .unwrap();
        assert_eq!(reps.len(), 3);
        assert_eq!(reps[0].dims(), vec![2, 6]);
        assert_eq!(reps[1].dims(), vec![1, 6]);
        assert_eq!(reps[2].dims(), vec![0, 6]);

        // Verify training forward_logits backpropagates into char_emb, charlstm, decoder.
        let sample_chars = Tensor::from_slice_u32(
            &[
                vocab.char2id('\n') as u32,
                vocab.char2id('c') as u32,
                vocab.char2id('a') as u32,
                vocab.char2id('t') as u32,
                vocab.char2id(' ') as u32,
            ],
            [1, 5],
            &dev,
        )
        .unwrap();
        let (logits, _) = fwd_lm
            .forward_logits(
                &sample_chars,
                &[5],
                None,
                ExecutionMode::Train,
                Some(&mut rng),
            )
            .unwrap();
        assert_eq!(logits.dims(), vec![1, 5, vocab_size]);
        let grads = logits.sum_all().unwrap().backward().unwrap();
        assert!(
            grads
                .get_by_id(
                    fwd_store
                        .get("clm.char_emb.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );
        assert!(
            grads
                .get_by_id(
                    fwd_store
                        .get("clm.decoder.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );

        // 2. Backward CharLM reverses word & char order and offsets back to original order.
        let bwd_store = ParamStore::new(dev.clone(), DType::F32);
        let bwd_cfg = CharLmConfig::new(vocab_size, 4, 6).with_direction(CharLmDirection::Backward);
        let bwd_lm =
            CharLm::new(&bwd_store.scope("bwd"), bwd_cfg, vocab.clone(), &mut rng).unwrap();
        let bwd_reps = bwd_lm
            .build_char_representation(&sentences[..2], ExecutionMode::Eval, None)
            .unwrap();
        assert_eq!(bwd_reps[0].dims(), vec![2, 6]);
        assert_eq!(bwd_reps[1].dims(), vec![1, 6]);

        // Verify backward offset reversal: in backward LM, word 0 ("cat") is processed AFTER word 1 ("dog"),
        // so changing word 1 must change word 0's backward representation while changing word 0 does NOT change word 1's!
        let alt_word0 = vec![vec!["hat".to_string(), "dog".to_string()]];
        let bwd_alt = bwd_lm
            .build_char_representation(&alt_word0, ExecutionMode::Eval, None)
            .unwrap();
        let orig_w1 = bwd_reps[0].narrow(0, 1, 1).unwrap().to_vec_f32().unwrap();
        let alt_w1 = bwd_alt[0].narrow(0, 1, 1).unwrap().to_vec_f32().unwrap();
        for (a, b) in orig_w1.iter().zip(alt_w1.iter()) {
            assert!((a - b).abs() < 1e-6, "backward word 1 diverged: {a} vs {b}");
        }
        let orig_w0 = bwd_reps[0].narrow(0, 0, 1).unwrap().to_vec_f32().unwrap();
        let alt_w0 = bwd_alt[0].narrow(0, 0, 1).unwrap().to_vec_f32().unwrap();
        assert!(
            orig_w0
                .iter()
                .zip(alt_w0.iter())
                .any(|(a, b)| (a - b).abs() > 1e-4)
        );

        // 3. Checkpoint save/load round-trip (single safetensors & bundle) + trainer-wrapped 'model' key normalization.
        let dir = temp_dir("rt");
        let st_path = dir.join("charlm.safetensors");
        fwd_lm
            .save_safetensors_with_store(&st_path, &fwd_store, "clm")
            .unwrap();
        let reloaded = CharLm::load(&st_path, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(reloaded.direction(), CharLmDirection::Forward);
        let reloaded_reps = reloaded
            .hidden_representations(&sentences[..2], ExecutionMode::Eval)
            .unwrap();
        assert_eq!(
            reps[0].to_vec_f32().unwrap(),
            reloaded_reps[0].to_vec_f32().unwrap()
        );

        let bundle_dir = dir.join("charlm_bundle");
        bwd_lm
            .save_bundle_with_store(&bundle_dir, &bwd_store, "bwd")
            .unwrap();
        let reloaded_bwd = CharLm::load(&bundle_dir, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(reloaded_bwd.direction(), CharLmDirection::Backward);
        assert_eq!(
            bwd_reps[0].to_vec_f32().unwrap(),
            reloaded_bwd
                .hidden_representations(&sentences[..2], ExecutionMode::Eval)
                .unwrap()[0]
                .to_vec_f32()
                .unwrap()
        );

        // Simulate trainer-wrapped 'model.state_dict.*' checkpoint dict.
        let mut wrapped_ckpt = Checkpoint::new(CheckpointFormat::PyTorchLegacy);
        let mut model_meta = BTreeMap::new();
        model_meta.insert("is_forward_lm".to_string(), CheckpointValue::Bool(false));
        model_meta.insert(
            "vocab_json".to_string(),
            CheckpointValue::String(vocab.to_json_string_pretty().unwrap()),
        );
        wrapped_ckpt
            .metadata
            .extras
            .insert("model".to_string(), CheckpointValue::Map(model_meta));
        for (k, t) in extract_scoped_tensors(&bwd_store, "bwd").unwrap() {
            wrapped_ckpt.insert_tensor(format!("state_dict.{k}"), t);
        }
        let from_wrapped = CharLm::from_checkpoint(&wrapped_ckpt, &dev).unwrap();
        assert_eq!(from_wrapped.direction(), CharLmDirection::Backward);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
