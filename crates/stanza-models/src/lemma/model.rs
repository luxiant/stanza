//! Ensemble dictionary + edit classifier + character Seq2Seq lemmatizer (`LemmaModel`).
//!
//! Mirrors `stanza/models/lemma/trainer.py` and `stanza/models/common/seq2seq_model.py`,
//! including POS embedding sequence-head prepending, edit operation classification,
//! pointer-generator copy mechanism with `DeltaVocab`, v3 pure-`std` gzip+JSON dictionary
//! loading, and `dict_only` lightweight checkpoints.

// DD:DQ-141 — Implements LemmaConfig and single-model inference/training LemmaModel with dict, edit, and Seq2Seq copy paths.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus PyTorch .pt checkpoints.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_infra::serde as infra_serde;
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    AttentionKind, BasicAttention, BiLstm, CharLm, Checkpoint, CheckpointFormat,
    CheckpointLoadOptions, CheckpointMetadata, CheckpointValue, ComputeDevice, ContextualEmbedder,
    DType, DeterministicRng, Dropout, Embedding, ExecutionMode, InitStrategy, Linear, LstmConfig,
    Param, ParamScope, ParamStore, Pretrain, Tensor, save_checkpoint,
};

use crate::common::{
    ConfigReader, DeltaVocab, SEQ2SEQ_EOS_ID, SEQ2SEQ_PAD_ID, SEQ2SEQ_SOS_ID, SEQ2SEQ_UNK_ID,
    SEQ2SEQ_VOCAB_PREFIX, Seq2SeqVocab, cross_entropy_with_ignore, load_model_bundle, log_sigmoid,
    new_param_store, nll_loss_with_ignore, sort_by_length_desc, unsort_vec,
    usize_slice_to_u32_tensor,
};
use crate::lemma::contextual::LemmaClassifierModel;
use crate::lemma::edit::EditOperation;
use crate::lemma::gzip_std::{DEFAULT_MAX_GZIP_OUTPUT_BYTES, gunzip_with_limit, is_gzip_bytes};
use crate::mwt::model::parse_attention_kind;

/// Sentinel key in `pos_dict` holding POS-independent fallback lemmas (`"*"`).
pub const POS_INDEPENDENT_KEY: &str = "*";

/// Default lemma inference batch size.
pub const DEFAULT_LEMMA_BATCH_SIZE: usize = 5000;

/// Default maximum lemma decoding length.
pub const DEFAULT_LEMMA_MAX_DEC_LEN: usize = 50;

/// Default LRU result cache capacity in [`crate::lemma::LemmaProcessor`].
pub const DEFAULT_STORE_RESULTS_SIZE: usize = 10_000;

const DICTS_VERSION_LEGACY: i64 = 1;
const DICTS_VERSION_POS_PICKLE: i64 = 2;
const DICTS_VERSION_POS_JSON_GZIP: i64 = 3;

/// Hyperparameter configuration for [`LemmaModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaConfig {
    /// Language code.
    pub lang: String,
    /// Character vocabulary size (`Seq2SeqVocab::len()`).
    pub vocab_size: usize,
    /// POS vocabulary size (`Seq2SeqVocab::len()`).
    pub pos_vocab_size: usize,
    /// Character embedding dimensionality (upstream default `50`).
    pub emb_dim: usize,
    /// POS tag embedding dimensionality (must equal `emb_dim` when `use_pos` is true; default `50`).
    pub pos_dim: usize,
    /// Decoder hidden dimension / total BiLSTM encoder width (upstream default `200`, even).
    pub hidden_dim: usize,
    /// Number of BiLSTM encoder layers (upstream default `1`).
    pub num_layers: usize,
    /// Dropout probability (upstream default `0.5`).
    pub dropout: f64,
    /// Embedding dropout probability (upstream default `0.5`).
    pub emb_dropout: f64,
    /// POS embedding dropout probability (upstream default `0.5`).
    pub pos_dropout: f64,
    /// Attention formulation (`"soft"`, `"mlp"`, `"linear"`, `"deep"`).
    pub attn_type: String,
    /// Maximum output lemma length during decoding (upstream default `50`).
    pub max_dec_len: usize,
    /// Beam search width (`1` uses greedy decoding).
    pub beam_size: usize,
    /// Default inference batch size.
    pub batch_size: usize,
    /// Whether POS tag embeddings are prepended to the encoder input sequence.
    pub use_pos: bool,
    /// Whether the auxiliary edit-operation classifier (`edit_clf`) is enabled.
    pub edit: bool,
    /// Number of edit classes (upstream default `3`).
    pub num_edit: usize,
    /// Loss weight `alpha` on edit classification cross-entropy in `MixLoss`.
    pub alpha: f64,
    /// Whether the pointer-generator copy gate (`copy_gate`) is enabled.
    pub copy: bool,
    /// Whether this model relies solely on dictionary lookup without neural weights.
    pub dict_only: bool,
    /// Whether dictionary hits skip the neural Seq2Seq model during inference.
    pub ensemble_dict: bool,
    /// Whether surface words are lowercased prior to dictionary lookup and encoding.
    pub caseless: bool,
    /// Whether the processor caches `(word, pos) -> lemma` predictions in an LRU cache.
    pub store_results: bool,
    /// Maximum capacity of the processor's LRU cache.
    pub store_results_size: usize,
}

impl LemmaConfig {
    /// Creates a [`LemmaConfig`] with Stanza defaults for `lang`, `vocab_size`, and `pos_vocab_size`.
    pub fn new(lang: impl Into<String>, vocab_size: usize, pos_vocab_size: usize) -> Self {
        Self {
            lang: lang.into(),
            vocab_size,
            pos_vocab_size,
            emb_dim: 50,
            pos_dim: 50,
            hidden_dim: 200,
            num_layers: 1,
            dropout: 0.5,
            emb_dropout: 0.5,
            pos_dropout: 0.5,
            attn_type: "soft".to_string(),
            max_dec_len: DEFAULT_LEMMA_MAX_DEC_LEN,
            beam_size: 1,
            batch_size: DEFAULT_LEMMA_BATCH_SIZE,
            use_pos: true,
            edit: true,
            num_edit: EditOperation::COUNT,
            alpha: 1.0,
            copy: false,
            dict_only: false,
            ensemble_dict: true,
            caseless: false,
            store_results: true,
            store_results_size: DEFAULT_STORE_RESULTS_SIZE,
        }
    }

    /// Parses `attn_type` into a layer-5 [`AttentionKind`].
    pub fn attention_kind(&self) -> Result<AttentionKind> {
        parse_attention_kind("lemma", &self.attn_type)
    }

    /// Validates configuration invariants, returning `E406` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < SEQ2SEQ_VOCAB_PREFIX.len()
            || self.pos_vocab_size < SEQ2SEQ_VOCAB_PREFIX.len()
        {
            return Err(StanzaError::model(
                "lemma",
                format!(
                    "vocab_size ({}) and pos_vocab_size ({}) must be at least 4",
                    self.vocab_size, self.pos_vocab_size
                ),
            ));
        }
        if !self.dict_only {
            if self.emb_dim == 0
                || self.hidden_dim == 0
                || !self.hidden_dim.is_multiple_of(2)
                || self.num_layers == 0
            {
                return Err(StanzaError::model(
                    "lemma",
                    format!(
                        "invalid neural dimensions: emb_dim={}, hidden_dim={} (must be positive even), num_layers={}",
                        self.emb_dim, self.hidden_dim, self.num_layers
                    ),
                ));
            }
            if self.use_pos && self.pos_dim != self.emb_dim {
                return Err(StanzaError::model(
                    "lemma",
                    format!(
                        "pos_dim ({}) must equal emb_dim ({}) when prepending POS embeddings to encoder sequence",
                        self.pos_dim, self.emb_dim
                    ),
                ));
            }
            if self.edit && self.num_edit == 0 {
                return Err(StanzaError::model(
                    "lemma",
                    "num_edit must be positive when edit classifier is enabled",
                ));
            }
            if !self.alpha.is_finite() || self.alpha < 0.0 {
                return Err(StanzaError::model(
                    "lemma",
                    format!("alpha must be finite and non-negative, got {}", self.alpha),
                ));
            }
            self.attention_kind()?;
        }
        if self.max_dec_len == 0 || self.beam_size == 0 || self.batch_size == 0 {
            return Err(StanzaError::model(
                "lemma",
                "max_dec_len, beam_size, and batch_size must be positive",
            ));
        }
        Ok(())
    }

    /// Parses a [`LemmaConfig`] from a checkpoint hyperparameter map.
    pub fn from_checkpoint_map(
        map: &BTreeMap<String, CheckpointValue>,
        char_vocab: &Seq2SeqVocab,
        pos_vocab: &Seq2SeqVocab,
    ) -> Result<Self> {
        let reader = ConfigReader::new("lemma", map);
        let lang = reader.str_or("lang", char_vocab.lang())?.to_string();
        let dict_only = reader.bool_or("dict_only", false)?;
        let vocab_size = reader.usize_or("vocab_size", char_vocab.len())?;
        let pos_vocab_size = reader.usize_or("pos_vocab_size", pos_vocab.len())?;
        let emb_dim = if dict_only {
            reader.usize_or("emb_dim", 50)?
        } else {
            reader.required_usize("emb_dim")?
        };
        let hidden_dim = if dict_only {
            reader.usize_or("hidden_dim", 200)?
        } else {
            reader.required_usize("hidden_dim")?
        };
        let use_pos = reader.bool_or("pos", reader.bool_or("use_pos", true)?)?;
        let pos_dim = reader.usize_or("pos_dim", emb_dim)?;
        let num_layers = reader.usize_or("num_layers", 1)?;
        let dropout = reader.f64_or("dropout", 0.5)?;
        let emb_dropout = reader.f64_or("emb_dropout", 0.5)?;
        let pos_dropout = reader.f64_or("pos_dropout", 0.5)?;
        let attn_type = reader.str_or("attn_type", "soft")?.to_string();
        let max_dec_len = reader.usize_or("max_dec_len", DEFAULT_LEMMA_MAX_DEC_LEN)?;
        let beam_size = reader.usize_or("beam_size", 1)?;
        let batch_size = reader.usize_or("batch_size", DEFAULT_LEMMA_BATCH_SIZE)?;
        let edit = reader.bool_or("edit", true)?;
        let num_edit = reader.usize_or("num_edit", EditOperation::COUNT)?;
        let alpha = reader.f64_or("alpha", 1.0)?;
        let copy = reader.bool_or("copy", false)?;
        let ensemble_dict = reader.bool_or("ensemble_dict", true)?;
        let caseless = reader.bool_or("caseless", false)?;
        let store_results = reader.bool_or("store_results", true)?;
        let store_results_size =
            reader.usize_or("store_results_size", DEFAULT_STORE_RESULTS_SIZE)?;

        let cfg = Self {
            lang,
            vocab_size,
            pos_vocab_size,
            emb_dim,
            pos_dim,
            hidden_dim,
            num_layers,
            dropout,
            emb_dropout,
            pos_dropout,
            attn_type,
            max_dec_len,
            beam_size,
            batch_size,
            use_pos,
            edit,
            num_edit,
            alpha,
            copy,
            dict_only,
            ensemble_dict,
            caseless,
            store_results,
            store_results_size,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration into a checkpoint metadata map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "lang".to_string(),
            CheckpointValue::String(self.lang.clone()),
        );
        map.insert(
            "vocab_size".to_string(),
            CheckpointValue::Int(self.vocab_size as i64),
        );
        map.insert(
            "pos_vocab_size".to_string(),
            CheckpointValue::Int(self.pos_vocab_size as i64),
        );
        map.insert(
            "emb_dim".to_string(),
            CheckpointValue::Int(self.emb_dim as i64),
        );
        map.insert(
            "pos_dim".to_string(),
            CheckpointValue::Int(self.pos_dim as i64),
        );
        map.insert(
            "hidden_dim".to_string(),
            CheckpointValue::Int(self.hidden_dim as i64),
        );
        map.insert(
            "num_layers".to_string(),
            CheckpointValue::Int(self.num_layers as i64),
        );
        map.insert("dropout".to_string(), CheckpointValue::Float(self.dropout));
        map.insert(
            "emb_dropout".to_string(),
            CheckpointValue::Float(self.emb_dropout),
        );
        map.insert(
            "pos_dropout".to_string(),
            CheckpointValue::Float(self.pos_dropout),
        );
        map.insert(
            "attn_type".to_string(),
            CheckpointValue::String(self.attn_type.clone()),
        );
        map.insert(
            "max_dec_len".to_string(),
            CheckpointValue::Int(self.max_dec_len as i64),
        );
        map.insert(
            "beam_size".to_string(),
            CheckpointValue::Int(self.beam_size as i64),
        );
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        map.insert("pos".to_string(), CheckpointValue::Bool(self.use_pos));
        map.insert("edit".to_string(), CheckpointValue::Bool(self.edit));
        map.insert(
            "num_edit".to_string(),
            CheckpointValue::Int(self.num_edit as i64),
        );
        map.insert("alpha".to_string(), CheckpointValue::Float(self.alpha));
        map.insert("copy".to_string(), CheckpointValue::Bool(self.copy));
        map.insert(
            "dict_only".to_string(),
            CheckpointValue::Bool(self.dict_only),
        );
        map.insert(
            "ensemble_dict".to_string(),
            CheckpointValue::Bool(self.ensemble_dict),
        );
        map.insert("caseless".to_string(), CheckpointValue::Bool(self.caseless));
        map.insert(
            "store_results".to_string(),
            CheckpointValue::Bool(self.store_results),
        );
        map.insert(
            "store_results_size".to_string(),
            CheckpointValue::Int(self.store_results_size as i64),
        );
        map
    }
}

/// Internal neural core mirroring `stanza/models/common/seq2seq_model.py` parameter keys exactly:
/// `embedding.*`, `pos_embedding.*`, `encoder.*`, `decoder.lstm_cell.*`, `decoder.attention_layer.*`,
/// `dec2vocab.*`, `edit_clf.{0,2}.*`, `copy_gate.*`.
#[derive(Debug, Clone)]
struct LemmaNeuralCore {
    config: LemmaConfig,
    embedding: Embedding,
    emb_drop: Dropout,
    pos_embedding: Option<Embedding>,
    pos_drop: Dropout,
    encoder: BiLstm,
    dec_weight_ih: Param,
    dec_weight_hh: Param,
    dec_bias_ih: Param,
    dec_bias_hh: Param,
    attention: BasicAttention,
    dec2vocab: Linear,
    edit_clf0: Option<Linear>,
    edit_clf2: Option<Linear>,
    copy_gate: Option<Linear>,
}

type BatchPredictions = (Vec<Vec<usize>>, Option<Vec<usize>>);

impl LemmaNeuralCore {
    fn new(scope: &ParamScope, config: &LemmaConfig, rng: &mut DeterministicRng) -> Result<Self> {
        let emb_init = InitStrategy::Uniform {
            low: -1.0,
            high: 1.0,
        };
        let embedding = Embedding::new_with_init(
            &scope.push("embedding"),
            config.vocab_size,
            config.emb_dim,
            Some(SEQ2SEQ_PAD_ID),
            emb_init,
            rng,
        )?;
        let emb_drop = Dropout::new(config.emb_dropout)?;

        let pos_embedding = if config.use_pos && config.pos_dim > 0 {
            Some(Embedding::new_with_init(
                &scope.push("pos_embedding"),
                config.pos_vocab_size,
                config.pos_dim,
                Some(SEQ2SEQ_PAD_ID),
                emb_init,
                rng,
            )?)
        } else {
            None
        };
        let pos_drop = Dropout::new(config.pos_dropout)?;

        let enc_cfg = LstmConfig::new(config.emb_dim, config.hidden_dim / 2)
            .with_num_layers(config.num_layers)
            .with_batch_first(true)
            .with_bidirectional(true)
            .with_dropout(if config.num_layers > 1 {
                config.dropout
            } else {
                0.0
            });
        let encoder = BiLstm::new(&scope.push("encoder"), enc_cfg, rng)?;

        let dtype = scope.default_dtype();
        let bound = 1.0 / (config.hidden_dim as f64).sqrt();
        let cell_init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        let gate_dim = 4 * config.hidden_dim;
        let dec_scope = scope.push("decoder");
        let cell_scope = dec_scope.push("lstm_cell");
        let dec_weight_ih = cell_scope.get_or_init(
            "weight_ih",
            [gate_dim, config.emb_dim],
            dtype,
            true,
            |s, dt, d| cell_init.initialize_tensor(s, dt, d, rng),
        )?;
        let dec_weight_hh = cell_scope.get_or_init(
            "weight_hh",
            [gate_dim, config.hidden_dim],
            dtype,
            true,
            |s, dt, d| cell_init.initialize_tensor(s, dt, d, rng),
        )?;
        let dec_bias_ih =
            cell_scope.get_or_init("bias_ih", [gate_dim], dtype, true, |s, dt, d| {
                cell_init.initialize_tensor(s, dt, d, rng)
            })?;
        let dec_bias_hh =
            cell_scope.get_or_init("bias_hh", [gate_dim], dtype, true, |s, dt, d| {
                cell_init.initialize_tensor(s, dt, d, rng)
            })?;
        let attention = BasicAttention::new(
            &dec_scope.push("attention_layer"),
            config.hidden_dim,
            config.attention_kind()?,
            rng,
        )?;
        let dec2vocab = Linear::new(
            &scope.push("dec2vocab"),
            config.hidden_dim,
            config.vocab_size,
            true,
            rng,
        )?;

        let (edit_clf0, edit_clf2) = if config.edit {
            let edit_hid = (config.hidden_dim / 2).max(1);
            let e_scope = scope.push("edit_clf");
            let l0 = Linear::new(&e_scope.push("0"), config.hidden_dim, edit_hid, true, rng)?;
            let l2 = Linear::new(&e_scope.push("2"), edit_hid, config.num_edit, true, rng)?;
            (Some(l0), Some(l2))
        } else {
            (None, None)
        };

        let copy_gate = if config.copy {
            Some(Linear::new(
                &scope.push("copy_gate"),
                config.hidden_dim,
                1,
                true,
                rng,
            )?)
        } else {
            None
        };

        Ok(Self {
            config: config.clone(),
            embedding,
            emb_drop,
            pos_embedding,
            pos_drop,
            encoder,
            dec_weight_ih,
            dec_weight_hh,
            dec_bias_ih,
            dec_bias_hh,
            attention,
            dec2vocab,
            edit_clf0,
            edit_clf2,
            copy_gate,
        })
    }

    fn device(&self) -> ComputeDevice {
        self.embedding.weight().device()
    }

    /// Encodes `src_ids` (`[B, S]`) and optional `pos_ids` (`[B]`) returning
    /// `(context [B, S_ctx, H], h [B, H], c [B, H], ctx_mask [B, S_ctx], edit_logits)`.
    fn encode(
        &self,
        src_ids_clamped: &Tensor,
        src_mask: &Tensor,
        src_lens: &[usize],
        pos_ids: Option<&Tensor>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Option<Tensor>)> {
        let mut enc_inputs = self.embedding.forward(src_ids_clamped, mode)?;
        enc_inputs = self
            .emb_drop
            .forward(&enc_inputs, mode, rng.as_deref_mut())?;
        let batch = enc_inputs.dims()[0];

        let (enc_inputs, ctx_mask, ctx_lens) = if let Some(pos_emb_layer) = &self.pos_embedding {
            let pos = pos_ids.ok_or_else(|| {
                StanzaError::model("lemma", "missing POS input for POS-conditioned lemmatizer")
            })?;
            let pos_e = pos_emb_layer.forward(pos, mode)?;
            let pos_e = self
                .pos_drop
                .forward(&pos_e, mode, rng.as_deref_mut())?
                .unsqueeze(1)?; // [B, 1, emb_dim]
            let combined = Tensor::cat(&[&pos_e, &enc_inputs], 1)?;
            let zero_col = Tensor::zeros([batch, 1], DType::U32, &self.device())?;
            let combined_mask = Tensor::cat(&[&zero_col, src_mask], 1)?;
            let lens_plus: Vec<usize> = src_lens.iter().map(|&l| l + 1).collect();
            (combined, combined_mask, lens_plus)
        } else {
            (enc_inputs, src_mask.clone(), src_lens.to_vec())
        };

        let (context, state) =
            self.encoder
                .forward_padded_with_lengths(&enc_inputs, &ctx_lens, None, mode, rng)?;
        let total_rows = self.config.num_layers * 2;
        let hn_rev = state.h.narrow(0, total_rows - 1, 1)?.squeeze(0)?;
        let hn_fwd = state.h.narrow(0, total_rows - 2, 1)?.squeeze(0)?;
        let cn_rev = state.c.narrow(0, total_rows - 1, 1)?.squeeze(0)?;
        let cn_fwd = state.c.narrow(0, total_rows - 2, 1)?.squeeze(0)?;
        let h = Tensor::cat(&[&hn_rev, &hn_fwd], 1)?;
        let c = Tensor::cat(&[&cn_rev, &cn_fwd], 1)?;

        let edit_logits = match (&self.edit_clf0, &self.edit_clf2) {
            (Some(l0), Some(l2)) => {
                let eh = l0.forward(&h, mode)?.relu()?;
                Some(l2.forward(&eh, mode)?)
            }
            _ => None,
        };

        Ok((context, h, c, ctx_mask, edit_logits))
    }

    /// Runs a single decoder timestep returning `(h_tilde [B, H], next_h [B, H], next_c [B, H], attn [B, S_ctx], gen_log_probs [B, V])`.
    fn decode_step_raw(
        &self,
        step_emb: &Tensor,
        prev_h: &Tensor,
        prev_c: &Tensor,
        context: &Tensor,
        ctx_mask: &Tensor,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        // DD:DQ-216 — Branch decoder LSTM parameters on ExecutionMode so training gradients flow cleanly.
        let (w_ih, w_hh, b_ih, b_hh) = match mode {
            ExecutionMode::Train => (
                self.dec_weight_ih.as_tensor().t()?,
                self.dec_weight_hh.as_tensor().t()?,
                self.dec_bias_ih.as_tensor(),
                self.dec_bias_hh.as_tensor(),
            ),
            ExecutionMode::Eval => (
                self.dec_weight_ih.as_eval_tensor().t()?,
                self.dec_weight_hh.as_eval_tensor().t()?,
                self.dec_bias_ih.as_eval_tensor(),
                self.dec_bias_hh.as_eval_tensor(),
            ),
        };

        let gates = step_emb
            .matmul(&w_ih)?
            .broadcast_add(&b_ih)?
            .add(&prev_h.matmul(&w_hh)?.broadcast_add(&b_hh)?)?;
        let chunks = gates.chunk(4, 1)?;
        let i_gate = chunks[0].sigmoid()?;
        let f_gate = chunks[1].sigmoid()?;
        let g_gate = chunks[2].tanh()?;
        let o_gate = chunks[3].sigmoid()?;
        let next_c = f_gate.mul(prev_c)?.add(&i_gate.mul(&g_gate)?)?;
        let next_h = o_gate.mul(&next_c.tanh()?)?;

        let (h_tilde, attn) = self
            .attention
            .forward(&next_h, context, Some(ctx_mask), mode)?;
        let logits = self.dec2vocab.forward(&h_tilde, mode)?;
        let gen_log_probs = logits.log_softmax(1)?;
        Ok((h_tilde, next_h, next_c, attn, gen_log_probs))
    }

    /// Combines generator `gen_log_probs` (`[B, V]`) with pointer-copy probabilities when `copy_gate`
    /// is enabled (differentiable for training; supports `extended_vocab >= V` for `DeltaVocab` inference).
    fn combine_with_copy_train(
        &self,
        h_tilde: &Tensor,
        attn: &Tensor,
        gen_log_probs: &Tensor,
        src_one_hot: &Tensor, // [B, S_src, V]
        mode: ExecutionMode,
    ) -> Result<Tensor> {
        let Some(gate_layer) = &self.copy_gate else {
            return Ok(gen_log_probs.clone());
        };
        let copy_logit = gate_layer.forward(h_tilde, mode)?; // [B, 1]
        let log_copy = log_sigmoid(&copy_logit)?; // [B, 1]
        let log_nocopy = log_sigmoid(&copy_logit.neg()?)?; // [B, 1]

        // When POS is prepended at position 0, forbid copying position 0 and renormalize.
        let copy_attn = if self.pos_embedding.is_some() {
            let s_src = attn.dims()[1] - 1;
            let sliced = attn.narrow(1, 1, s_src)?;
            let denom = sliced.sum_keepdim(1)?.affine(1.0, 1e-12)?;
            sliced.broadcast_div(&denom)?
        } else {
            attn.clone()
        };

        let copy_prob_scalar = log_copy.exp()?; // [B, 1]
        let nocopy_prob_scalar = log_nocopy.exp()?; // [B, 1]
        // Scatter-add attention probabilities over source vocabulary indices via differentiable matmul:
        // [B, 1, S_src] @ [B, S_src, V] -> [B, V]
        let scattered = copy_attn.unsqueeze(1)?.matmul(src_one_hot)?.squeeze(1)?;
        let p_copy_vocab = scattered.broadcast_mul(&copy_prob_scalar)?;
        let p_gen_vocab = gen_log_probs.exp()?.broadcast_mul(&nocopy_prob_scalar)?;
        p_gen_vocab.add(&p_copy_vocab)?.affine(1.0, 1e-12)?.log()
    }

    /// Inference-time step combination supporting `DeltaVocab` (`extended_vocab_size >= config.vocab_size`).
    fn combine_with_copy_eval_vec(
        &self,
        h_tilde: &Tensor,
        attn: &Tensor,
        gen_log_probs: &Tensor,
        src_raw_ids: &[Vec<usize>],
        extended_vocab_size: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let batch = src_raw_ids.len();
        let base_v = self.config.vocab_size;
        let gen_lp_flat = gen_log_probs.to_vec_f32()?;

        let Some(gate_layer) = &self.copy_gate else {
            let mut out = Vec::with_capacity(batch);
            for b in 0..batch {
                out.push(gen_lp_flat[b * base_v..(b + 1) * base_v].to_vec());
            }
            return Ok(out);
        };

        let copy_logits = gate_layer
            .forward(h_tilde, ExecutionMode::Eval)?
            .to_vec_f32()?;
        let attn_dims = attn.dims();
        let attn_flat = attn.to_vec_f32()?;
        let pos_offset = usize::from(self.pos_embedding.is_some());

        let mut out = Vec::with_capacity(batch);
        for (b, src_seq) in src_raw_ids.iter().enumerate() {
            let logit = f64::from(copy_logits[b]);
            let p_copy = 1.0 / (1.0 + (-logit).exp());
            let p_nocopy = 1.0 - p_copy;

            let attn_row = &attn_flat[b * attn_dims[1]..(b + 1) * attn_dims[1]];
            let s_slice = &attn_row[pos_offset..pos_offset + src_seq.len()];
            let attn_sum: f64 = s_slice
                .iter()
                .map(|&x| f64::from(x))
                .sum::<f64>()
                .max(1e-12);

            let mut probs = vec![0.0f64; extended_vocab_size];
            let unk_gen = f64::from(gen_lp_flat[b * base_v + SEQ2SEQ_UNK_ID]).exp();
            for v in 0..extended_vocab_size {
                let p_gen = if v < base_v {
                    f64::from(gen_lp_flat[b * base_v + v]).exp()
                } else {
                    unk_gen
                };
                probs[v] = p_nocopy * p_gen;
            }
            for (&src_id, &a_val) in src_seq.iter().zip(s_slice.iter()) {
                if src_id < extended_vocab_size {
                    probs[src_id] += p_copy * (f64::from(a_val) / attn_sum);
                }
            }
            let log_probs: Vec<f32> = probs
                .into_iter()
                .map(|p| (p.max(1e-30)).ln() as f32)
                .collect();
            out.push(log_probs);
        }
        Ok(out)
    }

    /// Teacher-forced training forward returning `(log_probs [B, T, V], edit_logits)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_train(
        &self,
        src_ids: &[Vec<usize>],
        tgt_in_ids: &[Vec<usize>],
        pos_ids: Option<&[usize]>,
        rng: &mut DeterministicRng,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let batch = src_ids.len();
        let max_src = src_ids.iter().map(Vec::len).max().unwrap_or(1);
        let max_tgt = tgt_in_ids.iter().map(Vec::len).max().unwrap_or(1);
        let base_v = self.config.vocab_size;

        let mut src_flat = vec![SEQ2SEQ_PAD_ID; batch * max_src];
        let mut mask_flat = vec![1usize; batch * max_src];
        let mut src_lens = Vec::with_capacity(batch);
        let mut one_hot_flat = if self.copy_gate.is_some() {
            vec![0.0f32; batch * max_src * base_v]
        } else {
            Vec::new()
        };

        for (b, seq) in src_ids.iter().enumerate() {
            src_lens.push(seq.len());
            for (t, &id) in seq.iter().enumerate() {
                let clamped = if id >= base_v { SEQ2SEQ_UNK_ID } else { id };
                src_flat[b * max_src + t] = clamped;
                mask_flat[b * max_src + t] = 0;
                if self.copy_gate.is_some() {
                    one_hot_flat[(b * max_src + t) * base_v + clamped] = 1.0;
                }
            }
        }

        let mut tgt_flat = vec![SEQ2SEQ_PAD_ID; batch * max_tgt];
        for (b, seq) in tgt_in_ids.iter().enumerate() {
            for (t, &id) in seq.iter().enumerate() {
                tgt_flat[b * max_tgt + t] = if id >= base_v { SEQ2SEQ_UNK_ID } else { id };
            }
        }

        let dev = self.device();
        let src_t = usize_slice_to_u32_tensor(&src_flat, [batch, max_src], &dev)?;
        let mask_t = usize_slice_to_u32_tensor(&mask_flat, [batch, max_src], &dev)?;
        let pos_t = match pos_ids {
            Some(ids) => Some(usize_slice_to_u32_tensor(ids, [batch], &dev)?),
            None => None,
        };
        let src_one_hot = if self.copy_gate.is_some() {
            Some(Tensor::from_slice_f32(
                &one_hot_flat,
                [batch, max_src, base_v],
                &dev,
            )?)
        } else {
            None
        };

        let (context, mut h, mut c, ctx_mask, edit_logits) = self.encode(
            &src_t,
            &mask_t,
            &src_lens,
            pos_t.as_ref(),
            ExecutionMode::Train,
            Some(rng),
        )?;

        let tgt_t = usize_slice_to_u32_tensor(&tgt_flat, [batch, max_tgt], &dev)?;
        let tgt_embs = self.emb_drop.forward(
            &self.embedding.forward(&tgt_t, ExecutionMode::Train)?,
            ExecutionMode::Train,
            Some(rng),
        )?;

        let mut step_lps = Vec::with_capacity(max_tgt);
        for t in 0..max_tgt {
            let step_emb = tgt_embs.narrow(1, t, 1)?.squeeze(1)?;
            let (h_tilde, next_h, next_c, attn, gen_lp) =
                self.decode_step_raw(&step_emb, &h, &c, &context, &ctx_mask, ExecutionMode::Train)?;
            h = next_h;
            c = next_c;
            let combined_lp = if let Some(oh) = &src_one_hot {
                self.combine_with_copy_train(&h_tilde, &attn, &gen_lp, oh, ExecutionMode::Train)?
            } else {
                gen_lp
            };
            step_lps.push(combined_lp);
        }
        let refs: Vec<&Tensor> = step_lps.iter().collect();
        let log_probs = Tensor::stack(&refs, 1)?; // [B, max_tgt, V]
        Ok((log_probs, edit_logits))
    }

    /// Greedy or beam-search decoding returning `(decoded_char_id_seqs, optional_edit_ids)`.
    fn predict_batch(
        &self,
        src_raw_ids: &[Vec<usize>],
        pos_ids: Option<&[usize]>,
        extended_vocab_size: usize,
        beam_size: usize,
    ) -> Result<BatchPredictions> {
        let batch = src_raw_ids.len();
        let max_src = src_raw_ids.iter().map(Vec::len).max().unwrap_or(1);
        let base_v = self.config.vocab_size;

        let mut src_flat = vec![SEQ2SEQ_PAD_ID; batch * max_src];
        let mut mask_flat = vec![1usize; batch * max_src];
        let mut src_lens = Vec::with_capacity(batch);
        for (b, seq) in src_raw_ids.iter().enumerate() {
            src_lens.push(seq.len());
            for (t, &id) in seq.iter().enumerate() {
                src_flat[b * max_src + t] = if id >= base_v { SEQ2SEQ_UNK_ID } else { id };
                mask_flat[b * max_src + t] = 0;
            }
        }

        let dev = self.device();
        let src_t = usize_slice_to_u32_tensor(&src_flat, [batch, max_src], &dev)?;
        let mask_t = usize_slice_to_u32_tensor(&mask_flat, [batch, max_src], &dev)?;
        let pos_t = match pos_ids {
            Some(ids) => Some(usize_slice_to_u32_tensor(ids, [batch], &dev)?),
            None => None,
        };

        let (context, h0, c0, ctx_mask, edit_logits) = self.encode(
            &src_t,
            &mask_t,
            &src_lens,
            pos_t.as_ref(),
            ExecutionMode::Eval,
            None,
        )?;

        let edit_preds = match edit_logits {
            Some(el) => {
                let ids = el.argmax(1)?.to_vec_u32()?;
                Some(ids.into_iter().map(|v| v as usize).collect())
            }
            None => None,
        };

        if beam_size <= 1 {
            let mut h = h0;
            let mut c = c0;
            let mut cur_tokens = vec![SEQ2SEQ_SOS_ID; batch];
            let mut done = vec![false; batch];
            let mut total_done = 0usize;
            let mut outputs: Vec<Vec<usize>> = vec![Vec::new(); batch];

            for _ in 0..self.config.max_dec_len {
                if total_done >= batch {
                    break;
                }
                let clamped_cur: Vec<usize> = cur_tokens
                    .iter()
                    .map(|&id| if id >= base_v { SEQ2SEQ_UNK_ID } else { id })
                    .collect();
                let tok_t = usize_slice_to_u32_tensor(&clamped_cur, [batch], &dev)?;
                let step_emb = self.embedding.forward(&tok_t, ExecutionMode::Eval)?;
                let (h_tilde, next_h, next_c, attn, gen_lp) = self.decode_step_raw(
                    &step_emb,
                    &h,
                    &c,
                    &context,
                    &ctx_mask,
                    ExecutionMode::Eval,
                )?;
                h = next_h;
                c = next_c;

                let step_lps = self.combine_with_copy_eval_vec(
                    &h_tilde,
                    &attn,
                    &gen_lp,
                    src_raw_ids,
                    extended_vocab_size,
                )?;
                for (b, row) in step_lps.iter().enumerate() {
                    let best = argmax_f32(row);
                    cur_tokens[b] = best;
                    if !done[b] {
                        if best == SEQ2SEQ_EOS_ID {
                            done[b] = true;
                            total_done += 1;
                        } else {
                            outputs[b].push(best);
                        }
                    }
                }
            }
            return Ok((outputs, edit_preds));
        }

        // Deterministic beam search per item in batch (supports copy_gate + DeltaVocab).
        let mut all_hyps = Vec::with_capacity(batch);
        for (b, src_seq) in src_raw_ids.iter().enumerate() {
            let ctx_b = context.narrow(0, b, 1)?;
            let mask_b = ctx_mask.narrow(0, b, 1)?;
            let hb = h0.narrow(0, b, 1)?;
            let cb = c0.narrow(0, b, 1)?;
            let hyp = self.beam_search_single(
                &ctx_b,
                &mask_b,
                hb,
                cb,
                src_seq,
                extended_vocab_size,
                beam_size,
            )?;
            all_hyps.push(hyp);
        }
        Ok((all_hyps, edit_preds))
    }

    #[allow(clippy::too_many_arguments)]
    fn beam_search_single(
        &self,
        context_1: &Tensor,
        ctx_mask_1: &Tensor,
        h0: Tensor,
        c0: Tensor,
        src_seq: &[usize],
        extended_vocab_size: usize,
        beam_size: usize,
    ) -> Result<Vec<usize>> {
        let base_v = self.config.vocab_size;
        let dev = self.device();
        let single_src = vec![src_seq.to_vec()];

        #[derive(Clone)]
        struct BeamNode {
            score: f64,
            tokens: Vec<usize>,
            last_token: usize,
            h: Tensor,
            c: Tensor,
            finished: bool,
        }

        let mut beams = vec![BeamNode {
            score: 0.0,
            tokens: Vec::new(),
            last_token: SEQ2SEQ_SOS_ID,
            h: h0,
            c: c0,
            finished: false,
        }];

        for _ in 0..self.config.max_dec_len {
            if beams.iter().all(|b| b.finished) {
                break;
            }
            let mut candidates: Vec<BeamNode> = Vec::new();
            for node in &beams {
                if node.finished {
                    candidates.push(node.clone());
                    continue;
                }
                let clamped = if node.last_token >= base_v {
                    SEQ2SEQ_UNK_ID
                } else {
                    node.last_token
                };
                let tok_t = usize_slice_to_u32_tensor(&[clamped], [1], &dev)?;
                let step_emb = self.embedding.forward(&tok_t, ExecutionMode::Eval)?;
                let (h_tilde, next_h, next_c, attn, gen_lp) = self.decode_step_raw(
                    &step_emb,
                    &node.h,
                    &node.c,
                    context_1,
                    ctx_mask_1,
                    ExecutionMode::Eval,
                )?;
                let step_lps = self.combine_with_copy_eval_vec(
                    &h_tilde,
                    &attn,
                    &gen_lp,
                    &single_src,
                    extended_vocab_size,
                )?;
                let row = &step_lps[0];
                // Select top-k tokens deterministically (tie-break by smaller token ID).
                let mut scored: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for (tok_id, lp) in scored.into_iter().take(beam_size) {
                    let mut next_tokens = node.tokens.clone();
                    let finished = tok_id == SEQ2SEQ_EOS_ID;
                    if !finished {
                        next_tokens.push(tok_id);
                    }
                    candidates.push(BeamNode {
                        score: node.score + f64::from(lp),
                        tokens: next_tokens,
                        last_token: tok_id,
                        h: next_h.clone(),
                        c: next_c.clone(),
                        finished,
                    });
                }
            }
            candidates.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.tokens.cmp(&b.tokens))
            });
            candidates.truncate(beam_size);
            beams = candidates;
        }

        Ok(beams
            .into_iter()
            .next()
            .map(|b| b.tokens)
            .unwrap_or_else(Vec::new))
    }
}

fn argmax_f32(values: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in values.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

/// 3-stage ensemble lemmatizer (dictionary + edit classifier + character Seq2Seq)
/// supporting `dict_only` checkpoints and training via [`LemmaModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct LemmaModel {
    config: LemmaConfig,
    char_vocab: Seq2SeqVocab,
    pos_vocab: Seq2SeqVocab,
    pos_dict: BTreeMap<String, BTreeMap<String, String>>,
    store: ParamStore,
    neural: Option<LemmaNeuralCore>,
    contextual_lemmatizers: Vec<Arc<LemmaClassifierModel>>,
}

impl LemmaModel {
    /// Constructs a freshly initialized [`LemmaModel`] on `device`.
    pub fn new(
        config: LemmaConfig,
        char_vocab: Seq2SeqVocab,
        pos_vocab: Seq2SeqVocab,
        pos_dict: BTreeMap<String, BTreeMap<String, String>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        if char_vocab.len() != config.vocab_size {
            return Err(StanzaError::model(
                "lemma",
                format!(
                    "char_vocab size {} does not match config.vocab_size {}",
                    char_vocab.len(),
                    config.vocab_size
                ),
            ));
        }
        if pos_vocab.len() != config.pos_vocab_size {
            return Err(StanzaError::model(
                "lemma",
                format!(
                    "pos_vocab size {} does not match config.pos_vocab_size {}",
                    pos_vocab.len(),
                    config.pos_vocab_size
                ),
            ));
        }

        let store = new_param_store(&device);
        let neural = if config.dict_only {
            None
        } else {
            Some(LemmaNeuralCore::new(&store.scope(""), &config, rng)?)
        };

        Ok(Self {
            config,
            char_vocab,
            pos_vocab,
            pos_dict,
            store,
            neural,
            contextual_lemmatizers: Vec::new(),
        })
    }

    /// Attaches ordered contextual lemma classifiers (`contextual_lemmatizers[0]` has highest precedence).
    pub fn with_contextual_lemmatizers(
        mut self,
        classifiers: Vec<Arc<LemmaClassifierModel>>,
    ) -> Self {
        self.contextual_lemmatizers = classifiers;
        self
    }

    /// Returns the attached contextual lemma classifiers.
    pub fn contextual_lemmatizers(&self) -> &[Arc<LemmaClassifierModel>] {
        &self.contextual_lemmatizers
    }

    /// Returns `true` when at least one contextual lemma classifier is attached.
    pub fn has_contextual_lemmatizers(&self) -> bool {
        !self.contextual_lemmatizers.is_empty()
    }

    /// Returns `true` when any attached contextual classifier targets `(word, upos)`
    /// (`word.to_lowercase() in target_words && upos in target_upos`), used to keep
    /// context-dependent words out of the static LRU cache (`DQ-151`).
    pub fn is_contextual_target(&self, word: &str, upos: &str) -> bool {
        self.contextual_lemmatizers
            .iter()
            .any(|clf| clf.is_target(word, upos))
    }

    /// Applies attached contextual lemma classifiers in reverse order so that the first
    /// classifier in `self.contextual_lemmatizers` has highest priority (`lemma/trainer.py:236`).
    pub fn update_contextual_preds(
        &self,
        sentence_words: &[Vec<String>],
        sentence_tags: &[Vec<String>],
        preds: &mut [String],
    ) -> Result<()> {
        // DD:DQ-151 — Applies contextual classifiers in reverse order so the first classifier wins precedence.
        if self.contextual_lemmatizers.is_empty() {
            return Ok(());
        }
        let mut sent_offsets = Vec::with_capacity(sentence_words.len());
        let mut cursor = 0usize;
        for words in sentence_words {
            sent_offsets.push(cursor);
            cursor += words.len();
        }
        if cursor != preds.len() {
            return Err(StanzaError::model(
                "lemma",
                format!(
                    "flat prediction length ({}) does not match total sentence word count ({cursor})",
                    preds.len()
                ),
            ));
        }

        for clf in self.contextual_lemmatizers.iter().rev() {
            let mut pred_idx = Vec::new();
            let mut pred_sent_words = Vec::new();
            let mut pred_sent_tags = Vec::new();
            let mut flat_targets = Vec::new();

            for (sent_id, (words, tags)) in
                sentence_words.iter().zip(sentence_tags.iter()).enumerate()
            {
                let base_offset = sent_offsets[sent_id];
                for word_idx in clf.target_indices(words, tags) {
                    pred_idx.push(word_idx);
                    pred_sent_words.push(words.clone());
                    pred_sent_tags.push(tags.clone());
                    flat_targets.push(base_offset + word_idx);
                }
            }
            if pred_idx.is_empty() {
                continue;
            }
            let contextual_preds = clf.predict(&pred_idx, &pred_sent_words, &pred_sent_tags)?;
            for (flat_pos, lemma) in flat_targets.into_iter().zip(contextual_preds) {
                preds[flat_pos] = lemma;
            }
        }
        Ok(())
    }

    /// Converts legacy `(word_dict, composite_dict)` tables into the canonical `pos_dict` layout
    /// (`{pos: {word: lemma}}` with `"*"` holding POS-independent fallbacks).
    pub fn pos_dict_from_legacy(
        word_dict: &BTreeMap<String, String>,
        composite_dict: &BTreeMap<(String, String), String>,
    ) -> BTreeMap<String, BTreeMap<String, String>> {
        let mut out: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        if !word_dict.is_empty() {
            out.insert(POS_INDEPENDENT_KEY.to_string(), word_dict.clone());
        }
        for ((word, pos), lemma) in composite_dict {
            if word_dict.get(word) != Some(lemma) {
                out.entry(pos.clone())
                    .or_default()
                    .insert(word.clone(), lemma.clone());
            }
        }
        out
    }

    /// Returns the model configuration.
    pub const fn config(&self) -> &LemmaConfig {
        &self.config
    }

    /// Returns the character vocabulary.
    pub const fn char_vocab(&self) -> &Seq2SeqVocab {
        &self.char_vocab
    }

    /// Returns the POS vocabulary.
    pub const fn pos_vocab(&self) -> &Seq2SeqVocab {
        &self.pos_vocab
    }

    /// Returns the canonical `{pos: {word: lemma}}` dictionary.
    pub const fn pos_dict(&self) -> &BTreeMap<String, BTreeMap<String, String>> {
        &self.pos_dict
    }

    /// Returns the underlying parameter store.
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the compute device hosting this model.
    pub fn device(&self) -> &ComputeDevice {
        self.store.device()
    }

    /// Looks up `(word, pos)` in `pos_dict`: exact POS table first, then `"*"` fallback.
    pub fn lookup_dict(&self, word: &str, pos: &str) -> Option<&str> {
        let normalized;
        let query = if self.config.caseless {
            normalized = word.to_lowercase();
            normalized.as_str()
        } else {
            word
        };
        if let Some(pos_map) = self.pos_dict.get(pos)
            && let Some(lemma) = pos_map.get(query)
        {
            return Some(lemma.as_str());
        }
        if let Some(fallback) = self.pos_dict.get(POS_INDEPENDENT_KEY)
            && let Some(lemma) = fallback.get(query)
        {
            return Some(lemma.as_str());
        }
        None
    }

    /// Predicts lemmas strictly via dictionary lookup, falling back to the surface word on miss.
    pub fn predict_dict(&self, pairs: &[(&str, &str)]) -> Vec<String> {
        pairs
            .iter()
            .map(|&(word, pos)| {
                let query = if self.config.caseless {
                    word.to_lowercase()
                } else {
                    word.to_string()
                };
                self.lookup_dict(word, pos)
                    .map(ToOwned::to_owned)
                    .unwrap_or(query)
            })
            .collect()
    }

    /// Returns a boolean mask indicating which `(word, pos)` pairs are already answered by `pos_dict`.
    pub fn skip_seq2seq(&self, pairs: &[(&str, &str)]) -> Vec<bool> {
        pairs
            .iter()
            .map(|&(w, pos)| self.lookup_dict(w, pos).is_some())
            .collect()
    }

    /// Predicts lemmas for `(word, pos)` pairs using the configured 3-stage ensemble
    /// (`dict` -> `edit` + `Seq2Seq`, or `dict_only`).
    pub fn predict_lemmas(&self, pairs: &[(&str, &str)]) -> Result<Vec<String>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        if self.config.dict_only {
            return Ok(self.predict_dict(pairs));
        }

        if self.config.ensemble_dict {
            let mut results: Vec<Option<String>> = vec![None; pairs.len()];
            let mut misses: Vec<(usize, &str, &str)> = Vec::new();
            for (i, &(word, pos)) in pairs.iter().enumerate() {
                if let Some(hit) = self.lookup_dict(word, pos) {
                    results[i] = Some(hit.to_string());
                } else {
                    misses.push((i, word, pos));
                }
            }
            if !misses.is_empty() {
                let miss_pairs: Vec<(&str, &str)> =
                    misses.iter().map(|&(_, w, p)| (w, p)).collect();
                let neural_preds = self.predict_neural(&miss_pairs)?;
                for ((orig_i, _, _), pred) in misses.into_iter().zip(neural_preds) {
                    results[orig_i] = Some(pred);
                }
            }
            let mut out = Vec::with_capacity(pairs.len());
            for (i, slot) in results.into_iter().enumerate() {
                out.push(slot.unwrap_or_else(|| pairs[i].0.to_string()));
            }
            return Ok(out);
        }

        self.predict_neural(pairs)
    }

    /// Runs the neural Seq2Seq (+ optional edit classifier) path directly on `pairs`.
    pub fn predict_neural(&self, pairs: &[(&str, &str)]) -> Result<Vec<String>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let Some(core) = &self.neural else {
            return Ok(self.predict_dict(pairs));
        };

        let normalized_words: Vec<String> = pairs
            .iter()
            .map(|&(w, _)| {
                if self.config.caseless {
                    w.to_lowercase()
                } else {
                    w.to_string()
                }
            })
            .collect();
        let delta_vocab = DeltaVocab::from_texts(&self.char_vocab, &normalized_words);
        let extended_v = delta_vocab.len();
        let batch_size = self.config.batch_size.max(1);
        let mut all_final = Vec::with_capacity(pairs.len());

        for chunk_start in (0..pairs.len()).step_by(batch_size) {
            let chunk_end = (chunk_start + batch_size).min(pairs.len());
            let mut encoded = Vec::with_capacity(chunk_end - chunk_start);
            for i in chunk_start..chunk_end {
                let word = &normalized_words[i];
                let pos = pairs[i].1;
                let mut seq = Vec::with_capacity(word.chars().count() + 2);
                seq.push(SEQ2SEQ_SOS_ID);
                for ch in word.chars() {
                    seq.push(delta_vocab.char2id(ch));
                }
                seq.push(SEQ2SEQ_EOS_ID);
                let pos_id = self.pos_vocab.unit2id(pos);
                encoded.push((seq, pos_id, word.as_str()));
            }

            let (sorted, orig_idx) = sort_by_length_desc(encoded, |(seq, _, _)| seq.len());
            let sorted_seqs: Vec<Vec<usize>> = sorted.iter().map(|(s, _, _)| s.clone()).collect();
            let sorted_pos: Vec<usize> = sorted.iter().map(|(_, p, _)| *p).collect();
            let sorted_words: Vec<&str> = sorted.iter().map(|(_, _, w)| *w).collect();

            let pos_opt = if self.config.use_pos {
                Some(sorted_pos.as_slice())
            } else {
                None
            };
            let (decoded_ids, edit_ids) =
                core.predict_batch(&sorted_seqs, pos_opt, extended_v, self.config.beam_size)?;

            let mut chunk_lemmas = Vec::with_capacity(sorted.len());
            for (b, ids) in decoded_ids.into_iter().enumerate() {
                let mut raw_pred = String::new();
                for id in ids {
                    if id == SEQ2SEQ_EOS_ID {
                        break;
                    }
                    if id >= SEQ2SEQ_VOCAB_PREFIX.len() {
                        raw_pred.push_str(delta_vocab.id2unit(id)?);
                    } else if id == SEQ2SEQ_UNK_ID {
                        raw_pred.push_str(stanza_doc::vocab::UNK);
                    }
                }
                // Blank predictions that hit max_dec_len without EOS so they fall back to word.
                if raw_pred.chars().count() >= self.config.max_dec_len {
                    raw_pred.clear();
                }
                let word = sorted_words[b];
                let edited = if let Some(edits) = &edit_ids {
                    let op = EditOperation::from_id(edits[b])?;
                    op.apply(word, &raw_pred)
                } else {
                    raw_pred
                };
                let final_lem = if edited.is_empty() || edited.contains(stanza_doc::vocab::UNK) {
                    word.to_string()
                } else {
                    edited
                };
                chunk_lemmas.push(final_lem);
            }
            let unsorted = unsort_vec(chunk_lemmas, &orig_idx)?;
            all_final.extend(unsorted);
        }

        Ok(all_final)
    }

    /// Computes training loss (`SequenceLoss` or `MixLoss = SequenceLoss + alpha * CE(edit)`)
    /// in [`ExecutionMode::Train`].
    pub fn forward_loss(
        &self,
        src_seqs: &[Vec<usize>],
        tgt_in_seqs: &[Vec<usize>],
        tgt_out_seqs: &[Vec<usize>],
        pos_ids: Option<&[usize]>,
        edit_targets: Option<&[i64]>,
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        let Some(core) = &self.neural else {
            return Err(StanzaError::model(
                "lemma",
                "dict_only LemmaModel has no neural parameters to train",
            ));
        };
        let batch = src_seqs.len();
        if batch == 0 || tgt_in_seqs.len() != batch || tgt_out_seqs.len() != batch {
            return Err(StanzaError::model(
                "lemma",
                "forward_loss requires non-empty matching src, tgt_in, and tgt_out batches",
            ));
        }

        // Sort descending by source length for packed BiLSTM.
        let mut records = Vec::with_capacity(batch);
        for i in 0..batch {
            let p = pos_ids.map(|arr| arr[i]).unwrap_or(SEQ2SEQ_PAD_ID);
            let e = edit_targets.map(|arr| arr[i]).unwrap_or(0);
            records.push((
                src_seqs[i].clone(),
                tgt_in_seqs[i].clone(),
                tgt_out_seqs[i].clone(),
                p,
                e,
            ));
        }
        let (sorted, _) = sort_by_length_desc(records, |(s, _, _, _, _)| s.len());
        let sorted_src: Vec<Vec<usize>> = sorted.iter().map(|r| r.0.clone()).collect();
        let sorted_ti: Vec<Vec<usize>> = sorted.iter().map(|r| r.1.clone()).collect();
        let sorted_to: Vec<Vec<usize>> = sorted.iter().map(|r| r.2.clone()).collect();
        let sorted_pos: Vec<usize> = sorted.iter().map(|r| r.3).collect();
        let sorted_edits: Vec<i64> = sorted.iter().map(|r| r.4).collect();

        let pos_opt = if self.config.use_pos {
            Some(sorted_pos.as_slice())
        } else {
            None
        };
        let (log_probs, edit_logits) = core.forward_train(&sorted_src, &sorted_ti, pos_opt, rng)?;

        let dims = log_probs.dims();
        let max_tgt = dims[1];
        let mut to_flat = vec![SEQ2SEQ_PAD_ID as i64; batch * max_tgt];
        for (b, seq) in sorted_to.iter().enumerate() {
            for (t, &id) in seq.iter().enumerate() {
                to_flat[b * max_tgt + t] = id as i64;
            }
        }
        let flat_lp = log_probs.reshape([batch * max_tgt, dims[2]])?;
        let seq_loss = nll_loss_with_ignore(&flat_lp, &to_flat, SEQ2SEQ_PAD_ID as i64)?;

        if self.config.edit {
            let Some(el) = edit_logits else {
                return Err(StanzaError::model(
                    "lemma",
                    "edit classifier enabled but edit_logits was None",
                ));
            };
            let ce = cross_entropy_with_ignore(&el, &sorted_edits, -1)?;
            let weighted_ce = ce.affine(self.config.alpha, 0.0)?;
            seq_loss.add(&weighted_ce)
        } else {
            Ok(seq_loss)
        }
    }

    /// Restores a [`LemmaModel`] from a loaded [`Checkpoint`] without auxiliary foundation models.
    ///
    /// Rejects v2 pickle dicts with `E403`, decompresses v3 gzip+JSON dicts using the pure-`std`
    /// decoder, and delegates embedded `'contextual'` classifiers to
    /// [`LemmaModel::from_checkpoint_with_aux`].
    pub fn from_checkpoint(checkpoint: &Checkpoint, device: ComputeDevice) -> Result<Self> {
        Self::from_checkpoint_with_aux(checkpoint, device, None, None, None, None)
    }

    /// Restores a [`LemmaModel`] from a [`Checkpoint`] with optional shared auxiliary models
    /// (`Pretrain`, forward/backward `CharLm`, and `ContextualEmbedder`) required by embedded
    /// `'contextual'` [`LemmaClassifierModel`] entries (`DQ-151`, `STOP-0` ruling 1).
    pub fn from_checkpoint_with_aux(
        checkpoint: &Checkpoint,
        device: ComputeDevice,
        pretrain: Option<Arc<Pretrain>>,
        charmodel_forward: Option<Arc<CharLm>>,
        charmodel_backward: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        // DD:DQ-151 — Loads embedded contextual LemmaClassifier models from canonical bundles or dict-structured checkpoints.
        let vocab_map = match checkpoint.metadata.extras.get("vocab") {
            Some(CheckpointValue::Map(m)) => m,
            _ => {
                return Err(StanzaError::model(
                    "lemma",
                    "checkpoint metadata missing 'vocab' map with 'char' and 'pos' entries",
                ));
            }
        };
        let char_vocab = Seq2SeqVocab::from_checkpoint_value(
            vocab_map
                .get("char")
                .ok_or_else(|| StanzaError::model("lemma", "lemma vocab missing 'char' entry"))?,
        )?;
        let pos_vocab = Seq2SeqVocab::from_checkpoint_value(
            vocab_map
                .get("pos")
                .ok_or_else(|| StanzaError::model("lemma", "lemma vocab missing 'pos' entry"))?,
        )?;

        let config =
            LemmaConfig::from_checkpoint_map(&checkpoint.metadata.config, &char_vocab, &pos_vocab)?;
        let pos_dict = parse_lemma_dicts(&checkpoint.metadata.extras)?;

        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new(
            config.clone(),
            char_vocab,
            pos_vocab,
            pos_dict,
            device.clone(),
            &mut rng,
        )?;

        if !config.dict_only {
            let mut load_ckpt =
                Checkpoint::new(checkpoint.format).with_metadata(checkpoint.metadata.clone());
            for (k, v) in &checkpoint.tensors {
                if k.as_str() != "SOS_tensor"
                    && !k.starts_with("contextual_embedding.")
                    && !k.starts_with("contextual.")
                {
                    load_ckpt.insert_tensor(k.clone(), v.clone());
                }
            }
            load_ckpt.load_into_store(&model.store, true)?;
        }

        if let Some(ctx_val) = checkpoint.metadata.extras.get("contextual") {
            let entries: Vec<(usize, &BTreeMap<String, CheckpointValue>)> = match ctx_val {
                CheckpointValue::Null => Vec::new(),
                CheckpointValue::List(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for (idx, item) in items.iter().enumerate() {
                        let CheckpointValue::Map(map) = item else {
                            return Err(StanzaError::model(
                                "lemma",
                                format!("contextual entry {idx} must be a map"),
                            ));
                        };
                        out.push((idx, map));
                    }
                    out
                }
                CheckpointValue::Map(map) => {
                    let mut pairs: Vec<(usize, &BTreeMap<String, CheckpointValue>)> =
                        Vec::with_capacity(map.len());
                    for (k, v) in map {
                        let idx = k.parse::<usize>().map_err(|_| {
                            StanzaError::model(
                                "lemma",
                                format!("contextual map key '{k}' must be a non-negative integer"),
                            )
                        })?;
                        let CheckpointValue::Map(inner) = v else {
                            return Err(StanzaError::model(
                                "lemma",
                                format!("contextual entry '{k}' must be a map"),
                            ));
                        };
                        pairs.push((idx, inner));
                    }
                    pairs.sort_by_key(|(idx, _)| *idx);
                    pairs
                }
                _ => {
                    return Err(StanzaError::model(
                        "lemma",
                        "invalid 'contextual' field in lemma checkpoint metadata",
                    ));
                }
            };

            let mut classifiers = Vec::with_capacity(entries.len());
            for (idx, entry_meta) in entries {
                let prefix = format!("contextual.{idx}.");
                let mut sub_tensors = BTreeMap::new();
                for (k, v) in &checkpoint.tensors {
                    if let Some(rest) = k.strip_prefix(&prefix) {
                        sub_tensors.insert(rest.to_string(), v.clone());
                    }
                }
                if sub_tensors.is_empty() {
                    return Err(StanzaError::model(
                        "lemma",
                        format!(
                            "contextual classifier #{idx} tensors are missing from checkpoint; convert legacy list-in-.pt checkpoint to a canonical safetensors bundle or provide a standalone classifier file"
                        ),
                    ));
                }
                let clf = LemmaClassifierModel::from_embedded(
                    entry_meta,
                    &sub_tensors,
                    device.clone(),
                    pretrain.clone(),
                    charmodel_forward.clone(),
                    charmodel_backward.clone(),
                    bert_embedder.clone(),
                )?;
                classifiers.push(Arc::new(clf));
            }
            model.contextual_lemmatizers = classifiers;
        }

        Ok(model)
    }

    /// Loads a [`LemmaModel`] from disk (`.safetensors`, bundle directory, ZIP `.pt`, or legacy `.pt`).
    pub fn load(path: impl AsRef<Path>, device: ComputeDevice) -> Result<Self> {
        Self::load_with_aux(
            path,
            device,
            &CheckpointLoadOptions::new(),
            None,
            None,
            None,
            None,
        )
    }

    /// Loads a [`LemmaModel`] from disk with optional auxiliary foundation models and dict-in-`.pt`
    /// `'contextual'` second-pass tensor loading (`DQ-151`, `STOP-0` ruling 1).
    pub fn load_with_aux(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
        pretrain: Option<Arc<Pretrain>>,
        charmodel_forward: Option<Arc<CharLm>>,
        charmodel_backward: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let mut ckpt = load_model_bundle(path_ref, &device, options)?;

        // For dict-structured `.pt` contextual payloads, attempt a second-pass extraction under "contextual".
        let needs_second_pass = matches!(
            ckpt.metadata.extras.get("contextual"),
            Some(CheckpointValue::Map(m)) if !m.is_empty()
        ) && !ckpt.tensors.keys().any(|k| k.starts_with("contextual."));
        if needs_second_pass && !path_ref.is_dir() {
            let ctx_opts = options.clone().with_top_level_key("contextual");
            if let Ok(ctx_ckpt) = load_model_bundle(path_ref, &device, &ctx_opts) {
                for (k, v) in ctx_ckpt.tensors {
                    ckpt.insert_tensor(format!("contextual.{k}"), v);
                }
            }
        }

        Self::from_checkpoint_with_aux(
            &ckpt,
            device,
            pretrain,
            charmodel_forward,
            charmodel_backward,
            bert_embedder,
        )
    }

    /// Exports this model to a [`Checkpoint`] with canonical plain JSON `pos_dict` metadata
    /// and embedded `contextual.{i}.*` tensors for any attached [`LemmaClassifierModel`]s.
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut metadata = CheckpointMetadata::new().with_model_kind("lemma");
        metadata.config = self.config.to_checkpoint_map();

        let mut vocab_map = BTreeMap::new();
        vocab_map.insert("char".to_string(), self.char_vocab.to_checkpoint_value());
        vocab_map.insert("pos".to_string(), self.pos_vocab.to_checkpoint_value());
        metadata
            .extras
            .insert("vocab".to_string(), CheckpointValue::Map(vocab_map));

        let mut dict_outer = BTreeMap::new();
        for (pos, inner) in &self.pos_dict {
            let mut inner_map = BTreeMap::new();
            for (word, lemma) in inner {
                inner_map.insert(word.clone(), CheckpointValue::String(lemma.clone()));
            }
            dict_outer.insert(pos.clone(), CheckpointValue::Map(inner_map));
        }
        metadata
            .extras
            .insert("dicts".to_string(), CheckpointValue::Map(dict_outer));
        metadata.extras.insert(
            "dicts_version".to_string(),
            CheckpointValue::Int(DICTS_VERSION_POS_JSON_GZIP),
        );
        let contextual_meta: Vec<CheckpointValue> = self
            .contextual_lemmatizers
            .iter()
            .map(|clf| clf.to_metadata_value())
            .collect();
        metadata.extras.insert(
            "contextual".to_string(),
            CheckpointValue::List(contextual_meta),
        );

        let mut checkpoint =
            Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(metadata);
        if !self.config.dict_only {
            for (name, tensor) in self.store.export_tensors()? {
                checkpoint.insert_tensor(name, tensor);
            }
        }
        for (idx, clf) in self.contextual_lemmatizers.iter().enumerate() {
            let prefix = format!("contextual.{idx}");
            for (name, tensor) in clf.export_prefixed_tensors(&prefix)? {
                checkpoint.insert_tensor(name, tensor);
            }
        }
        Ok(checkpoint)
    }

    /// Persists this model to a canonical `safetensors` bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }
}

fn parse_lemma_dicts(
    extras: &BTreeMap<String, CheckpointValue>,
) -> Result<BTreeMap<String, BTreeMap<String, String>>> {
    let version = match extras.get("dicts_version") {
        None | Some(CheckpointValue::Null) => DICTS_VERSION_LEGACY,
        Some(CheckpointValue::Int(v)) => *v,
        Some(_) => {
            return Err(StanzaError::checkpoint(
                "lemma checkpoint 'dicts_version' must be an integer",
            ));
        }
    };

    if version == DICTS_VERSION_POS_PICKLE {
        return Err(StanzaError::checkpoint(
            "lemma checkpoint uses insecure pickle-based dicts_version=2; convert to v3 gzip+JSON or canonical bundle",
        ));
    }

    let Some(dicts_val) = extras.get("dicts") else {
        return Ok(BTreeMap::new());
    };

    match dicts_val {
        CheckpointValue::Null => Ok(BTreeMap::new()),
        CheckpointValue::Map(outer) => parse_nested_pos_dict_map(outer),
        CheckpointValue::String(json_str) => parse_pos_dict_json_str(json_str),
        CheckpointValue::Bytes(raw) => {
            let json_bytes = if is_gzip_bytes(raw) {
                gunzip_with_limit(raw, DEFAULT_MAX_GZIP_OUTPUT_BYTES)?
            } else {
                raw.clone()
            };
            let json_str = std::str::from_utf8(&json_bytes).map_err(|err| {
                StanzaError::checkpoint(format!(
                    "lemma v3 dictionary JSON payload is not valid UTF-8: {err}"
                ))
            })?;
            parse_pos_dict_json_str(json_str)
        }
        CheckpointValue::List(items) if version == DICTS_VERSION_LEGACY && items.len() == 2 => {
            // Legacy (word_dict, composite_dict) tuple: if composite_dict is empty or string-keyed,
            // accept it; legacy Python tuple keys are rejected upstream by pickle_safe with E403.
            let mut out = BTreeMap::new();
            if let CheckpointValue::Map(word_map) = &items[0] {
                let mut fallback = BTreeMap::new();
                for (w, l) in word_map {
                    if let CheckpointValue::String(lem) = l {
                        fallback.insert(w.clone(), lem.clone());
                    }
                }
                if !fallback.is_empty() {
                    out.insert(POS_INDEPENDENT_KEY.to_string(), fallback);
                }
            }
            if let CheckpointValue::Map(comp_map) = &items[1]
                && !comp_map.is_empty()
            {
                return Err(StanzaError::checkpoint(
                    "legacy v1 lemma composite_dict with tuple keys requires conversion to v3 JSON or canonical safetensors bundle",
                ));
            }
            Ok(out)
        }
        _ => Err(StanzaError::checkpoint(format!(
            "unsupported lemma 'dicts' payload for dicts_version={version}; convert legacy checkpoints to v3 JSON or canonical bundle"
        ))),
    }
}

fn parse_nested_pos_dict_map(
    outer: &BTreeMap<String, CheckpointValue>,
) -> Result<BTreeMap<String, BTreeMap<String, String>>> {
    let mut out = BTreeMap::new();
    for (pos, inner_val) in outer {
        let CheckpointValue::Map(inner_map) = inner_val else {
            return Err(StanzaError::checkpoint(format!(
                "lemma pos_dict entry '{pos}' must be a map"
            )));
        };
        let mut words = BTreeMap::new();
        for (word, lemma_val) in inner_map {
            match lemma_val {
                CheckpointValue::String(s) => {
                    words.insert(word.clone(), s.clone());
                }
                _ => {
                    return Err(StanzaError::checkpoint(format!(
                        "lemma pos_dict['{pos}']['{word}'] must be a string"
                    )));
                }
            }
        }
        out.insert(pos.clone(), words);
    }
    Ok(out)
}

fn parse_pos_dict_json_str(json_str: &str) -> Result<BTreeMap<String, BTreeMap<String, String>>> {
    infra_serde::from_json_str(json_str).map_err(|err| {
        StanzaError::checkpoint(format!("failed to parse lemma v3 JSON dictionary: {err}"))
    })
}
