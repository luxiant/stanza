//! Word-level neural coreference resolution model (`CorefModel`, `DQ-164`).
//!
//! Mirrors Stanza v1.15.1 `stanza/models/coref/` across all six canonical submodules:
//! - `we.*` (`WordEncoder`): subword attention pooling over contextual embeddings.
//! - `rough_scorer.*` (`RoughScorer`): bilinear top-`k` antecedent pruner.
//! - `pw.*` (`PairwiseEncoder`): distance bucket and speaker-equality embeddings
//!   (retaining `pw.genre_emb.weight` in `ParamStore` for checkpoint compatibility).
//! - `a_scorer.*` (`AnaphoricityScorer`): pairwise FFNN with optional `start_map`
//!   for singleton detection.
//! - `sp.*` (`SpanPredictor`): relative-distance FFNN + 2-layer 1-D CNN span boundary predictor.
//! - `zeros_predictor.*`: 2-layer ReLU MLP retained for checkpoint compatibility and
//!   optional focal-loss training.

// DD:DQ-164 — Implements Word-Level CorefModel with 6 canonical submodules, dual HF/embed_sentences paths, CorefLoss + span CE + focal loss, and 3-format checkpoints.
// DD:DQ-102 — Keeps CorefModel strictly Send + Sync with immutable &self inference.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    ComputeDevice, ContextualEmbedder, Conv1d, Conv1dConfig, DType, DeterministicRng, Dropout,
    Embedding, ExecutionMode, InitStrategy, Linear, LoraAdapter, ParamScope, ParamStore,
    SubwordBatch, SubwordTokenizer, Tensor, save_checkpoint,
};

use crate::bridge::{extract_prefixed_lora_from_checkpoint, load_lora_adapter_from_path};
use crate::common::{ConfigReader, load_model_bundle, new_param_store, usize_slice_to_u32_tensor};
use crate::coref::cluster::cluster_word_heads;
use crate::subword::HfSubwordTokenizer;

/// Default maximum subword window length (`bert_window_size = 512`).
pub const DEFAULT_BERT_WINDOW_SIZE: usize = 512;

/// Default rough-scoring candidate count (`rough_k = 50`).
pub const DEFAULT_ROUGH_K: usize = 50;

/// Default maximum span length (`max_span_len = 64`).
pub const DEFAULT_MAX_SPAN_LEN: usize = 64;

/// Default pairwise anaphoricity scoring batch size (`a_scoring_batch_size = 512`).
pub const DEFAULT_A_SCORING_BATCH_SIZE: usize = 512;

/// Default pairwise feature embedding width (`embedding_size = 20`).
pub const DEFAULT_EMBEDDING_SIZE: usize = 20;

/// Default span predictor relative-distance embedding width (`sp_embedding_size = 64`).
pub const DEFAULT_SP_EMBEDDING_SIZE: usize = 64;

/// Default span predictor intermediate FFNN hidden size (`256`).
pub const DEFAULT_SP_HIDDEN_SIZE: usize = 256;

/// Default span predictor conv input channel width (`64`).
pub const DEFAULT_SP_CONV_CHANNELS: usize = 64;

/// Default anaphoricity FFNN hidden width (`hidden_size = 1024`).
pub const DEFAULT_HIDDEN_SIZE: usize = 1024;

/// Default anaphoricity FFNN hidden layer count (`n_hidden_layers = 1`).
pub const DEFAULT_N_HIDDEN_LAYERS: usize = 1;

/// Default dropout rate (`dropout_rate = 0.3`).
pub const DEFAULT_DROPOUT_RATE: f64 = 0.3;

/// Default BCE loss weight inside `CorefLoss` (`bce_loss_weight = 0.5`).
pub const DEFAULT_BCE_LOSS_WEIGHT: f64 = 0.5;

/// Small positive dummy score matching upstream `stanza/models/coref/const.py::EPSILON`.
const COREF_EPSILON: f64 = 1e-7;

/// Large finite negative score used in differentiable masking to avoid `0 * inf = NaN` in autograd
/// while matching `-inf` numerically in `exp`, `argmax`, and `clamp(-50, 50)`.
const MASK_NEG_LARGE: f64 = -1.0e9;

/// Number of OntoNotes genre buckets retained in `pw.genre_emb` (`["bc","bn","mz","nw","pt","tc","wb"]`).
const NUM_GENRE_BUCKETS: usize = 7;

/// Number of distance buckets in `pw.distance_emb`.
const NUM_DISTANCE_BUCKETS: usize = 9;

/// Number of relative position buckets in `sp.emb` (`[-63, 63]` plus `127` for `too_far`).
const NUM_SPAN_DISTANCE_BUCKETS: usize = 128;

/// Chunk size used when forwarding batched subword windows through the transformer (`model.py:628`).
const BERT_WINDOW_BATCH_CHUNK: usize = 1024;

// DD:DQ-263 — Marks CorefConfig #[non_exhaustive] for v1.0.0 SemVer surface consistency.
/// Configuration for [`CorefModel`] mirroring upstream `stanza/models/coref/config.py`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CorefConfig {
    /// Logical identifier or local directory path for the contextual backbone.
    pub bert_model: String,
    /// Maximum subword window length per transformer pass (default `512`).
    pub bert_window_size: usize,
    /// Pairwise distance/speaker/genre embedding dimension (default `20`).
    pub embedding_size: usize,
    /// Span predictor relative-distance embedding dimension (default `64`).
    pub sp_embedding_size: usize,
    /// Span predictor intermediate FFNN hidden dimension (default `256`).
    pub sp_hidden_size: usize,
    /// Span predictor conv input channel dimension (default `64`).
    pub sp_conv_in_channels: usize,
    /// Number of candidate words scored per batch in `AnaphoricityScorer` (default `512`).
    pub a_scoring_batch_size: usize,
    /// Hidden width of `AnaphoricityScorer` FFNN layers (default `1024`).
    pub hidden_size: usize,
    /// Number of hidden layers in `AnaphoricityScorer` (default `1`).
    pub n_hidden_layers: usize,
    /// Maximum span length (default `64`).
    pub max_span_len: usize,
    /// Top-`k` antecedents retained by `RoughScorer` (default `50`).
    pub rough_k: usize,
    /// Whether to include speaker-equality features alongside distance buckets (default `true`).
    pub full_pairwise: bool,
    /// Whether to predict singleton clusters via `a_scorer.start_map` (default `true`).
    pub singletons: bool,
    /// Whether first occurrences of multi-mention clusters act as singleton starts in training (default `true`).
    pub clusters_starts_are_singletons: bool,
    /// Dropout probability across `we`, `rough_scorer`, `pw`, `a_scorer` (default `0.3`).
    pub dropout_rate: f64,
    /// Weight of BCE term in `CorefLoss = NLML + bce_loss_weight * BCE` (default `0.5`).
    pub bce_loss_weight: f64,
    /// Whether the upstream checkpoint trained `zeros_predictor` (default `false`).
    pub use_zeros: bool,
    /// Whether the contextual backbone carries a `'bert_lora'` PEFT adapter (default `false`).
    pub lora: bool,
}

impl Default for CorefConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl CorefConfig {
    /// Creates a [`CorefConfig`] populated with Stanza v1.15.1 upstream defaults.
    pub fn new() -> Self {
        Self {
            bert_model: String::new(),
            bert_window_size: DEFAULT_BERT_WINDOW_SIZE,
            embedding_size: DEFAULT_EMBEDDING_SIZE,
            sp_embedding_size: DEFAULT_SP_EMBEDDING_SIZE,
            sp_hidden_size: DEFAULT_SP_HIDDEN_SIZE,
            sp_conv_in_channels: DEFAULT_SP_CONV_CHANNELS,
            a_scoring_batch_size: DEFAULT_A_SCORING_BATCH_SIZE,
            hidden_size: DEFAULT_HIDDEN_SIZE,
            n_hidden_layers: DEFAULT_N_HIDDEN_LAYERS,
            max_span_len: DEFAULT_MAX_SPAN_LEN,
            rough_k: DEFAULT_ROUGH_K,
            full_pairwise: true,
            singletons: true,
            clusters_starts_are_singletons: true,
            dropout_rate: DEFAULT_DROPOUT_RATE,
            bce_loss_weight: DEFAULT_BCE_LOSS_WEIGHT,
            use_zeros: false,
            lora: false,
        }
    }

    /// Validates all configuration parameters, returning `StanzaError::Model` (`E406`) on violations.
    pub fn validate(&self) -> Result<()> {
        if self.bert_window_size < 3 {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "CorefConfig.bert_window_size must be >= 3 (to hold CLS/SEP + >=1 token), got {}",
                    self.bert_window_size
                ),
            ));
        }
        if self.embedding_size == 0
            || self.sp_embedding_size == 0
            || self.sp_hidden_size == 0
            || self.sp_conv_in_channels == 0
            || self.a_scoring_batch_size == 0
            || self.max_span_len == 0
            || self.rough_k == 0
        {
            return Err(StanzaError::model(
                "coref",
                "CorefConfig dimensions, batch size, max_span_len, and rough_k must be positive",
            ));
        }
        if self.n_hidden_layers > 0 && self.hidden_size == 0 {
            return Err(StanzaError::model(
                "coref",
                "CorefConfig.hidden_size must be positive when n_hidden_layers > 0",
            ));
        }
        if !self.dropout_rate.is_finite() || !(0.0..1.0).contains(&self.dropout_rate) {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "CorefConfig.dropout_rate must lie in [0.0, 1.0), got {}",
                    self.dropout_rate
                ),
            ));
        }
        if !self.bce_loss_weight.is_finite() || !(0.0..=1.0).contains(&self.bce_loss_weight) {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "CorefConfig.bce_loss_weight must lie in [0.0, 1.0], got {}",
                    self.bce_loss_weight
                ),
            ));
        }
        Ok(())
    }

    /// Serializes this configuration into a checkpoint metadata map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "bert_model".to_string(),
            CheckpointValue::String(self.bert_model.clone()),
        );
        map.insert(
            "bert_window_size".to_string(),
            CheckpointValue::Int(self.bert_window_size as i64),
        );
        map.insert(
            "embedding_size".to_string(),
            CheckpointValue::Int(self.embedding_size as i64),
        );
        map.insert(
            "sp_embedding_size".to_string(),
            CheckpointValue::Int(self.sp_embedding_size as i64),
        );
        map.insert(
            "sp_hidden_size".to_string(),
            CheckpointValue::Int(self.sp_hidden_size as i64),
        );
        map.insert(
            "sp_conv_in_channels".to_string(),
            CheckpointValue::Int(self.sp_conv_in_channels as i64),
        );
        map.insert(
            "a_scoring_batch_size".to_string(),
            CheckpointValue::Int(self.a_scoring_batch_size as i64),
        );
        map.insert(
            "hidden_size".to_string(),
            CheckpointValue::Int(self.hidden_size as i64),
        );
        map.insert(
            "n_hidden_layers".to_string(),
            CheckpointValue::Int(self.n_hidden_layers as i64),
        );
        map.insert(
            "max_span_len".to_string(),
            CheckpointValue::Int(self.max_span_len as i64),
        );
        map.insert(
            "rough_k".to_string(),
            CheckpointValue::Int(self.rough_k as i64),
        );
        map.insert(
            "full_pairwise".to_string(),
            CheckpointValue::Bool(self.full_pairwise),
        );
        map.insert(
            "singletons".to_string(),
            CheckpointValue::Bool(self.singletons),
        );
        map.insert(
            "clusters_starts_are_singletons".to_string(),
            CheckpointValue::Bool(self.clusters_starts_are_singletons),
        );
        map.insert(
            "dropout_rate".to_string(),
            CheckpointValue::Float(self.dropout_rate),
        );
        map.insert(
            "bce_loss_weight".to_string(),
            CheckpointValue::Float(self.bce_loss_weight),
        );
        map.insert(
            "use_zeros".to_string(),
            CheckpointValue::Bool(self.use_zeros),
        );
        map.insert("lora".to_string(), CheckpointValue::Bool(self.lora));
        map
    }

    /// Parses a [`CorefConfig`] from a checkpoint `config` metadata map.
    pub fn from_checkpoint_map(map: &BTreeMap<String, CheckpointValue>) -> Result<Self> {
        if map.is_empty() {
            return Err(StanzaError::model(
                "coref",
                "coref checkpoint missing required 'config' metadata",
            ));
        }
        let reader = ConfigReader::new("coref", map);
        let cfg = Self {
            bert_model: reader.str_or("bert_model", "")?.to_string(),
            bert_window_size: reader.usize_or("bert_window_size", DEFAULT_BERT_WINDOW_SIZE)?,
            embedding_size: reader.usize_or("embedding_size", DEFAULT_EMBEDDING_SIZE)?,
            sp_embedding_size: reader.usize_or("sp_embedding_size", DEFAULT_SP_EMBEDDING_SIZE)?,
            sp_hidden_size: reader.usize_or("sp_hidden_size", DEFAULT_SP_HIDDEN_SIZE)?,
            sp_conv_in_channels: reader
                .usize_or("sp_conv_in_channels", DEFAULT_SP_CONV_CHANNELS)?,
            a_scoring_batch_size: reader
                .usize_or("a_scoring_batch_size", DEFAULT_A_SCORING_BATCH_SIZE)?,
            hidden_size: reader.usize_or("hidden_size", DEFAULT_HIDDEN_SIZE)?,
            n_hidden_layers: reader.usize_or("n_hidden_layers", DEFAULT_N_HIDDEN_LAYERS)?,
            max_span_len: reader.usize_or("max_span_len", DEFAULT_MAX_SPAN_LEN)?,
            rough_k: reader.usize_or("rough_k", DEFAULT_ROUGH_K)?,
            full_pairwise: reader.bool_or("full_pairwise", true)?,
            singletons: reader.bool_or("singletons", true)?,
            clusters_starts_are_singletons: reader
                .bool_or("clusters_starts_are_singletons", true)?,
            dropout_rate: reader.f64_or("dropout_rate", DEFAULT_DROPOUT_RATE)?,
            bce_loss_weight: reader.f64_or("bce_loss_weight", DEFAULT_BCE_LOSS_WEIGHT)?,
            use_zeros: reader.bool_or("use_zeros", false)?,
            lora: reader.bool_or("lora", false)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parses a [`CorefConfig`] from a JSON object string (such as a bundle `config.json` file).
    pub fn from_json_str(json_str: &str) -> Result<Self> {
        let parsed: serde_json::Value = serde_json::from_str(json_str).map_err(|err| {
            StanzaError::model("coref", format!("corrupt coref config.json payload: {err}"))
        })?;
        let Some(obj) = parsed.as_object() else {
            return Err(StanzaError::model(
                "coref",
                "coref config.json root must be a JSON object",
            ));
        };
        let mut map = BTreeMap::new();
        for (k, v) in obj {
            let cv = match v {
                serde_json::Value::Null => CheckpointValue::Null,
                serde_json::Value::Bool(b) => CheckpointValue::Bool(*b),
                serde_json::Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        CheckpointValue::Int(i)
                    } else if let Some(f) = n.as_f64() {
                        CheckpointValue::Float(f)
                    } else {
                        continue;
                    }
                }
                serde_json::Value::String(s) => CheckpointValue::String(s.clone()),
                _ => continue,
            };
            map.insert(k.clone(), cv);
        }
        Self::from_checkpoint_map(&map)
    }
}

/// Flattened document input consumed by [`CorefModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorefDocInput {
    /// Document identifier (for diagnostics and genre prefix compatibility).
    pub document_id: String,
    /// Document-wide sequence of regular word surface forms.
    pub cased_words: Vec<String>,
    /// 0-based sentence index for each word in `cased_words` (same length as `cased_words`).
    pub sent_id: Vec<usize>,
    /// Speaker label for each word in `cased_words` (same length, or empty to default to `"_"`).
    pub speaker: Vec<String>,
}

impl CorefDocInput {
    /// Constructs a [`CorefDocInput`] from per-sentence word lists and optional per-sentence speakers.
    pub fn from_sentences(
        document_id: impl Into<String>,
        sentences: &[Vec<String>],
        sentence_speakers: Option<&[Option<String>]>,
    ) -> Self {
        let mut cased_words = Vec::new();
        let mut sent_id = Vec::new();
        let mut speaker = Vec::new();
        for (s_idx, words) in sentences.iter().enumerate() {
            let spk = sentence_speakers
                .and_then(|arr| arr.get(s_idx))
                .and_then(|opt| opt.as_deref())
                .unwrap_or("_");
            for word in words {
                cased_words.push(word.clone());
                sent_id.push(s_idx);
                speaker.push(spk.to_string());
            }
        }
        Self {
            document_id: document_id.into(),
            cased_words,
            sent_id,
            speaker,
        }
    }

    /// Returns `true` when the document has zero words.
    pub fn is_empty(&self) -> bool {
        self.cased_words.is_empty()
    }

    /// Validates internal alignment invariants, returning `E406` on mismatches.
    pub fn validate(&self) -> Result<()> {
        if self.cased_words.len() != self.sent_id.len() {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "CorefDocInput length mismatch: {} words vs {} sent_id entries",
                    self.cased_words.len(),
                    self.sent_id.len()
                ),
            ));
        }
        if !self.speaker.is_empty() && self.speaker.len() != self.cased_words.len() {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "CorefDocInput speaker length mismatch: {} words vs {} speaker entries",
                    self.cased_words.len(),
                    self.speaker.len()
                ),
            ));
        }
        for pair in self.sent_id.windows(2) {
            if pair[1] < pair[0] {
                return Err(StanzaError::model(
                    "coref",
                    "CorefDocInput.sent_id must be non-decreasing across words",
                ));
            }
        }
        Ok(())
    }
}

/// Gold coreference annotations used by [`CorefModel::forward_loss`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorefGoldAnnotation {
    /// Gold word-head clusters (each cluster contains 0-based document word indices).
    pub word_clusters: Vec<Vec<usize>>,
    /// Gold `(head_word, start_word, end_word_exclusive)` spans in document word coordinates.
    pub head2span: Vec<(usize, usize, usize)>,
    /// Optional binary zero-anaphora labels aligned with `sorted(head2span)` for focal-loss training.
    pub is_zero: Option<Vec<bool>>,
}

// DD:DQ-263 — Marks CorefForwardOutput #[non_exhaustive] for SemVer-safe output evolution.
/// Structured output returned by [`CorefModel::forward`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CorefForwardOutput {
    /// Pairwise anaphoricity logits of shape `[n_words, k_eff + 1]` (or `k_eff + 2` with singletons).
    pub coref_scores: Option<Tensor>,
    /// Selected top-`k_eff` antecedent indices per word (`[n_words][k_eff]`).
    pub top_indices: Vec<Vec<usize>>,
    /// Predicted head-word clusters (`Vec<Vec<doc_word_idx>>`).
    pub word_clusters: Vec<Vec<usize>>,
    /// Predicted document-level half-open word span clusters (`Vec<Vec<(start, end)>>`).
    pub span_clusters: Vec<Vec<(usize, usize)>>,
    /// Optional span boundary scores `[n_heads, n_words, 2]` produced by `SpanPredictor`.
    pub span_scores: Option<Tensor>,
    /// Zero-anaphora scores `[n_mentions, 1]` produced by `zeros_predictor`.
    pub zero_scores: Option<Tensor>,
}

impl CorefForwardOutput {
    /// Constructs an empty output for a 0-word document.
    pub const fn empty() -> Self {
        Self {
            coref_scores: None,
            top_indices: Vec::new(),
            word_clusters: Vec::new(),
            span_clusters: Vec::new(),
            span_scores: None,
            zero_scores: None,
        }
    }
}

struct WordEncoder {
    attn: Linear,
    dropout: Dropout,
}

impl WordEncoder {
    fn new(
        scope: &ParamScope,
        bert_emb: usize,
        dropout_rate: f64,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let attn = Linear::new(&scope.push("attn"), bert_emb, 1, true, rng)?;
        let dropout = Dropout::new(dropout_rate)?;
        Ok(Self { attn, dropout })
    }

    fn forward(
        &self,
        bert_out: &Tensor,
        word2subword: &[(usize, usize)],
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let n_subtokens = bert_out.dims()[0];
        let raw_scores = self.attn.forward(bert_out, mode)?.squeeze(1)?; // [n_subtokens]
        let mut word_vecs: Vec<Tensor> = Vec::with_capacity(word2subword.len());
        for &(start, end) in word2subword {
            if start >= end || end > n_subtokens {
                return Err(StanzaError::model(
                    "coref",
                    format!(
                        "invalid word2subword boundary ({start}, {end}) for {n_subtokens} subwords"
                    ),
                ));
            }
            let len = end - start;
            let sub_scores = raw_scores.narrow(0, start, len)?;
            let weights = sub_scores.softmax(0)?.unsqueeze(0)?; // [1, len]
            let sub_vecs = bert_out.narrow(0, start, len)?; // [len, H]
            let pooled = weights.matmul(&sub_vecs)?; // [1, H]
            word_vecs.push(pooled);
        }
        let refs: Vec<&Tensor> = word_vecs.iter().collect();
        let words = Tensor::cat(&refs, 0)?; // [n_words, H]
        self.dropout.forward(&words, mode, rng)
    }
}

type RoughScoreOutput = (Tensor, Vec<Vec<usize>>, Vec<Vec<bool>>);
type SpanPredictionOutput = (Vec<Vec<(usize, usize)>>, Option<Tensor>);

struct RoughScorer {
    bilinear: Linear,
    dropout: Dropout,
    k: usize,
}

impl RoughScorer {
    fn new(
        scope: &ParamScope,
        bert_emb: usize,
        dropout_rate: f64,
        k: usize,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let bilinear = Linear::new(&scope.push("bilinear"), bert_emb, bert_emb, true, rng)?;
        let dropout = Dropout::new(dropout_rate)?;
        Ok(Self {
            bilinear,
            dropout,
            k,
        })
    }

    fn forward(
        &self,
        mentions: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
        device: &ComputeDevice,
    ) -> Result<RoughScoreOutput> {
        let n_words = mentions.dims()[0];
        let k_eff = self.k.min(n_words);
        let proj = self
            .dropout
            .forward(&self.bilinear.forward(mentions, mode)?, mode, rng)?;
        let bilinear_scores = proj.matmul(&mentions.transpose(0, 1)?)?; // [N, N]

        let mut valid_mask_u8 = vec![0u8; n_words * n_words];
        for i in 0..n_words {
            for j in 0..i {
                valid_mask_u8[i * n_words + j] = 1;
            }
        }
        let valid_mask = Tensor::from_slice_u8(&valid_mask_u8, [n_words, n_words], device)?;
        let neg_fill = Tensor::full(MASK_NEG_LARGE, [n_words, n_words], DType::F32, device)?;
        let rough_scores = valid_mask.where_cond(&bilinear_scores, &neg_fill)?;

        let raw_vals = rough_scores
            .to_device(&ComputeDevice::cpu())?
            .to_vec_f32()?;
        if raw_vals.iter().any(|v| !v.is_finite()) {
            return Err(StanzaError::tensor(
                "CorefModel RoughScorer produced non-finite scores",
            ));
        }

        let mut top_indices: Vec<Vec<usize>> = Vec::with_capacity(n_words);
        let mut valid_top: Vec<Vec<bool>> = Vec::with_capacity(n_words);
        let mut flat_indices: Vec<u32> = Vec::with_capacity(n_words * k_eff);

        for i in 0..n_words {
            let row = &raw_vals[i * n_words..(i + 1) * n_words];
            let mut cols: Vec<usize> = (0..n_words).collect();
            cols.sort_by(|&a, &b| {
                let va = row[a];
                let vb = row[b];
                vb.total_cmp(&va).then_with(|| a.cmp(&b))
            });
            cols.truncate(k_eff);
            let mut row_valid = Vec::with_capacity(k_eff);
            for &col in &cols {
                row_valid.push(col < i);
                flat_indices.push(col as u32);
            }
            top_indices.push(cols);
            valid_top.push(row_valid);
        }

        let idx_tensor = Tensor::from_slice_u32(&flat_indices, [n_words, k_eff], device)?;
        let top_rough_scores = rough_scores.gather(&idx_tensor, 1)?;
        Ok((top_rough_scores, top_indices, valid_top))
    }
}

struct PairwiseEncoder {
    _genre_emb: Embedding,
    distance_emb: Embedding,
    speaker_emb: Embedding,
    dropout: Dropout,
    full_pairwise: bool,
    out_dim: usize,
}

impl PairwiseEncoder {
    fn new(
        scope: &ParamScope,
        embedding_size: usize,
        dropout_rate: f64,
        full_pairwise: bool,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let genre_emb = Embedding::new(
            &scope.push("genre_emb"),
            NUM_GENRE_BUCKETS,
            embedding_size,
            None,
            rng,
        )?;
        let distance_emb = Embedding::new(
            &scope.push("distance_emb"),
            NUM_DISTANCE_BUCKETS,
            embedding_size,
            None,
            rng,
        )?;
        let speaker_emb = Embedding::new(&scope.push("speaker_emb"), 2, embedding_size, None, rng)?;
        let dropout = Dropout::new(dropout_rate)?;
        let out_dim = if full_pairwise {
            embedding_size * 2
        } else {
            embedding_size
        };
        Ok(Self {
            _genre_emb: genre_emb,
            distance_emb,
            speaker_emb,
            dropout,
            full_pairwise,
            out_dim,
        })
    }

    fn forward(
        &self,
        top_indices: &[Vec<usize>],
        speakers: &[String],
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
        device: &ComputeDevice,
    ) -> Result<Tensor> {
        let n_words = top_indices.len();
        let k_eff = top_indices.first().map_or(0, Vec::len);
        let mut dist_ids: Vec<u32> = Vec::with_capacity(n_words * k_eff);
        let mut spk_ids: Vec<u32> = Vec::with_capacity(n_words * k_eff);

        let mut str2int: BTreeMap<&str, usize> = BTreeMap::new();
        let mut word_spk: Vec<usize> = Vec::with_capacity(n_words);
        for i in 0..n_words {
            let s = speakers.get(i).map(String::as_str).unwrap_or("speaker#1");
            let next_id = str2int.len();
            let id = *str2int.entry(s).or_insert(next_id);
            word_spk.push(id);
        }

        for (i, row) in top_indices.iter().enumerate() {
            for &j in row {
                let raw_dist = (i as isize - j as isize).max(1) as usize;
                let bucket = if raw_dist < 5 {
                    raw_dist - 1
                } else {
                    let log_d = ((raw_dist as f64).log2().floor() as usize).min(6);
                    log_d + 2
                };
                dist_ids.push(bucket as u32);
                let same = u32::from(word_spk[i] == word_spk[j]);
                spk_ids.push(same);
            }
        }

        let dist_tensor = Tensor::from_slice_u32(&dist_ids, [n_words, k_eff], device)?;
        let dist_vec = self.distance_emb.forward(&dist_tensor, mode)?;
        if !self.full_pairwise {
            return self.dropout.forward(&dist_vec, mode, rng);
        }
        let spk_tensor = Tensor::from_slice_u32(&spk_ids, [n_words, k_eff], device)?;
        let spk_vec = self.speaker_emb.forward(&spk_tensor, mode)?;
        let combined = Tensor::cat(&[&spk_vec, &dist_vec], 2)?;
        self.dropout.forward(&combined, mode, rng)
    }
}

struct AnaphoricityScorer {
    hidden_layers: Vec<Linear>,
    dropout: Dropout,
    out: Linear,
    start_map: Option<Linear>,
}

impl AnaphoricityScorer {
    fn new(
        scope: &ParamScope,
        in_features: usize,
        config: &CorefConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let mut hidden_layers = Vec::with_capacity(config.n_hidden_layers);
        let hidden_scope = scope.push("hidden");
        let mut cur_dim = in_features;
        for i in 0..config.n_hidden_layers {
            // Upstream nn.Sequential interleaves [Linear, LeakyReLU, Dropout] at stride 3.
            let layer = Linear::new(
                &hidden_scope.push(&(i * 3).to_string()),
                cur_dim,
                config.hidden_size,
                true,
                rng,
            )?;
            cur_dim = config.hidden_size;
            hidden_layers.push(layer);
        }
        let dropout = Dropout::new(config.dropout_rate)?;
        let out = Linear::new(&scope.push("out"), cur_dim, 1, true, rng)?;
        let start_map = if config.singletons {
            Some(Linear::new(
                &scope.push("start_map"),
                config.rough_k,
                1,
                false,
                rng,
            )?)
        } else {
            None
        };
        Ok(Self {
            hidden_layers,
            dropout,
            out,
            start_map,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch(
        &self,
        top_mentions: &Tensor,
        mentions_batch: &Tensor,
        pw_batch: &Tensor,
        top_rough_scores_batch: &Tensor,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
        device: &ComputeDevice,
    ) -> Result<Tensor> {
        let batch_size = mentions_batch.dims()[0];
        let emb_size = mentions_batch.dims()[1];
        let k_eff = pw_batch.dims()[1];

        let a_mentions = mentions_batch
            .unsqueeze(1)?
            .broadcast_as([batch_size, k_eff, emb_size])?;
        let similarity = a_mentions.mul(top_mentions)?;
        let pair_matrix = Tensor::cat(&[&a_mentions, top_mentions, &similarity, pw_batch], 2)?;

        let mut h = pair_matrix;
        for layer in &self.hidden_layers {
            h = layer.forward(&h, mode)?;
            h = h.leaky_relu(0.01)?;
            h = self.dropout.forward(&h, mode, rng.as_deref_mut())?;
        }
        let scores = self.out.forward(&h, mode)?.squeeze(2)?; // [B, k_eff]
        let combined = scores.add(top_rough_scores_batch)?;
        let dummy = Tensor::full(COREF_EPSILON, [batch_size, 1], DType::F32, device)?;

        if let Some(ref start_map) = self.start_map {
            let w_slice = start_map.weight().as_tensor().narrow(1, 0, k_eff)?; // [1, k_eff]
            let start = scores.matmul(&w_slice.transpose(0, 1)?)?; // [B, 1]
            Tensor::cat(&[&start, &dummy, &combined], 1)
        } else {
            Tensor::cat(&[&dummy, &combined], 1)
        }
    }
}

struct SpanPredictor {
    ffnn_0: Linear,
    ffnn_3: Linear,
    ffnn_6: Linear,
    dropout: Dropout,
    conv_0: Conv1d,
    conv_1: Conv1d,
    emb: Embedding,
}

impl SpanPredictor {
    fn new(
        scope: &ParamScope,
        input_size: usize,
        sp_embedding_size: usize,
        sp_hidden_size: usize,
        sp_conv_in_channels: usize,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let ffnn_scope = scope.push("ffnn");
        let ffnn_0 = Linear::new(
            &ffnn_scope.push("0"),
            input_size * 2 + sp_embedding_size,
            input_size,
            true,
            rng,
        )?;
        let ffnn_3 = Linear::new(&ffnn_scope.push("3"), input_size, sp_hidden_size, true, rng)?;
        let ffnn_6 = Linear::new(
            &ffnn_scope.push("6"),
            sp_hidden_size,
            sp_conv_in_channels,
            true,
            rng,
        )?;
        let dropout = Dropout::new(0.3)?;
        let conv_scope = scope.push("conv");
        let conv_0 = Conv1d::new(
            &conv_scope.push("0"),
            Conv1dConfig::new(sp_conv_in_channels, 4, 3).with_padding(1),
            rng,
        )?;
        let conv_1 = Conv1d::new(
            &conv_scope.push("1"),
            Conv1dConfig::new(4, 2, 3).with_padding(1),
            rng,
        )?;
        let emb = Embedding::new(
            &scope.push("emb"),
            NUM_SPAN_DISTANCE_BUCKETS,
            sp_embedding_size,
            None,
            rng,
        )?;
        Ok(Self {
            ffnn_0,
            ffnn_3,
            ffnn_6,
            dropout,
            conv_0,
            conv_1,
            emb,
        })
    }

    /// Computes `[n_heads, max_sent_len, 2]` local sentence scores and sentence start/len metadata
    /// for each requested head word index.
    fn forward_local(
        &self,
        sent_ids: &[usize],
        words: &Tensor,
        heads_ids: &[usize],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
        device: &ComputeDevice,
    ) -> Result<(Tensor, Vec<(usize, usize)>)> {
        let n_words = words.dims()[0];
        let emb_size = words.dims()[1];
        let mut sent_ranges: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (w_idx, &s_id) in sent_ids.iter().enumerate() {
            sent_ranges
                .entry(s_id)
                .and_modify(|(_, end)| *end = w_idx + 1)
                .or_insert((w_idx, w_idx + 1));
        }

        let mut head_ranges: Vec<(usize, usize)> = Vec::with_capacity(heads_ids.len());
        let mut max_sent_len = 0usize;
        for &h_idx in heads_ids {
            if h_idx >= n_words {
                return Err(StanzaError::model(
                    "coref",
                    format!("SpanPredictor head index {h_idx} out of bounds ({n_words} words)"),
                ));
            }
            let s_id = sent_ids[h_idx];
            let range = *sent_ranges.get(&s_id).ok_or_else(|| {
                StanzaError::model(
                    "coref",
                    format!("missing sentence range for sent_id {s_id}"),
                )
            })?;
            max_sent_len = max_sent_len.max(range.1 - range.0);
            head_ranges.push(range);
        }

        let n_heads = heads_ids.len();
        let dist_dim = self.emb.embedding_dim();
        let mut head_idx_flat: Vec<u32> = Vec::with_capacity(n_heads * max_sent_len);
        let mut cand_idx_flat: Vec<u32> = Vec::with_capacity(n_heads * max_sent_len);
        let mut dist_idx_flat: Vec<u32> = Vec::with_capacity(n_heads * max_sent_len);
        let mut pad_mask_f32: Vec<f32> = Vec::with_capacity(n_heads * max_sent_len);

        for (&h_idx, &(s_start, s_end)) in heads_ids.iter().zip(&head_ranges) {
            let s_len = s_end - s_start;
            for local in 0..max_sent_len {
                if local < s_len {
                    let cand_w = s_start + local;
                    head_idx_flat.push(h_idx as u32);
                    cand_idx_flat.push(cand_w as u32);
                    let rel = h_idx as isize - cand_w as isize + 63;
                    let bucket = if (0..=126).contains(&rel) {
                        rel as u32
                    } else {
                        127u32
                    };
                    dist_idx_flat.push(bucket);
                    pad_mask_f32.push(1.0);
                } else {
                    head_idx_flat.push(0);
                    cand_idx_flat.push(0);
                    dist_idx_flat.push(127);
                    pad_mask_f32.push(0.0);
                }
            }
        }

        let head_idx_t = Tensor::from_slice_u32(&head_idx_flat, [n_heads * max_sent_len], device)?;
        let cand_idx_t = Tensor::from_slice_u32(&cand_idx_flat, [n_heads * max_sent_len], device)?;
        let dist_idx_t = Tensor::from_slice_u32(&dist_idx_flat, [n_heads * max_sent_len], device)?;

        let h_vecs =
            words
                .index_select(&head_idx_t, 0)?
                .reshape([n_heads, max_sent_len, emb_size])?;
        let c_vecs =
            words
                .index_select(&cand_idx_t, 0)?
                .reshape([n_heads, max_sent_len, emb_size])?;
        let d_vecs =
            self.emb
                .forward(&dist_idx_t, mode)?
                .reshape([n_heads, max_sent_len, dist_dim])?;

        let pair_raw = Tensor::cat(&[&h_vecs, &c_vecs, &d_vecs], 2)?;
        let pad_mask = Tensor::from_slice_f32(&pad_mask_f32, [n_heads, max_sent_len, 1], device)?;
        let padded_pairs = pair_raw.broadcast_mul(&pad_mask)?;

        let mut h = self.ffnn_0.forward(&padded_pairs, mode)?.relu()?;
        h = self.dropout.forward(&h, mode, rng.as_deref_mut())?;
        h = self.ffnn_3.forward(&h, mode)?.relu()?;
        h = self.dropout.forward(&h, mode, rng)?;
        h = self.ffnn_6.forward(&h, mode)?; // [n_heads, max_sent_len, C]

        let conv_in = h.transpose(1, 2)?.contiguous()?; // [n_heads, C, max_sent_len]
        let conv_mid = self.conv_0.forward(&conv_in, mode)?;
        let conv_out = self.conv_1.forward(&conv_mid, mode)?; // [n_heads, 2, max_sent_len]
        let local_scores = conv_out.transpose(1, 2)?.contiguous()?; // [n_heads, max_sent_len, 2]
        Ok((local_scores, head_ranges))
    }

    /// Predicts `(start, end_exclusive)` document spans for each word cluster in evaluation mode.
    fn predict_spans(
        &self,
        sent_ids: &[usize],
        words: &Tensor,
        clusters: &[Vec<usize>],
        device: &ComputeDevice,
    ) -> Result<SpanPredictionOutput> {
        if clusters.is_empty() {
            return Ok((Vec::new(), None));
        }
        let mut heads_ids: Vec<usize> = clusters.iter().flatten().copied().collect();
        heads_ids.sort_unstable();
        heads_ids.dedup();

        let (local_scores, head_ranges) = self.forward_local(
            sent_ids,
            words,
            &heads_ids,
            ExecutionMode::Eval,
            None,
            device,
        )?;
        let n_heads = heads_ids.len();
        let max_sent_len = local_scores.dims()[1];
        let n_words = words.dims()[0];
        let local_vals = local_scores
            .to_device(&ComputeDevice::cpu())?
            .to_vec_f32()?;
        if local_vals.iter().any(|v| !v.is_finite()) {
            return Err(StanzaError::tensor(
                "CorefModel SpanPredictor produced non-finite span scores",
            ));
        }

        // Build full [n_heads, n_words, 2] tensor (masked with -inf outside valid sentence/head range)
        // and select argmax start <= head <= end for every head word.
        let mut full_vals = vec![f32::NEG_INFINITY; n_heads * n_words * 2];
        let mut head2span: BTreeMap<usize, (usize, usize)> = BTreeMap::new();

        for (row, (&h_idx, &(s_start, s_end))) in heads_ids.iter().zip(&head_ranges).enumerate() {
            let s_len = s_end - s_start;
            let mut best_start = h_idx;
            let mut best_start_val = f32::NEG_INFINITY;
            let mut best_end = h_idx;
            let mut best_end_val = f32::NEG_INFINITY;

            for local in 0..s_len {
                let w_idx = s_start + local;
                let base_local = (row * max_sent_len + local) * 2;
                let s_score = local_vals[base_local];
                let e_score = local_vals[base_local + 1];

                let base_full = (row * n_words + w_idx) * 2;
                if w_idx <= h_idx {
                    full_vals[base_full] = s_score;
                    if s_score > best_start_val {
                        best_start_val = s_score;
                        best_start = w_idx;
                    }
                }
                if w_idx >= h_idx {
                    full_vals[base_full + 1] = e_score;
                    if e_score > best_end_val {
                        best_end_val = e_score;
                        best_end = w_idx;
                    }
                }
            }
            head2span.insert(h_idx, (best_start, best_end + 1));
        }

        let full_tensor = Tensor::from_slice_f32(&full_vals, [n_heads, n_words, 2], device)?;
        let span_clusters = clusters
            .iter()
            .map(|cluster| {
                cluster
                    .iter()
                    .map(|h| head2span.get(h).copied().unwrap_or((*h, *h + 1)))
                    .collect()
            })
            .collect();
        Ok((span_clusters, Some(full_tensor)))
    }
}

struct ZerosPredictor {
    lin_0: Linear,
    lin_2: Linear,
}

impl ZerosPredictor {
    fn new(
        scope: &ParamScope,
        bert_emb: usize,
        use_zeros: bool,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let lin_0 = Linear::new(&scope.push("0"), bert_emb, bert_emb, true, rng)?;
        let lin_2 = if use_zeros {
            Linear::new(&scope.push("2"), bert_emb, 1, true, rng)?
        } else {
            Linear::new_with_init(
                &scope.push("2"),
                bert_emb,
                1,
                true,
                InitStrategy::Zeros,
                InitStrategy::Zeros,
                rng,
            )?
        };
        Ok(Self { lin_0, lin_2 })
    }

    fn forward(&self, zero_words: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let h = self.lin_0.forward(zero_words, mode)?.relu()?;
        self.lin_2.forward(&h, mode)
    }
}

/// Word-level neural coreference resolution model supporting inference, differentiable
/// `forward_loss` + `Tensor::backward()`, optional `'bert_lora'` persistence, and 3-format
/// checkpoint round-tripping (`DQ-164`).
pub struct CorefModel {
    config: CorefConfig,
    store: ParamStore,
    device: ComputeDevice,
    embedder: Arc<dyn ContextualEmbedder>,
    tokenizer: Option<Arc<HfSubwordTokenizer>>,
    lora_adapter: Option<LoraAdapter>,
    epochs_trained: u64,
    we: WordEncoder,
    rough_scorer: RoughScorer,
    pw: PairwiseEncoder,
    a_scorer: AnaphoricityScorer,
    sp: SpanPredictor,
    zeros_predictor: ZerosPredictor,
}

impl fmt::Debug for CorefModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CorefModel")
            .field("config", &self.config)
            .field("device", &self.device)
            .field("embedder", &self.embedder.model_name())
            .field("has_tokenizer", &self.tokenizer.is_some())
            .field("has_lora", &self.lora_adapter.is_some())
            .field("epochs_trained", &self.epochs_trained)
            .finish()
    }
}

impl CorefModel {
    /// Creates a freshly initialized [`CorefModel`] bound to a shared [`ContextualEmbedder`]
    /// and optional pure-Rust [`HfSubwordTokenizer`].
    pub fn new(
        config: CorefConfig,
        embedder: Arc<dyn ContextualEmbedder>,
        tokenizer: Option<Arc<HfSubwordTokenizer>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let bert_emb = embedder.hidden_size();
        if bert_emb == 0 {
            return Err(StanzaError::model(
                "coref",
                "ContextualEmbedder.hidden_size() must be positive",
            ));
        }

        let store = new_param_store(&device);
        let root = store.scope("");

        let we = WordEncoder::new(&root.push("we"), bert_emb, config.dropout_rate, rng)?;
        let rough_scorer = RoughScorer::new(
            &root.push("rough_scorer"),
            bert_emb,
            config.dropout_rate,
            config.rough_k,
            rng,
        )?;
        let pw = PairwiseEncoder::new(
            &root.push("pw"),
            config.embedding_size,
            config.dropout_rate,
            config.full_pairwise,
            rng,
        )?;
        let pair_emb = bert_emb * 3 + pw.out_dim;
        let a_scorer = AnaphoricityScorer::new(&root.push("a_scorer"), pair_emb, &config, rng)?;
        let sp = SpanPredictor::new(
            &root.push("sp"),
            bert_emb,
            config.sp_embedding_size,
            config.sp_hidden_size,
            config.sp_conv_in_channels,
            rng,
        )?;
        let zeros_predictor = ZerosPredictor::new(
            &root.push("zeros_predictor"),
            bert_emb,
            config.use_zeros,
            rng,
        )?;

        Ok(Self {
            config,
            store,
            device,
            embedder,
            tokenizer,
            lora_adapter: None,
            epochs_trained: 0,
            we,
            rough_scorer,
            pw,
            a_scorer,
            sp,
            zeros_predictor,
        })
    }

    /// Attaches an optional [`LoraAdapter`] for bundle persistence.
    pub fn with_lora_adapter(mut self, adapter: Option<LoraAdapter>) -> Self {
        self.lora_adapter = adapter;
        self
    }

    /// Returns a reference to the immutable [`CorefConfig`].
    pub const fn config(&self) -> &CorefConfig {
        &self.config
    }

    /// Returns the shared [`ParamStore`] holding all 6 submodule parameters.
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the [`ComputeDevice`] hosting this model.
    pub const fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the attached [`ContextualEmbedder`].
    pub const fn embedder(&self) -> &Arc<dyn ContextualEmbedder> {
        &self.embedder
    }

    /// Returns the optional [`HfSubwordTokenizer`], if configured.
    pub const fn tokenizer(&self) -> Option<&Arc<HfSubwordTokenizer>> {
        self.tokenizer.as_ref()
    }

    /// Returns the optional [`LoraAdapter`] attached to this model.
    pub const fn lora_adapter(&self) -> Option<&LoraAdapter> {
        self.lora_adapter.as_ref()
    }

    /// Encodes `input` into `(subword_embeddings [N_sub, H], word2subword)` using either
    /// Path A (`HfSubwordTokenizer` + `get_subwords_batches` + `embed_subwords`) or
    /// Path B (sentence-boundary `bert_window_size` chunking + `embed_sentences` 1:1 mapping).
    fn encode_contextual(
        &self,
        input: &CorefDocInput,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Vec<(usize, usize)>)> {
        if let Some(ref tok) = self.tokenizer {
            self.encode_contextual_with_tokenizer(input, tok, mode)
        } else {
            self.encode_contextual_without_tokenizer(input, mode)
        }
    }

    /// Path A: Mirrors upstream `model.py::build_doc` + `bert.py::get_subwords_batches` + `_bertify`.
    fn encode_contextual_with_tokenizer(
        &self,
        input: &CorefDocInput,
        tok: &HfSubwordTokenizer,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Vec<(usize, usize)>)> {
        let mut word2subword: Vec<(usize, usize)> = Vec::with_capacity(input.cased_words.len());
        let mut subwords: Vec<u32> = Vec::new();
        let mut word_id: Vec<usize> = Vec::new();

        for (i, word) in input.cased_words.iter().enumerate() {
            let is_first = i == 0 || input.sent_id[i] != input.sent_id[i - 1];
            let pieces = tok.encode_word_for_coref(word, is_first, &self.config.bert_model);
            let start = subwords.len();
            subwords.extend_from_slice(&pieces);
            let end = subwords.len();
            word2subword.push((start, end));
            word_id.resize(end, i);
        }

        let batch_window = self.config.bert_window_size - 2;
        let pad_id = tok.pad_token_id();
        let cls_id = tok.cls_token_id().unwrap_or(pad_id);
        let sep_id = tok.sep_token_id().unwrap_or(cls_id);

        let mut window_ids: Vec<Vec<u32>> = Vec::new();
        let mut window_lens: Vec<usize> = Vec::new();
        let mut start = 0usize;
        let mut end = 0usize;

        while end < subwords.len() {
            let prev_end = end;
            end = (end + batch_window).min(subwords.len());

            // Back up to the nearest sentence boundary when not at document end.
            if end < subwords.len() {
                let s_id = input.sent_id[word_id[end]];
                while end > prev_end && input.sent_id[word_id[end - 1]] == s_id {
                    end -= 1;
                }
            }
            // If a single sentence exceeds `batch_window`, chop at `batch_window`.
            if end == prev_end {
                end = (end + batch_window).min(subwords.len());
            }

            let length = end - start;
            let mut row = Vec::with_capacity(self.config.bert_window_size);
            row.push(cls_id);
            row.extend_from_slice(&subwords[start..end]);
            row.push(sep_id);
            row.resize(self.config.bert_window_size, pad_id);

            window_ids.push(row);
            window_lens.push(length);
            start = end;
        }

        let mut subword_chunks: Vec<Tensor> = Vec::new();
        for chunk_start in (0..window_ids.len()).step_by(BERT_WINDOW_BATCH_CHUNK) {
            let chunk_end = (chunk_start + BERT_WINDOW_BATCH_CHUNK).min(window_ids.len());
            let b_count = chunk_end - chunk_start;
            let seq_len = self.config.bert_window_size;

            let mut flat_ids = Vec::with_capacity(b_count * seq_len);
            let mut flat_mask = Vec::with_capacity(b_count * seq_len);
            for (row, &len) in window_ids[chunk_start..chunk_end]
                .iter()
                .zip(&window_lens[chunk_start..chunk_end])
            {
                let valid_len = len + 2; // CLS + content + SEP
                for (pos, &id) in row.iter().enumerate() {
                    flat_ids.push(id);
                    flat_mask.push(u8::from(pos < valid_len));
                }
            }

            let ids_t = Tensor::from_slice_u32(&flat_ids, [b_count, seq_len], &self.device)?;
            let mask_t = Tensor::from_slice_u8(&flat_mask, [b_count, seq_len], &self.device)?;
            let batch = SubwordBatch::new(ids_t, mask_t, None)?;
            let hidden = self.embedder.embed_subwords(&batch, mode)?; // [B, S, H]

            for (local_b, &len) in window_lens[chunk_start..chunk_end].iter().enumerate() {
                if len == 0 {
                    continue;
                }
                // Strip leading [CLS] (pos 0) and trailing [SEP] + padding (pos >= len + 1).
                let slice = hidden
                    .narrow(0, local_b, 1)?
                    .squeeze(0)?
                    .narrow(0, 1, len)?;
                subword_chunks.push(slice);
            }
        }

        let refs: Vec<&Tensor> = subword_chunks.iter().collect();
        let all_subwords = Tensor::cat(&refs, 0)?;
        if all_subwords.dims()[0] != subwords.len() {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "subword embedding count mismatch: expected {}, got {}",
                    subwords.len(),
                    all_subwords.dims()[0]
                ),
            ));
        }
        Ok((all_subwords, word2subword))
    }

    /// Path B: Splits sentences into non-overlapping chunks within `bert_window_size` words,
    /// calls `ContextualEmbedder::embed_sentences`, and maps each word 1:1 into `WordEncoder`.
    fn encode_contextual_without_tokenizer(
        &self,
        input: &CorefDocInput,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Vec<(usize, usize)>)> {
        // Group words by sentence in original order.
        let mut grouped: Vec<Vec<String>> = Vec::new();
        let mut cur_sent: Option<usize> = None;
        for (word, &s_id) in input.cased_words.iter().zip(&input.sent_id) {
            if cur_sent != Some(s_id) {
                grouped.push(Vec::new());
                cur_sent = Some(s_id);
            }
            if let Some(last) = grouped.last_mut() {
                last.push(word.clone());
            }
        }

        // Pack sentences into non-overlapping word windows bounded by `bert_window_size`.
        let max_words = self.config.bert_window_size;
        let mut windows: Vec<Vec<String>> = Vec::new();
        let mut current: Vec<String> = Vec::new();
        for sent in grouped {
            if sent.len() > max_words {
                if !current.is_empty() {
                    windows.push(std::mem::take(&mut current));
                }
                for chunk in sent.chunks(max_words) {
                    windows.push(chunk.to_vec());
                }
            } else if !current.is_empty() && current.len() + sent.len() > max_words {
                windows.push(std::mem::take(&mut current));
                current.extend(sent);
            } else {
                current.extend(sent);
            }
        }
        if !current.is_empty() {
            windows.push(current);
        }

        let embedded = self.embedder.embed_sentences(&windows, mode)?;
        if embedded.len() != windows.len() {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "ContextualEmbedder::embed_sentences returned {} windows, expected {}",
                    embedded.len(),
                    windows.len()
                ),
            ));
        }
        let mut chunks: Vec<Tensor> = Vec::with_capacity(embedded.len());
        for (win, tensor) in windows.iter().zip(embedded) {
            if tensor.dims().first().copied() != Some(win.len()) {
                return Err(StanzaError::model(
                    "coref",
                    format!(
                        "ContextualEmbedder window length mismatch: expected {}, got {:?}",
                        win.len(),
                        tensor.dims()
                    ),
                ));
            }
            let aligned = if tensor.device().same_device(&self.device) {
                tensor
            } else {
                tensor.to_device(&self.device)?
            };
            chunks.push(aligned);
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        let all_words = Tensor::cat(&refs, 0)?;
        let word2subword: Vec<(usize, usize)> =
            (0..input.cased_words.len()).map(|i| (i, i + 1)).collect();
        Ok((all_words, word2subword))
    }

    /// Runs coreference resolution in `mode` with optional overrides for `a_scoring_batch_size`
    /// and `singletons`.
    pub fn forward_with_options(
        &self,
        input: &CorefDocInput,
        mode: ExecutionMode,
        batch_size_override: Option<usize>,
        singletons_override: Option<bool>,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<CorefForwardOutput> {
        input.validate()?;
        if input.is_empty() {
            return Ok(CorefForwardOutput::empty());
        }
        if let Some(bs) = batch_size_override
            && bs == 0
        {
            return Err(StanzaError::model(
                "coref",
                "coref a_scoring_batch_size override must be positive",
            ));
        }

        let (bert_subwords, word2subword) = self.encode_contextual(input, mode)?;
        let words = self
            .we
            .forward(&bert_subwords, &word2subword, mode, rng.as_deref_mut())?;
        if !words.is_all_finite()? {
            return Err(StanzaError::tensor(
                "CorefModel WordEncoder produced non-finite word representations",
            ));
        }

        let (top_rough_scores, top_indices, _valid_top) =
            self.rough_scorer
                .forward(&words, mode, rng.as_deref_mut(), &self.device)?;
        let pw = self.pw.forward(
            &top_indices,
            &input.speaker,
            mode,
            rng.as_deref_mut(),
            &self.device,
        )?;

        let n_words = input.cased_words.len();
        let k_eff = top_indices.first().map_or(0, Vec::len);
        let batch_size = batch_size_override
            .unwrap_or(self.config.a_scoring_batch_size)
            .max(1);
        let mut a_batches: Vec<Tensor> = Vec::new();
        for start in (0..n_words).step_by(batch_size) {
            let end = (start + batch_size).min(n_words);
            let b_len = end - start;
            let flat_top: Vec<u32> = top_indices[start..end]
                .iter()
                .flatten()
                .map(|&idx| idx as u32)
                .collect();
            let top_idx_t = Tensor::from_slice_u32(&flat_top, [b_len * k_eff], &self.device)?;
            let top_mentions =
                words
                    .index_select(&top_idx_t, 0)?
                    .reshape([b_len, k_eff, words.dims()[1]])?;
            let mentions_batch = words.narrow(0, start, b_len)?;
            let pw_batch = pw.narrow(0, start, b_len)?;
            let rough_batch = top_rough_scores.narrow(0, start, b_len)?;
            let a_batch = self.a_scorer.forward_batch(
                &top_mentions,
                &mentions_batch,
                &pw_batch,
                &rough_batch,
                mode,
                rng.as_deref_mut(),
                &self.device,
            )?;
            a_batches.push(a_batch);
        }
        let a_refs: Vec<&Tensor> = a_batches.iter().collect();
        let coref_scores = Tensor::cat(&a_refs, 0)?;
        if !coref_scores.is_all_finite()? {
            return Err(StanzaError::tensor(
                "CorefModel AnaphoricityScorer produced non-finite scores",
            ));
        }

        let effective_singletons = singletons_override.unwrap_or(self.config.singletons);
        let word_clusters = decode_word_clusters(
            &coref_scores,
            &top_indices,
            self.config.singletons,
            effective_singletons,
        )?;

        let (span_clusters, span_scores) = if mode == ExecutionMode::Eval {
            self.sp
                .predict_spans(&input.sent_id, &words, &word_clusters, &self.device)?
        } else {
            (Vec::new(), None)
        };

        let zero_indices: Vec<usize> = word_clusters.iter().flatten().copied().collect();
        let zero_scores = if zero_indices.is_empty() {
            Tensor::zeros([0, 1], DType::F32, &self.device)?
        } else {
            let z_idx_t =
                usize_slice_to_u32_tensor(&zero_indices, [zero_indices.len()], &self.device)?;
            let z_words = words.index_select(&z_idx_t, 0)?;
            let z_out = self.zeros_predictor.forward(&z_words, mode)?;
            if !z_out.is_all_finite()? {
                return Err(StanzaError::tensor(
                    "CorefModel zeros_predictor produced non-finite scores",
                ));
            }
            z_out
        };

        Ok(CorefForwardOutput {
            coref_scores: Some(coref_scores),
            top_indices,
            word_clusters,
            span_clusters,
            span_scores,
            zero_scores: Some(zero_scores),
        })
    }

    /// Runs evaluation-mode coreference resolution (`&self`, `ExecutionMode::Eval`).
    pub fn forward(&self, input: &CorefDocInput) -> Result<CorefForwardOutput> {
        self.forward_with_options(input, ExecutionMode::Eval, None, None, None)
    }

    /// Convenience inference method returning document-level span clusters `Vec<Vec<(start, end)>>`.
    pub fn predict_clusters(&self, input: &CorefDocInput) -> Result<Vec<Vec<(usize, usize)>>> {
        Ok(self.forward(input)?.span_clusters)
    }

    /// Computes differentiable training loss (`CorefLoss` + `SpanPredictor` start/end CE +
    /// optional `sigmoid_focal_loss` on `zeros_predictor`) supporting `Tensor::backward()`.
    pub fn forward_loss(
        &self,
        input: &CorefDocInput,
        gold: &CorefGoldAnnotation,
        avg_spans: f64,
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        input.validate()?;
        if input.is_empty() {
            return Err(StanzaError::model(
                "coref",
                "CorefModel::forward_loss requires a non-empty document",
            ));
        }
        if !avg_spans.is_finite() || avg_spans <= 0.0 {
            return Err(StanzaError::model(
                "coref",
                format!("avg_spans must be positive and finite, got {avg_spans}"),
            ));
        }

        let mode = ExecutionMode::Train;
        let (bert_subwords, word2subword) = self.encode_contextual(input, mode)?;
        let words = self
            .we
            .forward(&bert_subwords, &word2subword, mode, Some(rng))?;

        let (top_rough_scores, top_indices, valid_top) =
            self.rough_scorer
                .forward(&words, mode, Some(rng), &self.device)?;
        let pw = self
            .pw
            .forward(&top_indices, &input.speaker, mode, Some(rng), &self.device)?;

        let n_words = input.cased_words.len();
        let k_eff = top_indices.first().map_or(0, Vec::len);
        let batch_size = self.config.a_scoring_batch_size.max(1);
        let mut a_batches: Vec<Tensor> = Vec::new();
        for start in (0..n_words).step_by(batch_size) {
            let end = (start + batch_size).min(n_words);
            let b_len = end - start;
            let flat_top: Vec<u32> = top_indices[start..end]
                .iter()
                .flatten()
                .map(|&idx| idx as u32)
                .collect();
            let top_idx_t = Tensor::from_slice_u32(&flat_top, [b_len * k_eff], &self.device)?;
            let top_mentions =
                words
                    .index_select(&top_idx_t, 0)?
                    .reshape([b_len, k_eff, words.dims()[1]])?;
            let mentions_batch = words.narrow(0, start, b_len)?;
            let pw_batch = pw.narrow(0, start, b_len)?;
            let rough_batch = top_rough_scores.narrow(0, start, b_len)?;
            let a_batch = self.a_scorer.forward_batch(
                &top_mentions,
                &mentions_batch,
                &pw_batch,
                &rough_batch,
                mode,
                Some(rng),
                &self.device,
            )?;
            a_batches.push(a_batch);
        }
        let a_refs: Vec<&Tensor> = a_batches.iter().collect();
        let coref_scores = Tensor::cat(&a_refs, 0)?;

        let coref_target = build_coref_ground_truth(
            n_words,
            &gold.word_clusters,
            &top_indices,
            &valid_top,
            self.config.clusters_starts_are_singletons,
            self.config.singletons,
            &self.device,
        )?;
        let c_loss = coref_loss(
            &coref_scores,
            &coref_target,
            self.config.bce_loss_weight,
            &self.device,
        )?;

        let mut total_loss = c_loss;

        let mut sorted_head2span = gold.head2span.clone();
        sorted_head2span.sort_unstable();
        if !sorted_head2span.is_empty() {
            let heads: Vec<usize> = sorted_head2span.iter().map(|&(h, _, _)| h).collect();
            let (local_scores, head_ranges) = self.sp.forward_local(
                &input.sent_id,
                &words,
                &heads,
                mode,
                Some(rng),
                &self.device,
            )?;
            let mut span_terms: Vec<Tensor> = Vec::with_capacity(sorted_head2span.len() * 2);
            for (row, (&(_, g_start, g_end_excl), &(s_start, s_end))) in
                sorted_head2span.iter().zip(&head_ranges).enumerate()
            {
                if g_start < s_start || g_end_excl <= g_start || g_end_excl > s_end {
                    return Err(StanzaError::model(
                        "coref",
                        format!(
                            "gold span ({g_start}..{g_end_excl}) out of bounds for sentence range ({s_start}..{s_end})"
                        ),
                    ));
                }
                let s_len = s_end - s_start;
                let row_scores = local_scores
                    .narrow(0, row, 1)?
                    .squeeze(0)?
                    .narrow(0, 0, s_len)?;
                let start_logits = row_scores.narrow(1, 0, 1)?.squeeze(1)?.unsqueeze(0)?;
                let end_logits = row_scores.narrow(1, 1, 1)?.squeeze(1)?.unsqueeze(0)?;
                let start_tgt =
                    Tensor::from_slice_u32(&[(g_start - s_start) as u32], [1], &self.device)?;
                let end_tgt = Tensor::from_slice_u32(
                    &[(g_end_excl - 1 - s_start) as u32],
                    [1],
                    &self.device,
                )?;
                span_terms.push(start_logits.cross_entropy(&start_tgt)?);
                span_terms.push(end_logits.cross_entropy(&end_tgt)?);
            }
            let s_refs: Vec<&Tensor> = span_terms.iter().collect();
            let s_loss = Tensor::stack(&s_refs, 0)?
                .sum_all()?
                .affine(1.0 / (avg_spans * 2.0), 0.0)?;
            total_loss = total_loss.add(&s_loss)?;

            if let Some(ref is_zero_flags) = gold.is_zero
                && !is_zero_flags.is_empty()
            {
                if is_zero_flags.len() != heads.len() {
                    return Err(StanzaError::model(
                        "coref",
                        format!(
                            "gold.is_zero length ({}) must match head2span length ({})",
                            is_zero_flags.len(),
                            heads.len()
                        ),
                    ));
                }
                let h_idx_t = usize_slice_to_u32_tensor(&heads, [heads.len()], &self.device)?;
                let z_words = words.index_select(&h_idx_t, 0)?;
                let z_logits = self.zeros_predictor.forward(&z_words, mode)?.squeeze(1)?;
                let z_vals: Vec<f32> = is_zero_flags
                    .iter()
                    .map(|&flag| if flag { 1.0 } else { 0.0 })
                    .collect();
                let z_targets = Tensor::from_slice_f32(&z_vals, [z_vals.len()], &self.device)?;
                let z_loss = sigmoid_focal_loss(&z_logits, &z_targets, 0.25, 2.0)?;
                total_loss = total_loss.add(&z_loss)?;
            }
        }

        if !total_loss.is_all_finite()? {
            return Err(StanzaError::tensor(
                "CorefModel::forward_loss produced non-finite loss",
            ));
        }
        Ok(total_loss)
    }

    /// Exports this [`CorefModel`] into a canonical safetensors bundle [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new().with_model_kind("coref");
        meta.config = self.config.to_checkpoint_map();
        meta.extras.insert(
            "epochs_trained".to_string(),
            CheckpointValue::Int(self.epochs_trained as i64),
        );
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle);
        for (name, tensor) in self.store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        if let Some(ref lora) = self.lora_adapter {
            for (k, v) in lora.tensors() {
                ckpt.insert_tensor(format!("bert_lora.{k}"), v.clone());
            }
        }
        Ok(ckpt.with_metadata(meta))
    }

    /// Saves this model to a canonical safetensors bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Restores a [`CorefModel`] from an in-memory [`Checkpoint`] (canonical bundle,
    /// PyTorch ZIP `.pt`, or legacy sequential `.pt`).
    pub fn from_checkpoint(
        ckpt: &Checkpoint,
        device: ComputeDevice,
        embedder: Arc<dyn ContextualEmbedder>,
        tokenizer: Option<Arc<HfSubwordTokenizer>>,
        lora_adapter: Option<LoraAdapter>,
    ) -> Result<Self> {
        let config = CorefConfig::from_checkpoint_map(&ckpt.metadata.config)?;
        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new(config, embedder, tokenizer, device, &mut rng)?;

        let mut normalized: BTreeMap<String, Tensor> = BTreeMap::new();
        for (raw_key, tensor) in &ckpt.tensors {
            let key = raw_key.strip_prefix("model.").unwrap_or(raw_key.as_str());
            if key.starts_with("bert_lora.") || key.starts_with("bert.") {
                continue;
            }
            normalized.insert(key.to_string(), tensor.clone());
        }

        let report = model.store.load_tensors(&normalized, false)?;
        let required_missing: Vec<&String> = report
            .missing_keys
            .iter()
            .filter(|k| !k.starts_with("zeros_predictor.") && !k.starts_with("pw.genre_emb."))
            .collect();
        if !required_missing.is_empty() {
            return Err(StanzaError::model(
                "coref",
                format!("coref checkpoint missing required parameters: {required_missing:?}"),
            ));
        }

        if let Some(CheckpointValue::Int(ep)) = ckpt.metadata.extras.get("epochs_trained")
            && *ep >= 0
        {
            model.epochs_trained = *ep as u64;
        }
        let resolved_lora = match lora_adapter {
            Some(adapter) => Some(adapter),
            None => extract_prefixed_lora_from_checkpoint(ckpt, None)?,
        };
        model.lora_adapter = resolved_lora;
        Ok(model)
    }

    /// Loads a [`CorefModel`] from a canonical safetensors bundle directory or PyTorch `.pt` file.
    pub fn load(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
        embedder: Arc<dyn ContextualEmbedder>,
        tokenizer: Option<Arc<HfSubwordTokenizer>>,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let mut ckpt = load_model_bundle(path_ref, &device, options)?;
        if ckpt.metadata.config.is_empty() && path_ref.is_dir() {
            let cfg_path = path_ref.join("config.json");
            if cfg_path.is_file() {
                let raw = std::fs::read_to_string(&cfg_path).map_err(|err| {
                    StanzaError::io("read coref config.json", Some(cfg_path), err)
                })?;
                let parsed = CorefConfig::from_json_str(&raw)?;
                ckpt.metadata.config = parsed.to_checkpoint_map();
            }
        }
        let lora = load_lora_adapter_from_path(path_ref, &device, options, None)?;
        Self::from_checkpoint(&ckpt, device, embedder, tokenizer, lora)
    }
}

/// Decodes head-word clusters from `coref_scores` and `top_indices`, matching upstream
/// `CorefModel::_clusterize`.
fn decode_word_clusters(
    coref_scores: &Tensor,
    top_indices: &[Vec<usize>],
    model_has_start_column: bool,
    emit_singletons: bool,
) -> Result<Vec<Vec<usize>>> {
    let n_words = coref_scores.dims()[0];
    let n_cols = coref_scores.dims()[1];
    let vals = coref_scores
        .to_device(&ComputeDevice::cpu())?
        .to_vec_f32()?;
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut is_start: Vec<bool> = vec![false; n_words];

    let ant_offset = if model_has_start_column { 1 } else { 0 };
    for i in 0..n_words {
        let row = &vals[i * n_cols..(i + 1) * n_cols];
        if model_has_start_column && n_cols >= 2 {
            // Upstream: is_start = (scores[:, :2].argmax(dim=1) == 0)
            is_start[i] = row[0] >= row[1];
        }
        // Upstream: antecedents = scores[:, ant_offset:].argmax(dim=1) - 1
        let slice = &row[ant_offset..];
        let mut best_col = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in slice.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_col = c;
            }
        }
        if best_col >= 1 {
            let ant_slot = best_col - 1;
            if let Some(&ant_word) = top_indices[i].get(ant_slot)
                && ant_word < i
            {
                edges.push((i, ant_word));
            }
        }
    }

    cluster_word_heads(
        n_words,
        &edges,
        &is_start,
        emit_singletons && model_has_start_column,
    )
}

/// Builds the binary ground-truth matrix `[n_words, k_eff + (1 or 2)]` matching upstream
/// `CorefModel::_get_ground_truth`.
fn build_coref_ground_truth(
    n_words: usize,
    word_clusters: &[Vec<usize>],
    top_indices: &[Vec<usize>],
    valid_top: &[Vec<bool>],
    clusters_starts_are_singletons: bool,
    singletons: bool,
    device: &ComputeDevice,
) -> Result<Tensor> {
    let mut cluster_ids = vec![0usize; n_words];
    for (c_idx, cluster) in word_clusters.iter().enumerate() {
        let cid = c_idx + 1;
        for &w in cluster {
            if w >= n_words {
                return Err(StanzaError::model(
                    "coref",
                    format!("gold word_cluster index {w} out of bounds ({n_words} words)"),
                ));
            }
            cluster_ids[w] = cid;
        }
    }

    let mut cluster_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut first_occ: BTreeMap<usize, usize> = BTreeMap::new();
    for (w, &cid) in cluster_ids.iter().enumerate() {
        if cid != 0 {
            *cluster_counts.entry(cid).or_insert(0) += 1;
            first_occ.entry(cid).or_insert(w);
        }
    }

    let mut is_first_coref = vec![false; n_words];
    if singletons {
        for (&cid, &first_w) in &first_occ {
            let count = cluster_counts.get(&cid).copied().unwrap_or(0);
            if clusters_starts_are_singletons || count == 1 {
                is_first_coref[first_w] = true;
            }
        }
    }

    let k_eff = top_indices.first().map_or(0, Vec::len);
    let cols = if singletons { k_eff + 2 } else { k_eff + 1 };
    let mut target = vec![0.0f32; n_words * cols];

    for i in 0..n_words {
        let my_cid = cluster_ids[i];
        let mut any_gold_ant = false;
        let ant_start_col = if singletons { 2 } else { 1 };
        for slot in 0..k_eff {
            let ant = top_indices[i][slot];
            let valid = valid_top[i][slot];
            if valid && my_cid != 0 && cluster_ids[ant] == my_cid {
                target[i * cols + ant_start_col + slot] = 1.0;
                any_gold_ant = true;
            }
        }
        if singletons {
            if is_first_coref[i] {
                target[i * cols] = 1.0;
            } else if !any_gold_ant {
                target[i * cols + 1] = 1.0;
            }
        } else if !any_gold_ant {
            target[i * cols] = 1.0;
        }
    }

    Tensor::from_slice_f32(&target, [n_words, cols], device)
}

/// Numerically stable `CorefLoss = NLML + bce_loss_weight * BCEWithLogits(clamp(x, -50, 50), y)`
/// matching `stanza/models/coref/loss.py`.
fn coref_loss(
    scores: &Tensor,
    target: &Tensor,
    bce_weight: f64,
    device: &ComputeDevice,
) -> Result<Tensor> {
    let half = Tensor::full(0.5, target.shape(), DType::F32, device)?;
    let gold_mask = target.gt(&half)?;
    let neg_fill = Tensor::full(MASK_NEG_LARGE, scores.shape(), DType::F32, device)?;
    let gold_scores = gold_mask.where_cond(scores, &neg_fill)?;
    let gold_lse = gold_scores.logsumexp(1, false)?;
    let all_lse = scores.logsumexp(1, false)?;
    let nlml = all_lse.sub(&gold_lse)?.mean_all()?;

    if bce_weight == 0.0 {
        return Ok(nlml);
    }
    let clamped = scores.clamp(-50.0, 50.0)?;
    let bce = bce_with_logits_elementwise(&clamped, target)?.mean_all()?;
    nlml.add(&bce.affine(bce_weight, 0.0)?)
}

/// Elementwise numerically stable `BCEWithLogits(x, y) = max(x, 0) - x * y + log(1 + exp(-|x|))`.
fn bce_with_logits_elementwise(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    let pos_part = logits.relu()?;
    let xy = logits.mul(targets)?;
    let abs_neg_exp = logits.abs()?.neg()?.exp()?;
    let softplus = abs_neg_exp.affine(1.0, 1.0)?.log()?;
    pos_part.sub(&xy)?.add(&softplus)
}

/// RetinaNet sigmoid focal loss (`reduction = "mean"`) matching `stanza/models/coref/utils.py`.
pub fn sigmoid_focal_loss(
    inputs: &Tensor,
    targets: &Tensor,
    alpha: f64,
    gamma: f64,
) -> Result<Tensor> {
    if !(0.0..=1.0).contains(&alpha) && (alpha + 1.0).abs() > f64::EPSILON {
        return Err(StanzaError::model(
            "coref",
            format!("sigmoid_focal_loss alpha must be in [0, 1] or -1, got {alpha}"),
        ));
    }
    let p = inputs.sigmoid()?;
    let ce = bce_with_logits_elementwise(inputs, targets)?;
    let one_minus_t = targets.affine(-1.0, 1.0)?;
    let one_minus_p = p.affine(-1.0, 1.0)?;
    let p_t = p.mul(targets)?.add(&one_minus_p.mul(&one_minus_t)?)?;
    let modulating = p_t.affine(-1.0, 1.0)?.clamp(1e-7, 1.0)?.powf(gamma)?;
    let mut loss = ce.mul(&modulating)?;
    if alpha >= 0.0 {
        let alpha_t = targets
            .affine(alpha, 0.0)?
            .add(&one_minus_t.affine(1.0 - alpha, 0.0)?)?;
        loss = loss.mul(&alpha_t)?;
    }
    loss.mean_all()
}
