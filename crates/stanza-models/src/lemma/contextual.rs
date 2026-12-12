//! Contextual lemma disambiguation classifier (`LemmaClassifierModel`, `DQ-151`).
//!
//! Mirrors `stanza/models/lemma_classifier/{base_model.py, lstm_model.py, transformer_model.py}`:
//! - `LSTM` backbone supporting both 1-layer BiLSTM (`num_heads == 0`) and causal multi-head
//!   self-attention with sinusoidal positional encodings (`num_heads > 0`), frozen `Pretrain`
//!   plus trainable `delta_embedding` (`len(known_words) + 1` rows preserving upstream
//!   backward-compatibility), optional `upos_emb` with `upos_dropout`, optional forward/backward
//!   `CharLm`, and 2-layer ReLU MLP (`mlp.0`, `mlp.2`).
//! - `TRANSFORMER` backbone using `Arc<dyn ContextualEmbedder>`, `bert_layer_mix` (`Linear(2, 1)`),
//!   and 2-layer ReLU MLP (`mlp.0`, `mlp.2`).

// DD:DQ-151 — Implements single-model inference/training LemmaClassifierModel (LSTM, Self-Attention, Transformer) for contextual lemmatization.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles and standalone PyTorch .pt checkpoints.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::vocab::{PAD_ID, UNK_ID, VOCAB_PREFIX};
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    BiLstm, CharLm, Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata,
    CheckpointValue, ComputeDevice, ContextualEmbedder, DType, DeterministicRng, Embedding,
    ExecutionMode, InitStrategy, Linear, LstmConfig, Param, ParamScope, ParamStore, Pretrain,
    Tensor, save_checkpoint,
};

use crate::common::{
    ConfigReader, cross_entropy_with_ignore, load_model_bundle, new_param_store,
    usize_slice_to_u32_tensor,
};

const DEFAULT_MLP_HIDDEN_DIM: usize = 64;
const UNK_TOKEN: &str = "<UNK>";

/// Architecture family of a [`LemmaClassifierModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
#[non_exhaustive]
pub enum LemmaClassifierKind {
    /// Pretrained + delta word embeddings with BiLSTM or causal multi-head self-attention.
    Lstm,
    /// Contextual Transformer backbone with 2-layer linear mixing and 2-layer MLP head.
    Transformer,
}

impl LemmaClassifierKind {
    /// Returns the canonical upstream `model_type` string (`"LSTM"` or `"TRANSFORMER"`).
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Lstm => "LSTM",
            Self::Transformer => "TRANSFORMER",
        }
    }

    /// Parses an upstream `model_type` string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.to_ascii_uppercase().as_str() {
            "LSTM" => Ok(Self::Lstm),
            "TRANSFORMER" | "BERT" | "ROBERTA" => Ok(Self::Transformer),
            other => Err(StanzaError::model(
                "lemma_classifier",
                format!("unsupported lemma classifier model_type '{other}'"),
            )),
        }
    }
}

/// Hyperparameter configuration for [`LemmaClassifierModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaClassifierConfig {
    /// Backbone architecture (`Lstm` or `Transformer`).
    pub model_type: LemmaClassifierKind,
    /// BiLSTM hidden dimension per direction (upstream default `128`).
    pub hidden_dim: usize,
    /// UPOS tag embedding dimensionality (`0` disables `upos_emb`).
    pub upos_emb_dim: usize,
    /// Context UPOS dropout probability during training (replaces non-target context tags with unknown).
    pub upos_dropout: f64,
    /// Number of attention heads (`0` uses BiLSTM; `> 0` uses causal multi-head self-attention).
    pub num_heads: usize,
    /// Whether forward and backward `CharLm` representations are concatenated.
    pub use_charlm: bool,
    /// Optional Transformer backbone identifier or local directory path.
    pub bert_model: Option<String>,
    /// Intermediate MLP width (upstream fixed `64`).
    pub mlp_hidden_dim: usize,
}

impl LemmaClassifierConfig {
    /// Creates an LSTM [`LemmaClassifierConfig`] with upstream defaults.
    pub fn lstm(hidden_dim: usize) -> Self {
        Self {
            model_type: LemmaClassifierKind::Lstm,
            hidden_dim,
            upos_emb_dim: 0,
            upos_dropout: 0.0,
            num_heads: 0,
            use_charlm: false,
            bert_model: None,
            mlp_hidden_dim: DEFAULT_MLP_HIDDEN_DIM,
        }
    }

    /// Creates a Transformer [`LemmaClassifierConfig`] with upstream defaults.
    pub fn transformer(bert_model: impl Into<String>) -> Self {
        Self {
            model_type: LemmaClassifierKind::Transformer,
            hidden_dim: 0,
            upos_emb_dim: 0,
            upos_dropout: 0.0,
            num_heads: 0,
            use_charlm: false,
            bert_model: Some(bert_model.into()),
            mlp_hidden_dim: DEFAULT_MLP_HIDDEN_DIM,
        }
    }

    /// Validates configuration invariants, returning `E406` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.mlp_hidden_dim == 0 {
            return Err(StanzaError::model(
                "lemma_classifier",
                "mlp_hidden_dim must be positive",
            ));
        }
        if !self.upos_dropout.is_finite() || !(0.0..1.0).contains(&self.upos_dropout) {
            return Err(StanzaError::model(
                "lemma_classifier",
                format!(
                    "upos_dropout must be in [0.0, 1.0), got {}",
                    self.upos_dropout
                ),
            ));
        }
        if self.model_type == LemmaClassifierKind::Lstm
            && self.num_heads == 0
            && self.hidden_dim == 0
        {
            return Err(StanzaError::model(
                "lemma_classifier",
                "LSTM lemma classifier requires hidden_dim > 0 when num_heads == 0",
            ));
        }
        Ok(())
    }

    /// Parses a [`LemmaClassifierConfig`] from checkpoint `args`.
    pub fn from_checkpoint_map(
        model_type: LemmaClassifierKind,
        map: &BTreeMap<String, CheckpointValue>,
    ) -> Result<Self> {
        let reader = ConfigReader::new("lemma_classifier", map);
        let hidden_dim = reader.usize_or("hidden_dim", 128)?;
        let upos_emb_dim = reader.usize_or("upos_emb_dim", 0)?;
        let upos_dropout = reader.f64_or("upos_dropout", 0.0)?;
        let num_heads = reader.usize_or("num_heads", 0)?;
        let use_charlm = reader.bool_or("use_charlm", false)?;
        let bert_model = reader
            .optional_str("bert_model")?
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let mlp_hidden_dim = reader.usize_or("mlp_hidden_dim", DEFAULT_MLP_HIDDEN_DIM)?;
        let cfg = Self {
            model_type,
            hidden_dim,
            upos_emb_dim,
            upos_dropout,
            num_heads,
            use_charlm,
            bert_model,
            mlp_hidden_dim,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration into a checkpoint `args` map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "hidden_dim".to_string(),
            CheckpointValue::Int(self.hidden_dim as i64),
        );
        map.insert(
            "upos_emb_dim".to_string(),
            CheckpointValue::Int(self.upos_emb_dim as i64),
        );
        map.insert(
            "upos_dropout".to_string(),
            CheckpointValue::Float(self.upos_dropout),
        );
        map.insert(
            "num_heads".to_string(),
            CheckpointValue::Int(self.num_heads as i64),
        );
        map.insert(
            "use_charlm".to_string(),
            CheckpointValue::Bool(self.use_charlm),
        );
        if let Some(bm) = &self.bert_model {
            map.insert(
                "bert_model".to_string(),
                CheckpointValue::String(bm.clone()),
            );
        }
        map.insert(
            "mlp_hidden_dim".to_string(),
            CheckpointValue::Int(self.mlp_hidden_dim as i64),
        );
        map
    }
}

/// Internal causal multi-head self-attention matching PyTorch `nn.MultiheadAttention` keys:
/// `multihead_attn.{in_proj_weight, in_proj_bias, out_proj.weight, out_proj.bias}`.
#[derive(Debug, Clone)]
struct CausalMultiheadAttn {
    embed_dim: usize,
    num_heads: usize,
    in_proj_weight: Param,
    in_proj_bias: Param,
    out_proj: Linear,
}

impl CausalMultiheadAttn {
    fn new(
        scope: &ParamScope,
        embed_dim: usize,
        num_heads: usize,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let dtype = scope.default_dtype();
        let init = InitStrategy::XavierUniform { gain: 1.0 };
        let in_proj_weight = scope.get_or_init(
            "in_proj_weight",
            [3 * embed_dim, embed_dim],
            dtype,
            true,
            |s, dt, d| init.initialize_tensor(s, dt, d, rng),
        )?;
        let in_proj_bias =
            scope.get_or_init("in_proj_bias", [3 * embed_dim], dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let out_proj = Linear::new(&scope.push("out_proj"), embed_dim, embed_dim, true, rng)?;
        Ok(Self {
            embed_dim,
            num_heads,
            in_proj_weight,
            in_proj_bias,
            out_proj,
        })
    }

    fn forward(&self, x: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let dims = x.dims();
        let (batch, seq_len, d_model) = (dims[0], dims[1], dims[2]);
        let head_dim = self.embed_dim / self.num_heads;
        let w = match mode {
            ExecutionMode::Train => self.in_proj_weight.as_tensor(),
            ExecutionMode::Eval => self.in_proj_weight.as_eval_tensor(),
        };
        let b = match mode {
            ExecutionMode::Train => self.in_proj_bias.as_tensor(),
            ExecutionMode::Eval => self.in_proj_bias.as_eval_tensor(),
        };

        let flat = x.reshape([batch * seq_len, d_model])?;
        let qkv =
            flat.matmul(&w.t()?)?
                .broadcast_add(&b)?
                .reshape([batch, seq_len, 3 * d_model])?;
        let chunks = qkv.chunk(3, 2)?;
        let q = chunks[0]
            .reshape([batch, seq_len, self.num_heads, head_dim])?
            .transpose(1, 2)?
            .contiguous()?; // [B, H, T, Dh]
        let k = chunks[1]
            .reshape([batch, seq_len, self.num_heads, head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let v = chunks[2]
            .reshape([batch, seq_len, self.num_heads, head_dim])?
            .transpose(1, 2)?
            .contiguous()?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut scores = q.matmul(&k.transpose(2, 3)?)?.affine(scale, 0.0)?; // [B, H, T, T]

        // Upper-triangular causal mask (diagonal = 1 -> -1e9), matching lstm_model.py:282.
        let mut mask_vals = vec![0.0f32; seq_len * seq_len];
        for r in 0..seq_len {
            for c in (r + 1)..seq_len {
                mask_vals[r * seq_len + c] = -1e9;
            }
        }
        let mask_t = Tensor::from_slice_f32(&mask_vals, [1, 1, seq_len, seq_len], &x.device())?
            .to_dtype(scores.dtype())?;
        scores = scores.broadcast_add(&mask_t)?;

        let weights = scores.softmax(3)?;
        let context = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape([batch, seq_len, d_model])?;
        self.out_proj.forward(&context, mode)
    }
}

#[derive(Debug, Clone)]
enum SequenceBackbone {
    BiLstm(BiLstm),
    CausalAttn {
        attn: CausalMultiheadAttn,
        raw_input_dim: usize,
        padded_dim: usize,
    },
}

#[derive(Clone)]
enum ClassifierBackend {
    Lstm(Box<LstmBackend>),
    Transformer {
        embedder: Arc<dyn ContextualEmbedder>,
        #[allow(dead_code)]
        bert_layer_mix: Linear,
    },
}

#[derive(Clone)]
struct LstmBackend {
    pretrain: Arc<Pretrain>,
    embedding_dim: usize,
    known_words: Vec<String>,
    known_word_map: BTreeMap<String, usize>,
    unknown_word_id: usize,
    delta_embedding: Embedding,
    upos_to_id: Option<BTreeMap<String, usize>>,
    unknown_upos_id: usize,
    upos_emb: Option<Embedding>,
    charmodel_forward: Option<Arc<CharLm>>,
    charmodel_backward: Option<Arc<CharLm>>,
    backbone: SequenceBackbone,
}

impl std::fmt::Debug for ClassifierBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lstm(inner) => f
                .debug_struct("Lstm")
                .field("embedding_dim", &inner.embedding_dim)
                .field("known_words_len", &inner.known_words.len())
                .field("has_upos_emb", &inner.upos_emb.is_some())
                .finish(),
            Self::Transformer { embedder, .. } => f
                .debug_struct("Transformer")
                .field("model_name", &embedder.model_name())
                .field("hidden_size", &embedder.hidden_size())
                .finish(),
        }
    }
}

/// Single-model inference and training contextual lemma classifier (`DQ-151`).
#[derive(Debug)]
pub struct LemmaClassifierModel {
    config: LemmaClassifierConfig,
    store: ParamStore,
    device: ComputeDevice,
    label_decoder: BTreeMap<String, usize>,
    label_encoder: Vec<String>,
    target_words: BTreeSet<String>,
    target_upos: BTreeSet<String>,
    backend: ClassifierBackend,
    mlp_0: Linear,
    mlp_2: Linear,
}

impl LemmaClassifierModel {
    /// Creates a fresh LSTM or causal Self-Attention [`LemmaClassifierModel`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_lstm(
        config: LemmaClassifierConfig,
        label_decoder: BTreeMap<String, usize>,
        target_words: BTreeSet<String>,
        target_upos: BTreeSet<String>,
        known_words: Vec<String>,
        upos_to_id: Option<BTreeMap<String, usize>>,
        pretrain: Arc<Pretrain>,
        charmodel_forward: Option<Arc<CharLm>>,
        charmodel_backward: Option<Arc<CharLm>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if config.model_type != LemmaClassifierKind::Lstm {
            return Err(StanzaError::model(
                "lemma_classifier",
                "new_lstm requires model_type == LemmaClassifierKind::Lstm",
            ));
        }
        config.validate()?;
        let label_encoder = build_label_encoder(&label_decoder)?;
        let output_dim = label_encoder.len();
        let store = new_param_store(&device);
        let root = store.scope("");

        let embedding_dim = pretrain.emb_dim();
        let (known_word_map, unknown_word_id) = build_known_word_map(&known_words);

        // Preserve upstream `len(known_words) + 1` rows for backward compatibility (lstm_model.py:101).
        let num_delta_words = known_words.len() + 1;
        let delta_embedding = Embedding::new_with_init(
            &root.push("delta_embedding"),
            num_delta_words,
            embedding_dim,
            Some(PAD_ID),
            InitStrategy::Normal {
                mean: 0.0,
                std: 0.01,
            },
            rng,
        )?;
        if unknown_word_id == UNK_ID {
            zero_delta_special_rows(&delta_embedding, num_delta_words, embedding_dim, &device)?;
        }

        let mut input_size = embedding_dim;

        let unknown_upos_id = upos_to_id
            .as_ref()
            .and_then(|m| m.get(UNK_TOKEN).copied())
            .unwrap_or(PAD_ID);
        let upos_emb = if config.upos_emb_dim > 0
            && let Some(ref map) = upos_to_id
            && !map.is_empty()
        {
            let emb = Embedding::new(
                &root.push("upos_emb"),
                map.len(),
                config.upos_emb_dim,
                Some(PAD_ID),
                rng,
            )?;
            input_size += config.upos_emb_dim;
            Some(emb)
        } else {
            None
        };

        if config.use_charlm {
            let (Some(fwd), Some(bwd)) = (&charmodel_forward, &charmodel_backward) else {
                return Err(StanzaError::model(
                    "lemma_classifier",
                    "use_charlm is true, but forward or backward CharLm was not provided",
                ));
            };
            input_size += fwd.hidden_dim() + bwd.hidden_dim();
        }

        let (backbone, mlp_in) = if config.num_heads > 0 {
            let padded_dim = round_up_to_multiple(input_size, config.num_heads);
            let attn = CausalMultiheadAttn::new(
                &root.push("multihead_attn"),
                padded_dim,
                config.num_heads,
                rng,
            )?;
            (
                SequenceBackbone::CausalAttn {
                    attn,
                    raw_input_dim: input_size,
                    padded_dim,
                },
                padded_dim,
            )
        } else {
            let lstm_cfg = LstmConfig::new(input_size, config.hidden_dim)
                .with_num_layers(1)
                .with_batch_first(true)
                .with_bidirectional(true)
                .with_dropout(0.0);
            let lstm = BiLstm::new(&root.push("lstm"), lstm_cfg, rng)?;
            (SequenceBackbone::BiLstm(lstm), config.hidden_dim * 2)
        };

        let mlp_scope = root.push("mlp");
        let mlp_0 = Linear::new(
            &mlp_scope.push("0"),
            mlp_in,
            config.mlp_hidden_dim,
            true,
            rng,
        )?;
        let mlp_2 = Linear::new(
            &mlp_scope.push("2"),
            config.mlp_hidden_dim,
            output_dim,
            true,
            rng,
        )?;

        Ok(Self {
            config,
            store,
            device,
            label_decoder,
            label_encoder,
            target_words: target_words.into_iter().map(|w| w.to_lowercase()).collect(),
            target_upos,
            backend: ClassifierBackend::Lstm(Box::new(LstmBackend {
                pretrain,
                embedding_dim,
                known_words,
                known_word_map,
                unknown_word_id,
                delta_embedding,
                upos_to_id,
                unknown_upos_id,
                upos_emb,
                charmodel_forward,
                charmodel_backward,
                backbone,
            })),
            mlp_0,
            mlp_2,
        })
    }

    /// Creates a fresh Transformer-backed [`LemmaClassifierModel`].
    pub fn new_transformer(
        config: LemmaClassifierConfig,
        label_decoder: BTreeMap<String, usize>,
        target_words: BTreeSet<String>,
        target_upos: BTreeSet<String>,
        embedder: Arc<dyn ContextualEmbedder>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if config.model_type != LemmaClassifierKind::Transformer {
            return Err(StanzaError::model(
                "lemma_classifier",
                "new_transformer requires model_type == LemmaClassifierKind::Transformer",
            ));
        }
        config.validate()?;
        let label_encoder = build_label_encoder(&label_decoder)?;
        let output_dim = label_encoder.len();
        let store = new_param_store(&device);
        let root = store.scope("");

        let hidden_size = embedder.hidden_size();
        let bert_layer_mix = Linear::new(&root.push("bert_layer_mix"), 2, 1, false, rng)?;
        let mlp_scope = root.push("mlp");
        let mlp_0 = Linear::new(
            &mlp_scope.push("0"),
            hidden_size,
            config.mlp_hidden_dim,
            true,
            rng,
        )?;
        let mlp_2 = Linear::new(
            &mlp_scope.push("2"),
            config.mlp_hidden_dim,
            output_dim,
            true,
            rng,
        )?;

        Ok(Self {
            config,
            store,
            device,
            label_decoder,
            label_encoder,
            target_words: target_words.into_iter().map(|w| w.to_lowercase()).collect(),
            target_upos,
            backend: ClassifierBackend::Transformer {
                embedder,
                bert_layer_mix,
            },
            mlp_0,
            mlp_2,
        })
    }

    /// Returns the immutable [`LemmaClassifierConfig`].
    pub const fn config(&self) -> &LemmaClassifierConfig {
        &self.config
    }

    /// Returns the owned [`ParamStore`].
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the set of lowercased target words decided by this classifier.
    pub const fn target_words(&self) -> &BTreeSet<String> {
        &self.target_words
    }

    /// Returns the set of target UPOS tags decided by this classifier.
    pub const fn target_upos(&self) -> &BTreeSet<String> {
        &self.target_upos
    }

    /// Returns whether `(word, upos)` matches this contextual classifier's target filter.
    pub fn is_target(&self, word: &str, upos: &str) -> bool {
        self.target_words.contains(&word.to_lowercase()) && self.target_upos.contains(upos)
    }

    /// Returns token indices within a single sentence matching `target_words` and `target_upos`.
    pub fn target_indices(&self, words: &[String], upos_tags: &[String]) -> Vec<usize> {
        words
            .iter()
            .zip(upos_tags.iter())
            .enumerate()
            .filter_map(|(idx, (w, tag))| self.is_target(w, tag).then_some(idx))
            .collect()
    }

    /// Runs the classifier forward pass returning logits `[batch_size, num_classes]`.
    pub fn forward(
        &self,
        pos_indices: &[usize],
        sentences: &[Vec<String>],
        upos_tags: &[Vec<String>],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        if sentences.is_empty() || pos_indices.len() != sentences.len() {
            return Err(StanzaError::model(
                "lemma_classifier",
                format!(
                    "sentences ({}) and pos_indices ({}) must be non-empty and equal length",
                    sentences.len(),
                    pos_indices.len()
                ),
            ));
        }
        for (i, (&pos, sent)) in pos_indices.iter().zip(sentences.iter()).enumerate() {
            if pos >= sent.len() {
                return Err(StanzaError::model(
                    "lemma_classifier",
                    format!(
                        "pos_indices[{i}] ({pos}) out of bounds for sentence length {}",
                        sent.len()
                    ),
                ));
            }
        }

        let token_reps = match &self.backend {
            ClassifierBackend::Lstm(inner) => {
                let LstmBackend {
                    pretrain,
                    embedding_dim: _,
                    known_words: _,
                    known_word_map,
                    unknown_word_id,
                    delta_embedding,
                    upos_to_id,
                    unknown_upos_id,
                    upos_emb,
                    charmodel_forward,
                    charmodel_backward,
                    backbone,
                } = inner.as_ref();
                let batch_size = sentences.len();
                let max_len = sentences.iter().map(Vec::len).max().unwrap_or(1);
                let mut pt_ids = vec![PAD_ID; batch_size * max_len];
                let mut delta_ids = vec![PAD_ID; batch_size * max_len];
                let mut lengths = Vec::with_capacity(batch_size);
                for (b, words) in sentences.iter().enumerate() {
                    lengths.push(words.len());
                    for (t, word) in words.iter().enumerate() {
                        let lower = word.to_lowercase();
                        pt_ids[b * max_len + t] = pretrain.vocab().unit2id(&lower);
                        delta_ids[b * max_len + t] = known_word_map
                            .get(&lower)
                            .copied()
                            .unwrap_or(*unknown_word_id);
                    }
                }

                let pt_t = usize_slice_to_u32_tensor(&pt_ids, [batch_size, max_len], &self.device)?;
                let delta_t =
                    usize_slice_to_u32_tensor(&delta_ids, [batch_size, max_len], &self.device)?;

                // Frozen Pretrain lookup + trainable delta_embedding (lstm_model.py:236).
                let pt_vecs = pretrain
                    .emb()
                    .to_device(&self.device)?
                    .index_select(&pt_t.reshape([batch_size * max_len])?, 0)?
                    .reshape([batch_size, max_len, pretrain.emb_dim()])?;
                let delta_vecs = delta_embedding.forward(&delta_t, mode)?;
                let mut embedded = pt_vecs.add(&delta_vecs)?;

                // Concat UPOS embedding (lstm_model.py:238-245).
                if let (Some(upos_layer), Some(map)) = (upos_emb, upos_to_id) {
                    if upos_tags.len() != batch_size {
                        return Err(StanzaError::model(
                            "lemma_classifier",
                            format!(
                                "upos_tags batch size ({}) does not match sentences ({batch_size})",
                                upos_tags.len()
                            ),
                        ));
                    }
                    let mut tag_ids = vec![PAD_ID; batch_size * max_len];
                    let has_unk_tag = map.contains_key(UNK_TOKEN);
                    for (b, tags) in upos_tags.iter().enumerate() {
                        for (t, tag) in tags.iter().enumerate().take(max_len) {
                            let mut id = map.get(tag).copied().unwrap_or(*unknown_upos_id);
                            if mode == ExecutionMode::Train
                                && self.config.upos_dropout > 0.0
                                && has_unk_tag
                                && id != PAD_ID
                                && t != pos_indices[b]
                                && let Some(r) = rng.as_deref_mut()
                                && r.next_f64() < self.config.upos_dropout
                            {
                                id = *unknown_upos_id;
                            }
                            tag_ids[b * max_len + t] = id;
                        }
                    }
                    let tag_t =
                        usize_slice_to_u32_tensor(&tag_ids, [batch_size, max_len], &self.device)?;
                    let pos_e = upos_layer.forward(&tag_t, mode)?;
                    embedded = Tensor::cat(&[&embedded, &pos_e], 2)?;
                }

                // Concat forward & backward CharLm representations (lstm_model.py:247-254).
                if self.config.use_charlm
                    && let (Some(fwd), Some(bwd)) = (charmodel_forward, charmodel_backward)
                {
                    let fwd_reps =
                        fwd.build_char_representation(sentences, ExecutionMode::Eval, None)?;
                    let bwd_reps =
                        bwd.build_char_representation(sentences, ExecutionMode::Eval, None)?;
                    let fwd_pad = pad_2d_reps(&fwd_reps, max_len, &self.device)?;
                    let bwd_pad = pad_2d_reps(&bwd_reps, max_len, &self.device)?;
                    embedded = Tensor::cat(&[&embedded, &fwd_pad, &bwd_pad], 2)?;
                }

                let seq_out = match backbone {
                    SequenceBackbone::BiLstm(lstm) => {
                        let (out, _) =
                            lstm.forward_padded_with_lengths(&embedded, &lengths, None, mode, rng)?;
                        out
                    }
                    SequenceBackbone::CausalAttn {
                        attn,
                        raw_input_dim,
                        padded_dim,
                    } => {
                        let mut attn_in = if *padded_dim > *raw_input_dim {
                            let pad_w = *padded_dim - *raw_input_dim;
                            let zeros = Tensor::zeros(
                                [batch_size, max_len, pad_w],
                                embedded.dtype(),
                                &self.device,
                            )?;
                            Tensor::cat(&[&embedded, &zeros], 2)?
                        } else {
                            embedded
                        };
                        let pe = sinusoidal_positional_encoding(
                            max_len,
                            *padded_dim,
                            attn_in.dtype(),
                            &self.device,
                        )?;
                        attn_in = attn_in.broadcast_add(&pe)?;
                        attn.forward(&attn_in, mode)?
                    }
                };

                // Extract hidden vector at each sentence's target position index.
                let mut rows = Vec::with_capacity(batch_size);
                for (b, &pos) in pos_indices.iter().enumerate() {
                    let row = seq_out.narrow(0, b, 1)?.narrow(1, pos, 1)?.squeeze(1)?; // [1, H]
                    rows.push(row);
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                Tensor::cat(&refs, 0)?
            }
            ClassifierBackend::Transformer { embedder, .. } => {
                let sent_embs = embedder.embed_sentences(sentences, ExecutionMode::Eval)?;
                let mut rows = Vec::with_capacity(sentences.len());
                for (sent_emb, &pos) in sent_embs.iter().zip(pos_indices.iter()) {
                    rows.push(sent_emb.narrow(0, pos, 1)?); // [1, H]
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                Tensor::cat(&refs, 0)?
            }
        };

        let hid = self.mlp_0.forward(&token_reps, mode)?.relu()?;
        self.mlp_2.forward(&hid, mode)
    }

    /// Predicts contextual lemma strings for the target positions in `sentences`.
    pub fn predict(
        &self,
        pos_indices: &[usize],
        sentences: &[Vec<String>],
        upos_tags: &[Vec<String>],
    ) -> Result<Vec<String>> {
        let logits = self.forward(pos_indices, sentences, upos_tags, ExecutionMode::Eval, None)?;
        let dims = logits.dims();
        let (batch, num_classes) = (dims[0], dims[1]);
        let flat = logits.to_vec_f32()?;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            let row = &flat[b * num_classes..(b + 1) * num_classes];
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (c, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = c;
                }
            }
            let label = self.label_encoder.get(best_idx).ok_or_else(|| {
                StanzaError::model(
                    "lemma_classifier",
                    format!("predicted class index {best_idx} out of bounds"),
                )
            })?;
            out.push(label.clone());
        }
        Ok(out)
    }

    /// Computes differentiable cross-entropy training loss for `gold_labels` (`0..num_classes`).
    pub fn forward_loss(
        &self,
        pos_indices: &[usize],
        sentences: &[Vec<String>],
        upos_tags: &[Vec<String>],
        gold_labels: &[usize],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        if gold_labels.len() != sentences.len() {
            return Err(StanzaError::model(
                "lemma_classifier",
                format!(
                    "gold_labels length ({}) does not match sentences ({})",
                    gold_labels.len(),
                    sentences.len()
                ),
            ));
        }
        let logits = self.forward(
            pos_indices,
            sentences,
            upos_tags,
            ExecutionMode::Train,
            Some(rng),
        )?;
        let targets: Vec<i64> = gold_labels.iter().map(|&id| id as i64).collect();
        cross_entropy_with_ignore(&logits, &targets, -1)
    }

    /// Serializes non-tensor classifier metadata for embedding inside a `LemmaModel` checkpoint.
    pub fn to_metadata_value(&self) -> CheckpointValue {
        let mut map = BTreeMap::new();
        map.insert(
            "model_type".to_string(),
            CheckpointValue::String(self.config.model_type.as_str().to_string()),
        );
        map.insert(
            "args".to_string(),
            CheckpointValue::Map(self.config.to_checkpoint_map()),
        );
        let mut label_map = BTreeMap::new();
        for (k, &v) in &self.label_decoder {
            label_map.insert(k.clone(), CheckpointValue::Int(v as i64));
        }
        map.insert("label_decoder".to_string(), CheckpointValue::Map(label_map));
        map.insert(
            "target_words".to_string(),
            CheckpointValue::List(
                self.target_words
                    .iter()
                    .map(|w| CheckpointValue::String(w.clone()))
                    .collect(),
            ),
        );
        map.insert(
            "target_upos".to_string(),
            CheckpointValue::List(
                self.target_upos
                    .iter()
                    .map(|u| CheckpointValue::String(u.clone()))
                    .collect(),
            ),
        );
        if let ClassifierBackend::Lstm(inner) = &self.backend {
            let known_words = &inner.known_words;
            let upos_to_id = &inner.upos_to_id;
            map.insert(
                "known_words".to_string(),
                CheckpointValue::List(
                    known_words
                        .iter()
                        .map(|w| CheckpointValue::String(w.clone()))
                        .collect(),
                ),
            );
            if let Some(u_map) = upos_to_id {
                let mut cv_u = BTreeMap::new();
                for (k, &v) in u_map {
                    cv_u.insert(k.clone(), CheckpointValue::Int(v as i64));
                }
                map.insert("upos_to_id".to_string(), CheckpointValue::Map(cv_u));
            }
        }
        CheckpointValue::Map(map)
    }

    /// Exports all trainable tensors with an optional dot-prefix (e.g. `"contextual.0"`).
    pub fn export_prefixed_tensors(&self, prefix: &str) -> Result<BTreeMap<String, Tensor>> {
        let raw = self.store.export_tensors()?;
        if prefix.is_empty() {
            return Ok(raw);
        }
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            out.insert(format!("{prefix}.{k}"), v);
        }
        Ok(out)
    }

    /// Exports this standalone [`LemmaClassifierModel`] into a canonical safetensors bundle [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new().with_model_kind("lemma_classifier");
        meta.config = self.config.to_checkpoint_map();
        if let CheckpointValue::Map(entry_map) = self.to_metadata_value() {
            for (k, v) in entry_map {
                if k != "args" {
                    meta.extras.insert(k, v);
                }
            }
        }
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(meta);
        for (k, v) in self.store.export_tensors()? {
            ckpt.insert_tensor(k, v);
        }
        Ok(ckpt)
    }

    /// Saves this standalone classifier as a canonical safetensors bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Restores a [`LemmaClassifierModel`] from an embedded metadata map and its extracted tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_embedded(
        entry_meta: &BTreeMap<String, CheckpointValue>,
        tensors: &BTreeMap<String, Tensor>,
        device: ComputeDevice,
        pretrain: Option<Arc<Pretrain>>,
        charmodel_forward: Option<Arc<CharLm>>,
        charmodel_backward: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let model_type_str = match entry_meta.get("model_type") {
            Some(CheckpointValue::String(s)) => s.as_str(),
            _ => {
                return Err(StanzaError::model(
                    "lemma_classifier",
                    "contextual classifier entry missing 'model_type' string",
                ));
            }
        };
        let model_type = LemmaClassifierKind::parse(model_type_str)?;
        let args_map = match entry_meta.get("args") {
            Some(CheckpointValue::Map(m)) => m,
            _ => {
                return Err(StanzaError::model(
                    "lemma_classifier",
                    "contextual classifier entry missing 'args' map",
                ));
            }
        };
        let config = LemmaClassifierConfig::from_checkpoint_map(model_type, args_map)?;
        let label_decoder =
            parse_str_to_usize_map(entry_meta.get("label_decoder"), "label_decoder")?;
        let target_words = parse_string_set(entry_meta.get("target_words"), "target_words")?;
        let target_upos = parse_string_set(entry_meta.get("target_upos"), "target_upos")?;

        let mut rng = DeterministicRng::from_u64(0);
        let model = match model_type {
            LemmaClassifierKind::Lstm => {
                let pt = pretrain.ok_or_else(|| {
                    StanzaError::model(
                        "lemma_classifier",
                        "LSTM contextual lemma classifier requires a Pretrain word embedding",
                    )
                })?;
                let known_words = parse_string_list(entry_meta.get("known_words"), "known_words")?;
                let upos_to_id = match entry_meta.get("upos_to_id") {
                    Some(CheckpointValue::Null) | None => None,
                    other => Some(parse_str_to_usize_map(other, "upos_to_id")?),
                };
                Self::new_lstm(
                    config,
                    label_decoder,
                    target_words,
                    target_upos,
                    known_words,
                    upos_to_id,
                    pt,
                    charmodel_forward,
                    charmodel_backward,
                    device,
                    &mut rng,
                )?
            }
            LemmaClassifierKind::Transformer => {
                let emb = bert_embedder.ok_or_else(|| {
                    StanzaError::model(
                        "lemma_classifier",
                        "Transformer contextual lemma classifier requires a ContextualEmbedder",
                    )
                })?;
                Self::new_transformer(
                    config,
                    label_decoder,
                    target_words,
                    target_upos,
                    emb,
                    device,
                    &mut rng,
                )?
            }
        };

        let expected: BTreeSet<String> = model.store.named_params()?.into_keys().collect();
        let mut loadable = BTreeMap::new();
        for (k, v) in tensors {
            let norm = k.strip_prefix("params.").unwrap_or(k.as_str());
            if expected.contains(norm) {
                loadable.insert(norm.to_string(), v.clone());
            }
        }
        if loadable.is_empty() {
            return Err(StanzaError::model(
                "lemma_classifier",
                "contextual lemma classifier tensors are missing; convert legacy list-in-.pt checkpoint to a canonical safetensors bundle or supply a standalone classifier file",
            ));
        }
        model.store.load_tensors(&loadable, true)?;
        Ok(model)
    }

    /// Restores a standalone [`LemmaClassifierModel`] from a [`Checkpoint`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint(
        ckpt: &Checkpoint,
        device: ComputeDevice,
        pretrain: Option<Arc<Pretrain>>,
        charmodel_forward: Option<Arc<CharLm>>,
        charmodel_backward: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let mut entry_meta = ckpt.metadata.extras.clone();
        entry_meta
            .entry("args".to_string())
            .or_insert_with(|| CheckpointValue::Map(ckpt.metadata.config.clone()));
        Self::from_embedded(
            &entry_meta,
            &ckpt.tensors,
            device,
            pretrain,
            charmodel_forward,
            charmodel_backward,
            bert_embedder,
        )
    }

    /// Loads a standalone [`LemmaClassifierModel`] from a safetensors bundle or PyTorch `.pt` file.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
        pretrain: Option<Arc<Pretrain>>,
        charmodel_forward: Option<Arc<CharLm>>,
        charmodel_backward: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let ckpt = load_model_bundle(path, &device, options)?;
        Self::from_checkpoint(
            &ckpt,
            device,
            pretrain,
            charmodel_forward,
            charmodel_backward,
            bert_embedder,
        )
    }
}

fn build_label_encoder(label_decoder: &BTreeMap<String, usize>) -> Result<Vec<String>> {
    if label_decoder.is_empty() {
        return Err(StanzaError::model(
            "lemma_classifier",
            "label_decoder cannot be empty",
        ));
    }
    let mut rev: Vec<(usize, String)> =
        label_decoder.iter().map(|(k, &v)| (v, k.clone())).collect();
    rev.sort_by_key(|(id, _)| *id);
    for (expected_idx, (actual_idx, _)) in rev.iter().enumerate() {
        if expected_idx != *actual_idx {
            return Err(StanzaError::model(
                "lemma_classifier",
                format!(
                    "label_decoder IDs must form contiguous 0..N range, expected {expected_idx} got {actual_idx}"
                ),
            ));
        }
    }
    Ok(rev.into_iter().map(|(_, s)| s).collect())
}

fn build_known_word_map(known_words: &[String]) -> (BTreeMap<String, usize>, usize) {
    let has_prefix = known_words.len() >= VOCAB_PREFIX.len()
        && known_words
            .iter()
            .take(VOCAB_PREFIX.len())
            .zip(VOCAB_PREFIX.iter())
            .all(|(a, b)| a == b);
    let mut map = BTreeMap::new();
    if has_prefix {
        for (idx, w) in known_words.iter().enumerate().skip(VOCAB_PREFIX.len()) {
            map.insert(w.clone(), idx);
        }
        (map, UNK_ID)
    } else {
        for (idx, w) in known_words.iter().enumerate() {
            map.insert(w.clone(), idx);
        }
        (map, PAD_ID)
    }
}

fn zero_delta_special_rows(
    emb: &Embedding,
    num_rows: usize,
    dim: usize,
    device: &ComputeDevice,
) -> Result<()> {
    let mut vals = emb.weight().as_eval_tensor().to_vec_f32()?;
    let special_rows = [PAD_ID, UNK_ID, num_rows.saturating_sub(1)];
    for row in special_rows {
        if row < num_rows {
            let start = row * dim;
            for v in &mut vals[start..start + dim] {
                *v = 0.0;
            }
        }
    }
    let updated = Tensor::from_slice_f32(&vals, [num_rows, dim], device)?;
    emb.weight().set(&updated)
}

fn pad_2d_reps(reps: &[Tensor], max_len: usize, device: &ComputeDevice) -> Result<Tensor> {
    let dim = reps[0].dims()[1];
    let dtype = reps[0].dtype();
    let mut padded = Vec::with_capacity(reps.len());
    for rep in reps {
        let len = rep.dims()[0];
        if len < max_len {
            let zeros = Tensor::zeros([max_len - len, dim], dtype, device)?;
            padded.push(Tensor::cat(&[rep, &zeros], 0)?);
        } else {
            padded.push(rep.narrow(0, 0, max_len)?);
        }
    }
    let refs: Vec<&Tensor> = padded.iter().collect();
    Tensor::stack(&refs, 0)
}

fn round_up_to_multiple(n: usize, multiple: usize) -> usize {
    if multiple == 0 {
        return n;
    }
    let rem = n % multiple;
    if rem == 0 { n } else { n + (multiple - rem) }
}

fn sinusoidal_positional_encoding(
    seq_len: usize,
    d_model: usize,
    dtype: DType,
    device: &ComputeDevice,
) -> Result<Tensor> {
    let mut vals = vec![0.0f32; seq_len * d_model];
    for pos in 0..seq_len {
        let p = pos as f64;
        for i in (0..d_model).step_by(2) {
            let div = (-(10000.0f64.ln()) * (i as f64) / (d_model as f64)).exp();
            let angle = p * div;
            vals[pos * d_model + i] = angle.sin() as f32;
            if i + 1 < d_model {
                vals[pos * d_model + i + 1] = angle.cos() as f32;
            }
        }
    }
    Tensor::from_slice_f32(&vals, [1, seq_len, d_model], device)?.to_dtype(dtype)
}

fn parse_str_to_usize_map(
    val: Option<&CheckpointValue>,
    field: &str,
) -> Result<BTreeMap<String, usize>> {
    let Some(CheckpointValue::Map(m)) = val else {
        return Err(StanzaError::model(
            "lemma_classifier",
            format!("contextual classifier missing '{field}' map"),
        ));
    };
    let mut out = BTreeMap::new();
    for (k, v) in m {
        let CheckpointValue::Int(id) = v else {
            return Err(StanzaError::model(
                "lemma_classifier",
                format!("'{field}' entry '{k}' must be an integer"),
            ));
        };
        if *id < 0 {
            return Err(StanzaError::model(
                "lemma_classifier",
                format!("'{field}' entry '{k}' cannot be negative"),
            ));
        }
        out.insert(k.clone(), *id as usize);
    }
    Ok(out)
}

fn parse_string_list(val: Option<&CheckpointValue>, field: &str) -> Result<Vec<String>> {
    let Some(CheckpointValue::List(items)) = val else {
        return Err(StanzaError::model(
            "lemma_classifier",
            format!("contextual classifier missing '{field}' list"),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let CheckpointValue::String(s) = item else {
            return Err(StanzaError::model(
                "lemma_classifier",
                format!("'{field}' elements must be strings"),
            ));
        };
        out.push(s.clone());
    }
    Ok(out)
}

fn parse_string_set(val: Option<&CheckpointValue>, field: &str) -> Result<BTreeSet<String>> {
    match val {
        Some(CheckpointValue::String(s)) => {
            let mut set = BTreeSet::new();
            set.insert(s.clone());
            Ok(set)
        }
        Some(CheckpointValue::List(_)) => Ok(parse_string_list(val, field)?.into_iter().collect()),
        _ => Err(StanzaError::model(
            "lemma_classifier",
            format!("contextual classifier missing '{field}' list or string"),
        )),
    }
}
