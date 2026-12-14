//! Sentence sentiment and text classification model (`SentimentModel`, `DQ-153`, `DQ-163`).
//!
//! Mirrors `stanza/models/classifiers/{cnn_classifier.py, constituency_classifier.py, config.py,
//! trainer.py, utils.py}`:
//! - `ClassifierModelType::Cnn`: frozen `Pretrain` + learnable `unk` vector + optional
//!   `extra_embedding` (`NONE`/`SUM`/`CONCAT`) + optional forward/backward `CharLm` (with
//!   optional projections) + optional `Arc<dyn ContextualEmbedder>` (`bert_layer_mix` + isolated
//!   `'bert_lora'`) + optional 2-layer `bilstm` + parallel 1-D (`Conv1d` with PyTorch 4-D `Conv2d`
//!   import) and 2-D strided `(h, w)` convolutions + `maxpool_width` 2-D max pooling + multi-layer
//!   `fc_layers`.
//! - `ClassifierModelType::Constituency`: [`TreeEmbedding`] built over a [`ConstituencyModel`]
//!   + per-tree max pooling + dropout + GELU `fc_layers` (`DQ-163`, `STOP-0` ruling 4).
//! - External runtime dependency `use_elmo == true` remains explicitly rejected with
//!   [`StanzaError::Model`] (`E406`).

// DD:DQ-153 — Implements single-model inference/training SentimentModel (CNNClassifier) with 1D/2D kernels, BiLSTM, FC head, and strict integer label validation.
// DD:DQ-163 — Opens ClassifierModelType::Constituency (ConstituencyClassifier) built on TreeEmbedding with 3-format checkpoint round-trip and use_elmo E406 rejection.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus nested 'params' and legacy flat PyTorch .pt checkpoints.
// DD:DQ-150 — Integrates isolated PEFT 'bert_lora' adapters alongside shared FoundationCache backbones.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::Tree;
use stanza_doc::vocab::{PAD_ID, UNK_ID};
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    BiLstm, CharLm, Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata,
    CheckpointValue, ComputeDevice, ContextualEmbedder, Conv1d, Conv1dConfig, DeterministicRng,
    Dropout, Embedding, ExecutionMode, InitStrategy, Linear, LoraAdapter, LstmConfig, Param,
    ParamScope, ParamStore, Pretrain, Tensor, save_checkpoint,
};

use crate::bridge::{infer_lora_config, load_lora_adapter_from_path};
use crate::common::{
    ConfigReader, cross_entropy_with_ignore, load_model_bundle, new_param_store,
    usize_slice_to_u32_tensor,
};
use crate::constituency::{ConstituencyModel, TreeEmbedding, TreeEmbeddingConfig};

/// Default word-budget batch size for [`crate::sentiment::SentimentProcessor`] (`sentiment_processor.py`).
pub const DEFAULT_SENTIMENT_BATCH_SIZE: usize = 5000;

/// Upstream classifier architecture family (`stanza/models/classifiers/utils.py::ModelType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
#[non_exhaustive]
pub enum ClassifierModelType {
    /// TextCNN (+ optional BiLSTM, CharLM, Transformer/LoRA) sentence classifier.
    Cnn,
    /// Constituency-tree classifier built atop [`crate::constituency::TreeEmbedding`] (`DQ-163`).
    Constituency,
}

impl ClassifierModelType {
    /// Returns the canonical upstream name (`"CNN"` or `"CONSTITUENCY"`).
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Cnn => "CNN",
            Self::Constituency => "CONSTITUENCY",
        }
    }

    /// Parses an upstream `model_type` string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.to_ascii_uppercase().as_str() {
            "CNN" => Ok(Self::Cnn),
            "CONSTITUENCY" => Ok(Self::Constituency),
            other => Err(StanzaError::model(
                "sentiment",
                format!("unsupported classifier model_type '{other}'"),
            )),
        }
    }
}

/// Strategy for combining optional trainable `extra_embedding` with frozen `Pretrain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
#[non_exhaustive]
pub enum ExtraVectorsMode {
    /// No extra trainable word embeddings.
    #[default]
    None,
    /// Concatenate extra word embeddings onto pretrained embeddings.
    Concat,
    /// Sum extra word embeddings into pretrained embeddings (`extra_wordvec_dim == embedding_dim`).
    Sum,
}

impl ExtraVectorsMode {
    /// Returns the canonical upstream enum name.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Concat => "CONCAT",
            Self::Sum => "SUM",
        }
    }

    /// Parses an upstream `extra_wordvec_method` string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.to_ascii_uppercase().as_str() {
            "NONE" => Ok(Self::None),
            "CONCAT" => Ok(Self::Concat),
            "SUM" => Ok(Self::Sum),
            other => Err(StanzaError::model(
                "sentiment",
                format!("unsupported extra_wordvec_method '{other}'"),
            )),
        }
    }
}

/// Pretrained word-vector preprocessing convention (`WVType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
#[non_exhaustive]
pub enum WordVecType {
    /// Standard word2vec vectors.
    #[default]
    Word2Vec,
    /// Google News word2vec vectors (digits replaced with `#` except `0`/`1`).
    Google,
    /// FastText vectors.
    FastText,
    /// Other pretrained vectors.
    Other,
}

impl WordVecType {
    /// Returns the canonical upstream enum name.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Word2Vec => "WORD2VEC",
            Self::Google => "GOOGLE",
            Self::FastText => "FASTTEXT",
            Self::Other => "OTHER",
        }
    }

    /// Parses an upstream `wordvec_type` string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.to_ascii_uppercase().as_str() {
            "WORD2VEC" => Ok(Self::Word2Vec),
            "GOOGLE" => Ok(Self::Google),
            "FASTTEXT" => Ok(Self::FastText),
            "OTHER" => Ok(Self::Other),
            other => Err(StanzaError::model(
                "sentiment",
                format!("unsupported wordvec_type '{other}'"),
            )),
        }
    }
}

/// Specification of a single convolution filter in `CNNClassifier.conv_layers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ConvFilterSpec {
    /// Full-width 1-D n-gram filter (`kernel_size = (k, conv_input_dim)`).
    OneDim(usize),
    /// 2-D strided filter (`kernel_size = (height, width)`, `stride = (1, width)`).
    TwoDim(usize, usize),
}

/// Hyperparameter configuration for [`SentimentModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SentimentConfig {
    /// Classifier architecture family (`Cnn` or `Constituency`).
    pub model_type: ClassifierModelType,
    /// Convolution filter sizes (1-D integer widths or 2-D `(height, width)` tuples).
    pub filter_sizes: Vec<ConvFilterSpec>,
    /// Output channel count per filter (upstream scalar `filter_channels` expands across filters).
    pub filter_channels: Vec<usize>,
    /// Intermediate fully connected layer widths prior to the output projection.
    pub fc_shapes: Vec<usize>,
    /// Dropout probability (upstream default `0.5`).
    pub dropout: f64,
    /// Number of target classes (`labels.len()`).
    pub num_classes: usize,
    /// Pretrained vector preprocessing variant.
    pub wordvec_type: WordVecType,
    /// Extra trainable word-vector combination mode.
    pub extra_wordvec_method: ExtraVectorsMode,
    /// Extra trainable word-vector dimension (`0` when `ExtraVectorsMode::None`).
    pub extra_wordvec_dim: usize,
    /// Optional L2 max-norm constraint on `extra_embedding` rows.
    pub extra_wordvec_max_norm: Option<f64>,
    /// Whether characters are lowercased for `CharLm`.
    pub char_lowercase: bool,
    /// Optional projection dimension applied to forward/backward `CharLm` outputs.
    pub charlm_projection: Option<usize>,
    /// Whether forward `CharLm` is attached.
    pub has_charlm_forward: bool,
    /// Whether backward `CharLm` is attached.
    pub has_charlm_backward: bool,
    /// Legacy ELMo flag (always rejected with `E406` when `true`).
    pub use_elmo: bool,
    /// Optional contextual Transformer backbone identifier / local path.
    pub bert_model: Option<String>,
    /// Optional number of top Transformer layers mixed by `bert_layer_mix`.
    pub bert_hidden_layers: Option<usize>,
    /// Whether PEFT (`bert_lora`) adapter weights are attached.
    pub use_peft: bool,
    /// Whether a 2-layer BiLSTM precedes the convolutional filters.
    pub bilstm: bool,
    /// BiLSTM hidden dimension per direction (upstream default `300`).
    pub bilstm_hidden_dim: usize,
    /// Channel-axis 2-D max-pooling width (upstream default `1`).
    pub maxpool_width: usize,
    /// Default inference word-budget batch size (`5000`).
    pub batch_size: usize,
    /// Whether `ConstituencyClassifier` backpropagates gradients into the embedded parser.
    pub constituency_backprop: bool,
    /// Whether `ConstituencyClassifier` batch-norm metadata flag is set.
    pub constituency_batch_norm: bool,
    /// Whether `TreeEmbedding` applies node attention (`query`/`key`/`value`).
    pub constituency_node_attn: bool,
    /// Whether `TreeEmbedding` reads the top constituent stack output instead of `constituents[-2]`.
    pub constituency_top_layer: bool,
    /// Whether `TreeEmbedding` constructs keys over all word positions rather than endpoints only.
    pub constituency_all_words: bool,
}

impl SentimentConfig {
    /// Creates a [`SentimentConfig`] for `num_classes` with upstream CNN defaults.
    pub fn new(num_classes: usize) -> Self {
        Self {
            model_type: ClassifierModelType::Cnn,
            filter_sizes: vec![
                ConvFilterSpec::OneDim(3),
                ConvFilterSpec::OneDim(4),
                ConvFilterSpec::OneDim(5),
            ],
            filter_channels: vec![1000, 1000, 1000],
            fc_shapes: vec![400, 100],
            dropout: 0.5,
            num_classes,
            wordvec_type: WordVecType::Word2Vec,
            extra_wordvec_method: ExtraVectorsMode::None,
            extra_wordvec_dim: 0,
            extra_wordvec_max_norm: None,
            char_lowercase: false,
            charlm_projection: None,
            has_charlm_forward: false,
            has_charlm_backward: false,
            use_elmo: false,
            bert_model: None,
            bert_hidden_layers: None,
            use_peft: false,
            bilstm: false,
            bilstm_hidden_dim: 300,
            maxpool_width: 1,
            batch_size: DEFAULT_SENTIMENT_BATCH_SIZE,
            constituency_backprop: false,
            constituency_batch_norm: false,
            constituency_node_attn: false,
            constituency_top_layer: false,
            constituency_all_words: false,
        }
    }

    /// Creates a [`SentimentConfig`] preconfigured for [`ClassifierModelType::Constituency`] (`DQ-163`).
    pub fn new_constituency(num_classes: usize) -> Self {
        let mut cfg = Self::new(num_classes);
        cfg.model_type = ClassifierModelType::Constituency;
        cfg
    }

    /// Builds a [`TreeEmbeddingConfig`] from the `constituency_*` fields of this configuration.
    pub const fn tree_embedding_config(&self) -> TreeEmbeddingConfig {
        TreeEmbeddingConfig {
            all_words: self.constituency_all_words,
            backprop: self.constituency_backprop,
            node_attn: self.constituency_node_attn,
            top_layer: self.constituency_top_layer,
        }
    }

    /// Validates configuration invariants and enforces `use_elmo == true` rejection (`E406`).
    pub fn validate(&self) -> Result<()> {
        if self.use_elmo {
            return Err(StanzaError::model(
                "sentiment",
                "use_elmo=true requires external ELMo runtime and is unsupported",
            ));
        }
        if self.num_classes == 0 {
            return Err(StanzaError::model(
                "sentiment",
                "num_classes must be positive",
            ));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::model(
                "sentiment",
                format!("dropout must be in [0.0, 1.0), got {}", self.dropout),
            ));
        }
        if self.model_type == ClassifierModelType::Constituency {
            return Ok(());
        }
        if self.filter_sizes.is_empty() {
            return Err(StanzaError::model(
                "sentiment",
                "filter_sizes must be non-empty",
            ));
        }
        if self.filter_channels.len() != self.filter_sizes.len() {
            return Err(StanzaError::model(
                "sentiment",
                format!(
                    "filter_channels length ({}) must match filter_sizes length ({})",
                    self.filter_channels.len(),
                    self.filter_sizes.len()
                ),
            ));
        }
        if self.maxpool_width == 0 {
            return Err(StanzaError::model(
                "sentiment",
                "maxpool_width must be positive",
            ));
        }
        if self.bilstm && self.bilstm_hidden_dim == 0 {
            return Err(StanzaError::model(
                "sentiment",
                "bilstm_hidden_dim must be positive when bilstm is enabled",
            ));
        }
        Ok(())
    }

    /// Parses a [`SentimentConfig`] from a checkpoint hyperparameter map.
    pub fn from_checkpoint_map(
        map: &BTreeMap<String, CheckpointValue>,
        num_labels: usize,
    ) -> Result<Self> {
        let reader = ConfigReader::new("sentiment", map);
        let model_type = ClassifierModelType::parse(reader.str_or("model_type", "CNN")?)?;
        let use_elmo = reader.bool_or("use_elmo", false)?;
        if use_elmo {
            return Err(StanzaError::model(
                "sentiment",
                "use_elmo=true requires external ELMo runtime and is unsupported",
            ));
        }

        let fc_shapes = parse_usize_list(map.get("fc_shapes"), "fc_shapes")?;
        let dropout = reader.f64_or("dropout", 0.5)?;
        let num_classes = reader.usize_or("num_classes", num_labels)?;
        let batch_size = reader.usize_or("batch_size", DEFAULT_SENTIMENT_BATCH_SIZE)?;

        if model_type == ClassifierModelType::Constituency {
            let mut cfg = Self::new_constituency(num_classes);
            cfg.fc_shapes = fc_shapes;
            cfg.dropout = dropout;
            cfg.batch_size = batch_size;
            cfg.constituency_backprop = reader.bool_or("constituency_backprop", false)?;
            cfg.constituency_batch_norm = reader.bool_or("constituency_batch_norm", false)?;
            cfg.constituency_node_attn = reader.bool_or("constituency_node_attn", false)?;
            cfg.constituency_top_layer = reader.bool_or("constituency_top_layer", false)?;
            cfg.constituency_all_words = reader.bool_or("constituency_all_words", false)?;
            cfg.validate()?;
            return Ok(cfg);
        }

        let filter_sizes = parse_filter_sizes(map.get("filter_sizes"))?;
        let filter_channels =
            parse_filter_channels(map.get("filter_channels"), filter_sizes.len())?;
        let wordvec_type = WordVecType::parse(reader.str_or("wordvec_type", "WORD2VEC")?)?;
        let extra_wordvec_method =
            ExtraVectorsMode::parse(reader.str_or("extra_wordvec_method", "NONE")?)?;
        let extra_wordvec_dim = reader.usize_or("extra_wordvec_dim", 0)?;
        let extra_wordvec_max_norm = match map.get("extra_wordvec_max_norm") {
            Some(CheckpointValue::Float(v)) if v.is_finite() && *v > 0.0 => Some(*v),
            Some(CheckpointValue::Int(v)) if *v > 0 => Some(*v as f64),
            _ => None,
        };
        let char_lowercase = reader.bool_or("char_lowercase", false)?;
        let charlm_projection = match map.get("charlm_projection") {
            Some(CheckpointValue::Int(n)) if *n > 0 => Some(*n as usize),
            _ => None,
        };
        let has_charlm_forward = reader.bool_or("has_charlm_forward", false)?;
        let has_charlm_backward = reader.bool_or("has_charlm_backward", false)?;
        let bert_model = reader
            .optional_str("bert_model")?
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let bert_hidden_layers = match map.get("bert_hidden_layers") {
            Some(CheckpointValue::Int(n)) if *n > 0 => Some(*n as usize),
            _ => None,
        };
        let use_peft = reader.bool_or("use_peft", false)?;
        let bilstm = reader.bool_or("bilstm", false)?;
        let bilstm_hidden_dim = reader.usize_or("bilstm_hidden_dim", 300)?;
        let maxpool_width = reader.usize_or("maxpool_width", 1)?;

        let cfg = Self {
            model_type,
            filter_sizes,
            filter_channels,
            fc_shapes,
            dropout,
            num_classes,
            wordvec_type,
            extra_wordvec_method,
            extra_wordvec_dim,
            extra_wordvec_max_norm,
            char_lowercase,
            charlm_projection,
            has_charlm_forward,
            has_charlm_backward,
            use_elmo,
            bert_model,
            bert_hidden_layers,
            use_peft,
            bilstm,
            bilstm_hidden_dim,
            maxpool_width,
            batch_size,
            constituency_backprop: false,
            constituency_batch_norm: false,
            constituency_node_attn: false,
            constituency_top_layer: false,
            constituency_all_words: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration into a checkpoint hyperparameter map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "model_type".to_string(),
            CheckpointValue::String(self.model_type.as_str().to_string()),
        );
        map.insert(
            "fc_shapes".to_string(),
            CheckpointValue::List(
                self.fc_shapes
                    .iter()
                    .map(|&w| CheckpointValue::Int(w as i64))
                    .collect(),
            ),
        );
        map.insert("dropout".to_string(), CheckpointValue::Float(self.dropout));
        map.insert(
            "num_classes".to_string(),
            CheckpointValue::Int(self.num_classes as i64),
        );
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        if self.model_type == ClassifierModelType::Constituency {
            map.insert(
                "constituency_backprop".to_string(),
                CheckpointValue::Bool(self.constituency_backprop),
            );
            map.insert(
                "constituency_batch_norm".to_string(),
                CheckpointValue::Bool(self.constituency_batch_norm),
            );
            map.insert(
                "constituency_node_attn".to_string(),
                CheckpointValue::Bool(self.constituency_node_attn),
            );
            map.insert(
                "constituency_top_layer".to_string(),
                CheckpointValue::Bool(self.constituency_top_layer),
            );
            map.insert(
                "constituency_all_words".to_string(),
                CheckpointValue::Bool(self.constituency_all_words),
            );
            return map;
        }
        map.insert(
            "filter_sizes".to_string(),
            CheckpointValue::List(
                self.filter_sizes
                    .iter()
                    .map(|f| match *f {
                        ConvFilterSpec::OneDim(k) => CheckpointValue::Int(k as i64),
                        ConvFilterSpec::TwoDim(h, w) => CheckpointValue::List(vec![
                            CheckpointValue::Int(h as i64),
                            CheckpointValue::Int(w as i64),
                        ]),
                    })
                    .collect(),
            ),
        );
        map.insert(
            "filter_channels".to_string(),
            CheckpointValue::List(
                self.filter_channels
                    .iter()
                    .map(|&c| CheckpointValue::Int(c as i64))
                    .collect(),
            ),
        );
        map.insert(
            "wordvec_type".to_string(),
            CheckpointValue::String(self.wordvec_type.as_str().to_string()),
        );
        map.insert(
            "extra_wordvec_method".to_string(),
            CheckpointValue::String(self.extra_wordvec_method.as_str().to_string()),
        );
        map.insert(
            "extra_wordvec_dim".to_string(),
            CheckpointValue::Int(self.extra_wordvec_dim as i64),
        );
        if let Some(mn) = self.extra_wordvec_max_norm {
            map.insert(
                "extra_wordvec_max_norm".to_string(),
                CheckpointValue::Float(mn),
            );
        }
        map.insert(
            "char_lowercase".to_string(),
            CheckpointValue::Bool(self.char_lowercase),
        );
        if let Some(proj) = self.charlm_projection {
            map.insert(
                "charlm_projection".to_string(),
                CheckpointValue::Int(proj as i64),
            );
        }
        map.insert(
            "has_charlm_forward".to_string(),
            CheckpointValue::Bool(self.has_charlm_forward),
        );
        map.insert(
            "has_charlm_backward".to_string(),
            CheckpointValue::Bool(self.has_charlm_backward),
        );
        map.insert("use_elmo".to_string(), CheckpointValue::Bool(self.use_elmo));
        if let Some(bm) = &self.bert_model {
            map.insert(
                "bert_model".to_string(),
                CheckpointValue::String(bm.clone()),
            );
        }
        if let Some(hl) = self.bert_hidden_layers {
            map.insert(
                "bert_hidden_layers".to_string(),
                CheckpointValue::Int(hl as i64),
            );
        }
        map.insert("use_peft".to_string(), CheckpointValue::Bool(self.use_peft));
        map.insert("bilstm".to_string(), CheckpointValue::Bool(self.bilstm));
        map.insert(
            "bilstm_hidden_dim".to_string(),
            CheckpointValue::Int(self.bilstm_hidden_dim as i64),
        );
        map.insert(
            "maxpool_width".to_string(),
            CheckpointValue::Int(self.maxpool_width as i64),
        );
        map
    }
}

/// Differentiable 2-D strided convolution block matching PyTorch
/// `nn.Conv2d(1, out_channels, kernel_size=(h, w), stride=(1, w))`.
#[derive(Debug, Clone)]
struct StridedConv2d {
    out_channels: usize,
    kernel_h: usize,
    kernel_w: usize,
    weight: Param, // [out_channels, 1, kernel_h, kernel_w]
    bias: Param,   // [out_channels]
}

impl StridedConv2d {
    fn new(
        scope: &ParamScope,
        out_channels: usize,
        kernel_h: usize,
        kernel_w: usize,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let dtype = scope.default_dtype();
        let bound = 1.0 / ((kernel_h * kernel_w) as f64).sqrt();
        let init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        let weight = scope.get_or_init(
            "weight",
            [out_channels, 1, kernel_h, kernel_w],
            dtype,
            true,
            |s, dt, d| init.initialize_tensor(s, dt, d, rng),
        )?;
        let bias = scope.get_or_init("bias", [out_channels], dtype, true, |s, dt, d| {
            init.initialize_tensor(s, dt, d, rng)
        })?;
        Ok(Self {
            out_channels,
            kernel_h,
            kernel_w,
            weight,
            bias,
        })
    }

    /// Applies strided 2-D convolution to `x` (`[B, T, D]`) and returns `[B, out_channels * n_cols, T_out]`,
    /// matching `conv(x.unsqueeze(1)).transpose(2, 3).flatten(1, 2)` in `cnn_classifier.py:496`.
    fn forward(&self, x: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let dims = x.dims();
        let (batch, seq_len, feat_dim) = (dims[0], dims[1], dims[2]);
        let t_out = seq_len
            .checked_sub(self.kernel_h)
            .map(|d| d + 1)
            .ok_or_else(|| {
                StanzaError::model(
                    "sentiment",
                    format!(
                        "2D conv input length ({seq_len}) shorter than kernel height ({})",
                        self.kernel_h
                    ),
                )
            })?;
        let n_cols = feat_dim / self.kernel_w;
        if n_cols == 0 {
            return Err(StanzaError::model(
                "sentiment",
                format!(
                    "2D conv input width ({feat_dim}) smaller than kernel width ({})",
                    self.kernel_w
                ),
            ));
        }

        let w = match mode {
            ExecutionMode::Train => self.weight.as_tensor(),
            ExecutionMode::Eval => self.weight.as_eval_tensor(),
        };
        let b = match mode {
            ExecutionMode::Train => self.bias.as_tensor(),
            ExecutionMode::Eval => self.bias.as_eval_tensor(),
        };
        // Flatten weight to [C_out, h * w] -> transpose to [h * w, C_out].
        let w_mat = w
            .reshape([self.out_channels, self.kernel_h * self.kernel_w])?
            .t()?;

        // Gather all (t, col) patches -> [B * t_out * n_cols, h * w].
        let mut patches = Vec::with_capacity(t_out * n_cols);
        for t in 0..t_out {
            let t_slice = x.narrow(1, t, self.kernel_h)?; // [B, h, D]
            for c in 0..n_cols {
                let patch = t_slice
                    .narrow(2, c * self.kernel_w, self.kernel_w)?
                    .contiguous()?
                    .reshape([batch, self.kernel_h * self.kernel_w])?;
                patches.push(patch);
            }
        }
        // Stack along patch axis -> [B, t_out * n_cols, h * w].
        let patch_refs: Vec<&Tensor> = patches.iter().collect();
        let stacked = Tensor::stack(&patch_refs, 1)?;
        let flat_in = stacked.reshape([batch * t_out * n_cols, self.kernel_h * self.kernel_w])?;
        let out_flat = flat_in.matmul(&w_mat)?.broadcast_add(&b)?; // [B * t_out * n_cols, C_out]
        // Reshape to [B, t_out, n_cols, C_out] -> transpose to [B, C_out, n_cols, t_out] -> [B, C_out * n_cols, t_out].
        let out_4d = out_flat
            .reshape([batch, t_out, n_cols, self.out_channels])?
            .permute(&[0, 3, 2, 1])?
            .contiguous()?;
        out_4d.reshape([batch, self.out_channels * n_cols, t_out])
    }
}

#[derive(Debug, Clone)]
enum ConvBranch {
    OneDim { conv: Conv1d },
    TwoDim { conv: StridedConv2d },
}

struct CnnSentimentCore {
    pretrain: Arc<Pretrain>,
    unk: Param,
    extra_vocab: Option<Vec<String>>,
    extra_vocab_map: Option<BTreeMap<String, usize>>,
    extra_embedding: Option<Embedding>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    charmodel_forward_projection: Option<Linear>,
    charmodel_backward_projection: Option<Linear>,
    bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    #[allow(dead_code)]
    bert_layer_mix: Option<Linear>,
    bilstm: Option<BiLstm>,
    conv_layers: Vec<ConvBranch>,
    max_window: usize,
}

enum SentimentBackend {
    Cnn(Box<CnnSentimentCore>),
    Constituency(Box<TreeEmbedding>),
}

/// Single-model inference and training TextCNN / BiLSTM / Transformer / ConstituencyTree
/// sentiment classifier (`DQ-153`, `DQ-163`).
pub struct SentimentModel {
    config: SentimentConfig,
    store: ParamStore,
    device: ComputeDevice,
    labels: Vec<String>,
    backend: SentimentBackend,
    lora_adapter: Option<LoraAdapter>,
    fc_layers: Vec<Linear>,
    dropout: Dropout,
}

impl std::fmt::Debug for SentimentModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.backend {
            SentimentBackend::Cnn(cnn) => f
                .debug_struct("SentimentModel")
                .field("model_type", &self.config.model_type)
                .field("labels", &self.labels)
                .field("num_convs", &cnn.conv_layers.len())
                .field("has_bilstm", &cnn.bilstm.is_some())
                .field("has_bert", &cnn.bert_embedder.is_some())
                .field("has_lora", &self.lora_adapter.is_some())
                .finish(),
            SentimentBackend::Constituency(te) => f
                .debug_struct("SentimentModel")
                .field("model_type", &self.config.model_type)
                .field("labels", &self.labels)
                .field("tree_embedding_output_size", &te.output_size())
                .field("tree_embedding_config", &te.config())
                .finish(),
        }
    }
}

impl SentimentModel {
    /// Constructs a freshly initialized CNN [`SentimentModel`] on `device`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut config: SentimentConfig,
        labels: Vec<String>,
        pretrain: Arc<Pretrain>,
        extra_vocab: Option<Vec<String>>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if labels.is_empty() {
            return Err(StanzaError::model("sentiment", "labels cannot be empty"));
        }
        if config.model_type == ClassifierModelType::Constituency {
            return Err(StanzaError::model(
                "sentiment",
                "use SentimentModel::new_constituency to initialize a ClassifierModelType::Constituency model with a ConstituencyModel parser",
            ));
        }
        config.num_classes = labels.len();
        config.validate()?;

        let store = new_param_store(&device);
        let root = store.scope("");
        let emb_dim = pretrain.emb_dim();
        let dtype = root.default_dtype();

        // Learnable UNK vector matching cnn_classifier.py:143.
        let unk_std = 1.0 / (emb_dim as f64).sqrt() / 10.0;
        let unk_init = InitStrategy::Normal {
            mean: 0.0,
            std: unk_std,
        };
        let unk = root.get_or_init("unk", [emb_dim], dtype, true, |s, dt, d| {
            unk_init.initialize_tensor(s, dt, d, rng)
        })?;

        let (extra_vocab_clean, extra_vocab_map, extra_embedding) = match config
            .extra_wordvec_method
        {
            ExtraVectorsMode::None => {
                config.extra_wordvec_dim = 0;
                (None, None, None)
            }
            ExtraVectorsMode::Sum | ExtraVectorsMode::Concat => {
                let ev = extra_vocab.ok_or_else(|| {
                    StanzaError::model(
                        "sentiment",
                        format!(
                            "extra_vocab is required for extra_wordvec_method {:?}",
                            config.extra_wordvec_method
                        ),
                    )
                })?;
                if ev.is_empty() {
                    return Err(StanzaError::model(
                        "sentiment",
                        "extra_vocab cannot be empty when extra_wordvec_method is enabled",
                    ));
                }
                if config.extra_wordvec_dim == 0 {
                    config.extra_wordvec_dim = emb_dim;
                }
                if config.extra_wordvec_method == ExtraVectorsMode::Sum
                    && config.extra_wordvec_dim != emb_dim
                {
                    return Err(StanzaError::model(
                        "sentiment",
                        format!(
                            "extra_wordvec_dim ({}) must equal pretrain embedding_dim ({emb_dim}) for ExtraVectorsMode::Sum",
                            config.extra_wordvec_dim
                        ),
                    ));
                }
                let map: BTreeMap<String, usize> =
                    ev.iter().enumerate().map(|(i, w)| (w.clone(), i)).collect();
                let emb = Embedding::new(
                    &root.push("extra_embedding"),
                    ev.len(),
                    config.extra_wordvec_dim,
                    Some(PAD_ID),
                    rng,
                )?;
                if let Some(max_norm) = config.extra_wordvec_max_norm {
                    clamp_embedding_row_norms(&emb, max_norm, &device)?;
                }
                (Some(ev), Some(map), Some(emb))
            }
        };

        let mut total_emb_dim = match config.extra_wordvec_method {
            ExtraVectorsMode::None | ExtraVectorsMode::Sum => emb_dim,
            ExtraVectorsMode::Concat => emb_dim + config.extra_wordvec_dim,
        };

        let mut charmodel_forward_projection = None;
        if let Some(ref fwd) = forward_charlm {
            config.has_charlm_forward = true;
            if let Some(proj) = config.charlm_projection {
                charmodel_forward_projection = Some(Linear::new(
                    &root.push("charmodel_forward_projection"),
                    fwd.hidden_dim(),
                    proj,
                    true,
                    rng,
                )?);
                total_emb_dim += proj;
            } else {
                total_emb_dim += fwd.hidden_dim();
            }
        }

        let mut charmodel_backward_projection = None;
        if let Some(ref bwd) = backward_charlm {
            config.has_charlm_backward = true;
            if let Some(proj) = config.charlm_projection {
                charmodel_backward_projection = Some(Linear::new(
                    &root.push("charmodel_backward_projection"),
                    bwd.hidden_dim(),
                    proj,
                    true,
                    rng,
                )?);
                total_emb_dim += proj;
            } else {
                total_emb_dim += bwd.hidden_dim();
            }
        }

        let mut bert_layer_mix = None;
        if config.bert_model.is_some() || bert_embedder.is_some() {
            let Some(ref embedder) = bert_embedder else {
                return Err(StanzaError::model(
                    "sentiment",
                    "SentimentModel requires a ContextualEmbedder when bert_model is configured",
                ));
            };
            if let Some(hl) = config.bert_hidden_layers
                && hl > 0
            {
                let clamped = hl.min(embedder.num_layers() + 1);
                config.bert_hidden_layers = Some(clamped);
                bert_layer_mix = Some(Linear::new_with_init(
                    &root.push("bert_layer_mix"),
                    clamped,
                    1,
                    false,
                    InitStrategy::Zeros,
                    InitStrategy::Zeros,
                    rng,
                )?);
            }
            total_emb_dim += embedder.hidden_size();
        }

        let (bilstm, conv_input_dim) = if config.bilstm {
            let lcfg = LstmConfig::new(total_emb_dim, config.bilstm_hidden_dim)
                .with_num_layers(2)
                .with_batch_first(true)
                .with_bidirectional(true)
                .with_dropout(0.2);
            (
                Some(BiLstm::new(&root.push("bilstm"), lcfg, rng)?),
                config.bilstm_hidden_dim * 2,
            )
        } else {
            (None, total_emb_dim)
        };

        let conv_scope = root.push("conv_layers");
        let mut conv_layers = Vec::with_capacity(config.filter_sizes.len());
        let mut fc_input_size = 0usize;
        let mut max_window = 1usize;

        for (idx, (&fspec, &fch)) in config
            .filter_sizes
            .iter()
            .zip(config.filter_channels.iter())
            .enumerate()
        {
            let branch_scope = conv_scope.push(&idx.to_string());
            match fspec {
                ConvFilterSpec::OneDim(k) => {
                    if k == 0 || fch == 0 || fch < config.maxpool_width {
                        return Err(StanzaError::model(
                            "sentiment",
                            format!(
                                "invalid 1D conv filter #{idx}: kernel={k}, channels={fch}, maxpool_width={}",
                                config.maxpool_width
                            ),
                        ));
                    }
                    max_window = max_window.max(k);
                    let c_cfg = Conv1dConfig::new(conv_input_dim, fch, k);
                    let conv = Conv1d::new(&branch_scope, c_cfg, rng)?;
                    fc_input_size += fch / config.maxpool_width;
                    conv_layers.push(ConvBranch::OneDim { conv });
                }
                ConvFilterSpec::TwoDim(h, w) => {
                    if h == 0 || w == 0 || conv_input_dim < w {
                        return Err(StanzaError::model(
                            "sentiment",
                            format!(
                                "invalid 2D conv filter #{idx}: kernel=({h}, {w}), conv_input_dim={conv_input_dim}"
                            ),
                        ));
                    }
                    let n_cols = conv_input_dim / w;
                    let total_ch = fch * n_cols;
                    if total_ch < config.maxpool_width {
                        return Err(StanzaError::model(
                            "sentiment",
                            format!(
                                "2D conv filter #{idx} channels ({total_ch}) smaller than maxpool_width ({})",
                                config.maxpool_width
                            ),
                        ));
                    }
                    max_window = max_window.max(h).max(w);
                    let conv = StridedConv2d::new(&branch_scope, fch, h, w, rng)?;
                    fc_input_size += total_ch / config.maxpool_width;
                    conv_layers.push(ConvBranch::TwoDim { conv });
                }
            }
        }

        let fc_scope = root.push("fc_layers");
        let mut fc_layers = Vec::with_capacity(config.fc_shapes.len() + 1);
        let mut prev_dim = fc_input_size;
        for (i, &shape) in config.fc_shapes.iter().enumerate() {
            fc_layers.push(Linear::new(
                &fc_scope.push(&i.to_string()),
                prev_dim,
                shape,
                true,
                rng,
            )?);
            prev_dim = shape;
        }
        fc_layers.push(Linear::new(
            &fc_scope.push(&config.fc_shapes.len().to_string()),
            prev_dim,
            config.num_classes,
            true,
            rng,
        )?);

        let dropout = Dropout::new(config.dropout)?;

        Ok(Self {
            config,
            store,
            device,
            labels,
            backend: SentimentBackend::Cnn(Box::new(CnnSentimentCore {
                pretrain,
                unk,
                extra_vocab: extra_vocab_clean,
                extra_vocab_map,
                extra_embedding,
                forward_charlm,
                backward_charlm,
                charmodel_forward_projection,
                charmodel_backward_projection,
                bert_embedder,
                bert_layer_mix,
                bilstm,
                conv_layers,
                max_window,
            })),
            lora_adapter: None,
            fc_layers,
            dropout,
        })
    }

    /// Constructs a freshly initialized [`ClassifierModelType::Constituency`] sentiment
    /// classifier (`ConstituencyClassifier`, `DQ-163`) backed by [`TreeEmbedding`] over `parser`.
    pub fn new_constituency(
        mut config: SentimentConfig,
        labels: Vec<String>,
        parser: Arc<ConstituencyModel>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if labels.is_empty() {
            return Err(StanzaError::model("sentiment", "labels cannot be empty"));
        }
        config.model_type = ClassifierModelType::Constituency;
        config.num_classes = labels.len();
        config.validate()?;

        let store = new_param_store(&device);
        let root = store.scope("");
        let te_cfg = config.tree_embedding_config();
        let tree_embedding = TreeEmbedding::new_in_scope(
            &root.push("tree_embedding"),
            store.clone(),
            parser,
            te_cfg,
            rng,
        )?;

        let fc_scope = root.push("fc_layers");
        let mut fc_layers = Vec::with_capacity(config.fc_shapes.len() + 1);
        let mut prev_dim = tree_embedding.output_size();
        for (i, &shape) in config.fc_shapes.iter().enumerate() {
            fc_layers.push(Linear::new(
                &fc_scope.push(&i.to_string()),
                prev_dim,
                shape,
                true,
                rng,
            )?);
            prev_dim = shape;
        }
        fc_layers.push(Linear::new(
            &fc_scope.push(&config.fc_shapes.len().to_string()),
            prev_dim,
            config.num_classes,
            true,
            rng,
        )?);
        let dropout = Dropout::new(config.dropout)?;

        Ok(Self {
            config,
            store,
            device,
            labels,
            backend: SentimentBackend::Constituency(Box::new(tree_embedding)),
            lora_adapter: None,
            fc_layers,
            dropout,
        })
    }

    /// Returns the embedded [`TreeEmbedding`] when `config().model_type == ClassifierModelType::Constituency`.
    pub fn tree_embedding(&self) -> Option<&TreeEmbedding> {
        match &self.backend {
            SentimentBackend::Constituency(te) => Some(te.as_ref()),
            SentimentBackend::Cnn(_) => None,
        }
    }

    /// Returns the immutable [`SentimentConfig`].
    pub const fn config(&self) -> &SentimentConfig {
        &self.config
    }

    /// Returns the owned [`ParamStore`].
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the ordered class label strings (`labels[class_idx]`).
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Returns the optional attached [`LoraAdapter`].
    pub const fn lora_adapter(&self) -> Option<&LoraAdapter> {
        self.lora_adapter.as_ref()
    }

    /// Runs the classifier forward pass returning raw class logits `[B, num_classes]`.
    pub fn forward(
        &self,
        sentences: &[Vec<String>],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let SentimentBackend::Cnn(ref cnn) = self.backend else {
            return Err(StanzaError::model(
                "sentiment",
                "forward(sentences) requires ClassifierModelType::Cnn; use forward_trees for ClassifierModelType::Constituency",
            ));
        };
        if sentences.is_empty() {
            return Err(StanzaError::model(
                "sentiment",
                "cannot run sentiment forward on an empty batch",
            ));
        }
        let batch_size = sentences.len();
        let max_sent = sentences.iter().map(Vec::len).max().unwrap_or(0);
        let max_phrase_len = max_sent.max(cnn.max_window);

        let pt_vocab = cnn.pretrain.vocab();
        let mut batch_ids = vec![PAD_ID; batch_size * max_phrase_len];
        let mut unk_mask_vals = vec![0.0f32; batch_size * max_phrase_len];
        let mut extra_ids = if cnn.extra_embedding.is_some() {
            vec![PAD_ID; batch_size * max_phrase_len]
        } else {
            Vec::new()
        };
        let mut begin_paddings = Vec::with_capacity(batch_size);

        for (b, phrase) in sentences.iter().enumerate() {
            let begin_pad = if mode == ExecutionMode::Train
                && max_phrase_len > phrase.len()
                && let Some(r) = rng.as_deref_mut()
            {
                let span = (max_phrase_len - phrase.len() + 1) as u64;
                (r.next_u64() % span) as usize
            } else {
                0usize
            };
            begin_paddings.push(begin_pad);

            for (i, word) in phrase.iter().enumerate() {
                let pos = begin_pad + i;
                let id = map_sentiment_word(pt_vocab, word);
                batch_ids[b * max_phrase_len + pos] = id;
                if id == UNK_ID {
                    unk_mask_vals[b * max_phrase_len + pos] = 1.0;
                }
                if let Some(ref emap) = cnn.extra_vocab_map {
                    let eid = if let Some(&found) = emap.get(word) {
                        if mode == ExecutionMode::Train
                            && let Some(r) = rng.as_deref_mut()
                            && r.next_f64() < 0.01
                        {
                            UNK_ID
                        } else {
                            found
                        }
                    } else {
                        UNK_ID
                    };
                    extra_ids[b * max_phrase_len + pos] = eid;
                }
            }
        }

        let ids_t =
            usize_slice_to_u32_tensor(&batch_ids, [batch_size, max_phrase_len], &self.device)?;
        let pt_vecs = cnn
            .pretrain
            .emb()
            .to_device(&self.device)?
            .index_select(&ids_t.reshape([batch_size * max_phrase_len])?, 0)?
            .reshape([batch_size, max_phrase_len, cnn.pretrain.emb_dim()])?;
        let unk_vec = match mode {
            ExecutionMode::Train => cnn.unk.as_tensor(),
            ExecutionMode::Eval => cnn.unk.as_eval_tensor(),
        }
        .reshape([1, 1, cnn.pretrain.emb_dim()])?;
        let unk_mask = Tensor::from_slice_f32(
            &unk_mask_vals,
            [batch_size, max_phrase_len, 1],
            &self.device,
        )?
        .to_dtype(pt_vecs.dtype())?;
        let keep_mask = unk_mask.affine(-1.0, 1.0)?;
        let input_vectors = pt_vecs
            .broadcast_mul(&keep_mask)?
            .add(&unk_mask.broadcast_mul(&unk_vec)?)?;

        let mut all_inputs: Vec<Tensor> = if let Some(ref extra_emb) = cnn.extra_embedding {
            let e_t =
                usize_slice_to_u32_tensor(&extra_ids, [batch_size, max_phrase_len], &self.device)?;
            let e_vecs = extra_emb.forward(&e_t, mode)?;
            match self.config.extra_wordvec_method {
                ExtraVectorsMode::Concat => vec![input_vectors, e_vecs],
                ExtraVectorsMode::Sum => vec![input_vectors.add(&e_vecs)?],
                ExtraVectorsMode::None => vec![input_vectors],
            }
        } else {
            vec![input_vectors]
        };

        if let Some(ref fwd) = cnn.forward_charlm {
            let rep = build_char_channel(
                sentences,
                max_phrase_len,
                fwd,
                cnn.charmodel_forward_projection.as_ref(),
                &begin_paddings,
                self.config.char_lowercase,
                mode,
                &self.device,
            )?;
            all_inputs.push(rep);
        }
        if let Some(ref bwd) = cnn.backward_charlm {
            let rep = build_char_channel(
                sentences,
                max_phrase_len,
                bwd,
                cnn.charmodel_backward_projection.as_ref(),
                &begin_paddings,
                self.config.char_lowercase,
                mode,
                &self.device,
            )?;
            all_inputs.push(rep);
        }
        if let Some(ref embedder) = cnn.bert_embedder {
            let bert_reps = embedder.embed_sentences(sentences, mode)?;
            let padded = pad_with_begin_offsets(
                &bert_reps,
                max_phrase_len,
                &begin_paddings,
                embedder.hidden_size(),
                &self.device,
            )?;
            all_inputs.push(padded);
        }

        let in_refs: Vec<&Tensor> = all_inputs.iter().collect();
        let mut x = if in_refs.len() == 1 {
            in_refs[0].clone()
        } else {
            Tensor::cat(&in_refs, 2)?
        };

        if let Some(ref lstm) = cnn.bilstm {
            let dropped = self.dropout.forward(&x, mode, rng.as_deref_mut())?;
            let (out, _) = lstm.forward(&dropped, None, mode, rng.as_deref_mut())?;
            x = out;
        }

        // Parallel convolutional branches + ReLU + Dropout + 2-D maxpool over (maxpool_width, T).
        let x_ncl = x.transpose(1, 2)?.contiguous()?; // [B, D, T]
        let mut pool_outs = Vec::with_capacity(cnn.conv_layers.len());
        for branch in &cnn.conv_layers {
            let raw_conv = match branch {
                ConvBranch::OneDim { conv } => conv.forward(&x_ncl, mode)?, // [B, C, T_out]
                ConvBranch::TwoDim { conv } => conv.forward(&x, mode)?, // [B, C * n_cols, T_out]
            };
            let activated = self
                .dropout
                .forward(&raw_conv.relu()?, mode, rng.as_deref_mut())?;
            let pooled = pool_conv_output(&activated, self.config.maxpool_width)?;
            pool_outs.push(pooled);
        }
        let pool_refs: Vec<&Tensor> = pool_outs.iter().collect();
        let mut h = if pool_refs.len() == 1 {
            pool_refs[0].clone()
        } else {
            Tensor::cat(&pool_refs, 1)?
        };

        let last_idx = self.fc_layers.len() - 1;
        for (i, fc) in self.fc_layers.iter().enumerate() {
            h = fc.forward(&h, mode)?;
            if i < last_idx {
                h = self.dropout.forward(&h.relu()?, mode, rng.as_deref_mut())?;
            }
        }
        Ok(h)
    }

    /// Runs the [`ClassifierModelType::Constituency`] forward pass over constituency [`Tree`]s,
    /// matching `constituency_classifier.py::ConstituencyClassifier.forward` (`DQ-163`).
    pub fn forward_trees(
        &self,
        trees: &[Tree],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let SentimentBackend::Constituency(ref te) = self.backend else {
            return Err(StanzaError::model(
                "sentiment",
                "forward_trees requires ClassifierModelType::Constituency; use forward for ClassifierModelType::Cnn",
            ));
        };
        if trees.is_empty() {
            return Err(StanzaError::model(
                "sentiment",
                "cannot run constituency sentiment forward on an empty batch",
            ));
        }
        let embeddings = te.embed_trees(trees, mode, rng.as_deref_mut())?;
        let mut pooled_rows = Vec::with_capacity(embeddings.len());
        for emb in &embeddings {
            pooled_rows.push(emb.max_dim(0)?);
        }
        let refs: Vec<&Tensor> = pooled_rows.iter().collect();
        let stacked = Tensor::stack(&refs, 0)?; // [B, output_size]
        let mut h = self.dropout.forward(&stacked, mode, rng.as_deref_mut())?;
        let last_idx = self.fc_layers.len() - 1;
        for (i, fc) in self.fc_layers.iter().enumerate() {
            h = fc.forward(&h, mode)?;
            if i < last_idx {
                h = self
                    .dropout
                    .forward(&h.gelu_erf()?, mode, rng.as_deref_mut())?;
            }
        }
        Ok(h)
    }

    /// Predicts argmax class indices (`0..num_classes`) from constituency [`Tree`]s.
    pub fn predict_indices_from_trees(&self, trees: &[Tree]) -> Result<Vec<usize>> {
        if trees.is_empty() {
            return Ok(Vec::new());
        }
        let logits = self.forward_trees(trees, ExecutionMode::Eval, None)?;
        argmax_rows(&logits)
    }

    /// Predicts label strings (`labels[class_idx]`) from constituency [`Tree`]s.
    pub fn predict_labels_from_trees(&self, trees: &[Tree]) -> Result<Vec<String>> {
        let indices = self.predict_indices_from_trees(trees)?;
        indices
            .into_iter()
            .map(|idx| {
                self.labels.get(idx).cloned().ok_or_else(|| {
                    StanzaError::model(
                        "sentiment",
                        format!("predicted class index {idx} out of bounds"),
                    )
                })
            })
            .collect()
    }

    /// Predicts strictly validated integer sentiment labels from constituency [`Tree`]s,
    /// returning [`StanzaError::Model`] (`E406`) on any non-integer label (`DQ-163`).
    pub fn predict_sentiment_ints_from_trees(&self, trees: &[Tree]) -> Result<Vec<i32>> {
        let str_labels = self.predict_labels_from_trees(trees)?;
        parse_strict_sentiment_ints(&str_labels)
    }

    /// Computes differentiable cross-entropy training loss over constituency [`Tree`]s
    /// for `gold_labels` (`0..num_classes`), ready for [`Tensor::backward`].
    pub fn forward_loss_trees(
        &self,
        trees: &[Tree],
        gold_labels: &[usize],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        if trees.len() != gold_labels.len() {
            return Err(StanzaError::model(
                "sentiment",
                format!(
                    "trees ({}) and gold_labels ({}) must have equal length",
                    trees.len(),
                    gold_labels.len()
                ),
            ));
        }
        let logits = self.forward_trees(trees, ExecutionMode::Train, Some(rng))?;
        let targets: Vec<i64> = gold_labels.iter().map(|&id| id as i64).collect();
        cross_entropy_with_ignore(&logits, &targets, -1)
    }

    /// Predicts argmax class indices (`0..num_classes`) for `sentences`.
    pub fn predict_indices(&self, sentences: &[Vec<String>]) -> Result<Vec<usize>> {
        if sentences.is_empty() {
            return Ok(Vec::new());
        }
        let logits = self.forward(sentences, ExecutionMode::Eval, None)?;
        argmax_rows(&logits)
    }

    /// Predicts label strings (`labels[class_idx]`) for `sentences`.
    pub fn predict_labels(&self, sentences: &[Vec<String>]) -> Result<Vec<String>> {
        let indices = self.predict_indices(sentences)?;
        indices
            .into_iter()
            .map(|idx| {
                self.labels.get(idx).cloned().ok_or_else(|| {
                    StanzaError::model(
                        "sentiment",
                        format!("predicted class index {idx} out of bounds"),
                    )
                })
            })
            .collect()
    }

    /// Predicts strictly validated integer sentiment labels (`labels[class_idx].parse::<i32>()`),
    /// returning [`StanzaError::Model`] (`E406`) immediately on any non-integer label (`DQ-153`).
    pub fn predict_sentiment_ints(&self, sentences: &[Vec<String>]) -> Result<Vec<i32>> {
        // DD:DQ-153 — Strictly parses predicted class label strings as integers, failing with E406 on non-integer labels.
        let str_labels = self.predict_labels(sentences)?;
        parse_strict_sentiment_ints(&str_labels)
    }

    /// Computes differentiable cross-entropy training loss for `gold_labels` (`0..num_classes`).
    pub fn forward_loss(
        &self,
        sentences: &[Vec<String>],
        gold_labels: &[usize],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        if sentences.len() != gold_labels.len() {
            return Err(StanzaError::model(
                "sentiment",
                format!(
                    "sentences ({}) and gold_labels ({}) must have equal length",
                    sentences.len(),
                    gold_labels.len()
                ),
            ));
        }
        let logits = self.forward(sentences, ExecutionMode::Train, Some(rng))?;
        let targets: Vec<i64> = gold_labels.iter().map(|&id| id as i64).collect();
        cross_entropy_with_ignore(&logits, &targets, -1)
    }

    /// Exports this [`SentimentModel`] into a canonical safetensors bundle [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new().with_model_kind("sentiment");
        meta.config = self.config.to_checkpoint_map();
        meta.extras.insert(
            "labels".to_string(),
            CheckpointValue::List(
                self.labels
                    .iter()
                    .map(|l| CheckpointValue::String(l.clone()))
                    .collect(),
            ),
        );
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle);
        match &self.backend {
            SentimentBackend::Cnn(cnn) => {
                if let Some(ref ev) = cnn.extra_vocab {
                    meta.extras.insert(
                        "extra_vocab".to_string(),
                        CheckpointValue::List(
                            ev.iter()
                                .map(|w| CheckpointValue::String(w.clone()))
                                .collect(),
                        ),
                    );
                }
                for (name, tensor) in self.store.export_tensors()? {
                    ckpt.insert_tensor(name, tensor);
                }
            }
            SentimentBackend::Constituency(te) => {
                let (te_meta, te_tensors) = te.export_checkpoint_parts()?;
                meta.extras.insert("tree_embedding".to_string(), te_meta);
                for (name, tensor) in self.store.export_tensors()? {
                    if !name.starts_with("tree_embedding.") {
                        ckpt.insert_tensor(name, tensor);
                    }
                }
                for (name, tensor) in te_tensors {
                    ckpt.insert_tensor(name, tensor);
                }
            }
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

    /// Restores a [`SentimentModel`] from a [`Checkpoint`] (canonical bundle, nested `'params'`
    /// `.pt`, or legacy flat `.pt`), supporting both `ClassifierModelType::Cnn` and
    /// `ClassifierModelType::Constituency` (`DQ-163`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint(
        ckpt: &Checkpoint,
        device: ComputeDevice,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        lora_adapter: Option<LoraAdapter>,
    ) -> Result<Self> {
        let labels = parse_labels_list(ckpt.metadata.extras.get("labels"))?;
        let mut config = SentimentConfig::from_checkpoint_map(&ckpt.metadata.config, labels.len())?;

        if config.model_type == ClassifierModelType::Cnn {
            let is_scalar_filter_channels = matches!(
                ckpt.metadata.config.get("filter_channels"),
                None | Some(CheckpointValue::Null) | Some(CheckpointValue::Int(_))
            );
            if is_scalar_filter_channels {
                let conv_input_dim = if config.bilstm {
                    config.bilstm_hidden_dim * 2
                } else {
                    let mut dim = match config.extra_wordvec_method {
                        ExtraVectorsMode::None | ExtraVectorsMode::Sum => pretrain.emb_dim(),
                        ExtraVectorsMode::Concat => pretrain.emb_dim() + config.extra_wordvec_dim,
                    };
                    if let Some(ref fwd) = forward_charlm {
                        dim += config.charlm_projection.unwrap_or_else(|| fwd.hidden_dim());
                    }
                    if let Some(ref bwd) = backward_charlm {
                        dim += config.charlm_projection.unwrap_or_else(|| bwd.hidden_dim());
                    }
                    if let Some(ref emb) = bert_embedder {
                        dim += emb.hidden_size();
                    }
                    dim
                };
                for (idx, fspec) in config.filter_sizes.iter().enumerate() {
                    if let ConvFilterSpec::TwoDim(_h, w) = *fspec
                        && w > 0
                        && conv_input_dim >= w
                    {
                        let n_cols = conv_input_dim / w;
                        if let Some(scaled) = config.filter_channels[idx].checked_div(n_cols) {
                            config.filter_channels[idx] = scaled.max(1);
                        }
                    }
                }
            }
        }

        if config.model_type == ClassifierModelType::Constituency {
            let Some(CheckpointValue::Map(te_meta)) = ckpt.metadata.extras.get("tree_embedding")
            else {
                return Err(StanzaError::model(
                    "sentiment",
                    "constituency sentiment checkpoint missing 'tree_embedding' metadata",
                ));
            };
            let store = new_param_store(&device);
            let root = store.scope("");
            let tree_embedding = TreeEmbedding::from_embedded_checkpoint(
                ckpt,
                te_meta,
                &root.push("tree_embedding"),
                "tree_embedding",
                store.clone(),
                device.clone(),
                pretrain,
                forward_charlm,
                backward_charlm,
                bert_embedder,
            )?;

            let mut rng = DeterministicRng::from_u64(0);
            let fc_scope = root.push("fc_layers");
            let mut fc_layers = Vec::with_capacity(config.fc_shapes.len() + 1);
            let mut prev_dim = tree_embedding.output_size();
            for (i, &shape) in config.fc_shapes.iter().enumerate() {
                fc_layers.push(Linear::new(
                    &fc_scope.push(&i.to_string()),
                    prev_dim,
                    shape,
                    true,
                    &mut rng,
                )?);
                prev_dim = shape;
            }
            fc_layers.push(Linear::new(
                &fc_scope.push(&config.fc_shapes.len().to_string()),
                prev_dim,
                config.num_classes,
                true,
                &mut rng,
            )?);
            let dropout = Dropout::new(config.dropout)?;

            let mut fc_tensors = BTreeMap::new();
            for (raw_k, raw_t) in &ckpt.tensors {
                let norm_k = raw_k.strip_prefix("model.").unwrap_or(raw_k.as_str());
                if norm_k.starts_with("fc_layers.") {
                    fc_tensors.insert(norm_k.to_string(), raw_t.clone());
                }
            }
            let report = store.load_tensors(&fc_tensors, false)?;
            let missing_fc: Vec<&String> = report
                .missing_keys
                .iter()
                .filter(|k| k.starts_with("fc_layers."))
                .collect();
            if !missing_fc.is_empty() {
                return Err(StanzaError::model(
                    "sentiment",
                    format!(
                        "constituency sentiment checkpoint missing fc_layers parameters: {missing_fc:?}"
                    ),
                ));
            }
            return Ok(Self {
                config,
                store,
                device,
                labels,
                backend: SentimentBackend::Constituency(Box::new(tree_embedding)),
                lora_adapter,
                fc_layers,
                dropout,
            });
        }

        let extra_vocab = parse_optional_string_list(ckpt.metadata.extras.get("extra_vocab"))?;
        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new(
            config,
            labels,
            pretrain,
            extra_vocab,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            device,
            &mut rng,
        )?;

        let expected: BTreeSet<String> = model.store.named_params()?.into_keys().collect();
        let conv_layers_ref = match &model.backend {
            SentimentBackend::Cnn(cnn) => cnn.conv_layers.as_slice(),
            SentimentBackend::Constituency(_) => &[],
        };
        let mut loadable = BTreeMap::new();
        for (raw_k, raw_t) in &ckpt.tensors {
            if raw_k.starts_with("bert_lora.")
                || raw_k.starts_with("bert_model.")
                || raw_k.starts_with("embedding.")
                || raw_k.starts_with("forward_charlm.")
                || raw_k.starts_with("backward_charlm.")
            {
                continue;
            }
            // Strip nested "model." prefix produced by upstream `'params': {'model': ...}` `.pt` layout.
            let norm_k = raw_k.strip_prefix("model.").unwrap_or(raw_k.as_str());
            if !expected.contains(norm_k) {
                continue;
            }
            let tensor = maybe_convert_conv2d_to_conv1d(norm_k, raw_t, conv_layers_ref)?;
            loadable.insert(norm_k.to_string(), tensor);
        }

        model.store.load_tensors(&loadable, true)?;
        model.lora_adapter = lora_adapter;
        Ok(model)
    }

    /// Loads a [`SentimentModel`] from a safetensors bundle, PyTorch ZIP `.pt`, or legacy `.pt` file.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let ckpt = load_model_bundle(path_ref, &device, options)?;
        let lora_cfg = if ckpt.tensors.keys().any(|k| k.starts_with("bert_lora.")) {
            let sub: BTreeMap<String, Tensor> = ckpt
                .tensors
                .iter()
                .filter_map(|(k, v)| {
                    k.strip_prefix("bert_lora.")
                        .map(|rest| (rest.to_string(), v.clone()))
                })
                .collect();
            Some(infer_lora_config(&sub, &ckpt))
        } else {
            None
        };
        let lora_adapter =
            load_lora_adapter_from_path(path_ref, &device, options, lora_cfg.as_ref())?;
        Self::from_checkpoint(
            &ckpt,
            device,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            lora_adapter,
        )
    }
}

fn argmax_rows(logits: &Tensor) -> Result<Vec<usize>> {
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
        out.push(best_idx);
    }
    Ok(out)
}

fn parse_strict_sentiment_ints(str_labels: &[String]) -> Result<Vec<i32>> {
    let mut ints = Vec::with_capacity(str_labels.len());
    for raw in str_labels {
        let parsed = raw.trim().parse::<i32>().map_err(|_| {
            StanzaError::model(
                "sentiment",
                format!("predicted sentiment label '{raw}' is not a valid integer"),
            )
        })?;
        ints.push(parsed);
    }
    Ok(ints)
}

fn map_sentiment_word(vocab: &stanza_doc::vocab::Vocab, word: &str) -> usize {
    let idx = vocab.unit2id(word);
    if idx != UNK_ID {
        return idx;
    }
    if word.len() > 1 && word.ends_with('\'') {
        let trimmed = &word[..word.len() - 1];
        let idx2 = vocab.unit2id(trimmed);
        if idx2 != UNK_ID {
            return idx2;
        }
    }
    vocab.unit2id(&word.to_lowercase())
}

#[allow(clippy::too_many_arguments)]
fn build_char_channel(
    sentences: &[Vec<String>],
    max_phrase_len: usize,
    charlm: &CharLm,
    projection: Option<&Linear>,
    begin_paddings: &[usize],
    char_lowercase: bool,
    mode: ExecutionMode,
    device: &ComputeDevice,
) -> Result<Tensor> {
    let char_sents: Vec<Vec<String>> = if char_lowercase {
        sentences
            .iter()
            .map(|s| s.iter().map(|w| w.to_lowercase()).collect())
            .collect()
    } else {
        sentences.to_vec()
    };
    let mut reps = charlm.build_char_representation(&char_sents, ExecutionMode::Eval, None)?;
    if let Some(proj) = projection {
        let mut projected = Vec::with_capacity(reps.len());
        for rep in &reps {
            projected.push(proj.forward(rep, mode)?);
        }
        reps = projected;
    }
    let out_dim = reps
        .first()
        .map(|r| r.dims()[1])
        .unwrap_or(charlm.hidden_dim());
    pad_with_begin_offsets(&reps, max_phrase_len, begin_paddings, out_dim, device)
}

fn pad_with_begin_offsets(
    reps: &[Tensor],
    max_phrase_len: usize,
    begin_paddings: &[usize],
    feat_dim: usize,
    device: &ComputeDevice,
) -> Result<Tensor> {
    let dtype = reps
        .first()
        .map(Tensor::dtype)
        .unwrap_or(stanza_nn::DType::F32);
    let mut padded = Vec::with_capacity(reps.len());
    for (rep, &begin) in reps.iter().zip(begin_paddings.iter()) {
        let len = rep.dims()[0];
        let end_pad = max_phrase_len.saturating_sub(begin + len);
        let mut parts: Vec<Tensor> = Vec::new();
        if begin > 0 {
            parts.push(Tensor::zeros([begin, feat_dim], dtype, device)?);
        }
        if len > 0 {
            parts.push(rep.clone());
        }
        if end_pad > 0 {
            parts.push(Tensor::zeros([end_pad, feat_dim], dtype, device)?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        let row = if refs.len() == 1 {
            refs[0].clone()
        } else {
            Tensor::cat(&refs, 0)?
        };
        padded.push(row);
    }
    let refs: Vec<&Tensor> = padded.iter().collect();
    Tensor::stack(&refs, 0)
}

/// Applies `F.max_pool2d(out, (maxpool_width, out.shape[2])).squeeze(2)` onto `[B, C, T]`.
fn pool_conv_output(x: &Tensor, maxpool_width: usize) -> Result<Tensor> {
    let dims = x.dims();
    let (batch, channels, time_len) = (dims[0], dims[1], dims[2]);
    if maxpool_width == 1 {
        return x.max_dim(2);
    }
    let out_channels = channels / maxpool_width;
    let usable_channels = out_channels * maxpool_width;
    let trimmed = if usable_channels < channels {
        x.narrow(1, 0, usable_channels)?
    } else {
        x.clone()
    };
    let reshaped = trimmed.reshape([batch, out_channels, maxpool_width, time_len])?;
    reshaped.max_dim(3)?.max_dim(2)
}

fn clamp_embedding_row_norms(emb: &Embedding, max_norm: f64, device: &ComputeDevice) -> Result<()> {
    let dims = emb.weight().shape().dims().to_vec();
    let (rows, dim) = (dims[0], dims[1]);
    let mut vals = emb.weight().as_eval_tensor().to_vec_f32()?;
    for r in 0..rows {
        let row = &mut vals[r * dim..(r + 1) * dim];
        let norm_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt();
        if norm > max_norm && norm > 0.0 {
            let scale = (max_norm / norm) as f32;
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
    }
    let clamped = Tensor::from_slice_f32(&vals, [rows, dim], device)?;
    emb.weight().set(&clamped)
}

fn maybe_convert_conv2d_to_conv1d(
    key: &str,
    tensor: &Tensor,
    branches: &[ConvBranch],
) -> Result<Tensor> {
    if let Some(rest) = key.strip_prefix("conv_layers.")
        && let Some(idx_str) = rest.strip_suffix(".weight")
        && let Ok(idx) = idx_str.parse::<usize>()
        && let Some(ConvBranch::OneDim { .. }) = branches.get(idx)
        && tensor.dims().len() == 4
        && tensor.dims()[1] == 1
    {
        // PyTorch Conv2d [C_out, 1, kernel_h, D] -> Conv1d [C_out, D, kernel_h].
        return tensor.squeeze(1)?.transpose(1, 2)?.contiguous();
    }
    Ok(tensor.clone())
}

fn parse_filter_sizes(val: Option<&CheckpointValue>) -> Result<Vec<ConvFilterSpec>> {
    let Some(CheckpointValue::List(items)) = val else {
        return Ok(vec![
            ConvFilterSpec::OneDim(3),
            ConvFilterSpec::OneDim(4),
            ConvFilterSpec::OneDim(5),
        ]);
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            CheckpointValue::Int(k) if *k > 0 => out.push(ConvFilterSpec::OneDim(*k as usize)),
            CheckpointValue::List(pair) if pair.len() == 2 => {
                let (CheckpointValue::Int(h), CheckpointValue::Int(w)) = (&pair[0], &pair[1])
                else {
                    return Err(StanzaError::model(
                        "sentiment",
                        "2D filter_sizes tuple must contain two positive integers",
                    ));
                };
                if *h <= 0 || *w <= 0 {
                    return Err(StanzaError::model(
                        "sentiment",
                        "2D filter_sizes dimensions must be positive",
                    ));
                }
                out.push(ConvFilterSpec::TwoDim(*h as usize, *w as usize));
            }
            _ => {
                return Err(StanzaError::model(
                    "sentiment",
                    "filter_sizes entries must be positive ints or 2D [height, width] pairs",
                ));
            }
        }
    }
    Ok(out)
}

fn parse_filter_channels(val: Option<&CheckpointValue>, n_filters: usize) -> Result<Vec<usize>> {
    match val {
        None | Some(CheckpointValue::Null) => Ok(vec![1000; n_filters]),
        Some(CheckpointValue::Int(c)) if *c > 0 => Ok(vec![*c as usize; n_filters]),
        Some(CheckpointValue::List(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let CheckpointValue::Int(c) = item else {
                    return Err(StanzaError::model(
                        "sentiment",
                        "filter_channels list entries must be positive integers",
                    ));
                };
                if *c <= 0 {
                    return Err(StanzaError::model(
                        "sentiment",
                        "filter_channels entries must be positive",
                    ));
                }
                out.push(*c as usize);
            }
            Ok(out)
        }
        _ => Err(StanzaError::model(
            "sentiment",
            "filter_channels must be a positive integer or list of positive integers",
        )),
    }
}

fn parse_usize_list(val: Option<&CheckpointValue>, field: &str) -> Result<Vec<usize>> {
    match val {
        None | Some(CheckpointValue::Null) => Ok(Vec::new()),
        Some(CheckpointValue::List(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let CheckpointValue::Int(n) = item else {
                    return Err(StanzaError::model(
                        "sentiment",
                        format!("{field} entries must be integers"),
                    ));
                };
                if *n <= 0 {
                    return Err(StanzaError::model(
                        "sentiment",
                        format!("{field} entries must be positive"),
                    ));
                }
                out.push(*n as usize);
            }
            Ok(out)
        }
        _ => Err(StanzaError::model(
            "sentiment",
            format!("{field} must be a list of integers"),
        )),
    }
}

fn parse_labels_list(val: Option<&CheckpointValue>) -> Result<Vec<String>> {
    let Some(CheckpointValue::List(items)) = val else {
        return Err(StanzaError::model(
            "sentiment",
            "sentiment checkpoint metadata missing 'labels' list",
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            CheckpointValue::String(s) => out.push(s.clone()),
            CheckpointValue::Int(i) => out.push(i.to_string()),
            _ => {
                return Err(StanzaError::model(
                    "sentiment",
                    "sentiment 'labels' entries must be strings or integers",
                ));
            }
        }
    }
    Ok(out)
}

fn parse_optional_string_list(val: Option<&CheckpointValue>) -> Result<Option<Vec<String>>> {
    match val {
        None | Some(CheckpointValue::Null) => Ok(None),
        Some(CheckpointValue::List(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let CheckpointValue::String(s) = item else {
                    return Err(StanzaError::model(
                        "sentiment",
                        "extra_vocab entries must be strings",
                    ));
                };
                out.push(s.clone());
            }
            Ok(Some(out))
        }
        _ => Err(StanzaError::model(
            "sentiment",
            "extra_vocab must be a list of strings or null",
        )),
    }
}
