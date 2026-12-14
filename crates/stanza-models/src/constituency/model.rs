//! Transition-based neural constituency parser (`ConstituencyModel`, `ConstituencyEnsemble`,
//! `DQ-162`, `STOP-0` ruling 2).
//!
//! Mirrors `stanza/models/constituency/{base_model.py, lstm_model.py, lstm_tree_stack.py,
//! trainer.py, ensemble.py}` in pure Rust (`Send + Sync`, `#![deny(unsafe_code)]`) without
//! any Java CoreNLP or Protobuf (`stanza.server.parser_eval`) coupling (`rej:java-corenlp-bridge`).

// DD:DQ-162 — Implements transition-based ConstituencyModel, ConstituencyEnsemble logit voting, teacher-forcing forward_loss, and 3-format checkpoint round-trip.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus PyTorch ZIP and legacy sequential .pt checkpoints.
// DD:DQ-150 — Integrates FoundationCache shared Pretrain/CharLm/ContextualEmbedder and isolated PEFT 'bert_lora' adapters.
// DD:rej:java-corenlp-bridge — Replaces upstream stanza.server.parser_eval Protobuf classes with pure-Rust ParseResult and ScoredTree.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::Tree;
use stanza_doc::vocab::{PAD_ID, UNK_ID};
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    Activation, BiLstm, CharLm, Checkpoint, CheckpointFormat, CheckpointLoadOptions,
    CheckpointMetadata, CheckpointValue, ComputeDevice, ContextualEmbedder, DType,
    DeterministicRng, Dropout, Embedding, ExecutionMode, InitStrategy, Linear, LoraAdapter,
    LstmConfig, LstmState, Param, ParamScope, ParamStore, Pretrain, Tensor, save_checkpoint,
};

use crate::bridge::{infer_lora_config, load_lora_adapter_from_path};
use crate::common::{
    ConfigReader, cross_entropy_with_ignore, load_model_bundle, new_param_store,
    usize_slice_to_u32_tensor,
};
use crate::constituency::transition::{
    DEFAULT_UNARY_LIMIT, ParserState, StackItem, Transition, TransitionScheme,
    build_transition_sequence, collect_open_nodes, wrap_labels,
};

// DD:DQ-263 — Marks ScoredTree #[non_exhaustive] for SemVer-safe v1.0.0 output evolution.
/// Pure-Rust replacement for upstream `stanza.server.parser_eval.ScoredTree`
/// (`rej:java-corenlp-bridge`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ScoredTree {
    /// Predicted constituency parse tree.
    pub tree: Tree,
    /// Cumulative transition score summed across decoding steps.
    pub score: f64,
}

// DD:DQ-263 — Marks ParseResult #[non_exhaustive] for SemVer-safe v1.0.0 output evolution.
/// Pure-Rust replacement for upstream `stanza.server.parser_eval.ParseResult`
/// (`rej:java-corenlp-bridge`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ParseResult {
    /// Optional gold tree supplied during teacher-forcing analysis.
    pub gold_tree: Option<Tree>,
    /// Ranked list of predicted [`ScoredTree`] hypotheses (length 1 for greedy decoding).
    pub predictions: Vec<ScoredTree>,
}

/// Sentence boundary sentinel vector configuration (`lstm_model.py::SentenceBoundary`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum SentenceBoundary {
    /// No learned boundary vectors.
    None,
    /// Learned start/end vectors for the word encoder only.
    Words,
    /// Learned start/end vectors for the word encoder and both tree stacks (upstream default).
    #[default]
    Everything,
}

impl SentenceBoundary {
    /// Returns the canonical uppercase upstream enum name.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Words => "WORDS",
            Self::Everything => "EVERYTHING",
        }
    }

    /// Parses an upstream `sentence_boundary_vectors` string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "NONE" => Ok(Self::None),
            "WORDS" => Ok(Self::Words),
            "EVERYTHING" => Ok(Self::Everything),
            other => Err(StanzaError::model(
                "constituency",
                format!("unsupported SentenceBoundary '{other}'"),
            )),
        }
    }
}

/// History stack encoder family (`lstm_model.py::StackHistory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum StackHistory {
    /// Multi-layer unidirectional `LSTMTreeStack` (upstream default).
    #[default]
    Lstm,
    /// Experimental `TransformerTreeStack` (explicitly rejected with `E406` per `STOP-0` ruling 2).
    Attn,
}

impl StackHistory {
    /// Returns the canonical uppercase upstream enum name.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Lstm => "LSTM",
            Self::Attn => "ATTN",
        }
    }

    /// Parses an upstream `StackHistory` string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "LSTM" => Ok(Self::Lstm),
            "ATTN" => Ok(Self::Attn),
            other => Err(StanzaError::model(
                "constituency",
                format!("unsupported StackHistory '{other}'"),
            )),
        }
    }
}

/// Strategy for composing child constituent vectors into a parent constituent vector
/// (`lstm_model.py::ConstituencyComposition`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum ConstituencyComposition {
    /// Bidirectional LSTM over `[open_emb, c_0, ..., c_{k-1}, open_emb]` + `reduce_linear`.
    BiLstm,
    /// Elementwise max across children + `reduce_linear` (upstream default).
    #[default]
    Max,
    /// Unidirectional Tree-LSTM over max-pooled children `(h, c)` with open-label input.
    TreeLstm,
    /// Bidirectional LSTM + elementwise max over content steps + split `reduce_forward`/`reduce_backward`.
    BiLstmMax,
    /// Experimental bigram composition (rejected with `E406` per `STOP-0` ruling 2).
    Bigram,
    /// Experimental multi-head attention composition (rejected with `E406` per `STOP-0` ruling 2).
    Attn,
    /// Tree-LSTM with tag-conditioned initial cell embedding `constituent_reduce_embedding`.
    TreeLstmCx,
    /// Per-open-label untied affine parameters `reduce_linear_weight` / `reduce_linear_bias`.
    UntiedMax,
    /// Experimental key-attention composition (rejected with `E406` per `STOP-0` ruling 2).
    Key,
    /// Experimental per-label key-attention composition (rejected with `E406` per `STOP-0` ruling 2).
    UntiedKey,
}

impl ConstituencyComposition {
    /// Returns the canonical uppercase upstream enum name.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::BiLstm => "BILSTM",
            Self::Max => "MAX",
            Self::TreeLstm => "TREE_LSTM",
            Self::BiLstmMax => "BILSTM_MAX",
            Self::Bigram => "BIGRAM",
            Self::Attn => "ATTN",
            Self::TreeLstmCx => "TREE_LSTM_CX",
            Self::UntiedMax => "UNTIED_MAX",
            Self::Key => "KEY",
            Self::UntiedKey => "UNTIED_KEY",
        }
    }

    /// Parses an upstream `constituency_composition` string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "BILSTM" => Ok(Self::BiLstm),
            "MAX" => Ok(Self::Max),
            "TREE_LSTM" => Ok(Self::TreeLstm),
            "BILSTM_MAX" => Ok(Self::BiLstmMax),
            "BIGRAM" => Ok(Self::Bigram),
            "ATTN" => Ok(Self::Attn),
            "TREE_LSTM_CX" => Ok(Self::TreeLstmCx),
            "UNTIED_MAX" => Ok(Self::UntiedMax),
            "KEY" => Ok(Self::Key),
            "UNTIED_KEY" => Ok(Self::UntiedKey),
            other => Err(StanzaError::model(
                "constituency",
                format!("unsupported ConstituencyComposition '{other}'"),
            )),
        }
    }

    /// Returns `true` if this composition uses Tree-LSTM cell states (`TreeLstm` / `TreeLstmCx`).
    pub const fn is_tree_lstm(&self) -> bool {
        matches!(self, Self::TreeLstm | Self::TreeLstmCx)
    }
}

/// Hyperparameter configuration for [`ConstituencyModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConstituencyConfig {
    /// Transition ordering scheme (upstream default `TransitionScheme::InOrder`).
    pub transition_scheme: TransitionScheme,
    /// Sentence boundary sentinel vector policy (upstream default `Everything`).
    pub sentence_boundary_vectors: SentenceBoundary,
    /// Constituent composition strategy (upstream default `Max`).
    pub constituency_composition: ConstituencyComposition,
    /// Transition stack history encoder (must be `Lstm`; `Attn` rejected with `E406`).
    pub transition_stack: StackHistory,
    /// Constituent stack history encoder (must be `Lstm`; `Attn` rejected with `E406`).
    pub constituent_stack: StackHistory,
    /// Word BiLSTM and constituent stack hidden dimension (upstream default `512`).
    pub hidden_size: usize,
    /// Transition embedding dimension (upstream default `20`).
    pub transition_embedding_dim: usize,
    /// Transition stack hidden dimension (upstream default `20`).
    pub transition_hidden_size: usize,
    /// POS tag embedding dimension (`0` disables tag embeddings; upstream default `20`).
    pub tag_embedding_dim: usize,
    /// Fine-tuned delta word embedding dimension (upstream default `100`).
    pub delta_embedding_dim: usize,
    /// Number of stacked LSTM layers for word/stack/reduce LSTMs (upstream default `2`).
    pub num_lstm_layers: usize,
    /// Number of Tree-LSTM layers (`1` unless `TreeLstm`/`TreeLstmCx`).
    pub num_tree_lstm_layers: usize,
    /// Number of linear layers in `output_layers` MLP (upstream default `2`).
    pub num_output_layers: usize,
    /// Optional condensed widths for intermediate `output_layers` (length `num_output_layers - 1`).
    pub output_layer_sizes: Option<Vec<usize>>,
    /// Dropout applied to concatenated word encoder inputs (upstream default `0.2`).
    pub word_dropout: f64,
    /// Dropout applied before each output MLP layer (upstream default `0.2`).
    pub predict_dropout: f64,
    /// Dropout applied to LSTM stack / reduce inputs (upstream default `0.2`).
    pub lstm_input_dropout: f64,
    /// Inter-layer LSTM dropout (upstream default `0.0`).
    pub lstm_layer_dropout: f64,
    /// Nonlinearity name (`"relu"`, `"gelu"`, `"tanh"`, `"leaky_relu"`, `"silu"`).
    pub nonlinearity: String,
    /// Whether `dummy_embedding` shares weights with `constituent_open_embedding` (default `true`).
    pub combined_dummy_embedding: bool,
    /// Whether transition sequences operate on reversed sentences (default `false`).
    pub reversed: bool,
    /// Maximum consecutive unary depth permitted during decoding (default `4`).
    pub unary_limit: usize,
    /// Retagger package identifier if retagging was applied (`None` implies UPOS).
    pub retag_package: Option<String>,
    /// Tag column selected when `retag_package` is set (`"xpos"` or `"upos"`, default `"xpos"`).
    pub retag_method: String,
    /// Default sentence batch size at inference time (upstream default `50`).
    pub eval_batch_size: usize,
    /// Optional contextual Transformer backbone identifier / local directory.
    pub bert_model: Option<String>,
    /// Optional number of Transformer hidden layers mixed by `bert_layer_mix`.
    pub bert_hidden_layers: Option<usize>,
    /// Whether PEFT `'bert_lora'` adapter weights are attached.
    pub use_peft: bool,
    /// Experimental partitioned transformer layers (`> 0` rejected with `E406`).
    pub pattn_num_layers: usize,
    /// Experimental partitioned transformer heads.
    pub pattn_num_heads: usize,
    /// Experimental label attention projection width (`> 0` with pattn rejected with `E406`).
    pub lattn_d_proj: usize,
    /// Experimental label attention head count.
    pub lattn_d_l: usize,
    /// Experimental label attention flag.
    pub use_lattn: bool,
    /// Experimental relative attention flag (`true` rejected with `E406`).
    pub use_rattn: bool,
    /// Experimental Maxout output-layer width (`> 0` rejected with `E406`).
    pub maxout_k: Option<usize>,
}

impl Default for ConstituencyConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstituencyConfig {
    /// Creates a [`ConstituencyConfig`] populated with upstream Stanza `v1.15.1` defaults.
    pub fn new() -> Self {
        Self {
            transition_scheme: TransitionScheme::InOrder,
            sentence_boundary_vectors: SentenceBoundary::Everything,
            constituency_composition: ConstituencyComposition::Max,
            transition_stack: StackHistory::Lstm,
            constituent_stack: StackHistory::Lstm,
            hidden_size: 512,
            transition_embedding_dim: 20,
            transition_hidden_size: 20,
            tag_embedding_dim: 20,
            delta_embedding_dim: 100,
            num_lstm_layers: 2,
            num_tree_lstm_layers: 1,
            num_output_layers: 2,
            output_layer_sizes: None,
            word_dropout: 0.2,
            predict_dropout: 0.2,
            lstm_input_dropout: 0.2,
            lstm_layer_dropout: 0.0,
            nonlinearity: "relu".to_string(),
            combined_dummy_embedding: true,
            reversed: false,
            unary_limit: DEFAULT_UNARY_LIMIT,
            retag_package: None,
            retag_method: "xpos".to_string(),
            eval_batch_size: 50,
            bert_model: None,
            bert_hidden_layers: None,
            use_peft: false,
            pattn_num_layers: 0,
            pattn_num_heads: 0,
            lattn_d_proj: 0,
            lattn_d_l: 0,
            use_lattn: false,
            use_rattn: false,
            maxout_k: None,
        }
    }

    /// Returns `true` when the parser expects language-specific `xpos` tags rather than `upos`.
    pub fn uses_xpos(&self) -> bool {
        self.retag_package.is_some() && self.retag_method.eq_ignore_ascii_case("xpos")
    }

    /// Resolves `self.nonlinearity` into a layer-5 [`Activation`].
    pub fn activation(&self) -> Result<Activation> {
        match self.nonlinearity.trim().to_ascii_lowercase().as_str() {
            "relu" => Ok(Activation::Relu),
            "gelu" => Ok(Activation::Gelu),
            "tanh" => Ok(Activation::Tanh),
            "silu" => Ok(Activation::Silu),
            "leaky_relu" => Ok(Activation::LeakyRelu {
                negative_slope: 0.01,
            }),
            other => Err(StanzaError::model(
                "constituency",
                format!("unsupported constituency nonlinearity '{other}'"),
            )),
        }
    }

    /// Validates configuration invariants and explicitly rejects unsupported experimental
    /// variants (`STOP-0` ruling 2) with [`StanzaError::Model`] (`E406`).
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.transition_embedding_dim == 0
            || self.transition_hidden_size == 0
            || self.delta_embedding_dim == 0
            || self.num_lstm_layers == 0
            || self.num_tree_lstm_layers == 0
            || self.num_output_layers == 0
        {
            return Err(StanzaError::model(
                "constituency",
                "ConstituencyConfig requires positive hidden, embedding, LSTM, and output layer sizes",
            ));
        }
        if !self.constituency_composition.is_tree_lstm() && self.num_tree_lstm_layers != 1 {
            return Err(StanzaError::model(
                "constituency",
                format!(
                    "num_tree_lstm_layers must be 1 for {}, got {}",
                    self.constituency_composition.as_str(),
                    self.num_tree_lstm_layers
                ),
            ));
        }
        if matches!(
            self.constituency_composition,
            ConstituencyComposition::Bigram
                | ConstituencyComposition::Attn
                | ConstituencyComposition::Key
                | ConstituencyComposition::UntiedKey
        ) {
            return Err(StanzaError::model(
                "constituency",
                format!(
                    "experimental ConstituencyComposition '{}' is not supported",
                    self.constituency_composition.as_str()
                ),
            ));
        }
        if self.transition_stack == StackHistory::Attn
            || self.constituent_stack == StackHistory::Attn
        {
            return Err(StanzaError::model(
                "constituency",
                "experimental StackHistory::Attn (TransformerTreeStack) is not supported",
            ));
        }
        if self.pattn_num_layers > 0 && self.pattn_num_heads > 0 {
            return Err(StanzaError::model(
                "constituency",
                "experimental PartitionedTransformerModule (pattn) is not supported",
            ));
        }
        if self.use_lattn
            && self.lattn_d_proj > 0
            && self.lattn_d_l > 0
            && self.pattn_num_layers > 0
        {
            return Err(StanzaError::model(
                "constituency",
                "experimental LabelAttentionModule (lattn) is not supported",
            ));
        }
        if self.use_rattn {
            return Err(StanzaError::model(
                "constituency",
                "experimental RelativeAttention (use_rattn) is not supported",
            ));
        }
        if let Some(k) = self.maxout_k
            && k > 0
        {
            return Err(StanzaError::model(
                "constituency",
                "experimental MaxoutLinear (maxout_k > 0) is not supported",
            ));
        }
        if let Some(ref sizes) = self.output_layer_sizes
            && sizes.len() != self.num_output_layers - 1
        {
            return Err(StanzaError::model(
                "constituency",
                format!(
                    "output_layer_sizes length {} does not match num_output_layers - 1 ({})",
                    sizes.len(),
                    self.num_output_layers - 1
                ),
            ));
        }
        for (name, p) in [
            ("word_dropout", self.word_dropout),
            ("predict_dropout", self.predict_dropout),
            ("lstm_input_dropout", self.lstm_input_dropout),
            ("lstm_layer_dropout", self.lstm_layer_dropout),
        ] {
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(StanzaError::model(
                    "constituency",
                    format!("{name} must be in [0.0, 1.0), got {p}"),
                ));
            }
        }
        let _activation = self.activation()?;
        Ok(())
    }

    pub(crate) fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut m = BTreeMap::new();
        m.insert(
            "transition_scheme".to_string(),
            CheckpointValue::String(self.transition_scheme.as_str().to_string()),
        );
        m.insert(
            "sentence_boundary_vectors".to_string(),
            CheckpointValue::String(self.sentence_boundary_vectors.as_str().to_string()),
        );
        m.insert(
            "constituency_composition".to_string(),
            CheckpointValue::String(self.constituency_composition.as_str().to_string()),
        );
        m.insert(
            "transition_stack".to_string(),
            CheckpointValue::String(self.transition_stack.as_str().to_string()),
        );
        m.insert(
            "constituent_stack".to_string(),
            CheckpointValue::String(self.constituent_stack.as_str().to_string()),
        );
        m.insert(
            "hidden_size".to_string(),
            CheckpointValue::Int(self.hidden_size as i64),
        );
        m.insert(
            "transition_embedding_dim".to_string(),
            CheckpointValue::Int(self.transition_embedding_dim as i64),
        );
        m.insert(
            "transition_hidden_size".to_string(),
            CheckpointValue::Int(self.transition_hidden_size as i64),
        );
        m.insert(
            "tag_embedding_dim".to_string(),
            CheckpointValue::Int(self.tag_embedding_dim as i64),
        );
        m.insert(
            "delta_embedding_dim".to_string(),
            CheckpointValue::Int(self.delta_embedding_dim as i64),
        );
        m.insert(
            "num_lstm_layers".to_string(),
            CheckpointValue::Int(self.num_lstm_layers as i64),
        );
        m.insert(
            "num_tree_lstm_layers".to_string(),
            CheckpointValue::Int(self.num_tree_lstm_layers as i64),
        );
        m.insert(
            "num_output_layers".to_string(),
            CheckpointValue::Int(self.num_output_layers as i64),
        );
        if let Some(ref sizes) = self.output_layer_sizes {
            m.insert(
                "output_layer_sizes".to_string(),
                CheckpointValue::List(
                    sizes
                        .iter()
                        .map(|&s| CheckpointValue::Int(s as i64))
                        .collect(),
                ),
            );
        }
        m.insert(
            "word_dropout".to_string(),
            CheckpointValue::Float(self.word_dropout),
        );
        m.insert(
            "predict_dropout".to_string(),
            CheckpointValue::Float(self.predict_dropout),
        );
        m.insert(
            "lstm_input_dropout".to_string(),
            CheckpointValue::Float(self.lstm_input_dropout),
        );
        m.insert(
            "lstm_layer_dropout".to_string(),
            CheckpointValue::Float(self.lstm_layer_dropout),
        );
        m.insert(
            "nonlinearity".to_string(),
            CheckpointValue::String(self.nonlinearity.clone()),
        );
        m.insert(
            "combined_dummy_embedding".to_string(),
            CheckpointValue::Bool(self.combined_dummy_embedding),
        );
        m.insert("reversed".to_string(), CheckpointValue::Bool(self.reversed));
        m.insert(
            "unary_limit".to_string(),
            CheckpointValue::Int(self.unary_limit as i64),
        );
        if let Some(ref pkg) = self.retag_package {
            m.insert(
                "retag_package".to_string(),
                CheckpointValue::String(pkg.clone()),
            );
        }
        m.insert(
            "retag_method".to_string(),
            CheckpointValue::String(self.retag_method.clone()),
        );
        m.insert(
            "eval_batch_size".to_string(),
            CheckpointValue::Int(self.eval_batch_size as i64),
        );
        if let Some(ref bm) = self.bert_model {
            m.insert(
                "bert_model".to_string(),
                CheckpointValue::String(bm.clone()),
            );
        }
        if let Some(hl) = self.bert_hidden_layers {
            m.insert(
                "bert_hidden_layers".to_string(),
                CheckpointValue::Int(hl as i64),
            );
        }
        m.insert("use_peft".to_string(), CheckpointValue::Bool(self.use_peft));
        m.insert(
            "pattn_num_layers".to_string(),
            CheckpointValue::Int(self.pattn_num_layers as i64),
        );
        m.insert(
            "pattn_num_heads".to_string(),
            CheckpointValue::Int(self.pattn_num_heads as i64),
        );
        m.insert(
            "lattn_d_proj".to_string(),
            CheckpointValue::Int(self.lattn_d_proj as i64),
        );
        m.insert(
            "lattn_d_l".to_string(),
            CheckpointValue::Int(self.lattn_d_l as i64),
        );
        m.insert(
            "use_lattn".to_string(),
            CheckpointValue::Bool(self.use_lattn),
        );
        m.insert(
            "use_rattn".to_string(),
            CheckpointValue::Bool(self.use_rattn),
        );
        if let Some(k) = self.maxout_k {
            m.insert("maxout_k".to_string(), CheckpointValue::Int(k as i64));
        }
        m
    }

    pub(crate) fn from_checkpoint_map(
        map: &BTreeMap<String, CheckpointValue>,
        unary_limit_override: Option<usize>,
    ) -> Result<Self> {
        let reader = ConfigReader::new("constituency", map);
        let mut cfg = Self::new();
        if let Some(s) = reader.optional_str("transition_scheme")? {
            cfg.transition_scheme = TransitionScheme::parse(s)?;
        }
        if let Some(s) = reader.optional_str("sentence_boundary_vectors")? {
            cfg.sentence_boundary_vectors = SentenceBoundary::parse(s)?;
        }
        if let Some(s) = reader.optional_str("constituency_composition")? {
            cfg.constituency_composition = ConstituencyComposition::parse(s)?;
        }
        if let Some(s) = reader.optional_str("transition_stack")? {
            cfg.transition_stack = StackHistory::parse(s)?;
        }
        if let Some(s) = reader.optional_str("constituent_stack")? {
            cfg.constituent_stack = StackHistory::parse(s)?;
        }
        cfg.hidden_size = reader.usize_or("hidden_size", cfg.hidden_size)?;
        cfg.transition_embedding_dim =
            reader.usize_or("transition_embedding_dim", cfg.transition_embedding_dim)?;
        cfg.transition_hidden_size =
            reader.usize_or("transition_hidden_size", cfg.transition_hidden_size)?;
        cfg.tag_embedding_dim = reader.usize_or("tag_embedding_dim", cfg.tag_embedding_dim)?;
        cfg.delta_embedding_dim =
            reader.usize_or("delta_embedding_dim", cfg.delta_embedding_dim)?;
        cfg.num_lstm_layers = reader.usize_or("num_lstm_layers", cfg.num_lstm_layers)?;
        let default_tree_layers = if cfg.constituency_composition.is_tree_lstm() {
            2
        } else {
            1
        };
        cfg.num_tree_lstm_layers = reader.usize_or("num_tree_lstm_layers", default_tree_layers)?;
        cfg.num_output_layers = reader.usize_or("num_output_layers", cfg.num_output_layers)?;
        if let Some(CheckpointValue::List(items)) = reader.get_raw("output_layer_sizes") {
            let mut sizes = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    CheckpointValue::Int(v) if *v > 0 => sizes.push(*v as usize),
                    _ => {
                        return Err(StanzaError::model(
                            "constituency",
                            "output_layer_sizes entries must be positive integers",
                        ));
                    }
                }
            }
            cfg.output_layer_sizes = Some(sizes);
        }
        cfg.word_dropout = reader.f64_or("word_dropout", cfg.word_dropout)?;
        cfg.predict_dropout = reader.f64_or("predict_dropout", cfg.predict_dropout)?;
        cfg.lstm_input_dropout = reader.f64_or("lstm_input_dropout", cfg.lstm_input_dropout)?;
        cfg.lstm_layer_dropout = reader.f64_or("lstm_layer_dropout", cfg.lstm_layer_dropout)?;
        cfg.nonlinearity = reader
            .str_or("nonlinearity", &cfg.nonlinearity)?
            .to_string();
        cfg.combined_dummy_embedding =
            reader.bool_or("combined_dummy_embedding", cfg.combined_dummy_embedding)?;
        cfg.reversed = reader.bool_or("reversed", cfg.reversed)?;
        cfg.unary_limit = unary_limit_override
            .or(reader.optional_usize("unary_limit")?)
            .unwrap_or(cfg.unary_limit);
        cfg.retag_package = reader.optional_str("retag_package")?.map(ToOwned::to_owned);
        cfg.retag_method = reader
            .str_or("retag_method", &cfg.retag_method)?
            .to_string();
        cfg.eval_batch_size = reader.usize_or("eval_batch_size", cfg.eval_batch_size)?;
        cfg.bert_model = reader.optional_str("bert_model")?.map(ToOwned::to_owned);
        cfg.bert_hidden_layers = reader.optional_usize("bert_hidden_layers")?;
        cfg.use_peft = reader.bool_or("use_peft", false)?;
        cfg.pattn_num_layers = reader.usize_or("pattn_num_layers", 0)?;
        cfg.pattn_num_heads = reader.usize_or("pattn_num_heads", 0)?;
        cfg.lattn_d_proj = reader.usize_or("lattn_d_proj", 0)?;
        cfg.lattn_d_l = reader.usize_or("lattn_d_l", 0)?;
        cfg.use_lattn = reader.bool_or("use_lattn", false)?;
        cfg.use_rattn = reader.bool_or("use_rattn", false)?;
        cfg.maxout_k = reader.optional_usize("maxout_k")?;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Persistent tree-stack node storing hidden/cell state `[num_layers, H]` and last-layer
/// output `[H]` along with a payload value.
#[derive(Debug, Clone)]
pub(crate) struct StackNode<T> {
    pub(crate) value: T,
    pub(crate) hx: Tensor,
    pub(crate) cx: Tensor,
    pub(crate) output: Tensor,
    pub(crate) parent: Option<Arc<StackNode<T>>>,
}

fn param_for_mode(param: &Param, mode: ExecutionMode) -> Tensor {
    match mode {
        ExecutionMode::Train => param.as_tensor(),
        ExecutionMode::Eval => param.as_eval_tensor(),
    }
}

/// Pure-Rust `LSTMTreeStack` mirroring `stanza/models/constituency/lstm_tree_stack.py`.
#[derive(Debug, Clone)]
struct LstmTreeStack {
    hidden_size: usize,
    num_layers: usize,
    uses_boundary_vector: bool,
    start_embedding: Option<Param>,
    lstm: BiLstm,
    input_dropout: Dropout,
    device: ComputeDevice,
}

impl LstmTreeStack {
    #[allow(clippy::too_many_arguments)]
    fn new(
        scope: &ParamScope,
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        dropout: f64,
        uses_boundary_vector: bool,
        input_dropout: Dropout,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let start_embedding = if uses_boundary_vector {
            let p = scope.get_or_init(
                "start_embedding",
                [input_size],
                DType::F32,
                true,
                |shape, dt, dev| {
                    InitStrategy::Normal {
                        mean: 0.0,
                        std: 0.2,
                    }
                    .initialize_tensor(shape, dt, dev, rng)
                },
            )?;
            Some(p)
        } else {
            None
        };
        let lstm_cfg = LstmConfig::new(input_size, hidden_size)
            .with_num_layers(num_layers)
            .with_bidirectional(false)
            .with_batch_first(false)
            .with_dropout(if num_layers > 1 { dropout } else { 0.0 });
        let lstm = BiLstm::new(&scope.push("lstm"), lstm_cfg, rng)?;
        Ok(Self {
            hidden_size,
            num_layers,
            uses_boundary_vector,
            start_embedding,
            lstm,
            input_dropout,
            device,
        })
    }

    fn initial_state<T>(&self, value: T, mode: ExecutionMode) -> Result<Arc<StackNode<T>>> {
        if self.uses_boundary_vector
            && let Some(ref start) = self.start_embedding
        {
            let start_vec = param_for_mode(start, mode).unsqueeze(0)?.unsqueeze(0)?;
            let (out, state) = self.lstm.forward(&start_vec, None, mode, None)?;
            let output = out
                .narrow(0, 0, 1)?
                .squeeze(0)?
                .narrow(0, 0, 1)?
                .squeeze(0)?;
            let hx = state.h.squeeze(1)?;
            let cx = state.c.squeeze(1)?;
            return Ok(Arc::new(StackNode {
                value,
                hx,
                cx,
                output,
                parent: None,
            }));
        }
        let hx = Tensor::zeros(
            [self.num_layers, self.hidden_size],
            DType::F32,
            &self.device,
        )?;
        let cx = Tensor::zeros(
            [self.num_layers, self.hidden_size],
            DType::F32,
            &self.device,
        )?;
        let output = Tensor::zeros([self.hidden_size], DType::F32, &self.device)?;
        Ok(Arc::new(StackNode {
            value,
            hx,
            cx,
            output,
            parent: None,
        }))
    }

    fn push_states<T>(
        &self,
        stacks: &[Arc<StackNode<T>>],
        values: Vec<T>,
        inputs: &Tensor, // [1, B, input_size]
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<Arc<StackNode<T>>>> {
        let b = stacks.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let mut rng_opt = rng;
        let dropped = self
            .input_dropout
            .forward(inputs, mode, rng_opt.as_deref_mut())?;
        let hx_refs: Vec<&Tensor> = stacks.iter().map(|s| &s.hx).collect();
        let cx_refs: Vec<&Tensor> = stacks.iter().map(|s| &s.cx).collect();
        let hx = Tensor::stack(&hx_refs, 1)?; // [L, B, H]
        let cx = Tensor::stack(&cx_refs, 1)?; // [L, B, H]
        let init_state = LstmState::new(hx, cx)?;
        let (out, next_state) = self
            .lstm
            .forward(&dropped, Some(&init_state), mode, rng_opt)?;
        let last_layer = out.narrow(0, 0, 1)?.squeeze(0)?; // [B, H]

        let mut next_stacks = Vec::with_capacity(b);
        for (i, (stack, value)) in stacks.iter().zip(values).enumerate() {
            let h_i = next_state.h.narrow(1, i, 1)?.squeeze(1)?;
            let c_i = next_state.c.narrow(1, i, 1)?.squeeze(1)?;
            let out_i = last_layer.narrow(0, i, 1)?.squeeze(0)?;
            next_stacks.push(Arc::new(StackNode {
                value,
                hx: h_i,
                cx: c_i,
                output: out_i,
                parent: Some(Arc::clone(stack)),
            }));
        }
        Ok(next_stacks)
    }
}

/// Constituent composition parameters registered under canonical upstream keys.
#[derive(Debug, Clone)]
enum CompositionModule {
    Max {
        reduce_linear: Linear,
    },
    UntiedMax {
        weight: Param, // [C, H, H]
        bias: Param,   // [C, H]
    },
    BiLstm {
        reduce_lstm: BiLstm,
        reduce_linear: Linear,
    },
    BiLstmMax {
        reduce_lstm: BiLstm,
        reduce_forward: Linear,
        reduce_backward: Linear,
    },
    TreeLstm {
        reduce_lstm: BiLstm,
    },
    TreeLstmCx {
        reduce_embedding: Embedding,
        reduce_lstm: BiLstm,
    },
}

/// Constituent item stored on the neural constituent stack (`lstm_model.py::Constituent`).
#[derive(Debug, Clone)]
pub(crate) struct NeuralConstituent {
    pub(crate) item: StackItem,
    pub(crate) tree_hx: Tensor, // [L_tree, H]
    pub(crate) tree_cx: Option<Tensor>,
}

/// Internal per-sentence neural parsing state pairing [`ParserState`] with differentiable
/// word, transition, and constituent representations.
#[derive(Debug, Clone)]
pub(crate) struct NeuralParseState {
    pub(crate) parser: ParserState,
    /// `[sentence_length + 2]` word vectors (sentinel start at index 0, words at `1..=N`, sentinel end at `N + 1`).
    pub(crate) word_queue_hx: Vec<Tensor>,
    pub(crate) transition_stack: Arc<StackNode<Option<Transition>>>,
    pub(crate) constituent_stack: Arc<StackNode<Option<NeuralConstituent>>>,
    pub(crate) score: f64,
    pub(crate) closed_constituents: Vec<NeuralConstituent>,
}

impl NeuralParseState {
    fn current_word_hx(&self) -> &Tensor {
        // +1 skips the leading sentinel at index 0; when word_position == N, points at end sentinel N + 1.
        &self.word_queue_hx[self.parser.word_position() + 1]
    }
}

/// Output captured by [`ConstituencyModel::analyze_trees`] for [`super::TreeEmbedding`].
#[derive(Debug, Clone)]
pub(crate) struct AnalyzedTreeState {
    pub(crate) word_queue_hx: Vec<Tensor>,
    pub(crate) word_position: usize,
    pub(crate) transition_output: Tensor,
    pub(crate) constituent_output: Tensor,
    pub(crate) closed_constituents: Vec<Tensor>, // each [L_tree, H]
}

/// Transition-based neural constituency parser (`ConstituencyModel`, `Send + Sync`, `DQ-162`).
///
/// Unifies single-model inference (`parse_sentences`), teacher-forcing training
/// (`forward_loss` + `Tensor::backward()`), tree representation extraction for
/// [`super::TreeEmbedding`], and 3-format checkpoint persistence inside a single structure.
pub struct ConstituencyModel {
    config: ConstituencyConfig,
    store: ParamStore,
    device: ComputeDevice,
    pretrain: Arc<Pretrain>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    #[allow(dead_code)]
    bert_layer_mix: Option<Linear>,
    lora_adapter: Option<LoraAdapter>,
    transitions: Vec<Transition>,
    transition_map: BTreeMap<Transition, usize>,
    constituents: Vec<String>,
    tags: Vec<String>,
    tag_map: BTreeMap<String, usize>,
    delta_words: Vec<String>,
    delta_word_map: BTreeMap<String, usize>,
    rare_words: BTreeSet<String>,
    root_labels: Vec<String>,
    constituent_opens: Vec<Vec<String>>,
    constituent_open_map: BTreeMap<Vec<String>, usize>,
    delta_embedding: Embedding,
    tag_embedding: Option<Embedding>,
    word_start_embedding: Option<Param>,
    word_end_embedding: Option<Param>,
    word_dropout: Dropout,
    predict_dropout: Dropout,
    lstm_input_dropout: Dropout,
    word_lstm: BiLstm,
    word_to_constituent: Linear,
    transition_embedding: Embedding,
    transition_stack: LstmTreeStack,
    constituent_open_embedding: Embedding,
    dummy_embedding: Option<Embedding>,
    constituent_stack: LstmTreeStack,
    composition: CompositionModule,
    nonlinearity: Activation,
    output_layers: Vec<Linear>,
}

/// Vocabulary and label-set specification required to initialize a [`ConstituencyModel`].
#[derive(Debug, Clone)]
pub struct ConstituencyVocabs {
    /// Sorted unique transition vocabulary.
    pub transitions: Vec<Transition>,
    /// Sorted unique internal constituent labels.
    pub constituents: Vec<String>,
    /// Sorted unique POS tags.
    pub tags: Vec<String>,
    /// Sorted unique fine-tuned delta words.
    pub delta_words: Vec<String>,
    /// Rare words eligible for training-time UNK replacement.
    pub rare_words: BTreeSet<String>,
    /// Root constituent labels (typically `["ROOT"]`).
    pub root_labels: Vec<String>,
    /// Sorted unique open-node label chains.
    pub constituent_opens: Vec<Vec<String>>,
}

impl ConstituencyVocabs {
    /// Derives [`ConstituencyVocabs`] directly from a slice of gold training [`Tree`]s.
    pub fn from_trees(trees: &[Tree], scheme: TransitionScheme, reversed: bool) -> Result<Self> {
        if trees.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "cannot build ConstituencyVocabs from an empty tree slice",
            ));
        }
        let mut trans_set = BTreeSet::new();
        let mut const_set = BTreeSet::new();
        let mut tag_set = BTreeSet::new();
        let mut word_set = BTreeSet::new();
        let mut root_set = BTreeSet::new();

        for tree in trees {
            root_set.insert(tree.label().to_string());
            for t in build_transition_sequence(tree, scheme, reversed)? {
                trans_set.insert(t);
            }
            tree.visit_preorder(|node| {
                if node.is_leaf() {
                    word_set.insert(node.label().to_string());
                } else if node.is_preterminal() {
                    tag_set.insert(node.label().to_string());
                } else {
                    const_set.insert(node.label().to_string());
                }
            });
        }
        let mut open_set: BTreeSet<Vec<String>> =
            collect_open_nodes(trees, scheme).into_iter().collect();
        for t in &trans_set {
            if let Some(labels) = t.labels() {
                open_set.insert(labels.to_vec());
            }
        }
        Ok(Self {
            transitions: trans_set.into_iter().collect(),
            constituents: const_set.into_iter().collect(),
            tags: tag_set.into_iter().collect(),
            delta_words: word_set.into_iter().collect(),
            rare_words: BTreeSet::new(),
            root_labels: root_set.into_iter().collect(),
            constituent_opens: open_set.into_iter().collect(),
        })
    }
}

impl ConstituencyModel {
    /// Constructs a freshly initialized [`ConstituencyModel`] with a dedicated [`ParamStore`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: ConstituencyConfig,
        vocabs: ConstituencyVocabs,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let store = new_param_store(&device);
        Self::new_in_scope(
            &store.scope(""),
            store,
            config,
            vocabs,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            device,
            rng,
        )
    }

    /// Constructs a [`ConstituencyModel`] registering all parameters under `scope`
    /// (used both for standalone models and embedded inside [`super::TreeEmbedding`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_in_scope(
        scope: &ParamScope,
        store: ParamStore,
        config: ConstituencyConfig,
        vocabs: ConstituencyVocabs,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        if vocabs.transitions.is_empty()
            || vocabs.root_labels.is_empty()
            || vocabs.constituent_opens.is_empty()
        {
            return Err(StanzaError::model(
                "constituency",
                "ConstituencyModel requires non-empty transitions, root_labels, and constituent_opens",
            ));
        }

        let nonlinearity = config.activation()?;
        let mut transitions = vocabs.transitions;
        transitions.sort();
        transitions.dedup();
        let transition_map: BTreeMap<Transition, usize> = transitions
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i))
            .collect();

        let mut constituents = vocabs.constituents;
        constituents.sort();
        constituents.dedup();

        let mut tags = vocabs.tags;
        tags.sort();
        tags.dedup();
        let tag_map: BTreeMap<String, usize> = tags
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i + 2))
            .collect();

        let mut delta_words = vocabs.delta_words;
        delta_words.sort();
        delta_words.dedup();
        let delta_word_map: BTreeMap<String, usize> = delta_words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i + 2))
            .collect();

        let mut root_labels = vocabs.root_labels;
        root_labels.sort();
        root_labels.dedup();

        let mut open_set: BTreeSet<Vec<String>> = vocabs.constituent_opens.into_iter().collect();
        for t in &transitions {
            if let Some(labels) = t.labels() {
                open_set.insert(labels.to_vec());
            }
        }
        let constituent_opens: Vec<Vec<String>> = open_set.into_iter().collect();
        let constituent_open_map: BTreeMap<Vec<String>, usize> = constituent_opens
            .iter()
            .enumerate()
            .map(|(i, o)| (o.clone(), i))
            .collect();

        let mut word_input_size =
            pretrain.emb_dim() + config.delta_embedding_dim + config.tag_embedding_dim;
        if let Some(ref f_lm) = forward_charlm {
            word_input_size += f_lm.hidden_dim();
        }
        if let Some(ref b_lm) = backward_charlm {
            word_input_size += b_lm.hidden_dim();
        }

        let delta_embedding = Embedding::new_with_init(
            &scope.push("delta_embedding"),
            delta_words.len() + 2,
            config.delta_embedding_dim,
            Some(PAD_ID),
            InitStrategy::Normal {
                mean: 0.0,
                std: 0.05,
            },
            rng,
        )?;
        let tag_embedding = if config.tag_embedding_dim > 0 {
            Some(Embedding::new_with_init(
                &scope.push("tag_embedding"),
                tags.len() + 2,
                config.tag_embedding_dim,
                Some(PAD_ID),
                InitStrategy::Normal {
                    mean: 0.0,
                    std: 0.25,
                },
                rng,
            )?)
        } else {
            None
        };

        let (word_start_embedding, word_end_embedding) =
            if config.sentence_boundary_vectors != SentenceBoundary::None {
                let start = scope.get_or_init(
                    "word_start_embedding",
                    [word_input_size],
                    DType::F32,
                    true,
                    |shape, dt, dev| {
                        InitStrategy::Normal {
                            mean: 0.0,
                            std: 0.2,
                        }
                        .initialize_tensor(shape, dt, dev, rng)
                    },
                )?;
                let end = scope.get_or_init(
                    "word_end_embedding",
                    [word_input_size],
                    DType::F32,
                    true,
                    |shape, dt, dev| {
                        InitStrategy::Normal {
                            mean: 0.0,
                            std: 0.2,
                        }
                        .initialize_tensor(shape, dt, dev, rng)
                    },
                )?;
                (Some(start), Some(end))
            } else {
                (None, None)
            };

        let mut bert_layer_mix = None;
        if config.bert_model.is_some() || bert_embedder.is_some() {
            let Some(ref embedder) = bert_embedder else {
                return Err(StanzaError::model(
                    "constituency",
                    "ConstituencyModel requires a ContextualEmbedder when bert_model is configured",
                ));
            };
            if let Some(hl) = config.bert_hidden_layers
                && hl > 0
            {
                let mix = Linear::new_with_init(
                    &scope.push("bert_layer_mix"),
                    hl,
                    1,
                    false,
                    InitStrategy::Zeros,
                    InitStrategy::Zeros,
                    rng,
                )?;
                bert_layer_mix = Some(mix);
            }
            word_input_size += embedder.hidden_size();
        }

        let word_dropout = Dropout::new(config.word_dropout)?;
        let predict_dropout = Dropout::new(config.predict_dropout)?;
        let lstm_input_dropout = Dropout::new(config.lstm_input_dropout)?;

        let word_lstm_cfg = LstmConfig::new(word_input_size, config.hidden_size)
            .with_num_layers(config.num_lstm_layers)
            .with_bidirectional(true)
            .with_batch_first(true)
            .with_dropout(if config.num_lstm_layers > 1 {
                config.lstm_layer_dropout
            } else {
                0.0
            });
        let word_lstm = BiLstm::new(&scope.push("word_lstm"), word_lstm_cfg, rng)?;

        let word_to_constituent = Linear::new(
            &scope.push("word_to_constituent"),
            config.hidden_size * 2,
            config.hidden_size * config.num_tree_lstm_layers,
            true,
            rng,
        )?;

        let transition_embedding = Embedding::new_with_init(
            &scope.push("transition_embedding"),
            transitions.len(),
            config.transition_embedding_dim,
            None,
            InitStrategy::Normal {
                mean: 0.0,
                std: 0.25,
            },
            rng,
        )?;

        let uses_stack_boundary = config.sentence_boundary_vectors == SentenceBoundary::Everything;
        let transition_stack = LstmTreeStack::new(
            &scope.push("transition_stack"),
            config.transition_embedding_dim,
            config.transition_hidden_size,
            config.num_lstm_layers,
            config.lstm_layer_dropout,
            uses_stack_boundary,
            lstm_input_dropout,
            device.clone(),
            rng,
        )?;

        let constituent_open_embedding = Embedding::new_with_init(
            &scope.push("constituent_open_embedding"),
            constituent_opens.len(),
            config.hidden_size,
            None,
            InitStrategy::Normal {
                mean: 0.0,
                std: 0.2,
            },
            rng,
        )?;
        let dummy_embedding = if config.combined_dummy_embedding {
            None
        } else {
            Some(Embedding::new_with_init(
                &scope.push("dummy_embedding"),
                constituent_opens.len(),
                config.hidden_size,
                None,
                InitStrategy::Normal {
                    mean: 0.0,
                    std: 0.2,
                },
                rng,
            )?)
        };

        let constituent_stack = LstmTreeStack::new(
            &scope.push("constituent_stack"),
            config.hidden_size,
            config.hidden_size,
            config.num_lstm_layers,
            config.lstm_layer_dropout,
            uses_stack_boundary,
            lstm_input_dropout,
            device.clone(),
            rng,
        )?;

        let composition = match config.constituency_composition {
            ConstituencyComposition::Max => {
                let reduce_linear = Linear::new(
                    &scope.push("reduce_linear"),
                    config.hidden_size,
                    config.hidden_size,
                    true,
                    rng,
                )?;
                CompositionModule::Max { reduce_linear }
            }
            ConstituencyComposition::UntiedMax => {
                let weight = scope.get_or_init(
                    "reduce_linear_weight",
                    [
                        constituent_opens.len(),
                        config.hidden_size,
                        config.hidden_size,
                    ],
                    DType::F32,
                    true,
                    |shape, dt, dev| {
                        InitStrategy::Normal {
                            mean: 0.0,
                            std: (2.0 / config.hidden_size as f64).sqrt(),
                        }
                        .initialize_tensor(shape, dt, dev, rng)
                    },
                )?;
                let bias = scope.get_or_init(
                    "reduce_linear_bias",
                    [constituent_opens.len(), config.hidden_size],
                    DType::F32,
                    true,
                    |shape, dt, dev| {
                        InitStrategy::Uniform {
                            low: 0.0,
                            high: 1.0 / ((config.hidden_size * 2) as f64).sqrt(),
                        }
                        .initialize_tensor(shape, dt, dev, rng)
                    },
                )?;
                CompositionModule::UntiedMax { weight, bias }
            }
            ConstituencyComposition::BiLstm => {
                let r_cfg = LstmConfig::new(config.hidden_size, config.hidden_size)
                    .with_num_layers(config.num_lstm_layers)
                    .with_bidirectional(true)
                    .with_batch_first(true)
                    .with_dropout(if config.num_lstm_layers > 1 {
                        config.lstm_layer_dropout
                    } else {
                        0.0
                    });
                let reduce_lstm = BiLstm::new(&scope.push("constituent_reduce_lstm"), r_cfg, rng)?;
                let reduce_linear = Linear::new(
                    &scope.push("reduce_linear"),
                    config.hidden_size * 2,
                    config.hidden_size,
                    true,
                    rng,
                )?;
                CompositionModule::BiLstm {
                    reduce_lstm,
                    reduce_linear,
                }
            }
            ConstituencyComposition::BiLstmMax => {
                let r_cfg = LstmConfig::new(config.hidden_size, config.hidden_size)
                    .with_num_layers(config.num_lstm_layers)
                    .with_bidirectional(true)
                    .with_batch_first(true)
                    .with_dropout(if config.num_lstm_layers > 1 {
                        config.lstm_layer_dropout
                    } else {
                        0.0
                    });
                let reduce_lstm = BiLstm::new(&scope.push("constituent_reduce_lstm"), r_cfg, rng)?;
                let reduce_forward = Linear::new(
                    &scope.push("reduce_forward"),
                    config.hidden_size,
                    config.hidden_size,
                    true,
                    rng,
                )?;
                let reduce_backward = Linear::new(
                    &scope.push("reduce_backward"),
                    config.hidden_size,
                    config.hidden_size,
                    true,
                    rng,
                )?;
                CompositionModule::BiLstmMax {
                    reduce_lstm,
                    reduce_forward,
                    reduce_backward,
                }
            }
            ConstituencyComposition::TreeLstm => {
                let r_cfg = LstmConfig::new(config.hidden_size, config.hidden_size)
                    .with_num_layers(config.num_tree_lstm_layers)
                    .with_bidirectional(false)
                    .with_batch_first(false)
                    .with_dropout(if config.num_tree_lstm_layers > 1 {
                        config.lstm_layer_dropout
                    } else {
                        0.0
                    });
                let reduce_lstm = BiLstm::new(&scope.push("constituent_reduce_lstm"), r_cfg, rng)?;
                CompositionModule::TreeLstm { reduce_lstm }
            }
            ConstituencyComposition::TreeLstmCx => {
                let reduce_embedding = Embedding::new_with_init(
                    &scope.push("constituent_reduce_embedding"),
                    tags.len() + 2,
                    config.num_tree_lstm_layers * config.hidden_size,
                    None,
                    InitStrategy::Normal {
                        mean: 0.0,
                        std: 0.2,
                    },
                    rng,
                )?;
                let r_cfg = LstmConfig::new(config.hidden_size, config.hidden_size)
                    .with_num_layers(config.num_tree_lstm_layers)
                    .with_bidirectional(false)
                    .with_batch_first(false)
                    .with_dropout(if config.num_tree_lstm_layers > 1 {
                        config.lstm_layer_dropout
                    } else {
                        0.0
                    });
                let reduce_lstm = BiLstm::new(&scope.push("constituent_reduce_lstm"), r_cfg, rng)?;
                CompositionModule::TreeLstmCx {
                    reduce_embedding,
                    reduce_lstm,
                }
            }
            other => {
                return Err(StanzaError::model(
                    "constituency",
                    format!(
                        "experimental ConstituencyComposition '{}' is not supported",
                        other.as_str()
                    ),
                ));
            }
        };

        let first_in = config.hidden_size
            + config.hidden_size * config.num_tree_lstm_layers
            + config.transition_hidden_size;
        let middle_sizes = config
            .output_layer_sizes
            .clone()
            .unwrap_or_else(|| vec![config.hidden_size; config.num_output_layers - 1]);
        let mut output_layers = Vec::with_capacity(config.num_output_layers);
        let mut prev_dim = first_in;
        for (idx, &out_dim) in middle_sizes
            .iter()
            .chain(std::iter::once(&transitions.len()))
            .enumerate()
        {
            let layer = Linear::new(
                &scope.push("output_layers").push(&idx.to_string()),
                prev_dim,
                out_dim,
                true,
                rng,
            )?;
            output_layers.push(layer);
            prev_dim = out_dim;
        }

        Ok(Self {
            config,
            store,
            device,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            bert_layer_mix,
            lora_adapter: None,
            transitions,
            transition_map,
            constituents,
            tags,
            tag_map,
            delta_words,
            delta_word_map,
            rare_words: vocabs.rare_words,
            root_labels,
            constituent_opens,
            constituent_open_map,
            delta_embedding,
            tag_embedding,
            word_start_embedding,
            word_end_embedding,
            word_dropout,
            predict_dropout,
            lstm_input_dropout,
            word_lstm,
            word_to_constituent,
            transition_embedding,
            transition_stack,
            constituent_open_embedding,
            dummy_embedding,
            constituent_stack,
            composition,
            nonlinearity,
            output_layers,
        })
    }

    /// Returns the model hyperparameter configuration.
    pub const fn config(&self) -> &ConstituencyConfig {
        &self.config
    }

    /// Returns the owned [`ParamStore`].
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the active [`ComputeDevice`].
    pub const fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the sorted transition vocabulary.
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// Returns the sorted unique constituent labels known by this model.
    pub fn constituents(&self) -> &[String] {
        &self.constituents
    }

    /// Returns the configured root constituent labels.
    pub fn root_labels(&self) -> &[String] {
        &self.root_labels
    }

    /// Returns `true` when this parser expects language-specific `xpos` tags.
    pub fn uses_xpos(&self) -> bool {
        self.config.uses_xpos()
    }

    /// Returns the optional attached PEFT `'bert_lora'` adapter.
    pub const fn lora_adapter(&self) -> Option<&LoraAdapter> {
        self.lora_adapter.as_ref()
    }

    /// Parses a batch of tagged sentences (`(word, tag)` pairs) in evaluation mode and
    /// returns one completed [`Tree`] per sentence.
    pub fn parse_sentences(
        &self,
        tagged_sentences: &[Vec<(String, String)>],
        batch_size: usize,
    ) -> Result<Vec<Tree>> {
        let detailed = self.parse_sentences_detailed(tagged_sentences, batch_size)?;
        detailed
            .into_iter()
            .map(|r| {
                r.predictions
                    .into_iter()
                    .next()
                    .map(|s| s.tree)
                    .ok_or_else(|| {
                        StanzaError::model(
                            "constituency",
                            "constituency parser failed to produce a completed tree",
                        )
                    })
            })
            .collect()
    }

    /// Parses a batch of tagged sentences and returns detailed [`ParseResult`] structures
    /// (with cumulative transition scores).
    pub fn parse_sentences_detailed(
        &self,
        tagged_sentences: &[Vec<(String, String)>],
        batch_size: usize,
    ) -> Result<Vec<ParseResult>> {
        if tagged_sentences.is_empty() {
            return Ok(Vec::new());
        }
        let step_batch = batch_size.max(1);
        let mut results = Vec::with_capacity(tagged_sentences.len());
        for chunk in tagged_sentences.chunks(step_batch) {
            let mut active = self.initial_states_from_tagged(chunk, ExecutionMode::Eval, None)?;
            let mut finished: Vec<Option<ParseResult>> = vec![None; active.len()];
            let mut active_indices: Vec<usize> = (0..active.len()).collect();

            while !active.is_empty() {
                let logits = self.score_states(&active, ExecutionMode::Eval, None)?;
                let (chosen_trans, chosen_scores) =
                    self.select_legal_transitions(&active, &logits)?;
                active = self.bulk_apply_states(
                    active,
                    &chosen_trans,
                    &chosen_scores,
                    ExecutionMode::Eval,
                    None,
                    false,
                )?;

                let mut next_active = Vec::with_capacity(active.len());
                let mut next_indices = Vec::with_capacity(active_indices.len());
                for (state, orig_idx) in active.into_iter().zip(active_indices) {
                    if state.parser.is_finished() {
                        let tree = state.parser.finish()?;
                        finished[orig_idx] = Some(ParseResult {
                            gold_tree: None,
                            predictions: vec![ScoredTree {
                                tree,
                                score: state.score,
                            }],
                        });
                    } else {
                        let max_steps = (state.parser.sentence_length() + 2) * 20;
                        if state.parser.transitions().len() >= max_steps {
                            return Err(StanzaError::model(
                                "constituency",
                                format!(
                                    "constituency parser exceeded transition step budget ({max_steps})"
                                ),
                            ));
                        }
                        next_active.push(state);
                        next_indices.push(orig_idx);
                    }
                }
                active = next_active;
                active_indices = next_indices;
            }

            for slot in finished {
                let res = slot.ok_or_else(|| {
                    StanzaError::model(
                        "constituency",
                        "constituency parser terminated without completing all sentences",
                    )
                })?;
                results.push(res);
            }
        }
        Ok(results)
    }

    /// Computes differentiable teacher-forcing cross-entropy loss across gold transition
    /// sequences derived from `gold_trees`, ready for [`Tensor::backward`].
    pub fn forward_loss(&self, gold_trees: &[Tree], rng: &mut DeterministicRng) -> Result<Tensor> {
        if gold_trees.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "ConstituencyModel::forward_loss requires at least one gold tree",
            ));
        }

        let mut gold_seqs = Vec::with_capacity(gold_trees.len());
        let mut tagged_sents = Vec::with_capacity(gold_trees.len());
        for tree in gold_trees {
            let seq = build_transition_sequence(
                tree,
                self.config.transition_scheme,
                self.config.reversed,
            )?;
            let tagged: Vec<(String, String)> = tree
                .preterminals()
                .into_iter()
                .map(|pt| (pt.children()[0].label().to_string(), pt.label().to_string()))
                .collect();
            gold_seqs.push(seq);
            tagged_sents.push(tagged);
        }

        let mut active =
            self.initial_states_from_tagged(&tagged_sents, ExecutionMode::Train, Some(rng))?;
        let mut active_seqs = gold_seqs;
        let mut step_losses = Vec::new();
        let mut total_steps = 0usize;

        while !active.is_empty() {
            let logits = self.score_states(&active, ExecutionMode::Train, Some(rng))?;
            let mut step_trans = Vec::with_capacity(active.len());
            let mut target_ids = Vec::with_capacity(active.len());

            for (state, seq) in active.iter().zip(active_seqs.iter()) {
                let step = state.parser.transitions().len();
                let Some(t) = seq.get(step) else {
                    return Err(StanzaError::model(
                        "constituency",
                        "gold transition sequence ended before parser reached finished state",
                    ));
                };
                let Some(&tid) = self.transition_map.get(t) else {
                    return Err(StanzaError::model(
                        "constituency",
                        format!("gold transition '{t}' is not in model transition vocabulary"),
                    ));
                };
                step_trans.push(t.clone());
                target_ids.push(tid as i64);
            }

            let step_loss = cross_entropy_with_ignore(&logits, &target_ids, -1)?;
            let batch_weight = Tensor::scalar_f32(active.len() as f32, &self.device)?;
            step_losses.push(step_loss.mul(&batch_weight)?);
            total_steps += active.len();

            let zero_scores = vec![0.0; active.len()];
            active = self.bulk_apply_states(
                active,
                &step_trans,
                &zero_scores,
                ExecutionMode::Train,
                Some(rng),
                false,
            )?;

            let mut next_active = Vec::with_capacity(active.len());
            let mut next_seqs = Vec::with_capacity(active_seqs.len());
            for (state, seq) in active.into_iter().zip(active_seqs) {
                if !state.parser.is_finished() {
                    next_active.push(state);
                    next_seqs.push(seq);
                }
            }
            active = next_active;
            active_seqs = next_seqs;
        }

        if step_losses.is_empty() || total_steps == 0 {
            return Err(StanzaError::model(
                "constituency",
                "gold trees produced zero transition steps",
            ));
        }
        let mut sum = step_losses[0].clone();
        for loss in &step_losses[1..] {
            sum = sum.add(loss)?;
        }
        sum.affine(1.0 / total_steps as f64, 0.0)
    }

    /// Replays gold transitions over `trees` and captures the final parser states and
    /// closed constituent representations for [`super::TreeEmbedding`].
    pub(crate) fn analyze_trees(
        &self,
        trees: &[Tree],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<AnalyzedTreeState>> {
        if trees.is_empty() {
            return Ok(Vec::new());
        }
        let mut gold_seqs = Vec::with_capacity(trees.len());
        let mut tagged_sents = Vec::with_capacity(trees.len());
        for tree in trees {
            let seq = build_transition_sequence(
                tree,
                self.config.transition_scheme,
                self.config.reversed,
            )?;
            let tagged: Vec<(String, String)> = tree
                .preterminals()
                .into_iter()
                .map(|pt| (pt.children()[0].label().to_string(), pt.label().to_string()))
                .collect();
            gold_seqs.push(seq);
            tagged_sents.push(tagged);
        }

        let mut active =
            self.initial_states_from_tagged(&tagged_sents, mode, rng.as_deref_mut())?;
        let mut active_seqs = gold_seqs;
        let mut active_indices: Vec<usize> = (0..trees.len()).collect();
        let mut results: Vec<Option<AnalyzedTreeState>> = vec![None; trees.len()];

        while !active.is_empty() {
            let mut step_trans = Vec::with_capacity(active.len());
            for (state, seq) in active.iter().zip(active_seqs.iter()) {
                let step = state.parser.transitions().len();
                let Some(t) = seq.get(step) else {
                    return Err(StanzaError::model(
                        "constituency",
                        "analyze_trees gold transition sequence ended prematurely",
                    ));
                };
                step_trans.push(t.clone());
            }
            let zero_scores = vec![0.0; active.len()];
            active = self.bulk_apply_states(
                active,
                &step_trans,
                &zero_scores,
                mode,
                rng.as_deref_mut(),
                true,
            )?;

            let mut next_active = Vec::with_capacity(active.len());
            let mut next_seqs = Vec::with_capacity(active_seqs.len());
            let mut next_indices = Vec::with_capacity(active_indices.len());
            for ((state, seq), orig_idx) in active.into_iter().zip(active_seqs).zip(active_indices)
            {
                if state.parser.is_finished() {
                    let closed_constituents = state
                        .closed_constituents
                        .into_iter()
                        .map(|c| c.tree_hx)
                        .collect();
                    results[orig_idx] = Some(AnalyzedTreeState {
                        word_queue_hx: state.word_queue_hx,
                        word_position: state.parser.word_position(),
                        transition_output: state.transition_stack.output.clone(),
                        constituent_output: state.constituent_stack.output.clone(),
                        closed_constituents,
                    });
                } else {
                    next_active.push(state);
                    next_seqs.push(seq);
                    next_indices.push(orig_idx);
                }
            }
            active = next_active;
            active_seqs = next_seqs;
            active_indices = next_indices;
        }

        results
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    StanzaError::model(
                        "constituency",
                        "analyze_trees failed to complete every input tree",
                    )
                })
            })
            .collect()
    }

    pub(crate) fn initial_states_from_tagged(
        &self,
        tagged_sentences: &[Vec<(String, String)>],
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<NeuralParseState>> {
        let word_queues_hx = self.encode_word_queues(tagged_sentences, mode, rng)?;
        let init_trans = self.transition_stack.initial_state(None, mode)?;
        let init_const = self.constituent_stack.initial_state(None, mode)?;

        let mut states = Vec::with_capacity(tagged_sentences.len());
        for (tagged, wq_hx) in tagged_sentences.iter().zip(word_queues_hx) {
            let parser = ParserState::from_tagged_words(
                tagged,
                self.config.transition_scheme,
                self.root_labels.clone(),
                self.config.unary_limit,
                self.config.reversed,
            )?;
            states.push(NeuralParseState {
                parser,
                word_queue_hx: wq_hx,
                transition_stack: Arc::clone(&init_trans),
                constituent_stack: Arc::clone(&init_const),
                score: 0.0,
                closed_constituents: Vec::new(),
            });
        }
        Ok(states)
    }

    fn encode_word_queues(
        &self,
        tagged_sentences: &[Vec<(String, String)>],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<Vec<Tensor>>> {
        let all_words: Vec<Vec<String>> = tagged_sentences
            .iter()
            .map(|s| s.iter().map(|(w, _)| w.clone()).collect())
            .collect();

        let fwd_chars = match &self.forward_charlm {
            Some(lm) => {
                Some(lm.build_char_representation(&all_words, ExecutionMode::Eval, None)?)
            }
            None => None,
        };
        let bwd_chars = match &self.backward_charlm {
            Some(lm) => {
                Some(lm.build_char_representation(&all_words, ExecutionMode::Eval, None)?)
            }
            None => None,
        };
        let bert_embs = match &self.bert_embedder {
            Some(emb) => Some(emb.embed_sentences(&all_words, mode)?),
            None => None,
        };

        let use_boundary = self.config.sentence_boundary_vectors != SentenceBoundary::None;
        let mut seq_inputs: Vec<Tensor> = Vec::with_capacity(tagged_sentences.len());
        let mut lengths: Vec<usize> = Vec::with_capacity(tagged_sentences.len());

        for (sent_idx, tagged) in tagged_sentences.iter().enumerate() {
            if tagged.is_empty() {
                return Err(StanzaError::model(
                    "constituency",
                    "cannot encode an empty sentence in ConstituencyModel",
                ));
            }
            let pt_ids: Vec<usize> = tagged
                .iter()
                .map(|(w, _)| {
                    let id = self.pretrain.vocab().unit2id(w);
                    if id != UNK_ID {
                        id
                    } else {
                        self.pretrain.vocab().unit2id(&w.to_lowercase())
                    }
                })
                .collect();
            let pt_idx = usize_slice_to_u32_tensor(&pt_ids, [pt_ids.len()], &self.device)?;
            let pt_vec = self.pretrain.emb().index_select(&pt_idx, 0)?; // [N, E_pt]

            let delta_ids: Vec<usize> = tagged
                .iter()
                .map(|(w, _)| self.delta_word_map.get(w).copied().unwrap_or(UNK_ID))
                .collect();
            let delta_idx = usize_slice_to_u32_tensor(&delta_ids, [delta_ids.len()], &self.device)?;
            let delta_vec = self.delta_embedding.forward(&delta_idx, mode)?;

            let mut parts: Vec<Tensor> = vec![pt_vec, delta_vec];
            if let Some(ref tag_emb) = self.tag_embedding {
                let tag_ids: Vec<usize> = tagged
                    .iter()
                    .map(|(_, t)| self.tag_map.get(t).copied().unwrap_or(UNK_ID))
                    .collect();
                let tag_idx = usize_slice_to_u32_tensor(&tag_ids, [tag_ids.len()], &self.device)?;
                parts.push(tag_emb.forward(&tag_idx, mode)?);
            }
            if let Some(ref f_list) = fwd_chars {
                parts.push(f_list[sent_idx].clone());
            }
            if let Some(ref b_list) = bwd_chars {
                parts.push(b_list[sent_idx].clone());
            }

            let part_refs: Vec<&Tensor> = parts.iter().collect();
            let mut combined = Tensor::cat(&part_refs, 1)?; // [N, D_pre_bert]

            if use_boundary
                && let (Some(ws), Some(we)) = (&self.word_start_embedding, &self.word_end_embedding)
            {
                let start = param_for_mode(ws, mode).unsqueeze(0)?;
                let end = param_for_mode(we, mode).unsqueeze(0)?;
                combined = Tensor::cat(&[&start, &combined, &end], 0)?;
            }

            if let Some(ref b_list) = bert_embs {
                let mut bert_t = b_list[sent_idx].clone();
                if use_boundary {
                    let b_dim = bert_t.dims()[1];
                    let pad = Tensor::zeros([1, b_dim], DType::F32, &self.device)?;
                    bert_t = Tensor::cat(&[&pad, &bert_t, &pad], 0)?;
                }
                combined = Tensor::cat(&[&combined, &bert_t], 1)?;
            }

            let dropped = self
                .word_dropout
                .forward(&combined, mode, rng.as_deref_mut())?;
            lengths.push(dropped.dims()[0]);
            seq_inputs.push(dropped);
        }

        let max_len = lengths.iter().copied().max().unwrap_or(1);
        let feat_dim = seq_inputs[0].dims()[1];
        let mut padded_list = Vec::with_capacity(seq_inputs.len());
        for seq in seq_inputs {
            let l = seq.dims()[0];
            if l < max_len {
                let pad = Tensor::zeros([max_len - l, feat_dim], DType::F32, &self.device)?;
                padded_list.push(Tensor::cat(&[&seq, &pad], 0)?);
            } else {
                padded_list.push(seq);
            }
        }
        let padded_refs: Vec<&Tensor> = padded_list.iter().collect();
        let batch_in = Tensor::stack(&padded_refs, 0)?; // [B, max_len, feat_dim]
        let (lstm_out, _) = self
            .word_lstm
            .forward_padded_with_lengths(&batch_in, &lengths, None, mode, rng)?;

        let word_zeros = Tensor::zeros(
            [self.config.hidden_size * self.config.num_tree_lstm_layers],
            DType::F32,
            &self.device,
        )?;
        let mut queues = Vec::with_capacity(tagged_sentences.len());
        for (sent_idx, tagged) in tagged_sentences.iter().enumerate() {
            let seq_len = lengths[sent_idx];
            let sent_out = lstm_out
                .narrow(0, sent_idx, 1)?
                .squeeze(0)?
                .narrow(0, 0, seq_len)?; // [seq_len, 2H]
            let proj = self
                .nonlinearity
                .forward(&self.word_to_constituent.forward(&sent_out, mode)?)?;

            let mut wq = Vec::with_capacity(tagged.len() + 2);
            if use_boundary {
                for pos in 0..(tagged.len() + 2) {
                    wq.push(proj.narrow(0, pos, 1)?.squeeze(0)?);
                }
            } else {
                wq.push(word_zeros.clone());
                for pos in 0..tagged.len() {
                    wq.push(proj.narrow(0, pos, 1)?.squeeze(0)?);
                }
                wq.push(word_zeros.clone());
            }
            if self.config.reversed {
                wq.reverse();
            }
            queues.push(wq);
        }
        Ok(queues)
    }

    pub(crate) fn score_states(
        &self,
        states: &[NeuralParseState],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let word_refs: Vec<&Tensor> = states
            .iter()
            .map(NeuralParseState::current_word_hx)
            .collect();
        let trans_refs: Vec<&Tensor> = states.iter().map(|s| &s.transition_stack.output).collect();
        let const_refs: Vec<&Tensor> = states.iter().map(|s| &s.constituent_stack.output).collect();

        let word_hx = Tensor::stack(&word_refs, 0)?;
        let trans_hx = Tensor::stack(&trans_refs, 0)?;
        let const_hx = Tensor::stack(&const_refs, 0)?;
        let mut hx = Tensor::cat(&[&word_hx, &trans_hx, &const_hx], 1)?;

        for layer in &self.output_layers {
            hx = self
                .predict_dropout
                .forward(&hx, mode, rng.as_deref_mut())?;
            hx = self.nonlinearity.forward(&hx)?;
            hx = layer.forward(&hx, mode)?;
        }
        Ok(hx)
    }

    fn select_legal_transitions(
        &self,
        states: &[NeuralParseState],
        logits: &Tensor,
    ) -> Result<(Vec<Transition>, Vec<f64>)> {
        select_legal_from_logits(states, logits, &self.transitions)
    }

    pub(crate) fn bulk_apply_states(
        &self,
        states: Vec<NeuralParseState>,
        transitions: &[Transition],
        scores: &[f64],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
        record_closed: bool,
    ) -> Result<Vec<NeuralParseState>> {
        let b = states.len();
        let mut next_parsers = Vec::with_capacity(b);
        let mut trans_stacks = Vec::with_capacity(b);
        let mut const_stacks = Vec::with_capacity(b);
        let mut new_constituents = Vec::with_capacity(b);
        let mut next_scores = Vec::with_capacity(b);
        let mut word_queues = Vec::with_capacity(b);
        let mut closed_lists = Vec::with_capacity(b);

        for ((state, trans), &step_score) in states.into_iter().zip(transitions).zip(scores) {
            let next_parser = state.parser.apply(trans)?;
            let word_pos = state.parser.word_position();
            let mut closed_list = state.closed_constituents;

            let (base_const_stack, built_const) = match trans {
                Transition::Shift => {
                    let word_hx = &state.word_queue_hx[word_pos + 1];
                    let Some(top_item) = next_parser.constituents().last() else {
                        return Err(StanzaError::model(
                            "constituency",
                            "Shift did not push preterminal onto stack",
                        ));
                    };
                    let nc = self.transform_word_to_constituent(top_item, word_hx, mode)?;
                    (state.constituent_stack, nc)
                }
                Transition::OpenConstituent(labels) => {
                    let nc = self.build_dummy_constituent(labels, mode)?;
                    (state.constituent_stack, nc)
                }
                Transition::CloseConstituent => {
                    let mut children = Vec::new();
                    let mut cursor = state.constituent_stack;
                    let open_labels = loop {
                        let Some(ref payload) = cursor.value else {
                            return Err(StanzaError::model(
                                "constituency",
                                "CloseConstituent reached bottom of neural constituent stack",
                            ));
                        };
                        let parent = cursor.parent.clone().ok_or_else(|| {
                            StanzaError::model(
                                "constituency",
                                "neural constituent stack missing parent link",
                            )
                        })?;
                        match &payload.item {
                            StackItem::Dummy(labels) => {
                                let owned = labels.clone();
                                cursor = parent;
                                break owned;
                            }
                            StackItem::Tree(_) => {
                                children.push(payload.clone());
                                cursor = parent;
                            }
                        }
                    };
                    if !self.config.transition_scheme.is_top_down() {
                        let Some(ref first_payload) = cursor.value else {
                            return Err(StanzaError::model(
                                "constituency",
                                "in-order CloseConstituent missing left sibling on neural stack",
                            ));
                        };
                        children.push(first_payload.clone());
                        cursor = cursor.parent.clone().ok_or_else(|| {
                            StanzaError::model(
                                "constituency",
                                "neural constituent stack missing parent link after left sibling",
                            )
                        })?;
                    }
                    children.reverse();
                    let nc = self.compose_constituent(
                        &open_labels,
                        &children,
                        mode,
                        rng.as_deref_mut(),
                    )?;
                    if record_closed {
                        closed_list.push(nc.clone());
                    }
                    (cursor, nc)
                }
                Transition::CompoundUnary(labels) | Transition::Finalize(labels) => {
                    let cursor = state.constituent_stack;
                    let Some(ref top_payload) = cursor.value else {
                        return Err(StanzaError::model(
                            "constituency",
                            "unary/finalize transition reached empty neural constituent stack",
                        ));
                    };
                    let parent = cursor.parent.clone().ok_or_else(|| {
                        StanzaError::model(
                            "constituency",
                            "neural constituent stack missing parent link",
                        )
                    })?;
                    let nc = self.compose_constituent(
                        labels,
                        std::slice::from_ref(top_payload),
                        mode,
                        rng.as_deref_mut(),
                    )?;
                    if record_closed {
                        closed_list.push(nc.clone());
                    }
                    (parent, nc)
                }
            };

            next_parsers.push(next_parser);
            trans_stacks.push(state.transition_stack);
            const_stacks.push(base_const_stack);
            new_constituents.push(built_const);
            next_scores.push(state.score + step_score);
            word_queues.push(state.word_queue_hx);
            closed_lists.push(closed_list);
        }

        // Batch-push transitions onto transition_stack.
        let trans_ids: Result<Vec<usize>> = transitions
            .iter()
            .map(|t| {
                self.transition_map.get(t).copied().ok_or_else(|| {
                    StanzaError::model(
                        "constituency",
                        format!("transition '{t}' not found in model transition_map"),
                    )
                })
            })
            .collect();
        let trans_ids = trans_ids?;
        let trans_idx = usize_slice_to_u32_tensor(&trans_ids, [trans_ids.len()], &self.device)?;
        let trans_in = self
            .transition_embedding
            .forward(&trans_idx, mode)?
            .unsqueeze(0)?; // [1, B, D_t]
        let trans_vals: Vec<Option<Transition>> = transitions.iter().cloned().map(Some).collect();
        let next_trans_stacks = self.transition_stack.push_states(
            &trans_stacks,
            trans_vals,
            &trans_in,
            mode,
            rng.as_deref_mut(),
        )?;

        // Batch-push constituents onto constituent_stack using the last Tree-LSTM layer vector (`tree_hx[-1]`).
        let mut const_in_vecs = Vec::with_capacity(b);
        for nc in &new_constituents {
            let last_row = nc.tree_hx.dims()[0] - 1;
            let v = nc.tree_hx.narrow(0, last_row, 1)?.squeeze(0)?;
            const_in_vecs.push(v);
        }
        let const_in_refs: Vec<&Tensor> = const_in_vecs.iter().collect();
        let const_in = Tensor::stack(&const_in_refs, 0)?.unsqueeze(0)?; // [1, B, H]
        let const_vals: Vec<Option<NeuralConstituent>> =
            new_constituents.into_iter().map(Some).collect();
        let next_const_stacks =
            self.constituent_stack
                .push_states(&const_stacks, const_vals, &const_in, mode, rng)?;

        let mut out = Vec::with_capacity(b);
        for ((((parser, wq), ts), cs), (score, closed)) in next_parsers
            .into_iter()
            .zip(word_queues)
            .zip(next_trans_stacks)
            .zip(next_const_stacks)
            .zip(next_scores.into_iter().zip(closed_lists))
        {
            out.push(NeuralParseState {
                parser,
                word_queue_hx: wq,
                transition_stack: ts,
                constituent_stack: cs,
                score,
                closed_constituents: closed,
            });
        }
        Ok(out)
    }

    fn transform_word_to_constituent(
        &self,
        item: &StackItem,
        word_hx: &Tensor,
        mode: ExecutionMode,
    ) -> Result<NeuralConstituent> {
        let h = self.config.hidden_size;
        let l = self.config.num_tree_lstm_layers;
        match &self.composition {
            CompositionModule::TreeLstm { .. } => {
                let tree_hx = word_hx.reshape([l, h])?;
                let tree_cx = Tensor::zeros([l, h], DType::F32, &self.device)?;
                Ok(NeuralConstituent {
                    item: item.clone(),
                    tree_hx,
                    tree_cx: Some(tree_cx),
                })
            }
            CompositionModule::TreeLstmCx {
                reduce_embedding, ..
            } => {
                let tree_hx = word_hx.reshape([l, h])?;
                let tag = item.as_tree().map(Tree::label).unwrap_or("");
                let tag_id = self.tag_map.get(tag).copied().unwrap_or(UNK_ID);
                let idx = usize_slice_to_u32_tensor(&[tag_id], [1], &self.device)?;
                let cx_raw = reduce_embedding.forward(&idx, mode)?.reshape([l, h])?;
                let tree_cx = cx_raw.mul(&tree_hx)?;
                Ok(NeuralConstituent {
                    item: item.clone(),
                    tree_hx,
                    tree_cx: Some(tree_cx),
                })
            }
            _ => {
                let tree_hx = word_hx.narrow(0, 0, h)?.unsqueeze(0)?;
                Ok(NeuralConstituent {
                    item: item.clone(),
                    tree_hx,
                    tree_cx: None,
                })
            }
        }
    }

    fn build_dummy_constituent(
        &self,
        labels: &[String],
        mode: ExecutionMode,
    ) -> Result<NeuralConstituent> {
        let open_id = self.open_label_index(labels)?;
        let idx = usize_slice_to_u32_tensor(&[open_id], [1], &self.device)?;
        let emb = self
            .dummy_embedding
            .as_ref()
            .unwrap_or(&self.constituent_open_embedding);
        let hx = emb.forward(&idx, mode)?; // [1, H]
        Ok(NeuralConstituent {
            item: StackItem::Dummy(labels.to_vec()),
            tree_hx: hx,
            tree_cx: None,
        })
    }

    fn compose_constituent(
        &self,
        labels: &[String],
        children: &[NeuralConstituent],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<NeuralConstituent> {
        if children.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "cannot compose constituent with zero children",
            ));
        }
        let child_trees: Vec<Tree> = children
            .iter()
            .map(|c| {
                c.item.as_tree().cloned().ok_or_else(|| {
                    StanzaError::model(
                        "constituency",
                        "unexpected Dummy marker inside constituent children",
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tree = wrap_labels(labels, child_trees)?;
        let h = self.config.hidden_size;

        let (tree_hx, tree_cx) = match &self.composition {
            CompositionModule::Max { reduce_linear } => {
                let mut rows = Vec::with_capacity(children.len());
                for c in children {
                    rows.push(c.tree_hx.narrow(0, 0, 1)?.squeeze(0)?);
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                let stacked = Tensor::stack(&refs, 0)?; // [K, H]
                let pooled = stacked.max_dim(0)?.unsqueeze(0)?; // [1, H]
                let dropped = self
                    .lstm_input_dropout
                    .forward(&pooled, mode, rng.as_deref_mut())?;
                let reduced = self
                    .nonlinearity
                    .forward(&reduce_linear.forward(&dropped, mode)?)?;
                (reduced, None)
            }
            CompositionModule::UntiedMax { weight, bias } => {
                let open_id = self.open_label_index(labels)?;
                let mut rows = Vec::with_capacity(children.len());
                for c in children {
                    rows.push(c.tree_hx.narrow(0, 0, 1)?.squeeze(0)?);
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                let stacked = Tensor::stack(&refs, 0)?;
                let pooled = stacked.max_dim(0)?; // [H]
                let dropped = self
                    .lstm_input_dropout
                    .forward(&pooled, mode, rng.as_deref_mut())?
                    .unsqueeze(1)?; // [H, 1]
                let w_c = param_for_mode(weight, mode)
                    .narrow(0, open_id, 1)?
                    .squeeze(0)?; // [H, H]
                let b_c = param_for_mode(bias, mode)
                    .narrow(0, open_id, 1)?
                    .squeeze(0)?; // [H]
                let lin = w_c.matmul(&dropped)?.squeeze(1)?.add(&b_c)?;
                let reduced = self.nonlinearity.forward(&lin)?.unsqueeze(0)?;
                (reduced, None)
            }
            CompositionModule::BiLstm {
                reduce_lstm,
                reduce_linear,
            } => {
                let open_id = self.open_label_index(labels)?;
                let idx = usize_slice_to_u32_tensor(&[open_id], [1], &self.device)?;
                let label_vec = self
                    .constituent_open_embedding
                    .forward(&idx, mode)?
                    .squeeze(0)?; // [H]
                let mut seq = Vec::with_capacity(children.len() + 2);
                seq.push(label_vec.clone());
                for c in children {
                    seq.push(c.tree_hx.narrow(0, 0, 1)?.squeeze(0)?);
                }
                seq.push(label_vec);
                let refs: Vec<&Tensor> = seq.iter().collect();
                let stacked = Tensor::stack(&refs, 0)?; // [K+2, H]
                let dropped = self
                    .lstm_input_dropout
                    .forward(&stacked, mode, rng.as_deref_mut())?
                    .unsqueeze(0)?; // [1, K+2, H]
                let (_, state) = reduce_lstm.forward(&dropped, None, mode, rng.as_deref_mut())?;
                let total_states = state.h.dims()[0];
                let fwd = state
                    .h
                    .narrow(0, total_states - 2, 1)?
                    .squeeze(0)?
                    .squeeze(0)?;
                let bwd = state
                    .h
                    .narrow(0, total_states - 1, 1)?
                    .squeeze(0)?
                    .squeeze(0)?;
                let cat = Tensor::cat(&[&fwd, &bwd], 0)?.unsqueeze(0)?;
                let reduced = self
                    .nonlinearity
                    .forward(&reduce_linear.forward(&cat, mode)?)?;
                (reduced, None)
            }
            CompositionModule::BiLstmMax {
                reduce_lstm,
                reduce_forward,
                reduce_backward,
            } => {
                let open_id = self.open_label_index(labels)?;
                let idx = usize_slice_to_u32_tensor(&[open_id], [1], &self.device)?;
                let label_vec = self
                    .constituent_open_embedding
                    .forward(&idx, mode)?
                    .squeeze(0)?;
                let mut seq = Vec::with_capacity(children.len() + 2);
                seq.push(label_vec.clone());
                for c in children {
                    seq.push(c.tree_hx.narrow(0, 0, 1)?.squeeze(0)?);
                }
                seq.push(label_vec);
                let refs: Vec<&Tensor> = seq.iter().collect();
                let stacked = Tensor::stack(&refs, 0)?;
                let dropped = self
                    .lstm_input_dropout
                    .forward(&stacked, mode, rng.as_deref_mut())?
                    .unsqueeze(0)?;
                let (out, _) = reduce_lstm.forward(&dropped, None, mode, rng.as_deref_mut())?;
                let content = out.squeeze(0)?.narrow(0, 1, children.len())?; // [K, 2H]
                let pooled = content.max_dim(0)?.unsqueeze(0)?; // [1, 2H]
                let fwd = reduce_forward.forward(&pooled.narrow(1, 0, h)?, mode)?;
                let bwd = reduce_backward.forward(&pooled.narrow(1, h, h)?, mode)?;
                let reduced = self.nonlinearity.forward(&fwd.add(&bwd)?)?;
                (reduced, None)
            }
            CompositionModule::TreeLstm { reduce_lstm }
            | CompositionModule::TreeLstmCx { reduce_lstm, .. } => {
                let open_id = self.open_label_index(labels)?;
                let idx = usize_slice_to_u32_tensor(&[open_id], [1], &self.device)?;
                let label_in = self
                    .lstm_input_dropout
                    .forward(
                        &self.constituent_open_embedding.forward(&idx, mode)?,
                        mode,
                        rng.as_deref_mut(),
                    )?
                    .unsqueeze(0)?; // [1, 1, H]

                let hx_refs: Vec<&Tensor> = children.iter().map(|c| &c.tree_hx).collect();
                let stacked_hx = self.lstm_input_dropout.forward(
                    &Tensor::stack(&hx_refs, 0)?,
                    mode,
                    rng.as_deref_mut(),
                )?; // [K, L, H]
                let max_hx = stacked_hx.max_dim(0)?; // [L, H]
                let argmax_idx = stacked_hx.argmax(0)?.unsqueeze(0)?; // [1, L, H]

                let cx_tensors: Vec<Tensor> = children
                    .iter()
                    .map(|c| match &c.tree_cx {
                        Some(cx) => Ok(cx.clone()),
                        None => Tensor::zeros(
                            [self.config.num_tree_lstm_layers, h],
                            DType::F32,
                            &self.device,
                        ),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let cx_refs: Vec<&Tensor> = cx_tensors.iter().collect();
                let stacked_cx = Tensor::stack(&cx_refs, 0)?; // [K, L, H]
                let gathered_cx = stacked_cx.gather(&argmax_idx, 0)?.squeeze(0)?; // [L, H]

                let init_state = LstmState::new(max_hx.unsqueeze(1)?, gathered_cx.unsqueeze(1)?)?;
                let (_, next_state) =
                    reduce_lstm.forward(&label_in, Some(&init_state), mode, rng)?;
                (next_state.h.squeeze(1)?, Some(next_state.c.squeeze(1)?))
            }
        };

        Ok(NeuralConstituent {
            item: StackItem::Tree(tree),
            tree_hx,
            tree_cx,
        })
    }

    fn open_label_index(&self, labels: &[String]) -> Result<usize> {
        self.constituent_open_map
            .get(labels)
            .copied()
            .ok_or_else(|| {
                StanzaError::model(
                    "constituency",
                    format!("open label chain {labels:?} not found in constituent_open_map"),
                )
            })
    }

    /// Exports metadata and weights into a [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new();
        meta.config = self.config.to_checkpoint_map();
        meta.extras.insert(
            "model_type".to_string(),
            CheckpointValue::String("LSTM".to_string()),
        );
        meta.extras.insert(
            "transitions".to_string(),
            CheckpointValue::List(
                self.transitions
                    .iter()
                    .map(|t| CheckpointValue::String(t.to_repr()))
                    .collect(),
            ),
        );
        meta.extras.insert(
            "constituents".to_string(),
            CheckpointValue::List(
                self.constituents
                    .iter()
                    .map(|s| CheckpointValue::String(s.clone()))
                    .collect(),
            ),
        );
        meta.extras.insert(
            "tags".to_string(),
            CheckpointValue::List(
                self.tags
                    .iter()
                    .map(|s| CheckpointValue::String(s.clone()))
                    .collect(),
            ),
        );
        meta.extras.insert(
            "words".to_string(),
            CheckpointValue::List(
                self.delta_words
                    .iter()
                    .map(|s| CheckpointValue::String(s.clone()))
                    .collect(),
            ),
        );
        meta.extras.insert(
            "rare_words".to_string(),
            CheckpointValue::List(
                self.rare_words
                    .iter()
                    .map(|s| CheckpointValue::String(s.clone()))
                    .collect(),
            ),
        );
        meta.extras.insert(
            "root_labels".to_string(),
            CheckpointValue::List(
                self.root_labels
                    .iter()
                    .map(|s| CheckpointValue::String(s.clone()))
                    .collect(),
            ),
        );
        meta.extras.insert(
            "constituent_opens".to_string(),
            CheckpointValue::List(
                self.constituent_opens
                    .iter()
                    .map(|chain| {
                        CheckpointValue::List(
                            chain
                                .iter()
                                .map(|s| CheckpointValue::String(s.clone()))
                                .collect(),
                        )
                    })
                    .collect(),
            ),
        );
        meta.extras.insert(
            "unary_limit".to_string(),
            CheckpointValue::Int(self.config.unary_limit as i64),
        );

        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(meta);
        for (name, tensor) in self.store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        if let Some(ref adapter) = self.lora_adapter {
            for (k, v) in adapter.tensors() {
                ckpt.insert_tensor(format!("bert_lora.{k}"), v.clone());
            }
        }
        Ok(ckpt)
    }

    /// Saves this model as a canonical `safetensors` bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Reconstructs a [`ConstituencyModel`] from an in-memory [`Checkpoint`].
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
        Self::from_checkpoint_with_prefix(
            ckpt,
            "",
            None,
            device,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            lora_adapter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_checkpoint_with_prefix(
        ckpt: &Checkpoint,
        tensor_prefix: &str,
        sub_meta_map: Option<&BTreeMap<String, CheckpointValue>>,
        device: ComputeDevice,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        lora_adapter: Option<LoraAdapter>,
    ) -> Result<Self> {
        // Detect upstream `.pt` ensemble `children_params` list and reject explicitly per STOP-0 ruling 2.
        if sub_meta_map.is_none()
            && matches!(
                ckpt.metadata.extras.get("model_type"),
                Some(CheckpointValue::String(s)) if s.eq_ignore_ascii_case("ENSEMBLE")
            )
            && !ckpt.tensors.keys().any(|k| k.starts_with("models.0."))
        {
            return Err(StanzaError::model(
                "constituency",
                "PyTorch .pt ensemble checkpoints containing a 'children_params' list cannot be extracted without modifying frozen layer-5; convert to a canonical safetensors ensemble bundle or pass individual member model paths",
            ));
        }

        let (cfg_map, extras_map) = if let Some(sub) = sub_meta_map {
            let cfg = match sub.get("config") {
                Some(CheckpointValue::Map(m)) => m,
                _ => {
                    return Err(StanzaError::model(
                        "constituency",
                        "nested constituency checkpoint metadata missing 'config' map",
                    ));
                }
            };
            (cfg, sub)
        } else if let Some(CheckpointValue::Map(params_map)) = ckpt.metadata.extras.get("params") {
            let cfg = match params_map.get("config") {
                Some(CheckpointValue::Map(m)) => m,
                _ => &ckpt.metadata.config,
            };
            (cfg, params_map)
        } else {
            (&ckpt.metadata.config, &ckpt.metadata.extras)
        };

        let unary_override = match extras_map.get("unary_limit") {
            Some(CheckpointValue::Int(v)) if *v > 0 => Some(*v as usize),
            _ => None,
        };
        let config = ConstituencyConfig::from_checkpoint_map(cfg_map, unary_override)?;
        let vocabs = extract_constituency_vocabs(extras_map)?;

        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new(
            config,
            vocabs,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            device,
            &mut rng,
        )?;

        let mut tensors = BTreeMap::new();
        let mut inline_lora = BTreeMap::new();
        for (k, v) in &ckpt.tensors {
            let Some(stripped) = k.strip_prefix(tensor_prefix) else {
                continue;
            };
            let normalized = stripped.strip_prefix("model.").unwrap_or(stripped);
            if let Some(lora_k) = normalized.strip_prefix("bert_lora.") {
                inline_lora.insert(lora_k.to_string(), v.clone());
                continue;
            }
            // Skip non-parameter upstream buffers that are reconstructed dynamically.
            if matches!(
                normalized,
                "delta_tensors"
                    | "tag_tensors"
                    | "word_zeros"
                    | "constituent_zeros"
                    | "constituent_open_tensors"
                    | "transition_stack.input_zeros"
                    | "transition_stack.hidden_zeros"
                    | "constituent_stack.input_zeros"
                    | "constituent_stack.hidden_zeros"
            ) {
                continue;
            }
            tensors.insert(normalized.to_string(), v.clone());
        }

        let report = model.store.load_tensors(&tensors, false)?;
        if !report.missing_keys.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                format!(
                    "constituency checkpoint missing required parameters: {:?}",
                    report.missing_keys
                ),
            ));
        }

        if let Some(adapter) = lora_adapter {
            model.lora_adapter = Some(adapter);
        } else if !inline_lora.is_empty() {
            let lcfg = infer_lora_config(&inline_lora, ckpt);
            model.lora_adapter = Some(LoraAdapter::new(lcfg, inline_lora)?);
        }
        Ok(model)
    }

    /// Loads a [`ConstituencyModel`] from disk (canonical `safetensors` bundle, PyTorch ZIP
    /// `.pt`, or legacy sequential `.pt`), performing the secondary `'bert_lora'` load when present.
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
        let lora_adapter = load_lora_adapter_from_path(path_ref, &device, options, None)?;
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

impl fmt::Debug for ConstituencyModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstituencyModel")
            .field("config", &self.config)
            .field("num_transitions", &self.transitions.len())
            .field("num_constituents", &self.constituents.len())
            .field("has_bert_embedder", &self.bert_embedder.is_some())
            .field("has_lora_adapter", &self.lora_adapter.is_some())
            .finish()
    }
}

/// Multi-checkpoint constituency ensemble decoding with upstream `weighted_sum` logit voting
/// (`stanza/models/constituency/ensemble.py::Ensemble`, `DQ-162`, `STOP-0` ruling 2).
#[derive(Debug)]
pub struct ConstituencyEnsemble {
    models: Vec<Arc<ConstituencyModel>>,
    store: ParamStore,
    weighted_sum: Param, // [M, T]
    device: ComputeDevice,
}

impl ConstituencyEnsemble {
    /// Constructs a validated [`ConstituencyEnsemble`] from compatible member models.
    ///
    /// When `weighted_sum` is `None`, initializes `weighted_sum` to zeros `[M, T]`, matching
    /// upstream `Ensemble.__init__` so ensemble logits equal the sum of member logits.
    pub fn from_models(
        models: Vec<Arc<ConstituencyModel>>,
        weighted_sum: Option<Tensor>,
    ) -> Result<Self> {
        if models.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "ConstituencyEnsemble requires at least one member model",
            ));
        }
        let first = &models[0];
        for (idx, m) in models.iter().enumerate().skip(1) {
            if first.config.transition_scheme != m.config.transition_scheme {
                return Err(StanzaError::model(
                    "constituency",
                    format!(
                        "ensemble member {idx} transition_scheme mismatch: {} vs {}",
                        first.config.transition_scheme.as_str(),
                        m.config.transition_scheme.as_str()
                    ),
                ));
            }
            if first.transitions != m.transitions {
                return Err(StanzaError::model(
                    "constituency",
                    format!("ensemble member {idx} transition vocabulary mismatch"),
                ));
            }
            if first.constituents != m.constituents {
                return Err(StanzaError::model(
                    "constituency",
                    format!("ensemble member {idx} constituent vocabulary mismatch"),
                ));
            }
            if first.root_labels != m.root_labels {
                return Err(StanzaError::model(
                    "constituency",
                    format!("ensemble member {idx} root_labels mismatch"),
                ));
            }
            if first.uses_xpos() != m.uses_xpos() {
                return Err(StanzaError::model(
                    "constituency",
                    format!("ensemble member {idx} uses_xpos mismatch"),
                ));
            }
            if first.config.reversed != m.config.reversed {
                return Err(StanzaError::model(
                    "constituency",
                    format!("ensemble member {idx} reversed flag mismatch"),
                ));
            }
        }

        let device = first.device().clone();
        let store = new_param_store(&device);
        let num_models = models.len();
        let num_trans = first.transitions.len();
        let ws_param = store.scope("").get_or_init(
            "weighted_sum",
            [num_models, num_trans],
            DType::F32,
            true,
            |shape, dt, dev| Tensor::zeros(shape, dt, dev),
        )?;
        if let Some(ws) = weighted_sum {
            if ws.dims() != vec![num_models, num_trans] {
                return Err(StanzaError::model(
                    "constituency",
                    format!(
                        "ensemble weighted_sum shape mismatch: expected [{num_models}, {num_trans}], got {}",
                        ws.shape()
                    ),
                ));
            }
            ws_param.set(&ws.to_device(&device)?)?;
        }
        Ok(Self {
            models,
            store,
            weighted_sum: ws_param,
            device,
        })
    }

    /// Returns the owned [`ParamStore`] holding ensemble voting weights (`weighted_sum`).
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the active [`ComputeDevice`] hosting this ensemble.
    pub const fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the member models in this ensemble.
    pub fn models(&self) -> &[Arc<ConstituencyModel>] {
        &self.models
    }

    /// Returns `true` when member models expect `xpos` tags.
    pub fn uses_xpos(&self) -> bool {
        self.models[0].uses_xpos()
    }

    /// Returns the shared transition vocabulary.
    pub fn transitions(&self) -> &[Transition] {
        self.models[0].transitions()
    }

    /// Returns the `weighted_sum` tensor (`[M, T]`) in evaluation mode.
    pub fn weighted_sum_tensor(&self) -> Tensor {
        self.weighted_sum.as_eval_tensor()
    }

    /// Parses tagged sentences via exact upstream ensemble logit voting:
    /// `logits = sum_m(P[:, :, m]) + einsum("BTM,MT->BT", P, weighted_sum)`.
    pub fn parse_sentences(
        &self,
        tagged_sentences: &[Vec<(String, String)>],
        batch_size: usize,
    ) -> Result<Vec<Tree>> {
        let detailed = self.parse_sentences_detailed(tagged_sentences, batch_size)?;
        detailed
            .into_iter()
            .map(|r| {
                r.predictions
                    .into_iter()
                    .next()
                    .map(|s| s.tree)
                    .ok_or_else(|| {
                        StanzaError::model(
                            "constituency",
                            "constituency ensemble failed to produce a completed tree",
                        )
                    })
            })
            .collect()
    }

    /// Parses tagged sentences with ensemble voting and returns detailed [`ParseResult`]s.
    pub fn parse_sentences_detailed(
        &self,
        tagged_sentences: &[Vec<(String, String)>],
        batch_size: usize,
    ) -> Result<Vec<ParseResult>> {
        if tagged_sentences.is_empty() {
            return Ok(Vec::new());
        }
        let step_batch = batch_size.max(1);
        let ws = self.weighted_sum.as_eval_tensor(); // [M, T]
        let ws_t = ws.transpose(0, 1)?; // [T, M]
        let mut results = Vec::with_capacity(tagged_sentences.len());

        for chunk in tagged_sentences.chunks(step_batch) {
            let mut model_states: Vec<Vec<NeuralParseState>> = self
                .models
                .iter()
                .map(|m| m.initial_states_from_tagged(chunk, ExecutionMode::Eval, None))
                .collect::<Result<Vec<_>>>()?;
            let mut finished: Vec<Option<ParseResult>> = vec![None; chunk.len()];
            let mut active_indices: Vec<usize> = (0..chunk.len()).collect();

            while !model_states[0].is_empty() {
                let per_model_logits: Vec<Tensor> = self
                    .models
                    .iter()
                    .zip(model_states.iter())
                    .map(|(m, st)| m.score_states(st, ExecutionMode::Eval, None))
                    .collect::<Result<Vec<_>>>()?;
                let logit_refs: Vec<&Tensor> = per_model_logits.iter().collect();
                let stacked = Tensor::stack(&logit_refs, 2)?; // [B, T, M]
                let summed = stacked.sum_dim(2)?; // [B, T]
                let weighted = stacked.broadcast_mul(&ws_t.unsqueeze(0)?)?.sum_dim(2)?; // [B, T]
                let combined = summed.add(&weighted)?; // [B, T]

                let (chosen_trans, chosen_scores) =
                    select_legal_from_logits(&model_states[0], &combined, self.transitions())?;

                model_states = self
                    .models
                    .iter()
                    .zip(model_states)
                    .map(|(m, st)| {
                        m.bulk_apply_states(
                            st,
                            &chosen_trans,
                            &chosen_scores,
                            ExecutionMode::Eval,
                            None,
                            false,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;

                let b_active = model_states[0].len();
                let mut keep = vec![true; b_active];
                let mut next_indices = Vec::with_capacity(b_active);
                for (i, orig_idx) in active_indices.into_iter().enumerate() {
                    if model_states[0][i].parser.is_finished() {
                        let tree = model_states[0][i].parser.finish()?;
                        finished[orig_idx] = Some(ParseResult {
                            gold_tree: None,
                            predictions: vec![ScoredTree {
                                tree,
                                score: model_states[0][i].score,
                            }],
                        });
                        keep[i] = false;
                    } else {
                        let max_steps = (model_states[0][i].parser.sentence_length() + 2) * 20;
                        if model_states[0][i].parser.transitions().len() >= max_steps {
                            return Err(StanzaError::model(
                                "constituency",
                                format!(
                                    "constituency ensemble exceeded transition step budget ({max_steps})"
                                ),
                            ));
                        }
                        next_indices.push(orig_idx);
                    }
                }
                for st_vec in &mut model_states {
                    let filtered: Vec<NeuralParseState> = st_vec
                        .drain(..)
                        .enumerate()
                        .filter_map(|(i, s)| if keep[i] { Some(s) } else { None })
                        .collect();
                    *st_vec = filtered;
                }
                active_indices = next_indices;
            }

            for slot in finished {
                let res = slot.ok_or_else(|| {
                    StanzaError::model(
                        "constituency",
                        "constituency ensemble terminated without completing all sentences",
                    )
                })?;
                results.push(res);
            }
        }
        Ok(results)
    }

    /// Exports this ensemble as a canonical `safetensors` bundle checkpoint (`models.{i}.*` + `weighted_sum`).
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new();
        meta.extras.insert(
            "model_type".to_string(),
            CheckpointValue::String("ENSEMBLE".to_string()),
        );
        meta.extras.insert(
            "num_models".to_string(),
            CheckpointValue::Int(self.models.len() as i64),
        );
        let mut children_meta = Vec::with_capacity(self.models.len());
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle);
        ckpt.insert_tensor("weighted_sum", self.weighted_sum.as_eval_tensor());

        for (i, member) in self.models.iter().enumerate() {
            let member_ckpt = member.to_checkpoint()?;
            let mut m_entry = member_ckpt.metadata.extras;
            m_entry.insert(
                "config".to_string(),
                CheckpointValue::Map(member_ckpt.metadata.config),
            );
            children_meta.push(CheckpointValue::Map(m_entry));
            for (k, v) in member_ckpt.tensors {
                ckpt.insert_tensor(format!("models.{i}.{k}"), v);
            }
        }
        meta.extras.insert(
            "children_meta".to_string(),
            CheckpointValue::List(children_meta),
        );
        Ok(ckpt.with_metadata(meta))
    }

    /// Saves this ensemble into a canonical `safetensors` bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Loads a [`ConstituencyEnsemble`] from a canonical ensemble `safetensors` bundle.
    ///
    /// Explicitly rejects PyTorch `.pt` ensemble checkpoints whose `children_params` list
    /// cannot be extracted by frozen layer-5 with [`StanzaError::Model`] (`E406`) (`STOP-0` ruling 2).
    #[allow(clippy::too_many_arguments)]
    pub fn load_bundle(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let ckpt = load_model_bundle(path.as_ref(), &device, options)?;
        Self::from_checkpoint(
            &ckpt,
            device,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
        )
    }

    /// Reconstructs a [`ConstituencyEnsemble`] from a loaded ensemble [`Checkpoint`].
    pub fn from_checkpoint(
        ckpt: &Checkpoint,
        device: ComputeDevice,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let Some(CheckpointValue::List(children_meta)) = ckpt.metadata.extras.get("children_meta")
        else {
            return Err(StanzaError::model(
                "constituency",
                "PyTorch .pt ensemble checkpoints containing a 'children_params' list cannot be extracted without modifying frozen layer-5; convert to a canonical safetensors ensemble bundle or pass individual member model paths",
            ));
        };
        if children_meta.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "ensemble checkpoint 'children_meta' must contain at least one member",
            ));
        }

        let mut members = Vec::with_capacity(children_meta.len());
        for (i, item) in children_meta.iter().enumerate() {
            let CheckpointValue::Map(sub_map) = item else {
                return Err(StanzaError::model(
                    "constituency",
                    format!("ensemble 'children_meta[{i}]' must be a map"),
                ));
            };
            let prefix = format!("models.{i}.");
            let member = ConstituencyModel::from_checkpoint_with_prefix(
                ckpt,
                &prefix,
                Some(sub_map),
                device.clone(),
                Arc::clone(&pretrain),
                forward_charlm.clone(),
                backward_charlm.clone(),
                bert_embedder.clone(),
                None,
            )?;
            members.push(Arc::new(member));
        }
        let ws = ckpt.tensors.get("weighted_sum").cloned();
        Self::from_models(members, ws)
    }
}

/// Inspects a loaded [`Checkpoint`] and returns `true` if it represents an `ENSEMBLE` checkpoint.
pub(crate) fn is_ensemble_checkpoint(ckpt: &Checkpoint) -> bool {
    matches!(
        ckpt.metadata.extras.get("model_type"),
        Some(CheckpointValue::String(s)) if s.eq_ignore_ascii_case("ENSEMBLE")
    ) || ckpt.metadata.extras.contains_key("children_meta")
}

fn select_legal_from_logits(
    states: &[NeuralParseState],
    logits: &Tensor,
    transitions: &[Transition],
) -> Result<(Vec<Transition>, Vec<f64>)> {
    let b = states.len();
    let num_t = transitions.len();
    let flat = logits.to_vec_f32()?;
    if flat.len() != b * num_t {
        return Err(StanzaError::model(
            "constituency",
            format!(
                "logit tensor element count mismatch: expected {}, got {}",
                b * num_t,
                flat.len()
            ),
        ));
    }
    let mut chosen_trans = Vec::with_capacity(b);
    let mut chosen_scores = Vec::with_capacity(b);
    for (row_idx, state) in states.iter().enumerate() {
        let row = &flat[row_idx * num_t..(row_idx + 1) * num_t];
        let mut best: Option<(usize, f32)> = None;
        for (t_idx, &score) in row.iter().enumerate() {
            if !score.is_finite() {
                return Err(StanzaError::model(
                    "constituency",
                    format!("non-finite transition logit encountered at index {t_idx}"),
                ));
            }
            if !state.parser.is_legal(&transitions[t_idx]) {
                continue;
            }
            match best {
                None => best = Some((t_idx, score)),
                Some((_, prev)) if score > prev => best = Some((t_idx, score)),
                _ => {}
            }
        }
        let Some((best_idx, best_score)) = best else {
            return Err(StanzaError::model(
                "constituency",
                format!(
                    "no legal transition available at step {} (word_pos={}/{}, num_opens={})",
                    state.parser.transitions().len(),
                    state.parser.word_position(),
                    state.parser.sentence_length(),
                    state.parser.num_opens()
                ),
            ));
        };
        chosen_trans.push(transitions[best_idx].clone());
        chosen_scores.push(best_score as f64);
    }
    Ok((chosen_trans, chosen_scores))
}

fn extract_constituency_vocabs(
    map: &BTreeMap<String, CheckpointValue>,
) -> Result<ConstituencyVocabs> {
    let trans_raw = extract_string_list(map, "transitions", true)?;
    let transitions: Vec<Transition> = trans_raw
        .iter()
        .map(|s| Transition::from_repr(s))
        .collect::<Result<Vec<_>>>()?;
    let constituents = extract_string_list(map, "constituents", false)?;
    let tags = extract_string_list(map, "tags", false)?;
    let delta_words = extract_string_list(map, "words", false)?;
    let rare_words: BTreeSet<String> = extract_string_list(map, "rare_words", false)?
        .into_iter()
        .collect();
    let root_labels = extract_string_list(map, "root_labels", true)?;

    let mut constituent_opens = Vec::new();
    if let Some(CheckpointValue::List(items)) = map.get("constituent_opens") {
        for item in items {
            match item {
                CheckpointValue::List(chain) => {
                    let mut labels = Vec::with_capacity(chain.len());
                    for l in chain {
                        if let CheckpointValue::String(s) = l {
                            labels.push(s.clone());
                        }
                    }
                    if !labels.is_empty() {
                        constituent_opens.push(labels);
                    }
                }
                CheckpointValue::String(s) => constituent_opens.push(vec![s.clone()]),
                _ => {}
            }
        }
    }
    if constituent_opens.is_empty() {
        for t in &transitions {
            if let Some(labels) = t.labels() {
                constituent_opens.push(labels.to_vec());
            }
        }
    }

    Ok(ConstituencyVocabs {
        transitions,
        constituents,
        tags,
        delta_words,
        rare_words,
        root_labels,
        constituent_opens,
    })
}

fn extract_string_list(
    map: &BTreeMap<String, CheckpointValue>,
    key: &str,
    required: bool,
) -> Result<Vec<String>> {
    match map.get(key) {
        Some(CheckpointValue::List(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    CheckpointValue::String(s) => out.push(s.clone()),
                    _ => {
                        return Err(StanzaError::model(
                            "constituency",
                            format!("metadata list '{key}' must contain strings"),
                        ));
                    }
                }
            }
            if required && out.is_empty() {
                return Err(StanzaError::model(
                    "constituency",
                    format!("required metadata list '{key}' is empty"),
                ));
            }
            Ok(out)
        }
        None | Some(CheckpointValue::Null) if !required => Ok(Vec::new()),
        _ => Err(StanzaError::model(
            "constituency",
            format!("missing or invalid required metadata list '{key}'"),
        )),
    }
}
