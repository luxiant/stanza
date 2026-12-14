//! Deep biaffine Universal Dependencies graph parser (`DepparseModel`) matching
//! `stanza/models/depparse/model.py` (`v1.15.1`).
//!
//! Supports virtual `ROOT_ID` prepending, exact upstream input concatenation order
//! (`pretrain` -> `word_emb` -> `lemma_emb` -> `pos_emb` -> `ufeats/pos_emb` -> `char`/`charlm` -> `bert`),
//! configurable `compat_duplicate_pos_for_ufeats` parity flag, `use_arc_embedding`,
//! `linearization` and `distance` auxiliary scorers, diagonal `-inf` masking + `log_softmax(dim=2)`
//! + `chuliu_edmonds_one_root`, `v1.15.1` `resolve_head_constraints`, and `enforce_root_deprel`
//!   Level-2 UD tree guarantee.

// DD:DQ-143 — Implements DepparseModel with deep biaffine heads, aux scorers, CLE single-root decoding, head constraint repair, and root deprel enforcement.
// DD:DQ-134 — Loads optional 'bert_lora' adapter via layer-5 CheckpointLoadOptions second pass without modifying frozen layer 5.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::vocab::{
    CharVocab, CompositeVocab, MultiVocab, PAD_ID, ROOT_ID, VOCAB_PREFIX, Vocab, VocabEntry,
};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{
    Activation, CharLm, CharModelConfig, CharacterModel, Checkpoint, CheckpointFormat,
    CheckpointLoadOptions, CheckpointMetadata, CheckpointValue, ComputeDevice, ContextualEmbedder,
    DType, DeepBiaffineConfig, DeepBiaffineScorer, DeterministicRng, Dropout, Embedding,
    ExecutionMode, HighwayLstm, HighwayLstmConfig, InitStrategy, Linear, LoraAdapter, LstmState,
    Param, ParamStore, Pretrain, Tensor, WordDropout, chuliu_edmonds_one_root,
    pack_padded_sequence, pad_packed_sequence,
};

use crate::common::{
    ConfigReader, WordVocabAdapter, cross_entropy_with_ignore_sum, extract_multi_vocab,
    extract_word_vocab_with_ignore, load_model_bundle, log_sigmoid,
    multi_vocab_to_checkpoint_value, new_param_store, save_model_bundle, sort_by_length_desc,
    unsort_vec, usize_slice_to_u32_tensor,
};
use crate::depparse::head_constraints::{
    DEFAULT_MAX_CONSTRAINT_ITERATIONS, resolve_head_constraint_violations,
};
use crate::pos::{
    encode_char_tensor, encode_pretrain_ids, load_optional_bert_lora, pad_sentence_tensors,
};

fn normalize_parser_packed_lstm_key(key: &str) -> Option<String> {
    let rest = key.strip_prefix("parserlstm.lstm.")?;
    let (layer_idx, after_idx) = rest.split_once('.')?;
    if !layer_idx.is_empty()
        && layer_idx.bytes().all(|b| b.is_ascii_digit())
        && let Some(param) = after_idx.strip_prefix("lstm.")
    {
        return Some(format!("parserlstm.lstm.{layer_idx}.{param}"));
    }
    None
}

/// Canonical model kind tag written to `safetensors` bundles for dependency parsers.
pub const DEPPARSE_MODEL_KIND: &str = "depparse";

// DD:DQ-263 — Marks DepparseWordInput #[non_exhaustive] while retaining DepparseWordInput::new.
/// Per-word input annotations fed into [`DepparseModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DepparseWordInput {
    /// Surface word text.
    pub text: String,
    /// Word lemma (use `"_"` or surface text if absent).
    pub lemma: String,
    /// Universal POS tag (use `"_"` if absent).
    pub upos: String,
    /// Language-specific XPOS tag (use `"_"` if absent).
    pub xpos: String,
    /// Morphological features string (use `"_"` if absent).
    pub feats: String,
}

impl DepparseWordInput {
    /// Creates a [`DepparseWordInput`] from word surface text and optional annotations.
    pub fn new(
        text: impl Into<String>,
        lemma: Option<&str>,
        upos: Option<&str>,
        xpos: Option<&str>,
        feats: Option<&str>,
    ) -> Self {
        let text = text.into();
        Self {
            lemma: lemma.unwrap_or("_").to_string(),
            upos: upos.unwrap_or("_").to_string(),
            xpos: xpos.unwrap_or("_").to_string(),
            feats: feats.unwrap_or("_").to_string(),
            text,
        }
    }
}

/// Gold dependency arc (`head`, `deprel`) for a single real word (`1..=n_words`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepparseGoldArc {
    /// 0-based head index (`0` = ROOT, `1..=n_words` = governor word).
    pub head: usize,
    /// Universal Dependencies relation string (e.g., `"root"`, `"nsubj"`).
    pub deprel: String,
}

// DD:DQ-263 — Marks DepparsePrediction #[non_exhaustive] for SemVer-safe output evolution.
/// Decoded dependency arc (`head`, `deprel`) for a single real word.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DepparsePrediction {
    /// 0-based head index (`0` = ROOT, `1..=n_words` = governor word).
    pub head: usize,
    /// Universal Dependencies relation label.
    pub deprel: String,
}

// DD:DQ-263 — Marks DepparseBatchScores #[non_exhaustive] for SemVer-safe output evolution.
/// Raw padded graph scores returned by [`DepparseModel::forward`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DepparseBatchScores {
    /// Unlabeled arc log-probabilities `[B, max_len, max_len]` (`log_softmax(dim = 2)` after diagonal `-inf` mask).
    pub unlabeled_log_probs: Tensor,
    /// Raw dependency relation logits `[B, max_len, max_len, num_relations]`.
    pub deprel_scores: Tensor,
    /// Sentence lengths **including** the virtual `ROOT` node (`n_words + 1`) in original input order.
    pub sent_lens: Vec<usize>,
}

/// Hyperparameter configuration for [`DepparseModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DepparseConfig {
    /// Language or treebank shorthand.
    pub lang: String,
    /// Frequent word and lemma embedding dimension (`0` disables both, default `75`).
    pub word_emb_dim: usize,
    /// POS/XPOS/FEATS embedding dimension (`0` disables all tag embeddings, default `50`).
    pub tag_emb_dim: usize,
    /// Whether to include `upos_emb` (default `true`).
    pub use_upos: bool,
    /// Whether to include `xpos_emb` (default `true`).
    pub use_xpos: bool,
    /// Whether to include `ufeats_emb` (default `true`).
    pub use_ufeats: bool,
    /// Upstream `v1.15.1` compatibility toggle (`depparse/model.py` line 200).
    ///
    /// When `true` (default), concatenates `pos_emb` a second time for exact upstream `.pt`
    /// weight parity. When `false`, concatenates the actual summed `ufeats_emb` vectors.
    pub compat_duplicate_pos_for_ufeats: bool,
    /// Whether pretrained word embeddings (`trans_pretrained`) are enabled (default `false`).
    pub pretrain: bool,
    /// Pretrained embedding input dimension (`0` if `pretrain == false`, default `0`).
    pub pretrain_emb_dim: usize,
    /// Projected dimension for `trans_pretrained` and `trans_char` (default `125`).
    pub transformed_dim: usize,
    /// Whether character-level representations (`CharacterModel` or `CharLm`) are enabled (default `true`).
    pub char: bool,
    /// Character embedding dimension for [`CharacterModel`] (default `100`).
    pub char_emb_dim: usize,
    /// Character LSTM hidden dimension (default `400`).
    pub char_hidden_dim: usize,
    /// Number of character LSTM layers (default `1`).
    pub char_num_layers: usize,
    /// Character LSTM recurrent dropout probability (default `0.0`).
    pub char_rec_dropout: f64,
    /// Whether forward + backward [`CharLm`] replaces [`CharacterModel`] (default `false`).
    pub charlm: bool,
    /// Hidden dimension of an attached contextual embedder (`0` disables contextual input).
    pub bert_hidden_dim: usize,
    /// Number of contextual layers mixed by `bert_layer_mix` (`0` disables `bert_layer_mix`).
    pub bert_hidden_layers: usize,
    /// Highway-LSTM hidden dimension per direction (default `400`).
    pub hidden_dim: usize,
    /// Number of stacked Highway-LSTM layers (default `3`).
    pub num_layers: usize,
    /// Deep biaffine hidden projection dimension (default `400`).
    pub deep_biaff_hidden_dim: usize,
    /// Intermediate arc embedding width used when `use_arc_embedding == true` (default `160`).
    pub deep_biaff_output_dim: usize,
    /// Whether to use shared `arc_embedding` + linear heads instead of independent `unlabeled`/`deprel` scorers (default `false`).
    pub use_arc_embedding: bool,
    /// Whether to enable the auxiliary `linearization` biaffine scorer (default `true`).
    pub linearization: bool,
    /// Whether to enable the auxiliary `distance` biaffine scorer (default `true`).
    pub distance: bool,
    /// Whether to run `v1.15.1` singleton-group head constraint repair (`subj`, `subj_outer`, `obj`, default `true`).
    pub resolve_head_constraints: bool,
    /// Maximum CLE repair rounds when `resolve_head_constraints == true` (default `5`).
    pub max_constraint_iterations: usize,
    /// Whether to enforce `head == 0 <=> deprel == "root"` on decoded trees for Level-2 UD validity (default `true`).
    pub enforce_root_deprel: bool,
    /// Dropout probability (default `0.5`).
    pub dropout: f64,
    /// Variational recurrent dropout probability for Highway-LSTM (default `0.0`).
    pub rec_dropout: f64,
    /// Token-level word dropout probability (default `0.33`).
    pub word_dropout: f64,
    /// Maximum minibatch size (sentences) for [`DepparseProcessor`](crate::depparse::DepparseProcessor) (default `64`).
    pub batch_size: usize,
    /// Optional maximum token budget per minibatch (`0` disables token budget, default `5000`).
    pub max_batch_tokens: usize,
}

impl Default for DepparseConfig {
    fn default() -> Self {
        Self {
            lang: String::new(),
            word_emb_dim: 75,
            tag_emb_dim: 50,
            use_upos: true,
            use_xpos: true,
            use_ufeats: true,
            compat_duplicate_pos_for_ufeats: true,
            pretrain: false,
            pretrain_emb_dim: 0,
            transformed_dim: 125,
            char: true,
            char_emb_dim: 100,
            char_hidden_dim: 400,
            char_num_layers: 1,
            char_rec_dropout: 0.0,
            charlm: false,
            bert_hidden_dim: 0,
            bert_hidden_layers: 0,
            hidden_dim: 400,
            num_layers: 3,
            deep_biaff_hidden_dim: 400,
            deep_biaff_output_dim: 160,
            use_arc_embedding: false,
            linearization: true,
            distance: true,
            resolve_head_constraints: true,
            max_constraint_iterations: DEFAULT_MAX_CONSTRAINT_ITERATIONS,
            enforce_root_deprel: true,
            dropout: 0.5,
            rec_dropout: 0.0,
            word_dropout: 0.33,
            batch_size: 64,
            max_batch_tokens: 5000,
        }
    }
}

impl DepparseConfig {
    /// Creates a compact configuration with deterministic defaults.
    pub fn new(lang: impl Into<String>, hidden_dim: usize) -> Self {
        Self {
            lang: lang.into(),
            hidden_dim,
            ..Self::default()
        }
    }

    /// Validates all hyperparameter bounds, returning [`StanzaError::Model`] (`E406`) on invalid entries.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0 || self.num_layers == 0 || self.deep_biaff_hidden_dim == 0 {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "hidden_dim, num_layers, and deep_biaff_hidden_dim must be positive",
            ));
        }
        if self.use_arc_embedding && self.deep_biaff_output_dim == 0 {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "deep_biaff_output_dim must be positive when use_arc_embedding is true",
            ));
        }
        if self.pretrain && self.transformed_dim == 0 {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "transformed_dim must be positive when pretrain is enabled",
            ));
        }
        if self.char
            && self.char_emb_dim > 0
            && !self.charlm
            && (self.char_hidden_dim == 0 || self.char_num_layers == 0 || self.transformed_dim == 0)
        {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "char_hidden_dim, char_num_layers, and transformed_dim must be positive when CharacterModel is enabled",
            ));
        }
        for (name, p) in [
            ("dropout", self.dropout),
            ("rec_dropout", self.rec_dropout),
            ("word_dropout", self.word_dropout),
            ("char_rec_dropout", self.char_rec_dropout),
        ] {
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(StanzaError::model(
                    DEPPARSE_MODEL_KIND,
                    format!("{name} must be in [0.0, 1.0), got {p}"),
                ));
            }
        }
        if self.batch_size == 0 {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "batch_size must be positive",
            ));
        }
        Ok(())
    }

    /// Parses a [`DepparseConfig`] from checkpoint hyperparameter metadata.
    pub fn from_checkpoint_map(map: &BTreeMap<String, CheckpointValue>) -> Result<Self> {
        let r = ConfigReader::new(DEPPARSE_MODEL_KIND, map);
        let cfg = Self {
            lang: r.str_or("lang", "")?.to_string(),
            word_emb_dim: r.usize_or("word_emb_dim", 75)?,
            tag_emb_dim: r.usize_or("tag_emb_dim", 50)?,
            use_upos: r.bool_or("use_upos", true)?,
            use_xpos: r.bool_or("use_xpos", true)?,
            use_ufeats: r.bool_or("use_ufeats", true)?,
            compat_duplicate_pos_for_ufeats: r.bool_or("compat_duplicate_pos_for_ufeats", true)?,
            pretrain: r.bool_or("pretrain", false)?,
            pretrain_emb_dim: r.usize_or("pretrain_emb_dim", 0)?,
            transformed_dim: r.usize_or("transformed_dim", 125)?,
            char: r.bool_or("char", true)?,
            char_emb_dim: r.usize_or("char_emb_dim", 100)?,
            char_hidden_dim: r.usize_or("char_hidden_dim", 400)?,
            char_num_layers: r.usize_or("char_num_layers", 1)?,
            char_rec_dropout: r.f64_or("char_rec_dropout", 0.0)?,
            charlm: r.bool_or("charlm", false)?,
            bert_hidden_dim: r.usize_or("bert_hidden_dim", 0)?,
            bert_hidden_layers: r.usize_or("bert_hidden_layers", 0)?,
            hidden_dim: r.usize_or("hidden_dim", 400)?,
            num_layers: r.usize_or("num_layers", 3)?,
            deep_biaff_hidden_dim: r.usize_or("deep_biaff_hidden_dim", 400)?,
            deep_biaff_output_dim: r.usize_or("deep_biaff_output_dim", 160)?,
            use_arc_embedding: r.bool_or("use_arc_embedding", false)?,
            linearization: r.bool_or("linearization", true)?,
            distance: r.bool_or("distance", true)?,
            resolve_head_constraints: r.bool_or("resolve_head_constraints", true)?,
            max_constraint_iterations: r.usize_or(
                "max_constraint_iterations",
                DEFAULT_MAX_CONSTRAINT_ITERATIONS,
            )?,
            enforce_root_deprel: r.bool_or("enforce_root_deprel", true)?,
            dropout: r.f64_or("dropout", 0.5)?,
            rec_dropout: r.f64_or("rec_dropout", 0.0)?,
            word_dropout: r.f64_or("word_dropout", 0.33)?,
            batch_size: r.usize_or("batch_size", 64)?,
            max_batch_tokens: r.usize_or("max_batch_tokens", 5000)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration into a checkpoint hyperparameter map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "lang".to_string(),
            CheckpointValue::String(self.lang.clone()),
        );
        map.insert(
            "word_emb_dim".to_string(),
            CheckpointValue::Int(self.word_emb_dim as i64),
        );
        map.insert(
            "tag_emb_dim".to_string(),
            CheckpointValue::Int(self.tag_emb_dim as i64),
        );
        map.insert("use_upos".to_string(), CheckpointValue::Bool(self.use_upos));
        map.insert("use_xpos".to_string(), CheckpointValue::Bool(self.use_xpos));
        map.insert(
            "use_ufeats".to_string(),
            CheckpointValue::Bool(self.use_ufeats),
        );
        map.insert(
            "compat_duplicate_pos_for_ufeats".to_string(),
            CheckpointValue::Bool(self.compat_duplicate_pos_for_ufeats),
        );
        map.insert("pretrain".to_string(), CheckpointValue::Bool(self.pretrain));
        map.insert(
            "pretrain_emb_dim".to_string(),
            CheckpointValue::Int(self.pretrain_emb_dim as i64),
        );
        map.insert(
            "transformed_dim".to_string(),
            CheckpointValue::Int(self.transformed_dim as i64),
        );
        map.insert("char".to_string(), CheckpointValue::Bool(self.char));
        map.insert(
            "char_emb_dim".to_string(),
            CheckpointValue::Int(self.char_emb_dim as i64),
        );
        map.insert(
            "char_hidden_dim".to_string(),
            CheckpointValue::Int(self.char_hidden_dim as i64),
        );
        map.insert(
            "char_num_layers".to_string(),
            CheckpointValue::Int(self.char_num_layers as i64),
        );
        map.insert(
            "char_rec_dropout".to_string(),
            CheckpointValue::Float(self.char_rec_dropout),
        );
        map.insert("charlm".to_string(), CheckpointValue::Bool(self.charlm));
        map.insert(
            "bert_hidden_dim".to_string(),
            CheckpointValue::Int(self.bert_hidden_dim as i64),
        );
        map.insert(
            "bert_hidden_layers".to_string(),
            CheckpointValue::Int(self.bert_hidden_layers as i64),
        );
        map.insert(
            "hidden_dim".to_string(),
            CheckpointValue::Int(self.hidden_dim as i64),
        );
        map.insert(
            "num_layers".to_string(),
            CheckpointValue::Int(self.num_layers as i64),
        );
        map.insert(
            "deep_biaff_hidden_dim".to_string(),
            CheckpointValue::Int(self.deep_biaff_hidden_dim as i64),
        );
        map.insert(
            "deep_biaff_output_dim".to_string(),
            CheckpointValue::Int(self.deep_biaff_output_dim as i64),
        );
        map.insert(
            "use_arc_embedding".to_string(),
            CheckpointValue::Bool(self.use_arc_embedding),
        );
        map.insert(
            "linearization".to_string(),
            CheckpointValue::Bool(self.linearization),
        );
        map.insert("distance".to_string(), CheckpointValue::Bool(self.distance));
        map.insert(
            "resolve_head_constraints".to_string(),
            CheckpointValue::Bool(self.resolve_head_constraints),
        );
        map.insert(
            "max_constraint_iterations".to_string(),
            CheckpointValue::Int(self.max_constraint_iterations as i64),
        );
        map.insert(
            "enforce_root_deprel".to_string(),
            CheckpointValue::Bool(self.enforce_root_deprel),
        );
        map.insert("dropout".to_string(), CheckpointValue::Float(self.dropout));
        map.insert(
            "rec_dropout".to_string(),
            CheckpointValue::Float(self.rec_dropout),
        );
        map.insert(
            "word_dropout".to_string(),
            CheckpointValue::Float(self.word_dropout),
        );
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        map.insert(
            "max_batch_tokens".to_string(),
            CheckpointValue::Int(self.max_batch_tokens as i64),
        );
        map
    }
}

#[derive(Debug, Clone)]
enum XposEmb {
    Single(Embedding),
    Composite(Vec<Embedding>),
}

#[derive(Debug, Clone)]
enum ParserHeads {
    Direct {
        unlabeled: DeepBiaffineScorer,
        deprel: DeepBiaffineScorer,
    },
    ArcEmbedding {
        arc_embedding: DeepBiaffineScorer,
        unlabeled_linear: Linear,
        deprel_linear_1: Linear,
        deprel_linear_4: Linear,
    },
}

/// Deep biaffine dependency parser matching `stanza/models/depparse/model.py` (`v1.15.1`).
pub struct DepparseModel {
    config: DepparseConfig,
    vocab: MultiVocab,
    word_vocab: WordVocabAdapter,
    lemma_vocab: Vocab,
    upos_vocab: Vocab,
    xpos_vocab: VocabEntry,
    feats_vocab: CompositeVocab,
    deprel_vocab: Vocab,
    char_vocab: Option<CharVocab>,
    num_relations: usize,
    store: ParamStore,
    device: ComputeDevice,
    word_emb: Option<Embedding>,
    lemma_emb: Option<Embedding>,
    upos_emb: Option<Embedding>,
    xpos_emb: Option<XposEmb>,
    ufeats_emb: Vec<Embedding>,
    pretrain: Option<Arc<Pretrain>>,
    trans_pretrained: Option<Linear>,
    charmodel: Option<CharacterModel>,
    trans_char: Option<Linear>,
    charmodel_forward: Option<Arc<CharLm>>,
    charmodel_backward: Option<Arc<CharLm>>,
    bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    bert_layer_mix: Option<Linear>,
    lora_adapter: Option<LoraAdapter>,
    drop_replacement: Param,
    parserlstm: HighwayLstm,
    parserlstm_h_init: Param,
    parserlstm_c_init: Param,
    heads: ParserHeads,
    linearization: Option<DeepBiaffineScorer>,
    distance: Option<DeepBiaffineScorer>,
    drop: Dropout,
    worddrop: WordDropout,
}

impl fmt::Debug for DepparseModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DepparseModel")
            .field("config", &self.config)
            .field("num_relations", &self.num_relations)
            .field("device", &self.device)
            .field("has_pretrain", &self.pretrain.is_some())
            .field("has_charmodel", &self.charmodel.is_some())
            .field(
                "has_charlm",
                &(self.charmodel_forward.is_some() && self.charmodel_backward.is_some()),
            )
            .field("has_bert_embedder", &self.bert_embedder.is_some())
            .field("has_lora_adapter", &self.lora_adapter.is_some())
            .finish()
    }
}

impl DepparseModel {
    /// Constructs a freshly initialized [`DepparseModel`] from `config`, `vocab`, and optional
    /// auxiliary modules (`pretrain`, forward/backward `CharLm`, contextual embedder).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut config: DepparseConfig,
        vocab: MultiVocab,
        word_ignore: Vec<String>,
        pretrain: Option<Arc<Pretrain>>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if let Some(pt) = &pretrain {
            config.pretrain = true;
            config.pretrain_emb_dim = pt.emb_dim();
        }
        if let Some(bert) = &bert_embedder {
            config.bert_hidden_dim = bert.hidden_size();
        }
        config.validate()?;

        let word_base = require_base_vocab(&vocab, "word")?;
        let word_vocab = WordVocabAdapter::new(word_base, word_ignore);
        let lemma_vocab = require_base_vocab(&vocab, "lemma")?;
        let upos_vocab = require_base_vocab(&vocab, "upos")?;
        let xpos_vocab = vocab
            .get("xpos")
            .ok_or_else(|| {
                StanzaError::model(DEPPARSE_MODEL_KIND, "MultiVocab missing 'xpos' entry")
            })?
            .clone();
        let feats_vocab = require_composite_vocab(&vocab, "feats")?;
        let deprel_vocab = require_base_vocab(&vocab, "deprel")?;
        let prefix_len = VOCAB_PREFIX.len();
        if deprel_vocab.len() <= prefix_len {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "deprel vocabulary must contain at least one relation beyond VOCAB_PREFIX",
            ));
        }
        let num_relations = deprel_vocab.len() - prefix_len;

        let char_vocab = match vocab.get("char") {
            Some(VocabEntry::Char(c)) => Some(c.clone()),
            Some(VocabEntry::Base(v)) => Some(CharVocab::from_vocab(v.clone())),
            _ => None,
        };

        let store = new_param_store(&device);
        let root = store.scope("");
        let dtype = root.default_dtype();

        let mut input_size = 0usize;

        let (word_emb, lemma_emb) = if config.word_emb_dim > 0 {
            input_size += config.word_emb_dim * 2;
            (
                Some(Embedding::new(
                    &root.push("word_emb"),
                    word_vocab.len(),
                    config.word_emb_dim,
                    Some(PAD_ID),
                    rng,
                )?),
                Some(Embedding::new(
                    &root.push("lemma_emb"),
                    lemma_vocab.len(),
                    config.word_emb_dim,
                    Some(PAD_ID),
                    rng,
                )?),
            )
        } else {
            (None, None)
        };

        let mut upos_emb = None;
        let mut xpos_emb = None;
        let mut ufeats_emb = Vec::new();
        if config.tag_emb_dim > 0 {
            if config.use_upos {
                upos_emb = Some(Embedding::new(
                    &root.push("upos_emb"),
                    upos_vocab.len(),
                    config.tag_emb_dim,
                    Some(PAD_ID),
                    rng,
                )?);
            }
            if config.use_xpos {
                match &xpos_vocab {
                    VocabEntry::Base(v) => {
                        xpos_emb = Some(XposEmb::Single(Embedding::new(
                            &root.push("xpos_emb"),
                            v.len(),
                            config.tag_emb_dim,
                            Some(PAD_ID),
                            rng,
                        )?));
                    }
                    VocabEntry::Composite(comp) => {
                        let scope = root.push("xpos_emb");
                        let mut embs = Vec::with_capacity(comp.len());
                        for (i, slot_len) in comp.lens().into_iter().enumerate() {
                            embs.push(Embedding::new(
                                &scope.push(&i.to_string()),
                                slot_len,
                                config.tag_emb_dim,
                                Some(PAD_ID),
                                rng,
                            )?);
                        }
                        xpos_emb = Some(XposEmb::Composite(embs));
                    }
                    _ => {
                        return Err(StanzaError::model(
                            DEPPARSE_MODEL_KIND,
                            "unsupported vocab entry kind for 'xpos'",
                        ));
                    }
                }
            }
            if config.use_upos || config.use_xpos {
                input_size += config.tag_emb_dim;
            }
            if config.use_ufeats {
                let scope = root.push("ufeats_emb");
                for (i, slot_len) in feats_vocab.lens().into_iter().enumerate() {
                    ufeats_emb.push(Embedding::new(
                        &scope.push(&i.to_string()),
                        slot_len,
                        config.tag_emb_dim,
                        Some(PAD_ID),
                        rng,
                    )?);
                }
                input_size += config.tag_emb_dim;
            }
        }

        let mut charmodel = None;
        let mut trans_char = None;
        if config.char && config.char_emb_dim > 0 {
            if config.charlm {
                let fwd = forward_charlm.as_ref().ok_or_else(|| {
                    StanzaError::model(
                        DEPPARSE_MODEL_KIND,
                        "DepparseConfig has charlm=true but forward CharLm was not provided",
                    )
                })?;
                let bwd = backward_charlm.as_ref().ok_or_else(|| {
                    StanzaError::model(
                        DEPPARSE_MODEL_KIND,
                        "DepparseConfig has charlm=true but backward CharLm was not provided",
                    )
                })?;
                input_size += fwd.hidden_dim() + bwd.hidden_dim();
            } else {
                let cv = char_vocab.as_ref().ok_or_else(|| {
                    StanzaError::model(
                        DEPPARSE_MODEL_KIND,
                        "MultiVocab missing 'char' entry required by CharacterModel",
                    )
                })?;
                let cm_cfg =
                    CharModelConfig::new(cv.len(), config.char_emb_dim, config.char_hidden_dim)
                        .with_char_num_layers(config.char_num_layers)
                        .with_dropout(config.dropout)
                        .with_rec_dropout(config.char_rec_dropout)
                        .with_bidirectional(false)
                        .with_attention(true)
                        .with_padding_idx(Some(PAD_ID));
                let cm = CharacterModel::new(&root.push("charmodel"), cm_cfg, rng)?;
                let tc = Linear::new(
                    &root.push("trans_char"),
                    cm.output_dim(),
                    config.transformed_dim,
                    false,
                    rng,
                )?;
                input_size += config.transformed_dim;
                charmodel = Some(cm);
                trans_char = Some(tc);
            }
        }

        let bert_layer_mix = if config.bert_hidden_dim > 0 {
            input_size += config.bert_hidden_dim;
            if config.bert_hidden_layers > 0 {
                Some(Linear::new_with_init(
                    &root.push("bert_layer_mix"),
                    config.bert_hidden_layers,
                    1,
                    false,
                    InitStrategy::Zeros,
                    InitStrategy::Zeros,
                    rng,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let trans_pretrained = if config.pretrain {
            let pt_dim = if let Some(pt) = &pretrain {
                pt.emb_dim()
            } else if config.pretrain_emb_dim > 0 {
                config.pretrain_emb_dim
            } else {
                return Err(StanzaError::model(
                    DEPPARSE_MODEL_KIND,
                    "DepparseConfig has pretrain=true but neither Pretrain nor pretrain_emb_dim was provided",
                ));
            };
            input_size += config.transformed_dim;
            Some(Linear::new(
                &root.push("trans_pretrained"),
                pt_dim,
                config.transformed_dim,
                false,
                rng,
            )?)
        } else {
            None
        };

        if input_size == 0 {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "DepparseModel requires at least one enabled input channel",
            ));
        }

        let hlstm_cfg = HighwayLstmConfig::new(input_size, config.hidden_dim)
            .with_num_layers(config.num_layers)
            .with_batch_first(true)
            .with_bidirectional(true)
            .with_dropout(config.dropout)
            .with_rec_dropout(config.rec_dropout)
            .with_highway_activation(Some(Activation::Tanh));
        let parserlstm = HighwayLstm::new(&root.push("parserlstm"), hlstm_cfg, rng)?;

        let drop_rep_std = 1.0 / (input_size as f64).sqrt();
        let drop_replacement =
            root.get_or_init("drop_replacement", [input_size], dtype, true, |s, dt, d| {
                InitStrategy::Normal {
                    mean: 0.0,
                    std: drop_rep_std,
                }
                .initialize_tensor(s, dt, d, rng)
            })?;
        let init_shape = [2 * config.num_layers, 1, config.hidden_dim];
        let parserlstm_h_init =
            root.get_or_init("parserlstm_h_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let parserlstm_c_init =
            root.get_or_init("parserlstm_c_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;

        let lstm_out_dim = config.hidden_dim * 2;
        let heads = if config.use_arc_embedding {
            let arc_cfg = DeepBiaffineConfig::new(
                lstm_out_dim,
                lstm_out_dim,
                config.deep_biaff_hidden_dim,
                config.deep_biaff_output_dim,
            )
            .with_dropout(config.dropout)
            .with_pairwise(true);
            let arc_embedding = DeepBiaffineScorer::new(&root.push("arc_embedding"), arc_cfg, rng)?;
            let unlabeled_linear = Linear::new(
                &root.push("unlabeled_linear").push("1"),
                config.deep_biaff_output_dim,
                1,
                true,
                rng,
            )?;
            let deprel_linear_1 = Linear::new(
                &root.push("deprel_linear").push("1"),
                config.deep_biaff_output_dim,
                config.deep_biaff_output_dim * 2,
                true,
                rng,
            )?;
            let deprel_linear_4 = Linear::new(
                &root.push("deprel_linear").push("4"),
                config.deep_biaff_output_dim * 2,
                num_relations,
                true,
                rng,
            )?;
            ParserHeads::ArcEmbedding {
                arc_embedding,
                unlabeled_linear,
                deprel_linear_1,
                deprel_linear_4,
            }
        } else {
            let unl_cfg = DeepBiaffineConfig::new(
                lstm_out_dim,
                lstm_out_dim,
                config.deep_biaff_hidden_dim,
                1,
            )
            .with_dropout(config.dropout)
            .with_pairwise(true);
            let dep_cfg = DeepBiaffineConfig::new(
                lstm_out_dim,
                lstm_out_dim,
                config.deep_biaff_hidden_dim,
                num_relations,
            )
            .with_dropout(config.dropout)
            .with_pairwise(true);
            ParserHeads::Direct {
                unlabeled: DeepBiaffineScorer::new(&root.push("unlabeled"), unl_cfg, rng)?,
                deprel: DeepBiaffineScorer::new(&root.push("deprel"), dep_cfg, rng)?,
            }
        };

        let linearization = if config.linearization {
            let lin_cfg = DeepBiaffineConfig::new(
                lstm_out_dim,
                lstm_out_dim,
                config.deep_biaff_hidden_dim,
                1,
            )
            .with_dropout(config.dropout)
            .with_pairwise(true);
            Some(DeepBiaffineScorer::new(
                &root.push("linearization"),
                lin_cfg,
                rng,
            )?)
        } else {
            None
        };

        let distance = if config.distance {
            let dist_cfg = DeepBiaffineConfig::new(
                lstm_out_dim,
                lstm_out_dim,
                config.deep_biaff_hidden_dim,
                1,
            )
            .with_dropout(config.dropout)
            .with_pairwise(true);
            Some(DeepBiaffineScorer::new(
                &root.push("distance"),
                dist_cfg,
                rng,
            )?)
        } else {
            None
        };

        let drop = Dropout::new(config.dropout)?;
        let worddrop = WordDropout::new(config.word_dropout)?;

        Ok(Self {
            config,
            vocab,
            word_vocab,
            lemma_vocab,
            upos_vocab,
            xpos_vocab,
            feats_vocab,
            deprel_vocab,
            char_vocab,
            num_relations,
            store,
            device,
            word_emb,
            lemma_emb,
            upos_emb,
            xpos_emb,
            ufeats_emb,
            pretrain,
            trans_pretrained,
            charmodel,
            trans_char,
            charmodel_forward: forward_charlm,
            charmodel_backward: backward_charlm,
            bert_embedder,
            bert_layer_mix,
            lora_adapter: None,
            drop_replacement,
            parserlstm,
            parserlstm_h_init,
            parserlstm_c_init,
            heads,
            linearization,
            distance,
            drop,
            worddrop,
        })
    }

    /// Reconstructs a [`DepparseModel`] from a loaded [`Checkpoint`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint(
        checkpoint: &Checkpoint,
        pretrain: Option<Arc<Pretrain>>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        lora_adapter: Option<LoraAdapter>,
        device: ComputeDevice,
    ) -> Result<Self> {
        let mut config = DepparseConfig::from_checkpoint_map(&checkpoint.metadata.config)?;
        let (vocab, word_ignore) = resolve_depparse_vocab(checkpoint)?;

        if config.pretrain && config.pretrain_emb_dim == 0 {
            if let Some(pt) = &pretrain {
                config.pretrain_emb_dim = pt.emb_dim();
            } else if let Some(t) = checkpoint.tensors.get("trans_pretrained.weight") {
                let dims = t.dims();
                if dims.len() == 2 {
                    config.pretrain_emb_dim = dims[1];
                }
            }
        }

        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new(
            config,
            vocab,
            word_ignore,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            device,
            &mut rng,
        )?;

        let mut loadable = BTreeMap::new();
        for (k, v) in &checkpoint.tensors {
            if k == "pretrained_emb.weight"
                || k.starts_with("charmodel_forward.")
                || k.starts_with("charmodel_backward.")
                || k.starts_with("bert_model.")
            {
                continue;
            }
            let target_key = normalize_parser_packed_lstm_key(k).unwrap_or_else(|| k.clone());
            if loadable.insert(target_key.clone(), v.clone()).is_some() {
                return Err(StanzaError::model(
                    DEPPARSE_MODEL_KIND,
                    format!(
                        "duplicate depparse state_dict key '{target_key}' produced during PackedLSTM key normalization"
                    ),
                ));
            }
        }
        model.store.load_tensors(&loadable, true)?;
        model.lora_adapter = lora_adapter;
        Ok(model)
    }

    /// Loads a [`DepparseModel`] from a canonical `safetensors` bundle, PyTorch ZIP `.pt`,
    /// or legacy sequential `.pt` file, performing a second-pass `'bert_lora'` load when present.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
        pretrain: Option<Arc<Pretrain>>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let ckpt = load_model_bundle(path_ref, &device, options)?;
        let lora_adapter = load_optional_bert_lora(path_ref, &ckpt, &device, options)?;
        Self::from_checkpoint(
            &ckpt,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            lora_adapter,
            device,
        )
    }

    /// Exports this parser's parameters, configuration, and vocabularies as a [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut metadata = CheckpointMetadata::new().with_model_kind(DEPPARSE_MODEL_KIND);
        metadata.config = self.config.to_checkpoint_map();
        let mut extras = BTreeMap::new();
        extras.insert(
            "vocab".to_string(),
            multi_vocab_to_checkpoint_value(&self.vocab),
        );
        if !self.word_vocab.ignore().is_empty() {
            extras.insert(
                "word_ignore".to_string(),
                CheckpointValue::List(
                    self.word_vocab
                        .ignore()
                        .iter()
                        .cloned()
                        .map(CheckpointValue::String)
                        .collect(),
                ),
            );
        }
        metadata.extras = extras;

        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(metadata);
        for (name, tensor) in self.store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        Ok(ckpt.with_vocab(self.vocab.clone()))
    }

    /// Saves this parser into a canonical layer-5 `safetensors` bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let mut extras = BTreeMap::new();
        if !self.word_vocab.ignore().is_empty() {
            extras.insert(
                "word_ignore".to_string(),
                CheckpointValue::List(
                    self.word_vocab
                        .ignore()
                        .iter()
                        .cloned()
                        .map(CheckpointValue::String)
                        .collect(),
                ),
            );
        }
        save_model_bundle(
            dir,
            DEPPARSE_MODEL_KIND,
            &self.store,
            self.config.to_checkpoint_map(),
            extras,
            Some(self.vocab.clone()),
        )
    }

    /// Returns the immutable [`DepparseConfig`].
    pub const fn config(&self) -> &DepparseConfig {
        &self.config
    }

    /// Returns the [`MultiVocab`] used by this parser.
    pub const fn vocab(&self) -> &MultiVocab {
        &self.vocab
    }

    /// Returns the underlying [`ParamStore`].
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the active [`ComputeDevice`].
    pub const fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the attached optional [`LoraAdapter`] loaded from `'bert_lora'`, if any.
    pub const fn lora_adapter(&self) -> Option<&LoraAdapter> {
        self.lora_adapter.as_ref()
    }

    /// Returns the optional `bert_layer_mix` projection layer when configured.
    pub const fn bert_layer_mix(&self) -> Option<&Linear> {
        self.bert_layer_mix.as_ref()
    }

    /// Attaches an optional [`LoraAdapter`] to this model.
    pub fn with_lora_adapter(mut self, adapter: Option<LoraAdapter>) -> Self {
        self.lora_adapter = adapter;
        self
    }

    /// Runs a stateless inference forward pass (`ExecutionMode::Eval`), returning diagonal-masked
    /// `log_softmax(dim = 2)` arc scores and raw `deprel` logits.
    pub fn forward(&self, sentences: &[Vec<DepparseWordInput>]) -> Result<DepparseBatchScores> {
        let (scores, _) = self.forward_internal(sentences, None, ExecutionMode::Eval, None)?;
        Ok(scores)
    }

    /// Decodes single-root Universal Dependencies trees via [`chuliu_edmonds_one_root`],
    /// optionally applying `resolve_head_constraints` and `enforce_root_deprel`.
    pub fn predict_trees(
        &self,
        sentences: &[Vec<DepparseWordInput>],
    ) -> Result<Vec<Vec<DepparsePrediction>>> {
        if sentences.is_empty() {
            return Ok(Vec::new());
        }
        let batch_scores = self.forward(sentences)?;
        let cpu = ComputeDevice::cpu();

        let unl_dims = batch_scores.unlabeled_log_probs.dims();
        let max_len = unl_dims[1];
        let unl_flat = batch_scores
            .unlabeled_log_probs
            .to_device(&cpu)?
            .to_dtype(DType::F64)?
            .to_vec_f64()?;

        let dep_log_probs = batch_scores.deprel_scores.log_softmax(3)?;
        let dep_flat = dep_log_probs
            .to_device(&cpu)?
            .to_dtype(DType::F64)?
            .to_vec_f64()?;
        let num_rel = self.num_relations;
        let prefix_len = VOCAB_PREFIX.len();

        let root_raw_id = if self.config.enforce_root_deprel && self.deprel_vocab.contains("root") {
            let vid = self.deprel_vocab.unit2id("root");
            vid.checked_sub(prefix_len)
        } else {
            None
        };

        let mut all_trees = Vec::with_capacity(sentences.len());
        for (b, &sent_len) in batch_scores.sent_lens.iter().enumerate() {
            let mut score_mat = vec![vec![0.0f64; sent_len]; sent_len];
            for (dep, row) in score_mat.iter_mut().enumerate() {
                for (head, slot) in row.iter_mut().enumerate() {
                    let idx = (b * max_len + dep) * max_len + head;
                    *slot = unl_flat[idx];
                }
            }

            let mut label_mat = vec![vec![vec![0.0f64; num_rel]; sent_len]; sent_len];
            for (dep, dep_rows) in label_mat.iter_mut().enumerate() {
                for (head, label_row) in dep_rows.iter_mut().enumerate() {
                    let base = ((b * max_len + dep) * max_len + head) * num_rel;
                    label_row.copy_from_slice(&dep_flat[base..base + num_rel]);
                }
            }

            let init_tree = chuliu_edmonds_one_root(&score_mat)?;
            let (tree, mut raw_label_ids) = if self.config.resolve_head_constraints {
                resolve_head_constraint_violations(
                    &score_mat,
                    &label_mat,
                    init_tree,
                    &self.deprel_vocab,
                    self.config.max_constraint_iterations,
                )?
            } else {
                let mut ids = Vec::with_capacity(sent_len - 1);
                for (dep, &head) in init_tree.iter().enumerate().skip(1) {
                    let row = &label_mat[dep][head];
                    let mut best_r = 0usize;
                    let mut best_v = row[0];
                    for (r, &v) in row.iter().enumerate().skip(1) {
                        if v > best_v {
                            best_v = v;
                            best_r = r;
                        }
                    }
                    ids.push(best_r);
                }
                (init_tree, ids)
            };

            if let Some(root_r) = root_raw_id {
                for j in 1..sent_len {
                    let head = tree[j];
                    if head == 0 {
                        raw_label_ids[j - 1] = root_r;
                    } else if raw_label_ids[j - 1] == root_r && num_rel > 1 {
                        // Select the best non-root label for non-root attachments.
                        let row = &label_mat[j][head];
                        let mut best_r = None;
                        let mut best_v = f64::NEG_INFINITY;
                        for (r, &v) in row.iter().enumerate() {
                            if r == root_r {
                                continue;
                            }
                            if best_r.is_none() || v > best_v {
                                best_v = v;
                                best_r = Some(r);
                            }
                        }
                        if let Some(chosen) = best_r {
                            raw_label_ids[j - 1] = chosen;
                        }
                    }
                }
            }

            let mut sent_preds = Vec::with_capacity(sent_len - 1);
            for j in 1..sent_len {
                let head = tree[j];
                let deprel = self
                    .deprel_vocab
                    .id2unit(raw_label_ids[j - 1] + prefix_len)?
                    .to_string();
                sent_preds.push(DepparsePrediction { head, deprel });
            }
            all_trees.push(sent_preds);
        }

        Ok(all_trees)
    }

    /// Computes word-normalized 4-term differentiable training loss (`unlabeled` + `deprel` +
    /// optional `linearization` + optional `distance`, `ignore_index = -1`).
    pub fn forward_loss(
        &self,
        sentences: &[Vec<DepparseWordInput>],
        gold: &[Vec<DepparseGoldArc>],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        if sentences.len() != gold.len() {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                format!(
                    "depparse forward_loss sentence count ({}) does not match gold count ({})",
                    sentences.len(),
                    gold.len()
                ),
            ));
        }
        let (_, loss_opt) =
            self.forward_internal(sentences, Some(gold), ExecutionMode::Train, Some(rng))?;
        loss_opt.ok_or_else(|| {
            StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "depparse forward_loss did not produce a loss tensor",
            )
        })
    }

    fn forward_internal(
        &self,
        sentences: &[Vec<DepparseWordInput>],
        gold: Option<&[Vec<DepparseGoldArc>]>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<(DepparseBatchScores, Option<Tensor>)> {
        if sentences.is_empty() {
            return Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "DepparseModel::forward requires at least one sentence",
            ));
        }
        for (i, s) in sentences.iter().enumerate() {
            if s.is_empty() {
                return Err(StanzaError::model(
                    DEPPARSE_MODEL_KIND,
                    format!("DepparseModel::forward sentence {i} is empty"),
                ));
            }
        }

        let orig_sent_lens: Vec<usize> = sentences.iter().map(|s| s.len() + 1).collect();
        let indexed: Vec<usize> = (0..sentences.len()).collect();
        let (sorted_order, _) = sort_by_length_desc(indexed, |&idx| sentences[idx].len() + 1);
        let sorted_sents: Vec<&Vec<DepparseWordInput>> =
            sorted_order.iter().map(|&idx| &sentences[idx]).collect();
        let sorted_lens: Vec<usize> = sorted_sents.iter().map(|s| s.len() + 1).collect();
        let batch_size = sorted_sents.len();
        let max_len = sorted_lens[0]; // includes virtual ROOT at index 0

        // Exact upstream concatenation order (depparse/model.py::EmbeddingParser::embed):
        // 1. pretrain -> 2. word_emb, lemma_emb -> 3. pos_emb -> 4. ufeats/pos_emb -> 5. char/charlm -> 6. bert
        let mut packed_inputs = Vec::new();
        let mut reference_packed = None;

        if let Some(trans_pt) = &self.trans_pretrained {
            let pt = self.pretrain.as_ref().ok_or_else(|| {
                StanzaError::model(
                    DEPPARSE_MODEL_KIND,
                    "DepparseModel requires Pretrain embeddings when pretrain=true",
                )
            })?;
            let rooted_texts = build_rooted_word_texts(&sorted_sents, "<ROOT>");
            let pt_ids = encode_pretrain_ids(pt, &rooted_texts, max_len, &self.device)?;
            let pt_raw = pt
                .emb()
                .to_device(&self.device)?
                .index_select(&pt_ids.reshape([batch_size * max_len])?, 0)?
                .reshape([batch_size, max_len, pt.emb_dim()])?;
            let pt_proj = trans_pt.forward(&pt_raw, mode)?;
            let packed = pack_padded_sequence(&pt_proj, &sorted_lens, true, true)?;
            if reference_packed.is_none() {
                reference_packed = Some(packed.clone());
            }
            packed_inputs.push(packed.data().clone());
        }

        if let (Some(word_emb), Some(lemma_emb)) = (&self.word_emb, &self.lemma_emb) {
            let word_ids = self.encode_rooted_word_ids(&sorted_sents, max_len)?;
            let lemma_ids = self.encode_rooted_lemma_ids(&sorted_sents, max_len)?;
            let w_packed = pack_padded_sequence(
                &word_emb.forward(&word_ids, mode)?,
                &sorted_lens,
                true,
                true,
            )?;
            let l_packed = pack_padded_sequence(
                &lemma_emb.forward(&lemma_ids, mode)?,
                &sorted_lens,
                true,
                true,
            )?;
            if reference_packed.is_none() {
                reference_packed = Some(w_packed.clone());
            }
            packed_inputs.push(w_packed.data().clone());
            packed_inputs.push(l_packed.data().clone());
        }

        if self.config.tag_emb_dim > 0 {
            let mut pos_emb_acc: Option<Tensor> = None;
            if self.config.use_upos
                && let Some(upos_layer) = &self.upos_emb
            {
                let upos_ids = self.encode_rooted_upos_ids(&sorted_sents, max_len)?;
                pos_emb_acc = Some(upos_layer.forward(&upos_ids, mode)?);
            }
            if self.config.use_xpos
                && let Some(xpos_layer) = &self.xpos_emb
            {
                let xpos_t = self.forward_xpos_emb(xpos_layer, &sorted_sents, max_len, mode)?;
                pos_emb_acc = match pos_emb_acc {
                    Some(prev) => Some(prev.add(&xpos_t)?),
                    None => Some(xpos_t),
                };
            }

            let packed_pos = if let Some(pos_t) = pos_emb_acc {
                let p = pack_padded_sequence(&pos_t, &sorted_lens, true, true)?;
                if reference_packed.is_none() {
                    reference_packed = Some(p.clone());
                }
                packed_inputs.push(p.data().clone());
                Some(p)
            } else {
                None
            };

            if self.config.use_ufeats {
                let feats_t = self.forward_ufeats_emb(&sorted_sents, max_len, mode)?;
                let packed_feats = pack_padded_sequence(&feats_t, &sorted_lens, true, true)?;
                if reference_packed.is_none() {
                    reference_packed = Some(packed_feats.clone());
                }
                if self.config.compat_duplicate_pos_for_ufeats {
                    if let Some(p_pos) = &packed_pos {
                        packed_inputs.push(p_pos.data().clone());
                    } else {
                        packed_inputs.push(packed_feats.data().clone());
                    }
                } else {
                    packed_inputs.push(packed_feats.data().clone());
                }
            }
        }

        if self.config.char && self.config.char_emb_dim > 0 {
            if self.config.charlm {
                let fwd = self.charmodel_forward.as_ref().ok_or_else(|| {
                    StanzaError::model(DEPPARSE_MODEL_KIND, "missing forward CharLm")
                })?;
                let bwd = self.charmodel_backward.as_ref().ok_or_else(|| {
                    StanzaError::model(DEPPARSE_MODEL_KIND, "missing backward CharLm")
                })?;
                // Upstream depparse prepends "\n" as the neutral ROOT word for CharLm.
                let charlm_texts = build_rooted_word_texts(&sorted_sents, "\n");
                // DD:DQ-216 — Evaluate frozen CharLm in Eval mode to avoid dropout E404 and graph accumulation.
                let fwd_reps =
                    fwd.build_char_representation(&charlm_texts, ExecutionMode::Eval, None)?;
                let fwd_padded = pad_sentence_tensors(&fwd_reps, max_len, &self.device)?;
                let fwd_packed = pack_padded_sequence(&fwd_padded, &sorted_lens, true, true)?;
                if reference_packed.is_none() {
                    reference_packed = Some(fwd_packed.clone());
                }
                packed_inputs.push(fwd_packed.data().clone());

                let bwd_reps =
                    bwd.build_char_representation(&charlm_texts, ExecutionMode::Eval, None)?;
                let bwd_padded = pad_sentence_tensors(&bwd_reps, max_len, &self.device)?;
                let bwd_packed = pack_padded_sequence(&bwd_padded, &sorted_lens, true, true)?;
                packed_inputs.push(bwd_packed.data().clone());
            } else if let (Some(cm), Some(tc)) = (&self.charmodel, &self.trans_char) {
                let cv = self.char_vocab.as_ref().ok_or_else(|| {
                    StanzaError::model(DEPPARSE_MODEL_KIND, "missing char vocab for CharacterModel")
                })?;
                let rooted_texts = build_rooted_word_texts(&sorted_sents, "<ROOT>");
                let (char_tensor, word_lens) = encode_char_tensor(cv, &rooted_texts, &self.device)?;
                let char_packed = cm.forward_sentences(
                    &char_tensor,
                    &word_lens,
                    &sorted_lens,
                    mode,
                    rng.as_deref_mut(),
                )?;
                let dropped = self
                    .drop
                    .forward(char_packed.data(), mode, rng.as_deref_mut())?;
                let projected = tc.forward(&dropped, mode)?;
                if reference_packed.is_none() {
                    reference_packed = Some(char_packed.with_data(projected.clone())?);
                }
                packed_inputs.push(projected);
            }
        }

        if self.config.bert_hidden_dim > 0 {
            let bert = self.bert_embedder.as_ref().ok_or_else(|| {
                StanzaError::model(
                    DEPPARSE_MODEL_KIND,
                    "DepparseModel has bert_hidden_dim > 0 but no ContextualEmbedder is attached",
                )
            })?;
            let raw_texts: Vec<Vec<String>> = sorted_sents
                .iter()
                .map(|s| s.iter().map(|w| w.text.clone()).collect())
                .collect();
            let word_embs = bert.embed_sentences(&raw_texts, mode)?;
            // Prepend a zero root vector to each sentence so sequence length matches `n_words + 1`.
            let mut rooted_embs = Vec::with_capacity(word_embs.len());
            for emb in word_embs {
                let h = emb.dims()[1];
                let root_vec = Tensor::zeros([1, h], emb.dtype(), &emb.device())?;
                rooted_embs.push(Tensor::cat(&[&root_vec, &emb], 0)?);
            }
            let bert_padded = pad_sentence_tensors(&rooted_embs, max_len, &self.device)?;
            let bert_packed = pack_padded_sequence(&bert_padded, &sorted_lens, true, true)?;
            if reference_packed.is_none() {
                reference_packed = Some(bert_packed.clone());
            }
            packed_inputs.push(bert_packed.data().clone());
        }

        let template_packed = reference_packed.ok_or_else(|| {
            StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "no active input channels produced tensors",
            )
        })?;
        let refs: Vec<&Tensor> = packed_inputs.iter().collect();
        let cat_inputs = Tensor::cat(&refs, 1)?;
        let replacement = match mode {
            ExecutionMode::Eval => self.drop_replacement.as_eval_tensor(),
            ExecutionMode::Train => self.drop_replacement.as_tensor(),
        };
        let word_dropped = self.worddrop.forward_with_replacement(
            &cat_inputs,
            Some(&replacement),
            mode,
            rng.as_deref_mut(),
        )?;
        let lstm_in_data = self.drop.forward(&word_dropped, mode, rng.as_deref_mut())?;
        let lstm_in_packed = template_packed.with_data(lstm_in_data)?;

        let h0 = match mode {
            ExecutionMode::Eval => self.parserlstm_h_init.as_eval_tensor(),
            ExecutionMode::Train => self.parserlstm_h_init.as_tensor(),
        }
        .broadcast_as([
            2 * self.config.num_layers,
            batch_size,
            self.config.hidden_dim,
        ])?
        .contiguous()?;
        let c0 = match mode {
            ExecutionMode::Eval => self.parserlstm_c_init.as_eval_tensor(),
            ExecutionMode::Train => self.parserlstm_c_init.as_tensor(),
        }
        .broadcast_as([
            2 * self.config.num_layers,
            batch_size,
            self.config.hidden_dim,
        ])?
        .contiguous()?;
        let init_state = LstmState::new(h0, c0)?;

        let (lstm_out_packed, _) = self.parserlstm.forward_packed(
            &lstm_in_packed,
            Some(&init_state),
            mode,
            rng.as_deref_mut(),
        )?;
        let (lstm_outputs, _) = pad_packed_sequence(&lstm_out_packed, true, 0.0, Some(max_len))?;

        // Main unlabeled & deprel biaffine heads
        let (mut unlabeled_scores, deprel_scores) = match &self.heads {
            ParserHeads::Direct { unlabeled, deprel } => {
                let d1 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
                let d2 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
                let unl = unlabeled
                    .forward(&d1, &d2, mode, rng.as_deref_mut())?
                    .squeeze(3)?;

                let d3 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
                let d4 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
                let dep = deprel.forward(&d3, &d4, mode, rng.as_deref_mut())?;
                (unl, dep)
            }
            ParserHeads::ArcEmbedding {
                arc_embedding,
                unlabeled_linear,
                deprel_linear_1,
                deprel_linear_4,
            } => {
                let d1 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
                let d2 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
                let arc = arc_embedding.forward(&d1, &d2, mode, rng.as_deref_mut())?;
                let unl_in = self.drop.forward(&arc, mode, rng.as_deref_mut())?;
                let unl = unlabeled_linear.forward(&unl_in, mode)?.squeeze(3)?;

                let dep_in1 = self.drop.forward(&arc, mode, rng.as_deref_mut())?;
                let dep_hid =
                    Activation::Relu.forward(&deprel_linear_1.forward(&dep_in1, mode)?)?;
                let dep_in2 = self.drop.forward(&dep_hid, mode, rng.as_deref_mut())?;
                let dep = deprel_linear_4.forward(&dep_in2, mode)?;
                (unl, dep)
            }
        };

        // Precompute head_offset[b, dep, head] = head - dep when auxiliary scorers are active.
        let mut head_offset_sign: Option<Tensor> = None;
        let mut head_offset_abs: Option<Tensor> = None;
        let mut head_offset_gt_zero: Option<Vec<i64>> = None;
        if self.linearization.is_some() || self.distance.is_some() {
            let mut sign_vals = vec![0.0f32; batch_size * max_len * max_len];
            let mut abs_vals = vec![0.0f32; batch_size * max_len * max_len];
            let mut gt_vals = vec![0i64; batch_size * max_len * max_len];
            for b in 0..batch_size {
                for dep in 0..max_len {
                    for head in 0..max_len {
                        let diff = (head as isize) - (dep as isize);
                        let idx = (b * max_len + dep) * max_len + head;
                        sign_vals[idx] = if diff > 0 {
                            1.0
                        } else if diff < 0 {
                            -1.0
                        } else {
                            0.0
                        };
                        abs_vals[idx] = diff.unsigned_abs() as f32;
                        gt_vals[idx] = if diff > 0 { 1 } else { 0 };
                    }
                }
            }
            head_offset_sign = Some(Tensor::from_slice_f32(
                &sign_vals,
                [batch_size, max_len, max_len],
                &self.device,
            )?);
            head_offset_abs = Some(Tensor::from_slice_f32(
                &abs_vals,
                [batch_size, max_len, max_len],
                &self.device,
            )?);
            head_offset_gt_zero = Some(gt_vals);
        }

        let lin_scores = if let Some(lin_scorer) = &self.linearization {
            let d1 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
            let d2 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
            let lin = lin_scorer
                .forward(&d1, &d2, mode, rng.as_deref_mut())?
                .squeeze(3)?;
            if let Some(sign) = &head_offset_sign {
                let adj = log_sigmoid(&lin.mul(sign)?)?.detach();
                unlabeled_scores = unlabeled_scores.add(&adj)?;
            }
            Some(lin)
        } else {
            None
        };

        let dist_kld = if let Some(dist_scorer) = &self.distance {
            let d1 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
            let d2 = self.drop.forward(&lstm_outputs, mode, rng.as_deref_mut())?;
            let dist_raw = dist_scorer.forward(&d1, &d2, mode, rng)?.squeeze(3)?;
            // dist_pred = 1 + softplus(dist_scores) = 1 - log_sigmoid(-dist_scores)
            let softplus = log_sigmoid(&dist_raw.neg()?)?.neg()?;
            let dist_pred = softplus.affine(1.0, 1.0)?;
            if let Some(dist_target) = &head_offset_abs {
                let diff = dist_target.sub(&dist_pred)?;
                let sq_half_plus_one = diff.sqr()?.affine(0.5, 1.0)?;
                let kld = sq_half_plus_one.log()?.neg()?;
                unlabeled_scores = unlabeled_scores.add(&kld.detach())?;
                Some(kld)
            } else {
                None
            }
        } else {
            None
        };

        // Mask diagonal entries (dep == head) with -inf.
        let mut diag_mask = vec![0u8; max_len * max_len];
        for i in 0..max_len {
            diag_mask[i * max_len + i] = 1;
        }
        let diag_tensor = Tensor::from_slice_u8(&diag_mask, [1, max_len, max_len], &self.device)?;
        let unlabeled_masked = unlabeled_scores.masked_fill(&diag_tensor, f64::NEG_INFINITY)?;

        let total_loss = if mode == ExecutionMode::Train
            && let Some(gold_slice) = gold
        {
            Some(self.compute_training_loss(
                &unlabeled_masked,
                &deprel_scores,
                lin_scores.as_ref(),
                dist_kld.as_ref(),
                head_offset_gt_zero.as_deref(),
                gold_slice,
                &sorted_order,
                &sorted_lens,
                max_len,
            )?)
        } else {
            None
        };

        let unlabeled_log_probs_sorted = unlabeled_masked.log_softmax(2)?;
        let unlabeled_log_probs = unsort_batch_tensor(&unlabeled_log_probs_sorted, &sorted_order)?;
        let deprel_scores_unsorted = unsort_batch_tensor(&deprel_scores, &sorted_order)?;

        Ok((
            DepparseBatchScores {
                unlabeled_log_probs,
                deprel_scores: deprel_scores_unsorted,
                sent_lens: orig_sent_lens,
            },
            total_loss,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_training_loss(
        &self,
        unlabeled_masked: &Tensor,
        deprel_scores: &Tensor,
        lin_scores: Option<&Tensor>,
        dist_kld: Option<&Tensor>,
        head_offset_gt_zero: Option<&[i64]>,
        gold_slice: &[Vec<DepparseGoldArc>],
        sorted_order: &[usize],
        sorted_lens: &[usize],
        max_len: usize,
    ) -> Result<Tensor> {
        let batch_size = sorted_order.len();
        let word_slots = max_len - 1;
        let prefix_len = VOCAB_PREFIX.len();

        // Build word_mask (true for padded head/word slots) and flat gold targets.
        let mut head_pad_mask = vec![0u8; batch_size * max_len];
        let mut gold_heads_u32 = vec![0u32; batch_size * word_slots];
        let mut unlabeled_targets = vec![-1i64; batch_size * word_slots];
        let mut deprel_targets = vec![-1i64; batch_size * word_slots];
        let mut lin_targets = vec![-1i64; batch_size * word_slots];
        let mut valid_word_mask_f32 = vec![0.0f32; batch_size * word_slots];
        let mut total_words = 0usize;

        for (b, &orig_idx) in sorted_order.iter().enumerate() {
            let sent_len = sorted_lens[b];
            let n_words = sent_len - 1;
            let gold_sent = &gold_slice[orig_idx];
            if gold_sent.len() != n_words {
                return Err(StanzaError::model(
                    DEPPARSE_MODEL_KIND,
                    format!(
                        "gold arc count ({}) does not match sentence word count ({n_words})",
                        gold_sent.len()
                    ),
                ));
            }
            for h in sent_len..max_len {
                head_pad_mask[b * max_len + h] = 1;
            }
            for (j, arc) in gold_sent.iter().enumerate() {
                if arc.head >= sent_len || arc.head == j + 1 {
                    return Err(StanzaError::model(
                        DEPPARSE_MODEL_KIND,
                        format!(
                            "invalid gold head {} for word {} in sentence of length {n_words}",
                            arc.head,
                            j + 1
                        ),
                    ));
                }
                let flat_idx = b * word_slots + j;
                gold_heads_u32[flat_idx] = arc.head as u32;
                unlabeled_targets[flat_idx] = arc.head as i64;
                let dep_vid = self.deprel_vocab.unit2id(&arc.deprel);
                if dep_vid >= prefix_len {
                    deprel_targets[flat_idx] = (dep_vid - prefix_len) as i64;
                } else {
                    deprel_targets[flat_idx] = -1;
                }
                if let Some(gt) = head_offset_gt_zero {
                    let off_idx = (b * max_len + (j + 1)) * max_len + arc.head;
                    lin_targets[flat_idx] = gt[off_idx];
                }
                valid_word_mask_f32[flat_idx] = 1.0;
                total_words += 1;
            }
        }

        // 1. Unlabeled arc loss: exclude ROOT row (index 0), mask padded head columns.
        let unl_words = unlabeled_masked.narrow(1, 1, word_slots)?; // [B, W, L]
        let head_mask_t =
            Tensor::from_slice_u8(&head_pad_mask, [batch_size, 1, max_len], &self.device)?;
        let unl_valid = unl_words
            .masked_fill(&head_mask_t, f64::NEG_INFINITY)?
            .contiguous()?
            .reshape([batch_size * word_slots, max_len])?;
        let (mut loss_sum, _) = cross_entropy_with_ignore_sum(&unl_valid, &unlabeled_targets, -1)?;

        // 2. Deprel loss: gather gold-head label logits [B, W, R].
        let dep_words = deprel_scores.narrow(1, 1, word_slots)?.contiguous()?; // [B, W, L, R]
        let head_idx_4d = Tensor::from_slice_u32(
            &gold_heads_u32,
            [batch_size, word_slots, 1, 1],
            &self.device,
        )?
        .broadcast_as([batch_size, word_slots, 1, self.num_relations])?
        .contiguous()?;
        let dep_gold = dep_words
            .gather(&head_idx_4d, 2)?
            .squeeze(2)?
            .contiguous()?
            .reshape([batch_size * word_slots, self.num_relations])?;
        let (dep_loss, _) = cross_entropy_with_ignore_sum(&dep_gold, &deprel_targets, -1)?;
        loss_sum = loss_sum.add(&dep_loss)?;

        // 3. Linearization auxiliary loss (2-class CE on [-s/2, s/2] vs (head_offset > 0)).
        let head_idx_3d =
            Tensor::from_slice_u32(&gold_heads_u32, [batch_size, word_slots, 1], &self.device)?;
        if let Some(lin) = lin_scores {
            let lin_gold = lin
                .narrow(1, 1, word_slots)?
                .contiguous()?
                .gather(&head_idx_3d, 2)?
                .reshape([batch_size * word_slots, 1])?;
            let neg_half = lin_gold.affine(-0.5, 0.0)?;
            let pos_half = lin_gold.affine(0.5, 0.0)?;
            let lin_logits = Tensor::cat(&[&neg_half, &pos_half], 1)?;
            let (lin_loss, _) = cross_entropy_with_ignore_sum(&lin_logits, &lin_targets, -1)?;
            loss_sum = loss_sum.add(&lin_loss)?;
        }

        // 4. Distance auxiliary loss: -sum(dist_kld[:, 1:].gather(gold_head)) over valid words.
        if let Some(kld) = dist_kld {
            let kld_gold = kld
                .narrow(1, 1, word_slots)?
                .contiguous()?
                .gather(&head_idx_3d, 2)?
                .reshape([batch_size * word_slots])?;
            let valid_mask = Tensor::from_slice_f32(
                &valid_word_mask_f32,
                [batch_size * word_slots],
                &self.device,
            )?;
            let kld_sum = kld_gold.mul(&valid_mask)?.sum_all()?;
            loss_sum = loss_sum.sub(&kld_sum)?;
        }

        // Normalize by total real word count (plus virtual ROOT slots as in upstream `wordchars.size(0)`
        // or real words; using `total_words.max(1)` keeps exact per-word scale).
        let denom = (total_words + batch_size).max(1) as f64;
        loss_sum.affine(1.0 / denom, 0.0)
    }

    fn encode_rooted_word_ids(
        &self,
        sentences: &[&Vec<DepparseWordInput>],
        max_len: usize,
    ) -> Result<Tensor> {
        let mut ids = vec![PAD_ID; sentences.len() * max_len];
        for (b, sent) in sentences.iter().enumerate() {
            ids[b * max_len] = ROOT_ID;
            for (t, w) in sent.iter().enumerate() {
                ids[b * max_len + t + 1] = self.word_vocab.unit2id(&w.text);
            }
        }
        usize_slice_to_u32_tensor(&ids, [sentences.len(), max_len], &self.device)
    }

    fn encode_rooted_lemma_ids(
        &self,
        sentences: &[&Vec<DepparseWordInput>],
        max_len: usize,
    ) -> Result<Tensor> {
        let mut ids = vec![PAD_ID; sentences.len() * max_len];
        for (b, sent) in sentences.iter().enumerate() {
            ids[b * max_len] = ROOT_ID;
            for (t, w) in sent.iter().enumerate() {
                ids[b * max_len + t + 1] = self.lemma_vocab.unit2id(&w.lemma);
            }
        }
        usize_slice_to_u32_tensor(&ids, [sentences.len(), max_len], &self.device)
    }

    fn encode_rooted_upos_ids(
        &self,
        sentences: &[&Vec<DepparseWordInput>],
        max_len: usize,
    ) -> Result<Tensor> {
        let mut ids = vec![PAD_ID; sentences.len() * max_len];
        for (b, sent) in sentences.iter().enumerate() {
            ids[b * max_len] = ROOT_ID;
            for (t, w) in sent.iter().enumerate() {
                ids[b * max_len + t + 1] = self.upos_vocab.unit2id(&w.upos);
            }
        }
        usize_slice_to_u32_tensor(&ids, [sentences.len(), max_len], &self.device)
    }

    fn forward_xpos_emb(
        &self,
        layer: &XposEmb,
        sentences: &[&Vec<DepparseWordInput>],
        max_len: usize,
        mode: ExecutionMode,
    ) -> Result<Tensor> {
        match (layer, &self.xpos_vocab) {
            (XposEmb::Single(emb), VocabEntry::Base(v)) => {
                let mut ids = vec![PAD_ID; sentences.len() * max_len];
                for (b, sent) in sentences.iter().enumerate() {
                    ids[b * max_len] = ROOT_ID;
                    for (t, w) in sent.iter().enumerate() {
                        ids[b * max_len + t + 1] = v.unit2id(&w.xpos);
                    }
                }
                let id_t =
                    usize_slice_to_u32_tensor(&ids, [sentences.len(), max_len], &self.device)?;
                emb.forward(&id_t, mode)
            }
            (XposEmb::Composite(embs), VocabEntry::Composite(comp)) => {
                let num_slots = comp.len();
                let mut slot_ids = vec![vec![PAD_ID; sentences.len() * max_len]; num_slots];
                for (b, sent) in sentences.iter().enumerate() {
                    for slot in &mut slot_ids {
                        slot[b * max_len] = ROOT_ID;
                    }
                    for (t, w) in sent.iter().enumerate() {
                        let mapped = comp.map_composite(&w.xpos)?;
                        for (slot_idx, &id) in mapped.iter().enumerate() {
                            slot_ids[slot_idx][b * max_len + t + 1] = id;
                        }
                    }
                }
                let mut acc: Option<Tensor> = None;
                for (slot_idx, emb) in embs.iter().enumerate() {
                    let id_t = usize_slice_to_u32_tensor(
                        &slot_ids[slot_idx],
                        [sentences.len(), max_len],
                        &self.device,
                    )?;
                    let e = emb.forward(&id_t, mode)?;
                    acc = match acc {
                        Some(prev) => Some(prev.add(&e)?),
                        None => Some(e),
                    };
                }
                acc.ok_or_else(|| {
                    StanzaError::model(DEPPARSE_MODEL_KIND, "empty composite xpos_emb")
                })
            }
            _ => Err(StanzaError::model(
                DEPPARSE_MODEL_KIND,
                "xpos_emb does not match xpos vocab variant",
            )),
        }
    }

    fn forward_ufeats_emb(
        &self,
        sentences: &[&Vec<DepparseWordInput>],
        max_len: usize,
        mode: ExecutionMode,
    ) -> Result<Tensor> {
        let num_slots = self.feats_vocab.len();
        let mut slot_ids = vec![vec![PAD_ID; sentences.len() * max_len]; num_slots];
        for (b, sent) in sentences.iter().enumerate() {
            for slot in &mut slot_ids {
                slot[b * max_len] = ROOT_ID;
            }
            for (t, w) in sent.iter().enumerate() {
                let mapped = self.feats_vocab.map_composite(&w.feats)?;
                for (slot_idx, &id) in mapped.iter().enumerate() {
                    slot_ids[slot_idx][b * max_len + t + 1] = id;
                }
            }
        }
        let mut acc: Option<Tensor> = None;
        for (slot_idx, emb) in self.ufeats_emb.iter().enumerate() {
            let id_t = usize_slice_to_u32_tensor(
                &slot_ids[slot_idx],
                [sentences.len(), max_len],
                &self.device,
            )?;
            let e = emb.forward(&id_t, mode)?;
            acc = match acc {
                Some(prev) => Some(prev.add(&e)?),
                None => Some(e),
            };
        }
        acc.ok_or_else(|| StanzaError::model(DEPPARSE_MODEL_KIND, "empty ufeats_emb"))
    }
}

fn build_rooted_word_texts(
    sentences: &[&Vec<DepparseWordInput>],
    root_token: &str,
) -> Vec<Vec<String>> {
    sentences
        .iter()
        .map(|sent| {
            let mut row = Vec::with_capacity(sent.len() + 1);
            row.push(root_token.to_string());
            for w in *sent {
                row.push(w.text.clone());
            }
            row
        })
        .collect()
}

fn unsort_batch_tensor(tensor: &Tensor, sorted_order: &[usize]) -> Result<Tensor> {
    let batch_size = sorted_order.len();
    let mut rows = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        rows.push(tensor.narrow(0, b, 1)?.squeeze(0)?);
    }
    let unsorted = unsort_vec(rows, sorted_order)?;
    let refs: Vec<&Tensor> = unsorted.iter().collect();
    Tensor::stack(&refs, 0)
}

fn require_base_vocab(multi: &MultiVocab, key: &str) -> Result<Vocab> {
    match multi.get(key) {
        Some(VocabEntry::Base(v)) => Ok(v.clone()),
        Some(_) => Err(StanzaError::model(
            DEPPARSE_MODEL_KIND,
            format!("MultiVocab key '{key}' must be a base Vocab"),
        )),
        None => Err(StanzaError::model(
            DEPPARSE_MODEL_KIND,
            format!("MultiVocab missing required key '{key}'"),
        )),
    }
}

fn require_composite_vocab(multi: &MultiVocab, key: &str) -> Result<CompositeVocab> {
    match multi.get(key) {
        Some(VocabEntry::Composite(c)) => Ok(c.clone()),
        Some(_) => Err(StanzaError::model(
            DEPPARSE_MODEL_KIND,
            format!("MultiVocab key '{key}' must be a CompositeVocab"),
        )),
        None => Err(StanzaError::model(
            DEPPARSE_MODEL_KIND,
            format!("MultiVocab missing required key '{key}'"),
        )),
    }
}

fn resolve_depparse_vocab(checkpoint: &Checkpoint) -> Result<(MultiVocab, Vec<String>)> {
    let mut word_ignore = Vec::new();
    if let Some(CheckpointValue::List(items)) = checkpoint.metadata.extras.get("word_ignore") {
        for item in items {
            if let CheckpointValue::String(s) = item {
                word_ignore.push(s.clone());
            }
        }
    }
    if let Some(CheckpointValue::Map(vmap)) = checkpoint.metadata.extras.get("vocab")
        && let Some(word_val) = vmap.get("word")
        && word_ignore.is_empty()
    {
        let (_, ignore) = extract_word_vocab_with_ignore(word_val)?;
        word_ignore = ignore;
    }

    if let Some(v) = &checkpoint.vocab {
        return Ok((v.clone(), word_ignore));
    }
    if let Some(raw_vocab) = checkpoint.metadata.extras.get("vocab") {
        let mv = extract_multi_vocab(raw_vocab)?;
        return Ok((mv, word_ignore));
    }
    Err(StanzaError::model(
        DEPPARSE_MODEL_KIND,
        "Depparse checkpoint missing vocabulary metadata",
    ))
}
