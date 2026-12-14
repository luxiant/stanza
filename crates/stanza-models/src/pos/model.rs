//! Neural POS / XPOS / UFEATS tagger (`PosModel`) matching `stanza/models/pos/model.py` (`v1.15.1`).
//!
//! Uses canonical `v1.15.1` `tag_columns` parameter naming (`tag_hid.{xpos,feats}.*`,
//! `tag_clf.{xpos,feats}.*`, `upos_hid.*`, `upos_clf.*`, `upos_emb.*`, `word_emb.*`,
//! `trans_pretrained.*`, `trans_char.*`, `charmodel.*`, `charmodel_{forward,backward}_transform.*`,
//! `bert_layer_mix.*`, `drop_replacement`, `taggerlstm.*`, `taggerlstm_{h,c}_init`) and
//! losslessly remaps pre-`v1.15.1` legacy keys (`xpos_hid.*`, `xpos_clf.*`, `ufeats_hid.*`,
//! `ufeats_clf.*`) on checkpoint load.

// DD:DQ-142 — Implements PosModel with v1.15.1 tag_columns keys, legacy remapping, single/composite XPOS, BiaffineScorer/share_hid, and CrossEntropyLoss(ignore_index=0).
// DD:DQ-134 — Loads optional 'bert_lora' adapter via layer-5 CheckpointLoadOptions second pass without modifying frozen layer 5.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::vocab::{
    CharVocab, CompositeVocab, EMPTY_ID, MultiVocab, PAD_ID, ROOT_ID, UNK_ID, Vocab, VocabEntry,
};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{
    Activation, BiaffineScorer, CharLm, CharModelConfig, CharacterModel, Checkpoint,
    CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue, ComputeDevice,
    ContextualEmbedder, DeterministicRng, Dropout, Embedding, ExecutionMode, HighwayLstm,
    HighwayLstmConfig, InitStrategy, Linear, LoraAdapter, LstmState, Param, ParamStore, Pretrain,
    Tensor, WordDropout, pack_padded_sequence, pad_packed_sequence,
};

use crate::common::{
    ConfigReader, WordVocabAdapter, cross_entropy_with_ignore, extract_multi_vocab,
    extract_word_vocab_with_ignore, load_model_bundle, multi_vocab_to_checkpoint_value,
    new_param_store, save_model_bundle, sort_by_length_desc, unsort_vec, usize_slice_to_u32_tensor,
};

/// Canonical model kind tag written to `safetensors` bundles for POS models.
pub const POS_MODEL_KIND: &str = "pos";

const LEGACY_STATE_DICT_PREFIXES: [(&str, &str); 4] = [
    ("xpos_hid.", "tag_hid.xpos."),
    ("xpos_clf.", "tag_clf.xpos."),
    ("ufeats_hid.", "tag_hid.feats."),
    ("ufeats_clf.", "tag_clf.feats."),
];

/// Conditioning mechanism connecting secondary tag columns (`xpos`, `feats`) to parent `upos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TagColumnLink {
    /// Embeds parent `upos` tag IDs via `upos_emb` (upstream `v1.15.1` default `"tag_emb"`).
    #[default]
    TagEmb,
    /// Passes the parent `upos_hid` hidden representation directly (`"hidden"`).
    Hidden,
}

impl TagColumnLink {
    /// Returns the upstream configuration string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TagEmb => "tag_emb",
            Self::Hidden => "hidden",
        }
    }

    /// Parses an upstream configuration string (`"tag_emb"` or `"hidden"`).
    pub fn from_config_str(value: &str) -> Result<Self> {
        match value {
            "tag_emb" => Ok(Self::TagEmb),
            "hidden" => Ok(Self::Hidden),
            other => Err(StanzaError::model(
                POS_MODEL_KIND,
                format!("unknown tag_column_link '{other}', expected 'tag_emb' or 'hidden'"),
            )),
        }
    }
}

fn normalize_packed_lstm_key(key: &str, root_prefix: &str) -> Option<String> {
    let prefix = format!("{root_prefix}.lstm.");
    let rest = key.strip_prefix(&prefix)?;
    let (layer_idx, after_idx) = rest.split_once('.')?;
    if !layer_idx.is_empty()
        && layer_idx.bytes().all(|b| b.is_ascii_digit())
        && let Some(param) = after_idx.strip_prefix("lstm.")
    {
        return Some(format!("{prefix}{layer_idx}.{param}"));
    }
    None
}

/// Losslessly remaps pre-`v1.15.1` POS checkpoint keys (`xpos_hid.*`, `xpos_clf.*`,
/// `ufeats_hid.*`, `ufeats_clf.*`) to canonical `v1.15.1` `tag_columns` keys
/// (`tag_hid.{xpos,feats}.*`, `tag_clf.{xpos,feats}.*`), and normalizes upstream
/// `PackedLSTM` nested keys (`taggerlstm.lstm.<idx>.lstm.*` -> `taggerlstm.lstm.<idx>.*`).
///
/// Leaves already-canonical keys unchanged, and rejects key collisions with [`StanzaError::Model`] (`E406`).
pub fn remap_legacy_state_dict(
    tensors: &BTreeMap<String, Tensor>,
) -> Result<BTreeMap<String, Tensor>> {
    // DD:DQ-142 — Losslessly remaps legacy xpos_*/ufeats_* state_dict prefixes to tag_hid.*/tag_clf.*.
    let mut remapped = BTreeMap::new();
    for (raw_key, tensor) in tensors {
        let mut target_key = raw_key.clone();
        for (old_prefix, new_prefix) in LEGACY_STATE_DICT_PREFIXES {
            if let Some(rest) = raw_key.strip_prefix(old_prefix) {
                target_key = format!("{new_prefix}{rest}");
                break;
            }
        }
        if let Some(norm) = normalize_packed_lstm_key(&target_key, "taggerlstm") {
            target_key = norm;
        }
        if remapped
            .insert(target_key.clone(), tensor.clone())
            .is_some()
        {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                format!(
                    "duplicate POS state_dict key '{target_key}' produced during legacy remapping"
                ),
            ));
        }
    }
    Ok(remapped)
}

/// Hyperparameter configuration for [`PosModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PosConfig {
    /// Language or treebank shorthand.
    pub lang: String,
    /// Frequent word embedding dimension (`0` disables `word_emb`, default `75`).
    pub word_emb_dim: usize,
    /// Pretrained word vector input dimension (`0` if `pretrain == false`, default `0`).
    pub pretrain_emb_dim: usize,
    /// Whether to use pretrained word embeddings (`trans_pretrained`, default `false`).
    pub pretrain: bool,
    /// Projected dimension for `trans_pretrained` and `trans_char` (default `125`).
    pub transformed_dim: usize,
    /// Whether character-level representations (`CharacterModel` or `CharLm`) are enabled (default `true`).
    pub char: bool,
    /// Character embedding dimension for [`CharacterModel`] (default `100`).
    pub char_emb_dim: usize,
    /// Character LSTM hidden dimension per direction (default `400`).
    pub char_hidden_dim: usize,
    /// Number of character LSTM layers (default `1`).
    pub char_num_layers: usize,
    /// Whether [`CharacterModel`] is bidirectional (default `false`).
    pub char_bidirectional: bool,
    /// Character LSTM recurrent dropout probability (default `0.0`).
    pub char_rec_dropout: f64,
    /// Whether forward + backward [`CharLm`] replaces [`CharacterModel`] (default `false`).
    pub charlm: bool,
    /// Optional linear projection dimension applied to each [`CharLm`] direction (`0` disables).
    pub charlm_transform_dim: usize,
    /// Hidden dimension of an attached contextual embedder (`0` disables contextual input).
    pub bert_hidden_dim: usize,
    /// Number of contextual layers mixed by `bert_layer_mix` (`0` disables `bert_layer_mix`).
    pub bert_hidden_layers: usize,
    /// Highway-LSTM hidden dimension per direction (default `200`).
    pub hidden_dim: usize,
    /// Number of stacked Highway-LSTM layers (default `2`).
    pub num_layers: usize,
    /// Hidden projection width for `upos_hid` and non-composite tag heads (default `400`).
    pub deep_biaff_hidden_dim: usize,
    /// Hidden projection width for composite tag heads (`feats`, composite `xpos`, default `100`).
    pub composite_deep_biaff_hidden_dim: usize,
    /// Parent tag embedding dimension (`upos_emb`, default `50`).
    pub tag_emb_dim: usize,
    /// Whether secondary columns share `upos_hid` with linear heads instead of `BiaffineScorer` (default `false`).
    pub share_hid: bool,
    /// Conditioning link mode between secondary columns and `upos` (default [`TagColumnLink::TagEmb`]).
    pub tag_column_link: TagColumnLink,
    /// Whether to detach parent hidden states in [`TagColumnLink::Hidden`] mode (default `false`).
    pub detach_parent_tags: bool,
    /// Dropout probability (default `0.5`).
    pub dropout: f64,
    /// Variational recurrent dropout probability for Highway-LSTM (default `0.0`).
    pub rec_dropout: f64,
    /// Token-level word dropout probability (default `0.33`).
    pub word_dropout: f64,
    /// Maximum minibatch size (sentences) for [`PosProcessor`](crate::pos::PosProcessor) (default `64`).
    pub batch_size: usize,
    /// Optional maximum token budget per minibatch (`0` disables token budget, default `5000`).
    pub max_batch_tokens: usize,
}

impl Default for PosConfig {
    fn default() -> Self {
        Self {
            lang: String::new(),
            word_emb_dim: 75,
            pretrain_emb_dim: 0,
            pretrain: false,
            transformed_dim: 125,
            char: true,
            char_emb_dim: 100,
            char_hidden_dim: 400,
            char_num_layers: 1,
            char_bidirectional: false,
            char_rec_dropout: 0.0,
            charlm: false,
            charlm_transform_dim: 0,
            bert_hidden_dim: 0,
            bert_hidden_layers: 0,
            hidden_dim: 200,
            num_layers: 2,
            deep_biaff_hidden_dim: 400,
            composite_deep_biaff_hidden_dim: 100,
            tag_emb_dim: 50,
            share_hid: false,
            tag_column_link: TagColumnLink::TagEmb,
            detach_parent_tags: false,
            dropout: 0.5,
            rec_dropout: 0.0,
            word_dropout: 0.33,
            batch_size: 64,
            max_batch_tokens: 5000,
        }
    }
}

impl PosConfig {
    /// Creates a compact configuration with deterministic defaults suitable for custom setups and tests.
    pub fn new(lang: impl Into<String>, hidden_dim: usize) -> Self {
        Self {
            lang: lang.into(),
            hidden_dim,
            ..Self::default()
        }
    }

    /// Validates all hyperparameter bounds, returning [`StanzaError::Model`] (`E406`) on invalid entries.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0 || self.num_layers == 0 {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                format!(
                    "hidden_dim ({}) and num_layers ({}) must be positive",
                    self.hidden_dim, self.num_layers
                ),
            ));
        }
        if self.deep_biaff_hidden_dim == 0 || self.composite_deep_biaff_hidden_dim == 0 {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                "deep_biaff_hidden_dim and composite_deep_biaff_hidden_dim must be positive",
            ));
        }
        if !self.share_hid && self.tag_column_link == TagColumnLink::TagEmb && self.tag_emb_dim == 0
        {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                "tag_emb_dim must be positive when share_hid=false and tag_column_link=tag_emb",
            ));
        }
        if self.pretrain && self.transformed_dim == 0 {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                "transformed_dim must be positive when pretrain is enabled",
            ));
        }
        if self.char
            && self.char_emb_dim > 0
            && !self.charlm
            && (self.char_hidden_dim == 0 || self.char_num_layers == 0 || self.transformed_dim == 0)
        {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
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
                    POS_MODEL_KIND,
                    format!("{name} must be in [0.0, 1.0), got {p}"),
                ));
            }
        }
        if self.batch_size == 0 {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                "batch_size must be positive",
            ));
        }
        Ok(())
    }

    /// Parses a [`PosConfig`] from checkpoint hyperparameter metadata.
    pub fn from_checkpoint_map(map: &BTreeMap<String, CheckpointValue>) -> Result<Self> {
        let r = ConfigReader::new(POS_MODEL_KIND, map);
        let link_str = r.str_or("tag_column_link", "tag_emb")?;
        let tag_column_link = TagColumnLink::from_config_str(link_str)?;
        let cfg = Self {
            lang: r.str_or("lang", "")?.to_string(),
            word_emb_dim: r.usize_or("word_emb_dim", 75)?,
            pretrain_emb_dim: r.usize_or("pretrain_emb_dim", 0)?,
            pretrain: r.bool_or("pretrain", false)?,
            transformed_dim: r.usize_or("transformed_dim", 125)?,
            char: r.bool_or("char", true)?,
            char_emb_dim: r.usize_or("char_emb_dim", 100)?,
            char_hidden_dim: r.usize_or("char_hidden_dim", 400)?,
            char_num_layers: r.usize_or("char_num_layers", 1)?,
            char_bidirectional: r.bool_or("char_bidirectional", false)?,
            char_rec_dropout: r.f64_or("char_rec_dropout", 0.0)?,
            charlm: r.bool_or("charlm", false)?,
            charlm_transform_dim: r.usize_or("charlm_transform_dim", 0)?,
            bert_hidden_dim: r.usize_or("bert_hidden_dim", 0)?,
            bert_hidden_layers: r.usize_or("bert_hidden_layers", 0)?,
            hidden_dim: r.usize_or("hidden_dim", 200)?,
            num_layers: r.usize_or("num_layers", 2)?,
            deep_biaff_hidden_dim: r.usize_or("deep_biaff_hidden_dim", 400)?,
            composite_deep_biaff_hidden_dim: r.usize_or("composite_deep_biaff_hidden_dim", 100)?,
            tag_emb_dim: r.usize_or("tag_emb_dim", 50)?,
            share_hid: r.bool_or("share_hid", false)?,
            tag_column_link,
            detach_parent_tags: r.bool_or("detach_parent_tags", false)?,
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
            "pretrain_emb_dim".to_string(),
            CheckpointValue::Int(self.pretrain_emb_dim as i64),
        );
        map.insert("pretrain".to_string(), CheckpointValue::Bool(self.pretrain));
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
            "char_bidirectional".to_string(),
            CheckpointValue::Bool(self.char_bidirectional),
        );
        map.insert(
            "char_rec_dropout".to_string(),
            CheckpointValue::Float(self.char_rec_dropout),
        );
        map.insert("charlm".to_string(), CheckpointValue::Bool(self.charlm));
        map.insert(
            "charlm_transform_dim".to_string(),
            CheckpointValue::Int(self.charlm_transform_dim as i64),
        );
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
            "composite_deep_biaff_hidden_dim".to_string(),
            CheckpointValue::Int(self.composite_deep_biaff_hidden_dim as i64),
        );
        map.insert(
            "tag_emb_dim".to_string(),
            CheckpointValue::Int(self.tag_emb_dim as i64),
        );
        map.insert(
            "share_hid".to_string(),
            CheckpointValue::Bool(self.share_hid),
        );
        map.insert(
            "tag_column_link".to_string(),
            CheckpointValue::String(self.tag_column_link.as_str().to_string()),
        );
        map.insert(
            "detach_parent_tags".to_string(),
            CheckpointValue::Bool(self.detach_parent_tags),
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

// DD:DQ-263 — Marks PosPrediction #[non_exhaustive] for SemVer-safe output evolution.
/// Decoded POS / XPOS / FEATS predictions for a single word.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PosPrediction {
    /// Universal POS tag string (e.g., `"NOUN"`), or `"_"` when empty/padding.
    pub upos: String,
    /// Language-specific XPOS tag string (e.g., `"NN"`), or `"_"` when absent.
    pub xpos: String,
    /// Morphological feature string (e.g., `"Number=Sing"`), or `"_"` when absent.
    pub feats: String,
}

/// Gold tag strings for a single sentence used during [`PosModel::forward_loss`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PosGoldTags {
    /// Gold `upos` tag strings per word (`None` omits `upos` loss).
    pub upos: Option<Vec<String>>,
    /// Gold `xpos` tag strings per word (`None` omits `xpos` loss).
    pub xpos: Option<Vec<String>>,
    /// Gold `feats` tag strings per word (`None` omits `feats` loss).
    pub feats: Option<Vec<String>>,
}

// DD:DQ-263 — Marks PosBatchLogits #[non_exhaustive] for SemVer-safe output evolution.
/// Raw padded logits returned by [`PosModel::forward`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PosBatchLogits {
    /// UPOS logits of shape `[batch, max_sent_len, upos_vocab_size]` in input sentence order.
    pub upos: Tensor,
    /// XPOS logits: 1 tensor `[B, L, V]` for flat `xpos` or `K` tensors `[B, L, V_k]` for composite `xpos`.
    pub xpos: Vec<Tensor>,
    /// FEATS logits: `M` tensors `[B, L, V_m]` (one per composite feature slot).
    pub feats: Vec<Tensor>,
    /// Sentence lengths in original input order.
    pub sent_lens: Vec<usize>,
}

#[derive(Debug, Clone)]
enum TagHeadClassifier {
    SharedLinear(Linear),
    Biaffine(BiaffineScorer),
}

impl TagHeadClassifier {
    fn forward(
        &self,
        hid: &Tensor,
        parent: Option<&Tensor>,
        drop: &Dropout,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dropped_hid = drop.forward(hid, mode, rng.as_deref_mut())?;
        match self {
            Self::SharedLinear(lin) => lin.forward(&dropped_hid, mode),
            Self::Biaffine(scorer) => {
                let p = parent.ok_or_else(|| {
                    StanzaError::model(
                        POS_MODEL_KIND,
                        "BiaffineScorer tag head requires parent representation",
                    )
                })?;
                let dropped_parent = drop.forward(p, mode, rng)?;
                let h3 = dropped_hid.unsqueeze(0)?;
                let p3 = dropped_parent.unsqueeze(0)?;
                scorer.forward(&h3, &p3, mode)?.squeeze(0)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum TagHead {
    Single {
        hid: Option<Linear>,
        clf: TagHeadClassifier,
    },
    Composite {
        hid: Option<Linear>,
        clfs: Vec<TagHeadClassifier>,
    },
}

/// Stateless neural POS/XPOS/UFEATS tagger matching `stanza/models/pos/model.py` (`v1.15.1`).
pub struct PosModel {
    config: PosConfig,
    vocab: MultiVocab,
    word_vocab: WordVocabAdapter,
    upos_vocab: Vocab,
    xpos_vocab: VocabEntry,
    feats_vocab: CompositeVocab,
    char_vocab: Option<CharVocab>,
    store: ParamStore,
    device: ComputeDevice,
    word_emb: Option<Embedding>,
    upos_emb: Option<Embedding>,
    pretrain: Option<Arc<Pretrain>>,
    trans_pretrained: Option<Linear>,
    charmodel: Option<CharacterModel>,
    trans_char: Option<Linear>,
    charmodel_forward: Option<Arc<CharLm>>,
    charmodel_backward: Option<Arc<CharLm>>,
    charmodel_forward_transform: Option<Linear>,
    charmodel_backward_transform: Option<Linear>,
    bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    bert_layer_mix: Option<Linear>,
    lora_adapter: Option<LoraAdapter>,
    drop_replacement: Param,
    taggerlstm: HighwayLstm,
    taggerlstm_h_init: Param,
    taggerlstm_c_init: Param,
    upos_hid: Linear,
    upos_clf: Linear,
    xpos_head: TagHead,
    feats_head: TagHead,
    drop: Dropout,
    worddrop: WordDropout,
}

impl fmt::Debug for PosModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PosModel")
            .field("config", &self.config)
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

impl PosModel {
    /// Constructs a freshly initialized [`PosModel`] from `config`, `vocab`, and optional
    /// auxiliary modules (`pretrain`, forward/backward `CharLm`, contextual embedder).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut config: PosConfig,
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
        let upos_vocab = require_base_vocab(&vocab, "upos")?;
        let xpos_vocab = vocab
            .get("xpos")
            .ok_or_else(|| StanzaError::model(POS_MODEL_KIND, "MultiVocab missing 'xpos' entry"))?
            .clone();
        let feats_vocab = require_composite_vocab(&vocab, "feats")?;
        let char_vocab = match vocab.get("char") {
            Some(VocabEntry::Char(c)) => Some(c.clone()),
            Some(VocabEntry::Base(v)) => Some(CharVocab::from_vocab(v.clone())),
            _ => None,
        };

        let store = new_param_store(&device);
        let root = store.scope("");
        let dtype = root.default_dtype();

        let mut input_size = 0usize;

        let word_emb = if config.word_emb_dim > 0 {
            input_size += config.word_emb_dim;
            Some(Embedding::new(
                &root.push("word_emb"),
                word_vocab.len(),
                config.word_emb_dim,
                Some(PAD_ID),
                rng,
            )?)
        } else {
            None
        };

        let upos_emb = if !config.share_hid && config.tag_column_link == TagColumnLink::TagEmb {
            Some(Embedding::new(
                &root.push("upos_emb"),
                upos_vocab.len(),
                config.tag_emb_dim,
                Some(PAD_ID),
                rng,
            )?)
        } else {
            None
        };

        let mut charmodel = None;
        let mut trans_char = None;
        let mut charmodel_forward_transform = None;
        let mut charmodel_backward_transform = None;

        if config.char && config.char_emb_dim > 0 {
            if config.charlm {
                let fwd = forward_charlm.as_ref().ok_or_else(|| {
                    StanzaError::model(
                        POS_MODEL_KIND,
                        "PosConfig has charlm=true but forward CharLm was not provided",
                    )
                })?;
                let bwd = backward_charlm.as_ref().ok_or_else(|| {
                    StanzaError::model(
                        POS_MODEL_KIND,
                        "PosConfig has charlm=true but backward CharLm was not provided",
                    )
                })?;
                if config.charlm_transform_dim > 0 {
                    charmodel_forward_transform = Some(Linear::new(
                        &root.push("charmodel_forward_transform"),
                        fwd.hidden_dim(),
                        config.charlm_transform_dim,
                        false,
                        rng,
                    )?);
                    charmodel_backward_transform = Some(Linear::new(
                        &root.push("charmodel_backward_transform"),
                        bwd.hidden_dim(),
                        config.charlm_transform_dim,
                        false,
                        rng,
                    )?);
                    input_size += config.charlm_transform_dim * 2;
                } else {
                    input_size += fwd.hidden_dim() + bwd.hidden_dim();
                }
            } else {
                let cv = char_vocab.as_ref().ok_or_else(|| {
                    StanzaError::model(
                        POS_MODEL_KIND,
                        "MultiVocab missing 'char' entry required by CharacterModel",
                    )
                })?;
                let cm_cfg =
                    CharModelConfig::new(cv.len(), config.char_emb_dim, config.char_hidden_dim)
                        .with_char_num_layers(config.char_num_layers)
                        .with_dropout(config.dropout)
                        .with_rec_dropout(config.char_rec_dropout)
                        .with_bidirectional(config.char_bidirectional)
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
                    POS_MODEL_KIND,
                    "PosConfig has pretrain=true but neither Pretrain nor pretrain_emb_dim was provided",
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
                POS_MODEL_KIND,
                "PosModel requires at least one enabled input channel (word_emb, pretrain, char, charlm, or bert)",
            ));
        }

        let hlstm_cfg = HighwayLstmConfig::new(input_size, config.hidden_dim)
            .with_num_layers(config.num_layers)
            .with_batch_first(true)
            .with_bidirectional(true)
            .with_dropout(config.dropout)
            .with_rec_dropout(config.rec_dropout)
            .with_highway_activation(Some(Activation::Tanh));
        let taggerlstm = HighwayLstm::new(&root.push("taggerlstm"), hlstm_cfg, rng)?;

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
        let taggerlstm_h_init =
            root.get_or_init("taggerlstm_h_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let taggerlstm_c_init =
            root.get_or_init("taggerlstm_c_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;

        let lstm_out_dim = config.hidden_dim * 2;
        let upos_hid = Linear::new(
            &root.push("upos_hid"),
            lstm_out_dim,
            config.deep_biaff_hidden_dim,
            true,
            rng,
        )?;
        let upos_clf = Linear::new_with_init(
            &root.push("upos_clf"),
            config.deep_biaff_hidden_dim,
            upos_vocab.len(),
            true,
            InitStrategy::Zeros,
            InitStrategy::Zeros,
            rng,
        )?;

        let parent_size = match config.tag_column_link {
            TagColumnLink::TagEmb => config.tag_emb_dim,
            TagColumnLink::Hidden => config.deep_biaff_hidden_dim,
        };
        let tag_hid_scope = root.push("tag_hid");
        let tag_clf_scope = root.push("tag_clf");

        let xpos_head = build_tag_head(
            "xpos",
            &xpos_vocab,
            &config,
            lstm_out_dim,
            parent_size,
            &tag_hid_scope,
            &tag_clf_scope,
            rng,
        )?;
        let feats_head = build_tag_head(
            "feats",
            &VocabEntry::Composite(feats_vocab.clone()),
            &config,
            lstm_out_dim,
            parent_size,
            &tag_hid_scope,
            &tag_clf_scope,
            rng,
        )?;

        let drop = Dropout::new(config.dropout)?;
        let worddrop = WordDropout::new(config.word_dropout)?;

        Ok(Self {
            config,
            vocab,
            word_vocab,
            upos_vocab,
            xpos_vocab,
            feats_vocab,
            char_vocab,
            store,
            device,
            word_emb,
            upos_emb,
            pretrain,
            trans_pretrained,
            charmodel,
            trans_char,
            charmodel_forward: forward_charlm,
            charmodel_backward: backward_charlm,
            charmodel_forward_transform,
            charmodel_backward_transform,
            bert_embedder,
            bert_layer_mix,
            lora_adapter: None,
            drop_replacement,
            taggerlstm,
            taggerlstm_h_init,
            taggerlstm_c_init,
            upos_hid,
            upos_clf,
            xpos_head,
            feats_head,
            drop,
            worddrop,
        })
    }

    /// Reconstructs a [`PosModel`] from a loaded [`Checkpoint`] (automatically remapping legacy keys).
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
        let mut config = PosConfig::from_checkpoint_map(&checkpoint.metadata.config)?;
        let (vocab, word_ignore) = resolve_pos_vocab(checkpoint)?;

        // Infer pretrain_emb_dim from checkpoint tensor if pretrain is enabled and dim wasn't recorded.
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

        let remapped = remap_legacy_state_dict(&checkpoint.tensors)?;
        // Filter out unsaved pretrained_emb or auxiliary tensors if present in external checkpoints.
        let mut loadable = BTreeMap::new();
        for (k, v) in remapped {
            if k == "pretrained_emb.weight"
                || k.starts_with("charmodel_forward.")
                || k.starts_with("charmodel_backward.")
                || k.starts_with("bert_model.")
            {
                continue;
            }
            loadable.insert(k, v);
        }
        model.store.load_tensors(&loadable, true)?;
        model.lora_adapter = lora_adapter;
        Ok(model)
    }

    /// Loads a [`PosModel`] from a canonical `safetensors` bundle, PyTorch ZIP `.pt`, or
    /// legacy sequential `.pt` file.
    ///
    /// Automatically performs a second-pass load via [`CheckpointLoadOptions::with_top_level_key`]
    /// (`"bert_lora"`) when the checkpoint metadata advertises a `'bert_lora'` adapter.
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

    /// Exports this model's parameters, configuration, and vocabularies as a [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut metadata = CheckpointMetadata::new().with_model_kind(POS_MODEL_KIND);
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

    /// Saves this model into a canonical layer-5 `safetensors` bundle directory.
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
            POS_MODEL_KIND,
            &self.store,
            self.config.to_checkpoint_map(),
            extras,
            Some(self.vocab.clone()),
        )
    }

    /// Returns the immutable [`PosConfig`].
    pub const fn config(&self) -> &PosConfig {
        &self.config
    }

    /// Returns the [`MultiVocab`] used by this tagger.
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

    /// Runs a stateless inference forward pass (`ExecutionMode::Eval`) over tokenized sentences.
    pub fn forward(&self, sentences: &[Vec<String>]) -> Result<PosBatchLogits> {
        let (logits, _) = self.forward_internal(sentences, None, ExecutionMode::Eval, None)?;
        Ok(logits)
    }

    /// Predicts decoded `(upos, xpos, feats)` tuples per word for each sentence in `sentences`.
    pub fn predict_sentences(&self, sentences: &[Vec<String>]) -> Result<Vec<Vec<PosPrediction>>> {
        if sentences.is_empty() {
            return Ok(Vec::new());
        }
        let logits = self.forward(sentences)?;
        let upos_ids = argmax_last_dim_3d(&logits.upos)?;

        let xpos_slot_ids: Vec<Vec<Vec<usize>>> = logits
            .xpos
            .iter()
            .map(argmax_last_dim_3d)
            .collect::<Result<_>>()?;
        let feats_slot_ids: Vec<Vec<Vec<usize>>> = logits
            .feats
            .iter()
            .map(argmax_last_dim_3d)
            .collect::<Result<_>>()?;

        let mut results = Vec::with_capacity(sentences.len());
        for (b, &sent_len) in logits.sent_lens.iter().enumerate() {
            let mut sent_preds = Vec::with_capacity(sent_len);
            for t in 0..sent_len {
                let upos_id = upos_ids[b][t];
                let upos = self.upos_vocab.id2unit(upos_id)?.to_string();

                let xpos = match &self.xpos_vocab {
                    VocabEntry::Base(v) => v.id2unit(xpos_slot_ids[0][b][t])?.to_string(),
                    VocabEntry::Composite(comp) => {
                        let slot_vals: Vec<usize> = xpos_slot_ids
                            .iter()
                            .map(|slot| sanitize_composite_slot_id(slot[b][t]))
                            .collect();
                        comp.unmap_composite(&slot_vals)?
                    }
                    _ => "_".to_string(),
                };

                let feats_vals: Vec<usize> = feats_slot_ids
                    .iter()
                    .map(|slot| sanitize_composite_slot_id(slot[b][t]))
                    .collect();
                let feats = self.feats_vocab.unmap_composite(&feats_vals)?;

                sent_preds.push(PosPrediction { upos, xpos, feats });
            }
            results.push(sent_preds);
        }
        Ok(results)
    }

    /// Computes differentiable summed `CrossEntropyLoss(ignore_index = 0)` across `upos`, `xpos`,
    /// and `feats` in [`ExecutionMode::Train`].
    pub fn forward_loss(
        &self,
        sentences: &[Vec<String>],
        gold: &[PosGoldTags],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        if sentences.len() != gold.len() {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                format!(
                    "POS forward_loss sentence count ({}) does not match gold count ({})",
                    sentences.len(),
                    gold.len()
                ),
            ));
        }
        let (_, loss_opt) =
            self.forward_internal(sentences, Some(gold), ExecutionMode::Train, Some(rng))?;
        loss_opt.ok_or_else(|| {
            StanzaError::model(
                POS_MODEL_KIND,
                "POS forward_loss did not produce a loss tensor",
            )
        })
    }

    fn forward_internal(
        &self,
        sentences: &[Vec<String>],
        gold: Option<&[PosGoldTags]>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<(PosBatchLogits, Option<Tensor>)> {
        if sentences.is_empty() {
            return Err(StanzaError::model(
                POS_MODEL_KIND,
                "PosModel::forward requires at least one sentence",
            ));
        }
        for (i, s) in sentences.iter().enumerate() {
            if s.is_empty() {
                return Err(StanzaError::model(
                    POS_MODEL_KIND,
                    format!("PosModel::forward sentence {i} is empty"),
                ));
            }
        }

        let orig_lens: Vec<usize> = sentences.iter().map(Vec::len).collect();
        let indexed: Vec<usize> = (0..sentences.len()).collect();
        let (sorted_order, _) = sort_by_length_desc(indexed, |&idx| sentences[idx].len());
        let sorted_sents: Vec<Vec<String>> = sorted_order
            .iter()
            .map(|&idx| sentences[idx].clone())
            .collect();
        let sorted_lens: Vec<usize> = sorted_sents.iter().map(Vec::len).collect();
        let batch_size = sorted_sents.len();
        let max_len = sorted_lens[0];

        // Build input channels in exact upstream concatenation order:
        // word_emb -> trans_pretrained(pretrained_emb) -> char/charlm -> bert
        let mut packed_inputs = Vec::new();
        let mut reference_packed = None;

        if let Some(word_emb) = &self.word_emb {
            let word_ids = self.encode_word_ids(&sorted_sents, max_len)?;
            let emb = word_emb.forward(&word_ids, mode)?;
            let packed = pack_padded_sequence(&emb, &sorted_lens, true, true)?;
            if reference_packed.is_none() {
                reference_packed = Some(packed.clone());
            }
            packed_inputs.push(packed.data().clone());
        }

        if let Some(trans_pt) = &self.trans_pretrained {
            let pt = self.pretrain.as_ref().ok_or_else(|| {
                StanzaError::model(
                    POS_MODEL_KIND,
                    "PosModel requires Pretrain embeddings when pretrain=true",
                )
            })?;
            let pt_ids = encode_pretrain_ids(pt, &sorted_sents, max_len, &self.device)?;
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

        if self.config.char && self.config.char_emb_dim > 0 {
            if self.config.charlm {
                let fwd = self
                    .charmodel_forward
                    .as_ref()
                    .ok_or_else(|| StanzaError::model(POS_MODEL_KIND, "missing forward CharLm"))?;
                let bwd = self
                    .charmodel_backward
                    .as_ref()
                    .ok_or_else(|| StanzaError::model(POS_MODEL_KIND, "missing backward CharLm"))?;

                // DD:DQ-216 — Evaluate frozen CharLm in Eval mode to avoid dropout E404 and graph accumulation.
                let fwd_reps =
                    fwd.build_char_representation(&sorted_sents, ExecutionMode::Eval, None)?;
                let fwd_transformed = if let Some(tr) = &self.charmodel_forward_transform {
                    fwd_reps
                        .iter()
                        .map(|t| tr.forward(t, mode))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    fwd_reps
                };
                let fwd_padded = pad_sentence_tensors(&fwd_transformed, max_len, &self.device)?;
                let fwd_packed = pack_padded_sequence(&fwd_padded, &sorted_lens, true, true)?;
                if reference_packed.is_none() {
                    reference_packed = Some(fwd_packed.clone());
                }
                packed_inputs.push(fwd_packed.data().clone());

                let bwd_reps =
                    bwd.build_char_representation(&sorted_sents, ExecutionMode::Eval, None)?;
                let bwd_transformed = if let Some(tr) = &self.charmodel_backward_transform {
                    bwd_reps
                        .iter()
                        .map(|t| tr.forward(t, mode))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    bwd_reps
                };
                let bwd_padded = pad_sentence_tensors(&bwd_transformed, max_len, &self.device)?;
                let bwd_packed = pack_padded_sequence(&bwd_padded, &sorted_lens, true, true)?;
                packed_inputs.push(bwd_packed.data().clone());
            } else if let (Some(cm), Some(tc)) = (&self.charmodel, &self.trans_char) {
                let cv = self.char_vocab.as_ref().ok_or_else(|| {
                    StanzaError::model(POS_MODEL_KIND, "missing char vocab for CharacterModel")
                })?;
                let (char_tensor, word_lens) = encode_char_tensor(cv, &sorted_sents, &self.device)?;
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
                    POS_MODEL_KIND,
                    "PosModel has bert_hidden_dim > 0 but no ContextualEmbedder is attached",
                )
            })?;
            let sent_embs = bert.embed_sentences(&sorted_sents, mode)?;
            let bert_padded = pad_sentence_tensors(&sent_embs, max_len, &self.device)?;
            let bert_packed = pack_padded_sequence(&bert_padded, &sorted_lens, true, true)?;
            if reference_packed.is_none() {
                reference_packed = Some(bert_packed.clone());
            }
            packed_inputs.push(bert_packed.data().clone());
        }

        let template_packed = reference_packed.ok_or_else(|| {
            StanzaError::model(POS_MODEL_KIND, "no active input channels produced tensors")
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
            ExecutionMode::Eval => self.taggerlstm_h_init.as_eval_tensor(),
            ExecutionMode::Train => self.taggerlstm_h_init.as_tensor(),
        }
        .broadcast_as([
            2 * self.config.num_layers,
            batch_size,
            self.config.hidden_dim,
        ])?
        .contiguous()?;
        let c0 = match mode {
            ExecutionMode::Eval => self.taggerlstm_c_init.as_eval_tensor(),
            ExecutionMode::Train => self.taggerlstm_c_init.as_tensor(),
        }
        .broadcast_as([
            2 * self.config.num_layers,
            batch_size,
            self.config.hidden_dim,
        ])?
        .contiguous()?;
        let init_state = LstmState::new(h0, c0)?;

        let (lstm_out_packed, _) = self.taggerlstm.forward_packed(
            &lstm_in_packed,
            Some(&init_state),
            mode,
            rng.as_deref_mut(),
        )?;
        let lstm_out = lstm_out_packed.data();

        // UPOS head
        let upos_in = self.drop.forward(lstm_out, mode, rng.as_deref_mut())?;
        let upos_hid = Activation::Relu.forward(&self.upos_hid.forward(&upos_in, mode)?)?;
        let upos_pred_packed = self.upos_clf.forward(
            &self.drop.forward(&upos_hid, mode, rng.as_deref_mut())?,
            mode,
        )?;

        let mut total_loss = if mode == ExecutionMode::Train {
            Some(Tensor::scalar_f32(0.0, &self.device)?)
        } else {
            None
        };

        // Pack gold UPOS targets when training.
        let gold_upos_packed: Option<Vec<i64>> = if let Some(gold_slice) = gold {
            let has_upos = sorted_order
                .iter()
                .all(|&idx| gold_slice[idx].upos.is_some());
            if has_upos {
                let mut padded = vec![PAD_ID as i64; batch_size * max_len];
                for (b, &orig_idx) in sorted_order.iter().enumerate() {
                    if let Some(tags) = &gold_slice[orig_idx].upos {
                        if tags.len() != sorted_lens[b] {
                            return Err(StanzaError::model(
                                POS_MODEL_KIND,
                                format!(
                                    "gold upos length {} does not match sentence length {}",
                                    tags.len(),
                                    sorted_lens[b]
                                ),
                            ));
                        }
                        for (t, tag) in tags.iter().enumerate() {
                            padded[b * max_len + t] = self.upos_vocab.unit2id(tag) as i64;
                        }
                    }
                }
                let packed_ids = pack_i64_targets(&padded, max_len, &sorted_lens);
                if let Some(loss_acc) = total_loss {
                    let upos_loss =
                        cross_entropy_with_ignore(&upos_pred_packed, &packed_ids, PAD_ID as i64)?;
                    total_loss = Some(loss_acc.add(&upos_loss)?);
                }
                Some(packed_ids)
            } else {
                None
            }
        } else {
            None
        };

        // Parent representation for secondary heads (xpos, feats)
        let parent_rep = if self.config.share_hid {
            None
        } else {
            match self.config.tag_column_link {
                TagColumnLink::Hidden => {
                    if self.config.detach_parent_tags {
                        Some(upos_hid.detach())
                    } else {
                        Some(upos_hid.clone())
                    }
                }
                TagColumnLink::TagEmb => {
                    let emb_layer = self.upos_emb.as_ref().ok_or_else(|| {
                        StanzaError::model(
                            POS_MODEL_KIND,
                            "upos_emb missing in TagColumnLink::TagEmb mode",
                        )
                    })?;
                    let tag_ids_tensor = if mode == ExecutionMode::Train
                        && let Some(gold_ids) = &gold_upos_packed
                    {
                        let u32_ids: Vec<u32> = gold_ids.iter().map(|&id| id as u32).collect();
                        Tensor::from_slice_u32(&u32_ids, [u32_ids.len()], &self.device)?
                    } else {
                        upos_pred_packed.argmax(1)?
                    };
                    Some(emb_layer.forward(&tag_ids_tensor, mode)?)
                }
            }
        };

        // XPOS head
        let xpos_packed_logits = self.forward_tag_head(
            &self.xpos_head,
            lstm_out,
            &upos_hid,
            parent_rep.as_ref(),
            mode,
            rng.as_deref_mut(),
        )?;
        if let Some(gold_slice) = gold {
            let has_xpos = sorted_order
                .iter()
                .all(|&idx| gold_slice[idx].xpos.is_some());
            if has_xpos {
                match &self.xpos_vocab {
                    VocabEntry::Base(v) => {
                        let mut padded = vec![PAD_ID as i64; batch_size * max_len];
                        for (b, &orig_idx) in sorted_order.iter().enumerate() {
                            if let Some(tags) = &gold_slice[orig_idx].xpos {
                                if tags.len() != sorted_lens[b] {
                                    return Err(StanzaError::model(
                                        POS_MODEL_KIND,
                                        "gold xpos length mismatch",
                                    ));
                                }
                                for (t, tag) in tags.iter().enumerate() {
                                    padded[b * max_len + t] = v.unit2id(tag) as i64;
                                }
                            }
                        }
                        let packed_ids = pack_i64_targets(&padded, max_len, &sorted_lens);
                        if let Some(loss_acc) = total_loss {
                            let l = cross_entropy_with_ignore(
                                &xpos_packed_logits[0],
                                &packed_ids,
                                PAD_ID as i64,
                            )?;
                            total_loss = Some(loss_acc.add(&l)?);
                        }
                    }
                    VocabEntry::Composite(comp) => {
                        total_loss = accumulate_composite_loss(
                            total_loss,
                            &xpos_packed_logits,
                            comp,
                            &sorted_order,
                            &sorted_lens,
                            max_len,
                            |orig_idx| gold_slice[orig_idx].xpos.as_deref(),
                        )?;
                    }
                    _ => {}
                }
            }
        }

        // FEATS head
        let feats_packed_logits = self.forward_tag_head(
            &self.feats_head,
            lstm_out,
            &upos_hid,
            parent_rep.as_ref(),
            mode,
            rng,
        )?;
        if let Some(gold_slice) = gold {
            let has_feats = sorted_order
                .iter()
                .all(|&idx| gold_slice[idx].feats.is_some());
            if has_feats {
                total_loss = accumulate_composite_loss(
                    total_loss,
                    &feats_packed_logits,
                    &self.feats_vocab,
                    &sorted_order,
                    &sorted_lens,
                    max_len,
                    |orig_idx| gold_slice[orig_idx].feats.as_deref(),
                )?;
            }
        }

        // Pad packed logits and restore original sentence ordering.
        let upos_padded =
            pad_and_unsort(&template_packed, &upos_pred_packed, max_len, &sorted_order)?;
        let xpos_padded = xpos_packed_logits
            .iter()
            .map(|t| pad_and_unsort(&template_packed, t, max_len, &sorted_order))
            .collect::<Result<Vec<_>>>()?;
        let feats_padded = feats_packed_logits
            .iter()
            .map(|t| pad_and_unsort(&template_packed, t, max_len, &sorted_order))
            .collect::<Result<Vec<_>>>()?;

        Ok((
            PosBatchLogits {
                upos: upos_padded,
                xpos: xpos_padded,
                feats: feats_padded,
                sent_lens: orig_lens,
            },
            total_loss,
        ))
    }

    fn forward_tag_head(
        &self,
        head: &TagHead,
        lstm_out: &Tensor,
        upos_hid: &Tensor,
        parent: Option<&Tensor>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<Tensor>> {
        match head {
            TagHead::Single { hid, clf } => {
                let h = if let Some(hid_lin) = hid {
                    let dropped = self.drop.forward(lstm_out, mode, rng.as_deref_mut())?;
                    Activation::Relu.forward(&hid_lin.forward(&dropped, mode)?)?
                } else {
                    upos_hid.clone()
                };
                let logits = clf.forward(&h, parent, &self.drop, mode, rng)?;
                Ok(vec![logits])
            }
            TagHead::Composite { hid, clfs } => {
                let h = if let Some(hid_lin) = hid {
                    let dropped = self.drop.forward(lstm_out, mode, rng.as_deref_mut())?;
                    Activation::Relu.forward(&hid_lin.forward(&dropped, mode)?)?
                } else {
                    upos_hid.clone()
                };
                let mut outs = Vec::with_capacity(clfs.len());
                for clf in clfs {
                    outs.push(clf.forward(&h, parent, &self.drop, mode, rng.as_deref_mut())?);
                }
                Ok(outs)
            }
        }
    }

    fn encode_word_ids(&self, sentences: &[Vec<String>], max_len: usize) -> Result<Tensor> {
        let mut ids = vec![PAD_ID; sentences.len() * max_len];
        for (b, sent) in sentences.iter().enumerate() {
            for (t, word) in sent.iter().enumerate() {
                ids[b * max_len + t] = self.word_vocab.unit2id(word);
            }
        }
        usize_slice_to_u32_tensor(&ids, [sentences.len(), max_len], &self.device)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tag_head(
    name: &str,
    entry: &VocabEntry,
    config: &PosConfig,
    lstm_out_dim: usize,
    parent_size: usize,
    tag_hid_scope: &stanza_resf_nn::ParamScope,
    tag_clf_scope: &stanza_resf_nn::ParamScope,
    rng: &mut DeterministicRng,
) -> Result<TagHead> {
    let make_clf = |scope: &stanza_resf_nn::ParamScope,
                    in_size: usize,
                    out_size: usize,
                    rng: &mut DeterministicRng|
     -> Result<TagHeadClassifier> {
        if config.share_hid {
            Ok(TagHeadClassifier::SharedLinear(Linear::new_with_init(
                scope,
                in_size,
                out_size,
                true,
                InitStrategy::Zeros,
                InitStrategy::Zeros,
                rng,
            )?))
        } else {
            Ok(TagHeadClassifier::Biaffine(BiaffineScorer::new(
                scope,
                in_size,
                parent_size,
                out_size,
            )?))
        }
    };

    match entry {
        VocabEntry::Base(v) => {
            let in_size = config.deep_biaff_hidden_dim;
            let hid = if config.share_hid {
                None
            } else {
                Some(Linear::new(
                    &tag_hid_scope.push(name),
                    lstm_out_dim,
                    in_size,
                    true,
                    rng,
                )?)
            };
            let clf = make_clf(&tag_clf_scope.push(name), in_size, v.len(), rng)?;
            Ok(TagHead::Single { hid, clf })
        }
        VocabEntry::Composite(comp) => {
            let in_size = if config.share_hid {
                config.deep_biaff_hidden_dim
            } else {
                config.composite_deep_biaff_hidden_dim
            };
            let hid = if config.share_hid {
                None
            } else {
                Some(Linear::new(
                    &tag_hid_scope.push(name),
                    lstm_out_dim,
                    in_size,
                    true,
                    rng,
                )?)
            };
            let col_scope = tag_clf_scope.push(name);
            let mut clfs = Vec::with_capacity(comp.len());
            for (slot_idx, slot_len) in comp.lens().into_iter().enumerate() {
                let slot_scope = col_scope.push(&slot_idx.to_string());
                clfs.push(make_clf(&slot_scope, in_size, slot_len, rng)?);
            }
            Ok(TagHead::Composite { hid, clfs })
        }
        _ => Err(StanzaError::model(
            POS_MODEL_KIND,
            format!("unsupported vocab entry kind for POS column '{name}'"),
        )),
    }
}

fn require_base_vocab(multi: &MultiVocab, key: &str) -> Result<Vocab> {
    match multi.get(key) {
        Some(VocabEntry::Base(v)) => Ok(v.clone()),
        Some(_) => Err(StanzaError::model(
            POS_MODEL_KIND,
            format!("MultiVocab key '{key}' must be a base Vocab"),
        )),
        None => Err(StanzaError::model(
            POS_MODEL_KIND,
            format!("MultiVocab missing required key '{key}'"),
        )),
    }
}

fn require_composite_vocab(multi: &MultiVocab, key: &str) -> Result<CompositeVocab> {
    match multi.get(key) {
        Some(VocabEntry::Composite(c)) => Ok(c.clone()),
        Some(_) => Err(StanzaError::model(
            POS_MODEL_KIND,
            format!("MultiVocab key '{key}' must be a CompositeVocab"),
        )),
        None => Err(StanzaError::model(
            POS_MODEL_KIND,
            format!("MultiVocab missing required key '{key}'"),
        )),
    }
}

fn resolve_pos_vocab(checkpoint: &Checkpoint) -> Result<(MultiVocab, Vec<String>)> {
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
        POS_MODEL_KIND,
        "POS checkpoint missing vocabulary metadata",
    ))
}

/// Shared helper performing a second-pass `'bert_lora'` load when advertised in checkpoint extras.
pub(crate) fn load_optional_bert_lora(
    path: &Path,
    ckpt: &Checkpoint,
    device: &ComputeDevice,
    options: &CheckpointLoadOptions,
) -> Result<Option<LoraAdapter>> {
    // DD:DQ-134 — Second-pass 'bert_lora' load via layer-5 CheckpointLoadOptions::with_top_level_key.
    let has_lora = matches!(
        ckpt.metadata.extras.get("bert_lora"),
        Some(val) if !matches!(val, CheckpointValue::Null)
    );
    if !has_lora {
        return Ok(None);
    }
    let lora_opts = options.clone().with_top_level_key("bert_lora");
    let lora_ckpt = load_model_bundle(path, device, &lora_opts)?;
    let adapter = LoraAdapter::from_checkpoint(&lora_ckpt)?;
    Ok(Some(adapter))
}

pub(crate) fn encode_pretrain_ids(
    pretrain: &Pretrain,
    sentences: &[Vec<String>],
    max_len: usize,
    device: &ComputeDevice,
) -> Result<Tensor> {
    let vocab = pretrain.vocab();
    let mut ids = vec![PAD_ID; sentences.len() * max_len];
    for (b, sent) in sentences.iter().enumerate() {
        for (t, word) in sent.iter().enumerate() {
            let mut id = vocab.unit2id(word);
            if id == UNK_ID {
                let lower = word.to_lowercase();
                id = vocab.unit2id(&lower);
            }
            ids[b * max_len + t] = id;
        }
    }
    usize_slice_to_u32_tensor(&ids, [sentences.len(), max_len], device)
}

pub(crate) fn encode_char_tensor(
    char_vocab: &CharVocab,
    sentences: &[Vec<String>],
    device: &ComputeDevice,
) -> Result<(Tensor, Vec<usize>)> {
    let mut word_chars: Vec<Vec<usize>> = Vec::new();
    let mut max_word_len = 1usize;
    for sent in sentences {
        for word in sent {
            let mut ids: Vec<usize> = word.chars().map(|ch| char_vocab.char2id(ch)).collect();
            if ids.is_empty() {
                ids.push(UNK_ID);
            }
            if ids.len() > max_word_len {
                max_word_len = ids.len();
            }
            word_chars.push(ids);
        }
    }
    let num_words = word_chars.len();
    let mut flat = vec![PAD_ID; num_words * max_word_len];
    let mut word_lens = Vec::with_capacity(num_words);
    for (i, chars) in word_chars.iter().enumerate() {
        word_lens.push(chars.len());
        for (j, &cid) in chars.iter().enumerate() {
            flat[i * max_word_len + j] = cid;
        }
    }
    let tensor = usize_slice_to_u32_tensor(&flat, [num_words, max_word_len], device)?;
    Ok((tensor, word_lens))
}

pub(crate) fn pad_sentence_tensors(
    sent_tensors: &[Tensor],
    max_len: usize,
    device: &ComputeDevice,
) -> Result<Tensor> {
    if sent_tensors.is_empty() {
        return Err(StanzaError::model(
            POS_MODEL_KIND,
            "pad_sentence_tensors requires at least one sentence tensor",
        ));
    }
    let first_dims = sent_tensors[0].dims();
    if first_dims.len() != 2 {
        return Err(StanzaError::model(
            POS_MODEL_KIND,
            format!(
                "pad_sentence_tensors expects 2D [L, D] tensors, got {}",
                sent_tensors[0].shape()
            ),
        ));
    }
    let feat_dim = first_dims[1];
    let dtype = sent_tensors[0].dtype();
    let mut padded_rows = Vec::with_capacity(sent_tensors.len());
    for t in sent_tensors {
        let t_dev = t.to_device(device)?;
        let len = t_dev.dims()[0];
        if len < max_len {
            let pad = Tensor::zeros([max_len - len, feat_dim], dtype, device)?;
            padded_rows.push(Tensor::cat(&[&t_dev, &pad], 0)?);
        } else {
            padded_rows.push(t_dev);
        }
    }
    let refs: Vec<&Tensor> = padded_rows.iter().collect();
    Tensor::stack(&refs, 0)
}

fn pack_i64_targets(padded: &[i64], max_len: usize, sorted_lens: &[usize]) -> Vec<i64> {
    let mut packed = Vec::new();
    let batch_size = sorted_lens.len();
    for t in 0..max_len {
        for (b, &len) in sorted_lens.iter().enumerate().take(batch_size) {
            if t < len {
                packed.push(padded[b * max_len + t]);
            }
        }
    }
    packed
}

#[allow(clippy::too_many_arguments)]
fn accumulate_composite_loss<'a, F>(
    mut total_loss: Option<Tensor>,
    slot_logits: &[Tensor],
    comp: &CompositeVocab,
    sorted_order: &[usize],
    sorted_lens: &[usize],
    max_len: usize,
    get_tags: F,
) -> Result<Option<Tensor>>
where
    F: Fn(usize) -> Option<&'a [String]>,
{
    let num_slots = comp.len();
    let batch_size = sorted_order.len();
    let mut slot_padded = vec![vec![PAD_ID as i64; batch_size * max_len]; num_slots];
    for (b, &orig_idx) in sorted_order.iter().enumerate() {
        if let Some(tags) = get_tags(orig_idx) {
            if tags.len() != sorted_lens[b] {
                return Err(StanzaError::model(
                    POS_MODEL_KIND,
                    "gold composite tag length mismatch",
                ));
            }
            for (t, tag) in tags.iter().enumerate() {
                let ids = comp.map_composite(tag)?;
                for (slot, &id) in ids.iter().enumerate() {
                    slot_padded[slot][b * max_len + t] = id as i64;
                }
            }
        }
    }
    for (slot, logits) in slot_logits.iter().enumerate() {
        let packed_ids = pack_i64_targets(&slot_padded[slot], max_len, sorted_lens);
        if let Some(loss_acc) = total_loss {
            let l = cross_entropy_with_ignore(logits, &packed_ids, PAD_ID as i64)?;
            total_loss = Some(loss_acc.add(&l)?);
        }
    }
    Ok(total_loss)
}

fn pad_and_unsort(
    template: &stanza_resf_nn::PackedSequence,
    packed_data: &Tensor,
    max_len: usize,
    sorted_order: &[usize],
) -> Result<Tensor> {
    let packed = template.with_data(packed_data.clone())?;
    let (padded, _) = pad_packed_sequence(&packed, true, 0.0, Some(max_len))?;
    let batch_size = sorted_order.len();
    let mut rows = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        rows.push(padded.narrow(0, b, 1)?.squeeze(0)?);
    }
    let unsorted = unsort_vec(rows, sorted_order)?;
    let refs: Vec<&Tensor> = unsorted.iter().collect();
    Tensor::stack(&refs, 0)
}

fn sanitize_composite_slot_id(id: usize) -> usize {
    if id == PAD_ID || id == UNK_ID || id == ROOT_ID {
        EMPTY_ID
    } else {
        id
    }
}

fn argmax_last_dim_3d(tensor: &Tensor) -> Result<Vec<Vec<usize>>> {
    let dims = tensor.dims();
    if dims.len() != 3 {
        return Err(StanzaError::model(
            POS_MODEL_KIND,
            format!("expected 3D logits [B, L, C], got {}", tensor.shape()),
        ));
    }
    let (b_sz, seq_len, _c) = (dims[0], dims[1], dims[2]);
    let argmax = tensor
        .argmax(2)?
        .to_device(&ComputeDevice::cpu())?
        .to_vec_u32()?;
    let mut out = Vec::with_capacity(b_sz);
    for b in 0..b_sz {
        let mut row = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            row.push(argmax[b * seq_len + t] as usize);
        }
        out.push(row);
    }
    Ok(out)
}
