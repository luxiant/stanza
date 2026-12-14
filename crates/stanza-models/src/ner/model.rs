//! Multi-representation BiLSTM + Linear-Chain CRF Named Entity Recognizer (`NerModel`, `DQ-152`).
//!
//! Mirrors `stanza/models/ner/{model.py, trainer.py, data.py, vocab.py}` parameter keys and
//! channel concatenation order:
//! `word_emb (+ delta_emb)` → `bert` → `charlm (fwd, bwd)` / `charmodel` →
//! `WordDropout` → `Dropout` → `LockedDropout` → optional `input_transform` →
//! `taggerlstm` (`PackedSequence`) → `Dropout` → `LockedDropout` →
//! `tag_clfs.{i}` (`connect_output_layers`) → `crits.{i}` (`LinearChainCrf`).

// DD:DQ-152 — Implements single-model inference/training NerModel with multi-representation embeddings, BiLSTM, and LinearChainCrf.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus PyTorch .pt checkpoints with legacy key remapping.
// DD:DQ-150 — Integrates isolated PEFT 'bert_lora' adapters alongside shared FoundationCache backbones.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::vocab::{
    CharVocab, CompositeVocab, EMPTY_ID, MultiVocab, PAD_ID, UNK_ID, VOCAB_PREFIX_SIZE, Vocab,
    VocabEntry,
};
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    BiLstm, CharLm, CharModelConfig, CharacterModel, Checkpoint, CheckpointFormat,
    CheckpointLoadOptions, CheckpointMetadata, CheckpointValue, ComputeDevice, ContextualEmbedder,
    CrfConfig, DeterministicRng, Dropout, Embedding, ExecutionMode, InitStrategy, Linear,
    LinearChainCrf, LockedDropout, LoraAdapter, LstmConfig, Param, ParamStore, Pretrain, Tensor,
    WordDropout, save_checkpoint,
};

use crate::bridge::{infer_lora_config, load_lora_adapter_from_path};
use crate::common::{
    ConfigReader, extract_multi_vocab, load_model_bundle, new_param_store, sort_by_length_desc,
    unsort_vec, usize_slice_to_u32_tensor,
};
use crate::ner::tags::{fix_singleton_tags, map_ner_state_dict_key, remap_legacy_ner_state_dict};

/// Default NER sentence batch size (upstream `ner_tagger.py`).
pub const DEFAULT_NER_BATCH_SIZE: usize = 32;

/// Default NER maximum word budget per batch (upstream `ner_tagger.py`).
pub const DEFAULT_NER_MAX_BATCH_WORDS: usize = 800;

/// Hyperparameter configuration for [`NerModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NerConfig {
    /// Language / treebank shorthand.
    pub lang: String,
    /// Static + delta word embedding dimensionality (`0` disables static/delta word embeddings).
    pub word_emb_dim: usize,
    /// Whether character representations (`charlm` or `CharacterModel`) are enabled.
    pub char: bool,
    /// Whether pretrained forward/backward `CharLm` is used instead of trainable `CharacterModel`.
    pub charlm: bool,
    /// Character embedding dimension (used when `char` is enabled).
    pub char_emb_dim: usize,
    /// Character BiLSTM hidden dimension per direction (when `!charlm`).
    pub char_hidden_dim: usize,
    /// Number of layers in `CharacterModel` (default `1`).
    pub char_num_layers: usize,
    /// Recurrent dropout inside `CharacterModel`.
    pub char_rec_dropout: f64,
    /// Whether characters are lowercased before character encoding (default `false`).
    pub char_lowercase: bool,
    /// Whether surface words are lowercased for `word`/`delta` vocab lookup (default `true`).
    pub lowercase: bool,
    /// Whether word/delta embeddings are fine-tuned during training (default `true`).
    pub emb_finetune: bool,
    /// Whether a linear `input_transform` layer precedes `taggerlstm` (default `true`).
    pub input_transform: bool,
    /// BiLSTM hidden dimension per direction (upstream default `256`).
    pub hidden_dim: usize,
    /// Number of stacked BiLSTM layers (upstream default `1`).
    pub num_layers: usize,
    /// Standard dropout probability (upstream default `0.5`).
    pub dropout: f64,
    /// Word dropout probability (upstream default `0.01`).
    pub word_dropout: f64,
    /// Variational locked dropout probability (upstream default `0.0`).
    pub locked_dropout: f64,
    /// Tagging scheme (`"bioes"` or `"bio"`).
    pub scheme: String,
    /// Whether output column `i` receives concatenated logits from column `i - 1`.
    pub connect_output_layers: bool,
    /// Which tag column index to decode during inference (default `0`).
    pub predict_tagset: usize,
    /// Optional contextual Transformer backbone identifier / local path.
    pub bert_model: Option<String>,
    /// Optional number of top Transformer layers mixed by `bert_layer_mix`.
    pub bert_hidden_layers: Option<usize>,
    /// Whether PEFT (`bert_lora`) adapter weights are attached.
    pub use_peft: bool,
    /// Default sentence batch size (`32`).
    pub batch_size: usize,
    /// Default word budget per batch (`800`).
    pub max_batch_words: usize,
    /// Optional maximum sentence length; sentences exceeding this length are chunked and rejoined.
    pub max_sentence_length: Option<usize>,
}

impl NerConfig {
    /// Creates a [`NerConfig`] with upstream Stanza defaults.
    pub fn new(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            word_emb_dim: 100,
            char: true,
            charlm: false,
            char_emb_dim: 100,
            char_hidden_dim: 100,
            char_num_layers: 1,
            char_rec_dropout: 0.0,
            char_lowercase: false,
            lowercase: true,
            emb_finetune: true,
            input_transform: true,
            hidden_dim: 256,
            num_layers: 1,
            dropout: 0.5,
            word_dropout: 0.01,
            locked_dropout: 0.0,
            scheme: "bioes".to_string(),
            connect_output_layers: false,
            predict_tagset: 0,
            bert_model: None,
            bert_hidden_layers: None,
            use_peft: false,
            batch_size: DEFAULT_NER_BATCH_SIZE,
            max_batch_words: DEFAULT_NER_MAX_BATCH_WORDS,
            max_sentence_length: None,
        }
    }

    /// Validates configuration invariants, returning `E406` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0 || self.num_layers == 0 {
            return Err(StanzaError::model(
                "ner",
                format!(
                    "hidden_dim ({}) and num_layers ({}) must be positive",
                    self.hidden_dim, self.num_layers
                ),
            ));
        }
        for (name, p) in [
            ("dropout", self.dropout),
            ("word_dropout", self.word_dropout),
            ("locked_dropout", self.locked_dropout),
            ("char_rec_dropout", self.char_rec_dropout),
        ] {
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(StanzaError::model(
                    "ner",
                    format!("{name} must be in [0.0, 1.0), got {p}"),
                ));
            }
        }
        if let Some(0) = self.max_sentence_length {
            return Err(StanzaError::model(
                "ner",
                "max_sentence_length must be positive when specified",
            ));
        }
        Ok(())
    }

    /// Parses a [`NerConfig`] from a checkpoint hyperparameter map.
    pub fn from_checkpoint_map(map: &BTreeMap<String, CheckpointValue>) -> Result<Self> {
        let reader = ConfigReader::new("ner", map);
        let lang = reader
            .str_or("shorthand", reader.str_or("lang", "en")?)?
            .to_string();
        let word_emb_dim = reader.usize_or("word_emb_dim", 100)?;
        let char_flag = reader.bool_or("char", true)?;
        let charlm = reader.bool_or("charlm", false)?;
        let char_emb_dim = reader.usize_or("char_emb_dim", 100)?;
        let char_hidden_dim = reader.usize_or("char_hidden_dim", 100)?;
        let char_num_layers = reader.usize_or("char_num_layers", 1)?;
        let char_rec_dropout = reader.f64_or("char_rec_dropout", 0.0)?;
        let char_lowercase = reader.bool_or("char_lowercase", false)?;
        let lowercase = reader.bool_or("lowercase", true)?;
        let emb_finetune = reader.bool_or("emb_finetune", true)?;
        let input_transform = reader.bool_or("input_transform", false)?;
        let hidden_dim = reader.usize_or("hidden_dim", 256)?;
        let num_layers = reader.usize_or("num_layers", 1)?;
        let dropout = reader.f64_or("dropout", 0.5)?;
        let word_dropout = reader.f64_or("word_dropout", 0.01)?;
        let locked_dropout = reader.f64_or("locked_dropout", 0.0)?;
        let scheme = reader.str_or("scheme", "bioes")?.to_string();
        let connect_output_layers = reader.bool_or("connect_output_layers", false)?;
        let predict_tagset = reader.usize_or("predict_tagset", 0)?;
        let bert_model = reader
            .optional_str("bert_model")?
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let bert_hidden_layers = match map.get("bert_hidden_layers") {
            Some(CheckpointValue::Int(n)) if *n > 0 => Some(*n as usize),
            _ => None,
        };
        let use_peft = reader.bool_or("use_peft", false)?;
        let batch_size = reader.usize_or("batch_size", DEFAULT_NER_BATCH_SIZE)?;
        let max_batch_words = reader.usize_or("max_batch_words", DEFAULT_NER_MAX_BATCH_WORDS)?;
        let max_sentence_length = match map.get("max_sentence_length") {
            Some(CheckpointValue::Int(n)) if *n > 0 => Some(*n as usize),
            _ => None,
        };

        let cfg = Self {
            lang,
            word_emb_dim,
            char: char_flag,
            charlm,
            char_emb_dim,
            char_hidden_dim,
            char_num_layers,
            char_rec_dropout,
            char_lowercase,
            lowercase,
            emb_finetune,
            input_transform,
            hidden_dim,
            num_layers,
            dropout,
            word_dropout,
            locked_dropout,
            scheme,
            connect_output_layers,
            predict_tagset,
            bert_model,
            bert_hidden_layers,
            use_peft,
            batch_size,
            max_batch_words,
            max_sentence_length,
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
            "shorthand".to_string(),
            CheckpointValue::String(self.lang.clone()),
        );
        map.insert(
            "word_emb_dim".to_string(),
            CheckpointValue::Int(self.word_emb_dim as i64),
        );
        map.insert("char".to_string(), CheckpointValue::Bool(self.char));
        map.insert("charlm".to_string(), CheckpointValue::Bool(self.charlm));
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
        map.insert(
            "char_lowercase".to_string(),
            CheckpointValue::Bool(self.char_lowercase),
        );
        map.insert(
            "lowercase".to_string(),
            CheckpointValue::Bool(self.lowercase),
        );
        map.insert(
            "emb_finetune".to_string(),
            CheckpointValue::Bool(self.emb_finetune),
        );
        map.insert(
            "input_transform".to_string(),
            CheckpointValue::Bool(self.input_transform),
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
            "word_dropout".to_string(),
            CheckpointValue::Float(self.word_dropout),
        );
        map.insert(
            "locked_dropout".to_string(),
            CheckpointValue::Float(self.locked_dropout),
        );
        map.insert(
            "scheme".to_string(),
            CheckpointValue::String(self.scheme.clone()),
        );
        map.insert(
            "connect_output_layers".to_string(),
            CheckpointValue::Bool(self.connect_output_layers),
        );
        map.insert(
            "predict_tagset".to_string(),
            CheckpointValue::Int(self.predict_tagset as i64),
        );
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
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        map.insert(
            "max_batch_words".to_string(),
            CheckpointValue::Int(self.max_batch_words as i64),
        );
        if let Some(max_len) = self.max_sentence_length {
            map.insert(
                "max_sentence_length".to_string(),
                CheckpointValue::Int(max_len as i64),
            );
        }
        map
    }
}

/// Single-model inference and training neural NER tagger (`DQ-152`).
pub struct NerModel {
    config: NerConfig,
    store: ParamStore,
    device: ComputeDevice,
    vocab: MultiVocab,
    word_vocab: Option<Vocab>,
    delta_vocab: Option<Vocab>,
    char_vocab: Option<CharVocab>,
    tag_vocab: CompositeVocab,
    pretrain: Option<Arc<Pretrain>>,
    word_emb: Option<Embedding>,
    delta_emb: Option<Embedding>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    charmodel: Option<CharacterModel>,
    bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    #[allow(dead_code)]
    bert_layer_mix: Option<Linear>,
    lora_adapter: Option<LoraAdapter>,
    input_transform: Option<Linear>,
    taggerlstm: BiLstm,
    taggerlstm_h_init: Param,
    taggerlstm_c_init: Param,
    tag_clfs: Vec<Linear>,
    crits: Vec<LinearChainCrf>,
    drop: Dropout,
    worddrop: WordDropout,
    lockeddrop: LockedDropout,
}

impl std::fmt::Debug for NerModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NerModel")
            .field("lang", &self.config.lang)
            .field("hidden_dim", &self.config.hidden_dim)
            .field("num_output_layers", &self.tag_clfs.len())
            .field("has_bert", &self.bert_embedder.is_some())
            .field("has_lora", &self.lora_adapter.is_some())
            .finish()
    }
}

impl NerModel {
    /// Constructs a freshly initialized [`NerModel`] on `device`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: NerConfig,
        vocab: MultiVocab,
        pretrain: Option<Arc<Pretrain>>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let word_vocab = extract_opt_base_vocab(&vocab, "word")?;
        let delta_vocab = extract_opt_base_vocab(&vocab, "delta")?;
        let char_vocab = extract_opt_char_vocab(&vocab, "char")?;
        let tag_vocab = extract_ner_tag_vocab(&vocab)?;

        if config.predict_tagset >= tag_vocab.len() {
            return Err(StanzaError::model(
                "ner",
                format!(
                    "predict_tagset ({}) out of bounds for {} tag column(s)",
                    config.predict_tagset,
                    tag_vocab.len()
                ),
            ));
        }

        let store = new_param_store(&device);
        let root = store.scope("");
        let mut input_size = 0usize;

        let mut word_emb = None;
        let mut delta_emb = None;
        if config.word_emb_dim > 0 {
            let has_word_channel = word_vocab.is_some() || pretrain.is_some();
            if let Some(ref wv) = word_vocab {
                let is_unsaved_frozen =
                    pretrain.is_some() && (!config.emb_finetune || delta_vocab.is_some());
                if !is_unsaved_frozen {
                    let emb = Embedding::new(
                        &root.push("word_emb"),
                        wv.len(),
                        config.word_emb_dim,
                        Some(PAD_ID),
                        rng,
                    )?;
                    if let Some(ref pt) = pretrain
                        && pt.vocab().len() == wv.len()
                        && pt.emb_dim() == config.word_emb_dim
                    {
                        emb.weight().set(pt.emb())?;
                    }
                    if !config.emb_finetune {
                        emb.weight().set_requires_grad(false);
                    }
                    word_emb = Some(emb);
                }
            }
            if let Some(ref dv) = delta_vocab {
                let d_emb = Embedding::new_with_init(
                    &root.push("delta_emb"),
                    dv.len(),
                    config.word_emb_dim,
                    Some(PAD_ID),
                    InitStrategy::Zeros,
                    rng,
                )?;
                if !config.emb_finetune {
                    d_emb.weight().set_requires_grad(false);
                }
                delta_emb = Some(d_emb);
            }
            if has_word_channel || delta_vocab.is_some() {
                input_size += config.word_emb_dim;
            }
        }

        let mut bert_layer_mix = None;
        if config.bert_model.is_some() || bert_embedder.is_some() {
            let Some(ref embedder) = bert_embedder else {
                return Err(StanzaError::model(
                    "ner",
                    "NER model requires a ContextualEmbedder when bert_model is configured",
                ));
            };
            if let Some(hl) = config.bert_hidden_layers
                && hl > 0
            {
                let mix = Linear::new_with_init(
                    &root.push("bert_layer_mix"),
                    hl,
                    1,
                    false,
                    InitStrategy::Zeros,
                    InitStrategy::Zeros,
                    rng,
                )?;
                bert_layer_mix = Some(mix);
            }
            input_size += embedder.hidden_size();
        }

        let mut charmodel = None;
        if config.char && config.char_emb_dim > 0 {
            if config.charlm {
                let (Some(fwd), Some(bwd)) = (&forward_charlm, &backward_charlm) else {
                    return Err(StanzaError::model(
                        "ner",
                        "charlm is enabled, but forward or backward CharLm was not provided",
                    ));
                };
                input_size += fwd.hidden_dim() + bwd.hidden_dim();
            } else {
                let cv = char_vocab.as_ref().ok_or_else(|| {
                    StanzaError::model("ner", "NER vocab missing 'char' for CharacterModel")
                })?;
                let cm_cfg =
                    CharModelConfig::new(cv.len(), config.char_emb_dim, config.char_hidden_dim)
                        .with_char_num_layers(config.char_num_layers)
                        .with_bidirectional(true)
                        .with_attention(false)
                        .with_dropout(config.dropout)
                        .with_rec_dropout(config.char_rec_dropout);
                charmodel = Some(CharacterModel::new(&root.push("charmodel"), cm_cfg, rng)?);
                input_size += config.char_hidden_dim * 2;
            }
        }

        if input_size == 0 {
            return Err(StanzaError::model(
                "ner",
                "NER model must enable at least one input channel (word/delta, char/charlm, or bert)",
            ));
        }

        let input_transform = if config.input_transform {
            Some(Linear::new(
                &root.push("input_transform"),
                input_size,
                input_size,
                true,
                rng,
            )?)
        } else {
            None
        };

        let lstm_cfg = LstmConfig::new(input_size, config.hidden_dim)
            .with_num_layers(config.num_layers)
            .with_batch_first(true)
            .with_bidirectional(true)
            .with_dropout(if config.num_layers > 1 {
                config.dropout
            } else {
                0.0
            });
        let taggerlstm = BiLstm::new(&root.push("taggerlstm"), lstm_cfg, rng)?;

        let dtype = root.default_dtype();
        let init_shape = [2 * config.num_layers, 1, config.hidden_dim];
        let taggerlstm_h_init =
            root.get_or_init("taggerlstm_h_init", init_shape, dtype, false, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let taggerlstm_c_init =
            root.get_or_init("taggerlstm_c_init", init_shape, dtype, false, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;

        let tag_lens = tag_vocab.lens();
        let clfs_scope = root.push("tag_clfs");
        let crits_scope = root.push("crits");
        let mut tag_clfs = Vec::with_capacity(tag_lens.len());
        let mut crits = Vec::with_capacity(tag_lens.len());
        for (col_idx, &num_tags) in tag_lens.iter().enumerate() {
            let in_dim = if config.connect_output_layers && col_idx > 0 {
                config.hidden_dim * 2 + tag_lens[col_idx - 1]
            } else {
                config.hidden_dim * 2
            };
            let clf = Linear::new_with_init(
                &clfs_scope.push(&col_idx.to_string()),
                in_dim,
                num_tags,
                true,
                InitStrategy::XavierUniform { gain: 1.0 },
                InitStrategy::Zeros,
                rng,
            )?;
            let crf = LinearChainCrf::new(
                &crits_scope.push(&col_idx.to_string()),
                CrfConfig::new(num_tags),
            )?;
            tag_clfs.push(clf);
            crits.push(crf);
        }

        let drop = Dropout::new(config.dropout)?;
        let worddrop = WordDropout::new(config.word_dropout)?;
        let lockeddrop = LockedDropout::new(config.locked_dropout)?;

        Ok(Self {
            config,
            store,
            device,
            vocab,
            word_vocab,
            delta_vocab,
            char_vocab,
            tag_vocab,
            pretrain,
            word_emb,
            delta_emb,
            forward_charlm,
            backward_charlm,
            charmodel,
            bert_embedder,
            bert_layer_mix,
            lora_adapter: None,
            input_transform,
            taggerlstm,
            taggerlstm_h_init,
            taggerlstm_c_init,
            tag_clfs,
            crits,
            drop,
            worddrop,
            lockeddrop,
        })
    }

    /// Returns the immutable [`NerConfig`].
    pub const fn config(&self) -> &NerConfig {
        &self.config
    }

    /// Returns the owned [`ParamStore`].
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the tag [`CompositeVocab`].
    pub const fn tag_vocab(&self) -> &CompositeVocab {
        &self.tag_vocab
    }

    /// Returns the optional attached [`LoraAdapter`].
    pub const fn lora_adapter(&self) -> Option<&LoraAdapter> {
        self.lora_adapter.as_ref()
    }

    /// Runs the forward pass on length-sorted or arbitrary sentences, returning per-column
    /// emission logits `[B, T, num_tags_col]` in input order.
    pub fn forward(
        &self,
        sentences: &[Vec<String>],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<Tensor>> {
        if sentences.is_empty() {
            return Err(StanzaError::model(
                "ner",
                "cannot run NER forward on an empty batch",
            ));
        }
        let batch_size = sentences.len();
        let sentlens: Vec<usize> = sentences.iter().map(Vec::len).collect();
        let max_len = sentlens.iter().copied().max().unwrap_or(1).max(1);

        let mut channel_tensors: Vec<Tensor> = Vec::new();

        // 1. Static Pretrain / word_emb + delta_emb (with PAD_ID masking when word known in base).
        if self.config.word_emb_dim > 0 {
            let mut base_vec: Option<Tensor> = None;
            let mut static_ids_vec: Option<Vec<usize>> = None;

            if self.word_emb.is_some() || self.pretrain.is_some() {
                let wv = self
                    .word_vocab
                    .as_ref()
                    .or_else(|| self.pretrain.as_ref().map(|p| p.vocab()));
                if let Some(vocab) = wv {
                    let ids = encode_words_flat(sentences, vocab, self.config.lowercase, max_len);
                    let id_t =
                        usize_slice_to_u32_tensor(&ids, [batch_size, max_len], &self.device)?;
                    let emb = if let Some(ref layer) = self.word_emb {
                        layer.forward(&id_t, mode)?
                    } else if let Some(ref pt) = self.pretrain {
                        pt.emb()
                            .to_device(&self.device)?
                            .index_select(&id_t.reshape([batch_size * max_len])?, 0)?
                            .reshape([batch_size, max_len, pt.emb_dim()])?
                    } else {
                        return Err(StanzaError::model(
                            "ner",
                            "missing word embedding and pretrain",
                        ));
                    };
                    base_vec = Some(emb);
                    static_ids_vec = Some(ids);
                }
            }

            if let (Some(delta_layer), Some(dv)) = (&self.delta_emb, &self.delta_vocab) {
                let mut delta_ids =
                    encode_words_flat(sentences, dv, self.config.lowercase, max_len);
                // Mirror ner/model.py:184-188: known in static vocab but UNK in delta -> PAD_ID.
                if let Some(ref static_ids) = static_ids_vec {
                    for (d_id, &s_id) in delta_ids.iter_mut().zip(static_ids.iter()) {
                        if *d_id == UNK_ID && s_id != UNK_ID {
                            *d_id = PAD_ID;
                        }
                    }
                }
                let delta_t =
                    usize_slice_to_u32_tensor(&delta_ids, [batch_size, max_len], &self.device)?;
                let d_vec = delta_layer.forward(&delta_t, mode)?;
                base_vec = match base_vec {
                    Some(b) => Some(b.add(&d_vec)?),
                    None => Some(d_vec),
                };
            }

            if let Some(w_vec) = base_vec {
                channel_tensors.push(w_vec);
            }
        }

        // 2. Contextual Transformer embeddings (keep_endpoints = false).
        if let Some(ref embedder) = self.bert_embedder {
            let bert_reps = embedder.embed_sentences(sentences, mode)?;
            channel_tensors.push(pad_sent_reps(&bert_reps, max_len, &self.device)?);
        }

        // 3. Forward/backward CharLm or trainable CharacterModel.
        if self.config.char && self.config.char_emb_dim > 0 {
            if self.config.charlm {
                let (Some(fwd), Some(bwd)) = (&self.forward_charlm, &self.backward_charlm) else {
                    return Err(StanzaError::model(
                        "ner",
                        "charlm enabled but forward/backward CharLm missing",
                    ));
                };
                let char_sents: Vec<Vec<String>> = if self.config.char_lowercase {
                    sentences
                        .iter()
                        .map(|s| s.iter().map(|w| w.to_lowercase()).collect())
                        .collect()
                } else {
                    sentences.to_vec()
                };
                let fwd_reps =
                    fwd.build_char_representation(&char_sents, ExecutionMode::Eval, None)?;
                let bwd_reps =
                    bwd.build_char_representation(&char_sents, ExecutionMode::Eval, None)?;
                channel_tensors.push(pad_sent_reps(&fwd_reps, max_len, &self.device)?);
                channel_tensors.push(pad_sent_reps(&bwd_reps, max_len, &self.device)?);
            } else if let (Some(cm), Some(cv)) = (&self.charmodel, &self.char_vocab) {
                let mut all_words = Vec::new();
                for sent in sentences {
                    for w in sent {
                        let cw = if self.config.char_lowercase {
                            w.to_lowercase()
                        } else {
                            w.clone()
                        };
                        let chars: Vec<usize> = cw.chars().map(|c| cv.char2id(c)).collect();
                        all_words.push(if chars.is_empty() {
                            vec![PAD_ID]
                        } else {
                            chars
                        });
                    }
                }
                let max_wlen = all_words.iter().map(Vec::len).max().unwrap_or(1);
                let total_words = all_words.len();
                let mut flat_chars = vec![PAD_ID; total_words * max_wlen];
                let mut wordlens = Vec::with_capacity(total_words);
                for (wi, chars) in all_words.iter().enumerate() {
                    wordlens.push(chars.len());
                    for (ci, &cid) in chars.iter().enumerate() {
                        flat_chars[wi * max_wlen + ci] = cid;
                    }
                }
                let char_t =
                    usize_slice_to_u32_tensor(&flat_chars, [total_words, max_wlen], &self.device)?;
                let word_reps = cm.forward_words(&char_t, &wordlens, mode, rng.as_deref_mut())?;
                let mut sent_slices = Vec::with_capacity(batch_size);
                let mut offset = 0usize;
                for &slen in &sentlens {
                    sent_slices.push(word_reps.narrow(0, offset, slen)?);
                    offset += slen;
                }
                channel_tensors.push(pad_sent_reps(&sent_slices, max_len, &self.device)?);
            }
        }

        let refs: Vec<&Tensor> = channel_tensors.iter().collect();
        let mut x = if refs.len() == 1 {
            refs[0].clone()
        } else {
            Tensor::cat(&refs, 2)?
        };

        // Dropout sequence matching ner/model.py:230-238: worddrop -> drop -> lockeddrop -> input_transform.
        if self.config.word_dropout > 0.0 {
            x = self.worddrop.forward(&x, mode, rng.as_deref_mut())?;
        }
        x = self.drop.forward(&x, mode, rng.as_deref_mut())?;
        x = self.lockeddrop.forward(&x, mode, rng.as_deref_mut())?;
        if let Some(ref tf) = self.input_transform {
            x = tf.forward(&x, mode)?;
        }

        // Build expanded initial hidden state (2*num_layers, batch_size, hidden_dim).
        let h0_base = self.taggerlstm_h_init.as_eval_tensor();
        let c0_base = self.taggerlstm_c_init.as_eval_tensor();
        let h0 = expand_batch_state(&h0_base, batch_size)?;
        let c0 = expand_batch_state(&c0_base, batch_size)?;
        let init_state = stanza_nn::LstmState::new(h0, c0)?;

        let (mut lstm_out, _) = self.taggerlstm.forward_padded_with_lengths(
            &x,
            &sentlens,
            Some(&init_state),
            mode,
            rng.as_deref_mut(),
        )?;

        lstm_out = self.drop.forward(&lstm_out, mode, rng.as_deref_mut())?;
        lstm_out = self.lockeddrop.forward(&lstm_out, mode, rng)?;

        let mut all_logits: Vec<Tensor> = Vec::with_capacity(self.tag_clfs.len());
        let mut prev_logits: Option<Tensor> = None;
        for (col_idx, clf) in self.tag_clfs.iter().enumerate() {
            let clf_in = if self.config.connect_output_layers
                && col_idx > 0
                && let Some(ref prev) = prev_logits
            {
                Tensor::cat(&[&lstm_out, prev], 2)?
            } else {
                lstm_out.clone()
            };
            let col_logits = clf.forward(&clf_in, mode)?;
            prev_logits = Some(col_logits.clone());
            all_logits.push(col_logits);
        }
        Ok(all_logits)
    }

    /// Decodes optimal BIOES NER tags for `sentences` using Viterbi decoding on `predict_tagset`,
    /// clamping IDs `< VOCAB_PREFIX_SIZE(4)` to `4` and applying `fix_singleton_tags`.
    pub fn predict_tags(&self, sentences: &[Vec<String>]) -> Result<Vec<Vec<String>>> {
        if sentences.is_empty() {
            return Ok(Vec::new());
        }
        // Handle optional max_sentence_length chunking and rejoining.
        if let Some(max_slen) = self.config.max_sentence_length
            && sentences.iter().any(|s| s.len() > max_slen)
        {
            let mut chunks = Vec::new();
            let mut counts = Vec::with_capacity(sentences.len());
            for sent in sentences {
                if sent.is_empty() {
                    counts.push(0usize);
                    continue;
                }
                let mut n_chunks = 0usize;
                for slice in sent.chunks(max_slen) {
                    chunks.push(slice.to_vec());
                    n_chunks += 1;
                }
                counts.push(n_chunks);
            }
            let chunk_preds = self.predict_tags_direct(&chunks)?;
            let mut out = Vec::with_capacity(sentences.len());
            let mut cursor = 0usize;
            for count in counts {
                let mut combined = Vec::new();
                for _ in 0..count {
                    combined.extend(chunk_preds[cursor].iter().cloned());
                    cursor += 1;
                }
                out.push(fix_singleton_tags(&combined));
            }
            return Ok(out);
        }
        self.predict_tags_direct(sentences)
    }

    fn predict_tags_direct(&self, sentences: &[Vec<String>]) -> Result<Vec<Vec<String>>> {
        if sentences.is_empty() {
            return Ok(Vec::new());
        }
        let non_empty_indices: Vec<usize> = sentences
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (!s.is_empty()).then_some(i))
            .collect();
        if non_empty_indices.is_empty() {
            return Ok(vec![Vec::new(); sentences.len()]);
        }

        let active: Vec<Vec<String>> = non_empty_indices
            .iter()
            .map(|&i| sentences[i].clone())
            .collect();
        let (sorted_sents, orig_idx) = sort_by_length_desc(active, Vec::len);
        let logits_cols = self.forward(&sorted_sents, ExecutionMode::Eval, None)?;

        let col = self.config.predict_tagset;
        let col_logits = &logits_cols[col];
        let col_crf = &self.crits[col];
        let sentlens: Vec<usize> = sorted_sents.iter().map(Vec::len).collect();
        let decoded_batch = col_crf.viterbi_decode(col_logits, &sentlens)?;

        let mut sorted_preds = Vec::with_capacity(sorted_sents.len());
        for decoded in decoded_batch {
            let raw_tags: Vec<String> = decoded
                .tags
                .into_iter()
                .map(|id| {
                    let clamped = id.max(VOCAB_PREFIX_SIZE);
                    self.tag_vocab
                        .get_positional_vocab(col)
                        .and_then(|c| c.id2unit(clamped).ok())
                        .unwrap_or("O")
                        .to_string()
                })
                .collect();
            sorted_preds.push(fix_singleton_tags(&raw_tags));
        }

        let restored = unsort_vec(sorted_preds, &orig_idx)?;
        let mut results = vec![Vec::new(); sentences.len()];
        for (orig_pos, tags) in non_empty_indices.into_iter().zip(restored) {
            results[orig_pos] = tags;
        }
        Ok(results)
    }

    /// Computes summed differentiable `LinearChainCrf::forward_loss` across all tag columns
    /// (`gold_tags` shape `[batch][seq_len][num_columns]`).
    pub fn forward_loss(
        &self,
        sentences: &[Vec<String>],
        gold_tags: &[Vec<Vec<String>>],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        if sentences.is_empty() || sentences.len() != gold_tags.len() {
            return Err(StanzaError::model(
                "ner",
                format!(
                    "sentences ({}) and gold_tags ({}) must be non-empty and equal length",
                    sentences.len(),
                    gold_tags.len()
                ),
            ));
        }
        let batch_size = sentences.len();
        let max_len = sentences.iter().map(Vec::len).max().unwrap_or(1);
        let logits_cols = self.forward(sentences, ExecutionMode::Train, Some(rng))?;

        let mut total_loss: Option<Tensor> = None;
        for (col_idx, (col_logits, crf)) in logits_cols.iter().zip(self.crits.iter()).enumerate() {
            let col_vocab = self
                .tag_vocab
                .get_positional_vocab(col_idx)
                .ok_or_else(|| {
                    StanzaError::model("ner", format!("missing tag vocab column {col_idx}"))
                })?;
            let mut tag_ids = vec![PAD_ID; batch_size * max_len];
            let mut pad_mask = vec![1usize; batch_size * max_len];
            for (b, (sent, sent_tags)) in sentences.iter().zip(gold_tags.iter()).enumerate() {
                if sent.len() != sent_tags.len() {
                    return Err(StanzaError::model(
                        "ner",
                        format!(
                            "sentence {b} length ({}) does not match gold tag length ({})",
                            sent.len(),
                            sent_tags.len()
                        ),
                    ));
                }
                for (t, token_cols) in sent_tags.iter().enumerate() {
                    let tag_str = token_cols.get(col_idx).map(String::as_str).unwrap_or("O");
                    let tid = col_vocab.unit2id(tag_str);
                    tag_ids[b * max_len + t] = tid;
                    // Mask out PAD_ID and EMPTY_ID (matching ner/model.py:265-270).
                    pad_mask[b * max_len + t] = usize::from(tid == PAD_ID || tid == EMPTY_ID);
                }
            }
            let tags_t = usize_slice_to_u32_tensor(&tag_ids, [batch_size, max_len], &self.device)?;
            let mask_t = usize_slice_to_u32_tensor(&pad_mask, [batch_size, max_len], &self.device)?;
            let col_loss = crf.forward_loss(col_logits, &mask_t, &tags_t, ExecutionMode::Train)?;
            total_loss = match total_loss {
                Some(acc) => Some(acc.add(&col_loss)?),
                None => Some(col_loss),
            };
        }
        total_loss.ok_or_else(|| StanzaError::model("ner", "NER model has zero tag output columns"))
    }

    /// Exports this [`NerModel`] into a canonical safetensors bundle [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new().with_model_kind("ner");
        meta.config = self.config.to_checkpoint_map();
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(meta)
            .with_vocab(self.vocab.clone());
        for (name, tensor) in self.store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        if let Some(ref lora) = self.lora_adapter {
            for (k, v) in lora.tensors() {
                ckpt.insert_tensor(format!("bert_lora.{k}"), v.clone());
            }
        }
        Ok(ckpt)
    }

    /// Saves this model to a canonical safetensors bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Restores a [`NerModel`] from a loaded [`Checkpoint`], automatically remapping legacy
    /// single-column `tag_clf`/`crit` keys onto `tag_clfs.0`/`crits.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint(
        ckpt: &Checkpoint,
        device: ComputeDevice,
        pretrain: Option<Arc<Pretrain>>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
        lora_adapter: Option<LoraAdapter>,
    ) -> Result<Self> {
        let config = NerConfig::from_checkpoint_map(&ckpt.metadata.config)?;
        let vocab = if let Some(v) = &ckpt.vocab {
            v.clone()
        } else if let Some(val) = ckpt.metadata.extras.get("vocab") {
            extract_multi_vocab(val)?
        } else {
            return Err(StanzaError::model(
                "ner",
                "NER checkpoint missing 'vocab' MultiVocab",
            ));
        };
        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new(
            config,
            vocab,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            device,
            &mut rng,
        )?;

        let mut seen_mapped = BTreeSet::new();
        for raw_key in ckpt.tensors.keys() {
            let mapped = map_ner_state_dict_key(raw_key);
            if !seen_mapped.insert(mapped.clone()) {
                return Err(StanzaError::model(
                    "ner",
                    format!(
                        "duplicate NER state_dict key '{mapped}' produced during key normalization"
                    ),
                ));
            }
        }
        let remapped = remap_legacy_ner_state_dict(&ckpt.tensors);
        let expected: BTreeSet<String> = model.store.named_params()?.into_keys().collect();
        let mut loadable = BTreeMap::new();
        for (k, v) in remapped {
            if k.starts_with("bert_lora.")
                || k.starts_with("bert_model.")
                || k.starts_with("charmodel_forward.")
                || k.starts_with("charmodel_backward.")
            {
                continue;
            }
            if expected.contains(&k) {
                loadable.insert(k, v);
            }
        }
        model.store.load_tensors(&loadable, true)?;
        model.lora_adapter = lora_adapter;
        Ok(model)
    }

    /// Loads a [`NerModel`] from a safetensors bundle, PyTorch ZIP `.pt`, or legacy `.pt` file.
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

fn extract_opt_base_vocab(multi: &MultiVocab, key: &str) -> Result<Option<Vocab>> {
    match multi.get(key) {
        None => Ok(None),
        Some(VocabEntry::Base(v)) => Ok(Some(v.clone())),
        Some(_) => Err(StanzaError::model(
            "ner",
            format!("NER MultiVocab entry '{key}' must be a Base Vocab"),
        )),
    }
}

fn extract_opt_char_vocab(multi: &MultiVocab, key: &str) -> Result<Option<CharVocab>> {
    match multi.get(key) {
        None => Ok(None),
        Some(VocabEntry::Char(cv)) => Ok(Some(cv.clone())),
        Some(_) => Err(StanzaError::model(
            "ner",
            format!("NER MultiVocab entry '{key}' must be a CharVocab"),
        )),
    }
}

fn extract_ner_tag_vocab(multi: &MultiVocab) -> Result<CompositeVocab> {
    let Some(entry) = multi.get("tag") else {
        return Err(StanzaError::model(
            "ner",
            "NER MultiVocab missing 'tag' entry",
        ));
    };
    match entry {
        VocabEntry::Composite(cv) => Ok(cv.clone()),
        VocabEntry::Base(v) => {
            // Convert legacy single-column TagVocab into a 1-column CompositeVocab (ner/vocab.py:16).
            let units: Vec<String> = v.units().iter().skip(VOCAB_PREFIX_SIZE).cloned().collect();
            let single = Vocab::from_units(units, v.lang(), false);
            CompositeVocab::from_positional_vocabs(v.lang(), "", vec![single])
        }
        VocabEntry::Char(_) => Err(StanzaError::model(
            "ner",
            "NER 'tag' vocab entry cannot be a CharVocab",
        )),
        _ => Err(StanzaError::model(
            "ner",
            "unsupported NER 'tag' vocab entry variant",
        )),
    }
}

fn encode_words_flat(
    sentences: &[Vec<String>],
    vocab: &Vocab,
    lowercase: bool,
    max_len: usize,
) -> Vec<usize> {
    let mut ids = vec![PAD_ID; sentences.len() * max_len];
    for (b, sent) in sentences.iter().enumerate() {
        for (t, word) in sent.iter().enumerate() {
            let q = if lowercase {
                word.to_lowercase()
            } else {
                word.clone()
            };
            ids[b * max_len + t] = vocab.unit2id(&q);
        }
    }
    ids
}

fn pad_sent_reps(reps: &[Tensor], max_len: usize, device: &ComputeDevice) -> Result<Tensor> {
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

fn expand_batch_state(state: &Tensor, batch_size: usize) -> Result<Tensor> {
    if batch_size == 1 {
        return Ok(state.clone());
    }
    let refs: Vec<&Tensor> = vec![state; batch_size];
    Tensor::cat(&refs, 1)
}
