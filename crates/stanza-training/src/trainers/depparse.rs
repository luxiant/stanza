//! DeepBiaffine + Chu-Liu/Edmonds dependency parser trainer (`DepparseTrainer`).
//!
//! Aligns with `stanza/models/depparse/{data,trainer,model}.py` and layer-6 `DepparseModel`:
//! - Builds deterministic layer-2 `MultiVocab` (`word`, `char`, `lemma`, `upos`, `xpos`, `feats`,
//!   `deprel` preserving `:` subtypes verbatim with `VOCAB_PREFIX_SIZE = 4`) strictly from
//!   regular syntactic words (`Sentence::words()`, excluding `empty_words`).
//! - Rejects empty corpora or sentences containing missing or out-of-range `head`/`deprel`
//!   annotations with `StanzaError::Dataset` (`E511`).
//! - Supports optional frozen `Pretrain`, forward/backward `CharLm`, and local Hugging Face
//!   `ContextualEmbedder` (frozen or PEFT `'bert_lora'` via auxiliary `ParamStore` and
//!   differential learning rate `lr * bert_learning_rate`).
//! - Trains 4-term loss (`unlabeled`, `deprel`, optional `linearization` and `distance`),
//!   evaluates validation documents via `DepparseProcessor` + CoNLL-18 (`UAS`, `LAS`, `CLAS`,
//!   `MLAS`, `BLEX`; default primary `"LAS"`), and atomically persists `best/` bundles
//!   immediately loadable by `DepparseProcessor` with Level-2 UD tree validity.

// DD:DQ-224 — Implements DepparseTrainer with 4-term loss, optional Pretrain/CharLm/LoRA, CoNLL-18 LAS validation, and Level-2 valid bundle export.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::Document;
use stanza_resf_doc::vocab::{CompositeVocab, MultiVocab, Vocab, VocabEntry};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_models::bridge::load_transformer_embedder;
use stanza_resf_models::depparse::{
    DepparseConfig, DepparseGoldArc, DepparseModel, DepparseProcessor, DepparseWordInput,
};
use stanza_resf_nn::charlm::CharLm;
use stanza_resf_nn::device::ComputeDevice;
use stanza_resf_nn::optim::GradClip;
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::pretrain::Pretrain;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode};
use stanza_resf_nn::transformer::{ContextualEmbedder, LoraConfig};
use stanza_resf_nn::weights::{Checkpoint, CheckpointLoadOptions, CheckpointValue};
use stanza_resf_pipeline::Processor;

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::evaluate_documents;
use crate::prep::{AnnotationStripTarget, strip_annotations};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, XposVocabMode, build_char_vocab_from_words,
    build_frequency_vocab, build_lora_contextual_embedder, build_lr_scheduler, build_optimizer,
    build_training_engine, build_word_vocab_with_unk_drop, choose_simplest_xpos_vocab,
    export_lora_checkpoint, resolve_compute_device, resolve_word_cutoff,
};

const DEFAULT_DEPPARSE_LR: f64 = 3e-3;
const DEFAULT_DEPPARSE_BERT_LR_MULT: f64 = 0.1;
const DEFAULT_DEPPARSE_GRAD_CLIP: f64 = 1.0;

/// Configuration for [`DepparseTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DepparseTrainerConfig {
    /// Language or treebank shorthand.
    pub lang: String,
    /// Word and lemma embedding dimension (`0` disables both, upstream default `75`).
    pub word_emb_dim: usize,
    /// Tag embedding dimension for UPOS/XPOS/UFeats (upstream default `50`).
    pub tag_emb_dim: usize,
    /// Whether UPOS embeddings are included (default `true`).
    pub use_upos: bool,
    /// Whether XPOS embeddings are included (default `true`).
    pub use_xpos: bool,
    /// Whether UFeats embeddings are included (default `true`).
    pub use_ufeats: bool,
    /// Upstream `v1.15.1` compatibility toggle for duplicating `pos_emb` in place of `ufeats_emb`.
    pub compat_duplicate_pos_for_ufeats: bool,
    /// Projected dimension for `trans_pretrained` and `trans_char` (upstream default `125`).
    pub transformed_dim: usize,
    /// Whether character-level representations (`CharacterModel` or `CharLm`) are enabled.
    pub char: bool,
    /// Character embedding dimension (upstream default `100`).
    pub char_emb_dim: usize,
    /// Character LSTM hidden dimension (upstream default `400`).
    pub char_hidden_dim: usize,
    /// Number of character LSTM layers (upstream default `1`).
    pub char_num_layers: usize,
    /// Character LSTM recurrent dropout probability.
    pub char_rec_dropout: f64,
    /// Highway-LSTM hidden dimension per direction (upstream default `400`).
    pub hidden_dim: usize,
    /// Number of stacked Highway-LSTM layers (upstream default `3`).
    pub num_layers: usize,
    /// Deep biaffine hidden projection dimension (upstream default `400`).
    pub deep_biaff_hidden_dim: usize,
    /// Intermediate arc embedding width used when `use_arc_embedding == true` (upstream default `160`).
    pub deep_biaff_output_dim: usize,
    /// Whether to use shared `arc_embedding` + linear heads.
    pub use_arc_embedding: bool,
    /// Whether to include the auxiliary `linearization` biaffine loss term (default `true`).
    pub linearization: bool,
    /// Whether to include the auxiliary `distance` biaffine loss term (default `true`).
    pub distance: bool,
    /// Whether to run singleton-group head constraint repair during decoding (default `true`).
    pub resolve_head_constraints: bool,
    /// Maximum CLE repair rounds when `resolve_head_constraints == true`.
    pub max_constraint_iterations: usize,
    /// Whether to enforce `head == 0 <=> deprel == "root"` for UD Level-2 tree validity (default `true`).
    pub enforce_root_deprel: bool,
    /// Dropout probability in `[0.0, 1.0)` (upstream default `0.5`).
    pub dropout: f64,
    /// Variational recurrent dropout probability in `[0.0, 1.0)`.
    pub rec_dropout: f64,
    /// Token-level word dropout probability in `[0.0, 1.0)` (upstream default `0.33`).
    pub word_dropout: f64,
    /// Optional explicit word frequency cutoff (`None` selects `0` if pretrain absent or `< 5000`, else `7`).
    pub word_cutoff: Option<usize>,
    /// Singleton word ignore probability during vocabulary construction (default `0.0`).
    pub word_unk_drop: f64,
    /// XPOS vocabulary mode (`Auto`, `Single`, or `Composite`).
    pub xpos_vocab_mode: XposVocabMode,
    /// Optional local Hugging Face transformer directory (`config.json`, `tokenizer.json`, weights).
    pub bert_model_dir: Option<PathBuf>,
    /// Optional number of trailing transformer layers mixed by `LayerMix`.
    pub bert_hidden_layers: Option<usize>,
    /// Optional PEFT/LoRA adapter configuration enabling `'bert_lora'` fine-tuning on `bert_model_dir`.
    pub lora: Option<LoraConfig>,
    /// Learning-rate multiplier applied to LoRA parameters (`lr * bert_learning_rate`, default `0.1`).
    pub bert_learning_rate: f64,
    /// Sentences per minibatch.
    pub batch_size: usize,
    /// Optional token budget per minibatch (`0` disables token budget).
    pub max_batch_tokens: usize,
    /// Optimizer configuration for primary parser parameters.
    pub optimizer: OptimizerConfig,
    /// Learning-rate schedule configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Common training loop configuration (defaults to maximizing CoNLL-18 `"LAS"`).
    pub training: TrainingConfig,
    /// Snapshot retention strategy under `checkpoints/`.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Compute device specifier (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for DepparseTrainerConfig {
    fn default() -> Self {
        Self::new("en")
    }
}

impl DepparseTrainerConfig {
    /// Creates a [`DepparseTrainerConfig`] with Stanza defaults for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        let base = DepparseConfig::default();
        let training = TrainingConfig::default()
            .with_monitor("LAS", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_DEPPARSE_GRAD_CLIP)));
        Self {
            lang: lang.into(),
            word_emb_dim: base.word_emb_dim,
            tag_emb_dim: base.tag_emb_dim,
            use_upos: base.use_upos,
            use_xpos: base.use_xpos,
            use_ufeats: base.use_ufeats,
            compat_duplicate_pos_for_ufeats: base.compat_duplicate_pos_for_ufeats,
            transformed_dim: base.transformed_dim,
            char: base.char,
            char_emb_dim: base.char_emb_dim,
            char_hidden_dim: base.char_hidden_dim,
            char_num_layers: base.char_num_layers,
            char_rec_dropout: base.char_rec_dropout,
            hidden_dim: base.hidden_dim,
            num_layers: base.num_layers,
            deep_biaff_hidden_dim: base.deep_biaff_hidden_dim,
            deep_biaff_output_dim: base.deep_biaff_output_dim,
            use_arc_embedding: base.use_arc_embedding,
            linearization: base.linearization,
            distance: base.distance,
            resolve_head_constraints: base.resolve_head_constraints,
            max_constraint_iterations: base.max_constraint_iterations,
            enforce_root_deprel: base.enforce_root_deprel,
            dropout: base.dropout,
            rec_dropout: base.rec_dropout,
            word_dropout: base.word_dropout,
            word_cutoff: None,
            word_unk_drop: 0.0,
            xpos_vocab_mode: XposVocabMode::Auto,
            bert_model_dir: None,
            bert_hidden_layers: None,
            lora: None,
            bert_learning_rate: DEFAULT_DEPPARSE_BERT_LR_MULT,
            batch_size: base.batch_size,
            max_batch_tokens: base.max_batch_tokens,
            optimizer: OptimizerConfig::new("adam", DEFAULT_DEPPARSE_LR).with_betas(0.9, 0.9),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::default(),
            device: "cpu".to_string(),
        }
    }

    /// Sets compact architecture widths for custom setups and tests.
    pub const fn with_dims(
        mut self,
        word_emb_dim: usize,
        tag_emb_dim: usize,
        hidden_dim: usize,
        num_layers: usize,
        deep_biaff_hidden_dim: usize,
    ) -> Self {
        self.word_emb_dim = word_emb_dim;
        self.tag_emb_dim = tag_emb_dim;
        self.hidden_dim = hidden_dim;
        self.num_layers = num_layers;
        self.deep_biaff_hidden_dim = deep_biaff_hidden_dim;
        self
    }

    /// Sets character encoder dimensions and toggle.
    pub const fn with_char_config(
        mut self,
        char_enabled: bool,
        char_emb_dim: usize,
        char_hidden_dim: usize,
        transformed_dim: usize,
    ) -> Self {
        self.char = char_enabled;
        self.char_emb_dim = char_emb_dim;
        self.char_hidden_dim = char_hidden_dim;
        self.transformed_dim = transformed_dim;
        self
    }

    /// Enables or disables auxiliary `linearization` and `distance` scorers.
    pub const fn with_aux_losses(mut self, linearization: bool, distance: bool) -> Self {
        self.linearization = linearization;
        self.distance = distance;
        self
    }

    /// Sets dropout probabilities (`dropout`, `rec_dropout`, `word_dropout`).
    pub const fn with_dropouts(
        mut self,
        dropout: f64,
        rec_dropout: f64,
        word_dropout: f64,
    ) -> Self {
        self.dropout = dropout;
        self.rec_dropout = rec_dropout;
        self.word_dropout = word_dropout;
        self
    }

    /// Sets explicit `word_cutoff` and `word_unk_drop`.
    pub const fn with_word_vocab_options(
        mut self,
        word_cutoff: Option<usize>,
        word_unk_drop: f64,
    ) -> Self {
        self.word_cutoff = word_cutoff;
        self.word_unk_drop = word_unk_drop;
        self
    }

    /// Sets XPOS vocabulary construction mode.
    pub const fn with_xpos_vocab_mode(mut self, mode: XposVocabMode) -> Self {
        self.xpos_vocab_mode = mode;
        self
    }

    /// Configures a local Hugging Face transformer directory and optional LoRA fine-tuning.
    pub fn with_bert_lora(
        mut self,
        bert_model_dir: impl AsRef<Path>,
        lora: Option<LoraConfig>,
        bert_learning_rate: f64,
    ) -> Self {
        self.bert_model_dir = Some(bert_model_dir.as_ref().to_path_buf());
        self.lora = lora;
        self.bert_learning_rate = bert_learning_rate;
        self
    }

    /// Sets minibatch sentence size and optional token budget.
    pub const fn with_batch_size(mut self, batch_size: usize, max_batch_tokens: usize) -> Self {
        self.batch_size = batch_size;
        self.max_batch_tokens = max_batch_tokens;
        self
    }

    /// Sets optimizer configuration.
    pub fn with_optimizer(mut self, optimizer: OptimizerConfig) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Sets learning-rate schedule configuration.
    pub fn with_lr_schedule(mut self, lr_schedule: LrScheduleConfig) -> Self {
        self.training.step_scheduler_on_eval = lr_schedule.is_eval_driven();
        self.lr_schedule = lr_schedule;
        self
    }

    /// Sets common training loop configuration.
    pub fn with_training(mut self, training: TrainingConfig) -> Self {
        self.training = training;
        self
    }

    /// Sets checkpoint retention strategy.
    pub const fn with_checkpoint_strategy(mut self, strategy: CheckpointingStrategy) -> Self {
        self.checkpoint_strategy = strategy;
        self
    }

    /// Sets compute device specifier string.
    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = device.into();
        self
    }

    /// Validates all parser training hyperparameters, returning `E510` on error.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0
            || self.num_layers == 0
            || self.deep_biaff_hidden_dim == 0
            || self.batch_size == 0
        {
            return Err(StanzaError::training(
                "DepparseTrainerConfig requires positive hidden_dim, num_layers, deep_biaff_hidden_dim, and batch_size",
            ));
        }
        if self.use_arc_embedding && self.deep_biaff_output_dim == 0 {
            return Err(StanzaError::training(
                "DepparseTrainerConfig::deep_biaff_output_dim must be positive when use_arc_embedding is true",
            ));
        }
        for (name, p) in [
            ("dropout", self.dropout),
            ("rec_dropout", self.rec_dropout),
            ("word_dropout", self.word_dropout),
            ("char_rec_dropout", self.char_rec_dropout),
            ("word_unk_drop", self.word_unk_drop),
        ] {
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(StanzaError::training(format!(
                    "DepparseTrainerConfig::{name} must be in [0.0, 1.0), got {p}"
                )));
            }
        }
        if !self.bert_learning_rate.is_finite() || self.bert_learning_rate <= 0.0 {
            return Err(StanzaError::training(format!(
                "DepparseTrainerConfig::bert_learning_rate must be finite and > 0.0, got {}",
                self.bert_learning_rate
            )));
        }
        if let Some(ref lora) = self.lora {
            lora.validate()?;
            if self.bert_model_dir.is_none() {
                return Err(StanzaError::training(
                    "DepparseTrainerConfig::lora requires bert_model_dir to be configured",
                ));
            }
        }
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// Single dependency-parsed sentence sample extracted strictly from regular syntactic words.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DepparseSentenceSample {
    /// Regular word inputs (`1..=n_words`; virtual ROOT is prepended by `DepparseModel`).
    pub words: Vec<DepparseWordInput>,
    /// Gold `(head, deprel)` arcs matching `words.len()`.
    pub arcs: Vec<DepparseGoldArc>,
}

/// Validated dataset of [`DepparseSentenceSample`]s extracted from gold CoNLL-U [`Document`]s.
#[derive(Debug, Clone)]
pub struct DepparseDataset {
    samples: Vec<DepparseSentenceSample>,
}

impl DepparseDataset {
    /// Extracts regular syntactic words and gold `(head, deprel)` arcs from `doc`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Dataset`] (`E511`) if `doc` contains zero syntactic sentences or
    /// any word has a missing or out-of-range `head` or missing/empty `deprel`.
    pub fn from_document(doc: &Document) -> Result<Self> {
        // DD:DQ-224 — Validates every gold head/deprel strictly upfront and excludes empty_words.
        let mut samples = Vec::new();
        for (sent_idx, sent) in doc.sentences().iter().enumerate() {
            let word_list: Vec<_> = sent.words().collect();
            if word_list.is_empty() {
                continue;
            }
            let n_words = word_list.len();
            let mut words = Vec::with_capacity(n_words);
            let mut arcs = Vec::with_capacity(n_words);

            for (word_idx, w) in word_list.into_iter().enumerate() {
                let head = w.head().ok_or_else(|| {
                    StanzaError::dataset(format!(
                        "depparse sentence {} word {} ('{}') is missing gold head",
                        sent_idx + 1,
                        word_idx + 1,
                        w.text()
                    ))
                })? as usize;
                if head > n_words {
                    return Err(StanzaError::dataset(format!(
                        "depparse sentence {} word {} ('{}') has out-of-range head {head} (sentence length {n_words})",
                        sent_idx + 1,
                        word_idx + 1,
                        w.text()
                    )));
                }
                let deprel = w
                    .deprel()
                    .filter(|r| !r.is_empty() && *r != "_")
                    .ok_or_else(|| {
                        StanzaError::dataset(format!(
                            "depparse sentence {} word {} ('{}') is missing gold deprel",
                            sent_idx + 1,
                            word_idx + 1,
                            w.text()
                        ))
                    })?;

                words.push(DepparseWordInput::new(
                    w.text(),
                    w.lemma(),
                    w.upos(),
                    w.xpos(),
                    w.feats(),
                ));
                arcs.push(DepparseGoldArc {
                    head,
                    deprel: deprel.to_string(),
                });
            }
            samples.push(DepparseSentenceSample { words, arcs });
        }

        if samples.is_empty() {
            return Err(StanzaError::dataset(
                "DepparseDataset cannot be constructed from an empty document",
            ));
        }
        Ok(Self { samples })
    }

    /// Returns the extracted sentence samples.
    pub fn samples(&self) -> &[DepparseSentenceSample] {
        &self.samples
    }
}

impl Dataset<DepparseSentenceSample> for DepparseDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<DepparseSentenceSample> {
        self.samples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "DepparseDataset index {index} out of bounds for length {}",
                self.samples.len()
            ))
        })
    }
}

/// Builds a deterministic dependency parser [`MultiVocab`] (`word`, `char`, `lemma`, `upos`,
/// `xpos`, `feats`, `deprel`) and `word_ignore` list preserving `deprel` `:` subtypes verbatim.
#[allow(clippy::too_many_arguments)]
pub fn build_depparse_vocab(
    dataset: &DepparseDataset,
    lang: &str,
    word_cutoff: Option<usize>,
    pretrain: Option<&Pretrain>,
    word_unk_drop: f64,
    xpos_mode: XposVocabMode,
    seed: u64,
) -> Result<(MultiVocab, Vec<String>)> {
    // DD:DQ-224 — Builds MultiVocab with exact deprel subtype preservation and VOCAB_PREFIX_SIZE = 4.
    let mut words = Vec::new();
    let mut lemmas = Vec::new();
    let mut upos_vals = Vec::new();
    let mut xpos_vals = Vec::new();
    let mut feats_vals = Vec::new();
    let mut deprel_vals = Vec::new();

    for sample in dataset.samples() {
        for (w, arc) in sample.words.iter().zip(sample.arcs.iter()) {
            words.push(w.text.clone());
            lemmas.push(w.lemma.clone());
            upos_vals.push(w.upos.clone());
            xpos_vals.push(w.xpos.clone());
            feats_vals.push(w.feats.clone());
            deprel_vals.push(arc.deprel.clone());
        }
    }

    let cutoff = resolve_word_cutoff(word_cutoff, pretrain);
    let (word_vocab, word_ignore) =
        build_word_vocab_with_unk_drop(&words, lang, cutoff, word_unk_drop, seed);
    let char_vocab = build_char_vocab_from_words(&words, lang);
    let lemma_vocab = build_frequency_vocab(&lemmas, lang, cutoff, true);
    let upos_vocab = build_frequency_vocab(&upos_vals, lang, 0, false);
    let xpos_entry = choose_simplest_xpos_vocab(&xpos_vals, lang, xpos_mode);
    let feats_vocab = CompositeVocab::build_keyed(&feats_vals, lang, "|")?;
    let deprel_vocab = build_frequency_vocab(&deprel_vals, lang, 0, false);

    let mut mv = MultiVocab::new();
    mv.insert("word", VocabEntry::Base(word_vocab));
    mv.insert("char", VocabEntry::Char(char_vocab));
    mv.insert("lemma", VocabEntry::Base(lemma_vocab));
    mv.insert("upos", VocabEntry::Base(upos_vocab));
    mv.insert("xpos", xpos_entry);
    mv.insert("feats", VocabEntry::Composite(feats_vocab));
    mv.insert("deprel", VocabEntry::Base(deprel_vocab));
    Ok((mv, word_ignore))
}

/// Collated minibatch consumed by [`DepparseModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct DepparseBatch {
    sentences: Vec<Vec<DepparseWordInput>>,
    gold: Vec<Vec<DepparseGoldArc>>,
    num_tokens: usize,
}

/// Collates [`DepparseSentenceSample`] items into a [`DepparseBatch`].
#[derive(Debug, Clone, Default)]
pub struct DepparseBatcher;

impl DepparseBatcher {
    /// Creates a new [`DepparseBatcher`].
    pub const fn new() -> Self {
        Self
    }
}

impl Batcher<DepparseSentenceSample, DepparseBatch> for DepparseBatcher {
    fn batch(
        &self,
        items: Vec<DepparseSentenceSample>,
        _device: &ComputeDevice,
    ) -> Result<DepparseBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("DepparseBatcher received empty batch"));
        }
        let mut sentences = Vec::with_capacity(items.len());
        let mut gold = Vec::with_capacity(items.len());
        let mut num_tokens = 0usize;
        for s in items {
            num_tokens = num_tokens.saturating_add(s.words.len());
            sentences.push(s.words);
            gold.push(s.arcs);
        }
        Ok(DepparseBatch {
            sentences,
            gold,
            num_tokens,
        })
    }
}

/// Strongly typed report returned by [`DepparseTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DepparseTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Best validation CoNLL-18 `UAS` F1 score, if validation ran.
    pub best_uas: Option<f64>,
    /// Best validation CoNLL-18 `LAS` F1 score, if validation ran.
    pub best_las: Option<f64>,
    /// Best validation CoNLL-18 `CLAS` F1 score, if validation ran.
    pub best_clas: Option<f64>,
    /// Best validation CoNLL-18 `MLAS` F1 score, if validation ran.
    pub best_mlas: Option<f64>,
    /// Best validation CoNLL-18 `BLEX` F1 score, if validation ran.
    pub best_blex: Option<f64>,
    /// Number of dependency relation labels (`MultiVocab["deprel"].len()`).
    pub deprel_vocab_size: usize,
    /// Whether `'bert_lora'` PEFT fine-tuning was active.
    pub lora_enabled: bool,
    /// Path to persisted `best/` canonical `safetensors` bundle immediately loadable by `DepparseProcessor`.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableDepparse {
    model: Arc<DepparseModel>,
    lora_store: Option<ParamStore>,
    lora_config: Option<LoraConfig>,
    bert_model_meta: Option<String>,
    dev_gold: Option<Document>,
    dev_stripped: Option<Document>,
}

impl TrainableModel for TrainableDepparse {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "depparse"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        let mut ckpt = self.model.to_checkpoint()?;
        if let Some(ref bm) = self.bert_model_meta {
            ckpt.metadata.config.insert(
                "bert_model".to_string(),
                CheckpointValue::String(bm.clone()),
            );
        }
        Ok(ckpt)
    }

    fn aux_param_store(&self) -> Option<&ParamStore> {
        self.lora_store.as_ref()
    }

    fn export_aux_checkpoint(&self) -> Result<Option<Checkpoint>> {
        match (&self.lora_store, &self.lora_config) {
            (Some(store), Some(cfg)) => Ok(Some(export_lora_checkpoint(store, cfg)?)),
            _ => Ok(None),
        }
    }
}

impl TrainStep<DepparseBatch> for TrainableDepparse {
    fn train_step(
        &self,
        batch: &DepparseBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut fallback = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback,
        };
        let loss = self
            .model
            .forward_loss(&batch.sentences, &batch.gold, step_rng)?;
        Ok(TrainStepOutput::new(loss, batch.num_tokens))
    }
}

impl EvalStep<DepparseBatch> for TrainableDepparse {
    fn eval_step(&self, batch: &DepparseBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = self
            .model
            .forward_loss(&batch.sentences, &batch.gold, &mut eval_rng)?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.num_tokens)?;

        if let (Some(gold_doc), Some(stripped_template)) = (&self.dev_gold, &self.dev_stripped) {
            let proc = DepparseProcessor::new(Arc::clone(&self.model));
            let mut pred_doc = stripped_template.clone();
            proc.process(&mut pred_doc)?;
            let conll = evaluate_documents(gold_doc, &pred_doc)?;
            let uas = conll.get("UAS").map_or(0.0, |m| m.f1);
            let las = conll.get("LAS").map_or(0.0, |m| m.f1);
            let clas = conll.get("CLAS").map_or(0.0, |m| m.f1);
            let mlas = conll.get("MLAS").map_or(0.0, |m| m.f1);
            let blex = conll.get("BLEX").map_or(0.0, |m| m.f1);
            out = out
                .with_metric("UAS", uas)
                .with_metric("LAS", las)
                .with_metric("CLAS", clas)
                .with_metric("MLAS", mlas)
                .with_metric("BLEX", blex);
        }

        Ok(out)
    }
}

/// High-level DeepBiaffine + Chu-Liu/Edmonds dependency parser trainer.
#[derive(Clone)]
pub struct DepparseTrainer {
    config: DepparseTrainerConfig,
    pretrain: Option<Arc<Pretrain>>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    contextual_embedder: Option<Arc<dyn ContextualEmbedder>>,
}

impl std::fmt::Debug for DepparseTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DepparseTrainer")
            .field("config", &self.config)
            .field("has_pretrain", &self.pretrain.is_some())
            .field("has_forward_charlm", &self.forward_charlm.is_some())
            .field("has_backward_charlm", &self.backward_charlm.is_some())
            .field(
                "has_contextual_embedder",
                &self.contextual_embedder.is_some(),
            )
            .finish()
    }
}

impl DepparseTrainer {
    /// Creates a validated [`DepparseTrainer`].
    pub fn new(config: DepparseTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pretrain: None,
            forward_charlm: None,
            backward_charlm: None,
            contextual_embedder: None,
        })
    }

    /// Attaches an optional frozen static [`Pretrain`].
    pub fn with_pretrain(mut self, pretrain: Arc<Pretrain>) -> Self {
        self.pretrain = Some(pretrain);
        self
    }

    /// Attaches optional frozen forward and backward [`CharLm`] models.
    pub fn with_charlms(mut self, forward: Arc<CharLm>, backward: Arc<CharLm>) -> Self {
        self.forward_charlm = Some(forward);
        self.backward_charlm = Some(backward);
        self
    }

    /// Attaches a pre-loaded frozen [`ContextualEmbedder`] (used when `lora` is `None`).
    pub fn with_contextual_embedder(mut self, embedder: Arc<dyn ContextualEmbedder>) -> Self {
        self.contextual_embedder = Some(embedder);
        self
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &DepparseTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`DepparseModel`] from `train_doc` and optional `dev_doc`.
    pub fn train(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(DepparseModel, DepparseTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, None, Vec::new())
    }

    /// Trains or losslessly resumes a [`DepparseModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(DepparseModel, DepparseTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, resume_from, Vec::new())
    }

    /// Trains or resumes a [`DepparseModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(DepparseModel, DepparseTrainingReport)> {
        // DD:DQ-224 — Runs 4-term DeepBiaffine training with optional LoRA auxiliary store and CoNLL-18 LAS validation.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let train_ds = Arc::new(DepparseDataset::from_document(train_doc)?);
        let (vocab, word_ignore) = build_depparse_vocab(
            &train_ds,
            &self.config.lang,
            self.config.word_cutoff,
            self.pretrain.as_deref(),
            self.config.word_unk_drop,
            self.config.xpos_vocab_mode,
            self.config.training.seed,
        )?;
        let deprel_vocab_size = vocab
            .get("deprel")
            .and_then(VocabEntry::as_base)
            .map_or(0, Vocab::len);

        let (embedder, lora_store, lora_config, bert_model_meta) = if let Some(ref bert_dir) =
            self.config.bert_model_dir
        {
            let meta = Some(bert_dir.display().to_string());
            if let Some(ref l_cfg) = self.config.lora {
                let (emb, l_store) = build_lora_contextual_embedder(
                    bert_dir,
                    l_cfg,
                    self.config.bert_hidden_layers,
                    &device,
                    self.config.training.seed,
                )?;
                (Some(emb), Some(l_store), Some(l_cfg.clone()), meta)
            } else if let Some(ref injected) = self.contextual_embedder {
                (Some(Arc::clone(injected)), None, None, meta)
            } else {
                let emb =
                    load_transformer_embedder(bert_dir, self.config.bert_hidden_layers, &device)?;
                (Some(emb), None, None, meta)
            }
        } else {
            (self.contextual_embedder.clone(), None, None, None)
        };

        let mut model_cfg = DepparseConfig::new(&self.config.lang, self.config.hidden_dim);
        model_cfg.word_emb_dim = self.config.word_emb_dim;
        model_cfg.tag_emb_dim = self.config.tag_emb_dim;
        model_cfg.use_upos = self.config.use_upos;
        model_cfg.use_xpos = self.config.use_xpos;
        model_cfg.use_ufeats = self.config.use_ufeats;
        model_cfg.compat_duplicate_pos_for_ufeats = self.config.compat_duplicate_pos_for_ufeats;
        model_cfg.transformed_dim = self.config.transformed_dim;
        model_cfg.char = self.config.char;
        model_cfg.char_emb_dim = self.config.char_emb_dim;
        model_cfg.char_hidden_dim = self.config.char_hidden_dim;
        model_cfg.char_num_layers = self.config.char_num_layers;
        model_cfg.char_rec_dropout = self.config.char_rec_dropout;
        model_cfg.charlm = self.forward_charlm.is_some() && self.backward_charlm.is_some();
        model_cfg.num_layers = self.config.num_layers;
        model_cfg.deep_biaff_hidden_dim = self.config.deep_biaff_hidden_dim;
        model_cfg.deep_biaff_output_dim = self.config.deep_biaff_output_dim;
        model_cfg.use_arc_embedding = self.config.use_arc_embedding;
        model_cfg.linearization = self.config.linearization;
        model_cfg.distance = self.config.distance;
        model_cfg.resolve_head_constraints = self.config.resolve_head_constraints;
        model_cfg.max_constraint_iterations = self.config.max_constraint_iterations;
        model_cfg.enforce_root_deprel = self.config.enforce_root_deprel;
        model_cfg.dropout = self.config.dropout;
        model_cfg.rec_dropout = self.config.rec_dropout;
        model_cfg.word_dropout = self.config.word_dropout;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.max_batch_tokens = self.config.max_batch_tokens;
        if let Some(ref emb) = embedder {
            model_cfg.bert_hidden_dim = emb.hidden_size();
        }

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = DepparseModel::new(
            model_cfg,
            vocab,
            word_ignore,
            self.pretrain.clone(),
            self.forward_charlm.clone(),
            self.backward_charlm.clone(),
            embedder.clone(),
            device.clone(),
            &mut init_rng,
        )?;

        let mut dl_cfg = DataLoaderConfig::new(self.config.batch_size)
            .with_shuffle(true)
            .with_seed(self.config.training.seed);
        if self.config.max_batch_tokens > 0 {
            dl_cfg = dl_cfg.with_max_tokens(Some(self.config.max_batch_tokens));
        }
        let mut train_loader =
            DataLoader::new(train_ds, DepparseBatcher::new(), dl_cfg, device.clone())?;
        if self.config.max_batch_tokens > 0 {
            train_loader = train_loader.with_length_fn(|s| s.words.len());
        }

        let (eval_loader_owned, dev_gold, dev_stripped) = match dev_doc {
            Some(dd) => {
                let dev_ds = Arc::new(DepparseDataset::from_document(dd)?);
                let eval_bs = dev_ds.len().max(1);
                let loader = DataLoader::new(
                    dev_ds,
                    DepparseBatcher::new(),
                    DataLoaderConfig::new(eval_bs).with_shuffle(false),
                    device.clone(),
                )?;
                let stripped = strip_annotations(dd, AnnotationStripTarget::Depparse)?;
                (Some(loader), Some(dd.clone()), Some(stripped))
            }
            None => (None, None, None),
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<DepparseBatch>> = eval_loader_owned
            .as_ref()
            .map(|l| l as &dyn EpochDataLoader<DepparseBatch>);

        let lora_enabled = lora_store.is_some();
        let trainable = TrainableDepparse {
            model: Arc::new(model),
            lora_store,
            lora_config,
            bert_model_meta,
            dev_gold,
            dev_stripped,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;

        let mut aux_opt_owned = if lora_enabled {
            let mut aux_cfg = self.config.optimizer.clone();
            aux_cfg.lr = self.config.optimizer.lr * self.config.bert_learning_rate;
            Some(build_optimizer(&aux_cfg)?)
        } else {
            None
        };
        let mut aux_sched_owned = if lora_enabled {
            let aux_lr = self.config.optimizer.lr * self.config.bert_learning_rate;
            Some(build_lr_scheduler(aux_lr, &self.config.lr_schedule)?)
        } else {
            None
        };

        let mut train_cfg = self.config.training.clone();
        train_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if eval_loader_owned.is_none() && train_cfg.monitor_metric == "LAS" {
            train_cfg.monitor_metric = "train_loss".to_string();
            train_cfg.monitor_direction = MetricDirection::Minimize;
        }
        let mut engine = build_training_engine(
            train_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;

        let report = engine.fit_or_resume_with_aux(
            &trainable,
            optimizer.as_mut(),
            Some(scheduler.as_mut()),
            match aux_opt_owned.as_mut() {
                Some(b) => Some(b.as_mut()),
                None => None,
            },
            match aux_sched_owned.as_mut() {
                Some(b) => Some(b.as_mut()),
                None => None,
            },
            &train_loader,
            eval_loader_ref,
            resume_from,
        )?;

        let best_bundle_dir = output_dir.map(|d| d.join("best"));
        let final_model = if let Some(ref best_dir) = best_bundle_dir
            && best_dir.exists()
        {
            DepparseModel::load(
                best_dir,
                device,
                &CheckpointLoadOptions::new(),
                self.pretrain.clone(),
                self.forward_charlm.clone(),
                self.backward_charlm.clone(),
                embedder,
            )?
        } else {
            let ckpt = trainable.export_checkpoint()?;
            DepparseModel::from_checkpoint(
                &ckpt,
                self.pretrain.clone(),
                self.forward_charlm.clone(),
                self.backward_charlm.clone(),
                embedder,
                None,
                device,
            )?
        };

        let best_epoch_metrics = report
            .best_epoch
            .and_then(|be| report.history.iter().find(|e| e.epoch == be))
            .or_else(|| report.history.last());

        let summary = DepparseTrainingReport {
            best_uas: best_epoch_metrics.and_then(|e| e.eval_metrics.get("UAS").copied()),
            best_las: best_epoch_metrics.and_then(|e| e.eval_metrics.get("LAS").copied()),
            best_clas: best_epoch_metrics.and_then(|e| e.eval_metrics.get("CLAS").copied()),
            best_mlas: best_epoch_metrics.and_then(|e| e.eval_metrics.get("MLAS").copied()),
            best_blex: best_epoch_metrics.and_then(|e| e.eval_metrics.get("BLEX").copied()),
            training: report,
            deprel_vocab_size,
            lora_enabled,
            best_bundle_dir,
        };

        Ok((final_model, summary))
    }
}

#[cfg(test)]
mod tests {
    use stanza_resf_doc::validate::{ValidationLevel, ValidationOptions, validate_sentence};
    use stanza_resf_nn::transformer::{TransformerConfig, TransformerEncoder};
    use stanza_resf_nn::weights::save_safetensors;

    use super::*;
    use crate::prep::load_conllu_corpus_str;

    fn assert_send_sync<T: Send + Sync>() {}

    const DEPPARSE_SAMPLE_CONLLU: &str = "\
# sent_id = 1
# text = The cat sat.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcat\tcat\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\tsat\tsit\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = The dog ran.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj:outer\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_
";

    const INVALID_HEAD_CONLLU: &str = "\
# sent_id = 1
1\tcat\tcat\tNOUN\tNN\t_\t9\tnsubj\t_\t_
";

    fn write_tiny_hf_bert_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let cfg_json = r#"{
  "model_type": "bert",
  "vocab_size": 12,
  "hidden_size": 8,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "intermediate_size": 16,
  "max_position_embeddings": 32,
  "type_vocab_size": 2,
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.0,
  "attention_probs_dropout_prob": 0.0,
  "layer_norm_eps": 1e-12,
  "pad_token_id": 0
}"#;
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let tok_json = r###"{
  "version": "1.0",
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "special": true},
    {"id": 1, "content": "[UNK]", "special": true},
    {"id": 2, "content": "[CLS]", "special": true},
    {"id": 3, "content": "[SEP]", "special": true}
  ],
  "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": false, "lowercase": true},
  "pre_tokenizer": {"type": "BertPreTokenizer"},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
    "pair": [],
    "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]}, "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]}}
  },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
      "the": 4, "cat": 5, "sat": 6, "dog": 7, "ran": 8, ".": 9, "bird": 10, "flew": 11
    }
  }
}"###;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

        let tf_cfg = TransformerConfig::new(12, 8, 1, 2, 16, 32)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        let store = ParamStore::new(ComputeDevice::cpu(), stanza_resf_nn::device::DType::F32);
        let mut rng = DeterministicRng::from_u64(456);
        let _enc = TransformerEncoder::new(&store.scope(""), tf_cfg, &mut rng).unwrap();
        let tensors = store.export_tensors().unwrap();
        let meta = stanza_resf_nn::weights::CheckpointMetadata::new().with_model_kind("bert");
        save_safetensors(dir.join("model.safetensors"), &tensors, &meta).unwrap();
    }

    #[test]
    fn depparse_trainer_types_are_send_and_sync() {
        assert_send_sync::<DepparseTrainerConfig>();
        assert_send_sync::<DepparseSentenceSample>();
        assert_send_sync::<DepparseDataset>();
        assert_send_sync::<DepparseBatch>();
        assert_send_sync::<DepparseBatcher>();
        assert_send_sync::<DepparseTrainer>();
        assert_send_sync::<DepparseTrainingReport>();
    }

    #[test]
    fn depparse_trains_four_term_loss_resumes_validates_level2_and_rejects_bad_heads() {
        let base_dir = std::env::temp_dir().join(format!(
            "stanza_depparse_trainer_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        let full_dir = base_dir.join("full");
        let split_dir = base_dir.join("split");

        let doc = load_conllu_corpus_str(DEPPARSE_SAMPLE_CONLLU, None).unwrap();

        // Preserve ':' subtype verbatim in deprel vocab.
        let ds = DepparseDataset::from_document(&doc).unwrap();
        let (mv, _) =
            build_depparse_vocab(&ds, "en", None, None, 0.0, XposVocabMode::Auto, 7).unwrap();
        let deprel_vocab = mv.get("deprel").unwrap().as_base().unwrap();
        assert!(deprel_vocab.contains("nsubj:outer"));

        // 1. Continuous 4-term loss training + DepparseProcessor reload + Level-2 validation.
        let cfg = DepparseTrainerConfig::new("en")
            .with_dims(6, 6, 12, 1, 10)
            .with_char_config(true, 6, 8, 8)
            .with_aux_losses(true, true)
            .with_dropouts(0.0, 0.0, 0.0)
            .with_batch_size(2, 0)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(4).with_seed(37))
            .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);

        let (_m_full, rep_full) = DepparseTrainer::new(cfg.clone())
            .unwrap()
            .train(&doc, Some(&doc), Some(&full_dir))
            .unwrap();
        assert!(rep_full.best_las.is_some());
        assert!(
            rep_full.training.history[3].train_loss < rep_full.training.history[0].train_loss,
            "expected depparse 4-term loss decrease: first={}, last={}",
            rep_full.training.history[0].train_loss,
            rep_full.training.history[3].train_loss
        );

        let reloaded = DepparseModel::load(
            rep_full.best_bundle_dir.as_ref().unwrap(),
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let proc = DepparseProcessor::new(Arc::new(reloaded));
        let mut stripped = strip_annotations(&doc, AnnotationStripTarget::Depparse).unwrap();
        proc.process(&mut stripped).unwrap();
        let val_opts = ValidationOptions::new().with_max_level(ValidationLevel::Level2);
        for sent in stripped.sentences() {
            let vrep = validate_sentence(sent, &val_opts);
            assert!(
                vrep.is_valid(),
                "expected Level-2 valid tree from trained DepparseProcessor, got {:?}",
                vrep.issues()
            );
        }

        // 2. Interrupt at epoch 2 and resume through epoch 4 -> bit-exact trajectory.
        let mut cfg_p1 = cfg.clone();
        cfg_p1.training.max_epochs = 2;
        DepparseTrainer::new(cfg_p1)
            .unwrap()
            .train(&doc, Some(&doc), Some(&split_dir))
            .unwrap();
        let snap2 = split_dir.join("checkpoints").join("epoch_000002");
        let (_m_p2, rep_p2) = DepparseTrainer::new(cfg)
            .unwrap()
            .train_or_resume(&doc, Some(&doc), Some(&split_dir), Some(&snap2))
            .unwrap();
        for (a, b) in rep_full.training.history[2..]
            .iter()
            .zip(rep_p2.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        // 3. Toggle aux losses off (linearization=false, distance=false) also trains cleanly.
        let cfg_no_aux = DepparseTrainerConfig::new("en")
            .with_dims(6, 6, 10, 1, 8)
            .with_char_config(false, 0, 0, 8)
            .with_aux_losses(false, false)
            .with_dropouts(0.0, 0.0, 0.0)
            .with_batch_size(2, 0)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(2).with_seed(43));
        let (_m_no_aux, rep_no_aux) = DepparseTrainer::new(cfg_no_aux)
            .unwrap()
            .train(&doc, None, None)
            .unwrap();
        assert_eq!(rep_no_aux.training.completed_epochs, 2);

        // 4. Out-of-range head and missing head rejected with E511.
        let bad_head_doc = load_conllu_corpus_str(INVALID_HEAD_CONLLU, None).unwrap();
        assert_eq!(
            DepparseDataset::from_document(&bad_head_doc)
                .unwrap_err()
                .code(),
            "E511"
        );
        let stripped_doc = strip_annotations(&doc, AnnotationStripTarget::Depparse).unwrap();
        assert_eq!(
            DepparseDataset::from_document(&stripped_doc)
                .unwrap_err()
                .code(),
            "E511"
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn depparse_lora_fine_tuning_saves_companion_bert_lora_safetensors() {
        let base_dir =
            std::env::temp_dir().join(format!("stanza_depparse_lora_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let hf_dir = base_dir.join("tiny_hf");
        let out_dir = base_dir.join("out");
        write_tiny_hf_bert_dir(&hf_dir);

        let doc = load_conllu_corpus_str(DEPPARSE_SAMPLE_CONLLU, None).unwrap();
        let lora_cfg = LoraConfig::new(2, 4.0)
            .with_dropout(0.0)
            .with_target_modules(["query", "value"]);
        let cfg = DepparseTrainerConfig::new("en")
            .with_dims(6, 6, 10, 1, 8)
            .with_char_config(false, 0, 0, 8)
            .with_dropouts(0.0, 0.0, 0.0)
            .with_bert_lora(&hf_dir, Some(lora_cfg), 0.2)
            .with_batch_size(2, 0)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(3).with_seed(53))
            .with_checkpoint_strategy(CheckpointingStrategy::KeepLastN { keep_last: 1 });

        let (_model, rep) = DepparseTrainer::new(cfg)
            .unwrap()
            .train(&doc, Some(&doc), Some(&out_dir))
            .unwrap();
        assert!(rep.lora_enabled);
        let best_dir = rep.best_bundle_dir.as_ref().unwrap();
        assert!(best_dir.join("bert_lora.safetensors").is_file());

        let adapter = stanza_resf_models::bridge::load_lora_adapter_from_path(
            best_dir,
            &ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(adapter.config().rank, 2);

        let _ = std::fs::remove_dir_all(&base_dir);
    }
}
