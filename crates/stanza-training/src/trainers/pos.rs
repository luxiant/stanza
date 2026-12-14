//! Multi-representation POS and morphological feature tagger trainer (`PosTrainer`).
//!
//! Aligns with `stanza/models/pos/{data,trainer,vocab}.py` and layer-6 `PosModel`:
//! - Builds deterministic layer-2 `MultiVocab` (`word`, `char`, `upos`, `xpos`, `feats`) strictly
//!   from regular syntactic words (`Sentence::words()`, excluding `empty_words`), applying
//!   `word_cutoff` auto-rules (`0` when `Pretrain` is absent or `< 5000`, else `7`),
//!   `word_unk_drop`, and `XposVocabMode` (`Auto` / `Single` / `Composite`).
//! - Supports optional frozen `Pretrain`, forward/backward `CharLm`, and local Hugging Face
//!   `ContextualEmbedder` (frozen or PEFT `'bert_lora'` via auxiliary `ParamStore` and
//!   differential learning rate `lr * bert_learning_rate`).
//! - Evaluates validation documents with CoNLL-18 (`UPOS`, `XPOS`, `UFeats`, `AllTags`),
//!   automatically selecting the single present column or `AllTags` as primary metric, and
//!   atomically persists `best/` bundles (plus `best/bert_lora.safetensors` when LoRA is active)
//!   immediately loadable by `PosProcessor`.

// DD:DQ-222 — Implements PosTrainer with MultiVocab construction, optional Pretrain/CharLm/LoRA, CoNLL-18 eval, and PosProcessor bundle export.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::Document;
use stanza_resf_doc::vocab::{CompositeVocab, MultiVocab, Vocab, VocabEntry};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_models::bridge::load_transformer_embedder;
use stanza_resf_models::pos::{PosConfig, PosGoldTags, PosModel, PosProcessor, TagColumnLink};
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
use crate::eval::{Conll18EvalOptions, evaluate_documents_with_options};
use crate::prep::{AnnotationStripTarget, strip_annotations};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, XposVocabMode, build_char_vocab_from_words,
    build_frequency_vocab, build_lora_contextual_embedder, build_lr_scheduler, build_optimizer,
    build_training_engine, build_word_vocab_with_unk_drop, choose_simplest_xpos_vocab,
    export_lora_checkpoint, resolve_compute_device, resolve_word_cutoff,
};

const DEFAULT_POS_LR: f64 = 3e-3;
const DEFAULT_POS_BERT_LR_MULT: f64 = 0.1;
const DEFAULT_POS_GRAD_CLIP: f64 = 1.0;

/// Configuration for [`PosTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PosTrainerConfig {
    /// Language or treebank shorthand.
    pub lang: String,
    /// Word embedding dimension (`0` disables `word_emb`, upstream default `75`).
    pub word_emb_dim: usize,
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
    /// Whether `CharacterModel` is bidirectional.
    pub char_bidirectional: bool,
    /// Character LSTM recurrent dropout probability.
    pub char_rec_dropout: f64,
    /// Optional linear projection width applied to each `CharLm` direction (`0` disables).
    pub charlm_transform_dim: usize,
    /// Highway-LSTM hidden dimension per direction (upstream default `200`).
    pub hidden_dim: usize,
    /// Number of stacked Highway-LSTM layers (upstream default `2`).
    pub num_layers: usize,
    /// Hidden projection width for `upos_hid` and flat secondary heads (upstream default `400`).
    pub deep_biaff_hidden_dim: usize,
    /// Hidden projection width for composite tag heads (upstream default `100`).
    pub composite_deep_biaff_hidden_dim: usize,
    /// Parent tag embedding dimension (`upos_emb`, upstream default `50`).
    pub tag_emb_dim: usize,
    /// Whether secondary columns share `upos_hid` with linear heads.
    pub share_hid: bool,
    /// Conditioning link mode between secondary columns and `upos`.
    pub tag_column_link: TagColumnLink,
    /// Whether to detach parent hidden states in `TagColumnLink::Hidden` mode.
    pub detach_parent_tags: bool,
    /// Dropout probability in `[0.0, 1.0)` (upstream default `0.5`).
    pub dropout: f64,
    /// Variational recurrent dropout probability in `[0.0, 1.0)`.
    pub rec_dropout: f64,
    /// Token-level word dropout probability in `[0.0, 1.0)` (upstream default `0.33`).
    pub word_dropout: f64,
    /// Optional explicit word frequency cutoff (`None` selects `0` when pretrain absent or `< 5000`, else `7`).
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
    /// Optimizer configuration for primary POS model weights.
    pub optimizer: OptimizerConfig,
    /// Learning-rate schedule configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Common training loop configuration.
    pub training: TrainingConfig,
    /// Snapshot retention strategy under `checkpoints/`.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Compute device specifier (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for PosTrainerConfig {
    fn default() -> Self {
        Self::new("en")
    }
}

impl PosTrainerConfig {
    /// Creates a [`PosTrainerConfig`] with Stanza defaults for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        let base = PosConfig::default();
        let training = TrainingConfig::default()
            .with_monitor("AllTags", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_POS_GRAD_CLIP)));
        Self {
            lang: lang.into(),
            word_emb_dim: base.word_emb_dim,
            transformed_dim: base.transformed_dim,
            char: base.char,
            char_emb_dim: base.char_emb_dim,
            char_hidden_dim: base.char_hidden_dim,
            char_num_layers: base.char_num_layers,
            char_bidirectional: base.char_bidirectional,
            char_rec_dropout: base.char_rec_dropout,
            charlm_transform_dim: base.charlm_transform_dim,
            hidden_dim: base.hidden_dim,
            num_layers: base.num_layers,
            deep_biaff_hidden_dim: base.deep_biaff_hidden_dim,
            composite_deep_biaff_hidden_dim: base.composite_deep_biaff_hidden_dim,
            tag_emb_dim: base.tag_emb_dim,
            share_hid: base.share_hid,
            tag_column_link: base.tag_column_link,
            detach_parent_tags: base.detach_parent_tags,
            dropout: base.dropout,
            rec_dropout: base.rec_dropout,
            word_dropout: base.word_dropout,
            word_cutoff: None,
            word_unk_drop: 0.0,
            xpos_vocab_mode: XposVocabMode::Auto,
            bert_model_dir: None,
            bert_hidden_layers: None,
            lora: None,
            bert_learning_rate: DEFAULT_POS_BERT_LR_MULT,
            batch_size: base.batch_size,
            max_batch_tokens: base.max_batch_tokens,
            optimizer: OptimizerConfig::new("adam", DEFAULT_POS_LR).with_betas(0.9, 0.9),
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
        hidden_dim: usize,
        num_layers: usize,
        deep_biaff_hidden_dim: usize,
        composite_deep_biaff_hidden_dim: usize,
    ) -> Self {
        self.word_emb_dim = word_emb_dim;
        self.hidden_dim = hidden_dim;
        self.num_layers = num_layers;
        self.deep_biaff_hidden_dim = deep_biaff_hidden_dim;
        self.composite_deep_biaff_hidden_dim = composite_deep_biaff_hidden_dim;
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

    /// Validates all POS trainer hyperparameters, returning `E510` on error.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0
            || self.num_layers == 0
            || self.deep_biaff_hidden_dim == 0
            || self.composite_deep_biaff_hidden_dim == 0
            || self.batch_size == 0
        {
            return Err(StanzaError::training(
                "PosTrainerConfig requires positive hidden_dim, num_layers, biaffine dims, and batch_size",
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
                    "PosTrainerConfig::{name} must be in [0.0, 1.0), got {p}"
                )));
            }
        }
        if !self.bert_learning_rate.is_finite() || self.bert_learning_rate <= 0.0 {
            return Err(StanzaError::training(format!(
                "PosTrainerConfig::bert_learning_rate must be finite and > 0.0, got {}",
                self.bert_learning_rate
            )));
        }
        if let Some(ref lora) = self.lora {
            lora.validate()?;
            if self.bert_model_dir.is_none() {
                return Err(StanzaError::training(
                    "PosTrainerConfig::lora requires bert_model_dir to be configured",
                ));
            }
        }
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// Single sentence sample extracted from regular syntactic words (`Sentence::words()`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PosSentenceSample {
    /// Regular word surface forms.
    pub words: Vec<String>,
    /// Gold UPOS tags (`"_"` when absent).
    pub upos: Vec<String>,
    /// Gold XPOS tags (`"_"` when absent).
    pub xpos: Vec<String>,
    /// Gold morphological FEATS strings (`"_"` when absent).
    pub feats: Vec<String>,
}

/// Dataset of [`PosSentenceSample`]s extracted strictly from `Sentence::words()` (excluding `empty_words`).
#[derive(Debug, Clone)]
pub struct PosDataset {
    samples: Vec<PosSentenceSample>,
}

impl PosDataset {
    /// Extracts regular syntactic words and POS tags from a gold CoNLL-U [`Document`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Dataset`] (`E511`) if `doc` yields zero non-empty sentences.
    pub fn from_document(doc: &Document) -> Result<Self> {
        let mut samples = Vec::new();
        for sent in doc.sentences() {
            let mut words = Vec::new();
            let mut upos = Vec::new();
            let mut xpos = Vec::new();
            let mut feats = Vec::new();
            for w in sent.words() {
                words.push(w.text().to_string());
                upos.push(w.upos().unwrap_or("_").to_string());
                xpos.push(w.xpos().unwrap_or("_").to_string());
                feats.push(w.feats().unwrap_or("_").to_string());
            }
            if !words.is_empty() {
                samples.push(PosSentenceSample {
                    words,
                    upos,
                    xpos,
                    feats,
                });
            }
        }
        if samples.is_empty() {
            return Err(StanzaError::dataset(
                "PosDataset cannot be constructed from a document with zero syntactic words",
            ));
        }
        Ok(Self { samples })
    }

    /// Returns the extracted sentence samples.
    pub fn samples(&self) -> &[PosSentenceSample] {
        &self.samples
    }
}

impl Dataset<PosSentenceSample> for PosDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<PosSentenceSample> {
        self.samples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "PosDataset index {index} out of bounds for length {}",
                self.samples.len()
            ))
        })
    }
}

/// Builds a deterministic POS [`MultiVocab`] (`word`, `char`, `upos`, `xpos`, `feats`) and
/// `word_ignore` list from a gold CoNLL-U [`Document`].
#[allow(clippy::too_many_arguments)]
pub fn build_pos_vocab(
    doc: &Document,
    lang: &str,
    word_cutoff: Option<usize>,
    pretrain: Option<&Pretrain>,
    word_unk_drop: f64,
    xpos_mode: XposVocabMode,
    seed: u64,
) -> Result<(MultiVocab, Vec<String>)> {
    // DD:DQ-222 — Builds deterministic POS MultiVocab excluding empty_words with word_cutoff and auto XPOS selection.
    let mut words = Vec::new();
    let mut upos_vals = Vec::new();
    let mut xpos_vals = Vec::new();
    let mut feats_vals = Vec::new();

    for sent in doc.sentences() {
        for w in sent.words() {
            words.push(w.text().to_string());
            upos_vals.push(w.upos().unwrap_or("_").to_string());
            xpos_vals.push(w.xpos().unwrap_or("_").to_string());
            feats_vals.push(w.feats().unwrap_or("_").to_string());
        }
    }
    if words.is_empty() {
        return Err(StanzaError::dataset(
            "cannot build POS MultiVocab from empty document",
        ));
    }

    let cutoff = resolve_word_cutoff(word_cutoff, pretrain);
    let (word_vocab, word_ignore) =
        build_word_vocab_with_unk_drop(&words, lang, cutoff, word_unk_drop, seed);
    let char_vocab = build_char_vocab_from_words(&words, lang);
    let upos_vocab = build_frequency_vocab(&upos_vals, lang, 0, false);
    let xpos_entry = choose_simplest_xpos_vocab(&xpos_vals, lang, xpos_mode);
    let feats_vocab = CompositeVocab::build_keyed(&feats_vals, lang, "|")?;

    let mut mv = MultiVocab::new();
    mv.insert("word", VocabEntry::Base(word_vocab));
    mv.insert("char", VocabEntry::Char(char_vocab));
    mv.insert("upos", VocabEntry::Base(upos_vocab));
    mv.insert("xpos", xpos_entry);
    mv.insert("feats", VocabEntry::Composite(feats_vocab));
    Ok((mv, word_ignore))
}

/// Automatically selects the primary POS CoNLL-18 evaluation metric matching `pos/trainer.py`:
/// if only one of `UPOS`, `XPOS`, `UFeats` is annotated in `dev_doc`, selects that column;
/// otherwise selects `"AllTags"`.
pub fn select_pos_primary_metric(dev_doc: &Document) -> &'static str {
    let mut has_upos = false;
    let mut has_xpos = false;
    let mut has_feats = false;
    for sent in dev_doc.sentences() {
        for w in sent.words() {
            if w.upos().is_some_and(|v| !v.is_empty() && v != "_") {
                has_upos = true;
            }
            if w.xpos().is_some_and(|v| !v.is_empty() && v != "_") {
                has_xpos = true;
            }
            if w.feats().is_some_and(|v| !v.is_empty() && v != "_") {
                has_feats = true;
            }
        }
    }
    match (has_upos, has_xpos, has_feats) {
        (true, false, false) => "UPOS",
        (false, true, false) => "XPOS",
        (false, false, true) => "UFeats",
        _ => "AllTags",
    }
}

/// Collated minibatch consumed by [`PosModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct PosBatch {
    sentences: Vec<Vec<String>>,
    gold: Vec<PosGoldTags>,
    num_tokens: usize,
}

/// Collates [`PosSentenceSample`] items into a [`PosBatch`].
#[derive(Debug, Clone, Default)]
pub struct PosBatcher;

impl PosBatcher {
    /// Creates a new [`PosBatcher`].
    pub const fn new() -> Self {
        Self
    }
}

impl Batcher<PosSentenceSample, PosBatch> for PosBatcher {
    fn batch(&self, items: Vec<PosSentenceSample>, _device: &ComputeDevice) -> Result<PosBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("PosBatcher received empty batch"));
        }
        let mut sentences = Vec::with_capacity(items.len());
        let mut gold = Vec::with_capacity(items.len());
        let mut num_tokens = 0usize;
        for s in items {
            num_tokens = num_tokens.saturating_add(s.words.len());
            sentences.push(s.words);
            gold.push(PosGoldTags {
                upos: Some(s.upos),
                xpos: Some(s.xpos),
                feats: Some(s.feats),
            });
        }
        Ok(PosBatch {
            sentences,
            gold,
            num_tokens,
        })
    }
}

/// Strongly typed report returned by [`PosTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PosTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Monitored primary CoNLL-18 metric name (`"UPOS"`, `"XPOS"`, `"UFeats"`, `"AllTags"`, or `"train_loss"`).
    pub primary_metric: String,
    /// Best primary validation score observed, if validation ran.
    pub best_score: Option<f64>,
    /// Validation `UPOS` F1 at best epoch, if validation ran.
    pub best_upos_f1: Option<f64>,
    /// Validation `XPOS` F1 at best epoch, if validation ran.
    pub best_xpos_f1: Option<f64>,
    /// Validation `UFeats` F1 at best epoch, if validation ran.
    pub best_ufeats_f1: Option<f64>,
    /// Validation `AllTags` F1 at best epoch, if validation ran.
    pub best_all_tags_f1: Option<f64>,
    /// Word vocabulary size (`MultiVocab["word"].len()`).
    pub word_vocab_size: usize,
    /// Whether `'bert_lora'` PEFT fine-tuning was active.
    pub lora_enabled: bool,
    /// Path to persisted `best/` canonical `safetensors` bundle immediately loadable by `PosProcessor`.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainablePos {
    model: Arc<PosModel>,
    lora_store: Option<ParamStore>,
    lora_config: Option<LoraConfig>,
    bert_model_meta: Option<String>,
    dev_gold: Option<Document>,
    dev_stripped: Option<Document>,
    primary_metric: String,
}

impl TrainableModel for TrainablePos {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "pos"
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

impl TrainStep<PosBatch> for TrainablePos {
    fn train_step(
        &self,
        batch: &PosBatch,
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

impl EvalStep<PosBatch> for TrainablePos {
    fn eval_step(&self, batch: &PosBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = self
            .model
            .forward_loss(&batch.sentences, &batch.gold, &mut eval_rng)?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.num_tokens)?;

        if let (Some(gold_doc), Some(stripped_template)) = (&self.dev_gold, &self.dev_stripped) {
            let proc = PosProcessor::new(Arc::clone(&self.model));
            let mut pred_doc = stripped_template.clone();
            proc.process(&mut pred_doc)?;
            let eval_opts = Conll18EvalOptions::new().with_multiple_roots_okay(true);
            let conll = evaluate_documents_with_options(gold_doc, &pred_doc, &eval_opts)?;
            let upos = conll.get("UPOS").map_or(0.0, |m| m.f1);
            let xpos = conll.get("XPOS").map_or(0.0, |m| m.f1);
            let ufeats = conll.get("UFeats").map_or(0.0, |m| m.f1);
            let all_tags = conll.get("AllTags").map_or(0.0, |m| m.f1);
            let primary_val = match self.primary_metric.as_str() {
                "UPOS" => upos,
                "XPOS" => xpos,
                "UFeats" => ufeats,
                _ => all_tags,
            };
            out = out
                .with_metric("UPOS", upos)
                .with_metric("XPOS", xpos)
                .with_metric("UFeats", ufeats)
                .with_metric("AllTags", all_tags)
                .with_metric(self.primary_metric.clone(), primary_val);
        }

        Ok(out)
    }
}

/// High-level multi-representation POS and morphological feature tagger trainer.
#[derive(Clone)]
pub struct PosTrainer {
    config: PosTrainerConfig,
    pretrain: Option<Arc<Pretrain>>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    contextual_embedder: Option<Arc<dyn ContextualEmbedder>>,
}

impl std::fmt::Debug for PosTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PosTrainer")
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

impl PosTrainer {
    /// Creates a validated [`PosTrainer`].
    pub fn new(config: PosTrainerConfig) -> Result<Self> {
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
    pub const fn config(&self) -> &PosTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`PosModel`] from `train_doc` and optional `dev_doc`.
    pub fn train(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(PosModel, PosTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, None, Vec::new())
    }

    /// Trains or losslessly resumes a [`PosModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(PosModel, PosTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, resume_from, Vec::new())
    }

    /// Trains or resumes a [`PosModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(PosModel, PosTrainingReport)> {
        // DD:DQ-222 — Executes multi-representation POS training with optional LoRA auxiliary store and CoNLL-18 validation.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let (vocab, word_ignore) = build_pos_vocab(
            train_doc,
            &self.config.lang,
            self.config.word_cutoff,
            self.pretrain.as_deref(),
            self.config.word_unk_drop,
            self.config.xpos_vocab_mode,
            self.config.training.seed,
        )?;
        let word_vocab_size = vocab
            .get("word")
            .and_then(VocabEntry::as_base)
            .map_or(0, Vocab::len);

        let train_ds = Arc::new(PosDataset::from_document(train_doc)?);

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

        let mut model_cfg = PosConfig::new(&self.config.lang, self.config.hidden_dim);
        model_cfg.word_emb_dim = self.config.word_emb_dim;
        model_cfg.transformed_dim = self.config.transformed_dim;
        model_cfg.char = self.config.char;
        model_cfg.char_emb_dim = self.config.char_emb_dim;
        model_cfg.char_hidden_dim = self.config.char_hidden_dim;
        model_cfg.char_num_layers = self.config.char_num_layers;
        model_cfg.char_bidirectional = self.config.char_bidirectional;
        model_cfg.char_rec_dropout = self.config.char_rec_dropout;
        model_cfg.charlm = self.forward_charlm.is_some() && self.backward_charlm.is_some();
        model_cfg.charlm_transform_dim = self.config.charlm_transform_dim;
        model_cfg.num_layers = self.config.num_layers;
        model_cfg.deep_biaff_hidden_dim = self.config.deep_biaff_hidden_dim;
        model_cfg.composite_deep_biaff_hidden_dim = self.config.composite_deep_biaff_hidden_dim;
        model_cfg.tag_emb_dim = self.config.tag_emb_dim;
        model_cfg.share_hid = self.config.share_hid;
        model_cfg.tag_column_link = self.config.tag_column_link;
        model_cfg.detach_parent_tags = self.config.detach_parent_tags;
        model_cfg.dropout = self.config.dropout;
        model_cfg.rec_dropout = self.config.rec_dropout;
        model_cfg.word_dropout = self.config.word_dropout;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.max_batch_tokens = self.config.max_batch_tokens;
        if let Some(ref emb) = embedder {
            model_cfg.bert_hidden_dim = emb.hidden_size();
        }

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = PosModel::new(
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
            DataLoader::new(train_ds, PosBatcher::new(), dl_cfg, device.clone())?;
        if self.config.max_batch_tokens > 0 {
            train_loader = train_loader.with_length_fn(|s| s.words.len());
        }

        let (eval_loader_owned, dev_gold, dev_stripped, primary_metric) = match dev_doc {
            Some(dd) => {
                let dev_ds = Arc::new(PosDataset::from_document(dd)?);
                let eval_bs = dev_ds.len().max(1);
                let loader = DataLoader::new(
                    dev_ds,
                    PosBatcher::new(),
                    DataLoaderConfig::new(eval_bs).with_shuffle(false),
                    device.clone(),
                )?;
                let stripped = strip_annotations(dd, AnnotationStripTarget::Pos)?;
                let metric = select_pos_primary_metric(dd).to_string();
                (Some(loader), Some(dd.clone()), Some(stripped), metric)
            }
            None => (None, None, None, "train_loss".to_string()),
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<PosBatch>> = eval_loader_owned
            .as_ref()
            .map(|l| l as &dyn EpochDataLoader<PosBatch>);

        let lora_enabled = lora_store.is_some();
        let trainable = TrainablePos {
            model: Arc::new(model),
            lora_store,
            lora_config,
            bert_model_meta,
            dev_gold,
            dev_stripped,
            primary_metric: primary_metric.clone(),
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
        train_cfg.monitor_metric = primary_metric.clone();
        train_cfg.monitor_direction = if eval_loader_owned.is_some() {
            MetricDirection::Maximize
        } else {
            MetricDirection::Minimize
        };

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
            PosModel::load(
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
            PosModel::from_checkpoint(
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

        let summary = PosTrainingReport {
            best_score: if eval_loader_owned.is_some() {
                best_epoch_metrics.and_then(|e| e.eval_metrics.get(&primary_metric).copied())
            } else {
                None
            },
            best_upos_f1: best_epoch_metrics.and_then(|e| e.eval_metrics.get("UPOS").copied()),
            best_xpos_f1: best_epoch_metrics.and_then(|e| e.eval_metrics.get("XPOS").copied()),
            best_ufeats_f1: best_epoch_metrics.and_then(|e| e.eval_metrics.get("UFeats").copied()),
            best_all_tags_f1: best_epoch_metrics
                .and_then(|e| e.eval_metrics.get("AllTags").copied()),
            training: report,
            primary_metric,
            word_vocab_size,
            lora_enabled,
            best_bundle_dir,
        };

        Ok((final_model, summary))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use stanza_resf_nn::charlm::CharLmDirection;
    use stanza_resf_nn::transformer::{TransformerConfig, TransformerEncoder};
    use stanza_resf_nn::weights::save_safetensors;

    use super::*;
    use crate::prep::{PretrainBuildConfig, build_pretrain_from_reader, load_conllu_corpus_str};
    use crate::trainers::charlm::{CharLmTrainer, CharLmTrainerConfig};

    fn assert_send_sync<T: Send + Sync>() {}

    const POS_SAMPLE_CONLLU: &str = "\
# sent_id = 1
# text = The cat sat.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcat\tcat\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\tsat\tsit\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = The dog ran.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_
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
  "hidden_dropout_prob": 0.05,
  "attention_probs_dropout_prob": 0.05,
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
            .with_hidden_dropout_prob(0.05)
            .with_attention_probs_dropout_prob(0.05);
        let store = ParamStore::new(ComputeDevice::cpu(), stanza_resf_nn::device::DType::F32);
        let mut rng = DeterministicRng::from_u64(123);
        let _enc = TransformerEncoder::new(&store.scope(""), tf_cfg, &mut rng).unwrap();
        let tensors = store.export_tensors().unwrap();
        let meta = stanza_resf_nn::weights::CheckpointMetadata::new().with_model_kind("bert");
        save_safetensors(dir.join("model.safetensors"), &tensors, &meta).unwrap();
    }

    #[test]
    fn pos_trainer_types_are_send_and_sync() {
        assert_send_sync::<PosTrainerConfig>();
        assert_send_sync::<PosSentenceSample>();
        assert_send_sync::<PosDataset>();
        assert_send_sync::<PosBatch>();
        assert_send_sync::<PosBatcher>();
        assert_send_sync::<PosTrainer>();
        assert_send_sync::<PosTrainingReport>();
    }

    #[test]
    fn pos_trains_with_pretrain_charlm_resumes_and_loads_in_pos_processor() {
        let base_dir =
            std::env::temp_dir().join(format!("stanza_pos_trainer_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let full_dir = base_dir.join("full");
        let split_dir = base_dir.join("split");

        let doc = load_conllu_corpus_str(POS_SAMPLE_CONLLU, None).unwrap();
        let (pt, _) = build_pretrain_from_reader(
            Cursor::new("4 4\nthe 1 0 0 0\ncat 0 1 0 0\nsat 0 0 1 0\ndog 0 1 0 0\n"),
            &PretrainBuildConfig::new().with_lang("en"),
            &ComputeDevice::cpu(),
        )
        .unwrap();
        let pt = Arc::new(pt);

        let texts = vec!["The cat sat. The dog ran.".to_string()];
        let fwd_cfg = CharLmTrainerConfig::new("en", CharLmDirection::Forward)
            .with_dims(6, 8)
            .with_dropout(0.05, 0.0)
            .with_sequence_and_batch(8, 2)
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(1).with_seed(5));
        let (fwd, _) = CharLmTrainer::new(fwd_cfg)
            .unwrap()
            .train(&texts, None, None)
            .unwrap();
        let bwd_cfg = CharLmTrainerConfig::new("en", CharLmDirection::Backward)
            .with_dims(6, 8)
            .with_dropout(0.05, 0.0)
            .with_sequence_and_batch(8, 2)
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(1).with_seed(6));
        let (bwd, _) = CharLmTrainer::new(bwd_cfg)
            .unwrap()
            .train(&texts, None, None)
            .unwrap();
        let fwd = Arc::new(fwd);
        let bwd = Arc::new(bwd);

        let cfg = PosTrainerConfig::new("en")
            .with_dims(6, 12, 1, 10, 8)
            .with_char_config(true, 6, 8, 8)
            .with_dropouts(0.0, 0.0, 0.0)
            .with_batch_size(2, 0)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(4).with_seed(19))
            .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);

        let trainer = PosTrainer::new(cfg.clone())
            .unwrap()
            .with_pretrain(Arc::clone(&pt))
            .with_charlms(Arc::clone(&fwd), Arc::clone(&bwd));
        let (_model, rep) = trainer.train(&doc, Some(&doc), Some(&full_dir)).unwrap();
        assert_eq!(rep.primary_metric, "AllTags");
        assert!(rep.best_all_tags_f1.is_some());
        assert!(
            rep.training.history[3].train_loss < rep.training.history[0].train_loss,
            "expected POS loss decrease: first={}, last={}",
            rep.training.history[0].train_loss,
            rep.training.history[3].train_loss
        );

        // Reload best/ bundle and run through PosProcessor.
        let reloaded = PosModel::load(
            rep.best_bundle_dir.as_ref().unwrap(),
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            Some(Arc::clone(&pt)),
            Some(Arc::clone(&fwd)),
            Some(Arc::clone(&bwd)),
            None,
        )
        .unwrap();
        let proc = PosProcessor::new(Arc::new(reloaded));
        let mut stripped = strip_annotations(&doc, AnnotationStripTarget::Pos).unwrap();
        proc.process(&mut stripped).unwrap();
        assert!(
            stripped.sentences()[0]
                .words()
                .next()
                .unwrap()
                .upos()
                .is_some()
        );

        // Interrupt at epoch 2 and resume through epoch 4 -> bit-exact trajectory.
        let mut cfg_p1 = cfg.clone();
        cfg_p1.training.max_epochs = 2;
        PosTrainer::new(cfg_p1)
            .unwrap()
            .with_pretrain(Arc::clone(&pt))
            .with_charlms(Arc::clone(&fwd), Arc::clone(&bwd))
            .train(&doc, Some(&doc), Some(&split_dir))
            .unwrap();
        let snap2 = split_dir.join("checkpoints").join("epoch_000002");
        let (_m2, rep_p2) = PosTrainer::new(cfg)
            .unwrap()
            .with_pretrain(pt)
            .with_charlms(fwd, bwd)
            .train_or_resume(&doc, Some(&doc), Some(&split_dir), Some(&snap2))
            .unwrap();
        for (a, b) in rep.training.history[2..]
            .iter()
            .zip(rep_p2.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        // Empty document rejected with E511.
        let empty = Document::new(Vec::new());
        assert_eq!(
            PosDataset::from_document(&empty).unwrap_err().code(),
            "E511"
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn pos_lora_differential_training_persists_companion_bert_lora_safetensors() {
        let base_dir =
            std::env::temp_dir().join(format!("stanza_pos_lora_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let hf_dir = base_dir.join("tiny_hf");
        let out_dir = base_dir.join("out");
        write_tiny_hf_bert_dir(&hf_dir);

        let doc = load_conllu_corpus_str(POS_SAMPLE_CONLLU, None).unwrap();
        let lora_cfg = LoraConfig::new(2, 4.0)
            .with_dropout(0.05)
            .with_target_modules(["query", "value"]);
        let cfg = PosTrainerConfig::new("en")
            .with_dims(6, 10, 1, 8, 8)
            .with_char_config(false, 0, 0, 8)
            .with_dropouts(0.0, 0.0, 0.0)
            .with_bert_lora(&hf_dir, Some(lora_cfg), 0.2)
            .with_batch_size(2, 0)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(3).with_seed(29))
            .with_checkpoint_strategy(CheckpointingStrategy::KeepLastN { keep_last: 1 });

        let (_model, rep) = PosTrainer::new(cfg)
            .unwrap()
            .train(&doc, Some(&doc), Some(&out_dir))
            .unwrap();
        assert!(rep.lora_enabled);
        let best_dir = rep.best_bundle_dir.as_ref().unwrap();
        assert!(best_dir.join("bert_lora.safetensors").is_file());

        // Verify bridge.rs auto-loads the companion bert_lora.safetensors cleanly.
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
