//! Character-level BiLSTM language identification trainer (`LangIdTrainer`).
//!
//! Aligns with `stanza/models/langid/{data,model,trainer}.py` and layer-6 `LangIdModel`
//! (`DQ-154`, `DQ-231`):
//! - Normalizes gold language codes via `normalize_langid_code` (`canonicalize_lang` prioritized
//!   with `normalize_lang_code` fallback), applies optional pure-`std` `clean_text` and
//!   `max_seq_length` truncation, and rejects empty corpora or corpora with fewer than 2 distinct
//!   languages using `StanzaError::Dataset` (`E511`).
//! - Uses deterministic **equal-encoded-length bucket batching** (`LangIdBatcher` +
//!   `LangIdEpochDataLoader`) matching `langid/data.py` so `LangIdModel::forward`'s `sum_dim(1)`
//!   aggregation is never distorted by unequal-length `<PAD>` tokens.
//! - Computes optional inverse-frequency class weights (`most_frequent / lang_count`) passed to
//!   `LangIdModel::new_with_weights`, trains/resumes via `TrainingEngine`, evaluates validation
//!   sets with `eval::tasks::evaluate_classification_with_options` (supporting
//!   `merge_hyphen_prefix`), and persists `best/` bundles immediately loadable by
//!   `LangIdProcessor` and layer-4 `MultilingualPipeline`.

// DD:DQ-231 — Implements LangIdTrainer with equal-length bucket batching, inverse-frequency class weights, classification eval, and LangIdProcessor/MultilingualPipeline bundle export.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::Document;
use stanza_infra::{Result, StanzaError};
use stanza_models::langid::{
    DEFAULT_LANGID_BATCH_SIZE, DEFAULT_LANGID_MAX_SEQ_LENGTH, LANGID_PAD_TOKEN, LANGID_UNK_TOKEN,
    LangIdConfig, LangIdModel, clean_text, normalize_langid_code,
};
use stanza_nn::device::ComputeDevice;
use stanza_nn::optim::GradClip;
use stanza_nn::params::ParamStore;
use stanza_nn::tensor::{DeterministicRng, ExecutionMode, Tensor};
use stanza_nn::weights::Checkpoint;

use crate::dataset::{Batcher, Dataset, EpochDataLoader, derive_epoch_shuffle_seed};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::{ClassificationEvalOptions, evaluate_classification_with_options};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lr_scheduler, build_optimizer, build_training_engine,
    resolve_compute_device,
};

const DEFAULT_LANGID_LR: f64 = 1e-3;
const DEFAULT_LANGID_LAYERS: usize = 2;
const DEFAULT_LANGID_EMB_DIM: usize = 150;
const DEFAULT_LANGID_HIDDEN_DIM: usize = 150;
const DEFAULT_LANGID_GRAD_CLIP: f64 = 5.0;

/// Primary validation metric monitored by [`LangIdTrainer`] (`DQ-231`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LangIdDevMetric {
    /// Exact language identification accuracy (default).
    #[default]
    Accuracy,
    /// Unweighted macro-averaged F1 across languages.
    MacroF1,
    /// Support-weighted F1 across languages.
    WeightedF1,
}

impl LangIdDevMetric {
    /// Returns the metric key recorded in `TrainingEngine` history.
    pub const fn as_metric_name(self) -> &'static str {
        match self {
            Self::Accuracy => "accuracy",
            Self::MacroF1 => "macro_f1",
            Self::WeightedF1 => "weighted_f1",
        }
    }
}

/// Configuration for [`LangIdTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LangIdTrainerConfig {
    /// Number of stacked BiLSTM layers (upstream `Trainer.DEFAULT_LAYERS = 2`).
    pub num_layers: usize,
    /// Character embedding dimension (upstream `Trainer.DEFAULT_EMBEDDING_DIM = 150`).
    pub embedding_dim: usize,
    /// BiLSTM hidden dimension per direction (upstream `Trainer.DEFAULT_HIDDEN_DIM = 150`).
    pub hidden_dim: usize,
    /// Whether to apply pure-`std` `clean_text` preprocessing before encoding.
    pub clean_text: bool,
    /// Optional maximum character sequence length (upstream default `Some(1000)`).
    pub max_seq_length: Option<usize>,
    /// When `true` (default), computes inverse-frequency class weights (`most_frequent / count`)
    /// matching `langid/data.py` and attaches them to `LangIdModel::new_with_weights`.
    pub use_class_weights: bool,
    /// When `true`, collapses hyphenated subtags (`zh-hans` -> `zh`) during validation scoring.
    pub merge_hyphen_prefix: bool,
    /// Primary validation metric monitored for best-checkpoint selection.
    pub dev_metric: LangIdDevMetric,
    /// Maximum equal-length examples per minibatch (upstream `DEFAULT_BATCH_SIZE = 64`).
    pub batch_size: usize,
    /// Optimizer configuration (upstream default `AdamW`).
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

impl Default for LangIdTrainerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LangIdTrainerConfig {
    /// Creates a [`LangIdTrainerConfig`] with upstream `langid/trainer.py` defaults.
    pub fn new() -> Self {
        let dev_metric = LangIdDevMetric::Accuracy;
        let training = TrainingConfig::default()
            .with_monitor(dev_metric.as_metric_name(), MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_LANGID_GRAD_CLIP)));
        Self {
            num_layers: DEFAULT_LANGID_LAYERS,
            embedding_dim: DEFAULT_LANGID_EMB_DIM,
            hidden_dim: DEFAULT_LANGID_HIDDEN_DIM,
            clean_text: false,
            max_seq_length: Some(DEFAULT_LANGID_MAX_SEQ_LENGTH),
            use_class_weights: true,
            merge_hyphen_prefix: false,
            dev_metric,
            batch_size: DEFAULT_LANGID_BATCH_SIZE,
            optimizer: OptimizerConfig::new("adamw", DEFAULT_LANGID_LR).with_weight_decay(0.01),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::KeepLastN { keep_last: 2 },
            device: "cpu".to_string(),
        }
    }

    /// Overrides the monitored validation metric and synchronizes `training.monitor_metric`.
    pub fn with_dev_metric(mut self, metric: LangIdDevMetric) -> Self {
        self.dev_metric = metric;
        self.training = self
            .training
            .with_monitor(metric.as_metric_name(), MetricDirection::Maximize);
        self
    }

    /// Overrides whether inverse-frequency class weights are applied.
    pub const fn with_class_weights(mut self, enabled: bool) -> Self {
        self.use_class_weights = enabled;
        self
    }

    /// Overrides whether `clean_text` preprocessing is applied.
    pub const fn with_clean_text(mut self, enabled: bool) -> Self {
        self.clean_text = enabled;
        self
    }

    /// Overrides the optimizer configuration.
    pub fn with_optimizer(mut self, optimizer: OptimizerConfig) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Overrides the common [`TrainingConfig`].
    pub fn with_training(mut self, training: TrainingConfig) -> Self {
        self.training = training;
        self
    }

    /// Overrides the compute device specifier.
    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = device.into();
        self
    }

    /// Validates all language-ID trainer configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Training`] (`E510`) on invalid architecture or loop parameters.
    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 || self.embedding_dim == 0 || self.hidden_dim == 0 {
            return Err(StanzaError::training(
                "LangIdTrainerConfig num_layers, embedding_dim, and hidden_dim must be positive",
            ));
        }
        if self.batch_size == 0 {
            return Err(StanzaError::training(
                "LangIdTrainerConfig.batch_size must be positive",
            ));
        }
        if let Some(max_len) = self.max_seq_length
            && max_len == 0
        {
            return Err(StanzaError::training(
                "LangIdTrainerConfig.max_seq_length must be positive when set",
            ));
        }
        let _opt = build_optimizer(&self.optimizer)?;
        let _sched = build_lr_scheduler(self.optimizer.lr, &self.lr_schedule)?;
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

// DD:DQ-263 — Marks LangIdExample #[non_exhaustive] while keeping LangIdExample::new as constructor.
/// One `(text, lang)` training or evaluation example for [`LangIdTrainer`] (`DQ-231`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LangIdExample {
    /// Input document or sentence text.
    pub text: String,
    /// Canonicalized language identifier (for example `"en"`, `"zh-hans"`, `"fr"`).
    pub lang: String,
}

impl LangIdExample {
    /// Constructs a [`LangIdExample`] with canonicalized language code.
    pub fn new(text: impl Into<String>, lang: impl AsRef<str>) -> Result<Self> {
        let raw_lang = lang.as_ref().trim();
        if raw_lang.is_empty() {
            return Err(StanzaError::dataset(
                "LangIdExample requires a non-empty language code",
            ));
        }
        let canonical = normalize_langid_code(raw_lang).map_err(|e| {
            StanzaError::dataset(format!("invalid language code '{raw_lang}': {e}"))
        })?;
        Ok(Self {
            text: text.into(),
            lang: canonical,
        })
    }
}

/// Dataset of normalized `(text, lang)` examples for [`LangIdTrainer`] (`DQ-231`).
#[derive(Debug, Clone)]
pub struct LangIdDataset {
    examples: Vec<LangIdExample>,
    languages: Vec<String>,
}

impl LangIdDataset {
    /// Constructs a validated [`LangIdDataset`] from `(text, lang)` pairs, optionally requiring
    /// at least 2 distinct languages (enforced for training sets).
    pub fn from_examples(
        examples: Vec<LangIdExample>,
        do_clean_text: bool,
        max_seq_length: Option<usize>,
        require_at_least_two_langs: bool,
    ) -> Result<Self> {
        // DD:DQ-231 — Normalizes language codes and enforces non-empty corpus with >= 2 distinct languages for training.
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "LangIdDataset requires at least one example",
            ));
        }
        let mut normalized = Vec::with_capacity(examples.len());
        let mut lang_set = BTreeSet::new();

        for ex in examples {
            let checked = LangIdExample::new(ex.text, &ex.lang)?;
            let cleaned = if do_clean_text {
                clean_text(&checked.text)
            } else {
                checked.text
            };
            let truncated = match max_seq_length {
                Some(limit) if limit > 0 => cleaned.chars().take(limit).collect(),
                _ => cleaned,
            };
            lang_set.insert(checked.lang.clone());
            normalized.push(LangIdExample {
                text: truncated,
                lang: checked.lang,
            });
        }

        if require_at_least_two_langs && lang_set.len() < 2 {
            return Err(StanzaError::dataset(format!(
                "LangIdTrainer requires at least 2 distinct languages, found {}",
                lang_set.len()
            )));
        }

        Ok(Self {
            examples: normalized,
            languages: lang_set.into_iter().collect(),
        })
    }

    /// Extracts a [`LangIdDataset`] from a slice of layer-2 `Document`s carrying `Document::lang()`.
    pub fn from_documents(
        docs: &[Document],
        do_clean_text: bool,
        max_seq_length: Option<usize>,
        require_at_least_two_langs: bool,
    ) -> Result<Self> {
        if docs.is_empty() {
            return Err(StanzaError::dataset(
                "LangIdDataset cannot be constructed from an empty document slice",
            ));
        }
        let mut examples = Vec::with_capacity(docs.len());
        for (idx, doc) in docs.iter().enumerate() {
            let Some(lang) = doc.lang() else {
                return Err(StanzaError::dataset(format!(
                    "LangId document {idx} is missing a document-level lang annotation"
                )));
            };
            let text = doc.text().unwrap_or("");
            examples.push(LangIdExample::new(text, lang)?);
        }
        Self::from_examples(
            examples,
            do_clean_text,
            max_seq_length,
            require_at_least_two_langs,
        )
    }

    /// Returns the preprocessed examples.
    pub fn examples(&self) -> &[LangIdExample] {
        &self.examples
    }

    /// Returns the sorted distinct canonical language codes present in this dataset.
    pub fn languages(&self) -> &[String] {
        &self.languages
    }
}

impl Dataset<LangIdExample> for LangIdDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<LangIdExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "LangIdDataset index {index} out of bounds for length {}",
                self.examples.len()
            ))
        })
    }
}

/// Deterministic character/language vocabularies and inverse-frequency class weights
/// constructed for [`LangIdModel`] (`DQ-231`).
#[derive(Debug, Clone, PartialEq)]
pub struct LangIdVocabs {
    /// Deterministic character-to-index map (`<PAD>` = 0, `<UNK>` = 1).
    pub char_to_idx: BTreeMap<String, usize>,
    /// Deterministic canonical language-to-index map.
    pub tag_to_idx: BTreeMap<String, usize>,
    /// Inverse-frequency class weights aligned with `tag_to_idx` indices (`most_frequent / count`).
    pub class_weights: Vec<f32>,
}

/// Deterministically builds character/language vocabularies and inverse-frequency class weights
/// for [`LangIdModel`] (`DQ-231`).
pub fn build_langid_vocabs(examples: &[LangIdExample]) -> Result<LangIdVocabs> {
    if examples.is_empty() {
        return Err(StanzaError::dataset(
            "cannot build LangId vocabularies from empty examples",
        ));
    }
    let mut chars: BTreeSet<String> = BTreeSet::new();
    let mut lang_counts: BTreeMap<String, usize> = BTreeMap::new();

    for ex in examples {
        *lang_counts.entry(ex.lang.clone()).or_insert(0) += 1;
        for ch in ex.text.chars() {
            let s = ch.to_string();
            if s != LANGID_PAD_TOKEN && s != LANGID_UNK_TOKEN {
                chars.insert(s);
            }
        }
    }

    if lang_counts.len() < 2 {
        return Err(StanzaError::dataset(format!(
            "LangIdTrainer requires at least 2 distinct languages, found {}",
            lang_counts.len()
        )));
    }

    let mut char_to_idx = BTreeMap::new();
    char_to_idx.insert(LANGID_PAD_TOKEN.to_string(), 0);
    char_to_idx.insert(LANGID_UNK_TOKEN.to_string(), 1);
    for (idx, ch) in chars.into_iter().enumerate() {
        char_to_idx.insert(ch, idx + 2);
    }

    let mut tag_to_idx = BTreeMap::new();
    let most_frequent = lang_counts.values().copied().max().unwrap_or(1).max(1) as f64;
    let mut class_weights = Vec::with_capacity(lang_counts.len());
    for (idx, (lang, count)) in lang_counts.into_iter().enumerate() {
        tag_to_idx.insert(lang, idx);
        let w = if count == 0 {
            0.0f32
        } else {
            (most_frequent / count as f64) as f32
        };
        class_weights.push(w);
    }

    Ok(LangIdVocabs {
        char_to_idx,
        tag_to_idx,
        class_weights,
    })
}

/// Equal-length character minibatch consumed by [`LangIdModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct LangIdBatch {
    char_ids: Tensor,
    target_lang_ids: Vec<i64>,
}

/// Encodes equal-length [`LangIdExample`] slices into a `[B, T]` [`LangIdBatch`].
#[derive(Debug, Clone)]
pub struct LangIdBatcher {
    char_to_idx: BTreeMap<String, usize>,
    tag_to_idx: BTreeMap<String, usize>,
    pad_idx: usize,
    unk_idx: usize,
}

impl LangIdBatcher {
    /// Creates a [`LangIdBatcher`] from validated `char_to_idx` and `tag_to_idx` maps.
    pub fn new(
        char_to_idx: BTreeMap<String, usize>,
        tag_to_idx: BTreeMap<String, usize>,
    ) -> Result<Self> {
        let pad_idx = *char_to_idx.get(LANGID_PAD_TOKEN).ok_or_else(|| {
            StanzaError::dataset("LangIdBatcher char_to_idx missing required '<PAD>' entry")
        })?;
        let unk_idx = *char_to_idx.get(LANGID_UNK_TOKEN).ok_or_else(|| {
            StanzaError::dataset("LangIdBatcher char_to_idx missing required 'UNK' entry")
        })?;
        Ok(Self {
            char_to_idx,
            tag_to_idx,
            pad_idx,
            unk_idx,
        })
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = text
            .chars()
            .map(|c| {
                let mut buf = [0u8; 4];
                let s = c.encode_utf8(&mut buf);
                self.char_to_idx.get(s).copied().unwrap_or(self.unk_idx) as u32
            })
            .collect();
        if ids.is_empty() {
            ids.push(self.pad_idx as u32);
        }
        ids
    }
}

impl Batcher<LangIdExample, LangIdBatch> for LangIdBatcher {
    fn batch(&self, items: Vec<LangIdExample>, device: &ComputeDevice) -> Result<LangIdBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("LangIdBatcher received empty batch"));
        }
        let mut encoded_rows: Vec<Vec<u32>> = Vec::with_capacity(items.len());
        let mut target_lang_ids: Vec<i64> = Vec::with_capacity(items.len());
        let mut expected_len: Option<usize> = None;

        for ex in items {
            let row = self.encode_text(&ex.text);
            match expected_len {
                None => expected_len = Some(row.len()),
                Some(exp) if exp != row.len() => {
                    return Err(StanzaError::dataset(format!(
                        "LangIdBatcher requires equal-length sequences per batch: expected {exp}, got {}",
                        row.len()
                    )));
                }
                Some(_) => {}
            }
            let &tid = self.tag_to_idx.get(&ex.lang).ok_or_else(|| {
                StanzaError::dataset(format!(
                    "LangId language '{}' is absent from training tag_to_idx",
                    ex.lang
                ))
            })?;
            encoded_rows.push(row);
            target_lang_ids.push(tid as i64);
        }

        let seq_len = expected_len.unwrap_or(1);
        let bsz = encoded_rows.len();
        let mut flat = Vec::with_capacity(bsz * seq_len);
        for row in encoded_rows {
            flat.extend(row);
        }
        let char_ids = Tensor::from_slice_u32(&flat, [bsz, seq_len], device)?;
        Ok(LangIdBatch {
            char_ids,
            target_lang_ids,
        })
    }
}

/// Deterministic equal-encoded-length bucket data loader implementing [`EpochDataLoader`]
/// (matching `stanza/models/langid/data.py::DataLoader`).
struct LangIdEpochDataLoader {
    dataset: Arc<LangIdDataset>,
    batcher: LangIdBatcher,
    batch_size: usize,
    shuffle: bool,
    seed: u64,
    device: ComputeDevice,
}

impl EpochDataLoader<LangIdBatch> for LangIdEpochDataLoader {
    fn load_epoch(&self, epoch: u64) -> Result<Vec<LangIdBatch>> {
        let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for idx in 0..self.dataset.len() {
            let len = self.dataset.examples[idx].text.chars().count().max(1);
            buckets.entry(len).or_default().push(idx);
        }

        let mut rng = DeterministicRng::from_seed(derive_epoch_shuffle_seed(self.seed, epoch));
        let mut index_batches: Vec<Vec<usize>> = Vec::new();
        for mut idxs in buckets.into_values() {
            if self.shuffle && idxs.len() > 1 {
                for i in (1..idxs.len()).rev() {
                    let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                    idxs.swap(i, j);
                }
            }
            for chunk in idxs.chunks(self.batch_size) {
                index_batches.push(chunk.to_vec());
            }
        }
        if self.shuffle && index_batches.len() > 1 {
            for i in (1..index_batches.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                index_batches.swap(i, j);
            }
        }

        let mut out = Vec::with_capacity(index_batches.len());
        for group in index_batches {
            let mut items = Vec::with_capacity(group.len());
            for idx in group {
                items.push(self.dataset.get(idx)?);
            }
            out.push(self.batcher.batch(items, &self.device)?);
        }
        Ok(out)
    }

    fn dataset_len(&self) -> usize {
        self.dataset.len()
    }
}

/// Strongly typed report returned by [`LangIdTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LangIdTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Monitored validation metric.
    pub dev_metric: LangIdDevMetric,
    /// Best primary validation score observed, if validation ran.
    pub best_score: Option<f64>,
    /// Validation accuracy at best epoch, if validation ran.
    pub best_accuracy: Option<f64>,
    /// Validation macro F1 at best epoch, if validation ran.
    pub best_macro_f1: Option<f64>,
    /// Validation weighted F1 at best epoch, if validation ran.
    pub best_weighted_f1: Option<f64>,
    /// Sorted canonical language codes learned by this model.
    pub languages: Vec<String>,
    /// Size of `char_to_idx` vocabulary (including `<PAD>` and `UNK`).
    pub char_vocab_size: usize,
    /// Whether inverse-frequency class weights were enabled.
    pub use_class_weights: bool,
    /// Path to persisted `best/` canonical `safetensors` bundle immediately loadable by `LangIdProcessor`.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableLangId {
    model: Arc<LangIdModel>,
    dev_texts: Option<Vec<String>>,
    dev_gold_langs: Option<Vec<String>>,
    eval_options: ClassificationEvalOptions,
}

impl TrainableModel for TrainableLangId {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "langid"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        self.model.to_checkpoint()
    }

    fn load_checkpoint(&self, checkpoint: &Checkpoint) -> Result<()> {
        let expected: BTreeSet<String> = self
            .model
            .param_store()
            .named_params()?
            .into_keys()
            .collect();
        let mut filtered = BTreeMap::new();
        for (name, tensor) in &checkpoint.tensors {
            if expected.contains(name) {
                filtered.insert(name.clone(), tensor.clone());
            }
        }
        let _report = self.model.param_store().load_tensors(&filtered, true)?;
        Ok(())
    }
}

impl TrainStep<LangIdBatch> for TrainableLangId {
    fn train_step(
        &self,
        batch: &LangIdBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let loss = self
            .model
            .forward_loss(&batch.char_ids, &batch.target_lang_ids, rng)?;
        Ok(TrainStepOutput::new(loss, batch.target_lang_ids.len()))
    }
}

impl EvalStep<LangIdBatch> for TrainableLangId {
    fn eval_step(&self, batch: &LangIdBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let loss_tensor = self
            .model
            .forward_loss(&batch.char_ids, &batch.target_lang_ids, None)?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.target_lang_ids.len())?;

        if let (Some(dev_texts), Some(dev_gold)) = (&self.dev_texts, &self.dev_gold_langs) {
            let text_refs: Vec<&str> = dev_texts.iter().map(String::as_str).collect();
            let preds = self.model.predict_languages_with_options(
                &text_refs,
                false, // Already preprocessed during dataset construction.
                self.model.config().batch_size.max(1),
                self.model.config().max_seq_length,
            )?;
            let eval_rep =
                evaluate_classification_with_options(dev_gold, &preds, &self.eval_options)?;
            out = out
                .with_metric("accuracy", eval_rep.accuracy)
                .with_metric("macro_f1", eval_rep.macro_f1)
                .with_metric("weighted_f1", eval_rep.weighted_f1);
        }
        Ok(out)
    }
}

/// High-level character-level BiLSTM language identification trainer (`DQ-231`).
#[derive(Debug, Clone)]
pub struct LangIdTrainer {
    config: LangIdTrainerConfig,
}

impl LangIdTrainer {
    /// Creates a validated [`LangIdTrainer`].
    pub fn new(config: LangIdTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &LangIdTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`LangIdModel`] from `(text, lang)` examples.
    pub fn train(
        &self,
        train_examples: Vec<LangIdExample>,
        dev_examples: Option<Vec<LangIdExample>>,
        output_dir: Option<&Path>,
    ) -> Result<(LangIdModel, LangIdTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            None,
            Vec::new(),
        )
    }

    /// Trains or losslessly resumes a [`LangIdModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_examples: Vec<LangIdExample>,
        dev_examples: Option<Vec<LangIdExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(LangIdModel, LangIdTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains a fresh [`LangIdModel`] from layer-2 `Document`s carrying `Document::lang()`.
    pub fn train_documents(
        &self,
        train_docs: &[Document],
        dev_docs: Option<&[Document]>,
        output_dir: Option<&Path>,
    ) -> Result<(LangIdModel, LangIdTrainingReport)> {
        self.train_documents_or_resume(train_docs, dev_docs, output_dir, None)
    }

    /// Trains or resumes a [`LangIdModel`] from layer-2 `Document`s.
    pub fn train_documents_or_resume(
        &self,
        train_docs: &[Document],
        dev_docs: Option<&[Document]>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(LangIdModel, LangIdTrainingReport)> {
        let train_ds = LangIdDataset::from_documents(
            train_docs,
            self.config.clean_text,
            self.config.max_seq_length,
            true,
        )?;
        let dev_examples = match dev_docs {
            Some(d) => Some(
                LangIdDataset::from_documents(
                    d,
                    self.config.clean_text,
                    self.config.max_seq_length,
                    false,
                )?
                .examples,
            ),
            None => None,
        };
        self.train_or_resume_with_callbacks(
            train_ds.examples,
            dev_examples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a [`LangIdModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_examples: Vec<LangIdExample>,
        dev_examples: Option<Vec<LangIdExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(LangIdModel, LangIdTrainingReport)> {
        // DD:DQ-231 — Executes equal-length bucketed LangId training, evaluation, and bundle export.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let train_ds = Arc::new(LangIdDataset::from_examples(
            train_examples,
            self.config.clean_text,
            self.config.max_seq_length,
            true,
        )?);
        let dev_ds = match dev_examples {
            Some(exs) => Some(Arc::new(LangIdDataset::from_examples(
                exs,
                self.config.clean_text,
                self.config.max_seq_length,
                false,
            )?)),
            None => None,
        };

        let LangIdVocabs {
            char_to_idx,
            tag_to_idx,
            class_weights,
        } = build_langid_vocabs(train_ds.examples())?;
        let char_vocab_size = char_to_idx.len();
        let languages: Vec<String> = tag_to_idx.keys().cloned().collect();

        let mut model_cfg = LangIdConfig::new();
        model_cfg.num_layers = self.config.num_layers;
        model_cfg.embedding_dim = self.config.embedding_dim;
        model_cfg.hidden_dim = self.config.hidden_dim;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.clean_text = self.config.clean_text;
        model_cfg.max_seq_length = self.config.max_seq_length;

        let weights_opt = if self.config.use_class_weights {
            Some(class_weights)
        } else {
            None
        };

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = Arc::new(LangIdModel::new_with_weights(
            model_cfg,
            char_to_idx.clone(),
            tag_to_idx.clone(),
            weights_opt,
            device.clone(),
            &mut init_rng,
        )?);

        let batcher = LangIdBatcher::new(char_to_idx, tag_to_idx)?;
        let mut training_cfg = self.config.training.clone();
        training_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if dev_ds.is_none() {
            training_cfg = training_cfg.with_monitor("train_loss", MetricDirection::Minimize);
        }

        let train_loader = LangIdEpochDataLoader {
            dataset: Arc::clone(&train_ds),
            batcher: batcher.clone(),
            batch_size: self.config.batch_size,
            shuffle: true,
            seed: training_cfg.seed,
            device: device.clone(),
        };

        let (dev_loader_owned, dev_texts, dev_gold_langs) = match dev_ds {
            Some(ds) => {
                let texts: Vec<String> = ds.examples().iter().map(|e| e.text.clone()).collect();
                let golds: Vec<String> = ds.examples().iter().map(|e| e.lang.clone()).collect();
                let dl = LangIdEpochDataLoader {
                    dataset: ds,
                    batcher,
                    batch_size: self.config.batch_size,
                    shuffle: false,
                    seed: training_cfg.seed,
                    device: device.clone(),
                };
                (Some(dl), Some(texts), Some(golds))
            }
            None => (None, None, None),
        };

        let eval_options = ClassificationEvalOptions::new()
            .with_merge_hyphen_prefix(self.config.merge_hyphen_prefix);
        let trainable = TrainableLangId {
            model: Arc::clone(&model),
            dev_texts,
            dev_gold_langs,
            eval_options,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;
        let mut engine = build_training_engine(
            training_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;
        let eval_loader_ref: Option<&dyn EpochDataLoader<LangIdBatch>> = dev_loader_owned
            .as_ref()
            .map(|dl| dl as &dyn EpochDataLoader<LangIdBatch>);
        let report = engine.fit_or_resume(
            &trainable,
            optimizer.as_mut(),
            Some(scheduler.as_mut()),
            &train_loader,
            eval_loader_ref,
            resume_from,
        )?;

        let pick = |name: &str| -> Option<f64> {
            if let Some(best_ep) = report.best_epoch
                && let Some(em) = report.history.iter().find(|h| h.epoch == best_ep)
                && let Some(&v) = em.eval_metrics.get(name)
            {
                return Some(v);
            }
            report
                .history
                .last()
                .and_then(|h| h.eval_metrics.get(name).copied())
        };
        let best_accuracy = pick("accuracy");
        let best_macro_f1 = pick("macro_f1");
        let best_weighted_f1 = pick("weighted_f1");
        let best_score = match self.config.dev_metric {
            LangIdDevMetric::Accuracy => best_accuracy,
            LangIdDevMetric::MacroF1 => best_macro_f1,
            LangIdDevMetric::WeightedF1 => best_weighted_f1,
        };
        let best_bundle_dir = output_dir.map(|d| d.join("best"));

        drop(model);
        let final_model = Arc::try_unwrap(trainable.model).map_err(|_| {
            StanzaError::training("internal error: LangIdModel Arc still shared after training")
        })?;

        Ok((
            final_model,
            LangIdTrainingReport {
                training: report,
                dev_metric: self.config.dev_metric,
                best_score,
                best_accuracy,
                best_macro_f1,
                best_weighted_f1,
                languages,
                char_vocab_size,
                use_class_weights: self.config.use_class_weights,
                best_bundle_dir,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_models::langid::LangIdProcessor;
    use stanza_nn::CheckpointLoadOptions;
    use stanza_pipeline::Processor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static LANGID_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = LANGID_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_langid_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_langid_examples() -> Vec<LangIdExample> {
        vec![
            LangIdExample::new("hello world", "en").unwrap(),
            LangIdExample::new("good morning", "en").unwrap(),
            LangIdExample::new("the cat sat", "en").unwrap(),
            LangIdExample::new("bonjour ami", "fr").unwrap(),
            LangIdExample::new("merci beaucoup", "fr").unwrap(),
            LangIdExample::new("le chat dort", "fr").unwrap(),
            LangIdExample::new("你好世界朋友", "zh").unwrap(),
            LangIdExample::new("早上好今天", "zh").unwrap(),
        ]
    }

    fn tiny_langid_config(epochs: usize) -> LangIdTrainerConfig {
        let mut cfg = LangIdTrainerConfig::new();
        cfg.num_layers = 1;
        cfg.embedding_dim = 8;
        cfg.hidden_dim = 8;
        cfg.batch_size = 4;
        cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(23)
            .with_monitor("accuracy", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    }

    #[test]
    fn langid_trainer_types_are_send_and_sync() {
        assert_send_sync::<LangIdDevMetric>();
        assert_send_sync::<LangIdTrainerConfig>();
        assert_send_sync::<LangIdExample>();
        assert_send_sync::<LangIdDataset>();
        assert_send_sync::<LangIdVocabs>();
        assert_send_sync::<LangIdBatch>();
        assert_send_sync::<LangIdBatcher>();
        assert_send_sync::<LangIdTrainer>();
        assert_send_sync::<LangIdTrainingReport>();
    }

    #[test]
    fn langid_train_resume_and_processor_load_with_canonical_codes() {
        let examples = sample_langid_examples();
        let dir_full = temp_dir("full");
        let dir_part = temp_dir("part");

        let trainer = LangIdTrainer::new(tiny_langid_config(5)).unwrap();
        let (_m_full, rep_full) = trainer
            .train(examples.clone(), Some(examples.clone()), Some(&dir_full))
            .unwrap();
        assert_eq!(rep_full.languages, vec!["en", "fr", "zh-hans"]);
        let first_loss = rep_full.training.history[0].train_loss;
        let last_loss = rep_full.training.history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss,
            "expected LangId loss decrease: {first_loss} -> {last_loss}"
        );

        // Interrupt at epoch 2 and resume to epoch 5: exact trajectory parity.
        let trainer_p = LangIdTrainer::new(tiny_langid_config(2)).unwrap();
        let (_m_p, _) = trainer_p
            .train(examples.clone(), Some(examples.clone()), Some(&dir_part))
            .unwrap();
        let snap = dir_part.join("checkpoints").join("epoch_000002");

        let trainer_r = LangIdTrainer::new(tiny_langid_config(5)).unwrap();
        let (_m_r, rep_r) = trainer_r
            .train_or_resume(
                examples.clone(),
                Some(examples),
                Some(&dir_part),
                Some(&snap),
            )
            .unwrap();
        for (a, b) in rep_full.training.history[2..]
            .iter()
            .zip(rep_r.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        // Load best/ directly into LangIdProcessor and annotate a Document.
        let best_dir = rep_full.best_bundle_dir.as_ref().unwrap();
        let loaded = LangIdModel::load(
            best_dir,
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
        )
        .unwrap();
        let proc = LangIdProcessor::new(Arc::new(loaded));
        let mut doc = Document::with_text(Vec::new(), "hello world");
        proc.process(&mut doc).unwrap();
        assert!(doc.lang().is_some());

        let _ = std::fs::remove_dir_all(&dir_full);
        let _ = std::fs::remove_dir_all(&dir_part);
    }

    #[test]
    fn langid_rejects_fewer_than_two_languages_and_empty_corpus_with_e511() {
        let single_lang = vec![
            LangIdExample::new("hello", "en").unwrap(),
            LangIdExample::new("world", "en").unwrap(),
        ];
        assert_eq!(
            LangIdDataset::from_examples(single_lang, false, None, true)
                .unwrap_err()
                .code(),
            "E511"
        );
        assert_eq!(
            LangIdDataset::from_examples(Vec::new(), false, None, true)
                .unwrap_err()
                .code(),
            "E511"
        );
    }
}
