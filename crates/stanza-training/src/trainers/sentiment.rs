//! Sentence sentiment and text classification trainer (`SentimentTrainer`, CNN & Constituency paths).
//!
//! Aligns with `stanza/models/classifier.py`, `stanza/models/classifiers/{data,trainer,cnn_classifier,constituency_classifier}.py`,
//! and layer-6 `SentimentModel` (`DQ-153`, `DQ-163`, `DQ-230`):
//! - **CNN path (`ClassifierModelType::Cnn`)**: trains over token sequences or layer-2 `Document`s
//!   with frozen `Pretrain`, optional `extra_wordvec_method` (`None`/`Sum`/`Concat`), optional
//!   `bilstm`, `maxpool_width`, optional frozen forward/backward `CharLm`, and optional local HF
//!   `ContextualEmbedder` (wrapped via `FrozenEvalEmbedder` when frozen, or PEFT `'bert_lora'`
//!   via auxiliary `ParamStore` and differential learning rate `lr * bert_learning_rate`).
//! - **Constituency path (`ClassifierModelType::Constituency`)**: trains over Penn Treebank
//!   `Tree`s or `Document`s carrying `Sentence::constituency()` + `Sentence::sentiment()` using
//!   `TreeEmbedding` over a pretrained `ConstituencyModel`. When `constituency_backprop == true`,
//!   binds `tree_embedding.parser().param_store()` as the auxiliary `ParamStore` in
//!   `TrainingEngine::fit_or_resume_with_aux` for joint differential-LR fine-tuning.
//! - Supports `SentimentLossKind` (`CrossEntropy`, `WeightedCrossEntropy`, `LogWeightedCrossEntropy`),
//!   evaluates validation sets via `eval::tasks::evaluate_classification` (`WeightedF1`, `Accuracy`,
//!   `MacroF1`), preserves `use_elmo == true` rejection (`E406`), and atomically persists `best/`
//!   bundles immediately loadable by `SentimentProcessor`.

// DD:DQ-230 — Implements SentimentTrainer supporting CNN and TreeEmbedding Constituency paths, weighted CE, LoRA/parser aux training, and SentimentProcessor bundle export.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::{Document, Tree};
use stanza_infra::{Result, StanzaError};
use stanza_models::bridge::load_transformer_embedder;
use stanza_models::constituency::ConstituencyModel;
use stanza_models::sentiment::{
    ClassifierModelType, ConvFilterSpec, ExtraVectorsMode, SentimentConfig, SentimentModel,
    WordVecType,
};
use stanza_nn::charlm::CharLm;
use stanza_nn::device::ComputeDevice;
use stanza_nn::optim::GradClip;
use stanza_nn::params::ParamStore;
use stanza_nn::pretrain::Pretrain;
use stanza_nn::tensor::{DeterministicRng, ExecutionMode, Tensor};
use stanza_nn::transformer::{ContextualEmbedder, LoraConfig};
use stanza_nn::weights::{Checkpoint, CheckpointFormat, CheckpointMetadata, CheckpointValue};

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::evaluate_classification;
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lora_contextual_embedder, build_lr_scheduler,
    build_optimizer, build_training_engine, export_lora_checkpoint, resolve_compute_device,
    wrap_frozen_contextual_embedder,
};

const DEFAULT_SENTIMENT_LR: f64 = 1e-3;
const DEFAULT_SENTIMENT_BERT_LR_MULT: f64 = 0.01;
const DEFAULT_SENTIMENT_CONSTITUENCY_LR_MULT: f64 = 0.1;
const DEFAULT_SENTIMENT_BATCH_SIZE: usize = 50;
const DEFAULT_SENTIMENT_GRAD_CLIP: f64 = 5.0;

/// Loss function variant for [`SentimentTrainer`] (`classifier.py::Loss`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SentimentLossKind {
    /// Standard unweighted cross-entropy loss (`Loss.CROSS`, default).
    #[default]
    CrossEntropy,
    /// Inverse class-frequency weighted cross-entropy (`Loss.WEIGHTED_CROSS`).
    WeightedCrossEntropy,
    /// Log-dampened inverse class-frequency weighted cross-entropy (`Loss.LOG_CROSS`).
    LogWeightedCrossEntropy,
}

/// Primary validation metric monitored by [`SentimentTrainer`] (`DQ-230`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SentimentDevMetric {
    /// Support-weighted F1 across classes (`DevScoring.WEIGHTED_F1`, default).
    #[default]
    WeightedF1,
    /// Exact classification accuracy (`DevScoring.ACCURACY`).
    Accuracy,
    /// Unweighted macro-averaged F1 across classes.
    MacroF1,
}

impl SentimentDevMetric {
    /// Returns the metric key recorded in `TrainingEngine` history.
    pub const fn as_metric_name(self) -> &'static str {
        match self {
            Self::WeightedF1 => "weighted_f1",
            Self::Accuracy => "accuracy",
            Self::MacroF1 => "macro_f1",
        }
    }
}

/// Configuration for [`SentimentTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SentimentTrainerConfig {
    /// Classifier architecture family (`Cnn` default, or `Constituency`).
    pub model_type: ClassifierModelType,
    /// Convolutional filter specifications for the CNN path.
    pub filter_sizes: Vec<ConvFilterSpec>,
    /// Output channel count per filter for the CNN path.
    pub filter_channels: Vec<usize>,
    /// Intermediate fully connected layer widths prior to the output projection.
    pub fc_shapes: Vec<usize>,
    /// Dropout probability in `[0.0, 1.0)` (upstream default `0.5`).
    pub dropout: f64,
    /// Pretrained vector preprocessing variant (`WordVecType::Word2Vec` default).
    pub wordvec_type: WordVecType,
    /// Extra trainable word-vector combination mode (`None`, `Sum`, `Concat`).
    pub extra_wordvec_method: ExtraVectorsMode,
    /// Extra trainable word-vector dimension (`0` inherits `pretrain.emb_dim()` when enabled).
    pub extra_wordvec_dim: usize,
    /// Optional L2 max-norm constraint for `extra_embedding` rows.
    pub extra_wordvec_max_norm: Option<f64>,
    /// Whether characters are lowercased for `CharLm`.
    pub char_lowercase: bool,
    /// Optional projection dimension applied to `CharLm` outputs.
    pub charlm_projection: Option<usize>,
    /// Legacy ELMo flag (always rejected with `E406` when `true`, `DQ-153`).
    pub use_elmo: bool,
    /// Whether a BiLSTM precedes the convolutional filters on the CNN path.
    pub bilstm: bool,
    /// BiLSTM hidden dimension per direction (upstream default `300`).
    pub bilstm_hidden_dim: usize,
    /// Channel-axis 2-D max-pooling width (upstream default `1`).
    pub maxpool_width: usize,
    /// Whether `ModelType::Constituency` backpropagates gradients into the embedded parser.
    pub constituency_backprop: bool,
    /// Whether `TreeEmbedding` applies learned `query`/`key`/`value` node attention.
    pub constituency_node_attn: bool,
    /// Whether `TreeEmbedding` reads top constituent stack output rather than `constituents[-2]`.
    pub constituency_top_layer: bool,
    /// Whether `TreeEmbedding` constructs keys across all word positions.
    pub constituency_all_words: bool,
    /// Learning-rate multiplier applied to embedded parser parameters when `constituency_backprop == true`.
    pub constituency_learning_rate: f64,
    /// Loss function variant (`CrossEntropy`, `WeightedCrossEntropy`, `LogWeightedCrossEntropy`).
    pub loss_kind: SentimentLossKind,
    /// Primary validation metric monitored for best-checkpoint selection.
    pub dev_metric: SentimentDevMetric,
    /// Optional local Hugging Face transformer directory (`config.json`, `tokenizer.json`, weights).
    pub bert_model_dir: Option<PathBuf>,
    /// Optional number of trailing transformer layers mixed by `LayerMix`.
    pub bert_hidden_layers: Option<usize>,
    /// Optional PEFT/LoRA adapter configuration enabling `'bert_lora'` fine-tuning (CNN path).
    pub lora: Option<LoraConfig>,
    /// Learning-rate multiplier applied to LoRA parameters (`lr * bert_learning_rate`, default `0.01`).
    pub bert_learning_rate: f64,
    /// Examples per minibatch (upstream default `50`).
    pub batch_size: usize,
    /// Optimizer configuration for primary classifier weights.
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

impl Default for SentimentTrainerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SentimentTrainerConfig {
    /// Creates a [`SentimentTrainerConfig`] preconfigured for [`ClassifierModelType::Cnn`].
    pub fn new() -> Self {
        let base = SentimentConfig::new(2);
        let dev_metric = SentimentDevMetric::WeightedF1;
        let training = TrainingConfig::default()
            .with_monitor(dev_metric.as_metric_name(), MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_SENTIMENT_GRAD_CLIP)));
        Self {
            model_type: ClassifierModelType::Cnn,
            filter_sizes: base.filter_sizes,
            filter_channels: base.filter_channels,
            fc_shapes: base.fc_shapes,
            dropout: base.dropout,
            wordvec_type: base.wordvec_type,
            extra_wordvec_method: base.extra_wordvec_method,
            extra_wordvec_dim: base.extra_wordvec_dim,
            extra_wordvec_max_norm: base.extra_wordvec_max_norm,
            char_lowercase: base.char_lowercase,
            charlm_projection: base.charlm_projection,
            use_elmo: false,
            bilstm: base.bilstm,
            bilstm_hidden_dim: base.bilstm_hidden_dim,
            maxpool_width: base.maxpool_width,
            constituency_backprop: false,
            constituency_node_attn: false,
            constituency_top_layer: false,
            constituency_all_words: false,
            constituency_learning_rate: DEFAULT_SENTIMENT_CONSTITUENCY_LR_MULT,
            loss_kind: SentimentLossKind::CrossEntropy,
            dev_metric,
            bert_model_dir: None,
            bert_hidden_layers: None,
            lora: None,
            bert_learning_rate: DEFAULT_SENTIMENT_BERT_LR_MULT,
            batch_size: DEFAULT_SENTIMENT_BATCH_SIZE,
            optimizer: OptimizerConfig::new("adam", DEFAULT_SENTIMENT_LR),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::KeepLastN { keep_last: 2 },
            device: "cpu".to_string(),
        }
    }

    /// Creates a [`SentimentTrainerConfig`] preconfigured for [`ClassifierModelType::Constituency`].
    pub fn new_constituency() -> Self {
        let mut cfg = Self::new();
        cfg.model_type = ClassifierModelType::Constituency;
        cfg
    }

    /// Overrides the loss function variant.
    pub const fn with_loss_kind(mut self, loss_kind: SentimentLossKind) -> Self {
        self.loss_kind = loss_kind;
        self
    }

    /// Overrides the monitored validation metric and synchronizes `training.monitor_metric`.
    pub fn with_dev_metric(mut self, metric: SentimentDevMetric) -> Self {
        self.dev_metric = metric;
        self.training = self
            .training
            .with_monitor(metric.as_metric_name(), MetricDirection::Maximize);
        self
    }

    /// Overrides the local Hugging Face transformer directory and optional layer-mix depth.
    pub fn with_bert_model_dir(
        mut self,
        dir: impl Into<PathBuf>,
        hidden_layers: Option<usize>,
    ) -> Self {
        self.bert_model_dir = Some(dir.into());
        self.bert_hidden_layers = hidden_layers;
        self
    }

    /// Enables PEFT/LoRA fine-tuning on the CNN path with differential LR multiplier `bert_lr_mult`.
    pub fn with_lora(mut self, lora: LoraConfig, bert_lr_mult: f64) -> Self {
        self.lora = Some(lora);
        self.bert_learning_rate = bert_lr_mult;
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

    /// Validates all sentiment trainer configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Model`] (`E406`) when `use_elmo == true` (`DQ-153`), and
    /// [`StanzaError::Training`] (`E510`) on invalid hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.use_elmo {
            return Err(StanzaError::model(
                "sentiment",
                "use_elmo=true requires external ELMo runtime and is unsupported",
            ));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::training(format!(
                "SentimentTrainerConfig.dropout must be finite and in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if self.batch_size == 0 {
            return Err(StanzaError::training(
                "SentimentTrainerConfig.batch_size must be positive",
            ));
        }
        if self.model_type == ClassifierModelType::Cnn {
            if self.filter_sizes.is_empty() || self.filter_sizes.len() != self.filter_channels.len()
            {
                return Err(StanzaError::training(
                    "SentimentTrainerConfig filter_sizes and filter_channels must be non-empty and equal length",
                ));
            }
            if self.maxpool_width == 0 {
                return Err(StanzaError::training(
                    "SentimentTrainerConfig.maxpool_width must be positive",
                ));
            }
            if self.bilstm && self.bilstm_hidden_dim == 0 {
                return Err(StanzaError::training(
                    "SentimentTrainerConfig.bilstm_hidden_dim must be positive when bilstm is enabled",
                ));
            }
            if let Some(ref lora) = self.lora {
                if self.bert_model_dir.is_none() {
                    return Err(StanzaError::training(
                        "SentimentTrainerConfig.lora requires bert_model_dir to be set",
                    ));
                }
                lora.validate()?;
                if !self.bert_learning_rate.is_finite() || self.bert_learning_rate <= 0.0 {
                    return Err(StanzaError::training(format!(
                        "SentimentTrainerConfig.bert_learning_rate must be positive and finite, got {}",
                        self.bert_learning_rate
                    )));
                }
            }
        } else if self.constituency_backprop
            && (!self.constituency_learning_rate.is_finite()
                || self.constituency_learning_rate <= 0.0)
        {
            return Err(StanzaError::training(format!(
                "SentimentTrainerConfig.constituency_learning_rate must be positive and finite, got {}",
                self.constituency_learning_rate
            )));
        }
        let _opt = build_optimizer(&self.optimizer)?;
        let _sched = build_lr_scheduler(self.optimizer.lr, &self.lr_schedule)?;
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

// DD:DQ-263 — Marks SentimentExample #[non_exhaustive] while keeping SentimentExample::new as constructor.
/// One tokenized text classification example for the CNN path (`DQ-230`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SentimentExample {
    /// Surface tokens in sentence order.
    pub tokens: Vec<String>,
    /// Target class label string (for example `"0"`, `"1"`, `"2"`).
    pub label: String,
}

impl SentimentExample {
    /// Constructs a validated [`SentimentExample`].
    pub fn new(tokens: Vec<String>, label: impl Into<String>) -> Result<Self> {
        let label = label.into();
        if tokens.is_empty() {
            return Err(StanzaError::dataset(
                "SentimentExample requires at least one token",
            ));
        }
        if label.trim().is_empty() {
            return Err(StanzaError::dataset(
                "SentimentExample requires a non-empty class label",
            ));
        }
        Ok(Self { tokens, label })
    }
}

// DD:DQ-263 — Marks ConstituencySentimentExample #[non_exhaustive] while keeping ::new as constructor.
/// One constituency parse-tree classification example for `ModelType::Constituency` (`DQ-230`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConstituencySentimentExample {
    /// Gold or parsed constituency [`Tree`].
    pub tree: Tree,
    /// Target class label string (for example `"0"`, `"1"`, `"2"`).
    pub label: String,
}

impl ConstituencySentimentExample {
    /// Constructs a validated [`ConstituencySentimentExample`].
    pub fn new(tree: Tree, label: impl Into<String>) -> Result<Self> {
        let label = label.into();
        if tree.num_leaves() == 0 {
            return Err(StanzaError::dataset(
                "ConstituencySentimentExample requires a tree with at least one leaf",
            ));
        }
        if label.trim().is_empty() {
            return Err(StanzaError::dataset(
                "ConstituencySentimentExample requires a non-empty class label",
            ));
        }
        Ok(Self { tree, label })
    }
}

/// Dataset of tokenized examples for the CNN sentiment path (`DQ-230`).
#[derive(Debug, Clone)]
pub struct SentimentDataset {
    examples: Vec<SentimentExample>,
}

impl SentimentDataset {
    /// Constructs a validated [`SentimentDataset`] from explicit [`SentimentExample`] items.
    pub fn from_examples(examples: Vec<SentimentExample>) -> Result<Self> {
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "SentimentDataset requires at least one example",
            ));
        }
        let mut validated = Vec::with_capacity(examples.len());
        for ex in examples {
            validated.push(SentimentExample::new(ex.tokens, ex.label)?);
        }
        Ok(Self {
            examples: validated,
        })
    }

    /// Extracts a [`SentimentDataset`] from a layer-2 [`Document`] (`Sentence::tokens()` +
    /// `Sentence::sentiment()`).
    pub fn from_document(doc: &Document) -> Result<Self> {
        let mut examples = Vec::new();
        for (sent_idx, sent) in doc.sentences().iter().enumerate() {
            let tokens: Vec<String> = sent.tokens().iter().map(|t| t.text().to_string()).collect();
            if tokens.is_empty() {
                continue;
            }
            let Some(sentiment) = sent.sentiment()? else {
                return Err(StanzaError::dataset(format!(
                    "sentiment document sentence {sent_idx} is missing a sentiment label"
                )));
            };
            examples.push(SentimentExample::new(tokens, sentiment.to_string())?);
        }
        Self::from_examples(examples)
    }

    /// Returns the stored examples.
    pub fn examples(&self) -> &[SentimentExample] {
        &self.examples
    }
}

impl Dataset<SentimentExample> for SentimentDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<SentimentExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "SentimentDataset index {index} out of bounds for length {}",
                self.examples.len()
            ))
        })
    }
}

/// Dataset of constituency parse-tree examples for `ModelType::Constituency` (`DQ-230`).
#[derive(Debug, Clone)]
pub struct ConstituencySentimentDataset {
    examples: Vec<ConstituencySentimentExample>,
}

impl ConstituencySentimentDataset {
    /// Constructs a validated [`ConstituencySentimentDataset`] from explicit examples.
    pub fn from_examples(examples: Vec<ConstituencySentimentExample>) -> Result<Self> {
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "ConstituencySentimentDataset requires at least one example",
            ));
        }
        let mut validated = Vec::with_capacity(examples.len());
        for ex in examples {
            validated.push(ConstituencySentimentExample::new(ex.tree, ex.label)?);
        }
        Ok(Self {
            examples: validated,
        })
    }

    /// Extracts a [`ConstituencySentimentDataset`] from a layer-2 [`Document`] carrying both
    /// `Sentence::constituency()` and `Sentence::sentiment()`.
    pub fn from_document(doc: &Document) -> Result<Self> {
        let mut examples = Vec::new();
        for (sent_idx, sent) in doc.sentences().iter().enumerate() {
            if sent.tokens().is_empty() && sent.constituency().is_none() {
                continue;
            }
            let Some(tree) = sent.constituency() else {
                return Err(StanzaError::dataset(format!(
                    "constituency sentiment document sentence {sent_idx} is missing a constituency tree"
                )));
            };
            let Some(sentiment) = sent.sentiment()? else {
                return Err(StanzaError::dataset(format!(
                    "constituency sentiment document sentence {sent_idx} is missing a sentiment label"
                )));
            };
            examples.push(ConstituencySentimentExample::new(
                tree.clone(),
                sentiment.to_string(),
            )?);
        }
        Self::from_examples(examples)
    }

    /// Returns the stored tree examples.
    pub fn examples(&self) -> &[ConstituencySentimentExample] {
        &self.examples
    }
}

impl Dataset<ConstituencySentimentExample> for ConstituencySentimentDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<ConstituencySentimentExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "ConstituencySentimentDataset index {index} out of bounds for length {}",
                self.examples.len()
            ))
        })
    }
}

/// Collated CNN minibatch consumed by [`SentimentModel::forward`].
#[derive(Debug, Clone)]
pub struct SentimentBatch {
    sentences: Vec<Vec<String>>,
    label_ids: Vec<usize>,
}

/// Collates [`SentimentExample`] items into a [`SentimentBatch`].
#[derive(Debug, Clone)]
pub struct SentimentBatcher {
    label_to_idx: BTreeMap<String, usize>,
}

impl SentimentBatcher {
    /// Creates a [`SentimentBatcher`] from an ordered label vocabulary.
    pub fn new(labels: &[String]) -> Self {
        let label_to_idx = labels
            .iter()
            .enumerate()
            .map(|(i, l)| (l.clone(), i))
            .collect();
        Self { label_to_idx }
    }
}

impl Batcher<SentimentExample, SentimentBatch> for SentimentBatcher {
    fn batch(
        &self,
        items: Vec<SentimentExample>,
        _device: &ComputeDevice,
    ) -> Result<SentimentBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset(
                "SentimentBatcher received empty batch",
            ));
        }
        let mut sentences = Vec::with_capacity(items.len());
        let mut label_ids = Vec::with_capacity(items.len());
        for ex in items {
            let &idx = self.label_to_idx.get(&ex.label).ok_or_else(|| {
                StanzaError::dataset(format!(
                    "sentiment label '{}' is absent from training label set",
                    ex.label
                ))
            })?;
            sentences.push(ex.tokens);
            label_ids.push(idx);
        }
        Ok(SentimentBatch {
            sentences,
            label_ids,
        })
    }
}

/// Collated constituency minibatch consumed by [`SentimentModel::forward_trees`].
#[derive(Debug, Clone)]
pub struct ConstituencySentimentBatch {
    trees: Vec<Tree>,
    label_ids: Vec<usize>,
}

/// Collates [`ConstituencySentimentExample`] items into a [`ConstituencySentimentBatch`].
#[derive(Debug, Clone)]
pub struct ConstituencySentimentBatcher {
    label_to_idx: BTreeMap<String, usize>,
}

impl ConstituencySentimentBatcher {
    /// Creates a [`ConstituencySentimentBatcher`] from an ordered label vocabulary.
    pub fn new(labels: &[String]) -> Self {
        let label_to_idx = labels
            .iter()
            .enumerate()
            .map(|(i, l)| (l.clone(), i))
            .collect();
        Self { label_to_idx }
    }
}

impl Batcher<ConstituencySentimentExample, ConstituencySentimentBatch>
    for ConstituencySentimentBatcher
{
    fn batch(
        &self,
        items: Vec<ConstituencySentimentExample>,
        _device: &ComputeDevice,
    ) -> Result<ConstituencySentimentBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset(
                "ConstituencySentimentBatcher received empty batch",
            ));
        }
        let mut trees = Vec::with_capacity(items.len());
        let mut label_ids = Vec::with_capacity(items.len());
        for ex in items {
            let &idx = self.label_to_idx.get(&ex.label).ok_or_else(|| {
                StanzaError::dataset(format!(
                    "constituency sentiment label '{}' is absent from training label set",
                    ex.label
                ))
            })?;
            trees.push(ex.tree);
            label_ids.push(idx);
        }
        Ok(ConstituencySentimentBatch { trees, label_ids })
    }
}

/// Strongly typed report returned by [`SentimentTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SentimentTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Monitored validation metric.
    pub dev_metric: SentimentDevMetric,
    /// Best primary validation score observed, if validation ran.
    pub best_score: Option<f64>,
    /// Validation accuracy at best epoch, if validation ran.
    pub best_accuracy: Option<f64>,
    /// Validation macro F1 at best epoch, if validation ran.
    pub best_macro_f1: Option<f64>,
    /// Validation weighted F1 at best epoch, if validation ran.
    pub best_weighted_f1: Option<f64>,
    /// Ordered class label strings persisted in the model bundle.
    pub labels: Vec<String>,
    /// Whether `'bert_lora'` PEFT fine-tuning was active.
    pub lora_enabled: bool,
    /// Whether `TreeEmbedding` parser backpropagation was active.
    pub constituency_backprop: bool,
    /// Path to persisted `best/` canonical `safetensors` bundle immediately loadable by `SentimentProcessor`.
    pub best_bundle_dir: Option<PathBuf>,
}

fn build_sorted_labels<'a>(labels: impl IntoIterator<Item = &'a str>) -> Result<Vec<String>> {
    let set: BTreeSet<String> = labels.into_iter().map(str::to_string).collect();
    if set.len() < 2 {
        return Err(StanzaError::dataset(format!(
            "SentimentTrainer requires at least 2 distinct class labels, found {}",
            set.len()
        )));
    }
    Ok(set.into_iter().collect())
}

fn compute_class_weights<'a>(
    labels: &[String],
    example_labels: impl IntoIterator<Item = &'a str>,
    loss_kind: SentimentLossKind,
) -> Option<Vec<f32>> {
    if loss_kind == SentimentLossKind::CrossEntropy {
        return None;
    }
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for l in example_labels {
        *counts.entry(l).or_insert(0) += 1;
    }
    let max_count = counts.values().copied().max().unwrap_or(1).max(1) as f64;
    let weights: Vec<f32> = labels
        .iter()
        .map(|l| {
            let c = counts.get(l.as_str()).copied().unwrap_or(0);
            if c == 0 {
                0.0f32
            } else {
                match loss_kind {
                    SentimentLossKind::CrossEntropy => 1.0f32,
                    SentimentLossKind::WeightedCrossEntropy => (max_count / c as f64) as f32,
                    SentimentLossKind::LogWeightedCrossEntropy => {
                        let raw = 1.0 / (c as f64 + 1.0).ln();
                        let ref_val = 1.0 / (max_count + 1.0).ln();
                        (raw / ref_val) as f32
                    }
                }
            }
        })
        .collect();
    Some(weights)
}

fn compute_weighted_cross_entropy(
    logits: &Tensor,
    targets: &[usize],
    class_weights: &[f32],
    device: &ComputeDevice,
) -> Result<Tensor> {
    let bsz = logits.dims()[0];
    let num_classes = logits.dims()[1];
    if targets.len() != bsz {
        return Err(StanzaError::training(format!(
            "target count ({}) does not match batch size ({bsz})",
            targets.len()
        )));
    }
    let log_probs = logits.log_softmax(1)?;
    let mut cls_ids = Vec::with_capacity(bsz);
    let mut sample_weights = Vec::with_capacity(bsz);
    let mut weight_sum = 0.0f64;
    for &t in targets {
        if t >= num_classes {
            return Err(StanzaError::training(format!(
                "target class index {t} out of bounds for {num_classes} classes"
            )));
        }
        let w = class_weights.get(t).copied().unwrap_or(1.0);
        cls_ids.push(t as u32);
        sample_weights.push(w);
        weight_sum += f64::from(w);
    }
    if bsz == 0 || weight_sum <= 0.0 {
        return Tensor::scalar_f32(0.0, device);
    }
    let cls_t = Tensor::from_slice_u32(&cls_ids, [bsz, 1], device)?;
    let w_t = Tensor::from_slice_f32(&sample_weights, [bsz, 1], device)?;
    let gathered = log_probs.gather(&cls_t, 1)?;
    let weighted = gathered.neg()?.mul(&w_t)?.sum_all()?;
    weighted.affine(1.0 / weight_sum, 0.0)
}

struct TrainableCnnSentiment {
    model: Arc<SentimentModel>,
    device: ComputeDevice,
    class_weights: Option<Vec<f32>>,
    lora_store: Option<ParamStore>,
    lora_config: Option<LoraConfig>,
    bert_model_meta: Option<String>,
    dev_sentences: Option<Vec<Vec<String>>>,
    dev_gold_labels: Option<Vec<String>>,
}

impl TrainableModel for TrainableCnnSentiment {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "sentiment"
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

impl TrainStep<SentimentBatch> for TrainableCnnSentiment {
    fn train_step(
        &self,
        batch: &SentimentBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut fallback = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback,
        };
        let loss = if let Some(ref weights) = self.class_weights {
            let logits =
                self.model
                    .forward(&batch.sentences, ExecutionMode::Train, Some(step_rng))?;
            compute_weighted_cross_entropy(&logits, &batch.label_ids, weights, &self.device)?
        } else {
            self.model
                .forward_loss(&batch.sentences, &batch.label_ids, step_rng)?
        };
        Ok(TrainStepOutput::new(loss, batch.sentences.len()))
    }
}

impl EvalStep<SentimentBatch> for TrainableCnnSentiment {
    fn eval_step(&self, batch: &SentimentBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = if let Some(ref weights) = self.class_weights {
            let logits =
                self.model
                    .forward(&batch.sentences, ExecutionMode::Eval, Some(&mut eval_rng))?;
            compute_weighted_cross_entropy(&logits, &batch.label_ids, weights, &self.device)?
        } else {
            self.model
                .forward_loss(&batch.sentences, &batch.label_ids, &mut eval_rng)?
        };
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.sentences.len())?;

        if let (Some(dev_sents), Some(dev_gold)) = (&self.dev_sentences, &self.dev_gold_labels) {
            let preds = self.model.predict_labels(dev_sents)?;
            let eval_rep = evaluate_classification(dev_gold, &preds)?;
            out = out
                .with_metric("accuracy", eval_rep.accuracy)
                .with_metric("macro_f1", eval_rep.macro_f1)
                .with_metric("weighted_f1", eval_rep.weighted_f1);
        }
        Ok(out)
    }
}

struct TrainableConstituencySentiment {
    model: Arc<SentimentModel>,
    device: ComputeDevice,
    class_weights: Option<Vec<f32>>,
    backprop_parser: bool,
    dev_trees: Option<Vec<Tree>>,
    dev_gold_labels: Option<Vec<String>>,
}

impl TrainableModel for TrainableConstituencySentiment {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "sentiment"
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

    fn aux_param_store(&self) -> Option<&ParamStore> {
        if !self.backprop_parser {
            return None;
        }
        self.model
            .tree_embedding()
            .map(|te| te.parser().param_store())
    }

    fn aux_best_filename(&self) -> &'static str {
        "tree_embedding_parser.safetensors"
    }

    fn export_aux_checkpoint(&self) -> Result<Option<Checkpoint>> {
        let Some(store) = self.aux_param_store() else {
            return Ok(None);
        };
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsFile)
            .with_metadata(CheckpointMetadata::new().with_model_kind("constituency_parser_aux"));
        for (name, tensor) in store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        Ok(Some(ckpt))
    }
}

impl TrainStep<ConstituencySentimentBatch> for TrainableConstituencySentiment {
    fn train_step(
        &self,
        batch: &ConstituencySentimentBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut fallback = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback,
        };
        let loss = if let Some(ref weights) = self.class_weights {
            let logits =
                self.model
                    .forward_trees(&batch.trees, ExecutionMode::Train, Some(step_rng))?;
            compute_weighted_cross_entropy(&logits, &batch.label_ids, weights, &self.device)?
        } else {
            self.model
                .forward_loss_trees(&batch.trees, &batch.label_ids, step_rng)?
        };
        Ok(TrainStepOutput::new(loss, batch.trees.len()))
    }
}

impl EvalStep<ConstituencySentimentBatch> for TrainableConstituencySentiment {
    fn eval_step(
        &self,
        batch: &ConstituencySentimentBatch,
        _mode: ExecutionMode,
    ) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = if let Some(ref weights) = self.class_weights {
            let logits =
                self.model
                    .forward_trees(&batch.trees, ExecutionMode::Eval, Some(&mut eval_rng))?;
            compute_weighted_cross_entropy(&logits, &batch.label_ids, weights, &self.device)?
        } else {
            self.model
                .forward_loss_trees(&batch.trees, &batch.label_ids, &mut eval_rng)?
        };
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.trees.len())?;

        if let (Some(dev_trees), Some(dev_gold)) = (&self.dev_trees, &self.dev_gold_labels) {
            let preds = self.model.predict_labels_from_trees(dev_trees)?;
            let eval_rep = evaluate_classification(dev_gold, &preds)?;
            out = out
                .with_metric("accuracy", eval_rep.accuracy)
                .with_metric("macro_f1", eval_rep.macro_f1)
                .with_metric("weighted_f1", eval_rep.weighted_f1);
        }
        Ok(out)
    }
}

/// High-level sentence sentiment and text classification trainer supporting both CNN and
/// `TreeEmbedding`-backed Constituency paths (`DQ-230`).
#[derive(Clone)]
pub struct SentimentTrainer {
    config: SentimentTrainerConfig,
    pretrain: Option<Arc<Pretrain>>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    contextual_embedder: Option<Arc<dyn ContextualEmbedder>>,
    constituency_parser: Option<Arc<ConstituencyModel>>,
}

impl std::fmt::Debug for SentimentTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SentimentTrainer")
            .field("config", &self.config)
            .field("has_pretrain", &self.pretrain.is_some())
            .field("has_forward_charlm", &self.forward_charlm.is_some())
            .field("has_backward_charlm", &self.backward_charlm.is_some())
            .field(
                "has_contextual_embedder",
                &self.contextual_embedder.is_some(),
            )
            .field(
                "has_constituency_parser",
                &self.constituency_parser.is_some(),
            )
            .finish()
    }
}

impl SentimentTrainer {
    /// Creates a validated [`SentimentTrainer`].
    pub fn new(config: SentimentTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pretrain: None,
            forward_charlm: None,
            backward_charlm: None,
            contextual_embedder: None,
            constituency_parser: None,
        })
    }

    /// Attaches the frozen static [`Pretrain`] required for the CNN path.
    pub fn with_pretrain(mut self, pretrain: Arc<Pretrain>) -> Self {
        self.pretrain = Some(pretrain);
        self
    }

    /// Attaches optional frozen forward and backward [`CharLm`] models (CNN path).
    pub fn with_charlms(mut self, forward: Arc<CharLm>, backward: Arc<CharLm>) -> Self {
        self.forward_charlm = Some(forward);
        self.backward_charlm = Some(backward);
        self
    }

    /// Attaches a pre-loaded frozen [`ContextualEmbedder`] (CNN path when `lora` is `None`).
    pub fn with_contextual_embedder(mut self, embedder: Arc<dyn ContextualEmbedder>) -> Self {
        self.contextual_embedder = Some(embedder);
        self
    }

    /// Attaches the pretrained [`ConstituencyModel`] required for `ClassifierModelType::Constituency`.
    pub fn with_constituency_parser(mut self, parser: Arc<ConstituencyModel>) -> Self {
        self.constituency_parser = Some(parser);
        self
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &SentimentTrainerConfig {
        &self.config
    }

    /// Trains a CNN [`SentimentModel`] from tokenized [`SentimentExample`] items.
    pub fn train_cnn(
        &self,
        train_examples: Vec<SentimentExample>,
        dev_examples: Option<Vec<SentimentExample>>,
        output_dir: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        self.train_cnn_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            None,
            Vec::new(),
        )
    }

    /// Trains or losslessly resumes a CNN [`SentimentModel`] from `resume_from`.
    pub fn train_cnn_or_resume(
        &self,
        train_examples: Vec<SentimentExample>,
        dev_examples: Option<Vec<SentimentExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        self.train_cnn_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains a CNN [`SentimentModel`] from layer-2 `Document`s carrying `Sentence::sentiment()`.
    pub fn train_documents(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        self.train_documents_or_resume(train_doc, dev_doc, output_dir, None)
    }

    /// Trains or resumes a CNN [`SentimentModel`] from layer-2 `Document`s.
    pub fn train_documents_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        let train_ds = SentimentDataset::from_document(train_doc)?;
        let dev_examples = match dev_doc {
            Some(d) => Some(SentimentDataset::from_document(d)?.examples),
            None => None,
        };
        self.train_cnn_or_resume_with_callbacks(
            train_ds.examples,
            dev_examples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a CNN [`SentimentModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_cnn_or_resume_with_callbacks(
        &self,
        train_examples: Vec<SentimentExample>,
        dev_examples: Option<Vec<SentimentExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        // DD:DQ-230 — Executes CNN sentiment training with optional extra vectors, CharLm, LoRA, and class-weighted CE.
        self.config.validate()?;
        if self.config.model_type != ClassifierModelType::Cnn {
            return Err(StanzaError::training(
                "train_cnn requires SentimentTrainerConfig.model_type == ClassifierModelType::Cnn",
            ));
        }
        let Some(ref pretrain) = self.pretrain else {
            return Err(StanzaError::training(
                "CNN SentimentTrainer requires a frozen Pretrain attached via with_pretrain(...)",
            ));
        };
        let device = resolve_compute_device(&self.config.device)?;

        let train_ds = SentimentDataset::from_examples(train_examples)?;
        let dev_ds = match dev_examples {
            Some(exs) => Some(SentimentDataset::from_examples(exs)?),
            None => None,
        };

        let labels = build_sorted_labels(train_ds.examples().iter().map(|e| e.label.as_str()))?;
        let class_weights = compute_class_weights(
            &labels,
            train_ds.examples().iter().map(|e| e.label.as_str()),
            self.config.loss_kind,
        );

        let extra_vocab = match self.config.extra_wordvec_method {
            ExtraVectorsMode::None => None,
            ExtraVectorsMode::Sum | ExtraVectorsMode::Concat => {
                let mut words = BTreeSet::new();
                for ex in train_ds.examples() {
                    for tok in &ex.tokens {
                        words.insert(tok.clone());
                    }
                }
                Some(words.into_iter().collect::<Vec<String>>())
            }
            other => {
                return Err(StanzaError::training(format!(
                    "unsupported extra_wordvec_method {other:?}"
                )));
            }
        };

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
                (
                    Some(wrap_frozen_contextual_embedder(Arc::clone(injected))),
                    None,
                    None,
                    meta,
                )
            } else {
                let emb =
                    load_transformer_embedder(bert_dir, self.config.bert_hidden_layers, &device)?;
                (Some(wrap_frozen_contextual_embedder(emb)), None, None, meta)
            }
        } else {
            (
                self.contextual_embedder
                    .as_ref()
                    .map(|e| wrap_frozen_contextual_embedder(Arc::clone(e))),
                None,
                None,
                None,
            )
        };

        let mut model_cfg = SentimentConfig::new(labels.len());
        model_cfg.filter_sizes = self.config.filter_sizes.clone();
        model_cfg.filter_channels = self.config.filter_channels.clone();
        model_cfg.fc_shapes = self.config.fc_shapes.clone();
        model_cfg.dropout = self.config.dropout;
        model_cfg.wordvec_type = self.config.wordvec_type;
        model_cfg.extra_wordvec_method = self.config.extra_wordvec_method;
        model_cfg.extra_wordvec_dim = self.config.extra_wordvec_dim;
        model_cfg.extra_wordvec_max_norm = self.config.extra_wordvec_max_norm;
        model_cfg.char_lowercase = self.config.char_lowercase;
        model_cfg.charlm_projection = self.config.charlm_projection;
        model_cfg.has_charlm_forward = self.forward_charlm.is_some();
        model_cfg.has_charlm_backward = self.backward_charlm.is_some();
        model_cfg.use_elmo = self.config.use_elmo;
        model_cfg.bert_model = bert_model_meta.clone();
        model_cfg.bert_hidden_layers = self.config.bert_hidden_layers;
        model_cfg.use_peft = lora_store.is_some();
        model_cfg.bilstm = self.config.bilstm;
        model_cfg.bilstm_hidden_dim = self.config.bilstm_hidden_dim;
        model_cfg.maxpool_width = self.config.maxpool_width;
        model_cfg.batch_size = self.config.batch_size;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = Arc::new(SentimentModel::new(
            model_cfg,
            labels.clone(),
            Arc::clone(pretrain),
            extra_vocab,
            self.forward_charlm.clone(),
            self.backward_charlm.clone(),
            embedder,
            device.clone(),
            &mut init_rng,
        )?);

        let mut training_cfg = self.config.training.clone();
        training_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if dev_ds.is_none() {
            training_cfg = training_cfg.with_monitor("train_loss", MetricDirection::Minimize);
        }

        let batcher = SentimentBatcher::new(&labels);
        let (dev_loader_owned, dev_sentences, dev_gold_labels) = match dev_ds {
            Some(ds) => {
                let sents: Vec<Vec<String>> =
                    ds.examples().iter().map(|e| e.tokens.clone()).collect();
                let golds: Vec<String> = ds.examples().iter().map(|e| e.label.clone()).collect();
                let eval_dl_cfg = DataLoaderConfig::new(ds.len().max(1))
                    .with_shuffle(false)
                    .with_seed(training_cfg.seed);
                let dl =
                    DataLoader::new(Arc::new(ds), batcher.clone(), eval_dl_cfg, device.clone())?;
                (Some(dl), Some(sents), Some(golds))
            }
            None => (None, None, None),
        };

        let train_dl_cfg = DataLoaderConfig::new(self.config.batch_size)
            .with_shuffle(true)
            .with_seed(training_cfg.seed);
        let train_loader =
            DataLoader::new(Arc::new(train_ds), batcher, train_dl_cfg, device.clone())?;

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;
        let lora_enabled = lora_store.is_some();

        let mut aux_opt_owned = if lora_enabled {
            let mut aux_opt_cfg = self.config.optimizer.clone();
            aux_opt_cfg.lr *= self.config.bert_learning_rate;
            Some(build_optimizer(&aux_opt_cfg)?)
        } else {
            None
        };
        let mut aux_sched_owned = if lora_enabled {
            let aux_lr = self.config.optimizer.lr * self.config.bert_learning_rate;
            Some(build_lr_scheduler(aux_lr, &self.config.lr_schedule)?)
        } else {
            None
        };

        let trainable = TrainableCnnSentiment {
            model: Arc::clone(&model),
            device,
            class_weights,
            lora_store,
            lora_config,
            bert_model_meta,
            dev_sentences,
            dev_gold_labels,
        };

        let mut engine = build_training_engine(
            training_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;
        let eval_loader_ref: Option<&dyn EpochDataLoader<SentimentBatch>> = dev_loader_owned
            .as_ref()
            .map(|dl| dl as &dyn EpochDataLoader<SentimentBatch>);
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

        drop(model);
        let final_model = Arc::try_unwrap(trainable.model).map_err(|_| {
            StanzaError::training("internal error: SentimentModel Arc still shared after training")
        })?;
        Ok((
            final_model,
            build_sentiment_report(
                report,
                self.config.dev_metric,
                labels,
                lora_enabled,
                false,
                output_dir.map(|d| d.join("best")),
            ),
        ))
    }

    /// Trains a `TreeEmbedding`-backed Constituency [`SentimentModel`] from tree examples.
    pub fn train_constituency(
        &self,
        train_examples: Vec<ConstituencySentimentExample>,
        dev_examples: Option<Vec<ConstituencySentimentExample>>,
        output_dir: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        self.train_constituency_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            None,
            Vec::new(),
        )
    }

    /// Trains or losslessly resumes a Constituency [`SentimentModel`] from `resume_from`.
    pub fn train_constituency_or_resume(
        &self,
        train_examples: Vec<ConstituencySentimentExample>,
        dev_examples: Option<Vec<ConstituencySentimentExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        self.train_constituency_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains a Constituency [`SentimentModel`] from layer-2 `Document`s carrying
    /// `Sentence::constituency()` and `Sentence::sentiment()`.
    pub fn train_constituency_documents(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        self.train_constituency_documents_or_resume(train_doc, dev_doc, output_dir, None)
    }

    /// Trains or resumes a Constituency [`SentimentModel`] from layer-2 `Document`s.
    pub fn train_constituency_documents_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        let train_ds = ConstituencySentimentDataset::from_document(train_doc)?;
        let dev_examples = match dev_doc {
            Some(d) => Some(ConstituencySentimentDataset::from_document(d)?.examples),
            None => None,
        };
        self.train_constituency_or_resume_with_callbacks(
            train_ds.examples,
            dev_examples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a Constituency [`SentimentModel`] with caller-supplied callbacks.
    pub fn train_constituency_or_resume_with_callbacks(
        &self,
        train_examples: Vec<ConstituencySentimentExample>,
        dev_examples: Option<Vec<ConstituencySentimentExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(SentimentModel, SentimentTrainingReport)> {
        // DD:DQ-230 — Executes TreeEmbedding Constituency sentiment training with optional parser backprop aux store.
        self.config.validate()?;
        if self.config.model_type != ClassifierModelType::Constituency {
            return Err(StanzaError::training(
                "train_constituency requires SentimentTrainerConfig.model_type == ClassifierModelType::Constituency",
            ));
        }
        let Some(ref parser) = self.constituency_parser else {
            return Err(StanzaError::training(
                "Constituency SentimentTrainer requires a ConstituencyModel attached via with_constituency_parser(...)",
            ));
        };
        let device = resolve_compute_device(&self.config.device)?;

        let train_ds = ConstituencySentimentDataset::from_examples(train_examples)?;
        let dev_ds = match dev_examples {
            Some(exs) => Some(ConstituencySentimentDataset::from_examples(exs)?),
            None => None,
        };

        let labels = build_sorted_labels(train_ds.examples().iter().map(|e| e.label.as_str()))?;
        let class_weights = compute_class_weights(
            &labels,
            train_ds.examples().iter().map(|e| e.label.as_str()),
            self.config.loss_kind,
        );

        let mut model_cfg = SentimentConfig::new_constituency(labels.len());
        model_cfg.fc_shapes = self.config.fc_shapes.clone();
        model_cfg.dropout = self.config.dropout;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.constituency_backprop = self.config.constituency_backprop;
        model_cfg.constituency_node_attn = self.config.constituency_node_attn;
        model_cfg.constituency_top_layer = self.config.constituency_top_layer;
        model_cfg.constituency_all_words = self.config.constituency_all_words;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = Arc::new(SentimentModel::new_constituency(
            model_cfg,
            labels.clone(),
            Arc::clone(parser),
            device.clone(),
            &mut init_rng,
        )?);

        let mut training_cfg = self.config.training.clone();
        training_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if dev_ds.is_none() {
            training_cfg = training_cfg.with_monitor("train_loss", MetricDirection::Minimize);
        }

        let batcher = ConstituencySentimentBatcher::new(&labels);
        let (dev_loader_owned, dev_trees, dev_gold_labels) = match dev_ds {
            Some(ds) => {
                let trees: Vec<Tree> = ds.examples().iter().map(|e| e.tree.clone()).collect();
                let golds: Vec<String> = ds.examples().iter().map(|e| e.label.clone()).collect();
                let eval_dl_cfg = DataLoaderConfig::new(ds.len().max(1))
                    .with_shuffle(false)
                    .with_seed(training_cfg.seed);
                let dl =
                    DataLoader::new(Arc::new(ds), batcher.clone(), eval_dl_cfg, device.clone())?;
                (Some(dl), Some(trees), Some(golds))
            }
            None => (None, None, None),
        };

        let train_dl_cfg = DataLoaderConfig::new(self.config.batch_size)
            .with_shuffle(true)
            .with_seed(training_cfg.seed);
        let train_loader =
            DataLoader::new(Arc::new(train_ds), batcher, train_dl_cfg, device.clone())?;

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;

        let backprop_parser = self.config.constituency_backprop;
        let mut aux_opt_owned = if backprop_parser {
            let mut aux_opt_cfg = self.config.optimizer.clone();
            aux_opt_cfg.lr *= self.config.constituency_learning_rate;
            Some(build_optimizer(&aux_opt_cfg)?)
        } else {
            None
        };
        let mut aux_sched_owned = if backprop_parser {
            let aux_lr = self.config.optimizer.lr * self.config.constituency_learning_rate;
            Some(build_lr_scheduler(aux_lr, &self.config.lr_schedule)?)
        } else {
            None
        };

        let trainable = TrainableConstituencySentiment {
            model: Arc::clone(&model),
            device,
            class_weights,
            backprop_parser,
            dev_trees,
            dev_gold_labels,
        };

        let mut engine = build_training_engine(
            training_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;
        let eval_loader_ref: Option<&dyn EpochDataLoader<ConstituencySentimentBatch>> =
            dev_loader_owned
                .as_ref()
                .map(|dl| dl as &dyn EpochDataLoader<ConstituencySentimentBatch>);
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

        drop(model);
        let final_model = Arc::try_unwrap(trainable.model).map_err(|_| {
            StanzaError::training("internal error: SentimentModel Arc still shared after training")
        })?;
        Ok((
            final_model,
            build_sentiment_report(
                report,
                self.config.dev_metric,
                labels,
                false,
                backprop_parser,
                output_dir.map(|d| d.join("best")),
            ),
        ))
    }
}

fn build_sentiment_report(
    report: TrainingReport,
    dev_metric: SentimentDevMetric,
    labels: Vec<String>,
    lora_enabled: bool,
    constituency_backprop: bool,
    best_bundle_dir: Option<PathBuf>,
) -> SentimentTrainingReport {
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
    let best_score = match dev_metric {
        SentimentDevMetric::WeightedF1 => best_weighted_f1,
        SentimentDevMetric::Accuracy => best_accuracy,
        SentimentDevMetric::MacroF1 => best_macro_f1,
    };
    SentimentTrainingReport {
        training: report,
        dev_metric,
        best_score,
        best_accuracy,
        best_macro_f1,
        best_weighted_f1,
        labels,
        lora_enabled,
        constituency_backprop,
        best_bundle_dir,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_doc::vocab::Vocab;
    use stanza_doc::{Sentence, Token, Word, WordId};
    use stanza_models::constituency::{ConstituencyConfig, ConstituencyVocabs};
    use stanza_models::sentiment::SentimentProcessor;
    use stanza_nn::{
        CheckpointLoadOptions, DType, TransformerConfig, TransformerEncoder, save_safetensors,
    };
    use stanza_pipeline::Processor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SENT_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = SENT_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_sentiment_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_pretrain() -> Arc<Pretrain> {
        let dev = ComputeDevice::cpu();
        let vocab = Vocab::from_units(
            [
                "great",
                "amazing",
                "wonderful",
                "movie",
                "terrible",
                "awful",
                "bad",
                "film",
                "the",
                "very",
            ],
            "en",
            false,
        );
        let mut vals = Vec::with_capacity(vocab.len() * 6);
        for i in 0..vocab.len() {
            for j in 0..6 {
                vals.push(((i * 7 + j * 3) % 11) as f32 * 0.1 - 0.5);
            }
        }
        let mat = Tensor::from_slice_f32(&vals, [vocab.len(), 6], &dev).unwrap();
        Arc::new(Pretrain::from_parts(vocab, mat).unwrap())
    }

    fn sample_cnn_examples() -> Vec<SentimentExample> {
        vec![
            SentimentExample::new(
                vec![
                    "great".to_string(),
                    "amazing".to_string(),
                    "movie".to_string(),
                ],
                "2",
            )
            .unwrap(),
            SentimentExample::new(
                vec![
                    "wonderful".to_string(),
                    "great".to_string(),
                    "film".to_string(),
                ],
                "2",
            )
            .unwrap(),
            SentimentExample::new(
                vec![
                    "terrible".to_string(),
                    "awful".to_string(),
                    "movie".to_string(),
                ],
                "0",
            )
            .unwrap(),
            SentimentExample::new(
                vec![
                    "bad".to_string(),
                    "terrible".to_string(),
                    "film".to_string(),
                ],
                "0",
            )
            .unwrap(),
        ]
    }

    fn tiny_cnn_config(epochs: usize) -> SentimentTrainerConfig {
        let mut cfg = SentimentTrainerConfig::new();
        cfg.filter_sizes = vec![ConvFilterSpec::OneDim(1), ConvFilterSpec::OneDim(2)];
        cfg.filter_channels = vec![6, 6];
        cfg.fc_shapes = vec![6];
        cfg.dropout = 0.0;
        cfg.bilstm = true;
        cfg.bilstm_hidden_dim = 6;
        cfg.extra_wordvec_method = ExtraVectorsMode::Sum;
        cfg.batch_size = 2;
        cfg.optimizer = OptimizerConfig::new("adam", 0.05);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(17)
            .with_monitor("weighted_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    }

    #[test]
    fn sentiment_trainer_types_are_send_and_sync() {
        assert_send_sync::<SentimentLossKind>();
        assert_send_sync::<SentimentDevMetric>();
        assert_send_sync::<SentimentTrainerConfig>();
        assert_send_sync::<SentimentExample>();
        assert_send_sync::<ConstituencySentimentExample>();
        assert_send_sync::<SentimentDataset>();
        assert_send_sync::<ConstituencySentimentDataset>();
        assert_send_sync::<SentimentBatch>();
        assert_send_sync::<SentimentBatcher>();
        assert_send_sync::<ConstituencySentimentBatch>();
        assert_send_sync::<ConstituencySentimentBatcher>();
        assert_send_sync::<SentimentTrainer>();
        assert_send_sync::<SentimentTrainingReport>();
    }

    #[test]
    fn sentiment_cnn_train_weighted_resume_lora_and_processor_load() {
        let pretrain = sample_pretrain();
        let examples = sample_cnn_examples();
        let dir_full = temp_dir("cnn_full");
        let dir_part = temp_dir("cnn_part");

        let cfg_full = tiny_cnn_config(4).with_loss_kind(SentimentLossKind::WeightedCrossEntropy);
        let trainer = SentimentTrainer::new(cfg_full)
            .unwrap()
            .with_pretrain(Arc::clone(&pretrain));
        let (_m_full, rep_full) = trainer
            .train_cnn(examples.clone(), Some(examples.clone()), Some(&dir_full))
            .unwrap();
        let first_loss = rep_full.training.history[0].train_loss;
        let last_loss = rep_full.training.history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss,
            "expected CNN sentiment loss decrease: {first_loss} -> {last_loss}"
        );
        assert!(rep_full.best_weighted_f1.is_some());

        // Interrupt at epoch 2 and resume to epoch 4: bit-identical trajectory.
        let cfg_part = tiny_cnn_config(2).with_loss_kind(SentimentLossKind::WeightedCrossEntropy);
        let trainer_p = SentimentTrainer::new(cfg_part)
            .unwrap()
            .with_pretrain(Arc::clone(&pretrain));
        let (_m_p, _) = trainer_p
            .train_cnn(examples.clone(), Some(examples.clone()), Some(&dir_part))
            .unwrap();
        let snap = dir_part.join("checkpoints").join("epoch_000002");

        let trainer_r = SentimentTrainer::new(
            tiny_cnn_config(4).with_loss_kind(SentimentLossKind::WeightedCrossEntropy),
        )
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain));
        let (_m_r, rep_r) = trainer_r
            .train_cnn_or_resume(
                examples.clone(),
                Some(examples.clone()),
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

        // Load best/ directly into SentimentProcessor and annotate a Document.
        let best_dir = rep_full.best_bundle_dir.as_ref().unwrap();
        let loaded = SentimentModel::load(
            best_dir,
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
        )
        .unwrap();
        let proc = SentimentProcessor::new(Arc::new(loaded));
        let mut doc = Document::new(vec![Sentence::new(vec![
            Token::from_word(Word::new(WordId::single(1).unwrap(), "great")).unwrap(),
            Token::from_word(Word::new(WordId::single(2).unwrap(), "movie")).unwrap(),
        ])]);
        proc.process(&mut doc).unwrap();
        assert!(doc.sentences()[0].sentiment().unwrap().is_some());

        // Verify CNN + LoRA companion bundle persistence.
        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(55);
        let hf_dir = temp_dir("cnn_hf");
        let cfg_json = r#"{
            "model_type": "bert",
            "vocab_size": 16,
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "pad_token_id": 0,
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0
        }"#;
        std::fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
        let tok_json = r#"{
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                    "great": 4, "amazing": 5, "movie": 6, "terrible": 7, "awful": 8, "film": 9
                }
            },
            "post_processor": {
                "type": "BertProcessing",
                "cls": ["[CLS]", 1],
                "sep": ["[SEP]", 2]
            }
        }"#;
        std::fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();
        let hf_store = ParamStore::new(dev.clone(), DType::F32);
        let tcfg = TransformerConfig::new(16, 8, 1, 2, 16, 32)
            .with_type_vocab_size(2)
            .with_pad_token_id(0)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        let _enc = TransformerEncoder::new(&hf_store.scope(""), tcfg, &mut rng).unwrap();
        save_safetensors(
            hf_dir.join("model.safetensors"),
            &hf_store.export_tensors().unwrap(),
            &CheckpointMetadata::new(),
        )
        .unwrap();

        let lora_dir = temp_dir("cnn_lora");
        let lora_cfg = tiny_cnn_config(2)
            .with_bert_model_dir(&hf_dir, Some(1))
            .with_lora(
                LoraConfig::new(2, 4.0)
                    .with_dropout(0.0)
                    .with_target_modules(["query", "value"]),
                0.5,
            );
        let lora_trainer = SentimentTrainer::new(lora_cfg)
            .unwrap()
            .with_pretrain(Arc::clone(&pretrain));
        let (_m_l, rep_l) = lora_trainer
            .train_cnn(examples.clone(), Some(examples), Some(&lora_dir))
            .unwrap();
        assert!(rep_l.lora_enabled);
        assert!(
            rep_l
                .best_bundle_dir
                .as_ref()
                .unwrap()
                .join("bert_lora.safetensors")
                .is_file()
        );

        let _ = std::fs::remove_dir_all(&dir_full);
        let _ = std::fs::remove_dir_all(&dir_part);
        let _ = std::fs::remove_dir_all(&hf_dir);
        let _ = std::fs::remove_dir_all(&lora_dir);
    }

    #[test]
    fn sentiment_constituency_backprop_train_resume_and_processor_load() {
        let pretrain = sample_pretrain();
        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(71);

        let t1 = Tree::from_ptb_str("(ROOT (NP (JJ great) (NN movie)))").unwrap();
        let t2 = Tree::from_ptb_str("(ROOT (NP (JJ wonderful) (NN film)))").unwrap();
        let t3 = Tree::from_ptb_str("(ROOT (NP (JJ terrible) (NN movie)))").unwrap();
        let t4 = Tree::from_ptb_str("(ROOT (NP (JJ awful) (NN film)))").unwrap();
        let all_trees = vec![t1.clone(), t2.clone(), t3.clone(), t4.clone()];

        let make_parser = || -> Arc<ConstituencyModel> {
            let mut p_rng = DeterministicRng::from_u64(71);
            let mut con_cfg = ConstituencyConfig::new();
            con_cfg.hidden_size = 8;
            con_cfg.transition_embedding_dim = 4;
            con_cfg.transition_hidden_size = 6;
            con_cfg.tag_embedding_dim = 4;
            con_cfg.delta_embedding_dim = 4;
            con_cfg.num_lstm_layers = 1;
            con_cfg.num_tree_lstm_layers = 1;
            con_cfg.num_output_layers = 1;
            con_cfg.word_dropout = 0.0;
            con_cfg.predict_dropout = 0.0;
            con_cfg.lstm_input_dropout = 0.0;
            con_cfg.lstm_layer_dropout = 0.0;
            let vocabs = ConstituencyVocabs::from_trees(
                &all_trees,
                con_cfg.transition_scheme,
                con_cfg.reversed,
            )
            .unwrap();
            Arc::new(
                ConstituencyModel::new(
                    con_cfg,
                    vocabs,
                    Arc::clone(&pretrain),
                    None,
                    None,
                    None,
                    dev.clone(),
                    &mut p_rng,
                )
                .unwrap(),
            )
        };

        let examples = vec![
            ConstituencySentimentExample::new(t1.clone(), "2").unwrap(),
            ConstituencySentimentExample::new(t2, "2").unwrap(),
            ConstituencySentimentExample::new(t3, "0").unwrap(),
            ConstituencySentimentExample::new(t4, "0").unwrap(),
        ];

        let make_cfg = |epochs: usize| {
            let mut cfg = SentimentTrainerConfig::new_constituency();
            cfg.fc_shapes = vec![6];
            cfg.dropout = 0.0;
            cfg.constituency_backprop = true;
            cfg.constituency_node_attn = true;
            cfg.constituency_learning_rate = 0.5;
            cfg.batch_size = 2;
            cfg.optimizer = OptimizerConfig::new("adam", 0.05);
            cfg.training = TrainingConfig::new(epochs)
                .with_seed(19)
                .with_monitor("weighted_f1", MetricDirection::Maximize)
                .with_grad_clip(Some(GradClip::max_norm(5.0)));
            cfg
        };

        let parser_full = make_parser();
        let parser_before: BTreeMap<String, Vec<f32>> = parser_full
            .param_store()
            .named_params()
            .unwrap()
            .into_iter()
            .map(|(k, p)| (k, p.as_eval_tensor().to_vec_f32().unwrap()))
            .collect();

        let dir_full = temp_dir("con_full");
        let dir_part = temp_dir("con_part");
        let trainer_full = SentimentTrainer::new(make_cfg(4))
            .unwrap()
            .with_constituency_parser(Arc::clone(&parser_full));
        let (_m_full, rep_full) = trainer_full
            .train_constituency(examples.clone(), Some(examples.clone()), Some(&dir_full))
            .unwrap();
        assert!(rep_full.constituency_backprop);
        let changed_parser_params = parser_full
            .param_store()
            .named_params()
            .unwrap()
            .into_iter()
            .filter(|(k, p)| {
                let after = p.as_eval_tensor().to_vec_f32().unwrap();
                parser_before.get(k).is_some_and(|before| *before != after)
            })
            .count();
        assert!(
            changed_parser_params > 0,
            "constituency_backprop=true must update embedded ConstituencyModel parameters"
        );

        // Resume parity test across both classifier and parser aux ParamStore.
        let trainer_p = SentimentTrainer::new(make_cfg(2))
            .unwrap()
            .with_constituency_parser(make_parser());
        let (_m_p, _) = trainer_p
            .train_constituency(examples.clone(), Some(examples.clone()), Some(&dir_part))
            .unwrap();
        let snap = dir_part.join("checkpoints").join("epoch_000002");

        let trainer_r = SentimentTrainer::new(make_cfg(4))
            .unwrap()
            .with_constituency_parser(make_parser());
        let (_m_r, rep_r) = trainer_r
            .train_constituency_or_resume(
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

        // Load best/ into SentimentProcessor and run constituency-backed inference.
        let best_dir = rep_full.best_bundle_dir.as_ref().unwrap();
        let loaded = SentimentModel::load(
            best_dir,
            dev,
            &CheckpointLoadOptions::new(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
        )
        .unwrap();
        let proc = SentimentProcessor::new(Arc::new(loaded));
        let mut sent = Sentence::new(vec![
            Token::from_word(Word::new(WordId::single(1).unwrap(), "great")).unwrap(),
            Token::from_word(Word::new(WordId::single(2).unwrap(), "movie")).unwrap(),
        ]);
        sent.set_constituency(Some(t1));
        let mut doc = Document::new(vec![sent]);
        proc.process(&mut doc).unwrap();
        assert!(doc.sentences()[0].sentiment().unwrap().is_some());

        let _ = rng.next_u64();
        let _ = std::fs::remove_dir_all(&dir_full);
        let _ = std::fs::remove_dir_all(&dir_part);
    }

    #[test]
    fn sentiment_rejects_elmo_e406_and_invalid_datasets_e511() {
        let mut elmo_cfg = SentimentTrainerConfig::new();
        elmo_cfg.use_elmo = true;
        assert_eq!(elmo_cfg.validate().unwrap_err().code(), "E406");

        let empty_doc = Document::new(Vec::new());
        assert_eq!(
            SentimentDataset::from_document(&empty_doc)
                .unwrap_err()
                .code(),
            "E511"
        );
        let no_tree_sent = Sentence::new(vec![
            Token::from_word(Word::new(WordId::single(1).unwrap(), "great")).unwrap(),
        ]);
        let no_tree_doc = Document::new(vec![no_tree_sent]);
        assert_eq!(
            ConstituencySentimentDataset::from_document(&no_tree_doc)
                .unwrap_err()
                .code(),
            "E511"
        );
    }
}
