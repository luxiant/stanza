//! Character-level BMES morphological segmentation trainer (`MorphSegTrainer`).
//!
//! Aligns with layer-6 `MorphSegModel` (`DQ-155`, `DQ-232`):
//! - Reuses layer-6 canonical BMES utilities (`build_default_bmes_vocab`,
//!   `encode_morphemes_to_bmes`) and deterministic `CharVocab` construction.
//! - Extracts training/validation samples from layer-2 `Document` (`Sentence::words()`, strictly
//!   excluding `empty_words`) or explicit `(word, morphemes)` pairs, rejecting empty corpora,
//!   empty morpheme lists, empty morphemes, or surface-form mismatches with
//!   `StanzaError::Dataset` (`E511`).
//! - Trains/resumes both `use_crf == true` and `use_crf == false` branches through
//!   `TrainingEngine`, scores validation predictions with `eval::tasks::evaluate_morphseg`, and
//!   atomically persists `best/` canonical `safetensors` bundles immediately loadable by
//!   `MorphSegProcessor`.

// DD:DQ-232 — Implements MorphSegTrainer reusing layer-6 BMES encoding, dual CRF/non-CRF training, evaluate_morphseg validation, and MorphSegProcessor bundle export.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::Document;
use stanza_doc::vocab::{CharVocab, MultiVocab, VocabEntry};
use stanza_infra::{Result, StanzaError};
use stanza_models::morphseg::{
    DEFAULT_MORPHSEG_BATCH_SIZE, DEFAULT_MORPHSEG_DELIMITER, MorphSegConfig, MorphSegModel,
    build_default_bmes_vocab, encode_morphemes_to_bmes,
};
use stanza_nn::device::ComputeDevice;
use stanza_nn::optim::GradClip;
use stanza_nn::params::ParamStore;
use stanza_nn::tensor::{DeterministicRng, ExecutionMode};
use stanza_nn::weights::Checkpoint;

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::evaluate_morphseg;
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lr_scheduler, build_optimizer, build_training_engine,
    resolve_compute_device,
};

const DEFAULT_MORPHSEG_LR: f64 = 1e-3;
const DEFAULT_MORPHSEG_GRAD_CLIP: f64 = 5.0;

/// Primary validation metric monitored by [`MorphSegTrainer`] (`DQ-232`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MorphSegDevMetric {
    /// Morpheme item F1 score (default).
    #[default]
    MorphemeF1,
    /// Exact word-level segmentation accuracy.
    WordAccuracy,
    /// Internal morpheme boundary F1 score.
    BoundaryF1,
}

impl MorphSegDevMetric {
    /// Returns the metric key recorded in `TrainingEngine` history.
    pub const fn as_metric_name(self) -> &'static str {
        match self {
            Self::MorphemeF1 => "morpheme_f1",
            Self::WordAccuracy => "word_accuracy",
            Self::BoundaryF1 => "boundary_f1",
        }
    }
}

/// Configuration for [`MorphSegTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MorphSegTrainerConfig {
    /// Language or dataset shorthand.
    pub lang: String,
    /// Character embedding dimension (default `64`).
    pub char_emb_dim: usize,
    /// BiLSTM hidden dimension per direction (default `128`).
    pub hidden_dim: usize,
    /// Number of stacked BiLSTM layers (default `2`).
    pub num_layers: usize,
    /// Dropout probability in `[0.0, 1.0)` (default `0.2`).
    pub dropout: f64,
    /// Whether to attach a `LinearChainCrf` decoding/loss layer (default `true`).
    pub use_crf: bool,
    /// Whether surface words are lowercased prior to character encoding (default `true`).
    pub lowercase: bool,
    /// Morpheme join delimiter persisted in bundle metadata (default `" @@"`).
    pub delimiter: String,
    /// Primary validation metric monitored for best-checkpoint selection.
    pub dev_metric: MorphSegDevMetric,
    /// Words per minibatch (default `64`).
    pub batch_size: usize,
    /// Optimizer configuration.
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

impl Default for MorphSegTrainerConfig {
    fn default() -> Self {
        Self::new("en")
    }
}

impl MorphSegTrainerConfig {
    /// Creates a [`MorphSegTrainerConfig`] with canonical defaults for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        let base = MorphSegConfig::new(lang);
        let dev_metric = MorphSegDevMetric::MorphemeF1;
        let training = TrainingConfig::default()
            .with_monitor(dev_metric.as_metric_name(), MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_MORPHSEG_GRAD_CLIP)));
        Self {
            lang: base.lang,
            char_emb_dim: base.char_emb_dim,
            hidden_dim: base.hidden_dim,
            num_layers: base.num_layers,
            dropout: base.dropout,
            use_crf: base.use_crf,
            lowercase: base.lowercase,
            delimiter: DEFAULT_MORPHSEG_DELIMITER.to_string(),
            dev_metric,
            batch_size: DEFAULT_MORPHSEG_BATCH_SIZE,
            optimizer: OptimizerConfig::new("adam", DEFAULT_MORPHSEG_LR),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::KeepLastN { keep_last: 2 },
            device: "cpu".to_string(),
        }
    }

    /// Overrides `use_crf`.
    pub const fn with_use_crf(mut self, use_crf: bool) -> Self {
        self.use_crf = use_crf;
        self
    }

    /// Overrides `lowercase`.
    pub const fn with_lowercase(mut self, lowercase: bool) -> Self {
        self.lowercase = lowercase;
        self
    }

    /// Overrides the monitored validation metric and synchronizes `training.monitor_metric`.
    pub fn with_dev_metric(mut self, metric: MorphSegDevMetric) -> Self {
        self.dev_metric = metric;
        self.training = self
            .training
            .with_monitor(metric.as_metric_name(), MetricDirection::Maximize);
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

    /// Validates all morphseg trainer configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Training`] (`E510`) on invalid architecture or loop parameters.
    pub fn validate(&self) -> Result<()> {
        if self.lang.trim().is_empty() {
            return Err(StanzaError::training(
                "MorphSegTrainerConfig.lang must not be empty",
            ));
        }
        if self.char_emb_dim == 0 || self.hidden_dim == 0 || self.num_layers == 0 {
            return Err(StanzaError::training(
                "MorphSegTrainerConfig char_emb_dim, hidden_dim, and num_layers must be positive",
            ));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::training(format!(
                "MorphSegTrainerConfig.dropout must be finite and in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if self.batch_size == 0 {
            return Err(StanzaError::training(
                "MorphSegTrainerConfig.batch_size must be positive",
            ));
        }
        let _opt = build_optimizer(&self.optimizer)?;
        let _sched = build_lr_scheduler(self.optimizer.lr, &self.lr_schedule)?;
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

// DD:DQ-263 — Marks MorphSegExample #[non_exhaustive] while keeping MorphSegExample::new as constructor.
/// One `(word, morphemes)` training or evaluation example (`DQ-232`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MorphSegExample {
    /// Surface word string.
    pub word: String,
    /// Ordered gold morpheme strings whose concatenation equals `word`.
    pub morphemes: Vec<String>,
}

impl MorphSegExample {
    /// Constructs a validated [`MorphSegExample`] checking non-empty morphemes and surface-form
    /// agreement (lowercasing both sides when `lowercase == true`).
    pub fn new(word: impl Into<String>, morphemes: Vec<String>, lowercase: bool) -> Result<Self> {
        let raw_word = word.into();
        if raw_word.is_empty() {
            return Err(StanzaError::dataset("MorphSegExample word cannot be empty"));
        }
        if morphemes.is_empty() {
            return Err(StanzaError::dataset(format!(
                "MorphSegExample for word '{raw_word}' must contain at least one morpheme"
            )));
        }
        for (idx, m) in morphemes.iter().enumerate() {
            if m.is_empty() {
                return Err(StanzaError::dataset(format!(
                    "MorphSegExample for word '{raw_word}' contains an empty morpheme at index {idx}"
                )));
            }
        }
        let norm_word = if lowercase {
            raw_word.to_lowercase()
        } else {
            raw_word
        };
        let norm_morphemes: Vec<String> = if lowercase {
            morphemes.into_iter().map(|m| m.to_lowercase()).collect()
        } else {
            morphemes
        };
        let joined: String = norm_morphemes.concat();
        if joined != norm_word {
            return Err(StanzaError::dataset(format!(
                "MorphSegExample surface mismatch: word '{norm_word}' != joined morphemes '{joined}'"
            )));
        }
        let refs: Vec<&str> = norm_morphemes.iter().map(String::as_str).collect();
        let bmes = encode_morphemes_to_bmes(&refs);
        if bmes.len() != norm_word.chars().count() {
            return Err(StanzaError::dataset(format!(
                "MorphSegExample BMES tag length ({}) does not match word '{}' char count ({})",
                bmes.len(),
                norm_word,
                norm_word.chars().count()
            )));
        }
        Ok(Self {
            word: norm_word,
            morphemes: norm_morphemes,
        })
    }
}

/// Dataset of validated `(word, morphemes)` examples (`DQ-232`).
#[derive(Debug, Clone)]
pub struct MorphSegDataset {
    examples: Vec<MorphSegExample>,
}

impl MorphSegDataset {
    /// Constructs a validated [`MorphSegDataset`] from explicit examples.
    pub fn from_examples(examples: Vec<MorphSegExample>, lowercase: bool) -> Result<Self> {
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "MorphSegDataset requires at least one example",
            ));
        }
        let mut validated = Vec::with_capacity(examples.len());
        for ex in examples {
            validated.push(MorphSegExample::new(ex.word, ex.morphemes, lowercase)?);
        }
        Ok(Self {
            examples: validated,
        })
    }

    /// Extracts a validated [`MorphSegDataset`] from a layer-2 [`Document`] (`Sentence::words()`,
    /// excluding `empty_words`).
    pub fn from_document(doc: &Document, lowercase: bool) -> Result<Self> {
        // DD:DQ-232 — Extracts regular syntactic words only (excluding empty_words) and validates morphemes strictly.
        let mut examples = Vec::new();
        for (sent_idx, sent) in doc.sentences().iter().enumerate() {
            for (word_idx, word) in sent.words().enumerate() {
                let Some(morphemes) = word.morphemes() else {
                    return Err(StanzaError::dataset(format!(
                        "morphseg document sentence {sent_idx} word {word_idx} ('{}') is missing morphemes",
                        word.text()
                    )));
                };
                examples.push(MorphSegExample::new(
                    word.text().to_string(),
                    morphemes.to_vec(),
                    lowercase,
                )?);
            }
        }
        Self::from_examples(examples, lowercase)
    }

    /// Returns the stored validated examples.
    pub fn examples(&self) -> &[MorphSegExample] {
        &self.examples
    }
}

impl Dataset<MorphSegExample> for MorphSegDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<MorphSegExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "MorphSegDataset index {index} out of bounds for length {}",
                self.examples.len()
            ))
        })
    }
}

/// Builds a deterministic [`MultiVocab`] (`char` [`CharVocab`] + `tag` canonical BMES [`stanza_doc::vocab::Vocab`])
/// for [`MorphSegModel`] (`DQ-232`).
pub fn build_morphseg_vocab(
    examples: &[MorphSegExample],
    lang: &str,
    lowercase: bool,
) -> Result<MultiVocab> {
    if examples.is_empty() {
        return Err(StanzaError::dataset(
            "cannot build morphseg MultiVocab from empty examples",
        ));
    }
    let words: Vec<String> = examples
        .iter()
        .map(|e| {
            if lowercase {
                e.word.to_lowercase()
            } else {
                e.word.clone()
            }
        })
        .collect();
    let char_vocab = CharVocab::build_from_texts(&words, lang, 0, false);
    let tag_vocab = build_default_bmes_vocab();
    let mut mv = MultiVocab::new();
    mv.insert("char", VocabEntry::Char(char_vocab));
    mv.insert("tag", VocabEntry::Base(tag_vocab));
    Ok(mv)
}

/// Collated minibatch consumed by [`MorphSegModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct MorphSegBatch {
    words: Vec<String>,
    gold_morphemes: Vec<Vec<String>>,
}

/// Collates [`MorphSegExample`] items into a [`MorphSegBatch`].
#[derive(Debug, Clone, Default)]
pub struct MorphSegBatcher;

impl MorphSegBatcher {
    /// Creates a new [`MorphSegBatcher`].
    pub const fn new() -> Self {
        Self
    }
}

impl Batcher<MorphSegExample, MorphSegBatch> for MorphSegBatcher {
    fn batch(&self, items: Vec<MorphSegExample>, _device: &ComputeDevice) -> Result<MorphSegBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("MorphSegBatcher received empty batch"));
        }
        let mut words = Vec::with_capacity(items.len());
        let mut gold_morphemes = Vec::with_capacity(items.len());
        for ex in items {
            words.push(ex.word);
            gold_morphemes.push(ex.morphemes);
        }
        Ok(MorphSegBatch {
            words,
            gold_morphemes,
        })
    }
}

/// Strongly typed report returned by [`MorphSegTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MorphSegTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Monitored validation metric.
    pub dev_metric: MorphSegDevMetric,
    /// Best primary validation score observed, if validation ran.
    pub best_score: Option<f64>,
    /// Validation morpheme item F1 at best epoch, if validation ran.
    pub best_morpheme_f1: Option<f64>,
    /// Validation exact word accuracy at best epoch, if validation ran.
    pub best_word_accuracy: Option<f64>,
    /// Validation morpheme boundary F1 at best epoch, if validation ran.
    pub best_boundary_f1: Option<f64>,
    /// Size of the character vocabulary.
    pub char_vocab_size: usize,
    /// Whether `LinearChainCrf` was active during training.
    pub use_crf: bool,
    /// Path to persisted `best/` canonical `safetensors` bundle immediately loadable by `MorphSegProcessor`.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableMorphSeg {
    model: Arc<MorphSegModel>,
    dev_words: Option<Vec<String>>,
    dev_gold_morphemes: Option<Vec<Vec<String>>>,
}

impl TrainableModel for TrainableMorphSeg {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "morphseg"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        self.model.to_checkpoint()
    }
}

impl TrainStep<MorphSegBatch> for TrainableMorphSeg {
    fn train_step(
        &self,
        batch: &MorphSegBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let word_refs: Vec<&str> = batch.words.iter().map(String::as_str).collect();
        let morph_refs: Vec<Vec<&str>> = batch
            .gold_morphemes
            .iter()
            .map(|ms| ms.iter().map(String::as_str).collect())
            .collect();
        let loss = self.model.forward_loss(&word_refs, &morph_refs, rng)?;
        Ok(TrainStepOutput::new(loss, batch.words.len()))
    }
}

impl EvalStep<MorphSegBatch> for TrainableMorphSeg {
    fn eval_step(&self, batch: &MorphSegBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let word_refs: Vec<&str> = batch.words.iter().map(String::as_str).collect();
        let morph_refs: Vec<Vec<&str>> = batch
            .gold_morphemes
            .iter()
            .map(|ms| ms.iter().map(String::as_str).collect())
            .collect();
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = self
            .model
            .forward_loss(&word_refs, &morph_refs, Some(&mut eval_rng))?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.words.len())?;

        if let (Some(dev_words), Some(dev_gold)) = (&self.dev_words, &self.dev_gold_morphemes) {
            let dev_refs: Vec<&str> = dev_words.iter().map(String::as_str).collect();
            let preds = self.model.segment_words(&dev_refs)?;
            let eval_rep = evaluate_morphseg(dev_gold, &preds)?;
            out = out
                .with_metric("morpheme_f1", eval_rep.morpheme_metrics.f1)
                .with_metric("word_accuracy", eval_rep.word_exact_accuracy)
                .with_metric("boundary_f1", eval_rep.boundary_metrics.f1);
        }
        Ok(out)
    }
}

/// High-level character-level BMES morphological segmentation trainer (`DQ-232`).
#[derive(Debug, Clone)]
pub struct MorphSegTrainer {
    config: MorphSegTrainerConfig,
}

impl MorphSegTrainer {
    /// Creates a validated [`MorphSegTrainer`].
    pub fn new(config: MorphSegTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &MorphSegTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`MorphSegModel`] from `(word, morphemes)` examples.
    pub fn train(
        &self,
        train_examples: Vec<MorphSegExample>,
        dev_examples: Option<Vec<MorphSegExample>>,
        output_dir: Option<&Path>,
    ) -> Result<(MorphSegModel, MorphSegTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            None,
            Vec::new(),
        )
    }

    /// Trains or losslessly resumes a [`MorphSegModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_examples: Vec<MorphSegExample>,
        dev_examples: Option<Vec<MorphSegExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(MorphSegModel, MorphSegTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_examples,
            dev_examples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains a fresh [`MorphSegModel`] from layer-2 `Document`s carrying `Word::morphemes()`.
    pub fn train_document(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(MorphSegModel, MorphSegTrainingReport)> {
        self.train_document_or_resume(train_doc, dev_doc, output_dir, None)
    }

    /// Trains or resumes a [`MorphSegModel`] from layer-2 `Document`s.
    pub fn train_document_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(MorphSegModel, MorphSegTrainingReport)> {
        let train_ds = MorphSegDataset::from_document(train_doc, self.config.lowercase)?;
        let dev_examples = match dev_doc {
            Some(d) => Some(MorphSegDataset::from_document(d, self.config.lowercase)?.examples),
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

    /// Trains or resumes a [`MorphSegModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_examples: Vec<MorphSegExample>,
        dev_examples: Option<Vec<MorphSegExample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(MorphSegModel, MorphSegTrainingReport)> {
        // DD:DQ-232 — Executes BMES morphseg training (CRF or non-CRF) with evaluate_morphseg validation and bundle persistence.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let train_ds = Arc::new(MorphSegDataset::from_examples(
            train_examples,
            self.config.lowercase,
        )?);
        let dev_ds = match dev_examples {
            Some(exs) => Some(Arc::new(MorphSegDataset::from_examples(
                exs,
                self.config.lowercase,
            )?)),
            None => None,
        };

        let vocab = build_morphseg_vocab(
            train_ds.examples(),
            &self.config.lang,
            self.config.lowercase,
        )?;
        let char_vocab_size = vocab
            .get("char")
            .and_then(VocabEntry::as_char)
            .map_or(0, CharVocab::len);

        let mut model_cfg = MorphSegConfig::new(&self.config.lang);
        model_cfg.char_emb_dim = self.config.char_emb_dim;
        model_cfg.hidden_dim = self.config.hidden_dim;
        model_cfg.num_layers = self.config.num_layers;
        model_cfg.dropout = self.config.dropout;
        model_cfg.use_crf = self.config.use_crf;
        model_cfg.lowercase = self.config.lowercase;
        model_cfg.delimiter = self.config.delimiter.clone();
        model_cfg.batch_size = self.config.batch_size;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = Arc::new(MorphSegModel::new(
            model_cfg,
            vocab,
            device.clone(),
            &mut init_rng,
        )?);

        let mut training_cfg = self.config.training.clone();
        training_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if dev_ds.is_none() {
            training_cfg = training_cfg.with_monitor("train_loss", MetricDirection::Minimize);
        }

        let (dev_loader_owned, dev_words, dev_gold_morphemes) = match dev_ds {
            Some(ds) => {
                let words: Vec<String> = ds.examples().iter().map(|e| e.word.clone()).collect();
                let golds: Vec<Vec<String>> =
                    ds.examples().iter().map(|e| e.morphemes.clone()).collect();
                let eval_dl_cfg = DataLoaderConfig::new(ds.len().max(1))
                    .with_shuffle(false)
                    .with_seed(training_cfg.seed);
                let dl = DataLoader::new(ds, MorphSegBatcher::new(), eval_dl_cfg, device.clone())?;
                (Some(dl), Some(words), Some(golds))
            }
            None => (None, None, None),
        };

        let train_dl_cfg = DataLoaderConfig::new(self.config.batch_size)
            .with_shuffle(true)
            .with_seed(training_cfg.seed);
        let train_loader = DataLoader::new(
            train_ds,
            MorphSegBatcher::new(),
            train_dl_cfg,
            device.clone(),
        )?;

        let trainable = TrainableMorphSeg {
            model: Arc::clone(&model),
            dev_words,
            dev_gold_morphemes,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;
        let mut engine = build_training_engine(
            training_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;
        let eval_loader_ref: Option<&dyn EpochDataLoader<MorphSegBatch>> = dev_loader_owned
            .as_ref()
            .map(|dl| dl as &dyn EpochDataLoader<MorphSegBatch>);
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
        let best_morpheme_f1 = pick("morpheme_f1");
        let best_word_accuracy = pick("word_accuracy");
        let best_boundary_f1 = pick("boundary_f1");
        let best_score = match self.config.dev_metric {
            MorphSegDevMetric::MorphemeF1 => best_morpheme_f1,
            MorphSegDevMetric::WordAccuracy => best_word_accuracy,
            MorphSegDevMetric::BoundaryF1 => best_boundary_f1,
        };
        let best_bundle_dir = output_dir.map(|d| d.join("best"));

        drop(model);
        let final_model = Arc::try_unwrap(trainable.model).map_err(|_| {
            StanzaError::training("internal error: MorphSegModel Arc still shared after training")
        })?;

        Ok((
            final_model,
            MorphSegTrainingReport {
                training: report,
                dev_metric: self.config.dev_metric,
                best_score,
                best_morpheme_f1,
                best_word_accuracy,
                best_boundary_f1,
                char_vocab_size,
                use_crf: self.config.use_crf,
                best_bundle_dir,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_doc::{Sentence, Token, Word, WordId};
    use stanza_models::morphseg::MorphSegProcessor;
    use stanza_nn::CheckpointLoadOptions;
    use stanza_pipeline::Processor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static MORPH_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = MORPH_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_morphseg_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_morphseg_examples() -> Vec<MorphSegExample> {
        vec![
            MorphSegExample::new(
                "unbelievable",
                vec!["un".into(), "believ".into(), "able".into()],
                true,
            )
            .unwrap(),
            MorphSegExample::new("walking", vec!["walk".into(), "ing".into()], true).unwrap(),
            MorphSegExample::new("cats", vec!["cat".into(), "s".into()], true).unwrap(),
            MorphSegExample::new(
                "replayable",
                vec!["re".into(), "play".into(), "able".into()],
                true,
            )
            .unwrap(),
        ]
    }

    fn tiny_morphseg_config(epochs: usize, use_crf: bool) -> MorphSegTrainerConfig {
        let mut cfg = MorphSegTrainerConfig::new("en").with_use_crf(use_crf);
        cfg.char_emb_dim = 8;
        cfg.hidden_dim = 8;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.batch_size = 2;
        cfg.optimizer = OptimizerConfig::new("adam", 0.05);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(31)
            .with_monitor("morpheme_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    }

    #[test]
    fn morphseg_trainer_types_are_send_and_sync() {
        assert_send_sync::<MorphSegDevMetric>();
        assert_send_sync::<MorphSegTrainerConfig>();
        assert_send_sync::<MorphSegExample>();
        assert_send_sync::<MorphSegDataset>();
        assert_send_sync::<MorphSegBatch>();
        assert_send_sync::<MorphSegBatcher>();
        assert_send_sync::<MorphSegTrainer>();
        assert_send_sync::<MorphSegTrainingReport>();
    }

    #[test]
    fn morphseg_crf_and_non_crf_train_resume_and_processor_load() {
        let examples = sample_morphseg_examples();
        for use_crf in [true, false] {
            let tag = if use_crf { "crf" } else { "nocrf" };
            let dir_full = temp_dir(&format!("{tag}_full"));
            let dir_part = temp_dir(&format!("{tag}_part"));

            let trainer = MorphSegTrainer::new(tiny_morphseg_config(4, use_crf)).unwrap();
            let (_m_full, rep_full) = trainer
                .train(examples.clone(), Some(examples.clone()), Some(&dir_full))
                .unwrap();
            assert_eq!(rep_full.use_crf, use_crf);
            let first_loss = rep_full.training.history[0].train_loss;
            let last_loss = rep_full.training.history.last().unwrap().train_loss;
            assert!(
                last_loss < first_loss,
                "expected morphseg ({tag}) loss decrease: {first_loss} -> {last_loss}"
            );

            // Interrupt at epoch 2 and resume to epoch 4: exact trajectory parity.
            let trainer_p = MorphSegTrainer::new(tiny_morphseg_config(2, use_crf)).unwrap();
            let (_m_p, _) = trainer_p
                .train(examples.clone(), Some(examples.clone()), Some(&dir_part))
                .unwrap();
            let snap = dir_part.join("checkpoints").join("epoch_000002");

            let trainer_r = MorphSegTrainer::new(tiny_morphseg_config(4, use_crf)).unwrap();
            let (_m_r, rep_r) = trainer_r
                .train_or_resume(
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

            // Load best/ into MorphSegProcessor and verify empty_words preservation.
            let best_dir = rep_full.best_bundle_dir.as_ref().unwrap();
            let loaded = MorphSegModel::load(
                best_dir,
                ComputeDevice::cpu(),
                &CheckpointLoadOptions::new(),
            )
            .unwrap();
            let proc = MorphSegProcessor::new(Arc::new(loaded));
            let mut sent = Sentence::new(vec![
                Token::from_word(Word::new(WordId::single(1).unwrap(), "walking")).unwrap(),
            ]);
            sent.empty_words_mut()
                .push(Word::new(WordId::empty(1, 1).unwrap(), "elided"));
            let mut doc = Document::new(vec![sent]);
            proc.process(&mut doc).unwrap();
            assert!(
                doc.sentences()[0]
                    .words()
                    .next()
                    .unwrap()
                    .morphemes()
                    .is_some()
            );
            assert_eq!(doc.sentences()[0].empty_words()[0].morphemes(), None);

            let _ = std::fs::remove_dir_all(&dir_full);
            let _ = std::fs::remove_dir_all(&dir_part);
        }
    }

    #[test]
    fn morphseg_rejects_mismatched_surface_and_empty_morphemes_with_e511() {
        assert_eq!(
            MorphSegExample::new("walking", vec![], true)
                .unwrap_err()
                .code(),
            "E511"
        );
        assert_eq!(
            MorphSegExample::new("walking", vec!["walk".into(), "ed".into()], true)
                .unwrap_err()
                .code(),
            "E511"
        );
        assert_eq!(
            MorphSegExample::new(
                "walking",
                vec!["walk".into(), "".into(), "ing".into()],
                true
            )
            .unwrap_err()
            .code(),
            "E511"
        );
        let empty_doc = Document::new(Vec::new());
        assert_eq!(
            MorphSegDataset::from_document(&empty_doc, true)
                .unwrap_err()
                .code(),
            "E511"
        );
    }
}
