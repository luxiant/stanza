//! Forward and backward character language model (`CharLm`) dataset, vocab builder, and trainer.
//!
//! Connects layer-5 `CharLm` to the common Burn-to-Candle `TrainingEngine` with deterministic
//! character-stream chunking, 1-character right-shifted cross-entropy training, validation NLL
//! and Perplexity (`exp(NLL)`) tracking, lossless checkpoint resumption, and atomic `best/`
//! bundle persistence immediately loadable by `CharLm::load`.

// DD:DQ-219 — Implements CharLm vocab construction, sequence chunking, TrainingEngine integration, and CharLm::load bundle export.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::vocab::{CharVocab, MultiVocab, Vocab, VocabEntry};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::charlm::{CHARLM_END, CHARLM_START, CharLm, CharLmConfig, CharLmDirection};
use stanza_resf_nn::device::{ComputeDevice, DType};
use stanza_resf_nn::optim::GradClip;
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode, Tensor};
use stanza_resf_nn::weights::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
};

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, PlateauMode, build_lr_scheduler, build_optimizer,
    build_training_engine, resolve_compute_device,
};

const DEFAULT_CHARLM_EMB_DIM: usize = 100;
const DEFAULT_CHARLM_HIDDEN_DIM: usize = 1024;
const DEFAULT_CHARLM_NUM_LAYERS: usize = 1;
const DEFAULT_CHARLM_DROPOUT: f64 = 0.05;
const DEFAULT_CHARLM_VOCAB_CUTOFF: usize = 1;
const DEFAULT_CHARLM_SEQ_LEN: usize = 250;
const DEFAULT_CHARLM_BATCH_SIZE: usize = 100;
const DEFAULT_CHARLM_LR: f64 = 1e-3;
const DEFAULT_CHARLM_GRAD_CLIP: f64 = 0.25;
const IGNORE_TARGET_ID: i64 = -1;

/// Configuration for [`CharLmTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CharLmTrainerConfig {
    /// Language or shorthand tag recorded in the built [`CharVocab`].
    pub lang: String,
    /// Reading direction (`Forward` or `Backward`).
    pub direction: CharLmDirection,
    /// Character embedding dimension (upstream default `100`).
    pub emb_dim: usize,
    /// Unidirectional LSTM hidden dimension (upstream default `1024`).
    pub hidden_dim: usize,
    /// Stacked LSTM layer count (upstream default `1`).
    pub num_layers: usize,
    /// Embedding and output dropout probability in `[0.0, 1.0)` (upstream default `0.05`).
    pub dropout: f64,
    /// Variational recurrent dropout probability in `[0.0, 1.0)` (default `0.0`).
    pub rec_dropout: f64,
    /// Minimum character occurrence count to include in [`CharVocab`] (default `1`).
    pub vocab_cutoff: usize,
    /// Character window length per sequence chunk (upstream default `250`).
    pub sequence_length: usize,
    /// Number of sequence chunks per training/evaluation batch.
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

impl Default for CharLmTrainerConfig {
    fn default() -> Self {
        Self::new("en", CharLmDirection::Forward)
    }
}

impl CharLmTrainerConfig {
    /// Creates a [`CharLmTrainerConfig`] with canonical defaults for `lang` and `direction`.
    pub fn new(lang: impl Into<String>, direction: CharLmDirection) -> Self {
        let training = TrainingConfig::default()
            .with_monitor("val_loss", MetricDirection::Minimize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_CHARLM_GRAD_CLIP)))
            .with_step_scheduler_on_eval(true);
        Self {
            lang: lang.into(),
            direction,
            emb_dim: DEFAULT_CHARLM_EMB_DIM,
            hidden_dim: DEFAULT_CHARLM_HIDDEN_DIM,
            num_layers: DEFAULT_CHARLM_NUM_LAYERS,
            dropout: DEFAULT_CHARLM_DROPOUT,
            rec_dropout: 0.0,
            vocab_cutoff: DEFAULT_CHARLM_VOCAB_CUTOFF,
            sequence_length: DEFAULT_CHARLM_SEQ_LEN,
            batch_size: DEFAULT_CHARLM_BATCH_SIZE,
            optimizer: OptimizerConfig::new("adam", DEFAULT_CHARLM_LR),
            lr_schedule: LrScheduleConfig::ReduceOnPlateau {
                mode: PlateauMode::Min,
                factor: 0.25,
                patience: 1,
                cooldown: 0,
                threshold: 0.0,
                min_lr: 1e-5,
            },
            training,
            checkpoint_strategy: CheckpointingStrategy::default(),
            device: "cpu".to_string(),
        }
    }

    /// Sets embedding and hidden dimensions.
    pub const fn with_dims(mut self, emb_dim: usize, hidden_dim: usize) -> Self {
        self.emb_dim = emb_dim;
        self.hidden_dim = hidden_dim;
        self
    }

    /// Sets stacked LSTM layer count.
    pub const fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Sets dropout probabilities.
    pub const fn with_dropout(mut self, dropout: f64, rec_dropout: f64) -> Self {
        self.dropout = dropout;
        self.rec_dropout = rec_dropout;
        self
    }

    /// Sets character vocabulary minimum frequency cutoff.
    pub const fn with_vocab_cutoff(mut self, cutoff: usize) -> Self {
        self.vocab_cutoff = cutoff;
        self
    }

    /// Sets character chunk length and batch size.
    pub const fn with_sequence_and_batch(
        mut self,
        sequence_length: usize,
        batch_size: usize,
    ) -> Self {
        self.sequence_length = sequence_length;
        self.batch_size = batch_size;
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

    /// Validates trainer hyperparameters, returning `E510` on error.
    pub fn validate(&self) -> Result<()> {
        if self.emb_dim == 0 || self.hidden_dim == 0 || self.num_layers == 0 {
            return Err(StanzaError::training(
                "CharLmTrainerConfig requires positive emb_dim, hidden_dim, and num_layers",
            ));
        }
        if self.sequence_length == 0 {
            return Err(StanzaError::training(
                "CharLmTrainerConfig::sequence_length must be >= 1",
            ));
        }
        if self.batch_size == 0 {
            return Err(StanzaError::training(
                "CharLmTrainerConfig::batch_size must be >= 1",
            ));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::training(format!(
                "CharLmTrainerConfig::dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if !self.rec_dropout.is_finite() || !(0.0..1.0).contains(&self.rec_dropout) {
            return Err(StanzaError::training(format!(
                "CharLmTrainerConfig::rec_dropout must be in [0.0, 1.0), got {}",
                self.rec_dropout
            )));
        }
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// Builds a deterministic layer-2 [`CharVocab`] from plain-text corpus strings.
///
/// Sorts characters by descending frequency with lexicographical tie-breaking,
/// filters entries below `cutoff`, and guarantees boundary characters `CHARLM_START` (`"\n"`)
/// and `CHARLM_END` (`" "`) are present.
///
/// # Errors
///
/// Returns [`StanzaError::Dataset`] (`E511`) if `texts` has no non-empty text.
pub fn build_charlm_vocab(texts: &[String], lang: &str, cutoff: usize) -> Result<CharVocab> {
    // DD:DQ-219 — Builds frequency-sorted CharVocab with deterministic lexicographical tie-break and boundary chars.
    let mut counts: BTreeMap<char, usize> = BTreeMap::new();
    let mut total_chars = 0usize;
    for text in texts {
        for ch in text.chars() {
            *counts.entry(ch).or_insert(0) += 1;
            total_chars = total_chars.saturating_add(1);
        }
    }
    if total_chars == 0 {
        return Err(StanzaError::dataset(
            "cannot build CharLm vocabulary from empty text corpus",
        ));
    }

    let start_ch = CHARLM_START.chars().next().unwrap_or('\n');
    let end_ch = CHARLM_END.chars().next().unwrap_or(' ');
    let min_count = cutoff.max(1);
    counts.entry(start_ch).or_insert(min_count);
    counts.entry(end_ch).or_insert(min_count);

    let mut ranked: Vec<(char, usize)> = counts
        .into_iter()
        .filter(|&(ch, cnt)| cnt >= min_count || ch == start_ch || ch == end_ch)
        .collect();
    ranked.sort_by_key(|&(ch, cnt)| (Reverse(cnt), ch));

    let units: Vec<String> = ranked.into_iter().map(|(ch, _)| ch.to_string()).collect();
    let base = Vocab::from_units(&units, lang, false);
    Ok(CharVocab::from_vocab(base))
}

/// Single contiguous sequence chunk pairing input character IDs with 1-step right-shifted targets.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CharLmSequenceSample {
    /// Input character IDs of length `L >= 1`.
    pub input_ids: Vec<usize>,
    /// Target next-character IDs of length `L`.
    pub target_ids: Vec<usize>,
}

/// Character-stream chunk dataset for forward or backward [`CharLm`] training and evaluation.
#[derive(Debug, Clone)]
pub struct CharLmDataset {
    samples: Vec<CharLmSequenceSample>,
    direction: CharLmDirection,
    sequence_length: usize,
}

impl CharLmDataset {
    /// Builds a [`CharLmDataset`] from plain-text documents using `vocab`, `direction`, and `sequence_length`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Dataset`] (`E511`) if `sequence_length == 0` or the encoded stream
    /// contains fewer than 2 characters.
    pub fn from_texts(
        texts: &[String],
        vocab: &CharVocab,
        direction: CharLmDirection,
        sequence_length: usize,
    ) -> Result<Self> {
        if sequence_length == 0 {
            return Err(StanzaError::dataset(
                "CharLmDataset requires sequence_length >= 1",
            ));
        }

        let start_ch = CHARLM_START.chars().next().unwrap_or('\n');
        let end_ch = CHARLM_END.chars().next().unwrap_or(' ');
        let start_id = vocab.char2id(start_ch);
        let end_id = vocab.char2id(end_ch);

        let mut stream: Vec<usize> = Vec::new();
        for text in texts {
            if text.is_empty() {
                continue;
            }
            stream.push(start_id);
            match direction {
                CharLmDirection::Forward => {
                    for ch in text.chars() {
                        stream.push(vocab.char2id(ch));
                    }
                }
                CharLmDirection::Backward => {
                    for ch in text.chars().rev() {
                        stream.push(vocab.char2id(ch));
                    }
                }
                _ => {
                    for ch in text.chars() {
                        stream.push(vocab.char2id(ch));
                    }
                }
            }
            stream.push(end_id);
        }

        if stream.len() < 2 {
            return Err(StanzaError::dataset(
                "CharLmDataset requires at least 2 characters in the encoded stream",
            ));
        }

        let mut samples = Vec::new();
        let mut pos = 0usize;
        while pos + 1 < stream.len() {
            let chunk_len = sequence_length.min(stream.len() - 1 - pos);
            let input_ids = stream[pos..pos + chunk_len].to_vec();
            let target_ids = stream[pos + 1..pos + 1 + chunk_len].to_vec();
            samples.push(CharLmSequenceSample {
                input_ids,
                target_ids,
            });
            pos += chunk_len;
        }

        Ok(Self {
            samples,
            direction,
            sequence_length,
        })
    }

    /// Returns the direction of this dataset.
    pub const fn direction(&self) -> CharLmDirection {
        self.direction
    }

    /// Returns the configured chunk `sequence_length`.
    pub const fn sequence_length(&self) -> usize {
        self.sequence_length
    }
}

impl Dataset<CharLmSequenceSample> for CharLmDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<CharLmSequenceSample> {
        self.samples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "CharLmDataset index {index} out of bounds for length {}",
                self.samples.len()
            ))
        })
    }
}

/// Collated padded batch consumed by [`CharLm`] training and evaluation steps.
#[derive(Debug, Clone)]
pub struct CharLmBatch {
    input_ids: Vec<u32>,
    target_ids: Vec<i64>,
    lengths: Vec<usize>,
    batch_size: usize,
    max_len: usize,
    num_tokens: usize,
}

/// Collates [`CharLmSequenceSample`] items into length-sorted padded [`CharLmBatch`] tensors.
#[derive(Debug, Clone, Copy)]
pub struct CharLmBatcher {
    pad_id: u32,
}

impl CharLmBatcher {
    /// Creates a [`CharLmBatcher`] using `pad_id` for right-padding shorter chunks.
    pub const fn new(pad_id: usize) -> Self {
        Self {
            pad_id: pad_id as u32,
        }
    }
}

impl Batcher<CharLmSequenceSample, CharLmBatch> for CharLmBatcher {
    fn batch(
        &self,
        mut items: Vec<CharLmSequenceSample>,
        _device: &ComputeDevice,
    ) -> Result<CharLmBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("CharLmBatcher received empty batch"));
        }
        items.sort_by_key(|s| Reverse(s.input_ids.len()));

        let batch_size = items.len();
        let max_len = items[0].input_ids.len();
        let mut input_ids = vec![self.pad_id; batch_size * max_len];
        let mut target_ids = vec![IGNORE_TARGET_ID; batch_size * max_len];
        let mut lengths = Vec::with_capacity(batch_size);
        let mut num_tokens = 0usize;

        for (b, sample) in items.iter().enumerate() {
            let len = sample.input_ids.len();
            lengths.push(len);
            num_tokens = num_tokens.saturating_add(len);
            for t in 0..len {
                input_ids[b * max_len + t] = sample.input_ids[t] as u32;
                target_ids[b * max_len + t] = sample.target_ids[t] as i64;
            }
        }

        Ok(CharLmBatch {
            input_ids,
            target_ids,
            lengths,
            batch_size,
            max_len,
            num_tokens,
        })
    }
}

/// Strongly typed training report returned by [`CharLmTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CharLmTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Trained model direction (`Forward` or `Backward`).
    pub direction: CharLmDirection,
    /// Character vocabulary size.
    pub vocab_size: usize,
    /// Best validation negative log-likelihood observed across epochs, if validation ran.
    pub best_eval_nll: Option<f64>,
    /// Validation Perplexity (`exp(best_eval_nll)`), if validation ran.
    pub best_perplexity: Option<f64>,
    /// Path to the persisted `best/` canonical `safetensors` bundle, if `output_dir` was supplied.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableCharLm {
    model: CharLm,
    store: ParamStore,
}

impl TrainableCharLm {
    fn export_charlm_checkpoint(&self) -> Result<Checkpoint> {
        let cfg = self.model.config();
        let mut mv = MultiVocab::new();
        mv.insert("char", VocabEntry::Char(self.model.vocab().clone()));
        let metadata = CheckpointMetadata::new()
            .with_model_kind("charlm")
            .with_config_entry("char_emb_dim", CheckpointValue::Int(cfg.emb_dim as i64))
            .with_config_entry(
                "char_hidden_dim",
                CheckpointValue::Int(cfg.hidden_dim as i64),
            )
            .with_config_entry(
                "char_num_layers",
                CheckpointValue::Int(cfg.num_layers as i64),
            )
            .with_config_entry("char_dropout", CheckpointValue::Float(cfg.dropout))
            .with_config_entry("char_rec_dropout", CheckpointValue::Float(cfg.rec_dropout))
            .with_extra_entry(
                "is_forward_lm",
                CheckpointValue::Bool(cfg.direction.is_forward()),
            );
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(metadata)
            .with_vocab(mv);
        for (name, tensor) in self.store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        Ok(ckpt)
    }

    fn compute_loss(
        &self,
        batch: &CharLmBatch,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dev = self.store.device();
        let chars =
            Tensor::from_slice_u32(&batch.input_ids, [batch.batch_size, batch.max_len], dev)?;
        let (logits, _state) =
            self.model
                .forward_logits(&chars, &batch.lengths, None, mode, rng)?;
        let vocab_size = self.model.vocab().len();
        let flat_logits = logits.reshape([batch.batch_size * batch.max_len, vocab_size])?;
        cross_entropy_with_ignore(&flat_logits, &batch.target_ids, IGNORE_TARGET_ID)
    }
}

impl TrainableModel for TrainableCharLm {
    fn param_store(&self) -> &ParamStore {
        &self.store
    }

    fn model_kind(&self) -> &str {
        "charlm"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        self.export_charlm_checkpoint()
    }
}

impl TrainStep<CharLmBatch> for TrainableCharLm {
    fn train_step(
        &self,
        batch: &CharLmBatch,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let loss = self.compute_loss(batch, mode, rng)?;
        Ok(TrainStepOutput::new(loss, batch.num_tokens))
    }
}

impl EvalStep<CharLmBatch> for TrainableCharLm {
    fn eval_step(&self, batch: &CharLmBatch, mode: ExecutionMode) -> Result<EvalStepOutput> {
        let loss_tensor = self.compute_loss(batch, mode, None)?;
        let out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.num_tokens)?;
        let ppl = out.loss.clamp(-50.0, 50.0).exp();
        Ok(out.with_metric("perplexity", ppl))
    }
}

/// High-level forward/backward character language model trainer built on [`crate::engine::TrainingEngine`].
#[derive(Debug, Clone)]
pub struct CharLmTrainer {
    config: CharLmTrainerConfig,
    vocab: Option<CharVocab>,
}

impl CharLmTrainer {
    /// Creates a validated [`CharLmTrainer`].
    pub fn new(config: CharLmTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            vocab: None,
        })
    }

    /// Injects a pre-built [`CharVocab`] instead of deriving one from the training corpus.
    pub fn with_vocab(mut self, vocab: CharVocab) -> Self {
        self.vocab = Some(vocab);
        self
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &CharLmTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`CharLm`] from `train_texts` and optional `dev_texts`.
    pub fn train(
        &self,
        train_texts: &[String],
        dev_texts: Option<&[String]>,
        output_dir: Option<&Path>,
    ) -> Result<(CharLm, CharLmTrainingReport)> {
        self.train_or_resume_with_callbacks(train_texts, dev_texts, output_dir, None, Vec::new())
    }

    /// Trains or losslessly resumes a [`CharLm`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_texts: &[String],
        dev_texts: Option<&[String]>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(CharLm, CharLmTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_texts,
            dev_texts,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a [`CharLm`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_texts: &[String],
        dev_texts: Option<&[String]>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(CharLm, CharLmTrainingReport)> {
        // DD:DQ-219 — Executes CharLm training via Burn-to-Candle TrainingEngine and persists CharLm::load-compatible best/ bundle.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let vocab = match &self.vocab {
            Some(v) => v.clone(),
            None => build_charlm_vocab(train_texts, &self.config.lang, self.config.vocab_cutoff)?,
        };

        let train_ds = Arc::new(CharLmDataset::from_texts(
            train_texts,
            &vocab,
            self.config.direction,
            self.config.sequence_length,
        )?);
        let pad_id = vocab.char2id(CHARLM_END.chars().next().unwrap_or(' '));
        let batcher = CharLmBatcher::new(pad_id);

        let train_loader = DataLoader::new(
            train_ds,
            batcher,
            DataLoaderConfig::new(self.config.batch_size)
                .with_shuffle(true)
                .with_seed(self.config.training.seed),
            device.clone(),
        )?;

        let eval_loader_owned = match dev_texts {
            Some(texts) => {
                let dev_ds = Arc::new(CharLmDataset::from_texts(
                    texts,
                    &vocab,
                    self.config.direction,
                    self.config.sequence_length,
                )?);
                Some(DataLoader::new(
                    dev_ds,
                    batcher,
                    DataLoaderConfig::new(self.config.batch_size).with_shuffle(false),
                    device.clone(),
                )?)
            }
            None => None,
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<CharLmBatch>> = eval_loader_owned
            .as_ref()
            .map(|l| l as &dyn EpochDataLoader<CharLmBatch>);

        let model_cfg = CharLmConfig::new(vocab.len(), self.config.emb_dim, self.config.hidden_dim)
            .with_num_layers(self.config.num_layers)
            .with_dropout(self.config.dropout)
            .with_rec_dropout(self.config.rec_dropout)
            .with_direction(self.config.direction)
            .with_decoder(true);

        let store = ParamStore::new(device.clone(), DType::F32);
        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let charlm = CharLm::new(&store.scope(""), model_cfg, vocab.clone(), &mut init_rng)?;
        let trainable = TrainableCharLm {
            model: charlm,
            store,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;

        let mut train_cfg = self.config.training.clone();
        train_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        let mut engine = build_training_engine(
            train_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;

        let report = engine.fit_or_resume(
            &trainable,
            optimizer.as_mut(),
            Some(scheduler.as_mut()),
            &train_loader,
            eval_loader_ref,
            resume_from,
        )?;

        let best_bundle_dir = output_dir.map(|d| d.join("best"));
        let final_model = if let Some(ref best_dir) = best_bundle_dir
            && best_dir.exists()
        {
            let load_opts = CheckpointLoadOptions::new().with_device(device.clone());
            CharLm::load(best_dir, &load_opts)?
        } else {
            let ckpt = trainable.export_charlm_checkpoint()?;
            CharLm::from_checkpoint(&ckpt, &device)?
        };

        let best_eval_nll = if eval_loader_owned.is_some() {
            report.best_metric.or(report.final_eval_loss)
        } else {
            None
        };
        let best_perplexity = best_eval_nll.map(|nll| nll.clamp(-50.0, 50.0).exp());

        let summary = CharLmTrainingReport {
            training: report,
            direction: self.config.direction,
            vocab_size: vocab.len(),
            best_eval_nll,
            best_perplexity,
            best_bundle_dir,
        };

        Ok((final_model, summary))
    }
}

pub(crate) fn cross_entropy_with_ignore(
    logits: &Tensor,
    targets: &[i64],
    ignore_index: i64,
) -> Result<Tensor> {
    let log_probs = logits.log_softmax(1)?;
    nll_loss_with_ignore(&log_probs, targets, ignore_index)
}

pub(crate) fn nll_loss_with_ignore(
    log_probs: &Tensor,
    targets: &[i64],
    ignore_index: i64,
) -> Result<Tensor> {
    let dims = log_probs.dims();
    if dims.len() != 2 {
        return Err(StanzaError::training(format!(
            "nll_loss expects 2-D log_probs [N, C], got shape {}",
            log_probs.shape()
        )));
    }
    let (n, c) = (dims[0], dims[1]);
    if targets.len() != n {
        return Err(StanzaError::training(format!(
            "nll_loss target length ({}) does not match log_probs rows ({n})",
            targets.len()
        )));
    }

    let mut valid_rows: Vec<u32> = Vec::with_capacity(n);
    let mut valid_classes: Vec<u32> = Vec::with_capacity(n);
    for (row_idx, &t) in targets.iter().enumerate() {
        if t == ignore_index {
            continue;
        }
        if t < 0 || (t as usize) >= c {
            return Err(StanzaError::training(format!(
                "nll_loss target {t} out of bounds for {c} classes"
            )));
        }
        valid_rows.push(row_idx as u32);
        valid_classes.push(t as u32);
    }

    let dev = log_probs.device();
    if valid_rows.is_empty() {
        return Tensor::zeros([], log_probs.dtype(), &dev);
    }

    let valid_count = valid_rows.len();
    let row_idx_t = Tensor::from_slice_u32(&valid_rows, [valid_count], &dev)?;
    let selected = log_probs.index_select(&row_idx_t, 0)?;
    let cls_idx_t = Tensor::from_slice_u32(&valid_classes, [valid_count, 1], &dev)?;
    let gathered = selected.gather(&cls_idx_t, 1)?;
    let neg = gathered.neg()?;
    neg.mean_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn charlm_trainer_types_are_send_and_sync() {
        assert_send_sync::<CharLmTrainerConfig>();
        assert_send_sync::<CharLmSequenceSample>();
        assert_send_sync::<CharLmDataset>();
        assert_send_sync::<CharLmBatch>();
        assert_send_sync::<CharLmBatcher>();
        assert_send_sync::<CharLmTrainer>();
        assert_send_sync::<CharLmTrainingReport>();
    }

    #[test]
    fn charlm_trains_decreases_loss_resumes_identically_and_loads_with_charlm_load() {
        let base_dir =
            std::env::temp_dir().join(format!("stanza_charlm_trainer_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let full_dir = base_dir.join("full");
        let split_dir = base_dir.join("split");

        let train_texts = vec![
            "abababababababababababab".to_string(),
            "abababababababababababab".to_string(),
        ];
        let dev_texts = vec!["abababababab".to_string()];

        // 1. Continuous 4-epoch Forward CharLm run.
        let cfg_full = CharLmTrainerConfig::new("en", CharLmDirection::Forward)
            .with_dims(8, 12)
            .with_num_layers(1)
            .with_dropout(0.0, 0.0)
            .with_sequence_and_batch(8, 2)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(4).with_seed(17))
            .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);

        let trainer_full = CharLmTrainer::new(cfg_full.clone()).unwrap();
        let (model_full, rep_full) = trainer_full
            .train(&train_texts, Some(&dev_texts), Some(&full_dir))
            .unwrap();

        assert_eq!(rep_full.training.completed_epochs, 4);
        assert!(rep_full.best_perplexity.unwrap().is_finite());
        let first_loss = rep_full.training.history[0].train_loss;
        let last_loss = rep_full.training.history[3].train_loss;
        assert!(
            last_loss < first_loss,
            "expected CharLm loss decrease: first={first_loss}, last={last_loss}"
        );

        // Verify saved best/ bundle loads directly via layer-5 CharLm::load and produces hidden reps.
        let best_dir = rep_full.best_bundle_dir.as_ref().unwrap();
        let reloaded = CharLm::load(best_dir, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(reloaded.direction(), CharLmDirection::Forward);
        assert_eq!(reloaded.hidden_dim(), 12);
        let reps = reloaded
            .hidden_representations(
                &[vec!["ab".to_string(), "ba".to_string()]],
                ExecutionMode::Eval,
            )
            .unwrap();
        assert_eq!(reps[0].dims(), &[2, 12]);
        assert_eq!(model_full.vocab().len(), reloaded.vocab().len());

        // 2. Interrupt at epoch 2 and resume through epoch 4 -> bit-exact trajectory match.
        let mut cfg_part1 = cfg_full.clone();
        cfg_part1.training.max_epochs = 2;
        let trainer_p1 = CharLmTrainer::new(cfg_part1).unwrap();
        let (_m1, rep_p1) = trainer_p1
            .train(&train_texts, Some(&dev_texts), Some(&split_dir))
            .unwrap();
        assert_eq!(rep_p1.training.completed_epochs, 2);

        let snap2 = split_dir.join("checkpoints").join("epoch_000002");
        let trainer_p2 = CharLmTrainer::new(cfg_full).unwrap();
        let (_m2, rep_p2) = trainer_p2
            .train_or_resume(
                &train_texts,
                Some(&dev_texts),
                Some(&split_dir),
                Some(&snap2),
            )
            .unwrap();

        assert_eq!(rep_p2.training.history.len(), 2);
        for (a, b) in rep_full.training.history[2..]
            .iter()
            .zip(rep_p2.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.eval_loss.map(f64::to_bits), b.eval_loss.map(f64::to_bits));
        }

        // 3. Backward CharLm also trains and reloads cleanly.
        let cfg_bwd = CharLmTrainerConfig::new("en", CharLmDirection::Backward)
            .with_dims(8, 12)
            .with_dropout(0.0, 0.0)
            .with_sequence_and_batch(8, 2)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(2).with_seed(23));
        let (bwd_model, bwd_rep) = CharLmTrainer::new(cfg_bwd)
            .unwrap()
            .train(&train_texts, None, None)
            .unwrap();
        assert_eq!(bwd_model.direction(), CharLmDirection::Backward);
        assert_eq!(bwd_rep.direction, CharLmDirection::Backward);

        // 4. Empty input rejected with E511.
        let err = build_charlm_vocab(&[], "en", 1).unwrap_err();
        assert_eq!(err.code(), "E511");

        let _ = std::fs::remove_dir_all(&base_dir);
    }
}
