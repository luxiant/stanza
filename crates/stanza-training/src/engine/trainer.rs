//! Burn-inspired training loop engine adapted to Candle's `ParamStore` and `GradStore`.
//!
//! Enforces per-micro-batch autograd graph release for both [`TrainStep`] and [`EvalStep`],
//! deterministic per-step PRNG derivation from [`RngCursor`], gradient accumulation, optional
//! gradient clipping, non-finite gradient policies, LR scheduling, dual checkpointing, and
//! bit-exact resumption.

// DD:DQ-99 — Translates Burn's Learner/TrainStep/ValidStep architecture onto the Candle backend.
// DD:DQ-105 — Updates only requires_grad parameters in ParamStore while preserving frozen weights.
// DD:DQ-106 — Enforces scalar backward(), detached gradients, and deterministic per-step RNG streams.
// DD:DQ-112 — Integrates layer-5 Optimizer::step and OptimizerState resume persistence.
// DD:DQ-113 — Integrates GradAccumulator, clip_gradients, and LrScheduler state round-trip.
// DD:DQ-199 — Reports invalid training configs, zero trainable params, and non-finite grads via E510.
// DD:DQ-200 — Exposes no external concrete types and keeps all traits/configs Send + Sync.
// DD:DQ-203 — Implements TrainableModel, TrainStep, EvalStep, TrainingConfig, and TrainingEngine.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::device::DType;
use stanza_resf_nn::optim::{GradAccumulator, GradClip, LrScheduler, Optimizer, clip_gradients};
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode, Tensor};
use stanza_resf_nn::weights::{Checkpoint, CheckpointFormat, CheckpointMetadata};

use crate::dataset::EpochDataLoader;

use super::checkpoint::{
    CheckpointingStrategy, RngCursor, TrainingCheckpointer, TrainingStateManifest,
};
use super::early_stopping::{EarlyStoppingConfig, EarlyStoppingState, MetricDirection};
use super::metrics::{EpochMetrics, TrainingCallback, TrainingEvent, TrainingReport};

const DEFAULT_MAX_EPOCHS: usize = 10;
const DEFAULT_GRAD_ACCUM_STEPS: usize = 1;
const DEFAULT_SEED: u64 = 42;
const DEFAULT_MONITOR_METRIC: &str = "val_loss";

/// Model contract providing access to its Candle [`ParamStore`] and checkpoint serialization.
pub trait TrainableModel: Send + Sync {
    /// Returns a reference to the model's [`ParamStore`].
    fn param_store(&self) -> &ParamStore;

    /// Returns the logical model kind recorded in saved checkpoint metadata (e.g., `"pos"`).
    fn model_kind(&self) -> &str;

    /// Exports detached parameter snapshots into a canonical `safetensors` bundle [`Checkpoint`].
    fn export_checkpoint(&self) -> Result<Checkpoint> {
        let mut checkpoint = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(CheckpointMetadata::new().with_model_kind(self.model_kind()));
        for (name, tensor) in self.param_store().export_tensors()? {
            checkpoint.insert_tensor(name, tensor);
        }
        Ok(checkpoint)
    }

    /// Loads parameter tensors strictly from `checkpoint` into [`Self::param_store`].
    fn load_checkpoint(&self, checkpoint: &Checkpoint) -> Result<()> {
        let _report = checkpoint.load_into_store(self.param_store(), true)?;
        Ok(())
    }

    /// Optional auxiliary [`ParamStore`] trained jointly with [`Self::param_store`] (e.g., LoRA adapters).
    fn aux_param_store(&self) -> Option<&ParamStore> {
        None
    }

    /// Companion filename written inside `best/` when [`Self::export_aux_checkpoint`] returns `Some`.
    fn aux_best_filename(&self) -> &'static str {
        "bert_lora.safetensors"
    }

    /// Exports detached parameter snapshots for [`Self::aux_param_store`], if present.
    fn export_aux_checkpoint(&self) -> Result<Option<Checkpoint>> {
        let Some(store) = self.aux_param_store() else {
            return Ok(None);
        };
        let mut checkpoint = Checkpoint::new(CheckpointFormat::SafetensorsFile)
            .with_metadata(CheckpointMetadata::new().with_model_kind("bert_lora"));
        for (name, tensor) in store.export_tensors()? {
            checkpoint.insert_tensor(name, tensor);
        }
        Ok(Some(checkpoint))
    }

    /// Loads auxiliary parameter tensors strictly from `checkpoint` into [`Self::aux_param_store`].
    fn load_aux_checkpoint(&self, checkpoint: &Checkpoint) -> Result<()> {
        if let Some(store) = self.aux_param_store() {
            let _report = checkpoint.load_into_store(store, true)?;
        }
        Ok(())
    }
}

/// Output produced by a single training micro-batch forward pass.
#[derive(Debug)]
#[non_exhaustive]
pub struct TrainStepOutput {
    /// Differentiable 0-D scalar float loss tensor used for `backward()`.
    pub loss: Tensor,
    /// Number of logical items represented by this micro-batch (used for weighted averaging).
    pub num_items: usize,
    /// Optional detached CPU scalar metrics for this micro-batch.
    pub metrics: BTreeMap<String, f64>,
}

impl TrainStepOutput {
    /// Creates a [`TrainStepOutput`] from a scalar `loss` tensor and `num_items` count.
    pub fn new(loss: Tensor, num_items: usize) -> Self {
        Self {
            loss,
            num_items,
            metrics: BTreeMap::new(),
        }
    }

    /// Inserts a detached scalar metric into [`Self::metrics`].
    pub fn with_metric(mut self, name: impl Into<String>, value: f64) -> Self {
        self.metrics.insert(name.into(), value);
        self
    }
}

/// Detached CPU-only output produced by a single validation micro-batch.
///
/// Stores only scalar `f64` metrics so no Candle autograd graph can persist across evaluation steps.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EvalStepOutput {
    /// Detached scalar evaluation loss for this batch.
    pub loss: f64,
    /// Number of logical items represented by this batch.
    pub num_items: usize,
    /// Additional scalar evaluation metrics in deterministic key order.
    pub metrics: BTreeMap<String, f64>,
}

impl EvalStepOutput {
    /// Creates an [`EvalStepOutput`] from an already extracted scalar `loss` and `num_items`.
    pub fn new(loss: f64, num_items: usize) -> Self {
        Self {
            loss,
            num_items,
            metrics: BTreeMap::new(),
        }
    }

    /// Extracts a detached scalar loss from `loss_tensor`, immediately severing any autograd graph.
    pub fn from_loss_tensor(loss_tensor: &Tensor, num_items: usize) -> Result<Self> {
        let detached = loss_tensor.detach();
        let scalar = extract_scalar_f64(&detached)?;
        Ok(Self::new(scalar, num_items))
    }

    /// Inserts a scalar metric into [`Self::metrics`].
    pub fn with_metric(mut self, name: impl Into<String>, value: f64) -> Self {
        self.metrics.insert(name.into(), value);
        self
    }
}

/// Forward training step contract parameterized by batch type `B`.
pub trait TrainStep<B>: TrainableModel {
    /// Runs one forward micro-batch in `mode` using an optional deterministic PRNG stream.
    fn train_step(
        &self,
        batch: &B,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput>;
}

/// Forward validation step contract parameterized by batch type `B`.
pub trait EvalStep<B>: TrainableModel {
    /// Runs one evaluation micro-batch in `mode` and returns detached CPU metrics.
    fn eval_step(&self, batch: &B, mode: ExecutionMode) -> Result<EvalStepOutput>;
}

/// Policy applied when a micro-batch loss or gradient contains `NaN` or `Inf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NonFiniteGradPolicy {
    /// Abort immediately with [`StanzaError::Training`] (`E510`) without mutating weights.
    #[default]
    FailFast,
    /// Discard the current accumulation window and skip the optimizer update cleanly.
    SkipStep,
}

/// Schedule controlling how often validation runs during training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "interval", rename_all = "snake_case")]
#[non_exhaustive]
pub enum EvalInterval {
    /// Run evaluation at the end of every epoch.
    #[default]
    EveryEpoch,
    /// Run evaluation every `n` completed epochs (`n >= 1`).
    EveryNEpochs(usize),
    /// Run evaluation every `n` optimizer steps (`n >= 1`).
    EveryNSteps(u64),
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline examples to TrainingConfig and TrainingEngine.
/// Configuration controlling [`TrainingEngine`] execution, regularization, and scheduling.
///
/// # Errors
///
/// [`TrainingConfig::validate`] returns [`StanzaError::Training`] (`E510`) if `max_epochs == 0`,
/// `grad_accum_steps == 0`, `monitor_metric` is empty, or early-stopping bounds are invalid.
///
/// # Thread Safety
///
/// `TrainingConfig` is `Clone + Send + Sync + Serialize + Deserialize`.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_training::TrainingConfig;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let cfg = TrainingConfig::new(5).with_seed(42);
/// cfg.validate()?;
/// assert_eq!(cfg.max_epochs, 5);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrainingConfig {
    /// Maximum number of epochs to execute (`>= 1`).
    pub max_epochs: usize,
    /// Number of micro-batches accumulated before each optimizer step (`>= 1`).
    pub grad_accum_steps: usize,
    /// When `true`, divides accumulated gradients by the micro-batch count before stepping.
    pub average_accumulated_grads: bool,
    /// Optional gradient clipping strategy applied prior to [`Optimizer::step`].
    #[serde(default, with = "grad_clip_serde")]
    pub grad_clip: Option<GradClip>,
    /// Handling policy for non-finite losses or gradients (default: [`NonFiniteGradPolicy::FailFast`]).
    pub non_finite_policy: NonFiniteGradPolicy,
    /// Validation execution cadence (default: [`EvalInterval::EveryEpoch`]).
    pub eval_interval: EvalInterval,
    /// Metric name monitored for best-model tracking (default: `"val_loss"`).
    pub monitor_metric: String,
    /// Optimization direction for [`Self::monitor_metric`] (default: [`MetricDirection::Minimize`]).
    pub monitor_direction: MetricDirection,
    /// Optional patience-based early stopping configuration.
    pub early_stopping: Option<EarlyStoppingConfig>,
    /// Root seed persisted in [`RngCursor`] for bit-exact step PRNG derivation.
    pub seed: u64,
    /// When `true`, steps the LR scheduler on evaluation with `Some(monitored_metric)` (e.g., `ReduceOnPlateauLr`).
    /// When `false`, steps the LR scheduler on every optimizer step with `None`.
    pub step_scheduler_on_eval: bool,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            max_epochs: DEFAULT_MAX_EPOCHS,
            grad_accum_steps: DEFAULT_GRAD_ACCUM_STEPS,
            average_accumulated_grads: true,
            grad_clip: None,
            non_finite_policy: NonFiniteGradPolicy::FailFast,
            eval_interval: EvalInterval::EveryEpoch,
            monitor_metric: DEFAULT_MONITOR_METRIC.to_string(),
            monitor_direction: MetricDirection::Minimize,
            early_stopping: None,
            seed: DEFAULT_SEED,
            step_scheduler_on_eval: false,
        }
    }
}

impl TrainingConfig {
    /// Creates a [`TrainingConfig`] targeting `max_epochs` with standard defaults.
    pub fn new(max_epochs: usize) -> Self {
        Self {
            max_epochs,
            ..Self::default()
        }
    }

    /// Sets [`Self::grad_accum_steps`].
    pub const fn with_grad_accum_steps(mut self, steps: usize) -> Self {
        self.grad_accum_steps = steps;
        self
    }

    /// Sets [`Self::average_accumulated_grads`].
    pub const fn with_average_accumulated_grads(mut self, average: bool) -> Self {
        self.average_accumulated_grads = average;
        self
    }

    /// Sets [`Self::grad_clip`].
    pub const fn with_grad_clip(mut self, clip: Option<GradClip>) -> Self {
        self.grad_clip = clip;
        self
    }

    /// Sets [`Self::non_finite_policy`].
    pub const fn with_non_finite_policy(mut self, policy: NonFiniteGradPolicy) -> Self {
        self.non_finite_policy = policy;
        self
    }

    /// Sets [`Self::eval_interval`].
    pub const fn with_eval_interval(mut self, interval: EvalInterval) -> Self {
        self.eval_interval = interval;
        self
    }

    /// Sets [`Self::monitor_metric`] and [`Self::monitor_direction`].
    pub fn with_monitor(
        mut self,
        metric_name: impl Into<String>,
        direction: MetricDirection,
    ) -> Self {
        self.monitor_metric = metric_name.into();
        self.monitor_direction = direction;
        self
    }

    /// Sets [`Self::early_stopping`].
    pub fn with_early_stopping(mut self, config: Option<EarlyStoppingConfig>) -> Self {
        self.early_stopping = config;
        self
    }

    /// Sets [`Self::seed`].
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets [`Self::step_scheduler_on_eval`].
    pub const fn with_step_scheduler_on_eval(mut self, on_eval: bool) -> Self {
        self.step_scheduler_on_eval = on_eval;
        self
    }

    /// Validates all training hyperparameters, returning [`StanzaError::Training`] (`E510`) on error.
    pub fn validate(&self) -> Result<()> {
        if self.max_epochs == 0 {
            return Err(StanzaError::training(
                "TrainingConfig::max_epochs must be >= 1",
            ));
        }
        if self.grad_accum_steps == 0 {
            return Err(StanzaError::training(
                "TrainingConfig::grad_accum_steps must be >= 1",
            ));
        }
        match self.eval_interval {
            EvalInterval::EveryEpoch => {}
            EvalInterval::EveryNEpochs(0) => {
                return Err(StanzaError::training(
                    "EvalInterval::EveryNEpochs requires interval >= 1",
                ));
            }
            EvalInterval::EveryNSteps(0) => {
                return Err(StanzaError::training(
                    "EvalInterval::EveryNSteps requires interval >= 1",
                ));
            }
            EvalInterval::EveryNEpochs(_) | EvalInterval::EveryNSteps(_) => {}
        }
        if self.monitor_metric.trim().is_empty() {
            return Err(StanzaError::training(
                "TrainingConfig::monitor_metric must not be empty",
            ));
        }
        if let Some(es) = &self.early_stopping {
            es.validate()?;
        }
        Ok(())
    }
}

/// Core training loop orchestrator executing deterministic epochs over Candle-backed models.
///
/// Coordinates [`TrainStep`] and [`EvalStep`] execution, gradient accumulation and clipping,
/// non-finite gradient guards, [`TrainingCheckpointer`] persistence, and early stopping.
///
/// # Errors
///
/// [`TrainingEngine::new`] and [`TrainingEngine::fit_or_resume`] return
/// [`StanzaError::Training`] (`E510`) on invalid configurations, non-finite losses under
/// [`NonFiniteGradPolicy::FailFast`], or snapshot resume mismatches.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Unifies per-task PyTorch training loops behind a single deterministic engine with
/// bit-exact `RngCursor` resume semantics.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_training::{TrainingConfig, TrainingEngine};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let engine = TrainingEngine::new(TrainingConfig::new(3).with_seed(7))?;
/// assert_eq!(engine.config().max_epochs, 3);
/// # Ok(())
/// # }
/// ```
pub struct TrainingEngine {
    config: TrainingConfig,
    checkpointer: Option<TrainingCheckpointer>,
    callbacks: Vec<Box<dyn TrainingCallback>>,
}

impl TrainingEngine {
    /// Creates a validated [`TrainingEngine`], rejecting invalid configurations with `E510`.
    pub fn new(config: TrainingConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            checkpointer: None,
            callbacks: Vec::new(),
        })
    }

    /// Attaches a [`TrainingCheckpointer`] for `best/` bundles and resumable `checkpoints/`.
    pub fn with_checkpointer(mut self, checkpointer: TrainingCheckpointer) -> Self {
        self.checkpointer = Some(checkpointer);
        self
    }

    /// Registers a [`TrainingCallback`] invoked on every [`TrainingEvent`].
    pub fn with_callback(mut self, callback: Box<dyn TrainingCallback>) -> Self {
        self.callbacks.push(callback);
        self
    }

    /// Returns the active [`TrainingConfig`].
    pub fn config(&self) -> &TrainingConfig {
        &self.config
    }

    /// Runs a fresh training loop from epoch 1 through `config.max_epochs`.
    pub fn fit<M, B>(
        &mut self,
        model: &M,
        optimizer: &mut dyn Optimizer,
        scheduler: Option<&mut dyn LrScheduler>,
        train_loader: &dyn EpochDataLoader<B>,
        eval_loader: Option<&dyn EpochDataLoader<B>>,
    ) -> Result<TrainingReport>
    where
        M: TrainStep<B> + EvalStep<B>,
    {
        self.fit_or_resume(model, optimizer, scheduler, train_loader, eval_loader, None)
    }

    /// Runs training from scratch or resumes losslessly from `resume_from` snapshot directory.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Training`] (`E510`) if the configuration is invalid, the model has
    /// zero trainable parameters, or a non-finite loss/gradient triggers `FailFast`.
    pub fn fit_or_resume<M, B>(
        &mut self,
        model: &M,
        optimizer: &mut dyn Optimizer,
        scheduler: Option<&mut dyn LrScheduler>,
        train_loader: &dyn EpochDataLoader<B>,
        eval_loader: Option<&dyn EpochDataLoader<B>>,
        resume_from: Option<&Path>,
    ) -> Result<TrainingReport>
    where
        M: TrainStep<B> + EvalStep<B>,
    {
        self.fit_or_resume_with_aux(
            model,
            optimizer,
            scheduler,
            None,
            None,
            train_loader,
            eval_loader,
            resume_from,
        )
    }

    /// Runs training or resumes with an optional auxiliary optimizer and scheduler for joint
    /// differential fine-tuning of [`TrainableModel::aux_param_store`] (such as `bert_lora`).
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Training`] (`E510`) if the configuration is invalid, total trainable
    /// parameters are zero, an auxiliary optimizer is supplied without an auxiliary `ParamStore`,
    /// or a non-finite loss/gradient triggers `FailFast`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_or_resume_with_aux<M, B>(
        &mut self,
        model: &M,
        optimizer: &mut dyn Optimizer,
        mut scheduler: Option<&mut dyn LrScheduler>,
        mut aux_optimizer: Option<&mut dyn Optimizer>,
        mut aux_scheduler: Option<&mut dyn LrScheduler>,
        train_loader: &dyn EpochDataLoader<B>,
        eval_loader: Option<&dyn EpochDataLoader<B>>,
        resume_from: Option<&Path>,
    ) -> Result<TrainingReport>
    where
        M: TrainStep<B> + EvalStep<B>,
    {
        // DD:DQ-203 — Validates config and rejects zero trainable parameters with E510 upfront.
        // DD:DQ-216 — Supports optional auxiliary ParamStore (e.g., LoRA) with differential optimizer and companion best/ save.
        self.config.validate()?;
        let primary_trainable = model.param_store().trainable_param_count()?;
        let aux_trainable = match model.aux_param_store() {
            Some(store) => store.trainable_param_count()?,
            None => {
                if aux_optimizer.is_some() {
                    return Err(StanzaError::training(
                        "auxiliary optimizer supplied for a model without an auxiliary ParamStore",
                    ));
                }
                0
            }
        };
        let trainable_params = primary_trainable.saturating_add(aux_trainable);
        if trainable_params == 0 {
            return Err(StanzaError::training(
                "cannot run TrainingEngine on a model with zero trainable parameters",
            ));
        }

        let mut start_epoch: usize = 1;
        let mut completed_epochs: usize = 0;
        let mut global_step: u64 = optimizer.global_step();
        let mut skipped_non_finite_steps: u64 = 0;
        let mut best_metric: Option<f64> = None;
        let mut best_epoch: Option<usize> = None;
        let mut early_stopping_state = EarlyStoppingState::new();
        let mut base_seed = self.config.seed;
        let mut resumed_from_epoch: Option<usize> = None;

        if let Some(snapshot_dir) = resume_from {
            let device = model.param_store().device();
            let loader_ckptr = match &self.checkpointer {
                Some(ck) => ck.clone(),
                None => TrainingCheckpointer::new(
                    snapshot_dir,
                    CheckpointingStrategy::KeepAll,
                    self.config.monitor_direction,
                )?,
            };
            let snapshot = loader_ckptr.load_snapshot(snapshot_dir, device)?;
            model.load_checkpoint(&snapshot.model_checkpoint)?;
            optimizer.load_state(&snapshot.optimizer_state)?;
            if let (Some(sched), Some(sched_state)) =
                (scheduler.as_deref_mut(), &snapshot.manifest.scheduler_state)
            {
                sched.load_state(sched_state)?;
                optimizer.set_learning_rate(sched.current_lr())?;
            }
            if let Some(aux_ckpt) = &snapshot.aux_checkpoint {
                model.load_aux_checkpoint(aux_ckpt)?;
            }
            if let (Some(aux_opt), Some(aux_opt_state)) =
                (aux_optimizer.as_deref_mut(), &snapshot.aux_optimizer_state)
            {
                aux_opt.load_state(aux_opt_state)?;
            }
            if let (Some(aux_opt), Some(aux_sched), Some(aux_sched_state)) = (
                aux_optimizer.as_deref_mut(),
                aux_scheduler.as_deref_mut(),
                &snapshot.manifest.aux_scheduler_state,
            ) {
                aux_sched.load_state(aux_sched_state)?;
                aux_opt.set_learning_rate(aux_sched.current_lr())?;
            }
            completed_epochs = snapshot.manifest.epoch;
            start_epoch = completed_epochs.saturating_add(1);
            global_step = snapshot.manifest.global_step;
            skipped_non_finite_steps = snapshot.manifest.skipped_non_finite_steps;
            best_metric = snapshot.manifest.best_metric;
            best_epoch = snapshot.manifest.best_epoch;
            early_stopping_state = snapshot.manifest.early_stopping_state;
            base_seed = snapshot.manifest.rng_cursor.base_seed;
            resumed_from_epoch = Some(completed_epochs);
        }

        self.emit(&TrainingEvent::RunStart {
            max_epochs: self.config.max_epochs,
            resumed_from_epoch,
            trainable_params,
        })?;

        let mut history: Vec<EpochMetrics> = Vec::new();
        let mut early_stopped = early_stopping_state.stopped;
        let mut final_train_loss: Option<f64> = None;
        let mut final_eval_loss: Option<f64> = None;

        for epoch in start_epoch..=self.config.max_epochs {
            if early_stopped {
                break;
            }
            self.emit(&TrainingEvent::EpochStart {
                epoch,
                max_epochs: self.config.max_epochs,
            })?;

            let batches = train_loader.load_epoch(epoch as u64)?;
            if batches.is_empty() {
                return Err(StanzaError::dataset(format!(
                    "train loader returned zero batches for epoch {epoch}"
                )));
            }

            let total_micro_batches = batches.len();
            let mut accumulator = GradAccumulator::new();
            let mut accum_loss_sum = 0.0_f64;
            let mut accum_items = 0usize;

            let mut epoch_loss_sum = 0.0_f64;
            let mut epoch_items = 0usize;
            let mut epoch_steps = 0usize;
            let mut epoch_eval_loss: Option<f64> = None;
            let mut epoch_eval_metrics: BTreeMap<String, f64> = BTreeMap::new();
            let mut epoch_is_best = false;

            for (micro_idx, batch) in batches.into_iter().enumerate() {
                // DD:DQ-203 — Runs forward/backward inside an inner scope so Candle autograd tensors drop immediately.
                let (micro_loss, micro_items, micro_grads, loss_is_non_finite) = {
                    let mut step_rng =
                        RngCursor::derive_step_rng(base_seed, epoch, global_step, micro_idx);
                    let output =
                        model.train_step(&batch, ExecutionMode::Train, Some(&mut step_rng))?;
                    let loss_val = extract_scalar_f64(&output.loss)?;
                    let items = output.num_items.max(1);
                    if !loss_val.is_finite() {
                        (loss_val, items, None, true)
                    } else {
                        let grads = output.loss.backward()?;
                        (loss_val, items, Some(grads), false)
                    }
                };

                let has_non_finite = if loss_is_non_finite {
                    true
                } else if let Some(ref grads) = micro_grads {
                    grads.has_non_finite()?
                } else {
                    true
                };

                if has_non_finite {
                    match self.config.non_finite_policy {
                        NonFiniteGradPolicy::FailFast => {
                            return Err(StanzaError::training(format!(
                                "non-finite loss or gradient detected at epoch {epoch}, global_step {global_step}, micro_batch {micro_idx}"
                            )));
                        }
                        NonFiniteGradPolicy::SkipStep => {
                            accumulator.clear();
                            accum_loss_sum = 0.0;
                            accum_items = 0;
                            skipped_non_finite_steps = skipped_non_finite_steps.saturating_add(1);
                            self.emit(&TrainingEvent::TrainStep {
                                epoch,
                                global_step,
                                loss: micro_loss,
                                learning_rate: optimizer.learning_rate(),
                                grad_norm: None,
                                skipped_non_finite: true,
                            })?;
                            continue;
                        }
                    }
                }

                if let Some(grads) = micro_grads {
                    accumulator.accumulate(&grads)?;
                    drop(grads);
                }

                accum_loss_sum += micro_loss * (micro_items as f64);
                accum_items += micro_items;
                epoch_loss_sum += micro_loss * (micro_items as f64);
                epoch_items += micro_items;

                let is_last_micro = micro_idx + 1 == total_micro_batches;
                let ready_to_step = accumulator.steps() >= self.config.grad_accum_steps
                    || (is_last_micro && !accumulator.is_empty());

                if ready_to_step {
                    let mut grads = accumulator.finish(self.config.average_accumulated_grads)?;
                    let grad_norm = if let Some(clip) = self.config.grad_clip {
                        Some(clip_gradients(&mut grads, clip)?)
                    } else {
                        None
                    };

                    let step_stats = optimizer.step(model.param_store(), &grads)?;
                    if let (Some(aux_store), Some(aux_opt)) =
                        (model.aux_param_store(), aux_optimizer.as_deref_mut())
                    {
                        let _aux_stats = aux_opt.step(aux_store, &grads)?;
                    }
                    drop(grads);

                    global_step = step_stats.global_step;
                    epoch_steps += 1;

                    let step_mean_loss = if accum_items > 0 {
                        accum_loss_sum / (accum_items as f64)
                    } else {
                        micro_loss
                    };
                    accum_loss_sum = 0.0;
                    accum_items = 0;

                    if !self.config.step_scheduler_on_eval {
                        if let Some(sched) = scheduler.as_deref_mut() {
                            let next_lr = sched.step(None)?;
                            optimizer.set_learning_rate(next_lr)?;
                        }
                        if let (Some(aux_opt), Some(aux_sched)) =
                            (aux_optimizer.as_deref_mut(), aux_scheduler.as_deref_mut())
                        {
                            let next_lr = aux_sched.step(None)?;
                            aux_opt.set_learning_rate(next_lr)?;
                        }
                    }

                    self.emit(&TrainingEvent::TrainStep {
                        epoch,
                        global_step,
                        loss: step_mean_loss,
                        learning_rate: step_stats.effective_lr,
                        grad_norm,
                        skipped_non_finite: false,
                    })?;

                    if let (EvalInterval::EveryNSteps(step_every), Some(vl)) =
                        (self.config.eval_interval, eval_loader)
                        && global_step > 0
                        && global_step.is_multiple_of(step_every)
                    {
                        let (ev_loss, ev_metrics) = run_eval_pass(model, vl, epoch as u64)?;
                        let monitored = select_monitored_metric(
                            &self.config.monitor_metric,
                            Some(ev_loss),
                            &ev_metrics,
                            step_mean_loss,
                        );
                        let is_best = check_and_update_best(
                            monitored,
                            self.config.monitor_direction,
                            epoch,
                            &mut best_metric,
                            &mut best_epoch,
                        );
                        if is_best {
                            epoch_is_best = true;
                            if let Some(ck) = &self.checkpointer {
                                let ckpt = model.export_checkpoint()?;
                                let aux_ckpt = model.export_aux_checkpoint()?;
                                let saved_path = ck.save_best_bundle_with_aux(
                                    &ckpt,
                                    aux_ckpt.as_ref().map(|c| (model.aux_best_filename(), c)),
                                )?;
                                self.emit(&TrainingEvent::CheckpointSaved {
                                    epoch,
                                    global_step,
                                    is_best: true,
                                    path: saved_path.display().to_string(),
                                })?;
                            }
                        }
                        self.emit(&TrainingEvent::EvalEnd {
                            epoch,
                            global_step,
                            loss: ev_loss,
                            metrics: ev_metrics.clone(),
                            is_best,
                        })?;
                        epoch_eval_loss = Some(ev_loss);
                        epoch_eval_metrics = ev_metrics;
                    }
                }
            }

            let epoch_train_loss = if epoch_items > 0 {
                epoch_loss_sum / (epoch_items as f64)
            } else {
                0.0
            };
            final_train_loss = Some(epoch_train_loss);

            let should_eval_epoch_end = match self.config.eval_interval {
                EvalInterval::EveryEpoch => true,
                EvalInterval::EveryNEpochs(n) => {
                    epoch.is_multiple_of(n) || epoch == self.config.max_epochs
                }
                EvalInterval::EveryNSteps(_) => false,
            };

            if should_eval_epoch_end && let Some(vl) = eval_loader {
                let (ev_loss, ev_metrics) = run_eval_pass(model, vl, epoch as u64)?;
                let monitored = select_monitored_metric(
                    &self.config.monitor_metric,
                    Some(ev_loss),
                    &ev_metrics,
                    epoch_train_loss,
                );
                let is_best = check_and_update_best(
                    monitored,
                    self.config.monitor_direction,
                    epoch,
                    &mut best_metric,
                    &mut best_epoch,
                );
                if is_best {
                    epoch_is_best = true;
                    if let Some(ck) = &self.checkpointer {
                        let ckpt = model.export_checkpoint()?;
                        let aux_ckpt = model.export_aux_checkpoint()?;
                        let saved_path = ck.save_best_bundle_with_aux(
                            &ckpt,
                            aux_ckpt.as_ref().map(|c| (model.aux_best_filename(), c)),
                        )?;
                        self.emit(&TrainingEvent::CheckpointSaved {
                            epoch,
                            global_step,
                            is_best: true,
                            path: saved_path.display().to_string(),
                        })?;
                    }
                }
                self.emit(&TrainingEvent::EvalEnd {
                    epoch,
                    global_step,
                    loss: ev_loss,
                    metrics: ev_metrics.clone(),
                    is_best,
                })?;
                epoch_eval_loss = Some(ev_loss);
                epoch_eval_metrics = ev_metrics;
            } else if eval_loader.is_none() {
                let monitored = Some(epoch_train_loss);
                let is_best = check_and_update_best(
                    monitored,
                    self.config.monitor_direction,
                    epoch,
                    &mut best_metric,
                    &mut best_epoch,
                );
                if is_best {
                    epoch_is_best = true;
                    if let Some(ck) = &self.checkpointer {
                        let ckpt = model.export_checkpoint()?;
                        let aux_ckpt = model.export_aux_checkpoint()?;
                        let saved_path = ck.save_best_bundle_with_aux(
                            &ckpt,
                            aux_ckpt.as_ref().map(|c| (model.aux_best_filename(), c)),
                        )?;
                        self.emit(&TrainingEvent::CheckpointSaved {
                            epoch,
                            global_step,
                            is_best: true,
                            path: saved_path.display().to_string(),
                        })?;
                    }
                }
            }

            if let Some(ev_loss) = epoch_eval_loss {
                final_eval_loss = Some(ev_loss);
            }

            let epoch_monitored_value = select_monitored_metric(
                &self.config.monitor_metric,
                epoch_eval_loss,
                &epoch_eval_metrics,
                epoch_train_loss,
            );

            if self.config.step_scheduler_on_eval
                && let Some(metric_val) = epoch_monitored_value
            {
                if let Some(sched) = scheduler.as_deref_mut() {
                    let next_lr = sched.step(Some(metric_val))?;
                    optimizer.set_learning_rate(next_lr)?;
                }
                if let (Some(aux_opt), Some(aux_sched)) =
                    (aux_optimizer.as_deref_mut(), aux_scheduler.as_deref_mut())
                {
                    let next_lr = aux_sched.step(Some(metric_val))?;
                    aux_opt.set_learning_rate(next_lr)?;
                }
            }

            if let (Some(es_cfg), Some(es_val)) = (
                &self.config.early_stopping,
                select_monitored_metric(
                    &self.config.early_stopping.as_ref().map_or_else(
                        || self.config.monitor_metric.clone(),
                        |c| c.metric_name.clone(),
                    ),
                    epoch_eval_loss,
                    &epoch_eval_metrics,
                    epoch_train_loss,
                ),
            ) {
                let decision = early_stopping_state.observe(es_cfg, epoch, es_val)?;
                if decision.should_stop {
                    early_stopped = true;
                    self.emit(&TrainingEvent::EarlyStopped {
                        epoch,
                        best_epoch: early_stopping_state.best_epoch,
                        best_metric: early_stopping_state.best_value,
                    })?;
                }
            }

            completed_epochs = epoch;

            if let Some(ck) = &self.checkpointer {
                let ckpt = model.export_checkpoint()?;
                let opt_state = optimizer.export_state();
                let aux_ckpt = model.export_aux_checkpoint()?;
                let aux_opt_state = aux_optimizer.as_deref().map(Optimizer::export_state);
                let mut manifest = TrainingStateManifest::new(
                    epoch,
                    global_step,
                    RngCursor::new(base_seed, epoch, global_step),
                );
                manifest.skipped_non_finite_steps = skipped_non_finite_steps;
                manifest.best_metric_name = Some(self.config.monitor_metric.clone());
                manifest.best_metric = best_metric;
                manifest.best_epoch = best_epoch;
                manifest.epoch_metric = epoch_monitored_value;
                manifest.scheduler_state = scheduler.as_deref().map(LrScheduler::export_state);
                manifest.aux_scheduler_state =
                    aux_scheduler.as_deref().map(LrScheduler::export_state);
                manifest.early_stopping_state = early_stopping_state.clone();
                let saved_path = ck.save_snapshot_with_aux(
                    &ckpt,
                    &opt_state,
                    aux_ckpt.as_ref(),
                    aux_opt_state.as_ref(),
                    &manifest,
                )?;
                self.emit(&TrainingEvent::CheckpointSaved {
                    epoch,
                    global_step,
                    is_best: false,
                    path: saved_path.display().to_string(),
                })?;
            }

            let ep_metrics = EpochMetrics {
                epoch,
                global_step,
                train_loss: epoch_train_loss,
                train_samples: epoch_items,
                train_steps: epoch_steps,
                learning_rate: optimizer.learning_rate(),
                eval_loss: epoch_eval_loss,
                eval_metrics: epoch_eval_metrics,
                is_best: epoch_is_best,
            };
            self.emit(&TrainingEvent::EpochEnd(ep_metrics.clone()))?;
            history.push(ep_metrics);
        }

        self.emit(&TrainingEvent::RunEnd {
            completed_epochs,
            global_step,
            early_stopped,
            best_epoch,
            best_metric,
        })?;

        Ok(TrainingReport {
            completed_epochs,
            global_step,
            skipped_non_finite_steps,
            early_stopped,
            best_epoch,
            best_metric_name: best_metric.map(|_| self.config.monitor_metric.clone()),
            best_metric,
            final_train_loss,
            final_eval_loss,
            final_learning_rate: optimizer.learning_rate(),
            history,
        })
    }

    fn emit(&mut self, event: &TrainingEvent) -> Result<()> {
        for cb in &mut self.callbacks {
            cb.on_event(event)?;
        }
        Ok(())
    }
}

fn run_eval_pass<M, B>(
    model: &M,
    eval_loader: &dyn EpochDataLoader<B>,
    epoch_key: u64,
) -> Result<(f64, BTreeMap<String, f64>)>
where
    M: EvalStep<B>,
{
    let batches = eval_loader.load_epoch(epoch_key)?;
    if batches.is_empty() {
        return Err(StanzaError::dataset(
            "evaluation loader returned zero batches",
        ));
    }
    let mut total_loss = 0.0_f64;
    let mut total_items = 0usize;
    let mut metric_sums: BTreeMap<String, (f64, usize)> = BTreeMap::new();

    for batch in batches {
        // DD:DQ-203 — EvalStep returns CPU scalars only; batch drops at loop end to keep memory flat.
        let out = model.eval_step(&batch, ExecutionMode::Eval)?;
        if !out.loss.is_finite() {
            return Err(StanzaError::training(format!(
                "evaluation produced non-finite loss: {}",
                out.loss
            )));
        }
        let weight = out.num_items.max(1);
        total_loss += out.loss * (weight as f64);
        total_items += weight;
        for (k, v) in out.metrics {
            if !v.is_finite() {
                return Err(StanzaError::training(format!(
                    "evaluation produced non-finite metric '{k}': {v}"
                )));
            }
            let entry = metric_sums.entry(k).or_insert((0.0, 0));
            entry.0 += v * (weight as f64);
            entry.1 += weight;
        }
    }

    let mean_loss = if total_items > 0 {
        total_loss / (total_items as f64)
    } else {
        0.0
    };
    let mut mean_metrics = BTreeMap::new();
    for (k, (sum, count)) in metric_sums {
        if count > 0 {
            mean_metrics.insert(k, sum / (count as f64));
        }
    }
    Ok((mean_loss, mean_metrics))
}

fn select_monitored_metric(
    metric_name: &str,
    eval_loss: Option<f64>,
    eval_metrics: &BTreeMap<String, f64>,
    train_loss: f64,
) -> Option<f64> {
    if let Some(&v) = eval_metrics.get(metric_name) {
        return Some(v);
    }
    if metric_name == "val_loss" || metric_name == "eval_loss" {
        return eval_loss;
    }
    if metric_name == "train_loss" {
        return Some(train_loss);
    }
    eval_loss.or(Some(train_loss))
}

fn check_and_update_best(
    candidate: Option<f64>,
    direction: MetricDirection,
    epoch: usize,
    best_metric: &mut Option<f64>,
    best_epoch: &mut Option<usize>,
) -> bool {
    let Some(val) = candidate else {
        return false;
    };
    if !val.is_finite() {
        return false;
    }
    let improved = match *best_metric {
        None => true,
        Some(best) => direction.is_improvement(val, best, 0.0),
    };
    if improved {
        *best_metric = Some(val);
        *best_epoch = Some(epoch);
    }
    improved
}

fn extract_scalar_f64(tensor: &Tensor) -> Result<f64> {
    if !tensor.shape().is_scalar() {
        return Err(StanzaError::training(format!(
            "expected 0-D scalar loss tensor, got shape {}",
            tensor.shape()
        )));
    }
    match tensor.dtype() {
        DType::F64 => tensor.to_scalar_f64(),
        DType::F32 => Ok(f64::from(tensor.to_scalar_f32()?)),
        DType::F16 | DType::BF16 => Ok(f64::from(tensor.to_dtype(DType::F32)?.to_scalar_f32()?)),
        other => Err(StanzaError::training(format!(
            "expected floating-point loss tensor, got dtype {other}"
        ))),
    }
}

mod grad_clip_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use stanza_resf_nn::optim::GradClip;

    #[derive(Serialize, Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum GradClipRepr {
        MaxNorm { max_norm: f64, norm_type: f64 },
        MaxValue { max_value: f64 },
    }

    pub fn serialize<S>(value: &Option<GradClip>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let repr = value.map(|clip| match clip {
            GradClip::MaxNorm {
                max_norm,
                norm_type,
            } => GradClipRepr::MaxNorm {
                max_norm,
                norm_type,
            },
            GradClip::MaxValue { max_value } => GradClipRepr::MaxValue { max_value },
            _ => GradClipRepr::MaxNorm {
                max_norm: 0.0,
                norm_type: 2.0,
            },
        });
        repr.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<GradClip>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let repr: Option<GradClipRepr> = Option::deserialize(deserializer)?;
        Ok(repr.map(|r| match r {
            GradClipRepr::MaxNorm {
                max_norm,
                norm_type,
            } => GradClip::max_norm_p(max_norm, norm_type),
            GradClipRepr::MaxValue { max_value } => GradClip::max_value(max_value),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_nn::device::ComputeDevice;
    use stanza_resf_nn::optim::{AdamW, LinearWarmupCosineLr, PlateauMode, ReduceOnPlateauLr, Sgd};
    use stanza_resf_nn::params::Param;

    use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, InMemoryDataset};
    use crate::engine::metrics::{HistoryCallback, JsonlMetricsCallback, TracingCallback};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn assert_send_sync<T: Send + Sync>() {}

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-resf-training-engine-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[derive(Clone, Debug)]
    struct LinSample {
        x: [f32; 2],
        y: f32,
    }

    struct LinBatch {
        x: Tensor,
        y: Tensor,
        len: usize,
        inject_nan: bool,
    }

    struct LinBatcher {
        inject_nan_on_x0_lt: Option<f32>,
    }

    impl Batcher<LinSample, LinBatch> for LinBatcher {
        fn batch(&self, items: Vec<LinSample>, device: &ComputeDevice) -> Result<LinBatch> {
            let len = items.len();
            let mut xs = Vec::with_capacity(len * 2);
            let mut ys = Vec::with_capacity(len);
            let mut inject_nan = false;
            for item in items {
                if let Some(thresh) = self.inject_nan_on_x0_lt
                    && item.x[0] < thresh
                {
                    inject_nan = true;
                }
                xs.extend_from_slice(&item.x);
                ys.push(item.y);
            }
            let x = Tensor::from_slice_f32(&xs, [len, 2], device)?;
            let y = Tensor::from_slice_f32(&ys, [len, 1], device)?;
            Ok(LinBatch {
                x,
                y,
                len,
                inject_nan,
            })
        }
    }

    struct ToyLinearModel {
        store: ParamStore,
        weight: Param,
        frozen_bias: Param,
        dropout_p: f64,
    }

    impl ToyLinearModel {
        fn new(dev: &ComputeDevice, init_w: [f32; 2], freeze_all: bool, dropout_p: f64) -> Self {
            let store = ParamStore::new(dev.clone(), DType::F32);
            let weight = store
                .insert_tensor(
                    "linear.weight",
                    Tensor::from_slice_f32(&init_w, [2, 1], dev).unwrap(),
                    !freeze_all,
                )
                .unwrap();
            let frozen_bias = store
                .insert_tensor(
                    "linear.bias",
                    Tensor::from_slice_f32(&[0.5], [1, 1], dev).unwrap(),
                    false,
                )
                .unwrap();
            Self {
                store,
                weight,
                frozen_bias,
                dropout_p,
            }
        }
    }

    impl TrainableModel for ToyLinearModel {
        fn param_store(&self) -> &ParamStore {
            &self.store
        }

        fn model_kind(&self) -> &str {
            "toy_linear"
        }
    }

    impl TrainStep<LinBatch> for ToyLinearModel {
        fn train_step(
            &self,
            batch: &LinBatch,
            mode: ExecutionMode,
            rng: Option<&mut DeterministicRng>,
        ) -> Result<TrainStepOutput> {
            let mut input = batch.x.clone();
            if mode.is_train()
                && self.dropout_p > 0.0
                && let Some(rng) = rng
            {
                let count = input.elem_count();
                let mut mask = Vec::with_capacity(count);
                let scale = 1.0 / (1.0 - self.dropout_p) as f32;
                for _ in 0..count {
                    let keep = !rng.bernoulli(self.dropout_p)?;
                    mask.push(if keep { scale } else { 0.0 });
                }
                let mask_t = Tensor::from_slice_f32(&mask, input.shape(), &input.device())?;
                input = input.mul(&mask_t)?;
            }
            let pred = input
                .matmul(&self.weight.as_tensor())?
                .broadcast_add(&self.frozen_bias.as_tensor())?;
            let mut loss = pred.mse_loss(&batch.y)?;
            if batch.inject_nan {
                let nan_scalar =
                    Tensor::full(f64::NAN, Shape::scalar(), DType::F32, &loss.device())?;
                loss = loss.add(&nan_scalar)?;
            }
            Ok(TrainStepOutput::new(loss, batch.len))
        }
    }

    impl EvalStep<LinBatch> for ToyLinearModel {
        fn eval_step(&self, batch: &LinBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
            let pred = batch
                .x
                .matmul(&self.weight.as_eval_tensor())?
                .broadcast_add(&self.frozen_bias.as_eval_tensor())?;
            let loss = pred.mse_loss(&batch.y)?;
            EvalStepOutput::from_loss_tensor(&loss, batch.len)
        }
    }

    use stanza_resf_nn::tensor::Shape;

    fn synthetic_dataset() -> InMemoryDataset<LinSample> {
        // True relation: y = 2.0 * x0 - 1.0 * x1 + 0.5 (frozen bias = 0.5)
        let samples = vec![
            LinSample {
                x: [1.0, 0.0],
                y: 2.5,
            },
            LinSample {
                x: [0.0, 1.0],
                y: -0.5,
            },
            LinSample {
                x: [1.0, 1.0],
                y: 1.5,
            },
            LinSample {
                x: [2.0, 1.0],
                y: 3.5,
            },
            LinSample {
                x: [-1.0, 2.0],
                y: -3.5,
            },
            LinSample {
                x: [2.0, -1.0],
                y: 5.5,
            },
            LinSample {
                x: [0.5, 0.5],
                y: 1.0,
            },
            LinSample {
                x: [-0.5, -1.0],
                y: 0.5,
            },
        ];
        InMemoryDataset::new(samples)
    }

    #[test]
    fn trainer_types_are_send_and_sync() {
        assert_send_sync::<TrainStepOutput>();
        assert_send_sync::<EvalStepOutput>();
        assert_send_sync::<NonFiniteGradPolicy>();
        assert_send_sync::<EvalInterval>();
        assert_send_sync::<TrainingConfig>();
        assert_send_sync::<TrainingEngine>();
        assert_send_sync::<ToyLinearModel>();
    }

    #[test]
    fn training_reduces_loss_preserves_frozen_params_and_supports_grad_clip_and_accum() {
        let dev = ComputeDevice::cpu();
        let dataset = synthetic_dataset();
        let train_loader = DataLoader::new(
            dataset.clone(),
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(2).with_shuffle(false),
            dev.clone(),
        )
        .unwrap();
        let eval_loader = DataLoader::new(
            dataset.clone(),
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(4).with_shuffle(false),
            dev.clone(),
        )
        .unwrap();

        let model = ToyLinearModel::new(&dev, [0.0, 0.0], false, 0.0);
        let mut opt = Sgd::new(0.1).unwrap();
        let (hist_cb, hist_handle) = HistoryCallback::new();
        let cfg = TrainingConfig::new(8)
            .with_grad_clip(Some(GradClip::max_norm(10.0)))
            .with_monitor("val_loss", MetricDirection::Minimize);

        let mut engine = TrainingEngine::new(cfg)
            .unwrap()
            .with_callback(Box::new(TracingCallback::new()))
            .with_callback(Box::new(hist_cb));

        let report = engine
            .fit(&model, &mut opt, None, &train_loader, Some(&eval_loader))
            .unwrap();
        assert_eq!(report.completed_epochs, 8);
        assert!(report.history[0].train_loss > report.history[7].train_loss);
        assert!(report.final_eval_loss.unwrap() < 0.05);
        // Frozen bias remained completely untouched.
        assert_eq!(
            model.frozen_bias.as_eval_tensor().to_vec_f32().unwrap(),
            vec![0.5]
        );
        let summary = report.format_summary();
        assert!(summary.contains("Training Report: epochs=8"));

        // Verify grad_norm was emitted in TrainStep events.
        let events = hist_handle.snapshot().unwrap();
        assert!(events.iter().any(|e| matches!(
            e,
            TrainingEvent::TrainStep {
                grad_norm: Some(_),
                skipped_non_finite: false,
                ..
            }
        )));

        // Verify GradAccumulator equivalence: 2 micro-batches of size 2 == 1 batch of size 4.
        let m_accum = ToyLinearModel::new(&dev, [0.2, -0.3], false, 0.0);
        let m_full = ToyLinearModel::new(&dev, [0.2, -0.3], false, 0.0);
        let loader_accum = DataLoader::new(
            dataset.clone(),
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(2),
            dev.clone(),
        )
        .unwrap();
        let loader_full = DataLoader::new(
            dataset,
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(4),
            dev,
        )
        .unwrap();

        let mut opt_a = Sgd::new(0.05).unwrap();
        let mut opt_f = Sgd::new(0.05).unwrap();

        let mut eng_a = TrainingEngine::new(
            TrainingConfig::new(1)
                .with_grad_accum_steps(2)
                .with_average_accumulated_grads(true),
        )
        .unwrap();
        let mut eng_f = TrainingEngine::new(TrainingConfig::new(1)).unwrap();

        eng_a
            .fit(&m_accum, &mut opt_a, None, &loader_accum, None)
            .unwrap();
        eng_f
            .fit(&m_full, &mut opt_f, None, &loader_full, None)
            .unwrap();

        let wa = m_accum.weight.as_eval_tensor().to_vec_f32().unwrap();
        let wf = m_full.weight.as_eval_tensor().to_vec_f32().unwrap();
        for (a, b) in wa.iter().zip(wf.iter()) {
            assert!((a - b).abs() < 1e-6, "accum mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn interrupt_and_resume_reproduces_uninterrupted_trajectory_bit_for_bit() {
        let dev = ComputeDevice::cpu();
        let dir = TempDirGuard::new("resume");
        let dataset = synthetic_dataset();

        let train_loader = DataLoader::new(
            dataset.clone(),
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(2).with_shuffle(true).with_seed(777),
            dev.clone(),
        )
        .unwrap();
        let eval_loader = DataLoader::new(
            dataset,
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(4).with_shuffle(false),
            dev.clone(),
        )
        .unwrap();

        // 1) Uninterrupted 4-epoch reference run (with stochastic dropout + AdamW + WarmupCosineLr).
        let ref_model = ToyLinearModel::new(&dev, [0.1, -0.2], false, 0.25);
        let mut ref_opt = AdamW::new(0.05).unwrap();
        let mut ref_sched = LinearWarmupCosineLr::new(0.05, 0.005, 4, 16).unwrap();
        let ref_cfg = TrainingConfig::new(4).with_seed(1337);
        let mut ref_engine = TrainingEngine::new(ref_cfg).unwrap();
        let ref_report = ref_engine
            .fit(
                &ref_model,
                &mut ref_opt,
                Some(&mut ref_sched),
                &train_loader,
                Some(&eval_loader),
            )
            .unwrap();

        // 2) Interrupted run: 2 epochs -> persist checkpoint -> reload fresh objects -> epochs 3..=4.
        let part1_model = ToyLinearModel::new(&dev, [0.1, -0.2], false, 0.25);
        let mut part1_opt = AdamW::new(0.05).unwrap();
        let mut part1_sched = LinearWarmupCosineLr::new(0.05, 0.005, 4, 16).unwrap();
        let ckptr = TrainingCheckpointer::new(
            &dir.path,
            CheckpointingStrategy::KeepAll,
            MetricDirection::Minimize,
        )
        .unwrap();
        let jsonl_path = dir.path.join("metrics.jsonl");
        let mut part1_engine = TrainingEngine::new(TrainingConfig::new(2).with_seed(1337))
            .unwrap()
            .with_checkpointer(ckptr.clone())
            .with_callback(Box::new(
                JsonlMetricsCallback::new(&jsonl_path, true).unwrap(),
            ));
        let r1 = part1_engine
            .fit(
                &part1_model,
                &mut part1_opt,
                Some(&mut part1_sched),
                &train_loader,
                Some(&eval_loader),
            )
            .unwrap();
        assert_eq!(r1.completed_epochs, 2);

        let snap_epoch2 = ckptr.epoch_snapshot_dir(2);
        assert!(snap_epoch2.exists());
        assert!(ckptr.best_dir().join("model.safetensors").exists());

        // Fresh model, fresh optimizer, fresh scheduler -> resume from epoch 2 snapshot.
        let part2_model = ToyLinearModel::new(&dev, [99.0, -99.0], false, 0.25);
        let mut part2_opt = AdamW::new(0.05).unwrap();
        let mut part2_sched = LinearWarmupCosineLr::new(0.05, 0.005, 4, 16).unwrap();
        let mut part2_engine = TrainingEngine::new(TrainingConfig::new(4).with_seed(1337))
            .unwrap()
            .with_checkpointer(ckptr);
        let r2 = part2_engine
            .fit_or_resume(
                &part2_model,
                &mut part2_opt,
                Some(&mut part2_sched),
                &train_loader,
                Some(&eval_loader),
                Some(&snap_epoch2),
            )
            .unwrap();

        assert_eq!(r2.completed_epochs, 4);
        assert_eq!(r2.global_step, ref_report.global_step);
        assert_eq!(r2.final_learning_rate, ref_report.final_learning_rate);
        assert_eq!(
            part2_model.weight.as_eval_tensor().to_vec_f32().unwrap(),
            ref_model.weight.as_eval_tensor().to_vec_f32().unwrap()
        );
        assert_eq!(
            r2.history[0].train_loss.to_bits(),
            ref_report.history[2].train_loss.to_bits()
        );
        assert_eq!(
            r2.history[1].train_loss.to_bits(),
            ref_report.history[3].train_loss.to_bits()
        );
    }

    #[test]
    fn non_finite_grad_policies_and_validation_errors_match_contract() {
        let dev = ComputeDevice::cpu();
        let dataset = synthetic_dataset();
        let nan_loader = DataLoader::new(
            dataset.clone(),
            LinBatcher {
                inject_nan_on_x0_lt: Some(-0.9),
            },
            DataLoaderConfig::new(2),
            dev.clone(),
        )
        .unwrap();

        // FailFast aborts with E510.
        let m_fail = ToyLinearModel::new(&dev, [0.0, 0.0], false, 0.0);
        let mut opt_fail = Sgd::new(0.05).unwrap();
        let mut eng_fail = TrainingEngine::new(
            TrainingConfig::new(2).with_non_finite_policy(NonFiniteGradPolicy::FailFast),
        )
        .unwrap();
        let err = eng_fail
            .fit(&m_fail, &mut opt_fail, None, &nan_loader, None)
            .unwrap_err();
        assert_eq!(err.code(), "E510");

        // SkipStep completes while skipping the NaN batch.
        let m_skip = ToyLinearModel::new(&dev, [0.0, 0.0], false, 0.0);
        let mut opt_skip = Sgd::new(0.05).unwrap();
        let mut eng_skip = TrainingEngine::new(
            TrainingConfig::new(2).with_non_finite_policy(NonFiniteGradPolicy::SkipStep),
        )
        .unwrap();
        let rep = eng_skip
            .fit(&m_skip, &mut opt_skip, None, &nan_loader, None)
            .unwrap();
        assert_eq!(rep.skipped_non_finite_steps, 2);
        assert_eq!(rep.completed_epochs, 2);

        // Zero trainable params -> E510.
        let m_frozen = ToyLinearModel::new(&dev, [0.0, 0.0], true, 0.0);
        let mut opt_f = Sgd::new(0.05).unwrap();
        let mut eng_f = TrainingEngine::new(TrainingConfig::new(1)).unwrap();
        let err_frozen = eng_f
            .fit(&m_frozen, &mut opt_f, None, &nan_loader, None)
            .unwrap_err();
        assert_eq!(err_frozen.code(), "E510");

        // Invalid TrainingConfig -> E510.
        assert_eq!(
            TrainingEngine::new(TrainingConfig::new(0))
                .err()
                .unwrap()
                .code(),
            "E510"
        );
        assert_eq!(
            TrainingEngine::new(TrainingConfig::new(1).with_grad_accum_steps(0))
                .err()
                .unwrap()
                .code(),
            "E510"
        );
    }

    #[test]
    fn early_stopping_and_reduce_on_plateau_work_together() {
        let dev = ComputeDevice::cpu();
        let dataset = synthetic_dataset();
        let loader = DataLoader::new(
            dataset,
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(4),
            dev.clone(),
        )
        .unwrap();

        // Start already at optimal weights [2.0, -1.0] so val_loss is 0.0 every epoch -> plateaus & stops early.
        let model = ToyLinearModel::new(&dev, [2.0, -1.0], false, 0.0);
        let mut opt = Sgd::new(0.1).unwrap();
        let mut plateau =
            ReduceOnPlateauLr::new(0.1, PlateauMode::Min, 0.5, 1, 0, 1e-6, 0.01).unwrap();
        let cfg = TrainingConfig::new(10)
            .with_step_scheduler_on_eval(true)
            .with_early_stopping(Some(
                EarlyStoppingConfig::new("val_loss", MetricDirection::Minimize, 2)
                    .with_min_delta(1e-6),
            ));
        let mut engine = TrainingEngine::new(cfg).unwrap();
        let report = engine
            .fit(&model, &mut opt, Some(&mut plateau), &loader, Some(&loader))
            .unwrap();
        assert!(report.early_stopped);
        assert_eq!(report.completed_epochs, 3);
        assert!((report.final_learning_rate - 0.05).abs() < 1e-12);
    }

    struct DualStoreToyModel {
        primary: ParamStore,
        aux: ParamStore,
        w_primary: Param,
        w_aux: Param,
    }

    impl DualStoreToyModel {
        fn new(dev: &ComputeDevice) -> Self {
            let primary = ParamStore::new(dev.clone(), DType::F32);
            let aux = ParamStore::new(dev.clone(), DType::F32);
            let w_primary = primary
                .get_or_init("w", [2, 1], DType::F32, true, |_, _, d| {
                    Tensor::from_slice_f32(&[0.5, -0.5], [2, 1], d)
                })
                .unwrap();
            let w_aux = aux
                .get_or_init("lora_a", [2, 1], DType::F32, true, |_, _, d| {
                    Tensor::from_slice_f32(&[0.25, 0.25], [2, 1], d)
                })
                .unwrap();
            Self {
                primary,
                aux,
                w_primary,
                w_aux,
            }
        }

        fn forward_loss(&self, batch: &LinBatch, mode: ExecutionMode) -> Result<Tensor> {
            let (wp, wa) = match mode {
                ExecutionMode::Train => (self.w_primary.as_tensor(), self.w_aux.as_tensor()),
                ExecutionMode::Eval => {
                    (self.w_primary.as_eval_tensor(), self.w_aux.as_eval_tensor())
                }
            };
            let w = wp.add(&wa)?;
            let pred = batch.x.matmul(&w)?;
            let diff = pred.sub(&batch.y)?;
            diff.sqr()?.mean_all()
        }
    }

    impl TrainableModel for DualStoreToyModel {
        fn param_store(&self) -> &ParamStore {
            &self.primary
        }

        fn model_kind(&self) -> &str {
            "dual_toy"
        }

        fn aux_param_store(&self) -> Option<&ParamStore> {
            Some(&self.aux)
        }
    }

    impl TrainStep<LinBatch> for DualStoreToyModel {
        fn train_step(
            &self,
            batch: &LinBatch,
            mode: ExecutionMode,
            _rng: Option<&mut DeterministicRng>,
        ) -> Result<TrainStepOutput> {
            let loss = self.forward_loss(batch, mode)?;
            Ok(TrainStepOutput::new(loss, batch.x.dims()[0]))
        }
    }

    impl EvalStep<LinBatch> for DualStoreToyModel {
        fn eval_step(&self, batch: &LinBatch, mode: ExecutionMode) -> Result<EvalStepOutput> {
            let loss = self.forward_loss(batch, mode)?;
            EvalStepOutput::from_loss_tensor(&loss, batch.x.dims()[0])
        }
    }

    #[test]
    fn auxiliary_param_store_trains_with_differential_lr_saves_lora_and_resumes_identically() {
        let dev = ComputeDevice::cpu();
        let base_dir = std::env::temp_dir().join(format!(
            "stanza_engine_aux_lora_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        let full_dir = base_dir.join("full");
        let split_dir = base_dir.join("split");

        let loader = DataLoader::new(
            synthetic_dataset(),
            LinBatcher {
                inject_nan_on_x0_lt: None,
            },
            DataLoaderConfig::new(2).with_shuffle(true).with_seed(9),
            dev.clone(),
        )
        .unwrap();

        let m_full = DualStoreToyModel::new(&dev);
        let mut opt_p = Sgd::new(0.05).unwrap();
        let mut opt_a = Sgd::new(0.01).unwrap();
        let ckptr_full = TrainingCheckpointer::new(
            &full_dir,
            CheckpointingStrategy::KeepAll,
            MetricDirection::Minimize,
        )
        .unwrap();
        let mut eng_full = TrainingEngine::new(TrainingConfig::new(4).with_seed(9))
            .unwrap()
            .with_checkpointer(ckptr_full);
        let rep_full = eng_full
            .fit_or_resume_with_aux(
                &m_full,
                &mut opt_p,
                None,
                Some(&mut opt_a),
                None,
                &loader,
                Some(&loader),
                None,
            )
            .unwrap();
        assert!(rep_full.history[3].train_loss < rep_full.history[0].train_loss);
        assert!(
            full_dir
                .join("best")
                .join("bert_lora.safetensors")
                .is_file()
        );

        // Split run (2 + 2 epochs) must match continuous run bit-for-bit.
        let m_p1 = DualStoreToyModel::new(&dev);
        let mut opt_p1 = Sgd::new(0.05).unwrap();
        let mut opt_a1 = Sgd::new(0.01).unwrap();
        let ckptr_p1 = TrainingCheckpointer::new(
            &split_dir,
            CheckpointingStrategy::KeepAll,
            MetricDirection::Minimize,
        )
        .unwrap();
        let mut eng_p1 = TrainingEngine::new(TrainingConfig::new(2).with_seed(9))
            .unwrap()
            .with_checkpointer(ckptr_p1);
        eng_p1
            .fit_or_resume_with_aux(
                &m_p1,
                &mut opt_p1,
                None,
                Some(&mut opt_a1),
                None,
                &loader,
                Some(&loader),
                None,
            )
            .unwrap();

        let m_p2 = DualStoreToyModel::new(&dev);
        let mut opt_p2 = Sgd::new(0.05).unwrap();
        let mut opt_a2 = Sgd::new(0.01).unwrap();
        let ckptr_p2 = TrainingCheckpointer::new(
            &split_dir,
            CheckpointingStrategy::KeepAll,
            MetricDirection::Minimize,
        )
        .unwrap();
        let mut eng_p2 = TrainingEngine::new(TrainingConfig::new(4).with_seed(9))
            .unwrap()
            .with_checkpointer(ckptr_p2);
        let snap2 = split_dir.join("checkpoints").join("epoch_000002");
        let rep_p2 = eng_p2
            .fit_or_resume_with_aux(
                &m_p2,
                &mut opt_p2,
                None,
                Some(&mut opt_a2),
                None,
                &loader,
                Some(&loader),
                Some(&snap2),
            )
            .unwrap();

        for (a, b) in rep_full.history[2..].iter().zip(rep_p2.history.iter()) {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(a.eval_loss.map(f64::to_bits), b.eval_loss.map(f64::to_bits));
        }

        let _ = std::fs::remove_dir_all(&base_dir);
    }
}
