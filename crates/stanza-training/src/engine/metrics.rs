//! Subscriber-free training event hooks, built-in callbacks, and strongly typed training reports.

// DD:DQ-15 — Emits structured tracing diagnostics without initializing a global subscriber.
// DD:DQ-200 — Exposes no external concrete types and ensures Send + Sync callback contracts.
// DD:DQ-205 — Implements TrainingEvent, TrainingCallback, 3 built-in reporters, and TrainingReport.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

/// Summary statistics recorded at the end of a single training epoch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EpochMetrics {
    /// 1-indexed epoch number.
    pub epoch: usize,
    /// Cumulative optimizer global step at epoch end.
    pub global_step: u64,
    /// Sample-weighted mean training loss across the epoch.
    pub train_loss: f64,
    /// Number of training items processed during the epoch.
    pub train_samples: usize,
    /// Number of optimizer steps executed during the epoch.
    pub train_steps: usize,
    /// Active base learning rate at the end of the epoch.
    pub learning_rate: f64,
    /// Mean validation loss if evaluation ran during this epoch.
    pub eval_loss: Option<f64>,
    /// Additional scalar validation metrics in deterministic key order.
    pub eval_metrics: BTreeMap<String, f64>,
    /// `true` when this epoch achieved a new best monitored metric.
    pub is_best: bool,
}

/// Lifecycle event emitted by [`crate::engine::TrainingEngine`] to registered callbacks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TrainingEvent {
    /// Emitted once before epoch iteration begins.
    RunStart {
        /// Total configured epochs.
        max_epochs: usize,
        /// Completed epoch restored when resuming, or `None` for a fresh run.
        resumed_from_epoch: Option<usize>,
        /// Total scalar trainable parameters in the model's parameter store.
        trainable_params: usize,
    },
    /// Emitted at the beginning of each epoch.
    EpochStart {
        /// 1-indexed epoch number.
        epoch: usize,
        /// Configured total epochs.
        max_epochs: usize,
    },
    /// Emitted after each optimizer step (or skipped non-finite step).
    TrainStep {
        /// 1-indexed epoch number.
        epoch: usize,
        /// Cumulative global optimizer step.
        global_step: u64,
        /// Mean scalar loss over the accumulated micro-batches.
        loss: f64,
        /// Effective base learning rate for this step.
        learning_rate: f64,
        /// Pre-clip gradient norm/max-value if gradient clipping was enabled.
        grad_norm: Option<f64>,
        /// `true` if the step was skipped under [`crate::engine::NonFiniteGradPolicy::SkipStep`].
        skipped_non_finite: bool,
    },
    /// Emitted after an evaluation pass completes.
    EvalEnd {
        /// 1-indexed epoch number.
        epoch: usize,
        /// Cumulative global optimizer step.
        global_step: u64,
        /// Sample-weighted mean validation loss.
        loss: f64,
        /// Scalar validation metrics in deterministic key order.
        metrics: BTreeMap<String, f64>,
        /// `true` if this evaluation set a new best monitored metric.
        is_best: bool,
    },
    /// Emitted after a checkpoint or best-model bundle is atomically persisted.
    CheckpointSaved {
        /// 1-indexed epoch number.
        epoch: usize,
        /// Cumulative global optimizer step.
        global_step: u64,
        /// `true` when saving the inference-ready `best/` bundle.
        is_best: bool,
        /// Filesystem path of the persisted artifact.
        path: String,
    },
    /// Emitted when early stopping terminates training ahead of `max_epochs`.
    EarlyStopped {
        /// 1-indexed epoch at which training stopped.
        epoch: usize,
        /// 1-indexed epoch with the best monitored metric.
        best_epoch: Option<usize>,
        /// Best monitored metric value.
        best_metric: Option<f64>,
    },
    /// Emitted at the conclusion of every epoch.
    EpochEnd(EpochMetrics),
    /// Emitted once after the training loop finishes.
    RunEnd {
        /// Total completed epochs.
        completed_epochs: usize,
        /// Final cumulative global optimizer step.
        global_step: u64,
        /// Whether training ended early via early stopping.
        early_stopped: bool,
        /// 1-indexed best epoch, if any.
        best_epoch: Option<usize>,
        /// Best monitored metric value, if any.
        best_metric: Option<f64>,
    },
}

/// Object-safe, thread-safe callback interface receiving [`TrainingEvent`] notifications.
pub trait TrainingCallback: Send + Sync {
    /// Handles a single emitted [`TrainingEvent`].
    fn on_event(&mut self, event: &TrainingEvent) -> Result<()>;
}

/// Built-in callback emitting structured `tracing` events without configuring a global subscriber.
#[derive(Debug, Default, Clone, Copy)]
pub struct TracingCallback;

impl TracingCallback {
    /// Creates a new [`TracingCallback`].
    pub const fn new() -> Self {
        Self
    }
}

impl TrainingCallback for TracingCallback {
    fn on_event(&mut self, event: &TrainingEvent) -> Result<()> {
        // DD:DQ-15 — Emits tracing records directly without touching global subscriber setup.
        match event {
            TrainingEvent::RunStart {
                max_epochs,
                resumed_from_epoch,
                trainable_params,
            } => {
                tracing::info!(
                    max_epochs,
                    ?resumed_from_epoch,
                    trainable_params,
                    "training run started"
                );
            }
            TrainingEvent::EpochStart { epoch, max_epochs } => {
                tracing::debug!(epoch, max_epochs, "epoch started");
            }
            TrainingEvent::TrainStep {
                epoch,
                global_step,
                loss,
                learning_rate,
                grad_norm,
                skipped_non_finite,
            } => {
                tracing::debug!(
                    epoch,
                    global_step,
                    loss,
                    learning_rate,
                    ?grad_norm,
                    skipped_non_finite,
                    "training step completed"
                );
            }
            TrainingEvent::EvalEnd {
                epoch,
                global_step,
                loss,
                is_best,
                ..
            } => {
                tracing::info!(epoch, global_step, loss, is_best, "evaluation completed");
            }
            TrainingEvent::CheckpointSaved {
                epoch,
                global_step,
                is_best,
                path,
            } => {
                tracing::info!(epoch, global_step, is_best, path = %path, "checkpoint saved");
            }
            TrainingEvent::EarlyStopped {
                epoch,
                best_epoch,
                best_metric,
            } => {
                tracing::info!(epoch, ?best_epoch, ?best_metric, "early stopping triggered");
            }
            TrainingEvent::EpochEnd(metrics) => {
                tracing::info!(
                    epoch = metrics.epoch,
                    global_step = metrics.global_step,
                    train_loss = metrics.train_loss,
                    eval_loss = ?metrics.eval_loss,
                    lr = metrics.learning_rate,
                    is_best = metrics.is_best,
                    "epoch finished"
                );
            }
            TrainingEvent::RunEnd {
                completed_epochs,
                global_step,
                early_stopped,
                best_epoch,
                best_metric,
            } => {
                tracing::info!(
                    completed_epochs,
                    global_step,
                    early_stopped,
                    ?best_epoch,
                    ?best_metric,
                    "training run finished"
                );
            }
        }
        Ok(())
    }
}

/// Shared handle for reading events recorded by [`HistoryCallback`].
#[derive(Debug, Clone, Default)]
pub struct HistoryHandle {
    events: Arc<Mutex<Vec<TrainingEvent>>>,
}

impl HistoryHandle {
    /// Returns a cloned snapshot of all recorded [`TrainingEvent`] values in emission order.
    pub fn snapshot(&self) -> Result<Vec<TrainingEvent>> {
        let guard = self
            .events
            .lock()
            .map_err(|_| StanzaError::training("history callback lock poisoned"))?;
        Ok(guard.clone())
    }
}

/// Built-in callback recording all emitted [`TrainingEvent`] values in memory.
#[derive(Debug, Clone, Default)]
pub struct HistoryCallback {
    handle: HistoryHandle,
}

impl HistoryCallback {
    /// Creates a new [`HistoryCallback`] paired with a cloneable [`HistoryHandle`].
    pub fn new() -> (Self, HistoryHandle) {
        let handle = HistoryHandle::default();
        (
            Self {
                handle: handle.clone(),
            },
            handle,
        )
    }

    /// Returns a clone of the shared [`HistoryHandle`].
    pub fn handle(&self) -> HistoryHandle {
        self.handle.clone()
    }
}

impl TrainingCallback for HistoryCallback {
    fn on_event(&mut self, event: &TrainingEvent) -> Result<()> {
        let mut guard = self
            .handle
            .events
            .lock()
            .map_err(|_| StanzaError::training("history callback lock poisoned"))?;
        guard.push(event.clone());
        Ok(())
    }
}

/// Built-in callback appending each [`TrainingEvent`] as one deterministic JSON line (JSONL).
#[derive(Debug, Clone)]
pub struct JsonlMetricsCallback {
    path: PathBuf,
}

impl JsonlMetricsCallback {
    /// Creates a [`JsonlMetricsCallback`] targeting `path` (creating parent directories if needed).
    ///
    /// When `truncate` is `true`, clears any existing file contents at creation time.
    pub fn new(path: impl AsRef<Path>, truncate: bool) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                StanzaError::io("create metrics directory", Some(parent.to_path_buf()), err)
            })?;
        }
        if truncate {
            fs::write(&path, "")
                .map_err(|err| StanzaError::io("truncate metrics file", Some(path.clone()), err))?;
        }
        Ok(Self { path })
    }

    /// Returns the output JSONL file path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl TrainingCallback for JsonlMetricsCallback {
    fn on_event(&mut self, event: &TrainingEvent) -> Result<()> {
        let line = serde_json::to_string(event)
            .map_err(|err| StanzaError::serialization("json", err.to_string()))?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|err| {
                StanzaError::io("open metrics JSONL file", Some(self.path.clone()), err)
            })?;
        writeln!(file, "{line}").map_err(|err| {
            StanzaError::io("write metrics JSONL line", Some(self.path.clone()), err)
        })?;
        file.flush().map_err(|err| {
            StanzaError::io("flush metrics JSONL file", Some(self.path.clone()), err)
        })
    }
}

/// Strongly typed summary returned upon completion of [`crate::engine::TrainingEngine::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrainingReport {
    /// Number of completed epochs (including any epochs completed prior to resume).
    pub completed_epochs: usize,
    /// Cumulative optimizer global step at completion.
    pub global_step: u64,
    /// Total micro-batches/steps skipped due to non-finite gradients under `SkipStep`.
    pub skipped_non_finite_steps: u64,
    /// `true` if training terminated early via early stopping.
    pub early_stopped: bool,
    /// 1-indexed epoch with the best monitored metric, if any.
    pub best_epoch: Option<usize>,
    /// Name of the monitored metric used for best-model tracking.
    pub best_metric_name: Option<String>,
    /// Best monitored metric value observed during training.
    pub best_metric: Option<f64>,
    /// Training loss of the final completed epoch, if any.
    pub final_train_loss: Option<f64>,
    /// Validation loss of the final evaluated epoch, if any.
    pub final_eval_loss: Option<f64>,
    /// Final base learning rate.
    pub final_learning_rate: f64,
    /// Per-epoch history recorded during this run.
    pub history: Vec<EpochMetrics>,
}

impl TrainingReport {
    /// Renders a pure, deterministic human-readable summary string without writing to stdout.
    pub fn format_summary(&self) -> String {
        let mut lines = Vec::new();
        lines.push(format!(
            "Training Report: epochs={} steps={} skipped_non_finite={} early_stopped={} final_lr={:.6}",
            self.completed_epochs,
            self.global_step,
            self.skipped_non_finite_steps,
            self.early_stopped,
            self.final_learning_rate
        ));
        if let (Some(name), Some(val), Some(ep)) =
            (&self.best_metric_name, self.best_metric, self.best_epoch)
        {
            lines.push(format!("Best: {name}={val:.6} at epoch {ep}"));
        }
        if let Some(loss) = self.final_train_loss {
            let eval_part = match self.final_eval_loss {
                Some(ev) => format!(" final_eval_loss={ev:.6}"),
                None => String::new(),
            };
            lines.push(format!("Final: train_loss={loss:.6}{eval_part}"));
        }
        for ep in &self.history {
            let eval_str = match ep.eval_loss {
                Some(v) => format!(" eval_loss={v:.6}"),
                None => String::new(),
            };
            let best_mark = if ep.is_best { " *" } else { "" };
            lines.push(format!(
                "  epoch {:>3}: step={} train_loss={:.6}{} lr={:.6}{}",
                ep.epoch, ep.global_step, ep.train_loss, eval_str, ep.learning_rate, best_mark
            ));
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-resf-training-metrics-{label}-{}-{seq}",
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

    #[test]
    fn metrics_and_callback_types_are_send_and_sync() {
        assert_send_sync::<EpochMetrics>();
        assert_send_sync::<TrainingEvent>();
        assert_send_sync::<TracingCallback>();
        assert_send_sync::<HistoryCallback>();
        assert_send_sync::<HistoryHandle>();
        assert_send_sync::<JsonlMetricsCallback>();
        assert_send_sync::<TrainingReport>();
        assert_send_sync::<Box<dyn TrainingCallback>>();
    }

    #[test]
    fn jsonl_and_history_callbacks_record_valid_deterministic_events() {
        let dir = TempDirGuard::new("jsonl");
        let log_path = dir.path.join("logs/metrics.jsonl");
        let mut jsonl = JsonlMetricsCallback::new(&log_path, true).unwrap();
        let (mut hist, handle) = HistoryCallback::new();
        let mut tracer = TracingCallback::new();

        let events = vec![
            TrainingEvent::RunStart {
                max_epochs: 2,
                resumed_from_epoch: None,
                trainable_params: 16,
            },
            TrainingEvent::TrainStep {
                epoch: 1,
                global_step: 1,
                loss: 0.75,
                learning_rate: 0.01,
                grad_norm: Some(1.2),
                skipped_non_finite: false,
            },
            TrainingEvent::RunEnd {
                completed_epochs: 2,
                global_step: 4,
                early_stopped: false,
                best_epoch: Some(2),
                best_metric: Some(0.25),
            },
        ];

        for ev in &events {
            jsonl.on_event(ev).unwrap();
            hist.on_event(ev).unwrap();
            tracer.on_event(ev).unwrap();
        }

        assert_eq!(handle.snapshot().unwrap(), events);

        let content = fs::read_to_string(&log_path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 3);
        let parsed: Vec<TrainingEvent> = lines
            .iter()
            .map(|l| stanza_resf_infra::serde::from_json_str(l).unwrap())
            .collect();
        assert_eq!(parsed, events);
    }
}
