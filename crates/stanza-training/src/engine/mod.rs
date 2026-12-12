//! Common Burn-inspired Candle training engine core.
//!
//! Organizes the training loop ([`crate::engine::trainer`]), dual atomic checkpointing
//! ([`crate::engine::checkpoint`]), patience-based early stopping
//! ([`crate::engine::early_stopping`]), and subscriber-free event callbacks and
//! reports ([`crate::engine::metrics`]).

// DD:DQ-203 — Exposes the Burn-to-Candle training engine core traits and orchestrator.
// DD:DQ-204 — Exposes dual checkpointing, retention strategies, and early stopping.
// DD:DQ-205 — Exposes event callbacks and strongly typed training reports.

/// Dual-layout atomic checkpointing (`best/` + `checkpoints/`) and snapshot retention.
pub mod checkpoint;
/// Serializable patience-based early stopping configuration and state.
pub mod early_stopping;
/// Subscriber-free event callbacks, JSONL logging, and strongly typed training reports.
pub mod metrics;
/// Core training/evaluation step traits and epoch orchestrator.
pub mod trainer;

pub use checkpoint::{
    CheckpointingStrategy, LoadedTrainingSnapshot, RngCursor, TRAINING_STATE_SCHEMA_VERSION,
    TrainingCheckpointer, TrainingStateManifest,
};
pub use early_stopping::{
    EarlyStoppingConfig, EarlyStoppingDecision, EarlyStoppingState, MetricDirection,
};
pub use metrics::{
    EpochMetrics, HistoryCallback, HistoryHandle, JsonlMetricsCallback, TracingCallback,
    TrainingCallback, TrainingEvent, TrainingReport,
};
pub use trainer::{
    EvalInterval, EvalStep, EvalStepOutput, NonFiniteGradPolicy, TrainStep, TrainStepOutput,
    TrainableModel, TrainingConfig, TrainingEngine,
};
