//! Pure-Rust optimizers, gradient clipping/accumulation, and learning-rate schedulers.

// DD:DQ-99 — Adopts Burn-inspired optimizer state records, gradient clipping, and scheduler contracts.
// DD:DQ-112 — Implements six pure-Rust optimizers and Stanza-aligned build_optimizer factory.
// DD:DQ-113 — Implements GradClip, GradAccumulator, and serializable LrScheduler contracts.

pub mod clip;
pub mod optimizer;
pub mod scheduler;

pub use clip::{GradAccumulator, GradClip, clip_gradients};
pub use optimizer::{
    AdaDelta, AdaGrad, Adam, AdamW, Optimizer, OptimizerConfig, OptimizerState, ParamGroupRule,
    ParamOptimState, RmsProp, Sgd, StepStats, build_optimizer,
};
pub use scheduler::{
    ConstantLr, LinearWarmupCosineLr, LrScheduler, PlateauMode, ReduceOnPlateauLr, SchedulerState,
    StepLr,
};
