//! Deep biaffine Universal Dependencies graph parser (`DepparseModel`, `DepparseProcessor`).
//!
//! Mirrors `stanza/models/depparse/{model.py, head_constraints.py, trainer.py, data.py}`
//! (`v1.15.1`) and `stanza/pipeline/depparse_processor.py`.

// DD:DQ-143 — Exposes DepparseConfig, DepparseModel, DepparseProcessor, DepparseProcessorFactory, and head constraint resolution.

mod head_constraints;
mod model;
mod processor;

pub use head_constraints::{
    HeadConstraintViolation, deprel_constraint_group, find_head_constraint_violations,
    resolve_head_constraint_violations,
};
pub use model::{
    DepparseBatchScores, DepparseConfig, DepparseGoldArc, DepparseModel, DepparsePrediction,
    DepparseWordInput,
};
pub use processor::{DepparseProcessor, DepparseProcessorFactory};
