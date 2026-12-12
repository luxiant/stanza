//! Foundational neural network layers, deterministic initializers, Stanza dropout modules, and 1-D CNN blocks.

// DD:DQ-110 — Provides InitStrategy, Linear, Embedding, LayerNorm, and Activation with E404 validation.
// DD:DQ-111 — Provides stateless Dropout, LockedDropout, and WordDropout matching upstream dropout.py.
// DD:DQ-123 — Exposes PyTorch-layout Conv1d and parallel multi-kernel TextCnn blocks.

pub mod activation;
pub mod cnn;
pub mod dropout;
pub mod embedding;
pub mod init;
pub mod linear;
pub mod norm;

pub use activation::Activation;
pub use cnn::{Conv1d, Conv1dConfig, TextCnn, TextCnnConfig};
pub use dropout::{Dropout, LockedDropout, WordDropout};
pub use embedding::Embedding;
pub use init::InitStrategy;
pub use linear::Linear;
pub use norm::LayerNorm;
