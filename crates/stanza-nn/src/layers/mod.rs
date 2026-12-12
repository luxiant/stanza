//! Foundational neural network layers, deterministic initializers, and Stanza dropout modules.

// DD:DQ-110 — Provides InitStrategy, Linear, Embedding, LayerNorm, and Activation with E404 validation.
// DD:DQ-111 — Provides stateless Dropout, LockedDropout, and WordDropout matching upstream dropout.py.

pub mod activation;
pub mod dropout;
pub mod embedding;
pub mod init;
pub mod linear;
pub mod norm;

pub use activation::Activation;
pub use dropout::{Dropout, LockedDropout, WordDropout};
pub use embedding::Embedding;
pub use init::InitStrategy;
pub use linear::Linear;
pub use norm::LayerNorm;
