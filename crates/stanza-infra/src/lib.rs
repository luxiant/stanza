#![deny(unsafe_code)]
//! Layer-1 foundational utilities for the Rust Stanza workspace.
//!
//! Provides unified error handling, shared version and processor constants,
//! platform-aware resource path resolution, deterministic JSON/TOML helpers,
//! and subscriber-free tracing diagnostic helpers.

// DD:DQ-2 — Layer-1 foundational crate in the unidirectional multi-crate workspace.
// DD:DQ-4 — Enforce memory safety at the crate root via deny(unsafe_code).
// DD:DQ-10 — Re-exports unified StanzaError and Result at the crate root.

pub mod constants;
pub mod diag;
pub mod error;
pub mod paths;
pub mod serde;

pub use error::{Result, StanzaError};
