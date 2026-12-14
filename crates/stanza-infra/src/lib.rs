#![deny(unsafe_code)]
//! Layer-1 foundational utilities for the `stanza-resf` workspace.
//!
//! `stanza-resf-infra` defines the unified [`StanzaError`] and [`Result`] types, shared version and
//! processor constants, platform-aware resource cache path resolution, deterministic JSON and
//! TOML helpers, and subscriber-free tracing diagnostics. Most users should depend on the
//! top-level `stanza-resf` facade crate rather than this component directly.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`constants`] | Baseline version labels, [`constants::ProcessorName`], and language-code normalization |
//! | [`diag`] | Subscriber-free `tracing` diagnostic macros and helpers |
//! | [`error`] | Unified [`StanzaError`] enum (`E001`–`E512`) and [`Result`] alias |
//! | [`paths`] | Environment-aware resource directory resolution (`STANZA_RESOURCES_DIR`) |
//! | [`serde`] | Deterministic JSON and TOML serialization utilities |
//!
//! # Quick Start
//!
//! ```rust
//! use std::path::PathBuf;
//! use stanza_resf_infra::paths::{ENV_RESOURCES_DIR, resolve_resources_dir};
//!
//! # fn main() -> stanza_resf_infra::Result<()> {
//! let dir = resolve_resources_dir(
//! |key| (key == ENV_RESOURCES_DIR).then(|| "/tmp/stanza-models".to_string()),
//! None,
//! )?;
//! assert_eq!(dir, PathBuf::from("/tmp/stanza-models"));
//! # Ok(())
//! # }
//! ```

// DD:DQ-2 — Layer-1 foundational crate in the unidirectional multi-crate workspace.
// DD:DQ-4 — Enforce memory safety at the crate root via deny(unsafe_code).
// DD:DQ-10 — Re-exports unified StanzaError and Result at the crate root.
// DD:DQ-268 — Formats layer-1 crate documentation with module table, facade note, and offline doctest.

pub mod constants;
pub mod diag;
pub mod error;
pub mod paths;
pub mod serde;

pub use error::{Result, StanzaError};
