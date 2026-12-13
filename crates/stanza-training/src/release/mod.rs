//! Release engineering utilities for batch `.pt` -> `safetensors` checkpoint conversion
//! and Stanford Stanza `resources_<ver>.json` manifest construction (`DQ-235`, `DQ-236`).
//!
//! Reuses layer-5 non-executing safe checkpoint loaders (`weights::*`) and layer-3 RFC 1321
//! streaming MD5 (`Md5Hasher`, `md5_file`), path-traversal guards (`ResourceCache`), and
//! referential-integrity manifest validation (`ResourceManifest::validate`) strictly unidirectionally
//! with zero new external crates.

// DD:DQ-235 — Exposes batch PyTorch .pt/.pth to canonical safetensors conversion with round-trip verification.
// DD:DQ-236 — Exposes deterministic release manifest builder with MD5 hashing and alternate_md5 carry-over.

/// Non-executing batch `.pt`/`.pth` to canonical `safetensors` converter and round-trip verifier.
pub mod convert;
/// Deterministic `resources_<ver>.json` release manifest builder and atomic writer.
pub mod manifest;

pub use convert::{
    BatchConvertConfig, BatchConvertReport, ConvertFailureRecord, ConvertOutputFormat,
    ConvertedArtifactReport, batch_convert_directory, convert_checkpoint_file,
};
pub use manifest::{
    LanguageReleaseSpec, ManifestBuildConfig, ManifestBuildReport, build_resource_manifest,
    compute_artifact_md5, write_resource_manifest,
};
