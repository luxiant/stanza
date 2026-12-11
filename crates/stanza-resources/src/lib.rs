#![deny(unsafe_code)]

//! Layer-3 offline resource configuration, language catalog, manifest, local cache,
//! and pure resolution engine for Rust Stanza.
//!
//! This crate depends unidirectionally on layer-1 [`stanza_infra`] (and never on
//! layer-2 `stanza-doc` or layer-4 pipeline modules). It provides five offline domain
//! modules:
//! - [`config`]: [`DownloadMethod`], environment variable constants, [`PRETRAIN_NAMES`],
//!   and [`ResourceConfig`] with pure URL assembly helpers.
//! - [`lang`]: [`LanguageCatalog`] and canonical language-code/alias/RTL resolution.
//! - [`manifest`]: strongly typed [`ResourceManifest`] with deterministic JSON I/O
//!   and integrity validation.
//! - [`cache`]: [`ResourceCache`] local layout with path-traversal guards and
//!   [`InstalledInventory`] scanning/formatting.
//! - [`resolver`]: pure resolution engine producing [`DownloadPlan`] (for `resources-2`
//!   transport) and [`ResolvedPipelineResources`] (for layer-4 `stanza-pipeline`).

// DD:DQ-4 — Enforces #![deny(unsafe_code)] at crate root.
// DD:DQ-45 — Establishes layer-3 stanza-resources depending unidirectionally on layer-1 stanza-infra.
// DD:DQ-47 — Preserves Send + Sync value semantics without third-party concrete types in public APIs.
// DD:DQ-48 — Excludes Java CoreNLP installation helpers and release preparation scripts from runtime layer 3.

pub mod cache;
pub mod config;
pub mod lang;
mod lang_tables;
pub mod manifest;
pub mod resolver;

pub use cache::{
    DEFAULT_ZIP_FILENAME, InstalledInventory, InstalledLanguage, InstalledModel,
    MODEL_FILE_EXTENSION, RESOURCES_MANIFEST_FILENAME, ResourceCache,
};
pub use config::{
    DEFAULT_MODEL_URL, DEFAULT_RESOURCES_BRANCH, DEFAULT_RESOURCES_URL, DownloadMethod,
    ENV_MODEL_URL, ENV_RESOURCES_URL, ENV_RESOURCES_VERSION, PRETRAIN_NAMES, ResourceConfig,
    STANFORDNLP_RESOURCES_URL, STANZA_RESOURCES_GITHUB,
};
pub use lang::{
    LanguageCatalog, MULTILINGUAL_LANG_CODE, canonicalize_lang, canonicalize_lang_with_aliases,
    is_right_to_left, known_lang_codes, lang2lcode, lcode2lang, lookup_lang_code, lookup_lang_name,
    resolve_lang_code,
};
pub use manifest::{
    LanguageManifestEntry, LanguageResources, ModelDependency, ModelEntry, PackageProcessors,
    ResourceManifest,
};
pub use resolver::{
    DEFAULT_EXTERNAL_VARIANTS, DownloadItem, DownloadPlan, IDENTITY_LEMMA_PACKAGE, PackageSpec,
    ProcessorSpec, ResolvedModel, ResolvedPipelineResources, ResolvedProcessor, ResourceRequest,
    build_download_plan, resolve_pipeline_resources,
};
