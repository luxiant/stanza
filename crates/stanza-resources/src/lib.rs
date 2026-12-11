#![deny(unsafe_code)]

//! Layer-3 resource configuration, language catalog, manifest, local cache,
//! resolution engine, checksum verification, safe archive extraction, blocking
//! HTTP transport adapter, and atomic downloader for Rust Stanza.
//!
//! This crate depends unidirectionally on layer-1 [`stanza_infra`] (and never on
//! layer-2 `stanza-doc` or layer-4 pipeline modules). It provides nine domain modules:
//! - [`config`]: [`DownloadMethod`], environment variable constants, [`PRETRAIN_NAMES`],
//!   and [`ResourceConfig`] with pure URL assembly helpers.
//! - [`lang`]: [`LanguageCatalog`] and canonical language-code/alias/RTL resolution.
//! - [`manifest`]: strongly typed [`ResourceManifest`] with deterministic JSON I/O
//!   and integrity validation.
//! - [`cache`]: [`ResourceCache`] local layout with path-traversal guards and
//!   [`InstalledInventory`] scanning/formatting.
//! - [`resolver`]: pure resolution engine producing [`DownloadPlan`] and
//!   [`ResolvedPipelineResources`] (for layer-4 `stanza-pipeline`).
//! - [`checksum`]: pure-Rust RFC 1321 MD5 streaming verification for Stanza manifests.
//! - [`archive`]: two-phase safe ZIP extraction with Zip Slip and Zip Bomb defenses.
//! - [`transport`]: blocking [`ResourceTransport`] trait, [`HttpTransport`], [`ProxyConfig`],
//!   and Hugging Face Hub URL inspection.
//! - [`mod@download`]: atomic downloader ([`download()`], [`download_with_options`],
//!   [`download_with_transport`]), [`fetch_or_load_manifest`], and layer-4
//!   [`prepare_pipeline_resources`].

// DD:DQ-4 — Enforces #![deny(unsafe_code)] at crate root.
// DD:DQ-45 — Establishes layer-3 stanza-resources depending unidirectionally on layer-1 stanza-infra.
// DD:DQ-47 — Preserves Send + Sync value semantics without third-party concrete types in public APIs.
// DD:DQ-48 — Excludes Java CoreNLP installation helpers and release preparation scripts from runtime layer 3.
// DD:DQ-63 — Completes the 9-module unidirectional layer-3 stanza-resources architecture.

pub mod archive;
pub mod cache;
pub mod checksum;
pub mod config;
pub mod download;
pub mod lang;
mod lang_tables;
pub mod manifest;
pub mod resolver;
pub mod transport;

pub use archive::{
    DEFAULT_MAX_ENTRIES, DEFAULT_MAX_ENTRY_BYTES, DEFAULT_MAX_TOTAL_BYTES, ExtractOptions,
    ExtractReport, extract_zip_safely,
};
pub use cache::{
    DEFAULT_ZIP_FILENAME, InstalledInventory, InstalledLanguage, InstalledModel,
    MODEL_FILE_EXTENSION, RESOURCES_MANIFEST_FILENAME, ResourceCache,
};
pub use checksum::{
    HashingWriter, MD5_DIGEST_LEN, MD5_HEX_LEN, Md5Hasher, STREAM_BUFFER_SIZE, md5_bytes, md5_file,
    normalize_md5_hex, verify_md5,
};
pub use config::{
    DEFAULT_MODEL_URL, DEFAULT_RESOURCES_BRANCH, DEFAULT_RESOURCES_URL, DownloadMethod,
    ENV_MODEL_URL, ENV_RESOURCES_URL, ENV_RESOURCES_VERSION, PRETRAIN_NAMES, ResourceConfig,
    STANFORDNLP_RESOURCES_URL, STANZA_RESOURCES_GITHUB,
};
pub use download::{
    DownloadOptions, DownloadReport, DownloadedArtifact, download, download_with_options,
    download_with_transport, fetch_or_load_manifest, prepare_pipeline_resources,
    prepare_pipeline_resources_with_transport,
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
pub use transport::{
    DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_REDIRECTS, DEFAULT_MAX_RETRIES, DEFAULT_READ_TIMEOUT,
    ENV_HF_TOKEN, ENV_HUGGING_FACE_HUB_TOKEN, HUGGING_FACE_HOST, HfResolveTarget, HttpTransport,
    ProxyConfig, ResourceTransport, TransferRequest, TransferResponse, TransportConfig,
    is_retryable_network_error, parse_hf_resolve_url,
};
