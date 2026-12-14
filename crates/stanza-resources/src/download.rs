//! Atomic resource downloader, manifest loader, `stanza_resf::download` entry points,
//! and layer-4 `stanza-resf-pipeline` resource preparation.

// DD:DQ-4 — Enforces pure safe Rust without unsafe blocks.
// DD:DQ-60 — Implements blocking synchronous download entry points without async runtimes.
// DD:DQ-63 — Completes the 9-module unidirectional layer-3 stanza-resf-resources architecture.
// DD:DQ-68 — Streams into same-filesystem temporary files with Drop cleanup, MD5 check, and atomic replace.
// DD:DQ-69 — Extracts default.zip via two-phase safe archive extraction while preserving the archive file.
// DD:DQ-70 — Provides DownloadOptions builder, DownloadReport, fetch_or_load_manifest, and 3-tier download APIs.
// DD:DQ-71 — Provides prepare_pipeline_resources for unidirectional layer-4 stanza-resf-pipeline initialization.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::error::{Result, StanzaError};

use crate::archive::{
    ExtractOptions, create_unique_temp_file, extract_zip_safely, replace_file_atomically,
};
use crate::cache::{DEFAULT_ZIP_FILENAME, ResourceCache};
use crate::checksum::{HashingWriter, md5_file, verify_md5};
use crate::config::{DownloadMethod, ResourceConfig};
use crate::manifest::ResourceManifest;
use crate::resolver::{
    PackageSpec, ProcessorSpec, ResolvedModel, ResolvedPipelineResources, ResourceRequest,
    resolve_pipeline_resources,
};
use crate::transport::{
    HttpTransport, ProxyConfig, ResourceTransport, TransferRequest, TransferResponse,
    TransportConfig, is_retryable_network_error,
};

// DD:DQ-269 — Adds 4-part Rustdoc and examples to DownloadOptions, download, download_with_options, and prepare_pipeline_resources.
/// Builder-style configuration for [`download_with_options`] and [`download_with_transport`].
///
/// Mirrors Stanford Python Stanza `v1.15.1` `stanza.download(...)` defaults:
/// - `package = PackageSpec::Default`
/// - `processors = ProcessorSpec::Default`
/// - `download_method = DownloadMethod::DownloadResources`
/// - `prefer_default_zip = true`
/// - `maybe_add_mwt = true`
/// - `allow_pretrain = true`
///
/// # Thread Safety
///
/// `DownloadOptions` is `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Consolidates `stanza.download` keyword arguments into a `#[non_exhaustive]` typed struct
/// with explicit proxy, timeout, and archive safety limits.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_resources::{DownloadMethod, DownloadOptions};
///
/// let opts = DownloadOptions::new("en")
///     .with_download_method(DownloadMethod::ReuseResources);
/// assert_eq!(opts.lang(), "en");
/// assert_eq!(opts.download_method(), DownloadMethod::ReuseResources);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DownloadOptions {
    lang: String,
    package: PackageSpec,
    processors: ProcessorSpec,
    download_method: DownloadMethod,
    prefer_default_zip: bool,
    maybe_add_mwt: bool,
    allow_pretrain: bool,
    external_variants: BTreeMap<String, BTreeSet<String>>,
    resource_config: Option<ResourceConfig>,
    model_dir: Option<PathBuf>,
    resources_url: Option<String>,
    resources_version: Option<String>,
    resources_branch: Option<String>,
    model_url: Option<String>,
    transport_config: TransportConfig,
    extract_options: ExtractOptions,
}

impl DownloadOptions {
    // DD:DQ-73 — Defaults allow_pretrain to true for download() parity while prepare_pipeline_resources forces false.
    /// Creates download options for `lang` with upstream `stanza.download` defaults.
    pub fn new(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            package: PackageSpec::Default,
            processors: ProcessorSpec::Default,
            download_method: DownloadMethod::DownloadResources,
            prefer_default_zip: true,
            maybe_add_mwt: true,
            allow_pretrain: true,
            external_variants: BTreeMap::new(),
            resource_config: None,
            model_dir: None,
            resources_url: None,
            resources_version: None,
            resources_branch: None,
            model_url: None,
            transport_config: TransportConfig::new(),
            extract_options: ExtractOptions::new(),
        }
    }

    /// Sets the [`PackageSpec`].
    pub fn with_package(mut self, package: PackageSpec) -> Self {
        self.package = package;
        self
    }

    /// Sets the [`ProcessorSpec`].
    pub fn with_processors(mut self, processors: ProcessorSpec) -> Self {
        self.processors = processors;
        self
    }

    /// Sets the [`DownloadMethod`] policy.
    pub const fn with_download_method(mut self, download_method: DownloadMethod) -> Self {
        self.download_method = download_method;
        self
    }

    /// Controls whether default-only requests (`PackageSpec::Default` + `ProcessorSpec::Default`)
    /// prefer downloading and extracting `default.zip` when `default_md5` is present.
    pub const fn with_prefer_default_zip(mut self, prefer_default_zip: bool) -> Self {
        self.prefer_default_zip = prefer_default_zip;
        self
    }

    /// Controls automatic MWT addition when `tokenize` is requested without `mwt`.
    pub const fn with_maybe_add_mwt(mut self, maybe_add_mwt: bool) -> Self {
        self.maybe_add_mwt = maybe_add_mwt;
        self
    }

    /// Controls whether auxiliary pretrain categories (`PRETRAIN_NAMES`) may be requested directly
    /// as top-level processors (defaults to `true` for `download`, matching upstream `common.py`).
    pub const fn with_allow_pretrain(mut self, allow_pretrain: bool) -> Self {
        self.allow_pretrain = allow_pretrain;
        self
    }

    /// Registers a single custom non-downloaded external variant `(processor, variant)`.
    pub fn with_external_variant(
        mut self,
        processor: impl Into<String>,
        variant: impl Into<String>,
    ) -> Self {
        let proc_key = processor.into().trim().to_ascii_lowercase();
        let var_key = variant.into().trim().to_ascii_lowercase();
        if !proc_key.is_empty() && !var_key.is_empty() {
            self.external_variants
                .entry(proc_key)
                .or_default()
                .insert(var_key);
        }
        self
    }

    /// Registers multiple custom non-downloaded external variants `(processor, variant)`.
    pub fn with_external_variants<I, P, V>(mut self, variants: I) -> Self
    where
        I: IntoIterator<Item = (P, V)>,
        P: Into<String>,
        V: Into<String>,
    {
        for (processor, variant) in variants {
            self = self.with_external_variant(processor, variant);
        }
        self
    }

    /// Supplies a complete [`ResourceConfig`] overriding environment-derived defaults.
    pub fn with_resource_config(mut self, resource_config: ResourceConfig) -> Self {
        self.resource_config = Some(resource_config);
        self
    }

    /// Overrides the local model cache root directory (`model_dir`).
    pub fn with_model_dir(mut self, model_dir: impl Into<PathBuf>) -> Self {
        self.model_dir = Some(model_dir.into());
        self
    }

    /// Overrides the base URL (or `"stanford"`/`"stanfordnlp"` alias) for `resources_<ver>.json`.
    pub fn with_resources_url(mut self, resources_url: impl Into<String>) -> Self {
        self.resources_url = Some(resources_url.into());
        self
    }

    /// Overrides the manifest resources version string.
    pub fn with_resources_version(mut self, resources_version: impl Into<String>) -> Self {
        self.resources_version = Some(resources_version.into());
        self
    }

    /// Overrides the Git branch on `stanfordnlp/stanza-resources` for default manifest fetches.
    pub fn with_resources_branch(mut self, branch: impl Into<String>) -> Self {
        self.resources_branch = Some(branch.into());
        self
    }

    /// Overrides the model download URL template (`"default"` delegates to manifest `url`).
    pub fn with_model_url(mut self, model_url: impl Into<String>) -> Self {
        self.model_url = Some(model_url.into());
        self
    }

    /// Sets the [`TransportConfig`] controlling timeouts, redirects, retries, proxy, and HF auth.
    pub fn with_transport_config(mut self, transport_config: TransportConfig) -> Self {
        self.transport_config = transport_config;
        self
    }

    /// Convenience modifier updating [`ProxyConfig`] inside [`TransportConfig`].
    pub fn with_proxy(mut self, proxy: ProxyConfig) -> Self {
        self.transport_config = self.transport_config.with_proxy(proxy);
        self
    }

    /// Sets the [`ExtractOptions`] applied when extracting `default.zip`.
    pub const fn with_extract_options(mut self, extract_options: ExtractOptions) -> Self {
        self.extract_options = extract_options;
        self
    }

    /// Returns the raw requested language identifier.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the configured [`PackageSpec`].
    pub const fn package(&self) -> &PackageSpec {
        &self.package
    }

    /// Returns the configured [`ProcessorSpec`].
    pub const fn processors(&self) -> &ProcessorSpec {
        &self.processors
    }

    /// Returns the configured [`DownloadMethod`].
    pub const fn download_method(&self) -> DownloadMethod {
        self.download_method
    }

    /// Returns whether `default.zip` archive download is preferred for default-only requests.
    pub const fn prefer_default_zip(&self) -> bool {
        self.prefer_default_zip
    }

    /// Returns whether automatic MWT addition is enabled.
    pub const fn maybe_add_mwt(&self) -> bool {
        self.maybe_add_mwt
    }

    /// Returns whether direct requests for `PRETRAIN_NAMES` categories are allowed.
    pub const fn allow_pretrain(&self) -> bool {
        self.allow_pretrain
    }

    /// Returns caller-injected external variants keyed by processor name.
    pub const fn external_variants(&self) -> &BTreeMap<String, BTreeSet<String>> {
        &self.external_variants
    }

    /// Returns the optional explicit [`ResourceConfig`].
    pub const fn resource_config(&self) -> Option<&ResourceConfig> {
        self.resource_config.as_ref()
    }

    /// Returns the configured [`TransportConfig`].
    pub const fn transport_config(&self) -> &TransportConfig {
        &self.transport_config
    }

    /// Returns the configured [`ExtractOptions`].
    pub const fn extract_options(&self) -> &ExtractOptions {
        &self.extract_options
    }

    /// Builds a [`ResourceRequest`] matching these download options.
    pub fn to_resource_request(&self) -> ResourceRequest {
        let mut req = ResourceRequest::new(&self.lang)
            .with_package(self.package.clone())
            .with_processors(self.processors.clone())
            .with_download_method(self.download_method)
            .with_maybe_add_mwt(self.maybe_add_mwt)
            .with_allow_pretrain(self.allow_pretrain)
            .with_prefer_default_zip(self.prefer_default_zip);

        for (processor, variants) in &self.external_variants {
            for variant in variants {
                req = req.with_external_variant(processor, variant);
            }
        }
        req
    }

    fn resolve_resource_config(&self) -> Result<ResourceConfig> {
        let mut cfg = if let Some(explicit) = &self.resource_config {
            explicit.clone()
        } else if let Some(dir) = &self.model_dir {
            ResourceConfig::new(dir)
        } else {
            ResourceConfig::from_env()?
        };

        if let Some(dir) = &self.model_dir {
            cfg = cfg.with_model_dir(dir);
        }
        if let Some(url) = &self.resources_url {
            cfg = cfg.with_resources_url(url);
        }
        if let Some(ver) = &self.resources_version {
            cfg = cfg.with_resources_version(ver);
        }
        if let Some(branch) = &self.resources_branch {
            cfg = cfg.with_resources_branch(branch);
        }
        if let Some(model_url) = &self.model_url {
            cfg = cfg.with_model_url(model_url);
        }

        Ok(cfg)
    }
}

/// Metadata describing a single artifact verified or downloaded during [`download_with_transport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DownloadedArtifact {
    processor: String,
    package: String,
    local_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    remote_url: Option<String>,
    bytes_written: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    md5: Option<String>,
    reused_cache: bool,
    is_archive: bool,
}

impl DownloadedArtifact {
    /// Returns the processor category (or `"zip"` for `default.zip`).
    pub fn processor(&self) -> &str {
        &self.processor
    }

    /// Returns the package name (or `"default.zip"` for an archive bundle).
    pub fn package(&self) -> &str {
        &self.package
    }

    /// Returns the destination path inside the local resource cache.
    pub fn local_path(&self) -> &Path {
        &self.local_path
    }

    /// Returns the remote URL if the artifact was fetched over the transport.
    pub fn remote_url(&self) -> Option<&str> {
        self.remote_url.as_deref()
    }

    /// Returns the number of bytes downloaded over the transport (`0` when reused from cache).
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Returns the verified MD5 digest of the artifact on disk.
    pub fn md5(&self) -> Option<&str> {
        self.md5.as_deref()
    }

    /// Returns `true` if a valid cached file was reused without remote transfer.
    pub const fn reused_cache(&self) -> bool {
        self.reused_cache
    }

    /// Returns `true` if this artifact is a ZIP archive (`default.zip`).
    pub const fn is_archive(&self) -> bool {
        self.is_archive
    }
}

/// Summary report returned by [`download`], [`download_with_options`], and
/// [`download_with_transport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DownloadReport {
    lang: String,
    model_dir: PathBuf,
    download_method: DownloadMethod,
    manifest_fetched: bool,
    artifacts: Vec<DownloadedArtifact>,
    extracted_files: Vec<PathBuf>,
    total_downloaded_bytes: u64,
}

impl DownloadReport {
    /// Returns the resolved canonical language code.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the local cache root directory used for this download.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Returns the [`DownloadMethod`] policy applied to this download.
    pub const fn download_method(&self) -> DownloadMethod {
        self.download_method
    }

    /// Returns `true` if `resources.json` was fetched from remote during this call.
    pub const fn manifest_fetched(&self) -> bool {
        self.manifest_fetched
    }

    /// Returns the ordered list of verified or downloaded artifacts.
    pub fn artifacts(&self) -> &[DownloadedArtifact] {
        &self.artifacts
    }

    /// Returns the list of files extracted from `default.zip` (empty if no extraction occurred).
    pub fn extracted_files(&self) -> &[PathBuf] {
        &self.extracted_files
    }

    /// Returns the total bytes transferred over the network for artifacts during this call.
    pub const fn total_downloaded_bytes(&self) -> u64 {
        self.total_downloaded_bytes
    }
}

/// Loads `resources.json` from the local cache or fetches, validates, and atomically persists it
/// according to `download_method`.
///
/// Returns `(manifest, fetched_from_remote)`.
///
/// # Errors
///
/// - [`DownloadMethod::None`]: returns [`StanzaError::Resource`] (`E201`) if local
///   `resources.json` does not exist, or [`StanzaError::Manifest`] (`E202`) if it is malformed.
/// - [`DownloadMethod::ReuseResources`]: reuses a valid local `resources.json` without network
///   I/O; fetches and validates remotely when absent (or corrupted).
/// - [`DownloadMethod::DownloadResources`]: fetches remotely, parses and validates (`E202`), and
///   atomically saves into `cache.resources_json_path()`.
pub fn fetch_or_load_manifest(
    config: &ResourceConfig,
    cache: &ResourceCache,
    download_method: DownloadMethod,
    transport_config: &TransportConfig,
    transport: &dyn ResourceTransport,
) -> Result<(ResourceManifest, bool)> {
    let manifest_path = cache.resources_json_path();

    match download_method {
        DownloadMethod::None => {
            if !manifest_path.exists() {
                return Err(StanzaError::resource(format!(
                    "resource manifest not found at '{}' while DownloadMethod::None is active",
                    manifest_path.display()
                )));
            }
            let manifest = ResourceManifest::load_file(&manifest_path)?;
            Ok((manifest, false))
        }
        DownloadMethod::ReuseResources => {
            if manifest_path.exists()
                && let Ok(manifest) = ResourceManifest::load_file(&manifest_path)
            {
                return Ok((manifest, false));
            }
            let manifest =
                download_and_commit_manifest(config, &manifest_path, transport_config, transport)?;
            Ok((manifest, true))
        }
        DownloadMethod::DownloadResources => {
            let manifest =
                download_and_commit_manifest(config, &manifest_path, transport_config, transport)?;
            Ok((manifest, true))
        }
    }
}

/// Downloads default resources for `lang` using default [`DownloadOptions`] and [`HttpTransport`].
///
/// # Errors
///
/// Returns [`StanzaError`] on environment (`E004`), configuration (`E005`), resource (`E201`),
/// manifest (`E202`), network (`E203`), checksum (`E204`), archive (`E205`), or I/O (`E001`) errors.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Mirrors `stanza.download(lang)` while returning a structured [`DownloadReport`] and verifying
/// MD5 checksums and ZIP archive safety atomically.
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf_resources::download;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let report = download("en")?;
/// assert_eq!(report.lang(), "en");
/// # Ok(())
/// # }
/// ```
pub fn download(lang: &str) -> Result<DownloadReport> {
    download_with_options(&DownloadOptions::new(lang))
}

/// Downloads resources configured by `options` using the default [`HttpTransport`] (or pure
/// offline verification without constructing a network client when [`DownloadMethod::None`] is set).
///
/// # Errors
///
/// Propagates [`StanzaError`] from transport construction or [`download_with_transport`]
/// (`E001`, `E004`, `E005`, `E201`–`E205`).
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Accepts a typed [`DownloadOptions`] builder instead of variadic keyword arguments.
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf_resources::{DownloadMethod, DownloadOptions, download_with_options};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let opts = DownloadOptions::new("en")
///     .with_download_method(DownloadMethod::ReuseResources);
/// let report = download_with_options(&opts)?;
/// assert_eq!(report.lang(), "en");
/// # Ok(())
/// # }
/// ```
pub fn download_with_options(options: &DownloadOptions) -> Result<DownloadReport> {
    if options.download_method == DownloadMethod::None {
        let offline = OfflineGuardTransport;
        return download_with_transport(options, &offline);
    }

    let transport = HttpTransport::new(options.transport_config.clone())?;
    download_with_transport(options, &transport)
}

/// Downloads resources configured by `options` through an injected [`ResourceTransport`],
/// enabling fully deterministic offline tests without network access.
///
/// # Errors
///
/// Returns [`StanzaError`] on resource resolution (`E201`), manifest (`E202`), network (`E203`),
/// checksum (`E204`), archive (`E205`), configuration (`E005`), environment (`E004`), or I/O (`E001`)
/// failures.
pub fn download_with_transport(
    options: &DownloadOptions,
    transport: &dyn ResourceTransport,
) -> Result<DownloadReport> {
    let config = options.resolve_resource_config()?;
    let cache = ResourceCache::new(config.model_dir());

    let (manifest, manifest_fetched) = fetch_or_load_manifest(
        &config,
        &cache,
        options.download_method,
        &options.transport_config,
        transport,
    )?;

    let request = options.to_resource_request();
    let resolved = resolve_pipeline_resources(&request, &manifest, &cache)?;
    let (canonical_lang, lang_resources) = manifest.resolve_lang(request.lang())?;
    let required_models = collect_required_models(&resolved);

    let mut artifacts: Vec<DownloadedArtifact> = Vec::new();
    let mut extracted_files: Vec<PathBuf> = Vec::new();
    let mut total_downloaded_bytes: u64 = 0;

    if options.download_method == DownloadMethod::None {
        for model in &required_models {
            if model.local_path().exists() {
                let label = format!(
                    "{}/{}/{}",
                    canonical_lang,
                    model.processor(),
                    model.package()
                );
                let actual = md5_file(model.local_path())?;
                verify_md5(&actual, model.md5(), model.alternate_md5(), &label)?;
                artifacts.push(DownloadedArtifact {
                    processor: model.processor().to_owned(),
                    package: model.package().to_owned(),
                    local_path: model.local_path().to_path_buf(),
                    remote_url: None,
                    bytes_written: 0,
                    md5: Some(actual),
                    reused_cache: true,
                    is_archive: false,
                });
            }
        }
        resolved.ensure_all_present()?;
        return Ok(DownloadReport {
            lang: canonical_lang.to_owned(),
            model_dir: config.model_dir().to_path_buf(),
            download_method: options.download_method,
            manifest_fetched,
            artifacts,
            extracted_files,
            total_downloaded_bytes,
        });
    }

    let default_zip_md5 = if options.prefer_default_zip
        && matches!(options.package, PackageSpec::Default)
        && matches!(options.processors, ProcessorSpec::Default)
    {
        lang_resources.default_md5()
    } else {
        None
    };

    if let Some(expected_md5) = default_zip_md5 {
        let alternate_md5 = lang_resources.alternate_default_md5();
        let zip_path = cache.default_zip_path(canonical_lang)?;
        let zip_label = format!("{canonical_lang}/{DEFAULT_ZIP_FILENAME}");

        let existing_valid_md5 =
            check_existing_file_md5(&zip_path, expected_md5, alternate_md5, &zip_label)?;

        let (reused_zip, zip_bytes, zip_md5, remote_url) = if let Some(valid_md5) =
            existing_valid_md5
        {
            (true, 0u64, valid_md5, None)
        } else {
            let url =
                config.expand_model_url(manifest.url(), canonical_lang, DEFAULT_ZIP_FILENAME)?;
            let fetched = download_verified_file(
                &url,
                &zip_path,
                expected_md5,
                alternate_md5,
                &zip_label,
                &options.transport_config,
                transport,
            )?;
            total_downloaded_bytes = total_downloaded_bytes.saturating_add(fetched.bytes_written);
            (false, fetched.bytes_written, fetched.actual_md5, Some(url))
        };

        // DD:DQ-73 — Preserves default.zip after extraction and skips re-extraction under ReuseResources when valid.
        let models_all_valid = all_models_present_and_valid(canonical_lang, &required_models)?;
        let should_extract = options.download_method == DownloadMethod::DownloadResources
            || !reused_zip
            || !models_all_valid;

        if should_extract {
            let lang_dir = cache.lang_dir(canonical_lang)?;
            let extract_report =
                extract_zip_safely(&zip_path, &lang_dir, &options.extract_options)?;
            extracted_files = extract_report.extracted_files().to_vec();
        }

        artifacts.push(DownloadedArtifact {
            processor: "zip".to_owned(),
            package: DEFAULT_ZIP_FILENAME.to_owned(),
            local_path: zip_path,
            remote_url,
            bytes_written: zip_bytes,
            md5: Some(zip_md5),
            reused_cache: reused_zip,
            is_archive: true,
        });
    } else {
        for model in &required_models {
            let label = format!(
                "{}/{}/{}",
                canonical_lang,
                model.processor(),
                model.package()
            );
            let existing_valid = check_existing_file_md5(
                model.local_path(),
                model.md5(),
                model.alternate_md5(),
                &label,
            )?;

            if let Some(valid_md5) = existing_valid {
                artifacts.push(DownloadedArtifact {
                    processor: model.processor().to_owned(),
                    package: model.package().to_owned(),
                    local_path: model.local_path().to_path_buf(),
                    remote_url: None,
                    bytes_written: 0,
                    md5: Some(valid_md5),
                    reused_cache: true,
                    is_archive: false,
                });
                continue;
            }

            let rel_filename = format!("{}/{}.pt", model.processor(), model.package());
            let url = config.expand_model_url(manifest.url(), canonical_lang, &rel_filename)?;
            let fetched = download_verified_file(
                &url,
                model.local_path(),
                model.md5(),
                model.alternate_md5(),
                &label,
                &options.transport_config,
                transport,
            )?;
            total_downloaded_bytes = total_downloaded_bytes.saturating_add(fetched.bytes_written);
            artifacts.push(DownloadedArtifact {
                processor: model.processor().to_owned(),
                package: model.package().to_owned(),
                local_path: model.local_path().to_path_buf(),
                remote_url: Some(url),
                bytes_written: fetched.bytes_written,
                md5: Some(fetched.actual_md5),
                reused_cache: false,
                is_archive: false,
            });
        }
    }

    Ok(DownloadReport {
        lang: canonical_lang.to_owned(),
        model_dir: config.model_dir().to_path_buf(),
        download_method: options.download_method,
        manifest_fetched,
        artifacts,
        extracted_files,
        total_downloaded_bytes,
    })
}

/// Prepares all local model files required by a layer-4 pipeline initialization request using
/// the default [`HttpTransport`] (or offline verification for [`DownloadMethod::None`]).
///
/// Always forces `prefer_default_zip = false` and `allow_pretrain = false`, downloading only
/// missing or corrupted individual model files and transitive auxiliary dependencies.
///
/// # Errors
///
/// Propagates [`StanzaError`] from transport creation or
/// [`prepare_pipeline_resources_with_transport`] (`E001`, `E005`, `E201`–`E205`).
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces implicit pipeline-side resource downloads with an explicit layer-3 resolution step
/// returning [`ResolvedPipelineResources`].
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf_resources::{
///     DownloadMethod, ResourceConfig, ResourceRequest, TransportConfig,
///     prepare_pipeline_resources,
/// };
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let req = ResourceRequest::new("en").with_download_method(DownloadMethod::ReuseResources);
/// let cfg = ResourceConfig::from_env()?;
/// let resolved = prepare_pipeline_resources(&req, &cfg, &TransportConfig::new())?;
/// assert_eq!(resolved.lang(), "en");
/// # Ok(())
/// # }
/// ```
pub fn prepare_pipeline_resources(
    request: &ResourceRequest,
    config: &ResourceConfig,
    transport_config: &TransportConfig,
) -> Result<ResolvedPipelineResources> {
    if request.download_method() == DownloadMethod::None {
        let offline = OfflineGuardTransport;
        return prepare_pipeline_resources_with_transport(
            request,
            config,
            transport_config,
            &offline,
        );
    }

    let transport = HttpTransport::new(transport_config.clone())?;
    prepare_pipeline_resources_with_transport(request, config, transport_config, &transport)
}

/// Prepares all local model files required by a layer-4 `stanza-resf-pipeline` initialization request
/// using an injected [`ResourceTransport`].
///
/// - Enforces `prefer_default_zip = false` and `allow_pretrain = false`.
/// - Under [`DownloadMethod::None`], performs zero network calls, verifies MD5 checksums of
///   present local models (`E204` on corruption), and enforces [`ResolvedPipelineResources::ensure_all_present`]
///   (`E201` on missing models).
/// - Under [`DownloadMethod::ReuseResources`] and [`DownloadMethod::DownloadResources`], reuses
///   valid cached models and downloads only missing or checksum-corrupted individual `.pt` files
///   before returning a refreshed [`ResolvedPipelineResources`] with every model present.
///
/// # Errors
///
/// Returns [`StanzaError`] on manifest (`E202`), resource (`E201`), network (`E203`), checksum
/// (`E204`), configuration (`E005`), or I/O (`E001`) failures.
pub fn prepare_pipeline_resources_with_transport(
    request: &ResourceRequest,
    config: &ResourceConfig,
    transport_config: &TransportConfig,
    transport: &dyn ResourceTransport,
) -> Result<ResolvedPipelineResources> {
    let cache = ResourceCache::new(config.model_dir());
    let (manifest, _fetched) = fetch_or_load_manifest(
        config,
        &cache,
        request.download_method(),
        transport_config,
        transport,
    )?;

    let pipeline_request = request
        .clone()
        .with_prefer_default_zip(false)
        .with_allow_pretrain(false);

    let resolved = resolve_pipeline_resources(&pipeline_request, &manifest, &cache)?;
    let required_models = collect_required_models(&resolved);
    let canonical_lang = resolved.lang();

    if pipeline_request.download_method() == DownloadMethod::None {
        for model in &required_models {
            if model.local_path().exists() {
                let label = format!(
                    "{}/{}/{}",
                    canonical_lang,
                    model.processor(),
                    model.package()
                );
                let actual = md5_file(model.local_path())?;
                verify_md5(&actual, model.md5(), model.alternate_md5(), &label)?;
            }
        }
        resolved.ensure_all_present()?;
        return Ok(resolved);
    }

    for model in &required_models {
        let label = format!(
            "{}/{}/{}",
            canonical_lang,
            model.processor(),
            model.package()
        );
        let existing_valid = check_existing_file_md5(
            model.local_path(),
            model.md5(),
            model.alternate_md5(),
            &label,
        )?;
        if existing_valid.is_some() {
            continue;
        }

        let rel_filename = format!("{}/{}.pt", model.processor(), model.package());
        let url = config.expand_model_url(manifest.url(), canonical_lang, &rel_filename)?;
        download_verified_file(
            &url,
            model.local_path(),
            model.md5(),
            model.alternate_md5(),
            &label,
            transport_config,
            transport,
        )?;
    }

    let refreshed = resolve_pipeline_resources(&pipeline_request, &manifest, &cache)?;
    refreshed.ensure_all_present()?;
    Ok(refreshed)
}

struct VerifiedDownload {
    bytes_written: u64,
    actual_md5: String,
}

fn collect_required_models(resolved: &ResolvedPipelineResources) -> Vec<ResolvedModel> {
    let mut required: Vec<ResolvedModel> = Vec::new();
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();

    for proc_name in resolved.processor_order() {
        if let Some(proc_res) = resolved.processor(proc_name) {
            for model in proc_res.models() {
                if seen.insert((model.processor().to_owned(), model.package().to_owned())) {
                    required.push(model.clone());
                }
            }
        }
    }
    for dep in resolved.dependencies() {
        if seen.insert((dep.processor().to_owned(), dep.package().to_owned())) {
            required.push(dep.clone());
        }
    }

    required
}

// DD:DQ-73 — Accepts either primary md5 or rolling alternate_md5 via verify_md5 during cache revalidation.
fn check_existing_file_md5(
    path: &Path,
    expected: &str,
    alternate: Option<&str>,
    label: &str,
) -> Result<Option<String>> {
    if !path.exists() {
        return Ok(None);
    }
    let actual = md5_file(path)?;
    match verify_md5(&actual, expected, alternate, label) {
        Ok(()) => Ok(Some(actual)),
        Err(StanzaError::Checksum { .. }) => Ok(None),
        Err(other) => Err(other),
    }
}

fn all_models_present_and_valid(lang: &str, models: &[ResolvedModel]) -> Result<bool> {
    for model in models {
        let label = format!("{}/{}/{}", lang, model.processor(), model.package());
        let valid = check_existing_file_md5(
            model.local_path(),
            model.md5(),
            model.alternate_md5(),
            &label,
        )?;
        if valid.is_none() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn download_and_commit_manifest(
    config: &ResourceConfig,
    manifest_path: &Path,
    transport_config: &TransportConfig,
    transport: &dyn ResourceTransport,
) -> Result<ResourceManifest> {
    let url = config.resolve_resources_json_url()?;
    let parent_dir = manifest_path.parent().ok_or_else(|| {
        StanzaError::resource(format!(
            "manifest path '{}' has no parent directory",
            manifest_path.display()
        ))
    })?;

    let request = TransferRequest::new(&url);
    let max_retries = transport_config.max_retries();

    for attempt in 0..=max_retries {
        let (file, mut guard) = create_unique_temp_file(parent_dir, "resources_json")?;
        let mut hashing_writer = HashingWriter::new(file);

        match transport.fetch_to_writer(&request, &mut hashing_writer) {
            Ok(_resp) => {
                hashing_writer.flush().map_err(|err| {
                    StanzaError::io(
                        "flush downloaded manifest temporary file",
                        Some(guard.path().to_path_buf()),
                        err,
                    )
                })?;
                let (file, _hex) = hashing_writer.into_inner_and_hex();
                file.sync_data().map_err(|err| {
                    StanzaError::io(
                        "sync downloaded manifest temporary file",
                        Some(guard.path().to_path_buf()),
                        err,
                    )
                })?;
                drop(file);

                let raw = fs::read_to_string(guard.path()).map_err(|err| {
                    StanzaError::io(
                        "read downloaded manifest temporary file",
                        Some(guard.path().to_path_buf()),
                        err,
                    )
                })?;
                let manifest = ResourceManifest::from_json_str(&raw)?;
                manifest.validate()?;

                replace_file_atomically(guard.path(), manifest_path)?;
                guard.commit();
                return Ok(manifest);
            }
            Err(err) => {
                drop(hashing_writer);
                drop(guard);
                if attempt < max_retries && is_retryable_network_error(&err) {
                    continue;
                }
                return Err(err);
            }
        }
    }

    Err(StanzaError::network(
        None,
        format!("exhausted retries downloading manifest from '{url}'"),
    ))
}

fn download_verified_file(
    url: &str,
    target_path: &Path,
    expected_md5: &str,
    alternate_md5: Option<&str>,
    target_label: &str,
    transport_config: &TransportConfig,
    transport: &dyn ResourceTransport,
) -> Result<VerifiedDownload> {
    let parent_dir = target_path.parent().ok_or_else(|| {
        StanzaError::resource(format!(
            "target path '{}' has no parent directory",
            target_path.display()
        ))
    })?;

    let request = TransferRequest::new(url);
    let max_retries = transport_config.max_retries();

    for attempt in 0..=max_retries {
        let (file, mut guard) = create_unique_temp_file(parent_dir, "stanza_dl")?;
        let mut hashing_writer = HashingWriter::new(file);

        match transport.fetch_to_writer(&request, &mut hashing_writer) {
            Ok(_resp) => {
                hashing_writer.flush().map_err(|err| {
                    StanzaError::io(
                        "flush downloaded temporary file",
                        Some(guard.path().to_path_buf()),
                        err,
                    )
                })?;
                let bytes_written = hashing_writer.bytes_written();
                let (file, actual_md5) = hashing_writer.into_inner_and_hex();
                file.sync_data().map_err(|err| {
                    StanzaError::io(
                        "sync downloaded temporary file",
                        Some(guard.path().to_path_buf()),
                        err,
                    )
                })?;
                drop(file);

                verify_md5(&actual_md5, expected_md5, alternate_md5, target_label)?;

                replace_file_atomically(guard.path(), target_path)?;
                guard.commit();
                return Ok(VerifiedDownload {
                    bytes_written,
                    actual_md5,
                });
            }
            Err(err) => {
                drop(hashing_writer);
                drop(guard);
                if attempt < max_retries && is_retryable_network_error(&err) {
                    continue;
                }
                return Err(err);
            }
        }
    }

    Err(StanzaError::network(
        None,
        format!("exhausted retries downloading '{target_label}' from '{url}'"),
    ))
}

struct OfflineGuardTransport;

impl ResourceTransport for OfflineGuardTransport {
    fn fetch_to_writer(
        &self,
        request: &TransferRequest,
        _writer: &mut dyn Write,
    ) -> Result<TransferResponse> {
        Err(StanzaError::network(
            None,
            format!(
                "network access attempted for '{}' while DownloadMethod::None is active",
                request.url()
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use zip::CompressionMethod;
    use zip::write::SimpleFileOptions;

    use crate::checksum::md5_bytes;
    use crate::manifest::{LanguageResources, ModelDependency, ModelEntry, PackageProcessors};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_dir(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_download_test_{}_{}_{}",
            std::process::id(),
            seq,
            label
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    enum MockOutcome {
        Bytes(Vec<u8>),
        Error(Option<u16>, String),
    }

    struct MockTransport {
        routes: Mutex<BTreeMap<String, VecDeque<MockOutcome>>>,
        calls: Mutex<Vec<String>>,
    }

    impl MockTransport {
        fn new() -> Self {
            Self {
                routes: Mutex::new(BTreeMap::new()),
                calls: Mutex::new(Vec::new()),
            }
        }

        fn push_bytes(&self, url: &str, bytes: Vec<u8>) {
            self.routes
                .lock()
                .unwrap()
                .entry(url.to_owned())
                .or_default()
                .push_back(MockOutcome::Bytes(bytes));
        }

        fn push_error(&self, url: &str, status: Option<u16>, message: &str) {
            self.routes
                .lock()
                .unwrap()
                .entry(url.to_owned())
                .or_default()
                .push_back(MockOutcome::Error(status, message.to_owned()));
        }

        fn call_count(&self, url: &str) -> usize {
            self.calls
                .lock()
                .unwrap()
                .iter()
                .filter(|u| u.as_str() == url)
                .count()
        }

        fn total_calls(&self) -> usize {
            self.calls.lock().unwrap().len()
        }
    }

    impl ResourceTransport for MockTransport {
        fn fetch_to_writer(
            &self,
            request: &TransferRequest,
            writer: &mut dyn Write,
        ) -> Result<TransferResponse> {
            self.calls.lock().unwrap().push(request.url().to_owned());
            let outcome = self
                .routes
                .lock()
                .unwrap()
                .get_mut(request.url())
                .and_then(VecDeque::pop_front);

            match outcome {
                Some(MockOutcome::Bytes(bytes)) => {
                    writer
                        .write_all(&bytes)
                        .map_err(|e| StanzaError::io("write mock response", None, e))?;
                    Ok(TransferResponse::new(
                        request.url(),
                        200,
                        bytes.len() as u64,
                        Some(bytes.len() as u64),
                    ))
                }
                Some(MockOutcome::Error(status, msg)) => Err(StanzaError::network(status, msg)),
                None => Err(StanzaError::network(
                    Some(404),
                    format!("unexpected mock URL '{}'", request.url()),
                )),
            }
        }
    }

    fn build_zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            for &(name, data) in entries {
                writer.start_file(name, opts).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        cursor.into_inner()
    }

    struct SampleFixture {
        manifest_json: String,
        zip_bytes: Vec<u8>,
        tok_bytes: Vec<u8>,
        pos_bytes: Vec<u8>,
        pos_alt_bytes: Vec<u8>,
        pretrain_bytes: Vec<u8>,
    }

    fn sample_fixture() -> SampleFixture {
        let tok_bytes = b"tok-ewt-v1".to_vec();
        let pos_bytes = b"pos-ewt-v1".to_vec();
        let pos_alt_bytes = b"pos-ewt-prev".to_vec();
        let pretrain_bytes = b"pretrain-conll17-v1".to_vec();
        let zip_bytes = build_zip_bytes(&[
            ("tokenize/ewt.pt", &tok_bytes),
            ("pos/ewt.pt", &pos_bytes),
            ("pretrain/conll17.pt", &pretrain_bytes),
        ]);

        let lang_res = LanguageResources::new()
            .with_lang_name("English")
            .with_default_md5(md5_bytes(&zip_bytes))
            .with_package(
                "default",
                PackageProcessors::new()
                    .with_processor("tokenize", "ewt")
                    .with_processor("pos", "ewt"),
            )
            .with_model("tokenize", "ewt", ModelEntry::new(md5_bytes(&tok_bytes)))
            .with_model(
                "pos",
                "ewt",
                ModelEntry::new(md5_bytes(&pos_bytes))
                    .with_alternate_md5(md5_bytes(&pos_alt_bytes))
                    .with_dependencies(vec![ModelDependency::new("pretrain", "conll17")]),
            )
            .with_model(
                "pretrain",
                "conll17",
                ModelEntry::new(md5_bytes(&pretrain_bytes)),
            );

        let manifest =
            ResourceManifest::new("https://mock.stanza.test/{resources_version}/{lang}/{filename}")
                .unwrap()
                .with_language("en", lang_res);

        SampleFixture {
            manifest_json: manifest.to_json_string_pretty().unwrap(),
            zip_bytes,
            tok_bytes,
            pos_bytes,
            pos_alt_bytes,
            pretrain_bytes,
        }
    }

    #[test]
    fn download_types_are_send_and_sync_and_defaults_match_contract() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DownloadOptions>();
        assert_send_sync::<DownloadedArtifact>();
        assert_send_sync::<DownloadReport>();

        let opts = DownloadOptions::new("en");
        assert_eq!(opts.lang(), "en");
        assert_eq!(opts.package(), &PackageSpec::Default);
        assert_eq!(opts.processors(), &ProcessorSpec::Default);
        assert_eq!(opts.download_method(), DownloadMethod::DownloadResources);
        assert!(opts.prefer_default_zip());
        assert!(opts.maybe_add_mwt());
        assert!(opts.allow_pretrain());
    }

    #[test]
    fn default_zip_download_preserves_archive_and_reuse_skips_reextract_when_valid() {
        let root = unique_dir("default_zip");
        let SampleFixture {
            manifest_json,
            zip_bytes,
            tok_bytes,
            pos_bytes,
            pretrain_bytes,
            ..
        } = sample_fixture();
        let manifest_url = "https://mock.stanza.test/resources/resources_1.15.0.json";
        let zip_url = "https://mock.stanza.test/1.15.0/en/default.zip";

        let transport = MockTransport::new();
        transport.push_bytes(manifest_url, manifest_json.into_bytes());
        transport.push_bytes(zip_url, zip_bytes);

        let opts = DownloadOptions::new("en")
            .with_model_dir(&root)
            .with_resources_url("https://mock.stanza.test/resources")
            .with_resources_version("1.15.0");

        let report = download_with_transport(&opts, &transport).unwrap();
        assert_eq!(report.lang(), "en");
        assert!(report.manifest_fetched());
        assert_eq!(report.artifacts().len(), 1);
        assert!(report.artifacts()[0].is_archive());
        assert!(!report.artifacts()[0].reused_cache());
        assert_eq!(report.extracted_files().len(), 3);
        // default.zip MUST be preserved on disk after extraction.
        assert!(root.join("en/default.zip").exists());
        assert_eq!(
            fs::read(root.join("en/tokenize/ewt.pt")).unwrap(),
            tok_bytes
        );
        assert_eq!(fs::read(root.join("en/pos/ewt.pt")).unwrap(), pos_bytes);
        assert_eq!(
            fs::read(root.join("en/pretrain/conll17.pt")).unwrap(),
            pretrain_bytes
        );

        // ReuseResources with valid default.zip and valid extracted models skips both download and extraction.
        let reuse_opts = opts
            .clone()
            .with_download_method(DownloadMethod::ReuseResources);
        let reuse_report = download_with_transport(&reuse_opts, &transport).unwrap();
        assert!(!reuse_report.manifest_fetched());
        assert!(reuse_report.artifacts()[0].reused_cache());
        assert!(reuse_report.extracted_files().is_empty());
        assert_eq!(transport.total_calls(), 2);

        // If a single extracted model is removed, ReuseResources re-extracts from preserved default.zip without downloading.
        fs::remove_file(root.join("en/pos/ewt.pt")).unwrap();
        let reextract_report = download_with_transport(&reuse_opts, &transport).unwrap();
        assert!(reextract_report.artifacts()[0].reused_cache());
        assert_eq!(reextract_report.extracted_files().len(), 3);
        assert!(root.join("en/pos/ewt.pt").exists());
        assert_eq!(transport.total_calls(), 2);

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn individual_download_retries_503_fails_fast_on_404_and_recovers_corrupt_cache() {
        let root = unique_dir("retry_and_recovery");
        let SampleFixture {
            manifest_json,
            pos_bytes,
            pos_alt_bytes,
            pretrain_bytes,
            ..
        } = sample_fixture();
        let manifest_url = "https://mock.stanza.test/resources/resources_1.15.0.json";
        let pos_url = "https://mock.stanza.test/1.15.0/en/pos/ewt.pt";
        let pretrain_url = "https://mock.stanza.test/1.15.0/en/pretrain/conll17.pt";

        let transport = MockTransport::new();
        transport.push_bytes(manifest_url, manifest_json.clone().into_bytes());
        // Transient 503 followed by alternate_md5 payload succeeds.
        transport.push_error(pos_url, Some(503), "service unavailable");
        transport.push_bytes(pos_url, pos_alt_bytes.clone());
        transport.push_bytes(pretrain_url, pretrain_bytes.clone());

        let opts = DownloadOptions::new("en")
            .with_model_dir(&root)
            .with_resources_url("https://mock.stanza.test/resources")
            .with_resources_version("1.15.0")
            .with_processors(ProcessorSpec::from_comma_separated("pos").unwrap())
            .with_package(PackageSpec::None);

        let report = download_with_transport(&opts, &transport).unwrap();
        assert_eq!(transport.call_count(pos_url), 2);
        assert_eq!(report.artifacts().len(), 2);
        assert_eq!(fs::read(root.join("en/pos/ewt.pt")).unwrap(), pos_alt_bytes);

        // Existing cache matching alternate_md5 is accepted as valid under DownloadMethod::None.
        let offline_opts = opts.clone().with_download_method(DownloadMethod::None);
        let offline_report = download_with_transport(&offline_opts, &transport).unwrap();
        assert_eq!(offline_report.artifacts().len(), 2);
        assert!(offline_report.artifacts().iter().all(|a| a.reused_cache()));

        // Corrupt cached file -> DownloadMethod::None fails with E204 without network calls.
        let calls_before = transport.total_calls();
        fs::write(root.join("en/pos/ewt.pt"), b"corrupted").unwrap();
        let err_offline = download_with_transport(&offline_opts, &transport).unwrap_err();
        assert_eq!(err_offline.code(), "E204");
        assert_eq!(transport.total_calls(), calls_before);

        // Online ReuseResources repairs corrupted cache by re-downloading.
        transport.push_bytes(pos_url, pos_bytes.clone());
        let reuse_opts = opts
            .clone()
            .with_download_method(DownloadMethod::ReuseResources);
        let repaired = download_with_transport(&reuse_opts, &transport).unwrap();
        assert!(!repaired.artifacts()[0].reused_cache());
        assert_eq!(fs::read(root.join("en/pos/ewt.pt")).unwrap(), pos_bytes);

        // Permanent 404 must fail immediately without retrying and leave no stray .tmp files.
        fs::remove_file(root.join("en/pos/ewt.pt")).unwrap();
        transport.push_error(pos_url, Some(404), "not found");
        transport.push_bytes(pos_url, pos_bytes);
        let count_before_404 = transport.call_count(pos_url);
        let err_404 = download_with_transport(&reuse_opts, &transport).unwrap_err();
        assert_eq!(err_404.code(), "E203");
        assert_eq!(transport.call_count(pos_url), count_before_404 + 1);
        let leftover_tmps: Vec<_> = fs::read_dir(root.join("en/pos"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmps.is_empty());

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn prepare_pipeline_resources_downloads_individual_models_and_enforces_offline_checks() {
        let root = unique_dir("pipeline_prep");
        let SampleFixture {
            manifest_json,
            tok_bytes,
            pos_bytes,
            pretrain_bytes,
            ..
        } = sample_fixture();
        let manifest_url = "https://mock.stanza.test/resources/resources_1.15.0.json";
        let tok_url = "https://mock.stanza.test/1.15.0/en/tokenize/ewt.pt";
        let pos_url = "https://mock.stanza.test/1.15.0/en/pos/ewt.pt";
        let pretrain_url = "https://mock.stanza.test/1.15.0/en/pretrain/conll17.pt";

        let config = ResourceConfig::new(&root)
            .with_resources_url("https://mock.stanza.test/resources")
            .with_resources_version("1.15.0");
        let transport_cfg = TransportConfig::new();
        let transport = MockTransport::new();

        // DownloadMethod::None with missing manifest returns E201 without network calls.
        let offline_req = ResourceRequest::new("en").with_download_method(DownloadMethod::None);
        let err = prepare_pipeline_resources_with_transport(
            &offline_req,
            &config,
            &transport_cfg,
            &transport,
        )
        .unwrap_err();
        assert_eq!(err.code(), "E201");
        assert_eq!(transport.total_calls(), 0);

        // Online prepare_pipeline_resources downloads individual .pt files (never default.zip).
        transport.push_bytes(manifest_url, manifest_json.into_bytes());
        transport.push_bytes(tok_url, tok_bytes);
        transport.push_bytes(pos_url, pos_bytes);
        transport.push_bytes(pretrain_url, pretrain_bytes);

        let online_req = ResourceRequest::new("en")
            .with_prefer_default_zip(true)
            .with_allow_pretrain(true)
            .with_download_method(DownloadMethod::DownloadResources);
        let resolved = prepare_pipeline_resources_with_transport(
            &online_req,
            &config,
            &transport_cfg,
            &transport,
        )
        .unwrap();
        assert!(resolved.missing_models().is_empty());
        assert!(!root.join("en/default.zip").exists());
        assert!(root.join("en/tokenize/ewt.pt").exists());
        assert!(root.join("en/pos/ewt.pt").exists());
        assert!(root.join("en/pretrain/conll17.pt").exists());

        // Offline prepare_pipeline_resources succeeds now that all models are valid on disk.
        let offline_ok = prepare_pipeline_resources_with_transport(
            &offline_req,
            &config,
            &transport_cfg,
            &transport,
        )
        .unwrap();
        assert!(offline_ok.missing_models().is_empty());

        // Direct pretrain request is rejected because prepare_pipeline_resources forces allow_pretrain = false.
        let pretrain_req = ResourceRequest::new("en")
            .with_package(PackageSpec::None)
            .with_processors(ProcessorSpec::from_comma_separated("pretrain").unwrap())
            .with_allow_pretrain(true)
            .with_download_method(DownloadMethod::None);
        let pretrain_err = prepare_pipeline_resources_with_transport(
            &pretrain_req,
            &config,
            &transport_cfg,
            &transport,
        )
        .unwrap_err();
        assert_eq!(pretrain_err.code(), "E201");

        fs::remove_dir_all(&root).unwrap();
    }
}
