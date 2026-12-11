//! Pure, deterministic resource resolution engine, download planning, and
//! layer-4 pipeline resource contracts.

// DD:DQ-55 — Implements strongly typed ResourceRequest, PackageSpec, and ProcessorSpec resolution.
// DD:DQ-56 — Expands model dependencies recursively with cycle blocking and unidirectional variant filtering.
// DD:DQ-57 — Splits DownloadPlan (for resources-2) and ResolvedPipelineResources (for layer-4 pipeline).
// DD:DQ-47 — Guarantees Send + Sync value semantics without third-party concrete types.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_infra::constants::{LEMMA, MWT, ProcessorName, TOKENIZE};
use stanza_infra::error::{Result, StanzaError};

use crate::cache::{DEFAULT_ZIP_FILENAME, ResourceCache};
use crate::config::{DownloadMethod, PRETRAIN_NAMES, ResourceConfig};
use crate::manifest::{LanguageResources, ResourceManifest};

/// Special non-downloaded lemmatizer package name (`lemma = "identity"`).
pub const IDENTITY_LEMMA_PACKAGE: &str = "identity";

// DD:DQ-59 — Embeds non-JVM external tokenizers, excludes CoreNLP converter, and allows caller injection.
/// Built-in layer-3 table of non-downloaded external processor variants.
///
/// Mirrors Stanford Stanza `v1.15.1` non-JVM external tokenizers while excluding
/// CoreNLP's `depparse/converter` variant per `rej:java-corenlp-bridge`.
/// Additional custom variants can be injected per request via
/// [`ResourceRequest::with_external_variant`].
pub const DEFAULT_EXTERNAL_VARIANTS: &[(&str, &str)] = &[
    (TOKENIZE, "jieba"),
    (TOKENIZE, "spacy"),
    (TOKENIZE, "sudachipy"),
    (TOKENIZE, "pythainlp"),
];

/// Strongly typed package selection corresponding to Python Stanza's `package` parameter.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PackageSpec {
    /// Use the language's `"default"` package bundle.
    #[default]
    Default,
    /// Use a specific named package (for example `"ewt"`, `"default_fast"`, `"default_accurate"`).
    Single(String),
    /// Disable package-level expansion and resolve solely from explicit processor overrides.
    None,
    /// Per-processor package map paired with [`ProcessorSpec::List`].
    PerProcessor(BTreeMap<String, String>),
}

/// Strongly typed processor selection corresponding to Python Stanza's `processors` parameter.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProcessorSpec {
    /// Use all non-optional processors declared by the selected [`PackageSpec`].
    #[default]
    Default,
    /// Explicit list of processor names (each paired with `PackageSpec` or `"default"`).
    List(Vec<String>),
    /// Explicit processor-to-package(s) mapping supporting multi-package processors such as `ner`.
    Overrides(BTreeMap<String, Vec<String>>),
}

impl ProcessorSpec {
    /// Parses a comma-separated processor string (for example `"tokenize, pos, lemma"`) into
    /// [`ProcessorSpec::List`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if the input is empty or contains any empty
    /// comma-separated segment.
    pub fn from_comma_separated(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(StanzaError::resource(
                "comma-separated processor specification must not be empty",
            ));
        }

        let mut list = Vec::new();
        for part in trimmed.split(',') {
            let item = part.trim().to_ascii_lowercase();
            if item.is_empty() {
                return Err(StanzaError::resource(format!(
                    "empty processor name in comma-separated list '{raw}'"
                )));
            }
            list.push(item);
        }

        Ok(Self::List(list))
    }

    /// Builds [`ProcessorSpec::Overrides`] from a single-package-per-processor map.
    pub fn from_single_overrides(overrides: BTreeMap<String, String>) -> Self {
        let map = overrides
            .into_iter()
            .map(|(proc_name, pkg)| (proc_name, vec![pkg]))
            .collect();
        Self::Overrides(map)
    }

    /// Builds [`ProcessorSpec::Overrides`] from a multi-package-per-processor map.
    pub fn from_multi_overrides(overrides: BTreeMap<String, Vec<String>>) -> Self {
        Self::Overrides(overrides)
    }
}

/// Pure resource resolution request accepted by [`resolve_pipeline_resources`] and
/// [`build_download_plan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ResourceRequest {
    lang: String,
    package: PackageSpec,
    processors: ProcessorSpec,
    download_method: DownloadMethod,
    maybe_add_mwt: bool,
    allow_pretrain: bool,
    prefer_default_zip: bool,
    external_variants: BTreeMap<String, BTreeSet<String>>,
}

impl ResourceRequest {
    /// Creates a new request for `lang` with upstream defaults (`PackageSpec::Default`,
    /// `ProcessorSpec::Default`, `DownloadMethod::DownloadResources`, `maybe_add_mwt = true`,
    /// `allow_pretrain = false`, `prefer_default_zip = false`).
    pub fn new(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            package: PackageSpec::Default,
            processors: ProcessorSpec::Default,
            download_method: DownloadMethod::default(),
            maybe_add_mwt: true,
            allow_pretrain: false,
            prefer_default_zip: false,
            external_variants: BTreeMap::new(),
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
    pub fn with_download_method(mut self, download_method: DownloadMethod) -> Self {
        self.download_method = download_method;
        self
    }

    /// Controls automatic MWT addition when `tokenize` is requested without `mwt`
    /// (disable when `tokenize_pretokenized` is active).
    pub fn with_maybe_add_mwt(mut self, maybe_add_mwt: bool) -> Self {
        self.maybe_add_mwt = maybe_add_mwt;
        self
    }

    /// Controls whether auxiliary pretrain categories (`PRETRAIN_NAMES`) may be requested directly
    /// as top-level processors (used by direct model downloads).
    pub fn with_allow_pretrain(mut self, allow_pretrain: bool) -> Self {
        self.allow_pretrain = allow_pretrain;
        self
    }

    /// Controls whether default-only downloads (`PackageSpec::Default` + `ProcessorSpec::Default`)
    /// schedule a single `default.zip` archive item when `default_md5` is available.
    pub fn with_prefer_default_zip(mut self, prefer_default_zip: bool) -> Self {
        self.prefer_default_zip = prefer_default_zip;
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

    /// Returns the raw requested language identifier.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the requested [`PackageSpec`].
    pub fn package(&self) -> &PackageSpec {
        &self.package
    }

    /// Returns the requested [`ProcessorSpec`].
    pub fn processors(&self) -> &ProcessorSpec {
        &self.processors
    }

    /// Returns the requested [`DownloadMethod`].
    pub const fn download_method(&self) -> DownloadMethod {
        self.download_method
    }

    /// Returns whether automatic MWT addition is enabled.
    pub const fn maybe_add_mwt(&self) -> bool {
        self.maybe_add_mwt
    }

    /// Returns whether direct requests for `PRETRAIN_NAMES` categories are allowed.
    pub const fn allow_pretrain(&self) -> bool {
        self.allow_pretrain
    }

    /// Returns whether `default.zip` archive downloads are preferred for default-only requests.
    pub const fn prefer_default_zip(&self) -> bool {
        self.prefer_default_zip
    }

    /// Returns caller-injected external non-downloaded variants keyed by processor name.
    pub fn external_variants(&self) -> &BTreeMap<String, BTreeSet<String>> {
        &self.external_variants
    }
}

/// Concrete local model file resolved from the manifest and checked against [`ResourceCache`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ResolvedModel {
    processor: String,
    package: String,
    local_path: PathBuf,
    md5: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alternate_md5: Option<String>,
    is_present: bool,
}

impl ResolvedModel {
    /// Returns the processor or auxiliary model category (for example `"pos"`, `"pretrain"`).
    pub fn processor(&self) -> &str {
        &self.processor
    }

    /// Returns the resolved model package name.
    pub fn package(&self) -> &str {
        &self.package
    }

    /// Returns the expected local cache path (`<model_dir>/<lang>/<processor>/<package>.pt`).
    pub fn local_path(&self) -> &Path {
        &self.local_path
    }

    /// Returns the expected primary MD5 hex digest from the manifest.
    pub fn md5(&self) -> &str {
        &self.md5
    }

    /// Returns the optional rolling-release alternate MD5 digest from the manifest.
    pub fn alternate_md5(&self) -> Option<&str> {
        self.alternate_md5.as_deref()
    }

    /// Returns `true` if the model file is currently present on disk in [`ResourceCache`].
    pub const fn is_present(&self) -> bool {
        self.is_present
    }
}

/// Resolved configuration for a single processor consumed by layer-4 `stanza-pipeline`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ResolvedProcessor {
    processor: String,
    packages: Vec<String>,
    models: Vec<ResolvedModel>,
    dependencies: Vec<ResolvedModel>,
    is_external_variant: bool,
    is_identity: bool,
}

impl ResolvedProcessor {
    /// Returns the canonical processor name.
    pub fn processor(&self) -> &str {
        &self.processor
    }

    /// Returns the ordered list of resolved package names (supports multi-package `ner`).
    pub fn packages(&self) -> &[String] {
        &self.packages
    }

    /// Returns the downloadable model files for this processor (empty for identity or external variants).
    pub fn models(&self) -> &[ResolvedModel] {
        &self.models
    }

    /// Returns the deduplicated transitive auxiliary dependencies required by this processor.
    pub fn dependencies(&self) -> &[ResolvedModel] {
        &self.dependencies
    }

    /// Returns `true` if this processor uses a non-downloaded external variant (such as `spacy`).
    pub const fn is_external_variant(&self) -> bool {
        self.is_external_variant
    }

    /// Returns `true` if this processor uses the non-downloaded identity lemmatizer (`lemma = "identity"`).
    pub const fn is_identity(&self) -> bool {
        self.is_identity
    }
}

/// Layer-4 pipeline resource contract produced by [`resolve_pipeline_resources`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ResolvedPipelineResources {
    lang: String,
    download_method: DownloadMethod,
    processor_order: Vec<String>,
    processors: BTreeMap<String, ResolvedProcessor>,
    dependencies: Vec<ResolvedModel>,
    missing_models: Vec<ResolvedModel>,
}

impl ResolvedPipelineResources {
    /// Returns the resolved canonical language code.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the [`DownloadMethod`] policy associated with this resolution.
    pub const fn download_method(&self) -> DownloadMethod {
        self.download_method
    }

    /// Returns the canonical execution/load order of resolved processor names.
    pub fn processor_order(&self) -> &[String] {
        &self.processor_order
    }

    /// Returns the map of resolved processors keyed by processor name.
    pub fn processors(&self) -> &BTreeMap<String, ResolvedProcessor> {
        &self.processors
    }

    /// Looks up a single resolved processor by name.
    pub fn processor(&self, name: &str) -> Option<&ResolvedProcessor> {
        self.processors.get(name)
    }

    /// Returns the deduplicated list of all auxiliary dependencies across all processors.
    pub fn dependencies(&self) -> &[ResolvedModel] {
        &self.dependencies
    }

    /// Returns every required processor or dependency model missing from the local cache.
    pub fn missing_models(&self) -> &[ResolvedModel] {
        &self.missing_models
    }

    /// Verifies that every required local model file is present on disk.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) enumerating every missing model and its
    /// expected local path if one or more models are absent.
    pub fn ensure_all_present(&self) -> Result<()> {
        if self.missing_models.is_empty() {
            return Ok(());
        }

        let details = self
            .missing_models
            .iter()
            .map(|m| format!("{}/{} ({})", m.processor, m.package, m.local_path.display()))
            .collect::<Vec<_>>()
            .join(", ");

        Err(StanzaError::resource(format!(
            "missing {} required model file(s) for language '{}': {details}",
            self.missing_models.len(),
            self.lang
        )))
    }
}

/// Single downloadable file item scheduled in [`DownloadPlan`] for `resources-2` transport execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DownloadItem {
    processor: String,
    package: String,
    remote_url: String,
    local_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_md5: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alternate_md5: Option<String>,
    is_archive: bool,
}

impl DownloadItem {
    /// Returns the processor category (or `"zip"` when `is_archive()` is `true`).
    pub fn processor(&self) -> &str {
        &self.processor
    }

    /// Returns the package name (or `"default.zip"` when `is_archive()` is `true`).
    pub fn package(&self) -> &str {
        &self.package
    }

    /// Returns the fully expanded remote download URL.
    pub fn remote_url(&self) -> &str {
        &self.remote_url
    }

    /// Returns the destination path inside [`ResourceCache`].
    pub fn local_path(&self) -> &Path {
        &self.local_path
    }

    /// Returns the expected primary MD5 hex digest, if specified by the manifest.
    pub fn expected_md5(&self) -> Option<&str> {
        self.expected_md5.as_deref()
    }

    /// Returns the optional rolling-release alternate MD5 hex digest, if specified.
    pub fn alternate_md5(&self) -> Option<&str> {
        self.alternate_md5.as_deref()
    }

    /// Returns `true` if this item is a ZIP archive (`default.zip`) requiring extraction.
    pub const fn is_archive(&self) -> bool {
        self.is_archive
    }
}

/// Pure download execution plan produced by [`build_download_plan`] for `resources-2` transport.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DownloadPlan {
    lang: String,
    download_method: DownloadMethod,
    should_fetch_manifest: bool,
    items: Vec<DownloadItem>,
    cached_items: Vec<ResolvedModel>,
}

impl DownloadPlan {
    /// Returns the resolved canonical language code.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the [`DownloadMethod`] policy controlling this plan.
    pub const fn download_method(&self) -> DownloadMethod {
        self.download_method
    }

    /// Returns `true` if the downloader should fetch `resources_<ver>.json` before proceeding.
    pub const fn should_fetch_manifest(&self) -> bool {
        self.should_fetch_manifest
    }

    /// Returns the ordered list of remote files to download (and verify/extract).
    pub fn items(&self) -> &[DownloadItem] {
        &self.items
    }

    /// Returns the list of already-present local models skipped from remote download.
    pub fn cached_items(&self) -> &[ResolvedModel] {
        &self.cached_items
    }
}

/// Purely resolves a [`ResourceRequest`] against a [`ResourceManifest`] and [`ResourceCache`]
/// into the layer-4 pipeline resource contract [`ResolvedPipelineResources`].
///
/// # Errors
///
/// - Returns [`StanzaError::Resource`] (`E201`) for unknown languages, invalid specifications,
///   unknown processors, missing packages or models, or illegal multi-package variant combinations.
/// - Returns [`StanzaError::Manifest`] (`E202`) if a referenced model dependency is missing or
///   forms a dependency cycle.
pub fn resolve_pipeline_resources(
    request: &ResourceRequest,
    manifest: &ResourceManifest,
    cache: &ResourceCache,
) -> Result<ResolvedPipelineResources> {
    let (canonical_lang, lang_resources) = manifest.resolve_lang(&request.lang)?;
    let resolved_list = resolve_processor_specs(canonical_lang, lang_resources, request)?;

    let mut processor_order: Vec<String> = Vec::with_capacity(resolved_list.len());
    let mut processors: BTreeMap<String, ResolvedProcessor> = BTreeMap::new();
    let mut all_dependencies: Vec<ResolvedModel> = Vec::new();
    let mut seen_global_deps: BTreeSet<(String, String)> = BTreeSet::new();
    let mut missing_models: Vec<ResolvedModel> = Vec::new();
    let mut seen_missing: BTreeSet<(String, String)> = BTreeSet::new();

    for (proc_name, pkg_specs) in resolved_list {
        let mut packages: Vec<String> = Vec::with_capacity(pkg_specs.len());
        let mut models: Vec<ResolvedModel> = Vec::new();
        let mut proc_deps: Vec<ResolvedModel> = Vec::new();
        let mut seen_proc_deps: BTreeSet<(String, String)> = BTreeSet::new();
        let mut is_external_variant = false;
        let mut is_identity = false;

        for kind in pkg_specs {
            match kind {
                ResolvedPackageKind::ExternalVariant(var_name) => {
                    is_external_variant = true;
                    packages.push(var_name);
                }
                ResolvedPackageKind::Identity => {
                    is_identity = true;
                    packages.push(IDENTITY_LEMMA_PACKAGE.to_owned());
                }
                ResolvedPackageKind::Model(pkg_name) => {
                    packages.push(pkg_name.clone());
                    let model = build_resolved_model(
                        canonical_lang,
                        lang_resources,
                        cache,
                        &proc_name,
                        &pkg_name,
                    )?;
                    if !model.is_present
                        && seen_missing.insert((proc_name.clone(), pkg_name.clone()))
                    {
                        missing_models.push(model.clone());
                    }
                    models.push(model);

                    let mut dep_pairs: Vec<(String, String)> = Vec::new();
                    let mut visiting: BTreeSet<(&str, &str)> = BTreeSet::new();
                    let mut visited: BTreeSet<(&str, &str)> = BTreeSet::new();
                    expand_dependencies_dfs(
                        canonical_lang,
                        lang_resources,
                        &proc_name,
                        &pkg_name,
                        &mut visiting,
                        &mut visited,
                        &mut dep_pairs,
                    )?;

                    for (dep_proc, dep_pkg) in dep_pairs {
                        let dep_model = build_resolved_model(
                            canonical_lang,
                            lang_resources,
                            cache,
                            &dep_proc,
                            &dep_pkg,
                        )?;
                        if seen_proc_deps.insert((dep_proc.clone(), dep_pkg.clone())) {
                            proc_deps.push(dep_model.clone());
                        }
                        if seen_global_deps.insert((dep_proc.clone(), dep_pkg.clone())) {
                            all_dependencies.push(dep_model.clone());
                        }
                        if !dep_model.is_present && seen_missing.insert((dep_proc, dep_pkg)) {
                            missing_models.push(dep_model);
                        }
                    }
                }
            }
        }

        processor_order.push(proc_name.clone());
        processors.insert(
            proc_name.clone(),
            ResolvedProcessor {
                processor: proc_name,
                packages,
                models,
                dependencies: proc_deps,
                is_external_variant,
                is_identity,
            },
        );
    }

    Ok(ResolvedPipelineResources {
        lang: canonical_lang.to_owned(),
        download_method: request.download_method,
        processor_order,
        processors,
        dependencies: all_dependencies,
        missing_models,
    })
}

/// Purely constructs a [`DownloadPlan`] for `resources-2` transport execution without performing
/// any network I/O.
///
/// # Errors
///
/// Propagates [`StanzaError::Resource`] (`E201`) and [`StanzaError::Manifest`] (`E202`) from
/// [`resolve_pipeline_resources`] and URL template expansion.
pub fn build_download_plan(
    request: &ResourceRequest,
    manifest: &ResourceManifest,
    config: &ResourceConfig,
    cache: &ResourceCache,
) -> Result<DownloadPlan> {
    let (canonical_lang, lang_resources) = manifest.resolve_lang(&request.lang)?;
    let resolved = resolve_pipeline_resources(request, manifest, cache)?;

    let should_fetch_manifest = match request.download_method {
        DownloadMethod::None => false,
        DownloadMethod::ReuseResources => !cache.has_manifest(),
        DownloadMethod::DownloadResources => true,
    };

    // Flatten all required models in deterministic order (canonical processors, then dependencies).
    let mut required_models: Vec<ResolvedModel> = Vec::new();
    let mut seen_models: BTreeSet<(String, String)> = BTreeSet::new();
    for proc_name in &resolved.processor_order {
        if let Some(proc_res) = resolved.processors.get(proc_name) {
            for model in &proc_res.models {
                if seen_models.insert((model.processor.clone(), model.package.clone())) {
                    required_models.push(model.clone());
                }
            }
        }
    }
    for dep in &resolved.dependencies {
        if seen_models.insert((dep.processor.clone(), dep.package.clone())) {
            required_models.push(dep.clone());
        }
    }

    let mut items: Vec<DownloadItem> = Vec::new();
    let mut cached_items: Vec<ResolvedModel> = Vec::new();

    if request.download_method == DownloadMethod::None {
        for model in required_models {
            if model.is_present {
                cached_items.push(model);
            }
        }
        return Ok(DownloadPlan {
            lang: canonical_lang.to_owned(),
            download_method: request.download_method,
            should_fetch_manifest,
            items,
            cached_items,
        });
    }

    let use_default_zip = request.prefer_default_zip
        && matches!(request.package, PackageSpec::Default)
        && matches!(request.processors, ProcessorSpec::Default)
        && lang_resources.default_md5().is_some();

    if use_default_zip {
        let zip_path = cache.default_zip_path(canonical_lang)?;
        let need_zip = match request.download_method {
            DownloadMethod::DownloadResources => true,
            DownloadMethod::ReuseResources => {
                !cache.has_default_zip(canonical_lang)? || !resolved.missing_models.is_empty()
            }
            DownloadMethod::None => false,
        };

        if need_zip {
            let remote_url =
                config.expand_model_url(manifest.url(), canonical_lang, DEFAULT_ZIP_FILENAME)?;
            items.push(DownloadItem {
                processor: "zip".to_owned(),
                package: DEFAULT_ZIP_FILENAME.to_owned(),
                remote_url,
                local_path: zip_path,
                expected_md5: lang_resources.default_md5().map(str::to_owned),
                alternate_md5: lang_resources.alternate_default_md5().map(str::to_owned),
                is_archive: true,
            });
        }

        for model in required_models {
            if model.is_present {
                cached_items.push(model);
            }
        }
    } else {
        for model in required_models {
            if request.download_method == DownloadMethod::ReuseResources && model.is_present {
                cached_items.push(model);
                continue;
            }
            let filename = format!("{}/{}.pt", model.processor, model.package);
            let remote_url = config.expand_model_url(manifest.url(), canonical_lang, &filename)?;
            items.push(DownloadItem {
                processor: model.processor,
                package: model.package,
                remote_url,
                local_path: model.local_path,
                expected_md5: Some(model.md5),
                alternate_md5: model.alternate_md5,
                is_archive: false,
            });
        }
    }

    Ok(DownloadPlan {
        lang: canonical_lang.to_owned(),
        download_method: request.download_method,
        should_fetch_manifest,
        items,
        cached_items,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ResolvedPackageKind {
    Model(String),
    ExternalVariant(String),
    Identity,
}

fn resolve_processor_specs(
    lang: &str,
    lang_resources: &LanguageResources,
    request: &ResourceRequest,
) -> Result<Vec<(String, Vec<ResolvedPackageKind>)>> {
    let (effective_package, mut explicit_processors) = normalize_request_params(request)?;

    if request.maybe_add_mwt
        && explicit_processors.contains_key(TOKENIZE)
        && !explicit_processors.contains_key(MWT)
        && let Some(first_tok) = explicit_processors
            .get(TOKENIZE)
            .and_then(|vals| vals.first())
            .cloned()
        && let Some(mwt_pkg) = infer_mwt_package(lang_resources, &first_tok)
    {
        explicit_processors.insert(MWT.to_owned(), vec![mwt_pkg]);
    }

    let mut selected: BTreeMap<String, Vec<ResolvedPackageKind>> = BTreeMap::new();

    for (proc_name, values) in &explicit_processors {
        validate_processor_key(proc_name, request.allow_pretrain)?;

        let mut resolved_pkgs: Vec<ResolvedPackageKind> = Vec::new();
        for value in values {
            let resolved = resolve_single_value(
                lang,
                lang_resources,
                proc_name,
                value,
                &request.external_variants,
            )?;
            if !resolved_pkgs.contains(&resolved) {
                resolved_pkgs.push(resolved);
            }
        }

        if resolved_pkgs.len() > 1
            && resolved_pkgs.iter().any(|k| {
                matches!(
                    k,
                    ResolvedPackageKind::ExternalVariant(_) | ResolvedPackageKind::Identity
                )
            })
        {
            return Err(StanzaError::resource(format!(
                "cannot combine multiple packages with an external variant or identity sentinel for processor '{proc_name}'"
            )));
        }

        selected.insert(proc_name.clone(), resolved_pkgs);
    }

    if let Some(pkg) = effective_package {
        if let Some(pkg_procs) = lang_resources.package(&pkg) {
            for (proc_name, model_name) in pkg_procs.processors() {
                if selected.contains_key(proc_name) {
                    continue;
                }
                let kind = if proc_name == LEMMA && model_name == IDENTITY_LEMMA_PACKAGE {
                    ResolvedPackageKind::Identity
                } else {
                    ResolvedPackageKind::Model(model_name.clone())
                };
                selected.insert(proc_name.clone(), vec![kind]);
            }
        } else {
            let mut matched_any = false;
            for proc_enum in ProcessorName::ALL {
                let proc_name = proc_enum.as_str();
                if lang_resources.model(proc_name, &pkg).is_some() {
                    matched_any = true;
                    if !selected.contains_key(proc_name) {
                        selected.insert(
                            proc_name.to_owned(),
                            vec![ResolvedPackageKind::Model(pkg.clone())],
                        );
                    }
                }
            }
            if !matched_any {
                return Err(StanzaError::resource(format!(
                    "unknown package '{pkg}' for language '{lang}'"
                )));
            }
        }
    }

    if selected.is_empty() {
        return Err(StanzaError::resource(format!(
            "no processors resolved for language '{lang}'"
        )));
    }

    let mut ordered: Vec<(String, Vec<ResolvedPackageKind>)> = selected.into_iter().collect();
    ordered.sort_by(|(a, _), (b, _)| processor_sort_key(a).cmp(&processor_sort_key(b)));
    Ok(ordered)
}

type NormalizedRequestParams = (Option<String>, BTreeMap<String, Vec<String>>);

fn normalize_request_params(request: &ResourceRequest) -> Result<NormalizedRequestParams> {
    match &request.processors {
        ProcessorSpec::Default => {
            let pkg = match &request.package {
                PackageSpec::Default => Some("default".to_owned()),
                PackageSpec::Single(p) => Some(normalize_non_empty("package", p)?),
                PackageSpec::None => None,
                PackageSpec::PerProcessor(_) => {
                    return Err(StanzaError::resource(
                        "PackageSpec::PerProcessor requires ProcessorSpec::List",
                    ));
                }
            };
            Ok((pkg, BTreeMap::new()))
        }
        ProcessorSpec::List(list) => {
            if list.is_empty() {
                return Err(StanzaError::resource("processor list must not be empty"));
            }

            let per_proc_normalized = match &request.package {
                PackageSpec::PerProcessor(map) => {
                    let mut norm = BTreeMap::new();
                    for (k, v) in map {
                        let nk = normalize_non_empty("processor", k)?;
                        let nv = normalize_non_empty("package", v)?;
                        norm.insert(nk, nv);
                    }
                    Some(norm)
                }
                _ => None,
            };

            let single_pkg = match &request.package {
                PackageSpec::Single(p) => Some(normalize_non_empty("package", p)?),
                _ => None,
            };

            let mut explicit: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for raw_proc in list {
                let proc_name = normalize_non_empty("processor", raw_proc)?;
                let pkg = if let Some(map) = &per_proc_normalized {
                    map.get(&proc_name)
                        .cloned()
                        .unwrap_or_else(|| "default".to_owned())
                } else if let Some(single) = &single_pkg {
                    single.clone()
                } else {
                    "default".to_owned()
                };
                explicit.insert(proc_name, vec![pkg]);
            }

            Ok((None, explicit))
        }
        ProcessorSpec::Overrides(overrides) => {
            let effective_pkg = match &request.package {
                PackageSpec::Default => Some("default".to_owned()),
                PackageSpec::Single(p) => Some(normalize_non_empty("package", p)?),
                PackageSpec::None => None,
                PackageSpec::PerProcessor(_) => {
                    return Err(StanzaError::resource(
                        "PackageSpec::PerProcessor cannot be combined with ProcessorSpec::Overrides",
                    ));
                }
            };

            let mut explicit: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for (raw_proc, raw_pkgs) in overrides {
                let proc_name = normalize_non_empty("processor", raw_proc)?;
                if raw_pkgs.is_empty() {
                    return Err(StanzaError::resource(format!(
                        "processor override for '{proc_name}' must contain at least one package"
                    )));
                }
                let mut pkgs = Vec::with_capacity(raw_pkgs.len());
                for raw_pkg in raw_pkgs {
                    pkgs.push(normalize_non_empty("package", raw_pkg)?);
                }
                explicit.insert(proc_name, pkgs);
            }

            Ok((effective_pkg, explicit))
        }
    }
}

fn infer_mwt_package(lang_resources: &LanguageResources, tok_val: &str) -> Option<String> {
    if lang_resources
        .package(tok_val)
        .and_then(|pkg| pkg.get(MWT))
        .is_some()
    {
        return Some(tok_val.to_owned());
    }

    if lang_resources.model(TOKENIZE, tok_val).is_some() {
        if lang_resources.model(MWT, tok_val).is_some() {
            return Some(tok_val.to_owned());
        }
        if let Some(base) = tok_val
            .strip_suffix("_nocharlm")
            .or_else(|| tok_val.strip_suffix("_charlm"))
            && lang_resources.model(MWT, base).is_some()
        {
            return Some(base.to_owned());
        }
    }

    None
}

fn validate_processor_key(processor: &str, allow_pretrain: bool) -> Result<()> {
    let is_standard = ProcessorName::ALL.iter().any(|p| p.as_str() == processor);
    if is_standard {
        return Ok(());
    }
    if allow_pretrain && PRETRAIN_NAMES.contains(&processor) {
        return Ok(());
    }
    Err(StanzaError::resource(format!(
        "unknown processor '{processor}'"
    )))
}

fn resolve_single_value(
    lang: &str,
    lang_resources: &LanguageResources,
    processor: &str,
    value: &str,
    custom_variants: &BTreeMap<String, BTreeSet<String>>,
) -> Result<ResolvedPackageKind> {
    if lang_resources.model(processor, value).is_some() {
        return Ok(ResolvedPackageKind::Model(value.to_owned()));
    }

    if let Some(pkg_procs) = lang_resources.package(value) {
        if let Some(model_name) = pkg_procs.get(processor) {
            if processor == LEMMA && model_name == IDENTITY_LEMMA_PACKAGE {
                return Ok(ResolvedPackageKind::Identity);
            }
            return Ok(ResolvedPackageKind::Model(model_name.to_owned()));
        }
        if let Some(opt_model) = pkg_procs.get_optional(processor) {
            if processor == LEMMA && opt_model == IDENTITY_LEMMA_PACKAGE {
                return Ok(ResolvedPackageKind::Identity);
            }
            return Ok(ResolvedPackageKind::Model(opt_model.to_owned()));
        }
    }

    if is_external_variant(processor, value, custom_variants) {
        return Ok(ResolvedPackageKind::ExternalVariant(value.to_owned()));
    }

    if processor == LEMMA && value == IDENTITY_LEMMA_PACKAGE {
        return Ok(ResolvedPackageKind::Identity);
    }

    Err(StanzaError::resource(format!(
        "cannot resolve processor '{processor}' with package '{value}' for language '{lang}'"
    )))
}

fn is_external_variant(
    processor: &str,
    variant: &str,
    custom_variants: &BTreeMap<String, BTreeSet<String>>,
) -> bool {
    if DEFAULT_EXTERNAL_VARIANTS
        .iter()
        .any(|&(p, v)| p == processor && v == variant)
    {
        return true;
    }
    custom_variants
        .get(processor)
        .is_some_and(|set| set.contains(variant))
}

// DD:DQ-59 — Orders processors by ProcessorName::ALL, PRETRAIN_NAMES, then lexicographical key.
fn processor_sort_key(name: &str) -> (u8, usize, &str) {
    if let Some(idx) = ProcessorName::ALL.iter().position(|p| p.as_str() == name) {
        return (0, idx, name);
    }
    if let Some(idx) = PRETRAIN_NAMES.iter().position(|&p| p == name) {
        return (1, idx, name);
    }
    (2, 0, name)
}

fn expand_dependencies_dfs<'a>(
    lang: &str,
    lang_resources: &'a LanguageResources,
    processor: &'a str,
    package: &'a str,
    visiting: &mut BTreeSet<(&'a str, &'a str)>,
    visited: &mut BTreeSet<(&'a str, &'a str)>,
    out: &mut Vec<(String, String)>,
) -> Result<()> {
    let Some(entry) = lang_resources.model(processor, package) else {
        return Err(StanzaError::manifest(format!(
            "language '{lang}' references missing model '{processor}/{package}'"
        )));
    };

    visiting.insert((processor, package));

    for dep in entry.dependencies() {
        let dep_proc = dep.model();
        let dep_pkg = dep.package();
        let node = (dep_proc, dep_pkg);

        if visiting.contains(&node) {
            return Err(StanzaError::manifest(format!(
                "circular dependency detected in language '{lang}' involving '{dep_proc}/{dep_pkg}'"
            )));
        }

        if lang_resources.model(dep_proc, dep_pkg).is_none() {
            return Err(StanzaError::manifest(format!(
                "language '{lang}' model '{processor}/{package}' depends on missing '{dep_proc}/{dep_pkg}'"
            )));
        }

        if visited.insert(node) {
            out.push((dep_proc.to_owned(), dep_pkg.to_owned()));
            expand_dependencies_dfs(
                lang,
                lang_resources,
                dep_proc,
                dep_pkg,
                visiting,
                visited,
                out,
            )?;
        }
    }

    visiting.remove(&(processor, package));
    Ok(())
}

fn build_resolved_model(
    lang: &str,
    lang_resources: &LanguageResources,
    cache: &ResourceCache,
    processor: &str,
    package: &str,
) -> Result<ResolvedModel> {
    let Some(entry) = lang_resources.model(processor, package) else {
        return Err(StanzaError::manifest(format!(
            "language '{lang}' model '{processor}/{package}' not found in manifest"
        )));
    };

    let local_path = cache.model_path(lang, processor, package)?;
    let is_present = local_path.is_file();

    Ok(ResolvedModel {
        processor: processor.to_owned(),
        package: package.to_owned(),
        local_path,
        md5: entry.md5().to_owned(),
        alternate_md5: entry.alternate_md5().map(str::to_owned),
        is_present,
    })
}

fn normalize_non_empty(label: &str, raw: &str) -> Result<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return Err(StanzaError::resource(format!(
            "{label} specification must not be empty"
        )));
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static RESOLVER_TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    fn fresh_cache_dir(label: &str) -> PathBuf {
        let n = RESOLVER_TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "stanza-resources-resolver-{label}-{}-{n}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    const RESOLVER_MANIFEST_JSON: &str = r#"{
  "url": "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}",
  "en": {
    "lang_name": "English",
    "default_md5": "def000",
    "alternate_default_md5": "altdef000",
    "tokenize": {
      "combined_nocharlm": { "md5": "tok1" },
      "ewt_charlm": {
        "md5": "tok2",
        "dependencies": [{ "model": "forward_charlm", "package": "1billion" }]
      }
    },
    "mwt": {
      "combined": { "md5": "mwt1" },
      "ewt": { "md5": "mwt2" }
    },
    "pos": {
      "combined_charlm": {
        "md5": "pos1",
        "alternate_md5": "altpos1",
        "dependencies": [
          { "model": "pretrain", "package": "conll17" },
          { "model": "forward_charlm", "package": "1billion" },
          { "model": "backward_charlm", "package": "1billion" }
        ]
      },
      "ewt_nocharlm": {
        "md5": "pos2",
        "dependencies": [{ "model": "pretrain", "package": "conll17" }]
      }
    },
    "lemma": {
      "combined_nocharlm": { "md5": "lem1" }
    },
    "ner": {
      "ontonotes_charlm": {
        "md5": "ner1",
        "dependencies": [
          { "model": "pretrain", "package": "fasttextcrawl" },
          { "model": "forward_charlm", "package": "1billion" }
        ]
      },
      "anatem": {
        "md5": "ner2",
        "dependencies": [
          { "model": "pretrain", "package": "biomed" },
          { "model": "forward_charlm", "package": "pubmed" }
        ]
      }
    },
    "coref": {
      "udcoref": { "md5": "coref1" }
    },
    "pretrain": {
      "conll17": { "md5": "pt1" },
      "fasttextcrawl": { "md5": "pt2" },
      "biomed": { "md5": "pt3" }
    },
    "forward_charlm": {
      "1billion": { "md5": "fclm1" },
      "pubmed": { "md5": "fclm2" }
    },
    "backward_charlm": {
      "1billion": { "md5": "bclm1" }
    },
    "packages": {
      "default": {
        "tokenize": "combined_nocharlm",
        "mwt": "combined",
        "pos": "combined_charlm",
        "lemma": "combined_nocharlm",
        "optional": {
          "coref": "udcoref"
        }
      },
      "ewt": {
        "tokenize": "ewt_charlm",
        "mwt": "ewt",
        "pos": "ewt_nocharlm",
        "lemma": "identity"
      }
    }
  },
  "english": { "alias": "en" }
}"#;

    #[test]
    fn resolver_types_are_send_and_sync() {
        assert_send_sync::<PackageSpec>();
        assert_send_sync::<ProcessorSpec>();
        assert_send_sync::<ResourceRequest>();
        assert_send_sync::<ResolvedModel>();
        assert_send_sync::<ResolvedProcessor>();
        assert_send_sync::<ResolvedPipelineResources>();
        assert_send_sync::<DownloadItem>();
        assert_send_sync::<DownloadPlan>();
    }

    #[test]
    fn resolves_default_package_canonical_order_excludes_optional_and_expands_deps() {
        let manifest = ResourceManifest::from_json_str(RESOLVER_MANIFEST_JSON).unwrap();
        let root = fresh_cache_dir("default");
        let cache = ResourceCache::new(&root);

        let req = ResourceRequest::new("English");
        let res = resolve_pipeline_resources(&req, &manifest, &cache).unwrap();

        assert_eq!(res.lang(), "en");
        assert_eq!(res.processor_order(), &["tokenize", "mwt", "pos", "lemma"]);
        // Optional 'coref' is NOT activated by default package expansion alone.
        assert!(res.processor("coref").is_none());
        assert_eq!(res.dependencies().len(), 3);
        assert_eq!(res.missing_models().len(), 7);
        assert_eq!(res.ensure_all_present().unwrap_err().code(), "E201");

        // Explicit request activates optional 'coref'.
        let req_opt = ResourceRequest::new("en")
            .with_processors(ProcessorSpec::from_comma_separated("tokenize, coref").unwrap());
        let res_opt = resolve_pipeline_resources(&req_opt, &manifest, &cache).unwrap();
        assert_eq!(res_opt.processor_order(), &["tokenize", "mwt", "coref"]);
        assert_eq!(res_opt.processor("coref").unwrap().packages(), &["udcoref"]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn add_mwt_three_stages_and_disable_flag() {
        let manifest = ResourceManifest::from_json_str(RESOLVER_MANIFEST_JSON).unwrap();
        let root = fresh_cache_dir("mwt");
        let cache = ResourceCache::new(&root);

        // Stage 3: tokenize="ewt_charlm" strips "_charlm" to auto-add mwt="ewt".
        let req = ResourceRequest::new("en")
            .with_package(PackageSpec::None)
            .with_processors(ProcessorSpec::from_single_overrides(BTreeMap::from([(
                "tokenize".to_owned(),
                "ewt_charlm".to_owned(),
            )])));
        let res = resolve_pipeline_resources(&req, &manifest, &cache).unwrap();
        assert_eq!(res.processor_order(), &["tokenize", "mwt"]);
        assert_eq!(res.processor("mwt").unwrap().packages(), &["ewt"]);

        // Disabling maybe_add_mwt omits mwt.
        let req_no_mwt = req.with_maybe_add_mwt(false);
        let res_no_mwt = resolve_pipeline_resources(&req_no_mwt, &manifest, &cache).unwrap();
        assert_eq!(res_no_mwt.processor_order(), &["tokenize"]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn supports_multi_package_ner_identity_lemma_and_external_variants() {
        let manifest = ResourceManifest::from_json_str(RESOLVER_MANIFEST_JSON).unwrap();
        let root = fresh_cache_dir("variants");
        let cache = ResourceCache::new(&root);

        let req = ResourceRequest::new("en")
            .with_package(PackageSpec::None)
            .with_processors(ProcessorSpec::from_multi_overrides(BTreeMap::from([
                ("tokenize".to_owned(), vec!["spacy".to_owned()]),
                ("lemma".to_owned(), vec!["identity".to_owned()]),
                (
                    "ner".to_owned(),
                    vec!["ontonotes_charlm".to_owned(), "anatem".to_owned()],
                ),
            ])));

        let res = resolve_pipeline_resources(&req, &manifest, &cache).unwrap();
        assert_eq!(res.processor_order(), &["tokenize", "lemma", "ner"]);
        assert!(res.processor("tokenize").unwrap().is_external_variant());
        assert!(res.processor("tokenize").unwrap().models().is_empty());
        assert!(res.processor("lemma").unwrap().is_identity());
        assert!(res.processor("lemma").unwrap().models().is_empty());
        assert_eq!(
            res.processor("ner").unwrap().packages(),
            &["ontonotes_charlm", "anatem"]
        );
        assert_eq!(res.processor("ner").unwrap().models().len(), 2);
        // Dependencies: fasttextcrawl, 1billion, biomed, pubmed (4 unique)
        assert_eq!(res.dependencies().len(), 4);

        // CoreNLP depparse/converter is excluded by default (rej:java-corenlp-bridge).
        let converter_req = ResourceRequest::new("en")
            .with_package(PackageSpec::None)
            .with_processors(ProcessorSpec::from_single_overrides(BTreeMap::from([(
                "depparse".to_owned(),
                "converter".to_owned(),
            )])));
        assert_eq!(
            resolve_pipeline_resources(&converter_req, &manifest, &cache)
                .unwrap_err()
                .code(),
            "E201"
        );

        // Caller-injected custom variant is accepted cleanly.
        let custom_req = converter_req.with_external_variant("depparse", "custom_rust_dep");
        let custom_req = custom_req.with_processors(ProcessorSpec::from_single_overrides(
            BTreeMap::from([("depparse".to_owned(), "custom_rust_dep".to_owned())]),
        ));
        let custom_res = resolve_pipeline_resources(&custom_req, &manifest, &cache).unwrap();
        assert!(
            custom_res
                .processor("depparse")
                .unwrap()
                .is_external_variant()
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn detects_dependency_cycles_and_rejects_unknown_processors_or_packages() {
        let cyclic_json = r#"{
  "url": "https://example.org/{lang}/{filename}",
  "en": {
    "pos": {
      "a": { "md5": "1", "dependencies": [{ "model": "pretrain", "package": "b" }] }
    },
    "pretrain": {
      "b": { "md5": "2", "dependencies": [{ "model": "pos", "package": "a" }] }
    }
  }
}"#;
        let cyclic_manifest = ResourceManifest::from_json_str(cyclic_json).unwrap();
        let root = fresh_cache_dir("errors");
        let cache = ResourceCache::new(&root);

        let cyclic_req = ResourceRequest::new("en")
            .with_package(PackageSpec::None)
            .with_processors(ProcessorSpec::from_single_overrides(BTreeMap::from([(
                "pos".to_owned(),
                "a".to_owned(),
            )])));
        assert_eq!(
            resolve_pipeline_resources(&cyclic_req, &cyclic_manifest, &cache)
                .unwrap_err()
                .code(),
            "E202"
        );

        let manifest = ResourceManifest::from_json_str(RESOLVER_MANIFEST_JSON).unwrap();
        // Unknown processor -> E201
        let bad_proc = ResourceRequest::new("en")
            .with_processors(ProcessorSpec::List(vec!["not_a_processor".to_owned()]));
        assert_eq!(
            resolve_pipeline_resources(&bad_proc, &manifest, &cache)
                .unwrap_err()
                .code(),
            "E201"
        );

        // Pretrain rejected unless allow_pretrain = true
        let pt_req = ResourceRequest::new("en")
            .with_package(PackageSpec::None)
            .with_processors(ProcessorSpec::from_single_overrides(BTreeMap::from([(
                "pretrain".to_owned(),
                "conll17".to_owned(),
            )])));
        assert_eq!(
            resolve_pipeline_resources(&pt_req, &manifest, &cache)
                .unwrap_err()
                .code(),
            "E201"
        );
        let pt_allowed = pt_req.with_allow_pretrain(true);
        let pt_res = resolve_pipeline_resources(&pt_allowed, &manifest, &cache).unwrap();
        assert_eq!(pt_res.processor_order(), &["pretrain"]);

        // Missing package -> E201 (no silent skip)
        let bad_pkg =
            ResourceRequest::new("en").with_package(PackageSpec::Single("nope".to_owned()));
        assert_eq!(
            resolve_pipeline_resources(&bad_pkg, &manifest, &cache)
                .unwrap_err()
                .code(),
            "E201"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_download_plan_handles_download_methods_cache_state_and_default_zip() {
        let manifest = ResourceManifest::from_json_str(RESOLVER_MANIFEST_JSON).unwrap();
        let root = fresh_cache_dir("plan");
        let config = ResourceConfig::new(&root);
        let cache = ResourceCache::from_config(&config);

        // Populate resources.json and one cached model (tokenize/combined_nocharlm.pt).
        manifest.save_file(cache.resources_json_path()).unwrap();
        let tok_path = cache
            .model_path("en", "tokenize", "combined_nocharlm")
            .unwrap();
        std::fs::create_dir_all(tok_path.parent().unwrap()).unwrap();
        std::fs::write(&tok_path, b"tok").unwrap();

        // 1. DownloadMethod::None -> zero items, cached_items has tokenize, should_fetch_manifest=false.
        let req_none = ResourceRequest::new("en")
            .with_processors(ProcessorSpec::from_comma_separated("tokenize, lemma").unwrap())
            .with_maybe_add_mwt(false)
            .with_download_method(DownloadMethod::None);
        let plan_none = build_download_plan(&req_none, &manifest, &config, &cache).unwrap();
        assert!(!plan_none.should_fetch_manifest());
        assert!(plan_none.items().is_empty());
        assert_eq!(plan_none.cached_items().len(), 1);
        assert_eq!(plan_none.cached_items()[0].processor(), "tokenize");

        // 2. DownloadMethod::ReuseResources -> skips cached tokenize, schedules missing lemma.
        let req_reuse = req_none
            .clone()
            .with_download_method(DownloadMethod::ReuseResources);
        let plan_reuse = build_download_plan(&req_reuse, &manifest, &config, &cache).unwrap();
        assert!(!plan_reuse.should_fetch_manifest());
        assert_eq!(plan_reuse.cached_items().len(), 1);
        assert_eq!(plan_reuse.items().len(), 1);
        assert_eq!(plan_reuse.items()[0].processor(), "lemma");
        assert!(!plan_reuse.items()[0].is_archive());
        assert_eq!(plan_reuse.items()[0].expected_md5(), Some("lem1"));

        // 3. DownloadMethod::DownloadResources -> always fetches manifest and schedules all items.
        let req_dl = req_none.with_download_method(DownloadMethod::DownloadResources);
        let plan_dl = build_download_plan(&req_dl, &manifest, &config, &cache).unwrap();
        assert!(plan_dl.should_fetch_manifest());
        assert_eq!(plan_dl.items().len(), 2);
        assert!(plan_dl.cached_items().is_empty());

        // 4. prefer_default_zip schedules single default.zip archive with alternate_default_md5.
        let req_zip = ResourceRequest::new("en").with_prefer_default_zip(true);
        let plan_zip = build_download_plan(&req_zip, &manifest, &config, &cache).unwrap();
        assert_eq!(plan_zip.items().len(), 1);
        let zip_item = &plan_zip.items()[0];
        assert!(zip_item.is_archive());
        assert_eq!(zip_item.processor(), "zip");
        assert_eq!(zip_item.package(), "default.zip");
        assert_eq!(zip_item.expected_md5(), Some("def000"));
        assert_eq!(zip_item.alternate_md5(), Some("altdef000"));
        assert!(zip_item.remote_url().ends_with("/models/default.zip"));

        // 5. After populating lemma model too, ensure_all_present succeeds.
        let lem_path = cache
            .model_path("en", "lemma", "combined_nocharlm")
            .unwrap();
        std::fs::create_dir_all(lem_path.parent().unwrap()).unwrap();
        std::fs::write(&lem_path, b"lem").unwrap();
        let resolved = resolve_pipeline_resources(&req_reuse, &manifest, &cache).unwrap();
        resolved.ensure_all_present().unwrap();

        let _ = std::fs::remove_dir_all(&root);
    }
}
