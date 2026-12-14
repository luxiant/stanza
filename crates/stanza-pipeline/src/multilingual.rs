//! Multilingual pipeline routing, `LanguageDetector` abstraction, and
//! pure-standard-library thread-safe LRU pipeline cache.
//!
//! Mirrors Stanford Python Stanza's `MultilingualPipeline` without third-party
//! cache crates, keeping lock acquisition strictly bounded to cache lookup,
//! recency update, and eviction while executing inference lock-free outside the
//! mutex.

// DD:DQ-88 — Completes the 8-module layer-4 stanza-resf-pipeline crate with zero new external crates.
// DD:DQ-94 — Implements MultilingualPipelineOptions, restrict empty-set E005 fix, and LanguageDetector.
// DD:DQ-95 — Implements std-only thread-safe LRU pipeline cache, manifest intersection, and shared context.
// DD:DQ-96 — Implements 3-tier MultilingualPipeline constructors (Arc transport) and order-preserving batch routing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use stanza_resf_doc::Document;
use stanza_resf_infra::constants::{LANGID, normalize_lang_code};
use stanza_resf_infra::error::{Result, StanzaError};
use stanza_resf_resources::{
    DownloadMethod, HttpTransport, LanguageResources, MULTILINGUAL_LANG_CODE, ProcessorSpec,
    ResourceCache, ResourceConfig, ResourceManifest, ResourceTransport, TransportConfig,
    canonicalize_lang, fetch_or_load_manifest,
};

use crate::config::ConfigValue;
use crate::context::{DeviceSpec, ProcessorContext};
use crate::core::{Pipeline, PipelineInput, PipelineOptions};
use crate::registry::ProcessorRegistry;

/// Default maximum number of language-specific [`Pipeline`]s retained in the LRU cache.
pub const DEFAULT_MULTILINGUAL_CACHE_SIZE: usize = 10;

/// Thread-safe language identification abstraction consumed by [`MultilingualPipeline`].
///
/// Implementations populate [`Document::set_lang`] for every document in `docs`.
pub trait LanguageDetector: Send + Sync {
    /// Assigns language codes in place onto every [`Document`] in `docs`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError`] if language identification fails.
    fn detect(&self, docs: &mut [Document]) -> Result<()>;
}

impl fmt::Debug for dyn LanguageDetector + '_ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("dyn LanguageDetector")
    }
}

/// Default [`LanguageDetector`] adapter wrapping a `"multilingual"` `"langid"` [`Pipeline`].
struct PipelineLanguageDetector {
    pipeline: Pipeline,
}

impl LanguageDetector for PipelineLanguageDetector {
    fn detect(&self, docs: &mut [Document]) -> Result<()> {
        for processor in self.pipeline.processors() {
            processor.bulk_process(docs)?;
        }
        Ok(())
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and examples to MultilingualPipelineOptions and MultilingualPipeline.
/// Builder-style configuration for constructing a [`MultilingualPipeline`].
///
/// Controls LRU cache capacity (`DEFAULT_MULTILINGUAL_CACHE_SIZE`), language restriction lists,
/// per-language [`PipelineOptions`] overrides, and shared [`ProcessorRegistry`] injection.
///
/// # Thread Safety
///
/// `MultilingualPipelineOptions` is `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces `stanza.MultilingualPipeline(**kwargs)` with a `#[non_exhaustive]` typed builder.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_pipeline::MultilingualPipelineOptions;
///
/// let opts = MultilingualPipelineOptions::new()
///     .with_max_cache_size(4)
///     .with_restrict(true)
///     .with_allowed_languages(["en", "es"]);
/// assert_eq!(opts.max_cache_size(), 4);
/// assert!(opts.restrict());
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MultilingualPipelineOptions {
    download_method: DownloadMethod,
    resource_config: Option<ResourceConfig>,
    model_dir: Option<PathBuf>,
    transport_config: TransportConfig,
    use_resources: bool,
    device: Option<DeviceSpec>,
    use_gpu: Option<bool>,
    max_cache_size: usize,
    restrict: bool,
    allowed_languages: Option<Vec<String>>,
    default_processors: Option<Vec<String>>,
    lang_configs: BTreeMap<String, PipelineOptions>,
    lang_id_options: BTreeMap<String, ConfigValue>,
    registry: ProcessorRegistry,
    shared_context: Option<ProcessorContext>,
    detector: Option<Arc<dyn LanguageDetector>>,
}

impl Default for MultilingualPipelineOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl MultilingualPipelineOptions {
    /// Creates [`MultilingualPipelineOptions`] with upstream Stanza defaults.
    pub fn new() -> Self {
        Self {
            download_method: DownloadMethod::DownloadResources,
            resource_config: None,
            model_dir: None,
            transport_config: TransportConfig::new(),
            use_resources: true,
            device: None,
            use_gpu: None,
            max_cache_size: DEFAULT_MULTILINGUAL_CACHE_SIZE,
            restrict: false,
            allowed_languages: None,
            default_processors: None,
            lang_configs: BTreeMap::new(),
            lang_id_options: BTreeMap::new(),
            registry: ProcessorRegistry::with_builtins(),
            shared_context: None,
            detector: None,
        }
    }

    /// Sets the default [`DownloadMethod`] inherited by language pipelines and manifest loading.
    pub const fn with_download_method(mut self, download_method: DownloadMethod) -> Self {
        self.download_method = download_method;
        self
    }

    /// Supplies an explicit layer-3 [`ResourceConfig`] overriding environment defaults.
    pub fn with_resource_config(mut self, resource_config: ResourceConfig) -> Self {
        self.resource_config = Some(resource_config);
        self
    }

    /// Overrides the local model cache directory (`model_dir`).
    pub fn with_model_dir(mut self, model_dir: impl Into<PathBuf>) -> Self {
        self.model_dir = Some(model_dir.into());
        self
    }

    /// Sets the layer-3 [`TransportConfig`] used for remote transfers.
    pub fn with_transport_config(mut self, transport_config: TransportConfig) -> Self {
        self.transport_config = transport_config;
        self
    }

    /// Controls whether layer-3 resource resolution (`resources.json` and model verification)
    /// is enabled by default for lazily loaded pipelines.
    pub const fn with_use_resources(mut self, use_resources: bool) -> Self {
        self.use_resources = use_resources;
        self
    }

    /// Explicitly sets the default [`DeviceSpec`], taking precedence over [`Self::with_use_gpu`].
    pub fn with_device(mut self, device: DeviceSpec) -> Self {
        self.device = Some(device);
        self
    }

    /// Sets the Python-compatible `use_gpu` hint applied when [`Self::with_device`] is not set.
    ///
    /// `false` maps to [`DeviceSpec::Cpu`]; `true` maps to [`DeviceSpec::Auto`].
    pub const fn with_use_gpu(mut self, use_gpu: bool) -> Self {
        self.use_gpu = Some(use_gpu);
        self
    }

    /// Sets the maximum number of language pipelines kept in the LRU cache (must be at least `1`).
    pub const fn with_max_cache_size(mut self, max_cache_size: usize) -> Self {
        self.max_cache_size = max_cache_size;
        self
    }

    /// Enables or disables restriction to the allowed language set.
    ///
    /// When `true`, an explicit [`Self::with_allowed_languages`] set is used if supplied;
    /// otherwise the keys of `lang_configs` are used. An empty effective allowed set returns
    /// [`StanzaError::Config`] (`E005`).
    pub const fn with_restrict(mut self, restrict: bool) -> Self {
        self.restrict = restrict;
        self
    }

    /// Sets an explicit allowed language set used when [`Self::with_restrict`] is enabled.
    pub fn with_allowed_languages<I, S>(mut self, langs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_languages = Some(langs.into_iter().map(Into::into).collect());
        self
    }

    /// Sets default processor names applied to languages lacking an explicit `processors`
    /// override in `lang_configs`.
    ///
    /// When `use_resources` is `true`, this list is intersected with the processors supported
    /// by each language in `resources.json` (including `lemma = "identity"` and `optional`
    /// entries).
    pub fn with_default_processors<I, S>(mut self, processors: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.default_processors = Some(processors.into_iter().map(Into::into).collect());
        self
    }

    /// Registers a per-language [`PipelineOptions`] override for `lang`.
    pub fn with_lang_config(mut self, lang: impl Into<String>, config: PipelineOptions) -> Self {
        self.lang_configs.insert(lang.into(), config);
        self
    }

    /// Registers multiple per-language [`PipelineOptions`] overrides.
    pub fn with_lang_configs<I, S>(mut self, configs: I) -> Self
    where
        I: IntoIterator<Item = (S, PipelineOptions)>,
        S: Into<String>,
    {
        for (lang, cfg) in configs {
            self.lang_configs.insert(lang.into(), cfg);
        }
        self
    }

    /// Adds a processor option passed to the default `"langid"` detector pipeline.
    pub fn with_lang_id_option(
        mut self,
        key: impl Into<String>,
        value: impl Into<ConfigValue>,
    ) -> Self {
        self.lang_id_options.insert(key.into(), value.into());
        self
    }

    /// Replaces the default [`ProcessorRegistry`] inherited by language pipelines.
    pub fn with_registry(mut self, registry: ProcessorRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Supplies a shared [`ProcessorContext`] whose extension store is shared across all
    /// lazily loaded language pipelines.
    pub fn with_shared_context(mut self, context: ProcessorContext) -> Self {
        self.shared_context = Some(context);
        self
    }

    /// Injects a custom [`LanguageDetector`] implementation, bypassing the default `"langid"`
    /// pipeline adapter.
    pub fn with_language_detector<D>(mut self, detector: D) -> Self
    where
        D: LanguageDetector + 'static,
    {
        self.detector = Some(Arc::new(detector));
        self
    }

    /// Injects a shared `Arc<dyn LanguageDetector>` instance.
    pub fn with_language_detector_arc(mut self, detector: Arc<dyn LanguageDetector>) -> Self {
        self.detector = Some(detector);
        self
    }

    /// Returns the configured [`DownloadMethod`].
    pub const fn download_method(&self) -> DownloadMethod {
        self.download_method
    }

    /// Returns the optional explicit [`ResourceConfig`].
    pub fn resource_config(&self) -> Option<&ResourceConfig> {
        self.resource_config.as_ref()
    }

    /// Returns the optional local model directory override.
    pub fn model_dir(&self) -> Option<&Path> {
        self.model_dir.as_deref()
    }

    /// Returns the configured [`TransportConfig`].
    pub const fn transport_config(&self) -> &TransportConfig {
        &self.transport_config
    }

    /// Returns whether layer-3 resource resolution is enabled by default.
    pub const fn use_resources(&self) -> bool {
        self.use_resources
    }

    /// Returns the optional explicit [`DeviceSpec`].
    pub fn explicit_device(&self) -> Option<&DeviceSpec> {
        self.device.as_ref()
    }

    /// Returns the optional `use_gpu` hint.
    pub const fn use_gpu(&self) -> Option<bool> {
        self.use_gpu
    }

    /// Resolves the effective [`DeviceSpec`] applying explicit `device` over `use_gpu`.
    pub fn resolved_device(&self) -> DeviceSpec {
        if let Some(device) = &self.device {
            return device.clone();
        }
        match self.use_gpu {
            Some(false) => DeviceSpec::Cpu,
            Some(true) | None => DeviceSpec::Auto,
        }
    }

    /// Returns the configured maximum LRU cache capacity.
    pub const fn max_cache_size(&self) -> usize {
        self.max_cache_size
    }

    /// Returns whether language restriction mode is enabled.
    pub const fn restrict(&self) -> bool {
        self.restrict
    }

    /// Returns the optional explicit allowed language list.
    pub fn allowed_languages(&self) -> Option<&[String]> {
        self.allowed_languages.as_deref()
    }

    /// Returns the optional default processor list.
    pub fn default_processors(&self) -> Option<&[String]> {
        self.default_processors.as_deref()
    }

    /// Returns the per-language [`PipelineOptions`] map.
    pub fn lang_configs(&self) -> &BTreeMap<String, PipelineOptions> {
        &self.lang_configs
    }

    /// Returns the default [`ProcessorRegistry`].
    pub fn registry(&self) -> &ProcessorRegistry {
        &self.registry
    }

    /// Returns the optional shared [`ProcessorContext`].
    pub fn shared_context(&self) -> Option<&ProcessorContext> {
        self.shared_context.as_ref()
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

        Ok(cfg)
    }
}

struct LruPipelineCache {
    capacity: usize,
    entries: BTreeMap<String, Arc<Pipeline>>,
    order: VecDeque<String>,
}

impl LruPipelineCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: BTreeMap::new(),
            order: VecDeque::with_capacity(capacity),
        }
    }

    fn get(&mut self, lang: &str) -> Option<Arc<Pipeline>> {
        let pipeline = self.entries.get(lang).cloned()?;
        self.touch(lang);
        Some(pipeline)
    }

    fn insert_or_get(&mut self, lang: String, pipeline: Arc<Pipeline>) -> Arc<Pipeline> {
        if let Some(existing) = self.entries.get(&lang).cloned() {
            self.touch(&lang);
            return existing;
        }

        while self.entries.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }

        self.entries.insert(lang.clone(), Arc::clone(&pipeline));
        self.order.push_back(lang);
        pipeline
    }

    fn touch(&mut self, lang: &str) {
        if let Some(pos) = self.order.iter().position(|k| k == lang) {
            self.order.remove(pos);
        }
        self.order.push_back(lang.to_string());
    }

    fn cached_languages(&self) -> Vec<String> {
        self.order.iter().cloned().collect()
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }
}

/// Multilingual NLP pipeline detecting document languages and routing batches to lazily
/// loaded, LRU-cached language-specific [`Pipeline`]s.
///
/// Shares a single [`ProcessorContext`] extension store across all loaded language pipelines
/// and preserves original document ordering across multilingual batches.
///
/// # Errors
///
/// Returns [`StanzaError::Pipeline`] (`E301`) when a detected language is disallowed or cannot
/// be loaded, plus any underlying resource (`E201`–`E205`) or processor (`E303`) error.
///
/// # Thread Safety
///
/// `MultilingualPipeline` implements `Send + Sync` using an internal `Mutex` solely to guard
/// LRU cache lookup and eviction; individual cached pipelines run concurrently without holding
/// the cache lock.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Mirrors `stanza.MultilingualPipeline` while using a pure-`std` LRU cache and an injectable
/// [`LanguageDetector`] trait for deterministic offline testing.
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf_pipeline::{MultilingualPipeline, MultilingualPipelineOptions};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let nlp = MultilingualPipeline::with_options(MultilingualPipelineOptions::new())?;
/// let docs = nlp.bulk_process(["Hello world.", "Hola mundo."])?;
/// assert_eq!(docs.len(), 2);
/// # Ok(())
/// # }
/// ```
pub struct MultilingualPipeline {
    detector: Arc<dyn LanguageDetector>,
    cache: Mutex<LruPipelineCache>,
    max_cache_size: usize,
    download_method: DownloadMethod,
    resource_config: Option<ResourceConfig>,
    model_dir: Option<PathBuf>,
    transport_config: TransportConfig,
    use_resources: bool,
    device: DeviceSpec,
    restrict: bool,
    allowed_languages: Option<BTreeSet<String>>,
    default_processors: Option<Vec<String>>,
    lang_configs: BTreeMap<String, PipelineOptions>,
    registry: ProcessorRegistry,
    shared_context: ProcessorContext,
    manifest: Option<ResourceManifest>,
    transport: Option<Arc<dyn ResourceTransport>>,
}

impl fmt::Debug for MultilingualPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cached = self.cache.lock().map(|c| c.cached_languages()).ok();
        f.debug_struct("MultilingualPipeline")
            .field("device", &self.device)
            .field("max_cache_size", &self.max_cache_size)
            .field("restrict", &self.restrict)
            .field("use_resources", &self.use_resources)
            .field("cached_languages", &cached)
            .finish()
    }
}

impl MultilingualPipeline {
    /// Constructs a [`MultilingualPipeline`] with default [`MultilingualPipelineOptions`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`MultilingualPipeline::with_options`].
    pub fn new() -> Result<Self> {
        Self::with_options(MultilingualPipelineOptions::new())
    }

    /// Constructs a [`MultilingualPipeline`] from `options` using the default layer-3 transport.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError`] on configuration (`E005`), resource (`E201`), manifest (`E202`),
    /// transport (`E203`), or unregistered `"langid"` factory (`E301`) failures.
    pub fn with_options(options: MultilingualPipelineOptions) -> Result<Self> {
        Self::build_internal(options, None)
    }

    /// Constructs a [`MultilingualPipeline`] from `options` and retains `transport` for both
    /// initial setup and subsequent lazy loading of language-specific pipelines.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError`] on configuration, resource, manifest, transport, or registry
    /// failures.
    pub fn with_options_and_transport(
        options: MultilingualPipelineOptions,
        transport: Arc<dyn ResourceTransport>,
    ) -> Result<Self> {
        Self::build_internal(options, Some(transport))
    }

    fn build_internal(
        options: MultilingualPipelineOptions,
        transport: Option<Arc<dyn ResourceTransport>>,
    ) -> Result<Self> {
        if options.max_cache_size == 0 {
            return Err(StanzaError::config("max_cache_size must be at least 1"));
        }

        let mut normalized_lang_configs = BTreeMap::new();
        for (raw_lang, cfg) in &options.lang_configs {
            let canonical = canonicalize_multilingual_lang(raw_lang, true)?;
            normalized_lang_configs
                .insert(canonical.clone(), cfg.clone().with_lang_override(canonical));
        }

        let allowed_languages = if let Some(raw_allowed) = &options.allowed_languages {
            let mut set = BTreeSet::new();
            for raw_lang in raw_allowed {
                set.insert(canonicalize_multilingual_lang(raw_lang, true)?);
            }
            Some(set)
        } else if options.restrict {
            let set: BTreeSet<String> = normalized_lang_configs.keys().cloned().collect();
            Some(set)
        } else {
            None
        };

        if options.restrict && allowed_languages.as_ref().is_none_or(BTreeSet::is_empty) {
            return Err(StanzaError::config(
                "restrict mode requires a non-empty allowed language set or lang_configs",
            ));
        }

        let normalized_default_processors = match &options.default_processors {
            None => None,
            Some(list) => {
                if list.is_empty() {
                    return Err(StanzaError::config(
                        "default_processors must not be empty when explicitly specified",
                    ));
                }
                let mut normalized = Vec::with_capacity(list.len());
                for item in list {
                    let trimmed = item.trim();
                    if trimmed.is_empty()
                        || trimmed.chars().any(char::is_whitespace)
                        || trimmed.chars().any(char::is_control)
                    {
                        return Err(StanzaError::config(format!(
                            "invalid default processor identifier '{item}'"
                        )));
                    }
                    normalized.push(trimmed.to_ascii_lowercase());
                }
                Some(normalized)
            }
        };

        let device = options.resolved_device();
        let resolved_res_cfg = if options.use_resources {
            Some(options.resolve_resource_config()?)
        } else {
            options.resource_config.clone()
        };
        let effective_model_dir = resolved_res_cfg
            .as_ref()
            .map(|c| c.model_dir().to_path_buf())
            .or_else(|| options.model_dir.clone());

        let shared_context = match options.shared_context {
            Some(ctx) => ctx
                .with_lang(MULTILINGUAL_LANG_CODE)
                .with_device(device.clone())
                .with_optional_model_dir(effective_model_dir.clone()),
            None => ProcessorContext::new(MULTILINGUAL_LANG_CODE)
                .with_device(device.clone())
                .with_optional_model_dir(effective_model_dir.clone()),
        };

        let (detector, manifest): (Arc<dyn LanguageDetector>, Option<ResourceManifest>) =
            if let Some(custom_detector) = options.detector {
                let loaded_manifest = if options.use_resources {
                    let Some(res_cfg) = &resolved_res_cfg else {
                        return Err(StanzaError::config(
                            "missing ResourceConfig when use_resources is true",
                        ));
                    };
                    Some(load_manifest_for_multilingual(
                        res_cfg,
                        options.download_method,
                        &options.transport_config,
                        transport.as_deref(),
                    )?)
                } else {
                    None
                };
                (custom_detector, loaded_manifest)
            } else {
                let mut langid_opts = PipelineOptions::new(MULTILINGUAL_LANG_CODE)
                    .with_processors(ProcessorSpec::List(vec![LANGID.to_string()]))
                    .with_download_method(options.download_method)
                    .with_transport_config(options.transport_config.clone())
                    .with_use_resources(options.use_resources)
                    .with_device(device.clone())
                    .with_registry(options.registry.clone())
                    .with_shared_context(shared_context.clone());

                if let Some(res_cfg) = &resolved_res_cfg {
                    langid_opts = langid_opts.with_resource_config(res_cfg.clone());
                } else if let Some(dir) = &effective_model_dir {
                    langid_opts = langid_opts.with_model_dir(dir);
                }

                for (k, v) in &options.lang_id_options {
                    langid_opts = langid_opts.with_processor_option(LANGID, k.clone(), v.clone());
                }

                if options.restrict
                    && let Some(allowed) = &allowed_languages
                    && !options.lang_id_options.contains_key("lang_subset")
                {
                    let subset: Vec<ConfigValue> = allowed
                        .iter()
                        .map(|code| ConfigValue::String(code.clone()))
                        .collect();
                    langid_opts = langid_opts.with_processor_option(
                        LANGID,
                        "lang_subset",
                        ConfigValue::List(subset),
                    );
                }

                let langid_pipeline = match transport.as_deref() {
                    Some(t) => Pipeline::with_options_and_transport(langid_opts, t)?,
                    None => Pipeline::with_options(langid_opts)?,
                };

                let loaded_manifest = if options.use_resources {
                    let Some(res_cfg) = &resolved_res_cfg else {
                        return Err(StanzaError::config(
                            "missing ResourceConfig when use_resources is true",
                        ));
                    };
                    let cache = ResourceCache::new(res_cfg.model_dir());
                    let manifest_path = cache.resources_json_path();
                    if manifest_path.exists() {
                        Some(ResourceManifest::load_file(&manifest_path)?)
                    } else {
                        None
                    }
                } else {
                    None
                };

                (
                    Arc::new(PipelineLanguageDetector {
                        pipeline: langid_pipeline,
                    }),
                    loaded_manifest,
                )
            };

        Ok(Self {
            detector,
            cache: Mutex::new(LruPipelineCache::new(options.max_cache_size)),
            max_cache_size: options.max_cache_size,
            download_method: options.download_method,
            resource_config: resolved_res_cfg,
            model_dir: effective_model_dir,
            transport_config: options.transport_config,
            use_resources: options.use_resources,
            device,
            restrict: options.restrict,
            allowed_languages,
            default_processors: normalized_default_processors,
            lang_configs: normalized_lang_configs,
            registry: options.registry,
            shared_context,
            manifest,
            transport,
        })
    }

    /// Returns the maximum number of language pipelines held simultaneously in the LRU cache.
    pub const fn max_cache_size(&self) -> usize {
        self.max_cache_size
    }

    /// Returns the shared [`ProcessorContext`] inherited by all lazily loaded language pipelines.
    pub fn context(&self) -> &ProcessorContext {
        &self.shared_context
    }

    /// Returns the effective default [`DeviceSpec`] for this multilingual pipeline.
    pub fn device(&self) -> &DeviceSpec {
        &self.device
    }

    /// Returns the currently cached language codes ordered from least-recently-used to
    /// most-recently-used.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the internal cache mutex is poisoned.
    pub fn cached_languages(&self) -> Result<Vec<String>> {
        let guard = self.lock_cache()?;
        Ok(guard.cached_languages())
    }

    /// Removes all cached language pipelines from the LRU cache while preserving the shared
    /// [`ProcessorContext`] extension store.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the internal cache mutex is poisoned.
    pub fn clear_cache(&self) -> Result<()> {
        let mut guard = self.lock_cache()?;
        guard.clear();
        Ok(())
    }

    /// Returns the cached [`Pipeline`] for `lang`, or lazily constructs and caches it.
    ///
    /// Cache lock acquisition is strictly limited to lookup, recency update, and insertion;
    /// pipeline construction runs outside the mutex.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if `lang` is invalid, disallowed by
    /// `restrict`, has zero supported `default_processors`, or if the cache mutex is poisoned;
    /// propagates pipeline construction errors otherwise.
    pub fn get_or_load_pipeline(&self, lang: &str) -> Result<Arc<Pipeline>> {
        let canonical = canonicalize_multilingual_lang(lang, false)?;
        if self.restrict && !self.is_language_allowed(&canonical) {
            return Err(StanzaError::pipeline(format!(
                "language '{canonical}' is not permitted by MultilingualPipeline restrict policy"
            )));
        }

        {
            let mut guard = self.lock_cache()?;
            if let Some(hit) = guard.get(&canonical) {
                return Ok(hit);
            }
        }

        let built = Arc::new(self.build_language_pipeline(&canonical)?);

        let mut guard = self.lock_cache()?;
        Ok(guard.insert_or_get(canonical, built))
    }

    /// Detects the language of `input` and routes it to the corresponding language [`Pipeline`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`MultilingualPipeline::bulk_process`].
    pub fn process(&self, input: impl Into<PipelineInput>) -> Result<Document> {
        let mut results = self.bulk_process(std::iter::once(input))?;
        results.pop().ok_or_else(|| {
            StanzaError::pipeline("multilingual process produced no output document")
        })
    }

    /// Detects languages across `inputs`, groups documents by canonical language code, executes
    /// each language batch against its cached [`Pipeline`], and reassembles results in the
    /// original input order.
    ///
    /// Returns `Ok(Vec::new())` immediately for empty inputs.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if language detection omits or assigns an
    /// invalid or disallowed language, or propagates pipeline loading and processing errors.
    pub fn bulk_process<I, T>(&self, inputs: I) -> Result<Vec<Document>>
    where
        I: IntoIterator<Item = T>,
        T: Into<PipelineInput>,
    {
        let mut docs = Vec::new();
        for item in inputs {
            docs.push(item.into().into_document()?);
        }
        if docs.is_empty() {
            return Ok(docs);
        }

        let total = docs.len();
        self.detector.detect(&mut docs)?;

        let mut grouped: BTreeMap<String, Vec<(usize, Document)>> = BTreeMap::new();
        for (idx, mut doc) in docs.into_iter().enumerate() {
            let Some(raw_lang) = doc.lang() else {
                return Err(StanzaError::pipeline(format!(
                    "language detector did not set Document::lang for input at index {idx}"
                )));
            };
            let canonical = canonicalize_multilingual_lang(raw_lang, false)?;
            if self.restrict && !self.is_language_allowed(&canonical) {
                return Err(StanzaError::pipeline(format!(
                    "detected language '{canonical}' for input at index {idx} is not in allowed languages"
                )));
            }
            doc.set_lang(Some(canonical.clone()));
            grouped.entry(canonical).or_default().push((idx, doc));
        }

        let mut slots: Vec<Option<Document>> = vec![None; total];
        for (lang, batch) in grouped {
            let pipeline = self.get_or_load_pipeline(&lang)?;
            let mut indices = Vec::with_capacity(batch.len());
            let mut lang_docs = Vec::with_capacity(batch.len());
            for (idx, doc) in batch {
                indices.push(idx);
                lang_docs.push(doc);
            }

            let processed = pipeline.bulk_process(lang_docs)?;
            if processed.len() != indices.len() {
                return Err(StanzaError::pipeline(format!(
                    "language pipeline '{lang}' returned {} documents for {} inputs",
                    processed.len(),
                    indices.len()
                )));
            }
            for (idx, doc) in indices.into_iter().zip(processed) {
                slots[idx] = Some(doc);
            }
        }

        let mut ordered = Vec::with_capacity(total);
        for (idx, slot) in slots.into_iter().enumerate() {
            let Some(doc) = slot else {
                return Err(StanzaError::pipeline(format!(
                    "missing processed multilingual document at output index {idx}"
                )));
            };
            ordered.push(doc);
        }
        Ok(ordered)
    }

    /// Convenience alias for [`MultilingualPipeline::bulk_process`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`MultilingualPipeline::bulk_process`].
    pub fn process_many<I, T>(&self, inputs: I) -> Result<Vec<Document>>
    where
        I: IntoIterator<Item = T>,
        T: Into<PipelineInput>,
    {
        self.bulk_process(inputs)
    }

    fn lock_cache(&self) -> Result<std::sync::MutexGuard<'_, LruPipelineCache>> {
        self.cache
            .lock()
            .map_err(|_| StanzaError::pipeline("multilingual pipeline LRU cache lock poisoned"))
    }

    fn is_language_allowed(&self, canonical_lang: &str) -> bool {
        self.allowed_languages
            .as_ref()
            .is_none_or(|allowed| allowed.contains(canonical_lang))
    }

    fn build_language_pipeline(&self, canonical_lang: &str) -> Result<Pipeline> {
        let mut opts = match self.lang_configs.get(canonical_lang) {
            Some(per_lang) => per_lang.clone().with_lang_override(canonical_lang),
            None => PipelineOptions::new(canonical_lang),
        };

        if !opts.has_custom_download_method() {
            opts = opts.with_download_method(self.download_method);
        }
        if !opts.has_custom_use_resources() {
            opts = opts.with_use_resources(self.use_resources);
        }
        if !opts.has_custom_registry() {
            opts = opts.with_registry(self.registry.clone());
        }
        if !opts.has_custom_transport_config() {
            opts = opts.with_transport_config(self.transport_config.clone());
        }
        if opts.resource_config().is_none()
            && let Some(res_cfg) = &self.resource_config
        {
            opts = opts.with_resource_config(res_cfg.clone());
        }
        if opts.model_dir().is_none()
            && let Some(dir) = &self.model_dir
        {
            opts = opts.with_model_dir(dir);
        }
        if opts.explicit_device().is_none() && opts.use_gpu().is_none() {
            opts = opts.with_device(self.device.clone());
        }
        if opts.shared_context().is_none() {
            opts = opts.with_shared_context(self.shared_context.clone());
        }

        if !opts.has_custom_processors()
            && let Some(default_procs) = &self.default_processors
        {
            if opts.use_resources() {
                if let Some(manifest) = &self.manifest
                    && let Ok((_, lang_resources)) = manifest.resolve_lang(canonical_lang)
                {
                    let supported: Vec<String> = default_procs
                        .iter()
                        .filter(|proc_name| language_supports_processor(lang_resources, proc_name))
                        .cloned()
                        .collect();
                    if supported.is_empty() {
                        return Err(StanzaError::pipeline(format!(
                            "none of the configured default_processors are supported for language '{canonical_lang}'"
                        )));
                    }
                    opts = opts.with_processors(ProcessorSpec::List(supported));
                } else {
                    opts = opts.with_processors(ProcessorSpec::List(default_procs.clone()));
                }
            } else {
                opts = opts.with_processors(ProcessorSpec::List(default_procs.clone()));
            }
        }

        match self.transport.as_deref() {
            Some(t) => Pipeline::with_options_and_transport(opts, t),
            None => Pipeline::with_options(opts),
        }
    }
}

fn load_manifest_for_multilingual(
    res_cfg: &ResourceConfig,
    download_method: DownloadMethod,
    transport_config: &TransportConfig,
    transport: Option<&dyn ResourceTransport>,
) -> Result<ResourceManifest> {
    let cache = ResourceCache::new(res_cfg.model_dir());
    match transport {
        Some(t) => {
            let (manifest, _) =
                fetch_or_load_manifest(res_cfg, &cache, download_method, transport_config, t)?;
            Ok(manifest)
        }
        None => {
            if download_method == DownloadMethod::None {
                let manifest_path = cache.resources_json_path();
                if !manifest_path.exists() {
                    return Err(StanzaError::resource(format!(
                        "resource manifest not found at '{}' while DownloadMethod::None is active",
                        manifest_path.display()
                    )));
                }
                return ResourceManifest::load_file(&manifest_path);
            }
            let http = HttpTransport::new(transport_config.clone())?;
            let (manifest, _) =
                fetch_or_load_manifest(res_cfg, &cache, download_method, transport_config, &http)?;
            Ok(manifest)
        }
    }
}

fn language_supports_processor(lang_resources: &LanguageResources, processor: &str) -> bool {
    lang_resources
        .processor_models(processor)
        .is_some_and(|models| !models.is_empty())
        || lang_resources
            .packages()
            .values()
            .any(|pkg| pkg.get(processor).is_some() || pkg.get_optional(processor).is_some())
        || lang_resources
            .default_processors()
            .is_some_and(|dp| dp.get(processor).is_some() || dp.get_optional(processor).is_some())
}

fn canonicalize_multilingual_lang(raw: &str, as_config_error: bool) -> Result<String> {
    if let Some(canonical) = canonicalize_lang(raw) {
        return Ok(canonical);
    }
    normalize_lang_code(raw).map_err(|_| {
        let msg = format!(
            "invalid language identifier '{raw}': must be non-empty without whitespace or control characters"
        );
        if as_config_error {
            StanzaError::config(msg)
        } else {
            StanzaError::pipeline(msg)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use crate::config::ProcessorConfig;
    use crate::processor::{Processor, ProcessorFactory};
    use crate::requirements::Requirement;
    use stanza_resf_resources::{TransferRequest, TransferResponse, md5_bytes};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn multilingual_types_satisfy_send_and_sync() {
        assert_send_sync::<MultilingualPipelineOptions>();
        assert_send_sync::<MultilingualPipeline>();
        assert_send_sync::<Box<dyn LanguageDetector>>();
        assert_send_sync::<Arc<dyn LanguageDetector>>();
    }

    struct PrefixDetector;

    impl LanguageDetector for PrefixDetector {
        fn detect(&self, docs: &mut [Document]) -> Result<()> {
            for doc in docs {
                if let Some(text) = doc.text().map(ToOwned::to_owned)
                    && let Some((prefix, _)) = text.split_once(':')
                {
                    if prefix == "NONE" {
                        doc.set_lang(None);
                    } else {
                        doc.set_lang(Some(prefix.to_string()));
                    }
                }
            }
            Ok(())
        }
    }

    struct LangMarkerProcessor {
        name: String,
        lang: String,
        requires: Vec<Requirement>,
        provides: Vec<Requirement>,
    }

    impl Processor for LangMarkerProcessor {
        fn name(&self) -> &str {
            &self.name
        }

        fn requires(&self) -> &[Requirement] {
            &self.requires
        }

        fn provides(&self) -> &[Requirement] {
            &self.provides
        }

        fn process(&self, doc: &mut Document) -> Result<()> {
            for sentence in doc.sentences_mut() {
                for word in sentence.words_mut() {
                    word.set_upos(Some(format!("{}:{}", self.lang, self.name)));
                }
            }
            Ok(())
        }
    }

    struct LangMarkerFactory {
        name: &'static str,
        req: Vec<&'static str>,
        needs_download: bool,
        build_counter: Arc<AtomicUsize>,
    }

    impl ProcessorFactory for LangMarkerFactory {
        fn name(&self) -> &str {
            self.name
        }

        fn requires_model_download(&self) -> bool {
            self.needs_download
        }

        fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            self.req.iter().map(|r| Requirement::new(*r)).collect()
        }

        fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            Ok(vec![Requirement::new(self.name)?])
        }

        fn build(
            &self,
            config: &ProcessorConfig,
            ctx: &ProcessorContext,
        ) -> Result<Box<dyn Processor>> {
            self.build_counter.fetch_add(1, Ordering::SeqCst);
            let _ = ctx.get_or_try_init_extension(|| Ok("shared-embedding-store".to_string()))?;
            Ok(Box::new(LangMarkerProcessor {
                name: self.name.to_string(),
                lang: ctx.lang().to_string(),
                requires: self.requires(config)?,
                provides: self.provides(config)?,
            }))
        }
    }

    struct MemoryTransport {
        files: BTreeMap<String, Vec<u8>>,
    }

    impl ResourceTransport for MemoryTransport {
        fn fetch_to_writer(
            &self,
            request: &TransferRequest,
            writer: &mut dyn Write,
        ) -> Result<TransferResponse> {
            let Some(bytes) = self.files.get(request.url()) else {
                return Err(StanzaError::network(
                    Some(404),
                    format!("mock 404 for {}", request.url()),
                ));
            };
            writer
                .write_all(bytes)
                .map_err(|e| StanzaError::io("write mock transport", None, e))?;
            Ok(TransferResponse::new(
                request.url(),
                200,
                bytes.len() as u64,
                Some(bytes.len() as u64),
            ))
        }
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "stanza_multilingual_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn offline_lang_opts(lang: &str) -> PipelineOptions {
        let mut overrides = BTreeMap::new();
        overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
        overrides.insert("pos".to_string(), vec!["default".to_string()]);
        overrides.insert("lemma".to_string(), vec!["identity".to_string()]);
        PipelineOptions::new(lang).with_processors(ProcessorSpec::from_multi_overrides(overrides))
    }

    #[test]
    fn validates_zero_cache_empty_restrict_and_missing_langid_factory() {
        // max_cache_size == 0 -> E005
        let err = MultilingualPipeline::with_options(
            MultilingualPipelineOptions::new()
                .with_use_resources(false)
                .with_language_detector(PrefixDetector)
                .with_max_cache_size(0),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E005");

        // restrict == true with empty allowed set and empty lang_configs -> E005
        let err = MultilingualPipeline::with_options(
            MultilingualPipelineOptions::new()
                .with_use_resources(false)
                .with_language_detector(PrefixDetector)
                .with_restrict(true),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E005");

        // Default langid detector when "langid" is unregistered -> E301
        let err = MultilingualPipeline::with_options(
            MultilingualPipelineOptions::new().with_use_resources(false),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E301");
    }

    #[test]
    fn lru_eviction_recency_refresh_clear_cache_and_shared_context_persistence() {
        let builds = Arc::new(AtomicUsize::new(0));
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(LangMarkerFactory {
            name: "pos",
            req: vec!["tokenize"],
            needs_download: false,
            build_counter: Arc::clone(&builds),
        })
        .unwrap();

        let shared = ProcessorContext::new("root");
        shared.insert_extension(Arc::new(42_u64)).unwrap();

        let mp = MultilingualPipeline::with_options(
            MultilingualPipelineOptions::new()
                .with_use_resources(false)
                .with_max_cache_size(2)
                .with_registry(reg)
                .with_shared_context(shared.clone())
                .with_language_detector(PrefixDetector)
                .with_lang_config("EN", offline_lang_opts("en"))
                .with_lang_config("fr", offline_lang_opts("fr"))
                .with_lang_config("zh", offline_lang_opts("zh-hans")),
        )
        .unwrap();

        assert_eq!(mp.max_cache_size(), 2);
        assert!(mp.cached_languages().unwrap().is_empty());

        // Load en, then fr -> cache: [en, fr]
        let p_en_1 = mp.get_or_load_pipeline("en").unwrap();
        let _p_fr = mp.get_or_load_pipeline("fr").unwrap();
        assert_eq!(mp.cached_languages().unwrap(), vec!["en", "fr"]);
        assert_eq!(builds.load(Ordering::SeqCst), 2);

        // Hit "EN" (canonicalizes to "en") -> refreshes recency -> cache: [fr, en]
        let p_en_2 = mp.get_or_load_pipeline("EN").unwrap();
        assert!(Arc::ptr_eq(&p_en_1, &p_en_2));
        assert_eq!(mp.cached_languages().unwrap(), vec!["fr", "en"]);
        assert_eq!(builds.load(Ordering::SeqCst), 2);

        // Load "zh" (canonicalizes to "zh-hans") -> evicts LRU "fr" -> cache: [en, zh-hans]
        let p_zh = mp.get_or_load_pipeline("zh").unwrap();
        assert_eq!(p_zh.lang(), "zh-hans");
        assert_eq!(mp.cached_languages().unwrap(), vec!["en", "zh-hans"]);
        assert_eq!(builds.load(Ordering::SeqCst), 3);

        // Shared context extension survives eviction and clear_cache.
        mp.clear_cache().unwrap();
        assert!(mp.cached_languages().unwrap().is_empty());
        assert_eq!(
            mp.context().get_extension::<u64>().unwrap().as_deref(),
            Some(&42_u64)
        );
        assert_eq!(
            mp.context()
                .get_extension::<String>()
                .unwrap()
                .as_deref()
                .map(String::as_str),
            Some("shared-embedding-store")
        );
    }

    #[test]
    fn batch_routing_preserves_original_order_and_enforces_restrict_and_missing_lang() {
        let builds = Arc::new(AtomicUsize::new(0));
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(LangMarkerFactory {
            name: "pos",
            req: vec!["tokenize"],
            needs_download: false,
            build_counter: Arc::clone(&builds),
        })
        .unwrap();

        let mp = MultilingualPipeline::with_options(
            MultilingualPipelineOptions::new()
                .with_use_resources(false)
                .with_restrict(true)
                .with_registry(reg)
                .with_language_detector(PrefixDetector)
                .with_lang_config("en", offline_lang_opts("en"))
                .with_lang_config("fr", offline_lang_opts("fr")),
        )
        .unwrap();

        // Empty batch returns Ok(empty)
        assert!(mp.bulk_process(Vec::<String>::new()).unwrap().is_empty());

        let docs = mp
            .process_many([
                "fr:bonjour monde",
                "EN:hello world",
                "fr:merci",
                "en:rust stanza",
            ])
            .unwrap();
        assert_eq!(docs.len(), 4);
        assert_eq!(docs[0].lang(), Some("fr"));
        assert_eq!(docs[0].text(), Some("fr:bonjour monde"));
        assert_eq!(docs[0].iter_words().next().unwrap().upos(), Some("fr:pos"));

        assert_eq!(docs[1].lang(), Some("en"));
        assert_eq!(docs[1].text(), Some("EN:hello world"));
        assert_eq!(docs[1].iter_words().next().unwrap().upos(), Some("en:pos"));

        assert_eq!(docs[2].lang(), Some("fr"));
        assert_eq!(docs[2].text(), Some("fr:merci"));
        assert_eq!(docs[3].lang(), Some("en"));
        assert_eq!(docs[3].text(), Some("en:rust stanza"));

        // Single process delegates cleanly.
        let single = mp.process("en:single doc").unwrap();
        assert_eq!(single.lang(), Some("en"));
        assert_eq!(single.num_words(), 2);

        // Disallowed language returns E301.
        let err = mp.process("de:hallo welt").unwrap_err();
        assert_eq!(err.code(), "E301");

        // Missing detected language returns E301.
        let err = mp.process("NONE:missing lang").unwrap_err();
        assert_eq!(err.code(), "E301");
    }

    #[test]
    fn default_processors_manifest_intersection_includes_identity_and_optional_and_rejects_empty() {
        let model_dir = unique_temp_dir("manifest_intersect");
        let tok_bytes = b"fake-tok-model".to_vec();
        let tok_md5 = md5_bytes(&tok_bytes);
        let coref_bytes = b"fake-coref-model".to_vec();
        let coref_md5 = md5_bytes(&coref_bytes);

        let manifest_json = format!(
            r#"{{
                "url": "https://models.example/{{lang}}/{{filename}}",
                "en": {{
                    "lang_name": "English",
                    "packages": {{
                        "default": {{
                            "tokenize": "ewt",
                            "lemma": "identity",
                            "optional": {{
                                "coref": "ontonotes"
                            }}
                        }}
                    }},
                    "tokenize": {{
                        "ewt": {{ "md5": "{tok_md5}" }}
                    }},
                    "coref": {{
                        "ontonotes": {{ "md5": "{coref_md5}" }}
                    }}
                }},
                "ko": {{
                    "lang_name": "Korean",
                    "packages": {{
                        "default": {{
                            "tokenize": "kaist"
                        }}
                    }},
                    "tokenize": {{
                        "kaist": {{ "md5": "{tok_md5}" }}
                    }}
                }}
            }}"#
        );

        let mut files = BTreeMap::new();
        files.insert(
            "https://manifest.example/resources_1.15.0.json".to_string(),
            manifest_json.into_bytes(),
        );
        files.insert(
            "https://models.example/en/tokenize/ewt.pt".to_string(),
            tok_bytes.clone(),
        );
        files.insert(
            "https://models.example/en/coref/ontonotes.pt".to_string(),
            coref_bytes,
        );
        files.insert(
            "https://models.example/ko/tokenize/kaist.pt".to_string(),
            tok_bytes,
        );
        let transport = Arc::new(MemoryTransport { files });

        let builds = Arc::new(AtomicUsize::new(0));
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(LangMarkerFactory {
            name: "tokenize",
            req: vec![],
            needs_download: true,
            build_counter: Arc::clone(&builds),
        })
        .unwrap();
        reg.register(LangMarkerFactory {
            name: "coref",
            req: vec!["tokenize"],
            needs_download: true,
            build_counter: Arc::clone(&builds),
        })
        .unwrap();

        let res_cfg =
            ResourceConfig::new(&model_dir).with_resources_url("https://manifest.example");

        // Request ["tokenize", "lemma", "coref", "ner"]:
        // For "en", "lemma" (identity, no models["lemma"]) and "coref" (optional) MUST be kept,
        // while unsupported "ner" is filtered out!
        let mp = MultilingualPipeline::with_options_and_transport(
            MultilingualPipelineOptions::new()
                .with_resource_config(res_cfg.clone())
                .with_download_method(DownloadMethod::DownloadResources)
                .with_default_processors(["tokenize", "lemma", "coref", "ner"])
                .with_registry(reg.clone())
                .with_language_detector(PrefixDetector),
            Arc::clone(&transport) as Arc<dyn ResourceTransport>,
        )
        .unwrap();

        let en_pipe = mp.get_or_load_pipeline("en").unwrap();
        assert_eq!(
            en_pipe.processor_names(),
            vec!["tokenize", "lemma", "coref"]
        );

        // If intersection yields zero processors ("ko" lacks "ner" and "sentiment"), return E301!
        let mp_empty = MultilingualPipeline::with_options_and_transport(
            MultilingualPipelineOptions::new()
                .with_resource_config(res_cfg)
                .with_download_method(DownloadMethod::ReuseResources)
                .with_default_processors(["ner", "sentiment"])
                .with_registry(reg)
                .with_language_detector(PrefixDetector),
            transport as Arc<dyn ResourceTransport>,
        )
        .unwrap();

        let err = mp_empty.get_or_load_pipeline("ko").unwrap_err();
        assert_eq!(err.code(), "E301");

        let _ = std::fs::remove_dir_all(&model_dir);
    }

    #[test]
    fn concurrent_multithreaded_lookups_and_routing_are_safe() {
        let builds = Arc::new(AtomicUsize::new(0));
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(LangMarkerFactory {
            name: "pos",
            req: vec!["tokenize"],
            needs_download: false,
            build_counter: Arc::clone(&builds),
        })
        .unwrap();

        let mp = Arc::new(
            MultilingualPipeline::with_options(
                MultilingualPipelineOptions::new()
                    .with_use_resources(false)
                    .with_max_cache_size(3)
                    .with_registry(reg)
                    .with_language_detector(PrefixDetector)
                    .with_lang_config("en", offline_lang_opts("en"))
                    .with_lang_config("fr", offline_lang_opts("fr"))
                    .with_lang_config("es", offline_lang_opts("es")),
            )
            .unwrap(),
        );

        thread::scope(|scope| {
            let mut handles = Vec::new();
            for idx in 0..6 {
                let mp_ref = Arc::clone(&mp);
                handles.push(scope.spawn(move || {
                    let batch = vec![
                        format!("en:thread {idx} english"),
                        format!("fr:thread {idx} francais"),
                        format!("es:thread {idx} espanol"),
                    ];
                    let out = mp_ref.bulk_process(batch).unwrap();
                    assert_eq!(out.len(), 3);
                    assert_eq!(out[0].lang(), Some("en"));
                    assert_eq!(out[1].lang(), Some("fr"));
                    assert_eq!(out[2].lang(), Some("es"));
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }
        });

        assert_eq!(mp.cached_languages().unwrap().len(), 3);
    }
}
