//! Single-language pipeline orchestrator (`Pipeline`, `PipelineOptions`,
//! `PipelineInput`, and `PipelineStream`).
//!
//! Coordinates layer-3 resource preparation, factory resolution, pre-load
//! requirement verification, deterministic execution ordering, single/partial/
//! CoNLL-U processing, batching, `std::thread::scope`-based parallel batching,
//! and streaming execution with continuous sentence reindexing.

// DD:DQ-88 — Completes layer-4 core orchestration with zero new external crates and Send + Sync contracts.
// DD:DQ-89 — Implements #[non_exhaustive] PipelineOptions builder and 5-stage deterministic option merging.
// DD:DQ-90 — Connects 3-tier Pipeline constructors to layer-3 prepare_pipeline_resources and direct assembly.
// DD:DQ-91 — Defines strongly typed PipelineInput enum and Pipeline metadata inspection surface.
// DD:DQ-92 — Implements process, process_with_processors (auto-MWT, unloaded E301), and process_conllu.
// DD:DQ-93 — Implements bulk_process, process_many, std::thread::scope parallel batching, and PipelineStream.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::thread;

use stanza_resf_doc::{CoNLL, ConllReadOptions, Document};
use stanza_resf_infra::constants::{MWT, TOKENIZE, normalize_lang_code};
use stanza_resf_infra::error::{Result, StanzaError};
use stanza_resf_resources::{
    DownloadMethod, PackageSpec, ProcessorSpec, ResolvedPipelineResources, ResourceCache,
    ResourceConfig, ResourceManifest, ResourceRequest, ResourceTransport, TransportConfig,
    prepare_pipeline_resources, prepare_pipeline_resources_with_transport,
};

use crate::builtin::PRETOKENIZED_VARIANT;
use crate::config::{
    ConfigValue, ProcessorConfig, split_processor_options, standard_processor_names,
};
use crate::context::{DeviceSpec, ProcessorContext};
use crate::processor::{Processor, ProcessorFactory};
use crate::registry::ProcessorRegistry;
use crate::requirements::{
    ProcessorSpecEntry, RequirementSet, plan_execution_order, validate_processor_chain,
};

/// Default document batch size used by [`Pipeline::stream`], matching upstream `core.py`.
pub const DEFAULT_STREAM_BATCH_SIZE: usize = 50;

// DD:DQ-269 — Adds 4-part Rustdoc and examples to PipelineOptions, PipelineInput, and Pipeline.
/// Builder-style configuration for constructing a [`Pipeline`].
///
/// Merges options deterministically across five stages:
/// 1. Layer-3 [`ResolvedPipelineResources`] (`ProcessorConfig::from_resolved`),
/// 2. Flat `<processor>_<option>` entries (`split_processor_options`),
/// 3. Direct per-processor options (`with_processor_option`),
/// 4. Global `pretagged == true` fallback propagation,
/// 5. Pipeline-level fixed keys (`lang`, `mode = "predict"`).
///
/// # Thread Safety
///
/// `PipelineOptions` is `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces `stanza.Pipeline(**kwargs)` with a `#[non_exhaustive]` typed builder accepting an
/// explicit [`ProcessorRegistry`] and [`DeviceSpec`].
///
/// # Examples
///
/// ```rust
/// use stanza_resf_pipeline::{DeviceSpec, PipelineOptions};
/// use stanza_resf_resources::DownloadMethod;
///
/// let opts = PipelineOptions::new("en")
///     .with_download_method(DownloadMethod::None)
///     .with_device(DeviceSpec::Cpu);
/// assert_eq!(opts.lang(), "en");
/// assert_eq!(opts.download_method(), DownloadMethod::None);
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PipelineOptions {
    lang: String,
    package: PackageSpec,
    processors: ProcessorSpec,
    download_method: DownloadMethod,
    resource_config: Option<ResourceConfig>,
    model_dir: Option<PathBuf>,
    transport_config: TransportConfig,
    use_resources: bool,
    device: Option<DeviceSpec>,
    use_gpu: Option<bool>,
    registry: ProcessorRegistry,
    shared_context: Option<ProcessorContext>,
    pretagged: bool,
    tokenize_pretokenized: bool,
    check_requirements: bool,
    allow_unknown_language: bool,
    processor_options: BTreeMap<String, BTreeMap<String, ConfigValue>>,
    flat_options: BTreeMap<String, ConfigValue>,
    has_custom_processors: bool,
    has_custom_download_method: bool,
    has_custom_use_resources: bool,
    has_custom_registry: bool,
    has_custom_transport_config: bool,
}

impl PipelineOptions {
    /// Creates [`PipelineOptions`] for `lang` with upstream Stanza defaults.
    pub fn new(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            package: PackageSpec::Default,
            processors: ProcessorSpec::Default,
            download_method: DownloadMethod::DownloadResources,
            resource_config: None,
            model_dir: None,
            transport_config: TransportConfig::new(),
            use_resources: true,
            device: None,
            use_gpu: None,
            registry: ProcessorRegistry::with_builtins(),
            shared_context: None,
            pretagged: false,
            tokenize_pretokenized: false,
            check_requirements: true,
            allow_unknown_language: false,
            processor_options: BTreeMap::new(),
            flat_options: BTreeMap::new(),
            has_custom_processors: false,
            has_custom_download_method: false,
            has_custom_use_resources: false,
            has_custom_registry: false,
            has_custom_transport_config: false,
        }
    }

    /// Sets the [`PackageSpec`] used for resource resolution.
    pub fn with_package(mut self, package: PackageSpec) -> Self {
        self.package = package;
        self
    }

    /// Sets the [`ProcessorSpec`] defining which processors to load.
    pub fn with_processors(mut self, processors: ProcessorSpec) -> Self {
        self.processors = processors;
        self.has_custom_processors = true;
        self
    }

    /// Sets the [`DownloadMethod`] policy for layer-3 resource preparation.
    pub const fn with_download_method(mut self, download_method: DownloadMethod) -> Self {
        self.download_method = download_method;
        self.has_custom_download_method = true;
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

    /// Sets the layer-3 [`TransportConfig`] for remote resource transfers.
    pub fn with_transport_config(mut self, transport_config: TransportConfig) -> Self {
        self.transport_config = transport_config;
        self.has_custom_transport_config = true;
        self
    }

    /// Controls whether layer-3 resource resolution (`resources.json` and model verification)
    /// is executed during pipeline initialization.
    pub const fn with_use_resources(mut self, use_resources: bool) -> Self {
        self.use_resources = use_resources;
        self.has_custom_use_resources = true;
        self
    }

    /// Explicitly sets the target [`DeviceSpec`], taking precedence over [`Self::with_use_gpu`].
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

    /// Replaces the [`ProcessorRegistry`] used to resolve processor factories.
    pub fn with_registry(mut self, registry: ProcessorRegistry) -> Self {
        self.registry = registry;
        self.has_custom_registry = true;
        self
    }

    /// Supplies a shared [`ProcessorContext`] whose type-erased extension store will be
    /// inherited by this pipeline.
    pub fn with_shared_context(mut self, context: ProcessorContext) -> Self {
        self.shared_context = Some(context);
        self
    }

    /// Enables or disables global `pretagged` propagation into processors without an explicit
    /// per-processor `pretagged` setting.
    pub const fn with_pretagged(mut self, pretagged: bool) -> Self {
        self.pretagged = pretagged;
        self
    }

    /// Controls pretokenized mode (`tokenize_pretokenized`), disabling automatic MWT addition
    /// and routing `"tokenize"` to the non-downloaded `"pretokenized"` variant.
    pub const fn with_tokenize_pretokenized(mut self, tokenize_pretokenized: bool) -> Self {
        self.tokenize_pretokenized = tokenize_pretokenized;
        self
    }

    /// Controls whether requirement verification and topological ordering via
    /// [`plan_execution_order`] are enforced during construction.
    pub const fn with_check_requirements(mut self, check_requirements: bool) -> Self {
        self.check_requirements = check_requirements;
        self
    }

    /// Allows falling back to explicit `ProcessorSpec::List`/`Overrides` when `use_resources`
    /// is enabled and the requested language is absent from the resource manifest.
    pub const fn with_allow_unknown_language(mut self, allow_unknown_language: bool) -> Self {
        self.allow_unknown_language = allow_unknown_language;
        self
    }

    /// Inserts or updates a direct per-processor option (`stage 3` precedence).
    pub fn with_processor_option(
        mut self,
        processor: impl Into<String>,
        key: impl Into<String>,
        value: impl Into<ConfigValue>,
    ) -> Self {
        let proc_name = processor.into().trim().to_ascii_lowercase();
        let opt_key = key.into().trim().to_ascii_lowercase();
        self.processor_options
            .entry(proc_name)
            .or_default()
            .insert(opt_key, value.into());
        self
    }

    /// Inserts or updates a single flat `<processor>_<option>` entry (`stage 2` precedence).
    pub fn with_flat_option(
        mut self,
        key: impl Into<String>,
        value: impl Into<ConfigValue>,
    ) -> Self {
        self.flat_options.insert(key.into(), value.into());
        self
    }

    /// Inserts multiple flat `<processor>_<option>` entries (`stage 2` precedence).
    pub fn with_flat_options<I>(mut self, options: I) -> Self
    where
        I: IntoIterator<Item = (String, ConfigValue)>,
    {
        for (key, value) in options {
            self.flat_options.insert(key, value);
        }
        self
    }

    /// Returns the raw configured language identifier.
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

    /// Returns whether layer-3 resource resolution is enabled.
    pub const fn use_resources(&self) -> bool {
        self.use_resources
    }

    /// Returns the optional explicitly configured [`DeviceSpec`].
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

    /// Returns the configured [`ProcessorRegistry`].
    pub fn registry(&self) -> &ProcessorRegistry {
        &self.registry
    }

    /// Returns the optional shared [`ProcessorContext`].
    pub fn shared_context(&self) -> Option<&ProcessorContext> {
        self.shared_context.as_ref()
    }

    /// Returns whether global `pretagged` propagation is enabled.
    pub const fn pretagged(&self) -> bool {
        self.pretagged
    }

    /// Returns whether pretokenized mode is enabled.
    pub const fn tokenize_pretokenized(&self) -> bool {
        self.tokenize_pretokenized
    }

    /// Returns whether requirement validation and topological ordering are enabled.
    pub const fn check_requirements(&self) -> bool {
        self.check_requirements
    }

    /// Returns whether unknown languages may fall back to explicit offline processors.
    pub const fn allow_unknown_language(&self) -> bool {
        self.allow_unknown_language
    }

    /// Returns the per-processor direct option map.
    pub fn processor_options(&self) -> &BTreeMap<String, BTreeMap<String, ConfigValue>> {
        &self.processor_options
    }

    /// Returns the flat `<processor>_<option>` map.
    pub fn flat_options(&self) -> &BTreeMap<String, ConfigValue> {
        &self.flat_options
    }

    pub(crate) fn with_lang_override(mut self, lang: impl Into<String>) -> Self {
        self.lang = lang.into();
        self
    }

    pub(crate) const fn has_custom_processors(&self) -> bool {
        self.has_custom_processors
    }

    pub(crate) const fn has_custom_download_method(&self) -> bool {
        self.has_custom_download_method
    }

    pub(crate) const fn has_custom_use_resources(&self) -> bool {
        self.has_custom_use_resources
    }

    pub(crate) const fn has_custom_registry(&self) -> bool {
        self.has_custom_registry
    }

    pub(crate) const fn has_custom_transport_config(&self) -> bool {
        self.has_custom_transport_config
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

/// Strongly typed input accepted by [`Pipeline`] execution methods.
///
/// Implements `From<&str>`, `From<String>`, `From<Document>`, and `From<Vec<Vec<String>>>`
/// so callers can pass text, existing documents, or pretokenized sentences directly to
/// [`Pipeline::process`].
///
/// # Thread Safety
///
/// `PipelineInput` is `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces dynamic `isinstance` checks in `Pipeline.__call__` with an explicit enum.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_pipeline::PipelineInput;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let input: PipelineInput = "Hello world".into();
/// let doc = input.into_document()?;
/// assert_eq!(doc.text(), Some("Hello world"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PipelineInput {
    /// Raw text string wrapped into an empty-sentence [`Document`].
    Text(String),
    /// Existing [`Document`] passed through directly for annotation.
    Document(Document),
    /// Pre-split sentence token lists mirroring Python Stanza's `List[List[str]]`.
    Pretokenized(Vec<Vec<String>>),
}

impl PipelineInput {
    /// Converts this input into a [`Document`] ready for processor execution.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError`] if pretokenized document assembly fails.
    pub fn into_document(self) -> Result<Document> {
        match self {
            Self::Text(text) => Ok(Document::with_text(Vec::new(), text)),
            Self::Document(doc) => Ok(doc),
            Self::Pretokenized(sentences) => {
                crate::builtin::PretokenizedTokenizer::document_from_tokens(&sentences)
            }
        }
    }
}

impl From<&str> for PipelineInput {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<String> for PipelineInput {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<Document> for PipelineInput {
    fn from(value: Document) -> Self {
        Self::Document(value)
    }
}

impl From<Vec<Vec<String>>> for PipelineInput {
    fn from(value: Vec<Vec<String>>) -> Self {
        Self::Pretokenized(value)
    }
}

/// Single-language NLP pipeline orchestrator executing a validated sequence of [`Processor`]s.
///
/// # Errors
///
/// Construction returns [`StanzaError::Pipeline`] (`E301`) for unregistered processors,
/// [`StanzaError::PipelineRequirement`] (`E302`) for unsatisfied dependencies, or resource/model
/// errors (`E201`–`E205`, `E406`). Processing methods propagate [`StanzaError::Processor`] (`E303`).
///
/// # Thread Safety
///
/// `Pipeline` implements `Send + Sync` and supports lock-free concurrent inference across threads.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Mirrors `stanza.Pipeline` while preserving strict unidirectional layering, explicit registry
/// injection, and typed `Result` error propagation.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_pipeline::{IdentityLemmatizer, Pipeline, PretokenizedTokenizer};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let pipe = Pipeline::from_processors(
///     "en",
///     vec![
///         Box::new(PretokenizedTokenizer::new()),
///         Box::new(IdentityLemmatizer::new()),
///     ],
/// )?;
/// let doc = pipe.process("Hello world")?;
/// assert_eq!(doc.sentences()[0].words().count(), 2);
/// # Ok(())
/// # }
/// ```
pub struct Pipeline {
    lang: String,
    device: DeviceSpec,
    context: ProcessorContext,
    processors: Vec<Box<dyn Processor>>,
    resources: Option<ResolvedPipelineResources>,
}

impl fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = self.processor_names();
        f.debug_struct("Pipeline")
            .field("lang", &self.lang)
            .field("device", &self.device)
            .field("processors", &names)
            .field("has_resources", &self.resources.is_some())
            .finish()
    }
}

impl Pipeline {
    /// Builds a [`Pipeline`] for `lang` with default [`PipelineOptions`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Pipeline::with_options`].
    pub fn new(lang: impl Into<String>) -> Result<Self> {
        Self::with_options(PipelineOptions::new(lang))
    }

    /// Builds a [`Pipeline`] from `options`, using the default layer-3 transport when
    /// `use_resources` is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError`] on configuration (`E005`), environment (`E004`), resource (`E201`),
    /// manifest (`E202`), network (`E203`), checksum (`E204`), unregistered factory (`E301`),
    /// requirement (`E302`), or processor build (`E303`) failures.
    pub fn with_options(options: PipelineOptions) -> Result<Self> {
        Self::build_internal(options, None)
    }

    /// Builds a [`Pipeline`] from `options` using an injected [`ResourceTransport`] for
    /// deterministic offline resource preparation and testing.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError`] on configuration, resource, manifest, transport, registry,
    /// requirement, or processor build failures.
    pub fn with_options_and_transport(
        options: PipelineOptions,
        transport: &dyn ResourceTransport,
    ) -> Result<Self> {
        Self::build_internal(options, Some(transport))
    }

    /// Directly assembles a [`Pipeline`] from pre-built [`Processor`] instances, validating
    /// non-empty `lang`, unique processor names, and sequential prerequisite satisfaction.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `lang` is invalid, or
    /// [`StanzaError::PipelineRequirement`] (`E302`) if duplicate processor names or unmet
    /// prerequisites are detected.
    pub fn from_processors(
        lang: impl Into<String>,
        processors: Vec<Box<dyn Processor>>,
    ) -> Result<Self> {
        let normalized_lang = validate_pipeline_lang(&lang.into())?;
        let mut seen = BTreeSet::new();
        let mut entries = Vec::with_capacity(processors.len());

        for proc_obj in &processors {
            let entry = ProcessorSpecEntry::new(
                proc_obj.name(),
                proc_obj.requires().iter().cloned(),
                proc_obj.provides().iter().cloned(),
            )?
            .with_optional_variant(proc_obj.variant().map(ToOwned::to_owned))?;

            if !seen.insert(entry.processor().to_string()) {
                return Err(StanzaError::pipeline_requirement(
                    entry.processor().to_string(),
                    Vec::new(),
                    format!(
                        "duplicate processor '{}' in pipeline specification",
                        entry.processor()
                    ),
                ));
            }
            entries.push(entry);
        }

        validate_processor_chain(&entries, &RequirementSet::new())?;

        let context = ProcessorContext::new(&normalized_lang);
        Ok(Self {
            lang: normalized_lang,
            device: DeviceSpec::Auto,
            context,
            processors,
            resources: None,
        })
    }

    /// Directly assembles a [`Pipeline`] from pre-built [`Processor`] instances without
    /// running requirement validation.
    pub fn from_processors_unchecked(
        lang: impl Into<String>,
        processors: Vec<Box<dyn Processor>>,
    ) -> Self {
        let raw_lang = lang.into();
        let normalized_lang =
            normalize_lang_code(&raw_lang).unwrap_or_else(|_| raw_lang.trim().to_ascii_lowercase());
        let context = ProcessorContext::new(&normalized_lang);
        Self {
            lang: normalized_lang,
            device: DeviceSpec::Auto,
            context,
            processors,
            resources: None,
        }
    }

    fn build_internal(
        options: PipelineOptions,
        transport: Option<&dyn ResourceTransport>,
    ) -> Result<Self> {
        let requested_lang = validate_pipeline_lang(&options.lang)?;
        let device = options.resolved_device();

        // Build known-processor universe for flat option splitting before resolving resources
        // so malformed flat keys fail fast with E005.
        let mut known_processors = standard_processor_names();
        known_processors.extend(options.registry.registered_processors());
        collect_spec_processor_names(&options.processors, &mut known_processors);
        for key in options.processor_options.keys() {
            if !key.is_empty() {
                known_processors.insert(key.clone());
            }
        }
        let split_flat = split_processor_options(&options.flat_options, &known_processors)?;

        let effective_tokenize_pretokenized = resolve_effective_tokenize_pretokenized(
            options.tokenize_pretokenized,
            &split_flat,
            &options.processor_options,
        )?;

        // Stage 1: build base ProcessorConfigs (from layer-3 resources or offline spec).
        let (canonical_lang, resolved_resources, effective_model_dir, mut base_configs) = if options
            .use_resources
        {
            let res_cfg = options.resolve_resource_config()?;
            let model_dir = res_cfg.model_dir().to_path_buf();
            let request =
                build_resource_request(&options, &requested_lang, effective_tokenize_pretokenized)?;

            let prepared = match transport {
                Some(t) => prepare_pipeline_resources_with_transport(
                    &request,
                    &res_cfg,
                    &options.transport_config,
                    t,
                ),
                None => prepare_pipeline_resources(&request, &res_cfg, &options.transport_config),
            };

            match prepared {
                Ok(resolved) => {
                    let lang = resolved.lang().to_string();
                    let mut configs = Vec::with_capacity(resolved.processor_order().len());
                    for proc_name in resolved.processor_order() {
                        if let Some(res_proc) = resolved.processor(proc_name) {
                            let mut cfg = ProcessorConfig::from_resolved(res_proc);
                            if cfg.processor() == TOKENIZE && effective_tokenize_pretokenized {
                                cfg = cfg.with_variant(PRETOKENIZED_VARIANT);
                            }
                            configs.push(cfg);
                        }
                    }
                    (lang, Some(resolved), Some(model_dir), configs)
                }
                Err(err)
                    if options.allow_unknown_language
                        && is_unknown_language_in_manifest(&err, &res_cfg, &requested_lang) =>
                {
                    if matches!(options.processors, ProcessorSpec::Default) {
                        return Err(err);
                    }
                    let configs = build_offline_processor_configs(
                        &options.processors,
                        effective_tokenize_pretokenized,
                    )?;
                    (requested_lang, None, Some(model_dir), configs)
                }
                Err(err) => return Err(err),
            }
        } else {
            let configs = build_offline_processor_configs(
                &options.processors,
                effective_tokenize_pretokenized,
            )?;
            (requested_lang, None, options.model_dir.clone(), configs)
        };

        // Stages 2-5: deterministic 5-stage option merge per processor.
        for cfg in &mut base_configs {
            let proc_name = cfg.processor().to_string();

            // Stage 2: flat <processor>_<option> entries.
            if let Some(flat_for_proc) = split_flat.get(&proc_name) {
                for (k, v) in flat_for_proc {
                    *cfg = cfg.clone().with_option(k.clone(), v.clone());
                }
            }

            // Stage 3: direct per-processor options override flat options.
            if let Some(direct_for_proc) = options.processor_options.get(&proc_name) {
                for (k, v) in direct_for_proc {
                    *cfg = cfg.clone().with_option(k.clone(), v.clone());
                }
            }

            // Stage 4: global pretagged fallback propagation when processor did not specify it.
            if options.pretagged && !cfg.contains_option("pretagged") {
                *cfg = cfg.clone().with_option("pretagged", true);
            }

            // Stage 5: pipeline-level fixed keys always take highest precedence.
            *cfg = cfg
                .clone()
                .with_option("lang", canonical_lang.clone())
                .with_option("mode", "predict");
        }

        // Pre-load factory lookup and conditional requires/provides evaluation.
        let mut factories_by_name: BTreeMap<
            String,
            (ProcessorConfig, std::sync::Arc<dyn ProcessorFactory>),
        > = BTreeMap::new();
        let mut spec_entries = Vec::with_capacity(base_configs.len());

        for cfg in base_configs {
            let factory = options.registry.resolve(cfg.processor(), cfg.variant())?;
            let requires = factory.requires(&cfg)?;
            let provides = factory.provides(&cfg)?;
            let entry = ProcessorSpecEntry::new(cfg.processor(), requires, provides)?
                .with_optional_variant(cfg.variant().map(ToOwned::to_owned))?;

            let proc_key = entry.processor().to_string();
            if factories_by_name.contains_key(&proc_key) {
                return Err(StanzaError::pipeline_requirement(
                    proc_key.clone(),
                    Vec::new(),
                    format!("duplicate processor '{proc_key}' in pipeline specification"),
                ));
            }
            factories_by_name.insert(proc_key, (cfg, factory));
            spec_entries.push(entry);
        }

        // Execution order planning and requirement verification prior to building processors.
        let ordered_names: Vec<String> = if options.check_requirements {
            let plan = plan_execution_order(&spec_entries, &RequirementSet::new())?;
            plan.steps()
                .iter()
                .map(|step| step.processor().to_string())
                .collect()
        } else {
            spec_entries
                .iter()
                .map(|entry| entry.processor().to_string())
                .collect()
        };

        // Construct shared ProcessorContext preserving extension storage if supplied.
        let context = match options.shared_context {
            Some(shared) => shared
                .with_lang(&canonical_lang)
                .with_device(device.clone())
                .with_optional_resources(resolved_resources.clone())
                .with_optional_model_dir(effective_model_dir),
            None => ProcessorContext::new(&canonical_lang)
                .with_device(device.clone())
                .with_optional_resources(resolved_resources.clone())
                .with_optional_model_dir(effective_model_dir),
        };

        // Instantiate processors in validated execution order.
        let mut built_processors = Vec::with_capacity(ordered_names.len());
        for proc_name in &ordered_names {
            let Some((cfg, factory)) = factories_by_name.get(proc_name) else {
                return Err(StanzaError::pipeline(format!(
                    "internal error: planned processor '{proc_name}' missing from resolved factories"
                )));
            };
            let proc_instance = factory.build(cfg, &context)?;
            built_processors.push(proc_instance);
        }

        Ok(Self {
            lang: canonical_lang,
            device,
            context,
            processors: built_processors,
            resources: resolved_resources,
        })
    }

    /// Returns the resolved canonical language code for this pipeline.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the effective [`DeviceSpec`] configured for this pipeline.
    pub fn device(&self) -> &DeviceSpec {
        &self.device
    }

    /// Returns the shared [`ProcessorContext`] owned by this pipeline.
    pub fn context(&self) -> &ProcessorContext {
        &self.context
    }

    /// Returns the ordered slice of loaded [`Processor`] instances.
    pub fn processors(&self) -> &[Box<dyn Processor>] {
        &self.processors
    }

    /// Returns the names of loaded processors in execution order.
    pub fn processor_names(&self) -> Vec<&str> {
        self.processors.iter().map(|p| p.name()).collect()
    }

    /// Returns `true` if a processor with `name` (case-insensitive) is loaded in this pipeline.
    pub fn has_processor(&self, name: &str) -> bool {
        let normalized = name.trim().to_ascii_lowercase();
        self.processors
            .iter()
            .any(|p| p.name().eq_ignore_ascii_case(&normalized))
    }

    /// Returns the resolved layer-3 resources if this pipeline was initialized with
    /// `use_resources = true` and a manifest entry was resolved.
    pub fn resources(&self) -> Option<&ResolvedPipelineResources> {
        self.resources.as_ref()
    }

    /// Runs all loaded processors sequentially on `input` and returns the annotated [`Document`].
    ///
    /// # Errors
    ///
    /// Propagates errors from input conversion or any processor's [`Processor::process`].
    pub fn process(&self, input: impl Into<PipelineInput>) -> Result<Document> {
        let mut doc = input.into().into_document()?;
        for processor in &self.processors {
            processor.process(&mut doc)?;
        }
        Ok(doc)
    }

    /// Runs a requested subset of loaded processors on `input` in canonical pipeline order.
    ///
    /// Automatically includes `"mwt"` when `"tokenize"` is requested and `"mwt"` is loaded,
    /// matching upstream `core.py`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if any requested processor name is empty
    /// or not loaded in this pipeline, and propagates processing errors (`E303`).
    pub fn process_with_processors(
        &self,
        input: impl Into<PipelineInput>,
        processors: &[&str],
    ) -> Result<Document> {
        let indices = self.select_processor_indices(processors)?;
        let mut doc = input.into().into_document()?;
        for idx in indices {
            self.processors[idx].process(&mut doc)?;
        }
        Ok(doc)
    }

    /// Parses CoNLL-U text using lossless default [`ConllReadOptions`] (`ignore_gapping = false`)
    /// and annotates the resulting [`Document`].
    ///
    /// When `processors` is `None`, all loaded processors except `"tokenize"` and `"mwt"` run.
    /// When `processors` is `Some(subset)`, the explicit subset runs via
    /// [`Self::process_with_processors`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Conll`] (`E102`) on malformed CoNLL-U input,
    /// [`StanzaError::Pipeline`] (`E301`) on unloaded explicit processors, or processor errors.
    pub fn process_conllu(&self, input: &str, processors: Option<&[&str]>) -> Result<Document> {
        self.process_conllu_with_options(input, &ConllReadOptions::default(), processors)
    }

    /// Parses CoNLL-U text with custom [`ConllReadOptions`] and annotates the resulting [`Document`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Conll`] (`E102`) on malformed CoNLL-U input,
    /// [`StanzaError::Pipeline`] (`E301`) on unloaded explicit processors, or processor errors.
    pub fn process_conllu_with_options(
        &self,
        input: &str,
        read_options: &ConllReadOptions,
        processors: Option<&[&str]>,
    ) -> Result<Document> {
        let mut doc = CoNLL::conll2doc_with_options(input, read_options)?;
        match processors {
            Some(subset) => self.process_with_processors(doc, subset),
            None => {
                for processor in &self.processors {
                    let name = processor.name();
                    if name.eq_ignore_ascii_case(TOKENIZE) || name.eq_ignore_ascii_case(MWT) {
                        continue;
                    }
                    processor.process(&mut doc)?;
                }
                Ok(doc)
            }
        }
    }

    /// Runs all loaded processors over a batch of inputs using [`Processor::bulk_process`].
    ///
    /// Returns `Ok(Vec::new())` immediately for empty inputs without invoking processors.
    ///
    /// # Errors
    ///
    /// Propagates errors from input conversion or any processor's [`Processor::bulk_process`].
    pub fn bulk_process<I, T>(&self, inputs: I) -> Result<Vec<Document>>
    where
        I: IntoIterator<Item = T>,
        T: Into<PipelineInput>,
    {
        let mut docs = collect_input_documents(inputs)?;
        if docs.is_empty() {
            return Ok(docs);
        }
        self.run_bulk_on_slice(&mut docs)?;
        Ok(docs)
    }

    /// Runs a requested subset of loaded processors over a batch of inputs in pipeline order.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if any requested processor is not loaded,
    /// and propagates input conversion or processing errors.
    pub fn bulk_process_with_processors<I, T>(
        &self,
        inputs: I,
        processors: &[&str],
    ) -> Result<Vec<Document>>
    where
        I: IntoIterator<Item = T>,
        T: Into<PipelineInput>,
    {
        let indices = self.select_processor_indices(processors)?;
        let mut docs = collect_input_documents(inputs)?;
        if docs.is_empty() {
            return Ok(docs);
        }
        for idx in indices {
            self.processors[idx].bulk_process(&mut docs)?;
        }
        Ok(docs)
    }

    /// Convenience alias for [`Pipeline::bulk_process`] matching upstream `Pipeline.process_many`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Pipeline::bulk_process`].
    pub fn process_many<I, T>(&self, inputs: I) -> Result<Vec<Document>>
    where
        I: IntoIterator<Item = T>,
        T: Into<PipelineInput>,
    {
        self.bulk_process(inputs)
    }

    /// Processes a batch of inputs across up to `num_threads` threads using `std::thread::scope`,
    /// sharing `&self` lock-free and preserving the original input document order.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `num_threads == 0`, or propagates the first
    /// error encountered in deterministic chunk order.
    pub fn bulk_process_parallel<I, T>(
        &self,
        inputs: I,
        num_threads: usize,
    ) -> Result<Vec<Document>>
    where
        I: IntoIterator<Item = T>,
        T: Into<PipelineInput>,
    {
        if num_threads == 0 {
            return Err(StanzaError::config("num_threads must be at least 1"));
        }

        let mut docs = collect_input_documents(inputs)?;
        if docs.is_empty() {
            return Ok(docs);
        }

        let worker_count = num_threads.min(docs.len());
        if worker_count == 1 {
            self.run_bulk_on_slice(&mut docs)?;
            return Ok(docs);
        }

        let total = docs.len();
        let base_chunk = total / worker_count;
        let remainder = total % worker_count;

        let mut chunks: Vec<Vec<Document>> = Vec::with_capacity(worker_count);
        let mut iter = docs.into_iter();
        for worker_idx in 0..worker_count {
            let size = base_chunk + usize::from(worker_idx < remainder);
            let mut chunk = Vec::with_capacity(size);
            for _ in 0..size {
                if let Some(doc) = iter.next() {
                    chunk.push(doc);
                }
            }
            chunks.push(chunk);
        }

        let results: Vec<Result<Vec<Document>>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunks.len());
            for mut chunk in chunks {
                handles.push(scope.spawn(move || {
                    self.run_bulk_on_slice(&mut chunk)?;
                    Ok(chunk)
                }));
            }

            let mut collected = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(res) => collected.push(res),
                    Err(_) => collected.push(Err(StanzaError::pipeline(
                        "worker thread terminated unexpectedly during bulk_process_parallel",
                    ))),
                }
            }
            collected
        });

        let mut merged = Vec::with_capacity(total);
        for chunk_res in results {
            merged.extend(chunk_res?);
        }
        Ok(merged)
    }

    /// Creates a lazy [`PipelineStream`] that processes `inputs` in batches of `batch_size`
    /// and assigns continuous 0-based `Sentence::index` and `# sent_id` values across the stream.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `batch_size == 0`.
    pub fn stream<I, T>(
        &self,
        inputs: I,
        batch_size: usize,
    ) -> Result<PipelineStream<'_, I::IntoIter>>
    where
        I: IntoIterator<Item = T>,
        T: Into<PipelineInput>,
    {
        if batch_size == 0 {
            return Err(StanzaError::config("stream batch_size must be at least 1"));
        }

        Ok(PipelineStream {
            pipeline: self,
            iter: inputs.into_iter(),
            batch_size,
            buffered: VecDeque::new(),
            next_sentence_index: 0,
            finished: false,
        })
    }

    fn run_bulk_on_slice(&self, docs: &mut [Document]) -> Result<()> {
        for processor in &self.processors {
            processor.bulk_process(docs)?;
        }
        Ok(())
    }

    fn select_processor_indices(&self, requested: &[&str]) -> Result<Vec<usize>> {
        let mut selected = BTreeSet::new();

        for raw in requested {
            let normalized = raw.trim().to_ascii_lowercase();
            if normalized.is_empty() {
                return Err(StanzaError::pipeline(
                    "requested processor name must not be empty",
                ));
            }
            if !self.has_processor(&normalized) {
                return Err(StanzaError::pipeline(format!(
                    "processor '{normalized}' is not loaded in pipeline for language '{}'",
                    self.lang
                )));
            }
            selected.insert(normalized);
        }

        if selected.contains(TOKENIZE) && self.has_processor(MWT) {
            selected.insert(MWT.to_string());
        }

        let mut indices = Vec::with_capacity(selected.len());
        for (idx, processor) in self.processors.iter().enumerate() {
            let proc_name = processor.name().to_ascii_lowercase();
            if selected.contains(&proc_name) {
                indices.push(idx);
            }
        }
        Ok(indices)
    }
}

/// Lazy batch-buffered streaming iterator returned by [`Pipeline::stream`].
///
/// Processes upstream inputs in chunks of `batch_size` via [`Pipeline::bulk_process`] and
/// continuously reindexes `Sentence::index` and `# sent_id` starting from `0` across all
/// yielded [`Document`]s.
pub struct PipelineStream<'a, I> {
    pipeline: &'a Pipeline,
    iter: I,
    batch_size: usize,
    buffered: VecDeque<Document>,
    next_sentence_index: usize,
    finished: bool,
}

impl<I> fmt::Debug for PipelineStream<'_, I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineStream")
            .field("lang", &self.pipeline.lang())
            .field("batch_size", &self.batch_size)
            .field("buffered_len", &self.buffered.len())
            .field("next_sentence_index", &self.next_sentence_index)
            .field("finished", &self.finished)
            .finish()
    }
}

impl<I, T> Iterator for PipelineStream<'_, I>
where
    I: Iterator<Item = T>,
    T: Into<PipelineInput>,
{
    type Item = Result<Document>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(doc) = self.buffered.pop_front() {
            return Some(Ok(doc));
        }
        if self.finished {
            return None;
        }

        let mut batch = Vec::with_capacity(self.batch_size);
        for _ in 0..self.batch_size {
            let Some(item) = self.iter.next() else {
                break;
            };
            match item.into().into_document() {
                Ok(doc) => batch.push(doc),
                Err(err) => {
                    self.finished = true;
                    return Some(Err(err));
                }
            }
        }

        if batch.is_empty() {
            self.finished = true;
            return None;
        }

        if let Err(err) = self.pipeline.run_bulk_on_slice(&mut batch) {
            self.finished = true;
            return Some(Err(err));
        }

        for doc in &mut batch {
            let doc_start = self.next_sentence_index;
            for sentence in doc.sentences_mut() {
                sentence.set_index(Some(self.next_sentence_index));
                self.next_sentence_index += 1;
            }
            doc.reindex_sentences(doc_start);
        }

        self.buffered.extend(batch);
        self.buffered.pop_front().map(Ok)
    }
}

fn validate_pipeline_lang(raw: &str) -> Result<String> {
    normalize_lang_code(raw).map_err(|_| {
        StanzaError::config(format!(
            "invalid pipeline language identifier '{raw}': must be non-empty without whitespace or control characters"
        ))
    })
}

fn collect_input_documents<I, T>(inputs: I) -> Result<Vec<Document>>
where
    I: IntoIterator<Item = T>,
    T: Into<PipelineInput>,
{
    let mut docs = Vec::new();
    for item in inputs {
        docs.push(item.into().into_document()?);
    }
    Ok(docs)
}

fn collect_spec_processor_names(spec: &ProcessorSpec, out: &mut BTreeSet<String>) {
    match spec {
        ProcessorSpec::Default => {}
        ProcessorSpec::List(list) => {
            for item in list {
                let normalized = item.trim().to_ascii_lowercase();
                if !normalized.is_empty() {
                    out.insert(normalized);
                }
            }
        }
        ProcessorSpec::Overrides(map) => {
            for key in map.keys() {
                let normalized = key.trim().to_ascii_lowercase();
                if !normalized.is_empty() {
                    out.insert(normalized);
                }
            }
        }
        _ => {}
    }
}

fn resolve_effective_tokenize_pretokenized(
    explicit_flag: bool,
    split_flat: &BTreeMap<String, BTreeMap<String, ConfigValue>>,
    direct_options: &BTreeMap<String, BTreeMap<String, ConfigValue>>,
) -> Result<bool> {
    let flat_flag = read_optional_bool_option(split_flat, TOKENIZE, "pretokenized")?;
    let direct_flag = read_optional_bool_option(direct_options, TOKENIZE, "pretokenized")?;
    if explicit_flag {
        return Ok(true);
    }
    if let Some(flag) = direct_flag {
        return Ok(flag);
    }
    if let Some(flag) = flat_flag {
        return Ok(flag);
    }
    Ok(false)
}

fn read_optional_bool_option(
    map: &BTreeMap<String, BTreeMap<String, ConfigValue>>,
    processor: &str,
    key: &str,
) -> Result<Option<bool>> {
    match map.get(processor).and_then(|opts| opts.get(key)) {
        None => Ok(None),
        Some(ConfigValue::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(StanzaError::config(format!(
            "option '{key}' for processor '{processor}' expected bool, got {}",
            other.type_name()
        ))),
    }
}

fn build_resource_request(
    options: &PipelineOptions,
    lang: &str,
    tokenize_pretokenized: bool,
) -> Result<ResourceRequest> {
    let (package, processors) = if tokenize_pretokenized {
        apply_pretokenized_to_specs(&options.package, &options.processors)?
    } else {
        (options.package.clone(), options.processors.clone())
    };

    let mut request = ResourceRequest::new(lang)
        .with_package(package)
        .with_processors(processors)
        .with_download_method(options.download_method)
        .with_maybe_add_mwt(!tokenize_pretokenized)
        .with_allow_pretrain(false)
        .with_prefer_default_zip(false);

    for (proc_name, variants) in options.registry.non_download_variants() {
        for variant in variants {
            request = request.with_external_variant(&proc_name, variant);
        }
    }

    Ok(request)
}

fn apply_pretokenized_to_specs(
    package: &PackageSpec,
    processors: &ProcessorSpec,
) -> Result<(PackageSpec, ProcessorSpec)> {
    match processors {
        ProcessorSpec::Default => match package {
            PackageSpec::Default | PackageSpec::Single(_) => {
                let mut overrides = BTreeMap::new();
                overrides.insert(TOKENIZE.to_string(), vec![PRETOKENIZED_VARIANT.to_string()]);
                Ok((package.clone(), ProcessorSpec::Overrides(overrides)))
            }
            PackageSpec::None | PackageSpec::PerProcessor(_) => {
                Ok((package.clone(), processors.clone()))
            }
            _ => Ok((package.clone(), processors.clone())),
        },
        ProcessorSpec::List(list) => {
            let has_tokenize = list
                .iter()
                .any(|item| item.trim().eq_ignore_ascii_case(TOKENIZE));
            if !has_tokenize {
                return Ok((package.clone(), processors.clone()));
            }

            let per_proc_map = match package {
                PackageSpec::PerProcessor(map) => Some(map),
                _ => None,
            };
            let single_pkg = match package {
                PackageSpec::Single(pkg) => Some(pkg.as_str()),
                _ => None,
            };

            let mut overrides = BTreeMap::new();
            for item in list {
                let proc_name = item.trim().to_ascii_lowercase();
                if proc_name.is_empty() {
                    return Err(StanzaError::config("processor name must not be empty"));
                }
                if proc_name == TOKENIZE {
                    overrides.insert(proc_name, vec![PRETOKENIZED_VARIANT.to_string()]);
                } else {
                    let pkg = if let Some(map) = per_proc_map {
                        map.get(&proc_name)
                            .cloned()
                            .unwrap_or_else(|| "default".to_string())
                    } else if let Some(single) = single_pkg {
                        single.to_string()
                    } else {
                        "default".to_string()
                    };
                    overrides.insert(proc_name, vec![pkg]);
                }
            }
            Ok((PackageSpec::None, ProcessorSpec::Overrides(overrides)))
        }
        ProcessorSpec::Overrides(map) => {
            let mut updated = map.clone();
            let existing_tok_key = updated
                .keys()
                .find(|k| k.trim().eq_ignore_ascii_case(TOKENIZE))
                .cloned();
            if let Some(key) = existing_tok_key {
                updated.insert(key, vec![PRETOKENIZED_VARIANT.to_string()]);
            } else if matches!(package, PackageSpec::Default | PackageSpec::Single(_)) {
                updated.insert(TOKENIZE.to_string(), vec![PRETOKENIZED_VARIANT.to_string()]);
            }
            Ok((package.clone(), ProcessorSpec::Overrides(updated)))
        }
        _ => Ok((package.clone(), processors.clone())),
    }
}

fn is_unknown_language_in_manifest(
    err: &StanzaError,
    res_cfg: &ResourceConfig,
    lang: &str,
) -> bool {
    if err.code() != "E201" {
        return false;
    }
    let cache = ResourceCache::new(res_cfg.model_dir());
    let manifest_path = cache.resources_json_path();
    let Ok(manifest) = ResourceManifest::load_file(&manifest_path) else {
        return false;
    };
    matches!(
        manifest.resolve_lang(lang),
        Err(resolve_err) if resolve_err.code() == "E201"
    )
}

fn build_offline_processor_configs(
    processors: &ProcessorSpec,
    tokenize_pretokenized: bool,
) -> Result<Vec<ProcessorConfig>> {
    match processors {
        ProcessorSpec::Default => Err(StanzaError::config(
            "explicit ProcessorSpec::List or ProcessorSpec::Overrides is required when use_resources is false",
        )),
        ProcessorSpec::List(list) => {
            if list.is_empty() {
                return Err(StanzaError::config("processor list must not be empty"));
            }
            let mut configs = Vec::with_capacity(list.len());
            for raw_proc in list {
                let proc_name = normalize_offline_token("processor", raw_proc)?;
                let mut cfg = ProcessorConfig::new(&proc_name);
                if proc_name == TOKENIZE && tokenize_pretokenized {
                    cfg = cfg.with_variant(PRETOKENIZED_VARIANT);
                }
                configs.push(cfg);
            }
            Ok(configs)
        }
        ProcessorSpec::Overrides(map) => {
            if map.is_empty() {
                return Err(StanzaError::config(
                    "processor overrides map must not be empty",
                ));
            }
            let mut configs = Vec::with_capacity(map.len());
            for (raw_proc, raw_pkgs) in map {
                let proc_name = normalize_offline_token("processor", raw_proc)?;
                if raw_pkgs.is_empty() {
                    return Err(StanzaError::config(format!(
                        "processor override for '{proc_name}' must contain at least one package or variant"
                    )));
                }
                let mut normalized_pkgs = Vec::with_capacity(raw_pkgs.len());
                for raw_pkg in raw_pkgs {
                    normalized_pkgs.push(normalize_offline_token("package", raw_pkg)?);
                }

                let mut cfg =
                    ProcessorConfig::new(&proc_name).with_packages(normalized_pkgs.clone());
                if proc_name == TOKENIZE && tokenize_pretokenized {
                    cfg = cfg.with_variant(PRETOKENIZED_VARIANT);
                } else if normalized_pkgs.len() == 1 && normalized_pkgs[0] != "default" {
                    cfg = cfg.with_variant(normalized_pkgs[0].clone());
                }
                configs.push(cfg);
            }
            Ok(configs)
        }
        _ => Err(StanzaError::config("unsupported ProcessorSpec variant")),
    }
}

fn normalize_offline_token(label: &str, raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.chars().any(char::is_whitespace)
        || trimmed.chars().any(char::is_control)
    {
        return Err(StanzaError::config(format!(
            "invalid {label} identifier '{raw}'"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::builtin::{IdentityLemmatizer, PretokenizedTokenizer};
    use crate::requirements::Requirement;
    use stanza_resf_infra::constants::ProcessorName;
    use stanza_resf_resources::{TransferRequest, TransferResponse, md5_bytes};

    fn assert_send<T: Send>() {}
    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn core_types_satisfy_send_and_sync() {
        assert_send_sync::<PipelineOptions>();
        assert_send_sync::<PipelineInput>();
        assert_send_sync::<Pipeline>();
        assert_send::<PipelineStream<'_, std::vec::IntoIter<String>>>();
    }

    struct InspectConfigProcessor {
        name: String,
        requires: Vec<Requirement>,
        provides: Vec<Requirement>,
        captured_tag: String,
        fail_on_text: Option<String>,
    }

    impl Processor for InspectConfigProcessor {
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
            if let Some(trigger) = &self.fail_on_text
                && doc.text() == Some(trigger.as_str())
            {
                return Err(StanzaError::processor(&self.name, "triggered test error"));
            }
            for sentence in doc.sentences_mut() {
                for word in sentence.words_mut() {
                    word.set_xpos(Some(self.captured_tag.clone()));
                }
            }
            Ok(())
        }
    }

    struct InspectConfigFactory {
        name: &'static str,
        req: Vec<&'static str>,
        needs_download: bool,
        fail_on_text: Option<&'static str>,
    }

    impl ProcessorFactory for InspectConfigFactory {
        fn name(&self) -> &str {
            self.name
        }

        fn requires_model_download(&self) -> bool {
            self.needs_download
        }

        fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            if config.get_bool("pretagged")?.unwrap_or(false) {
                return Ok(Vec::new());
            }
            self.req.iter().map(|r| Requirement::new(*r)).collect()
        }

        fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            Ok(vec![Requirement::new(self.name)?])
        }

        fn build(
            &self,
            config: &ProcessorConfig,
            _ctx: &ProcessorContext,
        ) -> Result<Box<dyn Processor>> {
            let lang = config.get_str("lang")?.unwrap_or("unset");
            let mode = config.get_str("mode")?.unwrap_or("unset");
            let tag = config.get_str("tag")?.unwrap_or("default");
            let pretagged = config.get_bool("pretagged")?.unwrap_or(false);
            let captured_tag = format!("lang={lang}|mode={mode}|tag={tag}|pretagged={pretagged}");
            Ok(Box::new(InspectConfigProcessor {
                name: self.name.to_string(),
                requires: self.requires(config)?,
                provides: self.provides(config)?,
                captured_tag,
                fail_on_text: self.fail_on_text.map(ToOwned::to_owned),
            }))
        }
    }

    struct MockMwtProcessor {
        requires: Vec<Requirement>,
        provides: Vec<Requirement>,
    }

    impl Processor for MockMwtProcessor {
        fn name(&self) -> &str {
            MWT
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
                    word.misc_set("MwtRan", "Yes");
                }
            }
            Ok(())
        }
    }

    struct MockMwtFactory;

    impl ProcessorFactory for MockMwtFactory {
        fn name(&self) -> &str {
            MWT
        }

        fn requires_model_download(&self) -> bool {
            false
        }

        fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            Ok(vec![Requirement::from(ProcessorName::Tokenize)])
        }

        fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            Ok(vec![Requirement::from(ProcessorName::Mwt)])
        }

        fn build(
            &self,
            config: &ProcessorConfig,
            _ctx: &ProcessorContext,
        ) -> Result<Box<dyn Processor>> {
            Ok(Box::new(MockMwtProcessor {
                requires: self.requires(config)?,
                provides: self.provides(config)?,
            }))
        }
    }

    struct MemoryTransport {
        files: BTreeMap<String, Vec<u8>>,
        requests: AtomicUsize,
    }

    impl MemoryTransport {
        fn new(files: BTreeMap<String, Vec<u8>>) -> Self {
            Self {
                files,
                requests: AtomicUsize::new(0),
            }
        }

        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl ResourceTransport for MemoryTransport {
        fn fetch_to_writer(
            &self,
            request: &TransferRequest,
            writer: &mut dyn Write,
        ) -> Result<TransferResponse> {
            self.requests.fetch_add(1, Ordering::SeqCst);
            let Some(bytes) = self.files.get(request.url()) else {
                return Err(StanzaError::network(
                    Some(404),
                    format!("mock 404 for {}", request.url()),
                ));
            };
            writer
                .write_all(bytes)
                .map_err(|e| StanzaError::io("write mock transport response", None, e))?;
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
            "stanza_pipeline_core_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn five_stage_option_merge_and_device_precedence() {
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(InspectConfigFactory {
            name: "pos",
            req: vec!["tokenize"],
            needs_download: false,
            fail_on_text: None,
        })
        .unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
        overrides.insert("pos".to_string(), vec!["default".to_string()]);

        // Direct option overrides flat option; pipeline-level lang & mode override direct option.
        let opts = PipelineOptions::new("EN")
            .with_use_resources(false)
            .with_processors(ProcessorSpec::from_multi_overrides(overrides))
            .with_registry(reg)
            .with_use_gpu(false)
            .with_pretagged(true)
            .with_flat_option("pos_tag", "from_flat")
            .with_flat_option("pos_mode", "train_flat")
            .with_processor_option("pos", "tag", "from_direct")
            .with_processor_option("pos", "lang", "override_attempt")
            .with_processor_option("pos", "mode", "train_direct");

        let pipeline = Pipeline::with_options(opts).unwrap();
        assert_eq!(pipeline.lang(), "en");
        assert_eq!(pipeline.device(), &DeviceSpec::Cpu);
        assert_eq!(pipeline.processor_names(), vec!["tokenize", "pos"]);
        assert!(pipeline.has_processor("POS"));
        assert!(!pipeline.has_processor("ner"));
        assert!(pipeline.resources().is_none());

        let doc = pipeline.process("Hello world").unwrap();
        let xpos: Vec<Option<&str>> = doc.iter_words().map(|w| w.xpos()).collect();
        assert_eq!(
            xpos,
            vec![
                Some("lang=en|mode=predict|tag=from_direct|pretagged=true"),
                Some("lang=en|mode=predict|tag=from_direct|pretagged=true"),
            ]
        );

        // Device precedence: explicit device overrides use_gpu(false); use_gpu(true) -> Auto.
        assert_eq!(
            PipelineOptions::new("en")
                .with_use_gpu(true)
                .resolved_device(),
            DeviceSpec::Auto
        );
        assert_eq!(
            PipelineOptions::new("en")
                .with_use_gpu(false)
                .with_device(DeviceSpec::Gpu(1))
                .resolved_device(),
            DeviceSpec::Gpu(1)
        );
    }

    #[test]
    fn offline_mode_validation_and_unknown_flat_option_e005() {
        // use_resources = false with ProcessorSpec::Default -> E005
        let err = Pipeline::with_options(PipelineOptions::new("en").with_use_resources(false))
            .unwrap_err();
        assert_eq!(err.code(), "E005");

        // Unknown flat prefix -> E005
        let err = Pipeline::with_options(
            PipelineOptions::new("en")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::List(vec!["tokenize".to_string()]))
                .with_tokenize_pretokenized(true)
                .with_flat_option("totally_unknown_flag", true),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E005");

        // Unregistered processor factory -> E301
        let err = Pipeline::with_options(
            PipelineOptions::new("en")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::List(vec!["pos".to_string()])),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E301");

        // Missing prerequisite without pretagged -> E302
        let mut overrides = BTreeMap::new();
        overrides.insert("lemma".to_string(), vec!["identity".to_string()]);
        let err = Pipeline::with_options(
            PipelineOptions::new("en")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::from_multi_overrides(overrides)),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E302");
    }

    #[test]
    fn mock_transport_initialization_pretokenized_skip_and_unknown_lang_fallback() {
        let model_dir = unique_temp_dir("mock_transport");
        let pos_bytes = b"fake-pos-model-bytes".to_vec();
        let pos_md5 = md5_bytes(&pos_bytes);

        let manifest_json = format!(
            r#"{{
                "url": "https://models.example/{{lang}}/{{filename}}",
                "en": {{
                    "lang_name": "English",
                    "packages": {{
                        "default": {{
                            "tokenize": "ewt",
                            "pos": "ewt",
                            "lemma": "identity"
                        }}
                    }},
                    "tokenize": {{
                        "ewt": {{ "md5": "0123456789abcdef0123456789abcdef" }}
                    }},
                    "pos": {{
                        "ewt": {{ "md5": "{pos_md5}" }}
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
            "https://models.example/en/pos/ewt.pt".to_string(),
            pos_bytes,
        );
        // Intentionally omit tokenize/ewt.pt to prove tokenize_pretokenized skips downloading it!
        let transport = MemoryTransport::new(files);

        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(InspectConfigFactory {
            name: "pos",
            req: vec!["tokenize"],
            needs_download: true,
            fail_on_text: None,
        })
        .unwrap();

        let shared_ctx = ProcessorContext::new("shared");
        shared_ctx
            .insert_extension(Arc::new("foundation-marker".to_string()))
            .unwrap();

        let res_cfg =
            ResourceConfig::new(&model_dir).with_resources_url("https://manifest.example");

        let opts = PipelineOptions::new("en")
            .with_resource_config(res_cfg.clone())
            .with_download_method(DownloadMethod::DownloadResources)
            .with_tokenize_pretokenized(true)
            .with_registry(reg.clone())
            .with_shared_context(shared_ctx.clone());

        let pipeline = Pipeline::with_options_and_transport(opts, &transport).unwrap();
        assert_eq!(pipeline.lang(), "en");
        assert_eq!(pipeline.processor_names(), vec!["tokenize", "pos", "lemma"]);
        assert!(pipeline.resources().is_some());
        assert_eq!(transport.request_count(), 2); // resources.json + pos/ewt.pt only
        assert_eq!(
            pipeline
                .context()
                .get_extension::<String>()
                .unwrap()
                .as_deref()
                .map(String::as_str),
            Some("foundation-marker")
        );

        let doc = pipeline.process("Rust Stanza").unwrap();
        assert_eq!(doc.num_words(), 2);
        assert_eq!(
            doc.sentences()[0].words().next().unwrap().lemma(),
            Some("Rust")
        );

        // allow_unknown_language = true with explicit processors falls back offline.
        let mut fallback_overrides = BTreeMap::new();
        fallback_overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
        fallback_overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

        let fallback_opts = PipelineOptions::new("zz")
            .with_resource_config(res_cfg.clone())
            .with_download_method(DownloadMethod::ReuseResources)
            .with_allow_unknown_language(true)
            .with_processors(ProcessorSpec::from_multi_overrides(fallback_overrides))
            .with_registry(reg);

        let fallback_pipe =
            Pipeline::with_options_and_transport(fallback_opts, &transport).unwrap();
        assert_eq!(fallback_pipe.lang(), "zz");
        assert!(fallback_pipe.resources().is_none());
        let fallback_doc = fallback_pipe.process("hello zz").unwrap();
        assert_eq!(fallback_doc.num_words(), 2);

        // allow_unknown_language = true with ProcessorSpec::Default still fails with E201.
        let default_unknown = Pipeline::with_options_and_transport(
            PipelineOptions::new("zz")
                .with_resource_config(res_cfg)
                .with_download_method(DownloadMethod::ReuseResources)
                .with_allow_unknown_language(true),
            &transport,
        )
        .unwrap_err();
        assert_eq!(default_unknown.code(), "E201");

        let _ = std::fs::remove_dir_all(&model_dir);
    }

    #[test]
    fn partial_execution_auto_includes_mwt_and_rejects_unloaded_with_e301() {
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(MockMwtFactory).unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
        overrides.insert("mwt".to_string(), vec!["default".to_string()]);
        overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

        let pipeline = Pipeline::with_options(
            PipelineOptions::new("fr")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::from_multi_overrides(overrides))
                .with_registry(reg),
        )
        .unwrap();
        assert_eq!(pipeline.processor_names(), vec!["tokenize", "mwt", "lemma"]);

        // Requesting only "tokenize" must auto-include "mwt" and skip "lemma".
        let partial = pipeline
            .process_with_processors("du pain", &["tokenize"])
            .unwrap();
        let first_word = partial.sentences()[0].words().next().unwrap();
        assert_eq!(first_word.misc_get("MwtRan"), Some("Yes"));
        assert_eq!(first_word.lemma(), None);

        // Requesting an unloaded processor returns E301.
        let err = pipeline
            .process_with_processors("du pain", &["tokenize", "depparse"])
            .unwrap_err();
        assert_eq!(err.code(), "E301");
    }

    #[test]
    fn process_conllu_skips_tokenize_and_mwt_preserves_empty_nodes_and_propagates_e102() {
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(MockMwtFactory).unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
        overrides.insert("mwt".to_string(), vec!["default".to_string()]);
        overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

        let pipeline = Pipeline::with_options(
            PipelineOptions::new("en")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::from_multi_overrides(overrides))
                .with_registry(reg),
        )
        .unwrap();

        let conllu = concat!(
            "# sent_id = 1\n",
            "1\tDogs\t_\tNOUN\t_\t_\t0\troot\t_\t_\n",
            "1.1\trun\t_\tVERB\t_\t_\t_\t_\t_\t_\n\n"
        );

        // Default process_conllu preserves empty nodes (ignore_gapping = false) and skips tokenize/mwt.
        let doc = pipeline.process_conllu(conllu, None).unwrap();
        assert_eq!(doc.sentences()[0].empty_words().len(), 1);
        let first_word = doc.sentences()[0].words().next().unwrap();
        assert_eq!(first_word.lemma(), Some("Dogs"));
        assert_eq!(first_word.misc_get("MwtRan"), None);

        // process_conllu_with_options allows opting into ignore_gapping = true.
        let stripped = pipeline
            .process_conllu_with_options(
                conllu,
                &ConllReadOptions::new().with_ignore_gapping(true),
                None,
            )
            .unwrap();
        assert!(stripped.sentences()[0].empty_words().is_empty());

        // Malformed CoNLL-U propagates E102.
        let err = pipeline
            .process_conllu("1\ttoo_few_columns\n\n", None)
            .unwrap_err();
        assert_eq!(err.code(), "E102");
    }

    #[test]
    fn direct_assembly_from_processors_and_unchecked() {
        let valid = Pipeline::from_processors(
            "en",
            vec![
                Box::new(PretokenizedTokenizer::new()),
                Box::new(IdentityLemmatizer::new()),
            ],
        )
        .unwrap();
        let doc = valid
            .process(vec![vec!["Alpha".to_string(), "Beta".to_string()]])
            .unwrap();
        let lemmas: Vec<Option<&str>> = doc.iter_words().map(|w| w.lemma()).collect();
        assert_eq!(lemmas, vec![Some("Alpha"), Some("Beta")]);

        // Unmet requirement fails with E302.
        let err =
            Pipeline::from_processors("en", vec![Box::new(IdentityLemmatizer::new())]).unwrap_err();
        assert_eq!(err.code(), "E302");

        // Unchecked skips validation cleanly.
        let unchecked =
            Pipeline::from_processors_unchecked("en", vec![Box::new(IdentityLemmatizer::new())]);
        assert_eq!(unchecked.processor_names(), vec!["lemma"]);
    }

    #[test]
    fn bulk_parallel_and_stream_preserve_order_reindex_sentences_and_propagate_errors() {
        let mut reg = ProcessorRegistry::with_builtins();
        reg.register(InspectConfigFactory {
            name: "pos",
            req: vec!["tokenize"],
            needs_download: false,
            fail_on_text: Some("BOOM"),
        })
        .unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
        overrides.insert("pos".to_string(), vec!["default".to_string()]);
        overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

        let pipeline = Pipeline::with_options(
            PipelineOptions::new("en")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::from_multi_overrides(overrides))
                .with_registry(reg),
        )
        .unwrap();

        // Empty batch returns Ok(empty)
        assert!(
            pipeline
                .bulk_process(Vec::<String>::new())
                .unwrap()
                .is_empty()
        );
        assert!(
            pipeline
                .bulk_process_parallel(Vec::<String>::new(), 4)
                .unwrap()
                .is_empty()
        );

        // Zero threads -> E005
        assert_eq!(
            pipeline
                .bulk_process_parallel(["hello"], 0)
                .unwrap_err()
                .code(),
            "E005"
        );

        // Zero batch_size -> E005
        assert_eq!(pipeline.stream(["hello"], 0).unwrap_err().code(), "E005");

        let inputs: Vec<String> = (0..12)
            .map(|i| format!("doc{i} first\ndoc{i} second"))
            .collect();

        let seq = pipeline.process_many(inputs.clone()).unwrap();
        let par = pipeline.bulk_process_parallel(inputs.clone(), 4).unwrap();
        assert_eq!(seq.len(), 12);
        assert_eq!(par.len(), 12);
        for i in 0..12 {
            assert_eq!(par[i].text(), Some(inputs[i].as_str()));
            assert_eq!(par[i].num_words(), 4);
            assert_eq!(par[i].to_dict(), seq[i].to_dict());
        }

        // Parallel error propagation returns E303.
        let err = pipeline
            .bulk_process_parallel(["ok one", "ok two", "BOOM", "ok four"], 3)
            .unwrap_err();
        assert_eq!(err.code(), "E303");

        // Stream batches documents and continuously reindexes Sentence::index and # sent_id.
        let streamed: Vec<Document> = pipeline
            .stream(inputs.into_iter().take(5), 2)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(streamed.len(), 5);

        let all_indices: Vec<(Option<usize>, Option<&str>)> = streamed
            .iter()
            .flat_map(|doc| {
                doc.sentences()
                    .iter()
                    .map(|sent| (sent.index(), sent.sent_id()))
            })
            .collect();
        let expected: Vec<(Option<usize>, Option<&str>)> = vec![
            (Some(0), Some("0")),
            (Some(1), Some("1")),
            (Some(2), Some("2")),
            (Some(3), Some("3")),
            (Some(4), Some("4")),
            (Some(5), Some("5")),
            (Some(6), Some("6")),
            (Some(7), Some("7")),
            (Some(8), Some("8")),
            (Some(9), Some("9")),
        ];
        assert_eq!(all_indices, expected);
    }
}
