//! Strongly typed processor configuration and `<processor>_<option>` splitting helpers.

// DD:DQ-80 — Defines ConfigValue and ProcessorConfig without third-party concrete types.
// DD:DQ-81 — Converts ResolvedPipelineResources and splits flat <processor>_<option> maps.
// DD:DQ-76 — Ensures Send + Sync deterministic configuration containers via BTreeMap.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::error::{Result, StanzaError};
use stanza_resf_resources::resolver::{IDENTITY_LEMMA_PACKAGE, ResolvedProcessor};

/// Strongly typed configuration value avoiding exposure of third-party dynamic value types.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ConfigValue {
    /// Boolean flag value.
    Bool(bool),
    /// Signed 64-bit integer value.
    Int(i64),
    /// 64-bit floating-point value.
    Float(f64),
    /// UTF-8 string value.
    String(String),
    /// Filesystem path value.
    Path(PathBuf),
    /// Ordered list of nested configuration values.
    List(Vec<ConfigValue>),
    /// Deterministic key-value map of nested configuration values.
    Map(BTreeMap<String, ConfigValue>),
}

impl ConfigValue {
    /// Returns a human-readable type label for configuration diagnostics.
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::String(_) => "string",
            Self::Path(_) => "path",
            Self::List(_) => "list",
            Self::Map(_) => "map",
        }
    }
}

impl From<bool> for ConfigValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for ConfigValue {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for ConfigValue {
    fn from(value: i32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl From<u32> for ConfigValue {
    fn from(value: u32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl TryFrom<usize> for ConfigValue {
    type Error = StanzaError;

    fn try_from(value: usize) -> Result<Self> {
        let converted = i64::try_from(value).map_err(|_| {
            StanzaError::config(format!(
                "usize configuration value {value} exceeds i64::MAX"
            ))
        })?;
        Ok(Self::Int(converted))
    }
}

impl From<f64> for ConfigValue {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<String> for ConfigValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for ConfigValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

impl From<PathBuf> for ConfigValue {
    fn from(value: PathBuf) -> Self {
        Self::Path(value)
    }
}

impl From<&Path> for ConfigValue {
    fn from(value: &Path) -> Self {
        Self::Path(value.to_path_buf())
    }
}

impl From<Vec<ConfigValue>> for ConfigValue {
    fn from(value: Vec<ConfigValue>) -> Self {
        Self::List(value)
    }
}

impl From<BTreeMap<String, ConfigValue>> for ConfigValue {
    fn from(value: BTreeMap<String, ConfigValue>) -> Self {
        Self::Map(value)
    }
}

/// Strongly typed per-processor configuration passed to [`crate::ProcessorFactory`] implementations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProcessorConfig {
    processor: String,
    variant: Option<String>,
    packages: Vec<String>,
    model_paths: Vec<PathBuf>,
    dependencies: BTreeMap<String, PathBuf>,
    options: BTreeMap<String, ConfigValue>,
}

impl ProcessorConfig {
    /// Creates an empty [`ProcessorConfig`] for the given processor name.
    pub fn new(processor: impl Into<String>) -> Self {
        Self {
            processor: processor.into().trim().to_ascii_lowercase(),
            variant: None,
            packages: Vec::new(),
            model_paths: Vec::new(),
            dependencies: BTreeMap::new(),
            options: BTreeMap::new(),
        }
    }

    /// Constructs a [`ProcessorConfig`] from a layer-3 [`ResolvedProcessor`] entry.
    ///
    /// Sets `variant` automatically to `Some("identity")` for identity lemmatizers and to
    /// the single package name for external variants. Auxiliary dependencies are keyed by
    /// their category name (for example `"pretrain"`), disambiguating multiple entries in the
    /// same category as `"<category>/<package>"`.
    pub fn from_resolved(resolved: &ResolvedProcessor) -> Self {
        let variant = if resolved.is_identity() {
            Some(IDENTITY_LEMMA_PACKAGE.to_string())
        } else if resolved.is_external_variant() && resolved.packages().len() == 1 {
            Some(resolved.packages()[0].clone())
        } else {
            None
        };

        let model_paths = resolved
            .models()
            .iter()
            .map(|model| model.local_path().to_path_buf())
            .collect();

        let mut category_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for dep in resolved.dependencies() {
            *category_counts.entry(dep.processor()).or_insert(0) += 1;
        }

        let mut dependencies = BTreeMap::new();
        for dep in resolved.dependencies() {
            let count = category_counts.get(dep.processor()).copied().unwrap_or(0);
            let key = if count > 1 {
                format!("{}/{}", dep.processor(), dep.package())
            } else {
                dep.processor().to_string()
            };
            dependencies.insert(key, dep.local_path().to_path_buf());
        }

        Self {
            processor: resolved.processor().to_string(),
            variant,
            packages: resolved.packages().to_vec(),
            model_paths,
            dependencies,
            options: BTreeMap::new(),
        }
    }

    /// Sets the processor variant name (for example `"pretokenized"` or `"identity"`).
    pub fn with_variant(mut self, variant: impl Into<String>) -> Self {
        self.variant = Some(variant.into().trim().to_ascii_lowercase());
        self
    }

    /// Sets or clears the optional processor variant name.
    pub fn with_optional_variant(mut self, variant: Option<String>) -> Self {
        self.variant = variant.map(|v| v.trim().to_ascii_lowercase());
        self
    }

    /// Replaces the resolved package list for this processor.
    pub fn with_packages<I, S>(mut self, packages: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.packages = packages.into_iter().map(Into::into).collect();
        self
    }

    /// Appends a single model artifact path to this configuration.
    pub fn with_model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.model_paths.push(path.into());
        self
    }

    /// Replaces the list of model artifact paths for this processor.
    pub fn with_model_paths<I, P>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.model_paths = paths.into_iter().map(Into::into).collect();
        self
    }

    /// Inserts or updates a named auxiliary dependency path (such as `"pretrain"` or `"forward_charlm"`).
    pub fn with_dependency(mut self, name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        self.dependencies.insert(name.into(), path.into());
        self
    }

    /// Inserts or updates a single processor option key-value pair.
    pub fn with_option(mut self, key: impl Into<String>, value: impl Into<ConfigValue>) -> Self {
        self.options.insert(key.into(), value.into());
        self
    }

    /// Inserts or updates multiple processor options in deterministic order.
    pub fn with_options<I>(mut self, options: I) -> Self
    where
        I: IntoIterator<Item = (String, ConfigValue)>,
    {
        for (key, value) in options {
            self.options.insert(key, value);
        }
        self
    }

    /// Returns the canonical processor name.
    pub fn processor(&self) -> &str {
        &self.processor
    }

    /// Returns the selected processor variant, if any.
    pub fn variant(&self) -> Option<&str> {
        self.variant.as_deref()
    }

    /// Returns the resolved package names for this processor.
    pub fn packages(&self) -> &[String] {
        &self.packages
    }

    /// Returns the local model paths associated with this processor.
    pub fn model_paths(&self) -> &[PathBuf] {
        &self.model_paths
    }

    /// Returns the auxiliary dependency path map for this processor.
    pub fn dependencies(&self) -> &BTreeMap<String, PathBuf> {
        &self.dependencies
    }

    /// Looks up a single auxiliary dependency path by key.
    pub fn dependency(&self, name: &str) -> Option<&Path> {
        self.dependencies.get(name).map(PathBuf::as_path)
    }

    /// Returns all processor-specific options.
    pub fn options(&self) -> &BTreeMap<String, ConfigValue> {
        &self.options
    }

    /// Returns the raw [`ConfigValue`] for `key`, if present.
    pub fn get_raw(&self, key: &str) -> Option<&ConfigValue> {
        self.options.get(key)
    }

    /// Returns `true` if `key` is present in this processor's option map.
    pub fn contains_option(&self, key: &str) -> bool {
        self.options.contains_key(key)
    }

    /// Retrieves a boolean option value.
    ///
    /// Returns `Ok(None)` when `key` is absent and [`StanzaError::Config`] (`E005`) if the
    /// stored value is not [`ConfigValue::Bool`].
    pub fn get_bool(&self, key: &str) -> Result<Option<bool>> {
        match self.options.get(key) {
            None => Ok(None),
            Some(ConfigValue::Bool(value)) => Ok(Some(*value)),
            Some(other) => Err(self.type_mismatch(key, "bool", other)),
        }
    }

    /// Retrieves a signed 64-bit integer option value.
    ///
    /// Returns `Ok(None)` when `key` is absent and [`StanzaError::Config`] (`E005`) if the
    /// stored value is not [`ConfigValue::Int`].
    pub fn get_i64(&self, key: &str) -> Result<Option<i64>> {
        match self.options.get(key) {
            None => Ok(None),
            Some(ConfigValue::Int(value)) => Ok(Some(*value)),
            Some(other) => Err(self.type_mismatch(key, "int", other)),
        }
    }

    /// Retrieves an unsigned `usize` option value from [`ConfigValue::Int`].
    ///
    /// Returns `Ok(None)` when `key` is absent and [`StanzaError::Config`] (`E005`) on type
    /// mismatch or negative/out-of-range integers.
    pub fn get_usize(&self, key: &str) -> Result<Option<usize>> {
        match self.options.get(key) {
            None => Ok(None),
            Some(ConfigValue::Int(value)) => usize::try_from(*value).map(Some).map_err(|_| {
                StanzaError::config(format!(
                    "option '{key}' for processor '{}' must be a non-negative usize, got {value}",
                    self.processor
                ))
            }),
            Some(other) => Err(self.type_mismatch(key, "usize", other)),
        }
    }

    /// Retrieves a floating-point option value.
    ///
    /// Returns `Ok(None)` when `key` is absent and [`StanzaError::Config`] (`E005`) if the
    /// stored value is not [`ConfigValue::Float`].
    pub fn get_f64(&self, key: &str) -> Result<Option<f64>> {
        match self.options.get(key) {
            None => Ok(None),
            Some(ConfigValue::Float(value)) => Ok(Some(*value)),
            Some(other) => Err(self.type_mismatch(key, "float", other)),
        }
    }

    /// Retrieves a string option value.
    ///
    /// Returns `Ok(None)` when `key` is absent and [`StanzaError::Config`] (`E005`) if the
    /// stored value is not [`ConfigValue::String`].
    pub fn get_str(&self, key: &str) -> Result<Option<&str>> {
        match self.options.get(key) {
            None => Ok(None),
            Some(ConfigValue::String(value)) => Ok(Some(value.as_str())),
            Some(other) => Err(self.type_mismatch(key, "string", other)),
        }
    }

    /// Retrieves a filesystem path option value from [`ConfigValue::Path`] or [`ConfigValue::String`].
    ///
    /// Returns `Ok(None)` when `key` is absent and [`StanzaError::Config`] (`E005`) for any
    /// other [`ConfigValue`] variant.
    pub fn get_path(&self, key: &str) -> Result<Option<&Path>> {
        match self.options.get(key) {
            None => Ok(None),
            Some(ConfigValue::Path(path)) => Ok(Some(path.as_path())),
            Some(ConfigValue::String(raw)) => Ok(Some(Path::new(raw))),
            Some(other) => Err(self.type_mismatch(key, "path", other)),
        }
    }

    /// Retrieves a list of strings from [`ConfigValue::List`].
    ///
    /// Returns `Ok(None)` when `key` is absent and [`StanzaError::Config`] (`E005`) if the
    /// stored value is not a list or contains any non-string element.
    pub fn get_string_list(&self, key: &str) -> Result<Option<Vec<String>>> {
        match self.options.get(key) {
            None => Ok(None),
            Some(ConfigValue::List(items)) => {
                let mut result = Vec::with_capacity(items.len());
                for (idx, item) in items.iter().enumerate() {
                    match item {
                        ConfigValue::String(text) => result.push(text.clone()),
                        other => {
                            return Err(StanzaError::config(format!(
                                "option '{key}[{idx}]' for processor '{}' expected string, got {}",
                                self.processor,
                                other.type_name()
                            )));
                        }
                    }
                }
                Ok(Some(result))
            }
            Some(other) => Err(self.type_mismatch(key, "list<string>", other)),
        }
    }

    fn type_mismatch(&self, key: &str, expected: &str, actual: &ConfigValue) -> StanzaError {
        StanzaError::config(format!(
            "option '{key}' for processor '{}' expected {expected}, got {}",
            self.processor,
            actual.type_name()
        ))
    }
}

/// Returns the deterministic set of all eleven canonical Stanza processor names.
pub fn standard_processor_names() -> BTreeSet<String> {
    ProcessorName::ALL
        .iter()
        .map(|name| name.as_str().to_string())
        .collect()
}

/// Splits flat `<processor>_<option>` options into per-processor option maps.
///
/// Matches the longest known `<processor>_` prefix in `known_processors`, allowing custom
/// processor names that contain underscores (for example `my_custom_batch_size` when
/// `"my_custom"` is in `known_processors`).
///
/// # Errors
///
/// Returns [`StanzaError::Config`] (`E005`) if any flat key is empty, contains whitespace
/// or control characters, does not start with any `<processor>_` prefix from
/// `known_processors`, has an empty option suffix after the prefix, or collides with an
/// existing normalized option key for the same processor.
pub fn split_processor_options(
    flat_options: &BTreeMap<String, ConfigValue>,
    known_processors: &BTreeSet<String>,
) -> Result<BTreeMap<String, BTreeMap<String, ConfigValue>>> {
    let normalized_known: Vec<String> = known_processors
        .iter()
        .map(|name| name.trim().to_ascii_lowercase())
        .filter(|name| !name.is_empty())
        .collect();

    let mut per_processor: BTreeMap<String, BTreeMap<String, ConfigValue>> = BTreeMap::new();

    for (raw_key, value) in flat_options {
        let trimmed = raw_key.trim();
        if trimmed.is_empty()
            || trimmed.chars().any(char::is_whitespace)
            || trimmed.chars().any(char::is_control)
        {
            return Err(StanzaError::config(format!(
                "invalid flat processor option key '{raw_key}'"
            )));
        }

        let normalized_key = trimmed.to_ascii_lowercase();
        let mut best_match: Option<(&str, &str)> = None;

        for proc_name in &normalized_known {
            if let Some(rest) = normalized_key.strip_prefix(proc_name.as_str())
                && let Some(option_name) = rest.strip_prefix('_')
            {
                let is_longer = match best_match {
                    None => true,
                    Some((prev_proc, _)) => proc_name.len() > prev_proc.len(),
                };
                if is_longer {
                    best_match = Some((proc_name.as_str(), option_name));
                }
            }
        }

        let Some((processor, option_name)) = best_match else {
            return Err(StanzaError::config(format!(
                "unknown processor prefix in flat option '{raw_key}'"
            )));
        };

        if option_name.is_empty() {
            return Err(StanzaError::config(format!(
                "empty option key after processor prefix '{processor}_' in '{raw_key}'"
            )));
        }

        let target = per_processor.entry(processor.to_string()).or_default();
        if target.contains_key(option_name) {
            return Err(StanzaError::config(format!(
                "duplicate option '{option_name}' for processor '{processor}' after normalization"
            )));
        }
        target.insert(option_name.to_string(), value.clone());
    }

    Ok(per_processor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_resources::cache::ResourceCache;
    use stanza_resf_resources::config::DownloadMethod;
    use stanza_resf_resources::manifest::ResourceManifest;
    use stanza_resf_resources::resolver::{
        PackageSpec, ProcessorSpec, ResourceRequest, resolve_pipeline_resources,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn config_types_are_send_and_sync() {
        assert_send_sync::<ConfigValue>();
        assert_send_sync::<ProcessorConfig>();
    }

    #[test]
    fn typed_getters_return_values_none_and_e005_on_mismatch() {
        let mut nested = BTreeMap::new();
        nested.insert("inner".to_string(), ConfigValue::from(true));

        let cfg = ProcessorConfig::new("  Tokenize ")
            .with_variant("Pretokenized")
            .with_packages(["ewt"])
            .with_model_path("/models/en/tokenize/ewt.pt")
            .with_dependency("pretrain", "/models/en/pretrain/ewt.pt")
            .with_option("no_ssplit", true)
            .with_option("batch_size", 64_i32)
            .with_option("negative", -5_i64)
            .with_option("threshold", 0.75_f64)
            .with_option("tag", "v1")
            .with_option("custom_path", PathBuf::from("/tmp/data.bin"))
            .with_option("tags", vec![ConfigValue::from("a"), ConfigValue::from("b")])
            .with_option(
                "bad_tags",
                vec![ConfigValue::from("a"), ConfigValue::from(1_i32)],
            )
            .with_option("nested", nested);

        assert_eq!(cfg.processor(), "tokenize");
        assert_eq!(cfg.variant(), Some("pretokenized"));
        assert_eq!(cfg.packages(), &["ewt"]);
        assert_eq!(
            cfg.model_paths(),
            &[PathBuf::from("/models/en/tokenize/ewt.pt")]
        );
        assert_eq!(
            cfg.dependency("pretrain"),
            Some(Path::new("/models/en/pretrain/ewt.pt"))
        );
        assert!(cfg.contains_option("no_ssplit"));
        assert!(!cfg.contains_option("missing"));

        assert_eq!(cfg.get_bool("no_ssplit").unwrap(), Some(true));
        assert_eq!(cfg.get_bool("missing").unwrap(), None);
        assert_eq!(cfg.get_i64("batch_size").unwrap(), Some(64));
        assert_eq!(cfg.get_usize("batch_size").unwrap(), Some(64));
        assert_eq!(cfg.get_f64("threshold").unwrap(), Some(0.75));
        assert_eq!(cfg.get_str("tag").unwrap(), Some("v1"));
        assert_eq!(
            cfg.get_path("custom_path").unwrap(),
            Some(Path::new("/tmp/data.bin"))
        );
        assert_eq!(cfg.get_path("tag").unwrap(), Some(Path::new("v1")));
        assert_eq!(
            cfg.get_string_list("tags").unwrap(),
            Some(vec!["a".to_string(), "b".to_string()])
        );

        assert_eq!(cfg.get_bool("batch_size").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_i64("no_ssplit").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_usize("negative").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_usize("tag").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_f64("batch_size").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_str("batch_size").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_path("batch_size").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_string_list("bad_tags").unwrap_err().code(), "E005");
        assert_eq!(cfg.get_string_list("tag").unwrap_err().code(), "E005");
    }

    #[test]
    fn from_resolved_maps_models_dependencies_identity_and_external_variants() {
        let manifest_json = r#"{
            "url": "https://example.invalid/{lang}/{processor}/{package}.pt",
            "en": {
                "lang_name": "English",
                "packages": {
                    "default": {
                        "tokenize": "ewt",
                        "pos": "ewt",
                        "lemma": "identity"
                    }
                },
                "tokenize": {
                    "ewt": { "md5": "0123456789abcdef0123456789abcdef" }
                },
                "pos": {
                    "ewt": {
                        "md5": "1123456789abcdef0123456789abcdef",
                        "dependencies": [
                            { "model": "pretrain", "package": "ewt_a" },
                            { "model": "pretrain", "package": "ewt_b" },
                            { "model": "forward_charlm", "package": "1billion" }
                        ]
                    }
                },
                "pretrain": {
                    "ewt_a": { "md5": "2123456789abcdef0123456789abcdef" },
                    "ewt_b": { "md5": "3123456789abcdef0123456789abcdef" }
                },
                "forward_charlm": {
                    "1billion": { "md5": "4123456789abcdef0123456789abcdef" }
                }
            }
        }"#;

        let manifest = ResourceManifest::from_json_str(manifest_json).unwrap();
        let cache = ResourceCache::new("/tmp/stanza-models-test");
        let mut overrides = BTreeMap::new();
        overrides.insert("tokenize".to_string(), vec!["spacy".to_string()]);
        overrides.insert("pos".to_string(), vec!["ewt".to_string()]);
        overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

        let request = ResourceRequest::new("en")
            .with_package(PackageSpec::None)
            .with_processors(ProcessorSpec::from_multi_overrides(overrides))
            .with_download_method(DownloadMethod::None);

        let resolved = resolve_pipeline_resources(&request, &manifest, &cache).unwrap();

        let tok_cfg = ProcessorConfig::from_resolved(resolved.processor("tokenize").unwrap());
        assert_eq!(tok_cfg.processor(), "tokenize");
        assert_eq!(tok_cfg.variant(), Some("spacy"));
        assert!(tok_cfg.model_paths().is_empty());

        let lemma_cfg = ProcessorConfig::from_resolved(resolved.processor("lemma").unwrap());
        assert_eq!(lemma_cfg.processor(), "lemma");
        assert_eq!(lemma_cfg.variant(), Some("identity"));
        assert!(lemma_cfg.model_paths().is_empty());

        let pos_cfg = ProcessorConfig::from_resolved(resolved.processor("pos").unwrap());
        assert_eq!(pos_cfg.processor(), "pos");
        assert_eq!(pos_cfg.variant(), None);
        assert_eq!(
            pos_cfg.model_paths(),
            &[PathBuf::from("/tmp/stanza-models-test/en/pos/ewt.pt")]
        );
        assert_eq!(
            pos_cfg.dependency("forward_charlm"),
            Some(Path::new(
                "/tmp/stanza-models-test/en/forward_charlm/1billion.pt"
            ))
        );
        assert_eq!(
            pos_cfg.dependency("pretrain/ewt_a"),
            Some(Path::new("/tmp/stanza-models-test/en/pretrain/ewt_a.pt"))
        );
        assert_eq!(
            pos_cfg.dependency("pretrain/ewt_b"),
            Some(Path::new("/tmp/stanza-models-test/en/pretrain/ewt_b.pt"))
        );
    }

    #[test]
    fn split_processor_options_matches_longest_prefix_and_rejects_invalid_keys() {
        let mut known = standard_processor_names();
        known.insert("my_custom".to_string());
        known.insert("my".to_string());

        let mut flat = BTreeMap::new();
        flat.insert("tokenize_no_ssplit".to_string(), ConfigValue::from(true));
        flat.insert("pos_batch_size".to_string(), ConfigValue::from(128_i32));
        flat.insert("my_custom_alpha".to_string(), ConfigValue::from(0.5_f64));
        flat.insert("my_beta".to_string(), ConfigValue::from("ok"));

        let split = split_processor_options(&flat, &known).unwrap();
        assert_eq!(
            split["tokenize"].get("no_ssplit"),
            Some(&ConfigValue::Bool(true))
        );
        assert_eq!(split["pos"].get("batch_size"), Some(&ConfigValue::Int(128)));
        assert_eq!(
            split["my_custom"].get("alpha"),
            Some(&ConfigValue::Float(0.5))
        );
        assert_eq!(
            split["my"].get("beta"),
            Some(&ConfigValue::String("ok".to_string()))
        );

        for bad_key in ["unknown_opt", "tokenize_", "pretagged", "", "pos_bad key"] {
            let mut bad = BTreeMap::new();
            bad.insert(bad_key.to_string(), ConfigValue::from(true));
            let err = split_processor_options(&bad, &known).unwrap_err();
            assert_eq!(err.code(), "E005", "expected E005 for {bad_key:?}");
        }

        let mut dup = BTreeMap::new();
        dup.insert("pos_batch_size".to_string(), ConfigValue::from(32_i32));
        dup.insert("POS_batch_size".to_string(), ConfigValue::from(64_i32));
        assert_eq!(
            split_processor_options(&dup, &known).unwrap_err().code(),
            "E005"
        );
    }
}
