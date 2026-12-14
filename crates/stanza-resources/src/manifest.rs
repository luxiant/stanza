//! Strongly typed `resources_<ver>.json` manifest model, deterministic JSON I/O,
//! and referential integrity validation.

// DD:DQ-52 — Defines non-exhaustive BTreeMap-backed ResourceManifest without exposing third-party types.
// DD:DQ-53 — Enforces load-time manifest integrity, alias cycle blocking, and internal reference validation.
// DD:DQ-47 — Ensures all manifest types are Send + Sync and serialize deterministically.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde::de::{self, IgnoredAny, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use stanza_resf_infra::constants::{LEMMA, ProcessorName};
use stanza_resf_infra::error::{Result, StanzaError};
use stanza_resf_infra::serde as infra_serde;

use crate::config::PRETRAIN_NAMES;
use crate::lang::{canonicalize_lang, normalize_lookup_key};

/// Special non-downloaded lemmatizer sentinel allowed inside package maps.
const IDENTITY_LEMMA: &str = "identity";

/// A single auxiliary model dependency declared by a [`ModelEntry`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelDependency {
    model: String,
    package: String,
}

impl ModelDependency {
    /// Creates a new dependency referencing `(model, package)`.
    pub fn new(model: impl Into<String>, package: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            package: package.into(),
        }
    }

    /// Returns the dependency model category (for example `"pretrain"`, `"forward_charlm"`).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns the dependency package name (for example `"conll17"`, `"1billion"`).
    pub fn package(&self) -> &str {
        &self.package
    }
}

/// Metadata for a single downloadable model file within a processor category.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelEntry {
    md5: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alternate_md5: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    dependencies: Vec<ModelDependency>,
}

impl ModelEntry {
    /// Creates a new model entry with a required MD5 checksum.
    pub fn new(md5: impl Into<String>) -> Self {
        Self {
            md5: md5.into(),
            alternate_md5: None,
            dependencies: Vec::new(),
        }
    }

    /// Attaches an optional rolling-update fallback MD5 checksum.
    pub fn with_alternate_md5(mut self, alternate_md5: impl Into<String>) -> Self {
        self.alternate_md5 = Some(alternate_md5.into());
        self
    }

    /// Attaches auxiliary model dependencies (such as pretrain or charlm models).
    pub fn with_dependencies(mut self, dependencies: Vec<ModelDependency>) -> Self {
        self.dependencies = dependencies;
        self
    }

    /// Returns the primary expected MD5 hex digest.
    pub fn md5(&self) -> &str {
        &self.md5
    }

    /// Returns the optional alternate MD5 hex digest accepted during rolling releases.
    pub fn alternate_md5(&self) -> Option<&str> {
        self.alternate_md5.as_deref()
    }

    /// Returns the list of auxiliary dependencies required by this model.
    pub fn dependencies(&self) -> &[ModelDependency] {
        &self.dependencies
    }
}

/// Processor-to-package mapping for a named package (such as `"default"`, `"default_fast"`,
/// `"ewt"`) including optional opt-in processors under `"optional"`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PackageProcessors {
    processors: BTreeMap<String, String>,
    optional: BTreeMap<String, String>,
}

impl PackageProcessors {
    /// Creates an empty [`PackageProcessors`] mapping.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a default processor-to-package binding.
    pub fn with_processor(
        mut self,
        processor: impl Into<String>,
        package: impl Into<String>,
    ) -> Self {
        self.processors.insert(processor.into(), package.into());
        self
    }

    /// Inserts an opt-in optional processor-to-package binding.
    pub fn with_optional(
        mut self,
        processor: impl Into<String>,
        package: impl Into<String>,
    ) -> Self {
        self.optional.insert(processor.into(), package.into());
        self
    }

    /// Returns the map of active processors and their model package names.
    pub fn processors(&self) -> &BTreeMap<String, String> {
        &self.processors
    }

    /// Returns the map of optional opt-in processors (such as `"coref"` or `"constituency"`).
    pub fn optional(&self) -> &BTreeMap<String, String> {
        &self.optional
    }

    /// Looks up an active processor's model package name.
    pub fn get(&self, processor: &str) -> Option<&str> {
        self.processors.get(processor).map(String::as_str)
    }

    /// Looks up an optional processor's model package name.
    pub fn get_optional(&self, processor: &str) -> Option<&str> {
        self.optional.get(processor).map(String::as_str)
    }
}

impl Serialize for PackageProcessors {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let extra = usize::from(!self.optional.is_empty());
        let mut map = serializer.serialize_map(Some(self.processors.len() + extra))?;
        for (proc_name, pkg_name) in &self.processors {
            map.serialize_entry(proc_name, pkg_name)?;
        }
        if !self.optional.is_empty() {
            map.serialize_entry("optional", &self.optional)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for PackageProcessors {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct PackageProcessorsVisitor;

        impl<'de> Visitor<'de> for PackageProcessorsVisitor {
            type Value = PackageProcessors;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(
                    "a map of processor names to package strings with optional 'optional' map",
                )
            }

            fn visit_map<M>(self, mut access: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut processors = BTreeMap::new();
                let mut optional = BTreeMap::new();

                while let Some(key) = access.next_key::<String>()? {
                    if key == "optional" {
                        optional = access.next_value::<BTreeMap<String, String>>()?;
                    } else {
                        let pkg = access.next_value::<String>()?;
                        processors.insert(key, pkg);
                    }
                }

                Ok(PackageProcessors {
                    processors,
                    optional,
                })
            }
        }

        deserializer.deserialize_map(PackageProcessorsVisitor)
    }
}

/// Complete resource specification for a single non-alias language in `resources_<ver>.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LanguageResources {
    lang_name: Option<String>,
    default_md5: Option<String>,
    alternate_default_md5: Option<String>,
    packages: BTreeMap<String, PackageProcessors>,
    default_processors: Option<PackageProcessors>,
    models: BTreeMap<String, BTreeMap<String, ModelEntry>>,
}

impl LanguageResources {
    /// Creates an empty [`LanguageResources`] record.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the display language name (`lang_name`).
    pub fn with_lang_name(mut self, lang_name: impl Into<String>) -> Self {
        self.lang_name = Some(lang_name.into());
        self
    }

    /// Sets the expected MD5 of `default.zip`.
    pub fn with_default_md5(mut self, md5: impl Into<String>) -> Self {
        self.default_md5 = Some(md5.into());
        self
    }

    /// Sets the optional alternate MD5 of `default.zip`.
    pub fn with_alternate_default_md5(mut self, md5: impl Into<String>) -> Self {
        self.alternate_default_md5 = Some(md5.into());
        self
    }

    /// Inserts a named package definition (for example `"default"`, `"ewt"`).
    pub fn with_package(mut self, name: impl Into<String>, package: PackageProcessors) -> Self {
        self.packages.insert(name.into(), package);
        self
    }

    /// Sets the `default_processors` mapping.
    pub fn with_default_processors(mut self, processors: PackageProcessors) -> Self {
        self.default_processors = Some(processors);
        self
    }

    /// Inserts a single model entry under `(processor, package)`.
    pub fn with_model(
        mut self,
        processor: impl Into<String>,
        package: impl Into<String>,
        entry: ModelEntry,
    ) -> Self {
        self.models
            .entry(processor.into())
            .or_default()
            .insert(package.into(), entry);
        self
    }

    /// Returns the optional human-readable language name (`None` for `"multilingual"`).
    pub fn lang_name(&self) -> Option<&str> {
        self.lang_name.as_deref()
    }

    /// Returns the optional expected MD5 checksum of `default.zip`.
    pub fn default_md5(&self) -> Option<&str> {
        self.default_md5.as_deref()
    }

    /// Returns the optional rolling-release alternate MD5 checksum of `default.zip`.
    pub fn alternate_default_md5(&self) -> Option<&str> {
        self.alternate_default_md5.as_deref()
    }

    /// Returns all named packages defined for this language.
    pub fn packages(&self) -> &BTreeMap<String, PackageProcessors> {
        &self.packages
    }

    /// Looks up a named package definition (such as `"default"`, `"default_fast"`, or a treebank).
    pub fn package(&self, name: &str) -> Option<&PackageProcessors> {
        self.packages.get(name)
    }

    /// Returns the optional `default_processors` map.
    pub fn default_processors(&self) -> Option<&PackageProcessors> {
        self.default_processors.as_ref()
    }

    /// Returns all processor and auxiliary model tables keyed by processor/category name.
    pub fn models(&self) -> &BTreeMap<String, BTreeMap<String, ModelEntry>> {
        &self.models
    }

    /// Returns the model map for a single processor or auxiliary category.
    pub fn processor_models(&self, processor: &str) -> Option<&BTreeMap<String, ModelEntry>> {
        self.models.get(processor)
    }

    /// Looks up a specific [`ModelEntry`] by `(processor, package)`.
    pub fn model(&self, processor: &str, package: &str) -> Option<&ModelEntry> {
        self.models.get(processor)?.get(package)
    }
}

impl Serialize for LanguageResources {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut count = self.models.len();
        if self.lang_name.is_some() {
            count += 1;
        }
        if self.default_md5.is_some() {
            count += 1;
        }
        if self.alternate_default_md5.is_some() {
            count += 1;
        }
        if !self.packages.is_empty() {
            count += 1;
        }
        if self.default_processors.is_some() {
            count += 1;
        }

        let mut map = serializer.serialize_map(Some(count))?;
        if let Some(lang_name) = &self.lang_name {
            map.serialize_entry("lang_name", lang_name)?;
        }
        if let Some(default_md5) = &self.default_md5 {
            map.serialize_entry("default_md5", default_md5)?;
        }
        if let Some(alt_md5) = &self.alternate_default_md5 {
            map.serialize_entry("alternate_default_md5", alt_md5)?;
        }
        if let Some(default_processors) = &self.default_processors {
            map.serialize_entry("default_processors", default_processors)?;
        }
        if !self.packages.is_empty() {
            map.serialize_entry("packages", &self.packages)?;
        }
        for (processor, entries) in &self.models {
            map.serialize_entry(processor, entries)?;
        }
        map.end()
    }
}

/// Discriminated entry under a top-level language key in `resources_<ver>.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LanguageManifestEntry {
    /// Redirects this key to another language key in the manifest (`{"alias": "<target>"}`).
    Alias(String),
    /// Full resource definition for a concrete language.
    Resources(LanguageResources),
}

impl Serialize for LanguageManifestEntry {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Alias(target) => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("alias", target)?;
                map.end()
            }
            Self::Resources(resources) => resources.serialize(serializer),
        }
    }
}

// DD:DQ-59 — Models empirical resources_1.15.0.json schema with forward-compatible metadata skipping.
#[derive(Deserialize)]
#[serde(untagged)]
enum UnknownLanguageField {
    Models(BTreeMap<String, ModelEntry>),
    Ignored(IgnoredAny),
}

fn is_known_model_category(key: &str) -> bool {
    ProcessorName::ALL.iter().any(|p| p.as_str() == key) || PRETRAIN_NAMES.contains(&key)
}

impl<'de> Deserialize<'de> for LanguageManifestEntry {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct LanguageEntryVisitor;

        impl<'de> Visitor<'de> for LanguageEntryVisitor {
            type Value = LanguageManifestEntry;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a language alias object or language resources object")
            }

            fn visit_map<M>(self, mut access: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut alias: Option<String> = None;
                let mut has_non_alias_key = false;

                let mut lang_name: Option<String> = None;
                let mut default_md5: Option<String> = None;
                let mut alternate_default_md5: Option<String> = None;
                let mut packages: BTreeMap<String, PackageProcessors> = BTreeMap::new();
                let mut default_processors: Option<PackageProcessors> = None;
                let mut models: BTreeMap<String, BTreeMap<String, ModelEntry>> = BTreeMap::new();

                while let Some(key) = access.next_key::<String>()? {
                    if key == "alias" {
                        if alias.is_some() {
                            return Err(de::Error::duplicate_field("alias"));
                        }
                        alias = Some(access.next_value::<String>()?);
                        continue;
                    }

                    has_non_alias_key = true;
                    match key.as_str() {
                        "lang_name" => {
                            lang_name = Some(access.next_value::<String>()?);
                        }
                        "default_md5" => {
                            default_md5 = Some(access.next_value::<String>()?);
                        }
                        "alternate_default_md5" => {
                            alternate_default_md5 = Some(access.next_value::<String>()?);
                        }
                        "packages" => {
                            packages =
                                access.next_value::<BTreeMap<String, PackageProcessors>>()?;
                        }
                        "default_processors" => {
                            default_processors = Some(access.next_value::<PackageProcessors>()?);
                        }
                        other if is_known_model_category(other) => {
                            let entries = access.next_value::<BTreeMap<String, ModelEntry>>()?;
                            models.insert(key, entries);
                        }
                        _ => {
                            // Forward compatibility with future scalar/metadata keys (e.g.
                            // model_version, alternate_model_version, revisions in 1.16.0)
                            // while still accepting non-empty custom processor model maps.
                            match access.next_value::<UnknownLanguageField>()? {
                                UnknownLanguageField::Models(entries) if !entries.is_empty() => {
                                    models.insert(key, entries);
                                }
                                UnknownLanguageField::Models(_)
                                | UnknownLanguageField::Ignored(_) => {}
                            }
                        }
                    }
                }

                if let Some(target) = alias {
                    if has_non_alias_key {
                        return Err(de::Error::custom(
                            "language alias entry must not contain non-alias fields",
                        ));
                    }
                    return Ok(LanguageManifestEntry::Alias(target));
                }

                Ok(LanguageManifestEntry::Resources(LanguageResources {
                    lang_name,
                    default_md5,
                    alternate_default_md5,
                    packages,
                    default_processors,
                    models,
                }))
            }
        }

        deserializer.deserialize_map(LanguageEntryVisitor)
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to ResourceManifest.
/// Strongly typed representation of Stanford Stanza's `resources_<ver>.json` manifest.
///
/// # Errors
///
/// Parsing and validation methods return [`StanzaError::Manifest`] (`E202`) on invalid JSON
/// structure, missing URL templates, cyclic aliases, or malformed MD5 checksums.
///
/// # Thread Safety
///
/// `ResourceManifest` is `Clone + Send + Sync` and stores languages in a deterministic `BTreeMap`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Validates alias chains and checksum formats up front instead of indexing untyped nested dicts.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_resources::ResourceManifest;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let manifest = ResourceManifest::new(
///     "https://example.com/{resources_version}/{lang}/{filename}",
/// )?;
/// manifest.validate()?;
/// assert!(manifest.available_languages().is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResourceManifest {
    url: String,
    languages: BTreeMap<String, LanguageManifestEntry>,
}

impl ResourceManifest {
    /// Creates a new manifest with the given remote model URL template.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Manifest`] (`E202`) if `url` is empty or whitespace-only.
    pub fn new(url: impl Into<String>) -> Result<Self> {
        let url = url.into();
        if url.trim().is_empty() {
            return Err(StanzaError::manifest("manifest 'url' must not be empty"));
        }
        Ok(Self {
            url,
            languages: BTreeMap::new(),
        })
    }

    /// Inserts a concrete language entry into the manifest.
    pub fn with_language(mut self, lang: impl Into<String>, resources: LanguageResources) -> Self {
        self.languages
            .insert(lang.into(), LanguageManifestEntry::Resources(resources));
        self
    }

    /// Inserts a language alias entry (`{"alias": target}`) into the manifest.
    pub fn with_alias(mut self, alias: impl Into<String>, target: impl Into<String>) -> Self {
        self.languages
            .insert(alias.into(), LanguageManifestEntry::Alias(target.into()));
        self
    }

    /// Returns the manifest's remote model URL template (`resources["url"]`).
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Returns all top-level language entries (both concrete languages and aliases).
    pub fn languages(&self) -> &BTreeMap<String, LanguageManifestEntry> {
        &self.languages
    }

    /// Returns sorted non-alias language keys available in this manifest.
    pub fn available_languages(&self) -> Vec<&str> {
        self.languages
            .iter()
            .filter_map(|(lang, entry)| match entry {
                LanguageManifestEntry::Resources(_) => Some(lang.as_str()),
                LanguageManifestEntry::Alias(_) => None,
            })
            .collect()
    }

    /// Returns a map of all dynamic language aliases declared in this manifest.
    pub fn aliases(&self) -> BTreeMap<&str, &str> {
        self.languages
            .iter()
            .filter_map(|(lang, entry)| match entry {
                LanguageManifestEntry::Alias(target) => Some((lang.as_str(), target.as_str())),
                LanguageManifestEntry::Resources(_) => None,
            })
            .collect()
    }

    /// Parses a [`ResourceManifest`] from a JSON string and validates load-time invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Manifest`] (`E202`) on malformed JSON, schema violations, empty
    /// `url` or language keys, missing alias targets, or circular alias chains.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let manifest: Self = infra_serde::from_json_str(json).map_err(map_serde_to_manifest)?;
        manifest.validate_load_invariants()?;
        Ok(manifest)
    }

    /// Loads and validates a [`ResourceManifest`] from a UTF-8 JSON file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Io`] (`E001`) on filesystem read errors and
    /// [`StanzaError::Manifest`] (`E202`) on JSON syntax, schema, or integrity failures.
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let contents = std::fs::read_to_string(path_ref).map_err(|err| {
            StanzaError::io("read resource manifest", Some(path_ref.to_path_buf()), err)
        })?;
        Self::from_json_str(&contents)
    }

    /// Serializes this manifest to a deterministic pretty-printed JSON string.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Manifest`] (`E202`) if serialization fails.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        infra_serde::to_json_string_pretty(self).map_err(map_serde_to_manifest)
    }

    /// Writes this manifest as deterministic pretty-printed JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Manifest`] (`E202`) on serialization error and
    /// [`StanzaError::Io`] (`E001`) on filesystem write failure.
    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path_ref = path.as_ref();
        let json = self.to_json_string_pretty()?;
        std::fs::write(path_ref, json).map_err(|err| {
            StanzaError::io("write resource manifest", Some(path_ref.to_path_buf()), err)
        })
    }

    // DD:DQ-59 — Prioritizes direct manifest keys and dynamic alias chains before static catalog fallback.
    /// Resolves `lang` to its canonical manifest key and [`LanguageResources`].
    ///
    /// Lookup priority:
    /// 1. Direct manifest key and dynamic `alias` chain (trying both normalized raw lowercase
    ///    and space-to-underscore lowercase).
    /// 2. Fallback to the static [`crate::lang::LanguageCatalog`] canonical code, then following
    ///    any dynamic manifest `alias` chain from that code.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Manifest`] (`E202`) if a dynamic alias chain is circular or dangling,
    /// and [`StanzaError::Resource`] (`E201`) if `lang` is invalid or not present in the manifest.
    pub fn resolve_lang(&self, lang: &str) -> Result<(&str, &LanguageResources)> {
        let normalized_underscore = normalize_lookup_key(lang).map_err(|_| {
            StanzaError::resource(format!(
                "invalid language identifier '{lang}': must be non-empty without control characters"
            ))
        })?;
        let normalized_raw = lang.trim().to_lowercase();

        if self.languages.contains_key(&normalized_raw) {
            return self.follow_manifest_entry(&normalized_raw);
        }
        if normalized_underscore != normalized_raw
            && self.languages.contains_key(&normalized_underscore)
        {
            return self.follow_manifest_entry(&normalized_underscore);
        }

        if let Some(static_code) = canonicalize_lang(lang)
            && self.languages.contains_key(&static_code)
        {
            return self.follow_manifest_entry(&static_code);
        }

        Err(StanzaError::resource(format!(
            "language '{lang}' is not present in the resource manifest"
        )))
    }

    /// Validates full manifest referential integrity across all languages, aliases, packages,
    /// default processors, and model dependencies.
    ///
    /// Allows `lemma == "identity"` inside `packages` and `default_processors` as a valid
    /// non-downloaded sentinel.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Manifest`] (`E202`) on any missing reference, empty digest,
    /// dangling or cyclic alias, or cyclic model dependency.
    pub fn validate(&self) -> Result<()> {
        self.validate_load_invariants()?;

        for (lang, entry) in &self.languages {
            let LanguageManifestEntry::Resources(res) = entry else {
                continue;
            };

            for (pkg_name, pkg_procs) in &res.packages {
                validate_package_processors(lang, &format!("packages.{pkg_name}"), pkg_procs, res)?;
            }

            if let Some(dp) = &res.default_processors {
                validate_package_processors(lang, "default_processors", dp, res)?;
            }

            for (processor, model_map) in &res.models {
                for (model_name, model_entry) in model_map {
                    for dep in &model_entry.dependencies {
                        if res.model(&dep.model, &dep.package).is_none() {
                            return Err(StanzaError::manifest(format!(
                                "language '{lang}' model '{processor}/{model_name}' depends on missing '{}/{}'",
                                dep.model, dep.package
                            )));
                        }
                    }
                }
            }

            validate_dependency_acyclic(lang, res)?;
        }

        Ok(())
    }

    fn validate_load_invariants(&self) -> Result<()> {
        if self.url.trim().is_empty() {
            return Err(StanzaError::manifest("manifest 'url' must not be empty"));
        }

        for (lang_key, entry) in &self.languages {
            if lang_key.trim().is_empty() {
                return Err(StanzaError::manifest(
                    "manifest contains an empty language key",
                ));
            }

            match entry {
                LanguageManifestEntry::Alias(target) => {
                    if target.trim().is_empty() {
                        return Err(StanzaError::manifest(format!(
                            "language alias '{lang_key}' has an empty target"
                        )));
                    }
                    let _resolved = self.follow_manifest_entry(lang_key)?;
                }
                LanguageManifestEntry::Resources(res) => {
                    if let Some(md5) = &res.default_md5
                        && md5.trim().is_empty()
                    {
                        return Err(StanzaError::manifest(format!(
                            "language '{lang_key}' has an empty default_md5"
                        )));
                    }
                    if let Some(alt_md5) = &res.alternate_default_md5
                        && alt_md5.trim().is_empty()
                    {
                        return Err(StanzaError::manifest(format!(
                            "language '{lang_key}' has an empty alternate_default_md5"
                        )));
                    }
                    for (processor, model_map) in &res.models {
                        if processor.trim().is_empty() {
                            return Err(StanzaError::manifest(format!(
                                "language '{lang_key}' contains an empty processor key"
                            )));
                        }
                        for (model_name, model_entry) in model_map {
                            if model_name.trim().is_empty() {
                                return Err(StanzaError::manifest(format!(
                                    "language '{lang_key}' processor '{processor}' contains an empty model key"
                                )));
                            }
                            if model_entry.md5.trim().is_empty() {
                                return Err(StanzaError::manifest(format!(
                                    "language '{lang_key}' model '{processor}/{model_name}' has an empty md5"
                                )));
                            }
                            if let Some(alt) = &model_entry.alternate_md5
                                && alt.trim().is_empty()
                            {
                                return Err(StanzaError::manifest(format!(
                                    "language '{lang_key}' model '{processor}/{model_name}' has an empty alternate_md5"
                                )));
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn follow_manifest_entry(&self, start: &str) -> Result<(&str, &LanguageResources)> {
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut current = start;

        loop {
            let Some((stored_key, entry)) = self.languages.get_key_value(current) else {
                return Err(StanzaError::manifest(format!(
                    "language alias target '{current}' does not exist in manifest"
                )));
            };

            match entry {
                LanguageManifestEntry::Resources(res) => {
                    return Ok((stored_key.as_str(), res));
                }
                LanguageManifestEntry::Alias(target) => {
                    if !visited.insert(stored_key.as_str()) {
                        return Err(StanzaError::manifest(format!(
                            "circular language alias detected at '{stored_key}'"
                        )));
                    }
                    current = target.as_str();
                }
            }
        }
    }
}

impl Serialize for ResourceManifest {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(1 + self.languages.len()))?;
        map.serialize_entry("url", &self.url)?;
        for (lang, entry) in &self.languages {
            map.serialize_entry(lang, entry)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for ResourceManifest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ResourceManifestVisitor;

        impl<'de> Visitor<'de> for ResourceManifestVisitor {
            type Value = ResourceManifest;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a Stanza resources manifest JSON object")
            }

            fn visit_map<M>(self, mut access: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut url: Option<String> = None;
                let mut languages: BTreeMap<String, LanguageManifestEntry> = BTreeMap::new();

                while let Some(key) = access.next_key::<String>()? {
                    if key == "url" {
                        if url.is_some() {
                            return Err(de::Error::duplicate_field("url"));
                        }
                        url = Some(access.next_value::<String>()?);
                    } else {
                        let entry = access.next_value::<LanguageManifestEntry>()?;
                        languages.insert(key, entry);
                    }
                }

                let url = url.ok_or_else(|| de::Error::missing_field("url"))?;
                Ok(ResourceManifest { url, languages })
            }
        }

        deserializer.deserialize_map(ResourceManifestVisitor)
    }
}

fn validate_package_processors(
    lang: &str,
    scope: &str,
    pkg_procs: &PackageProcessors,
    res: &LanguageResources,
) -> Result<()> {
    for (processor, model_name) in pkg_procs
        .processors()
        .iter()
        .chain(pkg_procs.optional().iter())
    {
        if processor == LEMMA && model_name == IDENTITY_LEMMA {
            continue;
        }
        if res.model(processor, model_name).is_none() {
            return Err(StanzaError::manifest(format!(
                "language '{lang}' {scope} references missing model '{processor}/{model_name}'"
            )));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Visiting,
    Visited,
}

fn validate_dependency_acyclic(lang: &str, res: &LanguageResources) -> Result<()> {
    let mut state: BTreeMap<(&str, &str), VisitState> = BTreeMap::new();

    for (proc_name, model_map) in &res.models {
        for model_name in model_map.keys() {
            let node = (proc_name.as_str(), model_name.as_str());
            if !state.contains_key(&node) {
                dfs_dependency_cycle(lang, res, node, &mut state)?;
            }
        }
    }

    Ok(())
}

fn dfs_dependency_cycle<'a>(
    lang: &str,
    res: &'a LanguageResources,
    node: (&'a str, &'a str),
    state: &mut BTreeMap<(&'a str, &'a str), VisitState>,
) -> Result<()> {
    state.insert(node, VisitState::Visiting);

    if let Some(entry) = res.model(node.0, node.1) {
        for dep in &entry.dependencies {
            let next = (dep.model.as_str(), dep.package.as_str());
            match state.get(&next).copied() {
                Some(VisitState::Visiting) => {
                    return Err(StanzaError::manifest(format!(
                        "circular model dependency in language '{lang}' involving '{}/{}'",
                        next.0, next.1
                    )));
                }
                Some(VisitState::Visited) => {}
                None => {
                    dfs_dependency_cycle(lang, res, next, state)?;
                }
            }
        }
    }

    state.insert(node, VisitState::Visited);
    Ok(())
}

fn map_serde_to_manifest(err: StanzaError) -> StanzaError {
    match err {
        StanzaError::Serialization { message, .. } => StanzaError::manifest(message),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    const SAMPLE_MANIFEST_JSON: &str = r#"{
  "url": "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}",
  "multilingual": {
    "langid": {
      "ud": {
        "md5": "84cd508b9702b31cc236ba2b6d94e41a"
      }
    },
    "default_processors": {
      "langid": "ud"
    },
    "packages": {
      "default": {
        "langid": "ud"
      }
    },
    "default_md5": "7435c5c56cb1301915f0156459320172"
  },
  "en": {
    "lang_name": "English",
    "default_md5": "0e39ce127ece77d9fe2b4817580349f2",
    "alternate_default_md5": "6acb7d681d6b516b3ceea03e4645f74c",
    "model_version": "1.16.0",
    "revisions": {
      "latest": "abc123"
    },
    "tokenize": {
      "combined_nocharlm": {
        "md5": "11111111111111111111111111111111"
      }
    },
    "pos": {
      "combined_charlm": {
        "md5": "22222222222222222222222222222222",
        "alternate_md5": "33333333333333333333333333333333",
        "dependencies": [
          { "model": "pretrain", "package": "conll17" },
          { "model": "forward_charlm", "package": "1billion" }
        ]
      }
    },
    "pretrain": {
      "conll17": {
        "md5": "44444444444444444444444444444444"
      }
    },
    "forward_charlm": {
      "1billion": {
        "md5": "55555555555555555555555555555555"
      }
    },
    "coref": {
      "udcoref_xlm-roberta-lora": {
        "md5": "66666666666666666666666666666666"
      }
    },
    "default_processors": {
      "tokenize": "combined_nocharlm",
      "lemma": "identity",
      "pos": "combined_charlm",
      "optional": {
        "coref": "udcoref_xlm-roberta-lora"
      }
    },
    "packages": {
      "default": {
        "tokenize": "combined_nocharlm",
        "lemma": "identity",
        "pos": "combined_charlm",
        "optional": {
          "coref": "udcoref_xlm-roberta-lora"
        }
      }
    }
  },
  "english": {
    "alias": "en"
  },
  "bn": {
    "lang_name": "Bengali",
    "forward_charlm": {
      "oscar": {
        "md5": "77777777777777777777777777777777"
      }
    }
  },
  "zh-hans": {
    "lang_name": "Simplified_Chinese",
    "tokenize": {
      "gsdsimp": {
        "md5": "88888888888888888888888888888888"
      }
    },
    "packages": {
      "default": {
        "tokenize": "gsdsimp"
      }
    }
  },
  "zh": {
    "alias": "zh-hans"
  }
}"#;

    #[test]
    fn manifest_types_are_send_and_sync() {
        assert_send_sync::<ModelDependency>();
        assert_send_sync::<ModelEntry>();
        assert_send_sync::<PackageProcessors>();
        assert_send_sync::<LanguageResources>();
        assert_send_sync::<LanguageManifestEntry>();
        assert_send_sync::<ResourceManifest>();
    }

    #[test]
    fn parses_validates_and_roundtrips_real_schema_with_forward_compat() {
        let manifest = ResourceManifest::from_json_str(SAMPLE_MANIFEST_JSON).unwrap();
        manifest.validate().unwrap();

        assert_eq!(
            manifest.available_languages(),
            vec!["bn", "en", "multilingual", "zh-hans"]
        );
        assert_eq!(manifest.aliases().get("english"), Some(&"en"));
        assert_eq!(manifest.aliases().get("zh"), Some(&"zh-hans"));

        let (code, en) = manifest.resolve_lang("English").unwrap();
        assert_eq!(code, "en");
        assert_eq!(en.lang_name(), Some("English"));
        assert_eq!(en.default_md5(), Some("0e39ce127ece77d9fe2b4817580349f2"));
        assert_eq!(
            en.alternate_default_md5(),
            Some("6acb7d681d6b516b3ceea03e4645f74c")
        );
        assert_eq!(
            en.package("default").unwrap().get_optional("coref"),
            Some("udcoref_xlm-roberta-lora")
        );
        assert_eq!(
            en.package("default").unwrap().get("lemma"),
            Some("identity")
        );

        let pos = en.model("pos", "combined_charlm").unwrap();
        assert_eq!(
            pos.alternate_md5(),
            Some("33333333333333333333333333333333")
        );
        assert_eq!(pos.dependencies().len(), 2);

        // Static catalog fallback resolves "Simplified Chinese" -> "zh-hans" even without manifest alias.
        let (zh_code, zh) = manifest.resolve_lang("Simplified Chinese").unwrap();
        assert_eq!(zh_code, "zh-hans");
        assert_eq!(zh.lang_name(), Some("Simplified_Chinese"));

        // Multilingual lacks lang_name and resolves directly.
        let (multi_code, multi) = manifest.resolve_lang("multilingual").unwrap();
        assert_eq!(multi_code, "multilingual");
        assert_eq!(multi.lang_name(), None);

        // Auxiliary-only language lacks packages and default_md5.
        let (bn_code, bn) = manifest.resolve_lang("bn").unwrap();
        assert_eq!(bn_code, "bn");
        assert!(bn.packages().is_empty());
        assert_eq!(bn.default_md5(), None);

        // Deterministic JSON roundtrip.
        let serialized_a = manifest.to_json_string_pretty().unwrap();
        let reparsed = ResourceManifest::from_json_str(&serialized_a).unwrap();
        let serialized_b = reparsed.to_json_string_pretty().unwrap();
        assert_eq!(serialized_a, serialized_b);
        assert_eq!(manifest, reparsed);
    }

    #[test]
    fn dynamic_manifest_alias_takes_priority_over_static_catalog() {
        let json = r#"{
  "url": "https://example.org/{lang}/{filename}",
  "custom-en": {
    "lang_name": "Custom_English",
    "tokenize": { "tok": { "md5": "aaaa" } }
  },
  "english": { "alias": "custom-en" }
}"#;
        let manifest = ResourceManifest::from_json_str(json).unwrap();
        let (code, res) = manifest.resolve_lang("English").unwrap();
        assert_eq!(code, "custom-en");
        assert_eq!(res.lang_name(), Some("Custom_English"));
    }

    #[test]
    fn rejects_corrupt_manifests_cycles_dangling_aliases_and_broken_refs() {
        // Missing url
        let err = ResourceManifest::from_json_str(r#"{"en": {}}"#).unwrap_err();
        assert_eq!(err.code(), "E202");

        // Empty url
        let err = ResourceManifest::from_json_str(r#"{"url": "   "}"#).unwrap_err();
        assert_eq!(err.code(), "E202");

        // Empty language key
        let err = ResourceManifest::from_json_str(r#"{"url": "https://x", "  ": {}}"#).unwrap_err();
        assert_eq!(err.code(), "E202");

        // Dangling alias
        let err =
            ResourceManifest::from_json_str(r#"{"url": "https://x", "en": {"alias": "missing"}}"#)
                .unwrap_err();
        assert_eq!(err.code(), "E202");

        // Circular alias
        let err = ResourceManifest::from_json_str(
            r#"{"url": "https://x", "a": {"alias": "b"}, "b": {"alias": "a"}}"#,
        )
        .unwrap_err();
        assert_eq!(err.code(), "E202");

        // Corrupt known processor schema
        let err =
            ResourceManifest::from_json_str(r#"{"url": "https://x", "en": {"pos": "not-a-map"}}"#)
                .unwrap_err();
        assert_eq!(err.code(), "E202");

        // Missing package model reference detected by validate()
        let broken_pkg = ResourceManifest::from_json_str(
            r#"{
  "url": "https://x",
  "en": {
    "packages": { "default": { "pos": "missing_pos" } }
  }
}"#,
        )
        .unwrap();
        assert_eq!(broken_pkg.validate().unwrap_err().code(), "E202");

        // Missing dependency reference detected by validate()
        let broken_dep = ResourceManifest::from_json_str(
            r#"{
  "url": "https://x",
  "en": {
    "pos": {
      "ewt": {
        "md5": "abc",
        "dependencies": [{ "model": "pretrain", "package": "missing" }]
      }
    }
  }
}"#,
        )
        .unwrap();
        assert_eq!(broken_dep.validate().unwrap_err().code(), "E202");

        // Circular model dependency detected by validate()
        let cyclic_dep = ResourceManifest::from_json_str(
            r#"{
  "url": "https://x",
  "en": {
    "pos": {
      "a": {
        "md5": "111",
        "dependencies": [{ "model": "pretrain", "package": "b" }]
      }
    },
    "pretrain": {
      "b": {
        "md5": "222",
        "dependencies": [{ "model": "pos", "package": "a" }]
      }
    }
  }
}"#,
        )
        .unwrap();
        assert_eq!(cyclic_dep.validate().unwrap_err().code(), "E202");

        // Unknown language returns E201
        let valid = ResourceManifest::from_json_str(SAMPLE_MANIFEST_JSON).unwrap();
        assert_eq!(valid.resolve_lang("zz-unknown").unwrap_err().code(), "E201");
    }

    #[test]
    fn load_file_and_save_file_classify_io_vs_manifest_errors() {
        let missing = Path::new("/tmp/stanza-nonexistent-manifest-99999999.json");
        let err = ResourceManifest::load_file(missing).unwrap_err();
        assert_eq!(err.code(), "E001");

        let tmp_dir = std::env::temp_dir().join(format!(
            "stanza-resf-resources-manifest-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let file_path = tmp_dir.join("resources.json");

        let manifest = ResourceManifest::from_json_str(SAMPLE_MANIFEST_JSON).unwrap();
        manifest.save_file(&file_path).unwrap();
        let loaded = ResourceManifest::load_file(&file_path).unwrap();
        assert_eq!(loaded, manifest);

        std::fs::write(&file_path, "{ not valid json").unwrap();
        let corrupt_err = ResourceManifest::load_file(&file_path).unwrap_err();
        assert_eq!(corrupt_err.code(), "E202");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
