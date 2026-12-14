//! Explicit, thread-safe processor factory registry without global mutable state.

// DD:DQ-84 — Implements explicit ProcessorRegistry with duplicate rejection and non_download_variants.
// DD:DQ-77 — Returns StanzaError::Pipeline (E301) for unregistered processors without layer-4 hardcoding.
// DD:DQ-76 — Ensures Send + Sync + Clone deterministic BTreeMap-based registry container.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use stanza_resf_infra::error::{Result, StanzaError};

use crate::builtin::{IdentityLemmatizerFactory, PretokenizedTokenizerFactory};
use crate::processor::ProcessorFactory;

type RegistryKey = (String, Option<String>);

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to ProcessorRegistry.
/// Explicit, thread-safe container mapping `(processor_name, variant)` pairs to [`ProcessorFactory`]s.
///
/// # Errors
///
/// [`ProcessorRegistry::register`] returns [`StanzaError::Pipeline`] (`E301`) on duplicate
/// `(name, variant)` entries; [`ProcessorRegistry::resolve`] returns `E301` when no matching
/// factory is registered.
///
/// # Thread Safety
///
/// `ProcessorRegistry` is `Clone + Send + Sync` and stores entries in a deterministic `BTreeMap`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Unlike Python Stanza's module-level mutable registry populated by import side effects,
/// `ProcessorRegistry` is constructed explicitly, cloned cheaply via `Arc`, and passed into
/// pipeline builders. [`Default`] delegates to [`ProcessorRegistry::with_builtins`].
///
/// # Examples
///
/// ```rust
/// use stanza_resf_pipeline::ProcessorRegistry;
///
/// let registry = ProcessorRegistry::with_builtins();
/// assert!(registry.contains("tokenize", Some("pretokenized")));
/// assert!(registry.contains("lemma", Some("identity")));
/// ```
#[derive(Clone)]
pub struct ProcessorRegistry {
    factories: BTreeMap<RegistryKey, Arc<dyn ProcessorFactory>>,
}

impl Default for ProcessorRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl fmt::Debug for ProcessorRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<String> = self.factories.keys().map(format_registry_key).collect();
        f.debug_struct("ProcessorRegistry")
            .field("registered", &keys)
            .finish()
    }
}

impl ProcessorRegistry {
    /// Creates an empty [`ProcessorRegistry`] with no registered factories.
    pub fn empty() -> Self {
        Self {
            factories: BTreeMap::new(),
        }
    }

    /// Creates a [`ProcessorRegistry`] pre-populated with built-in non-neural processors
    /// (`tokenize/pretokenized` and `lemma/identity`).
    pub fn with_builtins() -> Self {
        let mut registry = Self::empty();
        registry.insert_unchecked(Arc::new(PretokenizedTokenizerFactory));
        registry.insert_unchecked(Arc::new(IdentityLemmatizerFactory));
        registry
    }

    /// Registers a concrete [`ProcessorFactory`] without overwriting existing registrations.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the factory's name or variant is invalid
    /// or if the same `(processor, variant)` key is already registered.
    pub fn register<F>(&mut self, factory: F) -> Result<()>
    where
        F: ProcessorFactory + 'static,
    {
        self.register_factory(Arc::new(factory))
    }

    /// Registers a shared [`ProcessorFactory`] trait object without overwriting existing entries.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the factory's name or variant is invalid
    /// or if the same `(processor, variant)` key is already registered.
    pub fn register_factory(&mut self, factory: Arc<dyn ProcessorFactory>) -> Result<()> {
        let key = normalize_registry_key(factory.name(), factory.variant())?;
        if self.factories.contains_key(&key) {
            return Err(StanzaError::pipeline(format!(
                "processor factory '{}' is already registered",
                format_registry_key(&key)
            )));
        }
        self.factories.insert(key, factory);
        Ok(())
    }

    /// Registers a concrete [`ProcessorFactory`], explicitly replacing any existing registration
    /// under the same `(processor, variant)` key.
    ///
    /// Returns the previously registered factory if one was replaced.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the factory's name or variant is invalid.
    pub fn register_override<F>(&mut self, factory: F) -> Result<Option<Arc<dyn ProcessorFactory>>>
    where
        F: ProcessorFactory + 'static,
    {
        self.register_factory_override(Arc::new(factory))
    }

    /// Registers a shared [`ProcessorFactory`] trait object, explicitly replacing any existing
    /// registration under the same `(processor, variant)` key.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the factory's name or variant is invalid.
    pub fn register_factory_override(
        &mut self,
        factory: Arc<dyn ProcessorFactory>,
    ) -> Result<Option<Arc<dyn ProcessorFactory>>> {
        let key = normalize_registry_key(factory.name(), factory.variant())?;
        Ok(self.factories.insert(key, factory))
    }

    /// Atomically merges all factories from `other` into `self`, rejecting any key collision.
    ///
    /// If any `(processor, variant)` key in `other` already exists in `self`, no entries are
    /// inserted and [`StanzaError::Pipeline`] (`E301`) is returned.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) on duplicate key collision.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        for key in other.factories.keys() {
            if self.factories.contains_key(key) {
                return Err(StanzaError::pipeline(format!(
                    "cannot merge registry: processor factory '{}' is already registered",
                    format_registry_key(key)
                )));
            }
        }
        for (key, factory) in &other.factories {
            self.factories.insert(key.clone(), Arc::clone(factory));
        }
        Ok(())
    }

    /// Merges all factories from `other` into `self`, explicitly replacing colliding entries.
    pub fn merge_override(&mut self, other: &Self) {
        for (key, factory) in &other.factories {
            self.factories.insert(key.clone(), Arc::clone(factory));
        }
    }

    /// Looks up a registered factory by `(name, variant)`, returning `None` if absent.
    pub fn get(&self, name: &str, variant: Option<&str>) -> Option<Arc<dyn ProcessorFactory>> {
        let key = normalize_registry_key(name, variant).ok()?;
        self.factories.get(&key).map(Arc::clone)
    }

    /// Resolves a registered factory by `(name, variant)`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the key is invalid or not registered.
    pub fn resolve(&self, name: &str, variant: Option<&str>) -> Result<Arc<dyn ProcessorFactory>> {
        let key = normalize_registry_key(name, variant)?;
        self.factories.get(&key).map(Arc::clone).ok_or_else(|| {
            StanzaError::pipeline(format!(
                "processor factory '{}' is not registered",
                format_registry_key(&key)
            ))
        })
    }

    /// Returns `true` if a factory is registered for `(name, variant)`.
    pub fn contains(&self, name: &str, variant: Option<&str>) -> bool {
        self.get(name, variant).is_some()
    }

    /// Returns the total number of registered `(processor, variant)` entries.
    pub fn len(&self) -> usize {
        self.factories.len()
    }

    /// Returns `true` if no factories are registered.
    pub fn is_empty(&self) -> bool {
        self.factories.is_empty()
    }

    /// Returns the deterministic set of all distinct registered processor names.
    pub fn registered_processors(&self) -> BTreeSet<String> {
        self.factories
            .keys()
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Returns the deterministic set of all named variants registered for `name`.
    pub fn registered_variants(&self, name: &str) -> BTreeSet<String> {
        let Ok((normalized, _)) = normalize_registry_key(name, None) else {
            return BTreeSet::new();
        };
        self.factories
            .keys()
            .filter_map(|(proc_name, variant)| {
                if proc_name == &normalized {
                    variant.clone()
                } else {
                    None
                }
            })
            .collect()
    }

    /// Returns all registered named variants whose factories report
    /// [`ProcessorFactory::requires_model_download`] as `false`, grouped by processor name.
    ///
    /// Intended for unidirectional synchronization into layer-3
    /// [`stanza_resf_resources::ResourceRequest::with_external_variants`].
    pub fn non_download_variants(&self) -> BTreeMap<String, BTreeSet<String>> {
        let mut variants: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for ((proc_name, variant), factory) in &self.factories {
            if !factory.requires_model_download()
                && let Some(variant_name) = variant
            {
                variants
                    .entry(proc_name.clone())
                    .or_default()
                    .insert(variant_name.clone());
            }
        }
        variants
    }

    fn insert_unchecked(&mut self, factory: Arc<dyn ProcessorFactory>) {
        let key = (
            factory.name().trim().to_ascii_lowercase(),
            factory.variant().map(|v| v.trim().to_ascii_lowercase()),
        );
        self.factories.insert(key, factory);
    }
}

fn normalize_registry_key(name: &str, variant: Option<&str>) -> Result<RegistryKey> {
    let norm_name = normalize_segment(name, "processor")?;
    let norm_variant = match variant {
        Some(raw) => Some(normalize_segment(raw, "variant")?),
        None => None,
    };
    Ok((norm_name, norm_variant))
}

fn normalize_segment(raw: &str, label: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(StanzaError::pipeline(format!(
            "{label} name must not be empty"
        )));
    }
    if trimmed.chars().any(char::is_whitespace) || trimmed.chars().any(char::is_control) {
        return Err(StanzaError::pipeline(format!(
            "{label} name '{trimmed}' must not contain whitespace or control characters"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn format_registry_key(key: &RegistryKey) -> String {
    match &key.1 {
        Some(variant) => format!("{}/{variant}", key.0),
        None => key.0.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProcessorConfig;
    use crate::context::ProcessorContext;
    use crate::processor::Processor;
    use crate::requirements::Requirement;
    use stanza_resf_doc::Document;

    fn assert_send_sync<T: Send + Sync>() {}

    struct StubProcessor {
        name: &'static str,
        variant: Option<&'static str>,
        tag: &'static str,
        requires: Vec<Requirement>,
        provides: Vec<Requirement>,
    }

    impl Processor for StubProcessor {
        fn name(&self) -> &str {
            self.name
        }

        fn variant(&self) -> Option<&str> {
            self.variant
        }

        fn requires(&self) -> &[Requirement] {
            &self.requires
        }

        fn provides(&self) -> &[Requirement] {
            &self.provides
        }

        fn process(&self, doc: &mut Document) -> Result<()> {
            doc.set_lang(Some(self.tag.to_string()));
            Ok(())
        }
    }

    struct StubFactory {
        name: &'static str,
        variant: Option<&'static str>,
        tag: &'static str,
        needs_download: bool,
    }

    impl ProcessorFactory for StubFactory {
        fn name(&self) -> &str {
            self.name
        }

        fn variant(&self) -> Option<&str> {
            self.variant
        }

        fn requires_model_download(&self) -> bool {
            self.needs_download
        }

        fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            Ok(Vec::new())
        }

        fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            Ok(vec![Requirement::new(self.name)?])
        }

        fn build(
            &self,
            config: &ProcessorConfig,
            _ctx: &ProcessorContext,
        ) -> Result<Box<dyn Processor>> {
            Ok(Box::new(StubProcessor {
                name: self.name,
                variant: self.variant,
                tag: self.tag,
                requires: self.requires(config)?,
                provides: self.provides(config)?,
            }))
        }
    }

    #[test]
    fn registry_is_send_sync_and_default_loads_builtins() {
        assert_send_sync::<ProcessorRegistry>();

        let reg = ProcessorRegistry::default();
        assert_eq!(reg.len(), 2);
        assert!(reg.contains("tokenize", Some("pretokenized")));
        assert!(reg.contains("lemma", Some("identity")));
        assert!(!reg.contains("pos", None));

        let err = reg.resolve("pos", None).unwrap_err();
        assert_eq!(err.code(), "E301");

        let non_dl = reg.non_download_variants();
        assert!(non_dl["tokenize"].contains("pretokenized"));
        assert!(non_dl["lemma"].contains("identity"));
    }

    #[test]
    fn registry_rejects_duplicates_supports_override_and_atomic_merge() {
        let mut reg = ProcessorRegistry::empty();
        assert!(reg.is_empty());

        reg.register(StubFactory {
            name: "custom",
            variant: Some("v1"),
            tag: "first",
            needs_download: false,
        })
        .unwrap();

        let dup_err = reg
            .register(StubFactory {
                name: "custom",
                variant: Some("v1"),
                tag: "second",
                needs_download: false,
            })
            .unwrap_err();
        assert_eq!(dup_err.code(), "E301");

        let replaced = reg
            .register_override(StubFactory {
                name: "custom",
                variant: Some("v1"),
                tag: "second",
                needs_download: true,
            })
            .unwrap();
        assert!(replaced.is_some());
        // After overriding with needs_download = true, non_download_variants omits it.
        assert!(reg.non_download_variants().is_empty());

        let mut bundle = ProcessorRegistry::empty();
        bundle
            .register(StubFactory {
                name: "custom",
                variant: Some("v1"),
                tag: "third",
                needs_download: false,
            })
            .unwrap();
        bundle
            .register(StubFactory {
                name: "extra",
                variant: None,
                tag: "extra",
                needs_download: true,
            })
            .unwrap();

        // Atomic merge must fail without inserting `extra`.
        assert_eq!(reg.merge(&bundle).unwrap_err().code(), "E301");
        assert!(!reg.contains("extra", None));

        reg.merge_override(&bundle);
        assert!(reg.contains("extra", None));
        assert!(reg.registered_processors().contains("custom"));
        assert!(reg.registered_processors().contains("extra"));
        assert!(reg.registered_variants("custom").contains("v1"));
        assert!(reg.non_download_variants()["custom"].contains("v1"));

        let factory = reg.resolve("custom", Some("v1")).unwrap();
        let proc_obj = factory
            .build(
                &ProcessorConfig::new("custom"),
                &ProcessorContext::new("en"),
            )
            .unwrap();
        let mut doc = Document::default();
        proc_obj.process(&mut doc).unwrap();
        assert_eq!(doc.lang(), Some("third"));
    }
}
