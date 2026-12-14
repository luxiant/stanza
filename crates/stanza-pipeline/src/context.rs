//! Backend-neutral execution device specification and shared processor initialization context.

// DD:DQ-79 — Implements DeviceSpec and ProcessorContext with type-erased Send + Sync extension storage.
// DD:DQ-76 — Ensures Send + Sync contracts across context and shared extension containers.

use std::any::{Any, TypeId};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::error::{Result, StanzaError};
use stanza_resf_resources::resolver::ResolvedPipelineResources;

type ExtensionMap = BTreeMap<TypeId, Arc<dyn Any + Send + Sync>>;

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to DeviceSpec.
/// Backend-neutral execution device specification independent of any neural runtime crate.
///
/// Parses standard device strings (`"auto"`, `"cpu"`, `"cuda"`, `"cuda:0"`, `"metal"`) via
/// [`std::str::FromStr`] and maps cleanly onto layer-5 device requests.
///
/// # Thread Safety
///
/// `DeviceSpec` is `Clone + Send + Sync + Eq + Hash`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces stringly-typed `device` and boolean `use_gpu` flags with a typed enum while still
/// supporting `use_gpu` hints on [`crate::PipelineOptions`].
///
/// # Examples
///
/// ```rust
/// use std::str::FromStr;
/// use stanza_resf_pipeline::DeviceSpec;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let spec = DeviceSpec::from_str("cpu")?;
/// assert!(spec.is_cpu());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DeviceSpec {
    /// Automatically select the best available execution device at runtime.
    #[default]
    Auto,
    /// Force CPU execution.
    Cpu,
    /// Select a zero-indexed GPU accelerator device.
    Gpu(usize),
    /// Select a named backend-specific execution device (for example `"mps"`, `"metal"`, `"rocm:0"`).
    Named(String),
}

impl DeviceSpec {
    /// Returns `true` if this specification is [`DeviceSpec::Auto`].
    pub const fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Returns `true` if this specification is [`DeviceSpec::Cpu`].
    pub const fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }

    /// Returns `true` if this specification is [`DeviceSpec::Gpu`].
    pub const fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    /// Returns the zero-based GPU index when this specification is [`DeviceSpec::Gpu`].
    pub const fn gpu_index(&self) -> Option<usize> {
        match self {
            Self::Gpu(index) => Some(*index),
            _ => None,
        }
    }
}

impl fmt::Display for DeviceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cpu => f.write_str("cpu"),
            Self::Gpu(index) => write!(f, "gpu:{index}"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

impl FromStr for DeviceSpec {
    type Err = StanzaError;

    fn from_str(raw: &str) -> Result<Self> {
        let trimmed = raw.trim_matches([' ', '\t']);
        if trimmed.is_empty() {
            return Err(StanzaError::config(
                "device specification must not be empty",
            ));
        }
        if trimmed.chars().any(char::is_whitespace) || trimmed.chars().any(char::is_control) {
            return Err(StanzaError::config(format!(
                "device specification '{trimmed}' must not contain whitespace or control characters"
            )));
        }

        let normalized = trimmed.to_ascii_lowercase();
        match normalized.as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" | "cuda" => Ok(Self::Gpu(0)),
            _ => {
                if let Some(index_str) = normalized
                    .strip_prefix("gpu:")
                    .or_else(|| normalized.strip_prefix("cuda:"))
                {
                    if index_str.is_empty() || !index_str.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(StanzaError::config(format!(
                            "invalid GPU device index in '{raw}'"
                        )));
                    }
                    let index = index_str.parse::<usize>().map_err(|_| {
                        StanzaError::config(format!("GPU device index out of range in '{raw}'"))
                    })?;
                    return Ok(Self::Gpu(index));
                }
                Ok(Self::Named(normalized))
            }
        }
    }
}

/// Shared initialization context passed to [`crate::ProcessorFactory::build`].
///
/// Cloning a [`ProcessorContext`] shares the underlying type-erased extension storage so
/// higher layers (such as layer-5 shared embedding caches) can exchange resources across
/// processors without introducing upward crate dependencies.
#[derive(Clone)]
#[non_exhaustive]
pub struct ProcessorContext {
    lang: String,
    device: DeviceSpec,
    resources: Option<ResolvedPipelineResources>,
    model_dir: Option<PathBuf>,
    extensions: Arc<RwLock<ExtensionMap>>,
}

impl fmt::Debug for ProcessorContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let extension_count = self.extensions.read().map(|guard| guard.len()).ok();
        f.debug_struct("ProcessorContext")
            .field("lang", &self.lang)
            .field("device", &self.device)
            .field("has_resources", &self.resources.is_some())
            .field("model_dir", &self.model_dir)
            .field("extension_count", &extension_count)
            .finish()
    }
}

impl ProcessorContext {
    /// Creates a new [`ProcessorContext`] for `lang` with [`DeviceSpec::Auto`] and an empty
    /// shared extension store.
    pub fn new(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            device: DeviceSpec::Auto,
            resources: None,
            model_dir: None,
            extensions: Arc::new(RwLock::new(BTreeMap::new())),
        }
    }

    /// Sets the pipeline language identifier while preserving the shared extension store.
    pub fn with_lang(mut self, lang: impl Into<String>) -> Self {
        self.lang = lang.into();
        self
    }

    /// Sets the target [`DeviceSpec`].
    pub fn with_device(mut self, device: DeviceSpec) -> Self {
        self.device = device;
        self
    }

    /// Attaches resolved layer-3 pipeline resources to this context.
    pub fn with_resources(mut self, resources: ResolvedPipelineResources) -> Self {
        self.resources = Some(resources);
        self
    }

    /// Replaces or clears resolved layer-3 pipeline resources on this context.
    pub fn with_optional_resources(mut self, resources: Option<ResolvedPipelineResources>) -> Self {
        self.resources = resources;
        self
    }

    /// Sets the local model directory associated with this pipeline.
    pub fn with_model_dir(mut self, model_dir: impl Into<PathBuf>) -> Self {
        self.model_dir = Some(model_dir.into());
        self
    }

    /// Replaces or clears the local model directory associated with this pipeline.
    pub fn with_optional_model_dir(mut self, model_dir: Option<PathBuf>) -> Self {
        self.model_dir = model_dir;
        self
    }

    /// Returns the pipeline language identifier.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the configured [`DeviceSpec`].
    pub fn device(&self) -> &DeviceSpec {
        &self.device
    }

    /// Returns the attached [`ResolvedPipelineResources`], if present.
    pub fn resources(&self) -> Option<&ResolvedPipelineResources> {
        self.resources.as_ref()
    }

    /// Returns the local model directory path, if configured.
    pub fn model_dir(&self) -> Option<&Path> {
        self.model_dir.as_deref()
    }

    /// Retrieves a previously inserted shared extension of type `T`, if present.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the internal extension lock is poisoned.
    pub fn get_extension<T: Any + Send + Sync>(&self) -> Result<Option<Arc<T>>> {
        let guard = self.extensions.read().map_err(|_| {
            StanzaError::pipeline("processor context extension storage lock poisoned")
        })?;
        let Some(entry) = guard.get(&TypeId::of::<T>()) else {
            return Ok(None);
        };
        let cloned = Arc::clone(entry);
        drop(guard);
        downcast_extension::<T>(cloned).map(Some)
    }

    /// Inserts or replaces a shared extension of type `T`, returning any previous value.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the internal extension lock is poisoned.
    pub fn insert_extension<T: Any + Send + Sync>(&self, value: Arc<T>) -> Result<Option<Arc<T>>> {
        let erased: Arc<dyn Any + Send + Sync> = value;
        let mut guard = self.extensions.write().map_err(|_| {
            StanzaError::pipeline("processor context extension storage lock poisoned")
        })?;
        let previous = guard.insert(TypeId::of::<T>(), erased);
        drop(guard);
        match previous {
            Some(prev) => downcast_extension::<T>(prev).map(Some),
            None => Ok(None),
        }
    }

    /// Returns an existing extension of type `T`, or initializes and stores it using `init`.
    ///
    /// `init` runs outside the storage write lock so re-entrant lookups of other extension types
    /// cannot deadlock. If another thread races to insert `T` concurrently, the already-stored
    /// instance is returned.
    ///
    /// # Errors
    ///
    /// Propagates errors from `init`, or returns [`StanzaError::Pipeline`] (`E301`) if the
    /// internal extension lock is poisoned.
    pub fn get_or_try_init_extension<T, F>(&self, init: F) -> Result<Arc<T>>
    where
        T: Any + Send + Sync,
        F: FnOnce() -> Result<T>,
    {
        if let Some(existing) = self.get_extension::<T>()? {
            return Ok(existing);
        }

        let created: Arc<dyn Any + Send + Sync> = Arc::new(init()?);
        let mut guard = self.extensions.write().map_err(|_| {
            StanzaError::pipeline("processor context extension storage lock poisoned")
        })?;
        let stored = guard
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Arc::clone(&created));
        let result = Arc::clone(stored);
        drop(guard);
        downcast_extension::<T>(result)
    }

    /// Returns the number of distinct extension types currently registered in this context.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Pipeline`] (`E301`) if the internal extension lock is poisoned.
    pub fn extension_count(&self) -> Result<usize> {
        let guard = self.extensions.read().map_err(|_| {
            StanzaError::pipeline("processor context extension storage lock poisoned")
        })?;
        Ok(guard.len())
    }
}

fn downcast_extension<T: Any + Send + Sync>(value: Arc<dyn Any + Send + Sync>) -> Result<Arc<T>> {
    value
        .downcast::<T>()
        .map_err(|_| StanzaError::pipeline("processor context extension type mismatch"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn context_types_are_send_and_sync() {
        assert_send_sync::<DeviceSpec>();
        assert_send_sync::<ProcessorContext>();
    }

    #[test]
    fn device_spec_parses_displays_and_round_trips() {
        assert_eq!(DeviceSpec::default(), DeviceSpec::Auto);
        assert!("auto".parse::<DeviceSpec>().unwrap().is_auto());
        assert!("  CPU  ".parse::<DeviceSpec>().unwrap().is_cpu());
        assert_eq!("gpu".parse::<DeviceSpec>().unwrap(), DeviceSpec::Gpu(0));
        assert_eq!("CUDA".parse::<DeviceSpec>().unwrap(), DeviceSpec::Gpu(0));
        assert_eq!("gpu:2".parse::<DeviceSpec>().unwrap(), DeviceSpec::Gpu(2));
        assert_eq!("cuda:3".parse::<DeviceSpec>().unwrap(), DeviceSpec::Gpu(3));
        assert_eq!(DeviceSpec::Gpu(3).gpu_index(), Some(3));
        assert_eq!(
            "MPS".parse::<DeviceSpec>().unwrap(),
            DeviceSpec::Named("mps".to_string())
        );
        assert_eq!(
            "rocm:0".parse::<DeviceSpec>().unwrap(),
            DeviceSpec::Named("rocm:0".to_string())
        );

        let canonical_cases = [
            (DeviceSpec::Auto, "auto"),
            (DeviceSpec::Cpu, "cpu"),
            (DeviceSpec::Gpu(0), "gpu:0"),
            (DeviceSpec::Gpu(4), "gpu:4"),
            (DeviceSpec::Named("metal".to_string()), "metal"),
        ];
        for (spec, expected_str) in canonical_cases {
            assert_eq!(spec.to_string(), expected_str);
            assert_eq!(expected_str.parse::<DeviceSpec>().unwrap(), spec);
        }

        for invalid in [
            "", "   ", "gpu:", "cuda:", "gpu:-1", "cuda:abc", "gpu:+1", "cpu 0", "mps\n", "mps\0",
        ] {
            let err = invalid.parse::<DeviceSpec>().unwrap_err();
            assert_eq!(err.code(), "E005", "expected E005 for {invalid:?}");
        }
    }

    #[test]
    fn processor_context_shares_extensions_across_clones_and_supports_lazy_init() {
        #[derive(Debug, PartialEq, Eq)]
        struct DummyCache {
            tag: String,
        }

        let ctx = ProcessorContext::new("en")
            .with_device(DeviceSpec::Cpu)
            .with_model_dir("/tmp/models");
        let cloned = ctx.clone();

        assert_eq!(ctx.lang(), "en");
        assert_eq!(ctx.device(), &DeviceSpec::Cpu);
        assert_eq!(ctx.model_dir(), Some(Path::new("/tmp/models")));
        assert!(ctx.resources().is_none());
        assert!(ctx.get_extension::<DummyCache>().unwrap().is_none());

        let init_calls = AtomicUsize::new(0);
        let first = ctx
            .get_or_try_init_extension(|| {
                init_calls.fetch_add(1, Ordering::SeqCst);
                Ok(DummyCache {
                    tag: "shared".to_string(),
                })
            })
            .unwrap();
        let second = cloned
            .get_or_try_init_extension(|| {
                init_calls.fetch_add(1, Ordering::SeqCst);
                Ok(DummyCache {
                    tag: "should-not-run".to_string(),
                })
            })
            .unwrap();

        assert_eq!(init_calls.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(second.tag, "shared");
        assert_eq!(ctx.extension_count().unwrap(), 1);

        let replaced = cloned
            .insert_extension(Arc::new(DummyCache {
                tag: "updated".to_string(),
            }))
            .unwrap();
        assert_eq!(replaced.unwrap().tag, "shared");
        assert_eq!(
            ctx.get_extension::<DummyCache>().unwrap().unwrap().tag,
            "updated"
        );

        let err = ctx
            .get_or_try_init_extension::<u64, _>(|| Err(StanzaError::pipeline("init failed")))
            .unwrap_err();
        assert_eq!(err.code(), "E301");
        assert!(ctx.get_extension::<u64>().unwrap().is_none());
    }
}
