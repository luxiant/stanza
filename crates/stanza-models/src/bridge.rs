//! Unidirectional layer-4 to layer-5 bridge utilities.
//!
//! Connects layer-4 [`DeviceSpec`], [`ProcessorContext`], and [`ProcessorConfig`]
//! contracts to layer-5 [`DeviceRequest`], [`ComputeDevice`], and [`FoundationCache`]
//! without introducing upward or cyclic crate dependencies.

// DD:DQ-137 — Bridges layer-4 DeviceSpec, ProcessorContext, and ProcessorConfig to layer-5 ComputeDevice and FoundationCache.
// DD:DQ-103 — Enforces explicit accelerator failure (E402) instead of silent CPU fallback.

use std::path::PathBuf;
use std::sync::Arc;

use stanza_infra::{Result, StanzaError};
use stanza_nn::{ComputeDevice, DeviceRequest, FoundationCache};
use stanza_pipeline::{DeviceSpec, ProcessorConfig, ProcessorContext};

/// Converts a layer-4 [`DeviceSpec`] into a layer-5 [`DeviceRequest`].
///
/// [`DeviceSpec::Gpu`] maps to [`DeviceRequest::Cuda`] when the `cuda` feature is enabled
/// or [`DeviceRequest::Metal`] when only the `metal` feature is enabled. When no GPU
/// accelerator feature is compiled in, explicit GPU requests fail immediately with
/// [`StanzaError::Device`] (`E402`) rather than silently falling back to CPU.
pub fn device_spec_to_request(spec: &DeviceSpec) -> Result<DeviceRequest> {
    match spec {
        DeviceSpec::Auto => Ok(DeviceRequest::Auto),
        DeviceSpec::Cpu => Ok(DeviceRequest::Cpu),
        DeviceSpec::Gpu(index) => map_gpu_index_to_request(*index),
        DeviceSpec::Named(name) => name.parse::<DeviceRequest>(),
        other => Err(StanzaError::device(format!(
            "unsupported device specification '{other}'"
        ))),
    }
}

#[cfg(feature = "cuda")]
fn map_gpu_index_to_request(index: usize) -> Result<DeviceRequest> {
    Ok(DeviceRequest::Cuda(index))
}

#[cfg(all(not(feature = "cuda"), feature = "metal"))]
fn map_gpu_index_to_request(index: usize) -> Result<DeviceRequest> {
    Ok(DeviceRequest::Metal(index))
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
fn map_gpu_index_to_request(index: usize) -> Result<DeviceRequest> {
    Err(StanzaError::device(format!(
        "GPU device gpu:{index} requested, but neither 'cuda' nor 'metal' accelerator feature is enabled"
    )))
}

/// Resolves a layer-4 [`DeviceSpec`] directly into an active layer-5 [`ComputeDevice`].
pub fn resolve_compute_device(spec: &DeviceSpec) -> Result<ComputeDevice> {
    let request = device_spec_to_request(spec)?;
    ComputeDevice::resolve(request)
}

/// Retrieves or lazily initializes the single shared [`FoundationCache`] stored inside `context`.
///
/// All processors sharing the same [`ProcessorContext`] (or clones of it) receive the exact
/// same `Arc<FoundationCache>` instance, avoiding duplicate loading of `Pretrain` and `CharLm`.
pub fn foundation_cache_from_context(context: &ProcessorContext) -> Result<Arc<FoundationCache>> {
    context.get_or_try_init_extension(|| Ok(FoundationCache::new()))
}

/// Extracts the primary model artifact path from `config`.
///
/// Prefers an explicit `"model_path"` option when provided, falling back to the first entry
/// in [`ProcessorConfig::model_paths`]. Returns [`StanzaError::Model`] (`E406`) if neither
/// is present.
pub fn primary_model_path(config: &ProcessorConfig) -> Result<PathBuf> {
    if let Some(path) = config.get_path("model_path")? {
        return Ok(path.to_path_buf());
    }
    if let Some(first) = config.model_paths().first() {
        return Ok(first.clone());
    }
    Err(StanzaError::model(
        config.processor(),
        "missing primary model path in processor configuration",
    ))
}

/// Extracts an optional primary model artifact path from `config`.
pub fn optional_model_path(config: &ProcessorConfig) -> Result<Option<PathBuf>> {
    if let Some(path) = config.get_path("model_path")? {
        return Ok(Some(path.to_path_buf()));
    }
    Ok(config.model_paths().first().cloned())
}

/// Extracts an auxiliary dependency path (such as `"pretrain"`, `"forward_charlm"`,
/// or `"backward_charlm"`) from `config`.
///
/// Checks the explicit option key first (for example `"pretrain_path"`), then exact
/// dependency key lookup, and finally deterministic prefix matching `"<dep_key>/"`
/// for disambiguated multi-package dependencies.
pub fn dependency_path(
    config: &ProcessorConfig,
    dep_key: &str,
    option_key: &str,
) -> Result<Option<PathBuf>> {
    if let Some(path) = config.get_path(option_key)? {
        return Ok(Some(path.to_path_buf()));
    }
    if let Some(path) = config.dependency(dep_key) {
        return Ok(Some(path.to_path_buf()));
    }
    let prefix = format!("{dep_key}/");
    for (key, path) in config.dependencies() {
        if key.starts_with(&prefix) {
            return Ok(Some(path.clone()));
        }
    }
    Ok(None)
}

/// Extracts the optional pretrained word vector path (`"pretrain"` / `"pretrain_path"`).
pub fn pretrain_path(config: &ProcessorConfig) -> Result<Option<PathBuf>> {
    dependency_path(config, "pretrain", "pretrain_path")
}

/// Extracts the optional forward character LM path (`"forward_charlm"` / `"forward_charlm_path"`).
pub fn forward_charlm_path(config: &ProcessorConfig) -> Result<Option<PathBuf>> {
    dependency_path(config, "forward_charlm", "forward_charlm_path")
}

/// Extracts the optional backward character LM path (`"backward_charlm"` / `"backward_charlm_path"`).
pub fn backward_charlm_path(config: &ProcessorConfig) -> Result<Option<PathBuf>> {
    dependency_path(config, "backward_charlm", "backward_charlm_path")
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_nn::DeviceKind;

    #[test]
    fn device_spec_cpu_and_auto_resolve_cleanly() {
        assert_eq!(
            device_spec_to_request(&DeviceSpec::Auto).unwrap(),
            DeviceRequest::Auto
        );
        assert_eq!(
            device_spec_to_request(&DeviceSpec::Cpu).unwrap(),
            DeviceRequest::Cpu
        );
        let dev = resolve_compute_device(&DeviceSpec::Cpu).unwrap();
        assert_eq!(dev.kind(), DeviceKind::Cpu);
    }

    #[test]
    fn explicit_gpu_does_not_silently_fallback_to_cpu() {
        let gpu_spec = DeviceSpec::Gpu(0);
        let result = resolve_compute_device(&gpu_spec);
        if cfg!(not(any(feature = "cuda", feature = "metal"))) {
            let err = result.expect_err("GPU request must fail without accelerator feature");
            assert_eq!(err.code(), "E402");
        }

        let mps_spec = DeviceSpec::Named("mps".to_string());
        assert_eq!(
            device_spec_to_request(&mps_spec).unwrap(),
            DeviceRequest::Metal(0)
        );
        if cfg!(not(feature = "metal")) {
            let err =
                resolve_compute_device(&mps_spec).expect_err("mps must fail without metal feature");
            assert_eq!(err.code(), "E402");
        }
    }

    #[test]
    fn foundation_cache_is_shared_across_cloned_contexts() {
        let ctx_a = ProcessorContext::new("en");
        let ctx_b = ctx_a.clone();
        let cache_a = foundation_cache_from_context(&ctx_a).unwrap();
        let cache_b = foundation_cache_from_context(&ctx_b).unwrap();
        assert!(Arc::ptr_eq(&cache_a, &cache_b));
        assert_eq!(cache_a.stats().unwrap().total_entries, 0);
    }

    #[test]
    fn model_and_dependency_path_extraction_prefers_explicit_options() {
        let missing = ProcessorConfig::new("pos");
        let err = primary_model_path(&missing).expect_err("missing path must fail with E406");
        assert_eq!(err.code(), "E406");

        let config = ProcessorConfig::new("pos")
            .with_model_path("/models/en/pos/ewt.pt")
            .with_dependency("pretrain/ewt", "/models/en/pretrain/ewt.pt")
            .with_dependency("forward_charlm", "/models/en/forward_charlm/1billion.pt")
            .with_option("backward_charlm_path", "/override/backward.pt");

        assert_eq!(
            primary_model_path(&config).unwrap(),
            PathBuf::from("/models/en/pos/ewt.pt")
        );
        assert_eq!(
            pretrain_path(&config).unwrap(),
            Some(PathBuf::from("/models/en/pretrain/ewt.pt"))
        );
        assert_eq!(
            forward_charlm_path(&config).unwrap(),
            Some(PathBuf::from("/models/en/forward_charlm/1billion.pt"))
        );
        assert_eq!(
            backward_charlm_path(&config).unwrap(),
            Some(PathBuf::from("/override/backward.pt"))
        );
    }
}
