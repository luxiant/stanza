//! Unidirectional layer-4 to layer-5 bridge utilities and local Hugging Face / LoRA
//! contextual embedder loader (`DQ-137`, `DQ-150`).
//!
//! Connects layer-4 [`DeviceSpec`], [`ProcessorContext`], and [`ProcessorConfig`]
//! contracts to layer-5 [`DeviceRequest`], [`ComputeDevice`], [`FoundationCache`],
//! [`stanza_nn::TransformerEncoder`], and [`LoraAdapter`] without introducing upward or cyclic
//! crate dependencies.

// DD:DQ-137 — Bridges layer-4 DeviceSpec, ProcessorContext, and ProcessorConfig to layer-5 ComputeDevice and FoundationCache.
// DD:DQ-103 — Enforces explicit accelerator failure (E402) instead of silent CPU fallback.
// DD:DQ-150 — Loads local Hugging Face backbones into FoundationCache and isolates PEFT 'bert_lora' adapters from shared bases.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    CacheKey, Checkpoint, CheckpointLoadOptions, CheckpointValue, ComputeDevice,
    ContextualEmbedder, DEFAULT_SLIDING_WINDOW_OVERLAP, DeterministicRng, DeviceRequest,
    FoundationCache, LayerMix, LayerMixMode, LoraAdapter, LoraConfig, SlidingWindowConfig,
    SubwordPoolingStrategy, SubwordTokenizer, Tensor, TransformerEmbedder, normalize_lora_key,
};
use stanza_pipeline::{DeviceSpec, ProcessorConfig, ProcessorContext};

use crate::common::load_model_bundle;
use crate::subword::HfSubwordTokenizer;
use crate::subword::hf_loader::load_hf_transformer_encoder;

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
/// same `Arc<FoundationCache>` instance, avoiding duplicate loading of `Pretrain`, `CharLm`,
/// and [`ContextualEmbedder`] backbones.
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

/// Extracts an optional local Hugging Face model directory path from `config`
/// (`"bert_model_path"`, `"bert_model_dir"`, or `"bert_model"` when it points to a directory).
pub fn bert_model_dir_from_config(config: &ProcessorConfig) -> Result<Option<PathBuf>> {
    if let Some(path) = config.get_path("bert_model_path")? {
        return Ok(Some(path.to_path_buf()));
    }
    if let Some(path) = config.get_path("bert_model_dir")? {
        return Ok(Some(path.to_path_buf()));
    }
    if let Some(path) = config.get_path("bert_model")? {
        return Ok(Some(path.to_path_buf()));
    }
    dependency_path(config, "bert_model", "bert_model_path")
}

/// Loads a standalone local Hugging Face directory (`config.json`, `tokenizer.json`,
/// and `model.safetensors` / `pytorch_model.bin` / `pytorch_model.pt`) as an
/// [`Arc<dyn ContextualEmbedder>`] without mutating any shared cache (`DQ-150`).
pub fn load_transformer_embedder(
    model_dir: impl AsRef<Path>,
    bert_hidden_layers: Option<usize>,
    device: &ComputeDevice,
) -> Result<Arc<dyn ContextualEmbedder>> {
    load_transformer_embedder_with_lora(model_dir, None, bert_hidden_layers, device)
}

/// Loads a fresh independent [`TransformerEmbedder`] from `model_dir`, optionally attaching
/// and merging `lora_adapter` into this isolated encoder instance so no shared base encoder
/// is ever modified (`DQ-150`).
pub fn load_transformer_embedder_with_lora(
    model_dir: impl AsRef<Path>,
    lora_adapter: Option<&LoraAdapter>,
    bert_hidden_layers: Option<usize>,
    device: &ComputeDevice,
) -> Result<Arc<dyn ContextualEmbedder>> {
    // DD:DQ-150 — Builds an isolated TransformerEncoder when applying LoRA merge_lora so shared bases stay untouched.
    let dir_ref = model_dir.as_ref();
    let tokenizer_path = dir_ref.join("tokenizer.json");
    let tokenizer: Arc<dyn SubwordTokenizer> =
        Arc::new(HfSubwordTokenizer::from_file(&tokenizer_path)?);
    let (store, mut encoder, spec) = load_hf_transformer_encoder(dir_ref, device)?;

    if let Some(adapter) = lora_adapter {
        let mut rng = DeterministicRng::from_u64(0);
        let adapted = encoder.attach_lora(&store.scope(""), adapter.config(), &mut rng)?;
        if adapted == 0 {
            return Err(StanzaError::model(
                "bridge",
                "LoRA adapter target_modules matched zero projections in TransformerEncoder",
            ));
        }
        adapter.load_into_store(&store, "", false)?;
        let _merged = encoder.merge_lora()?;
    }

    let max_layers = spec.config.num_hidden_layers + 1;
    let mix_mode = match bert_hidden_layers {
        Some(k) if k > 0 => LayerMixMode::MeanLastK(k.min(max_layers)),
        _ => LayerMixMode::LastLayer,
    };
    let layer_mix = LayerMix::new(&store.scope("_layer_mix"), mix_mode)?;

    let model_name = dir_ref
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&spec.model_type)
        .to_string();
    let max_pos = spec.config.max_position_embeddings;
    let window = if max_pos > 1 {
        let overlap = DEFAULT_SLIDING_WINDOW_OVERLAP.min(max_pos - 1);
        Some(SlidingWindowConfig::new(max_pos, overlap))
    } else {
        None
    };

    let embedder = TransformerEmbedder::new(model_name, encoder, tokenizer, layer_mix)
        .with_pooling(SubwordPoolingStrategy::Last)
        .with_sliding_window(window)?;
    Ok(Arc::new(embedder))
}

/// Retrieves or lazily loads a [`ContextualEmbedder`] from `cache` for local Hugging Face
/// directory `model_dir` (`DQ-150`).
///
/// - When `lora_checkpoint_path` is `None`, shares the base encoder across all processors
///   via a deterministic cache key derived from `canonicalize(model_dir)`.
/// - When `lora_checkpoint_path` is `Some(lora_path)`, isolates the LoRA-merged encoder under
///   the composite cache key `(canonical_model_dir, canonical_lora_path)` so that merging LoRA
///   weights never contaminates the shared base encoder.
pub fn get_or_load_contextual_embedder(
    cache: &FoundationCache,
    model_dir: impl AsRef<Path>,
    lora_checkpoint_path: Option<&Path>,
    lora_config_override: Option<&LoraConfig>,
    bert_hidden_layers: Option<usize>,
    device: &ComputeDevice,
) -> Result<Arc<dyn ContextualEmbedder>> {
    // DD:DQ-150 — Isolates PEFT 'bert_lora' backbones under composite (model_dir, lora_checkpoint_path) cache keys.
    let dir_ref = model_dir.as_ref();
    let canon_dir = canonical_display(dir_ref);
    let mix_tag = bert_hidden_layers.unwrap_or(0);

    match lora_checkpoint_path {
        None => {
            let key = CacheKey::from_identifier(format!("hf:{canon_dir}|mix={mix_tag}"), device);
            cache.get_or_load_embedder(key, || {
                load_transformer_embedder(dir_ref, bert_hidden_layers, device)
            })
        }
        Some(lora_path) => {
            let canon_lora = canonical_display(lora_path);
            let key = CacheKey::from_identifier(
                format!("hf:{canon_dir}|lora={canon_lora}|mix={mix_tag}"),
                device,
            );
            let load_opts = CheckpointLoadOptions::new().with_device(device.clone());
            let cfg_clone = lora_config_override.cloned();
            cache.get_or_load_embedder(key, || {
                let adapter =
                    load_lora_adapter_from_path(lora_path, device, &load_opts, cfg_clone.as_ref())?;
                load_transformer_embedder_with_lora(
                    dir_ref,
                    adapter.as_ref(),
                    bert_hidden_layers,
                    device,
                )
            })
        }
    }
}

/// Extracts an optional [`LoraAdapter`] from a model checkpoint file or safetensors bundle.
///
/// Supports PyTorch `.pt` top-level `"bert_lora"` dictionaries, nested `"bert_lora."`-prefixed
/// tensors inside canonical safetensors bundles or `'params'` wrappers, and sibling
/// `bert_lora.safetensors` files inside a bundle directory.
pub fn load_lora_adapter_from_path(
    path: impl AsRef<Path>,
    device: &ComputeDevice,
    options: &CheckpointLoadOptions,
    config_override: Option<&LoraConfig>,
) -> Result<Option<LoraAdapter>> {
    let path_ref = path.as_ref();
    if path_ref.is_dir() {
        let sibling = path_ref.join("bert_lora.safetensors");
        if sibling.is_file() {
            let ckpt = load_model_bundle(&sibling, device, options)?;
            let tensors = ckpt.tensors.clone();
            return build_lora_adapter_from_tensors(tensors, &ckpt, config_override).map(Some);
        }
        let ckpt = load_model_bundle(path_ref, device, options)?;
        return extract_prefixed_lora_from_checkpoint(&ckpt, config_override);
    }

    // PyTorch `.pt` or single safetensors file: try top-level "bert_lora" first, then prefix scan.
    let ckpt = load_model_bundle(path_ref, device, options)?;
    if let Some(adapter) = extract_prefixed_lora_from_checkpoint(&ckpt, config_override)? {
        return Ok(Some(adapter));
    }
    let has_lora_extra = matches!(
        ckpt.metadata.extras.get("bert_lora"),
        Some(val) if !matches!(val, CheckpointValue::Null)
    );
    if !has_lora_extra {
        return Ok(None);
    }
    let lora_opts = options.clone().with_top_level_key("bert_lora");
    let lora_ckpt = load_model_bundle(path_ref, device, &lora_opts)?;
    build_lora_adapter_from_tensors(lora_ckpt.tensors, &ckpt, config_override).map(Some)
}

/// Extracts `"bert_lora.*"`-prefixed tensors already loaded inside `ckpt`.
pub(crate) fn extract_prefixed_lora_from_checkpoint(
    ckpt: &Checkpoint,
    config_override: Option<&LoraConfig>,
) -> Result<Option<LoraAdapter>> {
    let mut lora_tensors = BTreeMap::new();
    for (k, v) in &ckpt.tensors {
        if let Some(rest) = k.strip_prefix("bert_lora.") {
            lora_tensors.insert(normalize_lora_key(rest), v.clone());
        }
    }
    if lora_tensors.is_empty() {
        return Ok(None);
    }
    build_lora_adapter_from_tensors(lora_tensors, ckpt, config_override).map(Some)
}

fn build_lora_adapter_from_tensors(
    raw_tensors: BTreeMap<String, Tensor>,
    meta_ckpt: &Checkpoint,
    config_override: Option<&LoraConfig>,
) -> Result<LoraAdapter> {
    let mut normalized = BTreeMap::new();
    for (k, v) in raw_tensors {
        normalized.insert(normalize_lora_key(&k), v);
    }
    let cfg = match config_override {
        Some(c) => c.clone(),
        None => infer_lora_config(&normalized, meta_ckpt),
    };
    LoraAdapter::new(cfg, normalized)
}

/// Infers [`LoraConfig`] from checkpoint metadata (`lora_rank`, `lora_alpha`, `lora_dropout`,
/// `lora_target_modules`) and tensor shapes (`lora_A.weight` dim 0).
pub(crate) fn infer_lora_config(
    tensors: &BTreeMap<String, Tensor>,
    ckpt: &Checkpoint,
) -> LoraConfig {
    let mut cfg = LoraConfig::default();
    if let Some(CheckpointValue::Int(r)) = ckpt.metadata.config.get("lora_rank")
        && *r > 0
    {
        cfg = cfg.with_rank(*r as usize);
    } else if let Some((_, t)) = tensors
        .iter()
        .find(|(k, _)| k.ends_with(".lora_A.weight") || k.ends_with(".lora_A"))
        && let Some(&r) = t.dims().first()
        && r > 0
    {
        cfg = cfg.with_rank(r);
    }
    match ckpt.metadata.config.get("lora_alpha") {
        Some(CheckpointValue::Float(a)) if a.is_finite() && *a > 0.0 => {
            cfg = cfg.with_alpha(*a);
        }
        Some(CheckpointValue::Int(a)) if *a > 0 => {
            cfg = cfg.with_alpha(*a as f64);
        }
        _ => {}
    }
    if let Some(CheckpointValue::Float(d)) = ckpt.metadata.config.get("lora_dropout")
        && d.is_finite()
        && (0.0..1.0).contains(d)
    {
        cfg = cfg.with_dropout(*d);
    }
    if let Some(CheckpointValue::List(items)) = ckpt.metadata.config.get("lora_target_modules") {
        let targets: Vec<String> = items
            .iter()
            .filter_map(|v| match v {
                CheckpointValue::String(s) if !s.trim().is_empty() => Some(s.clone()),
                _ => None,
            })
            .collect();
        if !targets.is_empty() {
            cfg = cfg.with_target_modules(targets);
        }
    }
    cfg
}

/// Resolves an optional local Hugging Face model directory from `config` or checkpoint metadata.
pub(crate) fn resolve_hf_model_dir(
    config: &ProcessorConfig,
    ckpt: &Checkpoint,
) -> Result<Option<PathBuf>> {
    if let Some(p) = bert_model_dir_from_config(config)? {
        return Ok(Some(p));
    }
    if let Some(CheckpointValue::String(s)) = ckpt.metadata.config.get("bert_model")
        && !s.trim().is_empty()
    {
        let candidate = PathBuf::from(s);
        if candidate.is_dir() {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

/// Resolves an optional [`ContextualEmbedder`] for a processor checkpoint by checking
/// `config` (`bert_model_path` / `bert_model_dir` / `bert_model`) and falling back to
/// the checkpoint's `bert_model` path when it points to an existing local directory.
pub(crate) fn resolve_contextual_embedder_for_processor(
    config: &ProcessorConfig,
    cache: &FoundationCache,
    model_path: &Path,
    ckpt: &Checkpoint,
    device: &ComputeDevice,
) -> Result<Option<Arc<dyn ContextualEmbedder>>> {
    let Some(model_dir) = resolve_hf_model_dir(config, ckpt)? else {
        return Ok(None);
    };

    let bert_hidden_layers = match ckpt.metadata.config.get("bert_hidden_layers") {
        Some(CheckpointValue::Int(n)) if *n > 0 => Some(*n as usize),
        _ => None,
    };
    let has_lora = matches!(
        ckpt.metadata.extras.get("bert_lora"),
        Some(val) if !matches!(val, CheckpointValue::Null)
    ) || ckpt.tensors.keys().any(|k| k.starts_with("bert_lora."))
        || (model_path.is_dir() && model_path.join("bert_lora.safetensors").is_file());

    let lora_path = if has_lora { Some(model_path) } else { None };
    let embedder = get_or_load_contextual_embedder(
        cache,
        &model_dir,
        lora_path,
        None,
        bert_hidden_layers,
        device,
    )?;
    Ok(Some(embedder))
}

fn canonical_display(path: &Path) -> String {
    std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_nn::{
        CheckpointFormat, CheckpointMetadata, DType, DeviceKind, ExecutionMode, ParamStore,
        TransformerConfig, TransformerEncoder, save_safetensors,
    };

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_bridge_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_tiny_hf_dir(dir: &Path, model_type: &str) {
        let is_roberta = model_type == "roberta";
        let pad_id = if is_roberta { 1 } else { 0 };
        let cfg_json = format!(
            r#"{{
                "model_type": "{model_type}",
                "vocab_size": 16,
                "hidden_size": 8,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "intermediate_size": 16,
                "max_position_embeddings": 32,
                "type_vocab_size": {},
                "pad_token_id": {pad_id},
                "hidden_dropout_prob": 0.0,
                "attention_probs_dropout_prob": 0.0
            }}"#,
            if is_roberta { 1 } else { 2 }
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let tok_json = r#"{
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0,
                    "<pad>": 1,
                    "[CLS]": 2,
                    "[SEP]": 3,
                    "[UNK]": 4,
                    "hello": 5,
                    "world": 6,
                    "-": 7
                }
            },
            "post_processor": {
                "type": "BertProcessing",
                "cls": ["[CLS]", 2],
                "sep": ["[SEP]", 3]
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev, DType::F32);
        let mut rng = DeterministicRng::from_u64(42);
        let mut tcfg = TransformerConfig::new(16, 8, 2, 2, 16, 32)
            .with_pad_token_id(pad_id)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        if is_roberta {
            tcfg = tcfg.with_type_vocab_size(1).with_position_offset(2);
        }
        let _enc = TransformerEncoder::new(&store.scope(""), tcfg, &mut rng).unwrap();
        let mut prefixed = BTreeMap::new();
        for (k, v) in store.export_tensors().unwrap() {
            prefixed.insert(format!("{model_type}.{k}"), v);
        }
        save_safetensors(
            dir.join("model.safetensors"),
            &prefixed,
            &CheckpointMetadata::new(),
        )
        .unwrap();
    }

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

    #[test]
    fn local_hf_loader_shares_base_and_isolates_bert_lora_without_pollution() {
        let hf_dir = temp_dir("hf_bert");
        write_tiny_hf_dir(&hf_dir, "bert");

        let dev = ComputeDevice::cpu();
        let cache = FoundationCache::new();
        let base_a =
            get_or_load_contextual_embedder(&cache, &hf_dir, None, None, Some(2), &dev).unwrap();
        let base_b =
            get_or_load_contextual_embedder(&cache, &hf_dir, None, None, Some(2), &dev).unwrap();
        assert!(Arc::ptr_eq(&base_a, &base_b));

        let sent = vec![vec!["Hello".to_string(), "world".to_string()]];
        let base_before = base_a.embed_sentences(&sent, ExecutionMode::Eval).unwrap()[0]
            .to_vec_f32()
            .unwrap();

        // Build a non-zero LoRA adapter checkpoint in a sibling bundle directory.
        let lora_bundle = temp_dir("lora_task");
        let mut lora_tensors = BTreeMap::new();
        // Use non-constant rows so LayerNorm'd zero-mean inputs produce a non-zero LoRA projection.
        let a_vals: Vec<f32> = (0..16)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let b_vals: Vec<f32> = (0..16)
            .map(|i| if i % 3 == 0 { 0.5 } else { -0.25 })
            .collect();
        lora_tensors.insert(
            "bert_lora.base_model.model.encoder.layer.0.attention.self.query.lora_A.weight"
                .to_string(),
            Tensor::from_slice_f32(&a_vals, [2, 8], &dev).unwrap(),
        );
        lora_tensors.insert(
            "bert_lora.base_model.model.encoder.layer.0.attention.self.query.lora_B.weight"
                .to_string(),
            Tensor::from_slice_f32(&b_vals, [8, 2], &dev).unwrap(),
        );
        let mut meta = CheckpointMetadata::new();
        meta.config
            .insert("lora_rank".to_string(), CheckpointValue::Int(2));
        meta.config
            .insert("lora_alpha".to_string(), CheckpointValue::Float(4.0));
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(meta);
        for (k, v) in lora_tensors {
            ckpt.insert_tensor(k, v);
        }
        stanza_nn::save_checkpoint(&lora_bundle, &ckpt).unwrap();

        let lora_emb = get_or_load_contextual_embedder(
            &cache,
            &hf_dir,
            Some(&lora_bundle),
            None,
            Some(2),
            &dev,
        )
        .unwrap();
        assert!(!Arc::ptr_eq(&base_a, &lora_emb));
        assert_eq!(cache.stats().unwrap().embedder_entries, 2);

        let lora_out = lora_emb
            .embed_sentences(&sent, ExecutionMode::Eval)
            .unwrap()[0]
            .to_vec_f32()
            .unwrap();
        let base_after = base_a.embed_sentences(&sent, ExecutionMode::Eval).unwrap()[0]
            .to_vec_f32()
            .unwrap();

        // Shared base output must be bit-identical before and after loading LoRA-merged task embedder.
        assert_eq!(base_before, base_after);
        // LoRA-merged embedder must differ numerically from the unadapted base.
        let max_diff = base_before
            .iter()
            .zip(lora_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "expected LoRA output delta > 1e-3, got {max_diff}"
        );

        let _ = std::fs::remove_dir_all(&hf_dir);
        let _ = std::fs::remove_dir_all(&lora_bundle);
    }
}
