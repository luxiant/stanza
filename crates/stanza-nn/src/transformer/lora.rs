//! Parameter-Efficient Fine-Tuning (PEFT / LoRA) low-rank adapters matching
//! `stanza/models/common/peft_config.py` and `'bert_lora'` checkpoint conventions.
//!
//! - [`LoraConfig::default()`] uses the exact upstream `peft_config.py` defaults
//!   (`rank = 64`, `alpha = 128.0`, `dropout = 0.1`,
//!   `target_modules = ["query", "value", "output.dense", "intermediate.dense"]`,
//!   `bias = LoraBiasMode::None`).
//! - [`LoraLinear`] freezes its base [`Linear`] weight, initializes `lora_A` with
//!   Kaiming uniform and `lora_B` with zeros, and supports lossless `merge_weights` /
//!   `unmerge_weights` with `E404` guards against duplicate merge or unmerged unmerge.
//! - [`LoraAdapter`] automatically normalizes `"base_model.model."` prefixes and
//!   `'.default.'` PEFT key segments during loading.

// DD:DQ-130 — Implements LoraConfig, LoraBiasMode, LoraLinear (merge/unmerge), and LoraAdapter with PEFT key normalization.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use crate::layers::{Dropout, InitStrategy, Linear};
use crate::params::{LoadReport, Param, ParamScope, ParamStore};
use crate::tensor::{DeterministicRng, ExecutionMode, Shape, Tensor};
use crate::weights::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    load_checkpoint, save_checkpoint, save_safetensors,
};

/// Default LoRA rank matching `peft_config.py`.
pub const DEFAULT_LORA_RANK: usize = 64;

/// Default LoRA scaling alpha matching `peft_config.py`.
pub const DEFAULT_LORA_ALPHA: f64 = 128.0;

/// Default LoRA dropout probability matching `peft_config.py`.
pub const DEFAULT_LORA_DROPOUT: f64 = 0.1;

/// Default LoRA target module suffixes matching `peft_config.py`.
pub const DEFAULT_LORA_TARGET_MODULES: [&str; 4] =
    ["query", "value", "output.dense", "intermediate.dense"];

/// Bias trainability policy for LoRA fine-tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoraBiasMode {
    /// Freeze all base biases (upstream `peft_config.py` default `"none"`).
    #[default]
    None,
    /// Keep all base layer biases trainable.
    All,
    /// Train biases only on LoRA-adapted layers (equivalent to `All` on adapted [`LoraLinear`] blocks).
    LoraOnly,
}

/// Configuration for PEFT / LoRA low-rank adaptation (`peft_config.py`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoraConfig {
    /// Low-rank bottleneck dimension `r` (`> 0`, default `64`).
    pub rank: usize,
    /// LoRA scaling numerator `alpha` (`> 0.0`, default `128.0`; effective scale = `alpha / rank`).
    pub alpha: f64,
    /// Dropout applied to LoRA branch input in `[0.0, 1.0)` (default `0.1`).
    pub dropout: f64,
    /// Module path suffixes targeted for LoRA adaptation.
    pub target_modules: Vec<String>,
    /// Bias trainability policy (default [`LoraBiasMode::None`]).
    pub bias: LoraBiasMode,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: DEFAULT_LORA_RANK,
            alpha: DEFAULT_LORA_ALPHA,
            dropout: DEFAULT_LORA_DROPOUT,
            target_modules: DEFAULT_LORA_TARGET_MODULES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            bias: LoraBiasMode::None,
        }
    }
}

impl LoraConfig {
    /// Creates a [`LoraConfig`] with custom `rank` and `alpha`, inheriting default `dropout`,
    /// `target_modules`, and `bias`.
    pub fn new(rank: usize, alpha: f64) -> Self {
        Self {
            rank,
            alpha,
            ..Self::default()
        }
    }

    /// Sets the LoRA rank `r`.
    pub const fn with_rank(mut self, rank: usize) -> Self {
        self.rank = rank;
        self
    }

    /// Sets the LoRA scaling numerator `alpha`.
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Sets the LoRA input dropout probability in `[0.0, 1.0)`.
    pub const fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    /// Replaces the targeted module suffixes.
    pub fn with_target_modules<I, S>(mut self, targets: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.target_modules = targets.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the [`LoraBiasMode`].
    pub const fn with_bias(mut self, bias: LoraBiasMode) -> Self {
        self.bias = bias;
        self
    }

    /// Returns the LoRA scaling factor `alpha / rank`.
    pub fn scaling(&self) -> f64 {
        self.alpha / (self.rank as f64)
    }

    /// Returns `true` when `module_path` matches any entry in `target_modules` (exact or dot-suffix).
    pub fn matches_target(&self, module_path: &str) -> bool {
        self.target_modules.iter().any(|target| {
            module_path == target
                || module_path
                    .strip_suffix(target.as_str())
                    .is_some_and(|prefix| prefix.ends_with('.'))
        })
    }

    /// Validates all LoRA hyperparameters, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.rank == 0 {
            return Err(StanzaError::layer("LoraConfig requires rank > 0, got 0"));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(StanzaError::layer(format!(
                "LoraConfig requires finite alpha > 0.0, got {}",
                self.alpha
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "LoraConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if self.target_modules.is_empty() || self.target_modules.iter().any(|t| t.trim().is_empty())
        {
            return Err(StanzaError::layer(
                "LoraConfig target_modules must be non-empty with non-blank names",
            ));
        }
        Ok(())
    }
}

/// Low-rank adapted linear layer combining a frozen base [`Linear`] with trainable `lora_A`
/// (Kaiming uniform) and `lora_B` (zero-initialized) matrices.
#[derive(Debug, Clone)]
pub struct LoraLinear {
    base: Linear,
    lora_a: Param,
    lora_b: Param,
    dropout: Dropout,
    rank: usize,
    scaling: f64,
    merged: Arc<Mutex<bool>>,
}

impl LoraLinear {
    /// Wraps an existing `base` [`Linear`] layer with LoRA low-rank matrices registered under `scope`
    /// as `lora_A.weight` (`[rank, in_features]`) and `lora_B.weight` (`[out_features, rank]`).
    ///
    /// Freezes `base.weight()` unconditionally and freezes `base.bias()` when `config.bias == LoraBiasMode::None`.
    pub fn from_linear(
        base: Linear,
        scope: &ParamScope,
        config: &LoraConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        // DD:DQ-130 — Freezes base weight and initializes Kaiming lora_A + zero lora_B so initial output is identical to base.
        config.validate()?;
        base.weight().freeze();
        if let Some(b) = base.bias() {
            match config.bias {
                LoraBiasMode::None => b.freeze(),
                LoraBiasMode::All | LoraBiasMode::LoraOnly => b.unfreeze(),
            }
        }

        let dtype = base.weight().dtype();
        let a_init = InitStrategy::KaimingUniform {
            negative_slope: 5.0f64.sqrt(),
            fan_out_mode: false,
        };
        let lora_a = scope.push("lora_A").get_or_init(
            "weight",
            [config.rank, base.in_features()],
            dtype,
            true,
            |s, dt, d| a_init.initialize_tensor(s, dt, d, rng),
        )?;
        let lora_b = scope.push("lora_B").get_or_init(
            "weight",
            [base.out_features(), config.rank],
            dtype,
            true,
            |s, dt, d| Tensor::zeros(s, dt, d),
        )?;
        let dropout = Dropout::new(config.dropout)?;
        Ok(Self {
            base,
            lora_a,
            lora_b,
            dropout,
            rank: config.rank,
            scaling: config.scaling(),
            merged: Arc::new(Mutex::new(false)),
        })
    }

    /// Returns a reference to the wrapped base [`Linear`] layer.
    pub fn base(&self) -> &Linear {
        &self.base
    }

    /// Returns the trainable `lora_A.weight` [`Param`] (`[rank, in_features]`).
    pub fn lora_a(&self) -> &Param {
        &self.lora_a
    }

    /// Returns the trainable `lora_B.weight` [`Param`] (`[out_features, rank]`).
    pub fn lora_b(&self) -> &Param {
        &self.lora_b
    }

    /// Returns the LoRA bottleneck rank `r`.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Returns the effective scaling factor `alpha / rank`.
    pub const fn scaling(&self) -> f64 {
        self.scaling
    }

    /// Returns `true` when the LoRA delta is currently merged into the base weight.
    pub fn is_merged(&self) -> Result<bool> {
        let guard = self
            .merged
            .lock()
            .map_err(|_| StanzaError::layer("LoraLinear merge state lock poisoned"))?;
        Ok(*guard)
    }

    /// Fuses `scaling * (lora_B @ lora_A)` into the base linear weight in-place for zero-overhead inference.
    ///
    /// Returns [`StanzaError::Layer`] (`E404`) if weights are already merged.
    pub fn merge_weights(&self) -> Result<()> {
        // DD:DQ-130 — Lossless weight merge with E404 guard against duplicate merge.
        let mut merged = self
            .merged
            .lock()
            .map_err(|_| StanzaError::layer("LoraLinear merge state lock poisoned"))?;
        if *merged {
            return Err(StanzaError::layer(
                "LoraLinear::merge_weights called on already-merged adapter",
            ));
        }
        let delta = self.delta_weight()?;
        let updated = self.base.weight().as_eval_tensor().add(&delta)?;
        self.base.weight().set(&updated)?;
        *merged = true;
        Ok(())
    }

    /// Subtracts `scaling * (lora_B @ lora_A)` from the base linear weight to restore unmerged training mode.
    ///
    /// Returns [`StanzaError::Layer`] (`E404`) if weights are not currently merged.
    pub fn unmerge_weights(&self) -> Result<()> {
        // DD:DQ-130 — Lossless weight unmerge with E404 guard against unmerged unmerge.
        let mut merged = self
            .merged
            .lock()
            .map_err(|_| StanzaError::layer("LoraLinear merge state lock poisoned"))?;
        if !*merged {
            return Err(StanzaError::layer(
                "LoraLinear::unmerge_weights called on unmerged adapter",
            ));
        }
        let delta = self.delta_weight()?;
        let restored = self.base.weight().as_eval_tensor().sub(&delta)?;
        self.base.weight().set(&restored)?;
        *merged = false;
        Ok(())
    }

    /// Applies the LoRA-adapted projection to `input` (`[..., in_features]` -> `[..., out_features]`).
    pub fn forward(
        &self,
        input: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let base_out = self.base.forward(input, mode)?;
        if self.is_merged()? {
            return Ok(base_out);
        }

        let dropped = self.dropout.forward(input, mode, rng)?;
        let a = match mode {
            ExecutionMode::Eval => self.lora_a.as_eval_tensor(),
            ExecutionMode::Train => self.lora_a.as_tensor(),
        };
        let b = match mode {
            ExecutionMode::Eval => self.lora_b.as_eval_tensor(),
            ExecutionMode::Train => self.lora_b.as_tensor(),
        };
        let at = a.t()?; // [in_features, rank]
        let bt = b.t()?; // [rank, out_features]

        let dims = dropped.dims();
        let lora_out = if dims.len() == 2 {
            dropped.matmul(&at)?.matmul(&bt)?
        } else if dims.len() == 1 {
            dropped.unsqueeze(0)?.matmul(&at)?.matmul(&bt)?.squeeze(0)?
        } else {
            let leading: usize = dims[..dims.len() - 1].iter().copied().product();
            let flat = dropped
                .contiguous()?
                .reshape([leading, self.base.in_features()])?;
            let proj = flat.matmul(&at)?.matmul(&bt)?;
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(self.base.out_features());
            proj.reshape(Shape::new(out_dims))?
        };
        let scaled = lora_out.affine(self.scaling, 0.0)?;
        base_out.add(&scaled)
    }

    fn delta_weight(&self) -> Result<Tensor> {
        let a = self.lora_a.as_eval_tensor();
        let b = self.lora_b.as_eval_tensor();
        b.matmul(&a)?.affine(self.scaling, 0.0)
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to LoraAdapter.
/// Low-rank adaptation (LoRA) delta checkpoint bundle pairing [`LoraConfig`] with normalized
/// low-rank delta tensors.
///
/// Automatically normalizes Hugging Face PEFT `"base_model.model."` prefixes and `".default."`
/// adapter segments so `'bert_lora'` checkpoints load directly into
/// [`super::TransformerEncoder`] parameter scopes.
///
/// # Errors
///
/// [`LoraAdapter::new`] returns [`StanzaError::Checkpoint`] (`E403`) if any tensor contains
/// non-finite values or if normalized keys collide, or [`StanzaError::Layer`] (`E404`) if
/// `config` fails validation.
///
/// # Thread Safety
///
/// `LoraAdapter` is `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Implements PEFT LoRA loading and export in pure Rust without requiring the Python `peft`
/// or `transformers` packages.
///
/// # Examples
///
/// ```rust
/// use std::collections::BTreeMap;
/// use stanza_resf_nn::{LoraAdapter, transformer::LoraConfig};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let adapter = LoraAdapter::new(LoraConfig::default(), BTreeMap::new())?;
/// assert!(adapter.tensors().is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    config: LoraConfig,
    tensors: BTreeMap<String, Tensor>,
}

impl LoraAdapter {
    /// Creates a validated [`LoraAdapter`], normalizing all tensor keys and verifying finiteness.
    pub fn new(config: LoraConfig, tensors: BTreeMap<String, Tensor>) -> Result<Self> {
        config.validate()?;
        let mut normalized = BTreeMap::new();
        for (raw_key, tensor) in tensors {
            if !tensor.is_all_finite()? {
                return Err(StanzaError::checkpoint(format!(
                    "LoraAdapter tensor '{raw_key}' contains non-finite values"
                )));
            }
            let norm_key = normalize_lora_key(&raw_key);
            if normalized
                .insert(norm_key.clone(), tensor.detach())
                .is_some()
            {
                return Err(StanzaError::checkpoint(format!(
                    "duplicate normalized LoRA key '{norm_key}'"
                )));
            }
        }
        Ok(Self {
            config,
            tensors: normalized,
        })
    }

    /// Extracts all LoRA delta tensors (`*.lora_A.weight`, `*.lora_B.weight`) under `scope_prefix`
    /// from `store` into a [`LoraAdapter`].
    pub fn from_param_store(
        config: LoraConfig,
        store: &ParamStore,
        scope_prefix: &str,
    ) -> Result<Self> {
        let all = store.export_tensors()?;
        let dot_prefix = if scope_prefix.is_empty() {
            String::new()
        } else {
            format!("{scope_prefix}.")
        };
        let mut delta = BTreeMap::new();
        for (k, v) in all {
            let local = if dot_prefix.is_empty() {
                k.as_str()
            } else if let Some(rest) = k.strip_prefix(&dot_prefix) {
                rest
            } else {
                continue;
            };
            if is_lora_tensor_key(local) {
                delta.insert(local.to_string(), v);
            }
        }
        Self::new(config, delta)
    }

    /// Loads a [`LoraAdapter`] from a canonical `.safetensors` file/bundle or a PyTorch `.pt`
    /// checkpoint (ZIP or legacy sequential), automatically normalizing `"base_model.model."` keys.
    pub fn load(path: impl AsRef<Path>, options: &CheckpointLoadOptions) -> Result<Self> {
        // DD:DQ-130 — Loads lightweight LoRA delta checkpoints and auto-normalizes PEFT 'bert_lora' keys.
        let ckpt = load_checkpoint(path, options)?;
        Self::from_checkpoint(&ckpt)
    }

    /// Builds a [`LoraAdapter`] from an already-loaded [`Checkpoint`].
    pub fn from_checkpoint(ckpt: &Checkpoint) -> Result<Self> {
        let config = extract_lora_config(ckpt)?;
        let mut raw = BTreeMap::new();
        for (k, v) in &ckpt.tensors {
            let norm = normalize_lora_key(k);
            if is_lora_tensor_key(&norm) {
                raw.insert(norm, v.clone());
            }
        }
        if raw.is_empty() {
            return Err(StanzaError::checkpoint(
                "checkpoint contains no LoRA adapter tensors (lora_A / lora_B)",
            ));
        }
        Self::new(config, raw)
    }

    /// Saves this LoRA delta adapter to a single canonical `.safetensors` file.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let metadata = self.build_metadata()?;
        save_safetensors(path, &self.tensors, &metadata)
    }

    /// Saves this LoRA delta adapter to a canonical `safetensors` bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let metadata = self.build_metadata()?;
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(metadata);
        for (k, v) in &self.tensors {
            ckpt.insert_tensor(k.clone(), v.clone());
        }
        save_checkpoint(dir, &ckpt)
    }

    /// Loads this adapter's delta tensors into `store` under `scope_prefix`.
    pub fn load_into_store(
        &self,
        store: &ParamStore,
        scope_prefix: &str,
        strict: bool,
    ) -> Result<LoadReport> {
        let mut scoped = BTreeMap::new();
        for (k, v) in &self.tensors {
            let full = if scope_prefix.is_empty() {
                k.clone()
            } else {
                format!("{scope_prefix}.{k}")
            };
            scoped.insert(full, v.clone());
        }
        store
            .load_tensors(&scoped, strict)
            .map_err(|err| StanzaError::checkpoint(err.to_string()))
    }

    /// Returns the immutable [`LoraConfig`].
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    /// Returns the normalized LoRA delta tensor map.
    pub fn tensors(&self) -> &BTreeMap<String, Tensor> {
        &self.tensors
    }

    /// Returns the number of delta tensors in this adapter.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if this adapter holds zero tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    fn build_metadata(&self) -> Result<CheckpointMetadata> {
        let config_json = stanza_resf_infra::serde::to_json_string_pretty(&self.config)?;
        Ok(CheckpointMetadata::new()
            .with_model_kind("lora_adapter")
            .with_config_entry("rank", CheckpointValue::Int(self.config.rank as i64))
            .with_config_entry("alpha", CheckpointValue::Float(self.config.alpha))
            .with_config_entry("dropout", CheckpointValue::Float(self.config.dropout))
            .with_extra_entry("lora_config_json", CheckpointValue::String(config_json)))
    }
}

/// Normalizes Hugging Face PEFT and Stanza `'bert_lora'` checkpoint keys into canonical
/// `stanza-resf-nn` paths (stripping `"bert_lora."`, `"base_model.model."`, and `".default."`).
pub fn normalize_lora_key(raw: &str) -> String {
    // DD:DQ-130 — Auto-normalizes PEFT "base_model.model." prefix and ".default." segments on LoRA keys.
    let mut s = raw.to_string();
    loop {
        if let Some(rest) = s.strip_prefix("bert_lora.") {
            s = rest.to_string();
        } else if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest.to_string();
        } else if let Some(rest) = s.strip_prefix("base_model.") {
            s = rest.to_string();
        } else {
            break;
        }
    }
    s = s
        .replace(".lora_A.default.weight", ".lora_A.weight")
        .replace(".lora_B.default.weight", ".lora_B.weight");
    if let Some(prefix) = s.strip_suffix(".lora_a") {
        s = format!("{prefix}.lora_A.weight");
    } else if let Some(prefix) = s.strip_suffix(".lora_b") {
        s = format!("{prefix}.lora_B.weight");
    }
    s
}

fn is_lora_tensor_key(key: &str) -> bool {
    key.ends_with(".lora_A.weight")
        || key.ends_with(".lora_B.weight")
        || key == "lora_A.weight"
        || key == "lora_B.weight"
}

fn extract_lora_config(ckpt: &Checkpoint) -> Result<LoraConfig> {
    if let Some(CheckpointValue::String(json)) = ckpt.metadata.extras.get("lora_config_json") {
        let cfg: LoraConfig = stanza_resf_infra::serde::from_json_str(json)
            .map_err(|err| StanzaError::checkpoint(format!("invalid lora_config_json: {err}")))?;
        cfg.validate()
            .map_err(|err| StanzaError::checkpoint(err.to_string()))?;
        return Ok(cfg);
    }

    let mut cfg = LoraConfig::default();
    if let Some(CheckpointValue::Int(r)) = ckpt
        .metadata
        .config
        .get("rank")
        .or_else(|| ckpt.metadata.config.get("r"))
        && *r > 0
    {
        cfg.rank = *r as usize;
    } else if let Some((_, a_tensor)) = ckpt
        .tensors
        .iter()
        .find(|(k, _)| normalize_lora_key(k).ends_with("lora_A.weight"))
        && a_tensor.rank() == 2
    {
        cfg.rank = a_tensor.dims()[0];
    }

    if let Some(val) = ckpt
        .metadata
        .config
        .get("alpha")
        .or_else(|| ckpt.metadata.config.get("lora_alpha"))
    {
        match val {
            CheckpointValue::Float(a) => cfg.alpha = *a,
            CheckpointValue::Int(a) => cfg.alpha = *a as f64,
            _ => {}
        }
    }
    if let Some(val) = ckpt
        .metadata
        .config
        .get("dropout")
        .or_else(|| ckpt.metadata.config.get("lora_dropout"))
    {
        match val {
            CheckpointValue::Float(d) => cfg.dropout = *d,
            CheckpointValue::Int(d) => cfg.dropout = *d as f64,
            _ => {}
        }
    }
    cfg.validate()
        .map_err(|err| StanzaError::checkpoint(err.to_string()))?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};
    use std::sync::atomic::{AtomicU64, Ordering};

    static LORA_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = LORA_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_nn_lora_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn lora_types_and_peft_defaults_match_contract() {
        assert_send_sync::<LoraBiasMode>();
        assert_send_sync::<LoraConfig>();
        assert_send_sync::<LoraLinear>();
        assert_send_sync::<LoraAdapter>();

        let def = LoraConfig::default();
        assert_eq!(def.rank, 64);
        assert_eq!(def.alpha, 128.0);
        assert_eq!(def.dropout, 0.1);
        assert_eq!(def.bias, LoraBiasMode::None);
        assert_eq!(
            def.target_modules,
            vec!["query", "value", "output.dense", "intermediate.dense"]
        );

        assert_eq!(
            normalize_lora_key(
                "bert_lora.base_model.model.encoder.layer.0.attention.self.query.lora_A.default.weight"
            ),
            "encoder.layer.0.attention.self.query.lora_A.weight"
        );
    }

    #[test]
    fn lora_linear_freezes_base_merges_unmerges_losslessly_and_roundtrips_adapter() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(4242);

        let base = Linear::new(&store.scope("proj"), 4, 3, true, &mut rng).unwrap();
        let x = Tensor::from_slice_f32(&[0.5, -1.0, 2.0, 0.25, -0.5, 1.5, 0.0, 1.0], [2, 4], &dev)
            .unwrap();
        let base_only = base.forward(&x, ExecutionMode::Eval).unwrap();

        let cfg = LoraConfig::new(2, 4.0).with_dropout(0.0);
        let lora = LoraLinear::from_linear(base, &store.scope("proj"), &cfg, &mut rng).unwrap();

        // Base weight & bias frozen; initial output equals base output because lora_B is zero.
        assert!(!lora.base().weight().requires_grad());
        assert!(!lora.base().bias().unwrap().requires_grad());
        let init_out = lora.forward(&x, ExecutionMode::Eval, None).unwrap();
        assert_eq!(
            base_only.to_vec_f32().unwrap(),
            init_out.to_vec_f32().unwrap()
        );

        // Set non-zero lora_B so LoRA branch contributes and backprop flows only to lora_A/lora_B.
        lora.lora_b()
            .set(&Tensor::from_slice_f32(&[0.2, -0.1, 0.3, 0.4, -0.2, 0.5], [3, 2], &dev).unwrap())
            .unwrap();

        let unmerged_out = lora.forward(&x, ExecutionMode::Train, None).unwrap();
        let grads = unmerged_out.sum_all().unwrap().backward().unwrap();
        assert!(grads.get_by_id(lora.base().weight().tensor_id()).is_none());
        assert!(grads.get_by_id(lora.lora_a().tensor_id()).is_some());
        assert!(grads.get_by_id(lora.lora_b().tensor_id()).is_some());

        // Merge -> exact match with unmerged output, duplicate merge -> E404.
        let unmerged_eval = lora
            .forward(&x, ExecutionMode::Eval, None)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(lora.unmerge_weights().unwrap_err().code(), "E404");

        lora.merge_weights().unwrap();
        assert!(lora.is_merged().unwrap());
        assert_eq!(lora.merge_weights().unwrap_err().code(), "E404");

        let merged_eval = lora
            .forward(&x, ExecutionMode::Eval, None)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        for (a, b) in unmerged_eval.iter().zip(merged_eval.iter()) {
            assert!((a - b).abs() < 1e-5, "merged {b} != unmerged {a}");
        }

        // Unmerge restores base weights cleanly.
        lora.unmerge_weights().unwrap();
        assert!(!lora.is_merged().unwrap());
        let restored_base = lora.base().forward(&x, ExecutionMode::Eval).unwrap();
        for (a, b) in base_only
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(restored_base.to_vec_f32().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-5);
        }

        // Save lightweight delta LoraAdapter and reload into a fresh ParamStore.
        let dir = temp_dir("adapter_rt");
        let adapter = LoraAdapter::from_param_store(cfg.clone(), &store, "").unwrap();
        assert_eq!(adapter.len(), 2);
        let st_path = dir.join("lora.safetensors");
        adapter.save_safetensors(&st_path).unwrap();
        let reloaded = LoraAdapter::load(&st_path, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(reloaded.config(), &cfg);
        assert_eq!(reloaded.len(), 2);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
