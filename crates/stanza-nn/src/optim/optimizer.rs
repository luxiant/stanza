//! Pure-Rust optimizers, parameter-group rules, serializable optimizer state, and Stanza factory.

// DD:DQ-99 — Uses explicit per-parameter optimizer state records inspired by Burn's optimizer architecture.
// DD:DQ-112 — Implements six pure-Rust optimizers, pre-mutation validation, checkpoint state, and Stanza factory.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use crate::device::DType;
use crate::params::{Param, ParamStore};
use crate::tensor::{GradStore, Tensor};
use crate::weights::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    load_checkpoint, save_checkpoint,
};

const OPTIMIZER_STATE_SCHEMA_VERSION: u32 = 1;
const OPTIMIZER_STATE_MODEL_KIND: &str = "stanza_optimizer_state";

/// Per-parameter override rule for differential learning rates, weight decay, or selective freezing.
///
/// Rules are evaluated in order; the first matching rule applies to a parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ParamGroupRule {
    /// Optional dot-separated prefix match (e.g., `"bert."` or `"charlm."`).
    pub prefix: Option<String>,
    /// Optional substring match (e.g., `"bias"` or `"layer_norm"`).
    pub contains: Option<String>,
    /// Optional exact parameter key match.
    pub exact: Option<String>,
    /// Multiplicative learning-rate scale applied when `lr_override` is `None`.
    pub lr_scale: Option<f64>,
    /// Explicit learning-rate override replacing the optimizer's base learning rate.
    pub lr_override: Option<f64>,
    /// Explicit weight-decay override replacing the optimizer's base weight decay.
    pub weight_decay_override: Option<f64>,
    /// When `true`, matching parameters are skipped during optimizer steps.
    pub frozen: bool,
}

impl ParamGroupRule {
    /// Matches parameters whose full name starts with `prefix`.
    pub fn match_prefix(prefix: impl Into<String>) -> Self {
        Self {
            prefix: Some(prefix.into()),
            contains: None,
            exact: None,
            lr_scale: None,
            lr_override: None,
            weight_decay_override: None,
            frozen: false,
        }
    }

    /// Matches parameters whose full name contains `substring`.
    pub fn match_contains(substring: impl Into<String>) -> Self {
        Self {
            prefix: None,
            contains: Some(substring.into()),
            exact: None,
            lr_scale: None,
            lr_override: None,
            weight_decay_override: None,
            frozen: false,
        }
    }

    /// Matches the single parameter with exact key `name`.
    pub fn match_exact(name: impl Into<String>) -> Self {
        Self {
            prefix: None,
            contains: None,
            exact: Some(name.into()),
            lr_scale: None,
            lr_override: None,
            weight_decay_override: None,
            frozen: false,
        }
    }

    /// Matches every parameter.
    pub fn match_all() -> Self {
        Self {
            prefix: None,
            contains: None,
            exact: None,
            lr_scale: None,
            lr_override: None,
            weight_decay_override: None,
            frozen: false,
        }
    }

    /// Sets a multiplicative learning-rate scale factor.
    pub const fn with_lr_scale(mut self, scale: f64) -> Self {
        self.lr_scale = Some(scale);
        self
    }

    /// Sets an absolute learning-rate override.
    pub const fn with_lr_override(mut self, lr: f64) -> Self {
        self.lr_override = Some(lr);
        self
    }

    /// Sets a weight-decay override.
    pub const fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay_override = Some(weight_decay);
        self
    }

    /// Marks matching parameters as skipped by the optimizer.
    pub const fn with_frozen(mut self, frozen: bool) -> Self {
        self.frozen = frozen;
        self
    }

    /// Validates numeric fields on this rule.
    pub fn validate(&self) -> Result<()> {
        if let Some(scale) = self.lr_scale
            && (!scale.is_finite() || scale < 0.0)
        {
            return Err(StanzaError::optimizer(format!(
                "ParamGroupRule::lr_scale must be finite and >= 0.0, got {scale}"
            )));
        }
        if let Some(lr) = self.lr_override
            && (!lr.is_finite() || lr < 0.0)
        {
            return Err(StanzaError::optimizer(format!(
                "ParamGroupRule::lr_override must be finite and >= 0.0, got {lr}"
            )));
        }
        if let Some(wd) = self.weight_decay_override
            && (!wd.is_finite() || wd < 0.0)
        {
            return Err(StanzaError::optimizer(format!(
                "ParamGroupRule::weight_decay_override must be finite and >= 0.0, got {wd}"
            )));
        }
        Ok(())
    }

    /// Returns `true` if `param_name` satisfies all configured match predicates.
    pub fn matches(&self, param_name: &str) -> bool {
        if let Some(exact) = &self.exact
            && param_name != exact
        {
            return false;
        }
        if let Some(prefix) = &self.prefix
            && !param_name.starts_with(prefix)
        {
            return false;
        }
        if let Some(sub) = &self.contains
            && !param_name.contains(sub)
        {
            return false;
        }
        true
    }
}

/// Summary statistics returned by [`Optimizer::step`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StepStats {
    /// Number of parameters updated during this step.
    pub updated_params: usize,
    /// Number of trainable parameters skipped (no gradient or frozen by group rule).
    pub skipped_params: usize,
    /// Optimizer global step count after completing this step.
    pub global_step: u64,
    /// Base learning rate active during this step.
    pub effective_lr: f64,
}

/// Per-parameter internal optimizer state (moment buffers, step count, scalars).
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ParamOptimState {
    /// Per-parameter step counter.
    pub step: u64,
    /// Named state tensors in deterministic sorted order (e.g., `"m"`, `"v"`, `"max_v"`, `"buf"`).
    pub tensors: BTreeMap<String, Tensor>,
    /// Optional scalar state entries in deterministic sorted order.
    pub scalars: BTreeMap<String, f64>,
}

/// Serializable full optimizer state keyed deterministically by parameter name.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OptimizerState {
    /// Canonical optimizer kind identifier (e.g., `"sgd"`, `"adam"`, `"adamw"`).
    pub optimizer_kind: String,
    /// Global optimizer step count.
    pub global_step: u64,
    /// Per-parameter optimizer states in deterministic lexicographical key order.
    pub params: BTreeMap<String, ParamOptimState>,
}

impl OptimizerState {
    /// Creates an empty [`OptimizerState`] for `optimizer_kind`.
    pub fn new(optimizer_kind: impl Into<String>, global_step: u64) -> Self {
        Self {
            optimizer_kind: optimizer_kind.into(),
            global_step,
            params: BTreeMap::new(),
        }
    }

    /// Saves this optimizer state losslessly using canonical `safetensors` + JSON metadata.
    ///
    /// When `path` ends with `.safetensors`, writes a single safetensors file; otherwise writes a
    /// safetensors bundle directory containing `model.safetensors` and `metadata.json`.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        // DD:DQ-112 — Persists OptimizerState via canonical safetensors + structured JSON metadata.
        let path = path.as_ref();
        let format = if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            CheckpointFormat::SafetensorsFile
        } else {
            CheckpointFormat::SafetensorsBundle
        };

        let mut checkpoint = Checkpoint::new(format);
        let mut param_meta = BTreeMap::new();
        for (param_name, pstate) in &self.params {
            let mut slot_names = Vec::with_capacity(pstate.tensors.len());
            for (slot, tensor) in &pstate.tensors {
                let tensor_key = encode_state_tensor_key(param_name, slot);
                checkpoint.insert_tensor(tensor_key, tensor.detach());
                slot_names.push(CheckpointValue::String(slot.clone()));
            }
            let mut scalar_map = BTreeMap::new();
            for (k, &v) in &pstate.scalars {
                scalar_map.insert(k.clone(), CheckpointValue::Float(v));
            }
            let mut entry = BTreeMap::new();
            entry.insert("step".to_string(), CheckpointValue::Int(pstate.step as i64));
            entry.insert("slots".to_string(), CheckpointValue::List(slot_names));
            entry.insert("scalars".to_string(), CheckpointValue::Map(scalar_map));
            param_meta.insert(param_name.clone(), CheckpointValue::Map(entry));
        }

        let metadata = CheckpointMetadata::new()
            .with_model_kind(OPTIMIZER_STATE_MODEL_KIND)
            .with_config_entry(
                "state_schema_version",
                CheckpointValue::Int(i64::from(OPTIMIZER_STATE_SCHEMA_VERSION)),
            )
            .with_config_entry(
                "optimizer_kind",
                CheckpointValue::String(self.optimizer_kind.clone()),
            )
            .with_config_entry("global_step", CheckpointValue::Int(self.global_step as i64))
            .with_extra_entry("params", CheckpointValue::Map(param_meta));
        checkpoint = checkpoint.with_metadata(metadata);
        save_checkpoint(path, &checkpoint)
    }

    /// Loads an [`OptimizerState`] previously persisted by [`Self::save_checkpoint`].
    pub fn load_checkpoint(
        path: impl AsRef<Path>,
        options: &CheckpointLoadOptions,
    ) -> Result<Self> {
        let checkpoint = load_checkpoint(path, options)?;
        let kind_ok = checkpoint
            .metadata
            .model_kind
            .as_deref()
            .is_some_and(|k| k == OPTIMIZER_STATE_MODEL_KIND);
        if !kind_ok {
            return Err(StanzaError::optimizer(
                "checkpoint metadata does not represent a stanza_optimizer_state",
            ));
        }
        let schema = match checkpoint.metadata.config.get("state_schema_version") {
            Some(CheckpointValue::Int(v)) => *v,
            _ => {
                return Err(StanzaError::optimizer(
                    "optimizer state checkpoint missing integer 'state_schema_version'",
                ));
            }
        };
        if schema != i64::from(OPTIMIZER_STATE_SCHEMA_VERSION) {
            return Err(StanzaError::optimizer(format!(
                "unsupported optimizer state schema version {schema} (expected {OPTIMIZER_STATE_SCHEMA_VERSION})"
            )));
        }
        let optimizer_kind = match checkpoint.metadata.config.get("optimizer_kind") {
            Some(CheckpointValue::String(s)) => s.clone(),
            _ => {
                return Err(StanzaError::optimizer(
                    "optimizer state checkpoint missing 'optimizer_kind'",
                ));
            }
        };
        let global_step = match checkpoint.metadata.config.get("global_step") {
            Some(CheckpointValue::Int(v)) if *v >= 0 => *v as u64,
            _ => {
                return Err(StanzaError::optimizer(
                    "optimizer state checkpoint missing non-negative 'global_step'",
                ));
            }
        };
        let param_meta = match checkpoint.metadata.extras.get("params") {
            Some(CheckpointValue::Map(m)) => m,
            _ => {
                return Err(StanzaError::optimizer(
                    "optimizer state checkpoint missing 'params' metadata map",
                ));
            }
        };

        let mut params = BTreeMap::new();
        for (param_name, value) in param_meta {
            let entry = match value {
                CheckpointValue::Map(m) => m,
                _ => {
                    return Err(StanzaError::optimizer(format!(
                        "optimizer state for '{param_name}' must be a map"
                    )));
                }
            };
            let step = match entry.get("step") {
                Some(CheckpointValue::Int(v)) if *v >= 0 => *v as u64,
                _ => {
                    return Err(StanzaError::optimizer(format!(
                        "optimizer state for '{param_name}' missing non-negative 'step'"
                    )));
                }
            };
            let slots = match entry.get("slots") {
                Some(CheckpointValue::List(list)) => list,
                _ => {
                    return Err(StanzaError::optimizer(format!(
                        "optimizer state for '{param_name}' missing 'slots' list"
                    )));
                }
            };
            let mut tensors = BTreeMap::new();
            for slot_val in slots {
                let slot = match slot_val {
                    CheckpointValue::String(s) => s,
                    _ => {
                        return Err(StanzaError::optimizer(format!(
                            "optimizer state slot name for '{param_name}' must be a string"
                        )));
                    }
                };
                let key = encode_state_tensor_key(param_name, slot);
                let tensor = checkpoint.get_tensor(&key).ok_or_else(|| {
                    StanzaError::optimizer(format!(
                        "optimizer state tensor '{key}' missing from checkpoint weights"
                    ))
                })?;
                tensors.insert(slot.clone(), tensor.detach());
            }
            let mut scalars = BTreeMap::new();
            if let Some(CheckpointValue::Map(smap)) = entry.get("scalars") {
                for (k, v) in smap {
                    let f = match v {
                        CheckpointValue::Float(x) if x.is_finite() => *x,
                        CheckpointValue::Int(i) => *i as f64,
                        _ => {
                            return Err(StanzaError::optimizer(format!(
                                "optimizer state scalar '{param_name}.{k}' must be finite number"
                            )));
                        }
                    };
                    scalars.insert(k.clone(), f);
                }
            }
            params.insert(
                param_name.clone(),
                ParamOptimState {
                    step,
                    tensors,
                    scalars,
                },
            );
        }

        Ok(Self {
            optimizer_kind,
            global_step,
            params,
        })
    }
}

fn encode_state_tensor_key(param_name: &str, slot: &str) -> String {
    format!("{param_name}::{slot}")
}

/// Core optimizer contract implemented by all pure-Rust Stanza optimizers.
pub trait Optimizer: Send + Sync {
    /// Returns the canonical optimizer kind name (e.g., `"sgd"`, `"adam"`, `"adamw"`).
    fn kind(&self) -> &'static str;

    /// Returns the base learning rate.
    fn learning_rate(&self) -> f64;

    /// Updates the base learning rate (requires finite value `>= 0.0`).
    fn set_learning_rate(&mut self, lr: f64) -> Result<()>;

    /// Returns the number of completed optimizer steps.
    fn global_step(&self) -> u64;

    /// Applies one optimization step to trainable parameters in `store` using `grads`.
    ///
    /// Validates every gradient before mutating any parameter or internal optimizer state so
    /// errors (`E405`) never leave partially updated weights.
    fn step(&mut self, store: &ParamStore, grads: &GradStore) -> Result<StepStats>;

    /// Exports a detached snapshot of the optimizer's internal state.
    fn export_state(&self) -> OptimizerState;

    /// Restores the optimizer's internal state from `state` after validating kind and finiteness.
    fn load_state(&mut self, state: &OptimizerState) -> Result<()>;

    /// Clears all per-parameter internal buffers and resets `global_step` to zero.
    fn clear_state(&mut self);
}

struct EffectiveHyperparams {
    lr: f64,
    weight_decay: f64,
    frozen: bool,
}

fn resolve_param_group(
    param_name: &str,
    base_lr: f64,
    base_wd: f64,
    rules: &[ParamGroupRule],
) -> EffectiveHyperparams {
    for rule in rules {
        if rule.matches(param_name) {
            let lr = if let Some(ov) = rule.lr_override {
                ov
            } else if let Some(scale) = rule.lr_scale {
                base_lr * scale
            } else {
                base_lr
            };
            let weight_decay = rule.weight_decay_override.unwrap_or(base_wd);
            return EffectiveHyperparams {
                lr,
                weight_decay,
                frozen: rule.frozen,
            };
        }
    }
    EffectiveHyperparams {
        lr: base_lr,
        weight_decay: base_wd,
        frozen: false,
    }
}

struct PreparedParamUpdate {
    name: String,
    param: Param,
    grad: Tensor,
    hp: EffectiveHyperparams,
}

fn collect_and_validate_updates(
    store: &ParamStore,
    grads: &GradStore,
    base_lr: f64,
    base_wd: f64,
    rules: &[ParamGroupRule],
) -> Result<(Vec<PreparedParamUpdate>, usize)> {
    let trainable = store.trainable_params().map_err(map_opt_err)?;
    let mut updates = Vec::new();
    let mut skipped = 0usize;

    for (name, param) in trainable {
        let hp = resolve_param_group(&name, base_lr, base_wd, rules);
        if hp.frozen {
            skipped += 1;
            continue;
        }
        let Some(grad) = grads.get_by_id(param.tensor_id()) else {
            skipped += 1;
            continue;
        };
        if grad.shape() != param.shape() {
            return Err(StanzaError::optimizer(format!(
                "gradient shape mismatch for parameter '{name}': expected {}, got {}",
                param.shape(),
                grad.shape()
            )));
        }
        if grad.dtype() != param.dtype() {
            return Err(StanzaError::optimizer(format!(
                "gradient dtype mismatch for parameter '{name}': expected {}, got {}",
                param.dtype(),
                grad.dtype()
            )));
        }
        if !grad.device().same_device(&param.device()) {
            return Err(StanzaError::optimizer(format!(
                "gradient device mismatch for parameter '{name}': expected {}, got {}",
                param.device(),
                grad.device()
            )));
        }
        if !param.dtype().is_float() {
            return Err(StanzaError::optimizer(format!(
                "cannot optimize non-floating-point parameter '{name}' with dtype {}",
                param.dtype()
            )));
        }
        if !grad.is_all_finite().map_err(map_opt_err)? {
            return Err(StanzaError::optimizer(format!(
                "gradient for parameter '{name}' contains non-finite (NaN/Inf) values"
            )));
        }
        updates.push(PreparedParamUpdate {
            name,
            param,
            grad: grad.detach(),
            hp,
        });
    }
    Ok((updates, skipped))
}

fn to_compute_tensor(t: &Tensor) -> Result<(Tensor, Option<DType>)> {
    match t.dtype() {
        DType::F16 | DType::BF16 => Ok((
            t.to_dtype(DType::F32).map_err(map_opt_err)?,
            Some(t.dtype()),
        )),
        _ => Ok((t.detach(), None)),
    }
}

fn from_compute_tensor(t: Tensor, orig_dtype: Option<DType>) -> Result<Tensor> {
    match orig_dtype {
        Some(dt) => t.to_dtype(dt).map_err(map_opt_err),
        None => Ok(t),
    }
}

fn validate_state_tensor(
    param_name: &str,
    slot: &str,
    tensor: &Tensor,
    expected_shape: &crate::tensor::Shape,
    expected_dtype: DType,
    expected_device: &crate::device::ComputeDevice,
) -> Result<()> {
    if tensor.shape() != *expected_shape {
        return Err(StanzaError::optimizer(format!(
            "optimizer state '{param_name}::{slot}' shape mismatch: expected {expected_shape}, got {}",
            tensor.shape()
        )));
    }
    if tensor.dtype() != expected_dtype {
        return Err(StanzaError::optimizer(format!(
            "optimizer state '{param_name}::{slot}' dtype mismatch: expected {expected_dtype}, got {}",
            tensor.dtype()
        )));
    }
    if !tensor.device().same_device(expected_device) {
        return Err(StanzaError::optimizer(format!(
            "optimizer state '{param_name}::{slot}' device mismatch: expected {expected_device}, got {}",
            tensor.device()
        )));
    }
    Ok(())
}

fn validate_common_load_state(
    expected_kind: &str,
    state: &OptimizerState,
) -> Result<BTreeMap<String, ParamOptimState>> {
    if state.optimizer_kind != expected_kind {
        return Err(StanzaError::optimizer(format!(
            "optimizer state kind mismatch: expected '{expected_kind}', got '{}'",
            state.optimizer_kind
        )));
    }
    let mut cloned = BTreeMap::new();
    for (param_name, pstate) in &state.params {
        let mut tensors = BTreeMap::new();
        for (slot, t) in &pstate.tensors {
            if !t.is_all_finite().map_err(map_opt_err)? {
                return Err(StanzaError::optimizer(format!(
                    "optimizer state tensor '{param_name}::{slot}' contains non-finite values"
                )));
            }
            tensors.insert(slot.clone(), t.detach());
        }
        cloned.insert(
            param_name.clone(),
            ParamOptimState {
                step: pstate.step,
                tensors,
                scalars: pstate.scalars.clone(),
            },
        );
    }
    Ok(cloned)
}

fn validate_non_neg_finite(val: f64, label: &str) -> Result<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(StanzaError::optimizer(format!(
            "{label} must be finite and >= 0.0, got {val}"
        )));
    }
    Ok(())
}

fn validate_pos_finite(val: f64, label: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(StanzaError::optimizer(format!(
            "{label} must be finite and > 0.0, got {val}"
        )));
    }
    Ok(())
}

fn validate_unit_open_upper(val: f64, label: &str) -> Result<()> {
    if !val.is_finite() || !(0.0..1.0).contains(&val) {
        return Err(StanzaError::optimizer(format!(
            "{label} must be in [0.0, 1.0), got {val}"
        )));
    }
    Ok(())
}

fn validate_unit_closed(val: f64, label: &str) -> Result<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(StanzaError::optimizer(format!(
            "{label} must be in [0.0, 1.0], got {val}"
        )));
    }
    Ok(())
}

fn validate_rules(rules: &[ParamGroupRule]) -> Result<()> {
    for rule in rules {
        rule.validate()?;
    }
    Ok(())
}

fn map_opt_err(err: StanzaError) -> StanzaError {
    StanzaError::optimizer(err.to_string())
}

// ---------------------------------------------------------------------------
// 1. SGD
// ---------------------------------------------------------------------------

/// Stochastic Gradient Descent optimizer with optional momentum, dampening, Nesterov acceleration,
/// and coupled L2 weight decay.
#[derive(Debug, Clone)]
pub struct Sgd {
    lr: f64,
    momentum: f64,
    dampening: f64,
    weight_decay: f64,
    nesterov: bool,
    param_groups: Vec<ParamGroupRule>,
    global_step: u64,
    state: BTreeMap<String, ParamOptimState>,
}

impl Sgd {
    /// Creates an [`Sgd`] optimizer with `lr` and zero momentum/weight decay.
    pub fn new(lr: f64) -> Result<Self> {
        validate_non_neg_finite(lr, "Sgd::lr")?;
        Ok(Self {
            lr,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            param_groups: Vec::new(),
            global_step: 0,
            state: BTreeMap::new(),
        })
    }

    /// Sets momentum factor (`>= 0.0`).
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self> {
        validate_non_neg_finite(momentum, "Sgd::momentum")?;
        self.momentum = momentum;
        self.validate_nesterov()?;
        Ok(self)
    }

    /// Sets dampening factor (`>= 0.0`).
    pub fn with_dampening(mut self, dampening: f64) -> Result<Self> {
        validate_non_neg_finite(dampening, "Sgd::dampening")?;
        self.dampening = dampening;
        self.validate_nesterov()?;
        Ok(self)
    }

    /// Sets coupled L2 weight decay (`>= 0.0`).
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        validate_non_neg_finite(weight_decay, "Sgd::weight_decay")?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Enables or disables Nesterov momentum (requires `momentum > 0.0` and `dampening == 0.0`).
    pub fn with_nesterov(mut self, nesterov: bool) -> Result<Self> {
        self.nesterov = nesterov;
        self.validate_nesterov()?;
        Ok(self)
    }

    /// Attaches parameter-group override rules.
    pub fn with_param_groups(mut self, rules: Vec<ParamGroupRule>) -> Result<Self> {
        validate_rules(&rules)?;
        self.param_groups = rules;
        Ok(self)
    }

    fn validate_nesterov(&self) -> Result<()> {
        if self.nesterov && (self.momentum <= 0.0 || self.dampening != 0.0) {
            return Err(StanzaError::optimizer(
                "Sgd Nesterov momentum requires momentum > 0.0 and dampening == 0.0",
            ));
        }
        Ok(())
    }
}

impl Optimizer for Sgd {
    fn kind(&self) -> &'static str {
        "sgd"
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        validate_non_neg_finite(lr, "Sgd::lr")?;
        self.lr = lr;
        Ok(())
    }

    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn step(&mut self, store: &ParamStore, grads: &GradStore) -> Result<StepStats> {
        // DD:DQ-112 — Stages all parameter and velocity updates before committing to avoid partial mutation.
        let (prepared, skipped) = collect_and_validate_updates(
            store,
            grads,
            self.lr,
            self.weight_decay,
            &self.param_groups,
        )?;

        let mut staged: Vec<(String, Param, Tensor, ParamOptimState)> =
            Vec::with_capacity(prepared.len());

        for item in prepared {
            let (p_val, orig_dt) = to_compute_tensor(&item.param.as_eval_tensor())?;
            let (g_val, _) = to_compute_tensor(&item.grad)?;
            let mut d_p = if item.hp.weight_decay != 0.0 {
                g_val
                    .add(
                        &p_val
                            .affine(item.hp.weight_decay, 0.0)
                            .map_err(map_opt_err)?,
                    )
                    .map_err(map_opt_err)?
            } else {
                g_val
            };

            let prev = self.state.get(&item.name);
            let next_step = prev.map_or(1, |s| s.step.saturating_add(1));
            let mut next_tensors = BTreeMap::new();

            if self.momentum != 0.0 {
                let buf = match prev.and_then(|s| s.tensors.get("momentum_buffer")) {
                    Some(prev_buf) => {
                        validate_state_tensor(
                            &item.name,
                            "momentum_buffer",
                            prev_buf,
                            &p_val.shape(),
                            p_val.dtype(),
                            &p_val.device(),
                        )?;
                        prev_buf
                            .affine(self.momentum, 0.0)
                            .map_err(map_opt_err)?
                            .add(&d_p.affine(1.0 - self.dampening, 0.0).map_err(map_opt_err)?)
                            .map_err(map_opt_err)?
                            .detach()
                    }
                    None => d_p.detach(),
                };
                if self.nesterov {
                    d_p = d_p
                        .add(&buf.affine(self.momentum, 0.0).map_err(map_opt_err)?)
                        .map_err(map_opt_err)?;
                } else {
                    d_p = buf.clone();
                }
                next_tensors.insert("momentum_buffer".to_string(), buf);
            }

            let updated_compute = p_val
                .sub(&d_p.affine(item.hp.lr, 0.0).map_err(map_opt_err)?)
                .map_err(map_opt_err)?;
            let updated = from_compute_tensor(updated_compute, orig_dt)?;
            if !updated.is_all_finite().map_err(map_opt_err)? {
                return Err(StanzaError::optimizer(format!(
                    "Sgd update produced non-finite values for parameter '{}'",
                    item.name
                )));
            }
            staged.push((
                item.name,
                item.param,
                updated.detach(),
                ParamOptimState {
                    step: next_step,
                    tensors: next_tensors,
                    scalars: BTreeMap::new(),
                },
            ));
        }

        let updated_count = staged.len();
        for (name, param, updated, pstate) in staged {
            param.set(&updated).map_err(map_opt_err)?;
            self.state.insert(name, pstate);
        }
        self.global_step = self.global_step.saturating_add(1);

        Ok(StepStats {
            updated_params: updated_count,
            skipped_params: skipped,
            global_step: self.global_step,
            effective_lr: self.lr,
        })
    }

    fn export_state(&self) -> OptimizerState {
        OptimizerState {
            optimizer_kind: self.kind().to_string(),
            global_step: self.global_step,
            params: self.state.clone(),
        }
    }

    fn load_state(&mut self, state: &OptimizerState) -> Result<()> {
        let cloned = validate_common_load_state(self.kind(), state)?;
        self.global_step = state.global_step;
        self.state = cloned;
        Ok(())
    }

    fn clear_state(&mut self) {
        self.global_step = 0;
        self.state.clear();
    }
}

// ---------------------------------------------------------------------------
// 2 & 3. Adam & AdamW (shared adaptive moment update with coupled/decoupled decay)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct AdamCore {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    amsgrad: bool,
    decoupled_decay: bool,
    param_groups: Vec<ParamGroupRule>,
    global_step: u64,
    state: BTreeMap<String, ParamOptimState>,
}

impl AdamCore {
    fn new(lr: f64, default_wd: f64, decoupled_decay: bool, label: &str) -> Result<Self> {
        validate_non_neg_finite(lr, &format!("{label}::lr"))?;
        Ok(Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: default_wd,
            amsgrad: false,
            decoupled_decay,
            param_groups: Vec::new(),
            global_step: 0,
            state: BTreeMap::new(),
        })
    }

    fn step_impl(
        &mut self,
        kind: &str,
        store: &ParamStore,
        grads: &GradStore,
    ) -> Result<StepStats> {
        let (prepared, skipped) = collect_and_validate_updates(
            store,
            grads,
            self.lr,
            self.weight_decay,
            &self.param_groups,
        )?;

        let mut staged: Vec<(String, Param, Tensor, ParamOptimState)> =
            Vec::with_capacity(prepared.len());

        for item in prepared {
            let (mut p_val, orig_dt) = to_compute_tensor(&item.param.as_eval_tensor())?;
            let (mut g_val, _) = to_compute_tensor(&item.grad)?;

            if item.hp.weight_decay != 0.0 {
                if self.decoupled_decay {
                    p_val = p_val
                        .affine(1.0 - item.hp.lr * item.hp.weight_decay, 0.0)
                        .map_err(map_opt_err)?;
                } else {
                    g_val = g_val
                        .add(
                            &p_val
                                .affine(item.hp.weight_decay, 0.0)
                                .map_err(map_opt_err)?,
                        )
                        .map_err(map_opt_err)?;
                }
            }

            let prev = self.state.get(&item.name);
            let next_step = prev.map_or(1, |s| s.step.saturating_add(1));

            let prev_m = match prev.and_then(|s| s.tensors.get("exp_avg")) {
                Some(t) => {
                    validate_state_tensor(
                        &item.name,
                        "exp_avg",
                        t,
                        &p_val.shape(),
                        p_val.dtype(),
                        &p_val.device(),
                    )?;
                    t.clone()
                }
                None => p_val.zeros_like().map_err(map_opt_err)?,
            };
            let prev_v = match prev.and_then(|s| s.tensors.get("exp_avg_sq")) {
                Some(t) => {
                    validate_state_tensor(
                        &item.name,
                        "exp_avg_sq",
                        t,
                        &p_val.shape(),
                        p_val.dtype(),
                        &p_val.device(),
                    )?;
                    t.clone()
                }
                None => p_val.zeros_like().map_err(map_opt_err)?,
            };

            let m = prev_m
                .affine(self.beta1, 0.0)
                .map_err(map_opt_err)?
                .add(&g_val.affine(1.0 - self.beta1, 0.0).map_err(map_opt_err)?)
                .map_err(map_opt_err)?
                .detach();
            let g_sq = g_val.sqr().map_err(map_opt_err)?;
            let v = prev_v
                .affine(self.beta2, 0.0)
                .map_err(map_opt_err)?
                .add(&g_sq.affine(1.0 - self.beta2, 0.0).map_err(map_opt_err)?)
                .map_err(map_opt_err)?
                .detach();

            let bias_correction1 = 1.0 - self.beta1.powf(next_step as f64);
            let bias_correction2 = 1.0 - self.beta2.powf(next_step as f64);

            let mut next_tensors = BTreeMap::new();
            let v_for_denom = if self.amsgrad {
                let prev_max = match prev.and_then(|s| s.tensors.get("max_exp_avg_sq")) {
                    Some(t) => {
                        validate_state_tensor(
                            &item.name,
                            "max_exp_avg_sq",
                            t,
                            &p_val.shape(),
                            p_val.dtype(),
                            &p_val.device(),
                        )?;
                        t.clone()
                    }
                    None => p_val.zeros_like().map_err(map_opt_err)?,
                };
                let max_v = prev_max.maximum(&v).map_err(map_opt_err)?.detach();
                next_tensors.insert("max_exp_avg_sq".to_string(), max_v.clone());
                max_v
            } else {
                v.clone()
            };

            let denom = v_for_denom
                .affine(1.0 / bias_correction2, 0.0)
                .map_err(map_opt_err)?
                .sqrt()
                .map_err(map_opt_err)?
                .affine(1.0, self.eps)
                .map_err(map_opt_err)?;
            let step_size = item.hp.lr / bias_correction1;
            let update_term = m
                .div(&denom)
                .map_err(map_opt_err)?
                .affine(step_size, 0.0)
                .map_err(map_opt_err)?;
            let updated_compute = p_val.sub(&update_term).map_err(map_opt_err)?;
            let updated = from_compute_tensor(updated_compute, orig_dt)?;
            if !updated.is_all_finite().map_err(map_opt_err)? {
                return Err(StanzaError::optimizer(format!(
                    "{kind} update produced non-finite values for parameter '{}'",
                    item.name
                )));
            }

            next_tensors.insert("exp_avg".to_string(), m);
            next_tensors.insert("exp_avg_sq".to_string(), v);

            staged.push((
                item.name,
                item.param,
                updated.detach(),
                ParamOptimState {
                    step: next_step,
                    tensors: next_tensors,
                    scalars: BTreeMap::new(),
                },
            ));
        }

        let updated_count = staged.len();
        for (name, param, updated, pstate) in staged {
            param.set(&updated).map_err(map_opt_err)?;
            self.state.insert(name, pstate);
        }
        self.global_step = self.global_step.saturating_add(1);

        Ok(StepStats {
            updated_params: updated_count,
            skipped_params: skipped,
            global_step: self.global_step,
            effective_lr: self.lr,
        })
    }
}

/// Adam optimizer with coupled L2 weight decay and optional AMSGrad variant (`amsgrad = false` default).
#[derive(Debug, Clone)]
pub struct Adam {
    core: AdamCore,
}

impl Adam {
    /// Creates an [`Adam`] optimizer using PyTorch/Stanza defaults (`betas = (0.9, 0.999)`, `eps = 1e-8`, `weight_decay = 0.0`, `amsgrad = false`).
    pub fn new(lr: f64) -> Result<Self> {
        Ok(Self {
            core: AdamCore::new(lr, 0.0, false, "Adam")?,
        })
    }

    /// Sets `(beta1, beta2)` moment decay rates (`0.0 <= beta < 1.0`).
    pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Result<Self> {
        validate_unit_open_upper(beta1, "Adam::beta1")?;
        validate_unit_open_upper(beta2, "Adam::beta2")?;
        self.core.beta1 = beta1;
        self.core.beta2 = beta2;
        Ok(self)
    }

    /// Sets numerical stability epsilon (`> 0.0`).
    pub fn with_eps(mut self, eps: f64) -> Result<Self> {
        validate_pos_finite(eps, "Adam::eps")?;
        self.core.eps = eps;
        Ok(self)
    }

    /// Sets coupled L2 weight decay (`>= 0.0`).
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        validate_non_neg_finite(weight_decay, "Adam::weight_decay")?;
        self.core.weight_decay = weight_decay;
        Ok(self)
    }

    /// Enables or disables the AMSGrad variant.
    pub const fn with_amsgrad(mut self, amsgrad: bool) -> Self {
        self.core.amsgrad = amsgrad;
        self
    }

    /// Attaches parameter-group override rules.
    pub fn with_param_groups(mut self, rules: Vec<ParamGroupRule>) -> Result<Self> {
        validate_rules(&rules)?;
        self.core.param_groups = rules;
        Ok(self)
    }

    /// Returns whether the AMSGrad variant is enabled.
    pub const fn is_amsgrad(&self) -> bool {
        self.core.amsgrad
    }
}

impl Optimizer for Adam {
    fn kind(&self) -> &'static str {
        "adam"
    }

    fn learning_rate(&self) -> f64 {
        self.core.lr
    }

    fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        validate_non_neg_finite(lr, "Adam::lr")?;
        self.core.lr = lr;
        Ok(())
    }

    fn global_step(&self) -> u64 {
        self.core.global_step
    }

    fn step(&mut self, store: &ParamStore, grads: &GradStore) -> Result<StepStats> {
        self.core.step_impl("Adam", store, grads)
    }

    fn export_state(&self) -> OptimizerState {
        OptimizerState {
            optimizer_kind: self.kind().to_string(),
            global_step: self.core.global_step,
            params: self.core.state.clone(),
        }
    }

    fn load_state(&mut self, state: &OptimizerState) -> Result<()> {
        let cloned = validate_common_load_state(self.kind(), state)?;
        self.core.global_step = state.global_step;
        self.core.state = cloned;
        Ok(())
    }

    fn clear_state(&mut self) {
        self.core.global_step = 0;
        self.core.state.clear();
    }
}

/// AdamW optimizer with decoupled weight decay and optional AMSGrad variant (`amsgrad = false` default).
#[derive(Debug, Clone)]
pub struct AdamW {
    core: AdamCore,
}

impl AdamW {
    /// Creates an [`AdamW`] optimizer using PyTorch/Stanza defaults (`betas = (0.9, 0.999)`, `eps = 1e-8`, `weight_decay = 0.01`, `amsgrad = false`).
    pub fn new(lr: f64) -> Result<Self> {
        Ok(Self {
            core: AdamCore::new(lr, 0.01, true, "AdamW")?,
        })
    }

    /// Sets `(beta1, beta2)` moment decay rates (`0.0 <= beta < 1.0`).
    pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Result<Self> {
        validate_unit_open_upper(beta1, "AdamW::beta1")?;
        validate_unit_open_upper(beta2, "AdamW::beta2")?;
        self.core.beta1 = beta1;
        self.core.beta2 = beta2;
        Ok(self)
    }

    /// Sets numerical stability epsilon (`> 0.0`).
    pub fn with_eps(mut self, eps: f64) -> Result<Self> {
        validate_pos_finite(eps, "AdamW::eps")?;
        self.core.eps = eps;
        Ok(self)
    }

    /// Sets decoupled weight decay (`>= 0.0`).
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        validate_non_neg_finite(weight_decay, "AdamW::weight_decay")?;
        self.core.weight_decay = weight_decay;
        Ok(self)
    }

    /// Enables or disables the AMSGrad variant.
    pub const fn with_amsgrad(mut self, amsgrad: bool) -> Self {
        self.core.amsgrad = amsgrad;
        self
    }

    /// Attaches parameter-group override rules.
    pub fn with_param_groups(mut self, rules: Vec<ParamGroupRule>) -> Result<Self> {
        validate_rules(&rules)?;
        self.core.param_groups = rules;
        Ok(self)
    }

    /// Returns whether the AMSGrad variant is enabled.
    pub const fn is_amsgrad(&self) -> bool {
        self.core.amsgrad
    }
}

impl Optimizer for AdamW {
    fn kind(&self) -> &'static str {
        "adamw"
    }

    fn learning_rate(&self) -> f64 {
        self.core.lr
    }

    fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        validate_non_neg_finite(lr, "AdamW::lr")?;
        self.core.lr = lr;
        Ok(())
    }

    fn global_step(&self) -> u64 {
        self.core.global_step
    }

    fn step(&mut self, store: &ParamStore, grads: &GradStore) -> Result<StepStats> {
        self.core.step_impl("AdamW", store, grads)
    }

    fn export_state(&self) -> OptimizerState {
        OptimizerState {
            optimizer_kind: self.kind().to_string(),
            global_step: self.core.global_step,
            params: self.core.state.clone(),
        }
    }

    fn load_state(&mut self, state: &OptimizerState) -> Result<()> {
        let cloned = validate_common_load_state(self.kind(), state)?;
        self.core.global_step = state.global_step;
        self.core.state = cloned;
        Ok(())
    }

    fn clear_state(&mut self) {
        self.core.global_step = 0;
        self.core.state.clear();
    }
}

// ---------------------------------------------------------------------------
// 4. AdaGrad
// ---------------------------------------------------------------------------

/// AdaGrad optimizer with optional learning-rate decay and coupled L2 weight decay.
#[derive(Debug, Clone)]
pub struct AdaGrad {
    lr: f64,
    lr_decay: f64,
    weight_decay: f64,
    initial_accumulator_value: f64,
    eps: f64,
    param_groups: Vec<ParamGroupRule>,
    global_step: u64,
    state: BTreeMap<String, ParamOptimState>,
}

impl AdaGrad {
    /// Creates an [`AdaGrad`] optimizer using PyTorch/Stanza defaults (`eps = 1e-10`, `lr_decay = 0.0`, `weight_decay = 0.0`).
    pub fn new(lr: f64) -> Result<Self> {
        validate_non_neg_finite(lr, "AdaGrad::lr")?;
        Ok(Self {
            lr,
            lr_decay: 0.0,
            weight_decay: 0.0,
            initial_accumulator_value: 0.0,
            eps: 1e-10,
            param_groups: Vec::new(),
            global_step: 0,
            state: BTreeMap::new(),
        })
    }

    /// Sets learning-rate decay (`>= 0.0`).
    pub fn with_lr_decay(mut self, lr_decay: f64) -> Result<Self> {
        validate_non_neg_finite(lr_decay, "AdaGrad::lr_decay")?;
        self.lr_decay = lr_decay;
        Ok(self)
    }

    /// Sets coupled L2 weight decay (`>= 0.0`).
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        validate_non_neg_finite(weight_decay, "AdaGrad::weight_decay")?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Sets initial accumulator value (`>= 0.0`).
    pub fn with_initial_accumulator_value(mut self, value: f64) -> Result<Self> {
        validate_non_neg_finite(value, "AdaGrad::initial_accumulator_value")?;
        self.initial_accumulator_value = value;
        Ok(self)
    }

    /// Sets numerical stability epsilon (`> 0.0`).
    pub fn with_eps(mut self, eps: f64) -> Result<Self> {
        validate_pos_finite(eps, "AdaGrad::eps")?;
        self.eps = eps;
        Ok(self)
    }

    /// Attaches parameter-group override rules.
    pub fn with_param_groups(mut self, rules: Vec<ParamGroupRule>) -> Result<Self> {
        validate_rules(&rules)?;
        self.param_groups = rules;
        Ok(self)
    }
}

impl Optimizer for AdaGrad {
    fn kind(&self) -> &'static str {
        "adagrad"
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        validate_non_neg_finite(lr, "AdaGrad::lr")?;
        self.lr = lr;
        Ok(())
    }

    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn step(&mut self, store: &ParamStore, grads: &GradStore) -> Result<StepStats> {
        let (prepared, skipped) = collect_and_validate_updates(
            store,
            grads,
            self.lr,
            self.weight_decay,
            &self.param_groups,
        )?;

        let mut staged: Vec<(String, Param, Tensor, ParamOptimState)> =
            Vec::with_capacity(prepared.len());

        for item in prepared {
            let (p_val, orig_dt) = to_compute_tensor(&item.param.as_eval_tensor())?;
            let (mut g_val, _) = to_compute_tensor(&item.grad)?;
            if item.hp.weight_decay != 0.0 {
                g_val = g_val
                    .add(
                        &p_val
                            .affine(item.hp.weight_decay, 0.0)
                            .map_err(map_opt_err)?,
                    )
                    .map_err(map_opt_err)?;
            }

            let prev = self.state.get(&item.name);
            let next_step = prev.map_or(1, |s| s.step.saturating_add(1));

            let prev_sum = match prev.and_then(|s| s.tensors.get("sum")) {
                Some(t) => {
                    validate_state_tensor(
                        &item.name,
                        "sum",
                        t,
                        &p_val.shape(),
                        p_val.dtype(),
                        &p_val.device(),
                    )?;
                    t.clone()
                }
                None => Tensor::full(
                    self.initial_accumulator_value,
                    p_val.shape(),
                    p_val.dtype(),
                    &p_val.device(),
                )
                .map_err(map_opt_err)?,
            };

            let clr = item.hp.lr / (1.0 + ((next_step - 1) as f64) * self.lr_decay);
            let sum = prev_sum
                .add(&g_val.sqr().map_err(map_opt_err)?)
                .map_err(map_opt_err)?
                .detach();
            let std = sum
                .sqrt()
                .map_err(map_opt_err)?
                .affine(1.0, self.eps)
                .map_err(map_opt_err)?;
            let updated_compute = p_val
                .sub(
                    &g_val
                        .div(&std)
                        .map_err(map_opt_err)?
                        .affine(clr, 0.0)
                        .map_err(map_opt_err)?,
                )
                .map_err(map_opt_err)?;
            let updated = from_compute_tensor(updated_compute, orig_dt)?;
            if !updated.is_all_finite().map_err(map_opt_err)? {
                return Err(StanzaError::optimizer(format!(
                    "AdaGrad update produced non-finite values for parameter '{}'",
                    item.name
                )));
            }

            let mut next_tensors = BTreeMap::new();
            next_tensors.insert("sum".to_string(), sum);
            staged.push((
                item.name,
                item.param,
                updated.detach(),
                ParamOptimState {
                    step: next_step,
                    tensors: next_tensors,
                    scalars: BTreeMap::new(),
                },
            ));
        }

        let updated_count = staged.len();
        for (name, param, updated, pstate) in staged {
            param.set(&updated).map_err(map_opt_err)?;
            self.state.insert(name, pstate);
        }
        self.global_step = self.global_step.saturating_add(1);

        Ok(StepStats {
            updated_params: updated_count,
            skipped_params: skipped,
            global_step: self.global_step,
            effective_lr: self.lr,
        })
    }

    fn export_state(&self) -> OptimizerState {
        OptimizerState {
            optimizer_kind: self.kind().to_string(),
            global_step: self.global_step,
            params: self.state.clone(),
        }
    }

    fn load_state(&mut self, state: &OptimizerState) -> Result<()> {
        let cloned = validate_common_load_state(self.kind(), state)?;
        self.global_step = state.global_step;
        self.state = cloned;
        Ok(())
    }

    fn clear_state(&mut self) {
        self.global_step = 0;
        self.state.clear();
    }
}

// ---------------------------------------------------------------------------
// 5. AdaDelta
// ---------------------------------------------------------------------------

/// AdaDelta optimizer with moving-average squared gradient and update accumulators.
#[derive(Debug, Clone)]
pub struct AdaDelta {
    lr: f64,
    rho: f64,
    eps: f64,
    weight_decay: f64,
    param_groups: Vec<ParamGroupRule>,
    global_step: u64,
    state: BTreeMap<String, ParamOptimState>,
}

impl AdaDelta {
    /// Creates an [`AdaDelta`] optimizer using PyTorch/Stanza defaults (`rho = 0.9`, `eps = 1e-6`, `weight_decay = 0.0`).
    pub fn new(lr: f64) -> Result<Self> {
        validate_non_neg_finite(lr, "AdaDelta::lr")?;
        Ok(Self {
            lr,
            rho: 0.9,
            eps: 1e-6,
            weight_decay: 0.0,
            param_groups: Vec::new(),
            global_step: 0,
            state: BTreeMap::new(),
        })
    }

    /// Sets smoothing constant `rho` (`0.0 <= rho <= 1.0`).
    pub fn with_rho(mut self, rho: f64) -> Result<Self> {
        validate_unit_closed(rho, "AdaDelta::rho")?;
        self.rho = rho;
        Ok(self)
    }

    /// Sets numerical stability epsilon (`> 0.0`).
    pub fn with_eps(mut self, eps: f64) -> Result<Self> {
        validate_pos_finite(eps, "AdaDelta::eps")?;
        self.eps = eps;
        Ok(self)
    }

    /// Sets coupled L2 weight decay (`>= 0.0`).
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        validate_non_neg_finite(weight_decay, "AdaDelta::weight_decay")?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Attaches parameter-group override rules.
    pub fn with_param_groups(mut self, rules: Vec<ParamGroupRule>) -> Result<Self> {
        validate_rules(&rules)?;
        self.param_groups = rules;
        Ok(self)
    }
}

impl Optimizer for AdaDelta {
    fn kind(&self) -> &'static str {
        "adadelta"
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        validate_non_neg_finite(lr, "AdaDelta::lr")?;
        self.lr = lr;
        Ok(())
    }

    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn step(&mut self, store: &ParamStore, grads: &GradStore) -> Result<StepStats> {
        let (prepared, skipped) = collect_and_validate_updates(
            store,
            grads,
            self.lr,
            self.weight_decay,
            &self.param_groups,
        )?;

        let mut staged: Vec<(String, Param, Tensor, ParamOptimState)> =
            Vec::with_capacity(prepared.len());

        for item in prepared {
            let (p_val, orig_dt) = to_compute_tensor(&item.param.as_eval_tensor())?;
            let (mut g_val, _) = to_compute_tensor(&item.grad)?;
            if item.hp.weight_decay != 0.0 {
                g_val = g_val
                    .add(
                        &p_val
                            .affine(item.hp.weight_decay, 0.0)
                            .map_err(map_opt_err)?,
                    )
                    .map_err(map_opt_err)?;
            }

            let prev = self.state.get(&item.name);
            let next_step = prev.map_or(1, |s| s.step.saturating_add(1));

            let prev_sq = match prev.and_then(|s| s.tensors.get("square_avg")) {
                Some(t) => {
                    validate_state_tensor(
                        &item.name,
                        "square_avg",
                        t,
                        &p_val.shape(),
                        p_val.dtype(),
                        &p_val.device(),
                    )?;
                    t.clone()
                }
                None => p_val.zeros_like().map_err(map_opt_err)?,
            };
            let prev_acc = match prev.and_then(|s| s.tensors.get("acc_delta")) {
                Some(t) => {
                    validate_state_tensor(
                        &item.name,
                        "acc_delta",
                        t,
                        &p_val.shape(),
                        p_val.dtype(),
                        &p_val.device(),
                    )?;
                    t.clone()
                }
                None => p_val.zeros_like().map_err(map_opt_err)?,
            };

            let square_avg = prev_sq
                .affine(self.rho, 0.0)
                .map_err(map_opt_err)?
                .add(
                    &g_val
                        .sqr()
                        .map_err(map_opt_err)?
                        .affine(1.0 - self.rho, 0.0)
                        .map_err(map_opt_err)?,
                )
                .map_err(map_opt_err)?
                .detach();
            let std = square_avg
                .affine(1.0, self.eps)
                .map_err(map_opt_err)?
                .sqrt()
                .map_err(map_opt_err)?;
            let rms_delta = prev_acc
                .affine(1.0, self.eps)
                .map_err(map_opt_err)?
                .sqrt()
                .map_err(map_opt_err)?;
            let delta = rms_delta
                .div(&std)
                .map_err(map_opt_err)?
                .mul(&g_val)
                .map_err(map_opt_err)?;
            let acc_delta = prev_acc
                .affine(self.rho, 0.0)
                .map_err(map_opt_err)?
                .add(
                    &delta
                        .sqr()
                        .map_err(map_opt_err)?
                        .affine(1.0 - self.rho, 0.0)
                        .map_err(map_opt_err)?,
                )
                .map_err(map_opt_err)?
                .detach();

            let updated_compute = p_val
                .sub(&delta.affine(item.hp.lr, 0.0).map_err(map_opt_err)?)
                .map_err(map_opt_err)?;
            let updated = from_compute_tensor(updated_compute, orig_dt)?;
            if !updated.is_all_finite().map_err(map_opt_err)? {
                return Err(StanzaError::optimizer(format!(
                    "AdaDelta update produced non-finite values for parameter '{}'",
                    item.name
                )));
            }

            let mut next_tensors = BTreeMap::new();
            next_tensors.insert("square_avg".to_string(), square_avg);
            next_tensors.insert("acc_delta".to_string(), acc_delta);
            staged.push((
                item.name,
                item.param,
                updated.detach(),
                ParamOptimState {
                    step: next_step,
                    tensors: next_tensors,
                    scalars: BTreeMap::new(),
                },
            ));
        }

        let updated_count = staged.len();
        for (name, param, updated, pstate) in staged {
            param.set(&updated).map_err(map_opt_err)?;
            self.state.insert(name, pstate);
        }
        self.global_step = self.global_step.saturating_add(1);

        Ok(StepStats {
            updated_params: updated_count,
            skipped_params: skipped,
            global_step: self.global_step,
            effective_lr: self.lr,
        })
    }

    fn export_state(&self) -> OptimizerState {
        OptimizerState {
            optimizer_kind: self.kind().to_string(),
            global_step: self.global_step,
            params: self.state.clone(),
        }
    }

    fn load_state(&mut self, state: &OptimizerState) -> Result<()> {
        let cloned = validate_common_load_state(self.kind(), state)?;
        self.global_step = state.global_step;
        self.state = cloned;
        Ok(())
    }

    fn clear_state(&mut self) {
        self.global_step = 0;
        self.state.clear();
    }
}

// ---------------------------------------------------------------------------
// 6. RmsProp
// ---------------------------------------------------------------------------

/// RMSProp optimizer with optional momentum, centered variance normalization, and L2 weight decay.
#[derive(Debug, Clone)]
pub struct RmsProp {
    lr: f64,
    alpha: f64,
    eps: f64,
    weight_decay: f64,
    momentum: f64,
    centered: bool,
    param_groups: Vec<ParamGroupRule>,
    global_step: u64,
    state: BTreeMap<String, ParamOptimState>,
}

impl RmsProp {
    /// Creates an [`RmsProp`] optimizer using PyTorch/Stanza defaults (`alpha = 0.99`, `eps = 1e-8`, `weight_decay = 0.0`, `momentum = 0.0`, `centered = false`).
    pub fn new(lr: f64) -> Result<Self> {
        validate_non_neg_finite(lr, "RmsProp::lr")?;
        Ok(Self {
            lr,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
            param_groups: Vec::new(),
            global_step: 0,
            state: BTreeMap::new(),
        })
    }

    /// Sets smoothing constant `alpha` (`0.0 <= alpha <= 1.0`).
    pub fn with_alpha(mut self, alpha: f64) -> Result<Self> {
        validate_unit_closed(alpha, "RmsProp::alpha")?;
        self.alpha = alpha;
        Ok(self)
    }

    /// Sets numerical stability epsilon (`> 0.0`).
    pub fn with_eps(mut self, eps: f64) -> Result<Self> {
        validate_pos_finite(eps, "RmsProp::eps")?;
        self.eps = eps;
        Ok(self)
    }

    /// Sets coupled L2 weight decay (`>= 0.0`).
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        validate_non_neg_finite(weight_decay, "RmsProp::weight_decay")?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Sets momentum factor (`>= 0.0`).
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self> {
        validate_non_neg_finite(momentum, "RmsProp::momentum")?;
        self.momentum = momentum;
        Ok(self)
    }

    /// Enables or disables centered RMSProp.
    pub const fn with_centered(mut self, centered: bool) -> Self {
        self.centered = centered;
        self
    }

    /// Attaches parameter-group override rules.
    pub fn with_param_groups(mut self, rules: Vec<ParamGroupRule>) -> Result<Self> {
        validate_rules(&rules)?;
        self.param_groups = rules;
        Ok(self)
    }
}

impl Optimizer for RmsProp {
    fn kind(&self) -> &'static str {
        "rmsprop"
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        validate_non_neg_finite(lr, "RmsProp::lr")?;
        self.lr = lr;
        Ok(())
    }

    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn step(&mut self, store: &ParamStore, grads: &GradStore) -> Result<StepStats> {
        let (prepared, skipped) = collect_and_validate_updates(
            store,
            grads,
            self.lr,
            self.weight_decay,
            &self.param_groups,
        )?;

        let mut staged: Vec<(String, Param, Tensor, ParamOptimState)> =
            Vec::with_capacity(prepared.len());

        for item in prepared {
            let (p_val, orig_dt) = to_compute_tensor(&item.param.as_eval_tensor())?;
            let (mut g_val, _) = to_compute_tensor(&item.grad)?;
            if item.hp.weight_decay != 0.0 {
                g_val = g_val
                    .add(
                        &p_val
                            .affine(item.hp.weight_decay, 0.0)
                            .map_err(map_opt_err)?,
                    )
                    .map_err(map_opt_err)?;
            }

            let prev = self.state.get(&item.name);
            let next_step = prev.map_or(1, |s| s.step.saturating_add(1));

            let prev_sq = match prev.and_then(|s| s.tensors.get("square_avg")) {
                Some(t) => {
                    validate_state_tensor(
                        &item.name,
                        "square_avg",
                        t,
                        &p_val.shape(),
                        p_val.dtype(),
                        &p_val.device(),
                    )?;
                    t.clone()
                }
                None => p_val.zeros_like().map_err(map_opt_err)?,
            };

            let square_avg = prev_sq
                .affine(self.alpha, 0.0)
                .map_err(map_opt_err)?
                .add(
                    &g_val
                        .sqr()
                        .map_err(map_opt_err)?
                        .affine(1.0 - self.alpha, 0.0)
                        .map_err(map_opt_err)?,
                )
                .map_err(map_opt_err)?
                .detach();

            let mut next_tensors = BTreeMap::new();
            next_tensors.insert("square_avg".to_string(), square_avg.clone());

            let avg = if self.centered {
                let prev_ga = match prev.and_then(|s| s.tensors.get("grad_avg")) {
                    Some(t) => {
                        validate_state_tensor(
                            &item.name,
                            "grad_avg",
                            t,
                            &p_val.shape(),
                            p_val.dtype(),
                            &p_val.device(),
                        )?;
                        t.clone()
                    }
                    None => p_val.zeros_like().map_err(map_opt_err)?,
                };
                let grad_avg = prev_ga
                    .affine(self.alpha, 0.0)
                    .map_err(map_opt_err)?
                    .add(&g_val.affine(1.0 - self.alpha, 0.0).map_err(map_opt_err)?)
                    .map_err(map_opt_err)?
                    .detach();
                next_tensors.insert("grad_avg".to_string(), grad_avg.clone());
                let zeros = p_val.zeros_like().map_err(map_opt_err)?;
                let var = square_avg
                    .sub(&grad_avg.sqr().map_err(map_opt_err)?)
                    .map_err(map_opt_err)?
                    .maximum(&zeros)
                    .map_err(map_opt_err)?;
                var.sqrt()
                    .map_err(map_opt_err)?
                    .affine(1.0, self.eps)
                    .map_err(map_opt_err)?
            } else {
                square_avg
                    .sqrt()
                    .map_err(map_opt_err)?
                    .affine(1.0, self.eps)
                    .map_err(map_opt_err)?
            };

            let step_dir = if self.momentum > 0.0 {
                let prev_buf = match prev.and_then(|s| s.tensors.get("momentum_buffer")) {
                    Some(t) => {
                        validate_state_tensor(
                            &item.name,
                            "momentum_buffer",
                            t,
                            &p_val.shape(),
                            p_val.dtype(),
                            &p_val.device(),
                        )?;
                        t.clone()
                    }
                    None => p_val.zeros_like().map_err(map_opt_err)?,
                };
                let buf = prev_buf
                    .affine(self.momentum, 0.0)
                    .map_err(map_opt_err)?
                    .add(&g_val.div(&avg).map_err(map_opt_err)?)
                    .map_err(map_opt_err)?
                    .detach();
                next_tensors.insert("momentum_buffer".to_string(), buf.clone());
                buf
            } else {
                g_val.div(&avg).map_err(map_opt_err)?
            };

            let updated_compute = p_val
                .sub(&step_dir.affine(item.hp.lr, 0.0).map_err(map_opt_err)?)
                .map_err(map_opt_err)?;
            let updated = from_compute_tensor(updated_compute, orig_dt)?;
            if !updated.is_all_finite().map_err(map_opt_err)? {
                return Err(StanzaError::optimizer(format!(
                    "RmsProp update produced non-finite values for parameter '{}'",
                    item.name
                )));
            }

            staged.push((
                item.name,
                item.param,
                updated.detach(),
                ParamOptimState {
                    step: next_step,
                    tensors: next_tensors,
                    scalars: BTreeMap::new(),
                },
            ));
        }

        let updated_count = staged.len();
        for (name, param, updated, pstate) in staged {
            param.set(&updated).map_err(map_opt_err)?;
            self.state.insert(name, pstate);
        }
        self.global_step = self.global_step.saturating_add(1);

        Ok(StepStats {
            updated_params: updated_count,
            skipped_params: skipped,
            global_step: self.global_step,
            effective_lr: self.lr,
        })
    }

    fn export_state(&self) -> OptimizerState {
        OptimizerState {
            optimizer_kind: self.kind().to_string(),
            global_step: self.global_step,
            params: self.state.clone(),
        }
    }

    fn load_state(&mut self, state: &OptimizerState) -> Result<()> {
        let cloned = validate_common_load_state(self.kind(), state)?;
        self.global_step = state.global_step;
        self.state = cloned;
        Ok(())
    }

    fn clear_state(&mut self) {
        self.global_step = 0;
        self.state.clear();
    }
}

// ---------------------------------------------------------------------------
// Factory aligned with upstream Stanza utils.get_optimizer
// ---------------------------------------------------------------------------

/// Configuration record accepted by [`build_optimizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct OptimizerConfig {
    /// Optimizer name: `"sgd"`, `"adam"`, `"adamw"`, `"adagrad"`, `"adadelta"`, `"rmsprop"`,
    /// or Stanza aliases `"amsgrad"` (`Adam` with `amsgrad=true`) and `"amsgradw"` (`AdamW` with `amsgrad=true`).
    pub name: String,
    /// Base learning rate.
    pub lr: f64,
    /// Optional weight decay override.
    pub weight_decay: Option<f64>,
    /// Optional `(beta1, beta2)` tuple for `Adam` / `AdamW`.
    pub betas: Option<(f64, f64)>,
    /// Optional numerical stability epsilon.
    pub eps: Option<f64>,
    /// Optional momentum for `Sgd` / `RmsProp`.
    pub momentum: Option<f64>,
    /// Optional dampening for `Sgd`.
    pub dampening: Option<f64>,
    /// Optional Nesterov toggle for `Sgd`.
    pub nesterov: Option<bool>,
    /// Optional smoothing constant `rho` for `AdaDelta`.
    pub rho: Option<f64>,
    /// Optional smoothing constant `alpha` for `RmsProp`.
    pub alpha: Option<f64>,
    /// Optional centered variance toggle for `RmsProp`.
    pub centered: Option<bool>,
    /// Optional learning-rate decay for `AdaGrad`.
    pub lr_decay: Option<f64>,
    /// Optional AMSGrad toggle for `Adam` / `AdamW`.
    pub amsgrad: Option<bool>,
    /// Optional per-parameter override rules.
    pub param_groups: Vec<ParamGroupRule>,
}

impl OptimizerConfig {
    /// Creates a minimal [`OptimizerConfig`] with `name` and `lr`.
    pub fn new(name: impl Into<String>, lr: f64) -> Self {
        Self {
            name: name.into(),
            lr,
            weight_decay: None,
            betas: None,
            eps: None,
            momentum: None,
            dampening: None,
            nesterov: None,
            rho: None,
            alpha: None,
            centered: None,
            lr_decay: None,
            amsgrad: None,
            param_groups: Vec::new(),
        }
    }

    /// Sets weight decay.
    pub const fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = Some(weight_decay);
        self
    }

    /// Sets `(beta1, beta2)`.
    pub const fn with_betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.betas = Some((beta1, beta2));
        self
    }

    /// Sets epsilon.
    pub const fn with_eps(mut self, eps: f64) -> Self {
        self.eps = Some(eps);
        self
    }

    /// Sets momentum.
    pub const fn with_momentum(mut self, momentum: f64) -> Self {
        self.momentum = Some(momentum);
        self
    }

    /// Sets AMSGrad flag.
    pub const fn with_amsgrad(mut self, amsgrad: bool) -> Self {
        self.amsgrad = Some(amsgrad);
        self
    }

    /// Sets parameter-group rules.
    pub fn with_param_groups(mut self, rules: Vec<ParamGroupRule>) -> Self {
        self.param_groups = rules;
        self
    }
}

/// Builds a boxed [`Optimizer`] from [`OptimizerConfig`], supporting the six canonical optimizers
/// plus Stanza's `"amsgrad"` and `"amsgradw"` aliases.
///
/// Unsupported optimizer names (e.g., `"adamax"`, `"adabelief"`, `"madgrad"`) return
/// [`StanzaError::Optimizer`] (`E405`).
pub fn build_optimizer(config: &OptimizerConfig) -> Result<Box<dyn Optimizer>> {
    // DD:DQ-112 — Supports 6 canonical optimizers plus Stanza amsgrad/amsgradw aliases and rejects others with E405.
    let key = config.name.trim().to_ascii_lowercase();
    match key.as_str() {
        "sgd" => {
            let mut opt = Sgd::new(config.lr)?;
            if let Some(m) = config.momentum {
                opt = opt.with_momentum(m)?;
            }
            if let Some(d) = config.dampening {
                opt = opt.with_dampening(d)?;
            }
            if let Some(wd) = config.weight_decay {
                opt = opt.with_weight_decay(wd)?;
            }
            if let Some(n) = config.nesterov {
                opt = opt.with_nesterov(n)?;
            }
            if !config.param_groups.is_empty() {
                opt = opt.with_param_groups(config.param_groups.clone())?;
            }
            Ok(Box::new(opt))
        }
        "adam" | "amsgrad" => {
            let mut opt = Adam::new(config.lr)?;
            if let Some((b1, b2)) = config.betas {
                opt = opt.with_betas(b1, b2)?;
            }
            if let Some(eps) = config.eps {
                opt = opt.with_eps(eps)?;
            }
            if let Some(wd) = config.weight_decay {
                opt = opt.with_weight_decay(wd)?;
            }
            let amsgrad = if key == "amsgrad" {
                true
            } else {
                config.amsgrad.unwrap_or(false)
            };
            opt = opt.with_amsgrad(amsgrad);
            if !config.param_groups.is_empty() {
                opt = opt.with_param_groups(config.param_groups.clone())?;
            }
            Ok(Box::new(opt))
        }
        "adamw" | "amsgradw" => {
            let mut opt = AdamW::new(config.lr)?;
            if let Some((b1, b2)) = config.betas {
                opt = opt.with_betas(b1, b2)?;
            }
            if let Some(eps) = config.eps {
                opt = opt.with_eps(eps)?;
            }
            if let Some(wd) = config.weight_decay {
                opt = opt.with_weight_decay(wd)?;
            }
            let amsgrad = if key == "amsgradw" {
                true
            } else {
                config.amsgrad.unwrap_or(false)
            };
            opt = opt.with_amsgrad(amsgrad);
            if !config.param_groups.is_empty() {
                opt = opt.with_param_groups(config.param_groups.clone())?;
            }
            Ok(Box::new(opt))
        }
        "adagrad" => {
            let mut opt = AdaGrad::new(config.lr)?;
            if let Some(d) = config.lr_decay {
                opt = opt.with_lr_decay(d)?;
            }
            if let Some(wd) = config.weight_decay {
                opt = opt.with_weight_decay(wd)?;
            }
            if let Some(eps) = config.eps {
                opt = opt.with_eps(eps)?;
            }
            if !config.param_groups.is_empty() {
                opt = opt.with_param_groups(config.param_groups.clone())?;
            }
            Ok(Box::new(opt))
        }
        "adadelta" => {
            let mut opt = AdaDelta::new(config.lr)?;
            if let Some(rho) = config.rho {
                opt = opt.with_rho(rho)?;
            }
            if let Some(eps) = config.eps {
                opt = opt.with_eps(eps)?;
            }
            if let Some(wd) = config.weight_decay {
                opt = opt.with_weight_decay(wd)?;
            }
            if !config.param_groups.is_empty() {
                opt = opt.with_param_groups(config.param_groups.clone())?;
            }
            Ok(Box::new(opt))
        }
        "rmsprop" => {
            let mut opt = RmsProp::new(config.lr)?;
            if let Some(alpha) = config.alpha {
                opt = opt.with_alpha(alpha)?;
            }
            if let Some(eps) = config.eps {
                opt = opt.with_eps(eps)?;
            }
            if let Some(wd) = config.weight_decay {
                opt = opt.with_weight_decay(wd)?;
            }
            if let Some(m) = config.momentum {
                opt = opt.with_momentum(m)?;
            }
            if let Some(c) = config.centered {
                opt = opt.with_centered(c);
            }
            if !config.param_groups.is_empty() {
                opt = opt.with_param_groups(config.param_groups.clone())?;
            }
            Ok(Box::new(opt))
        }
        _ => Err(StanzaError::optimizer(format!(
            "unsupported optimizer '{}': expected one of sgd, adam, adamw, adagrad, adadelta, rmsprop, amsgrad, amsgradw",
            config.name
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::ComputeDevice;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_nn_optim_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn optimizer_types_are_send_and_sync() {
        assert_send_sync::<ParamGroupRule>();
        assert_send_sync::<StepStats>();
        assert_send_sync::<ParamOptimState>();
        assert_send_sync::<OptimizerState>();
        assert_send_sync::<OptimizerConfig>();
        assert_send_sync::<Sgd>();
        assert_send_sync::<Adam>();
        assert_send_sync::<AdamW>();
        assert_send_sync::<AdaGrad>();
        assert_send_sync::<AdaDelta>();
        assert_send_sync::<RmsProp>();
        assert_send_sync::<Box<dyn Optimizer>>();
    }

    #[test]
    fn build_optimizer_supports_all_six_plus_aliases_and_rejects_unknown() {
        for name in [
            "sgd", "adam", "adamw", "adagrad", "adadelta", "rmsprop", "amsgrad", "amsgradw",
            "AdamW",
        ] {
            let opt = build_optimizer(&OptimizerConfig::new(name, 1e-3)).expect(name);
            assert!((opt.learning_rate() - 1e-3).abs() < 1e-12);
        }
        for bad in ["adamax", "adabelief", "madgrad", ""] {
            let err = build_optimizer(&OptimizerConfig::new(bad, 1e-3))
                .err()
                .expect("reject");
            assert_eq!(err.code(), "E405");
        }
    }

    #[test]
    fn pre_mutation_validation_prevents_partial_updates_on_non_finite_gradient() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let p1 = store
            .insert_tensor(
                "a.weight",
                Tensor::from_slice_f32(&[1.0, 2.0], [2], &dev).expect("t1"),
                true,
            )
            .expect("p1");
        let p2 = store
            .insert_tensor(
                "b.weight",
                Tensor::from_slice_f32(&[3.0, 4.0], [2], &dev).expect("t2"),
                true,
            )
            .expect("p2");

        let mut grads = GradStore::new();
        grads.insert_by_id(
            p1.tensor_id(),
            Tensor::from_slice_f32(&[0.5, 0.5], [2], &dev).expect("g1"),
        );
        grads.insert_by_id(
            p2.tensor_id(),
            Tensor::from_slice_f32(&[f32::NAN, 0.5], [2], &dev).expect("g2"),
        );

        let mut opt = Adam::new(0.1).expect("adam");
        let err = opt.step(&store, &grads).expect_err("nan grad");
        assert_eq!(err.code(), "E405");
        assert_eq!(opt.global_step(), 0);
        // p1 must remain completely untouched
        assert_eq!(
            p1.as_eval_tensor().to_vec_f32().expect("v1"),
            vec![1.0, 2.0]
        );
        assert_eq!(
            p2.as_eval_tensor().to_vec_f32().expect("v2"),
            vec![3.0, 4.0]
        );
    }

    #[test]
    fn param_group_rules_and_optimizer_state_checkpoint_round_trip_work() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let p_base = store
            .insert_tensor(
                "encoder.weight",
                Tensor::from_slice_f32(&[2.0], [1], &dev).expect("t1"),
                true,
            )
            .expect("p1");
        let p_bias = store
            .insert_tensor(
                "encoder.bias",
                Tensor::from_slice_f32(&[2.0], [1], &dev).expect("t2"),
                true,
            )
            .expect("p2");

        let mut opt = Sgd::new(0.1)
            .expect("sgd")
            .with_momentum(0.9)
            .expect("mom")
            .with_weight_decay(0.05)
            .expect("wd")
            .with_param_groups(vec![
                ParamGroupRule::match_contains("bias")
                    .with_lr_scale(0.5)
                    .with_weight_decay(0.0),
            ])
            .expect("groups");

        let mut grads = GradStore::new();
        grads.insert_by_id(
            p_base.tensor_id(),
            Tensor::from_slice_f32(&[1.0], [1], &dev).expect("g1"),
        );
        grads.insert_by_id(
            p_bias.tensor_id(),
            Tensor::from_slice_f32(&[1.0], [1], &dev).expect("g2"),
        );

        let stats = opt.step(&store, &grads).expect("step 1");
        assert_eq!(stats.updated_params, 2);
        // base: g = 1.0 + 0.05 * 2.0 = 1.1; new = 2.0 - 0.1 * 1.1 = 1.89
        // bias: wd=0, lr=0.05, g = 1.0; new = 2.0 - 0.05 * 1.0 = 1.95
        let v_base = p_base.as_eval_tensor().to_vec_f32().expect("v1")[0];
        let v_bias = p_bias.as_eval_tensor().to_vec_f32().expect("v2")[0];
        assert!((v_base - 1.89).abs() < 1e-5);
        assert!((v_bias - 1.95).abs() < 1e-5);

        let dir = temp_dir("state_ckpt");
        let ckpt_path = dir.join("optim_bundle");
        opt.export_state()
            .save_checkpoint(&ckpt_path)
            .expect("save");
        let loaded = OptimizerState::load_checkpoint(&ckpt_path, &CheckpointLoadOptions::default())
            .expect("load");
        assert_eq!(loaded.optimizer_kind, "sgd");
        assert_eq!(loaded.global_step, 1);

        let mut opt2 = Sgd::new(0.1)
            .expect("sgd2")
            .with_momentum(0.9)
            .expect("mom2")
            .with_weight_decay(0.05)
            .expect("wd2");
        opt2.load_state(&loaded).expect("restore");
        assert_eq!(opt2.global_step(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
