//! Deterministic parameter store, trainable/frozen parameters, and hierarchical scopes.

// DD:DQ-105 — Combines PyTorch dot-separated state_dict keys with explicit parameter records in BTreeMap order.
// DD:DQ-106 — Separates trainable autograd variables from frozen/eval detached tensors.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::tensor::{Shape, Tensor, TensorId};

static NEXT_PARAM_ID: AtomicU64 = AtomicU64::new(1);

/// Unique monotonically increasing identifier for a registered parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamId(u64);

impl ParamId {
    fn next() -> Self {
        Self(NEXT_PARAM_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Returns the raw numeric identifier.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

impl fmt::Display for ParamId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "param#{}", self.0)
    }
}

/// Thread-safe handle to a single named neural parameter supporting freeze/unfreeze toggling.
#[derive(Clone)]
pub struct Param {
    id: ParamId,
    name: String,
    var: candle_core::Var,
    requires_grad: Arc<AtomicBool>,
}

impl fmt::Debug for Param {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Param")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}

impl Param {
    fn new(name: String, tensor: Tensor, requires_grad: bool) -> Result<Self> {
        let var = candle_core::Var::from_tensor(tensor.inner())
            .map_err(|err| crate::tensor::map_candle_err("Param::new", err))?;
        Ok(Self {
            id: ParamId::next(),
            name,
            var,
            requires_grad: Arc::new(AtomicBool::new(requires_grad)),
        })
    }

    /// Returns the unique [`ParamId`].
    pub const fn id(&self) -> ParamId {
        self.id
    }

    /// Returns the dot-separated parameter name (e.g., `"encoder.linear.weight"`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the autograd [`TensorId`] corresponding to this parameter's underlying variable.
    pub fn tensor_id(&self) -> TensorId {
        Tensor::from_candle(self.var.as_tensor().clone()).id()
    }

    /// Returns the parameter's [`Shape`].
    pub fn shape(&self) -> Shape {
        Shape::new(self.var.as_tensor().dims().to_vec())
    }

    /// Returns the parameter's [`DType`].
    pub fn dtype(&self) -> DType {
        match DType::from_candle(self.var.as_tensor().dtype()) {
            Ok(dt) => dt,
            Err(_) => DType::F32,
        }
    }

    /// Returns the [`ComputeDevice`] hosting this parameter.
    pub fn device(&self) -> ComputeDevice {
        match ComputeDevice::from_candle(self.var.as_tensor().device()) {
            Ok(dev) => dev,
            Err(_) => ComputeDevice::cpu(),
        }
    }

    /// Returns `true` when gradients are tracked for this parameter.
    pub fn requires_grad(&self) -> bool {
        self.requires_grad.load(Ordering::Acquire)
    }

    /// Sets whether gradients are tracked for this parameter.
    pub fn set_requires_grad(&self, requires_grad: bool) {
        self.requires_grad.store(requires_grad, Ordering::Release);
    }

    /// Freezes the parameter so forward passes detach it from autograd.
    pub fn freeze(&self) {
        self.set_requires_grad(false);
    }

    /// Unfreezes the parameter so forward passes attach it to autograd.
    pub fn unfreeze(&self) {
        self.set_requires_grad(true);
    }

    /// Returns the tensor view for forward computation (attached if `requires_grad`, detached if frozen).
    pub fn as_tensor(&self) -> Tensor {
        if self.requires_grad() {
            Tensor::from_candle(self.var.as_tensor().clone())
        } else {
            self.as_eval_tensor()
        }
    }

    /// Returns a detached tensor view suitable for inference and serialization.
    pub fn as_eval_tensor(&self) -> Tensor {
        Tensor::from_candle(self.var.as_detached_tensor())
    }

    /// Replaces the parameter's stored tensor after verifying shape, dtype, and device equality.
    pub fn set(&self, value: &Tensor) -> Result<()> {
        // DD:DQ-105 — Validates shape, dtype, and device strictly before mutating parameter storage.
        let expected_shape = self.shape();
        if value.shape() != expected_shape {
            return Err(StanzaError::tensor(format!(
                "parameter '{}' shape mismatch: expected {}, got {}",
                self.name,
                expected_shape,
                value.shape()
            )));
        }
        let expected_dtype = self.dtype();
        if value.dtype() != expected_dtype {
            return Err(StanzaError::tensor(format!(
                "parameter '{}' dtype mismatch: expected {}, got {}",
                self.name,
                expected_dtype,
                value.dtype()
            )));
        }
        let expected_device = self.device();
        if !value.device().same_device(&expected_device) {
            return Err(StanzaError::device(format!(
                "parameter '{}' device mismatch: expected {}, got {}",
                self.name,
                expected_device,
                value.device()
            )));
        }
        self.var
            .set(value.inner())
            .map_err(|err| crate::tensor::map_candle_err("Param::set", err))
    }
}

/// Summary report returned by [`ParamStore::load_tensors`] and checkpoint loading.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct LoadReport {
    /// Parameter keys successfully loaded in lexicographical order.
    pub loaded_keys: Vec<String>,
    /// Store parameter keys absent from the source tensor map.
    pub missing_keys: Vec<String>,
    /// Source tensor keys absent from the target store.
    pub unexpected_keys: Vec<String>,
}

impl LoadReport {
    /// Returns `true` when no keys were missing and no unexpected keys were present.
    pub fn is_exact(&self) -> bool {
        self.missing_keys.is_empty() && self.unexpected_keys.is_empty()
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to ParamStore.
/// Thread-safe, deterministic parameter container backed by `Arc<RwLock<BTreeMap<String, Param>>>`.
///
/// # Errors
///
/// Parameter registration and checkpoint loading return [`StanzaError::Layer`] (`E404`) or
/// [`StanzaError::Checkpoint`] (`E403`) on shape, dtype, or key conflicts.
///
/// # Thread Safety
///
/// `ParamStore` is `Clone + Send + Sync`; parameter keys are stored in deterministic sorted order.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces PyTorch `nn.Module.state_dict()` with an explicit, lock-safe parameter registry
/// supporting strict and mapped checkpoint loading.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_nn::{ComputeDevice, DType, ParamStore};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let store = ParamStore::new(ComputeDevice::cpu(), DType::F32);
/// assert!(store.is_empty()?);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct ParamStore {
    inner: Arc<RwLock<BTreeMap<String, Param>>>,
    device: ComputeDevice,
    default_dtype: DType,
}

impl ParamStore {
    /// Creates an empty parameter store targeting `device` and `default_dtype`.
    pub fn new(device: ComputeDevice, default_dtype: DType) -> Self {
        Self {
            inner: Arc::new(RwLock::new(BTreeMap::new())),
            device,
            default_dtype,
        }
    }

    /// Returns the store's target [`ComputeDevice`].
    pub fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the store's default [`DType`].
    pub const fn default_dtype(&self) -> DType {
        self.default_dtype
    }

    /// Creates a hierarchical [`ParamScope`] rooted at `prefix`.
    pub fn scope(&self, prefix: impl Into<String>) -> ParamScope {
        ParamScope {
            store: self.clone(),
            prefix: prefix.into(),
        }
    }

    /// Returns the number of registered parameters.
    pub fn len(&self) -> Result<usize> {
        let guard = self.read_lock()?;
        Ok(guard.len())
    }

    /// Returns `true` if the store contains no parameters.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Returns `true` if a parameter named `name` exists.
    pub fn contains(&self, name: &str) -> Result<bool> {
        let guard = self.read_lock()?;
        Ok(guard.contains_key(name))
    }

    /// Looks up a registered parameter by its full dot-separated key.
    pub fn get(&self, name: &str) -> Result<Option<Param>> {
        let guard = self.read_lock()?;
        Ok(guard.get(name).cloned())
    }

    /// Retrieves an existing parameter (verifying shape and dtype) or initializes and registers it.
    pub fn get_or_init<F>(
        &self,
        name: &str,
        shape: impl Into<Shape>,
        dtype: DType,
        requires_grad: bool,
        init: F,
    ) -> Result<Param>
    where
        F: FnOnce(&Shape, DType, &ComputeDevice) -> Result<Tensor>,
    {
        validate_param_name(name)?;
        let shape = shape.into();
        {
            let guard = self.read_lock()?;
            if let Some(existing) = guard.get(name) {
                if existing.shape() != shape {
                    return Err(StanzaError::tensor(format!(
                        "existing parameter '{name}' has shape {}, expected {shape}",
                        existing.shape()
                    )));
                }
                if existing.dtype() != dtype {
                    return Err(StanzaError::tensor(format!(
                        "existing parameter '{name}' has dtype {}, expected {dtype}",
                        existing.dtype()
                    )));
                }
                return Ok(existing.clone());
            }
        }

        let tensor = init(&shape, dtype, &self.device)?;
        if tensor.shape() != shape {
            return Err(StanzaError::tensor(format!(
                "initializer for '{name}' produced shape {}, expected {shape}",
                tensor.shape()
            )));
        }
        if tensor.dtype() != dtype {
            return Err(StanzaError::tensor(format!(
                "initializer for '{name}' produced dtype {}, expected {dtype}",
                tensor.dtype()
            )));
        }
        if !tensor.device().same_device(&self.device) {
            return Err(StanzaError::device(format!(
                "initializer for '{name}' produced device {}, expected {}",
                tensor.device(),
                self.device
            )));
        }

        let mut guard = self.write_lock()?;
        if let Some(existing) = guard.get(name) {
            if existing.shape() != shape || existing.dtype() != dtype {
                return Err(StanzaError::tensor(format!(
                    "concurrent parameter '{name}' mismatch"
                )));
            }
            return Ok(existing.clone());
        }
        let param = Param::new(name.to_string(), tensor, requires_grad)?;
        guard.insert(name.to_string(), param.clone());
        Ok(param)
    }

    /// Inserts a pre-built tensor under `name`, rejecting duplicate keys or device mismatches.
    pub fn insert_tensor(&self, name: &str, tensor: Tensor, requires_grad: bool) -> Result<Param> {
        validate_param_name(name)?;
        if !tensor.device().same_device(&self.device) {
            return Err(StanzaError::device(format!(
                "cannot insert parameter '{name}' on device {} into store on {}",
                tensor.device(),
                self.device
            )));
        }
        let mut guard = self.write_lock()?;
        if guard.contains_key(name) {
            return Err(StanzaError::tensor(format!(
                "parameter '{name}' is already registered"
            )));
        }
        let param = Param::new(name.to_string(), tensor, requires_grad)?;
        guard.insert(name.to_string(), param.clone());
        Ok(param)
    }

    /// Returns all parameters in deterministic lexicographical key order.
    pub fn named_params(&self) -> Result<BTreeMap<String, Param>> {
        let guard = self.read_lock()?;
        Ok(guard.clone())
    }

    /// Returns only parameters with `requires_grad == true` in deterministic key order.
    pub fn trainable_params(&self) -> Result<BTreeMap<String, Param>> {
        let guard = self.read_lock()?;
        Ok(guard
            .iter()
            .filter(|(_, p)| p.requires_grad())
            .map(|(k, p)| (k.clone(), p.clone()))
            .collect())
    }

    /// Returns the total scalar element count across all parameters.
    pub fn param_count(&self) -> Result<usize> {
        let guard = self.read_lock()?;
        Ok(guard.values().map(|p| p.shape().elem_count()).sum())
    }

    /// Returns the total scalar element count across trainable parameters only.
    pub fn trainable_param_count(&self) -> Result<usize> {
        let guard = self.read_lock()?;
        Ok(guard
            .values()
            .filter(|p| p.requires_grad())
            .map(|p| p.shape().elem_count())
            .sum())
    }

    /// Exports detached snapshots of every parameter in deterministic key order.
    pub fn export_tensors(&self) -> Result<BTreeMap<String, Tensor>> {
        let guard = self.read_lock()?;
        Ok(guard
            .iter()
            .map(|(k, p)| (k.clone(), p.as_eval_tensor()))
            .collect())
    }

    /// Loads tensors into matching parameters atomically after validating all keys, shapes, and dtypes.
    ///
    /// When `strict == true`, any missing or unexpected key returns [`StanzaError::Tensor`] (`E401`)
    /// without mutating any parameter.
    pub fn load_tensors(
        &self,
        tensors: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> Result<LoadReport> {
        // DD:DQ-105 — Validates every parameter before mutating to prevent partial state updates.
        let guard = self.read_lock()?;
        let mut loaded_keys = Vec::new();
        let mut missing_keys = Vec::new();
        let mut unexpected_keys = Vec::new();
        let mut prepared: Vec<(&Param, Tensor)> = Vec::new();

        for (key, param) in guard.iter() {
            match tensors.get(key) {
                Some(src) => {
                    if src.shape() != param.shape() {
                        return Err(StanzaError::tensor(format!(
                            "parameter '{key}' shape mismatch: store expects {}, source has {}",
                            param.shape(),
                            src.shape()
                        )));
                    }
                    if src.dtype() != param.dtype() {
                        return Err(StanzaError::tensor(format!(
                            "parameter '{key}' dtype mismatch: store expects {}, source has {}",
                            param.dtype(),
                            src.dtype()
                        )));
                    }
                    let placed = if src.device().same_device(&param.device()) {
                        src.detach()
                    } else {
                        src.to_device(&param.device())?.detach()
                    };
                    loaded_keys.push(key.clone());
                    prepared.push((param, placed));
                }
                None => missing_keys.push(key.clone()),
            }
        }

        for key in tensors.keys() {
            if !guard.contains_key(key) {
                unexpected_keys.push(key.clone());
            }
        }

        if strict && (!missing_keys.is_empty() || !unexpected_keys.is_empty()) {
            return Err(StanzaError::tensor(format!(
                "strict parameter load failed (missing: [{}], unexpected: [{}])",
                missing_keys.join(", "),
                unexpected_keys.join(", ")
            )));
        }

        for (param, value) in prepared {
            param.set(&value)?;
        }

        Ok(LoadReport {
            loaded_keys,
            missing_keys,
            unexpected_keys,
        })
    }

    fn read_lock(&self) -> Result<std::sync::RwLockReadGuard<'_, BTreeMap<String, Param>>> {
        self.inner
            .read()
            .map_err(|_| StanzaError::tensor("parameter store read lock poisoned"))
    }

    fn write_lock(&self) -> Result<std::sync::RwLockWriteGuard<'_, BTreeMap<String, Param>>> {
        self.inner
            .write()
            .map_err(|_| StanzaError::tensor("parameter store write lock poisoned"))
    }
}

/// Hierarchical dot-separated key builder attached to a [`ParamStore`].
#[derive(Clone, Debug)]
pub struct ParamScope {
    store: ParamStore,
    prefix: String,
}

impl ParamScope {
    /// Returns a child scope extending the current dot-separated prefix.
    pub fn push(&self, segment: &str) -> Self {
        let prefix = if self.prefix.is_empty() {
            segment.to_string()
        } else if segment.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{segment}", self.prefix)
        };
        Self {
            store: self.store.clone(),
            prefix,
        }
    }

    /// Computes the full dot-separated key for a local parameter `name`.
    pub fn full_name(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        }
    }

    /// Returns the underlying [`ParamStore`].
    pub fn store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the target [`ComputeDevice`].
    pub fn device(&self) -> &ComputeDevice {
        self.store.device()
    }

    /// Returns the default [`DType`].
    pub const fn default_dtype(&self) -> DType {
        self.store.default_dtype()
    }

    /// Looks up a parameter relative to this scope.
    pub fn get(&self, name: &str) -> Result<Option<Param>> {
        self.store.get(&self.full_name(name))
    }

    /// Retrieves or initializes a parameter relative to this scope.
    pub fn get_or_init<F>(
        &self,
        name: &str,
        shape: impl Into<Shape>,
        dtype: DType,
        requires_grad: bool,
        init: F,
    ) -> Result<Param>
    where
        F: FnOnce(&Shape, DType, &ComputeDevice) -> Result<Tensor>,
    {
        self.store
            .get_or_init(&self.full_name(name), shape, dtype, requires_grad, init)
    }

    /// Inserts a pre-built tensor relative to this scope.
    pub fn insert_tensor(&self, name: &str, tensor: Tensor, requires_grad: bool) -> Result<Param> {
        self.store
            .insert_tensor(&self.full_name(name), tensor, requires_grad)
    }
}

fn validate_param_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.starts_with('.')
        || name.ends_with('.')
        || name.contains("..")
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(StanzaError::tensor(format!(
            "invalid parameter key '{name}'"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn param_types_are_send_and_sync() {
        assert_send_sync::<ParamId>();
        assert_send_sync::<Param>();
        assert_send_sync::<ParamStore>();
        assert_send_sync::<ParamScope>();
        assert_send_sync::<LoadReport>();
    }

    #[test]
    fn param_store_scoping_freezing_and_strict_loading_work() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let scope = store.scope("encoder").push("layer0");

        let w = scope
            .get_or_init("weight", [2, 2], DType::F32, true, |shape, dt, d| {
                Tensor::ones(shape, dt, d)
            })
            .unwrap();
        let b = scope
            .get_or_init("bias", [2], DType::F32, false, |shape, dt, d| {
                Tensor::zeros(shape, dt, d)
            })
            .unwrap();

        assert_eq!(w.name(), "encoder.layer0.weight");
        assert_eq!(b.name(), "encoder.layer0.bias");
        assert_eq!(store.len().unwrap(), 2);
        assert_eq!(store.param_count().unwrap(), 6);
        assert_eq!(store.trainable_param_count().unwrap(), 4);
        assert_eq!(store.trainable_params().unwrap().len(), 1);

        // Frozen parameter must not receive gradients.
        let loss = w
            .as_tensor()
            .sum_dim(0)
            .unwrap()
            .add(&b.as_tensor())
            .unwrap()
            .sum_all()
            .unwrap();
        let grads = loss.backward().unwrap();
        assert!(grads.get_by_id(w.tensor_id()).is_some());
        assert!(grads.get_by_id(b.tensor_id()).is_none());

        // Strict load rejects missing/unexpected keys without partial mutation.
        let mut partial = BTreeMap::new();
        partial.insert(
            "encoder.layer0.weight".to_string(),
            Tensor::full(3.0, [2, 2], DType::F32, &dev).unwrap(),
        );
        assert_eq!(
            store.load_tensors(&partial, true).unwrap_err().code(),
            "E401"
        );
        assert_eq!(w.as_eval_tensor().to_vec_f32().unwrap(), vec![1.0; 4]);

        // Non-strict load succeeds and reports missing key.
        let report = store.load_tensors(&partial, false).unwrap();
        assert!(!report.is_exact());
        assert_eq!(report.loaded_keys, vec!["encoder.layer0.weight"]);
        assert_eq!(report.missing_keys, vec!["encoder.layer0.bias"]);
        assert_eq!(w.as_eval_tensor().to_vec_f32().unwrap(), vec![3.0; 4]);

        // Shape mismatch fails with E401.
        let bad = Tensor::zeros([3], DType::F32, &dev).unwrap();
        assert_eq!(b.set(&bad).unwrap_err().code(), "E401");

        // Invalid key names fail with E401.
        assert_eq!(
            store
                .insert_tensor("..bad", Tensor::zeros([1], DType::F32, &dev).unwrap(), true)
                .unwrap_err()
                .code(),
            "E401"
        );
    }
}
