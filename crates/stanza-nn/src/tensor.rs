//! Project-owned tensor adapter, autograd gradient store, execution mode, and deterministic PRNG.

// DD:DQ-104 — Wraps candle_core::Tensor behind Stanza-owned Shape and Tensor with E401/E402 isolation.
// DD:DQ-106 — Defines strict scalar backward(), GradStore, stateless ExecutionMode, and std-only DeterministicRng.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};

/// Explicit tensor dimension descriptor owned by `stanza-resf-nn`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Creates a new tensor shape from dimension sizes.
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self(dims.into())
    }

    /// Creates a 0-dimensional scalar shape `[]`.
    pub fn scalar() -> Self {
        Self(Vec::new())
    }

    /// Returns the dimension slice.
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Returns the tensor rank (number of dimensions).
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when the shape represents a 0-dimensional scalar.
    pub fn is_scalar(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the total element count, saturating only if impossible in practice.
    pub fn elem_count(&self) -> usize {
        self.0.iter().copied().product()
    }

    /// Computes the total element count with checked overflow detection.
    pub fn checked_elem_count(&self) -> Result<usize> {
        self.0.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| StanzaError::tensor(format!("tensor shape {self} overflows usize")))
        })
    }

    /// Returns the size along `axis`, or `E401` if out of bounds.
    pub fn dim(&self, axis: usize) -> Result<usize> {
        self.0.get(axis).copied().ok_or_else(|| {
            StanzaError::tensor(format!(
                "axis {axis} out of range for shape {self} (rank {})",
                self.rank()
            ))
        })
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl From<Vec<usize>> for Shape {
    fn from(value: Vec<usize>) -> Self {
        Self(value)
    }
}

impl From<&[usize]> for Shape {
    fn from(value: &[usize]) -> Self {
        Self(value.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(value: [usize; N]) -> Self {
        Self(value.to_vec())
    }
}

impl From<&Shape> for Shape {
    fn from(value: &Shape) -> Self {
        value.clone()
    }
}

impl AsRef<[usize]> for Shape {
    fn as_ref(&self) -> &[usize] {
        &self.0
    }
}

/// Stateless neural execution mode passed explicitly into forward methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Deterministic evaluation/inference mode (dropout disabled).
    #[default]
    Eval,
    /// Training mode (stochastic regularization enabled when configured).
    Train,
}

impl ExecutionMode {
    /// Returns `true` for [`ExecutionMode::Eval`].
    pub const fn is_eval(self) -> bool {
        matches!(self, Self::Eval)
    }

    /// Returns `true` for [`ExecutionMode::Train`].
    pub const fn is_train(self) -> bool {
        matches!(self, Self::Train)
    }
}

/// Deterministic random seed wrapper for reproducible initialization and dropout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RngSeed(u64);

impl RngSeed {
    /// Creates a new seed from a 64-bit integer.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns the raw 64-bit seed value.
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Derives an independent child seed by mixing `salt` via SplitMix64.
    pub const fn derive(self, salt: u64) -> Self {
        Self(splitmix64_mix(self.0.wrapping_add(salt)))
    }
}

impl From<u64> for RngSeed {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

const fn splitmix64_mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Pure standard-library deterministic PRNG (`Xoshiro256++`) for reproducible ML operations.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

impl DeterministicRng {
    /// Creates a generator initialized deterministically from an [`RngSeed`].
    pub fn from_seed(seed: RngSeed) -> Self {
        let mut s = seed.value();
        let mut state = [0u64; 4];
        for slot in &mut state {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            *slot = splitmix64_mix(s);
        }
        if state == [0, 0, 0, 0] {
            state[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self {
            state,
            spare_normal: None,
        }
    }

    /// Convenience constructor from a raw `u64` seed.
    pub fn from_u64(seed: u64) -> Self {
        Self::from_seed(RngSeed::new(seed))
    }

    /// Produces the next deterministic 64-bit unsigned integer (`Xoshiro256++`).
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Produces a uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Produces a uniform `f32` in `[0.0, 1.0)` with 24 bits of precision.
    pub fn next_f32(&mut self) -> f32 {
        const SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
        ((self.next_u64() >> 40) as f32) * SCALE
    }

    /// Produces a uniform `usize` in `[0, upper)` using rejection sampling.
    pub fn gen_range_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(StanzaError::tensor(
                "gen_range_usize requires upper bound > 0",
            ));
        }
        let upper_u64 = upper as u64;
        let zone = u64::MAX - (u64::MAX % upper_u64);
        loop {
            let v = self.next_u64();
            if v < zone {
                return Ok((v % upper_u64) as usize);
            }
        }
    }

    /// Produces a uniform `f64` in `[low, high)`.
    pub fn next_uniform_f64(&mut self, low: f64, high: f64) -> Result<f64> {
        if !low.is_finite() || !high.is_finite() || low >= high {
            return Err(StanzaError::tensor(format!(
                "invalid uniform bounds [{low}, {high}): require finite low < high"
            )));
        }
        Ok(low + (high - low) * self.next_f64())
    }

    /// Produces a normal `f64` sample using the Box-Muller transform.
    pub fn next_normal_f64(&mut self, mean: f64, std: f64) -> Result<f64> {
        if !mean.is_finite() || !std.is_finite() || std < 0.0 {
            return Err(StanzaError::tensor(format!(
                "invalid normal parameters mean={mean}, std={std}: require finite mean and std >= 0"
            )));
        }
        if std == 0.0 {
            return Ok(mean);
        }
        if let Some(z) = self.spare_normal.take() {
            return Ok(mean + std * z);
        }
        let u1 = loop {
            let v = self.next_f64();
            if v > f64::MIN_POSITIVE {
                break v;
            }
        };
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let z0 = radius * theta.cos();
        let z1 = radius * theta.sin();
        self.spare_normal = Some(z1);
        Ok(mean + std * z0)
    }

    /// Samples a Bernoulli trial returning `true` with probability `prob`.
    pub fn bernoulli(&mut self, prob: f64) -> Result<bool> {
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(StanzaError::tensor(format!(
                "bernoulli probability must be in [0.0, 1.0], got {prob}"
            )));
        }
        if prob == 0.0 {
            return Ok(false);
        }
        if prob == 1.0 {
            return Ok(true);
        }
        Ok(self.next_f64() < prob)
    }

    /// Fills a `Vec<f32>` with uniform samples in `[low, high)`.
    pub fn fill_uniform_f32(&mut self, len: usize, low: f32, high: f32) -> Result<Vec<f32>> {
        if !low.is_finite() || !high.is_finite() || low >= high {
            return Err(StanzaError::tensor(format!(
                "invalid uniform bounds [{low}, {high}): require finite low < high"
            )));
        }
        let mut out = Vec::with_capacity(len);
        let span = (high as f64) - (low as f64);
        for _ in 0..len {
            out.push(((low as f64) + span * self.next_f64()) as f32);
        }
        Ok(out)
    }

    /// Fills a `Vec<f32>` with normal samples `N(mean, std^2)`.
    pub fn fill_normal_f32(&mut self, len: usize, mean: f32, std: f32) -> Result<Vec<f32>> {
        if !mean.is_finite() || !std.is_finite() || std < 0.0 {
            return Err(StanzaError::tensor(format!(
                "invalid normal parameters mean={mean}, std={std}: require finite mean and std >= 0"
            )));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_normal_f64(mean as f64, std as f64)? as f32);
        }
        Ok(out)
    }

    /// Forks a new independent deterministic stream from the current generator state.
    pub fn fork(&mut self) -> Self {
        Self::from_u64(self.next_u64())
    }
}

/// Opaque identifier uniquely identifying a tensor node in an autograd graph.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId {
    inner: candle_core::TensorId,
}

impl fmt::Debug for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("TensorId").field(&self.inner).finish()
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to Tensor.
/// Backend-isolated neural tensor value with reference-counted clone semantics.
///
/// # Errors
///
/// Tensor construction, shape transformations, indexing, and arithmetic operations return
/// [`StanzaError::Tensor`] (`E401`) on shape mismatches, dtype mismatches, or invalid indices.
///
/// # Thread Safety
///
/// `Tensor` is `Clone + Send + Sync` and supports read-only sharing across concurrent threads.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces `torch.Tensor` with a pure-Rust Candle-backed wrapper that isolates third-party
/// tensor types from public signatures.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_nn::{ComputeDevice, DType, Tensor};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let dev = ComputeDevice::cpu();
/// let zeros = Tensor::zeros(vec![2, 3], DType::F32, &dev)?;
/// assert_eq!(zeros.dims(), vec![2, 3]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Tensor {
    inner: candle_core::Tensor,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .field("device", &self.device())
            .finish()
    }
}

pub(crate) fn map_candle_err(op: &str, err: candle_core::Error) -> StanzaError {
    match err {
        candle_core::Error::DeviceMismatchBinaryOp { .. }
        | candle_core::Error::NotCompiledWithCudaSupport
        | candle_core::Error::NotCompiledWithMetalSupport => {
            StanzaError::device(format!("{op}: {err}"))
        }
        other => StanzaError::tensor(format!("{op}: {other}")),
    }
}

impl Tensor {
    pub(crate) fn from_candle(inner: candle_core::Tensor) -> Self {
        Self { inner }
    }

    pub(crate) fn inner(&self) -> &candle_core::Tensor {
        &self.inner
    }

    /// Returns the tensor's [`Shape`].
    pub fn shape(&self) -> Shape {
        Shape::new(self.inner.dims().to_vec())
    }

    /// Returns the tensor's dimension sizes.
    pub fn dims(&self) -> Vec<usize> {
        self.inner.dims().to_vec()
    }

    /// Returns the number of dimensions (rank).
    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    /// Returns the total number of elements.
    pub fn elem_count(&self) -> usize {
        self.inner.elem_count()
    }

    /// Returns the tensor's [`DType`].
    pub fn dtype(&self) -> DType {
        match DType::from_candle(self.inner.dtype()) {
            Ok(dt) => dt,
            Err(_) => DType::F32,
        }
    }

    /// Returns the [`ComputeDevice`] hosting this tensor.
    pub fn device(&self) -> ComputeDevice {
        match ComputeDevice::from_candle(self.inner.device()) {
            Ok(dev) => dev,
            Err(_) => ComputeDevice::cpu(),
        }
    }

    /// Returns `true` when the tensor storage is row-major contiguous.
    pub fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    /// Returns the unique autograd [`TensorId`] for this tensor node.
    pub fn id(&self) -> TensorId {
        TensorId {
            inner: self.inner.id(),
        }
    }

    /// Returns `true` if this tensor is a differentiable variable leaf.
    pub fn is_variable(&self) -> bool {
        self.inner.is_variable()
    }

    /// Creates a zero-filled tensor.
    pub fn zeros(shape: impl Into<Shape>, dtype: DType, device: &ComputeDevice) -> Result<Self> {
        let shape = shape.into();
        let inner = candle_core::Tensor::zeros(shape.dims(), dtype.to_candle(), device.inner())
            .map_err(|err| map_candle_err("zeros", err))?;
        Ok(Self { inner })
    }

    /// Creates a one-filled tensor.
    pub fn ones(shape: impl Into<Shape>, dtype: DType, device: &ComputeDevice) -> Result<Self> {
        let shape = shape.into();
        let inner = candle_core::Tensor::ones(shape.dims(), dtype.to_candle(), device.inner())
            .map_err(|err| map_candle_err("ones", err))?;
        Ok(Self { inner })
    }

    /// Creates a tensor filled with `value`, cast to `dtype`.
    pub fn full(
        value: f64,
        shape: impl Into<Shape>,
        dtype: DType,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        let inner = match dtype {
            DType::F32 => candle_core::Tensor::full(value as f32, shape.dims(), device.inner()),
            DType::F64 => candle_core::Tensor::full(value, shape.dims(), device.inner()),
            DType::I64 => candle_core::Tensor::full(value as i64, shape.dims(), device.inner()),
            DType::U32 => candle_core::Tensor::full(value as u32, shape.dims(), device.inner()),
            DType::U8 => candle_core::Tensor::full(value as u8, shape.dims(), device.inner()),
            DType::F16 | DType::BF16 => {
                candle_core::Tensor::full(value as f32, shape.dims(), device.inner())
                    .and_then(|t| t.to_dtype(dtype.to_candle()))
            }
        }
        .map_err(|err| map_candle_err("full", err))?;
        Ok(Self { inner })
    }

    /// Creates a zero-filled tensor matching `self`'s shape, dtype, and device.
    pub fn zeros_like(&self) -> Result<Self> {
        let inner = self
            .inner
            .zeros_like()
            .map_err(|err| map_candle_err("zeros_like", err))?;
        Ok(Self { inner })
    }

    /// Creates a one-filled tensor matching `self`'s shape, dtype, and device.
    pub fn ones_like(&self) -> Result<Self> {
        let inner = self
            .inner
            .ones_like()
            .map_err(|err| map_candle_err("ones_like", err))?;
        Ok(Self { inner })
    }

    /// Creates an `F32` tensor from a slice and target shape.
    pub fn from_slice_f32(
        data: &[f32],
        shape: impl Into<Shape>,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        validate_slice_len(data.len(), &shape)?;
        let inner = candle_core::Tensor::from_slice(data, shape.dims(), device.inner())
            .map_err(|err| map_candle_err("from_slice_f32", err))?;
        Ok(Self { inner })
    }

    /// Creates an `F64` tensor from a slice and target shape.
    pub fn from_slice_f64(
        data: &[f64],
        shape: impl Into<Shape>,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        validate_slice_len(data.len(), &shape)?;
        let inner = candle_core::Tensor::from_slice(data, shape.dims(), device.inner())
            .map_err(|err| map_candle_err("from_slice_f64", err))?;
        Ok(Self { inner })
    }

    /// Creates an `I64` tensor from a slice and target shape.
    pub fn from_slice_i64(
        data: &[i64],
        shape: impl Into<Shape>,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        validate_slice_len(data.len(), &shape)?;
        let inner = candle_core::Tensor::from_slice(data, shape.dims(), device.inner())
            .map_err(|err| map_candle_err("from_slice_i64", err))?;
        Ok(Self { inner })
    }

    /// Creates a `U32` tensor from a slice and target shape.
    pub fn from_slice_u32(
        data: &[u32],
        shape: impl Into<Shape>,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        validate_slice_len(data.len(), &shape)?;
        let inner = candle_core::Tensor::from_slice(data, shape.dims(), device.inner())
            .map_err(|err| map_candle_err("from_slice_u32", err))?;
        Ok(Self { inner })
    }

    /// Creates a `U8` tensor from a slice and target shape.
    pub fn from_slice_u8(
        data: &[u8],
        shape: impl Into<Shape>,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        validate_slice_len(data.len(), &shape)?;
        let inner = candle_core::Tensor::from_slice(data, shape.dims(), device.inner())
            .map_err(|err| map_candle_err("from_slice_u8", err))?;
        Ok(Self { inner })
    }

    /// Creates a tensor from raw little-endian bytes for any supported [`DType`].
    pub fn from_raw_bytes(
        bytes: &[u8],
        shape: impl Into<Shape>,
        dtype: DType,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        let elems = shape.checked_elem_count()?;
        let expected_bytes = elems
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| StanzaError::tensor("tensor byte length overflows usize"))?;
        if bytes.len() != expected_bytes {
            return Err(StanzaError::tensor(format!(
                "raw byte length mismatch for shape {shape} and dtype {dtype}: expected {expected_bytes}, got {}",
                bytes.len()
            )));
        }
        let inner = candle_core::Tensor::from_raw_buffer(
            bytes,
            dtype.to_candle(),
            shape.dims(),
            device.inner(),
        )
        .map_err(|err| map_candle_err("from_raw_bytes", err))?;
        Ok(Self { inner })
    }

    /// Creates a 0-dimensional `F32` scalar tensor.
    pub fn scalar_f32(value: f32, device: &ComputeDevice) -> Result<Self> {
        let inner = candle_core::Tensor::new(value, device.inner())
            .map_err(|err| map_candle_err("scalar_f32", err))?;
        Ok(Self { inner })
    }

    /// Creates a 0-dimensional `F64` scalar tensor.
    pub fn scalar_f64(value: f64, device: &ComputeDevice) -> Result<Self> {
        let inner = candle_core::Tensor::new(value, device.inner())
            .map_err(|err| map_candle_err("scalar_f64", err))?;
        Ok(Self { inner })
    }

    /// Creates a 1-dimensional `U32` tensor containing `[start, ..., end - 1]`.
    pub fn arange_u32(start: u32, end: u32, device: &ComputeDevice) -> Result<Self> {
        if start > end {
            return Err(StanzaError::tensor(format!(
                "arange_u32 requires start <= end, got {start}..{end}"
            )));
        }
        let data: Vec<u32> = (start..end).collect();
        let len = data.len();
        Self::from_slice_u32(&data, [len], device)
    }

    /// Creates a 1-dimensional `I64` tensor containing `[start, ..., end - 1]`.
    pub fn arange_i64(start: i64, end: i64, device: &ComputeDevice) -> Result<Self> {
        if start > end {
            return Err(StanzaError::tensor(format!(
                "arange_i64 requires start <= end, got {start}..{end}"
            )));
        }
        let data: Vec<i64> = (start..end).collect();
        let len = data.len();
        Self::from_slice_i64(&data, [len], device)
    }

    /// Creates a 1-dimensional `F32` tensor containing `[start, start + 1, ...)` below `end`.
    pub fn arange_f32(start: f32, end: f32, device: &ComputeDevice) -> Result<Self> {
        if !start.is_finite() || !end.is_finite() || start > end {
            return Err(StanzaError::tensor(format!(
                "arange_f32 requires finite start <= end, got {start}..{end}"
            )));
        }
        let inner = candle_core::Tensor::arange(start, end, device.inner())
            .map_err(|err| map_candle_err("arange_f32", err))?;
        Ok(Self { inner })
    }

    /// Casts the tensor to `dtype`.
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        let inner = self
            .inner
            .to_dtype(dtype.to_candle())
            .map_err(|err| map_candle_err("to_dtype", err))?;
        Ok(Self { inner })
    }

    /// Moves the tensor to `device`.
    pub fn to_device(&self, device: &ComputeDevice) -> Result<Self> {
        let inner = self
            .inner
            .to_device(device.inner())
            .map_err(|err| map_candle_err("to_device", err))?;
        Ok(Self { inner })
    }

    /// Extracts all elements in row-major order as `Vec<f32>` (tensor must be `F32`).
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        self.inner
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|err| map_candle_err("to_vec_f32", err))
    }

    /// Extracts all elements in row-major order as `Vec<f64>` (tensor must be `F64`).
    pub fn to_vec_f64(&self) -> Result<Vec<f64>> {
        self.inner
            .flatten_all()
            .and_then(|t| t.to_vec1::<f64>())
            .map_err(|err| map_candle_err("to_vec_f64", err))
    }

    /// Extracts all elements in row-major order as `Vec<i64>` (tensor must be `I64`).
    pub fn to_vec_i64(&self) -> Result<Vec<i64>> {
        self.inner
            .flatten_all()
            .and_then(|t| t.to_vec1::<i64>())
            .map_err(|err| map_candle_err("to_vec_i64", err))
    }

    /// Extracts all elements in row-major order as `Vec<u32>` (tensor must be `U32`).
    pub fn to_vec_u32(&self) -> Result<Vec<u32>> {
        self.inner
            .flatten_all()
            .and_then(|t| t.to_vec1::<u32>())
            .map_err(|err| map_candle_err("to_vec_u32", err))
    }

    /// Extracts all elements in row-major order as `Vec<u8>` (tensor must be `U8`).
    pub fn to_vec_u8(&self) -> Result<Vec<u8>> {
        self.inner
            .flatten_all()
            .and_then(|t| t.to_vec1::<u8>())
            .map_err(|err| map_candle_err("to_vec_u8", err))
    }

    /// Extracts contiguous little-endian raw bytes representing the tensor elements.
    pub fn to_raw_bytes(&self) -> Result<Vec<u8>> {
        let cpu = self.to_device(&ComputeDevice::cpu())?.contiguous()?;
        let dtype = cpu.dtype();
        match dtype {
            DType::U8 => cpu.to_vec_u8(),
            DType::U32 => {
                let vals = cpu.to_vec_u32()?;
                let mut out = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            DType::I64 => {
                let vals = cpu.to_vec_i64()?;
                let mut out = Vec::with_capacity(vals.len() * 8);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            DType::F32 => {
                let vals = cpu.to_vec_f32()?;
                let mut out = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            DType::F64 => {
                let vals = cpu.to_vec_f64()?;
                let mut out = Vec::with_capacity(vals.len() * 8);
                for v in vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            DType::F16 | DType::BF16 => {
                // Delegate 16-bit raw byte extraction to Candle's safetensors::View implementation
                // without adding a direct `half` dependency to stanza-resf-nn.
                Ok(safetensors::View::data(&cpu.inner).into_owned())
            }
        }
    }

    /// Extracts the scalar value of a 0-D `F32` tensor.
    pub fn to_scalar_f32(&self) -> Result<f32> {
        if self.rank() != 0 {
            return Err(StanzaError::tensor(format!(
                "to_scalar_f32 requires a 0-D scalar tensor, got shape {}",
                self.shape()
            )));
        }
        self.inner
            .to_scalar::<f32>()
            .map_err(|err| map_candle_err("to_scalar_f32", err))
    }

    /// Extracts the scalar value of a 0-D `F64` tensor.
    pub fn to_scalar_f64(&self) -> Result<f64> {
        if self.rank() != 0 {
            return Err(StanzaError::tensor(format!(
                "to_scalar_f64 requires a 0-D scalar tensor, got shape {}",
                self.shape()
            )));
        }
        self.inner
            .to_scalar::<f64>()
            .map_err(|err| map_candle_err("to_scalar_f64", err))
    }

    /// Returns a view detached from the autograd graph.
    pub fn detach(&self) -> Self {
        Self {
            inner: self.inner.detach(),
        }
    }

    /// Returns `true` when every element is finite (integers are always finite).
    pub fn is_all_finite(&self) -> Result<bool> {
        match self.dtype() {
            DType::U8 | DType::U32 | DType::I64 => Ok(true),
            DType::F64 => {
                let vals = self.to_device(&ComputeDevice::cpu())?.to_vec_f64()?;
                Ok(vals.iter().all(|v| v.is_finite()))
            }
            DType::F32 | DType::F16 | DType::BF16 => {
                let vals = self
                    .to_device(&ComputeDevice::cpu())?
                    .to_dtype(DType::F32)?
                    .to_vec_f32()?;
                Ok(vals.iter().all(|v| v.is_finite()))
            }
        }
    }

    /// Reshapes the tensor to `shape`.
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let inner = self
            .inner
            .reshape(shape.dims())
            .map_err(|err| map_candle_err("reshape", err))?;
        Ok(Self { inner })
    }

    /// Flattens all dimensions into a 1-D tensor.
    pub fn flatten_all(&self) -> Result<Self> {
        let inner = self
            .inner
            .flatten_all()
            .map_err(|err| map_candle_err("flatten_all", err))?;
        Ok(Self { inner })
    }

    /// Swaps two axes `dim1` and `dim2`.
    pub fn transpose(&self, dim1: usize, dim2: usize) -> Result<Self> {
        let inner = self
            .inner
            .transpose(dim1, dim2)
            .map_err(|err| map_candle_err("transpose", err))?;
        Ok(Self { inner })
    }

    /// Transposes the last two dimensions of a tensor of rank >= 2.
    pub fn t(&self) -> Result<Self> {
        let inner = self.inner.t().map_err(|err| map_candle_err("t", err))?;
        Ok(Self { inner })
    }

    /// Permutes dimensions according to `dims`.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let inner = self
            .inner
            .permute(dims)
            .map_err(|err| map_candle_err("permute", err))?;
        Ok(Self { inner })
    }

    /// Removes a size-1 dimension at `dim`.
    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .squeeze(dim)
            .map_err(|err| map_candle_err("squeeze", err))?;
        Ok(Self { inner })
    }

    /// Inserts a size-1 dimension at `dim`.
    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .unsqueeze(dim)
            .map_err(|err| map_candle_err("unsqueeze", err))?;
        Ok(Self { inner })
    }

    /// Slices `[start, start + len)` along `dim`.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        let inner = self
            .inner
            .narrow(dim, start, len)
            .map_err(|err| map_candle_err("narrow", err))?;
        Ok(Self { inner })
    }

    /// Concatenates tensors along `dim`.
    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(StanzaError::tensor("cat requires at least one tensor"));
        }
        let raw: Vec<&candle_core::Tensor> = tensors.iter().map(|t| &t.inner).collect();
        let inner =
            candle_core::Tensor::cat(&raw, dim).map_err(|err| map_candle_err("cat", err))?;
        Ok(Self { inner })
    }

    /// Stacks tensors along a new dimension `dim`.
    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(StanzaError::tensor("stack requires at least one tensor"));
        }
        let raw: Vec<&candle_core::Tensor> = tensors.iter().map(|t| &t.inner).collect();
        let inner =
            candle_core::Tensor::stack(&raw, dim).map_err(|err| map_candle_err("stack", err))?;
        Ok(Self { inner })
    }

    /// Splits the tensor into `chunks` parts along `dim`.
    pub fn chunk(&self, chunks: usize, dim: usize) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(StanzaError::tensor("chunk requires chunks > 0"));
        }
        let parts = self
            .inner
            .chunk(chunks, dim)
            .map_err(|err| map_candle_err("chunk", err))?;
        Ok(parts.into_iter().map(Self::from_candle).collect())
    }

    /// Selects elements along `dim` using 1-D indices (`U32`, `I64`, or `U8`).
    ///
    /// Explicitly validates index dtype, device equality, non-negativity, and upper bounds
    /// before dispatching to the backend.
    pub fn index_select(&self, indices: &Self, dim: usize) -> Result<Self> {
        // DD:DQ-104 — Validates index dtype (U32/I64/U8), non-negativity, and bounds before backend dispatch.
        ensure_same_device(self, indices, "index_select")?;
        if indices.rank() != 1 {
            return Err(StanzaError::tensor(format!(
                "index_select requires 1-D indices, got shape {}",
                indices.shape()
            )));
        }
        let dim_size = self.shape().dim(dim)?;
        validate_index_tensor(indices, dim_size, "index_select")?;
        let contiguous = self
            .inner
            .contiguous()
            .map_err(|err| map_candle_err("index_select", err))?;
        let inner = contiguous
            .index_select(&indices.inner, dim)
            .map_err(|err| map_candle_err("index_select", err))?;
        Ok(Self { inner })
    }

    /// Gathers values along `dim` according to `indices` (`U32`, `I64`, or `U8`).
    pub fn gather(&self, indices: &Self, dim: usize) -> Result<Self> {
        // DD:DQ-104 — Validates gather index dtype (U32/I64/U8), non-negativity, and bounds before backend dispatch.
        ensure_same_device(self, indices, "gather")?;
        let dim_size = self.shape().dim(dim)?;
        validate_index_tensor(indices, dim_size, "gather")?;
        let inner = self
            .inner
            .gather(&indices.inner, dim)
            .map_err(|err| map_candle_err("gather", err))?;
        Ok(Self { inner })
    }

    /// Broadcasts the tensor to `shape`.
    pub fn broadcast_as(&self, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let inner = self
            .inner
            .broadcast_as(shape.dims())
            .map_err(|err| map_candle_err("broadcast_as", err))?;
        Ok(Self { inner })
    }

    /// Returns a contiguous tensor, copying only if necessary.
    pub fn contiguous(&self) -> Result<Self> {
        let inner = self
            .inner
            .contiguous()
            .map_err(|err| map_candle_err("contiguous", err))?;
        Ok(Self { inner })
    }

    /// Elementwise addition (same shape).
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "add")?;
        let inner = self
            .inner
            .add(&rhs.inner)
            .map_err(|err| map_candle_err("add", err))?;
        Ok(Self { inner })
    }

    /// Elementwise subtraction (same shape).
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "sub")?;
        let inner = self
            .inner
            .sub(&rhs.inner)
            .map_err(|err| map_candle_err("sub", err))?;
        Ok(Self { inner })
    }

    /// Elementwise multiplication (same shape).
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "mul")?;
        let inner = self
            .inner
            .mul(&rhs.inner)
            .map_err(|err| map_candle_err("mul", err))?;
        Ok(Self { inner })
    }

    /// Elementwise division (same shape).
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "div")?;
        let inner = self
            .inner
            .div(&rhs.inner)
            .map_err(|err| map_candle_err("div", err))?;
        Ok(Self { inner })
    }

    /// Broadcasting elementwise addition.
    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "broadcast_add")?;
        let inner = self
            .inner
            .broadcast_add(&rhs.inner)
            .map_err(|err| map_candle_err("broadcast_add", err))?;
        Ok(Self { inner })
    }

    /// Broadcasting elementwise subtraction.
    pub fn broadcast_sub(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "broadcast_sub")?;
        let inner = self
            .inner
            .broadcast_sub(&rhs.inner)
            .map_err(|err| map_candle_err("broadcast_sub", err))?;
        Ok(Self { inner })
    }

    /// Broadcasting elementwise multiplication.
    pub fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "broadcast_mul")?;
        let inner = self
            .inner
            .broadcast_mul(&rhs.inner)
            .map_err(|err| map_candle_err("broadcast_mul", err))?;
        Ok(Self { inner })
    }

    /// Broadcasting elementwise division.
    pub fn broadcast_div(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "broadcast_div")?;
        let inner = self
            .inner
            .broadcast_div(&rhs.inner)
            .map_err(|err| map_candle_err("broadcast_div", err))?;
        Ok(Self { inner })
    }

    /// Computes `self * mul + add`.
    pub fn affine(&self, mul: f64, add: f64) -> Result<Self> {
        let inner = self
            .inner
            .affine(mul, add)
            .map_err(|err| map_candle_err("affine", err))?;
        Ok(Self { inner })
    }

    /// Elementwise negation.
    pub fn neg(&self) -> Result<Self> {
        let inner = self.inner.neg().map_err(|err| map_candle_err("neg", err))?;
        Ok(Self { inner })
    }

    /// Elementwise absolute value.
    pub fn abs(&self) -> Result<Self> {
        let inner = self.inner.abs().map_err(|err| map_candle_err("abs", err))?;
        Ok(Self { inner })
    }

    /// Elementwise square.
    pub fn sqr(&self) -> Result<Self> {
        let inner = self.inner.sqr().map_err(|err| map_candle_err("sqr", err))?;
        Ok(Self { inner })
    }

    /// Elementwise square root.
    pub fn sqrt(&self) -> Result<Self> {
        let inner = self
            .inner
            .sqrt()
            .map_err(|err| map_candle_err("sqrt", err))?;
        Ok(Self { inner })
    }

    /// Elementwise exponential.
    pub fn exp(&self) -> Result<Self> {
        let inner = self.inner.exp().map_err(|err| map_candle_err("exp", err))?;
        Ok(Self { inner })
    }

    /// Elementwise natural logarithm.
    pub fn log(&self) -> Result<Self> {
        let inner = self.inner.log().map_err(|err| map_candle_err("log", err))?;
        Ok(Self { inner })
    }

    /// Elementwise power `self^exponent`.
    pub fn powf(&self, exponent: f64) -> Result<Self> {
        let inner = self
            .inner
            .powf(exponent)
            .map_err(|err| map_candle_err("powf", err))?;
        Ok(Self { inner })
    }

    /// Clamps elements to `[min, max]`.
    pub fn clamp(&self, min: f64, max: f64) -> Result<Self> {
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(StanzaError::tensor(format!(
                "invalid clamp bounds [{min}, {max}]"
            )));
        }
        let inner = match self.dtype() {
            DType::F32 => self.inner.clamp(min as f32, max as f32),
            DType::F64 => self.inner.clamp(min, max),
            DType::I64 => self.inner.clamp(min as i64, max as i64),
            DType::U32 => self.inner.clamp(min as u32, max as u32),
            DType::U8 => self.inner.clamp(min as u8, max as u8),
            DType::F16 | DType::BF16 => self.inner.clamp(min as f32, max as f32),
        }
        .map_err(|err| map_candle_err("clamp", err))?;
        Ok(Self { inner })
    }

    /// Elementwise maximum.
    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "maximum")?;
        let inner = self
            .inner
            .maximum(&rhs.inner)
            .map_err(|err| map_candle_err("maximum", err))?;
        Ok(Self { inner })
    }

    /// Elementwise minimum.
    pub fn minimum(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "minimum")?;
        let inner = self
            .inner
            .minimum(&rhs.inner)
            .map_err(|err| map_candle_err("minimum", err))?;
        Ok(Self { inner })
    }

    /// Matrix multiplication.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "matmul")?;
        let inner = self
            .inner
            .matmul(&rhs.inner)
            .map_err(|err| map_candle_err("matmul", err))?;
        Ok(Self { inner })
    }

    /// Broadcasting matrix multiplication.
    pub fn broadcast_matmul(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "broadcast_matmul")?;
        let inner = self
            .inner
            .broadcast_matmul(&rhs.inner)
            .map_err(|err| map_candle_err("broadcast_matmul", err))?;
        Ok(Self { inner })
    }

    /// ReLU activation.
    pub fn relu(&self) -> Result<Self> {
        let inner = self
            .inner
            .relu()
            .map_err(|err| map_candle_err("relu", err))?;
        Ok(Self { inner })
    }

    /// Exact GELU activation (`erf`-based, matching PyTorch default `nn.GELU()`).
    pub fn gelu_erf(&self) -> Result<Self> {
        let inner = self
            .inner
            .gelu_erf()
            .map_err(|err| map_candle_err("gelu_erf", err))?;
        Ok(Self { inner })
    }

    /// Tanh-approximated GELU activation (`nn.GELU(approximate='tanh')`).
    pub fn gelu(&self) -> Result<Self> {
        let inner = self
            .inner
            .gelu()
            .map_err(|err| map_candle_err("gelu", err))?;
        Ok(Self { inner })
    }

    /// Hyperbolic tangent activation.
    pub fn tanh(&self) -> Result<Self> {
        let inner = self
            .inner
            .tanh()
            .map_err(|err| map_candle_err("tanh", err))?;
        Ok(Self { inner })
    }

    /// Sigmoid activation.
    pub fn sigmoid(&self) -> Result<Self> {
        let inner =
            candle_nn::ops::sigmoid(&self.inner).map_err(|err| map_candle_err("sigmoid", err))?;
        Ok(Self { inner })
    }

    /// SiLU (Swish) activation.
    pub fn silu(&self) -> Result<Self> {
        let inner = self
            .inner
            .silu()
            .map_err(|err| map_candle_err("silu", err))?;
        Ok(Self { inner })
    }

    /// LeakyReLU activation with slope `negative_slope` for negative values.
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Self> {
        if !negative_slope.is_finite() {
            return Err(StanzaError::tensor(format!(
                "leaky_relu negative_slope must be finite, got {negative_slope}"
            )));
        }
        let inner = candle_nn::ops::leaky_relu(&self.inner, negative_slope)
            .map_err(|err| map_candle_err("leaky_relu", err))?;
        Ok(Self { inner })
    }

    /// Numerically stable softmax along `dim`.
    pub fn softmax(&self, dim: usize) -> Result<Self> {
        let inner = candle_nn::ops::softmax(&self.inner, dim)
            .map_err(|err| map_candle_err("softmax", err))?;
        Ok(Self { inner })
    }

    /// Numerically stable log-softmax along `dim`.
    pub fn log_softmax(&self, dim: usize) -> Result<Self> {
        let inner = candle_nn::ops::log_softmax(&self.inner, dim)
            .map_err(|err| map_candle_err("log_softmax", err))?;
        Ok(Self { inner })
    }

    /// Sums all elements into a 0-D scalar tensor.
    pub fn sum_all(&self) -> Result<Self> {
        let inner = self
            .inner
            .sum_all()
            .map_err(|err| map_candle_err("sum_all", err))?;
        Ok(Self { inner })
    }

    /// Averages all elements into a 0-D scalar tensor.
    pub fn mean_all(&self) -> Result<Self> {
        let inner = self
            .inner
            .mean_all()
            .map_err(|err| map_candle_err("mean_all", err))?;
        Ok(Self { inner })
    }

    /// Sums along `dim`, removing that dimension.
    pub fn sum_dim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .sum(dim)
            .map_err(|err| map_candle_err("sum_dim", err))?;
        Ok(Self { inner })
    }

    /// Sums along `dim`, retaining a size-1 dimension.
    pub fn sum_keepdim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .sum_keepdim(dim)
            .map_err(|err| map_candle_err("sum_keepdim", err))?;
        Ok(Self { inner })
    }

    /// Averages along `dim`, removing that dimension.
    pub fn mean_dim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .mean(dim)
            .map_err(|err| map_candle_err("mean_dim", err))?;
        Ok(Self { inner })
    }

    /// Averages along `dim`, retaining a size-1 dimension.
    pub fn mean_keepdim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .mean_keepdim(dim)
            .map_err(|err| map_candle_err("mean_keepdim", err))?;
        Ok(Self { inner })
    }

    /// Computes biased variance along `dim`, retaining a size-1 dimension.
    pub fn var_keepdim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .var_keepdim(dim)
            .map_err(|err| map_candle_err("var_keepdim", err))?;
        Ok(Self { inner })
    }

    /// Computes maximum values along `dim`.
    pub fn max_dim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .max(dim)
            .map_err(|err| map_candle_err("max_dim", err))?;
        Ok(Self { inner })
    }

    /// Computes maximum values along `dim`, retaining a size-1 dimension.
    pub fn max_keepdim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .max_keepdim(dim)
            .map_err(|err| map_candle_err("max_keepdim", err))?;
        Ok(Self { inner })
    }

    /// Computes a numerically stable differentiable `logsumexp` along `dim`.
    pub fn logsumexp(&self, dim: usize, keepdim: bool) -> Result<Self> {
        let max = self.max_keepdim(dim)?;
        let shifted = self.broadcast_sub(&max)?;
        let sum_exp = shifted.exp()?.sum_keepdim(dim)?;
        let res = max.add(&sum_exp.log()?)?;
        if keepdim { Ok(res) } else { res.squeeze(dim) }
    }

    /// Applies 1-D cross-correlation convolution (`[N, C_in, L]` with kernel `[C_out, C_in / groups, K]`).
    pub fn conv1d(
        &self,
        kernel: &Self,
        padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        ensure_same_device(self, kernel, "conv1d")?;
        let inner = self
            .inner
            .conv1d(&kernel.inner, padding, stride, dilation, groups)
            .map_err(|err| map_candle_err("conv1d", err))?;
        Ok(Self { inner })
    }

    /// Computes minimum values along `dim`.
    pub fn min_dim(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .min(dim)
            .map_err(|err| map_candle_err("min_dim", err))?;
        Ok(Self { inner })
    }

    /// Computes argmax indices (`U32`) along `dim`.
    pub fn argmax(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .argmax(dim)
            .map_err(|err| map_candle_err("argmax", err))?;
        Ok(Self { inner })
    }

    /// Computes argmin indices (`U32`) along `dim`.
    pub fn argmin(&self, dim: usize) -> Result<Self> {
        let inner = self
            .inner
            .argmin(dim)
            .map_err(|err| map_candle_err("argmin", err))?;
        Ok(Self { inner })
    }

    /// Selects elements from `on_true` where `self` is non-zero and `on_false` otherwise.
    pub fn where_cond(&self, on_true: &Self, on_false: &Self) -> Result<Self> {
        ensure_same_device(self, on_true, "where_cond")?;
        ensure_same_device(self, on_false, "where_cond")?;
        let inner = self
            .inner
            .where_cond(&on_true.inner, &on_false.inner)
            .map_err(|err| map_candle_err("where_cond", err))?;
        Ok(Self { inner })
    }

    /// Elementwise equality comparison returning a `U8` mask (`0` or `1`).
    pub fn eq(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "eq")?;
        let inner = self
            .inner
            .eq(&rhs.inner)
            .map_err(|err| map_candle_err("eq", err))?;
        Ok(Self { inner })
    }

    /// Elementwise inequality comparison returning a `U8` mask (`0` or `1`).
    pub fn ne(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "ne")?;
        let inner = self
            .inner
            .ne(&rhs.inner)
            .map_err(|err| map_candle_err("ne", err))?;
        Ok(Self { inner })
    }

    /// Elementwise less-than comparison returning a `U8` mask (`0` or `1`).
    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "lt")?;
        let inner = self
            .inner
            .lt(&rhs.inner)
            .map_err(|err| map_candle_err("lt", err))?;
        Ok(Self { inner })
    }

    /// Elementwise less-than-or-equal comparison returning a `U8` mask (`0` or `1`).
    pub fn le(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "le")?;
        let inner = self
            .inner
            .le(&rhs.inner)
            .map_err(|err| map_candle_err("le", err))?;
        Ok(Self { inner })
    }

    /// Elementwise greater-than comparison returning a `U8` mask (`0` or `1`).
    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "gt")?;
        let inner = self
            .inner
            .gt(&rhs.inner)
            .map_err(|err| map_candle_err("gt", err))?;
        Ok(Self { inner })
    }

    /// Elementwise greater-than-or-equal comparison returning a `U8` mask (`0` or `1`).
    pub fn ge(&self, rhs: &Self) -> Result<Self> {
        ensure_same_device(self, rhs, "ge")?;
        let inner = self
            .inner
            .ge(&rhs.inner)
            .map_err(|err| map_candle_err("ge", err))?;
        Ok(Self { inner })
    }

    /// Replaces elements of `self` with `value` wherever `mask` is non-zero.
    pub fn masked_fill(&self, mask: &Self, value: f64) -> Result<Self> {
        ensure_same_device(self, mask, "masked_fill")?;
        if !mask.dtype().is_integer() {
            return Err(StanzaError::tensor(format!(
                "masked_fill requires an integer mask dtype, got {}",
                mask.dtype()
            )));
        }
        let fill = Self::full(value, self.shape(), self.dtype(), &self.device())?;
        let mask_bcast = mask.broadcast_as(self.shape())?;
        mask_bcast.where_cond(&fill, self)
    }

    /// Cross-entropy loss for raw logits `[N, C]` and class targets `[N]` (`U32`, `I64`, or `U8`).
    pub fn cross_entropy(&self, targets: &Self) -> Result<Self> {
        // DD:DQ-104 — Accepts U32/I64/U8 targets and validates class bounds before backend execution.
        ensure_same_device(self, targets, "cross_entropy")?;
        if self.rank() != 2 {
            return Err(StanzaError::tensor(format!(
                "cross_entropy expects 2-D logits [N, C], got shape {}",
                self.shape()
            )));
        }
        let dims = self.dims();
        let (batch, classes) = (dims[0], dims[1]);
        if targets.dims() != [batch] {
            return Err(StanzaError::tensor(format!(
                "cross_entropy targets shape mismatch: expected [{batch}], got {}",
                targets.shape()
            )));
        }
        if batch == 0 || classes == 0 {
            return Err(StanzaError::tensor(
                "cross_entropy requires non-empty batch and class dimensions",
            ));
        }
        validate_index_tensor(targets, classes, "cross_entropy")?;
        let inner = candle_nn::loss::cross_entropy(&self.inner, &targets.inner)
            .map_err(|err| map_candle_err("cross_entropy", err))?;
        Ok(Self { inner })
    }

    /// Negative log-likelihood loss for log-probabilities `[N, C]` and targets `[N]`.
    pub fn nll_loss(&self, targets: &Self) -> Result<Self> {
        // DD:DQ-104 — Accepts U32/I64/U8 targets and validates class bounds before backend execution.
        ensure_same_device(self, targets, "nll_loss")?;
        if self.rank() != 2 {
            return Err(StanzaError::tensor(format!(
                "nll_loss expects 2-D log-probabilities [N, C], got shape {}",
                self.shape()
            )));
        }
        let dims = self.dims();
        let (batch, classes) = (dims[0], dims[1]);
        if targets.dims() != [batch] {
            return Err(StanzaError::tensor(format!(
                "nll_loss targets shape mismatch: expected [{batch}], got {}",
                targets.shape()
            )));
        }
        if batch == 0 || classes == 0 {
            return Err(StanzaError::tensor(
                "nll_loss requires non-empty batch and class dimensions",
            ));
        }
        validate_index_tensor(targets, classes, "nll_loss")?;
        let inner = candle_nn::loss::nll(&self.inner, &targets.inner)
            .map_err(|err| map_candle_err("nll_loss", err))?;
        Ok(Self { inner })
    }

    /// Mean squared error loss between `self` and `targets`.
    pub fn mse_loss(&self, targets: &Self) -> Result<Self> {
        ensure_same_device(self, targets, "mse_loss")?;
        if self.shape() != targets.shape() {
            return Err(StanzaError::tensor(format!(
                "mse_loss shape mismatch: predictions {} vs targets {}",
                self.shape(),
                targets.shape()
            )));
        }
        if self.elem_count() == 0 {
            return Err(StanzaError::tensor("mse_loss requires non-empty tensors"));
        }
        let inner = candle_nn::loss::mse(&self.inner, &targets.inner)
            .map_err(|err| map_candle_err("mse_loss", err))?;
        Ok(Self { inner })
    }

    /// Runs reverse-mode automatic differentiation from a differentiable 0-D scalar float tensor.
    ///
    /// Rejects non-scalar tensors, integer tensors, and tensors disconnected from any
    /// differentiable variable with [`StanzaError::Tensor`] (`E401`).
    pub fn backward(&self) -> Result<GradStore> {
        // DD:DQ-106 — Enforces scalar float differentiable loss before invoking Candle backward.
        if self.rank() != 0 {
            return Err(StanzaError::tensor(format!(
                "backward requires a 0-D scalar loss tensor, got shape {}",
                self.shape()
            )));
        }
        if !self.dtype().is_float() {
            return Err(StanzaError::tensor(format!(
                "backward requires a floating-point tensor, got dtype {}",
                self.dtype()
            )));
        }
        let sorted = self.inner.sorted_nodes();
        if !self.inner.is_variable() && sorted.is_empty() {
            return Err(StanzaError::tensor(
                "backward called on a non-differentiable tensor with no variable ancestors",
            ));
        }
        let raw_grads = self
            .inner
            .backward()
            .map_err(|err| map_candle_err("backward", err))?;

        let mut store = GradStore::new();
        for node in sorted {
            if node.is_variable()
                && let Some(grad) = raw_grads.get_id(node.id())
            {
                let id = TensorId { inner: node.id() };
                store.insert_by_id(id, Tensor::from_candle(grad.detach()));
            }
        }
        Ok(store)
    }
}

fn validate_slice_len(len: usize, shape: &Shape) -> Result<()> {
    let expected = shape.checked_elem_count()?;
    if len != expected {
        return Err(StanzaError::tensor(format!(
            "slice length {len} does not match shape {shape} (expected {expected} elements)"
        )));
    }
    Ok(())
}

pub(crate) fn ensure_same_device(lhs: &Tensor, rhs: &Tensor, op: &str) -> Result<()> {
    if !lhs.device().same_device(&rhs.device()) {
        return Err(StanzaError::device(format!(
            "{op}: device mismatch between {} and {}",
            lhs.device(),
            rhs.device()
        )));
    }
    Ok(())
}

/// Validates that `indices` uses a supported index dtype (`U32`, `I64`, `U8`) and that every
/// element lies within `0..upper_bound`.
pub(crate) fn validate_index_tensor(indices: &Tensor, upper_bound: usize, op: &str) -> Result<()> {
    if !indices.dtype().is_index() {
        return Err(StanzaError::tensor(format!(
            "{op}: index tensor must have dtype u32, i64, or u8, got {}",
            indices.dtype()
        )));
    }
    let cpu = indices.to_device(&ComputeDevice::cpu())?;
    match cpu.dtype() {
        DType::U32 => {
            for (pos, idx) in cpu.to_vec_u32()?.into_iter().enumerate() {
                if (idx as usize) >= upper_bound {
                    return Err(StanzaError::tensor(format!(
                        "{op}: index {idx} at position {pos} out of bounds for size {upper_bound}"
                    )));
                }
            }
        }
        DType::I64 => {
            for (pos, idx) in cpu.to_vec_i64()?.into_iter().enumerate() {
                if idx < 0 || (idx as usize) >= upper_bound {
                    return Err(StanzaError::tensor(format!(
                        "{op}: index {idx} at position {pos} out of bounds for size {upper_bound}"
                    )));
                }
            }
        }
        DType::U8 => {
            for (pos, idx) in cpu.to_vec_u8()?.into_iter().enumerate() {
                if (idx as usize) >= upper_bound {
                    return Err(StanzaError::tensor(format!(
                        "{op}: index {idx} at position {pos} out of bounds for size {upper_bound}"
                    )));
                }
            }
        }
        other => {
            return Err(StanzaError::tensor(format!(
                "{op}: unsupported index dtype {other}"
            )));
        }
    }
    Ok(())
}

/// Project-owned gradient store mapping [`TensorId`] keys to gradient [`Tensor`]s in
/// deterministic insertion/topological order.
#[derive(Clone, Default)]
pub struct GradStore {
    entries: Vec<(TensorId, Tensor)>,
    index: HashMap<TensorId, usize>,
}

impl fmt::Debug for GradStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GradStore")
            .field("len", &self.entries.len())
            .finish()
    }
}

impl GradStore {
    /// Creates an empty gradient store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of stored gradients.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no gradients are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up the gradient associated with `tensor`.
    pub fn get(&self, tensor: &Tensor) -> Option<&Tensor> {
        self.get_by_id(tensor.id())
    }

    /// Looks up the gradient associated with `id`.
    pub fn get_by_id(&self, id: TensorId) -> Option<&Tensor> {
        self.index.get(&id).map(|&idx| &self.entries[idx].1)
    }

    /// Inserts or replaces the gradient for `tensor`, returning any previous gradient.
    pub fn insert(&mut self, tensor: &Tensor, grad: Tensor) -> Option<Tensor> {
        self.insert_by_id(tensor.id(), grad)
    }

    /// Inserts or replaces the gradient for `id`, returning any previous gradient.
    pub fn insert_by_id(&mut self, id: TensorId, grad: Tensor) -> Option<Tensor> {
        if let Some(&idx) = self.index.get(&id) {
            let prev = std::mem::replace(&mut self.entries[idx].1, grad);
            Some(prev)
        } else {
            let idx = self.entries.len();
            self.entries.push((id, grad));
            self.index.insert(id, idx);
            None
        }
    }

    /// Removes and returns the gradient associated with `tensor`.
    pub fn remove(&mut self, tensor: &Tensor) -> Option<Tensor> {
        self.remove_by_id(tensor.id())
    }

    /// Removes and returns the gradient associated with `id`, preserving deterministic order.
    pub fn remove_by_id(&mut self, id: TensorId) -> Option<Tensor> {
        let idx = self.index.remove(&id)?;
        let (_, grad) = self.entries.remove(idx);
        for (new_idx, (entry_id, _)) in self.entries.iter().enumerate().skip(idx) {
            self.index.insert(*entry_id, new_idx);
        }
        Some(grad)
    }

    /// Iterates over `(TensorId, &Tensor)` pairs in deterministic order.
    pub fn iter(&self) -> impl Iterator<Item = (TensorId, &Tensor)> {
        self.entries.iter().map(|(id, g)| (*id, g))
    }

    /// Adds all gradients from `other` into `self` atomically (validating shapes/devices first).
    pub fn accumulate(&mut self, other: &Self) -> Result<()> {
        let mut updates = Vec::with_capacity(other.entries.len());
        for (id, grad) in &other.entries {
            if let Some(&idx) = self.index.get(id) {
                let summed = self.entries[idx].1.add(grad)?.detach();
                updates.push((*id, summed));
            } else {
                updates.push((*id, grad.detach()));
            }
        }
        for (id, grad) in updates {
            self.insert_by_id(id, grad);
        }
        Ok(())
    }

    /// Scales every stored gradient by `factor` (must be finite).
    pub fn scale(&mut self, factor: f64) -> Result<()> {
        if !factor.is_finite() {
            return Err(StanzaError::tensor(format!(
                "gradient scale factor must be finite, got {factor}"
            )));
        }
        let mut scaled = Vec::with_capacity(self.entries.len());
        for (id, grad) in &self.entries {
            scaled.push((*id, grad.affine(factor, 0.0)?.detach()));
        }
        for (idx, (_, grad)) in scaled.into_iter().enumerate() {
            self.entries[idx].1 = grad;
        }
        Ok(())
    }

    /// Returns `true` if any stored gradient contains `NaN` or `Inf`.
    pub fn has_non_finite(&self) -> Result<bool> {
        for (_, grad) in &self.entries {
            if !grad.is_all_finite()? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Clears all stored gradients.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn tensor_and_rng_types_are_send_and_sync() {
        assert_send_sync::<Shape>();
        assert_send_sync::<Tensor>();
        assert_send_sync::<TensorId>();
        assert_send_sync::<GradStore>();
        assert_send_sync::<ExecutionMode>();
        assert_send_sync::<RngSeed>();
        assert_send_sync::<DeterministicRng>();
    }

    #[test]
    fn deterministic_rng_reproduces_identical_sequences() {
        let mut a = DeterministicRng::from_seed(RngSeed::new(42));
        let mut b = DeterministicRng::from_seed(RngSeed::new(42));
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert_eq!(
            a.fill_uniform_f32(16, -0.5, 0.5).unwrap(),
            b.fill_uniform_f32(16, -0.5, 0.5).unwrap()
        );
        assert_eq!(
            a.fill_normal_f32(16, 0.0, 1.0).unwrap(),
            b.fill_normal_f32(16, 0.0, 1.0).unwrap()
        );

        assert_eq!(a.fill_uniform_f32(4, 1.0, 1.0).unwrap_err().code(), "E401");
        assert_eq!(a.fill_normal_f32(4, 0.0, -0.1).unwrap_err().code(), "E401");
        assert_eq!(a.bernoulli(1.5).unwrap_err().code(), "E401");
    }

    #[test]
    fn tensor_index_operations_accept_u32_i64_u8_and_reject_out_of_bounds() {
        let dev = ComputeDevice::cpu();
        let table = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2], &dev).unwrap();

        let idx_u32 = Tensor::from_slice_u32(&[2, 0], [2], &dev).unwrap();
        let idx_i64 = Tensor::from_slice_i64(&[2, 0], [2], &dev).unwrap();
        let idx_u8 = Tensor::from_slice_u8(&[2, 0], [2], &dev).unwrap();

        let expected = vec![5.0, 6.0, 1.0, 2.0];
        assert_eq!(
            table
                .index_select(&idx_u32, 0)
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            expected
        );
        assert_eq!(
            table
                .index_select(&idx_i64, 0)
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            expected
        );
        assert_eq!(
            table
                .index_select(&idx_u8, 0)
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            expected
        );

        let neg = Tensor::from_slice_i64(&[-1], [1], &dev).unwrap();
        assert_eq!(table.index_select(&neg, 0).unwrap_err().code(), "E401");

        let oob = Tensor::from_slice_u32(&[3], [1], &dev).unwrap();
        assert_eq!(table.index_select(&oob, 0).unwrap_err().code(), "E401");

        let bad_dtype = Tensor::from_slice_f32(&[0.0], [1], &dev).unwrap();
        assert_eq!(
            table.index_select(&bad_dtype, 0).unwrap_err().code(),
            "E401"
        );
    }

    #[test]
    fn backward_rejects_non_scalar_and_accumulates_gradients() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let p = store
            .insert_tensor(
                "w",
                Tensor::from_slice_f32(&[2.0, -3.0], [2], &dev).unwrap(),
                true,
            )
            .unwrap();

        // Non-scalar backward must be rejected with E401.
        let non_scalar = p.as_tensor().sqr().unwrap();
        assert_eq!(non_scalar.backward().unwrap_err().code(), "E401");

        // Constant scalar disconnected from variables must be rejected with E401.
        let detached = Tensor::scalar_f32(5.0, &dev).unwrap();
        assert_eq!(detached.backward().unwrap_err().code(), "E401");

        // Integer scalar must be rejected with E401.
        let int_scalar = Tensor::from_slice_i64(&[1], [], &dev).unwrap();
        assert_eq!(int_scalar.backward().unwrap_err().code(), "E401");

        // Differentiable scalar loss: sum(w^2) -> grad = 2 * w = [4.0, -6.0].
        let loss = p.as_tensor().sqr().unwrap().sum_all().unwrap();
        let mut grads1 = loss.backward().unwrap();
        let g = grads1.get_by_id(p.tensor_id()).unwrap();
        assert_eq!(g.to_vec_f32().unwrap(), vec![4.0, -6.0]);
        assert!(!grads1.has_non_finite().unwrap());

        let grads2 = p
            .as_tensor()
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        grads1.accumulate(&grads2).unwrap();
        grads1.scale(0.5).unwrap();
        assert_eq!(
            grads1
                .get_by_id(p.tensor_id())
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            vec![4.0, -6.0]
        );
    }

    #[test]
    fn losses_and_activations_compute_expected_values() {
        let dev = ComputeDevice::cpu();
        let logits = Tensor::from_slice_f32(&[2.0, 0.0, 0.0, 2.0], [2, 2], &dev).unwrap();
        let targets_i64 = Tensor::from_slice_i64(&[0, 1], [2], &dev).unwrap();
        let ce = logits.cross_entropy(&targets_i64).unwrap();
        let log_probs = logits.log_softmax(1).unwrap();
        let nll = log_probs.nll_loss(&targets_i64).unwrap();
        let diff = (ce.to_scalar_f32().unwrap() - nll.to_scalar_f32().unwrap()).abs();
        assert!(diff < 1e-6);

        let pred = Tensor::from_slice_f32(&[1.0, 3.0], [2], &dev).unwrap();
        let gold = Tensor::from_slice_f32(&[1.0, 1.0], [2], &dev).unwrap();
        let mse = pred.mse_loss(&gold).unwrap().to_scalar_f32().unwrap();
        assert!((mse - 2.0).abs() < 1e-6);

        let oob_target = Tensor::from_slice_i64(&[0, 2], [2], &dev).unwrap();
        assert_eq!(
            logits.cross_entropy(&oob_target).unwrap_err().code(),
            "E401"
        );
    }

    #[test]
    fn index_select_supports_non_contiguous_transposed_tensors() {
        // DD:DQ-252 — Offline synthetic regression test for D-6 (non-contiguous Tensor::index_select).
        let dev = ComputeDevice::cpu();
        let mat = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &dev).unwrap();
        let transposed = mat.transpose(0, 1).unwrap(); // [3, 2], non-contiguous
        let idx = Tensor::from_slice_u32(&[2, 0], [2], &dev).unwrap();
        let selected = transposed.index_select(&idx, 0).unwrap();
        assert_eq!(selected.dims(), &[2, 2]);
        assert_eq!(selected.to_vec_f32().unwrap(), vec![3.0, 6.0, 1.0, 4.0]);
    }
}
