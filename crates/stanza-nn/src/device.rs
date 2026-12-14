//! Backend-isolated compute device and tensor element data type contracts.

// DD:DQ-102 — Isolates Candle backend device and dtype types behind Send + Sync wrappers.
// DD:DQ-103 — Defines DeviceRequest, ComputeDevice, DeviceKind, and DType without silent fallback.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

// DD:DQ-269 — Adds 4-part Rustdoc and examples to DeviceRequest and ComputeDevice.
/// Backend-neutral compute device selection request.
///
/// Explicit accelerator requests (`Cuda`, `Metal`) fail with [`StanzaError::Device`] (`E402`)
/// rather than silently falling back to CPU when the requested backend is unavailable.
///
/// # Thread Safety
///
/// `DeviceRequest` is `Copy + Send + Sync + Hash`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces PyTorch device strings with a `#[non_exhaustive]` enum that enforces explicit
/// failure on unavailable GPU requests.
///
/// # Examples
///
/// ```rust
/// use std::str::FromStr;
/// use stanza_resf_nn::DeviceRequest;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let req = DeviceRequest::from_str("cpu")?;
/// assert_eq!(req, DeviceRequest::Cpu);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DeviceRequest {
    /// Automatically prefer an available accelerator and fall back to CPU.
    #[default]
    Auto,
    /// Execute strictly on CPU.
    Cpu,
    /// Execute strictly on the specified CUDA device ordinal (no silent CPU fallback).
    Cuda(usize),
    /// Execute strictly on the specified Apple Metal device ordinal (no silent CPU fallback).
    Metal(usize),
}

impl fmt::Display for DeviceRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(ordinal) => write!(f, "cuda:{ordinal}"),
            Self::Metal(ordinal) => write!(f, "metal:{ordinal}"),
        }
    }
}

impl FromStr for DeviceRequest {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        if s.chars().any(char::is_control) {
            return Err(StanzaError::device(format!(
                "device specification '{s}' contains control characters"
            )));
        }
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(StanzaError::device(
                "device specification must not be empty",
            ));
        }
        if trimmed.chars().any(char::is_whitespace) {
            return Err(StanzaError::device(format!(
                "device specification '{trimmed}' contains invalid interior whitespace"
            )));
        }

        let normalized = trimmed.to_ascii_lowercase();
        match normalized.as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda(0)),
            "metal" | "mps" => Ok(Self::Metal(0)),
            _ => {
                if let Some(rest) = normalized
                    .strip_prefix("cuda:")
                    .or_else(|| normalized.strip_prefix("gpu:"))
                {
                    let ordinal = parse_device_ordinal(trimmed, rest)?;
                    Ok(Self::Cuda(ordinal))
                } else if let Some(rest) = normalized
                    .strip_prefix("metal:")
                    .or_else(|| normalized.strip_prefix("mps:"))
                {
                    let ordinal = parse_device_ordinal(trimmed, rest)?;
                    Ok(Self::Metal(ordinal))
                } else {
                    Err(StanzaError::device(format!(
                        "unsupported device specification '{trimmed}'"
                    )))
                }
            }
        }
    }
}

fn parse_device_ordinal(raw: &str, ordinal_str: &str) -> Result<usize> {
    if ordinal_str.is_empty() || !ordinal_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(StanzaError::device(format!(
            "invalid device ordinal in '{raw}'"
        )));
    }
    ordinal_str
        .parse::<usize>()
        .map_err(|err| StanzaError::device(format!("invalid device ordinal in '{raw}': {err}")))
}

/// Active backend kind of a resolved [`ComputeDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DeviceKind {
    /// CPU execution backend.
    Cpu,
    /// CUDA GPU execution backend with device ordinal.
    Cuda(usize),
    /// Apple Metal GPU execution backend with device ordinal.
    Metal(usize),
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(ordinal) => write!(f, "cuda:{ordinal}"),
            Self::Metal(ordinal) => write!(f, "metal:{ordinal}"),
        }
    }
}

/// Opaque handle to a resolved neural compute device.
///
/// Wraps the underlying tensor backend device so external crate types never appear in
/// public API signatures.
///
/// # Errors
///
/// [`ComputeDevice::resolve`] returns [`StanzaError::Device`] (`E402`) if an explicit CUDA or
/// Metal device is requested without the corresponding feature or hardware.
///
/// # Thread Safety
///
/// `ComputeDevice` is `Clone + Send + Sync`.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_nn::{ComputeDevice, DeviceRequest};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let dev = ComputeDevice::resolve(DeviceRequest::Cpu)?;
/// assert_eq!(dev.to_string(), "cpu");
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ComputeDevice {
    inner: candle_core::Device,
    kind: DeviceKind,
}

impl fmt::Debug for ComputeDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputeDevice")
            .field("kind", &self.kind)
            .finish()
    }
}

impl fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kind)
    }
}

impl ComputeDevice {
    /// Returns the CPU compute device.
    pub fn cpu() -> Self {
        Self {
            inner: candle_core::Device::Cpu,
            kind: DeviceKind::Cpu,
        }
    }

    /// Resolves a [`DeviceRequest`] into an active [`ComputeDevice`].
    ///
    /// [`DeviceRequest::Auto`] tries compiled accelerators before falling back to CPU.
    /// Explicit [`DeviceRequest::Cuda`] or [`DeviceRequest::Metal`] requests fail with
    /// [`StanzaError::Device`] (`E402`) rather than silently falling back to CPU.
    pub fn resolve(request: DeviceRequest) -> Result<Self> {
        // DD:DQ-103 — Rejects explicit accelerator failure with E402 instead of silent CPU fallback.
        match request {
            DeviceRequest::Cpu => Ok(Self::cpu()),
            DeviceRequest::Cuda(ordinal) => Self::try_cuda(ordinal),
            DeviceRequest::Metal(ordinal) => Self::try_metal(ordinal),
            DeviceRequest::Auto => {
                if let Ok(dev) = Self::try_cuda(0) {
                    return Ok(dev);
                }
                if let Ok(dev) = Self::try_metal(0) {
                    return Ok(dev);
                }
                Ok(Self::cpu())
            }
        }
    }

    fn try_cuda(ordinal: usize) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let inner = candle_core::Device::new_cuda(ordinal).map_err(|err| {
                StanzaError::device(format!("failed to initialize CUDA device {ordinal}: {err}"))
            })?;
            Ok(Self {
                inner,
                kind: DeviceKind::Cuda(ordinal),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(StanzaError::device(format!(
                "CUDA device {ordinal} requested, but stanza-resf-nn was compiled without the 'cuda' feature"
            )))
        }
    }

    fn try_metal(ordinal: usize) -> Result<Self> {
        #[cfg(feature = "metal")]
        {
            let inner = candle_core::Device::new_metal(ordinal).map_err(|err| {
                StanzaError::device(format!(
                    "failed to initialize Metal device {ordinal}: {err}"
                ))
            })?;
            Ok(Self {
                inner,
                kind: DeviceKind::Metal(ordinal),
            })
        }
        #[cfg(not(feature = "metal"))]
        {
            Err(StanzaError::device(format!(
                "Metal device {ordinal} requested, but stanza-resf-nn was compiled without the 'metal' feature"
            )))
        }
    }

    /// Returns the active [`DeviceKind`].
    pub const fn kind(&self) -> DeviceKind {
        self.kind
    }

    /// Returns `true` if this handle targets the CPU backend.
    pub const fn is_cpu(&self) -> bool {
        matches!(self.kind, DeviceKind::Cpu)
    }

    /// Returns `true` if this handle targets a hardware accelerator (CUDA or Metal).
    pub const fn is_accelerated(&self) -> bool {
        !self.is_cpu()
    }

    /// Returns `true` when both handles reference the exact same underlying backend device.
    pub fn same_device(&self, other: &Self) -> bool {
        self.kind == other.kind && self.inner.same_device(&other.inner)
    }

    /// Lists backend kinds available in the current build and runtime environment.
    pub fn available_backends() -> Vec<DeviceKind> {
        let mut backends = Vec::new();
        if Self::try_cuda(0).is_ok() {
            backends.push(DeviceKind::Cuda(0));
        }
        if Self::try_metal(0).is_ok() {
            backends.push(DeviceKind::Metal(0));
        }
        backends.push(DeviceKind::Cpu);
        backends
    }

    pub(crate) fn inner(&self) -> &candle_core::Device {
        &self.inner
    }

    pub(crate) fn from_candle(inner: &candle_core::Device) -> Result<Self> {
        let kind = match inner.location() {
            candle_core::DeviceLocation::Cpu => DeviceKind::Cpu,
            candle_core::DeviceLocation::Cuda { gpu_id } => DeviceKind::Cuda(gpu_id),
            candle_core::DeviceLocation::Metal { gpu_id } => DeviceKind::Metal(gpu_id),
        };
        Ok(Self {
            inner: inner.clone(),
            kind,
        })
    }
}

/// Backend-neutral tensor element data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum DType {
    /// 32-bit IEEE 754 floating point (default neural compute precision).
    #[default]
    F32,
    /// 64-bit IEEE 754 floating point.
    F64,
    /// 16-bit IEEE 754 half-precision floating point.
    F16,
    /// 16-bit brain floating point.
    BF16,
    /// 64-bit signed integer (compatible with PyTorch `LongTensor` indices).
    I64,
    /// 32-bit unsigned integer (native Candle index type).
    U32,
    /// 8-bit unsigned integer (masks and compact indices).
    U8,
}

impl DType {
    /// Returns the element width in bytes.
    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::U32 => 4,
            Self::F64 | Self::I64 => 8,
        }
    }

    /// Returns `true` for floating-point data types.
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::F16 | Self::BF16)
    }

    /// Returns `true` for integer data types.
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::I64 | Self::U32 | Self::U8)
    }

    /// Returns `true` when this data type is accepted as a tensor index (`U32`, `I64`, or `U8`).
    pub const fn is_index(self) -> bool {
        matches!(self, Self::U32 | Self::I64 | Self::U8)
    }

    /// Returns the canonical lowercase string identifier for this data type.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I64 => "i64",
            Self::U32 => "u32",
            Self::U8 => "u8",
        }
    }

    pub(crate) const fn to_candle(self) -> candle_core::DType {
        match self {
            Self::F32 => candle_core::DType::F32,
            Self::F64 => candle_core::DType::F64,
            Self::F16 => candle_core::DType::F16,
            Self::BF16 => candle_core::DType::BF16,
            Self::I64 => candle_core::DType::I64,
            Self::U32 => candle_core::DType::U32,
            Self::U8 => candle_core::DType::U8,
        }
    }

    pub(crate) fn from_candle(dtype: candle_core::DType) -> Result<Self> {
        match dtype {
            candle_core::DType::F32 => Ok(Self::F32),
            candle_core::DType::F64 => Ok(Self::F64),
            candle_core::DType::F16 => Ok(Self::F16),
            candle_core::DType::BF16 => Ok(Self::BF16),
            candle_core::DType::I64 => Ok(Self::I64),
            candle_core::DType::U32 => Ok(Self::U32),
            candle_core::DType::U8 => Ok(Self::U8),
            other => Err(StanzaError::tensor(format!(
                "unsupported backend tensor dtype '{}'",
                other.as_str()
            ))),
        }
    }

    pub(crate) const fn to_safetensors(self) -> safetensors::Dtype {
        match self {
            Self::F32 => safetensors::Dtype::F32,
            Self::F64 => safetensors::Dtype::F64,
            Self::F16 => safetensors::Dtype::F16,
            Self::BF16 => safetensors::Dtype::BF16,
            Self::I64 => safetensors::Dtype::I64,
            Self::U32 => safetensors::Dtype::U32,
            Self::U8 => safetensors::Dtype::U8,
        }
    }

    pub(crate) fn from_safetensors(dtype: safetensors::Dtype) -> Result<Self> {
        match dtype {
            safetensors::Dtype::F32 => Ok(Self::F32),
            safetensors::Dtype::F64 => Ok(Self::F64),
            safetensors::Dtype::F16 => Ok(Self::F16),
            safetensors::Dtype::BF16 => Ok(Self::BF16),
            safetensors::Dtype::I64 => Ok(Self::I64),
            safetensors::Dtype::U32 => Ok(Self::U32),
            safetensors::Dtype::U8 => Ok(Self::U8),
            other => Err(StanzaError::checkpoint(format!(
                "unsupported safetensors dtype '{other:?}'"
            ))),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DType {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "float32" | "float" => Ok(Self::F32),
            "f64" | "float64" | "double" => Ok(Self::F64),
            "f16" | "float16" | "half" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "i64" | "int64" | "long" => Ok(Self::I64),
            "u32" | "uint32" => Ok(Self::U32),
            "u8" | "uint8" | "byte" => Ok(Self::U8),
            other => Err(StanzaError::tensor(format!(
                "unsupported tensor dtype '{other}'"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn device_types_are_send_and_sync() {
        assert_send_sync::<DeviceRequest>();
        assert_send_sync::<DeviceKind>();
        assert_send_sync::<ComputeDevice>();
        assert_send_sync::<DType>();
    }

    #[test]
    fn device_request_parsing_and_display_round_trip() {
        assert_eq!(DeviceRequest::default(), DeviceRequest::Auto);
        assert_eq!(
            "auto".parse::<DeviceRequest>().unwrap(),
            DeviceRequest::Auto
        );
        assert_eq!(
            "  CPU ".parse::<DeviceRequest>().unwrap(),
            DeviceRequest::Cpu
        );
        assert_eq!(
            "cuda".parse::<DeviceRequest>().unwrap(),
            DeviceRequest::Cuda(0)
        );
        assert_eq!(
            "gpu:2".parse::<DeviceRequest>().unwrap(),
            DeviceRequest::Cuda(2)
        );
        assert_eq!(
            "metal".parse::<DeviceRequest>().unwrap(),
            DeviceRequest::Metal(0)
        );
        assert_eq!(
            "mps:1".parse::<DeviceRequest>().unwrap(),
            DeviceRequest::Metal(1)
        );

        for req in [
            DeviceRequest::Auto,
            DeviceRequest::Cpu,
            DeviceRequest::Cuda(3),
            DeviceRequest::Metal(1),
        ] {
            let text = req.to_string();
            assert_eq!(text.parse::<DeviceRequest>().unwrap(), req);
        }

        for invalid in ["", "   ", "cuda:-1", "cuda:abc", "cpu 0", "tpu:0", "cpu\n"] {
            let err = invalid.parse::<DeviceRequest>().unwrap_err();
            assert_eq!(err.code(), "E402");
        }
    }

    #[test]
    fn compute_device_resolves_cpu_and_rejects_unavailable_accelerator() {
        let auto = ComputeDevice::resolve(DeviceRequest::Auto).unwrap();
        let cpu = ComputeDevice::resolve(DeviceRequest::Cpu).unwrap();
        assert!(cpu.is_cpu());
        assert!(!cpu.is_accelerated());
        assert_eq!(cpu.kind(), DeviceKind::Cpu);
        assert!(cpu.same_device(&ComputeDevice::cpu()));
        assert!(ComputeDevice::available_backends().contains(&DeviceKind::Cpu));

        #[cfg(not(feature = "cuda"))]
        {
            let err = ComputeDevice::resolve(DeviceRequest::Cuda(0)).unwrap_err();
            assert_eq!(err.code(), "E402");
        }

        #[cfg(not(feature = "metal"))]
        {
            let err = ComputeDevice::resolve(DeviceRequest::Metal(0)).unwrap_err();
            assert_eq!(err.code(), "E402");
        }

        #[cfg(all(not(feature = "cuda"), not(feature = "metal")))]
        assert!(auto.is_cpu());
    }

    #[test]
    fn dtype_properties_and_round_trip_match_contract() {
        assert_eq!(DType::default(), DType::F32);
        assert_eq!(DType::F32.size_in_bytes(), 4);
        assert_eq!(DType::F64.size_in_bytes(), 8);
        assert_eq!(DType::F16.size_in_bytes(), 2);
        assert_eq!(DType::BF16.size_in_bytes(), 2);
        assert_eq!(DType::I64.size_in_bytes(), 8);
        assert_eq!(DType::U32.size_in_bytes(), 4);
        assert_eq!(DType::U8.size_in_bytes(), 1);

        assert!(DType::F32.is_float());
        assert!(!DType::F32.is_integer());
        assert!(DType::U32.is_index());
        assert!(DType::I64.is_index());
        assert!(DType::U8.is_index());
        assert!(!DType::F32.is_index());

        for dt in [
            DType::F32,
            DType::F64,
            DType::F16,
            DType::BF16,
            DType::I64,
            DType::U32,
            DType::U8,
        ] {
            assert_eq!(dt.to_string().parse::<DType>().unwrap(), dt);
            assert_eq!(DType::from_candle(dt.to_candle()).unwrap(), dt);
            assert_eq!(DType::from_safetensors(dt.to_safetensors()).unwrap(), dt);
        }

        let err = "f128".parse::<DType>().unwrap_err();
        assert_eq!(err.code(), "E401");
    }
}
