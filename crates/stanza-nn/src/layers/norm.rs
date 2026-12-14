//! Layer normalization (`LayerNorm`) following PyTorch normalization and affine conventions.

// DD:DQ-110 — Implements LayerNorm with normalized_shape, eps validation (E404), and optional elementwise affine.

use stanza_resf_infra::{Result, StanzaError};

use crate::device::DType;
use crate::layers::init::InitStrategy;
use crate::params::{Param, ParamScope};
use crate::tensor::{DeterministicRng, ExecutionMode, Shape, Tensor};

/// Layer normalization over the last `normalized_shape.rank()` dimensions.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    normalized_shape: Shape,
    eps: f64,
    weight: Option<Param>,
    bias: Option<Param>,
}

impl LayerNorm {
    /// Creates a 1-D [`LayerNorm`] over the trailing dimension of size `normalized_dim`.
    pub fn new(
        scope: &ParamScope,
        normalized_dim: usize,
        eps: f64,
        elementwise_affine: bool,
    ) -> Result<Self> {
        Self::new_nd(scope, [normalized_dim], eps, elementwise_affine)
    }

    /// Creates a [`LayerNorm`] over arbitrary trailing dimensions `normalized_shape`.
    pub fn new_nd(
        scope: &ParamScope,
        normalized_shape: impl Into<Shape>,
        eps: f64,
        elementwise_affine: bool,
    ) -> Result<Self> {
        let normalized_shape = normalized_shape.into();
        if normalized_shape.rank() == 0 || normalized_shape.dims().contains(&0) {
            return Err(StanzaError::layer(format!(
                "LayerNorm normalized_shape must have positive dimensions, got {normalized_shape}"
            )));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(StanzaError::layer(format!(
                "LayerNorm eps must be finite and > 0.0, got {eps}"
            )));
        }

        let dtype = scope.default_dtype();
        let mut dummy_rng = DeterministicRng::from_u64(0);
        let (weight, bias) = if elementwise_affine {
            let w = scope.get_or_init("weight", &normalized_shape, dtype, true, |s, dt, dev| {
                InitStrategy::Ones.initialize_tensor(s, dt, dev, &mut dummy_rng)
            })?;
            let b = scope.get_or_init("bias", &normalized_shape, dtype, true, |s, dt, dev| {
                InitStrategy::Zeros.initialize_tensor(s, dt, dev, &mut dummy_rng)
            })?;
            (Some(w), Some(b))
        } else {
            (None, None)
        };

        Ok(Self {
            normalized_shape,
            eps,
            weight,
            bias,
        })
    }

    /// Returns the normalized trailing shape.
    pub fn normalized_shape(&self) -> &Shape {
        &self.normalized_shape
    }

    /// Returns the numerical stability epsilon.
    pub const fn eps(&self) -> f64 {
        self.eps
    }

    /// Returns `true` when learnable affine parameters (`weight`, `bias`) are enabled.
    pub const fn has_elementwise_affine(&self) -> bool {
        self.weight.is_some()
    }

    /// Returns the optional affine scale parameter (`weight`).
    pub fn weight(&self) -> Option<&Param> {
        self.weight.as_ref()
    }

    /// Returns the optional affine shift parameter (`bias`).
    pub fn bias(&self) -> Option<&Param> {
        self.bias.as_ref()
    }

    /// Applies layer normalization to `input`.
    pub fn forward(&self, input: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let dims = input.dims();
        let norm_dims = self.normalized_shape.dims();
        if dims.len() < norm_dims.len() || &dims[dims.len() - norm_dims.len()..] != norm_dims {
            return Err(StanzaError::layer(format!(
                "LayerNorm trailing shape mismatch: expected suffix {}, got input shape {}",
                self.normalized_shape,
                input.shape()
            )));
        }
        if !input.dtype().is_float() {
            return Err(StanzaError::layer(format!(
                "LayerNorm requires floating-point input, got {}",
                input.dtype()
            )));
        }
        if let Some(w) = &self.weight
            && !input.device().same_device(&w.device())
        {
            return Err(StanzaError::device(format!(
                "LayerNorm input device {} does not match parameter device {}",
                input.device(),
                w.device()
            )));
        }

        let norm_elems = self.normalized_shape.checked_elem_count()?;
        let leading_elems: usize = dims[..dims.len() - norm_dims.len()]
            .iter()
            .copied()
            .product();
        let orig_dtype = input.dtype();

        // Compute mean/variance in F32 for F16/BF16 numerical stability.
        let compute_x = if matches!(orig_dtype, DType::F16 | DType::BF16) {
            input.to_dtype(DType::F32)?
        } else {
            input.clone()
        };

        let flat = compute_x
            .contiguous()?
            .reshape([leading_elems, norm_elems])?;
        let mean = flat.mean_keepdim(1)?;
        let centered = flat.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(1)?;
        let denom = var.affine(1.0, self.eps)?.sqrt()?;
        let mut normed = centered.broadcast_div(&denom)?.reshape(Shape::new(dims))?;

        if normed.dtype() != orig_dtype {
            normed = normed.to_dtype(orig_dtype)?;
        }

        if let (Some(w_param), Some(b_param)) = (&self.weight, &self.bias) {
            let (w, b) = match mode {
                ExecutionMode::Eval => (w_param.as_eval_tensor(), b_param.as_eval_tensor()),
                ExecutionMode::Train => (w_param.as_tensor(), b_param.as_tensor()),
            };
            normed = normed.broadcast_mul(&w)?.broadcast_add(&b)?;
        }

        Ok(normed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::ComputeDevice;
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn layer_norm_is_send_and_sync() {
        assert_send_sync::<LayerNorm>();
    }

    #[test]
    fn layer_norm_normalizes_and_backpropagates_and_validates_config() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);

        assert_eq!(
            LayerNorm::new(&store.scope("bad1"), 4, 0.0, true)
                .unwrap_err()
                .code(),
            "E404"
        );
        assert_eq!(
            LayerNorm::new(&store.scope("bad2"), 0, 1e-5, true)
                .unwrap_err()
                .code(),
            "E404"
        );

        let ln = LayerNorm::new(&store.scope("ln"), 4, 1e-5, true).unwrap();
        let x = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 4.0], [2, 4], &dev)
            .unwrap();
        let y = ln.forward(&x, ExecutionMode::Train).unwrap();
        let vals = y.to_vec_f32().unwrap();
        // Row 0: mean=2.5, var=1.25 -> [-1.5, -0.5, 0.5, 1.5] / sqrt(1.25001)
        let inv_std = 1.0f32 / (1.25001f32).sqrt();
        assert!((vals[0] - (-1.5 * inv_std)).abs() < 1e-5);
        assert!((vals[3] - (1.5 * inv_std)).abs() < 1e-5);

        let grads = y.sqr().unwrap().sum_all().unwrap().backward().unwrap();
        assert!(grads.get_by_id(ln.weight().unwrap().tensor_id()).is_some());
        assert!(grads.get_by_id(ln.bias().unwrap().tensor_id()).is_some());
        assert!(!grads.has_non_finite().unwrap());
    }
}
