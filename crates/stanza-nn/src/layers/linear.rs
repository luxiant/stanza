//! Fully-connected affine projection layer (`Linear`) following PyTorch weight conventions.

// DD:DQ-110 — Implements PyTorch-layout [out_features, in_features] Linear supporting arbitrary leading batch dims.

use stanza_resf_infra::{Result, StanzaError};

use crate::layers::init::InitStrategy;
use crate::params::{Param, ParamScope};
use crate::tensor::{DeterministicRng, ExecutionMode, Shape, Tensor};

/// Fully-connected linear transformation `y = x W^T + b`.
///
/// Stores `weight` of shape `[out_features, in_features]` and optional `bias` of shape
/// `[out_features]` under `scope` keys `"weight"` and `"bias"`.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: Param,
    bias: Option<Param>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    /// Creates a [`Linear`] layer using PyTorch default initialization
    /// (`KaimingUniform(a = sqrt(5))` for `weight` and `Uniform(-1/sqrt(in), 1/sqrt(in))` for `bias`).
    pub fn new(
        scope: &ParamScope,
        in_features: usize,
        out_features: usize,
        bias: bool,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(StanzaError::layer(format!(
                "Linear dimensions must be positive, got in_features={in_features}, out_features={out_features}"
            )));
        }
        let weight_init = InitStrategy::KaimingUniform {
            negative_slope: 5.0f64.sqrt(),
            fan_out_mode: false,
        };
        let bound = 1.0 / (in_features as f64).sqrt();
        let bias_init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        Self::new_with_init(
            scope,
            in_features,
            out_features,
            bias,
            weight_init,
            bias_init,
            rng,
        )
    }

    /// Creates a [`Linear`] layer with explicit weight and bias initialization strategies.
    pub fn new_with_init(
        scope: &ParamScope,
        in_features: usize,
        out_features: usize,
        bias: bool,
        weight_init: InitStrategy,
        bias_init: InitStrategy,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(StanzaError::layer(format!(
                "Linear dimensions must be positive, got in_features={in_features}, out_features={out_features}"
            )));
        }
        let dtype = scope.default_dtype();
        let weight = scope.get_or_init(
            "weight",
            [out_features, in_features],
            dtype,
            true,
            |shape, dt, dev| weight_init.initialize_tensor(shape, dt, dev, rng),
        )?;
        let bias_param = if bias {
            Some(
                scope.get_or_init("bias", [out_features], dtype, true, |shape, dt, dev| {
                    bias_init.initialize_tensor(shape, dt, dev, rng)
                })?,
            )
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_param,
            in_features,
            out_features,
        })
    }

    /// Returns the weight [`Param`] (`[out_features, in_features]`).
    pub fn weight(&self) -> &Param {
        &self.weight
    }

    /// Returns the optional bias [`Param`] (`[out_features]`).
    pub fn bias(&self) -> Option<&Param> {
        self.bias.as_ref()
    }

    /// Returns the input feature dimension.
    pub const fn in_features(&self) -> usize {
        self.in_features
    }

    /// Returns the output feature dimension.
    pub const fn out_features(&self) -> usize {
        self.out_features
    }

    /// Applies the linear projection to an input tensor of shape `[..., in_features]`.
    pub fn forward(&self, input: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let dims = input.dims();
        if dims.is_empty() {
            return Err(StanzaError::layer(
                "Linear forward requires input rank >= 1, got 0-D scalar",
            ));
        }
        let last_dim = dims[dims.len() - 1];
        if last_dim != self.in_features {
            return Err(StanzaError::layer(format!(
                "Linear input feature mismatch: expected {}, got {last_dim}",
                self.in_features
            )));
        }
        if !input.device().same_device(&self.weight.device()) {
            return Err(StanzaError::device(format!(
                "Linear input device {} does not match weight device {}",
                input.device(),
                self.weight.device()
            )));
        }

        let w = match mode {
            ExecutionMode::Eval => self.weight.as_eval_tensor(),
            ExecutionMode::Train => self.weight.as_tensor(),
        };
        let wt = w.t()?;

        let mut out = if dims.len() == 2 {
            input.matmul(&wt)?
        } else if dims.len() == 1 {
            input.unsqueeze(0)?.matmul(&wt)?.squeeze(0)?
        } else {
            let leading: usize = dims[..dims.len() - 1].iter().copied().product();
            let flat = input.contiguous()?.reshape([leading, self.in_features])?;
            let projected = flat.matmul(&wt)?;
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(self.out_features);
            projected.reshape(Shape::new(out_dims))?
        };

        if let Some(bias_param) = &self.bias {
            let b = match mode {
                ExecutionMode::Eval => bias_param.as_eval_tensor(),
                ExecutionMode::Train => bias_param.as_tensor(),
            };
            out = out.broadcast_add(&b)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn linear_is_send_and_sync() {
        assert_send_sync::<Linear>();
    }

    #[test]
    fn linear_supports_2d_and_3d_forward_and_backward() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let scope = store.scope("fc");
        let mut rng = DeterministicRng::from_u64(42);
        let linear = Linear::new(&scope, 3, 2, true, &mut rng).unwrap();

        // Set known weights and bias for exact analytical check.
        linear
            .weight()
            .set(&Tensor::from_slice_f32(&[1.0, 2.0, 3.0, -1.0, 0.5, 2.0], [2, 3], &dev).unwrap())
            .unwrap();
        linear
            .bias()
            .unwrap()
            .set(&Tensor::from_slice_f32(&[0.5, -0.5], [2], &dev).unwrap())
            .unwrap();

        // 3D input: [2, 2, 3] -> [2, 2, 2]
        let x = Tensor::from_slice_f32(
            &[1.0, 0.0, -1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, -1.0, 1.0, 1.0],
            [2, 2, 3],
            &dev,
        )
        .unwrap();
        let y = linear.forward(&x, ExecutionMode::Train).unwrap();
        assert_eq!(y.dims(), vec![2, 2, 2]);
        let y_vals = y.to_vec_f32().unwrap();
        assert!((y_vals[0] - (-1.5)).abs() < 1e-6); // 1 - 3 + 0.5
        assert!((y_vals[1] - (-3.5)).abs() < 1e-6); // -1 - 2 - 0.5

        let loss = y.sum_all().unwrap();
        let grads = loss.backward().unwrap();
        let gw = grads.get_by_id(linear.weight().tensor_id()).unwrap();
        let gb = grads.get_by_id(linear.bias().unwrap().tensor_id()).unwrap();
        assert_eq!(gw.dims(), vec![2, 3]);
        assert_eq!(gb.to_vec_f32().unwrap(), vec![4.0, 4.0]);

        // Mismatched feature dim returns E404.
        let bad = Tensor::zeros([2, 4], DType::F32, &dev).unwrap();
        assert_eq!(
            linear
                .forward(&bad, ExecutionMode::Eval)
                .unwrap_err()
                .code(),
            "E404"
        );
    }
}
