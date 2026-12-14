//! Elementwise neural network activation functions.

// DD:DQ-110 — Provides 7 non-exhaustive Activation variants with E404 validation.

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use crate::tensor::Tensor;

/// Non-linear activation function applied elementwise to tensors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Activation {
    /// Rectified linear unit: `max(0, x)`.
    Relu,
    /// Exact Gaussian Error Linear Unit (`erf`-based, PyTorch default `nn.GELU()`).
    Gelu,
    /// Tanh-approximated GELU (`nn.GELU(approximate='tanh')`).
    GeluApprox,
    /// Hyperbolic tangent.
    Tanh,
    /// Logistic sigmoid `1 / (1 + exp(-x))`.
    Sigmoid,
    /// Sigmoid Linear Unit (Swish): `x * sigmoid(x)`.
    Silu,
    /// Leaky ReLU with configurable `negative_slope` for `x < 0`.
    LeakyRelu {
        /// Finite slope applied to negative inputs (commonly `0.01`).
        negative_slope: f64,
    },
}

impl Activation {
    /// Applies this activation elementwise to `input`.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if !input.dtype().is_float() {
            return Err(StanzaError::layer(format!(
                "Activation requires a floating-point tensor, got {}",
                input.dtype()
            )));
        }
        match *self {
            Self::Relu => input.relu(),
            Self::Gelu => input.gelu_erf(),
            Self::GeluApprox => input.gelu(),
            Self::Tanh => input.tanh(),
            Self::Sigmoid => input.sigmoid(),
            Self::Silu => input.silu(),
            Self::LeakyRelu { negative_slope } => {
                if !negative_slope.is_finite() {
                    return Err(StanzaError::layer(format!(
                        "LeakyRelu negative_slope must be finite, got {negative_slope}"
                    )));
                }
                input.leaky_relu(negative_slope)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::ComputeDevice;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn activation_is_send_and_sync_and_validates_inputs() {
        assert_send_sync::<Activation>();
        let dev = ComputeDevice::cpu();
        let x = Tensor::from_slice_f32(&[-1.0, 0.0, 1.0], [3], &dev).unwrap();
        for act in [
            Activation::Relu,
            Activation::Gelu,
            Activation::GeluApprox,
            Activation::Tanh,
            Activation::Sigmoid,
            Activation::Silu,
            Activation::LeakyRelu {
                negative_slope: 0.1,
            },
        ] {
            let y = act.forward(&x).unwrap();
            assert_eq!(y.dims(), vec![3]);
            assert!(y.is_all_finite().unwrap());
        }

        assert_eq!(
            Activation::LeakyRelu {
                negative_slope: f64::NAN
            }
            .forward(&x)
            .unwrap_err()
            .code(),
            "E404"
        );
    }
}
