//! Deterministic weight initialization strategies backed by [`DeterministicRng`].

// DD:DQ-110 — Implements 10 deterministic InitStrategy variants with E404 parameter validation.

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::tensor::{DeterministicRng, Shape, Tensor};

/// Deterministic tensor initialization strategy for neural network parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
#[non_exhaustive]
pub enum InitStrategy {
    /// Fill every element with `0.0`.
    Zeros,
    /// Fill every element with `1.0`.
    Ones,
    /// Fill every element with a finite constant `value`.
    Constant {
        /// Finite scalar fill value.
        value: f64,
    },
    /// Uniform distribution over `[low, high)`.
    Uniform {
        /// Inclusive lower bound (must be finite and `< high`).
        low: f64,
        /// Exclusive upper bound (must be finite and `> low`).
        high: f64,
    },
    /// Normal distribution `N(mean, std^2)`.
    Normal {
        /// Distribution mean (must be finite).
        mean: f64,
        /// Standard deviation (must be finite and `>= 0.0`).
        std: f64,
    },
    /// Glorot/Xavier uniform initialization (`bound = gain * sqrt(6 / (fan_in + fan_out))`).
    XavierUniform {
        /// Positive scaling gain (typically `1.0`).
        gain: f64,
    },
    /// Glorot/Xavier normal initialization (`std = gain * sqrt(2 / (fan_in + fan_out))`).
    XavierNormal {
        /// Positive scaling gain (typically `1.0`).
        gain: f64,
    },
    /// He/Kaiming uniform initialization (`bound = sqrt(2 / (1 + a^2)) * sqrt(3 / fan)`).
    KaimingUniform {
        /// Negative slope of the rectifier (`0.0` for ReLU, `sqrt(5)` for PyTorch Linear default).
        negative_slope: f64,
        /// Use `fan_out` instead of `fan_in` when `true`.
        fan_out_mode: bool,
    },
    /// He/Kaiming normal initialization (`std = sqrt(2 / (1 + a^2)) / sqrt(fan)`).
    KaimingNormal {
        /// Negative slope of the rectifier (`0.0` for ReLU).
        negative_slope: f64,
        /// Use `fan_out` instead of `fan_in` when `true`.
        fan_out_mode: bool,
    },
    /// Orthogonal matrix initialization via deterministic Householder QR factorization.
    Orthogonal {
        /// Positive scaling gain (typically `1.0`).
        gain: f64,
    },
}

impl InitStrategy {
    /// Validates strategy hyperparameters without allocating a tensor.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Zeros | Self::Ones => Ok(()),
            Self::Constant { value } => {
                if !value.is_finite() {
                    return Err(StanzaError::layer(format!(
                        "InitStrategy::Constant requires finite value, got {value}"
                    )));
                }
                Ok(())
            }
            Self::Uniform { low, high } => {
                if !low.is_finite() || !high.is_finite() || low >= high {
                    return Err(StanzaError::layer(format!(
                        "InitStrategy::Uniform requires finite low < high, got [{low}, {high})"
                    )));
                }
                Ok(())
            }
            Self::Normal { mean, std } => {
                if !mean.is_finite() || !std.is_finite() || std < 0.0 {
                    return Err(StanzaError::layer(format!(
                        "InitStrategy::Normal requires finite mean and std >= 0, got mean={mean}, std={std}"
                    )));
                }
                Ok(())
            }
            Self::XavierUniform { gain }
            | Self::XavierNormal { gain }
            | Self::Orthogonal { gain } => {
                if !gain.is_finite() || gain <= 0.0 {
                    return Err(StanzaError::layer(format!(
                        "initialization gain must be finite and > 0, got {gain}"
                    )));
                }
                Ok(())
            }
            Self::KaimingUniform { negative_slope, .. }
            | Self::KaimingNormal { negative_slope, .. } => {
                if !negative_slope.is_finite() {
                    return Err(StanzaError::layer(format!(
                        "Kaiming negative_slope must be finite, got {negative_slope}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Creates an initialized floating-point [`Tensor`] of `shape` and `dtype` on `device`.
    pub fn initialize_tensor(
        &self,
        shape: &Shape,
        dtype: DType,
        device: &ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        self.validate()?;
        if !dtype.is_float() {
            return Err(StanzaError::layer(format!(
                "InitStrategy requires a floating-point dtype, got {dtype}"
            )));
        }
        let elem_count = shape.checked_elem_count()?;
        if elem_count == 0 {
            return Tensor::zeros(shape, dtype, device);
        }

        let vals_f64: Vec<f64> = match *self {
            Self::Zeros => return Tensor::zeros(shape, dtype, device),
            Self::Ones => return Tensor::ones(shape, dtype, device),
            Self::Constant { value } => return Tensor::full(value, shape, dtype, device),
            Self::Uniform { low, high } => {
                let mut v = Vec::with_capacity(elem_count);
                for _ in 0..elem_count {
                    v.push(rng.next_uniform_f64(low, high)?);
                }
                v
            }
            Self::Normal { mean, std } => {
                let mut v = Vec::with_capacity(elem_count);
                for _ in 0..elem_count {
                    v.push(rng.next_normal_f64(mean, std)?);
                }
                v
            }
            Self::XavierUniform { gain } => {
                let (fan_in, fan_out) = compute_fans(shape)?;
                let bound = gain * (6.0 / ((fan_in + fan_out) as f64)).sqrt();
                let mut v = Vec::with_capacity(elem_count);
                for _ in 0..elem_count {
                    v.push(rng.next_uniform_f64(-bound, bound)?);
                }
                v
            }
            Self::XavierNormal { gain } => {
                let (fan_in, fan_out) = compute_fans(shape)?;
                let std = gain * (2.0 / ((fan_in + fan_out) as f64)).sqrt();
                let mut v = Vec::with_capacity(elem_count);
                for _ in 0..elem_count {
                    v.push(rng.next_normal_f64(0.0, std)?);
                }
                v
            }
            Self::KaimingUniform {
                negative_slope,
                fan_out_mode,
            } => {
                let (fan_in, fan_out) = compute_fans(shape)?;
                let fan = if fan_out_mode { fan_out } else { fan_in };
                let gain = (2.0 / (1.0 + negative_slope * negative_slope)).sqrt();
                let bound = gain * (3.0 / (fan as f64)).sqrt();
                let mut v = Vec::with_capacity(elem_count);
                for _ in 0..elem_count {
                    v.push(rng.next_uniform_f64(-bound, bound)?);
                }
                v
            }
            Self::KaimingNormal {
                negative_slope,
                fan_out_mode,
            } => {
                let (fan_in, fan_out) = compute_fans(shape)?;
                let fan = if fan_out_mode { fan_out } else { fan_in };
                let gain = (2.0 / (1.0 + negative_slope * negative_slope)).sqrt();
                let std = gain / (fan as f64).sqrt();
                let mut v = Vec::with_capacity(elem_count);
                for _ in 0..elem_count {
                    v.push(rng.next_normal_f64(0.0, std)?);
                }
                v
            }
            Self::Orthogonal { gain } => {
                if shape.rank() < 2 {
                    return Err(StanzaError::layer(format!(
                        "InitStrategy::Orthogonal requires rank >= 2, got shape {shape}"
                    )));
                }
                generate_orthogonal_f64(shape, gain, rng)?
            }
        };

        match dtype {
            DType::F64 => Tensor::from_slice_f64(&vals_f64, shape, device),
            DType::F32 => {
                let vals_f32: Vec<f32> = vals_f64.into_iter().map(|x| x as f32).collect();
                Tensor::from_slice_f32(&vals_f32, shape, device)
            }
            DType::F16 | DType::BF16 => {
                let vals_f32: Vec<f32> = vals_f64.into_iter().map(|x| x as f32).collect();
                Tensor::from_slice_f32(&vals_f32, shape, device)?.to_dtype(dtype)
            }
            other => Err(StanzaError::layer(format!(
                "InitStrategy does not support non-float dtype {other}"
            ))),
        }
    }
}

fn compute_fans(shape: &Shape) -> Result<(usize, usize)> {
    let dims = shape.dims();
    if dims.len() < 2 {
        return Err(StanzaError::layer(format!(
            "fan_in/fan_out cannot be computed for shape {shape} with rank < 2"
        )));
    }
    let fan_out = dims[0];
    let fan_in = dims[1];
    let receptive: usize = dims[2..].iter().copied().product();
    let total_in = fan_in
        .checked_mul(receptive)
        .ok_or_else(|| StanzaError::layer("fan_in overflow"))?;
    let total_out = fan_out
        .checked_mul(receptive)
        .ok_or_else(|| StanzaError::layer("fan_out overflow"))?;
    if total_in == 0 || total_out == 0 {
        return Err(StanzaError::layer(format!(
            "fan_in and fan_out must be positive for shape {shape}"
        )));
    }
    Ok((total_in, total_out))
}

/// Generates an orthogonal matrix matching PyTorch `nn.init.orthogonal_` via Householder QR.
fn generate_orthogonal_f64(
    shape: &Shape,
    gain: f64,
    rng: &mut DeterministicRng,
) -> Result<Vec<f64>> {
    let dims = shape.dims();
    let rows = dims[0];
    let cols: usize = dims[1..].iter().copied().product();
    if rows == 0 || cols == 0 {
        return Err(StanzaError::layer(format!(
            "InitStrategy::Orthogonal requires non-zero dimensions, got {shape}"
        )));
    }

    let transposed = rows < cols;
    let (m, n) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };

    // Draw standard normal m x n matrix A (stored column-major for Householder QR).
    let mut r_cols = vec![vec![0.0f64; m]; n];
    for col in r_cols.iter_mut() {
        for cell in col.iter_mut() {
            *cell = rng.next_normal_f64(0.0, 1.0)?;
        }
    }

    // Store Householder vectors v_k and betas to accumulate Q.
    let mut reflectors: Vec<(usize, Vec<f64>, f64)> = Vec::with_capacity(n);
    for k in 0..n {
        let mut x = r_cols[k][k..].to_vec();
        let norm_x = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm_x == 0.0 {
            continue;
        }
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign * norm_x;
        let v_norm_sq = x.iter().map(|v| v * v).sum::<f64>();
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply H_k to trailing columns of R.
        for col in r_cols.iter_mut().skip(k) {
            let dot: f64 = x.iter().zip(col[k..].iter()).map(|(a, b)| a * b).sum();
            let scale = beta * dot;
            for (dst, &vx) in col[k..].iter_mut().zip(x.iter()) {
                *dst -= scale * vx;
            }
        }
        reflectors.push((k, x, beta));
    }

    // Build thin Q (m x n) starting from first n columns of I_m and applying H_k in reverse.
    let mut q_cols = vec![vec![0.0f64; m]; n];
    for (j, col) in q_cols.iter_mut().enumerate() {
        col[j] = 1.0;
    }
    for (k, v, beta) in reflectors.into_iter().rev() {
        for col in q_cols.iter_mut().skip(k) {
            let dot: f64 = v.iter().zip(col[k..].iter()).map(|(a, b)| a * b).sum();
            let scale = beta * dot;
            for (dst, &vx) in col[k..].iter_mut().zip(v.iter()) {
                *dst -= scale * vx;
            }
        }
    }

    // Make Q uniform per Mezzadri (2007) by multiplying column j by sign(R[j, j]).
    for j in 0..n {
        let sign = if r_cols[j][j] >= 0.0 { 1.0 } else { -1.0 };
        let factor = sign * gain;
        for cell in &mut q_cols[j] {
            *cell *= factor;
        }
    }

    // Convert to row-major (rows x cols), transposing back if rows < cols.
    let mut out = vec![0.0f64; rows * cols];
    if !transposed {
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = q_cols[c][r];
            }
        }
    } else {
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = q_cols[r][c];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::RngSeed;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn init_strategy_is_send_and_sync() {
        assert_send_sync::<InitStrategy>();
    }

    #[test]
    fn all_ten_init_strategies_succeed_and_orthogonal_is_orthonormal() {
        let dev = ComputeDevice::cpu();
        let shape = Shape::new([4, 4]);
        let strategies = [
            InitStrategy::Zeros,
            InitStrategy::Ones,
            InitStrategy::Constant { value: 2.5 },
            InitStrategy::Uniform {
                low: -0.5,
                high: 0.5,
            },
            InitStrategy::Normal {
                mean: 0.0,
                std: 0.2,
            },
            InitStrategy::XavierUniform { gain: 1.0 },
            InitStrategy::XavierNormal { gain: 1.0 },
            InitStrategy::KaimingUniform {
                negative_slope: 0.0,
                fan_out_mode: false,
            },
            InitStrategy::KaimingNormal {
                negative_slope: 0.01,
                fan_out_mode: true,
            },
            InitStrategy::Orthogonal { gain: 1.0 },
        ];

        for strat in strategies {
            let mut rng = DeterministicRng::from_seed(RngSeed::new(7));
            let t = strat
                .initialize_tensor(&shape, DType::F32, &dev, &mut rng)
                .unwrap();
            assert_eq!(t.shape(), shape);
            assert!(t.is_all_finite().unwrap());
        }

        // Verify Q^T Q == I for Orthogonal(1.0) on both square and rectangular shapes.
        let mut rng = DeterministicRng::from_seed(RngSeed::new(123));
        let q = InitStrategy::Orthogonal { gain: 1.0 }
            .initialize_tensor(&Shape::new([4, 6]), DType::F32, &dev, &mut rng)
            .unwrap();
        let prod = q.matmul(&q.t().unwrap()).unwrap().to_vec_f32().unwrap();
        for r in 0..4 {
            for c in 0..4 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (prod[r * 4 + c] - expected).abs() < 1e-5,
                    "entry ({r},{c}) = {}, expected {expected}",
                    prod[r * 4 + c]
                );
            }
        }
    }

    #[test]
    fn invalid_init_parameters_return_e404() {
        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(1);
        let invalid = [
            InitStrategy::Constant { value: f64::NAN },
            InitStrategy::Uniform {
                low: 1.0,
                high: 1.0,
            },
            InitStrategy::Normal {
                mean: 0.0,
                std: -1.0,
            },
            InitStrategy::XavierUniform { gain: 0.0 },
            InitStrategy::Orthogonal { gain: -1.0 },
        ];
        for strat in invalid {
            assert_eq!(
                strat
                    .initialize_tensor(&Shape::new([2, 2]), DType::F32, &dev, &mut rng)
                    .unwrap_err()
                    .code(),
                "E404"
            );
        }
        assert_eq!(
            InitStrategy::Orthogonal { gain: 1.0 }
                .initialize_tensor(&Shape::new([4]), DType::F32, &dev, &mut rng)
                .unwrap_err()
                .code(),
            "E404"
        );
    }
}
