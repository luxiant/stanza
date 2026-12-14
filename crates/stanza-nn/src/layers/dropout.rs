//! Stateless standard dropout and Stanza-specific regularization layers (`LockedDropout`, `WordDropout`).

// DD:DQ-111 — Implements stateless Dropout, LockedDropout, and WordDropout matching upstream dropout.py parity.

use stanza_resf_infra::{Result, StanzaError};

use crate::tensor::{DeterministicRng, ExecutionMode, Shape, Tensor};

fn validate_dropout_prob(p: f64, layer: &str) -> Result<()> {
    if !p.is_finite() || !(0.0..1.0).contains(&p) {
        return Err(StanzaError::layer(format!(
            "{layer} probability must be in [0.0, 1.0), got {p}"
        )));
    }
    Ok(())
}

/// Standard stateless inverted dropout supporting arbitrary tensor ranks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dropout {
    p: f64,
}

impl Dropout {
    /// Creates a [`Dropout`] layer with drop probability `p` in `[0.0, 1.0)`.
    pub fn new(p: f64) -> Result<Self> {
        validate_dropout_prob(p, "Dropout")?;
        Ok(Self { p })
    }

    /// Returns the drop probability `p`.
    pub const fn p(&self) -> f64 {
        self.p
    }

    /// Applies standard inverted dropout (`1 / (1 - p)` scaling during [`ExecutionMode::Train`]).
    pub fn forward(
        &self,
        input: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        if mode.is_eval() || self.p == 0.0 {
            return Ok(input.clone());
        }
        if !input.dtype().is_float() {
            return Err(StanzaError::layer(format!(
                "Dropout requires floating-point input, got {}",
                input.dtype()
            )));
        }
        let rng = rng.ok_or_else(|| {
            StanzaError::layer("Dropout in Train mode with p > 0.0 requires a DeterministicRng")
        })?;

        let keep_prob = 1.0 - self.p;
        let elem_count = input.elem_count();
        let mut mask_vals = Vec::with_capacity(elem_count);
        for _ in 0..elem_count {
            let keep = if rng.bernoulli(keep_prob)? {
                1.0f32
            } else {
                0.0f32
            };
            mask_vals.push(keep);
        }
        let keep_mask = Tensor::from_slice_f32(&mask_vals, input.shape(), &input.device())?
            .to_dtype(input.dtype())?;
        self.apply_mask(input, &keep_mask)
    }

    /// Applies a precomputed binary keep mask (`0` or `1`) with inverted scaling `1 / (1 - p)`.
    pub fn apply_mask(&self, input: &Tensor, keep_mask: &Tensor) -> Result<Tensor> {
        if keep_mask.shape() != input.shape() {
            return Err(StanzaError::layer(format!(
                "Dropout mask shape {} does not match input shape {}",
                keep_mask.shape(),
                input.shape()
            )));
        }
        let scale = 1.0 / (1.0 - self.p);
        let scaled_mask = keep_mask.to_dtype(input.dtype())?.affine(scale, 0.0)?;
        input.mul(&scaled_mask)
    }
}

/// Variational (time-locked) dropout broadcasting a single feature mask across the sequence axis.
///
/// Matches `stanza/models/common/dropout.py::LockedDropout`:
/// - `batch_first` defaults to `true`.
/// - Strictly requires 3-D sequence tensors (`[batch, seq_len, hidden]` or `[seq_len, batch, hidden]`).
/// - Applies inverted scaling `1 / (1 - p)` during training.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LockedDropout {
    p: f64,
    batch_first: bool,
}

impl LockedDropout {
    /// Creates a [`LockedDropout`] with `batch_first = true` (matching upstream default).
    pub fn new(p: f64) -> Result<Self> {
        Self::with_batch_first(p, true)
    }

    /// Creates a [`LockedDropout`] with explicit `batch_first` layout.
    pub fn with_batch_first(p: f64, batch_first: bool) -> Result<Self> {
        validate_dropout_prob(p, "LockedDropout")?;
        Ok(Self { p, batch_first })
    }

    /// Returns the drop probability `p`.
    pub const fn p(&self) -> f64 {
        self.p
    }

    /// Returns `true` when inputs follow `[batch, seq_len, hidden]` layout.
    pub const fn is_batch_first(&self) -> bool {
        self.batch_first
    }

    /// Applies time-locked variational dropout to a 3-D tensor.
    ///
    /// Rejects non-3-D inputs (including 2-D tensors) with [`StanzaError::Layer`] (`E404`).
    pub fn forward(
        &self,
        input: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        // DD:DQ-111 — Enforces 3-D input and inverted scaling matching upstream LockedDropout.
        let dims = input.dims();
        if dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "LockedDropout requires a 3-D input tensor, got shape {}",
                input.shape()
            )));
        }
        if mode.is_eval() || self.p == 0.0 {
            return Ok(input.clone());
        }
        if !input.dtype().is_float() {
            return Err(StanzaError::layer(format!(
                "LockedDropout requires floating-point input, got {}",
                input.dtype()
            )));
        }
        let rng = rng.ok_or_else(|| {
            StanzaError::layer(
                "LockedDropout in Train mode with p > 0.0 requires a DeterministicRng",
            )
        })?;

        let mask_shape = if self.batch_first {
            Shape::new([dims[0], 1, dims[2]])
        } else {
            Shape::new([1, dims[1], dims[2]])
        };
        let keep_prob = 1.0 - self.p;
        let count = mask_shape.checked_elem_count()?;
        let mut mask_vals = Vec::with_capacity(count);
        for _ in 0..count {
            let keep = if rng.bernoulli(keep_prob)? {
                1.0f32
            } else {
                0.0f32
            };
            mask_vals.push(keep);
        }
        let keep_mask = Tensor::from_slice_f32(&mask_vals, mask_shape, &input.device())?
            .to_dtype(input.dtype())?;
        self.apply_mask(input, &keep_mask)
    }

    /// Applies a precomputed time-locked keep mask (`[B, 1, H]` or `[1, B, H]`) with `1 / (1 - p)` scaling.
    pub fn apply_mask(&self, input: &Tensor, keep_mask: &Tensor) -> Result<Tensor> {
        let dims = input.dims();
        if dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "LockedDropout requires a 3-D input tensor, got shape {}",
                input.shape()
            )));
        }
        let expected_mask = if self.batch_first {
            Shape::new([dims[0], 1, dims[2]])
        } else {
            Shape::new([1, dims[1], dims[2]])
        };
        if keep_mask.shape() != expected_mask {
            return Err(StanzaError::layer(format!(
                "LockedDropout mask shape mismatch: expected {expected_mask}, got {}",
                keep_mask.shape()
            )));
        }
        let scale = 1.0 / (1.0 - self.p);
        let scaled = keep_mask.to_dtype(input.dtype())?.affine(scale, 0.0)?;
        input.broadcast_mul(&scaled)
    }
}

/// Token-level embedding dropout zeroing (or replacing) entire feature vectors along the last axis.
///
/// Matches `stanza/models/common/dropout.py::WordDropout`:
/// - Requires input rank >= 2 (rejects 0-D and 1-D with `E404`).
/// - Does **not** apply inverted `1 / (1 - p)` scaling.
/// - Supports optional replacement vectors via [`WordDropout::forward_with_replacement`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WordDropout {
    p: f64,
}

impl WordDropout {
    /// Creates a [`WordDropout`] layer with drop probability `p` in `[0.0, 1.0)`.
    pub fn new(p: f64) -> Result<Self> {
        validate_dropout_prob(p, "WordDropout")?;
        Ok(Self { p })
    }

    /// Returns the drop probability `p`.
    pub const fn p(&self) -> f64 {
        self.p
    }

    /// Applies word dropout, filling dropped token vectors with zeros (no inverted scaling).
    pub fn forward(
        &self,
        input: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        self.forward_with_replacement(input, None, mode, rng)
    }

    /// Applies word dropout, replacing dropped token vectors with `replacement` (or zeros if `None`).
    pub fn forward_with_replacement(
        &self,
        input: &Tensor,
        replacement: Option<&Tensor>,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        // DD:DQ-111 — Drops whole trailing embedding vectors without inverted scaling, matching upstream WordDropout.
        let dims = input.dims();
        if dims.len() < 2 {
            return Err(StanzaError::layer(format!(
                "WordDropout requires input rank >= 2, got shape {}",
                input.shape()
            )));
        }
        if mode.is_eval() || self.p == 0.0 {
            return Ok(input.clone());
        }
        if !input.dtype().is_float() {
            return Err(StanzaError::layer(format!(
                "WordDropout requires floating-point input, got {}",
                input.dtype()
            )));
        }
        let rng = rng.ok_or_else(|| {
            StanzaError::layer("WordDropout in Train mode with p > 0.0 requires a DeterministicRng")
        })?;

        let mut mask_dims = dims;
        if let Some(last) = mask_dims.last_mut() {
            *last = 1;
        }
        let mask_shape = Shape::new(mask_dims);
        let count = mask_shape.checked_elem_count()?;
        let mut drop_vals = Vec::with_capacity(count);
        for _ in 0..count {
            let drop = if rng.bernoulli(self.p)? {
                1.0f32
            } else {
                0.0f32
            };
            drop_vals.push(drop);
        }
        let drop_mask = Tensor::from_slice_f32(&drop_vals, mask_shape, &input.device())?
            .to_dtype(input.dtype())?;
        self.apply_mask(input, &drop_mask, replacement)
    }

    /// Applies a precomputed binary drop mask (`1` = drop, `0` = keep) of shape `[..., 1]`.
    pub fn apply_mask(
        &self,
        input: &Tensor,
        drop_mask: &Tensor,
        replacement: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dims = input.dims();
        if dims.len() < 2 {
            return Err(StanzaError::layer(format!(
                "WordDropout requires input rank >= 2, got shape {}",
                input.shape()
            )));
        }
        let mut expected_dims = dims.clone();
        if let Some(last) = expected_dims.last_mut() {
            *last = 1;
        }
        let expected_shape = Shape::new(expected_dims);
        if drop_mask.shape() != expected_shape {
            return Err(StanzaError::layer(format!(
                "WordDropout mask shape mismatch: expected {expected_shape}, got {}",
                drop_mask.shape()
            )));
        }

        let drop_f = drop_mask.to_dtype(input.dtype())?;
        let keep_f = drop_f.affine(-1.0, 1.0)?;
        let mut out = input.broadcast_mul(&keep_f)?;
        if let Some(rep) = replacement {
            if !rep.device().same_device(&input.device()) {
                return Err(StanzaError::device(format!(
                    "WordDropout replacement device {} does not match input device {}",
                    rep.device(),
                    input.device()
                )));
            }
            let rep_cast = if rep.dtype() == input.dtype() {
                rep.clone()
            } else {
                rep.to_dtype(input.dtype())?
            };
            let rep_term = drop_f.broadcast_mul(&rep_cast)?;
            out = out.broadcast_add(&rep_term)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn dropout_layers_are_send_and_sync() {
        assert_send_sync::<Dropout>();
        assert_send_sync::<LockedDropout>();
        assert_send_sync::<WordDropout>();
    }

    #[test]
    fn dropout_validation_and_eval_passthrough() {
        let dev = ComputeDevice::cpu();
        let x = Tensor::ones([2, 3, 4], DType::F32, &dev).unwrap();

        assert_eq!(Dropout::new(-0.1).unwrap_err().code(), "E404");
        assert_eq!(Dropout::new(1.0).unwrap_err().code(), "E404");
        assert_eq!(LockedDropout::new(f64::NAN).unwrap_err().code(), "E404");
        assert_eq!(WordDropout::new(1.2).unwrap_err().code(), "E404");

        let d = Dropout::new(0.5).unwrap();
        assert_eq!(
            d.forward(&x, ExecutionMode::Eval, None)
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            vec![1.0; 24]
        );
        assert_eq!(
            d.forward(&x, ExecutionMode::Train, None)
                .unwrap_err()
                .code(),
            "E404"
        );
    }

    #[test]
    fn locked_dropout_shares_mask_across_time_and_rejects_2d() {
        let dev = ComputeDevice::cpu();
        let locked = LockedDropout::new(0.5).unwrap();
        assert!(locked.is_batch_first());

        // 2-D input must be rejected with E404.
        let x2d = Tensor::ones([2, 4], DType::F32, &dev).unwrap();
        assert_eq!(
            locked
                .forward(&x2d, ExecutionMode::Eval, None)
                .unwrap_err()
                .code(),
            "E404"
        );

        let x3d = Tensor::ones([2, 5, 8], DType::F32, &dev).unwrap();
        let mut rng = DeterministicRng::from_u64(17);
        let y = locked
            .forward(&x3d, ExecutionMode::Train, Some(&mut rng))
            .unwrap();
        let vals = y.to_vec_f32().unwrap();
        // For each batch b, every timestep t in 0..5 must have identical mask pattern across hidden h.
        for b in 0..2 {
            let t0_start = b * 5 * 8;
            let ref_slice = &vals[t0_start..t0_start + 8];
            for &v in ref_slice {
                assert!(v == 0.0 || (v - 2.0).abs() < 1e-6);
            }
            for t in 1..5 {
                let start = (b * 5 + t) * 8;
                assert_eq!(&vals[start..start + 8], ref_slice);
            }
        }
    }

    #[test]
    fn word_dropout_masks_whole_vectors_without_scaling_and_supports_replacement() {
        let dev = ComputeDevice::cpu();
        let wd = WordDropout::new(0.5).unwrap();

        // 1-D input rejected with E404.
        let x1d = Tensor::ones([4], DType::F32, &dev).unwrap();
        assert_eq!(
            wd.forward(&x1d, ExecutionMode::Eval, None)
                .unwrap_err()
                .code(),
            "E404"
        );

        let x = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 3, 2], &dev).unwrap();
        let drop_mask = Tensor::from_slice_f32(&[0.0, 1.0, 0.0], [1, 3, 1], &dev).unwrap();
        let out = wd.apply_mask(&x, &drop_mask, None).unwrap();
        // Kept tokens remain unscaled ([1, 2], [5, 6]); dropped token becomes [0, 0].
        assert_eq!(
            out.to_vec_f32().unwrap(),
            vec![1.0, 2.0, 0.0, 0.0, 5.0, 6.0]
        );

        let rep = Tensor::from_slice_f32(&[9.0, -9.0], [2], &dev).unwrap();
        let out_rep = wd.apply_mask(&x, &drop_mask, Some(&rep)).unwrap();
        assert_eq!(
            out_rep.to_vec_f32().unwrap(),
            vec![1.0, 2.0, 9.0, -9.0, 5.0, 6.0]
        );
    }
}
