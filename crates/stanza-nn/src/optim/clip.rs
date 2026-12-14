//! Gradient clipping and micro-batch gradient accumulation utilities.

// DD:DQ-99 — Adopts clean gradient clipping and precision-safe norm aggregation patterns inspired by Burn.
// DD:DQ-113 — Provides GradClip (MaxNorm/MaxValue), clip_gradients, and GradAccumulator.

use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::tensor::{GradStore, Tensor};

/// Strategy for clipping a [`GradStore`] prior to an optimizer step.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum GradClip {
    /// Clips the global Lp norm across all gradients so it does not exceed `max_norm`.
    ///
    /// Low-precision (`F16`/`BF16`) gradients are promoted to `F32` before computing the global norm
    /// to avoid overflow or underflow.
    MaxNorm {
        /// Maximum allowed global gradient norm (must be finite and `>= 0.0`).
        max_norm: f64,
        /// Norm order `p` (`> 0.0` or `f64::INFINITY`). Typically `2.0`.
        norm_type: f64,
    },
    /// Clamps every gradient element independently into `[-max_value, max_value]`.
    MaxValue {
        /// Maximum allowed absolute element value (must be finite and `>= 0.0`).
        max_value: f64,
    },
}

impl GradClip {
    /// Creates an L2 [`GradClip::MaxNorm`] clipping strategy (`norm_type = 2.0`).
    pub const fn max_norm(max_norm: f64) -> Self {
        Self::MaxNorm {
            max_norm,
            norm_type: 2.0,
        }
    }

    /// Creates a [`GradClip::MaxNorm`] clipping strategy with an explicit `norm_type`.
    pub const fn max_norm_p(max_norm: f64, norm_type: f64) -> Self {
        Self::MaxNorm {
            max_norm,
            norm_type,
        }
    }

    /// Creates a [`GradClip::MaxValue`] elementwise clamping strategy.
    pub const fn max_value(max_value: f64) -> Self {
        Self::MaxValue { max_value }
    }

    fn validate(self) -> Result<()> {
        match self {
            Self::MaxNorm {
                max_norm,
                norm_type,
            } => {
                if !max_norm.is_finite() || max_norm < 0.0 {
                    return Err(StanzaError::optimizer(format!(
                        "GradClip::MaxNorm requires finite max_norm >= 0.0, got {max_norm}"
                    )));
                }
                let valid_norm_type =
                    norm_type == f64::INFINITY || (norm_type.is_finite() && norm_type > 0.0);
                if !valid_norm_type {
                    return Err(StanzaError::optimizer(format!(
                        "GradClip::MaxNorm requires norm_type > 0.0 or +inf, got {norm_type}"
                    )));
                }
                Ok(())
            }
            Self::MaxValue { max_value } => {
                if !max_value.is_finite() || max_value < 0.0 {
                    return Err(StanzaError::optimizer(format!(
                        "GradClip::MaxValue requires finite max_value >= 0.0, got {max_value}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Clips all gradients in `grads` in place according to `clip`, returning the pre-clip metric.
///
/// For [`GradClip::MaxNorm`], returns the pre-clip global norm.
/// For [`GradClip::MaxValue`], returns the pre-clip maximum absolute gradient value.
/// Returns [`StanzaError::Optimizer`] (`E405`) without mutating `grads` if parameters are invalid
/// or any gradient contains non-finite values.
pub fn clip_gradients(grads: &mut GradStore, clip: GradClip) -> Result<f64> {
    // DD:DQ-113 — Validates clip parameters and gradient finiteness before applying any mutation.
    clip.validate()?;
    if grads.has_non_finite().map_err(map_opt_err)? {
        return Err(StanzaError::optimizer(
            "cannot clip gradients containing non-finite (NaN/Inf) values",
        ));
    }
    if grads.is_empty() {
        return Ok(0.0);
    }

    match clip {
        GradClip::MaxNorm {
            max_norm,
            norm_type,
        } => {
            let total_norm = compute_global_norm(grads, norm_type)?;
            if !total_norm.is_finite() {
                return Err(StanzaError::optimizer(format!(
                    "computed non-finite global gradient norm: {total_norm}"
                )));
            }
            if total_norm > max_norm {
                let scale = if max_norm == 0.0 {
                    0.0
                } else {
                    max_norm / total_norm
                };
                grads.scale(scale).map_err(map_opt_err)?;
            }
            Ok(total_norm)
        }
        GradClip::MaxValue { max_value } => {
            let mut max_abs = 0.0_f64;
            let mut clamped = Vec::with_capacity(grads.len());
            for (id, grad) in grads.iter() {
                let vals = extract_f64_promoted(grad)?;
                for v in vals {
                    let abs_v = v.abs();
                    if abs_v > max_abs {
                        max_abs = abs_v;
                    }
                }
                let updated = grad
                    .clamp(-max_value, max_value)
                    .map_err(map_opt_err)?
                    .detach();
                clamped.push((id, updated));
            }
            for (id, updated) in clamped {
                grads.insert_by_id(id, updated);
            }
            Ok(max_abs)
        }
    }
}

fn compute_global_norm(grads: &GradStore, norm_type: f64) -> Result<f64> {
    if norm_type == f64::INFINITY {
        let mut max_val = 0.0_f64;
        for (_, grad) in grads.iter() {
            for v in extract_f64_promoted(grad)? {
                let a = v.abs();
                if a > max_val {
                    max_val = a;
                }
            }
        }
        return Ok(max_val);
    }

    let is_l2 = (norm_type - 2.0).abs() < 1e-12;
    let mut acc = 0.0_f64;
    for (_, grad) in grads.iter() {
        for v in extract_f64_promoted(grad)? {
            if is_l2 {
                acc += v * v;
            } else {
                acc += v.abs().powf(norm_type);
            }
        }
    }
    if is_l2 {
        Ok(acc.sqrt())
    } else {
        Ok(acc.powf(1.0 / norm_type))
    }
}

/// Promotes low-precision (`F16`/`BF16`) tensors to `F32` before extracting `f64` values for
/// numerically stable norm computation.
fn extract_f64_promoted(tensor: &Tensor) -> Result<Vec<f64>> {
    let cpu = tensor
        .to_device(&ComputeDevice::cpu())
        .map_err(map_opt_err)?;
    match cpu.dtype() {
        DType::F64 => cpu.to_vec_f64().map_err(map_opt_err),
        DType::F32 => Ok(cpu
            .to_vec_f32()
            .map_err(map_opt_err)?
            .into_iter()
            .map(f64::from)
            .collect()),
        DType::F16 | DType::BF16 => Ok(cpu
            .to_dtype(DType::F32)
            .map_err(map_opt_err)?
            .to_vec_f32()
            .map_err(map_opt_err)?
            .into_iter()
            .map(f64::from)
            .collect()),
        other => Err(StanzaError::optimizer(format!(
            "gradient clipping requires floating-point gradients, got dtype {other}"
        ))),
    }
}

/// Micro-batch gradient accumulator summing gradients across multiple backward passes.
#[derive(Debug, Clone, Default)]
pub struct GradAccumulator {
    accumulated: Option<GradStore>,
    steps: usize,
}

impl GradAccumulator {
    /// Creates an empty gradient accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of micro-batches accumulated since the last [`Self::finish`] or [`Self::clear`].
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Returns `true` when no micro-batches have been accumulated yet.
    pub const fn is_empty(&self) -> bool {
        self.steps == 0
    }

    /// Clears all accumulated gradients and resets the step counter to zero.
    pub fn clear(&mut self) {
        self.accumulated = None;
        self.steps = 0;
    }

    /// Adds a micro-batch [`GradStore`] into the accumulator after validating finiteness.
    pub fn accumulate(&mut self, grads: &GradStore) -> Result<()> {
        // DD:DQ-113 — Rejects non-finite micro-batch gradients before mutating accumulated state.
        if grads.has_non_finite().map_err(map_opt_err)? {
            return Err(StanzaError::optimizer(
                "cannot accumulate gradients containing non-finite (NaN/Inf) values",
            ));
        }
        match &mut self.accumulated {
            Some(store) => {
                store.accumulate(grads).map_err(map_opt_err)?;
            }
            None => {
                let mut fresh = GradStore::new();
                fresh.accumulate(grads).map_err(map_opt_err)?;
                self.accumulated = Some(fresh);
            }
        }
        self.steps += 1;
        Ok(())
    }

    /// Finalizes and drains accumulated gradients, optionally dividing by the accumulated step count.
    ///
    /// Returns [`StanzaError::Optimizer`] (`E405`) if zero micro-batches have been accumulated.
    pub fn finish(&mut self, average: bool) -> Result<GradStore> {
        // DD:DQ-113 — Rejects finishing a zero-step accumulator with E405.
        if self.steps == 0 {
            return Err(StanzaError::optimizer(
                "cannot finish GradAccumulator with zero accumulated micro-batches",
            ));
        }
        let steps = self.steps;
        let mut store = self.accumulated.take().ok_or_else(|| {
            StanzaError::optimizer("GradAccumulator internal state unexpectedly empty")
        })?;
        self.steps = 0;
        if average && steps > 1 {
            store.scale(1.0 / (steps as f64)).map_err(map_opt_err)?;
        }
        Ok(store)
    }
}

fn map_opt_err(err: StanzaError) -> StanzaError {
    StanzaError::optimizer(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn clip_and_accumulator_types_are_send_and_sync() {
        assert_send_sync::<GradClip>();
        assert_send_sync::<GradAccumulator>();
    }

    #[test]
    fn max_norm_and_max_value_clipping_and_f16_promotion_work() {
        let dev = ComputeDevice::cpu();
        let a = Tensor::from_slice_f32(&[3.0, 4.0], [2], &dev).expect("a");
        let id_a = a.id();

        let mut grads = GradStore::new();
        grads.insert_by_id(id_a, a.clone());
        let norm = clip_gradients(&mut grads, GradClip::max_norm(2.5)).expect("clip norm");
        assert!((norm - 5.0).abs() < 1e-5);
        let clipped = grads
            .get_by_id(id_a)
            .expect("clipped")
            .to_vec_f32()
            .expect("vec");
        assert!((clipped[0] - 1.5).abs() < 1e-5);
        assert!((clipped[1] - 2.0).abs() < 1e-5);

        // F16 gradient promotion path
        let f16_g = Tensor::from_slice_f32(&[6.0, 8.0], [2], &dev)
            .expect("g")
            .to_dtype(DType::F16)
            .expect("f16");
        let id_f16 = f16_g.id();
        let mut f16_grads = GradStore::new();
        f16_grads.insert_by_id(id_f16, f16_g);
        let f16_norm = clip_gradients(&mut f16_grads, GradClip::max_norm(5.0)).expect("f16 clip");
        assert!((f16_norm - 10.0).abs() < 1e-2);

        // MaxValue clamping
        let mut v_grads = GradStore::new();
        let b = Tensor::from_slice_f32(&[-4.0, 0.5, 3.0], [3], &dev).expect("b");
        let id_b = b.id();
        v_grads.insert_by_id(id_b, b);
        let max_abs = clip_gradients(&mut v_grads, GradClip::max_value(1.5)).expect("clip val");
        assert!((max_abs - 4.0).abs() < 1e-5);
        let clamped = v_grads
            .get_by_id(id_b)
            .expect("clamped")
            .to_vec_f32()
            .expect("vec");
        assert_eq!(clamped, vec![-1.5, 0.5, 1.5]);

        // Non-finite rejection leaves store intact
        let nan_t = Tensor::from_slice_f32(&[f32::NAN, 1.0], [2], &dev).expect("nan");
        let mut bad = GradStore::new();
        bad.insert_by_id(nan_t.id(), nan_t);
        let err = clip_gradients(&mut bad, GradClip::max_norm(1.0)).expect_err("nan");
        assert_eq!(err.code(), "E405");
    }

    #[test]
    fn grad_accumulator_sums_averages_and_rejects_zero_steps() {
        let dev = ComputeDevice::cpu();
        let mut acc = GradAccumulator::new();
        let empty_err = acc.finish(true).expect_err("zero steps");
        assert_eq!(empty_err.code(), "E405");

        let p = Tensor::from_slice_f32(&[1.0, 2.0], [2], &dev).expect("p");
        let id = p.id();

        let mut g1 = GradStore::new();
        g1.insert_by_id(
            id,
            Tensor::from_slice_f32(&[2.0, 4.0], [2], &dev).expect("g1"),
        );
        let mut g2 = GradStore::new();
        g2.insert_by_id(
            id,
            Tensor::from_slice_f32(&[6.0, 8.0], [2], &dev).expect("g2"),
        );

        acc.accumulate(&g1).expect("acc1");
        acc.accumulate(&g2).expect("acc2");
        assert_eq!(acc.steps(), 2);

        let avg = acc.finish(true).expect("finish");
        assert_eq!(acc.steps(), 0);
        let vals = avg.get_by_id(id).expect("val").to_vec_f32().expect("vec");
        assert_eq!(vals, vec![4.0, 6.0]);
    }
}
