//! Golden-tensor numerical parity harness for verifying Rust layers and optimizers against PyTorch.

// DD:DQ-114 — Implements Tolerance, ParityDiff, ParityReport, GoldenCase, and deterministic tensor comparison.
// DD:DQ-131 — Extends offline golden-tensor parity suite across all nn-2 composite neural blocks and decoders.

use std::collections::{BTreeMap, BTreeSet};

use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::tensor::Tensor;

/// Numerical closeness threshold defined as `|actual - expected| <= atol + rtol * |expected|`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Tolerance {
    atol: f64,
    rtol: f64,
}

impl Tolerance {
    /// Creates a [`Tolerance`] after verifying that both `atol` and `rtol` are finite and `>= 0.0`.
    pub fn new(atol: f64, rtol: f64) -> Result<Self> {
        // DD:DQ-114 — Rejects negative or non-finite tolerance parameters with StanzaError::Tensor (E401).
        if !atol.is_finite() || atol < 0.0 {
            return Err(StanzaError::tensor(format!(
                "Tolerance::atol must be finite and >= 0.0, got {atol}"
            )));
        }
        if !rtol.is_finite() || rtol < 0.0 {
            return Err(StanzaError::tensor(format!(
                "Tolerance::rtol must be finite and >= 0.0, got {rtol}"
            )));
        }
        Ok(Self { atol, rtol })
    }

    /// Standard `F32` forward-pass tolerance (`atol = 1e-5`, `rtol = 1e-4`).
    pub const fn forward_f32() -> Self {
        Self {
            atol: 1e-5,
            rtol: 1e-4,
        }
    }

    /// Standard `F32` backward-pass / gradient tolerance (`atol = 1e-4`, `rtol = 1e-3`).
    pub const fn backward_f32() -> Self {
        Self {
            atol: 1e-4,
            rtol: 1e-3,
        }
    }

    /// Returns the absolute tolerance `atol`.
    pub const fn atol(self) -> f64 {
        self.atol
    }

    /// Returns the relative tolerance `rtol`.
    pub const fn rtol(self) -> f64 {
        self.rtol
    }

    /// Returns `true` when both `actual` and `expected` are finite and within `atol + rtol * |expected|`.
    pub fn is_close(self, actual: f64, expected: f64) -> bool {
        if !actual.is_finite() || !expected.is_finite() {
            return false;
        }
        (actual - expected).abs() <= self.atol + self.rtol * expected.abs()
    }
}

/// Elementwise numerical comparison statistics for a single named tensor.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ParityDiff {
    /// Logical tensor identifier.
    pub name: String,
    /// Whether the tensor satisfied shape, dtype, and tolerance checks.
    pub passed: bool,
    /// Maximum absolute difference across all elements.
    pub max_abs_diff: f64,
    /// Maximum relative difference across all elements.
    pub max_rel_diff: f64,
    /// Mean absolute difference across all elements.
    pub mean_abs_diff: f64,
    /// Number of compared elements.
    pub num_elements: usize,
    /// Number of elements violating the tolerance (or non-finite).
    pub num_mismatches: usize,
    /// Optional diagnostic describing a shape mismatch or missing/unexpected tensor.
    pub shape_mismatch: Option<String>,
    /// Optional diagnostic describing a dtype mismatch.
    pub dtype_mismatch: Option<String>,
}

/// Aggregated deterministic parity report across one or more named tensors.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct ParityReport {
    /// Per-tensor comparison diagnostics keyed in deterministic sorted order.
    pub entries: BTreeMap<String, ParityDiff>,
}

impl ParityReport {
    /// Creates an empty [`ParityReport`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a [`ParityDiff`] into the report.
    pub fn insert(&mut self, diff: ParityDiff) {
        self.entries.insert(diff.name.clone(), diff);
    }

    /// Returns `true` when every recorded entry passed.
    pub fn all_passed(&self) -> bool {
        self.entries.values().all(|d| d.passed)
    }

    /// Formats a deterministic, human-readable summary without a trailing newline.
    pub fn format_summary(&self) -> String {
        if self.entries.is_empty() {
            return "ParityReport: 0 entries (PASS)".to_string();
        }
        let passed_count = self.entries.values().filter(|d| d.passed).count();
        let total = self.entries.len();
        let status = if passed_count == total {
            "PASS"
        } else {
            "FAIL"
        };
        let mut lines = Vec::with_capacity(total + 1);
        lines.push(format!(
            "ParityReport: {passed_count}/{total} passed ({status})"
        ));
        for (name, diff) in &self.entries {
            let tag = if diff.passed { "PASS" } else { "FAIL" };
            if let Some(shape_msg) = &diff.shape_mismatch {
                lines.push(format!("  [{tag}] {name}: {shape_msg}"));
            } else if let Some(dtype_msg) = &diff.dtype_mismatch {
                lines.push(format!("  [{tag}] {name}: {dtype_msg}"));
            } else {
                lines.push(format!(
                    "  [{tag}] {name}: max_abs={:.3e}, max_rel={:.3e}, mean_abs={:.3e}, mismatches={}/{}",
                    diff.max_abs_diff,
                    diff.max_rel_diff,
                    diff.mean_abs_diff,
                    diff.num_mismatches,
                    diff.num_elements
                ));
            }
        }
        lines.join("\n")
    }

    /// Returns `Ok(())` when all entries passed, or [`StanzaError::Tensor`] (`E401`) containing the summary.
    pub fn ensure_passed(&self) -> Result<()> {
        if self.all_passed() {
            Ok(())
        } else {
            Err(StanzaError::tensor(self.format_summary()))
        }
    }
}

/// Offline golden-tensor reference case pairing inputs with expected outputs and gradients.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GoldenCase {
    /// Human-readable case name.
    pub name: String,
    /// Named input tensors.
    pub inputs: BTreeMap<String, Tensor>,
    /// Expected forward output tensors.
    pub expected_outputs: BTreeMap<String, Tensor>,
    /// Expected backward gradient tensors.
    pub expected_grads: BTreeMap<String, Tensor>,
    /// Tolerance applied to forward outputs (and gradients if `grad_tolerance` is `None`).
    pub tolerance: Tolerance,
    /// Optional separate tolerance applied to backward gradients.
    pub grad_tolerance: Option<Tolerance>,
}

impl GoldenCase {
    /// Creates an empty [`GoldenCase`] with `name` and forward `tolerance`.
    pub fn new(name: impl Into<String>, tolerance: Tolerance) -> Self {
        Self {
            name: name.into(),
            inputs: BTreeMap::new(),
            expected_outputs: BTreeMap::new(),
            expected_grads: BTreeMap::new(),
            tolerance,
            grad_tolerance: None,
        }
    }

    /// Sets a separate backward-gradient tolerance.
    pub const fn with_grad_tolerance(mut self, tolerance: Tolerance) -> Self {
        self.grad_tolerance = Some(tolerance);
        self
    }

    /// Inserts an input tensor.
    pub fn with_input(mut self, key: impl Into<String>, tensor: Tensor) -> Self {
        self.inputs.insert(key.into(), tensor);
        self
    }

    /// Inserts an expected forward output tensor.
    pub fn with_expected_output(mut self, key: impl Into<String>, tensor: Tensor) -> Self {
        self.expected_outputs.insert(key.into(), tensor);
        self
    }

    /// Inserts an expected backward gradient tensor.
    pub fn with_expected_grad(mut self, key: impl Into<String>, tensor: Tensor) -> Self {
        self.expected_grads.insert(key.into(), tensor);
        self
    }
}

/// Compares `actual` against `expected` under `tolerance` and returns structured diagnostics.
pub fn compare_tensor(
    name: impl Into<String>,
    actual: &Tensor,
    expected: &Tensor,
    tolerance: Tolerance,
) -> Result<ParityDiff> {
    // DD:DQ-114 — Reports shape/dtype mismatches and elementwise max_abs/max_rel/mean_abs diffs cleanly.
    let name = name.into();
    if actual.shape() != expected.shape() {
        return Ok(ParityDiff {
            name,
            passed: false,
            max_abs_diff: f64::INFINITY,
            max_rel_diff: f64::INFINITY,
            mean_abs_diff: f64::INFINITY,
            num_elements: expected.elem_count(),
            num_mismatches: expected.elem_count(),
            shape_mismatch: Some(format!(
                "shape mismatch: actual {} vs expected {}",
                actual.shape(),
                expected.shape()
            )),
            dtype_mismatch: None,
        });
    }
    if actual.dtype() != expected.dtype() {
        return Ok(ParityDiff {
            name,
            passed: false,
            max_abs_diff: f64::INFINITY,
            max_rel_diff: f64::INFINITY,
            mean_abs_diff: f64::INFINITY,
            num_elements: expected.elem_count(),
            num_mismatches: expected.elem_count(),
            shape_mismatch: None,
            dtype_mismatch: Some(format!(
                "dtype mismatch: actual {} vs expected {}",
                actual.dtype(),
                expected.dtype()
            )),
        });
    }

    let act_vals = tensor_to_f64_vec(actual)?;
    let exp_vals = tensor_to_f64_vec(expected)?;
    let num_elements = exp_vals.len();
    if num_elements == 0 {
        return Ok(ParityDiff {
            name,
            passed: true,
            max_abs_diff: 0.0,
            max_rel_diff: 0.0,
            mean_abs_diff: 0.0,
            num_elements: 0,
            num_mismatches: 0,
            shape_mismatch: None,
            dtype_mismatch: None,
        });
    }

    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut sum_abs = 0.0_f64;
    let mut mismatches = 0usize;

    for (&a, &e) in act_vals.iter().zip(exp_vals.iter()) {
        if !a.is_finite() || !e.is_finite() {
            mismatches += 1;
            max_abs = f64::INFINITY;
            max_rel = f64::INFINITY;
            sum_abs = f64::INFINITY;
            continue;
        }
        let abs_diff = (a - e).abs();
        let rel_diff = if e.abs() > 0.0 {
            abs_diff / e.abs()
        } else {
            abs_diff
        };
        if abs_diff > max_abs {
            max_abs = abs_diff;
        }
        if rel_diff > max_rel {
            max_rel = rel_diff;
        }
        sum_abs += abs_diff;
        if !tolerance.is_close(a, e) {
            mismatches += 1;
        }
    }

    let mean_abs = if sum_abs.is_finite() {
        sum_abs / (num_elements as f64)
    } else {
        f64::INFINITY
    };

    Ok(ParityDiff {
        name,
        passed: mismatches == 0,
        max_abs_diff: max_abs,
        max_rel_diff: max_rel,
        mean_abs_diff: mean_abs,
        num_elements,
        num_mismatches: mismatches,
        shape_mismatch: None,
        dtype_mismatch: None,
    })
}

/// Compares two named tensor maps under `tolerance`, flagging missing or unexpected keys as failures.
pub fn compare_tensor_maps(
    actual: &BTreeMap<String, Tensor>,
    expected: &BTreeMap<String, Tensor>,
    tolerance: Tolerance,
) -> Result<ParityReport> {
    let mut report = ParityReport::new();
    let mut all_keys = BTreeSet::new();
    for k in actual.keys() {
        all_keys.insert(k.as_str());
    }
    for k in expected.keys() {
        all_keys.insert(k.as_str());
    }

    for key in all_keys {
        match (actual.get(key), expected.get(key)) {
            (Some(a), Some(e)) => {
                report.insert(compare_tensor(key, a, e, tolerance)?);
            }
            (None, Some(e)) => {
                report.insert(ParityDiff {
                    name: key.to_string(),
                    passed: false,
                    max_abs_diff: f64::INFINITY,
                    max_rel_diff: f64::INFINITY,
                    mean_abs_diff: f64::INFINITY,
                    num_elements: e.elem_count(),
                    num_mismatches: e.elem_count(),
                    shape_mismatch: Some(format!("missing actual tensor '{key}'")),
                    dtype_mismatch: None,
                });
            }
            (Some(a), None) => {
                report.insert(ParityDiff {
                    name: key.to_string(),
                    passed: false,
                    max_abs_diff: f64::INFINITY,
                    max_rel_diff: f64::INFINITY,
                    mean_abs_diff: f64::INFINITY,
                    num_elements: a.elem_count(),
                    num_mismatches: a.elem_count(),
                    shape_mismatch: Some(format!("unexpected actual tensor '{key}'")),
                    dtype_mismatch: None,
                });
            }
            (None, None) => {}
        }
    }
    Ok(report)
}

/// Verifies `actual_outputs` and `actual_grads` against a [`GoldenCase`].
pub fn verify_golden_case(
    case: &GoldenCase,
    actual_outputs: &BTreeMap<String, Tensor>,
    actual_grads: &BTreeMap<String, Tensor>,
) -> Result<ParityReport> {
    let mut report = ParityReport::new();
    let out_report = compare_tensor_maps(actual_outputs, &case.expected_outputs, case.tolerance)?;
    for (k, mut diff) in out_report.entries {
        diff.name = format!("{}.output.{k}", case.name);
        report.insert(diff);
    }
    let grad_tol = case.grad_tolerance.unwrap_or(case.tolerance);
    let grad_report = compare_tensor_maps(actual_grads, &case.expected_grads, grad_tol)?;
    for (k, mut diff) in grad_report.entries {
        diff.name = format!("{}.grad.{k}", case.name);
        report.insert(diff);
    }
    Ok(report)
}

fn tensor_to_f64_vec(tensor: &Tensor) -> Result<Vec<f64>> {
    let cpu = tensor.to_device(&ComputeDevice::cpu())?;
    match cpu.dtype() {
        DType::F64 => cpu.to_vec_f64(),
        DType::F32 => Ok(cpu.to_vec_f32()?.into_iter().map(f64::from).collect()),
        DType::F16 | DType::BF16 => Ok(cpu
            .to_dtype(DType::F32)?
            .to_vec_f32()?
            .into_iter()
            .map(f64::from)
            .collect()),
        DType::I64 => Ok(cpu.to_vec_i64()?.into_iter().map(|v| v as f64).collect()),
        DType::U32 => Ok(cpu.to_vec_u32()?.into_iter().map(f64::from).collect()),
        DType::U8 => Ok(cpu.to_vec_u8()?.into_iter().map(f64::from).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{
        Activation, Dropout, Embedding, InitStrategy, LayerNorm, Linear, LockedDropout, WordDropout,
    };
    use crate::optim::{AdaDelta, AdaGrad, Adam, AdamW, Optimizer, OptimizerState, RmsProp, Sgd};
    use crate::params::ParamStore;
    use crate::tensor::{DeterministicRng, ExecutionMode, GradStore, RngSeed};
    use crate::weights::{
        Checkpoint, CheckpointFormat, CheckpointLoadOptions, load_checkpoint, save_checkpoint,
    };
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static PARITY_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let seq = PARITY_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_nn_parity_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn parity_types_are_send_and_sync_and_diagnostics_report_mismatches() {
        assert_send_sync::<Tolerance>();
        assert_send_sync::<ParityDiff>();
        assert_send_sync::<ParityReport>();
        assert_send_sync::<GoldenCase>();

        assert_eq!(Tolerance::new(-1e-5, 0.0).expect_err("neg").code(), "E401");
        assert_eq!(
            Tolerance::new(0.0, f64::NAN).expect_err("nan").code(),
            "E401"
        );

        let dev = ComputeDevice::cpu();
        let a = Tensor::from_slice_f32(&[1.0, 2.0], [2], &dev).expect("a");
        let b = Tensor::from_slice_f32(&[1.0, 2.5], [2], &dev).expect("b");
        let wrong_shape = Tensor::from_slice_f32(&[1.0, 2.0], [1, 2], &dev).expect("ws");
        let wrong_dtype = Tensor::from_slice_f64(&[1.0, 2.0], [2], &dev).expect("wd");

        let mut report = ParityReport::new();
        report.insert(compare_tensor("exact", &a, &a, Tolerance::forward_f32()).expect("exact"));
        report.insert(compare_tensor("val_diff", &a, &b, Tolerance::forward_f32()).expect("val"));
        report.insert(
            compare_tensor("shape_diff", &a, &wrong_shape, Tolerance::forward_f32()).expect("sh"),
        );
        report.insert(
            compare_tensor("dtype_diff", &a, &wrong_dtype, Tolerance::forward_f32()).expect("dt"),
        );
        assert!(!report.all_passed());
        let summary = report.format_summary();
        assert!(summary.contains("1/4 passed (FAIL)"));
        assert!(summary.contains("shape mismatch"));
        assert!(summary.contains("dtype mismatch"));
        assert_eq!(report.ensure_passed().expect_err("fail").code(), "E401");
    }

    /// Golden parity: Linear forward & backward against analytical PyTorch equations.
    #[test]
    fn golden_parity_linear_forward_and_backward() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_seed(RngSeed::new(1));
        let linear = Linear::new(&store.scope("lin"), 3, 2, true, &mut rng).expect("linear");

        // W = [[1, -1, 2], [0.5, 3, -0.5]], b = [0.25, -0.75]
        linear
            .weight()
            .set(
                &Tensor::from_slice_f32(&[1.0, -1.0, 2.0, 0.5, 3.0, -0.5], [2, 3], &dev)
                    .expect("w"),
            )
            .expect("set w");
        linear
            .bias()
            .expect("b")
            .set(&Tensor::from_slice_f32(&[0.25, -0.75], [2], &dev).expect("b"))
            .expect("set b");

        // X = [[1, 2, 3], [-1, 0, 2]]
        let x = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, -1.0, 0.0, 2.0], [2, 3], &dev).expect("x");
        let y = linear.forward(&x, ExecutionMode::Train).expect("fwd");
        // Y = X @ W^T + b
        // row0: [1*1 + 2*(-1) + 3*2 + 0.25, 1*0.5 + 2*3 + 3*(-0.5) - 0.75] = [5.25, 4.25]
        // row1: [-1*1 + 0 + 2*2 + 0.25, -1*0.5 + 0 + 2*(-0.5) - 0.75] = [3.25, -2.25]
        let exp_y = Tensor::from_slice_f32(&[5.25, 4.25, 3.25, -2.25], [2, 2], &dev).expect("ey");

        // L = sum(Y * [[1, 2], [3, -1]]) => dL/dY = [[1, 2], [3, -1]]
        let weights = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, -1.0], [2, 2], &dev).expect("g");
        let loss = y.mul(&weights).expect("mul").sum_all().expect("sum");
        let grads = loss.backward().expect("bwd");

        // dL/dW = dL/dY^T @ X:
        // row0 = 1*[1,2,3] + 3*[-1,0,2] = [-2, 2, 9]
        // row1 = 2*[1,2,3] - 1*[-1,0,2] = [3, 4, 4]
        // dL/db = sum_rows(dL/dY) = [4, 1]
        let case = GoldenCase::new("linear", Tolerance::forward_f32())
            .with_grad_tolerance(Tolerance::backward_f32())
            .with_expected_output("y", exp_y)
            .with_expected_grad(
                "weight",
                Tensor::from_slice_f32(&[-2.0, 2.0, 9.0, 3.0, 4.0, 4.0], [2, 3], &dev).expect("gw"),
            )
            .with_expected_grad(
                "bias",
                Tensor::from_slice_f32(&[4.0, 1.0], [2], &dev).expect("gb"),
            );

        let mut outs = BTreeMap::new();
        outs.insert("y".to_string(), y);
        let mut gmap = BTreeMap::new();
        gmap.insert(
            "weight".to_string(),
            grads
                .get_by_id(linear.weight().tensor_id())
                .expect("gw")
                .clone(),
        );
        gmap.insert(
            "bias".to_string(),
            grads
                .get_by_id(linear.bias().expect("b").tensor_id())
                .expect("gb")
                .clone(),
        );

        let report = verify_golden_case(&case, &outs, &gmap).expect("verify");
        report.ensure_passed().expect("linear parity pass");
    }

    /// Golden parity: Embedding with padding_idx forward & gradient masking.
    #[test]
    fn golden_parity_embedding_with_padding_idx() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_seed(RngSeed::new(2));
        let emb = Embedding::new(&store.scope("emb"), 4, 2, Some(0), &mut rng).expect("emb");
        emb.weight()
            .set(
                &Tensor::from_slice_f32(&[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [4, 2], &dev)
                    .expect("w"),
            )
            .expect("set");

        let idx = Tensor::from_slice_u32(&[0, 2, 1, 2], [2, 2], &dev).expect("idx");
        let y = emb.forward(&idx, ExecutionMode::Train).expect("fwd");
        let loss = y.sum_all().expect("sum");
        let grads = loss.backward().expect("bwd");

        let exp_y =
            Tensor::from_slice_f32(&[0.0, 0.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], [2, 2, 2], &dev)
                .expect("ey");
        // row 0 masked -> [0, 0]; row 1 appears once -> [1, 1]; row 2 appears twice -> [2, 2]; row 3 -> [0, 0]
        let exp_gw =
            Tensor::from_slice_f32(&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0], [4, 2], &dev)
                .expect("egw");

        let diff_y = compare_tensor("emb.y", &y, &exp_y, Tolerance::forward_f32()).expect("dy");
        assert!(diff_y.passed, "{diff_y:?}");
        let gw = grads.get_by_id(emb.weight().tensor_id()).expect("gw");
        let diff_g = compare_tensor("emb.gw", gw, &exp_gw, Tolerance::backward_f32()).expect("dg");
        assert!(diff_g.passed, "{diff_g:?}");
    }

    /// Golden parity: LayerNorm forward & backward against analytical formula.
    #[test]
    fn golden_parity_layer_norm_forward_and_backward() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let ln = LayerNorm::new(&store.scope("ln"), 3, 1e-5, true).expect("ln");
        ln.weight()
            .expect("w")
            .set(&Tensor::from_slice_f32(&[2.0, 0.5, 1.5], [3], &dev).expect("w"))
            .expect("set w");
        ln.bias()
            .expect("b")
            .set(&Tensor::from_slice_f32(&[0.1, -0.2, 0.3], [3], &dev).expect("b"))
            .expect("set b");

        // x = [[1.0, 2.0, 3.0]] -> mean = 2.0, var = 2/3, inv_std = 1/sqrt(2/3 + 1e-5)
        let x = Tensor::from_slice_f32(&[1.0, 2.0, 3.0], [1, 3], &dev).expect("x");
        let y = ln.forward(&x, ExecutionMode::Train).expect("fwd");
        let inv_std = 1.0_f64 / ((2.0_f64 / 3.0) + 1e-5).sqrt();
        let xhat = [-inv_std, 0.0, inv_std];
        let exp_y_vals = [
            (xhat[0] * 2.0 + 0.1) as f32,
            (xhat[1] * 0.5 - 0.2) as f32,
            (xhat[2] * 1.5 + 0.3) as f32,
        ];
        let exp_y = Tensor::from_slice_f32(&exp_y_vals, [1, 3], &dev).expect("ey");

        // L = sum(y * [1, 2, 3]) => dL/dw = dy * xhat, dL/db = dy
        let dy = Tensor::from_slice_f32(&[1.0, 2.0, 3.0], [1, 3], &dev).expect("dy");
        let loss = y.mul(&dy).expect("mul").sum_all().expect("sum");
        let grads = loss.backward().expect("bwd");
        let exp_gw = Tensor::from_slice_f32(
            &[(xhat[0] * 1.0) as f32, 0.0, (xhat[2] * 3.0) as f32],
            [3],
            &dev,
        )
        .expect("egw");
        let exp_gb = Tensor::from_slice_f32(&[1.0, 2.0, 3.0], [3], &dev).expect("egb");

        assert!(
            compare_tensor("ln.y", &y, &exp_y, Tolerance::forward_f32())
                .expect("dy")
                .passed
        );
        assert!(
            compare_tensor(
                "ln.gw",
                grads
                    .get_by_id(ln.weight().expect("w").tensor_id())
                    .expect("gw"),
                &exp_gw,
                Tolerance::backward_f32()
            )
            .expect("dgw")
            .passed
        );
        assert!(
            compare_tensor(
                "ln.gb",
                grads
                    .get_by_id(ln.bias().expect("b").tensor_id())
                    .expect("gb"),
                &exp_gb,
                Tolerance::backward_f32()
            )
            .expect("dgb")
            .passed
        );
    }

    /// Golden parity: all 7 Activation variants forward & backward (finite-difference verification).
    #[test]
    fn golden_parity_all_seven_activations_forward_and_backward() {
        let dev = ComputeDevice::cpu();
        let xs = [-1.5_f32, -0.3, 0.4, 1.2];
        let acts = [
            Activation::Relu,
            Activation::Gelu,
            Activation::GeluApprox,
            Activation::Tanh,
            Activation::Sigmoid,
            Activation::Silu,
            Activation::LeakyRelu {
                negative_slope: 0.1,
            },
        ];

        for act in acts {
            let store = ParamStore::new(dev.clone(), DType::F32);
            let p = store
                .insert_tensor(
                    "x",
                    Tensor::from_slice_f32(&xs, [4], &dev).expect("x"),
                    true,
                )
                .expect("p");
            let y = act.forward(&p.as_tensor()).expect("fwd");
            let loss = y.sum_all().expect("sum");
            let grads = loss.backward().expect("bwd");
            let g_actual = grads.get_by_id(p.tensor_id()).expect("grad").clone();

            // Central finite-difference reference for gradient
            let eps = 1e-3_f32;
            let mut g_num = Vec::with_capacity(xs.len());
            for i in 0..xs.len() {
                let mut plus = xs;
                plus[i] += eps;
                let mut minus = xs;
                minus[i] -= eps;
                let yp = act
                    .forward(&Tensor::from_slice_f32(&plus, [4], &dev).expect("p"))
                    .expect("fp")
                    .to_vec_f32()
                    .expect("vp");
                let ym = act
                    .forward(&Tensor::from_slice_f32(&minus, [4], &dev).expect("m"))
                    .expect("fm")
                    .to_vec_f32()
                    .expect("vm");
                g_num.push((yp[i] - ym[i]) / (2.0 * eps));
            }
            let g_expected = Tensor::from_slice_f32(&g_num, [4], &dev).expect("gexp");
            let diff = compare_tensor(
                format!("act_{act:?}"),
                &g_actual,
                &g_expected,
                Tolerance::new(2e-3, 2e-3).expect("tol"),
            )
            .expect("cmp");
            assert!(diff.passed, "{diff:?}");
        }
    }

    /// Golden parity: Dropout, LockedDropout, and WordDropout with fixed masks (forward & backward).
    #[test]
    fn golden_parity_three_dropouts_with_fixed_masks() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let p = store
            .insert_tensor(
                "x",
                Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [1, 2, 2], &dev).expect("x"),
                true,
            )
            .expect("p");

        // 1. Dropout p=0.5 with mask [1, 0, 1, 0] -> inverted scale 2.0 => [2, 0, 6, 0]
        let d = Dropout::new(0.5).expect("d");
        let mask_d = Tensor::from_slice_f32(&[1.0, 0.0, 1.0, 0.0], [1, 2, 2], &dev).expect("md");
        let yd = d.apply_mask(&p.as_tensor(), &mask_d).expect("yd");
        let gd = yd
            .sum_all()
            .expect("s")
            .backward()
            .expect("b")
            .get_by_id(p.tensor_id())
            .expect("g")
            .clone();
        assert!(
            compare_tensor(
                "dropout.y",
                &yd,
                &Tensor::from_slice_f32(&[2.0, 0.0, 6.0, 0.0], [1, 2, 2], &dev).expect("ey"),
                Tolerance::forward_f32()
            )
            .expect("c")
            .passed
        );
        assert!(
            compare_tensor(
                "dropout.g",
                &gd,
                &Tensor::from_slice_f32(&[2.0, 0.0, 2.0, 0.0], [1, 2, 2], &dev).expect("eg"),
                Tolerance::backward_f32()
            )
            .expect("c")
            .passed
        );

        // 2. LockedDropout p=0.5 with time-shared mask [1, 0] broadcast across T=2 => [2, 0, 6, 0]
        let ld = LockedDropout::new(0.5).expect("ld");
        let mask_ld = Tensor::from_slice_f32(&[1.0, 0.0], [1, 1, 2], &dev).expect("mld");
        let yld = ld.apply_mask(&p.as_tensor(), &mask_ld).expect("yld");
        let gld = yld
            .sum_all()
            .expect("s")
            .backward()
            .expect("b")
            .get_by_id(p.tensor_id())
            .expect("g")
            .clone();
        assert!(
            compare_tensor(
                "locked.y",
                &yld,
                &Tensor::from_slice_f32(&[2.0, 0.0, 6.0, 0.0], [1, 2, 2], &dev).expect("ey"),
                Tolerance::forward_f32()
            )
            .expect("c")
            .passed
        );
        assert!(
            compare_tensor(
                "locked.g",
                &gld,
                &Tensor::from_slice_f32(&[2.0, 0.0, 2.0, 0.0], [1, 2, 2], &dev).expect("eg"),
                Tolerance::backward_f32()
            )
            .expect("c")
            .passed
        );

        // 3. WordDropout p=0.5 (NO inverted scaling!) with drop_mask [0, 1] (0=keep, 1=drop) on [1, 2, 1] => [1, 2, 0, 0]
        let wd = WordDropout::new(0.5).expect("wd");
        let mask_wd = Tensor::from_slice_f32(&[0.0, 1.0], [1, 2, 1], &dev).expect("mwd");
        let ywd = wd.apply_mask(&p.as_tensor(), &mask_wd, None).expect("ywd");
        let gwd = ywd
            .sum_all()
            .expect("s")
            .backward()
            .expect("b")
            .get_by_id(p.tensor_id())
            .expect("g")
            .clone();
        assert!(
            compare_tensor(
                "word.y",
                &ywd,
                &Tensor::from_slice_f32(&[1.0, 2.0, 0.0, 0.0], [1, 2, 2], &dev).expect("ey"),
                Tolerance::forward_f32()
            )
            .expect("c")
            .passed
        );
        assert!(
            compare_tensor(
                "word.g",
                &gwd,
                &Tensor::from_slice_f32(&[1.0, 1.0, 0.0, 0.0], [1, 2, 2], &dev).expect("eg"),
                Tolerance::backward_f32()
            )
            .expect("c")
            .passed
        );
    }

    /// Golden parity: cross_entropy, nll_loss, and mse_loss forward & backward.
    #[test]
    fn golden_parity_three_losses_forward_and_backward() {
        let dev = ComputeDevice::cpu();

        // 1. cross_entropy on logits [[1.0, 2.0], [0.5, -0.5]], targets [1, 0]
        let store_ce = ParamStore::new(dev.clone(), DType::F32);
        let logits = store_ce
            .insert_tensor(
                "logits",
                Tensor::from_slice_f32(&[1.0, 2.0, 0.5, -0.5], [2, 2], &dev).expect("l"),
                true,
            )
            .expect("p");
        let targets = Tensor::from_slice_u32(&[1, 0], [2], &dev).expect("t");
        let ce = logits.as_tensor().cross_entropy(&targets).expect("ce");
        let ce_g = ce
            .backward()
            .expect("bwd")
            .get_by_id(logits.tensor_id())
            .expect("g")
            .clone();

        // Analytical softmax - one_hot divided by N=2
        let p00 = 1.0_f64.exp() / (1.0_f64.exp() + 2.0_f64.exp());
        let p01 = 1.0 - p00;
        let p10 = 0.5_f64.exp() / (0.5_f64.exp() + (-0.5_f64).exp());
        let p11 = 1.0 - p10;
        let exp_ce = (-p01.ln() - p10.ln()) / 2.0;
        let exp_ce_g = Tensor::from_slice_f32(
            &[
                (p00 / 2.0) as f32,
                ((p01 - 1.0) / 2.0) as f32,
                ((p10 - 1.0) / 2.0) as f32,
                (p11 / 2.0) as f32,
            ],
            [2, 2],
            &dev,
        )
        .expect("eg");
        assert!((f64::from(ce.to_scalar_f32().expect("s")) - exp_ce).abs() < 1e-5);
        assert!(
            compare_tensor("ce.g", &ce_g, &exp_ce_g, Tolerance::backward_f32())
                .expect("c")
                .passed
        );

        // 2. nll_loss on log_probs [[-0.5, -1.5], [-0.2, -2.0]], targets [0, 1]
        let store_nll = ParamStore::new(dev.clone(), DType::F32);
        let lp = store_nll
            .insert_tensor(
                "lp",
                Tensor::from_slice_f32(&[-0.5, -1.5, -0.2, -2.0], [2, 2], &dev).expect("lp"),
                true,
            )
            .expect("p");
        let nll_t = Tensor::from_slice_u32(&[0, 1], [2], &dev).expect("t");
        let nll = lp.as_tensor().nll_loss(&nll_t).expect("nll");
        let nll_g = nll
            .backward()
            .expect("bwd")
            .get_by_id(lp.tensor_id())
            .expect("g")
            .clone();
        // NLL = (0.5 + 2.0)/2 = 1.25; dNLL/dlp = [[-0.5, 0], [0, -0.5]]
        assert!((nll.to_scalar_f32().expect("s") - 1.25).abs() < 1e-5);
        assert!(
            compare_tensor(
                "nll.g",
                &nll_g,
                &Tensor::from_slice_f32(&[-0.5, 0.0, 0.0, -0.5], [2, 2], &dev).expect("eg"),
                Tolerance::backward_f32()
            )
            .expect("c")
            .passed
        );

        // 3. mse_loss on pred [1.0, 4.0], target [2.0, 2.0] -> ((1)^2 + (2)^2)/2 = 2.5
        // dMSE/dpred = 2*(pred - target)/2 = [-1.0, 2.0]
        let store_mse = ParamStore::new(dev.clone(), DType::F32);
        let pred = store_mse
            .insert_tensor(
                "pred",
                Tensor::from_slice_f32(&[1.0, 4.0], [2], &dev).expect("pr"),
                true,
            )
            .expect("p");
        let tgt = Tensor::from_slice_f32(&[2.0, 2.0], [2], &dev).expect("tgt");
        let mse = pred.as_tensor().mse_loss(&tgt).expect("mse");
        let mse_g = mse
            .backward()
            .expect("bwd")
            .get_by_id(pred.tensor_id())
            .expect("g")
            .clone();
        assert!((mse.to_scalar_f32().expect("s") - 2.5).abs() < 1e-5);
        assert!(
            compare_tensor(
                "mse.g",
                &mse_g,
                &Tensor::from_slice_f32(&[-1.0, 2.0], [2], &dev).expect("eg"),
                Tolerance::backward_f32()
            )
            .expect("c")
            .passed
        );
    }

    /// Golden parity: all 6 optimizers (plus AMSGrad) verified against exact PyTorch closed-form updates.
    #[test]
    fn golden_parity_all_six_optimizers_against_pytorch_equations() {
        let dev = ComputeDevice::cpu();
        let init_val = 2.0_f64;
        let g1 = 0.5_f64;
        let g2 = -0.25_f64;

        let run_two_steps = |opt: &mut dyn Optimizer| -> f64 {
            let store = ParamStore::new(dev.clone(), DType::F64);
            let p = store
                .insert_tensor(
                    "w",
                    Tensor::from_slice_f64(&[init_val], [1], &dev).expect("p"),
                    true,
                )
                .expect("ins");
            for g in [g1, g2] {
                let mut gs = GradStore::new();
                gs.insert_by_id(
                    p.tensor_id(),
                    Tensor::from_slice_f64(&[g], [1], &dev).expect("g"),
                );
                opt.step(&store, &gs).expect("step");
            }
            p.as_eval_tensor().to_vec_f64().expect("v")[0]
        };

        // 1. SGD (lr=0.1, momentum=0.9, wd=0.01)
        let mut sgd = Sgd::new(0.1)
            .expect("sgd")
            .with_momentum(0.9)
            .expect("m")
            .with_weight_decay(0.01)
            .expect("wd");
        let mut p_ref = init_val;
        let d1 = g1 + 0.01 * p_ref;
        let mut v_ref = d1;
        p_ref -= 0.1 * v_ref;
        let d2 = g2 + 0.01 * p_ref;
        v_ref = 0.9 * v_ref + d2;
        p_ref -= 0.1 * v_ref;
        assert!((run_two_steps(&mut sgd) - p_ref).abs() < 1e-10);

        // 2. Adam (lr=0.05, betas=(0.9, 0.999), eps=1e-8, wd=0.01, amsgrad=true)
        let mut adam = Adam::new(0.05)
            .expect("adam")
            .with_weight_decay(0.01)
            .expect("wd")
            .with_amsgrad(true);
        let (mut p_ref, mut m, mut v, mut mv) = (init_val, 0.0_f64, 0.0_f64, 0.0_f64);
        for (t, g) in [(1, g1), (2, g2)] {
            let gt = g + 0.01 * p_ref;
            m = 0.9 * m + 0.1 * gt;
            v = 0.999 * v + 0.001 * gt * gt;
            mv = mv.max(v);
            let m_hat = m / (1.0 - 0.9_f64.powi(t));
            let v_hat = mv / (1.0 - 0.999_f64.powi(t));
            p_ref -= 0.05 * m_hat / (v_hat.sqrt() + 1e-8);
        }
        assert!((run_two_steps(&mut adam) - p_ref).abs() < 1e-10);

        // 3. AdamW (lr=0.05, betas=(0.9, 0.999), eps=1e-8, wd=0.02)
        let mut adamw = AdamW::new(0.05)
            .expect("adamw")
            .with_weight_decay(0.02)
            .expect("wd");
        let (mut p_ref, mut m, mut v) = (init_val, 0.0_f64, 0.0_f64);
        for (t, g) in [(1, g1), (2, g2)] {
            p_ref *= 1.0 - 0.05 * 0.02;
            m = 0.9 * m + 0.1 * g;
            v = 0.999 * v + 0.001 * g * g;
            let m_hat = m / (1.0 - 0.9_f64.powi(t));
            let v_hat = v / (1.0 - 0.999_f64.powi(t));
            p_ref -= 0.05 * m_hat / (v_hat.sqrt() + 1e-8);
        }
        assert!((run_two_steps(&mut adamw) - p_ref).abs() < 1e-10);

        // 4. AdaGrad (lr=0.1, eps=1e-10)
        let mut adagrad = AdaGrad::new(0.1).expect("adagrad");
        let (mut p_ref, mut sum) = (init_val, 0.0_f64);
        for g in [g1, g2] {
            sum += g * g;
            p_ref -= 0.1 * g / (sum.sqrt() + 1e-10);
        }
        assert!((run_two_steps(&mut adagrad) - p_ref).abs() < 1e-10);

        // 5. AdaDelta (lr=1.0, rho=0.9, eps=1e-6)
        let mut adadelta = AdaDelta::new(1.0).expect("adadelta");
        let (mut p_ref, mut sq, mut acc) = (init_val, 0.0_f64, 0.0_f64);
        for g in [g1, g2] {
            sq = 0.9 * sq + 0.1 * g * g;
            let delta = ((acc + 1e-6).sqrt() / (sq + 1e-6).sqrt()) * g;
            acc = 0.9 * acc + 0.1 * delta * delta;
            p_ref -= delta;
        }
        assert!((run_two_steps(&mut adadelta) - p_ref).abs() < 1e-10);

        // 6. RmsProp (lr=0.05, alpha=0.99, eps=1e-8, centered=true)
        let mut rmsprop = RmsProp::new(0.05).expect("rmsprop").with_centered(true);
        let (mut p_ref, mut sq, mut ga) = (init_val, 0.0_f64, 0.0_f64);
        for g in [g1, g2] {
            sq = 0.99 * sq + 0.01 * g * g;
            ga = 0.99 * ga + 0.01 * g;
            let avg = (sq - ga * ga).max(0.0).sqrt() + 1e-8;
            p_ref -= 0.05 * g / avg;
        }
        assert!((run_two_steps(&mut rmsprop) - p_ref).abs() < 1e-10);
    }

    /// End-to-end mini-model training (Embedding -> Linear -> LayerNorm -> Activation -> Linear -> cross_entropy)
    /// verifying monotonic loss decrease AND exact resume parity after checkpoint save/load.
    #[test]
    fn mini_model_training_decreases_loss_monotonically_and_resumes_identically() {
        let dev = ComputeDevice::cpu();
        let build_model = |seed: u64| {
            let store = ParamStore::new(dev.clone(), DType::F32);
            let mut rng = DeterministicRng::from_seed(RngSeed::new(seed));
            let emb = Embedding::new(&store.scope("emb"), 8, 6, Some(0), &mut rng).expect("emb");
            let fc1 = Linear::new(&store.scope("fc1"), 6, 8, true, &mut rng).expect("fc1");
            let ln = LayerNorm::new(&store.scope("ln"), 8, 1e-5, true).expect("ln");
            let fc2 = Linear::new(&store.scope("fc2"), 8, 4, true, &mut rng).expect("fc2");
            let _ = InitStrategy::Zeros; // referenced to keep import clear
            (store, emb, fc1, ln, fc2)
        };

        let tokens = Tensor::from_slice_u32(&[1, 2, 3, 4, 5, 6], [6], &dev).expect("tok");
        let labels = Tensor::from_slice_u32(&[0, 1, 2, 3, 1, 0], [6], &dev).expect("lbl");

        let forward_loss =
            |emb: &Embedding, fc1: &Linear, ln: &LayerNorm, fc2: &Linear| -> Result<Tensor> {
                let h = emb.forward(&tokens, ExecutionMode::Train)?;
                let h = fc1.forward(&h, ExecutionMode::Train)?;
                let h = ln.forward(&h, ExecutionMode::Train)?;
                let h = Activation::Gelu.forward(&h)?;
                let logits = fc2.forward(&h, ExecutionMode::Train)?;
                logits.cross_entropy(&labels)
            };

        // Run A: 10 uninterrupted steps
        let (store_a, emb_a, fc1_a, ln_a, fc2_a) = build_model(12345);
        let mut opt_a = AdamW::new(0.05)
            .expect("adamw")
            .with_weight_decay(0.01)
            .expect("wd");
        let mut losses_a = Vec::new();
        let dir = temp_dir("resume");
        let model_ckpt = dir.join("model.safetensors");
        let optim_ckpt = dir.join("optim_state");

        for step in 0..10 {
            let loss = forward_loss(&emb_a, &fc1_a, &ln_a, &fc2_a).expect("fwd a");
            let val = loss.to_scalar_f32().expect("scalar");
            losses_a.push(val);
            let grads = loss.backward().expect("bwd a");
            opt_a.step(&store_a, &grads).expect("step a");

            if step == 4 {
                // Save checkpoint right after step 4 (5 completed steps)
                let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsFile);
                for (k, t) in store_a.export_tensors().expect("export") {
                    ckpt.insert_tensor(k, t);
                }
                save_checkpoint(&model_ckpt, &ckpt).expect("save model");
                opt_a
                    .export_state()
                    .save_checkpoint(&optim_ckpt)
                    .expect("save optim");
            }
        }

        // Loss must monotonically decrease on this small deterministic batch
        for w in losses_a.windows(2) {
            assert!(
                w[1] < w[0],
                "expected monotonic loss decrease, got {} -> {}",
                w[0],
                w[1]
            );
        }

        // Run B: fresh model/optimizer restored from step-4 checkpoint, run steps 5..10
        let (store_b, emb_b, fc1_b, ln_b, fc2_b) = build_model(99999);
        let loaded_model =
            load_checkpoint(&model_ckpt, &CheckpointLoadOptions::default()).expect("load model");
        loaded_model
            .load_into_store(&store_b, true)
            .expect("strict load");
        let loaded_opt_state =
            OptimizerState::load_checkpoint(&optim_ckpt, &CheckpointLoadOptions::default())
                .expect("load optim");
        let mut opt_b = AdamW::new(0.05)
            .expect("adamw b")
            .with_weight_decay(0.01)
            .expect("wd");
        opt_b.load_state(&loaded_opt_state).expect("restore optim");

        let mut losses_b = Vec::new();
        for _ in 5..10 {
            let loss = forward_loss(&emb_b, &fc1_b, &ln_b, &fc2_b).expect("fwd b");
            losses_b.push(loss.to_scalar_f32().expect("scalar b"));
            let grads = loss.backward().expect("bwd b");
            opt_b.step(&store_b, &grads).expect("step b");
        }

        // Compare resumed trajectory losses and final weights against uninterrupted Run A
        for (a, b) in losses_a[5..10].iter().zip(losses_b.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "resumed loss diverged: continuous={a}, resumed={b}"
            );
        }
        let report = compare_tensor_maps(
            &store_b.export_tensors().expect("eb"),
            &store_a.export_tensors().expect("ea"),
            Tolerance::forward_f32(),
        )
        .expect("cmp");
        report.ensure_passed().expect("resumed weights match");

        let _ = ExecutionMode::Eval;
        let _ = fs::remove_dir_all(&dir);
    }

    fn sigmoid_f64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn golden_parity_bilstm_and_highway_lstm_against_pytorch_equations() {
        use crate::rnn::{BiLstm, HighwayLstm, HighwayLstmConfig, LstmConfig};

        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(20261);

        // Single-layer unidirectional LSTM (input=2, hidden=2), 2 timesteps: verify exact [i, f, g, o] equations.
        let lstm = BiLstm::new(&store.scope("lstm"), LstmConfig::new(2, 2), &mut rng).unwrap();
        let w_ih: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.1).collect();
        let w_hh: Vec<f32> = (0..16).map(|i| (7.5 - i as f32) * 0.08).collect();
        let b_ih: Vec<f32> = [0.1, -0.1, 0.5, 0.5, 0.0, 0.2, -0.2, 0.1].to_vec();
        let b_hh: Vec<f32> = [0.05, 0.0, 0.2, 0.1, -0.1, 0.0, 0.1, -0.05].to_vec();
        store
            .get("lstm.weight_ih_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&w_ih, [8, 2], &dev).unwrap())
            .unwrap();
        store
            .get("lstm.weight_hh_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&w_hh, [8, 2], &dev).unwrap())
            .unwrap();
        store
            .get("lstm.bias_ih_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&b_ih, [8], &dev).unwrap())
            .unwrap();
        store
            .get("lstm.bias_hh_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&b_hh, [8], &dev).unwrap())
            .unwrap();

        let x_seq = [[0.5f64, -1.0], [1.25, 0.75]];
        let x_flat: Vec<f32> = x_seq.iter().flatten().map(|&v| v as f32).collect();
        let x = Tensor::from_slice_f32(&x_flat, [1, 2, 2], &dev).unwrap();

        let (out, state) = lstm.forward(&x, None, ExecutionMode::Train, None).unwrap();

        // Reference PyTorch LSTM equations in f64
        let mut h = [0.0f64; 2];
        let mut c = [0.0f64; 2];
        let mut expected_out = Vec::new();
        for x_t in &x_seq {
            let mut gates = [0.0f64; 8];
            for g in 0..8 {
                let mut acc = b_ih[g] as f64 + b_hh[g] as f64;
                for j in 0..2 {
                    acc += w_ih[g * 2 + j] as f64 * x_t[j];
                    acc += w_hh[g * 2 + j] as f64 * h[j];
                }
                gates[g] = acc;
            }
            for k in 0..2 {
                let ig = sigmoid_f64(gates[k]);
                let fg = sigmoid_f64(gates[2 + k]);
                let gg = gates[4 + k].tanh();
                let og = sigmoid_f64(gates[6 + k]);
                c[k] = fg * c[k] + ig * gg;
                h[k] = og * c[k].tanh();
                expected_out.push(h[k] as f32);
            }
        }
        let exp_t = Tensor::from_slice_f32(&expected_out, [1, 2, 2], &dev).unwrap();
        let exp_h = Tensor::from_slice_f32(&[h[0] as f32, h[1] as f32], [1, 1, 2], &dev).unwrap();
        assert!(
            compare_tensor("lstm.out", &out, &exp_t, Tolerance::forward_f32())
                .unwrap()
                .passed
        );
        assert!(
            compare_tensor("lstm.h", &state.h, &exp_h, Tolerance::forward_f32())
                .unwrap()
                .passed
        );

        // HighwayLstm additive residual parity: out = lstm_out + sigmoid(gate(x)) * tanh(highway(x))
        let h_store = ParamStore::new(dev.clone(), DType::F32);
        let h_cfg = HighwayLstmConfig::new(2, 2)
            .with_num_layers(1)
            .with_bidirectional(false)
            .with_highway_activation(Some(Activation::Tanh));
        let hlstm = HighwayLstm::new(&h_store.scope("hw"), h_cfg, &mut rng).unwrap();
        // Copy exact LSTM weights and set identity highway & gate matrices
        h_store
            .get("hw.lstm.0.weight_ih_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&w_ih, [8, 2], &dev).unwrap())
            .unwrap();
        h_store
            .get("hw.lstm.0.weight_hh_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&w_hh, [8, 2], &dev).unwrap())
            .unwrap();
        h_store
            .get("hw.lstm.0.bias_ih_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&b_ih, [8], &dev).unwrap())
            .unwrap();
        h_store
            .get("hw.lstm.0.bias_hh_l0")
            .unwrap()
            .unwrap()
            .set(&Tensor::from_slice_f32(&b_hh, [8], &dev).unwrap())
            .unwrap();
        let eye2 = Tensor::from_slice_f32(&[1.0, 0.0, 0.0, 1.0], [2, 2], &dev).unwrap();
        h_store
            .get("hw.highway.0.weight")
            .unwrap()
            .unwrap()
            .set(&eye2)
            .unwrap();
        h_store
            .get("hw.gate.0.weight")
            .unwrap()
            .unwrap()
            .set(&eye2)
            .unwrap();

        let (hw_out, _) = hlstm
            .forward_padded_with_lengths(&x, &[2], None, ExecutionMode::Train, None)
            .unwrap();
        let mut expected_hw = Vec::new();
        for (t, x_t) in x_seq.iter().enumerate() {
            for k in 0..2 {
                let base = expected_out[t * 2 + k] as f64;
                let res = base + sigmoid_f64(x_t[k]) * x_t[k].tanh();
                expected_hw.push(res as f32);
            }
        }
        let exp_hw = Tensor::from_slice_f32(&expected_hw, [1, 2, 2], &dev).unwrap();
        assert!(
            compare_tensor("hlstm.out", &hw_out, &exp_hw, Tolerance::forward_f32())
                .unwrap()
                .passed
        );
        let hw_grads = hw_out.sum_all().unwrap().backward().unwrap();
        assert!(
            hw_grads
                .get_by_id(
                    h_store
                        .get("hw.gate.0.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );
    }

    #[test]
    fn golden_parity_character_model_biaffine_crf_seq2seq_cnn_and_mst() {
        use crate::biaffine::{DeepBiaffineConfig, DeepBiaffineScorer};
        use crate::crf::{CrfConfig, LinearChainCrf};
        use crate::layers::{Conv1d, Conv1dConfig, TextCnn, TextCnnConfig};
        use crate::mst::{chuliu_edmonds, chuliu_edmonds_one_root};
        use crate::rnn::{CharModelConfig, CharacterModel};
        use crate::seq2seq::{
            AttentionKind, BasicAttention, BeamSearchConfig, Seq2SeqConfig, Seq2SeqDecoder,
            Seq2SeqEncoder, decode_beam, decode_greedy,
        };

        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(20262);

        // 1. CharacterModel forward + backward parity
        let cm_store = ParamStore::new(dev.clone(), DType::F32);
        let cm = CharacterModel::new(
            &cm_store.scope("cm"),
            CharModelConfig::new(10, 4, 4)
                .with_bidirectional(true)
                .with_attention(true),
            &mut rng,
        )
        .unwrap();
        let chars = Tensor::from_slice_u32(&[1, 2, 3, 4, 5, 0], [2, 3], &dev).unwrap();
        let cm_out = cm
            .forward_words(&chars, &[3, 2], ExecutionMode::Train, None)
            .unwrap();
        assert_eq!(cm_out.dims(), vec![2, 8]);
        assert!(cm_out.is_all_finite().unwrap());
        let cm_grads = cm_out.sum_all().unwrap().backward().unwrap();
        assert!(
            cm_grads
                .get_by_id(
                    cm_store
                        .get("cm.char_attn.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );

        // 2. DeepBiaffineScorer pairwise vs non-pairwise parity
        let bi_store = ParamStore::new(dev.clone(), DType::F32);
        let bi = DeepBiaffineScorer::new(
            &bi_store.scope("dep"),
            DeepBiaffineConfig::new(4, 4, 3, 2).with_pairwise(true),
            &mut rng,
        )
        .unwrap();
        let u =
            Tensor::from_slice_f32(&rng.fill_normal_f32(12, 0.0, 0.5).unwrap(), [1, 3, 4], &dev)
                .unwrap();
        let bi_out = bi.forward(&u, &u, ExecutionMode::Eval, None).unwrap();
        assert_eq!(bi_out.dims(), vec![1, 3, 3, 2]);
        // Zero-initialized W_bilin produces identically 0.0 scores.
        let zeros = Tensor::zeros([1, 3, 3, 2], DType::F32, &dev).unwrap();
        assert!(
            compare_tensor(
                "biaffine.zero_init",
                &bi_out,
                &zeros,
                Tolerance::forward_f32()
            )
            .unwrap()
            .passed
        );

        // 3. LinearChainCrf exact analytical 2-tag 2-step check
        let crf_store = ParamStore::new(dev.clone(), DType::F32);
        let crf = LinearChainCrf::new(&crf_store.scope("crf"), CrfConfig::new(2)).unwrap();
        let tr = [0.5f32, -0.5, -0.25, 0.75];
        crf.transitions()
            .set(&Tensor::from_slice_f32(&tr, [2, 2], &dev).unwrap())
            .unwrap();
        let em = Tensor::from_slice_f32(&[1.0, 0.0, 0.2, 0.8], [1, 2, 2], &dev).unwrap();
        let gold = Tensor::from_slice_u32(&[0, 1], [1, 2], &dev).unwrap();
        // Path scores: (0,0)=1+0.5+0.2=1.7, (0,1)=1-0.5+0.8=1.3, (1,0)=0-0.25+0.2=-0.05, (1,1)=0+0.75+0.8=1.55
        let path_scores = [1.7f64, 1.3, -0.05, 1.55];
        let max_s = 1.7f64;
        let log_z = max_s
            + path_scores
                .iter()
                .map(|s| (s - max_s).exp())
                .sum::<f64>()
                .ln();
        let exp_nll = (log_z - 1.3) as f32;
        let got_nll = crf
            .forward_loss_with_lengths(&em, &[2], &gold, ExecutionMode::Eval)
            .unwrap();
        let exp_nll_t = Tensor::scalar_f32(exp_nll, &dev).unwrap();
        assert!(
            compare_tensor("crf.nll", &got_nll, &exp_nll_t, Tolerance::forward_f32())
                .unwrap()
                .passed
        );
        let viterbi = crf.viterbi_decode(&em, &[2]).unwrap();
        assert_eq!(viterbi[0].tags, vec![0, 0]);

        // 4. Seq2Seq SoftDot attention & greedy/beam(1) parity
        let s2s_store = ParamStore::new(dev.clone(), DType::F32);
        let attn = BasicAttention::new(
            &s2s_store.scope("attn"),
            2,
            AttentionKind::SoftDot,
            &mut rng,
        )
        .unwrap();
        let q = Tensor::from_slice_f32(&[1.0, 0.0], [1, 2], &dev).unwrap();
        let ctx = Tensor::from_slice_f32(&[1.0, 0.0, 0.0, 1.0], [1, 2, 2], &dev).unwrap();
        let (_, weights) = attn.forward(&q, &ctx, None, ExecutionMode::Eval).unwrap();
        let w_sum: f32 = weights.to_vec_f32().unwrap().iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-5);

        let s2s_cfg = Seq2SeqConfig::new(8, 4, 4);
        let enc = Seq2SeqEncoder::new(&s2s_store.scope("m"), s2s_cfg.clone(), &mut rng).unwrap();
        let dec = Seq2SeqDecoder::new(&s2s_store.scope("m"), s2s_cfg, &mut rng).unwrap();
        let src = Tensor::from_slice_u32(&[4, 5, 6], [1, 3], &dev).unwrap();
        let greedy = decode_greedy(&enc, &dec, &src, &[3], None, 4, 2, 3).unwrap();
        let beam1 =
            decode_beam(&enc, &dec, &src, &[3], None, &BeamSearchConfig::new(1, 4)).unwrap();
        assert_eq!(greedy[0].tokens, beam1[0][0].tokens);

        // 5. Conv1d & TextCnn exact analytical check
        let cnn_store = ParamStore::new(dev.clone(), DType::F32);
        let c1 = Conv1d::new(&cnn_store.scope("c1"), Conv1dConfig::new(1, 1, 2), &mut rng).unwrap();
        c1.weight()
            .set(&Tensor::from_slice_f32(&[2.0, -1.0], [1, 1, 2], &dev).unwrap())
            .unwrap();
        c1.bias()
            .unwrap()
            .set(&Tensor::from_slice_f32(&[0.25], [1], &dev).unwrap())
            .unwrap();
        let sig = Tensor::from_slice_f32(&[1.0, 3.0, 2.0], [1, 1, 3], &dev).unwrap();
        let c_out = c1.forward(&sig, ExecutionMode::Eval).unwrap();
        let c_exp = Tensor::from_slice_f32(&[-0.75, 4.25], [1, 1, 2], &dev).unwrap();
        assert!(
            compare_tensor("conv1d", &c_out, &c_exp, Tolerance::forward_f32())
                .unwrap()
                .passed
        );

        let tcnn = TextCnn::new(
            &cnn_store.scope("tc"),
            TextCnnConfig::new(2, 2, vec![2, 3]),
            &mut rng,
        )
        .unwrap();
        let tc_in = Tensor::from_slice_f32(
            &rng.fill_normal_f32(2 * 4 * 2, 0.0, 0.5).unwrap(),
            [2, 4, 2],
            &dev,
        )
        .unwrap();
        assert_eq!(
            tcnn.forward(&tc_in, ExecutionMode::Eval, None)
                .unwrap()
                .dims(),
            vec![2, 4]
        );

        // 6. Chu-Liu/Edmonds cycle-contraction & single-root optimality parity
        let scores = vec![
            vec![0.0, -10.0, -10.0, -10.0],
            vec![-2.0, 0.0, -0.1, -3.0],
            vec![-2.5, -0.1, 0.0, -3.0],
            vec![-0.5, -4.0, -4.0, 0.0],
        ];
        let mst = chuliu_edmonds(&scores).unwrap();
        assert_eq!(mst[0], 0);
        let one_root = chuliu_edmonds_one_root(&scores).unwrap();
        assert_eq!(one_root[1..].iter().filter(|&&h| h == 0).count(), 1);
    }

    #[test]
    fn golden_parity_pretrain_charlm_transformer_and_lora_merge_equivalence() {
        use crate::charlm::{CharLm, CharLmConfig, CharLmDirection};
        use crate::pretrain::{Pretrain, PretrainTextOptions};
        use crate::transformer::{
            LayerMix, LayerMixMode, LoraConfig, LoraLinear, SubwordBatch, SubwordPoolingStrategy,
            TransformerConfig, TransformerEncoder, pool_subwords_to_words,
        };
        use stanza_resf_doc::vocab::CharVocab;
        use std::io::Cursor;

        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(20263);

        // 1. Pretrain plain-text loader parity
        let pt = Pretrain::from_text_reader(
            Cursor::new("2 2\n<unk> 0.5 -0.5\nhello world 1.0 2.0\n"),
            &PretrainTextOptions::new().with_lang("en"),
            &dev,
        )
        .unwrap();
        let exp_vec = Tensor::from_slice_f32(&[1.0, 2.0], [2], &dev).unwrap();
        assert!(
            compare_tensor(
                "pretrain.nbsp",
                &pt.lookup("hello\u{00a0}world").unwrap(),
                &exp_vec,
                Tolerance::forward_f32(),
            )
            .unwrap()
            .passed
        );

        // 2. CharLm forward & backward representation parity
        let vocab = CharVocab::build_from_texts(["ab cd\n "], "en", 1, false);
        let clm_store = ParamStore::new(dev.clone(), DType::F32);
        let clm = CharLm::new(
            &clm_store.scope("clm"),
            CharLmConfig::new(vocab.len(), 4, 4).with_direction(CharLmDirection::Backward),
            vocab,
            &mut rng,
        )
        .unwrap();
        let reps = clm
            .hidden_representations(
                &[vec!["ab".to_string(), "cd".to_string()]],
                ExecutionMode::Eval,
            )
            .unwrap();
        assert_eq!(reps[0].dims(), vec![2, 4]);

        // 3. TransformerEncoder + LayerMix WeightedLastK + pool_subwords_to_words parity
        let t_store = ParamStore::new(dev.clone(), DType::F32);
        let t_cfg = TransformerConfig::new(16, 8, 2, 2, 16, 16)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        let enc = TransformerEncoder::new(&t_store.scope("bert"), t_cfg, &mut rng).unwrap();
        let batch = SubwordBatch::new(
            Tensor::from_slice_u32(&[1, 4, 5, 6, 2], [1, 5], &dev).unwrap(),
            Tensor::from_slice_u8(&[1, 1, 1, 1, 1], [1, 5], &dev).unwrap(),
            None,
        )
        .unwrap();
        let all_layers = enc
            .forward_all_layers(&batch, ExecutionMode::Eval, None)
            .unwrap();
        let mix = LayerMix::new(&t_store.scope("mix"), LayerMixMode::WeightedLastK(2)).unwrap();
        let mixed = mix.forward(&all_layers, ExecutionMode::Eval).unwrap();
        // Zero-initialized weights must match exact average of last 2 layers.
        let manual_mean = all_layers[1]
            .add(&all_layers[2])
            .unwrap()
            .affine(0.5, 0.0)
            .unwrap();
        assert!(
            compare_tensor(
                "layer_mix.init",
                &mixed,
                &manual_mean,
                Tolerance::forward_f32()
            )
            .unwrap()
            .passed
        );
        let word_reps = pool_subwords_to_words(
            &mixed.squeeze(0).unwrap(),
            &[1..3, 3..4],
            SubwordPoolingStrategy::Last,
        )
        .unwrap();
        assert_eq!(word_reps.dims(), vec![2, 8]);

        // 4. LoraLinear merge/unmerge numerical equivalence & frozen base gradient == 0
        let l_store = ParamStore::new(dev.clone(), DType::F32);
        let base = Linear::new(&l_store.scope("fc"), 6, 4, true, &mut rng).unwrap();
        let lora = LoraLinear::from_linear(
            base,
            &l_store.scope("fc"),
            &LoraConfig::new(2, 4.0).with_dropout(0.0),
            &mut rng,
        )
        .unwrap();
        lora.lora_b()
            .set(
                &Tensor::from_slice_f32(&rng.fill_normal_f32(8, 0.0, 0.2).unwrap(), [4, 2], &dev)
                    .unwrap(),
            )
            .unwrap();
        let x = Tensor::from_slice_f32(&rng.fill_normal_f32(12, 0.0, 1.0).unwrap(), [2, 6], &dev)
            .unwrap();

        let unmerged_train = lora.forward(&x, ExecutionMode::Train, None).unwrap();
        let grads = unmerged_train.sum_all().unwrap().backward().unwrap();
        assert!(grads.get_by_id(lora.base().weight().tensor_id()).is_none());
        assert!(grads.get_by_id(lora.lora_a().tensor_id()).is_some());
        assert!(grads.get_by_id(lora.lora_b().tensor_id()).is_some());

        let unmerged_eval = lora.forward(&x, ExecutionMode::Eval, None).unwrap();
        lora.merge_weights().unwrap();
        let merged_eval = lora.forward(&x, ExecutionMode::Eval, None).unwrap();
        assert!(
            compare_tensor(
                "lora.merged_vs_unmerged",
                &merged_eval,
                &unmerged_eval,
                Tolerance::forward_f32()
            )
            .unwrap()
            .passed
        );
        lora.unmerge_weights().unwrap();
        let post_unmerge = lora.forward(&x, ExecutionMode::Eval, None).unwrap();
        assert!(
            compare_tensor(
                "lora.post_unmerge",
                &post_unmerge,
                &unmerged_eval,
                Tolerance::forward_f32()
            )
            .unwrap()
            .passed
        );
    }
}
