//! Biaffine structural prediction scorers (`PairwiseBilinear`, `BiaffineScorer`,
//! `PairwiseBiaffineScorer`, `DeepBiaffineScorer`) matching `stanza/models/common/biaffine.py`.

// DD:DQ-121 — Implements PairwiseBilinear, BiaffineScorer, PairwiseBiaffineScorer, and DeepBiaffineScorer with upstream axis order and keys.

use stanza_resf_infra::{Result, StanzaError};

use crate::layers::{Activation, Dropout, InitStrategy, Linear};
use crate::params::{Param, ParamScope};
use crate::tensor::{DeterministicRng, ExecutionMode, Shape, Tensor};

/// Pairwise bilinear transformation mapping `[B, L1, D1]` and `[B, L2, D2]` to `[B, L1, L2, O]`.
///
/// Mirrors `stanza/models/common/biaffine.py::PairwiseBilinear`:
/// `weight` has shape `[input1_size, input2_size, output_size]` and optional `bias` has shape
/// `[output_size]`.
#[derive(Debug, Clone)]
pub struct PairwiseBilinear {
    weight: Param,
    bias: Option<Param>,
    input1_size: usize,
    input2_size: usize,
    output_size: usize,
}

impl PairwiseBilinear {
    /// Creates a [`PairwiseBilinear`] layer initialized with uniform bounds `[-k, k]`,
    /// where `k = 1 / sqrt(input1_size)`.
    pub fn new(
        scope: &ParamScope,
        input1_size: usize,
        input2_size: usize,
        output_size: usize,
        bias: bool,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        validate_bilinear_dims(input1_size, input2_size, output_size, "PairwiseBilinear")?;
        let bound = 1.0 / (input1_size as f64).sqrt();
        let init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        Self::new_with_init(
            scope,
            input1_size,
            input2_size,
            output_size,
            bias,
            init,
            init,
            rng,
        )
    }

    /// Creates a [`PairwiseBilinear`] layer with explicit weight and bias initializers.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_init(
        scope: &ParamScope,
        input1_size: usize,
        input2_size: usize,
        output_size: usize,
        bias: bool,
        weight_init: InitStrategy,
        bias_init: InitStrategy,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        validate_bilinear_dims(input1_size, input2_size, output_size, "PairwiseBilinear")?;
        let dtype = scope.default_dtype();
        let weight = scope.get_or_init(
            "weight",
            [input1_size, input2_size, output_size],
            dtype,
            true,
            |shape, dt, dev| weight_init.initialize_tensor(shape, dt, dev, rng),
        )?;
        let bias_param = if bias {
            Some(
                scope.get_or_init("bias", [output_size], dtype, true, |shape, dt, dev| {
                    bias_init.initialize_tensor(shape, dt, dev, rng)
                })?,
            )
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_param,
            input1_size,
            input2_size,
            output_size,
        })
    }

    /// Returns the weight [`Param`] of shape `[input1_size, input2_size, output_size]`.
    pub fn weight(&self) -> &Param {
        &self.weight
    }

    /// Returns the optional bias [`Param`] of shape `[output_size]`.
    pub fn bias(&self) -> Option<&Param> {
        self.bias.as_ref()
    }

    /// Computes pairwise bilinear scores of shape `[B, L1, L2, output_size]`.
    pub fn forward(&self, input1: &Tensor, input2: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let d1 = input1.dims();
        let d2 = input2.dims();
        if d1.len() != 3 || d2.len() != 3 {
            return Err(StanzaError::layer(format!(
                "PairwiseBilinear requires 3-D inputs, got {} and {}",
                input1.shape(),
                input2.shape()
            )));
        }
        let (batch, l1, feat1) = (d1[0], d1[1], d1[2]);
        let (batch2, l2, feat2) = (d2[0], d2[1], d2[2]);
        if batch != batch2 {
            return Err(StanzaError::layer(format!(
                "PairwiseBilinear batch size mismatch: {batch} vs {batch2}"
            )));
        }
        if feat1 != self.input1_size || feat2 != self.input2_size {
            return Err(StanzaError::layer(format!(
                "PairwiseBilinear feature mismatch: expected ({}, {}), got ({feat1}, {feat2})",
                self.input1_size, self.input2_size
            )));
        }
        let param_dev = self.weight.device();
        if !input1.device().same_device(&param_dev) || !input2.device().same_device(&param_dev) {
            return Err(StanzaError::device(
                "PairwiseBilinear input device does not match parameter device",
            ));
        }

        let w = param_for_mode(&self.weight, mode);
        // [B*L1, D1] @ [D1, D2*O] -> [B, L1, D2, O]
        let x1_flat = input1.contiguous()?.reshape([batch * l1, feat1])?;
        let w_mat = w.contiguous()?.reshape([feat1, feat2 * self.output_size])?;
        let inter = x1_flat
            .matmul(&w_mat)?
            .reshape([batch, l1, feat2, self.output_size])?;
        // [B, L1, O, D2] -> [B, L1*O, D2] @ [B, D2, L2] -> [B, L1*O, L2] -> [B, L1, L2, O]
        let inter_perm = inter.permute(&[0, 1, 3, 2])?.contiguous()?.reshape([
            batch,
            l1 * self.output_size,
            feat2,
        ])?;
        let x2_t = input2.transpose(1, 2)?.contiguous()?;
        let mut out = inter_perm
            .matmul(&x2_t)?
            .reshape([batch, l1, self.output_size, l2])?
            .transpose(2, 3)?
            .contiguous()?;

        if let Some(b_param) = &self.bias {
            let b = param_for_mode(b_param, mode);
            out = out.broadcast_add(&b)?;
        }
        debug_assert_eq!(out.shape(), Shape::new([batch, l1, l2, self.output_size]));
        Ok(out)
    }
}

/// Non-pairwise biaffine scorer mapping `[B, L, D1]` and `[B, L, D2]` to `[B, L, O]`.
///
/// Mirrors `stanza/models/common/biaffine.py::BiaffineScorer` (used in the POS tagger):
/// appends a trailing `1.0` bias coordinate to both inputs and applies a zero-initialized
/// `W_bilin` bilinear projection (`[O, D1 + 1, D2 + 1]`).
#[derive(Debug, Clone)]
pub struct BiaffineScorer {
    weight: Param,
    bias: Param,
    input1_size: usize,
    input2_size: usize,
    output_size: usize,
}

impl BiaffineScorer {
    /// Creates a zero-initialized [`BiaffineScorer`] registering `W_bilin.weight` and `W_bilin.bias`.
    pub fn new(
        scope: &ParamScope,
        input1_size: usize,
        input2_size: usize,
        output_size: usize,
    ) -> Result<Self> {
        validate_bilinear_dims(input1_size, input2_size, output_size, "BiaffineScorer")?;
        let dtype = scope.default_dtype();
        let bilin_scope = scope.push("W_bilin");
        let weight = bilin_scope.get_or_init(
            "weight",
            [output_size, input1_size + 1, input2_size + 1],
            dtype,
            true,
            |shape, dt, dev| Tensor::zeros(shape, dt, dev),
        )?;
        let bias =
            bilin_scope.get_or_init("bias", [output_size], dtype, true, |shape, dt, dev| {
                Tensor::zeros(shape, dt, dev)
            })?;
        Ok(Self {
            weight,
            bias,
            input1_size,
            input2_size,
            output_size,
        })
    }

    /// Returns the `W_bilin.weight` parameter (`[output_size, input1_size + 1, input2_size + 1]`).
    pub fn weight(&self) -> &Param {
        &self.weight
    }

    /// Returns the `W_bilin.bias` parameter (`[output_size]`).
    pub fn bias(&self) -> &Param {
        &self.bias
    }

    /// Computes element-wise sequence biaffine scores `[B, L, output_size]`.
    pub fn forward(&self, input1: &Tensor, input2: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let d1 = input1.dims();
        let d2 = input2.dims();
        if d1.len() != 3 || d2.len() != 3 {
            return Err(StanzaError::layer(format!(
                "BiaffineScorer requires 3-D inputs, got {} and {}",
                input1.shape(),
                input2.shape()
            )));
        }
        let (batch, seq_len, feat1) = (d1[0], d1[1], d1[2]);
        let (batch2, seq_len2, feat2) = (d2[0], d2[1], d2[2]);
        if batch != batch2 || seq_len != seq_len2 {
            return Err(StanzaError::layer(format!(
                "BiaffineScorer batch/seq mismatch: [{batch}, {seq_len}] vs [{batch2}, {seq_len2}]"
            )));
        }
        if feat1 != self.input1_size || feat2 != self.input2_size {
            return Err(StanzaError::layer(format!(
                "BiaffineScorer feature mismatch: expected ({}, {}), got ({feat1}, {feat2})",
                self.input1_size, self.input2_size
            )));
        }
        let param_dev = self.weight.device();
        if !input1.device().same_device(&param_dev) || !input2.device().same_device(&param_dev) {
            return Err(StanzaError::device(
                "BiaffineScorer input device does not match parameter device",
            ));
        }

        let x1_aug = append_ones_last_dim(input1)?;
        let x2_aug = append_ones_last_dim(input2)?;
        let n = batch * seq_len;
        let f1_aug = feat1 + 1;
        let f2_aug = feat2 + 1;

        let x1_flat = x1_aug.contiguous()?.reshape([n, f1_aug])?;
        let x2_flat = x2_aug.contiguous()?.reshape([n, f2_aug, 1])?;

        // W: [O, D1+1, D2+1] -> [D1+1, O, D2+1] -> [D1+1, O*(D2+1)]
        let w = param_for_mode(&self.weight, mode);
        let w_mat = w
            .permute(&[1, 0, 2])?
            .contiguous()?
            .reshape([f1_aug, self.output_size * f2_aug])?;
        // [N, O, D2+1] @ [N, D2+1, 1] -> [N, O]
        let inter = x1_flat
            .matmul(&w_mat)?
            .reshape([n, self.output_size, f2_aug])?;
        let raw =
            inter
                .matmul(&x2_flat)?
                .squeeze(2)?
                .reshape([batch, seq_len, self.output_size])?;

        let b = param_for_mode(&self.bias, mode);
        raw.broadcast_add(&b)
    }
}

/// Pairwise biaffine scorer mapping `[B, L1, D1]` and `[B, L2, D2]` to `[B, L1, L2, O]`.
///
/// Mirrors `stanza/models/common/biaffine.py::PairwiseBiaffineScorer`: appends `1.0` to both
/// inputs and delegates to a zero-initialized [`PairwiseBilinear`] under `W_bilin`.
#[derive(Debug, Clone)]
pub struct PairwiseBiaffineScorer {
    bilinear: PairwiseBilinear,
    input1_size: usize,
    input2_size: usize,
}

impl PairwiseBiaffineScorer {
    /// Creates a zero-initialized [`PairwiseBiaffineScorer`] under `scope` (`W_bilin.*`).
    pub fn new(
        scope: &ParamScope,
        input1_size: usize,
        input2_size: usize,
        output_size: usize,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        validate_bilinear_dims(
            input1_size,
            input2_size,
            output_size,
            "PairwiseBiaffineScorer",
        )?;
        let bilinear = PairwiseBilinear::new_with_init(
            &scope.push("W_bilin"),
            input1_size + 1,
            input2_size + 1,
            output_size,
            true,
            InitStrategy::Zeros,
            InitStrategy::Zeros,
            rng,
        )?;
        Ok(Self {
            bilinear,
            input1_size,
            input2_size,
        })
    }

    /// Returns the underlying [`PairwiseBilinear`] module (`W_bilin`).
    pub fn bilinear(&self) -> &PairwiseBilinear {
        &self.bilinear
    }

    /// Computes pairwise biaffine scores `[B, L1, L2, output_size]`.
    pub fn forward(&self, input1: &Tensor, input2: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let d1 = input1.dims();
        let d2 = input2.dims();
        if d1.len() != 3 || d2.len() != 3 {
            return Err(StanzaError::layer(format!(
                "PairwiseBiaffineScorer requires 3-D inputs, got {} and {}",
                input1.shape(),
                input2.shape()
            )));
        }
        if d1[2] != self.input1_size || d2[2] != self.input2_size {
            return Err(StanzaError::layer(format!(
                "PairwiseBiaffineScorer feature mismatch: expected ({}, {}), got ({}, {})",
                self.input1_size, self.input2_size, d1[2], d2[2]
            )));
        }
        let x1_aug = append_ones_last_dim(input1)?;
        let x2_aug = append_ones_last_dim(input2)?;
        self.bilinear.forward(&x1_aug, &x2_aug, mode)
    }
}

/// Configuration for [`DeepBiaffineScorer`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DeepBiaffineConfig {
    /// Feature dimension of first input sequence.
    pub input1_size: usize,
    /// Feature dimension of second input sequence.
    pub input2_size: usize,
    /// Hidden projection dimensionality for `W1` and `W2`.
    pub hidden_size: usize,
    /// Output score dimensionality.
    pub output_size: usize,
    /// Activation applied after `W1` and `W2` (default [`Activation::Relu`]).
    pub activation: Activation,
    /// Dropout applied after activation (default `0.0`).
    pub dropout: f64,
    /// Whether to compute pairwise `[B, L1, L2, O]` (`true`, default) or element-wise `[B, L, O]` (`false`).
    pub pairwise: bool,
}

impl DeepBiaffineConfig {
    /// Creates a [`DeepBiaffineConfig`] with upstream Stanza defaults (`ReLU`, `dropout = 0.0`, `pairwise = true`).
    pub fn new(
        input1_size: usize,
        input2_size: usize,
        hidden_size: usize,
        output_size: usize,
    ) -> Self {
        Self {
            input1_size,
            input2_size,
            hidden_size,
            output_size,
            activation: Activation::Relu,
            dropout: 0.0,
            pairwise: true,
        }
    }

    /// Sets the hidden activation function.
    pub const fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// Sets dropout probability in `[0.0, 1.0)`.
    pub const fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    /// Sets whether scoring is pairwise (`true`) or position-aligned (`false`).
    pub const fn with_pairwise(mut self, pairwise: bool) -> Self {
        self.pairwise = pairwise;
        self
    }

    /// Validates configuration dimensions and dropout bounds.
    pub fn validate(&self) -> Result<()> {
        if self.input1_size == 0
            || self.input2_size == 0
            || self.hidden_size == 0
            || self.output_size == 0
        {
            return Err(StanzaError::layer(format!(
                "DeepBiaffineConfig dimensions must be positive, got ({}, {}, {}, {})",
                self.input1_size, self.input2_size, self.hidden_size, self.output_size
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "DeepBiaffineConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum InnerScorer {
    Pairwise(PairwiseBiaffineScorer),
    Elementwise(BiaffineScorer),
}

/// Deep biaffine scorer (`W1`, `W2`, activation, dropout, and `scorer.W_bilin`).
///
/// Mirrors `stanza/models/common/biaffine.py::DeepBiaffineScorer`.
#[derive(Debug, Clone)]
pub struct DeepBiaffineScorer {
    config: DeepBiaffineConfig,
    w1: Linear,
    w2: Linear,
    dropout: Dropout,
    scorer: InnerScorer,
}

impl DeepBiaffineScorer {
    /// Creates a [`DeepBiaffineScorer`] under `scope` using upstream keys `W1`, `W2`, and `scorer.W_bilin`.
    pub fn new(
        scope: &ParamScope,
        config: DeepBiaffineConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        // DD:DQ-121 — Uses upstream W1, W2, and scorer.W_bilin keys with pairwise/non-pairwise dispatch.
        config.validate()?;
        let w1 = Linear::new(
            &scope.push("W1"),
            config.input1_size,
            config.hidden_size,
            true,
            rng,
        )?;
        let w2 = Linear::new(
            &scope.push("W2"),
            config.input2_size,
            config.hidden_size,
            true,
            rng,
        )?;
        let dropout = Dropout::new(config.dropout)?;
        let scorer_scope = scope.push("scorer");
        let scorer = if config.pairwise {
            InnerScorer::Pairwise(PairwiseBiaffineScorer::new(
                &scorer_scope,
                config.hidden_size,
                config.hidden_size,
                config.output_size,
                rng,
            )?)
        } else {
            InnerScorer::Elementwise(BiaffineScorer::new(
                &scorer_scope,
                config.hidden_size,
                config.hidden_size,
                config.output_size,
            )?)
        };
        Ok(Self {
            config,
            w1,
            w2,
            dropout,
            scorer,
        })
    }

    /// Returns the immutable [`DeepBiaffineConfig`].
    pub fn config(&self) -> &DeepBiaffineConfig {
        &self.config
    }

    /// Computes `[B, L1, L2, output_size]` (`pairwise == true`) or `[B, L, output_size]` (`pairwise == false`).
    pub fn forward(
        &self,
        input1: &Tensor,
        input2: &Tensor,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        if input1.rank() != 3 || input2.rank() != 3 {
            return Err(StanzaError::layer(format!(
                "DeepBiaffineScorer requires 3-D inputs, got {} and {}",
                input1.shape(),
                input2.shape()
            )));
        }
        let h1 = self
            .config
            .activation
            .forward(&self.w1.forward(input1, mode)?)?;
        let h1 = self.dropout.forward(&h1, mode, rng.as_deref_mut())?;
        let h2 = self
            .config
            .activation
            .forward(&self.w2.forward(input2, mode)?)?;
        let h2 = self.dropout.forward(&h2, mode, rng)?;
        match &self.scorer {
            InnerScorer::Pairwise(s) => s.forward(&h1, &h2, mode),
            InnerScorer::Elementwise(s) => s.forward(&h1, &h2, mode),
        }
    }
}

fn validate_bilinear_dims(d1: usize, d2: usize, out: usize, name: &str) -> Result<()> {
    if d1 == 0 || d2 == 0 || out == 0 {
        return Err(StanzaError::layer(format!(
            "{name} dimensions must be positive, got input1_size={d1}, input2_size={d2}, output_size={out}"
        )));
    }
    Ok(())
}

fn append_ones_last_dim(x: &Tensor) -> Result<Tensor> {
    let mut ones_dims = x.dims();
    if let Some(last) = ones_dims.last_mut() {
        *last = 1;
    }
    let ones = Tensor::ones(Shape::new(ones_dims), x.dtype(), &x.device())?;
    let last_axis = x.rank() - 1;
    Tensor::cat(&[x, &ones], last_axis)
}

fn param_for_mode(param: &Param, mode: ExecutionMode) -> Tensor {
    match mode {
        ExecutionMode::Eval => param.as_eval_tensor(),
        ExecutionMode::Train => param.as_tensor(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn biaffine_types_are_send_and_sync() {
        assert_send_sync::<PairwiseBilinear>();
        assert_send_sync::<BiaffineScorer>();
        assert_send_sync::<PairwiseBiaffineScorer>();
        assert_send_sync::<DeepBiaffineConfig>();
        assert_send_sync::<DeepBiaffineScorer>();
    }

    #[test]
    fn pairwise_and_elementwise_biaffine_match_analytical_formulas_and_backprop() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(11);

        // 1. PairwiseBilinear analytical check: [B=1, L1=2, D1=2] x [B=1, L2=3, D2=2] -> [1, 2, 3, 2]
        let pb = PairwiseBilinear::new(&store.scope("pb"), 2, 2, 2, true, &mut rng).unwrap();
        let w_vals: Vec<f32> = (1..=8).map(|i| i as f32 * 0.25).collect();
        pb.weight()
            .set(&Tensor::from_slice_f32(&w_vals, [2, 2, 2], &dev).unwrap())
            .unwrap();
        pb.bias()
            .unwrap()
            .set(&Tensor::from_slice_f32(&[0.5, -0.5], [2], &dev).unwrap())
            .unwrap();

        let x1_vals = [1.0f32, 2.0, -1.0, 0.5];
        let x2_vals = [0.5f32, -1.0, 2.0, 1.0, -0.5, 3.0];
        let x1 = Tensor::from_slice_f32(&x1_vals, [1, 2, 2], &dev).unwrap();
        let x2 = Tensor::from_slice_f32(&x2_vals, [1, 3, 2], &dev).unwrap();
        let out = pb.forward(&x1, &x2, ExecutionMode::Train).unwrap();
        assert_eq!(out.dims(), vec![1, 2, 3, 2]);

        let got = out.to_vec_f32().unwrap();
        for l1 in 0..2 {
            for l2 in 0..3 {
                for o in 0..2 {
                    let mut expected = if o == 0 { 0.5 } else { -0.5 };
                    for i in 0..2 {
                        for j in 0..2 {
                            let w_ijo = w_vals[(i * 2 + j) * 2 + o];
                            expected += x1_vals[l1 * 2 + i] * w_ijo * x2_vals[l2 * 2 + j];
                        }
                    }
                    let idx = (l1 * 3 + l2) * 2 + o;
                    assert!((got[idx] - expected).abs() < 1e-5);
                }
            }
        }
        let grads = out.sum_all().unwrap().backward().unwrap();
        assert!(grads.get_by_id(pb.weight().tensor_id()).is_some());

        // 2. DeepBiaffineScorer (pairwise = true) keys and backward.
        let deep_store = ParamStore::new(dev.clone(), DType::F32);
        let cfg = DeepBiaffineConfig::new(4, 4, 3, 2).with_dropout(0.1);
        let deep = DeepBiaffineScorer::new(&deep_store.scope("arc"), cfg, &mut rng).unwrap();
        assert!(deep_store.contains("arc.W1.weight").unwrap());
        assert!(deep_store.contains("arc.W2.weight").unwrap());
        assert!(deep_store.contains("arc.scorer.W_bilin.weight").unwrap());

        let u = Tensor::from_slice_f32(
            &rng.fill_normal_f32(2 * 3 * 4, 0.0, 1.0).unwrap(),
            [2, 3, 4],
            &dev,
        )
        .unwrap();
        let v = Tensor::from_slice_f32(
            &rng.fill_normal_f32(2 * 4 * 4, 0.0, 1.0).unwrap(),
            [2, 4, 4],
            &dev,
        )
        .unwrap();
        let scores = deep
            .forward(&u, &v, ExecutionMode::Train, Some(&mut rng))
            .unwrap();
        assert_eq!(scores.dims(), vec![2, 3, 4, 2]);
        // Zero-initialized scorer produces zero logits initially; set non-zero W_bilin to verify gradient flow into W1/W2.
        let w_bilin = deep_store
            .get("arc.scorer.W_bilin.weight")
            .unwrap()
            .unwrap();
        w_bilin
            .set(&Tensor::ones([4, 4, 2], DType::F32, &dev).unwrap())
            .unwrap();
        let scores2 = deep
            .forward(&u, &v, ExecutionMode::Train, Some(&mut rng))
            .unwrap();
        let grads2 = scores2.sum_all().unwrap().backward().unwrap();
        assert!(
            grads2
                .get_by_id(
                    deep_store
                        .get("arc.W1.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );
        assert!(
            grads2
                .get_by_id(
                    deep_store
                        .get("arc.W2.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );

        // 3. Non-pairwise DeepBiaffineScorer (pairwise = false) -> [B, L, O].
        let elem_cfg = DeepBiaffineConfig::new(4, 4, 3, 5).with_pairwise(false);
        let elem = DeepBiaffineScorer::new(&deep_store.scope("pos"), elem_cfg, &mut rng).unwrap();
        let elem_out = elem.forward(&u, &u, ExecutionMode::Eval, None).unwrap();
        assert_eq!(elem_out.dims(), vec![2, 3, 5]);

        // Invalid dimensions rejected with E404.
        assert_eq!(
            DeepBiaffineConfig::new(4, 4, 0, 2)
                .validate()
                .unwrap_err()
                .code(),
            "E404"
        );
        assert_eq!(
            elem.forward(&u, &v, ExecutionMode::Eval, None)
                .unwrap_err()
                .code(),
            "E404"
        );
    }
}
