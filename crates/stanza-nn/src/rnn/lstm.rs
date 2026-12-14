//! Stateless multi-layer unidirectional/bidirectional LSTM (`BiLstm`) following PyTorch `nn.LSTM` conventions.

// DD:DQ-120 — Implements stateless BiLstm with PyTorch parameter keys, [i, f, g, o] gate order, variational rec_dropout, and PackedSequence support.

use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::layers::{Dropout, InitStrategy};
use crate::params::{Param, ParamScope};
use crate::rnn::packed::{PackedSequence, pack_padded_sequence, pad_packed_sequence};
use crate::tensor::{DeterministicRng, ExecutionMode, Tensor};

/// Configuration for [`BiLstm`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LstmConfig {
    /// Input feature dimension.
    pub input_size: usize,
    /// Hidden state dimension per direction.
    pub hidden_size: usize,
    /// Number of stacked recurrent layers (default `1`).
    pub num_layers: usize,
    /// Whether to include `bias_ih` and `bias_hh` parameters (default `true`).
    pub bias: bool,
    /// Whether dense 3-D tensors use `[batch, seq_len, feat]` layout (default `true`).
    pub batch_first: bool,
    /// Inter-layer dropout probability applied between stacked layers (default `0.0`).
    pub dropout: f64,
    /// Variational recurrent dropout probability applied to `h_{t-1}` (default `0.0`).
    pub rec_dropout: f64,
    /// Whether to run bidirectional layers (default `false`).
    pub bidirectional: bool,
}

impl LstmConfig {
    /// Creates an [`LstmConfig`] with default settings (`num_layers = 1`, `bias = true`, `batch_first = true`).
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            input_size,
            hidden_size,
            num_layers: 1,
            bias: true,
            batch_first: true,
            dropout: 0.0,
            rec_dropout: 0.0,
            bidirectional: false,
        }
    }

    /// Sets the number of stacked LSTM layers.
    pub const fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Enables or disables LSTM biases.
    pub const fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    /// Sets whether dense 3-D tensors are `[batch, seq_len, feat]` (`true`) or `[seq_len, batch, feat]` (`false`).
    pub const fn with_batch_first(mut self, batch_first: bool) -> Self {
        self.batch_first = batch_first;
        self
    }

    /// Sets inter-layer dropout probability in `[0.0, 1.0)`.
    pub const fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    /// Sets variational recurrent dropout probability in `[0.0, 1.0)`.
    pub const fn with_rec_dropout(mut self, rec_dropout: f64) -> Self {
        self.rec_dropout = rec_dropout;
        self
    }

    /// Enables or disables bidirectional recurrence.
    pub const fn with_bidirectional(mut self, bidirectional: bool) -> Self {
        self.bidirectional = bidirectional;
        self
    }

    /// Returns `2` if bidirectional, otherwise `1`.
    pub const fn num_directions(&self) -> usize {
        if self.bidirectional { 2 } else { 1 }
    }

    /// Returns the output feature dimension (`hidden_size * num_directions`).
    pub const fn output_size(&self) -> usize {
        self.hidden_size * self.num_directions()
    }

    /// Validates all configuration parameters, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.input_size == 0 || self.hidden_size == 0 || self.num_layers == 0 {
            return Err(StanzaError::layer(format!(
                "LstmConfig requires positive dimensions and layers, got input_size={}, hidden_size={}, num_layers={}",
                self.input_size, self.hidden_size, self.num_layers
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "LstmConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if !self.rec_dropout.is_finite() || !(0.0..1.0).contains(&self.rec_dropout) {
            return Err(StanzaError::layer(format!(
                "LstmConfig rec_dropout must be in [0.0, 1.0), got {}",
                self.rec_dropout
            )));
        }
        Ok(())
    }
}

/// Hidden and cell state pair `(h, c)` for [`BiLstm`] and [`super::HighwayLstm`].
///
/// Both tensors have shape `[num_layers * num_directions, batch_size, hidden_size]`.
#[derive(Debug, Clone)]
pub struct LstmState {
    /// Hidden state tensor `[num_layers * num_directions, batch_size, hidden_size]`.
    pub h: Tensor,
    /// Cell state tensor `[num_layers * num_directions, batch_size, hidden_size]`.
    pub c: Tensor,
}

impl LstmState {
    /// Creates an [`LstmState`] after verifying that `h` and `c` share matching 3-D shapes and devices.
    pub fn new(h: Tensor, c: Tensor) -> Result<Self> {
        if h.rank() != 3 || c.rank() != 3 {
            return Err(StanzaError::layer(format!(
                "LstmState requires 3-D tensors, got h={} and c={}",
                h.shape(),
                c.shape()
            )));
        }
        if h.shape() != c.shape() {
            return Err(StanzaError::layer(format!(
                "LstmState shape mismatch between h {} and c {}",
                h.shape(),
                c.shape()
            )));
        }
        if !h.device().same_device(&c.device()) {
            return Err(StanzaError::device(format!(
                "LstmState device mismatch between h {} and c {}",
                h.device(),
                c.device()
            )));
        }
        Ok(Self { h, c })
    }

    /// Allocates a zero-initialized [`LstmState`].
    pub fn zeros(
        num_layers: usize,
        bidirectional: bool,
        batch_size: usize,
        hidden_size: usize,
        dtype: DType,
        device: &ComputeDevice,
    ) -> Result<Self> {
        let num_dir = if bidirectional { 2 } else { 1 };
        let shape = [num_layers * num_dir, batch_size, hidden_size];
        Ok(Self {
            h: Tensor::zeros(shape, dtype, device)?,
            c: Tensor::zeros(shape, dtype, device)?,
        })
    }
}

#[derive(Debug, Clone)]
struct LstmDirectionParams {
    weight_ih: Param,
    weight_hh: Param,
    bias_ih: Option<Param>,
    bias_hh: Option<Param>,
}

/// Stateless multi-layer unidirectional or bidirectional LSTM module.
///
/// Registers canonical PyTorch `nn.LSTM` parameter names under `scope`:
/// `weight_ih_l{k}[_reverse]`, `weight_hh_l{k}[_reverse]`, and optionally
/// `bias_ih_l{k}[_reverse]`, `bias_hh_l{k}[_reverse]` with gate order `[i, f, g, o]`.
#[derive(Debug, Clone)]
pub struct BiLstm {
    config: LstmConfig,
    layers: Vec<Vec<LstmDirectionParams>>,
    inter_layer_dropout: Dropout,
}

impl BiLstm {
    /// Creates a [`BiLstm`] initialized with PyTorch default `Uniform(-1/sqrt(H), 1/sqrt(H))`.
    pub fn new(scope: &ParamScope, config: LstmConfig, rng: &mut DeterministicRng) -> Result<Self> {
        config.validate()?;
        let dtype = scope.default_dtype();
        let bound = 1.0 / (config.hidden_size as f64).sqrt();
        let init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        let gate_dim = 4 * config.hidden_size;
        let num_dir = config.num_directions();
        let mut layers = Vec::with_capacity(config.num_layers);

        for l in 0..config.num_layers {
            let in_dim = if l == 0 {
                config.input_size
            } else {
                config.hidden_size * num_dir
            };
            let mut dir_params = Vec::with_capacity(num_dir);
            for d in 0..num_dir {
                let suffix = if d == 1 { "_reverse" } else { "" };
                let weight_ih = scope.get_or_init(
                    &format!("weight_ih_l{l}{suffix}"),
                    [gate_dim, in_dim],
                    dtype,
                    true,
                    |shape, dt, dev| init.initialize_tensor(shape, dt, dev, rng),
                )?;
                let weight_hh = scope.get_or_init(
                    &format!("weight_hh_l{l}{suffix}"),
                    [gate_dim, config.hidden_size],
                    dtype,
                    true,
                    |shape, dt, dev| init.initialize_tensor(shape, dt, dev, rng),
                )?;
                let (bias_ih, bias_hh) = if config.bias {
                    let b_ih = scope.get_or_init(
                        &format!("bias_ih_l{l}{suffix}"),
                        [gate_dim],
                        dtype,
                        true,
                        |shape, dt, dev| init.initialize_tensor(shape, dt, dev, rng),
                    )?;
                    let b_hh = scope.get_or_init(
                        &format!("bias_hh_l{l}{suffix}"),
                        [gate_dim],
                        dtype,
                        true,
                        |shape, dt, dev| init.initialize_tensor(shape, dt, dev, rng),
                    )?;
                    (Some(b_ih), Some(b_hh))
                } else {
                    (None, None)
                };
                dir_params.push(LstmDirectionParams {
                    weight_ih,
                    weight_hh,
                    bias_ih,
                    bias_hh,
                });
            }
            layers.push(dir_params);
        }

        let inter_layer_dropout = Dropout::new(config.dropout)?;
        Ok(Self {
            config,
            layers,
            inter_layer_dropout,
        })
    }

    /// Returns the immutable [`LstmConfig`].
    pub fn config(&self) -> &LstmConfig {
        &self.config
    }

    /// Initializes the forget-gate slice `[H..2*H]` of `bias_ih` to `bias_value` and `bias_hh` to `0.0`
    /// across all layers and directions (matching `stanza/models/common/utils.py::initialize_forget_gate_bias`).
    pub fn initialize_forget_gate_bias(&self, bias_value: f64) -> Result<()> {
        // DD:DQ-120 — Matches upstream Stanza forget-gate bias initialization on the [H..2H] gate slice.
        if !bias_value.is_finite() {
            return Err(StanzaError::layer(format!(
                "initialize_forget_gate_bias requires finite bias_value, got {bias_value}"
            )));
        }
        if !self.config.bias {
            return Err(StanzaError::layer(
                "cannot initialize forget gate bias on a BiLstm configured with bias = false",
            ));
        }
        let h = self.config.hidden_size;
        for layer in &self.layers {
            for dir in layer {
                if let Some(b_ih) = &dir.bias_ih {
                    let updated = replace_slice_1d(&b_ih.as_eval_tensor(), h, h, bias_value)?;
                    b_ih.set(&updated)?;
                }
                if let Some(b_hh) = &dir.bias_hh {
                    let updated = replace_slice_1d(&b_hh.as_eval_tensor(), h, h, 0.0)?;
                    b_hh.set(&updated)?;
                }
            }
        }
        Ok(())
    }

    /// Runs the LSTM over a dense 3-D tensor (`[B, T, D]` if `batch_first`, else `[T, B, D]`).
    pub fn forward(
        &self,
        input: &Tensor,
        init_state: Option<&LstmState>,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<(Tensor, LstmState)> {
        let dims = input.dims();
        if dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "BiLstm::forward expects 3-D input, got shape {}",
                input.shape()
            )));
        }
        let (batch_size, seq_len, feat_dim) = if self.config.batch_first {
            (dims[0], dims[1], dims[2])
        } else {
            (dims[1], dims[0], dims[2])
        };
        if batch_size == 0 || seq_len == 0 {
            return Err(StanzaError::layer(format!(
                "BiLstm::forward requires non-empty batch and sequence dimensions, got {}",
                input.shape()
            )));
        }
        if feat_dim != self.config.input_size {
            return Err(StanzaError::layer(format!(
                "BiLstm input feature mismatch: expected {}, got {feat_dim}",
                self.config.input_size
            )));
        }
        let lengths = vec![seq_len; batch_size];
        let packed = pack_padded_sequence(input, &lengths, self.config.batch_first, true)?;
        let (out_packed, state) = self.forward_packed(&packed, init_state, mode, rng)?;
        let (padded, _) =
            pad_packed_sequence(&out_packed, self.config.batch_first, 0.0, Some(seq_len))?;
        Ok((padded, state))
    }

    /// Packs a padded 3-D input using `lengths`, runs [`BiLstm::forward_packed`], and unpacks back to padded form.
    pub fn forward_padded_with_lengths(
        &self,
        input: &Tensor,
        lengths: &[usize],
        init_state: Option<&LstmState>,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<(Tensor, LstmState)> {
        let dims = input.dims();
        if dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "BiLstm::forward_padded_with_lengths expects 3-D input, got shape {}",
                input.shape()
            )));
        }
        let seq_len = if self.config.batch_first {
            dims[1]
        } else {
            dims[0]
        };
        let packed = pack_padded_sequence(input, lengths, self.config.batch_first, false)?;
        let (out_packed, state) = self.forward_packed(&packed, init_state, mode, rng)?;
        let (padded, _) =
            pad_packed_sequence(&out_packed, self.config.batch_first, 0.0, Some(seq_len))?;
        Ok((padded, state))
    }

    /// Runs the LSTM directly on a [`PackedSequence`], returning `(output_packed, final_state)`.
    pub fn forward_packed(
        &self,
        input: &PackedSequence,
        init_state: Option<&LstmState>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<(PackedSequence, LstmState)> {
        // DD:DQ-120 — Executes packed forward/reverse steps with variational rec_dropout on h_{t-1} only.
        if input.feature_dim() != self.config.input_size {
            return Err(StanzaError::layer(format!(
                "BiLstm packed input feature mismatch: expected {}, got {}",
                self.config.input_size,
                input.feature_dim()
            )));
        }
        let dev = input.data().device();
        let dtype = input.data().dtype();
        let param_dev = self.layers[0][0].weight_ih.device();
        if !dev.same_device(&param_dev) {
            return Err(StanzaError::device(format!(
                "BiLstm input device {dev} does not match parameter device {param_dev}"
            )));
        }

        let batch_size = input.batch_size();
        let num_dir = self.config.num_directions();
        let total_layers_dirs = self.config.num_layers * num_dir;
        let hidden_size = self.config.hidden_size;

        // Prepare initial state in sorted batch order.
        let sorted_idx_u32: Vec<u32> = input.sorted_indices().iter().map(|&i| i as u32).collect();
        let sorted_idx_t = Tensor::from_slice_u32(&sorted_idx_u32, [batch_size], &dev)?;
        let (init_h_sorted, init_c_sorted) = if let Some(st) = init_state {
            let expected = [total_layers_dirs, batch_size, hidden_size];
            if st.h.dims() != expected || st.c.dims() != expected {
                return Err(StanzaError::layer(format!(
                    "BiLstm init_state shape mismatch: expected {:?}, got h={} and c={}",
                    expected,
                    st.h.shape(),
                    st.c.shape()
                )));
            }
            if !st.h.device().same_device(&dev) || !st.c.device().same_device(&dev) {
                return Err(StanzaError::device(
                    "BiLstm init_state device does not match input device",
                ));
            }
            (
                st.h.index_select(&sorted_idx_t, 1)?,
                st.c.index_select(&sorted_idx_t, 1)?,
            )
        } else {
            let z = LstmState::zeros(
                self.config.num_layers,
                self.config.bidirectional,
                batch_size,
                hidden_size,
                dtype,
                &dev,
            )?;
            (z.h, z.c)
        };

        let mut curr_data = input.data().clone();
        let mut final_hs: Vec<Tensor> = Vec::with_capacity(total_layers_dirs);
        let mut final_cs: Vec<Tensor> = Vec::with_capacity(total_layers_dirs);

        for l in 0..self.config.num_layers {
            if l > 0 && self.config.dropout > 0.0 {
                curr_data =
                    self.inter_layer_dropout
                        .forward(&curr_data, mode, rng.as_deref_mut())?;
            }
            let mut dir_outputs: Vec<Tensor> = Vec::with_capacity(num_dir);
            for d in 0..num_dir {
                let state_row = l * num_dir + d;
                let h0 = init_h_sorted.narrow(0, state_row, 1)?.squeeze(0)?;
                let c0 = init_c_sorted.narrow(0, state_row, 1)?.squeeze(0)?;
                let rec_mask = if mode.is_train() && self.config.rec_dropout > 0.0 {
                    let r = rng.as_deref_mut().ok_or_else(|| {
                        StanzaError::layer(
                            "BiLstm in Train mode with rec_dropout > 0.0 requires a DeterministicRng",
                        )
                    })?;
                    Some(sample_variational_mask(
                        batch_size,
                        hidden_size,
                        self.config.rec_dropout,
                        dtype,
                        &dev,
                        r,
                    )?)
                } else {
                    None
                };

                let (out_dir, hn_dir, cn_dir) = run_packed_direction(
                    &curr_data,
                    input.batch_sizes(),
                    &self.layers[l][d],
                    &h0,
                    &c0,
                    rec_mask.as_ref(),
                    d == 1,
                    mode,
                )?;
                dir_outputs.push(out_dir);
                final_hs.push(hn_dir);
                final_cs.push(cn_dir);
            }
            curr_data = if num_dir == 2 {
                Tensor::cat(&[&dir_outputs[0], &dir_outputs[1]], 1)?
            } else {
                dir_outputs.remove(0)
            };
        }

        let h_refs: Vec<&Tensor> = final_hs.iter().collect();
        let c_refs: Vec<&Tensor> = final_cs.iter().collect();
        let h_sorted = Tensor::stack(&h_refs, 0)?;
        let c_sorted = Tensor::stack(&c_refs, 0)?;

        // Unsort final hidden and cell states back to original batch order.
        let unsort_u32: Vec<u32> = input.unsorted_indices().iter().map(|&i| i as u32).collect();
        let unsort_idx_t = Tensor::from_slice_u32(&unsort_u32, [batch_size], &dev)?;
        let final_state = LstmState {
            h: h_sorted.index_select(&unsort_idx_t, 1)?,
            c: c_sorted.index_select(&unsort_idx_t, 1)?,
        };

        Ok((input.with_data(curr_data)?, final_state))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_packed_direction(
    packed_data: &Tensor,
    batch_sizes: &[usize],
    params: &LstmDirectionParams,
    h0: &Tensor,
    c0: &Tensor,
    rec_mask: Option<&Tensor>,
    reverse: bool,
    mode: ExecutionMode,
) -> Result<(Tensor, Tensor, Tensor)> {
    let w_ih = param_for_mode(&params.weight_ih, mode);
    let w_hh = param_for_mode(&params.weight_hh, mode);
    let w_ih_t = w_ih.t()?;
    let w_hh_t = w_hh.t()?;
    let bias_sum = match (&params.bias_ih, &params.bias_hh) {
        (Some(b_ih), Some(b_hh)) => {
            Some(param_for_mode(b_ih, mode).add(&param_for_mode(b_hh, mode))?)
        }
        (Some(b_ih), None) => Some(param_for_mode(b_ih, mode)),
        (None, Some(b_hh)) => Some(param_for_mode(b_hh, mode)),
        (None, None) => None,
    };

    // Precompute input-to-hidden projection for all valid tokens in a single matmul.
    let mut x_proj = packed_data.matmul(&w_ih_t)?;
    if let Some(b) = &bias_sum {
        x_proj = x_proj.broadcast_add(b)?;
    }

    let batch_size = batch_sizes[0];
    let mut offsets = Vec::with_capacity(batch_sizes.len());
    let mut acc = 0usize;
    for &bs in batch_sizes {
        offsets.push(acc);
        acc += bs;
    }

    let mut h_state = h0.clone();
    let mut c_state = c0.clone();
    let mut step_outputs: Vec<Tensor> = Vec::with_capacity(batch_sizes.len());

    if !reverse {
        for (t, &bs) in batch_sizes.iter().enumerate() {
            let x_t = x_proj.narrow(0, offsets[t], bs)?;
            let h_prev = h_state.narrow(0, 0, bs)?;
            let c_prev = c_state.narrow(0, 0, bs)?;
            let h_for_gates = if let Some(mask) = rec_mask {
                h_prev.mul(&mask.narrow(0, 0, bs)?)?
            } else {
                h_prev
            };
            let (h_new, c_new) = lstm_cell_step(&x_t, &h_for_gates, &c_prev, &w_hh_t)?;
            step_outputs.push(h_new.clone());
            if bs < batch_size {
                let h_rest = h_state.narrow(0, bs, batch_size - bs)?;
                let c_rest = c_state.narrow(0, bs, batch_size - bs)?;
                h_state = Tensor::cat(&[&h_new, &h_rest], 0)?;
                c_state = Tensor::cat(&[&c_new, &c_rest], 0)?;
            } else {
                h_state = h_new;
                c_state = c_new;
            }
        }
    } else {
        for t in (0..batch_sizes.len()).rev() {
            let bs = batch_sizes[t];
            let x_t = x_proj.narrow(0, offsets[t], bs)?;
            let h_prev = h_state.narrow(0, 0, bs)?;
            let c_prev = c_state.narrow(0, 0, bs)?;
            let h_for_gates = if let Some(mask) = rec_mask {
                h_prev.mul(&mask.narrow(0, 0, bs)?)?
            } else {
                h_prev
            };
            let (h_new, c_new) = lstm_cell_step(&x_t, &h_for_gates, &c_prev, &w_hh_t)?;
            step_outputs.push(h_new.clone());
            if bs < batch_size {
                let h_rest = h_state.narrow(0, bs, batch_size - bs)?;
                let c_rest = c_state.narrow(0, bs, batch_size - bs)?;
                h_state = Tensor::cat(&[&h_new, &h_rest], 0)?;
                c_state = Tensor::cat(&[&c_new, &c_rest], 0)?;
            } else {
                h_state = h_new;
                c_state = c_new;
            }
        }
        step_outputs.reverse();
    }

    let out_refs: Vec<&Tensor> = step_outputs.iter().collect();
    let out_packed = Tensor::cat(&out_refs, 0)?;
    Ok((out_packed, h_state, c_state))
}

fn lstm_cell_step(
    x_proj_t: &Tensor,
    h_prev: &Tensor,
    c_prev: &Tensor,
    w_hh_t: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let gates = x_proj_t.add(&h_prev.matmul(w_hh_t)?)?;
    let chunks = gates.chunk(4, 1)?;
    // PyTorch gate order: [input, forget, cell/candidate, output].
    let i_gate = chunks[0].sigmoid()?;
    let f_gate = chunks[1].sigmoid()?;
    let g_gate = chunks[2].tanh()?;
    let o_gate = chunks[3].sigmoid()?;

    let c_next = f_gate.mul(c_prev)?.add(&i_gate.mul(&g_gate)?)?;
    let h_next = o_gate.mul(&c_next.tanh()?)?;
    Ok((h_next, c_next))
}

fn param_for_mode(param: &Param, mode: ExecutionMode) -> Tensor {
    match mode {
        ExecutionMode::Eval => param.as_eval_tensor(),
        ExecutionMode::Train => param.as_tensor(),
    }
}

fn sample_variational_mask(
    batch_size: usize,
    hidden_size: usize,
    p: f64,
    dtype: DType,
    dev: &ComputeDevice,
    rng: &mut DeterministicRng,
) -> Result<Tensor> {
    let keep_prob = 1.0 - p;
    let scale = (1.0 / keep_prob) as f32;
    let total = batch_size * hidden_size;
    let mut vals = Vec::with_capacity(total);
    for _ in 0..total {
        vals.push(if rng.bernoulli(keep_prob)? {
            scale
        } else {
            0.0
        });
    }
    Tensor::from_slice_f32(&vals, [batch_size, hidden_size], dev)?.to_dtype(dtype)
}

fn replace_slice_1d(tensor: &Tensor, start: usize, len: usize, value: f64) -> Result<Tensor> {
    let total = tensor.dims()[0];
    let dev = tensor.device();
    let dtype = tensor.dtype();
    let mut parts: Vec<Tensor> = Vec::new();
    if start > 0 {
        parts.push(tensor.narrow(0, 0, start)?);
    }
    parts.push(Tensor::full(value, [len], dtype, &dev)?);
    if start + len < total {
        parts.push(tensor.narrow(0, start + len, total - (start + len))?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn bilstm_types_are_send_and_sync() {
        assert_send_sync::<LstmConfig>();
        assert_send_sync::<LstmState>();
        assert_send_sync::<BiLstm>();
    }

    #[test]
    fn bilstm_packed_matches_dense_and_backprops_cleanly() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(101);
        let cfg = LstmConfig::new(4, 3)
            .with_num_layers(2)
            .with_bidirectional(true)
            .with_batch_first(true);
        let lstm = BiLstm::new(&store.scope("rnn"), cfg, &mut rng).unwrap();

        // Check canonical PyTorch parameter keys exist.
        assert!(store.contains("rnn.weight_ih_l0").unwrap());
        assert!(store.contains("rnn.weight_hh_l0_reverse").unwrap());
        assert!(store.contains("rnn.bias_ih_l1_reverse").unwrap());

        lstm.initialize_forget_gate_bias(1.0).unwrap();
        let b_ih = store
            .get("rnn.bias_ih_l0")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        let b_hh = store
            .get("rnn.bias_hh_l0")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        assert_eq!(&b_ih[3..6], &[1.0, 1.0, 1.0]);
        assert_eq!(&b_hh[3..6], &[0.0, 0.0, 0.0]);

        // Equal-length batch: dense forward vs packed forward must agree to 1e-6.
        let x_data = rng.fill_normal_f32(2 * 3 * 4, 0.0, 0.5).unwrap();
        let x = Tensor::from_slice_f32(&x_data, [2, 3, 4], &dev).unwrap();
        let (dense_out, dense_st) = lstm.forward(&x, None, ExecutionMode::Eval, None).unwrap();
        let (packed_out, packed_st) = lstm
            .forward_padded_with_lengths(&x, &[3, 3], None, ExecutionMode::Eval, None)
            .unwrap();
        assert_eq!(dense_out.dims(), vec![2, 3, 6]);
        assert_eq!(dense_st.h.dims(), vec![4, 2, 3]);
        for (a, b) in dense_out
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(packed_out.to_vec_f32().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-6);
        }
        for (a, b) in dense_st
            .h
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(packed_st.h.to_vec_f32().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-6);
        }

        // Variable-length batch: padded positions must not affect shorter sequences.
        let mut x_mut = x_data.clone();
        // Corrupt sequence 0 timestep 2 (beyond length 2).
        for slot in &mut x_mut[8..12] {
            *slot = 9999.0;
        }
        let x_corrupt = Tensor::from_slice_f32(&x_mut, [2, 3, 4], &dev).unwrap();
        let (var_clean, _) = lstm
            .forward_padded_with_lengths(&x, &[2, 3], None, ExecutionMode::Eval, None)
            .unwrap();
        let (var_corrupt, _) = lstm
            .forward_padded_with_lengths(&x_corrupt, &[2, 3], None, ExecutionMode::Eval, None)
            .unwrap();
        assert_eq!(
            var_clean.to_vec_f32().unwrap(),
            var_corrupt.to_vec_f32().unwrap()
        );

        // Training backward pass with rec_dropout & inter-layer dropout.
        let train_store = ParamStore::new(dev.clone(), DType::F32);
        let train_cfg = LstmConfig::new(4, 3)
            .with_num_layers(2)
            .with_bidirectional(true)
            .with_dropout(0.2)
            .with_rec_dropout(0.2);
        let train_lstm = BiLstm::new(&train_store.scope("tr"), train_cfg, &mut rng).unwrap();
        let (tr_out, _) = train_lstm
            .forward_padded_with_lengths(&x, &[2, 3], None, ExecutionMode::Train, Some(&mut rng))
            .unwrap();
        let grads = tr_out.sum_all().unwrap().backward().unwrap();
        for param in train_store.trainable_params().unwrap().values() {
            assert!(
                grads.get_by_id(param.tensor_id()).is_some(),
                "missing grad for {}",
                param.name()
            );
        }
    }
}
