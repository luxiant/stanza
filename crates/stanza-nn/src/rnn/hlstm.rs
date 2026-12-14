//! Stateless multi-layer Highway-LSTM (`HighwayLstm`) matching `stanza/models/common/hlstm.py`.

// DD:DQ-120 — Implements Dozat/Stanza additive residual HighwayLstm with lstm.{l}, highway.{l}, and gate.{l} keys.

use stanza_resf_infra::{Result, StanzaError};

use crate::layers::{Activation, Dropout, InitStrategy, Linear};
use crate::params::ParamScope;
use crate::rnn::lstm::{BiLstm, LstmConfig, LstmState};
use crate::rnn::packed::{PackedSequence, pack_padded_sequence, pad_packed_sequence};
use crate::tensor::{DeterministicRng, ExecutionMode, Tensor};

/// Configuration for [`HighwayLstm`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HighwayLstmConfig {
    /// Input feature dimension.
    pub input_size: usize,
    /// Hidden state dimension per direction.
    pub hidden_size: usize,
    /// Number of stacked Highway-LSTM layers (default `1`).
    pub num_layers: usize,
    /// Whether to include biases on LSTM layers (default `true`).
    pub bias: bool,
    /// Whether dense 3-D tensors use `[batch, seq_len, feat]` layout (default `true`).
    pub batch_first: bool,
    /// Inter-layer dropout applied to layer inputs for `l > 0` (default `0.0`).
    pub dropout: f64,
    /// Variational recurrent dropout applied to `h_{t-1}` (default `0.0`).
    pub rec_dropout: f64,
    /// Whether layers are bidirectional (default `true`).
    pub bidirectional: bool,
    /// Optional activation applied to `highway[l](x)` (default `None` = identity; POS/Depparse pass `Some(Activation::Tanh)`).
    pub highway_activation: Option<Activation>,
}

impl HighwayLstmConfig {
    /// Creates a [`HighwayLstmConfig`] with Stanza defaults (`num_layers = 1`, `bidirectional = true`, identity highway func).
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            input_size,
            hidden_size,
            num_layers: 1,
            bias: true,
            batch_first: true,
            dropout: 0.0,
            rec_dropout: 0.0,
            bidirectional: true,
            highway_activation: None,
        }
    }

    /// Sets the number of stacked Highway-LSTM layers.
    pub const fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Enables or disables LSTM bias parameters.
    pub const fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    /// Sets dense layout convention (`true` = `[B, T, D]`, `false` = `[T, B, D]`).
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

    /// Sets the optional activation applied to the highway projection (`highway_func` in `hlstm.py`).
    pub const fn with_highway_activation(mut self, activation: Option<Activation>) -> Self {
        self.highway_activation = activation;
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

    /// Validates all fields, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.input_size == 0 || self.hidden_size == 0 || self.num_layers == 0 {
            return Err(StanzaError::layer(format!(
                "HighwayLstmConfig requires positive dimensions and layers, got input_size={}, hidden_size={}, num_layers={}",
                self.input_size, self.hidden_size, self.num_layers
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "HighwayLstmConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if !self.rec_dropout.is_finite() || !(0.0..1.0).contains(&self.rec_dropout) {
            return Err(StanzaError::layer(format!(
                "HighwayLstmConfig rec_dropout must be in [0.0, 1.0), got {}",
                self.rec_dropout
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct HighwayLayer {
    lstm: BiLstm,
    highway: Linear,
    gate: Linear,
}

/// Stateless Highway-LSTM computing `h_l + sigmoid(gate[l](x_l)) * highway_func(highway[l](x_l))`.
///
/// Mirrors `stanza/models/common/hlstm.py::HighwayLSTM` parameter scoping (`lstm.{l}`,
/// `highway.{l}`, `gate.{l}`) with zero-initialized highway and gate biases.
#[derive(Debug, Clone)]
pub struct HighwayLstm {
    config: HighwayLstmConfig,
    layers: Vec<HighwayLayer>,
    drop: Dropout,
}

impl HighwayLstm {
    /// Creates a [`HighwayLstm`] under `scope` matching `hlstm.py` initialization.
    pub fn new(
        scope: &ParamScope,
        config: HighwayLstmConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        // DD:DQ-120 — Registers lstm.{l}, highway.{l}, gate.{l} with zero-initialized highway and gate biases.
        config.validate()?;
        let num_dir = config.num_directions();
        let out_dim = config.hidden_size * num_dir;
        let lstm_scope = scope.push("lstm");
        let highway_scope = scope.push("highway");
        let gate_scope = scope.push("gate");

        let mut layers = Vec::with_capacity(config.num_layers);
        let mut in_size = config.input_size;
        let weight_init = InitStrategy::KaimingUniform {
            negative_slope: 5.0f64.sqrt(),
            fan_out_mode: false,
        };

        for l in 0..config.num_layers {
            let idx_str = l.to_string();
            let layer_lstm_cfg = LstmConfig::new(in_size, config.hidden_size)
                .with_num_layers(1)
                .with_bias(config.bias)
                .with_batch_first(config.batch_first)
                .with_dropout(0.0)
                .with_rec_dropout(config.rec_dropout)
                .with_bidirectional(config.bidirectional);
            let lstm = BiLstm::new(&lstm_scope.push(&idx_str), layer_lstm_cfg, rng)?;
            let highway = Linear::new_with_init(
                &highway_scope.push(&idx_str),
                in_size,
                out_dim,
                true,
                weight_init,
                InitStrategy::Zeros,
                rng,
            )?;
            let gate = Linear::new_with_init(
                &gate_scope.push(&idx_str),
                in_size,
                out_dim,
                true,
                weight_init,
                InitStrategy::Zeros,
                rng,
            )?;
            layers.push(HighwayLayer {
                lstm,
                highway,
                gate,
            });
            in_size = out_dim;
        }

        let drop = Dropout::new(config.dropout)?;
        Ok(Self {
            config,
            layers,
            drop,
        })
    }

    /// Returns the immutable [`HighwayLstmConfig`].
    pub fn config(&self) -> &HighwayLstmConfig {
        &self.config
    }

    /// Runs the Highway-LSTM over a [`PackedSequence`].
    pub fn forward_packed(
        &self,
        input: &PackedSequence,
        init_state: Option<&LstmState>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<(PackedSequence, LstmState)> {
        if input.feature_dim() != self.config.input_size {
            return Err(StanzaError::layer(format!(
                "HighwayLstm input feature mismatch: expected {}, got {}",
                self.config.input_size,
                input.feature_dim()
            )));
        }
        let num_dir = self.config.num_directions();
        let expected_state_rows = self.config.num_layers * num_dir;
        if let Some(st) = init_state {
            let expected = [
                expected_state_rows,
                input.batch_size(),
                self.config.hidden_size,
            ];
            if st.h.dims() != expected || st.c.dims() != expected {
                return Err(StanzaError::layer(format!(
                    "HighwayLstm init_state shape mismatch: expected {:?}, got h={} and c={}",
                    expected,
                    st.h.shape(),
                    st.c.shape()
                )));
            }
        }

        let mut curr = input.clone();
        let mut hs: Vec<Tensor> = Vec::with_capacity(self.config.num_layers);
        let mut cs: Vec<Tensor> = Vec::with_capacity(self.config.num_layers);

        for (l, layer) in self.layers.iter().enumerate() {
            if l > 0 && self.config.dropout > 0.0 {
                let dropped = self.drop.forward(curr.data(), mode, rng.as_deref_mut())?;
                curr = curr.with_data(dropped)?;
            }

            let layer_hx = if let Some(st) = init_state {
                let start = l * num_dir;
                Some(LstmState {
                    h: st.h.narrow(0, start, num_dir)?,
                    c: st.c.narrow(0, start, num_dir)?,
                })
            } else {
                None
            };

            let (lstm_out, layer_state) =
                layer
                    .lstm
                    .forward_packed(&curr, layer_hx.as_ref(), mode, rng.as_deref_mut())?;
            hs.push(layer_state.h);
            cs.push(layer_state.c);

            // Additive residual highway gate matching hlstm.py:109:
            // h.data + sigmoid(gate[l](x)) * highway_func(highway[l](x))
            let gate_val = layer.gate.forward(curr.data(), mode)?.sigmoid()?;
            let mut hw_proj = layer.highway.forward(curr.data(), mode)?;
            if let Some(act) = self.config.highway_activation {
                hw_proj = act.forward(&hw_proj)?;
            }
            let combined = lstm_out.data().add(&gate_val.mul(&hw_proj)?)?;
            curr = curr.with_data(combined)?;
        }

        let h_refs: Vec<&Tensor> = hs.iter().collect();
        let c_refs: Vec<&Tensor> = cs.iter().collect();
        let final_state = LstmState {
            h: Tensor::cat(&h_refs, 0)?,
            c: Tensor::cat(&c_refs, 0)?,
        };
        Ok((curr, final_state))
    }

    /// Packs a padded 3-D input tensor, runs [`HighwayLstm::forward_packed`], and unpacks back.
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
                "HighwayLstm::forward_padded_with_lengths expects 3-D input, got shape {}",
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn highway_lstm_is_send_and_sync() {
        assert_send_sync::<HighwayLstmConfig>();
        assert_send_sync::<HighwayLstm>();
    }

    #[test]
    fn highway_lstm_forward_keys_zero_biases_and_backward() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(77);
        let cfg = HighwayLstmConfig::new(5, 4)
            .with_num_layers(2)
            .with_bidirectional(true)
            .with_dropout(0.1)
            .with_rec_dropout(0.1)
            .with_highway_activation(Some(Activation::Tanh));
        let hlstm = HighwayLstm::new(&store.scope("hlstm"), cfg, &mut rng).unwrap();

        // Verify canonical parameter scoping and zero-initialized highway/gate biases.
        assert!(store.contains("hlstm.lstm.0.weight_ih_l0").unwrap());
        assert!(store.contains("hlstm.highway.0.weight").unwrap());
        assert!(store.contains("hlstm.gate.1.bias").unwrap());
        assert_eq!(
            store
                .get("hlstm.highway.0.bias")
                .unwrap()
                .unwrap()
                .as_eval_tensor()
                .to_vec_f32()
                .unwrap(),
            vec![0.0; 8]
        );
        assert_eq!(
            store
                .get("hlstm.gate.1.bias")
                .unwrap()
                .unwrap()
                .as_eval_tensor()
                .to_vec_f32()
                .unwrap(),
            vec![0.0; 8]
        );

        let x = Tensor::from_slice_f32(
            &rng.fill_normal_f32(2 * 4 * 5, 0.0, 0.5).unwrap(),
            [2, 4, 5],
            &dev,
        )
        .unwrap();
        let (out, state) = hlstm
            .forward_padded_with_lengths(&x, &[4, 2], None, ExecutionMode::Train, Some(&mut rng))
            .unwrap();
        assert_eq!(out.dims(), vec![2, 4, 8]);
        assert_eq!(state.h.dims(), vec![4, 2, 4]);

        let grads = out.sum_all().unwrap().backward().unwrap();
        for p in store.trainable_params().unwrap().values() {
            assert!(
                grads.get_by_id(p.tensor_id()).is_some(),
                "missing gradient for {}",
                p.name()
            );
        }
    }
}
