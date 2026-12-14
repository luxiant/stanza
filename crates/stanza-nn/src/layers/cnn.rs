//! 1-D convolution (`Conv1d`) and multi-kernel parallel `TextCnn` block for text classification.

// DD:DQ-123 — Implements PyTorch [out_channels, in_channels/groups, kernel_size] Conv1d and parallel multi-kernel TextCnn.

use stanza_resf_infra::{Result, StanzaError};

use crate::layers::{Activation, Dropout, InitStrategy};
use crate::params::{Param, ParamScope};
use crate::tensor::{DeterministicRng, ExecutionMode, Shape, Tensor};

/// Configuration for [`Conv1d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Conv1dConfig {
    /// Number of input channels (`C_in`).
    pub in_channels: usize,
    /// Number of output channels (`C_out`).
    pub out_channels: usize,
    /// Convolution kernel width (`K >= 1`).
    pub kernel_size: usize,
    /// Stride along the sequence axis (default `1`).
    pub stride: usize,
    /// Zero-padding applied symmetrically to both ends (default `0`).
    pub padding: usize,
    /// Kernel dilation factor (default `1`).
    pub dilation: usize,
    /// Number of blocked channel groups (default `1`).
    pub groups: usize,
    /// Whether to include a learnable `[out_channels]` bias (default `true`).
    pub bias: bool,
}

impl Conv1dConfig {
    /// Creates a [`Conv1dConfig`] with default `stride = 1`, `padding = 0`, `dilation = 1`, `groups = 1`, `bias = true`.
    pub const fn new(in_channels: usize, out_channels: usize, kernel_size: usize) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel_size,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
            bias: true,
        }
    }

    /// Sets the convolution stride.
    pub const fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride;
        self
    }

    /// Sets symmetric zero-padding width.
    pub const fn with_padding(mut self, padding: usize) -> Self {
        self.padding = padding;
        self
    }

    /// Sets dilation factor.
    pub const fn with_dilation(mut self, dilation: usize) -> Self {
        self.dilation = dilation;
        self
    }

    /// Sets group count.
    pub const fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    /// Enables or disables bias.
    pub const fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    /// Validates all convolution hyperparameters, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.out_channels == 0
            || self.kernel_size == 0
            || self.stride == 0
            || self.dilation == 0
            || self.groups == 0
        {
            return Err(StanzaError::layer(format!(
                "Conv1dConfig requires positive channels, kernel_size, stride, dilation, and groups: {self:?}"
            )));
        }
        if !self.in_channels.is_multiple_of(self.groups)
            || !self.out_channels.is_multiple_of(self.groups)
        {
            return Err(StanzaError::layer(format!(
                "Conv1dConfig channels (in={}, out={}) must be divisible by groups ({})",
                self.in_channels, self.out_channels, self.groups
            )));
        }
        Ok(())
    }
}

/// 1-D convolutional layer following PyTorch `[out_channels, in_channels / groups, kernel_size]` layout.
#[derive(Debug, Clone)]
pub struct Conv1d {
    config: Conv1dConfig,
    weight: Param,
    bias: Option<Param>,
}

impl Conv1d {
    /// Creates a [`Conv1d`] layer initialized with PyTorch default uniform bounds
    /// `[-k, k]` where `k = sqrt(groups / (in_channels * kernel_size))`.
    pub fn new(
        scope: &ParamScope,
        config: Conv1dConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let dtype = scope.default_dtype();
        let fan_in = (config.in_channels / config.groups) * config.kernel_size;
        let bound = 1.0 / (fan_in as f64).sqrt();
        let init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        let weight = scope.get_or_init(
            "weight",
            [
                config.out_channels,
                config.in_channels / config.groups,
                config.kernel_size,
            ],
            dtype,
            true,
            |s, dt, d| init.initialize_tensor(s, dt, d, rng),
        )?;
        let bias = if config.bias {
            Some(
                scope.get_or_init("bias", [config.out_channels], dtype, true, |s, dt, d| {
                    init.initialize_tensor(s, dt, d, rng)
                })?,
            )
        } else {
            None
        };
        Ok(Self {
            config,
            weight,
            bias,
        })
    }

    /// Returns the immutable [`Conv1dConfig`].
    pub const fn config(&self) -> &Conv1dConfig {
        &self.config
    }

    /// Returns the weight [`Param`] (`[out_channels, in_channels / groups, kernel_size]`).
    pub fn weight(&self) -> &Param {
        &self.weight
    }

    /// Returns the optional bias [`Param`] (`[out_channels]`).
    pub fn bias(&self) -> Option<&Param> {
        self.bias.as_ref()
    }

    /// Applies 1-D convolution to an input tensor of shape `[N, in_channels, L]`.
    pub fn forward(&self, input: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        let dims = input.dims();
        if dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "Conv1d expects 3-D input [N, C_in, L], got shape {}",
                input.shape()
            )));
        }
        let (_batch, channels, length) = (dims[0], dims[1], dims[2]);
        if channels != self.config.in_channels {
            return Err(StanzaError::layer(format!(
                "Conv1d input channels mismatch: expected {}, got {channels}",
                self.config.in_channels
            )));
        }
        let effective_kernel = self.config.dilation * (self.config.kernel_size - 1) + 1;
        let padded_len = length + 2 * self.config.padding;
        if padded_len < effective_kernel {
            return Err(StanzaError::layer(format!(
                "Conv1d padded length ({padded_len}) is shorter than effective kernel size ({effective_kernel})"
            )));
        }
        if !input.device().same_device(&self.weight.device()) {
            return Err(StanzaError::device(
                "Conv1d input device does not match weight device",
            ));
        }

        let w = match mode {
            ExecutionMode::Eval => self.weight.as_eval_tensor(),
            ExecutionMode::Train => self.weight.as_tensor(),
        };
        let mut out = input.conv1d(
            &w,
            self.config.padding,
            self.config.stride,
            self.config.dilation,
            self.config.groups,
        )?;
        if let Some(b_param) = &self.bias {
            let b = match mode {
                ExecutionMode::Eval => b_param.as_eval_tensor(),
                ExecutionMode::Train => b_param.as_tensor(),
            };
            let b_3d = b.reshape([1, self.config.out_channels, 1])?;
            out = out.broadcast_add(&b_3d)?;
        }
        Ok(out)
    }
}

/// Configuration for multi-kernel parallel [`TextCnn`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TextCnnConfig {
    /// Input embedding dimensionality per token.
    pub in_channels: usize,
    /// Output filters per kernel width.
    pub num_filters: usize,
    /// Parallel n-gram kernel widths (e.g., `[3, 4, 5]`; must be non-empty and all `>= 1`).
    pub kernel_sizes: Vec<usize>,
    /// Nonlinearity applied after each convolution (default [`Activation::Relu`]).
    pub activation: Activation,
    /// Dropout applied to concatenated max-pooled features (default `0.0`).
    pub dropout: f64,
    /// When `true`, automatically right-pads sequences shorter than `max(kernel_sizes)` with zeros (default `false`).
    pub pad_short_sequences: bool,
}

impl TextCnnConfig {
    /// Creates a [`TextCnnConfig`] with `ReLU`, `dropout = 0.0`, and `pad_short_sequences = false`.
    pub fn new(in_channels: usize, num_filters: usize, kernel_sizes: Vec<usize>) -> Self {
        Self {
            in_channels,
            num_filters,
            kernel_sizes,
            activation: Activation::Relu,
            dropout: 0.0,
            pad_short_sequences: false,
        }
    }

    /// Sets the activation applied after each convolution.
    pub const fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// Sets dropout probability applied after pooling.
    pub const fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    /// Controls automatic zero-padding for sequences shorter than the widest kernel.
    pub const fn with_pad_short_sequences(mut self, pad: bool) -> Self {
        self.pad_short_sequences = pad;
        self
    }

    /// Returns total concatenated output dimensionality (`num_filters * kernel_sizes.len()`).
    pub fn output_dim(&self) -> usize {
        self.num_filters * self.kernel_sizes.len()
    }

    /// Validates configuration invariants, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0 || self.num_filters == 0 {
            return Err(StanzaError::layer(format!(
                "TextCnnConfig requires positive in_channels and num_filters, got ({}, {})",
                self.in_channels, self.num_filters
            )));
        }
        if self.kernel_sizes.is_empty() || self.kernel_sizes.contains(&0) {
            return Err(StanzaError::layer(format!(
                "TextCnnConfig requires non-empty positive kernel_sizes, got {:?}",
                self.kernel_sizes
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "TextCnnConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        Ok(())
    }
}

/// Multi-kernel parallel 1-D CNN with max-over-time pooling (`TextCnn`, Yoon Kim / Stanza `CNNClassifier`).
#[derive(Debug, Clone)]
pub struct TextCnn {
    config: TextCnnConfig,
    convs: Vec<Conv1d>,
    dropout: Dropout,
}

impl TextCnn {
    /// Creates a [`TextCnn`] registering parallel convolutions under `convs.{i}`.
    pub fn new(
        scope: &ParamScope,
        config: TextCnnConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let convs_scope = scope.push("convs");
        let mut convs = Vec::with_capacity(config.kernel_sizes.len());
        for (i, &k) in config.kernel_sizes.iter().enumerate() {
            let conv = Conv1d::new(
                &convs_scope.push(&i.to_string()),
                Conv1dConfig::new(config.in_channels, config.num_filters, k),
                rng,
            )?;
            convs.push(conv);
        }
        let dropout = Dropout::new(config.dropout)?;
        Ok(Self {
            config,
            convs,
            dropout,
        })
    }

    /// Returns the immutable [`TextCnnConfig`].
    pub fn config(&self) -> &TextCnnConfig {
        &self.config
    }

    /// Returns the total concatenated feature dimension (`num_filters * kernel_sizes.len()`).
    pub fn output_dim(&self) -> usize {
        self.config.output_dim()
    }

    /// Applies parallel 1-D convolutions and max-over-time pooling to `[B, T, in_channels]`,
    /// returning `[B, output_dim]`.
    pub fn forward(
        &self,
        input: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dims = input.dims();
        if dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "TextCnn expects 3-D input [B, T, in_channels], got shape {}",
                input.shape()
            )));
        }
        let (batch, seq_len, feat_dim) = (dims[0], dims[1], dims[2]);
        if feat_dim != self.config.in_channels {
            return Err(StanzaError::layer(format!(
                "TextCnn input feature mismatch: expected {}, got {feat_dim}",
                self.config.in_channels
            )));
        }
        let max_k = self.config.kernel_sizes.iter().copied().max().unwrap_or(1);
        let seq_input = if seq_len < max_k {
            if self.config.pad_short_sequences {
                let pad = Tensor::zeros(
                    Shape::new([batch, max_k - seq_len, feat_dim]),
                    input.dtype(),
                    &input.device(),
                )?;
                Tensor::cat(&[input, &pad], 1)?
            } else {
                return Err(StanzaError::layer(format!(
                    "TextCnn sequence length ({seq_len}) is shorter than max kernel size ({max_k})"
                )));
            }
        } else {
            input.clone()
        };

        // [B, T, C_in] -> [B, C_in, T]
        let ncl = seq_input.transpose(1, 2)?.contiguous()?;
        let mut pooled: Vec<Tensor> = Vec::with_capacity(self.convs.len());
        for conv in &self.convs {
            let conv_out = conv.forward(&ncl, mode)?;
            let activated = self.config.activation.forward(&conv_out)?;
            let max_t = activated.max_dim(2)?; // [B, num_filters]
            pooled.push(max_t);
        }
        let refs: Vec<&Tensor> = pooled.iter().collect();
        let concat = Tensor::cat(&refs, 1)?;
        self.dropout.forward(&concat, mode, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn cnn_types_are_send_and_sync() {
        assert_send_sync::<Conv1dConfig>();
        assert_send_sync::<Conv1d>();
        assert_send_sync::<TextCnnConfig>();
        assert_send_sync::<TextCnn>();
    }

    #[test]
    fn conv1d_exact_values_and_text_cnn_forward_backward() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(88);

        // Exact Conv1d check: in_channels=1, out_channels=1, kernel_size=2, weights=[1, 2], bias=0.5
        let conv = Conv1d::new(&store.scope("c1"), Conv1dConfig::new(1, 1, 2), &mut rng).unwrap();
        conv.weight()
            .set(&Tensor::from_slice_f32(&[1.0, 2.0], [1, 1, 2], &dev).unwrap())
            .unwrap();
        conv.bias()
            .unwrap()
            .set(&Tensor::from_slice_f32(&[0.5], [1], &dev).unwrap())
            .unwrap();
        let x = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [1, 1, 4], &dev).unwrap();
        let y = conv.forward(&x, ExecutionMode::Train).unwrap();
        assert_eq!(y.dims(), vec![1, 1, 3]);
        // [1*1 + 2*2 + 0.5, 1*2 + 2*3 + 0.5, 1*3 + 2*4 + 0.5] = [5.5, 8.5, 11.5]
        assert_eq!(y.to_vec_f32().unwrap(), vec![5.5, 8.5, 11.5]);

        // TextCnn multi-kernel [2, 3] forward & backward.
        let cnn_store = ParamStore::new(dev.clone(), DType::F32);
        let cfg = TextCnnConfig::new(4, 3, vec![2, 3]).with_dropout(0.1);
        let cnn = TextCnn::new(&cnn_store.scope("textcnn"), cfg, &mut rng).unwrap();
        assert_eq!(cnn.output_dim(), 6);

        let seq = Tensor::from_slice_f32(
            &rng.fill_normal_f32(2 * 5 * 4, 0.0, 0.5).unwrap(),
            [2, 5, 4],
            &dev,
        )
        .unwrap();
        let out = cnn
            .forward(&seq, ExecutionMode::Train, Some(&mut rng))
            .unwrap();
        assert_eq!(out.dims(), vec![2, 6]);
        let grads = out.sum_all().unwrap().backward().unwrap();
        assert!(
            grads
                .get_by_id(
                    cnn_store
                        .get("textcnn.convs.0.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );
        assert!(
            grads
                .get_by_id(
                    cnn_store
                        .get("textcnn.convs.1.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );

        // Short sequence rejected unless pad_short_sequences == true.
        let short_seq = Tensor::zeros([2, 2, 4], DType::F32, &dev).unwrap();
        assert_eq!(
            cnn.forward(&short_seq, ExecutionMode::Eval, None)
                .unwrap_err()
                .code(),
            "E404"
        );
        assert_eq!(
            TextCnnConfig::new(4, 3, vec![0])
                .validate()
                .unwrap_err()
                .code(),
            "E404"
        );
    }
}
