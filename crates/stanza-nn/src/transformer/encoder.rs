//! Built-in BERT/RoBERTa-compatible [`TransformerEncoder`], pluggable [`SubwordTokenizer`]
//! boundary with offline [`VocabSubwordTokenizer`], and [`TransformerEmbedder`] implementing
//! [`ContextualEmbedder`].
//!
//! Constructed purely from `stanza-nn` foundation layers (`Embedding`, `Linear`, `LayerNorm`,
//! `Activation`, `Dropout`) with zero external tokenizer or transformer crates (`DQ-129`).
//! Registers canonical Hugging Face BERT/RoBERTa `state_dict` parameter paths:
//! `embeddings.{word_embeddings, position_embeddings, token_type_embeddings, LayerNorm}` and
//! `encoder.layer.{i}.{attention.self.{query, key, value}, attention.output.{dense, LayerNorm},
//! intermediate.dense, output.{dense, LayerNorm}}`.

// DD:DQ-129 — Implements pure-adapter TransformerEncoder (BERT/RoBERTa state_dict paths), pluggable SubwordTokenizer, and TransformerEmbedder.
// DD:DQ-130 — Supports attaching, merging, and unmerging LoRA adapters on target projections inside TransformerEncoder.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_infra::{Result, StanzaError};

use crate::device::ComputeDevice;
use crate::layers::{Activation, Dropout, Embedding, InitStrategy, LayerNorm, Linear};
use crate::params::ParamScope;
use crate::tensor::{DeterministicRng, ExecutionMode, Shape, Tensor};
use crate::transformer::lora::{LoraConfig, LoraLinear};
use crate::transformer::pooling::{
    ContextualEmbedder, LayerMix, SlidingWindowConfig, SubwordBatch, SubwordPoolingStrategy,
    merge_window_embeddings, pool_subwords_to_words, split_into_windows,
};

const ATTN_MASK_NEG_INF: f64 = -1e9;

/// Configuration for [`TransformerEncoder`] matching BERT / RoBERTa encoder architectures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TransformerConfig {
    /// Subword vocabulary size.
    pub vocab_size: usize,
    /// Model hidden dimensionality (`H`, divisible by `num_attention_heads`).
    pub hidden_size: usize,
    /// Number of stacked transformer encoder layers.
    pub num_hidden_layers: usize,
    /// Number of self-attention heads per layer.
    pub num_attention_heads: usize,
    /// Feed-forward intermediate projection width (typically `4 * hidden_size`).
    pub intermediate_size: usize,
    /// Maximum supported position embedding index.
    pub max_position_embeddings: usize,
    /// Number of token-type / segment embeddings (default `2` for BERT; `1` for RoBERTa).
    pub type_vocab_size: usize,
    /// LayerNorm stability epsilon (default `1e-12`).
    pub layer_norm_eps: f64,
    /// Hidden dropout probability in `[0.0, 1.0)` (default `0.1`).
    pub hidden_dropout_prob: f64,
    /// Attention weight dropout probability in `[0.0, 1.0)` (default `0.1`).
    pub attention_probs_dropout_prob: f64,
    /// Feed-forward intermediate activation (default [`Activation::Gelu`]).
    pub hidden_act: Activation,
    /// Padding token ID (default `0`).
    pub pad_token_id: usize,
    /// Positional index offset (`0` for BERT, `pad_token_id + 1` for RoBERTa; default `0`).
    pub position_offset: usize,
}

impl TransformerConfig {
    /// Creates a [`TransformerConfig`] with standard BERT defaults (`type_vocab_size = 2`,
    /// `layer_norm_eps = 1e-12`, `GELU`, `dropout = 0.1`, `pad_token_id = 0`).
    pub fn new(
        vocab_size: usize,
        hidden_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        intermediate_size: usize,
        max_position_embeddings: usize,
    ) -> Self {
        Self {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            max_position_embeddings,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            hidden_dropout_prob: 0.1,
            attention_probs_dropout_prob: 0.1,
            hidden_act: Activation::Gelu,
            pad_token_id: 0,
            position_offset: 0,
        }
    }

    /// Sets `type_vocab_size`.
    pub const fn with_type_vocab_size(mut self, type_vocab_size: usize) -> Self {
        self.type_vocab_size = type_vocab_size;
        self
    }

    /// Sets `layer_norm_eps`.
    pub const fn with_layer_norm_eps(mut self, eps: f64) -> Self {
        self.layer_norm_eps = eps;
        self
    }

    /// Sets `hidden_dropout_prob`.
    pub const fn with_hidden_dropout_prob(mut self, prob: f64) -> Self {
        self.hidden_dropout_prob = prob;
        self
    }

    /// Sets `attention_probs_dropout_prob`.
    pub const fn with_attention_probs_dropout_prob(mut self, prob: f64) -> Self {
        self.attention_probs_dropout_prob = prob;
        self
    }

    /// Sets feed-forward activation.
    pub const fn with_hidden_act(mut self, act: Activation) -> Self {
        self.hidden_act = act;
        self
    }

    /// Sets `pad_token_id`.
    pub const fn with_pad_token_id(mut self, pad_token_id: usize) -> Self {
        self.pad_token_id = pad_token_id;
        self
    }

    /// Sets `position_offset` (e.g., `2` for RoBERTa).
    pub const fn with_position_offset(mut self, position_offset: usize) -> Self {
        self.position_offset = position_offset;
        self
    }

    /// Returns per-head dimension (`hidden_size / num_attention_heads`).
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Validates all transformer configuration invariants, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.intermediate_size == 0
            || self.max_position_embeddings == 0
            || self.type_vocab_size == 0
        {
            return Err(StanzaError::layer(
                "TransformerConfig requires all structural dimensions to be positive",
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(StanzaError::layer(format!(
                "TransformerConfig hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.pad_token_id >= self.vocab_size {
            return Err(StanzaError::layer(format!(
                "TransformerConfig pad_token_id ({}) out of bounds for vocab_size ({})",
                self.pad_token_id, self.vocab_size
            )));
        }
        if self.position_offset >= self.max_position_embeddings {
            return Err(StanzaError::layer(format!(
                "TransformerConfig position_offset ({}) must be < max_position_embeddings ({})",
                self.position_offset, self.max_position_embeddings
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(StanzaError::layer(format!(
                "TransformerConfig layer_norm_eps must be finite and > 0.0, got {}",
                self.layer_norm_eps
            )));
        }
        if !self.hidden_dropout_prob.is_finite() || !(0.0..1.0).contains(&self.hidden_dropout_prob)
        {
            return Err(StanzaError::layer(format!(
                "TransformerConfig hidden_dropout_prob must be in [0.0, 1.0), got {}",
                self.hidden_dropout_prob
            )));
        }
        if !self.attention_probs_dropout_prob.is_finite()
            || !(0.0..1.0).contains(&self.attention_probs_dropout_prob)
        {
            return Err(StanzaError::layer(format!(
                "TransformerConfig attention_probs_dropout_prob must be in [0.0, 1.0), got {}",
                self.attention_probs_dropout_prob
            )));
        }
        Ok(())
    }
}

/// Internal projection supporting transparent LoRA attachment without altering forward signatures.
#[derive(Debug, Clone)]
enum Projection {
    Linear(Linear),
    Lora(LoraLinear),
}

impl Projection {
    fn forward(
        &self,
        input: &Tensor,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        match self {
            Self::Linear(lin) => lin.forward(input, mode),
            Self::Lora(lora) => lora.forward(input, mode, rng),
        }
    }

    fn attach_lora(
        &mut self,
        scope: &ParamScope,
        config: &LoraConfig,
        rng: &mut DeterministicRng,
    ) -> Result<bool> {
        match self {
            Self::Linear(lin) => {
                let adapted = LoraLinear::from_linear(lin.clone(), scope, config, rng)?;
                *self = Self::Lora(adapted);
                Ok(true)
            }
            Self::Lora(_) => Ok(false),
        }
    }

    fn merge_lora(&self) -> Result<bool> {
        match self {
            Self::Linear(_) => Ok(false),
            Self::Lora(lora) => {
                lora.merge_weights()?;
                Ok(true)
            }
        }
    }

    fn unmerge_lora(&self) -> Result<bool> {
        match self {
            Self::Linear(_) => Ok(false),
            Self::Lora(lora) => {
                lora.unmerge_weights()?;
                Ok(true)
            }
        }
    }
}

/// BERT/RoBERTa input embedding sum (`word_embeddings + position_embeddings + token_type_embeddings`,
/// followed by `LayerNorm` and `Dropout`).
#[derive(Debug, Clone)]
pub struct TransformerEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: LayerNorm,
    dropout: Dropout,
    max_position_embeddings: usize,
    position_offset: usize,
}

impl TransformerEmbeddings {
    /// Creates [`TransformerEmbeddings`] under `scope` (`word_embeddings`, `position_embeddings`,
    /// `token_type_embeddings`, `LayerNorm`).
    pub fn new(
        scope: &ParamScope,
        config: &TransformerConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let init = InitStrategy::Normal {
            mean: 0.0,
            std: 0.02,
        };
        let word_embeddings = Embedding::new_with_init(
            &scope.push("word_embeddings"),
            config.vocab_size,
            config.hidden_size,
            Some(config.pad_token_id),
            init,
            rng,
        )?;
        let position_embeddings = Embedding::new_with_init(
            &scope.push("position_embeddings"),
            config.max_position_embeddings,
            config.hidden_size,
            None,
            init,
            rng,
        )?;
        let token_type_embeddings = Embedding::new_with_init(
            &scope.push("token_type_embeddings"),
            config.type_vocab_size,
            config.hidden_size,
            None,
            init,
            rng,
        )?;
        let layer_norm = LayerNorm::new(
            &scope.push("LayerNorm"),
            config.hidden_size,
            config.layer_norm_eps,
            true,
        )?;
        let dropout = Dropout::new(config.hidden_dropout_prob)?;
        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            layer_norm,
            dropout,
            max_position_embeddings: config.max_position_embeddings,
            position_offset: config.position_offset,
        })
    }

    /// Computes normalized, dropped embeddings `[B, S, H]` for `batch`.
    pub fn forward(
        &self,
        batch: &SubwordBatch,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let batch_size = batch.batch_size();
        let seq_len = batch.seq_len();
        if self.position_offset + seq_len > self.max_position_embeddings {
            return Err(StanzaError::layer(format!(
                "TransformerEmbeddings sequence length {seq_len} (offset {}) exceeds max_position_embeddings {}",
                self.position_offset, self.max_position_embeddings
            )));
        }
        let dev = batch.device();

        let word_emb = self.word_embeddings.forward(&batch.input_ids, mode)?;
        let pos_ids: Vec<u32> = (0..seq_len)
            .map(|p| (self.position_offset + p) as u32)
            .collect();
        let pos_tensor = Tensor::from_slice_u32(&pos_ids, [1, seq_len], &dev)?;
        let pos_emb = self.position_embeddings.forward(&pos_tensor, mode)?;

        let tti_emb = if let Some(tti) = &batch.token_type_ids {
            self.token_type_embeddings.forward(tti, mode)?
        } else {
            let zeros = Tensor::zeros([batch_size, seq_len], crate::device::DType::U32, &dev)?;
            self.token_type_embeddings.forward(&zeros, mode)?
        };

        let summed = word_emb.broadcast_add(&pos_emb)?.add(&tti_emb)?;
        let normed = self.layer_norm.forward(&summed, mode)?;
        self.dropout.forward(&normed, mode, rng)
    }
}

/// Multi-head scaled dot-product self-attention with post-norm residual output projection
/// (`self.{query, key, value}`, `output.{dense, LayerNorm}`).
#[derive(Debug, Clone)]
pub struct MultiHeadSelfAttention {
    num_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    query: Projection,
    key: Projection,
    value: Projection,
    attn_dropout: Dropout,
    out_dense: Projection,
    out_dropout: Dropout,
    out_layer_norm: LayerNorm,
}

impl MultiHeadSelfAttention {
    /// Creates [`MultiHeadSelfAttention`] under `scope` matching BERT `attention.*` parameter keys.
    pub fn new(
        scope: &ParamScope,
        config: &TransformerConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let self_scope = scope.push("self");
        let out_scope = scope.push("output");
        let query = Projection::Linear(Linear::new(
            &self_scope.push("query"),
            config.hidden_size,
            config.hidden_size,
            true,
            rng,
        )?);
        let key = Projection::Linear(Linear::new(
            &self_scope.push("key"),
            config.hidden_size,
            config.hidden_size,
            true,
            rng,
        )?);
        let value = Projection::Linear(Linear::new(
            &self_scope.push("value"),
            config.hidden_size,
            config.hidden_size,
            true,
            rng,
        )?);
        let attn_dropout = Dropout::new(config.attention_probs_dropout_prob)?;
        let out_dense = Projection::Linear(Linear::new(
            &out_scope.push("dense"),
            config.hidden_size,
            config.hidden_size,
            true,
            rng,
        )?);
        let out_dropout = Dropout::new(config.hidden_dropout_prob)?;
        let out_layer_norm = LayerNorm::new(
            &out_scope.push("LayerNorm"),
            config.hidden_size,
            config.layer_norm_eps,
            true,
        )?;
        Ok(Self {
            num_heads: config.num_attention_heads,
            head_dim: config.head_dim(),
            hidden_size: config.hidden_size,
            query,
            key,
            value,
            attn_dropout,
            out_dense,
            out_dropout,
            out_layer_norm,
        })
    }

    /// Runs multi-head self-attention + residual `LayerNorm` on `hidden` (`[B, S, H]`).
    ///
    /// `additive_mask` is an optional floating-point additive bias `[B, 1, 1, S]` (`0.0` for valid,
    /// negative large constant for padding).
    pub fn forward(
        &self,
        hidden: &Tensor,
        additive_mask: Option<&Tensor>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dims = hidden.dims();
        if dims.len() != 3 || dims[2] != self.hidden_size {
            return Err(StanzaError::layer(format!(
                "MultiHeadSelfAttention expects [B, S, {}], got {}",
                self.hidden_size,
                hidden.shape()
            )));
        }
        let (batch, seq_len, _) = (dims[0], dims[1], dims[2]);

        let q = self.query.forward(hidden, mode, rng.as_deref_mut())?;
        let k = self.key.forward(hidden, mode, rng.as_deref_mut())?;
        let v = self.value.forward(hidden, mode, rng.as_deref_mut())?;

        // [B, S, H] -> [B, num_heads, S, head_dim]
        let q = q
            .reshape([batch, seq_len, self.num_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape([batch, seq_len, self.num_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape([batch, seq_len, self.num_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .affine(scale, 0.0)?;
        if let Some(mask) = additive_mask {
            scores = scores.broadcast_add(mask)?;
        }
        let probs = scores.softmax(3)?;
        let probs = self
            .attn_dropout
            .forward(&probs, mode, rng.as_deref_mut())?;

        let ctx = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape([
            batch,
            seq_len,
            self.hidden_size,
        ])?;

        let projected = self.out_dense.forward(&ctx, mode, rng.as_deref_mut())?;
        let projected = self.out_dropout.forward(&projected, mode, rng)?;
        self.out_layer_norm.forward(&projected.add(hidden)?, mode)
    }

    fn attach_lora(
        &mut self,
        attn_scope: &ParamScope,
        layer_prefix: &str,
        config: &LoraConfig,
        rng: &mut DeterministicRng,
    ) -> Result<usize> {
        let mut count = 0usize;
        let self_scope = attn_scope.push("self");
        if config.matches_target(&format!("{layer_prefix}.attention.self.query"))
            && self
                .query
                .attach_lora(&self_scope.push("query"), config, rng)?
        {
            count += 1;
        }
        if config.matches_target(&format!("{layer_prefix}.attention.self.key"))
            && self.key.attach_lora(&self_scope.push("key"), config, rng)?
        {
            count += 1;
        }
        if config.matches_target(&format!("{layer_prefix}.attention.self.value"))
            && self
                .value
                .attach_lora(&self_scope.push("value"), config, rng)?
        {
            count += 1;
        }
        if config.matches_target(&format!("{layer_prefix}.attention.output.dense"))
            && self
                .out_dense
                .attach_lora(&attn_scope.push("output").push("dense"), config, rng)?
        {
            count += 1;
        }
        Ok(count)
    }

    fn merge_lora(&self) -> Result<usize> {
        let mut count = 0usize;
        for proj in [&self.query, &self.key, &self.value, &self.out_dense] {
            if proj.merge_lora()? {
                count += 1;
            }
        }
        Ok(count)
    }

    fn unmerge_lora(&self) -> Result<usize> {
        let mut count = 0usize;
        for proj in [&self.query, &self.key, &self.value, &self.out_dense] {
            if proj.unmerge_lora()? {
                count += 1;
            }
        }
        Ok(count)
    }
}

/// Single BERT/RoBERTa transformer encoder block (`attention`, `intermediate.dense`,
/// `output.{dense, LayerNorm}`).
#[derive(Debug, Clone)]
pub struct TransformerEncoderLayer {
    attention: MultiHeadSelfAttention,
    intermediate_dense: Projection,
    hidden_act: Activation,
    output_dense: Projection,
    output_dropout: Dropout,
    output_layer_norm: LayerNorm,
}

impl TransformerEncoderLayer {
    /// Creates a [`TransformerEncoderLayer`] under `scope` matching BERT `encoder.layer.{i}.*` keys.
    pub fn new(
        scope: &ParamScope,
        config: &TransformerConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let attention = MultiHeadSelfAttention::new(&scope.push("attention"), config, rng)?;
        let intermediate_dense = Projection::Linear(Linear::new(
            &scope.push("intermediate").push("dense"),
            config.hidden_size,
            config.intermediate_size,
            true,
            rng,
        )?);
        let out_scope = scope.push("output");
        let output_dense = Projection::Linear(Linear::new(
            &out_scope.push("dense"),
            config.intermediate_size,
            config.hidden_size,
            true,
            rng,
        )?);
        let output_dropout = Dropout::new(config.hidden_dropout_prob)?;
        let output_layer_norm = LayerNorm::new(
            &out_scope.push("LayerNorm"),
            config.hidden_size,
            config.layer_norm_eps,
            true,
        )?;
        Ok(Self {
            attention,
            intermediate_dense,
            hidden_act: config.hidden_act,
            output_dense,
            output_dropout,
            output_layer_norm,
        })
    }

    /// Runs self-attention and feed-forward residual sub-layers on `hidden` (`[B, S, H]`).
    pub fn forward(
        &self,
        hidden: &Tensor,
        additive_mask: Option<&Tensor>,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let attn_out = self
            .attention
            .forward(hidden, additive_mask, mode, rng.as_deref_mut())?;
        let inter = self
            .intermediate_dense
            .forward(&attn_out, mode, rng.as_deref_mut())?;
        let inter = self.hidden_act.forward(&inter)?;
        let ffn_out = self
            .output_dense
            .forward(&inter, mode, rng.as_deref_mut())?;
        let ffn_out = self.output_dropout.forward(&ffn_out, mode, rng)?;
        self.output_layer_norm
            .forward(&ffn_out.add(&attn_out)?, mode)
    }

    fn attach_lora(
        &mut self,
        layer_scope: &ParamScope,
        layer_idx: usize,
        config: &LoraConfig,
        rng: &mut DeterministicRng,
    ) -> Result<usize> {
        let prefix = format!("encoder.layer.{layer_idx}");
        let mut count =
            self.attention
                .attach_lora(&layer_scope.push("attention"), &prefix, config, rng)?;
        if config.matches_target(&format!("{prefix}.intermediate.dense"))
            && self.intermediate_dense.attach_lora(
                &layer_scope.push("intermediate").push("dense"),
                config,
                rng,
            )?
        {
            count += 1;
        }
        if config.matches_target(&format!("{prefix}.output.dense"))
            && self.output_dense.attach_lora(
                &layer_scope.push("output").push("dense"),
                config,
                rng,
            )?
        {
            count += 1;
        }
        Ok(count)
    }

    fn merge_lora(&self) -> Result<usize> {
        let mut count = self.attention.merge_lora()?;
        if self.intermediate_dense.merge_lora()? {
            count += 1;
        }
        if self.output_dense.merge_lora()? {
            count += 1;
        }
        Ok(count)
    }

    fn unmerge_lora(&self) -> Result<usize> {
        let mut count = self.attention.unmerge_lora()?;
        if self.intermediate_dense.unmerge_lora()? {
            count += 1;
        }
        if self.output_dense.unmerge_lora()? {
            count += 1;
        }
        Ok(count)
    }
}

/// Complete BERT/RoBERTa-style Transformer encoder stack with all-layer hidden state output,
/// full autograd fine-tuning support, and in-place LoRA adapter attachment/merging.
#[derive(Debug, Clone)]
pub struct TransformerEncoder {
    config: TransformerConfig,
    embeddings: TransformerEmbeddings,
    layers: Vec<TransformerEncoderLayer>,
    device: ComputeDevice,
}

impl TransformerEncoder {
    /// Creates a [`TransformerEncoder`] under `scope` matching canonical Hugging Face BERT/RoBERTa keys.
    pub fn new(
        scope: &ParamScope,
        config: TransformerConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        // DD:DQ-129 — Registers canonical BERT/RoBERTa embeddings.* and encoder.layer.{i}.* parameter paths.
        config.validate()?;
        let embeddings = TransformerEmbeddings::new(&scope.push("embeddings"), &config, rng)?;
        let layers_scope = scope.push("encoder").push("layer");
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(TransformerEncoderLayer::new(
                &layers_scope.push(&i.to_string()),
                &config,
                rng,
            )?);
        }
        Ok(Self {
            config,
            embeddings,
            layers,
            device: scope.device().clone(),
        })
    }

    /// Returns the immutable [`TransformerConfig`].
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    /// Returns the compute device hosting this encoder's parameters.
    pub fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Attaches LoRA adapters to every linear projection matching `config.target_modules`,
    /// returning the total number of adapted projections.
    pub fn attach_lora(
        &mut self,
        scope: &ParamScope,
        config: &LoraConfig,
        rng: &mut DeterministicRng,
    ) -> Result<usize> {
        // DD:DQ-130 — Attaches LoRA adapters to matched projections under encoder.layer.{i}.*.
        config.validate()?;
        let layers_scope = scope.push("encoder").push("layer");
        let mut total = 0usize;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            total += layer.attach_lora(&layers_scope.push(&i.to_string()), i, config, rng)?;
        }
        Ok(total)
    }

    /// Merges all attached LoRA adapters into their base linear weights for zero-overhead inference,
    /// returning the count of merged projections.
    pub fn merge_lora(&self) -> Result<usize> {
        let mut total = 0usize;
        for layer in &self.layers {
            total += layer.merge_lora()?;
        }
        Ok(total)
    }

    /// Unmerges all attached LoRA adapters back out of their base linear weights,
    /// returning the count of unmerged projections.
    pub fn unmerge_lora(&self) -> Result<usize> {
        let mut total = 0usize;
        for layer in &self.layers {
            total += layer.unmerge_lora()?;
        }
        Ok(total)
    }

    /// Runs the encoder and returns all `num_hidden_layers + 1` hidden states
    /// (`[embedding_output, layer_0, ..., layer_{L-1}]`), each of shape `[B, S, H]`.
    pub fn forward_all_layers(
        &self,
        batch: &SubwordBatch,
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<Tensor>> {
        if !batch.device().same_device(&self.device) {
            return Err(StanzaError::device(format!(
                "TransformerEncoder input device {} does not match parameter device {}",
                batch.device(),
                self.device
            )));
        }

        let mut hidden = self.embeddings.forward(batch, mode, rng.as_deref_mut())?;
        let dtype = hidden.dtype();
        let batch_size = batch.batch_size();
        let seq_len = batch.seq_len();

        // Build additive attention mask [B, 1, 1, S]: 0.0 for attention_mask != 0, -1e9 for padding (0).
        let zero_mask = Tensor::zeros(
            batch.attention_mask.shape(),
            batch.attention_mask.dtype(),
            &self.device,
        )?;
        let valid_u8 = batch.attention_mask.ne(&zero_mask)?;
        let valid_f = valid_u8.to_dtype(dtype)?;
        let pad_f = valid_f.affine(-1.0, 1.0)?;
        let additive_mask = pad_f
            .affine(ATTN_MASK_NEG_INF, 0.0)?
            .reshape([batch_size, 1, 1, seq_len])?;

        let mut all_layers = Vec::with_capacity(self.layers.len() + 1);
        all_layers.push(hidden.clone());
        for layer in &self.layers {
            hidden = layer.forward(&hidden, Some(&additive_mask), mode, rng.as_deref_mut())?;
            all_layers.push(hidden.clone());
        }
        Ok(all_layers)
    }

    /// Runs the encoder and returns the top layer hidden state `[B, S, H]`.
    pub fn forward(
        &self,
        batch: &SubwordBatch,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let mut layers = self.forward_all_layers(batch, mode, rng)?;
        layers
            .pop()
            .ok_or_else(|| StanzaError::layer("TransformerEncoder produced zero layer outputs"))
    }
}

/// Output of [`SubwordTokenizer::tokenize_sentence`]: flat subword IDs and per-word index spans.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TokenizedSentence {
    /// Subword token IDs (including optional `[CLS]` / `[SEP]` delimiters).
    pub input_ids: Vec<u32>,
    /// Index range inside `input_ids` corresponding to each original word.
    pub word_spans: Vec<Range<usize>>,
}

/// Pluggable, object-safe subword tokenizer boundary isolating `stanza-nn` from third-party
/// tokenizer crates (`DQ-129`).
pub trait SubwordTokenizer: Send + Sync {
    /// Converts a single pre-tokenized sentence into subword token IDs and word-to-subword spans.
    fn tokenize_sentence(&self, words: &[String]) -> Result<TokenizedSentence>;

    /// Returns the padding token ID used when batching variable-length subword sequences.
    fn pad_token_id(&self) -> u32;

    /// Returns the optional start-of-sequence (`[CLS]` / `<s>`) token ID.
    fn cls_token_id(&self) -> Option<u32> {
        None
    }

    /// Returns the optional end-of-sequence (`[SEP]` / `</s>`) token ID.
    fn sep_token_id(&self) -> Option<u32> {
        None
    }
}

/// Pure-Rust offline reference [`SubwordTokenizer`] backed by a deterministic `BTreeMap`
/// vocabulary with greedy WordPiece-style prefix matching (`##` continuation fallback).
#[derive(Debug, Clone)]
pub struct VocabSubwordTokenizer {
    vocab: BTreeMap<String, u32>,
    unk_id: u32,
    pad_id: u32,
    cls_id: Option<u32>,
    sep_id: Option<u32>,
    continuation_prefix: String,
    lowercase: bool,
}

impl VocabSubwordTokenizer {
    /// Creates a [`VocabSubwordTokenizer`] from an ordered token list (`id = index`).
    pub fn from_tokens<I, S>(tokens: I, pad_id: u32, unk_id: u32) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut vocab = BTreeMap::new();
        let mut count = 0usize;
        for (idx, tok) in tokens.into_iter().enumerate() {
            vocab.insert(tok.into(), idx as u32);
            count += 1;
        }
        if count == 0 {
            return Err(StanzaError::layer(
                "VocabSubwordTokenizer requires a non-empty vocabulary",
            ));
        }
        if (pad_id as usize) >= count || (unk_id as usize) >= count {
            return Err(StanzaError::layer(format!(
                "VocabSubwordTokenizer pad_id ({pad_id}) or unk_id ({unk_id}) out of bounds for vocab size {count}"
            )));
        }
        let cls_id = vocab.get("[CLS]").or_else(|| vocab.get("<s>")).copied();
        let sep_id = vocab.get("[SEP]").or_else(|| vocab.get("</s>")).copied();
        Ok(Self {
            vocab,
            unk_id,
            pad_id,
            cls_id,
            sep_id,
            continuation_prefix: "##".to_string(),
            lowercase: false,
        })
    }

    /// Enables or disables lowercase folding prior to subword matching.
    pub const fn with_lowercase(mut self, lowercase: bool) -> Self {
        self.lowercase = lowercase;
        self
    }

    /// Sets explicit `[CLS]` and `[SEP]` token IDs.
    pub const fn with_cls_sep(mut self, cls_id: Option<u32>, sep_id: Option<u32>) -> Self {
        self.cls_id = cls_id;
        self.sep_id = sep_id;
        self
    }

    fn tokenize_word(&self, raw_word: &str) -> Vec<u32> {
        let word = if self.lowercase {
            raw_word.to_lowercase()
        } else {
            raw_word.to_string()
        };
        if let Some(&id) = self.vocab.get(&word) {
            return vec![id];
        }
        let chars: Vec<char> = word.chars().collect();
        if chars.is_empty() {
            return vec![self.unk_id];
        }

        let mut ids = Vec::new();
        let mut start = 0usize;
        while start < chars.len() {
            let mut end = chars.len();
            let mut matched = None;
            while start < end {
                let piece: String = chars[start..end].iter().collect();
                let candidate = if start == 0 {
                    piece
                } else {
                    format!("{}{}", self.continuation_prefix, piece)
                };
                if let Some(&id) = self.vocab.get(&candidate) {
                    matched = Some((id, end));
                    break;
                }
                end -= 1;
            }
            if let Some((id, next_start)) = matched {
                ids.push(id);
                start = next_start;
            } else {
                return vec![self.unk_id];
            }
        }
        ids
    }
}

impl SubwordTokenizer for VocabSubwordTokenizer {
    fn tokenize_sentence(&self, words: &[String]) -> Result<TokenizedSentence> {
        let mut input_ids = Vec::new();
        if let Some(cls) = self.cls_id {
            input_ids.push(cls);
        }
        let mut word_spans = Vec::with_capacity(words.len());
        for word in words {
            let start = input_ids.len();
            let sub_ids = self.tokenize_word(word);
            input_ids.extend_from_slice(&sub_ids);
            let end = input_ids.len();
            word_spans.push(start..end);
        }
        if let Some(sep) = self.sep_id {
            input_ids.push(sep);
        }
        if input_ids.is_empty() {
            input_ids.push(self.pad_id);
        }
        Ok(TokenizedSentence {
            input_ids,
            word_spans,
        })
    }

    fn pad_token_id(&self) -> u32 {
        self.pad_id
    }

    fn cls_token_id(&self) -> Option<u32> {
        self.cls_id
    }

    fn sep_token_id(&self) -> Option<u32> {
        self.sep_id
    }
}

/// Complete [`ContextualEmbedder`] combining [`TransformerEncoder`], [`SubwordTokenizer`],
/// [`LayerMix`], [`SubwordPoolingStrategy`], and optional [`SlidingWindowConfig`].
#[derive(Clone)]
pub struct TransformerEmbedder {
    model_name: String,
    encoder: TransformerEncoder,
    tokenizer: Arc<dyn SubwordTokenizer>,
    layer_mix: LayerMix,
    pooling: SubwordPoolingStrategy,
    sliding_window: Option<SlidingWindowConfig>,
}

impl std::fmt::Debug for TransformerEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransformerEmbedder")
            .field("model_name", &self.model_name)
            .field("hidden_size", &self.encoder.config().hidden_size)
            .field("num_layers", &self.encoder.config().num_hidden_layers)
            .field("pooling", &self.pooling)
            .field("sliding_window", &self.sliding_window)
            .finish()
    }
}

impl TransformerEmbedder {
    /// Creates a [`TransformerEmbedder`] with default pooling ([`SubwordPoolingStrategy::Last`])
    /// and sliding window matching the encoder's `max_position_embeddings`.
    pub fn new(
        model_name: impl Into<String>,
        encoder: TransformerEncoder,
        tokenizer: Arc<dyn SubwordTokenizer>,
        layer_mix: LayerMix,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            encoder,
            tokenizer,
            layer_mix,
            pooling: SubwordPoolingStrategy::default(),
            sliding_window: None,
        }
    }

    /// Sets the [`SubwordPoolingStrategy`].
    pub const fn with_pooling(mut self, pooling: SubwordPoolingStrategy) -> Self {
        self.pooling = pooling;
        self
    }

    /// Enables or disables sliding-window chunking for long subword sequences.
    pub fn with_sliding_window(mut self, config: Option<SlidingWindowConfig>) -> Result<Self> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.sliding_window = config;
        Ok(self)
    }

    /// Returns a reference to the underlying [`TransformerEncoder`].
    pub fn encoder(&self) -> &TransformerEncoder {
        &self.encoder
    }

    /// Returns a mutable reference to the underlying [`TransformerEncoder`] (e.g., to attach LoRA).
    pub fn encoder_mut(&mut self) -> &mut TransformerEncoder {
        &mut self.encoder
    }

    /// Returns a reference to the [`LayerMix`] combiner.
    pub fn layer_mix(&self) -> &LayerMix {
        &self.layer_mix
    }

    fn embed_single_subword_ids(&self, ids: &[u32], mode: ExecutionMode) -> Result<Tensor> {
        let dev = self.encoder.device();
        let len = ids.len();
        let input_ids = Tensor::from_slice_u32(ids, [1, len], dev)?;
        let attention_mask = Tensor::from_slice_u8(&vec![1u8; len], [1, len], dev)?;
        let batch = SubwordBatch::new(input_ids, attention_mask, None)?;
        let out = self.embed_subwords(&batch, mode)?;
        out.squeeze(0)
    }
}

impl ContextualEmbedder for TransformerEmbedder {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn hidden_size(&self) -> usize {
        self.encoder.config().hidden_size
    }

    fn num_layers(&self) -> usize {
        self.encoder.config().num_hidden_layers
    }

    fn device(&self) -> &ComputeDevice {
        self.encoder.device()
    }

    fn embed_subwords(&self, batch: &SubwordBatch, mode: ExecutionMode) -> Result<Tensor> {
        let all_layers = self.encoder.forward_all_layers(batch, mode, None)?;
        self.layer_mix.forward(&all_layers, mode)
    }

    fn embed_sentences(
        &self,
        sentences: &[Vec<String>],
        mode: ExecutionMode,
    ) -> Result<Vec<Tensor>> {
        // DD:DQ-129 — End-to-end ContextualEmbedder combining tokenization, optional sliding windows, layer mix, and word pooling.
        let mut results = Vec::with_capacity(sentences.len());
        let dev = self.encoder.device();
        let dtype = self.encoder.embeddings.word_embeddings.weight().dtype();

        for words in sentences {
            if words.is_empty() {
                results.push(Tensor::zeros([0, self.hidden_size()], dtype, dev)?);
                continue;
            }
            let tokenized = self.tokenizer.tokenize_sentence(words)?;
            let seq_len = tokenized.input_ids.len();

            let subword_reps = if let Some(win_cfg) = &self.sliding_window
                && seq_len > win_cfg.max_length
            {
                let windows = split_into_windows(seq_len, win_cfg)?;
                let mut win_embs = Vec::with_capacity(windows.len());
                for range in &windows {
                    let slice = &tokenized.input_ids[range.start..range.end];
                    win_embs.push(self.embed_single_subword_ids(slice, mode)?);
                }
                merge_window_embeddings(&win_embs, &windows, seq_len)?
            } else {
                self.embed_single_subword_ids(&tokenized.input_ids, mode)?
            };

            let word_embs =
                pool_subwords_to_words(&subword_reps, &tokenized.word_spans, self.pooling)?;
            debug_assert_eq!(
                word_embs.shape(),
                Shape::new([words.len(), self.hidden_size()])
            );
            results.push(word_embs);
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DType;
    use crate::params::ParamStore;
    use crate::transformer::pooling::LayerMixMode;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn transformer_types_and_trait_objects_are_send_and_sync() {
        assert_send_sync::<TransformerConfig>();
        assert_send_sync::<TransformerEmbeddings>();
        assert_send_sync::<MultiHeadSelfAttention>();
        assert_send_sync::<TransformerEncoderLayer>();
        assert_send_sync::<TransformerEncoder>();
        assert_send_sync::<TokenizedSentence>();
        assert_send_sync::<VocabSubwordTokenizer>();
        assert_send_sync::<TransformerEmbedder>();
        assert_send_sync::<Arc<dyn SubwordTokenizer>>();
        assert_send_sync::<Arc<dyn ContextualEmbedder>>();
    }

    #[test]
    fn transformer_encoder_canonical_keys_all_layers_lora_and_embedder_e2e() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(777);

        let cfg = TransformerConfig::new(32, 8, 2, 2, 16, 32)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        let scope = store.scope("bert");
        let mut encoder = TransformerEncoder::new(&scope, cfg, &mut rng).unwrap();

        // Verify canonical Hugging Face BERT state_dict keys.
        assert!(
            store
                .contains("bert.embeddings.word_embeddings.weight")
                .unwrap()
        );
        assert!(
            store
                .contains("bert.embeddings.position_embeddings.weight")
                .unwrap()
        );
        assert!(store.contains("bert.embeddings.LayerNorm.weight").unwrap());
        assert!(
            store
                .contains("bert.encoder.layer.0.attention.self.query.weight")
                .unwrap()
        );
        assert!(
            store
                .contains("bert.encoder.layer.0.attention.output.dense.weight")
                .unwrap()
        );
        assert!(
            store
                .contains("bert.encoder.layer.1.intermediate.dense.weight")
                .unwrap()
        );
        assert!(
            store
                .contains("bert.encoder.layer.1.output.LayerNorm.bias")
                .unwrap()
        );

        let input_ids = Tensor::from_slice_u32(&[1, 4, 5, 2, 1, 6, 2, 0], [2, 4], &dev).unwrap();
        let attn_mask = Tensor::from_slice_u8(&[1, 1, 1, 1, 1, 1, 1, 0], [2, 4], &dev).unwrap();
        let batch = SubwordBatch::new(input_ids, attn_mask, None).unwrap();

        let all_layers = encoder
            .forward_all_layers(&batch, ExecutionMode::Train, None)
            .unwrap();
        assert_eq!(all_layers.len(), 3); // embeddings + 2 encoder layers
        for l in &all_layers {
            assert_eq!(l.dims(), vec![2, 4, 8]);
        }
        // Backpropagation through full encoder stack.
        let grads = all_layers[2].sum_all().unwrap().backward().unwrap();
        assert!(
            grads
                .get_by_id(
                    store
                        .get("bert.encoder.layer.0.attention.self.query.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );

        // Attach LoRA to default 4 target modules across 2 layers:
        // per layer: attention.self.query, attention.self.value, attention.output.dense, intermediate.dense, output.dense = 5 matches x 2 layers = 10 projections!
        let lora_cfg = LoraConfig::new(2, 4.0).with_dropout(0.0);
        let adapted = encoder.attach_lora(&scope, &lora_cfg, &mut rng).unwrap();
        assert_eq!(adapted, 10);
        assert!(
            store
                .contains("bert.encoder.layer.0.attention.self.query.lora_A.weight")
                .unwrap()
        );

        // Set non-zero lora_B on layer 0 query and verify merge/unmerge parity.
        store
            .get("bert.encoder.layer.0.attention.self.query.lora_B.weight")
            .unwrap()
            .unwrap()
            .set(&Tensor::ones([8, 2], DType::F32, &dev).unwrap())
            .unwrap();

        let unmerged_out = encoder
            .forward(&batch, ExecutionMode::Eval, None)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(encoder.merge_lora().unwrap(), 10);
        let merged_out = encoder
            .forward(&batch, ExecutionMode::Eval, None)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        for (a, b) in unmerged_out.iter().zip(merged_out.iter()) {
            assert!((a - b).abs() < 1e-4, "merged {b} vs unmerged {a}");
        }
        assert_eq!(encoder.unmerge_lora().unwrap(), 10);

        // ContextualEmbedder end-to-end with VocabSubwordTokenizer, LayerMix, and SlidingWindow.
        let tokens = [
            "[PAD]", "[CLS]", "[SEP]", "[UNK]", "hello", "world", "un", "##known", "cat", "dog",
        ];
        let tokenizer = Arc::new(VocabSubwordTokenizer::from_tokens(tokens, 0, 3).unwrap());
        let mix = LayerMix::new(&store.scope("mix"), LayerMixMode::WeightedLastK(2)).unwrap();
        let embedder = TransformerEmbedder::new("mini-bert", encoder, tokenizer, mix)
            .with_pooling(SubwordPoolingStrategy::Last)
            .with_sliding_window(Some(SlidingWindowConfig::new(4, 2)))
            .unwrap();

        let sentences = vec![
            vec![
                "hello".to_string(),
                "unknown".to_string(),
                "world".to_string(),
                "cat".to_string(),
                "dog".to_string(),
            ],
            vec![],
        ];
        let word_embs = embedder
            .embed_sentences(&sentences, ExecutionMode::Eval)
            .unwrap();
        assert_eq!(word_embs.len(), 2);
        assert_eq!(word_embs[0].dims(), vec![5, 8]);
        assert_eq!(word_embs[1].dims(), vec![0, 8]);
    }
}
