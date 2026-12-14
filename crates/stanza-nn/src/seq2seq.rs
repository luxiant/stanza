//! Sequence-to-sequence encoder, attention, decoder, teacher-forced training,
//! greedy decoding, and deterministic beam search matching `stanza/models/common/{seq2seq_model,seq2seq_modules,beam}.py`.

// DD:DQ-123 — Implements BasicAttention (4 upstream kinds), Seq2SeqEncoder, Seq2SeqDecoder, forward_train, decode_greedy, and deterministic decode_beam.

use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::layers::{Dropout, Embedding, InitStrategy, Linear};
use crate::params::{Param, ParamScope};
use crate::rnn::{BiLstm, LstmConfig};
use crate::tensor::{DeterministicRng, ExecutionMode, Tensor};

const ATTENTION_MASK_NEG_INF: f64 = -1e12;

/// Attention scoring formulation matching `stanza/models/common/seq2seq_modules.py::LSTMAttention`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum AttentionKind {
    /// Luong general / soft-dot attention (`SoftDotAttention`, Stanza default for MWT and Lemma).
    #[default]
    SoftDot,
    /// Bahdanau additive MLP attention (`BasicAttention` in `seq2seq_modules.py`).
    Mlp,
    /// BiDAF-inspired linear attention (`LinearAttention`).
    Linear,
    /// ReLU interaction attention (`DeepAttention`).
    Deep,
}

/// Stateless Seq2Seq attention block supporting all 4 upstream Stanza attention formulations.
///
/// Accepts query `[B, H]`, encoder context `[B, S, H]`, and optional `pad_mask` `[B, S]`
/// where non-zero (`1` / `true`) marks **padding** positions masked with `-1e12`.
#[derive(Debug, Clone)]
pub struct BasicAttention {
    kind: AttentionKind,
    dim: usize,
    linear_in: Option<Linear>,
    linear_c: Option<Linear>,
    linear_v: Option<Linear>,
    linear_cat: Option<Linear>,
    linear_out: Linear,
}

impl BasicAttention {
    /// Creates a [`BasicAttention`] layer of `kind` and feature dimensionality `dim`.
    pub fn new(
        scope: &ParamScope,
        dim: usize,
        kind: AttentionKind,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if dim == 0 {
            return Err(StanzaError::layer(
                "BasicAttention dim must be positive, got 0",
            ));
        }
        let (linear_in, linear_c, linear_v, linear_cat) = match kind {
            AttentionKind::SoftDot => (
                Some(Linear::new(&scope.push("linear_in"), dim, dim, false, rng)?),
                None,
                None,
                None,
            ),
            AttentionKind::Mlp => (
                Some(Linear::new(&scope.push("linear_in"), dim, dim, false, rng)?),
                Some(Linear::new(&scope.push("linear_c"), dim, dim, true, rng)?),
                Some(Linear::new(&scope.push("linear_v"), dim, 1, false, rng)?),
                None,
            ),
            AttentionKind::Linear => (
                None,
                None,
                None,
                Some(Linear::new(&scope.push("linear"), dim * 3, 1, false, rng)?),
            ),
            AttentionKind::Deep => (
                Some(Linear::new(&scope.push("linear_in"), dim, dim, false, rng)?),
                None,
                Some(Linear::new(&scope.push("linear_v"), dim, 1, false, rng)?),
                None,
            ),
        };
        let linear_out = Linear::new(&scope.push("linear_out"), dim * 2, dim, false, rng)?;
        Ok(Self {
            kind,
            dim,
            linear_in,
            linear_c,
            linear_v,
            linear_cat,
            linear_out,
        })
    }

    /// Returns the configured [`AttentionKind`].
    pub const fn kind(&self) -> AttentionKind {
        self.kind
    }

    /// Returns the hidden dimension.
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Computes attentional hidden vector `h_tilde` (`[B, H]`) and attention distribution `attn` (`[B, S]`).
    ///
    /// When `pad_mask` is provided (`[B, S]`, integer dtype where non-zero = padding), masked
    /// source positions receive `-1e12` before softmax normalization.
    pub fn forward(
        &self,
        query: &Tensor,
        context: &Tensor,
        pad_mask: Option<&Tensor>,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Tensor)> {
        let q_dims = query.dims();
        let c_dims = context.dims();
        if q_dims.len() != 2 || c_dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "BasicAttention expects query [B, H] and context [B, S, H], got {} and {}",
                query.shape(),
                context.shape()
            )));
        }
        let (batch, h_dim) = (q_dims[0], q_dims[1]);
        let (c_batch, src_len, c_dim) = (c_dims[0], c_dims[1], c_dims[2]);
        if batch != c_batch || h_dim != self.dim || c_dim != self.dim || src_len == 0 {
            return Err(StanzaError::layer(format!(
                "BasicAttention shape mismatch: query={} vs context={} (expected dim {})",
                query.shape(),
                context.shape(),
                self.dim
            )));
        }
        if let Some(mask) = pad_mask {
            if mask.dims() != [batch, src_len] {
                return Err(StanzaError::layer(format!(
                    "BasicAttention pad_mask shape mismatch: expected [{batch}, {src_len}], got {}",
                    mask.shape()
                )));
            }
            if !mask.dtype().is_integer() {
                return Err(StanzaError::layer(format!(
                    "BasicAttention pad_mask must have integer dtype, got {}",
                    mask.dtype()
                )));
            }
        }

        let mut logits =
            match self.kind {
                AttentionKind::SoftDot => {
                    let lin_in = self.linear_in.as_ref().ok_or_else(|| {
                        StanzaError::layer("SoftDot attention missing linear_in layer")
                    })?;
                    let target = lin_in.forward(query, mode)?.unsqueeze(2)?; // [B, H, 1]
                    context.matmul(&target)?.squeeze(2)? // [B, S]
                }
                AttentionKind::Mlp => {
                    let lin_in = self.linear_in.as_ref().ok_or_else(|| {
                        StanzaError::layer("MLP attention missing linear_in layer")
                    })?;
                    let lin_c = self.linear_c.as_ref().ok_or_else(|| {
                        StanzaError::layer("MLP attention missing linear_c layer")
                    })?;
                    let lin_v = self.linear_v.as_ref().ok_or_else(|| {
                        StanzaError::layer("MLP attention missing linear_v layer")
                    })?;
                    let target = lin_in.forward(query, mode)?.unsqueeze(1)?; // [B, 1, H]
                    let source = lin_c.forward(context, mode)?; // [B, S, H]
                    let combined = source.broadcast_add(&target)?.tanh()?;
                    lin_v.forward(&combined, mode)?.squeeze(2)?
                }
                AttentionKind::Linear => {
                    let lin = self.linear_cat.as_ref().ok_or_else(|| {
                        StanzaError::layer("Linear attention missing linear projection")
                    })?;
                    let u = query
                        .unsqueeze(1)?
                        .broadcast_as([batch, src_len, self.dim])?
                        .contiguous()?;
                    let uv = u.mul(context)?;
                    let cat = Tensor::cat(&[&u, context, &uv], 2)?;
                    lin.forward(&cat, mode)?.squeeze(2)?
                }
                AttentionKind::Deep => {
                    let lin_in = self.linear_in.as_ref().ok_or_else(|| {
                        StanzaError::layer("Deep attention missing linear_in layer")
                    })?;
                    let lin_v = self.linear_v.as_ref().ok_or_else(|| {
                        StanzaError::layer("Deep attention missing linear_v layer")
                    })?;
                    let u = lin_in.forward(query, mode)?.relu()?.unsqueeze(1)?; // [B, 1, H]
                    let v = lin_in.forward(context, mode)?.relu()?; // [B, S, H]
                    let prod = v.broadcast_mul(&u)?;
                    lin_v.forward(&prod, mode)?.squeeze(2)?
                }
            };

        if let Some(mask) = pad_mask {
            logits = logits.masked_fill(mask, ATTENTION_MASK_NEG_INF)?;
        }

        let attn = logits.softmax(1)?; // [B, S]
        let weighted_ctx = attn.unsqueeze(1)?.matmul(context)?.squeeze(1)?; // [B, H]
        let concat = Tensor::cat(&[&weighted_ctx, query], 1)?; // [B, 2*H]
        let h_tilde = self.linear_out.forward(&concat, mode)?.tanh()?; // [B, H]
        Ok((h_tilde, attn))
    }
}

/// Configuration for [`Seq2SeqEncoder`] and [`Seq2SeqDecoder`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Seq2SeqConfig {
    /// Vocabulary size for source and target token embeddings.
    pub vocab_size: usize,
    /// Token embedding dimensionality.
    pub emb_dim: usize,
    /// Decoder hidden dimensionality (must be even and `>= 2`; encoder BiLSTM uses `hidden_dim / 2` per direction).
    pub hidden_dim: usize,
    /// Number of encoder BiLSTM layers (default `1`).
    pub num_layers: usize,
    /// Encoder inter-layer dropout (default `0.0`).
    pub dropout: f64,
    /// Embedding dropout (default `0.0`).
    pub emb_dropout: f64,
    /// Attention scoring kind (default [`AttentionKind::SoftDot`]).
    pub attn_kind: AttentionKind,
    /// Optional padding token ID (default `Some(0)`).
    pub pad_id: Option<usize>,
}

impl Seq2SeqConfig {
    /// Creates a [`Seq2SeqConfig`] with upstream Stanza defaults (`num_layers = 1`, `SoftDot` attention, `pad_id = Some(0)`).
    pub fn new(vocab_size: usize, emb_dim: usize, hidden_dim: usize) -> Self {
        Self {
            vocab_size,
            emb_dim,
            hidden_dim,
            num_layers: 1,
            dropout: 0.0,
            emb_dropout: 0.0,
            attn_kind: AttentionKind::SoftDot,
            pad_id: Some(0),
        }
    }

    /// Sets the number of encoder layers.
    pub const fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Sets encoder dropout probability.
    pub const fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    /// Sets embedding dropout probability.
    pub const fn with_emb_dropout(mut self, emb_dropout: f64) -> Self {
        self.emb_dropout = emb_dropout;
        self
    }

    /// Sets the attention mechanism kind.
    pub const fn with_attn_kind(mut self, kind: AttentionKind) -> Self {
        self.attn_kind = kind;
        self
    }

    /// Sets the optional padding token ID.
    pub const fn with_pad_id(mut self, pad_id: Option<usize>) -> Self {
        self.pad_id = pad_id;
        self
    }

    /// Validates configuration invariants, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.emb_dim == 0 || self.hidden_dim < 2 || self.num_layers == 0
        {
            return Err(StanzaError::layer(format!(
                "Seq2SeqConfig requires positive dims and hidden_dim >= 2, got vocab={}, emb={}, hidden={}, layers={}",
                self.vocab_size, self.emb_dim, self.hidden_dim, self.num_layers
            )));
        }
        if !self.hidden_dim.is_multiple_of(2) {
            return Err(StanzaError::layer(format!(
                "Seq2SeqConfig hidden_dim ({}) must be even for bidirectional encoder splitting",
                self.hidden_dim
            )));
        }
        if let Some(pad) = self.pad_id
            && pad >= self.vocab_size
        {
            return Err(StanzaError::layer(format!(
                "Seq2SeqConfig pad_id ({pad}) out of bounds for vocab_size ({})",
                self.vocab_size
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "Seq2SeqConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if !self.emb_dropout.is_finite() || !(0.0..1.0).contains(&self.emb_dropout) {
            return Err(StanzaError::layer(format!(
                "Seq2SeqConfig emb_dropout must be in [0.0, 1.0), got {}",
                self.emb_dropout
            )));
        }
        Ok(())
    }
}

// DD:DQ-263 — Marks Seq2SeqEncoded #[non_exhaustive] for SemVer-safe encoder output evolution.
/// Output of [`Seq2SeqEncoder::encode`]: encoder sequence representations and initial decoder `(h, c)`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Seq2SeqEncoded {
    /// Encoder hidden outputs `[B, S, hidden_dim]`.
    pub context: Tensor,
    /// Initial decoder hidden state `[B, hidden_dim]`.
    pub h: Tensor,
    /// Initial decoder cell state `[B, hidden_dim]`.
    pub c: Tensor,
}

/// Bidirectional LSTM Seq2Seq encoder matching `stanza/models/common/seq2seq_model.py`.
#[derive(Debug, Clone)]
pub struct Seq2SeqEncoder {
    config: Seq2SeqConfig,
    embedding: Embedding,
    emb_drop: Dropout,
    encoder: BiLstm,
}

impl Seq2SeqEncoder {
    /// Creates a [`Seq2SeqEncoder`] under `scope` (`embedding.*` and `encoder.*`).
    pub fn new(
        scope: &ParamScope,
        config: Seq2SeqConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let embedding = Embedding::new_with_init(
            &scope.push("embedding"),
            config.vocab_size,
            config.emb_dim,
            config.pad_id,
            InitStrategy::Uniform {
                low: -1.0,
                high: 1.0,
            },
            rng,
        )?;
        let emb_drop = Dropout::new(config.emb_dropout)?;
        let enc_cfg = LstmConfig::new(config.emb_dim, config.hidden_dim / 2)
            .with_num_layers(config.num_layers)
            .with_batch_first(true)
            .with_bidirectional(true)
            .with_dropout(if config.num_layers > 1 {
                config.dropout
            } else {
                0.0
            });
        let encoder = BiLstm::new(&scope.push("encoder"), enc_cfg, rng)?;
        Ok(Self {
            config,
            embedding,
            emb_drop,
            encoder,
        })
    }

    /// Returns the immutable [`Seq2SeqConfig`].
    pub fn config(&self) -> &Seq2SeqConfig {
        &self.config
    }

    /// Returns the shared token [`Embedding`] layer.
    pub fn embedding(&self) -> &Embedding {
        &self.embedding
    }

    /// Encodes padded source token IDs `[B, S]` with valid `src_lens` into [`Seq2SeqEncoded`].
    pub fn encode(
        &self,
        src_ids: &Tensor,
        src_lens: &[usize],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Seq2SeqEncoded> {
        let embs = self.embedding.forward(src_ids, mode)?;
        let embs = self.emb_drop.forward(&embs, mode, rng.as_deref_mut())?;
        let (context, state) = self
            .encoder
            .forward_padded_with_lengths(&embs, src_lens, None, mode, rng)?;
        // Concatenate top-layer reverse & forward final states: cat((hn[-1], hn[-2]), dim=1)
        // matching seq2seq_model.py:130-131.
        let total_rows = self.config.num_layers * 2;
        let hn_rev = state.h.narrow(0, total_rows - 1, 1)?.squeeze(0)?;
        let hn_fwd = state.h.narrow(0, total_rows - 2, 1)?.squeeze(0)?;
        let cn_rev = state.c.narrow(0, total_rows - 1, 1)?.squeeze(0)?;
        let cn_fwd = state.c.narrow(0, total_rows - 2, 1)?.squeeze(0)?;
        let h = Tensor::cat(&[&hn_rev, &hn_fwd], 1)?;
        let c = Tensor::cat(&[&cn_rev, &cn_fwd], 1)?;
        Ok(Seq2SeqEncoded { context, h, c })
    }
}

/// Single-layer attentional LSTM Seq2Seq decoder matching `seq2seq_modules.py::LSTMAttention` + `dec2vocab`.
#[derive(Debug, Clone)]
pub struct Seq2SeqDecoder {
    config: Seq2SeqConfig,
    weight_ih: Param,
    weight_hh: Param,
    bias_ih: Param,
    bias_hh: Param,
    attention: BasicAttention,
    dec2vocab: Linear,
}

impl Seq2SeqDecoder {
    /// Creates a [`Seq2SeqDecoder`] under `scope` (`decoder.lstm_cell.*`, `decoder.attention_layer.*`, `dec2vocab.*`).
    pub fn new(
        scope: &ParamScope,
        config: Seq2SeqConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        let dtype = scope.default_dtype();
        let bound = 1.0 / (config.hidden_dim as f64).sqrt();
        let init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        let gate_dim = 4 * config.hidden_dim;
        let dec_scope = scope.push("decoder");
        let cell_scope = dec_scope.push("lstm_cell");
        let weight_ih = cell_scope.get_or_init(
            "weight_ih",
            [gate_dim, config.emb_dim],
            dtype,
            true,
            |s, dt, d| init.initialize_tensor(s, dt, d, rng),
        )?;
        let weight_hh = cell_scope.get_or_init(
            "weight_hh",
            [gate_dim, config.hidden_dim],
            dtype,
            true,
            |s, dt, d| init.initialize_tensor(s, dt, d, rng),
        )?;
        let bias_ih = cell_scope.get_or_init("bias_ih", [gate_dim], dtype, true, |s, dt, d| {
            init.initialize_tensor(s, dt, d, rng)
        })?;
        let bias_hh = cell_scope.get_or_init("bias_hh", [gate_dim], dtype, true, |s, dt, d| {
            init.initialize_tensor(s, dt, d, rng)
        })?;
        let attention = BasicAttention::new(
            &dec_scope.push("attention_layer"),
            config.hidden_dim,
            config.attn_kind,
            rng,
        )?;
        let dec2vocab = Linear::new(
            &scope.push("dec2vocab"),
            config.hidden_dim,
            config.vocab_size,
            true,
            rng,
        )?;
        Ok(Self {
            config,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
            attention,
            dec2vocab,
        })
    }

    /// Returns the immutable [`Seq2SeqConfig`].
    pub fn config(&self) -> &Seq2SeqConfig {
        &self.config
    }

    /// Advances the decoder by one timestep given embedded token `step_emb` (`[B, emb_dim]`),
    /// returning `(log_probs [B, vocab_size], next_h [B, H], next_c [B, H], attn [B, S])`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        step_emb: &Tensor,
        h_prev: &Tensor,
        c_prev: &Tensor,
        context: &Tensor,
        src_pad_mask: Option<&Tensor>,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let w_ih = param_for_mode(&self.weight_ih, mode);
        let w_hh = param_for_mode(&self.weight_hh, mode);
        let b_ih = param_for_mode(&self.bias_ih, mode);
        let b_hh = param_for_mode(&self.bias_hh, mode);

        let gates = step_emb
            .matmul(&w_ih.t()?)?
            .add(&h_prev.matmul(&w_hh.t()?)?)?
            .broadcast_add(&b_ih.add(&b_hh)?)?;
        let chunks = gates.chunk(4, 1)?;
        let i_gate = chunks[0].sigmoid()?;
        let f_gate = chunks[1].sigmoid()?;
        let g_gate = chunks[2].tanh()?;
        let o_gate = chunks[3].sigmoid()?;

        let c_next = f_gate.mul(c_prev)?.add(&i_gate.mul(&g_gate)?)?;
        let h_next = o_gate.mul(&c_next.tanh()?)?;

        let (h_tilde, attn) = self
            .attention
            .forward(&h_next, context, src_pad_mask, mode)?;
        let logits = self.dec2vocab.forward(&h_tilde, mode)?;
        let log_probs = logits.log_softmax(1)?;
        Ok((log_probs, h_next, c_next, attn))
    }

    /// Decodes a sequence of embedded target inputs `[B, T_tgt, emb_dim]`, returning
    /// `(log_probs [B, T_tgt, vocab_size], final_h, final_c)`.
    pub fn forward_sequence(
        &self,
        dec_inputs: &Tensor,
        h_init: &Tensor,
        c_init: &Tensor,
        context: &Tensor,
        src_pad_mask: Option<&Tensor>,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let dims = dec_inputs.dims();
        if dims.len() != 3 || dims[1] == 0 {
            return Err(StanzaError::layer(format!(
                "Seq2SeqDecoder::forward_sequence expects 3-D non-empty inputs [B, T, E], got {}",
                dec_inputs.shape()
            )));
        }
        let tgt_len = dims[1];
        let mut h = h_init.clone();
        let mut c = c_init.clone();
        let mut step_log_probs: Vec<Tensor> = Vec::with_capacity(tgt_len);
        for t in 0..tgt_len {
            let x_t = dec_inputs.narrow(1, t, 1)?.squeeze(1)?;
            let (lp, hn, cn, _attn) = self.step(&x_t, &h, &c, context, src_pad_mask, mode)?;
            step_log_probs.push(lp);
            h = hn;
            c = cn;
        }
        let refs: Vec<&Tensor> = step_log_probs.iter().collect();
        let all_lp = Tensor::stack(&refs, 1)?;
        Ok((all_lp, h, c))
    }
}

/// Teacher-forced Seq2Seq training forward pass returning log-probabilities `[B, T_tgt, vocab_size]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_train(
    encoder: &Seq2SeqEncoder,
    decoder: &Seq2SeqDecoder,
    src_ids: &Tensor,
    src_lens: &[usize],
    tgt_in_ids: &Tensor,
    src_pad_mask: Option<&Tensor>,
    mode: ExecutionMode,
    mut rng: Option<&mut DeterministicRng>,
) -> Result<Tensor> {
    // DD:DQ-123 — Differentiable teacher-forced training forward pass across encoder and attentional decoder.
    let encoded = encoder.encode(src_ids, src_lens, mode, rng.as_deref_mut())?;
    let dec_embs = encoder.embedding().forward(tgt_in_ids, mode)?;
    let dec_embs = encoder.emb_drop.forward(&dec_embs, mode, rng)?;
    let (log_probs, _, _) = decoder.forward_sequence(
        &dec_embs,
        &encoded.h,
        &encoded.c,
        &encoded.context,
        src_pad_mask,
        mode,
    )?;
    Ok(log_probs)
}

/// Configuration for deterministic beam search decoding ([`decode_beam`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BeamSearchConfig {
    /// Number of beams retained at each decoding step (`>= 1`).
    pub beam_size: usize,
    /// Maximum number of generated tokens (`>= 1`).
    pub max_len: usize,
    /// Length penalty exponent (`0.0` = raw cumulative log-probability matching upstream `beam.py`).
    pub length_penalty: f64,
    /// When `true` (default), stops early once the top beam emits `eos_id`.
    pub early_stopping: bool,
    /// Start-of-sequence token ID (Stanza default `2`).
    pub sos_id: usize,
    /// End-of-sequence token ID (Stanza default `3`).
    pub eos_id: usize,
}

impl BeamSearchConfig {
    /// Creates a [`BeamSearchConfig`] with Stanza defaults (`length_penalty = 0.0`, `early_stopping = true`, `sos_id = 2`, `eos_id = 3`).
    pub const fn new(beam_size: usize, max_len: usize) -> Self {
        Self {
            beam_size,
            max_len,
            length_penalty: 0.0,
            early_stopping: true,
            sos_id: 2,
            eos_id: 3,
        }
    }

    /// Sets the length penalty exponent (`>= 0.0`).
    pub const fn with_length_penalty(mut self, length_penalty: f64) -> Self {
        self.length_penalty = length_penalty;
        self
    }

    /// Sets early stopping behavior.
    pub const fn with_early_stopping(mut self, early_stopping: bool) -> Self {
        self.early_stopping = early_stopping;
        self
    }

    /// Sets explicit `sos_id` and `eos_id` token IDs.
    pub const fn with_special_ids(mut self, sos_id: usize, eos_id: usize) -> Self {
        self.sos_id = sos_id;
        self.eos_id = eos_id;
        self
    }

    /// Validates beam search settings against `vocab_size`, returning `E404` on invalid values.
    pub fn validate(&self, vocab_size: usize) -> Result<()> {
        if self.beam_size == 0 {
            return Err(StanzaError::layer(
                "BeamSearchConfig requires beam_size >= 1, got 0",
            ));
        }
        if self.max_len == 0 {
            return Err(StanzaError::layer(
                "BeamSearchConfig requires max_len >= 1, got 0",
            ));
        }
        if !self.length_penalty.is_finite() || self.length_penalty < 0.0 {
            return Err(StanzaError::layer(format!(
                "BeamSearchConfig length_penalty must be finite and >= 0.0, got {}",
                self.length_penalty
            )));
        }
        if self.sos_id >= vocab_size || self.eos_id >= vocab_size {
            return Err(StanzaError::layer(format!(
                "BeamSearchConfig special IDs (sos={}, eos={}) out of bounds for vocab_size {vocab_size}",
                self.sos_id, self.eos_id
            )));
        }
        Ok(())
    }
}

/// Decoded hypothesis returned by [`decode_greedy`] or [`decode_beam`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BeamHypothesis {
    /// Decoded output token IDs (excluding `sos_id` and `eos_id`).
    pub tokens: Vec<usize>,
    /// Cumulative (or length-normalized) log-probability score.
    pub score: f64,
    /// Whether the hypothesis terminated with `eos_id`.
    pub finished: bool,
}

/// Greedy autoregressive decoding returning one [`BeamHypothesis`] per batch item.
#[allow(clippy::too_many_arguments)]
pub fn decode_greedy(
    encoder: &Seq2SeqEncoder,
    decoder: &Seq2SeqDecoder,
    src_ids: &Tensor,
    src_lens: &[usize],
    src_pad_mask: Option<&Tensor>,
    max_len: usize,
    sos_id: usize,
    eos_id: usize,
) -> Result<Vec<BeamHypothesis>> {
    let cfg = BeamSearchConfig::new(1, max_len).with_special_ids(sos_id, eos_id);
    cfg.validate(encoder.config().vocab_size)?;

    let encoded = encoder.encode(src_ids, src_lens, ExecutionMode::Eval, None)?;
    let batch_size = encoded.h.dims()[0];
    let vocab_size = decoder.config().vocab_size;
    let dev = encoded.h.device();
    let cpu = ComputeDevice::cpu();

    let mut cur_ids = vec![sos_id as u32; batch_size];
    let mut h = encoded.h;
    let mut c = encoded.c;
    let mut hyps: Vec<BeamHypothesis> = (0..batch_size)
        .map(|_| BeamHypothesis {
            tokens: Vec::new(),
            score: 0.0,
            finished: false,
        })
        .collect();

    for _step in 0..max_len {
        if hyps.iter().all(|hyp| hyp.finished) {
            break;
        }
        let id_t = Tensor::from_slice_u32(&cur_ids, [batch_size], &dev)?;
        let emb = encoder.embedding().forward(&id_t, ExecutionMode::Eval)?;
        let (lp, hn, cn, _) = decoder.step(
            &emb,
            &h,
            &c,
            &encoded.context,
            src_pad_mask,
            ExecutionMode::Eval,
        )?;
        h = hn;
        c = cn;

        let lp_vals = lp.to_device(&cpu)?.to_dtype(DType::F64)?.to_vec_f64()?;
        for b in 0..batch_size {
            if hyps[b].finished {
                continue;
            }
            let row = &lp_vals[b * vocab_size..(b + 1) * vocab_size];
            let mut best_tok = 0usize;
            let mut best_lp = row[0];
            for (tok, &val) in row.iter().enumerate().skip(1) {
                if val > best_lp {
                    best_lp = val;
                    best_tok = tok;
                }
            }
            hyps[b].score += best_lp;
            cur_ids[b] = best_tok as u32;
            if best_tok == eos_id {
                hyps[b].finished = true;
            } else {
                hyps[b].tokens.push(best_tok);
            }
        }
    }

    Ok(hyps)
}

#[derive(Clone)]
struct ActiveBeam {
    tokens: Vec<usize>,
    last_token: usize,
    raw_score: f64,
    finished: bool,
    h: Tensor,
    c: Tensor,
}

impl ActiveBeam {
    fn ranking_score(&self, length_penalty: f64) -> f64 {
        if length_penalty == 0.0 {
            self.raw_score
        } else {
            let len = self.tokens.len().max(1) as f64;
            let penalty = ((5.0 + len) / 6.0).powf(length_penalty);
            self.raw_score / penalty
        }
    }
}

/// Deterministic beam search decoding returning up to `config.beam_size` ranked hypotheses per batch item.
pub fn decode_beam(
    encoder: &Seq2SeqEncoder,
    decoder: &Seq2SeqDecoder,
    src_ids: &Tensor,
    src_lens: &[usize],
    src_pad_mask: Option<&Tensor>,
    config: &BeamSearchConfig,
) -> Result<Vec<Vec<BeamHypothesis>>> {
    // DD:DQ-123 — Deterministic beam search with total_cmp score ordering and lexicographical token tie-breaking.
    let vocab_size = encoder.config().vocab_size;
    config.validate(vocab_size)?;

    let encoded = encoder.encode(src_ids, src_lens, ExecutionMode::Eval, None)?;
    let batch_size = encoded.h.dims()[0];
    let dev = encoded.h.device();
    let cpu = ComputeDevice::cpu();

    let mut all_results: Vec<Vec<BeamHypothesis>> = Vec::with_capacity(batch_size);

    for b in 0..batch_size {
        let ctx_b = encoded.context.narrow(0, b, 1)?;
        let mask_b = match src_pad_mask {
            Some(m) => Some(m.narrow(0, b, 1)?),
            None => None,
        };
        let h0 = encoded.h.narrow(0, b, 1)?;
        let c0 = encoded.c.narrow(0, b, 1)?;

        let mut beams = vec![ActiveBeam {
            tokens: Vec::new(),
            last_token: config.sos_id,
            raw_score: 0.0,
            finished: false,
            h: h0,
            c: c0,
        }];

        for _step in 0..config.max_len {
            if config.early_stopping && beams[0].finished {
                break;
            }
            if beams.iter().all(|bm| bm.finished) {
                break;
            }

            let mut candidates: Vec<ActiveBeam> =
                Vec::with_capacity(beams.len() * config.beam_size.min(vocab_size));

            for bm in &beams {
                if bm.finished {
                    candidates.push(bm.clone());
                    continue;
                }
                let tok_t = Tensor::from_slice_u32(&[bm.last_token as u32], [1], &dev)?;
                let emb = encoder.embedding().forward(&tok_t, ExecutionMode::Eval)?;
                let (lp, hn, cn, _) = decoder.step(
                    &emb,
                    &bm.h,
                    &bm.c,
                    &ctx_b,
                    mask_b.as_ref(),
                    ExecutionMode::Eval,
                )?;
                let lp_vals = lp.to_device(&cpu)?.to_dtype(DType::F64)?.to_vec_f64()?;

                // Keep top `beam_size` vocabulary extensions deterministically.
                let mut scored_toks: Vec<(usize, f64)> = lp_vals.into_iter().enumerate().collect();
                scored_toks.sort_by(|(t1, s1), (t2, s2)| s2.total_cmp(s1).then_with(|| t1.cmp(t2)));

                for (tok, tok_lp) in scored_toks.into_iter().take(config.beam_size) {
                    let mut next_tokens = bm.tokens.clone();
                    let finished = tok == config.eos_id;
                    if !finished {
                        next_tokens.push(tok);
                    }
                    candidates.push(ActiveBeam {
                        tokens: next_tokens,
                        last_token: tok,
                        raw_score: bm.raw_score + tok_lp,
                        finished,
                        h: hn.clone(),
                        c: cn.clone(),
                    });
                }
            }

            candidates.sort_by(|a, b_cand| {
                b_cand
                    .ranking_score(config.length_penalty)
                    .total_cmp(&a.ranking_score(config.length_penalty))
                    .then_with(|| a.tokens.cmp(&b_cand.tokens))
                    .then_with(|| a.last_token.cmp(&b_cand.last_token))
            });
            candidates.truncate(config.beam_size);
            beams = candidates;
        }

        let finished_hyps = beams
            .into_iter()
            .map(|bm| {
                let score = bm.ranking_score(config.length_penalty);
                BeamHypothesis {
                    tokens: bm.tokens,
                    score,
                    finished: bm.finished,
                }
            })
            .collect();
        all_results.push(finished_hyps);
    }

    Ok(all_results)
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
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn seq2seq_types_are_send_and_sync() {
        assert_send_sync::<AttentionKind>();
        assert_send_sync::<BasicAttention>();
        assert_send_sync::<Seq2SeqConfig>();
        assert_send_sync::<Seq2SeqEncoded>();
        assert_send_sync::<Seq2SeqEncoder>();
        assert_send_sync::<Seq2SeqDecoder>();
        assert_send_sync::<BeamSearchConfig>();
        assert_send_sync::<BeamHypothesis>();
    }

    #[test]
    fn seq2seq_attention_kinds_teacher_forcing_and_deterministic_beam_search() {
        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(313);

        // Verify all 4 attention formulations execute cleanly with pad_mask.
        let q =
            Tensor::from_slice_f32(&rng.fill_normal_f32(2 * 6, 0.0, 0.5).unwrap(), [2, 6], &dev)
                .unwrap();
        let ctx = Tensor::from_slice_f32(
            &rng.fill_normal_f32(2 * 4 * 6, 0.0, 0.5).unwrap(),
            [2, 4, 6],
            &dev,
        )
        .unwrap();
        let mask = Tensor::from_slice_u8(&[0, 0, 0, 1, 0, 0, 1, 1], [2, 4], &dev).unwrap();
        for kind in [
            AttentionKind::SoftDot,
            AttentionKind::Mlp,
            AttentionKind::Linear,
            AttentionKind::Deep,
        ] {
            let store = ParamStore::new(dev.clone(), DType::F32);
            let attn = BasicAttention::new(&store.scope("attn"), 6, kind, &mut rng).unwrap();
            let (h_tilde, weights) = attn
                .forward(&q, &ctx, Some(&mask), ExecutionMode::Eval)
                .unwrap();
            assert_eq!(h_tilde.dims(), vec![2, 6]);
            assert_eq!(weights.dims(), vec![2, 4]);
            let w_vals = weights.to_vec_f32().unwrap();
            // Padded positions must receive ~0 attention weight.
            assert!(w_vals[3] < 1e-6);
            assert!(w_vals[6] < 1e-6);
            assert!(w_vals[7] < 1e-6);
        }

        // End-to-end teacher-forced training + backward + greedy & beam search determinism.
        let store = ParamStore::new(dev.clone(), DType::F32);
        let scope = store.scope("s2s");
        let cfg = Seq2SeqConfig::new(10, 4, 6).with_attn_kind(AttentionKind::SoftDot);
        let encoder = Seq2SeqEncoder::new(&scope, cfg.clone(), &mut rng).unwrap();
        let decoder = Seq2SeqDecoder::new(&scope, cfg, &mut rng).unwrap();

        let src = Tensor::from_slice_u32(&[4, 5, 6, 0, 7, 8, 0, 0], [2, 4], &dev).unwrap();
        let src_mask = Tensor::from_slice_u8(&[0, 0, 0, 1, 0, 0, 1, 1], [2, 4], &dev).unwrap();
        let tgt_in = Tensor::from_slice_u32(&[2, 5, 6, 2, 7, 3], [2, 3], &dev).unwrap();
        let tgt_out = Tensor::from_slice_u32(&[5, 6, 3, 7, 3, 0], [6], &dev).unwrap();

        let log_probs = forward_train(
            &encoder,
            &decoder,
            &src,
            &[3, 2],
            &tgt_in,
            Some(&src_mask),
            ExecutionMode::Train,
            Some(&mut rng),
        )
        .unwrap();
        assert_eq!(log_probs.dims(), vec![2, 3, 10]);
        let loss = log_probs
            .reshape([6, 10])
            .unwrap()
            .nll_loss(&tgt_out)
            .unwrap();
        let grads = loss.backward().unwrap();
        assert!(
            grads
                .get_by_id(
                    store
                        .get("s2s.dec2vocab.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );
        assert!(
            grads
                .get_by_id(
                    store
                        .get("s2s.encoder.weight_ih_l0")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );

        let greedy =
            decode_greedy(&encoder, &decoder, &src, &[3, 2], Some(&src_mask), 5, 2, 3).unwrap();
        assert_eq!(greedy.len(), 2);

        let beam_cfg = BeamSearchConfig::new(3, 5);
        assert_eq!(beam_cfg.length_penalty, 0.0);
        assert!(beam_cfg.early_stopping);
        let b1 = decode_beam(
            &encoder,
            &decoder,
            &src,
            &[3, 2],
            Some(&src_mask),
            &beam_cfg,
        )
        .unwrap();
        let b2 = decode_beam(
            &encoder,
            &decoder,
            &src,
            &[3, 2],
            Some(&src_mask),
            &beam_cfg,
        )
        .unwrap();
        assert_eq!(b1, b2);
        // Beam search with beam_size = 1 must match greedy decoding exactly.
        let beam1 = decode_beam(
            &encoder,
            &decoder,
            &src,
            &[3, 2],
            Some(&src_mask),
            &BeamSearchConfig::new(1, 5),
        )
        .unwrap();
        for i in 0..2 {
            assert_eq!(beam1[i][0].tokens, greedy[i].tokens);
            assert!((beam1[i][0].score - greedy[i].score).abs() < 1e-6);
        }

        // Invalid beam/config rejected with E404.
        assert_eq!(
            BeamSearchConfig::new(0, 5).validate(10).unwrap_err().code(),
            "E404"
        );
        assert_eq!(
            BeamSearchConfig::new(2, 0).validate(10).unwrap_err().code(),
            "E404"
        );
        assert_eq!(
            Seq2SeqConfig::new(10, 4, 5).validate().unwrap_err().code(),
            "E404"
        );
    }
}
