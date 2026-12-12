//! Object-safe contextual embedding contract (`ContextualEmbedder`), subword-to-word
//! alignment pooling, sliding-window chunking, and multi-layer hidden state mixing.
//!
//! Matches `stanza/models/common/bert_embedding.py` conventions (`STOP-0` ruling 5):
//! - `SubwordPoolingStrategy::default()` is [`SubwordPoolingStrategy::Last`].
//! - `SlidingWindowConfig::default()` uses `overlap = 20` with strict `overlap < max_length`.
//! - `LayerMixMode::WeightedLastK(k)` computes `(sum(layers) / k) + sum(w_i * layer_i)`.

// DD:DQ-128 — Defines object-safe ContextualEmbedder, SubwordBatch, SubwordPoolingStrategy, SlidingWindowConfig, and LayerMix.

use std::ops::Range;

use serde::{Deserialize, Serialize};
use stanza_infra::{Result, StanzaError};

use crate::device::ComputeDevice;
use crate::params::{Param, ParamScope};
use crate::tensor::{ExecutionMode, Shape, Tensor};

/// Default overlap length (in subword tokens) for [`SlidingWindowConfig`] (`bert_embedding.py`).
pub const DEFAULT_SLIDING_WINDOW_OVERLAP: usize = 20;

/// Default maximum subword window length for [`SlidingWindowConfig`].
pub const DEFAULT_SLIDING_WINDOW_MAX_LENGTH: usize = 512;

/// Strongly-typed batch of tokenized subword IDs, attention mask, and optional token-type IDs.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SubwordBatch {
    /// Subword token indices of shape `[batch_size, seq_len]` (`U32`, `I64`, or `U8`).
    pub input_ids: Tensor,
    /// Attention mask of shape `[batch_size, seq_len]` (`1` = valid token, `0` = padding).
    pub attention_mask: Tensor,
    /// Optional segment / token-type IDs of shape `[batch_size, seq_len]`.
    pub token_type_ids: Option<Tensor>,
}

impl SubwordBatch {
    /// Creates and validates a [`SubwordBatch`], returning `E404` on shape or dtype violations.
    pub fn new(
        input_ids: Tensor,
        attention_mask: Tensor,
        token_type_ids: Option<Tensor>,
    ) -> Result<Self> {
        let dims = input_ids.dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
            return Err(StanzaError::layer(format!(
                "SubwordBatch input_ids must be non-empty 2-D [B, S], got shape {}",
                input_ids.shape()
            )));
        }
        if !input_ids.dtype().is_index() {
            return Err(StanzaError::layer(format!(
                "SubwordBatch input_ids must have index dtype (u32, i64, or u8), got {}",
                input_ids.dtype()
            )));
        }
        if attention_mask.dims() != dims {
            return Err(StanzaError::layer(format!(
                "SubwordBatch attention_mask shape {} does not match input_ids shape {}",
                attention_mask.shape(),
                input_ids.shape()
            )));
        }
        if !attention_mask.dtype().is_integer() {
            return Err(StanzaError::layer(format!(
                "SubwordBatch attention_mask must have integer dtype, got {}",
                attention_mask.dtype()
            )));
        }
        if !attention_mask.device().same_device(&input_ids.device()) {
            return Err(StanzaError::device(
                "SubwordBatch attention_mask device does not match input_ids device",
            ));
        }
        if let Some(tti) = &token_type_ids {
            if tti.dims() != dims {
                return Err(StanzaError::layer(format!(
                    "SubwordBatch token_type_ids shape {} does not match input_ids shape {}",
                    tti.shape(),
                    input_ids.shape()
                )));
            }
            if !tti.dtype().is_index() {
                return Err(StanzaError::layer(format!(
                    "SubwordBatch token_type_ids must have index dtype, got {}",
                    tti.dtype()
                )));
            }
            if !tti.device().same_device(&input_ids.device()) {
                return Err(StanzaError::device(
                    "SubwordBatch token_type_ids device does not match input_ids device",
                ));
            }
        }
        Ok(Self {
            input_ids,
            attention_mask,
            token_type_ids,
        })
    }

    /// Returns the batch size `B`.
    pub fn batch_size(&self) -> usize {
        self.input_ids.dims()[0]
    }

    /// Returns the padded subword sequence length `S`.
    pub fn seq_len(&self) -> usize {
        self.input_ids.dims()[1]
    }

    /// Returns the [`ComputeDevice`] hosting this batch.
    pub fn device(&self) -> ComputeDevice {
        self.input_ids.device()
    }
}

/// Strategy for pooling subword hidden representations `[S, H]` into word-level vectors `[W, H]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SubwordPoolingStrategy {
    /// Selects the first subword vector in each word's span.
    First,
    /// Averages all subword vectors in each word's span.
    Mean,
    /// Takes the elementwise maximum across subword vectors in each word's span.
    Max,
    /// Selects the last subword vector in each word's span (upstream `bert_embedding.py` default).
    #[default]
    Last,
}

/// Object-safe, thread-safe contextual embedding backbone interface shared across processors
/// and [`crate::cache::FoundationCache`].
pub trait ContextualEmbedder: Send + Sync {
    /// Returns the logical model identifier (e.g., `"bert-base-multilingual-cased"`).
    fn model_name(&self) -> &str;

    /// Returns the contextual hidden dimension `H`.
    fn hidden_size(&self) -> usize;

    /// Returns the number of transformer encoder layers.
    fn num_layers(&self) -> usize;

    /// Returns the compute device on which this embedder executes.
    fn device(&self) -> &ComputeDevice;

    /// Runs the contextual backbone on a pre-tokenized [`SubwordBatch`], returning `[B, S, H]`.
    fn embed_subwords(&self, batch: &SubwordBatch, mode: ExecutionMode) -> Result<Tensor>;

    /// Tokenizes and embeds raw pre-tokenized sentences (`&[Vec<String>]`), returning one
    /// `[num_words_i, H]` tensor per sentence.
    fn embed_sentences(
        &self,
        sentences: &[Vec<String>],
        mode: ExecutionMode,
    ) -> Result<Vec<Tensor>>;
}

/// Pools a 2-D subword representation tensor `[seq_len, hidden_size]` into word-level vectors
/// `[word_spans.len(), hidden_size]` according to `strategy`.
///
/// Rejects non-2-D tensors, empty spans (`span.start >= span.end`), or out-of-range spans
/// (`span.end > seq_len`) immediately with [`StanzaError::Layer`] (`E404`).
pub fn pool_subwords_to_words(
    subword_embeddings: &Tensor,
    word_spans: &[Range<usize>],
    strategy: SubwordPoolingStrategy,
) -> Result<Tensor> {
    // DD:DQ-128 — Pools subwords to words while rejecting empty or out-of-bounds spans with E404.
    let dims = subword_embeddings.dims();
    if dims.len() != 2 {
        return Err(StanzaError::layer(format!(
            "pool_subwords_to_words expects 2-D tensor [S, H], got shape {}",
            subword_embeddings.shape()
        )));
    }
    if !subword_embeddings.dtype().is_float() {
        return Err(StanzaError::layer(format!(
            "pool_subwords_to_words requires floating-point embeddings, got {}",
            subword_embeddings.dtype()
        )));
    }
    let (seq_len, hidden_size) = (dims[0], dims[1]);
    if word_spans.is_empty() {
        return Tensor::zeros(
            [0, hidden_size],
            subword_embeddings.dtype(),
            &subword_embeddings.device(),
        );
    }

    let mut word_vecs: Vec<Tensor> = Vec::with_capacity(word_spans.len());
    for (word_idx, span) in word_spans.iter().enumerate() {
        if span.start >= span.end {
            return Err(StanzaError::layer(format!(
                "pool_subwords_to_words word {word_idx} has empty or inverted span {}..{}",
                span.start, span.end
            )));
        }
        if span.end > seq_len {
            return Err(StanzaError::layer(format!(
                "pool_subwords_to_words word {word_idx} span {}..{} exceeds subword seq_len {seq_len}",
                span.start, span.end
            )));
        }
        let span_len = span.end - span.start;
        let pooled = match strategy {
            SubwordPoolingStrategy::First => subword_embeddings.narrow(0, span.start, 1)?,
            SubwordPoolingStrategy::Last => subword_embeddings.narrow(0, span.end - 1, 1)?,
            SubwordPoolingStrategy::Mean => {
                let slice = subword_embeddings.narrow(0, span.start, span_len)?;
                slice.mean_keepdim(0)?
            }
            SubwordPoolingStrategy::Max => {
                let slice = subword_embeddings.narrow(0, span.start, span_len)?;
                slice.max_keepdim(0)?
            }
        };
        word_vecs.push(pooled);
    }

    let refs: Vec<&Tensor> = word_vecs.iter().collect();
    let out = Tensor::cat(&refs, 0)?;
    debug_assert_eq!(out.shape(), Shape::new([word_spans.len(), hidden_size]));
    Ok(out)
}

/// Configuration for splitting long subword sequences into overlapping windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SlidingWindowConfig {
    /// Maximum subword sequence length per window (default `512`).
    pub max_length: usize,
    /// Number of overlapping tokens shared between consecutive windows (default `20`).
    pub overlap: usize,
}

impl Default for SlidingWindowConfig {
    fn default() -> Self {
        Self {
            max_length: DEFAULT_SLIDING_WINDOW_MAX_LENGTH,
            overlap: DEFAULT_SLIDING_WINDOW_OVERLAP,
        }
    }
}

impl SlidingWindowConfig {
    /// Creates a [`SlidingWindowConfig`] with explicit `max_length` and `overlap`.
    pub const fn new(max_length: usize, overlap: usize) -> Self {
        Self {
            max_length,
            overlap,
        }
    }

    /// Validates that `max_length > 0` and `overlap < max_length`, returning `E404` otherwise.
    pub fn validate(&self) -> Result<()> {
        if self.max_length == 0 {
            return Err(StanzaError::layer(
                "SlidingWindowConfig requires max_length > 0, got 0",
            ));
        }
        if self.overlap >= self.max_length {
            return Err(StanzaError::layer(format!(
                "SlidingWindowConfig requires overlap ({}) < max_length ({})",
                self.overlap, self.max_length
            )));
        }
        Ok(())
    }

    /// Returns the effective window stride (`max_length - overlap`).
    pub const fn stride(&self) -> usize {
        self.max_length - self.overlap
    }
}

/// Splits a sequence of `total_len` tokens into overlapping index ranges covered by `config`.
///
/// Every index in `0..total_len` belongs to at least one window. Returns an empty `Vec` when
/// `total_len == 0`.
pub fn split_into_windows(
    total_len: usize,
    config: &SlidingWindowConfig,
) -> Result<Vec<Range<usize>>> {
    // DD:DQ-128 — Splits long subword sequences into overlapping windows with overlap < max_length validation.
    config.validate()?;
    if total_len == 0 {
        return Ok(Vec::new());
    }
    let stride = config.stride();
    let mut windows = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + config.max_length).min(total_len);
        windows.push(start..end);
        if end == total_len {
            break;
        }
        start += stride;
    }
    Ok(windows)
}

/// Merges overlapping window embeddings (`[win_len_i, H]`) back into a single `[total_len, H]`
/// sequence tensor by averaging overlapping positions (differentiable via tensor operations).
pub fn merge_window_embeddings(
    window_embeddings: &[Tensor],
    windows: &[Range<usize>],
    total_len: usize,
) -> Result<Tensor> {
    // DD:DQ-128 — Merges sliding-window representations by averaging overlapping token positions.
    if window_embeddings.len() != windows.len() {
        return Err(StanzaError::layer(format!(
            "merge_window_embeddings count mismatch: {} tensors vs {} ranges",
            window_embeddings.len(),
            windows.len()
        )));
    }
    if windows.is_empty() {
        return Err(StanzaError::layer(
            "merge_window_embeddings requires at least one window",
        ));
    }
    if total_len == 0 {
        return Err(StanzaError::layer(
            "merge_window_embeddings requires total_len > 0",
        ));
    }

    let first_dims = window_embeddings[0].dims();
    if first_dims.len() != 2 {
        return Err(StanzaError::layer(format!(
            "merge_window_embeddings expects 2-D window tensors [L, H], got {}",
            window_embeddings[0].shape()
        )));
    }
    let hidden_size = first_dims[1];
    let dtype = window_embeddings[0].dtype();
    let dev = window_embeddings[0].device();

    // Validate all windows upfront and collect contributions per position.
    let mut per_pos: Vec<Vec<Tensor>> = vec![Vec::new(); total_len];
    for (idx, (emb, range)) in window_embeddings.iter().zip(windows.iter()).enumerate() {
        let dims = emb.dims();
        if dims.len() != 2 || dims[1] != hidden_size {
            return Err(StanzaError::layer(format!(
                "window {idx} has incompatible shape {}, expected [*, {hidden_size}]",
                emb.shape()
            )));
        }
        if !emb.device().same_device(&dev) {
            return Err(StanzaError::device(format!(
                "window {idx} device {} does not match window 0 device {dev}",
                emb.device()
            )));
        }
        let expected_len = range.end.saturating_sub(range.start);
        if range.start >= range.end || range.end > total_len || dims[0] != expected_len {
            return Err(StanzaError::layer(format!(
                "window {idx} range {}..{} does not match tensor length {} or total_len {total_len}",
                range.start, range.end, dims[0]
            )));
        }
        for local_pos in 0..expected_len {
            let row = emb.narrow(0, local_pos, 1)?;
            per_pos[range.start + local_pos].push(row);
        }
    }

    let mut merged_rows: Vec<Tensor> = Vec::with_capacity(total_len);
    for (pos, contributors) in per_pos.into_iter().enumerate() {
        if contributors.is_empty() {
            return Err(StanzaError::layer(format!(
                "merge_window_embeddings position {pos} is not covered by any window"
            )));
        }
        if contributors.len() == 1 {
            merged_rows.push(contributors[0].clone());
        } else {
            let refs: Vec<&Tensor> = contributors.iter().collect();
            let stacked = Tensor::cat(&refs, 0)?; // [count, H]
            let avg = stacked.mean_keepdim(0)?.to_dtype(dtype)?;
            merged_rows.push(avg);
        }
    }

    let refs: Vec<&Tensor> = merged_rows.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Strategy for combining hidden states across transformer layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LayerMixMode {
    /// Uses only the top (last) transformer layer.
    #[default]
    LastLayer,
    /// Uniform average of the last `k` layers (`k >= 1`).
    MeanLastK(usize),
    /// Residual weighted average of the last `k` layers:
    /// `(sum(layers) / k) + sum(w_i * layer_i)` with zero-initialized learnable weights `w_i`
    /// (`bert_embedding.py` `bert_mix_layers` convention).
    WeightedLastK(usize),
}

/// Differentiable multi-layer hidden-state mixer matching `stanza/models/common/bert_embedding.py`.
#[derive(Debug, Clone)]
pub struct LayerMix {
    mode: LayerMixMode,
    weights: Option<Param>,
}

impl LayerMix {
    /// Creates a [`LayerMix`] under `scope`.
    ///
    /// For [`LayerMixMode::WeightedLastK`]`(k)`, registers a zero-initialized `[k]` parameter
    /// `"layer_weights"` so the initial output equals the exact uniform average of the last `k`
    /// layers (`(sum(layers) / k) + sum(w_i * layer_i)`). Rejects `k == 0` with `E404`.
    pub fn new(scope: &ParamScope, mode: LayerMixMode) -> Result<Self> {
        // DD:DQ-128 — Implements residual WeightedLastK(k) formula matching bert_embedding.py.
        let weights = match mode {
            LayerMixMode::LastLayer => None,
            LayerMixMode::MeanLastK(k) => {
                if k == 0 {
                    return Err(StanzaError::layer(
                        "LayerMixMode::MeanLastK requires k >= 1, got 0",
                    ));
                }
                None
            }
            LayerMixMode::WeightedLastK(k) => {
                if k == 0 {
                    return Err(StanzaError::layer(
                        "LayerMixMode::WeightedLastK requires k >= 1, got 0",
                    ));
                }
                let dtype = scope.default_dtype();
                let w = scope.get_or_init("layer_weights", [k], dtype, true, |s, dt, d| {
                    Tensor::zeros(s, dt, d)
                })?;
                Some(w)
            }
        };
        Ok(Self { mode, weights })
    }

    /// Returns the configured [`LayerMixMode`].
    pub const fn mode(&self) -> LayerMixMode {
        self.mode
    }

    /// Returns the optional learnable residual weight [`Param`] (`[k]`) for `WeightedLastK`.
    pub fn weights(&self) -> Option<&Param> {
        self.weights.as_ref()
    }

    /// Combines an ordered slice of layer hidden tensors (all sharing identical shape and device).
    ///
    /// Rejects empty `layers`, mismatched shapes/devices, or `k > layers.len()` with `E404`/`E402`.
    pub fn forward(&self, layers: &[Tensor], exec_mode: ExecutionMode) -> Result<Tensor> {
        if layers.is_empty() {
            return Err(StanzaError::layer(
                "LayerMix::forward requires at least one layer tensor",
            ));
        }
        let ref_shape = layers[0].shape();
        let ref_dev = layers[0].device();
        for (i, layer) in layers.iter().enumerate().skip(1) {
            if layer.shape() != ref_shape {
                return Err(StanzaError::layer(format!(
                    "LayerMix layer {i} shape {} does not match layer 0 shape {ref_shape}",
                    layer.shape()
                )));
            }
            if !layer.device().same_device(&ref_dev) {
                return Err(StanzaError::device(format!(
                    "LayerMix layer {i} device {} does not match layer 0 device {ref_dev}",
                    layer.device()
                )));
            }
        }

        match self.mode {
            LayerMixMode::LastLayer => Ok(layers[layers.len() - 1].clone()),
            LayerMixMode::MeanLastK(k) => {
                if k > layers.len() {
                    return Err(StanzaError::layer(format!(
                        "LayerMix MeanLastK({k}) exceeds available layer count ({})",
                        layers.len()
                    )));
                }
                let slice = &layers[layers.len() - k..];
                let mut acc = slice[0].clone();
                for layer in &slice[1..] {
                    acc = acc.add(layer)?;
                }
                acc.affine(1.0 / (k as f64), 0.0)
            }
            LayerMixMode::WeightedLastK(k) => {
                if k > layers.len() {
                    return Err(StanzaError::layer(format!(
                        "LayerMix WeightedLastK({k}) exceeds available layer count ({})",
                        layers.len()
                    )));
                }
                let w_param = self.weights.as_ref().ok_or_else(|| {
                    StanzaError::layer("LayerMix WeightedLastK missing layer_weights parameter")
                })?;
                if !w_param.device().same_device(&ref_dev) {
                    return Err(StanzaError::device(
                        "LayerMix layer_weights device does not match input layers device",
                    ));
                }
                let w = match exec_mode {
                    ExecutionMode::Eval => w_param.as_eval_tensor(),
                    ExecutionMode::Train => w_param.as_tensor(),
                };
                let slice = &layers[layers.len() - k..];

                // Residual weighted average: (sum(layers) / k) + sum(w_i * layer_i)
                let mut sum_layers = slice[0].clone();
                for layer in &slice[1..] {
                    sum_layers = sum_layers.add(layer)?;
                }
                let base_mean = sum_layers.affine(1.0 / (k as f64), 0.0)?;

                let mut weighted_delta: Option<Tensor> = None;
                for (i, layer) in slice.iter().enumerate() {
                    let wi = w.narrow(0, i, 1)?; // [1]
                    let term = layer.broadcast_mul(&wi)?;
                    weighted_delta = Some(match weighted_delta {
                        Some(acc) => acc.add(&term)?,
                        None => term,
                    });
                }
                match weighted_delta {
                    Some(delta) => base_mean.add(&delta),
                    None => Ok(base_mean),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DType;
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pooling_types_and_trait_object_are_send_and_sync() {
        assert_send_sync::<SubwordBatch>();
        assert_send_sync::<SubwordPoolingStrategy>();
        assert_send_sync::<SlidingWindowConfig>();
        assert_send_sync::<LayerMixMode>();
        assert_send_sync::<LayerMix>();
        assert_send_sync::<std::sync::Arc<dyn ContextualEmbedder>>();
        assert_eq!(
            SubwordPoolingStrategy::default(),
            SubwordPoolingStrategy::Last
        );
        assert_eq!(SlidingWindowConfig::default().overlap, 20);
    }

    #[test]
    fn pool_subwords_supports_all_four_strategies_and_rejects_bad_spans() {
        let dev = ComputeDevice::cpu();
        // 4 subwords x 2 dims: [[1, 10], [3, 2], [5, 8], [7, 4]]
        let sw = Tensor::from_slice_f32(&[1.0, 10.0, 3.0, 2.0, 5.0, 8.0, 7.0, 4.0], [4, 2], &dev)
            .unwrap();
        let spans = [0..2, 2..4];

        let first = pool_subwords_to_words(&sw, &spans, SubwordPoolingStrategy::First).unwrap();
        assert_eq!(first.to_vec_f32().unwrap(), vec![1.0, 10.0, 5.0, 8.0]);

        let last = pool_subwords_to_words(&sw, &spans, SubwordPoolingStrategy::Last).unwrap();
        assert_eq!(last.to_vec_f32().unwrap(), vec![3.0, 2.0, 7.0, 4.0]);

        let mean = pool_subwords_to_words(&sw, &spans, SubwordPoolingStrategy::Mean).unwrap();
        assert_eq!(mean.to_vec_f32().unwrap(), vec![2.0, 6.0, 6.0, 6.0]);

        let max = pool_subwords_to_words(&sw, &spans, SubwordPoolingStrategy::Max).unwrap();
        assert_eq!(max.to_vec_f32().unwrap(), vec![3.0, 10.0, 7.0, 8.0]);

        // Empty span and out-of-bounds span -> E404.
        let empty_span = 1..1;
        assert_eq!(
            pool_subwords_to_words(
                &sw,
                std::slice::from_ref(&empty_span),
                SubwordPoolingStrategy::Last,
            )
            .unwrap_err()
            .code(),
            "E404"
        );
        let oob_span = 2..5;
        assert_eq!(
            pool_subwords_to_words(
                &sw,
                std::slice::from_ref(&oob_span),
                SubwordPoolingStrategy::Last,
            )
            .unwrap_err()
            .code(),
            "E404"
        );
    }

    #[test]
    fn sliding_windows_split_merge_and_layer_mix_residual_formula() {
        let dev = ComputeDevice::cpu();
        let cfg = SlidingWindowConfig::new(4, 2);
        let wins = split_into_windows(6, &cfg).unwrap();
        assert_eq!(wins, vec![0..4, 2..6]);

        let w0 = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [4, 1], &dev).unwrap();
        let w1 = Tensor::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], [4, 1], &dev).unwrap();
        let merged = merge_window_embeddings(&[w0, w1], &wins, 6).unwrap();
        // Positions 2 and 3 overlap: (3+5)/2 = 4.0, (4+6)/2 = 5.0
        assert_eq!(
            merged.to_vec_f32().unwrap(),
            vec![1.0, 2.0, 4.0, 5.0, 7.0, 8.0]
        );

        // overlap >= max_length -> E404.
        assert_eq!(
            SlidingWindowConfig::new(4, 4)
                .validate()
                .unwrap_err()
                .code(),
            "E404"
        );

        // LayerMix WeightedLastK(2): (L0 + L1)/2 + w0*L0 + w1*L1
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mix = LayerMix::new(&store.scope("mix"), LayerMixMode::WeightedLastK(2)).unwrap();
        let l0 = Tensor::from_slice_f32(&[2.0, 4.0], [2], &dev).unwrap();
        let l1 = Tensor::from_slice_f32(&[6.0, 8.0], [2], &dev).unwrap();

        // Zero-initialized weights => exact uniform mean [4.0, 6.0].
        let out0 = mix
            .forward(&[l0.clone(), l1.clone()], ExecutionMode::Eval)
            .unwrap();
        assert_eq!(out0.to_vec_f32().unwrap(), vec![4.0, 6.0]);

        // Set weights [0.5, -0.25] => [4 + 1 - 1.5, 6 + 2 - 2] = [3.5, 6.0]
        mix.weights()
            .unwrap()
            .set(&Tensor::from_slice_f32(&[0.5, -0.25], [2], &dev).unwrap())
            .unwrap();
        let out1 = mix.forward(&[l0, l1], ExecutionMode::Train).unwrap();
        assert_eq!(out1.to_vec_f32().unwrap(), vec![3.5, 6.0]);
        let grads = out1.sum_all().unwrap().backward().unwrap();
        assert!(
            grads
                .get_by_id(mix.weights().unwrap().tensor_id())
                .is_some()
        );

        // Invalid k -> E404.
        assert_eq!(
            LayerMix::new(&store.scope("bad"), LayerMixMode::WeightedLastK(0))
                .unwrap_err()
                .code(),
            "E404"
        );
    }
}
