//! Linear-chain Conditional Random Field (`LinearChainCrf`) with differentiable log-space
//! forward loss and deterministic Viterbi decoding matching `stanza/models/common/crf.py`.

// DD:DQ-122 — Implements log-space LinearChainCrf matching upstream transitions[from, to] and pad_mask conventions.

use stanza_resf_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::params::{Param, ParamScope};
use crate::tensor::{ExecutionMode, Tensor};

/// Configuration for [`LinearChainCrf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CrfConfig {
    /// Number of discrete output tags (must be `>= 1`).
    pub num_tags: usize,
    /// When `true` (default), divides total NLL by batch size; when `false`, divides by valid token count + `1e-8`.
    pub batch_average: bool,
}

impl CrfConfig {
    /// Creates a [`CrfConfig`] with `batch_average = true` (matching upstream `CRFLoss`).
    pub const fn new(num_tags: usize) -> Self {
        Self {
            num_tags,
            batch_average: true,
        }
    }

    /// Sets whether loss is averaged per sequence (`true`) or per valid token (`false`).
    pub const fn with_batch_average(mut self, batch_average: bool) -> Self {
        self.batch_average = batch_average;
        self
    }

    /// Validates configuration constraints.
    pub fn validate(&self) -> Result<()> {
        if self.num_tags == 0 {
            return Err(StanzaError::layer("CrfConfig requires num_tags > 0, got 0"));
        }
        Ok(())
    }
}

/// Optimal tag sequence and total path score returned by [`LinearChainCrf::viterbi_decode`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ViterbiPath {
    /// Decoded optimal tag IDs for the valid positions of a sequence.
    pub tags: Vec<usize>,
    /// Unnormalized log-space path score of `tags`.
    pub score: f64,
}

/// Stateless linear-chain CRF layer matching `stanza/models/common/crf.py`.
///
/// Transition matrix `_transitions` has shape `[num_tags, num_tags]` where entry `[i, j]` is the
/// transition score from tag `i` at step `t - 1` to tag `j` at step `t` (no separate start/end
/// transition vectors, matching upstream `CRFLoss`).
#[derive(Debug, Clone)]
pub struct LinearChainCrf {
    config: CrfConfig,
    transitions: Param,
}

impl LinearChainCrf {
    /// Creates a zero-initialized [`LinearChainCrf`] registering `"_transitions"` under `scope`.
    pub fn new(scope: &ParamScope, config: CrfConfig) -> Result<Self> {
        // DD:DQ-122 — Registers zero-initialized _transitions[from, to] matching upstream CRFLoss.
        config.validate()?;
        let dtype = scope.default_dtype();
        let transitions = scope.get_or_init(
            "_transitions",
            [config.num_tags, config.num_tags],
            dtype,
            true,
            |shape, dt, dev| Tensor::zeros(shape, dt, dev),
        )?;
        Ok(Self {
            config,
            transitions,
        })
    }

    /// Returns the immutable [`CrfConfig`].
    pub const fn config(&self) -> &CrfConfig {
        &self.config
    }

    /// Returns the transition matrix [`Param`] (`[num_tags, num_tags]`, `transitions[from, to]`).
    pub fn transitions(&self) -> &Param {
        &self.transitions
    }

    /// Computes the differentiable log-space CRF negative log-likelihood loss.
    ///
    /// Follows `crf.py` conventions:
    /// - `emissions`: `[B, T, num_tags]` floating-point unary potentials (all finite).
    /// - `pad_mask`: `[B, T]` integer mask where non-zero (`1`) denotes **padding** and `0` denotes valid tokens.
    /// - `tags`: `[B, T]` integer gold tag indices (`U32`, `I64`, or `U8`) in `0..num_tags`.
    pub fn forward_loss(
        &self,
        emissions: &Tensor,
        pad_mask: &Tensor,
        tags: &Tensor,
        mode: ExecutionMode,
    ) -> Result<Tensor> {
        // DD:DQ-122 — Computes exact log-space Forward partition function and gold path score with full autograd support.
        let (batch_size, seq_len, num_tags) = self.validate_emissions(emissions)?;
        self.validate_mask_and_tags(
            pad_mask,
            tags,
            batch_size,
            seq_len,
            num_tags,
            &emissions.device(),
        )?;

        let dtype = emissions.dtype();
        let dev = emissions.device();
        let trans = match mode {
            ExecutionMode::Eval => self.transitions.as_eval_tensor(),
            ExecutionMode::Train => self.transitions.as_tensor(),
        };

        // Convert pad_mask to U8 {0, 1} (1 = padding) and float valid mask {0.0, 1.0} (1.0 = valid).
        let zero_mask = Tensor::zeros(pad_mask.shape(), pad_mask.dtype(), &dev)?;
        let pad_u8 = pad_mask.ne(&zero_mask)?; // [B, T] U8: 1 = pad, 0 = valid
        let pad_f = pad_u8.to_dtype(dtype)?;
        let valid_f = pad_f.affine(-1.0, 1.0)?;

        // 1. Unary score: sum_{t valid} emissions[b, t, tags[b, t]]
        let tags_idx = tags.unsqueeze(2)?; // [B, T, 1]
        let unary_per_step = emissions.gather(&tags_idx, 2)?.squeeze(2)?; // [B, T]
        let unary_scores = unary_per_step.mul(&valid_f)?.sum_dim(1)?; // [B]

        // 2. Binary transition score: sum_{t=1..T, valid} trans[tags[b, t-1], tags[b, t]]
        let binary_scores = if seq_len > 1 {
            let from_tags = tags.narrow(1, 0, seq_len - 1)?; // [B, T-1]
            let to_tags = tags.narrow(1, 1, seq_len - 1)?; // [B, T-1]
            let flat_from = extract_tag_ids(&from_tags)?;
            let flat_to = extract_tag_ids(&to_tags)?;
            let flat_indices: Vec<u32> = flat_from
                .iter()
                .zip(flat_to.iter())
                .map(|(&f, &t)| (f * num_tags + t) as u32)
                .collect();
            let flat_idx_t = Tensor::from_slice_u32(&flat_indices, [flat_indices.len()], &dev)?;
            let flat_trans = trans.reshape([num_tags * num_tags])?;
            let gathered = flat_trans
                .index_select(&flat_idx_t, 0)?
                .reshape([batch_size, seq_len - 1])?;
            let valid_trans = valid_f.narrow(1, 1, seq_len - 1)?;
            gathered.mul(&valid_trans)?.sum_dim(1)?
        } else {
            Tensor::zeros([batch_size], dtype, &dev)?
        };

        // 3. Log-space partition function via Forward algorithm.
        let mut alphas = emissions.narrow(1, 0, 1)?.squeeze(1)?; // [B, C]
        let trans_b = trans.unsqueeze(0)?; // [1, C, C]
        for t in 1..seq_len {
            let emit_t = emissions.narrow(1, t, 1)?.squeeze(1)?; // [B, C]
            // scores[b, prev, next] = alphas[b, prev] + trans[prev, next]
            let trans_scores = alphas.unsqueeze(2)?.broadcast_add(&trans_b)?; // [B, C, C]
            let next_alphas = emit_t.add(&trans_scores.logsumexp(1, false)?)?; // [B, C]
            let pad_t = pad_u8
                .narrow(1, t, 1)?
                .broadcast_as([batch_size, num_tags])?;
            // Where pad_t != 0, carry previous alphas unchanged.
            alphas = pad_t.where_cond(&alphas, &next_alphas)?;
        }
        let mut log_norm = alphas.logsumexp(1, false)?; // [B]

        // If an entire sequence is masked (all padding), zero its log_norm (matching crf.py:103-104).
        let valid_counts = valid_f.sum_dim(1)?; // [B]
        let zero_b = Tensor::zeros([batch_size], dtype, &dev)?;
        let has_any_valid = valid_counts.gt(&zero_b)?; // U8: 1 if any valid token
        log_norm = has_any_valid.where_cond(&log_norm, &zero_b)?;

        let log_likelihood = unary_scores.add(&binary_scores)?.sub(&log_norm)?;
        let total_nll = log_likelihood.neg()?.sum_all()?;

        if self.config.batch_average {
            total_nll.affine(1.0 / (batch_size as f64), 0.0)
        } else {
            let denom = valid_counts.sum_all()?.affine(1.0, 1e-8)?;
            total_nll.div(&denom)
        }
    }

    /// Convenience loss wrapper accepting valid sequence `lengths` instead of an explicit `pad_mask`.
    pub fn forward_loss_with_lengths(
        &self,
        emissions: &Tensor,
        lengths: &[usize],
        tags: &Tensor,
        mode: ExecutionMode,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, _num_tags) = self.validate_emissions(emissions)?;
        let pad_mask = pad_mask_from_lengths(lengths, batch_size, seq_len, &emissions.device())?;
        self.forward_loss(emissions, &pad_mask, tags, mode)
    }

    /// Decodes optimal tag sequences deterministically using Viterbi dynamic programming.
    ///
    /// Rejects non-3-D emissions, non-finite values, batch/length mismatches, zero-length sequences,
    /// or lengths exceeding `seq_len` with `E404` or `E401`.
    pub fn viterbi_decode(
        &self,
        emissions: &Tensor,
        lengths: &[usize],
    ) -> Result<Vec<ViterbiPath>> {
        // DD:DQ-122 — Runs deterministic f64 Viterbi DP with earliest-index tie-breaking matching crf.py.
        let (batch_size, seq_len, num_tags) = self.validate_emissions(emissions)?;
        if lengths.len() != batch_size {
            return Err(StanzaError::layer(format!(
                "CRF viterbi_decode lengths count ({}) does not match batch size ({batch_size})",
                lengths.len()
            )));
        }
        for (b, &len) in lengths.iter().enumerate() {
            if len == 0 || len > seq_len {
                return Err(StanzaError::layer(format!(
                    "CRF viterbi_decode sequence {b} length ({len}) must be in 1..={seq_len}"
                )));
            }
        }

        let cpu = ComputeDevice::cpu();
        let emit_vals = emissions
            .to_device(&cpu)?
            .to_dtype(DType::F64)?
            .to_vec_f64()?;
        let trans_vals = self
            .transitions
            .as_eval_tensor()
            .to_device(&cpu)?
            .to_dtype(DType::F64)?
            .to_vec_f64()?;
        if !trans_vals.iter().all(|v| v.is_finite()) {
            return Err(StanzaError::tensor(
                "CRF transition matrix contains non-finite values",
            ));
        }

        let mut results = Vec::with_capacity(batch_size);
        for (b, &len) in lengths.iter().enumerate() {
            let mut trellis = vec![vec![0.0f64; num_tags]; len];
            let mut backpointers = vec![vec![0usize; num_tags]; len];

            for j in 0..num_tags {
                trellis[0][j] = emit_vals[(b * seq_len) * num_tags + j];
            }

            for t in 1..len {
                for j in 0..num_tags {
                    let emit_tj = emit_vals[(b * seq_len + t) * num_tags + j];
                    let mut best_prev = 0usize;
                    let mut best_val = trellis[t - 1][0] + trans_vals[j];
                    for i in 1..num_tags {
                        let cand = trellis[t - 1][i] + trans_vals[i * num_tags + j];
                        if cand > best_val {
                            best_val = cand;
                            best_prev = i;
                        }
                    }
                    trellis[t][j] = emit_tj + best_val;
                    backpointers[t][j] = best_prev;
                }
            }

            let mut best_last = 0usize;
            let mut best_score = trellis[len - 1][0];
            for (j, &val) in trellis[len - 1].iter().enumerate().skip(1) {
                if val > best_score {
                    best_score = val;
                    best_last = j;
                }
            }

            let mut path = vec![0usize; len];
            path[len - 1] = best_last;
            for t in (1..len).rev() {
                path[t - 1] = backpointers[t][path[t]];
            }
            results.push(ViterbiPath {
                tags: path,
                score: best_score,
            });
        }
        Ok(results)
    }

    /// Convenience Viterbi decoder deriving valid sequence lengths from a `pad_mask` (`1` = padding).
    pub fn viterbi_decode_with_mask(
        &self,
        emissions: &Tensor,
        pad_mask: &Tensor,
    ) -> Result<Vec<ViterbiPath>> {
        let (batch_size, seq_len, _num_tags) = self.validate_emissions(emissions)?;
        if pad_mask.dims() != [batch_size, seq_len] {
            return Err(StanzaError::layer(format!(
                "CRF pad_mask shape mismatch: expected [{batch_size}, {seq_len}], got {}",
                pad_mask.shape()
            )));
        }
        if !pad_mask.dtype().is_integer() {
            return Err(StanzaError::layer(format!(
                "CRF pad_mask must have integer dtype, got {}",
                pad_mask.dtype()
            )));
        }
        let cpu = ComputeDevice::cpu();
        let mask_u8 = pad_mask
            .ne(&Tensor::zeros(
                pad_mask.shape(),
                pad_mask.dtype(),
                &pad_mask.device(),
            )?)?
            .to_device(&cpu)?
            .to_vec_u8()?;
        let mut lengths = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let row = &mask_u8[b * seq_len..(b + 1) * seq_len];
            let valid_len = row.iter().take_while(|&&m| m == 0).count();
            if valid_len == 0 || row[valid_len..].contains(&0) {
                return Err(StanzaError::layer(format!(
                    "CRF viterbi_decode_with_mask sequence {b} must have contiguous leading valid tokens"
                )));
            }
            lengths.push(valid_len);
        }
        self.viterbi_decode(emissions, &lengths)
    }

    fn validate_emissions(&self, emissions: &Tensor) -> Result<(usize, usize, usize)> {
        let dims = emissions.dims();
        if dims.len() != 3 {
            return Err(StanzaError::layer(format!(
                "CRF emissions must be 3-D [B, T, num_tags], got shape {}",
                emissions.shape()
            )));
        }
        if !emissions.dtype().is_float() {
            return Err(StanzaError::layer(format!(
                "CRF emissions must be floating-point, got {}",
                emissions.dtype()
            )));
        }
        let (batch_size, seq_len, num_tags) = (dims[0], dims[1], dims[2]);
        if batch_size == 0 || seq_len == 0 {
            return Err(StanzaError::layer(format!(
                "CRF emissions require non-empty batch and sequence dims, got {}",
                emissions.shape()
            )));
        }
        if num_tags != self.config.num_tags {
            return Err(StanzaError::layer(format!(
                "CRF emissions num_tags mismatch: expected {}, got {num_tags}",
                self.config.num_tags
            )));
        }
        if !emissions.device().same_device(&self.transitions.device()) {
            return Err(StanzaError::device(
                "CRF emissions device does not match transition matrix device",
            ));
        }
        if !emissions.is_all_finite()? {
            return Err(StanzaError::tensor(
                "CRF emissions contain non-finite (NaN/Inf) values",
            ));
        }
        Ok((batch_size, seq_len, num_tags))
    }

    fn validate_mask_and_tags(
        &self,
        pad_mask: &Tensor,
        tags: &Tensor,
        batch_size: usize,
        seq_len: usize,
        num_tags: usize,
        dev: &ComputeDevice,
    ) -> Result<()> {
        if !pad_mask.device().same_device(dev) || !tags.device().same_device(dev) {
            return Err(StanzaError::device(
                "CRF pad_mask and tags must reside on the same device as emissions",
            ));
        }
        if pad_mask.dims() != [batch_size, seq_len] {
            return Err(StanzaError::layer(format!(
                "CRF pad_mask shape mismatch: expected [{batch_size}, {seq_len}], got {}",
                pad_mask.shape()
            )));
        }
        if !pad_mask.dtype().is_integer() {
            return Err(StanzaError::layer(format!(
                "CRF pad_mask must have integer dtype, got {}",
                pad_mask.dtype()
            )));
        }
        if tags.dims() != [batch_size, seq_len] {
            return Err(StanzaError::layer(format!(
                "CRF tags shape mismatch: expected [{batch_size}, {seq_len}], got {}",
                tags.shape()
            )));
        }
        if !tags.dtype().is_index() {
            return Err(StanzaError::layer(format!(
                "CRF tags must have index dtype (u32, i64, or u8), got {}",
                tags.dtype()
            )));
        }
        let ids = extract_tag_ids(tags)?;
        for (pos, &id) in ids.iter().enumerate() {
            if id >= num_tags {
                return Err(StanzaError::layer(format!(
                    "CRF tag index {id} at flat position {pos} out of bounds for num_tags {num_tags}"
                )));
            }
        }
        Ok(())
    }
}

fn pad_mask_from_lengths(
    lengths: &[usize],
    batch_size: usize,
    seq_len: usize,
    dev: &ComputeDevice,
) -> Result<Tensor> {
    if lengths.len() != batch_size {
        return Err(StanzaError::layer(format!(
            "CRF lengths count ({}) does not match batch size ({batch_size})",
            lengths.len()
        )));
    }
    let mut vals = vec![1u8; batch_size * seq_len];
    for (b, &len) in lengths.iter().enumerate() {
        if len > seq_len {
            return Err(StanzaError::layer(format!(
                "CRF sequence {b} length ({len}) exceeds seq_len ({seq_len})"
            )));
        }
        for t in 0..len {
            vals[b * seq_len + t] = 0;
        }
    }
    Tensor::from_slice_u8(&vals, [batch_size, seq_len], dev)
}

fn extract_tag_ids(tags: &Tensor) -> Result<Vec<usize>> {
    let cpu = tags.to_device(&ComputeDevice::cpu())?;
    match cpu.dtype() {
        DType::U32 => Ok(cpu.to_vec_u32()?.into_iter().map(|v| v as usize).collect()),
        DType::U8 => Ok(cpu.to_vec_u8()?.into_iter().map(|v| v as usize).collect()),
        DType::I64 => {
            let raw = cpu.to_vec_i64()?;
            let mut out = Vec::with_capacity(raw.len());
            for (pos, v) in raw.into_iter().enumerate() {
                if v < 0 {
                    return Err(StanzaError::layer(format!(
                        "CRF tag index {v} at flat position {pos} is negative"
                    )));
                }
                out.push(v as usize);
            }
            Ok(out)
        }
        other => Err(StanzaError::layer(format!(
            "CRF tags must have index dtype (u32, i64, or u8), got {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn crf_types_are_send_and_sync() {
        assert_send_sync::<CrfConfig>();
        assert_send_sync::<ViterbiPath>();
        assert_send_sync::<LinearChainCrf>();
    }

    #[test]
    fn crf_loss_and_viterbi_match_exact_brute_force_enumeration_and_backprop() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let num_tags = 3usize;
        let crf = LinearChainCrf::new(&store.scope("crf"), CrfConfig::new(num_tags)).unwrap();

        // Non-trivial asymmetric transition matrix: transitions[from, to].
        let trans_vals = [0.2f32, -0.5, 0.8, 0.4, 0.1, -0.3, -0.2, 0.7, 0.05];
        crf.transitions()
            .set(&Tensor::from_slice_f32(&trans_vals, [3, 3], &dev).unwrap())
            .unwrap();

        // Batch of 2 sequences with valid lengths [4, 2] (padded seq_len = 4).
        #[rustfmt::skip]
        let emit_vals = [
            // Seq 0 (len 4)
             0.5f32, -0.2,  0.3,
            -0.1,     0.9,  0.2,
             0.7,     0.1, -0.4,
             0.2,    -0.3,  0.6,
            // Seq 1 (len 2, steps 2..4 are padding)
             1.1,    -0.5,  0.0,
            -0.2,     0.4,  0.8,
            99.0,    99.0, 99.0,
            99.0,    99.0, 99.0,
        ];
        let emissions = Tensor::from_slice_f32(&emit_vals, [2, 4, 3], &dev).unwrap();
        let tags = Tensor::from_slice_u32(&[0, 1, 2, 0, 0, 2, 0, 0], [2, 4], &dev).unwrap();
        let lengths = [4usize, 2];

        // Exact brute-force enumeration over all C^L tag sequences for each batch element.
        let mut expected_total_nll = 0.0f64;
        let mut expected_viterbi: Vec<(Vec<usize>, f64)> = Vec::new();
        let gold_seqs: [&[usize]; 2] = [&[0, 1, 2, 0], &[0, 2]];

        for (b, &len) in lengths.iter().enumerate() {
            let total_paths = num_tags.pow(len as u32);
            let mut path_scores = Vec::with_capacity(total_paths);
            let mut best_score = f64::NEG_INFINITY;
            let mut best_path = Vec::new();
            let mut gold_score = 0.0f64;

            for code in 0..total_paths {
                let mut seq = vec![0usize; len];
                let mut rem = code;
                for pos in (0..len).rev() {
                    seq[pos] = rem % num_tags;
                    rem /= num_tags;
                }
                let mut sc = 0.0f64;
                for (t, &tag) in seq.iter().enumerate() {
                    sc += emit_vals[(b * 4 + t) * num_tags + tag] as f64;
                    if t > 0 {
                        sc += trans_vals[seq[t - 1] * num_tags + tag] as f64;
                    }
                }
                path_scores.push(sc);
                if seq.as_slice() == gold_seqs[b] {
                    gold_score = sc;
                }
                if sc > best_score {
                    best_score = sc;
                    best_path = seq;
                }
            }
            let max_s = path_scores
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let log_z = max_s
                + path_scores
                    .iter()
                    .map(|&s| (s - max_s).exp())
                    .sum::<f64>()
                    .ln();
            expected_total_nll += -(gold_score - log_z);
            expected_viterbi.push((best_path, best_score));
        }
        let expected_loss = expected_total_nll / 2.0;

        let loss = crf
            .forward_loss_with_lengths(&emissions, &lengths, &tags, ExecutionMode::Train)
            .unwrap();
        let got_loss = loss.to_scalar_f32().unwrap() as f64;
        assert!(
            (got_loss - expected_loss).abs() < 1e-5,
            "got {got_loss}, expected {expected_loss}"
        );

        // Verify analytical gradient via finite difference on _transitions.
        let grads = loss.backward().unwrap();
        let grad_trans = grads
            .get_by_id(crf.transitions().tensor_id())
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let eps = 1e-3f32;
        for idx in 0..9 {
            let mut plus = trans_vals;
            plus[idx] += eps;
            crf.transitions()
                .set(&Tensor::from_slice_f32(&plus, [3, 3], &dev).unwrap())
                .unwrap();
            let lp = crf
                .forward_loss_with_lengths(&emissions, &lengths, &tags, ExecutionMode::Eval)
                .unwrap()
                .to_scalar_f32()
                .unwrap();

            let mut minus = trans_vals;
            minus[idx] -= eps;
            crf.transitions()
                .set(&Tensor::from_slice_f32(&minus, [3, 3], &dev).unwrap())
                .unwrap();
            let lm = crf
                .forward_loss_with_lengths(&emissions, &lengths, &tags, ExecutionMode::Eval)
                .unwrap()
                .to_scalar_f32()
                .unwrap();

            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (grad_trans[idx] - fd).abs() < 2e-3,
                "transition grad[{idx}] autograd={} vs fd={fd}",
                grad_trans[idx]
            );
        }

        // Restore transitions and verify Viterbi exact match with brute force (lengths and pad_mask).
        crf.transitions()
            .set(&Tensor::from_slice_f32(&trans_vals, [3, 3], &dev).unwrap())
            .unwrap();
        let decoded = crf.viterbi_decode(&emissions, &lengths).unwrap();
        let pad_mask = Tensor::from_slice_u8(&[0, 0, 0, 0, 0, 0, 1, 1], [2, 4], &dev).unwrap();
        let decoded_mask = crf.viterbi_decode_with_mask(&emissions, &pad_mask).unwrap();
        assert_eq!(decoded, decoded_mask);
        for b in 0..2 {
            assert_eq!(decoded[b].tags, expected_viterbi[b].0);
            assert!((decoded[b].score - expected_viterbi[b].1).abs() < 1e-5);
        }

        // Verify batch_average = false divides by valid token count (4 + 2 = 6) + 1e-8.
        let tok_avg_store = ParamStore::new(dev.clone(), DType::F32);
        let tok_crf = LinearChainCrf::new(
            &tok_avg_store.scope("crf_tok"),
            CrfConfig::new(num_tags).with_batch_average(false),
        )
        .unwrap();
        tok_crf
            .transitions()
            .set(&Tensor::from_slice_f32(&trans_vals, [3, 3], &dev).unwrap())
            .unwrap();
        let tok_loss = tok_crf
            .forward_loss(&emissions, &pad_mask, &tags, ExecutionMode::Eval)
            .unwrap()
            .to_scalar_f32()
            .unwrap() as f64;
        let expected_tok_loss = expected_total_nll / (6.0 + 1e-8);
        assert!((tok_loss - expected_tok_loss).abs() < 1e-5);

        // Invalid inputs rejected.
        let bad_tag = Tensor::from_slice_i64(&[0, -1, 0, 0, 0, 0, 0, 0], [2, 4], &dev).unwrap();
        assert_eq!(
            crf.forward_loss_with_lengths(&emissions, &lengths, &bad_tag, ExecutionMode::Eval)
                .unwrap_err()
                .code(),
            "E404"
        );
        let nan_emit = Tensor::full(f64::NAN, [1, 2, 3], DType::F32, &dev).unwrap();
        assert_eq!(
            crf.viterbi_decode(&nan_emit, &[2]).unwrap_err().code(),
            "E401"
        );
    }
}
