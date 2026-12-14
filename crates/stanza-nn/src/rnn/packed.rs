//! Variable-length sequence batch packing (`PackedSequence`) and padded round-trip conversion.

// DD:DQ-119 — Implements PackedSequence, pack_padded_sequence, and pad_packed_sequence with strict E404 boundary checks.

use stanza_resf_infra::{Result, StanzaError};

use crate::tensor::{Shape, Tensor};

/// Packed representation of a variable-length sequence batch sorted by descending length.
///
/// Mirrors `torch.nn.utils.rnn.PackedSequence` so recurrent layers step only over valid
/// timesteps without contaminating hidden states or gradients with padding tokens.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PackedSequence {
    /// Concatenated valid step representations of shape `[total_tokens, feature_dim]`.
    data: Tensor,
    /// Number of active sequences at each timestep `0..max_seq_len` (non-increasing, positive).
    batch_sizes: Vec<usize>,
    /// Permutation mapping sorted batch positions to original batch indices.
    sorted_indices: Vec<usize>,
    /// Inverse permutation mapping original batch positions to sorted batch indices.
    unsorted_indices: Vec<usize>,
}

impl PackedSequence {
    /// Constructs a validated [`PackedSequence`] from its constituent fields.
    pub fn new(
        data: Tensor,
        batch_sizes: Vec<usize>,
        sorted_indices: Vec<usize>,
        unsorted_indices: Vec<usize>,
    ) -> Result<Self> {
        if data.rank() != 2 {
            return Err(StanzaError::layer(format!(
                "PackedSequence data must be 2-D [total_tokens, feat_dim], got shape {}",
                data.shape()
            )));
        }
        if batch_sizes.is_empty() {
            return Err(StanzaError::layer(
                "PackedSequence batch_sizes must not be empty",
            ));
        }
        let batch_size = batch_sizes[0];
        if batch_size == 0 {
            return Err(StanzaError::layer(
                "PackedSequence batch_sizes[0] must be positive",
            ));
        }
        let mut total_tokens: usize = 0;
        let mut prev = batch_size;
        for (step, &bs) in batch_sizes.iter().enumerate() {
            if bs == 0 {
                return Err(StanzaError::layer(format!(
                    "PackedSequence batch_sizes[{step}] must be positive"
                )));
            }
            if bs > prev {
                return Err(StanzaError::layer(format!(
                    "PackedSequence batch_sizes must be non-increasing, but step {step} has {bs} > {prev}"
                )));
            }
            prev = bs;
            total_tokens = total_tokens
                .checked_add(bs)
                .ok_or_else(|| StanzaError::layer("PackedSequence token count overflow"))?;
        }
        if data.dims()[0] != total_tokens {
            return Err(StanzaError::layer(format!(
                "PackedSequence data rows ({}) must equal sum(batch_sizes) ({total_tokens})",
                data.dims()[0]
            )));
        }
        validate_permutation(&sorted_indices, batch_size, "sorted_indices")?;
        validate_permutation(&unsorted_indices, batch_size, "unsorted_indices")?;
        for (sorted_pos, &orig_idx) in sorted_indices.iter().enumerate() {
            if unsorted_indices[orig_idx] != sorted_pos {
                return Err(StanzaError::layer(
                    "PackedSequence sorted_indices and unsorted_indices are not inverses",
                ));
            }
        }
        Ok(Self {
            data,
            batch_sizes,
            sorted_indices,
            unsorted_indices,
        })
    }

    /// Replaces the packed data tensor while preserving sequence length metadata.
    pub fn with_data(&self, data: Tensor) -> Result<Self> {
        if data.rank() != 2 {
            return Err(StanzaError::layer(format!(
                "PackedSequence data must be 2-D [total_tokens, feat_dim], got shape {}",
                data.shape()
            )));
        }
        let expected_rows = self.total_tokens();
        if data.dims()[0] != expected_rows {
            return Err(StanzaError::layer(format!(
                "PackedSequence replacement data rows ({}) must match existing total tokens ({expected_rows})",
                data.dims()[0]
            )));
        }
        Ok(Self {
            data,
            batch_sizes: self.batch_sizes.clone(),
            sorted_indices: self.sorted_indices.clone(),
            unsorted_indices: self.unsorted_indices.clone(),
        })
    }

    /// Returns the packed 2-D data tensor `[total_tokens, feature_dim]`.
    pub fn data(&self) -> &Tensor {
        &self.data
    }

    /// Returns the active batch size at each timestep.
    pub fn batch_sizes(&self) -> &[usize] {
        &self.batch_sizes
    }

    /// Returns the indices that sort the original batch by descending sequence length.
    pub fn sorted_indices(&self) -> &[usize] {
        &self.sorted_indices
    }

    /// Returns the indices that restore original batch ordering from sorted order.
    pub fn unsorted_indices(&self) -> &[usize] {
        &self.unsorted_indices
    }

    /// Returns the number of sequences in the batch.
    pub fn batch_size(&self) -> usize {
        self.batch_sizes[0]
    }

    /// Returns the maximum sequence length (number of timesteps).
    pub fn max_seq_len(&self) -> usize {
        self.batch_sizes.len()
    }

    /// Returns the total number of non-padding tokens across all sequences.
    pub fn total_tokens(&self) -> usize {
        self.data.dims()[0]
    }

    /// Returns the feature dimensionality of each token representation.
    pub fn feature_dim(&self) -> usize {
        self.data.dims()[1]
    }

    /// Reconstructs per-sequence lengths in the original (unsorted) batch order.
    pub fn original_lengths(&self) -> Vec<usize> {
        let batch_size = self.batch_size();
        let mut sorted_lens = vec![0usize; batch_size];
        for &bs in &self.batch_sizes {
            for slot in sorted_lens.iter_mut().take(bs) {
                *slot += 1;
            }
        }
        let mut orig = vec![0usize; batch_size];
        for (sorted_pos, &orig_idx) in self.sorted_indices.iter().enumerate() {
            orig[orig_idx] = sorted_lens[sorted_pos];
        }
        orig
    }
}

/// Packs a 3-D padded tensor (`[B, T, D]` when `batch_first == true`, or `[T, B, D]`) into a [`PackedSequence`].
///
/// Rejects non-3-D inputs, empty `lengths`, batch size mismatch, zero-length sequences,
/// lengths exceeding `T`, or unsorted lengths when `enforce_sorted == true` with `E404`.
pub fn pack_padded_sequence(
    input: &Tensor,
    lengths: &[usize],
    batch_first: bool,
    enforce_sorted: bool,
) -> Result<PackedSequence> {
    // DD:DQ-119 — Strictly validates rank, lengths, bounds, and sort order before packing.
    let dims = input.dims();
    if dims.len() != 3 {
        return Err(StanzaError::layer(format!(
            "pack_padded_sequence requires a 3-D tensor, got shape {}",
            input.shape()
        )));
    }
    if lengths.is_empty() {
        return Err(StanzaError::layer(
            "pack_padded_sequence requires non-empty lengths",
        ));
    }
    let (batch_size, seq_len, feat_dim) = if batch_first {
        (dims[0], dims[1], dims[2])
    } else {
        (dims[1], dims[0], dims[2])
    };
    if lengths.len() != batch_size {
        return Err(StanzaError::layer(format!(
            "pack_padded_sequence lengths count ({}) does not match batch size ({batch_size})",
            lengths.len()
        )));
    }
    for (i, &len) in lengths.iter().enumerate() {
        if len == 0 {
            return Err(StanzaError::layer(format!(
                "pack_padded_sequence sequence {i} has length 0; all sequence lengths must be > 0"
            )));
        }
        if len > seq_len {
            return Err(StanzaError::layer(format!(
                "pack_padded_sequence sequence {i} length ({len}) exceeds padded seq_len ({seq_len})"
            )));
        }
    }
    if enforce_sorted {
        for pair in lengths.windows(2) {
            if pair[0] < pair[1] {
                return Err(StanzaError::layer(
                    "pack_padded_sequence received unsorted lengths while enforce_sorted == true",
                ));
            }
        }
    }

    // Build stable descending length permutation.
    let mut order: Vec<usize> = (0..batch_size).collect();
    if !enforce_sorted {
        order.sort_by(|&a, &b| lengths[b].cmp(&lengths[a]).then_with(|| a.cmp(&b)));
    }
    let mut unsorted = vec![0usize; batch_size];
    for (sorted_pos, &orig_idx) in order.iter().enumerate() {
        unsorted[orig_idx] = sorted_pos;
    }

    let sorted_lengths: Vec<usize> = order.iter().map(|&idx| lengths[idx]).collect();
    let max_len = sorted_lengths[0];
    let mut batch_sizes = Vec::with_capacity(max_len);
    for t in 0..max_len {
        let active = sorted_lengths.iter().take_while(|&&l| l > t).count();
        batch_sizes.push(active);
    }

    // Normalize layout to [T, B_sorted, D] cleanly with differentiable indexing.
    let time_major = if batch_first {
        input.transpose(0, 1)?.contiguous()?
    } else {
        input.contiguous()?
    };
    let dev = input.device();
    let order_u32: Vec<u32> = order.iter().map(|&i| i as u32).collect();
    let order_idx = Tensor::from_slice_u32(&order_u32, [batch_size], &dev)?;
    let sorted_time_major = time_major.index_select(&order_idx, 1)?;

    let mut step_slices: Vec<Tensor> = Vec::with_capacity(max_len);
    for (t, &active) in batch_sizes.iter().enumerate() {
        let slice = sorted_time_major
            .narrow(0, t, 1)?
            .squeeze(0)?
            .narrow(0, 0, active)?;
        step_slices.push(slice);
    }
    let slice_refs: Vec<&Tensor> = step_slices.iter().collect();
    let data = Tensor::cat(&slice_refs, 0)?;
    debug_assert_eq!(data.dims()[1], feat_dim);

    Ok(PackedSequence {
        data,
        batch_sizes,
        sorted_indices: order,
        unsorted_indices: unsorted,
    })
}

/// Unpacks a [`PackedSequence`] back into a padded 3-D tensor and original sequence lengths.
///
/// Rejects `total_length < packed.max_seq_len()` with [`StanzaError::Layer`] (`E404`).
pub fn pad_packed_sequence(
    packed: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<usize>,
) -> Result<(Tensor, Vec<usize>)> {
    // DD:DQ-119 — Restores original batch order via differentiable index_select and enforces total_length >= max_len.
    let max_len = packed.max_seq_len();
    let out_len = match total_length {
        Some(tl) if tl < max_len => {
            return Err(StanzaError::layer(format!(
                "pad_packed_sequence total_length ({tl}) is smaller than max_seq_len ({max_len})"
            )));
        }
        Some(tl) => tl,
        None => max_len,
    };

    let batch_size = packed.batch_size();
    let feat_dim = packed.feature_dim();
    let dtype = packed.data.dtype();
    let dev = packed.data.device();

    let mut time_steps: Vec<Tensor> = Vec::with_capacity(out_len);
    let mut offset = 0usize;
    for &active in &packed.batch_sizes {
        let active_slice = packed.data.narrow(0, offset, active)?;
        offset += active;
        if active < batch_size {
            let pad_rows = batch_size - active;
            let pad = Tensor::full(padding_value, [pad_rows, feat_dim], dtype, &dev)?;
            time_steps.push(Tensor::cat(&[&active_slice, &pad], 0)?);
        } else {
            time_steps.push(active_slice);
        }
    }
    if out_len > max_len {
        let pad_step = Tensor::full(padding_value, [batch_size, feat_dim], dtype, &dev)?;
        for _ in max_len..out_len {
            time_steps.push(pad_step.clone());
        }
    }

    let step_refs: Vec<&Tensor> = time_steps.iter().collect();
    // [out_len, batch_size_sorted, feat_dim]
    let sorted_time_major = Tensor::stack(&step_refs, 0)?;

    // Restore original batch ordering.
    let unsort_u32: Vec<u32> = packed.unsorted_indices.iter().map(|&i| i as u32).collect();
    let unsort_idx = Tensor::from_slice_u32(&unsort_u32, [batch_size], &dev)?;
    let restored_time_major = sorted_time_major.index_select(&unsort_idx, 1)?;

    let out = if batch_first {
        restored_time_major.transpose(0, 1)?.contiguous()?
    } else {
        restored_time_major.contiguous()?
    };
    debug_assert_eq!(
        out.shape(),
        if batch_first {
            Shape::new([batch_size, out_len, feat_dim])
        } else {
            Shape::new([out_len, batch_size, feat_dim])
        }
    );

    Ok((out, packed.original_lengths()))
}

fn validate_permutation(indices: &[usize], expected_len: usize, label: &str) -> Result<()> {
    if indices.len() != expected_len {
        return Err(StanzaError::layer(format!(
            "PackedSequence {label} length ({}) must equal batch size ({expected_len})",
            indices.len()
        )));
    }
    let mut seen = vec![false; expected_len];
    for &idx in indices {
        if idx >= expected_len || seen[idx] {
            return Err(StanzaError::layer(format!(
                "PackedSequence {label} is not a valid permutation of 0..{expected_len}"
            )));
        }
        seen[idx] = true;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn packed_sequence_is_send_and_sync() {
        assert_send_sync::<PackedSequence>();
    }

    #[test]
    fn pack_and_pad_round_trip_preserves_unsorted_order_and_padding() {
        let dev = ComputeDevice::cpu();
        // Batch of 3 sequences with lengths [2, 4, 1], feat_dim = 2, padded seq_len = 4.
        let mut raw = Vec::new();
        for b in 0..3 {
            for t in 0..4 {
                raw.push((b * 10 + t) as f32);
                raw.push((b * 10 + t) as f32 + 0.5);
            }
        }
        let x = Tensor::from_slice_f32(&raw, [3, 4, 2], &dev).unwrap();
        let lengths = [2usize, 4, 1];

        let packed = pack_padded_sequence(&x, &lengths, true, false).unwrap();
        assert_eq!(packed.batch_sizes(), &[3, 2, 1, 1]);
        assert_eq!(packed.sorted_indices(), &[1, 0, 2]);
        assert_eq!(packed.unsorted_indices(), &[1, 0, 2]);
        assert_eq!(packed.total_tokens(), 7);
        assert_eq!(packed.original_lengths(), vec![2, 4, 1]);

        let (unpacked, out_lens) = pad_packed_sequence(&packed, true, -1.0, Some(5)).unwrap();
        assert_eq!(out_lens, vec![2, 4, 1]);
        assert_eq!(unpacked.dims(), vec![3, 5, 2]);

        let vals = unpacked.to_vec_f32().unwrap();
        for (b, &len) in lengths.iter().enumerate() {
            for t in 0..5 {
                let base = (b * 5 + t) * 2;
                if t < len {
                    assert_eq!(vals[base], (b * 10 + t) as f32);
                    assert_eq!(vals[base + 1], (b * 10 + t) as f32 + 0.5);
                } else {
                    assert_eq!(vals[base], -1.0);
                    assert_eq!(vals[base + 1], -1.0);
                }
            }
        }
    }

    #[test]
    fn pack_and_pad_reject_boundary_violations_with_e404() {
        let dev = ComputeDevice::cpu();
        let x2d = Tensor::zeros([2, 4], DType::F32, &dev).unwrap();
        assert_eq!(
            pack_padded_sequence(&x2d, &[2, 2], true, false)
                .unwrap_err()
                .code(),
            "E404"
        );

        let x = Tensor::zeros([2, 3, 4], DType::F32, &dev).unwrap();
        assert_eq!(
            pack_padded_sequence(&x, &[], true, false)
                .unwrap_err()
                .code(),
            "E404"
        );
        assert_eq!(
            pack_padded_sequence(&x, &[2], true, false)
                .unwrap_err()
                .code(),
            "E404"
        );
        assert_eq!(
            pack_padded_sequence(&x, &[2, 0], true, false)
                .unwrap_err()
                .code(),
            "E404"
        );
        assert_eq!(
            pack_padded_sequence(&x, &[4, 2], true, false)
                .unwrap_err()
                .code(),
            "E404"
        );
        assert_eq!(
            pack_padded_sequence(&x, &[1, 3], true, true)
                .unwrap_err()
                .code(),
            "E404"
        );

        let packed = pack_padded_sequence(&x, &[1, 3], true, false).unwrap();
        assert_eq!(
            pad_packed_sequence(&packed, true, 0.0, Some(2))
                .unwrap_err()
                .code(),
            "E404"
        );
    }
}
