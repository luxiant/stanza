//! Lookup table embedding layer (`Embedding`) with `padding_idx` zeroing, gradient masking, and pretrained freezing.

// DD:DQ-110 — Implements Embedding with padding_idx support, from_pretrained freezing, and strict bounds checking.

use stanza_resf_infra::{Result, StanzaError};

use crate::device::DType;
use crate::layers::init::InitStrategy;
use crate::params::{Param, ParamScope};
use crate::tensor::{DeterministicRng, ExecutionMode, GradStore, Shape, Tensor};

/// Dense lookup table mapping discrete token indices (`U32`, `I64`, or `U8`) to vectors.
#[derive(Debug, Clone)]
pub struct Embedding {
    weight: Param,
    num_embeddings: usize,
    embedding_dim: usize,
    padding_idx: Option<usize>,
}

impl Embedding {
    /// Creates an [`Embedding`] initialized from `N(0, 1)` under `scope` key `"weight"`.
    ///
    /// When `padding_idx` is specified, that row is initialized to all zeros and its gradient
    /// is masked to zero during backpropagation.
    pub fn new(
        scope: &ParamScope,
        num_embeddings: usize,
        embedding_dim: usize,
        padding_idx: Option<usize>,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        Self::new_with_init(
            scope,
            num_embeddings,
            embedding_dim,
            padding_idx,
            InitStrategy::Normal {
                mean: 0.0,
                std: 1.0,
            },
            rng,
        )
    }

    /// Creates an [`Embedding`] using an explicit [`InitStrategy`].
    pub fn new_with_init(
        scope: &ParamScope,
        num_embeddings: usize,
        embedding_dim: usize,
        padding_idx: Option<usize>,
        init: InitStrategy,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        validate_embedding_args(num_embeddings, embedding_dim, padding_idx)?;
        let dtype = scope.default_dtype();
        let weight = scope.get_or_init(
            "weight",
            [num_embeddings, embedding_dim],
            dtype,
            true,
            |shape, dt, dev| {
                let tensor = init.initialize_tensor(shape, dt, dev, rng)?;
                if let Some(pad_idx) = padding_idx {
                    zero_row(&tensor, pad_idx)
                } else {
                    Ok(tensor)
                }
            },
        )?;
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            padding_idx,
        })
    }

    /// Creates an [`Embedding`] from a pretrained 2-D tensor `[num_embeddings, embedding_dim]`.
    ///
    /// When `freeze == true`, the registered parameter has `requires_grad = false` so no
    /// gradients accumulate on the pretrained table.
    pub fn from_pretrained(
        scope: &ParamScope,
        embeddings: Tensor,
        padding_idx: Option<usize>,
        freeze: bool,
    ) -> Result<Self> {
        let dims = embeddings.dims();
        if dims.len() != 2 {
            return Err(StanzaError::layer(format!(
                "Embedding::from_pretrained requires a 2-D tensor, got shape {}",
                embeddings.shape()
            )));
        }
        if !embeddings.dtype().is_float() {
            return Err(StanzaError::layer(format!(
                "Embedding::from_pretrained requires a floating-point tensor, got {}",
                embeddings.dtype()
            )));
        }
        let (num_embeddings, embedding_dim) = (dims[0], dims[1]);
        validate_embedding_args(num_embeddings, embedding_dim, padding_idx)?;

        let placed = if embeddings.device().same_device(scope.device()) {
            embeddings.detach()
        } else {
            embeddings.to_device(scope.device())?.detach()
        };
        let weight = scope.insert_tensor("weight", placed, !freeze)?;
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            padding_idx,
        })
    }

    /// Returns the embedding matrix [`Param`] (`[num_embeddings, embedding_dim]`).
    pub fn weight(&self) -> &Param {
        &self.weight
    }

    /// Returns the vocabulary size (number of embedding rows).
    pub const fn num_embeddings(&self) -> usize {
        self.num_embeddings
    }

    /// Returns the embedding vector dimensionality.
    pub const fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    /// Returns the optional padding token index.
    pub const fn padding_idx(&self) -> Option<usize> {
        self.padding_idx
    }

    /// Looks up embeddings for an arbitrary-rank index tensor (`U32`, `I64`, or `U8`).
    ///
    /// Rejects negative `I64` indices, out-of-range indices (`>= num_embeddings`), and
    /// unsupported dtypes with [`StanzaError::Layer`] (`E404`).
    pub fn forward(&self, indices: &Tensor, mode: ExecutionMode) -> Result<Tensor> {
        // DD:DQ-110 — Accepts U32/I64/U8 indices, rejects out-of-range values with E404, and masks padding_idx gradients.
        if indices.rank() == 0 {
            return Err(StanzaError::layer(
                "Embedding forward requires index tensor of rank >= 1",
            ));
        }
        if !indices.device().same_device(&self.weight.device()) {
            return Err(StanzaError::device(format!(
                "Embedding index device {} does not match weight device {}",
                indices.device(),
                self.weight.device()
            )));
        }
        if !indices.dtype().is_index() {
            return Err(StanzaError::layer(format!(
                "Embedding indices must have dtype u32, i64, or u8, got {}",
                indices.dtype()
            )));
        }

        let flat_indices = indices.flatten_all()?.contiguous()?;
        let flat_vals = extract_and_validate_indices(&flat_indices, self.num_embeddings)?;

        let w = match mode {
            ExecutionMode::Eval => self.weight.as_eval_tensor(),
            ExecutionMode::Train => self.weight.as_tensor(),
        };
        let mut selected = w.index_select(&flat_indices, 0)?;

        if let Some(pad_idx) = self.padding_idx {
            // Multiply by a detached {0, 1} mask so padding_idx positions output zeros
            // AND propagate identically zero gradient back into row `pad_idx` of `weight`.
            let mask_f32: Vec<f32> = flat_vals
                .iter()
                .map(|&idx| if idx == pad_idx { 0.0 } else { 1.0 })
                .collect();
            let mask = Tensor::from_slice_f32(&mask_f32, [flat_vals.len(), 1], &w.device())?
                .to_dtype(w.dtype())?;
            selected = selected.broadcast_mul(&mask)?;
        }

        let mut out_dims = indices.dims();
        out_dims.push(self.embedding_dim);
        selected.reshape(Shape::new(out_dims))
    }

    /// Explicitly zeros the gradient row at `padding_idx` inside `grads`, if present.
    pub fn mask_padding_grad(&self, grads: &mut GradStore) -> Result<()> {
        let Some(pad_idx) = self.padding_idx else {
            return Ok(());
        };
        let tid = self.weight.tensor_id();
        if let Some(grad) = grads.get_by_id(tid).cloned() {
            let masked = zero_row(&grad, pad_idx)?;
            grads.insert_by_id(tid, masked);
        }
        Ok(())
    }
}

fn validate_embedding_args(
    num_embeddings: usize,
    embedding_dim: usize,
    padding_idx: Option<usize>,
) -> Result<()> {
    if num_embeddings == 0 || embedding_dim == 0 {
        return Err(StanzaError::layer(format!(
            "Embedding dimensions must be positive, got num_embeddings={num_embeddings}, embedding_dim={embedding_dim}"
        )));
    }
    if let Some(pad) = padding_idx
        && pad >= num_embeddings
    {
        return Err(StanzaError::layer(format!(
            "Embedding padding_idx {pad} out of bounds for num_embeddings {num_embeddings}"
        )));
    }
    Ok(())
}

fn extract_and_validate_indices(flat: &Tensor, num_embeddings: usize) -> Result<Vec<usize>> {
    let cpu = flat.to_device(&crate::device::ComputeDevice::cpu())?;
    match cpu.dtype() {
        DType::U32 => {
            let raw = cpu.to_vec_u32()?;
            let mut out = Vec::with_capacity(raw.len());
            for (pos, idx) in raw.into_iter().enumerate() {
                let u = idx as usize;
                if u >= num_embeddings {
                    return Err(StanzaError::layer(format!(
                        "Embedding index {idx} at position {pos} out of bounds for num_embeddings {num_embeddings}"
                    )));
                }
                out.push(u);
            }
            Ok(out)
        }
        DType::I64 => {
            let raw = cpu.to_vec_i64()?;
            let mut out = Vec::with_capacity(raw.len());
            for (pos, idx) in raw.into_iter().enumerate() {
                if idx < 0 || (idx as usize) >= num_embeddings {
                    return Err(StanzaError::layer(format!(
                        "Embedding index {idx} at position {pos} out of bounds for num_embeddings {num_embeddings}"
                    )));
                }
                out.push(idx as usize);
            }
            Ok(out)
        }
        DType::U8 => {
            let raw = cpu.to_vec_u8()?;
            let mut out = Vec::with_capacity(raw.len());
            for (pos, idx) in raw.into_iter().enumerate() {
                let u = idx as usize;
                if u >= num_embeddings {
                    return Err(StanzaError::layer(format!(
                        "Embedding index {idx} at position {pos} out of bounds for num_embeddings {num_embeddings}"
                    )));
                }
                out.push(u);
            }
            Ok(out)
        }
        other => Err(StanzaError::layer(format!(
            "Embedding does not support index dtype {other}"
        ))),
    }
}

fn zero_row(matrix: &Tensor, row_idx: usize) -> Result<Tensor> {
    let dims = matrix.dims();
    let num_rows = dims[0];
    let mut mask = vec![1.0f32; num_rows];
    mask[row_idx] = 0.0;
    let mask_t =
        Tensor::from_slice_f32(&mask, [num_rows, 1], &matrix.device())?.to_dtype(matrix.dtype())?;
    matrix.broadcast_mul(&mask_t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::ComputeDevice;
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn embedding_is_send_and_sync() {
        assert_send_sync::<Embedding>();
    }

    #[test]
    fn embedding_padding_idx_masks_forward_and_gradient_and_freeze_blocks_grad() {
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(99);
        let emb = Embedding::new(&store.scope("word"), 5, 3, Some(0), &mut rng).unwrap();

        // Row 0 must be initialized to zero.
        let w_vals = emb.weight().as_eval_tensor().to_vec_f32().unwrap();
        assert_eq!(&w_vals[0..3], &[0.0, 0.0, 0.0]);

        let ids_i64 = Tensor::from_slice_i64(&[0, 2, 4, 0], [2, 2], &dev).unwrap();
        let out = emb.forward(&ids_i64, ExecutionMode::Train).unwrap();
        assert_eq!(out.dims(), vec![2, 2, 3]);
        let out_vals = out.to_vec_f32().unwrap();
        assert_eq!(&out_vals[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&out_vals[9..12], &[0.0, 0.0, 0.0]);

        let loss = out.sum_all().unwrap();
        let grads = loss.backward().unwrap();
        let gw = grads
            .get_by_id(emb.weight().tensor_id())
            .unwrap()
            .to_vec_f32()
            .unwrap();
        // Row 0 (padding_idx) gradient must be strictly 0.0; rows 2 and 4 must be 1.0.
        assert_eq!(&gw[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&gw[6..9], &[1.0, 1.0, 1.0]);
        assert_eq!(&gw[12..15], &[1.0, 1.0, 1.0]);

        // Out-of-bounds and negative indices return E404.
        let bad_neg = Tensor::from_slice_i64(&[-1], [1], &dev).unwrap();
        assert_eq!(
            emb.forward(&bad_neg, ExecutionMode::Eval)
                .unwrap_err()
                .code(),
            "E404"
        );
        let bad_oob = Tensor::from_slice_u32(&[5], [1], &dev).unwrap();
        assert_eq!(
            emb.forward(&bad_oob, ExecutionMode::Eval)
                .unwrap_err()
                .code(),
            "E404"
        );

        // Pretrained frozen embedding produces no gradient and tracks requires_grad == false.
        let pretrained =
            Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2], &dev).unwrap();
        let frozen =
            Embedding::from_pretrained(&store.scope("pretrain"), pretrained, None, true).unwrap();
        assert!(!frozen.weight().requires_grad());
        let lookup = frozen
            .forward(
                &Tensor::from_slice_u8(&[1, 2], [2], &dev).unwrap(),
                ExecutionMode::Train,
            )
            .unwrap();
        assert_eq!(lookup.to_vec_f32().unwrap(), vec![3.0, 4.0, 5.0, 6.0]);
        // Disconnected from trainable variables -> backward returns E401.
        assert_eq!(
            lookup.sum_all().unwrap().backward().unwrap_err().code(),
            "E401"
        );
    }
}
