//! Word-level character RNN encoder (`CharacterModel`) matching `stanza/models/common/char_model.py`.

// DD:DQ-120 — Implements stateless CharacterModel with char_emb, char_attn, charlstm, and learnable initial states.

use stanza_resf_infra::{Result, StanzaError};

use crate::layers::{Dropout, Embedding, InitStrategy, Linear};
use crate::params::{Param, ParamScope};
use crate::rnn::lstm::{BiLstm, LstmConfig, LstmState};
use crate::rnn::packed::{PackedSequence, pack_padded_sequence, pad_packed_sequence};
use crate::tensor::{DeterministicRng, ExecutionMode, Tensor};

/// Configuration for [`CharacterModel`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CharModelConfig {
    /// Character vocabulary size.
    pub char_vocab_size: usize,
    /// Character embedding dimension.
    pub char_emb_dim: usize,
    /// Character LSTM hidden dimension per direction.
    pub char_hidden_dim: usize,
    /// Number of character LSTM layers (default `1`).
    pub char_num_layers: usize,
    /// Dropout probability (default `0.0`).
    pub dropout: f64,
    /// Recurrent variational dropout probability (default `0.0`).
    pub rec_dropout: f64,
    /// Whether the character LSTM is bidirectional (default `false`, matching upstream default).
    pub bidirectional: bool,
    /// Whether to pool character hidden states with sigmoid attention (default `true`, matching upstream default).
    pub attention: bool,
    /// Optional padding character index (default `Some(0)`).
    pub padding_idx: Option<usize>,
}

impl CharModelConfig {
    /// Creates a [`CharModelConfig`] with upstream Stanza defaults.
    pub fn new(char_vocab_size: usize, char_emb_dim: usize, char_hidden_dim: usize) -> Self {
        Self {
            char_vocab_size,
            char_emb_dim,
            char_hidden_dim,
            char_num_layers: 1,
            dropout: 0.0,
            rec_dropout: 0.0,
            bidirectional: false,
            attention: true,
            padding_idx: Some(0),
        }
    }

    /// Sets the number of character LSTM layers.
    pub const fn with_char_num_layers(mut self, layers: usize) -> Self {
        self.char_num_layers = layers;
        self
    }

    /// Sets dropout probability.
    pub const fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    /// Sets variational recurrent dropout probability.
    pub const fn with_rec_dropout(mut self, rec_dropout: f64) -> Self {
        self.rec_dropout = rec_dropout;
        self
    }

    /// Enables or disables bidirectional character recurrence.
    pub const fn with_bidirectional(mut self, bidirectional: bool) -> Self {
        self.bidirectional = bidirectional;
        self
    }

    /// Enables or disables sigmoid character attention pooling.
    pub const fn with_attention(mut self, attention: bool) -> Self {
        self.attention = attention;
        self
    }

    /// Sets the optional padding character index.
    pub const fn with_padding_idx(mut self, padding_idx: Option<usize>) -> Self {
        self.padding_idx = padding_idx;
        self
    }

    /// Returns `2` when bidirectional, otherwise `1`.
    pub const fn num_directions(&self) -> usize {
        if self.bidirectional { 2 } else { 1 }
    }

    /// Returns the per-word output vector dimension (`char_hidden_dim * num_directions`).
    pub const fn output_dim(&self) -> usize {
        self.char_hidden_dim * self.num_directions()
    }

    /// Validates configuration parameters, returning `E404` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.char_vocab_size == 0
            || self.char_emb_dim == 0
            || self.char_hidden_dim == 0
            || self.char_num_layers == 0
        {
            return Err(StanzaError::layer(format!(
                "CharModelConfig requires positive dimensions, got vocab={}, emb={}, hidden={}, layers={}",
                self.char_vocab_size, self.char_emb_dim, self.char_hidden_dim, self.char_num_layers
            )));
        }
        if let Some(pad) = self.padding_idx
            && pad >= self.char_vocab_size
        {
            return Err(StanzaError::layer(format!(
                "CharModelConfig padding_idx {pad} out of bounds for char_vocab_size {}",
                self.char_vocab_size
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(StanzaError::layer(format!(
                "CharModelConfig dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if !self.rec_dropout.is_finite() || !(0.0..1.0).contains(&self.rec_dropout) {
            return Err(StanzaError::layer(format!(
                "CharModelConfig rec_dropout must be in [0.0, 1.0), got {}",
                self.rec_dropout
            )));
        }
        Ok(())
    }
}

/// Stateless character-level word encoder (`char_emb` + `charlstm` + optional `char_attn`).
#[derive(Debug, Clone)]
pub struct CharacterModel {
    config: CharModelConfig,
    char_emb: Embedding,
    char_attn: Option<Linear>,
    charlstm: BiLstm,
    charlstm_h_init: Param,
    charlstm_c_init: Param,
    dropout: Dropout,
}

impl CharacterModel {
    /// Creates a [`CharacterModel`] under `scope` using upstream Stanza parameter names:
    /// `char_emb`, `char_attn` (if enabled), `charlstm`, `charlstm_h_init`, `charlstm_c_init`.
    pub fn new(
        scope: &ParamScope,
        config: CharModelConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        // DD:DQ-120 — Registers upstream CharacterModel parameter keys and zero-initialized attention/initial states.
        config.validate()?;
        let dtype = scope.default_dtype();
        let num_dir = config.num_directions();
        let out_dim = config.output_dim();

        let char_emb = Embedding::new(
            &scope.push("char_emb"),
            config.char_vocab_size,
            config.char_emb_dim,
            config.padding_idx,
            rng,
        )?;
        let char_attn = if config.attention {
            Some(Linear::new_with_init(
                &scope.push("char_attn"),
                out_dim,
                1,
                false,
                InitStrategy::Zeros,
                InitStrategy::Zeros,
                rng,
            )?)
        } else {
            None
        };

        let lstm_cfg = LstmConfig::new(config.char_emb_dim, config.char_hidden_dim)
            .with_num_layers(config.char_num_layers)
            .with_batch_first(true)
            .with_dropout(if config.char_num_layers == 1 {
                0.0
            } else {
                config.dropout
            })
            .with_rec_dropout(config.rec_dropout)
            .with_bidirectional(config.bidirectional);
        let charlstm = BiLstm::new(&scope.push("charlstm"), lstm_cfg, rng)?;

        let init_shape = [num_dir * config.char_num_layers, 1, config.char_hidden_dim];
        let charlstm_h_init =
            scope.get_or_init("charlstm_h_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let charlstm_c_init =
            scope.get_or_init("charlstm_c_init", init_shape, dtype, true, |s, dt, d| {
                Tensor::zeros(s, dt, d)
            })?;
        let dropout = Dropout::new(config.dropout)?;

        Ok(Self {
            config,
            char_emb,
            char_attn,
            charlstm,
            charlstm_h_init,
            charlstm_c_init,
            dropout,
        })
    }

    /// Returns the immutable [`CharModelConfig`].
    pub fn config(&self) -> &CharModelConfig {
        &self.config
    }

    /// Returns the per-word output vector dimensionality.
    pub const fn output_dim(&self) -> usize {
        self.config.output_dim()
    }

    /// Encodes a batch of padded character index sequences `[num_words, max_word_len]` into `[num_words, output_dim]`.
    pub fn forward_words(
        &self,
        chars: &Tensor,
        word_lens: &[usize],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dims = chars.dims();
        if dims.len() != 2 {
            return Err(StanzaError::layer(format!(
                "CharacterModel::forward_words expects 2-D char indices [num_words, max_word_len], got {}",
                chars.shape()
            )));
        }
        let num_words = dims[0];
        if word_lens.len() != num_words {
            return Err(StanzaError::layer(format!(
                "CharacterModel word_lens count ({}) does not match chars batch size ({num_words})",
                word_lens.len()
            )));
        }

        let embs = self.char_emb.forward(chars, mode)?;
        let embs = self.dropout.forward(&embs, mode, rng.as_deref_mut())?;
        let packed_in = pack_padded_sequence(&embs, word_lens, true, false)?;

        let num_dir = self.config.num_directions();
        let state_rows = num_dir * self.config.char_num_layers;
        let h_init_base = match mode {
            ExecutionMode::Eval => self.charlstm_h_init.as_eval_tensor(),
            ExecutionMode::Train => self.charlstm_h_init.as_tensor(),
        };
        let c_init_base = match mode {
            ExecutionMode::Eval => self.charlstm_c_init.as_eval_tensor(),
            ExecutionMode::Train => self.charlstm_c_init.as_tensor(),
        };
        let init_state = LstmState {
            h: h_init_base
                .broadcast_as([state_rows, num_words, self.config.char_hidden_dim])?
                .contiguous()?,
            c: c_init_base
                .broadcast_as([state_rows, num_words, self.config.char_hidden_dim])?
                .contiguous()?,
        };

        let (packed_out, final_state) = self.charlstm.forward_packed(
            &packed_in,
            Some(&init_state),
            mode,
            rng.as_deref_mut(),
        )?;

        if let Some(attn) = &self.char_attn {
            let dropped = self.dropout.forward(packed_out.data(), mode, rng)?;
            let weights = attn.forward(&dropped, mode)?.sigmoid()?;
            let weighted = packed_out.data().broadcast_mul(&weights)?;
            let weighted_packed = packed_out.with_data(weighted)?;
            let (padded, _) = pad_packed_sequence(&weighted_packed, true, 0.0, None)?;
            padded.sum_dim(1)
        } else {
            let start = state_rows - num_dir;
            let top_h = final_state.h.narrow(0, start, num_dir)?;
            top_h
                .transpose(0, 1)?
                .contiguous()?
                .reshape([num_words, self.config.output_dim()])
        }
    }

    /// Encodes word character sequences and packs the resulting word vectors by `sent_lens`
    /// into a sentence-level [`PackedSequence`].
    pub fn forward_sentences(
        &self,
        chars: &Tensor,
        word_lens: &[usize],
        sent_lens: &[usize],
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<PackedSequence> {
        if sent_lens.is_empty() {
            return Err(StanzaError::layer(
                "CharacterModel::forward_sentences requires non-empty sent_lens",
            ));
        }
        let total_sent_words: usize = sent_lens.iter().sum();
        if total_sent_words != word_lens.len() {
            return Err(StanzaError::layer(format!(
                "CharacterModel sum(sent_lens) ({total_sent_words}) must equal word_lens.len() ({})",
                word_lens.len()
            )));
        }
        if sent_lens.contains(&0) {
            return Err(StanzaError::layer(
                "CharacterModel::forward_sentences requires all sentence lengths > 0",
            ));
        }

        let word_reps = self.forward_words(chars, word_lens, mode, rng)?;
        let out_dim = self.config.output_dim();
        let max_sent_len = sent_lens.iter().copied().max().unwrap_or(0);
        let dev = word_reps.device();
        let dtype = word_reps.dtype();

        let mut sent_tensors: Vec<Tensor> = Vec::with_capacity(sent_lens.len());
        let mut cursor = 0usize;
        for &sl in sent_lens {
            let slice = word_reps.narrow(0, cursor, sl)?;
            cursor += sl;
            if sl < max_sent_len {
                let pad = Tensor::zeros([max_sent_len - sl, out_dim], dtype, &dev)?;
                sent_tensors.push(Tensor::cat(&[&slice, &pad], 0)?);
            } else {
                sent_tensors.push(slice);
            }
        }
        let refs: Vec<&Tensor> = sent_tensors.iter().collect();
        let padded_sents = Tensor::stack(&refs, 0)?;
        pack_padded_sequence(&padded_sents, sent_lens, true, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{ComputeDevice, DType};
    use crate::params::ParamStore;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn char_model_is_send_and_sync() {
        assert_send_sync::<CharModelConfig>();
        assert_send_sync::<CharacterModel>();
    }

    #[test]
    fn char_model_supports_attention_and_final_state_modes_with_backward() {
        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(55);

        // Mode 1: attention = true, bidirectional = true
        let store1 = ParamStore::new(dev.clone(), DType::F32);
        let cfg1 = CharModelConfig::new(16, 4, 6)
            .with_bidirectional(true)
            .with_attention(true)
            .with_dropout(0.1);
        let cm1 = CharacterModel::new(&store1.scope("cm"), cfg1, &mut rng).unwrap();
        assert!(store1.contains("cm.char_emb.weight").unwrap());
        assert!(store1.contains("cm.char_attn.weight").unwrap());
        assert!(store1.contains("cm.charlstm_h_init").unwrap());

        let chars =
            Tensor::from_slice_u32(&[1, 2, 3, 0, 4, 5, 0, 0, 6, 7, 8, 9], [3, 4], &dev).unwrap();
        let packed_sents = cm1
            .forward_sentences(
                &chars,
                &[3, 2, 4],
                &[2, 1],
                ExecutionMode::Train,
                Some(&mut rng),
            )
            .unwrap();
        assert_eq!(packed_sents.batch_sizes(), &[2, 1]);
        assert_eq!(packed_sents.feature_dim(), 12);
        let grads = packed_sents.data().sum_all().unwrap().backward().unwrap();
        assert!(
            grads
                .get_by_id(
                    store1
                        .get("cm.char_attn.weight")
                        .unwrap()
                        .unwrap()
                        .tensor_id()
                )
                .is_some()
        );

        // Mode 2: attention = false (final hidden state concatenation), bidirectional = true
        let store2 = ParamStore::new(dev.clone(), DType::F32);
        let cfg2 = CharModelConfig::new(16, 4, 5)
            .with_bidirectional(true)
            .with_attention(false);
        let cm2 = CharacterModel::new(&store2.scope("cm2"), cfg2, &mut rng).unwrap();
        assert!(!store2.contains("cm2.char_attn.weight").unwrap());
        let word_reps = cm2
            .forward_words(&chars, &[3, 2, 4], ExecutionMode::Eval, None)
            .unwrap();
        assert_eq!(word_reps.dims(), vec![3, 10]);
    }
}
