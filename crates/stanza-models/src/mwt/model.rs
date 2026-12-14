//! Hybrid dictionary + Seq2Seq / CharacterClassifier multi-word token (MWT) expander (`MwtModel`).
//!
//! Mirrors `stanza/models/mwt/{trainer.py, character_classifier.py}` and
//! `stanza/models/common/seq2seq_model.py`.

// DD:DQ-140 — Implements MwtConfig and single-model inference/training MwtModel with dict, Seq2Seq, and CharacterClassifier paths.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus PyTorch .pt checkpoints.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{
    AttentionKind, BasicAttention, BeamSearchConfig, BiLstm, Checkpoint, CheckpointFormat,
    CheckpointLoadOptions, CheckpointMetadata, CheckpointValue, ComputeDevice, DeterministicRng,
    Dropout, Embedding, ExecutionMode, InitStrategy, Linear, LstmConfig, Param, ParamStore,
    Seq2SeqConfig, Seq2SeqDecoder, Seq2SeqEncoder, Tensor, decode_beam, decode_greedy,
    forward_train, save_checkpoint,
};

use crate::common::{
    ConfigReader, DeltaVocab, SEQ2SEQ_EOS_ID, SEQ2SEQ_PAD_ID, SEQ2SEQ_SOS_ID, SEQ2SEQ_UNK_ID,
    SEQ2SEQ_VOCAB_PREFIX, Seq2SeqVocab, cross_entropy_with_ignore, load_model_bundle,
    new_param_store, nll_loss_with_ignore, sort_by_length_desc, unsort_vec,
    usize_slice_to_u32_tensor,
};

/// Default MWT inference batch size.
pub const DEFAULT_MWT_BATCH_SIZE: usize = 50;

/// Default maximum MWT decoding length.
pub const DEFAULT_MWT_MAX_DEC_LEN: usize = 50;

/// Hyperparameter configuration for [`MwtModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MwtConfig {
    /// Language code or treebank shorthand.
    pub lang: String,
    /// Character vocabulary size (`Seq2SeqVocab::len()`).
    pub vocab_size: usize,
    /// Character embedding dimension (upstream default `50`).
    pub emb_dim: usize,
    /// Decoder hidden dimension / total BiLSTM encoder width (upstream default `100`, even).
    pub hidden_dim: usize,
    /// Number of BiLSTM encoder layers (upstream default `1`).
    pub num_layers: usize,
    /// Inter-layer dropout probability (upstream default `0.5`).
    pub dropout: f64,
    /// Embedding dropout probability (upstream default `0.5`).
    pub emb_dropout: f64,
    /// Attention kind string (`"soft"`, `"mlp"`, `"linear"`, `"deep"`).
    pub attn_type: String,
    /// Maximum output character sequence length during decoding (upstream default `50`).
    pub max_dec_len: usize,
    /// Beam width for Seq2Seq decoding (`1` uses greedy decoding).
    pub beam_size: usize,
    /// Default inference batch size.
    pub batch_size: usize,
    /// Whether this model relies solely on `expansion_dict` without neural weights.
    pub dict_only: bool,
    /// Whether `expansion_dict` takes priority over neural predictions.
    pub ensemble_dict: bool,
    /// Whether to use the binary split `CharacterClassifier` instead of Seq2Seq.
    pub force_exact_pieces: bool,
    /// Whether the pointer-generator copy gate (`copy_gate`) is enabled in Seq2Seq mode.
    #[serde(default)]
    pub copy: bool,
}

impl MwtConfig {
    /// Creates an [`MwtConfig`] with Stanza defaults for `lang` and `vocab_size`.
    pub fn new(lang: impl Into<String>, vocab_size: usize) -> Self {
        Self {
            lang: lang.into(),
            vocab_size,
            emb_dim: 50,
            hidden_dim: 100,
            num_layers: 1,
            dropout: 0.5,
            emb_dropout: 0.5,
            attn_type: "soft".to_string(),
            max_dec_len: DEFAULT_MWT_MAX_DEC_LEN,
            beam_size: 1,
            batch_size: DEFAULT_MWT_BATCH_SIZE,
            dict_only: false,
            ensemble_dict: true,
            force_exact_pieces: false,
            copy: false,
        }
    }

    /// Enables or disables the pointer-generator copy gate (`copy_gate`) in Seq2Seq mode.
    pub const fn with_copy(mut self, copy: bool) -> Self {
        self.copy = copy;
        self
    }

    /// Parses `attn_type` into a layer-5 [`AttentionKind`].
    pub fn attention_kind(&self) -> Result<AttentionKind> {
        parse_attention_kind("mwt", &self.attn_type)
    }

    /// Validates configuration invariants, returning `E406` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < SEQ2SEQ_VOCAB_PREFIX.len() {
            return Err(StanzaError::model(
                "mwt",
                format!("vocab_size must be at least 4, got {}", self.vocab_size),
            ));
        }
        if !self.dict_only {
            if self.emb_dim == 0
                || self.hidden_dim == 0
                || !self.hidden_dim.is_multiple_of(2)
                || self.num_layers == 0
            {
                return Err(StanzaError::model(
                    "mwt",
                    format!(
                        "invalid neural dimensions: emb_dim={}, hidden_dim={} (must be positive even), num_layers={}",
                        self.emb_dim, self.hidden_dim, self.num_layers
                    ),
                ));
            }
            if !self.force_exact_pieces {
                self.attention_kind()?;
            }
        }
        if self.max_dec_len == 0 || self.beam_size == 0 || self.batch_size == 0 {
            return Err(StanzaError::model(
                "mwt",
                "max_dec_len, beam_size, and batch_size must be positive",
            ));
        }
        Ok(())
    }

    /// Parses an [`MwtConfig`] from a checkpoint hyperparameter map.
    pub fn from_checkpoint_map(
        map: &BTreeMap<String, CheckpointValue>,
        vocab: &Seq2SeqVocab,
    ) -> Result<Self> {
        let reader = ConfigReader::new("mwt", map);
        let lang = reader
            .optional_str("shorthand")?
            .or(reader.optional_str("lang")?)
            .unwrap_or(vocab.lang())
            .to_string();
        let dict_only = reader.bool_or("dict_only", false)?;
        let force_exact_pieces = reader.bool_or("force_exact_pieces", false)?;
        let vocab_size = reader.usize_or("vocab_size", vocab.len())?;
        let emb_dim = if dict_only {
            reader.usize_or("emb_dim", 50)?
        } else {
            reader.required_usize("emb_dim")?
        };
        let hidden_dim = if dict_only {
            reader.usize_or("hidden_dim", 100)?
        } else {
            reader.required_usize("hidden_dim")?
        };
        let num_layers = reader.usize_or("num_layers", 1)?;
        let dropout = reader.f64_or("dropout", 0.5)?;
        let emb_dropout = reader.f64_or("emb_dropout", 0.5)?;
        let attn_type = reader.str_or("attn_type", "soft")?.to_string();
        let max_dec_len = reader.usize_or("max_dec_len", DEFAULT_MWT_MAX_DEC_LEN)?;
        let beam_size = reader.usize_or("beam_size", 1)?;
        let batch_size = reader.usize_or("batch_size", DEFAULT_MWT_BATCH_SIZE)?;
        let ensemble_dict = reader.bool_or("ensemble_dict", true)?;
        let copy = reader.bool_or("copy", false)?;

        let cfg = Self {
            lang,
            vocab_size,
            emb_dim,
            hidden_dim,
            num_layers,
            dropout,
            emb_dropout,
            attn_type,
            max_dec_len,
            beam_size,
            batch_size,
            dict_only,
            ensemble_dict,
            force_exact_pieces,
            copy,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration into a checkpoint metadata map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "lang".to_string(),
            CheckpointValue::String(self.lang.clone()),
        );
        map.insert(
            "vocab_size".to_string(),
            CheckpointValue::Int(self.vocab_size as i64),
        );
        map.insert(
            "emb_dim".to_string(),
            CheckpointValue::Int(self.emb_dim as i64),
        );
        map.insert(
            "hidden_dim".to_string(),
            CheckpointValue::Int(self.hidden_dim as i64),
        );
        map.insert(
            "num_layers".to_string(),
            CheckpointValue::Int(self.num_layers as i64),
        );
        map.insert("dropout".to_string(), CheckpointValue::Float(self.dropout));
        map.insert(
            "emb_dropout".to_string(),
            CheckpointValue::Float(self.emb_dropout),
        );
        map.insert(
            "attn_type".to_string(),
            CheckpointValue::String(self.attn_type.clone()),
        );
        map.insert(
            "max_dec_len".to_string(),
            CheckpointValue::Int(self.max_dec_len as i64),
        );
        map.insert(
            "beam_size".to_string(),
            CheckpointValue::Int(self.beam_size as i64),
        );
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        map.insert(
            "dict_only".to_string(),
            CheckpointValue::Bool(self.dict_only),
        );
        map.insert(
            "ensemble_dict".to_string(),
            CheckpointValue::Bool(self.ensemble_dict),
        );
        map.insert(
            "force_exact_pieces".to_string(),
            CheckpointValue::Bool(self.force_exact_pieces),
        );
        map.insert("copy".to_string(), CheckpointValue::Bool(self.copy));
        map
    }
}

pub(crate) fn parse_attention_kind(model_name: &str, raw: &str) -> Result<AttentionKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "soft" | "soft_dot" => Ok(AttentionKind::SoftDot),
        "mlp" | "basic" => Ok(AttentionKind::Mlp),
        "linear" => Ok(AttentionKind::Linear),
        "deep" => Ok(AttentionKind::Deep),
        other => Err(StanzaError::model(
            model_name,
            format!("unsupported attention type '{other}' (expected soft, mlp, linear, or deep)"),
        )),
    }
}

#[derive(Debug, Clone)]
struct CharacterClassifierInner {
    vocab_size: usize,
    embedding: Embedding,
    emb_drop: Dropout,
    encoder: BiLstm,
    out_linear0: Linear,
    out_linear2: Linear,
}

impl CharacterClassifierInner {
    fn new(store: &ParamStore, config: &MwtConfig, rng: &mut DeterministicRng) -> Result<Self> {
        let root = store.scope("");
        let embedding = Embedding::new(
            &root.push("embedding"),
            config.vocab_size,
            config.emb_dim,
            Some(SEQ2SEQ_PAD_ID),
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
        let encoder = BiLstm::new(&root.push("encoder"), enc_cfg, rng)?;
        let out_scope = root.push("output_layer");
        let out_linear0 = Linear::new(
            &out_scope.push("0"),
            config.hidden_dim,
            config.hidden_dim,
            true,
            rng,
        )?;
        let out_linear2 = Linear::new(&out_scope.push("2"), config.hidden_dim, 2, true, rng)?;
        Ok(Self {
            vocab_size: config.vocab_size,
            embedding,
            emb_drop,
            encoder,
            out_linear0,
            out_linear2,
        })
    }

    fn forward(
        &self,
        src_ids: &[Vec<usize>],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let batch = src_ids.len();
        let max_len = src_ids.iter().map(Vec::len).max().unwrap_or(0);
        if batch == 0 || max_len == 0 {
            return Err(StanzaError::model(
                "mwt",
                "CharacterClassifier requires non-empty batch and sequences",
            ));
        }
        let mut flat = vec![SEQ2SEQ_PAD_ID as u32; batch * max_len];
        let mut lens = Vec::with_capacity(batch);
        for (b, seq) in src_ids.iter().enumerate() {
            lens.push(seq.len());
            for (t, &id) in seq.iter().enumerate() {
                let clamped = if id >= self.vocab_size {
                    SEQ2SEQ_UNK_ID
                } else {
                    id
                };
                flat[b * max_len + t] = clamped as u32;
            }
        }
        let device = self.embedding.weight().device();
        let src_tensor = Tensor::from_slice_u32(&flat, [batch, max_len], &device)?;
        let emb = self.embedding.forward(&src_tensor, mode)?;
        let emb = self.emb_drop.forward(&emb, mode, rng.as_deref_mut())?;
        let (encoded, _) = self
            .encoder
            .forward_padded_with_lengths(&emb, &lens, None, mode, rng)?;
        let hidden = self.out_linear0.forward(&encoded, mode)?.relu()?;
        self.out_linear2.forward(&hidden, mode)
    }
}

#[derive(Debug, Clone)]
struct MwtCopySeq2Seq {
    config: MwtConfig,
    embedding: Embedding,
    emb_drop: Dropout,
    encoder: BiLstm,
    dec_weight_ih: Param,
    dec_weight_hh: Param,
    dec_bias_ih: Param,
    dec_bias_hh: Param,
    attention: BasicAttention,
    dec2vocab: Linear,
    copy_gate: Linear,
}

impl MwtCopySeq2Seq {
    fn new(store: &ParamStore, config: &MwtConfig, rng: &mut DeterministicRng) -> Result<Self> {
        let root = store.scope("");
        let embedding = Embedding::new(
            &root.push("embedding"),
            config.vocab_size,
            config.emb_dim,
            Some(SEQ2SEQ_PAD_ID),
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
        let encoder = BiLstm::new(&root.push("encoder"), enc_cfg, rng)?;

        let dec_scope = root.push("decoder");
        let cell_scope = dec_scope.push("lstm_cell");
        let h = config.hidden_dim;
        let bound = (1.0 / (h as f64)).sqrt();
        let w_init = InitStrategy::Uniform {
            low: -bound,
            high: bound,
        };
        let dtype = root.default_dtype();
        let dec_weight_ih = cell_scope.get_or_init(
            "weight_ih",
            [4 * h, config.emb_dim],
            dtype,
            true,
            |s, dt, d| w_init.initialize_tensor(s, dt, d, rng),
        )?;
        let dec_weight_hh =
            cell_scope.get_or_init("weight_hh", [4 * h, h], dtype, true, |s, dt, d| {
                w_init.initialize_tensor(s, dt, d, rng)
            })?;
        let dec_bias_ih = cell_scope.get_or_init("bias_ih", [4 * h], dtype, true, |s, dt, d| {
            w_init.initialize_tensor(s, dt, d, rng)
        })?;
        let dec_bias_hh = cell_scope.get_or_init("bias_hh", [4 * h], dtype, true, |s, dt, d| {
            w_init.initialize_tensor(s, dt, d, rng)
        })?;

        let attention = BasicAttention::new(
            &dec_scope.push("attention_layer"),
            h,
            config.attention_kind()?,
            rng,
        )?;
        let dec2vocab = Linear::new(&root.push("dec2vocab"), h, config.vocab_size, true, rng)?;
        let copy_gate = Linear::new(&root.push("copy_gate"), h, 1, true, rng)?;

        Ok(Self {
            config: config.clone(),
            embedding,
            emb_drop,
            encoder,
            dec_weight_ih,
            dec_weight_hh,
            dec_bias_ih,
            dec_bias_hh,
            attention,
            dec2vocab,
            copy_gate,
        })
    }

    fn device(&self) -> ComputeDevice {
        self.embedding.weight().device()
    }

    fn encode(
        &self,
        src_ids_clamped: &Tensor,
        src_lens: &[usize],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let mut enc_inputs = self.embedding.forward(src_ids_clamped, mode)?;
        enc_inputs = self
            .emb_drop
            .forward(&enc_inputs, mode, rng.as_deref_mut())?;
        let (context, state) =
            self.encoder
                .forward_padded_with_lengths(&enc_inputs, src_lens, None, mode, rng)?;
        let total_rows = self.config.num_layers * 2;
        let hn_rev = state.h.narrow(0, total_rows - 1, 1)?.squeeze(0)?;
        let hn_fwd = state.h.narrow(0, total_rows - 2, 1)?.squeeze(0)?;
        let cn_rev = state.c.narrow(0, total_rows - 1, 1)?.squeeze(0)?;
        let cn_fwd = state.c.narrow(0, total_rows - 2, 1)?.squeeze(0)?;
        let h = Tensor::cat(&[&hn_rev, &hn_fwd], 1)?;
        let c = Tensor::cat(&[&cn_rev, &cn_fwd], 1)?;
        Ok((context, h, c))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_raw(
        &self,
        step_emb: &Tensor,
        prev_h: &Tensor,
        prev_c: &Tensor,
        context: &Tensor,
        ctx_mask: &Tensor,
        mode: ExecutionMode,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let (w_ih, w_hh, b_ih, b_hh) = match mode {
            ExecutionMode::Train => (
                self.dec_weight_ih.as_tensor().t()?,
                self.dec_weight_hh.as_tensor().t()?,
                self.dec_bias_ih.as_tensor(),
                self.dec_bias_hh.as_tensor(),
            ),
            ExecutionMode::Eval => (
                self.dec_weight_ih.as_eval_tensor().t()?,
                self.dec_weight_hh.as_eval_tensor().t()?,
                self.dec_bias_ih.as_eval_tensor(),
                self.dec_bias_hh.as_eval_tensor(),
            ),
        };
        let gates = step_emb
            .matmul(&w_ih)?
            .broadcast_add(&b_ih)?
            .add(&prev_h.matmul(&w_hh)?.broadcast_add(&b_hh)?)?;
        let chunks = gates.chunk(4, 1)?;
        let i_gate = chunks[0].sigmoid()?;
        let f_gate = chunks[1].sigmoid()?;
        let g_gate = chunks[2].tanh()?;
        let o_gate = chunks[3].sigmoid()?;
        let next_c = f_gate.mul(prev_c)?.add(&i_gate.mul(&g_gate)?)?;
        let next_h = o_gate.mul(&next_c.tanh()?)?;

        let (h_tilde, attn) = self
            .attention
            .forward(&next_h, context, Some(ctx_mask), mode)?;
        let logits = self.dec2vocab.forward(&h_tilde, mode)?;
        let gen_log_probs = logits.log_softmax(1)?;
        Ok((h_tilde, next_h, next_c, attn, gen_log_probs))
    }

    fn combine_with_copy_train(
        &self,
        h_tilde: &Tensor,
        attn: &Tensor,
        gen_log_probs: &Tensor,
        src_one_hot: &Tensor,
        mode: ExecutionMode,
    ) -> Result<Tensor> {
        let copy_logit = self.copy_gate.forward(h_tilde, mode)?;
        let p_copy = copy_logit.sigmoid()?;
        let p_nocopy = copy_logit.neg()?.sigmoid()?;
        let scattered = attn.unsqueeze(1)?.matmul(src_one_hot)?.squeeze(1)?;
        let p_copy_vocab = scattered.broadcast_mul(&p_copy)?;
        let p_gen_vocab = gen_log_probs.exp()?.broadcast_mul(&p_nocopy)?;
        p_gen_vocab.add(&p_copy_vocab)?.affine(1.0, 1e-12)?.log()
    }

    fn combine_with_copy_eval_vec(
        &self,
        h_tilde: &Tensor,
        attn: &Tensor,
        gen_log_probs: &Tensor,
        src_raw_ids: &[Vec<usize>],
        extended_vocab_size: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let batch = src_raw_ids.len();
        let base_v = self.config.vocab_size;
        let gen_lp_flat = gen_log_probs.to_vec_f32()?;
        let copy_logits = self
            .copy_gate
            .forward(h_tilde, ExecutionMode::Eval)?
            .to_vec_f32()?;
        let attn_dims = attn.dims();
        let attn_flat = attn.to_vec_f32()?;

        let mut out = Vec::with_capacity(batch);
        for (b, src_seq) in src_raw_ids.iter().enumerate() {
            let logit = f64::from(copy_logits[b]);
            let p_copy = 1.0 / (1.0 + (-logit).exp());
            let p_nocopy = 1.0 - p_copy;

            let attn_row = &attn_flat[b * attn_dims[1]..(b + 1) * attn_dims[1]];
            let s_slice = &attn_row[..src_seq.len()];
            let attn_sum: f64 = s_slice
                .iter()
                .map(|&x| f64::from(x))
                .sum::<f64>()
                .max(1e-12);

            let mut probs = vec![0.0f64; extended_vocab_size];
            let unk_gen = f64::from(gen_lp_flat[b * base_v + SEQ2SEQ_UNK_ID]).exp();
            for v in 0..extended_vocab_size {
                let p_gen = if v < base_v {
                    f64::from(gen_lp_flat[b * base_v + v]).exp()
                } else {
                    unk_gen
                };
                probs[v] = p_nocopy * p_gen;
            }
            for (&src_id, &a_val) in src_seq.iter().zip(s_slice.iter()) {
                if src_id < extended_vocab_size {
                    probs[src_id] += p_copy * (f64::from(a_val) / attn_sum);
                }
            }
            let log_probs: Vec<f32> = probs
                .into_iter()
                .map(|p| (p.max(1e-30)).ln() as f32)
                .collect();
            out.push(log_probs);
        }
        Ok(out)
    }

    fn forward_train(
        &self,
        src_ids: &[Vec<usize>],
        tgt_in_ids: &[Vec<usize>],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        let batch = src_ids.len();
        let max_src = src_ids.iter().map(Vec::len).max().unwrap_or(1);
        let max_tgt = tgt_in_ids.iter().map(Vec::len).max().unwrap_or(1);
        let base_v = self.config.vocab_size;

        let mut src_flat = vec![SEQ2SEQ_PAD_ID; batch * max_src];
        let mut mask_flat = vec![1usize; batch * max_src];
        let mut src_lens = Vec::with_capacity(batch);
        let mut one_hot_flat = vec![0.0f32; batch * max_src * base_v];
        for (b, seq) in src_ids.iter().enumerate() {
            src_lens.push(seq.len());
            for (t, &id) in seq.iter().enumerate() {
                let clamped = if id >= base_v { SEQ2SEQ_UNK_ID } else { id };
                src_flat[b * max_src + t] = clamped;
                mask_flat[b * max_src + t] = 0;
                one_hot_flat[(b * max_src + t) * base_v + clamped] = 1.0;
            }
        }
        let mut tgt_flat = vec![SEQ2SEQ_PAD_ID; batch * max_tgt];
        for (b, seq) in tgt_in_ids.iter().enumerate() {
            for (t, &id) in seq.iter().enumerate() {
                tgt_flat[b * max_tgt + t] = if id >= base_v { SEQ2SEQ_UNK_ID } else { id };
            }
        }

        let dev = self.device();
        let src_t = usize_slice_to_u32_tensor(&src_flat, [batch, max_src], &dev)?;
        let mask_t = usize_slice_to_u32_tensor(&mask_flat, [batch, max_src], &dev)?;
        let src_one_hot = Tensor::from_slice_f32(&one_hot_flat, [batch, max_src, base_v], &dev)?;

        let (context, mut h, mut c) =
            self.encode(&src_t, &src_lens, ExecutionMode::Train, Some(rng))?;

        let tgt_t = usize_slice_to_u32_tensor(&tgt_flat, [batch, max_tgt], &dev)?;
        let tgt_embs = self.emb_drop.forward(
            &self.embedding.forward(&tgt_t, ExecutionMode::Train)?,
            ExecutionMode::Train,
            Some(rng),
        )?;

        let mut step_lps = Vec::with_capacity(max_tgt);
        for t in 0..max_tgt {
            let step_emb = tgt_embs.narrow(1, t, 1)?.squeeze(1)?;
            let (h_tilde, next_h, next_c, attn, gen_lp) =
                self.decode_step_raw(&step_emb, &h, &c, &context, &mask_t, ExecutionMode::Train)?;
            h = next_h;
            c = next_c;
            let combined_lp = self.combine_with_copy_train(
                &h_tilde,
                &attn,
                &gen_lp,
                &src_one_hot,
                ExecutionMode::Train,
            )?;
            step_lps.push(combined_lp);
        }
        let refs: Vec<&Tensor> = step_lps.iter().collect();
        Tensor::stack(&refs, 1)
    }

    fn predict_batch(
        &self,
        src_raw_ids: &[Vec<usize>],
        extended_vocab_size: usize,
    ) -> Result<Vec<Vec<usize>>> {
        let batch = src_raw_ids.len();
        let max_src = src_raw_ids.iter().map(Vec::len).max().unwrap_or(1);
        let base_v = self.config.vocab_size;

        let mut src_flat = vec![SEQ2SEQ_PAD_ID; batch * max_src];
        let mut mask_flat = vec![1usize; batch * max_src];
        let mut src_lens = Vec::with_capacity(batch);
        for (b, seq) in src_raw_ids.iter().enumerate() {
            src_lens.push(seq.len());
            for (t, &id) in seq.iter().enumerate() {
                src_flat[b * max_src + t] = if id >= base_v { SEQ2SEQ_UNK_ID } else { id };
                mask_flat[b * max_src + t] = 0;
            }
        }

        let dev = self.device();
        let src_t = usize_slice_to_u32_tensor(&src_flat, [batch, max_src], &dev)?;
        let mask_t = usize_slice_to_u32_tensor(&mask_flat, [batch, max_src], &dev)?;
        let (context, h0, c0) = self.encode(&src_t, &src_lens, ExecutionMode::Eval, None)?;

        if self.config.beam_size <= 1 {
            let mut h = h0;
            let mut c = c0;
            let mut cur_tokens = vec![SEQ2SEQ_SOS_ID; batch];
            let mut done = vec![false; batch];
            let mut total_done = 0usize;
            let mut outputs: Vec<Vec<usize>> = vec![Vec::new(); batch];

            for _ in 0..self.config.max_dec_len {
                if total_done >= batch {
                    break;
                }
                let clamped: Vec<usize> = cur_tokens
                    .iter()
                    .map(|&id| if id >= base_v { SEQ2SEQ_UNK_ID } else { id })
                    .collect();
                let tok_t = usize_slice_to_u32_tensor(&clamped, [batch], &dev)?;
                let step_emb = self.embedding.forward(&tok_t, ExecutionMode::Eval)?;
                let (h_tilde, next_h, next_c, attn, gen_lp) = self.decode_step_raw(
                    &step_emb,
                    &h,
                    &c,
                    &context,
                    &mask_t,
                    ExecutionMode::Eval,
                )?;
                h = next_h;
                c = next_c;

                let step_lps = self.combine_with_copy_eval_vec(
                    &h_tilde,
                    &attn,
                    &gen_lp,
                    src_raw_ids,
                    extended_vocab_size,
                )?;
                for (b, row) in step_lps.iter().enumerate() {
                    let best = argmax_f32(row);
                    cur_tokens[b] = best;
                    if !done[b] {
                        if best == SEQ2SEQ_EOS_ID {
                            done[b] = true;
                            total_done += 1;
                        } else {
                            outputs[b].push(best);
                        }
                    }
                }
            }
            return Ok(outputs);
        }

        let mut all_hyps = Vec::with_capacity(batch);
        for (b, src_seq) in src_raw_ids.iter().enumerate() {
            let ctx_b = context.narrow(0, b, 1)?;
            let mask_b = mask_t.narrow(0, b, 1)?;
            let hb = h0.narrow(0, b, 1)?;
            let cb = c0.narrow(0, b, 1)?;
            let hyp =
                self.beam_search_single(&ctx_b, &mask_b, hb, cb, src_seq, extended_vocab_size)?;
            all_hyps.push(hyp);
        }
        Ok(all_hyps)
    }

    fn beam_search_single(
        &self,
        context_1: &Tensor,
        ctx_mask_1: &Tensor,
        h0: Tensor,
        c0: Tensor,
        src_seq: &[usize],
        extended_vocab_size: usize,
    ) -> Result<Vec<usize>> {
        let base_v = self.config.vocab_size;
        let beam_size = self.config.beam_size;
        let dev = self.device();
        let single_src = vec![src_seq.to_vec()];

        #[derive(Clone)]
        struct BeamNode {
            score: f64,
            tokens: Vec<usize>,
            last_token: usize,
            h: Tensor,
            c: Tensor,
            finished: bool,
        }

        let mut beams = vec![BeamNode {
            score: 0.0,
            tokens: Vec::new(),
            last_token: SEQ2SEQ_SOS_ID,
            h: h0,
            c: c0,
            finished: false,
        }];

        for _ in 0..self.config.max_dec_len {
            if beams.iter().all(|b| b.finished) {
                break;
            }
            let mut candidates: Vec<BeamNode> = Vec::new();
            for node in &beams {
                if node.finished {
                    candidates.push(node.clone());
                    continue;
                }
                let clamped = if node.last_token >= base_v {
                    SEQ2SEQ_UNK_ID
                } else {
                    node.last_token
                };
                let tok_t = usize_slice_to_u32_tensor(&[clamped], [1], &dev)?;
                let step_emb = self.embedding.forward(&tok_t, ExecutionMode::Eval)?;
                let (h_tilde, next_h, next_c, attn, gen_lp) = self.decode_step_raw(
                    &step_emb,
                    &node.h,
                    &node.c,
                    context_1,
                    ctx_mask_1,
                    ExecutionMode::Eval,
                )?;
                let step_lps = self.combine_with_copy_eval_vec(
                    &h_tilde,
                    &attn,
                    &gen_lp,
                    &single_src,
                    extended_vocab_size,
                )?;
                let row = &step_lps[0];
                let mut scored: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for (tok_id, lp) in scored.into_iter().take(beam_size) {
                    let mut next_tokens = node.tokens.clone();
                    let finished = tok_id == SEQ2SEQ_EOS_ID;
                    if !finished {
                        next_tokens.push(tok_id);
                    }
                    candidates.push(BeamNode {
                        score: node.score + f64::from(lp),
                        tokens: next_tokens,
                        last_token: tok_id,
                        h: next_h.clone(),
                        c: next_c.clone(),
                        finished,
                    });
                }
            }
            candidates.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.tokens.cmp(&b.tokens))
            });
            candidates.truncate(beam_size);
            beams = candidates;
        }

        Ok(beams
            .into_iter()
            .next()
            .map(|b| b.tokens)
            .unwrap_or_else(Vec::new))
    }
}

fn argmax_f32(values: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in values.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

#[derive(Debug, Clone)]
enum MwtBackend {
    DictOnly,
    Seq2Seq {
        encoder: Box<Seq2SeqEncoder>,
        decoder: Box<Seq2SeqDecoder>,
    },
    Seq2SeqCopy(Box<MwtCopySeq2Seq>),
    CharacterClassifier(Box<CharacterClassifierInner>),
}

/// Hybrid dictionary + neural MWT expander supporting both inference and training.
#[derive(Debug, Clone)]
pub struct MwtModel {
    config: MwtConfig,
    vocab: Seq2SeqVocab,
    expansion_dict: BTreeMap<String, String>,
    store: ParamStore,
    backend: MwtBackend,
}

impl MwtModel {
    /// Creates a freshly initialized [`MwtModel`] on `device`.
    pub fn new(
        config: MwtConfig,
        vocab: Seq2SeqVocab,
        expansion_dict: BTreeMap<String, String>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        config.validate()?;
        if vocab.len() != config.vocab_size {
            return Err(StanzaError::model(
                "mwt",
                format!(
                    "vocab size {} does not match config.vocab_size {}",
                    vocab.len(),
                    config.vocab_size
                ),
            ));
        }

        let store = new_param_store(&device);
        let backend = if config.dict_only {
            MwtBackend::DictOnly
        } else if config.force_exact_pieces {
            MwtBackend::CharacterClassifier(Box::new(CharacterClassifierInner::new(
                &store, &config, rng,
            )?))
        } else if config.copy {
            MwtBackend::Seq2SeqCopy(Box::new(MwtCopySeq2Seq::new(&store, &config, rng)?))
        } else {
            let s2s_cfg = Seq2SeqConfig::new(config.vocab_size, config.emb_dim, config.hidden_dim)
                .with_num_layers(config.num_layers)
                .with_dropout(config.dropout)
                .with_emb_dropout(config.emb_dropout)
                .with_attn_kind(config.attention_kind()?)
                .with_pad_id(Some(SEQ2SEQ_PAD_ID));
            let root = store.scope("");
            let encoder = Box::new(Seq2SeqEncoder::new(&root, s2s_cfg.clone(), rng)?);
            let decoder = Box::new(Seq2SeqDecoder::new(&root, s2s_cfg, rng)?);
            MwtBackend::Seq2Seq { encoder, decoder }
        };

        Ok(Self {
            config,
            vocab,
            expansion_dict,
            store,
            backend,
        })
    }

    /// Returns the model configuration.
    pub const fn config(&self) -> &MwtConfig {
        &self.config
    }

    /// Returns the 4-prefix Seq2Seq vocabulary.
    pub const fn vocab(&self) -> &Seq2SeqVocab {
        &self.vocab
    }

    /// Returns the learned MWT expansion frequency dictionary.
    pub const fn expansion_dict(&self) -> &BTreeMap<String, String> {
        &self.expansion_dict
    }

    /// Returns the parameter store for training and optimization.
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the compute device hosting this model.
    pub fn device(&self) -> &ComputeDevice {
        self.store.device()
    }

    /// Looks up `word` in `expansion_dict` applying Python Stanza's 3-step case-preservation rules:
    /// 1. Exact match
    /// 2. All-uppercase match (`word.isupper()` -> lowercase lookup -> `.to_uppercase()`)
    /// 3. Title/leading-case match (`word[0].isupper() && word[1..].islower()` -> lowercase lookup -> capitalize first char)
    pub fn dict_expansion(&self, word: &str) -> Option<String> {
        if let Some(exact) = self.expansion_dict.get(word) {
            return Some(exact.clone());
        }
        if is_python_upper(word) {
            let lower = word.to_lowercase();
            if let Some(exp) = self.expansion_dict.get(&lower) {
                return Some(exp.to_uppercase());
            }
        }
        if is_leading_capitalized(word) {
            let lower = word.to_lowercase();
            if let Some(exp) = self.expansion_dict.get(&lower) {
                return Some(capitalize_first_char(exp));
            }
        }
        None
    }

    /// Expands a batch of candidate MWT surface tokens into space-separated word strings.
    pub fn expand_tokens(&self, tokens: &[&str]) -> Result<Vec<String>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.config.dict_only {
            return Ok(tokens
                .iter()
                .map(|&w| self.dict_expansion(w).unwrap_or_else(|| w.to_string()))
                .collect());
        }

        if self.config.ensemble_dict {
            let mut results: Vec<Option<String>> = vec![None; tokens.len()];
            let mut misses: Vec<(usize, &str)> = Vec::new();
            for (i, &tok) in tokens.iter().enumerate() {
                if let Some(hit) = self.dict_expansion(tok) {
                    results[i] = Some(hit);
                } else {
                    misses.push((i, tok));
                }
            }
            if !misses.is_empty() {
                let miss_words: Vec<&str> = misses.iter().map(|&(_, w)| w).collect();
                let neural_preds = self.predict_neural(&miss_words)?;
                for ((orig_i, _), pred) in misses.into_iter().zip(neural_preds) {
                    results[orig_i] = Some(pred);
                }
            }
            let mut out = Vec::with_capacity(tokens.len());
            for (idx, item) in results.into_iter().enumerate() {
                out.push(item.unwrap_or_else(|| tokens[idx].to_string()));
            }
            return Ok(out);
        }

        self.predict_neural(tokens)
    }

    fn predict_neural(&self, tokens: &[&str]) -> Result<Vec<String>> {
        let delta_vocab = DeltaVocab::from_texts(&self.vocab, tokens.iter().copied());
        let batch_size = self.config.batch_size.max(1);
        let mut all_preds = Vec::with_capacity(tokens.len());

        for chunk in tokens.chunks(batch_size) {
            let encoded: Vec<(Vec<usize>, &str)> = chunk
                .iter()
                .map(|&w| {
                    let mut seq = Vec::with_capacity(w.chars().count() + 2);
                    seq.push(SEQ2SEQ_SOS_ID);
                    for ch in w.chars() {
                        seq.push(delta_vocab.char2id(ch));
                    }
                    seq.push(SEQ2SEQ_EOS_ID);
                    (seq, w)
                })
                .collect();

            let (sorted, orig_idx) = sort_by_length_desc(encoded, |(seq, _)| seq.len());
            let sorted_seqs: Vec<Vec<usize>> = sorted.iter().map(|(s, _)| s.clone()).collect();
            let sorted_orig: Vec<&str> = sorted.iter().map(|(_, w)| *w).collect();

            let chunk_preds = match &self.backend {
                MwtBackend::DictOnly => sorted_orig.iter().map(|s| (*s).to_string()).collect(),
                MwtBackend::CharacterClassifier(clf) => {
                    let logits = clf.forward(&sorted_seqs, ExecutionMode::Eval, None)?;
                    let dims = logits.dims();
                    let data = logits.to_vec_f32()?;
                    let mut preds = Vec::with_capacity(sorted_seqs.len());
                    for (b, seq) in sorted_seqs.iter().enumerate() {
                        let seq_len = seq.len();
                        let mut out = String::new();
                        for (char_idx, &unit_id) in seq
                            .iter()
                            .enumerate()
                            .take(seq_len.saturating_sub(1))
                            .skip(1)
                        {
                            let base = (b * dims[1] + char_idx) * 2;
                            if data[base + 1] > data[base] {
                                out.push(' ');
                            }
                            out.push_str(delta_vocab.id2unit(unit_id)?);
                        }
                        let trimmed = out.trim();
                        if trimmed.is_empty() {
                            preds.push(sorted_orig[b].to_string());
                        } else {
                            preds.push(trimmed.to_string());
                        }
                    }
                    preds
                }
                MwtBackend::Seq2SeqCopy(core) => {
                    let decoded_ids = core.predict_batch(&sorted_seqs, delta_vocab.len())?;
                    let mut preds = Vec::with_capacity(sorted_seqs.len());
                    for (b, ids) in decoded_ids.into_iter().enumerate() {
                        let mut text = String::new();
                        for id in ids {
                            if id == SEQ2SEQ_EOS_ID {
                                break;
                            }
                            if id >= SEQ2SEQ_VOCAB_PREFIX.len() {
                                text.push_str(delta_vocab.id2unit(id)?);
                            }
                        }
                        if !text.trim().is_empty() && text.contains(' ') {
                            preds.push(text);
                        } else {
                            preds.push(sorted_orig[b].to_string());
                        }
                    }
                    preds
                }
                MwtBackend::Seq2Seq { encoder, decoder } => {
                    let batch_n = sorted_seqs.len();
                    let max_len = sorted_seqs.iter().map(Vec::len).max().unwrap_or(1);
                    let mut src_flat = vec![SEQ2SEQ_PAD_ID as u32; batch_n * max_len];
                    let mut mask_flat = vec![1u32; batch_n * max_len];
                    let mut src_lens = Vec::with_capacity(batch_n);
                    for (b, seq) in sorted_seqs.iter().enumerate() {
                        src_lens.push(seq.len());
                        for (t, &id) in seq.iter().enumerate() {
                            let clamped = if id >= self.config.vocab_size {
                                SEQ2SEQ_UNK_ID
                            } else {
                                id
                            };
                            src_flat[b * max_len + t] = clamped as u32;
                            mask_flat[b * max_len + t] = 0;
                        }
                    }
                    let src_tensor =
                        Tensor::from_slice_u32(&src_flat, [batch_n, max_len], self.device())?;
                    let mask_tensor =
                        Tensor::from_slice_u32(&mask_flat, [batch_n, max_len], self.device())?;

                    let decoded_ids: Vec<Vec<usize>> = if self.config.beam_size <= 1 {
                        decode_greedy(
                            encoder,
                            decoder,
                            &src_tensor,
                            &src_lens,
                            Some(&mask_tensor),
                            self.config.max_dec_len,
                            SEQ2SEQ_SOS_ID,
                            SEQ2SEQ_EOS_ID,
                        )?
                        .into_iter()
                        .map(|h| h.tokens)
                        .collect()
                    } else {
                        let beam_cfg =
                            BeamSearchConfig::new(self.config.beam_size, self.config.max_dec_len)
                                .with_special_ids(SEQ2SEQ_SOS_ID, SEQ2SEQ_EOS_ID);
                        let hyps = decode_beam(
                            encoder,
                            decoder,
                            &src_tensor,
                            &src_lens,
                            Some(&mask_tensor),
                            &beam_cfg,
                        )?;
                        hyps.into_iter()
                            .map(|b_hyps| {
                                b_hyps
                                    .into_iter()
                                    .next()
                                    .map(|h| h.tokens)
                                    .unwrap_or_else(Vec::new)
                            })
                            .collect()
                    };

                    let mut preds = Vec::with_capacity(batch_n);
                    for (b, ids) in decoded_ids.into_iter().enumerate() {
                        let mut text = String::new();
                        for id in ids {
                            if id == SEQ2SEQ_EOS_ID {
                                break;
                            }
                            if id >= SEQ2SEQ_VOCAB_PREFIX.len() {
                                text.push_str(delta_vocab.id2unit(id)?);
                            }
                        }
                        if !text.trim().is_empty() && text.contains(' ') {
                            preds.push(text);
                        } else {
                            preds.push(sorted_orig[b].to_string());
                        }
                    }
                    preds
                }
            };

            let unsorted = unsort_vec(chunk_preds, &orig_idx)?;
            all_preds.extend(unsorted);
        }

        Ok(all_preds)
    }

    /// Computes training loss in [`ExecutionMode::Train`] (`SequenceLoss` for Seq2Seq or
    /// binary cross-entropy for `CharacterClassifier`).
    ///
    /// Returns a differentiable scalar loss suitable for [`Tensor::backward`].
    pub fn forward_loss(
        &self,
        src_seqs: &[Vec<usize>],
        tgt_in_seqs: &[Vec<usize>],
        tgt_out_seqs: &[Vec<usize>],
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        let batch = src_seqs.len();
        if batch == 0 || tgt_in_seqs.len() != batch || tgt_out_seqs.len() != batch {
            return Err(StanzaError::model(
                "mwt",
                "forward_loss requires non-empty matching src, tgt_in, and tgt_out batches",
            ));
        }

        // Sort descending by source length for packed LSTM.
        let triples: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> = src_seqs
            .iter()
            .cloned()
            .zip(tgt_in_seqs.iter().cloned())
            .zip(tgt_out_seqs.iter().cloned())
            .map(|((s, ti), to)| (s, ti, to))
            .collect();
        let (sorted, _) = sort_by_length_desc(triples, |(s, _, _)| s.len());
        let sorted_src: Vec<Vec<usize>> = sorted.iter().map(|(s, _, _)| s.clone()).collect();
        let sorted_ti: Vec<Vec<usize>> = sorted.iter().map(|(_, ti, _)| ti.clone()).collect();
        let sorted_to: Vec<Vec<usize>> = sorted.iter().map(|(_, _, to)| to.clone()).collect();

        match &self.backend {
            MwtBackend::DictOnly => Err(StanzaError::model(
                "mwt",
                "dict_only MWT model has no neural parameters to train",
            )),
            MwtBackend::CharacterClassifier(clf) => {
                let logits = clf.forward(&sorted_src, ExecutionMode::Train, Some(rng))?;
                let dims = logits.dims();
                let mut targets = vec![-1i64; dims[0] * dims[1]];
                for (b, tgt) in sorted_ti.iter().enumerate() {
                    for (t, &label) in tgt.iter().take(dims[1]).enumerate() {
                        targets[b * dims[1] + t] = label as i64;
                    }
                }
                let flat = logits.reshape([dims[0] * dims[1], dims[2]])?;
                cross_entropy_with_ignore(&flat, &targets, -1)
            }
            MwtBackend::Seq2SeqCopy(core) => {
                let max_tgt = sorted_ti.iter().map(Vec::len).max().unwrap_or(1);
                let mut to_flat = vec![SEQ2SEQ_PAD_ID as i64; batch * max_tgt];
                for (b, to) in sorted_to.iter().enumerate() {
                    for (t, &id) in to.iter().enumerate() {
                        to_flat[b * max_tgt + t] = id as i64;
                    }
                }
                let log_probs = core.forward_train(&sorted_src, &sorted_ti, rng)?;
                let flat = log_probs.reshape([batch * max_tgt, self.config.vocab_size])?;
                nll_loss_with_ignore(&flat, &to_flat, SEQ2SEQ_PAD_ID as i64)
            }
            MwtBackend::Seq2Seq { encoder, decoder } => {
                let max_src = sorted_src.iter().map(Vec::len).max().unwrap_or(1);
                let max_tgt = sorted_ti.iter().map(Vec::len).max().unwrap_or(1);
                let mut src_flat = vec![SEQ2SEQ_PAD_ID; batch * max_src];
                let mut mask_flat = vec![1usize; batch * max_src];
                let mut src_lens = Vec::with_capacity(batch);
                for (b, seq) in sorted_src.iter().enumerate() {
                    src_lens.push(seq.len());
                    for (t, &id) in seq.iter().enumerate() {
                        src_flat[b * max_src + t] = if id >= self.config.vocab_size {
                            SEQ2SEQ_UNK_ID
                        } else {
                            id
                        };
                        mask_flat[b * max_src + t] = 0;
                    }
                }
                let mut ti_flat = vec![SEQ2SEQ_PAD_ID; batch * max_tgt];
                let mut to_flat = vec![SEQ2SEQ_PAD_ID as i64; batch * max_tgt];
                for (b, (ti, to)) in sorted_ti.iter().zip(sorted_to.iter()).enumerate() {
                    for (t, &id) in ti.iter().enumerate() {
                        ti_flat[b * max_tgt + t] = id;
                    }
                    for (t, &id) in to.iter().enumerate() {
                        to_flat[b * max_tgt + t] = id as i64;
                    }
                }

                let src_t = usize_slice_to_u32_tensor(&src_flat, [batch, max_src], self.device())?;
                let mask_t =
                    usize_slice_to_u32_tensor(&mask_flat, [batch, max_src], self.device())?;
                let ti_t = usize_slice_to_u32_tensor(&ti_flat, [batch, max_tgt], self.device())?;
                let log_probs = forward_train(
                    encoder,
                    decoder,
                    &src_t,
                    &src_lens,
                    &ti_t,
                    Some(&mask_t),
                    ExecutionMode::Train,
                    Some(rng),
                )?;
                let flat = log_probs.reshape([batch * max_tgt, self.config.vocab_size])?;
                nll_loss_with_ignore(&flat, &to_flat, SEQ2SEQ_PAD_ID as i64)
            }
        }
    }

    /// Restores an [`MwtModel`] from a loaded [`Checkpoint`] (canonical bundle or `.pt`).
    pub fn from_checkpoint(checkpoint: &Checkpoint, device: ComputeDevice) -> Result<Self> {
        let vocab_val = checkpoint.metadata.extras.get("vocab").ok_or_else(|| {
            StanzaError::model("mwt", "checkpoint metadata missing 'vocab' entry")
        })?;
        let vocab = Seq2SeqVocab::from_checkpoint_value(vocab_val)?;
        let config = MwtConfig::from_checkpoint_map(&checkpoint.metadata.config, &vocab)?;
        let expansion_dict =
            extract_string_map("mwt.dict", checkpoint.metadata.extras.get("dict"))?;

        let mut rng = DeterministicRng::from_u64(0);
        let model = Self::new(config.clone(), vocab, expansion_dict, device, &mut rng)?;
        if !config.dict_only {
            // Upstream saves an unused non-persistent SOS_tensor buffer in older .pt files;
            // strip it before strict parameter loading.
            let mut load_ckpt =
                Checkpoint::new(checkpoint.format).with_metadata(checkpoint.metadata.clone());
            for (k, v) in &checkpoint.tensors {
                if k.as_str() != "SOS_tensor" {
                    load_ckpt.insert_tensor(k.clone(), v.clone());
                }
            }
            load_ckpt.load_into_store(&model.store, true)?;
        }
        Ok(model)
    }

    /// Loads an [`MwtModel`] from disk (`.safetensors`, bundle directory, ZIP `.pt`, or legacy `.pt`).
    pub fn load(path: impl AsRef<Path>, device: ComputeDevice) -> Result<Self> {
        let ckpt = load_model_bundle(path, &device, &CheckpointLoadOptions::new())?;
        Self::from_checkpoint(&ckpt, device)
    }

    /// Exports this model to a [`Checkpoint`] ready for canonical bundle persistence.
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut metadata = CheckpointMetadata::new().with_model_kind("mwt");
        metadata.config = self.config.to_checkpoint_map();
        metadata
            .extras
            .insert("vocab".to_string(), self.vocab.to_checkpoint_value());
        let mut dict_map = BTreeMap::new();
        for (k, v) in &self.expansion_dict {
            dict_map.insert(k.clone(), CheckpointValue::String(v.clone()));
        }
        metadata
            .extras
            .insert("dict".to_string(), CheckpointValue::Map(dict_map));

        let mut checkpoint =
            Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(metadata);
        if !self.config.dict_only {
            for (name, tensor) in self.store.export_tensors()? {
                checkpoint.insert_tensor(name, tensor);
            }
        }
        Ok(checkpoint)
    }

    /// Persists this model to a canonical `safetensors` bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }
}

fn extract_string_map(
    context: &str,
    value: Option<&CheckpointValue>,
) -> Result<BTreeMap<String, String>> {
    match value {
        None | Some(CheckpointValue::Null) => Ok(BTreeMap::new()),
        Some(CheckpointValue::Map(map)) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                match v {
                    CheckpointValue::String(s) => {
                        out.insert(k.clone(), s.clone());
                    }
                    _ => {
                        return Err(StanzaError::model(
                            "mwt",
                            format!("{context} entry '{k}' must be a string"),
                        ));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(StanzaError::model(
            "mwt",
            format!("{context} must be a string-to-string map"),
        )),
    }
}

fn is_python_upper(s: &str) -> bool {
    let mut has_cased = false;
    for ch in s.chars() {
        if ch.is_lowercase() {
            return false;
        }
        if ch.is_uppercase() {
            has_cased = true;
        }
    }
    has_cased
}

fn is_leading_capitalized(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    let mut has_lower = false;
    for ch in chars {
        if ch.is_uppercase() {
            return false;
        }
        if ch.is_lowercase() {
            has_lower = true;
        }
    }
    has_lower
}

fn capitalize_first_char(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    for uc in first.to_uppercase() {
        out.push(uc);
    }
    out.push_str(chars.as_str());
    out
}
