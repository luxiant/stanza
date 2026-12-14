//! Character-level neural tokenizer and sentence splitter model (`TokenizerModel`).
//!
//! Mirrors `stanza/models/tokenization/model.py` including independent `tok_clf`, `sent_clf`,
//! and optional `mwt_clf` heads, optional `conv_res`/`hier_conv_res` residual convolutions,
//! optional `hierarchical` second-stage BiLSTM (`rnn2` + bias-free `*_clf2`), optional forward
//! `CharLm`, and `logsigmoid` 3/5-class probability composition.

// DD:DQ-139 — Implements TokenizerConfig and single-model inference/training TokenizerModel with upstream parameter keys.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus PyTorch .pt checkpoints.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{
    BiLstm, CharLm, Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata,
    CheckpointValue, ComputeDevice, Conv1d, Conv1dConfig, DeterministicRng, Dropout, Embedding,
    ExecutionMode, Linear, LstmConfig, ParamStore, Tensor, pack_padded_sequence,
    pad_packed_sequence, save_checkpoint,
};

use crate::common::{
    ConfigReader, TOKEN_PAD_ID, TokenVocab, load_model_bundle, log_sigmoid, new_param_store,
    nll_loss_with_ignore, sort_by_length_desc, unsort_vec, usize_slice_to_u32_tensor,
};
use crate::tokenize::features::{
    DEFAULT_FEAT_FUNCS, LexiconDict, apply_email_url_protection, extract_paragraph_features,
};

/// Default tokenizer inference batch size.
pub const DEFAULT_TOKENIZE_BATCH_SIZE: usize = 32;

/// Default maximum sequence window length during tokenizer inference.
pub const DEFAULT_TOKENIZE_MAX_SEQLEN: usize = 1000;

/// Label class constants produced by [`TokenizerModel`].
pub const LABEL_CONTINUATION: u8 = 0;
/// End of an ordinary token.
pub const LABEL_WORD_END: u8 = 1;
/// End of a sentence.
pub const LABEL_SENT_END: u8 = 2;
/// End of a multi-word token (MWT) candidate.
pub const LABEL_MWT_END: u8 = 3;
/// End of a multi-word token (MWT) that also ends a sentence.
pub const LABEL_MWT_SENT_END: u8 = 4;

/// Hyperparameter configuration for [`TokenizerModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenizerConfig {
    /// Language code (e.g., `"en"`, `"zh-hans"`).
    pub lang: String,
    /// Optional treebank shorthand (e.g., `"en_ewt"`, `"la_ittb"`).
    pub shorthand: String,
    /// Character vocabulary size (`TokenVocab::len()`).
    pub vocab_size: usize,
    /// Character embedding dimensionality (upstream default `32`).
    pub emb_dim: usize,
    /// BiLSTM hidden dimension per direction (upstream default `64`).
    pub hidden_dim: usize,
    /// Number of stacked BiLSTM layers in `rnn` (upstream default `1`).
    pub rnn_layers: usize,
    /// Auxiliary feature dimension per character (`feat_funcs.len() + 2 * num_dict_feat`).
    pub feat_dim: usize,
    /// Enabled auxiliary feature function names.
    pub feat_funcs: Vec<String>,
    /// Main dropout probability (upstream default `0.33`).
    pub dropout: f64,
    /// Auxiliary feature dropout probability (upstream default `0.05`).
    pub feat_dropout: f64,
    /// Noise dropout applied to hierarchical gating (upstream default `0.02`).
    pub tok_noise: f64,
    /// Whether the second-stage hierarchical BiLSTM (`rnn2`, `*_clf2`) is enabled.
    pub hierarchical: bool,
    /// Inverse temperature for hierarchical token-boundary gating (upstream default `0.5`).
    pub hier_invtemp: f64,
    /// Optional residual 1-D convolution kernel sizes (e.g., `[1, 5]`).
    pub conv_res: Option<Vec<usize>>,
    /// Whether residual convolutions combine hierarchically via ReLU + 1x1 `conv_res2`.
    pub hier_conv_res: bool,
    /// Whether MWT output heads (`mwt_clf`, `mwt_clf2`, 5 output classes) are enabled.
    pub use_mwt: bool,
    /// Whether dictionary lookup features are enabled.
    pub use_dictionary: bool,
    /// Half-width window length for dictionary features (`2 * num_dict_feat` dims).
    pub num_dict_feat: usize,
    /// Whether newline characters inside paragraphs are dropped before tokenization.
    pub skip_newline: bool,
    /// Default inference batch size.
    pub batch_size: usize,
    /// Default maximum sliding window sequence length.
    pub max_seqlen: usize,
    /// Whether email/URL interior split suppression is enabled during inference.
    pub use_regex_tokens: bool,
    /// Optional forward CharLM hidden dimension (added to `input_dim` when a CharLM is attached).
    pub charlm_hidden_dim: usize,
}

impl TokenizerConfig {
    /// Creates a [`TokenizerConfig`] with Stanza defaults for `lang` and `vocab_size`.
    pub fn new(lang: impl Into<String>, vocab_size: usize) -> Self {
        let feat_funcs: Vec<String> = DEFAULT_FEAT_FUNCS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let feat_dim = feat_funcs.len();
        Self {
            lang: lang.into(),
            shorthand: String::new(),
            vocab_size,
            emb_dim: 32,
            hidden_dim: 64,
            rnn_layers: 1,
            feat_dim,
            feat_funcs,
            dropout: 0.33,
            feat_dropout: 0.05,
            tok_noise: 0.02,
            hierarchical: true,
            hier_invtemp: 0.5,
            conv_res: None,
            hier_conv_res: false,
            use_mwt: true,
            use_dictionary: false,
            num_dict_feat: 0,
            skip_newline: false,
            batch_size: DEFAULT_TOKENIZE_BATCH_SIZE,
            max_seqlen: DEFAULT_TOKENIZE_MAX_SEQLEN,
            use_regex_tokens: true,
            charlm_hidden_dim: 0,
        }
    }

    /// Returns the number of output classes (`5` with MWT, `3` without MWT).
    pub const fn num_classes(&self) -> usize {
        if self.use_mwt { 5 } else { 3 }
    }

    /// Returns total RNN input dimension (`emb_dim + charlm_hidden_dim + feat_dim`).
    pub const fn input_dim(&self) -> usize {
        self.emb_dim + self.charlm_hidden_dim + self.feat_dim
    }

    /// Validates configuration invariants, returning `E406` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 2 || self.emb_dim == 0 || self.hidden_dim == 0 || self.rnn_layers == 0
        {
            return Err(StanzaError::model(
                "tokenize",
                format!(
                    "invalid tokenizer dimensions: vocab_size={}, emb_dim={}, hidden_dim={}, rnn_layers={}",
                    self.vocab_size, self.emb_dim, self.hidden_dim, self.rnn_layers
                ),
            ));
        }
        let expected_feat = self.feat_funcs.len()
            + if self.use_dictionary {
                self.num_dict_feat * 2
            } else {
                0
            };
        if self.feat_dim != expected_feat {
            return Err(StanzaError::model(
                "tokenize",
                format!(
                    "feat_dim ({}) does not match feat_funcs + dict features ({expected_feat})",
                    self.feat_dim
                ),
            ));
        }
        if let Some(kernels) = &self.conv_res
            && (kernels.is_empty() || kernels.contains(&0))
        {
            return Err(StanzaError::model(
                "tokenize",
                "conv_res kernel sizes must be non-empty positive integers",
            ));
        }
        if self.batch_size == 0 || self.max_seqlen == 0 {
            return Err(StanzaError::model(
                "tokenize",
                "batch_size and max_seqlen must be positive",
            ));
        }
        Ok(())
    }

    /// Parses a [`TokenizerConfig`] from a checkpoint hyperparameter map.
    pub fn from_checkpoint_map(
        map: &BTreeMap<String, CheckpointValue>,
        vocab: &TokenVocab,
        charlm_hidden_dim: usize,
    ) -> Result<Self> {
        let reader = ConfigReader::new("tokenize", map);
        let lang = reader.str_or("lang", vocab.lang())?.to_string();
        let shorthand = reader.str_or("shorthand", "")?.to_string();
        let vocab_size = reader.usize_or("vocab_size", vocab.len())?;
        let emb_dim = reader.required_usize("emb_dim")?;
        let hidden_dim = reader.required_usize("hidden_dim")?;
        let rnn_layers = reader.usize_or("rnn_layers", 1)?;
        let feat_funcs = reader
            .optional_string_list("feat_funcs")?
            .unwrap_or_else(|| {
                DEFAULT_FEAT_FUNCS
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect()
            });
        let use_dictionary = reader.bool_or("use_dictionary", false)?;
        let num_dict_feat = reader.usize_or("num_dict_feat", 0)?;
        let default_feat_dim =
            feat_funcs.len() + if use_dictionary { num_dict_feat * 2 } else { 0 };
        let feat_dim = reader.usize_or("feat_dim", default_feat_dim)?;
        let dropout = reader.f64_or("dropout", 0.33)?;
        let feat_dropout = reader.f64_or("feat_dropout", 0.05)?;
        let tok_noise = reader.f64_or("tok_noise", 0.02)?;
        let hierarchical = reader.bool_or("hierarchical", true)?;
        let hier_invtemp = reader.f64_or("hier_invtemp", 0.5)?;
        let conv_res = match reader.optional_str("conv_res")? {
            Some(spec) if !spec.trim().is_empty() => {
                let mut sizes = Vec::new();
                for part in spec.split(',') {
                    let parsed = part.trim().parse::<usize>().map_err(|_| {
                        StanzaError::model(
                            "tokenize",
                            format!("invalid conv_res kernel size '{part}'"),
                        )
                    })?;
                    sizes.push(parsed);
                }
                Some(sizes)
            }
            _ => None,
        };
        let hier_conv_res = reader.bool_or("hier_conv_res", false)?;
        // Upstream trainer.py defaults missing/None use_mwt to True.
        let use_mwt = reader.bool_or("use_mwt", true)?;
        let skip_newline = reader.bool_or("skip_newline", false)?;
        let batch_size = reader.usize_or("batch_size", DEFAULT_TOKENIZE_BATCH_SIZE)?;
        let max_seqlen = reader.usize_or("max_seqlen", DEFAULT_TOKENIZE_MAX_SEQLEN)?;
        let use_regex_tokens = reader.bool_or("use_regex_tokens", true)?;

        let cfg = Self {
            lang,
            shorthand,
            vocab_size,
            emb_dim,
            hidden_dim,
            rnn_layers,
            feat_dim,
            feat_funcs,
            dropout,
            feat_dropout,
            tok_noise,
            hierarchical,
            hier_invtemp,
            conv_res,
            hier_conv_res,
            use_mwt,
            use_dictionary,
            num_dict_feat,
            skip_newline,
            batch_size,
            max_seqlen,
            use_regex_tokens,
            charlm_hidden_dim,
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
            "shorthand".to_string(),
            CheckpointValue::String(self.shorthand.clone()),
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
            "rnn_layers".to_string(),
            CheckpointValue::Int(self.rnn_layers as i64),
        );
        map.insert(
            "feat_dim".to_string(),
            CheckpointValue::Int(self.feat_dim as i64),
        );
        map.insert(
            "feat_funcs".to_string(),
            CheckpointValue::List(
                self.feat_funcs
                    .iter()
                    .cloned()
                    .map(CheckpointValue::String)
                    .collect(),
            ),
        );
        map.insert("dropout".to_string(), CheckpointValue::Float(self.dropout));
        map.insert(
            "feat_dropout".to_string(),
            CheckpointValue::Float(self.feat_dropout),
        );
        map.insert(
            "tok_noise".to_string(),
            CheckpointValue::Float(self.tok_noise),
        );
        map.insert(
            "hierarchical".to_string(),
            CheckpointValue::Bool(self.hierarchical),
        );
        map.insert(
            "hier_invtemp".to_string(),
            CheckpointValue::Float(self.hier_invtemp),
        );
        if let Some(kernels) = &self.conv_res {
            let joined = kernels
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            map.insert("conv_res".to_string(), CheckpointValue::String(joined));
        } else {
            map.insert("conv_res".to_string(), CheckpointValue::Null);
        }
        map.insert(
            "hier_conv_res".to_string(),
            CheckpointValue::Bool(self.hier_conv_res),
        );
        map.insert("use_mwt".to_string(), CheckpointValue::Bool(self.use_mwt));
        map.insert(
            "use_dictionary".to_string(),
            CheckpointValue::Bool(self.use_dictionary),
        );
        map.insert(
            "num_dict_feat".to_string(),
            CheckpointValue::Int(self.num_dict_feat as i64),
        );
        map.insert(
            "skip_newline".to_string(),
            CheckpointValue::Bool(self.skip_newline),
        );
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        map.insert(
            "max_seqlen".to_string(),
            CheckpointValue::Int(self.max_seqlen as i64),
        );
        map.insert(
            "use_regex_tokens".to_string(),
            CheckpointValue::Bool(self.use_regex_tokens),
        );
        map
    }
}

type EncodedParagraph = (Vec<usize>, Vec<Vec<f32>>, Vec<char>);

/// Single-model character-level neural tokenizer supporting both inference and training.
#[derive(Debug, Clone)]
pub struct TokenizerModel {
    config: TokenizerConfig,
    vocab: TokenVocab,
    store: ParamStore,
    embeddings: Embedding,
    charlm_forward: Option<Arc<CharLm>>,
    rnn: BiLstm,
    conv_res: Vec<Conv1d>,
    conv_res2: Option<Conv1d>,
    tok_clf: Linear,
    sent_clf: Linear,
    mwt_clf: Option<Linear>,
    rnn2: Option<BiLstm>,
    tok_clf2: Option<Linear>,
    sent_clf2: Option<Linear>,
    mwt_clf2: Option<Linear>,
    dropout: Dropout,
    dropout_feat: Dropout,
    toknoise: Dropout,
    lexicon: Option<Vec<String>>,
    lexicon_dict: Option<LexiconDict>,
    external_dict: Option<Vec<u8>>,
}

impl TokenizerModel {
    /// Constructs a freshly initialized [`TokenizerModel`] on `device`.
    pub fn new(
        config: TokenizerConfig,
        vocab: TokenVocab,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        Self::new_with_charlm(config, vocab, None, device, rng)
    }

    /// Constructs a [`TokenizerModel`] with an optional shared forward [`CharLm`].
    pub fn new_with_charlm(
        mut config: TokenizerConfig,
        vocab: TokenVocab,
        charlm_forward: Option<Arc<CharLm>>,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if let Some(clm) = &charlm_forward {
            config.charlm_hidden_dim = clm.hidden_dim();
        }
        config.validate()?;
        if vocab.len() != config.vocab_size {
            return Err(StanzaError::model(
                "tokenize",
                format!(
                    "vocab size {} does not match config.vocab_size {}",
                    vocab.len(),
                    config.vocab_size
                ),
            ));
        }

        let store = new_param_store(&device);
        let root = store.scope("");
        let embeddings = Embedding::new(
            &root.push("embeddings"),
            config.vocab_size,
            config.emb_dim,
            Some(TOKEN_PAD_ID),
            rng,
        )?;

        let input_dim = config.input_dim();
        let rnn_dropout = if config.rnn_layers > 1 {
            config.dropout
        } else {
            0.0
        };
        let rnn_cfg = LstmConfig::new(input_dim, config.hidden_dim)
            .with_num_layers(config.rnn_layers)
            .with_bidirectional(true)
            .with_dropout(rnn_dropout);
        let rnn = BiLstm::new(&root.push("rnn"), rnn_cfg, rng)?;

        let mut conv_res = Vec::new();
        let mut conv_res2 = None;
        if let Some(kernels) = &config.conv_res {
            for (si, &ksize) in kernels.iter().enumerate() {
                let bias = config.hier_conv_res || si == 0;
                let c_cfg = Conv1dConfig::new(input_dim, config.hidden_dim * 2, ksize)
                    .with_padding(ksize / 2)
                    .with_bias(bias);
                conv_res.push(Conv1d::new(
                    &root.push("conv_res").push(&si.to_string()),
                    c_cfg,
                    rng,
                )?);
            }
            if config.hier_conv_res {
                let c2_cfg = Conv1dConfig::new(
                    config.hidden_dim * 2 * kernels.len(),
                    config.hidden_dim * 2,
                    1,
                )
                .with_bias(true);
                conv_res2 = Some(Conv1d::new(&root.push("conv_res2"), c2_cfg, rng)?);
            }
        }

        let out_dim = config.hidden_dim * 2;
        let tok_clf = Linear::new(&root.push("tok_clf"), out_dim, 1, true, rng)?;
        let sent_clf = Linear::new(&root.push("sent_clf"), out_dim, 1, true, rng)?;
        let mwt_clf = if config.use_mwt {
            Some(Linear::new(&root.push("mwt_clf"), out_dim, 1, true, rng)?)
        } else {
            None
        };

        let (rnn2, tok_clf2, sent_clf2, mwt_clf2) = if config.hierarchical {
            let r2_cfg = LstmConfig::new(out_dim, config.hidden_dim)
                .with_num_layers(1)
                .with_bidirectional(true);
            let r2 = BiLstm::new(&root.push("rnn2"), r2_cfg, rng)?;
            let t2 = Linear::new(&root.push("tok_clf2"), out_dim, 1, false, rng)?;
            let s2 = Linear::new(&root.push("sent_clf2"), out_dim, 1, false, rng)?;
            let m2 = if config.use_mwt {
                Some(Linear::new(&root.push("mwt_clf2"), out_dim, 1, false, rng)?)
            } else {
                None
            };
            (Some(r2), Some(t2), Some(s2), m2)
        } else {
            (None, None, None, None)
        };

        let dropout = Dropout::new(config.dropout)?;
        let dropout_feat = Dropout::new(config.feat_dropout)?;
        let toknoise = Dropout::new(config.tok_noise)?;

        Ok(Self {
            config,
            vocab,
            store,
            embeddings,
            charlm_forward,
            rnn,
            conv_res,
            conv_res2,
            tok_clf,
            sent_clf,
            mwt_clf,
            rnn2,
            tok_clf2,
            sent_clf2,
            mwt_clf2,
            dropout,
            dropout_feat,
            toknoise,
            lexicon: None,
            lexicon_dict: None,
            external_dict: None,
        })
    }

    /// Attaches an optional lexicon word list used for dictionary features.
    pub fn with_lexicon(mut self, lexicon: Vec<String>) -> Self {
        let dict = LexiconDict::from_lexicon(&lexicon);
        self.lexicon = Some(lexicon);
        self.lexicon_dict = Some(dict);
        self
    }

    /// Attaches opaque compressed external dictionary metadata bytes (preserved on save).
    pub fn with_external_dict(mut self, bytes: Vec<u8>) -> Self {
        self.external_dict = Some(bytes);
        self
    }

    /// Returns the model configuration.
    pub const fn config(&self) -> &TokenizerConfig {
        &self.config
    }

    /// Returns the 2-prefix character vocabulary.
    pub const fn vocab(&self) -> &TokenVocab {
        &self.vocab
    }

    /// Returns the underlying parameter store for training/optimization.
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the compute device hosting this model's parameters.
    pub fn device(&self) -> &ComputeDevice {
        self.store.device()
    }

    /// Returns the optional lexicon dictionary, if configured.
    pub fn lexicon_dict(&self) -> Option<&LexiconDict> {
        self.lexicon_dict.as_ref()
    }

    /// Returns the optional opaque external dictionary bytes.
    pub fn external_dict(&self) -> Option<&[u8]> {
        self.external_dict.as_deref()
    }

    /// Restores a [`TokenizerModel`] from a loaded [`Checkpoint`] (canonical bundle or `.pt`).
    pub fn from_checkpoint(
        checkpoint: &Checkpoint,
        charlm_forward: Option<Arc<CharLm>>,
        device: ComputeDevice,
    ) -> Result<Self> {
        let vocab_val = checkpoint.metadata.extras.get("vocab").ok_or_else(|| {
            StanzaError::model("tokenize", "checkpoint metadata missing 'vocab' entry")
        })?;
        let vocab = TokenVocab::from_checkpoint_value(vocab_val)?;
        let charlm_dim = charlm_forward.as_ref().map_or(0, |c| c.hidden_dim());
        let config =
            TokenizerConfig::from_checkpoint_map(&checkpoint.metadata.config, &vocab, charlm_dim)?;
        let mut rng = DeterministicRng::from_u64(0);
        let mut model = Self::new_with_charlm(config, vocab, charlm_forward, device, &mut rng)?;

        // Load saved tensors, tolerating unsaved charmodel keys if present.
        let mut load_ckpt =
            Checkpoint::new(checkpoint.format).with_metadata(checkpoint.metadata.clone());
        for (k, v) in &checkpoint.tensors {
            if !k.starts_with("charmodel.") {
                load_ckpt.insert_tensor(k.clone(), v.clone());
            }
        }
        load_ckpt.load_into_store(&model.store, true)?;

        if let Some(CheckpointValue::List(items)) = checkpoint.metadata.extras.get("lexicon") {
            let mut words = Vec::with_capacity(items.len());
            for item in items {
                if let CheckpointValue::String(s) = item {
                    words.push(s.clone());
                }
            }
            if !words.is_empty() {
                model = model.with_lexicon(words);
            }
        }
        if let Some(CheckpointValue::Bytes(raw)) = checkpoint.metadata.extras.get("external_dict") {
            model = model.with_external_dict(raw.clone());
        }
        Ok(model)
    }

    /// Loads a [`TokenizerModel`] from disk (`.safetensors`, bundle directory, ZIP `.pt`, or legacy `.pt`).
    pub fn load(
        path: impl AsRef<Path>,
        charlm_forward: Option<Arc<CharLm>>,
        device: ComputeDevice,
    ) -> Result<Self> {
        let ckpt = load_model_bundle(path, &device, &CheckpointLoadOptions::new())?;
        Self::from_checkpoint(&ckpt, charlm_forward, device)
    }

    /// Exports this model to a [`Checkpoint`] ready for canonical bundle persistence.
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut metadata = CheckpointMetadata::new().with_model_kind("tokenize");
        metadata.config = self.config.to_checkpoint_map();
        metadata
            .extras
            .insert("vocab".to_string(), self.vocab.to_checkpoint_value());
        if let Some(lex) = &self.lexicon {
            metadata.extras.insert(
                "lexicon".to_string(),
                CheckpointValue::List(lex.iter().cloned().map(CheckpointValue::String).collect()),
            );
        }
        if let Some(ext) = &self.external_dict {
            metadata.extras.insert(
                "external_dict".to_string(),
                CheckpointValue::Bytes(ext.clone()),
            );
        }
        let mut checkpoint =
            Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(metadata);
        for (name, tensor) in self.store.export_tensors()? {
            checkpoint.insert_tensor(name, tensor);
        }
        Ok(checkpoint)
    }

    /// Persists this model to a canonical `safetensors` bundle directory.
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Runs the forward pass returning `[B, T, num_classes]` log-probabilities.
    ///
    /// Expects `char_ids` (`[B, T]` integer tensor), `feats` (`[B, T, feat_dim]` float tensor),
    /// and positive per-sequence `lengths` (`len == B`). Unsorted batches are handled internally
    /// so callers may pass arbitrary length orders.
    pub fn forward(
        &self,
        char_ids: &Tensor,
        feats: &Tensor,
        lengths: &[usize],
        raw_paragraphs: Option<&[Vec<char>]>,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dims = char_ids.dims();
        if dims.len() != 2 {
            return Err(StanzaError::model(
                "tokenize",
                format!("char_ids must be 2D [B, T], got {}", char_ids.shape()),
            ));
        }
        let (batch, seq_len) = (dims[0], dims[1]);
        if lengths.len() != batch || batch == 0 || seq_len == 0 {
            return Err(StanzaError::model(
                "tokenize",
                format!(
                    "invalid batch/lengths: batch={batch}, seq_len={seq_len}, lengths={}",
                    lengths.len()
                ),
            ));
        }
        let f_dims = feats.dims();
        if f_dims != [batch, seq_len, self.config.feat_dim] {
            return Err(StanzaError::model(
                "tokenize",
                format!(
                    "feats shape mismatch: expected [{batch}, {seq_len}, {}], got {}",
                    self.config.feat_dim,
                    feats.shape()
                ),
            ));
        }

        let is_sorted_desc = lengths.windows(2).all(|w| w[0] >= w[1]);
        let (work_ids, work_feats, work_lengths, orig_idx, work_raw) = if is_sorted_desc {
            (
                char_ids.clone(),
                feats.clone(),
                lengths.to_vec(),
                None,
                raw_paragraphs.map(|r| r.to_vec()),
            )
        } else {
            let (sorted_lens, orig) = sort_by_length_desc(lengths.to_vec(), |&l| l);
            let idx_tensor = usize_slice_to_u32_tensor(&orig, [batch], self.device())?;
            let s_ids = char_ids.index_select(&idx_tensor, 0)?;
            let s_feats = feats.index_select(&idx_tensor, 0)?;
            let s_raw = raw_paragraphs.map(|raw| orig.iter().map(|&i| raw[i].clone()).collect());
            (s_ids, s_feats, sorted_lens, Some(orig), s_raw)
        };

        let mut local_rng;
        let rng_slot: Option<&mut DeterministicRng> = match rng {
            Some(r) => Some(r),
            None if mode.is_train() => {
                local_rng = DeterministicRng::from_u64(0);
                Some(&mut local_rng)
            }
            None => None,
        };
        let mut rng_opt = rng_slot;

        let mut emb = self.embeddings.forward(&work_ids, mode)?; // [B, T, emb_dim]
        if let (Some(clm), Some(raw_list)) = (&self.charlm_forward, &work_raw) {
            let char_reps = self.build_charlm_features(clm, raw_list, seq_len)?;
            emb = Tensor::cat(&[&emb, &char_reps], 2)?;
        }

        emb = self.dropout.forward(&emb, mode, rng_opt.as_deref_mut())?;
        let feats_drop = self
            .dropout_feat
            .forward(&work_feats, mode, rng_opt.as_deref_mut())?;
        let combined = Tensor::cat(&[&emb, &feats_drop], 2)?; // [B, T, input_dim]

        let conv_input = if !self.conv_res.is_empty() {
            Some(combined.transpose(1, 2)?.contiguous()?)
        } else {
            None
        };

        let packed = pack_padded_sequence(&combined, &work_lengths, true, true)?;
        let (packed_out, _) =
            self.rnn
                .forward_packed(&packed, None, mode, rng_opt.as_deref_mut())?;
        let (mut inp, _) = pad_packed_sequence(&packed_out, true, 0.0, Some(seq_len))?;

        if let Some(c_in) = conv_input {
            if !self.config.hier_conv_res {
                for conv in &self.conv_res {
                    let mut c_out = conv.forward(&c_in, mode)?;
                    if c_out.dims()[2] > seq_len {
                        c_out = c_out.narrow(2, 0, seq_len)?;
                    }
                    let c_t = c_out.transpose(1, 2)?.contiguous()?;
                    inp = inp.add(&c_t)?;
                }
            } else {
                let mut parts = Vec::with_capacity(self.conv_res.len());
                for conv in &self.conv_res {
                    let mut c_out = conv.forward(&c_in, mode)?;
                    if c_out.dims()[2] > seq_len {
                        c_out = c_out.narrow(2, 0, seq_len)?;
                    }
                    parts.push(c_out);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                let mut hid = Tensor::cat(&refs, 1)?.relu()?;
                hid = self.dropout.forward(&hid, mode, rng_opt.as_deref_mut())?;
                let c2 = self.conv_res2.as_ref().ok_or_else(|| {
                    StanzaError::model("tokenize", "hier_conv_res enabled without conv_res2 layer")
                })?;
                let c2_out = c2.forward(&hid, mode)?.transpose(1, 2)?.contiguous()?;
                inp = inp.add(&c2_out)?;
            }
        }

        inp = self.dropout.forward(&inp, mode, rng_opt.as_deref_mut())?;

        let mut tok0 = self.tok_clf.forward(&inp, mode)?;
        let mut sent0 = self.sent_clf.forward(&inp, mode)?;
        let mut mwt0 = match &self.mwt_clf {
            Some(clf) => Some(clf.forward(&inp, mode)?),
            None => None,
        };

        if self.config.hierarchical {
            let mut inp2 = inp;
            if self.config.hier_invtemp > 0.0 {
                let scaled = tok0.affine(-self.config.hier_invtemp, 0.0)?;
                let sig = scaled.sigmoid()?;
                let noisy = self.toknoise.forward(&sig, mode, rng_opt.as_deref_mut())?;
                let gate = noisy.affine(-1.0, 1.0)?; // 1 - toknoise(sigmoid(-tok0 * invtemp))
                inp2 = inp2.broadcast_mul(&gate)?;
            }
            let r2 = self.rnn2.as_ref().ok_or_else(|| {
                StanzaError::model("tokenize", "hierarchical enabled without rnn2 layer")
            })?;
            let packed2 = pack_padded_sequence(&inp2, &work_lengths, true, true)?;
            let (packed_out2, _) =
                r2.forward_packed(&packed2, None, mode, rng_opt.as_deref_mut())?;
            let (mut inp2_out, _) = pad_packed_sequence(&packed_out2, true, 0.0, Some(seq_len))?;
            inp2_out = self.dropout.forward(&inp2_out, mode, rng_opt)?;

            let t2 = self.tok_clf2.as_ref().ok_or_else(|| {
                StanzaError::model("tokenize", "hierarchical enabled without tok_clf2")
            })?;
            let s2 = self.sent_clf2.as_ref().ok_or_else(|| {
                StanzaError::model("tokenize", "hierarchical enabled without sent_clf2")
            })?;
            tok0 = tok0.add(&t2.forward(&inp2_out, mode)?)?;
            sent0 = sent0.add(&s2.forward(&inp2_out, mode)?)?;
            if let (Some(m_val), Some(m2)) = (&mut mwt0, &self.mwt_clf2) {
                *m_val = m_val.add(&m2.forward(&inp2_out, mode)?)?;
            }
        }

        let nontok = log_sigmoid(&tok0.neg()?)?;
        let tok = log_sigmoid(&tok0)?;
        let nonsent = log_sigmoid(&sent0.neg()?)?;
        let sent = log_sigmoid(&sent0)?;

        let pred = if let Some(mwt_logit) = mwt0 {
            let nonmwt = log_sigmoid(&mwt_logit.neg()?)?;
            let mwt = log_sigmoid(&mwt_logit)?;
            let c1 = tok.add(&nonsent)?.add(&nonmwt)?;
            let c2 = tok.add(&sent)?.add(&nonmwt)?;
            let c3 = tok.add(&nonsent)?.add(&mwt)?;
            let c4 = tok.add(&sent)?.add(&mwt)?;
            Tensor::cat(&[&nontok, &c1, &c2, &c3, &c4], 2)?
        } else {
            let c1 = tok.add(&nonsent)?;
            let c2 = tok.add(&sent)?;
            Tensor::cat(&[&nontok, &c1, &c2], 2)?
        };

        if let Some(orig) = orig_idx {
            let mut inv = vec![0usize; batch];
            for (sorted_pos, &orig_pos) in orig.iter().enumerate() {
                inv[orig_pos] = sorted_pos;
            }
            let inv_tensor = usize_slice_to_u32_tensor(&inv, [batch], self.device())?;
            pred.index_select(&inv_tensor, 0)
        } else {
            Ok(pred)
        }
    }

    fn build_charlm_features(
        &self,
        clm: &CharLm,
        raw_paragraphs: &[Vec<char>],
        seq_len: usize,
    ) -> Result<Tensor> {
        let h_dim = clm.hidden_dim();
        let mut rows = Vec::with_capacity(raw_paragraphs.len());
        for para in raw_paragraphs {
            let words: Vec<String> = para.iter().map(|c| c.to_string()).collect();
            let reps = clm.build_char_representation(&[words], ExecutionMode::Eval, None)?;
            let sent_rep = &reps[0]; // [L, H]
            let l = sent_rep.dims()[0];
            if l == seq_len {
                rows.push(sent_rep.clone());
            } else if l < seq_len {
                let pad = Tensor::zeros([seq_len - l, h_dim], sent_rep.dtype(), self.device())?;
                rows.push(Tensor::cat(&[sent_rep, &pad], 0)?);
            } else {
                rows.push(sent_rep.narrow(0, 0, seq_len)?);
            }
        }
        let refs: Vec<&Tensor> = rows.iter().collect();
        Tensor::stack(&refs, 0)
    }

    /// Computes training cross-entropy loss (`ignore_index = -1`) in [`ExecutionMode::Train`].
    ///
    /// Returns a differentiable scalar loss suitable for [`Tensor::backward`].
    pub fn forward_loss(
        &self,
        char_ids: &Tensor,
        feats: &Tensor,
        lengths: &[usize],
        labels: &[i64],
        raw_paragraphs: Option<&[Vec<char>]>,
        rng: &mut DeterministicRng,
    ) -> Result<Tensor> {
        let log_probs = self.forward(
            char_ids,
            feats,
            lengths,
            raw_paragraphs,
            ExecutionMode::Train,
            Some(rng),
        )?;
        let dims = log_probs.dims();
        let flat = log_probs.reshape([dims[0] * dims[1], dims[2]])?;
        // log_probs are already valid log-probabilities; NLLLoss == CrossEntropyLoss.
        nll_loss_with_ignore(&flat, labels, -1)
    }

    /// Predicts per-character boundary classes (`0..=4` or `0..=2`) for a slice of preprocessed
    /// paragraphs using length-sorted batching, sliding-window decoding for paragraphs longer
    /// than `max_seqlen`, paragraph-final sentence-break clamping, and optional email/URL protection.
    pub fn predict_paragraphs(
        &self,
        paragraphs: &[Vec<char>],
        max_seqlen: usize,
        batch_size: usize,
        use_regex_tokens: bool,
    ) -> Result<Vec<Vec<u8>>> {
        if paragraphs.is_empty() {
            return Ok(Vec::new());
        }
        if batch_size == 0 || max_seqlen == 0 {
            return Err(StanzaError::model(
                "tokenize",
                "predict_paragraphs requires positive batch_size and max_seqlen",
            ));
        }

        let mut encoded = Vec::with_capacity(paragraphs.len());
        for para in paragraphs {
            if para.is_empty() {
                encoded.push((Vec::new(), Vec::new(), Vec::new()));
                continue;
            }
            let ids: Vec<usize> = para.iter().map(|&c| self.vocab.char2id(c)).collect();
            let feats = extract_paragraph_features(
                para,
                &self.config.feat_funcs,
                self.lexicon_dict.as_ref(),
                self.config.num_dict_feat,
            )?;
            encoded.push((ids, feats, para.clone()));
        }

        let (sorted, orig_idx) = sort_by_length_desc(encoded, |(ids, _, _)| ids.len());
        let mut sorted_preds = Vec::with_capacity(sorted.len());

        for chunk in sorted.chunks(batch_size) {
            let chunk_preds = self.predict_sorted_chunk(chunk, max_seqlen, use_regex_tokens)?;
            sorted_preds.extend(chunk_preds);
        }

        unsort_vec(sorted_preds, &orig_idx)
    }

    fn predict_sorted_chunk(
        &self,
        chunk: &[EncodedParagraph],
        max_seqlen: usize,
        use_regex_tokens: bool,
    ) -> Result<Vec<Vec<u8>>> {
        let non_empty: Vec<usize> = chunk
            .iter()
            .enumerate()
            .filter(|(_, (ids, _, _))| !ids.is_empty())
            .map(|(i, _)| i)
            .collect();
        let mut results = vec![Vec::new(); chunk.len()];
        if non_empty.is_empty() {
            return Ok(results);
        }

        let active_count = non_empty.len();
        let para_lens: Vec<usize> = non_empty.iter().map(|&i| chunk[i].0.len()).collect();
        let mut offsets = vec![0usize; active_count];
        let mut collected: Vec<Vec<u8>> =
            para_lens.iter().map(|&l| Vec::with_capacity(l)).collect();

        loop {
            let mut active_rows = Vec::new();
            let mut window_lens = Vec::new();
            for (local_i, &chunk_i) in non_empty.iter().enumerate() {
                let rem = para_lens[local_i] - offsets[local_i];
                if rem > 0 {
                    active_rows.push((local_i, chunk_i));
                    window_lens.push(rem.min(max_seqlen));
                }
            }
            if active_rows.is_empty() {
                break;
            }

            // Re-sort active window rows descending by remaining window length for packed LSTM.
            let mut row_order: Vec<usize> = (0..active_rows.len()).collect();
            row_order.sort_by(|&a, &b| window_lens[b].cmp(&window_lens[a]).then_with(|| a.cmp(&b)));

            let max_win = window_lens[row_order[0]];
            let sub_batch = row_order.len();
            let mut id_flat = vec![TOKEN_PAD_ID as u32; sub_batch * max_win];
            let mut feat_flat = vec![0.0f32; sub_batch * max_win * self.config.feat_dim];
            let mut sub_lens = Vec::with_capacity(sub_batch);
            let mut raw_slice: Vec<Vec<char>> = Vec::with_capacity(sub_batch);

            for (row_pos, &ord_i) in row_order.iter().enumerate() {
                let (local_i, chunk_i) = active_rows[ord_i];
                let start = offsets[local_i];
                let wlen = window_lens[ord_i];
                sub_lens.push(wlen);
                let (ids, feats, chars) = &chunk[chunk_i];
                for t in 0..wlen {
                    id_flat[row_pos * max_win + t] = ids[start + t] as u32;
                    let dst_base = (row_pos * max_win + t) * self.config.feat_dim;
                    feat_flat[dst_base..dst_base + self.config.feat_dim]
                        .copy_from_slice(&feats[start + t]);
                }
                raw_slice.push(chars[start..start + wlen].to_vec());
            }

            let id_tensor = Tensor::from_slice_u32(&id_flat, [sub_batch, max_win], self.device())?;
            let feat_tensor = Tensor::from_slice_f32(
                &feat_flat,
                [sub_batch, max_win, self.config.feat_dim],
                self.device(),
            )?;
            let raw_opt = if self.charlm_forward.is_some() {
                Some(raw_slice.as_slice())
            } else {
                None
            };
            let log_probs = self.forward(
                &id_tensor,
                &feat_tensor,
                &sub_lens,
                raw_opt,
                ExecutionMode::Eval,
                None,
            )?;
            let argmax = log_probs.argmax(2)?.to_vec_u32()?;

            for (row_pos, &ord_i) in row_order.iter().enumerate() {
                let (local_i, _) = active_rows[ord_i];
                let wlen = window_lens[ord_i];
                let row_preds: Vec<u8> = (0..wlen)
                    .map(|t| argmax[row_pos * max_win + t] as u8)
                    .collect();

                let at_end = offsets[local_i] + wlen >= para_lens[local_i];
                let advance = if at_end {
                    wlen
                } else {
                    match row_preds
                        .iter()
                        .rposition(|&p| p == LABEL_SENT_END || p == LABEL_MWT_SENT_END)
                    {
                        Some(last_sb) => last_sb + 1,
                        None => wlen,
                    }
                };
                collected[local_i].extend_from_slice(&row_preds[..advance]);
                offsets[local_i] += advance;
            }
        }

        for (local_i, &chunk_i) in non_empty.iter().enumerate() {
            let mut pred = std::mem::take(&mut collected[local_i]);
            if let Some(last) = pred.last_mut() {
                if *last < LABEL_SENT_END {
                    *last = LABEL_SENT_END;
                } else if *last > LABEL_SENT_END {
                    *last = LABEL_MWT_SENT_END;
                }
            }
            if use_regex_tokens {
                apply_email_url_protection(&chunk[chunk_i].2, &mut pred);
            }
            results[chunk_i] = pred;
        }
        Ok(results)
    }
}
