//! Character-level neural tokenizer and sentence splitter trainer (`TokenizerTrainer`).
//!
//! Aligns with `stanza/models/tokenization/{data,trainer,utils}.py`:
//! - Extracts paragraph character streams and 3/5-class labels (`0..=4` with MWT, `0..=2` without;
//!   auto-detects `use_mwt` when `None`) from gold CoNLL-U `Document`s.
//! - Builds deterministic 2-prefix `TokenVocab` and optional 95th-percentile `LexiconDict`.
//! - Reuses layer-6 `stanza_resf_models::tokenize::features` directly during batching.
//! - Applies deterministic training augmentations (`unit_dropout`, `last_char_drop_prob`,
//!   `sent_drop_prob`) driven by the per-step `DeterministicRng`.
//! - Evaluates validation documents through `TokenizeProcessor` + CoNLL-18 (`Tokens`, `Sentences`,
//!   `Words`) weighted harmonic mean (`[1.0, 1.0, 0.01]`) and saves `best/` bundles directly
//!   loadable by `TokenizeProcessor`.

// DD:DQ-220 — Implements TokenizerTrainer reusing layer-6 tokenize features, CoNLL-18 harmonic mean validation, and bundle export.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::Document;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_models::common::{TOKEN_PAD_ID, TOKEN_UNK_ID, TokenVocab};
use stanza_resf_models::tokenize::features::{
    DEFAULT_FEAT_FUNCS, LexiconDict, extract_paragraph_features, is_stanza_whitespace,
};
use stanza_resf_models::tokenize::{
    LABEL_CONTINUATION, LABEL_MWT_END, LABEL_MWT_SENT_END, LABEL_SENT_END, LABEL_WORD_END,
    TokenizeProcessor, TokenizerConfig, TokenizerModel,
};
use stanza_resf_nn::charlm::CharLm;
use stanza_resf_nn::device::ComputeDevice;
use stanza_resf_nn::optim::GradClip;
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode, Tensor};
use stanza_resf_nn::weights::Checkpoint;
use stanza_resf_pipeline::Processor;

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::{Conll18EvalOptions, evaluate_documents_with_options};
use crate::prep::{AnnotationStripTarget, strip_annotations};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lr_scheduler, build_optimizer, build_training_engine,
    harmonic_mean, resolve_compute_device,
};

const DEFAULT_TOK_EMB_DIM: usize = 32;
const DEFAULT_TOK_HIDDEN_DIM: usize = 64;
const DEFAULT_TOK_RNN_LAYERS: usize = 1;
const DEFAULT_TOK_DROPOUT: f64 = 0.33;
const DEFAULT_TOK_FEAT_DROPOUT: f64 = 0.05;
const DEFAULT_TOK_NOISE: f64 = 0.02;
const DEFAULT_TOK_MAX_SEQLEN: usize = 300;
const DEFAULT_TOK_BATCH_SIZE: usize = 32;
const DEFAULT_TOK_LR: f64 = 2e-3;
const DEFAULT_TOK_WEIGHT_DECAY: f64 = 0.0;
const DEFAULT_TOK_GRAD_CLIP: f64 = 5.0;
const TOK_SCORE_WEIGHTS: [f64; 3] = [1.0, 1.0, 0.01];
const IGNORE_LABEL: i64 = -1;

/// Configuration for [`TokenizerTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenizerTrainerConfig {
    /// Language code (e.g., `"en"`, `"fr"`).
    pub lang: String,
    /// Optional treebank shorthand (e.g., `"en_ewt"`).
    pub shorthand: String,
    /// Character embedding dimension (upstream default `32`).
    pub emb_dim: usize,
    /// BiLSTM hidden dimension per direction (upstream default `64`).
    pub hidden_dim: usize,
    /// Number of stacked BiLSTM layers (upstream default `1`).
    pub rnn_layers: usize,
    /// Enabled character feature functions.
    pub feat_funcs: Vec<String>,
    /// Main dropout probability in `[0.0, 1.0)` (upstream default `0.33`).
    pub dropout: f64,
    /// Feature dropout probability in `[0.0, 1.0)` (upstream default `0.05`).
    pub feat_dropout: f64,
    /// Hierarchical gating noise dropout in `[0.0, 1.0)` (upstream default `0.02`).
    pub tok_noise: f64,
    /// Whether the second-stage hierarchical BiLSTM is enabled (upstream default `true`).
    pub hierarchical: bool,
    /// Inverse temperature for hierarchical gating (upstream default `0.5`).
    pub hier_invtemp: f64,
    /// Optional residual Conv1d kernel sizes (e.g., `Some(vec![1, 5])`).
    pub conv_res: Option<Vec<usize>>,
    /// Whether residual convolutions combine hierarchically via ReLU + 1x1 `conv_res2`.
    pub hier_conv_res: bool,
    /// Optional explicit MWT 5-class mode; when `None`, auto-detected from training corpus MWTs.
    pub use_mwt: Option<bool>,
    /// Whether to build a 95th-percentile lexicon dictionary for dictionary features.
    pub use_dictionary: bool,
    /// Optional explicit dictionary window half-width overriding the 95th-percentile auto length.
    pub num_dict_feat: Option<usize>,
    /// Whether newline characters inside paragraphs are dropped.
    pub skip_newline: bool,
    /// Maximum character window length for training chunks and inference windows.
    pub max_seqlen: usize,
    /// Batch size for training batches.
    pub batch_size: usize,
    /// Minimum character count to retain in [`TokenVocab`] (default `1`).
    pub vocab_cutoff: usize,
    /// Deterministic character-to-UNK replacement probability during training (default `0.0`).
    pub unit_dropout: f64,
    /// Deterministic probability of dropping the final character of a training sample (default `0.0`).
    pub last_char_drop_prob: f64,
    /// Deterministic probability of truncating the leading sentence of a multi-sentence sample (default `0.0`).
    pub sent_drop_prob: f64,
    /// Whether email/URL regex protection is enabled during inference/evaluation.
    pub use_regex_tokens: bool,
    /// Optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Learning-rate schedule configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Common training loop configuration (defaults to maximizing CoNLL-18 harmonic-mean `"score"`).
    pub training: TrainingConfig,
    /// Snapshot retention strategy under `checkpoints/`.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Compute device specifier (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for TokenizerTrainerConfig {
    fn default() -> Self {
        Self::new("en")
    }
}

impl TokenizerTrainerConfig {
    /// Creates a [`TokenizerTrainerConfig`] with Stanza defaults for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        let feat_funcs: Vec<String> = DEFAULT_FEAT_FUNCS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let training = TrainingConfig::default()
            .with_monitor("score", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_TOK_GRAD_CLIP)));
        Self {
            lang: lang.into(),
            shorthand: String::new(),
            emb_dim: DEFAULT_TOK_EMB_DIM,
            hidden_dim: DEFAULT_TOK_HIDDEN_DIM,
            rnn_layers: DEFAULT_TOK_RNN_LAYERS,
            feat_funcs,
            dropout: DEFAULT_TOK_DROPOUT,
            feat_dropout: DEFAULT_TOK_FEAT_DROPOUT,
            tok_noise: DEFAULT_TOK_NOISE,
            hierarchical: true,
            hier_invtemp: 0.5,
            conv_res: None,
            hier_conv_res: false,
            use_mwt: None,
            use_dictionary: false,
            num_dict_feat: None,
            skip_newline: false,
            max_seqlen: DEFAULT_TOK_MAX_SEQLEN,
            batch_size: DEFAULT_TOK_BATCH_SIZE,
            vocab_cutoff: 1,
            unit_dropout: 0.0,
            last_char_drop_prob: 0.0,
            sent_drop_prob: 0.0,
            use_regex_tokens: true,
            optimizer: OptimizerConfig::new("adam", DEFAULT_TOK_LR)
                .with_weight_decay(DEFAULT_TOK_WEIGHT_DECAY),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::default(),
            device: "cpu".to_string(),
        }
    }

    /// Sets treebank shorthand.
    pub fn with_shorthand(mut self, shorthand: impl Into<String>) -> Self {
        self.shorthand = shorthand.into();
        self
    }

    /// Sets embedding and BiLSTM hidden dimensions.
    pub const fn with_dims(mut self, emb_dim: usize, hidden_dim: usize) -> Self {
        self.emb_dim = emb_dim;
        self.hidden_dim = hidden_dim;
        self
    }

    /// Sets explicit MWT mode (`None` auto-detects from training corpus).
    pub const fn with_use_mwt(mut self, use_mwt: Option<bool>) -> Self {
        self.use_mwt = use_mwt;
        self
    }

    /// Enables or disables 95th-percentile lexicon dictionary features.
    pub const fn with_use_dictionary(mut self, use_dictionary: bool) -> Self {
        self.use_dictionary = use_dictionary;
        self
    }

    /// Sets hierarchical BiLSTM toggle.
    pub const fn with_hierarchical(mut self, hierarchical: bool) -> Self {
        self.hierarchical = hierarchical;
        self
    }

    /// Sets dropout probabilities (`dropout`, `feat_dropout`, `tok_noise`).
    pub const fn with_dropouts(mut self, dropout: f64, feat_dropout: f64, tok_noise: f64) -> Self {
        self.dropout = dropout;
        self.feat_dropout = feat_dropout;
        self.tok_noise = tok_noise;
        self
    }

    /// Sets deterministic training augmentation probabilities.
    pub const fn with_augmentations(
        mut self,
        unit_dropout: f64,
        last_char_drop_prob: f64,
        sent_drop_prob: f64,
    ) -> Self {
        self.unit_dropout = unit_dropout;
        self.last_char_drop_prob = last_char_drop_prob;
        self.sent_drop_prob = sent_drop_prob;
        self
    }

    /// Sets `max_seqlen` and `batch_size`.
    pub const fn with_seqlen_and_batch(mut self, max_seqlen: usize, batch_size: usize) -> Self {
        self.max_seqlen = max_seqlen;
        self.batch_size = batch_size;
        self
    }

    /// Sets optimizer configuration.
    pub fn with_optimizer(mut self, optimizer: OptimizerConfig) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Sets learning-rate schedule configuration.
    pub fn with_lr_schedule(mut self, lr_schedule: LrScheduleConfig) -> Self {
        self.training.step_scheduler_on_eval = lr_schedule.is_eval_driven();
        self.lr_schedule = lr_schedule;
        self
    }

    /// Sets common training loop configuration.
    pub fn with_training(mut self, training: TrainingConfig) -> Self {
        self.training = training;
        self
    }

    /// Sets checkpoint retention strategy.
    pub const fn with_checkpoint_strategy(mut self, strategy: CheckpointingStrategy) -> Self {
        self.checkpoint_strategy = strategy;
        self
    }

    /// Sets compute device specifier string.
    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = device.into();
        self
    }

    /// Validates all tokenizer training hyperparameters, returning `E510` on error.
    pub fn validate(&self) -> Result<()> {
        if self.emb_dim == 0 || self.hidden_dim == 0 || self.rnn_layers == 0 {
            return Err(StanzaError::training(
                "TokenizerTrainerConfig requires positive emb_dim, hidden_dim, and rnn_layers",
            ));
        }
        if self.max_seqlen == 0 || self.batch_size == 0 {
            return Err(StanzaError::training(
                "TokenizerTrainerConfig requires positive max_seqlen and batch_size",
            ));
        }
        for (name, p) in [
            ("dropout", self.dropout),
            ("feat_dropout", self.feat_dropout),
            ("tok_noise", self.tok_noise),
            ("unit_dropout", self.unit_dropout),
            ("last_char_drop_prob", self.last_char_drop_prob),
            ("sent_drop_prob", self.sent_drop_prob),
        ] {
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(StanzaError::training(format!(
                    "TokenizerTrainerConfig::{name} must be in [0.0, 1.0), got {p}"
                )));
            }
        }
        if let Some(kernels) = &self.conv_res
            && (kernels.is_empty() || kernels.contains(&0))
        {
            return Err(StanzaError::training(
                "TokenizerTrainerConfig::conv_res must contain positive kernel sizes",
            ));
        }
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// Single labeled paragraph window sample extracted from a gold CoNLL-U document.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TokenizerSample {
    /// Raw preprocessed paragraph characters (`' '` normalized).
    pub chars: Vec<char>,
    /// Per-character boundary labels (`0..=4` when `use_mwt`, `0..=2` otherwise).
    pub labels: Vec<u8>,
}

/// Dataset of labeled [`TokenizerSample`] windows extracted from gold CoNLL-U [`Document`]s.
#[derive(Debug, Clone)]
pub struct TokenizerDataset {
    samples: Vec<TokenizerSample>,
    has_mwt: bool,
}

impl TokenizerDataset {
    /// Extracts paragraph character sequences and 3/5-class labels from a gold [`Document`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Dataset`] (`E511`) if `doc` has zero sentences or yields zero
    /// labeled characters.
    pub fn from_document(
        doc: &Document,
        use_mwt: bool,
        skip_newline: bool,
        max_seqlen: usize,
    ) -> Result<Self> {
        // DD:DQ-220 — Extracts gold paragraph character streams and 3/5-class boundary labels aligned with TokenizeProcessor.
        if max_seqlen == 0 {
            return Err(StanzaError::dataset(
                "TokenizerDataset requires max_seqlen >= 1",
            ));
        }
        if doc.sentences().is_empty() {
            return Err(StanzaError::dataset(
                "TokenizerDataset cannot be constructed from an empty document",
            ));
        }

        let mut samples: Vec<TokenizerSample> = Vec::new();
        let mut has_mwt = false;

        let mut para_chars: Vec<char> = Vec::new();
        let mut para_labels: Vec<u8> = Vec::new();

        for (sent_idx, sent) in doc.sentences().iter().enumerate() {
            let starts_new_par = sent.comments().iter().any(|c| {
                let t = c.trim();
                t == "# newpar" || t.starts_with("# newpar ") || t.starts_with("# newpar=")
            });
            if sent_idx > 0 && starts_new_par && !para_chars.is_empty() {
                push_windowed_samples(&para_chars, &para_labels, max_seqlen, &mut samples);
                para_chars.clear();
                para_labels.clear();
            }

            if sent.tokens().is_empty() {
                continue;
            }

            if !para_chars.is_empty() && para_chars.last() != Some(&' ') {
                para_chars.push(' ');
                para_labels.push(LABEL_CONTINUATION);
            }

            let num_tokens = sent.tokens().len();
            for (tok_idx, tok) in sent.tokens().iter().enumerate() {
                if tok.is_mwt() {
                    has_mwt = true;
                }
                if let Some(sb) = tok.misc_get("SpacesBefore") {
                    push_normalized_spaces(sb, skip_newline, &mut para_chars, &mut para_labels);
                }

                let mut tok_chars: Vec<char> = Vec::new();
                for ch in tok.text().chars() {
                    if skip_newline && ch == '\n' {
                        continue;
                    }
                    let mapped = if is_stanza_whitespace(ch) { ' ' } else { ch };
                    if mapped == ' ' && tok_chars.last() == Some(&' ') {
                        continue;
                    }
                    tok_chars.push(mapped);
                }

                if tok_chars.is_empty() {
                    continue;
                }

                let is_sent_end = tok_idx + 1 == num_tokens;
                let end_label = if use_mwt && tok.is_mwt() {
                    if is_sent_end {
                        LABEL_MWT_SENT_END
                    } else {
                        LABEL_MWT_END
                    }
                } else if is_sent_end {
                    LABEL_SENT_END
                } else {
                    LABEL_WORD_END
                };

                let last_idx = tok_chars.len() - 1;
                for (ci, &ch) in tok_chars.iter().enumerate() {
                    if ch == ' ' && para_chars.last() == Some(&' ') {
                        continue;
                    }
                    para_chars.push(ch);
                    if ci == last_idx {
                        para_labels.push(end_label);
                    } else {
                        para_labels.push(LABEL_CONTINUATION);
                    }
                }

                if let Some(sa) = tok.misc_get("SpacesAfter") {
                    push_normalized_spaces(sa, skip_newline, &mut para_chars, &mut para_labels);
                } else if tok.misc_get("SpaceAfter") != Some("No")
                    && tok_idx + 1 < num_tokens
                    && para_chars.last() != Some(&' ')
                {
                    para_chars.push(' ');
                    para_labels.push(LABEL_CONTINUATION);
                }
            }
        }

        if !para_chars.is_empty() {
            push_windowed_samples(&para_chars, &para_labels, max_seqlen, &mut samples);
        }

        let total_non_zero: usize = samples
            .iter()
            .flat_map(|s| s.labels.iter())
            .filter(|&&l| l != LABEL_CONTINUATION)
            .count();
        if samples.is_empty() || total_non_zero == 0 {
            return Err(StanzaError::dataset(
                "TokenizerDataset extracted zero labeled tokens from document",
            ));
        }

        Ok(Self { samples, has_mwt })
    }

    /// Returns `true` if any MWT token was observed in the source document.
    pub const fn has_mwt(&self) -> bool {
        self.has_mwt
    }
}

impl Dataset<TokenizerSample> for TokenizerDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<TokenizerSample> {
        self.samples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "TokenizerDataset index {index} out of bounds for length {}",
                self.samples.len()
            ))
        })
    }
}

/// Builds a deterministic 2-prefix [`TokenVocab`] from a gold [`Document`].
pub fn build_tokenizer_vocab(
    doc: &Document,
    lang: &str,
    skip_newline: bool,
    cutoff: usize,
) -> Result<TokenVocab> {
    let normalizer = TokenVocab::from_units(Vec::<String>::new(), lang);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for sent in doc.sentences() {
        for tok in sent.tokens() {
            for ch in tok.text().chars() {
                if skip_newline && ch == '\n' {
                    continue;
                }
                let mapped = if is_stanza_whitespace(ch) { ' ' } else { ch };
                let norm = normalizer.normalize_token(&mapped.to_string());
                *counts.entry(norm).or_insert(0) += 1;
            }
        }
    }
    if counts.is_empty() {
        return Err(StanzaError::dataset(
            "cannot build TokenVocab from document containing zero token characters",
        ));
    }
    let min_cnt = cutoff.max(1);
    counts.entry(" ".to_string()).or_insert(min_cnt);

    let mut ranked: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(u, cnt)| *cnt >= min_cnt || u == " ")
        .collect();
    ranked.sort_by(|a, b| Reverse(a.1).cmp(&Reverse(b.1)).then_with(|| a.0.cmp(&b.0)));

    let units: Vec<String> = ranked.into_iter().map(|(u, _)| u).collect();
    Ok(TokenVocab::from_units(units, lang))
}

/// Extracts a deterministic lowercase lexicon and 95th-percentile word-length window width
/// from a gold [`Document`].
pub fn build_tokenizer_lexicon(doc: &Document) -> (Vec<String>, usize) {
    let mut unique: BTreeSet<String> = BTreeSet::new();
    let mut lengths: Vec<usize> = Vec::new();
    for sent in doc.sentences() {
        for tok in sent.tokens() {
            let lower = tok.text().to_lowercase();
            let char_len = lower.chars().count();
            if char_len > 1 && unique.insert(lower) {
                lengths.push(char_len);
            }
        }
    }
    if lengths.is_empty() {
        return (Vec::new(), 0);
    }
    lengths.sort_unstable();
    let p95_idx = ((lengths.len() - 1) as f64 * 0.95).floor() as usize;
    let max_len = lengths[p95_idx.min(lengths.len() - 1)].max(1);
    (unique.into_iter().collect(), max_len)
}

/// Collated batch for [`TokenizerModel`] training steps.
#[derive(Debug, Clone)]
pub struct TokenizerBatch {
    raw_paragraphs: Vec<Vec<char>>,
    labels: Vec<Vec<u8>>,
}

/// Collates [`TokenizerSample`] items into a [`TokenizerBatch`].
#[derive(Debug, Clone, Default)]
pub struct TokenizerBatcher;

impl TokenizerBatcher {
    /// Creates a new [`TokenizerBatcher`].
    pub const fn new() -> Self {
        Self
    }
}

impl Batcher<TokenizerSample, TokenizerBatch> for TokenizerBatcher {
    fn batch(
        &self,
        items: Vec<TokenizerSample>,
        _device: &ComputeDevice,
    ) -> Result<TokenizerBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset(
                "TokenizerBatcher received empty batch",
            ));
        }
        let mut raw_paragraphs = Vec::with_capacity(items.len());
        let mut labels = Vec::with_capacity(items.len());
        for s in items {
            raw_paragraphs.push(s.chars);
            labels.push(s.labels);
        }
        Ok(TokenizerBatch {
            raw_paragraphs,
            labels,
        })
    }
}

/// Strongly typed report produced by [`TokenizerTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenizerTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Resolved MWT 5-class flag used for the trained model.
    pub use_mwt: bool,
    /// Character vocabulary size (`TokenVocab::len()`).
    pub vocab_size: usize,
    /// Dictionary feature half-width (`0` when dictionary features are disabled).
    pub num_dict_feat: usize,
    /// Best validation CoNLL-18 weighted harmonic-mean score (`[Tokens, Sentences, Words]`).
    pub best_score: Option<f64>,
    /// Final/best validation `Tokens` F1 score, if validation ran.
    pub best_tokens_f1: Option<f64>,
    /// Final/best validation `Sentences` F1 score, if validation ran.
    pub best_sentences_f1: Option<f64>,
    /// Final/best validation `Words` F1 score, if validation ran.
    pub best_words_f1: Option<f64>,
    /// Path to persisted `best/` bundle immediately loadable by [`TokenizeProcessor`].
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableTokenizer {
    model: Arc<TokenizerModel>,
    lexicon_dict: Option<LexiconDict>,
    unit_dropout: f64,
    last_char_drop_prob: f64,
    sent_drop_prob: f64,
    dev_gold: Option<Document>,
    dev_stripped: Option<Document>,
}

struct EncodedTokenizerBatch {
    char_ids: Tensor,
    feats: Tensor,
    lengths: Vec<usize>,
    labels: Vec<i64>,
    raw_paras: Vec<Vec<char>>,
    total_chars: usize,
}

impl TrainableTokenizer {
    fn encode_batch_tensors(
        &self,
        batch: &TokenizerBatch,
        apply_augment: bool,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<EncodedTokenizerBatch> {
        let cfg = self.model.config();
        let vocab = self.model.vocab();
        let dev = self.model.device();

        let mut aug_chars: Vec<Vec<char>> = Vec::with_capacity(batch.raw_paragraphs.len());
        let mut aug_labels: Vec<Vec<u8>> = Vec::with_capacity(batch.labels.len());

        for (chars, labels) in batch.raw_paragraphs.iter().zip(batch.labels.iter()) {
            let mut c = chars.clone();
            let mut l = labels.clone();
            if apply_augment && let Some(r) = rng.as_deref_mut() {
                if self.sent_drop_prob > 0.0
                    && r.next_f64() < self.sent_drop_prob
                    && let Some(first_sent_end) = l
                        .iter()
                        .position(|&lab| lab == LABEL_SENT_END || lab == LABEL_MWT_SENT_END)
                {
                    let next_start = first_sent_end + 1;
                    if next_start < c.len() {
                        c = c[next_start..].to_vec();
                        l = l[next_start..].to_vec();
                    }
                }
                if self.last_char_drop_prob > 0.0
                    && c.len() > 1
                    && r.next_f64() < self.last_char_drop_prob
                {
                    c.pop();
                    l.pop();
                }
            }
            aug_chars.push(c);
            aug_labels.push(l);
        }

        let batch_n = aug_chars.len();
        let max_len = aug_chars.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let feat_dim = cfg.feat_dim;

        let mut char_ids_flat = vec![TOKEN_PAD_ID as u32; batch_n * max_len];
        let mut feats_flat = vec![0.0_f32; batch_n * max_len * feat_dim];
        let mut labels_flat = vec![IGNORE_LABEL; batch_n * max_len];
        let mut lengths = Vec::with_capacity(batch_n);
        let mut total_chars = 0usize;

        for (b, (chars, labels)) in aug_chars.iter().zip(aug_labels.iter()).enumerate() {
            let len = chars.len();
            lengths.push(len);
            total_chars = total_chars.saturating_add(len);

            let para_feats = extract_paragraph_features(
                chars,
                &cfg.feat_funcs,
                self.lexicon_dict.as_ref(),
                cfg.num_dict_feat,
            )?;

            for t in 0..len {
                let mut id = vocab.char2id(chars[t]);
                if apply_augment
                    && self.unit_dropout > 0.0
                    && let Some(r) = rng.as_deref_mut()
                    && r.next_f64() < self.unit_dropout
                {
                    id = TOKEN_UNK_ID;
                }
                char_ids_flat[b * max_len + t] = id as u32;
                labels_flat[b * max_len + t] = i64::from(labels[t]);

                let feat_dst = (b * max_len + t) * feat_dim;
                feats_flat[feat_dst..feat_dst + feat_dim].copy_from_slice(&para_feats[t]);
            }
        }

        let char_ids = Tensor::from_slice_u32(&char_ids_flat, [batch_n, max_len], dev)?;
        let feats = Tensor::from_slice_f32(&feats_flat, [batch_n, max_len, feat_dim], dev)?;
        Ok(EncodedTokenizerBatch {
            char_ids,
            feats,
            lengths,
            labels: labels_flat,
            raw_paras: aug_chars,
            total_chars,
        })
    }
}

impl TrainableModel for TrainableTokenizer {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "tokenize"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        self.model.to_checkpoint()
    }
}

impl TrainStep<TokenizerBatch> for TrainableTokenizer {
    fn train_step(
        &self,
        batch: &TokenizerBatch,
        _mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let encoded = self.encode_batch_tensors(batch, true, rng.as_deref_mut())?;
        let mut fallback_rng = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback_rng,
        };
        let loss = self.model.forward_loss(
            &encoded.char_ids,
            &encoded.feats,
            &encoded.lengths,
            &encoded.labels,
            Some(&encoded.raw_paras),
            step_rng,
        )?;
        Ok(TrainStepOutput::new(loss, encoded.total_chars))
    }
}

impl EvalStep<TokenizerBatch> for TrainableTokenizer {
    fn eval_step(&self, batch: &TokenizerBatch, mode: ExecutionMode) -> Result<EvalStepOutput> {
        let encoded = self.encode_batch_tensors(batch, false, None)?;
        let log_probs = self.model.forward(
            &encoded.char_ids,
            &encoded.feats,
            &encoded.lengths,
            Some(&encoded.raw_paras),
            mode,
            None,
        )?;
        let dims = log_probs.dims();
        let flat = log_probs.reshape([dims[0] * dims[1], dims[2]])?;
        let loss_tensor =
            crate::trainers::charlm::nll_loss_with_ignore(&flat, &encoded.labels, IGNORE_LABEL)?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, encoded.total_chars)?;

        if let (Some(gold_doc), Some(stripped_template)) = (&self.dev_gold, &self.dev_stripped) {
            let proc = TokenizeProcessor::new(Arc::clone(&self.model));
            let mut pred_doc = stripped_template.clone();
            proc.process(&mut pred_doc)?;
            let eval_opts = Conll18EvalOptions::new().with_multiple_roots_okay(true);
            let eval_report = evaluate_documents_with_options(gold_doc, &pred_doc, &eval_opts)?;
            let tok_f1 = eval_report.get("Tokens").map_or(0.0, |m| m.f1);
            let sent_f1 = eval_report.get("Sentences").map_or(0.0, |m| m.f1);
            let word_f1 = eval_report.get("Words").map_or(0.0, |m| m.f1);
            let score = harmonic_mean(&[tok_f1, sent_f1, word_f1], &TOK_SCORE_WEIGHTS)?;
            out = out
                .with_metric("score", score)
                .with_metric("tokens_f1", tok_f1)
                .with_metric("sentences_f1", sent_f1)
                .with_metric("words_f1", word_f1);
        }

        Ok(out)
    }
}

/// High-level neural tokenizer and sentence splitter trainer built on [`crate::engine::TrainingEngine`].
#[derive(Debug, Clone)]
pub struct TokenizerTrainer {
    config: TokenizerTrainerConfig,
    charlm_forward: Option<Arc<CharLm>>,
}

impl TokenizerTrainer {
    /// Creates a validated [`TokenizerTrainer`].
    pub fn new(config: TokenizerTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            charlm_forward: None,
        })
    }

    /// Attaches an optional frozen forward [`CharLm`] for character-level contextual features.
    pub fn with_charlm_forward(mut self, charlm: Arc<CharLm>) -> Self {
        self.charlm_forward = Some(charlm);
        self
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &TokenizerTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`TokenizerModel`] from `train_doc` and optional `dev_doc`.
    pub fn train(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(TokenizerModel, TokenizerTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, None, Vec::new())
    }

    /// Trains or losslessly resumes a [`TokenizerModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(TokenizerModel, TokenizerTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, resume_from, Vec::new())
    }

    /// Trains or resumes a [`TokenizerModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(TokenizerModel, TokenizerTrainingReport)> {
        // DD:DQ-220 — Builds vocab/lexicon/dataset, trains via TrainingEngine, evaluates with CoNLL-18 harmonic mean, and exports best/ bundle.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let detected_mwt = train_doc
            .sentences()
            .iter()
            .flat_map(|s| s.tokens().iter())
            .any(|t| t.is_mwt());
        let use_mwt = self.config.use_mwt.unwrap_or(detected_mwt);

        let vocab = build_tokenizer_vocab(
            train_doc,
            &self.config.lang,
            self.config.skip_newline,
            self.config.vocab_cutoff,
        )?;
        let train_ds = Arc::new(TokenizerDataset::from_document(
            train_doc,
            use_mwt,
            self.config.skip_newline,
            self.config.max_seqlen,
        )?);

        let (lexicon_opt, num_dict_feat) = if self.config.use_dictionary {
            let (lex, auto_width) = build_tokenizer_lexicon(train_doc);
            let width = self.config.num_dict_feat.unwrap_or(auto_width);
            if lex.is_empty() || width == 0 {
                (None, 0)
            } else {
                (Some(lex), width)
            }
        } else {
            (None, 0)
        };
        let lexicon_dict = lexicon_opt.as_ref().map(LexiconDict::from_lexicon);

        let mut model_cfg = TokenizerConfig::new(&self.config.lang, vocab.len());
        model_cfg.shorthand = self.config.shorthand.clone();
        model_cfg.emb_dim = self.config.emb_dim;
        model_cfg.hidden_dim = self.config.hidden_dim;
        model_cfg.rnn_layers = self.config.rnn_layers;
        model_cfg.feat_funcs = self.config.feat_funcs.clone();
        model_cfg.use_dictionary = lexicon_opt.is_some();
        model_cfg.num_dict_feat = num_dict_feat;
        model_cfg.feat_dim = model_cfg.feat_funcs.len()
            + if model_cfg.use_dictionary {
                num_dict_feat * 2
            } else {
                0
            };
        model_cfg.dropout = self.config.dropout;
        model_cfg.feat_dropout = self.config.feat_dropout;
        model_cfg.tok_noise = self.config.tok_noise;
        model_cfg.hierarchical = self.config.hierarchical;
        model_cfg.hier_invtemp = self.config.hier_invtemp;
        model_cfg.conv_res = self.config.conv_res.clone();
        model_cfg.hier_conv_res = self.config.hier_conv_res;
        model_cfg.use_mwt = use_mwt;
        model_cfg.skip_newline = self.config.skip_newline;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.max_seqlen = self.config.max_seqlen;
        model_cfg.use_regex_tokens = self.config.use_regex_tokens;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let mut model = TokenizerModel::new_with_charlm(
            model_cfg,
            vocab.clone(),
            self.charlm_forward.clone(),
            device.clone(),
            &mut init_rng,
        )?;
        if let Some(lex) = lexicon_opt {
            model = model.with_lexicon(lex);
        }

        let train_loader = DataLoader::new(
            train_ds,
            TokenizerBatcher::new(),
            DataLoaderConfig::new(self.config.batch_size)
                .with_shuffle(true)
                .with_seed(self.config.training.seed),
            device.clone(),
        )?;

        let (eval_loader_owned, dev_gold, dev_stripped) = match dev_doc {
            Some(dd) => {
                let dev_ds = Arc::new(TokenizerDataset::from_document(
                    dd,
                    use_mwt,
                    self.config.skip_newline,
                    self.config.max_seqlen,
                )?);
                let eval_bs = dev_ds.len().max(1);
                let loader = DataLoader::new(
                    dev_ds,
                    TokenizerBatcher::new(),
                    DataLoaderConfig::new(eval_bs).with_shuffle(false),
                    device.clone(),
                )?;
                let stripped = strip_annotations(dd, AnnotationStripTarget::Tokenize)?;
                (Some(loader), Some(dd.clone()), Some(stripped))
            }
            None => (None, None, None),
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<TokenizerBatch>> = eval_loader_owned
            .as_ref()
            .map(|l| l as &dyn EpochDataLoader<TokenizerBatch>);

        let trainable = TrainableTokenizer {
            model: Arc::new(model),
            lexicon_dict,
            unit_dropout: self.config.unit_dropout,
            last_char_drop_prob: self.config.last_char_drop_prob,
            sent_drop_prob: self.config.sent_drop_prob,
            dev_gold,
            dev_stripped,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;

        let mut train_cfg = self.config.training.clone();
        train_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if eval_loader_owned.is_none() && train_cfg.monitor_metric == "score" {
            train_cfg.monitor_metric = "train_loss".to_string();
            train_cfg.monitor_direction = MetricDirection::Minimize;
        }
        let mut engine = build_training_engine(
            train_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;

        let report = engine.fit_or_resume(
            &trainable,
            optimizer.as_mut(),
            Some(scheduler.as_mut()),
            &train_loader,
            eval_loader_ref,
            resume_from,
        )?;

        let best_bundle_dir = output_dir.map(|d| d.join("best"));
        let final_model = if let Some(ref best_dir) = best_bundle_dir
            && best_dir.exists()
        {
            TokenizerModel::load(best_dir, self.charlm_forward.clone(), device)?
        } else {
            let ckpt = trainable.model.to_checkpoint()?;
            TokenizerModel::from_checkpoint(&ckpt, self.charlm_forward.clone(), device)?
        };

        let best_epoch_metrics = report
            .best_epoch
            .and_then(|be| report.history.iter().find(|e| e.epoch == be))
            .or_else(|| report.history.last());

        let summary = TokenizerTrainingReport {
            best_score: best_epoch_metrics.and_then(|e| e.eval_metrics.get("score").copied()),
            best_tokens_f1: best_epoch_metrics
                .and_then(|e| e.eval_metrics.get("tokens_f1").copied()),
            best_sentences_f1: best_epoch_metrics
                .and_then(|e| e.eval_metrics.get("sentences_f1").copied()),
            best_words_f1: best_epoch_metrics.and_then(|e| e.eval_metrics.get("words_f1").copied()),
            training: report,
            use_mwt,
            vocab_size: vocab.len(),
            num_dict_feat,
            best_bundle_dir,
        };

        Ok((final_model, summary))
    }
}

fn push_normalized_spaces(
    raw: &str,
    skip_newline: bool,
    chars: &mut Vec<char>,
    labels: &mut Vec<u8>,
) {
    let mut it = raw.chars();
    while let Some(c) = it.next() {
        let ch = if c == '\\' {
            match it.next() {
                Some('s') => ' ',
                Some('t') => '\t',
                Some('n') => '\n',
                Some('r') => '\r',
                Some('\\') => '\\',
                Some(other) => other,
                None => '\\',
            }
        } else {
            c
        };
        if skip_newline && ch == '\n' {
            continue;
        }
        let mapped = if is_stanza_whitespace(ch) { ' ' } else { ch };
        if mapped == ' ' && chars.last() == Some(&' ') {
            continue;
        }
        chars.push(mapped);
        labels.push(LABEL_CONTINUATION);
    }
}

fn push_windowed_samples(
    chars: &[char],
    labels: &[u8],
    max_seqlen: usize,
    out: &mut Vec<TokenizerSample>,
) {
    let mut start = 0usize;
    while start < chars.len() {
        let end = (start + max_seqlen).min(chars.len());
        out.push(TokenizerSample {
            chars: chars[start..end].to_vec(),
            labels: labels[start..end].to_vec(),
        });
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prep::load_conllu_corpus_str;

    fn assert_send_sync<T: Send + Sync>() {}

    const TOK_SAMPLE_CONLLU: &str = "\
# sent_id = 1
# text = The cat sat.
1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_
2\tcat\tcat\tNOUN\tNN\t_\t3\tnsubj\t_\t_
3\tsat\tsit\tVERB\tVBD\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = The dog ran.
1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_
2\tdog\tdog\tNOUN\tNN\t_\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# newpar
# sent_id = 3
# text = A bird flew.
1\tA\ta\tDET\tDT\t_\t2\tdet\t_\t_
2\tbird\tbird\tNOUN\tNN\t_\t3\tnsubj\t_\t_
3\tflew\tfly\tVERB\tVBD\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_
";

    #[test]
    fn tokenizer_trainer_types_are_send_and_sync() {
        assert_send_sync::<TokenizerTrainerConfig>();
        assert_send_sync::<TokenizerSample>();
        assert_send_sync::<TokenizerDataset>();
        assert_send_sync::<TokenizerBatch>();
        assert_send_sync::<TokenizerBatcher>();
        assert_send_sync::<TokenizerTrainer>();
        assert_send_sync::<TokenizerTrainingReport>();
    }

    #[test]
    fn tokenizer_trains_decreases_loss_resumes_and_loads_in_tokenize_processor() {
        let base_dir = std::env::temp_dir().join(format!(
            "stanza_tokenize_trainer_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        let full_dir = base_dir.join("full");
        let split_dir = base_dir.join("split");

        let doc = load_conllu_corpus_str(TOK_SAMPLE_CONLLU, None).unwrap();

        let cfg = TokenizerTrainerConfig::new("en")
            .with_dims(8, 12)
            .with_hierarchical(false)
            .with_use_dictionary(true)
            .with_dropouts(0.0, 0.0, 0.0)
            .with_augmentations(0.05, 0.0, 0.0)
            .with_seqlen_and_batch(64, 2)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(
                TrainingConfig::new(4)
                    .with_seed(11)
                    .with_monitor("score", MetricDirection::Maximize),
            )
            .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);

        let trainer = TokenizerTrainer::new(cfg.clone()).unwrap();
        let (model, rep) = trainer.train(&doc, Some(&doc), Some(&full_dir)).unwrap();
        assert!(!rep.use_mwt);
        assert!(rep.num_dict_feat > 0);
        assert!(rep.best_score.is_some());
        let first_loss = rep.training.history[0].train_loss;
        let last_loss = rep.training.history[3].train_loss;
        assert!(
            last_loss < first_loss,
            "expected tokenizer loss decrease: first={first_loss}, last={last_loss}"
        );

        // Reload best/ bundle and run immediately through TokenizeProcessor.
        let best_dir = rep.best_bundle_dir.as_ref().unwrap();
        let reloaded =
            TokenizerModel::load(best_dir, None, stanza_resf_nn::device::ComputeDevice::cpu())
                .unwrap();
        let proc = TokenizeProcessor::new(Arc::new(reloaded));
        let mut infer_doc = Document::with_text(Vec::new(), "The cat sat.");
        proc.process(&mut infer_doc).unwrap();
        assert!(!infer_doc.sentences().is_empty());
        assert_eq!(model.vocab().len(), rep.vocab_size);

        // Interrupt at epoch 2 and resume through epoch 4 -> bit-exact trajectory match.
        let mut cfg_p1 = cfg.clone();
        cfg_p1.training.max_epochs = 2;
        TokenizerTrainer::new(cfg_p1)
            .unwrap()
            .train(&doc, Some(&doc), Some(&split_dir))
            .unwrap();
        let snap2 = split_dir.join("checkpoints").join("epoch_000002");
        let (_m2, rep_p2) = TokenizerTrainer::new(cfg)
            .unwrap()
            .train_or_resume(&doc, Some(&doc), Some(&split_dir), Some(&snap2))
            .unwrap();
        for (a, b) in rep.training.history[2..]
            .iter()
            .zip(rep_p2.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
            assert_eq!(
                a.eval_metrics.get("score").map(|v| v.to_bits()),
                b.eval_metrics.get("score").map(|v| v.to_bits())
            );
        }

        // Empty document rejected with E511.
        let empty = Document::new(Vec::new());
        let err = TokenizerDataset::from_document(&empty, false, false, 64).unwrap_err();
        assert_eq!(err.code(), "E511");

        let _ = std::fs::remove_dir_all(&base_dir);
    }
}
