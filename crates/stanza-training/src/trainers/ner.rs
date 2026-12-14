//! Multi-representation CRF named entity recognition trainer (`NerTrainer`).
//!
//! Aligns with `stanza/models/ner/{data,trainer,vocab}.py` and layer-6 `NerModel`:
//! - Normalizes token-level NER tags from `Document` (`Token::multi_ner` prioritized over
//!   `Token::ner`) or explicit `(tokens, tags)` sequences via `NerTagScheme` (`Bioes` default,
//!   `Bio`, or `Keep`).
//! - Builds deterministic layer-2 `MultiVocab` (`char`, `delta`, `tag` `CompositeVocab`,
//!   optional `word`) with `delta_cutoff` (default `1`) and optional `emb_finetune_known_only`.
//! - Supports optional frozen `Pretrain`, forward/backward `CharLm`, and local Hugging Face
//!   `ContextualEmbedder` (wrapped via `FrozenEvalEmbedder` when frozen, or PEFT `'bert_lora'`
//!   via auxiliary `ParamStore` and differential learning rate `lr * bert_learning_rate`).
//! - Trains/resumes through the Burn-to-Candle `TrainingEngine`, evaluates validation data with
//!   `eval::ner::evaluate_ner_tags_with_options` (micro entity F1 primary metric), and atomically
//!   persists `best/` bundles (plus `best/bert_lora.safetensors` when LoRA is active) immediately
//!   loadable by `NerProcessor`.

// DD:DQ-229 — Implements NerTrainer with BIO/BIOES normalization, MultiVocab/delta_vocab, LoRA aux training, NER F1 eval, and NerProcessor bundle export.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::Document;
use stanza_resf_doc::vocab::{CharVocab, CompositeVocab, MultiVocab, UNK_ID, Vocab, VocabEntry};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_models::bridge::load_transformer_embedder;
use stanza_resf_models::ner::{
    DEFAULT_NER_BATCH_SIZE, DEFAULT_NER_MAX_BATCH_WORDS, NerConfig, NerModel, basic_to_bio,
    bio2_to_bioes, is_basic_scheme, is_bio_scheme, to_bio2,
};
use stanza_resf_nn::charlm::CharLm;
use stanza_resf_nn::device::ComputeDevice;
use stanza_resf_nn::optim::GradClip;
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::pretrain::Pretrain;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode};
use stanza_resf_nn::transformer::{ContextualEmbedder, LoraConfig};
use stanza_resf_nn::weights::{Checkpoint, CheckpointValue};

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::{NerEvalOptions, evaluate_ner_tags_with_options};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_frequency_vocab, build_lora_contextual_embedder,
    build_lr_scheduler, build_optimizer, build_training_engine, export_lora_checkpoint,
    resolve_compute_device, wrap_frozen_contextual_embedder,
};

const DEFAULT_NER_LR: f64 = 0.1;
const DEFAULT_NER_BERT_LR_MULT: f64 = 1.0;
const DEFAULT_NER_GRAD_CLIP: f64 = 5.0;
const DEFAULT_NER_DELTA_CUTOFF: usize = 1;

/// Tagging scheme applied when normalizing gold NER tag sequences for training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NerTagScheme {
    /// Convert basic or BIO/BIO2 sequences into canonical BIOES tags (upstream default).
    #[default]
    Bioes,
    /// Convert basic or BIO sequences into canonical BIO2 tags.
    Bio,
    /// Preserve input tags verbatim after validating non-empty well-formed structure.
    Keep,
}

/// Configuration for [`NerTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NerTrainerConfig {
    /// Language or dataset shorthand.
    pub lang: String,
    /// Word embedding dimension (`0` disables static/delta word channel; upstream default `100`).
    pub word_emb_dim: usize,
    /// Whether character-level representations (`CharacterModel` or `CharLm`) are enabled.
    pub char: bool,
    /// Character embedding dimension (upstream default `100`).
    pub char_emb_dim: usize,
    /// Character BiLSTM hidden dimension per direction (upstream default `100`).
    pub char_hidden_dim: usize,
    /// Number of character BiLSTM layers (upstream default `1`).
    pub char_num_layers: usize,
    /// Character LSTM recurrent dropout probability.
    pub char_rec_dropout: f64,
    /// Whether characters are lowercased before character encoding.
    pub char_lowercase: bool,
    /// Tagger BiLSTM hidden dimension per direction (upstream default `256`).
    pub hidden_dim: usize,
    /// Number of stacked tagger BiLSTM layers (upstream default `1`).
    pub num_layers: usize,
    /// Standard dropout probability in `[0.0, 1.0)` (upstream default `0.5`).
    pub dropout: f64,
    /// Word-level dropout probability in `[0.0, 1.0)` (upstream default `0.01`).
    pub word_dropout: f64,
    /// Locked dropout probability in `[0.0, 1.0)` (upstream default `0.0`).
    pub locked_dropout: f64,
    /// Whether word lookups are lowercased (upstream default `true`).
    pub lowercase: bool,
    /// Whether word/delta embeddings are fine-tuned during training (upstream default `true`).
    pub emb_finetune: bool,
    /// When `true`, restricts `delta` vocabulary to words already known in `Pretrain` (upstream default `false`).
    pub emb_finetune_known_only: bool,
    /// Frequency cutoff for `delta` vocabulary construction (upstream default `1`).
    pub delta_cutoff: usize,
    /// Whether to apply a linear `input_transform` before the tagger BiLSTM (upstream default `true`).
    pub input_transform: bool,
    /// Whether multi-column output layers feed previous column logits into subsequent columns.
    pub connect_output_layers: bool,
    /// Active 0-indexed tag column decoded during inference and validation (upstream default `0`).
    pub predict_tagset: usize,
    /// Optional sentence-length chunking threshold during inference (`None` disables chunking).
    pub max_sentence_length: Option<usize>,
    /// Target tagging scheme applied during dataset normalization (default [`NerTagScheme::Bioes`]).
    pub scheme: NerTagScheme,
    /// Optional set of entity types excluded from validation scoring (e.g., `"MISC"`).
    pub ignore_tags: BTreeSet<String>,
    /// Optional local Hugging Face transformer directory (`config.json`, `tokenizer.json`, weights).
    pub bert_model_dir: Option<PathBuf>,
    /// Optional number of trailing transformer layers mixed by `LayerMix`.
    pub bert_hidden_layers: Option<usize>,
    /// Optional PEFT/LoRA adapter configuration enabling `'bert_lora'` fine-tuning on `bert_model_dir`.
    pub lora: Option<LoraConfig>,
    /// Learning-rate multiplier applied to LoRA parameters (`lr * bert_learning_rate`, default `1.0`).
    pub bert_learning_rate: f64,
    /// Maximum sentences per minibatch (upstream default `32`).
    pub batch_size: usize,
    /// Maximum token budget per minibatch (`0` disables token budget; upstream default `800`).
    pub max_batch_words: usize,
    /// Optimizer configuration for primary NER model weights.
    pub optimizer: OptimizerConfig,
    /// Learning-rate schedule configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Common training loop configuration.
    pub training: TrainingConfig,
    /// Snapshot retention strategy under `checkpoints/`.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Compute device specifier (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for NerTrainerConfig {
    fn default() -> Self {
        Self::new("en")
    }
}

impl NerTrainerConfig {
    /// Creates a [`NerTrainerConfig`] with Stanza upstream defaults for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        let base = NerConfig::new(lang);
        let training = TrainingConfig::default()
            .with_monitor("entity_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_NER_GRAD_CLIP)));
        Self {
            lang: base.lang,
            word_emb_dim: base.word_emb_dim,
            char: base.char,
            char_emb_dim: base.char_emb_dim,
            char_hidden_dim: base.char_hidden_dim,
            char_num_layers: base.char_num_layers,
            char_rec_dropout: base.char_rec_dropout,
            char_lowercase: base.char_lowercase,
            hidden_dim: base.hidden_dim,
            num_layers: base.num_layers,
            dropout: base.dropout,
            word_dropout: base.word_dropout,
            locked_dropout: base.locked_dropout,
            lowercase: base.lowercase,
            emb_finetune: base.emb_finetune,
            emb_finetune_known_only: false,
            delta_cutoff: DEFAULT_NER_DELTA_CUTOFF,
            input_transform: base.input_transform,
            connect_output_layers: base.connect_output_layers,
            predict_tagset: base.predict_tagset,
            max_sentence_length: base.max_sentence_length,
            scheme: NerTagScheme::Bioes,
            ignore_tags: BTreeSet::new(),
            bert_model_dir: None,
            bert_hidden_layers: None,
            lora: None,
            bert_learning_rate: DEFAULT_NER_BERT_LR_MULT,
            batch_size: DEFAULT_NER_BATCH_SIZE,
            max_batch_words: DEFAULT_NER_MAX_BATCH_WORDS,
            optimizer: OptimizerConfig::new("sgd", DEFAULT_NER_LR),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::KeepLastN { keep_last: 2 },
            device: "cpu".to_string(),
        }
    }

    /// Overrides the target tagging normalization scheme.
    pub const fn with_scheme(mut self, scheme: NerTagScheme) -> Self {
        self.scheme = scheme;
        self
    }

    /// Overrides the local Hugging Face transformer directory and optional layer-mix depth.
    pub fn with_bert_model_dir(
        mut self,
        dir: impl Into<PathBuf>,
        hidden_layers: Option<usize>,
    ) -> Self {
        self.bert_model_dir = Some(dir.into());
        self.bert_hidden_layers = hidden_layers;
        self
    }

    /// Enables PEFT/LoRA fine-tuning with differential learning-rate multiplier `bert_lr_mult`.
    pub fn with_lora(mut self, lora: LoraConfig, bert_lr_mult: f64) -> Self {
        self.lora = Some(lora);
        self.bert_learning_rate = bert_lr_mult;
        self
    }

    /// Adds an entity type to [`Self::ignore_tags`].
    pub fn with_ignore_tag(mut self, entity_type: impl Into<String>) -> Self {
        self.ignore_tags.insert(entity_type.into());
        self
    }

    /// Overrides the optimizer configuration.
    pub fn with_optimizer(mut self, optimizer: OptimizerConfig) -> Self {
        self.optimizer = optimizer;
        self
    }

    /// Overrides the common [`TrainingConfig`].
    pub fn with_training(mut self, training: TrainingConfig) -> Self {
        self.training = training;
        self
    }

    /// Overrides the compute device specifier.
    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = device.into();
        self
    }

    /// Validates all NER trainer configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Training`] (`E510`) on invalid dimensions, probabilities,
    /// batch sizes, or LoRA configuration.
    pub fn validate(&self) -> Result<()> {
        if self.lang.trim().is_empty() {
            return Err(StanzaError::training(
                "NerTrainerConfig.lang must not be empty",
            ));
        }
        if self.hidden_dim == 0 || self.num_layers == 0 {
            return Err(StanzaError::training(
                "NerTrainerConfig.hidden_dim and num_layers must be positive",
            ));
        }
        if self.char && (self.char_emb_dim == 0 || self.char_hidden_dim == 0) {
            return Err(StanzaError::training(
                "NerTrainerConfig.char_emb_dim and char_hidden_dim must be positive when char is enabled",
            ));
        }
        for (name, val) in [
            ("dropout", self.dropout),
            ("word_dropout", self.word_dropout),
            ("locked_dropout", self.locked_dropout),
            ("char_rec_dropout", self.char_rec_dropout),
        ] {
            if !val.is_finite() || !(0.0..1.0).contains(&val) {
                return Err(StanzaError::training(format!(
                    "NerTrainerConfig.{name} must be finite and in [0.0, 1.0), got {val}"
                )));
            }
        }
        if self.batch_size == 0 {
            return Err(StanzaError::training(
                "NerTrainerConfig.batch_size must be positive",
            ));
        }
        if let Some(max_slen) = self.max_sentence_length
            && max_slen == 0
        {
            return Err(StanzaError::training(
                "NerTrainerConfig.max_sentence_length must be positive when set",
            ));
        }
        if let Some(ref lora) = self.lora {
            if self.bert_model_dir.is_none() {
                return Err(StanzaError::training(
                    "NerTrainerConfig.lora requires bert_model_dir to be set",
                ));
            }
            lora.validate()?;
            if !self.bert_learning_rate.is_finite() || self.bert_learning_rate <= 0.0 {
                return Err(StanzaError::training(format!(
                    "NerTrainerConfig.bert_learning_rate must be positive and finite, got {}",
                    self.bert_learning_rate
                )));
            }
        }
        let _opt = build_optimizer(&self.optimizer)?;
        let _sched = build_lr_scheduler(self.optimizer.lr, &self.lr_schedule)?;
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// One token-level NER training/evaluation sentence with single or multi-column gold tags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NerSentenceSample {
    /// Surface tokens in sentence order.
    pub tokens: Vec<String>,
    /// Aligned per-token tag columns (`tags[token_idx][col_idx]`).
    pub tags: Vec<Vec<String>>,
}

impl NerSentenceSample {
    /// Constructs a validated single-column [`NerSentenceSample`].
    pub fn single_column(tokens: Vec<String>, tags: Vec<String>) -> Result<Self> {
        let multi: Vec<Vec<String>> = tags.into_iter().map(|t| vec![t]).collect();
        Self::multi_column(tokens, multi)
    }

    /// Constructs a validated multi-column [`NerSentenceSample`].
    pub fn multi_column(tokens: Vec<String>, tags: Vec<Vec<String>>) -> Result<Self> {
        if tokens.is_empty() {
            return Err(StanzaError::dataset(
                "NerSentenceSample requires at least one token",
            ));
        }
        if tokens.len() != tags.len() {
            return Err(StanzaError::dataset(format!(
                "NerSentenceSample length mismatch: {} tokens vs {} tag entries",
                tokens.len(),
                tags.len()
            )));
        }
        let num_cols = tags[0].len();
        if num_cols == 0 {
            return Err(StanzaError::dataset(
                "NerSentenceSample requires at least one tag column",
            ));
        }
        for (tok_idx, cols) in tags.iter().enumerate() {
            if cols.len() != num_cols {
                return Err(StanzaError::dataset(format!(
                    "NerSentenceSample token {tok_idx} has {} tag columns, expected {num_cols}",
                    cols.len()
                )));
            }
        }
        Ok(Self { tokens, tags })
    }

    /// Returns the number of tag columns in this sentence.
    pub fn num_columns(&self) -> usize {
        self.tags.first().map_or(0, Vec::len)
    }

    /// Extracts the tag sequence for column `col_idx`.
    pub fn column_tags(&self, col_idx: usize) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(self.tags.len());
        for (tok_idx, cols) in self.tags.iter().enumerate() {
            let tag = cols.get(col_idx).ok_or_else(|| {
                StanzaError::dataset(format!(
                    "NER tag column {col_idx} out of bounds at token {tok_idx}"
                ))
            })?;
            out.push(tag.clone());
        }
        Ok(out)
    }
}

/// Normalizes a single tag column according to `scheme` and validates BIO/BIOES structure.
pub fn normalize_ner_tag_column(tags: &[String], scheme: NerTagScheme) -> Result<Vec<String>> {
    // DD:DQ-229 — Normalizes raw NER tags (basic/BIO/BIOES) to target scheme and rejects malformed tags with E511.
    if tags.is_empty() {
        return Err(StanzaError::dataset("NER tag sequence cannot be empty"));
    }
    let cleaned: Vec<String> = tags
        .iter()
        .map(|t| {
            let trimmed = t.trim();
            if trimmed.is_empty() || trimmed == "_" || trimmed == "-" {
                "O".to_string()
            } else {
                trimmed.to_string()
            }
        })
        .collect();

    if scheme != NerTagScheme::Keep {
        for (idx, tag) in cleaned.iter().enumerate() {
            if tag == "O" {
                continue;
            }
            if let Some((prefix, rest)) = tag.split_once('-').or_else(|| tag.split_once('_')) {
                if prefix.len() == 1 && !matches!(prefix, "B" | "I" | "E" | "S") {
                    return Err(StanzaError::dataset(format!(
                        "invalid NER prefix '{prefix}' in tag '{tag}' at token index {idx}"
                    )));
                }
                if matches!(prefix, "B" | "I" | "E" | "S") && rest.trim().is_empty() {
                    return Err(StanzaError::dataset(format!(
                        "NER tag '{tag}' at token index {idx} has an empty entity type"
                    )));
                }
            }
        }
    }

    let refs: Vec<&str> = cleaned.iter().map(String::as_str).collect();
    let normalized = match scheme {
        NerTagScheme::Keep => cleaned,
        NerTagScheme::Bio => {
            if is_basic_scheme(&refs) {
                basic_to_bio(&cleaned)
            } else if is_bio_scheme(&refs) {
                to_bio2(&cleaned)
            } else {
                // Convert BIOES S-/E- back to B-/I- then ensure valid BIO2.
                let bio_like: Vec<String> = cleaned
                    .iter()
                    .map(|tag| {
                        if let Some(ty) = tag.strip_prefix("S-").or_else(|| tag.strip_prefix("S_"))
                        {
                            format!("B-{ty}")
                        } else if let Some(ty) =
                            tag.strip_prefix("E-").or_else(|| tag.strip_prefix("E_"))
                        {
                            format!("I-{ty}")
                        } else {
                            tag.clone()
                        }
                    })
                    .collect();
                to_bio2(&bio_like)
            }
        }
        NerTagScheme::Bioes => {
            if is_basic_scheme(&refs) {
                let bio = basic_to_bio(&cleaned);
                bio2_to_bioes(&bio).map_err(|e| StanzaError::dataset(e.to_string()))?
            } else if is_bio_scheme(&refs) {
                let bio = to_bio2(&cleaned);
                bio2_to_bioes(&bio).map_err(|e| StanzaError::dataset(e.to_string()))?
            } else {
                cleaned
            }
        }
    };

    validate_ner_tag_sequence(&normalized, scheme)?;
    Ok(normalized)
}

fn validate_ner_tag_sequence(tags: &[String], scheme: NerTagScheme) -> Result<()> {
    for (idx, tag) in tags.iter().enumerate() {
        if tag == "O" {
            continue;
        }
        if scheme == NerTagScheme::Keep {
            if tag.is_empty() {
                return Err(StanzaError::dataset(format!(
                    "empty NER tag at token index {idx}"
                )));
            }
            continue;
        }
        let Some((prefix, entity_type)) = tag.split_once('-').or_else(|| tag.split_once('_'))
        else {
            return Err(StanzaError::dataset(format!(
                "malformed NER tag '{tag}' at token index {idx}"
            )));
        };
        if entity_type.trim().is_empty() {
            return Err(StanzaError::dataset(format!(
                "NER tag '{tag}' at token index {idx} has an empty entity type"
            )));
        }
        let valid_prefix = match scheme {
            NerTagScheme::Bio => matches!(prefix, "B" | "I"),
            NerTagScheme::Bioes => matches!(prefix, "B" | "I" | "E" | "S"),
            NerTagScheme::Keep => true,
        };
        if !valid_prefix {
            return Err(StanzaError::dataset(format!(
                "invalid NER prefix '{prefix}' in tag '{tag}' at token index {idx} for scheme {scheme:?}"
            )));
        }
    }
    Ok(())
}

/// Dataset of normalized token-level NER sentences.
#[derive(Debug, Clone)]
pub struct NerDataset {
    samples: Vec<NerSentenceSample>,
    num_columns: usize,
}

impl NerDataset {
    /// Constructs a [`NerDataset`] from pre-built [`NerSentenceSample`] entries, applying
    /// `scheme` normalization to every tag column.
    pub fn from_samples(samples: Vec<NerSentenceSample>, scheme: NerTagScheme) -> Result<Self> {
        if samples.is_empty() {
            return Err(StanzaError::dataset(
                "NerDataset requires at least one non-empty sentence",
            ));
        }
        let mut normalized = Vec::with_capacity(samples.len());
        let mut expected_cols: Option<usize> = None;

        for (sent_idx, sample) in samples.into_iter().enumerate() {
            let validated = NerSentenceSample::multi_column(sample.tokens, sample.tags)?;
            let cols = validated.num_columns();
            match expected_cols {
                None => expected_cols = Some(cols),
                Some(exp) if exp != cols => {
                    return Err(StanzaError::dataset(format!(
                        "NerDataset sentence {sent_idx} has {cols} tag columns, expected {exp}"
                    )));
                }
                Some(_) => {}
            }

            let mut norm_cols: Vec<Vec<String>> = Vec::with_capacity(cols);
            for c in 0..cols {
                let raw_col = validated.column_tags(c)?;
                norm_cols.push(normalize_ner_tag_column(&raw_col, scheme)?);
            }
            let num_tokens = validated.tokens.len();
            let mut per_token = Vec::with_capacity(num_tokens);
            for tok_idx in 0..num_tokens {
                let mut row = Vec::with_capacity(cols);
                for col in &norm_cols {
                    row.push(col[tok_idx].clone());
                }
                per_token.push(row);
            }
            normalized.push(NerSentenceSample {
                tokens: validated.tokens,
                tags: per_token,
            });
        }

        let num_columns = expected_cols.ok_or_else(|| {
            StanzaError::dataset("NerDataset could not determine tag column count")
        })?;
        Ok(Self {
            samples: normalized,
            num_columns,
        })
    }

    /// Extracts a normalized [`NerDataset`] from a layer-2 [`Document`] (`Token::multi_ner()`
    /// prioritized over `Token::ner()`).
    pub fn from_document(doc: &Document, scheme: NerTagScheme) -> Result<Self> {
        let mut raw_samples = Vec::new();
        for (sent_idx, sent) in doc.sentences().iter().enumerate() {
            if sent.tokens().is_empty() {
                continue;
            }
            let mut tokens = Vec::with_capacity(sent.tokens().len());
            let mut tags = Vec::with_capacity(sent.tokens().len());
            for (tok_idx, tok) in sent.tokens().iter().enumerate() {
                tokens.push(tok.text().to_string());
                if let Some(multi) = tok.multi_ner()
                    && !multi.is_empty()
                {
                    tags.push(multi.to_vec());
                } else if let Some(single) = tok.ner() {
                    tags.push(vec![single.to_string()]);
                } else {
                    return Err(StanzaError::dataset(format!(
                        "NER document sentence {sent_idx} token {tok_idx} ('{}') is missing ner/multi_ner tag",
                        tok.text()
                    )));
                }
            }
            raw_samples.push(NerSentenceSample::multi_column(tokens, tags)?);
        }
        Self::from_samples(raw_samples, scheme)
    }

    /// Returns the normalized sentence samples.
    pub fn samples(&self) -> &[NerSentenceSample] {
        &self.samples
    }

    /// Returns the number of tag columns across all sentences.
    pub const fn num_columns(&self) -> usize {
        self.num_columns
    }
}

impl Dataset<NerSentenceSample> for NerDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<NerSentenceSample> {
        self.samples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "NerDataset index {index} out of bounds for length {}",
                self.samples.len()
            ))
        })
    }
}

/// Builds a deterministic layer-2 NER [`MultiVocab`] (`char`, `delta`, `tag`, optional `word`)
/// matching `stanza/models/ner/data.py::DataLoader.init_vocab`.
#[allow(clippy::too_many_arguments)]
pub fn build_ner_vocab(
    samples: &[NerSentenceSample],
    lang: &str,
    pretrain: Option<&Pretrain>,
    forward_charlm: Option<&CharLm>,
    lowercase: bool,
    char_lowercase: bool,
    delta_cutoff: usize,
    emb_finetune_known_only: bool,
) -> Result<MultiVocab> {
    // DD:DQ-229 — Builds deterministic NER MultiVocab (char, delta, composite multi-column tag, optional word).
    if samples.is_empty() {
        return Err(StanzaError::dataset(
            "cannot build NER MultiVocab from empty samples",
        ));
    }
    if emb_finetune_known_only && pretrain.is_none() {
        return Err(StanzaError::dataset(
            "emb_finetune_known_only requires a Pretrain embedding vocabulary",
        ));
    }

    let num_cols = samples[0].num_columns();
    if num_cols == 0 {
        return Err(StanzaError::dataset(
            "cannot build NER MultiVocab with zero tag columns",
        ));
    }

    let mut all_words: Vec<String> = Vec::new();
    let mut delta_words: Vec<String> = Vec::new();
    let mut col_tag_values: Vec<Vec<String>> = vec![Vec::new(); num_cols];

    for (sent_idx, sample) in samples.iter().enumerate() {
        if sample.num_columns() != num_cols {
            return Err(StanzaError::dataset(format!(
                "NER sentence {sent_idx} tag column count ({}) mismatches expected {num_cols}",
                sample.num_columns()
            )));
        }
        for (tok, cols) in sample.tokens.iter().zip(sample.tags.iter()) {
            all_words.push(tok.clone());
            let include_in_delta = if emb_finetune_known_only {
                let Some(pt) = pretrain else {
                    return Err(StanzaError::dataset(
                        "emb_finetune_known_only requires Pretrain",
                    ));
                };
                let pt_vocab = pt.vocab();
                if lowercase {
                    pt_vocab.unit2id(tok) != UNK_ID
                        || pt_vocab.unit2id(&tok.to_lowercase()) != UNK_ID
                } else {
                    pt_vocab.unit2id(tok) != UNK_ID
                }
            } else {
                true
            };
            if include_in_delta {
                delta_words.push(tok.clone());
            }
            for (c_idx, tag) in cols.iter().enumerate() {
                col_tag_values[c_idx].push(tag.clone());
            }
        }
    }

    let char_vocab = if let Some(clm) = forward_charlm {
        clm.vocab().clone()
    } else {
        let char_inputs: Vec<String> = if char_lowercase {
            all_words.iter().map(|w| w.to_lowercase()).collect()
        } else {
            all_words.clone()
        };
        CharVocab::build_from_texts(&char_inputs, lang, 0, false)
    };

    let delta_vocab = build_frequency_vocab(&delta_words, lang, delta_cutoff, lowercase);

    let mut col_vocabs = Vec::with_capacity(num_cols);
    for values in &col_tag_values {
        col_vocabs.push(build_frequency_vocab(values, lang, 0, false));
    }
    let tag_vocab = CompositeVocab::from_positional_vocabs(lang, "", col_vocabs)?;

    let mut mv = MultiVocab::new();
    mv.insert("char", VocabEntry::Char(char_vocab));
    mv.insert("delta", VocabEntry::Base(delta_vocab));
    mv.insert("tag", VocabEntry::Composite(tag_vocab));
    if let Some(pt) = pretrain {
        mv.insert("word", VocabEntry::Base(pt.vocab().clone()));
    }
    Ok(mv)
}

/// Collated minibatch consumed by [`NerModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct NerBatch {
    sentences: Vec<Vec<String>>,
    gold_tags: Vec<Vec<Vec<String>>>,
    num_tokens: usize,
}

/// Collates [`NerSentenceSample`] items into a [`NerBatch`].
#[derive(Debug, Clone, Default)]
pub struct NerBatcher;

impl NerBatcher {
    /// Creates a new [`NerBatcher`].
    pub const fn new() -> Self {
        Self
    }
}

impl Batcher<NerSentenceSample, NerBatch> for NerBatcher {
    fn batch(&self, items: Vec<NerSentenceSample>, _device: &ComputeDevice) -> Result<NerBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("NerBatcher received empty batch"));
        }
        let mut sentences = Vec::with_capacity(items.len());
        let mut gold_tags = Vec::with_capacity(items.len());
        let mut num_tokens = 0usize;
        for s in items {
            num_tokens = num_tokens.saturating_add(s.tokens.len());
            sentences.push(s.tokens);
            gold_tags.push(s.tags);
        }
        Ok(NerBatch {
            sentences,
            gold_tags,
            num_tokens,
        })
    }
}

/// Strongly typed report returned by [`NerTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NerTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Best validation entity-level micro F1 observed, if validation ran.
    pub best_entity_f1: Option<f64>,
    /// Best validation token-level micro F1 observed, if validation ran.
    pub best_token_f1: Option<f64>,
    /// Number of NER tag columns trained (`tag_clfs.len()`).
    pub num_tag_columns: usize,
    /// Size of the constructed `delta` word vocabulary.
    pub delta_vocab_size: usize,
    /// Whether `'bert_lora'` PEFT fine-tuning was active.
    pub lora_enabled: bool,
    /// Path to persisted `best/` canonical `safetensors` bundle immediately loadable by `NerProcessor`.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableNer {
    model: Arc<NerModel>,
    lora_store: Option<ParamStore>,
    lora_config: Option<LoraConfig>,
    bert_model_meta: Option<String>,
    dev_sentences: Option<Vec<Vec<String>>>,
    dev_gold_primary: Option<Vec<Vec<String>>>,
    eval_options: NerEvalOptions,
}

impl TrainableModel for TrainableNer {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "ner"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        let mut ckpt = self.model.to_checkpoint()?;
        if let Some(ref bm) = self.bert_model_meta {
            ckpt.metadata.config.insert(
                "bert_model".to_string(),
                CheckpointValue::String(bm.clone()),
            );
        }
        Ok(ckpt)
    }

    fn aux_param_store(&self) -> Option<&ParamStore> {
        self.lora_store.as_ref()
    }

    fn export_aux_checkpoint(&self) -> Result<Option<Checkpoint>> {
        match (&self.lora_store, &self.lora_config) {
            (Some(store), Some(cfg)) => Ok(Some(export_lora_checkpoint(store, cfg)?)),
            _ => Ok(None),
        }
    }
}

impl TrainStep<NerBatch> for TrainableNer {
    fn train_step(
        &self,
        batch: &NerBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut fallback = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback,
        };
        let loss = self
            .model
            .forward_loss(&batch.sentences, &batch.gold_tags, step_rng)?;
        Ok(TrainStepOutput::new(loss, batch.num_tokens))
    }
}

impl EvalStep<NerBatch> for TrainableNer {
    fn eval_step(&self, batch: &NerBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor =
            self.model
                .forward_loss(&batch.sentences, &batch.gold_tags, &mut eval_rng)?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.num_tokens)?;

        if let (Some(dev_sents), Some(dev_gold)) = (&self.dev_sentences, &self.dev_gold_primary) {
            let preds = self.model.predict_tags(dev_sents)?;
            let ner_report = evaluate_ner_tags_with_options(dev_gold, &preds, &self.eval_options)?;
            let token_f1 = ner_report.token_micro.as_ref().map_or(0.0, |m| m.f1);
            out = out
                .with_metric("entity_f1", ner_report.entity_micro.f1)
                .with_metric("token_f1", token_f1);
        }

        Ok(out)
    }
}

/// High-level multi-representation CRF named entity recognition trainer.
#[derive(Clone)]
pub struct NerTrainer {
    config: NerTrainerConfig,
    pretrain: Option<Arc<Pretrain>>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    contextual_embedder: Option<Arc<dyn ContextualEmbedder>>,
}

impl std::fmt::Debug for NerTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NerTrainer")
            .field("config", &self.config)
            .field("has_pretrain", &self.pretrain.is_some())
            .field("has_forward_charlm", &self.forward_charlm.is_some())
            .field("has_backward_charlm", &self.backward_charlm.is_some())
            .field(
                "has_contextual_embedder",
                &self.contextual_embedder.is_some(),
            )
            .finish()
    }
}

impl NerTrainer {
    /// Creates a validated [`NerTrainer`].
    pub fn new(config: NerTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pretrain: None,
            forward_charlm: None,
            backward_charlm: None,
            contextual_embedder: None,
        })
    }

    /// Attaches an optional frozen static [`Pretrain`].
    pub fn with_pretrain(mut self, pretrain: Arc<Pretrain>) -> Self {
        self.pretrain = Some(pretrain);
        self
    }

    /// Attaches optional frozen forward and backward [`CharLm`] models.
    pub fn with_charlms(mut self, forward: Arc<CharLm>, backward: Arc<CharLm>) -> Self {
        self.forward_charlm = Some(forward);
        self.backward_charlm = Some(backward);
        self
    }

    /// Attaches a pre-loaded frozen [`ContextualEmbedder`] (used when `lora` is `None`).
    pub fn with_contextual_embedder(mut self, embedder: Arc<dyn ContextualEmbedder>) -> Self {
        self.contextual_embedder = Some(embedder);
        self
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &NerTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`NerModel`] from layer-2 `Document`s.
    pub fn train(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(NerModel, NerTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, None, Vec::new())
    }

    /// Trains or losslessly resumes a [`NerModel`] from `resume_from` using layer-2 `Document`s.
    pub fn train_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(NerModel, NerTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, resume_from, Vec::new())
    }

    /// Trains or resumes a [`NerModel`] from layer-2 `Document`s with caller-supplied callbacks.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(NerModel, NerTrainingReport)> {
        let train_ds = NerDataset::from_document(train_doc, self.config.scheme)?;
        let dev_ds = match dev_doc {
            Some(d) => Some(NerDataset::from_document(d, self.config.scheme)?),
            None => None,
        };
        self.train_datasets_with_callbacks(train_ds, dev_ds, output_dir, resume_from, callbacks)
    }

    /// Trains a fresh [`NerModel`] directly from pre-extracted [`NerSentenceSample`] slices.
    pub fn train_samples(
        &self,
        train_samples: Vec<NerSentenceSample>,
        dev_samples: Option<Vec<NerSentenceSample>>,
        output_dir: Option<&Path>,
    ) -> Result<(NerModel, NerTrainingReport)> {
        self.train_samples_or_resume(train_samples, dev_samples, output_dir, None)
    }

    /// Trains or resumes a [`NerModel`] directly from [`NerSentenceSample`] slices.
    pub fn train_samples_or_resume(
        &self,
        train_samples: Vec<NerSentenceSample>,
        dev_samples: Option<Vec<NerSentenceSample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(NerModel, NerTrainingReport)> {
        let train_ds = NerDataset::from_samples(train_samples, self.config.scheme)?;
        let dev_ds = match dev_samples {
            Some(s) => Some(NerDataset::from_samples(s, self.config.scheme)?),
            None => None,
        };
        self.train_datasets_with_callbacks(train_ds, dev_ds, output_dir, resume_from, Vec::new())
    }

    fn train_datasets_with_callbacks(
        &self,
        train_ds: NerDataset,
        dev_ds: Option<NerDataset>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(NerModel, NerTrainingReport)> {
        // DD:DQ-229 — Executes CRF NER training with optional Pretrain/CharLm/LoRA and NER span F1 validation.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let num_tag_columns = train_ds.num_columns();
        if self.config.predict_tagset >= num_tag_columns {
            return Err(StanzaError::training(format!(
                "NerTrainerConfig.predict_tagset ({}) out of bounds for {num_tag_columns} tag column(s)",
                self.config.predict_tagset
            )));
        }

        let vocab = build_ner_vocab(
            train_ds.samples(),
            &self.config.lang,
            self.pretrain.as_deref(),
            self.forward_charlm.as_deref(),
            self.config.lowercase,
            self.config.char_lowercase,
            self.config.delta_cutoff,
            self.config.emb_finetune_known_only,
        )?;
        let delta_vocab_size = vocab
            .get("delta")
            .and_then(VocabEntry::as_base)
            .map_or(0, Vocab::len);

        let (embedder, lora_store, lora_config, bert_model_meta) = if let Some(ref bert_dir) =
            self.config.bert_model_dir
        {
            let meta = Some(bert_dir.display().to_string());
            if let Some(ref l_cfg) = self.config.lora {
                let (emb, l_store) = build_lora_contextual_embedder(
                    bert_dir,
                    l_cfg,
                    self.config.bert_hidden_layers,
                    &device,
                    self.config.training.seed,
                )?;
                (Some(emb), Some(l_store), Some(l_cfg.clone()), meta)
            } else if let Some(ref injected) = self.contextual_embedder {
                (
                    Some(wrap_frozen_contextual_embedder(Arc::clone(injected))),
                    None,
                    None,
                    meta,
                )
            } else {
                let emb =
                    load_transformer_embedder(bert_dir, self.config.bert_hidden_layers, &device)?;
                (Some(wrap_frozen_contextual_embedder(emb)), None, None, meta)
            }
        } else {
            (
                self.contextual_embedder
                    .as_ref()
                    .map(|e| wrap_frozen_contextual_embedder(Arc::clone(e))),
                None,
                None,
                None,
            )
        };

        let mut model_cfg = NerConfig::new(&self.config.lang);
        model_cfg.word_emb_dim = if let Some(ref pt) = self.pretrain {
            pt.emb_dim()
        } else {
            self.config.word_emb_dim
        };
        model_cfg.char = self.config.char;
        model_cfg.char_emb_dim = self.config.char_emb_dim;
        model_cfg.char_hidden_dim = self.config.char_hidden_dim;
        model_cfg.char_num_layers = self.config.char_num_layers;
        model_cfg.char_rec_dropout = self.config.char_rec_dropout;
        model_cfg.char_lowercase = self.config.char_lowercase;
        model_cfg.charlm = self.forward_charlm.is_some() && self.backward_charlm.is_some();
        model_cfg.hidden_dim = self.config.hidden_dim;
        model_cfg.num_layers = self.config.num_layers;
        model_cfg.dropout = self.config.dropout;
        model_cfg.word_dropout = self.config.word_dropout;
        model_cfg.locked_dropout = self.config.locked_dropout;
        model_cfg.lowercase = self.config.lowercase;
        model_cfg.emb_finetune = self.config.emb_finetune;
        model_cfg.input_transform = self.config.input_transform;
        model_cfg.connect_output_layers = self.config.connect_output_layers;
        model_cfg.predict_tagset = self.config.predict_tagset;
        model_cfg.max_sentence_length = self.config.max_sentence_length;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.max_batch_words = self.config.max_batch_words;
        model_cfg.bert_model = bert_model_meta.clone();
        model_cfg.bert_hidden_layers = self.config.bert_hidden_layers;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = Arc::new(NerModel::new(
            model_cfg,
            vocab,
            self.pretrain.clone(),
            self.forward_charlm.clone(),
            self.backward_charlm.clone(),
            embedder,
            device.clone(),
            &mut init_rng,
        )?);

        let mut training_cfg = self.config.training.clone();
        training_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if dev_ds.is_none() {
            training_cfg = training_cfg.with_monitor("train_loss", MetricDirection::Minimize);
        }

        let (dev_loader_owned, dev_sentences, dev_gold_primary) = match dev_ds {
            Some(ds) => {
                let sents: Vec<Vec<String>> =
                    ds.samples().iter().map(|s| s.tokens.clone()).collect();
                let mut golds = Vec::with_capacity(ds.samples().len());
                for s in ds.samples() {
                    golds.push(s.column_tags(self.config.predict_tagset)?);
                }
                let eval_dl_cfg = DataLoaderConfig::new(ds.len().max(1))
                    .with_shuffle(false)
                    .with_seed(training_cfg.seed);
                let dl =
                    DataLoader::new(Arc::new(ds), NerBatcher::new(), eval_dl_cfg, device.clone())?;
                (Some(dl), Some(sents), Some(golds))
            }
            None => (None, None, None),
        };

        let mut eval_options = NerEvalOptions::new()
            .with_strict_tags(self.config.scheme != NerTagScheme::Keep)
            .with_include_token_scores(true);
        for ig in &self.config.ignore_tags {
            eval_options = eval_options.with_ignore_tag(ig.clone());
        }

        let mut train_dl_cfg = DataLoaderConfig::new(self.config.batch_size)
            .with_shuffle(true)
            .with_seed(training_cfg.seed);
        if self.config.max_batch_words > 0 {
            train_dl_cfg = train_dl_cfg.with_max_tokens(Some(self.config.max_batch_words));
        }
        let train_loader = DataLoader::new(
            Arc::new(train_ds),
            NerBatcher::new(),
            train_dl_cfg,
            device.clone(),
        )?
        .with_length_fn(|s: &NerSentenceSample| s.tokens.len());

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;
        let lora_enabled = lora_store.is_some();

        let mut aux_opt_owned = if lora_enabled {
            let mut aux_opt_cfg = self.config.optimizer.clone();
            aux_opt_cfg.lr *= self.config.bert_learning_rate;
            Some(build_optimizer(&aux_opt_cfg)?)
        } else {
            None
        };
        let mut aux_sched_owned = if lora_enabled {
            let aux_lr = self.config.optimizer.lr * self.config.bert_learning_rate;
            Some(build_lr_scheduler(aux_lr, &self.config.lr_schedule)?)
        } else {
            None
        };

        let trainable = TrainableNer {
            model: Arc::clone(&model),
            lora_store,
            lora_config,
            bert_model_meta,
            dev_sentences,
            dev_gold_primary,
            eval_options,
        };

        let mut engine = build_training_engine(
            training_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;
        let eval_loader_ref: Option<&dyn EpochDataLoader<NerBatch>> = dev_loader_owned
            .as_ref()
            .map(|dl| dl as &dyn EpochDataLoader<NerBatch>);
        let report = engine.fit_or_resume_with_aux(
            &trainable,
            optimizer.as_mut(),
            Some(scheduler.as_mut()),
            match aux_opt_owned.as_mut() {
                Some(b) => Some(b.as_mut()),
                None => None,
            },
            match aux_sched_owned.as_mut() {
                Some(b) => Some(b.as_mut()),
                None => None,
            },
            &train_loader,
            eval_loader_ref,
            resume_from,
        )?;

        let best_entity_f1 = extract_best_ner_metric(&report, "entity_f1");
        let best_token_f1 = extract_best_ner_metric(&report, "token_f1");
        let best_bundle_dir = output_dir.map(|d| d.join("best"));

        drop(model);
        let final_model = Arc::try_unwrap(trainable.model).map_err(|_| {
            StanzaError::training("internal error: NerModel Arc still shared after training")
        })?;

        Ok((
            final_model,
            NerTrainingReport {
                training: report,
                best_entity_f1,
                best_token_f1,
                num_tag_columns,
                delta_vocab_size,
                lora_enabled,
                best_bundle_dir,
            },
        ))
    }
}

fn extract_best_ner_metric(report: &TrainingReport, name: &str) -> Option<f64> {
    if let Some(best_ep) = report.best_epoch
        && let Some(em) = report.history.iter().find(|h| h.epoch == best_ep)
        && let Some(&v) = em.eval_metrics.get(name)
    {
        return Some(v);
    }
    report
        .history
        .last()
        .and_then(|h| h.eval_metrics.get(name).copied())
}

/// Convenience helper extracting the primary NER tag map per sentence for diagnostics.
pub fn summarize_ner_tag_counts(samples: &[NerSentenceSample]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for sample in samples {
        for cols in &sample.tags {
            if let Some(primary) = cols.first() {
                *counts.entry(primary.clone()).or_insert(0) += 1;
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::{Sentence, Token, Word, WordId};
    use stanza_resf_models::ner::NerProcessor;
    use stanza_resf_nn::{
        CharLmConfig, CharLmDirection, CheckpointLoadOptions, CheckpointMetadata, DType, Tensor,
        TransformerConfig, TransformerEncoder, save_safetensors,
    };
    use stanza_resf_pipeline::Processor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NER_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = NER_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_ner_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_ner_document(multi_col: bool) -> Document {
        let raw_sents: Vec<Vec<(&str, &str, &str)>> = vec![
            vec![
                ("Alice", "B-PER", "B-HUM"),
                ("Smith", "I-PER", "I-HUM"),
                ("visited", "O", "O"),
                ("Paris", "B-LOC", "B-GEO"),
            ],
            vec![
                ("Bob", "B-PER", "B-HUM"),
                ("lives", "O", "O"),
                ("in", "O", "O"),
                ("London", "B-LOC", "B-GEO"),
            ],
            vec![
                ("Carol", "B-PER", "B-HUM"),
                ("works", "O", "O"),
                ("in", "O", "O"),
                ("Berlin", "B-LOC", "B-GEO"),
            ],
            vec![
                ("Alice", "B-PER", "B-HUM"),
                ("met", "O", "O"),
                ("Bob", "B-PER", "B-HUM"),
                ("in", "O", "O"),
                ("Paris", "B-LOC", "B-GEO"),
            ],
        ];
        let mut sents = Vec::new();
        for s in raw_sents {
            let mut toks = Vec::new();
            for (i, (text, tag0, tag1)) in s.into_iter().enumerate() {
                let w = Word::new(WordId::single((i + 1) as u32).unwrap(), text);
                let mut t = Token::from_word(w).unwrap();
                t.set_ner(Some(tag0.to_string()));
                if multi_col {
                    t.set_multi_ner(Some(vec![tag0.to_string(), tag1.to_string()]));
                }
                toks.push(t);
            }
            sents.push(Sentence::new(toks));
        }
        Document::new(sents)
    }

    fn tiny_ner_config(epochs: usize) -> NerTrainerConfig {
        let mut cfg = NerTrainerConfig::new("en");
        cfg.word_emb_dim = 6;
        cfg.char = true;
        cfg.char_emb_dim = 6;
        cfg.char_hidden_dim = 8;
        cfg.hidden_dim = 12;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg.locked_dropout = 0.0;
        cfg.batch_size = 2;
        cfg.max_batch_words = 0;
        cfg.optimizer = OptimizerConfig::new("adam", 0.05);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(42)
            .with_monitor("entity_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    }

    #[test]
    fn ner_trainer_types_are_send_and_sync() {
        assert_send_sync::<NerTagScheme>();
        assert_send_sync::<NerTrainerConfig>();
        assert_send_sync::<NerSentenceSample>();
        assert_send_sync::<NerDataset>();
        assert_send_sync::<NerBatch>();
        assert_send_sync::<NerBatcher>();
        assert_send_sync::<NerTrainer>();
        assert_send_sync::<NerTrainingReport>();
    }

    #[test]
    fn ner_single_and_multi_col_train_resume_and_processor_load() {
        let doc = sample_ner_document(true);
        let dir_full = temp_dir("full");
        let dir_part = temp_dir("part");

        let cfg_full = tiny_ner_config(4);
        let trainer = NerTrainer::new(cfg_full).unwrap();
        let (model_full, rep_full) = trainer.train(&doc, Some(&doc), Some(&dir_full)).unwrap();
        assert_eq!(rep_full.num_tag_columns, 2);
        assert!(rep_full.best_entity_f1.is_some());
        let first_loss = rep_full.training.history[0].train_loss;
        let last_loss = rep_full.training.history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss,
            "expected NER loss decrease: {first_loss} -> {last_loss}"
        );

        // Interrupt after 2 epochs and resume to epoch 4: bit-identical trajectory.
        let cfg_part = tiny_ner_config(2);
        let trainer_part = NerTrainer::new(cfg_part).unwrap();
        let (_m_p, rep_p) = trainer_part
            .train(&doc, Some(&doc), Some(&dir_part))
            .unwrap();
        assert_eq!(rep_p.training.history.len(), 2);
        let snap = dir_part.join("checkpoints").join("epoch_000002");
        assert!(snap.is_dir());

        let trainer_res = NerTrainer::new(tiny_ner_config(4)).unwrap();
        let (_m_r, rep_res) = trainer_res
            .train_or_resume(&doc, Some(&doc), Some(&dir_part), Some(&snap))
            .unwrap();
        assert_eq!(rep_res.training.history.len(), 2);
        for (a, b) in rep_full.training.history[2..]
            .iter()
            .zip(rep_res.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        // Load best/ bundle directly into NerProcessor and run inference.
        let best_dir = rep_full.best_bundle_dir.as_ref().unwrap();
        let loaded = NerModel::load(
            best_dir,
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(loaded.config().hidden_dim, model_full.config().hidden_dim);
        let proc = NerProcessor::new(Arc::new(loaded));
        let mut infer_doc = sample_ner_document(false);
        for sent in infer_doc.sentences_mut() {
            for tok in sent.tokens_mut() {
                tok.set_ner(None);
            }
        }
        proc.process(&mut infer_doc).unwrap();
        for sent in infer_doc.sentences() {
            for tok in sent.tokens() {
                assert!(tok.ner().is_some());
            }
        }

        let _ = std::fs::remove_dir_all(&dir_full);
        let _ = std::fs::remove_dir_all(&dir_part);
    }

    #[test]
    fn ner_pretrain_charlm_and_lora_training_with_companion_bundle() {
        let doc = sample_ner_document(false);
        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(99);

        let pt_vocab = Vocab::from_units(
            [
                "alice", "smith", "visited", "paris", "bob", "lives", "in", "london",
            ],
            "en",
            false,
        );
        let pt_mat = Tensor::ones([pt_vocab.len(), 6], DType::F32, &dev).unwrap();
        let pretrain = Arc::new(Pretrain::from_parts(pt_vocab, pt_mat).unwrap());

        let cv = CharVocab::build_from_texts(
            ["Alice", "Smith", "visited", "Paris", "Bob", "London", " "],
            "en",
            0,
            false,
        );
        let fwd_store = ParamStore::new(dev.clone(), DType::F32);
        let bwd_store = ParamStore::new(dev.clone(), DType::F32);
        let fwd_clm = Arc::new(
            CharLm::new(
                &fwd_store.scope(""),
                CharLmConfig::new(cv.len(), 6, 8)
                    .with_dropout(0.2)
                    .with_direction(CharLmDirection::Forward),
                cv.clone(),
                &mut rng,
            )
            .unwrap(),
        );
        let bwd_clm = Arc::new(
            CharLm::new(
                &bwd_store.scope(""),
                CharLmConfig::new(cv.len(), 6, 8)
                    .with_dropout(0.2)
                    .with_direction(CharLmDirection::Backward),
                cv,
                &mut rng,
            )
            .unwrap(),
        );

        let hf_dir = temp_dir("hf");
        let cfg_json = r#"{
            "model_type": "bert",
            "vocab_size": 16,
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "pad_token_id": 0,
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0
        }"#;
        std::fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
        let tok_json = r#"{
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                    "alice": 4, "smith": 5, "paris": 6, "bob": 7, "london": 8
                }
            },
            "post_processor": {
                "type": "BertProcessing",
                "cls": ["[CLS]", 1],
                "sep": ["[SEP]", 2]
            }
        }"#;
        std::fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();
        let hf_store = ParamStore::new(dev.clone(), DType::F32);
        let tcfg = TransformerConfig::new(16, 8, 1, 2, 16, 32)
            .with_type_vocab_size(2)
            .with_pad_token_id(0)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        let _enc = TransformerEncoder::new(&hf_store.scope(""), tcfg, &mut rng).unwrap();
        save_safetensors(
            hf_dir.join("model.safetensors"),
            &hf_store.export_tensors().unwrap(),
            &CheckpointMetadata::new(),
        )
        .unwrap();

        let out_dir = temp_dir("lora_out");
        let mut cfg = tiny_ner_config(2)
            .with_bert_model_dir(&hf_dir, Some(1))
            .with_lora(
                LoraConfig::new(2, 4.0)
                    .with_dropout(0.0)
                    .with_target_modules(["query", "value"]),
                0.5,
            );
        cfg.emb_finetune_known_only = true;

        let trainer = NerTrainer::new(cfg)
            .unwrap()
            .with_pretrain(Arc::clone(&pretrain))
            .with_charlms(Arc::clone(&fwd_clm), Arc::clone(&bwd_clm));
        let (_model, rep) = trainer.train(&doc, Some(&doc), Some(&out_dir)).unwrap();
        assert!(rep.lora_enabled);
        let best_dir = rep.best_bundle_dir.as_ref().unwrap();
        assert!(best_dir.join("bert_lora.safetensors").is_file());

        let _ = std::fs::remove_dir_all(&hf_dir);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn ner_dataset_and_vocab_reject_invalid_inputs_with_e511() {
        let empty = Document::new(Vec::new());
        assert_eq!(
            NerDataset::from_document(&empty, NerTagScheme::Bioes)
                .unwrap_err()
                .code(),
            "E511"
        );
        assert_eq!(
            normalize_ner_tag_column(&["X-PER".to_string()], NerTagScheme::Bioes)
                .unwrap_err()
                .code(),
            "E511"
        );
        let sample =
            NerSentenceSample::single_column(vec!["Alice".to_string()], vec!["S-PER".to_string()])
                .unwrap();
        assert_eq!(
            build_ner_vocab(&[sample], "en", None, None, true, false, 1, true)
                .unwrap_err()
                .code(),
            "E511"
        );
    }
}
