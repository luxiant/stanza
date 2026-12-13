//! Document-level neural coreference resolution trainer (`CorefTrainer`, `DQ-234`).
//!
//! Aligns with `stanza/models/coref/{coref_model,model,config}.py` and layer-6 `CorefModel`:
//! - Builds strictly document-isolated [`CorefDataset`] from layer-2 `Document`s (`Sentence::words()`,
//!   `Sentence::speaker()`, `Document::coref()`, excluding `empty_words`) or explicit document-span
//!   clusters, computing head words via [`CorefHeadStrategy`] (`DependencyOrFirst` default,
//!   `FirstWord`, `LastWord`) and dataset mean mention count `avg_spans` (clamped `>= 1.0`).
//! - Strictly rejects empty corpora, zero-word documents, out-of-bounds spans, inverted spans,
//!   and cross-sentence spans with `StanzaError::Dataset` (`E511`).
//! - Supports both contextual encoding paths:
//!   - Path A: local `HfSubwordTokenizer` + `embed_subwords` (`use_subword_tokenizer = true`).
//!   - Path B: sentence-boundary `embed_sentences` 1:1 mapping (`use_subword_tokenizer = false`
//!     or absent `tokenizer.json`).
//! - Supports both frozen backbones (wrapped in `FrozenEvalEmbedder`) and PEFT `'bert_lora'`
//!   differential fine-tuning (`lr * bert_learning_rate`) via auxiliary `ParamStore`, saving
//!   `best/` bundles (+ `best/bert_lora.safetensors`) immediately loadable by `CorefProcessor`.

// DD:DQ-234 — Implements CorefTrainer with document-isolated dataset, CorefHeadStrategy, dual HF/embed_sentences paths, LoRA aux training, and CoNLL-2012 evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::Document;
use stanza_doc::doc::CorefWordIndex;
use stanza_infra::{Result, StanzaError};
use stanza_models::bridge::load_transformer_embedder;
use stanza_models::coref::{
    CorefConfig, CorefDocInput, CorefGoldAnnotation, CorefModel, DEFAULT_A_SCORING_BATCH_SIZE,
    DEFAULT_BCE_LOSS_WEIGHT, DEFAULT_BERT_WINDOW_SIZE, DEFAULT_DROPOUT_RATE,
    DEFAULT_EMBEDDING_SIZE, DEFAULT_HIDDEN_SIZE, DEFAULT_MAX_SPAN_LEN, DEFAULT_N_HIDDEN_LAYERS,
    DEFAULT_ROUGH_K, DEFAULT_SP_CONV_CHANNELS, DEFAULT_SP_EMBEDDING_SIZE, DEFAULT_SP_HIDDEN_SIZE,
};
use stanza_models::subword::HfSubwordTokenizer;
use stanza_nn::{
    Checkpoint, CheckpointValue, ComputeDevice, ContextualEmbedder, DeterministicRng,
    ExecutionMode, LoraConfig, ParamStore, Tensor,
};

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::coref::{
    CorefEvalOptions, CorefEvalReport, CorefSpanKey, evaluate_coref_clusters_with_options,
};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lora_contextual_embedder, build_lr_scheduler,
    build_optimizer, build_training_engine, export_lora_checkpoint, resolve_compute_device,
    wrap_frozen_contextual_embedder,
};

/// Validation metric monitored by [`CorefTrainer`] (`DQ-234`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CorefDevMetric {
    /// Official CoNLL-2012 average F1 (`(MUC + B³ + CEAF-e) / 3`, default).
    #[default]
    ConllF1,
    /// Link-based Entity-Aware (LEA) F1.
    LeaF1,
    /// Mention detection F1.
    MentionF1,
}

impl CorefDevMetric {
    /// Returns the metric key recorded in epoch validation maps.
    pub const fn key(&self) -> &'static str {
        match self {
            Self::ConllF1 => "conll_f1",
            Self::LeaF1 => "lea_f1",
            Self::MentionF1 => "mention_f1",
        }
    }
}

/// Strategy for selecting the head word of each gold mention span (`STOP-0` branch `4-A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CorefHeadStrategy {
    /// Selects the first word in the span whose dependency `head` points outside the span
    /// (or root `head == 0`), falling back to the first word when unparsed or no external head
    /// exists (default).
    #[default]
    DependencyOrFirst,
    /// Always selects the first word (`start`) of each span.
    FirstWord,
    /// Always selects the last word (`end - 1`) of each span.
    LastWord,
}

/// Configuration for [`CorefTrainer`] (`DQ-234`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CorefTrainerConfig {
    /// Local Hugging Face Transformer directory (optional when injected via
    /// [`CorefTrainer::with_contextual_embedder`]).
    pub bert_model_dir: Option<PathBuf>,
    /// When `true` (default), loads `tokenizer.json` (Path A `HfSubwordTokenizer` +
    /// `embed_subwords`) if present; when `false`, forces Path B (`embed_sentences`).
    pub use_subword_tokenizer: bool,
    /// Maximum subword/word window length per transformer pass (default `512`).
    pub bert_window_size: usize,
    /// Pairwise distance/speaker/genre embedding dimension (default `20`).
    pub embedding_size: usize,
    /// Span predictor relative-distance embedding dimension (default `64`).
    pub sp_embedding_size: usize,
    /// Span predictor intermediate FFNN hidden dimension (default `256`).
    pub sp_hidden_size: usize,
    /// Span predictor conv input channel dimension (default `64`).
    pub sp_conv_in_channels: usize,
    /// Candidate words scored per batch in `AnaphoricityScorer` (default `512`).
    pub a_scoring_batch_size: usize,
    /// Hidden width of `AnaphoricityScorer` FFNN layers (default `1024`).
    pub hidden_size: usize,
    /// Number of hidden layers in `AnaphoricityScorer` (default `1`).
    pub n_hidden_layers: usize,
    /// Maximum span length (default `64`).
    pub max_span_len: usize,
    /// Top-`k` antecedents retained by `RoughScorer` (default `50`).
    pub rough_k: usize,
    /// Include speaker-equality features alongside distance buckets (default `true`).
    pub full_pairwise: bool,
    /// Predict singleton clusters via `a_scorer.start_map` (default `true`).
    pub singletons: bool,
    /// Treat first occurrences of multi-mention clusters as singleton starts during training (default `true`).
    pub clusters_starts_are_singletons: bool,
    /// Dropout probability across `we`, `rough_scorer`, `pw`, `a_scorer` (default `0.3`).
    pub dropout_rate: f64,
    /// Weight of BCE term in `CorefLoss = NLML + bce_loss_weight * BCE` (default `0.5`).
    pub bce_loss_weight: f64,
    /// Train `zeros_predictor` with focal loss when zero-anaphora labels are supplied (default `false`).
    pub use_zeros: bool,
    /// Strategy used to derive head words for gold mention spans (default [`CorefHeadStrategy::DependencyOrFirst`]).
    pub head_strategy: CorefHeadStrategy,
    /// Optional PEFT `'bert_lora'` adapter configuration for differential fine-tuning.
    pub lora: Option<LoraConfig>,
    /// Multiplier applied to base optimizer LR for `'bert_lora'` parameters (default `0.1`).
    pub bert_learning_rate: f64,
    /// Validation metric tracked for best checkpoint selection (default [`CorefDevMetric::ConllF1`]).
    pub dev_metric: CorefDevMetric,
    /// CoNLL-2012 evaluation options applied to validation splits.
    pub eval_options: CorefEvalOptions,
    /// Optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Learning-rate scheduler configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Core training engine configuration (default monitor `"conll_f1"`, maximize).
    pub training: TrainingConfig,
    /// Checkpointing retention strategy.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Target compute device specification (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for CorefTrainerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl CorefTrainerConfig {
    /// Creates a [`CorefTrainerConfig`] populated with Stanza-aligned defaults.
    pub fn new() -> Self {
        Self {
            bert_model_dir: None,
            use_subword_tokenizer: true,
            bert_window_size: DEFAULT_BERT_WINDOW_SIZE,
            embedding_size: DEFAULT_EMBEDDING_SIZE,
            sp_embedding_size: DEFAULT_SP_EMBEDDING_SIZE,
            sp_hidden_size: DEFAULT_SP_HIDDEN_SIZE,
            sp_conv_in_channels: DEFAULT_SP_CONV_CHANNELS,
            a_scoring_batch_size: DEFAULT_A_SCORING_BATCH_SIZE,
            hidden_size: DEFAULT_HIDDEN_SIZE,
            n_hidden_layers: DEFAULT_N_HIDDEN_LAYERS,
            max_span_len: DEFAULT_MAX_SPAN_LEN,
            rough_k: DEFAULT_ROUGH_K,
            full_pairwise: true,
            singletons: true,
            clusters_starts_are_singletons: true,
            dropout_rate: DEFAULT_DROPOUT_RATE,
            bce_loss_weight: DEFAULT_BCE_LOSS_WEIGHT,
            use_zeros: false,
            head_strategy: CorefHeadStrategy::DependencyOrFirst,
            lora: None,
            bert_learning_rate: 0.1,
            dev_metric: CorefDevMetric::ConllF1,
            eval_options: CorefEvalOptions::new(),
            optimizer: OptimizerConfig::new("adamw", 3e-4),
            lr_schedule: LrScheduleConfig::Constant,
            training: TrainingConfig::new(10).with_monitor("conll_f1", MetricDirection::Maximize),
            checkpoint_strategy: CheckpointingStrategy::KeepLastN { keep_last: 2 },
            device: "cpu".to_string(),
        }
    }

    /// Builds a layer-6 [`CorefConfig`] from this trainer configuration.
    pub fn to_model_config(&self, bert_model_name: String) -> CorefConfig {
        let mut cfg = CorefConfig::new();
        cfg.bert_model = bert_model_name;
        cfg.bert_window_size = self.bert_window_size;
        cfg.embedding_size = self.embedding_size;
        cfg.sp_embedding_size = self.sp_embedding_size;
        cfg.sp_hidden_size = self.sp_hidden_size;
        cfg.sp_conv_in_channels = self.sp_conv_in_channels;
        cfg.a_scoring_batch_size = self.a_scoring_batch_size;
        cfg.hidden_size = self.hidden_size;
        cfg.n_hidden_layers = self.n_hidden_layers;
        cfg.max_span_len = self.max_span_len;
        cfg.rough_k = self.rough_k;
        cfg.full_pairwise = self.full_pairwise;
        cfg.singletons = self.singletons;
        cfg.clusters_starts_are_singletons = self.clusters_starts_are_singletons;
        cfg.dropout_rate = self.dropout_rate;
        cfg.bce_loss_weight = self.bce_loss_weight;
        cfg.use_zeros = self.use_zeros;
        cfg.lora = self.lora.is_some();
        cfg
    }

    /// Validates trainer hyperparameters and underlying [`CorefConfig`] invariants.
    pub fn validate(&self) -> Result<()> {
        if !self.bert_learning_rate.is_finite() || self.bert_learning_rate <= 0.0 {
            return Err(StanzaError::training(format!(
                "CorefTrainerConfig.bert_learning_rate must be positive and finite, got {}",
                self.bert_learning_rate
            )));
        }
        if self.lora.is_some() && self.bert_model_dir.is_none() {
            return Err(StanzaError::training(
                "CorefTrainerConfig.lora requires bert_model_dir to be set",
            ));
        }
        let bert_name = match self.bert_model_dir.as_ref() {
            Some(p) => p.to_string_lossy().into_owned(),
            None => String::new(),
        };
        self.to_model_config(bert_name).validate()?;
        self.training.validate()?;
        Ok(())
    }
}

/// Validated single-document coreference training/validation sample (`DQ-234`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorefDocumentSample {
    /// Document word sequence, sentence indices, and speakers (regular words only; `empty_words` excluded).
    pub input: CorefDocInput,
    /// Gold word-head clusters and `(head, start, end_exclusive)` spans for [`CorefModel::forward_loss`].
    pub gold: CorefGoldAnnotation,
    /// Gold document-level half-open `(start, end_exclusive)` span clusters aligned with [`Self::input`].
    pub span_clusters: Vec<Vec<(usize, usize)>>,
}

impl CorefDocumentSample {
    /// Extracts a validated [`CorefDocumentSample`] from a layer-2 [`Document`].
    ///
    /// Uses regular [`stanza_doc::Sentence::words`] only (`empty_words` excluded) and applies
    /// `head_strategy` to select each mention's head word. Rejects zero-word documents and
    /// out-of-bounds or inverted mention spans with `StanzaError::Dataset` (`E511`).
    pub fn from_document(doc: &Document, head_strategy: CorefHeadStrategy) -> Result<Self> {
        let mut cased_words: Vec<String> = Vec::new();
        let mut sent_id: Vec<usize> = Vec::new();
        let mut speaker: Vec<String> = Vec::new();
        let mut sent_ranges: Vec<(usize, usize)> = Vec::with_capacity(doc.sentences().len());
        let mut sent_dep_heads: Vec<Vec<Option<u32>>> = Vec::with_capacity(doc.sentences().len());

        for (s_idx, sentence) in doc.sentences().iter().enumerate() {
            let start = cased_words.len();
            let spk = sentence.speaker().unwrap_or("_");
            let mut dep_heads = Vec::new();
            for word in sentence.words() {
                cased_words.push(word.text().to_string());
                sent_id.push(s_idx);
                speaker.push(spk.to_string());
                dep_heads.push(word.head());
            }
            let end = cased_words.len();
            sent_ranges.push((start, end));
            sent_dep_heads.push(dep_heads);
        }

        if cased_words.is_empty() {
            return Err(StanzaError::dataset(
                "cannot build CorefDocumentSample from a zero-word document",
            ));
        }

        let document_id = doc
            .sentences()
            .first()
            .and_then(|s| s.doc_id())
            .unwrap_or("doc")
            .to_string();
        let input = CorefDocInput {
            document_id,
            cased_words,
            sent_id,
            speaker,
        };

        let mut span_clusters: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut word_clusters: Vec<Vec<usize>> = Vec::new();
        let mut head_to_span_map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();

        for chain in doc.coref() {
            let mut spans = Vec::new();
            let mut heads = Vec::new();
            for mention in chain.mentions() {
                let s_idx = mention.sentence();
                let Some(&(doc_sent_start, doc_sent_end)) = sent_ranges.get(s_idx) else {
                    return Err(StanzaError::dataset(format!(
                        "coref mention sentence index {s_idx} out of bounds ({} sentences)",
                        sent_ranges.len()
                    )));
                };
                let sent_len = doc_sent_end - doc_sent_start;
                let (local_start, local_end) = match (mention.start_word(), mention.end_word()) {
                    (CorefWordIndex::Word(s), CorefWordIndex::Word(e)) => (s, e),
                    // Skip zero-anaphora empty-node mentions in regular word-level span extraction.
                    _ => continue,
                };
                if local_start >= local_end || local_end > sent_len {
                    return Err(StanzaError::dataset(format!(
                        "invalid coref mention span [{local_start}, {local_end}) in sentence {s_idx} (len={sent_len})"
                    )));
                }
                let doc_start = doc_sent_start + local_start;
                let doc_end = doc_sent_start + local_end;
                let head_local = select_span_head_local(
                    local_start,
                    local_end,
                    &sent_dep_heads[s_idx],
                    head_strategy,
                );
                let doc_head = doc_sent_start + head_local;

                spans.push((doc_start, doc_end));
                heads.push(doc_head);
                head_to_span_map
                    .entry(doc_head)
                    .or_insert((doc_start, doc_end));
            }
            if !spans.is_empty() {
                spans.sort_unstable();
                spans.dedup();
                heads.sort_unstable();
                heads.dedup();
                span_clusters.push(spans);
                word_clusters.push(heads);
            }
        }

        let head2span: Vec<(usize, usize, usize)> = head_to_span_map
            .into_iter()
            .map(|(h, (s, e))| (h, s, e))
            .collect();

        Ok(Self {
            input,
            gold: CorefGoldAnnotation {
                word_clusters,
                head2span,
                is_zero: None,
            },
            span_clusters,
        })
    }

    /// Builds a validated [`CorefDocumentSample`] from explicit [`CorefDocInput`] and document-level
    /// half-open `(start, end_exclusive)` span clusters.
    ///
    /// Rejects zero-word documents, malformed inputs, inverted spans, out-of-bounds spans, and
    /// cross-sentence spans with `StanzaError::Dataset` (`E511`).
    pub fn from_clusters(
        input: CorefDocInput,
        span_clusters: Vec<Vec<(usize, usize)>>,
        head_strategy: CorefHeadStrategy,
    ) -> Result<Self> {
        input
            .validate()
            .map_err(|err| StanzaError::dataset(format!("invalid CorefDocInput: {err}")))?;
        if input.is_empty() {
            return Err(StanzaError::dataset(
                "cannot build CorefDocumentSample from a zero-word CorefDocInput",
            ));
        }

        let n_words = input.cased_words.len();
        let mut normalized_spans: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut word_clusters: Vec<Vec<usize>> = Vec::new();
        let mut head_to_span_map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();

        for cluster in span_clusters {
            if cluster.is_empty() {
                continue;
            }
            let mut spans = Vec::with_capacity(cluster.len());
            let mut heads = Vec::with_capacity(cluster.len());
            for (start, end) in cluster {
                if start >= end || end > n_words {
                    return Err(StanzaError::dataset(format!(
                        "invalid coref span [{start}, {end}) for document of {n_words} words"
                    )));
                }
                if input.sent_id[start] != input.sent_id[end - 1] {
                    return Err(StanzaError::dataset(format!(
                        "coref span [{start}, {end}) crosses sentence boundary ({} != {})",
                        input.sent_id[start],
                        input.sent_id[end - 1]
                    )));
                }
                let head = match head_strategy {
                    CorefHeadStrategy::DependencyOrFirst | CorefHeadStrategy::FirstWord => start,
                    CorefHeadStrategy::LastWord => end - 1,
                };
                spans.push((start, end));
                heads.push(head);
                head_to_span_map.entry(head).or_insert((start, end));
            }
            spans.sort_unstable();
            spans.dedup();
            heads.sort_unstable();
            heads.dedup();
            normalized_spans.push(spans);
            word_clusters.push(heads);
        }

        let head2span: Vec<(usize, usize, usize)> = head_to_span_map
            .into_iter()
            .map(|(h, (s, e))| (h, s, e))
            .collect();

        Ok(Self {
            input,
            gold: CorefGoldAnnotation {
                word_clusters,
                head2span,
                is_zero: None,
            },
            span_clusters: normalized_spans,
        })
    }

    /// Converts document-level half-open spans into [`CorefSpanKey`] clusters for
    /// [`evaluate_coref_clusters_with_options`].
    pub fn spans_to_eval_keys(&self, clusters: &[Vec<(usize, usize)>]) -> Vec<Vec<CorefSpanKey>> {
        let mut sent_starts: BTreeMap<usize, usize> = BTreeMap::new();
        for (doc_idx, &s_id) in self.input.sent_id.iter().enumerate() {
            sent_starts.entry(s_id).or_insert(doc_idx);
        }
        clusters
            .iter()
            .map(|cluster| {
                cluster
                    .iter()
                    .filter_map(|&(start, end)| {
                        let s_id = *self.input.sent_id.get(start)?;
                        let s_start = *sent_starts.get(&s_id)?;
                        if start >= s_start && end > start {
                            Some(CorefSpanKey::span(s_id, start - s_start, end - s_start))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .filter(|c: &Vec<CorefSpanKey>| !c.is_empty())
            .collect()
    }
}

fn select_span_head_local(
    local_start: usize,
    local_end: usize,
    dep_heads: &[Option<u32>],
    strategy: CorefHeadStrategy,
) -> usize {
    match strategy {
        CorefHeadStrategy::FirstWord => local_start,
        CorefHeadStrategy::LastWord => local_end - 1,
        CorefHeadStrategy::DependencyOrFirst => {
            for idx in local_start..local_end {
                if let Some(Some(head_1based)) = dep_heads.get(idx) {
                    if *head_1based == 0 {
                        return idx;
                    }
                    let head_0based = (*head_1based - 1) as usize;
                    if head_0based < local_start || head_0based >= local_end {
                        return idx;
                    }
                }
            }
            local_start
        }
    }
}

/// Strictly document-isolated dataset of [`CorefDocumentSample`] items (`DQ-234`).
#[derive(Debug, Clone)]
pub struct CorefDataset {
    samples: Vec<CorefDocumentSample>,
    avg_spans: f64,
}

impl CorefDataset {
    /// Builds a [`CorefDataset`] from layer-2 [`Document`]s.
    pub fn from_documents(docs: &[Document], head_strategy: CorefHeadStrategy) -> Result<Self> {
        if docs.is_empty() {
            return Err(StanzaError::dataset(
                "cannot build CorefDataset from an empty document slice",
            ));
        }
        let samples: Vec<CorefDocumentSample> = docs
            .iter()
            .map(|d| CorefDocumentSample::from_document(d, head_strategy))
            .collect::<Result<Vec<_>>>()?;
        Self::from_samples(samples)
    }

    /// Builds a [`CorefDataset`] from pre-validated [`CorefDocumentSample`]s and computes
    /// dataset `avg_spans` (clamped to `>= 1.0`).
    pub fn from_samples(samples: Vec<CorefDocumentSample>) -> Result<Self> {
        if samples.is_empty() {
            return Err(StanzaError::dataset(
                "cannot build CorefDataset from empty samples",
            ));
        }
        let total_spans: usize = samples.iter().map(|s| s.gold.head2span.len()).sum();
        let avg_spans = ((total_spans as f64) / (samples.len() as f64)).max(1.0);
        Ok(Self { samples, avg_spans })
    }

    /// Returns all document samples in dataset order.
    pub fn samples(&self) -> &[CorefDocumentSample] {
        &self.samples
    }

    /// Returns the dataset mean gold mention span count per document (clamped to `>= 1.0`).
    pub const fn avg_spans(&self) -> f64 {
        self.avg_spans
    }
}

impl Dataset<CorefDocumentSample> for CorefDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<CorefDocumentSample> {
        self.samples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "CorefDataset index {index} out of bounds (len={})",
                self.samples.len()
            ))
        })
    }
}

/// Document-isolated batch passed to [`CorefModel::forward_loss`] (one or more isolated documents).
#[derive(Debug, Clone)]
pub struct CorefBatch {
    /// Isolated document samples in the batch.
    pub samples: Vec<CorefDocumentSample>,
}

/// Batches [`CorefDocumentSample`] items without ever concatenating words across document boundaries.
#[derive(Debug, Default, Clone, Copy)]
pub struct CorefBatcher;

impl Batcher<CorefDocumentSample, CorefBatch> for CorefBatcher {
    fn batch(
        &self,
        items: Vec<CorefDocumentSample>,
        _device: &ComputeDevice,
    ) -> Result<CorefBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset(
                "cannot batch empty coref document slice",
            ));
        }
        Ok(CorefBatch { samples: items })
    }
}

struct TrainableCoref {
    model: Arc<CorefModel>,
    lora_store: Option<ParamStore>,
    lora_config: Option<LoraConfig>,
    bert_model_meta: Option<String>,
    avg_spans: f64,
    eval_options: CorefEvalOptions,
}

impl TrainableModel for TrainableCoref {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "coref"
    }

    fn aux_param_store(&self) -> Option<&ParamStore> {
        self.lora_store.as_ref()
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

    fn export_aux_checkpoint(&self) -> Result<Option<Checkpoint>> {
        match (&self.lora_store, &self.lora_config) {
            (Some(store), Some(cfg)) => Ok(Some(export_lora_checkpoint(store, cfg)?)),
            _ => Ok(None),
        }
    }

    fn load_checkpoint(&self, checkpoint: &Checkpoint) -> Result<()> {
        let valid_keys: BTreeSet<String> = self
            .model
            .param_store()
            .named_params()?
            .keys()
            .cloned()
            .collect();
        let mut filtered = BTreeMap::new();
        for (k, v) in &checkpoint.tensors {
            if valid_keys.contains(k) {
                filtered.insert(k.clone(), v.clone());
            }
        }
        let report = self.model.param_store().load_tensors(&filtered, false)?;
        if !report.missing_keys.is_empty() {
            return Err(StanzaError::training(format!(
                "coref resume checkpoint missing parameters: {:?}",
                report.missing_keys
            )));
        }
        Ok(())
    }
}

impl TrainStep<CorefBatch> for TrainableCoref {
    fn train_step(
        &self,
        batch: &CorefBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut fallback = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback,
        };
        let mut total_loss: Option<Tensor> = None;
        for sample in &batch.samples {
            let doc_loss =
                self.model
                    .forward_loss(&sample.input, &sample.gold, self.avg_spans, step_rng)?;
            total_loss = Some(match total_loss {
                None => doc_loss,
                Some(acc) => acc.add(&doc_loss)?,
            });
        }
        let sum = total_loss
            .ok_or_else(|| StanzaError::training("CorefBatch contained zero documents"))?;
        let loss = if batch.samples.len() == 1 {
            sum
        } else {
            let denom = Tensor::scalar_f32(batch.samples.len() as f32, self.model.device())?;
            sum.div(&denom)?
        };
        Ok(TrainStepOutput::new(loss, batch.samples.len()))
    }
}

impl EvalStep<CorefBatch> for TrainableCoref {
    fn eval_step(&self, batch: &CorefBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let mut loss_sum = 0.0f64;
        let mut gold_docs: Vec<Vec<Vec<CorefSpanKey>>> = Vec::with_capacity(batch.samples.len());
        let mut pred_docs: Vec<Vec<Vec<CorefSpanKey>>> = Vec::with_capacity(batch.samples.len());

        for sample in &batch.samples {
            let doc_loss = self.model.forward_loss(
                &sample.input,
                &sample.gold,
                self.avg_spans,
                &mut eval_rng,
            )?;
            loss_sum += EvalStepOutput::from_loss_tensor(&doc_loss, 1)?.loss;
            let pred_spans = self.model.predict_clusters(&sample.input)?;
            gold_docs.push(sample.spans_to_eval_keys(&sample.span_clusters));
            pred_docs.push(sample.spans_to_eval_keys(&pred_spans));
        }

        let avg_loss = if batch.samples.is_empty() {
            0.0
        } else {
            loss_sum / (batch.samples.len() as f64)
        };
        let report =
            evaluate_coref_clusters_with_options(&gold_docs, &pred_docs, &self.eval_options)?;
        Ok(EvalStepOutput::new(avg_loss, batch.samples.len())
            .with_metric("conll_f1", report.conll_f1)
            .with_metric("muc_f1", report.muc.f1)
            .with_metric("b_cubed_f1", report.b_cubed.f1)
            .with_metric("ceaf_e_f1", report.ceaf_e.f1)
            .with_metric("lea_f1", report.lea.f1)
            .with_metric("mention_f1", report.mention_detection.f1))
    }
}

/// Summary report returned after [`CorefTrainer`] completes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CorefTrainingReport {
    /// Core engine training history and status.
    pub training: TrainingReport,
    /// Monitored validation metric kind.
    pub dev_metric: CorefDevMetric,
    /// Best monitored validation metric value (when validation data was supplied).
    pub best_score: Option<f64>,
    /// Final validation [`CorefEvalReport`] computed with the returned model.
    pub final_eval: Option<CorefEvalReport>,
    /// Number of training documents processed.
    pub num_train_docs: usize,
    /// Mean gold mention count per training document (`>= 1.0`).
    pub avg_spans: f64,
    /// `true` when Path A (`HfSubwordTokenizer` + `embed_subwords`) was active; `false` for Path B.
    pub used_subword_tokenizer: bool,
    /// Path to the saved `best/` canonical `safetensors` bundle directory, if persisted.
    pub best_bundle_dir: Option<PathBuf>,
    /// Path to companion `best/bert_lora.safetensors` when LoRA was enabled and persisted.
    pub lora_bundle_path: Option<PathBuf>,
}

/// High-level trainer orchestrating [`CorefModel`] training, validation, and bundle export
/// (`DQ-234`).
#[derive(Clone)]
pub struct CorefTrainer {
    config: CorefTrainerConfig,
    contextual_embedder: Option<Arc<dyn ContextualEmbedder>>,
    subword_tokenizer: Option<Arc<HfSubwordTokenizer>>,
}

impl std::fmt::Debug for CorefTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CorefTrainer")
            .field("config", &self.config)
            .field(
                "has_contextual_embedder",
                &self.contextual_embedder.is_some(),
            )
            .field("has_subword_tokenizer", &self.subword_tokenizer.is_some())
            .finish()
    }
}

impl CorefTrainer {
    /// Creates a validated [`CorefTrainer`].
    pub fn new(config: CorefTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            contextual_embedder: None,
            subword_tokenizer: None,
        })
    }

    /// Attaches an in-memory [`ContextualEmbedder`] (automatically wrapped in
    /// [`crate::trainers::FrozenEvalEmbedder`] when LoRA is not configured).
    pub fn with_contextual_embedder(mut self, embedder: Arc<dyn ContextualEmbedder>) -> Self {
        self.contextual_embedder = Some(embedder);
        self
    }

    /// Attaches an in-memory [`HfSubwordTokenizer`] for Path A contextual encoding.
    pub fn with_subword_tokenizer(mut self, tokenizer: Arc<HfSubwordTokenizer>) -> Self {
        self.subword_tokenizer = Some(tokenizer);
        self
    }

    /// Returns a reference to the active [`CorefTrainerConfig`].
    pub const fn config(&self) -> &CorefTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`CorefModel`] from annotated layer-2 [`Document`] slices.
    pub fn train(
        &self,
        train_docs: &[Document],
        dev_docs: Option<&[Document]>,
        output_dir: Option<&Path>,
    ) -> Result<(CorefModel, CorefTrainingReport)> {
        self.train_or_resume(train_docs, dev_docs, output_dir, None)
    }

    /// Trains or resumes a [`CorefModel`] from annotated layer-2 [`Document`] slices.
    pub fn train_or_resume(
        &self,
        train_docs: &[Document],
        dev_docs: Option<&[Document]>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(CorefModel, CorefTrainingReport)> {
        let train_ds = CorefDataset::from_documents(train_docs, self.config.head_strategy)?;
        let dev_samples = match dev_docs {
            Some(docs) => {
                Some(CorefDataset::from_documents(docs, self.config.head_strategy)?.samples)
            }
            None => None,
        };
        self.train_samples_or_resume_with_callbacks(
            train_ds.samples,
            dev_samples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a [`CorefModel`] from pre-built [`CorefDocumentSample`] slices.
    pub fn train_samples_or_resume(
        &self,
        train_samples: Vec<CorefDocumentSample>,
        dev_samples: Option<Vec<CorefDocumentSample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(CorefModel, CorefTrainingReport)> {
        self.train_samples_or_resume_with_callbacks(
            train_samples,
            dev_samples,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a [`CorefModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_samples_or_resume_with_callbacks(
        &self,
        train_samples: Vec<CorefDocumentSample>,
        dev_samples: Option<Vec<CorefDocumentSample>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(CorefModel, CorefTrainingReport)> {
        // DD:DQ-234 — Runs document-isolated CorefModel training, CoNLL-2012 eval, and bundle export.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let train_ds = Arc::new(CorefDataset::from_samples(train_samples)?);
        let dev_ds = match dev_samples {
            Some(s) => Some(Arc::new(CorefDataset::from_samples(s)?)),
            None => None,
        };
        let avg_spans = train_ds.avg_spans();
        let num_train_docs = train_ds.len();

        struct ResolvedContextual {
            embedder: Arc<dyn ContextualEmbedder>,
            bert_model_name: String,
            lora_store: Option<ParamStore>,
            lora_config: Option<LoraConfig>,
        }
        let resolved_ctx = match (
            &self.config.bert_model_dir,
            &self.config.lora,
            &self.contextual_embedder,
        ) {
            (Some(dir), Some(lcfg), _) => {
                let (emb, lstore) = build_lora_contextual_embedder(
                    dir,
                    lcfg,
                    None,
                    &device,
                    self.config.training.seed,
                )?;
                ResolvedContextual {
                    embedder: emb,
                    bert_model_name: dir.display().to_string(),
                    lora_store: Some(lstore),
                    lora_config: Some(lcfg.clone()),
                }
            }
            (Some(dir), None, _) => {
                let raw = load_transformer_embedder(dir, None, &device)?;
                ResolvedContextual {
                    embedder: wrap_frozen_contextual_embedder(raw),
                    bert_model_name: dir.display().to_string(),
                    lora_store: None,
                    lora_config: None,
                }
            }
            (None, None, Some(emb)) => ResolvedContextual {
                embedder: wrap_frozen_contextual_embedder(Arc::clone(emb)),
                bert_model_name: emb.model_name().to_string(),
                lora_store: None,
                lora_config: None,
            },
            (None, Some(_), _) => {
                return Err(StanzaError::training(
                    "CorefTrainerConfig.lora requires bert_model_dir to be set",
                ));
            }
            (None, None, None) => {
                return Err(StanzaError::dataset(
                    "CorefTrainer requires either config.bert_model_dir or with_contextual_embedder(...)",
                ));
            }
        };
        let ResolvedContextual {
            embedder,
            bert_model_name,
            lora_store,
            lora_config,
        } = resolved_ctx;

        let tokenizer: Option<Arc<HfSubwordTokenizer>> = if !self.config.use_subword_tokenizer {
            None
        } else if let Some(ref tok) = self.subword_tokenizer {
            Some(Arc::clone(tok))
        } else if let Some(ref dir) = self.config.bert_model_dir {
            let tok_path = dir.join("tokenizer.json");
            if tok_path.is_file() {
                Some(Arc::new(HfSubwordTokenizer::from_file(&tok_path)?))
            } else {
                None
            }
        } else {
            None
        };
        let used_subword_tokenizer = tokenizer.is_some();

        let bert_model_meta = if bert_model_name.is_empty() {
            None
        } else {
            Some(bert_model_name.clone())
        };
        let model_cfg = self.config.to_model_config(bert_model_name);
        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = Arc::new(CorefModel::new(
            model_cfg,
            embedder,
            tokenizer,
            device.clone(),
            &mut init_rng,
        )?);

        let lora_enabled = lora_store.is_some();
        let trainable = TrainableCoref {
            model: Arc::clone(&model),
            lora_store,
            lora_config,
            bert_model_meta,
            avg_spans,
            eval_options: self.config.eval_options,
        };

        let mut engine_cfg = self.config.training.clone();
        engine_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if dev_ds.is_some() {
            engine_cfg.monitor_metric = self.config.dev_metric.key().to_string();
            engine_cfg.monitor_direction = MetricDirection::Maximize;
        } else {
            engine_cfg = engine_cfg.with_monitor("train_loss", MetricDirection::Minimize);
        }

        // Strict document-level isolation: batch_size = 1 document per minibatch during training.
        let train_loader_cfg = DataLoaderConfig::new(1)
            .with_shuffle(true)
            .with_seed(engine_cfg.seed);
        let train_loader =
            DataLoader::new(train_ds, CorefBatcher, train_loader_cfg, device.clone())?;

        let eval_loader_owned = match dev_ds.as_ref() {
            Some(ds) => {
                let eval_cfg = DataLoaderConfig::new(ds.len().max(1))
                    .with_shuffle(false)
                    .with_seed(engine_cfg.seed);
                Some(DataLoader::new(
                    Arc::clone(ds),
                    CorefBatcher,
                    eval_cfg,
                    device,
                )?)
            }
            None => None,
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<CorefBatch>> = eval_loader_owned
            .as_ref()
            .map(|dl| dl as &dyn EpochDataLoader<CorefBatch>);

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;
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

        let mut engine = build_training_engine(
            engine_cfg,
            output_dir,
            self.config.checkpoint_strategy,
            callbacks,
        )?;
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

        let metric_key = self.config.dev_metric.key();
        let best_score = report
            .history
            .iter()
            .filter_map(|ep| ep.eval_metrics.get(metric_key).copied())
            .reduce(f64::max);

        let final_eval = match dev_ds.as_ref() {
            Some(ds) => {
                let mut gold_docs = Vec::with_capacity(ds.len());
                let mut pred_docs = Vec::with_capacity(ds.len());
                for sample in ds.samples() {
                    let pred_spans = model.predict_clusters(&sample.input)?;
                    gold_docs.push(sample.spans_to_eval_keys(&sample.span_clusters));
                    pred_docs.push(sample.spans_to_eval_keys(&pred_spans));
                }
                Some(evaluate_coref_clusters_with_options(
                    &gold_docs,
                    &pred_docs,
                    &self.config.eval_options,
                )?)
            }
            None => None,
        };

        let best_bundle_dir = output_dir.map(|d| d.join("best"));
        let lora_bundle_path = best_bundle_dir
            .as_ref()
            .filter(|_| lora_enabled)
            .map(|d| d.join("bert_lora.safetensors"));

        drop(model);
        let final_model = Arc::try_unwrap(trainable.model).map_err(|_| {
            StanzaError::training("internal error: CorefModel Arc still shared after training")
        })?;

        Ok((
            final_model,
            CorefTrainingReport {
                training: report,
                dev_metric: self.config.dev_metric,
                best_score,
                final_eval,
                num_train_docs,
                avg_spans,
                used_subword_tokenizer,
                best_bundle_dir,
                lora_bundle_path,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_doc::{CorefChain, CorefMention, Sentence, Token, Word, WordId};
    use stanza_models::coref::CorefProcessor;
    use stanza_nn::{
        CheckpointLoadOptions, CheckpointMetadata, ComputeDevice, DType, GradClip,
        TransformerConfig, TransformerEncoder, save_safetensors,
    };
    use stanza_pipeline::Processor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COREF_TRAIN_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = COREF_TRAIN_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_coref_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn write_tiny_hf_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let cfg_json = r#"{
            "model_type": "bert",
            "vocab_size": 24,
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "pad_token_id": 0,
            "hidden_dropout_prob": 0.1,
            "attention_probs_dropout_prob": 0.1
        }"#;
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();
        let tok_json = r#"{
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                    "alice": 4, "met": 5, "bob": 6, "she": 7,
                    "smiled": 8, "he": 9, "waved": 10, "the": 11,
                    "big": 12, "cat": 13, "it": 14, "slept": 15
                }
            },
            "post_processor": { "type": "BertProcessing", "cls": ["[CLS]", 1], "sep": ["[SEP]", 2] }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev, DType::F32);
        let tcfg = TransformerConfig::new(24, 8, 1, 2, 16, 32)
            .with_type_vocab_size(2)
            .with_pad_token_id(0)
            .with_hidden_dropout_prob(0.1)
            .with_attention_probs_dropout_prob(0.1);
        let mut rng = DeterministicRng::from_u64(99);
        let _enc = TransformerEncoder::new(&store.scope(""), tcfg, &mut rng).unwrap();
        let tensors = store.export_tensors().unwrap();
        save_safetensors(
            dir.join("model.safetensors"),
            &tensors,
            &CheckpointMetadata::new(),
        )
        .unwrap();
    }

    fn make_annotated_coref_doc(with_empty_word: bool) -> Document {
        let mut s0_w1 = Word::new(WordId::single(1).unwrap(), "The");
        s0_w1.set_head(Some(2));
        let mut s0_w2 = Word::new(WordId::single(2).unwrap(), "cat");
        s0_w2.set_head(Some(3));
        let mut s0_w3 = Word::new(WordId::single(3).unwrap(), "met");
        s0_w3.set_head(Some(0));
        let mut s0_w4 = Word::new(WordId::single(4).unwrap(), "Bob");
        s0_w4.set_head(Some(3));
        let mut sent0 = Sentence::new(vec![
            Token::from_word(s0_w1).unwrap(),
            Token::from_word(s0_w2).unwrap(),
            Token::from_word(s0_w3).unwrap(),
            Token::from_word(s0_w4).unwrap(),
        ]);
        sent0.set_speaker(Some("spk1"));
        if with_empty_word {
            let ew = Word::new(WordId::empty(2, 1).unwrap(), "elided");
            sent0.empty_words_mut().push(ew);
        }

        let mut s1_w1 = Word::new(WordId::single(1).unwrap(), "It");
        s1_w1.set_head(Some(2));
        let mut s1_w2 = Word::new(WordId::single(2).unwrap(), "slept");
        s1_w2.set_head(Some(0));
        let mut sent1 = Sentence::new(vec![
            Token::from_word(s1_w1).unwrap(),
            Token::from_word(s1_w2).unwrap(),
        ]);
        sent1.set_speaker(Some("spk1"));

        let mut doc = Document::with_text(vec![sent0, sent1], "The cat met Bob It slept");
        let chain0 = CorefChain::new(
            0,
            vec![
                CorefMention::from_word_span(0, 0, 2).unwrap(),
                CorefMention::from_word_span(1, 0, 1).unwrap(),
            ],
            "The cat",
            Some(0),
        )
        .unwrap();
        doc.set_coref(vec![chain0]).unwrap();
        doc
    }

    fn tiny_coref_config(hf_dir: &Path, epochs: usize, use_subword: bool) -> CorefTrainerConfig {
        let mut cfg = CorefTrainerConfig::new();
        cfg.bert_model_dir = Some(hf_dir.to_path_buf());
        cfg.use_subword_tokenizer = use_subword;
        cfg.bert_window_size = 16;
        cfg.embedding_size = 4;
        cfg.sp_embedding_size = 4;
        cfg.sp_hidden_size = 8;
        cfg.sp_conv_in_channels = 4;
        cfg.a_scoring_batch_size = 16;
        cfg.hidden_size = 8;
        cfg.n_hidden_layers = 1;
        cfg.max_span_len = 8;
        cfg.rough_k = 4;
        cfg.dropout_rate = 0.0;
        cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(31)
            .with_monitor("conll_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    }

    #[test]
    fn coref_trainer_types_are_send_and_sync() {
        assert_send_sync::<CorefDevMetric>();
        assert_send_sync::<CorefHeadStrategy>();
        assert_send_sync::<CorefTrainerConfig>();
        assert_send_sync::<CorefDocumentSample>();
        assert_send_sync::<CorefDataset>();
        assert_send_sync::<CorefBatch>();
        assert_send_sync::<CorefBatcher>();
        assert_send_sync::<CorefTrainer>();
        assert_send_sync::<CorefTrainingReport>();
    }

    #[test]
    fn coref_path_a_train_resume_lora_and_processor_preserves_empty_words() {
        let root = temp_dir("path_a");
        let hf_dir = root.join("hf");
        write_tiny_hf_dir(&hf_dir);

        let doc = make_annotated_coref_doc(true);
        // Verify DependencyOrFirst picks "cat" (idx 1, head=3 outside [0, 2)) rather than "The" (idx 0, head=2 inside [0, 2)).
        let sample =
            CorefDocumentSample::from_document(&doc, CorefHeadStrategy::DependencyOrFirst).unwrap();
        assert_eq!(sample.gold.word_clusters, vec![vec![1, 4]]);
        assert_eq!(sample.input.cased_words.len(), 6);

        let docs = vec![doc.clone(), doc.clone()];

        // Path A full 4-epoch run
        let full_dir = root.join("full");
        let trainer_full = CorefTrainer::new(tiny_coref_config(&hf_dir, 4, true)).unwrap();
        let (_m_full, rep_full) = trainer_full
            .train(&docs, Some(&docs), Some(&full_dir))
            .unwrap();
        assert!(rep_full.used_subword_tokenizer);
        assert!(rep_full.best_score.is_some());
        assert!(rep_full.final_eval.is_some());
        assert!(rep_full.avg_spans >= 1.0);
        let first_loss = rep_full.training.history[0].train_loss;
        let last_loss = rep_full.training.history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss,
            "expected coref loss decrease: {first_loss} -> {last_loss}"
        );

        // Interrupt at epoch 2 and resume to epoch 4: exact trajectory parity
        let part_dir = root.join("part");
        let trainer_p = CorefTrainer::new(tiny_coref_config(&hf_dir, 2, true)).unwrap();
        let (_mp, _) = trainer_p
            .train(&docs, Some(&docs), Some(&part_dir))
            .unwrap();
        let snap = part_dir.join("checkpoints").join("epoch_000002");

        let trainer_r = CorefTrainer::new(tiny_coref_config(&hf_dir, 4, true)).unwrap();
        let (_mr, rep_r) = trainer_r
            .train_or_resume(&docs, Some(&docs), Some(&part_dir), Some(&snap))
            .unwrap();
        for (a, b) in rep_full.training.history[2..]
            .iter()
            .zip(rep_r.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        // Load best/ directly into CorefProcessor and verify empty_words stay untouched
        let best_dir = rep_full.best_bundle_dir.as_ref().unwrap();
        let raw_emb = load_transformer_embedder(&hf_dir, None, &ComputeDevice::cpu()).unwrap();
        let tok = Arc::new(HfSubwordTokenizer::from_file(hf_dir.join("tokenizer.json")).unwrap());
        let loaded = CorefModel::load(
            best_dir,
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            raw_emb,
            Some(tok),
        )
        .unwrap();
        let proc = CorefProcessor::new(Arc::new(loaded));
        let mut infer_doc = make_annotated_coref_doc(true);
        infer_doc.set_coref(Vec::new()).unwrap();
        proc.process(&mut infer_doc).unwrap();
        assert_eq!(infer_doc.sentences()[0].empty_words().len(), 1);
        assert_eq!(infer_doc.sentences()[0].empty_words()[0].text(), "elided");

        // Path B (embed_sentences) + LoRA companion bundle
        let lora_dir = root.join("path_b_lora");
        let mut lora_cfg = tiny_coref_config(&hf_dir, 2, false);
        lora_cfg.lora = Some(LoraConfig::new(2, 4.0).with_dropout(0.0));
        lora_cfg.bert_learning_rate = 0.5;
        let trainer_lora = CorefTrainer::new(lora_cfg).unwrap();
        let (_ml, rep_l) = trainer_lora
            .train(&docs, Some(&docs), Some(&lora_dir))
            .unwrap();
        assert!(!rep_l.used_subword_tokenizer);
        assert!(rep_l.lora_bundle_path.as_ref().unwrap().is_file());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn coref_dataset_rejects_empty_zero_word_inverted_and_oob_spans_with_e511() {
        assert_eq!(
            CorefDataset::from_documents(&[], CorefHeadStrategy::DependencyOrFirst)
                .unwrap_err()
                .code(),
            "E511"
        );
        let empty_doc = Document::with_text(Vec::new(), "");
        assert_eq!(
            CorefDocumentSample::from_document(&empty_doc, CorefHeadStrategy::FirstWord)
                .unwrap_err()
                .code(),
            "E511"
        );

        let input = CorefDocInput::from_sentences(
            "d1",
            &[
                vec!["Alice".to_string(), "ran".to_string()],
                vec!["She".to_string(), "won".to_string()],
            ],
            None,
        );
        // Inverted span
        assert_eq!(
            CorefDocumentSample::from_clusters(
                input.clone(),
                vec![vec![(1, 1)]],
                CorefHeadStrategy::FirstWord,
            )
            .unwrap_err()
            .code(),
            "E511"
        );
        // Out-of-bounds span
        assert_eq!(
            CorefDocumentSample::from_clusters(
                input.clone(),
                vec![vec![(0, 5)]],
                CorefHeadStrategy::FirstWord,
            )
            .unwrap_err()
            .code(),
            "E511"
        );
        // Cross-sentence span
        assert_eq!(
            CorefDocumentSample::from_clusters(
                input,
                vec![vec![(1, 3)]],
                CorefHeadStrategy::FirstWord,
            )
            .unwrap_err()
            .code(),
            "E511"
        );
    }
}
