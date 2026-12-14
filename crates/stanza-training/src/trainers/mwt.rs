//! Hybrid dictionary + Seq2Seq / CharacterClassifier multi-word token (MWT) expander trainer.
//!
//! Aligns with `stanza/models/mwt/{data,trainer}.py`:
//! - Extracts `(surface_token, expanded_words)` pairs from gold CoNLL-U `TokenId::Range` tokens.
//! - Rejects zero-MWT corpora with `StanzaError::Dataset` (`E511`) unless `allow_empty_mwt = true`.
//! - Builds deterministic frequency `expansion_dict` (most frequent expansion where `surface != expanded`,
//!   lexicographical tie-break) and 4-prefix `Seq2SeqVocab`.
//! - Supports all 3 model paths: `dict_only`, Seq2Seq, and `force_exact_pieces` (`CharacterClassifier`,
//!   auto-detected via `mwts_composed_of_words` when `force_exact_pieces == None`).
//! - Evaluates dev corpora with `evaluate_mwt` and CoNLL-18 `Words` F1 via `MwtProcessor`,
//!   persisting `best/` bundles immediately loadable by `MwtProcessor`.

// DD:DQ-221 — Implements MwtTrainer covering dict_only, Seq2Seq, and CharacterClassifier paths with MwtProcessor bundle parity.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::Document;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_models::common::{SEQ2SEQ_EOS_ID, SEQ2SEQ_SOS_ID, Seq2SeqVocab};
use stanza_resf_models::mwt::{MwtConfig, MwtModel, MwtProcessor};
use stanza_resf_nn::device::ComputeDevice;
use stanza_resf_nn::optim::GradClip;
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode};
use stanza_resf_nn::weights::Checkpoint;
use stanza_resf_pipeline::Processor;

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingCheckpointer, TrainingConfig, TrainingReport,
};
use crate::eval::{Conll18EvalOptions, evaluate_documents_with_options, evaluate_mwt};
use crate::prep::{AnnotationStripTarget, strip_annotations};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lr_scheduler, build_optimizer, build_training_engine,
    resolve_compute_device,
};

const DEFAULT_MWT_EMB_DIM: usize = 50;
const DEFAULT_MWT_HIDDEN_DIM: usize = 100;
const DEFAULT_MWT_SEQ2SEQ_LAYERS: usize = 1;
const DEFAULT_MWT_EXACT_LAYERS: usize = 2;
const DEFAULT_MWT_DROPOUT: f64 = 0.5;
const DEFAULT_MWT_EMB_DROPOUT: f64 = 0.5;
const DEFAULT_MWT_BATCH_SIZE: usize = 50;
const DEFAULT_MWT_LR: f64 = 1e-3;
const DEFAULT_MWT_GRAD_CLIP: f64 = 5.0;

/// Configuration for [`MwtTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MwtTrainerConfig {
    /// Language code or treebank shorthand.
    pub lang: String,
    /// Character embedding dimension (upstream default `50`).
    pub emb_dim: usize,
    /// Hidden dimension (must be positive even; upstream default `100`).
    pub hidden_dim: usize,
    /// Optional explicit BiLSTM layer count (`None` defaults to `2` for exact-pieces classifier, `1` for Seq2Seq).
    pub num_layers: Option<usize>,
    /// Inter-layer dropout probability in `[0.0, 1.0)` (upstream default `0.5`).
    pub dropout: f64,
    /// Embedding dropout probability in `[0.0, 1.0)` (upstream default `0.5`).
    pub emb_dropout: f64,
    /// Attention kind for Seq2Seq (`"soft"`, `"mlp"`, `"linear"`, `"deep"`).
    pub attn_type: String,
    /// Maximum decoding length for Seq2Seq inference (upstream default `50`).
    pub max_dec_len: usize,
    /// Beam size for Seq2Seq evaluation/inference (`1` uses greedy decoding).
    pub beam_size: usize,
    /// Batch size for training and inference.
    pub batch_size: usize,
    /// When `true`, builds a dictionary-only bundle with zero neural weights.
    pub dict_only: bool,
    /// When `true`, prioritizes `expansion_dict` before neural expansion at inference.
    pub ensemble_dict: bool,
    /// Controls exact-piece binary `CharacterClassifier` vs Seq2Seq (`None` auto-detects via [`mwts_composed_of_words`]).
    pub force_exact_pieces: Option<bool>,
    /// When `true`, allows zero-MWT training corpora by emitting an empty `dict_only` bundle instead of `E511`.
    pub allow_empty_mwt: bool,
    /// When `true`, augments examples containing ASCII/typographic apostrophes (`'` <-> `’`).
    pub augment_apos: bool,
    /// Optional probability in `[0.0, 1.0)` of adding non-MWT identity examples `(w, w)` into training.
    pub non_mwt_replacement: f64,
    /// Minimum character count to include in [`Seq2SeqVocab`] (default `1`).
    pub vocab_cutoff: usize,
    /// Optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Learning-rate schedule configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Common training loop configuration (defaults to maximizing `"words_f1"`).
    pub training: TrainingConfig,
    /// Snapshot retention strategy under `checkpoints/`.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Compute device specifier (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for MwtTrainerConfig {
    fn default() -> Self {
        Self::new("en")
    }
}

impl MwtTrainerConfig {
    /// Creates an [`MwtTrainerConfig`] with canonical Stanza defaults for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        let training = TrainingConfig::default()
            .with_monitor("words_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_MWT_GRAD_CLIP)));
        Self {
            lang: lang.into(),
            emb_dim: DEFAULT_MWT_EMB_DIM,
            hidden_dim: DEFAULT_MWT_HIDDEN_DIM,
            num_layers: None,
            dropout: DEFAULT_MWT_DROPOUT,
            emb_dropout: DEFAULT_MWT_EMB_DROPOUT,
            attn_type: "soft".to_string(),
            max_dec_len: 50,
            beam_size: 1,
            batch_size: DEFAULT_MWT_BATCH_SIZE,
            dict_only: false,
            ensemble_dict: true,
            force_exact_pieces: None,
            allow_empty_mwt: false,
            augment_apos: false,
            non_mwt_replacement: 0.0,
            vocab_cutoff: 1,
            optimizer: OptimizerConfig::new("adam", DEFAULT_MWT_LR),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::default(),
            device: "cpu".to_string(),
        }
    }

    /// Sets embedding and hidden dimensions (`hidden_dim` must be positive even).
    pub const fn with_dims(mut self, emb_dim: usize, hidden_dim: usize) -> Self {
        self.emb_dim = emb_dim;
        self.hidden_dim = hidden_dim;
        self
    }

    /// Sets explicit BiLSTM layer count.
    pub const fn with_num_layers(mut self, num_layers: Option<usize>) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Sets `dropout` and `emb_dropout`.
    pub const fn with_dropouts(mut self, dropout: f64, emb_dropout: f64) -> Self {
        self.dropout = dropout;
        self.emb_dropout = emb_dropout;
        self
    }

    /// Enables or disables dictionary-only mode.
    pub const fn with_dict_only(mut self, dict_only: bool) -> Self {
        self.dict_only = dict_only;
        self
    }

    /// Enables or disables dictionary-first ensembling during neural inference.
    pub const fn with_ensemble_dict(mut self, ensemble_dict: bool) -> Self {
        self.ensemble_dict = ensemble_dict;
        self
    }

    /// Sets `force_exact_pieces` (`None` auto-detects from training pairs).
    pub const fn with_force_exact_pieces(mut self, force_exact_pieces: Option<bool>) -> Self {
        self.force_exact_pieces = force_exact_pieces;
        self
    }

    /// Allows zero-MWT corpora to succeed with an empty `dict_only` bundle.
    pub const fn with_allow_empty_mwt(mut self, allow_empty_mwt: bool) -> Self {
        self.allow_empty_mwt = allow_empty_mwt;
        self
    }

    /// Configures apostrophe augmentation and non-MWT identity replacement ratio.
    pub const fn with_augmentations(
        mut self,
        augment_apos: bool,
        non_mwt_replacement: f64,
    ) -> Self {
        self.augment_apos = augment_apos;
        self.non_mwt_replacement = non_mwt_replacement;
        self
    }

    /// Sets batch size.
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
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

    /// Validates all MWT trainer hyperparameters, returning `E510` on error.
    pub fn validate(&self) -> Result<()> {
        if !self.dict_only {
            if self.emb_dim == 0 || self.hidden_dim == 0 || !self.hidden_dim.is_multiple_of(2) {
                return Err(StanzaError::training(format!(
                    "MwtTrainerConfig requires positive emb_dim and positive even hidden_dim, got emb_dim={}, hidden_dim={}",
                    self.emb_dim, self.hidden_dim
                )));
            }
            if let Some(0) = self.num_layers {
                return Err(StanzaError::training(
                    "MwtTrainerConfig::num_layers must be >= 1 when specified",
                ));
            }
        }
        if self.batch_size == 0 || self.max_dec_len == 0 || self.beam_size == 0 {
            return Err(StanzaError::training(
                "MwtTrainerConfig requires positive batch_size, max_dec_len, and beam_size",
            ));
        }
        for (name, p) in [
            ("dropout", self.dropout),
            ("emb_dropout", self.emb_dropout),
            ("non_mwt_replacement", self.non_mwt_replacement),
        ] {
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(StanzaError::training(format!(
                    "MwtTrainerConfig::{name} must be in [0.0, 1.0), got {p}"
                )));
            }
        }
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// Single `(surface_token, expanded_words)` MWT training example.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct MwtExample {
    /// Original surface multi-word token text (e.g., `"du"`).
    pub surface: String,
    /// Space-separated expanded syntactic words (e.g., `"de le"`).
    pub expanded: String,
}

impl MwtExample {
    /// Creates a new [`MwtExample`].
    pub fn new(surface: impl Into<String>, expanded: impl Into<String>) -> Self {
        Self {
            surface: surface.into(),
            expanded: expanded.into(),
        }
    }

    /// Returns `true` when removing whitespace from [`Self::expanded`] equals [`Self::surface`].
    pub fn is_exact_pieces(&self) -> bool {
        let joined: String = self.expanded.split_whitespace().collect();
        joined == self.surface
    }
}

/// Returns `true` when `examples` is non-empty and every example is an exact substring split
/// (`expanded.split_whitespace().collect::<String>() == surface`).
pub fn mwts_composed_of_words(examples: &[MwtExample]) -> bool {
    !examples.is_empty() && examples.iter().all(MwtExample::is_exact_pieces)
}

/// Extracts all MWT `(surface, expanded)` examples from `TokenId::Range` tokens in `doc`.
pub fn extract_mwt_examples(doc: &Document) -> Vec<MwtExample> {
    let mut examples = Vec::new();
    for sent in doc.sentences() {
        for tok in sent.tokens() {
            if tok.is_mwt() {
                let expanded = tok
                    .words()
                    .iter()
                    .map(|w| w.text())
                    .collect::<Vec<_>>()
                    .join(" ");
                if !tok.text().is_empty() && !expanded.is_empty() {
                    examples.push(MwtExample::new(tok.text(), expanded));
                }
            }
        }
    }
    examples
}

/// Builds a deterministic frequency `expansion_dict` mapping each surface token to its most
/// frequent non-identity expansion (`surface != expanded`), breaking ties lexicographically.
pub fn build_mwt_expansion_dict(examples: &[MwtExample]) -> BTreeMap<String, String> {
    let mut counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for ex in examples {
        if ex.surface == ex.expanded {
            continue;
        }
        *counts
            .entry(ex.surface.clone())
            .or_default()
            .entry(ex.expanded.clone())
            .or_insert(0) += 1;
    }

    let mut dict = BTreeMap::new();
    for (surface, exp_counts) in counts {
        let mut ranked: Vec<(String, usize)> = exp_counts.into_iter().collect();
        ranked.sort_by(|a, b| Reverse(a.1).cmp(&Reverse(b.1)).then_with(|| a.0.cmp(&b.0)));
        if let Some((best_exp, _)) = ranked.into_iter().next() {
            dict.insert(surface, best_exp);
        }
    }
    dict
}

/// Builds a deterministic 4-prefix [`Seq2SeqVocab`] from MWT examples.
pub fn build_mwt_vocab(examples: &[MwtExample], lang: &str, cutoff: usize) -> Seq2SeqVocab {
    let mut counts: BTreeMap<char, usize> = BTreeMap::new();
    for ex in examples {
        for ch in ex.surface.chars().chain(ex.expanded.chars()) {
            *counts.entry(ch).or_insert(0) += 1;
        }
    }
    let min_cnt = cutoff.max(1);
    counts.entry(' ').or_insert(min_cnt);
    let mut ranked: Vec<(char, usize)> = counts
        .into_iter()
        .filter(|&(ch, cnt)| cnt >= min_cnt || ch == ' ')
        .collect();
    ranked.sort_by_key(|&(ch, cnt)| (Reverse(cnt), ch));
    let units: Vec<String> = ranked.into_iter().map(|(ch, _)| ch.to_string()).collect();
    Seq2SeqVocab::from_units(units, lang)
}

/// Dataset of [`MwtExample`] pairs ready for Seq2Seq or exact-pieces classifier training.
#[derive(Debug, Clone)]
pub struct MwtDataset {
    examples: Vec<MwtExample>,
}

impl MwtDataset {
    /// Constructs an [`MwtDataset`] from explicit [`MwtExample`]s, rejecting empty lists with `E511`.
    pub fn new(examples: Vec<MwtExample>) -> Result<Self> {
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "MwtDataset requires at least one MWT example",
            ));
        }
        Ok(Self { examples })
    }

    /// Extracts an [`MwtDataset`] from a gold CoNLL-U [`Document`].
    pub fn from_document(doc: &Document) -> Result<Self> {
        Self::new(extract_mwt_examples(doc))
    }

    /// Returns the underlying examples slice.
    pub fn examples(&self) -> &[MwtExample] {
        &self.examples
    }
}

impl Dataset<MwtExample> for MwtDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<MwtExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "MwtDataset index {index} out of bounds for length {}",
                self.examples.len()
            ))
        })
    }
}

/// Encoded batch consumed by [`MwtModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct MwtBatch {
    src_seqs: Vec<Vec<usize>>,
    tgt_in_seqs: Vec<Vec<usize>>,
    tgt_out_seqs: Vec<Vec<usize>>,
    num_items: usize,
}

/// Collates [`MwtExample`]s into either Seq2Seq or binary exact-pieces [`MwtBatch`] tensors.
#[derive(Debug, Clone)]
pub struct MwtBatcher {
    vocab: Seq2SeqVocab,
    force_exact_pieces: bool,
}

impl MwtBatcher {
    /// Creates an [`MwtBatcher`] for `vocab` and `force_exact_pieces` mode.
    pub const fn new(vocab: Seq2SeqVocab, force_exact_pieces: bool) -> Self {
        Self {
            vocab,
            force_exact_pieces,
        }
    }
}

impl Batcher<MwtExample, MwtBatch> for MwtBatcher {
    fn batch(&self, items: Vec<MwtExample>, _device: &ComputeDevice) -> Result<MwtBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("MwtBatcher received empty batch"));
        }
        let mut src_seqs = Vec::with_capacity(items.len());
        let mut tgt_in_seqs = Vec::with_capacity(items.len());
        let mut tgt_out_seqs = Vec::with_capacity(items.len());

        for ex in &items {
            let mut src = Vec::with_capacity(ex.surface.chars().count() + 2);
            src.push(SEQ2SEQ_SOS_ID);
            for ch in ex.surface.chars() {
                src.push(self.vocab.char2id(ch));
            }
            src.push(SEQ2SEQ_EOS_ID);

            if self.force_exact_pieces {
                let binary = encode_exact_pieces_target(&ex.surface, &ex.expanded)?;
                tgt_in_seqs.push(binary.clone());
                tgt_out_seqs.push(binary);
            } else {
                let exp_ids: Vec<usize> = ex
                    .expanded
                    .chars()
                    .map(|ch| self.vocab.char2id(ch))
                    .collect();
                let mut tgt_in = Vec::with_capacity(exp_ids.len() + 1);
                tgt_in.push(SEQ2SEQ_SOS_ID);
                tgt_in.extend_from_slice(&exp_ids);

                let mut tgt_out = Vec::with_capacity(exp_ids.len() + 1);
                tgt_out.extend_from_slice(&exp_ids);
                tgt_out.push(SEQ2SEQ_EOS_ID);

                tgt_in_seqs.push(tgt_in);
                tgt_out_seqs.push(tgt_out);
            }
            src_seqs.push(src);
        }

        Ok(MwtBatch {
            src_seqs,
            tgt_in_seqs,
            tgt_out_seqs,
            num_items: items.len(),
        })
    }
}

/// Strongly typed report produced by [`MwtTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MwtTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report (`None` for the `dict_only` path).
    pub training: Option<TrainingReport>,
    /// Whether the resulting model uses the `dict_only` path.
    pub dict_only: bool,
    /// Whether the resulting neural model uses exact-piece `CharacterClassifier`.
    pub force_exact_pieces: bool,
    /// Number of entries in `expansion_dict`.
    pub expansion_dict_size: usize,
    /// Character vocabulary size (`Seq2SeqVocab::len()`).
    pub vocab_size: usize,
    /// Best validation CoNLL-18 `Words` F1 score, if validation ran.
    pub best_words_f1: Option<f64>,
    /// Best validation MWT exact-expansion accuracy from [`evaluate_mwt`], if validation ran.
    pub best_mwt_accuracy: Option<f64>,
    /// Path to persisted `best/` bundle immediately loadable by [`MwtProcessor`].
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableMwt {
    model: Arc<MwtModel>,
    dev_gold: Option<Document>,
    dev_stripped: Option<Document>,
    dev_examples: Vec<MwtExample>,
}

impl TrainableModel for TrainableMwt {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "mwt"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        self.model.to_checkpoint()
    }
}

impl TrainStep<MwtBatch> for TrainableMwt {
    fn train_step(
        &self,
        batch: &MwtBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut fallback = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback,
        };
        let loss = self.model.forward_loss(
            &batch.src_seqs,
            &batch.tgt_in_seqs,
            &batch.tgt_out_seqs,
            step_rng,
        )?;
        Ok(TrainStepOutput::new(loss, batch.num_items))
    }
}

impl EvalStep<MwtBatch> for TrainableMwt {
    fn eval_step(&self, batch: &MwtBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = self.model.forward_loss(
            &batch.src_seqs,
            &batch.tgt_in_seqs,
            &batch.tgt_out_seqs,
            &mut eval_rng,
        )?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.num_items)?;

        if !self.dev_examples.is_empty() {
            let surfaces: Vec<&str> = self
                .dev_examples
                .iter()
                .map(|e| e.surface.as_str())
                .collect();
            let gold_exps: Vec<Vec<String>> = self
                .dev_examples
                .iter()
                .map(|e| e.expanded.split_whitespace().map(str::to_string).collect())
                .collect();
            let pred_raw = self.model.expand_tokens(&surfaces)?;
            let pred_exps: Vec<Vec<String>> = pred_raw
                .iter()
                .map(|s| s.split_whitespace().map(str::to_string).collect())
                .collect();
            let mwt_rep = evaluate_mwt(&gold_exps, &pred_exps)?;
            out = out.with_metric("mwt_accuracy", mwt_rep.exact_match_accuracy);
        }

        if let (Some(gold_doc), Some(stripped_template)) = (&self.dev_gold, &self.dev_stripped) {
            let proc = MwtProcessor::new(Arc::clone(&self.model));
            let mut pred_doc = stripped_template.clone();
            proc.process(&mut pred_doc)?;
            let eval_opts = Conll18EvalOptions::new().with_multiple_roots_okay(true);
            let conll_rep = evaluate_documents_with_options(gold_doc, &pred_doc, &eval_opts)?;
            let words_f1 = conll_rep.get("Words").map_or(0.0, |m| m.f1);
            out = out.with_metric("words_f1", words_f1);
        }

        Ok(out)
    }
}

/// High-level MWT expander trainer supporting `dict_only`, Seq2Seq, and `CharacterClassifier` paths.
#[derive(Debug, Clone)]
pub struct MwtTrainer {
    config: MwtTrainerConfig,
}

impl MwtTrainer {
    /// Creates a validated [`MwtTrainer`].
    pub fn new(config: MwtTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &MwtTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`MwtModel`] from `train_doc` and optional `dev_doc`.
    pub fn train(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(MwtModel, MwtTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, None, Vec::new())
    }

    /// Trains or losslessly resumes an [`MwtModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(MwtModel, MwtTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, resume_from, Vec::new())
    }

    /// Trains or resumes an [`MwtModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(MwtModel, MwtTrainingReport)> {
        // DD:DQ-221 — Handles empty-MWT validation, dict_only fast path, exact-pieces auto-detection, and TrainingEngine loop.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let raw_examples = extract_mwt_examples(train_doc);
        if raw_examples.is_empty() {
            if !self.config.allow_empty_mwt {
                return Err(StanzaError::dataset(
                    "MwtTrainer found zero multi-word tokens in training document (set allow_empty_mwt = true to emit an empty dict_only bundle)",
                ));
            }
            let vocab = Seq2SeqVocab::from_units(Vec::<String>::new(), &self.config.lang);
            let mut m_cfg = MwtConfig::new(&self.config.lang, vocab.len());
            m_cfg.dict_only = true;
            m_cfg.ensemble_dict = true;
            let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
            let model =
                MwtModel::new(m_cfg, vocab.clone(), BTreeMap::new(), device, &mut init_rng)?;
            let best_bundle_dir =
                persist_best_bundle(&model, output_dir, self.config.checkpoint_strategy)?;
            let report = MwtTrainingReport {
                training: None,
                dict_only: true,
                force_exact_pieces: false,
                expansion_dict_size: 0,
                vocab_size: vocab.len(),
                best_words_f1: None,
                best_mwt_accuracy: None,
                best_bundle_dir,
            };
            return Ok((model, report));
        }

        let expansion_dict = build_mwt_expansion_dict(&raw_examples);
        let mut train_examples = raw_examples.clone();
        if self.config.augment_apos {
            augment_apostrophes(&mut train_examples);
        }
        if self.config.non_mwt_replacement > 0.0 {
            add_non_mwt_examples(
                train_doc,
                self.config.non_mwt_replacement,
                self.config.training.seed,
                &mut train_examples,
            );
        }

        let vocab = build_mwt_vocab(&train_examples, &self.config.lang, self.config.vocab_cutoff);

        if self.config.dict_only {
            let mut m_cfg = MwtConfig::new(&self.config.lang, vocab.len());
            m_cfg.dict_only = true;
            m_cfg.ensemble_dict = true;
            m_cfg.batch_size = self.config.batch_size;
            let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
            let model = MwtModel::new(
                m_cfg,
                vocab.clone(),
                expansion_dict.clone(),
                device,
                &mut init_rng,
            )?;
            let best_bundle_dir =
                persist_best_bundle(&model, output_dir, self.config.checkpoint_strategy)?;

            let (best_words_f1, best_mwt_accuracy) = evaluate_mwt_on_dev(&model, dev_doc)?;
            let report = MwtTrainingReport {
                training: None,
                dict_only: true,
                force_exact_pieces: false,
                expansion_dict_size: expansion_dict.len(),
                vocab_size: vocab.len(),
                best_words_f1,
                best_mwt_accuracy,
                best_bundle_dir,
            };
            return Ok((model, report));
        }

        let is_exact_corpus = mwts_composed_of_words(&train_examples);
        let force_exact_pieces = match self.config.force_exact_pieces {
            Some(true) => {
                if !is_exact_corpus {
                    return Err(StanzaError::dataset(
                        "MwtTrainerConfig::force_exact_pieces = Some(true) requires all MWT expansions to be exact splits of their surface tokens",
                    ));
                }
                true
            }
            Some(false) => false,
            None => is_exact_corpus,
        };

        let num_layers = self.config.num_layers.unwrap_or(if force_exact_pieces {
            DEFAULT_MWT_EXACT_LAYERS
        } else {
            DEFAULT_MWT_SEQ2SEQ_LAYERS
        });

        let mut model_cfg = MwtConfig::new(&self.config.lang, vocab.len());
        model_cfg.emb_dim = self.config.emb_dim;
        model_cfg.hidden_dim = self.config.hidden_dim;
        model_cfg.num_layers = num_layers;
        model_cfg.dropout = self.config.dropout;
        model_cfg.emb_dropout = self.config.emb_dropout;
        model_cfg.attn_type = self.config.attn_type.clone();
        model_cfg.max_dec_len = self.config.max_dec_len;
        model_cfg.beam_size = self.config.beam_size;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.dict_only = false;
        model_cfg.ensemble_dict = self.config.ensemble_dict;
        model_cfg.force_exact_pieces = force_exact_pieces;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = MwtModel::new(
            model_cfg,
            vocab.clone(),
            expansion_dict.clone(),
            device.clone(),
            &mut init_rng,
        )?;

        let train_ds = Arc::new(MwtDataset::new(train_examples)?);
        let batcher = MwtBatcher::new(vocab.clone(), force_exact_pieces);
        let train_loader = DataLoader::new(
            train_ds,
            batcher.clone(),
            DataLoaderConfig::new(self.config.batch_size)
                .with_shuffle(true)
                .with_seed(self.config.training.seed),
            device.clone(),
        )?;

        let (eval_loader_owned, dev_gold, dev_stripped, dev_examples) = match dev_doc {
            Some(dd) => {
                let d_examples = extract_mwt_examples(dd);
                if d_examples.is_empty() {
                    (None, None, None, Vec::new())
                } else {
                    let dev_ds = Arc::new(MwtDataset::new(d_examples.clone())?);
                    let eval_bs = dev_ds.len().max(1);
                    let loader = DataLoader::new(
                        dev_ds,
                        batcher,
                        DataLoaderConfig::new(eval_bs).with_shuffle(false),
                        device.clone(),
                    )?;
                    let stripped = strip_annotations(dd, AnnotationStripTarget::Mwt)?;
                    (Some(loader), Some(dd.clone()), Some(stripped), d_examples)
                }
            }
            None => (None, None, None, Vec::new()),
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<MwtBatch>> = eval_loader_owned
            .as_ref()
            .map(|l| l as &dyn EpochDataLoader<MwtBatch>);

        let trainable = TrainableMwt {
            model: Arc::new(model),
            dev_gold,
            dev_stripped,
            dev_examples,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;

        let mut train_cfg = self.config.training.clone();
        train_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if eval_loader_owned.is_none() && train_cfg.monitor_metric == "words_f1" {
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
            MwtModel::load(best_dir, device)?
        } else {
            let ckpt = trainable.model.to_checkpoint()?;
            MwtModel::from_checkpoint(&ckpt, device)?
        };

        let best_epoch_metrics = report
            .best_epoch
            .and_then(|be| report.history.iter().find(|e| e.epoch == be))
            .or_else(|| report.history.last());

        let summary = MwtTrainingReport {
            best_words_f1: best_epoch_metrics.and_then(|e| e.eval_metrics.get("words_f1").copied()),
            best_mwt_accuracy: best_epoch_metrics
                .and_then(|e| e.eval_metrics.get("mwt_accuracy").copied()),
            training: Some(report),
            dict_only: false,
            force_exact_pieces,
            expansion_dict_size: expansion_dict.len(),
            vocab_size: vocab.len(),
            best_bundle_dir,
        };

        Ok((final_model, summary))
    }
}

fn encode_exact_pieces_target(surface: &str, expanded: &str) -> Result<Vec<usize>> {
    let surf_chars: Vec<char> = surface.chars().collect();
    let mut labels = vec![0usize; surf_chars.len() + 2];
    let mut surf_idx = 0usize;
    let mut pending_space = false;

    for ch in expanded.chars() {
        if ch.is_whitespace() {
            if surf_idx > 0 {
                pending_space = true;
            }
            continue;
        }
        if surf_idx >= surf_chars.len() || surf_chars[surf_idx] != ch {
            return Err(StanzaError::dataset(format!(
                "MWT expansion '{expanded}' is not an exact character split of '{surface}'"
            )));
        }
        if pending_space {
            labels[surf_idx + 1] = 1;
            pending_space = false;
        }
        surf_idx += 1;
    }

    if surf_idx != surf_chars.len() {
        return Err(StanzaError::dataset(format!(
            "MWT expansion '{expanded}' length mismatch against surface '{surface}'"
        )));
    }
    Ok(labels)
}

fn augment_apostrophes(examples: &mut Vec<MwtExample>) {
    let mut extra = Vec::new();
    for ex in examples.iter() {
        if ex.surface.contains('\'') || ex.expanded.contains('\'') {
            extra.push(MwtExample::new(
                ex.surface.replace('\'', "\u{2019}"),
                ex.expanded.replace('\'', "\u{2019}"),
            ));
        } else if ex.surface.contains('\u{2019}') || ex.expanded.contains('\u{2019}') {
            extra.push(MwtExample::new(
                ex.surface.replace('\u{2019}', "'"),
                ex.expanded.replace('\u{2019}', "'"),
            ));
        }
    }
    examples.extend(extra);
}

fn add_non_mwt_examples(doc: &Document, prob: f64, seed: u64, examples: &mut Vec<MwtExample>) {
    let mut rng = DeterministicRng::from_u64(seed ^ 0x4D57_544E_4F4E);
    for sent in doc.sentences() {
        for tok in sent.tokens() {
            if !tok.is_mwt() && !tok.text().is_empty() && rng.next_f64() < prob {
                examples.push(MwtExample::new(tok.text(), tok.text()));
            }
        }
    }
}

fn persist_best_bundle(
    model: &MwtModel,
    output_dir: Option<&Path>,
    strategy: CheckpointingStrategy,
) -> Result<Option<PathBuf>> {
    let Some(dir) = output_dir else {
        return Ok(None);
    };
    let ckptr = TrainingCheckpointer::new(dir, strategy, MetricDirection::Maximize)?;
    let ckpt = model.to_checkpoint()?;
    let saved = ckptr.save_best_bundle(&ckpt)?;
    Ok(Some(saved))
}

fn evaluate_mwt_on_dev(
    model: &MwtModel,
    dev_doc: Option<&Document>,
) -> Result<(Option<f64>, Option<f64>)> {
    let Some(dd) = dev_doc else {
        return Ok((None, None));
    };
    let dev_examples = extract_mwt_examples(dd);
    let mwt_acc = if !dev_examples.is_empty() {
        let surfaces: Vec<&str> = dev_examples.iter().map(|e| e.surface.as_str()).collect();
        let gold: Vec<Vec<String>> = dev_examples
            .iter()
            .map(|e| e.expanded.split_whitespace().map(str::to_string).collect())
            .collect();
        let pred_raw = model.expand_tokens(&surfaces)?;
        let pred: Vec<Vec<String>> = pred_raw
            .iter()
            .map(|s| s.split_whitespace().map(str::to_string).collect())
            .collect();
        Some(evaluate_mwt(&gold, &pred)?.exact_match_accuracy)
    } else {
        None
    };

    let proc = MwtProcessor::new(Arc::new(model.clone()));
    let mut pred_doc = strip_annotations(dd, AnnotationStripTarget::Mwt)?;
    proc.process(&mut pred_doc)?;
    let eval_opts = Conll18EvalOptions::new().with_multiple_roots_okay(true);
    let conll_rep = evaluate_documents_with_options(dd, &pred_doc, &eval_opts)?;
    Ok((conll_rep.get("Words").map(|m| m.f1), mwt_acc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prep::load_conllu_corpus_str;

    fn assert_send_sync<T: Send + Sync>() {}

    const SEQ2SEQ_MWT_CONLLU: &str = "\
# sent_id = 1
# text = Au parc.
1-2\tAu\t_\t_\t_\t_\t_\t_\t_\t_
1\t\u{00e0}\t\u{00e0}\tADP\t_\t_\t3\tcase\t_\t_
2\tle\tle\tDET\t_\t_\t3\tdet\t_\t_
3\tparc\tparc\tNOUN\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = Du pain.
1-2\tDu\t_\t_\t_\t_\t_\t_\t_\t_
1\tde\tde\tADP\t_\t_\t3\tcase\t_\t_
2\tle\tle\tDET\t_\t_\t3\tdet\t_\t_
3\tpain\tpain\tNOUN\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_
";

    const EXACT_MWT_CONLLU: &str = "\
# sent_id = 1
# text = cannot stay.
1-2\tcannot\t_\t_\t_\t_\t_\t_\t_\t_
1\tcan\tcan\tAUX\t_\t_\t3\taux\t_\t_
2\tnot\tnot\tPART\t_\t_\t3\tadvmod\t_\t_
3\tstay\tstay\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = don't go.
1-2\tdon't\t_\t_\t_\t_\t_\t_\t_\t_
1\tdon\tdo\tAUX\t_\t_\t3\taux\t_\t_
2\t't\tnot\tPART\t_\t_\t3\tadvmod\t_\t_
3\tgo\tgo\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_
";

    const NO_MWT_CONLLU: &str = "\
# sent_id = 1
# text = Cats sleep.
1\tCats\tcat\tNOUN\t_\t_\t2\tnsubj\t_\t_
2\tsleep\tsleep\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
3\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_
";

    #[test]
    fn mwt_trainer_types_are_send_and_sync() {
        assert_send_sync::<MwtTrainerConfig>();
        assert_send_sync::<MwtExample>();
        assert_send_sync::<MwtDataset>();
        assert_send_sync::<MwtBatch>();
        assert_send_sync::<MwtBatcher>();
        assert_send_sync::<MwtTrainer>();
        assert_send_sync::<MwtTrainingReport>();
    }

    #[test]
    fn mwt_dict_only_and_empty_mwt_boundaries() {
        let base_dir =
            std::env::temp_dir().join(format!("stanza_mwt_dict_only_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);

        let no_mwt = load_conllu_corpus_str(NO_MWT_CONLLU, None).unwrap();
        let err = MwtTrainer::new(MwtTrainerConfig::new("en"))
            .unwrap()
            .train(&no_mwt, None, None)
            .unwrap_err();
        assert_eq!(err.code(), "E511");

        // allow_empty_mwt succeeds with an empty dict_only bundle.
        let (empty_m, empty_rep) =
            MwtTrainer::new(MwtTrainerConfig::new("en").with_allow_empty_mwt(true))
                .unwrap()
                .train(&no_mwt, None, Some(&base_dir.join("empty")))
                .unwrap();
        assert!(empty_rep.dict_only);
        assert_eq!(empty_rep.expansion_dict_size, 0);
        assert!(empty_m.config().dict_only);

        // dict_only fast path on French MWT corpus.
        let fr_doc = load_conllu_corpus_str(SEQ2SEQ_MWT_CONLLU, None).unwrap();
        let (dict_m, dict_rep) = MwtTrainer::new(MwtTrainerConfig::new("fr").with_dict_only(true))
            .unwrap()
            .train(&fr_doc, Some(&fr_doc), Some(&base_dir.join("dict")))
            .unwrap();
        assert!(dict_rep.dict_only);
        assert_eq!(dict_rep.expansion_dict_size, 2);
        assert!((dict_rep.best_words_f1.unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(
            dict_m.expand_tokens(&["Au", "Du"]).unwrap(),
            vec!["\u{00e0} le".to_string(), "de le".to_string()]
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn mwt_seq2seq_trains_resumes_and_loads_in_mwt_processor() {
        let base_dir =
            std::env::temp_dir().join(format!("stanza_mwt_seq2seq_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let full_dir = base_dir.join("full");
        let split_dir = base_dir.join("split");

        let fr_doc = load_conllu_corpus_str(SEQ2SEQ_MWT_CONLLU, None).unwrap();
        let cfg = MwtTrainerConfig::new("fr")
            .with_dims(8, 16)
            .with_dropouts(0.0, 0.0)
            .with_batch_size(2)
            .with_ensemble_dict(false)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(4).with_seed(31))
            .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);

        let (_m_full, rep_full) = MwtTrainer::new(cfg.clone())
            .unwrap()
            .train(&fr_doc, Some(&fr_doc), Some(&full_dir))
            .unwrap();
        assert!(!rep_full.force_exact_pieces);
        let train_rep = rep_full.training.as_ref().unwrap();
        assert!(
            train_rep.history[3].train_loss < train_rep.history[0].train_loss,
            "expected Seq2Seq MWT loss decrease: first={}, last={}",
            train_rep.history[0].train_loss,
            train_rep.history[3].train_loss
        );

        // Reload best/ bundle and run through MwtProcessor.
        let reloaded = MwtModel::load(
            rep_full.best_bundle_dir.as_ref().unwrap(),
            stanza_resf_nn::device::ComputeDevice::cpu(),
        )
        .unwrap();
        let proc = MwtProcessor::new(Arc::new(reloaded));
        let mut stripped = strip_annotations(&fr_doc, AnnotationStripTarget::Mwt).unwrap();
        proc.process(&mut stripped).unwrap();
        assert!(!stripped.sentences().is_empty());

        // Interrupt at epoch 2 and resume through epoch 4 -> bit-exact trajectory.
        let mut cfg_p1 = cfg.clone();
        cfg_p1.training.max_epochs = 2;
        MwtTrainer::new(cfg_p1)
            .unwrap()
            .train(&fr_doc, Some(&fr_doc), Some(&split_dir))
            .unwrap();
        let snap2 = split_dir.join("checkpoints").join("epoch_000002");
        let (_m_p2, rep_p2) = MwtTrainer::new(cfg)
            .unwrap()
            .train_or_resume(&fr_doc, Some(&fr_doc), Some(&split_dir), Some(&snap2))
            .unwrap();
        let p2_hist = &rep_p2.training.as_ref().unwrap().history;
        for (a, b) in train_rep.history[2..].iter().zip(p2_hist.iter()) {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn mwt_exact_pieces_auto_detect_and_invalid_force_rejection() {
        let exact_doc = load_conllu_corpus_str(EXACT_MWT_CONLLU, None).unwrap();
        let cfg = MwtTrainerConfig::new("en")
            .with_dims(8, 16)
            .with_dropouts(0.0, 0.0)
            .with_batch_size(2)
            .with_augmentations(true, 0.0)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(4).with_seed(41));

        let (model, rep) = MwtTrainer::new(cfg)
            .unwrap()
            .train(&exact_doc, Some(&exact_doc), None)
            .unwrap();
        assert!(rep.force_exact_pieces);
        assert_eq!(model.config().num_layers, 2);
        let hist = &rep.training.as_ref().unwrap().history;
        assert!(hist[3].train_loss < hist[0].train_loss);

        // Non-exact corpus with force_exact_pieces = Some(true) rejected with E511.
        let fr_doc = load_conllu_corpus_str(SEQ2SEQ_MWT_CONLLU, None).unwrap();
        let bad_cfg = MwtTrainerConfig::new("fr").with_force_exact_pieces(Some(true));
        let err = MwtTrainer::new(bad_cfg)
            .unwrap()
            .train(&fr_doc, None, None)
            .unwrap_err();
        assert_eq!(err.code(), "E511");
    }
}
