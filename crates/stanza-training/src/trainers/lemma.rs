//! Ensemble lemmatizer (`LemmaTrainer`) and contextual lemma classifier (`LemmaClassifierTrainer`)
//! trainers plus `contextual.{i}.*` bundle merger (`attach_contextual_classifiers`).
//!
//! Aligns with `stanza/models/lemma/{data,trainer,edit}.py` and `stanza/models/lemma_classifier/`:
//! - `LemmaTrainer`: auto-detects `caseless` when `None`, supports `skip_blank_lemmas`,
//!   `check_has_informative_lemmas` (`use_identity` detection), `"*"`-fallback `pos_dict`,
//!   `dict_only` direct bundle export, `MixLoss(alpha = 1.0)` + optional `copy_gate` training,
//!   and `evaluate_lemma` + CoNLL-18 `Lemmas` F1 validation.
//! - `LemmaClassifierTrainer`: accepts both gold CoNLL-U extraction and structured examples,
//!   supports BiLSTM, Causal Self-Attention, and Transformer backbones, standard CE or
//!   inverse-frequency `weighted_loss`, `ConfusionMatrix` weighted F1 validation, and
//!   `attach_contextual_classifiers` merging into primary `LemmaModel` bundles.

// DD:DQ-223 — Implements LemmaTrainer, LemmaClassifierTrainer, and attach_contextual_classifiers for contextual.{i}.* bundle merging.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::Document;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_models::common::{SEQ2SEQ_EOS_ID, SEQ2SEQ_SOS_ID, Seq2SeqVocab};
use stanza_resf_models::lemma::{
    EditOperation, LemmaClassifierConfig, LemmaClassifierKind, LemmaClassifierModel, LemmaConfig,
    LemmaModel, LemmaProcessor,
};
use stanza_resf_nn::charlm::CharLm;
use stanza_resf_nn::device::ComputeDevice;
use stanza_resf_nn::optim::GradClip;
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::pretrain::Pretrain;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode, Tensor};
use stanza_resf_nn::transformer::ContextualEmbedder;
use stanza_resf_nn::weights::{Checkpoint, CheckpointLoadOptions};
use stanza_resf_pipeline::Processor;

use crate::confusion::ConfusionMatrix;
use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingCheckpointer, TrainingConfig, TrainingReport,
};
use crate::eval::{Conll18EvalOptions, evaluate_documents_with_options, evaluate_lemma};
use crate::prep::{AnnotationStripTarget, strip_annotations};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lr_scheduler, build_optimizer, build_training_engine,
    resolve_compute_device,
};

const POS_FALLBACK_KEY: &str = "*";
const DEFAULT_LEMMA_LR: f64 = 1e-3;
const DEFAULT_LEMMA_GRAD_CLIP: f64 = 5.0;

// ===========================================================================
// Part 1: Ensemble Lemmatizer Trainer (LemmaTrainer)
// ===========================================================================

/// Configuration for [`LemmaTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaTrainerConfig {
    /// Language code or treebank shorthand.
    pub lang: String,
    /// Character (and POS) embedding dimension (upstream default `50`).
    pub emb_dim: usize,
    /// BiLSTM encoder total width / decoder hidden dimension (must be positive even; default `200`).
    pub hidden_dim: usize,
    /// Number of BiLSTM encoder layers (default `1`).
    pub num_layers: usize,
    /// Inter-layer dropout probability in `[0.0, 1.0)` (default `0.5`).
    pub dropout: f64,
    /// Embedding dropout probability in `[0.0, 1.0)` (default `0.5`).
    pub emb_dropout: f64,
    /// POS embedding dropout probability in `[0.0, 1.0)` (default `0.5`).
    pub pos_dropout: f64,
    /// Seq2Seq attention kind (`"soft"`, `"mlp"`, `"linear"`, `"deep"`).
    pub attn_type: String,
    /// Maximum output character decoding length (default `50`).
    pub max_dec_len: usize,
    /// Beam search width (`1` uses greedy decoding).
    pub beam_size: usize,
    /// Batch size for training and inference.
    pub batch_size: usize,
    /// Whether UPOS tags are prepended to the encoder sequence (default `true`).
    pub use_pos: bool,
    /// Whether the auxiliary `edit_clf` head is trained (`MixLoss`, default `true`).
    pub edit: bool,
    /// Loss weight `alpha` for `edit_clf` cross-entropy in `MixLoss` (upstream default `1.0`).
    pub alpha: f64,
    /// Whether the pointer-generator `copy_gate` is enabled (default `false`).
    pub copy: bool,
    /// When `true`, skips neural training and exports a dictionary-only bundle immediately.
    pub dict_only: bool,
    /// When `true`, dictionary lookup takes precedence over neural Seq2Seq predictions.
    pub ensemble_dict: bool,
    /// Optional explicit caseless toggle (`None` auto-detects when all training lemmas are lowercase).
    pub caseless: Option<bool>,
    /// When `true` (default), ignores training tokens whose gold lemma is empty or `"_"`.
    pub skip_blank_lemmas: bool,
    /// Minimum character count to include in `Seq2SeqVocab` (default `1`).
    pub vocab_cutoff: usize,
    /// Optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Learning-rate schedule configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Common training loop configuration (defaults to maximizing `"lemmas_f1"`).
    pub training: TrainingConfig,
    /// Snapshot retention strategy under `checkpoints/`.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Compute device specifier (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for LemmaTrainerConfig {
    fn default() -> Self {
        Self::new("en")
    }
}

impl LemmaTrainerConfig {
    /// Creates a [`LemmaTrainerConfig`] with Stanza defaults for `lang`.
    pub fn new(lang: impl Into<String>) -> Self {
        let training = TrainingConfig::default()
            .with_monitor("lemmas_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_LEMMA_GRAD_CLIP)));
        Self {
            lang: lang.into(),
            emb_dim: 50,
            hidden_dim: 200,
            num_layers: 1,
            dropout: 0.5,
            emb_dropout: 0.5,
            pos_dropout: 0.5,
            attn_type: "soft".to_string(),
            max_dec_len: 50,
            beam_size: 1,
            batch_size: 50,
            use_pos: true,
            edit: true,
            alpha: 1.0,
            copy: false,
            dict_only: false,
            ensemble_dict: true,
            caseless: None,
            skip_blank_lemmas: true,
            vocab_cutoff: 1,
            optimizer: OptimizerConfig::new("adam", DEFAULT_LEMMA_LR),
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

    /// Sets dropout probabilities (`dropout`, `emb_dropout`, `pos_dropout`).
    pub const fn with_dropouts(mut self, dropout: f64, emb_dropout: f64, pos_dropout: f64) -> Self {
        self.dropout = dropout;
        self.emb_dropout = emb_dropout;
        self.pos_dropout = pos_dropout;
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

    /// Configures `edit` classifier, `alpha` weight, and pointer `copy` gate.
    pub const fn with_edit_and_copy(mut self, edit: bool, alpha: f64, copy: bool) -> Self {
        self.edit = edit;
        self.alpha = alpha;
        self.copy = copy;
        self
    }

    /// Sets explicit caseless mode (`None` auto-detects from training lemmas).
    pub const fn with_caseless(mut self, caseless: Option<bool>) -> Self {
        self.caseless = caseless;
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

    /// Validates all lemmatizer training hyperparameters, returning `E510` on error.
    pub fn validate(&self) -> Result<()> {
        if !self.dict_only {
            if self.emb_dim == 0
                || self.hidden_dim == 0
                || !self.hidden_dim.is_multiple_of(2)
                || self.num_layers == 0
            {
                return Err(StanzaError::training(
                    "LemmaTrainerConfig requires positive emb_dim, positive even hidden_dim, and positive num_layers",
                ));
            }
            if !self.alpha.is_finite() || self.alpha < 0.0 {
                return Err(StanzaError::training(format!(
                    "LemmaTrainerConfig::alpha must be finite and >= 0.0, got {}",
                    self.alpha
                )));
            }
        }
        if self.batch_size == 0 || self.max_dec_len == 0 || self.beam_size == 0 {
            return Err(StanzaError::training(
                "LemmaTrainerConfig requires positive batch_size, max_dec_len, and beam_size",
            ));
        }
        for (name, p) in [
            ("dropout", self.dropout),
            ("emb_dropout", self.emb_dropout),
            ("pos_dropout", self.pos_dropout),
        ] {
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
                return Err(StanzaError::training(format!(
                    "LemmaTrainerConfig::{name} must be in [0.0, 1.0), got {p}"
                )));
            }
        }
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// Single `(word, pos, lemma)` training example extracted from regular CoNLL-U syntactic words.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LemmaExample {
    /// Surface word form.
    pub word: String,
    /// UPOS tag (`"_"` when absent).
    pub pos: String,
    /// Gold lemma string.
    pub lemma: String,
}

impl LemmaExample {
    /// Creates a new [`LemmaExample`].
    pub fn new(word: impl Into<String>, pos: impl Into<String>, lemma: impl Into<String>) -> Self {
        Self {
            word: word.into(),
            pos: pos.into(),
            lemma: lemma.into(),
        }
    }
}

/// Returns `true` when at least one example has an informative lemma (`lemma != word`),
/// matching `lemma/trainer.py` `use_identity` detection.
pub fn check_has_informative_lemmas(examples: &[LemmaExample]) -> bool {
    examples.iter().any(|ex| ex.lemma != ex.word)
}

/// Extracts `(word, upos, lemma)` examples strictly from regular syntactic words (`Sentence::words()`).
pub fn extract_lemma_examples(doc: &Document, skip_blank_lemmas: bool) -> Vec<LemmaExample> {
    let mut examples = Vec::new();
    for sent in doc.sentences() {
        for w in sent.words() {
            let Some(lemma) = w.lemma() else {
                if skip_blank_lemmas {
                    continue;
                }
                examples.push(LemmaExample::new(
                    w.text(),
                    w.upos().unwrap_or("_"),
                    w.text(),
                ));
                continue;
            };
            if skip_blank_lemmas && (lemma.is_empty() || lemma == "_") {
                continue;
            }
            examples.push(LemmaExample::new(w.text(), w.upos().unwrap_or("_"), lemma));
        }
    }
    examples
}

/// Builds a deterministic `{pos: {word: lemma}}` dictionary with `"*"` POS-independent fallback
/// using most-frequent selection and lexicographical tie-breaking.
pub fn build_lemma_pos_dict(
    examples: &[LemmaExample],
    caseless: bool,
) -> BTreeMap<String, BTreeMap<String, String>> {
    let mut pos_counts: BTreeMap<String, BTreeMap<String, BTreeMap<String, usize>>> =
        BTreeMap::new();
    let mut global_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();

    for ex in examples {
        let key_word = if caseless {
            ex.word.to_lowercase()
        } else {
            ex.word.clone()
        };
        *pos_counts
            .entry(ex.pos.clone())
            .or_default()
            .entry(key_word.clone())
            .or_default()
            .entry(ex.lemma.clone())
            .or_insert(0) += 1;
        *global_counts
            .entry(key_word)
            .or_default()
            .entry(ex.lemma.clone())
            .or_insert(0) += 1;
    }

    let select_best = |counts: BTreeMap<String, usize>| -> Option<String> {
        let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
        ranked.sort_by(|a, b| Reverse(a.1).cmp(&Reverse(b.1)).then_with(|| a.0.cmp(&b.0)));
        ranked.into_iter().next().map(|(l, _)| l)
    };

    let mut pos_dict: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for (pos, word_map) in pos_counts {
        let mut inner = BTreeMap::new();
        for (w, l_counts) in word_map {
            if let Some(best) = select_best(l_counts) {
                inner.insert(w, best);
            }
        }
        if !inner.is_empty() {
            pos_dict.insert(pos, inner);
        }
    }

    let mut fallback = BTreeMap::new();
    for (w, l_counts) in global_counts {
        if let Some(best) = select_best(l_counts) {
            fallback.insert(w, best);
        }
    }
    if !fallback.is_empty() {
        pos_dict.insert(POS_FALLBACK_KEY.to_string(), fallback);
    }

    pos_dict
}

/// Builds deterministic `(char_vocab, pos_vocab)` `Seq2SeqVocab` tables for [`LemmaModel`].
pub fn build_lemma_vocabs(
    examples: &[LemmaExample],
    lang: &str,
    caseless: bool,
    cutoff: usize,
) -> (Seq2SeqVocab, Seq2SeqVocab) {
    let mut char_counts: BTreeMap<char, usize> = BTreeMap::new();
    let mut pos_counts: BTreeMap<String, usize> = BTreeMap::new();

    for ex in examples {
        let word = if caseless {
            ex.word.to_lowercase()
        } else {
            ex.word.clone()
        };
        for ch in word.chars().chain(ex.lemma.chars()) {
            *char_counts.entry(ch).or_insert(0) += 1;
        }
        *pos_counts.entry(ex.pos.clone()).or_insert(0) += 1;
    }

    let min_cnt = cutoff.max(1);
    let mut c_ranked: Vec<(char, usize)> = char_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt >= min_cnt)
        .collect();
    c_ranked.sort_by_key(|&(ch, cnt)| (Reverse(cnt), ch));
    let char_units: Vec<String> = c_ranked.into_iter().map(|(ch, _)| ch.to_string()).collect();

    let mut p_ranked: Vec<(String, usize)> = pos_counts.into_iter().collect();
    p_ranked.sort_by(|a, b| Reverse(a.1).cmp(&Reverse(b.1)).then_with(|| a.0.cmp(&b.0)));
    let pos_units: Vec<String> = p_ranked.into_iter().map(|(p, _)| p).collect();

    (
        Seq2SeqVocab::from_units(char_units, lang),
        Seq2SeqVocab::from_units(pos_units, lang),
    )
}

/// Dataset of [`LemmaExample`] records.
#[derive(Debug, Clone)]
pub struct LemmaDataset {
    examples: Vec<LemmaExample>,
}

impl LemmaDataset {
    /// Creates a [`LemmaDataset`], rejecting empty lists with `E511`.
    pub fn new(examples: Vec<LemmaExample>) -> Result<Self> {
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "LemmaDataset requires at least one lemma example",
            ));
        }
        Ok(Self { examples })
    }

    /// Extracts a [`LemmaDataset`] from a gold CoNLL-U [`Document`].
    pub fn from_document(doc: &Document, skip_blank_lemmas: bool) -> Result<Self> {
        Self::new(extract_lemma_examples(doc, skip_blank_lemmas))
    }

    /// Returns the underlying examples slice.
    pub fn examples(&self) -> &[LemmaExample] {
        &self.examples
    }
}

impl Dataset<LemmaExample> for LemmaDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<LemmaExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "LemmaDataset index {index} out of bounds for length {}",
                self.examples.len()
            ))
        })
    }
}

/// Collated minibatch consumed by [`LemmaModel::forward_loss`].
#[derive(Debug, Clone)]
pub struct LemmaBatch {
    src_seqs: Vec<Vec<usize>>,
    tgt_in_seqs: Vec<Vec<usize>>,
    tgt_out_seqs: Vec<Vec<usize>>,
    pos_ids: Vec<usize>,
    edit_targets: Vec<i64>,
    num_items: usize,
}

/// Collates [`LemmaExample`]s into teacher-forced Seq2Seq + edit-operation [`LemmaBatch`]es.
#[derive(Debug, Clone)]
pub struct LemmaBatcher {
    char_vocab: Seq2SeqVocab,
    pos_vocab: Seq2SeqVocab,
    caseless: bool,
}

impl LemmaBatcher {
    /// Creates a [`LemmaBatcher`].
    pub const fn new(char_vocab: Seq2SeqVocab, pos_vocab: Seq2SeqVocab, caseless: bool) -> Self {
        Self {
            char_vocab,
            pos_vocab,
            caseless,
        }
    }
}

impl Batcher<LemmaExample, LemmaBatch> for LemmaBatcher {
    fn batch(&self, items: Vec<LemmaExample>, _device: &ComputeDevice) -> Result<LemmaBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset("LemmaBatcher received empty batch"));
        }
        let mut src_seqs = Vec::with_capacity(items.len());
        let mut tgt_in_seqs = Vec::with_capacity(items.len());
        let mut tgt_out_seqs = Vec::with_capacity(items.len());
        let mut pos_ids = Vec::with_capacity(items.len());
        let mut edit_targets = Vec::with_capacity(items.len());

        for ex in &items {
            let word = if self.caseless {
                ex.word.to_lowercase()
            } else {
                ex.word.clone()
            };
            let mut src = Vec::with_capacity(word.chars().count() + 2);
            src.push(SEQ2SEQ_SOS_ID);
            for ch in word.chars() {
                src.push(self.char_vocab.char2id(ch));
            }
            src.push(SEQ2SEQ_EOS_ID);

            let lemma_ids: Vec<usize> = ex
                .lemma
                .chars()
                .map(|ch| self.char_vocab.char2id(ch))
                .collect();
            let mut tgt_in = Vec::with_capacity(lemma_ids.len() + 1);
            tgt_in.push(SEQ2SEQ_SOS_ID);
            tgt_in.extend_from_slice(&lemma_ids);

            let mut tgt_out = Vec::with_capacity(lemma_ids.len() + 1);
            tgt_out.extend_from_slice(&lemma_ids);
            tgt_out.push(SEQ2SEQ_EOS_ID);

            let edit_op = EditOperation::classify(&word, &ex.lemma);
            pos_ids.push(self.pos_vocab.unit2id(&ex.pos));
            edit_targets.push(edit_op.as_id() as i64);
            src_seqs.push(src);
            tgt_in_seqs.push(tgt_in);
            tgt_out_seqs.push(tgt_out);
        }

        Ok(LemmaBatch {
            src_seqs,
            tgt_in_seqs,
            tgt_out_seqs,
            pos_ids,
            edit_targets,
            num_items: items.len(),
        })
    }
}

/// Strongly typed report returned by [`LemmaTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report (`None` for the `dict_only` path).
    pub training: Option<TrainingReport>,
    /// Whether this model was built via the `dict_only` dictionary-only path.
    pub dict_only: bool,
    /// Resolved caseless flag used for dictionary and Seq2Seq encoding.
    pub caseless: bool,
    /// Whether the training corpus contained informative (`lemma != word`) examples.
    pub has_informative_lemmas: bool,
    /// Total entries stored across all `pos_dict` tables.
    pub dict_entry_count: usize,
    /// Character vocabulary size (`Seq2SeqVocab::len()`).
    pub char_vocab_size: usize,
    /// POS vocabulary size (`Seq2SeqVocab::len()`).
    pub pos_vocab_size: usize,
    /// Best validation CoNLL-18 `Lemmas` F1 score, if validation ran.
    pub best_lemmas_f1: Option<f64>,
    /// Best validation exact lemma accuracy from [`evaluate_lemma`], if validation ran.
    pub best_lemma_accuracy: Option<f64>,
    /// Path to persisted `best/` bundle immediately loadable by `LemmaProcessor`.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableLemma {
    model: Arc<LemmaModel>,
    use_pos: bool,
    use_edit: bool,
    dev_gold: Option<Document>,
    dev_stripped: Option<Document>,
    dev_examples: Vec<LemmaExample>,
}

impl TrainableModel for TrainableLemma {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "lemma"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        self.model.to_checkpoint()
    }
}

impl TrainStep<LemmaBatch> for TrainableLemma {
    fn train_step(
        &self,
        batch: &LemmaBatch,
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
            self.use_pos.then_some(batch.pos_ids.as_slice()),
            self.use_edit.then_some(batch.edit_targets.as_slice()),
            step_rng,
        )?;
        Ok(TrainStepOutput::new(loss, batch.num_items))
    }
}

impl EvalStep<LemmaBatch> for TrainableLemma {
    fn eval_step(&self, batch: &LemmaBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = self.model.forward_loss(
            &batch.src_seqs,
            &batch.tgt_in_seqs,
            &batch.tgt_out_seqs,
            self.use_pos.then_some(batch.pos_ids.as_slice()),
            self.use_edit.then_some(batch.edit_targets.as_slice()),
            &mut eval_rng,
        )?;
        let mut out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.num_items)?;

        if !self.dev_examples.is_empty() {
            let pairs: Vec<(&str, &str)> = self
                .dev_examples
                .iter()
                .map(|e| (e.word.as_str(), e.pos.as_str()))
                .collect();
            let gold: Vec<String> = self.dev_examples.iter().map(|e| e.lemma.clone()).collect();
            let pred = self.model.predict_lemmas(&pairs)?;
            let rep = evaluate_lemma(&gold, &pred)?;
            out = out.with_metric("lemma_accuracy", rep.accuracy);
        }

        if let (Some(gold_doc), Some(stripped_template)) = (&self.dev_gold, &self.dev_stripped) {
            let proc = LemmaProcessor::new(Arc::clone(&self.model));
            let mut pred_doc = stripped_template.clone();
            proc.process(&mut pred_doc)?;
            let eval_opts = Conll18EvalOptions::new().with_multiple_roots_okay(true);
            let conll = evaluate_documents_with_options(gold_doc, &pred_doc, &eval_opts)?;
            let lemmas_f1 = conll.get("Lemmas").map_or(0.0, |m| m.f1);
            out = out.with_metric("lemmas_f1", lemmas_f1);
        }

        Ok(out)
    }
}

/// High-level ensemble lemmatizer trainer supporting both `dict_only` and `MixLoss` Seq2Seq paths.
#[derive(Debug, Clone)]
pub struct LemmaTrainer {
    config: LemmaTrainerConfig,
}

impl LemmaTrainer {
    /// Creates a validated [`LemmaTrainer`].
    pub fn new(config: LemmaTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &LemmaTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`LemmaModel`] from `train_doc` and optional `dev_doc`.
    pub fn train(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
    ) -> Result<(LemmaModel, LemmaTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, None, Vec::new())
    }

    /// Trains or losslessly resumes a [`LemmaModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(LemmaModel, LemmaTrainingReport)> {
        self.train_or_resume_with_callbacks(train_doc, dev_doc, output_dir, resume_from, Vec::new())
    }

    /// Trains or resumes a [`LemmaModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(LemmaModel, LemmaTrainingReport)> {
        // DD:DQ-223 — Handles caseless auto-detection, pos_dict construction, dict_only fast path, and MixLoss Seq2Seq training.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let examples = extract_lemma_examples(train_doc, self.config.skip_blank_lemmas);
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "LemmaTrainer extracted zero lemma examples from training document",
            ));
        }

        let has_informative_lemmas = check_has_informative_lemmas(&examples);
        let caseless = self.config.caseless.unwrap_or_else(|| {
            examples
                .iter()
                .all(|e| e.lemma.chars().all(|c| !c.is_uppercase()))
        });

        let pos_dict = build_lemma_pos_dict(&examples, caseless);
        let dict_entry_count: usize = pos_dict.values().map(BTreeMap::len).sum();
        let (char_vocab, pos_vocab) = build_lemma_vocabs(
            &examples,
            &self.config.lang,
            caseless,
            self.config.vocab_cutoff,
        );

        let mut model_cfg = LemmaConfig::new(&self.config.lang, char_vocab.len(), pos_vocab.len());
        model_cfg.emb_dim = self.config.emb_dim;
        model_cfg.pos_dim = self.config.emb_dim;
        model_cfg.hidden_dim = self.config.hidden_dim;
        model_cfg.num_layers = self.config.num_layers;
        model_cfg.dropout = self.config.dropout;
        model_cfg.emb_dropout = self.config.emb_dropout;
        model_cfg.pos_dropout = self.config.pos_dropout;
        model_cfg.attn_type = self.config.attn_type.clone();
        model_cfg.max_dec_len = self.config.max_dec_len;
        model_cfg.beam_size = self.config.beam_size;
        model_cfg.batch_size = self.config.batch_size;
        model_cfg.use_pos = self.config.use_pos;
        model_cfg.edit = self.config.edit;
        model_cfg.alpha = self.config.alpha;
        model_cfg.copy = self.config.copy;
        model_cfg.dict_only = self.config.dict_only;
        model_cfg.ensemble_dict = self.config.ensemble_dict;
        model_cfg.caseless = caseless;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = LemmaModel::new(
            model_cfg,
            char_vocab.clone(),
            pos_vocab.clone(),
            pos_dict,
            device.clone(),
            &mut init_rng,
        )?;

        if self.config.dict_only {
            let best_bundle_dir = if let Some(dir) = output_dir {
                let ckptr = TrainingCheckpointer::new(
                    dir,
                    self.config.checkpoint_strategy,
                    MetricDirection::Maximize,
                )?;
                let ckpt = model.to_checkpoint()?;
                Some(ckptr.save_best_bundle(&ckpt)?)
            } else {
                None
            };
            let (best_lemmas_f1, best_lemma_accuracy) =
                evaluate_lemma_model_on_dev(&model, dev_doc, self.config.skip_blank_lemmas)?;
            let summary = LemmaTrainingReport {
                training: None,
                dict_only: true,
                caseless,
                has_informative_lemmas,
                dict_entry_count,
                char_vocab_size: char_vocab.len(),
                pos_vocab_size: pos_vocab.len(),
                best_lemmas_f1,
                best_lemma_accuracy,
                best_bundle_dir,
            };
            return Ok((model, summary));
        }

        let train_ds = Arc::new(LemmaDataset::new(examples)?);
        let batcher = LemmaBatcher::new(char_vocab.clone(), pos_vocab.clone(), caseless);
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
                let d_ex = extract_lemma_examples(dd, self.config.skip_blank_lemmas);
                if d_ex.is_empty() {
                    (None, None, None, Vec::new())
                } else {
                    let dev_ds = Arc::new(LemmaDataset::new(d_ex.clone())?);
                    let eval_bs = dev_ds.len().max(1);
                    let loader = DataLoader::new(
                        dev_ds,
                        batcher,
                        DataLoaderConfig::new(eval_bs).with_shuffle(false),
                        device.clone(),
                    )?;
                    let stripped = strip_annotations(dd, AnnotationStripTarget::Lemma)?;
                    (Some(loader), Some(dd.clone()), Some(stripped), d_ex)
                }
            }
            None => (None, None, None, Vec::new()),
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<LemmaBatch>> = eval_loader_owned
            .as_ref()
            .map(|l| l as &dyn EpochDataLoader<LemmaBatch>);

        let trainable = TrainableLemma {
            model: Arc::new(model),
            use_pos: self.config.use_pos,
            use_edit: self.config.edit,
            dev_gold,
            dev_stripped,
            dev_examples,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;

        let mut train_cfg = self.config.training.clone();
        train_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if eval_loader_owned.is_none() && train_cfg.monitor_metric == "lemmas_f1" {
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
            LemmaModel::load(best_dir, device)?
        } else {
            let ckpt = trainable.model.to_checkpoint()?;
            LemmaModel::from_checkpoint(&ckpt, device)?
        };

        let best_epoch_metrics = report
            .best_epoch
            .and_then(|be| report.history.iter().find(|e| e.epoch == be))
            .or_else(|| report.history.last());

        let summary = LemmaTrainingReport {
            best_lemmas_f1: best_epoch_metrics
                .and_then(|e| e.eval_metrics.get("lemmas_f1").copied()),
            best_lemma_accuracy: best_epoch_metrics
                .and_then(|e| e.eval_metrics.get("lemma_accuracy").copied()),
            training: Some(report),
            dict_only: false,
            caseless,
            has_informative_lemmas,
            dict_entry_count,
            char_vocab_size: char_vocab.len(),
            pos_vocab_size: pos_vocab.len(),
            best_bundle_dir,
        };

        Ok((final_model, summary))
    }
}

fn evaluate_lemma_model_on_dev(
    model: &LemmaModel,
    dev_doc: Option<&Document>,
    skip_blank_lemmas: bool,
) -> Result<(Option<f64>, Option<f64>)> {
    let Some(dd) = dev_doc else {
        return Ok((None, None));
    };
    let dev_ex = extract_lemma_examples(dd, skip_blank_lemmas);
    let acc = if !dev_ex.is_empty() {
        let pairs: Vec<(&str, &str)> = dev_ex
            .iter()
            .map(|e| (e.word.as_str(), e.pos.as_str()))
            .collect();
        let gold: Vec<String> = dev_ex.iter().map(|e| e.lemma.clone()).collect();
        let pred = model.predict_lemmas(&pairs)?;
        Some(evaluate_lemma(&gold, &pred)?.accuracy)
    } else {
        None
    };

    let proc = LemmaProcessor::new(Arc::new(model.clone()));
    let mut pred_doc = strip_annotations(dd, AnnotationStripTarget::Lemma)?;
    proc.process(&mut pred_doc)?;
    let eval_opts = Conll18EvalOptions::new().with_multiple_roots_okay(true);
    let conll = evaluate_documents_with_options(dd, &pred_doc, &eval_opts)?;
    Ok((conll.get("Lemmas").map(|m| m.f1), acc))
}

// ===========================================================================
// Part 2: Contextual Lemma Classifier Trainer & Bundle Merger
// ===========================================================================

/// Configuration for [`LemmaClassifierTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaClassifierTrainerConfig {
    /// Backbone architecture (`Lstm` or `Transformer`).
    pub model_type: LemmaClassifierKind,
    /// BiLSTM hidden dimension per direction (upstream default `128`).
    pub hidden_dim: usize,
    /// UPOS tag embedding dimensionality (`0` disables `upos_emb`).
    pub upos_emb_dim: usize,
    /// Context UPOS dropout probability in `[0.0, 1.0)`.
    pub upos_dropout: f64,
    /// Attention heads (`0` uses BiLSTM; `> 0` uses causal multi-head self-attention).
    pub num_heads: usize,
    /// Whether forward and backward `CharLm` representations are concatenated.
    pub use_charlm: bool,
    /// Optional Transformer backbone identifier or local directory path.
    pub bert_model: Option<String>,
    /// Intermediate MLP hidden width (upstream default `64`).
    pub mlp_hidden_dim: usize,
    /// When `true`, weights cross-entropy inversely by class frequency (`weighted_loss`).
    pub weighted_loss: bool,
    /// Minibatch size.
    pub batch_size: usize,
    /// Optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Learning-rate schedule configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Common training loop configuration (defaults to maximizing `ConfusionMatrix` `"weighted_f1"`).
    pub training: TrainingConfig,
    /// Snapshot retention strategy under `checkpoints/`.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Compute device specifier (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for LemmaClassifierTrainerConfig {
    fn default() -> Self {
        Self::lstm(128)
    }
}

impl LemmaClassifierTrainerConfig {
    /// Creates an LSTM (or causal Self-Attention) [`LemmaClassifierTrainerConfig`].
    pub fn lstm(hidden_dim: usize) -> Self {
        let training = TrainingConfig::default()
            .with_monitor("weighted_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(DEFAULT_LEMMA_GRAD_CLIP)));
        Self {
            model_type: LemmaClassifierKind::Lstm,
            hidden_dim,
            upos_emb_dim: 0,
            upos_dropout: 0.0,
            num_heads: 0,
            use_charlm: false,
            bert_model: None,
            mlp_hidden_dim: 64,
            weighted_loss: false,
            batch_size: 32,
            optimizer: OptimizerConfig::new("adam", DEFAULT_LEMMA_LR),
            lr_schedule: LrScheduleConfig::Constant,
            training,
            checkpoint_strategy: CheckpointingStrategy::default(),
            device: "cpu".to_string(),
        }
    }

    /// Creates a Transformer-backed [`LemmaClassifierTrainerConfig`].
    pub fn transformer(bert_model: impl Into<String>) -> Self {
        let mut cfg = Self::lstm(0);
        cfg.model_type = LemmaClassifierKind::Transformer;
        cfg.bert_model = Some(bert_model.into());
        cfg
    }

    /// Configures causal multi-head self-attention (`num_heads > 0`) vs BiLSTM (`0`).
    pub const fn with_num_heads(mut self, num_heads: usize) -> Self {
        self.num_heads = num_heads;
        self
    }

    /// Sets UPOS embedding dimension and context UPOS dropout.
    pub const fn with_upos(mut self, upos_emb_dim: usize, upos_dropout: f64) -> Self {
        self.upos_emb_dim = upos_emb_dim;
        self.upos_dropout = upos_dropout;
        self
    }

    /// Enables or disables inverse-frequency class-weighted cross-entropy loss.
    pub const fn with_weighted_loss(mut self, weighted_loss: bool) -> Self {
        self.weighted_loss = weighted_loss;
        self
    }

    /// Sets MLP hidden dimension.
    pub const fn with_mlp_hidden_dim(mut self, mlp_hidden_dim: usize) -> Self {
        self.mlp_hidden_dim = mlp_hidden_dim;
        self
    }

    /// Enables or disables forward/backward `CharLm` features.
    pub const fn with_use_charlm(mut self, use_charlm: bool) -> Self {
        self.use_charlm = use_charlm;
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

    /// Validates hyperparameters, returning `E510` on error.
    pub fn validate(&self) -> Result<()> {
        if self.mlp_hidden_dim == 0 || self.batch_size == 0 {
            return Err(StanzaError::training(
                "LemmaClassifierTrainerConfig requires positive mlp_hidden_dim and batch_size",
            ));
        }
        if !self.upos_dropout.is_finite() || !(0.0..1.0).contains(&self.upos_dropout) {
            return Err(StanzaError::training(format!(
                "LemmaClassifierTrainerConfig::upos_dropout must be in [0.0, 1.0), got {}",
                self.upos_dropout
            )));
        }
        if self.model_type == LemmaClassifierKind::Lstm
            && self.num_heads == 0
            && self.hidden_dim == 0
        {
            return Err(StanzaError::training(
                "LSTM LemmaClassifierTrainerConfig requires hidden_dim > 0 when num_heads == 0",
            ));
        }
        self.training.validate()?;
        self.checkpoint_strategy.validate()?;
        Ok(())
    }
}

/// Single contextual lemma disambiguation example.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LemmaClassifierExample {
    /// Context sentence words.
    pub words: Vec<String>,
    /// Context sentence UPOS tags (must match `words.len()`).
    pub upos: Vec<String>,
    /// 0-indexed position of the ambiguous target word inside `words`.
    pub target_index: usize,
    /// Gold disambiguated lemma label for `words[target_index]`.
    pub gold_lemma: String,
}

impl LemmaClassifierExample {
    /// Creates a validated [`LemmaClassifierExample`], rejecting invalid indices or mismatched lengths with `E511`.
    pub fn new(
        words: Vec<String>,
        upos: Vec<String>,
        target_index: usize,
        gold_lemma: impl Into<String>,
    ) -> Result<Self> {
        if words.is_empty() || words.len() != upos.len() || target_index >= words.len() {
            return Err(StanzaError::dataset(format!(
                "invalid LemmaClassifierExample: words={}, upos={}, target_index={target_index}",
                words.len(),
                upos.len()
            )));
        }
        let gold_lemma = gold_lemma.into();
        if gold_lemma.is_empty() || gold_lemma == "_" {
            return Err(StanzaError::dataset(
                "LemmaClassifierExample requires non-empty gold_lemma",
            ));
        }
        Ok(Self {
            words,
            upos,
            target_index,
            gold_lemma,
        })
    }
}

/// Dataset of [`LemmaClassifierExample`] records supporting both CoNLL-U extraction and structured input.
#[derive(Debug, Clone)]
pub struct LemmaClassifierDataset {
    examples: Vec<LemmaClassifierExample>,
    target_words: BTreeSet<String>,
    target_upos: BTreeSet<String>,
}

impl LemmaClassifierDataset {
    /// Constructs a [`LemmaClassifierDataset`] from structured examples and explicit target filters.
    pub fn new(
        examples: Vec<LemmaClassifierExample>,
        target_words: BTreeSet<String>,
        target_upos: BTreeSet<String>,
    ) -> Result<Self> {
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "LemmaClassifierDataset requires at least one example",
            ));
        }
        let norm_words: BTreeSet<String> =
            target_words.into_iter().map(|w| w.to_lowercase()).collect();
        if norm_words.is_empty() || target_upos.is_empty() {
            return Err(StanzaError::dataset(
                "LemmaClassifierDataset requires non-empty target_words and target_upos",
            ));
        }
        Ok(Self {
            examples,
            target_words: norm_words,
            target_upos,
        })
    }

    /// Extracts matching contextual lemma examples directly from a gold CoNLL-U [`Document`].
    pub fn from_document(
        doc: &Document,
        target_words: &BTreeSet<String>,
        target_upos: &BTreeSet<String>,
    ) -> Result<Self> {
        let norm_words: BTreeSet<String> = target_words.iter().map(|w| w.to_lowercase()).collect();
        let mut examples = Vec::new();
        for sent in doc.sentences() {
            let words: Vec<String> = sent.words().map(|w| w.text().to_string()).collect();
            let upos: Vec<String> = sent
                .words()
                .map(|w| w.upos().unwrap_or("_").to_string())
                .collect();
            for (idx, w) in sent.words().enumerate() {
                let lower = w.text().to_lowercase();
                let u = w.upos().unwrap_or("_");
                if norm_words.contains(&lower)
                    && target_upos.contains(u)
                    && let Some(lemma) = w.lemma()
                    && !lemma.is_empty()
                    && lemma != "_"
                {
                    examples.push(LemmaClassifierExample::new(
                        words.clone(),
                        upos.clone(),
                        idx,
                        lemma,
                    )?);
                }
            }
        }
        Self::new(examples, norm_words, target_upos.clone())
    }

    /// Returns extracted examples.
    pub fn examples(&self) -> &[LemmaClassifierExample] {
        &self.examples
    }

    /// Returns lowercased target words.
    pub const fn target_words(&self) -> &BTreeSet<String> {
        &self.target_words
    }

    /// Returns target UPOS tags.
    pub const fn target_upos(&self) -> &BTreeSet<String> {
        &self.target_upos
    }
}

impl Dataset<LemmaClassifierExample> for LemmaClassifierDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<LemmaClassifierExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "LemmaClassifierDataset index {index} out of bounds for length {}",
                self.examples.len()
            ))
        })
    }
}

/// Collated minibatch for [`LemmaClassifierModel`].
#[derive(Debug, Clone)]
pub struct LemmaClassifierBatch {
    pos_indices: Vec<usize>,
    sentences: Vec<Vec<String>>,
    upos_tags: Vec<Vec<String>>,
    gold_labels: Vec<usize>,
    gold_strings: Vec<String>,
}

/// Collates [`LemmaClassifierExample`]s into a [`LemmaClassifierBatch`].
#[derive(Debug, Clone)]
pub struct LemmaClassifierBatcher {
    label_decoder: BTreeMap<String, usize>,
}

impl LemmaClassifierBatcher {
    /// Creates a [`LemmaClassifierBatcher`] using `label_decoder`.
    pub const fn new(label_decoder: BTreeMap<String, usize>) -> Self {
        Self { label_decoder }
    }
}

impl Batcher<LemmaClassifierExample, LemmaClassifierBatch> for LemmaClassifierBatcher {
    fn batch(
        &self,
        items: Vec<LemmaClassifierExample>,
        _device: &ComputeDevice,
    ) -> Result<LemmaClassifierBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset(
                "LemmaClassifierBatcher received empty batch",
            ));
        }
        let mut pos_indices = Vec::with_capacity(items.len());
        let mut sentences = Vec::with_capacity(items.len());
        let mut upos_tags = Vec::with_capacity(items.len());
        let mut gold_labels = Vec::with_capacity(items.len());
        let mut gold_strings = Vec::with_capacity(items.len());

        for ex in items {
            let label_id = *self.label_decoder.get(&ex.gold_lemma).ok_or_else(|| {
                StanzaError::dataset(format!(
                    "lemma label '{}' is absent from LemmaClassifier label_decoder",
                    ex.gold_lemma
                ))
            })?;
            pos_indices.push(ex.target_index);
            sentences.push(ex.words);
            upos_tags.push(ex.upos);
            gold_labels.push(label_id);
            gold_strings.push(ex.gold_lemma);
        }
        Ok(LemmaClassifierBatch {
            pos_indices,
            sentences,
            upos_tags,
            gold_labels,
            gold_strings,
        })
    }
}

/// Strongly typed report returned by [`LemmaClassifierTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaClassifierTrainingReport {
    /// Underlying [`crate::engine::TrainingEngine`] run report.
    pub training: TrainingReport,
    /// Architecture family (`Lstm` or `Transformer`).
    pub model_type: LemmaClassifierKind,
    /// Number of output lemma classes.
    pub num_classes: usize,
    /// Best validation `ConfusionMatrix` weighted F1 score, if validation ran.
    pub best_weighted_f1: Option<f64>,
    /// Best validation exact accuracy, if validation ran.
    pub best_accuracy: Option<f64>,
    /// Path to persisted standalone `best/` classifier bundle, if `output_dir` was supplied.
    pub best_bundle_dir: Option<PathBuf>,
}

struct TrainableLemmaClassifier {
    model: Arc<LemmaClassifierModel>,
    class_weights: Option<Vec<f32>>,
}

impl TrainableLemmaClassifier {
    fn compute_loss(
        &self,
        batch: &LemmaClassifierBatch,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let logits = self.model.forward(
            &batch.pos_indices,
            &batch.sentences,
            &batch.upos_tags,
            mode,
            rng,
        )?;
        weighted_cross_entropy(&logits, &batch.gold_labels, self.class_weights.as_deref())
    }
}

impl TrainableModel for TrainableLemmaClassifier {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "lemma_classifier"
    }

    fn export_checkpoint(&self) -> Result<Checkpoint> {
        self.model.to_checkpoint()
    }
}

impl TrainStep<LemmaClassifierBatch> for TrainableLemmaClassifier {
    fn train_step(
        &self,
        batch: &LemmaClassifierBatch,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let loss = self.compute_loss(batch, mode, rng)?;
        Ok(TrainStepOutput::new(loss, batch.gold_labels.len()))
    }
}

impl EvalStep<LemmaClassifierBatch> for TrainableLemmaClassifier {
    fn eval_step(
        &self,
        batch: &LemmaClassifierBatch,
        mode: ExecutionMode,
    ) -> Result<EvalStepOutput> {
        let loss_tensor = self.compute_loss(batch, mode, None)?;
        let out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.gold_labels.len())?;
        let preds = self
            .model
            .predict(&batch.pos_indices, &batch.sentences, &batch.upos_tags)?;
        let cm = ConfusionMatrix::from_pairs(&batch.gold_strings, &preds)?;
        Ok(out
            .with_metric("weighted_f1", cm.weighted_f1())
            .with_metric("accuracy", cm.accuracy()))
    }
}

/// High-level contextual lemma disambiguation classifier trainer (`BiLSTM`, Causal Self-Attention,
/// and `Transformer` variants).
#[derive(Clone)]
pub struct LemmaClassifierTrainer {
    config: LemmaClassifierTrainerConfig,
    pretrain: Option<Arc<Pretrain>>,
    charmodel_forward: Option<Arc<CharLm>>,
    charmodel_backward: Option<Arc<CharLm>>,
    embedder: Option<Arc<dyn ContextualEmbedder>>,
}

impl std::fmt::Debug for LemmaClassifierTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LemmaClassifierTrainer")
            .field("config", &self.config)
            .field("has_pretrain", &self.pretrain.is_some())
            .field("has_forward_charlm", &self.charmodel_forward.is_some())
            .field("has_backward_charlm", &self.charmodel_backward.is_some())
            .field("has_embedder", &self.embedder.is_some())
            .finish()
    }
}

impl LemmaClassifierTrainer {
    /// Creates a validated [`LemmaClassifierTrainer`].
    pub fn new(config: LemmaClassifierTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pretrain: None,
            charmodel_forward: None,
            charmodel_backward: None,
            embedder: None,
        })
    }

    /// Attaches a frozen [`Pretrain`] (required for `LemmaClassifierKind::Lstm`).
    pub fn with_pretrain(mut self, pretrain: Arc<Pretrain>) -> Self {
        self.pretrain = Some(pretrain);
        self
    }

    /// Attaches optional frozen forward and backward [`CharLm`] models.
    pub fn with_charlms(mut self, forward: Arc<CharLm>, backward: Arc<CharLm>) -> Self {
        self.charmodel_forward = Some(forward);
        self.charmodel_backward = Some(backward);
        self
    }

    /// Attaches a [`ContextualEmbedder`] (required for `LemmaClassifierKind::Transformer`).
    pub fn with_contextual_embedder(mut self, embedder: Arc<dyn ContextualEmbedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Returns the trainer configuration.
    pub const fn config(&self) -> &LemmaClassifierTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`LemmaClassifierModel`] from structured [`LemmaClassifierDataset`]s.
    pub fn train(
        &self,
        train_dataset: &LemmaClassifierDataset,
        dev_dataset: Option<&LemmaClassifierDataset>,
        output_dir: Option<&Path>,
    ) -> Result<(LemmaClassifierModel, LemmaClassifierTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_dataset,
            dev_dataset,
            output_dir,
            None,
            Vec::new(),
        )
    }

    /// Trains a fresh [`LemmaClassifierModel`] directly from gold CoNLL-U [`Document`]s.
    pub fn train_from_document(
        &self,
        train_doc: &Document,
        dev_doc: Option<&Document>,
        target_words: &BTreeSet<String>,
        target_upos: &BTreeSet<String>,
        output_dir: Option<&Path>,
    ) -> Result<(LemmaClassifierModel, LemmaClassifierTrainingReport)> {
        let train_ds = LemmaClassifierDataset::from_document(train_doc, target_words, target_upos)?;
        let dev_ds = match dev_doc {
            Some(dd) => Some(LemmaClassifierDataset::from_document(
                dd,
                target_words,
                target_upos,
            )?),
            None => None,
        };
        self.train(&train_ds, dev_ds.as_ref(), output_dir)
    }

    /// Trains or losslessly resumes a [`LemmaClassifierModel`] from `resume_from`.
    pub fn train_or_resume(
        &self,
        train_dataset: &LemmaClassifierDataset,
        dev_dataset: Option<&LemmaClassifierDataset>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(LemmaClassifierModel, LemmaClassifierTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_dataset,
            dev_dataset,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a [`LemmaClassifierModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_dataset: &LemmaClassifierDataset,
        dev_dataset: Option<&LemmaClassifierDataset>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(LemmaClassifierModel, LemmaClassifierTrainingReport)> {
        // DD:DQ-223 — Trains BiLSTM, Causal Self-Attention, or Transformer contextual lemma classifiers with ConfusionMatrix weighted F1.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;

        let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut known_words_set: BTreeSet<String> = BTreeSet::new();
        let mut upos_set: BTreeSet<String> = BTreeSet::new();
        for ex in train_dataset.examples() {
            *label_counts.entry(ex.gold_lemma.clone()).or_insert(0) += 1;
            for w in &ex.words {
                known_words_set.insert(w.to_lowercase());
            }
            for u in &ex.upos {
                upos_set.insert(u.clone());
            }
        }
        if label_counts.is_empty() {
            return Err(StanzaError::dataset(
                "LemmaClassifierTrainer found zero label classes in training dataset",
            ));
        }

        let mut label_decoder: BTreeMap<String, usize> = BTreeMap::new();
        let mut class_counts: Vec<usize> = Vec::with_capacity(label_counts.len());
        for (idx, (label, cnt)) in label_counts.into_iter().enumerate() {
            label_decoder.insert(label, idx);
            class_counts.push(cnt);
        }
        let num_classes = label_decoder.len();

        let class_weights = if self.config.weighted_loss {
            let total: f64 = class_counts.iter().map(|&c| c as f64).sum();
            let weights: Vec<f32> = class_counts
                .iter()
                .map(|&c| (total / ((num_classes as f64) * (c.max(1) as f64))) as f32)
                .collect();
            Some(weights)
        } else {
            None
        };

        let mut model_cfg = match self.config.model_type {
            LemmaClassifierKind::Lstm => LemmaClassifierConfig::lstm(self.config.hidden_dim),
            LemmaClassifierKind::Transformer => LemmaClassifierConfig::transformer(
                self.config
                    .bert_model
                    .clone()
                    .unwrap_or_else(|| "local_transformer".to_string()),
            ),
            _ => LemmaClassifierConfig::lstm(self.config.hidden_dim),
        };
        model_cfg.upos_emb_dim = self.config.upos_emb_dim;
        model_cfg.upos_dropout = self.config.upos_dropout;
        model_cfg.num_heads = self.config.num_heads;
        model_cfg.use_charlm = self.config.use_charlm;
        model_cfg.mlp_hidden_dim = self.config.mlp_hidden_dim;

        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = match self.config.model_type {
            LemmaClassifierKind::Lstm => {
                let pt = self.pretrain.clone().ok_or_else(|| {
                    StanzaError::training(
                        "LSTM LemmaClassifierTrainer requires a Pretrain attached via with_pretrain",
                    )
                })?;
                let mut known_words = vec![
                    "<PAD>".to_string(),
                    "<UNK>".to_string(),
                    "<EMPTY>".to_string(),
                    "<ROOT>".to_string(),
                ];
                known_words.extend(known_words_set);

                let upos_to_id = if self.config.upos_emb_dim > 0 {
                    let mut m = BTreeMap::new();
                    m.insert("<PAD>".to_string(), 0usize);
                    m.insert("<UNK>".to_string(), 1usize);
                    for (i, u) in upos_set.into_iter().enumerate() {
                        m.insert(u, i + 2);
                    }
                    Some(m)
                } else {
                    None
                };

                LemmaClassifierModel::new_lstm(
                    model_cfg,
                    label_decoder.clone(),
                    train_dataset.target_words().clone(),
                    train_dataset.target_upos().clone(),
                    known_words,
                    upos_to_id,
                    pt,
                    self.charmodel_forward.clone(),
                    self.charmodel_backward.clone(),
                    device.clone(),
                    &mut init_rng,
                )?
            }
            LemmaClassifierKind::Transformer => {
                let emb = self.embedder.clone().ok_or_else(|| {
                    StanzaError::training(
                        "Transformer LemmaClassifierTrainer requires a ContextualEmbedder attached via with_contextual_embedder",
                    )
                })?;
                LemmaClassifierModel::new_transformer(
                    model_cfg,
                    label_decoder.clone(),
                    train_dataset.target_words().clone(),
                    train_dataset.target_upos().clone(),
                    emb,
                    device.clone(),
                    &mut init_rng,
                )?
            }
            _ => {
                return Err(StanzaError::training(
                    "unsupported LemmaClassifierKind variant",
                ));
            }
        };

        let batcher = LemmaClassifierBatcher::new(label_decoder);
        let train_loader = DataLoader::new(
            train_dataset.clone(),
            batcher.clone(),
            DataLoaderConfig::new(self.config.batch_size)
                .with_shuffle(true)
                .with_seed(self.config.training.seed),
            device.clone(),
        )?;

        let eval_loader_owned = match dev_dataset {
            Some(dd) => {
                let eval_bs = dd.len().max(1);
                Some(DataLoader::new(
                    dd.clone(),
                    batcher,
                    DataLoaderConfig::new(eval_bs).with_shuffle(false),
                    device.clone(),
                )?)
            }
            None => None,
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<LemmaClassifierBatch>> = eval_loader_owned
            .as_ref()
            .map(|l| l as &dyn EpochDataLoader<LemmaClassifierBatch>);

        let trainable = TrainableLemmaClassifier {
            model: Arc::new(model),
            class_weights,
        };

        let mut optimizer = build_optimizer(&self.config.optimizer)?;
        let mut scheduler = build_lr_scheduler(self.config.optimizer.lr, &self.config.lr_schedule)?;

        let mut train_cfg = self.config.training.clone();
        train_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if eval_loader_owned.is_none() && train_cfg.monitor_metric == "weighted_f1" {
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
            LemmaClassifierModel::load(
                best_dir,
                device,
                &CheckpointLoadOptions::new(),
                self.pretrain.clone(),
                self.charmodel_forward.clone(),
                self.charmodel_backward.clone(),
                self.embedder.clone(),
            )?
        } else {
            let ckpt = trainable.model.to_checkpoint()?;
            LemmaClassifierModel::from_checkpoint(
                &ckpt,
                device,
                self.pretrain.clone(),
                self.charmodel_forward.clone(),
                self.charmodel_backward.clone(),
                self.embedder.clone(),
            )?
        };

        let best_epoch_metrics = report
            .best_epoch
            .and_then(|be| report.history.iter().find(|e| e.epoch == be))
            .or_else(|| report.history.last());

        let summary = LemmaClassifierTrainingReport {
            best_weighted_f1: best_epoch_metrics
                .and_then(|e| e.eval_metrics.get("weighted_f1").copied()),
            best_accuracy: best_epoch_metrics.and_then(|e| e.eval_metrics.get("accuracy").copied()),
            training: report,
            model_type: self.config.model_type,
            num_classes,
            best_bundle_dir,
        };

        Ok((final_model, summary))
    }
}

/// Attaches ordered contextual [`LemmaClassifierModel`]s (`classifiers[0]` has highest precedence)
/// onto a primary [`LemmaModel`], and optionally persists the merged canonical `safetensors` bundle
/// containing `contextual.{i}.*` tensors and `metadata.extras["contextual"]`.
pub fn attach_contextual_classifiers(
    lemma_model: &LemmaModel,
    classifiers: Vec<Arc<LemmaClassifierModel>>,
    output_bundle_dir: Option<&Path>,
) -> Result<LemmaModel> {
    // DD:DQ-223 — Merges contextual LemmaClassifier models under contextual.{i}.* into the primary LemmaModel bundle.
    if classifiers.is_empty() {
        return Err(StanzaError::training(
            "attach_contextual_classifiers requires at least one LemmaClassifierModel",
        ));
    }
    let merged = lemma_model.clone().with_contextual_lemmatizers(classifiers);
    if let Some(dir) = output_bundle_dir {
        merged.save_bundle(dir)?;
    }
    Ok(merged)
}

fn weighted_cross_entropy(
    logits: &Tensor,
    targets: &[usize],
    class_weights: Option<&[f32]>,
) -> Result<Tensor> {
    let dims = logits.dims();
    if dims.len() != 2 || dims[0] != targets.len() {
        return Err(StanzaError::training(format!(
            "weighted_cross_entropy shape mismatch: logits={}, targets={}",
            logits.shape(),
            targets.len()
        )));
    }
    let (n, c) = (dims[0], dims[1]);
    if n == 0 {
        return Tensor::zeros([], logits.dtype(), &logits.device());
    }
    let log_probs = logits.log_softmax(1)?;
    let mut cls_u32 = Vec::with_capacity(n);
    for &t in targets {
        if t >= c {
            return Err(StanzaError::training(format!(
                "class target {t} out of bounds for {c} classes"
            )));
        }
        cls_u32.push(t as u32);
    }
    let dev = logits.device();
    let idx_t = Tensor::from_slice_u32(&cls_u32, [n, 1], &dev)?;
    let gathered = log_probs.gather(&idx_t, 1)?.squeeze(1)?; // [n]
    let neg_nll = gathered.neg()?;

    if let Some(weights) = class_weights {
        if weights.len() != c {
            return Err(StanzaError::training(format!(
                "class_weights length ({}) does not match num_classes ({c})",
                weights.len()
            )));
        }
        let sample_w: Vec<f32> = targets.iter().map(|&t| weights[t]).collect();
        let w_sum: f64 = sample_w.iter().map(|&w| f64::from(w)).sum();
        let w_t = Tensor::from_slice_f32(&sample_w, [n], &dev)?;
        let weighted = neg_nll.mul(&w_t)?;
        let denom = if w_sum > 0.0 { w_sum } else { 1.0 };
        weighted.sum_all()?.affine(1.0 / denom, 0.0)
    } else {
        neg_nll.mean_all()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::prep::{PretrainBuildConfig, build_pretrain_from_reader, load_conllu_corpus_str};

    fn assert_send_sync<T: Send + Sync>() {}

    const LEMMA_SAMPLE_CONLLU: &str = "\
# sent_id = 1
# text = Cats ran fast.
1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_
2\tran\trun\tVERB\tVBD\t_\t0\troot\t_\t_
3\tfast\tfast\tADV\tRB\t_\t2\tadvmod\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

# sent_id = 2
# text = Dogs sat here.
1\tDogs\tdog\tNOUN\tNNS\t_\t2\tnsubj\t_\t_
2\tsat\tsit\tVERB\tVBD\t_\t0\troot\t_\t_
3\there\there\tADV\tRB\t_\t2\tadvmod\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_
";

    const CONTEXTUAL_CONLLU: &str = "\
# sent_id = 1
# text = She saw a saw.
1\tShe\tshe\tPRON\tPRP\t_\t2\tnsubj\t_\t_
2\tsaw\tsee\tVERB\tVBD\t_\t0\troot\t_\t_
3\ta\ta\tDET\tDT\t_\t4\tdet\t_\t_
4\tsaw\tsaw\tNOUN\tNN\t_\t2\tobj\t_\tSpaceAfter=No
5\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

# sent_id = 2
# text = He saw the saw.
1\tHe\the\tPRON\tPRP\t_\t2\tnsubj\t_\t_
2\tsaw\tsaw_verb\tVERB\tVBD\t_\t0\troot\t_\t_
3\tthe\tthe\tDET\tDT\t_\t4\tdet\t_\t_
4\tsaw\tsaw\tNOUN\tNN\t_\t2\tobj\t_\tSpaceAfter=No
5\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_
";

    #[test]
    fn lemma_and_classifier_types_are_send_and_sync() {
        assert_send_sync::<LemmaTrainerConfig>();
        assert_send_sync::<LemmaExample>();
        assert_send_sync::<LemmaDataset>();
        assert_send_sync::<LemmaBatch>();
        assert_send_sync::<LemmaBatcher>();
        assert_send_sync::<LemmaTrainer>();
        assert_send_sync::<LemmaTrainingReport>();
        assert_send_sync::<LemmaClassifierTrainerConfig>();
        assert_send_sync::<LemmaClassifierExample>();
        assert_send_sync::<LemmaClassifierDataset>();
        assert_send_sync::<LemmaClassifierBatch>();
        assert_send_sync::<LemmaClassifierBatcher>();
        assert_send_sync::<LemmaClassifierTrainer>();
        assert_send_sync::<LemmaClassifierTrainingReport>();
    }

    #[test]
    fn lemma_dict_only_and_neural_mixloss_copy_train_and_resume() {
        let base_dir =
            std::env::temp_dir().join(format!("stanza_lemma_trainer_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_dir);
        let dict_dir = base_dir.join("dict");
        let full_dir = base_dir.join("full");
        let split_dir = base_dir.join("split");

        let doc = load_conllu_corpus_str(LEMMA_SAMPLE_CONLLU, None).unwrap();

        // 1. dict_only fast path.
        let (dict_m, dict_rep) =
            LemmaTrainer::new(LemmaTrainerConfig::new("en").with_dict_only(true))
                .unwrap()
                .train(&doc, Some(&doc), Some(&dict_dir))
                .unwrap();
        assert!(dict_rep.dict_only);
        assert!(dict_rep.caseless);
        assert!(dict_rep.has_informative_lemmas);
        assert!((dict_rep.best_lemmas_f1.unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(
            dict_m
                .predict_lemmas(&[("Cats", "NOUN"), ("ran", "VERB")])
                .unwrap(),
            vec!["cat".to_string(), "run".to_string()]
        );

        // 2. Neural MixLoss + copy_gate path + resume trajectory check.
        let cfg = LemmaTrainerConfig::new("en")
            .with_dims(8, 16)
            .with_dropouts(0.0, 0.0, 0.0)
            .with_edit_and_copy(true, 1.0, true)
            .with_ensemble_dict(false)
            .with_batch_size(4)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(4).with_seed(13))
            .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);

        let (_m_full, rep_full) = LemmaTrainer::new(cfg.clone())
            .unwrap()
            .train(&doc, Some(&doc), Some(&full_dir))
            .unwrap();
        let hist = &rep_full.training.as_ref().unwrap().history;
        assert!(
            hist[3].train_loss < hist[0].train_loss,
            "expected lemma loss decrease: first={}, last={}",
            hist[0].train_loss,
            hist[3].train_loss
        );

        // Interrupt at epoch 2 and resume through epoch 4.
        let mut cfg_p1 = cfg.clone();
        cfg_p1.training.max_epochs = 2;
        LemmaTrainer::new(cfg_p1)
            .unwrap()
            .train(&doc, Some(&doc), Some(&split_dir))
            .unwrap();
        let snap2 = split_dir.join("checkpoints").join("epoch_000002");
        let (_m_p2, rep_p2) = LemmaTrainer::new(cfg)
            .unwrap()
            .train_or_resume(&doc, Some(&doc), Some(&split_dir), Some(&snap2))
            .unwrap();
        let p2_hist = &rep_p2.training.as_ref().unwrap().history;
        for (a, b) in hist[2..].iter().zip(p2_hist.iter()) {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        // Empty document rejected with E511.
        let empty = Document::new(Vec::new());
        assert_eq!(
            LemmaTrainer::new(LemmaTrainerConfig::new("en"))
                .unwrap()
                .train(&empty, None, None)
                .unwrap_err()
                .code(),
            "E511"
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn lemma_classifier_trains_merges_into_lemma_bundle_and_runs_in_lemma_processor() {
        let base_dir = std::env::temp_dir().join(format!(
            "stanza_lemma_ctx_merge_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        let merged_dir = base_dir.join("merged_lemma_bundle");

        let doc = load_conllu_corpus_str(CONTEXTUAL_CONLLU, None).unwrap();
        let (pt, _) = build_pretrain_from_reader(
            Cursor::new(
                "6 4\nshe 1 0 0 0\nhe 0 1 0 0\nsaw 0 0 1 0\na 0 0 0 1\nthe 0 0 0 1\n. 1 1 0 0\n",
            ),
            &PretrainBuildConfig::new().with_lang("en"),
            &ComputeDevice::cpu(),
        )
        .unwrap();
        let pt = Arc::new(pt);

        // 1. Train base dict_only LemmaModel.
        let (base_lemma, _) = LemmaTrainer::new(LemmaTrainerConfig::new("en").with_dict_only(true))
            .unwrap()
            .train(&doc, None, None)
            .unwrap();

        // 2. Train BiLSTM contextual classifier with weighted_loss from CoNLL-U.
        let mut target_words = BTreeSet::new();
        target_words.insert("saw".to_string());
        let mut target_upos = BTreeSet::new();
        target_upos.insert("VERB".to_string());

        let clf_cfg = LemmaClassifierTrainerConfig::lstm(8)
            .with_upos(4, 0.0)
            .with_mlp_hidden_dim(8)
            .with_weighted_loss(true)
            .with_batch_size(2)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(5).with_seed(17));

        let (clf, clf_rep) = LemmaClassifierTrainer::new(clf_cfg)
            .unwrap()
            .with_pretrain(Arc::clone(&pt))
            .train_from_document(&doc, Some(&doc), &target_words, &target_upos, None)
            .unwrap();
        assert_eq!(clf_rep.num_classes, 2);
        assert!(clf_rep.best_weighted_f1.is_some());
        assert!(clf_rep.training.history[4].train_loss < clf_rep.training.history[0].train_loss);

        // 3. Also exercise Causal Self-Attention variant on structured input.
        let attn_cfg = LemmaClassifierTrainerConfig::lstm(8)
            .with_num_heads(2)
            .with_mlp_hidden_dim(8)
            .with_batch_size(2)
            .with_optimizer(OptimizerConfig::new("adam", 0.05))
            .with_lr_schedule(LrScheduleConfig::Constant)
            .with_training(TrainingConfig::new(2).with_seed(21));
        let struct_ds =
            LemmaClassifierDataset::from_document(&doc, &target_words, &target_upos).unwrap();
        let (_attn_clf, attn_rep) = LemmaClassifierTrainer::new(attn_cfg)
            .unwrap()
            .with_pretrain(Arc::clone(&pt))
            .train(&struct_ds, None, None)
            .unwrap();
        assert_eq!(attn_rep.num_classes, 2);

        // 4. Merge classifier under contextual.0.* into primary LemmaModel bundle & reload via LemmaModel::load_with_aux.
        let merged =
            attach_contextual_classifiers(&base_lemma, vec![Arc::new(clf)], Some(&merged_dir))
                .unwrap();
        assert_eq!(merged.contextual_lemmatizers().len(), 1);

        let reloaded = LemmaModel::load_with_aux(
            &merged_dir,
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            Some(pt),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(reloaded.contextual_lemmatizers().len(), 1);

        let proc = LemmaProcessor::new(Arc::new(reloaded));
        let mut stripped = strip_annotations(&doc, AnnotationStripTarget::Lemma).unwrap();
        proc.process(&mut stripped).unwrap();
        assert!(
            stripped.sentences()[0]
                .words()
                .nth(1)
                .unwrap()
                .lemma()
                .is_some()
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }
}
