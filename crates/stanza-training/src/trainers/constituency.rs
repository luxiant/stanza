//! Transition-based neural constituency parser trainer and multi-checkpoint ensemble builder
//! (`ConstituencyTrainer`, `build_constituency_ensemble`, `DQ-233`).
//!
//! Aligns with `stanza/models/constituency/{trainer,tree_reader,ensemble}.py` and layer-6
//! `ConstituencyModel` / `ConstituencyEnsemble`:
//! - Loads and normalizes Penn Treebank `Tree` corpora (optional `prune_none`,
//!   `simplify_labels`, deterministic deduplication), reports `TreebankStats`, auto-computes
//!   `unary_limit`, computes `rare_words` via `rare_word_threshold` (default `0.02`), and extracts
//!   validated oracle transition sequences (rejecting empty corpora, malformed leaves, or oracle
//!   failures with `StanzaError::Dataset` `E511`).
//! - Supports optional frozen `Pretrain`, forward/backward `CharLm`, and local Hugging Face
//!   `ContextualEmbedder` (wrapped in `FrozenEvalEmbedder` when frozen, or PEFT `'bert_lora'`
//!   via auxiliary `ParamStore` with differential learning rate `lr * bert_learning_rate`).
//! - Trains and resumes deterministically through `TrainingEngine` (including deterministic
//!   training-time rare-word `<UNK>` replacement via `rare_word_prob`), evaluates validation trees
//!   with `evaluate_trees_with_options` (Evalb Labeled F1 primary metric), and atomically writes
//!   `best/` bundles immediately loadable by `ConstituencyProcessor`.
//! - Packages multiple compatible checkpoints into a canonical `DQ-169` single ensemble bundle
//!   (`models.{i}.*` + `weighted_sum`) via [`build_constituency_ensemble`].

// DD:DQ-233 — Implements ConstituencyTrainer with PTB normalization, oracle transitions, Evalb F1 eval, LoRA aux training, and DQ-169 ensemble bundler.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::{Document, Tree};
use stanza_infra::{Result, StanzaError};
use stanza_models::bridge::load_transformer_embedder;
use stanza_models::constituency::{
    ConstituencyComposition, ConstituencyConfig, ConstituencyEnsemble, ConstituencyModel,
    ConstituencyVocabs, DEFAULT_UNARY_LIMIT, ParserState, SentenceBoundary, Transition,
    TransitionScheme, build_transition_sequence, collect_open_nodes,
};
use stanza_nn::{
    CharLm, Checkpoint, CheckpointLoadOptions, CheckpointValue, ComputeDevice, ContextualEmbedder,
    DeterministicRng, ExecutionMode, LoraConfig, ParamStore, Pretrain, Tensor,
};

use crate::dataset::{Batcher, DataLoader, DataLoaderConfig, Dataset, EpochDataLoader};
use crate::engine::{
    CheckpointingStrategy, EvalStep, EvalStepOutput, MetricDirection, TrainStep, TrainStepOutput,
    TrainableModel, TrainingCallback, TrainingConfig, TrainingReport,
};
use crate::eval::evalb::{
    EvalbOptions, EvalbReport, TreebankStats, evaluate_trees_with_options, read_treebank_file,
};
use crate::trainers::common::{
    LrScheduleConfig, OptimizerConfig, build_lora_contextual_embedder, build_lr_scheduler,
    build_optimizer, build_training_engine, export_lora_checkpoint, resolve_compute_device,
    wrap_frozen_contextual_embedder,
};

/// Default cumulative frequency cutoff for identifying rare words (`0.02`, matching upstream Stanza).
pub const DEFAULT_RARE_WORD_THRESHOLD: f64 = 0.02;

/// Default probability of replacing a rare leaf word with `<UNK>` during training (`0.02`).
pub const DEFAULT_RARE_WORD_PROB: f64 = 0.02;

/// Configuration for [`ConstituencyTrainer`] (`DQ-233`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConstituencyTrainerConfig {
    /// Transition ordering scheme (default [`TransitionScheme::InOrder`]).
    pub transition_scheme: TransitionScheme,
    /// Sentence boundary sentinel vector policy (default [`SentenceBoundary::Everything`]).
    pub sentence_boundary_vectors: SentenceBoundary,
    /// Constituent composition strategy (default [`ConstituencyComposition::Max`]).
    pub constituency_composition: ConstituencyComposition,
    /// Word BiLSTM and constituent stack hidden dimension (default `512`).
    pub hidden_size: usize,
    /// Transition embedding dimension (default `20`).
    pub transition_embedding_dim: usize,
    /// Transition stack hidden dimension (default `20`).
    pub transition_hidden_size: usize,
    /// POS tag embedding dimension (`0` disables tag embeddings; default `20`).
    pub tag_embedding_dim: usize,
    /// Fine-tuned delta word embedding dimension (default `100`).
    pub delta_embedding_dim: usize,
    /// Number of stacked LSTM layers for word/stack/reduce LSTMs (default `2`).
    pub num_lstm_layers: usize,
    /// Number of Tree-LSTM layers (`1` unless `TreeLstm`/`TreeLstmCx`).
    pub num_tree_lstm_layers: usize,
    /// Number of linear layers in output MLP (default `2`).
    pub num_output_layers: usize,
    /// Optional hidden widths for intermediate output MLP layers (`num_output_layers - 1`).
    pub output_layer_sizes: Option<Vec<usize>>,
    /// Dropout applied to concatenated word encoder inputs (default `0.2`).
    pub word_dropout: f64,
    /// Dropout applied before each output MLP layer (default `0.2`).
    pub predict_dropout: f64,
    /// Dropout applied to LSTM stack / reduce inputs (default `0.2`).
    pub lstm_input_dropout: f64,
    /// Inter-layer LSTM dropout (default `0.0`).
    pub lstm_layer_dropout: f64,
    /// Nonlinearity name (`"relu"`, `"gelu"`, `"tanh"`, `"leaky_relu"`, `"silu"`).
    pub nonlinearity: String,
    /// Whether `dummy_embedding` shares weights with `constituent_open_embedding` (default `true`).
    pub combined_dummy_embedding: bool,
    /// Whether transition sequences operate on reversed sentences (default `false`).
    pub reversed: bool,
    /// Explicit consecutive unary depth limit (`None` auto-computes from training trees).
    pub unary_limit: Option<usize>,
    /// Optional retagger package identifier (`None` implies UPOS).
    pub retag_package: Option<String>,
    /// Tag column used when `retag_package` is set (`"xpos"` or `"upos"`, default `"xpos"`).
    pub retag_method: String,
    /// Sentence batch size for training (default `30`).
    pub batch_size: usize,
    /// Sentence batch size for evaluation/inference (default `50`).
    pub eval_batch_size: usize,
    /// Whether to prune `-NONE-` preterminals and trace leaves before training (default `true`).
    pub prune_none: bool,
    /// Whether to strip functional label suffixes (`NP-SBJ -> NP`) before training (default `false`).
    pub simplify_labels: bool,
    /// Whether to deduplicate identical training trees deterministically (default `false`).
    pub deduplicate_trees: bool,
    /// Cumulative frequency threshold in `[0.0, 1.0]` for marking `rare_words` (default `0.02`).
    pub rare_word_threshold: f64,
    /// Probability in `[0.0, 1.0]` of replacing a rare leaf word with `<UNK>` per training step (default `0.02`).
    pub rare_word_prob: f64,
    /// Path to frozen word-vector [`Pretrain`] bundle/file (optional if injected via [`ConstituencyTrainer::with_pretrain`]).
    pub pretrain_path: Option<PathBuf>,
    /// Optional path to frozen forward [`CharLm`] checkpoint.
    pub forward_charlm_path: Option<PathBuf>,
    /// Optional path to frozen backward [`CharLm`] checkpoint.
    pub backward_charlm_path: Option<PathBuf>,
    /// Optional local Hugging Face Transformer directory.
    pub bert_model_dir: Option<PathBuf>,
    /// Optional number of Transformer hidden layers mixed by `bert_layer_mix`.
    pub bert_hidden_layers: Option<usize>,
    /// Optional PEFT `'bert_lora'` adapter configuration for differential fine-tuning.
    pub lora: Option<LoraConfig>,
    /// Multiplier applied to base optimizer LR for `'bert_lora'` parameters (default `0.1`).
    pub bert_learning_rate: f64,
    /// Evalb evaluation options applied on validation splits.
    pub evalb_options: EvalbOptions,
    /// Optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Learning-rate scheduler configuration.
    pub lr_schedule: LrScheduleConfig,
    /// Core training engine configuration (default monitor `"evalb_f1"`, maximize).
    pub training: TrainingConfig,
    /// Checkpointing retention strategy.
    pub checkpoint_strategy: CheckpointingStrategy,
    /// Target compute device specification (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl Default for ConstituencyTrainerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstituencyTrainerConfig {
    /// Creates a [`ConstituencyTrainerConfig`] populated with Stanza-aligned defaults.
    pub fn new() -> Self {
        Self {
            transition_scheme: TransitionScheme::InOrder,
            sentence_boundary_vectors: SentenceBoundary::Everything,
            constituency_composition: ConstituencyComposition::Max,
            hidden_size: 512,
            transition_embedding_dim: 20,
            transition_hidden_size: 20,
            tag_embedding_dim: 20,
            delta_embedding_dim: 100,
            num_lstm_layers: 2,
            num_tree_lstm_layers: 1,
            num_output_layers: 2,
            output_layer_sizes: None,
            word_dropout: 0.2,
            predict_dropout: 0.2,
            lstm_input_dropout: 0.2,
            lstm_layer_dropout: 0.0,
            nonlinearity: "relu".to_string(),
            combined_dummy_embedding: true,
            reversed: false,
            unary_limit: None,
            retag_package: None,
            retag_method: "xpos".to_string(),
            batch_size: 30,
            eval_batch_size: 50,
            prune_none: true,
            simplify_labels: false,
            deduplicate_trees: false,
            rare_word_threshold: DEFAULT_RARE_WORD_THRESHOLD,
            rare_word_prob: DEFAULT_RARE_WORD_PROB,
            pretrain_path: None,
            forward_charlm_path: None,
            backward_charlm_path: None,
            bert_model_dir: None,
            bert_hidden_layers: None,
            lora: None,
            bert_learning_rate: 0.1,
            evalb_options: EvalbOptions::new(),
            optimizer: OptimizerConfig::new("adamw", 1e-3),
            lr_schedule: LrScheduleConfig::Constant,
            training: TrainingConfig::new(10).with_monitor("evalb_f1", MetricDirection::Maximize),
            checkpoint_strategy: CheckpointingStrategy::KeepLastN { keep_last: 2 },
            device: "cpu".to_string(),
        }
    }

    /// Builds a layer-6 [`ConstituencyConfig`] from this trainer configuration and resolved `unary_limit`.
    pub fn to_model_config(&self, unary_limit: usize) -> ConstituencyConfig {
        let mut cfg = ConstituencyConfig::new();
        cfg.transition_scheme = self.transition_scheme;
        cfg.sentence_boundary_vectors = self.sentence_boundary_vectors;
        cfg.constituency_composition = self.constituency_composition;
        cfg.hidden_size = self.hidden_size;
        cfg.transition_embedding_dim = self.transition_embedding_dim;
        cfg.transition_hidden_size = self.transition_hidden_size;
        cfg.tag_embedding_dim = self.tag_embedding_dim;
        cfg.delta_embedding_dim = self.delta_embedding_dim;
        cfg.num_lstm_layers = self.num_lstm_layers;
        cfg.num_tree_lstm_layers = self.num_tree_lstm_layers;
        cfg.num_output_layers = self.num_output_layers;
        cfg.output_layer_sizes = self.output_layer_sizes.clone();
        cfg.word_dropout = self.word_dropout;
        cfg.predict_dropout = self.predict_dropout;
        cfg.lstm_input_dropout = self.lstm_input_dropout;
        cfg.lstm_layer_dropout = self.lstm_layer_dropout;
        cfg.nonlinearity = self.nonlinearity.clone();
        cfg.combined_dummy_embedding = self.combined_dummy_embedding;
        cfg.reversed = self.reversed;
        cfg.unary_limit = unary_limit;
        cfg.retag_package = self.retag_package.clone();
        cfg.retag_method = self.retag_method.clone();
        cfg.eval_batch_size = self.eval_batch_size.max(1);
        cfg.bert_model = self
            .bert_model_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        cfg.bert_hidden_layers = self.bert_hidden_layers;
        cfg.use_peft = self.lora.is_some();
        cfg
    }

    /// Validates trainer hyperparameters and underlying layer-6 [`ConstituencyConfig`] invariants.
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(StanzaError::training(
                "ConstituencyTrainerConfig.batch_size must be positive",
            ));
        }
        if self.eval_batch_size == 0 {
            return Err(StanzaError::training(
                "ConstituencyTrainerConfig.eval_batch_size must be positive",
            ));
        }
        if let Some(ul) = self.unary_limit
            && ul == 0
        {
            return Err(StanzaError::training(
                "ConstituencyTrainerConfig.unary_limit must be positive when specified",
            ));
        }
        if !self.rare_word_threshold.is_finite() || !(0.0..=1.0).contains(&self.rare_word_threshold)
        {
            return Err(StanzaError::training(format!(
                "ConstituencyTrainerConfig.rare_word_threshold must be in [0.0, 1.0], got {}",
                self.rare_word_threshold
            )));
        }
        if !self.rare_word_prob.is_finite() || !(0.0..=1.0).contains(&self.rare_word_prob) {
            return Err(StanzaError::training(format!(
                "ConstituencyTrainerConfig.rare_word_prob must be in [0.0, 1.0], got {}",
                self.rare_word_prob
            )));
        }
        if !self.bert_learning_rate.is_finite() || self.bert_learning_rate <= 0.0 {
            return Err(StanzaError::training(format!(
                "ConstituencyTrainerConfig.bert_learning_rate must be positive and finite, got {}",
                self.bert_learning_rate
            )));
        }
        if self.lora.is_some() && self.bert_model_dir.is_none() {
            return Err(StanzaError::training(
                "ConstituencyTrainerConfig.lora requires bert_model_dir to be set",
            ));
        }
        self.to_model_config(self.unary_limit.unwrap_or(DEFAULT_UNARY_LIMIT))
            .validate()?;
        self.training.validate()?;
        Ok(())
    }
}

/// Validates that `tree` is a well-formed non-empty constituency tree where every leaf sits
/// directly beneath a preterminal node.
fn validate_tree_structure(tree: &Tree) -> Result<Vec<(String, String)>> {
    if tree.is_leaf() {
        return Err(StanzaError::dataset(
            "constituency training tree cannot be a bare leaf node",
        ));
    }
    if tree.is_preterminal() {
        return Err(StanzaError::dataset(
            "constituency training tree must have a root constituent above preterminals",
        ));
    }
    let mut stack = vec![tree];
    while let Some(node) = stack.pop() {
        if node.is_leaf() {
            return Err(StanzaError::dataset(format!(
                "bare leaf '{}' found directly under non-preterminal node",
                node.label()
            )));
        }
        if node.is_preterminal() {
            continue;
        }
        if node.children().is_empty() {
            return Err(StanzaError::dataset(format!(
                "empty internal constituent node '{}'",
                node.label()
            )));
        }
        for child in node.children() {
            if child.is_leaf() {
                return Err(StanzaError::dataset(format!(
                    "leaf '{}' directly under non-preterminal '{}'",
                    child.label(),
                    node.label()
                )));
            }
            stack.push(child);
        }
    }

    let tagged: Vec<(String, String)> = tree
        .preterminals()
        .into_iter()
        .map(|pt| (pt.children()[0].label().to_string(), pt.label().to_string()))
        .collect();
    if tagged.is_empty() {
        return Err(StanzaError::dataset(
            "constituency training tree contains zero preterminal leaves",
        ));
    }
    Ok(tagged)
}

/// Normalized constituency tree example paired with its validated oracle transition sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstituencyExample {
    /// Normalized gold constituency [`Tree`].
    pub tree: Tree,
    /// Left-to-right `(word, tag)` preterminal pairs.
    pub tagged_words: Vec<(String, String)>,
    /// Gold oracle transition sequence extracted under the configured [`TransitionScheme`].
    pub transitions: Vec<Transition>,
}

impl ConstituencyExample {
    /// Normalizes `tree`, verifies preterminal structure, and extracts/verifies its oracle
    /// transition sequence, rejecting malformed trees with `StanzaError::Dataset` (`E511`).
    pub fn from_tree(
        tree: Tree,
        scheme: TransitionScheme,
        reversed: bool,
        prune_none: bool,
        simplify_labels: bool,
    ) -> Result<Self> {
        let mut normalized = if prune_none {
            tree.prune_none().ok_or_else(|| {
                StanzaError::dataset("constituency tree became empty after prune_none")
            })?
        } else {
            tree
        };
        if simplify_labels {
            normalized = normalized.simplify_labels();
        }
        let tagged_words = validate_tree_structure(&normalized)?;
        let transitions =
            build_transition_sequence(&normalized, scheme, reversed).map_err(|err| {
                StanzaError::dataset(format!("failed to build oracle transitions: {err}"))
            })?;
        if transitions.is_empty() {
            return Err(StanzaError::dataset(
                "oracle transition extraction produced an empty sequence",
            ));
        }
        // Verify oracle replay reaches a finished state under an unconstrained unary limit.
        let unary_limit = normalized.count_unary_depth().max(DEFAULT_UNARY_LIMIT) + 2;
        let mut state = ParserState::from_tagged_words(
            &tagged_words,
            scheme,
            vec![normalized.label().to_string()],
            unary_limit,
            reversed,
        )
        .map_err(|err| {
            StanzaError::dataset(format!("failed to initialize oracle parser state: {err}"))
        })?;
        for t in &transitions {
            state = state.apply(t).map_err(|err| {
                StanzaError::dataset(format!(
                    "oracle transition '{t}' failed state replay validation: {err}"
                ))
            })?;
        }
        if !state.is_finished() {
            return Err(StanzaError::dataset(
                "oracle transition sequence did not reach a finished parser state",
            ));
        }

        Ok(Self {
            tree: normalized,
            tagged_words,
            transitions,
        })
    }
}

/// Validated constituency tree dataset paired with [`TreebankStats`].
#[derive(Debug, Clone)]
pub struct ConstituencyDataset {
    examples: Vec<ConstituencyExample>,
    stats: TreebankStats,
}

impl ConstituencyDataset {
    /// Builds a [`ConstituencyDataset`] from raw [`Tree`]s.
    pub fn from_trees(
        trees: Vec<Tree>,
        scheme: TransitionScheme,
        reversed: bool,
        prune_none: bool,
        simplify_labels: bool,
        deduplicate: bool,
    ) -> Result<Self> {
        if trees.is_empty() {
            return Err(StanzaError::dataset(
                "cannot build ConstituencyDataset from an empty tree list",
            ));
        }
        let mut examples = Vec::with_capacity(trees.len());
        let mut seen = BTreeSet::new();
        for tree in trees {
            let ex = ConstituencyExample::from_tree(
                tree,
                scheme,
                reversed,
                prune_none,
                simplify_labels,
            )?;
            if deduplicate {
                let key = ex.tree.to_ptb_string();
                if !seen.insert(key) {
                    continue;
                }
            }
            examples.push(ex);
        }
        if examples.is_empty() {
            return Err(StanzaError::dataset(
                "ConstituencyDataset contains zero examples after normalization",
            ));
        }
        let normalized_trees: Vec<Tree> = examples.iter().map(|e| e.tree.clone()).collect();
        let stats = TreebankStats::from_trees(&normalized_trees);
        Ok(Self { examples, stats })
    }

    /// Loads a PTB treebank file via [`read_treebank_file`] and constructs a [`ConstituencyDataset`].
    pub fn from_ptb_file(
        path: &Path,
        scheme: TransitionScheme,
        reversed: bool,
        prune_none: bool,
        simplify_labels: bool,
        deduplicate: bool,
    ) -> Result<Self> {
        let trees = read_treebank_file(path)?;
        Self::from_trees(
            trees,
            scheme,
            reversed,
            prune_none,
            simplify_labels,
            deduplicate,
        )
    }

    /// Extracts sentence constituency trees from one or more [`Document`]s.
    pub fn from_documents(
        docs: &[Document],
        scheme: TransitionScheme,
        reversed: bool,
        prune_none: bool,
        simplify_labels: bool,
        deduplicate: bool,
    ) -> Result<Self> {
        let mut trees = Vec::new();
        for doc in docs {
            for sent in doc.sentences() {
                if let Some(tree) = sent.constituency() {
                    trees.push(tree.clone());
                }
            }
        }
        if trees.is_empty() {
            return Err(StanzaError::dataset(
                "documents contain zero constituency trees",
            ));
        }
        Self::from_trees(
            trees,
            scheme,
            reversed,
            prune_none,
            simplify_labels,
            deduplicate,
        )
    }

    /// Returns all validated [`ConstituencyExample`] entries.
    pub fn examples(&self) -> &[ConstituencyExample] {
        &self.examples
    }

    /// Returns the static [`TreebankStats`] collected over the normalized trees.
    pub const fn stats(&self) -> &TreebankStats {
        &self.stats
    }

    /// Collects cloned normalized [`Tree`]s in dataset order.
    pub fn trees(&self) -> Vec<Tree> {
        self.examples.iter().map(|e| e.tree.clone()).collect()
    }

    /// Returns the maximum consecutive unary chain depth observed in this dataset.
    pub fn max_unary_depth(&self) -> usize {
        self.examples
            .iter()
            .map(|e| e.tree.count_unary_depth())
            .max()
            .unwrap_or(0)
    }
}

impl Dataset<ConstituencyExample> for ConstituencyDataset {
    fn len(&self) -> usize {
        self.examples.len()
    }

    fn get(&self, index: usize) -> Result<ConstituencyExample> {
        self.examples.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "ConstituencyDataset index {index} out of bounds (len={})",
                self.examples.len()
            ))
        })
    }
}

/// Deterministically builds [`ConstituencyVocabs`] including `rare_words` filtered by
/// `rare_word_threshold` (`DQ-233`, `STOP-0` branch `4-A`).
pub fn build_constituency_vocabs(
    examples: &[ConstituencyExample],
    scheme: TransitionScheme,
    rare_word_threshold: f64,
) -> Result<ConstituencyVocabs> {
    if examples.is_empty() {
        return Err(StanzaError::dataset(
            "cannot build ConstituencyVocabs from empty examples",
        ));
    }
    if !rare_word_threshold.is_finite() || !(0.0..=1.0).contains(&rare_word_threshold) {
        return Err(StanzaError::dataset(format!(
            "rare_word_threshold must be in [0.0, 1.0], got {rare_word_threshold}"
        )));
    }

    let mut trans_set = BTreeSet::new();
    let mut const_set = BTreeSet::new();
    let mut tag_set = BTreeSet::new();
    let mut word_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut root_set = BTreeSet::new();
    let mut trees = Vec::with_capacity(examples.len());

    for ex in examples {
        root_set.insert(ex.tree.label().to_string());
        for t in &ex.transitions {
            trans_set.insert(t.clone());
        }
        ex.tree.visit_preorder(|node| {
            if node.is_leaf() {
                *word_counts.entry(node.label().to_string()).or_insert(0) += 1;
            } else if node.is_preterminal() {
                tag_set.insert(node.label().to_string());
            } else {
                const_set.insert(node.label().to_string());
            }
        });
        trees.push(ex.tree.clone());
    }

    let mut open_set: BTreeSet<Vec<String>> =
        collect_open_nodes(&trees, scheme).into_iter().collect();
    for t in &trans_set {
        if let Some(labels) = t.labels() {
            open_set.insert(labels.to_vec());
        }
    }

    // Compute rare words using Stanza's cumulative word frequency cutoff (`get_rare_words`).
    let total_tokens: usize = word_counts.values().sum();
    let mut rare_words = BTreeSet::new();
    if rare_word_threshold > 0.0 && total_tokens > 0 {
        let mut by_freq: Vec<(&String, usize)> = word_counts.iter().map(|(w, &c)| (w, c)).collect();
        by_freq.sort_by(|(w1, c1), (w2, c2)| c1.cmp(c2).then_with(|| w1.cmp(w2)));
        let cutoff = (total_tokens as f64) * rare_word_threshold;
        let mut cumulative = 0usize;
        for (word, count) in by_freq {
            if (cumulative + count) as f64 <= cutoff || (rare_words.is_empty() && count == 1) {
                cumulative += count;
                rare_words.insert(word.clone());
            } else {
                break;
            }
        }
    }

    let delta_words: Vec<String> = word_counts.keys().cloned().collect();
    Ok(ConstituencyVocabs {
        transitions: trans_set.into_iter().collect(),
        constituents: const_set.into_iter().collect(),
        tags: tag_set.into_iter().collect(),
        delta_words,
        rare_words,
        root_labels: root_set.into_iter().collect(),
        constituent_opens: open_set.into_iter().collect(),
    })
}

/// Minibatch of constituency trees and tagged sentences.
#[derive(Debug, Clone)]
pub struct ConstituencyBatch {
    /// Gold trees in the batch.
    pub trees: Vec<Tree>,
    /// Preterminal `(word, tag)` sequences aligned with [`Self::trees`].
    pub tagged_sentences: Vec<Vec<(String, String)>>,
}

/// Batches [`ConstituencyExample`] items into a [`ConstituencyBatch`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ConstituencyBatcher;

impl Batcher<ConstituencyExample, ConstituencyBatch> for ConstituencyBatcher {
    fn batch(
        &self,
        items: Vec<ConstituencyExample>,
        _device: &ComputeDevice,
    ) -> Result<ConstituencyBatch> {
        if items.is_empty() {
            return Err(StanzaError::dataset(
                "cannot batch empty constituency slice",
            ));
        }
        let mut trees = Vec::with_capacity(items.len());
        let mut tagged_sentences = Vec::with_capacity(items.len());
        for item in items {
            trees.push(item.tree);
            tagged_sentences.push(item.tagged_words);
        }
        Ok(ConstituencyBatch {
            trees,
            tagged_sentences,
        })
    }
}

/// Deterministically replaces rare leaf words with `"<UNK>"` with probability `rare_word_prob`.
fn apply_rare_word_unk_replacement(
    tree: &Tree,
    rare_words: &BTreeSet<String>,
    rare_word_prob: f64,
    rng: &mut DeterministicRng,
) -> Result<Tree> {
    if rare_words.is_empty() || rare_word_prob <= 0.0 {
        return Ok(tree.clone());
    }
    let leaves = tree.leaf_labels();
    let mut changed = false;
    let mut new_words = Vec::with_capacity(leaves.len());
    for word in leaves {
        if rare_words.contains(word) && rng.next_f64() < rare_word_prob {
            new_words.push("<UNK>".to_string());
            changed = true;
        } else {
            new_words.push(word.to_string());
        }
    }
    if changed {
        tree.replace_words(new_words)
    } else {
        Ok(tree.clone())
    }
}

struct TrainableConstituency {
    model: Arc<ConstituencyModel>,
    lora_store: Option<ParamStore>,
    lora_config: Option<LoraConfig>,
    bert_model_meta: Option<String>,
    rare_words: BTreeSet<String>,
    rare_word_prob: f64,
    eval_batch_size: usize,
    evalb_options: EvalbOptions,
}

impl TrainableModel for TrainableConstituency {
    fn param_store(&self) -> &ParamStore {
        self.model.param_store()
    }

    fn model_kind(&self) -> &str {
        "constituency"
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
                "constituency resume checkpoint missing parameters: {:?}",
                report.missing_keys
            )));
        }
        Ok(())
    }
}

impl TrainStep<ConstituencyBatch> for TrainableConstituency {
    fn train_step(
        &self,
        batch: &ConstituencyBatch,
        _mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut fallback = DeterministicRng::from_u64(0);
        let step_rng = match rng {
            Some(r) => r,
            None => &mut fallback,
        };
        let train_trees: Vec<Tree> = if !self.rare_words.is_empty() && self.rare_word_prob > 0.0 {
            batch
                .trees
                .iter()
                .map(|t| {
                    apply_rare_word_unk_replacement(
                        t,
                        &self.rare_words,
                        self.rare_word_prob,
                        step_rng,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            batch.trees.clone()
        };
        let loss = self.model.forward_loss(&train_trees, step_rng)?;
        Ok(TrainStepOutput::new(loss, batch.trees.len()))
    }
}

impl EvalStep<ConstituencyBatch> for TrainableConstituency {
    fn eval_step(&self, batch: &ConstituencyBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let mut eval_rng = DeterministicRng::from_u64(0);
        let loss_tensor = self.model.forward_loss(&batch.trees, &mut eval_rng)?;
        let out = EvalStepOutput::from_loss_tensor(&loss_tensor, batch.trees.len())?;
        let preds = self
            .model
            .parse_sentences(&batch.tagged_sentences, self.eval_batch_size)?;
        let report = evaluate_trees_with_options(&batch.trees, &preds, &self.evalb_options)?;
        Ok(out
            .with_metric("evalb_f1", report.labeled_f1)
            .with_metric("evalb_precision", report.labeled_precision)
            .with_metric("evalb_recall", report.labeled_recall)
            .with_metric("exact_match", report.exact_match))
    }
}

/// Summary report returned after [`ConstituencyTrainer`] finishes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConstituencyTrainingReport {
    /// Core engine training history and status.
    pub training: TrainingReport,
    /// Static treebank statistics collected on the normalized training corpus.
    pub train_stats: TreebankStats,
    /// Optional static treebank statistics collected on the normalized validation corpus.
    pub dev_stats: Option<TreebankStats>,
    /// Best validation Evalb Labeled F1 score (when validation data was supplied).
    pub best_evalb_f1: Option<f64>,
    /// Final validation [`EvalbReport`] computed with the returned model.
    pub final_evalb: Option<EvalbReport>,
    /// Effective consecutive unary chain limit saved in the model configuration.
    pub unary_limit: usize,
    /// Transition vocabulary cardinality.
    pub num_transitions: usize,
    /// Internal constituent label vocabulary cardinality.
    pub num_constituents: usize,
    /// Preterminal POS tag vocabulary cardinality.
    pub num_tags: usize,
    /// Rare-word set cardinality computed via `rare_word_threshold`.
    pub num_rare_words: usize,
    /// Path to the saved `best/` canonical `safetensors` bundle directory, if persisted.
    pub best_bundle_dir: Option<PathBuf>,
    /// Path to companion `best/bert_lora.safetensors` when LoRA was enabled and persisted.
    pub lora_bundle_path: Option<PathBuf>,
}

/// High-level trainer orchestrating [`ConstituencyModel`] training, validation, and bundle export
/// (`DQ-233`).
#[derive(Clone)]
pub struct ConstituencyTrainer {
    config: ConstituencyTrainerConfig,
    pretrain: Option<Arc<Pretrain>>,
    forward_charlm: Option<Arc<CharLm>>,
    backward_charlm: Option<Arc<CharLm>>,
    contextual_embedder: Option<Arc<dyn ContextualEmbedder>>,
}

impl std::fmt::Debug for ConstituencyTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstituencyTrainer")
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

impl ConstituencyTrainer {
    /// Creates a validated [`ConstituencyTrainer`].
    pub fn new(config: ConstituencyTrainerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            pretrain: None,
            forward_charlm: None,
            backward_charlm: None,
            contextual_embedder: None,
        })
    }

    /// Attaches an in-memory frozen [`Pretrain`] embedding table.
    pub fn with_pretrain(mut self, pretrain: Arc<Pretrain>) -> Self {
        self.pretrain = Some(pretrain);
        self
    }

    /// Attaches in-memory frozen forward and/or backward [`CharLm`] models.
    pub fn with_charlms(
        mut self,
        forward: Option<Arc<CharLm>>,
        backward: Option<Arc<CharLm>>,
    ) -> Self {
        self.forward_charlm = forward;
        self.backward_charlm = backward;
        self
    }

    /// Attaches an in-memory frozen [`ContextualEmbedder`] (automatically wrapped in
    /// [`crate::trainers::FrozenEvalEmbedder`] when LoRA is not configured).
    pub fn with_contextual_embedder(mut self, embedder: Arc<dyn ContextualEmbedder>) -> Self {
        self.contextual_embedder = Some(embedder);
        self
    }

    /// Returns a reference to the active [`ConstituencyTrainerConfig`].
    pub const fn config(&self) -> &ConstituencyTrainerConfig {
        &self.config
    }

    /// Trains a fresh [`ConstituencyModel`] from gold [`Tree`] slices.
    pub fn train(
        &self,
        train_trees: Vec<Tree>,
        dev_trees: Option<Vec<Tree>>,
        output_dir: Option<&Path>,
    ) -> Result<(ConstituencyModel, ConstituencyTrainingReport)> {
        self.train_or_resume(train_trees, dev_trees, output_dir, None)
    }

    /// Trains or resumes a [`ConstituencyModel`] from gold [`Tree`] slices.
    pub fn train_or_resume(
        &self,
        train_trees: Vec<Tree>,
        dev_trees: Option<Vec<Tree>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(ConstituencyModel, ConstituencyTrainingReport)> {
        self.train_or_resume_with_callbacks(
            train_trees,
            dev_trees,
            output_dir,
            resume_from,
            Vec::new(),
        )
    }

    /// Trains or resumes a [`ConstituencyModel`] from Penn Treebank files on disk.
    pub fn train_from_ptb_files(
        &self,
        train_path: &Path,
        dev_path: Option<&Path>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(ConstituencyModel, ConstituencyTrainingReport)> {
        let train_trees = read_treebank_file(train_path)?;
        let dev_trees = match dev_path {
            Some(p) => Some(read_treebank_file(p)?),
            None => None,
        };
        self.train_or_resume(train_trees, dev_trees, output_dir, resume_from)
    }

    /// Trains or resumes a [`ConstituencyModel`] from [`Document`] slices carrying constituency trees.
    pub fn train_from_documents(
        &self,
        train_docs: &[Document],
        dev_docs: Option<&[Document]>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
    ) -> Result<(ConstituencyModel, ConstituencyTrainingReport)> {
        let mut train_trees = Vec::new();
        for doc in train_docs {
            for sent in doc.sentences() {
                if let Some(t) = sent.constituency() {
                    train_trees.push(t.clone());
                }
            }
        }
        let dev_trees = dev_docs.map(|docs| {
            let mut out = Vec::new();
            for doc in docs {
                for sent in doc.sentences() {
                    if let Some(t) = sent.constituency() {
                        out.push(t.clone());
                    }
                }
            }
            out
        });
        self.train_or_resume(train_trees, dev_trees, output_dir, resume_from)
    }

    /// Trains or resumes a [`ConstituencyModel`] with caller-supplied [`TrainingCallback`]s.
    pub fn train_or_resume_with_callbacks(
        &self,
        train_trees: Vec<Tree>,
        dev_trees: Option<Vec<Tree>>,
        output_dir: Option<&Path>,
        resume_from: Option<&Path>,
        callbacks: Vec<Box<dyn TrainingCallback>>,
    ) -> Result<(ConstituencyModel, ConstituencyTrainingReport)> {
        // DD:DQ-233 — Runs oracle-transition constituency training, Evalb validation, and atomic bundle export.
        self.config.validate()?;
        let device = resolve_compute_device(&self.config.device)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());

        let pretrain = match (&self.pretrain, &self.config.pretrain_path) {
            (Some(pt), _) => Arc::clone(pt),
            (None, Some(path)) => Arc::new(Pretrain::load(path, &load_opts)?),
            (None, None) => {
                return Err(StanzaError::dataset(
                    "ConstituencyTrainer requires either config.pretrain_path or with_pretrain(...)",
                ));
            }
        };

        let forward_charlm = match (&self.forward_charlm, &self.config.forward_charlm_path) {
            (Some(lm), _) => Some(Arc::clone(lm)),
            (None, Some(path)) => Some(Arc::new(CharLm::load(path, &load_opts)?)),
            (None, None) => None,
        };
        let backward_charlm = match (&self.backward_charlm, &self.config.backward_charlm_path) {
            (Some(lm), _) => Some(Arc::clone(lm)),
            (None, Some(path)) => Some(Arc::new(CharLm::load(path, &load_opts)?)),
            (None, None) => None,
        };

        let train_ds = Arc::new(ConstituencyDataset::from_trees(
            train_trees,
            self.config.transition_scheme,
            self.config.reversed,
            self.config.prune_none,
            self.config.simplify_labels,
            self.config.deduplicate_trees,
        )?);
        let dev_ds = match dev_trees {
            Some(trees) => Some(Arc::new(ConstituencyDataset::from_trees(
                trees,
                self.config.transition_scheme,
                self.config.reversed,
                self.config.prune_none,
                self.config.simplify_labels,
                false,
            )?)),
            None => None,
        };

        let train_stats = train_ds.stats().clone();
        let dev_stats = dev_ds.as_ref().map(|d| d.stats().clone());
        let auto_unary = train_ds
            .max_unary_depth()
            .saturating_add(1)
            .max(DEFAULT_UNARY_LIMIT);
        let unary_limit = self.config.unary_limit.unwrap_or(auto_unary);

        let vocabs = build_constituency_vocabs(
            train_ds.examples(),
            self.config.transition_scheme,
            self.config.rare_word_threshold,
        )?;
        let rare_words = vocabs.rare_words.clone();
        let num_transitions = vocabs.transitions.len();
        let num_constituents = vocabs.constituents.len();
        let num_tags = vocabs.tags.len();
        let num_rare_words = rare_words.len();

        struct ResolvedContextual {
            embedder: Option<Arc<dyn ContextualEmbedder>>,
            lora_store: Option<ParamStore>,
            lora_config: Option<LoraConfig>,
            bert_model_meta: Option<String>,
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
                    self.config.bert_hidden_layers,
                    &device,
                    self.config.training.seed,
                )?;
                ResolvedContextual {
                    embedder: Some(emb),
                    lora_store: Some(lstore),
                    lora_config: Some(lcfg.clone()),
                    bert_model_meta: Some(dir.display().to_string()),
                }
            }
            (Some(dir), None, _) => {
                let raw = load_transformer_embedder(dir, self.config.bert_hidden_layers, &device)?;
                ResolvedContextual {
                    embedder: Some(wrap_frozen_contextual_embedder(raw)),
                    lora_store: None,
                    lora_config: None,
                    bert_model_meta: Some(dir.display().to_string()),
                }
            }
            (None, None, Some(emb)) => ResolvedContextual {
                embedder: Some(wrap_frozen_contextual_embedder(Arc::clone(emb))),
                lora_store: None,
                lora_config: None,
                bert_model_meta: None,
            },
            (None, Some(_), _) => {
                return Err(StanzaError::training(
                    "ConstituencyTrainerConfig.lora requires bert_model_dir to be set",
                ));
            }
            (None, None, None) => ResolvedContextual {
                embedder: None,
                lora_store: None,
                lora_config: None,
                bert_model_meta: None,
            },
        };
        let ResolvedContextual {
            embedder: bert_embedder,
            lora_store,
            lora_config,
            bert_model_meta,
        } = resolved_ctx;

        let model_cfg = self.config.to_model_config(unary_limit);
        let mut init_rng = DeterministicRng::from_u64(self.config.training.seed);
        let model = Arc::new(ConstituencyModel::new(
            model_cfg,
            vocabs,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            device.clone(),
            &mut init_rng,
        )?);

        let lora_enabled = lora_store.is_some();
        let trainable = TrainableConstituency {
            model: Arc::clone(&model),
            lora_store,
            lora_config,
            bert_model_meta,
            rare_words,
            rare_word_prob: self.config.rare_word_prob,
            eval_batch_size: self.config.eval_batch_size,
            evalb_options: self.config.evalb_options.clone(),
        };

        let mut training_cfg = self.config.training.clone();
        training_cfg.step_scheduler_on_eval = self.config.lr_schedule.is_eval_driven();
        if dev_ds.is_none() {
            training_cfg = training_cfg.with_monitor("train_loss", MetricDirection::Minimize);
        }

        let train_loader_cfg = DataLoaderConfig::new(self.config.batch_size)
            .with_shuffle(true)
            .with_seed(training_cfg.seed);
        let train_loader = DataLoader::new(
            train_ds,
            ConstituencyBatcher,
            train_loader_cfg,
            device.clone(),
        )?;

        let eval_loader_owned = match dev_ds.as_ref() {
            Some(ds) => {
                let eval_cfg = DataLoaderConfig::new(ds.len().max(1))
                    .with_shuffle(false)
                    .with_seed(training_cfg.seed);
                Some(DataLoader::new(
                    Arc::clone(ds),
                    ConstituencyBatcher,
                    eval_cfg,
                    device,
                )?)
            }
            None => None,
        };
        let eval_loader_ref: Option<&dyn EpochDataLoader<ConstituencyBatch>> = eval_loader_owned
            .as_ref()
            .map(|dl| dl as &dyn EpochDataLoader<ConstituencyBatch>);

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
            training_cfg,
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

        let best_evalb_f1 = report
            .history
            .iter()
            .filter_map(|ep| ep.eval_metrics.get("evalb_f1").copied())
            .reduce(f64::max);

        let final_evalb = match dev_ds.as_ref() {
            Some(ds) => {
                let gold = ds.trees();
                let tagged: Vec<Vec<(String, String)>> = ds
                    .examples()
                    .iter()
                    .map(|e| e.tagged_words.clone())
                    .collect();
                let preds = model.parse_sentences(&tagged, self.config.eval_batch_size)?;
                Some(evaluate_trees_with_options(
                    &gold,
                    &preds,
                    &self.config.evalb_options,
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
            StanzaError::training(
                "internal error: ConstituencyModel Arc still shared after training",
            )
        })?;

        Ok((
            final_model,
            ConstituencyTrainingReport {
                training: report,
                train_stats,
                dev_stats,
                best_evalb_f1,
                final_evalb,
                unary_limit,
                num_transitions,
                num_constituents,
                num_tags,
                num_rare_words,
                best_bundle_dir,
                lora_bundle_path,
            },
        ))
    }
}

/// Configuration for [`build_constituency_ensemble`] (`DQ-233`, `DQ-169`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConstituencyEnsembleConfig {
    /// Member model checkpoint paths (canonical `safetensors` bundles or `.pt` checkpoints).
    pub member_paths: Vec<PathBuf>,
    /// Target directory where the canonical ensemble `safetensors` bundle will be written.
    pub output_dir: PathBuf,
    /// Required shared [`Pretrain`] path used to load member models.
    pub pretrain_path: PathBuf,
    /// Optional shared frozen forward [`CharLm`] path.
    pub forward_charlm_path: Option<PathBuf>,
    /// Optional shared frozen backward [`CharLm`] path.
    pub backward_charlm_path: Option<PathBuf>,
    /// Optional shared local Hugging Face Transformer directory.
    pub bert_model_dir: Option<PathBuf>,
    /// Optional per-model per-transition voting weights `[num_models][num_transitions]`.
    /// When `None`, initializes `weighted_sum` to zeros (equal logit summation).
    pub weighted_sum: Option<Vec<Vec<f32>>>,
    /// Target compute device for loading and packaging (`"cpu"`, `"auto"`, `"cuda:0"`, `"metal"`).
    pub device: String,
}

impl ConstituencyEnsembleConfig {
    /// Creates a [`ConstituencyEnsembleConfig`] with default equal logit summation (`weighted_sum = None`).
    pub fn new(
        member_paths: Vec<PathBuf>,
        pretrain_path: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            member_paths,
            output_dir: output_dir.into(),
            pretrain_path: pretrain_path.into(),
            forward_charlm_path: None,
            backward_charlm_path: None,
            bert_model_dir: None,
            weighted_sum: None,
            device: "cpu".to_string(),
        }
    }
}

/// Summary report returned by [`build_constituency_ensemble`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConstituencyEnsembleReport {
    /// Output canonical ensemble bundle directory.
    pub output_dir: PathBuf,
    /// Number of member checkpoints merged into `models.{i}.*`.
    pub num_models: usize,
    /// Shared transition vocabulary size.
    pub num_transitions: usize,
    /// Shared transition ordering scheme.
    pub transition_scheme: TransitionScheme,
    /// Whether custom non-zero `weighted_sum` weights were provided.
    pub uses_custom_weights: bool,
}

fn validate_and_build_weighted_sum_tensor(
    weighted_sum: Option<&[Vec<f32>]>,
    num_models: usize,
    num_transitions: usize,
    device: &ComputeDevice,
) -> Result<Option<Tensor>> {
    let Some(rows) = weighted_sum else {
        return Ok(None);
    };
    if rows.len() != num_models {
        return Err(StanzaError::dataset(format!(
            "ensemble weighted_sum row count {} does not match num_models {}",
            rows.len(),
            num_models
        )));
    }
    let mut flat = Vec::with_capacity(num_models * num_transitions);
    for (m_idx, row) in rows.iter().enumerate() {
        if row.len() != num_transitions {
            return Err(StanzaError::dataset(format!(
                "ensemble weighted_sum row {m_idx} length {} does not match num_transitions {}",
                row.len(),
                num_transitions
            )));
        }
        for &val in row {
            if !val.is_finite() {
                return Err(StanzaError::dataset(format!(
                    "ensemble weighted_sum contains non-finite value {val} at model {m_idx}"
                )));
            }
            flat.push(val);
        }
    }
    let tensor = Tensor::from_slice_f32(&flat, [num_models, num_transitions], device)?;
    Ok(Some(tensor))
}

fn save_ensemble_atomically(ensemble: &ConstituencyEnsemble, output_dir: &Path) -> Result<()> {
    let parent = output_dir.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|err| {
        StanzaError::io(
            "create ensemble parent dir",
            Some(parent.to_path_buf()),
            err,
        )
    })?;
    let name = output_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("ensemble");
    let staging = parent.join(format!(".{name}.tmp_{}", std::process::id()));
    if staging.exists() {
        let _rm = std::fs::remove_dir_all(&staging);
    }
    ensemble.save_bundle(&staging)?;
    if output_dir.exists() {
        std::fs::remove_dir_all(output_dir).map_err(|err| {
            StanzaError::io(
                "replace existing ensemble dir",
                Some(output_dir.to_path_buf()),
                err,
            )
        })?;
    }
    std::fs::rename(&staging, output_dir).map_err(|err| {
        StanzaError::io(
            "commit ensemble bundle dir",
            Some(output_dir.to_path_buf()),
            err,
        )
    })?;
    Ok(())
}

/// Validates compatibility across in-memory [`ConstituencyModel`] members and atomically saves
/// a canonical `DQ-169` ensemble `safetensors` bundle (`models.{i}.*` + `weighted_sum`).
pub fn build_constituency_ensemble_from_models(
    models: Vec<Arc<ConstituencyModel>>,
    weighted_sum: Option<&[Vec<f32>]>,
    output_dir: &Path,
) -> Result<ConstituencyEnsembleReport> {
    if models.is_empty() {
        return Err(StanzaError::dataset(
            "build_constituency_ensemble requires at least one member model",
        ));
    }
    let num_models = models.len();
    let num_transitions = models[0].transitions().len();
    let transition_scheme = models[0].config().transition_scheme;
    let device = models[0].device().clone();

    let ws_tensor =
        validate_and_build_weighted_sum_tensor(weighted_sum, num_models, num_transitions, &device)?;
    let ensemble = ConstituencyEnsemble::from_models(models, ws_tensor)?;
    save_ensemble_atomically(&ensemble, output_dir)?;

    Ok(ConstituencyEnsembleReport {
        output_dir: output_dir.to_path_buf(),
        num_models,
        num_transitions,
        transition_scheme,
        uses_custom_weights: weighted_sum.is_some(),
    })
}

/// Loads multiple constituency checkpoints from disk, verifies transition/constituent/scheme
/// compatibility via [`ConstituencyEnsemble::from_models`], and atomically packages them into a
/// single canonical `DQ-169` ensemble `safetensors` bundle (`models.{i}.*` + `weighted_sum`)
/// (`DQ-233`, `STOP-0` branch `4-A`).
pub fn build_constituency_ensemble(
    config: &ConstituencyEnsembleConfig,
) -> Result<ConstituencyEnsembleReport> {
    // DD:DQ-233 — Validates member compatibility and packages DQ-169 single ensemble safetensors bundle.
    if config.member_paths.is_empty() {
        return Err(StanzaError::dataset(
            "ConstituencyEnsembleConfig.member_paths must contain at least one checkpoint",
        ));
    }
    let device = resolve_compute_device(&config.device)?;
    let load_opts = CheckpointLoadOptions::new().with_device(device.clone());
    let pretrain = Arc::new(Pretrain::load(&config.pretrain_path, &load_opts)?);
    let forward_charlm = match &config.forward_charlm_path {
        Some(p) => Some(Arc::new(CharLm::load(p, &load_opts)?)),
        None => None,
    };
    let backward_charlm = match &config.backward_charlm_path {
        Some(p) => Some(Arc::new(CharLm::load(p, &load_opts)?)),
        None => None,
    };
    let bert_embedder: Option<Arc<dyn ContextualEmbedder>> = match &config.bert_model_dir {
        Some(dir) => Some(wrap_frozen_contextual_embedder(load_transformer_embedder(
            dir, None, &device,
        )?)),
        None => None,
    };

    let mut members = Vec::with_capacity(config.member_paths.len());
    for path in &config.member_paths {
        let model = ConstituencyModel::load(
            path,
            device.clone(),
            &load_opts,
            Arc::clone(&pretrain),
            forward_charlm.clone(),
            backward_charlm.clone(),
            bert_embedder.clone(),
        )?;
        members.push(Arc::new(model));
    }
    build_constituency_ensemble_from_models(
        members,
        config.weighted_sum.as_deref(),
        &config.output_dir,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_doc::vocab::Vocab;
    use stanza_doc::{Sentence, Token, Word, WordId};
    use stanza_models::constituency::ConstituencyProcessor;
    use stanza_nn::{
        CheckpointFormat, CheckpointMetadata, DType, GradClip, TransformerConfig,
        TransformerEncoder, save_safetensors,
    };
    use stanza_pipeline::Processor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CONST_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = CONST_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_constituency_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_trees() -> Vec<Tree> {
        vec![
            Tree::from_ptb_str(
                "(ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps) (ADVP (RB quietly))) (. .)))",
            )
            .unwrap(),
            Tree::from_ptb_str("(ROOT (S (NP (NNP Alice)) (VP (VBD ran)) (. .)))").unwrap(),
            Tree::from_ptb_str("(ROOT (S (NP (DT A) (NN dog)) (VP (VBZ barks)) (. .)))").unwrap(),
            Tree::from_ptb_str("(ROOT (INTJ (UH Hello)))").unwrap(),
        ]
    }

    fn build_sample_pretrain(dev: &ComputeDevice, path: Option<&Path>) -> Arc<Pretrain> {
        let words = [
            "The", "cat", "sleeps", "quietly", ".", "Alice", "ran", "A", "dog", "barks", "Hello",
            "rareword",
        ];
        if let Some(p) = path {
            let mut text = format!("{} 6\n", words.len());
            for w in words {
                text.push_str(&format!("{w} 1.0 1.0 1.0 1.0 1.0 1.0\n"));
            }
            let vec_file = p.with_extension("vec");
            std::fs::write(&vec_file, text).unwrap();
            let cfg = crate::prep::PretrainBuildConfig::new();
            crate::prep::build_pretrain_from_text(&vec_file, Some(p), &cfg, dev).unwrap();
            return Arc::new(Pretrain::load(p, &CheckpointLoadOptions::new()).unwrap());
        }
        let vocab = Vocab::from_units(words, "en", false);
        let mat = Tensor::ones([vocab.len(), 6], DType::F32, dev).unwrap();
        Arc::new(Pretrain::from_parts(vocab, mat).unwrap())
    }

    fn write_tiny_hf_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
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
                    "the": 4, "cat": 5, "sleeps": 6, "quietly": 7,
                    ".": 8, "alice": 9, "ran": 10, "a": 11,
                    "dog": 12, "barks": 13, "hello": 14, "rareword": 15
                }
            },
            "post_processor": { "type": "BertProcessing", "cls": ["[CLS]", 1], "sep": ["[SEP]", 2] }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let dev = ComputeDevice::cpu();
        let store = ParamStore::new(dev, DType::F32);
        let tcfg = TransformerConfig::new(16, 8, 1, 2, 16, 32)
            .with_type_vocab_size(2)
            .with_pad_token_id(0)
            .with_hidden_dropout_prob(0.1)
            .with_attention_probs_dropout_prob(0.1);
        let mut rng = DeterministicRng::from_u64(42);
        let _enc = TransformerEncoder::new(&store.scope(""), tcfg, &mut rng).unwrap();
        let tensors = store.export_tensors().unwrap();
        save_safetensors(
            dir.join("model.safetensors"),
            &tensors,
            &CheckpointMetadata::new(),
        )
        .unwrap();
    }

    fn tiny_config(epochs: usize, seed: u64) -> ConstituencyTrainerConfig {
        let mut cfg = ConstituencyTrainerConfig::new();
        cfg.hidden_size = 8;
        cfg.transition_embedding_dim = 4;
        cfg.transition_hidden_size = 6;
        cfg.tag_embedding_dim = 4;
        cfg.delta_embedding_dim = 4;
        cfg.num_lstm_layers = 1;
        cfg.num_tree_lstm_layers = 1;
        cfg.num_output_layers = 2;
        cfg.word_dropout = 0.0;
        cfg.predict_dropout = 0.0;
        cfg.lstm_input_dropout = 0.0;
        cfg.lstm_layer_dropout = 0.0;
        cfg.batch_size = 2;
        cfg.eval_batch_size = 4;
        cfg.rare_word_threshold = 0.25;
        cfg.rare_word_prob = 0.1;
        cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(seed)
            .with_monitor("evalb_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    }

    #[test]
    fn constituency_trainer_types_are_send_and_sync() {
        assert_send_sync::<ConstituencyTrainerConfig>();
        assert_send_sync::<ConstituencyExample>();
        assert_send_sync::<ConstituencyDataset>();
        assert_send_sync::<ConstituencyBatch>();
        assert_send_sync::<ConstituencyBatcher>();
        assert_send_sync::<ConstituencyTrainer>();
        assert_send_sync::<ConstituencyTrainingReport>();
        assert_send_sync::<ConstituencyEnsembleConfig>();
        assert_send_sync::<ConstituencyEnsembleReport>();
    }

    #[test]
    fn constituency_oracle_train_resume_evalb_ensemble_and_processor_load() {
        let dev = ComputeDevice::cpu();
        let root = temp_dir("full");
        let pt_dir = root.join("pretrain");
        let pt = build_sample_pretrain(&dev, Some(&pt_dir));
        let trees = sample_trees();

        // Full 4-epoch run
        let run1_dir = root.join("run1");
        let trainer1 = ConstituencyTrainer::new(tiny_config(4, 17))
            .unwrap()
            .with_pretrain(Arc::clone(&pt));
        let (_m1, rep1) = trainer1
            .train(trees.clone(), Some(trees.clone()), Some(&run1_dir))
            .unwrap();
        assert_eq!(rep1.train_stats.num_trees, 4);
        assert!(rep1.best_evalb_f1.is_some());
        assert!(rep1.final_evalb.is_some());
        let first_loss = rep1.training.history[0].train_loss;
        let last_loss = rep1.training.history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss,
            "expected constituency loss decrease: {first_loss} -> {last_loss}"
        );

        // Interrupt at epoch 2 and resume to epoch 4: exact trajectory parity
        let part_dir = root.join("part");
        let trainer_p = ConstituencyTrainer::new(tiny_config(2, 17))
            .unwrap()
            .with_pretrain(Arc::clone(&pt));
        let (_mp, _) = trainer_p
            .train(trees.clone(), Some(trees.clone()), Some(&part_dir))
            .unwrap();
        let snap = part_dir.join("checkpoints").join("epoch_000002");

        let trainer_r = ConstituencyTrainer::new(tiny_config(4, 17))
            .unwrap()
            .with_pretrain(Arc::clone(&pt));
        let (_mr, rep_r) = trainer_r
            .train_or_resume(
                trees.clone(),
                Some(trees.clone()),
                Some(&part_dir),
                Some(&snap),
            )
            .unwrap();
        for (a, b) in rep1.training.history[2..]
            .iter()
            .zip(rep_r.training.history.iter())
        {
            assert_eq!(a.train_loss.to_bits(), b.train_loss.to_bits());
        }

        // Train second compatible model with different seed and package DQ-169 ensemble
        let run2_dir = root.join("run2");
        let trainer2 = ConstituencyTrainer::new(tiny_config(3, 29))
            .unwrap()
            .with_pretrain(Arc::clone(&pt));
        let (_m2, rep2) = trainer2
            .train(trees.clone(), Some(trees.clone()), Some(&run2_dir))
            .unwrap();

        let ens_dir = root.join("ensemble_bundle");
        let ens_cfg = ConstituencyEnsembleConfig::new(
            vec![
                rep1.best_bundle_dir.clone().unwrap(),
                rep2.best_bundle_dir.clone().unwrap(),
            ],
            &pt_dir,
            &ens_dir,
        );
        let ens_rep = build_constituency_ensemble(&ens_cfg).unwrap();
        assert_eq!(ens_rep.num_models, 2);
        assert_eq!(ens_rep.num_transitions, rep1.num_transitions);
        assert!(!ens_rep.uses_custom_weights);

        // Load ensemble directly into ConstituencyProcessor and parse a Document
        let loaded_ens = ConstituencyEnsemble::load_bundle(
            &ens_dir,
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            Arc::clone(&pt),
            None,
            None,
            None,
        )
        .unwrap();
        let proc = ConstituencyProcessor::from_ensemble(Arc::new(loaded_ens));
        let mut w1 = Word::new(WordId::single(1).unwrap(), "Alice");
        w1.set_upos(Some("NNP".to_string()));
        let mut w2 = Word::new(WordId::single(2).unwrap(), "ran");
        w2.set_upos(Some("VBD".to_string()));
        let mut w3 = Word::new(WordId::single(3).unwrap(), ".");
        w3.set_upos(Some(".".to_string()));
        let sent = Sentence::new(vec![
            Token::from_word(w1).unwrap(),
            Token::from_word(w2).unwrap(),
            Token::from_word(w3).unwrap(),
        ]);
        let mut doc = Document::with_text(vec![sent], "Alice ran .");
        proc.process(&mut doc).unwrap();
        assert!(doc.sentences()[0].constituency().is_some());

        // Incompatible transition scheme ensemble must fail cleanly
        let mut top_cfg = tiny_config(1, 31);
        top_cfg.transition_scheme = TransitionScheme::TopDown;
        let run3_dir = root.join("run3_topdown");
        let trainer3 = ConstituencyTrainer::new(top_cfg)
            .unwrap()
            .with_pretrain(Arc::clone(&pt));
        let (_m3, rep3) = trainer3.train(trees, None, Some(&run3_dir)).unwrap();
        let bad_ens_cfg = ConstituencyEnsembleConfig::new(
            vec![rep1.best_bundle_dir.unwrap(), rep3.best_bundle_dir.unwrap()],
            &pt_dir,
            root.join("bad_ens"),
        );
        let err = build_constituency_ensemble(&bad_ens_cfg).unwrap_err();
        assert_eq!(err.code(), "E406");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn constituency_lora_differential_training_and_e511_boundaries() {
        let dev = ComputeDevice::cpu();
        let root = temp_dir("lora");
        let hf_dir = root.join("hf");
        write_tiny_hf_dir(&hf_dir);
        let pt = build_sample_pretrain(&dev, None);

        let mut cfg = tiny_config(2, 13);
        cfg.bert_model_dir = Some(hf_dir.clone());
        cfg.lora = Some(LoraConfig::new(2, 4.0).with_dropout(0.0));
        cfg.bert_learning_rate = 0.5;
        let out_dir = root.join("out");

        let trainer = ConstituencyTrainer::new(cfg)
            .unwrap()
            .with_pretrain(Arc::clone(&pt));
        let trees = sample_trees();
        let (_model, rep) = trainer
            .train(trees.clone(), Some(trees), Some(&out_dir))
            .unwrap();
        let lora_path = rep.lora_bundle_path.as_ref().unwrap();
        assert!(lora_path.is_file());

        // Also check non-LoRA frozen embedder with dropout > 0 does not fail with E404
        let mut frozen_cfg = tiny_config(1, 19);
        frozen_cfg.bert_model_dir = Some(hf_dir);
        let frozen_trainer = ConstituencyTrainer::new(frozen_cfg)
            .unwrap()
            .with_pretrain(pt);
        let (_fm, _frep) = frozen_trainer.train(sample_trees(), None, None).unwrap();

        // E511 boundaries: empty corpus, bare leaf, missing pretrain
        assert_eq!(
            ConstituencyDataset::from_trees(
                Vec::new(),
                TransitionScheme::InOrder,
                false,
                true,
                false,
                false,
            )
            .unwrap_err()
            .code(),
            "E511"
        );
        assert_eq!(
            ConstituencyExample::from_tree(
                Tree::leaf("cat"),
                TransitionScheme::InOrder,
                false,
                true,
                false,
            )
            .unwrap_err()
            .code(),
            "E511"
        );
        let no_pt_trainer = ConstituencyTrainer::new(tiny_config(1, 1)).unwrap();
        assert_eq!(
            no_pt_trainer
                .train(sample_trees(), None, None)
                .unwrap_err()
                .code(),
            "E511"
        );
        assert_eq!(
            CheckpointFormat::SafetensorsBundle,
            CheckpointFormat::SafetensorsBundle
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
