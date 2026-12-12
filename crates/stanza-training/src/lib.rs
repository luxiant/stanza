#![deny(unsafe_code)]
//! Layer-8 pure-Rust training engine core, workspace paths, evaluators, and extended UD validation.
//!
//! Adapts Burn's composable dataset, step separation, checkpointer, and early-stopping patterns to
//! the workspace's layer-5 Candle backend (`ParamStore`, `GradStore`, `ExecutionMode`,
//! `DeterministicRng`) while maintaining strictly unidirectional dependencies on layers 1–7.

// DD:DQ-4 — Enforces memory safety at the crate root via deny(unsafe_code).
// DD:DQ-198 — Establishes layer-8 crates/stanza-training with unidirectional layer 1–7 dependencies.
// DD:DQ-200 — Isolates third-party concrete types and maintains Send + Sync public contracts.

/// Deterministic confusion matrix aggregation and `confusion.py`-compatible rendering.
pub mod confusion;
/// Composable dataset traits, batcher contract, and deterministic data loader.
pub mod dataset;
/// Burn-inspired Candle training loop, dual atomic checkpointer, early stopping, and event metrics.
pub mod engine;
/// Standard pure-Rust NLP evaluators (CoNLL-18 UD, Evalb/Parseval, NER, Tasks, CoNLL-2012 Coref).
pub mod eval;
/// 24 canonical training and dataset workspace paths matching Stanford Stanza `default_paths.py`.
pub mod paths;
/// Extended Universal Dependencies CoNLL-U Level 1–5 validator consuming deferred item `O-1`.
pub mod ud_validate;

pub use confusion::{ClassMetrics, ConfusionEntry, ConfusionFormatOptions, ConfusionMatrix};
pub use dataset::{
    Batcher, DataLoader, DataLoaderConfig, DataLoaderIter, Dataset, EpochDataLoader,
    FilteredDataset, InMemoryDataset, MappedDataset, ShuffledDataset, derive_epoch_shuffle_seed,
};
pub use engine::{
    CheckpointingStrategy, EarlyStoppingConfig, EarlyStoppingDecision, EarlyStoppingState,
    EpochMetrics, EvalInterval, EvalStep, EvalStepOutput, HistoryCallback, HistoryHandle,
    JsonlMetricsCallback, LoadedTrainingSnapshot, MetricDirection, NonFiniteGradPolicy, RngCursor,
    TRAINING_STATE_SCHEMA_VERSION, TracingCallback, TrainStep, TrainStepOutput, TrainableModel,
    TrainingCallback, TrainingCheckpointer, TrainingConfig, TrainingEngine, TrainingEvent,
    TrainingReport, TrainingStateManifest,
};
pub use eval::{
    CONLL18_CORE_METRICS, CONTENT_DEPRELS, ClassificationEvalOptions, ClassificationEvalReport,
    Conll18EnhancementFilters, Conll18EvalOptions, Conll18EvalReport, CorefAggregationMode,
    CorefEvalOptions, CorefEvalReport, CorefSpanKey, EVALB_IGNORED_PUNCT_TAGS,
    EVALB_IGNORED_PUNCT_WORDS, EVALB_START_SYMBOLS, EvalbOptions, EvalbReport, FUNCTIONAL_DEPRELS,
    LemmaEvalOptions, LemmaEvalReport, MorphSegEvalReport, MwtEvalReport, NerEvalOptions,
    NerEvalReport, ScoreMetrics, TreebankStats, UNIVERSAL_FEATURES, evaluate_classification,
    evaluate_classification_with_options, evaluate_conllu_file, evaluate_conllu_file_with_options,
    evaluate_conllu_str, evaluate_conllu_str_with_options, evaluate_coref_clusters,
    evaluate_coref_clusters_with_options, evaluate_coref_documents,
    evaluate_coref_documents_with_options, evaluate_documents, evaluate_documents_with_options,
    evaluate_lemma, evaluate_lemma_with_options, evaluate_morphseg, evaluate_mwt,
    evaluate_ner_documents, evaluate_ner_documents_with_options, evaluate_ner_tags,
    evaluate_ner_tags_with_options, evaluate_ptb_files, evaluate_ptb_files_with_options,
    evaluate_ptb_str, evaluate_ptb_str_with_options, evaluate_trees, evaluate_trees_with_options,
    read_treebank_file, write_treebank_file,
};
pub use paths::{
    ALL_TRAINING_PATH_ENV_VARS, ENV_BIO_UD_DIR, ENV_CHARLM_DATA_DIR, ENV_CONSTITUENCY_BASE,
    ENV_CONSTITUENCY_DATA_DIR, ENV_COREF_BASE, ENV_COREF_DATA_DIR, ENV_DATA_ROOT,
    ENV_DEPPARSE_DATA_DIR, ENV_DICTIONARY_DIR, ENV_ETE_DATA_DIR, ENV_HANDPARSED_DIR,
    ENV_LEMMA_CLASSIFIER_DATA_DIR, ENV_LEMMA_DATA_DIR, ENV_MWT_DATA_DIR, ENV_NER_DATA_DIR,
    ENV_NERBASE, ENV_POS_DATA_DIR, ENV_SENTIMENT_BASE, ENV_SENTIMENT_DATA_DIR,
    ENV_STANZA_EXTERN_DIR, ENV_TOKENIZE_DATA_DIR, ENV_UDBASE, ENV_UDBASE_GIT, ENV_WORDVEC_DIR,
    TrainingPaths,
};
pub use ud_validate::{
    UD_LEVEL3_TESTIDS, UD_LEVEL4_TESTIDS, UD_LEVEL5_TESTIDS, UD_METADATA_FILES,
    UdExtendedValidationIssue, UdExtendedValidationLevel, UdExtendedValidationOptions,
    UdExtendedValidationReport, UdFeatureSpec, UdLanguageMetadata, validate_conllu_extended_file,
    validate_conllu_extended_str, validate_document_extended,
};
