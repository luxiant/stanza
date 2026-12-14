#![deny(unsafe_code)]
//! Layer-8 pure-Rust training engine, corpus preprocessing, 11-task neural trainers,
//! benchmark evaluators, extended UD validation, and release engineering utilities.
//!
//! `stanza-resf-training` depends unidirectionally on layers 1 through 7 and drives the layer-5
//! Candle backend with composable datasets, dual atomic checkpointing, early stopping,
//! pure-Rust evaluators, and `.pt` to `safetensors` release tooling. Most users should depend
//! on the top-level `stanza-resf` facade crate rather than this component directly.
//!
//! # Feature Flags
//!
//! | Feature | Default | Enabled Capabilities | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | Training engine, 11 task trainers, evaluators, UD L1–5 validation, release tools on CPU | Pure-Rust layer 1–7 dependencies |
//! | `cuda` | No | NVIDIA CUDA backend forwarding | Enables `stanza-resf-nn/cuda`, `stanza-resf-models/cuda` |
//! | `metal` | No | Apple Silicon Metal backend forwarding | Enables `stanza-resf-nn/metal`, `stanza-resf-models/metal` |
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`paths`], [`prep`], [`dataset`] | Canonical 24-variable [`TrainingPaths`], corpus utilities, [`Dataset`], and [`DataLoader`] |
//! | [`engine`] | [`TrainingEngine`], [`TrainingConfig`], [`TrainingCheckpointer`], and early stopping |
//! | [`trainers`] | `CharLm` and all 11 task trainers plus constituency ensemble builder |
//! | [`eval`], [`confusion`] | CoNLL-18 UD, Evalb/Parseval, NER, MWT, Lemma, MorphSeg, CoNLL-2012 Coref, and [`ConfusionMatrix`] |
//! | [`ud_validate`] | Extended Universal Dependencies CoNLL-U Level 1–5 validator |
//! | [`release`] | Batch `.pt` to `safetensors` converter and `resources_<ver>.json` manifest builder |
//!
//! # Quick Start
//!
//! ```rust
//! use stanza_resf_training::ConfusionMatrix;
//!
//! # fn main() -> stanza_resf_infra::Result<()> {
//! let cm = ConfusionMatrix::from_pairs(&["NOUN", "VERB", "NOUN"], &["NOUN", "VERB", "VERB"])?;
//! assert_eq!(cm.total(), 3);
//! assert_eq!(cm.correct(), 2);
//! # Ok(())
//! # }
//! ```

// DD:DQ-4 — Enforces memory safety at the crate root via deny(unsafe_code).
// DD:DQ-198 — Establishes layer-8 crates/stanza-training with unidirectional layer 1–7 dependencies.
// DD:DQ-200 — Isolates third-party concrete types and maintains Send + Sync public contracts.
// DD:DQ-216 — Exposes stage-2 corpus preprocessing, Pretrain builder, CharLm, and core UD 5 trainers.
// DD:DQ-228 — Completes the 9-module layer-8 stanza-resf-training architecture with all 11 task trainers and release tools.
// DD:DQ-267 — Declares CPU-default docs.rs target metadata without enabling GPU features.
// DD:DQ-268 — Formats layer-8 crate documentation with feature table, module table, facade note, and offline doctest.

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
/// Corpus preprocessing utilities and static pretrained word-vector (`Pretrain`) builders.
pub mod prep;
/// Batch `.pt` -> `safetensors` checkpoint conversion and `resources_<ver>.json` manifest builders.
pub mod release;
/// Task-specific neural model trainers built atop the Burn-to-Candle training engine.
pub mod trainers;
/// Extended Universal Dependencies CoNLL-U Level 1–5 validator.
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
pub use prep::{
    AnnotationStripTarget, CorpusSplit, CorpusSplitOptions, CorpusTransformConfig,
    PretrainBuildConfig, PretrainBuildReport, build_pretrain_from_reader, build_pretrain_from_text,
    convert_pretrain_checkpoint, extract_text_from_document, load_conllu_corpus,
    load_conllu_corpus_str, split_document_sentences, split_items, strip_annotations,
    transform_document,
};
pub use release::{
    BatchConvertConfig, BatchConvertReport, ConvertFailureRecord, ConvertOutputFormat,
    ConvertedArtifactReport, LanguageReleaseSpec, ManifestBuildConfig, ManifestBuildReport,
    batch_convert_directory, build_resource_manifest, compute_artifact_md5,
    convert_checkpoint_file, write_resource_manifest,
};
pub use trainers::{
    CharLmBatch, CharLmBatcher, CharLmDataset, CharLmSequenceSample, CharLmTrainer,
    CharLmTrainerConfig, CharLmTrainingReport, ConstituencyBatch, ConstituencyBatcher,
    ConstituencyDataset, ConstituencyEnsembleConfig, ConstituencyEnsembleReport,
    ConstituencyExample, ConstituencySentimentBatch, ConstituencySentimentBatcher,
    ConstituencySentimentDataset, ConstituencySentimentExample, ConstituencyTrainer,
    ConstituencyTrainerConfig, ConstituencyTrainingReport, CorefBatch, CorefBatcher, CorefDataset,
    CorefDevMetric, CorefDocumentSample, CorefHeadStrategy, CorefTrainer, CorefTrainerConfig,
    CorefTrainingReport, DEFAULT_PRETRAIN_CUTOFF_THRESHOLD, DEFAULT_RARE_WORD_PROB,
    DEFAULT_RARE_WORD_THRESHOLD, DEFAULT_WORD_CUTOFF, DepparseBatch, DepparseBatcher,
    DepparseDataset, DepparseSentenceSample, DepparseTrainer, DepparseTrainerConfig,
    DepparseTrainingReport, FrozenEvalEmbedder, LangIdBatch, LangIdBatcher, LangIdDataset,
    LangIdDevMetric, LangIdExample, LangIdTrainer, LangIdTrainerConfig, LangIdTrainingReport,
    LangIdVocabs, LemmaBatch, LemmaBatcher, LemmaClassifierBatch, LemmaClassifierBatcher,
    LemmaClassifierDataset, LemmaClassifierExample, LemmaClassifierTrainer,
    LemmaClassifierTrainerConfig, LemmaClassifierTrainingReport, LemmaDataset, LemmaExample,
    LemmaTrainer, LemmaTrainerConfig, LemmaTrainingReport, LrScheduleConfig, MorphSegBatch,
    MorphSegBatcher, MorphSegDataset, MorphSegDevMetric, MorphSegExample, MorphSegTrainer,
    MorphSegTrainerConfig, MorphSegTrainingReport, MwtBatch, MwtBatcher, MwtDataset, MwtExample,
    MwtTrainer, MwtTrainerConfig, MwtTrainingReport, NerBatch, NerBatcher, NerDataset,
    NerSentenceSample, NerTagScheme, NerTrainer, NerTrainerConfig, NerTrainingReport,
    OptimizerConfig, ParamGroupRule, PlateauMode, PosBatch, PosBatcher, PosDataset,
    PosSentenceSample, PosTrainer, PosTrainerConfig, PosTrainingReport, SentimentBatch,
    SentimentBatcher, SentimentDataset, SentimentDevMetric, SentimentExample, SentimentLossKind,
    SentimentTrainer, SentimentTrainerConfig, SentimentTrainingReport, TokenizerBatch,
    TokenizerBatcher, TokenizerDataset, TokenizerSample, TokenizerTrainer, TokenizerTrainerConfig,
    TokenizerTrainingReport, XPOS_AUTO_COMPOSITE_THRESHOLD, XPOS_COMPOSITE_SEPARATORS,
    XposVocabMode, attach_contextual_classifiers, build_char_vocab_from_words, build_charlm_vocab,
    build_constituency_ensemble, build_constituency_ensemble_from_models,
    build_constituency_vocabs, build_depparse_vocab, build_frequency_vocab, build_langid_vocabs,
    build_lemma_pos_dict, build_lemma_vocabs, build_lora_contextual_embedder, build_lr_scheduler,
    build_morphseg_vocab, build_mwt_expansion_dict, build_mwt_vocab, build_ner_vocab,
    build_optimizer, build_pos_vocab, build_tokenizer_lexicon, build_tokenizer_vocab,
    build_training_engine, build_word_vocab_with_unk_drop, check_has_informative_lemmas,
    choose_simplest_xpos_vocab, export_lora_checkpoint, extract_lemma_examples,
    extract_mwt_examples, harmonic_mean, mwts_composed_of_words, normalize_ner_tag_column,
    resolve_compute_device, resolve_word_cutoff, select_pos_primary_metric,
    summarize_ner_tag_counts, wrap_frozen_contextual_embedder,
};
pub use ud_validate::{
    UD_LEVEL3_TESTIDS, UD_LEVEL4_TESTIDS, UD_LEVEL5_TESTIDS, UD_METADATA_FILES,
    UdExtendedValidationIssue, UdExtendedValidationLevel, UdExtendedValidationOptions,
    UdExtendedValidationReport, UdFeatureSpec, UdLanguageMetadata, validate_conllu_extended_file,
    validate_conllu_extended_str, validate_document_extended,
};
