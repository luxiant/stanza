#![deny(unsafe_code)]
//! Top-level facade crate (`stanza-resf` / `stanza_resf`) for the pure-Rust Stanza natural language processing library.
//!
//! Public symbols from lower-layer workspace crates are re-exported directly at the crate root
//! without introducing a separate `prelude` module, preserving the flat top-level import style
//! of Stanford Python Stanza.
//!
//! Currently exposes layer-1 foundational primitives (`StanzaError`, `Result`,
//! version and processor constants, resource path resolution, deterministic JSON/TOML helpers,
//! and subscriber-free tracing diagnostics), the complete layer-2 surface
//! (`Document`, `Sentence`, `Token`, `Word`, `Span`, coreference types, `TokenId`, `WordId`,
//! `Dependency`, `CoNLL`, `ConllReadOptions`, `ConllWriteOptions`, `Tree`, `Vocab`,
//! `CharVocab`, `CompositeVocab`, `MultiVocab`, `VocabEntry`, and CoNLL-U Level 1/2
//! validation types and entry points), the complete layer-3 resource management surface
//! (`resources`, `DownloadMethod`, `ResourceConfig`, `ResourceManifest`, `ResourceCache`,
//! `InstalledInventory`, `ResourceRequest`, `PackageSpec`, `ProcessorSpec`, `DownloadPlan`,
//! `ResolvedPipelineResources`, `download`, `download_with_options`, `prepare_pipeline_resources`,
//! `DownloadOptions`, `DownloadReport`, `ProxyConfig`, `TransportConfig`, `ExtractOptions`,
//! and `ExtractReport`), the complete layer-4 pipeline surface (`pipeline`, `Processor`,
//! `ProcessorFactory`, `ProcessorContext`, `DeviceSpec`, `ProcessorConfig`, `ConfigValue`,
//! `Requirement`, `ProcessorSpecEntry`, `ExecutionPlan`, `ProcessorRegistry`, `Pipeline`,
//! `PipelineOptions`, `PipelineInput`, `PipelineStream`, `DEFAULT_STREAM_BATCH_SIZE`,
//! `MultilingualPipeline`, `MultilingualPipelineOptions`, `LanguageDetector`, and
//! `DEFAULT_MULTILINGUAL_CACHE_SIZE`), the complete layer-5 neural network foundation surface
//! (`nn` exposing all 16 modules, plus 13 root re-exports: `ComputeDevice`, `DeviceRequest`,
//! `DType`, `Tensor`, `ParamStore`, `Checkpoint`, `CheckpointFormat`, `CheckpointLoadOptions`,
//! `FoundationCache`, `Pretrain`, `CharLm`, `ContextualEmbedder`, and `LoraAdapter`),
//! and the complete layer-6 neural model surface (`models` exposing all 15 modules, plus
//! 29 root re-exports: `default_registry`, `register_models`, `default_pipeline_options`,
//! `default_multilingual_options`, `TokenizerModel`, `MwtModel`, `PosModel`, `LemmaModel`,
//! `DepparseModel`, `TokenizeProcessor`, `MwtProcessor`, `PosProcessor`, `LemmaProcessor`,
//! `DepparseProcessor`, `HfSubwordTokenizer`, `LemmaClassifierModel`, `NerModel`,
//! `SentimentModel`, `LangIdModel`, `MorphSegModel`, `NerProcessor`, `SentimentProcessor`,
//! `LangIdProcessor`, `MorphSegProcessor`, `ConstituencyModel`, `ConstituencyProcessor`,
//! `TreeEmbedding`, `CorefModel`, and `CorefProcessor`), and the complete layer-7 query,
//! rewriting, and UD enhancement surface (`query` exposing all 7 modules `attr`, `enhancer`,
//! `matcher`, `tokensregex`, `semgrex`, `ssurgeon`, and `tsurgeon`, plus 27 root re-exports:
//! `TokensRegexPattern`, `TokensRegexMatcher`, `TokensRegexOptions`, `TokensRegexDocResult`,
//! `GraphViewMode`, `SemgrexPattern`, `SemgrexMatcher`, `SemgrexOptions`, `SemgrexDocResult`,
//! `SsurgeonPattern`, `SsurgeonRuleSet`, `SsurgeonRuleSpec`, `SsurgeonOptions`,
//! `SsurgeonDocResult`, `TregexPattern`, `TregexMatcher`, `TregexOptions`, `TregexMatch`,
//! `TsurgeonPattern`, `TsurgeonScript`, `TsurgeonRuleSpec`, `TsurgeonOptions`,
//! `TsurgeonDocResult`, `UdEnhancer`, `UdEnhancerOptions`, `EnhancerLanguageRules`, and
//! `UdEnhancerDocResult`), and the complete layer-8 training surface (`training` exposing all
//! 9 modules `paths`, `dataset`, `engine`, `eval`, `confusion`, `ud_validate`, `prep`,
//! `trainers`, and `release`, plus 51 root re-exports: `TrainingPaths`, `Dataset`, `Batcher`,
//! `DataLoader`, `DataLoaderConfig`, `TrainableModel`, `TrainStep`, `EvalStep`, `TrainingConfig`,
//! `TrainingEngine`, `TrainingCheckpointer`, `EarlyStoppingConfig`, `TrainingReport`,
//! `ConfusionMatrix`, `UdLanguageMetadata`, `UdExtendedValidationReport`, `PretrainBuildConfig`,
//! `build_pretrain_from_text`, `CharLmTrainerConfig`, `CharLmTrainer`, `TokenizerTrainerConfig`,
//! `TokenizerTrainer`, `MwtTrainerConfig`, `MwtTrainer`, `PosTrainerConfig`, `PosTrainer`,
//! `LemmaTrainerConfig`, `LemmaTrainer`, `LemmaClassifierTrainerConfig`,
//! `LemmaClassifierTrainer`, `DepparseTrainerConfig`, `DepparseTrainer`, `NerTrainerConfig`,
//! `NerTrainer`, `SentimentTrainerConfig`, `SentimentTrainer`, `LangIdTrainerConfig`,
//! `LangIdTrainer`, `MorphSegTrainerConfig`, `MorphSegTrainer`, `ConstituencyTrainerConfig`,
//! `ConstituencyTrainer`, `build_constituency_ensemble`, `CorefTrainerConfig`, `CorefTrainer`,
//! `BatchConvertConfig`, `BatchConvertReport`, `batch_convert_directory`, `ManifestBuildConfig`,
//! `ManifestBuildReport`, and `build_resource_manifest`).

// DD:DQ-2 — Root crate serves as the top-level library facade in the multi-crate workspace.
// DD:DQ-4 — Enforce memory safety at the crate root via deny(unsafe_code).
// DD:DQ-5 — Re-export public symbols directly at the crate root without a prelude module.
// DD:DQ-10 — Re-export unified StanzaError and Result at the top-level crate root.
// DD:DQ-29 — Re-export layer-2 doc-1 core types and doc/conll modules at the crate root.
// DD:DQ-32 — Re-export CorefWordIndex, ConllReadOptions, and ConllWriteOptions at the crate root.
// DD:DQ-43 — Complete layer-2 root re-exports with Tree, Vocab hierarchy, validator APIs, and modules.
// DD:DQ-58 — Re-export layer-3 resources module and ten core offline resource types at the crate root.
// DD:DQ-72 — Complete layer-3 root re-exports with download, pipeline prep, transport, and archive symbols.
// DD:DQ-86 — Re-export layer-4 pipeline module and ten core pipeline-1 symbols at the crate root.
// DD:DQ-97 — Complete layer-4 root re-exports with Pipeline, MultilingualPipeline, and streaming/detector symbols.
// DD:DQ-115 — Open layer-5 stage-1 facade with nn module and eight foundational root re-exports.
// DD:DQ-132 — Complete layer-5 facade with 16-module nn surface and five shared root entry points (13 total).
// DD:DQ-145 — Open layer-6 stage-1 facade with models module and 14 core UD root re-exports while preserving pipeline types.
// DD:DQ-157 — Open layer-6 stage-2 facade with 13-module models surface and 10 applied root re-exports (24 total) without prelude.
// DD:DQ-167 — Complete layer-6 facade with 15-module models surface and 5 structure/document root re-exports (29 total) without prelude.
// DD:DQ-183 — Open layer-7 stage-1 facade with query module and 14 TokensRegex/Semgrex/Ssurgeon root re-exports without prelude.
// DD:DQ-195 — Complete layer-7 facade with 7-module query surface and 13 Tregex/Tsurgeon/UD Enhancer root re-exports (27 total) without prelude.
// DD:DQ-213 — Open layer-8 stage-1 facade with training module and 16 core training/eval/UD-validation root re-exports without prelude.
// DD:DQ-225 — Open layer-8 stage-2 facade adding 16 Pretrain/CharLm/core-UD trainer root re-exports (32 total) without prelude.
// DD:DQ-240 — Conditionally exposes the optional cli module without adding a prelude or polluting default features.
// DD:DQ-250 — Keeps default facade exports unchanged while gating pub mod cli behind feature = "cli".
// DD:DQ-260 — Publishes the root facade crate as stanza-resf (library crate stanza_resf) while preserving sub-crate names.

#[cfg(feature = "cli")]
pub mod cli;

pub use stanza_doc::{
    CharVocab, CoNLL, CompositeVocab, ConllReadOptions, ConllWriteOptions, CorefAttachment,
    CorefChain, CorefMention, CorefWordIndex, Dependency, Document, MultiVocab, Sentence, Span,
    Token, TokenId, Tree, ValidationIssue, ValidationLevel, ValidationOptions, ValidationReport,
    Vocab, VocabEntry, Word, WordId, conll, doc, tree, validate, validate_conllu_file,
    validate_conllu_file_with_options, validate_conllu_str, validate_conllu_str_with_options,
    validate_document, validate_sentence, vocab,
};
pub use stanza_infra::constants::{
    self, CRATE_VERSION, ProcessorName, RESOURCES_VERSION, STANZA_BASELINE_VERSION,
    normalize_lang_code,
};
pub use stanza_infra::error::{Result, StanzaError};
pub use stanza_infra::paths::{
    self, ENV_RESOURCES_DIR, default_resources_dir, resolve_resources_dir,
};
pub use stanza_infra::{diag, serde};
pub use stanza_models as models;
pub use stanza_models::{
    ConstituencyModel, ConstituencyProcessor, CorefModel, CorefProcessor, DepparseModel,
    DepparseProcessor, HfSubwordTokenizer, LangIdModel, LangIdProcessor, LemmaClassifierModel,
    LemmaModel, LemmaProcessor, MorphSegModel, MorphSegProcessor, MwtModel, MwtProcessor, NerModel,
    NerProcessor, PosModel, PosProcessor, SentimentModel, SentimentProcessor, TokenizeProcessor,
    TokenizerModel, TreeEmbedding, default_multilingual_options, default_pipeline_options,
    default_registry, register_models,
};
pub use stanza_nn as nn;
pub use stanza_nn::{
    CharLm, Checkpoint, CheckpointFormat, CheckpointLoadOptions, ComputeDevice, ContextualEmbedder,
    DType, DeviceRequest, FoundationCache, LoraAdapter, ParamStore, Pretrain, Tensor,
};
pub use stanza_pipeline as pipeline;
pub use stanza_pipeline::{
    ConfigValue, DEFAULT_MULTILINGUAL_CACHE_SIZE, DEFAULT_STREAM_BATCH_SIZE, DeviceSpec,
    ExecutionPlan, LanguageDetector, MultilingualPipeline, MultilingualPipelineOptions, Pipeline,
    PipelineInput, PipelineOptions, PipelineStream, Processor, ProcessorConfig, ProcessorContext,
    ProcessorFactory, ProcessorRegistry, ProcessorSpecEntry, Requirement,
};
pub use stanza_query as query;
pub use stanza_query::{
    EnhancerLanguageRules, GraphViewMode, SemgrexDocResult, SemgrexMatcher, SemgrexOptions,
    SemgrexPattern, SsurgeonDocResult, SsurgeonOptions, SsurgeonPattern, SsurgeonRuleSet,
    SsurgeonRuleSpec, TokensRegexDocResult, TokensRegexMatcher, TokensRegexOptions,
    TokensRegexPattern, TregexMatch, TregexMatcher, TregexOptions, TregexPattern,
    TsurgeonDocResult, TsurgeonOptions, TsurgeonPattern, TsurgeonRuleSpec, TsurgeonScript,
    UdEnhancer, UdEnhancerDocResult, UdEnhancerOptions,
};
pub use stanza_resources as resources;
pub use stanza_resources::{
    DownloadMethod, DownloadOptions, DownloadPlan, DownloadReport, ExtractOptions, ExtractReport,
    InstalledInventory, PackageSpec, ProcessorSpec, ProxyConfig, ResolvedPipelineResources,
    ResourceCache, ResourceConfig, ResourceManifest, ResourceRequest, TransportConfig, download,
    download_with_options, prepare_pipeline_resources,
};
pub use stanza_training as training;
// DD:DQ-237 — Completes layer-8 top-level facade with 19 stage-3 symbols (51 layer-8 root symbols total).
pub use stanza_training::{
    BatchConvertConfig, BatchConvertReport, Batcher, CharLmTrainer, CharLmTrainerConfig,
    ConfusionMatrix, ConstituencyTrainer, ConstituencyTrainerConfig, CorefTrainer,
    CorefTrainerConfig, DataLoader, DataLoaderConfig, Dataset, DepparseTrainer,
    DepparseTrainerConfig, EarlyStoppingConfig, EvalStep, LangIdTrainer, LangIdTrainerConfig,
    LemmaClassifierTrainer, LemmaClassifierTrainerConfig, LemmaTrainer, LemmaTrainerConfig,
    ManifestBuildConfig, ManifestBuildReport, MorphSegTrainer, MorphSegTrainerConfig, MwtTrainer,
    MwtTrainerConfig, NerTrainer, NerTrainerConfig, PosTrainer, PosTrainerConfig,
    PretrainBuildConfig, SentimentTrainer, SentimentTrainerConfig, TokenizerTrainer,
    TokenizerTrainerConfig, TrainStep, TrainableModel, TrainingCheckpointer, TrainingConfig,
    TrainingEngine, TrainingPaths, TrainingReport, UdExtendedValidationReport, UdLanguageMetadata,
    batch_convert_directory, build_constituency_ensemble, build_pretrain_from_text,
    build_resource_manifest,
};
