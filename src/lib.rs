#![deny(unsafe_code)]
//! Pure-Rust implementation of Stanford Stanza (`v1.15.1` baseline) structured as a
//! unidirectional eight-layer natural language processing workspace.
//!
//! `stanza-resf` (library crate `stanza_resf`) is the top-level facade crate. It re-exports
//! document structures, Universal Dependencies (UD) CoNLL-U codecs, resource management,
//! single-language and multilingual pipelines, pure-Rust neural inference and training, pattern
//! query and rewriting engines, and evaluators directly at the crate root without a separate
//! `prelude` module. Default builds run on CPU with zero CLI dependencies; optional `cli`,
//! `cuda`, and `metal` features enable the `stanza-resf` binary and GPU acceleration. Requires
//! Rust 1.95.0 or later (`edition = "2024"`).
//!
//! # Design Guarantees
//!
//! - **Memory safety:** Every crate enforces `#![deny(unsafe_code)]`.
//! - **Deterministic execution:** Ordered maps (`BTreeMap`), deterministic vocabularies, explicit
//!   PRNG seeds, and stable CoNLL-U / JSON / TOML serialization yield repeatable outputs.
//! - **Lock-free concurrent inference:** Loaded models, vocabularies, caches, and pipelines
//!   implement `Send + Sync`, allowing shared read-only execution across threads.
//! - **Bounded, non-executing model and archive I/O:** PyTorch `.pt` files (both ZIP and legacy
//!   sequential containers) are read through a non-executing whitelist parser without invoking
//!   Python Pickle bytecode, and `default.zip` extraction applies two-phase Zip Slip and size
//!   guards.
//! - **Zero Java runtime dependency:** `TokensRegex`, `Semgrex`, `Ssurgeon`, `Tregex`, `Tsurgeon`,
//!   UD enhanced dependency conversion, CoNLL-U Level 1–5 validation, and Evalb/CoNLL-18/CoNLL-12
//!   evaluators run in pure Rust.
//!
//! # Feature Flags & Dependency Impact
//!
//! | Feature | Default | Enabled Capabilities | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | Complete layers 1–8 library API on CPU (`stanza_resf`) | Pure-Rust core workspace dependencies only |
//! | `cli` | No | `cli` module and `stanza-resf` binary (9 subcommands) | Adds optional `clap`, `serde`, `serde_json`, `toml`, `tracing` to root crate |
//! | `cuda` | No | NVIDIA CUDA backend forwarding (`stanza-resf-nn`, `stanza-resf-models`, `stanza-resf-training`) | Enables `candle-core/cuda` and `candle-nn/cuda` (requires CUDA toolkit) |
//! | `metal` | No | Apple Silicon Metal backend forwarding (`stanza-resf-nn`, `stanza-resf-models`, `stanza-resf-training`) | Enables `candle-core/metal` and `candle-nn/metal` (macOS only) |
//!
//! # Quick Start
//!
//! Parse CoNLL-U in memory, run built-in non-neural processors, and execute pattern queries
//! without downloading models or accessing the network:
//!
//! ```rust
//! use stanza_resf::pipeline::{IdentityLemmatizer, PretokenizedTokenizer};
//! use stanza_resf::{CoNLL, Pipeline, SemgrexPattern, TokensRegexPattern};
//!
//! # fn main() -> stanza_resf::Result<()> {
//! let conllu = concat!(
//! "# sent_id = 1\n",
//! "# text = Cats sleep.\n",
//! "1\tCats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
//! "2\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No\n",
//! "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
//! );
//!
//! let doc = CoNLL::conll2doc(conllu)?;
//! let noun_hits = TokensRegexPattern::compile("[{upos:NOUN}]")?.find_doc(&doc)?;
//! assert_eq!(noun_hits.total_matches(), 1);
//!
//! let subj_hits = SemgrexPattern::compile("{upos:VERB} >nsubj {upos:NOUN}")?.find_doc(&doc)?;
//! assert_eq!(subj_hits.total_matches(), 1);
//!
//! let pipe = Pipeline::from_processors(
//! "en",
//! vec![
//! Box::new(PretokenizedTokenizer::new()),
//! Box::new(IdentityLemmatizer::new()),
//! ],
//! )?;
//! let annotated = pipe.process("Cats sleep")?;
//! assert_eq!(annotated.sentences()[0].words().count(), 2);
//! # Ok(())
//! # }
//! ```
//!
//! Download official models and run the default neural pipeline:
//!
//! ```rust,no_run
//! use stanza_resf::{Pipeline, default_pipeline_options, download};
//!
//! # fn main() -> stanza_resf::Result<()> {
//! download("en")?;
//! let pipe = Pipeline::with_options(default_pipeline_options("en"))?;
//! let doc = pipe.process("Stanford University is in California.")?;
//! assert!(!doc.sentences().is_empty());
//! # Ok(())
//! # }
//! ```
//!
//! Install and run the optional command-line interface (see the `cli` module when compiled with
//! `--features cli`):
//!
//! ```bash
//! cargo install stanza-resf --features cli
//! stanza-resf download en
//! printf "Stanford University is in California.\n" | stanza-resf run -l en | stanza-resf validate -
//! ```
//!
//! # Module & Re-export Navigation
//!
//! Core types and entry points from layers 1 through 8 are re-exported directly at the crate
//! root without a `prelude` module. Full subsystem modules are accessible under the following
//! namespaces:
//!
//! | Module | Layer / Responsibility |
//! | --- | --- |
//! | [`constants`], [`paths`], [`diag`], [`serde`] | Layer 1 (`stanza-resf-infra`): unified [`StanzaError`]/[`Result`], processor constants, cache paths, deterministic serialization, tracing helpers |
//! | [`doc`], [`conll`], [`tree`], [`vocab`], [`validate`] | Layer 2 (`stanza-resf-doc`): UD document hierarchy, PTB constituency [`Tree`], vocabularies, CoNLL-U codec, Level 1–2 validation |
//! | [`resources`] | Layer 3 (`stanza-resf-resources`): resource manifests, language catalog, MD5 verification, safe ZIP extraction, HTTP downloader |
//! | [`pipeline`] | Layer 4 (`stanza-resf-pipeline`): [`Processor`] traits, requirement ordering, [`Pipeline`], [`MultilingualPipeline`], streaming |
//! | [`nn`] | Layer 5 (`stanza-resf-nn`): Candle-backed [`Tensor`], [`ParamStore`], safe [`Checkpoint`] I/O, RNN/CNN/Transformer/LoRA blocks, optimizers |
//! | [`models`] | Layer 6 (`stanza-resf-models`): 11 neural task models and processors, Hugging Face subword tokenization, standard registry |
//! | [`query`] | Layer 7 (`stanza-resf-query`): `TokensRegex`, `Semgrex`, `Ssurgeon`, `Tregex`, `Tsurgeon`, and UD enhanced dependency conversion |
//! | [`training`] | Layer 8 (`stanza-resf-training`): training engine, 11 task trainers, CoNLL-18/Evalb/NER/Coref evaluators, UD Level 1–5 validation, release tools |
//! | `cli` *(feature `cli`)* | Optional CLI entry points (`run_cli`, `run_cli_with_context`, `CliContext`, `CliExitCode`) backing the `stanza-resf` binary |
//!
//! # Migration from Python Stanza (`v1.15.1`) & Scope (`1.0.0`)
//!
//! Core domain types (`Document`, `Sentence`, `Token`, `Word`, `Span`, `CoNLL`, `Pipeline`,
//! `MultilingualPipeline`, `DownloadMethod`, `download`) follow Stanford Stanza `v1.15.1` naming
//! and CoNLL-U conventions with four structural changes for Rust:
//!
//! - **Typed error propagation:** Fallible operations return [`Result<T>`] backed by
//!   [`StanzaError`] instead of raising Python exceptions.
//! - **Single ownership without parent back-pointers:** Documents own sentences, tokens, and
//!   words directly as `Send + Sync` values without reference cycles.
//! - **Safe tensor serialization:** Pretrained `.pt` checkpoints load via a non-executing parser
//!   and convert losslessly to canonical `safetensors` bundles; arbitrary Pickle execution is
//!   rejected.
//! - **Intentional exclusions:** Java CoreNLP bridges (`CoreNLPClient`, `install_corenlp`),
//!   Pickle code execution, and external Python tokenizer wrappers (`spacy`, `jieba`, `sudachipy`)
//!   are omitted.
//!
//! ```python
//! # Python Stanza
//! import stanza
//! stanza.download("en")
//! nlp = stanza.Pipeline("en")
//! doc = nlp("Stanford University is in California.")
//! ```
//!
//! ```rust,no_run
//! // Rust stanza-resf
//! use stanza_resf::{Pipeline, default_pipeline_options, download};
//!
//! # fn main() -> stanza_resf::Result<()> {
//! download("en")?;
//! let nlp = Pipeline::with_options(default_pipeline_options("en"))?;
//! let doc = nlp.process("Stanford University is in California.")?;
//! # let _ = doc;
//! # Ok(())
//! # }
//! ```
//!
//! **Verification scope (`1.0.0`):** Real-model conversion and inference parity against Python
//! Stanza `v1.15.1` have been verified on Linux `x86_64` CPU for English (`tokenize`, `mwt`,
//! `pos`, `lemma`, `depparse`, `ner`, `sentiment`, `constituency`), Spanish (`tokenize`, `mwt`,
//! `pos`, `lemma`, `depparse`), multilingual `langid`, and lossless `.pt` to `safetensors`
//! conversion of `en/coref`. Cross-compilation to `x86_64-pc-windows-gnu` has been verified with
//! `cargo check`. Five environments remain unverified locally due to hardware and OS constraints:
//! `--features cuda`, `--features metal`, native macOS and Windows runtime execution, large
//! Transformer presets (`en/coref`, `default_accurate`) and long training runs, and real `.pt`
//! models for languages beyond `en`, `es`, and multilingual `langid`.

// DD:DQ-2 — Root crate serves as the top-level library facade in the multi-crate workspace.
// DD:DQ-286 — Re-exports all eight renamed stanza-resf-* layer crates under stable root facade modules.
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
// DD:DQ-267 — Declares docs.rs metadata in Cargo.toml while keeping zero new external crates and frozen API signatures.
// DD:DQ-268 — Formats top-level crate documentation in the six-section docs.rs layout with offline and no_run examples.

#[cfg(feature = "cli")]
pub mod cli;

pub use stanza_resf_doc::{
    CharVocab, CoNLL, CompositeVocab, ConllReadOptions, ConllWriteOptions, CorefAttachment,
    CorefChain, CorefMention, CorefWordIndex, Dependency, Document, MultiVocab, Sentence, Span,
    Token, TokenId, Tree, ValidationIssue, ValidationLevel, ValidationOptions, ValidationReport,
    Vocab, VocabEntry, Word, WordId, conll, doc, tree, validate, validate_conllu_file,
    validate_conllu_file_with_options, validate_conllu_str, validate_conllu_str_with_options,
    validate_document, validate_sentence, vocab,
};
pub use stanza_resf_infra::constants::{
    self, CRATE_VERSION, ProcessorName, RESOURCES_VERSION, STANZA_BASELINE_VERSION,
    normalize_lang_code,
};
pub use stanza_resf_infra::error::{Result, StanzaError};
pub use stanza_resf_infra::paths::{
    self, ENV_RESOURCES_DIR, default_resources_dir, resolve_resources_dir,
};
pub use stanza_resf_infra::{diag, serde};
pub use stanza_resf_models as models;
pub use stanza_resf_models::{
    ConstituencyModel, ConstituencyProcessor, CorefModel, CorefProcessor, DepparseModel,
    DepparseProcessor, HfSubwordTokenizer, LangIdModel, LangIdProcessor, LemmaClassifierModel,
    LemmaModel, LemmaProcessor, MorphSegModel, MorphSegProcessor, MwtModel, MwtProcessor, NerModel,
    NerProcessor, PosModel, PosProcessor, SentimentModel, SentimentProcessor, TokenizeProcessor,
    TokenizerModel, TreeEmbedding, default_multilingual_options, default_pipeline_options,
    default_registry, register_models,
};
pub use stanza_resf_nn as nn;
pub use stanza_resf_nn::{
    CharLm, Checkpoint, CheckpointFormat, CheckpointLoadOptions, ComputeDevice, ContextualEmbedder,
    DType, DeviceRequest, FoundationCache, LoraAdapter, ParamStore, Pretrain, Tensor,
};
pub use stanza_resf_pipeline as pipeline;
pub use stanza_resf_pipeline::{
    ConfigValue, DEFAULT_MULTILINGUAL_CACHE_SIZE, DEFAULT_STREAM_BATCH_SIZE, DeviceSpec,
    ExecutionPlan, LanguageDetector, MultilingualPipeline, MultilingualPipelineOptions, Pipeline,
    PipelineInput, PipelineOptions, PipelineStream, Processor, ProcessorConfig, ProcessorContext,
    ProcessorFactory, ProcessorRegistry, ProcessorSpecEntry, Requirement,
};
pub use stanza_resf_query as query;
pub use stanza_resf_query::{
    EnhancerLanguageRules, GraphViewMode, SemgrexDocResult, SemgrexMatcher, SemgrexOptions,
    SemgrexPattern, SsurgeonDocResult, SsurgeonOptions, SsurgeonPattern, SsurgeonRuleSet,
    SsurgeonRuleSpec, TokensRegexDocResult, TokensRegexMatcher, TokensRegexOptions,
    TokensRegexPattern, TregexMatch, TregexMatcher, TregexOptions, TregexPattern,
    TsurgeonDocResult, TsurgeonOptions, TsurgeonPattern, TsurgeonRuleSpec, TsurgeonScript,
    UdEnhancer, UdEnhancerDocResult, UdEnhancerOptions,
};
pub use stanza_resf_resources as resources;
pub use stanza_resf_resources::{
    DownloadMethod, DownloadOptions, DownloadPlan, DownloadReport, ExtractOptions, ExtractReport,
    InstalledInventory, PackageSpec, ProcessorSpec, ProxyConfig, ResolvedPipelineResources,
    ResourceCache, ResourceConfig, ResourceManifest, ResourceRequest, TransportConfig, download,
    download_with_options, prepare_pipeline_resources,
};
pub use stanza_resf_training as training;
// DD:DQ-237 — Completes layer-8 top-level facade with 19 stage-3 symbols (51 layer-8 root symbols total).
pub use stanza_resf_training::{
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
