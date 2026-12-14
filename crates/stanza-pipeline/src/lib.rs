//! Layer-4 pipeline contracts, processor registry, requirement ordering, and
//! single-language and multilingual orchestration for the `stanza-resf` workspace.
//!
//! `stanza-resf-pipeline` depends unidirectionally on layers 1 through 3 (`stanza-resf-infra`,
//! `stanza-resf-doc`, `stanza-resf-resources`) and isolates neural execution behind object-safe,
//! `Send + Sync` [`Processor`] and [`ProcessorFactory`] traits. Most users should depend on
//! the top-level `stanza-resf` facade crate rather than this component directly.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`builtin`] | Non-neural built-in processors ([`PretokenizedTokenizer`], [`IdentityLemmatizer`]) |
//! | [`config`] | Typed [`ProcessorConfig`], [`ConfigValue`], and flat-option splitting |
//! | [`context`] | Backend-neutral [`ProcessorContext`] and [`DeviceSpec`] |
//! | [`core`] | Single-language [`Pipeline`], [`PipelineOptions`], [`PipelineInput`], and [`PipelineStream`] |
//! | [`multilingual`] | [`MultilingualPipeline`], [`LanguageDetector`], and LRU cache routing |
//! | [`processor`] | Object-safe `Send + Sync` [`Processor`] and [`ProcessorFactory`] traits |
//! | [`registry`] | Explicit [`ProcessorRegistry`] mapping `(name, variant)` pairs to factories |
//! | [`requirements`] | Requirement dependency graph verification and topological [`ExecutionPlan`] |
//!
//! # Quick Start
//!
//! ```rust
//! use stanza_resf_pipeline::{IdentityLemmatizer, Pipeline, PretokenizedTokenizer};
//!
//! # fn main() -> stanza_resf_infra::Result<()> {
//! let pipe = Pipeline::from_processors(
//! "en",
//! vec![
//! Box::new(PretokenizedTokenizer::new()),
//! Box::new(IdentityLemmatizer::new()),
//! ],
//! )?;
//! let doc = pipe.process("Birds fly")?;
//! let lemmas: Vec<Option<&str>> = doc.sentences()[0]
//!.words()
//!.map(|w| w.lemma())
//!.collect();
//! assert_eq!(lemmas, vec![Some("Birds"), Some("fly")]);
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

// DD:DQ-74 — Establishes layer-4 stanza-resf-pipeline with unidirectional dependencies on layers 1-3.
// DD:DQ-76 — Enforces Send + Sync contracts and excludes third-party concrete types from public APIs.
// DD:DQ-88 — Completes the 8-module layer-4 stanza-resf-pipeline crate with zero new external crates.
// DD:DQ-268 — Formats layer-4 crate documentation with module table, facade note, and offline doctest.

pub mod builtin;
pub mod config;
pub mod context;
pub mod core;
pub mod multilingual;
pub mod processor;
pub mod registry;
pub mod requirements;

pub use builtin::{
    IDENTITY_VARIANT, IdentityLemmatizer, IdentityLemmatizerFactory, PRETOKENIZED_VARIANT,
    PretokenizedTokenizer, PretokenizedTokenizerFactory,
};
pub use config::{ConfigValue, ProcessorConfig, split_processor_options, standard_processor_names};
pub use context::{DeviceSpec, ProcessorContext};
pub use core::{
    DEFAULT_STREAM_BATCH_SIZE, Pipeline, PipelineInput, PipelineOptions, PipelineStream,
};
pub use multilingual::{
    DEFAULT_MULTILINGUAL_CACHE_SIZE, LanguageDetector, MultilingualPipeline,
    MultilingualPipelineOptions,
};
pub use processor::{Processor, ProcessorFactory};
pub use registry::ProcessorRegistry;
pub use requirements::{
    ExecutionPlan, ProcessorSpecEntry, Requirement, RequirementSet, plan_execution_order,
    validate_processor_chain,
};
