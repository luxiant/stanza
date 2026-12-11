//! Layer-4 pipeline execution contracts, strongly typed configuration,
//! backend-neutral context, requirement verification and ordering, explicit registry,
//! and built-in non-neural processors for Rust Stanza.
//!
//! This crate depends unidirectionally on layers 1 through 3 (`stanza-infra`,
//! `stanza-doc`, and `stanza-resources`) and keeps all neural runtime concerns
//! decoupled behind object-safe, `Send + Sync` trait boundaries.

#![deny(unsafe_code)]

// DD:DQ-74 — Establishes layer-4 stanza-pipeline with unidirectional dependencies on layers 1-3.
// DD:DQ-76 — Enforces Send + Sync contracts and excludes third-party concrete types from public APIs.

pub mod builtin;
pub mod config;
pub mod context;
pub mod processor;
pub mod registry;
pub mod requirements;

pub use builtin::{
    IDENTITY_VARIANT, IdentityLemmatizer, IdentityLemmatizerFactory, PRETOKENIZED_VARIANT,
    PretokenizedTokenizer, PretokenizedTokenizerFactory,
};
pub use config::{ConfigValue, ProcessorConfig, split_processor_options, standard_processor_names};
pub use context::{DeviceSpec, ProcessorContext};
pub use processor::{Processor, ProcessorFactory};
pub use registry::ProcessorRegistry;
pub use requirements::{
    ExecutionPlan, ProcessorSpecEntry, Requirement, RequirementSet, plan_execution_order,
    validate_processor_chain,
};
