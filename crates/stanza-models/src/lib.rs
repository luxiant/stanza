//! Layer-6 task-specific neural NLP models and processors for Rust Stanza.
//!
//! Depends unidirectionally on layers 1 through 5 (`stanza-infra`, `stanza-doc`,
//! `stanza-resources`, `stanza-pipeline`, `stanza-nn`) plus `serde`, exposing
//! `Send + Sync` single-model inference and training entry points alongside
//! layer-4 [`stanza_pipeline::Processor`] and [`stanza_pipeline::ProcessorFactory`]
//! implementations across eight modules (`bridge`, `common`, `tokenize`, `mwt`,
//! `pos`, `lemma`, `depparse`, `registry`).

#![deny(unsafe_code)]

// DD:DQ-134 — Establishes layer-6 crates/stanza-models with unidirectional dependencies on layers 1 through 5.
// DD:DQ-136 — Keeps zero new workspace dependencies, isolates external types, and guarantees Send + Sync public contracts.
// DD:DQ-144 — Exposes 8 layer-6 modules including registry bundle and pipeline option builders.

pub mod bridge;
pub mod common;
pub mod depparse;
pub mod lemma;
pub mod mwt;
pub mod pos;
pub mod registry;
pub mod tokenize;

pub use bridge::{
    backward_charlm_path, dependency_path, device_spec_to_request, forward_charlm_path,
    foundation_cache_from_context, optional_model_path, pretrain_path, primary_model_path,
    resolve_compute_device,
};
pub use common::{
    ConfigReader, DeltaVocab, SEQ2SEQ_EOS, SEQ2SEQ_EOS_ID, SEQ2SEQ_PAD_ID, SEQ2SEQ_SOS,
    SEQ2SEQ_SOS_ID, SEQ2SEQ_UNK_ID, SEQ2SEQ_VOCAB_PREFIX, Seq2SeqVocab, TOKEN_PAD_ID, TOKEN_UNK_ID,
    TOKEN_VOCAB_PREFIX, TokenVocab, WordVocabAdapter, chunk_by_max_tokens, extract_char_vocab,
    extract_composite_vocab, extract_multi_vocab, extract_vocab, extract_word_vocab_with_ignore,
    load_model_bundle, save_model_bundle, sort_by_length_desc, unsort_vec,
};
pub use depparse::{
    DepparseBatchScores, DepparseConfig, DepparseGoldArc, DepparseModel, DepparsePrediction,
    DepparseProcessor, DepparseProcessorFactory, DepparseWordInput, HeadConstraintViolation,
    deprel_constraint_group, find_head_constraint_violations, resolve_head_constraint_violations,
};
pub use lemma::{EditOperation, LemmaConfig, LemmaModel, LemmaProcessor, LemmaProcessorFactory};
pub use mwt::{MwtConfig, MwtModel, MwtProcessor, MwtProcessorFactory};
pub use pos::{
    PosBatchLogits, PosConfig, PosGoldTags, PosModel, PosPrediction, PosProcessor,
    PosProcessorFactory, TagColumnLink, remap_legacy_state_dict,
};
pub use registry::{
    default_multilingual_options, default_pipeline_options, default_registry, register_models,
    register_ud_models,
};
pub use tokenize::{TokenizeProcessor, TokenizeProcessorFactory, TokenizerConfig, TokenizerModel};
