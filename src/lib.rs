#![deny(unsafe_code)]
//! Top-level facade crate for the pure-Rust Stanza natural language processing library.
//!
//! Public symbols from lower-layer workspace crates are re-exported directly at the crate root
//! without introducing a separate `prelude` module, preserving the flat top-level import style
//! of Stanford Python Stanza.
//!
//! Currently exposes layer-1 foundational primitives (`StanzaError`, `Result`,
//! version and processor constants, resource path resolution, deterministic JSON/TOML helpers,
//! and subscriber-free tracing diagnostics) and the complete layer-2 surface
//! (`Document`, `Sentence`, `Token`, `Word`, `Span`, coreference types, `TokenId`, `WordId`,
//! `Dependency`, `CoNLL`, `ConllReadOptions`, `ConllWriteOptions`, `Tree`, `Vocab`,
//! `CharVocab`, `CompositeVocab`, `MultiVocab`, `VocabEntry`, and CoNLL-U Level 1/2
//! validation types and entry points). Higher-layer entry points (`Pipeline`, `download`,
//! and others) will be exposed incrementally in their respective arcs.

// DD:DQ-2 — Root crate serves as the top-level library facade in the multi-crate workspace.
// DD:DQ-4 — Enforce memory safety at the crate root via deny(unsafe_code).
// DD:DQ-5 — Re-export public symbols directly at the crate root without a prelude module.
// DD:DQ-10 — Re-export unified StanzaError and Result at the top-level crate root.
// DD:DQ-29 — Re-export layer-2 doc-1 core types and doc/conll modules at the crate root.
// DD:DQ-32 — Re-export CorefWordIndex, ConllReadOptions, and ConllWriteOptions at the crate root.
// DD:DQ-43 — Complete layer-2 root re-exports with Tree, Vocab hierarchy, validator APIs, and modules.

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
