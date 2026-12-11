#![deny(unsafe_code)]
//! Top-level facade crate for the pure-Rust Stanza natural language processing library.
//!
//! Public symbols from lower-layer workspace crates are re-exported directly at the crate root
//! without introducing a separate `prelude` module, preserving the flat top-level import style
//! of Stanford Python Stanza.
//!
//! Currently exposes layer-1 foundational primitives (`StanzaError`, `Result`,
//! version and processor constants, resource path resolution, deterministic JSON/TOML helpers,
//! and subscriber-free tracing diagnostics) and layer-2 document and CoNLL-U primitives
//! (`Document`, `Sentence`, `Token`, `Word`, `Span`, coreference types, `TokenId`, `WordId`,
//! `Dependency`, `CoNLL`, `ConllReadOptions`, and `ConllWriteOptions`). Higher-layer entry
//! points (`Tree`, `Vocab`, `Pipeline`, `download`, and others) will be exposed incrementally
//! in their respective phases and arcs.

// DD:DQ-2 — Root crate serves as the top-level library facade in the multi-crate workspace.
// DD:DQ-4 — Enforce memory safety at the crate root via deny(unsafe_code).
// DD:DQ-5 — Re-export public symbols directly at the crate root without a prelude module.
// DD:DQ-10 — Re-export unified StanzaError and Result at the top-level crate root.
// DD:DQ-29 — Re-export layer-2 doc-1 core types and doc/conll modules at the crate root.
// DD:DQ-32 — Re-export CorefWordIndex, ConllReadOptions, and ConllWriteOptions at the crate root.

pub use stanza_doc::{
    CoNLL, ConllReadOptions, ConllWriteOptions, CorefAttachment, CorefChain, CorefMention,
    CorefWordIndex, Dependency, Document, Sentence, Span, Token, TokenId, Word, WordId, conll, doc,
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
