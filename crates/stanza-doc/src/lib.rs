#![deny(unsafe_code)]

//! Layer-2 document data model and CoNLL-U codec for Rust Stanza.
//!
//! This crate owns the core Universal Dependencies document hierarchy
//! ([`Document`], [`Sentence`], [`Token`], [`Word`], [`Span`]), typed CoNLL-U
//! identifiers ([`TokenId`], [`WordId`]), coreference structures
//! ([`CorefChain`], [`CorefMention`], [`CorefAttachment`], [`CorefWordIndex`]),
//! and the CoNLL-U bidirectional codec module ([`conll`]).

// DD:DQ-4 — Enforces #![deny(unsafe_code)] at crate root.
// DD:DQ-19 — Establishes layer-2 stanza-doc depending unidirectionally on layer-1 stanza-infra.
// DD:DQ-21 — Maintains Send + Sync value semantics without external concrete types in public APIs.

pub mod conll;
pub mod doc;

pub use conll::{CoNLL, ConllReadOptions, ConllWriteOptions};
pub use doc::{
    CorefAttachment, CorefChain, CorefMention, CorefWordIndex, Dependency, Document, DocumentDict,
    Sentence, SentenceDict, Span, SpanDict, Token, TokenDict, TokenId, Word, WordDict, WordId,
};
