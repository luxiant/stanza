#![deny(unsafe_code)]

//! Layer-2 document data model, constituency trees, vocabularies, CoNLL-U codec,
//! and structural validator for Rust Stanza.
//!
//! This crate owns the core Universal Dependencies document hierarchy
//! ([`Document`], [`Sentence`], [`Token`], [`Word`], [`Span`]), typed CoNLL-U
//! identifiers ([`TokenId`], [`WordId`]), coreference structures
//! ([`CorefChain`], [`CorefMention`], [`CorefAttachment`], [`CorefWordIndex`]),
//! constituency parse trees ([`Tree`]), deterministic vocabularies ([`Vocab`],
//! [`CharVocab`], [`CompositeVocab`], [`VocabEntry`], [`MultiVocab`]), the
//! bidirectional CoNLL-U codec ([`conll`]), and the pure-Rust CoNLL-U Level 1/2
//! structural validator ([`validate`]).

// DD:DQ-4 — Enforces #![deny(unsafe_code)] at crate root.
// DD:DQ-19 — Establishes layer-2 stanza-doc depending unidirectionally on layer-1 stanza-infra.
// DD:DQ-21 — Maintains Send + Sync value semantics without external concrete types in public APIs.
// DD:DQ-33 — Exposes layer-2 constituency Tree module without coupling to models, query, or training.
// DD:DQ-36 — Exposes deterministic base Vocab and standard special-symbol constants.
// DD:DQ-37 — Exposes composition-based CharVocab, CompositeVocab, VocabEntry, and MultiVocab.
// DD:DQ-39 — Exposes pure-Rust CoNLL-U Level 1/2 structural validator and diagnostic types.

pub mod conll;
pub mod doc;
pub mod tree;
pub mod validate;
pub mod vocab;

pub use conll::{CoNLL, ConllReadOptions, ConllWriteOptions};
pub use doc::{
    CorefAttachment, CorefChain, CorefMention, CorefWordIndex, Dependency, Document, DocumentDict,
    Sentence, SentenceDict, Span, SpanDict, Token, TokenDict, TokenId, Word, WordDict, WordId,
};
pub use tree::Tree;
pub use validate::{
    ValidationIssue, ValidationLevel, ValidationOptions, ValidationReport, validate_conllu_file,
    validate_conllu_file_with_options, validate_conllu_str, validate_conllu_str_with_options,
    validate_document, validate_sentence,
};
pub use vocab::{CharVocab, CompositeVocab, MultiVocab, Vocab, VocabEntry};
