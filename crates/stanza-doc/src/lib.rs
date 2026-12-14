#![deny(unsafe_code)]

//! Layer-2 document data model, constituency trees, vocabularies, CoNLL-U codec,
//! and structural validator for the `stanza-resf` workspace.
//!
//! `stanza-resf-doc` depends unidirectionally on layer-1 `stanza-resf-infra` and owns all in-memory
//! Universal Dependencies document structures, Penn Treebank (PTB) constituency trees,
//! deterministic vocabularies, CoNLL-U serialization, and Level 1–2 validation. Most users
//! should depend on the top-level `stanza-resf` facade crate rather than this component directly.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`doc`] | [`Document`], [`Sentence`], [`Token`], [`Word`], [`Span`], coreference chains, and typed CoNLL-U IDs |
//! | [`conll`] | Bidirectional CoNLL-U reader and writer ([`CoNLL`]) with configurable options |
//! | [`tree`] | Constituency parse [`Tree`] representation and PTB bracket codec |
//! | [`vocab`] | Deterministic [`Vocab`], [`CharVocab`], [`CompositeVocab`], and [`MultiVocab`] |
//! | [`validate`] | Pure-Rust CoNLL-U Level 1 and Level 2 structural validator ([`validate_conllu_str`]) |
//!
//! # Quick Start
//!
//! ```rust
//! use stanza_resf_doc::{CoNLL, validate_conllu_str};
//!
//! # fn main() -> stanza_resf_infra::Result<()> {
//! let conllu = concat!(
//! "# sent_id = 1\n",
//! "# text = Dogs bark.\n",
//! "1\tDogs\tdog\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
//! "2\tbark\tbark\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No\n",
//! "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
//! );
//!
//! let doc = CoNLL::conll2doc(conllu)?;
//! assert_eq!(doc.sentences().len(), 1);
//! assert!(validate_conllu_str(conllu).is_valid());
//! # Ok(())
//! # }
//! ```

// DD:DQ-4 — Enforces #![deny(unsafe_code)] at crate root.
// DD:DQ-19 — Establishes layer-2 stanza-resf-doc depending unidirectionally on layer-1 stanza-resf-infra.
// DD:DQ-21 — Maintains Send + Sync value semantics without external concrete types in public APIs.
// DD:DQ-33 — Exposes layer-2 constituency Tree module without coupling to models, query, or training.
// DD:DQ-36 — Exposes deterministic base Vocab and standard special-symbol constants.
// DD:DQ-37 — Exposes composition-based CharVocab, CompositeVocab, VocabEntry, and MultiVocab.
// DD:DQ-39 — Exposes pure-Rust CoNLL-U Level 1/2 structural validator and diagnostic types.
// DD:DQ-268 — Formats layer-2 crate documentation with module table, facade note, and offline doctest.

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
