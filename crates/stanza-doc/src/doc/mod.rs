//! Core Universal Dependencies document data model for Rust Stanza.
//!
//! Provides the single-ownership hierarchy ([`Document`] -> [`Sentence`] ->
//! [`Token`] -> [`Word`]), separate empty-node storage on [`Sentence`], typed
//! CoNLL-U identifiers ([`TokenId`], [`WordId`]), named-entity [`Span`] range
//! references, and coreference structures ([`CorefChain`], [`CorefMention`],
//! [`CorefAttachment`], [`CorefWordIndex`]).

// DD:DQ-22 — Organizes the single-ownership document hierarchy without parent back-references.
// DD:DQ-23 — Exports type-safe CoNLL-U token and word identifiers.
// DD:DQ-24 — Keeps core fields private with accessor-based APIs and lossless MISC helpers.
// DD:DQ-25 — Exports index-range Span and pure-Rust coreference types.

mod comment;
mod coref;
pub(crate) mod dict;
mod ents;
mod format;
mod id;
mod misc;
mod model;

pub use comment::split_comment;
pub use coref::{CorefAttachment, CorefChain, CorefMention, CorefWordIndex};
pub use dict::{DocumentDict, SentenceDict, SpanDict, TokenDict, WordDict};
pub use id::{TokenId, WordId};
pub use misc::{
    escape_misc_space, misc_entries, misc_get, misc_remove, misc_set, misc_to_space_after,
    misc_to_space_before, space_after_to_misc, space_before_to_misc, unescape_misc_space,
};
pub use model::{Dependency, Document, Sentence, Span, Token, Word};
