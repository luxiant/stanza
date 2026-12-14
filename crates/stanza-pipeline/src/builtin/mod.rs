//! Built-in non-neural processors included with layer-4 `stanza-resf-pipeline`.

// DD:DQ-85 — Exposes built-in non-neural PretokenizedTokenizer and IdentityLemmatizer processors.

pub mod identity_lemma;
pub mod pretokenized;

pub use identity_lemma::{IDENTITY_VARIANT, IdentityLemmatizer, IdentityLemmatizerFactory};
pub use pretokenized::{PRETOKENIZED_VARIANT, PretokenizedTokenizer, PretokenizedTokenizerFactory};
