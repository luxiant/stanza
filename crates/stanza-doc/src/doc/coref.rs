//! Pure-Rust coreference chain, mention, and word-attachment structures.

// DD:DQ-21 — Implements Send + Sync value semantics for all coreference types.
// DD:DQ-25 — Models CorefChain, CorefMention, and CorefAttachment without shared Rc back-pointers.
// DD:DQ-32 — Defines CorefWordIndex for zero-anaphora nodes and omits false boolean flags in CorefAttachment JSON.

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

/// Word position inside a sentence for a [`CorefMention`].
///
/// Mirrors Stanza v1.15.1 coreference indexing: regular words use 0-based
/// sentence word indices, while zero-anaphora empty nodes use `(word_pos,
/// empty_index)` where `word_pos` is 0-based and `empty_index` is 1-based.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CorefWordIndex {
    /// 0-indexed regular word offset within the sentence.
    Word(usize),
    /// Zero-anaphora empty-node coordinate (`word_pos` 0-based, `empty_index` 1-based).
    Empty {
        /// 0-based preceding word position in the sentence.
        word_pos: usize,
        /// 1-based empty-node index within the sentence's empty words.
        empty_index: usize,
    },
}

impl CorefWordIndex {
    /// Constructs a validated zero-anaphora [`CorefWordIndex::Empty`] (`empty_index >= 1`).
    pub fn empty(word_pos: usize, empty_index: usize) -> Result<Self> {
        if empty_index == 0 {
            return Err(StanzaError::document(
                "coreference empty_index must be >= 1, got 0",
            ));
        }
        Ok(Self::Empty {
            word_pos,
            empty_index,
        })
    }

    /// Returns `true` if this index targets a zero-anaphora empty node.
    pub const fn is_empty_node(self) -> bool {
        matches!(self, Self::Empty { .. })
    }
}

/// A single coreference mention span within one sentence.
///
/// Regular mentions cover the half-open 0-indexed word slice
/// `[start_word, end_word)` within `sentence`. Zero-anaphora mentions set both
/// `start_word` and `end_word` to the same [`CorefWordIndex::Empty`] value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorefMention {
    sentence: usize,
    start_word: CorefWordIndex,
    end_word: CorefWordIndex,
}

impl CorefMention {
    /// Constructs a validated [`CorefMention`].
    pub fn new(
        sentence: usize,
        start_word: CorefWordIndex,
        end_word: CorefWordIndex,
    ) -> Result<Self> {
        match (start_word, end_word) {
            (CorefWordIndex::Word(start), CorefWordIndex::Word(end)) => {
                if start >= end {
                    return Err(StanzaError::document(format!(
                        "coreference mention requires start_word < end_word, got {start}..{end}"
                    )));
                }
            }
            (
                CorefWordIndex::Empty {
                    word_pos: s_pos,
                    empty_index: s_idx,
                },
                CorefWordIndex::Empty {
                    word_pos: e_pos,
                    empty_index: e_idx,
                },
            ) => {
                if s_idx == 0 || e_idx == 0 {
                    return Err(StanzaError::document(
                        "coreference empty_index must be >= 1",
                    ));
                }
                if s_pos != e_pos || s_idx != e_idx {
                    return Err(StanzaError::document(
                        "zero-anaphora CorefMention must have identical start_word and end_word",
                    ));
                }
            }
            _ => {
                return Err(StanzaError::document(
                    "CorefMention cannot mix regular word index and zero-anaphora empty index",
                ));
            }
        }
        Ok(Self {
            sentence,
            start_word,
            end_word,
        })
    }

    /// Convenience constructor for a regular 0-indexed word span `[start_word, end_word)`.
    pub fn from_word_span(sentence: usize, start_word: usize, end_word: usize) -> Result<Self> {
        Self::new(
            sentence,
            CorefWordIndex::Word(start_word),
            CorefWordIndex::Word(end_word),
        )
    }

    /// Convenience constructor for a zero-anaphora mention.
    pub fn zero_anaphora(sentence: usize, word_pos: usize, empty_index: usize) -> Result<Self> {
        let coord = CorefWordIndex::empty(word_pos, empty_index)?;
        Self::new(sentence, coord, coord)
    }

    /// Returns the 0-based sentence index within the document.
    pub const fn sentence(&self) -> usize {
        self.sentence
    }

    /// Returns the 0-based start word coordinate.
    pub const fn start_word(&self) -> CorefWordIndex {
        self.start_word
    }

    /// Returns the 0-based exclusive end word coordinate (or empty coordinate).
    pub const fn end_word(&self) -> CorefWordIndex {
        self.end_word
    }

    /// Returns `true` if this mention targets a zero-anaphora empty node.
    pub const fn is_zero_anaphora(&self) -> bool {
        self.start_word.is_empty_node()
    }
}

/// A coreference cluster grouping all [`CorefMention`]s referring to the same entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorefChain {
    index: usize,
    mentions: Vec<CorefMention>,
    representative_text: String,
    representative_index: Option<usize>,
}

impl CorefChain {
    /// Constructs a validated [`CorefChain`].
    pub fn new(
        index: usize,
        mentions: Vec<CorefMention>,
        representative_text: impl Into<String>,
        representative_index: Option<usize>,
    ) -> Result<Self> {
        if let Some(rep_idx) = representative_index
            && rep_idx >= mentions.len()
        {
            return Err(StanzaError::document(format!(
                "representative_index {rep_idx} out of bounds for chain with {} mentions",
                mentions.len()
            )));
        }
        Ok(Self {
            index,
            mentions,
            representative_text: representative_text.into(),
            representative_index,
        })
    }

    /// Returns the 0-based chain index within `Document::coref`.
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Returns the slice of mentions in this chain.
    pub fn mentions(&self) -> &[CorefMention] {
        &self.mentions
    }

    /// Returns a mutable reference to the mentions vector.
    pub fn mentions_mut(&mut self) -> &mut Vec<CorefMention> {
        &mut self.mentions
    }

    /// Returns the representative surface text for this chain.
    pub fn representative_text(&self) -> &str {
        &self.representative_text
    }

    /// Returns the 0-based index of the representative mention, if present.
    pub const fn representative_index(&self) -> Option<usize> {
        self.representative_index
    }

    /// Returns the representative mention, if `representative_index` is set.
    pub fn representative_mention(&self) -> Option<&CorefMention> {
        self.representative_index
            .and_then(|idx| self.mentions.get(idx))
    }
}

/// Value-owned coreference attachment stored on a [`super::Word`].
///
/// Serializes `chain_index` under the `"index"` JSON key and omits `false`
/// boolean flags to match Python Stanza's `CorefAttachment.to_json()` format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorefAttachment {
    #[serde(rename = "index")]
    chain_index: usize,
    representative_text: String,
    #[serde(default, skip_serializing_if = "is_false")]
    is_start: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    is_end: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    is_representative: bool,
}

impl CorefAttachment {
    /// Constructs a new [`CorefAttachment`].
    pub fn new(
        chain_index: usize,
        representative_text: impl Into<String>,
        is_start: bool,
        is_end: bool,
        is_representative: bool,
    ) -> Self {
        Self {
            chain_index,
            representative_text: representative_text.into(),
            is_start,
            is_end,
            is_representative,
        }
    }

    /// Returns the 0-based index of the [`CorefChain`] this attachment refers to.
    pub const fn chain_index(&self) -> usize {
        self.chain_index
    }

    /// Returns the representative text copied from the associated [`CorefChain`].
    pub fn representative_text(&self) -> &str {
        &self.representative_text
    }

    /// Returns `true` if the word starts its mention span.
    pub const fn is_start(&self) -> bool {
        self.is_start
    }

    /// Returns `true` if the word ends its mention span.
    pub const fn is_end(&self) -> bool {
        self.is_end
    }

    /// Returns `true` if this mention is the representative mention of its chain.
    pub const fn is_representative(&self) -> bool {
        self.is_representative
    }
}

const fn is_false(value: &bool) -> bool {
    !*value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coref_attachment_json_omits_false_flags_and_roundtrips() {
        let attachment = CorefAttachment::new(0, "Barack Obama", true, false, true);
        let json = stanza_resf_infra::serde::to_json_string_pretty(&attachment).unwrap();
        assert!(json.contains("\"index\": 0"));
        assert!(json.contains("\"representative_text\": \"Barack Obama\""));
        assert!(json.contains("\"is_start\": true"));
        assert!(json.contains("\"is_representative\": true"));
        assert!(!json.contains("is_end"));

        let decoded: CorefAttachment = stanza_resf_infra::serde::from_json_str(&json).unwrap();
        assert_eq!(decoded, attachment);
    }

    #[test]
    fn coref_mention_and_chain_validation() {
        let m1 = CorefMention::from_word_span(0, 0, 2).unwrap();
        let m2 = CorefMention::zero_anaphora(1, 0, 1).unwrap();
        assert!(!m1.is_zero_anaphora());
        assert!(m2.is_zero_anaphora());

        let chain = CorefChain::new(0, vec![m1, m2], "Barack Obama", Some(0)).unwrap();
        assert_eq!(chain.representative_mention().unwrap().sentence(), 0);

        assert!(CorefMention::from_word_span(0, 2, 2).is_err());
        assert!(CorefMention::zero_anaphora(0, 0, 0).is_err());
        assert!(CorefChain::new(0, Vec::new(), "_", Some(0)).is_err());
    }
}
