//! Edit operation encoding and application matching `stanza/models/lemma/edit.py`.

// DD:DQ-141 — Implements EditOperation (none=0, identity=1, lower=2) classification and application.

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

/// Discrete lemma edit class matching `stanza/models/lemma/edit.py::EDIT_TO_ID`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditOperation {
    /// Use the neural Seq2Seq prediction (`id = 0`).
    None = 0,
    /// Copy the surface word form unchanged (`id = 1`).
    Identity = 1,
    /// Copy the lowercased surface word form (`id = 2`).
    Lower = 2,
}

impl EditOperation {
    /// Number of edit classes (`3`).
    pub const COUNT: usize = 3;

    /// Converts an upstream integer edit class ID (`0..=2`) into an [`EditOperation`].
    pub fn from_id(id: usize) -> Result<Self> {
        match id {
            0 => Ok(Self::None),
            1 => Ok(Self::Identity),
            2 => Ok(Self::Lower),
            other => Err(StanzaError::model(
                "lemma",
                format!("unrecognized edit operation ID {other} (expected 0, 1, or 2)"),
            )),
        }
    }

    /// Returns the integer class ID (`0`, `1`, or `2`).
    pub const fn as_id(self) -> usize {
        self as usize
    }

    /// Determines the edit operation transforming `word` into `lemma`.
    pub fn classify(word: &str, lemma: &str) -> Self {
        if lemma == word {
            Self::Identity
        } else if lemma == word.to_lowercase() {
            Self::Lower
        } else {
            Self::None
        }
    }

    /// Applies this edit operation to `word` and `seq2seq_pred`.
    pub fn apply(self, word: &str, seq2seq_pred: &str) -> String {
        match self {
            Self::Identity => word.to_string(),
            Self::Lower => word.to_lowercase(),
            Self::None => seq2seq_pred.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_operation_classify_and_apply_match_upstream() {
        assert_eq!(
            EditOperation::classify("Cats", "Cats"),
            EditOperation::Identity
        );
        assert_eq!(
            EditOperation::classify("Cats", "cats"),
            EditOperation::Lower
        );
        assert_eq!(EditOperation::classify("Cats", "cat"), EditOperation::None);

        assert_eq!(EditOperation::Identity.apply("Cats", "cat"), "Cats");
        assert_eq!(EditOperation::Lower.apply("Cats", "cat"), "cats");
        assert_eq!(EditOperation::None.apply("Cats", "cat"), "cat");

        assert_eq!(EditOperation::from_id(0).unwrap(), EditOperation::None);
        assert_eq!(EditOperation::from_id(1).unwrap(), EditOperation::Identity);
        assert_eq!(EditOperation::from_id(2).unwrap(), EditOperation::Lower);
        assert_eq!(EditOperation::from_id(3).unwrap_err().code(), "E406");
    }
}
