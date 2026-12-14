//! Type-safe CoNLL-U token and word identifiers.

// DD:DQ-23 — Defines validated TokenId and WordId enums with Display, FromStr, and serde round-trip.

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use stanza_resf_infra::{Result, StanzaError};

/// Identifier for a CoNLL-U token row or flat dictionary entry.
///
/// Distinguishes 1-indexed single-word tokens, multi-word token (MWT) range
/// lines (`start-end` with `1 <= start < end`), and Enhanced UD empty nodes
/// (`major.minor` with `minor >= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenId {
    /// Standard 1-indexed single-word token identifier (e.g., `1`).
    Single(u32),
    /// Multi-word token range identifier (e.g., `1-2`), satisfying `1 <= start < end`.
    Range {
        /// Inclusive 1-indexed start word ID.
        start: u32,
        /// Inclusive 1-indexed end word ID.
        end: u32,
    },
    /// Enhanced UD empty-node decimal identifier (e.g., `0.1`, `8.1`), satisfying `minor >= 1`.
    Empty {
        /// Preceding regular word ID, or `0` when appearing before the first word.
        major: u32,
        /// 1-indexed empty-node sequence number after `major`.
        minor: u32,
    },
}

impl TokenId {
    /// Constructs a validated 1-indexed [`TokenId::Single`].
    pub fn single(id: u32) -> Result<Self> {
        if id == 0 {
            return Err(StanzaError::document("token ID must be >= 1, got 0"));
        }
        Ok(Self::Single(id))
    }

    /// Constructs a validated multi-word token [`TokenId::Range`] (`1 <= start < end`).
    pub fn range(start: u32, end: u32) -> Result<Self> {
        if start == 0 || start >= end {
            return Err(StanzaError::document(format!(
                "invalid MWT range '{start}-{end}': requires 1 <= start < end"
            )));
        }
        Ok(Self::Range { start, end })
    }

    /// Constructs a validated empty-node [`TokenId::Empty`] (`minor >= 1`).
    pub fn empty(major: u32, minor: u32) -> Result<Self> {
        if minor == 0 {
            return Err(StanzaError::document(format!(
                "invalid empty-node ID '{major}.{minor}': minor must be >= 1"
            )));
        }
        Ok(Self::Empty { major, minor })
    }

    /// Returns `true` if this identifier is a single-word token ID.
    pub const fn is_single(self) -> bool {
        matches!(self, Self::Single(_))
    }

    /// Returns `true` if this identifier is a multi-word token range ID.
    pub const fn is_mwt(self) -> bool {
        matches!(self, Self::Range { .. })
    }

    /// Returns `true` if this identifier is an Enhanced UD empty-node ID.
    pub const fn is_empty_node(self) -> bool {
        matches!(self, Self::Empty { .. })
    }

    /// Returns the starting integer ID (or `major` for an empty node).
    pub const fn start_id(self) -> u32 {
        match self {
            Self::Single(id) => id,
            Self::Range { start, .. } => start,
            Self::Empty { major, .. } => major,
        }
    }

    /// Returns the ending integer ID (or `major` for an empty node).
    pub const fn end_id(self) -> u32 {
        match self {
            Self::Single(id) => id,
            Self::Range { end, .. } => end,
            Self::Empty { major, .. } => major,
        }
    }

    /// Converts a non-range token ID into the corresponding [`WordId`].
    pub const fn as_word_id(self) -> Option<WordId> {
        match self {
            Self::Single(id) => Some(WordId::Single(id)),
            Self::Empty { major, minor } => Some(WordId::Empty { major, minor }),
            Self::Range { .. } => None,
        }
    }

    const fn sort_key(self) -> (u32, u8, u32) {
        // CoNLL-U canonical line order: 0.1 < 1-2 < 1 < 1.1 < 2.
        match self {
            Self::Range { start, end } => (start, 0, end),
            Self::Single(id) => (id, 1, 0),
            Self::Empty { major, minor } => (major, 2, minor),
        }
    }
}

impl Ord for TokenId {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for TokenId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single(id) => write!(f, "{id}"),
            Self::Range { start, end } => write!(f, "{start}-{end}"),
            Self::Empty { major, minor } => write!(f, "{major}.{minor}"),
        }
    }
}

impl FromStr for TokenId {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(StanzaError::document("token ID must not be empty"));
        }

        if let Some((left, right)) = trimmed.split_once('-') {
            let start = parse_strict_u32(left, trimmed, "token ID")?;
            let end = parse_strict_u32(right, trimmed, "token ID")?;
            return Self::range(start, end);
        }

        if let Some((left, right)) = trimmed.split_once('.') {
            let major = parse_strict_u32(left, trimmed, "token ID")?;
            let minor = parse_strict_u32(right, trimmed, "token ID")?;
            return Self::empty(major, minor);
        }

        let id = parse_strict_u32(trimmed, trimmed, "token ID")?;
        Self::single(id)
    }
}

impl Serialize for TokenId {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for TokenId {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct TokenIdVisitor;

        impl de::Visitor<'_> for TokenIdVisitor {
            type Value = TokenId;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a CoNLL-U token ID string ('1', '1-2', '1.1') or positive int")
            }

            fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                let id = u32::try_from(value)
                    .map_err(|_| E::custom(format!("token ID out of u32 range: {value}")))?;
                TokenId::single(id).map_err(E::custom)
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                value.parse::<TokenId>().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(TokenIdVisitor)
    }
}

/// Identifier for a syntactic word or Enhanced UD empty node within a sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WordId {
    /// Standard 1-indexed syntactic word identifier (e.g., `1`).
    Single(u32),
    /// Enhanced UD empty-node decimal identifier (e.g., `0.1`, `8.1`), satisfying `minor >= 1`.
    Empty {
        /// Preceding regular word ID, or `0` when appearing before the first word.
        major: u32,
        /// 1-indexed empty-node sequence number after `major`.
        minor: u32,
    },
}

impl WordId {
    /// Constructs a validated 1-indexed [`WordId::Single`].
    pub fn single(id: u32) -> Result<Self> {
        if id == 0 {
            return Err(StanzaError::document("word ID must be >= 1, got 0"));
        }
        Ok(Self::Single(id))
    }

    /// Constructs a validated empty-node [`WordId::Empty`] (`minor >= 1`).
    pub fn empty(major: u32, minor: u32) -> Result<Self> {
        if minor == 0 {
            return Err(StanzaError::document(format!(
                "invalid empty-node word ID '{major}.{minor}': minor must be >= 1"
            )));
        }
        Ok(Self::Empty { major, minor })
    }

    /// Returns `true` if this identifier represents a regular 1-indexed word.
    pub const fn is_single(self) -> bool {
        matches!(self, Self::Single(_))
    }

    /// Returns `true` if this identifier represents an Enhanced UD empty node.
    pub const fn is_empty_node(self) -> bool {
        matches!(self, Self::Empty { .. })
    }

    /// Returns the integer ID if this is a [`WordId::Single`].
    pub const fn as_single(self) -> Option<u32> {
        match self {
            Self::Single(id) => Some(id),
            Self::Empty { .. } => None,
        }
    }

    /// Returns the major numeric component (`id` for regular words, `major` for empty nodes).
    pub const fn major(self) -> u32 {
        match self {
            Self::Single(id) => id,
            Self::Empty { major, .. } => major,
        }
    }

    /// Returns the minor numeric component (`None` for regular words, `Some(minor)` for empty nodes).
    pub const fn minor(self) -> Option<u32> {
        match self {
            Self::Single(_) => None,
            Self::Empty { minor, .. } => Some(minor),
        }
    }

    /// Converts this word identifier into the corresponding [`TokenId`].
    pub const fn to_token_id(self) -> TokenId {
        match self {
            Self::Single(id) => TokenId::Single(id),
            Self::Empty { major, minor } => TokenId::Empty { major, minor },
        }
    }

    const fn sort_key(self) -> (u32, u32) {
        // Matches upstream Sentence.all_words order: 0.1 < 1 < 1.1 < 1.2 < 2.
        match self {
            Self::Single(id) => (id, 0),
            Self::Empty { major, minor } => (major, minor),
        }
    }
}

impl Ord for WordId {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for WordId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for WordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single(id) => write!(f, "{id}"),
            Self::Empty { major, minor } => write!(f, "{major}.{minor}"),
        }
    }
}

impl FromStr for WordId {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(StanzaError::document("word ID must not be empty"));
        }

        if let Some((left, right)) = trimmed.split_once('.') {
            let major = parse_strict_u32(left, trimmed, "word ID")?;
            let minor = parse_strict_u32(right, trimmed, "word ID")?;
            return Self::empty(major, minor);
        }

        let id = parse_strict_u32(trimmed, trimmed, "word ID")?;
        Self::single(id)
    }
}

impl Serialize for WordId {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for WordId {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct WordIdVisitor;

        impl de::Visitor<'_> for WordIdVisitor {
            type Value = WordId;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a CoNLL-U word ID string ('1', '1.1') or positive int")
            }

            fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                let id = u32::try_from(value)
                    .map_err(|_| E::custom(format!("word ID out of u32 range: {value}")))?;
                WordId::single(id).map_err(E::custom)
            }

            fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                value.parse::<WordId>().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(WordIdVisitor)
    }
}

fn parse_strict_u32(part: &str, whole: &str, label: &str) -> Result<u32> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(StanzaError::document(format!("invalid {label} '{whole}'")));
    }
    part.parse::<u32>()
        .map_err(|_| StanzaError::document(format!("invalid {label} '{whole}'")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_id_validation_display_parse_and_ordering() {
        let single = TokenId::single(1).unwrap();
        let range = TokenId::range(1, 2).unwrap();
        let zero_empty = TokenId::empty(0, 1).unwrap();
        let mid_empty = TokenId::empty(1, 1).unwrap();
        let next = TokenId::single(2).unwrap();

        assert_eq!(single.to_string(), "1");
        assert_eq!(range.to_string(), "1-2");
        assert_eq!(zero_empty.to_string(), "0.1");
        assert_eq!(mid_empty.to_string(), "1.1");

        assert_eq!("1".parse::<TokenId>().unwrap(), single);
        assert_eq!("1-2".parse::<TokenId>().unwrap(), range);
        assert_eq!("0.1".parse::<TokenId>().unwrap(), zero_empty);
        assert_eq!("1.1".parse::<TokenId>().unwrap(), mid_empty);

        let mut ordered = vec![next, mid_empty, single, range, zero_empty];
        ordered.sort();
        assert_eq!(ordered, vec![zero_empty, range, single, mid_empty, next]);

        assert!(TokenId::single(0).is_err());
        assert!(TokenId::range(0, 2).is_err());
        assert!(TokenId::range(2, 2).is_err());
        assert!(TokenId::range(3, 2).is_err());
        assert!(TokenId::empty(1, 0).is_err());
        assert!("0".parse::<TokenId>().is_err());
        assert!("1-1".parse::<TokenId>().is_err());
        assert!("1.0".parse::<TokenId>().is_err());
        assert!("1-2-3".parse::<TokenId>().is_err());
        assert!("abc".parse::<TokenId>().is_err());
    }

    #[test]
    fn word_id_validation_ordering_and_serde_roundtrip() {
        let w0 = WordId::empty(0, 1).unwrap();
        let w1 = WordId::single(1).unwrap();
        let w1_1 = WordId::empty(1, 1).unwrap();
        let w1_2 = WordId::empty(1, 2).unwrap();
        let w2 = WordId::single(2).unwrap();

        let mut words = vec![w2, w1_2, w1, w1_1, w0];
        words.sort();
        assert_eq!(words, vec![w0, w1, w1_1, w1_2, w2]);

        let encoded = stanza_resf_infra::serde::to_json_string_pretty(&words).unwrap();
        let decoded: Vec<WordId> = stanza_resf_infra::serde::from_json_str(&encoded).unwrap();
        assert_eq!(decoded, words);

        let from_int: WordId = stanza_resf_infra::serde::from_json_str("5").unwrap();
        assert_eq!(from_int, WordId::single(5).unwrap());

        assert!(WordId::single(0).is_err());
        assert!(WordId::empty(0, 0).is_err());
        assert!("1-2".parse::<WordId>().is_err());
    }
}
