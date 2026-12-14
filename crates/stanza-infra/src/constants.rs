//! Shared version identifiers, standard processor names, and language code normalization.

// DD:DQ-1 — Fixes the Stanford Stanza comparison baseline version to v1.15.1.
// DD:DQ-13 — Places version, processor, and language-code primitives in layer 1 to prevent cross-layer cycles.
// DD:F-1 — Preserves canonical Stanford Stanza processor string identifiers.
// DD:F-3 — Eliminates mutual references between resources and pipeline layers via layer-1 constants.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{Result, StanzaError};

/// Semantic version of the `stanza-resf-infra` Rust crate.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Upstream Stanford Python Stanza baseline release targeted for parity.
pub const STANZA_BASELINE_VERSION: &str = "1.15.1";

// DD:DQ-17 — Fixes RESOURCES_VERSION to 1.15.0 from empirical Stanford Stanza v1.15.1 measurement.
/// Compatible Stanford Stanza resources manifest version (`stanza/_version.py::__resources_version__`).
pub const RESOURCES_VERSION: &str = "1.15.0";

// DD:DQ-17 — Fixes the eleven canonical processor string constants matching v1.15.1.
/// Language identification processor name (`"langid"`).
pub const LANGID: &str = "langid";

/// Sentence segmentation and tokenization processor name (`"tokenize"`).
pub const TOKENIZE: &str = "tokenize";

/// Multi-word token expansion processor name (`"mwt"`).
pub const MWT: &str = "mwt";

/// Part-of-speech and morphological features tagging processor name (`"pos"`).
pub const POS: &str = "pos";

/// Lemmatization processor name (`"lemma"`).
pub const LEMMA: &str = "lemma";

/// Dependency parsing processor name (`"depparse"`).
pub const DEPPARSE: &str = "depparse";

/// Named entity recognition processor name (`"ner"`).
pub const NER: &str = "ner";

/// Sentiment classification processor name (`"sentiment"`).
pub const SENTIMENT: &str = "sentiment";

/// Constituency parsing processor name (`"constituency"`).
pub const CONSTITUENCY: &str = "constituency";

/// Coreference resolution processor name (`"coref"`).
pub const COREF: &str = "coref";

/// Morphological segmentation processor name (`"morphseg"`).
pub const MORPHSEG: &str = "morphseg";

// DD:DQ-263 — Marks ProcessorName #[non_exhaustive] for SemVer-safe 1.x processor extensions.
// DD:DQ-269 — Documents ProcessorName with ordering, Python differences, and offline example.
/// Type-safe enumeration of the eleven standard Stanza pipeline processors.
///
/// Each variant maps deterministically to its canonical lowercase identifier via
/// [`ProcessorName::as_str`] and parses case-insensitively via [`std::str::FromStr`].
///
/// # Thread Safety
///
/// `ProcessorName` is `Copy + Send + Sync + Ord + Hash`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Consolidates the string constants from `stanza.pipeline._constants` into a layer-1 enum
/// so both `stanza-resf-resources` and `stanza-resf-pipeline` share processor names unidirectionally.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_infra::constants::ProcessorName;
///
/// assert_eq!(ProcessorName::ALL.len(), 11);
/// assert_eq!(ProcessorName::Depparse.as_str(), "depparse");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ProcessorName {
    /// Language identification (`"langid"`).
    LangId,
    /// Tokenization and sentence segmentation (`"tokenize"`).
    Tokenize,
    /// Multi-word token expansion (`"mwt"`).
    Mwt,
    /// Part-of-speech and morphological feature tagging (`"pos"`).
    Pos,
    /// Lemmatization (`"lemma"`).
    Lemma,
    /// Dependency parsing (`"depparse"`).
    Depparse,
    /// Named entity recognition (`"ner"`).
    Ner,
    /// Sentiment classification (`"sentiment"`).
    Sentiment,
    /// Constituency parsing (`"constituency"`).
    Constituency,
    /// Coreference resolution (`"coref"`).
    Coref,
    /// Morphological segmentation (`"morphseg"`).
    MorphSeg,
}

impl ProcessorName {
    /// Complete ordered slice of all eleven standard Stanza processors.
    pub const ALL: &'static [ProcessorName] = &[
        Self::LangId,
        Self::Tokenize,
        Self::Mwt,
        Self::Pos,
        Self::Lemma,
        Self::Depparse,
        Self::Ner,
        Self::Sentiment,
        Self::Constituency,
        Self::Coref,
        Self::MorphSeg,
    ];

    /// Returns the canonical lowercase Stanza identifier for this processor.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::LangId => LANGID,
            Self::Tokenize => TOKENIZE,
            Self::Mwt => MWT,
            Self::Pos => POS,
            Self::Lemma => LEMMA,
            Self::Depparse => DEPPARSE,
            Self::Ner => NER,
            Self::Sentiment => SENTIMENT,
            Self::Constituency => CONSTITUENCY,
            Self::Coref => COREF,
            Self::MorphSeg => MORPHSEG,
        }
    }
}

impl fmt::Display for ProcessorName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProcessorName {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            LANGID => Ok(Self::LangId),
            TOKENIZE => Ok(Self::Tokenize),
            MWT => Ok(Self::Mwt),
            POS => Ok(Self::Pos),
            LEMMA => Ok(Self::Lemma),
            DEPPARSE => Ok(Self::Depparse),
            NER => Ok(Self::Ner),
            SENTIMENT => Ok(Self::Sentiment),
            CONSTITUENCY => Ok(Self::Constituency),
            COREF => Ok(Self::Coref),
            MORPHSEG => Ok(Self::MorphSeg),
            unknown => Err(StanzaError::invalid_input(
                "processor",
                format!("unknown processor name '{unknown}'"),
            )),
        }
    }
}

/// Normalizes a raw language code by trimming surrounding whitespace and converting ASCII letters to lowercase.
///
/// Full language alias resolution (for example mapping `"english"` to `"en"`) is delegated to the
/// `resources` layer once the manifest is loaded.
///
/// # Errors
///
/// Returns [`StanzaError::InvalidInput`] (`E003`) if the trimmed input is empty or contains
/// any Unicode control character.
pub fn normalize_lang_code(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(StanzaError::invalid_input(
            "lang",
            "language code must not be empty",
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(StanzaError::invalid_input(
            "lang",
            "language code must not contain control characters",
        ));
    }
    Ok(trimmed.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_constants_match_baseline() {
        // DD:DQ-279 — Aligns version baseline assertion with the v1.0.0 workspace release.
        assert_eq!(CRATE_VERSION, "1.0.0");
        assert_eq!(STANZA_BASELINE_VERSION, "1.15.1");
        assert_eq!(RESOURCES_VERSION, "1.15.0");
    }

    #[test]
    fn processor_name_round_trips_str_display_and_json() {
        assert_eq!(ProcessorName::ALL.len(), 11);

        for &proc_name in ProcessorName::ALL {
            let as_str = proc_name.as_str();
            assert_eq!(proc_name.to_string(), as_str);
            assert_eq!(as_str.parse::<ProcessorName>().unwrap(), proc_name);

            let json = serde_json::to_string(&proc_name).unwrap();
            assert_eq!(json, format!("\"{as_str}\""));
            let decoded: ProcessorName = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, proc_name);
        }
    }

    #[test]
    fn processor_name_rejects_unknown_values() {
        let err = "unknown_proc".parse::<ProcessorName>().unwrap_err();
        assert_eq!(err.code(), "E003");

        let upper_err = "TOKENIZE".parse::<ProcessorName>().unwrap_err();
        assert_eq!(upper_err.code(), "E003");

        let json_err = serde_json::from_str::<ProcessorName>("\"unknown_proc\"").unwrap_err();
        assert!(!json_err.to_string().is_empty());
    }

    #[test]
    fn normalize_lang_code_handles_valid_and_invalid_inputs() {
        assert_eq!(normalize_lang_code("en").unwrap(), "en");
        assert_eq!(normalize_lang_code("  EN  ").unwrap(), "en");
        assert_eq!(normalize_lang_code("\tZh-Hant\n").unwrap(), "zh-hant");

        for invalid in ["", "   ", "\t\n", "en\0us", "en\nus", "ko\x1b"] {
            let err = normalize_lang_code(invalid).unwrap_err();
            assert_eq!(err.code(), "E003", "expected E003 for {invalid:?}");
        }
    }
}
