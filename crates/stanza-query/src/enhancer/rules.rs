//! Language-specific rules and lexicalization normalization for the pure-Rust UD Enhancer.

// DD:DQ-193 — Isolates language-specific Enhanced UD rules behind EnhancerLanguageRules with strict-mode E501 validation and Level-2 lexical normalization.
// DD:DQ-197 — Provides universal/en/zh built-in profiles, dual-path CoreNLP toggles, strict_language handling, and validate.rs-aligned Unicode lexical normalization.

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

const ENHANCER_ENGINE: &str = "ud_enhancer";

/// CoreNLP `EnglishPatterns.RELATIVIZING_WORD_REGEX` for English relative clauses.
pub const ENGLISH_RELATIVIZING_WORD_REGEX: &str = "(?i:that|what|which|who|whom|whose)";

/// Built-in language profile and configurable transformation toggles for [`super::UdEnhancer`].
///
/// Supports three built-in profiles matching CoreNLP's dual enhancement paths:
/// - `"universal"`: universal UD v2 `UniversalEnhancer` semantics (`obl:relobj`,
///   `nsubj:relsubj`, `nsubj:pass:relsubj`, lemma-based lexicalization, unconditional `xcomp`
///   subject propagation, and `orphan` gapping empty-node creation).
/// - `"en"` / `"english"`: CoreNLP `UniversalEnglishGrammaticalStructure` parity
///   (`ENGLISH_RELATIVIZING_WORD_REGEX`, passive `obl:agent`, preserved `obj`/`nsubj` in relative
///   clauses, surface-word lexicalization with English multi-word conjunctions, `VB*`/`JJ*`
///   `treatCC` filter, `aux`/`mark`-gated `xcomp` subject propagation, and gapping disabled).
/// - `"zh"` / `"zh-hans"` / `"chinese"`: universal UD v2 without relative pronouns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EnhancerLanguageRules {
    language: String,
    collapse_rel_subtypes: bool,
    passive_by_agent: bool,
    lexicalize_use_lemma: bool,
    xcomp_require_aux_or_mark: bool,
    enable_gapping: bool,
    relative_pronouns_pattern: Option<String>,
    treat_cc_verb_adj_only: bool,
    use_prontype_rel_fallback: bool,
    english_multiword_cc: bool,
}

impl Default for EnhancerLanguageRules {
    fn default() -> Self {
        Self::universal()
    }
}

impl EnhancerLanguageRules {
    /// Returns the built-in `"universal"` UD v2 enhancement profile (`UniversalEnhancer`).
    pub fn universal() -> Self {
        Self {
            language: "universal".to_string(),
            collapse_rel_subtypes: true,
            passive_by_agent: false,
            lexicalize_use_lemma: true,
            xcomp_require_aux_or_mark: false,
            enable_gapping: true,
            relative_pronouns_pattern: None,
            treat_cc_verb_adj_only: false,
            use_prontype_rel_fallback: true,
            english_multiword_cc: false,
        }
    }

    /// Returns the built-in `"en"` English profile (`UniversalEnglishGrammaticalStructure`).
    pub fn english() -> Self {
        Self {
            language: "en".to_string(),
            collapse_rel_subtypes: false,
            passive_by_agent: true,
            lexicalize_use_lemma: false,
            xcomp_require_aux_or_mark: true,
            enable_gapping: false,
            relative_pronouns_pattern: Some(ENGLISH_RELATIVIZING_WORD_REGEX.to_string()),
            treat_cc_verb_adj_only: true,
            use_prontype_rel_fallback: false,
            english_multiword_cc: true,
        }
    }

    /// Returns the built-in `"zh"` Chinese profile (universal UD v2 without relative pronouns).
    pub fn chinese() -> Self {
        Self {
            language: "zh".to_string(),
            collapse_rel_subtypes: true,
            passive_by_agent: false,
            lexicalize_use_lemma: true,
            xcomp_require_aux_or_mark: false,
            enable_gapping: true,
            relative_pronouns_pattern: None,
            treat_cc_verb_adj_only: false,
            use_prontype_rel_fallback: false,
            english_multiword_cc: false,
        }
    }

    /// Starts a custom rule profile initialized from the `"universal"` defaults.
    pub fn custom(language: impl Into<String>) -> Self {
        let mut rules = Self::universal();
        rules.language = language.into();
        rules
    }

    /// Resolves a built-in profile by language code or name.
    ///
    /// Supported identifiers (case-insensitive, trimmed):
    /// - `"universal"`, `"ud"`, `""` -> [`Self::universal`]
    /// - `"en"`, `"english"` -> [`Self::english`]
    /// - `"zh"`, `"zh-hans"`, `"chinese"` -> [`Self::chinese`]
    ///
    /// When `strict` is `false`, unrecognized languages fall back to [`Self::universal`].
    /// When `strict` is `true`, unrecognized languages fail with [`StanzaError::QueryParse`] (`E501`).
    pub fn for_language(language: &str, strict: bool) -> Result<Self> {
        let normalized = language.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "" | "universal" | "ud" => Ok(Self::universal()),
            "en" | "english" => Ok(Self::english()),
            "zh" | "zh-hans" | "chinese" => Ok(Self::chinese()),
            _ if !strict => Ok(Self::universal()),
            _ => Err(StanzaError::query_parse(
                ENHANCER_ENGINE,
                Some(1),
                format!(
                    "unsupported UD Enhancer language '{language}' in strict mode (built-in profiles: universal, en/english, zh/zh-hans/chinese)"
                ),
            )),
        }
    }

    /// Returns the canonical profile language identifier.
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Returns whether collapsed relative-clause relations use universal UD v2 subtypes
    /// (`obl:relobj`, `nsubj:relsubj`, `nsubj:pass:relsubj`) instead of preserving bare
    /// `obj`/`nsubj`/`nsubj:pass`.
    pub const fn collapse_rel_subtypes(&self) -> bool {
        self.collapse_rel_subtypes
    }

    /// Sets [`Self::collapse_rel_subtypes`].
    pub const fn with_collapse_rel_subtypes(mut self, enabled: bool) -> Self {
        self.collapse_rel_subtypes = enabled;
        self
    }

    /// Returns whether passive `obl` + `case(by)` under `aux:pass` is rewritten to `obl:agent`.
    pub const fn passive_by_agent(&self) -> bool {
        self.passive_by_agent
    }

    /// Sets [`Self::passive_by_agent`].
    pub const fn with_passive_by_agent(mut self, enabled: bool) -> Self {
        self.passive_by_agent = enabled;
        self
    }

    /// Returns whether `case`/`mark`/`cc` lexicalization prefers word `lemma` (true, universal UD)
    /// over surface `text` (false, English CoreNLP).
    pub const fn lexicalize_use_lemma(&self) -> bool {
        self.lexicalize_use_lemma
    }

    /// Sets [`Self::lexicalize_use_lemma`].
    pub const fn with_lexicalize_use_lemma(mut self, use_lemma: bool) -> Self {
        self.lexicalize_use_lemma = use_lemma;
        self
    }

    /// Returns whether `xcomp` subject propagation requires an `aux` or `mark` dependent on the
    /// controlled predicate (English `UniversalEnglishGrammaticalStructure` rule).
    pub const fn xcomp_require_aux_or_mark(&self) -> bool {
        self.xcomp_require_aux_or_mark
    }

    /// Sets [`Self::xcomp_require_aux_or_mark`].
    pub const fn with_xcomp_require_aux_or_mark(mut self, require: bool) -> Self {
        self.xcomp_require_aux_or_mark = require;
        self
    }

    /// Returns whether `orphan` gapping recovery and `Empty Node` creation are enabled.
    pub const fn enable_gapping(&self) -> bool {
        self.enable_gapping
    }

    /// Sets [`Self::enable_gapping`].
    pub const fn with_enable_gapping(mut self, enabled: bool) -> Self {
        self.enable_gapping = enabled;
        self
    }

    /// Returns the optional regular expression pattern identifying relative pronouns.
    pub fn relative_pronouns_pattern(&self) -> Option<&str> {
        self.relative_pronouns_pattern.as_deref()
    }

    /// Sets the relative pronouns regex pattern. Passing `None` also disables the universal
    /// `PronType=Rel` fallback so relative-clause `ref` insertion is strictly suppressed.
    pub fn with_relative_pronouns_pattern(mut self, pattern: Option<String>) -> Self {
        if pattern.is_none() {
            self.use_prontype_rel_fallback = false;
        }
        self.relative_pronouns_pattern = pattern;
        self
    }

    /// Returns whether `conj` subject propagation restricts targets to `VB*`/`JJ*` predicates
    /// (CoreNLP `UniversalEnglishGrammaticalStructure.treatCC`).
    pub const fn treat_cc_verb_adj_only(&self) -> bool {
        self.treat_cc_verb_adj_only
    }

    /// Sets [`Self::treat_cc_verb_adj_only`].
    pub const fn with_treat_cc_verb_adj_only(mut self, restricted: bool) -> Self {
        self.treat_cc_verb_adj_only = restricted;
        self
    }

    /// Returns whether `PronType=Rel` in `FEATS` is used when `relative_pronouns_pattern` is `None`.
    pub const fn use_prontype_rel_fallback(&self) -> bool {
        self.use_prontype_rel_fallback
    }

    /// Sets [`Self::use_prontype_rel_fallback`].
    pub const fn with_use_prontype_rel_fallback(mut self, enabled: bool) -> Self {
        self.use_prontype_rel_fallback = enabled;
        self
    }

    /// Returns whether English multi-word coordinating conjunction collapsing (`negcc`, `and`)
    /// is enabled during `conj` lexicalization.
    pub const fn english_multiword_cc(&self) -> bool {
        self.english_multiword_cc
    }

    /// Sets [`Self::english_multiword_cc`].
    pub const fn with_english_multiword_cc(mut self, enabled: bool) -> Self {
        self.english_multiword_cc = enabled;
        self
    }
}

/// Checks whether `part` satisfies frozen layer-2 `validate.rs::is_valid_edeprel_lexical_part`.
pub(crate) fn is_valid_edeprel_lexical_part(part: &str) -> bool {
    if part.is_empty() || part.starts_with('_') || part.ends_with('_') || part.contains("__") {
        return false;
    }
    part.chars().all(is_valid_lexical_char)
}

fn is_valid_lexical_char(c: char) -> bool {
    c == '_'
        || c.is_lowercase()
        || (c.is_alphabetic() && !c.is_uppercase())
        || (!c.is_alphanumeric()
            && !c.is_whitespace()
            && !c.is_ascii_punctuation()
            && !c.is_control())
}

/// Normalizes a sequence of lexical marker tokens into a CoNLL-U Level 2 compliant
/// enhanced-dependency lexical subtype (e.g., `["because", "of"]` -> `Some("because_of")`,
/// `["和"]` -> `Some("和")`, `["123"]` -> `None`).
pub(crate) fn normalize_lexical_parts<'a>(
    parts: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    let mut out = String::new();
    let mut last_was_sep = true;

    for part in parts {
        let lowered = part.to_lowercase();
        let mut piece = String::new();
        let mut piece_last_sep = true;

        for ch in lowered.chars() {
            if ch == '_' || ch.is_whitespace() || ch == '-' || ch == '/' {
                if !piece_last_sep {
                    piece.push('_');
                    piece_last_sep = true;
                }
            } else if ch.is_ascii_digit() || ch.is_ascii_punctuation() || ch.is_control() {
                // Skip digits, ASCII punctuation, and control characters rejected by UD Level 2.
            } else if is_valid_lexical_char(ch) {
                piece.push(ch);
                piece_last_sep = false;
            }
        }

        let trimmed = piece.trim_matches('_');
        if trimmed.is_empty() {
            continue;
        }
        if !last_was_sep && !out.is_empty() {
            out.push('_');
        }
        out.push_str(trimmed);
        last_was_sep = false;
    }

    let final_trimmed = out.trim_matches('_');
    if final_trimmed.is_empty() || !is_valid_edeprel_lexical_part(final_trimmed) {
        None
    } else {
        Some(final_trimmed.to_string())
    }
}
