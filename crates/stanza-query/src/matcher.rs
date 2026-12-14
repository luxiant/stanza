//! Shared linear-time string and regular-expression matcher isolating the `regex` crate.
//!
//! All query engines (`tokensregex`, `semgrex`, `ssurgeon`, and future layer-7 modules)
//! evaluate string literals and compiled regular expressions through [`StringMatcher`],
//! preventing third-party regex types and errors from leaking across the public API.

// DD:DQ-172 — Isolates regex::Regex and regex::Error behind StringMatcher and rejects PCRE/Java extensions with E501.
// DD:DQ-173 — Provides immutable Send + Sync string matching predicates shared by all layer-7 query engines.
// DD:DQ-185 — Enforces minimal-feature regex v1.13.2 isolation and CoreNLP full-string match default (\A(?:...)\z).

use std::sync::Arc;

use regex::RegexBuilder;
use stanza_resf_infra::{Result, StanzaError};

/// Compilation options controlling how a regular expression is compiled by [`StringMatcher`].
///
/// Matches CoreNLP's default semantics where token and node attribute regexes perform a
/// full-string match (`full_match = true`) unless explicitly configured for substring search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RegexFlags {
    case_insensitive: bool,
    multiline: bool,
    dot_matches_new_line: bool,
    full_match: bool,
}

impl Default for RegexFlags {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexFlags {
    /// Creates default flags: case-sensitive, single-line, and full-string matching enabled.
    pub const fn new() -> Self {
        Self {
            case_insensitive: false,
            multiline: false,
            dot_matches_new_line: false,
            full_match: true,
        }
    }

    /// Sets Unicode-aware case-insensitive matching.
    pub const fn with_case_insensitive(mut self, enabled: bool) -> Self {
        self.case_insensitive = enabled;
        self
    }

    /// Sets multi-line mode (`^` and `$` match line boundaries inside the pattern).
    pub const fn with_multiline(mut self, enabled: bool) -> Self {
        self.multiline = enabled;
        self
    }

    /// Sets whether `.` matches newline characters.
    pub const fn with_dot_matches_new_line(mut self, enabled: bool) -> Self {
        self.dot_matches_new_line = enabled;
        self
    }

    /// Sets whether the regular expression must match the entire input string (`true`,
    /// CoreNLP default) or any substring (`false`).
    pub const fn with_full_match(mut self, enabled: bool) -> Self {
        self.full_match = enabled;
        self
    }

    /// Returns whether case-insensitive matching is enabled.
    pub const fn is_case_insensitive(self) -> bool {
        self.case_insensitive
    }

    /// Returns whether multi-line mode is enabled.
    pub const fn is_multiline(self) -> bool {
        self.multiline
    }

    /// Returns whether `.` matches newlines.
    pub const fn dot_matches_new_line(self) -> bool {
        self.dot_matches_new_line
    }

    /// Returns whether the matcher requires a full-string match.
    pub const fn is_full_match(self) -> bool {
        self.full_match
    }
}

/// Immutable, thread-safe string predicate supporting literals, linear-time regexes,
/// negation, conjunction, and disjunction.
#[derive(Debug, Clone)]
pub struct StringMatcher {
    kind: MatcherKind,
}

#[derive(Debug, Clone)]
enum MatcherKind {
    Any,
    Literal {
        value: String,
    },
    LiteralCaseInsensitive {
        lowered: String,
    },
    Regex {
        source: String,
        compiled: Arc<regex::Regex>,
        flags: RegexFlags,
    },
    Not(Box<StringMatcher>),
    All(Vec<StringMatcher>),
    AnyOf(Vec<StringMatcher>),
}

impl StringMatcher {
    /// Creates a matcher that matches any string value.
    pub fn any() -> Self {
        Self {
            kind: MatcherKind::Any,
        }
    }

    /// Creates an exact case-sensitive string literal matcher.
    pub fn literal(value: impl Into<String>) -> Self {
        Self {
            kind: MatcherKind::Literal {
                value: value.into(),
            },
        }
    }

    /// Creates a Unicode case-insensitive string literal matcher.
    pub fn literal_case_insensitive(value: impl AsRef<str>) -> Self {
        Self {
            kind: MatcherKind::LiteralCaseInsensitive {
                lowered: value.as_ref().to_lowercase(),
            },
        }
    }

    /// Compiles a linear-time regular expression using the supplied flags.
    ///
    /// Rejects invalid syntax and unsupported PCRE/Java constructs such as lookaround
    /// assertions and backreferences with [`StanzaError::QueryParse`] (`E501`).
    pub fn regex(
        engine: &str,
        pattern: &str,
        flags: RegexFlags,
        position: Option<usize>,
    ) -> Result<Self> {
        let effective = if flags.full_match {
            format!(r"\A(?:{pattern})\z")
        } else {
            pattern.to_string()
        };

        let mut builder = RegexBuilder::new(&effective);
        builder
            .case_insensitive(flags.case_insensitive)
            .multi_line(flags.multiline)
            .dot_matches_new_line(flags.dot_matches_new_line);

        let compiled = builder
            .build()
            .map_err(|err| translate_regex_error(engine, pattern, position, &err))?;

        Ok(Self {
            kind: MatcherKind::Regex {
                source: pattern.to_string(),
                compiled: Arc::new(compiled),
                flags,
            },
        })
    }

    /// Wraps an existing matcher with logical negation.
    pub fn negated(inner: Self) -> Self {
        Self {
            kind: MatcherKind::Not(Box::new(inner)),
        }
    }

    /// Combines matchers with logical conjunction (all must match).
    pub fn all(matchers: Vec<Self>) -> Self {
        Self {
            kind: MatcherKind::All(matchers),
        }
    }

    /// Combines matchers with logical disjunction (at least one must match).
    pub fn any_of(matchers: Vec<Self>) -> Self {
        Self {
            kind: MatcherKind::AnyOf(matchers),
        }
    }

    /// Returns `true` if `text` satisfies this matcher.
    pub fn is_match(&self, text: &str) -> bool {
        match &self.kind {
            MatcherKind::Any => true,
            MatcherKind::Literal { value } => text == value,
            MatcherKind::LiteralCaseInsensitive { lowered } => text.to_lowercase() == *lowered,
            MatcherKind::Regex { compiled, .. } => compiled.is_match(text),
            MatcherKind::Not(inner) => !inner.is_match(text),
            MatcherKind::All(items) => items.iter().all(|m| m.is_match(text)),
            MatcherKind::AnyOf(items) => items.iter().any(|m| m.is_match(text)),
        }
    }

    /// Evaluates the matcher and returns capture group texts (`index 0` is the whole match).
    ///
    /// For non-regex matchers that match, returns `Some(vec![Some(text.to_string())])`.
    /// Returns `None` when the matcher does not match `text`.
    pub fn captures(&self, text: &str) -> Option<Vec<Option<String>>> {
        match &self.kind {
            MatcherKind::Regex { compiled, .. } => {
                let caps = compiled.captures(text)?;
                let mut groups = Vec::with_capacity(caps.len());
                for idx in 0..caps.len() {
                    groups.push(caps.get(idx).map(|m| m.as_str().to_string()));
                }
                Some(groups)
            }
            _ => {
                if self.is_match(text) {
                    Some(vec![Some(text.to_string())])
                } else {
                    None
                }
            }
        }
    }

    /// Returns the original regex pattern source if this matcher is a compiled regex.
    pub fn regex_source(&self) -> Option<&str> {
        match &self.kind {
            MatcherKind::Regex { source, .. } => Some(source.as_str()),
            _ => None,
        }
    }

    /// Returns the compilation flags if this matcher is a compiled regex.
    pub fn regex_flags(&self) -> Option<RegexFlags> {
        match &self.kind {
            MatcherKind::Regex { flags, .. } => Some(*flags),
            _ => None,
        }
    }

    /// Replaces all non-overlapping matches of a compiled regex in `text` using
    /// `replacement` (supporting `$0`, `$1`, `${1}`, and `$$` escapes).
    ///
    /// Returns `None` if this matcher is not a compiled regular expression.
    pub fn replace_all(&self, text: &str, replacement: &str) -> Option<String> {
        match &self.kind {
            MatcherKind::Regex { compiled, .. } => {
                Some(compiled.replace_all(text, replacement).into_owned())
            }
            _ => None,
        }
    }
}

fn translate_regex_error(
    engine: &str,
    pattern: &str,
    position: Option<usize>,
    err: &regex::Error,
) -> StanzaError {
    let detail = err.to_string();
    let hint = if detail.contains("look-around") || detail.contains("lookaround") {
        " (lookaround assertions are not supported by the linear-time regex engine; use attribute or node negation instead)"
    } else if detail.contains("backreference") {
        " (backreferences are not supported by the linear-time regex engine)"
    } else {
        ""
    };
    StanzaError::query_parse(
        engine,
        position,
        format!("invalid regular expression '/{pattern}/': {detail}{hint}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn matcher_types_are_send_and_sync() {
        assert_send_sync::<RegexFlags>();
        assert_send_sync::<StringMatcher>();
    }

    #[test]
    fn literal_and_case_insensitive_matching() {
        let exact = StringMatcher::literal("Opal");
        assert!(exact.is_match("Opal"));
        assert!(!exact.is_match("opal"));

        let ci = StringMatcher::literal_case_insensitive("Café");
        assert!(ci.is_match("café"));
        assert!(ci.is_match("CAFÉ"));
        assert!(!ci.is_match("cafe"));
    }

    #[test]
    fn regex_defaults_to_full_match_and_supports_unicode_scripts() {
        let partial_fail =
            StringMatcher::regex("tokensregex", "Op", RegexFlags::new(), Some(1)).unwrap();
        assert!(!partial_fail.is_match("Opal"));
        assert!(partial_fail.is_match("Op"));

        let full_ok =
            StringMatcher::regex("tokensregex", "Op.*", RegexFlags::new(), Some(1)).unwrap();
        assert!(full_ok.is_match("Opal"));

        let sub = StringMatcher::regex(
            "tokensregex",
            "Op",
            RegexFlags::new().with_full_match(false),
            Some(1),
        )
        .unwrap();
        assert!(sub.is_match("Opal"));

        let script =
            StringMatcher::regex("tokensregex", r"\p{Han}+", RegexFlags::new(), None).unwrap();
        assert!(script.is_match("漢字"));
        assert!(!script.is_match("abc"));

        let multiline = StringMatcher::regex(
            "tokensregex",
            "foo",
            RegexFlags::new().with_multiline(true).with_full_match(true),
            None,
        )
        .unwrap();
        assert!(multiline.is_match("foo"));
        assert!(!multiline.is_match("foo\nbar"));
    }

    #[test]
    fn regex_captures_and_boolean_combinators() {
        let re = StringMatcher::regex("semgrex", r"(NN)(P|S)?", RegexFlags::new(), None).unwrap();
        let caps = re.captures("NNP").unwrap();
        assert_eq!(
            caps,
            vec![
                Some("NNP".to_string()),
                Some("NN".to_string()),
                Some("P".to_string())
            ]
        );

        let combined = StringMatcher::all(vec![
            StringMatcher::any_of(vec![
                StringMatcher::literal("NNP"),
                StringMatcher::literal("NNS"),
            ]),
            StringMatcher::negated(StringMatcher::literal("NNS")),
        ]);
        assert!(combined.is_match("NNP"));
        assert!(!combined.is_match("NNS"));
    }

    #[test]
    fn lookaround_and_backreference_are_rejected_with_e501() {
        let lookahead = StringMatcher::regex("semgrex", "^(?!Bill).*$", RegexFlags::new(), Some(7));
        let err = lookahead.unwrap_err();
        assert_eq!(err.code(), "E501");
        assert!(err.to_string().contains("position 7"));

        let backref = StringMatcher::regex("tokensregex", r"(\w+)\1", RegexFlags::new(), Some(3));
        let err2 = backref.unwrap_err();
        assert_eq!(err2.code(), "E501");
        assert!(err2.to_string().contains("position 3"));
    }
}
