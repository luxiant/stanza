//! Layer-7 pure-Rust pattern query and graph rewriting engines for Rust Stanza.
//!
//! Replaces Java CoreNLP runtime dependencies with thread-safe, offline, linear-time
//! regex and dependency graph query/rewriting engines built strictly atop layers 1
//! (`stanza-infra`) and 2 (`stanza-doc`).

#![deny(unsafe_code)]

// DD:DQ-170 — Organizes layer-7 stanza-query with five stage-1 modules depending strictly on layers 1 and 2.
// DD:DQ-172 — Isolates the approved regex crate inside the matcher module without exposing third-party types.
// DD:DQ-183 — Re-exports all stage-1 query-1 public types for top-level stanza facade exposure.

pub mod attr;
pub mod matcher;
pub mod semgrex;
pub mod ssurgeon;
pub mod tokensregex;

pub use attr::{AttrKey, SentenceView, WordView};
pub use matcher::{RegexFlags, StringMatcher};
pub use semgrex::{
    DependencyEdge, DependencyGraph, GraphLayer, GraphNode, GraphViewMode, SemgrexDocResult,
    SemgrexMatch, SemgrexMatcher, SemgrexNamedEdge, SemgrexNamedNode, SemgrexNamedRel,
    SemgrexOptions, SemgrexPattern, SemgrexPatternResult, SemgrexSentenceResult, SemgrexStats,
    SemgrexVarString,
};
pub use ssurgeon::{
    AddNodePrototype, AddPosition, SplitPiece, SsurgeonDocResult, SsurgeonEdit, SsurgeonOptions,
    SsurgeonPattern, SsurgeonRuleSet, SsurgeonRuleSpec, SsurgeonSentenceReport,
    parse_ssurgeon_edits,
};
pub use tokensregex::{
    TokensRegexDocResult, TokensRegexGroup, TokensRegexMatch, TokensRegexMatcher,
    TokensRegexOptions, TokensRegexPattern, TokensRegexSentenceResult,
};
