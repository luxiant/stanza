//! Layer-7 pure-Rust pattern query, graph/tree rewriting, and UD enhancement engines for Rust Stanza.
//!
//! Replaces Java CoreNLP runtime dependencies with thread-safe, offline, linear-time
//! regex, constituency tree, and dependency graph query/rewriting/enhancement engines built
//! strictly atop layers 1 (`stanza-infra`) and 2 (`stanza-doc`).

#![deny(unsafe_code)]

// DD:DQ-170 — Organizes layer-7 stanza-query depending strictly on layers 1 and 2.
// DD:DQ-172 — Isolates the approved regex crate inside the matcher module without exposing third-party types.
// DD:DQ-183 — Re-exports all stage-1 query-1 public types for top-level stanza facade exposure.
// DD:DQ-186 — Completes layer-7 7-module architecture (adding tsurgeon and enhancer) without modifying frozen layers 1-6 or adding external crates.
// DD:DQ-195 — Re-exports complete 7-module query-1 and query-2 public symbols for top-level stanza facade exposure.

pub mod attr;
pub mod enhancer;
pub mod matcher;
pub mod semgrex;
pub mod ssurgeon;
pub mod tokensregex;
pub mod tsurgeon;

pub use attr::{AttrKey, SentenceView, WordView};
pub use enhancer::{
    ENGLISH_RELATIVIZING_WORD_REGEX, EnhancerLanguageRules, UdEnhancer, UdEnhancerDocResult,
    UdEnhancerOptions, UdEnhancerSentenceReport,
};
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
pub use tsurgeon::{
    AuxiliaryTreeSpec, DEFAULT_MAX_TREGEX_STEPS, DEFAULT_MAX_TSURGEON_ITERATIONS, InsertSource,
    RelabelRegex, RelabelSpec, ReplaceTarget, TreeLocation, TreeLocationKind, TreeNodePath,
    TregexMatch, TregexMatcher, TregexOptions, TregexPattern, TsurgeonDocResult, TsurgeonOperation,
    TsurgeonOptions, TsurgeonPattern, TsurgeonRuleSpec, TsurgeonScript, TsurgeonTreeReport,
    parse_tsurgeon_operation, parse_tsurgeon_script,
};
