//! Layer-7 pure-Rust pattern query, graph and tree rewriting, and UD enhancement
//! engines for the `stanza-resf` workspace.
//!
//! `stanza-resf-query` depends strictly on layers 1 and 2 (`stanza-resf-infra`, `stanza-resf-doc`) and
//! replaces Java CoreNLP query servers with offline, `Send + Sync` pure-Rust engines. Most
//! users should depend on the top-level `stanza-resf` facade crate rather than this component
//! directly.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`attr`], [`matcher`] | Uniform token/word attribute views and linear-time regex matching |
//! | [`tokensregex`] | Token-sequence pattern matching ([`TokensRegexPattern`]) |
//! | [`semgrex`] | Dependency-graph pattern matching ([`SemgrexPattern`]) |
//! | [`ssurgeon`] | Dependency-graph rewriting ([`SsurgeonPattern`], [`SsurgeonRuleSet`]) |
//! | [`tsurgeon`] | Constituency tree matching ([`TregexPattern`]) and rewriting ([`TsurgeonPattern`]) |
//! | [`enhancer`] | Universal Dependencies enhanced dependency graph generator ([`UdEnhancer`]) |
//!
//! # Quick Start
//!
//! ```rust
//! use stanza_resf_doc::CoNLL;
//! use stanza_resf_query::SemgrexPattern;
//!
//! # fn main() -> stanza_resf_infra::Result<()> {
//! let conllu = "\
//! 1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_
//! 2\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_
//! ";
//! let doc = CoNLL::conll2doc(conllu)?;
//! let pattern = SemgrexPattern::compile("{upos:VERB}=v >nsubj {upos:NOUN}=s")?;
//! let res = pattern.find_doc(&doc)?;
//! assert_eq!(res.total_matches(), 1);
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

// DD:DQ-170 — Organizes layer-7 stanza-resf-query depending strictly on layers 1 and 2.
// DD:DQ-172 — Isolates the approved regex crate inside the matcher module without exposing third-party types.
// DD:DQ-183 — Re-exports all stage-1 query-1 public types for top-level stanza facade exposure.
// DD:DQ-186 — Completes layer-7 7-module architecture (adding tsurgeon and enhancer) without modifying frozen layers 1-6 or adding external crates.
// DD:DQ-195 — Re-exports complete 7-module query-1 and query-2 public symbols for top-level stanza facade exposure.
// DD:DQ-268 — Formats layer-7 crate documentation with module table, facade note, and offline doctest.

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
