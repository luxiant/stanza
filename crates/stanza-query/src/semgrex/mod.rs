//! Pure-Rust Stanford CoreNLP Semgrex engine over Basic and Enhanced UD dependency graphs.
//!
//! Supports both reusable compiled objects ([`SemgrexPattern`], [`SemgrexMatcher`]) and
//! convenience entry points ([`process_doc`], [`process_doc_with_options`]) matching
//! `stanza.server.semgrex.process_doc`.

// DD:DQ-177 — Exposes DependencyGraph, GraphViewMode, and GraphLayer over layer-2 WordId indices.
// DD:DQ-178 — Exposes immutable Send + Sync SemgrexPattern with strict E501 parsing.
// DD:DQ-179 — Exposes SemgrexOptions, typed results, SemgrexStats, and dual compiled-object/process_doc surfaces.
// DD:DQ-184 — Verifies CoreNLP parity offline via embedded golden fixtures without any JVM dependency.

pub(crate) mod graph;
pub(crate) mod matcher;
pub(crate) mod parser;

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::{Document, Sentence, WordId};
use stanza_resf_infra::{Result, StanzaError};

pub use graph::{DependencyEdge, DependencyGraph, GraphLayer, GraphNode, GraphViewMode};

use matcher::RawSemgrexMatch;
use parser::ParsedSemgrex;

/// Default backtracking step limit per sentence match attempt before returning `E502`.
pub const DEFAULT_MAX_STEPS: usize = 200_000;

/// Configuration options for compiling and executing Semgrex patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexOptions {
    graph_mode: GraphViewMode,
    max_steps: usize,
    dedup_by_match_node: bool,
    case_insensitive: bool,
}

impl Default for SemgrexOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl SemgrexOptions {
    /// Creates default options (`graph_mode = GraphViewMode::Auto`,
    /// `max_steps = DEFAULT_MAX_STEPS`, `dedup_by_match_node = false`,
    /// `case_insensitive = false`).
    pub const fn new() -> Self {
        Self {
            graph_mode: GraphViewMode::Auto,
            max_steps: DEFAULT_MAX_STEPS,
            dedup_by_match_node: false,
            case_insensitive: false,
        }
    }

    /// Selects the default dependency graph layer (`Basic`, `Enhanced`, or `Auto`).
    pub const fn with_graph_mode(mut self, mode: GraphViewMode) -> Self {
        self.graph_mode = mode;
        self
    }

    /// Sets the backtracking step limit before raising [`StanzaError::QueryExec`] (`E502`).
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// When `true`, returns at most one match per distinct anchor node (matching CoreNLP's
    /// `SemgrexMatcher::findNextMatchingNode`); default `false` returns all matches (`find`).
    pub const fn with_dedup_by_match_node(mut self, enabled: bool) -> Self {
        self.dedup_by_match_node = enabled;
        self
    }

    /// Enables or disables default case-insensitive matching on `word` attributes.
    pub const fn with_case_insensitive(mut self, enabled: bool) -> Self {
        self.case_insensitive = enabled;
        self
    }

    /// Returns the configured [`GraphViewMode`].
    pub const fn graph_mode(self) -> GraphViewMode {
        self.graph_mode
    }

    /// Returns the configured backtracking step budget.
    pub const fn max_steps(self) -> usize {
        self.max_steps
    }

    /// Returns whether matches are deduplicated per distinct anchor node.
    pub const fn is_dedup_by_match_node(self) -> bool {
        self.dedup_by_match_node
    }

    /// Returns whether default case-insensitive matching is enabled.
    pub const fn is_case_insensitive(self) -> bool {
        self.case_insensitive
    }
}

/// A named node binding (`=name`) captured by a [`SemgrexMatch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexNamedNode {
    name: String,
    word_id: WordId,
    text: String,
}

impl SemgrexNamedNode {
    /// Returns the variable name assigned in the pattern (without leading `=`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the canonical CoNLL-U [`WordId`] (`Single(i)` or `Empty { major, minor }`).
    pub const fn word_id(&self) -> WordId {
        self.word_id
    }

    /// Returns the 1-indexed major word ID.
    pub const fn match_index(&self) -> u32 {
        self.word_id.major()
    }

    /// Returns the empty-node minor index (`0` for regular words, `>= 1` for empty nodes).
    pub const fn empty_index(&self) -> u32 {
        match self.word_id {
            WordId::Single(_) => 0,
            WordId::Empty { minor, .. } => minor,
        }
    }

    /// Returns the surface text of the matched node.
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// A named relation binding (`~name` or `=edge`) captured by a [`SemgrexMatch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexNamedRel {
    name: String,
    reln: String,
}

impl SemgrexNamedRel {
    /// Returns the relation variable name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the matched dependency relation label.
    pub fn reln(&self) -> &str {
        &self.reln
    }
}

/// A named edge binding (`>reln=edge`) captured by a [`SemgrexMatch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexNamedEdge {
    name: String,
    source: WordId,
    target: WordId,
    reln: String,
    is_extra: bool,
    graph: GraphLayer,
}

impl SemgrexNamedEdge {
    /// Returns the edge variable name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the governor [`WordId`].
    pub const fn source(&self) -> WordId {
        self.source
    }

    /// Returns the dependent [`WordId`].
    pub const fn target(&self) -> WordId {
        self.target
    }

    /// Returns the dependency relation label on this edge.
    pub fn reln(&self) -> &str {
        &self.reln
    }

    /// Returns whether this edge is marked as an extra dependency edge.
    pub const fn is_extra(&self) -> bool {
        self.is_extra
    }

    /// Returns which graph layer (`Basic` or `Enhanced`) supplied this edge.
    pub const fn graph(&self) -> GraphLayer {
        self.graph
    }
}

/// A regex capture group variable binding (`#group%var`) captured by a [`SemgrexMatch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexVarString {
    name: String,
    value: String,
}

impl SemgrexVarString {
    /// Returns the variable name (without `%`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the captured string value.
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// A single Semgrex match within a sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexMatch {
    sentence_index: usize,
    pattern_index: usize,
    match_word_id: WordId,
    match_text: String,
    named_nodes: Vec<SemgrexNamedNode>,
    named_rels: Vec<SemgrexNamedRel>,
    named_edges: Vec<SemgrexNamedEdge>,
    varstrings: Vec<SemgrexVarString>,
}

impl SemgrexMatch {
    /// Returns the 0-based sentence index within the document.
    pub const fn sentence_index(&self) -> usize {
        self.sentence_index
    }

    /// Returns the 0-based pattern index within a multi-pattern query.
    pub const fn pattern_index(&self) -> usize {
        self.pattern_index
    }

    /// Returns the [`WordId`] of the root anchor node of this match.
    pub const fn match_word_id(&self) -> WordId {
        self.match_word_id
    }

    /// Returns the 1-indexed major word ID of the anchor node.
    pub const fn match_index(&self) -> u32 {
        self.match_word_id.major()
    }

    /// Returns the empty-node minor index of the anchor node (`0` for regular words).
    pub const fn match_empty_index(&self) -> u32 {
        match self.match_word_id {
            WordId::Single(_) => 0,
            WordId::Empty { minor, .. } => minor,
        }
    }

    /// Returns the surface text of the anchor node.
    pub fn match_text(&self) -> &str {
        &self.match_text
    }

    /// Returns all named node bindings sorted deterministically by name.
    pub fn named_nodes(&self) -> &[SemgrexNamedNode] {
        &self.named_nodes
    }

    /// Looks up a named node binding by name.
    pub fn node(&self, name: &str) -> Option<&SemgrexNamedNode> {
        self.named_nodes.iter().find(|n| n.name == name)
    }

    /// Returns all named relation bindings sorted deterministically by name.
    pub fn named_rels(&self) -> &[SemgrexNamedRel] {
        &self.named_rels
    }

    /// Looks up a named relation binding by name.
    pub fn rel(&self, name: &str) -> Option<&SemgrexNamedRel> {
        self.named_rels.iter().find(|r| r.name == name)
    }

    /// Returns all named edge bindings sorted deterministically by name.
    pub fn named_edges(&self) -> &[SemgrexNamedEdge] {
        &self.named_edges
    }

    /// Looks up a named edge binding by name.
    pub fn edge(&self, name: &str) -> Option<&SemgrexNamedEdge> {
        self.named_edges.iter().find(|e| e.name == name)
    }

    /// Returns all regex capture group variable bindings sorted deterministically by name.
    pub fn varstrings(&self) -> &[SemgrexVarString] {
        &self.varstrings
    }

    /// Looks up a captured variable string by name.
    pub fn varstring(&self, name: &str) -> Option<&SemgrexVarString> {
        self.varstrings.iter().find(|v| v.name == name)
    }
}

/// Matches produced by one Semgrex pattern on one sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexPatternResult {
    pattern_index: usize,
    matches: Vec<SemgrexMatch>,
}

impl SemgrexPatternResult {
    /// Returns the 0-based pattern index.
    pub const fn pattern_index(&self) -> usize {
        self.pattern_index
    }

    /// Returns all matches found by this pattern on the sentence.
    pub fn matches(&self) -> &[SemgrexMatch] {
        &self.matches
    }

    /// Returns `true` if at least one match was found.
    pub fn is_matched(&self) -> bool {
        !self.matches.is_empty()
    }
}

/// Aggregated Semgrex results for one sentence across all patterns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexSentenceResult {
    sentence_index: usize,
    patterns: Vec<SemgrexPatternResult>,
}

impl SemgrexSentenceResult {
    /// Returns the 0-based sentence index.
    pub const fn sentence_index(&self) -> usize {
        self.sentence_index
    }

    /// Returns per-pattern match results in pattern order.
    pub fn patterns(&self) -> &[SemgrexPatternResult] {
        &self.patterns
    }

    /// Returns `true` if any pattern matched this sentence.
    pub fn is_matched(&self) -> bool {
        self.patterns.iter().any(SemgrexPatternResult::is_matched)
    }

    /// Returns the total number of matches across all patterns on this sentence.
    pub fn total_matches(&self) -> usize {
        self.patterns.iter().map(|p| p.matches.len()).sum()
    }
}

/// Summary statistics computed over a [`SemgrexDocResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexStats {
    total_sentences: usize,
    matched_sentences: usize,
    total_matches: usize,
    per_pattern_matches: Vec<usize>,
    per_pattern_matched_sentences: Vec<usize>,
}

impl SemgrexStats {
    /// Returns the total number of sentences evaluated.
    pub const fn total_sentences(&self) -> usize {
        self.total_sentences
    }

    /// Returns the number of sentences matched by at least one pattern.
    pub const fn matched_sentences(&self) -> usize {
        self.matched_sentences
    }

    /// Returns the total count of individual matches across all sentences and patterns.
    pub const fn total_matches(&self) -> usize {
        self.total_matches
    }

    /// Returns match counts per pattern index.
    pub fn per_pattern_matches(&self) -> &[usize] {
        &self.per_pattern_matches
    }

    /// Returns matched sentence counts per pattern index.
    pub fn per_pattern_matched_sentences(&self) -> &[usize] {
        &self.per_pattern_matched_sentences
    }
}

/// Aggregated Semgrex results for an entire [`Document`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SemgrexDocResult {
    sentences: Vec<SemgrexSentenceResult>,
    stats: SemgrexStats,
}

impl SemgrexDocResult {
    /// Returns per-sentence results in document order.
    pub fn sentences(&self) -> &[SemgrexSentenceResult] {
        &self.sentences
    }

    /// Returns aggregated match statistics for the document.
    pub const fn stats(&self) -> &SemgrexStats {
        &self.stats
    }

    /// Returns the total number of matches across the document.
    pub const fn total_matches(&self) -> usize {
        self.stats.total_matches
    }

    /// Returns the number of sentences with at least one match.
    pub const fn matched_sentence_count(&self) -> usize {
        self.stats.matched_sentences
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline doctest to SemgrexPattern.
/// Compiled Universal Dependencies graph pattern matching nodes, relations, and named captures.
///
/// # Errors
///
/// Compilation returns [`StanzaError::QueryParse`] (`E501`) on malformed syntax; matching returns
/// [`StanzaError::QueryExec`] (`E502`) if search steps exceed `max_steps`.
///
/// # Thread Safety
///
/// `SemgrexPattern` is immutable, `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Java CoreNLP `stanza.server.semgrex` with a pure-Rust graph matcher supporting basic
/// and enhanced UD views via [`GraphViewMode`].
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::CoNLL;
/// use stanza_resf_query::SemgrexPattern;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let conllu = "1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_\n";
/// let doc = CoNLL::conll2doc(conllu)?;
/// let pat = SemgrexPattern::compile("{upos:VERB}=v >nsubj {upos:NOUN}=s")?;
/// assert_eq!(pat.find_doc(&doc)?.total_matches(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct SemgrexPattern {
    source: String,
    options: SemgrexOptions,
    parsed: ParsedSemgrex,
}

impl SemgrexPattern {
    /// Compiles a Semgrex pattern using default [`SemgrexOptions`].
    pub fn compile(pattern: &str) -> Result<Self> {
        Self::compile_with_options(pattern, SemgrexOptions::new())
    }

    /// Compiles a Semgrex pattern with explicit [`SemgrexOptions`].
    pub fn compile_with_options(pattern: &str, options: SemgrexOptions) -> Result<Self> {
        if options.max_steps == 0 {
            return Err(StanzaError::query_parse(
                "semgrex",
                None,
                "SemgrexOptions::max_steps must be greater than zero",
            ));
        }
        let parsed = parser::parse_semgrex(pattern, options.case_insensitive)?;
        Ok(Self {
            source: pattern.to_string(),
            options,
            parsed,
        })
    }

    /// Returns the original pattern source string.
    pub fn pattern(&self) -> &str {
        &self.source
    }

    /// Returns the compilation options.
    pub const fn options(&self) -> SemgrexOptions {
        self.options
    }

    /// Returns the set of edge variable names declared in this pattern (used by Ssurgeon validation).
    pub(crate) fn known_edges(&self) -> &BTreeSet<String> {
        &self.parsed.known_edges
    }

    /// Runs this pattern against a [`DependencyGraph`], returning internal raw match bindings.
    pub(crate) fn find_raw_in_graph(
        &self,
        graph: &DependencyGraph,
        mode: GraphViewMode,
        max_steps: usize,
        dedup_by_match_node: bool,
    ) -> Result<Vec<RawSemgrexMatch>> {
        matcher::find_matches(&self.parsed, graph, mode, max_steps, dedup_by_match_node)
    }

    /// Finds all matches of this pattern on a [`DependencyGraph`].
    pub fn find_graph(&self, graph: &DependencyGraph) -> Result<Vec<SemgrexMatch>> {
        let raw = self.find_raw_in_graph(
            graph,
            self.options.graph_mode,
            self.options.max_steps,
            self.options.dedup_by_match_node,
        )?;
        Ok(raw
            .into_iter()
            .filter_map(|m| materialize_match(graph, m, 0, 0))
            .collect())
    }

    /// Finds all matches of this pattern on a single [`Sentence`].
    pub fn find_sentence(&self, sentence: &Sentence) -> Result<Vec<SemgrexMatch>> {
        let graph = DependencyGraph::from_sentence(sentence);
        self.find_graph(&graph)
    }

    /// Runs this pattern across all sentences of `doc`.
    pub fn find_doc(&self, doc: &Document) -> Result<SemgrexDocResult> {
        let mut sentences = Vec::with_capacity(doc.sentences().len());
        for (sent_idx, sentence) in doc.sentences().iter().enumerate() {
            let graph = DependencyGraph::from_sentence(sentence);
            let raw = self.find_raw_in_graph(
                &graph,
                self.options.graph_mode,
                self.options.max_steps,
                self.options.dedup_by_match_node,
            )?;
            let matches = raw
                .into_iter()
                .filter_map(|m| materialize_match(&graph, m, sent_idx, 0))
                .collect();
            sentences.push(SemgrexSentenceResult {
                sentence_index: sent_idx,
                patterns: vec![SemgrexPatternResult {
                    pattern_index: 0,
                    matches,
                }],
            });
        }
        let stats = compute_stats(&sentences, 1);
        Ok(SemgrexDocResult { sentences, stats })
    }
}

/// Multi-pattern compiled Semgrex executor.
#[derive(Debug, Clone)]
pub struct SemgrexMatcher {
    patterns: Vec<SemgrexPattern>,
    options: SemgrexOptions,
}

impl SemgrexMatcher {
    /// Compiles multiple Semgrex patterns using default [`SemgrexOptions`].
    pub fn compile_all<S: AsRef<str>>(patterns: &[S]) -> Result<Self> {
        Self::compile_all_with_options(patterns, SemgrexOptions::new())
    }

    /// Compiles multiple Semgrex patterns with shared [`SemgrexOptions`].
    pub fn compile_all_with_options<S: AsRef<str>>(
        patterns: &[S],
        options: SemgrexOptions,
    ) -> Result<Self> {
        let mut compiled = Vec::with_capacity(patterns.len());
        for pat in patterns {
            compiled.push(SemgrexPattern::compile_with_options(pat.as_ref(), options)?);
        }
        Ok(Self {
            patterns: compiled,
            options,
        })
    }

    /// Returns the compiled patterns in registration order.
    pub fn patterns(&self) -> &[SemgrexPattern] {
        &self.patterns
    }

    /// Returns the shared [`SemgrexOptions`].
    pub const fn options(&self) -> SemgrexOptions {
        self.options
    }

    /// Evaluates all patterns against a single [`Sentence`].
    pub fn process_sentence(&self, sentence: &Sentence) -> Result<SemgrexSentenceResult> {
        self.process_sentence_at(sentence, 0)
    }

    /// Evaluates all patterns across every sentence of `doc`.
    pub fn process_doc(&self, doc: &Document) -> Result<SemgrexDocResult> {
        let mut sentences = Vec::with_capacity(doc.sentences().len());
        for (sent_idx, sentence) in doc.sentences().iter().enumerate() {
            sentences.push(self.process_sentence_at(sentence, sent_idx)?);
        }
        let stats = compute_stats(&sentences, self.patterns.len());
        Ok(SemgrexDocResult { sentences, stats })
    }

    fn process_sentence_at(
        &self,
        sentence: &Sentence,
        sentence_index: usize,
    ) -> Result<SemgrexSentenceResult> {
        let graph = DependencyGraph::from_sentence(sentence);
        let mut pat_results = Vec::with_capacity(self.patterns.len());
        for (pat_idx, pat) in self.patterns.iter().enumerate() {
            let raw = pat.find_raw_in_graph(
                &graph,
                self.options.graph_mode,
                self.options.max_steps,
                self.options.dedup_by_match_node,
            )?;
            let matches = raw
                .into_iter()
                .filter_map(|m| materialize_match(&graph, m, sentence_index, pat_idx))
                .collect();
            pat_results.push(SemgrexPatternResult {
                pattern_index: pat_idx,
                matches,
            });
        }
        Ok(SemgrexSentenceResult {
            sentence_index,
            patterns: pat_results,
        })
    }
}

/// Convenience entry point matching Python `stanza.server.semgrex.process_doc`.
pub fn process_doc<S: AsRef<str>>(doc: &Document, patterns: &[S]) -> Result<SemgrexDocResult> {
    process_doc_with_options(doc, patterns, SemgrexOptions::new())
}

/// Convenience entry point matching `semgrex::process_doc` with explicit [`SemgrexOptions`].
pub fn process_doc_with_options<S: AsRef<str>>(
    doc: &Document,
    patterns: &[S],
    options: SemgrexOptions,
) -> Result<SemgrexDocResult> {
    let matcher = SemgrexMatcher::compile_all_with_options(patterns, options)?;
    matcher.process_doc(doc)
}

fn materialize_match(
    graph: &DependencyGraph,
    raw: RawSemgrexMatch,
    sentence_index: usize,
    pattern_index: usize,
) -> Option<SemgrexMatch> {
    let anchor = graph.node(raw.root_idx)?;
    let mut named_nodes = Vec::with_capacity(raw.nodes.len());
    for (name, idx) in raw.nodes {
        if let Some(node) = graph.node(idx) {
            named_nodes.push(SemgrexNamedNode {
                name,
                word_id: node.id(),
                text: node.text().to_string(),
            });
        }
    }
    let named_rels = raw
        .rels
        .into_iter()
        .map(|(name, reln)| SemgrexNamedRel { name, reln })
        .collect();
    let mut named_edges = Vec::with_capacity(raw.edges.len());
    for (name, edge) in raw.edges {
        if let (Some(src), Some(tgt)) = (graph.node(edge.source), graph.node(edge.target)) {
            named_edges.push(SemgrexNamedEdge {
                name,
                source: src.id(),
                target: tgt.id(),
                reln: edge.reln,
                is_extra: edge.is_extra,
                graph: edge.layer,
            });
        }
    }
    let varstrings = raw
        .vars
        .into_iter()
        .map(|(name, value)| SemgrexVarString { name, value })
        .collect();

    Some(SemgrexMatch {
        sentence_index,
        pattern_index,
        match_word_id: anchor.id(),
        match_text: anchor.text().to_string(),
        named_nodes,
        named_rels,
        named_edges,
        varstrings,
    })
}

fn compute_stats(sentences: &[SemgrexSentenceResult], num_patterns: usize) -> SemgrexStats {
    let mut matched_sentences = 0usize;
    let mut total_matches = 0usize;
    let mut per_pattern_matches = vec![0usize; num_patterns];
    let mut per_pattern_matched_sentences = vec![0usize; num_patterns];

    for sent in sentences {
        if sent.is_matched() {
            matched_sentences += 1;
        }
        for pr in &sent.patterns {
            let count = pr.matches.len();
            total_matches += count;
            if let Some(slot) = per_pattern_matches.get_mut(pr.pattern_index) {
                *slot += count;
            }
            if count > 0
                && let Some(slot) = per_pattern_matched_sentences.get_mut(pr.pattern_index)
            {
                *slot += 1;
            }
        }
    }

    SemgrexStats {
        total_sentences: sentences.len(),
        matched_sentences,
        total_matches,
        per_pattern_matches,
        per_pattern_matched_sentences,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::CoNLL;

    fn assert_send_sync<T: Send + Sync>() {}

    const G1_CONLLU: &str = "\
# text = Unban Mox Opal!
1\tUnban\tunban\tVERB\tVB\tMood=Imp|VerbForm=Fin\t0\troot\t_\tstart_char=0|end_char=5|ner=O
2\tMox\tMox\tPROPN\tNNP\tNumber=Sing\t3\tcompound\t_\tstart_char=6|end_char=9|ner=O
3\tOpal\tOpal\tPROPN\tNNP\tNumber=Sing\t1\tobj\t_\tSpaceAfter=No|start_char=10|end_char=14|ner=GEM
4\t!\t!\tPUNCT\t.\t_\t1\tpunct\t_\tSpaceAfter=No|start_char=14|end_char=15|ner=O
";

    const G2_CONLLU: &str = "\
# text = Hers is easy to clean.
1\tHers\thers\tPRON\tPRP\tGender=Fem|Number=Sing|Person=3|Poss=Yes|PronType=Prs\t3\tnsubj\t_\t_
2\tis\tbe\tAUX\tVBZ\tMood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin\t3\tcop\t_\t_
3\teasy\teasy\tADJ\tJJ\tDegree=Pos\t0\troot\t_\t_
4\tto\tto\tPART\tTO\t_\t5\tmark\t_\t_
5\tclean\tclean\tVERB\tVB\tVerbForm=Inf\t3\tcsubj\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t5\tpunct\t_\t_
";

    const ENHANCED_CONLLU: &str = "\
# text = Sue likes coffee and Bill tea.
1\tSue\tSue\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t2:nsubj\t_
2\tlikes\tlike\tVERB\tVBZ\tNumber=Sing|Person=3|Tense=Pres\t0\troot\t0:root\t_
3\tcoffee\tcoffee\tNOUN\tNN\tNumber=Sing\t2\tobj\t2:obj\t_
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t5.1:cc\t_
5\tBill\tBill\tPROPN\tNNP\tNumber=Sing\t2\tconj\t5.1:nsubj\t_
5.1\tlikes\tlike\tVERB\tVBZ\tNumber=Sing|Person=3|Tense=Pres\t_\t_\t2:conj:and\tCopyOf=2
6\ttea\ttea\tNOUN\tNN\tNumber=Sing\t5\torphan\t5.1:obj\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t2:punct\t_
";

    #[test]
    fn semgrex_public_types_are_send_and_sync() {
        assert_send_sync::<GraphViewMode>();
        assert_send_sync::<GraphLayer>();
        assert_send_sync::<DependencyEdge>();
        assert_send_sync::<GraphNode>();
        assert_send_sync::<DependencyGraph>();
        assert_send_sync::<SemgrexOptions>();
        assert_send_sync::<SemgrexNamedNode>();
        assert_send_sync::<SemgrexNamedRel>();
        assert_send_sync::<SemgrexNamedEdge>();
        assert_send_sync::<SemgrexVarString>();
        assert_send_sync::<SemgrexMatch>();
        assert_send_sync::<SemgrexPatternResult>();
        assert_send_sync::<SemgrexSentenceResult>();
        assert_send_sync::<SemgrexStats>();
        assert_send_sync::<SemgrexDocResult>();
        assert_send_sync::<SemgrexPattern>();
        assert_send_sync::<SemgrexMatcher>();
    }

    #[test]
    fn corenlp_golden_parity_suite_all_eleven_cases() {
        let d1 = CoNLL::conll2doc(G1_CONLLU).unwrap();
        let s1 = &d1.sentences()[0];
        let d2 = CoNLL::conll2doc(G2_CONLLU).unwrap();
        let s2 = &d2.sentences()[0];
        let de = CoNLL::conll2doc(ENHANCED_CONLLU).unwrap();
        let se = &de.sentences()[0];

        // 1. g1_basic: {}=source >obj=zzz {}=target
        let m = SemgrexPattern::compile("{}=source >obj=zzz {}=target")
            .unwrap()
            .find_sentence(s1)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].match_index(), 1);
        assert_eq!(m[0].node("source").unwrap().match_index(), 1);
        assert_eq!(m[0].node("target").unwrap().match_index(), 3);
        assert_eq!(m[0].rel("zzz").unwrap().reln(), "obj");
        let e = m[0].edge("zzz").unwrap();
        assert_eq!(
            (e.source(), e.target(), e.reln()),
            (WordId::Single(1), WordId::Single(3), "obj")
        );

        // 2. g1_cpos_ner: {cpos:PROPN}=source <=zzz {ner:GEM}=target
        let m = SemgrexPattern::compile("{cpos:PROPN}=source <=zzz {ner:GEM}=target")
            .unwrap()
            .find_sentence(s1)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].match_index(), 2);
        assert_eq!(m[0].node("source").unwrap().match_index(), 2);
        assert_eq!(m[0].node("target").unwrap().match_index(), 3);
        assert_eq!(m[0].rel("zzz").unwrap().reln(), "compound");

        // 3. g1_all_edges: {}=h > {}=d (find returns 3 matches; dedup_by_match_node returns 2)
        let m = SemgrexPattern::compile("{}=h > {}=d")
            .unwrap()
            .find_sentence(s1)
            .unwrap();
        assert_eq!(m.len(), 3);
        let dedup = SemgrexPattern::compile_with_options(
            "{}=h > {}=d",
            SemgrexOptions::new().with_dedup_by_match_node(true),
        )
        .unwrap()
        .find_sentence(s1)
        .unwrap();
        assert_eq!(dedup.len(), 2);

        // 4. g2_root_trans: {$}=root >>mark {}=m
        let m = SemgrexPattern::compile("{$}=root >>mark {}=m")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].node("root").unwrap().match_index(), 3);
        assert_eq!(m[0].node("m").unwrap().match_index(), 4);

        // 5. g2_depth2: {$}=root 2>>mark {}=m
        let m = SemgrexPattern::compile("{$}=root 2>>mark {}=m")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].node("m").unwrap().match_index(), 4);

        // 6. g2_sib_imm: {word:Hers}=a $+ {}=b
        let m = SemgrexPattern::compile("{word:Hers}=a $+ {}=b")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].node("b").unwrap().match_index(), 2);

        // 7. g2_sib_right: {word:Hers}=a $++ {}=b
        let m = SemgrexPattern::compile("{word:Hers}=a $++ {}=b")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        let b_ids: Vec<u32> = m
            .iter()
            .map(|x| x.node("b").unwrap().match_index())
            .collect();
        assert_eq!(b_ids, vec![2, 5]);

        // 8. g2_morpho: {morphofeatures:{Number:Sing;Person:3}}=w
        let m = SemgrexPattern::compile("{morphofeatures:{Number:Sing;Person:3}}=w")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        let ids: Vec<u32> = m.iter().map(|x| x.match_index()).collect();
        assert_eq!(ids, vec![1, 2]);

        // 9. g2_morpho_neg: {cpos:VERB;morphofeatures:{Person!:3}}=w
        let m = SemgrexPattern::compile("{cpos:VERB;morphofeatures:{Person!:3}}=w")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].match_index(), 5);

        // 10. enhanced mixed layers: {word:likes}=l >nsubj=e1 {}=s >/conj.*/@enhanced=e2 {}=c
        let m = SemgrexPattern::compile("{word:likes}=l >nsubj=e1 {}=s >/conj.*/@enhanced=e2 {}=c")
            .unwrap()
            .find_sentence(se)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].node("l").unwrap().word_id(), WordId::Single(2));
        assert_eq!(m[0].node("s").unwrap().word_id(), WordId::Single(1));
        assert_eq!(
            m[0].node("c").unwrap().word_id(),
            WordId::Empty { major: 5, minor: 1 }
        );
        assert_eq!(m[0].edge("e1").unwrap().graph(), GraphLayer::Basic);
        assert_eq!(m[0].edge("e2").unwrap().graph(), GraphLayer::Enhanced);
        assert_eq!(m[0].edge("e2").unwrap().reln(), "conj:and");

        // 11. enhanced empty node start: {} !< {} <@enhanced {}
        let m = SemgrexPattern::compile("{} !< {} <@enhanced {}")
            .unwrap()
            .find_sentence(se)
            .unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].match_word_id(), WordId::Empty { major: 5, minor: 1 });
    }

    #[test]
    fn cyclic_enhanced_graph_is_cycle_safe_and_missing_enhanced_returns_e502() {
        // Cyclic enhanced graph: 1 -> 2 -> 1
        let cyclic_conllu = "\
1\talpha\talpha\tNOUN\tNN\t_\t0\troot\t0:root|2:dep\t_
2\tbeta\tbeta\tNOUN\tNN\t_\t1\tdep\t1:dep\t_
";
        let doc = CoNLL::conll2doc(cyclic_conllu).unwrap();
        let m = SemgrexPattern::compile_with_options(
            "{word:alpha}=a >> {}=b",
            SemgrexOptions::new().with_graph_mode(GraphViewMode::Enhanced),
        )
        .unwrap()
        .find_sentence(&doc.sentences()[0])
        .unwrap();
        assert_eq!(m.len(), 2);

        // Missing enhanced graph with `@enhanced` or GraphViewMode::Enhanced must return E502.
        let basic_doc = CoNLL::conll2doc(G1_CONLLU).unwrap();
        let err1 = process_doc(&basic_doc, &["{} <@enhanced {}"]).unwrap_err();
        assert_eq!(err1.code(), "E502");

        let err2 = process_doc_with_options(
            &basic_doc,
            &["{}"],
            SemgrexOptions::new().with_graph_mode(GraphViewMode::Enhanced),
        )
        .unwrap_err();
        assert_eq!(err2.code(), "E502");
    }

    #[test]
    fn advanced_semgrex_features_and_strict_e501_e502_guards() {
        let d2 = CoNLL::conll2doc(G2_CONLLU).unwrap();
        let s2 = &d2.sentences()[0];

        // `&` relation conjunction, `(?i:...)`, `:: uniq`, `:`, `{#}` / `!{#}`, `==`, varstrings, `~reln`
        let m_ci = SemgrexPattern::compile("(?i:{word:hers}=a)")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_ci.len(), 1);
        assert_eq!(m_ci[0].node("a").unwrap().text(), "Hers");

        let m_amp = SemgrexPattern::compile("{}=a >nsubj {word:Hers} & >csubj {word:clean}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_amp.len(), 1);
        assert_eq!(m_amp[0].node("a").unwrap().match_index(), 3);

        let m_eq = SemgrexPattern::compile("{word:Hers}=a == {}=b")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_eq.len(), 1);
        assert_eq!(
            m_eq[0].node("a").unwrap().match_index(),
            m_eq[0].node("b").unwrap().match_index()
        );

        let m_sentinel = SemgrexPattern::compile("{#}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert!(m_sentinel.is_empty());
        let m_not_sentinel = SemgrexPattern::compile("!{#}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_not_sentinel.len(), 6);

        let m_var = SemgrexPattern::compile("{word:/(.*)s/#1%stem}=w")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_var.len(), 2);
        assert_eq!(m_var[0].varstring("stem").unwrap().value(), "Her");

        let m_colon = SemgrexPattern::compile("{}=a >nsubj {word:Hers} : {}=a >csubj {word:clean}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_colon.len(), 1);
        assert_eq!(m_colon[0].node("a").unwrap().match_index(), 3);

        let m_uniq = SemgrexPattern::compile("{}=h > {}=d :: uniq h")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_uniq.len(), 2);

        // `:: sort` and `:: rsort` with `~relnName`
        let m_sort = SemgrexPattern::compile("{word:easy} >~r {}=d :: sort d")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        let sorted_ids: Vec<u32> = m_sort
            .iter()
            .map(|x| x.node("d").unwrap().match_index())
            .collect();
        assert_eq!(sorted_ids, vec![1, 2, 5]);
        assert_eq!(m_sort[0].rel("r").unwrap().reln(), "nsubj");

        let m_rsort = SemgrexPattern::compile("{word:easy} >~r {}=d :: rsort d")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        let rsorted_ids: Vec<u32> = m_rsort
            .iter()
            .map(|x| x.node("d").unwrap().match_index())
            .collect();
        assert_eq!(rsorted_ids, vec![5, 2, 1]);

        // Empty regex `//` (matches empty `after` i.e. SpaceAfter=No) and wildcard `__`
        let m_empty_re = SemgrexPattern::compile("{after://;word:__}=w")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_empty_re.len(), 1);
        assert_eq!(m_empty_re[0].node("w").unwrap().text(), "clean");

        // Optional attribute `?:`, directional `>++`/`>--`/`<++`/`<--`, `<>`, `$-`/`$--`, `.`/`..`/`-`/`--`, `1,2<<`
        let m_dir = SemgrexPattern::compile("{word:easy} >++ {word:clean} >-- {word:Hers}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_dir.len(), 1);
        let m_dep_dir = SemgrexPattern::compile("{word:clean} <-- {word:easy} <++ {}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert!(m_dep_dir.is_empty());
        let m_dep_left = SemgrexPattern::compile("{word:clean} <-- {word:easy}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_dep_left.len(), 1);
        let m_desc = SemgrexPattern::compile("{word:to} 1,2<< {word:easy}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_desc.len(), 1);
        let m_conn = SemgrexPattern::compile("{word:to} <> {word:clean}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_conn.len(), 1);
        let m_lin =
            SemgrexPattern::compile("{word:is} - {word:Hers} . {word:easy} .. {word:clean}")
                .unwrap()
                .find_sentence(s2)
                .unwrap();
        assert_eq!(m_lin.len(), 1);
        let m_sib_left = SemgrexPattern::compile("{word:clean} $-- {word:Hers}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_sib_left.len(), 1);
        let m_opt_attr = SemgrexPattern::compile("{word:easy;ner?:NONE}")
            .unwrap()
            .find_sentence(s2)
            .unwrap();
        assert_eq!(m_opt_attr.len(), 1);

        // `@enhanced` inheritance into parenthesized child relations vs non-inheritance across parallel relations
        let de = CoNLL::conll2doc(ENHANCED_CONLLU).unwrap();
        let se = &de.sentences()[0];
        let m_inh =
            SemgrexPattern::compile("{word:likes}=l >/conj.*/@enhanced ({}=elided >obj {}=tea)")
                .unwrap()
                .find_sentence(se)
                .unwrap();
        assert_eq!(m_inh.len(), 1);
        assert_eq!(
            m_inh[0].node("elided").unwrap().word_id(),
            WordId::Empty { major: 5, minor: 1 }
        );
        assert_eq!(m_inh[0].node("tea").unwrap().text(), "tea");

        // Parallel relation after `@enhanced` does NOT inherit `@enhanced`: `likes` has basic `conj` to `Bill` (not `5.1`).
        let m_par =
            SemgrexPattern::compile("{word:likes}=l >/conj.*/@enhanced {}=elided >conj {}=bill")
                .unwrap()
                .find_sentence(se)
                .unwrap();
        assert_eq!(m_par.len(), 1);
        assert_eq!(m_par[0].node("bill").unwrap().word_id(), WordId::Single(5));

        // Stats verification via process_doc
        let doc_res = process_doc(&d2, &["{$} >nsubj {}", "{word:nonexistent}"]).unwrap();
        assert_eq!(doc_res.stats().total_sentences(), 1);
        assert_eq!(doc_res.stats().matched_sentences(), 1);
        assert_eq!(doc_res.stats().total_matches(), 1);
        assert_eq!(doc_res.stats().per_pattern_matches(), &[1, 0]);

        // E502 max_steps guard
        let err_steps = SemgrexPattern::compile_with_options(
            "{} >> {} >> {} >> {}",
            SemgrexOptions::new().with_max_steps(5),
        )
        .unwrap()
        .find_sentence(s2)
        .unwrap_err();
        assert_eq!(err_steps.code(), "E502");

        // E501 parse rejections
        let bad_patterns = [
            "",
            "@ {}",
            "{} @ {}",
            "{} , {}",
            "{} ,, {}",
            "{} $ {}",
            "{} >nsubj@unknown {}",
            "{} >>nsubj=edge {}",
            "{} !> {}=new_under_neg",
            "{word:/^(?!Hers).*$/}",
            "{unknown_attr:foo}",
            "{} > [ {word:a} {word:b} ]",
            "{}=a :: uniq missing_key",
        ];
        for bad in bad_patterns {
            let err = SemgrexPattern::compile(bad)
                .expect_err(&format!("expected E501 for Semgrex pattern: {bad}"));
            assert_eq!(err.code(), "E501", "wrong code for Semgrex pattern: {bad}");
            assert!(!err.to_string().contains("DD:"));
        }
    }
}
