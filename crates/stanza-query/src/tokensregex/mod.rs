//! Pure-Rust Stanford CoreNLP TokensRegex engine over layer-2 documents and sentences.
//!
//! Provides both reusable compiled objects ([`TokensRegexPattern`], [`TokensRegexMatcher`])
//! and convenience entry points ([`process_doc`], [`process_doc_with_options`]) matching
//! `stanza.server.tokensregex.process_doc`.

// DD:DQ-174 — Exposes immutable Send + Sync TokensRegexPattern with strict E501 syntax validation.
// DD:DQ-175 — Operates over regular Sentence::words() via SentenceView with typed results and max_steps E502 guard.
// DD:DQ-176 — Provides TokensRegexOptions builder and dual compiled-object plus process_doc public APIs.
// DD:DQ-184 — Verifies CoreNLP parity offline via embedded golden fixtures without any JVM dependency.
// DD:DQ-185 — Implements 0-based half-open [begin, end) spans, filter=false default, six numeric comparators, and special predicates.

mod engine;
mod parser;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::{Document, Sentence};
use stanza_resf_infra::{Result, StanzaError};

use crate::attr::SentenceView;

use engine::{Program, RawMatch};

/// Default backtracking step limit per match attempt before returning `E502`.
pub const DEFAULT_MAX_STEPS: usize = 100_000;

/// Configuration options for compiling and executing TokensRegex patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokensRegexOptions {
    case_insensitive: bool,
    filter: bool,
    max_steps: usize,
}

impl Default for TokensRegexOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TokensRegexOptions {
    /// Creates default options (`case_insensitive = false`, `filter = false`,
    /// `max_steps = DEFAULT_MAX_STEPS`).
    pub const fn new() -> Self {
        Self {
            case_insensitive: false,
            filter: false,
            max_steps: DEFAULT_MAX_STEPS,
        }
    }

    /// Enables or disables case-insensitive matching for literals and regexes.
    pub const fn with_case_insensitive(mut self, enabled: bool) -> Self {
        self.case_insensitive = enabled;
        self
    }

    /// When `true`, matches only sentences where the pattern matches the entire sentence
    /// (matching CoreNLP's `filter=true` mode).
    pub const fn with_filter(mut self, enabled: bool) -> Self {
        self.filter = enabled;
        self
    }

    /// Sets the maximum backtracking steps allowed per match attempt before raising `E502`.
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Returns whether case-insensitive matching is enabled.
    pub const fn is_case_insensitive(self) -> bool {
        self.case_insensitive
    }

    /// Returns whether full-sentence filter mode is enabled.
    pub const fn is_filter(self) -> bool {
        self.filter
    }

    /// Returns the configured backtracking step budget.
    pub const fn max_steps(self) -> usize {
        self.max_steps
    }
}

/// A single captured group within a [`TokensRegexMatch`].
///
/// Indices use 0-based half-open `[begin, end)` token coordinates over regular syntactic words.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokensRegexGroup {
    index: usize,
    name: Option<String>,
    text: String,
    begin: usize,
    end: usize,
}

impl TokensRegexGroup {
    /// Returns the 1-based capturing group number.
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Returns the optional group variable name (e.g., `"$num"` for `(?$num ...)`).
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns the joined surface text of the captured token span.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the 0-based inclusive start word index.
    pub const fn begin(&self) -> usize {
        self.begin
    }

    /// Returns the 0-based exclusive end word index.
    pub const fn end(&self) -> usize {
        self.end
    }
}

/// A single TokensRegex match within a sentence.
///
/// Coordinates `begin` and `end` use 0-based half-open `[begin, end)` regular word indices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokensRegexMatch {
    sentence_index: usize,
    pattern_index: usize,
    text: String,
    begin: usize,
    end: usize,
    groups: Vec<TokensRegexGroup>,
}

impl TokensRegexMatch {
    /// Returns the 0-based sentence index within the owning [`Document`].
    pub const fn sentence_index(&self) -> usize {
        self.sentence_index
    }

    /// Returns the 0-based pattern index within a multi-pattern query.
    pub const fn pattern_index(&self) -> usize {
        self.pattern_index
    }

    /// Returns the joined surface text of the matched span.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the 0-based inclusive start word index.
    pub const fn begin(&self) -> usize {
        self.begin
    }

    /// Returns the 0-based exclusive end word index.
    pub const fn end(&self) -> usize {
        self.end
    }

    /// Returns all populated capturing groups (1-based).
    pub fn groups(&self) -> &[TokensRegexGroup] {
        &self.groups
    }

    /// Looks up a capturing group by its 1-based index.
    pub fn group(&self, index: usize) -> Option<&TokensRegexGroup> {
        self.groups.iter().find(|g| g.index == index)
    }

    /// Looks up a named capturing group by name, accepting both `"$name"` and `"name"`.
    pub fn group_by_name(&self, name: &str) -> Option<&TokensRegexGroup> {
        let with_dollar = if name.starts_with('$') {
            None
        } else {
            Some(format!("${name}"))
        };
        self.groups.iter().find(|g| match g.name.as_deref() {
            Some(gname) => gname == name || with_dollar.as_deref() == Some(gname),
            None => false,
        })
    }
}

/// Aggregated TokensRegex matches for one sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokensRegexSentenceResult {
    sentence_index: usize,
    matched: bool,
    matches: Vec<TokensRegexMatch>,
    pattern_matches: Vec<Vec<TokensRegexMatch>>,
}

impl TokensRegexSentenceResult {
    /// Returns the 0-based sentence index within the document.
    pub const fn sentence_index(&self) -> usize {
        self.sentence_index
    }

    /// Returns `true` if at least one pattern matched this sentence.
    pub const fn is_matched(&self) -> bool {
        self.matched
    }

    /// Returns all matches across all patterns in deterministic pattern-then-span order.
    pub fn matches(&self) -> &[TokensRegexMatch] {
        &self.matches
    }

    /// Returns matches grouped by 0-based pattern index.
    pub fn pattern_matches(&self) -> &[Vec<TokensRegexMatch>] {
        &self.pattern_matches
    }
}

/// Aggregated TokensRegex matches for an entire [`Document`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokensRegexDocResult {
    sentences: Vec<TokensRegexSentenceResult>,
}

impl TokensRegexDocResult {
    /// Returns per-sentence match results in document order.
    pub fn sentences(&self) -> &[TokensRegexSentenceResult] {
        &self.sentences
    }

    /// Returns the total number of individual matches across all sentences.
    pub fn total_matches(&self) -> usize {
        self.sentences.iter().map(|s| s.matches.len()).sum()
    }

    /// Returns the number of sentences with at least one match.
    pub fn matched_sentence_count(&self) -> usize {
        self.sentences.iter().filter(|s| s.matched).count()
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline doctest to TokensRegexPattern.
/// Compiled token-sequence pattern matching word attributes, regexes, quantifiers, and groups.
///
/// # Errors
///
/// Compilation returns [`StanzaError::QueryParse`] (`E501`) on syntax errors or invalid regexes;
/// execution returns [`StanzaError::QueryExec`] (`E502`) when backtracking exceeds `max_steps`.
///
/// # Thread Safety
///
/// `TokensRegexPattern` is immutable, `Clone + Send + Sync`, and safe to share across threads.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Java CoreNLP `stanza.server.tokensregex` HTTP calls with an offline pure-Rust engine.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::CoNLL;
/// use stanza_resf_query::TokensRegexPattern;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let conllu = "1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_\n";
/// let doc = CoNLL::conll2doc(conllu)?;
/// let pat = TokensRegexPattern::compile("[{upos:NOUN}] [{upos:VERB}]")?;
/// assert_eq!(pat.find_doc(&doc)?.total_matches(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct TokensRegexPattern {
    source: String,
    options: TokensRegexOptions,
    program: Program,
}

impl TokensRegexPattern {
    /// Compiles a TokensRegex pattern using default [`TokensRegexOptions`].
    pub fn compile(pattern: &str) -> Result<Self> {
        Self::compile_with_options(pattern, TokensRegexOptions::new())
    }

    /// Compiles a TokensRegex pattern with explicit [`TokensRegexOptions`].
    pub fn compile_with_options(pattern: &str, options: TokensRegexOptions) -> Result<Self> {
        if options.max_steps == 0 {
            return Err(StanzaError::query_parse(
                "tokensregex",
                None,
                "TokensRegexOptions::max_steps must be greater than zero",
            ));
        }
        let parsed = parser::parse_pattern(pattern, options.case_insensitive)?;
        let program = Program::compile(&parsed.expr, parsed.groups);
        Ok(Self {
            source: pattern.to_string(),
            options,
            program,
        })
    }

    /// Returns the original pattern source string.
    pub fn pattern(&self) -> &str {
        &self.source
    }

    /// Returns the options used to compile this pattern.
    pub const fn options(&self) -> TokensRegexOptions {
        self.options
    }

    /// Returns `true` if this pattern matches the entire regular-word sequence of `sentence`.
    pub fn matches_full(&self, sentence: &Sentence) -> Result<bool> {
        let view = SentenceView::new(sentence);
        let found = self
            .program
            .match_at(&view, 0, true, self.options.max_steps)?;
        Ok(found.is_some())
    }

    /// Finds all leftmost, non-overlapping matches in `sentence` (or a single full-sentence
    /// match when [`TokensRegexOptions::is_filter`] is enabled).
    pub fn find_sentence(&self, sentence: &Sentence) -> Result<Vec<TokensRegexMatch>> {
        let view = SentenceView::new(sentence);
        self.find_in_view(&view, 0, 0)
    }

    /// Finds matches starting at every possible regular-word position, allowing overlaps.
    pub fn find_overlapping(&self, sentence: &Sentence) -> Result<Vec<TokensRegexMatch>> {
        let view = SentenceView::new(sentence);
        let len = view.regular_len();
        let mut out = Vec::new();
        for start in 0..=len {
            if let Some(raw) = self
                .program
                .match_at(&view, start, false, self.options.max_steps)?
                && (raw.end > raw.begin || start < len || len == 0)
            {
                out.push(self.materialize_match(&view, raw, 0, 0));
            }
        }
        Ok(out)
    }

    /// Runs this pattern across all sentences of `doc`.
    pub fn find_doc(&self, doc: &Document) -> Result<TokensRegexDocResult> {
        let mut sentences = Vec::with_capacity(doc.sentences().len());
        for (sent_idx, sentence) in doc.sentences().iter().enumerate() {
            let view = SentenceView::new(sentence);
            let matches = self.find_in_view(&view, sent_idx, 0)?;
            let matched = !matches.is_empty();
            sentences.push(TokensRegexSentenceResult {
                sentence_index: sent_idx,
                matched,
                pattern_matches: vec![matches.clone()],
                matches,
            });
        }
        Ok(TokensRegexDocResult { sentences })
    }

    fn find_in_view(
        &self,
        view: &SentenceView<'_>,
        sentence_index: usize,
        pattern_index: usize,
    ) -> Result<Vec<TokensRegexMatch>> {
        if self.options.filter {
            return match self
                .program
                .match_at(view, 0, true, self.options.max_steps)?
            {
                Some(raw) => Ok(vec![self.materialize_match(
                    view,
                    raw,
                    sentence_index,
                    pattern_index,
                )]),
                None => Ok(Vec::new()),
            };
        }

        let len = view.regular_len();
        let mut results = Vec::new();
        let mut pos = 0usize;
        while pos <= len {
            if let Some(raw) = self
                .program
                .match_at(view, pos, false, self.options.max_steps)?
            {
                let end = raw.end;
                let has_span = end > raw.begin;
                // Avoid emitting a spurious trailing zero-width match past the last token
                // when the sentence is non-empty and we already advanced past all words.
                if has_span || pos < len || (len == 0 && results.is_empty()) {
                    results.push(self.materialize_match(view, raw, sentence_index, pattern_index));
                }
                if end > pos {
                    pos = end;
                } else {
                    pos += 1;
                }
            } else {
                pos += 1;
            }
        }
        Ok(results)
    }

    fn materialize_match(
        &self,
        view: &SentenceView<'_>,
        raw: RawMatch,
        sentence_index: usize,
        pattern_index: usize,
    ) -> TokensRegexMatch {
        let text = view.join_span_text(raw.begin, raw.end);
        let mut groups = Vec::new();
        for (slot, meta) in self.program.groups().iter().enumerate() {
            if let Some((g_begin, g_end)) = raw.group_ranges.get(slot).copied().flatten() {
                groups.push(TokensRegexGroup {
                    index: meta.index,
                    name: meta.name.clone(),
                    text: view.join_span_text(g_begin, g_end),
                    begin: g_begin,
                    end: g_end,
                });
            }
        }
        TokensRegexMatch {
            sentence_index,
            pattern_index,
            text,
            begin: raw.begin,
            end: raw.end,
            groups,
        }
    }
}

/// Multi-pattern compiled TokensRegex executor.
#[derive(Debug, Clone)]
pub struct TokensRegexMatcher {
    patterns: Vec<TokensRegexPattern>,
    options: TokensRegexOptions,
}

impl TokensRegexMatcher {
    /// Compiles multiple TokensRegex patterns using default [`TokensRegexOptions`].
    pub fn compile_all<S: AsRef<str>>(patterns: &[S]) -> Result<Self> {
        Self::compile_all_with_options(patterns, TokensRegexOptions::new())
    }

    /// Compiles multiple TokensRegex patterns with shared [`TokensRegexOptions`].
    pub fn compile_all_with_options<S: AsRef<str>>(
        patterns: &[S],
        options: TokensRegexOptions,
    ) -> Result<Self> {
        let mut compiled = Vec::with_capacity(patterns.len());
        for pat in patterns {
            compiled.push(TokensRegexPattern::compile_with_options(
                pat.as_ref(),
                options,
            )?);
        }
        Ok(Self {
            patterns: compiled,
            options,
        })
    }

    /// Returns the compiled patterns in registration order.
    pub fn patterns(&self) -> &[TokensRegexPattern] {
        &self.patterns
    }

    /// Returns the options used by this matcher.
    pub const fn options(&self) -> TokensRegexOptions {
        self.options
    }

    /// Evaluates all compiled patterns against a single [`Sentence`].
    pub fn process_sentence(&self, sentence: &Sentence) -> Result<TokensRegexSentenceResult> {
        self.process_sentence_at(sentence, 0)
    }

    /// Evaluates all compiled patterns across every sentence of `doc`.
    pub fn process_doc(&self, doc: &Document) -> Result<TokensRegexDocResult> {
        let mut sentences = Vec::with_capacity(doc.sentences().len());
        for (sent_idx, sentence) in doc.sentences().iter().enumerate() {
            sentences.push(self.process_sentence_at(sentence, sent_idx)?);
        }
        Ok(TokensRegexDocResult { sentences })
    }

    fn process_sentence_at(
        &self,
        sentence: &Sentence,
        sentence_index: usize,
    ) -> Result<TokensRegexSentenceResult> {
        let view = SentenceView::new(sentence);
        let mut all_matches = Vec::new();
        let mut per_pattern = Vec::with_capacity(self.patterns.len());
        for (pat_idx, pat) in self.patterns.iter().enumerate() {
            let found = pat.find_in_view(&view, sentence_index, pat_idx)?;
            all_matches.extend(found.iter().cloned());
            per_pattern.push(found);
        }
        let matched = !all_matches.is_empty();
        Ok(TokensRegexSentenceResult {
            sentence_index,
            matched,
            matches: all_matches,
            pattern_matches: per_pattern,
        })
    }
}

/// Convenience entry point matching Python `stanza.server.tokensregex.process_doc`.
pub fn process_doc<S: AsRef<str>>(doc: &Document, patterns: &[S]) -> Result<TokensRegexDocResult> {
    process_doc_with_options(doc, patterns, TokensRegexOptions::new())
}

/// Convenience entry point matching `tokensregex::process_doc` with explicit [`TokensRegexOptions`].
pub fn process_doc_with_options<S: AsRef<str>>(
    doc: &Document,
    patterns: &[S],
    options: TokensRegexOptions,
) -> Result<TokensRegexDocResult> {
    let matcher = TokensRegexMatcher::compile_all_with_options(patterns, options)?;
    matcher.process_doc(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::CoNLL;

    fn assert_send_sync<T: Send + Sync>() {}

    const GOLDEN_S1_CONLLU: &str = "\
# text = Unban Mox Opal!
1\tUnban\tunban\tVERB\tVB\tMood=Imp|VerbForm=Fin\t0\troot\t_\tstart_char=0|end_char=5|ner=O
2\tMox\tMox\tPROPN\tNNP\tNumber=Sing\t3\tcompound\t_\tstart_char=6|end_char=9|ner=O
3\tOpal\tOpal\tPROPN\tNNP\tNumber=Sing\t1\tobj\t_\tSpaceAfter=No|start_char=10|end_char=14|ner=GEM
4\t!\t!\tPUNCT\t.\t_\t1\tpunct\t_\tSpaceAfter=No|start_char=14|end_char=15|ner=O
";

    const GOLDEN_S2_CONLLU: &str = "\
# text = John bought 3 red apples and 12 blue berries.
1\tJohn\tJohn\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\tstart_char=0|end_char=4|ner=PERSON
2\tbought\tbuy\tVERB\tVBD\tTense=Past\t0\troot\t_\tstart_char=5|end_char=11|ner=O
3\t3\t3\tNUM\tCD\tNumType=Card\t5\tnummod\t_\tstart_char=12|end_char=13|ner=NUMBER
4\tred\tred\tADJ\tJJ\tDegree=Pos\t5\tamod\t_\tstart_char=14|end_char=17|ner=O
5\tapples\tapple\tNOUN\tNNS\tNumber=Plur\t2\tobj\t_\tstart_char=18|end_char=24|ner=O
6\tand\tand\tCCONJ\tCC\t_\t9\tcc\t_\tstart_char=25|end_char=28|ner=O
7\t12\t12\tNUM\tCD\tNumType=Card\t9\tnummod\t_\tstart_char=29|end_char=31|ner=NUMBER
8\tblue\tblue\tADJ\tJJ\tDegree=Pos\t9\tamod\t_\tstart_char=32|end_char=36|ner=O
9\tberries\tberry\tNOUN\tNNS\tNumber=Plur\t5\tconj\t_\tSpaceAfter=No|start_char=37|end_char=44|ner=O
10\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\tSpaceAfter=No|start_char=44|end_char=45|ner=O
";

    #[test]
    fn tokensregex_public_types_are_send_and_sync() {
        assert_send_sync::<TokensRegexOptions>();
        assert_send_sync::<TokensRegexGroup>();
        assert_send_sync::<TokensRegexMatch>();
        assert_send_sync::<TokensRegexSentenceResult>();
        assert_send_sync::<TokensRegexDocResult>();
        assert_send_sync::<TokensRegexPattern>();
        assert_send_sync::<TokensRegexMatcher>();
    }

    #[test]
    fn corenlp_golden_parity_suite() {
        let doc1 = CoNLL::conll2doc(GOLDEN_S1_CONLLU).unwrap();
        let s1 = &doc1.sentences()[0];
        let doc2 = CoNLL::conll2doc(GOLDEN_S2_CONLLU).unwrap();
        let s2 = &doc2.sentences()[0];

        // 1. s1_lit: "Opal" -> [2, 3) text="Opal", matches_full=false
        let p = TokensRegexPattern::compile("Opal").unwrap();
        assert!(!p.matches_full(s1).unwrap());
        let m = p.find_sentence(s1).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].begin(), m[0].end(), m[0].text()), (2, 3, "Opal"));

        // 2. s1_ner: "[ner: GEM]" -> [2, 3) text="Opal"
        let p = TokensRegexPattern::compile("[ner: GEM]").unwrap();
        let m = p.find_sentence(s1).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].begin(), m[0].end(), m[0].text()), (2, 3, "Opal"));

        // 3. s1_regex_partial: "/Op/" -> 0 matches (CoreNLP full-match default)
        let p = TokensRegexPattern::compile("/Op/").unwrap();
        assert!(p.find_sentence(s1).unwrap().is_empty());

        // 4. s1_regex_full: "/Op.*/" -> [2, 3) text="Opal"
        let p = TokensRegexPattern::compile("/Op.*/").unwrap();
        let m = p.find_sentence(s1).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].begin(), m[0].end(), m[0].text()), (2, 3, "Opal"));

        // 5. s1_nospace_offsets: "Opal /!/" -> [2, 4) text="Opal!"
        let p = TokensRegexPattern::compile("Opal /!/").unwrap();
        let m = p.find_sentence(s1).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].begin(), m[0].end(), m[0].text()), (2, 4, "Opal!"));

        // 6. s1_conj_neg: "[{cpos:PROPN} & !{word:Mox}]" -> [2, 3) text="Opal"
        let p = TokensRegexPattern::compile("[{cpos:PROPN} & !{word:Mox}]").unwrap();
        let m = p.find_sentence(s1).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].begin(), m[0].end(), m[0].text()), (2, 3, "Opal"));

        // 7. s2_num_groups: "(?$num [word>=3]) ([pos:JJ]) ([pos:NNS])"
        let p = TokensRegexPattern::compile("(?$num [word>=3]) ([pos:JJ]) ([pos:NNS])").unwrap();
        let m = p.find_sentence(s2).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(
            (m[0].begin(), m[0].end(), m[0].text()),
            (2, 5, "3 red apples")
        );
        let g1 = m[0].group(1).unwrap();
        assert_eq!(g1.name(), Some("$num"));
        assert_eq!((g1.begin(), g1.end(), g1.text()), (2, 3, "3"));
        assert_eq!(m[0].group_by_name("num").unwrap().text(), "3");
        assert_eq!(m[0].group_by_name("$num").unwrap().text(), "3");
        assert_eq!(m[0].group(2).unwrap().text(), "red");
        assert_eq!(m[0].group(3).unwrap().text(), "apples");

        assert_eq!(
            (m[1].begin(), m[1].end(), m[1].text()),
            (6, 9, "12 blue berries")
        );
        assert_eq!(m[1].group_by_name("$num").unwrap().text(), "12");
        assert_eq!(m[1].group(2).unwrap().text(), "blue");
        assert_eq!(m[1].group(3).unwrap().text(), "berries");

        // 8. s2_num_gt5: "[word>5] [pos:JJ] [pos:NNS]" -> [6, 9) text="12 blue berries"
        let p = TokensRegexPattern::compile("[word>5] [pos:JJ] [pos:NNS]").unwrap();
        let m = p.find_sentence(s2).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(
            (m[0].begin(), m[0].end(), m[0].text()),
            (6, 9, "12 blue berries")
        );

        // 9. s2_anchor_full: "^ [ner:PERSON] []+ /\./ $" -> matches_full=true, [0, 10)
        let p = TokensRegexPattern::compile(r"^ [ner:PERSON] []+ /\./ $").unwrap();
        assert!(p.matches_full(s2).unwrap());
        let m = p.find_sentence(s2).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(
            (m[0].begin(), m[0].end(), m[0].text()),
            (0, 10, "John bought 3 red apples and 12 blue berries.")
        );

        // 10. s1_nospace_no_offsets: without char offsets, tokens join with " "
        let no_off_conllu = "\
1\tOpal\tOpal\tPROPN\tNNP\t_\t0\troot\t_\t_
2\t!\t!\tPUNCT\t.\t_\t1\tpunct\t_\t_
";
        let no_off_doc = CoNLL::conll2doc(no_off_conllu).unwrap();
        let p = TokensRegexPattern::compile("Opal /!/").unwrap();
        let m = p.find_sentence(&no_off_doc.sentences()[0]).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].begin(), m[0].end(), m[0].text()), (0, 2, "Opal !"));
    }

    #[test]
    fn quantifiers_greedy_reluctant_overlapping_and_filter_mode() {
        let doc = CoNLL::conll2doc(GOLDEN_S2_CONLLU).unwrap();
        let sent = &doc.sentences()[0];

        let greedy = TokensRegexPattern::compile("[]+ [pos:NNS]").unwrap();
        let gm = greedy.find_sentence(sent).unwrap();
        assert_eq!(gm.len(), 1);
        assert_eq!((gm[0].begin(), gm[0].end()), (0, 9));

        let reluctant = TokensRegexPattern::compile("[]+? [pos:NNS]").unwrap();
        let rm = reluctant.find_sentence(sent).unwrap();
        assert_eq!(rm.len(), 2);
        assert_eq!((rm[0].begin(), rm[0].end()), (0, 5));
        assert_eq!((rm[1].begin(), rm[1].end()), (5, 9));

        let bounded = TokensRegexPattern::compile("[pos:CD] []{1,2}").unwrap();
        let bm = bounded.find_sentence(sent).unwrap();
        assert_eq!(bm.len(), 2);
        assert_eq!(bm[0].text(), "3 red apples");
        assert_eq!(bm[1].text(), "12 blue berries");

        let overlap = TokensRegexPattern::compile("[] []").unwrap();
        let ov = overlap.find_overlapping(sent).unwrap();
        assert_eq!(ov.len(), 9);

        let filter_res = process_doc_with_options(
            &doc,
            &["[ner:PERSON] []+"],
            TokensRegexOptions::new().with_filter(true),
        )
        .unwrap();
        assert!(filter_res.sentences()[0].is_matched());
        assert_eq!(filter_res.total_matches(), 1);

        let filter_miss = process_doc_with_options(
            &doc,
            &["[ner:PERSON]"],
            TokensRegexOptions::new().with_filter(true),
        )
        .unwrap();
        assert!(!filter_miss.sentences()[0].is_matched());
        assert_eq!(filter_miss.total_matches(), 0);
    }

    #[test]
    fn special_predicates_case_insensitivity_and_empty_words_exclusion() {
        let conllu = "\
# text = Sue likes coffee and Bill tea.
1\tSue\tSue\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t2:nsubj\t_
2\tlikes\tlike\tVERB\tVBZ\t_\t0\troot\t0:root\t_
3\tcoffee\tcoffee\tNOUN\tNN\t_\t2\tobj\t2:obj\t_
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t5.1:cc\t_
5\tBill\tBill\tPROPN\tNNP\t_\t2\tconj\t5.1:nsubj\t_
5.1\tlikes\tlike\tVERB\tVBZ\t_\t_\t_\t2:conj:and\tCopyOf=2
6\ttea\ttea\tNOUN\tNN\t_\t5\torphan\t5.1:obj\t_
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t2:punct\t_
";
        let doc = CoNLL::conll2doc(conllu).unwrap();
        // Empty word 5.1 ("likes") must NOT be matched by TokensRegex.
        let res = process_doc(&doc, &["likes"]).unwrap();
        assert_eq!(res.total_matches(), 1);
        assert_eq!(res.sentences()[0].matches()[0].begin(), 1);

        // Special predicates ::EXISTS and ::IS_NIL
        let has_feats = TokensRegexPattern::compile("[feats::EXISTS]").unwrap();
        let hf = has_feats.find_sentence(&doc.sentences()[0]).unwrap();
        assert_eq!(hf.len(), 1);
        assert_eq!(hf[0].text(), "Sue");

        let no_feats = TokensRegexPattern::compile("[feats::IS_NIL & cpos:VERB]").unwrap();
        let nf = no_feats.find_sentence(&doc.sentences()[0]).unwrap();
        assert_eq!(nf.len(), 1);
        assert_eq!(nf[0].text(), "likes");

        // Case-insensitive option and inline /i flag
        let ci_doc = process_doc_with_options(
            &doc,
            &["sue"],
            TokensRegexOptions::new().with_case_insensitive(true),
        )
        .unwrap();
        assert_eq!(ci_doc.total_matches(), 1);

        let inline_ci = TokensRegexPattern::compile("/bill/i").unwrap();
        assert_eq!(
            inline_ci.find_sentence(&doc.sentences()[0]).unwrap().len(),
            1
        );
    }

    #[test]
    fn zero_width_repetition_terminates_and_max_steps_guard_returns_e502() {
        let doc = CoNLL::conll2doc(GOLDEN_S2_CONLLU).unwrap();
        let sent = &doc.sentences()[0];

        // Zero-width inner pattern under `*` must terminate cleanly without infinite looping.
        let zw = TokensRegexPattern::compile("(?:[pos:NONEXISTENT]?)* [word:John]").unwrap();
        let zm = zw.find_sentence(sent).unwrap();
        assert_eq!(zm.len(), 1);
        assert_eq!(zm[0].text(), "John");

        // Pathological nested quantifiers against a failing suffix must trigger E502.
        let evil = TokensRegexPattern::compile_with_options(
            "([]* []* []* []* []*) [word:NEVER_PRESENT]",
            TokensRegexOptions::new().with_max_steps(200),
        )
        .unwrap();
        let err = evil.find_sentence(sent).unwrap_err();
        assert_eq!(err.code(), "E502");
    }

    #[test]
    fn syntax_errors_lookaround_unknown_keys_and_java_extensions_return_e501() {
        let bad_cases = [
            "",
            "   ",
            "[unknown_attr:foo]",
            "[word:foo",
            "(word",
            "\"unterminated",
            "/unterminated",
            "/foo/z",
            "[word:/^(?!foo).*$/]",
            r"[word:/(\w+)\1/]",
            "[]{3,1}",
            "^*",
            "{{ expr }}",
            "Opal ==> &annotate({ ner=\"GEM\" })",
            "(?m){1,3} /foo/",
            "$UNBOUND_VAR",
            r"(Opal) \1",
            "[word::CUSTOM_JAVA_PRED]",
            "[{}]",
        ];

        for bad in bad_cases {
            let err = TokensRegexPattern::compile(bad)
                .expect_err(&format!("expected E501 parse error for pattern: {bad}"));
            assert_eq!(err.code(), "E501", "wrong error code for pattern: {bad}");
            assert!(!err.to_string().contains("DD:"));
        }
    }

    #[test]
    fn non_capturing_group_and_sequence_conjunction_and_multi_pattern_matcher() {
        let doc = CoNLL::conll2doc(GOLDEN_S2_CONLLU).unwrap();
        let sent = &doc.sentences()[0];

        // Non-capturing group does not consume group index 1.
        let pat = TokensRegexPattern::compile("(?:[pos:JJ]) ([pos:NNS])").unwrap();
        let m = pat.find_sentence(sent).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].groups().len(), 1);
        assert_eq!(m[0].group(1).unwrap().text(), "apples");

        // Sequence conjunction `&` requires both sides to match the identical span.
        let conj = TokensRegexPattern::compile("([pos:JJ] [pos:NNS]) & ([word:blue] [])").unwrap();
        let cm = conj.find_sentence(sent).unwrap();
        assert_eq!(cm.len(), 1);
        assert_eq!(cm[0].text(), "blue berries");

        // Multi-pattern matcher preserves pattern indices and total counts.
        let matcher = TokensRegexMatcher::compile_all(&["[ner:PERSON]", "[word::IS_NUM]"]).unwrap();
        let res = matcher.process_doc(&doc).unwrap();
        assert_eq!(res.matched_sentence_count(), 1);
        assert_eq!(res.total_matches(), 3);
        assert_eq!(res.sentences()[0].pattern_matches()[0].len(), 1);
        assert_eq!(res.sentences()[0].pattern_matches()[1].len(), 2);
    }
}
