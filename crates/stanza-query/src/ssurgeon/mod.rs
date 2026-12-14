//! Pure-Rust Stanford CoreNLP Ssurgeon dependency graph rewriting engine.
//!
//! Combines compiled [`SemgrexPattern`] matchers with typed [`SsurgeonEdit`] sequences to
//! rewrite dependency graphs transactionally and write results back to layer-2 [`Sentence`]
//! instances using only layer-2 public APIs.

// DD:DQ-180 — Exposes immutable Send + Sync SsurgeonPattern, SsurgeonRuleSet, and 18-variant SsurgeonEdit AST.
// DD:DQ-181 — Guarantees transactional sentence write-back, max_iterations E502 guard, and continuous ID renumbering.
// DD:DQ-182 — Exposes SsurgeonOptions, SsurgeonSentenceReport, SsurgeonDocResult, and dual compiled/process_doc surfaces.
// DD:DQ-184 — Verifies CoreNLP parity offline via embedded golden fixtures without any JVM dependency.

mod edit;
mod engine;
mod parser;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::{Document, Sentence, ValidationLevel, ValidationOptions, validate_sentence};
use stanza_resf_infra::{Result, StanzaError};

use crate::semgrex::{
    DEFAULT_MAX_STEPS as DEFAULT_SEMGREX_STEPS, DependencyGraph, GraphViewMode, SemgrexOptions,
    SemgrexPattern,
};

pub use edit::{AddNodePrototype, AddPosition, SplitPiece, SsurgeonEdit};
pub use parser::parse_ssurgeon_edits;

/// Default maximum rewrite iterations per rule on a single sentence before raising `E502`.
pub const DEFAULT_MAX_ITERATIONS: usize = 1_000;

/// Configuration options controlling Ssurgeon compilation and execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SsurgeonOptions {
    graph_mode: GraphViewMode,
    max_iterations: usize,
    max_semgrex_steps: usize,
    validate_after_edit: bool,
    add_missing_text: bool,
}

impl Default for SsurgeonOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl SsurgeonOptions {
    /// Creates default options (`graph_mode = GraphViewMode::Basic`,
    /// `max_iterations = DEFAULT_MAX_ITERATIONS`, `max_semgrex_steps = 200_000`,
    /// `validate_after_edit = false`, `add_missing_text = false`).
    pub const fn new() -> Self {
        Self {
            graph_mode: GraphViewMode::Basic,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            max_semgrex_steps: DEFAULT_SEMGREX_STEPS,
            validate_after_edit: false,
            add_missing_text: false,
        }
    }

    /// Sets the dependency graph view mode (`Basic`, `Enhanced`, or `Auto`).
    pub const fn with_graph_mode(mut self, mode: GraphViewMode) -> Self {
        self.graph_mode = mode;
        self
    }

    /// Sets the maximum rewrite iterations per rule before raising `E502`.
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the backtracking step limit forwarded to the underlying Semgrex matcher.
    pub const fn with_max_semgrex_steps(mut self, max_steps: usize) -> Self {
        self.max_semgrex_steps = max_steps;
        self
    }

    /// When `true`, runs layer-2 [`validate_sentence`] at [`ValidationLevel::Level2`] after
    /// rewriting each modified sentence and aborts with `E502` if structural errors remain.
    pub const fn with_validate_after_edit(mut self, enabled: bool) -> Self {
        self.validate_after_edit = enabled;
        self
    }

    /// When `true`, inserts a `# text = ...` comment if the rewritten sentence did not have one.
    pub const fn with_add_missing_text(mut self, enabled: bool) -> Self {
        self.add_missing_text = enabled;
        self
    }

    /// Returns the configured [`GraphViewMode`].
    pub const fn graph_mode(self) -> GraphViewMode {
        self.graph_mode
    }

    /// Returns the maximum rewrite iteration budget per rule.
    pub const fn max_iterations(self) -> usize {
        self.max_iterations
    }

    /// Returns the Semgrex backtracking step budget.
    pub const fn max_semgrex_steps(self) -> usize {
        self.max_semgrex_steps
    }

    /// Returns whether post-edit UD Level 2 validation is enabled.
    pub const fn validate_after_edit(self) -> bool {
        self.validate_after_edit
    }

    /// Returns whether missing `# text` comments are synthesized on rewritten sentences.
    pub const fn add_missing_text(self) -> bool {
        self.add_missing_text
    }
}

/// Uncompiled Ssurgeon rule specification matching Python `stanza.server.ssurgeon.SsurgeonEdit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SsurgeonRuleSpec {
    semgrex_pattern: String,
    edits: Vec<String>,
    id: Option<String>,
    notes: Option<String>,
    language: Option<String>,
}

impl SsurgeonRuleSpec {
    /// Creates a new rule specification from a Semgrex pattern and edit command strings.
    pub fn new<S: Into<String>>(
        semgrex_pattern: impl Into<String>,
        edits: impl IntoIterator<Item = S>,
    ) -> Self {
        Self {
            semgrex_pattern: semgrex_pattern.into(),
            edits: edits.into_iter().map(Into::into).collect(),
            id: None,
            notes: None,
            language: None,
        }
    }

    /// Attaches an optional rule identifier (`uid`).
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Attaches optional descriptive notes.
    pub fn with_notes(mut self, notes: impl Into<String>) -> Self {
        self.notes = Some(notes.into());
        self
    }

    /// Attaches an optional language label (e.g., `"UniversalEnglish"`).
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Returns the Semgrex pattern string.
    pub fn semgrex_pattern(&self) -> &str {
        &self.semgrex_pattern
    }

    /// Returns the raw edit command lines.
    pub fn edits(&self) -> &[String] {
        &self.edits
    }

    /// Returns the optional rule identifier.
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Returns the optional rule notes.
    pub fn notes(&self) -> Option<&str> {
        self.notes.as_deref()
    }

    /// Returns the optional rule language metadata.
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline doctest to SsurgeonPattern.
/// Compiled dependency-graph rewriting rule pairing a [`SemgrexPattern`] with typed edit actions.
///
/// # Errors
///
/// Compilation returns [`StanzaError::QueryParse`] (`E501`) on invalid Semgrex or edit syntax;
/// application returns [`StanzaError::QueryExec`] (`E502`) on invalid node bindings or exceeded
/// iteration limits.
///
/// # Thread Safety
///
/// `SsurgeonPattern` is immutable, `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Java CoreNLP `stanza.server.ssurgeon` with a pure-Rust offline rewriter.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::CoNLL;
/// use stanza_resf_query::SsurgeonPattern;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let conllu = "1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_\n";
/// let doc = CoNLL::conll2doc(conllu)?;
/// let rule = SsurgeonPattern::compile(
///     "{upos:NOUN}=n",
///     &["editNode -node n -lemma feline"],
/// )?;
/// let res = rule.apply_doc(&doc)?;
/// assert_eq!(res.document().sentences()[0].words().next().and_then(|w| w.lemma()), Some("feline"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct SsurgeonPattern {
    id: Option<String>,
    notes: Option<String>,
    language: Option<String>,
    semgrex: SemgrexPattern,
    edits: Vec<SsurgeonEdit>,
    options: SsurgeonOptions,
}

impl SsurgeonPattern {
    /// Compiles a single Ssurgeon rule using default [`SsurgeonOptions`].
    pub fn compile<S: AsRef<str>>(semgrex_pattern: &str, edit_lines: &[S]) -> Result<Self> {
        Self::compile_with_options(semgrex_pattern, edit_lines, SsurgeonOptions::new())
    }

    /// Compiles a single Ssurgeon rule with explicit [`SsurgeonOptions`].
    pub fn compile_with_options<S: AsRef<str>>(
        semgrex_pattern: &str,
        edit_lines: &[S],
        options: SsurgeonOptions,
    ) -> Result<Self> {
        let spec = SsurgeonRuleSpec::new(
            semgrex_pattern,
            edit_lines.iter().map(|s| s.as_ref().to_string()),
        );
        Self::compile_spec(&spec, options)
    }

    /// Compiles a [`SsurgeonRuleSpec`] with explicit [`SsurgeonOptions`].
    pub fn compile_spec(spec: &SsurgeonRuleSpec, options: SsurgeonOptions) -> Result<Self> {
        if options.max_iterations == 0 {
            return Err(StanzaError::query_parse(
                "ssurgeon",
                None,
                "SsurgeonOptions::max_iterations must be greater than zero",
            ));
        }
        if spec.edits.is_empty() {
            return Err(StanzaError::query_parse(
                "ssurgeon",
                Some(1),
                "Ssurgeon rule must contain at least one edit operation",
            ));
        }
        let semgrex_opts = SemgrexOptions::new()
            .with_graph_mode(options.graph_mode)
            .with_max_steps(options.max_semgrex_steps);
        let semgrex = SemgrexPattern::compile_with_options(&spec.semgrex_pattern, semgrex_opts)?;

        let mut known_edges = semgrex.known_edges().clone();
        let mut edits = Vec::with_capacity(spec.edits.len());
        for line in &spec.edits {
            edits.push(parser::parse_edit_line(line, &mut known_edges)?);
        }

        Ok(Self {
            id: spec.id.clone(),
            notes: spec.notes.clone(),
            language: spec.language.clone(),
            semgrex,
            edits,
            options,
        })
    }

    /// Returns the optional rule identifier.
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Returns the optional rule notes.
    pub fn notes(&self) -> Option<&str> {
        self.notes.as_deref()
    }

    /// Returns the optional rule language metadata.
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    /// Returns the compiled [`SemgrexPattern`].
    pub const fn semgrex(&self) -> &SemgrexPattern {
        &self.semgrex
    }

    /// Returns the compiled [`SsurgeonEdit`] sequence.
    pub fn edits(&self) -> &[SsurgeonEdit] {
        &self.edits
    }

    /// Returns the options used to compile this rule.
    pub const fn options(&self) -> SsurgeonOptions {
        self.options
    }

    /// Applies this rule to a cloned copy of `sentence`, returning the rewritten sentence and report.
    pub fn apply_sentence(
        &self,
        sentence: &Sentence,
    ) -> Result<(Sentence, SsurgeonSentenceReport)> {
        let mut cloned = sentence.clone();
        let report = self.apply_sentence_in_place(&mut cloned)?;
        Ok((cloned, report))
    }

    /// Applies this rule transactionally in-place to `sentence`.
    ///
    /// On any runtime or post-edit validation error (`E502`), `sentence` remains completely unmodified.
    pub fn apply_sentence_in_place(
        &self,
        sentence: &mut Sentence,
    ) -> Result<SsurgeonSentenceReport> {
        apply_rules_to_sentence(std::slice::from_ref(self), sentence, 0, self.options)
    }

    /// Applies this rule to a cloned copy of `doc`, returning the rewritten document and report.
    pub fn apply_doc(&self, doc: &Document) -> Result<SsurgeonDocResult> {
        let mut out_doc = doc.clone();
        let mut reports = Vec::with_capacity(out_doc.sentences().len());
        for (idx, sent) in out_doc.sentences_mut().iter_mut().enumerate() {
            reports.push(apply_rules_to_sentence(
                std::slice::from_ref(self),
                sent,
                idx,
                self.options,
            )?);
        }
        Ok(SsurgeonDocResult {
            document: out_doc,
            reports,
        })
    }
}

/// Ordered collection of compiled [`SsurgeonPattern`] rules applied sequentially.
#[derive(Debug, Clone)]
pub struct SsurgeonRuleSet {
    rules: Vec<SsurgeonPattern>,
    options: SsurgeonOptions,
}

impl SsurgeonRuleSet {
    /// Compiles all rule specifications using default [`SsurgeonOptions`].
    pub fn compile_all(specs: &[SsurgeonRuleSpec]) -> Result<Self> {
        Self::compile_all_with_options(specs, SsurgeonOptions::new())
    }

    /// Compiles all rule specifications with shared [`SsurgeonOptions`].
    pub fn compile_all_with_options(
        specs: &[SsurgeonRuleSpec],
        options: SsurgeonOptions,
    ) -> Result<Self> {
        let mut rules = Vec::with_capacity(specs.len());
        for spec in specs {
            rules.push(SsurgeonPattern::compile_spec(spec, options)?);
        }
        Ok(Self { rules, options })
    }

    /// Parses and compiles a multi-rule Ssurgeon text script.
    pub fn compile_script(script: &str, options: SsurgeonOptions) -> Result<Self> {
        let specs = parse_ssurgeon_edits(script)?;
        Self::compile_all_with_options(&specs, options)
    }

    /// Returns the compiled rules in execution order.
    pub fn rules(&self) -> &[SsurgeonPattern] {
        &self.rules
    }

    /// Returns the shared [`SsurgeonOptions`].
    pub const fn options(&self) -> SsurgeonOptions {
        self.options
    }

    /// Applies all rules sequentially to a cloned copy of `sentence`.
    pub fn apply_sentence(
        &self,
        sentence: &Sentence,
    ) -> Result<(Sentence, SsurgeonSentenceReport)> {
        let mut cloned = sentence.clone();
        let report = self.apply_sentence_in_place(&mut cloned)?;
        Ok((cloned, report))
    }

    /// Applies all rules sequentially and transactionally to `sentence` in place.
    ///
    /// If any rule raises `E502` (or post-edit validation fails), `sentence` is left untouched.
    pub fn apply_sentence_in_place(
        &self,
        sentence: &mut Sentence,
    ) -> Result<SsurgeonSentenceReport> {
        apply_rules_to_sentence(&self.rules, sentence, 0, self.options)
    }

    /// Applies all rules sequentially across every sentence of a cloned [`Document`].
    pub fn apply_doc(&self, doc: &Document) -> Result<SsurgeonDocResult> {
        let mut out_doc = doc.clone();
        let mut reports = Vec::with_capacity(out_doc.sentences().len());
        for (idx, sent) in out_doc.sentences_mut().iter_mut().enumerate() {
            reports.push(apply_rules_to_sentence(
                &self.rules,
                sent,
                idx,
                self.options,
            )?);
        }
        Ok(SsurgeonDocResult {
            document: out_doc,
            reports,
        })
    }
}

/// Execution diagnostics for a single rewritten [`Sentence`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SsurgeonSentenceReport {
    sentence_index: usize,
    changed: bool,
    iterations: usize,
    edits_applied: usize,
}

impl SsurgeonSentenceReport {
    /// Returns the 0-based sentence index.
    pub const fn sentence_index(&self) -> usize {
        self.sentence_index
    }

    /// Returns `true` if at least one edit mutated this sentence.
    pub const fn is_changed(&self) -> bool {
        self.changed
    }

    /// Returns the total number of rewrite iterations executed across all rules.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Returns the total number of individual edit operations that mutated the graph.
    pub const fn edits_applied(&self) -> usize {
        self.edits_applied
    }
}

/// Rewritten [`Document`] paired with per-sentence [`SsurgeonSentenceReport`] diagnostics.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SsurgeonDocResult {
    document: Document,
    reports: Vec<SsurgeonSentenceReport>,
}

impl SsurgeonDocResult {
    /// Borrows the rewritten [`Document`].
    pub const fn document(&self) -> &Document {
        &self.document
    }

    /// Consumes the result and returns the rewritten [`Document`].
    pub fn into_document(self) -> Document {
        self.document
    }

    /// Returns per-sentence execution reports in document order.
    pub fn reports(&self) -> &[SsurgeonSentenceReport] {
        &self.reports
    }

    /// Returns the count of sentences that were modified by at least one edit.
    pub fn changed_sentence_count(&self) -> usize {
        self.reports.iter().filter(|r| r.changed).count()
    }

    /// Returns the total count of individual edit operations applied across the document.
    pub fn total_edits_applied(&self) -> usize {
        self.reports.iter().map(|r| r.edits_applied).sum()
    }
}

/// Convenience entry point matching Python `stanza.server.ssurgeon.process_doc`, returning the
/// rewritten [`Document`].
pub fn process_doc(doc: &Document, rules: &[SsurgeonRuleSpec]) -> Result<Document> {
    let res = process_doc_with_options(doc, rules, SsurgeonOptions::new())?;
    Ok(res.into_document())
}

/// Convenience entry point returning both the rewritten [`Document`] and per-sentence reports.
pub fn process_doc_with_report(
    doc: &Document,
    rules: &[SsurgeonRuleSpec],
) -> Result<SsurgeonDocResult> {
    process_doc_with_options(doc, rules, SsurgeonOptions::new())
}

/// Convenience entry point executing `rules` against `doc` with explicit [`SsurgeonOptions`].
pub fn process_doc_with_options(
    doc: &Document,
    rules: &[SsurgeonRuleSpec],
    options: SsurgeonOptions,
) -> Result<SsurgeonDocResult> {
    let rule_set = SsurgeonRuleSet::compile_all_with_options(rules, options)?;
    rule_set.apply_doc(doc)
}

fn apply_rules_to_sentence(
    rules: &[SsurgeonPattern],
    sentence: &mut Sentence,
    sentence_index: usize,
    options: SsurgeonOptions,
) -> Result<SsurgeonSentenceReport> {
    // Work on a cloned DependencyGraph so any mid-execution E502 leaves `sentence` untouched.
    let mut working = DependencyGraph::from_sentence(sentence);
    let mut changed = false;
    let mut iterations = 0usize;
    let mut edits_applied = 0usize;

    for rule in rules {
        let outcome = engine::iterate_rule(
            rule,
            &mut working,
            options.graph_mode,
            options.max_iterations,
            options.max_semgrex_steps,
        )?;
        changed = changed || outcome.changed;
        iterations += outcome.iterations;
        edits_applied += outcome.edits_applied;
    }

    if changed {
        let candidate = working.to_sentence(sentence, options.add_missing_text)?;
        if options.validate_after_edit {
            let val_opts = ValidationOptions::new().with_max_level(ValidationLevel::Level2);
            let report = validate_sentence(&candidate, &val_opts);
            if !report.is_valid() {
                let first_msg = report
                    .issues()
                    .first()
                    .map(|i| format!("{}: {}", i.code(), i.message()))
                    .unwrap_or_else(|| "unknown validation error".to_string());
                return Err(StanzaError::query_exec(
                    "ssurgeon",
                    format!(
                        "rewritten sentence failed UD Level 2 validation ({} issue(s); first: {first_msg})",
                        report.issues().len()
                    ),
                ));
            }
        }
        *sentence = candidate;
    }

    Ok(SsurgeonSentenceReport {
        sentence_index,
        changed,
        iterations,
        edits_applied,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::{CoNLL, TokenId, WordId};

    fn assert_send_sync<T: Send + Sync>() {}

    const HERS_CONLLU: &str = "\
# sent_id = 271
# text = Hers is easy to clean.
1\tHers\thers\tPRON\tPRP\tGender=Fem|Number=Sing|Person=3|Poss=Yes|PronType=Prs\t3\tnsubj\t_\t_
2\tis\tbe\tAUX\tVBZ\tMood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin\t3\tcop\t_\t_
3\teasy\teasy\tADJ\tJJ\tDegree=Pos\t0\troot\t_\t_
4\tto\tto\tPART\tTO\t_\t5\tmark\t_\t_
5\tclean\tclean\tVERB\tVB\tVerbForm=Inf\t3\tcsubj\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t5\tpunct\t_\t_
";

    const JENNIFER_CONLLU: &str = "\
# text = Jennifer has lovely antennae.
# sent_id = 12
1\tJennifer\tJennifer\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\tner=S-PERSON
2\thas\thave\tVERB\tVBZ\tTense=Pres\t0\troot\t_\tner=O
3\tlovely\tlovely\tADJ\tJJ\tDegree=Pos\t4\tamod\t_\tner=O
4\tantennae\tantenna\tNOUN\tNNS\tNumber=Plur\t2\tobj\t_\tSpaceAfter=No|ner=O
5\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\tner=O
";

    const MWT_INPUT_CONLLU: &str = "\
# sent_id = 25
# text = It's good
1\tIt\tit\tPRON\tPRP\tNumber=Sing\t3\tnsubj\t_\tSpaceAfter=No
2\t's\tbe\tAUX\tVBZ\tTense=Pres\t3\tcop\t_\t_
3\tgood\tgood\tADJ\tJJ\tDegree=Pos\t0\troot\t_\t_
";

    #[test]
    fn ssurgeon_public_types_are_send_and_sync() {
        assert_send_sync::<AddPosition>();
        assert_send_sync::<SplitPiece>();
        assert_send_sync::<AddNodePrototype>();
        assert_send_sync::<SsurgeonEdit>();
        assert_send_sync::<SsurgeonOptions>();
        assert_send_sync::<SsurgeonRuleSpec>();
        assert_send_sync::<SsurgeonPattern>();
        assert_send_sync::<SsurgeonRuleSet>();
        assert_send_sync::<SsurgeonSentenceReport>();
        assert_send_sync::<SsurgeonDocResult>();
    }

    #[test]
    fn corenlp_golden_parity_all_six_scenarios() {
        // 1. relabelNamedEdge
        let doc = CoNLL::conll2doc(HERS_CONLLU).unwrap();
        let rule = SsurgeonPattern::compile_with_options(
            "{}=source >nsubj {} >csubj=bad {}",
            &["relabelNamedEdge -edge bad -reln advcl"],
            SsurgeonOptions::new().with_validate_after_edit(true),
        )
        .unwrap();
        let res = rule.apply_doc(&doc).unwrap();
        assert_eq!(res.changed_sentence_count(), 1);
        let words: Vec<_> = res.document().sentences()[0].words().collect();
        assert_eq!(words[4].deprel(), Some("advcl"));
        assert_eq!(words[4].head(), Some(3));

        // 2. addDep with -position -antennae and continuous 1-indexed renumbering
        let doc2 = CoNLL::conll2doc(JENNIFER_CONLLU).unwrap();
        let rule2 = SsurgeonPattern::compile_with_options(
            "{word:antennae}=antennae !> {word:blue}",
            &["addDep -gov antennae -reln amod -word blue -lemma blue -cpos ADJ -pos JJ -ner O -position -antennae -after \" \""],
            SsurgeonOptions::new().with_validate_after_edit(true),
        )
        .unwrap();
        let res2 = rule2.apply_doc(&doc2).unwrap();
        assert_eq!(res2.changed_sentence_count(), 1);
        let s2 = &res2.document().sentences()[0];
        let w2: Vec<_> = s2.words().collect();
        assert_eq!(w2.len(), 6);
        assert_eq!(w2[3].id(), WordId::Single(4));
        assert_eq!(w2[3].text(), "blue");
        assert_eq!(w2[3].head(), Some(5));
        assert_eq!(w2[3].deprel(), Some("amod"));
        assert_eq!(w2[2].head(), Some(5)); // lovely head shifted 4 -> 5
        assert_eq!(w2[4].id(), WordId::Single(5));
        assert_eq!(w2[4].text(), "antennae");
        assert_eq!(w2[5].id(), WordId::Single(6));
        assert!(
            s2.comments()
                .iter()
                .any(|c| c == "# text = Jennifer has lovely blue antennae.")
        );

        // 3. deleteLeaf on a leaf node renumbers remaining words 1..=4
        let rule3 = SsurgeonPattern::compile_with_options(
            "{word:lovely}=del",
            &["deleteLeaf -node del"],
            SsurgeonOptions::new().with_validate_after_edit(true),
        )
        .unwrap();
        let res3 = rule3.apply_doc(&doc2).unwrap();
        assert_eq!(res3.changed_sentence_count(), 1);
        let w3: Vec<_> = res3.document().sentences()[0].words().collect();
        assert_eq!(w3.len(), 4);
        assert_eq!(w3[2].id(), WordId::Single(3));
        assert_eq!(w3[2].text(), "antennae");
        assert_eq!(w3[2].head(), Some(2));
        assert_eq!(w3[3].id(), WordId::Single(4));

        // 4. deleteLeaf on a non-leaf node (`antennae` governs `lovely`) is a no-op
        let rule4 =
            SsurgeonPattern::compile("{word:antennae}=del", &["deleteLeaf -node del"]).unwrap();
        let res4 = rule4.apply_doc(&doc2).unwrap();
        assert_eq!(res4.changed_sentence_count(), 0);
        assert_eq!(res4.document().sentences()[0].word_count(), 5);

        // 5. combineMWT (with upstream CombineMWT.java:119 bug fixed -> changed == true)
        let doc_mwt = CoNLL::conll2doc(MWT_INPUT_CONLLU).unwrap();
        let rule5 = SsurgeonPattern::compile_with_options(
            "{word:It}=it . {word:/'s/}=s",
            &["combineMWT -node it -node s"],
            SsurgeonOptions::new().with_validate_after_edit(true),
        )
        .unwrap();
        let res5 = rule5.apply_doc(&doc_mwt).unwrap();
        assert_eq!(res5.changed_sentence_count(), 1);
        let toks5 = res5.document().sentences()[0].tokens();
        assert_eq!(toks5.len(), 2);
        assert_eq!(toks5[0].id(), TokenId::Range { start: 1, end: 2 });
        assert_eq!(toks5[0].text(), "It's");
        assert_eq!(toks5[0].spaces_after(), " ");

        // 6. editNode -updateMorphoFeatures / -removeMorphoFeatures
        let rule6 = SsurgeonPattern::compile(
            "{word:Hers}=w",
            &["editNode -node w -updateMorphoFeatures Case=Nom -removeMorphoFeatures Person"],
        )
        .unwrap();
        let res6 = rule6.apply_doc(&doc).unwrap();
        assert_eq!(res6.changed_sentence_count(), 1);
        let w6: Vec<_> = res6.document().sentences()[0].words().collect();
        let feats6 = w6[0].feats().unwrap();
        assert!(feats6.contains("Case=Nom"));
        assert!(!feats6.contains("Person="));
    }

    #[test]
    fn additional_operations_script_parser_and_empty_words_preservation() {
        // Script parser + setRoots
        let script = "\
# Fix missing root
{}=root !< {}
setRoots root
";
        let specs = parse_ssurgeon_edits(script).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].notes(), Some("Fix missing root"));

        let missing_root = "\
1\talpha\talpha\tNOUN\tNN\t_\t2\tnsubj\t_\t_
2\tbeta\tbeta\tVERB\tVBZ\t_\t_\t_\t_\t_
";
        let doc = CoNLL::conll2doc(missing_root).unwrap();
        let rewritten = process_doc(&doc, &specs).unwrap();
        let rw_words: Vec<_> = rewritten.sentences()[0].words().collect();
        assert_eq!(rw_words[1].head(), Some(0));
        assert_eq!(rw_words[1].deprel(), Some("root"));

        // setPhraseHead, mergeNodes, splitWord, killNonRooted, reattachNamedEdge
        let phrase_doc = CoNLL::conll2doc(
            "1\tNew\tNew\tPROPN\tNNP\t_\t2\tcompound\t_\t_\n\
             2\tYork\tYork\tPROPN\tNNP\t_\t0\troot\t_\t_\n",
        )
        .unwrap();
        let rehead = SsurgeonPattern::compile(
            "{word:York}=y >compound {word:New}=n",
            &["setPhraseHead -node n -node y -headIndex 0 -reln flat"],
        )
        .unwrap();
        let rh = rehead.apply_doc(&phrase_doc).unwrap();
        let rh_words: Vec<_> = rh.document().sentences()[0].words().collect();
        assert_eq!(rh_words[0].head(), Some(0));
        assert_eq!(rh_words[1].head(), Some(1));
        assert_eq!(rh_words[1].deprel(), Some("flat"));

        let merge = SsurgeonPattern::compile(
            "{word:York}=y >compound {word:New}=n",
            &["mergeNodes -node n -node y -cpos PROPN"],
        )
        .unwrap();
        let mg = merge.apply_doc(&phrase_doc).unwrap();
        let mg_words: Vec<_> = mg.document().sentences()[0].words().collect();
        assert_eq!(mg_words.len(), 1);
        assert_eq!(mg_words[0].text(), "NewYork");

        let split = SsurgeonPattern::compile(
            "{word:NewYork}=ny",
            &["splitWord -node ny -headIndex 1 -reln compound -exact New -exact York"],
        )
        .unwrap();
        let sp = split.apply_doc(mg.document()).unwrap();
        let sp_words: Vec<_> = sp.document().sentences()[0].words().collect();
        assert_eq!(sp_words.len(), 2);
        assert_eq!(sp_words[0].text(), "New");
        assert_eq!(sp_words[1].text(), "York");

        // `delete -node` removes the target node and its descendants without deleting governors.
        let del_sub = SsurgeonPattern::compile_with_options(
            "{word:antennae}=sub",
            &["delete -node sub"],
            SsurgeonOptions::new().with_validate_after_edit(true),
        )
        .unwrap();
        let ds = del_sub
            .apply_doc(&CoNLL::conll2doc(JENNIFER_CONLLU).unwrap())
            .unwrap();
        let ds_words: Vec<&str> = ds.document().sentences()[0]
            .words()
            .map(stanza_resf_doc::Word::text)
            .collect();
        assert_eq!(ds_words, vec!["Jennifer", "has", "."]);

        // `addNode` + `addEdge`, `removeNamedEdge`, `killNonRootedNodes` alias, `reindexGraph`,
        // case-insensitive command parsing, and `add_missing_text = true`.
        let add_and_wire = SsurgeonPattern::compile_with_options(
            "{word:beta}=b !> {word:gamma}",
            &[
                "ADDNODE -nodearg \"{word=gamma lemma=gamma POS=NN cpos=NOUN}\" -name g",
                "addEdge -gov b -dep g -reln obj",
                "reindexGraph",
            ],
            SsurgeonOptions::new().with_add_missing_text(true),
        )
        .unwrap();
        let aw = add_and_wire.apply_doc(&rewritten).unwrap();
        let aw_sent = &aw.document().sentences()[0];
        let aw_words: Vec<&str> = aw_sent.words().map(stanza_resf_doc::Word::text).collect();
        assert_eq!(aw_words, vec!["alpha", "beta", "gamma"]);
        assert!(
            aw_sent
                .comments()
                .iter()
                .any(|c| c == "# text = alpha beta gamma")
        );

        let kill_orphan = SsurgeonPattern::compile(
            "{word:beta} >obj=e {word:gamma}",
            &["removeNamedEdge -edge e", "killNonRootedNodes"],
        )
        .unwrap();
        let ko = kill_orphan.apply_doc(aw.document()).unwrap();
        let ko_words: Vec<&str> = ko.document().sentences()[0]
            .words()
            .map(stanza_resf_doc::Word::text)
            .collect();
        assert_eq!(ko_words, vec!["alpha", "beta"]);

        // Empty words are preserved untouched across basic Ssurgeon edits.
        let enh_doc = CoNLL::conll2doc(
            "1\tSue\tSue\tPROPN\tNNP\t_\t2\tnsubj\t2:nsubj\t_\n\
             2\tlikes\tlike\tVERB\tVBZ\t_\t0\troot\t0:root\t_\n\
             3\tBill\tBill\tPROPN\tNNP\t_\t2\tconj\t3.1:nsubj\t_\n\
             3.1\tlikes\tlike\tVERB\tVBZ\t_\t_\t_\t2:conj\tCopyOf=2\n",
        )
        .unwrap();
        let edit_basic =
            SsurgeonPattern::compile("{word:Sue}=s", &["editNode -node s -lemma sue"]).unwrap();
        let eb = edit_basic.apply_doc(&enh_doc).unwrap();
        assert_eq!(eb.document().sentences()[0].empty_words().len(), 1);
        assert_eq!(
            eb.document().sentences()[0].empty_words()[0].id(),
            WordId::Empty { major: 3, minor: 1 }
        );
    }

    #[test]
    fn bomb_loop_e502_is_transactional_and_parse_rejections_return_e501() {
        // Self-retriggering bomb pattern must fail with E502 without mutating `&mut Sentence`.
        let doc = CoNLL::conll2doc(JENNIFER_CONLLU).unwrap();
        let mut sentence = doc.sentences()[0].clone();
        let snapshot = sentence.clone();
        let bomb = SsurgeonPattern::compile_with_options(
            "{word:antennae}=a",
            &["addDep -gov a -reln amod -word blue -position -a"],
            SsurgeonOptions::new().with_max_iterations(5),
        )
        .unwrap();
        let err = bomb.apply_sentence_in_place(&mut sentence).unwrap_err();
        assert_eq!(err.code(), "E502");
        assert_eq!(
            sentence, snapshot,
            "failed Ssurgeon rewrite must not partially mutate Sentence"
        );

        // `setRoots` referencing a missing node must return E502 without mutating `&mut Sentence`.
        let bad_roots =
            SsurgeonPattern::compile("{word:antennae}=a", &["setRoots missing_root"]).unwrap();
        let err_roots = bad_roots
            .apply_sentence_in_place(&mut sentence)
            .unwrap_err();
        assert_eq!(err_roots.code(), "E502");
        assert_eq!(
            sentence, snapshot,
            "failed setRoots must not partially mutate Sentence"
        );

        // E501 rejections: lemmatize, unknown command, unknown edge (including removeNamedEdge), protected idx, empty edits, unclosed quote
        let bad_rules: &[(&str, &[&str])] = &[
            ("{}=a", &["lemmatize -node a"]),
            ("{}=a", &["unknownOp -node a"]),
            ("{}=a", &["relabelNamedEdge -edge missing -reln obj"]),
            ("{}=a", &["removeNamedEdge -edge missing"]),
            ("{}=a", &["reattachNamedEdge -edge missing -gov a"]),
            ("{}=a", &["editNode -node a -idx 9"]),
            ("{}=a", &["editNode -node a -sentIndex 0"]),
            ("{}=a", &["editNode -node a -docID d1"]),
            ("{}=a", &[]),
            ("{}=a", &["editNode -node a -word \"unclosed"]),
            ("{}=a", &["editNode -node a -bogusFlag x"]),
        ];
        for (pat, edits) in bad_rules {
            let err = SsurgeonPattern::compile(pat, edits).expect_err(&format!(
                "expected E501 for Ssurgeon rule: {pat} / {edits:?}"
            ));
            assert_eq!(err.code(), "E501");
            assert!(!err.to_string().contains("DD:"));
        }
    }
}
