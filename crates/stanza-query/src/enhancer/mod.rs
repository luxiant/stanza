//! Pure-Rust Universal Dependencies Enhanced Graph Converter (`UdEnhancer`).
//!
//! Converts basic Universal Dependencies trees (`Word::head`, `Word::deprel`) into
//! Enhanced UD directed multi-graphs (`Word::deps` and gapping `Sentence::empty_words`)
//! without any JVM or CoreNLP runtime dependency.

// DD:DQ-186 — Completes layer-7 stanza-resf-query 7-module architecture with zero new external crates and untouched frozen layers 1-6.
// DD:DQ-192 — Exposes immutable Send + Sync UdEnhancer implementing the 5-stage Enhanced UD conversion pipeline.
// DD:DQ-193 — Exposes EnhancerLanguageRules with built-in universal/en/zh profiles, custom injection, and Level-2 write-back.
// DD:DQ-194 — Exposes UdEnhancerOptions, UdEnhancerSentenceReport, UdEnhancerDocResult, compiled UdEnhancer, and process_doc convenience APIs.
// DD:DQ-196 — Embeds offline Java CoreNLP v4.6.0 UD Enhancer golden parity tests (EN1-EN8 and ZH1).

mod engine;
mod rules;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::{Document, Sentence};
use stanza_resf_infra::Result;

use crate::matcher::{RegexFlags, StringMatcher};

pub use rules::{ENGLISH_RELATIVIZING_WORD_REGEX, EnhancerLanguageRules};

/// Configuration options controlling [`UdEnhancer`] conversion behavior and validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UdEnhancerOptions {
    language: String,
    strict_language: bool,
    custom_rules: Option<EnhancerLanguageRules>,
    relative_pronouns_override: Option<Option<String>>,
    copy_basic_deps: bool,
    enhance_gapping: bool,
    enhance_conj_propagation: bool,
    enhance_xcomp_subject: bool,
    enhance_relcl: bool,
    enhance_lexicalization: bool,
    overwrite_existing: bool,
    keep_existing_empty_nodes: bool,
    validate_after_enhance: bool,
}

impl Default for UdEnhancerOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl UdEnhancerOptions {
    /// Creates default enhancer options (`language = "universal"`, `strict_language = false`,
    /// all 5 transformation stages enabled, `overwrite_existing = false`,
    /// `keep_existing_empty_nodes = false`, `validate_after_enhance = false`).
    pub fn new() -> Self {
        Self {
            language: "universal".to_string(),
            strict_language: false,
            custom_rules: None,
            relative_pronouns_override: None,
            copy_basic_deps: true,
            enhance_gapping: true,
            enhance_conj_propagation: true,
            enhance_xcomp_subject: true,
            enhance_relcl: true,
            enhance_lexicalization: true,
            overwrite_existing: false,
            keep_existing_empty_nodes: false,
            validate_after_enhance: false,
        }
    }

    /// Sets the target language profile name (`"universal"`, `"en"`/`"english"`, `"zh"`/`"zh-hans"`/`"chinese"`).
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = language.into();
        self
    }

    /// Controls whether unrecognized language names fail with `E501` (`true`) or fall back to
    /// `"universal"` (`false`, default).
    pub const fn with_strict_language(mut self, strict: bool) -> Self {
        self.strict_language = strict;
        self
    }

    /// Supplies a custom [`EnhancerLanguageRules`] profile overriding built-in language lookup.
    pub fn with_language_rules(mut self, rules: EnhancerLanguageRules) -> Self {
        self.language = rules.language().to_string();
        self.custom_rules = Some(rules);
        self
    }

    /// Overrides the relative-pronoun regular expression on top of the resolved language profile.
    pub fn with_relative_pronouns_pattern(mut self, pattern: Option<String>) -> Self {
        self.relative_pronouns_override = Some(pattern);
        self
    }

    /// Controls Stage 1 (copying basic dependencies into the enhanced graph; default `true`).
    pub const fn with_copy_basic_deps(mut self, enabled: bool) -> Self {
        self.copy_basic_deps = enabled;
        self
    }

    /// Controls Stage 2 (`orphan` gapping ellipsis recovery and `Empty Node` creation; default `true`,
    /// gated additionally by [`EnhancerLanguageRules::enable_gapping`]).
    pub const fn with_enhance_gapping(mut self, enabled: bool) -> Self {
        self.enhance_gapping = enabled;
        self
    }

    /// Controls Stage 3 (`conj` governor/dependent/subject/argument propagation; default `true`).
    pub const fn with_enhance_conj_propagation(mut self, enabled: bool) -> Self {
        self.enhance_conj_propagation = enabled;
        self
    }

    /// Controls Stage 4 (`xcomp` controlling/raising `nsubj:xsubj` propagation; default `true`).
    pub const fn with_enhance_xcomp_subject(mut self, enabled: bool) -> Self {
        self.enhance_xcomp_subject = enabled;
        self
    }

    /// Controls Stage 5a (relative clause `acl:relcl` `ref` insertion and referent collapsing; default `true`).
    pub const fn with_enhance_relcl(mut self, enabled: bool) -> Self {
        self.enhance_relcl = enabled;
        self
    }

    /// Controls Stage 5b (`case`/`mark`/`cc` lexicalization and passive `obl:agent`; default `true`).
    pub const fn with_enhance_lexicalization(mut self, enabled: bool) -> Self {
        self.enhance_lexicalization = enabled;
        self
    }

    /// Controls whether sentences that already contain `Word::deps` are recomputed (`true`) or
    /// preserved untouched as a no-op (`false`, default).
    pub const fn with_overwrite_existing(mut self, overwrite: bool) -> Self {
        self.overwrite_existing = overwrite;
        self
    }

    /// When `overwrite_existing` is `true`, controls whether existing `Sentence::empty_words` and
    /// their incident edges are preserved (mirroring CoreNLP `-keepEmpty`; default `false`).
    pub const fn with_keep_existing_empty_nodes(mut self, keep: bool) -> Self {
        self.keep_existing_empty_nodes = keep;
        self
    }

    /// When `true`, validates every enhanced sentence via layer-2 `validate_sentence` at UD Level 2
    /// (`check_enhanced_deps = true`) and aborts with `E502` on any structural error (default `false`).
    pub const fn with_validate_after_enhance(mut self, validate: bool) -> Self {
        self.validate_after_enhance = validate;
        self
    }

    /// Returns the configured language identifier.
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Returns whether unrecognized language codes are rejected with `E501`.
    pub const fn strict_language(&self) -> bool {
        self.strict_language
    }

    /// Returns the custom language rules override, if any.
    pub const fn language_rules(&self) -> Option<&EnhancerLanguageRules> {
        self.custom_rules.as_ref()
    }

    /// Returns whether Stage 1 (basic dependency copy) is enabled.
    pub const fn copy_basic_deps(&self) -> bool {
        self.copy_basic_deps
    }

    /// Returns whether Stage 2 (gapping / `orphan` recovery) is enabled.
    pub const fn enhance_gapping(&self) -> bool {
        self.enhance_gapping
    }

    /// Returns whether Stage 3 (`conj` propagation) is enabled.
    pub const fn enhance_conj_propagation(&self) -> bool {
        self.enhance_conj_propagation
    }

    /// Returns whether Stage 4 (`xcomp` subject propagation) is enabled.
    pub const fn enhance_xcomp_subject(&self) -> bool {
        self.enhance_xcomp_subject
    }

    /// Returns whether Stage 5a (`acl:relcl` referent collapsing) is enabled.
    pub const fn enhance_relcl(&self) -> bool {
        self.enhance_relcl
    }

    /// Returns whether Stage 5b (`case`/`mark`/`cc` lexicalization) is enabled.
    pub const fn enhance_lexicalization(&self) -> bool {
        self.enhance_lexicalization
    }

    /// Returns whether existing `Word::deps` annotations are overwritten.
    pub const fn overwrite_existing(&self) -> bool {
        self.overwrite_existing
    }

    /// Returns whether existing empty nodes are preserved when overwriting `deps`.
    pub const fn keep_existing_empty_nodes(&self) -> bool {
        self.keep_existing_empty_nodes
    }

    /// Returns whether post-enhancement UD Level 2 validation is enabled.
    pub const fn validate_after_enhance(&self) -> bool {
        self.validate_after_enhance
    }
}

// DD:DQ-263 — Marks UdEnhancerSentenceReport #[non_exhaustive] for SemVer-safe query report evolution.
/// Execution summary for a single sentence processed by [`UdEnhancer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UdEnhancerSentenceReport {
    /// 0-based index of this sentence in the processed document.
    pub sentence_index: usize,
    /// Whether the sentence's `deps` or `empty_words` changed.
    pub changed: bool,
    /// Whether the sentence was left untouched because it already carried `deps` and
    /// `overwrite_existing` was `false`.
    pub skipped_existing: bool,
    /// Total number of enhanced edges (including `0:root`) present after enhancement.
    pub enhanced_edges_count: usize,
    /// Net number of enhanced edges added beyond the initial graph.
    pub added_edges_count: usize,
    /// Number of new gapping `Empty Node`s created during enhancement.
    pub empty_nodes_created: usize,
    /// Number of pre-existing `Empty Node`s preserved on the sentence.
    pub empty_nodes_preserved: usize,
}

/// Aggregated result returned by [`UdEnhancer::enhance_doc`] and convenience document entry points.
#[derive(Debug, Clone)]
pub struct UdEnhancerDocResult {
    document: Document,
    reports: Vec<UdEnhancerSentenceReport>,
}

impl UdEnhancerDocResult {
    /// Borrows the enhanced [`Document`].
    pub const fn document(&self) -> &Document {
        &self.document
    }

    /// Consumes this result and returns the enhanced [`Document`].
    pub fn into_document(self) -> Document {
        self.document
    }

    /// Returns per-sentence enhancement reports in document order.
    pub fn reports(&self) -> &[UdEnhancerSentenceReport] {
        &self.reports
    }

    /// Returns the number of sentences modified by enhancement.
    pub fn changed_sentence_count(&self) -> usize {
        self.reports.iter().filter(|r| r.changed).count()
    }

    /// Returns the number of sentences skipped because `deps` already existed.
    pub fn skipped_sentence_count(&self) -> usize {
        self.reports.iter().filter(|r| r.skipped_existing).count()
    }

    /// Returns the total enhanced edge count across all sentences.
    pub fn total_enhanced_edges(&self) -> usize {
        self.reports.iter().map(|r| r.enhanced_edges_count).sum()
    }

    /// Returns the sum of newly added enhanced edges across all sentences.
    pub fn total_added_edges(&self) -> usize {
        self.reports.iter().map(|r| r.added_edges_count).sum()
    }

    /// Returns the total number of gapping `Empty Node`s created across all sentences.
    pub fn total_empty_nodes_created(&self) -> usize {
        self.reports.iter().map(|r| r.empty_nodes_created).sum()
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline doctest to UdEnhancer.
/// Pure-Rust Universal Dependencies v2 Enhanced Graph Converter populating `DEPS` and gapping
/// empty nodes.
///
/// # Errors
///
/// [`UdEnhancer::for_language`] returns [`stanza_resf_infra::StanzaError::QueryParse`] (`E501`) under strict mode
/// for unregistered languages; enhancement returns [`stanza_resf_infra::StanzaError::QueryExec`] (`E502`) or
/// [`stanza_resf_infra::StanzaError::Document`] (`E101`) if post-validation is enabled and fails.
///
/// # Thread Safety
///
/// `UdEnhancer` is immutable, `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Java CoreNLP enhanced-dependency conversion with a pure-Rust rule engine supporting
/// universal and language-specific profiles.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::CoNLL;
/// use stanza_resf_query::UdEnhancer;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let conllu = "1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_\n";
/// let doc = CoNLL::conll2doc(conllu)?;
/// let enhancer = UdEnhancer::for_language("en")?;
/// let result = enhancer.enhance_doc(&doc)?;
/// assert_eq!(result.document().sentences()[0].words().next().and_then(|w| w.deps()), Some("2:nsubj"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct UdEnhancer {
    options: UdEnhancerOptions,
    rules: EnhancerLanguageRules,
    rel_pronoun_matcher: Option<StringMatcher>,
}

impl Default for UdEnhancer {
    fn default() -> Self {
        Self::new()
    }
}

impl UdEnhancer {
    /// Creates a [`UdEnhancer`] configured with the default `"universal"` UD v2 profile.
    pub fn new() -> Self {
        let options = UdEnhancerOptions::new();
        let rules = EnhancerLanguageRules::universal();
        Self {
            options,
            rules,
            rel_pronoun_matcher: None,
        }
    }

    /// Creates a [`UdEnhancer`] for a specific language profile (`"universal"`, `"en"`, `"zh"`, etc.)
    /// using default non-strict fallback semantics.
    pub fn for_language(language: &str) -> Result<Self> {
        Self::with_options(UdEnhancerOptions::new().with_language(language))
    }

    /// Compiles a [`UdEnhancer`] from explicit [`UdEnhancerOptions`].
    ///
    /// Returns [`stanza_resf_infra::StanzaError::QueryParse`] (`E501`) if `strict_language` rejects an
    /// unknown language or if the configured relative-pronoun regex is invalid or uses unsupported
    /// lookaround/backreference syntax.
    pub fn with_options(options: UdEnhancerOptions) -> Result<Self> {
        let mut rules = match &options.custom_rules {
            Some(custom) => custom.clone(),
            None => {
                EnhancerLanguageRules::for_language(&options.language, options.strict_language)?
            }
        };
        if let Some(override_pat) = &options.relative_pronouns_override {
            rules = rules.with_relative_pronouns_pattern(override_pat.clone());
        }

        let rel_pronoun_matcher = match rules.relative_pronouns_pattern() {
            Some(pattern) => Some(StringMatcher::regex(
                "ud_enhancer",
                pattern,
                RegexFlags::new().with_full_match(true),
                Some(1),
            )?),
            None => None,
        };

        Ok(Self {
            options,
            rules,
            rel_pronoun_matcher,
        })
    }

    /// Returns the active [`UdEnhancerOptions`].
    pub const fn options(&self) -> &UdEnhancerOptions {
        &self.options
    }

    /// Returns the resolved [`EnhancerLanguageRules`].
    pub const fn rules(&self) -> &EnhancerLanguageRules {
        &self.rules
    }

    /// Enhances a cloned copy of `sentence`, returning the enhanced sentence and report.
    pub fn enhance_sentence(
        &self,
        sentence: &Sentence,
    ) -> Result<(Sentence, UdEnhancerSentenceReport)> {
        engine::enhance_sentence_impl(
            sentence,
            0,
            &self.rules,
            self.rel_pronoun_matcher.as_ref(),
            &self.options,
        )
    }

    /// Enhances `sentence` transactionally in place.
    ///
    /// If an execution or Level-2 validation error (`E502`) occurs, `sentence` remains untouched.
    pub fn enhance_sentence_in_place(
        &self,
        sentence: &mut Sentence,
    ) -> Result<UdEnhancerSentenceReport> {
        let (candidate, report) = engine::enhance_sentence_impl(
            sentence,
            0,
            &self.rules,
            self.rel_pronoun_matcher.as_ref(),
            &self.options,
        )?;
        *sentence = candidate;
        Ok(report)
    }

    /// Enhances every sentence in a cloned copy of `doc` and returns a [`UdEnhancerDocResult`].
    pub fn enhance_doc(&self, doc: &Document) -> Result<UdEnhancerDocResult> {
        let mut enhanced_doc = doc.clone();
        let reports = self.enhance_doc_in_place(&mut enhanced_doc)?;
        Ok(UdEnhancerDocResult {
            document: enhanced_doc,
            reports,
        })
    }

    /// Enhances every sentence in `doc` transactionally in place.
    ///
    /// If any sentence fails with `E502`, no sentence in `doc` is modified.
    pub fn enhance_doc_in_place(
        &self,
        doc: &mut Document,
    ) -> Result<Vec<UdEnhancerSentenceReport>> {
        let mut candidates = Vec::with_capacity(doc.sentences().len());
        let mut reports = Vec::with_capacity(doc.sentences().len());

        for (idx, sent) in doc.sentences().iter().enumerate() {
            let (cand, report) = engine::enhance_sentence_impl(
                sent,
                idx,
                &self.rules,
                self.rel_pronoun_matcher.as_ref(),
                &self.options,
            )?;
            candidates.push(cand);
            reports.push(report);
        }

        for (slot, cand) in doc.sentences_mut().iter_mut().zip(candidates) {
            *slot = cand;
        }
        Ok(reports)
    }
}

/// Convenience entry point mirroring Python `stanza.server.ud_enhancer.process_doc`, returning
/// the enhanced [`Document`].
pub fn process_doc(doc: &Document, language: &str) -> Result<Document> {
    let res = process_doc_with_report(doc, language)?;
    Ok(res.into_document())
}

/// Convenience entry point returning both the enhanced [`Document`] and per-sentence reports.
pub fn process_doc_with_report(doc: &Document, language: &str) -> Result<UdEnhancerDocResult> {
    process_doc_with_options(doc, UdEnhancerOptions::new().with_language(language))
}

/// Convenience entry point enhancing `doc` with explicit [`UdEnhancerOptions`].
pub fn process_doc_with_options(
    doc: &Document,
    options: UdEnhancerOptions,
) -> Result<UdEnhancerDocResult> {
    let enhancer = UdEnhancer::with_options(options)?;
    enhancer.enhance_doc(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::{CoNLL, ValidationLevel, ValidationOptions, WordId, validate_sentence};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_enhancer_types_are_send_and_sync() {
        assert_send_sync::<EnhancerLanguageRules>();
        assert_send_sync::<UdEnhancerOptions>();
        assert_send_sync::<UdEnhancerSentenceReport>();
        assert_send_sync::<UdEnhancerDocResult>();
        assert_send_sync::<UdEnhancer>();
    }

    fn deps_of(sent: &Sentence, major: u32) -> String {
        sent.words()
            .find(|w| w.id() == WordId::Single(major))
            .and_then(|w| w.deps())
            .unwrap_or("_")
            .to_string()
    }

    fn assert_level2_valid(sent: &Sentence) {
        let val = validate_sentence(
            sent,
            &ValidationOptions::new()
                .with_max_level(ValidationLevel::Level2)
                .with_check_enhanced_deps(true),
        );
        assert!(
            val.is_valid(),
            "expected UD Level 2 valid sentence, got issues: {:?}",
            val.issues()
        );
    }

    /// Offline golden parity covering `EN1`..`EN8` across both CoreNLP paths
    /// (`UniversalEnhancer` and `UniversalEnglishGrammaticalStructure`) plus `ZH1`.
    #[test]
    fn corenlp_golden_parity_en1_to_en8_and_zh1() {
        // EN1: Relative clause object ("This is the car that I bought.")
        let en1_conllu = "\
# text = This is the car that I bought.
1\tThis\tthis\tPRON\tDT\tNumber=Sing\t4\tnsubj\t_\t_
2\tis\tbe\tAUX\tVBZ\tTense=Pres\t4\tcop\t_\t_
3\tthe\tthe\tDET\tDT\tDefinite=Def\t4\tdet\t_\t_
4\tcar\tcar\tNOUN\tNN\tNumber=Sing\t0\troot\t_\t_
5\tthat\tthat\tPRON\tWDT\tPronType=Rel\t7\tobj\t_\t_
6\tI\tI\tPRON\tPRP\tCase=Nom\t7\tnsubj\t_\t_
7\tbought\tbuy\tVERB\tVBD\tTense=Past\t4\tacl:relcl\t_\tSpaceAfter=No
8\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

";
        let en1_doc = CoNLL::conll2doc(en1_conllu).unwrap();
        let en1_univ = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_language("universal")
                .with_relative_pronouns_pattern(Some(ENGLISH_RELATIVIZING_WORD_REGEX.to_string()))
                .with_validate_after_enhance(true),
        )
        .unwrap()
        .enhance_doc(&en1_doc)
        .unwrap();
        let s_u = &en1_univ.document().sentences()[0];
        assert_eq!(deps_of(s_u, 4), "0:root|7:obl:relobj");
        assert_eq!(deps_of(s_u, 5), "4:ref");

        let en1_en = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_language("en")
                .with_validate_after_enhance(true),
        )
        .unwrap()
        .enhance_doc(&en1_doc)
        .unwrap();
        let s_e = &en1_en.document().sentences()[0];
        assert_eq!(deps_of(s_e, 4), "0:root|7:obj");
        assert_eq!(deps_of(s_e, 5), "4:ref");

        // EN2: Relative clause subject & passive subject ("The man who ran smiled.")
        let en2_conllu = "\
# text = The man who ran smiled.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tman\tman\tNOUN\tNN\tNumber=Sing\t5\tnsubj\t_\t_
3\twho\twho\tPRON\tWP\tPronType=Rel\t4\tnsubj\t_\t_
4\tran\trun\tVERB\tVBD\tTense=Past\t2\tacl:relcl\t_\t_
5\tsmiled\tsmile\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t5\tpunct\t_\t_

";
        let en2_doc = CoNLL::conll2doc(en2_conllu).unwrap();
        let en2_u = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_language("universal")
                .with_validate_after_enhance(true),
        )
        .unwrap()
        .enhance_doc(&en2_doc)
        .unwrap();
        assert_eq!(
            deps_of(&en2_u.document().sentences()[0], 2),
            "4:nsubj:relsubj|5:nsubj"
        );
        assert_eq!(deps_of(&en2_u.document().sentences()[0], 3), "2:ref");
        let en2_e = process_doc_with_options(
            &en2_doc,
            UdEnhancerOptions::new()
                .with_language("english")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(
            deps_of(&en2_e.document().sentences()[0], 2),
            "4:nsubj|5:nsubj"
        );

        // EN3: Coordination propagation ("She bought and read the book.")
        let en3_conllu = "\
# text = She bought and read the book.
1\tShe\tshe\tPRON\tPRP\tCase=Nom\t2\tnsubj\t_\t_
2\tbought\tbuy\tVERB\tVBD\tTense=Past\t0\troot\t_\t_
3\tand\tand\tCCONJ\tCC\t_\t4\tcc\t_\t_
4\tread\tread\tVERB\tVBD\tTense=Past\t2\tconj\t_\t_
5\tthe\tthe\tDET\tDT\tDefinite=Def\t6\tdet\t_\t_
6\tbook\tbook\tNOUN\tNN\tNumber=Sing\t2\tobj\t_\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
        let en3_doc = CoNLL::conll2doc(en3_conllu).unwrap();
        let en3_u = process_doc_with_options(
            &en3_doc,
            UdEnhancerOptions::new()
                .with_language("universal")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(
            deps_of(&en3_u.document().sentences()[0], 1),
            "2:nsubj|4:nsubj"
        );
        assert_eq!(deps_of(&en3_u.document().sentences()[0], 4), "2:conj:and");
        assert_eq!(deps_of(&en3_u.document().sentences()[0], 6), "2:obj|4:obj");

        let en3_e = process_doc_with_options(
            &en3_doc,
            UdEnhancerOptions::new()
                .with_language("en")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(
            deps_of(&en3_e.document().sentences()[0], 1),
            "2:nsubj|4:nsubj"
        );
        assert_eq!(deps_of(&en3_e.document().sentences()[0], 4), "2:conj:and");
        assert_eq!(deps_of(&en3_e.document().sentences()[0], 6), "2:obj");

        // EN4: Control / raising `xcomp` ("Mary wants to buy a book." & "She seems happy.")
        let en4_conllu = "\
# text = Mary wants to buy a book.
1\tMary\tMary\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\t_
2\twants\twant\tVERB\tVBZ\tTense=Pres\t0\troot\t_\t_
3\tto\tto\tPART\tTO\t_\t4\tmark\t_\t_
4\tbuy\tbuy\tVERB\tVB\tVerbForm=Inf\t2\txcomp\t_\t_
5\ta\ta\tDET\tDT\tDefinite=Ind\t6\tdet\t_\t_
6\tbook\tbook\tNOUN\tNN\tNumber=Sing\t4\tobj\t_\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

# text = She seems happy.
1\tShe\tshe\tPRON\tPRP\tCase=Nom\t2\tnsubj\t_\t_
2\tseems\tseem\tVERB\tVBZ\tTense=Pres\t0\troot\t_\t_
3\thappy\thappy\tADJ\tJJ\tDegree=Pos\t2\txcomp\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
        let en4_doc = CoNLL::conll2doc(en4_conllu).unwrap();
        let en4_u = process_doc_with_options(
            &en4_doc,
            UdEnhancerOptions::new()
                .with_language("universal")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(
            deps_of(&en4_u.document().sentences()[0], 1),
            "2:nsubj|4:nsubj:xsubj"
        );
        assert_eq!(
            deps_of(&en4_u.document().sentences()[1], 1),
            "2:nsubj|3:nsubj:xsubj"
        );
        let en4_e = process_doc_with_options(
            &en4_doc,
            UdEnhancerOptions::new()
                .with_language("en")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(
            deps_of(&en4_e.document().sentences()[0], 1),
            "2:nsubj|4:nsubj:xsubj"
        );
        assert_eq!(deps_of(&en4_e.document().sentences()[1], 1), "2:nsubj");

        // EN5: Case/mark lexicalization, fixed multi-word prepositions, conjoined PP propagation
        let en5_conllu = "\
# text = She lived in Paris and Rome because of work.
1\tShe\tshe\tPRON\tPRP\tCase=Nom\t2\tnsubj\t_\t_
2\tlived\tlive\tVERB\tVBD\tTense=Past\t0\troot\t_\t_
3\tin\tin\tADP\tIN\t_\t4\tcase\t_\t_
4\tParis\tParis\tPROPN\tNNP\tNumber=Sing\t2\tobl\t_\t_
5\tand\tand\tCCONJ\tCC\t_\t6\tcc\t_\t_
6\tRome\tRome\tPROPN\tNNP\tNumber=Sing\t4\tconj\t_\t_
7\tbecause\tbecause\tADP\tIN\t_\t9\tcase\t_\t_
8\tof\tof\tADP\tIN\t_\t7\tfixed\t_\t_
9\twork\twork\tNOUN\tNN\tNumber=Sing\t2\tobl\t_\tSpaceAfter=No
10\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
        let en5_doc = CoNLL::conll2doc(en5_conllu).unwrap();
        for lang in ["universal", "en"] {
            let res = process_doc_with_options(
                &en5_doc,
                UdEnhancerOptions::new()
                    .with_language(lang)
                    .with_validate_after_enhance(true),
            )
            .unwrap();
            let s = &res.document().sentences()[0];
            assert_eq!(deps_of(s, 4), "2:obl:in");
            assert_eq!(deps_of(s, 6), "2:obl:in|4:conj:and");
            assert_eq!(deps_of(s, 9), "2:obl:because_of");
        }

        // EN6: Passive `obl:agent` ("en") vs `obl:by` ("universal")
        let en6_conllu = "\
# text = The book was written by Mary.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tbook\tbook\tNOUN\tNN\tNumber=Sing\t4\tnsubj:pass\t_\t_
3\twas\tbe\tAUX\tVBD\tTense=Past\t4\taux:pass\t_\t_
4\twritten\twrite\tVERB\tVBN\tTense=Past\t0\troot\t_\t_
5\tby\tby\tADP\tIN\t_\t6\tcase\t_\t_
6\tMary\tMary\tPROPN\tNNP\tNumber=Sing\t4\tobl\t_\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

";
        let en6_doc = CoNLL::conll2doc(en6_conllu).unwrap();
        let en6_en = process_doc_with_options(
            &en6_doc,
            UdEnhancerOptions::new()
                .with_language("en")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(deps_of(&en6_en.document().sentences()[0], 6), "4:obl:agent");
        let en6_u = process_doc_with_options(
            &en6_doc,
            UdEnhancerOptions::new()
                .with_language("universal")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(deps_of(&en6_u.document().sentences()[0], 6), "4:obl:by");

        // EN7: English multi-word cc (`negcc`) & `treatCC` `VB*`/`JJ*` filter vs universal copular conj
        let en7_conllu = "\
# text = John is a doctor and a teacher.
1\tJohn\tJohn\tPROPN\tNNP\tNumber=Sing\t4\tnsubj\t_\t_
2\tis\tbe\tAUX\tVBZ\tTense=Pres\t4\tcop\t_\t_
3\ta\ta\tDET\tDT\tDefinite=Ind\t4\tdet\t_\t_
4\tdoctor\tdoctor\tNOUN\tNN\tNumber=Sing\t0\troot\t_\t_
5\tand\tand\tCCONJ\tCC\t_\t7\tcc\t_\t_
6\ta\ta\tDET\tDT\tDefinite=Ind\t7\tdet\t_\t_
7\tteacher\tteacher\tNOUN\tNN\tNumber=Sing\t4\tconj\t_\tSpaceAfter=No
8\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

# text = She likes coffee rather than tea.
1\tShe\tshe\tPRON\tPRP\tCase=Nom\t2\tnsubj\t_\t_
2\tlikes\tlike\tVERB\tVBZ\tTense=Pres\t0\troot\t_\t_
3\tcoffee\tcoffee\tNOUN\tNN\tNumber=Sing\t2\tobj\t_\t_
4\trather\trather\tADV\tRB\t_\t6\tcc\t_\t_
5\tthan\tthan\tADP\tIN\t_\t4\tfixed\t_\t_
6\ttea\ttea\tNOUN\tNN\tNumber=Sing\t3\tconj\t_\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
        let en7_doc = CoNLL::conll2doc(en7_conllu).unwrap();
        let en7_en = process_doc_with_options(
            &en7_doc,
            UdEnhancerOptions::new()
                .with_language("en")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        // NN `teacher` does not match VB*/JJ* in English `treatCC`.
        assert_eq!(deps_of(&en7_en.document().sentences()[0], 1), "4:nsubj");
        assert_eq!(
            deps_of(&en7_en.document().sentences()[1], 6),
            "2:obj|3:conj:negcc"
        );

        let en7_u = process_doc_with_options(
            &en7_doc,
            UdEnhancerOptions::new()
                .with_language("universal")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(
            deps_of(&en7_u.document().sentences()[0], 1),
            "4:nsubj|7:nsubj"
        );
        assert_eq!(
            deps_of(&en7_u.document().sentences()[1], 6),
            "2:obj|3:conj:rather_than"
        );

        // EN8: Gapping / `orphan` ellipsis recovery creating Empty Node `2.1`
        let en8_conllu = "\
# text = Paul likes coffee and Mary tea.
1\tPaul\tPaul\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\t_
2\tlikes\tlike\tVERB\tVBZ\tNumber=Sing|Tense=Pres\t0\troot\t_\t_
3\tcoffee\tcoffee\tNOUN\tNN\tNumber=Sing\t2\tobj\t_\t_
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t_\t_
5\tMary\tMary\tPROPN\tNNP\tNumber=Sing\t2\tconj\t_\t_
6\ttea\ttea\tNOUN\tNN\tNumber=Sing\t5\torphan\t_\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
        let en8_doc = CoNLL::conll2doc(en8_conllu).unwrap();
        let en8_u = process_doc_with_options(
            &en8_doc,
            UdEnhancerOptions::new()
                .with_language("universal")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(en8_u.total_empty_nodes_created(), 1);
        let s8 = &en8_u.document().sentences()[0];
        assert_eq!(s8.empty_words().len(), 1);
        let ew = &s8.empty_words()[0];
        assert_eq!(ew.id(), WordId::Empty { major: 2, minor: 1 });
        assert_eq!(ew.text(), "likes");
        assert_eq!(ew.lemma(), Some("like"));
        assert_eq!(ew.upos(), Some("VERB"));
        assert_eq!(ew.xpos(), Some("VBZ"));
        assert_eq!(ew.feats(), Some("Number=Sing|Tense=Pres"));
        assert_eq!(ew.head(), None);
        assert_eq!(ew.deprel(), None);
        assert_eq!(ew.deps(), Some("2:conj:and"));
        assert_eq!(deps_of(s8, 4), "2.1:cc");
        assert_eq!(deps_of(s8, 5), "2.1:nsubj");
        assert_eq!(deps_of(s8, 6), "2.1:obj");
        assert_level2_valid(s8);

        // In "en", gapping is disabled by default.
        let en8_en = process_doc_with_options(
            &en8_doc,
            UdEnhancerOptions::new()
                .with_language("en")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(en8_en.total_empty_nodes_created(), 0);
        assert!(en8_en.document().sentences()[0].empty_words().is_empty());

        // ZH1: Chinese Unicode lexicalization (`conj:和`, `obl:在`) & no relative pronouns
        let zh1_conllu = "\
# text = 张三 和 李四 在 北京 工作 。
1\t张三\t张三\tPROPN\tNNP\t_\t6\tnsubj\t_\t_
2\t和\t和\tCCONJ\tCC\t_\t3\tcc\t_\t_
3\t李四\t李四\tPROPN\tNNP\t_\t1\tconj\t_\t_
4\t在\t在\tADP\tIN\t_\t5\tcase\t_\t_
5\t北京\t北京\tPROPN\tNNP\t_\t6\tobl\t_\t_
6\t工作\t工作\tVERB\tVV\t_\t0\troot\t_\t_
7\t。\t。\tPUNCT\t.\t_\t6\tpunct\t_\t_

";
        let zh1_doc = CoNLL::conll2doc(zh1_conllu).unwrap();
        let zh1_res = process_doc_with_options(
            &zh1_doc,
            UdEnhancerOptions::new()
                .with_language("zh-hans")
                .with_validate_after_enhance(true),
        )
        .unwrap();
        let sz = &zh1_res.document().sentences()[0];
        assert_eq!(deps_of(sz, 3), "1:conj:和|6:nsubj");
        assert_eq!(deps_of(sz, 5), "6:obl:在");
        assert_level2_valid(sz);
    }

    #[test]
    fn overwrite_keep_empty_stage_toggles_and_custom_rules() {
        // Sentence with pre-existing enhanced DEPS and an empty node
        let pre_enhanced = "\
# text = Paul likes coffee and Mary tea.
1\tPaul\tPaul\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t2:nsubj\t_
2\tlikes\tlike\tVERB\tVBZ\tTense=Pres\t0\troot\t0:root\t_
3\tcoffee\tcoffee\tNOUN\tNN\tNumber=Sing\t2\tobj\t2:obj\t_
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t5.1:cc\t_
5\tMary\tMary\tPROPN\tNNP\tNumber=Sing\t2\tconj\t5.1:nsubj\t_
5.1\tlikes\tlike\tVERB\tVBZ\tTense=Pres\t_\t_\t2:conj:and\tCopyOf=2
6\ttea\ttea\tNOUN\tNN\tNumber=Sing\t5\torphan\t5.1:obj\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t2:punct\t_

";
        let doc = CoNLL::conll2doc(pre_enhanced).unwrap();

        // overwrite_existing = false (default): no-op preserving existing deps & empty node 5.1
        let kept = UdEnhancer::new().enhance_doc(&doc).unwrap();
        assert_eq!(kept.skipped_sentence_count(), 1);
        assert_eq!(kept.changed_sentence_count(), 0);
        assert_eq!(
            kept.document().sentences()[0].empty_words()[0].id(),
            WordId::Empty { major: 5, minor: 1 }
        );

        // overwrite_existing = true + keep_existing_empty_nodes = true: preserves 5.1, drops basic orphan
        let keep_empty = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_overwrite_existing(true)
                .with_keep_existing_empty_nodes(true)
                .with_validate_after_enhance(true),
        )
        .unwrap()
        .enhance_doc(&doc)
        .unwrap();
        assert_eq!(keep_empty.reports()[0].empty_nodes_preserved, 1);
        assert_eq!(keep_empty.reports()[0].empty_nodes_created, 0);
        assert_eq!(
            keep_empty.document().sentences()[0].empty_words()[0].id(),
            WordId::Empty { major: 5, minor: 1 }
        );
        assert_eq!(deps_of(&keep_empty.document().sentences()[0], 6), "5.1:obj");

        // overwrite_existing = true + keep_existing_empty_nodes = false: rebuilds fresh empty node 2.1
        let rebuilt = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_overwrite_existing(true)
                .with_keep_existing_empty_nodes(false)
                .with_validate_after_enhance(true),
        )
        .unwrap()
        .enhance_doc(&doc)
        .unwrap();
        assert_eq!(rebuilt.reports()[0].empty_nodes_preserved, 0);
        assert_eq!(rebuilt.reports()[0].empty_nodes_created, 1);
        assert_eq!(
            rebuilt.document().sentences()[0].empty_words()[0].id(),
            WordId::Empty { major: 2, minor: 1 }
        );

        // Custom EnhancerLanguageRules with French relative pronoun `que` and stage toggles
        let fr_conllu = "\
# text = Le livre que Paul lit.
1\tLe\tle\tDET\t_\t_\t2\tdet\t_\t_
2\tlivre\tlivre\tNOUN\t_\t_\t0\troot\t_\t_
3\tque\tque\tPRON\t_\t_\t5\tobj\t_\t_
4\tPaul\tPaul\tPROPN\t_\t_\t5\tnsubj\t_\t_
5\tlit\tlire\tVERB\t_\t_\t2\tacl:relcl\t_\t_
6\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_

";
        let fr_doc = CoNLL::conll2doc(fr_conllu).unwrap();
        let custom_rules = EnhancerLanguageRules::custom("fr")
            .with_relative_pronouns_pattern(Some("(?i:qui|que|dont)".to_string()))
            .with_collapse_rel_subtypes(true);
        let fr_res = process_doc_with_options(
            &fr_doc,
            UdEnhancerOptions::new()
                .with_language_rules(custom_rules.clone())
                .with_validate_after_enhance(true),
        )
        .unwrap();
        assert_eq!(
            deps_of(&fr_res.document().sentences()[0], 2),
            "0:root|5:obl:relobj"
        );
        assert_eq!(deps_of(&fr_res.document().sentences()[0], 3), "2:ref");

        // Disabling `enhance_relcl` suppresses `ref` and `obl:relobj`
        let fr_no_rel = process_doc_with_options(
            &fr_doc,
            UdEnhancerOptions::new()
                .with_language_rules(custom_rules)
                .with_enhance_relcl(false),
        )
        .unwrap();
        assert_eq!(deps_of(&fr_no_rel.document().sentences()[0], 2), "0:root");
        assert_eq!(deps_of(&fr_no_rel.document().sentences()[0], 3), "5:obj");
    }

    #[test]
    fn error_contracts_e501_e502_empty_sentence_and_transactional_safety() {
        // Strict unknown language -> E501
        let err_lang = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_language("xx-unknown")
                .with_strict_language(true),
        )
        .unwrap_err();
        assert_eq!(err_lang.code(), "E501");

        // Non-strict unknown language falls back to universal
        let fallback = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_language("xx-unknown")
                .with_strict_language(false),
        )
        .unwrap();
        assert_eq!(fallback.rules().language(), "universal");

        // Invalid / lookaround regex in relative_pronouns_pattern -> E501
        let err_re = UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_relative_pronouns_pattern(Some("^(?!that).*$".to_string())),
        )
        .unwrap_err();
        assert_eq!(err_re.code(), "E501");

        // Empty 0-word sentence passes as no-op
        let empty_sent = Sentence::new(Vec::new());
        let (out_empty, rep_empty) = UdEnhancer::new().enhance_sentence(&empty_sent).unwrap();
        assert!(!rep_empty.changed);
        assert_eq!(out_empty, empty_sent);

        // Non-empty unparsed sentence (missing head/deprel) -> E502 without mutating original
        let unparsed_conllu = "\
# text = Hello world.
1\tHello\thello\tINTJ\tUH\t_\t_\t_\t_\t_
2\tworld\tworld\tNOUN\tNN\t_\t_\t_\t_\t_

";
        let mut unparsed_doc = CoNLL::conll2doc(unparsed_conllu).unwrap();
        let orig_unparsed = unparsed_doc.clone();
        let err_unparsed = UdEnhancer::new()
            .enhance_doc_in_place(&mut unparsed_doc)
            .unwrap_err();
        assert_eq!(err_unparsed.code(), "E502");
        assert_eq!(unparsed_doc, orig_unparsed);

        // Multi-sentence doc: first sentence valid, second has invalid Level 2 UPOS -> E502 rolls back all
        let bad_l2 = "\
# text = Cats sleep.
1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_
2\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_

# text = Bad tag.
1\tBad\tbad\tNOT_A_UPOS\tJJ\t_\t2\tamod\t_\t_
2\ttag\ttag\tNOUN\tNN\t_\t0\troot\t_\t_

";
        let mut mixed_doc = CoNLL::conll2doc(bad_l2).unwrap();
        let orig_mixed = mixed_doc.clone();
        let err_l2 =
            UdEnhancer::with_options(UdEnhancerOptions::new().with_validate_after_enhance(true))
                .unwrap()
                .enhance_doc_in_place(&mut mixed_doc)
                .unwrap_err();
        assert_eq!(err_l2.code(), "E502");
        assert_eq!(mixed_doc, orig_mixed);

        // Lexicalization sanitizer skips punctuation/digits so Level 2 stays valid
        let num_case = "\
# text = Walk 123 home.
1\tWalk\twalk\tVERB\tVB\t_\t0\troot\t_\t_
2\t123\t123\tADP\tIN\t_\t3\tcase\t_\t_
3\thome\thome\tNOUN\tNN\t_\t1\tobl\t_\t_

";
        let num_doc = CoNLL::conll2doc(num_case).unwrap();
        let num_res =
            UdEnhancer::with_options(UdEnhancerOptions::new().with_validate_after_enhance(true))
                .unwrap()
                .enhance_doc(&num_doc)
                .unwrap();
        assert_eq!(deps_of(&num_res.document().sentences()[0], 3), "1:obl");
    }

    #[test]
    fn passive_relcl_object_control_xcomp_and_all_stage_toggles_and_convenience_fns() {
        // Passive relative clause (`nsubj:pass:relsubj` vs `nsubj:pass`) + object control + passive xcomp
        let complex = "\
# text = The book that was read vanished.
1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_
2\tbook\tbook\tNOUN\tNN\t_\t6\tnsubj\t_\t_
3\tthat\tthat\tPRON\tWDT\tPronType=Rel\t5\tnsubj:pass\t_\t_
4\twas\tbe\tAUX\tVBD\t_\t5\taux:pass\t_\t_
5\tread\tread\tVERB\tVBN\t_\t2\tacl:relcl\t_\t_
6\tvanished\tvanish\tVERB\tVBD\t_\t0\troot\t_\t_
7\t.\t.\tPUNCT\t.\t_\t6\tpunct\t_\t_

# text = The law tells them to act.
1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_
2\tlaw\tlaw\tNOUN\tNN\t_\t3\tnsubj\t_\t_
3\ttells\ttell\tVERB\tVBZ\t_\t0\troot\t_\t_
4\tthem\tthey\tPRON\tPRP\t_\t3\tobj\t_\t_
5\tto\tto\tPART\tTO\t_\t6\tmark\t_\t_
6\tact\tact\tVERB\tVB\t_\t3\txcomp\t_\t_
7\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# text = Mary wants to be promoted.
1\tMary\tMary\tPROPN\tNNP\t_\t2\tnsubj\t_\t_
2\twants\twant\tVERB\tVBZ\t_\t0\troot\t_\t_
3\tto\tto\tPART\tTO\t_\t5\tmark\t_\t_
4\tbe\tbe\tAUX\tVB\t_\t5\taux:pass\t_\t_
5\tpromoted\tpromote\tVERB\tVBN\t_\t2\txcomp\t_\t_
6\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
        let doc = CoNLL::conll2doc(complex).unwrap();
        let u_doc = process_doc(&doc, "universal").unwrap();
        assert_eq!(
            deps_of(&u_doc.sentences()[0], 2),
            "5:nsubj:pass:relsubj|6:nsubj"
        );
        assert_eq!(deps_of(&u_doc.sentences()[1], 4), "3:obj|6:nsubj:xsubj");
        assert_eq!(
            deps_of(&u_doc.sentences()[2], 1),
            "2:nsubj|5:nsubj:pass:xsubj"
        );
        for s in u_doc.sentences() {
            assert_level2_valid(s);
        }

        let en_rep = process_doc_with_report(&doc, "en").unwrap();
        assert_eq!(en_rep.changed_sentence_count(), 3);
        assert_eq!(
            deps_of(&en_rep.document().sentences()[0], 2),
            "5:nsubj:pass|6:nsubj"
        );
        assert_eq!(
            deps_of(&en_rep.document().sentences()[2], 1),
            "2:nsubj|5:nsubj:pass:xsubj"
        );

        // Verify individual stage toggles suppress their corresponding enhancements
        let no_xcomp = process_doc_with_options(
            &doc,
            UdEnhancerOptions::new().with_enhance_xcomp_subject(false),
        )
        .unwrap();
        assert_eq!(deps_of(&no_xcomp.document().sentences()[1], 4), "3:obj");

        let conj_case = "\
# text = Paul likes coffee and Mary tea.
1\tPaul\tPaul\tPROPN\tNNP\t_\t2\tnsubj\t_\t_
2\tlikes\tlike\tVERB\tVBZ\t_\t0\troot\t_\t_
3\tcoffee\tcoffee\tNOUN\tNN\t_\t2\tobj\t_\t_
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t_\t_
5\tMary\tMary\tPROPN\tNNP\t_\t2\tconj\t_\t_
6\ttea\ttea\tNOUN\tNN\t_\t5\torphan\t_\t_

";
        let gap_doc = CoNLL::conll2doc(conj_case).unwrap();
        let no_gap_no_lex_no_conj = process_doc_with_options(
            &gap_doc,
            UdEnhancerOptions::new()
                .with_enhance_gapping(false)
                .with_enhance_conj_propagation(false)
                .with_enhance_lexicalization(false),
        )
        .unwrap();
        assert_eq!(no_gap_no_lex_no_conj.total_empty_nodes_created(), 0);
        assert_eq!(
            deps_of(&no_gap_no_lex_no_conj.document().sentences()[0], 5),
            "2:conj"
        );
        assert_eq!(
            deps_of(&no_gap_no_lex_no_conj.document().sentences()[0], 1),
            "2:nsubj"
        );
    }
}
