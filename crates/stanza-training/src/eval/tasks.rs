//! Task-specific evaluators for text classification, LangID, MWT, lemmatization, and morphseg.

// DD:DQ-199 — Rejects gold/prediction sample length mismatches via StanzaError::Evaluation (E512).
// DD:DQ-200 — Exposes pure-std Send + Sync report and option types without external concrete types.
// DD:DQ-210 — Implements evaluate_classification, evaluate_mwt, evaluate_lemma, and evaluate_morphseg.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use crate::confusion::{ClassMetrics, ConfusionMatrix};

use super::ScoreMetrics;

/// Options controlling [`evaluate_classification_with_options`] (sentiment and LangID).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ClassificationEvalOptions {
    /// When `true`, collapses hyphenated subtags (`zh-hans` -> `zh`) matching LangID `--merge_labels_for_eval`.
    pub merge_hyphen_prefix: bool,
    /// Optional explicit label remapping applied to both gold and predicted labels before scoring.
    pub remap_labels: BTreeMap<String, String>,
}

impl ClassificationEvalOptions {
    /// Creates default [`ClassificationEvalOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Self::merge_hyphen_prefix`].
    pub const fn with_merge_hyphen_prefix(mut self, merge: bool) -> Self {
        self.merge_hyphen_prefix = merge;
        self
    }

    /// Inserts a label mapping rule into [`Self::remap_labels`].
    pub fn with_remap(mut self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.remap_labels.insert(from.into(), to.into());
        self
    }
}

/// Evaluation report for text/sentiment classification and language identification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ClassificationEvalReport {
    /// Overall exact accuracy.
    pub accuracy: f64,
    /// Unweighted macro-averaged F1.
    pub macro_f1: f64,
    /// Micro-averaged F1.
    pub micro_f1: f64,
    /// Support-weighted F1.
    pub weighted_f1: f64,
    /// Per-class metrics keyed by deterministic sorted class label.
    pub per_class: BTreeMap<String, ClassMetrics>,
    /// Underlying [`ConfusionMatrix`].
    pub confusion: ConfusionMatrix,
    /// Total evaluated examples.
    pub total_examples: usize,
    /// Number of correctly predicted examples.
    pub correct_examples: usize,
}

impl ClassificationEvalReport {
    /// Renders a pure deterministic summary without writing to stdout.
    pub fn format_summary(&self) -> String {
        format!(
            "Classification: correct={}/{} accuracy={:.4} macro_f1={:.4} weighted_f1={:.4}",
            self.correct_examples,
            self.total_examples,
            self.accuracy,
            self.macro_f1,
            self.weighted_f1
        )
    }
}

/// Evaluates classification/LangID label sequences using default [`ClassificationEvalOptions`].
pub fn evaluate_classification<G, P>(
    gold: &[G],
    predicted: &[P],
) -> Result<ClassificationEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    evaluate_classification_with_options(gold, predicted, &ClassificationEvalOptions::default())
}

/// Evaluates classification/LangID label sequences using explicit [`ClassificationEvalOptions`].
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if `gold.len() != predicted.len()`.
pub fn evaluate_classification_with_options<G, P>(
    gold: &[G],
    predicted: &[P],
    options: &ClassificationEvalOptions,
) -> Result<ClassificationEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    if gold.len() != predicted.len() {
        return Err(StanzaError::evaluation(format!(
            "classification length mismatch: gold has {} items, predicted has {} items",
            gold.len(),
            predicted.len()
        )));
    }
    let norm = |raw: &str| -> String {
        let mapped = options.remap_labels.get(raw).map_or(raw, String::as_str);
        if options.merge_hyphen_prefix {
            mapped.split('-').next().unwrap_or(mapped).to_string()
        } else {
            mapped.to_string()
        }
    };

    let mut confusion = ConfusionMatrix::new();
    for (g, p) in gold.iter().zip(predicted.iter()) {
        confusion.record(norm(g.as_ref()), norm(p.as_ref()));
    }

    let per_class = confusion.per_class_metrics();
    Ok(ClassificationEvalReport {
        accuracy: confusion.accuracy(),
        macro_f1: confusion.macro_f1(),
        micro_f1: confusion.micro_f1(),
        weighted_f1: confusion.weighted_f1(),
        per_class,
        total_examples: confusion.total(),
        correct_examples: confusion.correct(),
        confusion,
    })
}

/// Evaluation report for multi-word token (MWT) expansion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MwtEvalReport {
    /// Fraction of tokens whose full expanded word sequence exactly matches gold.
    pub exact_match_accuracy: f64,
    /// Number of tokens with exact expanded word sequence match.
    pub exact_matches: usize,
    /// Total evaluated tokens.
    pub total_tokens: usize,
    /// Word-level LCS-aligned precision, recall, and F1 across all expanded words.
    pub word_metrics: ScoreMetrics,
}

impl MwtEvalReport {
    /// Renders a pure deterministic summary without writing to stdout.
    pub fn format_summary(&self) -> String {
        format!(
            "MWT: exact={}/{} ({:.2}%) word_P={:.2} word_R={:.2} word_F1={:.2}",
            self.exact_matches,
            self.total_tokens,
            self.exact_match_accuracy * 100.0,
            self.word_metrics.precision * 100.0,
            self.word_metrics.recall * 100.0,
            self.word_metrics.f1 * 100.0
        )
    }
}

/// Evaluates gold and predicted per-token MWT word expansions.
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if `gold.len() != predicted.len()`.
pub fn evaluate_mwt<G, P>(gold: &[Vec<G>], predicted: &[Vec<P>]) -> Result<MwtEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    if gold.len() != predicted.len() {
        return Err(StanzaError::evaluation(format!(
            "MWT evaluation length mismatch: gold has {} tokens, predicted has {} tokens",
            gold.len(),
            predicted.len()
        )));
    }

    let mut exact_matches = 0usize;
    let mut matched_words = 0usize;
    let mut gold_words = 0usize;
    let mut pred_words = 0usize;

    for (g_exp, p_exp) in gold.iter().zip(predicted.iter()) {
        let g_slice: Vec<&str> = g_exp.iter().map(AsRef::as_ref).collect();
        let p_slice: Vec<&str> = p_exp.iter().map(AsRef::as_ref).collect();
        if g_slice == p_slice {
            exact_matches += 1;
        }
        gold_words += g_slice.len();
        pred_words += p_slice.len();
        matched_words += lcs_len_case_insensitive(&g_slice, &p_slice);
    }

    let total_tokens = gold.len();
    let exact_match_accuracy = if total_tokens == 0 {
        0.0
    } else {
        exact_matches as f64 / total_tokens as f64
    };
    let word_metrics = ScoreMetrics::from_counts(matched_words, gold_words, pred_words, None);

    Ok(MwtEvalReport {
        exact_match_accuracy,
        exact_matches,
        total_tokens,
        word_metrics,
    })
}

/// Options controlling [`evaluate_lemma_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaEvalOptions {
    /// When `true` (default, matching CoNLL-18 `Lemmas`), gold `"_"` counts as matching any prediction.
    pub ignore_gold_underscore: bool,
    /// When `true` (default), compares lemmas case-sensitively.
    pub case_sensitive: bool,
}

impl Default for LemmaEvalOptions {
    fn default() -> Self {
        Self {
            ignore_gold_underscore: true,
            case_sensitive: true,
        }
    }
}

impl LemmaEvalOptions {
    /// Creates default [`LemmaEvalOptions`].
    pub const fn new() -> Self {
        Self {
            ignore_gold_underscore: true,
            case_sensitive: true,
        }
    }

    /// Sets [`Self::ignore_gold_underscore`].
    pub const fn with_ignore_gold_underscore(mut self, ignore: bool) -> Self {
        self.ignore_gold_underscore = ignore;
        self
    }

    /// Sets [`Self::case_sensitive`].
    pub const fn with_case_sensitive(mut self, case_sensitive: bool) -> Self {
        self.case_sensitive = case_sensitive;
        self
    }
}

/// Evaluation report for lemmatization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LemmaEvalReport {
    /// Lemma accuracy (`correct / total`).
    pub accuracy: f64,
    /// Underlying [`ScoreMetrics`].
    pub metrics: ScoreMetrics,
    /// Number of matched lemmas.
    pub correct: usize,
    /// Total evaluated words.
    pub total: usize,
}

impl LemmaEvalReport {
    /// Renders a pure deterministic summary without writing to stdout.
    pub fn format_summary(&self) -> String {
        format!(
            "Lemma: correct={}/{} accuracy={:.2}% F1={:.2}",
            self.correct,
            self.total,
            self.accuracy * 100.0,
            self.metrics.f1 * 100.0
        )
    }
}

/// Evaluates gold and predicted lemma sequences using default [`LemmaEvalOptions`].
pub fn evaluate_lemma<G, P>(gold: &[G], predicted: &[P]) -> Result<LemmaEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    evaluate_lemma_with_options(gold, predicted, &LemmaEvalOptions::default())
}

/// Evaluates gold and predicted lemma sequences using explicit [`LemmaEvalOptions`].
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if `gold.len() != predicted.len()`.
pub fn evaluate_lemma_with_options<G, P>(
    gold: &[G],
    predicted: &[P],
    options: &LemmaEvalOptions,
) -> Result<LemmaEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    if gold.len() != predicted.len() {
        return Err(StanzaError::evaluation(format!(
            "lemma evaluation length mismatch: gold has {} items, predicted has {} items",
            gold.len(),
            predicted.len()
        )));
    }
    let mut correct = 0usize;
    for (g, p) in gold.iter().zip(predicted.iter()) {
        let gs = g.as_ref();
        let ps = p.as_ref();
        let matched = if options.ignore_gold_underscore && gs == "_" {
            true
        } else if options.case_sensitive {
            gs == ps
        } else {
            gs.to_lowercase() == ps.to_lowercase()
        };
        if matched {
            correct += 1;
        }
    }
    let total = gold.len();
    let accuracy = if total == 0 {
        0.0
    } else {
        correct as f64 / total as f64
    };
    let metrics = ScoreMetrics::from_counts(correct, total, total, Some(total));
    Ok(LemmaEvalReport {
        accuracy,
        metrics,
        correct,
        total,
    })
}

/// Evaluation report for morphological segmentation (`morphseg`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MorphSegEvalReport {
    /// Fraction of words whose full morpheme list exactly matches gold.
    pub word_exact_accuracy: f64,
    /// Number of words with exact morpheme list match.
    pub exact_words: usize,
    /// Total evaluated words.
    pub total_words: usize,
    /// Morpheme-level multiset P/R/F1 across all words.
    pub morpheme_metrics: ScoreMetrics,
    /// Internal morpheme boundary-position P/R/F1 across all words.
    pub boundary_metrics: ScoreMetrics,
}

impl MorphSegEvalReport {
    /// Renders a pure deterministic summary without writing to stdout.
    pub fn format_summary(&self) -> String {
        format!(
            "MorphSeg: exact={}/{} ({:.2}%) morpheme_F1={:.2} boundary_F1={:.2}",
            self.exact_words,
            self.total_words,
            self.word_exact_accuracy * 100.0,
            self.morpheme_metrics.f1 * 100.0,
            self.boundary_metrics.f1 * 100.0
        )
    }
}

/// Evaluates gold and predicted per-word morpheme segmentations (e.g., `["dog", "s"]`).
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if `gold.len() != predicted.len()`.
pub fn evaluate_morphseg<G, P>(gold: &[Vec<G>], predicted: &[Vec<P>]) -> Result<MorphSegEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    if gold.len() != predicted.len() {
        return Err(StanzaError::evaluation(format!(
            "morphseg evaluation length mismatch: gold has {} words, predicted has {} words",
            gold.len(),
            predicted.len()
        )));
    }

    let mut exact_words = 0usize;
    let mut morph_matched = 0usize;
    let mut morph_gold = 0usize;
    let mut morph_pred = 0usize;
    let mut bound_matched = 0usize;
    let mut bound_gold = 0usize;
    let mut bound_pred = 0usize;

    for (g_word, p_word) in gold.iter().zip(predicted.iter()) {
        let g_seg: Vec<&str> = g_word.iter().map(AsRef::as_ref).collect();
        let p_seg: Vec<&str> = p_word.iter().map(AsRef::as_ref).collect();
        if g_seg == p_seg {
            exact_words += 1;
        }

        // Morpheme multiset match.
        let mut g_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for &m in &g_seg {
            *g_counts.entry(m).or_insert(0) += 1;
        }
        let mut p_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for &m in &p_seg {
            *p_counts.entry(m).or_insert(0) += 1;
        }
        morph_gold += g_seg.len();
        morph_pred += p_seg.len();
        for (m, &pc) in &p_counts {
            if let Some(&gc) = g_counts.get(m) {
                morph_matched += pc.min(gc);
            }
        }

        // Internal character split boundary match.
        let g_bounds = morpheme_boundaries(&g_seg);
        let p_bounds = morpheme_boundaries(&p_seg);
        bound_gold += g_bounds.len();
        bound_pred += p_bounds.len();
        bound_matched += g_bounds.intersection(&p_bounds).count();
    }

    let total_words = gold.len();
    let word_exact_accuracy = if total_words == 0 {
        0.0
    } else {
        exact_words as f64 / total_words as f64
    };

    Ok(MorphSegEvalReport {
        word_exact_accuracy,
        exact_words,
        total_words,
        morpheme_metrics: ScoreMetrics::from_counts(morph_matched, morph_gold, morph_pred, None),
        boundary_metrics: ScoreMetrics::from_counts(bound_matched, bound_gold, bound_pred, None),
    })
}

fn morpheme_boundaries(segments: &[&str]) -> BTreeSet<usize> {
    let mut bounds = BTreeSet::new();
    let mut offset = 0usize;
    for (idx, seg) in segments.iter().enumerate() {
        offset += seg.chars().count();
        if idx + 1 < segments.len() {
            bounds.insert(offset);
        }
    }
    bounds
}

fn lcs_len_case_insensitive(a: &[&str], b: &[&str]) -> usize {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return 0;
    }
    let a_low: Vec<String> = a.iter().map(|s| s.to_lowercase()).collect();
    let b_low: Vec<String> = b.iter().map(|s| s.to_lowercase()).collect();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a_low[i] == b_low[j] {
                1 + dp[i + 1][j + 1]
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    dp[0][0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn task_eval_types_are_send_and_sync() {
        assert_send_sync::<ClassificationEvalOptions>();
        assert_send_sync::<ClassificationEvalReport>();
        assert_send_sync::<MwtEvalReport>();
        assert_send_sync::<LemmaEvalOptions>();
        assert_send_sync::<LemmaEvalReport>();
        assert_send_sync::<MorphSegEvalReport>();
    }

    #[test]
    fn classification_mwt_lemma_and_morphseg_evaluators_and_e512_work() {
        // Classification with LangID hyphen prefix merging
        let cls_opts = ClassificationEvalOptions::new().with_merge_hyphen_prefix(true);
        let cls = evaluate_classification_with_options(
            &["zh-hans", "en", "fr"],
            &["zh-hant", "en", "de"],
            &cls_opts,
        )
        .unwrap();
        assert_eq!(cls.correct_examples, 2);
        assert_eq!(cls.total_examples, 3);
        assert!(cls.format_summary().contains("Classification:"));
        assert_eq!(
            evaluate_classification(&["a"], &["a", "b"])
                .unwrap_err()
                .code(),
            "E512"
        );

        // MWT evaluation
        let mwt = evaluate_mwt(
            &[vec!["de", "el"], vec!["a", "el"]],
            &[vec!["de", "el"], vec!["al"]],
        )
        .unwrap();
        assert_eq!(mwt.exact_matches, 1);
        assert_eq!(mwt.word_metrics.correct, 2);
        assert!(mwt.format_summary().contains("MWT:"));
        assert_eq!(
            evaluate_mwt(&[vec!["a"]], &Vec::<Vec<&str>>::new())
                .unwrap_err()
                .code(),
            "E512"
        );

        // Lemma evaluation with gold "_" wildcard
        let lem = evaluate_lemma(&["run", "_", "dog"], &["run", "anything", "cat"]).unwrap();
        assert_eq!(lem.correct, 2);
        assert_eq!(lem.total, 3);
        assert!(lem.format_summary().contains("Lemma:"));
        let lem_strict = evaluate_lemma_with_options(
            &["run", "_"],
            &["run", "anything"],
            &LemmaEvalOptions::new().with_ignore_gold_underscore(false),
        )
        .unwrap();
        assert_eq!(lem_strict.correct, 1);

        // MorphSeg evaluation
        let ms = evaluate_morphseg(
            &[vec!["dog", "s"], vec!["un", "kind", "ness"]],
            &[vec!["dog", "s"], vec!["unkind", "ness"]],
        )
        .unwrap();
        assert_eq!(ms.exact_words, 1);
        assert_eq!(ms.boundary_metrics.correct, 2); // boundary at 3 in "dogs" + boundary at 6 in "unkindness"
        assert_eq!(ms.boundary_metrics.gold_total, 3);
        assert_eq!(ms.boundary_metrics.system_total, 2);
        assert!(ms.format_summary().contains("MorphSeg:"));
    }
}
