//! Deterministic confusion matrix and error-analysis formatting matching `stanza/utils/confusion.py`.

// DD:DQ-41 — Implements the confusion matrix utilities migrated from layer-2 to layer-8.
// DD:DQ-199 — Reports gold/prediction sequence length mismatches via StanzaError::Evaluation (E512).
// DD:DQ-200 — Uses deterministic BTreeMap aggregation and keeps all public types Send + Sync.
// DD:DQ-208 — Implements ConfusionMatrix, ClassMetrics, ConfusionFormatOptions, and format_confusion.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

const DEFAULT_CONDENSE_WIDTH_THRESHOLD: usize = 150;
const MIN_COLUMN_WIDTH: usize = 5;

/// Per-class one-vs-rest precision, recall, F1, and support counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ClassMetrics {
    /// Class label name.
    pub label: String,
    /// True positives (`confusion[label][label]`).
    pub tp: usize,
    /// False positives (predicted `label`, gold != `label`).
    pub fp: usize,
    /// False negatives (gold `label`, predicted != `label`).
    pub fn_count: usize,
    /// Total gold instances (`tp + fn_count`).
    pub support: usize,
    /// Precision `tp / (tp + fp)` (`0.0` when never predicted).
    pub precision: f64,
    /// Recall `tp / (tp + fn_count)` (`0.0` when absent from gold).
    pub recall: f64,
    /// Harmonic mean of precision and recall (`0.0` when both are `0.0`).
    pub f1: f64,
}

/// Single off-diagonal confusion pair `(gold, predicted, count)` for error analysis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConfusionEntry {
    /// Gold (true) class label.
    pub gold: String,
    /// Predicted class label.
    pub predicted: String,
    /// Number of occurrences of this confusion pair.
    pub count: usize,
}

/// Options controlling [`ConfusionMatrix::format_confusion`] rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConfusionFormatOptions {
    /// Explicit ordered label list for rows and columns; `None` infers and sorts labels automatically.
    pub labels: Option<Vec<String>>,
    /// Replace zero cells with blank spaces instead of `0`.
    pub hide_zeroes: bool,
    /// Omit labels whose entire row/column is zero (effective only when `labels` is `None`).
    pub hide_blank: bool,
    /// Transpose rows and columns so rows are predicted labels and columns are gold (`p\t` corner).
    pub transpose: bool,
    /// Auto-condense BIO/BIOES prefixes when `column_width * num_cols` exceeds this width (default: `150`).
    pub condense_width_threshold: usize,
}

impl Default for ConfusionFormatOptions {
    fn default() -> Self {
        Self {
            labels: None,
            hide_zeroes: false,
            hide_blank: false,
            transpose: false,
            condense_width_threshold: DEFAULT_CONDENSE_WIDTH_THRESHOLD,
        }
    }
}

impl ConfusionFormatOptions {
    /// Creates default [`ConfusionFormatOptions`] matching `confusion.py`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets explicit display [`Self::labels`].
    pub fn with_labels(mut self, labels: Vec<String>) -> Self {
        self.labels = Some(labels);
        self
    }

    /// Sets [`Self::hide_zeroes`].
    pub const fn with_hide_zeroes(mut self, hide_zeroes: bool) -> Self {
        self.hide_zeroes = hide_zeroes;
        self
    }

    /// Sets [`Self::hide_blank`].
    pub const fn with_hide_blank(mut self, hide_blank: bool) -> Self {
        self.hide_blank = hide_blank;
        self
    }

    /// Sets [`Self::transpose`].
    pub const fn with_transpose(mut self, transpose: bool) -> Self {
        self.transpose = transpose;
        self
    }

    /// Sets [`Self::condense_width_threshold`].
    pub const fn with_condense_width_threshold(mut self, threshold: usize) -> Self {
        self.condense_width_threshold = threshold;
        self
    }
}

/// Deterministic confusion matrix indexed by `(gold_label, predicted_label)`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ConfusionMatrix {
    counts: BTreeMap<(String, String), usize>,
}

impl ConfusionMatrix {
    /// Creates an empty [`ConfusionMatrix`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a [`ConfusionMatrix`] from aligned `gold` and `predicted` label slices.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Evaluation`] (`E512`) if `gold.len() != predicted.len()`.
    pub fn from_pairs<G, P>(gold: &[G], predicted: &[P]) -> Result<Self>
    where
        G: AsRef<str>,
        P: AsRef<str>,
    {
        let mut matrix = Self::new();
        matrix.record_batch(gold, predicted)?;
        Ok(matrix)
    }

    /// Records a single `(gold, predicted)` observation.
    pub fn record(&mut self, gold: impl Into<String>, predicted: impl Into<String>) {
        self.record_count(gold, predicted, 1);
    }

    /// Adds `count` occurrences for `(gold, predicted)`.
    pub fn record_count(
        &mut self,
        gold: impl Into<String>,
        predicted: impl Into<String>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let key = (gold.into(), predicted.into());
        let entry = self.counts.entry(key).or_insert(0);
        *entry = entry.saturating_add(count);
    }

    /// Records aligned `gold` and `predicted` label sequences.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Evaluation`] (`E512`) if `gold.len() != predicted.len()`.
    pub fn record_batch<G, P>(&mut self, gold: &[G], predicted: &[P]) -> Result<()>
    where
        G: AsRef<str>,
        P: AsRef<str>,
    {
        if gold.len() != predicted.len() {
            return Err(StanzaError::evaluation(format!(
                "confusion matrix length mismatch: gold has {} items, predicted has {} items",
                gold.len(),
                predicted.len()
            )));
        }
        for (g, p) in gold.iter().zip(predicted.iter()) {
            self.record(g.as_ref(), p.as_ref());
        }
        Ok(())
    }

    /// Merges all counts from `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        for ((g, p), &count) in &other.counts {
            self.record_count(g.clone(), p.clone(), count);
        }
    }

    /// Returns the count stored in cell `(gold, predicted)`.
    pub fn count(&self, gold: &str, predicted: &str) -> usize {
        self.counts
            .get(&(gold.to_string(), predicted.to_string()))
            .copied()
            .unwrap_or(0)
    }

    /// Returns the total number of recorded observations.
    pub fn total(&self) -> usize {
        self.counts.values().copied().sum()
    }

    /// Returns the number of correct predictions (diagonal sum).
    pub fn correct(&self) -> usize {
        self.counts
            .iter()
            .filter(|((g, p), _)| g == p)
            .map(|(_, &c)| c)
            .sum()
    }

    /// Returns `true` when zero observations have been recorded.
    pub fn is_empty(&self) -> bool {
        self.total() == 0
    }

    /// Returns all unique labels observed as either gold or predicted in sorted order.
    pub fn labels(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for (g, p) in self.counts.keys() {
            set.insert(g.clone());
            set.insert(p.clone());
        }
        set.into_iter().collect()
    }

    /// Returns overall accuracy (`correct / total`), or `0.0` when empty.
    pub fn accuracy(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            self.correct() as f64 / total as f64
        }
    }

    /// Computes per-class precision, recall, F1, and support keyed by deterministic sorted label.
    pub fn per_class_metrics(&self) -> BTreeMap<String, ClassMetrics> {
        let labels = self.labels();
        let mut results = BTreeMap::new();
        for label in labels {
            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut fn_count = 0usize;
            for ((g, p), &c) in &self.counts {
                if g == &label && p == &label {
                    tp += c;
                } else if g == &label {
                    fn_count += c;
                } else if p == &label {
                    fp += c;
                }
            }
            let precision = if tp + fp == 0 {
                0.0
            } else {
                tp as f64 / (tp + fp) as f64
            };
            let recall = if tp + fn_count == 0 {
                0.0
            } else {
                tp as f64 / (tp + fn_count) as f64
            };
            let f1 = if precision + recall == 0.0 {
                0.0
            } else {
                2.0 * precision * recall / (precision + recall)
            };
            results.insert(
                label.clone(),
                ClassMetrics {
                    label,
                    tp,
                    fp,
                    fn_count,
                    support: tp + fn_count,
                    precision,
                    recall,
                    f1,
                },
            );
        }
        results
    }

    /// Returns unweighted macro-averaged F1 across all observed labels (`0.0` when empty).
    pub fn macro_f1(&self) -> f64 {
        let per_class = self.per_class_metrics();
        if per_class.is_empty() {
            return 0.0;
        }
        let sum: f64 = per_class.values().map(|m| m.f1).sum();
        sum / per_class.len() as f64
    }

    /// Returns micro-averaged F1 across all classes (equals accuracy in single-label classification).
    pub fn micro_f1(&self) -> f64 {
        let per_class = self.per_class_metrics();
        let total_tp: usize = per_class.values().map(|m| m.tp).sum();
        let total_fp: usize = per_class.values().map(|m| m.fp).sum();
        let total_fn: usize = per_class.values().map(|m| m.fn_count).sum();
        let denom = 2 * total_tp + total_fp + total_fn;
        if denom == 0 {
            0.0
        } else {
            (2 * total_tp) as f64 / denom as f64
        }
    }

    /// Returns support-weighted F1 across all classes (`0.0` when empty).
    pub fn weighted_f1(&self) -> f64 {
        self.weighted_f1_excluding(&[])
    }

    /// Returns support-weighted F1 excluding any label listed in `exclude`.
    pub fn weighted_f1_excluding(&self, exclude: &[&str]) -> f64 {
        let per_class = self.per_class_metrics();
        let mut weighted_sum = 0.0_f64;
        let mut total_support = 0usize;
        for (label, metrics) in &per_class {
            if exclude.contains(&label.as_str()) {
                continue;
            }
            weighted_sum += metrics.f1 * metrics.support as f64;
            total_support += metrics.support;
        }
        if total_support == 0 {
            0.0
        } else {
            weighted_sum / total_support as f64
        }
    }

    /// Returns up to `limit` most frequent off-diagonal confusions sorted by count descending,
    /// breaking ties deterministically by `(gold, predicted)`.
    pub fn top_confusions(&self, limit: usize) -> Vec<ConfusionEntry> {
        let mut entries: Vec<ConfusionEntry> = self
            .counts
            .iter()
            .filter(|((g, p), c)| g != p && **c > 0)
            .map(|((g, p), &c)| ConfusionEntry {
                gold: g.clone(),
                predicted: p.clone(),
                count: c,
            })
            .collect();
        entries.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.gold.cmp(&b.gold))
                .then_with(|| a.predicted.cmp(&b.predicted))
        });
        entries.truncate(limit);
        entries
    }

    /// Strips BIO/BIOES prefixes (everything up to and including the first `-`) and merges counts,
    /// mirroring `confusion.py::condense_ner_labels`.
    pub fn condense_ner_labels(&self) -> Self {
        let mut condensed = Self::new();
        for ((g, p), &c) in &self.counts {
            let ng = strip_prefix_at_first_hyphen(g);
            let np = strip_prefix_at_first_hyphen(p);
            condensed.record_count(ng, np, c);
        }
        condensed
    }

    /// Renders a pure, deterministic confusion matrix table matching `stanza/utils/confusion.py`.
    pub fn format_confusion(&self, options: &ConfusionFormatOptions) -> String {
        // DD:DQ-208 — Preserves confusion.py BIES/O sorting, 150-char auto-condensing, and t\p layout.
        let working = if options.transpose {
            let mut transposed = Self::new();
            for ((g, p), &c) in &self.counts {
                transposed.record_count(p.clone(), g.clone(), c);
            }
            transposed
        } else {
            self.clone()
        };

        let (mut gold_labels, mut pred_labels) = match &options.labels {
            Some(explicit) => (explicit.clone(), explicit.clone()),
            None => {
                let mut g_set = BTreeSet::new();
                let mut p_set = BTreeSet::new();
                for ((g, p), &c) in &working.counts {
                    if !options.hide_blank || c != 0 {
                        g_set.insert(g.clone());
                        p_set.insert(p.clone());
                    }
                }
                if !options.hide_blank {
                    let union: BTreeSet<String> = g_set.union(&p_set).cloned().collect();
                    g_set = union.clone();
                    p_set = union;
                }
                (sort_confusion_labels(g_set), sort_confusion_labels(p_set))
            }
        };

        let mut columnwidth = pred_labels
            .iter()
            .map(|l| l.chars().count())
            .chain(gold_labels.iter().map(|l| l.chars().count()))
            .max()
            .unwrap_or(0)
            .max(MIN_COLUMN_WIDTH);

        for g in &gold_labels {
            for p in &pred_labels {
                let val_len = working.count(g, p).to_string().len();
                columnwidth = columnwidth.max(val_len);
            }
        }

        let display_matrix =
            if columnwidth.saturating_mul(pred_labels.len()) > options.condense_width_threshold {
                let (condensed, new_g, new_p) =
                    condense_matrix_with_order(&working, &gold_labels, &pred_labels);
                gold_labels = new_g;
                pred_labels = new_p;
                columnwidth = pred_labels
                    .iter()
                    .map(|l| l.chars().count())
                    .chain(gold_labels.iter().map(|l| l.chars().count()))
                    .max()
                    .unwrap_or(0)
                    .max(MIN_COLUMN_WIDTH);
                for g in &gold_labels {
                    for p in &pred_labels {
                        let val_len = condensed.count(g, p).to_string().len();
                        columnwidth = columnwidth.max(val_len);
                    }
                }
                condensed
            } else {
                working
            };

        let empty_cell = " ".repeat(columnwidth);
        let corner_label = if options.transpose { "p\\t" } else { "t\\p" };
        let pad_each = columnwidth.saturating_sub(3) / 2;
        let mut fst_empty_cell = format!(
            "{}{}{}",
            " ".repeat(pad_each),
            corner_label,
            " ".repeat(pad_each)
        );
        if fst_empty_cell.len() < columnwidth {
            fst_empty_cell = format!(
                "{}{}",
                " ".repeat(columnwidth - fst_empty_cell.len()),
                fst_empty_cell
            );
        }

        let mut header = format!("    {fst_empty_cell} ");
        for label in &pred_labels {
            header.push_str(&format!("{label:>columnwidth$} "));
        }
        let mut lines = vec![header.trim_end().to_string()];

        for g in &gold_labels {
            let mut row = format!("    {g:>columnwidth$} ");
            for p in &pred_labels {
                let c = display_matrix.count(g, p);
                if options.hide_zeroes && c == 0 {
                    row.push_str(&empty_cell);
                } else {
                    row.push_str(&format!("{c:>columnwidth$}"));
                }
                row.push(' ');
            }
            lines.push(row.trim_end().to_string());
        }

        lines.join("\n")
    }

    /// Formats per-label precision, recall, F1, and gold support lines matching
    /// `confusion.py::format_label_f1`.
    pub fn format_label_f1(&self, output_latex: bool) -> Vec<String> {
        let per_class = self.per_class_metrics();
        if per_class.is_empty() {
            return Vec::new();
        }
        let max_len = per_class
            .keys()
            .map(|k| k.chars().count())
            .max()
            .unwrap_or(1);
        let mut lines = Vec::new();
        if output_latex {
            lines.push(r"\begin{tabular}{lrr}".to_string());
            lines.push(r"Reln & F1 & Total \\".to_string());
            for (label, m) in &per_class {
                lines.push(format!("{label} & {:.4} & {} \\\\", m.f1, m.support));
            }
            lines.push(r"\end{tabular}".to_string());
        } else {
            for (label, m) in &per_class {
                lines.push(format!(
                    "{label:>max_len$}: p {:.4} r {:.4} f1 {:.4} ({} actual)",
                    m.precision, m.recall, m.f1, m.support
                ));
            }
        }
        lines
    }
}

fn strip_prefix_at_first_hyphen(label: &str) -> String {
    match label.split_once('-') {
        Some((_, rest)) => rest.to_string(),
        None => label.to_string(),
    }
}

fn condense_matrix_with_order(
    matrix: &ConfusionMatrix,
    gold_labels: &[String],
    pred_labels: &[String],
) -> (ConfusionMatrix, Vec<String>, Vec<String>) {
    let mut condensed = ConfusionMatrix::new();
    let mut new_gold = Vec::new();
    let mut new_pred = Vec::new();
    for g in gold_labels {
        let ng = strip_prefix_at_first_hyphen(g);
        if !new_gold.contains(&ng) {
            new_gold.push(ng.clone());
        }
        for p in pred_labels {
            let np = strip_prefix_at_first_hyphen(p);
            if !new_pred.contains(&np) {
                new_pred.push(np.clone());
            }
            let c = matrix.count(g, p);
            if c > 0 {
                condensed.record_count(ng.clone(), np, c);
            }
        }
    }
    (condensed, new_gold, new_pred)
}

fn is_bies_tag(label: &str) -> bool {
    let bytes = label.as_bytes();
    bytes.len() > 2
        && matches!(bytes[0], b'B' | b'I' | b'E' | b'S')
        && matches!(bytes[1], b'-' | b'_')
}

fn sort_confusion_labels(mut labels: BTreeSet<String>) -> Vec<String> {
    let had_o = labels.remove("O");
    let mut sorted: Vec<String> = labels.into_iter().collect();
    if !sorted.is_empty() && sorted.iter().all(|x| is_bies_tag(x)) {
        sorted.sort_by(|a, b| a[2..].cmp(&b[2..]).then_with(|| a[..1].cmp(&b[..1])));
    }
    if had_o {
        sorted.insert(0, "O".to_string());
    }
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn confusion_types_are_send_and_sync() {
        assert_send_sync::<ConfusionMatrix>();
        assert_send_sync::<ClassMetrics>();
        assert_send_sync::<ConfusionEntry>();
        assert_send_sync::<ConfusionFormatOptions>();
    }

    #[test]
    fn metrics_top_confusions_merge_and_mismatch_error_work() {
        let mut cm = ConfusionMatrix::new();
        cm.record_count("NOUN", "NOUN", 50);
        cm.record_count("NOUN", "VERB", 3);
        cm.record_count("VERB", "NOUN", 1);
        cm.record_count("VERB", "VERB", 40);

        assert_eq!(cm.correct(), 90);
        assert_eq!(cm.total(), 94);
        assert!((cm.accuracy() - (90.0 / 94.0)).abs() < 1e-12);
        assert!((cm.micro_f1() - cm.accuracy()).abs() < 1e-12);

        let per_class = cm.per_class_metrics();
        assert!((per_class["NOUN"].f1 - 0.9615384615384616).abs() < 1e-12);
        assert!((per_class["VERB"].f1 - 0.9523809523809524).abs() < 1e-12);
        assert!((cm.macro_f1() - 0.956959706959707).abs() < 1e-12);
        assert!((cm.weighted_f1() - 0.9575442288208247).abs() < 1e-12);
        assert!((cm.weighted_f1_excluding(&["NOUN"]) - 0.9523809523809524).abs() < 1e-12);

        let top = cm.top_confusions(1);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].gold, "NOUN");
        assert_eq!(top[0].predicted, "VERB");
        assert_eq!(top[0].count, 3);

        let table = cm.format_confusion(&ConfusionFormatOptions::new());
        assert!(table.contains("t\\p"));
        assert!(table.contains("NOUN"));
        assert!(table.contains("50"));

        let transposed = cm.format_confusion(&ConfusionFormatOptions::new().with_transpose(true));
        assert!(transposed.contains("p\\t"));

        let err = ConfusionMatrix::from_pairs(&["A", "B"], &["A"]).unwrap_err();
        assert_eq!(err.code(), "E512");
    }

    #[test]
    fn bies_sorting_hide_zeroes_and_wide_auto_condense_work() {
        let mut cm = ConfusionMatrix::new();
        cm.record("O", "O");
        cm.record("B-PER", "B-PER");
        cm.record("E-PER", "E-PER");
        cm.record("S-LOC", "S-LOC");

        let rendered = cm.format_confusion(&ConfusionFormatOptions::new().with_hide_zeroes(true));
        let header = rendered.lines().next().unwrap();
        let o_pos = header.find("O").unwrap();
        let loc_pos = header.find("S-LOC").unwrap();
        let bper_pos = header.find("B-PER").unwrap();
        let eper_pos = header.find("E-PER").unwrap();
        assert!(o_pos < loc_pos && loc_pos < bper_pos && bper_pos < eper_pos);

        // Force auto-condensing with a tight threshold.
        let condensed_table =
            cm.format_confusion(&ConfusionFormatOptions::new().with_condense_width_threshold(10));
        let condensed_header = condensed_table.lines().next().unwrap();
        assert!(condensed_header.contains("LOC"));
        assert!(condensed_header.contains("PER"));
        assert!(!condensed_header.contains("B-PER"));
    }
}
