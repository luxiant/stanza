//! Standard pure-Rust NLP evaluation suite covering UD CoNLL-18, Evalb/Parseval, NER,
//! classification/MWT/Lemma/MorphSeg, and CoNLL-2012 Coreference.

// DD:DQ-206 — Exposes pure-Rust CoNLL-18 Universal Dependencies evaluator.
// DD:DQ-207 — Exposes pure-Rust Evalb/Parseval evaluator and PTB treebank I/O & statistics.
// DD:DQ-209 — Exposes pure-Rust BIO/BIOES NER span and token evaluator.
// DD:DQ-210 — Exposes task-specific evaluators for classification, LangID, MWT, Lemma, and MorphSeg.
// DD:DQ-211 — Exposes pure-Rust Hungarian-matching CoNLL-2012 coreference evaluator.

use serde::{Deserialize, Serialize};

/// Pure-Rust CoNLL-18 Universal Dependencies official evaluator.
pub mod conll18;
/// Pure-Rust CoNLL-2012 document-level coreference evaluator (MUC, B³, CEAF-e, LEA, Mentions).
pub mod coref;
/// Pure-Rust Evalb/Parseval constituency evaluator and PTB treebank corpus I/O & stats.
pub mod evalb;
/// Pure-Rust BIO/BIOES NER entity-span and token-level F1 evaluator.
pub mod ner;
/// Task-specific evaluators for classification, LangID, MWT, Lemma, and MorphSeg.
pub mod tasks;

/// Unified precision, recall, F1, optional aligned accuracy, and raw counts record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ScoreMetrics {
    /// Precision in `[0.0, 1.0]` (`0.0` when `system_total == 0`).
    pub precision: f64,
    /// Recall in `[0.0, 1.0]` (`0.0` when `gold_total == 0`).
    pub recall: f64,
    /// Harmonic mean F1 in `[0.0, 1.0]`.
    pub f1: f64,
    /// Optional accuracy over aligned items (used by CoNLL-18 word-level metrics).
    pub aligned_accuracy: Option<f64>,
    /// Number of matched/correct items (rounded for fractional coref numerators).
    pub correct: usize,
    /// Total gold items (or rounded denominator).
    pub gold_total: usize,
    /// Total system/predicted items (or rounded denominator).
    pub system_total: usize,
    /// Optional total aligned items.
    pub aligned_total: Option<usize>,
}

impl ScoreMetrics {
    /// Computes [`ScoreMetrics`] from discrete integer match counts.
    pub fn from_counts(
        correct: usize,
        gold_total: usize,
        system_total: usize,
        aligned_total: Option<usize>,
    ) -> Self {
        let precision = if system_total == 0 {
            0.0
        } else {
            correct as f64 / system_total as f64
        };
        let recall = if gold_total == 0 {
            0.0
        } else {
            correct as f64 / gold_total as f64
        };
        let f1 = if gold_total + system_total == 0 {
            0.0
        } else {
            (2.0 * correct as f64) / (gold_total + system_total) as f64
        };
        let aligned_accuracy = aligned_total.map(|aligned| {
            if aligned == 0 {
                0.0
            } else {
                correct as f64 / aligned as f64
            }
        });
        Self {
            precision,
            recall,
            f1,
            aligned_accuracy,
            correct,
            gold_total,
            system_total,
            aligned_total,
        }
    }

    /// Computes [`ScoreMetrics`] directly from continuous precision and recall values in `[0.0, 1.0]`.
    pub fn from_pr(precision: f64, recall: f64) -> Self {
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        Self {
            precision,
            recall,
            f1,
            aligned_accuracy: None,
            correct: 0,
            gold_total: 0,
            system_total: 0,
            aligned_total: None,
        }
    }
}

pub use conll18::{
    CONLL18_CORE_METRICS, CONTENT_DEPRELS, Conll18EnhancementFilters, Conll18EvalOptions,
    Conll18EvalReport, FUNCTIONAL_DEPRELS, UNIVERSAL_FEATURES, evaluate_conllu_file,
    evaluate_conllu_file_with_options, evaluate_conllu_str, evaluate_conllu_str_with_options,
    evaluate_documents, evaluate_documents_with_options,
};
pub use coref::{
    CorefAggregationMode, CorefEvalOptions, CorefEvalReport, CorefSpanKey, evaluate_coref_clusters,
    evaluate_coref_clusters_with_options, evaluate_coref_documents,
    evaluate_coref_documents_with_options,
};
pub use evalb::{
    EVALB_IGNORED_PUNCT_TAGS, EVALB_IGNORED_PUNCT_WORDS, EVALB_START_SYMBOLS, EvalbOptions,
    EvalbReport, TreebankStats, evaluate_ptb_files, evaluate_ptb_files_with_options,
    evaluate_ptb_str, evaluate_ptb_str_with_options, evaluate_trees, evaluate_trees_with_options,
    read_treebank_file, write_treebank_file,
};
pub use ner::{
    NerEvalOptions, NerEvalReport, evaluate_ner_documents, evaluate_ner_documents_with_options,
    evaluate_ner_tags, evaluate_ner_tags_with_options,
};
pub use tasks::{
    ClassificationEvalOptions, ClassificationEvalReport, LemmaEvalOptions, LemmaEvalReport,
    MorphSegEvalReport, MwtEvalReport, evaluate_classification,
    evaluate_classification_with_options, evaluate_lemma, evaluate_lemma_with_options,
    evaluate_morphseg, evaluate_mwt,
};
