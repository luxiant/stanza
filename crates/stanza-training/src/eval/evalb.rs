//! Pure-Rust Evalb/Parseval constituency evaluator and PTB treebank I/O & statistics.
//!
//! Replaces Java CoreNLP `EvaluateExternalParser` (`rej:java-corenlp-bridge`) with a pure
//! standard-library implementation of CoreNLP `TreeCollinizer` + `Evalb` + `CBEval` plus the
//! PTB corpus I/O and 9 static statistics methods delegated from layer-2 (`DQ-33`, `DQ-44`).

// DD:DQ-33 — Implements PTB treebank corpus I/O and TreebankStats delegated from layer-2 stanza-doc.
// DD:DQ-44 — Consolidates parse_tree.py static corpus statistics into layer-8 TreebankStats.
// DD:DQ-199 — Reports treebank length and leaf-yield mismatches via StanzaError::Evaluation (E512).
// DD:DQ-200 — Exposes pure-std Send + Sync report and option types without external concrete types.
// DD:DQ-207 — Implements pure-Rust Evalb/Parseval evaluator with CoreNLP Collinizer parity.
// DD:rej:java-corenlp-bridge — Evaluates constituency trees in pure Rust without launching a JVM.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_doc::tree::Tree;
use stanza_infra::{Result, StanzaError};

/// Default Penn Treebank EVALB-ignored punctuation POS tags (`PennTreebankLanguagePack`).
pub const EVALB_IGNORED_PUNCT_TAGS: [&str; 5] = ["''", "``", ".", ":", ","];

/// Default Penn Treebank punctuation surface words (`PennTreebankLanguagePack::pennPunctWords`).
pub const EVALB_IGNORED_PUNCT_WORDS: [&str; 21] = [
    "{", "}", "''", "'", "``", "`", "-LRB-", "-RRB-", "(", ")", "-LCB-", "-RCB-", ".", "?", "!",
    ",", ":", "-", "--", "...", ";",
];

/// Default treebank root wrapper symbols stripped prior to bracket extraction.
pub const EVALB_START_SYMBOLS: [&str; 2] = ["ROOT", "TOP"];

/// Configurable options controlling pure-Rust Evalb/Parseval evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EvalbOptions {
    /// Strip top-level start symbols (`ROOT`, `TOP`) before extracting phrasal brackets (default: `true`).
    pub strip_root_symbols: bool,
    /// Remove gold-aligned punctuation preterminals before evaluation (default: `true`).
    pub delete_punctuation: bool,
    /// Normalize `PRT` constituent labels to `ADVP` per Collins/CoreNLP `TreeCollinizer` (default: `true`).
    pub normalize_prt_to_advp: bool,
    /// Truncate functional/coindex suffixes (`-`, `=`, `|`, `#`, `^`, `~`, `_`, `[`) on labels (default: `true`).
    pub simplify_categories: bool,
    /// When `false` (CoreNLP `Evalb` default), compares bracket sets; when `true`, compares multisets.
    pub allow_multiset_brackets: bool,
    /// When `true`, rejects pairs whose leaf surface forms differ (default: `true`).
    pub require_matching_words: bool,
    /// Optional maximum gold sentence yield length; longer trees are skipped and counted in `skipped_trees`.
    pub max_sentence_length: Option<usize>,
    /// Preterminal tags treated as ignored punctuation when `delete_punctuation == true`.
    pub ignored_punct_tags: Vec<String>,
    /// Leaf surface words treated as ignored punctuation when `delete_punctuation == true`.
    pub ignored_punct_words: Vec<String>,
    /// Start symbols stripped when `strip_root_symbols == true`.
    pub start_symbols: Vec<String>,
}

impl Default for EvalbOptions {
    fn default() -> Self {
        Self {
            strip_root_symbols: true,
            delete_punctuation: true,
            normalize_prt_to_advp: true,
            simplify_categories: true,
            allow_multiset_brackets: false,
            require_matching_words: true,
            max_sentence_length: None,
            ignored_punct_tags: EVALB_IGNORED_PUNCT_TAGS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            ignored_punct_words: EVALB_IGNORED_PUNCT_WORDS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            start_symbols: EVALB_START_SYMBOLS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }
}

impl EvalbOptions {
    /// Creates [`EvalbOptions`] with CoreNLP `TreeCollinizer` + `Evalb` defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Self::strip_root_symbols`].
    pub const fn with_strip_root_symbols(mut self, strip: bool) -> Self {
        self.strip_root_symbols = strip;
        self
    }

    /// Sets [`Self::delete_punctuation`].
    pub const fn with_delete_punctuation(mut self, delete: bool) -> Self {
        self.delete_punctuation = delete;
        self
    }

    /// Sets [`Self::normalize_prt_to_advp`].
    pub const fn with_normalize_prt_to_advp(mut self, normalize: bool) -> Self {
        self.normalize_prt_to_advp = normalize;
        self
    }

    /// Sets [`Self::simplify_categories`].
    pub const fn with_simplify_categories(mut self, simplify: bool) -> Self {
        self.simplify_categories = simplify;
        self
    }

    /// Sets [`Self::allow_multiset_brackets`].
    pub const fn with_allow_multiset_brackets(mut self, multiset: bool) -> Self {
        self.allow_multiset_brackets = multiset;
        self
    }

    /// Sets [`Self::require_matching_words`].
    pub const fn with_require_matching_words(mut self, require: bool) -> Self {
        self.require_matching_words = require;
        self
    }

    /// Sets [`Self::max_sentence_length`].
    pub const fn with_max_sentence_length(mut self, max_len: Option<usize>) -> Self {
        self.max_sentence_length = max_len;
        self
    }
}

/// Evalb/Parseval constituency evaluation summary report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EvalbReport {
    /// Micro-averaged Labeled Precision (`matched_brackets / predicted_brackets`).
    pub labeled_precision: f64,
    /// Micro-averaged Labeled Recall (`matched_brackets / gold_brackets`).
    pub labeled_recall: f64,
    /// Micro-averaged Labeled F1.
    pub labeled_f1: f64,
    /// Fraction of evaluated trees with exact bracket match (`exact_count / num_trees`).
    pub exact_match: f64,
    /// Number of trees with exact bracket match.
    pub exact_count: usize,
    /// Number of evaluated trees.
    pub num_trees: usize,
    /// Number of trees skipped due to `max_sentence_length`.
    pub skipped_trees: usize,
    /// Total matched labeled brackets across all evaluated trees.
    pub matched_brackets: usize,
    /// Total gold labeled brackets across all evaluated trees.
    pub gold_brackets: usize,
    /// Total predicted labeled brackets across all evaluated trees.
    pub predicted_brackets: usize,
    /// Total crossing brackets across all evaluated trees.
    pub crossing_brackets: usize,
    /// Average crossing brackets per evaluated tree (`AvgCB`).
    pub avg_crossing_brackets: f64,
    /// Fraction of evaluated trees with zero crossing brackets (`ZeroCB`).
    pub zero_crossing_rate: f64,
    /// Per-tree labeled F1 scores in input order.
    pub per_tree_f1: Vec<f64>,
}

impl EvalbReport {
    /// Renders a pure deterministic summary string without writing to stdout.
    pub fn format_summary(&self) -> String {
        format!(
            "Evalb LP: {:.2} LR: {:.2} F1: {:.2} Exact: {:.2} AvgCB: {:.2} ZeroCB: {:.2} N: {} (skipped: {})",
            self.labeled_precision * 100.0,
            self.labeled_recall * 100.0,
            self.labeled_f1 * 100.0,
            self.exact_match * 100.0,
            self.avg_crossing_brackets,
            self.zero_crossing_rate * 100.0,
            self.num_trees,
            self.skipped_trees
        )
    }
}

/// Evaluates gold and predicted [`Tree`] slices using default [`EvalbOptions`].
pub fn evaluate_trees(gold: &[Tree], predicted: &[Tree]) -> Result<EvalbReport> {
    evaluate_trees_with_options(gold, predicted, &EvalbOptions::default())
}

/// Evaluates gold and predicted [`Tree`] slices using explicit [`EvalbOptions`].
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if tree counts differ, any pair has mismatched
/// leaf yields, or a tree is malformed (leaves not under preterminals).
pub fn evaluate_trees_with_options(
    gold: &[Tree],
    predicted: &[Tree],
    options: &EvalbOptions,
) -> Result<EvalbReport> {
    // DD:DQ-207 — Enforces strict treebank length and leaf yield equality via E512.
    if gold.len() != predicted.len() {
        return Err(StanzaError::evaluation(format!(
            "Evalb tree count mismatch: gold has {} trees, predicted has {} trees",
            gold.len(),
            predicted.len()
        )));
    }

    let mut matched_total = 0usize;
    let mut gold_total = 0usize;
    let mut pred_total = 0usize;
    let mut exact_count = 0usize;
    let mut num_trees = 0usize;
    let mut skipped_trees = 0usize;
    let mut crossing_total = 0usize;
    let mut zero_crossing_count = 0usize;
    let mut per_tree_f1 = Vec::new();

    for (idx, (g_tree, p_tree)) in gold.iter().zip(predicted.iter()).enumerate() {
        let g_leaves = g_tree.leaf_labels();
        let p_leaves = p_tree.leaf_labels();
        if g_leaves.len() != p_leaves.len() {
            return Err(StanzaError::evaluation(format!(
                "Evalb yield length mismatch at tree {idx}: gold has {} words, predicted has {} words",
                g_leaves.len(),
                p_leaves.len()
            )));
        }
        if options.require_matching_words && g_leaves != p_leaves {
            return Err(StanzaError::evaluation(format!(
                "Evalb surface word mismatch at tree {idx}"
            )));
        }
        if let Some(max_len) = options.max_sentence_length
            && g_leaves.len() > max_len
        {
            skipped_trees += 1;
            continue;
        }

        let g_preterminals: Vec<(&str, &str)> = collect_preterminals(g_tree, idx, "gold")?;
        let _p_preterminals = collect_preterminals(p_tree, idx, "predicted")?;

        let keep_mask: Vec<bool> = g_preterminals
            .iter()
            .map(|&(tag, word)| {
                if !options.delete_punctuation {
                    return true;
                }
                let basic_tag = if options.simplify_categories {
                    basic_category(tag)
                } else {
                    tag.to_string()
                };
                let is_punct_tag = options.ignored_punct_tags.iter().any(|t| t == &basic_tag);
                let is_punct_word = options.ignored_punct_words.iter().any(|w| w == word);
                !(is_punct_tag || is_punct_word)
            })
            .collect();

        let g_brackets = extract_brackets(g_tree, &keep_mask, options);
        let p_brackets = extract_brackets(p_tree, &keep_mask, options);

        let (matched, g_count, p_count) = if options.allow_multiset_brackets {
            compare_bracket_multisets(&g_brackets, &p_brackets)
        } else {
            compare_bracket_sets(&g_brackets, &p_brackets)
        };

        let tree_f1 = if g_count == 0 && p_count == 0 {
            1.0
        } else if matched == 0 {
            0.0
        } else {
            (2.0 * matched as f64) / (g_count + p_count) as f64
        };

        if (g_count == 0 && p_count == 0) || (matched == g_count && matched == p_count) {
            exact_count += 1;
        }

        let cb = count_crossing_brackets(&p_brackets, &g_brackets);
        crossing_total += cb;
        if cb == 0 {
            zero_crossing_count += 1;
        }

        matched_total += matched;
        gold_total += g_count;
        pred_total += p_count;
        num_trees += 1;
        per_tree_f1.push(tree_f1);
    }

    let labeled_precision = if pred_total == 0 {
        if gold_total == 0 && num_trees > 0 {
            1.0
        } else {
            0.0
        }
    } else {
        matched_total as f64 / pred_total as f64
    };
    let labeled_recall = if gold_total == 0 {
        if pred_total == 0 && num_trees > 0 {
            1.0
        } else {
            0.0
        }
    } else {
        matched_total as f64 / gold_total as f64
    };
    let labeled_f1 = if labeled_precision + labeled_recall == 0.0 {
        0.0
    } else {
        2.0 * labeled_precision * labeled_recall / (labeled_precision + labeled_recall)
    };
    let exact_match = if num_trees == 0 {
        0.0
    } else {
        exact_count as f64 / num_trees as f64
    };
    let avg_crossing_brackets = if num_trees == 0 {
        0.0
    } else {
        crossing_total as f64 / num_trees as f64
    };
    let zero_crossing_rate = if num_trees == 0 {
        0.0
    } else {
        zero_crossing_count as f64 / num_trees as f64
    };

    Ok(EvalbReport {
        labeled_precision,
        labeled_recall,
        labeled_f1,
        exact_match,
        exact_count,
        num_trees,
        skipped_trees,
        matched_brackets: matched_total,
        gold_brackets: gold_total,
        predicted_brackets: pred_total,
        crossing_brackets: crossing_total,
        avg_crossing_brackets,
        zero_crossing_rate,
        per_tree_f1,
    })
}

/// Parses and evaluates two PTB treebank strings using default [`EvalbOptions`].
pub fn evaluate_ptb_str(gold_ptb: &str, predicted_ptb: &str) -> Result<EvalbReport> {
    evaluate_ptb_str_with_options(gold_ptb, predicted_ptb, &EvalbOptions::default())
}

/// Parses and evaluates two PTB treebank strings using explicit [`EvalbOptions`].
pub fn evaluate_ptb_str_with_options(
    gold_ptb: &str,
    predicted_ptb: &str,
    options: &EvalbOptions,
) -> Result<EvalbReport> {
    let gold = Tree::parse_ptb_list(gold_ptb)?;
    let pred = Tree::parse_ptb_list(predicted_ptb)?;
    evaluate_trees_with_options(&gold, &pred, options)
}

/// Loads and evaluates two PTB treebank files using default [`EvalbOptions`].
pub fn evaluate_ptb_files(
    gold_path: impl AsRef<Path>,
    predicted_path: impl AsRef<Path>,
) -> Result<EvalbReport> {
    evaluate_ptb_files_with_options(gold_path, predicted_path, &EvalbOptions::default())
}

/// Loads and evaluates two PTB treebank files using explicit [`EvalbOptions`].
pub fn evaluate_ptb_files_with_options(
    gold_path: impl AsRef<Path>,
    predicted_path: impl AsRef<Path>,
    options: &EvalbOptions,
) -> Result<EvalbReport> {
    let gold = read_treebank_file(gold_path)?;
    let pred = read_treebank_file(predicted_path)?;
    evaluate_trees_with_options(&gold, &pred, options)
}

/// Reads a PTB S-expression treebank file from disk using layer-2 [`Tree::parse_ptb_list`].
pub fn read_treebank_file(path: impl AsRef<Path>) -> Result<Vec<Tree>> {
    let p = path.as_ref();
    let raw = fs::read_to_string(p)
        .map_err(|err| StanzaError::io("read PTB treebank file", Some(p.to_path_buf()), err))?;
    Tree::parse_ptb_list(&raw)
}

/// Writes trees in canonical one-line PTB format (one tree per line, trailing `\n`).
pub fn write_treebank_file(path: impl AsRef<Path>, trees: &[Tree]) -> Result<()> {
    let p = path.as_ref();
    let mut buf = String::new();
    for tree in trees {
        buf.push_str(&tree.to_ptb_string());
        buf.push('\n');
    }
    fs::write(p, buf)
        .map_err(|err| StanzaError::io("write PTB treebank file", Some(p.to_path_buf()), err))
}

/// Corpus-level constituency treebank statistics covering all 9 `parse_tree.py` static methods.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TreebankStats {
    /// Total number of trees analyzed.
    pub num_trees: usize,
    /// Counts of non-leaf, non-preterminal constituent labels in deterministic sorted order.
    pub constituent_counts: BTreeMap<String, usize>,
    /// Counts of preterminal POS tags in deterministic sorted order.
    pub tag_counts: BTreeMap<String, usize>,
    /// Counts of leaf surface words in deterministic sorted order.
    pub word_counts: BTreeMap<String, usize>,
    /// Sorted unique root labels across all trees.
    pub root_labels: Vec<String>,
}

impl TreebankStats {
    /// Extracts deterministic corpus statistics across `trees`.
    pub fn from_trees(trees: &[Tree]) -> Self {
        let mut constituent_counts = BTreeMap::new();
        let mut tag_counts = BTreeMap::new();
        let mut word_counts = BTreeMap::new();
        let mut root_set = BTreeSet::new();

        for tree in trees {
            root_set.insert(tree.label().to_string());
            tree.visit_preorder(|node| {
                if node.is_leaf() {
                    *word_counts.entry(node.label().to_string()).or_insert(0) += 1;
                } else if node.is_preterminal() {
                    *tag_counts.entry(node.label().to_string()).or_insert(0) += 1;
                } else {
                    *constituent_counts
                        .entry(node.label().to_string())
                        .or_insert(0) += 1;
                }
            });
        }

        Self {
            num_trees: trees.len(),
            constituent_counts,
            tag_counts,
            word_counts,
            root_labels: root_set.into_iter().collect(),
        }
    }

    /// Sorted unique internal constituent labels (`Tree.get_unique_constituent_labels`).
    pub fn unique_constituent_labels(&self) -> Vec<String> {
        self.constituent_counts.keys().cloned().collect()
    }

    /// Constituent label frequency map (`Tree.get_constituent_counts`).
    pub fn constituent_counts(&self) -> &BTreeMap<String, usize> {
        &self.constituent_counts
    }

    /// Sorted unique preterminal tags (`Tree.get_unique_tags`).
    pub fn unique_tags(&self) -> Vec<String> {
        self.tag_counts.keys().cloned().collect()
    }

    /// Preterminal tag frequency map (`Tree.get_tag_counts`).
    pub fn tag_counts(&self) -> &BTreeMap<String, usize> {
        &self.tag_counts
    }

    /// Sorted unique leaf words (`Tree.get_unique_words`).
    pub fn unique_words(&self) -> Vec<String> {
        self.word_counts.keys().cloned().collect()
    }

    /// Sorted top `num_words` most frequent leaf words (`Tree.get_common_words`),
    /// breaking frequency ties lexicographically.
    pub fn common_words(&self, num_words: usize) -> Vec<String> {
        if num_words == 0 {
            return Vec::new();
        }
        let mut pairs: Vec<(&String, usize)> =
            self.word_counts.iter().map(|(w, &c)| (w, c)).collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let mut selected: Vec<String> = pairs
            .into_iter()
            .take(num_words)
            .map(|(w, _)| w.clone())
            .collect();
        selected.sort();
        selected
    }

    /// Sorted bottom `threshold` fraction of least frequent leaf words (`Tree.get_rare_words`).
    pub fn rare_words(&self, threshold: f64) -> Vec<String> {
        if self.word_counts.is_empty() || !threshold.is_finite() || threshold <= 0.0 {
            return Vec::new();
        }
        let mut pairs: Vec<(&String, usize)> =
            self.word_counts.iter().map(|(w, &c)| (w, c)).collect();
        pairs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
        let count = ((self.word_counts.len() as f64) * threshold) as usize;
        let take_n = count.max(1).min(pairs.len());
        let mut selected: Vec<String> = pairs
            .into_iter()
            .take(take_n)
            .map(|(w, _)| w.clone())
            .collect();
        selected.sort();
        selected
    }

    /// Sorted unique root labels (`Tree.get_root_labels`).
    pub fn root_labels(&self) -> &[String] {
        &self.root_labels
    }

    /// Extracts sorted unique unary-chain compound constituent tuples (`Tree.get_compound_constituents`).
    pub fn compound_constituents(trees: &[Tree], separate_root: bool) -> Vec<Vec<String>> {
        let mut seen: BTreeSet<Vec<String>> = BTreeSet::new();
        for tree in trees {
            let mut stack: Vec<&Tree> = Vec::new();
            if separate_root {
                seen.insert(vec![tree.label().to_string()]);
                for child in tree.children().iter().rev() {
                    stack.push(child);
                }
            } else {
                stack.push(tree);
            }
            while let Some(mut node) = stack.pop() {
                if node.is_leaf() || node.is_preterminal() {
                    continue;
                }
                let mut labels = vec![node.label().to_string()];
                while node.children().len() == 1 && !node.children()[0].is_preterminal() {
                    node = &node.children()[0];
                    labels.push(node.label().to_string());
                }
                seen.insert(labels);
                for child in node.children().iter().rev() {
                    stack.push(child);
                }
            }
        }
        seen.into_iter().collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Bracket {
    label: String,
    start: usize,
    end: usize,
}

fn collect_preterminals<'a>(
    tree: &'a Tree,
    tree_idx: usize,
    role: &str,
) -> Result<Vec<(&'a str, &'a str)>> {
    if !tree.all_leaves_are_preterminals() {
        return Err(StanzaError::evaluation(format!(
            "Evalb {role} tree {tree_idx} has leaf nodes not directly beneath preterminals"
        )));
    }
    Ok(tree
        .preterminals()
        .into_iter()
        .map(|pt| (pt.label(), pt.children()[0].label()))
        .collect())
}

fn basic_category(label: &str) -> String {
    if label.len() <= 1
        || label == "-LRB-"
        || label == "-RRB-"
        || label == "-LCB-"
        || label == "-RCB-"
    {
        return label.to_string();
    }
    let bytes = label.as_bytes();
    let start_scan = usize::from(bytes[0] == b'-');
    for (i, ch) in label.char_indices().skip(start_scan) {
        if matches!(ch, '-' | '=' | '|' | '#' | '^' | '~' | '_' | '[') {
            if i == 0 {
                return label.to_string();
            }
            return label[..i].to_string();
        }
    }
    label.to_string()
}

fn normalize_evalb_label(label: &str, options: &EvalbOptions) -> String {
    let mut s = if options.simplify_categories {
        basic_category(label)
    } else {
        label.to_string()
    };
    if options.normalize_prt_to_advp && s == "PRT" {
        s = "ADVP".to_string();
    }
    s
}

fn extract_brackets(tree: &Tree, keep_mask: &[bool], options: &EvalbOptions) -> Vec<Bracket> {
    let mut raw_leaf_pos = 0usize;
    let mut kept_pos = 0usize;
    let mut brackets = Vec::new();
    let root = if options.strip_root_symbols
        && options.start_symbols.iter().any(|s| s == tree.label())
        && tree.children().len() == 1
    {
        &tree.children()[0]
    } else {
        tree
    };
    walk_brackets(
        root,
        keep_mask,
        options,
        &mut raw_leaf_pos,
        &mut kept_pos,
        &mut brackets,
    );
    brackets
}

fn walk_brackets(
    node: &Tree,
    keep_mask: &[bool],
    options: &EvalbOptions,
    raw_leaf_pos: &mut usize,
    kept_pos: &mut usize,
    out: &mut Vec<Bracket>,
) -> Option<(usize, usize)> {
    if node.is_preterminal() {
        let keep = keep_mask.get(*raw_leaf_pos).copied().unwrap_or(true);
        *raw_leaf_pos += 1;
        if keep {
            let start = *kept_pos;
            *kept_pos += 1;
            return Some((start, *kept_pos));
        }
        return None;
    }
    if node.is_leaf() {
        return None;
    }

    let mut span_start: Option<usize> = None;
    let mut span_end: usize = 0;
    for child in node.children() {
        if let Some((cs, ce)) =
            walk_brackets(child, keep_mask, options, raw_leaf_pos, kept_pos, out)
        {
            if span_start.is_none() {
                span_start = Some(cs);
            }
            span_end = ce;
        }
    }

    let start = span_start?;
    if span_end > start {
        out.push(Bracket {
            label: normalize_evalb_label(node.label(), options),
            start,
            end: span_end,
        });
        Some((start, span_end))
    } else {
        None
    }
}

fn compare_bracket_sets(gold: &[Bracket], pred: &[Bracket]) -> (usize, usize, usize) {
    let g_set: BTreeSet<&Bracket> = gold.iter().collect();
    let p_set: BTreeSet<&Bracket> = pred.iter().collect();
    let matched = p_set.intersection(&g_set).count();
    (matched, g_set.len(), p_set.len())
}

fn compare_bracket_multisets(gold: &[Bracket], pred: &[Bracket]) -> (usize, usize, usize) {
    let mut g_counts: BTreeMap<&Bracket, usize> = BTreeMap::new();
    for b in gold {
        *g_counts.entry(b).or_insert(0) += 1;
    }
    let mut p_counts: BTreeMap<&Bracket, usize> = BTreeMap::new();
    for b in pred {
        *p_counts.entry(b).or_insert(0) += 1;
    }
    let mut matched = 0usize;
    for (b, &pc) in &p_counts {
        if let Some(&gc) = g_counts.get(b) {
            matched += pc.min(gc);
        }
    }
    (matched, gold.len(), pred.len())
}

fn count_crossing_brackets(pred: &[Bracket], gold: &[Bracket]) -> usize {
    let p_spans: BTreeSet<(usize, usize)> = pred.iter().map(|b| (b.start, b.end)).collect();
    let g_spans: BTreeSet<(usize, usize)> = gold.iter().map(|b| (b.start, b.end)).collect();
    p_spans
        .iter()
        .filter(|&&(ps, pe)| {
            g_spans
                .iter()
                .any(|&(gs, ge)| (ps < gs && gs < pe && pe < ge) || (gs < ps && ps < ge && ge < pe))
        })
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-training-evalb-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn evalb_and_stats_types_are_send_and_sync() {
        assert_send_sync::<EvalbOptions>();
        assert_send_sync::<EvalbReport>();
        assert_send_sync::<TreebankStats>();
    }

    #[test]
    fn evalb_handles_punctuation_prt_normalization_and_crossing_brackets() {
        // Gold has ROOT, NP-SBJ, PRT, and sentence-final period.
        // Pred uses TOP, NP, ADVP (matching PRT->ADVP), and attaches period differently -> F1 = 1.0.
        let gold = "(ROOT (S (NP-SBJ (DT The) (NN dog)) (VP (VBZ runs) (PRT (RP up))) (. .)))";
        let pred = "(TOP (S (NP (DT The) (NN dog)) (VP (VBZ runs) (ADVP (RP up)) (. .))))";
        let rep = evaluate_ptb_str(gold, pred).unwrap();
        assert!((rep.labeled_f1 - 1.0).abs() < 1e-12);
        assert_eq!(rep.exact_count, 1);
        assert_eq!(rep.crossing_brackets, 0);
        assert!((rep.zero_crossing_rate - 1.0).abs() < 1e-12);
        assert!(rep.format_summary().contains("F1: 100.00"));

        // Crossing bracket test: ((A B) C) vs (A (B C))
        let g_cross = "(ROOT (S (NP (NN a) (NN b)) (NN c)))";
        let p_cross = "(ROOT (S (NN a) (NP (NN b) (NN c))))";
        let cross_rep = evaluate_ptb_str(g_cross, p_cross).unwrap();
        assert_eq!(cross_rep.crossing_brackets, 1);
        assert!((cross_rep.avg_crossing_brackets - 1.0).abs() < 1e-12);
        assert!((cross_rep.zero_crossing_rate - 0.0).abs() < 1e-12);

        // Yield mismatch -> E512
        let bad = "(ROOT (S (NN only)))";
        assert_eq!(evaluate_ptb_str(g_cross, bad).unwrap_err().code(), "E512");
    }

    #[test]
    fn treebank_io_and_all_nine_static_stats_work() {
        let dir = TempDirGuard::new("tb");
        let trees = Tree::parse_ptb_list(
            "(ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps))))\n\
             (ROOT (FRAG (NP (NN cat))))",
        )
        .unwrap();
        let file_path = dir.path.join("sample.mrg");
        write_treebank_file(&file_path, &trees).unwrap();
        let reloaded = read_treebank_file(&file_path).unwrap();
        assert_eq!(reloaded, trees);

        let stats = TreebankStats::from_trees(&reloaded);
        assert_eq!(stats.num_trees, 2);
        assert_eq!(stats.root_labels(), &["ROOT".to_string()]);
        assert_eq!(
            stats.unique_constituent_labels(),
            vec!["FRAG", "NP", "ROOT", "S", "VP"]
        );
        assert_eq!(stats.constituent_counts()["NP"], 2);
        assert_eq!(stats.unique_tags(), vec!["DT", "NN", "VBZ"]);
        assert_eq!(stats.tag_counts()["NN"], 2);
        assert_eq!(stats.unique_words(), vec!["The", "cat", "sleeps"]);
        assert_eq!(stats.common_words(1), vec!["cat"]);
        assert_eq!(stats.rare_words(0.34), vec!["The"]);

        let compounds = TreebankStats::compound_constituents(&reloaded, true);
        assert!(compounds.contains(&vec!["ROOT".to_string()]));
        assert!(compounds.contains(&vec!["FRAG".to_string(), "NP".to_string()]));
    }
}
