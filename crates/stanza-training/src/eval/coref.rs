//! Pure-Rust CoNLL-2012 document-level coreference evaluator with Kuhn-Munkres Hungarian matching.
//!
//! Computes MUC, B³, CEAF-e ($\phi_4$), CoNLL average F1, LEA, and Mention Detection F1 over
//! layer-2 [`stanza_resf_doc::doc::Document`] pairs or normalized mention clusters without any Python/SciPy/Perl tools.

// DD:DQ-199 — Reports document count mismatches via StanzaError::Evaluation (E512).
// DD:DQ-200 — Uses pure std Hungarian matching and deterministic BTreeSet/BTreeMap storage (Send + Sync).
// DD:DQ-211 — Implements MUC, B³, CEAF-e (Hungarian), CoNLL F1, LEA, and Mention F1 with Micro/MacroDocument modes.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use stanza_resf_doc::doc::{CorefWordIndex, Document};
use stanza_resf_infra::{Result, StanzaError};

use super::ScoreMetrics;

/// Corpus-level score aggregation mode across multiple documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CorefAggregationMode {
    /// Standard CoNLL-2012 / `coval` aggregation summing numerators and denominators corpus-wide.
    #[default]
    Micro,
    /// Per-document arithmetic average of P/R matching Stanza `ClusterChecker` for MUC/B³/CEAF-e.
    MacroDocument,
}

/// Configurable options for CoNLL-2012 coreference evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CorefEvalOptions {
    /// Corpus aggregation strategy across documents (default: [`CorefAggregationMode::Micro`]).
    pub aggregation: CorefAggregationMode,
    /// When `false` (default, matching CoNLL-2012 and Stanza `ClusterChecker`), filters out singleton clusters.
    pub include_singletons: bool,
}

impl Default for CorefEvalOptions {
    fn default() -> Self {
        Self {
            aggregation: CorefAggregationMode::Micro,
            include_singletons: false,
        }
    }
}

impl CorefEvalOptions {
    /// Creates default [`CorefEvalOptions`] (`Micro`, `include_singletons = false`).
    pub const fn new() -> Self {
        Self {
            aggregation: CorefAggregationMode::Micro,
            include_singletons: false,
        }
    }

    /// Sets [`Self::aggregation`].
    pub const fn with_aggregation(mut self, mode: CorefAggregationMode) -> Self {
        self.aggregation = mode;
        self
    }

    /// Sets [`Self::include_singletons`].
    pub const fn with_include_singletons(mut self, include: bool) -> Self {
        self.include_singletons = include;
        self
    }
}

// DD:DQ-263 — Marks CorefSpanKey #[non_exhaustive] for SemVer-safe evaluation surface evolution.
/// Canonical mention span coordinate used by [`evaluate_coref_clusters`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CorefSpanKey {
    /// 0-indexed sentence index within the document.
    pub sentence: usize,
    /// Start word index (or zero-anaphora host word position).
    pub start: usize,
    /// Exclusive end word index (or zero-anaphora empty index when `is_empty == true`).
    pub end: usize,
    /// `true` for zero-anaphora empty-node mentions (`CorefWordIndex::Empty`).
    pub is_empty: bool,
}

impl CorefSpanKey {
    /// Creates a regular `[start, end)` mention span key within `sentence`.
    pub const fn span(sentence: usize, start: usize, end: usize) -> Self {
        Self {
            sentence,
            start,
            end,
            is_empty: false,
        }
    }

    /// Creates a zero-anaphora mention key within `sentence`.
    pub const fn empty(sentence: usize, word_pos: usize, empty_index: usize) -> Self {
        Self {
            sentence,
            start: word_pos,
            end: empty_index,
            is_empty: true,
        }
    }
}

/// CoNLL-2012 coreference evaluation summary report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CorefEvalReport {
    /// Link-based MUC precision, recall, and F1.
    pub muc: ScoreMetrics,
    /// Mention-based B³ precision, recall, and F1.
    pub b_cubed: ScoreMetrics,
    /// Entity-based CEAF-e ($\phi_4$) precision, recall, and F1 via Hungarian matching.
    pub ceaf_e: ScoreMetrics,
    /// Official CoNLL-2012 average F1: `(muc.f1 + b_cubed.f1 + ceaf_e.f1) / 3.0`.
    pub conll_f1: f64,
    /// Link-based Entity-Aware (LEA) precision, recall, and F1.
    pub lea: ScoreMetrics,
    /// Mention detection precision, recall, and F1.
    pub mention_detection: ScoreMetrics,
    /// Number of evaluated documents.
    pub num_documents: usize,
}

impl CorefEvalReport {
    /// Renders a pure deterministic summary string without writing to stdout.
    pub fn format_summary(&self) -> String {
        format!(
            "Coref ({} docs): CoNLL-F1={:.2} | MUC={:.2} B3={:.2} CEAF-e={:.2} | LEA={:.2} Mentions={:.2}",
            self.num_documents,
            self.conll_f1 * 100.0,
            self.muc.f1 * 100.0,
            self.b_cubed.f1 * 100.0,
            self.ceaf_e.f1 * 100.0,
            self.lea.f1 * 100.0,
            self.mention_detection.f1 * 100.0
        )
    }
}

/// Evaluates coreference chains across aligned layer-2 [`Document`] slices using default options.
pub fn evaluate_coref_documents(
    gold: &[Document],
    predicted: &[Document],
) -> Result<CorefEvalReport> {
    evaluate_coref_documents_with_options(gold, predicted, &CorefEvalOptions::default())
}

/// Evaluates coreference chains across aligned layer-2 [`Document`] slices using explicit options.
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if `gold.len() != predicted.len()`.
pub fn evaluate_coref_documents_with_options(
    gold: &[Document],
    predicted: &[Document],
    options: &CorefEvalOptions,
) -> Result<CorefEvalReport> {
    if gold.len() != predicted.len() {
        return Err(StanzaError::evaluation(format!(
            "coref document count mismatch: gold has {} docs, predicted has {} docs",
            gold.len(),
            predicted.len()
        )));
    }
    let gold_clusters: Vec<Vec<Vec<CorefSpanKey>>> =
        gold.iter().map(extract_doc_clusters).collect();
    let pred_clusters: Vec<Vec<Vec<CorefSpanKey>>> =
        predicted.iter().map(extract_doc_clusters).collect();
    evaluate_coref_clusters_with_options(&gold_clusters, &pred_clusters, options)
}

/// Evaluates per-document mention clusters using default [`CorefEvalOptions`].
pub fn evaluate_coref_clusters<M>(
    gold_docs: &[Vec<Vec<M>>],
    pred_docs: &[Vec<Vec<M>>],
) -> Result<CorefEvalReport>
where
    M: Ord + Clone,
{
    evaluate_coref_clusters_with_options(gold_docs, pred_docs, &CorefEvalOptions::default())
}

/// Evaluates per-document mention clusters using explicit [`CorefEvalOptions`].
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if `gold_docs.len() != pred_docs.len()`.
pub fn evaluate_coref_clusters_with_options<M>(
    gold_docs: &[Vec<Vec<M>>],
    pred_docs: &[Vec<Vec<M>>],
    options: &CorefEvalOptions,
) -> Result<CorefEvalReport>
where
    M: Ord + Clone,
{
    // DD:DQ-211 — Rejects mismatched document counts with E512 and guards zero denominators to 0.0.
    if gold_docs.len() != pred_docs.len() {
        return Err(StanzaError::evaluation(format!(
            "coref cluster document count mismatch: gold has {} docs, predicted has {} docs",
            gold_docs.len(),
            pred_docs.len()
        )));
    }

    let num_docs = gold_docs.len();
    let mut muc_acc = PrAccumulator::default();
    let mut b3_acc = PrAccumulator::default();
    let mut ceafe_acc = PrAccumulator::default();
    let mut lea_acc = PrAccumulator::default();
    let mut mention_acc = PrAccumulator::default();

    for (g_doc_raw, p_doc_raw) in gold_docs.iter().zip(pred_docs.iter()) {
        let g_clusters = normalize_clusters(g_doc_raw, options.include_singletons);
        let p_clusters = normalize_clusters(p_doc_raw, options.include_singletons);

        let (mr_num, mr_den) = muc_components(&g_clusters, &p_clusters);
        let (mp_num, mp_den) = muc_components(&p_clusters, &g_clusters);
        muc_acc.record(mp_num, mp_den, mr_num, mr_den);

        let (br_num, br_den) = b3_components(&g_clusters, &p_clusters);
        let (bp_num, bp_den) = b3_components(&p_clusters, &g_clusters);
        b3_acc.record(bp_num, bp_den, br_num, br_den);

        let (sim, p_len, g_len) = ceafe_components(&g_clusters, &p_clusters);
        ceafe_acc.record(sim, p_len, sim, g_len);

        let (lr_num, lr_den) = lea_components(&g_clusters, &p_clusters, options.include_singletons);
        let (lp_num, lp_den) = lea_components(&p_clusters, &g_clusters, options.include_singletons);
        lea_acc.record(lp_num, lp_den, lr_num, lr_den);

        let g_mentions: BTreeSet<&M> = g_clusters.iter().flat_map(|c| c.iter()).collect();
        let p_mentions: BTreeSet<&M> = p_clusters.iter().flat_map(|c| c.iter()).collect();
        let matched = g_mentions.intersection(&p_mentions).count() as f64;
        mention_acc.record(
            matched,
            p_mentions.len() as f64,
            matched,
            g_mentions.len() as f64,
        );
    }

    let muc = muc_acc.finish(options.aggregation, num_docs);
    let b_cubed = b3_acc.finish(options.aggregation, num_docs);
    let ceaf_e = ceafe_acc.finish(options.aggregation, num_docs);
    let conll_f1 = (muc.f1 + b_cubed.f1 + ceaf_e.f1) / 3.0;
    // LEA is always corpus-weighted (even in ClusterChecker).
    let lea = lea_acc.finish(CorefAggregationMode::Micro, num_docs);
    let mention_detection = mention_acc.finish(options.aggregation, num_docs);

    Ok(CorefEvalReport {
        muc,
        b_cubed,
        ceaf_e,
        conll_f1,
        lea,
        mention_detection,
        num_documents: num_docs,
    })
}

#[derive(Default)]
struct PrAccumulator {
    p_num_sum: f64,
    p_den_sum: f64,
    r_num_sum: f64,
    r_den_sum: f64,
    macro_p_sum: f64,
    macro_r_sum: f64,
}

impl PrAccumulator {
    fn record(&mut self, p_num: f64, p_den: f64, r_num: f64, r_den: f64) {
        self.p_num_sum += p_num;
        self.p_den_sum += p_den;
        self.r_num_sum += r_num;
        self.r_den_sum += r_den;
        self.macro_p_sum += safe_div(p_num, p_den);
        self.macro_r_sum += safe_div(r_num, r_den);
    }

    fn finish(&self, mode: CorefAggregationMode, num_docs: usize) -> ScoreMetrics {
        let (p, r) = match mode {
            CorefAggregationMode::Micro => (
                safe_div(self.p_num_sum, self.p_den_sum),
                safe_div(self.r_num_sum, self.r_den_sum),
            ),
            CorefAggregationMode::MacroDocument => {
                if num_docs == 0 {
                    (0.0, 0.0)
                } else {
                    (
                        self.macro_p_sum / num_docs as f64,
                        self.macro_r_sum / num_docs as f64,
                    )
                }
            }
        };
        let mut metrics = ScoreMetrics::from_pr(p, r);
        metrics.correct = self.p_num_sum.round().max(0.0) as usize;
        metrics.gold_total = self.r_den_sum.round().max(0.0) as usize;
        metrics.system_total = self.p_den_sum.round().max(0.0) as usize;
        metrics
    }
}

fn safe_div(num: f64, den: f64) -> f64 {
    if den <= 0.0 || !num.is_finite() || !den.is_finite() {
        0.0
    } else {
        num / den
    }
}

fn extract_doc_clusters(doc: &Document) -> Vec<Vec<CorefSpanKey>> {
    doc.coref()
        .iter()
        .map(|chain| {
            chain
                .mentions()
                .iter()
                .map(|m| match (m.start_word(), m.end_word()) {
                    (CorefWordIndex::Word(s), CorefWordIndex::Word(e)) => {
                        CorefSpanKey::span(m.sentence(), s, e)
                    }
                    (
                        CorefWordIndex::Empty {
                            word_pos,
                            empty_index,
                        },
                        _,
                    )
                    | (
                        CorefWordIndex::Word(_),
                        CorefWordIndex::Empty {
                            word_pos,
                            empty_index,
                        },
                    ) => CorefSpanKey::empty(m.sentence(), word_pos, empty_index),
                })
                .collect()
        })
        .collect()
}

fn normalize_clusters<M: Ord + Clone>(
    raw: &[Vec<M>],
    include_singletons: bool,
) -> Vec<BTreeSet<M>> {
    let mut out = Vec::new();
    for cluster in raw {
        let set: BTreeSet<M> = cluster.iter().cloned().collect();
        if set.is_empty() {
            continue;
        }
        if !include_singletons && set.len() < 2 {
            continue;
        }
        out.push(set);
    }
    out
}

fn muc_components<M: Ord>(key: &[BTreeSet<M>], response: &[BTreeSet<M>]) -> (f64, f64) {
    let mut resp_map: BTreeMap<&M, usize> = BTreeMap::new();
    for (cid, cluster) in response.iter().enumerate() {
        for mention in cluster {
            resp_map.insert(mention, cid);
        }
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for entity in key {
        let s = entity.len();
        if s <= 1 {
            continue;
        }
        let mut seen_resp_clusters: BTreeSet<usize> = BTreeSet::new();
        let mut unlinked = 0usize;
        for mention in entity {
            match resp_map.get(mention) {
                Some(&cid) => {
                    seen_resp_clusters.insert(cid);
                }
                None => {
                    unlinked += 1;
                }
            }
        }
        let partitions = seen_resp_clusters.len() + unlinked;
        num += (s.saturating_sub(partitions)) as f64;
        den += (s - 1) as f64;
    }
    (num, den)
}

fn b3_components<M: Ord>(key: &[BTreeSet<M>], response: &[BTreeSet<M>]) -> (f64, f64) {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for entity in key {
        if entity.is_empty() {
            continue;
        }
        let k_len = entity.len() as f64;
        den += k_len;
        for res_entity in response {
            let inter = entity.intersection(res_entity).count() as f64;
            if inter > 0.0 {
                num += (inter * inter) / k_len;
            }
        }
    }
    (num, den)
}

fn ceafe_components<M: Ord>(gold: &[BTreeSet<M>], pred: &[BTreeSet<M>]) -> (f64, f64, f64) {
    if gold.is_empty() || pred.is_empty() {
        return (0.0, pred.len() as f64, gold.len() as f64);
    }
    let rows = gold.len();
    let cols = pred.len();
    let mut weights = vec![vec![0.0_f64; cols]; rows];
    for (i, g) in gold.iter().enumerate() {
        for (j, p) in pred.iter().enumerate() {
            let inter = g.intersection(p).count() as f64;
            let denom = (g.len() + p.len()) as f64;
            if denom > 0.0 {
                weights[i][j] = (2.0 * inter) / denom;
            }
        }
    }
    let sim = hungarian_max_weight_matching(&weights);
    (sim, cols as f64, rows as f64)
}

fn lea_components<M: Ord>(
    key: &[BTreeSet<M>],
    response: &[BTreeSet<M>],
    include_singletons: bool,
) -> (f64, f64) {
    let mut resp_map: BTreeMap<&M, usize> = BTreeMap::new();
    for (cid, cluster) in response.iter().enumerate() {
        for mention in cluster {
            resp_map.insert(mention, cid);
        }
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for entity in key {
        let size = entity.len();
        if size == 0 {
            continue;
        }
        if size == 1 {
            if !include_singletons {
                continue;
            }
            if let Some(m) = entity.iter().next() {
                let resolved = if let Some(&cid) = resp_map.get(m) {
                    if response[cid].len() == 1 { 1.0 } else { 0.0 }
                } else {
                    0.0
                };
                num += resolved;
                den += 1.0;
            }
            continue;
        }

        let total_links = (size * (size - 1) / 2) as f64;
        let mut resp_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for mention in entity {
            if let Some(&cid) = resp_map.get(mention) {
                *resp_counts.entry(cid).or_insert(0) += 1;
            }
        }
        let mut correct_links = 0usize;
        for &count in resp_counts.values() {
            if count >= 2 {
                correct_links += count * (count - 1) / 2;
            }
        }
        let importance = size as f64;
        let resolution = (correct_links as f64) / total_links;
        num += importance * resolution;
        den += importance;
    }
    (num, den)
}

/// Pure-std Kuhn-Munkres (Hungarian) algorithm computing maximum-weight bipartite matching
/// over a rectangular non-negative weight matrix `weights[rows][cols]`.
fn hungarian_max_weight_matching(weights: &[Vec<f64>]) -> f64 {
    let rows = weights.len();
    let cols = weights.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 {
        return 0.0;
    }

    let n = rows.max(cols);
    let max_w = weights
        .iter()
        .flat_map(|r| r.iter().copied())
        .fold(0.0_f64, f64::max);

    // Build 1-indexed n x n minimization cost matrix: cost[i][j] = max_w - weight[i-1][j-1].
    let mut cost = vec![vec![max_w; n + 1]; n + 1];
    for i in 1..=rows {
        for j in 1..=cols {
            cost[i][j] = max_w - weights[i - 1][j - 1];
        }
    }

    // Classic O(n^3) shortest augmenting path Hungarian implementation (1-indexed).
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut total_weight = 0.0_f64;
    for j in 1..=cols {
        let i = p[j];
        if i >= 1 && i <= rows {
            total_weight += weights[i - 1][j - 1];
        }
    }
    total_weight
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::doc::{CorefChain, CorefMention};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn coref_types_are_send_and_sync() {
        assert_send_sync::<CorefAggregationMode>();
        assert_send_sync::<CorefEvalOptions>();
        assert_send_sync::<CorefSpanKey>();
        assert_send_sync::<CorefEvalReport>();
    }

    #[test]
    fn hand_calculated_muc_b3_ceafe_lea_and_hungarian_match_exact_formulas() {
        // Classic CoNLL-2012 example:
        // Gold: {a, b, c}
        // Pred: {a, b}, {c, d}
        let gold = vec![vec![vec!["a", "b", "c"]]];
        let pred = vec![vec![vec!["a", "b"], vec!["c", "d"]]];
        let rep = evaluate_coref_clusters(&gold, &pred).unwrap();

        // MUC:
        // Recall: gold {a,b,c} partitioned into {a,b} & {c} => p=2, num=3-2=1, den=3-1=2 => R=1/2
        // Precision: pred {a,b} => p=1 (num=1, den=1), pred {c,d} => p=2 ({c} & {d}, num=0, den=1) => P=1/2
        assert!((rep.muc.recall - 0.5).abs() < 1e-12);
        assert!((rep.muc.precision - 0.5).abs() < 1e-12);
        assert!((rep.muc.f1 - 0.5).abs() < 1e-12);

        // B³:
        // Recall: (2^2/3 + 1^2/3) / 3 = (5/3) / 3 = 5/9
        // Precision: ({a,b}: 2^2/2 = 2, {c,d}: 1^2/2 = 0.5) / 4 = 2.5 / 4 = 5/8
        assert!((rep.b_cubed.recall - (5.0 / 9.0)).abs() < 1e-12);
        assert!((rep.b_cubed.precision - (5.0 / 8.0)).abs() < 1e-12);

        // CEAF-e:
        // phi4({a,b,c}, {a,b}) = 2*2/(3+2) = 4/5 = 0.8
        // phi4({a,b,c}, {c,d}) = 2*1/(3+2) = 2/5 = 0.4
        // Hungarian selects 0.8 -> Recall = 0.8 / 1 = 0.8, Precision = 0.8 / 2 = 0.4
        assert!((rep.ceaf_e.recall - 0.8).abs() < 1e-12);
        assert!((rep.ceaf_e.precision - 0.4).abs() < 1e-12);

        let expected_conll = (rep.muc.f1 + rep.b_cubed.f1 + rep.ceaf_e.f1) / 3.0;
        assert!((rep.conll_f1 - expected_conll).abs() < 1e-12);

        // LEA:
        // Recall: gold {a,b,c} has 3 links, 1 link (a,b) correct => res = 1/3, imp = 3 => R = 1/3
        // Precision: pred {a,b} (imp=2, res=1/1=1) + pred {c,d} (imp=2, res=0/1=0) => P = 2/4 = 0.5
        assert!((rep.lea.recall - (1.0 / 3.0)).abs() < 1e-12);
        assert!((rep.lea.precision - 0.5).abs() < 1e-12);

        // Mention detection: gold {a,b,c}, pred {a,b,c,d} => matched=3, R=3/3, P=3/4
        assert!((rep.mention_detection.recall - 1.0).abs() < 1e-12);
        assert!((rep.mention_detection.precision - 0.75).abs() < 1e-12);
        assert!(rep.format_summary().contains("CoNLL-F1="));
    }

    #[test]
    fn empty_clusters_singletons_macro_mode_documents_and_e512_work() {
        // Empty clusters must yield finite 0.0 (no NaN / ZeroDivisionError).
        let empty_gold: Vec<Vec<Vec<&str>>> = vec![vec![]];
        let empty_pred: Vec<Vec<Vec<&str>>> = vec![vec![]];
        let empty_rep = evaluate_coref_clusters(&empty_gold, &empty_pred).unwrap();
        assert_eq!(empty_rep.conll_f1, 0.0);
        assert!(empty_rep.ceaf_e.f1.is_finite());

        // Singletons ignored by default, included when requested.
        let single_g = vec![vec![vec!["a"]]];
        let single_p = vec![vec![vec!["a"]]];
        let no_sing = evaluate_coref_clusters(&single_g, &single_p).unwrap();
        assert_eq!(no_sing.b_cubed.f1, 0.0);
        let with_sing = evaluate_coref_clusters_with_options(
            &single_g,
            &single_p,
            &CorefEvalOptions::new().with_include_singletons(true),
        )
        .unwrap();
        assert!((with_sing.b_cubed.f1 - 1.0).abs() < 1e-12);
        assert!((with_sing.ceaf_e.f1 - 1.0).abs() < 1e-12);
        assert!((with_sing.lea.f1 - 1.0).abs() < 1e-12);

        // Document evaluation & MacroDocument mode
        let m1 = CorefMention::from_word_span(0, 0, 1).unwrap();
        let m2 = CorefMention::from_word_span(0, 2, 3).unwrap();
        let chain = CorefChain::new(0, vec![m1, m2], "Alice", Some(0)).unwrap();
        let mut doc = stanza_resf_doc::conll::CoNLL::conll2doc(
            "1\tAlice\t_\t_\t_\t_\t0\troot\t_\t_\n\
             2\tsaw\t_\t_\t_\t_\t1\tdep\t_\t_\n\
             3\therself\t_\t_\t_\t_\t1\tdep\t_\t_\n\n",
        )
        .unwrap();
        doc.set_coref(vec![chain]).unwrap();
        let doc_rep = evaluate_coref_documents_with_options(
            &[doc.clone()],
            &[doc],
            &CorefEvalOptions::new().with_aggregation(CorefAggregationMode::MacroDocument),
        )
        .unwrap();
        assert!((doc_rep.conll_f1 - 1.0).abs() < 1e-12);

        // Document count mismatch -> E512
        let err = evaluate_coref_clusters(&empty_gold, &Vec::<Vec<Vec<&str>>>::new()).unwrap_err();
        assert_eq!(err.code(), "E512");
    }
}
