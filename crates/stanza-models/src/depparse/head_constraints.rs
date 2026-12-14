//! Head-constraint violation detection and iterative Chu-Liu/Edmonds repair.
//!
//! Mirrors `stanza/models/depparse/head_constraints.py` (`v1.15.1`): prevents a single
//! head from taking multiple mutually-exclusive dependents in the `"subj"`, `"subj_outer"`,
//! or `"obj"` dependency relation groups.

// DD:DQ-143 — Implements v1.15.1 singleton deprel group detection and iterative combined-score CLE repair.

use std::collections::{BTreeMap, BTreeSet};

use stanza_resf_doc::vocab::{VOCAB_PREFIX, Vocab};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::chuliu_edmonds_one_root;

/// Default maximum number of constraint-repair CLE rounds (`head_constraints.py`).
pub const DEFAULT_MAX_CONSTRAINT_ITERATIONS: usize = 5;

// DD:DQ-263 — Marks HeadConstraintViolation #[non_exhaustive] for SemVer-safe diagnostic evolution.
/// Detected singleton-group violation on a single head word.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeadConstraintViolation {
    /// 0-based tree index of the head (`0` = virtual ROOT, `1..=n` = words).
    pub head_idx: usize,
    /// Violated singleton relation group name (`"subj"`, `"subj_outer"`, or `"obj"`).
    pub group_name: &'static str,
    /// 1-based word indices of the conflicting dependents attached to `head_idx`.
    pub dependents: Vec<usize>,
}

/// Maps a Universal Dependencies relation label to its singleton-per-head group, if any.
///
/// Matches `SINGLETON_DEPREL_GROUPS` in `stanza/models/depparse/head_constraints.py`:
/// - `"subj"`: `nsubj`, `csubj`, `nsubj:pass`, `csubj:pass`
/// - `"subj_outer"`: `nsubj:outer`, `csubj:outer`
/// - `"obj"`: `obj`
pub fn deprel_constraint_group(deprel: &str) -> Option<&'static str> {
    match deprel {
        "nsubj" | "csubj" | "nsubj:pass" | "csubj:pass" => Some("subj"),
        "nsubj:outer" | "csubj:outer" => Some("subj_outer"),
        "obj" => Some("obj"),
        _ => None,
    }
}

/// Finds all `(head, group)` pairs that have more than one dependent in the same singleton group.
///
/// `tree` has length `n_words + 1` (`tree[0] == 0`, `tree[word_idx]` is the head of 1-based `word_idx`).
/// `deprel_strs` has length `n_words` (entry `j` corresponds to word `j + 1`).
pub fn find_head_constraint_violations(
    tree: &[usize],
    deprel_strs: &[String],
) -> Vec<HeadConstraintViolation> {
    let mut deps_per_head: BTreeMap<usize, BTreeMap<&'static str, Vec<usize>>> = BTreeMap::new();
    for (j, deprel) in deprel_strs.iter().enumerate() {
        let word_idx = j + 1;
        if word_idx >= tree.len() {
            break;
        }
        if let Some(group_name) = deprel_constraint_group(deprel) {
            deps_per_head
                .entry(tree[word_idx])
                .or_default()
                .entry(group_name)
                .or_default()
                .push(word_idx);
        }
    }

    let mut violations = Vec::new();
    for (head_idx, groups) in deps_per_head {
        for (group_name, dependents) in groups {
            if dependents.len() > 1 {
                violations.push(HeadConstraintViolation {
                    head_idx,
                    group_name,
                    dependents,
                });
            }
        }
    }
    violations
}

fn label_for_arc(
    label_log_probs: &[Vec<Vec<f64>>],
    deprel_id_to_group: &[Option<&'static str>],
    dep: usize,
    head: usize,
    exclude: &BTreeSet<&'static str>,
) -> Option<(usize, f64)> {
    let row = label_log_probs.get(dep)?.get(head)?;
    if row.is_empty() {
        return None;
    }
    if exclude.is_empty() {
        let mut best_id = 0usize;
        let mut best_score = row[0];
        for (label_id, &score) in row.iter().enumerate().skip(1) {
            if score > best_score {
                best_score = score;
                best_id = label_id;
            }
        }
        return Some((best_id, best_score));
    }

    let mut best_id: Option<usize> = None;
    let mut best_score = f64::NEG_INFINITY;
    for (label_id, &score) in row.iter().enumerate() {
        if let Some(group) = deprel_id_to_group.get(label_id).copied().flatten()
            && exclude.contains(group)
        {
            continue;
        }
        if best_id.is_none() || score > best_score {
            best_score = score;
            best_id = Some(label_id);
        }
    }
    best_id.map(|id| (id, best_score))
}

/// Repairs head-constraint violations in `tree` by iteratively rerunning
/// [`chuliu_edmonds_one_root`] on combined arc + label log-probabilities.
///
/// Returns `(repaired_tree, raw_label_ids)` where `raw_label_ids` are 0-based offsets into
/// `deprel_vocab` after [`VOCAB_PREFIX`] (`0..num_relations`).
pub fn resolve_head_constraint_violations(
    scores: &[Vec<f64>],
    label_log_probs: &[Vec<Vec<f64>>],
    mut tree: Vec<usize>,
    deprel_vocab: &Vocab,
    max_iterations: usize,
) -> Result<(Vec<usize>, Vec<usize>)> {
    // DD:DQ-143 — Combined arc + best-allowed-label CLE repair loop matching head_constraints.py.
    let prefix_len = VOCAB_PREFIX.len();
    let num_relations = deprel_vocab.len().saturating_sub(prefix_len);
    if num_relations == 0 {
        return Err(StanzaError::model(
            "depparse",
            "deprel vocabulary has zero relation labels beyond VOCAB_PREFIX",
        ));
    }

    let mut deprel_id_to_group: Vec<Option<&'static str>> = Vec::with_capacity(num_relations);
    for r in 0..num_relations {
        let unit = deprel_vocab.id2unit(r + prefix_len)?;
        deprel_id_to_group.push(deprel_constraint_group(unit));
    }

    let mut excluded_groups: BTreeMap<(usize, usize), BTreeSet<&'static str>> = BTreeMap::new();

    let lookup_label = |dep: usize,
                        head: usize,
                        extra: Option<&'static str>,
                        excluded: &BTreeMap<(usize, usize), BTreeSet<&'static str>>|
     -> (usize, f64) {
        let mut excl = excluded
            .get(&(dep, head))
            .cloned()
            .unwrap_or_else(BTreeSet::new);
        if let Some(g) = extra {
            excl.insert(g);
        }
        if let Some(found) = label_for_arc(label_log_probs, &deprel_id_to_group, dep, head, &excl) {
            found
        } else {
            // If every single relation in a tiny synthetic vocab is excluded, fall back to unconstrained best.
            let empty = BTreeSet::new();
            label_for_arc(label_log_probs, &deprel_id_to_group, dep, head, &empty)
                .unwrap_or((0, f64::NEG_INFINITY))
        }
    };

    let labels_for_tree =
        |t: &[usize], excluded: &BTreeMap<(usize, usize), BTreeSet<&'static str>>| -> Vec<usize> {
            (1..t.len())
                .map(|j| lookup_label(j, t[j], None, excluded).0)
                .collect()
        };

    let combined_score = |t: &[usize], raw_ids: &[usize]| -> f64 {
        let mut total = 0.0f64;
        for j in 1..t.len() {
            let h = t[j];
            let r = raw_ids[j - 1];
            total += scores[j][h] + label_log_probs[j][h][r];
        }
        total
    };

    let mut raw_ids = labels_for_tree(&tree, &excluded_groups);

    for _ in 0..max_iterations {
        let mut deprel_strs = Vec::with_capacity(raw_ids.len());
        for &r in &raw_ids {
            deprel_strs.push(deprel_vocab.id2unit(r + prefix_len)?.to_string());
        }
        let violations = find_head_constraint_violations(&tree, &deprel_strs);
        if violations.is_empty() {
            break;
        }
        let violation = &violations[0];
        let head_idx = violation.head_idx;
        let group_name = violation.group_name;
        let deps = &violation.dependents;

        let mut best_candidate: Option<(f64, Vec<usize>, Vec<usize>, usize)> = None;
        for keep_idx in 0..deps.len() {
            let mut trial_scores = scores.to_vec();
            for (k, &dep) in deps.iter().enumerate() {
                if k == keep_idx {
                    continue;
                }
                for (h, slot) in trial_scores[dep].iter_mut().enumerate().take(tree.len()) {
                    let extra = if h == head_idx {
                        Some(group_name)
                    } else {
                        None
                    };
                    let (_, best_label_score) = lookup_label(dep, h, extra, &excluded_groups);
                    if slot.is_finite() && best_label_score.is_finite() {
                        *slot += best_label_score;
                    } else {
                        *slot = f64::NEG_INFINITY;
                    }
                }
            }
            let trial_tree = chuliu_edmonds_one_root(&trial_scores)?;
            let mut trial_ids = labels_for_tree(&trial_tree, &excluded_groups);
            for (k, &dep) in deps.iter().enumerate() {
                if k != keep_idx && trial_tree[dep] == head_idx {
                    let (new_label, _) =
                        lookup_label(dep, head_idx, Some(group_name), &excluded_groups);
                    trial_ids[dep - 1] = new_label;
                }
            }
            let score = combined_score(&trial_tree, &trial_ids);
            let is_better = match &best_candidate {
                None => true,
                Some((best_score, _, _, _)) => score > *best_score,
            };
            if is_better {
                best_candidate = Some((score, trial_tree, trial_ids, keep_idx));
            }
        }

        if let Some((_, next_tree, next_ids, winning_keep_idx)) = best_candidate {
            tree = next_tree;
            raw_ids = next_ids;
            for (k, &dep) in deps.iter().enumerate() {
                if k != winning_keep_idx {
                    excluded_groups
                        .entry((dep, head_idx))
                        .or_default()
                        .insert(group_name);
                }
            }
        } else {
            break;
        }
    }

    Ok((tree, raw_ids))
}
