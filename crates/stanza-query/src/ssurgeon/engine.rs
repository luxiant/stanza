//! Iterative graph rewriting execution engine for all 18 pure-Rust Ssurgeon operations.

// DD:DQ-181 — Executes Ssurgeon rules iteratively on a cloned DependencyGraph with max_iterations E502 guard and transactional safety.
// DD:DQ-185 — Enforces structural no-ops, setRoots missing-node E502, descendant-only delete, and combineMWT changed=true reporting.

use std::collections::{BTreeMap, BTreeSet};

use stanza_resf_doc::WordId;
use stanza_resf_infra::{Result, StanzaError};

use crate::attr::{AttrKey, parse_feats_map};
use crate::semgrex::graph::{
    DependencyEdge, DependencyGraph, GraphLayer, GraphNode, GraphViewMode,
};
use crate::semgrex::matcher::RawSemgrexMatch;

use super::SsurgeonPattern;
use super::edit::{AddPosition, SplitPiece, SsurgeonEdit};

const ENGINE_NAME: &str = "ssurgeon";

/// Per-rule execution outcome over a working [`DependencyGraph`].
pub(crate) struct RuleExecOutcome {
    pub(crate) changed: bool,
    pub(crate) iterations: usize,
    pub(crate) edits_applied: usize,
}

/// Mutable variable table scoped to a single Semgrex match during sequential edit execution.
struct MatchScope {
    nodes: BTreeMap<String, usize>,
    edges: BTreeMap<String, (GraphLayer, usize)>,
}

impl MatchScope {
    fn from_raw(raw: &RawSemgrexMatch) -> Self {
        let edges = raw
            .edges
            .iter()
            .map(|(k, e)| (k.clone(), (e.layer, e.id)))
            .collect();
        Self {
            nodes: raw.nodes.clone(),
            edges,
        }
    }
}

/// Repeatedly matches `pattern` against `graph` and applies its edits until convergence
/// or until `max_iterations` is exceeded (`E502`).
pub(crate) fn iterate_rule(
    pattern: &SsurgeonPattern,
    graph: &mut DependencyGraph,
    graph_mode: GraphViewMode,
    max_iterations: usize,
    max_semgrex_steps: usize,
) -> Result<RuleExecOutcome> {
    let default_layer = graph.resolve_layer(graph_mode, ENGINE_NAME)?;
    let mut any_changed = false;
    let mut iterations = 0usize;
    let mut edits_applied = 0usize;

    loop {
        let matches =
            pattern
                .semgrex()
                .find_raw_in_graph(graph, graph_mode, max_semgrex_steps, false)?;
        if matches.is_empty() {
            break;
        }

        let mut fired_in_pass = false;
        for raw_match in &matches {
            let mut scope = MatchScope::from_raw(raw_match);
            let mut edited_this_match = false;
            for edit in pattern.edits() {
                if apply_edit(edit, graph, default_layer, &mut scope)? {
                    edited_this_match = true;
                    any_changed = true;
                    edits_applied += 1;
                }
            }
            if edited_this_match {
                iterations += 1;
                if iterations > max_iterations {
                    return Err(StanzaError::query_exec(
                        ENGINE_NAME,
                        format!(
                            "Ssurgeon iteration limit ({max_iterations}) exceeded (possible self-retriggering rewrite rule)"
                        ),
                    ));
                }
                fired_in_pass = true;
                // Restart Semgrex matching immediately on the mutated graph, matching
                // CoreNLP `SsurgeonPattern::iterate`.
                break;
            }
        }

        if !fired_in_pass {
            break;
        }
    }

    Ok(RuleExecOutcome {
        changed: any_changed,
        iterations,
        edits_applied,
    })
}

fn apply_edit(
    edit: &SsurgeonEdit,
    graph: &mut DependencyGraph,
    layer: GraphLayer,
    scope: &mut MatchScope,
) -> Result<bool> {
    match edit {
        SsurgeonEdit::AddEdge {
            gov,
            dep,
            reln,
            weight,
            edge_name,
        } => {
            let (Some(&gov_idx), Some(&dep_idx)) = (scope.nodes.get(gov), scope.nodes.get(dep))
            else {
                return Ok(false);
            };
            if graph.node(gov_idx).is_none() || graph.node(dep_idx).is_none() {
                return Ok(false);
            }
            match graph.add_edge(layer, gov_idx, dep_idx, reln.clone(), *weight) {
                Some(edge_id) => {
                    if let Some(ename) = edge_name {
                        scope.edges.insert(ename.clone(), (layer, edge_id));
                    }
                    Ok(true)
                }
                None => Ok(false),
            }
        }
        SsurgeonEdit::RemoveEdge { gov, dep, reln } => {
            let gov_idx = match gov {
                Some(name) => match scope.nodes.get(name) {
                    Some(&idx) => Some(idx),
                    None => return Ok(false),
                },
                None => None,
            };
            let dep_idx = match dep {
                Some(name) => match scope.nodes.get(name) {
                    Some(&idx) => Some(idx),
                    None => return Ok(false),
                },
                None => None,
            };
            Ok(graph.remove_matching_edges(layer, gov_idx, dep_idx, reln.as_deref()))
        }
        SsurgeonEdit::RemoveNamedEdge { edge } => {
            let Some(&(edge_layer, edge_id)) = scope.edges.get(edge) else {
                return Ok(false);
            };
            Ok(graph.remove_edge_by_id(edge_layer, edge_id))
        }
        SsurgeonEdit::RelabelNamedEdge { edge, reln } => {
            let Some(&(edge_layer, edge_id)) = scope.edges.get(edge) else {
                return Ok(false);
            };
            Ok(graph.relabel_edge(edge_layer, edge_id, reln))
        }
        SsurgeonEdit::ReattachNamedEdge { edge, gov, dep } => {
            let Some(&(edge_layer, edge_id)) = scope.edges.get(edge) else {
                return Ok(false);
            };
            let new_gov = match gov {
                Some(name) => match scope.nodes.get(name) {
                    Some(&idx) => Some(idx),
                    None => return Ok(false),
                },
                None => None,
            };
            let new_dep = match dep {
                Some(name) => match scope.nodes.get(name) {
                    Some(&idx) => Some(idx),
                    None => return Ok(false),
                },
                None => None,
            };
            Ok(graph.reattach_edge(edge_layer, edge_id, new_gov, new_dep))
        }
        SsurgeonEdit::KillAllIncomingEdges { node } => {
            let Some(&node_idx) = scope.nodes.get(node) else {
                return Ok(false);
            };
            Ok(graph.remove_matching_edges(layer, None, Some(node_idx), None))
        }
        SsurgeonEdit::EditNode {
            node,
            attributes,
            update_morpho_features,
            remove_attributes,
            remove_morpho_features,
        } => {
            let Some(&node_idx) = scope.nodes.get(node) else {
                return Ok(false);
            };
            let Some(target) = graph.node_mut(node_idx) else {
                return Ok(false);
            };
            let mut changed = apply_node_attributes(target, attributes);
            for (fk, fv) in update_morpho_features {
                if target.feats.get(fk) != Some(fv) {
                    target.feats.insert(fk.clone(), fv.clone());
                    changed = true;
                }
            }
            for fk in remove_morpho_features {
                if target.feats.remove(fk).is_some() {
                    changed = true;
                }
            }
            for attr_name in remove_attributes {
                if remove_node_attribute(target, attr_name) {
                    changed = true;
                }
            }
            Ok(changed)
        }
        SsurgeonEdit::AddDep {
            gov,
            reln,
            position,
            attributes,
            weight,
        } => {
            let Some(&gov_idx) = scope.nodes.get(gov) else {
                return Ok(false);
            };
            if graph.node(gov_idx).is_none() {
                return Ok(false);
            }
            let target_major = match position {
                AddPosition::SentenceStart => graph.min_regular_major(),
                AddPosition::SentenceEnd => graph.max_regular_major() + 1,
                AddPosition::BeforeNode(name) => {
                    let Some(&tidx) = scope.nodes.get(name) else {
                        return Ok(false);
                    };
                    let Some(tnode) = graph.node(tidx) else {
                        return Ok(false);
                    };
                    tnode.id().major()
                }
                AddPosition::AfterNode(name) => {
                    let Some(&tidx) = scope.nodes.get(name) else {
                        return Ok(false);
                    };
                    let Some(tnode) = graph.node(tidx) else {
                        return Ok(false);
                    };
                    tnode.id().major() + 1
                }
            };

            let needs_shift = !matches!(position, AddPosition::SentenceEnd);
            if needs_shift {
                graph.shift_regular_ids(|cur| cur >= target_major, 1);
            }

            let mut new_node = make_blank_node(WordId::Single(target_major));
            apply_node_attributes(&mut new_node, attributes);
            let new_idx = graph.add_node_raw(new_node);
            let _edge = graph.add_edge(layer, gov_idx, new_idx, reln.clone(), *weight);
            Ok(true)
        }
        SsurgeonEdit::AddNode { prototype, name } => {
            let next_major = graph.max_regular_major() + 1;
            let mut node = make_blank_node(WordId::Single(next_major));
            node.text = prototype.word.clone();
            node.lemma = prototype.lemma.clone();
            node.xpos = prototype.xpos.clone();
            node.upos = prototype.upos.clone();
            let idx = graph.add_node_raw(node);
            scope.nodes.insert(name.clone(), idx);
            Ok(true)
        }
        SsurgeonEdit::DeleteGraphFromNode { node } => {
            let Some(&seed_idx) = scope.nodes.get(node) else {
                return Ok(false);
            };
            if graph.node(seed_idx).is_none() {
                return Ok(false);
            }
            let subtree = collect_descendant_subgraph(graph, layer, seed_idx);
            let mut deleted_any = false;
            for idx in subtree {
                if graph.remove_node(idx) {
                    deleted_any = true;
                }
            }
            Ok(deleted_any)
        }
        SsurgeonEdit::DeleteLeaf { node } => {
            let Some(&tgt_idx) = scope.nodes.get(node) else {
                return Ok(false);
            };
            let Some(tgt_node) = graph.node(tgt_idx) else {
                return Ok(false);
            };
            // CoreNLP DeleteLeaf: no-op if the node has any outgoing edges.
            if !graph.outgoing_edges(layer, tgt_idx).is_empty() {
                return Ok(false);
            }
            let deleted_major = tgt_node.id().major();
            let removed = graph.remove_node(tgt_idx);
            if removed {
                graph.shift_regular_ids(|cur| cur > deleted_major, -1);
            }
            Ok(removed)
        }
        SsurgeonEdit::KillNonRootedNodes => {
            let reachable = compute_root_reachable(graph, layer);
            let live_indices = graph.layer_node_indices(layer);
            let mut changed = false;
            for idx in live_indices {
                if !reachable.contains(&idx) && graph.remove_node(idx) {
                    changed = true;
                }
            }
            Ok(changed)
        }
        SsurgeonEdit::SetRoots { nodes } => {
            let mut new_roots = Vec::with_capacity(nodes.len());
            for name in nodes {
                let Some(&idx) = scope.nodes.get(name) else {
                    return Err(StanzaError::query_exec(
                        ENGINE_NAME,
                        format!(
                            "setRoots referenced node '{name}' which does not exist in Semgrex match"
                        ),
                    ));
                };
                if graph.node(idx).is_none() {
                    return Err(StanzaError::query_exec(
                        ENGINE_NAME,
                        format!("setRoots referenced deleted node '{name}'"),
                    ));
                }
                if !new_roots.contains(&idx) {
                    new_roots.push(idx);
                }
            }
            Ok(graph.set_roots(layer, new_roots))
        }
        SsurgeonEdit::CombineMwt { nodes, word } => {
            let mut resolved = Vec::with_capacity(nodes.len());
            for name in nodes {
                let Some(&idx) = scope.nodes.get(name) else {
                    return Ok(false);
                };
                let Some(n) = graph.node(idx) else {
                    return Ok(false);
                };
                if n.is_empty_node() {
                    return Ok(false);
                }
                resolved.push((n.id().major(), idx));
            }
            resolved.sort_by_key(|&(major, _)| major);
            for pair in resolved.windows(2) {
                if pair[0].0 + 1 != pair[1].0 {
                    return Ok(false);
                }
            }
            let mwt_text = match word {
                Some(w) if !w.is_empty() => w.clone(),
                _ => resolved
                    .iter()
                    .filter_map(|&(_, idx)| graph.node(idx).map(|n| n.text.as_str()))
                    .collect::<String>(),
            };
            // Fix upstream CombineMWT.java:119 bug (`return false`): accurately report `changed`
            // so idempotent re-execution terminates while first-time MWT combination reports true.
            let mut changed = false;
            for (pos, &(_, idx)) in resolved.iter().enumerate() {
                let is_first = pos == 0;
                if let Some(n) = graph.node_mut(idx) {
                    if !n.is_mwt {
                        n.is_mwt = true;
                        changed = true;
                    }
                    if n.is_first_mwt != is_first {
                        n.is_first_mwt = is_first;
                        changed = true;
                    }
                    if n.mwt_text.as_deref() != Some(mwt_text.as_str()) {
                        n.mwt_text = Some(mwt_text.clone());
                        changed = true;
                    }
                }
            }
            Ok(changed)
        }
        SsurgeonEdit::MergeNodes { nodes, attributes } => {
            apply_merge_nodes(graph, layer, scope, nodes, attributes)
        }
        SsurgeonEdit::SetPhraseHead {
            nodes,
            head_index,
            reln,
            weight,
        } => apply_set_phrase_head(graph, layer, scope, nodes, *head_index, reln, *weight),
        SsurgeonEdit::SplitWord {
            node,
            pieces,
            head_index,
            reln,
            siblings,
            names,
            edge_names,
        } => apply_split_word(
            graph,
            layer,
            scope,
            node,
            pieces,
            *head_index,
            reln,
            *siblings,
            names,
            edge_names,
        ),
        SsurgeonEdit::ReindexGraph => Ok(graph.reindex_from_one()),
    }
}

fn apply_merge_nodes(
    graph: &mut DependencyGraph,
    layer: GraphLayer,
    scope: &MatchScope,
    node_names: &[String],
    attributes: &BTreeMap<String, String>,
) -> Result<bool> {
    let mut resolved = Vec::with_capacity(node_names.len());
    for name in node_names {
        let Some(&idx) = scope.nodes.get(name) else {
            return Ok(false);
        };
        let Some(n) = graph.node(idx) else {
            return Ok(false);
        };
        if n.is_empty_node() {
            return Ok(false);
        }
        resolved.push((n.id().major(), idx));
    }
    resolved.sort_by_key(|&(m, _)| m);
    for pair in resolved.windows(2) {
        if pair[0].0 + 1 != pair[1].0 {
            return Ok(false);
        }
    }
    let phrase_set: BTreeSet<usize> = resolved.iter().map(|&(_, idx)| idx).collect();

    // Identify the unique head of the phrase (the node whose parent is outside `phrase_set` or root).
    let mut heads = Vec::new();
    for &(_, idx) in &resolved {
        let inc = graph.incoming_edges(layer, idx);
        let has_internal_parent = inc.iter().any(|e| phrase_set.contains(&e.source));
        if !has_internal_parent {
            heads.push(idx);
        }
    }
    if heads.len() != 1 {
        return Ok(false);
    }
    let head_idx = heads[0];

    // Build concatenated text/lemma and inherit trailing spacing from the rightmost node.
    let combined_text = resolved
        .iter()
        .filter_map(|&(_, idx)| graph.node(idx).map(|n| n.text.as_str()))
        .collect::<String>();
    let last_after = resolved
        .last()
        .and_then(|&(_, idx)| graph.node(idx).map(|n| n.after.clone()))
        .unwrap_or_else(String::new);

    // Reattach all outgoing edges from non-head phrase nodes to external dependents onto `head_idx`.
    let mut external_out: Vec<(usize, String, f64)> = Vec::new();
    for &(_, idx) in &resolved {
        if idx == head_idx {
            continue;
        }
        for e in graph.outgoing_edges(layer, idx) {
            if !phrase_set.contains(&e.target) {
                external_out.push((e.target, e.reln.clone(), e.weight));
            }
        }
    }

    for &(_, idx) in &resolved {
        if idx != head_idx {
            graph.remove_node(idx);
        }
    }
    for (target, reln, weight) in external_out {
        let _added = graph.add_edge(layer, head_idx, target, reln, weight);
    }
    if let Some(head_node) = graph.node_mut(head_idx) {
        head_node.text = combined_text;
        head_node.after = last_after;
        apply_node_attributes(head_node, attributes);
    }
    graph.reindex_from_one();
    Ok(true)
}

fn apply_set_phrase_head(
    graph: &mut DependencyGraph,
    layer: GraphLayer,
    scope: &MatchScope,
    node_names: &[String],
    head_index: usize,
    reln: &str,
    weight: f64,
) -> Result<bool> {
    let mut indices = Vec::with_capacity(node_names.len());
    for name in node_names {
        let Some(&idx) = scope.nodes.get(name) else {
            return Ok(false);
        };
        if graph.node(idx).is_none() {
            return Ok(false);
        }
        indices.push(idx);
    }
    let Some(&new_head) = indices.get(head_index) else {
        return Ok(false);
    };
    let phrase_set: BTreeSet<usize> = indices.iter().copied().collect();

    // Verify phrase validity: exactly one old head has no internal parent.
    let mut old_heads = Vec::new();
    for &idx in &indices {
        let has_internal_parent = graph
            .incoming_edges(layer, idx)
            .iter()
            .any(|e| phrase_set.contains(&e.source));
        if !has_internal_parent {
            old_heads.push(idx);
        }
    }
    if old_heads.len() != 1 {
        return Ok(false);
    }
    let old_head = old_heads[0];
    if old_head == new_head {
        return Ok(false);
    }

    let old_head_was_root = graph.is_root(layer, old_head);
    let incoming_to_old: Vec<DependencyEdge> = graph
        .incoming_edges(layer, old_head)
        .into_iter()
        .cloned()
        .collect();

    // Collect all edges internal to the phrase and external outgoing edges.
    let mut internal_edge_ids = Vec::new();
    let mut external_out: Vec<(usize, usize, String, f64)> = Vec::new();
    for &idx in &indices {
        for e in graph.outgoing_edges(layer, idx) {
            if phrase_set.contains(&e.target) {
                internal_edge_ids.push(e.id);
            } else if idx != new_head {
                external_out.push((e.id, e.target, e.reln.clone(), e.weight));
            }
        }
    }

    // Remove incoming edges to old_head and reattach them to new_head.
    for e in &incoming_to_old {
        graph.reattach_edge(layer, e.id, None, Some(new_head));
    }
    if old_head_was_root {
        let mut new_roots: Vec<usize> = graph
            .roots(layer)
            .iter()
            .copied()
            .map(|r| if r == old_head { new_head } else { r })
            .collect();
        new_roots.sort_unstable();
        new_roots.dedup();
        graph.set_roots(layer, new_roots);
    }

    // Remove old internal edges and connect all other phrase nodes directly to new_head.
    for eid in internal_edge_ids {
        graph.remove_edge_by_id(layer, eid);
    }
    for (eid, target, ereln, ew) in external_out {
        graph.remove_edge_by_id(layer, eid);
        let _added = graph.add_edge(layer, new_head, target, ereln, ew);
    }
    for &idx in &indices {
        if idx != new_head {
            let _added = graph.add_edge(layer, new_head, idx, reln.to_string(), weight);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn apply_split_word(
    graph: &mut DependencyGraph,
    layer: GraphLayer,
    scope: &mut MatchScope,
    node_name: &str,
    pieces: &[SplitPiece],
    head_index: usize,
    reln: &str,
    siblings: bool,
    names: &BTreeMap<usize, String>,
    edge_names: &BTreeMap<usize, String>,
) -> Result<bool> {
    let Some(&orig_idx) = scope.nodes.get(node_name) else {
        return Ok(false);
    };
    let Some(orig_snapshot) = graph.node(orig_idx).cloned() else {
        return Ok(false);
    };
    if orig_snapshot.is_empty_node() {
        return Ok(false);
    }

    // Evaluate piece texts.
    let mut piece_texts = Vec::with_capacity(pieces.len());
    for piece in pieces {
        match piece {
            SplitPiece::Exact(s) => piece_texts.push(s.clone()),
            SplitPiece::Regex { matcher, .. } => {
                let Some(caps) = matcher.captures(&orig_snapshot.text) else {
                    return Ok(false);
                };
                let piece_str = if caps.len() > 1 {
                    caps[1..]
                        .iter()
                        .filter_map(|opt| opt.as_deref())
                        .collect::<String>()
                } else {
                    caps.first()
                        .and_then(|opt| opt.as_deref())
                        .unwrap_or("")
                        .to_string()
                };
                if piece_str.is_empty() {
                    return Ok(false);
                }
                piece_texts.push(piece_str);
            }
        }
    }

    let orig_major = orig_snapshot.id().major();
    let extra_words = i32::try_from(piece_texts.len().saturating_sub(1)).unwrap_or(0);
    if extra_words <= 0 {
        return Ok(false);
    }

    // Shift subsequent nodes to make room for the split pieces.
    graph.shift_regular_ids(|cur| cur > orig_major, extra_words);

    let orig_parents: Vec<(usize, String, f64)> = graph
        .incoming_edges(layer, orig_idx)
        .into_iter()
        .map(|e| (e.source, e.reln.clone(), e.weight))
        .collect();

    // Update original node in-place as the head piece at `orig_major + head_index`.
    let head_major = orig_major + u32::try_from(head_index).unwrap_or(0);
    let last_piece_idx = piece_texts.len() - 1;
    if let Some(head_node) = graph.node_mut(orig_idx) {
        head_node.id = WordId::Single(head_major);
        head_node.text = piece_texts[head_index].clone();
        head_node.lemma = None;
        if head_index != last_piece_idx {
            head_node.after = " ".to_string();
        }
    }
    if let Some(hname) = names.get(&head_index) {
        scope.nodes.insert(hname.clone(), orig_idx);
    }

    for (piece_idx, piece_text) in piece_texts.iter().enumerate() {
        if piece_idx == head_index {
            continue;
        }
        let piece_major = orig_major + u32::try_from(piece_idx).unwrap_or(0);
        let mut new_node = make_blank_node(WordId::Single(piece_major));
        new_node.text = piece_text.clone();
        new_node.after = if piece_idx == last_piece_idx {
            orig_snapshot.after.clone()
        } else {
            " ".to_string()
        };
        let new_idx = graph.add_node_raw(new_node);
        if let Some(pname) = names.get(&piece_idx) {
            scope.nodes.insert(pname.clone(), new_idx);
        }

        let created_edge_id = if siblings && !orig_parents.is_empty() {
            let mut first_id = None;
            for &(parent_idx, _, w) in &orig_parents {
                let eid = graph.add_edge(layer, parent_idx, new_idx, reln.to_string(), w);
                if first_id.is_none() {
                    first_id = eid;
                }
            }
            first_id
        } else {
            graph.add_edge(layer, orig_idx, new_idx, reln.to_string(), 1.0)
        };
        if let (Some(ename), Some(eid)) = (edge_names.get(&piece_idx), created_edge_id) {
            scope.edges.insert(ename.clone(), (layer, eid));
        }
    }

    graph.sync_basic_heads();
    Ok(true)
}

fn make_blank_node(id: WordId) -> GraphNode {
    GraphNode {
        id,
        text: String::new(),
        lemma: None,
        upos: None,
        xpos: None,
        feats: BTreeMap::new(),
        ner: None,
        deprel: None,
        head: None,
        misc: None,
        start_char: None,
        end_char: None,
        before: String::new(),
        after: " ".to_string(),
        is_mwt: false,
        is_first_mwt: false,
        mwt_text: None,
        mwt_misc: None,
        manual_expansion: None,
        line_number: None,
        morphemes: None,
        coref_chains: Vec::new(),
        multi_ner: None,
        deleted: false,
    }
}

fn apply_node_attributes(node: &mut GraphNode, attributes: &BTreeMap<String, String>) -> bool {
    let mut changed = false;
    for (key_str, val) in attributes {
        let Some(key) = AttrKey::parse(key_str) else {
            continue;
        };
        match key {
            AttrKey::Word => {
                if node.text != *val {
                    node.text = val.clone();
                    changed = true;
                }
            }
            AttrKey::Lemma => {
                if node.lemma.as_deref() != Some(val.as_str()) {
                    node.lemma = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::Xpos => {
                if node.xpos.as_deref() != Some(val.as_str()) {
                    node.xpos = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::Upos => {
                if node.upos.as_deref() != Some(val.as_str()) {
                    node.upos = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::Ner => {
                if node.ner.as_deref() != Some(val.as_str()) {
                    node.ner = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::Feats => {
                let new_feats: BTreeMap<String, String> = parse_feats_map(Some(val))
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect();
                if node.feats != new_feats {
                    node.feats = new_feats;
                    changed = true;
                }
            }
            AttrKey::FeatKey(fk) => {
                if node.feats.get(&fk) != Some(val) {
                    node.feats.insert(fk, val.clone());
                    changed = true;
                }
            }
            AttrKey::Misc => {
                if node.misc.as_deref() != Some(val.as_str()) {
                    node.misc = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::After => {
                if node.after != *val {
                    node.after = val.clone();
                    changed = true;
                }
            }
            AttrKey::Before => {
                if node.before != *val {
                    node.before = val.clone();
                    changed = true;
                }
            }
            AttrKey::IsMwt => {
                let flag = val.eq_ignore_ascii_case("true");
                if node.is_mwt != flag {
                    node.is_mwt = flag;
                    changed = true;
                }
            }
            AttrKey::IsFirstMwt => {
                let flag = val.eq_ignore_ascii_case("true");
                if node.is_first_mwt != flag {
                    node.is_first_mwt = flag;
                    changed = true;
                }
            }
            AttrKey::MwtText => {
                if node.mwt_text.as_deref() != Some(val.as_str()) {
                    node.mwt_text = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::MwtMisc => {
                if node.mwt_misc.as_deref() != Some(val.as_str()) {
                    node.mwt_misc = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::Deprel => {
                if node.deprel.as_deref() != Some(val.as_str()) {
                    node.deprel = Some(val.clone());
                    changed = true;
                }
            }
            AttrKey::Head | AttrKey::Index | AttrKey::IsEmpty => {}
        }
    }
    changed
}

fn remove_node_attribute(node: &mut GraphNode, attr_name: &str) -> bool {
    let Some(key) = AttrKey::parse(attr_name) else {
        return false;
    };
    match key {
        AttrKey::Lemma => node.lemma.take().is_some(),
        AttrKey::Xpos => node.xpos.take().is_some(),
        AttrKey::Upos => node.upos.take().is_some(),
        AttrKey::Ner => node.ner.take().is_some(),
        AttrKey::Feats => {
            if node.feats.is_empty() {
                false
            } else {
                node.feats.clear();
                true
            }
        }
        AttrKey::FeatKey(fk) => node.feats.remove(&fk).is_some(),
        AttrKey::Misc => node.misc.take().is_some(),
        AttrKey::MwtText => node.mwt_text.take().is_some(),
        AttrKey::MwtMisc => node.mwt_misc.take().is_some(),
        AttrKey::IsMwt if node.is_mwt => {
            node.is_mwt = false;
            true
        }
        AttrKey::IsFirstMwt if node.is_first_mwt => {
            node.is_first_mwt = false;
            true
        }
        AttrKey::After if !node.after.is_empty() => {
            node.after.clear();
            true
        }
        AttrKey::Before if !node.before.is_empty() => {
            node.before.clear();
            true
        }
        _ => false,
    }
}

/// Collects `seed` and all nodes reachable via directed outgoing edges (cycle-safe).
fn collect_descendant_subgraph(
    graph: &DependencyGraph,
    layer: GraphLayer,
    seed: usize,
) -> BTreeSet<usize> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![seed];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        for e in graph.outgoing_edges(layer, cur) {
            if !visited.contains(&e.target) {
                stack.push(e.target);
            }
        }
    }
    visited
}

fn compute_root_reachable(graph: &DependencyGraph, layer: GraphLayer) -> BTreeSet<usize> {
    let mut reachable = BTreeSet::new();
    let mut stack: Vec<usize> = graph.roots(layer).to_vec();
    while let Some(cur) = stack.pop() {
        if !reachable.insert(cur) {
            continue;
        }
        for e in graph.outgoing_edges(layer, cur) {
            if !reachable.contains(&e.target) {
                stack.push(e.target);
            }
        }
    }
    reachable
}
