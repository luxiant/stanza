//! Deterministic backtracking Semgrex matcher with cycle-safe traversal and `max_steps` guard.

// DD:DQ-178 — Evaluates all CoreNLP Semgrex node predicates, relation operators, and @basic/@enhanced inheritance.
// DD:DQ-179 — Traverses nodes in deterministic WordId order with cycle-safe >>/<<, max_steps E502 guard, and postprocessors.
// DD:DQ-185 — Enforces parenthesized @basic/@enhanced inheritance, E502 on missing @enhanced, WordId-ordered postprocessors, and find/dedup modes.

use std::collections::{BTreeMap, BTreeSet};

use stanza_resf_doc::WordId;
use stanza_resf_infra::{Result, StanzaError};

use super::graph::{DependencyEdge, DependencyGraph, GraphLayer, GraphNode, GraphViewMode};
use super::parser::{
    AttrConstraint, GraphRel, MapConstraint, MapKeyMatcher, NodeDesc, ParsedSemgrex, PostProcess,
    PostProcessKind, RelExpr, RelKind, SemgrexExpr,
};

const ENGINE_NAME: &str = "semgrex";

/// Internal raw match state before materialization into public [`super::SemgrexMatch`].
#[derive(Debug, Clone)]
pub(crate) struct RawSemgrexMatch {
    pub(crate) root_idx: usize,
    pub(crate) nodes: BTreeMap<String, usize>,
    pub(crate) rels: BTreeMap<String, String>,
    pub(crate) edges: BTreeMap<String, DependencyEdge>,
    pub(crate) vars: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default)]
struct Bindings {
    nodes: BTreeMap<String, usize>,
    rels: BTreeMap<String, String>,
    edges: BTreeMap<String, DependencyEdge>,
    vars: BTreeMap<String, String>,
}

struct ExecCtx<'a> {
    graph: &'a DependencyGraph,
    steps: usize,
    max_steps: usize,
}

impl<'a> ExecCtx<'a> {
    fn tick(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > self.max_steps {
            return Err(StanzaError::query_exec(
                ENGINE_NAME,
                format!(
                    "backtracking step limit ({}) exceeded; simplify the Semgrex pattern or raise SemgrexOptions::max_steps",
                    self.max_steps
                ),
            ));
        }
        Ok(())
    }
}

/// Runs a compiled Semgrex AST against `graph` under `mode`, returning deterministic matches.
pub(crate) fn find_matches(
    parsed: &ParsedSemgrex,
    graph: &DependencyGraph,
    mode: GraphViewMode,
    max_steps: usize,
    dedup_by_match_node: bool,
) -> Result<Vec<RawSemgrexMatch>> {
    // Enforce CoreNLP's strict missing-enhanced-graph error contract (STOP-0 branch 4).
    if parsed.explicit_layers.contains(&GraphLayer::Enhanced) && !graph.has_enhanced() {
        return Err(StanzaError::query_exec(
            ENGINE_NAME,
            "Semgrex pattern references '@enhanced', but this sentence has no enhanced dependencies",
        ));
    }
    if mode == GraphViewMode::Enhanced && !graph.has_enhanced() {
        return Err(StanzaError::query_exec(
            ENGINE_NAME,
            "SemgrexOptions requested GraphViewMode::Enhanced, but this sentence has no enhanced dependencies",
        ));
    }

    // Decide default layer for unannotated relations and starting candidate nodes.
    let uses_explicit_layers = !parsed.explicit_layers.is_empty();
    let default_layer = if uses_explicit_layers {
        match mode {
            GraphViewMode::Enhanced => GraphLayer::Enhanced,
            GraphViewMode::Basic | GraphViewMode::Auto => GraphLayer::Basic,
        }
    } else {
        graph.resolve_layer(mode, ENGINE_NAME)?
    };

    let candidates = if uses_explicit_layers {
        if parsed.starting_layers.is_empty() {
            graph.union_node_indices(true, graph.has_enhanced())
        } else {
            let inc_basic = parsed.starting_layers.contains(&GraphLayer::Basic);
            let inc_enh = parsed.starting_layers.contains(&GraphLayer::Enhanced);
            graph.union_node_indices(inc_basic, inc_enh)
        }
    } else {
        graph.layer_node_indices(default_layer)
    };

    let mut ctx = ExecCtx {
        graph,
        steps: 0,
        max_steps,
    };

    let mut all_matches = Vec::new();
    let Some(first_clause) = parsed.clauses.first() else {
        return Ok(all_matches);
    };
    let extra_clauses = &parsed.clauses[1..];

    for root_idx in candidates {
        ctx.tick()?;
        let init = Bindings::default();
        let states = eval_expr(first_clause, root_idx, default_layer, &init, &mut ctx)?;
        for state in states {
            let expanded = eval_extra_clauses(
                extra_clauses,
                default_layer,
                &state,
                &mut ctx,
                uses_explicit_layers,
            )?;
            for final_state in expanded {
                all_matches.push(RawSemgrexMatch {
                    root_idx,
                    nodes: final_state.nodes,
                    rels: final_state.rels,
                    edges: final_state.edges,
                    vars: final_state.vars,
                });
                if dedup_by_match_node {
                    break;
                }
            }
            if dedup_by_match_node && all_matches.last().is_some_and(|m| m.root_idx == root_idx) {
                break;
            }
        }
    }

    if let Some(pp) = &parsed.postprocess {
        apply_postprocess(&mut all_matches, pp, graph);
    }

    Ok(all_matches)
}

fn eval_extra_clauses(
    clauses: &[SemgrexExpr],
    default_layer: GraphLayer,
    bindings: &Bindings,
    ctx: &mut ExecCtx<'_>,
    uses_explicit_layers: bool,
) -> Result<Vec<Bindings>> {
    if clauses.is_empty() {
        return Ok(vec![bindings.clone()]);
    }
    let nodes = if uses_explicit_layers {
        ctx.graph.union_node_indices(true, ctx.graph.has_enhanced())
    } else {
        ctx.graph.layer_node_indices(default_layer)
    };

    let mut current = vec![bindings.clone()];
    for clause in clauses {
        let mut next_states = Vec::new();
        for state in &current {
            for &cand in &nodes {
                ctx.tick()?;
                let matched = eval_expr(clause, cand, default_layer, state, ctx)?;
                next_states.extend(matched);
            }
        }
        current = next_states;
        if current.is_empty() {
            break;
        }
    }
    Ok(current)
}

fn eval_expr(
    expr: &SemgrexExpr,
    node_idx: usize,
    active_layer: GraphLayer,
    bindings: &Bindings,
    ctx: &mut ExecCtx<'_>,
) -> Result<Vec<Bindings>> {
    ctx.tick()?;
    match expr {
        SemgrexExpr::Node { desc, rel_expr } => {
            let Some(after_node) =
                match_node_desc(desc, node_idx, active_layer, bindings, ctx.graph)
            else {
                return Ok(Vec::new());
            };
            match rel_expr {
                None => Ok(vec![after_node]),
                Some(re) => eval_rel_expr(re, node_idx, active_layer, &after_node, ctx),
            }
        }
        SemgrexExpr::NodeDisj {
            alternatives,
            rel_expr,
        } => {
            let mut out = Vec::new();
            for alt in alternatives {
                let alt_states = eval_expr(alt, node_idx, active_layer, bindings, ctx)?;
                match rel_expr {
                    None => out.extend(alt_states),
                    Some(re) => {
                        for st in alt_states {
                            out.extend(eval_rel_expr(re, node_idx, active_layer, &st, ctx)?);
                        }
                    }
                }
            }
            Ok(out)
        }
    }
}

fn eval_rel_expr(
    rel_expr: &RelExpr,
    origin_idx: usize,
    active_layer: GraphLayer,
    bindings: &Bindings,
    ctx: &mut ExecCtx<'_>,
) -> Result<Vec<Bindings>> {
    ctx.tick()?;
    match rel_expr {
        RelExpr::Single { rel, target } => {
            let layer = rel.explicit_layer.unwrap_or(active_layer);
            let candidates = search_relation(rel, origin_idx, layer, ctx.graph);
            let mut out = Vec::new();
            for step in candidates {
                ctx.tick()?;
                let Some(next_bindings) = bind_relation_step(rel, &step, bindings) else {
                    continue;
                };
                // Inherit the active layer into the target subpattern (parenthesized child
                // relations automatically receive `layer`).
                let target_states = eval_expr(target, step.target_idx, layer, &next_bindings, ctx)?;
                out.extend(target_states);
            }
            Ok(out)
        }
        RelExpr::Not(inner) => {
            let matched = eval_rel_expr(inner, origin_idx, active_layer, bindings, ctx)?;
            if matched.is_empty() {
                Ok(vec![bindings.clone()])
            } else {
                Ok(Vec::new())
            }
        }
        RelExpr::Optional(inner) => {
            let matched = eval_rel_expr(inner, origin_idx, active_layer, bindings, ctx)?;
            if matched.is_empty() {
                Ok(vec![bindings.clone()])
            } else {
                Ok(matched)
            }
        }
        RelExpr::And(items) => {
            let mut states = vec![bindings.clone()];
            for item in items {
                let mut next_states = Vec::new();
                for st in &states {
                    next_states.extend(eval_rel_expr(item, origin_idx, active_layer, st, ctx)?);
                }
                states = next_states;
                if states.is_empty() {
                    break;
                }
            }
            Ok(states)
        }
        RelExpr::Or(items) => {
            let mut out = Vec::new();
            for item in items {
                out.extend(eval_rel_expr(
                    item,
                    origin_idx,
                    active_layer,
                    bindings,
                    ctx,
                )?);
            }
            Ok(out)
        }
        RelExpr::Headed { head, trailing } => {
            let head_states = eval_rel_expr(head, origin_idx, active_layer, bindings, ctx)?;
            let mut out = Vec::new();
            for st in head_states {
                out.extend(eval_rel_expr(trailing, origin_idx, active_layer, &st, ctx)?);
            }
            Ok(out)
        }
    }
}

struct RelStep {
    target_idx: usize,
    reln: Option<String>,
    edge: Option<DependencyEdge>,
}

fn bind_relation_step(rel: &GraphRel, step: &RelStep, bindings: &Bindings) -> Option<Bindings> {
    let mut next = bindings.clone();
    if let Some(ref rname) = rel.reln_name {
        let actual_reln = step.reln.as_deref()?;
        if let Some(existing) = next.rels.get(rname) {
            if existing != actual_reln {
                return None;
            }
        } else {
            next.rels.insert(rname.clone(), actual_reln.to_string());
        }
    }
    if let Some(ref ename) = rel.edge_name {
        let actual_edge = step.edge.as_ref()?;
        if let Some(existing) = next.edges.get(ename) {
            if existing.id != actual_edge.id {
                return None;
            }
        } else {
            next.edges.insert(ename.clone(), actual_edge.clone());
        }
    }
    Some(next)
}

fn search_relation(
    rel: &GraphRel,
    origin_idx: usize,
    layer: GraphLayer,
    graph: &DependencyGraph,
) -> Vec<RelStep> {
    let Some(origin) = graph.node(origin_idx) else {
        return Vec::new();
    };
    let origin_major = origin.id().major();
    let matches_reln = |label: &str| -> bool {
        match &rel.reln_filter {
            Some(m) => m.is_match(label),
            None => true,
        }
    };

    match rel.kind {
        RelKind::Gov => graph
            .outgoing_edges(layer, origin_idx)
            .into_iter()
            .filter(|e| matches_reln(&e.reln))
            .map(|e| RelStep {
                target_idx: e.target,
                reln: Some(e.reln.clone()),
                edge: Some(e.clone()),
            })
            .collect(),
        RelKind::GovRight => graph
            .outgoing_edges(layer, origin_idx)
            .into_iter()
            .filter(|e| {
                matches_reln(&e.reln)
                    && graph
                        .node(e.target)
                        .is_some_and(|t| origin_major < t.id().major())
            })
            .map(|e| RelStep {
                target_idx: e.target,
                reln: Some(e.reln.clone()),
                edge: Some(e.clone()),
            })
            .collect(),
        RelKind::GovLeft => graph
            .outgoing_edges(layer, origin_idx)
            .into_iter()
            .filter(|e| {
                matches_reln(&e.reln)
                    && graph
                        .node(e.target)
                        .is_some_and(|t| origin_major > t.id().major())
            })
            .map(|e| RelStep {
                target_idx: e.target,
                reln: Some(e.reln.clone()),
                edge: Some(e.clone()),
            })
            .collect(),
        RelKind::Dep => graph
            .incoming_edges(layer, origin_idx)
            .into_iter()
            .filter(|e| matches_reln(&e.reln))
            .map(|e| RelStep {
                target_idx: e.source,
                reln: Some(e.reln.clone()),
                edge: Some(e.clone()),
            })
            .collect(),
        RelKind::DepRight => graph
            .incoming_edges(layer, origin_idx)
            .into_iter()
            .filter(|e| {
                matches_reln(&e.reln)
                    && graph
                        .node(e.source)
                        .is_some_and(|s| origin_major < s.id().major())
            })
            .map(|e| RelStep {
                target_idx: e.source,
                reln: Some(e.reln.clone()),
                edge: Some(e.clone()),
            })
            .collect(),
        RelKind::DepLeft => graph
            .incoming_edges(layer, origin_idx)
            .into_iter()
            .filter(|e| {
                matches_reln(&e.reln)
                    && graph
                        .node(e.source)
                        .is_some_and(|s| origin_major > s.id().major())
            })
            .map(|e| RelStep {
                target_idx: e.source,
                reln: Some(e.reln.clone()),
                edge: Some(e.clone()),
            })
            .collect(),
        RelKind::Connected => {
            let mut steps = Vec::new();
            for e in graph.outgoing_edges(layer, origin_idx) {
                if matches_reln(&e.reln) {
                    steps.push(RelStep {
                        target_idx: e.target,
                        reln: Some(e.reln.clone()),
                        edge: Some(e.clone()),
                    });
                }
            }
            for e in graph.incoming_edges(layer, origin_idx) {
                if matches_reln(&e.reln) {
                    steps.push(RelStep {
                        target_idx: e.source,
                        reln: Some(e.reln.clone()),
                        edge: Some(e.clone()),
                    });
                }
            }
            steps
        }
        RelKind::Ancestor {
            min_depth,
            max_depth,
        } => search_transitive(
            graph,
            layer,
            origin_idx,
            true,
            min_depth,
            max_depth,
            &matches_reln,
        ),
        RelKind::Descendant {
            min_depth,
            max_depth,
        } => search_transitive(
            graph,
            layer,
            origin_idx,
            false,
            min_depth,
            max_depth,
            &matches_reln,
        ),
        RelKind::Equals => vec![RelStep {
            target_idx: origin_idx,
            reln: None,
            edge: None,
        }],
        RelKind::RightImmSibling
        | RelKind::LeftImmSibling
        | RelKind::RightSibling
        | RelKind::LeftSibling => {
            // CoreNLP SIBLING_RELATION: union of children of all parents, filtered by word index order.
            let parents: BTreeSet<usize> = graph
                .incoming_edges(layer, origin_idx)
                .into_iter()
                .map(|e| e.source)
                .collect();
            let mut sibling_set: BTreeSet<(WordId, usize)> = BTreeSet::new();
            for p in parents {
                for e in graph.outgoing_edges(layer, p) {
                    if let Some(child) = graph.node(e.target) {
                        sibling_set.insert((child.id(), e.target));
                    }
                }
            }
            let mut steps = Vec::new();
            for (sib_id, sib_idx) in sibling_set {
                let sib_major = sib_id.major();
                let ok = match rel.kind {
                    RelKind::RightImmSibling => origin_major + 1 == sib_major,
                    RelKind::LeftImmSibling => sib_major + 1 == origin_major,
                    RelKind::RightSibling => origin_major < sib_major,
                    RelKind::LeftSibling => origin_major > sib_major,
                    _ => false,
                };
                if ok {
                    steps.push(RelStep {
                        target_idx: sib_idx,
                        reln: None,
                        edge: None,
                    });
                }
            }
            steps
        }
        RelKind::AdjRight | RelKind::Right | RelKind::AdjLeft | RelKind::Left => {
            let mut steps = Vec::new();
            for idx in graph.layer_node_indices(layer) {
                let Some(cand) = graph.node(idx) else {
                    continue;
                };
                let cand_major = cand.id().major();
                let ok = match rel.kind {
                    RelKind::AdjRight => origin_major + 1 == cand_major,
                    RelKind::Right => origin_major < cand_major,
                    RelKind::AdjLeft => cand_major + 1 == origin_major,
                    RelKind::Left => origin_major > cand_major,
                    _ => false,
                };
                if ok {
                    steps.push(RelStep {
                        target_idx: idx,
                        reln: None,
                        edge: None,
                    });
                }
            }
            steps
        }
    }
}

/// Cycle-safe transitive search (`>>` when `follow_outgoing == true`, `<<` otherwise).
///
/// Mirrors CoreNLP `GraphRelation.GRANDSOMETHING` and `LIMITED_GRANDPARENT`/`LIMITED_GRANDKID`:
/// filters on the relation label of the final edge arriving at the candidate node.
fn search_transitive<F>(
    graph: &DependencyGraph,
    layer: GraphLayer,
    origin_idx: usize,
    follow_outgoing: bool,
    min_depth: Option<usize>,
    max_depth: Option<usize>,
    matches_reln: &F,
) -> Vec<RelStep>
where
    F: Fn(&str) -> bool,
{
    let mut results = Vec::new();
    let mut yielded = BTreeSet::new();

    match (min_depth, max_depth) {
        (Some(start_d), Some(end_d)) => {
            // Level-by-level BFS up to end_d with per-depth visited tracking to handle cycles safely.
            let mut frontier = vec![origin_idx];
            for depth in 1..=end_d {
                let mut seen_this_depth = BTreeSet::new();
                let mut next_frontier = Vec::new();
                for cur in frontier {
                    let edges = if follow_outgoing {
                        graph.outgoing_edges(layer, cur)
                    } else {
                        graph.incoming_edges(layer, cur)
                    };
                    for edge in edges {
                        let next_node = if follow_outgoing {
                            edge.target
                        } else {
                            edge.source
                        };
                        if depth >= start_d && matches_reln(&edge.reln) && yielded.insert(next_node)
                        {
                            results.push(RelStep {
                                target_idx: next_node,
                                reln: Some(edge.reln.clone()),
                                edge: None,
                            });
                        }
                        if seen_this_depth.insert(next_node) {
                            next_frontier.push(next_node);
                        }
                    }
                }
                frontier = next_frontier;
                if frontier.is_empty() {
                    break;
                }
            }
        }
        _ => {
            // Unbounded cycle-safe DFS/BFS traversal.
            let mut visited = BTreeSet::new();
            let mut stack = vec![origin_idx];
            while let Some(cur) = stack.pop() {
                let edges = if follow_outgoing {
                    graph.outgoing_edges(layer, cur)
                } else {
                    graph.incoming_edges(layer, cur)
                };
                for edge in edges {
                    let next_node = if follow_outgoing {
                        edge.target
                    } else {
                        edge.source
                    };
                    if visited.insert(next_node) {
                        stack.push(next_node);
                    }
                    if matches_reln(&edge.reln) && yielded.insert(next_node) {
                        results.push(RelStep {
                            target_idx: next_node,
                            reln: Some(edge.reln.clone()),
                            edge: None,
                        });
                    }
                }
            }
        }
    }

    // Sort results by canonical WordId order for determinism.
    results.sort_by_key(|step| {
        graph
            .node(step.target_idx)
            .map(GraphNode::id)
            .unwrap_or(WordId::Single(u32::MAX))
    });
    results
}

fn match_node_desc(
    desc: &NodeDesc,
    node_idx: usize,
    active_layer: GraphLayer,
    bindings: &Bindings,
    graph: &DependencyGraph,
) -> Option<Bindings> {
    let node = graph.node(node_idx)?;

    // Check backreference consistency first if this node variable was already bound.
    let mut next = bindings.clone();
    if let Some(ref name) = desc.name {
        if let Some(&bound_idx) = next.nodes.get(name) {
            if bound_idx != node_idx {
                return None;
            }
        } else {
            next.nodes.insert(name.clone(), node_idx);
        }
    }

    // CoreNLP `{#}` matches only `IndexedWord.NO_WORD` (never a real graph node).
    if desc.is_empty_sentinel {
        return if desc.negated { Some(next) } else { None };
    }

    if desc.is_root {
        let is_root = graph.is_root(active_layer, node_idx);
        if desc.negated == is_root {
            return None;
        }
    }

    let mut temp_vars = BTreeMap::new();
    let mut attrs_ok = true;

    for constraint in &desc.attrs {
        let val = node.attr(&constraint.key);
        if !check_attr_constraint(constraint, val.as_deref(), &next.vars, &mut temp_vars) {
            attrs_ok = false;
            break;
        }
    }

    if attrs_ok {
        for map_c in &desc.map_attrs {
            if !check_map_constraint(map_c, node.feats_map(), &next.vars, &mut temp_vars) {
                attrs_ok = false;
                break;
            }
        }
    }

    let final_ok = if desc.negated { !attrs_ok } else { attrs_ok };
    if final_ok {
        if !desc.negated {
            for (k, v) in temp_vars {
                next.vars.insert(k, v);
            }
        }
        Some(next)
    } else {
        None
    }
}

fn check_attr_constraint(
    constraint: &AttrConstraint,
    node_val: Option<&str>,
    existing_vars: &BTreeMap<String, String>,
    temp_vars: &mut BTreeMap<String, String>,
) -> bool {
    let Some(val) = node_val else {
        return constraint.mode.matches_missing();
    };

    let matched = if constraint.var_groups.is_empty() {
        constraint.matcher.is_match(val)
    } else if let Some(caps) = constraint.matcher.captures(val) {
        let mut vars_ok = true;
        for vg in &constraint.var_groups {
            let captured = caps.get(vg.group_num).and_then(|opt| opt.as_deref());
            let Some(cap_str) = captured else {
                vars_ok = false;
                break;
            };
            if let Some(prev) = existing_vars
                .get(&vg.var_name)
                .or_else(|| temp_vars.get(&vg.var_name))
            {
                if prev != cap_str {
                    vars_ok = false;
                    break;
                }
            } else {
                temp_vars.insert(vg.var_name.clone(), cap_str.to_string());
            }
        }
        vars_ok
    } else {
        false
    };

    if constraint.mode.is_negated() {
        !matched
    } else {
        matched
    }
}

fn check_map_constraint(
    constraint: &MapConstraint,
    feats: &BTreeMap<String, String>,
    existing_vars: &BTreeMap<String, String>,
    temp_vars: &mut BTreeMap<String, String>,
) -> bool {
    match &constraint.key_matcher {
        MapKeyMatcher::Exact(k) => {
            let val = feats.get(k).map(String::as_str);
            let dummy = AttrConstraint {
                key: crate::attr::AttrKey::Feats,
                matcher: constraint.val_matcher.clone(),
                mode: constraint.mode,
                var_groups: constraint.var_groups.clone(),
            };
            check_attr_constraint(&dummy, val, existing_vars, temp_vars)
        }
        MapKeyMatcher::Regex(key_re) => {
            let matching_vals: Vec<&str> = feats
                .iter()
                .filter(|(k, _)| key_re.is_match(k))
                .map(|(_, v)| v.as_str())
                .collect();
            if matching_vals.is_empty() {
                return constraint.mode.matches_missing();
            }
            if constraint.mode.is_negated() {
                matching_vals
                    .iter()
                    .all(|v| !constraint.val_matcher.is_match(v))
            } else {
                matching_vals
                    .iter()
                    .any(|v| constraint.val_matcher.is_match(v))
            }
        }
    }
}

fn apply_postprocess(
    matches: &mut Vec<RawSemgrexMatch>,
    pp: &PostProcess,
    graph: &DependencyGraph,
) {
    match pp.kind {
        PostProcessKind::Uniq => {
            if pp.keys.is_empty() {
                matches.truncate(1);
                return;
            }
            let mut seen = BTreeSet::new();
            matches.retain(|m| {
                let sig = extract_postprocess_key(m, &pp.keys, graph);
                seen.insert(sig)
            });
        }
        PostProcessKind::Sort => {
            matches.sort_by(|a, b| {
                extract_postprocess_key(a, &pp.keys, graph)
                    .cmp(&extract_postprocess_key(b, &pp.keys, graph))
            });
        }
        PostProcessKind::Rsort => {
            matches.sort_by(|a, b| {
                extract_postprocess_key(b, &pp.keys, graph)
                    .cmp(&extract_postprocess_key(a, &pp.keys, graph))
            });
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum PostKey {
    Missing,
    Node(WordId),
    Text(String),
}

fn extract_postprocess_key(
    m: &RawSemgrexMatch,
    keys: &[String],
    graph: &DependencyGraph,
) -> Vec<PostKey> {
    if keys.is_empty() {
        let root_key = graph
            .node(m.root_idx)
            .map(|n| PostKey::Node(n.id()))
            .unwrap_or(PostKey::Missing);
        return vec![root_key];
    }
    keys.iter()
        .map(|k| {
            if let Some(&idx) = m.nodes.get(k) {
                graph
                    .node(idx)
                    .map(|n| PostKey::Node(n.id()))
                    .unwrap_or(PostKey::Missing)
            } else if let Some(edge) = m.edges.get(k) {
                PostKey::Text(edge.reln.clone())
            } else if let Some(reln) = m.rels.get(k) {
                PostKey::Text(reln.clone())
            } else if let Some(v) = m.vars.get(k) {
                PostKey::Text(v.clone())
            } else {
                PostKey::Missing
            }
        })
        .collect()
}
