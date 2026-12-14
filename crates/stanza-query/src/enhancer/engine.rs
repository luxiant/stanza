//! Five-stage Enhanced UD transformation pipeline and transactional layer-2 write-back.

// DD:DQ-192 — Implements the 5-stage Enhanced UD pipeline atop DependencyGraph and SentenceView.
// DD:DQ-193 — Writes DEPS in canonical sorted order via Word::set_deps and Sentence::empty_words_mut with optional UD Level 2 validation.
// DD:DQ-194 — Enforces transactional safety, overwrite/keep-empty policies, and E502 guards on unparsed sentences.
// DD:DQ-197 — Implements UniversalEnhancer and UniversalEnglishGrammaticalStructure dual paths, overwrite/keep_empty_nodes, Empty Node field copy, and unparsed E502 guards.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use stanza_resf_doc::{
    Sentence, ValidationLevel, ValidationOptions, Word, WordId, validate_sentence,
};
use stanza_resf_infra::{Result, StanzaError};

use crate::attr::{AttrKey, SentenceView};
use crate::matcher::StringMatcher;
use crate::semgrex::{DependencyGraph, GraphLayer};

use super::rules::{EnhancerLanguageRules, normalize_lexical_parts};
use super::{UdEnhancerOptions, UdEnhancerSentenceReport};

const ENHANCER_ENGINE: &str = "ud_enhancer";
const MAX_GAPPING_ITERATIONS: usize = 10;
const GAPPING_GAP_PENALTY: f64 = -10.0;
const GAPPING_POS_MISMATCH_PENALTY: f64 = -2.0;

#[derive(Debug, Clone)]
struct EnhNode {
    id: WordId,
    text: String,
    lemma: Option<String>,
    upos: Option<String>,
    xpos: Option<String>,
    feats_raw: Option<String>,
    feats_map: BTreeMap<String, String>,
    is_new_empty: bool,
    is_preserved_empty: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EnhEdge {
    gov: usize,
    dep: usize,
    reln: String,
}

#[derive(Debug, Clone)]
struct EnhGraph {
    nodes: Vec<EnhNode>,
    id_to_idx: BTreeMap<WordId, usize>,
    roots: BTreeSet<usize>,
    edges: Vec<EnhEdge>,
    max_empty_minor: BTreeMap<u32, u32>,
}

impl EnhGraph {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            id_to_idx: BTreeMap::new(),
            roots: BTreeSet::new(),
            edges: Vec::new(),
            max_empty_minor: BTreeMap::new(),
        }
    }

    fn add_node(&mut self, node: EnhNode) -> usize {
        if let WordId::Empty { major, minor } = node.id {
            let entry = self.max_empty_minor.entry(major).or_insert(0);
            if minor > *entry {
                *entry = minor;
            }
        }
        let idx = self.nodes.len();
        self.id_to_idx.insert(node.id, idx);
        self.nodes.push(node);
        idx
    }

    fn alloc_empty_copy(&mut self, source_idx: usize) -> usize {
        let src = self.nodes[source_idx].clone();
        let major = src.id.major();
        let next_minor = {
            let entry = self.max_empty_minor.entry(major).or_insert(0);
            *entry += 1;
            *entry
        };
        let copy = EnhNode {
            id: WordId::Empty {
                major,
                minor: next_minor,
            },
            text: src.text,
            lemma: src.lemma,
            upos: src.upos,
            xpos: src.xpos,
            feats_raw: src.feats_raw,
            feats_map: src.feats_map,
            is_new_empty: true,
            is_preserved_empty: false,
        };
        self.add_node(copy)
    }

    fn contains_edge_pair(&self, gov: usize, dep: usize) -> bool {
        self.edges.iter().any(|e| e.gov == gov && e.dep == dep)
    }

    fn contains_exact_edge(&self, gov: usize, dep: usize, reln: &str) -> bool {
        self.edges
            .iter()
            .any(|e| e.gov == gov && e.dep == dep && e.reln == reln)
    }

    fn add_edge(&mut self, gov: usize, dep: usize, reln: impl Into<String>) -> bool {
        if gov == dep {
            return false;
        }
        let reln = reln.into();
        if self.contains_exact_edge(gov, dep, &reln) {
            return false;
        }
        self.edges.push(EnhEdge { gov, dep, reln });
        true
    }

    fn remove_exact_edge(&mut self, gov: usize, dep: usize, reln: &str) {
        self.edges
            .retain(|e| !(e.gov == gov && e.dep == dep && e.reln == reln));
    }

    fn update_edge_reln(&mut self, gov: usize, dep: usize, old_reln: &str, new_reln: String) {
        if old_reln == new_reln {
            return;
        }
        let already_present = self.contains_exact_edge(gov, dep, &new_reln);
        if already_present {
            self.remove_exact_edge(gov, dep, old_reln);
            return;
        }
        for edge in &mut self.edges {
            if edge.gov == gov && edge.dep == dep && edge.reln == old_reln {
                edge.reln = new_reln;
                break;
            }
        }
    }

    fn outgoing(&self, gov: usize) -> Vec<EnhEdge> {
        self.edges
            .iter()
            .filter(|e| e.gov == gov)
            .cloned()
            .collect()
    }

    fn incoming(&self, dep: usize) -> Vec<EnhEdge> {
        self.edges
            .iter()
            .filter(|e| e.dep == dep)
            .cloned()
            .collect()
    }

    fn has_outgoing_reln(&self, gov: usize, reln: &str) -> bool {
        self.edges.iter().any(|e| e.gov == gov && e.reln == reln)
    }

    fn has_outgoing_prefix(&self, gov: usize, prefix: &str) -> bool {
        self.edges
            .iter()
            .any(|e| e.gov == gov && e.reln.starts_with(prefix))
    }

    fn word_id(&self, idx: usize) -> WordId {
        self.nodes[idx].id
    }

    fn yield_indices(&self, root: usize) -> Vec<usize> {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(root);
        queue.push_back(root);
        while let Some(curr) = queue.pop_front() {
            for edge in &self.edges {
                if edge.gov == curr && visited.insert(edge.dep) {
                    queue.push_back(edge.dep);
                }
            }
        }
        let mut out: Vec<usize> = visited.into_iter().collect();
        out.sort_by_key(|&i| self.word_id(i));
        out
    }

    fn shortest_directed_path(&self, start: usize, goal: usize) -> Option<Vec<EnhEdge>> {
        if start == goal {
            return Some(Vec::new());
        }
        let mut visited = BTreeSet::new();
        let mut parent: BTreeMap<usize, EnhEdge> = BTreeMap::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);

        while let Some(curr) = queue.pop_front() {
            let mut outgoing = self.outgoing(curr);
            outgoing.sort_by(|a, b| {
                self.word_id(a.dep)
                    .cmp(&self.word_id(b.dep))
                    .then_with(|| a.reln.cmp(&b.reln))
            });
            for edge in outgoing {
                if visited.insert(edge.dep) {
                    let next = edge.dep;
                    parent.insert(next, edge);
                    if next == goal {
                        let mut path = Vec::new();
                        let mut cur = goal;
                        while cur != start {
                            let e = parent.get(&cur)?;
                            path.push(e.clone());
                            cur = e.gov;
                        }
                        path.reverse();
                        return Some(path);
                    }
                    queue.push_back(next);
                }
            }
        }
        None
    }

    fn regular_node_by_major(&self, major: u32) -> Option<usize> {
        self.id_to_idx.get(&WordId::Single(major)).copied()
    }
}

pub(crate) fn enhance_sentence_impl(
    sentence: &Sentence,
    sentence_index: usize,
    rules: &EnhancerLanguageRules,
    rel_pronoun_matcher: Option<&StringMatcher>,
    options: &UdEnhancerOptions,
) -> Result<(Sentence, UdEnhancerSentenceReport)> {
    let view = SentenceView::new(sentence);
    let regular_words = view.regular_words();

    // Empty sentences (0 regular words) pass through as a no-op.
    if regular_words.is_empty() {
        return Ok((
            sentence.clone(),
            UdEnhancerSentenceReport {
                sentence_index,
                changed: false,
                skipped_existing: false,
                enhanced_edges_count: 0,
                added_edges_count: 0,
                empty_nodes_created: 0,
                empty_nodes_preserved: sentence.empty_words().len(),
            },
        ));
    }

    let dep_graph = DependencyGraph::from_sentence(sentence);
    let has_existing_deps = dep_graph.has_enhanced();

    // DD:DQ-194 — Preserve existing deps/empty_words as a no-op when overwrite_existing is false.
    if has_existing_deps && !options.overwrite_existing() {
        let existing_edge_count = dep_graph.edges(GraphLayer::Enhanced).len()
            + dep_graph.roots(GraphLayer::Enhanced).len();
        return Ok((
            sentence.clone(),
            UdEnhancerSentenceReport {
                sentence_index,
                changed: false,
                skipped_existing: true,
                enhanced_edges_count: existing_edge_count,
                added_edges_count: 0,
                empty_nodes_created: 0,
                empty_nodes_preserved: sentence.empty_words().len(),
            },
        ));
    }

    // Validate that every regular word in a non-empty sentence has complete basic dependency annotations.
    validate_basic_tree_ready(&view, sentence_index)?;

    // Build internal working graph from DependencyGraph + SentenceView.
    let mut graph = build_initial_graph(&view, &dep_graph, options);
    let initial_edge_count = graph.edges.len() + graph.roots.len();
    let preserved_empty_count = graph.nodes.iter().filter(|n| n.is_preserved_empty).count();

    // Execute the 5-stage pipeline in either English or Universal UD v2 order.
    let use_english_order = rules.english_multiword_cc() || rules.treat_cc_verb_adj_only();
    if use_english_order {
        if options.enhance_gapping() && rules.enable_gapping() {
            apply_gapping_enhancements(&mut graph);
        }
        if options.enhance_lexicalization() {
            apply_case_marker_information(&mut graph, rules);
            apply_conj_information(&mut graph, rules);
        }
        if options.enhance_relcl() {
            apply_add_ref(&mut graph, rules, rel_pronoun_matcher);
            apply_collapse_referent(&mut graph, rules);
        }
        if options.enhance_conj_propagation() {
            apply_propagate_conjuncts(&mut graph, rules);
        }
        if options.enhance_xcomp_subject() {
            apply_add_extra_nsubj(&mut graph, rules);
        }
        apply_correct_subj_pass(&mut graph);
    } else {
        if options.enhance_gapping() && rules.enable_gapping() {
            apply_gapping_enhancements(&mut graph);
        }
        if options.enhance_relcl() {
            apply_add_ref(&mut graph, rules, rel_pronoun_matcher);
            apply_collapse_referent(&mut graph, rules);
        }
        if options.enhance_conj_propagation() {
            apply_propagate_conjuncts(&mut graph, rules);
        }
        if options.enhance_xcomp_subject() {
            apply_add_extra_nsubj(&mut graph, rules);
            apply_correct_subj_pass(&mut graph);
        }
        if options.enhance_lexicalization() {
            apply_case_marker_information(&mut graph, rules);
            apply_case_marker_for_conjunctions(&mut graph);
            apply_conj_information(&mut graph, rules);
        }
    }

    // Transactionally materialize enhanced DEPS and empty nodes onto a cloned Sentence.
    let candidate = materialize_sentence(sentence, &graph, options)?;

    if options.validate_after_enhance() {
        let val_opts = ValidationOptions::new()
            .with_max_level(ValidationLevel::Level2)
            .with_check_enhanced_deps(true);
        let report = validate_sentence(&candidate, &val_opts);
        if !report.is_valid() {
            let first = report
                .issues()
                .first()
                .map(|i| format!("{}: {}", i.code(), i.message()))
                .unwrap_or_else(|| "unknown validation error".to_string());
            return Err(StanzaError::query_exec(
                ENHANCER_ENGINE,
                format!(
                    "enhanced sentence {sentence_index} failed UD Level 2 validation ({} issue(s); first: {first})",
                    report.issues().len()
                ),
            ));
        }
    }

    let final_edge_count = graph.edges.len() + graph.roots.len();
    let created_empty_count = graph.nodes.iter().filter(|n| n.is_new_empty).count();
    let changed = candidate != *sentence;

    Ok((
        candidate,
        UdEnhancerSentenceReport {
            sentence_index,
            changed,
            skipped_existing: false,
            enhanced_edges_count: final_edge_count,
            added_edges_count: final_edge_count.saturating_sub(initial_edge_count),
            empty_nodes_created: created_empty_count,
            empty_nodes_preserved: preserved_empty_count,
        },
    ))
}

fn validate_basic_tree_ready(view: &SentenceView<'_>, sentence_index: usize) -> Result<()> {
    let regular = view.regular_words();
    let valid_ids: BTreeSet<u32> = regular.iter().map(|w| w.id().major()).collect();
    let mut has_root = false;

    for wv in regular {
        let word = wv.word();
        let wid = word.id().major();
        let Some(head) = word.head() else {
            return Err(StanzaError::query_exec(
                ENHANCER_ENGINE,
                format!(
                    "sentence {sentence_index} word {wid} ('{}') is missing basic dependency head",
                    word.text()
                ),
            ));
        };
        let Some(deprel) = word.deprel() else {
            return Err(StanzaError::query_exec(
                ENHANCER_ENGINE,
                format!(
                    "sentence {sentence_index} word {wid} ('{}') is missing basic dependency relation",
                    word.text()
                ),
            ));
        };
        if deprel.is_empty() || deprel == "_" {
            return Err(StanzaError::query_exec(
                ENHANCER_ENGINE,
                format!(
                    "sentence {sentence_index} word {wid} ('{}') has empty basic dependency relation",
                    word.text()
                ),
            ));
        }
        if head == 0 {
            has_root = true;
        } else {
            if head == wid {
                return Err(StanzaError::query_exec(
                    ENHANCER_ENGINE,
                    format!(
                        "sentence {sentence_index} word {wid} ('{}') has a self-loop basic head",
                        word.text()
                    ),
                ));
            }
            if !valid_ids.contains(&head) {
                return Err(StanzaError::query_exec(
                    ENHANCER_ENGINE,
                    format!(
                        "sentence {sentence_index} word {wid} ('{}') references non-existent basic head {head}",
                        word.text()
                    ),
                ));
            }
        }
    }

    if !has_root {
        return Err(StanzaError::query_exec(
            ENHANCER_ENGINE,
            format!("sentence {sentence_index} has no basic root word (head == 0)"),
        ));
    }

    Ok(())
}

fn build_initial_graph(
    view: &SentenceView<'_>,
    dep_graph: &DependencyGraph,
    options: &UdEnhancerOptions,
) -> EnhGraph {
    let mut graph = EnhGraph::new();
    let mut dep_idx_to_enh_idx: BTreeMap<usize, usize> = BTreeMap::new();

    // Add regular words from DependencyGraph in canonical WordId order.
    for dep_idx in dep_graph.layer_node_indices(GraphLayer::Basic) {
        let Some(gnode) = dep_graph.node(dep_idx) else {
            continue;
        };
        let feats_raw = view
            .get_by_id(gnode.id())
            .and_then(|wv| wv.attr(&AttrKey::Feats))
            .map(|c| c.into_owned());
        let enh_idx = graph.add_node(EnhNode {
            id: gnode.id(),
            text: gnode.text().to_string(),
            lemma: gnode.attr(&AttrKey::Lemma).map(|c| c.into_owned()),
            upos: gnode.attr(&AttrKey::Upos).map(|c| c.into_owned()),
            xpos: gnode.attr(&AttrKey::Xpos).map(|c| c.into_owned()),
            feats_raw,
            feats_map: gnode.feats_map().clone(),
            is_new_empty: false,
            is_preserved_empty: false,
        });
        dep_idx_to_enh_idx.insert(dep_idx, enh_idx);
    }

    // Stage 1: copy basic dependency tree (roots + edges).
    if options.copy_basic_deps() {
        for &r_dep_idx in dep_graph.roots(GraphLayer::Basic) {
            if let Some(&enh_idx) = dep_idx_to_enh_idx.get(&r_dep_idx) {
                graph.roots.insert(enh_idx);
            }
        }
        for edge in dep_graph.edges(GraphLayer::Basic) {
            if let (Some(&gov), Some(&dep)) = (
                dep_idx_to_enh_idx.get(&edge.source()),
                dep_idx_to_enh_idx.get(&edge.target()),
            ) {
                graph.add_edge(gov, dep, edge.reln().to_string());
            }
        }
    }

    // CoreNLP UniversalEnhancer.copyEmptyNodes (`-keepEmpty` semantics).
    if options.keep_existing_empty_nodes() && dep_graph.has_enhanced() {
        let mut has_any_empty = false;
        for dep_idx in dep_graph.layer_node_indices(GraphLayer::Enhanced) {
            let Some(gnode) = dep_graph.node(dep_idx) else {
                continue;
            };
            if !gnode.is_empty_node() {
                continue;
            }
            has_any_empty = true;
            let feats_raw = view
                .get_by_id(gnode.id())
                .and_then(|wv| wv.attr(&AttrKey::Feats))
                .map(|c| c.into_owned());
            let enh_idx = graph.add_node(EnhNode {
                id: gnode.id(),
                text: gnode.text().to_string(),
                lemma: gnode.attr(&AttrKey::Lemma).map(|c| c.into_owned()),
                upos: gnode.attr(&AttrKey::Upos).map(|c| c.into_owned()),
                xpos: gnode.attr(&AttrKey::Xpos).map(|c| c.into_owned()),
                feats_raw,
                feats_map: gnode.feats_map().clone(),
                is_new_empty: false,
                is_preserved_empty: true,
            });
            dep_idx_to_enh_idx.insert(dep_idx, enh_idx);
        }

        if has_any_empty {
            // Remove all basic `orphan` edges before copying preserved empty-node edges.
            graph.edges.retain(|e| e.reln != "orphan");

            for &r_dep_idx in dep_graph.roots(GraphLayer::Enhanced) {
                if let Some(gnode) = dep_graph.node(r_dep_idx)
                    && gnode.is_empty_node()
                    && let Some(&enh_idx) = dep_idx_to_enh_idx.get(&r_dep_idx)
                {
                    graph.roots.insert(enh_idx);
                }
            }

            for edge in dep_graph.edges(GraphLayer::Enhanced) {
                let src_is_empty = dep_graph
                    .node(edge.source())
                    .is_some_and(|n| n.is_empty_node());
                let dst_is_empty = dep_graph
                    .node(edge.target())
                    .is_some_and(|n| n.is_empty_node());
                if (edge.reln() == "orphan" || src_is_empty || dst_is_empty)
                    && let (Some(&gov), Some(&dep)) = (
                        dep_idx_to_enh_idx.get(&edge.source()),
                        dep_idx_to_enh_idx.get(&edge.target()),
                    )
                {
                    // Replace any conflicting basic conj edge to the orphan's former governor
                    // when the enhanced graph already routes through an empty node.
                    graph.add_edge(gov, dep, edge.reln().to_string());
                }
            }

            // If an empty node now holds the incoming `conj*` edge and supplies the original
            // orphan governor as a dependent, drop the stale basic direct edge to avoid duplicates.
            let empty_children: BTreeSet<usize> = graph
                .edges
                .iter()
                .filter(|e| graph.nodes[e.gov].is_preserved_empty)
                .map(|e| e.dep)
                .collect();
            let empty_conj_govs: BTreeSet<usize> = graph
                .edges
                .iter()
                .filter(|e| {
                    graph.nodes[e.dep].is_preserved_empty
                        && (e.reln == "conj" || e.reln.starts_with("conj:"))
                })
                .map(|e| e.gov)
                .collect();
            graph.edges.retain(|e| {
                !(empty_conj_govs.contains(&e.gov)
                    && empty_children.contains(&e.dep)
                    && !graph.nodes[e.dep].is_preserved_empty
                    && (e.reln == "conj" || e.reln.starts_with("conj:")))
            });
        }
    }

    graph
}

// -----------------------------------------------------------------------------
// Stage 2: Gapping / `orphan` ellipsis recovery (CoreNLP UniversalGappingEnhancer)
// -----------------------------------------------------------------------------

fn coarsen_upos(upos: Option<&str>) -> &str {
    match upos {
        Some("PROPN" | "PRON" | "NUM" | "DET") => "NOUN",
        Some(other) => other,
        None => "_",
    }
}

fn is_argument_reln(reln: &str) -> bool {
    matches!(
        reln,
        "obj"
            | "iobj"
            | "xcomp"
            | "ccomp"
            | "nmod"
            | "nmod:tmod"
            | "nmod:npadvmod"
            | "advcl"
            | "acl"
            | "compound:prt"
    ) || reln.starts_with("nsubj")
        || reln.starts_with("csubj")
        || reln.starts_with("obl")
}

fn is_clausal_argument_reln(reln: &str) -> bool {
    matches!(reln, "xcomp" | "ccomp" | "advcl" | "acl") || reln.starts_with("csubj")
}

fn is_core_argument_reln(reln: &str) -> bool {
    matches!(
        reln,
        "xcomp" | "ccomp" | "obj" | "iobj" | "expl" | "compound:prt"
    ) || reln.starts_with("nsubj")
        || reln.starts_with("csubj")
}

fn is_argument_edge(graph: &EnhGraph, edge: &EnhEdge) -> bool {
    if !is_argument_reln(&edge.reln) {
        return false;
    }
    !graph.has_outgoing_reln(edge.dep, "orphan")
}

fn is_clausal_argument_edge(graph: &EnhGraph, edge: &EnhEdge) -> bool {
    if !is_clausal_argument_reln(&edge.reln) {
        return false;
    }
    !graph.has_outgoing_reln(edge.dep, "orphan")
}

fn collect_argument_subsequences(graph: &EnhGraph, head: usize, out: &mut Vec<usize>) {
    let mut edges = graph.outgoing(head);
    edges.sort_by_key(|e| graph.word_id(e.dep));
    for edge in edges {
        if is_argument_edge(graph, &edge) {
            out.push(edge.dep);
            if is_clausal_argument_edge(graph, &edge) {
                collect_argument_subsequences(graph, edge.dep, out);
            }
        }
    }
}

fn build_argument_combinations(
    idx: usize,
    prefix: &[usize],
    variants: &[Vec<usize>],
    out: &mut Vec<Vec<usize>>,
) {
    if idx >= variants.len() {
        out.push(prefix.to_vec());
        return;
    }
    for &candidate in &variants[idx] {
        let mut next = Vec::with_capacity(variants.len());
        next.extend_from_slice(prefix);
        next.push(candidate);
        build_argument_combinations(idx + 1, &next, variants, out);
    }
}

fn get_full_conjunct_argument_sequences(
    graph: &EnhGraph,
    conj_gov: usize,
    orphan_gov: usize,
) -> Vec<Vec<usize>> {
    let mut variants: Vec<Vec<usize>> = Vec::new();
    let orphan_id = graph.word_id(orphan_gov);
    let mut outgoing = graph.outgoing(conj_gov);
    outgoing.sort_by_key(|e| graph.word_id(e.dep));

    for edge in outgoing {
        if is_argument_edge(graph, &edge) && graph.word_id(edge.dep) < orphan_id {
            let mut arg_variants = vec![edge.dep];
            collect_argument_subsequences(graph, edge.dep, &mut arg_variants);
            variants.push(arg_variants);
        }
    }

    if variants.is_empty() {
        return Vec::new();
    }
    variants.sort_by_key(|v| graph.word_id(v[0]));

    let mut sequences = Vec::new();
    build_argument_combinations(0, &[], &variants, &mut sequences);
    sequences
}

fn get_gapped_conjunct_arguments(graph: &EnhGraph, orphan_gov: usize) -> Vec<usize> {
    let mut args = vec![orphan_gov];
    for edge in graph.outgoing(orphan_gov) {
        if edge.reln == "orphan" {
            args.push(edge.dep);
        }
    }
    args.sort_by_key(|&idx| graph.word_id(idx));
    args.dedup();
    args
}

fn align_arguments(
    graph: &EnhGraph,
    full_args: &[usize],
    gapped_args: &[usize],
) -> (f64, Vec<Option<usize>>) {
    let n = full_args.len();
    let m = gapped_args.len();
    let mut scores = vec![vec![0.0_f64; m + 1]; n + 1];
    let mut back = vec![vec![(0usize, 0usize); m + 1]; n + 1];

    for i in 1..=n {
        scores[i][0] = (i as f64) * GAPPING_GAP_PENALTY;
        back[i][0] = (i - 1, 0);
    }
    for j in 1..=m {
        scores[0][j] = (j as f64) * GAPPING_GAP_PENALTY;
        back[0][j] = (0, j - 1);
    }

    for i in 1..=n {
        for j in 1..=m {
            let full_pos = coarsen_upos(graph.nodes[full_args[i - 1]].upos.as_deref());
            let gap_pos = coarsen_upos(graph.nodes[gapped_args[j - 1]].upos.as_deref());
            let pos_score = if full_pos == gap_pos {
                0.0
            } else {
                GAPPING_POS_MISMATCH_PENALTY
            };
            let match_score = scores[i - 1][j - 1] + pos_score;
            let del_score = scores[i - 1][j] + GAPPING_GAP_PENALTY;
            let ins_score = scores[i][j - 1] + GAPPING_GAP_PENALTY;

            if match_score >= del_score && match_score >= ins_score {
                scores[i][j] = match_score;
                back[i][j] = (i - 1, j - 1);
            } else if del_score > match_score && del_score >= ins_score {
                scores[i][j] = del_score;
                back[i][j] = (i - 1, j);
            } else {
                scores[i][j] = ins_score;
                back[i][j] = (i, j - 1);
            }
        }
    }

    let mut i = n;
    let mut j = m;
    let mut aligned_a: Vec<Option<usize>> = Vec::new();
    let mut aligned_b: Vec<Option<usize>> = Vec::new();
    while i > 0 || j > 0 {
        let (ni, nj) = back[i][j];
        if ni + 1 == i && nj + 1 == j {
            aligned_a.push(Some(ni));
            aligned_b.push(Some(nj));
        } else if ni + 1 == i && nj == j {
            aligned_a.push(Some(ni));
            aligned_b.push(None);
        } else {
            aligned_a.push(None);
            aligned_b.push(Some(nj));
        }
        i = ni;
        j = nj;
    }
    aligned_a.reverse();
    aligned_b.reverse();

    let mut result = Vec::with_capacity(m);
    for k in 0..aligned_b.len() {
        if aligned_b[k].is_some() {
            result.push(aligned_a[k]);
        }
    }
    (scores[n][m], result)
}

fn find_leftmost_gapping_pair(graph: &EnhGraph) -> Option<(usize, usize, String)> {
    let mut best: Option<(usize, usize, String)> = None;
    for edge in &graph.edges {
        if graph.has_outgoing_reln(edge.dep, "orphan") {
            let replace = match &best {
                None => true,
                Some((_, best_orphan, _)) => graph.word_id(edge.dep) < graph.word_id(*best_orphan),
            };
            if replace {
                best = Some((edge.gov, edge.dep, edge.reln.clone()));
            }
        }
    }
    best
}

fn apply_gapping_enhancements(graph: &mut EnhGraph) {
    let mut iterations = 0;
    while iterations < MAX_GAPPING_ITERATIONS {
        let Some((conj_gov, orphan_gov, conj_reln)) = find_leftmost_gapping_pair(graph) else {
            break;
        };
        iterations += 1;

        let full_seqs = get_full_conjunct_argument_sequences(graph, conj_gov, orphan_gov);
        let gapped_args = get_gapped_conjunct_arguments(graph, orphan_gov);
        if full_seqs.is_empty() {
            break;
        }

        let mut best_score = f64::NEG_INFINITY;
        let mut best_full: Option<Vec<usize>> = None;
        let mut best_align: Vec<Option<usize>> = Vec::new();
        for seq in full_seqs {
            let (score, align) = align_arguments(graph, &seq, &gapped_args);
            if score > best_score {
                best_score = score;
                best_full = Some(seq);
                best_align = align;
            }
        }

        let Some(full_args) = best_full else {
            break;
        };

        let mut copied_nodes: BTreeMap<usize, usize> = BTreeMap::new();
        let conj_gov_copy = graph.alloc_empty_copy(conj_gov);
        graph.remove_exact_edge(conj_gov, orphan_gov, &conj_reln);
        graph.add_edge(conj_gov, conj_gov_copy, conj_reln);
        copied_nodes.insert(conj_gov, conj_gov_copy);

        for (i, &dep) in gapped_args.iter().enumerate() {
            if graph.contains_exact_edge(orphan_gov, dep, "orphan") {
                graph.remove_exact_edge(orphan_gov, dep, "orphan");
            }
            match best_align.get(i).copied().flatten() {
                None => {
                    graph.add_edge(conj_gov_copy, dep, "dep");
                }
                Some(align_idx) => {
                    let parallel_arg = full_args[align_idx];
                    if let Some(path) = graph.shortest_directed_path(conj_gov, parallel_arg) {
                        let path_len = path.len();
                        for (j, pedge) in path.into_iter().enumerate() {
                            let mut created_node = false;
                            let src = if let Some(&existing) = copied_nodes.get(&pedge.gov) {
                                existing
                            } else {
                                let copy = graph.alloc_empty_copy(pedge.gov);
                                copied_nodes.insert(pedge.gov, copy);
                                created_node = true;
                                copy
                            };
                            let dst = if j + 1 < path_len {
                                if let Some(&existing) = copied_nodes.get(&pedge.dep) {
                                    existing
                                } else {
                                    let copy = graph.alloc_empty_copy(pedge.dep);
                                    copied_nodes.insert(pedge.dep, copy);
                                    created_node = true;
                                    copy
                                }
                            } else {
                                dep
                            };
                            if dst == dep || created_node {
                                graph.add_edge(src, dst, pedge.reln);
                            }
                        }
                    } else {
                        graph.add_edge(conj_gov_copy, dep, "dep");
                    }
                }
            }
        }

        // Copy unfulfilled core arguments from each copied predicate to its empty-node copy.
        let snapshot_copied: Vec<(usize, usize)> = copied_nodes.into_iter().collect();
        for &(orig_node, copy_node) in &snapshot_copied {
            let orig_out = graph.outgoing(orig_node);
            for orig_edge in orig_out {
                if is_core_argument_reln(&orig_edge.reln)
                    && !graph.has_outgoing_reln(copy_node, &orig_edge.reln)
                {
                    graph.add_edge(copy_node, orig_edge.dep, orig_edge.reln);
                }
            }
        }

        // Correct clausal conj dependents attached to `orphan_gov`.
        for &(_, copy_node) in &snapshot_copied {
            let pred_out = graph.outgoing(copy_node);
            let orphan_out = graph.outgoing(orphan_gov);
            for arg2_edge in &pred_out {
                if arg2_edge.dep == orphan_gov {
                    continue;
                }
                if graph.word_id(arg2_edge.dep) > graph.word_id(orphan_gov) {
                    for conj_edge in &orphan_out {
                        if (conj_edge.reln == "conj" || conj_edge.reln.starts_with("conj:"))
                            && graph.word_id(conj_edge.dep) > graph.word_id(arg2_edge.dep)
                        {
                            graph.remove_exact_edge(orphan_gov, conj_edge.dep, &conj_edge.reln);
                            graph.add_edge(copy_node, conj_edge.dep, "conj");
                        }
                    }
                }
            }
        }

        // Reattach `cc` dependents from `orphan_gov` to `conj_gov_copy`.
        let orphan_out = graph.outgoing(orphan_gov);
        for edge in orphan_out {
            if edge.reln == "cc" {
                graph.remove_exact_edge(orphan_gov, edge.dep, &edge.reln);
                graph.add_edge(conj_gov_copy, edge.dep, edge.reln);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 3: Relative clauses (`addRef` + `collapseReferent`)
// -----------------------------------------------------------------------------

fn is_relative_pronoun(
    node: &EnhNode,
    rules: &EnhancerLanguageRules,
    matcher: Option<&StringMatcher>,
) -> bool {
    if let Some(m) = matcher {
        return m.is_match(&node.text);
    }
    if rules.use_prontype_rel_fallback()
        && let Some(pron_type) = node.feats_map.get("PronType")
    {
        return pron_type.split(',').any(|v| v == "Rel");
    }
    false
}

fn skip_relcl_grandchild_branch(reln: &str) -> bool {
    reln.contains("comp")
        || reln.contains("conj")
        || reln.contains("parataxis")
        || reln.contains("discourse")
        || reln.contains("advcl")
        || reln.contains("acl")
        || reln.contains("list")
        || reln.contains("orphan")
        || reln.contains("vocative")
        || reln.contains("dislocated")
        || reln.contains("appos")
}

fn apply_add_ref(
    graph: &mut EnhGraph,
    rules: &EnhancerLanguageRules,
    matcher: Option<&StringMatcher>,
) {
    if matcher.is_none() && !rules.use_prontype_rel_fallback() {
        return;
    }

    let snapshot = graph.clone();
    let skip_clauses = rules.collapse_rel_subtypes();
    let mut additions: Vec<(usize, usize)> = Vec::new();

    for edge in &snapshot.edges {
        if edge.reln != "acl:relcl" {
            continue;
        }
        let head = edge.gov;
        let modifier = edge.dep;

        let mut left_child: Option<usize> = None;
        for child_edge in snapshot.outgoing(modifier) {
            if is_relative_pronoun(&snapshot.nodes[child_edge.dep], rules, matcher)
                && left_child
                    .is_none_or(|prev| snapshot.word_id(child_edge.dep) < snapshot.word_id(prev))
            {
                left_child = Some(child_edge.dep);
            }
        }

        let mut left_grandchild: Option<usize> = None;
        for child_edge in snapshot.outgoing(modifier) {
            if skip_clauses && skip_relcl_grandchild_branch(&child_edge.reln) {
                continue;
            }
            for grand_edge in snapshot.outgoing(child_edge.dep) {
                if is_relative_pronoun(&snapshot.nodes[grand_edge.dep], rules, matcher)
                    && left_grandchild.is_none_or(|prev| {
                        snapshot.word_id(grand_edge.dep) < snapshot.word_id(prev)
                    })
                {
                    left_grandchild = Some(grand_edge.dep);
                }
            }
        }

        let chosen = match (left_child, left_grandchild) {
            (Some(c), Some(g)) => {
                if snapshot.word_id(g) < snapshot.word_id(c) {
                    Some(g)
                } else {
                    Some(c)
                }
            }
            (Some(c), None) => Some(c),
            (None, Some(g)) => Some(g),
            (None, None) => None,
        };

        if let Some(new_dep) = chosen {
            additions.push((head, new_dep));
        }
    }

    for (head, new_dep) in additions {
        if head != new_dep && !graph.contains_edge_pair(head, new_dep) {
            graph.add_edge(head, new_dep, "ref");
        }
    }
}

fn apply_collapse_referent(graph: &mut EnhGraph, rules: &EnhancerLanguageRules) {
    let refs: Vec<EnhEdge> = graph
        .edges
        .iter()
        .filter(|e| e.reln == "ref")
        .cloned()
        .collect();
    if refs.is_empty() {
        return;
    }

    let snapshot = graph.clone();
    for ref_edge in refs {
        let ant = ref_edge.gov;
        let dep = ref_edge.dep;

        for inc in snapshot.incoming(dep) {
            if inc.reln != "ref" && inc.gov != ant {
                graph.remove_exact_edge(inc.gov, inc.dep, &inc.reln);
                let collapsed_reln = if rules.collapse_rel_subtypes() {
                    match inc.reln.as_str() {
                        "obj" => "obl:relobj".to_string(),
                        "nsubj" => "nsubj:relsubj".to_string(),
                        "nsubj:pass" => "nsubj:pass:relsubj".to_string(),
                        _ => inc.reln.clone(),
                    }
                } else {
                    inc.reln.clone()
                };
                graph.add_edge(inc.gov, ant, collapsed_reln);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 4: Coordination propagation (`propagateConjuncts` / `treatCC`)
// -----------------------------------------------------------------------------

fn is_definitely_active_english_tag(xpos: Option<&str>) -> bool {
    match xpos {
        Some(tag) => tag == "VB" || tag == "VBZ" || tag == "VBP" || tag.starts_with("JJ"),
        None => false,
    }
}

fn matches_english_treat_cc_predicate(node: &EnhNode) -> bool {
    if let Some(tag) = node.xpos.as_deref() {
        tag.starts_with("VB") || tag.starts_with("JJ")
    } else {
        matches!(node.upos.as_deref(), Some("VERB" | "ADJ"))
    }
}

fn apply_propagate_conjuncts(graph: &mut EnhGraph, rules: &EnhancerLanguageRules) {
    let snapshot = graph.clone();

    let mut incoming_map: BTreeMap<usize, Vec<EnhEdge>> = BTreeMap::new();
    let mut subject_map: BTreeMap<usize, EnhEdge> = BTreeMap::new();
    let mut with_passive_aux: BTreeSet<usize> = BTreeSet::new();
    let mut expl_set: BTreeSet<usize> = BTreeSet::new();
    let mut rcmod_heads: BTreeSet<usize> = BTreeSet::new();
    let mut core_args: BTreeMap<&'static str, BTreeMap<usize, EnhEdge>> = BTreeMap::new();
    for key in ["xcomp", "ccomp", "obj", "iobj"] {
        core_args.insert(key, BTreeMap::new());
    }

    let mut sorted_edges = snapshot.edges.clone();
    sorted_edges.sort_by(|a, b| {
        snapshot
            .word_id(a.gov)
            .cmp(&snapshot.word_id(b.gov))
            .then_with(|| snapshot.word_id(a.dep).cmp(&snapshot.word_id(b.dep)))
            .then_with(|| a.reln.cmp(&b.reln))
    });

    for edge in &sorted_edges {
        incoming_map.entry(edge.dep).or_default().push(edge.clone());

        if edge.reln == "aux:pass" {
            with_passive_aux.insert(edge.gov);
        }
        if edge.reln.contains("subj") {
            subject_map.entry(edge.gov).or_insert_with(|| edge.clone());
        } else if edge.reln == "expl" {
            expl_set.insert(edge.gov);
        } else if edge.reln == "acl:relcl" {
            rcmod_heads.insert(edge.gov);
        } else if let Some(map) = core_args.get_mut(edge.reln.as_str()) {
            map.insert(edge.gov, edge.clone());
        }
    }

    for edge in &sorted_edges {
        if !(edge.reln == "conj" || edge.reln.starts_with("conj:")) {
            continue;
        }
        let gov = edge.gov;
        let dep = edge.dep;

        // 1. Propagate incoming governor relations from `gov` to `dep`.
        if let Some(gov_inc) = incoming_map.get(&gov) {
            for inc in gov_inc {
                let new_gov = inc.gov;
                if new_gov == dep {
                    continue;
                }
                let r = inc.reln.as_str();
                let allowed = if rules.treat_cc_verb_adj_only() {
                    r != "root" && r != "case"
                } else {
                    !matches!(
                        r,
                        "root"
                            | "dislocated"
                            | "vocative"
                            | "discourse"
                            | "parataxis"
                            | "list"
                            | "orphan"
                            | "conj"
                    ) && !r.starts_with("conj:")
                };
                if !allowed {
                    continue;
                }
                if rcmod_heads.contains(&gov) && rcmod_heads.contains(&dep) {
                    if r != "obj" && r != "nsubj" {
                        graph.add_edge(new_gov, dep, inc.reln.clone());
                    }
                } else {
                    graph.add_edge(new_gov, dep, inc.reln.clone());
                }
            }
        }

        // 2. Propagate subjects from `gov` to `dep`.
        if let Some(subj_edge) = subject_map.get(&gov)
            && !subject_map.contains_key(&dep)
        {
            let can_propagate = if rules.treat_cc_verb_adj_only() {
                matches_english_treat_cc_predicate(&snapshot.nodes[dep])
            } else {
                !expl_set.contains(&dep)
            };
            if can_propagate {
                let mut rel = subj_edge.reln.clone();
                if rules.treat_cc_verb_adj_only() {
                    let dep_xpos = snapshot.nodes[dep].xpos.as_deref();
                    if rel == "nsubj:pass" && is_definitely_active_english_tag(dep_xpos) {
                        rel = "nsubj".to_string();
                    } else if rel == "csubj:pass" && is_definitely_active_english_tag(dep_xpos) {
                        rel = "csubj".to_string();
                    } else if rel == "nsubj" && with_passive_aux.contains(&dep) {
                        rel = "nsubj:pass".to_string();
                    } else if rel == "csubj" && with_passive_aux.contains(&dep) {
                        rel = "csubj:pass".to_string();
                    }
                } else if rel == "nsubj" && with_passive_aux.contains(&dep) {
                    rel = "nsubj:pass".to_string();
                } else if rel == "csubj" && with_passive_aux.contains(&dep) {
                    rel = "csubj:pass".to_string();
                }
                graph.add_edge(dep, subj_edge.dep, rel);
            }
        }

        // 3. Universal UD v2: propagate right-peripheral shared core arguments (`obj`, `iobj`, `xcomp`, `ccomp`).
        if !rules.treat_cc_verb_adj_only() {
            for arg_map in core_args.values() {
                if let Some(arg_edge) = arg_map.get(&gov)
                    && !arg_map.contains_key(&dep)
                    && snapshot.word_id(dep) < snapshot.word_id(arg_edge.dep)
                {
                    graph.add_edge(dep, arg_edge.dep, arg_edge.reln.clone());
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 5a: Control / raising `xcomp` subject sharing (`addExtraNSubj`)
// -----------------------------------------------------------------------------

fn apply_add_extra_nsubj(graph: &mut EnhGraph, rules: &EnhancerLanguageRules) {
    let snapshot = graph.clone();

    for xcomp in &snapshot.edges {
        if xcomp.reln != "xcomp" {
            continue;
        }
        let head = xcomp.gov;
        let modifier = xcomp.dep;

        let has_subject_daughter = snapshot.has_outgoing_prefix(modifier, "nsubj");
        if has_subject_daughter {
            continue;
        }

        if rules.xcomp_require_aux_or_mark() {
            let has_aux = snapshot.has_outgoing_reln(modifier, "aux")
                || snapshot.has_outgoing_reln(modifier, "mark");
            let is_to = snapshot.nodes[modifier].text.eq_ignore_ascii_case("to");
            if (is_to && has_aux) || (!is_to && !has_aux) {
                continue;
            }
        } else if snapshot.nodes[modifier]
            .upos
            .as_deref()
            .is_some_and(|u| u.eq_ignore_ascii_case("PART"))
        {
            continue;
        }

        let mut objects: Vec<usize> = Vec::new();
        let mut subjects: Vec<usize> = Vec::new();
        for edge in snapshot.outgoing(head) {
            if edge.reln == "obj" {
                objects.push(edge.dep);
            } else if edge.reln.starts_with("nsubj") {
                subjects.push(edge.dep);
            }
        }

        let targets = if !objects.is_empty() {
            objects
        } else {
            subjects
        };
        for target in targets {
            if modifier != target && !graph.contains_edge_pair(modifier, target) {
                graph.add_edge(modifier, target, "nsubj:xsubj");
            }
        }
    }
}

fn apply_correct_subj_pass(graph: &mut EnhGraph) {
    let snapshot = graph.clone();
    for edge in &snapshot.edges {
        if !snapshot.has_outgoing_reln(edge.gov, "aux:pass") {
            continue;
        }
        let replacement = match edge.reln.as_str() {
            "nsubj" => Some("nsubj:pass"),
            "csubj" => Some("csubj:pass"),
            "nsubj:xsubj" => Some("nsubj:pass:xsubj"),
            "csubj:xsubj" => Some("csubj:pass:xsubj"),
            _ => None,
        };
        if let Some(new_reln) = replacement {
            graph.update_edge_reln(edge.gov, edge.dep, &edge.reln, new_reln.to_string());
        }
    }
}

// -----------------------------------------------------------------------------
// Stage 5b: Lexicalization (`case`, `mark`, `cc`, passive `obl:agent`)
// -----------------------------------------------------------------------------

fn lexical_token(node: &EnhNode, use_lemma: bool) -> &str {
    if use_lemma {
        node.lemma.as_deref().unwrap_or(node.text.as_str())
    } else {
        node.text.as_str()
    }
}

fn apply_case_marker_information(graph: &mut EnhGraph, rules: &EnhancerLanguageRules) {
    if graph.roots.is_empty() {
        return;
    }

    // 1. Passive `obl` + `case(by)` -> `obl:agent` (when enabled, e.g., `"en"` profile).
    if rules.passive_by_agent() {
        let snapshot = graph.clone();
        for edge in &snapshot.edges {
            if edge.reln != "obl" {
                continue;
            }
            if !snapshot.has_outgoing_reln(edge.gov, "aux:pass") {
                continue;
            }
            let has_by_case = snapshot
                .outgoing(edge.dep)
                .iter()
                .any(|c| c.reln == "case" && snapshot.nodes[c.dep].text.eq_ignore_ascii_case("by"));
            if has_by_case {
                graph.update_edge_reln(edge.gov, edge.dep, &edge.reln, "obl:agent".to_string());
            }
        }
    }

    // 2. Lexicalize bare `nmod`/`obl` (`case`) and `acl`/`advcl` (`mark`|`case`) with `fixed` children.
    let snapshot = graph.clone();
    let mut marked: BTreeSet<(usize, usize, usize)> = BTreeSet::new();

    for edge in &snapshot.edges {
        let is_nom = edge.reln == "nmod" || edge.reln == "obl";
        let is_clausal = edge.reln == "acl" || edge.reln == "advcl";
        if !is_nom && !is_clausal {
            continue;
        }
        let gov = edge.gov;
        let modifier = edge.dep;

        let mut case_heads: Vec<usize> = snapshot
            .outgoing(modifier)
            .into_iter()
            .filter(|c| c.reln == "case" || (is_clausal && c.reln == "mark"))
            .map(|c| c.dep)
            .collect();
        case_heads.sort_by_key(|&i| snapshot.word_id(i));
        case_heads.dedup();

        for cm_head in case_heads {
            if !marked.insert((gov, modifier, cm_head)) {
                continue;
            }
            let mut markers = vec![cm_head];
            for fixed in snapshot.outgoing(cm_head) {
                if fixed.reln == "fixed" {
                    markers.push(fixed.dep);
                }
            }
            markers.sort_by_key(|&i| snapshot.word_id(i));
            markers.dedup();

            let tokens: Vec<&str> = markers
                .iter()
                .map(|&idx| lexical_token(&snapshot.nodes[idx], rules.lexicalize_use_lemma()))
                .collect();
            if let Some(lex) = normalize_lexical_parts(tokens) {
                let new_reln = format!("{}:{lex}", edge.reln);
                graph.update_edge_reln(gov, modifier, &edge.reln, new_reln);
            }
        }
    }
}

fn apply_case_marker_for_conjunctions(graph: &mut EnhGraph) {
    let snapshot = graph.clone();
    for edge in &snapshot.edges {
        if !matches!(edge.reln.as_str(), "nmod" | "obl" | "acl" | "advcl") {
            continue;
        }
        let prefix = format!("{}:", edge.reln);
        let conj_parents: Vec<usize> = snapshot
            .incoming(edge.dep)
            .into_iter()
            .filter(|e| e.reln == "conj" || e.reln.starts_with("conj:"))
            .map(|e| e.gov)
            .collect();

        'outer: for cp in conj_parents {
            for cp_inc in graph.incoming(cp) {
                if cp_inc.reln.starts_with(&prefix) {
                    graph.update_edge_reln(edge.gov, edge.dep, &edge.reln, cp_inc.reln);
                    break 'outer;
                }
            }
        }
    }
}

fn resolve_conj_lexical(
    graph: &EnhGraph,
    cc_idx: usize,
    rules: &EnhancerLanguageRules,
) -> Option<String> {
    if rules.english_multiword_cc() {
        let pos = graph.word_id(cc_idx).major();
        let curr = graph.nodes[cc_idx].text.to_lowercase();

        if curr == "not"
            && pos > 1
            && let Some(prev_idx) = graph.regular_node_by_major(pos - 1)
            && graph.nodes[prev_idx].text.eq_ignore_ascii_case("but")
        {
            return Some("negcc".to_string());
        }

        if let Some(next_idx) = graph.regular_node_by_major(pos + 1) {
            let next = graph.nodes[next_idx].text.to_lowercase();
            let collapsed = match (curr.as_str(), next.as_str()) {
                ("but", "rather") | ("if", "not") | ("instead", "of") | ("rather", "than") => {
                    Some("negcc")
                }
                ("but", "also") | ("as", "well") => Some("and"),
                ("not", "to") => {
                    if let Some(third_idx) = graph.regular_node_by_major(pos + 2)
                        && graph.nodes[third_idx].text.eq_ignore_ascii_case("mention")
                    {
                        Some("and")
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(rel) = collapsed {
                return Some(rel.to_string());
            }
        }
        return normalize_lexical_parts([curr.as_str()]);
    }

    let yield_nodes = graph.yield_indices(cc_idx);
    if yield_nodes.len() < 2 {
        let tok = lexical_token(&graph.nodes[cc_idx], rules.lexicalize_use_lemma());
        normalize_lexical_parts([tok])
    } else {
        let toks: Vec<&str> = yield_nodes
            .iter()
            .map(|&idx| lexical_token(&graph.nodes[idx], rules.lexicalize_use_lemma()))
            .collect();
        normalize_lexical_parts(toks)
    }
}

fn apply_conj_information(graph: &mut EnhGraph, rules: &EnhancerLanguageRules) {
    if graph.roots.is_empty() {
        return;
    }

    let snapshot = graph.clone();
    let mut gov_list: Vec<usize> = (0..snapshot.nodes.len()).collect();
    gov_list.sort_by_key(|&i| snapshot.word_id(i));

    for gov in gov_list {
        let mut conj_deps: Vec<usize> = snapshot
            .outgoing(gov)
            .into_iter()
            .filter(|e| e.reln == "conj")
            .map(|e| e.dep)
            .collect();
        if conj_deps.is_empty() {
            continue;
        }
        conj_deps.sort_by_key(|&i| snapshot.word_id(i));
        conj_deps.dedup();

        // Find all `cc` markers hanging off any `conj` dependent of `gov`.
        let mut cc_nodes: Vec<usize> = Vec::new();
        for &cdep in &conj_deps {
            for child in snapshot.outgoing(cdep) {
                if child.reln == "cc" {
                    cc_nodes.push(child.dep);
                }
            }
        }
        cc_nodes.sort_by_key(|&i| snapshot.word_id(i));
        cc_nodes.dedup();

        for cc_idx in cc_nodes {
            let Some(lex) = resolve_conj_lexical(&snapshot, cc_idx, rules) else {
                continue;
            };
            let new_reln = format!("conj:{lex}");
            for &cdep in &conj_deps {
                let current_reln = graph
                    .edges
                    .iter()
                    .find(|e| {
                        e.gov == gov
                            && e.dep == cdep
                            && (e.reln == "conj" || e.reln.starts_with("conj:"))
                    })
                    .map(|e| e.reln.clone());
                if let Some(curr) = current_reln
                    && (curr == "conj" || snapshot.word_id(cdep) > snapshot.word_id(cc_idx))
                {
                    graph.update_edge_reln(gov, cdep, &curr, new_reln.clone());
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Transactional layer-2 write-back (Word::set_deps + Sentence::empty_words_mut)
// -----------------------------------------------------------------------------

fn format_deps_for_node(graph: &EnhGraph, node_idx: usize) -> Option<String> {
    let mut entries: BTreeSet<((u32, u32), String)> = BTreeSet::new();

    if graph.roots.contains(&node_idx) {
        entries.insert(((0, 0), "root".to_string()));
    }
    for edge in &graph.edges {
        if edge.dep == node_idx {
            let head_id = graph.word_id(edge.gov);
            let head_key = match head_id {
                WordId::Single(m) => (m, 0),
                WordId::Empty { major, minor } => (major, minor),
            };
            entries.insert((head_key, edge.reln.clone()));
        }
    }

    if entries.is_empty() {
        return None;
    }

    let formatted: Vec<String> = entries
        .into_iter()
        .map(|((major, minor), reln)| {
            if minor == 0 {
                format!("{major}:{reln}")
            } else {
                format!("{major}.{minor}:{reln}")
            }
        })
        .collect();
    Some(formatted.join("|"))
}

fn materialize_sentence(
    original: &Sentence,
    graph: &EnhGraph,
    options: &UdEnhancerOptions,
) -> Result<Sentence> {
    let mut candidate = original.clone();

    // Update DEPS on every regular word via frozen layer-2 Word::set_deps.
    for token in candidate.tokens_mut() {
        for word in token.words_mut() {
            let wid = word.id();
            if let Some(&node_idx) = graph.id_to_idx.get(&wid) {
                word.set_deps(format_deps_for_node(graph, node_idx));
            }
        }
    }

    // Rebuild empty_words list via frozen layer-2 Sentence::empty_words_mut.
    let mut existing_empty_by_id: BTreeMap<WordId, Word> = BTreeMap::new();
    if options.keep_existing_empty_nodes() {
        for ew in original.empty_words() {
            existing_empty_by_id.insert(ew.id(), ew.clone());
        }
    }

    let mut next_empty_words: Vec<Word> = Vec::new();
    let mut empty_indices: Vec<usize> = graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.id.is_empty_node())
        .map(|(i, _)| i)
        .collect();
    empty_indices.sort_by_key(|&i| graph.word_id(i));

    for node_idx in empty_indices {
        let node = &graph.nodes[node_idx];
        let deps_str = format_deps_for_node(graph, node_idx);
        let mut ew = if let Some(existing) = existing_empty_by_id.remove(&node.id) {
            existing
        } else {
            // DD:DQ-193 — Copy FORM, LEMMA, UPOS, XPOS, FEATS onto newly created Empty Node with head=None, deprel=None.
            let mut created = Word::new(node.id, node.text.clone());
            created.set_lemma(node.lemma.clone());
            created.set_upos(node.upos.clone());
            created.set_xpos(node.xpos.clone());
            created.set_feats(node.feats_raw.clone());
            created.set_head(None);
            created.set_deprel(None);
            created
        };
        ew.set_head(None);
        ew.set_deprel(None);
        ew.set_deps(deps_str);
        next_empty_words.push(ew);
    }

    let empty_slot = candidate.empty_words_mut();
    empty_slot.clear();
    empty_slot.extend(next_empty_words);

    Ok(candidate)
}
