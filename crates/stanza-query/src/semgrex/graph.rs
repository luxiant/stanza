//! Dependency graph adapter (`DependencyGraph`, `GraphViewMode`) bridging layer-2 [`Sentence`].
//!
//! Represents both Basic UD trees and Enhanced UD directed multi-graphs (including
//! multi-roots, cycles, and Enhanced UD empty nodes) over canonical 2-layer [`WordId`]
//! indices while providing internal mutation primitives for Ssurgeon rewriting.

// DD:DQ-177 — Builds DependencyGraph and GraphViewMode (Basic, Enhanced, Auto) over canonical WordId indices with cycle and empty-node support.
// DD:DQ-181 — Provides transactional Sentence write-back with 1-indexed ID renumbering, MWT MISC preservation, and empty_words integrity.
// DD:DQ-185 — Defaults GraphViewMode to Auto, raises E502 on missing enhanced graphs, and supports add_missing_text MWT write-back.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use stanza_resf_doc::doc::{CorefAttachment, misc_get, misc_remove, misc_set, space_after_to_misc};
use stanza_resf_doc::{Sentence, Token, TokenId, Word, WordId};
use stanza_resf_infra::{Result, StanzaError};

use crate::attr::{AttrKey, SentenceView, parse_feats_map};

/// Selects which dependency graph representation Semgrex and Ssurgeon target by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GraphViewMode {
    /// Use only the basic UD tree (`head` / `deprel` over regular words).
    Basic,
    /// Require and use the Enhanced UD dependency graph (`deps` + empty nodes); returns `E502`
    /// if the sentence has no enhanced dependencies.
    Enhanced,
    /// Automatically select Enhanced when the sentence has enhanced dependencies, or Basic
    /// otherwise (default).
    #[default]
    Auto,
}

/// Identifies a concrete dependency graph layer within a sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GraphLayer {
    /// Basic dependency tree over regular words.
    Basic,
    /// Enhanced UD dependency graph including extra edges and empty nodes.
    Enhanced,
}

/// A directed labeled dependency edge inside a [`DependencyGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct DependencyEdge {
    pub(crate) id: usize,
    pub(crate) source: usize,
    pub(crate) target: usize,
    pub(crate) reln: String,
    pub(crate) weight: f64,
    pub(crate) is_extra: bool,
    pub(crate) layer: GraphLayer,
}

impl DependencyEdge {
    /// Returns the dense node index of the governor (source).
    pub const fn source(&self) -> usize {
        self.source
    }

    /// Returns the dense node index of the dependent (target).
    pub const fn target(&self) -> usize {
        self.target
    }

    /// Returns the dependency relation label.
    pub fn reln(&self) -> &str {
        &self.reln
    }

    /// Returns the edge weight (defaults to `1.0`).
    pub const fn weight(&self) -> f64 {
        self.weight
    }

    /// Returns whether this edge is marked as an extra (non-tree) edge.
    pub const fn is_extra(&self) -> bool {
        self.is_extra
    }

    /// Returns the graph layer (`Basic` or `Enhanced`) this edge belongs to.
    pub const fn layer(&self) -> GraphLayer {
        self.layer
    }
}

/// Owned dependency graph node storing all layer-2 word and owning token attributes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphNode {
    pub(crate) id: WordId,
    pub(crate) text: String,
    pub(crate) lemma: Option<String>,
    pub(crate) upos: Option<String>,
    pub(crate) xpos: Option<String>,
    pub(crate) feats: BTreeMap<String, String>,
    pub(crate) ner: Option<String>,
    pub(crate) deprel: Option<String>,
    pub(crate) head: Option<u32>,
    pub(crate) misc: Option<String>,
    pub(crate) start_char: Option<usize>,
    pub(crate) end_char: Option<usize>,
    pub(crate) before: String,
    pub(crate) after: String,
    pub(crate) is_mwt: bool,
    pub(crate) is_first_mwt: bool,
    pub(crate) mwt_text: Option<String>,
    pub(crate) mwt_misc: Option<String>,
    pub(crate) manual_expansion: Option<bool>,
    pub(crate) line_number: Option<usize>,
    pub(crate) morphemes: Option<Vec<String>>,
    pub(crate) coref_chains: Vec<CorefAttachment>,
    pub(crate) multi_ner: Option<Vec<String>>,
    /// True once removed by an Ssurgeon edit (tombstone keeps dense indices stable during an edit).
    pub(crate) deleted: bool,
}

impl GraphNode {
    /// Returns the canonical CoNLL-U [`WordId`].
    pub const fn id(&self) -> WordId {
        self.id
    }

    /// Returns `true` if this node is an Enhanced UD empty node (`a.b`).
    pub const fn is_empty_node(&self) -> bool {
        self.id.is_empty_node()
    }

    /// Returns the surface text of this node.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the morphological features map in deterministic key order.
    pub const fn feats_map(&self) -> &BTreeMap<String, String> {
        &self.feats
    }

    /// Returns the CoNLL-U formatted `FEATS` string (`Key=Val|...`), or `None` if empty.
    pub fn feats_string(&self) -> Option<String> {
        if self.feats.is_empty() {
            None
        } else {
            let joined = self
                .feats
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("|");
            Some(joined)
        }
    }

    /// Looks up the value of `key` on this node following the strict `AttrKey` mapping rules.
    pub fn attr(&self, key: &AttrKey) -> Option<Cow<'_, str>> {
        match key {
            AttrKey::Word => Some(Cow::Borrowed(self.text.as_str())),
            AttrKey::Lemma => self.lemma.as_deref().map(Cow::Borrowed),
            AttrKey::Xpos => self.xpos.as_deref().map(Cow::Borrowed),
            AttrKey::Upos => self.upos.as_deref().map(Cow::Borrowed),
            AttrKey::Ner => self.ner.as_deref().map(Cow::Borrowed),
            AttrKey::Feats => self.feats_string().map(Cow::Owned),
            AttrKey::FeatKey(k) => self.feats.get(k).map(|v| Cow::Borrowed(v.as_str())),
            AttrKey::Deprel => self.deprel.as_deref().map(Cow::Borrowed),
            AttrKey::Head => self.head.map(|h| Cow::Owned(h.to_string())),
            AttrKey::Index => Some(Cow::Owned(self.id.major().to_string())),
            AttrKey::IsEmpty => Some(Cow::Borrowed(if self.is_empty_node() {
                "true"
            } else {
                "false"
            })),
            AttrKey::Misc => self.misc.as_deref().map(Cow::Borrowed),
            AttrKey::After => Some(Cow::Borrowed(self.after.as_str())),
            AttrKey::Before => Some(Cow::Borrowed(self.before.as_str())),
            AttrKey::MwtText => {
                if self.is_mwt {
                    self.mwt_text.as_deref().map(Cow::Borrowed)
                } else {
                    None
                }
            }
            AttrKey::IsMwt => Some(Cow::Borrowed(if self.is_mwt { "true" } else { "false" })),
            AttrKey::IsFirstMwt => Some(Cow::Borrowed(if self.is_first_mwt {
                "true"
            } else {
                "false"
            })),
            AttrKey::MwtMisc => {
                if self.is_mwt {
                    self.mwt_misc.as_deref().map(Cow::Borrowed)
                } else {
                    None
                }
            }
        }
    }

    /// Looks up an individual morphological feature value by key.
    pub fn feat(&self, key: &str) -> Option<&str> {
        self.feats.get(key).map(String::as_str)
    }
}

/// Directed labeled multi-graph built from a layer-2 [`Sentence`].
///
/// Stores both the Basic dependency tree and (when present) the Enhanced UD graph over a
/// shared canonical node list ordered by [`WordId`].
#[derive(Debug, Clone)]
pub struct DependencyGraph {
    nodes: Vec<GraphNode>,
    basic_roots: Vec<usize>,
    basic_edges: Vec<DependencyEdge>,
    has_enhanced: bool,
    enhanced_roots: Vec<usize>,
    enhanced_edges: Vec<DependencyEdge>,
    next_edge_id: usize,
}

impl DependencyGraph {
    /// Constructs a [`DependencyGraph`] from a borrowed layer-2 [`Sentence`].
    pub fn from_sentence(sentence: &Sentence) -> Self {
        let view = SentenceView::new(sentence);
        let all = view.all_words();
        let mut nodes = Vec::with_capacity(all.len());
        let mut id_to_idx = BTreeMap::new();

        for wv in all {
            let word = wv.word();
            let token = wv.token();
            let idx = nodes.len();
            id_to_idx.insert(word.id(), idx);

            let feats = parse_feats_map(word.feats())
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();

            let is_mwt = token.is_some_and(Token::is_mwt);
            let is_first_mwt = wv.attr(&AttrKey::IsFirstMwt).as_deref() == Some("true");
            let after = wv
                .attr(&AttrKey::After)
                .map(Cow::into_owned)
                .unwrap_or_default_empty();
            let before = token
                .map(|t| t.spaces_before().to_string())
                .unwrap_or_default_empty();

            nodes.push(GraphNode {
                id: word.id(),
                text: word.text().to_string(),
                lemma: word.lemma().map(ToOwned::to_owned),
                upos: word.upos().map(ToOwned::to_owned),
                xpos: word.xpos().map(ToOwned::to_owned),
                feats,
                ner: token.and_then(Token::ner).map(ToOwned::to_owned),
                deprel: word.deprel().map(ToOwned::to_owned),
                head: word.head(),
                misc: word.misc().map(ToOwned::to_owned),
                start_char: wv.start_char(),
                end_char: wv.end_char(),
                before,
                after,
                is_mwt,
                is_first_mwt,
                mwt_text: if is_mwt {
                    token.map(|t| t.text().to_string())
                } else {
                    None
                },
                mwt_misc: if is_mwt {
                    token.and_then(Token::misc).map(ToOwned::to_owned)
                } else {
                    None
                },
                manual_expansion: word.manual_expansion(),
                line_number: word.line_number(),
                morphemes: word.morphemes().map(ToOwned::to_owned),
                coref_chains: word.coref_chains().to_vec(),
                multi_ner: token.and_then(Token::multi_ner).map(ToOwned::to_owned),
                deleted: false,
            });
        }

        let mut graph = Self {
            nodes,
            basic_roots: Vec::new(),
            basic_edges: Vec::new(),
            has_enhanced: false,
            enhanced_roots: Vec::new(),
            enhanced_edges: Vec::new(),
            next_edge_id: 1,
        };

        // Populate Basic edges over regular words.
        for idx in 0..graph.nodes.len() {
            if graph.nodes[idx].is_empty_node() {
                continue;
            }
            let head = graph.nodes[idx].head;
            let deprel = graph.nodes[idx]
                .deprel
                .clone()
                .unwrap_or_else(|| "_".to_string());
            match head {
                Some(0) if !graph.basic_roots.contains(&idx) => {
                    graph.basic_roots.push(idx);
                }
                Some(0) => {}
                Some(h) => {
                    if let Some(&src_idx) = id_to_idx.get(&WordId::Single(h)) {
                        let edge_id = graph.alloc_edge_id();
                        graph.basic_edges.push(DependencyEdge {
                            id: edge_id,
                            source: src_idx,
                            target: idx,
                            reln: deprel,
                            weight: 1.0,
                            is_extra: false,
                            layer: GraphLayer::Basic,
                        });
                    }
                }
                None => {}
            }
        }

        // Populate Enhanced edges if any word carries a non-empty `deps` column.
        let mut any_enhanced = false;
        for wv in view.all_words() {
            let Some(deps_raw) = wv.word().deps() else {
                continue;
            };
            if deps_raw.is_empty() || deps_raw == "_" {
                continue;
            }
            let Some(&target_idx) = id_to_idx.get(&wv.id()) else {
                continue;
            };
            any_enhanced = true;
            for entry in deps_raw.split('|') {
                let Some((head_str, reln)) = entry.split_once(':') else {
                    continue;
                };
                if head_str == "0" {
                    if !graph.enhanced_roots.contains(&target_idx) {
                        graph.enhanced_roots.push(target_idx);
                    }
                } else if let Some(src_id) = parse_word_id(head_str)
                    && let Some(&src_idx) = id_to_idx.get(&src_id)
                {
                    let edge_id = graph.alloc_edge_id();
                    graph.enhanced_edges.push(DependencyEdge {
                        id: edge_id,
                        source: src_idx,
                        target: target_idx,
                        reln: reln.to_string(),
                        weight: 1.0,
                        is_extra: false,
                        layer: GraphLayer::Enhanced,
                    });
                }
            }
        }
        graph.has_enhanced = any_enhanced;

        graph
    }

    /// Returns `true` if this sentence carries Enhanced UD dependency edges.
    pub const fn has_enhanced(&self) -> bool {
        self.has_enhanced
    }

    /// Returns the number of live (non-deleted) nodes across all layers.
    pub fn len(&self) -> usize {
        self.nodes.iter().filter(|n| !n.deleted).count()
    }

    /// Returns `true` if there are no live nodes in the graph.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the node at dense index `idx`, if it exists and has not been deleted.
    pub fn node(&self, idx: usize) -> Option<&GraphNode> {
        self.nodes.get(idx).filter(|n| !n.deleted)
    }

    /// Returns the dense index for a live node matching `id`.
    pub fn index_of_id(&self, id: WordId) -> Option<usize> {
        self.nodes
            .iter()
            .enumerate()
            .find(|(_, n)| !n.deleted && n.id == id)
            .map(|(i, _)| i)
    }

    /// Returns all live node indices belonging to `layer` sorted in canonical [`WordId`] order.
    pub fn layer_node_indices(&self, layer: GraphLayer) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.deleted && (layer == GraphLayer::Enhanced || !n.is_empty_node()))
            .map(|(i, _)| i)
            .collect();
        indices.sort_by_key(|&i| self.nodes[i].id);
        indices
    }

    /// Returns all live node indices across the given set of layers in canonical [`WordId`] order.
    pub fn union_node_indices(&self, include_basic: bool, include_enhanced: bool) -> Vec<usize> {
        let mut set = BTreeSet::new();
        if include_basic {
            for idx in self.layer_node_indices(GraphLayer::Basic) {
                set.insert((self.nodes[idx].id, idx));
            }
        }
        if include_enhanced && self.has_enhanced {
            for idx in self.layer_node_indices(GraphLayer::Enhanced) {
                set.insert((self.nodes[idx].id, idx));
            }
        }
        set.into_iter().map(|(_, idx)| idx).collect()
    }

    /// Returns root node indices for `layer`.
    pub fn roots(&self, layer: GraphLayer) -> &[usize] {
        match layer {
            GraphLayer::Basic => &self.basic_roots,
            GraphLayer::Enhanced => &self.enhanced_roots,
        }
    }

    /// Returns `true` if `node_idx` is a root in `layer`.
    pub fn is_root(&self, layer: GraphLayer, node_idx: usize) -> bool {
        self.roots(layer).contains(&node_idx)
    }

    /// Returns all edges in `layer`.
    pub fn edges(&self, layer: GraphLayer) -> &[DependencyEdge] {
        match layer {
            GraphLayer::Basic => &self.basic_edges,
            GraphLayer::Enhanced => &self.enhanced_edges,
        }
    }

    /// Returns all outgoing edges (`source == node_idx`) in `layer`.
    pub fn outgoing_edges(&self, layer: GraphLayer, node_idx: usize) -> Vec<&DependencyEdge> {
        self.edges(layer)
            .iter()
            .filter(|e| e.source == node_idx)
            .collect()
    }

    /// Returns all incoming edges (`target == node_idx`) in `layer`.
    pub fn incoming_edges(&self, layer: GraphLayer, node_idx: usize) -> Vec<&DependencyEdge> {
        self.edges(layer)
            .iter()
            .filter(|e| e.target == node_idx)
            .collect()
    }

    /// Resolves which default [`GraphLayer`] to query under `mode`, returning `E502` if
    /// `Enhanced` is required on a sentence without enhanced dependencies.
    pub fn resolve_layer(&self, mode: GraphViewMode, engine: &str) -> Result<GraphLayer> {
        match mode {
            GraphViewMode::Basic => Ok(GraphLayer::Basic),
            GraphViewMode::Enhanced => {
                if self.has_enhanced {
                    Ok(GraphLayer::Enhanced)
                } else {
                    Err(StanzaError::query_exec(
                        engine,
                        "enhanced dependency graph was requested, but this sentence has no enhanced dependencies",
                    ))
                }
            }
            GraphViewMode::Auto => {
                if self.has_enhanced {
                    Ok(GraphLayer::Enhanced)
                } else {
                    Ok(GraphLayer::Basic)
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Internal mutable graph editing primitives for Ssurgeon (card 6)
    // -------------------------------------------------------------------------

    pub(crate) fn alloc_edge_id(&mut self) -> usize {
        let id = self.next_edge_id;
        self.next_edge_id += 1;
        id
    }

    pub(crate) fn node_mut(&mut self, idx: usize) -> Option<&mut GraphNode> {
        self.nodes.get_mut(idx).filter(|n| !n.deleted)
    }

    pub(crate) fn add_edge(
        &mut self,
        layer: GraphLayer,
        source: usize,
        target: usize,
        reln: String,
        weight: f64,
    ) -> Option<usize> {
        let edges = match layer {
            GraphLayer::Basic => &mut self.basic_edges,
            GraphLayer::Enhanced => &mut self.enhanced_edges,
        };
        if edges
            .iter()
            .any(|e| e.source == source && e.target == target && e.reln == reln)
        {
            return None;
        }
        let id = self.alloc_edge_id();
        let edges = match layer {
            GraphLayer::Basic => &mut self.basic_edges,
            GraphLayer::Enhanced => &mut self.enhanced_edges,
        };
        edges.push(DependencyEdge {
            id,
            source,
            target,
            reln: reln.clone(),
            weight,
            is_extra: false,
            layer,
        });
        if layer == GraphLayer::Basic {
            let src_major = self.nodes[source].id.major();
            if let Some(tgt) = self.nodes.get_mut(target) {
                tgt.head = Some(src_major);
                tgt.deprel = Some(reln.clone());
            }
            if self.has_enhanced
                && !self
                    .enhanced_edges
                    .iter()
                    .any(|e| e.source == source && e.target == target && e.reln == reln)
            {
                let enh_id = self.alloc_edge_id();
                self.enhanced_edges.push(DependencyEdge {
                    id: enh_id,
                    source,
                    target,
                    reln,
                    weight,
                    is_extra: false,
                    layer: GraphLayer::Enhanced,
                });
            }
        }
        Some(id)
    }

    pub(crate) fn remove_edge_by_id(&mut self, layer: GraphLayer, edge_id: usize) -> bool {
        let edges = match layer {
            GraphLayer::Basic => &mut self.basic_edges,
            GraphLayer::Enhanced => &mut self.enhanced_edges,
        };
        let removed_tuple = edges
            .iter()
            .find(|e| e.id == edge_id)
            .map(|e| (e.source, e.target, e.reln.clone()));
        let before = edges.len();
        edges.retain(|e| e.id != edge_id);
        let removed = edges.len() < before;
        if removed && layer == GraphLayer::Basic {
            if self.has_enhanced
                && let Some((src, tgt, reln)) = removed_tuple
            {
                self.enhanced_edges
                    .retain(|e| !(e.source == src && e.target == tgt && e.reln == reln));
            }
            self.sync_basic_heads();
        }
        removed
    }

    pub(crate) fn remove_matching_edges(
        &mut self,
        layer: GraphLayer,
        gov: Option<usize>,
        dep: Option<usize>,
        reln: Option<&str>,
    ) -> bool {
        let edges = match layer {
            GraphLayer::Basic => &mut self.basic_edges,
            GraphLayer::Enhanced => &mut self.enhanced_edges,
        };
        let mut removed_tuples: Vec<(usize, usize, String)> = Vec::new();
        let before = edges.len();
        edges.retain(|e| {
            let gov_ok = gov.is_none_or(|g| e.source == g);
            let dep_ok = dep.is_none_or(|d| e.target == d);
            let reln_ok = reln.is_none_or(|r| e.reln == r);
            if gov_ok && dep_ok && reln_ok {
                removed_tuples.push((e.source, e.target, e.reln.clone()));
                false
            } else {
                true
            }
        });
        let removed = edges.len() < before;
        if removed && layer == GraphLayer::Basic {
            if self.has_enhanced {
                for (src, tgt, r) in &removed_tuples {
                    self.enhanced_edges
                        .retain(|e| !(e.source == *src && e.target == *tgt && e.reln == *r));
                }
            }
            self.sync_basic_heads();
        }
        removed
    }

    pub(crate) fn relabel_edge(
        &mut self,
        layer: GraphLayer,
        edge_id: usize,
        new_reln: &str,
    ) -> bool {
        let edges = match layer {
            GraphLayer::Basic => &mut self.basic_edges,
            GraphLayer::Enhanced => &mut self.enhanced_edges,
        };
        let Some(edge) = edges.iter_mut().find(|e| e.id == edge_id) else {
            return false;
        };
        if edge.reln == new_reln {
            return false;
        }
        let old_src = edge.source;
        let old_tgt = edge.target;
        let old_reln = edge.reln.clone();
        edge.reln = new_reln.to_string();
        if layer == GraphLayer::Basic {
            if self.has_enhanced {
                for enh in &mut self.enhanced_edges {
                    if enh.source == old_src && enh.target == old_tgt && enh.reln == old_reln {
                        enh.reln = new_reln.to_string();
                    }
                }
            }
            self.sync_basic_heads();
        }
        true
    }

    pub(crate) fn reattach_edge(
        &mut self,
        layer: GraphLayer,
        edge_id: usize,
        new_gov: Option<usize>,
        new_dep: Option<usize>,
    ) -> bool {
        let edges = match layer {
            GraphLayer::Basic => &mut self.basic_edges,
            GraphLayer::Enhanced => &mut self.enhanced_edges,
        };
        let Some(pos) = edges.iter().position(|e| e.id == edge_id) else {
            return false;
        };
        let cur_gov = edges[pos].source;
        let cur_dep = edges[pos].target;
        let target_gov = new_gov.unwrap_or(cur_gov);
        let target_dep = new_dep.unwrap_or(cur_dep);
        if target_gov == cur_gov && target_dep == cur_dep {
            return false;
        }
        let reln = edges[pos].reln.clone();
        // Avoid duplicating an identical existing edge.
        if edges.iter().enumerate().any(|(i, e)| {
            i != pos && e.source == target_gov && e.target == target_dep && e.reln == reln
        }) {
            edges.remove(pos);
        } else {
            edges[pos].source = target_gov;
            edges[pos].target = target_dep;
        }
        if layer == GraphLayer::Basic {
            if self.has_enhanced {
                let mut dup_idx = None;
                for (i, enh) in self.enhanced_edges.iter_mut().enumerate() {
                    if enh.source == cur_gov && enh.target == cur_dep && enh.reln == reln {
                        enh.source = target_gov;
                        enh.target = target_dep;
                        dup_idx = Some(i);
                        break;
                    }
                }
                if let Some(updated_i) = dup_idx
                    && self.enhanced_edges.iter().enumerate().any(|(i, e)| {
                        i != updated_i
                            && e.source == target_gov
                            && e.target == target_dep
                            && e.reln == reln
                    })
                {
                    self.enhanced_edges.remove(updated_i);
                }
            }
            self.sync_basic_heads();
        }
        true
    }

    pub(crate) fn set_roots(&mut self, layer: GraphLayer, new_roots: Vec<usize>) -> bool {
        let roots = match layer {
            GraphLayer::Basic => &mut self.basic_roots,
            GraphLayer::Enhanced => &mut self.enhanced_roots,
        };
        if *roots == new_roots {
            return false;
        }
        *roots = new_roots;
        if layer == GraphLayer::Basic {
            self.sync_basic_heads();
        }
        true
    }

    pub(crate) fn add_node_raw(&mut self, node: GraphNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    pub(crate) fn remove_node(&mut self, idx: usize) -> bool {
        let Some(node) = self.nodes.get_mut(idx) else {
            return false;
        };
        if node.deleted {
            return false;
        }
        node.deleted = true;
        self.basic_edges
            .retain(|e| e.source != idx && e.target != idx);
        self.enhanced_edges
            .retain(|e| e.source != idx && e.target != idx);
        self.basic_roots.retain(|&r| r != idx);
        self.enhanced_roots.retain(|&r| r != idx);
        self.sync_basic_heads();
        true
    }

    pub(crate) fn max_regular_major(&self) -> u32 {
        self.nodes
            .iter()
            .filter(|n| !n.deleted && !n.is_empty_node())
            .map(|n| n.id.major())
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn min_regular_major(&self) -> u32 {
        self.nodes
            .iter()
            .filter(|n| !n.deleted && !n.is_empty_node())
            .map(|n| n.id.major())
            .min()
            .unwrap_or(1)
    }

    /// Shifts major IDs of all live regular nodes matching `predicate` by `delta`.
    pub(crate) fn shift_regular_ids<F>(&mut self, predicate: F, delta: i32)
    where
        F: Fn(u32) -> bool,
    {
        for node in &mut self.nodes {
            if node.deleted || node.is_empty_node() {
                continue;
            }
            let cur = node.id.major();
            if predicate(cur) {
                let shifted = i64::from(cur) + i64::from(delta);
                if let Ok(new_major) = u32::try_from(shifted)
                    && new_major >= 1
                {
                    node.id = WordId::Single(new_major);
                }
            }
        }
        self.sync_basic_heads();
    }

    /// Compacts all live regular node IDs into contiguous `1..=N` in ascending order,
    /// also updating any empty-node major anchor if it tracks a regular node.
    pub(crate) fn reindex_from_one(&mut self) -> bool {
        let mut live_regular: Vec<(WordId, usize)> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.deleted && !n.is_empty_node())
            .map(|(i, n)| (n.id, i))
            .collect();
        live_regular.sort_by_key(|&(id, _)| id);

        let mut major_map = BTreeMap::new();
        let mut changed = false;
        for (new_pos, (old_id, node_idx)) in live_regular.into_iter().enumerate() {
            let new_major = u32::try_from(new_pos + 1).unwrap_or(u32::MAX);
            major_map.insert(old_id.major(), new_major);
            if old_id.major() != new_major {
                self.nodes[node_idx].id = WordId::Single(new_major);
                changed = true;
            }
        }

        // Remap empty-node major indices if their host word moved.
        for node in &mut self.nodes {
            if !node.deleted
                && let WordId::Empty { major, minor } = node.id
                && major > 0
                && let Some(&mapped) = major_map.get(&major)
                && mapped != major
            {
                node.id = WordId::Empty {
                    major: mapped,
                    minor,
                };
                changed = true;
            }
        }

        self.sync_basic_heads();
        changed
    }

    /// Recomputes `head` and `deprel` fields on regular nodes from `basic_roots` and `basic_edges`.
    pub(crate) fn sync_basic_heads(&mut self) {
        for node in &mut self.nodes {
            if !node.deleted && !node.is_empty_node() {
                node.head = None;
                node.deprel = None;
            }
        }
        for &r in &self.basic_roots {
            if let Some(node) = self.nodes.get_mut(r)
                && !node.deleted
                && !node.is_empty_node()
            {
                node.head = Some(0);
                node.deprel = Some("root".to_string());
            }
        }
        let updates: Vec<(usize, u32, String)> = self
            .basic_edges
            .iter()
            .filter(|e| !e.is_extra)
            .filter_map(|e| {
                let src = self.nodes.get(e.source)?;
                if src.deleted {
                    return None;
                }
                Some((e.target, src.id.major(), e.reln.clone()))
            })
            .collect();
        for (target, head_major, reln) in updates {
            if let Some(node) = self.nodes.get_mut(target)
                && !node.deleted
                && !node.is_empty_node()
            {
                node.head = Some(head_major);
                node.deprel = Some(reln);
            }
        }
    }

    /// Materializes this edited graph back into a validated layer-2 [`Sentence`] using only
    /// layer-2 public APIs, preserving comments and untouched empty words.
    pub(crate) fn to_sentence(
        &self,
        original: &Sentence,
        add_missing_text: bool,
    ) -> Result<Sentence> {
        let mut compacted = self.clone();
        compacted.reindex_from_one();

        let mut regular_indices: Vec<usize> = compacted
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.deleted && !n.is_empty_node())
            .map(|(i, _)| i)
            .collect();
        regular_indices.sort_by_key(|&i| compacted.nodes[i].id);

        // Precompute Enhanced `DEPS` strings when enhanced edges exist.
        let enhanced_deps_map = if compacted.has_enhanced {
            build_enhanced_deps_strings(&compacted)
        } else {
            BTreeMap::new()
        };

        // Build Words first, then group consecutive MWT spans into Tokens.
        let mut tokens: Vec<Token> = Vec::new();
        let mut cursor = 0usize;
        while cursor < regular_indices.len() {
            let first_idx = regular_indices[cursor];
            let first_node = &compacted.nodes[first_idx];

            if first_node.is_mwt && first_node.is_first_mwt {
                let mut end = cursor + 1;
                while end < regular_indices.len() {
                    let next_node = &compacted.nodes[regular_indices[end]];
                    if next_node.is_mwt && !next_node.is_first_mwt {
                        end += 1;
                    } else {
                        break;
                    }
                }
                if end - cursor >= 2 {
                    let start_id = compacted.nodes[regular_indices[cursor]].id.major();
                    let end_id = compacted.nodes[regular_indices[end - 1]].id.major();
                    let last_node = &compacted.nodes[regular_indices[end - 1]];
                    let mwt_text = first_node
                        .mwt_text
                        .clone()
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| {
                            regular_indices[cursor..end]
                                .iter()
                                .map(|&i| compacted.nodes[i].text.as_str())
                                .collect::<String>()
                        });

                    let mut sub_words = Vec::with_capacity(end - cursor);
                    for &node_idx in &regular_indices[cursor..end] {
                        let node = &compacted.nodes[node_idx];
                        let mut word = build_layer2_word(node, enhanced_deps_map.get(&node_idx));
                        // Strip space-related MISC keys from MWT constituent words.
                        let cleaned_misc = remove_space_misc(word.misc());
                        word.set_misc(cleaned_misc);
                        sub_words.push(word);
                    }

                    let mut tok = Token::new(
                        TokenId::Range {
                            start: start_id,
                            end: end_id,
                        },
                        mwt_text,
                        sub_words,
                    )?;
                    tok.set_ner(first_node.ner.clone());
                    tok.set_multi_ner(first_node.multi_ner.clone());
                    tok.set_spaces_before(first_node.before.clone());
                    tok.set_spaces_after(last_node.after.clone());

                    let space_misc = space_after_to_misc(&last_node.after);
                    let space_opt = if space_misc.is_empty() {
                        None
                    } else {
                        Some(space_misc.as_str())
                    };
                    let mwt_misc = merge_misc_with_space(
                        last_node
                            .mwt_misc
                            .as_deref()
                            .or(first_node.mwt_misc.as_deref()),
                        space_opt,
                    );
                    tok.set_misc(mwt_misc);
                    tokens.push(tok);
                    cursor = end;
                    continue;
                }
            }

            // Standard single-word token.
            let mut word = build_layer2_word(first_node, enhanced_deps_map.get(&first_idx));
            let space_misc = space_after_to_misc(&first_node.after);
            let space_opt = if space_misc.is_empty() {
                None
            } else {
                Some(space_misc.as_str())
            };
            let merged_misc = merge_misc_with_space(word.misc(), space_opt);
            word.set_misc(merged_misc.clone());

            let mut tok = Token::from_word(word)?;
            tok.set_ner(first_node.ner.clone());
            tok.set_multi_ner(first_node.multi_ner.clone());
            tok.set_spaces_before(first_node.before.clone());
            tok.set_spaces_after(first_node.after.clone());
            tok.set_misc(merged_misc);
            tokens.push(tok);
            cursor += 1;
        }

        // Preserve empty words (with remapped major IDs / deps if enhanced).
        let mut empty_words = Vec::new();
        let mut empty_indices: Vec<usize> = compacted
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.deleted && n.is_empty_node())
            .map(|(i, _)| i)
            .collect();
        empty_indices.sort_by_key(|&i| compacted.nodes[i].id);
        for node_idx in empty_indices {
            let node = &compacted.nodes[node_idx];
            empty_words.push(build_layer2_word(node, enhanced_deps_map.get(&node_idx)));
        }

        // Reassemble sentence surface text from token texts and spaces_after.
        let mut text_buf = String::new();
        for (i, tok) in tokens.iter().enumerate() {
            text_buf.push_str(tok.text());
            if i + 1 < tokens.len() {
                text_buf.push_str(tok.spaces_after());
            }
        }

        let mut sentence = Sentence::new(tokens);
        for ew in empty_words {
            sentence.push_empty_word(ew)?;
        }
        sentence.set_index(original.index());
        sentence.set_text(Some(text_buf.clone()));

        let mut found_text_comment = false;
        for comment in original.comments() {
            if is_text_comment(comment) {
                sentence.add_comment(&format!("# text = {text_buf}"))?;
                found_text_comment = true;
            } else {
                sentence.add_comment(comment)?;
            }
        }
        if !found_text_comment && add_missing_text {
            sentence.add_comment(&format!("# text = {text_buf}"))?;
        }
        if let Some(tree) = original.constituency()
            && sentence.constituency().is_none()
        {
            sentence.set_constituency(Some(tree.clone()));
        }

        Ok(sentence)
    }
}

fn build_layer2_word(node: &GraphNode, enhanced_deps: Option<&String>) -> Word {
    let mut word = Word::new(node.id, node.text.clone());
    word.set_lemma(node.lemma.clone());
    word.set_upos(node.upos.clone());
    word.set_xpos(node.xpos.clone());
    word.set_feats(node.feats_string());
    if !node.is_empty_node() {
        word.set_head(node.head);
        word.set_deprel(node.deprel.clone());
    }
    if let Some(deps) = enhanced_deps {
        word.set_deps(Some(deps.clone()));
    }
    word.set_misc(node.misc.clone());
    word.set_start_char(node.start_char);
    word.set_end_char(node.end_char);
    word.set_manual_expansion(node.manual_expansion);
    word.set_line_number(node.line_number);
    word.set_morphemes(node.morphemes.clone());
    word.set_coref_chains(node.coref_chains.clone());
    word
}

fn build_enhanced_deps_strings(graph: &DependencyGraph) -> BTreeMap<usize, String> {
    let mut per_node: BTreeMap<usize, Vec<(u32, u32, String)>> = BTreeMap::new();
    for &r in &graph.enhanced_roots {
        per_node
            .entry(r)
            .or_default()
            .push((0, 0, "0:root".to_string()));
    }
    for edge in &graph.enhanced_edges {
        if let Some(src) = graph.nodes.get(edge.source)
            && !src.deleted
        {
            let head_label = src.id.to_string();
            let sort_minor = match src.id {
                WordId::Single(_) => 0,
                WordId::Empty { minor, .. } => minor,
            };
            per_node.entry(edge.target).or_default().push((
                src.id.major(),
                sort_minor,
                format!("{head_label}:{}", edge.reln),
            ));
        }
    }

    let mut out = BTreeMap::new();
    for (node_idx, mut entries) in per_node {
        entries.sort();
        entries.dedup();
        let joined = entries
            .into_iter()
            .map(|(_, _, s)| s)
            .collect::<Vec<_>>()
            .join("|");
        if !joined.is_empty() {
            out.insert(node_idx, joined);
        }
    }
    out
}

fn is_text_comment(comment: &str) -> bool {
    comment.starts_with("# text ")
        || comment.starts_with("#text ")
        || comment.starts_with("# text=")
        || comment.starts_with("#text=")
}

fn remove_space_misc(misc: Option<&str>) -> Option<String> {
    let after1 = misc_remove(misc, "SpaceAfter");
    let after2 = misc_remove(after1.as_deref(), "SpacesAfter");
    misc_remove(after2.as_deref(), "SpacesBefore")
}

fn merge_misc_with_space(base_misc: Option<&str>, space_misc: Option<&str>) -> Option<String> {
    let cleaned = remove_space_misc(base_misc);
    let Some(space) = space_misc else {
        return cleaned;
    };
    if let Some(val) = misc_get(Some(space), "SpaceAfter") {
        return Some(misc_set(cleaned.as_deref(), "SpaceAfter", val));
    }
    if let Some(val) = misc_get(Some(space), "SpacesAfter") {
        return Some(misc_set(cleaned.as_deref(), "SpacesAfter", val));
    }
    cleaned
}

fn parse_word_id(raw: &str) -> Option<WordId> {
    if let Some((maj, min)) = raw.split_once('.') {
        let major = maj.parse::<u32>().ok()?;
        let minor = min.parse::<u32>().ok()?;
        if minor >= 1 {
            Some(WordId::Empty { major, minor })
        } else {
            None
        }
    } else {
        let major = raw.parse::<u32>().ok()?;
        if major >= 1 {
            Some(WordId::Single(major))
        } else {
            None
        }
    }
}

trait OptionStringExt {
    fn unwrap_or_default_empty(self) -> String;
}

impl OptionStringExt for Option<String> {
    fn unwrap_or_default_empty(self) -> String {
        let Some(s) = self else {
            return String::new();
        };
        s
    }
}
