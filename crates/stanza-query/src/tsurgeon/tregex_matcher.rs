//! Deterministic backtracking matcher, options, and strongly typed results for Tregex.

// DD:DQ-187 — Executes compiled TregexPattern atop preorder-indexed IndexedTree.
// DD:DQ-188 — Provides TregexOptions (max_steps E502 guard, dedup_by_match_node), TreeNodePath, TregexMatch, TregexPattern, and TregexMatcher.
// DD:DQ-197 — Evaluates CollinsHeadFinder head relations, ~name label links, and #n%var capture bindings with backtracking rollback.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use stanza_resf_doc::{Document, Sentence, Tree};
use stanza_resf_infra::{Result, StanzaError};

use super::tree_index::{IndexedTree, TreeNodeId, ptb_basic_category, tree_node_by_path};
use super::tregex_parser::{
    DescriptionNode, NodeMatcherSpec, PathCategoryPredicate, TregexExpr, TregexRelation,
    parse_tregex,
};

const TREGEX_ENGINE: &str = "tregex";

/// Default maximum number of backtracking candidate visits allowed per tree search.
pub const DEFAULT_MAX_TREGEX_STEPS: usize = 100_000;

/// Configuration options controlling [`TregexPattern`] and [`TregexMatcher`] execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TregexOptions {
    max_steps: usize,
    dedup_by_match_node: bool,
}

impl Default for TregexOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TregexOptions {
    /// Creates default Tregex execution options (`max_steps = 100_000`, `dedup_by_match_node = false`).
    pub const fn new() -> Self {
        Self {
            max_steps: DEFAULT_MAX_TREGEX_STEPS,
            dedup_by_match_node: false,
        }
    }

    /// Sets the maximum backtracking step budget before failing with [`StanzaError::QueryExec`] (`E502`).
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Controls whether matches are deduplicated to at most one match per distinct matched root
    /// node (equivalent to CoreNLP `TregexMatcher.findNextMatchingNode()`), or emitted exhaustively
    /// for every binding combination (default `false`, equivalent to `TregexMatcher.find()`).
    pub const fn with_dedup_by_match_node(mut self, dedup: bool) -> Self {
        self.dedup_by_match_node = dedup;
        self
    }

    /// Returns the configured maximum backtracking step budget.
    pub const fn max_steps(&self) -> usize {
        self.max_steps
    }

    /// Returns whether matches are deduplicated by matched root node.
    pub const fn dedup_by_match_node(&self) -> bool {
        self.dedup_by_match_node
    }
}

// DD:DQ-263 — Marks TreeNodePath #[non_exhaustive] for SemVer-safe Tregex output evolution.
/// Deterministic location and snapshot of a matched node inside a 2-layer [`Tree`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TreeNodePath {
    /// Child-index path from the tree root (`[]` for the root node).
    pub indices: Vec<usize>,
    /// 0-based preorder index of this node in the searched tree.
    pub preorder_index: usize,
    /// Label of the matched node.
    pub label: String,
    /// Single-line PTB S-expression representation of the subtree rooted at this node.
    pub ptb: String,
}

// DD:DQ-263 — Marks TregexMatch #[non_exhaustive] for SemVer-safe Tregex output evolution.
/// Single Tregex pattern match binding the root match node, named nodes, and captured regex variables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TregexMatch {
    /// Node matching the root of the Tregex pattern.
    pub matched_node: TreeNodePath,
    /// Named nodes captured via `=name` in deterministic key order.
    pub named_nodes: BTreeMap<String, TreeNodePath>,
    /// Variable strings captured via `#groupNum%varName` in deterministic key order.
    pub variables: BTreeMap<String, String>,
}

/// Internal raw match retaining preorder node ids for zero-overhead Tsurgeon execution.
#[derive(Debug, Clone)]
pub(crate) struct RawTregexMatch {
    pub matched_id: TreeNodeId,
    pub named_nodes: BTreeMap<String, TreeNodeId>,
    pub variables: BTreeMap<String, String>,
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline doctest to TregexPattern.
/// Compiled constituency-tree pattern matching labels, structural relations, and named nodes.
///
/// # Errors
///
/// Compilation returns [`StanzaError::QueryParse`] (`E501`) on syntax errors; execution returns
/// [`StanzaError::QueryExec`] (`E502`) when backtracking exceeds `max_steps`.
///
/// # Thread Safety
///
/// `TregexPattern` is immutable, `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Java CoreNLP `stanza.server.tregex` with a pure-Rust matcher operating directly on
/// layer-2 [`stanza_resf_doc::Tree`].
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::Tree;
/// use stanza_resf_query::TregexPattern;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let tree = Tree::from_ptb_str("(ROOT (S (NP (NNS Cats)) (VP (VBP sleep))))")?;
/// let pat = TregexPattern::compile("NP < NNS")?;
/// assert_eq!(pat.find_tree(&tree)?.len(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct TregexPattern {
    source: String,
    ast: TregexExpr,
    known_vars: BTreeSet<String>,
    options: TregexOptions,
}

impl TregexPattern {
    /// Compiles a Tregex pattern string with default [`TregexOptions`].
    pub fn compile(pattern: &str) -> Result<Self> {
        Self::compile_with_options(pattern, TregexOptions::default())
    }

    /// Compiles a Tregex pattern string with explicit [`TregexOptions`].
    pub fn compile_with_options(pattern: &str, options: TregexOptions) -> Result<Self> {
        let (ast, known_vars) = parse_tregex(pattern)?;
        Ok(Self {
            source: pattern.to_string(),
            ast,
            known_vars,
            options,
        })
    }

    /// Returns the original Tregex pattern string.
    pub fn pattern(&self) -> &str {
        &self.source
    }

    /// Returns the configured [`TregexOptions`].
    pub fn options(&self) -> &TregexOptions {
        &self.options
    }

    /// Returns the declared named-node variable identifiers in this pattern.
    pub fn declared_node_names(&self) -> &BTreeSet<String> {
        &self.known_vars
    }

    /// Searches `tree` and returns all matches in deterministic preorder.
    pub fn find_tree(&self, tree: &Tree) -> Result<Vec<TregexMatch>> {
        let indexed = IndexedTree::from_tree(tree);
        let raw = self.find_raw(&indexed, self.options.max_steps, false)?;
        Ok(raw
            .into_iter()
            .map(|rm| materialize_match(tree, &indexed, rm))
            .collect())
    }

    /// Searches the constituency parse tree attached to `sentence`, if present.
    ///
    /// Returns an empty vector when `sentence.constituency()` is `None`.
    pub fn find_sentence(&self, sentence: &Sentence) -> Result<Vec<TregexMatch>> {
        match sentence.constituency() {
            Some(tree) => self.find_tree(tree),
            None => Ok(Vec::new()),
        }
    }

    /// Searches every sentence in `doc`, returning one match list per sentence.
    pub fn find_doc(&self, doc: &Document) -> Result<Vec<Vec<TregexMatch>>> {
        let mut out = Vec::with_capacity(doc.sentences().len());
        for sent in doc.sentences() {
            out.push(self.find_sentence(sent)?);
        }
        Ok(out)
    }

    /// Finds only the first match on `indexed` (used internally by Tsurgeon's convergence loop).
    pub(crate) fn find_first_raw(
        &self,
        indexed: &IndexedTree,
        max_steps: usize,
    ) -> Result<Option<RawTregexMatch>> {
        let mut results = self.find_raw(indexed, max_steps, true)?;
        Ok(results.pop())
    }

    fn find_raw(
        &self,
        indexed: &IndexedTree,
        max_steps: usize,
        stop_after_first: bool,
    ) -> Result<Vec<RawTregexMatch>> {
        let mut ctx = MatchContext {
            tree: indexed,
            max_steps,
            steps: 0,
            stop_after_first,
            dedup_by_match_node: self.options.dedup_by_match_node,
            named_nodes: BTreeMap::new(),
            variables: BTreeMap::new(),
            results: Vec::new(),
        };

        for candidate_id in 0..indexed.len() {
            let before_count = ctx.results.len();
            ctx.named_nodes.clear();
            ctx.variables.clear();
            ctx.eval_expr(&self.ast, candidate_id, candidate_id, true)?;
            if stop_after_first && ctx.results.len() > before_count {
                break;
            }
        }

        Ok(ctx.results)
    }
}

/// Multi-pattern Tregex batch matcher (`Send + Sync`).
#[derive(Debug, Clone)]
pub struct TregexMatcher {
    patterns: Vec<TregexPattern>,
    options: TregexOptions,
}

impl TregexMatcher {
    /// Compiles a sequence of Tregex patterns using default [`TregexOptions`].
    pub fn compile_all<I, S>(patterns: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::compile_all_with_options(patterns, TregexOptions::default())
    }

    /// Compiles a sequence of Tregex patterns using explicit [`TregexOptions`].
    pub fn compile_all_with_options<I, S>(patterns: I, options: TregexOptions) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut compiled = Vec::new();
        for pat in patterns {
            compiled.push(TregexPattern::compile_with_options(
                pat.as_ref(),
                options.clone(),
            )?);
        }
        Ok(Self {
            patterns: compiled,
            options,
        })
    }

    /// Returns the compiled patterns held by this matcher.
    pub fn patterns(&self) -> &[TregexPattern] {
        &self.patterns
    }

    /// Returns the shared execution options.
    pub fn options(&self) -> &TregexOptions {
        &self.options
    }

    /// Runs every compiled pattern against `tree`.
    pub fn find_tree(&self, tree: &Tree) -> Result<Vec<Vec<TregexMatch>>> {
        let indexed = IndexedTree::from_tree(tree);
        let mut out = Vec::with_capacity(self.patterns.len());
        for pat in &self.patterns {
            let raw = pat.find_raw(&indexed, pat.options.max_steps, false)?;
            out.push(
                raw.into_iter()
                    .map(|rm| materialize_match(tree, &indexed, rm))
                    .collect(),
            );
        }
        Ok(out)
    }

    /// Runs every compiled pattern against `sentence`'s constituency tree (empty per pattern if none).
    pub fn find_sentence(&self, sentence: &Sentence) -> Result<Vec<Vec<TregexMatch>>> {
        match sentence.constituency() {
            Some(tree) => self.find_tree(tree),
            None => Ok(vec![Vec::new(); self.patterns.len()]),
        }
    }

    /// Runs every compiled pattern against every sentence in `doc`.
    pub fn find_doc(&self, doc: &Document) -> Result<Vec<Vec<Vec<TregexMatch>>>> {
        let mut out = Vec::with_capacity(doc.sentences().len());
        for sent in doc.sentences() {
            out.push(self.find_sentence(sent)?);
        }
        Ok(out)
    }
}

fn materialize_node(tree: &Tree, indexed: &IndexedTree, id: TreeNodeId) -> TreeNodePath {
    let indices = indexed.path_to(id);
    let ptb = tree_node_by_path(tree, &indices)
        .map(Tree::to_ptb_string)
        .unwrap_or_else(|| indexed.nodes[id].label.clone());
    TreeNodePath {
        indices,
        preorder_index: id,
        label: indexed.nodes[id].label.clone(),
        ptb,
    }
}

fn materialize_match(tree: &Tree, indexed: &IndexedTree, raw: RawTregexMatch) -> TregexMatch {
    let matched_node = materialize_node(tree, indexed, raw.matched_id);
    let mut named_nodes = BTreeMap::new();
    for (k, id) in raw.named_nodes {
        named_nodes.insert(k, materialize_node(tree, indexed, id));
    }
    TregexMatch {
        matched_node,
        named_nodes,
        variables: raw.variables,
    }
}

struct MatchContext<'a> {
    tree: &'a IndexedTree,
    max_steps: usize,
    steps: usize,
    stop_after_first: bool,
    dedup_by_match_node: bool,
    named_nodes: BTreeMap<String, TreeNodeId>,
    variables: BTreeMap<String, String>,
    results: Vec<RawTregexMatch>,
}

impl<'a> MatchContext<'a> {
    fn bump_step(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > self.max_steps {
            return Err(StanzaError::query_exec(
                TREGEX_ENGINE,
                format!(
                    "Tregex backtracking exceeded max_steps limit ({})",
                    self.max_steps
                ),
            ));
        }
        Ok(())
    }

    fn should_stop_for_root(&self, root_id: TreeNodeId, start_results: usize) -> bool {
        if self.stop_after_first && self.results.len() > start_results {
            return true;
        }
        if self.dedup_by_match_node && self.results.last().is_some_and(|m| m.matched_id == root_id)
        {
            return true;
        }
        false
    }

    /// Evaluates `expr` anchored at `anchor` and pushes complete matches via continuation.
    fn eval_expr(
        &mut self,
        expr: &TregexExpr,
        anchor: TreeNodeId,
        root_id: TreeNodeId,
        emit_match: bool,
    ) -> Result<()> {
        let start_results = self.results.len();
        self.eval_with_cont(expr, anchor, &mut |ctx| {
            if emit_match {
                ctx.results.push(RawTregexMatch {
                    matched_id: root_id,
                    named_nodes: ctx.named_nodes.clone(),
                    variables: ctx.variables.clone(),
                });
            }
            Ok(ctx.should_stop_for_root(root_id, start_results))
        })?;
        Ok(())
    }

    /// Evaluates `expr` at `anchor`, calling `cont` on each valid assignment.
    /// Returns `Ok(true)` if the caller requested early termination.
    fn eval_with_cont(
        &mut self,
        expr: &TregexExpr,
        anchor: TreeNodeId,
        cont: &mut dyn FnMut(&mut Self) -> Result<bool>,
    ) -> Result<bool> {
        match expr {
            TregexExpr::Description(desc) => self.eval_description(desc, anchor, cont),
            TregexExpr::Conjunction(items) => self.eval_conjunction(items, anchor, cont),
            TregexExpr::Disjunction(branches) => {
                for branch in branches {
                    let stop = self.eval_with_cont(branch, anchor, cont)?;
                    if stop {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            TregexExpr::Negated(inner) => {
                let saved_nodes = self.named_nodes.clone();
                let saved_vars = self.variables.clone();
                let mut matched_any = false;
                self.eval_with_cont(inner, anchor, &mut |_| {
                    matched_any = true;
                    Ok(true)
                })?;
                self.named_nodes = saved_nodes;
                self.variables = saved_vars;
                if matched_any { Ok(false) } else { cont(self) }
            }
            TregexExpr::Optional(inner) => {
                // CoreNLP DescriptionMatcher/CoordinationMatcher: if the optional expression
                // succeeds once, commit that first match and do not backtrack into the absent branch;
                // if it fails completely, proceed without bindings.
                let mut matched_any = false;
                let mut cont_stopped = false;
                self.eval_with_cont(inner, anchor, &mut |ctx| {
                    matched_any = true;
                    cont_stopped = cont(ctx)?;
                    // CoreNLP sets `finished = true` after first optional match.
                    Ok(true)
                })?;
                if matched_any {
                    Ok(cont_stopped)
                } else {
                    cont(self)
                }
            }
        }
    }

    fn eval_conjunction(
        &mut self,
        items: &[TregexExpr],
        anchor: TreeNodeId,
        cont: &mut dyn FnMut(&mut Self) -> Result<bool>,
    ) -> Result<bool> {
        let Some((first, rest)) = items.split_first() else {
            return cont(self);
        };
        if rest.is_empty() {
            return self.eval_with_cont(first, anchor, cont);
        }
        self.eval_with_cont(first, anchor, &mut |ctx| {
            ctx.eval_conjunction(rest, anchor, cont)
        })
    }

    fn eval_description(
        &mut self,
        desc: &DescriptionNode,
        anchor: TreeNodeId,
        cont: &mut dyn FnMut(&mut Self) -> Result<bool>,
    ) -> Result<bool> {
        let candidates = relation_candidates(self.tree, anchor, &desc.relation);
        for cand_id in candidates {
            self.bump_step()?;
            let Some(captured_vars) = self.match_node_desc(desc, cand_id) else {
                continue;
            };

            let prev_node_binding = desc
                .name
                .as_ref()
                .map(|n| (n.clone(), self.named_nodes.insert(n.clone(), cand_id)));
            let mut prev_var_bindings = Vec::with_capacity(captured_vars.len());
            for (var_name, val) in captured_vars {
                let prev = self.variables.insert(var_name.clone(), val);
                prev_var_bindings.push((var_name, prev));
            }

            let stop = match &desc.child {
                Some(child_expr) => self.eval_with_cont(child_expr, cand_id, cont)?,
                None => cont(self)?,
            };

            // Roll back bindings on backtrack.
            for (var_name, prev) in prev_var_bindings.into_iter().rev() {
                match prev {
                    Some(v) => {
                        self.variables.insert(var_name, v);
                    }
                    None => {
                        self.variables.remove(&var_name);
                    }
                }
            }
            if let Some((node_name, prev)) = prev_node_binding {
                match prev {
                    Some(id) => {
                        self.named_nodes.insert(node_name, id);
                    }
                    None => {
                        self.named_nodes.remove(&node_name);
                    }
                }
            }

            if stop {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Checks whether `cand_id` satisfies `desc`, returning new `#n%var` captures to commit.
    fn match_node_desc(
        &self,
        desc: &DescriptionNode,
        cand_id: TreeNodeId,
    ) -> Option<Vec<(String, String)>> {
        let raw_label = self.tree.nodes[cand_id].label.as_str();
        let value = if desc.basic_cat {
            ptb_basic_category(raw_label)
        } else {
            raw_label
        };

        match &desc.matcher {
            NodeMatcherSpec::Backref(var) => {
                let matches = self.named_nodes.get(var).copied() == Some(cand_id);
                if matches != desc.negate_desc {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            NodeMatcherSpec::Link(linked) => {
                let other_id = *self.named_nodes.get(linked)?;
                let other_raw = self.tree.nodes[other_id].label.as_str();
                let other_val = if desc.basic_cat {
                    ptb_basic_category(other_raw)
                } else {
                    other_raw
                };
                let matches = other_val == value;
                if matches != desc.negate_desc {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            NodeMatcherSpec::Anything => {
                let found = true;
                let (ok, commits) = self.check_var_groups(desc, value, None, found);
                if ok != desc.negate_desc {
                    Some(if desc.negate_desc {
                        Vec::new()
                    } else {
                        commits
                    })
                } else {
                    None
                }
            }
            NodeMatcherSpec::RootNode => {
                let found = cand_id == 0;
                let (ok, commits) = self.check_var_groups(desc, value, None, found);
                if ok != desc.negate_desc {
                    Some(if desc.negate_desc {
                        Vec::new()
                    } else {
                        commits
                    })
                } else {
                    None
                }
            }
            NodeMatcherSpec::Label(sm) => {
                let caps = sm.captures(value);
                let found = caps.is_some();
                let (ok, commits) = self.check_var_groups(desc, value, caps.as_deref(), found);
                if ok != desc.negate_desc {
                    Some(if desc.negate_desc {
                        Vec::new()
                    } else {
                        commits
                    })
                } else {
                    None
                }
            }
        }
    }

    fn check_var_groups(
        &self,
        desc: &DescriptionNode,
        value: &str,
        captures: Option<&[Option<String>]>,
        mut found: bool,
    ) -> (bool, Vec<(String, String)>) {
        if !found || desc.var_groups.is_empty() {
            return (found, Vec::new());
        }
        let mut commits = Vec::with_capacity(desc.var_groups.len());
        for vg in &desc.var_groups {
            let captured = match captures {
                Some(groups) => match groups.get(vg.group_num).and_then(|g| g.as_deref()) {
                    Some(text) => text.to_string(),
                    None => {
                        found = false;
                        break;
                    }
                },
                None => value.to_string(),
            };
            if let Some(existing) = self.variables.get(&vg.var_name)
                && existing != &captured
            {
                found = false;
                break;
            }
            commits.push((vg.var_name.clone(), captured));
        }
        if !found {
            commits.clear();
        }
        (found, commits)
    }
}

fn path_matches(pred: &PathCategoryPredicate, label: &str) -> bool {
    let val = if pred.basic_cat {
        ptb_basic_category(label)
    } else {
        label
    };
    pred.matcher.is_match(val) != pred.negated
}

fn relation_candidates(
    tree: &IndexedTree,
    anchor: TreeNodeId,
    rel: &TregexRelation,
) -> Vec<TreeNodeId> {
    let node = &tree.nodes[anchor];
    match rel {
        TregexRelation::Root | TregexRelation::Equals => vec![anchor],
        TregexRelation::ParentOf => node.children.clone(),
        TregexRelation::ChildOf => node.parent.into_iter().collect(),
        TregexRelation::HasIthChild(i) => {
            let len = node.children.len();
            if *i > 0 {
                let idx = (*i as usize) - 1;
                node.children.get(idx).copied().into_iter().collect()
            } else {
                let back = (-*i) as usize;
                len.checked_sub(back)
                    .and_then(|idx| node.children.get(idx).copied())
                    .into_iter()
                    .collect()
            }
        }
        TregexRelation::IthChildOf(i) => {
            let Some(parent_id) = node.parent else {
                return Vec::new();
            };
            let Some(cidx) = node.child_index else {
                return Vec::new();
            };
            let plen = tree.nodes[parent_id].children.len();
            let matches = if *i > 0 {
                cidx + 1 == (*i as usize)
            } else {
                let back = (-*i) as usize;
                back <= plen && cidx == plen - back
            };
            if matches { vec![parent_id] } else { Vec::new() }
        }
        TregexRelation::HasOnlyChild => {
            if node.children.len() == 1 {
                vec![node.children[0]]
            } else {
                Vec::new()
            }
        }
        TregexRelation::OnlyChildOf => {
            if let Some(parent_id) = node.parent
                && tree.nodes[parent_id].children.len() == 1
            {
                vec![parent_id]
            } else {
                Vec::new()
            }
        }
        TregexRelation::Dominates => ((anchor + 1)..node.subtree_end).collect(),
        TregexRelation::DominatesOrEquals => (anchor..node.subtree_end).collect(),
        TregexRelation::DominatedBy => {
            let mut out = Vec::new();
            let mut curr = node.parent;
            while let Some(p) = curr {
                out.push(p);
                curr = tree.nodes[p].parent;
            }
            out
        }
        TregexRelation::HasLeftmostDescendant => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while let Some(&first) = tree.nodes[curr].children.first() {
                out.push(first);
                curr = first;
            }
            out
        }
        TregexRelation::HasRightmostDescendant => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while let Some(&last) = tree.nodes[curr].children.last() {
                out.push(last);
                curr = last;
            }
            out
        }
        TregexRelation::LeftmostDescendantOf => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while let (Some(p), Some(0)) = (tree.nodes[curr].parent, tree.nodes[curr].child_index) {
                out.push(p);
                curr = p;
            }
            out
        }
        TregexRelation::RightmostDescendantOf => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while let (Some(p), Some(cidx)) =
                (tree.nodes[curr].parent, tree.nodes[curr].child_index)
            {
                if cidx + 1 == tree.nodes[p].children.len() {
                    out.push(p);
                    curr = p;
                } else {
                    break;
                }
            }
            out
        }
        TregexRelation::UnaryDominates => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while tree.nodes[curr].children.len() == 1 {
                let next = tree.nodes[curr].children[0];
                out.push(next);
                curr = next;
            }
            out
        }
        TregexRelation::UnaryDominatedBy => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while let Some(p) = tree.nodes[curr].parent {
                if tree.nodes[p].children.len() == 1 {
                    out.push(p);
                    curr = p;
                } else {
                    break;
                }
            }
            out
        }
        TregexRelation::AncestorOfIthLeaf(i) => {
            let count = node.leaf_end.saturating_sub(node.leaf_start);
            if *i > 0 {
                let offset = (*i as usize) - 1;
                if offset < count {
                    vec![tree.leaves[node.leaf_start + offset]]
                } else {
                    Vec::new()
                }
            } else {
                let back = (-*i) as usize;
                if back <= count {
                    vec![tree.leaves[node.leaf_end - back]]
                } else {
                    Vec::new()
                }
            }
        }
        TregexRelation::Sister => {
            let Some(p) = node.parent else {
                return Vec::new();
            };
            tree.nodes[p]
                .children
                .iter()
                .copied()
                .filter(|&cid| cid != anchor)
                .collect()
        }
        TregexRelation::ImmediateLeftSisterOf => {
            let (Some(p), Some(cidx)) = (node.parent, node.child_index) else {
                return Vec::new();
            };
            tree.nodes[p]
                .children
                .get(cidx + 1)
                .copied()
                .into_iter()
                .collect()
        }
        TregexRelation::ImmediateRightSisterOf => {
            let (Some(p), Some(cidx)) = (node.parent, node.child_index) else {
                return Vec::new();
            };
            cidx.checked_sub(1)
                .and_then(|prev| tree.nodes[p].children.get(prev).copied())
                .into_iter()
                .collect()
        }
        TregexRelation::LeftSisterOf => {
            let (Some(p), Some(cidx)) = (node.parent, node.child_index) else {
                return Vec::new();
            };
            let sibs = &tree.nodes[p].children;
            if cidx + 1 < sibs.len() {
                sibs[(cidx + 1)..].to_vec()
            } else {
                Vec::new()
            }
        }
        TregexRelation::RightSisterOf => {
            let (Some(p), Some(cidx)) = (node.parent, node.child_index) else {
                return Vec::new();
            };
            tree.nodes[p].children[..cidx]
                .iter()
                .rev()
                .copied()
                .collect()
        }
        TregexRelation::ImmediatelyPrecedes => {
            let target_start = node.leaf_end;
            if target_start >= tree.leaves.len() {
                return Vec::new();
            }
            tree.nodes
                .iter()
                .filter(|n| n.leaf_start == target_start && n.leaf_start < n.leaf_end)
                .map(|n| n.id)
                .collect()
        }
        TregexRelation::Precedes => {
            let min_start = node.leaf_end;
            if min_start >= tree.leaves.len() {
                return Vec::new();
            }
            tree.nodes
                .iter()
                .filter(|n| n.leaf_start >= min_start && n.leaf_start < n.leaf_end)
                .map(|n| n.id)
                .collect()
        }
        TregexRelation::ImmediatelyFollows => {
            let target_end = node.leaf_start;
            if target_end == 0 {
                return Vec::new();
            }
            tree.nodes
                .iter()
                .filter(|n| n.leaf_end == target_end && n.leaf_start < n.leaf_end)
                .map(|n| n.id)
                .collect()
        }
        TregexRelation::Follows => {
            let max_end = node.leaf_start;
            if max_end == 0 {
                return Vec::new();
            }
            tree.nodes
                .iter()
                .filter(|n| n.leaf_end <= max_end && n.leaf_start < n.leaf_end)
                .map(|n| n.id)
                .collect()
        }
        TregexRelation::ImmediatelyHeadedBy => node.head_daughter.into_iter().collect(),
        TregexRelation::ImmediatelyHeads => {
            if let Some(p) = node.parent
                && tree.nodes[p].head_daughter == Some(anchor)
            {
                vec![p]
            } else {
                Vec::new()
            }
        }
        TregexRelation::HeadedBy => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while let Some(h) = tree.nodes[curr].head_daughter {
                out.push(h);
                curr = h;
            }
            out
        }
        TregexRelation::Heads => {
            let mut out = Vec::new();
            let mut curr = anchor;
            while let Some(p) = tree.nodes[curr].parent {
                if tree.nodes[p].head_daughter == Some(curr) {
                    out.push(p);
                    curr = p;
                } else {
                    break;
                }
            }
            out
        }
        TregexRelation::PatternSplitter => (0..tree.len()).collect(),
        TregexRelation::UnbrokenCategoryDominates(pred) => {
            let mut out = Vec::new();
            let mut stack: Vec<TreeNodeId> = node.children.iter().rev().copied().collect();
            while let Some(curr) = stack.pop() {
                out.push(curr);
                if path_matches(pred, &tree.nodes[curr].label) {
                    for &child in tree.nodes[curr].children.iter().rev() {
                        stack.push(child);
                    }
                }
            }
            out
        }
        TregexRelation::UnbrokenCategoryDominatedBy(pred) => {
            let mut out = Vec::new();
            let mut curr = node.parent;
            while let Some(p) = curr {
                out.push(p);
                if path_matches(pred, &tree.nodes[p].label) {
                    curr = tree.nodes[p].parent;
                } else {
                    break;
                }
            }
            out
        }
        TregexRelation::UnbrokenCategoryPrecedes(pred) => {
            let mut seen = BTreeSet::new();
            let mut stack = Vec::new();
            collect_unbroken_precedes(tree, anchor, pred, &mut seen, &mut stack);
            stack.reverse();
            stack
        }
        TregexRelation::UnbrokenCategoryFollows(pred) => {
            let mut seen = BTreeSet::new();
            let mut stack = Vec::new();
            collect_unbroken_follows(tree, anchor, pred, &mut seen, &mut stack);
            stack.reverse();
            stack
        }
    }
}

fn collect_unbroken_precedes(
    tree: &IndexedTree,
    mut node_id: TreeNodeId,
    pred: &PathCategoryPredicate,
    seen: &mut BTreeSet<TreeNodeId>,
    stack: &mut Vec<TreeNodeId>,
) {
    if node_id == 0 {
        return;
    }
    let Some(mut parent_id) = tree.nodes[node_id].parent else {
        return;
    };
    let Some(mut idx) = tree.nodes[node_id].child_index else {
        return;
    };
    while idx + 1 == tree.nodes[parent_id].children.len() && parent_id != 0 {
        node_id = parent_id;
        let Some(gp) = tree.nodes[parent_id].parent else {
            return;
        };
        let Some(pidx) = tree.nodes[node_id].child_index else {
            return;
        };
        parent_id = gp;
        idx = pidx;
    }
    let mut following = tree.nodes[parent_id].children.get(idx + 1).copied();
    while let Some(f) = following {
        if seen.insert(f) {
            stack.push(f);
        }
        if path_matches(pred, &tree.nodes[f].label) {
            collect_unbroken_precedes(tree, f, pred, seen, stack);
        }
        following = tree.nodes[f].children.first().copied();
    }
}

fn collect_unbroken_follows(
    tree: &IndexedTree,
    mut node_id: TreeNodeId,
    pred: &PathCategoryPredicate,
    seen: &mut BTreeSet<TreeNodeId>,
    stack: &mut Vec<TreeNodeId>,
) {
    if node_id == 0 {
        return;
    }
    let Some(mut parent_id) = tree.nodes[node_id].parent else {
        return;
    };
    let Some(mut idx) = tree.nodes[node_id].child_index else {
        return;
    };
    while idx == 0 && parent_id != 0 {
        node_id = parent_id;
        let Some(gp) = tree.nodes[parent_id].parent else {
            return;
        };
        let Some(pidx) = tree.nodes[node_id].child_index else {
            return;
        };
        parent_id = gp;
        idx = pidx;
    }
    let mut preceding = idx
        .checked_sub(1)
        .and_then(|j| tree.nodes[parent_id].children.get(j).copied());
    while let Some(p) = preceding {
        if seen.insert(p) {
            stack.push(p);
        }
        if path_matches(pred, &tree.nodes[p].label) {
            collect_unbroken_follows(tree, p, pred, seen, stack);
        }
        preceding = tree.nodes[p].children.first().copied();
    }
}
