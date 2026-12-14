//! Iterative convergence Tsurgeon rewriting engine, transaction safety, and dual public API.

// DD:DQ-189 — Compiles immutable Send + Sync TsurgeonPattern and TsurgeonScript rule containers.
// DD:DQ-190 — Executes iterative convergence rewriting on a cloned tree with max_iterations E502 guard, transactional safety, and Sentence::set_constituency sync.
// DD:DQ-191 — Provides TsurgeonOptions, TsurgeonTreeReport, TsurgeonDocResult, compiled objects, and process_trees/process_doc convenience APIs.
// DD:DQ-197 — Fixes delete-root Java NPE to return Ok(None), enforces structural E502 guards transactionally, and increments tree-wide coindex indices.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::{Document, Sentence, Tree};
use stanza_resf_infra::{Result, StanzaError};

use super::tree_index::IndexedTree;
use super::tregex_matcher::{DEFAULT_MAX_TREGEX_STEPS, TregexOptions, TregexPattern};
use super::tsurgeon_parser::{
    AuxiliaryTreeSpec, InsertSource, RelabelPiece, RelabelSpec, ReplaceTarget, TreeLocation,
    TreeLocationKind, TsurgeonOperation, TsurgeonRuleSpec, parse_tsurgeon_operation,
    parse_tsurgeon_script,
};

const TSURGEON_ENGINE: &str = "tsurgeon";

/// Default maximum number of rewrite iterations per rule on a single tree.
pub const DEFAULT_MAX_TSURGEON_ITERATIONS: usize = 1_000;

/// Configuration options controlling [`TsurgeonPattern`] and [`TsurgeonScript`] execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TsurgeonOptions {
    max_iterations: usize,
    max_tregex_steps: usize,
}

impl Default for TsurgeonOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TsurgeonOptions {
    /// Creates default Tsurgeon execution options (`max_iterations = 1_000`, `max_tregex_steps = 100_000`).
    pub const fn new() -> Self {
        Self {
            max_iterations: DEFAULT_MAX_TSURGEON_ITERATIONS,
            max_tregex_steps: DEFAULT_MAX_TREGEX_STEPS,
        }
    }

    /// Sets the maximum number of match-and-edit iterations per rule before returning
    /// [`StanzaError::QueryExec`] (`E502`).
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the maximum Tregex backtracking step budget per match search.
    pub const fn with_max_tregex_steps(mut self, max_tregex_steps: usize) -> Self {
        self.max_tregex_steps = max_tregex_steps;
        self
    }

    /// Returns the configured maximum rewrite iteration budget per rule.
    pub const fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Returns the configured maximum Tregex backtracking step budget.
    pub const fn max_tregex_steps(&self) -> usize {
        self.max_tregex_steps
    }
}

// DD:DQ-263 — Marks TsurgeonTreeReport #[non_exhaustive] for SemVer-safe Tsurgeon report evolution.
/// Execution summary for a single constituency tree or sentence processed by Tsurgeon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TsurgeonTreeReport {
    /// 0-based index of the tree or sentence in the processed batch/document.
    pub tree_index: usize,
    /// Whether the tree was modified (including deletion to `None`).
    pub changed: bool,
    /// Whether the entire tree was deleted/pruned/excised to an empty result (`None`).
    pub removed: bool,
    /// Total number of match-and-rewrite iterations executed across all rules.
    pub iterations: usize,
    /// Total number of individual top-level operations executed.
    pub operations_applied: usize,
    /// Final single-line PTB representation of the tree, or `None` if removed or absent.
    pub resulting_ptb: Option<String>,
}

// DD:DQ-263 — Marks TsurgeonDocResult #[non_exhaustive] for SemVer-safe Tsurgeon report evolution.
/// Aggregated execution report for a [`Document`] processed by Tsurgeon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TsurgeonDocResult {
    /// Per-sentence execution reports in document order.
    pub sentence_reports: Vec<TsurgeonTreeReport>,
    /// Number of sentences containing a constituency tree that were evaluated.
    pub total_trees_processed: usize,
    /// Number of trees modified by at least one rule.
    pub total_trees_changed: usize,
    /// Number of trees removed completely (root deleted/pruned/excised).
    pub total_trees_removed: usize,
    /// Sum of match-and-rewrite iterations across all sentences.
    pub total_iterations: usize,
    /// Sum of individual operations applied across all sentences.
    pub total_operations_applied: usize,
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline doctest to TsurgeonPattern.
/// Compiled constituency-tree rewriting rule pairing a [`TregexPattern`] with sequential edits.
///
/// # Errors
///
/// Compilation returns [`StanzaError::QueryParse`] (`E501`) on invalid Tregex or operation
/// syntax; application returns [`StanzaError::QueryExec`] (`E502`) on iteration or step overflow.
///
/// # Thread Safety
///
/// `TsurgeonPattern` is immutable, `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Java CoreNLP `stanza.server.tsurgeon` with an offline pure-Rust tree rewriter.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::Tree;
/// use stanza_resf_query::TsurgeonPattern;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let tree = Tree::from_ptb_str("(ROOT (S (NP (NNS Cats)) (VP (VBP sleep))))")?;
/// let rule = TsurgeonPattern::compile("NNS=n", ["relabel n NN"])?;
/// let (rewritten, report) = rule.apply_tree(&tree)?;
/// assert_eq!(report.operations_applied, 1);
/// assert!(rewritten.as_ref().is_some_and(|t| t.to_ptb_string().contains("(NN Cats)")));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct TsurgeonPattern {
    tregex: TregexPattern,
    operations: Vec<TsurgeonOperation>,
    options: TsurgeonOptions,
}

impl TsurgeonPattern {
    /// Compiles a Tregex pattern and non-empty list of Tsurgeon operation strings using default options.
    pub fn compile<I, S>(tregex: &str, operations: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::compile_with_options(tregex, operations, TsurgeonOptions::default())
    }

    /// Compiles a Tregex pattern and non-empty list of Tsurgeon operation strings with explicit options.
    pub fn compile_with_options<I, S>(
        tregex: &str,
        operations: I,
        options: TsurgeonOptions,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let tregex_opts = TregexOptions::new().with_max_steps(options.max_tregex_steps);
        let compiled_tregex = TregexPattern::compile_with_options(tregex, tregex_opts)?;
        let mut parsed_ops = Vec::new();
        for op_str in operations {
            parsed_ops.push(parse_tsurgeon_operation(op_str.as_ref())?);
        }
        if parsed_ops.is_empty() {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(1),
                "Tsurgeon rule requires at least one edit operation",
            ));
        }
        Ok(Self {
            tregex: compiled_tregex,
            operations: parsed_ops,
            options,
        })
    }

    /// Compiles a [`TsurgeonRuleSpec`] using `options`.
    pub fn from_spec(spec: &TsurgeonRuleSpec, options: TsurgeonOptions) -> Result<Self> {
        Self::compile_with_options(&spec.tregex, &spec.operations, options)
    }

    /// Returns the compiled Tregex matching pattern.
    pub fn tregex(&self) -> &TregexPattern {
        &self.tregex
    }

    /// Returns the compiled sequence of Tsurgeon operations.
    pub fn operations(&self) -> &[TsurgeonOperation] {
        &self.operations
    }

    /// Returns the execution options attached to this rule.
    pub fn options(&self) -> &TsurgeonOptions {
        &self.options
    }

    /// Applies this rule iteratively to a cloned copy of `tree` until convergence.
    pub fn apply_tree(&self, tree: &Tree) -> Result<(Option<Tree>, TsurgeonTreeReport)> {
        apply_rules_to_tree(std::slice::from_ref(self), tree, 0, &self.options)
    }

    /// Applies this rule to every tree in `trees`.
    pub fn apply_trees(
        &self,
        trees: &[Tree],
    ) -> Result<(Vec<Option<Tree>>, Vec<TsurgeonTreeReport>)> {
        apply_rules_to_trees(std::slice::from_ref(self), trees, &self.options)
    }

    /// Applies this rule transactionally to `sentence`'s constituency tree, synchronizing `# constituency`.
    ///
    /// If an execution error (`E502`) occurs mid-rewrite, `sentence` remains completely unmodified.
    pub fn apply_sentence_in_place(&self, sentence: &mut Sentence) -> Result<TsurgeonTreeReport> {
        apply_rules_to_sentence(std::slice::from_ref(self), sentence, 0, &self.options)
    }

    /// Applies this rule transactionally across every sentence in `doc`.
    ///
    /// If any sentence fails with `E502`, no sentences in `doc` are modified.
    pub fn apply_doc(&self, doc: &mut Document) -> Result<TsurgeonDocResult> {
        apply_rules_to_doc(std::slice::from_ref(self), doc, &self.options)
    }
}

/// Immutable, thread-safe multi-rule Tsurgeon script applied in sequential rule order.
#[derive(Debug, Clone)]
pub struct TsurgeonScript {
    rules: Vec<TsurgeonPattern>,
    options: TsurgeonOptions,
}

impl TsurgeonScript {
    /// Parses and compiles a CoreNLP text script (blank-line separated rules with `%` comments).
    pub fn parse(script: &str) -> Result<Self> {
        Self::parse_with_options(script, TsurgeonOptions::default())
    }

    /// Parses and compiles a CoreNLP text script with explicit [`TsurgeonOptions`].
    pub fn parse_with_options(script: &str, options: TsurgeonOptions) -> Result<Self> {
        let specs = parse_tsurgeon_script(script)?;
        Self::compile_all_with_options(&specs, options)
    }

    /// Compiles a slice of [`TsurgeonRuleSpec`] entries with default options.
    pub fn compile_all(rules: &[TsurgeonRuleSpec]) -> Result<Self> {
        Self::compile_all_with_options(rules, TsurgeonOptions::default())
    }

    /// Compiles a slice of [`TsurgeonRuleSpec`] entries with explicit [`TsurgeonOptions`].
    pub fn compile_all_with_options(
        rules: &[TsurgeonRuleSpec],
        options: TsurgeonOptions,
    ) -> Result<Self> {
        if rules.is_empty() {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(1),
                "TsurgeonScript requires at least one rule",
            ));
        }
        let mut compiled = Vec::with_capacity(rules.len());
        for spec in rules {
            compiled.push(TsurgeonPattern::from_spec(spec, options.clone())?);
        }
        Ok(Self {
            rules: compiled,
            options,
        })
    }

    /// Returns the compiled rules in execution order.
    pub fn rules(&self) -> &[TsurgeonPattern] {
        &self.rules
    }

    /// Returns the shared execution options.
    pub fn options(&self) -> &TsurgeonOptions {
        &self.options
    }

    /// Applies all rules sequentially to a cloned copy of `tree`.
    pub fn apply_tree(&self, tree: &Tree) -> Result<(Option<Tree>, TsurgeonTreeReport)> {
        apply_rules_to_tree(&self.rules, tree, 0, &self.options)
    }

    /// Applies all rules sequentially to each tree in `trees`.
    pub fn apply_trees(
        &self,
        trees: &[Tree],
    ) -> Result<(Vec<Option<Tree>>, Vec<TsurgeonTreeReport>)> {
        apply_rules_to_trees(&self.rules, trees, &self.options)
    }

    /// Applies all rules transactionally to `sentence`'s constituency tree, synchronizing `# constituency`.
    pub fn apply_sentence_in_place(&self, sentence: &mut Sentence) -> Result<TsurgeonTreeReport> {
        apply_rules_to_sentence(&self.rules, sentence, 0, &self.options)
    }

    /// Applies all rules transactionally across every sentence in `doc`.
    pub fn apply_doc(&self, doc: &mut Document) -> Result<TsurgeonDocResult> {
        apply_rules_to_doc(&self.rules, doc, &self.options)
    }
}

/// Convenience function mirroring Python `stanza.server.tsurgeon.process_trees`.
pub fn process_trees(trees: &[Tree], rules: &[TsurgeonRuleSpec]) -> Result<Vec<Option<Tree>>> {
    let script = TsurgeonScript::compile_all(rules)?;
    let (out, _) = script.apply_trees(trees)?;
    Ok(out)
}

/// Convenience function applying `rules` to `trees` with explicit [`TsurgeonOptions`] and reports.
pub fn process_trees_with_options(
    trees: &[Tree],
    rules: &[TsurgeonRuleSpec],
    options: TsurgeonOptions,
) -> Result<(Vec<Option<Tree>>, Vec<TsurgeonTreeReport>)> {
    let script = TsurgeonScript::compile_all_with_options(rules, options)?;
    script.apply_trees(trees)
}

/// Convenience function applying `rules` transactionally across `doc` with default options.
pub fn process_doc(doc: &mut Document, rules: &[TsurgeonRuleSpec]) -> Result<TsurgeonDocResult> {
    process_doc_with_options(doc, rules, TsurgeonOptions::default())
}

/// Convenience function applying `rules` transactionally across `doc` with explicit [`TsurgeonOptions`].
pub fn process_doc_with_options(
    doc: &mut Document,
    rules: &[TsurgeonRuleSpec],
    options: TsurgeonOptions,
) -> Result<TsurgeonDocResult> {
    let script = TsurgeonScript::compile_all_with_options(rules, options)?;
    script.apply_doc(doc)
}

fn apply_rules_to_trees(
    rules: &[TsurgeonPattern],
    trees: &[Tree],
    options: &TsurgeonOptions,
) -> Result<(Vec<Option<Tree>>, Vec<TsurgeonTreeReport>)> {
    let mut out_trees = Vec::with_capacity(trees.len());
    let mut reports = Vec::with_capacity(trees.len());
    for (idx, tree) in trees.iter().enumerate() {
        let (res, report) = apply_rules_to_tree(rules, tree, idx, options)?;
        out_trees.push(res);
        reports.push(report);
    }
    Ok((out_trees, reports))
}

fn apply_rules_to_sentence(
    rules: &[TsurgeonPattern],
    sentence: &mut Sentence,
    sent_idx: usize,
    options: &TsurgeonOptions,
) -> Result<TsurgeonTreeReport> {
    let Some(orig_tree) = sentence.constituency() else {
        return Ok(TsurgeonTreeReport {
            tree_index: sent_idx,
            changed: false,
            removed: false,
            iterations: 0,
            operations_applied: 0,
            resulting_ptb: None,
        });
    };
    let (new_tree, report) = apply_rules_to_tree(rules, orig_tree, sent_idx, options)?;
    if report.changed {
        // DD:DQ-190 — Commits modified tree through Sentence::set_constituency to keep # constituency synchronized.
        sentence.set_constituency(new_tree);
    }
    Ok(report)
}

fn apply_rules_to_doc(
    rules: &[TsurgeonPattern],
    doc: &mut Document,
    options: &TsurgeonOptions,
) -> Result<TsurgeonDocResult> {
    // Stage all sentence rewrites before committing so an E502 on a later sentence
    // leaves the entire Document untouched.
    let mut staged: Vec<(usize, Option<Tree>, TsurgeonTreeReport)> =
        Vec::with_capacity(doc.sentences().len());
    let mut total_trees_processed = 0usize;
    let mut total_trees_changed = 0usize;
    let mut total_trees_removed = 0usize;
    let mut total_iterations = 0usize;
    let mut total_operations_applied = 0usize;

    for (idx, sent) in doc.sentences().iter().enumerate() {
        if let Some(orig_tree) = sent.constituency() {
            total_trees_processed += 1;
            let (new_tree, report) = apply_rules_to_tree(rules, orig_tree, idx, options)?;
            if report.changed {
                total_trees_changed += 1;
            }
            if report.removed {
                total_trees_removed += 1;
            }
            total_iterations += report.iterations;
            total_operations_applied += report.operations_applied;
            staged.push((idx, new_tree, report));
        } else {
            staged.push((
                idx,
                None,
                TsurgeonTreeReport {
                    tree_index: idx,
                    changed: false,
                    removed: false,
                    iterations: 0,
                    operations_applied: 0,
                    resulting_ptb: None,
                },
            ));
        }
    }

    let mut sentence_reports = Vec::with_capacity(staged.len());
    for (idx, new_tree, report) in staged {
        if report.changed {
            doc.sentences_mut()[idx].set_constituency(new_tree);
        }
        sentence_reports.push(report);
    }

    Ok(TsurgeonDocResult {
        sentence_reports,
        total_trees_processed,
        total_trees_changed,
        total_trees_removed,
        total_iterations,
        total_operations_applied,
    })
}

fn apply_rules_to_tree(
    rules: &[TsurgeonPattern],
    original: &Tree,
    tree_index: usize,
    options: &TsurgeonOptions,
) -> Result<(Option<Tree>, TsurgeonTreeReport)> {
    let mut working: Option<Tree> = Some(original.clone());
    let mut total_iterations = 0usize;
    let mut total_operations = 0usize;

    for rule in rules {
        let mut rule_iterations = 0usize;
        while let Some(current_tree) = working.as_ref() {
            let indexed = IndexedTree::from_tree(current_tree);
            let Some(raw_match) = rule
                .tregex
                .find_first_raw(&indexed, options.max_tregex_steps)?
            else {
                break;
            };

            rule_iterations += 1;
            if rule_iterations > options.max_iterations {
                return Err(StanzaError::query_exec(
                    TSURGEON_ENGINE,
                    format!(
                        "Tsurgeon rewrite exceeded max_iterations limit ({}) for pattern '{}'",
                        options.max_iterations,
                        rule.tregex.pattern()
                    ),
                ));
            }
            total_iterations += 1;

            let mut arena = MutableTree::from_tree(current_tree);
            let mut new_node_names = BTreeMap::new();
            let mut coindexer = Coindexer::from_tree(&arena);
            let mut applied_here = 0usize;

            for op in &rule.operations {
                if arena.root.is_none() {
                    break;
                }
                arena.apply_operation(
                    op,
                    &raw_match.named_nodes,
                    &raw_match.variables,
                    &mut new_node_names,
                    &mut coindexer,
                    &mut applied_here,
                )?;
            }
            total_operations += applied_here;
            working = arena.to_tree();
        }
    }

    let removed = working.is_none();
    let changed = match &working {
        Some(t) => t != original,
        None => true,
    };
    let resulting_ptb = working.as_ref().map(Tree::to_ptb_string);

    Ok((
        working,
        TsurgeonTreeReport {
            tree_index,
            changed,
            removed,
            iterations: total_iterations,
            operations_applied: total_operations,
            resulting_ptb,
        },
    ))
}

/// CoreNLP `CoindexationGenerator` — scans `.+?-([0-9]+)$` across the tree and yields `max + 1`.
struct Coindexer {
    last_index: u64,
}

impl Coindexer {
    fn from_tree(arena: &MutableTree) -> Self {
        let mut max_idx = 0u64;
        if let Some(root) = arena.root {
            let mut stack = vec![root];
            while let Some(id) = stack.pop() {
                let node = &arena.nodes[id];
                if let Some(n) = extract_coindex_suffix(&node.label) {
                    max_idx = max_idx.max(n);
                }
                for &child in &node.children {
                    stack.push(child);
                }
            }
        }
        Self {
            last_index: max_idx,
        }
    }

    fn next_index(&mut self) -> u64 {
        self.last_index += 1;
        self.last_index
    }
}

fn extract_coindex_suffix(label: &str) -> Option<u64> {
    let dash = label.rfind('-')?;
    if dash == 0 || dash + 1 >= label.len() {
        return None;
    }
    let suffix = &label[(dash + 1)..];
    if suffix.bytes().all(|b| b.is_ascii_digit()) {
        suffix.parse::<u64>().ok()
    } else {
        None
    }
}

#[derive(Debug, Clone)]
struct ArenaNode {
    label: String,
    parent: Option<usize>,
    children: Vec<usize>,
}

/// Arena-backed mutable tree allowing stable node references across multi-operation Tsurgeon steps.
struct MutableTree {
    nodes: Vec<ArenaNode>,
    root: Option<usize>,
}

impl MutableTree {
    /// Constructs a [`MutableTree`] in preorder so that 0-based preorder indices from
    /// [`IndexedTree`] correspond 1-to-1 with initial arena node ids.
    fn from_tree(tree: &Tree) -> Self {
        let mut arena = Self {
            nodes: Vec::new(),
            root: None,
        };
        let root_id = arena.insert_from_tree(tree, None);
        arena.root = Some(root_id);
        arena
    }

    fn insert_from_tree(&mut self, tree: &Tree, parent: Option<usize>) -> usize {
        let id = self.nodes.len();
        self.nodes.push(ArenaNode {
            label: tree.label().to_string(),
            parent,
            children: Vec::with_capacity(tree.children().len()),
        });
        let mut child_ids = Vec::with_capacity(tree.children().len());
        for child in tree.children() {
            child_ids.push(self.insert_from_tree(child, Some(id)));
        }
        self.nodes[id].children = child_ids;
        id
    }

    fn to_tree(&self) -> Option<Tree> {
        self.root.map(|r| self.materialize(r))
    }

    fn materialize(&self, id: usize) -> Tree {
        let node = &self.nodes[id];
        let children = node
            .children
            .iter()
            .map(|&cid| self.materialize(cid))
            .collect();
        Tree::new(node.label.clone(), children)
    }

    fn clone_subtree(&mut self, src: usize) -> usize {
        let label = self.nodes[src].label.clone();
        let src_children = self.nodes[src].children.clone();
        let new_id = self.nodes.len();
        self.nodes.push(ArenaNode {
            label,
            parent: None,
            children: Vec::with_capacity(src_children.len()),
        });
        let mut new_children = Vec::with_capacity(src_children.len());
        for cid in src_children {
            let cloned = self.clone_subtree(cid);
            self.nodes[cloned].parent = Some(new_id);
            new_children.push(cloned);
        }
        self.nodes[new_id].children = new_children;
        new_id
    }

    fn instantiate_aux(
        &mut self,
        spec: &AuxiliaryTreeSpec,
        new_node_names: &mut BTreeMap<String, usize>,
    ) -> (usize, Option<usize>) {
        let root_id = self.insert_from_tree(&spec.tree, None);
        for (name, path) in &spec.named_nodes {
            if let Some(node_id) = self.follow_path(root_id, path) {
                new_node_names.insert(name.clone(), node_id);
            }
        }
        let foot_id = spec
            .foot_path
            .as_deref()
            .and_then(|p| self.follow_path(root_id, p));
        (root_id, foot_id)
    }

    fn follow_path(&self, start: usize, path: &[usize]) -> Option<usize> {
        let mut curr = start;
        for &idx in path {
            curr = *self.nodes[curr].children.get(idx)?;
        }
        Some(curr)
    }

    fn is_ancestor_or_eq(&self, anc: usize, mut desc: usize) -> bool {
        loop {
            if desc == anc {
                return true;
            }
            match self.nodes[desc].parent {
                Some(p) => desc = p,
                None => return false,
            }
        }
    }

    fn is_attached(&self, node_id: usize) -> bool {
        let Some(root_id) = self.root else {
            return false;
        };
        self.is_ancestor_or_eq(root_id, node_id)
    }

    fn resolve_node(
        &self,
        name: &str,
        tregex_nodes: &BTreeMap<String, usize>,
        new_node_names: &BTreeMap<String, usize>,
    ) -> Result<usize> {
        let id = new_node_names
            .get(name)
            .copied()
            .or_else(|| tregex_nodes.get(name).copied())
            .ok_or_else(|| {
                StanzaError::query_exec(
                    TSURGEON_ENGINE,
                    format!("Tsurgeon operation referenced unbound node '{name}'"),
                )
            })?;
        if !self.is_attached(id) {
            return Err(StanzaError::query_exec(
                TSURGEON_ENGINE,
                format!("Tsurgeon operation referenced detached node '{name}'"),
            ));
        }
        Ok(id)
    }

    fn detach_from_parent(&mut self, node_id: usize) -> Option<(usize, usize)> {
        let parent_id = self.nodes[node_id].parent?;
        let pos = self.nodes[parent_id]
            .children
            .iter()
            .position(|&c| c == node_id)?;
        self.nodes[parent_id].children.remove(pos);
        self.nodes[node_id].parent = None;
        Some((parent_id, pos))
    }

    fn resolve_location(
        &self,
        location: &TreeLocation,
        anchor_id: usize,
    ) -> Result<(usize, usize)> {
        match location.kind {
            TreeLocationKind::LeftSister => {
                let parent_id = self.nodes[anchor_id].parent.ok_or_else(|| {
                    StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        format!(
                            "cannot use '$+' relative to root node '{}'",
                            location.target_node
                        ),
                    )
                })?;
                let idx = self.nodes[parent_id]
                    .children
                    .iter()
                    .position(|&c| c == anchor_id)
                    .ok_or_else(|| {
                        StanzaError::query_exec(
                            TSURGEON_ENGINE,
                            format!(
                                "anchor node '{}' is no longer attached to its parent",
                                location.target_node
                            ),
                        )
                    })?;
                Ok((parent_id, idx))
            }
            TreeLocationKind::RightSister => {
                let parent_id = self.nodes[anchor_id].parent.ok_or_else(|| {
                    StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        format!(
                            "cannot use '$-' relative to root node '{}'",
                            location.target_node
                        ),
                    )
                })?;
                let idx = self.nodes[parent_id]
                    .children
                    .iter()
                    .position(|&c| c == anchor_id)
                    .ok_or_else(|| {
                        StanzaError::query_exec(
                            TSURGEON_ENGINE,
                            format!(
                                "anchor node '{}' is no longer attached to its parent",
                                location.target_node
                            ),
                        )
                    })?;
                Ok((parent_id, idx + 1))
            }
            TreeLocationKind::ChildIndex(i) => {
                // CoreNLP TreeLocation + Tree.insertDtr: `>0` computes -1 -> prepends at index 0;
                // `>1` computes 0 -> prepends at index 0; `>k` inserts at `k - 1` if `k - 1 <= len`.
                let pos = i.saturating_sub(1);
                let len = self.nodes[anchor_id].children.len();
                if pos > len {
                    return Err(StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        format!(
                            "cannot insert at child position '>{i}' of '{}': node has only {len} children",
                            location.target_node
                        ),
                    ));
                }
                Ok((anchor_id, pos))
            }
            TreeLocationKind::ChildFromRight(i) => {
                let len = self.nodes[anchor_id].children.len();
                let back = i.saturating_sub(1);
                let pos = len.saturating_sub(back);
                Ok((anchor_id, pos))
            }
        }
    }

    fn prune_recursive(&mut self, node_id: usize) {
        if self.root == Some(node_id) {
            self.root = None;
            return;
        }
        if let Some((parent_id, _)) = self.detach_from_parent(node_id)
            && self.nodes[parent_id].children.is_empty()
        {
            self.prune_recursive(parent_id);
        }
    }

    fn apply_operation(
        &mut self,
        op: &TsurgeonOperation,
        tregex_nodes: &BTreeMap<String, usize>,
        tregex_vars: &BTreeMap<String, String>,
        new_node_names: &mut BTreeMap<String, usize>,
        coindexer: &mut Coindexer,
        applied_count: &mut usize,
    ) -> Result<()> {
        match op {
            TsurgeonOperation::Sequence(ops) => {
                for sub in ops {
                    if self.root.is_none() {
                        break;
                    }
                    self.apply_operation(
                        sub,
                        tregex_nodes,
                        tregex_vars,
                        new_node_names,
                        coindexer,
                        applied_count,
                    )?;
                }
                Ok(())
            }
            TsurgeonOperation::IfExists {
                node,
                negated,
                operations,
            } => {
                let exists = tregex_nodes.contains_key(node);
                if *negated ^ exists {
                    for sub in operations {
                        if self.root.is_none() {
                            break;
                        }
                        self.apply_operation(
                            sub,
                            tregex_nodes,
                            tregex_vars,
                            new_node_names,
                            coindexer,
                            applied_count,
                        )?;
                    }
                }
                Ok(())
            }
            TsurgeonOperation::Delete { nodes } => {
                for name in nodes {
                    if self.root.is_none() {
                        break;
                    }
                    let id = self.resolve_node(name, tregex_nodes, new_node_names)?;
                    // DD:DQ-190 — Fixes Java DeleteNode root NPE by returning an empty tree (None), consistent with prune.
                    if self.root == Some(id) {
                        self.root = None;
                    } else {
                        let _detached = self.detach_from_parent(id);
                    }
                }
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::Prune { nodes } => {
                for name in nodes {
                    if self.root.is_none() {
                        break;
                    }
                    let id = self.resolve_node(name, tregex_nodes, new_node_names)?;
                    self.prune_recursive(id);
                }
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::Excise { top, bottom } => {
                let top_id = self.resolve_node(top, tregex_nodes, new_node_names)?;
                let bottom_id = self.resolve_node(bottom, tregex_nodes, new_node_names)?;
                if !self.is_ancestor_or_eq(top_id, bottom_id) {
                    return Err(StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        format!(
                            "excise requires top node '{top}' to dominate or equal bottom node '{bottom}'"
                        ),
                    ));
                }
                let lifted = self.nodes[bottom_id].children.clone();
                self.nodes[bottom_id].children.clear();
                if self.root == Some(top_id) {
                    if lifted.len() == 1 {
                        let only = lifted[0];
                        self.nodes[only].parent = None;
                        self.root = Some(only);
                    } else {
                        self.root = None;
                    }
                } else if let Some((parent_id, idx)) = self.detach_from_parent(top_id) {
                    for (offset, child_id) in lifted.into_iter().enumerate() {
                        self.nodes[child_id].parent = Some(parent_id);
                        self.nodes[parent_id]
                            .children
                            .insert(idx + offset, child_id);
                    }
                }
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::Relabel { node, spec } => {
                let id = self.resolve_node(node, tregex_nodes, new_node_names)?;
                let updated = match spec {
                    RelabelSpec::Literal(lit) => lit.clone(),
                    RelabelSpec::RegexReplace(re_spec) => {
                        let mut repl = String::new();
                        for piece in &re_spec.pieces {
                            match piece {
                                RelabelPiece::Literal(text) => {
                                    repl.push_str(&escape_regex_replacement(text));
                                }
                                RelabelPiece::CaptureGroup(g) => {
                                    repl.push_str(&format!("${{{g}}}"));
                                }
                                RelabelPiece::NodeLabel(ref_name) => {
                                    let ref_id =
                                        self.resolve_node(ref_name, tregex_nodes, new_node_names)?;
                                    repl.push_str(&escape_regex_replacement(
                                        &self.nodes[ref_id].label,
                                    ));
                                }
                                RelabelPiece::VarString(var_name) => {
                                    let val = tregex_vars.get(var_name).ok_or_else(|| {
                                        StanzaError::query_exec(
                                            TSURGEON_ENGINE,
                                            format!(
                                                "relabel referenced unbound variable '%{{{var_name}}}'"
                                            ),
                                        )
                                    })?;
                                    repl.push_str(&escape_regex_replacement(val));
                                }
                            }
                        }
                        let current = &self.nodes[id].label;
                        re_spec.matcher.replace_all(current, &repl).ok_or_else(|| {
                            StanzaError::query_exec(
                                TSURGEON_ENGINE,
                                "internal regex relabel matcher failure",
                            )
                        })?
                    }
                };
                self.nodes[id].label = updated;
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::Replace {
                target,
                replacement,
            } => {
                let target_id = self.resolve_node(target, tregex_nodes, new_node_names)?;
                let repl_ids: Vec<usize> = match replacement {
                    ReplaceTarget::Node(src_name) => {
                        let src_id = self.resolve_node(src_name, tregex_nodes, new_node_names)?;
                        vec![self.clone_subtree(src_id)]
                    }
                    ReplaceTarget::Trees(specs) => specs
                        .iter()
                        .map(|s| self.instantiate_aux(s, new_node_names).0)
                        .collect(),
                };
                if self.root == Some(target_id) {
                    if repl_ids.len() != 1 {
                        return Err(StanzaError::query_exec(
                            TSURGEON_ENGINE,
                            "cannot replace the root node with more than one tree",
                        ));
                    }
                    let new_root = repl_ids[0];
                    self.nodes[new_root].parent = None;
                    self.root = Some(new_root);
                } else if let Some((parent_id, idx)) = self.detach_from_parent(target_id) {
                    for (offset, rid) in repl_ids.into_iter().enumerate() {
                        self.nodes[rid].parent = Some(parent_id);
                        self.nodes[parent_id].children.insert(idx + offset, rid);
                    }
                }
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::Move { node, location } => self.apply_move(
                node,
                location,
                false,
                tregex_nodes,
                new_node_names,
                applied_count,
            ),
            TsurgeonOperation::MovePrune { node, location } => self.apply_move(
                node,
                location,
                true,
                tregex_nodes,
                new_node_names,
                applied_count,
            ),
            TsurgeonOperation::Insert { source, location } => {
                let anchor_id =
                    self.resolve_node(&location.target_node, tregex_nodes, new_node_names)?;
                let (dest_parent, insert_idx) = self.resolve_location(location, anchor_id)?;
                let new_id = match source {
                    InsertSource::Node(src_name) => {
                        let src_id = self.resolve_node(src_name, tregex_nodes, new_node_names)?;
                        self.clone_subtree(src_id)
                    }
                    InsertSource::Tree(spec) => self.instantiate_aux(spec, new_node_names).0,
                };
                self.nodes[new_id].parent = Some(dest_parent);
                self.nodes[dest_parent].children.insert(insert_idx, new_id);
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::CreateSubtree {
                aux_tree,
                start_node,
                end_node,
            } => {
                let start_id = self.resolve_node(start_node, tregex_nodes, new_node_names)?;
                let end_id = match end_node {
                    Some(name) => self.resolve_node(name, tregex_nodes, new_node_names)?,
                    None => start_id,
                };
                let parent_id = self.nodes[start_id].parent.ok_or_else(|| {
                    StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        format!("createSubtree cannot wrap root node '{start_node}'"),
                    )
                })?;
                if self.nodes[end_id].parent != Some(parent_id) {
                    return Err(StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        "createSubtree start and end nodes must share the same parent",
                    ));
                }
                let (aux_root, foot_opt) = self.instantiate_aux(aux_tree, new_node_names);
                let foot_id = foot_opt.ok_or_else(|| {
                    StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        "createSubtree auxiliary tree is missing a foot node",
                    )
                })?;

                let old_children = self.nodes[parent_id].children.clone();
                let mut new_outer = Vec::with_capacity(old_children.len());
                let mut inner_children = Vec::new();
                let mut inside_span = false;
                for child_id in old_children {
                    if child_id == start_id || child_id == end_id {
                        if !inside_span && start_id != end_id {
                            inside_span = true;
                            inner_children.push(child_id);
                        } else {
                            inside_span = false;
                            inner_children.push(child_id);
                            for &ic in &inner_children {
                                self.nodes[ic].parent = Some(foot_id);
                            }
                            self.nodes[foot_id].children = std::mem::take(&mut inner_children);
                            self.nodes[aux_root].parent = Some(parent_id);
                            new_outer.push(aux_root);
                        }
                    } else if inside_span {
                        inner_children.push(child_id);
                    } else {
                        new_outer.push(child_id);
                    }
                }
                self.nodes[parent_id].children = new_outer;
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::Adjoin {
                aux_tree,
                target_node,
            } => {
                let target_id = self.resolve_node(target_node, tregex_nodes, new_node_names)?;
                let (aux_root, foot_opt) = self.instantiate_aux(aux_tree, new_node_names);
                let foot_id = foot_opt.ok_or_else(|| {
                    StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        "adjoin auxiliary tree is missing a foot node",
                    )
                })?;
                let target_children = std::mem::take(&mut self.nodes[target_id].children);
                for &cid in &target_children {
                    self.nodes[cid].parent = Some(foot_id);
                }
                self.nodes[foot_id].children = target_children;

                if self.root == Some(target_id) {
                    self.nodes[aux_root].parent = None;
                    self.root = Some(aux_root);
                } else if let Some((parent_id, idx)) = self.detach_from_parent(target_id) {
                    self.nodes[aux_root].parent = Some(parent_id);
                    self.nodes[parent_id].children.insert(idx, aux_root);
                }
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::AdjoinHead {
                aux_tree,
                target_node,
            } => {
                let target_id = self.resolve_node(target_node, tregex_nodes, new_node_names)?;
                let (aux_root, foot_opt) = self.instantiate_aux(aux_tree, new_node_names);
                let foot_id = foot_opt.ok_or_else(|| {
                    StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        "adjoinH auxiliary tree is missing a foot node",
                    )
                })?;
                let target_children = std::mem::take(&mut self.nodes[target_id].children);
                for &cid in &target_children {
                    self.nodes[cid].parent = Some(foot_id);
                }
                self.nodes[foot_id].children = target_children;

                let aux_children = std::mem::take(&mut self.nodes[aux_root].children);
                for &cid in &aux_children {
                    self.nodes[cid].parent = Some(target_id);
                }
                self.nodes[target_id].children = aux_children;
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::AdjoinFoot {
                aux_tree,
                target_node,
            } => {
                let target_id = self.resolve_node(target_node, tregex_nodes, new_node_names)?;
                let (aux_root, foot_opt) = self.instantiate_aux(aux_tree, new_node_names);
                let foot_id = foot_opt.ok_or_else(|| {
                    StanzaError::query_exec(
                        TSURGEON_ENGINE,
                        "adjoinF auxiliary tree is missing a foot node",
                    )
                })?;
                let Some((foot_parent, foot_idx)) = self.detach_from_parent(foot_id) else {
                    // Depth-1 auxiliary tree: CoreNLP AdjoinToFootNode is a no-op.
                    *applied_count += 1;
                    return Ok(());
                };
                if self.root == Some(target_id) {
                    self.nodes[target_id].parent = Some(foot_parent);
                    self.nodes[foot_parent].children.insert(foot_idx, target_id);
                    self.nodes[aux_root].parent = None;
                    self.root = Some(aux_root);
                } else if let Some((target_parent, target_idx)) = self.detach_from_parent(target_id)
                {
                    self.nodes[aux_root].parent = Some(target_parent);
                    self.nodes[target_parent]
                        .children
                        .insert(target_idx, aux_root);
                    self.nodes[target_id].parent = Some(foot_parent);
                    self.nodes[foot_parent].children.insert(foot_idx, target_id);
                }
                *applied_count += 1;
                Ok(())
            }
            TsurgeonOperation::Coindex { nodes } => {
                let idx = coindexer.next_index();
                let suffix = format!("-{idx}");
                let mut ids = Vec::with_capacity(nodes.len());
                for name in nodes {
                    ids.push(self.resolve_node(name, tregex_nodes, new_node_names)?);
                }
                for id in ids {
                    self.nodes[id].label.push_str(&suffix);
                }
                *applied_count += 1;
                Ok(())
            }
        }
    }

    fn apply_move(
        &mut self,
        node: &str,
        location: &TreeLocation,
        prune: bool,
        tregex_nodes: &BTreeMap<String, usize>,
        new_node_names: &BTreeMap<String, usize>,
        applied_count: &mut usize,
    ) -> Result<()> {
        let move_id = self.resolve_node(node, tregex_nodes, new_node_names)?;
        let anchor_id = self.resolve_node(&location.target_node, tregex_nodes, new_node_names)?;

        if self.root == Some(move_id) {
            return Err(StanzaError::query_exec(
                TSURGEON_ENGINE,
                format!("cannot move root node '{node}'"),
            ));
        }
        // DD:DQ-190 — Rejects moving a node under itself or any descendant with E502 to prevent cycles.
        if self.is_ancestor_or_eq(move_id, anchor_id) {
            return Err(StanzaError::query_exec(
                TSURGEON_ENGINE,
                format!(
                    "cannot move node '{node}' relative to itself or its own descendant '{}'",
                    location.target_node
                ),
            ));
        }
        if matches!(
            location.kind,
            TreeLocationKind::LeftSister | TreeLocationKind::RightSister
        ) && self.root == Some(anchor_id)
        {
            return Err(StanzaError::query_exec(
                TSURGEON_ENGINE,
                format!(
                    "cannot move node '{node}' as sister of root node '{}'",
                    location.target_node
                ),
            ));
        }

        let (old_parent, _) = self.detach_from_parent(move_id).ok_or_else(|| {
            StanzaError::query_exec(
                TSURGEON_ENGINE,
                format!("node '{node}' has no parent to detach from"),
            )
        })?;
        let (dest_parent, insert_idx) = self.resolve_location(location, anchor_id)?;
        self.nodes[move_id].parent = Some(dest_parent);
        self.nodes[dest_parent].children.insert(insert_idx, move_id);

        if prune {
            let mut curr = old_parent;
            while self.nodes[curr].children.is_empty() && self.root != Some(curr) {
                let Some((next_parent, _)) = self.detach_from_parent(curr) else {
                    break;
                };
                curr = next_parent;
            }
        }
        *applied_count += 1;
        Ok(())
    }
}

fn escape_regex_replacement(s: &str) -> String {
    s.replace('$', "$$")
}
