//! Pure-Rust constituency tree binarization, debinarization, and unary chain collapsing
//! (`binarize`, `debinarize`, `collapse_unary`, `uncollapse_unary`, `DQ-161`).
//!
//! Operates purely on layer-2 [`Tree`] values without mutating input trees, preserving
//! single-word sentences, chained unary constituents, and root labels losslessly across
//! `binarize` -> `debinarize` round-trips.

// DD:DQ-161 — Implements pure-Rust binarize, debinarize, and unary chain collapse/restore utilities on layer-2 Tree.

use serde::{Deserialize, Serialize};
use stanza_doc::Tree;
use stanza_infra::{Result, StanzaError};

/// Default prefix attached to virtual intermediate nodes created by [`binarize`].
pub const DEFAULT_VIRTUAL_NODE_PREFIX: &str = "@";

/// Default delimiter joining labels when collapsing chained unary constituents.
pub const DEFAULT_UNARY_JOINER: &str = "+";

/// Branching direction used when binarizing n-ary constituent nodes (`children.len() > 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BinarizeDirection {
    /// Right-branching binarization: `(X c0 c1 c2)` -> `(X c0 (@X c1 c2))`.
    #[default]
    Right,
    /// Left-branching binarization: `(X c0 c1 c2)` -> `(X (@X c0 c1) c2)`.
    Left,
}

/// Options controlling [`binarize_with_options`] and [`debinarize_with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BinarizeOptions {
    /// Branching direction for nodes with more than two children.
    pub direction: BinarizeDirection,
    /// Non-empty prefix identifying synthetic intermediate nodes (default `"@"`).
    pub virtual_prefix: String,
    /// Whether to collapse consecutive non-root unary constituent chains before binarizing.
    pub collapse_unary: bool,
    /// Non-empty delimiter joining collapsed unary chain labels (default `"+"`).
    pub unary_joiner: String,
}

impl Default for BinarizeOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl BinarizeOptions {
    /// Creates default [`BinarizeOptions`] (right-branching, `"@"` virtual prefix, unary
    /// collapsing disabled, `"+"` unary joiner).
    pub fn new() -> Self {
        Self {
            direction: BinarizeDirection::Right,
            virtual_prefix: DEFAULT_VIRTUAL_NODE_PREFIX.to_string(),
            collapse_unary: false,
            unary_joiner: DEFAULT_UNARY_JOINER.to_string(),
        }
    }

    /// Sets the binarization branching direction.
    pub const fn with_direction(mut self, direction: BinarizeDirection) -> Self {
        self.direction = direction;
        self
    }

    /// Sets the synthetic virtual intermediate node prefix.
    pub fn with_virtual_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.virtual_prefix = prefix.into();
        self
    }

    /// Enables or disables chained unary constituent collapsing during binarization.
    pub const fn with_collapse_unary(mut self, collapse: bool) -> Self {
        self.collapse_unary = collapse;
        self
    }

    /// Sets the delimiter used when collapsing or restoring chained unary labels.
    pub fn with_unary_joiner(mut self, joiner: impl Into<String>) -> Self {
        self.unary_joiner = joiner.into();
        self
    }

    /// Validates option invariants, returning [`StanzaError::Model`] (`E406`) if any
    /// configured marker string is empty.
    pub fn validate(&self) -> Result<()> {
        if self.virtual_prefix.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "BinarizeOptions virtual_prefix must be non-empty",
            ));
        }
        if self.unary_joiner.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "BinarizeOptions unary_joiner must be non-empty",
            ));
        }
        Ok(())
    }
}

/// Converts an n-ary constituency [`Tree`] into a binary tree using default right-branching
/// options (`"@"` virtual intermediate nodes, preserving root labels and unary nodes).
pub fn binarize(tree: &Tree) -> Tree {
    let opts = BinarizeOptions::new();
    // INVARIANT: BinarizeOptions::new() uses non-empty "@" and "+" markers so validation cannot fail.
    binarize_with_options(tree, &opts).expect("default BinarizeOptions is always valid")
}

/// Restores a binarized [`Tree`] back to its original n-ary structure using default options.
pub fn debinarize(tree: &Tree) -> Tree {
    let opts = BinarizeOptions::new();
    // INVARIANT: BinarizeOptions::new() uses non-empty "@" and "+" markers so validation cannot fail.
    debinarize_with_options(tree, &opts).expect("default BinarizeOptions is always valid")
}

/// Converts an n-ary constituency [`Tree`] into a binary tree using explicit `options`.
///
/// Root labels, preterminals, leaves, and single-word sentences are preserved losslessly.
/// When `options.collapse_unary` is `true`, consecutive non-root internal unary chains
/// `(A (B (C ...)))` are collapsed into `(A+B+C ...)` prior to binarization and restored
/// by [`debinarize_with_options`].
pub fn binarize_with_options(tree: &Tree, options: &BinarizeOptions) -> Result<Tree> {
    options.validate()?;
    let prepared = if options.collapse_unary {
        collapse_unary(tree, &options.unary_joiner)?
    } else {
        tree.clone()
    };
    Ok(binarize_node(&prepared, options))
}

/// Restores a binarized [`Tree`] back to its original n-ary structure using explicit `options`.
///
/// Removes synthetic virtual intermediate nodes carrying `options.virtual_prefix` by splicing
/// their children inline, and expands collapsed unary chain labels when
/// `options.collapse_unary` is `true`.
pub fn debinarize_with_options(tree: &Tree, options: &BinarizeOptions) -> Result<Tree> {
    options.validate()?;
    let flat = debinarize_node(tree, &options.virtual_prefix);
    if options.collapse_unary {
        uncollapse_unary(&flat, &options.unary_joiner)
    } else {
        Ok(flat)
    }
}

/// Collapses consecutive non-root internal unary constituent chains using `joiner`.
///
/// The root node's own label is always preserved separately so root identity is never lost,
/// and preterminal/leaf nodes are never merged into constituent chains.
pub fn collapse_unary(tree: &Tree, joiner: &str) -> Result<Tree> {
    if joiner.is_empty() {
        return Err(StanzaError::model(
            "constituency",
            "collapse_unary joiner must be non-empty",
        ));
    }
    if tree.is_leaf() || tree.is_preterminal() {
        return Ok(tree.clone());
    }
    // Preserve the outermost root label intact; collapse unary chains strictly below root.
    let children = tree
        .children()
        .iter()
        .map(|child| collapse_unary_inner(child, joiner))
        .collect();
    Ok(Tree::new(tree.label(), children))
}

/// Expands unary chain labels joined by `joiner` back into nested single-child [`Tree`] nodes.
///
/// Leaves and preterminals are left untouched.
pub fn uncollapse_unary(tree: &Tree, joiner: &str) -> Result<Tree> {
    if joiner.is_empty() {
        return Err(StanzaError::model(
            "constituency",
            "uncollapse_unary joiner must be non-empty",
        ));
    }
    if tree.is_leaf() || tree.is_preterminal() {
        return Ok(tree.clone());
    }
    let children = tree
        .children()
        .iter()
        .map(|child| uncollapse_unary_inner(child, joiner))
        .collect();
    Ok(Tree::new(tree.label(), children))
}

fn collapse_unary_inner(node: &Tree, joiner: &str) -> Tree {
    if node.is_leaf() || node.is_preterminal() {
        return node.clone();
    }
    let mut labels = vec![node.label()];
    let mut current = node;
    while current.children().len() == 1
        && !current.children()[0].is_leaf()
        && !current.children()[0].is_preterminal()
    {
        current = &current.children()[0];
        labels.push(current.label());
    }
    let collapsed_children = current
        .children()
        .iter()
        .map(|child| collapse_unary_inner(child, joiner))
        .collect();
    Tree::new(labels.join(joiner), collapsed_children)
}

fn uncollapse_unary_inner(node: &Tree, joiner: &str) -> Tree {
    if node.is_leaf() || node.is_preterminal() {
        return node.clone();
    }
    let restored_children: Vec<Tree> = node
        .children()
        .iter()
        .map(|child| uncollapse_unary_inner(child, joiner))
        .collect();
    let parts: Vec<&str> = node.label().split(joiner).collect();
    if parts.len() <= 1 || parts.iter().any(|p| p.is_empty()) {
        return Tree::new(node.label(), restored_children);
    }
    let mut iter = parts.into_iter().rev();
    // INVARIANT: parts.len() > 1 guarantees at least two elements.
    let innermost = iter.next().expect("collapsed unary chain has inner label");
    let mut acc = Tree::new(innermost, restored_children);
    for outer in iter {
        acc = Tree::new(outer, vec![acc]);
    }
    acc
}

fn binarize_node(node: &Tree, options: &BinarizeOptions) -> Tree {
    if node.is_leaf() || node.is_preterminal() {
        return node.clone();
    }
    let bin_children: Vec<Tree> = node
        .children()
        .iter()
        .map(|child| binarize_node(child, options))
        .collect();
    if bin_children.len() <= 2 {
        return Tree::new(node.label(), bin_children);
    }

    let virtual_label = format!("{}{}", options.virtual_prefix, node.label());
    match options.direction {
        BinarizeDirection::Right => {
            let mut iter = bin_children.into_iter();
            // INVARIANT: bin_children.len() > 2 guarantees a first child.
            let first = iter.next().expect("n-ary node has first child");
            let rest: Vec<Tree> = iter.collect();
            let right_spine = fold_right_virtual(rest, &virtual_label);
            Tree::new(node.label(), vec![first, right_spine])
        }
        BinarizeDirection::Left => {
            let mut children = bin_children;
            // INVARIANT: bin_children.len() > 2 guarantees a last child.
            let last = children.pop().expect("n-ary node has last child");
            let left_spine = fold_left_virtual(children, &virtual_label);
            Tree::new(node.label(), vec![left_spine, last])
        }
    }
}

fn fold_right_virtual(mut children: Vec<Tree>, virtual_label: &str) -> Tree {
    // INVARIANT: caller only invokes fold_right_virtual with children.len() >= 2.
    let mut acc = children.pop().expect("right fold has rightmost child");
    while let Some(left) = children.pop() {
        acc = Tree::new(virtual_label, vec![left, acc]);
    }
    acc
}

fn fold_left_virtual(children: Vec<Tree>, virtual_label: &str) -> Tree {
    let mut iter = children.into_iter();
    // INVARIANT: caller only invokes fold_left_virtual with children.len() >= 2.
    let mut acc = iter.next().expect("left fold has leftmost child");
    for right in iter {
        acc = Tree::new(virtual_label, vec![acc, right]);
    }
    acc
}

fn debinarize_node(node: &Tree, virtual_prefix: &str) -> Tree {
    if node.is_leaf() || node.is_preterminal() {
        return node.clone();
    }
    let mut out_children = Vec::with_capacity(node.children().len());
    for child in node.children() {
        let restored = debinarize_node(child, virtual_prefix);
        if !restored.is_leaf()
            && !restored.is_preterminal()
            && restored.label().starts_with(virtual_prefix)
        {
            out_children.extend(restored.children().iter().cloned());
        } else {
            out_children.push(restored);
        }
    }
    Tree::new(node.label(), out_children)
}
