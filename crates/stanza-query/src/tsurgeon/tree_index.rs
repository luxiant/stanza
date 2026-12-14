//! Preorder-indexed constituency tree view, PTB basic category extraction, and
//! pure-Rust Penn Treebank Collins head-finding rules.

// DD:DQ-187 — Projects frozen layer-2 Tree into a preorder dense array with O(1) parent, child, and leaf-span lookup.

use stanza_resf_doc::Tree;

/// 0-based preorder identifier of a node inside an [`IndexedTree`].
pub(crate) type TreeNodeId = usize;

/// Preorder-indexed metadata for a single node in a constituency [`Tree`].
#[derive(Debug, Clone)]
pub(crate) struct IndexedNode {
    /// 0-based preorder index (`0` is always the tree root).
    pub id: TreeNodeId,
    /// Original label of the node.
    pub label: String,
    /// Parent node id, or `None` for the root.
    pub parent: Option<TreeNodeId>,
    /// 0-based index of this node among its parent's children.
    pub child_index: Option<usize>,
    /// Direct children in left-to-right order.
    pub children: Vec<TreeNodeId>,
    /// Exclusive upper bound of preorder indices inside this subtree (`id..subtree_end`).
    pub subtree_end: usize,
    /// Half-open range `[leaf_start, leaf_end)` into [`IndexedTree::leaves`].
    pub leaf_start: usize,
    /// Exclusive end index into [`IndexedTree::leaves`].
    pub leaf_end: usize,
    /// Immediate head daughter selected by [`collins_head_daughter`], if any.
    pub head_daughter: Option<TreeNodeId>,
}

impl IndexedNode {
    /// Returns `true` if this node has no children.
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// Returns `true` if this node has exactly one child which is a leaf.
    pub fn is_preterminal(&self, nodes: &[IndexedNode]) -> bool {
        self.children.len() == 1 && nodes[self.children[0]].is_leaf()
    }
}

/// Immutable dense preorder projection of a 2-layer [`Tree`] for indexed Tregex evaluation.
#[derive(Debug, Clone)]
pub(crate) struct IndexedTree {
    /// All nodes in left-to-right preorder (`nodes[0]` is the root).
    pub nodes: Vec<IndexedNode>,
    /// Preorder ids of all leaf nodes in left-to-right order.
    pub leaves: Vec<TreeNodeId>,
}

impl IndexedTree {
    /// Projects `tree` into an [`IndexedTree`] without modifying the source tree.
    pub fn from_tree(tree: &Tree) -> Self {
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();
        build_preorder(tree, None, None, &mut nodes, &mut leaves);

        // Compute Collins head daughters in bottom-up order (reverse preorder guarantees
        // all children are already populated, though head lookup only reads child labels
        // and preterminal status).
        let len = nodes.len();
        for id in (0..len).rev() {
            let head = collins_head_daughter(&nodes, id);
            nodes[id].head_daughter = head;
        }

        Self { nodes, leaves }
    }

    /// Returns the total number of nodes in the indexed tree.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the child-index path from the root (`[]` for the root node) to `target`.
    pub fn path_to(&self, target: TreeNodeId) -> Vec<usize> {
        let mut path = Vec::new();
        let mut current = target;
        while let Some(parent) = self.nodes[current].parent {
            if let Some(idx) = self.nodes[current].child_index {
                path.push(idx);
            }
            current = parent;
        }
        path.reverse();
        path
    }
}

fn build_preorder(
    tree: &Tree,
    parent: Option<TreeNodeId>,
    child_index: Option<usize>,
    nodes: &mut Vec<IndexedNode>,
    leaves: &mut Vec<TreeNodeId>,
) -> TreeNodeId {
    let id = nodes.len();
    let leaf_start = leaves.len();
    nodes.push(IndexedNode {
        id,
        label: tree.label().to_string(),
        parent,
        child_index,
        children: Vec::with_capacity(tree.children().len()),
        subtree_end: id + 1,
        leaf_start,
        leaf_end: leaf_start,
        head_daughter: None,
    });

    if tree.is_leaf() {
        leaves.push(id);
    } else {
        let mut child_ids = Vec::with_capacity(tree.children().len());
        for (idx, child) in tree.children().iter().enumerate() {
            let child_id = build_preorder(child, Some(id), Some(idx), nodes, leaves);
            child_ids.push(child_id);
        }
        nodes[id].children = child_ids;
    }

    nodes[id].subtree_end = nodes.len();
    nodes[id].leaf_end = leaves.len();
    id
}

/// Navigates `tree` along `path` (root-to-node child indices) and returns the target subtree.
pub(crate) fn tree_node_by_path<'a>(tree: &'a Tree, path: &[usize]) -> Option<&'a Tree> {
    let mut current = tree;
    for &idx in path {
        current = current.children().get(idx)?;
    }
    Some(current)
}

/// Penn Treebank label annotation introducing characters (`PennTreebankLanguagePack.java`).
const PTB_ANNOTATION_CHARS: [char; 8] = ['-', '=', '|', '#', '^', '~', '_', '['];

/// Penn Treebank punctuation tags (`PennTreebankLanguagePack.pennPunctTags`).
const PTB_PUNCT_TAGS: [&str; 7] = ["''", "``", "-LRB-", "-RRB-", ".", ":", ","];

/// Extracts the Penn Treebank basic syntactic category of `category`, matching
/// CoreNLP `PennTreebankLanguagePack.basicCategory` (`AbstractTreebankLanguagePack.java`).
///
/// Functional and co-indexation suffixes introduced by `-`, `=`, `|`, `#`, `^`, `~`, `_`,
/// or `[` are truncated, while preserving leading annotation characters (e.g., `-`) and
/// symmetric bracket tags such as `-LRB-`, `-RRB-`, and `-NONE-`.
pub(crate) fn ptb_basic_category(category: &str) -> &str {
    let mut saw_at_zero = false;
    let mut seen_at_zero = '\0';
    for (byte_idx, ch) in category.char_indices() {
        if PTB_ANNOTATION_CHARS.contains(&ch) {
            if byte_idx == 0 {
                saw_at_zero = true;
                seen_at_zero = ch;
            } else if saw_at_zero && byte_idx > 1 && ch == seen_at_zero {
                saw_at_zero = false;
            } else {
                return &category[..byte_idx];
            }
        }
    }
    category
}

fn is_ptb_punct_tag(tag: &str) -> bool {
    PTB_PUNCT_TAGS.contains(&tag)
}

#[derive(Clone, Copy)]
enum SearchDir {
    Left,
    Right,
    RightDis,
}

/// Selects the immediate head daughter of `node_id` using CoreNLP's default
/// `CollinsHeadFinder` table (`CollinsHeadFinder.java` + `AbstractCollinsHeadFinder.java`).
pub(crate) fn collins_head_daughter(
    nodes: &[IndexedNode],
    node_id: TreeNodeId,
) -> Option<TreeNodeId> {
    let node = &nodes[node_id];
    if node.children.is_empty() {
        return None;
    }
    if node.children.len() == 1 {
        return Some(node.children[0]);
    }

    let basic_parent = ptb_basic_category(&node.label);
    let rules = collins_rules_for(basic_parent);
    let children = &node.children;

    let mut head_idx: Option<usize> = None;
    for &(dir, cats) in rules {
        if let Some(found) = traverse_locate(nodes, children, dir, cats) {
            head_idx = Some(found);
            break;
        }
    }

    let resolved_idx = match head_idx {
        Some(idx) => idx,
        None => {
            // AbstractCollinsHeadFinder fallback: if the last rule searches right/rightdis,
            // pick rightmost child; otherwise pick leftmost child.
            match rules.last().map(|(d, _)| *d) {
                Some(SearchDir::Right | SearchDir::RightDis) => children.len() - 1,
                _ => 0,
            }
        }
    };

    let fixed_idx = post_operation_fix(nodes, children, resolved_idx);
    Some(children[fixed_idx])
}

fn traverse_locate(
    nodes: &[IndexedNode],
    children: &[TreeNodeId],
    dir: SearchDir,
    cats: &[&str],
) -> Option<usize> {
    match dir {
        SearchDir::Left => {
            if cats.is_empty() {
                return Some(0);
            }
            for &cat in cats {
                for (idx, &child_id) in children.iter().enumerate() {
                    if ptb_basic_category(&nodes[child_id].label) == cat {
                        return Some(idx);
                    }
                }
            }
            None
        }
        SearchDir::Right => {
            if cats.is_empty() {
                return Some(children.len() - 1);
            }
            for &cat in cats {
                for (idx, &child_id) in children.iter().enumerate().rev() {
                    if ptb_basic_category(&nodes[child_id].label) == cat {
                        return Some(idx);
                    }
                }
            }
            None
        }
        SearchDir::RightDis => {
            for (idx, &child_id) in children.iter().enumerate().rev() {
                let child_cat = ptb_basic_category(&nodes[child_id].label);
                if cats.contains(&child_cat) {
                    return Some(idx);
                }
            }
            None
        }
    }
}

/// CoreNLP `CollinsHeadFinder.postOperationFix`: avoids choosing a right conjunct
/// when preceded by `CC` or `CONJP`.
fn post_operation_fix(nodes: &[IndexedNode], children: &[TreeNodeId], head_idx: usize) -> usize {
    if head_idx >= 2 {
        let prev_lab = ptb_basic_category(&nodes[children[head_idx - 1]].label);
        if prev_lab == "CC" || prev_lab == "CONJP" {
            let mut new_idx: isize = (head_idx as isize) - 2;
            while new_idx >= 0 {
                let candidate = &nodes[children[new_idx as usize]];
                if candidate.is_preterminal(nodes) && is_ptb_punct_tag(&candidate.label) {
                    new_idx -= 1;
                } else {
                    break;
                }
            }
            if new_idx >= 0 {
                return new_idx as usize;
            }
        }
    }
    head_idx
}

type HeadRule = (SearchDir, &'static [&'static str]);

fn collins_rules_for(basic_cat: &str) -> &'static [HeadRule] {
    match basic_cat {
        "ADJP" => &[(
            SearchDir::Left,
            &[
                "NNS", "QP", "NN", "$", "ADVP", "JJ", "VBN", "VBG", "ADJP", "JJR", "NP", "JJS",
                "DT", "FW", "RBR", "RBS", "SBAR", "RB",
            ],
        )],
        "ADVP" => &[(
            SearchDir::Right,
            &[
                "RB", "RBR", "RBS", "FW", "ADVP", "TO", "CD", "JJR", "JJ", "IN", "NP", "JJS", "NN",
            ],
        )],
        "CONJP" => &[(SearchDir::Right, &["CC", "RB", "IN"])],
        "FRAG" | "UCP" | "X" => &[(SearchDir::Right, &[])],
        "INTJ" | "NX" | "PRN" | "TYPO" | "EDITED" | "XSL" => &[(SearchDir::Left, &[])],
        "LST" => &[(SearchDir::Right, &["LS", ":"])],
        "NAC" => &[(
            SearchDir::Left,
            &[
                "NN", "NNS", "NNP", "NNPS", "NP", "NAC", "EX", "$", "CD", "QP", "PRP", "VBG", "JJ",
                "JJS", "JJR", "ADJP", "FW",
            ],
        )],
        "PP" => &[(SearchDir::Right, &["IN", "TO", "VBG", "VBN", "RP", "FW"])],
        "PRT" => &[(SearchDir::Right, &["RP"])],
        "QP" => &[(
            SearchDir::Left,
            &[
                "$", "IN", "NNS", "NN", "JJ", "RB", "DT", "CD", "NCD", "QP", "JJR", "JJS",
            ],
        )],
        "RRC" => &[(SearchDir::Right, &["VP", "NP", "ADVP", "ADJP", "PP"])],
        "S" => &[(
            SearchDir::Left,
            &["TO", "IN", "VP", "S", "SBAR", "ADJP", "UCP", "NP"],
        )],
        "SBAR" => &[(
            SearchDir::Left,
            &[
                "WHNP", "WHPP", "WHADVP", "WHADJP", "IN", "DT", "S", "SQ", "SINV", "SBAR", "FRAG",
            ],
        )],
        "SBARQ" => &[(SearchDir::Left, &["SQ", "S", "SINV", "SBARQ", "FRAG"])],
        "SINV" => &[(
            SearchDir::Left,
            &[
                "VBZ", "VBD", "VBP", "VB", "MD", "VP", "S", "SINV", "ADJP", "NP",
            ],
        )],
        "SQ" => &[(
            SearchDir::Left,
            &["VBZ", "VBD", "VBP", "VB", "MD", "VP", "SQ"],
        )],
        "VP" => &[(
            SearchDir::Left,
            &[
                "TO", "VBD", "VBN", "MD", "VBZ", "VB", "VBG", "VBP", "AUX", "AUXG", "VP", "ADJP",
                "NN", "NNS", "NP",
            ],
        )],
        "WHADJP" => &[(SearchDir::Left, &["CC", "WRB", "JJ", "ADJP"])],
        "WHADVP" => &[(SearchDir::Right, &["CC", "WRB"])],
        "WHNP" => &[(
            SearchDir::Left,
            &["WDT", "WP", "WP$", "WHADJP", "WHPP", "WHNP"],
        )],
        "WHPP" => &[(SearchDir::Right, &["IN", "TO", "FW"])],
        "NP" => &[
            (
                SearchDir::RightDis,
                &["NN", "NNP", "NNPS", "NNS", "NX", "POS", "JJR"],
            ),
            (SearchDir::Left, &["NP"]),
            (SearchDir::RightDis, &["$", "ADJP", "PRN"]),
            (SearchDir::Right, &["CD"]),
            (SearchDir::RightDis, &["JJ", "JJS", "RB", "QP"]),
        ],
        "XS" => &[(SearchDir::Right, &["IN"])],
        _ => &[(SearchDir::Left, &[])],
    }
}
