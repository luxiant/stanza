//! Strongly typed AST for all 18 pure-Rust CoreNLP Ssurgeon graph editing operations.

// DD:DQ-180 — Models all 18 pure-Rust CoreNLP Ssurgeon graph/attribute/MWT edit operations as a #[non_exhaustive] enum.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::matcher::StringMatcher;

/// Insertion position specification for [`SsurgeonEdit::AddDep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AddPosition {
    /// Insert at the very beginning of the sentence (`-position -`).
    SentenceStart,
    /// Insert at the very end of the sentence (`-position +`, default).
    SentenceEnd,
    /// Insert immediately before the named node (`-position -nodeName`).
    BeforeNode(String),
    /// Insert immediately after the named node (`-position +nodeName`).
    AfterNode(String),
}

/// Split piece specification for [`SsurgeonEdit::SplitWord`].
#[derive(Debug, Clone)]
pub enum SplitPiece {
    /// Exact literal piece (`-exact`).
    Exact(String),
    /// Compiled regex piece whose capture groups concatenate into the piece text (`-regex`).
    Regex {
        /// Original regex source string.
        source: String,
        /// Compiled linear-time matcher.
        matcher: StringMatcher,
    },
}

/// Node prototype specification for [`SsurgeonEdit::AddNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AddNodePrototype {
    /// Surface form (`word`).
    pub word: String,
    /// Optional lemma (`lemma`).
    pub lemma: Option<String>,
    /// Optional XPOS (`POS` / `pos`).
    pub xpos: Option<String>,
    /// Optional UPOS (`cpos`).
    pub upos: Option<String>,
}

/// Strongly typed Ssurgeon graph rewrite operation covering all 18 pure-Rust CoreNLP commands.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum SsurgeonEdit {
    /// `addEdge -gov g -dep d -reln r [-weight w] [-edge e]`
    AddEdge {
        /// Governor node variable name.
        gov: String,
        /// Dependent node variable name.
        dep: String,
        /// Dependency relation label to add.
        reln: String,
        /// Edge weight (defaults to `0.0`).
        weight: f64,
        /// Optional newly named edge handle.
        edge_name: Option<String>,
    },
    /// `removeEdge [-gov g] [-dep d] [-reln r]`
    RemoveEdge {
        /// Optional governor node variable name.
        gov: Option<String>,
        /// Optional dependent node variable name.
        dep: Option<String>,
        /// Optional relation label filter.
        reln: Option<String>,
    },
    /// `removeNamedEdge -edge e`
    RemoveNamedEdge {
        /// Named edge handle to remove.
        edge: String,
    },
    /// `relabelNamedEdge -edge e -reln r`
    RelabelNamedEdge {
        /// Named edge handle to relabel.
        edge: String,
        /// Replacement dependency relation label.
        reln: String,
    },
    /// `reattachNamedEdge -edge e [-gov g] [-dep d]`
    ReattachNamedEdge {
        /// Named edge handle to reattach.
        edge: String,
        /// Optional replacement governor node variable name.
        gov: Option<String>,
        /// Optional replacement dependent node variable name.
        dep: Option<String>,
    },
    /// `killAllIncomingEdges -node n`
    KillAllIncomingEdges {
        /// Target node variable name.
        node: String,
    },
    /// `editNode -node n [-attr val ...] [-updateMorphoFeatures ...] [-removeMorphoFeatures ...] [-remove ...]`
    EditNode {
        /// Target node variable name.
        node: String,
        /// Attribute assignments keyed by canonical attribute name.
        attributes: BTreeMap<String, String>,
        /// Morphological feature key/value pairs to upsert.
        update_morpho_features: BTreeMap<String, String>,
        /// Attribute names to clear.
        remove_attributes: Vec<String>,
        /// Morphological feature keys to remove.
        remove_morpho_features: Vec<String>,
    },
    /// `addDep -gov g -reln r [-position pos] [-weight w] [-attr val ...]`
    AddDep {
        /// Governor node variable name.
        gov: String,
        /// Dependency relation label for the new arc.
        reln: String,
        /// Target insertion position in the sentence.
        position: AddPosition,
        /// Attributes assigned to the newly created word.
        attributes: BTreeMap<String, String>,
        /// Edge weight.
        weight: f64,
    },
    /// `addNode -nodearg "{word=... ...}" -name n`
    AddNode {
        /// Prototype word attributes.
        prototype: AddNodePrototype,
        /// Local variable name registered for subsequent edits in the same match.
        name: String,
    },
    /// `delete -node n` (`DeleteGraphFromNode`)
    DeleteGraphFromNode {
        /// Seed node variable name whose connected component is removed.
        node: String,
    },
    /// `deleteLeaf -node n`
    DeleteLeaf {
        /// Leaf node variable name to remove if it has no outgoing edges.
        node: String,
    },
    /// `killNonRooted` (also accepts alias `killNonRootedNodes`)
    KillNonRootedNodes,
    /// `setRoots n1 [n2 ...]`
    SetRoots {
        /// Ordered node variable names to become the graph roots.
        nodes: Vec<String>,
    },
    /// `combineMWT -node n1 -node n2 [...] [-word text]`
    CombineMwt {
        /// Consecutive node variable names to group into an MWT.
        nodes: Vec<String>,
        /// Optional MWT surface text (defaults to concatenating constituent texts).
        word: Option<String>,
    },
    /// `mergeNodes -node n1 -node n2 [...] [-attr val ...]`
    MergeNodes {
        /// Consecutive phrase node variable names to merge into one node.
        nodes: Vec<String>,
        /// Optional attribute overrides on the merged head node.
        attributes: BTreeMap<String, String>,
    },
    /// `setPhraseHead -node n1 -node n2 [...] -headIndex i -reln r [-weight w]`
    SetPhraseHead {
        /// Node variable names forming the phrase.
        nodes: Vec<String>,
        /// 0-based index into `nodes` selecting the new phrase head.
        head_index: usize,
        /// Dependency relation used to reattach the other phrase members to the new head.
        reln: String,
        /// Edge weight.
        weight: f64,
    },
    /// `splitWord -node n -headIndex i -reln r (-exact p1 -exact p2 | -regex r1 -regex r2) [-siblings bool] [-name ...] [-edge ...]`
    SplitWord {
        /// Target node variable name to split.
        node: String,
        /// Split piece definitions (at least 2).
        pieces: Vec<SplitPiece>,
        /// 0-based index of the piece that retains the original head role.
        head_index: usize,
        /// Dependency relation attaching non-head pieces.
        reln: String,
        /// If `true`, attach non-head pieces to the original governor(s) instead of the head piece.
        siblings: bool,
        /// Optional local node names indexed by 0-based piece index (`-name 0=a,1=b`).
        names: BTreeMap<usize, String>,
        /// Optional newly named edge handles indexed by 0-based piece index (`-edge 1=e1`).
        edge_names: BTreeMap<usize, String>,
    },
    /// `reindexGraph`
    ReindexGraph,
}
