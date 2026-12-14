//! Pure-Rust CoreNLP Tsurgeon operation DSL lexer, parser, script parser, and typed AST.

// DD:DQ-189 — Implements CoreNLP Tsurgeon parser for all 13 operations, conditionals, location specifiers, relabel forms, and E501 validation.
// DD:DQ-197 — Supports all 13 canonical TsurgeonParser.jjt operations, >0/>i/>-i/$+/$- locations, % script comments, and E501 rejection of >+i and empty rules.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::Tree;
use stanza_resf_infra::{Result, StanzaError};

use crate::matcher::{RegexFlags, StringMatcher};

const TSURGEON_ENGINE: &str = "tsurgeon";

/// Relative insertion or move target position inside a constituency tree (`TreeLocation.java`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TreeLocationKind {
    /// `$+` — immediately to the left of the anchor node (same parent, index `anchor_idx`).
    LeftSister,
    /// `$-` — immediately to the right of the anchor node (same parent, index `anchor_idx + 1`).
    RightSister,
    /// `>i` (`i >= 0`) — `i`-th child of the anchor node (`0` and `1` both insert at child index `0`,
    /// matching CoreNLP `TreeLocation` + `Tree.insertDtr`).
    ChildIndex(usize),
    /// `>-i` (`i >= 1`) — `i`-th child counting from the right of the anchor node (`len - (i - 1)`).
    ChildFromRight(usize),
}

// DD:DQ-263 — Marks TreeLocation #[non_exhaustive] for SemVer-safe Tsurgeon AST evolution.
/// Complete Tsurgeon insertion/move target location (`<relation> <target_node>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TreeLocation {
    /// Spatial relation relative to `target_node`.
    pub kind: TreeLocationKind,
    /// Name of the anchor node (bound by Tregex or created by an earlier Tsurgeon operation).
    pub target_node: String,
}

/// Piece of a regex-based `relabel` replacement template (`RelabelNode.java`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RelabelPiece {
    /// Literal text chunk (dollar signs already escaped for regex replacement).
    Literal(String),
    /// Regex capture group reference (`$0`, `$1`, ...).
    CaptureGroup(usize),
    /// Named node label substitution (`={nodeName}`).
    NodeLabel(String),
    /// Captured Tregex variable string substitution (`%{varName}`).
    VarString(String),
}

/// Compiled regular-expression replacement specification for `relabel /regex/replacement/`.
#[derive(Debug, Clone)]
pub struct RelabelRegex {
    pattern_source: String,
    replacement_source: String,
    pub(crate) matcher: StringMatcher,
    pub(crate) pieces: Vec<RelabelPiece>,
}

impl RelabelRegex {
    /// Returns the original regular expression source pattern.
    pub fn pattern_source(&self) -> &str {
        &self.pattern_source
    }

    /// Returns the original replacement template string.
    pub fn replacement_source(&self) -> &str {
        &self.replacement_source
    }
}

/// Label specification for a `relabel` operation (`RelabelNode.java`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum RelabelSpec {
    /// Fixed literal replacement label (identifier, `|...|`, or `/FIXED/`).
    Literal(String),
    /// Regular-expression replacement (`/regex/replacement/` supporting `$n`, `={node}`, `%{var}`).
    RegexReplace(RelabelRegex),
}

// DD:DQ-263 — Marks AuxiliaryTreeSpec #[non_exhaustive] for SemVer-safe Tsurgeon AST evolution.
/// Parsed auxiliary or literal subtree template used by `insert`, `replace`, `createSubtree`, and `adjoin*`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AuxiliaryTreeSpec {
    /// Parsed tree structure (with foot `@` and `=name` suffixes stripped and escapes resolved).
    pub tree: Tree,
    /// Child-index path to the unique foot node marked with `@`, if present.
    pub foot_path: Option<Vec<usize>>,
    /// Map of `=name` node names declared inside this template to their child-index paths.
    pub named_nodes: BTreeMap<String, Vec<usize>>,
}

/// Source payload for a `replace` operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ReplaceTarget {
    /// Replace with a deep copy of another named node (`replace old new`).
    Node(String),
    /// Replace with one or more literal trees (`replace old (T1 ...) [(T2 ...) ...]`).
    Trees(Vec<AuxiliaryTreeSpec>),
}

/// Source payload for an `insert` operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum InsertSource {
    /// Insert a deep copy of a named node (`insert node loc`).
    Node(String),
    /// Insert a newly instantiated literal tree (`insert (T ...) loc`).
    Tree(AuxiliaryTreeSpec),
}

/// Strongly typed AST for CoreNLP Tsurgeon editing operations (`TsurgeonParser.jjt`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum TsurgeonOperation {
    /// `delete <n1> [<n2> ...]` — removes each target node and its subtree.
    Delete {
        /// Target node names to delete.
        nodes: Vec<String>,
    },
    /// `prune <n1> [<n2> ...]` — deletes each target node and recursively prunes emptied ancestors.
    Prune {
        /// Target node names to prune.
        nodes: Vec<String>,
    },
    /// `excise <top> <bottom>` — removes nodes from `top` through `bottom`, lifting `bottom`'s children.
    Excise {
        /// Upper node name (must dominate or equal `bottom`).
        top: String,
        /// Lower node name whose children replace `top`.
        bottom: String,
    },
    /// `relabel <node> <spec>` — updates the label of `node`.
    Relabel {
        /// Target node name.
        node: String,
        /// Literal or regex-replacement specification.
        spec: RelabelSpec,
    },
    /// `replace <target> (<node> | <tree>+)` — replaces `target` with a node copy or tree(s).
    Replace {
        /// Target node name to be replaced.
        target: String,
        /// Replacement node or list of trees.
        replacement: ReplaceTarget,
    },
    /// `move <node> <location>` — detaches `node` and inserts it at `location`.
    Move {
        /// Node name to move.
        node: String,
        /// Destination location.
        location: TreeLocation,
    },
    /// `moveprune <node> <location>` — moves `node` to `location` and prunes its emptied former ancestors.
    MovePrune {
        /// Node name to move.
        node: String,
        /// Destination location.
        location: TreeLocation,
    },
    /// `insert (<node> | <tree>) <location>` — inserts a node copy or tree at `location`.
    Insert {
        /// Source node or tree.
        source: InsertSource,
        /// Destination location.
        location: TreeLocation,
    },
    /// `createSubtree <aux_tree_or_label> <start> [<end>]` — wraps sibling span `[start..=end]` under `aux_tree`.
    CreateSubtree {
        /// Wrapper label or auxiliary tree (must have a foot node if non-leaf).
        aux_tree: AuxiliaryTreeSpec,
        /// First child node name in the span.
        start_node: String,
        /// Optional second child node name in the span (defaults to `start_node`).
        end_node: Option<String>,
    },
    /// `adjoin <aux_tree@> <target>` — adjoins `aux_tree` at `target`, replacing `target` with `aux_tree`'s root.
    Adjoin {
        /// Auxiliary tree containing exactly one `@` foot leaf.
        aux_tree: AuxiliaryTreeSpec,
        /// Target node name.
        target_node: String,
    },
    /// `adjoinH <aux_tree@> <target>` — adjoins `aux_tree` while preserving `target` as the head root.
    AdjoinHead {
        /// Auxiliary tree containing exactly one `@` foot leaf.
        aux_tree: AuxiliaryTreeSpec,
        /// Target node name.
        target_node: String,
    },
    /// `adjoinF <aux_tree@> <target>` — adjoins `aux_tree` while preserving `target` as the foot node.
    AdjoinFoot {
        /// Auxiliary tree containing exactly one `@` foot leaf.
        aux_tree: AuxiliaryTreeSpec,
        /// Target node name.
        target_node: String,
    },
    /// `coindex <n1> [<n2> ...]` — appends a fresh `-N` PTB coindexation suffix to each target node.
    Coindex {
        /// Target node names to coindex together.
        nodes: Vec<String>,
    },
    /// `if [not] exists <node> <ops>` — conditionally executes `operations` based on node binding presence.
    IfExists {
        /// Tregex node name whose binding presence is tested.
        node: String,
        /// When `true`, executes if `node` is NOT bound (`if not exists`).
        negated: bool,
        /// Nested operations executed when the condition holds.
        operations: Vec<TsurgeonOperation>,
    },
    /// `[ <op1> ] [ <op2> ] ...` — sequential compound operation group.
    Sequence(Vec<TsurgeonOperation>),
}

// DD:DQ-263 — Marks TsurgeonRuleSpec #[non_exhaustive] while keeping TsurgeonRuleSpec::new as constructor.
/// Uncompiled input specification pairing one Tregex pattern with one or more Tsurgeon operation strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TsurgeonRuleSpec {
    /// Tregex pattern string used to match candidate subtrees.
    pub tregex: String,
    /// Ordered list of Tsurgeon operation strings applied on each match.
    pub operations: Vec<String>,
}

impl TsurgeonRuleSpec {
    /// Creates a new rule specification from a Tregex pattern and an iterator of operation strings.
    pub fn new<I, S>(tregex: impl Into<String>, operations: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tregex: tregex.into(),
            operations: operations.into_iter().map(Into::into).collect(),
        }
    }
}

/// Parses a CoreNLP Tsurgeon script (blank-line separated `(Tregex, Tsurgeon ops)` blocks with
/// `%` comments and `\%` escapes) into [`TsurgeonRuleSpec`] entries (`Tsurgeon.java:436-504`).
pub fn parse_tsurgeon_script(script: &str) -> Result<Vec<TsurgeonRuleSpec>> {
    let lines: Vec<&str> = script.lines().collect();
    let mut i = 0;
    let mut rules = Vec::new();

    while i < lines.len() {
        // Phase 1: accumulate Tregex lines until a blank line after real content.
        let mut tregex_buf = String::new();
        let mut rule_start_line = i + 1;
        while i < lines.len() {
            let raw = lines[i];
            if !tregex_buf.is_empty() && raw.trim().is_empty() {
                i += 1;
                break;
            }
            let cleaned = strip_percent_comment(raw);
            if !cleaned.trim().is_empty() {
                if tregex_buf.is_empty() {
                    rule_start_line = i + 1;
                }
                tregex_buf.push_str(&cleaned);
            }
            i += 1;
        }

        if tregex_buf.is_empty() {
            break;
        }

        // Phase 2: accumulate Tsurgeon operation lines until next blank line or EOF.
        let mut ops = Vec::new();
        while i < lines.len() {
            let raw = lines[i];
            if raw.trim().is_empty() {
                i += 1;
                break;
            }
            let cleaned = strip_percent_comment(raw);
            if !cleaned.trim().is_empty() {
                ops.push(cleaned.trim().to_string());
            }
            i += 1;
        }

        if ops.is_empty() {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(rule_start_line),
                "no Tsurgeon operations provided after Tregex pattern in script",
            ));
        }

        rules.push(TsurgeonRuleSpec {
            tregex: tregex_buf.trim().to_string(),
            operations: ops,
        });
    }

    if rules.is_empty() {
        return Err(StanzaError::query_parse(
            TSURGEON_ENGINE,
            Some(1),
            "empty Tsurgeon script",
        ));
    }

    Ok(rules)
}

fn strip_percent_comment(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() && chars[i + 1] == '%' {
            out.push('%');
            i += 2;
        } else if chars[i] == '%' {
            break;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Parses a single Tsurgeon operation string (which may contain `if [not] exists` or `[ ... ]` groups).
pub fn parse_tsurgeon_operation(input: &str) -> Result<TsurgeonOperation> {
    let mut cursor = OpCursor::new(input);
    cursor.skip_ws();
    if cursor.is_eof() {
        return Err(StanzaError::query_parse(
            TSURGEON_ENGINE,
            Some(1),
            "empty Tsurgeon operation",
        ));
    }
    let op = cursor.parse_root()?;
    cursor.skip_ws();
    if !cursor.is_eof() {
        return Err(StanzaError::query_parse(
            TSURGEON_ENGINE,
            Some(cursor.pos()),
            format!("unexpected trailing input '{}'", cursor.remaining()),
        ));
    }
    Ok(op)
}

struct OpCursor {
    chars: Vec<char>,
    idx: usize,
}

impl OpCursor {
    fn new(input: &str) -> Self {
        Self {
            chars: input.chars().collect(),
            idx: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.idx >= self.chars.len()
    }

    fn pos(&self) -> usize {
        self.idx + 1
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.idx).copied()
    }

    fn remaining(&self) -> String {
        self.chars[self.idx..].iter().collect()
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.idx += 1;
            } else {
                break;
            }
        }
    }

    fn is_end_of_op(&self) -> bool {
        self.is_eof() || matches!(self.peek(), Some(']'))
    }

    fn parse_root(&mut self) -> Result<TsurgeonOperation> {
        self.skip_ws();
        if self.peek() == Some('[') {
            let mut ops = Vec::new();
            while self.peek() == Some('[') {
                self.idx += 1;
                let inner = self.parse_root()?;
                self.skip_ws();
                if self.peek() != Some(']') {
                    return Err(StanzaError::query_parse(
                        TSURGEON_ENGINE,
                        Some(self.pos()),
                        "expected ']' closing grouped Tsurgeon operation",
                    ));
                }
                self.idx += 1;
                match inner {
                    TsurgeonOperation::Sequence(mut sub) => ops.append(&mut sub),
                    other => ops.push(other),
                }
                self.skip_ws();
            }
            return if ops.len() == 1 {
                // INVARIANT: `ops.len() == 1` guarantees `pop()` returns `Some`.
                Ok(ops.pop().expect("single grouped op"))
            } else {
                Ok(TsurgeonOperation::Sequence(ops))
            };
        }

        let kw_pos = self.pos();
        let kw = self.read_word()?;
        if kw == "if" {
            self.skip_ws();
            let next_pos = self.pos();
            let next_kw = self.read_word()?;
            let negated = if next_kw == "not" {
                self.skip_ws();
                let ex_pos = self.pos();
                let ex = self.read_word()?;
                if ex != "exists" {
                    return Err(StanzaError::query_parse(
                        TSURGEON_ENGINE,
                        Some(ex_pos),
                        format!("expected 'exists' after 'if not', found '{ex}'"),
                    ));
                }
                true
            } else if next_kw == "exists" {
                false
            } else {
                return Err(StanzaError::query_parse(
                    TSURGEON_ENGINE,
                    Some(next_pos),
                    format!("expected 'exists' or 'not exists' after 'if', found '{next_kw}'"),
                ));
            };
            self.skip_ws();
            let name = self.read_conditional_name()?;
            let body = self.parse_root()?;
            let operations = match body {
                TsurgeonOperation::Sequence(list) => list,
                single => vec![single],
            };
            return Ok(TsurgeonOperation::IfExists {
                node: name,
                negated,
                operations,
            });
        }

        self.parse_operation(&kw, kw_pos)
    }

    fn parse_operation(&mut self, kw: &str, kw_pos: usize) -> Result<TsurgeonOperation> {
        match kw {
            "delete" => {
                let nodes = self.read_node_name_list("delete")?;
                Ok(TsurgeonOperation::Delete { nodes })
            }
            "prune" => {
                let nodes = self.read_node_name_list("prune")?;
                Ok(TsurgeonOperation::Prune { nodes })
            }
            "coindex" => {
                let nodes = self.read_node_name_list("coindex")?;
                Ok(TsurgeonOperation::Coindex { nodes })
            }
            "excise" => {
                let top = self.read_node_name("top node for excise")?;
                let bottom = self.read_node_name("bottom node for excise")?;
                Ok(TsurgeonOperation::Excise { top, bottom })
            }
            "relabel" => {
                let node = self.read_node_name("target node for relabel")?;
                let spec = self.read_relabel_spec()?;
                Ok(TsurgeonOperation::Relabel { node, spec })
            }
            "move" => {
                let node = self.read_node_name("source node for move")?;
                let location = self.read_location()?;
                Ok(TsurgeonOperation::Move { node, location })
            }
            "moveprune" => {
                let node = self.read_node_name("source node for moveprune")?;
                let location = self.read_location()?;
                Ok(TsurgeonOperation::MovePrune { node, location })
            }
            "insert" => {
                self.skip_ws();
                let source = if self.peek() == Some('(') {
                    InsertSource::Tree(self.read_aux_tree(false)?)
                } else {
                    InsertSource::Node(self.read_node_name("source node for insert")?)
                };
                let location = self.read_location()?;
                Ok(TsurgeonOperation::Insert { source, location })
            }
            "replace" => {
                let target = self.read_node_name("target node for replace")?;
                self.skip_ws();
                if self.is_end_of_op() {
                    return Err(StanzaError::query_parse(
                        TSURGEON_ENGINE,
                        Some(self.pos()),
                        "expected replacement node or tree(s) after 'replace' target",
                    ));
                }
                if self.peek() == Some('(') {
                    let mut trees = Vec::new();
                    while !self.is_end_of_op() {
                        trees.push(self.read_aux_tree(false)?);
                        self.skip_ws();
                    }
                    Ok(TsurgeonOperation::Replace {
                        target,
                        replacement: ReplaceTarget::Trees(trees),
                    })
                } else {
                    let first_pos = self.pos();
                    let first = self.read_tree_or_ident_word()?;
                    self.skip_ws();
                    if self.is_end_of_op() && is_valid_node_ident(&first) {
                        Ok(TsurgeonOperation::Replace {
                            target,
                            replacement: ReplaceTarget::Node(first),
                        })
                    } else {
                        let mut trees =
                            vec![build_aux_tree_spec(Tree::leaf(first), false, first_pos)?];
                        while !self.is_end_of_op() {
                            trees.push(self.read_aux_tree(false)?);
                            self.skip_ws();
                        }
                        Ok(TsurgeonOperation::Replace {
                            target,
                            replacement: ReplaceTarget::Trees(trees),
                        })
                    }
                }
            }
            "createSubtree" => {
                let tree_pos = self.pos();
                let mut aux_tree = self.read_aux_tree(false)?;
                // CoreNLP CreateSubtreeNode.findFoot(): if no `@` foot was given,
                // a single leaf label becomes the foot; a multi-node tree without `@` is E501.
                if aux_tree.foot_path.is_none() {
                    if aux_tree.tree.is_leaf() {
                        aux_tree.foot_path = Some(Vec::new());
                    } else {
                        return Err(StanzaError::query_parse(
                            TSURGEON_ENGINE,
                            Some(tree_pos),
                            "multi-node auxiliary tree in 'createSubtree' must mark a foot leaf with '@'",
                        ));
                    }
                }
                let nodes = self.read_node_name_list("createSubtree")?;
                match nodes.len() {
                    1 => Ok(TsurgeonOperation::CreateSubtree {
                        aux_tree,
                        start_node: nodes[0].clone(),
                        end_node: None,
                    }),
                    2 => Ok(TsurgeonOperation::CreateSubtree {
                        aux_tree,
                        start_node: nodes[0].clone(),
                        end_node: Some(nodes[1].clone()),
                    }),
                    n => Err(StanzaError::query_parse(
                        TSURGEON_ENGINE,
                        Some(kw_pos),
                        format!("createSubtree expects 1 or 2 node arguments, got {n}"),
                    )),
                }
            }
            "adjoin" => {
                let aux_tree = self.read_aux_tree(true)?;
                let target_node = self.read_node_name("target node for adjoin")?;
                Ok(TsurgeonOperation::Adjoin {
                    aux_tree,
                    target_node,
                })
            }
            "adjoinH" => {
                let aux_tree = self.read_aux_tree(true)?;
                let target_node = self.read_node_name("target node for adjoinH")?;
                Ok(TsurgeonOperation::AdjoinHead {
                    aux_tree,
                    target_node,
                })
            }
            "adjoinF" => {
                let aux_tree = self.read_aux_tree(true)?;
                let target_node = self.read_node_name("target node for adjoinF")?;
                Ok(TsurgeonOperation::AdjoinFoot {
                    aux_tree,
                    target_node,
                })
            }
            _ => Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(kw_pos),
                format!("unknown Tsurgeon operation '{kw}'"),
            )),
        }
    }

    fn read_word(&mut self) -> Result<String> {
        self.skip_ws();
        let start_pos = self.pos();
        let start = self.idx;
        while let Some(c) = self.peek() {
            if c.is_whitespace() || matches!(c, '[' | ']' | '(' | ')') {
                break;
            }
            self.idx += 1;
        }
        if self.idx == start {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(start_pos),
                "expected Tsurgeon keyword or identifier",
            ));
        }
        Ok(self.chars[start..self.idx].iter().collect())
    }

    fn read_conditional_name(&mut self) -> Result<String> {
        self.skip_ws();
        let start_pos = self.pos();
        let start = self.idx;
        while let Some(c) = self.peek() {
            if c.is_whitespace() || matches!(c, '[' | ']' | '(' | ')' | ':') {
                break;
            }
            self.idx += 1;
        }
        if self.idx == start {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(start_pos),
                "expected node name after 'if [not] exists'",
            ));
        }
        Ok(self.chars[start..self.idx].iter().collect())
    }

    fn read_node_name(&mut self, desc: &str) -> Result<String> {
        self.skip_ws();
        let start_pos = self.pos();
        let word = self.read_word().map_err(|_| {
            StanzaError::query_parse(TSURGEON_ENGINE, Some(start_pos), format!("expected {desc}"))
        })?;
        if !is_valid_node_ident(&word) {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(start_pos),
                format!("invalid node name '{word}' for {desc}"),
            ));
        }
        Ok(word)
    }

    fn read_node_name_list(&mut self, op_name: &str) -> Result<Vec<String>> {
        let mut nodes = Vec::new();
        self.skip_ws();
        while !self.is_end_of_op() {
            nodes.push(self.read_node_name(&format!("node name for {op_name}"))?);
            self.skip_ws();
        }
        if nodes.is_empty() {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(self.pos()),
                format!("'{op_name}' requires at least one node argument"),
            ));
        }
        Ok(nodes)
    }

    fn read_location(&mut self) -> Result<TreeLocation> {
        self.skip_ws();
        let loc_pos = self.pos();
        let rel = self.read_word().map_err(|_| {
            StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(loc_pos),
                "expected Tsurgeon location specifier ('$+', '$-', '>i', or '>-i')",
            )
        })?;

        let kind = if rel == "$+" {
            TreeLocationKind::LeftSister
        } else if rel == "$-" {
            TreeLocationKind::RightSister
        } else if let Some(rest) = rel.strip_prefix(">+") {
            // DD:DQ-189 — Explicitly reject non-canonical `>+i` location syntax absent from CoreNLP TsurgeonParser.jjt.
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(loc_pos),
                format!(
                    "unsupported location specifier '>+{rest}'; use '>{rest}' instead of '>+{rest}'"
                ),
            ));
        } else if let Some(rest) = rel.strip_prefix(">-") {
            let idx = rest.parse::<usize>().map_err(|_| {
                StanzaError::query_parse(
                    TSURGEON_ENGINE,
                    Some(loc_pos),
                    format!("invalid negative child index location '{rel}'"),
                )
            })?;
            if idx == 0 {
                return Err(StanzaError::query_parse(
                    TSURGEON_ENGINE,
                    Some(loc_pos),
                    "child-from-right location '>-0' is invalid; use '>-1' for rightmost child",
                ));
            }
            TreeLocationKind::ChildFromRight(idx)
        } else if let Some(rest) = rel.strip_prefix('>') {
            let idx = rest.parse::<usize>().map_err(|_| {
                StanzaError::query_parse(
                    TSURGEON_ENGINE,
                    Some(loc_pos),
                    format!("invalid child index location '{rel}'"),
                )
            })?;
            TreeLocationKind::ChildIndex(idx)
        } else {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(loc_pos),
                format!("invalid Tsurgeon location specifier '{rel}'"),
            ));
        };

        let target_node = self.read_node_name("anchor node for location")?;
        Ok(TreeLocation { kind, target_node })
    }

    fn read_relabel_spec(&mut self) -> Result<RelabelSpec> {
        self.skip_ws();
        let start_pos = self.pos();
        match self.peek() {
            None | Some(']') => Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(start_pos),
                "expected new label or /regex/replacement/ for relabel",
            )),
            Some('|') => {
                // QUOTEX: `|...|` with `\|` and `\\` escapes.
                self.idx += 1;
                let mut out = String::new();
                let mut closed = false;
                while let Some(c) = self.peek() {
                    if c == '\\' && self.idx + 1 < self.chars.len() {
                        let next = self.chars[self.idx + 1];
                        if next == '|' || next == '\\' {
                            out.push(next);
                            self.idx += 2;
                            continue;
                        }
                    }
                    if c == '|' {
                        self.idx += 1;
                        closed = true;
                        break;
                    }
                    if c == '\n' || c == '\r' {
                        break;
                    }
                    out.push(c);
                    self.idx += 1;
                }
                if !closed {
                    return Err(StanzaError::query_parse(
                        TSURGEON_ENGINE,
                        Some(start_pos),
                        "unterminated pipe-quoted relabel string '|'",
                    ));
                }
                Ok(RelabelSpec::Literal(out))
            }
            Some('/') => {
                // Either fixed `/FIXED/` or general regex `/pattern/replacement/`.
                self.idx += 1;
                let pat = self.scan_slash_segment(start_pos, true)?;
                // If immediately followed by whitespace, ']', or EOF, this is `/FIXED/`.
                if self.is_end_of_op() || self.peek().is_some_and(char::is_whitespace) {
                    return Ok(RelabelSpec::Literal(remove_escape_slashes(&pat)));
                }
                let repl_raw = self.scan_relabel_replacement(start_pos)?;
                // Validate and compile the regex via StringMatcher (substring find / replace_all).
                let unescaped_pat = pat.replace("\\/", "/");
                let matcher = StringMatcher::regex(
                    TSURGEON_ENGINE,
                    &unescaped_pat,
                    RegexFlags::new().with_full_match(false),
                    Some(start_pos),
                )?;
                let pieces = parse_relabel_replacement_pieces(&repl_raw)?;
                Ok(RelabelSpec::RegexReplace(RelabelRegex {
                    pattern_source: unescaped_pat,
                    replacement_source: repl_raw,
                    matcher,
                    pieces,
                }))
            }
            Some(_) => {
                let lit = self.read_word()?;
                Ok(RelabelSpec::Literal(lit))
            }
        }
    }

    /// Scans characters after an opening `/` up to the next unescaped `/`.
    fn scan_slash_segment(&mut self, open_pos: usize, preserve_escapes: bool) -> Result<String> {
        let mut out = String::new();
        while let Some(c) = self.peek() {
            if c == '\\' && self.idx + 1 < self.chars.len() {
                let next = self.chars[self.idx + 1];
                if preserve_escapes {
                    out.push(c);
                    out.push(next);
                } else {
                    out.push(next);
                }
                self.idx += 2;
                continue;
            }
            if c == '/' {
                self.idx += 1;
                return Ok(out);
            }
            if c == '\n' || c == '\r' {
                break;
            }
            out.push(c);
            self.idx += 1;
        }
        Err(StanzaError::query_parse(
            TSURGEON_ENGINE,
            Some(open_pos),
            "unterminated '/' delimiter in relabel specification",
        ))
    }

    /// Scans the replacement segment of `/regex/replacement/` up to the closing unescaped `/`.
    fn scan_relabel_replacement(&mut self, open_pos: usize) -> Result<String> {
        let mut out = String::new();
        while let Some(c) = self.peek() {
            if c == '\\' && self.idx + 1 < self.chars.len() {
                let next = self.chars[self.idx + 1];
                out.push(c);
                out.push(next);
                self.idx += 2;
                continue;
            }
            if c == '/' {
                self.idx += 1;
                return Ok(out);
            }
            if c == '\n' || c == '\r' {
                break;
            }
            out.push(c);
            self.idx += 1;
        }
        Err(StanzaError::query_parse(
            TSURGEON_ENGINE,
            Some(open_pos),
            "unterminated regex replacement in relabel '/regex/replacement/'",
        ))
    }

    fn read_tree_or_ident_word(&mut self) -> Result<String> {
        self.skip_ws();
        let start_pos = self.pos();
        let start = self.idx;
        while let Some(c) = self.peek() {
            if c.is_whitespace() || matches!(c, '[' | ']' | '(' | ')') {
                break;
            }
            self.idx += 1;
        }
        if self.idx == start {
            return Err(StanzaError::query_parse(
                TSURGEON_ENGINE,
                Some(start_pos),
                "expected tree node label",
            ));
        }
        Ok(self.chars[start..self.idx].iter().collect())
    }

    fn read_aux_tree(&mut self, requires_foot: bool) -> Result<AuxiliaryTreeSpec> {
        self.skip_ws();
        let start_pos = self.pos();
        let raw_tree = self.parse_tree_node()?;
        build_aux_tree_spec(raw_tree, requires_foot, start_pos)
    }

    fn parse_tree_node(&mut self) -> Result<Tree> {
        self.skip_ws();
        let start_pos = self.pos();
        if self.peek() == Some('(') {
            self.idx += 1;
            let label_start = self.idx;
            while let Some(c) = self.peek() {
                if c.is_whitespace() || matches!(c, '(' | ')') {
                    break;
                }
                self.idx += 1;
            }
            let label: String = self.chars[label_start..self.idx].iter().collect();
            if label.is_empty() {
                return Err(StanzaError::query_parse(
                    TSURGEON_ENGINE,
                    Some(start_pos),
                    "missing label after '(' in Tsurgeon tree literal",
                ));
            }
            let mut children = Vec::new();
            loop {
                self.skip_ws();
                match self.peek() {
                    Some(')') => {
                        self.idx += 1;
                        break;
                    }
                    None => {
                        return Err(StanzaError::query_parse(
                            TSURGEON_ENGINE,
                            Some(start_pos),
                            "unclosed '(' in Tsurgeon tree literal",
                        ));
                    }
                    Some(_) => {
                        children.push(self.parse_tree_node()?);
                    }
                }
            }
            Ok(Tree::new(label, children))
        } else {
            let label = self.read_tree_or_ident_word()?;
            Ok(Tree::leaf(label))
        }
    }
}

fn is_valid_node_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if first.is_ascii_digit()
        || matches!(
            first,
            '(' | ')'
                | '/'
                | '|'
                | '@'
                | '!'
                | '#'
                | '%'
                | '&'
                | '='
                | '?'
                | '['
                | ']'
                | '>'
                | '<'
                | '~'
                | '_'
                | '.'
                | ','
                | '$'
                | ':'
                | '{'
                | '}'
                | ';'
        )
    {
        return false;
    }
    chars.all(|c| {
        !c.is_whitespace()
            && !matches!(
                c,
                '(' | ')'
                    | '/'
                    | '@'
                    | '!'
                    | '#'
                    | '%'
                    | '&'
                    | '='
                    | '?'
                    | '['
                    | ']'
                    | '>'
                    | '<'
                    | '~'
                    | '.'
                    | ','
                    | '$'
                    | ':'
                    | ';'
                    | '}'
            )
    })
}

/// CoreNLP `RelabelNode.removeEscapeSlashes`.
fn remove_escape_slashes(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut last_is_bs = false;
    for (i, &ch) in chars.iter().enumerate() {
        if ch == '\\' {
            if last_is_bs || i + 1 == len {
                out.push(ch);
                last_is_bs = false;
            } else {
                last_is_bs = true;
            }
        } else {
            out.push(ch);
            last_is_bs = false;
        }
    }
    out
}

/// Parses the replacement half of `/regex/replacement/` into [`RelabelPiece`] items.
fn parse_relabel_replacement_pieces(raw: &str) -> Result<Vec<RelabelPiece>> {
    let chars: Vec<char> = raw.chars().collect();
    let len = chars.len();
    let mut pieces = Vec::new();
    let mut lit_buf = String::new();
    let mut i = 0;

    let flush_lit = |buf: &mut String, out: &mut Vec<RelabelPiece>| {
        if !buf.is_empty() {
            out.push(RelabelPiece::Literal(std::mem::take(buf)));
        }
    };

    while i < len {
        let ch = chars[i];
        if ch == '\\' && i + 1 < len {
            let next = chars[i + 1];
            lit_buf.push(next);
            i += 2;
            continue;
        }
        if (ch == '=' || ch == '%') && i + 1 < len && chars[i + 1] == '{' {
            let mut j = i + 2;
            while j < len && chars[j] != '}' {
                j += 1;
            }
            if j < len && j > i + 2 {
                let name: String = chars[(i + 2)..j].iter().collect();
                if name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    flush_lit(&mut lit_buf, &mut pieces);
                    if ch == '=' {
                        pieces.push(RelabelPiece::NodeLabel(name));
                    } else {
                        pieces.push(RelabelPiece::VarString(name));
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        if ch == '$' && i + 1 < len && chars[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < len && chars[j].is_ascii_digit() {
                j += 1;
            }
            let num_str: String = chars[(i + 1)..j].iter().collect();
            let gnum = num_str.parse::<usize>().map_err(|_| {
                StanzaError::query_parse(
                    TSURGEON_ENGINE,
                    None,
                    format!("invalid regex capture group '${num_str}' in relabel replacement"),
                )
            })?;
            flush_lit(&mut lit_buf, &mut pieces);
            pieces.push(RelabelPiece::CaptureGroup(gnum));
            i = j;
            continue;
        }
        lit_buf.push(ch);
        i += 1;
    }

    flush_lit(&mut lit_buf, &mut pieces);
    Ok(pieces)
}

/// Processes foot `@` marker, `=name` node declarations, and `\\` escapes inside an auxiliary tree.
fn build_aux_tree_spec(
    mut tree: Tree,
    requires_foot: bool,
    pos: usize,
) -> Result<AuxiliaryTreeSpec> {
    let mut foot_path: Option<Vec<usize>> = None;
    let mut current_path = Vec::new();
    find_and_strip_foot(&mut tree, &mut current_path, &mut foot_path, pos)?;

    if requires_foot && foot_path.is_none() {
        return Err(StanzaError::query_parse(
            TSURGEON_ENGINE,
            Some(pos),
            "auxiliary tree requires exactly one foot leaf ending with '@'",
        ));
    }

    let mut named_nodes = BTreeMap::new();
    current_path.clear();
    extract_aux_names_and_unescape(&mut tree, &mut current_path, &mut named_nodes);

    Ok(AuxiliaryTreeSpec {
        tree,
        foot_path,
        named_nodes,
    })
}

fn find_and_strip_foot(
    node: &mut Tree,
    path: &mut Vec<usize>,
    foot_path: &mut Option<Vec<usize>>,
    pos: usize,
) -> Result<()> {
    if node.is_leaf() {
        let label = node.label().to_string();
        if has_unescaped_trailing_at(&label) {
            if foot_path.is_some() {
                return Err(StanzaError::query_parse(
                    TSURGEON_ENGINE,
                    Some(pos),
                    "auxiliary tree contains more than one foot node ('@')",
                ));
            }
            let stripped = &label[..label.len() - 1];
            node.set_label(stripped.to_string());
            *foot_path = Some(path.clone());
        } else if label.contains("\\@") {
            node.set_label(label.replace("\\@", "@"));
        }
        return Ok(());
    }

    let num_children = node.children().len();
    for idx in 0..num_children {
        path.push(idx);
        find_and_strip_foot(&mut node.children_mut()[idx], path, foot_path, pos)?;
        path.pop();
    }
    let label = node.label().to_string();
    if label.contains("\\@") {
        node.set_label(label.replace("\\@", "@"));
    }
    Ok(())
}

fn has_unescaped_trailing_at(s: &str) -> bool {
    if !s.ends_with('@') {
        return false;
    }
    let mut backslashes = 0usize;
    for ch in s[..s.len() - 1].chars().rev() {
        if ch == '\\' {
            backslashes += 1;
        } else {
            break;
        }
    }
    backslashes.is_multiple_of(2)
}

fn extract_aux_names_and_unescape(
    node: &mut Tree,
    path: &mut Vec<usize>,
    named_nodes: &mut BTreeMap<String, Vec<usize>>,
) {
    let label = node.label().to_string();
    if let Some((prefix, name)) = split_unescaped_node_name(&label) {
        named_nodes.insert(name, path.clone());
        node.set_label(unescape_backslashes(&prefix));
    } else {
        node.set_label(unescape_backslashes(&label));
    }

    let num_children = node.children().len();
    for idx in 0..num_children {
        path.push(idx);
        extract_aux_names_and_unescape(&mut node.children_mut()[idx], path, named_nodes);
        path.pop();
    }
}

/// Splits `label=name` at the last unescaped `=` (matching `AuxiliaryTree.namePattern`).
fn split_unescaped_node_name(label: &str) -> Option<(String, String)> {
    let eq_idx = label.rfind('=')?;
    if eq_idx + 1 >= label.len() {
        return None;
    }
    let mut backslashes = 0usize;
    for ch in label[..eq_idx].chars().rev() {
        if ch == '\\' {
            backslashes += 1;
        } else {
            break;
        }
    }
    if backslashes % 2 == 1 {
        return None;
    }
    let prefix = label[..eq_idx].to_string();
    let name = label[(eq_idx + 1)..].to_string();
    Some((prefix, name))
}

fn unescape_backslashes(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            out.push(chars[i + 1]);
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}
