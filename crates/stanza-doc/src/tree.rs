//! Constituency parse tree (`Tree`) and pure-`std` Penn Treebank (PTB) S-expression codec.
//!
//! Provides a single-ownership, `Send + Sync` constituency tree representation
//! decoupled from parser transition logic (`stanza-resf-models`), tree transformation
//! engines (`stanza-resf-query`), and treebank evaluation scripts (`stanza-resf-training`).

// DD:DQ-21 — Maintains Send + Sync value semantics without external concrete types in public APIs.
// DD:DQ-33 — Places single-ownership Tree in layer-2 stanza-resf-doc and delegates models/query/eval upward.
// DD:DQ-34 — Implements a pure-std PTB S-expression codec reporting 1-indexed line/column E103 errors.
// DD:DQ-35 — Supports Sentence.constituency synchronization with # constituency comment escaping.
// DD:DQ-44 — Fixes PTB implicit ROOT wrapping, leaf-only paren unescaping, no-trailing-newline pretty_print, and 6 pure Tree helpers.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

/// Functional-tag delimiters stripped by [`Tree::simplify_labels`].
const FUNCTIONAL_TAG_DELIMITERS: [char; 4] = ['-', '=', '#', '*'];

/// Empty-element leaf tokens removed by [`Tree::prune_none`] (e.g., VLSP traces).
const WORDS_TO_PRUNE: [&str; 3] = ["*E*", "*T*", "*O*"];

/// Escape token used inside CoNLL-U `# constituency` comments for embedded newlines.
pub(crate) const CONSTITUENCY_NEWLINE_ESCAPE: &str = "*NL*";

// DD:DQ-269 — Adds 4-part Rustdoc and offline PTB doctest to Tree.
/// Single-ownership Penn Treebank (PTB) constituency parse tree node.
///
/// A leaf node has no children (`children().is_empty()`). A preterminal node
/// (part-of-speech tag over a surface word) has exactly one child that is a leaf.
///
/// # Errors
///
/// PTB parsing entry points return [`StanzaError::Tree`] (`E103`) on unbalanced parentheses
/// or empty bracket expressions.
///
/// # Thread Safety
///
/// `Tree` is an owned `Send + Sync` value type with no parent back-pointers.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Corresponds to `stanza.models.constituency.parse_tree.Tree`, moved into layer 2 so document
/// serialization, query engines, models, and evaluators share a single type without circular
/// imports or Java CoreNLP coupling.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::Tree;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let tree = Tree::from_ptb_str("(ROOT (S (NP (NNS Cats)) (VP (VBP sleep))))")?;
/// assert_eq!(tree.label(), "ROOT");
/// assert_eq!(tree.leaf_labels(), vec!["Cats", "sleep"]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tree {
    label: String,
    children: Vec<Tree>,
}

impl Tree {
    /// Constructs a new [`Tree`] node with the given `label` and `children`.
    pub fn new(label: impl Into<String>, children: Vec<Tree>) -> Self {
        Self {
            label: label.into(),
            children,
        }
    }

    /// Constructs a leaf [`Tree`] node with no children.
    pub fn leaf(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            children: Vec::new(),
        }
    }

    /// Constructs a preterminal [`Tree`] node wrapping a single leaf `word`.
    pub fn preterminal(tag: impl Into<String>, word: impl Into<String>) -> Self {
        Self {
            label: tag.into(),
            children: vec![Self::leaf(word)],
        }
    }

    /// Returns this node's label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Updates this node's label.
    pub fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }

    /// Returns the direct child nodes of this tree node.
    pub fn children(&self) -> &[Tree] {
        &self.children
    }

    /// Returns a mutable reference to this node's child vector.
    pub fn children_mut(&mut self) -> &mut Vec<Tree> {
        &mut self.children
    }

    /// Returns `true` if this node is a leaf (has no children).
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// Returns `true` if this node is a preterminal (has exactly one child, which is a leaf).
    pub fn is_preterminal(&self) -> bool {
        self.children.len() == 1 && self.children[0].is_leaf()
    }

    /// Returns `true` if every leaf in this tree sits directly under a preterminal node.
    pub fn all_leaves_are_preterminals(&self) -> bool {
        if self.is_leaf() {
            return false;
        }
        if self.is_preterminal() {
            return true;
        }
        self.children.iter().all(Self::all_leaves_are_preterminals)
    }

    /// Returns all preterminal nodes in left-to-right preorder.
    pub fn preterminals(&self) -> Vec<&Tree> {
        let mut out = Vec::new();
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            if node.is_preterminal() {
                out.push(node);
            } else if !node.is_leaf() {
                for child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        out
    }

    /// Returns the labels of all leaf nodes in left-to-right order.
    pub fn leaf_labels(&self) -> Vec<&str> {
        let mut out = Vec::new();
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            if node.is_leaf() {
                out.push(node.label.as_str());
            } else {
                for child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        out
    }

    /// Returns the total number of leaves in this tree.
    pub fn num_leaves(&self) -> usize {
        let mut count = 0;
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            if node.is_leaf() {
                count += 1;
            } else {
                for child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        count
    }

    /// Returns the height of the tree (`0` for a leaf, `1` for a preterminal).
    pub fn depth(&self) -> usize {
        if self.children.is_empty() {
            return 0;
        }
        1 + self
            .children
            .iter()
            .fold(0, |acc, child| acc.max(child.depth()))
    }

    /// Returns the maximum length of any consecutive unary constituent chain in this tree.
    pub fn count_unary_depth(&self) -> usize {
        if self.is_preterminal() || self.is_leaf() {
            return 0;
        }
        if self.children.len() == 1 {
            let mut current = self;
            let mut score = 0;
            while !current.is_preterminal() && !current.is_leaf() && current.children.len() == 1 {
                score += 1;
                current = &current.children[0];
            }
            let child_score = current
                .children
                .iter()
                .fold(0, |acc, tc| acc.max(tc.count_unary_depth()));
            return score.max(child_score);
        }
        self.children
            .iter()
            .fold(0, |acc, child| acc.max(child.count_unary_depth()))
    }

    /// Visits every node in this tree in left-to-right preorder.
    pub fn visit_preorder<F>(&self, mut visitor: F)
    where
        F: FnMut(&Tree),
    {
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            visitor(node);
            for child in node.children.iter().rev() {
                stack.push(child);
            }
        }
    }

    /// Returns a copy of this tree with functional suffixes (`-`, `=`, `#`, `*`) stripped
    /// from non-leaf labels, preserving leaves, single-character tags, `-LRB-`, and `-RRB-`.
    pub fn simplify_labels(&self) -> Tree {
        let new_label = if !self.is_leaf()
            && self.label.len() > 1
            && self.label != "-LRB-"
            && self.label != "-RRB-"
        {
            self.label
                .split(FUNCTIONAL_TAG_DELIMITERS)
                .next()
                .unwrap_or(&self.label)
                .to_string()
        } else {
            self.label.clone()
        };
        let new_children = self.children.iter().map(Self::simplify_labels).collect();
        Tree::new(new_label, new_children)
    }

    /// Returns a copy of this tree with `-NONE-` preterminals, trace leaves
    /// (`*E*`, `*T*`, `*O*`), and any internal nodes emptied by pruning removed.
    ///
    /// Returns `None` if the entire tree is pruned away.
    pub fn prune_none(&self) -> Option<Tree> {
        if self.is_leaf() {
            return Some(Tree::leaf(self.label.clone()));
        }
        if self.is_preterminal() {
            if self.label == "-NONE-" || WORDS_TO_PRUNE.contains(&self.children[0].label.as_str()) {
                return None;
            }
            return Some(Tree::preterminal(
                self.label.clone(),
                self.children[0].label.clone(),
            ));
        }
        let new_children: Vec<Tree> = self.children.iter().filter_map(Self::prune_none).collect();
        if new_children.is_empty() {
            None
        } else {
            Some(Tree::new(self.label.clone(), new_children))
        }
    }

    /// Returns a mirror-reversed copy of this tree with child order flipped at every level.
    pub fn reverse(&self) -> Tree {
        if self.is_leaf() {
            return Tree::leaf(self.label.clone());
        }
        let new_children = self.children.iter().rev().map(Self::reverse).collect();
        Tree::new(self.label.clone(), new_children)
    }

    /// Returns a copy of this tree with internal constituent labels remapped via `label_map`.
    ///
    /// Preterminal tags and leaf labels are left unchanged, matching upstream Stanza.
    pub fn remap_constituent_labels(&self, label_map: &BTreeMap<String, String>) -> Tree {
        if self.is_leaf() {
            return Tree::leaf(self.label.clone());
        }
        if self.is_preterminal() {
            return Tree::preterminal(self.label.clone(), self.children[0].label.clone());
        }
        let new_label = label_map
            .get(&self.label)
            .cloned()
            .unwrap_or_else(|| self.label.clone());
        let new_children = self
            .children
            .iter()
            .map(|child| child.remap_constituent_labels(label_map))
            .collect();
        Tree::new(new_label, new_children)
    }

    /// Returns a copy of this tree with leaf word labels remapped via `word_map`.
    pub fn remap_words(&self, word_map: &BTreeMap<String, String>) -> Tree {
        if self.is_leaf() {
            let new_label = word_map
                .get(&self.label)
                .cloned()
                .unwrap_or_else(|| self.label.clone());
            return Tree::leaf(new_label);
        }
        let new_children = self
            .children
            .iter()
            .map(|child| child.remap_words(word_map))
            .collect();
        Tree::new(self.label.clone(), new_children)
    }

    /// Returns a new tree whose leaf labels are replaced in left-to-right order by `words`.
    ///
    /// Returns [`StanzaError::Tree`] (`E103`) if the iterator yields fewer or more words
    /// than the number of leaves in this tree.
    pub fn replace_words<I, S>(&self, words: I) -> Result<Tree>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut iter = words.into_iter();
        let replaced = replace_words_inner(self, &mut iter)?;
        if iter.next().is_some() {
            return Err(StanzaError::tree(
                None,
                None,
                "too many words provided for tree leaf replacement",
            ));
        }
        Ok(replaced)
    }

    /// Returns a new tree whose preterminal labels are replaced in left-to-right order by `tags`.
    ///
    /// Returns [`StanzaError::Tree`] (`E103`) if called on a leaf, if the tree contains a
    /// bare leaf child under a non-preterminal node, or if the tag count does not match.
    pub fn replace_tags<I, S>(&self, tags: I) -> Result<Tree>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if self.is_leaf() {
            return Err(StanzaError::tree(
                None,
                None,
                "cannot call replace_tags on a leaf node",
            ));
        }
        let mut iter = tags.into_iter();
        let replaced = replace_tags_inner(self, &mut iter)?;
        if iter.next().is_some() {
            return Err(StanzaError::tree(
                None,
                None,
                "too many tags provided for tree preterminal replacement",
            ));
        }
        Ok(replaced)
    }

    /// Parses a single Penn Treebank (PTB) S-expression string into a [`Tree`].
    ///
    /// Implicitly wraps outermost unlabeled double-parenthesis trees such as
    /// `((S (NP ...)))` under a `"ROOT"` node, unescapes `-LRB-`/`-RRB-` on
    /// leaf text only, and returns [`StanzaError::Tree`] (`E103`) with 1-indexed
    /// line and column coordinates on syntax errors or trailing tokens.
    pub fn from_ptb_str(input: &str) -> Result<Tree> {
        let mut lexer = PtbLexer::new(input);
        let Some(first) = lexer.next_token() else {
            return Err(StanzaError::tree(Some(1), Some(1), "empty PTB tree input"));
        };
        let tree = match first {
            PtbToken::OpenParen { line, col } => parse_single_tree(&mut lexer, line, col)?,
            PtbToken::CloseParen { line, col } => {
                return Err(StanzaError::tree(
                    Some(line),
                    Some(col),
                    "unexpected closing parenthesis before tree start",
                ));
            }
            PtbToken::Atom { text, line, col } => {
                return Err(StanzaError::tree(
                    Some(line),
                    Some(col),
                    format!("unexpected token '{text}' outside parentheses"),
                ));
            }
        };
        if let Some(extra) = lexer.next_token() {
            let (line, col, desc) = match extra {
                PtbToken::OpenParen { line, col } => (line, col, "'('".to_string()),
                PtbToken::CloseParen { line, col } => (line, col, "')'".to_string()),
                PtbToken::Atom { text, line, col } => (line, col, format!("'{text}'")),
            };
            return Err(StanzaError::tree(
                Some(line),
                Some(col),
                format!("unexpected trailing token {desc} after root tree"),
            ));
        }
        Ok(tree)
    }

    /// Parses zero or more consecutive Penn Treebank (PTB) S-expressions from `input`.
    pub fn parse_ptb_list(input: &str) -> Result<Vec<Tree>> {
        let mut lexer = PtbLexer::new(input);
        let mut trees = Vec::new();
        while let Some(token) = lexer.next_token() {
            match token {
                PtbToken::OpenParen { line, col } => {
                    trees.push(parse_single_tree(&mut lexer, line, col)?);
                }
                PtbToken::CloseParen { line, col } => {
                    return Err(StanzaError::tree(
                        Some(line),
                        Some(col),
                        "unexpected extra closing parenthesis",
                    ));
                }
                PtbToken::Atom { text, line, col } => {
                    return Err(StanzaError::tree(
                        Some(line),
                        Some(col),
                        format!("unexpected text '{text}' between trees"),
                    ));
                }
            }
        }
        Ok(trees)
    }

    /// Serializes this tree into canonical single-line PTB S-expression format.
    ///
    /// Escapes `(` as `-LRB-` and `)` as `-RRB-` across labels and leaves.
    pub fn to_ptb_string(&self) -> String {
        enum Frame<'a> {
            Node(&'a Tree),
            Text(&'static str),
        }

        let mut out = String::new();
        let mut stack = vec![Frame::Node(self)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Text(s) => out.push_str(s),
                Frame::Node(node) => {
                    if node.is_leaf() {
                        out.push_str(&escape_ptb_parens(&node.label));
                    } else {
                        out.push('(');
                        out.push_str(&escape_ptb_parens(&node.label));
                        stack.push(Frame::Text(")"));
                        for child in node.children.iter().rev() {
                            stack.push(Frame::Node(child));
                            stack.push(Frame::Text(" "));
                        }
                    }
                }
            }
        }
        out
    }

    /// Formats this tree across multiple lines using 2-space indentation,
    /// matching upstream Stanza's `Tree.pretty_print()` layout without a trailing newline.
    ///
    /// Preterminals and internal nodes whose direct children are all preterminals
    /// stay on a single line; consecutive closing parentheses attach to the end
    /// of the last descendant's line.
    pub fn pretty_print(&self) -> String {
        enum Item<'a> {
            Node(&'a Tree),
            CloseParen,
        }

        let mut out = String::new();
        let mut indent: usize = 0;
        let mut stack = vec![Item::Node(self)];

        while let Some(item) = stack.pop() {
            match item {
                Item::CloseParen => {
                    indent = indent.saturating_sub(1);
                    out.push(')');
                    while matches!(stack.last(), Some(Item::CloseParen)) {
                        stack.pop();
                        indent = indent.saturating_sub(1);
                        out.push(')');
                    }
                    if !stack.is_empty() {
                        out.push('\n');
                    }
                }
                Item::Node(node) if node.is_leaf() => {
                    push_indent(&mut out, indent);
                    out.push_str(&escape_ptb_parens(&node.label));
                    if !stack.is_empty() && !matches!(stack.last(), Some(Item::CloseParen)) {
                        out.push('\n');
                    }
                }
                Item::Node(node) if node.is_preterminal() => {
                    push_indent(&mut out, indent);
                    out.push('(');
                    out.push_str(&escape_ptb_parens(&node.label));
                    out.push(' ');
                    out.push_str(&escape_ptb_parens(&node.children[0].label));
                    out.push(')');
                    if !stack.is_empty() && !matches!(stack.last(), Some(Item::CloseParen)) {
                        out.push('\n');
                    }
                }
                Item::Node(node) if node.children.iter().all(Self::is_preterminal) => {
                    push_indent(&mut out, indent);
                    out.push('(');
                    out.push_str(&escape_ptb_parens(&node.label));
                    for child in &node.children {
                        out.push_str(" (");
                        out.push_str(&escape_ptb_parens(&child.label));
                        out.push(' ');
                        out.push_str(&escape_ptb_parens(&child.children[0].label));
                        out.push(')');
                    }
                    out.push(')');
                    if !stack.is_empty() && !matches!(stack.last(), Some(Item::CloseParen)) {
                        out.push('\n');
                    }
                }
                Item::Node(node) => {
                    push_indent(&mut out, indent);
                    out.push('(');
                    out.push_str(&escape_ptb_parens(&node.label));
                    out.push('\n');
                    stack.push(Item::CloseParen);
                    for child in node.children.iter().rev() {
                        stack.push(Item::Node(child));
                    }
                    indent += 1;
                }
            }
        }

        out
    }
}

impl fmt::Display for Tree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_ptb_string())
    }
}

impl FromStr for Tree {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        Self::from_ptb_str(s)
    }
}

/// Parses the value of a CoNLL-U `# constituency = ...` comment, unescaping `*NL*`.
pub(crate) fn parse_constituency_comment(value: &str) -> Result<Tree> {
    let unescaped = value.replace(CONSTITUENCY_NEWLINE_ESCAPE, "\n");
    Tree::from_ptb_str(&unescaped)
}

/// Formats a [`Tree`] as a single-line CoNLL-U `# constituency` comment value.
pub(crate) fn format_constituency_comment(tree: &Tree) -> String {
    tree.to_ptb_string()
        .replace('\n', CONSTITUENCY_NEWLINE_ESCAPE)
        .replace('\r', "")
}

fn push_indent(out: &mut String, level: usize) {
    for _ in 0..level {
        out.push_str("  ");
    }
}

fn escape_ptb_parens(text: &str) -> String {
    text.replace('(', "-LRB-").replace(')', "-RRB-")
}

fn unescape_ptb_leaf(text: &str) -> String {
    text.replace("-LRB-", "(").replace("-RRB-", ")")
}

fn replace_words_inner<I, S>(node: &Tree, iter: &mut I) -> Result<Tree>
where
    I: Iterator<Item = S>,
    S: Into<String>,
{
    if node.is_leaf() {
        let Some(word) = iter.next() else {
            return Err(StanzaError::tree(
                None,
                None,
                "not enough words provided to replace all leaves",
            ));
        };
        return Ok(Tree::leaf(word));
    }
    let mut new_children = Vec::with_capacity(node.children.len());
    for child in &node.children {
        new_children.push(replace_words_inner(child, iter)?);
    }
    Ok(Tree::new(node.label.clone(), new_children))
}

fn replace_tags_inner<I, S>(node: &Tree, iter: &mut I) -> Result<Tree>
where
    I: Iterator<Item = S>,
    S: Into<String>,
{
    if node.is_preterminal() {
        let Some(tag) = iter.next() else {
            return Err(StanzaError::tree(
                None,
                None,
                "not enough tags provided to replace all preterminals",
            ));
        };
        return Ok(Tree::preterminal(tag, node.children[0].label.clone()));
    }
    if node.is_leaf() {
        return Err(StanzaError::tree(
            None,
            None,
            format!(
                "encountered bare leaf '{}' without a preterminal",
                node.label
            ),
        ));
    }
    let mut new_children = Vec::with_capacity(node.children.len());
    for child in &node.children {
        new_children.push(replace_tags_inner(child, iter)?);
    }
    Ok(Tree::new(node.label.clone(), new_children))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PtbToken {
    OpenParen {
        line: usize,
        col: usize,
    },
    CloseParen {
        line: usize,
        col: usize,
    },
    Atom {
        text: String,
        line: usize,
        col: usize,
    },
}

struct PtbLexer<'a> {
    chars: std::str::Chars<'a>,
    peeked: Option<char>,
    line: usize,
    col: usize,
}

impl<'a> PtbLexer<'a> {
    fn new(input: &'a str) -> Self {
        let mut chars = input.chars();
        let peeked = chars.next();
        Self {
            chars,
            peeked,
            line: 1,
            col: 1,
        }
    }

    fn bump(&mut self) -> Option<char> {
        let current = self.peeked?;
        self.peeked = self.chars.next();
        if current == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(current)
    }

    fn next_token(&mut self) -> Option<PtbToken> {
        while let Some(ch) = self.peeked {
            if ch.is_whitespace() {
                self.bump();
            } else {
                break;
            }
        }
        let ch = self.peeked?;
        let line = self.line;
        let col = self.col;
        match ch {
            '(' => {
                self.bump();
                Some(PtbToken::OpenParen { line, col })
            }
            ')' => {
                self.bump();
                Some(PtbToken::CloseParen { line, col })
            }
            _ => {
                let mut text = String::new();
                while let Some(c) = self.peeked {
                    if c.is_whitespace() || c == '(' || c == ')' {
                        break;
                    }
                    text.push(c);
                    self.bump();
                }
                Some(PtbToken::Atom { text, line, col })
            }
        }
    }
}

struct ParseFrame {
    open_line: usize,
    open_col: usize,
    texts: Vec<(String, usize, usize)>,
    children: Vec<Tree>,
}

fn parse_single_tree(
    lexer: &mut PtbLexer<'_>,
    root_open_line: usize,
    root_open_col: usize,
) -> Result<Tree> {
    let mut stack = vec![ParseFrame {
        open_line: root_open_line,
        open_col: root_open_col,
        texts: Vec::new(),
        children: Vec::new(),
    }];

    while let Some(token) = lexer.next_token() {
        match token {
            PtbToken::OpenParen { line, col } => {
                if let Some(top) = stack.last()
                    && top.texts.len() > 1
                {
                    return Err(StanzaError::tree(
                        Some(line),
                        Some(col),
                        "node mixes text children with bracketed constituent children",
                    ));
                }
                stack.push(ParseFrame {
                    open_line: line,
                    open_col: col,
                    texts: Vec::new(),
                    children: Vec::new(),
                });
            }
            PtbToken::Atom { text, line, col } => {
                // INVARIANT: stack is always non-empty inside the parsing loop; returning pops the final frame.
                let top = stack.last_mut().expect("PTB parse stack must be non-empty");
                if !top.children.is_empty() {
                    return Err(StanzaError::tree(
                        Some(line),
                        Some(col),
                        format!("unexpected text '{text}' after bracketed child node"),
                    ));
                }
                top.texts.push((text, line, col));
            }
            PtbToken::CloseParen { .. } => {
                // INVARIANT: stack is always non-empty inside the parsing loop; returning pops the final frame.
                let frame = stack.pop().expect("PTB parse stack must be non-empty");
                let node = build_node_from_frame(frame, stack.is_empty())?;
                if let Some(parent) = stack.last_mut() {
                    parent.children.push(node);
                } else {
                    return Ok(node);
                }
            }
        }
    }

    Err(StanzaError::tree(
        Some(root_open_line),
        Some(root_open_col),
        "unclosed tree: missing closing parenthesis",
    ))
}

fn build_node_from_frame(frame: ParseFrame, is_outermost: bool) -> Result<Tree> {
    if frame.texts.is_empty() {
        if frame.children.is_empty() {
            return Err(StanzaError::tree(
                Some(frame.open_line),
                Some(frame.open_col),
                "empty parentheses are not allowed in PTB tree",
            ));
        }
        if is_outermost {
            // DD:DQ-44 — Implicitly wraps outermost unlabeled double-parenthesis trees under ROOT while rejecting empty ().
            return Ok(Tree::new("ROOT", frame.children));
        }
        return Err(StanzaError::tree(
            Some(frame.open_line),
            Some(frame.open_col),
            "missing label on non-root constituent node",
        ));
    }

    let mut texts = frame.texts.into_iter();
    // INVARIANT: frame.texts was checked to be non-empty immediately above.
    let (label, _, _) = texts.next().expect("frame.texts is non-empty");
    let rest: Vec<(String, usize, usize)> = texts.collect();

    if rest.is_empty() {
        return Ok(Tree::new(label, frame.children));
    }

    if !frame.children.is_empty() {
        let (_, line, col) = rest[0];
        return Err(StanzaError::tree(
            Some(line),
            Some(col),
            "node mixes text children with bracketed constituent children",
        ));
    }

    let raw_leaf = rest
        .into_iter()
        .map(|(piece, _, _)| piece)
        .collect::<Vec<_>>()
        .join(" ");
    let leaf_text = unescape_ptb_leaf(&raw_leaf);
    Ok(Tree::preterminal(label, leaf_text))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn tree_is_send_and_sync() {
        assert_send_sync::<Tree>();
    }

    #[test]
    fn ptb_parse_roundtrip_implicit_root_and_paren_escaping() {
        // Outermost unlabeled double-parenthesis wraps implicitly under ROOT.
        let implicit =
            Tree::from_ptb_str("((S (NP (DT The) (NN cat)) (VP (VBZ sleeps))))").unwrap();
        assert_eq!(implicit.label(), "ROOT");
        assert_eq!(implicit.leaf_labels(), vec!["The", "cat", "sleeps"]);
        assert_eq!(implicit.num_leaves(), 3);
        assert_eq!(implicit.depth(), 4);
        assert!(implicit.all_leaves_are_preterminals());
        assert_eq!(
            implicit.to_ptb_string(),
            "(ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps))))"
        );
        assert_eq!(implicit.to_string(), implicit.to_ptb_string());
        assert_eq!(implicit.to_ptb_string().parse::<Tree>().unwrap(), implicit);

        // -LRB- / -RRB- unescapes leaf text only while preserving preterminal tags.
        let parens =
            Tree::from_ptb_str("(ROOT (PRN (-LRB- -LRB-) (NN ok) (-RRB- -RRB-)))").unwrap();
        let preterms = parens.preterminals();
        assert_eq!(preterms[0].label(), "-LRB-");
        assert_eq!(preterms[0].children()[0].label(), "(");
        assert_eq!(preterms[2].label(), "-RRB-");
        assert_eq!(preterms[2].children()[0].label(), ")");
        assert_eq!(
            parens.to_ptb_string(),
            "(ROOT (PRN (-LRB- -LRB-) (NN ok) (-RRB- -RRB-)))"
        );

        // Multi-word leaves (e.g., Vietnamese tokens with spaces).
        let spaced = Tree::from_ptb_str("(ROOT (NP (NN New York)))").unwrap();
        assert_eq!(spaced.leaf_labels(), vec!["New York"]);
    }

    #[test]
    fn pretty_print_matches_upstream_indentation_without_trailing_newline() {
        let tree =
            Tree::from_ptb_str("(ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps))))").unwrap();
        let expected = "\
(ROOT
  (S
    (NP (DT The) (NN cat))
    (VP (VBZ sleeps))))";
        assert_eq!(tree.pretty_print(), expected);
        assert!(!tree.pretty_print().ends_with('\n'));
        assert_eq!(Tree::from_ptb_str(&tree.pretty_print()).unwrap(), tree);
    }

    #[test]
    fn parse_ptb_list_and_syntax_errors_report_e103_with_line_col() {
        let list_input = "(ROOT (S (NN a)))\n((NP (NN b) (NN c)))\n";
        let trees = Tree::parse_ptb_list(list_input).unwrap();
        assert_eq!(trees.len(), 2);
        assert_eq!(trees[0].leaf_labels(), vec!["a"]);
        assert_eq!(trees[1].label(), "ROOT");
        assert_eq!(trees[1].leaf_labels(), vec!["b", "c"]);

        // Empty parentheses rejected with E103.
        let empty = Tree::from_ptb_str("()").unwrap_err();
        assert_eq!(empty.code(), "E103");
        assert!(matches!(
            empty,
            StanzaError::Tree {
                line: Some(1),
                column: Some(1),
                ..
            }
        ));

        // Inner unlabeled node rejected with E103.
        let inner_unlabeled = Tree::from_ptb_str("(ROOT ((NP (NN a))))").unwrap_err();
        assert_eq!(inner_unlabeled.code(), "E103");
        assert!(matches!(
            inner_unlabeled,
            StanzaError::Tree {
                line: Some(1),
                column: Some(7),
                ..
            }
        ));

        // Unclosed tree reports opening line/col.
        let unclosed = Tree::from_ptb_str("\n  (ROOT (S (NN a))").unwrap_err();
        assert_eq!(unclosed.code(), "E103");
        assert!(matches!(
            unclosed,
            StanzaError::Tree {
                line: Some(2),
                column: Some(3),
                ..
            }
        ));

        // Trailing token after root rejected with exact position.
        let trailing = Tree::from_ptb_str("(ROOT (NN a))\n  (ROOT (NN b))").unwrap_err();
        assert_eq!(trailing.code(), "E103");
        assert!(matches!(
            trailing,
            StanzaError::Tree {
                line: Some(2),
                column: Some(3),
                ..
            }
        ));

        // Mixed text and bracketed children rejected.
        let mixed = Tree::from_ptb_str("(S (NP (NN a)) extra)").unwrap_err();
        assert_eq!(mixed.code(), "E103");
        assert!(matches!(
            mixed,
            StanzaError::Tree {
                line: Some(1),
                column: Some(16),
                ..
            }
        ));
    }

    #[test]
    fn tree_transformations_simplify_prune_reverse_remap_and_replace() {
        // simplify_labels: strips [-=#*] on non-leaves, preserves -LRB-/-RRB-, single-char tags, and leaves.
        let raw = Tree::from_ptb_str(
            "(ROOT (S-SBJ (NP=1 (-LRB- -LRB-) (NN-TMP well-known) (-RRB- -RRB-)) (ADJP*OC (JJ#2 good))))",
        )
        .unwrap();
        let simplified = raw.simplify_labels();
        assert_eq!(
            simplified.to_ptb_string(),
            "(ROOT (S (NP (-LRB- -LRB-) (NN well-known) (-RRB- -RRB-)) (ADJP (JJ good))))"
        );

        // prune_none: removes -NONE- preterminals, *E*/*T*/*O* leaves, and emptied internal nodes.
        let with_traces = Tree::from_ptb_str(
            "(ROOT (S (NP (-NONE- *T*-1)) (VP (VB run) (NP (NN *E*)) (NP (NN home)))))",
        )
        .unwrap();
        let pruned = with_traces.prune_none().unwrap();
        assert_eq!(
            pruned.to_ptb_string(),
            "(ROOT (S (VP (VB run) (NP (NN home)))))"
        );

        let all_pruned = Tree::from_ptb_str("(ROOT (S (NP (-NONE- *T*)) (PP (IN *O*))))").unwrap();
        assert_eq!(all_pruned.prune_none(), None);

        // reverse, remap_constituent_labels, remap_words, visit_preorder, count_unary_depth.
        let simple =
            Tree::from_ptb_str("(ROOT (S (NP (DT The) (NN cat)) (VP (VBZ runs))))").unwrap();
        assert_eq!(
            simple.reverse().to_ptb_string(),
            "(ROOT (S (VP (VBZ runs)) (NP (NN cat) (DT The))))"
        );
        assert_eq!(simple.count_unary_depth(), 1);
        let unary_chain = Tree::from_ptb_str("(ROOT (S (VP (VBZ runs))))").unwrap();
        assert_eq!(unary_chain.count_unary_depth(), 3);

        let mut const_map = BTreeMap::new();
        const_map.insert("NP".to_string(), "NOM".to_string());
        const_map.insert("DT".to_string(), "SHOULD_NOT_APPLY".to_string());
        assert_eq!(
            simple.remap_constituent_labels(&const_map).to_ptb_string(),
            "(ROOT (S (NOM (DT The) (NN cat)) (VP (VBZ runs))))"
        );

        let mut word_map = BTreeMap::new();
        word_map.insert("cat".to_string(), "dog".to_string());
        assert_eq!(
            simple.remap_words(&word_map).to_ptb_string(),
            "(ROOT (S (NP (DT The) (NN dog)) (VP (VBZ runs))))"
        );

        let mut visited = Vec::new();
        simple.visit_preorder(|n| visited.push(n.label().to_string()));
        assert_eq!(
            visited,
            vec![
                "ROOT", "S", "NP", "DT", "The", "NN", "cat", "VP", "VBZ", "runs"
            ]
        );

        // replace_words & replace_tags + count mismatch E103.
        let replaced_words = simple.replace_words(["A", "bird", "flies"]).unwrap();
        assert_eq!(replaced_words.leaf_labels(), vec!["A", "bird", "flies"]);
        assert_eq!(
            simple.replace_words(["only", "two"]).unwrap_err().code(),
            "E103"
        );
        assert_eq!(
            simple
                .replace_words(["one", "two", "three", "four"])
                .unwrap_err()
                .code(),
            "E103"
        );

        let replaced_tags = simple.replace_tags(["DET", "NOUN", "VERB"]).unwrap();
        let new_tags: Vec<&str> = replaced_tags
            .preterminals()
            .into_iter()
            .map(Tree::label)
            .collect();
        assert_eq!(new_tags, vec!["DET", "NOUN", "VERB"]);
        assert_eq!(simple.replace_tags(["DET"]).unwrap_err().code(), "E103");
        assert_eq!(
            Tree::leaf("x").replace_tags(["NN"]).unwrap_err().code(),
            "E103"
        );
    }
}
