//! Strongly-typed constituency parser transitions, transition schemes, and state machine
//! (`Transition`, `TransitionScheme`, `ParserState`, `DQ-161`, `STOP-0` ruling 1).
//!
//! Mirrors `stanza/models/constituency/{parse_transitions.py, transition_sequence.py, state.py}`
//! with all six upstream [`TransitionScheme`] variants, all five [`Transition`] operators,
//! exact `is_legal` / `too_many_unary_nodes` constraints, and strict `E406` rejection on
//! illegal transitions or incomplete finalization.

// DD:DQ-161 — Implements Transition, TransitionScheme, ParserState::legal_transitions, and strict E406 rejection on illegal or incomplete parses.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use stanza_doc::Tree;
use stanza_infra::{Result, StanzaError};

/// Upstream default limit on consecutive unary constituents (`base_model.py::UNARY_LIMIT`).
pub const DEFAULT_UNARY_LIMIT: usize = 4;

/// Transition ordering scheme controlling how constituency trees map to action sequences
/// (`stanza/models/constituency/parse_transitions.py::TransitionScheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum TransitionScheme {
    /// Top-down ordering where unary chains emit nested `Open`/`Close` pairs.
    TopDown,
    /// Top-down ordering where internal unary chains are fused into compound `Open` labels.
    TopDownCompound,
    /// Top-down ordering where unary chains emit a dedicated `CompoundUnary` action.
    TopDownUnary,
    /// In-order ordering where `Open` follows the first child (upstream default).
    #[default]
    InOrder,
    /// In-order ordering with compound `Open` labels, preterminal `CompoundUnary`, and `Finalize`.
    InOrderCompound,
    /// In-order ordering with `CompoundUnary` on both preterminals and internal nodes plus `Finalize`.
    InOrderUnary,
}

impl TransitionScheme {
    /// Returns the canonical uppercase upstream enum name.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::TopDown => "TOP_DOWN",
            Self::TopDownCompound => "TOP_DOWN_COMPOUND",
            Self::TopDownUnary => "TOP_DOWN_UNARY",
            Self::InOrder => "IN_ORDER",
            Self::InOrderCompound => "IN_ORDER_COMPOUND",
            Self::InOrderUnary => "IN_ORDER_UNARY",
        }
    }

    /// Returns the upstream short identifier (`"top"`, `"topc"`, `"topu"`, `"in"`, `"inc"`, `"inu"`).
    pub const fn short_name(&self) -> &'static str {
        match self {
            Self::TopDown => "top",
            Self::TopDownCompound => "topc",
            Self::TopDownUnary => "topu",
            Self::InOrder => "in",
            Self::InOrderCompound => "inc",
            Self::InOrderUnary => "inu",
        }
    }

    /// Returns `true` for the three top-down schemes (`TopDown`, `TopDownCompound`, `TopDownUnary`).
    pub const fn is_top_down(&self) -> bool {
        matches!(
            self,
            Self::TopDown | Self::TopDownCompound | Self::TopDownUnary
        )
    }

    /// Parses either the canonical enum name or short name (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "TOP_DOWN" | "TOP" => Ok(Self::TopDown),
            "TOP_DOWN_COMPOUND" | "TOPC" => Ok(Self::TopDownCompound),
            "TOP_DOWN_UNARY" | "TOPU" => Ok(Self::TopDownUnary),
            "IN_ORDER" | "IN" => Ok(Self::InOrder),
            "IN_ORDER_COMPOUND" | "INC" => Ok(Self::InOrderCompound),
            "IN_ORDER_UNARY" | "INU" => Ok(Self::InOrderUnary),
            other => Err(StanzaError::model(
                "constituency",
                format!("unsupported TransitionScheme '{other}'"),
            )),
        }
    }
}

/// Strongly-typed constituency shift-reduce transition operator.
///
/// Ordering matches Python Stanza (`parse_transitions.py::Transition.__lt__`): [`Transition::Shift`]
/// sorts first, followed by lexicographical order on [`Transition::to_repr`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Transition {
    /// Shifts the next preterminal from the word buffer onto the constituent stack.
    Shift,
    /// Opens a constituent (or compound unary chain of labels, outermost first) by pushing a dummy marker.
    OpenConstituent(Vec<String>),
    /// Closes the most recent open constituent, collecting its children into a new [`Tree`].
    CloseConstituent,
    /// Wraps the top constituent on the stack in one or more unary labels (outermost first).
    CompoundUnary(Vec<String>),
    /// Wraps the sole completed tree in a root label (`InOrderCompound` / `InOrderUnary`).
    Finalize(Vec<String>),
}

impl Transition {
    /// Constructs a single-label [`Transition::OpenConstituent`].
    pub fn open(label: impl Into<String>) -> Self {
        Self::OpenConstituent(vec![label.into()])
    }

    /// Constructs a multi-label [`Transition::OpenConstituent`] (outermost label first).
    pub fn open_compound<I, S>(labels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::OpenConstituent(labels.into_iter().map(Into::into).collect())
    }

    /// Constructs a [`Transition::CompoundUnary`] (outermost label first).
    pub fn unary<I, S>(labels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::CompoundUnary(labels.into_iter().map(Into::into).collect())
    }

    /// Constructs a [`Transition::Finalize`] root transition.
    pub fn finalize(label: impl Into<String>) -> Self {
        Self::Finalize(vec![label.into()])
    }

    /// Returns the change in open-constituent count caused by applying this transition.
    pub const fn delta_opens(&self) -> isize {
        match self {
            Self::OpenConstituent(_) => 1,
            Self::CloseConstituent => -1,
            Self::Shift | Self::CompoundUnary(_) | Self::Finalize(_) => 0,
        }
    }

    /// Returns the outermost label slice, if this transition carries labels.
    pub fn labels(&self) -> Option<&[String]> {
        match self {
            Self::OpenConstituent(labels)
            | Self::CompoundUnary(labels)
            | Self::Finalize(labels) => Some(labels.as_slice()),
            Self::Shift | Self::CloseConstituent => None,
        }
    }

    /// Formats this transition in Python Stanza's exact checkpoint `repr` syntax.
    pub fn to_repr(&self) -> String {
        match self {
            Self::Shift => "Shift".to_string(),
            Self::CloseConstituent => "CloseConstituent".to_string(),
            Self::OpenConstituent(labels) => {
                format!("OpenConstituent({})", format_python_tuple(labels))
            }
            Self::CompoundUnary(labels) => format!("CompoundUnary({})", labels.join(",")),
            Self::Finalize(labels) => format!("Finalize({})", labels.join(",")),
        }
    }

    /// Parses a checkpoint transition `repr` safely without executing arbitrary code.
    ///
    /// Supports both upstream Python `repr` formats (`OpenConstituent(('S',))`,
    /// `OpenConstituent(('S', 'VP'))`, `CompoundUnary(NP,S)`, `Finalize(ROOT)`) and
    /// tuple-quoted forms for `CompoundUnary`/`Finalize`.
    pub fn from_repr(desc: &str) -> Result<Self> {
        let trimmed = desc.trim();
        if trimmed == "Shift" {
            return Ok(Self::Shift);
        }
        if trimmed == "CloseConstituent" {
            return Ok(Self::CloseConstituent);
        }
        let Some((kind, rest)) = trimmed.split_once('(') else {
            return Err(StanzaError::model(
                "constituency",
                format!("unknown constituency transition repr '{trimmed}'"),
            ));
        };
        let Some(inner) = rest.strip_suffix(')') else {
            return Err(StanzaError::model(
                "constituency",
                format!("malformed constituency transition repr '{trimmed}': missing ')'"),
            ));
        };
        let labels = parse_transition_labels(kind, inner)?;
        if labels.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                format!("constituency transition '{trimmed}' must carry at least one label"),
            ));
        }
        match kind {
            "OpenConstituent" => Ok(Self::OpenConstituent(labels)),
            "CompoundUnary" => Ok(Self::CompoundUnary(labels)),
            "Finalize" => Ok(Self::Finalize(labels)),
            other => Err(StanzaError::model(
                "constituency",
                format!("unknown constituency transition kind '{other}'"),
            )),
        }
    }
}

impl fmt::Display for Transition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_repr())
    }
}

impl Ord for Transition {
    fn cmp(&self, other: &Self) -> Ordering {
        if self == other {
            return Ordering::Equal;
        }
        match (self, other) {
            (Self::Shift, _) => Ordering::Less,
            (_, Self::Shift) => Ordering::Greater,
            _ => self.to_repr().cmp(&other.to_repr()),
        }
    }
}

impl PartialOrd for Transition {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn format_python_tuple(labels: &[String]) -> String {
    let quoted: Vec<String> = labels.iter().map(|s| format_python_str(s)).collect();
    if quoted.len() == 1 {
        format!("({},)", quoted[0])
    } else {
        format!("({})", quoted.join(", "))
    }
}

fn format_python_str(s: &str) -> String {
    if !s.contains('\'') {
        format!("'{}'", s.replace('\\', "\\\\"))
    } else {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

fn parse_transition_labels(kind: &str, inner: &str) -> Result<Vec<String>> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    // Tuple form used by OpenConstituent(('S', 'VP')) or ('S',).
    if trimmed.starts_with('(') && trimmed.ends_with(')') {
        return parse_quoted_tuple(&trimmed[1..trimmed.len() - 1]);
    }
    // Single quoted string or comma-separated quoted strings.
    if trimmed.starts_with('\'') || trimmed.starts_with('"') {
        return parse_quoted_tuple(trimmed);
    }
    // Bare comma-separated labels used by CompoundUnary(NP,S) and Finalize(ROOT).
    if matches!(kind, "CompoundUnary" | "Finalize" | "OpenConstituent") {
        let labels: Vec<String> = trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        return Ok(labels);
    }
    Err(StanzaError::model(
        "constituency",
        format!("cannot parse labels '{trimmed}' for transition '{kind}'"),
    ))
}

fn parse_quoted_tuple(body: &str) -> Result<Vec<String>> {
    let mut labels = Vec::new();
    let mut chars = body.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() || ch == ',' {
            chars.next();
            continue;
        }
        if ch != '\'' && ch != '"' {
            return Err(StanzaError::model(
                "constituency",
                format!("unexpected character '{ch}' in transition label tuple '{body}'"),
            ));
        }
        let quote = ch;
        chars.next();
        let mut buf = String::new();
        let mut closed = false;
        while let Some(c) = chars.next() {
            if c == '\\' {
                let Some(escaped) = chars.next() else {
                    return Err(StanzaError::model(
                        "constituency",
                        format!("dangling escape in transition label tuple '{body}'"),
                    ));
                };
                buf.push(escaped);
            } else if c == quote {
                closed = true;
                break;
            } else {
                buf.push(c);
            }
        }
        if !closed {
            return Err(StanzaError::model(
                "constituency",
                format!("unterminated quote in transition label tuple '{body}'"),
            ));
        }
        labels.push(buf);
    }
    Ok(labels)
}

/// Element stored on [`ParserState`]'s constituent stack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StackItem {
    /// A completed or preterminal [`Tree`] node.
    Tree(Tree),
    /// A sentinel marker placed by [`Transition::OpenConstituent`] holding its label chain.
    Dummy(Vec<String>),
}

impl StackItem {
    /// Returns the underlying [`Tree`] if this item is not a [`StackItem::Dummy`].
    pub const fn as_tree(&self) -> Option<&Tree> {
        match self {
            Self::Tree(tree) => Some(tree),
            Self::Dummy(_) => None,
        }
    }

    /// Returns `true` if this item is a [`StackItem::Dummy`].
    pub const fn is_dummy(&self) -> bool {
        matches!(self, Self::Dummy(_))
    }
}

/// Returns `true` if `tree` starts with more than `unary_limit` consecutive single-child
/// nodes (`parse_transitions.py::too_many_unary_nodes`).
pub fn too_many_unary_nodes(tree: Option<&Tree>, unary_limit: usize) -> bool {
    let Some(mut current) = tree else {
        return false;
    };
    for _ in 0..=unary_limit {
        if current.children().len() != 1 {
            return false;
        }
        current = &current.children()[0];
    }
    true
}

/// Pure-Rust shift-reduce parser state machine tracking word buffer, constituent stack,
/// transition history, and exact upstream legality constraints (`DQ-161`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParserState {
    scheme: TransitionScheme,
    root_labels: Vec<String>,
    unary_limit: usize,
    reverse_sentence: bool,
    word_queue: Vec<Tree>,
    word_position: usize,
    constituents: Vec<StackItem>,
    transitions: Vec<Transition>,
    num_opens: usize,
}

impl ParserState {
    /// Initializes a [`ParserState`] from preterminal [`Tree`] nodes (`(TAG word)`).
    ///
    /// Returns [`StanzaError::Model`] (`E406`) if `preterminals` or `root_labels` is empty,
    /// or if any entry in `preterminals` is not a valid preterminal node.
    pub fn new(
        mut preterminals: Vec<Tree>,
        scheme: TransitionScheme,
        root_labels: Vec<String>,
        unary_limit: usize,
        reverse_sentence: bool,
    ) -> Result<Self> {
        if preterminals.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "ParserState requires at least one preterminal word",
            ));
        }
        if root_labels.is_empty() {
            return Err(StanzaError::model(
                "constituency",
                "ParserState requires at least one root label",
            ));
        }
        for pt in &preterminals {
            if !pt.is_preterminal() {
                return Err(StanzaError::model(
                    "constituency",
                    format!(
                        "ParserState input '{}' is not a valid preterminal node",
                        pt.to_ptb_string()
                    ),
                ));
            }
        }
        if reverse_sentence {
            preterminals.reverse();
        }
        Ok(Self {
            scheme,
            root_labels,
            unary_limit,
            reverse_sentence,
            word_queue: preterminals,
            word_position: 0,
            constituents: Vec::new(),
            transitions: Vec::new(),
            num_opens: 0,
        })
    }

    /// Convenience constructor from `(word, tag)` pairs.
    pub fn from_tagged_words(
        tagged_words: &[(String, String)],
        scheme: TransitionScheme,
        root_labels: Vec<String>,
        unary_limit: usize,
        reverse_sentence: bool,
    ) -> Result<Self> {
        let preterminals = tagged_words
            .iter()
            .map(|(word, tag)| Tree::preterminal(tag.as_str(), word.as_str()))
            .collect();
        Self::new(
            preterminals,
            scheme,
            root_labels,
            unary_limit,
            reverse_sentence,
        )
    }

    /// Returns the active [`TransitionScheme`].
    pub const fn scheme(&self) -> TransitionScheme {
        self.scheme
    }

    /// Returns the allowed root constituent labels.
    pub fn root_labels(&self) -> &[String] {
        &self.root_labels
    }

    /// Returns the consecutive unary chain limit.
    pub const fn unary_limit(&self) -> usize {
        self.unary_limit
    }

    /// Returns the total number of words in the input sentence.
    pub fn sentence_length(&self) -> usize {
        self.word_queue.len()
    }

    /// Returns the 0-based index of the next unshifted word in the buffer.
    pub const fn word_position(&self) -> usize {
        self.word_position
    }

    /// Returns the number of currently unclosed [`Transition::OpenConstituent`] markers.
    pub const fn num_opens(&self) -> usize {
        self.num_opens
    }

    /// Returns the constituent stack from bottom to top.
    pub fn constituents(&self) -> &[StackItem] {
        &self.constituents
    }

    /// Returns the executed transition history in chronological order.
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// Returns `true` when all input words have been shifted off the buffer.
    pub fn empty_word_queue(&self) -> bool {
        self.word_position == self.word_queue.len()
    }

    /// Returns `true` when no transitions have been executed yet.
    pub fn empty_transitions(&self) -> bool {
        self.transitions.is_empty()
    }

    /// Returns `true` when the constituent stack is empty.
    pub fn empty_constituents(&self) -> bool {
        self.constituents.is_empty()
    }

    /// Returns `true` when the constituent stack holds exactly one element.
    pub fn has_one_constituent(&self) -> bool {
        self.constituents.len() == 1
    }

    /// Returns `true` when parsing is complete (empty word buffer, single constituent on
    /// stack, and that constituent is a [`Tree`] whose label is in `root_labels`).
    pub fn is_finished(&self) -> bool {
        self.empty_word_queue()
            && self.has_one_constituent()
            && matches!(
                self.constituents.last(),
                Some(StackItem::Tree(tree)) if self.is_root_label(tree.label())
            )
    }

    /// Evaluates whether `transition` is legal in the current state, matching
    /// `stanza/models/constituency/parse_transitions.py::is_legal`.
    pub fn is_legal(&self, transition: &Transition) -> bool {
        if self.is_finished() {
            return false;
        }
        match transition {
            Transition::Shift => self.is_shift_legal(),
            Transition::OpenConstituent(labels) => self.is_open_legal(labels),
            Transition::CloseConstituent => self.is_close_legal(),
            Transition::CompoundUnary(labels) => self.is_compound_unary_legal(labels),
            Transition::Finalize(labels) => self.is_finalize_legal(labels),
        }
    }

    /// Filters `candidates` to the subset of transitions legal in the current state,
    /// preserving candidate order.
    pub fn legal_transitions<'a>(&self, candidates: &'a [Transition]) -> Vec<&'a Transition> {
        candidates.iter().filter(|t| self.is_legal(t)).collect()
    }

    /// Applies `transition` and returns the next [`ParserState`].
    ///
    /// Never silently repairs illegal actions: returns [`StanzaError::Model`] (`E406`)
    /// immediately if `!self.is_legal(transition)`.
    pub fn apply(&self, transition: &Transition) -> Result<Self> {
        if !self.is_legal(transition) {
            return Err(StanzaError::model(
                "constituency",
                format!(
                    "illegal constituency transition '{transition}' at step {} (word_pos={}/{}, num_opens={}, stack_len={})",
                    self.transitions.len(),
                    self.word_position,
                    self.word_queue.len(),
                    self.num_opens,
                    self.constituents.len()
                ),
            ));
        }

        let mut next = self.clone();
        match transition {
            Transition::Shift => {
                let word = next.word_queue[next.word_position].clone();
                next.word_position += 1;
                next.constituents.push(StackItem::Tree(word));
            }
            Transition::OpenConstituent(labels) => {
                next.constituents.push(StackItem::Dummy(labels.clone()));
                next.num_opens += 1;
            }
            Transition::CloseConstituent => {
                let mut children = Vec::new();
                let open_labels = loop {
                    let Some(item) = next.constituents.pop() else {
                        return Err(StanzaError::model(
                            "constituency",
                            "CloseConstituent encountered empty stack before Dummy marker",
                        ));
                    };
                    match item {
                        StackItem::Dummy(labels) => break labels,
                        StackItem::Tree(tree) => children.push(tree),
                    }
                };
                if !next.scheme.is_top_down() {
                    let Some(StackItem::Tree(first_child)) = next.constituents.pop() else {
                        return Err(StanzaError::model(
                            "constituency",
                            "in-order CloseConstituent requires a constituent below the Dummy marker",
                        ));
                    };
                    children.push(first_child);
                }
                children.reverse();
                let built = wrap_labels(&open_labels, children)?;
                next.constituents.push(StackItem::Tree(built));
                next.num_opens -= 1;
            }
            Transition::CompoundUnary(labels) | Transition::Finalize(labels) => {
                let Some(StackItem::Tree(top)) = next.constituents.pop() else {
                    return Err(StanzaError::model(
                        "constituency",
                        format!("{transition} requires a tree on top of the constituent stack"),
                    ));
                };
                let built = wrap_labels(labels, vec![top])?;
                next.constituents.push(StackItem::Tree(built));
            }
        }
        next.transitions.push(transition.clone());
        Ok(next)
    }

    /// Finalizes parsing and returns the completed [`Tree`].
    ///
    /// Returns [`StanzaError::Model`] (`E406`) if the state is incomplete (remaining words,
    /// unclosed opens, multiple stack items, or top constituent is not a configured root label).
    pub fn finish(&self) -> Result<Tree> {
        if !self.is_finished() {
            return Err(StanzaError::model(
                "constituency",
                format!(
                    "cannot finalize incomplete ParserState (word_pos={}/{}, num_opens={}, stack_len={})",
                    self.word_position,
                    self.word_queue.len(),
                    self.num_opens,
                    self.constituents.len()
                ),
            ));
        }
        let Some(StackItem::Tree(tree)) = self.constituents.last() else {
            return Err(StanzaError::model(
                "constituency",
                "ParserState top item is not a completed Tree",
            ));
        };
        if self.reverse_sentence {
            Ok(tree.reverse())
        } else {
            Ok(tree.clone())
        }
    }

    fn is_root_label(&self, label: &str) -> bool {
        self.root_labels.iter().any(|r| r == label)
    }

    fn is_shift_legal(&self) -> bool {
        if self.empty_word_queue() {
            return false;
        }
        if self.scheme.is_top_down() {
            if self.num_opens == 0 {
                // Under TOP_DOWN_UNARY, a single-word tree (ROOT (INTJ (UH Hello))) emits
                // [Shift, CompoundUnary(ROOT, INTJ)] with no preceding Open.
                return self.scheme == TransitionScheme::TopDownUnary
                    && self.sentence_length() == 1
                    && self.empty_constituents();
            }
            if self.num_opens == 1
                && self.transitions.len() == 1
                && let Some(Transition::OpenConstituent(labels)) = self.transitions.last()
                && labels.len() == 1
                && self.is_root_label(&labels[0])
            {
                return false;
            }
        } else if self.num_opens == 0 && !self.empty_constituents() {
            return false;
        }
        true
    }

    fn is_open_legal(&self, labels: &[String]) -> bool {
        let Some(top_label) = labels.first() else {
            return false;
        };
        if self.num_opens > self.sentence_length() + 10 {
            return false;
        }
        if self.scheme.is_top_down() {
            if self.empty_word_queue() {
                return false;
            }
            if self.scheme != TransitionScheme::TopDownUnary {
                let is_root = self.is_root_label(top_label);
                return if is_root {
                    self.empty_transitions()
                } else {
                    !self.empty_transitions()
                };
            }
            true
        } else {
            if self.empty_constituents() {
                return false;
            }
            if matches!(
                self.transitions.last(),
                Some(Transition::OpenConstituent(_))
            ) {
                return false;
            }
            if self.scheme != TransitionScheme::InOrder {
                return !self.empty_word_queue();
            }
            let is_root = self.is_root_label(top_label);
            if is_root {
                self.num_opens == 0 && self.empty_word_queue()
            } else {
                let top_tree = self.constituents.last().and_then(StackItem::as_tree);
                if (self.num_opens > 0 || self.empty_word_queue())
                    && too_many_unary_nodes(top_tree, self.unary_limit)
                {
                    return false;
                }
                true
            }
        }
    }

    fn is_close_legal(&self) -> bool {
        if self.num_opens == 0 {
            return false;
        }
        if self.scheme.is_top_down() {
            if matches!(
                self.transitions.last(),
                Some(Transition::OpenConstituent(_))
            ) {
                return false;
            }
            if self.num_opens <= 1 && !self.empty_word_queue() {
                return false;
            }
            if self.scheme == TransitionScheme::TopDownCompound {
                if self.num_opens == 1 && !self.empty_word_queue() {
                    return false;
                }
            } else if self.scheme != TransitionScheme::TopDownUnary
                && self.num_opens == 2
                && !self.empty_word_queue()
            {
                return false;
            }
        } else if self.scheme == TransitionScheme::InOrder {
            if !matches!(
                self.transitions.last(),
                Some(Transition::OpenConstituent(_))
            ) {
                return true;
            }
            if self.num_opens > 1 || self.empty_word_queue() {
                return true;
            }
            let below_dummy = if self.constituents.len() >= 2 {
                self.constituents[self.constituents.len() - 2].as_tree()
            } else {
                None
            };
            if too_many_unary_nodes(below_dummy, self.unary_limit) {
                return false;
            }
        } else if matches!(
            self.transitions.last(),
            Some(Transition::OpenConstituent(_))
        ) {
            return false;
        }
        true
    }

    fn is_compound_unary_legal(&self, labels: &[String]) -> bool {
        let Some(top_label) = labels.first() else {
            return false;
        };
        let Some(top_tree) = self.constituents.last().and_then(StackItem::as_tree) else {
            return false;
        };
        if matches!(
            self.transitions.last(),
            Some(Transition::CompoundUnary(_) | Transition::OpenConstituent(_))
        ) {
            return false;
        }
        if self.scheme == TransitionScheme::InOrderCompound {
            return top_tree.is_preterminal();
        }
        if self.scheme != TransitionScheme::TopDownUnary {
            return true;
        }
        let is_root = self.is_root_label(top_label);
        if !self.empty_word_queue() || !self.has_one_constituent() {
            !is_root
        } else {
            is_root
        }
    }

    fn is_finalize_legal(&self, labels: &[String]) -> bool {
        let Some(top_label) = labels.first() else {
            return false;
        };
        self.empty_word_queue()
            && self.has_one_constituent()
            && !self.is_finished()
            && self.is_root_label(top_label)
    }
}

/// Wraps `children` in nested [`Tree`] nodes from outermost to innermost label (`labels[0]` at top).
pub(crate) fn wrap_labels(labels: &[String], children: Vec<Tree>) -> Result<Tree> {
    let mut iter = labels.iter().rev();
    let Some(innermost) = iter.next() else {
        return Err(StanzaError::model(
            "constituency",
            "cannot build constituent tree from empty label chain",
        ));
    };
    let mut node = Tree::new(innermost.as_str(), children);
    for outer in iter {
        node = Tree::new(outer.as_str(), vec![node]);
    }
    Ok(node)
}

/// Converts a gold constituency [`Tree`] into its exact transition sequence under `scheme`
/// (`stanza/models/constituency/transition_sequence.py::build_sequence`).
pub fn build_transition_sequence(
    tree: &Tree,
    scheme: TransitionScheme,
    reverse_sentence: bool,
) -> Result<Vec<Transition>> {
    let target = if reverse_sentence {
        tree.reverse()
    } else {
        tree.clone()
    };
    let mut out = Vec::new();
    match scheme {
        TransitionScheme::InOrder => emit_in_order(&target, &mut out),
        TransitionScheme::InOrderCompound | TransitionScheme::InOrderUnary => {
            emit_in_order_compound(&target, scheme, &mut out)?;
        }
        TransitionScheme::TopDown
        | TransitionScheme::TopDownCompound
        | TransitionScheme::TopDownUnary => {
            emit_top_down(&target, scheme, &mut out);
        }
    }
    Ok(out)
}

/// Collects the sorted unique open-node label chains across `trees` for `scheme`
/// (`stanza/models/constituency/utils.py::get_open_nodes`).
pub fn collect_open_nodes(trees: &[Tree], scheme: TransitionScheme) -> Vec<Vec<String>> {
    match scheme {
        TransitionScheme::TopDownCompound => collect_compound_constituents(trees, false),
        TransitionScheme::InOrderCompound => collect_compound_constituents(trees, true),
        _ => {
            let mut set = BTreeSet::new();
            for tree in trees {
                tree.visit_preorder(|node| {
                    if !node.is_leaf() && !node.is_preterminal() {
                        set.insert(vec![node.label().to_string()]);
                    }
                });
            }
            set.into_iter().collect()
        }
    }
}

fn collect_compound_constituents(trees: &[Tree], separate_root: bool) -> Vec<Vec<String>> {
    let mut set = BTreeSet::new();
    let mut stack = Vec::new();
    for tree in trees {
        if separate_root {
            set.insert(vec![tree.label().to_string()]);
            for child in tree.children() {
                stack.push(child);
            }
        } else {
            stack.push(tree);
        }
        while let Some(mut node) = stack.pop() {
            if node.is_leaf() || node.is_preterminal() {
                continue;
            }
            let mut labels = vec![node.label().to_string()];
            while node.children().len() == 1 && !node.children()[0].is_preterminal() {
                node = &node.children()[0];
                labels.push(node.label().to_string());
            }
            set.insert(labels);
            for child in node.children() {
                stack.push(child);
            }
        }
    }
    set.into_iter().collect()
}

fn emit_top_down(mut tree: &Tree, scheme: TransitionScheme, out: &mut Vec<Transition>) {
    if tree.is_preterminal() {
        out.push(Transition::Shift);
        return;
    }
    if tree.is_leaf() {
        return;
    }
    if scheme == TransitionScheme::TopDownUnary && tree.children().len() == 1 {
        let mut labels = Vec::new();
        while !tree.is_preterminal() && tree.children().len() == 1 {
            labels.push(tree.label().to_string());
            tree = &tree.children()[0];
        }
        emit_top_down(tree, scheme, out);
        out.push(Transition::CompoundUnary(labels));
        return;
    }
    if scheme == TransitionScheme::TopDownCompound {
        let mut labels = vec![tree.label().to_string()];
        while tree.children().len() == 1 && !tree.children()[0].is_preterminal() {
            tree = &tree.children()[0];
            labels.push(tree.label().to_string());
        }
        out.push(Transition::OpenConstituent(labels));
    } else {
        out.push(Transition::open(tree.label()));
    }
    for child in tree.children() {
        emit_top_down(child, scheme, out);
    }
    out.push(Transition::CloseConstituent);
}

fn emit_in_order(tree: &Tree, out: &mut Vec<Transition>) {
    if tree.is_preterminal() {
        out.push(Transition::Shift);
        return;
    }
    if tree.is_leaf() {
        return;
    }
    emit_in_order(&tree.children()[0], out);
    out.push(Transition::open(tree.label()));
    for child in &tree.children()[1..] {
        emit_in_order(child, out);
    }
    out.push(Transition::CloseConstituent);
}

fn emit_in_order_compound(
    tree: &Tree,
    scheme: TransitionScheme,
    out: &mut Vec<Transition>,
) -> Result<()> {
    if tree.children().is_empty() {
        return Err(StanzaError::model(
            "constituency",
            format!("cannot build {} sequence on an empty tree", scheme.as_str()),
        ));
    }
    if tree.children().len() != 1 {
        return Err(StanzaError::model(
            "constituency",
            format!(
                "cannot build {} sequence on a tree with {} top-level nodes",
                scheme.as_str(),
                tree.children().len()
            ),
        ));
    }
    emit_in_order_compound_inner(&tree.children()[0], scheme, out);
    out.push(Transition::finalize(tree.label()));
    Ok(())
}

fn emit_in_order_compound_inner(
    mut tree: &Tree,
    scheme: TransitionScheme,
    out: &mut Vec<Transition>,
) {
    if tree.is_leaf() {
        return;
    }
    let mut labels = Vec::new();
    while tree.children().len() == 1 && !tree.is_preterminal() {
        labels.push(tree.label().to_string());
        tree = &tree.children()[0];
    }
    if tree.is_preterminal() {
        out.push(Transition::Shift);
        if !labels.is_empty() {
            out.push(Transition::CompoundUnary(labels));
        }
        return;
    }
    emit_in_order_compound_inner(&tree.children()[0], scheme, out);
    if scheme == TransitionScheme::InOrderUnary {
        out.push(Transition::open(tree.label()));
    } else {
        labels.push(tree.label().to_string());
        out.push(Transition::OpenConstituent(labels.clone()));
    }
    for child in &tree.children()[1..] {
        emit_in_order_compound_inner(child, scheme, out);
    }
    out.push(Transition::CloseConstituent);
    if scheme == TransitionScheme::InOrderUnary && !labels.is_empty() {
        out.push(Transition::CompoundUnary(labels));
    }
}
