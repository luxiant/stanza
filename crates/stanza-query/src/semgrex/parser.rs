//! Lexer and recursive-descent parser for the CoreNLP Semgrex DSL.

// DD:DQ-178 — Parses CoreNLP Semgrex node attributes, relations, @basic/@enhanced graph targets, named edges, and postprocessors with 1-indexed E501 errors.
// DD:DQ-185 — Enforces canonical CoreNLP relation set, & conjunction, {#} sentinel, and E501 rejection of non-canonical/alignment operators.

use std::collections::BTreeSet;

use stanza_resf_infra::{Result, StanzaError};

use crate::attr::AttrKey;
use crate::matcher::{RegexFlags, StringMatcher};

use super::graph::GraphLayer;

const ENGINE_NAME: &str = "semgrex";

/// Compiled Semgrex abstract syntax tree paired with declared variable tables.
#[derive(Debug, Clone)]
pub(crate) struct ParsedSemgrex {
    /// One or more top-level subpatterns joined by `:` (`A : B`).
    pub(crate) clauses: Vec<SemgrexExpr>,
    /// Optional post-processing directive (`:: uniq`, `:: sort`, `:: rsort`).
    pub(crate) postprocess: Option<PostProcess>,
    /// Graph layers explicitly referenced via `@basic` or `@enhanced`.
    pub(crate) explicit_layers: BTreeSet<GraphLayer>,
    /// Graph layers referenced by root-level relations (decides starting candidate nodes).
    pub(crate) starting_layers: BTreeSet<GraphLayer>,
    /// Declared edge variable names (`>reln=edge`).
    pub(crate) known_edges: BTreeSet<String>,
}

/// Optional `:: uniq`, `:: sort`, or `:: rsort` post-processing clause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PostProcess {
    pub(crate) kind: PostProcessKind,
    pub(crate) keys: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PostProcessKind {
    Uniq,
    Sort,
    Rsort,
}

/// Semgrex pattern expression node.
#[derive(Debug, Clone)]
pub(crate) enum SemgrexExpr {
    /// Node description with optional outgoing/attached relational constraints.
    Node {
        desc: NodeDesc,
        rel_expr: Option<Box<RelExpr>>,
    },
    /// Disjunction of node patterns (`[ A | B ]`) optionally carrying trailing relations.
    NodeDisj {
        alternatives: Vec<SemgrexExpr>,
        rel_expr: Option<Box<RelExpr>>,
    },
}

/// Relation-level boolean expression attached to a head node.
#[derive(Debug, Clone)]
pub(crate) enum RelExpr {
    /// Single relation linking the current node to a target pattern.
    Single {
        rel: GraphRel,
        target: Box<SemgrexExpr>,
    },
    /// Negated relation expression (`!rel`).
    Not(Box<RelExpr>),
    /// Optional relation expression (`?rel`).
    Optional(Box<RelExpr>),
    /// Conjunction of relations (`rel1 rel2` or `rel1 & rel2`).
    And(Vec<RelExpr>),
    /// Disjunction of relations (`rel1 | rel2`).
    Or(Vec<RelExpr>),
    /// Parenthesized relation group with trailing relations attached to the matched target.
    Headed {
        head: Box<RelExpr>,
        trailing: Box<RelExpr>,
    },
}

/// Compiled dependency graph relation operator.
#[derive(Debug, Clone)]
pub(crate) struct GraphRel {
    pub(crate) kind: RelKind,
    /// Optional relation label filter (literal or regex; `None` matches any label).
    pub(crate) reln_filter: Option<StringMatcher>,
    /// Explicit `@basic` / `@enhanced` override, if written on this relation.
    pub(crate) explicit_layer: Option<GraphLayer>,
    /// Relation name captured via `~name` or `=edge`.
    pub(crate) reln_name: Option<String>,
    /// Edge name captured via `=edge` (only legal on single-edge relations).
    pub(crate) edge_name: Option<String>,
}

/// All CoreNLP canonical Semgrex graph relation operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RelKind {
    /// `>` — current node governs target.
    Gov,
    /// `>++` — current node governs target to its right (`cur < tgt`).
    GovRight,
    /// `>--` — current node governs target to its left (`cur > tgt`).
    GovLeft,
    /// `<` — current node depends on target.
    Dep,
    /// `<++` — current node depends on target to its right (`cur < tgt`).
    DepRight,
    /// `<--` — current node depends on target to its left (`cur > tgt`).
    DepLeft,
    /// `<>` — connected in either direction (gov or dep).
    Connected,
    /// `>>` — transitive governor (`cur ->+ tgt`), optionally depth-bounded.
    Ancestor {
        min_depth: Option<usize>,
        max_depth: Option<usize>,
    },
    /// `<<` — transitive dependent (`cur <-+ tgt`), optionally depth-bounded.
    Descendant {
        min_depth: Option<usize>,
        max_depth: Option<usize>,
    },
    /// `==` — identical node.
    Equals,
    /// `$+` — immediate right sibling (`same parent && cur.idx == tgt.idx - 1`).
    RightImmSibling,
    /// `$-` — immediate left sibling (`same parent && cur.idx == tgt.idx + 1`).
    LeftImmSibling,
    /// `$++` — right sibling (`same parent && cur.idx < tgt.idx`).
    RightSibling,
    /// `$--` — left sibling (`same parent && cur.idx > tgt.idx`).
    LeftSibling,
    /// `.` — immediate right word (`cur.idx == tgt.idx - 1`).
    AdjRight,
    /// `..` — right word (`cur.idx < tgt.idx`).
    Right,
    /// `-` — immediate left word (`cur.idx == tgt.idx + 1`).
    AdjLeft,
    /// `--` — left word (`cur.idx > tgt.idx`).
    Left,
}

impl RelKind {
    pub(crate) const fn allows_edge_name(self) -> bool {
        matches!(
            self,
            Self::Gov
                | Self::GovRight
                | Self::GovLeft
                | Self::Dep
                | Self::DepRight
                | Self::DepLeft
                | Self::Connected
        )
    }
}

/// Node description `{attr1:val1;attr2!:val2;$}=name`.
#[derive(Debug, Clone)]
pub(crate) struct NodeDesc {
    pub(crate) negated: bool,
    pub(crate) is_root: bool,
    /// CoreNLP `{#}` (`IndexedWord.NO_WORD` sentinel): always evaluates `false` (and `!{#}` `true`).
    pub(crate) is_empty_sentinel: bool,
    pub(crate) attrs: Vec<AttrConstraint>,
    pub(crate) map_attrs: Vec<MapConstraint>,
    pub(crate) name: Option<String>,
}

/// Attribute matching mode (`:`, `!:`, `?:`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttrMode {
    Required,
    Negated,
    Optional,
}

impl AttrMode {
    pub(crate) const fn matches_missing(self) -> bool {
        matches!(self, Self::Negated | Self::Optional)
    }

    pub(crate) const fn is_negated(self) -> bool {
        matches!(self, Self::Negated)
    }
}

/// Capture group variable binding `#group_num%var_name`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VarGroupBinding {
    pub(crate) group_num: usize,
    pub(crate) var_name: String,
}

/// Single scalar attribute constraint on a node.
#[derive(Debug, Clone)]
pub(crate) struct AttrConstraint {
    pub(crate) key: AttrKey,
    pub(crate) matcher: StringMatcher,
    pub(crate) mode: AttrMode,
    pub(crate) var_groups: Vec<VarGroupBinding>,
}

/// Map-element constraint such as `morphofeatures:{Number:Sing;Person!:3}`.
#[derive(Debug, Clone)]
pub(crate) struct MapConstraint {
    pub(crate) key_matcher: MapKeyMatcher,
    pub(crate) val_matcher: StringMatcher,
    pub(crate) mode: AttrMode,
    pub(crate) var_groups: Vec<VarGroupBinding>,
}

#[derive(Debug, Clone)]
pub(crate) enum MapKeyMatcher {
    Exact(String),
    Regex(StringMatcher),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LexToken {
    kind: TokKind,
    pos: usize,
    /// True if immediately preceded by whitespace in the input string.
    preceded_by_ws: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LParen,
    RParen,
    ModifierOpen(String),
    Colon,
    DoubleColon,
    BangColon,
    QuestionColon,
    ColonLBrace,
    Semicolon,
    Pipe,
    Amp,
    Bang,
    Question,
    Equals,
    Tilde,
    At,
    Hash,
    Percent,
    Dollar,
    Comma,
    Relation(String),
    Regex(String),
    Ident(String),
}

pub(crate) fn parse_semgrex(input: &str, default_case_insensitive: bool) -> Result<ParsedSemgrex> {
    if input.trim().is_empty() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(1),
            "Semgrex pattern must not be empty",
        ));
    }
    let tokens = lex(input)?;
    if tokens.is_empty() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(1),
            "Semgrex pattern must not be empty",
        ));
    }

    let mut parser = Parser {
        tokens,
        cursor: 0,
        case_insensitive: default_case_insensitive,
        under_negation: false,
        known_nodes: BTreeSet::new(),
        known_edges: BTreeSet::new(),
        known_rels: BTreeSet::new(),
        known_vars: BTreeSet::new(),
        explicit_layers: BTreeSet::new(),
    };

    // Reject aligned-root leading `@` explicitly with E501.
    if let Some(first) = parser.peek()
        && first.kind == TokKind::At
    {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(first.pos),
            "aligned-graph root operator '@' is not supported in single-sentence Semgrex",
        ));
    }

    let mut clauses = vec![parser.parse_subpattern()?];
    while matches!(parser.peek().map(|t| &t.kind), Some(TokKind::Colon)) {
        parser.next();
        clauses.push(parser.parse_subpattern()?);
    }

    let postprocess = if matches!(parser.peek().map(|t| &t.kind), Some(TokKind::DoubleColon)) {
        Some(parser.parse_postprocess()?)
    } else {
        None
    };

    if let Some(tok) = parser.peek() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(tok.pos),
            format!("unexpected trailing token {:?}", tok.kind),
        ));
    }

    let mut starting_layers = BTreeSet::new();
    for clause in &clauses {
        collect_starting_layers(clause, &mut starting_layers);
    }

    Ok(ParsedSemgrex {
        clauses,
        postprocess,
        explicit_layers: parser.explicit_layers,
        starting_layers,
        known_edges: parser.known_edges,
    })
}

fn collect_starting_layers(expr: &SemgrexExpr, out: &mut BTreeSet<GraphLayer>) {
    match expr {
        SemgrexExpr::Node { rel_expr, .. } => {
            if let Some(re) = rel_expr {
                collect_rel_layers(re, out);
            }
        }
        SemgrexExpr::NodeDisj {
            alternatives,
            rel_expr,
        } => {
            for alt in alternatives {
                collect_starting_layers(alt, out);
            }
            if let Some(re) = rel_expr {
                collect_rel_layers(re, out);
            }
        }
    }
}

fn collect_rel_layers(rel_expr: &RelExpr, out: &mut BTreeSet<GraphLayer>) {
    match rel_expr {
        RelExpr::Single { rel, .. } => {
            out.insert(rel.explicit_layer.unwrap_or(GraphLayer::Basic));
        }
        RelExpr::Not(inner) | RelExpr::Optional(inner) => collect_rel_layers(inner, out),
        RelExpr::And(items) | RelExpr::Or(items) => {
            for item in items {
                collect_rel_layers(item, out);
            }
        }
        RelExpr::Headed { head, .. } => collect_rel_layers(head, out),
    }
}

fn lex(input: &str) -> Result<Vec<LexToken>> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    let mut preceded_by_ws = false;

    while i < chars.len() {
        let ch = chars[i];
        let pos = i + 1;

        if ch.is_whitespace() {
            preceded_by_ws = true;
            i += 1;
            continue;
        }

        let ws = preceded_by_ws;
        preceded_by_ws = false;

        // Multi-character operators first (longest match).
        if let Some((op, len)) = match_relation_op(&chars, i) {
            tokens.push(LexToken {
                kind: TokKind::Relation(op.to_string()),
                pos,
                preceded_by_ws: ws,
            });
            i += len;
            continue;
        }

        // Reject non-canonical `,,` or `,` when not part of `x,y>>` / `x,y<<` (handled in parser).
        match ch {
            '{' => {
                tokens.push(LexToken {
                    kind: TokKind::LBrace,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '}' => {
                tokens.push(LexToken {
                    kind: TokKind::RBrace,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '[' => {
                tokens.push(LexToken {
                    kind: TokKind::LBracket,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            ']' => {
                tokens.push(LexToken {
                    kind: TokKind::RBracket,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            ')' => {
                tokens.push(LexToken {
                    kind: TokKind::RParen,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '(' => {
                if i + 1 < chars.len() && chars[i + 1] == '?' {
                    let mut j = i + 2;
                    while j < chars.len() && chars[j].is_ascii_lowercase() {
                        j += 1;
                    }
                    if j > i + 2 && j < chars.len() && chars[j] == ':' {
                        let flags: String = chars[i + 2..j].iter().collect();
                        tokens.push(LexToken {
                            kind: TokKind::ModifierOpen(flags),
                            pos,
                            preceded_by_ws: ws,
                        });
                        i = j + 1;
                    } else {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(pos),
                            "invalid modifier block '(?...' (expected '(?i:...')",
                        ));
                    }
                } else {
                    tokens.push(LexToken {
                        kind: TokKind::LParen,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 1;
                }
            }
            ':' => {
                if i + 1 < chars.len() && chars[i + 1] == ':' {
                    tokens.push(LexToken {
                        kind: TokKind::DoubleColon,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 2;
                } else if i + 1 < chars.len() && chars[i + 1] == '{' {
                    tokens.push(LexToken {
                        kind: TokKind::ColonLBrace,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokKind::Colon,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 1;
                }
            }
            ';' => {
                tokens.push(LexToken {
                    kind: TokKind::Semicolon,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '|' => {
                tokens.push(LexToken {
                    kind: TokKind::Pipe,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '&' => {
                tokens.push(LexToken {
                    kind: TokKind::Amp,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == ':' {
                    tokens.push(LexToken {
                        kind: TokKind::BangColon,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokKind::Bang,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 1;
                }
            }
            '?' => {
                if i + 1 < chars.len() && chars[i + 1] == ':' {
                    tokens.push(LexToken {
                        kind: TokKind::QuestionColon,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokKind::Question,
                        pos,
                        preceded_by_ws: ws,
                    });
                    i += 1;
                }
            }
            '=' => {
                tokens.push(LexToken {
                    kind: TokKind::Equals,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '~' => {
                tokens.push(LexToken {
                    kind: TokKind::Tilde,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '@' => {
                tokens.push(LexToken {
                    kind: TokKind::At,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '#' => {
                tokens.push(LexToken {
                    kind: TokKind::Hash,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '%' => {
                tokens.push(LexToken {
                    kind: TokKind::Percent,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '$' => {
                tokens.push(LexToken {
                    kind: TokKind::Dollar,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            ',' => {
                tokens.push(LexToken {
                    kind: TokKind::Comma,
                    pos,
                    preceded_by_ws: ws,
                });
                i += 1;
            }
            '/' => {
                let (pat, next_i) = scan_regex(&chars, i, pos)?;
                tokens.push(LexToken {
                    kind: TokKind::Regex(pat),
                    pos,
                    preceded_by_ws: ws,
                });
                i = next_i;
            }
            _ => {
                if is_semgrex_ident_char(ch) {
                    let mut j = i + 1;
                    while j < chars.len() && is_semgrex_ident_char(chars[j]) {
                        j += 1;
                    }
                    let text: String = chars[i..j].iter().collect();
                    tokens.push(LexToken {
                        kind: TokKind::Ident(text),
                        pos,
                        preceded_by_ws: ws,
                    });
                    i = j;
                } else {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(pos),
                        format!("unexpected character '{ch}' in Semgrex pattern"),
                    ));
                }
            }
        }
    }

    Ok(tokens)
}

fn match_relation_op(chars: &[char], i: usize) -> Option<(&'static str, usize)> {
    let rem = chars.len() - i;
    if rem >= 3 {
        match (chars[i], chars[i + 1], chars[i + 2]) {
            ('>', '+', '+') => return Some((">++", 3)),
            ('>', '-', '-') => return Some((">--", 3)),
            ('<', '+', '+') => return Some(("<++", 3)),
            ('<', '-', '-') => return Some(("<--", 3)),
            ('$', '+', '+') => return Some(("$++", 3)),
            ('$', '-', '-') => return Some(("$--", 3)),
            _ => {}
        }
    }
    if rem >= 2 {
        match (chars[i], chars[i + 1]) {
            ('>', '>') => return Some((">>", 2)),
            ('<', '<') => return Some(("<<", 2)),
            ('<', '>') => return Some(("<>", 2)),
            ('=', '=') => return Some(("==", 2)),
            ('$', '+') => return Some(("$+", 2)),
            ('$', '-') => return Some(("$-", 2)),
            ('.', '.') => return Some(("..", 2)),
            ('-', '-') => return Some(("--", 2)),
            _ => {}
        }
    }
    match chars[i] {
        '>' => Some((">", 1)),
        '<' => Some(("<", 1)),
        '.' => Some((".", 1)),
        '-' => Some(("-", 1)),
        _ => None,
    }
}

/// Mirrors CoreNLP `SemgrexParser.jj` `<IDENTIFIER>` negated delimiter set.
fn is_semgrex_ident_char(c: char) -> bool {
    !c.is_whitespace()
        && !matches!(
            c,
            '(' | '/'
                | '|'
                | '@'
                | '!'
                | '#'
                | '%'
                | '&'
                | ')'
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
                | '{'
                | '}'
                | '+'
                | '-'
        )
}

fn scan_regex(chars: &[char], start: usize, pos: usize) -> Result<(String, usize)> {
    let mut i = start + 1;
    let mut out = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '/' {
            return Ok((out, i + 1));
        }
        if ch == '\n' || ch == '\r' {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                "unterminated regex literal '/.../'",
            ));
        }
        if ch == '\\' {
            if i + 1 >= chars.len() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(pos),
                    "unterminated escape sequence in regex literal",
                ));
            }
            if chars[i + 1] == '/' {
                out.push('/');
            } else {
                out.push('\\');
                out.push(chars[i + 1]);
            }
            i += 2;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    Err(StanzaError::query_parse(
        ENGINE_NAME,
        Some(pos),
        "unterminated regex literal '/.../'",
    ))
}

struct Parser {
    tokens: Vec<LexToken>,
    cursor: usize,
    case_insensitive: bool,
    under_negation: bool,
    known_nodes: BTreeSet<String>,
    known_edges: BTreeSet<String>,
    known_rels: BTreeSet<String>,
    known_vars: BTreeSet<String>,
    explicit_layers: BTreeSet<GraphLayer>,
}

impl Parser {
    fn peek(&self) -> Option<&LexToken> {
        self.tokens.get(self.cursor)
    }

    fn peek_at(&self, offset: usize) -> Option<&LexToken> {
        self.tokens.get(self.cursor + offset)
    }

    fn next(&mut self) -> Option<LexToken> {
        if self.cursor < self.tokens.len() {
            let tok = self.tokens[self.cursor].clone();
            self.cursor += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn current_pos(&self) -> usize {
        self.peek()
            .map(|t| t.pos)
            .or_else(|| self.tokens.last().map(|t| t.pos + 1))
            .unwrap_or(1)
    }

    fn parse_subpattern(&mut self) -> Result<SemgrexExpr> {
        let mut atom = self.parse_pattern_atom()?;
        if self.starts_relation() {
            let rel = self.parse_rel_disj()?;
            attach_rel(&mut atom, rel);
        }
        Ok(atom)
    }

    fn parse_pattern_atom(&mut self) -> Result<SemgrexExpr> {
        let Some(tok) = self.peek() else {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected node pattern or group",
            ));
        };
        match &tok.kind {
            TokKind::LParen => {
                self.next();
                let inner = self.parse_subpattern()?;
                self.consume_tok(TokKind::RParen, "expected ')' to close subpattern")?;
                Ok(inner)
            }
            TokKind::ModifierOpen(flags) => {
                let flags = flags.clone();
                let pos = tok.pos;
                self.next();
                let saved_ci = self.case_insensitive;
                for ch in flags.chars() {
                    match ch {
                        'i' => self.case_insensitive = true,
                        other => {
                            return Err(StanzaError::query_parse(
                                ENGINE_NAME,
                                Some(pos),
                                format!(
                                    "unsupported Semgrex modifier flag '{other}' (only 'i' is supported)"
                                ),
                            ));
                        }
                    }
                }
                let inner = self.parse_subpattern()?;
                self.case_insensitive = saved_ci;
                self.consume_tok(TokKind::RParen, "expected ')' to close modifier block")?;
                Ok(inner)
            }
            _ => self.parse_maybe_negated_child(),
        }
    }

    fn parse_maybe_negated_child(&mut self) -> Result<SemgrexExpr> {
        let negated = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Bang)) {
            self.next();
            true
        } else {
            false
        };
        if matches!(self.peek().map(|t| &t.kind), Some(TokKind::LBracket)) {
            if negated {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(self.current_pos()),
                    "cannot negate a bracketed node disjunction '[...]'",
                ));
            }
            self.parse_node_disj()
        } else {
            let desc = self.parse_node_desc(negated)?;
            Ok(SemgrexExpr::Node {
                desc,
                rel_expr: None,
            })
        }
    }

    fn parse_node_disj(&mut self) -> Result<SemgrexExpr> {
        self.consume_tok(TokKind::LBracket, "expected '[' to start node disjunction")?;
        let mut alts = vec![self.parse_maybe_negated_child()?];
        while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Pipe)) {
            self.next();
            alts.push(self.parse_maybe_negated_child()?);
        }
        // Reject CoreNLP deprecated node conjunction `[A B]` / `[A & B]`.
        if !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RBracket)) {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected '|' or ']' inside node disjunction (node conjunction '[A B]' is illegal)",
            ));
        }
        self.next();
        if alts.len() == 1 {
            alts.pop().ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(self.current_pos()), "empty node group")
            })
        } else {
            Ok(SemgrexExpr::NodeDisj {
                alternatives: alts,
                rel_expr: None,
            })
        }
    }

    fn parse_node_desc(&mut self, negated: bool) -> Result<NodeDesc> {
        self.consume_tok(TokKind::LBrace, "expected '{' to start node description")?;
        let mut is_root = false;
        let mut is_empty_sentinel = false;
        let mut attrs = Vec::new();
        let mut map_attrs = Vec::new();
        let mut required_keys = BTreeSet::new();

        if !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RBrace)) {
            self.parse_node_attr_item(
                &mut is_root,
                &mut is_empty_sentinel,
                &mut attrs,
                &mut map_attrs,
                &mut required_keys,
            )?;
            while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Semicolon)) {
                self.next();
                self.parse_node_attr_item(
                    &mut is_root,
                    &mut is_empty_sentinel,
                    &mut attrs,
                    &mut map_attrs,
                    &mut required_keys,
                )?;
            }
        }
        self.consume_tok(TokKind::RBrace, "expected '}' to close node description")?;

        let name = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Equals)) {
            self.next();
            let id_tok = self.expect_ident("expected node variable name after '='")?;
            if self.under_negation && !self.known_nodes.contains(&id_tok.0) {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(id_tok.1),
                    format!(
                        "cannot bind new node variable '{}' under relation negation",
                        id_tok.0
                    ),
                ));
            }
            if !self.under_negation {
                self.known_nodes.insert(id_tok.0.clone());
            }
            Some(id_tok.0)
        } else {
            None
        };

        Ok(NodeDesc {
            negated,
            is_root,
            is_empty_sentinel,
            attrs,
            map_attrs,
            name,
        })
    }

    fn parse_node_attr_item(
        &mut self,
        is_root: &mut bool,
        is_empty_sentinel: &mut bool,
        attrs: &mut Vec<AttrConstraint>,
        map_attrs: &mut Vec<MapConstraint>,
        required_keys: &mut BTreeSet<String>,
    ) -> Result<()> {
        let Some(tok) = self.peek() else {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "unexpected end of node description",
            ));
        };
        match &tok.kind {
            TokKind::Dollar => {
                self.next();
                *is_root = true;
                Ok(())
            }
            TokKind::Hash => {
                self.next();
                *is_empty_sentinel = true;
                Ok(())
            }
            TokKind::Ident(_) => {
                let (key_name, key_pos) = self.expect_ident("expected attribute name")?;
                let attr_key = AttrKey::parse(&key_name).ok_or_else(|| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(key_pos),
                        format!("unknown Semgrex node attribute '{key_name}'"),
                    )
                })?;

                if matches!(self.peek().map(|t| &t.kind), Some(TokKind::ColonLBrace)) {
                    if attr_key != AttrKey::Feats {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(key_pos),
                            format!(
                                "attribute '{key_name}' is not a map attribute (only 'morphofeatures'/'feats'/'morpho' support ':{{...}}')"
                            ),
                        ));
                    }
                    self.next();
                    self.parse_map_entry(map_attrs)?;
                    while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Semicolon)) {
                        self.next();
                        self.parse_map_entry(map_attrs)?;
                    }
                    self.consume_tok(TokKind::RBrace, "expected '}' to close map attribute block")?;
                    return Ok(());
                }

                let mode = self.parse_attr_mode()?;
                if mode == AttrMode::Required && !required_keys.insert(key_name.clone()) {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(key_pos),
                        format!("duplicate required attribute '{key_name}' in node description"),
                    ));
                }

                // CoreNLP applies `(?i:...)` to `word` attribute values.
                let apply_ci = self.case_insensitive && attr_key == AttrKey::Word;
                let matcher = self.parse_value_matcher(apply_ci)?;
                let var_groups = self.parse_var_groups()?;

                attrs.push(AttrConstraint {
                    key: attr_key,
                    matcher,
                    mode,
                    var_groups,
                });
                Ok(())
            }
            other => Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("unexpected token {other:?} inside '{{...}}'"),
            )),
        }
    }

    fn parse_map_entry(&mut self, map_attrs: &mut Vec<MapConstraint>) -> Result<()> {
        let key_tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected feature key inside ':{...}'",
            )
        })?;
        let (key_matcher, key_is_regex) = match key_tok.kind {
            TokKind::Ident(s) if s == "__" => (MapKeyMatcher::Regex(StringMatcher::any()), true),
            TokKind::Ident(s) => (MapKeyMatcher::Exact(s), false),
            TokKind::Regex(pat) => (
                MapKeyMatcher::Regex(StringMatcher::regex(
                    ENGINE_NAME,
                    &pat,
                    RegexFlags::new(),
                    Some(key_tok.pos),
                )?),
                true,
            ),
            other => {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(key_tok.pos),
                    format!("expected feature key or regex, found {other:?}"),
                ));
            }
        };

        let mode = self.parse_attr_mode()?;
        let val_matcher = self.parse_value_matcher(false)?;
        let var_groups = self.parse_var_groups()?;
        if key_is_regex && !var_groups.is_empty() {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(key_tok.pos),
                "variable groups are not supported when map attribute key is a regex",
            ));
        }

        map_attrs.push(MapConstraint {
            key_matcher,
            val_matcher,
            mode,
            var_groups,
        });
        Ok(())
    }

    fn parse_attr_mode(&mut self) -> Result<AttrMode> {
        let tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected ':', '!:', or '?:' after attribute name",
            )
        })?;
        match tok.kind {
            TokKind::Colon => Ok(AttrMode::Required),
            TokKind::BangColon => Ok(AttrMode::Negated),
            TokKind::QuestionColon => Ok(AttrMode::Optional),
            other => Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("expected ':', '!:', or '?:', found {other:?}"),
            )),
        }
    }

    fn parse_value_matcher(&mut self, case_insensitive: bool) -> Result<StringMatcher> {
        let tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected attribute value or '/regex/'",
            )
        })?;
        match tok.kind {
            TokKind::Ident(s) => {
                if s == "__" {
                    Ok(StringMatcher::any())
                } else if case_insensitive {
                    Ok(StringMatcher::literal_case_insensitive(s))
                } else {
                    Ok(StringMatcher::literal(s))
                }
            }
            TokKind::Regex(pat) => StringMatcher::regex(
                ENGINE_NAME,
                &pat,
                RegexFlags::new().with_case_insensitive(case_insensitive),
                Some(tok.pos),
            ),
            other => Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("expected identifier or '/regex/' value, found {other:?}"),
            )),
        }
    }

    fn parse_var_groups(&mut self) -> Result<Vec<VarGroupBinding>> {
        let mut out = Vec::new();
        while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Hash)) {
            self.next();
            let (num_str, num_pos) = self.expect_ident("expected group number after '#'")?;
            let group_num = num_str.parse::<usize>().map_err(|_| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(num_pos),
                    format!("expected non-negative capture group index, found '{num_str}'"),
                )
            })?;
            self.consume_tok(TokKind::Percent, "expected '%' before variable group name")?;
            let (var_name, _) = self.expect_ident("expected variable group name after '%'")?;
            self.known_vars.insert(var_name.clone());
            out.push(VarGroupBinding {
                group_num,
                var_name,
            });
        }
        Ok(out)
    }

    fn starts_relation(&self) -> bool {
        let Some(tok) = self.peek() else {
            return false;
        };
        match &tok.kind {
            TokKind::Relation(_)
            | TokKind::Bang
            | TokKind::Question
            | TokKind::LBracket
            | TokKind::At
            | TokKind::Dollar
            | TokKind::Comma => true,
            TokKind::LParen => matches!(self.peek_at(1).map(|t| &t.kind), Some(TokKind::LBracket)),
            // Depth-limited `x>>` / `x,y>>` / `x<<` / `x,y<<`
            TokKind::Ident(s) if s.chars().all(|c| c.is_ascii_digit()) => {
                matches!(
                    self.peek_at(1).map(|t| &t.kind),
                    Some(TokKind::Relation(_) | TokKind::Comma)
                )
            }
            _ => false,
        }
    }

    fn parse_rel_disj(&mut self) -> Result<RelExpr> {
        let mut branches = vec![self.parse_rel_conj()?];
        while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Pipe)) {
            self.next();
            branches.push(self.parse_rel_conj()?);
        }
        if branches.len() == 1 {
            branches.pop().ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(self.current_pos()),
                    "expected relation expression",
                )
            })
        } else {
            Ok(RelExpr::Or(branches))
        }
    }

    fn parse_rel_conj(&mut self) -> Result<RelExpr> {
        let mut items = vec![self.parse_mod_relation()?];
        loop {
            if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Amp)) {
                self.next();
                items.push(self.parse_mod_relation()?);
            } else if self.starts_relation() {
                items.push(self.parse_mod_relation()?);
            } else {
                break;
            }
        }
        if items.len() == 1 {
            items.pop().ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(self.current_pos()),
                    "expected relation expression",
                )
            })
        } else {
            Ok(RelExpr::And(items))
        }
    }

    fn parse_mod_relation(&mut self) -> Result<RelExpr> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Bang)) {
            self.next();
            let saved = self.under_negation;
            self.under_negation = true;
            let child = self.parse_rel_child();
            self.under_negation = saved;
            Ok(RelExpr::Not(Box::new(child?)))
        } else if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Question)) {
            self.next();
            let child = self.parse_rel_child()?;
            Ok(RelExpr::Optional(Box::new(child)))
        } else {
            self.parse_rel_child()
        }
    }

    fn parse_rel_child(&mut self) -> Result<RelExpr> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokKind::LBracket)) {
            self.next();
            let inner = self.parse_rel_disj()?;
            self.consume_tok(TokKind::RBracket, "expected ']' to close relation group")?;
            return Ok(inner);
        }
        if matches!(self.peek().map(|t| &t.kind), Some(TokKind::LParen))
            && matches!(self.peek_at(1).map(|t| &t.kind), Some(TokKind::LBracket))
        {
            self.next();
            self.next();
            let head = self.parse_rel_disj()?;
            self.consume_tok(TokKind::RBracket, "expected ']' to close relation group")?;
            let trailing = if self.starts_relation() {
                Some(self.parse_rel_disj()?)
            } else {
                None
            };
            self.consume_tok(
                TokKind::RParen,
                "expected ')' to close parenthesized relation",
            )?;
            return Ok(match trailing {
                Some(t) => RelExpr::Headed {
                    head: Box::new(head),
                    trailing: Box::new(t),
                },
                None => head,
            });
        }
        self.parse_single_relation()
    }

    fn parse_single_relation(&mut self) -> Result<RelExpr> {
        // Check for explicitly rejected operators (`@`, standalone `$`, `,`).
        if let Some(tok) = self.peek() {
            match tok.kind {
                TokKind::At => {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(tok.pos),
                        "alignment relation '@' is not supported in single-sentence Semgrex",
                    ));
                }
                TokKind::Dollar => {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(tok.pos),
                        "standalone '$' is not a valid Semgrex relation (use '$+', '$-', '$++', or '$--')",
                    ));
                }
                TokKind::Comma => {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(tok.pos),
                        "non-canonical relation ',' is not supported (use '-' or '--' for linear precedence)",
                    ));
                }
                _ => {}
            }
        }

        // Optional numeric depth bounds: `n>>` or `n,m>>` or `n<<` or `n,m<<`.
        let mut depth_bounds: Option<(usize, usize, usize)> = None;
        if let Some(tok) = self.peek()
            && let TokKind::Ident(raw) = &tok.kind
            && raw.chars().all(|c| c.is_ascii_digit())
            && matches!(
                self.peek_at(1).map(|t| &t.kind),
                Some(TokKind::Relation(_) | TokKind::Comma)
            )
        {
            let pos = tok.pos;
            let n1 = raw.parse::<usize>().map_err(|_| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(pos),
                    format!("invalid depth bound '{raw}'"),
                )
            })?;
            self.next();
            let n2 = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Comma)) {
                self.next();
                let (raw2, pos2) = self.expect_ident("expected second depth bound after ','")?;
                let parsed2 = raw2.parse::<usize>().map_err(|_| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(pos2),
                        format!("invalid upper depth bound '{raw2}'"),
                    )
                })?;
                if parsed2 < n1 {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(pos),
                        format!(
                            "depth range '{n1},{parsed2}' has upper bound less than lower bound"
                        ),
                    ));
                }
                parsed2
            } else {
                n1
            };
            if n1 == 0 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(pos),
                    "depth bound must be at least 1",
                ));
            }
            depth_bounds = Some((n1, n2, pos));
        }

        let rel_tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected Semgrex relation operator",
            )
        })?;
        let TokKind::Relation(op_str) = rel_tok.kind else {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(rel_tok.pos),
                format!(
                    "expected Semgrex relation operator, found {:?}",
                    rel_tok.kind
                ),
            ));
        };

        let kind = match op_str.as_str() {
            ">" => RelKind::Gov,
            ">++" => RelKind::GovRight,
            ">--" => RelKind::GovLeft,
            "<" => RelKind::Dep,
            "<++" => RelKind::DepRight,
            "<--" => RelKind::DepLeft,
            "<>" => RelKind::Connected,
            ">>" => match depth_bounds {
                Some((min_d, max_d, _)) => RelKind::Ancestor {
                    min_depth: Some(min_d),
                    max_depth: Some(max_d),
                },
                None => RelKind::Ancestor {
                    min_depth: None,
                    max_depth: None,
                },
            },
            "<<" => match depth_bounds {
                Some((min_d, max_d, _)) => RelKind::Descendant {
                    min_depth: Some(min_d),
                    max_depth: Some(max_d),
                },
                None => RelKind::Descendant {
                    min_depth: None,
                    max_depth: None,
                },
            },
            "==" => RelKind::Equals,
            "$+" => RelKind::RightImmSibling,
            "$-" => RelKind::LeftImmSibling,
            "$++" => RelKind::RightSibling,
            "$--" => RelKind::LeftSibling,
            "." => RelKind::AdjRight,
            ".." => RelKind::Right,
            "-" => RelKind::AdjLeft,
            "--" => RelKind::Left,
            other => {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(rel_tok.pos),
                    format!("unknown Semgrex relation operator '{other}'"),
                ));
            }
        };

        if let Some((_, _, dpos)) = depth_bounds
            && !matches!(kind, RelKind::Ancestor { .. } | RelKind::Descendant { .. })
        {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(dpos),
                format!("relation '{op_str}' does not accept numeric depth arguments"),
            ));
        }

        // Optional relation type filter: `%` (any), `ident` (exact), or `/regex/` (full match).
        // Must not consume a whitespace-separated token that belongs to the target or next relation.
        let reln_filter = if let Some(tok) = self.peek() {
            if !tok.preceded_by_ws {
                match &tok.kind {
                    TokKind::Percent => {
                        self.next();
                        None
                    }
                    TokKind::Ident(s) => {
                        let s = s.clone();
                        self.next();
                        Some(StringMatcher::literal(s))
                    }
                    TokKind::Regex(pat) => {
                        let pat = pat.clone();
                        let pos = tok.pos;
                        self.next();
                        Some(StringMatcher::regex(
                            ENGINE_NAME,
                            &pat,
                            RegexFlags::new(),
                            Some(pos),
                        )?)
                    }
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        // Optional `@graphName` suffix (`@basic` or `@enhanced`).
        let explicit_layer = if matches!(
            self.peek(),
            Some(LexToken {
                kind: TokKind::At,
                preceded_by_ws: false,
                ..
            })
        ) {
            self.next();
            let (gname, gpos) = self.expect_ident("expected graph name after '@'")?;
            let layer = match gname.as_str() {
                "basic" => GraphLayer::Basic,
                "enhanced" => GraphLayer::Enhanced,
                _ => {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(gpos),
                        format!("unknown graph name '{gname}' (expected 'basic' or 'enhanced')"),
                    ));
                }
            };
            self.explicit_layers.insert(layer);
            Some(layer)
        } else {
            None
        };

        // Optional `~relnName` suffix.
        let tilde_name = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Tilde)) {
            self.next();
            let (rname, _) = self.expect_ident("expected relation name after '~'")?;
            self.known_rels.insert(rname.clone());
            Some(rname)
        } else {
            None
        };

        // Optional `=edgeName` suffix.
        let edge_name = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Equals)) {
            let eq_pos = self.current_pos();
            self.next();
            let (ename, _) = self.expect_ident("expected edge name after '='")?;
            if !kind.allows_edge_name() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(eq_pos),
                    format!("relation '{op_str}' does not allow named edges ('={ename}')"),
                ));
            }
            if let Some(ref rn) = tilde_name
                && rn != &ename
            {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(eq_pos),
                    format!("relation specified both '~{rn}' and '={ename}' with different names"),
                ));
            }
            self.known_edges.insert(ename.clone());
            Some(ename)
        } else {
            None
        };

        let reln_name = tilde_name.or_else(|| edge_name.clone());

        // Target node or parenthesized subpattern.
        let target = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::LParen)) {
            self.next();
            let sub = self.parse_subpattern()?;
            self.consume_tok(TokKind::RParen, "expected ')' to close target subpattern")?;
            sub
        } else {
            self.parse_maybe_negated_child()?
        };

        Ok(RelExpr::Single {
            rel: GraphRel {
                kind,
                reln_filter,
                explicit_layer,
                reln_name,
                edge_name,
            },
            target: Box::new(target),
        })
    }

    fn parse_postprocess(&mut self) -> Result<PostProcess> {
        self.consume_tok(TokKind::DoubleColon, "expected '::'")?;
        let (kw, pos) = self.expect_ident("expected 'uniq', 'sort', or 'rsort' after '::'")?;
        let kind = match kw.as_str() {
            "uniq" => PostProcessKind::Uniq,
            "sort" => PostProcessKind::Sort,
            "rsort" => PostProcessKind::Rsort,
            _ => {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(pos),
                    format!(
                        "unknown post-processing directive '{kw}' (expected 'uniq', 'sort', or 'rsort')"
                    ),
                ));
            }
        };

        let mut keys = Vec::new();
        while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Ident(_))) {
            let (key, kpos) = self.expect_ident("expected postprocess key")?;
            let in_nodes = self.known_nodes.contains(&key);
            let in_edges_or_rels =
                self.known_edges.contains(&key) || self.known_rels.contains(&key);
            let in_vars = self.known_vars.contains(&key);
            if !in_nodes && !in_edges_or_rels && !in_vars {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(kpos),
                    format!(
                        "post-processing key '{key}' does not match any named node, edge, relation, or variable group in the pattern"
                    ),
                ));
            }
            let count =
                usize::from(in_nodes) + usize::from(in_edges_or_rels) + usize::from(in_vars);
            if count > 1 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(kpos),
                    format!(
                        "post-processing key '{key}' is ambiguous between node, edge/relation, and variable group"
                    ),
                ));
            }
            keys.push(key);
        }

        Ok(PostProcess { kind, keys })
    }

    fn consume_tok(&mut self, expected: TokKind, message: &str) -> Result<LexToken> {
        let tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(ENGINE_NAME, Some(self.current_pos()), message)
        })?;
        if tok.kind == expected {
            Ok(tok)
        } else {
            Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("{message}, found {:?}", tok.kind),
            ))
        }
    }

    fn expect_ident(&mut self, message: &str) -> Result<(String, usize)> {
        let tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(ENGINE_NAME, Some(self.current_pos()), message)
        })?;
        match tok.kind {
            TokKind::Ident(s) => Ok((s, tok.pos)),
            other => Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("{message}, found {other:?}"),
            )),
        }
    }
}

fn attach_rel(target: &mut SemgrexExpr, extra: RelExpr) {
    let slot = match target {
        SemgrexExpr::Node { rel_expr, .. } | SemgrexExpr::NodeDisj { rel_expr, .. } => rel_expr,
    };
    match slot.take() {
        None => *slot = Some(Box::new(extra)),
        Some(existing) => {
            *slot = Some(Box::new(RelExpr::And(vec![*existing, extra])));
        }
    }
}
