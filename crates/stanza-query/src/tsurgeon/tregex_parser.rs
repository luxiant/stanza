//! Pure-Rust CoreNLP Tregex lexer, recursive-descent parser, and AST compiler.

// DD:DQ-187 — Implements CoreNLP Tregex DSL lexer/parser with 1-indexed E501 diagnostics and StringMatcher reuse.
// DD:DQ-197 — Enforces substring /regex/ matching, extended Tregex operators, and E501 rejections for negated naming and Java extensions.

use std::collections::BTreeSet;

use stanza_resf_infra::{Result, StanzaError};

use crate::matcher::{RegexFlags, StringMatcher};

const TREGEX_ENGINE: &str = "tregex";

/// Path predicate for unbroken-category relations (`<+`, `>+`, `.+`, `,+`).
#[derive(Debug, Clone)]
pub(crate) struct PathCategoryPredicate {
    pub matcher: StringMatcher,
    pub basic_cat: bool,
    pub negated: bool,
}

/// Tree node relation operators supported by Tregex (`TregexParser.jj` / `Relation.java`).
#[derive(Debug, Clone)]
pub(crate) enum TregexRelation {
    /// Synthetic root relation binding the top-level pattern to the candidate root node.
    Root,
    /// `<` — immediate parent of.
    ParentOf,
    /// `>` — immediate child of.
    ChildOf,
    /// `<i` / `<-i` (`i != 0`) — `i`-th child (1-based from left, or negative from right).
    HasIthChild(isize),
    /// `>i` / `>-i` (`i != 0`) — `i`-th child of parent.
    IthChildOf(isize),
    /// `<:` — has only child.
    HasOnlyChild,
    /// `>:` — is only child of.
    OnlyChildOf,
    /// `<<` — dominates (proper descendant).
    Dominates,
    /// `>>` — dominated by (proper ancestor).
    DominatedBy,
    /// `<<,` — has leftmost descendant.
    HasLeftmostDescendant,
    /// `<<-` / ``<<` `` — has rightmost descendant.
    HasRightmostDescendant,
    /// `>>,` — is leftmost descendant of.
    LeftmostDescendantOf,
    /// `>>-` / ``>>` `` — is rightmost descendant of.
    RightmostDescendantOf,
    /// `<<:` — dominates along unbroken unary chain.
    UnaryDominates,
    /// `>>:` — dominated by along unbroken unary chain.
    UnaryDominatedBy,
    /// `<<<i` (`i != 0`) — ancestor of (or equal to) `i`-th leaf of this subtree.
    AncestorOfIthLeaf(isize),
    /// `$` — sister of (different child of same parent).
    Sister,
    /// `$+` / `$.` — immediate left sister of (searches immediate right sibling).
    ImmediateLeftSisterOf,
    /// `$-` / `$,` — immediate right sister of (searches immediate left sibling).
    ImmediateRightSisterOf,
    /// `$++` / `$..` — left sister of (searches right siblings).
    LeftSisterOf,
    /// `$--` / `$,,` — right sister of (searches left siblings).
    RightSisterOf,
    /// `.` — immediately precedes.
    ImmediatelyPrecedes,
    /// `..` — precedes.
    Precedes,
    /// `,` — immediately follows.
    ImmediatelyFollows,
    /// `,,` — follows.
    Follows,
    /// `<#` — immediately headed by (`CollinsHeadFinder`).
    ImmediatelyHeadedBy,
    /// `>#` — immediately heads (`CollinsHeadFinder`).
    ImmediatelyHeads,
    /// `<<#` — headed by (transitive `CollinsHeadFinder`).
    HeadedBy,
    /// `>>#` — heads (transitive `CollinsHeadFinder`).
    Heads,
    /// `==` — same node.
    Equals,
    /// `:` — pattern splitter (matches any node in the tree).
    PatternSplitter,
    /// `<=` — dominates or equals.
    DominatesOrEquals,
    /// `<+(cat)` — unbroken category dominates.
    UnbrokenCategoryDominates(PathCategoryPredicate),
    /// `>+(cat)` — unbroken category dominated by.
    UnbrokenCategoryDominatedBy(PathCategoryPredicate),
    /// `.+(cat)` — unbroken category precedes.
    UnbrokenCategoryPrecedes(PathCategoryPredicate),
    /// `,+(cat)` — unbroken category follows.
    UnbrokenCategoryFollows(PathCategoryPredicate),
}

/// Label matching specification for a Tregex node description.
#[derive(Debug, Clone)]
pub(crate) enum NodeMatcherSpec {
    /// Matches any node (`__` or `_`).
    Anything,
    /// Matches only the root node of the tree (`_ROOT_`).
    RootNode,
    /// Matches a node label with [`StringMatcher`] (exact, disjunction, or substring regex).
    Label(StringMatcher),
    /// Backreference `=name` requiring exact node identity with a previously bound node.
    Backref(String),
    /// Link `~name` requiring label equality (after optional `@` basic category) with a bound node.
    Link(String),
}

/// Regex capture group variable binding (`#groupNum%varName`).
#[derive(Debug, Clone)]
pub(crate) struct VarGroupBinding {
    pub group_num: usize,
    pub var_name: String,
}

/// A compiled Tregex node description with optional child relation expression.
#[derive(Debug, Clone)]
pub(crate) struct DescriptionNode {
    pub relation: TregexRelation,
    pub matcher: NodeMatcherSpec,
    pub negate_desc: bool,
    pub basic_cat: bool,
    pub name: Option<String>,
    pub var_groups: Vec<VarGroupBinding>,
    pub child: Option<Box<TregexExpr>>,
}

/// Compiled Tregex expression AST.
#[derive(Debug, Clone)]
pub(crate) enum TregexExpr {
    /// Single node description (reached via its relation).
    Description(Box<DescriptionNode>),
    /// Logical conjunction (`&` or whitespace juxtaposition).
    Conjunction(Vec<TregexExpr>),
    /// Logical disjunction (`|`).
    Disjunction(Vec<TregexExpr>),
    /// Negated relation expression (`!...`).
    Negated(Box<TregexExpr>),
    /// Optional relation expression (`?...`).
    Optional(Box<TregexExpr>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenKind {
    Relation(String),
    MultiRelation,
    RelWithStrArg(String),
    Number(isize),
    Identifier(String),
    Blank,
    RootNode,
    Regex(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Semicolon,
    Pipe,
    Ampersand,
    Bang,
    Question,
    At,
    Equals,
    Tilde,
    Hash,
    Percent,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    /// 1-indexed character position in the input pattern.
    pos: usize,
}

/// Compiles a CoreNLP Tregex pattern string into its AST and set of declared node names.
pub(crate) fn parse_tregex(input: &str) -> Result<(TregexExpr, BTreeSet<String>)> {
    if input.trim().is_empty() {
        return Err(StanzaError::query_parse(
            TREGEX_ENGINE,
            Some(1),
            "empty Tregex pattern",
        ));
    }
    let tokens = tokenize(input)?;
    let mut parser = Parser {
        tokens,
        idx: 0,
        under_negation: false,
        known_vars: BTreeSet::new(),
    };
    let expr = parser.parse_root()?;
    if let Some(tok) = parser.peek() {
        return Err(StanzaError::query_parse(
            TREGEX_ENGINE,
            Some(tok.pos),
            format!("unexpected trailing token {:?}", tok.kind),
        ));
    }
    Ok((expr, parser.known_vars))
}

fn tokenize(input: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < len {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        let pos = i + 1;

        // Check for Java CLI / custom extension flags accidentally passed as patterns.
        if ch == '-'
            && i + 1 < len
            && chars[i + 1].is_ascii_alphabetic()
            && matches!(
                slice_word(&chars, i).as_str(),
                "-hf" | "-hfArg" | "-trf" | "-macros"
            )
        {
            return Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(pos),
                format!(
                    "Java CoreNLP extension '{}' is not supported in pure-Rust Tregex",
                    slice_word(&chars, i)
                ),
            ));
        }

        // Regex literal `/.../`
        if ch == '/' {
            i += 1;
            let mut body = String::new();
            let mut closed = false;
            while i < len {
                let c = chars[i];
                if c == '\\' && i + 1 < len && chars[i + 1] == '/' {
                    body.push('/');
                    i += 2;
                } else if c == '\\' && i + 1 < len {
                    body.push(c);
                    body.push(chars[i + 1]);
                    i += 2;
                } else if c == '/' {
                    i += 1;
                    closed = true;
                    break;
                } else if c == '\n' || c == '\r' {
                    break;
                } else {
                    body.push(c);
                    i += 1;
                }
            }
            if !closed {
                return Err(StanzaError::query_parse(
                    TREGEX_ENGINE,
                    Some(pos),
                    "unterminated regular expression literal '/'",
                ));
            }
            tokens.push(Token {
                kind: TokenKind::Regex(body),
                pos,
            });
            continue;
        }

        // Multi-relation `<...`
        if starts_with(&chars, i, "<...") {
            tokens.push(Token {
                kind: TokenKind::MultiRelation,
                pos,
            });
            i += 4;
            continue;
        }

        // Relations with string argument: `<+`, `>+`, `.+`, `,+`
        if let Some(op) = match_prefix(&chars, i, &["<+", ">+", ".+", ",+"]) {
            tokens.push(Token {
                kind: TokenKind::RelWithStrArg(op.to_string()),
                pos,
            });
            i += op.len();
            continue;
        }

        // Longest-match standard relations (`TregexParser.jj:62`)
        if let Some(op) = match_prefix(
            &chars,
            i,
            &[
                "<<<", "<<,", "<<-", "<<`", "<<:", "<<#", ">>,", ">>-", ">>`", ">>:", ">>#", "$++",
                "$--", "$..", "$,,", "<<", ">>", "<,", "<-", "<`", "<:", "<#", "<=", ">,", ">-",
                ">`", ">:", ">#", "$+", "$-", "$.", "$,", "..", ",,", "==",
            ],
        ) {
            tokens.push(Token {
                kind: TokenKind::Relation(op.to_string()),
                pos,
            });
            i += op.len();
            continue;
        }

        // Single-character relations and punctuation
        match ch {
            '<' | '>' | '$' | '.' | ',' | ':' => {
                tokens.push(Token {
                    kind: TokenKind::Relation(ch.to_string()),
                    pos,
                });
                i += 1;
                continue;
            }
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    pos,
                });
                i += 1;
                continue;
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    pos,
                });
                i += 1;
                continue;
            }
            '[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    pos,
                });
                i += 1;
                continue;
            }
            ']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    pos,
                });
                i += 1;
                continue;
            }
            '{' => {
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    pos,
                });
                i += 1;
                continue;
            }
            '}' => {
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    pos,
                });
                i += 1;
                continue;
            }
            ';' => {
                tokens.push(Token {
                    kind: TokenKind::Semicolon,
                    pos,
                });
                i += 1;
                continue;
            }
            '|' => {
                tokens.push(Token {
                    kind: TokenKind::Pipe,
                    pos,
                });
                i += 1;
                continue;
            }
            '&' => {
                tokens.push(Token {
                    kind: TokenKind::Ampersand,
                    pos,
                });
                i += 1;
                continue;
            }
            '!' => {
                tokens.push(Token {
                    kind: TokenKind::Bang,
                    pos,
                });
                i += 1;
                continue;
            }
            '?' => {
                tokens.push(Token {
                    kind: TokenKind::Question,
                    pos,
                });
                i += 1;
                continue;
            }
            '@' => {
                tokens.push(Token {
                    kind: TokenKind::At,
                    pos,
                });
                i += 1;
                continue;
            }
            '=' => {
                tokens.push(Token {
                    kind: TokenKind::Equals,
                    pos,
                });
                i += 1;
                continue;
            }
            '~' => {
                tokens.push(Token {
                    kind: TokenKind::Tilde,
                    pos,
                });
                i += 1;
                continue;
            }
            '#' => {
                tokens.push(Token {
                    kind: TokenKind::Hash,
                    pos,
                });
                i += 1;
                continue;
            }
            '%' => {
                tokens.push(Token {
                    kind: TokenKind::Percent,
                    pos,
                });
                i += 1;
                continue;
            }
            _ => {}
        }

        // Special `_ROOT_`, `__`, or `_` wildcards.
        if ch == '_' {
            if starts_with(&chars, i, "_ROOT_")
                && (i + 6 == len || !is_ident_continue(chars[i + 6]))
            {
                tokens.push(Token {
                    kind: TokenKind::RootNode,
                    pos,
                });
                i += 6;
                continue;
            }
            if starts_with(&chars, i, "__") && (i + 2 == len || !is_ident_continue(chars[i + 2])) {
                tokens.push(Token {
                    kind: TokenKind::Blank,
                    pos,
                });
                i += 2;
                continue;
            }
            if i + 1 == len || !is_ident_continue(chars[i + 1]) {
                tokens.push(Token {
                    kind: TokenKind::Blank,
                    pos,
                });
                i += 1;
                continue;
            }
            return Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(pos),
                format!(
                    "unexpected underscore-prefixed token '{}'; use '__', '_', '_ROOT_', or a /regex/ literal",
                    slice_word(&chars, i)
                ),
            ));
        }

        // Signed or unsigned integer token (e.g. `<1`, `<-1`, `<<<4`, `#1`).
        if ch.is_ascii_digit() || (ch == '-' && i + 1 < len && chars[i + 1].is_ascii_digit()) {
            let start = i;
            if ch == '-' {
                i += 1;
            }
            while i < len && chars[i].is_ascii_digit() {
                i += 1;
            }
            // If immediately followed by identifier continuation chars (e.g., `1st`),
            // treat as an identifier? CoreNLP `<NUMBER>` only accepts pure digits;
            // if a non-digit ident char follows a digit-starting word, reject with E501.
            let num_str: String = chars[start..i].iter().collect();
            let val = num_str.parse::<isize>().map_err(|_| {
                StanzaError::query_parse(
                    TREGEX_ENGINE,
                    Some(pos),
                    format!("invalid integer literal '{num_str}'"),
                )
            })?;
            tokens.push(Token {
                kind: TokenKind::Number(val),
                pos,
            });
            continue;
        }

        // Identifier (may embed `|` for label disjunctions like `NN|NNS` when NOT immediately
        // after `=`, `~`, or `%`).
        if is_ident_start(ch) {
            let allow_pipe = !matches!(
                tokens.last().map(|t| &t.kind),
                Some(TokenKind::Equals | TokenKind::Tilde | TokenKind::Percent)
            );
            let start = i;
            i += 1;
            while i < len && is_ident_continue(chars[i]) && (allow_pipe || chars[i] != '|') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            tokens.push(Token {
                kind: TokenKind::Identifier(ident),
                pos,
            });
            continue;
        }

        return Err(StanzaError::query_parse(
            TREGEX_ENGINE,
            Some(pos),
            format!("unexpected character '{ch}'"),
        ));
    }

    Ok(tokens)
}

fn slice_word(chars: &[char], start: usize) -> String {
    let mut end = start;
    while end < chars.len() && !chars[end].is_whitespace() {
        end += 1;
    }
    chars[start..end].iter().collect()
}

fn starts_with(chars: &[char], idx: usize, s: &str) -> bool {
    for (j, expected) in (idx..).zip(s.chars()) {
        if j >= chars.len() || chars[j] != expected {
            return false;
        }
    }
    true
}

fn match_prefix<'a>(chars: &[char], idx: usize, candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|&cand| starts_with(chars, idx, cand))
}

fn is_ident_start(ch: char) -> bool {
    !ch.is_whitespace()
        && !ch.is_ascii_digit()
        && !matches!(
            ch,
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
}

fn is_ident_continue(ch: char) -> bool {
    !ch.is_whitespace()
        && !matches!(
            ch,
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
                | '{'
                | '}'
                | ';'
        )
}

struct Parser {
    tokens: Vec<Token>,
    idx: usize,
    under_negation: bool,
    known_vars: BTreeSet<String>,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.idx)
    }

    fn peek_at(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.idx + offset)
    }

    fn next(&mut self) -> Option<Token> {
        if self.idx < self.tokens.len() {
            let tok = self.tokens[self.idx].clone();
            self.idx += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn current_pos(&self) -> usize {
        self.peek()
            .map(|t| t.pos)
            .or_else(|| self.tokens.last().map(|t| t.pos))
            .unwrap_or(1)
    }

    fn parse_root(&mut self) -> Result<TregexExpr> {
        let original_known = self.known_vars.clone();
        let mut all_known = self.known_vars.clone();
        let mut nodes = Vec::new();

        let first = self.parse_sub_node(TregexRelation::Root)?;
        all_known.extend(self.known_vars.iter().cloned());
        nodes.push(TregexExpr::Description(Box::new(first)));

        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Pipe)) {
            self.next();
            self.known_vars = original_known.clone();
            let next_node = self.parse_sub_node(TregexRelation::Root)?;
            all_known.extend(self.known_vars.iter().cloned());
            nodes.push(TregexExpr::Description(Box::new(next_node)));
        }

        self.known_vars = all_known;
        if nodes.len() == 1 {
            // INVARIANT: `nodes.len() == 1` guarantees `pop()` returns `Some`.
            Ok(nodes.pop().expect("single root node"))
        } else {
            Ok(TregexExpr::Disjunction(nodes))
        }
    }

    fn parse_node(&mut self, rel: TregexRelation) -> Result<DescriptionNode> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
            self.next();
            let node = self.parse_sub_node(rel)?;
            self.expect_token(TokenKind::RParen, "')'")?;
            Ok(node)
        } else {
            self.parse_mod_description(rel)
        }
    }

    fn parse_sub_node(&mut self, rel: TregexRelation) -> Result<DescriptionNode> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
            self.next();
            let mut result = self.parse_sub_node(rel)?;
            self.expect_token(TokenKind::RParen, "')'")?;
            if self.starts_mod_child(0) {
                let extra = self.parse_children_disj(false)?;
                result.child = match result.child.take() {
                    Some(existing) => {
                        Some(Box::new(TregexExpr::Conjunction(vec![*existing, extra])))
                    }
                    None => Some(Box::new(extra)),
                };
            }
            Ok(result)
        } else {
            let mut result = self.parse_mod_description(rel)?;
            if self.starts_mod_child(0) {
                let child = self.parse_children_disj(false)?;
                result.child = Some(Box::new(child));
            }
            Ok(result)
        }
    }

    fn parse_mod_description(&mut self, rel: TregexRelation) -> Result<DescriptionNode> {
        let mut neg = false;
        let mut basic_cat = false;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Bang)) {
            self.next();
            neg = true;
        }
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::At)) {
            self.next();
            basic_cat = true;
        }
        self.parse_description(rel, neg, basic_cat)
    }

    fn parse_description(
        &mut self,
        rel: TregexRelation,
        negate_desc: bool,
        basic_cat: bool,
    ) -> Result<DescriptionNode> {
        let tok = self.peek().cloned().ok_or_else(|| {
            StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(self.current_pos()),
                "expected node description",
            )
        })?;

        match tok.kind {
            TokenKind::Identifier(_)
            | TokenKind::Regex(_)
            | TokenKind::Blank
            | TokenKind::RootNode => {
                self.next();
                let matcher = match tok.kind {
                    TokenKind::Blank => NodeMatcherSpec::Anything,
                    TokenKind::RootNode => NodeMatcherSpec::RootNode,
                    TokenKind::Regex(ref pat) => {
                        // DD:DQ-187 — CoreNLP Tregex `/regex/` uses substring find() semantics (full_match = false).
                        let sm = StringMatcher::regex(
                            TREGEX_ENGINE,
                            pat,
                            RegexFlags::new().with_full_match(false),
                            Some(tok.pos),
                        )?;
                        NodeMatcherSpec::Label(sm)
                    }
                    TokenKind::Identifier(ref ident) => {
                        if ident.contains('|') {
                            let alts: Vec<StringMatcher> =
                                ident.split('|').map(StringMatcher::literal).collect();
                            NodeMatcherSpec::Label(StringMatcher::any_of(alts))
                        } else {
                            NodeMatcherSpec::Label(StringMatcher::literal(ident.clone()))
                        }
                    }
                    _ => {
                        return Err(StanzaError::query_parse(
                            TREGEX_ENGINE,
                            Some(tok.pos),
                            "unexpected token in node description",
                        ));
                    }
                };

                // Optional `#groupNum%varName` captures.
                let mut var_groups = Vec::new();
                while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Hash)) {
                    let hash_pos = self.current_pos();
                    self.next();
                    let group_num = match self.next() {
                        Some(Token {
                            kind: TokenKind::Number(n),
                            pos,
                        }) => {
                            if n < 0 {
                                return Err(StanzaError::query_parse(
                                    TREGEX_ENGINE,
                                    Some(pos),
                                    format!(
                                        "regex capture group index must be non-negative, got {n}"
                                    ),
                                ));
                            }
                            n as usize
                        }
                        other => {
                            let pos = other.map(|t| t.pos).unwrap_or(hash_pos);
                            return Err(StanzaError::query_parse(
                                TREGEX_ENGINE,
                                Some(pos),
                                "expected capture group number after '#'",
                            ));
                        }
                    };
                    self.expect_token(TokenKind::Percent, "'%'")?;
                    let var_name = self.expect_var_name("variable name after '%'")?;
                    var_groups.push(VarGroupBinding {
                        group_num,
                        var_name,
                    });
                }

                // Optional `=name` node binding.
                let mut name = None;
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Equals)) {
                    let eq_pos = self.current_pos();
                    self.next();
                    let var = self.expect_var_name("node variable name after '='")?;
                    if self.under_negation {
                        return Err(StanzaError::query_parse(
                            TREGEX_ENGINE,
                            Some(eq_pos),
                            format!(
                                "named node '={var}' is not allowed inside a negated Tregex scope"
                            ),
                        ));
                    }
                    if !self.known_vars.insert(var.clone()) {
                        return Err(StanzaError::query_parse(
                            TREGEX_ENGINE,
                            Some(eq_pos),
                            format!("variable '{var}' has already been declared in this scope"),
                        ));
                    }
                    name = Some(var);
                }

                Ok(DescriptionNode {
                    relation: rel,
                    matcher,
                    negate_desc,
                    basic_cat,
                    name,
                    var_groups,
                    child: None,
                })
            }
            TokenKind::Tilde => {
                let tilde_pos = tok.pos;
                self.next();
                let linked = self.expect_var_name("linked node variable name after '~'")?;
                if !self.known_vars.contains(&linked) {
                    return Err(StanzaError::query_parse(
                        TREGEX_ENGINE,
                        Some(tilde_pos),
                        format!("variable '{linked}' was referenced via '~' before declaration"),
                    ));
                }
                let mut name = None;
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Equals)) {
                    let eq_pos = self.current_pos();
                    self.next();
                    let var = self.expect_var_name("node variable name after '='")?;
                    if self.under_negation {
                        return Err(StanzaError::query_parse(
                            TREGEX_ENGINE,
                            Some(eq_pos),
                            format!(
                                "named node '={var}' is not allowed inside a negated Tregex scope"
                            ),
                        ));
                    }
                    if !self.known_vars.insert(var.clone()) {
                        return Err(StanzaError::query_parse(
                            TREGEX_ENGINE,
                            Some(eq_pos),
                            format!("variable '{var}' has already been declared in this scope"),
                        ));
                    }
                    name = Some(var);
                }
                Ok(DescriptionNode {
                    relation: rel,
                    matcher: NodeMatcherSpec::Link(linked),
                    negate_desc,
                    basic_cat,
                    name,
                    var_groups: Vec::new(),
                    child: None,
                })
            }
            TokenKind::Equals => {
                let eq_pos = tok.pos;
                self.next();
                let var = self.expect_var_name("backreferenced node variable name after '='")?;
                if !self.known_vars.contains(&var) {
                    return Err(StanzaError::query_parse(
                        TREGEX_ENGINE,
                        Some(eq_pos),
                        format!("variable '{var}' was referenced via '=' before declaration"),
                    ));
                }
                Ok(DescriptionNode {
                    relation: rel,
                    matcher: NodeMatcherSpec::Backref(var),
                    negate_desc,
                    basic_cat,
                    name: None,
                    var_groups: Vec::new(),
                    child: None,
                })
            }
            _ => Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(tok.pos),
                format!("expected node description, found {:?}", tok.kind),
            )),
        }
    }

    fn parse_children_disj(&mut self, inside_group: bool) -> Result<TregexExpr> {
        let original_known = self.known_vars.clone();
        let mut all_known = self.known_vars.clone();
        let mut disjuncts = Vec::new();

        let first = self.parse_children_conj()?;
        all_known.extend(self.known_vars.iter().cloned());
        disjuncts.push(first);

        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Pipe)) {
            if !inside_group && !self.starts_mod_child(1) {
                // This `|` separates top-level root disjuncts rather than child relations.
                break;
            }
            self.next();
            self.known_vars = original_known.clone();
            let branch = self.parse_children_conj()?;
            all_known.extend(self.known_vars.iter().cloned());
            disjuncts.push(branch);
        }

        self.known_vars = all_known;
        if disjuncts.len() == 1 {
            // INVARIANT: `disjuncts.len() == 1` guarantees `pop()` returns `Some`.
            Ok(disjuncts.pop().expect("single disjunct"))
        } else {
            Ok(TregexExpr::Disjunction(disjuncts))
        }
    }

    fn parse_children_conj(&mut self) -> Result<TregexExpr> {
        let mut conjuncts = Vec::new();
        conjuncts.push(self.parse_mod_child()?);

        loop {
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Ampersand)) {
                self.next();
                conjuncts.push(self.parse_mod_child()?);
            } else if self.starts_mod_child(0) {
                conjuncts.push(self.parse_mod_child()?);
            } else {
                break;
            }
        }

        if conjuncts.len() == 1 {
            // INVARIANT: `conjuncts.len() == 1` guarantees `pop()` returns `Some`.
            Ok(conjuncts.pop().expect("single conjunct"))
        } else {
            Ok(TregexExpr::Conjunction(conjuncts))
        }
    }

    fn parse_mod_child(&mut self) -> Result<TregexExpr> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Bang)) {
            self.next();
            let prev = self.under_negation;
            self.under_negation = true;
            let inner = self.parse_mod_child();
            self.under_negation = prev;
            Ok(TregexExpr::Negated(Box::new(inner?)))
        } else if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Question)) {
            let q_pos = self.current_pos();
            self.next();
            if matches!(
                self.peek().map(|t| &t.kind),
                Some(TokenKind::Bang | TokenKind::Question)
            ) {
                return Err(StanzaError::query_parse(
                    TREGEX_ENGINE,
                    Some(q_pos),
                    "optional '?' cannot directly wrap '!' or '?'",
                ));
            }
            let inner = self.parse_child()?;
            Ok(TregexExpr::Optional(Box::new(inner)))
        } else {
            self.parse_child()
        }
    }

    fn parse_child(&mut self) -> Result<TregexExpr> {
        match self.peek().map(|t| &t.kind) {
            Some(TokenKind::LBracket) => {
                self.next();
                let expr = self.parse_children_disj(true)?;
                self.expect_token(TokenKind::RBracket, "']'")?;
                Ok(expr)
            }
            Some(TokenKind::LParen) => {
                self.next();
                let expr = self.parse_children_disj(true)?;
                self.expect_token(TokenKind::RParen, "')'")?;
                Ok(expr)
            }
            _ => self.parse_relation_expr(),
        }
    }

    fn parse_relation_expr(&mut self) -> Result<TregexExpr> {
        let tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(self.current_pos()),
                "expected Tregex relation",
            )
        })?;

        match tok.kind {
            TokenKind::Relation(mut sym) => {
                let num_arg = if let Some(Token {
                    kind: TokenKind::Number(n),
                    pos: num_pos,
                }) = self.peek().cloned()
                {
                    self.next();
                    Some((n, num_pos))
                } else {
                    None
                };

                let rel = if let Some((mut num, num_pos)) = num_arg {
                    if sym.ends_with('-') && sym.len() == 2 && (sym == "<-" || sym == ">-") {
                        sym.pop();
                        if num < 0 {
                            return Err(StanzaError::query_parse(
                                TREGEX_ENGINE,
                                Some(num_pos),
                                "double negative in child index relation",
                            ));
                        }
                        num = -num;
                    }
                    build_numeric_relation(&sym, num, tok.pos)?
                } else {
                    build_simple_relation(&sym, tok.pos)?
                };
                let child = self.parse_node(rel)?;
                Ok(TregexExpr::Description(Box::new(child)))
            }
            TokenKind::RelWithStrArg(sym) => {
                let pred = self.parse_path_category_predicate()?;
                let rel = match sym.as_str() {
                    "<+" => TregexRelation::UnbrokenCategoryDominates(pred),
                    ">+" => TregexRelation::UnbrokenCategoryDominatedBy(pred),
                    ".+" => TregexRelation::UnbrokenCategoryPrecedes(pred),
                    ",+" => TregexRelation::UnbrokenCategoryFollows(pred),
                    _ => {
                        return Err(StanzaError::query_parse(
                            TREGEX_ENGINE,
                            Some(tok.pos),
                            format!("unsupported string-argument relation '{sym}'"),
                        ));
                    }
                };
                let child = self.parse_node(rel)?;
                Ok(TregexExpr::Description(Box::new(child)))
            }
            TokenKind::MultiRelation => {
                self.expect_token(TokenKind::LBrace, "'{' after '<...'")?;
                let mut children = Vec::new();
                if !matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBrace)) {
                    loop {
                        let c = self.parse_node(TregexRelation::ParentOf)?;
                        children.push(c);
                        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Semicolon)) {
                            self.next();
                        } else {
                            break;
                        }
                    }
                }
                self.expect_token(TokenKind::RBrace, "'}' closing '<...{'")?;

                // Exact CoreNLP Relation.constructMultiRelation desugaring:
                // `<1 c1 & <2 c2 & ... & <k ck & !<_{k+1} __`
                let mut conjuncts = Vec::with_capacity(children.len() + 1);
                for (i, mut c) in children.into_iter().enumerate() {
                    c.relation = TregexRelation::HasIthChild((i + 1) as isize);
                    conjuncts.push(TregexExpr::Description(Box::new(c)));
                }
                let no_extra = DescriptionNode {
                    relation: TregexRelation::HasIthChild((conjuncts.len() + 1) as isize),
                    matcher: NodeMatcherSpec::Anything,
                    negate_desc: false,
                    basic_cat: false,
                    name: None,
                    var_groups: Vec::new(),
                    child: None,
                };
                conjuncts.push(TregexExpr::Negated(Box::new(TregexExpr::Description(
                    Box::new(no_extra),
                ))));
                Ok(TregexExpr::Conjunction(conjuncts))
            }
            _ => Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(tok.pos),
                format!("expected relation operator, found {:?}", tok.kind),
            )),
        }
    }

    fn parse_path_category_predicate(&mut self) -> Result<PathCategoryPredicate> {
        let delimiter = match self.peek().map(|t| &t.kind) {
            Some(TokenKind::LParen) => {
                self.next();
                Some(TokenKind::RParen)
            }
            Some(TokenKind::LBracket) => {
                self.next();
                Some(TokenKind::RBracket)
            }
            _ => None,
        };

        let mut negated = false;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Bang)) {
            self.next();
            negated = true;
        }

        let mut basic_cat = false;
        if delimiter.is_some() && matches!(self.peek().map(|t| &t.kind), Some(TokenKind::At)) {
            self.next();
            basic_cat = true;
        }

        let tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(self.current_pos()),
                "expected category argument for unbroken-category relation",
            )
        })?;

        let matcher = match tok.kind {
            TokenKind::Regex(pat) => StringMatcher::regex(
                TREGEX_ENGINE,
                &pat,
                RegexFlags::new().with_full_match(false),
                Some(tok.pos),
            )?,
            TokenKind::Blank if delimiter.is_some() => StringMatcher::any(),
            TokenKind::Identifier(ident) if delimiter.is_some() => {
                if ident.contains('|') {
                    let alts = ident.split('|').map(StringMatcher::literal).collect();
                    StringMatcher::any_of(alts)
                } else {
                    StringMatcher::literal(ident)
                }
            }
            _ => {
                return Err(StanzaError::query_parse(
                    TREGEX_ENGINE,
                    Some(tok.pos),
                    format!(
                        "expected regex or parenthesized category in unbroken-category relation, found {:?}",
                        tok.kind
                    ),
                ));
            }
        };

        if let Some(close) = delimiter {
            let expected = if close == TokenKind::RParen {
                "')'"
            } else {
                "']'"
            };
            self.expect_token(close, expected)?;
        }

        Ok(PathCategoryPredicate {
            matcher,
            basic_cat,
            negated,
        })
    }

    fn starts_mod_child(&self, mut offset: usize) -> bool {
        loop {
            match self.peek_at(offset).map(|t| &t.kind) {
                Some(
                    TokenKind::Relation(_)
                    | TokenKind::MultiRelation
                    | TokenKind::RelWithStrArg(_)
                    | TokenKind::LBracket,
                ) => return true,
                Some(TokenKind::Bang | TokenKind::Question | TokenKind::LParen) => {
                    offset += 1;
                }
                _ => return false,
            }
        }
    }

    fn expect_token(&mut self, expected: TokenKind, desc: &str) -> Result<()> {
        match self.next() {
            Some(tok) if tok.kind == expected => Ok(()),
            Some(tok) => Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(tok.pos),
                format!("expected {desc}, found {:?}", tok.kind),
            )),
            None => Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(self.current_pos()),
                format!("expected {desc}, reached end of pattern"),
            )),
        }
    }

    fn expect_var_name(&mut self, desc: &str) -> Result<String> {
        match self.next() {
            Some(Token {
                kind: TokenKind::Identifier(name),
                ..
            }) => Ok(name),
            Some(tok) => Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(tok.pos),
                format!("expected {desc}, found {:?}", tok.kind),
            )),
            None => Err(StanzaError::query_parse(
                TREGEX_ENGINE,
                Some(self.current_pos()),
                format!("expected {desc}, reached end of pattern"),
            )),
        }
    }
}

fn build_simple_relation(sym: &str, pos: usize) -> Result<TregexRelation> {
    match sym {
        "<" => Ok(TregexRelation::ParentOf),
        ">" => Ok(TregexRelation::ChildOf),
        "<," => Ok(TregexRelation::HasIthChild(1)),
        "<-" | "<`" => Ok(TregexRelation::HasIthChild(-1)),
        ">," => Ok(TregexRelation::IthChildOf(1)),
        ">-" | ">`" => Ok(TregexRelation::IthChildOf(-1)),
        "<:" => Ok(TregexRelation::HasOnlyChild),
        ">:" => Ok(TregexRelation::OnlyChildOf),
        "<<" => Ok(TregexRelation::Dominates),
        ">>" => Ok(TregexRelation::DominatedBy),
        "<<," => Ok(TregexRelation::HasLeftmostDescendant),
        "<<-" | "<<`" => Ok(TregexRelation::HasRightmostDescendant),
        ">>," => Ok(TregexRelation::LeftmostDescendantOf),
        ">>-" | ">>`" => Ok(TregexRelation::RightmostDescendantOf),
        "<<:" => Ok(TregexRelation::UnaryDominates),
        ">>:" => Ok(TregexRelation::UnaryDominatedBy),
        "$" => Ok(TregexRelation::Sister),
        "$+" | "$." => Ok(TregexRelation::ImmediateLeftSisterOf),
        "$-" | "$," => Ok(TregexRelation::ImmediateRightSisterOf),
        "$++" | "$.." => Ok(TregexRelation::LeftSisterOf),
        "$--" | "$,," => Ok(TregexRelation::RightSisterOf),
        "." => Ok(TregexRelation::ImmediatelyPrecedes),
        ".." => Ok(TregexRelation::Precedes),
        "," => Ok(TregexRelation::ImmediatelyFollows),
        ",," => Ok(TregexRelation::Follows),
        "<#" => Ok(TregexRelation::ImmediatelyHeadedBy),
        ">#" => Ok(TregexRelation::ImmediatelyHeads),
        "<<#" => Ok(TregexRelation::HeadedBy),
        ">>#" => Ok(TregexRelation::Heads),
        "==" => Ok(TregexRelation::Equals),
        ":" => Ok(TregexRelation::PatternSplitter),
        "<=" => Ok(TregexRelation::DominatesOrEquals),
        "<<<" => Err(StanzaError::query_parse(
            TREGEX_ENGINE,
            Some(pos),
            "relation '<<<' requires a non-zero integer leaf index",
        )),
        _ => Err(StanzaError::query_parse(
            TREGEX_ENGINE,
            Some(pos),
            format!("unsupported Tregex relation '{sym}'"),
        )),
    }
}

fn build_numeric_relation(sym: &str, num: isize, pos: usize) -> Result<TregexRelation> {
    if num == 0 {
        return Err(StanzaError::query_parse(
            TREGEX_ENGINE,
            Some(pos),
            format!("numeric index for relation '{sym}' must be non-zero (1-based or negative)"),
        ));
    }
    match sym {
        "<" => Ok(TregexRelation::HasIthChild(num)),
        ">" => Ok(TregexRelation::IthChildOf(num)),
        "<<<" => Ok(TregexRelation::AncestorOfIthLeaf(num)),
        _ => Err(StanzaError::query_parse(
            TREGEX_ENGINE,
            Some(pos),
            format!("relation '{sym}' does not accept a numeric argument '{num}'"),
        )),
    }
}
