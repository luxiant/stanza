//! Lexer and recursive-descent parser for the TokensRegex DSL.

// DD:DQ-174 — Parses CoreNLP TokensRegex token and sequence syntax with 1-indexed E501 errors and strict Java-extension rejection.

use stanza_resf_infra::{Result, StanzaError};

use crate::attr::AttrKey;
use crate::matcher::{RegexFlags, StringMatcher};

const ENGINE_NAME: &str = "tokensregex";

/// Metadata for a capturing group assigned during parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GroupMeta {
    pub(crate) index: usize,
    pub(crate) name: Option<String>,
}

/// Parsed TokensRegex sequence AST paired with capturing group metadata.
#[derive(Debug, Clone)]
pub(crate) struct ParsedPattern {
    pub(crate) expr: SeqExpr,
    pub(crate) groups: Vec<GroupMeta>,
}

/// Sequence-level expression node.
#[derive(Debug, Clone)]
pub(crate) enum SeqExpr {
    /// Matches a single syntactic word using `NodeExpr`.
    Token(NodeExpr),
    /// Matches at sentence start (`pos == 0`).
    StartAnchor,
    /// Matches at sentence end (`pos == len`).
    EndAnchor,
    /// Sequential concatenation (`A B C`).
    Concat(Vec<SeqExpr>),
    /// Disjunction (`A | B`), tried left-to-right.
    Or(Vec<SeqExpr>),
    /// Conjunction (`A & B`), requiring identical matched spans.
    And(Vec<SeqExpr>),
    /// Capturing or non-capturing group.
    Group {
        group_id: Option<usize>,
        inner: Box<SeqExpr>,
    },
    /// Quantified repetition (`?`, `*`, `+`, `{m}`, `{m,}`, `{m,n}`, greedy or reluctant).
    Repeat {
        inner: Box<SeqExpr>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
}

/// Single-token predicate expression inside `[...]`.
#[derive(Debug, Clone)]
pub(crate) enum NodeExpr {
    /// Wildcard token `[]`.
    Any,
    /// Single attribute condition.
    Attr(AttrPred),
    /// Logical negation (`!expr`).
    Not(Box<NodeExpr>),
    /// Logical conjunction (`expr1 & expr2`).
    And(Vec<NodeExpr>),
    /// Logical disjunction (`expr1 | expr2`).
    Or(Vec<NodeExpr>),
}

/// Single attribute predicate over a [`crate::attr::WordView`].
#[derive(Debug, Clone)]
pub(crate) struct AttrPred {
    pub(crate) key: AttrKey,
    pub(crate) op: AttrOp,
}

/// Attribute comparison operator.
#[derive(Debug, Clone)]
pub(crate) enum AttrOp {
    /// String literal or regex match (attribute must exist).
    Match(StringMatcher),
    /// Numeric comparison (`<=`, `>=`, `>`, `<`, `==`, `!=`).
    Numeric { cmp: NumericCmp, value: f64 },
    /// Special predicate (`::IS_NUM`, `::IS_NIL`/`::NOT_EXISTS`, `::EXISTS`/`::NOT_NIL`).
    Special(SpecialPred),
}

/// Numeric comparison operators supported by CoreNLP `NumericAnnotationPattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumericCmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// Special CoreNLP `::` attribute predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecialPred {
    IsNum,
    IsNil,
    Exists,
}

#[derive(Debug, Clone, PartialEq)]
struct LexToken {
    kind: TokenKind,
    /// 1-indexed character position in the pattern string.
    pos: usize,
}

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    LParen,
    RParen,
    NonCapOpen,
    NamedCapOpen(String),
    Pipe,
    DoublePipe,
    Amp,
    DoubleAmp,
    Bang,
    Caret,
    Dollar,
    Question,
    Star,
    Plus,
    Comma,
    Semicolon,
    Colon,
    DoubleColon,
    NumCmp(NumericCmp),
    QuotedString(String),
    Regex { pattern: String, flags: RegexFlags },
    Ident(String),
    Number(String),
}

pub(crate) fn parse_pattern(input: &str, case_insensitive: bool) -> Result<ParsedPattern> {
    if input.trim().is_empty() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(1),
            "pattern must not be empty",
        ));
    }
    let tokens = lex(input, case_insensitive)?;
    if tokens.is_empty() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(1),
            "pattern must not be empty",
        ));
    }
    let mut parser = Parser {
        tokens,
        cursor: 0,
        case_insensitive,
        groups: Vec::new(),
    };
    let expr = parser.parse_seq_disj_conj()?;
    if let Some(tok) = parser.peek() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(tok.pos),
            format!("unexpected trailing token {:?}", tok.kind),
        ));
    }
    Ok(ParsedPattern {
        expr,
        groups: parser.groups,
    })
}

fn lex(input: &str, default_case_insensitive: bool) -> Result<Vec<LexToken>> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        let pos = i + 1;

        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        // Reject CoreNLP Java runtime extensions explicitly with E501.
        if ch == '{' && i + 1 < chars.len() && chars[i + 1] == '{' {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                "Java expression blocks '{{ ... }}' are not supported",
            ));
        }
        if ch == '=' && i + 2 < chars.len() && chars[i + 1] == '=' && chars[i + 2] == '>' {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                "Java rule action operator '==>' is not supported",
            ));
        }
        if ch == '=' && i + 1 < chars.len() && chars[i + 1] == '>' {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                "Java value-binding operator '=>' is not supported",
            ));
        }
        if ch == '\\' {
            if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(pos),
                    "sequence backreferences (\\1, \\2, ...) are not supported",
                ));
            }
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                "unexpected backslash outside quoted string or regex literal",
            ));
        }

        match ch {
            '[' => {
                tokens.push(LexToken {
                    kind: TokenKind::LBracket,
                    pos,
                });
                i += 1;
            }
            ']' => {
                tokens.push(LexToken {
                    kind: TokenKind::RBracket,
                    pos,
                });
                i += 1;
            }
            '{' => {
                tokens.push(LexToken {
                    kind: TokenKind::LBrace,
                    pos,
                });
                i += 1;
            }
            '}' => {
                tokens.push(LexToken {
                    kind: TokenKind::RBrace,
                    pos,
                });
                i += 1;
            }
            ')' => {
                tokens.push(LexToken {
                    kind: TokenKind::RParen,
                    pos,
                });
                i += 1;
            }
            '(' => {
                if i + 1 < chars.len() && chars[i + 1] == '?' {
                    if i + 2 < chars.len() && chars[i + 2] == ':' {
                        tokens.push(LexToken {
                            kind: TokenKind::NonCapOpen,
                            pos,
                        });
                        i += 3;
                    } else if i + 2 < chars.len() && chars[i + 2] == '$' {
                        let name_start = i + 3;
                        let mut j = name_start;
                        while j < chars.len()
                            && (chars[j].is_ascii_alphanumeric() || chars[j] == '_')
                        {
                            j += 1;
                        }
                        if j == name_start {
                            return Err(StanzaError::query_parse(
                                ENGINE_NAME,
                                Some(pos),
                                "expected group variable name after '(?$'",
                            ));
                        }
                        let var_name: String = chars[name_start..j].iter().collect();
                        tokens.push(LexToken {
                            kind: TokenKind::NamedCapOpen(format!("${var_name}")),
                            pos,
                        });
                        i = j;
                    } else {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(pos),
                            "unsupported group modifier '(?...' (only '(?:' and '(?$name' are supported)",
                        ));
                    }
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::LParen,
                        pos,
                    });
                    i += 1;
                }
            }
            '|' => {
                if i + 1 < chars.len() && chars[i + 1] == '|' {
                    tokens.push(LexToken {
                        kind: TokenKind::DoublePipe,
                        pos,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::Pipe,
                        pos,
                    });
                    i += 1;
                }
            }
            '&' => {
                if i + 1 < chars.len() && chars[i + 1] == '&' {
                    tokens.push(LexToken {
                        kind: TokenKind::DoubleAmp,
                        pos,
                    });
                    i += 2;
                } else if i + 1 < chars.len() && chars[i + 1].is_ascii_alphabetic() {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(pos),
                        "Java action calls such as '&annotate(...)' are not supported",
                    ));
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::Amp,
                        pos,
                    });
                    i += 1;
                }
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(LexToken {
                        kind: TokenKind::NumCmp(NumericCmp::Ne),
                        pos,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::Bang,
                        pos,
                    });
                    i += 1;
                }
            }
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(LexToken {
                        kind: TokenKind::NumCmp(NumericCmp::Eq),
                        pos,
                    });
                    i += 2;
                } else {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(pos),
                        "unexpected '=' (use ':' for attribute matching or '==' for numeric equality)",
                    ));
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(LexToken {
                        kind: TokenKind::NumCmp(NumericCmp::Le),
                        pos,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::NumCmp(NumericCmp::Lt),
                        pos,
                    });
                    i += 1;
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(LexToken {
                        kind: TokenKind::NumCmp(NumericCmp::Ge),
                        pos,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::NumCmp(NumericCmp::Gt),
                        pos,
                    });
                    i += 1;
                }
            }
            '^' => {
                tokens.push(LexToken {
                    kind: TokenKind::Caret,
                    pos,
                });
                i += 1;
            }
            '$' => {
                if i + 1 < chars.len()
                    && (chars[i + 1].is_ascii_alphanumeric()
                        || chars[i + 1] == '_'
                        || chars[i + 1] == '$')
                {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(pos),
                        "unbound environment variable reference '$...' is not supported",
                    ));
                }
                tokens.push(LexToken {
                    kind: TokenKind::Dollar,
                    pos,
                });
                i += 1;
            }
            '?' => {
                tokens.push(LexToken {
                    kind: TokenKind::Question,
                    pos,
                });
                i += 1;
            }
            '*' => {
                tokens.push(LexToken {
                    kind: TokenKind::Star,
                    pos,
                });
                i += 1;
            }
            '+' => {
                // Leading '+' before a digit immediately following a numeric comparison operator
                // is parsed as part of a signed number; otherwise it is the '+' quantifier.
                let after_cmp =
                    matches!(tokens.last().map(|t| &t.kind), Some(TokenKind::NumCmp(_)));
                if after_cmp && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                    let (num, next_i) = scan_number(&chars, i, pos)?;
                    tokens.push(LexToken {
                        kind: TokenKind::Number(num),
                        pos,
                    });
                    i = next_i;
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::Plus,
                        pos,
                    });
                    i += 1;
                }
            }
            ',' => {
                tokens.push(LexToken {
                    kind: TokenKind::Comma,
                    pos,
                });
                i += 1;
            }
            ';' => {
                tokens.push(LexToken {
                    kind: TokenKind::Semicolon,
                    pos,
                });
                i += 1;
            }
            ':' => {
                if i + 1 < chars.len() && chars[i + 1] == ':' {
                    tokens.push(LexToken {
                        kind: TokenKind::DoubleColon,
                        pos,
                    });
                    i += 2;
                } else {
                    tokens.push(LexToken {
                        kind: TokenKind::Colon,
                        pos,
                    });
                    i += 1;
                }
            }
            '"' => {
                let (s, next_i) = scan_quoted_string(&chars, i, pos)?;
                tokens.push(LexToken {
                    kind: TokenKind::QuotedString(s),
                    pos,
                });
                i = next_i;
            }
            '/' => {
                let (pattern, flags, next_i) =
                    scan_regex_literal(&chars, i, pos, default_case_insensitive)?;
                tokens.push(LexToken {
                    kind: TokenKind::Regex { pattern, flags },
                    pos,
                });
                i = next_i;
            }
            '-' => {
                if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                    let (num, next_i) = scan_number(&chars, i, pos)?;
                    tokens.push(LexToken {
                        kind: TokenKind::Number(num),
                        pos,
                    });
                    i = next_i;
                } else {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(pos),
                        "unexpected '-' (quote punctuation literals like \"-\" or /-/ )",
                    ));
                }
            }
            c if c.is_ascii_digit() => {
                let (num, next_i) = scan_number(&chars, i, pos)?;
                tokens.push(LexToken {
                    kind: TokenKind::Number(num),
                    pos,
                });
                i = next_i;
            }
            c if is_ident_start(c) => {
                let mut j = i + 1;
                while j < chars.len() && is_ident_continue(chars[j]) {
                    j += 1;
                }
                let text: String = chars[i..j].iter().collect();
                tokens.push(LexToken {
                    kind: TokenKind::Ident(text),
                    pos,
                });
                i = j;
            }
            other => {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(pos),
                    format!(
                        "unexpected character '{other}' (wrap punctuation literals in quotes or /.../)"
                    ),
                ));
            }
        }
    }

    Ok(tokens)
}

fn is_ident_start(c: char) -> bool {
    c == '_' || c.is_alphabetic()
}

fn is_ident_continue(c: char) -> bool {
    c == '_' || c == '.' || c == '-' || c.is_alphanumeric()
}

fn scan_number(chars: &[char], start: usize, pos: usize) -> Result<(String, usize)> {
    let mut i = start;
    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
        i += 1;
    }
    let digits_start = i;
    while i < chars.len() && chars[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits_start {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(pos),
            "expected digits in numeric literal",
        ));
    }
    if i < chars.len() && chars[i] == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
        i += 1;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
    }
    // Check if alphanumeric tail makes it an identifier (e.g., "3rd").
    if i < chars.len() && (chars[i].is_alphabetic() || chars[i] == '_') {
        while i < chars.len() && is_ident_continue(chars[i]) {
            i += 1;
        }
    }
    let text: String = chars[start..i].iter().collect();
    Ok((text, i))
}

fn scan_quoted_string(chars: &[char], start: usize, pos: usize) -> Result<(String, usize)> {
    let mut i = start + 1;
    let mut out = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '"' {
            return Ok((out, i + 1));
        }
        if ch == '\n' || ch == '\r' {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                "unterminated quoted string literal",
            ));
        }
        if ch == '\\' {
            if i + 1 >= chars.len() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(pos),
                    "unterminated escape sequence in quoted string literal",
                ));
            }
            let next = chars[i + 1];
            match next {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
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
        "unterminated quoted string literal",
    ))
}

fn scan_regex_literal(
    chars: &[char],
    start: usize,
    pos: usize,
    default_case_insensitive: bool,
) -> Result<(String, RegexFlags, usize)> {
    let mut i = start + 1;
    let mut out = String::new();
    let mut closed = false;

    while i < chars.len() {
        let ch = chars[i];
        if ch == '/' {
            closed = true;
            i += 1;
            break;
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
            let next = chars[i + 1];
            if next == '/' {
                out.push('/');
            } else {
                out.push('\\');
                out.push(next);
            }
            i += 2;
        } else {
            out.push(ch);
            i += 1;
        }
    }

    if !closed {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(pos),
            "unterminated regex literal '/.../'",
        ));
    }

    let mut flags = RegexFlags::new().with_case_insensitive(default_case_insensitive);
    while i < chars.len() && chars[i].is_ascii_alphabetic() {
        let flag_pos = i + 1;
        match chars[i] {
            'i' => flags = flags.with_case_insensitive(true),
            'm' => flags = flags.with_multiline(true),
            's' => flags = flags.with_dot_matches_new_line(true),
            other => {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(flag_pos),
                    format!("unsupported regex flag '{other}' (supported flags: i, m, s)"),
                ));
            }
        }
        i += 1;
    }

    Ok((out, flags, i))
}

struct QuantifierSpec {
    min: usize,
    max: Option<usize>,
    greedy: bool,
    pos: usize,
}

struct Parser {
    tokens: Vec<LexToken>,
    cursor: usize,
    case_insensitive: bool,
    groups: Vec<GroupMeta>,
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

    fn parse_seq_disj_conj(&mut self) -> Result<SeqExpr> {
        let mut disj_branches = Vec::new();
        let mut conj_branches = vec![self.parse_seq_concat()?];

        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Amp | TokenKind::DoubleAmp => {
                    self.next();
                    conj_branches.push(self.parse_seq_concat()?);
                }
                TokenKind::Pipe | TokenKind::DoublePipe => {
                    self.next();
                    if conj_branches.len() == 1 {
                        if let Some(single) = conj_branches.pop() {
                            disj_branches.push(single);
                        }
                    } else {
                        disj_branches.push(SeqExpr::And(std::mem::take(&mut conj_branches)));
                    }
                    conj_branches.push(self.parse_seq_concat()?);
                }
                _ => break,
            }
        }

        if conj_branches.len() == 1 {
            if let Some(single) = conj_branches.pop() {
                disj_branches.push(single);
            }
        } else {
            disj_branches.push(SeqExpr::And(conj_branches));
        }

        if disj_branches.len() == 1 {
            disj_branches.pop().ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(self.current_pos()),
                    "expected sequence expression",
                )
            })
        } else {
            Ok(SeqExpr::Or(disj_branches))
        }
    }

    fn parse_seq_concat(&mut self) -> Result<SeqExpr> {
        let mut items = Vec::new();
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Pipe
                | TokenKind::DoublePipe
                | TokenKind::Amp
                | TokenKind::DoubleAmp
                | TokenKind::RParen => break,
                _ => {
                    items.push(self.parse_seq_quantified()?);
                }
            }
        }
        if items.is_empty() {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected token or group expression",
            ));
        }
        if items.len() == 1 {
            items.pop().ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(self.current_pos()),
                    "expected token or group expression",
                )
            })
        } else {
            Ok(SeqExpr::Concat(items))
        }
    }

    fn parse_seq_quantified(&mut self) -> Result<SeqExpr> {
        let atom = self.parse_seq_atom()?;
        let is_anchor = matches!(atom, SeqExpr::StartAnchor | SeqExpr::EndAnchor);

        let quant = self.try_parse_quantifier()?;
        if let Some(q) = quant {
            if is_anchor {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(q.pos),
                    "quantifiers cannot be applied to boundary anchors '^' or '$'",
                ));
            }
            // Reject chained quantifiers such as `a++` or `a**`.
            if matches!(
                self.peek().map(|t| &t.kind),
                Some(TokenKind::Star | TokenKind::Plus | TokenKind::Question | TokenKind::LBrace)
            ) {
                let extra_pos = self.current_pos();
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(extra_pos),
                    "unexpected consecutive quantifier",
                ));
            }
            Ok(SeqExpr::Repeat {
                inner: Box::new(atom),
                min: q.min,
                max: q.max,
                greedy: q.greedy,
            })
        } else {
            Ok(atom)
        }
    }

    fn try_parse_quantifier(&mut self) -> Result<Option<QuantifierSpec>> {
        let Some(tok) = self.peek() else {
            return Ok(None);
        };
        let qpos = tok.pos;
        let (min, max) = match tok.kind {
            TokenKind::Question => {
                self.next();
                (0, Some(1))
            }
            TokenKind::Star => {
                self.next();
                (0, None)
            }
            TokenKind::Plus => {
                self.next();
                (1, None)
            }
            TokenKind::LBrace => {
                self.next();
                let min_tok = self.next().ok_or_else(|| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(qpos),
                        "expected non-negative integer in '{m,n}' quantifier",
                    )
                })?;
                let min = parse_nonneg_usize(&min_tok)?;
                let max = match self.peek().map(|t| &t.kind) {
                    Some(TokenKind::RBrace) => {
                        self.next();
                        Some(min)
                    }
                    Some(TokenKind::Comma) => {
                        self.next();
                        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBrace)) {
                            self.next();
                            None
                        } else {
                            let max_tok = self.next().ok_or_else(|| {
                                StanzaError::query_parse(
                                    ENGINE_NAME,
                                    Some(self.current_pos()),
                                    "expected upper bound or '}' in quantifier",
                                )
                            })?;
                            let max_val = parse_nonneg_usize(&max_tok)?;
                            if max_val < min {
                                return Err(StanzaError::query_parse(
                                    ENGINE_NAME,
                                    Some(qpos),
                                    format!(
                                        "invalid quantifier bounds '{{{min},{max_val}}}': upper bound is less than lower bound"
                                    ),
                                ));
                            }
                            self.expect_token(
                                TokenKind::RBrace,
                                "expected '}' to close quantifier",
                            )?;
                            Some(max_val)
                        }
                    }
                    _ => {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(self.current_pos()),
                            "expected ',' or '}' in quantifier",
                        ));
                    }
                };
                (min, max)
            }
            _ => return Ok(None),
        };

        let greedy = if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Question)) {
            self.next();
            false
        } else {
            true
        };

        Ok(Some(QuantifierSpec {
            min,
            max,
            greedy,
            pos: qpos,
        }))
    }

    fn parse_seq_atom(&mut self) -> Result<SeqExpr> {
        let tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "unexpected end of pattern",
            )
        })?;

        match tok.kind {
            TokenKind::Caret => Ok(SeqExpr::StartAnchor),
            TokenKind::Dollar => Ok(SeqExpr::EndAnchor),
            TokenKind::LBracket => {
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBracket)) {
                    self.next();
                    Ok(SeqExpr::Token(NodeExpr::Any))
                } else {
                    let node = self.parse_node_disj_conj()?;
                    self.expect_token(
                        TokenKind::RBracket,
                        "expected ']' to close token predicate",
                    )?;
                    Ok(SeqExpr::Token(node))
                }
            }
            TokenKind::LParen => {
                let group_id = self.groups.len() + 1;
                self.groups.push(GroupMeta {
                    index: group_id,
                    name: None,
                });
                let inner = self.parse_seq_disj_conj()?;
                self.expect_token(TokenKind::RParen, "expected ')' to close group")?;
                Ok(SeqExpr::Group {
                    group_id: Some(group_id),
                    inner: Box::new(inner),
                })
            }
            TokenKind::NonCapOpen => {
                let inner = self.parse_seq_disj_conj()?;
                self.expect_token(
                    TokenKind::RParen,
                    "expected ')' to close non-capturing group",
                )?;
                Ok(SeqExpr::Group {
                    group_id: None,
                    inner: Box::new(inner),
                })
            }
            TokenKind::NamedCapOpen(name) => {
                let group_id = self.groups.len() + 1;
                self.groups.push(GroupMeta {
                    index: group_id,
                    name: Some(name),
                });
                let inner = self.parse_seq_disj_conj()?;
                self.expect_token(
                    TokenKind::RParen,
                    "expected ')' to close named capturing group",
                )?;
                Ok(SeqExpr::Group {
                    group_id: Some(group_id),
                    inner: Box::new(inner),
                })
            }
            TokenKind::QuotedString(val) | TokenKind::Ident(val) | TokenKind::Number(val) => {
                let matcher = self.make_literal_matcher(val);
                Ok(SeqExpr::Token(NodeExpr::Attr(AttrPred {
                    key: AttrKey::Word,
                    op: AttrOp::Match(matcher),
                })))
            }
            TokenKind::Regex { pattern, flags } => {
                let matcher = StringMatcher::regex(ENGINE_NAME, &pattern, flags, Some(tok.pos))?;
                Ok(SeqExpr::Token(NodeExpr::Attr(AttrPred {
                    key: AttrKey::Word,
                    op: AttrOp::Match(matcher),
                })))
            }
            other => Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("unexpected token {other:?} in sequence expression"),
            )),
        }
    }

    fn parse_node_disj_conj(&mut self) -> Result<NodeExpr> {
        let mut disj = Vec::new();
        let mut conj = vec![self.parse_node_unary()?];

        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Amp | TokenKind::DoubleAmp => {
                    self.next();
                    conj.push(self.parse_node_unary()?);
                }
                TokenKind::Pipe | TokenKind::DoublePipe => {
                    self.next();
                    if conj.len() == 1 {
                        if let Some(single) = conj.pop() {
                            disj.push(single);
                        }
                    } else {
                        disj.push(NodeExpr::And(std::mem::take(&mut conj)));
                    }
                    conj.push(self.parse_node_unary()?);
                }
                _ => break,
            }
        }

        if conj.len() == 1 {
            if let Some(single) = conj.pop() {
                disj.push(single);
            }
        } else {
            disj.push(NodeExpr::And(conj));
        }

        if disj.len() == 1 {
            disj.pop().ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(self.current_pos()),
                    "expected token predicate inside '[...]'",
                )
            })
        } else {
            Ok(NodeExpr::Or(disj))
        }
    }

    fn parse_node_unary(&mut self) -> Result<NodeExpr> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Bang)) {
            self.next();
            let inner = self.parse_node_unary()?;
            Ok(NodeExpr::Not(Box::new(inner)))
        } else {
            self.parse_node_primary()
        }
    }

    fn parse_node_primary(&mut self) -> Result<NodeExpr> {
        let Some(tok) = self.peek() else {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "unexpected end of token predicate",
            ));
        };

        match &tok.kind {
            TokenKind::LParen => {
                self.next();
                let inner = self.parse_node_disj_conj()?;
                self.expect_token(
                    TokenKind::RParen,
                    "expected ')' to close parenthesized token predicate",
                )?;
                Ok(inner)
            }
            TokenKind::LBrace => {
                let open_pos = tok.pos;
                self.next();
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBrace)) {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(open_pos),
                        "empty attribute map '{}' inside '[...]' is not allowed (use '[]' for wildcard)",
                    ));
                }
                let mut preds = vec![NodeExpr::Attr(self.parse_attr_pred()?)];
                while matches!(
                    self.peek().map(|t| &t.kind),
                    Some(TokenKind::Comma | TokenKind::Semicolon)
                ) {
                    self.next();
                    preds.push(NodeExpr::Attr(self.parse_attr_pred()?));
                }
                self.expect_token(TokenKind::RBrace, "expected '}' to close attribute map")?;
                if preds.len() == 1 {
                    preds.pop().ok_or_else(|| {
                        StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(open_pos),
                            "expected attribute predicate",
                        )
                    })
                } else {
                    Ok(NodeExpr::And(preds))
                }
            }
            TokenKind::Ident(_) => {
                // Distinguish `attr:value` / `attr::PRED` / `attr>=num` from bare word shorthand.
                let is_attr = matches!(
                    self.peek_at(1).map(|t| &t.kind),
                    Some(TokenKind::Colon | TokenKind::DoubleColon | TokenKind::NumCmp(_))
                );
                if is_attr {
                    Ok(NodeExpr::Attr(self.parse_attr_pred()?))
                } else {
                    let word_tok = self.next().ok_or_else(|| {
                        StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(self.current_pos()),
                            "expected word literal",
                        )
                    })?;
                    let TokenKind::Ident(val) = word_tok.kind else {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(word_tok.pos),
                            "expected word literal",
                        ));
                    };
                    Ok(NodeExpr::Attr(AttrPred {
                        key: AttrKey::Word,
                        op: AttrOp::Match(self.make_literal_matcher(val)),
                    }))
                }
            }
            TokenKind::QuotedString(_) | TokenKind::Number(_) => {
                let lit_tok = self.next().ok_or_else(|| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(self.current_pos()),
                        "expected string literal",
                    )
                })?;
                let val = match lit_tok.kind {
                    TokenKind::QuotedString(s) | TokenKind::Number(s) => s,
                    _ => {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(lit_tok.pos),
                            "expected string literal",
                        ));
                    }
                };
                Ok(NodeExpr::Attr(AttrPred {
                    key: AttrKey::Word,
                    op: AttrOp::Match(self.make_literal_matcher(val)),
                }))
            }
            TokenKind::Regex { .. } => {
                let re_tok = self.next().ok_or_else(|| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(self.current_pos()),
                        "expected regex literal",
                    )
                })?;
                let TokenKind::Regex { pattern, flags } = re_tok.kind else {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(re_tok.pos),
                        "expected regex literal",
                    ));
                };
                let matcher = StringMatcher::regex(ENGINE_NAME, &pattern, flags, Some(re_tok.pos))?;
                Ok(NodeExpr::Attr(AttrPred {
                    key: AttrKey::Word,
                    op: AttrOp::Match(matcher),
                }))
            }
            other => Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("unexpected token {other:?} inside '[...]'"),
            )),
        }
    }

    fn parse_attr_pred(&mut self) -> Result<AttrPred> {
        let key_tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                "expected attribute name",
            )
        })?;
        let key_name = match key_tok.kind {
            TokenKind::Ident(name) => name,
            other => {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(key_tok.pos),
                    format!("expected attribute name, found {other:?}"),
                ));
            }
        };
        let key = AttrKey::parse(&key_name).ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(key_tok.pos),
                format!("unknown token attribute key '{key_name}'"),
            )
        })?;

        let op_tok = self.next().ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(self.current_pos()),
                format!("expected operator (':', '::', or numeric comparison) after attribute '{key_name}'"),
            )
        })?;

        let op = match op_tok.kind {
            TokenKind::Colon => {
                let val_tok = self.next().ok_or_else(|| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(self.current_pos()),
                        format!("expected value after '{key_name}:'"),
                    )
                })?;
                match val_tok.kind {
                    TokenKind::QuotedString(s) | TokenKind::Ident(s) | TokenKind::Number(s) => {
                        AttrOp::Match(self.make_literal_matcher(s))
                    }
                    TokenKind::Regex { pattern, flags } => {
                        let matcher =
                            StringMatcher::regex(ENGINE_NAME, &pattern, flags, Some(val_tok.pos))?;
                        AttrOp::Match(matcher)
                    }
                    other => {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(val_tok.pos),
                            format!(
                                "expected string, identifier, or /regex/ after '{key_name}:', found {other:?}"
                            ),
                        ));
                    }
                }
            }
            TokenKind::DoubleColon => {
                let pred_tok = self.next().ok_or_else(|| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(self.current_pos()),
                        format!("expected predicate name after '{key_name}::'"),
                    )
                })?;
                let pred_name = match pred_tok.kind {
                    TokenKind::Ident(s) => s,
                    other => {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(pred_tok.pos),
                            format!(
                                "expected predicate identifier after '{key_name}::', found {other:?}"
                            ),
                        ));
                    }
                };
                let special = match pred_name.as_str() {
                    "IS_NUM" => SpecialPred::IsNum,
                    "IS_NIL" | "NOT_EXISTS" => SpecialPred::IsNil,
                    "EXISTS" | "NOT_NIL" => SpecialPred::Exists,
                    _ => {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(pred_tok.pos),
                            format!(
                                "unknown special predicate '::{pred_name}' (supported: IS_NUM, IS_NIL, NOT_EXISTS, EXISTS, NOT_NIL)"
                            ),
                        ));
                    }
                };
                AttrOp::Special(special)
            }
            TokenKind::NumCmp(cmp) => {
                let num_tok = self.next().ok_or_else(|| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(self.current_pos()),
                        format!("expected numeric operand after '{key_name}' comparison"),
                    )
                })?;
                let raw_num = match num_tok.kind {
                    TokenKind::Number(s) => s,
                    other => {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(num_tok.pos),
                            format!("expected numeric literal, found {other:?}"),
                        ));
                    }
                };
                let value = raw_num.parse::<f64>().map_err(|_| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(num_tok.pos),
                        format!("invalid numeric literal '{raw_num}'"),
                    )
                })?;
                if !value.is_finite() {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(num_tok.pos),
                        format!("numeric literal '{raw_num}' must be finite"),
                    ));
                }
                AttrOp::Numeric { cmp, value }
            }
            other => {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(op_tok.pos),
                    format!(
                        "expected ':', '::', or numeric comparison after attribute '{key_name}', found {other:?}"
                    ),
                ));
            }
        };

        Ok(AttrPred { key, op })
    }

    fn make_literal_matcher(&self, val: String) -> StringMatcher {
        if self.case_insensitive {
            StringMatcher::literal_case_insensitive(val)
        } else {
            StringMatcher::literal(val)
        }
    }

    fn expect_token(&mut self, expected: TokenKind, message: &str) -> Result<LexToken> {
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
}

fn parse_nonneg_usize(tok: &LexToken) -> Result<usize> {
    match &tok.kind {
        TokenKind::Number(raw) => raw.parse::<usize>().map_err(|_| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(tok.pos),
                format!("expected non-negative integer in quantifier, found '{raw}'"),
            )
        }),
        other => Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(tok.pos),
            format!("expected non-negative integer in quantifier, found {other:?}"),
        )),
    }
}
