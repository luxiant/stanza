//! Lightweight pure-Rust lexer used by xtask static analyzers.
//!
//! Distinguishes comments, string literals, raw strings, char literals,
//! identifiers, and punctuation so governance scans avoid false positives inside
//! comments or string literals.

// DD:DQ-8 — Tokenizes Rust source accurately without external parser dependencies.

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TokenKind {
    Ident(String),
    StringLit(String),
    LineComment(String),
    BlockComment,
    Punct(char),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Token {
    pub(crate) kind: TokenKind,
    pub(crate) line: usize,
}

pub(crate) fn tokenize(source: &str) -> Vec<Token> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut line = 1usize;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];

        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Line comment: // ...
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            let start_line = line;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            tokens.push(Token {
                kind: TokenKind::LineComment(source[start..i].to_string()),
                line: start_line,
            });
            continue;
        }

        // Nested block comment: /* ... */
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start_line = line;
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            tokens.push(Token {
                kind: TokenKind::BlockComment,
                line: start_line,
            });
            continue;
        }

        // Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        if let Some((lit, next_i, next_line)) = try_lex_raw_string(source, i, line) {
            tokens.push(Token {
                kind: TokenKind::StringLit(lit),
                line,
            });
            i = next_i;
            line = next_line;
            continue;
        }

        // Byte or C string literal: b"...", c"..."
        if (b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'"' {
            let start_line = line;
            let (lit, next_i, next_line) = lex_quoted_string(source, i + 1, line);
            tokens.push(Token {
                kind: TokenKind::StringLit(lit),
                line: start_line,
            });
            i = next_i;
            line = next_line;
            continue;
        }

        // Normal string literal: "..."
        if b == b'"' {
            let start_line = line;
            let (lit, next_i, next_line) = lex_quoted_string(source, i, line);
            tokens.push(Token {
                kind: TokenKind::StringLit(lit),
                line: start_line,
            });
            i = next_i;
            line = next_line;
            continue;
        }

        // Byte char literal: b'a', b'\''
        if b == b'b'
            && i + 1 < len
            && bytes[i + 1] == b'\''
            && let Some((next_i, next_line)) = try_lex_char_literal(source, i + 1, line)
        {
            i = next_i;
            line = next_line;
            continue;
        }

        // Char literal vs lifetime: 'a' vs 'static
        if b == b'\'' {
            if let Some((next_i, next_line)) = try_lex_char_literal(source, i, line) {
                i = next_i;
                line = next_line;
                continue;
            }
            tokens.push(Token {
                kind: TokenKind::Punct('\''),
                line,
            });
            i += 1;
            continue;
        }

        // Identifier
        if let Some(ch) = source[i..].chars().next() {
            if ch == '_' || ch.is_alphabetic() {
                let start = i;
                i += ch.len_utf8();
                while let Some(next_ch) = source[i..].chars().next() {
                    if next_ch == '_' || next_ch.is_alphanumeric() {
                        i += next_ch.len_utf8();
                    } else {
                        break;
                    }
                }
                tokens.push(Token {
                    kind: TokenKind::Ident(source[start..i].to_string()),
                    line,
                });
                continue;
            }

            // Punctuation or numeric character
            tokens.push(Token {
                kind: TokenKind::Punct(ch),
                line,
            });
            i += ch.len_utf8();
        }
    }

    tokens
}

fn try_lex_raw_string(
    source: &str,
    start: usize,
    mut line: usize,
) -> Option<(String, usize, usize)> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = start;

    if i < len && (bytes[i] == b'b' || bytes[i] == b'c') {
        i += 1;
    }
    if i >= len || bytes[i] != b'r' {
        return None;
    }
    i += 1;

    let mut hashes = 0usize;
    while i < len && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if i >= len || bytes[i] != b'"' {
        return None;
    }
    i += 1;
    let content_start = i;

    while i < len {
        if bytes[i] == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && i + 1 + matched < len && bytes[i + 1 + matched] == b'#' {
                matched += 1;
            }
            if matched == hashes {
                let content = source[content_start..i].to_string();
                return Some((content, i + 1 + hashes, line));
            }
        }
        i += 1;
    }

    Some((source[content_start..].to_string(), len, line))
}

fn lex_quoted_string(source: &str, quote_pos: usize, mut line: usize) -> (String, usize, usize) {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = quote_pos + 1;
    let mut out = String::new();

    while i < len {
        let b = bytes[i];
        if b == b'\\' && i + 1 < len {
            let escaped = bytes[i + 1];
            match escaped {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'\n' => {
                    line += 1;
                }
                _ => {
                    out.push('\\');
                    if let Some(ch) = source[i + 1..].chars().next() {
                        out.push(ch);
                        i += 1 + ch.len_utf8();
                        continue;
                    }
                }
            }
            i += 2;
            continue;
        }
        if b == b'"' {
            return (out, i + 1, line);
        }
        if b == b'\n' {
            line += 1;
            out.push('\n');
            i += 1;
            continue;
        }
        if let Some(ch) = source[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    (out, len, line)
}

fn try_lex_char_literal(source: &str, quote_pos: usize, line: usize) -> Option<(usize, usize)> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = quote_pos + 1;
    if i >= len {
        return None;
    }

    if bytes[i] == b'\\' {
        // Escaped character literal like '\'', '\n', '\x7f', '\u{1234}'.
        i += 2;
        while i < len && bytes[i] != b'\'' && bytes[i] != b'\n' {
            i += 1;
        }
        if i < len && bytes[i] == b'\'' {
            return Some((i + 1, line));
        }
        return None;
    }

    let ch = source[i..].chars().next()?;
    if ch == '\n' || ch == '\'' {
        return None;
    }
    let after_ch = i + ch.len_utf8();
    if after_ch < len && bytes[after_ch] == b'\'' {
        return Some((after_ch + 1, line));
    }
    None
}
