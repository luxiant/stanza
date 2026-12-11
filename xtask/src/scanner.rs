//! Static source scanner for DD markers, deferred ID cross-checks, banned
//! production patterns, and unsafe usage enforcement.

// DD:DQ-7 — Cross-checks // DD:<ID> comments against the ledgers and blocks DD: leaks in error Display.
// DD:DQ-8 — Scans production Rust files for banned panic/silent-failure patterns and unsafe code.
// DD:DQ-12 — Verifies StanzaError::Unimplemented deferred IDs exist and are active in deferred.json.
// DD:DQ-18 — Blocks #[allow(deprecated)] and #![feature( in production code.

use std::fs;
use std::path::{Path, PathBuf};

use crate::ledger::{LedgerSummary, is_valid_deferred_id};
use crate::lexer::{Token, TokenKind, tokenize};

/// Aggregated metrics and violations collected across workspace `.rs` files.
#[derive(Debug, Default)]
pub(crate) struct ScanSummary {
    pub(crate) dd_marker_count: usize,
    pub(crate) deferred_ref_count: usize,
    pub(crate) banned_pattern_count: usize,
    pub(crate) unsafe_count: usize,
    pub(crate) violations: Vec<String>,
}

pub(crate) fn scan_workspace(root: &Path, ledger: &LedgerSummary) -> Result<ScanSummary, String> {
    let mut rs_files = Vec::new();
    collect_rust_files(root, &mut rs_files)?;
    rs_files.sort();

    let mut summary = ScanSummary::default();
    for path in rs_files {
        let rel = path.strip_prefix(root).unwrap_or(&path);
        let rel_display = rel.to_string_lossy().replace('\\', "/");
        let source = fs::read_to_string(&path)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        let is_production = is_production_rust_path(rel);
        scan_source(&rel_display, &source, is_production, ledger, &mut summary);
    }

    Ok(summary)
}

fn collect_rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|err| format!("failed to read directory {}: {err}", dir.display()))?;

    for entry_res in entries {
        let entry =
            entry_res.map_err(|err| format!("failed to read entry in {}: {err}", dir.display()))?;
        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();

        if path.is_dir() {
            if name == "target" || name == ".git" {
                continue;
            }
            collect_rust_files(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }

    Ok(())
}

fn is_production_rust_path(rel: &Path) -> bool {
    let components: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect();

    if components.iter().any(|c| c == "tests") {
        return false;
    }

    match components.as_slice() {
        [first, ..] if first == "src" => true,
        [first, _crate_name, third, ..] if first == "crates" && third == "src" => true,
        _ => false,
    }
}

pub(crate) fn scan_source(
    file_label: &str,
    source: &str,
    is_production: bool,
    ledger: &LedgerSummary,
    summary: &mut ScanSummary,
) {
    let tokens = tokenize(source);
    let lines: Vec<&str> = source.lines().collect();

    // 1. Scan all // DD:<ID> comments across the entire workspace.
    for token in &tokens {
        if let TokenKind::LineComment(comment) = &token.kind
            && let Some(id) = extract_dd_marker_id(comment)
        {
            summary.dd_marker_count += 1;
            if id.is_empty() || !ledger.all_ids.contains(id) {
                summary.violations.push(format!(
                    "{file_label}:{}: unknown ledger ID '{}' in DD marker",
                    token.line, id
                ));
            }
        }
    }

    // Build a comment-free token slice for syntactic pattern matching.
    let code_tokens: Vec<&Token> = tokens
        .iter()
        .filter(|t| !matches!(t.kind, TokenKind::LineComment(_) | TokenKind::BlockComment))
        .collect();

    // 2. Scan #[error(...)] attributes and Display impls for DD: leaks.
    scan_dd_leaks_in_errors_and_display(file_label, &code_tokens, summary);

    if !is_production {
        return;
    }

    // 3. Exclude #[cfg(test)] regions when scanning production code.
    let prod_tokens = filter_out_cfg_test(&code_tokens);

    // 4. Cross-check StanzaError::Unimplemented / StanzaError::unimplemented deferred IDs.
    scan_deferred_id_refs(file_label, &prod_tokens, ledger, summary);

    // 5. Scan production banned patterns and unsafe occurrences.
    scan_banned_and_unsafe(file_label, &prod_tokens, &lines, summary);
}

fn extract_dd_marker_id(comment: &str) -> Option<&str> {
    let trimmed = comment.trim_start_matches('/').trim_start();
    let rest = trimmed.strip_prefix("DD:")?;
    let id = rest
        .split(|c: char| c.is_whitespace() || c == ',' || c == ')' || c == ']' || c == ';')
        .next()
        .unwrap_or("");
    Some(id)
}

fn scan_dd_leaks_in_errors_and_display(
    file_label: &str,
    tokens: &[&Token],
    summary: &mut ScanSummary,
) {
    let len = tokens.len();
    let mut i = 0;

    while i < len {
        // Match #[error(...)] or #[thiserror::error(...)]
        if is_punct(tokens[i], '#')
            && i + 1 < len
            && is_punct(tokens[i + 1], '[')
            && let Some(close_bracket) = find_matching_delim(tokens, i + 1, '[', ']')
        {
            let inner = &tokens[i + 2..close_bracket];
            if attr_is_error(inner) {
                for tok in inner {
                    if let TokenKind::StringLit(lit) = &tok.kind
                        && lit.contains("DD:")
                    {
                        summary.violations.push(format!(
                            "{file_label}:{}: DD: marker must not appear in #[error(...)] string",
                            tok.line
                        ));
                    }
                }
            }
            i = close_bracket + 1;
            continue;
        }

        // Match `impl ... Display for ... { ... }`
        if is_ident(tokens[i], "impl")
            && let Some((is_display_impl, open_brace)) = inspect_impl_header(tokens, i)
            && let Some(close_brace) = find_matching_delim(tokens, open_brace, '{', '}')
        {
            if is_display_impl {
                for tok in &tokens[open_brace + 1..close_brace] {
                    if let TokenKind::StringLit(lit) = &tok.kind
                        && lit.contains("DD:")
                    {
                        summary.violations.push(format!(
                            "{file_label}:{}: DD: marker must not appear in Display implementation",
                            tok.line
                        ));
                    }
                }
            }
            i = close_brace + 1;
            continue;
        }

        i += 1;
    }
}

fn attr_is_error(inner: &[&Token]) -> bool {
    let mut idx = 0;
    let mut last_ident: Option<&str> = None;
    while idx < inner.len() {
        match &inner[idx].kind {
            TokenKind::Ident(ident) => {
                last_ident = Some(ident.as_str());
                idx += 1;
            }
            TokenKind::Punct(':') => {
                idx += 1;
            }
            TokenKind::Punct('(') => {
                return last_ident == Some("error");
            }
            _ => return false,
        }
    }
    false
}

fn inspect_impl_header(tokens: &[&Token], impl_idx: usize) -> Option<(bool, usize)> {
    let mut i = impl_idx + 1;
    let mut angle_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut saw_display_before_for = false;
    let mut saw_for = false;

    while i < tokens.len() {
        match &tokens[i].kind {
            TokenKind::Punct('<') => angle_depth += 1,
            TokenKind::Punct('>') => angle_depth = angle_depth.saturating_sub(1),
            TokenKind::Punct('(') => paren_depth += 1,
            TokenKind::Punct(')') => paren_depth = paren_depth.saturating_sub(1),
            TokenKind::Punct('[') => bracket_depth += 1,
            TokenKind::Punct(']') => bracket_depth = bracket_depth.saturating_sub(1),
            TokenKind::Punct(';') if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                return None;
            }
            TokenKind::Punct('{') if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                return Some((saw_display_before_for && saw_for, i));
            }
            TokenKind::Ident(name)
                if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 =>
            {
                if name == "for" && !saw_for {
                    saw_for = true;
                } else if name == "Display" && !saw_for {
                    saw_display_before_for = true;
                }
            }
            _ => {}
        }
        i += 1;
    }

    None
}

fn filter_out_cfg_test<'a>(tokens: &[&'a Token]) -> Vec<&'a Token> {
    let len = tokens.len();
    let mut out = Vec::with_capacity(len);
    let mut i = 0;

    while i < len {
        // Inner attribute `#![cfg(test)]` marks the entire file as test-only.
        if is_punct(tokens[i], '#')
            && i + 2 < len
            && is_punct(tokens[i + 1], '!')
            && is_punct(tokens[i + 2], '[')
            && let Some(close_bracket) = find_matching_delim(tokens, i + 2, '[', ']')
            && attr_is_cfg_test(&tokens[i + 3..close_bracket])
        {
            break;
        }

        // Outer attribute `#[cfg(test)]` skips the immediately following item.
        if is_punct(tokens[i], '#')
            && i + 1 < len
            && is_punct(tokens[i + 1], '[')
            && let Some(close_bracket) = find_matching_delim(tokens, i + 1, '[', ']')
            && attr_is_cfg_test(&tokens[i + 2..close_bracket])
        {
            i = skip_annotated_item(tokens, close_bracket + 1);
            continue;
        }

        out.push(tokens[i]);
        i += 1;
    }

    out
}

fn attr_is_cfg_test(inner: &[&Token]) -> bool {
    if inner.len() < 4 || !is_ident(inner[0], "cfg") || !is_punct(inner[1], '(') {
        return false;
    }
    let Some(close_paren) = find_matching_delim(inner, 1, '(', ')') else {
        return false;
    };
    let args = &inner[2..close_paren];
    // Handle `cfg(test)` and `cfg(all(test, ...))` while avoiding `cfg(not(test))`.
    if args.len() == 1 && is_ident(args[0], "test") {
        return true;
    }
    if args.len() >= 4 && is_ident(args[0], "all") && is_punct(args[1], '(') {
        return args[2..].iter().any(|t| is_ident(t, "test"))
            && !args[2..].iter().any(|t| is_ident(t, "not"));
    }
    false
}

fn skip_annotated_item(tokens: &[&Token], mut i: usize) -> usize {
    let len = tokens.len();

    // Skip any stacked outer attributes on the same test item.
    while i + 1 < len && is_punct(tokens[i], '#') && is_punct(tokens[i + 1], '[') {
        if let Some(close) = find_matching_delim(tokens, i + 1, '[', ']') {
            i = close + 1;
        } else {
            return len;
        }
    }

    // Advance until either the item's `{ ... }` block closes or a top-level `;` terminates it.
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    while i < len {
        match tokens[i].kind {
            TokenKind::Punct('(') => paren_depth += 1,
            TokenKind::Punct(')') => paren_depth = paren_depth.saturating_sub(1),
            TokenKind::Punct('[') => bracket_depth += 1,
            TokenKind::Punct(']') => bracket_depth = bracket_depth.saturating_sub(1),
            TokenKind::Punct('{') if paren_depth == 0 && bracket_depth == 0 => {
                return find_matching_delim(tokens, i, '{', '}').map_or(len, |c| c + 1);
            }
            TokenKind::Punct(';') if paren_depth == 0 && bracket_depth == 0 => {
                return i + 1;
            }
            _ => {}
        }
        i += 1;
    }

    len
}

fn scan_deferred_id_refs(
    file_label: &str,
    tokens: &[&Token],
    ledger: &LedgerSummary,
    summary: &mut ScanSummary,
) {
    let len = tokens.len();
    let mut i = 0;

    while i + 4 < len {
        let is_stanza_error_path = is_ident(tokens[i], "StanzaError")
            && is_punct(tokens[i + 1], ':')
            && is_punct(tokens[i + 2], ':');

        if is_stanza_error_path
            && is_ident(tokens[i + 3], "unimplemented")
            && is_punct(tokens[i + 4], '(')
            && let Some(close_paren) = find_matching_delim(tokens, i + 4, '(', ')')
        {
            let first_arg = tokens.get(i + 5);
            validate_deferred_token(
                file_label,
                tokens[i + 3].line,
                first_arg.copied(),
                ledger,
                summary,
            );
            i = close_paren + 1;
            continue;
        }

        if is_stanza_error_path
            && is_ident(tokens[i + 3], "Unimplemented")
            && is_punct(tokens[i + 4], '{')
            && let Some(close_brace) = find_matching_delim(tokens, i + 4, '{', '}')
        {
            let mut field_tok: Option<&Token> = None;
            let mut j = i + 5;
            while j + 2 < close_brace {
                if is_ident(tokens[j], "deferred_id") && is_punct(tokens[j + 1], ':') {
                    field_tok = Some(tokens[j + 2]);
                    break;
                }
                j += 1;
            }
            validate_deferred_token(file_label, tokens[i + 3].line, field_tok, ledger, summary);
            i = close_brace + 1;
            continue;
        }

        i += 1;
    }
}

fn validate_deferred_token(
    file_label: &str,
    line: usize,
    arg_token: Option<&Token>,
    ledger: &LedgerSummary,
    summary: &mut ScanSummary,
) {
    summary.deferred_ref_count += 1;
    match arg_token {
        Some(Token {
            kind: TokenKind::StringLit(id),
            line: arg_line,
        }) => {
            if !is_valid_deferred_id(id) || !ledger.active_deferred_ids.contains(id) {
                summary.violations.push(format!(
                    "{file_label}:{arg_line}: deferred ID '{id}' in StanzaError::Unimplemented is not an active entry in deferred.json"
                ));
            }
        }
        _ => {
            summary.violations.push(format!(
                "{file_label}:{line}: StanzaError::Unimplemented must cite a string literal O-<n> deferred ID"
            ));
        }
    }
}

fn scan_banned_and_unsafe(
    file_label: &str,
    tokens: &[&Token],
    lines: &[&str],
    summary: &mut ScanSummary,
) {
    let len = tokens.len();

    for i in 0..len {
        // `.unwrap()`
        if i + 3 < len
            && is_punct(tokens[i], '.')
            && is_ident(tokens[i + 1], "unwrap")
            && is_punct(tokens[i + 2], '(')
            && is_punct(tokens[i + 3], ')')
        {
            summary.banned_pattern_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: banned '.unwrap()' in production code",
                tokens[i + 1].line
            ));
        }

        // `.unwrap_or_default()`
        if i + 3 < len
            && is_punct(tokens[i], '.')
            && is_ident(tokens[i + 1], "unwrap_or_default")
            && is_punct(tokens[i + 2], '(')
            && is_punct(tokens[i + 3], ')')
        {
            summary.banned_pattern_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: banned '.unwrap_or_default()' in production code",
                tokens[i + 1].line
            ));
        }

        // `.expect(` without preceding `// INVARIANT:`
        if i + 2 < len
            && is_punct(tokens[i], '.')
            && is_ident(tokens[i + 1], "expect")
            && is_punct(tokens[i + 2], '(')
            && !has_preceding_comment_marker(lines, tokens[i + 1].line, "// INVARIANT:")
        {
            summary.banned_pattern_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: '.expect(' in production code requires a preceding '// INVARIANT:' comment",
                tokens[i + 1].line
            ));
        }

        // `panic!(`, `todo!(`, `unimplemented!(`
        if i + 2 < len
            && is_punct(tokens[i + 1], '!')
            && matches!(tokens[i + 2].kind, TokenKind::Punct('(' | '{' | '['))
            && let TokenKind::Ident(macro_name) = &tokens[i].kind
            && matches!(macro_name.as_str(), "panic" | "todo" | "unimplemented")
        {
            summary.banned_pattern_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: banned '{macro_name}!' macro in production code",
                tokens[i].line
            ));
        }

        // `let _ =`
        if i + 2 < len
            && is_ident(tokens[i], "let")
            && is_ident(tokens[i + 1], "_")
            && is_punct(tokens[i + 2], '=')
        {
            summary.banned_pattern_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: banned 'let _ =' error-discarding binding in production code",
                tokens[i].line
            ));
        }

        // `#[allow(... deprecated ...)]` or `#![allow(... deprecated ...)]`
        if is_punct(tokens[i], '#')
            && let Some((inner_start, close_bracket)) = match_attribute_bracket(tokens, i)
            && attr_allows_lint(&tokens[inner_start..close_bracket], "deprecated")
        {
            summary.banned_pattern_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: banned '#[allow(deprecated)]' in production code",
                tokens[i].line
            ));
        }

        // `#![feature(` nightly compiler feature gate
        if i + 4 < len
            && is_punct(tokens[i], '#')
            && is_punct(tokens[i + 1], '!')
            && is_punct(tokens[i + 2], '[')
            && is_ident(tokens[i + 3], "feature")
            && is_punct(tokens[i + 4], '(')
        {
            summary.banned_pattern_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: banned nightly '#![feature(...)]' gate in production code",
                tokens[i].line
            ));
        }

        // `#[allow(unsafe_code)]`
        if i + 6 < len
            && is_punct(tokens[i], '#')
            && is_punct(tokens[i + 1], '[')
            && is_ident(tokens[i + 2], "allow")
            && is_punct(tokens[i + 3], '(')
            && is_ident(tokens[i + 4], "unsafe_code")
            && is_punct(tokens[i + 5], ')')
            && is_punct(tokens[i + 6], ']')
        {
            summary.unsafe_count += 1;
            summary.violations.push(format!(
                "{file_label}:{}: unapproved '#[allow(unsafe_code)]' in production code",
                tokens[i].line
            ));
        }

        // `unsafe {` or `unsafe fn`
        if i + 1 < len
            && is_ident(tokens[i], "unsafe")
            && (is_punct(tokens[i + 1], '{') || is_ident(tokens[i + 1], "fn"))
        {
            summary.unsafe_count += 1;
            if !has_preceding_comment_marker(lines, tokens[i].line, "// SAFETY:") {
                summary.violations.push(format!(
                    "{file_label}:{}: 'unsafe' block or fn missing preceding '// SAFETY:' comment",
                    tokens[i].line
                ));
            }
            summary.violations.push(format!(
                "{file_label}:{}: unapproved 'unsafe' occurrence in default build",
                tokens[i].line
            ));
        }
    }
}

fn has_preceding_comment_marker(lines: &[&str], one_based_line: usize, marker: &str) -> bool {
    if one_based_line <= 1 || one_based_line - 1 > lines.len() {
        return false;
    }

    let mut idx = one_based_line - 2;
    loop {
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() {
            if idx == 0 {
                return false;
            }
            idx -= 1;
            continue;
        }
        if trimmed.starts_with(marker) {
            return true;
        }
        if trimmed.starts_with("//") {
            if idx == 0 {
                return false;
            }
            idx -= 1;
            continue;
        }
        return false;
    }
}

fn find_matching_delim(
    tokens: &[&Token],
    open_idx: usize,
    open: char,
    close: char,
) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, token) in tokens.iter().enumerate().skip(open_idx) {
        if is_punct(token, open) {
            depth += 1;
        } else if is_punct(token, close) {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn match_attribute_bracket(tokens: &[&Token], hash_idx: usize) -> Option<(usize, usize)> {
    let len = tokens.len();
    if hash_idx + 1 >= len {
        return None;
    }
    if is_punct(tokens[hash_idx + 1], '[') {
        let close = find_matching_delim(tokens, hash_idx + 1, '[', ']')?;
        return Some((hash_idx + 2, close));
    }
    if hash_idx + 2 < len
        && is_punct(tokens[hash_idx + 1], '!')
        && is_punct(tokens[hash_idx + 2], '[')
    {
        let close = find_matching_delim(tokens, hash_idx + 2, '[', ']')?;
        return Some((hash_idx + 3, close));
    }
    None
}

fn attr_allows_lint(inner: &[&Token], lint_name: &str) -> bool {
    if inner.len() < 4 || !is_ident(inner[0], "allow") || !is_punct(inner[1], '(') {
        return false;
    }
    let Some(close_paren) = find_matching_delim(inner, 1, '(', ')') else {
        return false;
    };
    inner[2..close_paren]
        .iter()
        .any(|tok| is_ident(tok, lint_name))
}

fn is_ident(token: &Token, expected: &str) -> bool {
    matches!(&token.kind, TokenKind::Ident(name) if name == expected)
}

fn is_punct(token: &Token, expected: char) -> bool {
    matches!(token.kind, TokenKind::Punct(ch) if ch == expected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn sample_ledger() -> LedgerSummary {
        let mut all_ids = BTreeSet::new();
        all_ids.insert("F-1".to_string());
        all_ids.insert("DQ-1".to_string());
        all_ids.insert("O-1".to_string());
        all_ids.insert("O-2".to_string());

        let mut active_deferred_ids = BTreeSet::new();
        active_deferred_ids.insert("O-1".to_string());

        LedgerSummary {
            invariants_count: 1,
            decisions_count: 1,
            deferred_count: 2,
            rejected_count: 0,
            glossary_count: 0,
            all_ids,
            active_deferred_ids,
        }
    }

    #[test]
    fn validates_dd_markers_and_rejects_unknown_ids() {
        let ledger = sample_ledger();
        let src = r#"
// DD:DQ-1 — Known decision.
// DD:DQ-999 — Unknown decision.
pub fn example() {
    let literal = "// DD:DQ-404 — ignored inside string literal";
    let _msg = literal;
}
"#;
        let mut summary = ScanSummary::default();
        scan_source("src/example.rs", src, true, &ledger, &mut summary);

        assert_eq!(summary.dd_marker_count, 2);
        assert_eq!(summary.violations.len(), 1);
        assert!(
            summary.violations[0].contains("DQ-999"),
            "{:?}",
            summary.violations
        );
    }

    #[test]
    fn blocks_dd_leaks_in_error_attribute_and_display_impl() {
        let ledger = sample_ledger();
        let src = r#"
#[derive(Debug)]
pub enum SampleError {
    #[error("failed due to DD:DQ-1")]
    First,
}

impl std::fmt::Display for SampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "leaked DD:F-1")
    }
}
"#;
        let mut summary = ScanSummary::default();
        scan_source("src/error.rs", src, true, &ledger, &mut summary);

        assert_eq!(summary.violations.len(), 2, "{:?}", summary.violations);
        assert!(summary.violations[0].contains("#[error(...)]"));
        assert!(summary.violations[1].contains("Display"));
    }

    #[test]
    fn detects_banned_patterns_and_respects_cfg_test_and_invariant_comments() {
        let ledger = sample_ledger();
        let src = r#"
pub fn production_bad(x: Option<i32>) -> i32 {
    let ignored_string = ".unwrap() panic!() todo!() unimplemented!() .unwrap_or_default() let _ = 1;";
    // .unwrap() inside a comment must be ignored.
    let _ = ignored_string;
    // INVARIANT: x is guaranteed to be Some here.
    let ok = x.expect("allowed with invariant");
    let bad = x.expect("missing invariant");
    let u = x.unwrap();
    let d = x.unwrap_or_default();
    if u < 0 {
        panic!("boom");
    }
    if d < 0 {
        todo!("later");
    }
    if bad < 0 {
        unimplemented!("nope");
    }
    ok
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_code_may_unwrap() {
        let v = Some(1).unwrap();
        let _ = v;
        let e = Some(2).expect("ok in tests");
        assert_eq!(e, 2);
    }
}
"#;
        let mut summary = ScanSummary::default();
        scan_source(
            "crates/stanza-infra/src/sample.rs",
            src,
            true,
            &ledger,
            &mut summary,
        );

        assert_eq!(summary.banned_pattern_count, 7, "{:?}", summary.violations);
        assert_eq!(summary.violations.len(), 7, "{:?}", summary.violations);
    }

    #[test]
    fn validates_deferred_id_cross_references() {
        let ledger = sample_ledger();
        let src = r#"
pub fn ok_deferred() -> StanzaError {
    StanzaError::unimplemented("O-1", "feature")
}

pub fn closed_deferred() -> StanzaError {
    StanzaError::unimplemented("O-2", "closed feature")
}

pub fn unknown_struct_deferred() -> StanzaError {
    StanzaError::Unimplemented { deferred_id: "O-99", feature: "missing" }
}
"#;
        let mut summary = ScanSummary::default();
        scan_source(
            "crates/stanza-infra/src/future.rs",
            src,
            true,
            &ledger,
            &mut summary,
        );

        assert_eq!(summary.deferred_ref_count, 3);
        assert_eq!(summary.violations.len(), 2, "{:?}", summary.violations);
        assert!(summary.violations[0].contains("O-2"));
        assert!(summary.violations[1].contains("O-99"));
    }

    #[test]
    fn detects_unsafe_and_missing_safety_comments() {
        let ledger = sample_ledger();
        let src = r#"
#[allow(unsafe_code)]
pub unsafe fn danger() {
    unsafe {
        let x = 1;
        let _y = x;
    }
}
"#;
        let mut summary = ScanSummary::default();
        scan_source(
            "crates/stanza-infra/src/unsafe_test.rs",
            src,
            true,
            &ledger,
            &mut summary,
        );

        assert_eq!(summary.unsafe_count, 3, "{:?}", summary.violations);
        assert!(
            summary
                .violations
                .iter()
                .any(|v| v.contains("#[allow(unsafe_code)]"))
        );
        assert!(summary.violations.iter().any(|v| v.contains("// SAFETY:")));
    }

    #[test]
    fn detects_allow_deprecated_and_nightly_feature_gates() {
        let ledger = sample_ledger();
        let src = r##"
#![feature(box_patterns)]
#![allow(deprecated)]

// #[allow(deprecated)] and #![feature(ignored)] in comments must not trigger.
pub fn sample() {
    let literal = "#[allow(deprecated)] #![feature(ignored)]";
    let _copy = literal;
}

#[allow(deprecated)]
pub fn direct_allow() {}

#[ allow ( dead_code , deprecated ) ]
pub fn spaced_multi_allow() {}

#[allow(dead_code)]
pub fn benign_allow() {}

#[cfg(test)]
mod tests {
    #[allow(deprecated)]
    #[test]
    fn test_only_allow_is_skipped() {}
}
"##;
        let mut summary = ScanSummary::default();
        scan_source(
            "crates/stanza-doc/src/sample.rs",
            src,
            true,
            &ledger,
            &mut summary,
        );

        assert_eq!(summary.banned_pattern_count, 4, "{:?}", summary.violations);
        assert_eq!(summary.violations.len(), 4, "{:?}", summary.violations);
        assert_eq!(
            summary
                .violations
                .iter()
                .filter(|v| v.contains("#[allow(deprecated)]"))
                .count(),
            3
        );
        assert_eq!(
            summary
                .violations
                .iter()
                .filter(|v| v.contains("#![feature(...)]"))
                .count(),
            1
        );
    }
}
