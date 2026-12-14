//! Pure-`std` character feature extraction, paragraph splitting, dictionary lookup,
//! and email/URL boundary protection for the neural tokenizer.

// DD:DQ-139 — Implements Stanza tokenizer character features, paragraph preprocessing, and regex-free scanners.
// DD:DQ-136 — Avoids external regex crate by implementing pure-std character/slice scanners.

use std::collections::BTreeSet;

use stanza_resf_infra::{Result, StanzaError};

/// Default character feature functions matching `stanza/models/tokenizer.py::DEFAULT_FEAT_FUNCS`.
pub const DEFAULT_FEAT_FUNCS: [&str; 5] = [
    "space_before",
    "capitalized",
    "numeric",
    "end_of_para",
    "start_of_para",
];

/// Returns `true` for standard Unicode whitespace or C1 control characters (`[\s\u0080-\u009f]`).
pub fn is_stanza_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{0080}'..='\u{009f}').contains(&ch)
}

/// Splits raw text into non-empty paragraphs on `\n[\s\u0080-\u009f]*\n` boundaries
/// and strips trailing whitespace from each paragraph, matching `TokenizationDataset`.
pub fn split_paragraphs(text: &str) -> Vec<&str> {
    let mut paragraphs = Vec::new();
    let mut para_start = 0usize;
    let mut iter = text.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        if ch == '\n' {
            let look = iter.clone();
            let mut last_nl_end = None;
            for (n_idx, n_ch) in look {
                if n_ch == '\n' {
                    last_nl_end = Some(n_idx + n_ch.len_utf8());
                    // Continue consuming contiguous blank-line whitespace up to the last '\n'
                    // matching Python's greedy `\n[\s\u0080-\u009f]*\n`.
                } else if !is_stanza_whitespace(n_ch) {
                    break;
                }
            }
            if let Some(split_end) = last_nl_end {
                let chunk = text[para_start..idx].trim_end();
                if !chunk.is_empty() {
                    paragraphs.push(chunk);
                }
                para_start = split_end;
                while let Some(&(c_idx, _)) = iter.peek() {
                    if c_idx < split_end {
                        iter.next();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    let tail = text[para_start..].trim_end();
    if !tail.is_empty() {
        paragraphs.push(tail);
    }
    paragraphs
}

/// Normalizes whitespace in a paragraph (`[\s\u0080-\u009f]` -> `' '`), optionally strips
/// `\n` when `skip_newline` is enabled, and collapses consecutive `' '` characters.
pub fn preprocess_paragraph(paragraph: &str, skip_newline: bool) -> Vec<char> {
    let mut out = Vec::with_capacity(paragraph.len());
    for ch in paragraph.chars() {
        if skip_newline && ch == '\n' {
            continue;
        }
        let mapped = if is_stanza_whitespace(ch) { ' ' } else { ch };
        if mapped == ' ' && out.last() == Some(&' ') {
            continue;
        }
        out.push(mapped);
    }
    out
}

/// Matches Python `NUMERIC_RE = r'^[\d]+([,\.]+[\d]+)*[,\.]*$'` using pure `std`.
pub fn is_numeric_str(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_numeric() {
        return false;
    }
    for ch in chars {
        if !(ch.is_numeric() || ch == ',' || ch == '.') {
            return false;
        }
    }
    true
}

/// Lexicon-backed prefix/suffix dictionary matching `stanza/models/tokenization/utils.py::create_dictionary`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LexiconDict {
    words: BTreeSet<String>,
    prefixes: BTreeSet<String>,
    suffixes: BTreeSet<String>,
}

impl LexiconDict {
    /// Builds a [`LexiconDict`] from a collection of lowercase multi-character words.
    pub fn from_lexicon<I, S>(lexicon: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut dict = Self::default();
        for raw in lexicon {
            let word = raw.as_ref();
            let chars: Vec<char> = word.chars().collect();
            if chars.len() <= 1 || dict.words.contains(word) {
                continue;
            }
            dict.words.insert(word.to_string());
            let mut prefix = String::new();
            let mut suffix = String::new();
            for i in 0..(chars.len() - 1) {
                prefix.push(chars[i]);
                let rev_ch = chars[chars.len() - i - 1];
                let mut next_suffix = String::with_capacity(rev_ch.len_utf8() + suffix.len());
                next_suffix.push(rev_ch);
                next_suffix.push_str(&suffix);
                suffix = next_suffix;
                dict.prefixes.insert(prefix.clone());
                dict.suffixes.insert(suffix.clone());
            }
        }
        dict
    }

    /// Extracts `[forward_1..=k, backward_1..=k]` binary features for character `idx`.
    pub fn extract_features(&self, chars: &[char], idx: usize, num_dict_feat: usize) -> Vec<f32> {
        let mut forward = vec![0.0f32; num_dict_feat];
        let mut backward = vec![0.0f32; num_dict_feat];
        if num_dict_feat == 0 || idx >= chars.len() {
            forward.extend(backward);
            return forward;
        }

        let mut fwd_word = chars[idx].to_string();
        let mut bwd_word = chars[idx].to_string();
        let mut active_fwd = true;
        let mut active_bwd = true;

        for window in 1..=num_dict_feat {
            if idx + window < chars.len() && active_fwd {
                for lc in chars[idx + window].to_lowercase() {
                    fwd_word.push(lc);
                }
                if self.words.contains(&fwd_word) {
                    forward[window - 1] = 1.0;
                }
                if !self.prefixes.contains(&fwd_word) {
                    active_fwd = false;
                }
            }
            if idx >= window && active_bwd {
                let mut prepended = String::new();
                for lc in chars[idx - window].to_lowercase() {
                    prepended.push(lc);
                }
                prepended.push_str(&bwd_word);
                bwd_word = prepended;
                if self.words.contains(&bwd_word) {
                    backward[window - 1] = 1.0;
                }
                if !self.suffixes.contains(&bwd_word) {
                    active_bwd = false;
                }
            }
            if !active_fwd && !active_bwd {
                break;
            }
        }

        forward.extend(backward);
        forward
    }
}

/// Computes auxiliary feature vectors `[T][feat_dim]` for a preprocessed paragraph `chars`.
///
/// Supports per-character features (`space_before`, `capitalized`, `numeric`), position
/// features (`end_of_para`, `start_of_para`), v1.15.1 structural span features
/// (`labeled_field`, `phone_id`, `date_pattern`, `currency`), and optional dictionary features.
pub fn extract_paragraph_features(
    chars: &[char],
    feat_funcs: &[String],
    lexicon_dict: Option<&LexiconDict>,
    num_dict_feat: usize,
) -> Result<Vec<Vec<f32>>> {
    let mut per_char = Vec::new();
    let mut use_end_of_para = false;
    let mut use_start_of_para = false;
    let mut structural_order = Vec::new();

    for name in feat_funcs {
        match name.as_str() {
            "space_before" => per_char.push(PerCharKind::SpaceBefore),
            "capitalized" => per_char.push(PerCharKind::Capitalized),
            "numeric" => per_char.push(PerCharKind::Numeric),
            "end_of_para" => use_end_of_para = true,
            "start_of_para" => use_start_of_para = true,
            "labeled_field" => structural_order.push(StructuralKind::LabeledField),
            "phone_id" => structural_order.push(StructuralKind::PhoneId),
            "date_pattern" => structural_order.push(StructuralKind::DatePattern),
            "currency" => structural_order.push(StructuralKind::Currency),
            unknown => {
                return Err(StanzaError::model(
                    "tokenize",
                    format!("unsupported tokenizer feature function '{unknown}'"),
                ));
            }
        }
    }

    // Preserve canonical Python ordering of active structural features:
    // labeled_field, phone_id, date_pattern, currency.
    let canonical_structural = [
        StructuralKind::LabeledField,
        StructuralKind::PhoneId,
        StructuralKind::DatePattern,
        StructuralKind::Currency,
    ];
    let active_structural: Vec<(StructuralKind, Vec<u8>)> = canonical_structural
        .into_iter()
        .filter(|kind| structural_order.contains(kind))
        .map(|kind| (kind, compute_structural_mask(chars, kind)))
        .collect();

    let n = chars.len();
    let dict_dim = if lexicon_dict.is_some() {
        num_dict_feat * 2
    } else {
        0
    };
    let feat_dim = per_char.len()
        + usize::from(use_end_of_para)
        + usize::from(use_start_of_para)
        + active_structural.len()
        + dict_dim;

    let mut out = Vec::with_capacity(n);
    for (i, &ch) in chars.iter().enumerate() {
        let mut row = Vec::with_capacity(feat_dim);
        for kind in &per_char {
            let val = match kind {
                PerCharKind::SpaceBefore => u8::from(ch == ' '),
                PerCharKind::Capitalized => u8::from(ch.is_uppercase()),
                PerCharKind::Numeric => {
                    let mut buf = [0u8; 4];
                    u8::from(is_numeric_str(ch.encode_utf8(&mut buf)))
                }
            };
            row.push(f32::from(val));
        }
        if use_end_of_para {
            row.push(if i + 1 == n { 1.0 } else { 0.0 });
        }
        if use_start_of_para {
            row.push(if i == 0 { 1.0 } else { 0.0 });
        }
        for (_, mask) in &active_structural {
            row.push(f32::from(mask[i]));
        }
        if let Some(dict) = lexicon_dict {
            row.extend(dict.extract_features(chars, i, num_dict_feat));
        }
        out.push(row);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PerCharKind {
    SpaceBefore,
    Capitalized,
    Numeric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StructuralKind {
    LabeledField,
    PhoneId,
    DatePattern,
    Currency,
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn is_word_boundary_before(chars: &[char], idx: usize) -> bool {
    idx == 0 || !is_word_char(chars[idx - 1])
}

fn is_word_boundary_after(chars: &[char], end: usize) -> bool {
    end >= chars.len() || !is_word_char(chars[end])
}

fn compute_structural_mask(chars: &[char], kind: StructuralKind) -> Vec<u8> {
    let mut mask = vec![0u8; chars.len()];
    match kind {
        StructuralKind::LabeledField => scan_labeled_field(chars, &mut mask),
        StructuralKind::PhoneId => scan_phone_id(chars, &mut mask),
        StructuralKind::DatePattern => scan_date_pattern(chars, &mut mask),
        StructuralKind::Currency => scan_currency(chars, &mut mask),
    }
    mask
}

/// Pure-`std` scanner for `\b[A-Z][a-zA-Z]*(?:\s[A-Z][a-zA-Z]*){0,2}\s*:`.
fn scan_labeled_field(chars: &[char], mask: &mut [u8]) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if is_word_boundary_before(chars, i) && chars[i].is_ascii_uppercase() {
            let mut j = i + 1;
            while j < n && chars[j].is_ascii_alphabetic() {
                j += 1;
            }
            let mut words = 1usize;
            while words < 3
                && j + 1 < n
                && chars[j].is_whitespace()
                && chars[j + 1].is_ascii_uppercase()
            {
                let mut k = j + 2;
                while k < n && chars[k].is_ascii_alphabetic() {
                    k += 1;
                }
                j = k;
                words += 1;
            }
            let mut colon = j;
            while colon < n && chars[colon].is_whitespace() {
                colon += 1;
            }
            if colon < n && chars[colon] == ':' {
                for m in &mut mask[i..=colon] {
                    *m = 1;
                }
                i = colon + 1;
                continue;
            }
        }
        i += 1;
    }
}

/// Pure-`std` scanner for `(\d{3})\s?\d{3}-\d{4}`, `\b\d{3}-\d{3}-\d{4}\b`, and `\bx\d{3,5}\b`.
fn scan_phone_id(chars: &[char], mask: &mut [u8]) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        // Pattern 1: (ddd) ?ddd-dddd
        if chars[i] == '('
            && i + 12 < n
            && chars[i + 1].is_ascii_digit()
            && chars[i + 2].is_ascii_digit()
            && chars[i + 3].is_ascii_digit()
            && chars[i + 4] == ')'
        {
            let mut pos = i + 5;
            if pos < n && chars[pos].is_whitespace() {
                pos += 1;
            }
            if pos + 8 <= n
                && chars[pos..pos + 3].iter().all(char::is_ascii_digit)
                && chars[pos + 3] == '-'
                && chars[pos + 4..pos + 8].iter().all(char::is_ascii_digit)
            {
                for m in &mut mask[i..pos + 8] {
                    *m = 1;
                }
                i = pos + 8;
                continue;
            }
        }
        // Pattern 2: \bddd-ddd-dddd\b
        if is_word_boundary_before(chars, i)
            && i + 12 <= n
            && chars[i..i + 3].iter().all(char::is_ascii_digit)
            && chars[i + 3] == '-'
            && chars[i + 4..i + 7].iter().all(char::is_ascii_digit)
            && chars[i + 7] == '-'
            && chars[i + 8..i + 12].iter().all(char::is_ascii_digit)
            && is_word_boundary_after(chars, i + 12)
        {
            for m in &mut mask[i..i + 12] {
                *m = 1;
            }
            i += 12;
            continue;
        }
        // Pattern 3: \bx\d{3,5}\b
        if is_word_boundary_before(chars, i) && chars[i] == 'x' {
            let mut j = i + 1;
            while j < n && chars[j].is_ascii_digit() && j - (i + 1) < 5 {
                j += 1;
            }
            let dlen = j - (i + 1);
            if (3..=5).contains(&dlen) && is_word_boundary_after(chars, j) {
                for m in &mut mask[i..j] {
                    *m = 1;
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Pure-`std` scanner for numeric dates (`\b\d{1,2}/\d{1,2}/\d{2,4}\b`) and Month Day, Year dates.
fn scan_date_pattern(chars: &[char], mask: &mut [u8]) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if is_word_boundary_before(chars, i) {
            // Numeric date: d{1,2}/d{1,2}/d{2,4}
            if chars[i].is_ascii_digit() {
                let mut j = i;
                while j < n && chars[j].is_ascii_digit() && j - i < 2 {
                    j += 1;
                }
                if j > i && j < n && chars[j] == '/' {
                    let s2 = j + 1;
                    let mut k = s2;
                    while k < n && chars[k].is_ascii_digit() && k - s2 < 2 {
                        k += 1;
                    }
                    if k > s2 && k < n && chars[k] == '/' {
                        let s3 = k + 1;
                        let mut end = s3;
                        while end < n && chars[end].is_ascii_digit() && end - s3 < 4 {
                            end += 1;
                        }
                        if (2..=4).contains(&(end - s3)) && is_word_boundary_after(chars, end) {
                            for m in &mut mask[i..end] {
                                *m = 1;
                            }
                            i = end;
                            continue;
                        }
                    }
                }
            }
            // Month name date: Month\s+\d{1,2},?\s+\d{4}\b
            if chars[i].is_ascii_uppercase() {
                let mut matched_month = None;
                for month in MONTHS {
                    let mlen = month.len();
                    if i + mlen <= n
                        && chars[i..i + mlen]
                            .iter()
                            .zip(month.chars())
                            .all(|(&a, b)| a == b)
                    {
                        matched_month = Some(mlen);
                        break;
                    }
                }
                if let Some(mlen) = matched_month {
                    let mut pos = i + mlen;
                    let ws1 = pos;
                    while pos < n && chars[pos].is_whitespace() {
                        pos += 1;
                    }
                    if pos > ws1 {
                        let day_start = pos;
                        while pos < n && chars[pos].is_ascii_digit() && pos - day_start < 2 {
                            pos += 1;
                        }
                        if pos > day_start {
                            if pos < n && chars[pos] == ',' {
                                pos += 1;
                            }
                            let ws2 = pos;
                            while pos < n && chars[pos].is_whitespace() {
                                pos += 1;
                            }
                            if pos > ws2
                                && pos + 4 <= n
                                && chars[pos..pos + 4].iter().all(char::is_ascii_digit)
                                && is_word_boundary_after(chars, pos + 4)
                            {
                                let end = pos + 4;
                                for m in &mut mask[i..end] {
                                    *m = 1;
                                }
                                i = end;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }
}

/// Pure-`std` scanner for `\$\s?\d[\d,]*(?:\.\d+)?`.
fn scan_currency(chars: &[char], mask: &mut [u8]) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if chars[i] == '$' {
            let mut pos = i + 1;
            if pos < n && chars[pos].is_whitespace() {
                pos += 1;
            }
            if pos < n && chars[pos].is_ascii_digit() {
                pos += 1;
                while pos < n && (chars[pos].is_ascii_digit() || chars[pos] == ',') {
                    pos += 1;
                }
                if pos + 1 < n && chars[pos] == '.' && chars[pos + 1].is_ascii_digit() {
                    pos += 2;
                    while pos < n && chars[pos].is_ascii_digit() {
                        pos += 1;
                    }
                }
                for m in &mut mask[i..pos] {
                    *m = 1;
                }
                i = pos;
                continue;
            }
        }
        i += 1;
    }
}

/// Suppresses internal token splits inside detected email addresses and URLs,
/// matching `stanza/models/tokenization/utils.py::update_pred_regex` without external regex crates.
pub fn apply_email_url_protection(chars: &[char], preds: &mut [u8]) {
    let n = chars.len().min(preds.len());
    let mut i = 0;
    while i < n {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        let mut end = i;
        while end < n && !chars[end].is_whitespace() && chars[end] != '"' {
            end += 1;
        }
        if let Some((m_start, m_end)) = find_email_or_url_span(chars, i, end)
            && m_end > m_start
        {
            for p in &mut preds[m_start..(m_end - 1)] {
                *p = 0;
            }
            if preds[m_end - 1] == 0 {
                preds[m_end - 1] = 1;
            }
        }
        i = if end == i { i + 1 } else { end };
    }
}

fn find_email_or_url_span(chars: &[char], start: usize, end: usize) -> Option<(usize, usize)> {
    // Strip common enclosing punctuation around standalone URLs/emails.
    let mut s = start;
    let mut e = end;
    while s < e && matches!(chars[s], '(' | '[' | '{' | '<' | '\'') {
        s += 1;
    }
    while e > s
        && matches!(
            chars[e - 1],
            '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '>' | '\''
        )
    {
        e -= 1;
    }
    if e <= s + 3 {
        return None;
    }
    let slice: String = chars[s..e].iter().collect();
    if looks_like_url(&slice) || looks_like_email(&slice) {
        return Some((s, e));
    }
    None
}

fn looks_like_url(token: &str) -> bool {
    if let Some(rest) = token
        .strip_prefix("http://")
        .or_else(|| token.strip_prefix("https://"))
    {
        return rest.contains('.') && rest.len() >= 4;
    }
    if let Some(rest) = token.strip_prefix("www.") {
        return rest.contains('.') && rest.len() >= 4;
    }
    const TLDS: [&str; 6] = [".gov", ".org", ".edu", ".net", ".com", ".co"];
    for tld in TLDS {
        if let Some(pos) = token.find(tld)
            && pos > 0
            && token[..pos].chars().all(|c| c.is_ascii_alphanumeric())
        {
            let after = &token[pos + tld.len()..];
            if after.is_empty() || after.starts_with('/') || after.starts_with('.') {
                return true;
            }
        }
    }
    false
}

fn looks_like_email(token: &str) -> bool {
    let Some(at_pos) = token.find('@') else {
        return false;
    };
    if at_pos == 0 || at_pos + 1 >= token.len() {
        return false;
    }
    let local = &token[..at_pos];
    let domain = &token[at_pos + 1..];
    if local.contains('@') || domain.contains('@') || !domain.contains('.') {
        return false;
    }
    let local_ok = local.chars().all(|c| {
        c.is_ascii_lowercase()
            || c.is_ascii_digit()
            || matches!(
                c,
                '.' | '!'
                    | '#'
                    | '$'
                    | '%'
                    | '&'
                    | '\''
                    | '*'
                    | '+'
                    | '-'
                    | '/'
                    | '='
                    | '?'
                    | '^'
                    | '_'
                    | '`'
                    | '{'
                    | '|'
                    | '}'
                    | '~'
            )
    });
    let domain_ok = domain.split('.').all(|part| {
        !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
    });
    local_ok && domain_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paragraph_splitting_and_whitespace_normalization_match_upstream() {
        let text = "Hello\u{0097}world.\n  \nSecond   line.\n";
        let paras = split_paragraphs(text);
        assert_eq!(paras, vec!["Hello\u{0097}world.", "Second   line."]);
        assert_eq!(
            preprocess_paragraph(paras[0], false),
            "Hello world.".chars().collect::<Vec<_>>()
        );
        assert_eq!(
            preprocess_paragraph(paras[1], false),
            "Second line.".chars().collect::<Vec<_>>()
        );
    }

    #[test]
    fn structural_and_dictionary_features_compute_expected_spans() {
        let chars: Vec<char> = "Fax: (713) 571-9571 on 28/10/2004 paid $62,500"
            .chars()
            .collect();
        let funcs: Vec<String> = [
            "space_before",
            "capitalized",
            "numeric",
            "end_of_para",
            "start_of_para",
            "labeled_field",
            "phone_id",
            "date_pattern",
            "currency",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let feats = extract_paragraph_features(&chars, &funcs, None, 0).unwrap();
        assert_eq!(feats.len(), chars.len());
        assert_eq!(feats[0].len(), 9);
        // 'F' at 0: capitalized=1, start_of_para=1, labeled_field=1
        assert_eq!(feats[0][1], 1.0);
        assert_eq!(feats[0][4], 1.0);
        assert_eq!(feats[0][5], 1.0);
        // '(' at 5: phone_id=1
        assert_eq!(feats[5][6], 1.0);
        // '2' at 23: date_pattern=1
        assert_eq!(feats[23][7], 1.0);
        // '$' at 39: currency=1
        assert_eq!(feats[39][8], 1.0);

        let dict = LexiconDict::from_lexicon(["hello", "world"]);
        let wchars: Vec<char> = "hello".chars().collect();
        let dfeats = dict.extract_features(&wchars, 0, 5);
        assert_eq!(dfeats.len(), 10);
        assert_eq!(dfeats[3], 1.0); // idx 0 + window 4 -> "hello"
    }

    #[test]
    fn email_and_url_protection_prevents_interior_splits() {
        let chars: Vec<char> = "Visit https://example.org/a or user@test.edu."
            .chars()
            .collect();
        let mut preds = vec![1u8; chars.len()];
        preds[chars.len() - 1] = 2;
        apply_email_url_protection(&chars, &mut preds);
        // Inside "https://example.org/a" (indices 6..27), indices 6..26 must be 0.
        assert!(preds[6..26].iter().all(|&p| p == 0));
        assert_eq!(preds[26], 1);
        // Inside "user@test.edu" (indices 31..44), indices 31..43 must be 0.
        assert!(preds[31..43].iter().all(|&p| p == 0));
        assert_eq!(preds[43], 1);
    }
}
