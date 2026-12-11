//! Lossless CoNLL-U column-10 (`MISC`) key-value and whitespace helpers.

// DD:DQ-24 — Preserves raw MISC entries while providing deterministic key-value lookup and update.

/// Splits a raw CoNLL-U `MISC` string into pipe-delimited `(key, Option<value>)` pairs.
///
/// Entries without `=` (opaque flags or bare tags) yield `(entry, None)` so
/// callers can inspect them without losing raw content.
pub fn misc_entries(misc: Option<&str>) -> Vec<(&str, Option<&str>)> {
    let Some(raw) = misc else {
        return Vec::new();
    };
    if raw.is_empty() || raw == "_" {
        return Vec::new();
    }
    raw.split('|')
        .filter(|item| !item.is_empty())
        .map(|item| match item.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (item, None),
        })
        .collect()
}

/// Looks up the first value associated with `key` in a pipe-delimited `MISC` string.
pub fn misc_get<'a>(misc: Option<&'a str>, key: &str) -> Option<&'a str> {
    misc_entries(misc)
        .into_iter()
        .find_map(|(k, v)| if k == key { v } else { None })
}

/// Inserts or updates `key=value` in a pipe-delimited `MISC` string deterministically.
///
/// If `key` already exists, its first occurrence is replaced in place and any
/// duplicate occurrences of `key` are removed; otherwise `key=value` is appended
/// at the end, preserving the exact order of all other entries.
pub fn misc_set(misc: Option<&str>, key: &str, value: &str) -> String {
    let formatted = format!("{key}={value}");
    let Some(raw) = misc else {
        return formatted;
    };
    if raw.is_empty() || raw == "_" {
        return formatted;
    }

    let mut out = Vec::new();
    let mut replaced = false;
    for item in raw.split('|').filter(|entry| !entry.is_empty()) {
        if let Some((existing_key, _)) = item.split_once('=')
            && existing_key == key
        {
            if !replaced {
                out.push(formatted.as_str());
                replaced = true;
            }
            continue;
        }
        out.push(item);
    }

    if !replaced {
        out.push(formatted.as_str());
    }

    out.join("|")
}

/// Removes all `key=...` entries from a pipe-delimited `MISC` string.
///
/// Returns `None` if no entries remain after removal.
pub fn misc_remove(misc: Option<&str>, key: &str) -> Option<String> {
    let raw = misc?;
    if raw.is_empty() || raw == "_" {
        return None;
    }

    let kept: Vec<&str> = raw
        .split('|')
        .filter(|item| !item.is_empty())
        .filter(|item| {
            item.split_once('=')
                .is_none_or(|(existing_key, _)| existing_key != key)
        })
        .collect();

    if kept.is_empty() {
        None
    } else {
        Some(kept.join("|"))
    }
}

/// Escapes whitespace characters for UD `SpacesAfter` / `SpacesBefore` `MISC` annotations.
pub fn escape_misc_space(space: &str) -> String {
    let mut out = String::with_capacity(space.len());
    for ch in space.chars() {
        match ch {
            ' ' => out.push_str("\\s"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '|' => out.push_str("\\p"),
            '\\' => out.push_str("\\\\"),
            '\u{00A0}' => out.push_str("\\u00A0"),
            other => out.push(other),
        }
    }
    out
}

/// Unescapes UD `SpacesAfter` / `SpacesBefore` escape sequences back into raw whitespace.
pub fn unescape_misc_space(misc_space: &str) -> String {
    let mut out = String::with_capacity(misc_space.len());
    let mut rest = misc_space;

    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("\\s") {
            out.push(' ');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("\\t") {
            out.push('\t');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("\\r") {
            out.push('\r');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("\\n") {
            out.push('\n');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("\\p") {
            out.push('|');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("\\\\") {
            out.push('\\');
            rest = after;
        } else if let Some(after) = rest.strip_prefix("\\u00A0") {
            out.push('\u{00A0}');
            rest = after;
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }

    out
}

/// Converts a leading whitespace string into a UD `SpacesBefore=...` `MISC` entry.
///
/// Returns an empty string when `space` is empty.
pub fn space_before_to_misc(space: &str) -> String {
    if space.is_empty() {
        String::new()
    } else {
        format!("SpacesBefore={}", escape_misc_space(space))
    }
}

/// Converts a trailing whitespace string into a UD `SpaceAfter=No` or `SpacesAfter=...` entry.
///
/// Returns an empty string for the default single space `" "`.
pub fn space_after_to_misc(space: &str) -> String {
    if space.is_empty() {
        "SpaceAfter=No".to_string()
    } else if space == " " {
        String::new()
    } else {
        format!("SpacesAfter={}", escape_misc_space(space))
    }
}

/// Extracts `SpacesBefore` from a CoNLL-U `MISC` field, defaulting to `""`.
pub fn misc_to_space_before(misc: Option<&str>) -> String {
    let Some(raw) = misc else {
        return String::new();
    };
    for piece in raw.split('|') {
        if let Some((key, value)) = piece.split_once('=')
            && key.eq_ignore_ascii_case("spacesbefore")
        {
            return unescape_misc_space(value);
        }
    }
    String::new()
}

/// Extracts `SpaceAfter` or `SpacesAfter` from a CoNLL-U `MISC` field, defaulting to `" "`.
pub fn misc_to_space_after(misc: Option<&str>) -> String {
    let Some(raw) = misc else {
        return " ".to_string();
    };
    let pieces: Vec<&str> = raw.split('|').collect();
    if pieces
        .iter()
        .any(|p| p.eq_ignore_ascii_case("spaceafter=no") || *p == "SpaceAfter=No~")
    {
        return String::new();
    }
    if pieces.contains(&"SpaceAfter=Yes") {
        return " ".to_string();
    }
    for piece in pieces {
        if let Some((key, value)) = piece.split_once('=')
            && (key == "SpaceAfter" || key == "SpacesAfter")
        {
            return unescape_misc_space(value);
        }
    }
    " ".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misc_key_value_helpers_preserve_order_and_handle_updates() {
        let initial = Some("SpaceAfter=No|Lang=en|BareFlag");
        assert_eq!(misc_get(initial, "SpaceAfter"), Some("No"));
        assert_eq!(misc_get(initial, "Lang"), Some("en"));
        assert_eq!(misc_get(initial, "BareFlag"), None);
        assert_eq!(misc_get(initial, "Missing"), None);

        let updated = misc_set(initial, "Lang", "fr");
        assert_eq!(updated, "SpaceAfter=No|Lang=fr|BareFlag");

        let appended = misc_set(Some(&updated), "start_char", "0");
        assert_eq!(appended, "SpaceAfter=No|Lang=fr|BareFlag|start_char=0");

        let removed = misc_remove(Some(&appended), "SpaceAfter");
        assert_eq!(removed.as_deref(), Some("Lang=fr|BareFlag|start_char=0"));

        assert_eq!(misc_remove(Some("Only=1"), "Only"), None);
    }

    #[test]
    fn whitespace_misc_roundtrip_matches_upstream_conventions() {
        assert_eq!(space_after_to_misc(""), "SpaceAfter=No");
        assert_eq!(space_after_to_misc(" "), "");
        assert_eq!(space_after_to_misc("\n\t"), "SpacesAfter=\\n\\t");
        assert_eq!(space_before_to_misc(""), "");
        assert_eq!(space_before_to_misc("  "), "SpacesBefore=\\s\\s");

        assert_eq!(misc_to_space_after(Some("SpaceAfter=No")), "");
        assert_eq!(misc_to_space_after(Some("SpacesAfter=\\s\\n")), " \n");
        assert_eq!(misc_to_space_after(None), " ");
        assert_eq!(misc_to_space_before(Some("SpacesBefore=\\t\\s")), "\t ");
        assert_eq!(misc_to_space_before(None), "");
    }
}
