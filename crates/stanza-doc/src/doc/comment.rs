//! CoNLL-U sentence comment parsing and single-source-of-truth helpers.

// DD:DQ-24 — Keeps sentence metadata (sent_id, doc_id, speaker, sentiment) synchronized with comments.

/// Comment keys that correspond to single-valued `Sentence` attributes.
const SINGLE_VALUE_KEYS: [&str; 6] = [
    "text",
    "sent_id",
    "doc_id",
    "speaker",
    "sentiment",
    "constituency",
];

/// Splits a CoNLL-U `# key = value` comment line into `(key, value)`.
///
/// Returns `None` for non-comment lines or keyless comments such as `# newpar`
/// and `# newdoc`.
pub fn split_comment(line: &str) -> Option<(&str, &str)> {
    let rest = line.strip_prefix('#')?.trim_start();
    let (raw_key, raw_value) = rest.split_once('=')?;
    let key = raw_key.trim();
    if key.is_empty() {
        return None;
    }
    Some((key, raw_value.trim()))
}

pub(crate) fn normalize_comment_line(comment: &str) -> String {
    let trimmed = comment.trim();
    if trimmed.starts_with('#') {
        trimmed.to_string()
    } else {
        format!("# {trimmed}")
    }
}

pub(crate) fn add_comment(comments: &mut Vec<String>, comment: &str) {
    let line = normalize_comment_line(comment);
    let single_key = split_comment(&line)
        .filter(|(key, _)| SINGLE_VALUE_KEYS.contains(key))
        .map(|(key, _)| key.to_string());
    if let Some(key) = single_key {
        replace_by_key(comments, &key, line);
    } else {
        comments.push(line);
    }
}

pub(crate) fn set_comment(comments: &mut Vec<String>, key: &str, value: Option<&str>) {
    let remove_if_empty = key == "speaker";
    match value {
        None => {
            remove_comment(comments, key);
        }
        Some(v) if remove_if_empty && v.is_empty() => {
            remove_comment(comments, key);
        }
        Some(v) => {
            let canonical = format!("# {key} = {v}");
            replace_by_key(comments, key, canonical);
        }
    }
}

pub(crate) fn get_comment<'a>(comments: &'a [String], key: &str) -> Option<&'a str> {
    comments.iter().find_map(|line| {
        let (k, v) = split_comment(line)?;
        if k == key { Some(v) } else { None }
    })
}

pub(crate) fn has_comment(comments: &[String], key: &str) -> bool {
    get_comment(comments, key).is_some()
}

pub(crate) fn remove_comment(comments: &mut Vec<String>, target: &str) -> usize {
    let normalized = normalize_comment_line(target);
    let key_target = if let Some((key, _)) = split_comment(&normalized) {
        Some(key.to_string())
    } else {
        let bare = normalized.trim_start_matches('#').trim();
        if comments
            .iter()
            .any(|line| split_comment(line).is_some_and(|(k, _)| k == bare))
        {
            Some(bare.to_string())
        } else {
            None
        }
    };

    let before = comments.len();
    match key_target {
        Some(key) => {
            comments.retain(|line| split_comment(line).is_none_or(|(k, _)| k != key));
        }
        None => {
            comments.retain(|line| line != &normalized);
        }
    }
    before - comments.len()
}

fn replace_by_key(comments: &mut Vec<String>, key: &str, new_line: String) {
    let mut replaced = false;
    let mut kept = Vec::with_capacity(comments.len() + 1);
    for existing in comments.drain(..) {
        if split_comment(&existing).is_some_and(|(k, _)| k == key) {
            if !replaced {
                kept.push(new_line.clone());
                replaced = true;
            }
        } else {
            kept.push(existing);
        }
    }
    if !replaced {
        kept.push(new_line);
    }
    *comments = kept;
}
