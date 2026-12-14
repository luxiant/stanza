//! Deterministic coreference mention clustering, representative mention selection,
//! and MWT/`spaces_after`-aware mention surface text extraction (`DQ-165`).

// DD:DQ-165 — Implements deterministic mention clustering, representative mention ranking, and MWT/spaces_after text extraction.

use std::collections::{BTreeMap, BTreeSet};

use stanza_doc::{Document, TokenId};
use stanza_infra::{Result, StanzaError};

// DD:DQ-263 — Marks CorefDocMention #[non_exhaustive] while keeping CorefDocMention::new as the constructor.
/// Document-local mention span coordinate (`0`-based sentence index and half-open `[start_word, end_word)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub struct CorefDocMention {
    /// 0-based sentence index within the document.
    pub sentence: usize,
    /// 0-based inclusive start word index within `sentence`.
    pub start_word: usize,
    /// 0-based exclusive end word index within `sentence`.
    pub end_word: usize,
}

impl CorefDocMention {
    /// Constructs a validated [`CorefDocMention`] requiring `start_word < end_word`.
    pub fn new(sentence: usize, start_word: usize, end_word: usize) -> Result<Self> {
        if start_word >= end_word {
            return Err(StanzaError::model(
                "coref",
                format!(
                    "CorefDocMention requires start_word < end_word, got {start_word}..{end_word}"
                ),
            ));
        }
        Ok(Self {
            sentence,
            start_word,
            end_word,
        })
    }

    /// Returns the number of regular words covered by this mention span.
    pub const fn word_len(self) -> usize {
        self.end_word - self.start_word
    }
}

/// Deterministically clusters word-head indices from predicted antecedent edges and optional
/// singleton-start flags, matching `models/coref/model.py::CorefModel._clusterize`.
///
/// - Each `(anaphor, antecedent)` edge links two distinct word indices in an undirected graph.
/// - Connected components of size `>= 2` are always emitted sorted ascending.
/// - When `singletons == true`, any unvisited index `i` with `is_start[i] == true` is emitted
///   as a singleton cluster `[i]`.
/// - Returned clusters are sorted lexicographically ascending by their word indices.
pub fn cluster_word_heads(
    n_words: usize,
    edges: &[(usize, usize)],
    is_start: &[bool],
    singletons: bool,
) -> Result<Vec<Vec<usize>>> {
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_words];
    for &(u, v) in edges {
        if u >= n_words || v >= n_words {
            return Err(StanzaError::model(
                "coref",
                format!("coref link ({u}, {v}) out of bounds for document with {n_words} words"),
            ));
        }
        if u == v {
            return Err(StanzaError::model(
                "coref",
                format!("self-link ({u}, {u}) is illegal in word-head clustering"),
            ));
        }
        adj[u].insert(v);
        adj[v].insert(u);
    }

    let mut visited = vec![false; n_words];
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for start in 0..n_words {
        if adj[start].is_empty() || visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(node) = stack.pop() {
            comp.push(node);
            for &next in &adj[node] {
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next);
                }
            }
        }
        comp.sort_unstable();
        if comp.len() > 1 {
            clusters.push(comp);
        }
    }

    if singletons {
        for (idx, &flag) in is_start.iter().enumerate().take(n_words) {
            if flag && !visited[idx] {
                clusters.push(vec![idx]);
            }
        }
    }

    clusters.sort();
    Ok(clusters)
}

/// Deterministically merges mentions into coreference clusters using undirected `(i, j)` links.
///
/// Mentions inside each cluster are deduplicated and sorted in ascending document order
/// `(sentence, start_word, end_word)`. Output clusters are sorted by their earliest mention.
/// When `singletons == false`, clusters containing fewer than 2 mentions are discarded.
pub fn cluster_mentions(
    mentions: &[CorefDocMention],
    links: &[(usize, usize)],
    singletons: bool,
) -> Result<Vec<Vec<CorefDocMention>>> {
    let n = mentions.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for &(u, v) in links {
        if u >= n || v >= n {
            return Err(StanzaError::model(
                "coref",
                format!("mention link ({u}, {v}) out of bounds for {n} mentions"),
            ));
        }
        if u != v {
            adj[u].insert(v);
            adj[v].insert(u);
        }
    }

    let mut visited = vec![false; n];
    let mut clusters: Vec<Vec<CorefDocMention>> = Vec::new();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut stack = vec![start];
        visited[start] = true;
        let mut group: BTreeSet<CorefDocMention> = BTreeSet::new();
        while let Some(node) = stack.pop() {
            group.insert(mentions[node]);
            for &next in &adj[node] {
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next);
                }
            }
        }
        let sorted_group: Vec<CorefDocMention> = group.into_iter().collect();
        if singletons || sorted_group.len() > 1 {
            clusters.push(sorted_group);
        }
    }

    clusters.sort_by(|a, b| a.first().cmp(&b.first()).then_with(|| a.cmp(b)));
    Ok(clusters)
}

/// Selects the representative mention index inside `mentions` following upstream
/// `pipeline/coref_processor.py` priority:
/// 1. Maximum span length (`end_word - start_word`),
/// 2. Maximum count of words with `upos == Some("PROPN")`,
/// 3. Earliest mention in document order (`mentions` assumed sorted ascending).
pub fn select_representative_mention(
    document: &Document,
    mentions: &[CorefDocMention],
) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    let mut max_len: usize = 0;
    let mut max_propn: usize = 0;

    for (idx, mention) in mentions.iter().enumerate() {
        let Some(sentence) = document.sentences().get(mention.sentence) else {
            continue;
        };
        let span_len = mention.word_len();
        let num_propn = sentence
            .words()
            .skip(mention.start_word)
            .take(span_len)
            .filter(|w| w.upos() == Some("PROPN"))
            .count();

        if best_idx.is_none()
            || span_len > max_len
            || (span_len == max_len && num_propn > max_propn)
        {
            best_idx = Some(idx);
            max_len = span_len;
            max_propn = num_propn;
        }
    }

    best_idx
}

/// Reconstructs the surface text of `[start_word, end_word)` (0-based regular word indices)
/// inside sentence `sent_id`, honoring MWT surface tokens and `Token::spaces_after`, matching
/// upstream `pipeline/coref_processor.py::extract_text`.
pub fn extract_mention_text(
    document: &Document,
    sent_id: usize,
    start_word: usize,
    end_word: usize,
) -> Result<String> {
    let Some(sentence) = document.sentences().get(sent_id) else {
        return Err(StanzaError::model(
            "coref",
            format!(
                "sentence index {sent_id} out of bounds for document with {} sentences",
                document.sentences().len()
            ),
        ));
    };

    if start_word >= end_word {
        return Err(StanzaError::model(
            "coref",
            format!(
                "extract_mention_text requires start_word < end_word, got {start_word}..{end_word}"
            ),
        ));
    }

    // Build 0-based regular-word -> (token_idx, word_idx_in_token, token_word_start, token_word_end) map.
    let mut word_to_token: BTreeMap<usize, (usize, usize, usize, usize)> = BTreeMap::new();
    let mut cursor = 0usize;
    for (tok_idx, token) in sentence.tokens().iter().enumerate() {
        let count = token.words().len();
        let tok_start = cursor;
        let tok_end = cursor + count;
        for local_idx in 0..count {
            word_to_token.insert(cursor + local_idx, (tok_idx, local_idx, tok_start, tok_end));
        }
        cursor = tok_end;
    }

    if end_word > cursor {
        return Err(StanzaError::model(
            "coref",
            format!(
                "mention word range {start_word}..{end_word} out of bounds for sentence {sent_id} ({cursor} words)"
            ),
        ));
    }

    let mut pieces: Vec<(&str, &str)> = Vec::new();
    let mut next_idx = start_word;
    while next_idx < end_word {
        let Some(&(tok_idx, local_idx, tok_start, tok_end)) = word_to_token.get(&next_idx) else {
            return Err(StanzaError::model(
                "coref",
                format!("word index {next_idx} missing from token map in sentence {sent_id}"),
            ));
        };
        let token = &sentence.tokens()[tok_idx];
        let is_single_word_token =
            matches!(token.id(), TokenId::Single(_)) && token.words().len() == 1;
        if is_single_word_token {
            pieces.push((token.text(), token.spaces_after()));
            next_idx += 1;
        } else if tok_start >= start_word && tok_end <= end_word {
            // Entire MWT falls inside [start_word, end_word): emit the surface MWT text once.
            pieces.push((token.text(), token.spaces_after()));
            next_idx = tok_end;
        } else {
            // Partial MWT overlap: emit individual word surface text; only the final word carries spaces_after.
            let word = &token.words()[local_idx];
            if next_idx + 1 == tok_end {
                pieces.push((word.text(), token.spaces_after()));
            } else {
                pieces.push((word.text(), ""));
            }
            next_idx += 1;
        }
    }

    let mut out = String::new();
    let last_piece = pieces.len().saturating_sub(1);
    for (idx, (text, space)) in pieces.into_iter().enumerate() {
        out.push_str(text);
        if idx < last_piece {
            out.push_str(space);
        }
    }
    Ok(out)
}
