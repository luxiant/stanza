//! Pure-Rust NER span and token F1 evaluator matching `stanza/models/ner/scorer.py`.

// DD:DQ-27 — Aligns BIO/BIOES entity span decoding with layer-2 NER tag conventions.
// DD:DQ-199 — Reports sentence/token count mismatches and malformed tags via E512.
// DD:DQ-200 — Uses deterministic BTreeMap/BTreeSet storage and keeps all public types Send + Sync.
// DD:DQ-209 — Implements evaluate_ner_tags, evaluate_ner_documents, NerEvalOptions, and NerEvalReport.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use stanza_resf_doc::doc::Document;
use stanza_resf_infra::{Result, StanzaError};

use crate::confusion::ConfusionMatrix;

use super::ScoreMetrics;

/// Configurable options controlling NER evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NerEvalOptions {
    /// Entity type names to exclude from both gold and predicted evaluation (e.g., `"MISC"`).
    pub ignore_tags: BTreeSet<String>,
    /// When `true` (default), rejects malformed BIO/BIOES tags and illegal transitions with `E512`.
    pub strict_tags: bool,
    /// When `true` (default), also computes token-level micro P/R/F1 and token [`ConfusionMatrix`].
    pub include_token_scores: bool,
    /// Optional 0-indexed `Token::multi_ner` column used by [`evaluate_ner_documents_with_options`].
    /// When `None`, reads `Token::ner()` (default).
    pub multi_ner_column: Option<usize>,
}

impl Default for NerEvalOptions {
    fn default() -> Self {
        Self {
            ignore_tags: BTreeSet::new(),
            strict_tags: true,
            include_token_scores: true,
            multi_ner_column: None,
        }
    }
}

impl NerEvalOptions {
    /// Creates default [`NerEvalOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts an entity type into [`Self::ignore_tags`].
    pub fn with_ignore_tag(mut self, entity_type: impl Into<String>) -> Self {
        self.ignore_tags.insert(entity_type.into());
        self
    }

    /// Sets [`Self::strict_tags`].
    pub const fn with_strict_tags(mut self, strict: bool) -> Self {
        self.strict_tags = strict;
        self
    }

    /// Sets [`Self::include_token_scores`].
    pub const fn with_include_token_scores(mut self, include: bool) -> Self {
        self.include_token_scores = include;
        self
    }

    /// Sets [`Self::multi_ner_column`].
    pub const fn with_multi_ner_column(mut self, column: Option<usize>) -> Self {
        self.multi_ner_column = column;
        self
    }
}

/// Entity-level and optional token-level NER evaluation summary report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NerEvalReport {
    /// Micro-averaged entity-span precision, recall, and F1 across all non-ignored entity types.
    pub entity_micro: ScoreMetrics,
    /// Per-entity-type span metrics in deterministic alphabetical key order.
    pub by_entity: BTreeMap<String, ScoreMetrics>,
    /// Optional token-level micro P/R/F1 matching `ner/scorer.py::score_by_token`.
    pub token_micro: Option<ScoreMetrics>,
    /// Optional token-level [`ConfusionMatrix`] matching `ner/scorer.py::score_by_token`.
    pub token_confusion: Option<ConfusionMatrix>,
}

impl NerEvalReport {
    /// Renders a pure deterministic NER evaluation summary without writing to stdout.
    pub fn format_summary(&self) -> String {
        let mut lines = vec![
            "Score by entity:".to_string(),
            "Prec.\tRec.\tF1".to_string(),
            format!(
                "{:.2}\t{:.2}\t{:.2}",
                self.entity_micro.precision * 100.0,
                self.entity_micro.recall * 100.0,
                self.entity_micro.f1 * 100.0
            ),
        ];
        for (entity, score) in &self.by_entity {
            lines.push(format!(
                "  {entity}: P={:.2} R={:.2} F1={:.2} (tp={} gold={} pred={})",
                score.precision * 100.0,
                score.recall * 100.0,
                score.f1 * 100.0,
                score.correct,
                score.gold_total,
                score.system_total
            ));
        }
        if let Some(tok) = &self.token_micro {
            lines.push(format!(
                "Score by token: Prec={:.2} Rec={:.2} F1={:.2}",
                tok.precision * 100.0,
                tok.recall * 100.0,
                tok.f1 * 100.0
            ));
        }
        lines.join("\n")
    }
}

/// Evaluates nested per-sentence BIO/BIOES NER tag sequences using default [`NerEvalOptions`].
pub fn evaluate_ner_tags<G, P>(gold: &[Vec<G>], predicted: &[Vec<P>]) -> Result<NerEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    evaluate_ner_tags_with_options(gold, predicted, &NerEvalOptions::default())
}

/// Evaluates nested per-sentence BIO/BIOES NER tag sequences using explicit [`NerEvalOptions`].
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if sentence counts differ, any sentence has
/// mismatched token counts, or a malformed tag is encountered when `options.strict_tags == true`.
pub fn evaluate_ner_tags_with_options<G, P>(
    gold: &[Vec<G>],
    predicted: &[Vec<P>],
    options: &NerEvalOptions,
) -> Result<NerEvalReport>
where
    G: AsRef<str>,
    P: AsRef<str>,
{
    // DD:DQ-209 — Rejects sentence/token length mismatches and malformed BIO/BIOES tags with E512.
    if gold.len() != predicted.len() {
        return Err(StanzaError::evaluation(format!(
            "NER sentence count mismatch: gold has {} sentences, predicted has {} sentences",
            gold.len(),
            predicted.len()
        )));
    }

    let mut gold_spans: BTreeSet<EntitySpan> = BTreeSet::new();
    let mut pred_spans: BTreeSet<EntitySpan> = BTreeSet::new();
    let mut tok_correct = 0usize;
    let mut tok_gold = 0usize;
    let mut tok_pred = 0usize;
    let mut tok_confusion = ConfusionMatrix::new();

    for (sent_id, (g_seq, p_seq)) in gold.iter().zip(predicted.iter()).enumerate() {
        if g_seq.len() != p_seq.len() {
            return Err(StanzaError::evaluation(format!(
                "NER token count mismatch at sentence {sent_id}: gold has {}, predicted has {}",
                g_seq.len(),
                p_seq.len()
            )));
        }

        let g_tags: Vec<&str> = g_seq.iter().map(AsRef::as_ref).collect();
        let p_tags: Vec<&str> = p_seq.iter().map(AsRef::as_ref).collect();

        for span in decode_bioes_spans(sent_id, &g_tags, options.strict_tags)? {
            if !options.ignore_tags.contains(&span.entity_type) {
                gold_spans.insert(span);
            }
        }
        for span in decode_bioes_spans(sent_id, &p_tags, options.strict_tags)? {
            if !options.ignore_tags.contains(&span.entity_type) {
                pred_spans.insert(span);
            }
        }

        if options.include_token_scores {
            for (&g_raw, &p_raw) in g_tags.iter().zip(p_tags.iter()) {
                let g = normalize_token_tag(g_raw, &options.ignore_tags);
                let p = normalize_token_tag(p_raw, &options.ignore_tags);
                tok_confusion.record(g, p);
                if g == "O" && p == "O" {
                    continue;
                }
                if g != "O" {
                    tok_gold += 1;
                }
                if p != "O" {
                    tok_pred += 1;
                }
                if g != "O" && g == p {
                    tok_correct += 1;
                }
            }
        }
    }

    let mut tp_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut gold_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut pred_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut all_types: BTreeSet<String> = BTreeSet::new();

    for span in &gold_spans {
        *gold_by_type.entry(span.entity_type.clone()).or_insert(0) += 1;
        all_types.insert(span.entity_type.clone());
    }
    for span in &pred_spans {
        *pred_by_type.entry(span.entity_type.clone()).or_insert(0) += 1;
        all_types.insert(span.entity_type.clone());
        if gold_spans.contains(span) {
            *tp_by_type.entry(span.entity_type.clone()).or_insert(0) += 1;
        }
    }

    let mut by_entity = BTreeMap::new();
    let mut total_tp = 0usize;
    let mut total_gold = 0usize;
    let mut total_pred = 0usize;

    for ent_type in all_types {
        let tp = tp_by_type.get(&ent_type).copied().unwrap_or(0);
        let g = gold_by_type.get(&ent_type).copied().unwrap_or(0);
        let p = pred_by_type.get(&ent_type).copied().unwrap_or(0);
        total_tp += tp;
        total_gold += g;
        total_pred += p;
        by_entity.insert(ent_type, ScoreMetrics::from_counts(tp, g, p, None));
    }

    let entity_micro = ScoreMetrics::from_counts(total_tp, total_gold, total_pred, None);
    let (token_micro, token_confusion) = if options.include_token_scores {
        (
            Some(ScoreMetrics::from_counts(
                tok_correct,
                tok_gold,
                tok_pred,
                None,
            )),
            Some(tok_confusion),
        )
    } else {
        (None, None)
    };

    Ok(NerEvalReport {
        entity_micro,
        by_entity,
        token_micro,
        token_confusion,
    })
}

/// Evaluates NER annotations on two layer-2 [`Document`]s using default [`NerEvalOptions`].
pub fn evaluate_ner_documents(gold: &Document, predicted: &Document) -> Result<NerEvalReport> {
    evaluate_ner_documents_with_options(gold, predicted, &NerEvalOptions::default())
}

/// Evaluates NER annotations on two layer-2 [`Document`]s using explicit [`NerEvalOptions`].
pub fn evaluate_ner_documents_with_options(
    gold: &Document,
    predicted: &Document,
    options: &NerEvalOptions,
) -> Result<NerEvalReport> {
    let gold_tags = extract_doc_ner_tags(gold, options.multi_ner_column)?;
    let pred_tags = extract_doc_ner_tags(predicted, options.multi_ner_column)?;
    evaluate_ner_tags_with_options(&gold_tags, &pred_tags, options)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct EntitySpan {
    sent_id: usize,
    start: usize,
    end: usize,
    entity_type: String,
}

fn extract_doc_ner_tags(doc: &Document, multi_col: Option<usize>) -> Result<Vec<Vec<String>>> {
    let mut sentences = Vec::with_capacity(doc.sentences().len());
    for (s_idx, sent) in doc.sentences().iter().enumerate() {
        let mut seq = Vec::with_capacity(sent.tokens().len());
        for (t_idx, tok) in sent.tokens().iter().enumerate() {
            let tag = match multi_col {
                Some(col) => {
                    let cols = tok.multi_ner().ok_or_else(|| {
                        StanzaError::evaluation(format!(
                            "token ({s_idx}, {t_idx}) has no multi_ner tags for column {col}"
                        ))
                    })?;
                    cols.get(col)
                        .ok_or_else(|| {
                            StanzaError::evaluation(format!(
                                "multi_ner column {col} out of bounds (len {}) at token ({s_idx}, {t_idx})",
                                cols.len()
                            ))
                        })?
                        .clone()
                }
                None => tok.ner().unwrap_or("O").to_string(),
            };
            seq.push(tag);
        }
        sentences.push(seq);
    }
    Ok(sentences)
}

fn normalize_token_tag<'a>(tag: &'a str, ignore_tags: &BTreeSet<String>) -> &'a str {
    if tag == "O" || tag.is_empty() || tag == "_" {
        return "O";
    }
    let body = if tag.len() > 2 && matches!(tag.as_bytes()[1], b'-' | b'_') {
        &tag[2..]
    } else {
        tag
    };
    if ignore_tags.contains(body) { "O" } else { tag }
}

fn parse_tag(tag: &str, sent_id: usize, tok_idx: usize, strict: bool) -> Result<(char, &str)> {
    if tag == "O" {
        return Ok(('O', ""));
    }
    if tag.len() > 2 && matches!(tag.as_bytes()[1], b'-' | b'_') {
        let prefix = tag.as_bytes()[0] as char;
        let entity_type = &tag[2..];
        if matches!(prefix, 'B' | 'I' | 'E' | 'S') && !entity_type.trim().is_empty() {
            return Ok((prefix, entity_type));
        }
    }
    if strict {
        return Err(StanzaError::evaluation(format!(
            "malformed NER tag '{tag}' at sentence {sent_id}, token {tok_idx}"
        )));
    }
    Ok(('O', ""))
}

fn decode_bioes_spans(sent_id: usize, tags: &[&str], strict: bool) -> Result<Vec<EntitySpan>> {
    let mut spans = Vec::new();
    let mut open: Option<(usize, usize, String)> = None;

    for (idx, &raw) in tags.iter().enumerate() {
        let (prefix, ent_type) = parse_tag(raw, sent_id, idx, strict)?;
        match prefix {
            'O' => {
                if let Some((start, end, entity_type)) = open.take() {
                    spans.push(EntitySpan {
                        sent_id,
                        start,
                        end,
                        entity_type,
                    });
                }
            }
            'B' => {
                if let Some((start, end, entity_type)) = open.take() {
                    spans.push(EntitySpan {
                        sent_id,
                        start,
                        end,
                        entity_type,
                    });
                }
                open = Some((idx, idx, ent_type.to_string()));
            }
            'I' => match &mut open {
                Some((_, end, cur_type)) if cur_type == ent_type => {
                    *end = idx;
                }
                Some(_) => {
                    if strict {
                        return Err(StanzaError::evaluation(format!(
                            "NER tag type mismatch for '{raw}' at sentence {sent_id}, token {idx}"
                        )));
                    }
                    if let Some((start, end, entity_type)) = open.take() {
                        spans.push(EntitySpan {
                            sent_id,
                            start,
                            end,
                            entity_type,
                        });
                    }
                    open = Some((idx, idx, ent_type.to_string()));
                }
                None => {
                    if strict {
                        return Err(StanzaError::evaluation(format!(
                            "unexpected continuation NER tag '{raw}' without opening B- at sentence {sent_id}, token {idx}"
                        )));
                    }
                    open = Some((idx, idx, ent_type.to_string()));
                }
            },
            'E' => match open.take() {
                Some((start, _, cur_type)) if cur_type == ent_type => {
                    spans.push(EntitySpan {
                        sent_id,
                        start,
                        end: idx,
                        entity_type: cur_type,
                    });
                }
                Some((start, end, cur_type)) => {
                    if strict {
                        return Err(StanzaError::evaluation(format!(
                            "NER end tag '{raw}' does not match open entity '{cur_type}' at sentence {sent_id}, token {idx}"
                        )));
                    }
                    spans.push(EntitySpan {
                        sent_id,
                        start,
                        end,
                        entity_type: cur_type,
                    });
                    spans.push(EntitySpan {
                        sent_id,
                        start: idx,
                        end: idx,
                        entity_type: ent_type.to_string(),
                    });
                }
                None => {
                    if strict {
                        return Err(StanzaError::evaluation(format!(
                            "unexpected NER end tag '{raw}' without opening B- at sentence {sent_id}, token {idx}"
                        )));
                    }
                    spans.push(EntitySpan {
                        sent_id,
                        start: idx,
                        end: idx,
                        entity_type: ent_type.to_string(),
                    });
                }
            },
            'S' => {
                if let Some((start, end, entity_type)) = open.take() {
                    spans.push(EntitySpan {
                        sent_id,
                        start,
                        end,
                        entity_type,
                    });
                }
                spans.push(EntitySpan {
                    sent_id,
                    start: idx,
                    end: idx,
                    entity_type: ent_type.to_string(),
                });
            }
            _ => {}
        }
    }

    if let Some((start, end, entity_type)) = open.take() {
        spans.push(EntitySpan {
            sent_id,
            start,
            end,
            entity_type,
        });
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::doc::{Sentence, Token, TokenId, Word, WordId};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn ner_types_are_send_and_sync() {
        assert_send_sync::<NerEvalOptions>();
        assert_send_sync::<NerEvalReport>();
    }

    #[test]
    fn bio_and_bioes_entity_and_token_scoring_and_strict_e512_work() {
        // Gold uses BIOES, predicted uses BIO for the same entities + one wrong LOC.
        let gold = vec![vec!["B-PER", "E-PER", "O", "S-ORG", "O"]];
        let pred = vec![vec!["B-PER", "I-PER", "O", "B-ORG", "S-LOC"]];
        let rep = evaluate_ner_tags(&gold, &pred).unwrap();

        // Gold has 2 spans (PER, ORG), pred has 3 spans (PER, ORG, LOC), 2 matched.
        assert_eq!(rep.entity_micro.correct, 2);
        assert_eq!(rep.entity_micro.gold_total, 2);
        assert_eq!(rep.entity_micro.system_total, 3);
        assert!((rep.entity_micro.precision - (2.0 / 3.0)).abs() < 1e-12);
        assert!((rep.entity_micro.recall - 1.0).abs() < 1e-12);
        assert!((rep.by_entity["PER"].f1 - 1.0).abs() < 1e-12);
        assert!((rep.by_entity["ORG"].f1 - 1.0).abs() < 1e-12);
        assert!((rep.by_entity["LOC"].f1 - 0.0).abs() < 1e-12);
        assert!(rep.format_summary().contains("Score by entity:"));

        // Ignore LOC -> perfect 1.0.
        let opts = NerEvalOptions::new().with_ignore_tag("LOC");
        let rep_ign = evaluate_ner_tags_with_options(&gold, &pred, &opts).unwrap();
        assert!((rep_ign.entity_micro.f1 - 1.0).abs() < 1e-12);

        // Malformed tag rejected with E512 in strict mode.
        let bad = vec![vec!["INVALID"]];
        assert_eq!(evaluate_ner_tags(&bad, &bad).unwrap_err().code(), "E512");

        // Length mismatch rejected with E512.
        assert_eq!(
            evaluate_ner_tags(&gold, &[vec!["O"]]).unwrap_err().code(),
            "E512"
        );
    }

    #[test]
    fn evaluate_ner_documents_supports_single_and_multi_ner_columns() {
        let mut t1 = Token::new(
            TokenId::single(1).unwrap(),
            "Alice",
            vec![Word::new(WordId::single(1).unwrap(), "Alice")],
        )
        .unwrap();
        t1.set_ner(Some("S-PER".to_string()));
        t1.set_multi_ner(Some(vec!["S-PER".to_string(), "O".to_string()]));
        let doc = Document::new(vec![Sentence::new(vec![t1])]);

        let rep = evaluate_ner_documents(&doc, &doc).unwrap();
        assert!((rep.entity_micro.f1 - 1.0).abs() < 1e-12);

        let col1_rep = evaluate_ner_documents_with_options(
            &doc,
            &doc,
            &NerEvalOptions::new().with_multi_ner_column(Some(1)),
        )
        .unwrap();
        assert_eq!(col1_rep.entity_micro.gold_total, 0);
    }
}
