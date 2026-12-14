//! BIOES and BIO named-entity [`Span`] reconstruction (`build_ents`).

// DD:DQ-27 — Reconstructs named-entity Spans deterministically from token.ner tags.
// DD:DQ-32 — Reads token.ner only with tolerant BIO/BIOES decoding and returns E101 on malformed tags.

use stanza_resf_infra::{Result, StanzaError};

use super::model::{Document, Sentence, Span, Token};

#[derive(Debug, PartialEq, Eq)]
struct RawEntity {
    start_idx: usize,
    end_idx: usize,
    entity_type: String,
}

impl Sentence {
    /// Rebuilds [`Sentence::ents`] from token-level `ner` tags.
    ///
    /// Reads only `token.ner()` (`multi_ner` is ignored and `"_"` is treated as
    /// `None`). Supports both BIOES and BIO tagging schemes and tolerates
    /// incomplete transitions (orphan `I-`/`E-`, unclosed `B-`/`I-`, mid-span
    /// type changes) matching upstream `decode_from_bioes`. Rejects unrecognized
    /// tag formats with [`StanzaError::Document`] (`E101`).
    pub fn build_ents(&mut self) -> Result<()> {
        self.build_ents_with_doc_text(None)
    }

    pub(crate) fn build_ents_with_doc_text(&mut self, doc_text: Option<&str>) -> Result<()> {
        let decoded = decode_from_bioes(self.tokens())?;
        let mut spans = Vec::with_capacity(decoded.len());
        let sent_first_start = self.tokens().first().and_then(Token::start_char);
        let sent_text = self.text();

        for raw in decoded {
            let range = raw.start_idx..(raw.end_idx + 1);
            let slice = &self.tokens()[range.clone()];
            let start_char = slice.first().and_then(Token::start_char);
            let end_char = slice.last().and_then(Token::end_char);
            let span_text = extract_span_text(
                slice,
                start_char,
                end_char,
                doc_text,
                sent_text,
                sent_first_start,
            );
            spans.push(Span::new(
                span_text,
                raw.entity_type,
                start_char,
                end_char,
                range,
            ));
        }

        self.set_ents(spans);
        Ok(())
    }
}

impl Document {
    /// Rebuilds named-entity spans on every [`Sentence`] and aggregates them into [`Document::ents`].
    pub fn build_ents(&mut self) -> Result<()> {
        let doc_text = self.text().map(ToOwned::to_owned);
        let mut all_ents = Vec::new();
        for sentence in self.sentences_mut() {
            sentence.build_ents_with_doc_text(doc_text.as_deref())?;
            all_ents.extend(sentence.ents().iter().cloned());
        }
        self.set_ents(all_ents);
        Ok(())
    }
}

fn decode_from_bioes(tokens: &[Token]) -> Result<Vec<RawEntity>> {
    let mut results = Vec::new();
    let mut active_start: Option<usize> = None;
    let mut active_end: usize = 0;
    let mut active_type: Option<String> = None;

    let flush = |results: &mut Vec<RawEntity>,
                 active_start: &mut Option<usize>,
                 active_end: usize,
                 active_type: &mut Option<String>| {
        if let (Some(start_idx), Some(entity_type)) = (active_start.take(), active_type.take()) {
            results.push(RawEntity {
                start_idx,
                end_idx: active_end,
                entity_type,
            });
        }
    };

    for (idx, token) in tokens.iter().enumerate() {
        let Some(raw_tag) = token.ner() else {
            flush(
                &mut results,
                &mut active_start,
                active_end,
                &mut active_type,
            );
            continue;
        };

        if raw_tag == "_" || raw_tag == "O" {
            flush(
                &mut results,
                &mut active_start,
                active_end,
                &mut active_type,
            );
            continue;
        }

        let (prefix, entity_type) = parse_bioes_tag(raw_tag)?;
        match prefix {
            'B' => {
                flush(
                    &mut results,
                    &mut active_start,
                    active_end,
                    &mut active_type,
                );
                active_start = Some(idx);
                active_end = idx;
                active_type = Some(entity_type.to_string());
            }
            'I' => {
                if active_start.is_none() {
                    active_start = Some(idx);
                }
                active_end = idx;
                active_type = Some(entity_type.to_string());
            }
            'E' => {
                if active_start.is_none() {
                    active_start = Some(idx);
                }
                active_end = idx;
                active_type = Some(entity_type.to_string());
                flush(
                    &mut results,
                    &mut active_start,
                    active_end,
                    &mut active_type,
                );
            }
            'S' => {
                flush(
                    &mut results,
                    &mut active_start,
                    active_end,
                    &mut active_type,
                );
                results.push(RawEntity {
                    start_idx: idx,
                    end_idx: idx,
                    entity_type: entity_type.to_string(),
                });
            }
            _ => {
                return Err(StanzaError::document(format!(
                    "invalid NER tag '{raw_tag}'"
                )));
            }
        }
    }

    flush(
        &mut results,
        &mut active_start,
        active_end,
        &mut active_type,
    );
    Ok(results)
}

fn parse_bioes_tag(tag: &str) -> Result<(char, &str)> {
    let Some((prefix, rest)) = tag.split_once('-') else {
        return Err(StanzaError::document(format!(
            "invalid NER tag '{tag}': expected 'O' or '<B|I|E|S>-<TYPE>'"
        )));
    };
    if prefix.len() != 1 {
        return Err(StanzaError::document(format!(
            "invalid NER tag '{tag}': unknown prefix '{prefix}'"
        )));
    }
    let Some(prefix_ch) = prefix.chars().next() else {
        return Err(StanzaError::document(format!(
            "invalid NER tag '{tag}': empty prefix"
        )));
    };
    if !matches!(prefix_ch, 'B' | 'I' | 'E' | 'S') {
        return Err(StanzaError::document(format!(
            "invalid NER tag '{tag}': expected prefix B, I, E, or S"
        )));
    }
    if rest.trim().is_empty() {
        return Err(StanzaError::document(format!(
            "invalid NER tag '{tag}': entity type must not be empty"
        )));
    }
    Ok((prefix_ch, rest))
}

fn extract_span_text(
    tokens: &[Token],
    start_char: Option<usize>,
    end_char: Option<usize>,
    doc_text: Option<&str>,
    sent_text: Option<&str>,
    sent_first_start: Option<usize>,
) -> String {
    if let (Some(dt), Some(sc), Some(ec)) = (doc_text, start_char, end_char)
        && let Some(sliced) = slice_by_char_offsets(dt, sc, ec)
    {
        return sliced;
    }

    if let (Some(st), Some(sc), Some(ec), Some(base)) =
        (sent_text, start_char, end_char, sent_first_start)
        && sc >= base
        && ec >= sc
        && let Some(sliced) = slice_by_char_offsets(st, sc - base, ec - base)
    {
        return sliced;
    }

    let mut out = String::new();
    for (idx, token) in tokens.iter().enumerate() {
        out.push_str(token.text());
        if idx + 1 < tokens.len() {
            out.push_str(token.spaces_after());
        }
    }
    out
}

fn slice_by_char_offsets(text: &str, start_char: usize, end_char: usize) -> Option<String> {
    if start_char > end_char {
        return None;
    }
    let total_chars = text.chars().count();
    if end_char > total_chars {
        return None;
    }
    Some(
        text.chars()
            .skip(start_char)
            .take(end_char - start_char)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::{Word, WordId};

    fn tok(
        id: u32,
        text: &str,
        ner: Option<&str>,
        start: Option<usize>,
        end: Option<usize>,
    ) -> Token {
        let w = Word::new(WordId::single(id).unwrap(), text);
        let mut t = Token::from_word(w).unwrap();
        t.set_ner(ner.map(ToOwned::to_owned));
        t.set_start_char(start);
        t.set_end_char(end);
        t
    }

    #[test]
    fn build_ents_supports_bioes_bio_and_tolerant_incomplete_sequences() {
        let t1 = tok(1, "Barack", Some("B-PERSON"), Some(0), Some(6));
        let t2 = tok(2, "Obama", Some("E-PERSON"), Some(7), Some(12));
        let t3 = tok(3, "visited", Some("O"), Some(13), Some(20));
        let t4 = tok(4, "New", Some("B-GPE"), Some(21), Some(24));
        let t5 = tok(5, "York", Some("I-GPE"), Some(25), Some(29));
        let mut t6 = tok(6, "Today", Some("S-DATE"), Some(30), Some(35));
        t6.set_multi_ner(Some(vec!["S-ORG".to_string()]));

        let sent = Sentence::new(vec![t1, t2, t3, t4, t5, t6]);
        let mut doc = Document::with_text(vec![sent], "Barack Obama visited New York Today");
        doc.build_ents().unwrap();

        assert_eq!(doc.ents().len(), 3);
        assert_eq!(doc.entities().len(), 3);
        assert_eq!(doc.ents()[0].text(), "Barack Obama");
        assert_eq!(doc.ents()[0].span_type(), "PERSON");
        assert_eq!(doc.ents()[0].token_range(), 0..2);

        // BIO sequence (B-GPE followed by I-GPE then S-DATE) decoded cleanly.
        assert_eq!(doc.ents()[1].text(), "New York");
        assert_eq!(doc.ents()[1].span_type(), "GPE");
        assert_eq!(doc.ents()[1].token_range(), 3..5);

        // multi_ner is ignored; token.ner ("S-DATE") wins.
        assert_eq!(doc.ents()[2].text(), "Today");
        assert_eq!(doc.ents()[2].span_type(), "DATE");

        // Orphan I-, orphan E-, mid-span type change, and unclosed B- are tolerated.
        let mut tricky = Sentence::new(vec![
            tok(1, "Alpha", Some("I-ORG"), None, None),
            tok(2, "Beta", Some("E-LOC"), None, None),
            tok(3, "Gamma", Some("B-MISC"), None, None),
        ]);
        tricky.build_ents().unwrap();
        assert_eq!(tricky.ents().len(), 2);
        assert_eq!(tricky.ents()[0].text(), "Alpha Beta");
        assert_eq!(tricky.ents()[0].span_type(), "LOC");
        assert_eq!(tricky.ents()[1].text(), "Gamma");
        assert_eq!(tricky.ents()[1].span_type(), "MISC");
    }

    #[test]
    fn build_ents_rejects_malformed_ner_tags_with_e101() {
        for bad_tag in ["INVALID", "X-PER", "B-", "S-   ", "O-PER", ""] {
            let mut sent = Sentence::new(vec![tok(1, "Word", Some(bad_tag), None, None)]);
            let err = sent.build_ents().unwrap_err();
            assert_eq!(err.code(), "E101", "tag '{bad_tag}' should fail with E101");
        }
    }
}
