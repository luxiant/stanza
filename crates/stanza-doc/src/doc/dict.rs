//! Strongly-typed `to_dict`/`from_dict` serialization structures and
//! deterministic JSON round-trip methods.

// DD:DQ-21 — Keeps all public dictionary APIs strongly typed without exposing serde_json::Value.
// DD:DQ-28 — Provides TokenDict, WordDict, SpanDict, SentenceDict, DocumentDict and JSON round-trip.
// DD:DQ-32 — Interleaves empty nodes in canonical order (including inside MWT ranges) across to_dict and from_dict.

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use super::coref::CorefAttachment;
use super::id::{TokenId, WordId};
use super::misc;
use super::model::{Document, Sentence, Span, Token, Word};

/// Strongly-typed flat row dictionary emitted by `Token::to_dict` and
/// `Sentence::to_dict`, compatible with Python Stanza's `list[list[dict]]` layout.
///
/// For single-word tokens, token-level `ner`/`multi_ner`/whitespace `misc` are
/// merged into a single row with [`TokenId::Single`]. For MWTs, an MWT header
/// row ([`TokenId::Range`]) is followed immediately by its constituent word
/// rows. Enhanced UD empty nodes appear inline with [`TokenId::Empty`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenDict {
    /// CoNLL-U token, MWT range, or empty-node identifier.
    pub id: TokenId,
    /// Surface form (`FORM`).
    pub text: String,
    /// Lemma (`LEMMA`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lemma: Option<String>,
    /// Universal POS tag (`UPOS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upos: Option<String>,
    /// Treebank-specific POS tag (`XPOS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xpos: Option<String>,
    /// Morphological features (`FEATS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feats: Option<String>,
    /// 1-indexed head word ID (`0` for root), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<u32>,
    /// Dependency relation (`DEPREL`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprel: Option<String>,
    /// Enhanced dependencies (`DEPS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deps: Option<String>,
    /// Miscellaneous annotations (`MISC`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub misc: Option<String>,
    /// Inclusive start character offset, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_char: Option<usize>,
    /// Exclusive end character offset, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_char: Option<usize>,
    /// Token-level NER tag, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ner: Option<String>,
    /// Multi-model NER tags, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_ner: Option<Vec<String>>,
    /// Manual MWT expansion flag, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manual_expansion: Option<bool>,
    /// Coreference attachments on this word, omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coref_chains: Vec<CorefAttachment>,
    /// Morpheme segments, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morphemes: Option<Vec<String>>,
    /// Optional 0-based source CoNLL-U line number, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_number: Option<usize>,
}

/// Strongly-typed dictionary representation of a single [`Word`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordDict {
    /// Word or empty-node identifier.
    pub id: WordId,
    /// Surface form (`FORM`).
    pub text: String,
    /// Lemma (`LEMMA`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lemma: Option<String>,
    /// Universal POS tag (`UPOS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upos: Option<String>,
    /// Treebank-specific POS tag (`XPOS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xpos: Option<String>,
    /// Morphological features (`FEATS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feats: Option<String>,
    /// 1-indexed head word ID (`0` for root), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<u32>,
    /// Dependency relation (`DEPREL`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprel: Option<String>,
    /// Enhanced dependencies (`DEPS`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deps: Option<String>,
    /// Miscellaneous annotations (`MISC`), omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub misc: Option<String>,
    /// Inclusive start character offset, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_char: Option<usize>,
    /// Exclusive end character offset, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_char: Option<usize>,
    /// Manual MWT expansion flag, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manual_expansion: Option<bool>,
    /// Coreference attachments on this word, omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coref_chains: Vec<CorefAttachment>,
    /// Morpheme segments, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morphemes: Option<Vec<String>>,
    /// Optional 0-based source CoNLL-U line number, omitted when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_number: Option<usize>,
}

/// Strongly-typed dictionary representation of a [`Span`].
///
/// Serializes all four keys (`text`, `type`, `start_char`, `end_char`) including
/// `null` for missing offsets, matching Python Stanza's `Span.to_dict()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanDict {
    /// Surface text of the span.
    pub text: String,
    /// Entity or span category, serialized under the `"type"` key.
    #[serde(rename = "type")]
    pub span_type: String,
    /// Inclusive start character offset, if known.
    pub start_char: Option<usize>,
    /// Exclusive end character offset, if known.
    pub end_char: Option<usize>,
}

/// Sentence-level list of flat [`TokenDict`] entries (`list[dict]` in Python Stanza).
pub type SentenceDict = Vec<TokenDict>;

/// Document-level list of [`SentenceDict`] entries (`list[list[dict]]` in Python Stanza).
pub type DocumentDict = Vec<SentenceDict>;

impl From<WordDict> for TokenDict {
    fn from(word: WordDict) -> Self {
        Self {
            id: word.id.to_token_id(),
            text: word.text,
            lemma: word.lemma,
            upos: word.upos,
            xpos: word.xpos,
            feats: word.feats,
            head: word.head,
            deprel: word.deprel,
            deps: word.deps,
            misc: word.misc,
            start_char: word.start_char,
            end_char: word.end_char,
            ner: None,
            multi_ner: None,
            manual_expansion: word.manual_expansion,
            coref_chains: word.coref_chains,
            morphemes: word.morphemes,
            line_number: word.line_number,
        }
    }
}

impl TryFrom<TokenDict> for WordDict {
    type Error = StanzaError;

    fn try_from(entry: TokenDict) -> Result<Self> {
        let Some(word_id) = entry.id.as_word_id() else {
            return Err(StanzaError::document(format!(
                "cannot convert MWT range token '{}' directly into WordDict",
                entry.id
            )));
        };
        Ok(Self {
            id: word_id,
            text: entry.text,
            lemma: entry.lemma,
            upos: entry.upos,
            xpos: entry.xpos,
            feats: entry.feats,
            head: entry.head,
            deprel: entry.deprel,
            deps: entry.deps,
            misc: entry.misc,
            start_char: entry.start_char,
            end_char: entry.end_char,
            manual_expansion: entry.manual_expansion,
            coref_chains: entry.coref_chains,
            morphemes: entry.morphemes,
            line_number: entry.line_number,
        })
    }
}

impl Span {
    /// Converts this span into a [`SpanDict`].
    pub fn to_dict(&self) -> SpanDict {
        SpanDict {
            text: self.text().to_string(),
            span_type: self.span_type().to_string(),
            start_char: self.start_char(),
            end_char: self.end_char(),
        }
    }
}

impl Word {
    /// Converts this word into a [`WordDict`].
    pub fn to_dict(&self) -> WordDict {
        WordDict {
            id: self.id(),
            text: self.text().to_string(),
            lemma: self.lemma().map(ToOwned::to_owned),
            upos: self.upos().map(ToOwned::to_owned),
            xpos: self.xpos().map(ToOwned::to_owned),
            feats: self.feats().map(ToOwned::to_owned),
            head: self.head(),
            deprel: self.deprel().map(ToOwned::to_owned),
            deps: self.deps().map(ToOwned::to_owned),
            misc: self.misc().map(ToOwned::to_owned),
            start_char: self.start_char(),
            end_char: self.end_char(),
            manual_expansion: self.manual_expansion(),
            coref_chains: self.coref_chains().to_vec(),
            morphemes: self.morphemes().map(|m| m.to_vec()),
            line_number: self.line_number(),
        }
    }

    /// Reconstructs a [`Word`] from a [`WordDict`].
    pub fn from_dict(dict: WordDict) -> Result<Self> {
        let mut word = Self::new(dict.id, dict.text);
        word.set_lemma(dict.lemma);
        word.set_upos(dict.upos);
        word.set_xpos(dict.xpos);
        word.set_feats(dict.feats);
        word.set_head(dict.head);
        word.set_deprel(dict.deprel);
        word.set_deps(dict.deps);
        word.set_misc(dict.misc);
        word.set_start_char(dict.start_char);
        word.set_end_char(dict.end_char);
        word.set_manual_expansion(dict.manual_expansion);
        word.set_coref_chains(dict.coref_chains);
        word.set_morphemes(dict.morphemes);
        word.set_line_number(dict.line_number);
        Ok(word)
    }
}

impl Token {
    /// Converts this token (and its constituent words) into flat [`TokenDict`] rows.
    ///
    /// Single-word tokens yield one merged row; MWTs yield the range header row
    /// followed by one row per underlying word.
    pub fn to_dict(&self) -> Vec<TokenDict> {
        let mut rows = Vec::new();
        if self.is_mwt() {
            let merged_misc =
                merge_token_whitespace_misc(self.misc(), self.spaces_before(), self.spaces_after());
            rows.push(TokenDict {
                id: self.id(),
                text: self.text().to_string(),
                lemma: None,
                upos: None,
                xpos: None,
                feats: None,
                head: None,
                deprel: None,
                deps: None,
                misc: merged_misc,
                start_char: self.start_char(),
                end_char: self.end_char(),
                ner: self.ner().map(ToOwned::to_owned),
                multi_ner: self.multi_ner().map(|m| m.to_vec()),
                manual_expansion: self.manual_expansion(),
                coref_chains: Vec::new(),
                morphemes: None,
                line_number: self.line_number(),
            });
            for word in self.words() {
                rows.push(TokenDict::from(word.to_dict()));
            }
        } else if let Some(word) = self.words().first() {
            let mut row = TokenDict::from(word.to_dict());
            if self.ner().is_some() {
                row.ner = self.ner().map(ToOwned::to_owned);
            }
            if self.multi_ner().is_some() {
                row.multi_ner = self.multi_ner().map(|m| m.to_vec());
            }
            if row.start_char.is_none() {
                row.start_char = self.start_char();
            }
            if row.end_char.is_none() {
                row.end_char = self.end_char();
            }
            if row.manual_expansion.is_none() {
                row.manual_expansion = self.manual_expansion();
            }
            if row.line_number.is_none() {
                row.line_number = self.line_number();
            }
            let base_misc = self.misc().or(row.misc.as_deref());
            row.misc =
                merge_token_whitespace_misc(base_misc, self.spaces_before(), self.spaces_after());
            rows.push(row);
        }
        rows
    }
}

impl Sentence {
    /// Converts this sentence into a [`SentenceDict`] in canonical CoNLL-U order.
    ///
    /// Interleaves `empty_words` sorted by [`WordId`]: `0.k` entries precede
    /// the first token, and `i.k` entries appear immediately after `word.id == i`
    /// (including inside MWT ranges such as `8-9`, `8`, `8.1`, `9`).
    pub fn to_dict(&self) -> SentenceDict {
        if self.empty_words().is_empty() {
            let mut rows = Vec::new();
            for token in self.tokens() {
                rows.extend(token.to_dict());
            }
            return rows;
        }

        let mut empties: Vec<&Word> = self.empty_words().iter().collect();
        empties.sort_by_key(|w| w.id());

        let mut rows = Vec::new();
        let mut empty_idx = 0usize;

        while empty_idx < empties.len() && empties[empty_idx].id().major() == 0 {
            rows.push(TokenDict::from(empties[empty_idx].to_dict()));
            empty_idx += 1;
        }

        for token in self.tokens() {
            let token_rows = token.to_dict();
            let mut row_iter = token_rows.into_iter();
            if token.is_mwt()
                && let Some(header) = row_iter.next()
            {
                rows.push(header);
            }
            for (word, word_row) in token.words().iter().zip(row_iter) {
                rows.push(word_row);
                let major = word.id().major();
                while empty_idx < empties.len() && empties[empty_idx].id().major() == major {
                    rows.push(TokenDict::from(empties[empty_idx].to_dict()));
                    empty_idx += 1;
                }
            }
        }

        while empty_idx < empties.len() {
            rows.push(TokenDict::from(empties[empty_idx].to_dict()));
            empty_idx += 1;
        }

        rows
    }

    /// Reconstructs a [`Sentence`] from a flat [`SentenceDict`].
    ///
    /// Groups MWT range rows with their constituent word rows and routes
    /// [`TokenId::Empty`] entries into [`Sentence::empty_words`].
    pub fn from_dict(entries: SentenceDict) -> Result<Self> {
        let mut tokens = Vec::new();
        let mut empty_words = Vec::new();

        struct PendingMwt {
            start: u32,
            end: u32,
            header: TokenDict,
            words: Vec<Word>,
        }

        let mut pending_mwt: Option<PendingMwt> = None;

        for entry in entries {
            match entry.id {
                TokenId::Empty { .. } => {
                    let word_dict = WordDict::try_from(entry)?;
                    empty_words.push(Word::from_dict(word_dict)?);
                }
                TokenId::Range { start, end } => {
                    if let Some(open) = pending_mwt {
                        return Err(StanzaError::document(format!(
                            "nested MWT range '{start}-{end}' while previous MWT '{}-{}' is incomplete",
                            open.start, open.end
                        )));
                    }
                    pending_mwt = Some(PendingMwt {
                        start,
                        end,
                        header: entry,
                        words: Vec::with_capacity((end - start + 1) as usize),
                    });
                }
                TokenId::Single(word_num) => {
                    let ner = entry.ner.clone();
                    let multi_ner = entry.multi_ner.clone();
                    let word_dict = WordDict::try_from(entry)?;
                    let word = Word::from_dict(word_dict)?;

                    if let Some(mut mwt) = pending_mwt.take() {
                        if word_num <= mwt.end {
                            mwt.words.push(word);
                            if word_num == mwt.end {
                                let token =
                                    build_mwt_token(mwt.start, mwt.end, mwt.header, mwt.words)?;
                                tokens.push(token);
                            } else {
                                pending_mwt = Some(mwt);
                            }
                            continue;
                        }
                        return Err(StanzaError::document(format!(
                            "incomplete MWT range '{}-{}': encountered word ID {word_num} before reaching {}",
                            mwt.start, mwt.end, mwt.end
                        )));
                    }

                    let mut token = Token::from_word(word)?;
                    token.set_ner(ner);
                    token.set_multi_ner(multi_ner);
                    apply_whitespace_from_misc(&mut token);
                    tokens.push(token);
                }
            }
        }

        if let Some(open) = pending_mwt {
            return Err(StanzaError::document(format!(
                "incomplete MWT range '{}-{}' at end of sentence",
                open.start, open.end
            )));
        }

        Sentence::with_empty_words(tokens, empty_words)
    }
}

impl Document {
    /// Converts the document into Python Stanza's `list[list[dict]]` ([`DocumentDict`]) layout.
    pub fn to_dict(&self) -> DocumentDict {
        self.sentences().iter().map(Sentence::to_dict).collect()
    }

    /// Reconstructs a [`Document`] from a [`DocumentDict`].
    pub fn from_dict(sentences: DocumentDict) -> Result<Self> {
        let mut built = Vec::with_capacity(sentences.len());
        for (idx, sent_dict) in sentences.into_iter().enumerate() {
            let mut sentence = Sentence::from_dict(sent_dict)?;
            sentence.set_index(Some(idx));
            built.push(sentence);
        }
        Ok(Self::new(built))
    }

    /// Serializes this document's dictionary representation into deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        stanza_resf_infra::serde::to_json_string_pretty(&self.to_dict())
    }

    /// Deserializes a [`Document`] from a JSON string representing a [`DocumentDict`].
    pub fn from_json_str(s: &str) -> Result<Self> {
        let dict: DocumentDict = stanza_resf_infra::serde::from_json_str(s)?;
        Self::from_dict(dict)
    }
}

fn build_mwt_token(start: u32, end: u32, header: TokenDict, words: Vec<Word>) -> Result<Token> {
    let mut token = Token::new(TokenId::range(start, end)?, header.text, words)?;
    token.set_misc(header.misc);
    token.set_ner(header.ner);
    token.set_multi_ner(header.multi_ner);
    token.set_start_char(header.start_char);
    token.set_end_char(header.end_char);
    token.set_manual_expansion(header.manual_expansion);
    token.set_line_number(header.line_number);
    apply_whitespace_from_misc(&mut token);
    Ok(token)
}

pub(crate) fn apply_whitespace_from_misc(token: &mut Token) {
    let (new_before, new_after) = {
        let Some(raw) = token.misc() else {
            return;
        };
        let pieces: Vec<&str> = raw.split('|').collect();
        let before = if pieces
            .iter()
            .any(|p| p.to_ascii_lowercase().starts_with("spacesbefore="))
        {
            Some(misc::misc_to_space_before(Some(raw)))
        } else {
            None
        };
        let after = if pieces.iter().any(|p| {
            let lower = p.to_ascii_lowercase();
            lower.starts_with("spaceafter=") || lower.starts_with("spacesafter=")
        }) {
            Some(misc::misc_to_space_after(Some(raw)))
        } else {
            None
        };
        (before, after)
    };

    if let Some(before) = new_before {
        token.set_spaces_before(before);
    }
    if let Some(after) = new_after {
        token.set_spaces_after(after);
    }
}

pub(crate) fn merge_token_whitespace_misc(
    base_misc: Option<&str>,
    spaces_before: &str,
    spaces_after: &str,
) -> Option<String> {
    let mut parts: Vec<String> = match base_misc {
        Some(raw) if !raw.is_empty() && raw != "_" => raw
            .split('|')
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        _ => Vec::new(),
    };

    let has_after = parts.iter().any(|p| {
        let lower = p.to_ascii_lowercase();
        lower.starts_with("spaceafter=") || lower.starts_with("spacesafter=")
    });
    if !has_after && spaces_after != " " {
        let rendered = misc::space_after_to_misc(spaces_after);
        if !rendered.is_empty() {
            parts.push(rendered);
        }
    }

    let has_before = parts
        .iter()
        .any(|p| p.to_ascii_lowercase().starts_with("spacesbefore="));
    if !has_before && !spaces_before.is_empty() {
        let rendered = misc::space_before_to_misc(spaces_before);
        if !rendered.is_empty() {
            parts.push(rendered);
        }
    }

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("|"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_dict_from_dict_and_json_roundtrip_with_mwt_and_empty_nodes() {
        let mut w1 = Word::new(WordId::single(1).unwrap(), "de");
        w1.set_lemma(Some("de".to_string()));
        w1.set_upos(Some("ADP".to_string()));
        w1.set_head(Some(2));
        w1.set_deprel(Some("case".to_string()));

        let mut w2 = Word::new(WordId::single(2).unwrap(), "le");
        w2.set_lemma(Some("le".to_string()));
        w2.set_upos(Some("DET".to_string()));
        w2.set_head(Some(3));
        w2.set_deprel(Some("det".to_string()));

        let mut mwt = Token::new(TokenId::range(1, 2).unwrap(), "du", vec![w1, w2]).unwrap();
        mwt.set_misc(Some("Lang=fr".to_string()));
        mwt.set_ner(Some("O".to_string()));

        let mut w3 = Word::new(WordId::single(3).unwrap(), "parc");
        w3.set_lemma(Some("parc".to_string()));
        w3.set_upos(Some("NOUN".to_string()));
        w3.set_head(Some(0));
        w3.set_deprel(Some("root".to_string()));
        w3.set_misc(Some("SpaceAfter=No".to_string()));
        let mut t3 = Token::from_word(w3).unwrap();
        t3.set_ner(Some("S-LOC".to_string()));
        t3.set_spaces_after("");

        let e0 = Word::new(WordId::empty(0, 1).unwrap(), "_");
        let e1 = Word::new(WordId::empty(1, 1).unwrap(), "elided");
        let sent = Sentence::with_empty_words(vec![mwt, t3], vec![e1, e0]).unwrap();
        let doc = Document::new(vec![sent]);

        let dict = doc.to_dict();
        assert_eq!(dict.len(), 1);
        let ids: Vec<TokenId> = dict[0].iter().map(|row| row.id).collect();
        // 0.1 precedes 1-2, and 1.1 is interleaved inside the 1-2 MWT right after word 1!
        assert_eq!(
            ids,
            vec![
                TokenId::empty(0, 1).unwrap(),
                TokenId::range(1, 2).unwrap(),
                TokenId::single(1).unwrap(),
                TokenId::empty(1, 1).unwrap(),
                TokenId::single(2).unwrap(),
                TokenId::single(3).unwrap(),
            ]
        );

        let json1 = doc.to_json_string_pretty().unwrap();
        // None fields must be omitted in JSON output.
        assert!(!json1.contains("\"xpos\""));
        assert!(!json1.contains("\"feats\""));

        let restored = Document::from_json_str(&json1).unwrap();
        let json2 = restored.to_json_string_pretty().unwrap();
        assert_eq!(json1, json2);
        assert_eq!(restored.sentences()[0].empty_words().len(), 2);
        assert_eq!(
            restored.sentences()[0].tokens()[0].id(),
            TokenId::range(1, 2).unwrap()
        );
        assert_eq!(restored.sentences()[0].tokens()[1].ner(), Some("S-LOC"));
        assert_eq!(restored.sentences()[0].tokens()[1].spaces_after(), "");
    }

    #[test]
    fn span_to_dict_serializes_all_four_keys_including_null_offsets() {
        let span = Span::new("Stanford", "ORG", None, None, 0..1);
        let dict = span.to_dict();
        let json = stanza_resf_infra::serde::to_json_string_pretty(&dict).unwrap();
        assert!(json.contains("\"text\": \"Stanford\""));
        assert!(json.contains("\"type\": \"ORG\""));
        assert!(json.contains("\"start_char\": null"));
        assert!(json.contains("\"end_char\": null"));
    }
}
