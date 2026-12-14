//! Non-neural pretokenized text and token-list tokenizer (`tokenize`, variant `"pretokenized"`).

// DD:DQ-85 — Implements PretokenizedTokenizer and PretokenizedTokenizerFactory with UTF-8 char offsets.
// DD:DQ-78 — Implements object-safe Send + Sync Processor and ProcessorFactory contracts.

use stanza_resf_doc::{Document, Sentence, Token, Word, WordId};
use stanza_resf_infra::constants::{ProcessorName, TOKENIZE};
use stanza_resf_infra::error::{Result, StanzaError};

use crate::config::ProcessorConfig;
use crate::context::ProcessorContext;
use crate::processor::{Processor, ProcessorFactory};
use crate::requirements::Requirement;

/// Canonical variant identifier for [`PretokenizedTokenizer`].
pub const PRETOKENIZED_VARIANT: &str = "pretokenized";

#[derive(Debug, Clone, Copy)]
struct RawTokenSpan {
    byte_start: usize,
    byte_end: usize,
    char_start: usize,
    char_end: usize,
}

/// Non-neural tokenizer for pretokenized whitespace-delimited text or prebuilt [`Document`]s.
///
/// Mirrors Stanford Stanza's `tokenize_pretokenized=True` behavior while preserving the
/// original `doc.text()`, computing accurate UTF-8 scalar character offsets, supporting
/// `no_ssplit`, and populating `spaces_before`/`spaces_after` from the original text.
#[derive(Debug, Clone)]
pub struct PretokenizedTokenizer {
    no_ssplit: bool,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl Default for PretokenizedTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl PretokenizedTokenizer {
    /// Creates a [`PretokenizedTokenizer`] with default settings (`no_ssplit = false`).
    pub fn new() -> Self {
        Self::with_no_ssplit(false)
    }

    /// Creates a [`PretokenizedTokenizer`] with an explicit `no_ssplit` flag.
    pub fn with_no_ssplit(no_ssplit: bool) -> Self {
        Self {
            no_ssplit,
            requires: Vec::new(),
            provides: vec![Requirement::from(ProcessorName::Tokenize)],
        }
    }

    /// Returns `true` if sentence splitting on newlines is disabled.
    pub const fn no_ssplit(&self) -> bool {
        self.no_ssplit
    }

    /// Constructs a tokenized [`Document`] from pre-split sentence token lists, mirroring
    /// Python Stanza's `List[List[str]]` pretokenized input convention.
    ///
    /// Empty inner sentence slices are skipped. Token character offsets are computed against
    /// the space-joined surface text of the non-empty sentences.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Processor`] (`E303`) if a sentence exceeds `u32::MAX` tokens or
    /// if token construction violates document invariants.
    pub fn document_from_tokens<S, T>(sentences: &[S]) -> Result<Document>
    where
        S: AsRef<[T]>,
        T: AsRef<str>,
    {
        let mut raw_text = String::new();
        let mut raw_sentences: Vec<Vec<RawTokenSpan>> = Vec::new();
        let mut char_cursor = 0_usize;

        for sentence in sentences {
            let tokens = sentence.as_ref();
            if tokens.is_empty() {
                continue;
            }
            let mut spans = Vec::with_capacity(tokens.len());
            for tok in tokens {
                let text = tok.as_ref();
                if !raw_text.is_empty() {
                    raw_text.push(' ');
                    char_cursor += 1;
                }
                let byte_start = raw_text.len();
                let char_start = char_cursor;
                raw_text.push_str(text);
                let byte_end = raw_text.len();
                let char_len = text.chars().count();
                char_cursor += char_len;
                spans.push(RawTokenSpan {
                    byte_start,
                    byte_end,
                    char_start,
                    char_end: char_cursor,
                });
            }
            raw_sentences.push(spans);
        }

        let built_sentences = build_sentences_from_spans(&raw_text, &raw_sentences)?;
        Ok(Document::with_text(built_sentences, raw_text))
    }
}

impl Processor for PretokenizedTokenizer {
    fn name(&self) -> &str {
        TOKENIZE
    }

    fn variant(&self) -> Option<&str> {
        Some(PRETOKENIZED_VARIANT)
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        if !doc.sentences().is_empty() {
            return Ok(());
        }

        let Some(raw_text) = doc.text().map(ToOwned::to_owned) else {
            return Ok(());
        };

        let raw_sentences = scan_pretokenized_spans(&raw_text, self.no_ssplit);
        if raw_sentences.is_empty() {
            return Ok(());
        }

        let built_sentences = build_sentences_from_spans(&raw_text, &raw_sentences)?;
        for sentence in built_sentences {
            doc.push_sentence(sentence);
        }
        Ok(())
    }
}

/// Factory registering [`PretokenizedTokenizer`] under `("tokenize", Some("pretokenized"))`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PretokenizedTokenizerFactory;

impl ProcessorFactory for PretokenizedTokenizerFactory {
    fn name(&self) -> &str {
        TOKENIZE
    }

    fn variant(&self) -> Option<&str> {
        Some(PRETOKENIZED_VARIANT)
    }

    fn requires_model_download(&self) -> bool {
        false
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(Vec::new())
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        _ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let no_ssplit = config.get_bool("no_ssplit")?.unwrap_or(false);
        Ok(Box::new(PretokenizedTokenizer::with_no_ssplit(no_ssplit)))
    }
}

fn scan_pretokenized_spans(raw_text: &str, no_ssplit: bool) -> Vec<Vec<RawTokenSpan>> {
    let mut sentences = Vec::new();
    let mut current_sentence: Vec<RawTokenSpan> = Vec::new();
    let mut active_token: Option<(usize, usize)> = None;
    let mut char_idx = 0_usize;

    for (byte_idx, ch) in raw_text.char_indices() {
        if ch.is_whitespace() {
            if let Some((byte_start, char_start)) = active_token.take() {
                current_sentence.push(RawTokenSpan {
                    byte_start,
                    byte_end: byte_idx,
                    char_start,
                    char_end: char_idx,
                });
            }
            if !no_ssplit && ch == '\n' && !current_sentence.is_empty() {
                sentences.push(std::mem::take(&mut current_sentence));
            }
        } else if active_token.is_none() {
            active_token = Some((byte_idx, char_idx));
        }
        char_idx += 1;
    }

    if let Some((byte_start, char_start)) = active_token.take() {
        current_sentence.push(RawTokenSpan {
            byte_start,
            byte_end: raw_text.len(),
            char_start,
            char_end: char_idx,
        });
    }

    if !current_sentence.is_empty() {
        sentences.push(current_sentence);
    }

    sentences
}

fn build_sentences_from_spans(
    raw_text: &str,
    raw_sentences: &[Vec<RawTokenSpan>],
) -> Result<Vec<Sentence>> {
    let flat_spans: Vec<RawTokenSpan> = raw_sentences
        .iter()
        .flat_map(|sentence| sentence.iter().copied())
        .collect();

    let mut sentences = Vec::with_capacity(raw_sentences.len());
    let mut global_token_idx = 0_usize;

    for (sent_idx, spans) in raw_sentences.iter().enumerate() {
        if spans.is_empty() {
            continue;
        }
        let mut tokens = Vec::with_capacity(spans.len());

        for (local_idx, span) in spans.iter().enumerate() {
            let word_id = u32::try_from(local_idx + 1).map_err(|_| {
                StanzaError::processor(TOKENIZE, "sentence token count exceeds u32::MAX")
            })?;
            let token_text = &raw_text[span.byte_start..span.byte_end];
            let mut word = Word::new(WordId::Single(word_id), token_text);
            word.set_start_char(Some(span.char_start));
            word.set_end_char(Some(span.char_end));

            let mut token = Token::from_word(word)?;
            if global_token_idx == 0 {
                token.set_spaces_before(&raw_text[..span.byte_start]);
            } else {
                token.set_spaces_before("");
            }

            if let Some(next_span) = flat_spans.get(global_token_idx + 1) {
                token.set_spaces_after(&raw_text[span.byte_end..next_span.byte_start]);
            } else {
                token.set_spaces_after(&raw_text[span.byte_end..]);
            }

            tokens.push(token);
            global_token_idx += 1;
        }

        let first_byte = spans[0].byte_start;
        let last_byte = spans[spans.len() - 1].byte_end;
        let mut sentence = Sentence::new(tokens);
        sentence.set_index(Some(sent_idx));
        sentence.set_text(Some(raw_text[first_byte..last_byte].to_string()));
        sentences.push(sentence);
    }

    Ok(sentences)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::TokenId;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pretokenized_types_are_send_and_sync() {
        assert_send_sync::<PretokenizedTokenizer>();
        assert_send_sync::<PretokenizedTokenizerFactory>();
    }

    #[test]
    fn handles_empty_and_whitespace_only_documents_without_error() {
        let tokenizer = PretokenizedTokenizer::new();

        let mut no_text = Document::default();
        tokenizer.process(&mut no_text).unwrap();
        assert!(no_text.sentences().is_empty());
        assert_eq!(no_text.text(), None);

        let mut empty_text = Document::with_text(Vec::new(), "");
        tokenizer.process(&mut empty_text).unwrap();
        assert!(empty_text.sentences().is_empty());

        let mut spaces_only = Document::with_text(Vec::new(), "   \r\n\t  \n ");
        tokenizer.process(&mut spaces_only).unwrap();
        assert!(spaces_only.sentences().is_empty());
        assert_eq!(spaces_only.text(), Some("   \r\n\t  \n "));
    }

    #[test]
    fn splits_crlf_sentences_skips_blank_lines_and_preserves_utf8_offsets_and_spaces() {
        let tokenizer = PretokenizedTokenizer::new();
        let raw = "  안녕  세계! \r\n\r\nRust 🦀\tStanza  ";
        let mut doc = Document::with_text(Vec::new(), raw);

        tokenizer.process(&mut doc).unwrap();

        assert_eq!(doc.text(), Some(raw));
        assert_eq!(doc.sentences().len(), 2);

        let s0 = &doc.sentences()[0];
        assert_eq!(s0.index(), Some(0));
        assert_eq!(s0.text(), Some("안녕  세계!"));
        assert_eq!(s0.tokens().len(), 2);

        let t0 = &s0.tokens()[0];
        assert_eq!(t0.id(), TokenId::Single(1));
        assert_eq!(t0.text(), "안녕");
        assert_eq!(t0.start_char(), Some(2));
        assert_eq!(t0.end_char(), Some(4));
        assert_eq!(t0.spaces_before(), "  ");
        assert_eq!(t0.spaces_after(), "  ");
        assert_eq!(t0.words()[0].id(), WordId::Single(1));
        assert_eq!(t0.words()[0].start_char(), Some(2));
        assert_eq!(t0.words()[0].end_char(), Some(4));

        let t1 = &s0.tokens()[1];
        assert_eq!(t1.id(), TokenId::Single(2));
        assert_eq!(t1.text(), "세계!");
        assert_eq!(t1.start_char(), Some(6));
        assert_eq!(t1.end_char(), Some(9));
        assert_eq!(t1.spaces_before(), "");
        assert_eq!(t1.spaces_after(), " \r\n\r\n");

        let s1 = &doc.sentences()[1];
        assert_eq!(s1.index(), Some(1));
        assert_eq!(s1.text(), Some("Rust 🦀\tStanza"));
        assert_eq!(s1.tokens().len(), 3);

        let emoji_tok = &s1.tokens()[1];
        assert_eq!(emoji_tok.id(), TokenId::Single(2));
        assert_eq!(emoji_tok.text(), "🦀");
        // Verify char offset against UTF-8 scalar indices in `raw`.
        let chars: Vec<char> = raw.chars().collect();
        let sliced: String = chars[emoji_tok.start_char().unwrap()..emoji_tok.end_char().unwrap()]
            .iter()
            .collect();
        assert_eq!(sliced, "🦀");
        assert_eq!(emoji_tok.spaces_after(), "\t");

        let last_tok = &s1.tokens()[2];
        assert_eq!(last_tok.text(), "Stanza");
        assert_eq!(last_tok.spaces_after(), "  ");
    }

    #[test]
    fn no_ssplit_merges_lines_into_single_sentence() {
        let factory = PretokenizedTokenizerFactory;
        assert!(!factory.requires_model_download());
        let cfg = ProcessorConfig::new("tokenize")
            .with_variant("pretokenized")
            .with_option("no_ssplit", true);
        let ctx = ProcessorContext::new("en");
        let proc_obj = factory.build(&cfg, &ctx).unwrap();

        let raw = "Hello world\nSecond line";
        let mut doc = Document::with_text(Vec::new(), raw);
        proc_obj.process(&mut doc).unwrap();

        assert_eq!(doc.sentences().len(), 1);
        let texts: Vec<&str> = doc.iter_tokens().map(Token::text).collect();
        assert_eq!(texts, vec!["Hello", "world", "Second", "line"]);
        assert_eq!(doc.sentences()[0].tokens()[1].spaces_after(), "\n");
    }

    #[test]
    fn passes_through_already_populated_document_losslessly() {
        let word = Word::new(WordId::Single(1), "Prebuilt");
        let token = Token::from_word(word).unwrap();
        let mut sent = Sentence::new(vec![token]);
        sent.set_sent_id(Some("s-1"));
        let mut doc = Document::with_text(vec![sent], "different raw text ignored");

        let tokenizer = PretokenizedTokenizer::new();
        tokenizer.process(&mut doc).unwrap();

        assert_eq!(doc.sentences().len(), 1);
        assert_eq!(doc.sentences()[0].sent_id(), Some("s-1"));
        assert_eq!(doc.sentences()[0].tokens()[0].text(), "Prebuilt");
        assert_eq!(doc.text(), Some("different raw text ignored"));
    }

    #[test]
    fn document_from_tokens_builds_document_from_nested_lists() {
        let input: [&[&str]; 3] = [&["Hello", "world"], &[], &["Rust", "🦀"]];
        let doc = PretokenizedTokenizer::document_from_tokens(&input).unwrap();

        assert_eq!(doc.text(), Some("Hello world Rust 🦀"));
        assert_eq!(doc.sentences().len(), 2);
        assert_eq!(doc.sentences()[0].text(), Some("Hello world"));
        assert_eq!(doc.sentences()[1].text(), Some("Rust 🦀"));
        assert_eq!(doc.sentences()[1].tokens()[1].start_char(), Some(17));
        assert_eq!(doc.sentences()[1].tokens()[1].end_char(), Some(18));
    }
}
