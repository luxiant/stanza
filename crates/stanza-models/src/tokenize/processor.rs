//! Layer-4 [`Processor`] and [`ProcessorFactory`] for the neural tokenizer (`TokenizeProcessor`).

// DD:DQ-139 — Implements TokenizeProcessor and TokenizeProcessorFactory with lossless UTF-8 offsets, whitespace slices, and MWT=Yes tagging.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::sync::Arc;

use stanza_resf_doc::{Document, Sentence, Token, TokenId, Word, WordId};
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{
    forward_charlm_path, foundation_cache_from_context, primary_model_path, resolve_compute_device,
};
use crate::tokenize::features::{is_stanza_whitespace, preprocess_paragraph, split_paragraphs};
use crate::tokenize::model::{
    DEFAULT_TOKENIZE_BATCH_SIZE, DEFAULT_TOKENIZE_MAX_SEQLEN, LABEL_MWT_END, LABEL_MWT_SENT_END,
    LABEL_SENT_END, TokenizerModel,
};

const TOKEN_TOO_LONG_REPLACEMENT: &str = "<UNK>";

/// Neural tokenizer and sentence splitter processor (`name = "tokenize"`).
#[derive(Debug, Clone)]
pub struct TokenizeProcessor {
    model: Arc<TokenizerModel>,
    no_ssplit: bool,
    batch_size: usize,
    max_seqlen: usize,
    use_regex_tokens: bool,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl TokenizeProcessor {
    /// Constructs a [`TokenizeProcessor`] around an already-loaded [`TokenizerModel`].
    pub fn new(model: Arc<TokenizerModel>) -> Self {
        let cfg = model.config();
        Self {
            no_ssplit: false,
            batch_size: cfg.batch_size.max(1),
            max_seqlen: cfg.max_seqlen.max(1),
            use_regex_tokens: cfg.use_regex_tokens,
            model,
            requires: Vec::new(),
            provides: vec![Requirement::from(ProcessorName::Tokenize)],
        }
    }

    /// Enables or disables sentence splitting (`tokenize_no_ssplit` / `no_ssplit`).
    pub const fn with_no_ssplit(mut self, no_ssplit: bool) -> Self {
        self.no_ssplit = no_ssplit;
        self
    }

    /// Overrides the inference batch size.
    pub fn with_batch_size(mut self, batch_size: usize) -> Result<Self> {
        if batch_size == 0 {
            return Err(StanzaError::model(
                "tokenize",
                "batch_size must be positive",
            ));
        }
        self.batch_size = batch_size;
        Ok(self)
    }

    /// Overrides the sliding-window maximum sequence length.
    pub fn with_max_seqlen(mut self, max_seqlen: usize) -> Result<Self> {
        if max_seqlen == 0 {
            return Err(StanzaError::model(
                "tokenize",
                "max_seqlen must be positive",
            ));
        }
        self.max_seqlen = max_seqlen;
        Ok(self)
    }

    /// Enables or disables pure-`std` email/URL interior split protection.
    pub const fn with_use_regex_tokens(mut self, enabled: bool) -> Self {
        self.use_regex_tokens = enabled;
        self
    }

    /// Returns a shared reference to the underlying [`TokenizerModel`].
    pub const fn model(&self) -> &Arc<TokenizerModel> {
        &self.model
    }

    fn decode_document_predictions(
        &self,
        orig_text: &str,
        raw_paragraphs: &[Vec<char>],
        pred_paragraphs: &[Vec<u8>],
    ) -> Result<Vec<Sentence>> {
        let orig_chars: Vec<char> = orig_text.chars().collect();
        let norm_chars: Vec<char> = orig_chars
            .iter()
            .map(|&ch| if is_stanza_whitespace(ch) { ' ' } else { ch })
            .collect();
        let mut char_offset = 0usize;
        let skip_newline = self.model.config().skip_newline;
        let use_la_ittb = self.model.config().shorthand == "la_ittb";
        let vocab = self.model.vocab();

        let mut sentences: Vec<Sentence> = Vec::new();
        for (raw, preds) in raw_paragraphs.iter().zip(pred_paragraphs.iter()) {
            let mut current_tok = String::new();
            let mut current_sent_tokens: Vec<(String, u8, usize, usize)> = Vec::new();

            for (&ch, &raw_p) in raw.iter().zip(preds.iter()) {
                let p = if use_la_ittb && (ch == ':' || ch == ';') {
                    LABEL_SENT_END
                } else {
                    raw_p
                };
                current_tok.push(ch);
                if p >= 1 {
                    let normalized = vocab.normalize_token(&current_tok);
                    if normalized.is_empty() {
                        current_tok.clear();
                        continue;
                    }
                    let (st, en) = locate_token_span(
                        &norm_chars,
                        &orig_chars,
                        &current_tok,
                        &mut char_offset,
                        skip_newline,
                    )?;
                    let final_text = if normalized.chars().count() > self.max_seqlen {
                        TOKEN_TOO_LONG_REPLACEMENT.to_string()
                    } else {
                        normalized
                    };
                    current_sent_tokens.push((final_text, p, st, en));
                    current_tok.clear();

                    if (p == LABEL_SENT_END || p == LABEL_MWT_SENT_END) && !self.no_ssplit {
                        sentences.push(build_sentence(&current_sent_tokens, &orig_chars)?);
                        current_sent_tokens.clear();
                    }
                }
            }

            if !current_tok.is_empty() {
                let normalized = vocab.normalize_token(&current_tok);
                if !normalized.is_empty() {
                    let (st, en) = locate_token_span(
                        &norm_chars,
                        &orig_chars,
                        &current_tok,
                        &mut char_offset,
                        skip_newline,
                    )?;
                    let final_text = if normalized.chars().count() > self.max_seqlen {
                        TOKEN_TOO_LONG_REPLACEMENT.to_string()
                    } else {
                        normalized
                    };
                    current_sent_tokens.push((final_text, LABEL_SENT_END, st, en));
                }
            }
            if !current_sent_tokens.is_empty() {
                sentences.push(build_sentence(&current_sent_tokens, &orig_chars)?);
            }
        }

        // Populate lossless whitespace slices across tokens and sentences from original text.
        assign_whitespace_slices(&mut sentences, &orig_chars);
        for (idx, sent) in sentences.iter_mut().enumerate() {
            sent.set_index(Some(idx));
        }
        Ok(sentences)
    }
}

fn locate_token_span(
    norm_chars: &[char],
    orig_chars: &[char],
    current_tok: &str,
    char_offset: &mut usize,
    skip_newline: bool,
) -> Result<(usize, usize)> {
    let tok_chars: Vec<char> = current_tok.chars().collect();
    let mut non_space_parts: Vec<&[char]> = Vec::new();
    let mut i = 0;
    while i < tok_chars.len() {
        while i < tok_chars.len() && tok_chars[i] == ' ' {
            i += 1;
        }
        let start = i;
        while i < tok_chars.len() && tok_chars[i] != ' ' {
            i += 1;
        }
        if i > start {
            non_space_parts.push(&tok_chars[start..i]);
        }
    }

    let mut span_start: Option<usize> = None;
    let mut cursor = *char_offset;

    for part in non_space_parts {
        if !skip_newline {
            let found = find_subslice(norm_chars, part, cursor).ok_or_else(|| {
                StanzaError::processor(
                    "tokenize",
                    format!(
                        "failed to align token '{}' in source text starting at char offset {cursor}",
                        part.iter().collect::<String>()
                    ),
                )
            })?;
            if span_start.is_none() {
                span_start = Some(found);
            }
            cursor = found + part.len();
        } else {
            let mut part_start = None;
            for &expected in part {
                while cursor < orig_chars.len()
                    && (is_stanza_whitespace(orig_chars[cursor]) || orig_chars[cursor] == '\n')
                {
                    cursor += 1;
                }
                if cursor >= norm_chars.len() || norm_chars[cursor] != expected {
                    return Err(StanzaError::processor(
                        "tokenize",
                        format!(
                            "failed to align character '{expected}' in skip_newline mode at offset {cursor}"
                        ),
                    ));
                }
                if part_start.is_none() {
                    part_start = Some(cursor);
                }
                cursor += 1;
            }
            if span_start.is_none() {
                span_start = part_start;
            }
        }
    }

    let st = span_start.unwrap_or(cursor);
    *char_offset = cursor;
    Ok((st, cursor))
}

fn find_subslice(haystack: &[char], needle: &[char], start: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(start);
    }
    if start + needle.len() > haystack.len() {
        return None;
    }
    for pos in start..=(haystack.len() - needle.len()) {
        if &haystack[pos..pos + needle.len()] == needle {
            return Some(pos);
        }
    }
    None
}

fn build_sentence(
    tokens_info: &[(String, u8, usize, usize)],
    orig_chars: &[char],
) -> Result<Sentence> {
    let mut tokens = Vec::with_capacity(tokens_info.len());
    for (i, (text, pred, start_char, end_char)) in tokens_info.iter().enumerate() {
        let one_based = (i + 1) as u32;
        let mut word = Word::new(WordId::Single(one_based), text.clone());
        word.set_start_char(Some(*start_char));
        word.set_end_char(Some(*end_char));

        let mut token = Token::new(TokenId::Single(one_based), text.clone(), vec![word])?;
        token.set_start_char(Some(*start_char));
        token.set_end_char(Some(*end_char));
        if *pred == LABEL_MWT_END || *pred == LABEL_MWT_SENT_END {
            token.misc_set("MWT", "Yes");
        }
        tokens.push(token);
    }
    let mut sentence = Sentence::new(tokens);
    if let (Some(first), Some(last)) = (tokens_info.first(), tokens_info.last()) {
        let sent_text: String = orig_chars[first.2..last.3].iter().collect();
        sentence.set_text(Some(sent_text));
    }
    Ok(sentence)
}

fn assign_whitespace_slices(sentences: &mut [Sentence], orig_chars: &[char]) {
    if sentences.is_empty() {
        return;
    }
    // Collect token (start, end) coordinates linearly across all sentences.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for sent in sentences.iter() {
        for tok in sent.tokens() {
            let st = tok.start_char().unwrap_or(0);
            let en = tok.end_char().unwrap_or(st);
            spans.push((st, en));
        }
    }
    let total = spans.len();
    if total == 0 {
        return;
    }

    let mut global_idx = 0usize;
    for sent in sentences.iter_mut() {
        for tok in sent.tokens_mut().iter_mut() {
            let (st, en) = spans[global_idx];
            if global_idx == 0 {
                let before: String = orig_chars[..st].iter().collect();
                tok.set_spaces_before(before);
            } else {
                tok.set_spaces_before("");
            }
            if global_idx + 1 < total {
                let next_st = spans[global_idx + 1].0;
                let after: String = if next_st >= en {
                    orig_chars[en..next_st].iter().collect()
                } else {
                    String::new()
                };
                tok.set_spaces_after(after);
            } else {
                let after: String = orig_chars[en..].iter().collect();
                tok.set_spaces_after(after);
            }
            global_idx += 1;
        }
    }
}

impl Processor for TokenizeProcessor {
    fn name(&self) -> &str {
        ProcessorName::Tokenize.as_str()
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        let Some(raw_text) = doc.text().map(ToOwned::to_owned) else {
            return Err(StanzaError::processor(
                self.name(),
                "input document has no raw text to tokenize",
            ));
        };
        if raw_text.trim().is_empty() {
            doc.sentences_mut().clear();
            return Ok(());
        }
        let skip_newline = self.model.config().skip_newline;
        let paragraphs: Vec<Vec<char>> = split_paragraphs(&raw_text)
            .into_iter()
            .map(|p| preprocess_paragraph(p, skip_newline))
            .filter(|p| !p.is_empty())
            .collect();
        if paragraphs.is_empty() {
            doc.sentences_mut().clear();
            return Ok(());
        }

        let preds = self.model.predict_paragraphs(
            &paragraphs,
            self.max_seqlen,
            self.batch_size,
            self.use_regex_tokens,
        )?;
        let sentences = self.decode_document_predictions(&raw_text, &paragraphs, &preds)?;
        *doc.sentences_mut() = sentences;
        Ok(())
    }

    fn bulk_process(&self, docs: &mut [Document]) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let skip_newline = self.model.config().skip_newline;
        let mut all_paragraphs: Vec<Vec<char>> = Vec::new();
        let mut doc_ranges: Vec<(Option<String>, usize, usize)> = Vec::with_capacity(docs.len());

        for doc in docs.iter() {
            let Some(raw_text) = doc.text().map(ToOwned::to_owned) else {
                return Err(StanzaError::processor(
                    self.name(),
                    "input document has no raw text to tokenize",
                ));
            };
            let start = all_paragraphs.len();
            if !raw_text.trim().is_empty() {
                for para in split_paragraphs(&raw_text) {
                    let processed = preprocess_paragraph(para, skip_newline);
                    if !processed.is_empty() {
                        all_paragraphs.push(processed);
                    }
                }
            }
            let end = all_paragraphs.len();
            doc_ranges.push((Some(raw_text), start, end));
        }

        let all_preds = if all_paragraphs.is_empty() {
            Vec::new()
        } else {
            self.model.predict_paragraphs(
                &all_paragraphs,
                self.max_seqlen,
                self.batch_size,
                self.use_regex_tokens,
            )?
        };

        for (doc, (text_opt, start, end)) in docs.iter_mut().zip(doc_ranges) {
            if start == end {
                doc.sentences_mut().clear();
                continue;
            }
            let Some(raw_text) = text_opt else {
                doc.sentences_mut().clear();
                continue;
            };
            let sentences = self.decode_document_predictions(
                &raw_text,
                &all_paragraphs[start..end],
                &all_preds[start..end],
            )?;
            *doc.sentences_mut() = sentences;
        }
        Ok(())
    }
}

/// Factory for [`TokenizeProcessor`] (`name = "tokenize"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct TokenizeProcessorFactory;

impl ProcessorFactory for TokenizeProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Tokenize.as_str()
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
        ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let model_path = primary_model_path(config)?;
        let device = resolve_compute_device(ctx.device())?;
        let charlm_forward = if let Some(path) = forward_charlm_path(config)? {
            let cache = foundation_cache_from_context(ctx)?;
            let opts = stanza_resf_nn::CheckpointLoadOptions::new().with_device(device.clone());
            Some(cache.load_charlm(&path, &opts)?)
        } else {
            None
        };
        let model = Arc::new(TokenizerModel::load(&model_path, charlm_forward, device)?);

        let no_ssplit = config
            .get_bool("no_ssplit")?
            .or(config.get_bool("tokenize_no_ssplit")?)
            .unwrap_or(false);
        let batch_size = config.get_usize("batch_size")?.unwrap_or(
            model
                .config()
                .batch_size
                .max(DEFAULT_TOKENIZE_BATCH_SIZE)
                .min(model.config().batch_size.max(1)),
        );
        let max_seqlen = config.get_usize("max_seqlen")?.unwrap_or(
            model
                .config()
                .max_seqlen
                .max(DEFAULT_TOKENIZE_MAX_SEQLEN)
                .min(model.config().max_seqlen.max(1)),
        );
        let use_regex_tokens = config
            .get_bool("use_regex_tokens")?
            .unwrap_or(model.config().use_regex_tokens);

        let processor = TokenizeProcessor::new(model)
            .with_no_ssplit(no_ssplit)
            .with_batch_size(batch_size)?
            .with_max_seqlen(max_seqlen)?
            .with_use_regex_tokens(use_regex_tokens);
        Ok(Box::new(processor))
    }
}
