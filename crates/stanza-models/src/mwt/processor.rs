//! Layer-4 [`Processor`] and [`ProcessorFactory`] for MWT expansion (`MwtProcessor`).

// DD:DQ-140 — Implements MwtProcessor and MwtProcessorFactory preserving manual_expansion, existing TokenId::Range, offsets, whitespace, and empty_words.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::sync::Arc;

use stanza_resf_doc::{Document, Token, TokenId, Word, WordId};
use stanza_resf_infra::Result;
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{primary_model_path, resolve_compute_device};
use crate::mwt::model::MwtModel;

/// Multi-word token expansion processor (`name = "mwt"`).
#[derive(Debug, Clone)]
pub struct MwtProcessor {
    model: Arc<MwtModel>,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl MwtProcessor {
    /// Constructs an [`MwtProcessor`] around an already-loaded [`MwtModel`].
    pub fn new(model: Arc<MwtModel>) -> Self {
        Self {
            model,
            requires: vec![Requirement::from(ProcessorName::Tokenize)],
            provides: vec![Requirement::from(ProcessorName::Mwt)],
        }
    }

    /// Returns a shared reference to the underlying [`MwtModel`].
    pub const fn model(&self) -> &Arc<MwtModel> {
        &self.model
    }

    fn expand_documents(&self, docs: &mut [Document]) -> Result<()> {
        // Collect all eligible MWT=Yes candidates across documents for batched neural expansion.
        let mut candidate_texts: Vec<String> = Vec::new();
        for doc in docs.iter() {
            for sent in doc.sentences() {
                for tok in sent.tokens() {
                    if is_expandable_mwt_candidate(tok) {
                        candidate_texts.push(tok.text().to_string());
                    }
                }
            }
        }

        let expansions = if candidate_texts.is_empty() {
            Vec::new()
        } else {
            let refs: Vec<&str> = candidate_texts.iter().map(String::as_str).collect();
            self.model.expand_tokens(&refs)?
        };

        let mut exp_idx = 0usize;
        for doc in docs.iter_mut() {
            for sent in doc.sentences_mut().iter_mut() {
                let old_tokens = std::mem::take(sent.tokens_mut());
                let mut new_tokens = Vec::with_capacity(old_tokens.len());
                let mut next_word_id: u32 = 1;

                for mut tok in old_tokens {
                    let is_manual = tok.manual_expansion() == Some(true);
                    let already_range = matches!(tok.id(), TokenId::Range { .. });

                    if is_manual || (already_range && !has_mwt_yes_misc(&tok)) {
                        // Preserve manually expanded or already-expanded range tokens; only renumber IDs.
                        let word_count = tok.words().len().max(1) as u32;
                        let start_id = next_word_id;
                        let end_id = start_id + word_count - 1;
                        let new_id = if word_count > 1 {
                            TokenId::range(start_id, end_id)?
                        } else {
                            TokenId::Single(start_id)
                        };
                        let mut updated_words = Vec::with_capacity(tok.words().len());
                        for (offset, old_w) in tok.words().iter().enumerate() {
                            let mut w = old_w.clone();
                            w.set_id(WordId::Single(start_id + offset as u32));
                            w.set_manual_expansion(None);
                            updated_words.push(w);
                        }
                        let mut rebuilt =
                            Token::new(new_id, tok.text().to_string(), updated_words)?;
                        copy_token_metadata(&tok, &mut rebuilt, false);
                        rebuilt.set_manual_expansion(None);
                        new_tokens.push(rebuilt);
                        next_word_id = end_id + 1;
                    } else if is_expandable_mwt_candidate(&tok) {
                        let raw_exp = expansions
                            .get(exp_idx)
                            .map(String::as_str)
                            .unwrap_or(tok.text());
                        exp_idx += 1;
                        let mut pieces: Vec<&str> =
                            raw_exp.split(' ').filter(|p| !p.is_empty()).collect();
                        if pieces.len() <= 1 {
                            pieces = vec![tok.text()];
                        }
                        let start_id = next_word_id;
                        let end_id = start_id + (pieces.len() as u32) - 1;
                        let new_id = if pieces.len() > 1 {
                            TokenId::range(start_id, end_id)?
                        } else {
                            TokenId::Single(start_id)
                        };
                        let mut new_words = Vec::with_capacity(pieces.len());
                        for (i, piece) in pieces.iter().enumerate() {
                            let mut w = Word::new(
                                WordId::Single(start_id + i as u32),
                                (*piece).to_string(),
                            );
                            w.set_start_char(tok.start_char());
                            w.set_end_char(tok.end_char());
                            new_words.push(w);
                        }
                        let mut rebuilt = Token::new(new_id, tok.text().to_string(), new_words)?;
                        copy_token_metadata(&tok, &mut rebuilt, true);
                        new_tokens.push(rebuilt);
                        next_word_id = end_id + 1;
                    } else {
                        // Ordinary single-word token: renumber consecutively starting from 1.
                        let id = next_word_id;
                        let mut updated_words = Vec::with_capacity(tok.words().len());
                        for old_w in tok.words() {
                            let mut w = old_w.clone();
                            w.set_id(WordId::Single(id));
                            w.set_head(None);
                            w.set_deprel(None);
                            w.set_deps(None);
                            updated_words.push(w);
                        }
                        if updated_words.is_empty() {
                            let mut w = Word::new(WordId::Single(id), tok.text().to_string());
                            w.set_start_char(tok.start_char());
                            w.set_end_char(tok.end_char());
                            updated_words.push(w);
                        }
                        let mut rebuilt =
                            Token::new(TokenId::Single(id), tok.text().to_string(), updated_words)?;
                        tok.misc_remove("MWT");
                        copy_token_metadata(&tok, &mut rebuilt, false);
                        new_tokens.push(rebuilt);
                        next_word_id = id + 1;
                    }
                }

                *sent.tokens_mut() = new_tokens;
            }
        }
        Ok(())
    }
}

fn has_mwt_yes_misc(token: &Token) -> bool {
    token.misc_get("MWT") == Some("Yes")
}

fn is_expandable_mwt_candidate(token: &Token) -> bool {
    token.manual_expansion() != Some(true)
        && !matches!(token.id(), TokenId::Range { .. })
        && has_mwt_yes_misc(token)
}

fn copy_token_metadata(src: &Token, dst: &mut Token, strip_mwt_flag: bool) {
    dst.set_start_char(src.start_char());
    dst.set_end_char(src.end_char());
    dst.set_spaces_before(src.spaces_before());
    dst.set_spaces_after(src.spaces_after());
    dst.set_ner(src.ner().map(ToOwned::to_owned));
    dst.set_multi_ner(src.multi_ner().map(|s| s.to_vec()));
    dst.set_line_number(src.line_number());
    dst.set_misc(src.misc().map(ToOwned::to_owned));
    if strip_mwt_flag {
        dst.misc_remove("MWT");
    }
}

impl Processor for MwtProcessor {
    fn name(&self) -> &str {
        ProcessorName::Mwt.as_str()
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        self.expand_documents(std::slice::from_mut(doc))
    }

    fn bulk_process(&self, docs: &mut [Document]) -> Result<()> {
        self.expand_documents(docs)
    }
}

/// Factory for [`MwtProcessor`] (`name = "mwt"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct MwtProcessorFactory;

impl ProcessorFactory for MwtProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Mwt.as_str()
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Mwt)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let model_path = primary_model_path(config)?;
        let device = resolve_compute_device(ctx.device())?;
        let model = Arc::new(MwtModel::load(&model_path, device)?);
        Ok(Box::new(MwtProcessor::new(model)))
    }
}
