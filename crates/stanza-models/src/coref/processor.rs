//! Layer-4 [`Processor`] and [`ProcessorFactory`] for document-level coreference resolution
//! (`CorefProcessor`).

// DD:DQ-165 — Implements CorefProcessor with [tokenize] requirement, regular-word CorefChain/CorefAttachment sync, empty_words immutability, and document-isolated bulk_process.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::sync::Arc;

use stanza_resf_doc::{CorefChain, CorefMention, Document};
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{CheckpointLoadOptions, ExecutionMode};
use stanza_resf_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{
    foundation_cache_from_context, primary_model_path, resolve_compute_device,
    resolve_contextual_embedder_for_processor, resolve_hf_model_dir,
};
use crate::common::load_model_bundle;
use crate::coref::cluster::{CorefDocMention, extract_mention_text, select_representative_mention};
use crate::coref::model::{CorefDocInput, CorefModel};
use crate::subword::HfSubwordTokenizer;

/// Document-level neural coreference resolution processor (`name = "coref"`).
#[derive(Debug)]
pub struct CorefProcessor {
    model: Arc<CorefModel>,
    batch_size: Option<usize>,
    singletons: Option<bool>,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl CorefProcessor {
    /// Constructs a [`CorefProcessor`] around an already-loaded [`CorefModel`].
    pub fn new(model: Arc<CorefModel>) -> Self {
        Self {
            model,
            batch_size: None,
            singletons: None,
            requires: vec![Requirement::from(ProcessorName::Tokenize)],
            provides: vec![Requirement::from(ProcessorName::Coref)],
        }
    }

    /// Overrides the anaphoricity scoring batch size (`a_scoring_batch_size`).
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = if batch_size == 0 {
            Some(1)
        } else {
            Some(batch_size)
        };
        self
    }

    /// Overrides whether singleton clusters are emitted.
    pub const fn with_singletons(mut self, singletons: bool) -> Self {
        self.singletons = Some(singletons);
        self
    }

    /// Returns a shared reference to the underlying [`CorefModel`].
    pub const fn model(&self) -> &Arc<CorefModel> {
        &self.model
    }

    fn process_single_document(&self, doc: &mut Document) -> Result<()> {
        let mut cased_words: Vec<String> = Vec::new();
        let mut sent_ids: Vec<usize> = Vec::new();
        let mut word_pos: Vec<usize> = Vec::new();
        let mut speaker: Vec<String> = Vec::new();

        for (sent_idx, sentence) in doc.sentences().iter().enumerate() {
            let spk = sentence.speaker().unwrap_or("_");
            for (word_idx, word) in sentence.words().enumerate() {
                cased_words.push(word.text().to_string());
                sent_ids.push(sent_idx);
                word_pos.push(word_idx);
                speaker.push(spk.to_string());
            }
        }

        if cased_words.is_empty() {
            doc.set_coref(Vec::new())?;
            return Ok(());
        }

        let input = CorefDocInput {
            document_id: doc
                .sentences()
                .first()
                .and_then(|s| s.doc_id())
                .unwrap_or("wb_doc_1")
                .to_string(),
            cased_words,
            sent_id: sent_ids.clone(),
            speaker,
        };

        let result = self.model.forward_with_options(
            &input,
            ExecutionMode::Eval,
            self.batch_size,
            self.singletons,
            None,
        )?;

        let mut chains: Vec<CorefChain> = Vec::new();
        for raw_cluster in result.span_clusters {
            if raw_cluster.is_empty() {
                continue;
            }
            let mut sorted_spans = raw_cluster;
            sorted_spans.sort_unstable();
            sorted_spans.dedup();

            let mut doc_mentions: Vec<CorefDocMention> = Vec::with_capacity(sorted_spans.len());
            for (doc_start, doc_end_excl) in sorted_spans {
                if doc_start >= doc_end_excl || doc_end_excl > sent_ids.len() {
                    return Err(StanzaError::model(
                        "coref",
                        format!(
                            "predicted coref span ({doc_start}..{doc_end_excl}) out of bounds for {} document words",
                            sent_ids.len()
                        ),
                    ));
                }
                let s_id = sent_ids[doc_start];
                if sent_ids[doc_end_excl - 1] != s_id {
                    return Err(StanzaError::model(
                        "coref",
                        format!(
                            "coref model predicted a span ({doc_start}..{doc_end_excl}) crossing sentence boundaries ({s_id} vs {})",
                            sent_ids[doc_end_excl - 1]
                        ),
                    ));
                }
                let start_w = word_pos[doc_start];
                let end_w = word_pos[doc_end_excl - 1] + 1;
                doc_mentions.push(CorefDocMention::new(s_id, start_w, end_w)?);
            }

            doc_mentions.sort();
            doc_mentions.dedup();

            let best_idx = select_representative_mention(doc, &doc_mentions);
            let representative_text = match best_idx {
                Some(idx) => {
                    let rep = doc_mentions[idx];
                    extract_mention_text(doc, rep.sentence, rep.start_word, rep.end_word)?
                }
                None => "_".to_string(),
            };

            let mut mentions: Vec<CorefMention> = Vec::with_capacity(doc_mentions.len());
            for dm in doc_mentions {
                mentions.push(CorefMention::from_word_span(
                    dm.sentence,
                    dm.start_word,
                    dm.end_word,
                )?);
            }

            let chain = CorefChain::new(chains.len(), mentions, representative_text, best_idx)?;
            chains.push(chain);
        }

        doc.set_coref(chains)?;
        Ok(())
    }
}

impl Processor for CorefProcessor {
    fn name(&self) -> &str {
        ProcessorName::Coref.as_str()
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        self.process_single_document(doc)
    }

    fn bulk_process(&self, docs: &mut [Document]) -> Result<()> {
        // DD:DQ-165 — Guarantees strict document-level chain isolation across batched documents.
        for doc in docs {
            self.process_single_document(doc)?;
        }
        Ok(())
    }
}

/// Factory constructing [`CorefProcessor`] instances (`name = "coref"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct CorefProcessorFactory;

impl ProcessorFactory for CorefProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Coref.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Coref)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        context: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let device = resolve_compute_device(context.device())?;
        let model_path = primary_model_path(config)?;
        let cache = foundation_cache_from_context(context)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());

        let ckpt = load_model_bundle(&model_path, &device, &load_opts)?;
        let embedder =
            resolve_contextual_embedder_for_processor(config, &cache, &model_path, &ckpt, &device)?
                .ok_or_else(|| {
                    StanzaError::model(
                        "coref",
                        "CorefProcessor requires a local Hugging Face transformer directory via 'bert_model_path' / 'bert_model_dir' / 'bert_model'",
                    )
                })?;

        let tokenizer = match resolve_hf_model_dir(config, &ckpt)? {
            Some(dir) => {
                let tok_path = dir.join("tokenizer.json");
                if tok_path.is_file() {
                    Some(Arc::new(HfSubwordTokenizer::from_file(&tok_path)?))
                } else {
                    None
                }
            }
            None => None,
        };

        let model = CorefModel::load(&model_path, device, &load_opts, embedder, tokenizer)?;
        let mut proc = CorefProcessor::new(Arc::new(model));
        if let Some(bs) = config.get_usize("batch_size")? {
            proc = proc.with_batch_size(bs);
        }
        if let Some(singletons) = config.get_bool("singletons")? {
            proc = proc.with_singletons(singletons);
        }
        Ok(Box::new(proc))
    }
}
