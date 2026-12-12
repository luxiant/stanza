//! Layer-4 [`Processor`] and [`ProcessorFactory`] for sentence sentiment classification
//! (`SentimentProcessor`, `DQ-153`).

// DD:DQ-153 — Implements SentimentProcessor with strict integer label validation (E406), Sentence::set_sentiment comment sync, and bulk_process.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::sync::Arc;

use stanza_doc::Document;
use stanza_infra::constants::ProcessorName;
use stanza_infra::{Result, StanzaError};
use stanza_nn::CheckpointLoadOptions;
use stanza_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{
    backward_charlm_path, forward_charlm_path, foundation_cache_from_context, pretrain_path,
    primary_model_path, resolve_compute_device, resolve_contextual_embedder_for_processor,
};
use crate::common::{chunk_by_max_tokens, load_model_bundle, sort_by_length_desc, unsort_vec};
use crate::sentiment::model::{DEFAULT_SENTIMENT_BATCH_SIZE, SentimentModel};

/// Neural sentence sentiment classification processor (`name = "sentiment"`).
#[derive(Debug)]
pub struct SentimentProcessor {
    model: Arc<SentimentModel>,
    batch_size: usize,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl SentimentProcessor {
    /// Constructs a [`SentimentProcessor`] around an already-loaded [`SentimentModel`].
    pub fn new(model: Arc<SentimentModel>) -> Self {
        let batch_size = model.config().batch_size.max(1);
        Self {
            model,
            batch_size,
            requires: vec![Requirement::from(ProcessorName::Tokenize)],
            provides: vec![Requirement::from(ProcessorName::Sentiment)],
        }
    }

    /// Overrides the word-budget batch size (`batch_size` counted in tokens/words).
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = if batch_size == 0 { 1 } else { batch_size };
        self
    }

    /// Returns a shared reference to the underlying [`SentimentModel`].
    pub const fn model(&self) -> &Arc<SentimentModel> {
        &self.model
    }

    fn annotate_documents(&self, docs: &mut [Document]) -> Result<()> {
        let mut flat_sentences: Vec<Vec<String>> = Vec::new();
        let mut locations: Vec<(usize, usize)> = Vec::new();

        for (doc_idx, doc) in docs.iter().enumerate() {
            for (sent_idx, sent) in doc.sentences().iter().enumerate() {
                let tokens: Vec<String> =
                    sent.tokens().iter().map(|t| t.text().to_string()).collect();
                if tokens.is_empty() {
                    continue;
                }
                flat_sentences.push(tokens);
                locations.push((doc_idx, sent_idx));
            }
        }

        if flat_sentences.is_empty() {
            return Ok(());
        }

        let (sorted_sents, orig_indices) = sort_by_length_desc(flat_sentences, Vec::len);
        let sorted_lens: Vec<usize> = sorted_sents.iter().map(Vec::len).collect();
        let batches = chunk_by_max_tokens(&sorted_lens, sorted_sents.len(), self.batch_size)?;

        let mut sorted_preds: Vec<i32> = Vec::with_capacity(sorted_sents.len());
        for batch in batches {
            let batch_sents: Vec<Vec<String>> =
                batch.iter().map(|&idx| sorted_sents[idx].clone()).collect();
            let preds = self.model.predict_sentiment_ints(&batch_sents)?;
            sorted_preds.extend(preds);
        }

        let preds = unsort_vec(sorted_preds, &orig_indices)?;
        for ((doc_idx, sent_idx), label) in locations.into_iter().zip(preds) {
            let sent = &mut docs[doc_idx].sentences_mut()[sent_idx];
            sent.set_sentiment(Some(label));
        }
        Ok(())
    }
}

impl Processor for SentimentProcessor {
    fn name(&self) -> &str {
        ProcessorName::Sentiment.as_str()
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        self.annotate_documents(std::slice::from_mut(doc))
    }

    fn bulk_process(&self, docs: &mut [Document]) -> Result<()> {
        self.annotate_documents(docs)
    }
}

/// Factory constructing [`SentimentProcessor`] instances (`name = "sentiment"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct SentimentProcessorFactory;

impl ProcessorFactory for SentimentProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Sentiment.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Sentiment)])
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

        let pretrain_p = pretrain_path(config)?.ok_or_else(|| {
            StanzaError::model(
                "sentiment",
                "missing 'pretrain_path' / 'pretrain' dependency for SentimentProcessor",
            )
        })?;
        let pretrain = cache.load_pretrain(&pretrain_p, &load_opts)?;
        let forward_charlm = match forward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };
        let backward_charlm = match backward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };
        let ckpt = load_model_bundle(&model_path, &device, &load_opts)?;
        let bert_embedder =
            resolve_contextual_embedder_for_processor(config, &cache, &model_path, &ckpt, &device)?;

        let model = SentimentModel::load(
            &model_path,
            device,
            &load_opts,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
        )?;
        let batch_size = config
            .get_usize("batch_size")?
            .unwrap_or(DEFAULT_SENTIMENT_BATCH_SIZE);
        let proc = SentimentProcessor::new(Arc::new(model)).with_batch_size(batch_size);
        Ok(Box::new(proc))
    }
}
