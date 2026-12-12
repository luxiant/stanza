//! Layer-4 [`Processor`] and [`ProcessorFactory`] for single- and multi-package
//! named entity recognition (`NerProcessor`, `DQ-152`, `STOP-0` ruling 3).

// DD:DQ-152 — Implements NerProcessor with single/multi-package merge_tags, token.ner + token.multi_ner updates, Sentence::build_ents(), and bulk_process.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::path::PathBuf;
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
    resolve_compute_device, resolve_contextual_embedder_for_processor,
};
use crate::common::{chunk_by_max_tokens, load_model_bundle, sort_by_length_desc, unsort_vec};
use crate::ner::model::{DEFAULT_NER_BATCH_SIZE, DEFAULT_NER_MAX_BATCH_WORDS, NerModel};
use crate::ner::tags::merge_tags;

/// Neural NER processor (`name = "ner"`) supporting single or multi-package sequential merging.
#[derive(Debug)]
pub struct NerProcessor {
    models: Vec<Arc<NerModel>>,
    batch_size: usize,
    max_batch_words: usize,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl NerProcessor {
    /// Constructs a [`NerProcessor`] from a single [`NerModel`].
    pub fn new(model: Arc<NerModel>) -> Self {
        let batch_size = model.config().batch_size.max(1);
        let max_batch_words = model.config().max_batch_words;
        Self {
            models: vec![model],
            batch_size,
            max_batch_words,
            requires: vec![Requirement::from(ProcessorName::Tokenize)],
            provides: vec![Requirement::from(ProcessorName::Ner)],
        }
    }

    /// Constructs a [`NerProcessor`] from one or more ordered [`NerModel`]s
    /// (earlier models take precedence during [`merge_tags`]).
    pub fn from_models(models: Vec<Arc<NerModel>>) -> Result<Self> {
        if models.is_empty() {
            return Err(StanzaError::model(
                "ner",
                "NerProcessor requires at least one NerModel",
            ));
        }
        let batch_size = models[0].config().batch_size.max(1);
        let max_batch_words = models[0].config().max_batch_words;
        Ok(Self {
            models,
            batch_size,
            max_batch_words,
            requires: vec![Requirement::from(ProcessorName::Tokenize)],
            provides: vec![Requirement::from(ProcessorName::Ner)],
        })
    }

    /// Overrides batching parameters (`batch_size` and `max_batch_words`).
    pub const fn with_batching(mut self, batch_size: usize, max_batch_words: usize) -> Self {
        self.batch_size = if batch_size == 0 { 1 } else { batch_size };
        self.max_batch_words = max_batch_words;
        self
    }

    /// Returns all loaded [`NerModel`]s in priority order.
    pub fn models(&self) -> &[Arc<NerModel>] {
        &self.models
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
            for doc in docs.iter_mut() {
                doc.build_ents()?;
            }
            return Ok(());
        }

        let (sorted_sents, orig_indices) = sort_by_length_desc(flat_sentences, Vec::len);
        let sorted_lens: Vec<usize> = sorted_sents.iter().map(Vec::len).collect();
        let batches = chunk_by_max_tokens(&sorted_lens, self.batch_size, self.max_batch_words)?;

        let mut per_model_preds: Vec<Vec<Vec<String>>> = Vec::with_capacity(self.models.len());
        for model in &self.models {
            let mut sorted_preds: Vec<Vec<String>> = Vec::with_capacity(sorted_sents.len());
            for batch in &batches {
                let batch_sents: Vec<Vec<String>> =
                    batch.iter().map(|&idx| sorted_sents[idx].clone()).collect();
                let preds = model.predict_tags(&batch_sents)?;
                sorted_preds.extend(preds);
            }
            per_model_preds.push(unsort_vec(sorted_preds, &orig_indices)?);
        }

        for (sent_pos, &(doc_idx, sent_idx)) in locations.iter().enumerate() {
            let model_tag_seqs: Vec<Vec<String>> = per_model_preds
                .iter()
                .map(|m_preds| m_preds[sent_pos].clone())
                .collect();
            let merged = merge_tags(&model_tag_seqs)?;
            let sent = &mut docs[doc_idx].sentences_mut()[sent_idx];
            let token_count = sent.tokens().len();
            if merged.len() != token_count {
                return Err(StanzaError::processor(
                    self.name(),
                    format!(
                        "NER prediction length ({}) does not match token count ({token_count})",
                        merged.len()
                    ),
                ));
            }
            for (tok_idx, token) in sent.tokens_mut().iter_mut().enumerate() {
                token.set_ner(Some(merged[tok_idx].clone()));
                let multi: Vec<String> = model_tag_seqs
                    .iter()
                    .map(|seq| seq[tok_idx].clone())
                    .collect();
                token.set_multi_ner(Some(multi));
            }
        }

        // Rebuild Sentence::ents and Document::ents from canonical token.ner() (DQ-25, DQ-152).
        for doc in docs.iter_mut() {
            doc.build_ents()?;
        }
        Ok(())
    }
}

impl Processor for NerProcessor {
    fn name(&self) -> &str {
        ProcessorName::Ner.as_str()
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

/// Factory constructing [`NerProcessor`] instances (`name = "ner"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NerProcessorFactory;

impl ProcessorFactory for NerProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Ner.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Ner)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        context: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let device = resolve_compute_device(context.device())?;
        let cache = foundation_cache_from_context(context)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());

        let model_paths = resolve_ner_model_paths(config)?;
        let pretrain = match pretrain_path(config)? {
            Some(path) => Some(cache.load_pretrain(&path, &load_opts)?),
            None => None,
        };
        let forward_charlm = match forward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };
        let backward_charlm = match backward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };

        let mut models = Vec::with_capacity(model_paths.len());
        for model_path in &model_paths {
            let ckpt = load_model_bundle(model_path, &device, &load_opts)?;
            let bert_embedder = resolve_contextual_embedder_for_processor(
                config, &cache, model_path, &ckpt, &device,
            )?;
            let model = NerModel::load(
                model_path,
                device.clone(),
                &load_opts,
                pretrain.clone(),
                forward_charlm.clone(),
                backward_charlm.clone(),
                bert_embedder,
            )?;
            models.push(Arc::new(model));
        }

        let mut proc = NerProcessor::from_models(models)?;
        let batch_size = config.get_usize("batch_size")?.unwrap_or(
            proc.batch_size
                .max(DEFAULT_NER_BATCH_SIZE)
                .min(proc.batch_size),
        );
        let max_batch_words = config
            .get_usize("max_batch_words")?
            .unwrap_or(DEFAULT_NER_MAX_BATCH_WORDS);
        proc = proc.with_batching(batch_size, max_batch_words);
        Ok(Box::new(proc))
    }
}

fn resolve_ner_model_paths(config: &ProcessorConfig) -> Result<Vec<PathBuf>> {
    if let Some(raw) = config.get_str("model_path")? {
        let paths: Vec<PathBuf> = raw
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
        if !paths.is_empty() {
            return Ok(paths);
        }
    }
    if let Some(path) = config.get_path("model_path")? {
        return Ok(vec![path.to_path_buf()]);
    }
    if !config.model_paths().is_empty() {
        return Ok(config.model_paths().to_vec());
    }
    Err(StanzaError::model(
        "ner",
        "missing primary NER model path(s) in processor configuration",
    ))
}
