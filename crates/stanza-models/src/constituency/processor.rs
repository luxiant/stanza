//! Layer-4 [`Processor`] and [`ProcessorFactory`] for transition-based constituency parsing
//! (`ConstituencyProcessor`, `ConstituencyProcessorFactory`).

// DD:DQ-162 — Implements ConstituencyProcessor (single and ensemble) with Sentence::set_constituency comment sync and bulk_process.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::sync::Arc;

use stanza_resf_doc::Document;
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::CheckpointLoadOptions;
use stanza_resf_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{
    backward_charlm_path, forward_charlm_path, foundation_cache_from_context, pretrain_path,
    primary_model_path, resolve_compute_device, resolve_contextual_embedder_for_processor,
};
use crate::common::{load_model_bundle, sort_by_length_desc, unsort_vec};
use crate::constituency::model::{ConstituencyEnsemble, ConstituencyModel, is_ensemble_checkpoint};

/// Default sentence-count batch size for [`ConstituencyProcessor`] (`constituency_processor.py`).
pub const DEFAULT_CONSTITUENCY_BATCH_SIZE: usize = 50;

#[derive(Debug)]
enum ConstituencyBackend {
    Single(Arc<ConstituencyModel>),
    Ensemble(Arc<ConstituencyEnsemble>),
}

impl ConstituencyBackend {
    fn uses_xpos(&self) -> bool {
        match self {
            Self::Single(m) => m.uses_xpos(),
            Self::Ensemble(e) => e.uses_xpos(),
        }
    }

    fn parse_sentences(
        &self,
        tagged_sentences: &[Vec<(String, String)>],
        batch_size: usize,
    ) -> Result<Vec<stanza_resf_doc::Tree>> {
        match self {
            Self::Single(m) => m.parse_sentences(tagged_sentences, batch_size),
            Self::Ensemble(e) => e.parse_sentences(tagged_sentences, batch_size),
        }
    }
}

/// Neural constituency parsing processor (`name = "constituency"`).
///
/// Supports both single-model and multi-checkpoint ensemble decoding, writes predicted trees
/// via [`stanza_resf_doc::Sentence::set_constituency`] (synchronizing `# constituency = <PTB>`
/// CoNLL-U comments), leaves [`stanza_resf_doc::Sentence::empty_words`] untouched, and batches
/// across documents in [`Processor::bulk_process`].
#[derive(Debug)]
pub struct ConstituencyProcessor {
    backend: ConstituencyBackend,
    batch_size: usize,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl ConstituencyProcessor {
    /// Constructs a [`ConstituencyProcessor`] wrapping a single [`ConstituencyModel`].
    pub fn new(model: Arc<ConstituencyModel>) -> Self {
        let batch_size = model.config().eval_batch_size.max(1);
        Self {
            backend: ConstituencyBackend::Single(model),
            batch_size,
            requires: vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
            ],
            provides: vec![Requirement::from(ProcessorName::Constituency)],
        }
    }

    /// Constructs a [`ConstituencyProcessor`] wrapping a [`ConstituencyEnsemble`].
    pub fn from_ensemble(ensemble: Arc<ConstituencyEnsemble>) -> Self {
        let batch_size = ensemble
            .models()
            .first()
            .map(|m| m.config().eval_batch_size.max(1))
            .unwrap_or(DEFAULT_CONSTITUENCY_BATCH_SIZE);
        Self {
            backend: ConstituencyBackend::Ensemble(ensemble),
            batch_size,
            requires: vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
            ],
            provides: vec![Requirement::from(ProcessorName::Constituency)],
        }
    }

    /// Overrides the sentence-count batch size.
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = if batch_size == 0 { 1 } else { batch_size };
        self
    }

    /// Configures whether input sentences are already pretagged (`pretagged == true` clears `requires`).
    pub fn with_pretagged(mut self, pretagged: bool) -> Self {
        if pretagged {
            self.requires.clear();
        } else {
            self.requires = vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
            ];
        }
        self
    }

    /// Returns the single underlying [`ConstituencyModel`], if not an ensemble.
    pub fn model(&self) -> Option<&Arc<ConstituencyModel>> {
        match &self.backend {
            ConstituencyBackend::Single(m) => Some(m),
            ConstituencyBackend::Ensemble(_) => None,
        }
    }

    /// Returns the underlying [`ConstituencyEnsemble`], if constructed as an ensemble.
    pub fn ensemble(&self) -> Option<&Arc<ConstituencyEnsemble>> {
        match &self.backend {
            ConstituencyBackend::Single(_) => None,
            ConstituencyBackend::Ensemble(e) => Some(e),
        }
    }

    fn annotate_documents(&self, docs: &mut [Document]) -> Result<()> {
        let uses_xpos = self.backend.uses_xpos();
        let mut flat_sentences: Vec<Vec<(String, String)>> = Vec::new();
        let mut locations: Vec<(usize, usize)> = Vec::new();

        for (doc_idx, doc) in docs.iter().enumerate() {
            for (sent_idx, sent) in doc.sentences().iter().enumerate() {
                let tagged: Vec<(String, String)> = sent
                    .words()
                    .map(|w| {
                        let tag = if uses_xpos { w.xpos() } else { w.upos() }
                            .filter(|s| !s.is_empty())
                            .unwrap_or("_");
                        (w.text().to_string(), tag.to_string())
                    })
                    .collect();
                if tagged.is_empty() {
                    continue;
                }
                flat_sentences.push(tagged);
                locations.push((doc_idx, sent_idx));
            }
        }

        if flat_sentences.is_empty() {
            return Ok(());
        }

        let (sorted_sents, orig_indices) = sort_by_length_desc(flat_sentences, Vec::len);
        let sorted_trees = self
            .backend
            .parse_sentences(&sorted_sents, self.batch_size)?;
        let trees = unsort_vec(sorted_trees, &orig_indices)?;

        for ((doc_idx, sent_idx), tree) in locations.into_iter().zip(trees) {
            docs[doc_idx].sentences_mut()[sent_idx].set_constituency(Some(tree));
        }
        Ok(())
    }
}

impl Processor for ConstituencyProcessor {
    fn name(&self) -> &str {
        ProcessorName::Constituency.as_str()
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

/// Factory constructing [`ConstituencyProcessor`] instances
/// (`name = "constituency"`, `variant = None`, conditional `requires` on `pretagged`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ConstituencyProcessorFactory;

impl ProcessorFactory for ConstituencyProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Constituency.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        // STOP-0 ruling 3: pretagged == true clears requirements; default is [tokenize, pos].
        if config.get_bool("pretagged")?.unwrap_or(false) {
            return Ok(Vec::new());
        }
        Ok(vec![
            Requirement::from(ProcessorName::Tokenize),
            Requirement::from(ProcessorName::Pos),
        ])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Constituency)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        context: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let device = resolve_compute_device(context.device())?;
        let cache = foundation_cache_from_context(context)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());

        let pretrain_p = pretrain_path(config)?.ok_or_else(|| {
            StanzaError::model(
                "constituency",
                "missing 'pretrain_path' / 'pretrain' dependency for ConstituencyProcessor",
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

        let pretagged = config.get_bool("pretagged")?.unwrap_or(false);
        let batch_override = config.get_usize("batch_size")?;

        let mut model_paths = config.model_paths().to_vec();
        if let Some(explicit) = config.get_path("model_path")? {
            if model_paths.is_empty() {
                model_paths.push(explicit.to_path_buf());
            } else if model_paths[0] != explicit {
                model_paths.insert(0, explicit.to_path_buf());
            }
        }
        if model_paths.is_empty() {
            model_paths.push(primary_model_path(config)?);
        }

        let proc = if model_paths.len() > 1 {
            let mut members = Vec::with_capacity(model_paths.len());
            for path in &model_paths {
                let ckpt = load_model_bundle(path, &device, &load_opts)?;
                let bert = resolve_contextual_embedder_for_processor(
                    config, &cache, path, &ckpt, &device,
                )?;
                let model = ConstituencyModel::load(
                    path,
                    device.clone(),
                    &load_opts,
                    Arc::clone(&pretrain),
                    forward_charlm.clone(),
                    backward_charlm.clone(),
                    bert,
                )?;
                members.push(Arc::new(model));
            }
            let ensemble = ConstituencyEnsemble::from_models(members, None)?;
            let mut p =
                ConstituencyProcessor::from_ensemble(Arc::new(ensemble)).with_pretagged(pretagged);
            if let Some(bs) = batch_override {
                p = p.with_batch_size(bs);
            }
            p
        } else {
            let path = &model_paths[0];
            let ckpt = load_model_bundle(path, &device, &load_opts)?;
            let bert =
                resolve_contextual_embedder_for_processor(config, &cache, path, &ckpt, &device)?;
            let mut p = if is_ensemble_checkpoint(&ckpt) {
                let ensemble = ConstituencyEnsemble::from_checkpoint(
                    &ckpt,
                    device,
                    pretrain,
                    forward_charlm,
                    backward_charlm,
                    bert,
                )?;
                ConstituencyProcessor::from_ensemble(Arc::new(ensemble)).with_pretagged(pretagged)
            } else {
                let model = ConstituencyModel::load(
                    path,
                    device,
                    &load_opts,
                    pretrain,
                    forward_charlm,
                    backward_charlm,
                    bert,
                )?;
                ConstituencyProcessor::new(Arc::new(model)).with_pretagged(pretagged)
            };
            if let Some(bs) = batch_override {
                p = p.with_batch_size(bs);
            }
            p
        };

        Ok(Box::new(proc))
    }
}
