//! Layer-4 [`Processor`] and [`ProcessorFactory`] for ensemble lemmatization (`LemmaProcessor`).

// DD:DQ-141 — Implements LemmaProcessor with std LRU cache, empty-word preservation, and conditional LemmaProcessorFactory requires.
// DD:DQ-87 — Evaluates conditional pretagged and use_pos requirements prior to model loading.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use stanza_resf_doc::Document;
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::CheckpointLoadOptions;
use stanza_resf_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{
    backward_charlm_path, bert_model_dir_from_config, forward_charlm_path,
    foundation_cache_from_context, get_or_load_contextual_embedder, pretrain_path,
    primary_model_path, resolve_compute_device,
};
use crate::lemma::model::{DEFAULT_STORE_RESULTS_SIZE, LemmaModel};

#[derive(Debug, Default)]
struct LruLemmaCache {
    capacity: usize,
    entries: BTreeMap<(String, String), String>,
    order: VecDeque<(String, String)>,
}

impl LruLemmaCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: BTreeMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, word: &str, pos: &str) -> Option<String> {
        if self.capacity == 0 {
            return None;
        }
        let key = (word.to_string(), pos.to_string());
        let val = self.entries.get(&key)?.clone();
        if let Some(pos_idx) = self.order.iter().position(|k| k == &key) {
            self.order.remove(pos_idx);
        }
        self.order.push_back(key);
        Some(val)
    }

    fn insert(&mut self, word: String, pos: String, lemma: String) {
        if self.capacity == 0 {
            return;
        }
        let key = (word, pos);
        if let Some(pos_idx) = self.order.iter().position(|k| k == &key) {
            self.order.remove(pos_idx);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, lemma);
        while self.entries.len() > self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
    }
}

/// Ensemble lemmatizer processor (`name = "lemma"`).
#[derive(Debug)]
pub struct LemmaProcessor {
    model: Arc<LemmaModel>,
    store_results: bool,
    cache: Mutex<LruLemmaCache>,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl LemmaProcessor {
    /// Constructs a [`LemmaProcessor`] around an already-loaded [`LemmaModel`].
    pub fn new(model: Arc<LemmaModel>) -> Self {
        let cfg = model.config();
        let mut requires = vec![Requirement::from(ProcessorName::Tokenize)];
        if cfg.use_pos {
            requires.push(Requirement::from(ProcessorName::Pos));
        }
        let store_results = cfg.store_results;
        let capacity = cfg.store_results_size;
        Self {
            model,
            store_results,
            cache: Mutex::new(LruLemmaCache::new(capacity)),
            requires,
            provides: vec![Requirement::from(ProcessorName::Lemma)],
        }
    }

    /// Overrides the declared prerequisites (used by [`LemmaProcessorFactory`] for `pretagged`).
    pub fn with_requires(mut self, requires: Vec<Requirement>) -> Self {
        self.requires = requires;
        self
    }

    /// Configures the internal `(word, pos) -> lemma` LRU cache.
    pub fn with_store_results(mut self, enabled: bool, max_size: usize) -> Self {
        self.store_results = enabled;
        self.cache = Mutex::new(LruLemmaCache::new(if enabled { max_size } else { 0 }));
        self
    }

    /// Returns a shared reference to the underlying [`LemmaModel`].
    pub const fn model(&self) -> &Arc<LemmaModel> {
        &self.model
    }

    fn annotate_documents(&self, docs: &mut [Document]) -> Result<()> {
        let mut word_pos_list: Vec<(String, String)> = Vec::new();
        let mut sentence_words: Vec<Vec<String>> = Vec::new();
        let mut sentence_tags: Vec<Vec<String>> = Vec::new();
        for doc in docs.iter() {
            for sent in doc.sentences() {
                let mut sw = Vec::new();
                let mut st = Vec::new();
                for word in sent.words() {
                    let upos = word.upos().unwrap_or("_").to_string();
                    word_pos_list.push((word.text().to_string(), upos.clone()));
                    sw.push(word.text().to_string());
                    st.push(upos);
                }
                if !sw.is_empty() {
                    sentence_words.push(sw);
                    sentence_tags.push(st);
                }
            }
        }
        if word_pos_list.is_empty() {
            return Ok(());
        }

        let mut preds = if self.model.config().dict_only {
            let refs: Vec<(&str, &str)> = word_pos_list
                .iter()
                .map(|(w, p)| (w.as_str(), p.as_str()))
                .collect();
            self.model.predict_dict(&refs)
        } else if self.model.config().ensemble_dict {
            let mut resolved: Vec<Option<String>> = vec![None; word_pos_list.len()];
            let mut to_predict: Vec<(usize, &str, &str)> = Vec::new();

            {
                let mut cache_guard = self.cache.lock().map_err(|_| {
                    StanzaError::processor(self.name(), "lemma result LRU cache lock poisoned")
                })?;
                for (idx, (word, pos)) in word_pos_list.iter().enumerate() {
                    if let Some(hit) = self.model.lookup_dict(word, pos) {
                        resolved[idx] = Some(hit.to_string());
                    } else if self.store_results
                        && !self.model.is_contextual_target(word, pos)
                        && let Some(cached) = cache_guard.get(word, pos)
                    {
                        resolved[idx] = Some(cached);
                    } else {
                        to_predict.push((idx, word.as_str(), pos.as_str()));
                    }
                }
            }

            if !to_predict.is_empty() {
                let pairs: Vec<(&str, &str)> = to_predict.iter().map(|&(_, w, p)| (w, p)).collect();
                let neural_preds = self.model.predict_neural(&pairs)?;
                if self.store_results {
                    let mut cache_guard = self.cache.lock().map_err(|_| {
                        StanzaError::processor(self.name(), "lemma result LRU cache lock poisoned")
                    })?;
                    for ((_, w, p), lem) in to_predict.iter().zip(neural_preds.iter()) {
                        // DD:DQ-151 — Excludes contextual targets from static LRU cache (drop_contextual).
                        if !self.model.is_contextual_target(w, p) {
                            cache_guard.insert((*w).to_string(), (*p).to_string(), lem.clone());
                        }
                    }
                }
                for ((idx, _, _), lem) in to_predict.into_iter().zip(neural_preds) {
                    resolved[idx] = Some(lem);
                }
            }

            resolved
                .into_iter()
                .enumerate()
                .map(|(i, slot)| slot.unwrap_or_else(|| word_pos_list[i].0.clone()))
                .collect()
        } else {
            let refs: Vec<(&str, &str)> = word_pos_list
                .iter()
                .map(|(w, p)| (w.as_str(), p.as_str()))
                .collect();
            self.model.predict_neural(&refs)?
        };

        if !self.model.config().dict_only && self.model.has_contextual_lemmatizers() {
            self.model
                .update_contextual_preds(&sentence_words, &sentence_tags, &mut preds)?;
        }

        // Write normalized lemmas only to ordinary words (Sentence::empty_words untouched).
        let mut cursor = 0usize;
        for doc in docs.iter_mut() {
            for sent in doc.sentences_mut().iter_mut() {
                for word in sent.words_mut() {
                    let raw = preds.get(cursor).map(String::as_str).unwrap_or(word.text());
                    let normalized = if raw.is_empty() {
                        "_".to_string()
                    } else {
                        raw.to_string()
                    };
                    word.set_lemma(Some(normalized));
                    cursor += 1;
                }
            }
        }
        Ok(())
    }
}

impl Processor for LemmaProcessor {
    fn name(&self) -> &str {
        ProcessorName::Lemma.as_str()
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

/// Factory for [`LemmaProcessor`] (`name = "lemma"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct LemmaProcessorFactory;

impl ProcessorFactory for LemmaProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Lemma.as_str()
    }

    fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        if config.get_bool("pretagged")?.unwrap_or(false) {
            return Ok(Vec::new());
        }
        let use_pos = match config.get_bool("use_pos")? {
            Some(v) => v,
            None => config.get_bool("pos")?.unwrap_or(true),
        };
        if use_pos {
            Ok(vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
            ])
        } else {
            Ok(vec![Requirement::from(ProcessorName::Tokenize)])
        }
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Lemma)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let model_path = primary_model_path(config)?;
        let device = resolve_compute_device(ctx.device())?;
        let cache = foundation_cache_from_context(ctx)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());
        let pretrain = match pretrain_path(config)? {
            Some(path) => Some(cache.load_pretrain(&path, &load_opts)?),
            None => None,
        };
        let fwd_charlm = match forward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };
        let bwd_charlm = match backward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };
        let bert_embedder = match bert_model_dir_from_config(config)? {
            Some(dir) => Some(get_or_load_contextual_embedder(
                &cache,
                &dir,
                None,
                None,
                Some(2),
                &device,
            )?),
            None => None,
        };
        let model = Arc::new(LemmaModel::load_with_aux(
            &model_path,
            device,
            &load_opts,
            pretrain,
            fwd_charlm,
            bwd_charlm,
            bert_embedder,
        )?);
        let requires = self.requires(config)?;

        let store_results = config
            .get_bool("store_results")?
            .unwrap_or(model.config().store_results);
        let store_results_size = config.get_usize("store_results_size")?.unwrap_or(
            model
                .config()
                .store_results_size
                .max(DEFAULT_STORE_RESULTS_SIZE)
                .min(model.config().store_results_size),
        );

        let processor = LemmaProcessor::new(model)
            .with_requires(requires)
            .with_store_results(store_results, store_results_size);
        Ok(Box::new(processor))
    }
}
