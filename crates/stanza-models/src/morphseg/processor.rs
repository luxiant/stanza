//! Layer-4 [`Processor`] and [`ProcessorFactory`] for morphological segmentation
//! (`MorphSegProcessor`).

// DD:DQ-155 — Implements MorphSegProcessor and MorphSegProcessorFactory (name="morphseg", requires=[tokenize], provides=[morphseg]) preserving empty_words.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::path::PathBuf;
use std::sync::Arc;

use stanza_resf_doc::Document;
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::CheckpointLoadOptions;
use stanza_resf_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::resolve_compute_device;
use crate::morphseg::model::{DEFAULT_MORPHSEG_DELIMITER, MorphSegModel};

/// Neural morphological segmentation processor (`name = "morphseg"`).
///
/// Writes predicted morpheme lists to [`stanza_resf_doc::Word::set_morphemes`] on regular words
/// (`Sentence::words_mut()`) while leaving `Sentence::empty_words` untouched.
#[derive(Debug)]
pub struct MorphSegProcessor {
    model: Arc<MorphSegModel>,
    delimiter: String,
    batch_size: usize,
    lowercase: bool,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl MorphSegProcessor {
    /// Constructs a [`MorphSegProcessor`] around an already-loaded [`MorphSegModel`].
    pub fn new(model: Arc<MorphSegModel>) -> Self {
        let delimiter = model.config().delimiter.clone();
        let batch_size = model.config().batch_size.max(1);
        let lowercase = model.config().lowercase;
        Self {
            model,
            delimiter,
            batch_size,
            lowercase,
            requires: vec![Requirement::from(ProcessorName::Tokenize)],
            provides: vec![Requirement::from(ProcessorName::MorphSeg)],
        }
    }

    /// Overrides the morpheme delimiter string (default `" @@"`).
    pub fn with_delimiter(mut self, delimiter: impl Into<String>) -> Self {
        self.delimiter = delimiter.into();
        self
    }

    /// Overrides the word batch size used during inference.
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = if batch_size == 0 { 1 } else { batch_size };
        self
    }

    /// Overrides whether surface words are lowercased prior to segmentation.
    pub const fn with_lowercase(mut self, lowercase: bool) -> Self {
        self.lowercase = lowercase;
        self
    }

    /// Returns the configured morpheme delimiter string.
    pub fn delimiter(&self) -> &str {
        &self.delimiter
    }

    /// Returns a shared reference to the underlying [`MorphSegModel`].
    pub const fn model(&self) -> &Arc<MorphSegModel> {
        &self.model
    }

    fn annotate_documents(&self, docs: &mut [Document]) -> Result<()> {
        let mut flat_words: Vec<String> = Vec::new();

        for doc in docs.iter() {
            for sent in doc.sentences() {
                for word in sent.words() {
                    flat_words.push(word.text().to_string());
                }
            }
        }

        if flat_words.is_empty() {
            return Ok(());
        }

        let word_refs: Vec<&str> = flat_words.iter().map(String::as_str).collect();
        let segmented =
            self.model
                .segment_words_with_options(&word_refs, self.batch_size, self.lowercase)?;
        let mut seg_iter = segmented.into_iter();

        for doc in docs.iter_mut() {
            for sent in doc.sentences_mut() {
                for word in sent.words_mut() {
                    if let Some(morphemes) = seg_iter.next() {
                        word.set_morphemes(Some(morphemes));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Processor for MorphSegProcessor {
    fn name(&self) -> &str {
        ProcessorName::MorphSeg.as_str()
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

/// Factory constructing [`MorphSegProcessor`] instances (`name = "morphseg"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct MorphSegProcessorFactory;

impl ProcessorFactory for MorphSegProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::MorphSeg.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::MorphSeg)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        context: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let device = resolve_compute_device(context.device())?;
        let model_path = resolve_morphseg_model_path(config)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());
        let model = MorphSegModel::load(&model_path, device, &load_opts)?;

        let delimiter = config
            .get_str("delimiter")?
            .or(config.get_str("morphseg_delimiter")?)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if model.config().delimiter.is_empty() {
                    DEFAULT_MORPHSEG_DELIMITER.to_string()
                } else {
                    model.config().delimiter.clone()
                }
            });
        let batch_size = config
            .get_usize("batch_size")?
            .or(config.get_usize("morphseg_batch_size")?)
            .unwrap_or_else(|| model.config().batch_size.max(1));
        let lowercase = config
            .get_bool("lowercase")?
            .or(config.get_bool("morphseg_lowercase")?)
            .unwrap_or(model.config().lowercase);

        let proc = MorphSegProcessor::new(Arc::new(model))
            .with_delimiter(delimiter)
            .with_batch_size(batch_size)
            .with_lowercase(lowercase);
        Ok(Box::new(proc))
    }
}

fn resolve_morphseg_model_path(config: &ProcessorConfig) -> Result<PathBuf> {
    if let Some(path) = config.get_path("morphseg_model_path")? {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = config.get_path("model_path")? {
        return Ok(path.to_path_buf());
    }
    if let Some(first) = config.model_paths().first() {
        return Ok(first.clone());
    }
    Err(StanzaError::model(
        "morphseg",
        "missing primary morphseg model path in processor configuration",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::vocab::{CharVocab, MultiVocab, VocabEntry};
    use stanza_resf_doc::{Sentence, Token, Word, WordId};
    use stanza_resf_nn::{ComputeDevice, DeterministicRng};
    use stanza_resf_pipeline::{ConfigValue, DeviceSpec};

    use crate::morphseg::model::{MorphSegConfig, build_default_bmes_vocab};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn morphseg_processor_and_factory_are_send_sync() {
        assert_send_sync::<MorphSegProcessor>();
        assert_send_sync::<MorphSegProcessorFactory>();
    }

    #[test]
    fn morphseg_processor_updates_regular_words_and_preserves_empty_words() {
        let char_vocab = CharVocab::build_from_texts(["unbelievable", "cats"], "en", 0, false);
        let tag_vocab = build_default_bmes_vocab();
        let mut mv = MultiVocab::new();
        mv.insert("char", VocabEntry::Char(char_vocab));
        mv.insert("tag", VocabEntry::Base(tag_vocab));

        let mut cfg = MorphSegConfig::new("en");
        cfg.char_emb_dim = 8;
        cfg.hidden_dim = 8;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        let mut rng = DeterministicRng::from_u64(99);
        let model = MorphSegModel::new(cfg, mv, ComputeDevice::cpu(), &mut rng).unwrap();

        let dir =
            std::env::temp_dir().join(format!("stanza_morphseg_proc_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        model.save(&dir).unwrap();

        let factory = MorphSegProcessorFactory;
        assert_eq!(factory.name(), "morphseg");
        assert_eq!(factory.variant(), None);
        let proc_cfg = ProcessorConfig::new("morphseg")
            .with_option("morphseg_model_path", ConfigValue::Path(dir.clone()))
            .with_option("delimiter", ConfigValue::String(" + ".to_string()));
        assert_eq!(
            factory.requires(&proc_cfg).unwrap(),
            vec![Requirement::from(ProcessorName::Tokenize)]
        );
        assert_eq!(
            factory.provides(&proc_cfg).unwrap(),
            vec![Requirement::from(ProcessorName::MorphSeg)]
        );

        let ctx = ProcessorContext::new("en").with_device(DeviceSpec::Cpu);
        let proc = factory.build(&proc_cfg, &ctx).unwrap();

        let mut sent = Sentence::new(vec![
            Token::from_word(Word::new(WordId::single(1).unwrap(), "Unbelievable")).unwrap(),
            Token::from_word(Word::new(WordId::single(2).unwrap(), ",")).unwrap(),
        ]);
        let empty = Word::new(WordId::empty(1, 1).unwrap(), "elided");
        sent.empty_words_mut().push(empty);
        let mut doc = Document::with_text(vec![sent], "Unbelievable,");

        proc.process(&mut doc).unwrap();
        let s = &doc.sentences()[0];
        let words: Vec<&Word> = s.words().collect();
        let m0 = words[0]
            .morphemes()
            .expect("regular word must have morphemes");
        assert!(!m0.is_empty());
        assert_eq!(m0.concat(), "unbelievable");
        assert_eq!(words[1].morphemes(), Some(&[",".to_string()][..]));
        // Empty words must remain completely untouched.
        assert_eq!(s.empty_words().len(), 1);
        assert_eq!(s.empty_words()[0].morphemes(), None);
        assert_eq!(s.empty_words()[0].id(), WordId::empty(1, 1).unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
