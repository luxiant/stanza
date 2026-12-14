//! Layer-4 [`Processor`] and [`ProcessorFactory`] for language identification
//! (`LangIdProcessor`).

// DD:DQ-154 — Implements LangIdProcessor and LangIdProcessorFactory (name="langid", requires=[], provides=[langid]) wired into MultilingualPipeline.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::sync::Arc;

use stanza_resf_doc::Document;
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::CheckpointLoadOptions;
use stanza_resf_pipeline::{
    ConfigValue, Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{primary_model_path, resolve_compute_device};
use crate::langid::model::{DEFAULT_LANGID_MAX_SEQ_LENGTH, LangIdModel, normalize_langid_code};

/// Neural language identification processor (`name = "langid"`).
#[derive(Debug)]
pub struct LangIdProcessor {
    model: Arc<LangIdModel>,
    clean_text: bool,
    batch_size: usize,
    max_seq_length: Option<usize>,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl LangIdProcessor {
    /// Constructs a [`LangIdProcessor`] around an already-loaded [`LangIdModel`].
    pub fn new(model: Arc<LangIdModel>) -> Self {
        let clean_text = model.config().clean_text;
        let batch_size = model.config().batch_size.max(1);
        let max_seq_length = model.config().max_seq_length;
        Self {
            model,
            clean_text,
            batch_size,
            max_seq_length,
            requires: Vec::new(),
            provides: vec![Requirement::from(ProcessorName::LangId)],
        }
    }

    /// Configures whether [`crate::langid::clean_text`] is applied prior to prediction.
    pub const fn with_clean_text(mut self, enabled: bool) -> Self {
        self.clean_text = enabled;
        self
    }

    /// Overrides the document batch size used during inference.
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = if batch_size == 0 { 1 } else { batch_size };
        self
    }

    /// Overrides the optional maximum character sequence length.
    pub const fn with_max_seq_length(mut self, max_seq_length: Option<usize>) -> Self {
        self.max_seq_length = max_seq_length;
        self
    }

    /// Returns a shared reference to the underlying [`LangIdModel`].
    pub const fn model(&self) -> &Arc<LangIdModel> {
        &self.model
    }

    fn annotate_documents(&self, docs: &mut [Document]) -> Result<()> {
        if docs.is_empty() {
            return Ok(());
        }
        let texts: Vec<&str> = docs.iter().map(|d| d.text().unwrap_or("")).collect();
        let predictions = self.model.predict_languages_with_options(
            &texts,
            self.clean_text,
            self.batch_size,
            self.max_seq_length,
        )?;
        for (doc, raw_lang) in docs.iter_mut().zip(predictions) {
            let canonical = normalize_langid_code(&raw_lang)?;
            doc.set_lang(Some(canonical));
        }
        Ok(())
    }
}

impl Processor for LangIdProcessor {
    fn name(&self) -> &str {
        ProcessorName::LangId.as_str()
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

/// Factory constructing [`LangIdProcessor`] instances (`name = "langid"`, `variant = None`).
#[derive(Debug, Default, Clone, Copy)]
pub struct LangIdProcessorFactory;

impl ProcessorFactory for LangIdProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::LangId.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(Vec::new())
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::LangId)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        context: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let device = resolve_compute_device(context.device())?;
        let model_path = primary_model_path(config)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());

        let lang_subset = read_lang_subset_option(config)?;
        let model = LangIdModel::load_with_subset(&model_path, device, &load_opts, lang_subset)?;

        let clean_text = read_bool_alias(config, "clean_text", "langid_clean_text")?
            .unwrap_or(model.config().clean_text);
        let batch_size = read_usize_alias(config, "batch_size", "langid_batch_size")?
            .unwrap_or_else(|| model.config().batch_size.max(1));
        let max_seq_length = read_max_seq_length_alias(config, model.config().max_seq_length)?;

        let proc = LangIdProcessor::new(Arc::new(model))
            .with_clean_text(clean_text)
            .with_batch_size(batch_size)
            .with_max_seq_length(max_seq_length);
        Ok(Box::new(proc))
    }
}

fn read_lang_subset_option(config: &ProcessorConfig) -> Result<Option<Vec<String>>> {
    for key in ["lang_subset", "langid_lang_subset"] {
        if let Some(raw) = config.get_raw(key) {
            return match raw {
                ConfigValue::List(_) => config.get_string_list(key),
                ConfigValue::String(s) => {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        Ok(Some(Vec::new()))
                    } else {
                        Ok(Some(
                            trimmed
                                .split(',')
                                .map(str::trim)
                                .filter(|part| !part.is_empty())
                                .map(ToOwned::to_owned)
                                .collect(),
                        ))
                    }
                }
                _ => Err(StanzaError::model(
                    "langid",
                    format!(
                        "option '{key}' must be a list of language codes or a comma-separated string"
                    ),
                )),
            };
        }
    }
    Ok(None)
}

fn read_bool_alias(
    config: &ProcessorConfig,
    primary: &str,
    prefixed: &str,
) -> Result<Option<bool>> {
    if let Some(v) = config.get_bool(primary)? {
        return Ok(Some(v));
    }
    config.get_bool(prefixed)
}

fn read_usize_alias(
    config: &ProcessorConfig,
    primary: &str,
    prefixed: &str,
) -> Result<Option<usize>> {
    if let Some(v) = config.get_usize(primary)? {
        return Ok(Some(v));
    }
    config.get_usize(prefixed)
}

fn read_max_seq_length_alias(
    config: &ProcessorConfig,
    model_default: Option<usize>,
) -> Result<Option<usize>> {
    for key in ["max_seq_length", "langid_max_seq_length"] {
        if config.get_raw(key).is_some() {
            let parsed = config
                .get_usize(key)?
                .unwrap_or(DEFAULT_LANGID_MAX_SEQ_LENGTH);
            return Ok(if parsed == 0 { None } else { Some(parsed) });
        }
    }
    Ok(model_default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_nn::{ComputeDevice, DeterministicRng};
    use stanza_resf_pipeline::DeviceSpec;
    use std::collections::BTreeMap;

    use crate::langid::model::{LANGID_PAD_TOKEN, LANGID_UNK_TOKEN, LangIdConfig};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn langid_processor_and_factory_are_send_sync() {
        assert_send_sync::<LangIdProcessor>();
        assert_send_sync::<LangIdProcessorFactory>();
    }

    #[test]
    fn langid_factory_metadata_and_option_aliases() {
        let factory = LangIdProcessorFactory;
        assert_eq!(factory.name(), "langid");
        assert_eq!(factory.variant(), None);
        let empty_cfg = ProcessorConfig::new("langid");
        assert!(factory.requires(&empty_cfg).unwrap().is_empty());
        assert_eq!(
            factory.provides(&empty_cfg).unwrap(),
            vec![Requirement::from(ProcessorName::LangId)]
        );

        let mut char_to_idx = BTreeMap::new();
        char_to_idx.insert(LANGID_PAD_TOKEN.to_string(), 0);
        char_to_idx.insert(LANGID_UNK_TOKEN.to_string(), 1);
        for (i, ch) in "abcdefghijklmnopqrstuvwxyz ".chars().enumerate() {
            char_to_idx.insert(ch.to_string(), i + 2);
        }
        let mut tag_to_idx = BTreeMap::new();
        tag_to_idx.insert("en".to_string(), 0);
        tag_to_idx.insert("zh".to_string(), 1);

        let mut cfg = LangIdConfig::new();
        cfg.num_layers = 1;
        cfg.embedding_dim = 8;
        cfg.hidden_dim = 8;
        let mut rng = DeterministicRng::from_u64(77);
        let model =
            LangIdModel::new(cfg, char_to_idx, tag_to_idx, ComputeDevice::cpu(), &mut rng).unwrap();

        let dir =
            std::env::temp_dir().join(format!("stanza_langid_proc_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        model.save(&dir).unwrap();

        let proc_cfg = ProcessorConfig::new("langid")
            .with_option("model_path", ConfigValue::Path(dir.clone()))
            .with_option(
                "langid_lang_subset",
                ConfigValue::List(vec![ConfigValue::String("zh".to_string())]),
            )
            .with_option("langid_clean_text", ConfigValue::Bool(true))
            .with_option("langid_batch_size", ConfigValue::Int(8))
            .with_option("langid_max_seq_length", ConfigValue::Int(64));

        let ctx = ProcessorContext::new("multilingual").with_device(DeviceSpec::Cpu);
        let proc = factory.build(&proc_cfg, &ctx).unwrap();
        let mut docs = vec![
            Document::with_text(Vec::new(), "hello!"),
            Document::with_text(Vec::new(), ""),
        ];
        proc.bulk_process(&mut docs).unwrap();
        // "zh" canonicalizes to "zh-hans".
        assert_eq!(docs[0].lang(), Some("zh-hans"));
        assert_eq!(docs[1].lang(), Some("zh-hans"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
