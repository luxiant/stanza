//! Offline end-to-end integration tests exercising the complete layer-4
//! `stanza_resf::Pipeline` and `stanza_resf::MultilingualPipeline` facade surface.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stanza_resf::resources::{ResourceTransport, TransferRequest, TransferResponse, md5_bytes};
use stanza_resf::{
    ConllReadOptions, DEFAULT_MULTILINGUAL_CACHE_SIZE, DEFAULT_STREAM_BATCH_SIZE, Document,
    DownloadMethod, LanguageDetector, MultilingualPipeline, MultilingualPipelineOptions, Pipeline,
    PipelineInput, PipelineOptions, PipelineStream, Processor, ProcessorConfig, ProcessorContext,
    ProcessorFactory, ProcessorName, ProcessorRegistry, ProcessorSpec, Requirement, ResourceConfig,
    Result, Sentence, StanzaError, Token, Word, WordId,
};

struct MockMwtProcessor {
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl Processor for MockMwtProcessor {
    fn name(&self) -> &str {
        "mwt"
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        for sentence in doc.sentences_mut() {
            for word in sentence.words_mut() {
                word.misc_set("MwtApplied", "Yes");
            }
        }
        Ok(())
    }
}

struct MockMwtFactory;

impl ProcessorFactory for MockMwtFactory {
    fn name(&self) -> &str {
        "mwt"
    }

    fn requires_model_download(&self) -> bool {
        false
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
        _ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        Ok(Box::new(MockMwtProcessor {
            requires: self.requires(config)?,
            provides: self.provides(config)?,
        }))
    }
}

struct TagPosProcessor {
    lang: String,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
    fail_token: Option<String>,
}

impl Processor for TagPosProcessor {
    fn name(&self) -> &str {
        "pos"
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        for sentence in doc.sentences_mut() {
            for word in sentence.words_mut() {
                if let Some(fail) = &self.fail_token
                    && word.text() == fail
                {
                    return Err(StanzaError::processor("pos", "injected facade error"));
                }
                word.set_upos(Some(format!("POS_{}", self.lang.to_uppercase())));
            }
        }
        Ok(())
    }
}

struct TagPosFactory {
    needs_download: bool,
    fail_token: Option<&'static str>,
}

impl ProcessorFactory for TagPosFactory {
    fn name(&self) -> &str {
        "pos"
    }

    fn requires_model_download(&self) -> bool {
        self.needs_download
    }

    fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        if config.get_bool("pretagged")?.unwrap_or(false) {
            return Ok(Vec::new());
        }
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Pos)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let _ = ctx.get_or_try_init_extension(|| Ok("shared-facade-ext".to_string()))?;
        Ok(Box::new(TagPosProcessor {
            lang: ctx.lang().to_string(),
            requires: self.requires(config)?,
            provides: self.provides(config)?,
            fail_token: self.fail_token.map(ToOwned::to_owned),
        }))
    }
}

struct MockTransport {
    files: BTreeMap<String, Vec<u8>>,
    calls: AtomicUsize,
}

impl MockTransport {
    fn new(files: BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            files,
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl ResourceTransport for MockTransport {
    fn fetch_to_writer(
        &self,
        request: &TransferRequest,
        writer: &mut dyn Write,
    ) -> Result<TransferResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let Some(bytes) = self.files.get(request.url()) else {
            return Err(StanzaError::network(
                Some(404),
                format!("not found: {}", request.url()),
            ));
        };
        writer
            .write_all(bytes)
            .map_err(|e| StanzaError::io("mock write", None, e))?;
        Ok(TransferResponse::new(
            request.url(),
            200,
            bytes.len() as u64,
            Some(bytes.len() as u64),
        ))
    }
}

struct PrefixLangDetector;

impl LanguageDetector for PrefixLangDetector {
    fn detect(&self, docs: &mut [Document]) -> Result<()> {
        for doc in docs {
            if let Some(text) = doc.text().map(ToOwned::to_owned)
                && let Some((prefix, _)) = text.split_once('|')
            {
                if prefix == "UNSET" {
                    doc.set_lang(None);
                } else {
                    doc.set_lang(Some(prefix.to_string()));
                }
            }
        }
        Ok(())
    }
}

fn temp_dir(name: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "stanza_pipeline_facade_{name}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn scenario_1_offline_pipeline_input_polymorphism_partial_mwt_and_conllu() {
    assert_eq!(DEFAULT_STREAM_BATCH_SIZE, 50);
    assert_eq!(DEFAULT_MULTILINGUAL_CACHE_SIZE, 10);

    let mut reg = ProcessorRegistry::with_builtins();
    reg.register(MockMwtFactory).unwrap();

    let mut overrides = BTreeMap::new();
    overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
    overrides.insert("mwt".to_string(), vec!["default".to_string()]);
    overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

    let pipeline = Pipeline::with_options(
        PipelineOptions::new("en")
            .with_use_resources(false)
            .with_processors(ProcessorSpec::from_multi_overrides(overrides))
            .with_registry(reg),
    )
    .unwrap();

    // 1. &str input
    let doc_str = pipeline.process("Hello world").unwrap();
    assert_eq!(doc_str.num_words(), 2);
    assert_eq!(doc_str.iter_words().next().unwrap().lemma(), Some("Hello"));

    // 2. Existing Document input
    let prebuilt_word = Word::new(WordId::single(1).unwrap(), "Prebuilt");
    let prebuilt_doc = Document::new(vec![Sentence::new(vec![
        Token::from_word(prebuilt_word).unwrap(),
    ])]);
    let doc_existing = pipeline.process(PipelineInput::from(prebuilt_doc)).unwrap();
    assert_eq!(
        doc_existing.iter_words().next().unwrap().lemma(),
        Some("Prebuilt")
    );

    // 3. Pretokenized Vec<Vec<String>> input
    let doc_pre = pipeline
        .process(vec![vec!["Rust".to_string(), "Stanza".to_string()]])
        .unwrap();
    assert_eq!(doc_pre.sentences().len(), 1);
    assert_eq!(doc_pre.num_words(), 2);

    // 4. process_with_processors: "tokenize" auto-includes "mwt", skips "lemma"; unloaded -> E301
    let partial = pipeline
        .process_with_processors("du pain", &["tokenize"])
        .unwrap();
    let w = partial.iter_words().next().unwrap();
    assert_eq!(w.misc_get("MwtApplied"), Some("Yes"));
    assert_eq!(w.lemma(), None);

    let unloaded = pipeline
        .process_with_processors("du pain", &["ner"])
        .unwrap_err();
    assert_eq!(unloaded.code(), "E301");

    // 5. process_conllu: skips tokenize/mwt, preserves empty nodes by default, E102 on corrupt input
    let conllu = concat!(
        "# sent_id = s1\n",
        "1\tCats\t_\tNOUN\t_\t_\t0\troot\t_\t_\n",
        "1.1\tsleep\t_\tVERB\t_\t_\t_\t_\t_\t_\n\n"
    );
    let annotated = pipeline.process_conllu(conllu, None).unwrap();
    assert_eq!(annotated.sentences()[0].empty_words().len(), 1);
    let w0 = annotated.iter_words().next().unwrap();
    assert_eq!(w0.lemma(), Some("Cats"));
    assert_eq!(w0.misc_get("MwtApplied"), None);

    let without_empty = pipeline
        .process_conllu_with_options(
            conllu,
            &ConllReadOptions::new().with_ignore_gapping(true),
            None,
        )
        .unwrap();
    assert!(without_empty.sentences()[0].empty_words().is_empty());

    let bad_conllu = pipeline.process_conllu("1\tbad_row\n\n", None).unwrap_err();
    assert_eq!(bad_conllu.code(), "E102");
}

#[test]
fn scenario_2_mock_transport_download_methods_non_download_variants_and_shared_context() {
    let dir = temp_dir("scenario2");
    let pos_bytes = b"facade-pos-weights".to_vec();
    let pos_md5 = md5_bytes(&pos_bytes);

    let manifest = format!(
        r#"{{
            "url": "https://cdn.example/{{lang}}/{{filename}}",
            "en": {{
                "lang_name": "English",
                "packages": {{
                    "default": {{
                        "tokenize": "ewt",
                        "pos": "ewt",
                        "lemma": "identity"
                    }}
                }},
                "tokenize": {{
                    "ewt": {{ "md5": "0123456789abcdef0123456789abcdef" }}
                }},
                "pos": {{
                    "ewt": {{ "md5": "{pos_md5}" }}
                }}
            }}
        }}"#
    );

    let mut files = BTreeMap::new();
    files.insert(
        "https://res.example/resources_1.15.0.json".to_string(),
        manifest.into_bytes(),
    );
    files.insert("https://cdn.example/en/pos/ewt.pt".to_string(), pos_bytes);
    let transport = MockTransport::new(files);

    let mut reg = ProcessorRegistry::with_builtins();
    reg.register(TagPosFactory {
        needs_download: true,
        fail_token: None,
    })
    .unwrap();

    let res_cfg = ResourceConfig::new(&dir).with_resources_url("https://res.example");
    let shared_ctx = ProcessorContext::new("shared");

    // 1. DownloadMethod::None fails with E201 when cache is empty (0 transport calls).
    let offline_err = Pipeline::with_options_and_transport(
        PipelineOptions::new("en")
            .with_resource_config(res_cfg.clone())
            .with_download_method(DownloadMethod::None)
            .with_tokenize_pretokenized(true)
            .with_registry(reg.clone()),
        &transport,
    )
    .unwrap_err();
    assert_eq!(offline_err.code(), "E201");
    assert_eq!(transport.calls(), 0);

    // 2. DownloadMethod::DownloadResources fetches manifest + pos/ewt.pt (skips tokenize/ewt.pt).
    let pipe_dl = Pipeline::with_options_and_transport(
        PipelineOptions::new("en")
            .with_resource_config(res_cfg.clone())
            .with_download_method(DownloadMethod::DownloadResources)
            .with_tokenize_pretokenized(true)
            .with_registry(reg.clone())
            .with_shared_context(shared_ctx.clone()),
        &transport,
    )
    .unwrap();
    assert_eq!(transport.calls(), 2);
    assert_eq!(pipe_dl.processor_names(), vec!["tokenize", "pos", "lemma"]);
    assert_eq!(
        shared_ctx
            .get_extension::<String>()
            .unwrap()
            .as_deref()
            .map(String::as_str),
        Some("shared-facade-ext")
    );

    // 3. DownloadMethod::ReuseResources reuses local manifest & model with 0 extra network calls.
    let pipe_reuse = Pipeline::with_options_and_transport(
        PipelineOptions::new("en")
            .with_resource_config(res_cfg.clone())
            .with_download_method(DownloadMethod::ReuseResources)
            .with_tokenize_pretokenized(true)
            .with_registry(reg.clone())
            .with_shared_context(shared_ctx.clone()),
        &transport,
    )
    .unwrap();
    assert_eq!(transport.calls(), 2);

    // 4. DownloadMethod::None now succeeds completely offline using cached artifacts.
    let pipe_none = Pipeline::with_options_and_transport(
        PipelineOptions::new("en")
            .with_resource_config(res_cfg)
            .with_download_method(DownloadMethod::None)
            .with_tokenize_pretokenized(true)
            .with_registry(reg)
            .with_shared_context(shared_ctx),
        &transport,
    )
    .unwrap();
    assert_eq!(transport.calls(), 2);

    let doc = pipe_none.process("Hello Rust").unwrap();
    assert_eq!(doc.iter_words().next().unwrap().upos(), Some("POS_EN"));
    assert_eq!(pipe_reuse.lang(), "en");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scenario_3_bulk_process_parallel_and_streaming() {
    let mut overrides = BTreeMap::new();
    overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
    overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

    let pipeline = Pipeline::with_options(
        PipelineOptions::new("en")
            .with_use_resources(false)
            .with_processors(ProcessorSpec::from_multi_overrides(overrides)),
    )
    .unwrap();

    let inputs: Vec<String> = (0..10)
        .map(|i| format!("s{i}a token\ns{i}b token"))
        .collect();

    let bulk = pipeline.bulk_process(inputs.clone()).unwrap();
    let many = pipeline.process_many(inputs.clone()).unwrap();
    let parallel = pipeline.bulk_process_parallel(inputs.clone(), 4).unwrap();

    assert_eq!(bulk.len(), 10);
    assert_eq!(many.len(), 10);
    assert_eq!(parallel.len(), 10);
    for i in 0..10 {
        assert_eq!(parallel[i].text(), Some(inputs[i].as_str()));
        assert_eq!(parallel[i].to_dict(), bulk[i].to_dict());
        assert_eq!(many[i].to_dict(), bulk[i].to_dict());
    }

    assert_eq!(
        pipeline.bulk_process_parallel(["a"], 0).unwrap_err().code(),
        "E005"
    );
    assert_eq!(pipeline.stream(["a"], 0).unwrap_err().code(), "E005");

    let streamed: Vec<Document> = pipeline
        .stream(inputs.into_iter().take(4), 2)
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let indices: Vec<Option<usize>> = streamed
        .iter()
        .flat_map(|d| d.sentences().iter().map(Sentence::index))
        .collect();
    assert_eq!(
        indices,
        vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(7)
        ]
    );
}

#[test]
fn scenario_4_multilingual_routing_lru_cache_restrict_and_shared_context() {
    let dir = temp_dir("scenario4");
    let pos_bytes = b"multilingual-pos".to_vec();
    let pos_md5 = md5_bytes(&pos_bytes);

    let manifest = format!(
        r#"{{
            "url": "https://cdn.example/{{lang}}/{{filename}}",
            "en": {{
                "lang_name": "English",
                "packages": {{ "default": {{ "tokenize": "ewt", "pos": "ewt", "lemma": "identity" }} }},
                "tokenize": {{ "ewt": {{ "md5": "{pos_md5}" }} }},
                "pos": {{ "ewt": {{ "md5": "{pos_md5}" }} }}
            }},
            "fr": {{
                "lang_name": "French",
                "packages": {{ "default": {{ "tokenize": "gsd", "pos": "gsd", "lemma": "identity" }} }},
                "tokenize": {{ "gsd": {{ "md5": "{pos_md5}" }} }},
                "pos": {{ "gsd": {{ "md5": "{pos_md5}" }} }}
            }},
            "es": {{
                "lang_name": "Spanish",
                "packages": {{ "default": {{ "tokenize": "ancora", "pos": "ancora", "lemma": "identity" }} }},
                "tokenize": {{ "ancora": {{ "md5": "{pos_md5}" }} }},
                "pos": {{ "ancora": {{ "md5": "{pos_md5}" }} }}
            }}
        }}"#
    );

    let mut files = BTreeMap::new();
    files.insert(
        "https://res.example/resources_1.15.0.json".to_string(),
        manifest.into_bytes(),
    );
    files.insert(
        "https://cdn.example/en/pos/ewt.pt".to_string(),
        pos_bytes.clone(),
    );
    files.insert(
        "https://cdn.example/fr/pos/gsd.pt".to_string(),
        pos_bytes.clone(),
    );
    files.insert(
        "https://cdn.example/es/pos/ancora.pt".to_string(),
        pos_bytes,
    );
    let transport = Arc::new(MockTransport::new(files));

    let mut reg = ProcessorRegistry::with_builtins();
    reg.register(TagPosFactory {
        needs_download: true,
        fail_token: None,
    })
    .unwrap();

    let res_cfg = ResourceConfig::new(&dir).with_resources_url("https://res.example");
    let shared_ctx = ProcessorContext::new("multi-shared");

    let lang_opt = |lang: &str| {
        PipelineOptions::new(lang)
            .with_tokenize_pretokenized(true)
            .with_processors(ProcessorSpec::List(vec![
                "tokenize".to_string(),
                "pos".to_string(),
                "lemma".to_string(),
            ]))
    };

    let mp = MultilingualPipeline::with_options_and_transport(
        MultilingualPipelineOptions::new()
            .with_resource_config(res_cfg)
            .with_download_method(DownloadMethod::DownloadResources)
            .with_max_cache_size(2)
            .with_restrict(true)
            .with_registry(reg)
            .with_shared_context(shared_ctx.clone())
            .with_language_detector(PrefixLangDetector)
            .with_lang_config("en", lang_opt("en"))
            .with_lang_config("fr", lang_opt("fr"))
            .with_lang_config("es", lang_opt("es")),
        transport as Arc<dyn ResourceTransport>,
    )
    .unwrap();

    // Order-preserving multilingual batch routing
    let batch = mp
        .bulk_process(["fr|bonjour monde", "EN|hello world", "fr|au revoir"])
        .unwrap();
    assert_eq!(batch.len(), 3);
    assert_eq!(batch[0].lang(), Some("fr"));
    assert_eq!(batch[0].iter_words().next().unwrap().upos(), Some("POS_FR"));
    assert_eq!(batch[1].lang(), Some("en"));
    assert_eq!(batch[1].iter_words().next().unwrap().upos(), Some("POS_EN"));
    assert_eq!(batch[2].lang(), Some("fr"));
    assert_eq!(mp.cached_languages().unwrap(), vec!["en", "fr"]);

    // Touch "en", then load "es" -> evicts LRU "fr"
    let _ = mp.get_or_load_pipeline("en").unwrap();
    assert_eq!(mp.cached_languages().unwrap(), vec!["fr", "en"]);
    let es_doc = mp.process("es|hola mundo").unwrap();
    assert_eq!(es_doc.lang(), Some("es"));
    assert_eq!(es_doc.iter_words().next().unwrap().upos(), Some("POS_ES"));
    assert_eq!(mp.cached_languages().unwrap(), vec!["en", "es"]);

    // clear_cache preserves shared extension store
    mp.clear_cache().unwrap();
    assert!(mp.cached_languages().unwrap().is_empty());
    assert_eq!(
        shared_ctx
            .get_extension::<String>()
            .unwrap()
            .as_deref()
            .map(String::as_str),
        Some("shared-facade-ext")
    );

    // Disallowed language -> E301
    assert_eq!(mp.process("de|hallo").unwrap_err().code(), "E301");
    // Unset language -> E301
    assert_eq!(mp.process("UNSET|missing").unwrap_err().code(), "E301");
    // restrict == true with empty allowed set -> E005
    assert_eq!(
        MultilingualPipeline::with_options(
            MultilingualPipelineOptions::new()
                .with_use_resources(false)
                .with_restrict(true)
                .with_language_detector(PrefixLangDetector),
        )
        .unwrap_err()
        .code(),
        "E005"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scenario_5_error_classification_e005_e102_e201_e301_e302_e303() {
    // E005: use_resources=false with ProcessorSpec::Default
    assert_eq!(
        Pipeline::with_options(PipelineOptions::new("en").with_use_resources(false))
            .unwrap_err()
            .code(),
        "E005"
    );

    // E201: DownloadMethod::None with absent manifest
    let empty_dir = temp_dir("scenario5_e201");
    assert_eq!(
        Pipeline::with_options(
            PipelineOptions::new("en")
                .with_model_dir(&empty_dir)
                .with_download_method(DownloadMethod::None),
        )
        .unwrap_err()
        .code(),
        "E201"
    );
    let _ = std::fs::remove_dir_all(&empty_dir);

    // E301: unregistered processor factory
    assert_eq!(
        Pipeline::with_options(
            PipelineOptions::new("en")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::List(vec!["depparse".to_string()])),
        )
        .unwrap_err()
        .code(),
        "E301"
    );

    // E302: missing prerequisite requirement
    let mut lemma_only = BTreeMap::new();
    lemma_only.insert("lemma".to_string(), vec!["identity".to_string()]);
    assert_eq!(
        Pipeline::with_options(
            PipelineOptions::new("en")
                .with_use_resources(false)
                .with_processors(ProcessorSpec::from_multi_overrides(lemma_only)),
        )
        .unwrap_err()
        .code(),
        "E302"
    );

    // E102 & E303: CoNLL parse error and processor runtime error
    let mut reg = ProcessorRegistry::with_builtins();
    reg.register(TagPosFactory {
        needs_download: false,
        fail_token: Some("CRASH"),
    })
    .unwrap();
    let mut overrides = BTreeMap::new();
    overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
    overrides.insert("pos".to_string(), vec!["default".to_string()]);

    let pipe = Pipeline::with_options(
        PipelineOptions::new("en")
            .with_use_resources(false)
            .with_processors(ProcessorSpec::from_multi_overrides(overrides))
            .with_registry(reg),
    )
    .unwrap();

    assert_eq!(
        pipe.process_conllu("1\tonly_two\n\n", None)
            .unwrap_err()
            .code(),
        "E102"
    );
    assert_eq!(pipe.process("hello CRASH").unwrap_err().code(), "E303");
}

// DD:DQ-263 — Verifies static Send + Sync bound for PipelineStream over a Send + Sync iterator.
#[test]
fn facade_pipeline_stream_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PipelineStream<'static, std::iter::Empty<PipelineInput>>>();
}
