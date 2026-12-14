//! Integration tests for the top-level `stanza` facade layer-4 phase-1 re-exports.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use stanza_resf::pipeline::builtin::PretokenizedTokenizer;
use stanza_resf::pipeline::config::{split_processor_options, standard_processor_names};
use stanza_resf::pipeline::requirements::{
    RequirementSet, plan_execution_order, validate_processor_chain,
};
use stanza_resf::resources::resolver::resolve_pipeline_resources;
use stanza_resf::{
    ConfigValue, DeviceSpec, Document, DownloadMethod, ExecutionPlan, PackageSpec, Processor,
    ProcessorConfig, ProcessorContext, ProcessorFactory, ProcessorName, ProcessorRegistry,
    ProcessorSpec, ProcessorSpecEntry, Requirement, ResourceCache, ResourceManifest,
    ResourceRequest, Result, StanzaError, Word,
};

struct SharedTagCounter {
    hits: AtomicUsize,
}

struct LowercasePostProcessor {
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
    fail_on: Option<String>,
}

impl Processor for LowercasePostProcessor {
    fn name(&self) -> &str {
        "custom_lower"
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        if let Some(trigger) = &self.fail_on
            && doc.text() == Some(trigger.as_str())
        {
            return Err(StanzaError::processor(
                self.name(),
                format!("rejected trigger text '{trigger}'"),
            ));
        }

        for sentence in doc.sentences_mut() {
            for word in sentence.words_mut() {
                if let Some(lemma) = word.lemma().map(str::to_lowercase) {
                    word.set_lemma(Some(lemma));
                }
            }
        }
        Ok(())
    }
}

struct LowercasePostFactory;

impl ProcessorFactory for LowercasePostFactory {
    fn name(&self) -> &str {
        "custom_lower"
    }

    fn requires_model_download(&self) -> bool {
        false
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Lemma)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::new("custom_lower")?])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let counter = ctx.get_or_try_init_extension(|| {
            Ok(SharedTagCounter {
                hits: AtomicUsize::new(0),
            })
        })?;
        counter.hits.fetch_add(1, Ordering::SeqCst);

        let fail_on = config.get_str("fail_on")?.map(ToOwned::to_owned);
        Ok(Box::new(LowercasePostProcessor {
            requires: self.requires(config)?,
            provides: self.provides(config)?,
            fail_on,
        }))
    }
}

#[test]
fn facade_e2e_builtins_planning_custom_factory_context_and_bulk_process() {
    let mut registry = ProcessorRegistry::with_builtins();
    registry.register(LowercasePostFactory).unwrap();

    let ctx = ProcessorContext::new("en")
        .with_device("cuda:0".parse::<DeviceSpec>().unwrap())
        .with_model_dir("/tmp/stanza-e2e-models");
    let cloned_ctx = ctx.clone();

    let mut known = standard_processor_names();
    known.insert("custom_lower".to_string());
    let mut flat = BTreeMap::new();
    flat.insert("tokenize_no_ssplit".to_string(), ConfigValue::from(false));
    flat.insert(
        "custom_lower_fail_on".to_string(),
        ConfigValue::from("BOOM"),
    );
    let split = split_processor_options(&flat, &known).unwrap();

    let tok_cfg = ProcessorConfig::new("tokenize")
        .with_variant("pretokenized")
        .with_options(split["tokenize"].clone());
    let lemma_cfg = ProcessorConfig::new("lemma").with_variant("identity");
    let custom_cfg =
        ProcessorConfig::new("custom_lower").with_options(split["custom_lower"].clone());

    let tok_factory = registry.resolve("tokenize", Some("pretokenized")).unwrap();
    let lemma_factory = registry.resolve("lemma", Some("identity")).unwrap();
    let custom_factory = registry.resolve("custom_lower", None).unwrap();

    // Intentionally pass entries out of order to verify deterministic topological planning.
    let entries = vec![
        ProcessorSpecEntry::new(
            custom_factory.name(),
            custom_factory.requires(&custom_cfg).unwrap(),
            custom_factory.provides(&custom_cfg).unwrap(),
        )
        .unwrap(),
        ProcessorSpecEntry::new(
            lemma_factory.name(),
            lemma_factory.requires(&lemma_cfg).unwrap(),
            lemma_factory.provides(&lemma_cfg).unwrap(),
        )
        .unwrap()
        .with_variant("identity")
        .unwrap(),
        ProcessorSpecEntry::new(
            tok_factory.name(),
            tok_factory.requires(&tok_cfg).unwrap(),
            tok_factory.provides(&tok_cfg).unwrap(),
        )
        .unwrap()
        .with_variant("pretokenized")
        .unwrap(),
    ];

    let plan: ExecutionPlan = plan_execution_order(&entries, &RequirementSet::new()).unwrap();
    assert_eq!(
        plan.processor_names(),
        vec!["tokenize", "lemma", "custom_lower"]
    );
    let satisfied = validate_processor_chain(plan.steps(), &RequirementSet::new()).unwrap();
    assert!(satisfied.contains(&Requirement::new("custom_lower").unwrap()));

    let processors: Vec<Box<dyn Processor>> = vec![
        tok_factory.build(&tok_cfg, &ctx).unwrap(),
        lemma_factory.build(&lemma_cfg, &ctx).unwrap(),
        custom_factory.build(&custom_cfg, &ctx).unwrap(),
    ];

    // Building again via cloned context must share the exact same extension instance.
    let _second_custom = custom_factory.build(&custom_cfg, &cloned_ctx).unwrap();
    let shared_counter = ctx.get_extension::<SharedTagCounter>().unwrap().unwrap();
    assert_eq!(shared_counter.hits.load(Ordering::SeqCst), 2);

    let mut docs = vec![
        Document::with_text(Vec::new(), "Hello Rust!\r\n안녕 🦀"),
        PretokenizedTokenizer::document_from_tokens(&[&["Stanford", "NLP"]]).unwrap(),
    ];
    for proc_obj in &processors {
        proc_obj.bulk_process(&mut docs).unwrap();
    }

    let doc0_lemmas: Vec<Option<&str>> = docs[0].iter_words().map(Word::lemma).collect();
    assert_eq!(
        doc0_lemmas,
        vec![Some("hello"), Some("rust!"), Some("안녕"), Some("🦀")]
    );
    assert_eq!(docs[0].sentences().len(), 2);
    assert_eq!(docs[0].sentences()[1].tokens()[1].start_char(), Some(16));
    assert_eq!(docs[0].sentences()[1].tokens()[1].end_char(), Some(17));

    let doc1_lemmas: Vec<Option<&str>> = docs[1].iter_words().map(Word::lemma).collect();
    assert_eq!(doc1_lemmas, vec![Some("stanford"), Some("nlp")]);
}

#[test]
fn facade_syncs_non_download_variants_into_layer3_resource_request() {
    let registry = ProcessorRegistry::with_builtins();
    let non_download = registry.non_download_variants();
    assert!(non_download["tokenize"].contains("pretokenized"));
    assert!(non_download["lemma"].contains("identity"));

    let external_pairs: Vec<(String, String)> = non_download
        .iter()
        .flat_map(|(proc_name, variants)| {
            variants
                .iter()
                .map(move |variant| (proc_name.clone(), variant.clone()))
        })
        .collect();

    let manifest_json = r#"{
        "url": "https://example.invalid/{lang}/{processor}/{package}.pt",
        "en": {
            "lang_name": "English",
            "packages": {
                "default": {
                    "tokenize": "ewt",
                    "lemma": "ewt"
                }
            },
            "tokenize": {
                "ewt": { "md5": "0123456789abcdef0123456789abcdef" }
            },
            "lemma": {
                "ewt": { "md5": "1123456789abcdef0123456789abcdef" }
            }
        }
    }"#;
    let manifest = ResourceManifest::from_json_str(manifest_json).unwrap();
    let cache = ResourceCache::new("/tmp/stanza-non-download-test");

    let mut overrides = BTreeMap::new();
    overrides.insert("tokenize".to_string(), vec!["pretokenized".to_string()]);
    overrides.insert("lemma".to_string(), vec!["identity".to_string()]);

    let request = ResourceRequest::new("en")
        .with_package(PackageSpec::None)
        .with_processors(ProcessorSpec::from_multi_overrides(overrides))
        .with_download_method(DownloadMethod::None)
        .with_maybe_add_mwt(false)
        .with_external_variants(external_pairs);

    let resolved = resolve_pipeline_resources(&request, &manifest, &cache).unwrap();
    assert!(resolved.missing_models().is_empty());
    assert!(resolved.ensure_all_present().is_ok());

    let tok_cfg = ProcessorConfig::from_resolved(resolved.processor("tokenize").unwrap());
    let lemma_cfg = ProcessorConfig::from_resolved(resolved.processor("lemma").unwrap());
    assert_eq!(tok_cfg.variant(), Some("pretokenized"));
    assert_eq!(lemma_cfg.variant(), Some("identity"));
}

#[test]
fn facade_reports_e301_e302_e303_and_e005_error_codes_consistently() {
    let mut registry = ProcessorRegistry::with_builtins();

    // E301: unregistered processor and duplicate registration
    assert_eq!(registry.resolve("pos", None).unwrap_err().code(), "E301");
    registry.register(LowercasePostFactory).unwrap();
    assert_eq!(
        registry.register(LowercasePostFactory).unwrap_err().code(),
        "E301"
    );

    // E302: unmet prerequisite and cyclic dependency
    let missing_chain = vec![
        ProcessorSpecEntry::new(
            "lemma",
            [Requirement::from(ProcessorName::Tokenize)],
            [Requirement::from(ProcessorName::Lemma)],
        )
        .unwrap(),
    ];
    assert_eq!(
        validate_processor_chain(&missing_chain, &RequirementSet::new())
            .unwrap_err()
            .code(),
        "E302"
    );

    let cyclic = vec![
        ProcessorSpecEntry::new(
            "stage_a",
            [Requirement::new("stage_b").unwrap()],
            [Requirement::new("stage_a").unwrap()],
        )
        .unwrap(),
        ProcessorSpecEntry::new(
            "stage_b",
            [Requirement::new("stage_a").unwrap()],
            [Requirement::new("stage_b").unwrap()],
        )
        .unwrap(),
    ];
    assert_eq!(
        plan_execution_order(&cyclic, &RequirementSet::new())
            .unwrap_err()
            .code(),
        "E302"
    );

    // E303: processor execution failure
    let ctx = ProcessorContext::new("en");
    let cfg = ProcessorConfig::new("custom_lower").with_option("fail_on", "BOOM");
    let proc_obj = registry
        .resolve("custom_lower", None)
        .unwrap()
        .build(&cfg, &ctx)
        .unwrap();
    let mut boom_doc = Document::with_text(Vec::new(), "BOOM");
    assert_eq!(proc_obj.process(&mut boom_doc).unwrap_err().code(), "E303");

    // E005: invalid config value type, DeviceSpec, and Requirement
    assert_eq!(cfg.get_bool("fail_on").unwrap_err().code(), "E005");
    assert_eq!("cuda:bad".parse::<DeviceSpec>().unwrap_err().code(), "E005");
    assert_eq!(Requirement::new("bad req").unwrap_err().code(), "E005");
}
