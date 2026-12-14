//! End-to-end integration tests for the layer-3 `stanza` resources facade.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use stanza_resf::resources::{
    ENV_RESOURCES_URL, build_download_plan, is_right_to_left, resolve_lang_code,
    resolve_pipeline_resources,
};
use stanza_resf::{
    DownloadMethod, DownloadPlan, InstalledInventory, PackageSpec, ProcessorSpec,
    ResolvedPipelineResources, ResourceCache, ResourceConfig, ResourceManifest, ResourceRequest,
};

static FACADE_TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn fresh_temp_dir(label: &str) -> PathBuf {
    let n = FACADE_TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "stanza-resf-resources-facade-{label}-{}-{n}",
        std::process::id()
    ));
    if dir.exists() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const E2E_MANIFEST_JSON: &str = r#"{
  "url": "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}",
  "en": {
    "lang_name": "English",
    "default_md5": "zipmd5",
    "alternate_default_md5": "altzipmd5",
    "tokenize": {
      "combined_nocharlm": { "md5": "tokmd5" }
    },
    "mwt": {
      "combined": { "md5": "mwtmd5" }
    },
    "pos": {
      "combined_charlm": {
        "md5": "posmd5",
        "alternate_md5": "altposmd5",
        "dependencies": [
          { "model": "pretrain", "package": "conll17" },
          { "model": "forward_charlm", "package": "1billion" }
        ]
      }
    },
    "lemma": {
      "combined_nocharlm": { "md5": "lemmd5" }
    },
    "pretrain": {
      "conll17": { "md5": "ptmd5" }
    },
    "forward_charlm": {
      "1billion": { "md5": "fclmmd5" }
    },
    "packages": {
      "default": {
        "tokenize": "combined_nocharlm",
        "mwt": "combined",
        "pos": "combined_charlm",
        "lemma": "combined_nocharlm"
      }
    }
  },
  "english": { "alias": "en" }
}"#;

#[test]
fn facade_e2e_config_manifest_cache_inventory_and_resolution() {
    let root = fresh_temp_dir("e2e");

    // 1. Pure ResourceConfig resolution and URL expansion through top-level stanza_resf::ResourceConfig.
    let cfg = ResourceConfig::resolve_with_env(
        |key| {
            if key == stanza_resf::ENV_RESOURCES_DIR {
                Some(root.to_string_lossy().into_owned())
            } else {
                None
            }
        },
        None,
    )
    .unwrap();
    assert_eq!(cfg.model_dir(), root.as_path());
    assert_eq!(
        cfg.resolve_resources_json_url().unwrap(),
        "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.15.0.json"
    );

    // 2. Language catalog and RTL query via stanza_resf::resources.
    assert_eq!(resolve_lang_code("Simplified Chinese").unwrap(), "zh-hans");
    assert_eq!(resolve_lang_code("no").unwrap(), "nb");
    assert!(is_right_to_left("Arabic"));

    // 3. Manifest parse, validate, save/load, and alias lookup via top-level stanza_resf::ResourceManifest.
    let cache = ResourceCache::from_config(&cfg);
    let manifest = ResourceManifest::from_json_str(E2E_MANIFEST_JSON).unwrap();
    manifest.validate().unwrap();
    manifest.save_file(cache.resources_json_path()).unwrap();
    let loaded = ResourceManifest::load_file(cache.resources_json_path()).unwrap();
    assert_eq!(loaded, manifest);

    let (canonical, en_res) = loaded.resolve_lang("English").unwrap();
    assert_eq!(canonical, "en");
    assert_eq!(en_res.lang_name(), Some("English"));

    // 4. Populate partial local cache and inspect InstalledInventory.
    let tok_path = cache
        .model_path("en", "tokenize", "combined_nocharlm")
        .unwrap();
    std::fs::create_dir_all(tok_path.parent().unwrap()).unwrap();
    std::fs::write(&tok_path, vec![b'x'; 2048]).unwrap();

    let inventory: InstalledInventory = cache.list_installed().unwrap();
    assert_eq!(inventory.model_count(), 1);
    assert_eq!(inventory.total_size_bytes(), 2048);
    let rendered = inventory.format_installed();
    assert!(rendered.contains("English"));
    assert!(rendered.contains("combined_nocharlm"));
    assert!(rendered.contains("2.0 KB"));

    // 5. Resolve pipeline resources & DownloadPlan for ReuseResources.
    let req = ResourceRequest::new("English")
        .with_package(PackageSpec::Default)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize, pos").unwrap())
        .with_download_method(DownloadMethod::ReuseResources);

    let resolved: ResolvedPipelineResources =
        resolve_pipeline_resources(&req, &loaded, &cache).unwrap();
    assert_eq!(resolved.lang(), "en");
    assert_eq!(resolved.processor_order(), &["tokenize", "mwt", "pos"]);
    assert_eq!(resolved.ensure_all_present().unwrap_err().code(), "E201");

    let plan: DownloadPlan = build_download_plan(&req, &loaded, &cfg, &cache).unwrap();
    assert!(!plan.should_fetch_manifest());
    assert_eq!(plan.cached_items().len(), 1);
    assert_eq!(plan.cached_items()[0].processor(), "tokenize");
    // Missing: mwt/combined, pos/combined_charlm, pretrain/conll17, forward_charlm/1billion
    assert_eq!(plan.items().len(), 4);

    // 6. Populate remaining models and verify ensure_all_present succeeds.
    for item in plan.items() {
        std::fs::create_dir_all(item.local_path().parent().unwrap()).unwrap();
        std::fs::write(item.local_path(), b"model").unwrap();
    }
    let resolved_ready = resolve_pipeline_resources(&req, &loaded, &cache).unwrap();
    resolved_ready.ensure_all_present().unwrap();

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn facade_reports_e004_e201_and_e202_error_codes_consistently() {
    // E004: whitespace-only env var
    let env_err = ResourceConfig::resolve_with_env(
        |key| {
            if key == ENV_RESOURCES_URL {
                Some("   ".to_owned())
            } else {
                None
            }
        },
        Some(Path::new("/tmp/cache")),
    )
    .unwrap_err();
    assert_eq!(env_err.code(), "E004");
    assert!(!env_err.to_string().contains("DD:"));

    // E201: unknown DownloadMethod, path traversal, unknown language/package
    let method_err = "invalid_method".parse::<DownloadMethod>().unwrap_err();
    assert_eq!(method_err.code(), "E201");
    assert!(!method_err.to_string().contains("DD:"));

    let cache = ResourceCache::new("/tmp/stanza-safe-cache");
    let trav_err = cache.model_path("en", "..", "ewt").unwrap_err();
    assert_eq!(trav_err.code(), "E201");
    assert!(!trav_err.to_string().contains("DD:"));

    let manifest = ResourceManifest::from_json_str(E2E_MANIFEST_JSON).unwrap();
    let bad_req = ResourceRequest::new("en")
        .with_package(PackageSpec::None)
        .with_processors(ProcessorSpec::from_single_overrides(BTreeMap::from([(
            "pos".to_owned(),
            "nonexistent_pkg".to_owned(),
        )])));
    let res_err = resolve_pipeline_resources(&bad_req, &manifest, &cache).unwrap_err();
    assert_eq!(res_err.code(), "E201");
    assert!(!res_err.to_string().contains("DD:"));

    // E202: circular alias in manifest
    let manifest_err = ResourceManifest::from_json_str(
        r#"{"url": "https://example.org", "a": {"alias": "b"}, "b": {"alias": "a"}}"#,
    )
    .unwrap_err();
    assert_eq!(manifest_err.code(), "E202");
    assert!(!manifest_err.to_string().contains("DD:"));
}
