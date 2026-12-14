#![deny(unsafe_code)]
//! Integration tests verifying top-level `stanza` facade re-exports and error isolation.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use stanza_resf::{
    CRATE_VERSION, ENV_RESOURCES_DIR, ProcessorName, RESOURCES_VERSION, Result,
    STANZA_BASELINE_VERSION, StanzaError, constants, default_resources_dir, diag,
    normalize_lang_code, paths, resolve_resources_dir, serde as stanza_serde,
};

static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "stanza-facade-{label}-{}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn facade_exposes_version_and_processor_constants() {
    // DD:DQ-279 — Aligns facade version constant assertion with the v1.0.0 release.
    assert_eq!(CRATE_VERSION, "1.0.0");
    assert_eq!(STANZA_BASELINE_VERSION, "1.15.1");
    assert_eq!(RESOURCES_VERSION, "1.15.0");

    assert_eq!(ProcessorName::ALL.len(), 11);
    assert_eq!(constants::TOKENIZE, ProcessorName::Tokenize.as_str());
    assert_eq!(constants::MORPHSEG, ProcessorName::MorphSeg.as_str());

    let parsed: ProcessorName = "depparse".parse().unwrap();
    assert_eq!(parsed, ProcessorName::Depparse);

    let err = "nonexistent".parse::<ProcessorName>().unwrap_err();
    assert_eq!(err.code(), "E003");
    assert!(!err.to_string().contains("DD:"));
}

#[test]
fn facade_normalizes_language_codes_and_rejects_invalid_values() {
    assert_eq!(normalize_lang_code("  En ").unwrap(), "en");
    assert_eq!(normalize_lang_code("zh-Hant").unwrap(), "zh-hant");

    let empty_err = normalize_lang_code("   ").unwrap_err();
    assert_eq!(empty_err.code(), "E003");

    let ctrl_err = normalize_lang_code("en\x07").unwrap_err();
    assert_eq!(ctrl_err.code(), "E003");
}

#[test]
fn facade_resolves_resource_paths_without_mutating_process_env() {
    assert_eq!(ENV_RESOURCES_DIR, paths::ENV_RESOURCES_DIR);

    let override_path = resolve_resources_dir(
        |key| {
            if key == ENV_RESOURCES_DIR {
                Some("/srv/stanza/resources".to_string())
            } else {
                None
            }
        },
        Some(Path::new("/tmp/cache")),
    )
    .unwrap();
    assert_eq!(override_path, PathBuf::from("/srv/stanza/resources"));

    let empty_env_err = resolve_resources_dir(
        |key| {
            if key == ENV_RESOURCES_DIR {
                Some("   ".to_string())
            } else {
                None
            }
        },
        Some(Path::new("/tmp/cache")),
    )
    .unwrap_err();
    assert_eq!(empty_env_err.code(), "E004");

    let fallback = resolve_resources_dir(|_| None, Some(Path::new("/tmp/cache"))).unwrap();
    assert!(fallback.ends_with(Path::new(RESOURCES_VERSION).join("resources")));

    let no_cache_err = resolve_resources_dir(|_| None, None).unwrap_err();
    assert_eq!(no_cache_err.code(), "E004");

    // Verify default_resources_dir is callable through the root facade without panicking.
    let _res: Result<PathBuf> = default_resources_dir();
}

#[test]
fn facade_serde_helpers_round_trip_and_isolate_errors() {
    let dir = TempDir::new("serde");
    let mut map = BTreeMap::new();
    map.insert("pos".to_string(), ProcessorName::Pos);
    map.insert("tokenize".to_string(), ProcessorName::Tokenize);

    let json_path = dir.path.join("processors.json");
    stanza_serde::write_json_pretty(&json_path, &map).unwrap();
    let loaded: BTreeMap<String, ProcessorName> = stanza_serde::read_json(&json_path).unwrap();
    assert_eq!(loaded, map);

    let rendered = stanza_serde::to_json_string_pretty(&map).unwrap();
    let parsed: BTreeMap<String, ProcessorName> = stanza_serde::from_json_str(&rendered).unwrap();
    assert_eq!(parsed, map);

    let toml_path = dir.path.join("processors.toml");
    std::fs::write(&toml_path, "pos = \"pos\"\ntokenize = \"tokenize\"\n").unwrap();
    let from_toml: BTreeMap<String, ProcessorName> = stanza_serde::read_toml(&toml_path).unwrap();
    assert_eq!(from_toml, map);

    let bad_json = stanza_serde::from_json_str::<BTreeMap<String, String>>("{").unwrap_err();
    assert_eq!(bad_json.code(), "E002");
    assert!(bad_json.source().is_none());

    let bad_toml = stanza_serde::from_toml_str::<BTreeMap<String, String>>("a = [").unwrap_err();
    assert_eq!(bad_toml.code(), "E002");
    assert!(bad_toml.source().is_none());

    let missing_file =
        stanza_serde::read_json::<BTreeMap<String, String>>(&dir.path.join("absent.json"))
            .unwrap_err();
    assert_eq!(missing_file.code(), "E001");
    assert!(missing_file.source().is_some());
}

#[test]
fn facade_error_variants_and_diagnostics_behave_consistently() {
    let cfg_err = StanzaError::config("invalid pipeline specification");
    assert_eq!(cfg_err.code(), "E005");
    assert!(!cfg_err.to_string().contains("DD:"));

    let deferred_err = StanzaError::unimplemented("O-1", "future pipeline");
    assert_eq!(deferred_err.code(), "E099");
    assert!(deferred_err.to_string().contains("O-1"));
    assert!(!deferred_err.to_string().contains("DD:"));

    diag::warn_with_code("W100", "facade warning");
    diag::info_with_code("I100", "facade info");
    diag::debug_with_code("D100", "facade debug");
}

// DD:DQ-263 — Verifies static Send + Sync bounds for layer-1 root facade types.
#[test]
fn facade_layer1_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<StanzaError>();
    assert_send_sync::<ProcessorName>();
}
