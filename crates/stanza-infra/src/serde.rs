//! Deterministic JSON and TOML serialization helpers with isolated error handling.

// DD:DQ-11 — Isolates serde_json and toml error types behind StanzaError::Serialization.
// DD:DQ-15 — Provides deterministic JSON and TOML string/file helpers across the workspace.
// DD:F-2 — Keeps third-party serialization error types out of public function signatures.

use std::fs;
use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Result, StanzaError};

const FORMAT_JSON: &str = "json";
const FORMAT_TOML: &str = "toml";

/// Deserializes a value from a JSON string.
///
/// # Errors
///
/// Returns [`StanzaError::Serialization`] (`E002`) if parsing or deserialization fails.
pub fn from_json_str<T: DeserializeOwned>(input: &str) -> Result<T> {
    serde_json::from_str(input)
        .map_err(|err| StanzaError::serialization(FORMAT_JSON, err.to_string()))
}

/// Serializes a value into a pretty-printed JSON string.
///
/// Callers needing deterministic map key ordering should use [`std::collections::BTreeMap`]
/// rather than randomized hash maps.
///
/// # Errors
///
/// Returns [`StanzaError::Serialization`] (`E002`) if serialization fails.
pub fn to_json_string_pretty<T: Serialize>(value: &T) -> Result<String> {
    serde_json::to_string_pretty(value)
        .map_err(|err| StanzaError::serialization(FORMAT_JSON, err.to_string()))
}

/// Reads a UTF-8 JSON file from disk and deserializes it into `T`.
///
/// # Errors
///
/// Returns [`StanzaError::Io`] (`E001`) if reading fails, or [`StanzaError::Serialization`] (`E002`)
/// if the JSON content is invalid.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let raw = fs::read_to_string(path)
        .map_err(|err| StanzaError::io("read JSON file", Some(path.to_path_buf()), err))?;
    from_json_str(&raw)
}

/// Serializes `value` as pretty-printed JSON and writes it to `path` with a trailing newline.
///
/// # Errors
///
/// Returns [`StanzaError::Serialization`] (`E002`) if serialization fails, or
/// [`StanzaError::Io`] (`E001`) if writing to disk fails.
pub fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut rendered = to_json_string_pretty(value)?;
    rendered.push('\n');
    fs::write(path, rendered)
        .map_err(|err| StanzaError::io("write JSON file", Some(path.to_path_buf()), err))
}

/// Deserializes a value from a TOML string.
///
/// # Errors
///
/// Returns [`StanzaError::Serialization`] (`E002`) if parsing or deserialization fails.
pub fn from_toml_str<T: DeserializeOwned>(input: &str) -> Result<T> {
    toml::from_str(input).map_err(|err| StanzaError::serialization(FORMAT_TOML, err.to_string()))
}

/// Reads a UTF-8 TOML file from disk and deserializes it into `T`.
///
/// # Errors
///
/// Returns [`StanzaError::Io`] (`E001`) if reading fails, or [`StanzaError::Serialization`] (`E002`)
/// if the TOML content is invalid.
pub fn read_toml<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let raw = fs::read_to_string(path)
        .map_err(|err| StanzaError::io("read TOML file", Some(path.to_path_buf()), err))?;
    from_toml_str(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-resf-infra-serde-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct SampleConfig {
        lang: String,
        processors: BTreeMap<String, String>,
    }

    #[test]
    fn btree_map_json_serialization_is_deterministic() {
        let mut processors = BTreeMap::new();
        processors.insert("pos".to_string(), "ewt".to_string());
        processors.insert("depparse".to_string(), "ewt".to_string());
        processors.insert("tokenize".to_string(), "combined".to_string());

        let config = SampleConfig {
            lang: "en".to_string(),
            processors,
        };

        let first = to_json_string_pretty(&config).unwrap();
        let second = to_json_string_pretty(&config).unwrap();
        assert_eq!(first, second);

        let depparse_idx = first.find("\"depparse\"").unwrap();
        let pos_idx = first.find("\"pos\"").unwrap();
        let tokenize_idx = first.find("\"tokenize\"").unwrap();
        assert!(depparse_idx < pos_idx && pos_idx < tokenize_idx);
    }

    #[test]
    fn json_and_toml_file_round_trips_succeed() {
        let dir = TempDirGuard::new("roundtrip");

        let mut processors = BTreeMap::new();
        processors.insert("tokenize".to_string(), "combined".to_string());
        processors.insert("pos".to_string(), "ewt".to_string());
        let expected = SampleConfig {
            lang: "en".to_string(),
            processors,
        };

        let json_path = dir.path.join("config.json");
        write_json_pretty(&json_path, &expected).unwrap();
        let loaded_json: SampleConfig = read_json(&json_path).unwrap();
        assert_eq!(loaded_json, expected);

        let toml_path = dir.path.join("config.toml");
        fs::write(
            &toml_path,
            "lang = \"en\"\n\n[processors]\npos = \"ewt\"\ntokenize = \"combined\"\n",
        )
        .unwrap();
        let loaded_toml: SampleConfig = read_toml(&toml_path).unwrap();
        assert_eq!(loaded_toml, expected);
    }

    #[test]
    fn invalid_inputs_and_missing_files_map_to_expected_error_codes() {
        let bad_json = from_json_str::<SampleConfig>("{ not valid json").unwrap_err();
        assert_eq!(bad_json.code(), "E002");

        let bad_toml = from_toml_str::<SampleConfig>("lang = [").unwrap_err();
        assert_eq!(bad_toml.code(), "E002");

        let dir = TempDirGuard::new("missing");
        let missing_json = read_json::<SampleConfig>(&dir.path.join("nope.json")).unwrap_err();
        assert_eq!(missing_json.code(), "E001");
        assert!(missing_json.source().is_some());

        let missing_toml = read_toml::<SampleConfig>(&dir.path.join("nope.toml")).unwrap_err();
        assert_eq!(missing_toml.code(), "E001");
        assert!(missing_toml.source().is_some());
    }
}
