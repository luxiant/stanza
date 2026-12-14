//! Strongly typed Universal Dependencies language metadata loader (`udtools` JSON schema).
//!
//! Loads the six official UD v2 language-specific validation metadata files (`deprels.json`,
//! `feats.json`, `edeprels.json`, `tokens_w_space.json`, `auxiliaries.json`, `copulas.json`)
//! without exposing `serde_json::Value` in any public signature or struct field.

// DD:DQ-40 — Supplies external language metadata deferred under O-1 without modifying layer-2.
// DD:DQ-199 — Rejects corrupt JSON metadata schemas with StanzaError::Evaluation (E512).
// DD:DQ-200 — Exposes no serde_json::Value in public APIs and maintains Send + Sync contracts.
// DD:DQ-212 — Consumes O-1 with strongly typed UdLanguageMetadata for UD Levels 4 and 5.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

/// Official UD metadata filenames recognized by [`UdLanguageMetadata::from_dir`].
pub const UD_METADATA_FILES: [&str; 6] = [
    "deprels.json",
    "feats.json",
    "edeprels.json",
    "tokens_w_space.json",
    "auxiliaries.json",
    "copulas.json",
];

/// Permitted values and optional UPOS constraints for a single UD morphological feature key.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UdFeatureSpec {
    /// Permitted feature values (e.g., `Sing`, `Plur` for `Number`).
    pub permitted_values: BTreeSet<String>,
    /// Optional permitted UPOS tags for this feature (empty means all UPOS tags are permitted).
    pub permitted_upos: BTreeSet<String>,
}

impl UdFeatureSpec {
    /// Creates an empty [`UdFeatureSpec`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`UdFeatureSpec`] with explicit permitted values and optional UPOS restrictions.
    pub fn with_values_and_upos<V, U>(values: V, upos: U) -> Self
    where
        V: IntoIterator,
        V::Item: Into<String>,
        U: IntoIterator,
        U::Item: Into<String>,
    {
        Self {
            permitted_values: values.into_iter().map(Into::into).collect(),
            permitted_upos: upos.into_iter().map(Into::into).collect(),
        }
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to UdLanguageMetadata.
/// Strongly typed per-language Universal Dependencies validation metadata for Levels 4 and 5.
///
/// # Errors
///
/// Loading from disk via [`UdLanguageMetadata::from_dir`] returns [`StanzaError::Io`] (`E001`),
/// [`StanzaError::Serialization`] (`E002`), or [`StanzaError::Evaluation`] (`E512`) if required
/// metadata files are missing or malformed.
///
/// # Thread Safety
///
/// `UdLanguageMetadata` is `Clone + Send + Sync` and stores rules in deterministic `BTreeSet`
/// and `BTreeMap` collections.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Loads official UD `data/*.json` validation tables directly in pure Rust for Level 4–5 checks
/// without invoking external Python `udtools` scripts.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_training::UdLanguageMetadata;
///
/// let meta = UdLanguageMetadata::empty_for_lang("en");
/// assert_eq!(meta.lang, "en");
/// assert!(meta.loaded_files.is_empty());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UdLanguageMetadata {
    /// Canonical lowercase language code (e.g., `"en"`, `"zh"`, `"ud"`).
    pub lang: String,
    /// Permitted dependency relations (universal + language-specific subtypes from `deprels.json`).
    pub deprels: BTreeSet<String>,
    /// Permitted enhanced dependency relations (from `edeprels.json`).
    pub edeprels: BTreeSet<String>,
    /// Permitted morphological features and value/UPOS constraints (from `feats.json`).
    pub features: BTreeMap<String, UdFeatureSpec>,
    /// Permitted surface forms or wildcard patterns containing whitespace (from `tokens_w_space.json`).
    pub tokens_with_space_patterns: Vec<String>,
    /// Permitted auxiliary lemmas mapped to optional allowed UPOS tags (from `auxiliaries.json`).
    pub auxiliaries: BTreeMap<String, BTreeSet<String>>,
    /// Permitted copula lemmas mapped to optional allowed UPOS tags (from `copulas.json`).
    pub copulas: BTreeMap<String, BTreeSet<String>>,
    /// Filenames successfully loaded from disk during [`Self::from_dir`].
    pub loaded_files: BTreeSet<String>,
}

impl UdLanguageMetadata {
    /// Creates an empty [`UdLanguageMetadata`] container for `lang`.
    pub fn empty_for_lang(lang: impl Into<String>) -> Self {
        let normalized = lang.into().trim().to_ascii_lowercase();
        Self {
            lang: normalized,
            deprels: BTreeSet::new(),
            edeprels: BTreeSet::new(),
            features: BTreeMap::new(),
            tokens_with_space_patterns: Vec::new(),
            auxiliaries: BTreeMap::new(),
            copulas: BTreeMap::new(),
            loaded_files: BTreeSet::new(),
        }
    }

    /// Loads available official UD JSON metadata files for `lang` from `dir`.
    ///
    /// Reads any present subset of `deprels.json`, `feats.json`, `edeprels.json`,
    /// `tokens_w_space.json`, `auxiliaries.json`, and `copulas.json`. Merges `"ud"` / `"universal"`
    /// base entries with `<lang>` overrides when present.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Evaluation`] (`E512`) if `dir` does not exist, `lang` is empty, or
    /// any present metadata JSON file has corrupt syntax or an invalid schema structure.
    pub fn from_dir(dir: impl AsRef<Path>, lang: &str) -> Result<Self> {
        let dir_path = dir.as_ref();
        let lang_norm = lang.trim().to_ascii_lowercase();
        if lang_norm.is_empty() {
            return Err(StanzaError::evaluation(
                "UdLanguageMetadata::from_dir requires a non-empty language code",
            ));
        }
        if !dir_path.is_dir() {
            return Err(StanzaError::evaluation(format!(
                "UD metadata directory '{}' does not exist or is not a directory",
                dir_path.display()
            )));
        }

        let mut meta = Self::empty_for_lang(&lang_norm);

        let deprels_path = dir_path.join("deprels.json");
        if deprels_path.exists() {
            meta.load_deprels_file(&deprels_path)?;
            meta.loaded_files.insert("deprels.json".to_string());
        }

        let edeprels_path = dir_path.join("edeprels.json");
        if edeprels_path.exists() {
            meta.load_edeprels_file(&edeprels_path)?;
            meta.loaded_files.insert("edeprels.json".to_string());
        }

        let feats_path = dir_path.join("feats.json");
        if feats_path.exists() {
            meta.load_feats_file(&feats_path)?;
            meta.loaded_files.insert("feats.json".to_string());
        }

        let tws_path = dir_path.join("tokens_w_space.json");
        if tws_path.exists() {
            meta.load_tokens_w_space_file(&tws_path)?;
            meta.loaded_files.insert("tokens_w_space.json".to_string());
        }

        let aux_path = dir_path.join("auxiliaries.json");
        if aux_path.exists() {
            meta.load_aux_or_cop_file(&aux_path, true)?;
            meta.loaded_files.insert("auxiliaries.json".to_string());
        }

        let cop_path = dir_path.join("copulas.json");
        if cop_path.exists() {
            meta.load_aux_or_cop_file(&cop_path, false)?;
            meta.loaded_files.insert("copulas.json".to_string());
        }

        Ok(meta)
    }

    /// Returns `true` if any Level 4 metadata inventory is populated.
    pub fn has_level4_metadata(&self) -> bool {
        !self.deprels.is_empty()
            || !self.features.is_empty()
            || !self.edeprels.is_empty()
            || !self.tokens_with_space_patterns.is_empty()
    }

    /// Returns `true` if any Level 5 lexical metadata inventory (`auxiliaries` or `copulas`) is populated.
    pub fn has_level5_metadata(&self) -> bool {
        !self.auxiliaries.is_empty() || !self.copulas.is_empty()
    }

    /// Adds a permitted dependency relation label (builder).
    pub fn with_deprel(mut self, deprel: impl Into<String>) -> Self {
        self.deprels.insert(deprel.into());
        self
    }

    /// Adds a permitted enhanced dependency relation label (builder).
    pub fn with_edeprel(mut self, edeprel: impl Into<String>) -> Self {
        self.edeprels.insert(edeprel.into());
        self
    }

    /// Adds or replaces a permitted morphological feature specification (builder).
    pub fn with_feature(mut self, name: impl Into<String>, spec: UdFeatureSpec) -> Self {
        self.features.insert(name.into(), spec);
        self
    }

    /// Adds a permitted token-with-space literal or wildcard pattern (builder).
    pub fn with_token_with_space(mut self, pattern: impl Into<String>) -> Self {
        self.tokens_with_space_patterns.push(pattern.into());
        self
    }

    /// Adds a permitted auxiliary lemma with optional allowed UPOS tags (builder).
    pub fn with_auxiliary<U>(mut self, lemma: impl Into<String>, upos: U) -> Self
    where
        U: IntoIterator,
        U::Item: Into<String>,
    {
        self.auxiliaries
            .insert(lemma.into(), upos.into_iter().map(Into::into).collect());
        self
    }

    /// Adds a permitted copula lemma with optional allowed UPOS tags (builder).
    pub fn with_copula<U>(mut self, lemma: impl Into<String>, upos: U) -> Self
    where
        U: IntoIterator,
        U::Item: Into<String>,
    {
        self.copulas
            .insert(lemma.into(), upos.into_iter().map(Into::into).collect());
        self
    }

    /// Returns `true` if `form` matches any configured `tokens_with_space_patterns` entry.
    pub fn allows_token_with_space(&self, form: &str) -> bool {
        self.tokens_with_space_patterns
            .iter()
            .any(|pat| match_space_pattern(pat, form))
    }

    fn load_deprels_file(&mut self, path: &Path) -> Result<()> {
        let raw = read_json_value(path)?;
        let root_obj = unwrap_optional_section(&raw, "deprels", path)?;
        for lang_key in candidate_lang_keys(&self.lang) {
            if let Some(lang_val) = root_obj.get(lang_key) {
                apply_string_set_entry(lang_val, &mut self.deprels, path)?;
            }
        }
        Ok(())
    }

    fn load_edeprels_file(&mut self, path: &Path) -> Result<()> {
        let raw = read_json_value(path)?;
        let root_obj = unwrap_optional_section(&raw, "edeprels", path)?;
        for lang_key in candidate_lang_keys(&self.lang) {
            if let Some(lang_val) = root_obj.get(lang_key) {
                apply_string_set_entry(lang_val, &mut self.edeprels, path)?;
            }
        }
        Ok(())
    }

    fn load_feats_file(&mut self, path: &Path) -> Result<()> {
        let raw = read_json_value(path)?;
        let root_obj = unwrap_optional_section(&raw, "features", path)?;
        for lang_key in candidate_lang_keys(&self.lang) {
            if let Some(lang_val) = root_obj.get(lang_key) {
                let feat_map = lang_val.as_object().ok_or_else(|| {
                    StanzaError::evaluation(format!(
                        "invalid feats.json schema for '{lang_key}' in '{}': expected JSON object",
                        path.display()
                    ))
                })?;
                for (feat_name, feat_val) in feat_map {
                    let obj = feat_val.as_object().ok_or_else(|| {
                        StanzaError::evaluation(format!(
                            "invalid feature entry '{feat_name}' in '{}': expected JSON object",
                            path.display()
                        ))
                    })?;
                    if is_explicitly_disallowed(obj) {
                        self.features.remove(feat_name);
                        continue;
                    }
                    let entry = self.features.entry(feat_name.clone()).or_default();
                    if let Some(vals) = obj.get("uvalues").or_else(|| obj.get("values")) {
                        extract_string_collection(vals, &mut entry.permitted_values, path)?;
                    }
                    if let Some(lvals) = obj.get("lvalues") {
                        extract_string_collection(lvals, &mut entry.permitted_values, path)?;
                    }
                    if let Some(by_upos) = obj.get("byupos").and_then(serde_json::Value::as_object)
                    {
                        for (upos, upos_vals) in by_upos {
                            entry.permitted_upos.insert(upos.clone());
                            if let Some(arr) = upos_vals.as_array() {
                                for v in arr {
                                    if let Some(s) = v.as_str() {
                                        entry.permitted_values.insert(s.to_string());
                                    }
                                }
                            } else if let Some(m) = upos_vals.as_object() {
                                for k in m.keys() {
                                    entry.permitted_values.insert(k.clone());
                                }
                            }
                        }
                    }
                    if let Some(upos_val) = obj.get("upos") {
                        extract_string_collection(upos_val, &mut entry.permitted_upos, path)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn load_tokens_w_space_file(&mut self, path: &Path) -> Result<()> {
        let raw = read_json_value(path)?;
        let root_obj = unwrap_optional_section(&raw, "tokens_w_space", path)?;
        for lang_key in candidate_lang_keys(&self.lang) {
            if let Some(lang_val) = root_obj.get(lang_key) {
                let mut set = BTreeSet::new();
                apply_string_set_entry(lang_val, &mut set, path)?;
                for pat in set {
                    if !self.tokens_with_space_patterns.contains(&pat) {
                        self.tokens_with_space_patterns.push(pat);
                    }
                }
            }
        }
        Ok(())
    }

    fn load_aux_or_cop_file(&mut self, path: &Path, is_aux: bool) -> Result<()> {
        let raw = read_json_value(path)?;
        let section = if is_aux { "auxiliaries" } else { "copulas" };
        let root_obj = unwrap_optional_section(&raw, section, path)?;
        let target = if is_aux {
            &mut self.auxiliaries
        } else {
            &mut self.copulas
        };
        for lang_key in candidate_lang_keys(&self.lang) {
            if let Some(lang_val) = root_obj.get(lang_key) {
                if let Some(arr) = lang_val.as_array() {
                    for item in arr {
                        let lemma = item.as_str().ok_or_else(|| {
                            StanzaError::evaluation(format!(
                                "invalid lemma entry in '{}': expected string",
                                path.display()
                            ))
                        })?;
                        target.entry(lemma.to_string()).or_default();
                    }
                } else if let Some(map) = lang_val.as_object() {
                    for (lemma, info) in map {
                        if let Some(info_obj) = info.as_object() {
                            if is_explicitly_disallowed(info_obj) {
                                target.remove(lemma);
                                continue;
                            }
                            let upos_set = target.entry(lemma.clone()).or_default();
                            if let Some(upos_val) = info_obj
                                .get("upos")
                                .or_else(|| info_obj.get("permitted_upos"))
                            {
                                extract_string_collection(upos_val, upos_set, path)?;
                            }
                        } else if let Some(arr) = info.as_array() {
                            let upos_set = target.entry(lemma.clone()).or_default();
                            for item in arr {
                                if let Some(s) = item.as_str() {
                                    upos_set.insert(s.to_string());
                                }
                            }
                        } else if info.as_bool() == Some(false) || info.as_i64() == Some(0) {
                            target.remove(lemma);
                        } else {
                            target.entry(lemma.clone()).or_default();
                        }
                    }
                } else {
                    return Err(StanzaError::evaluation(format!(
                        "invalid {section}.json entry for '{lang_key}' in '{}': expected array or object",
                        path.display()
                    )));
                }
            }
        }
        Ok(())
    }
}

fn candidate_lang_keys(lang: &str) -> Vec<&str> {
    let mut keys = vec!["ud", "universal"];
    if !keys.contains(&lang) {
        keys.push(lang);
    }
    keys
}

fn read_json_value(path: &Path) -> Result<serde_json::Value> {
    let raw = fs::read_to_string(path).map_err(|err| {
        StanzaError::io("read UD metadata JSON file", Some(path.to_path_buf()), err)
    })?;
    serde_json::from_str(&raw).map_err(|err| {
        StanzaError::evaluation(format!(
            "corrupt UD metadata JSON in '{}': {err}",
            path.display()
        ))
    })
}

fn unwrap_optional_section<'a>(
    root: &'a serde_json::Value,
    section_key: &str,
    path: &Path,
) -> Result<&'a serde_json::Map<String, serde_json::Value>> {
    let obj = root.as_object().ok_or_else(|| {
        StanzaError::evaluation(format!(
            "UD metadata file '{}' must have a top-level JSON object",
            path.display()
        ))
    })?;
    if let Some(inner) = obj.get(section_key) {
        inner.as_object().ok_or_else(|| {
            StanzaError::evaluation(format!(
                "section '{section_key}' in '{}' must be a JSON object",
                path.display()
            ))
        })
    } else {
        Ok(obj)
    }
}

fn is_explicitly_disallowed(obj: &serde_json::Map<String, serde_json::Value>) -> bool {
    match obj.get("permitted") {
        Some(serde_json::Value::Bool(false)) => true,
        Some(serde_json::Value::Number(n)) if n.as_i64() == Some(0) => true,
        _ => false,
    }
}

fn apply_string_set_entry(
    val: &serde_json::Value,
    target: &mut BTreeSet<String>,
    path: &Path,
) -> Result<()> {
    if let Some(arr) = val.as_array() {
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                StanzaError::evaluation(format!(
                    "expected string item in array inside '{}'",
                    path.display()
                ))
            })?;
            target.insert(s.to_string());
        }
        return Ok(());
    }
    if let Some(obj) = val.as_object() {
        for (key, entry_val) in obj {
            let disallowed = match entry_val {
                serde_json::Value::Bool(false) => true,
                serde_json::Value::Number(n) => n.as_i64() == Some(0),
                serde_json::Value::Object(m) => is_explicitly_disallowed(m),
                _ => false,
            };
            if disallowed {
                target.remove(key);
            } else {
                target.insert(key.clone());
            }
        }
        return Ok(());
    }
    Err(StanzaError::evaluation(format!(
        "expected JSON array or object in '{}'",
        path.display()
    )))
}

fn extract_string_collection(
    val: &serde_json::Value,
    target: &mut BTreeSet<String>,
    path: &Path,
) -> Result<()> {
    if let Some(arr) = val.as_array() {
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                StanzaError::evaluation(format!("expected string item inside '{}'", path.display()))
            })?;
            target.insert(s.to_string());
        }
        return Ok(());
    }
    if let Some(obj) = val.as_object() {
        for key in obj.keys() {
            target.insert(key.clone());
        }
        return Ok(());
    }
    if let Some(s) = val.as_str() {
        target.insert(s.to_string());
        return Ok(());
    }
    Err(StanzaError::evaluation(format!(
        "unexpected JSON value type in '{}'",
        path.display()
    )))
}

/// Pure-std matcher for `tokens_w_space.json` entries supporting exact strings, `^...$` anchors,
/// and simple `*` wildcards without requiring a regex crate dependency.
fn match_space_pattern(pattern: &str, text: &str) -> bool {
    let trimmed = pattern
        .strip_prefix('^')
        .unwrap_or(pattern)
        .strip_suffix('$')
        .unwrap_or(pattern);
    if !trimmed.contains('*') {
        return text == trimmed;
    }
    let parts: Vec<&str> = trimmed.split('*').collect();
    let mut rest = text;
    if let Some(first) = parts.first() {
        if !rest.starts_with(first) {
            return false;
        }
        rest = &rest[first.len()..];
    }
    if let Some(last) = parts.last()
        && parts.len() > 1
    {
        if !rest.ends_with(last) {
            return false;
        }
        rest = &rest[..rest.len() - last.len()];
    }
    for middle in parts.iter().skip(1).take(parts.len().saturating_sub(2)) {
        let Some(pos) = rest.find(middle) else {
            return false;
        };
        rest = &rest[pos + middle.len()..];
    }
    true
}
