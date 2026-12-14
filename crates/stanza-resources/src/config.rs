//! Download policy, resource environment configuration, and pure URL assembly helpers.

// DD:DQ-49 — Places canonical DownloadMethod enum in layer-3 config to eliminate pipeline/resources cycles.
// DD:DQ-50 — Implements delegated environment variables, PRETRAIN_NAMES, and pure ResourceConfig resolution.
// DD:DQ-47 — Keeps all configuration types Send + Sync without exposing third-party types.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::constants::RESOURCES_VERSION;
use stanza_resf_infra::error::{Result, StanzaError};
use stanza_resf_infra::paths::{default_resources_dir, resolve_resources_dir};

/// Environment variable overriding the base URL for `resources_<ver>.json` manifests.
pub const ENV_RESOURCES_URL: &str = "STANZA_RESOURCES_URL";

/// Environment variable overriding the Stanza resources manifest version string.
pub const ENV_RESOURCES_VERSION: &str = "STANZA_RESOURCES_VERSION";

/// Environment variable overriding the model download URL template (`"default"` uses manifest `url`).
pub const ENV_MODEL_URL: &str = "STANZA_MODEL_URL";

/// Official Stanford NLP mirror base URL for resource manifests (`"stanford"` / `"stanfordnlp"` alias).
pub const STANFORDNLP_RESOURCES_URL: &str =
    "https://nlp.stanford.edu/software/stanza/stanza-resources/";

/// Official GitHub raw base URL prefix for the `stanfordnlp/stanza-resources` repository.
pub const STANZA_RESOURCES_GITHUB: &str =
    "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/";

/// Default branch name on `stanfordnlp/stanza-resources`.
pub const DEFAULT_RESOURCES_BRANCH: &str = "main";

/// Default base URL for fetching `resources_<ver>.json` manifests.
pub const DEFAULT_RESOURCES_URL: &str =
    "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main";

/// Default sentinel value instructing the downloader to use the manifest's `url` template.
pub const DEFAULT_MODEL_URL: &str = "default";

/// Canonical auxiliary pretrain and character language model dependency types.
pub const PRETRAIN_NAMES: &[&str] = &["pretrain", "forward_charlm", "backward_charlm"];

// DD:DQ-59 — Fixes DownloadMethod Default to DownloadResources, snake_case serde, and 1..=3 codes.
// DD:DQ-269 — Adds 4-part Rustdoc and offline example to DownloadMethod.
/// Policy controlling whether resource manifests and models are reused locally or downloaded.
///
/// # Thread Safety
///
/// `DownloadMethod` is `Copy + Send + Sync + Ord + Hash`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Mirrors `stanza.pipeline.core.DownloadMethod` while living in layer 3 so both resource
/// downloaders and pipelines share it unidirectionally.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_resources::DownloadMethod;
///
/// assert_eq!(DownloadMethod::default(), DownloadMethod::DownloadResources);
/// assert_eq!(DownloadMethod::None.as_str(), "none");
/// ```
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DownloadMethod {
    /// Never perform network access; fail if required resources are not already cached locally.
    None,
    /// Reuse existing local `resources.json` and cached models, downloading only missing files.
    ReuseResources,
    /// Fetch the latest `resources.json` and update any outdated or missing models.
    #[default]
    DownloadResources,
}

impl DownloadMethod {
    /// Returns the canonical lowercase snake_case string representation.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ReuseResources => "reuse_resources",
            Self::DownloadResources => "download_resources",
        }
    }

    /// Returns the 1-based integer code matching upstream Python `DownloadMethod` (`1`, `2`, `3`).
    pub const fn as_code(&self) -> u8 {
        match self {
            Self::None => 1,
            Self::ReuseResources => 2,
            Self::DownloadResources => 3,
        }
    }

    /// Parses a 1-based integer code (`1`, `2`, `3`) into a [`DownloadMethod`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) for any code outside `1..=3`.
    pub fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(Self::None),
            2 => Ok(Self::ReuseResources),
            3 => Ok(Self::DownloadResources),
            other => Err(StanzaError::resource(format!(
                "unknown download method code {other}; expected 1 (none), 2 (reuse_resources), or 3 (download_resources)"
            ))),
        }
    }
}

impl fmt::Display for DownloadMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DownloadMethod {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "reuse_resources" => Ok(Self::ReuseResources),
            "download_resources" => Ok(Self::DownloadResources),
            other => Err(StanzaError::resource(format!(
                "unknown download method '{other}'; expected 'none', 'reuse_resources', or 'download_resources'"
            ))),
        }
    }
}

/// Injectable configuration isolating local model directory, manifest hosting URL, version, and model URL template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ResourceConfig {
    model_dir: PathBuf,
    resources_url: String,
    resources_version: String,
    model_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    resources_branch: Option<String>,
}

impl ResourceConfig {
    /// Creates a configuration targeting `model_dir` with default hosting URLs and baseline resources version.
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            resources_url: DEFAULT_RESOURCES_URL.to_owned(),
            resources_version: RESOURCES_VERSION.to_owned(),
            model_url: DEFAULT_MODEL_URL.to_owned(),
            resources_branch: None,
        }
    }

    /// Resolves configuration from the current OS process environment and platform cache directory.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Environment`] (`E004`) if `STANZA_RESOURCES_DIR`, `STANZA_RESOURCES_URL`,
    /// `STANZA_RESOURCES_VERSION`, or `STANZA_MODEL_URL` is set to an empty or whitespace-only string,
    /// or if the platform cache directory cannot be determined when `STANZA_RESOURCES_DIR` is unset.
    pub fn from_env() -> Result<Self> {
        let model_dir = default_resources_dir()?;
        Self::resolve_additional_env(model_dir, |var| std::env::var(var).ok())
    }

    /// Pure configuration resolver taking an injected environment lookup closure and optional cache root.
    ///
    /// Delegates `model_dir` resolution to [`stanza_resf_infra::paths::resolve_resources_dir`] and enforces
    /// the same non-empty validation on `STANZA_RESOURCES_URL`, `STANZA_RESOURCES_VERSION`, and
    /// `STANZA_MODEL_URL`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Environment`] (`E004`) if any configured environment variable is empty
    /// or whitespace-only, or if `STANZA_RESOURCES_DIR` is unset and `default_cache_dir` is `None`.
    pub fn resolve_with_env<F>(get_env: F, default_cache_dir: Option<&Path>) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let model_dir = resolve_resources_dir(&get_env, default_cache_dir)?;
        Self::resolve_additional_env(model_dir, get_env)
    }

    fn resolve_additional_env<F>(model_dir: PathBuf, get_env: F) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let resources_url = read_optional_env(&get_env, ENV_RESOURCES_URL, DEFAULT_RESOURCES_URL)?;
        let resources_version =
            read_optional_env(&get_env, ENV_RESOURCES_VERSION, RESOURCES_VERSION)?;
        let model_url = read_optional_env(&get_env, ENV_MODEL_URL, DEFAULT_MODEL_URL)?;

        Ok(Self {
            model_dir,
            resources_url,
            resources_version,
            model_url,
            resources_branch: None,
        })
    }

    /// Overrides the local model cache root directory.
    pub fn with_model_dir(mut self, model_dir: impl Into<PathBuf>) -> Self {
        self.model_dir = model_dir.into();
        self
    }

    /// Overrides the base URL (or short alias `"stanford"` / `"stanfordnlp"`) for resource manifests.
    pub fn with_resources_url(mut self, resources_url: impl Into<String>) -> Self {
        self.resources_url = resources_url.into();
        self
    }

    /// Overrides the Stanza resources manifest version string.
    pub fn with_resources_version(mut self, resources_version: impl Into<String>) -> Self {
        self.resources_version = resources_version.into();
        self
    }

    /// Overrides the model URL template (`"default"` delegates to the manifest's `url` field).
    pub fn with_model_url(mut self, model_url: impl Into<String>) -> Self {
        self.model_url = model_url.into();
        self
    }

    /// Sets an optional Git branch name on `stanfordnlp/stanza-resources` used when `resources_url`
    /// remains at [`DEFAULT_RESOURCES_URL`].
    pub fn with_resources_branch(mut self, branch: impl Into<String>) -> Self {
        self.resources_branch = Some(branch.into());
        self
    }

    /// Returns the local model cache root directory.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Returns the configured base resources URL or short alias.
    pub fn resources_url(&self) -> &str {
        &self.resources_url
    }

    /// Returns the configured resources manifest version string.
    pub fn resources_version(&self) -> &str {
        &self.resources_version
    }

    /// Returns the configured model URL template or `"default"`.
    pub fn model_url(&self) -> &str {
        &self.model_url
    }

    /// Returns the optional Git branch override for the default GitHub resources repository.
    pub fn resources_branch(&self) -> Option<&str> {
        self.resources_branch.as_deref()
    }

    // DD:DQ-59 — Implements pure URL alias/branch resolution and model URL template expansion.
    /// Purely assembles the full remote URL for `resources_<resources_version>.json`.
    ///
    /// Mirrors upstream `download_resources_json` rules:
    /// - When `resources_url` equals [`DEFAULT_RESOURCES_URL`] and `resources_branch` is set,
    ///   replaces the base with [`STANZA_RESOURCES_GITHUB`] + branch.
    /// - Expands short aliases `"stanford"` and `"stanfordnlp"` (case-insensitive) to
    ///   [`STANFORDNLP_RESOURCES_URL`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if `resources_url`, `resources_version`, or an
    /// explicit `resources_branch` is empty or whitespace-only.
    pub fn resolve_resources_json_url(&self) -> Result<String> {
        let mut base = self.resources_url.trim().to_owned();
        if base.is_empty() {
            return Err(StanzaError::resource("resources_url must not be empty"));
        }

        let version = self.resources_version.trim();
        if version.is_empty() {
            return Err(StanzaError::resource("resources_version must not be empty"));
        }

        if base == DEFAULT_RESOURCES_URL
            && let Some(raw_branch) = &self.resources_branch
        {
            let branch = raw_branch.trim().trim_matches('/');
            if branch.is_empty() {
                return Err(StanzaError::resource("resources_branch must not be empty"));
            }
            base = format!("{STANZA_RESOURCES_GITHUB}{branch}");
        }

        if base.eq_ignore_ascii_case("stanford") || base.eq_ignore_ascii_case("stanfordnlp") {
            base = STANFORDNLP_RESOURCES_URL.to_owned();
        }

        let trimmed_base = base.trim_end_matches('/');
        Ok(format!("{trimmed_base}/resources_{version}.json"))
    }

    /// Purely expands the model download URL for a specific language and relative filename
    /// (such as `"default.zip"` or `"pos/ewt.pt"`).
    ///
    /// When `self.model_url()` is `"default"` (case-insensitive), uses `manifest_url_template`;
    /// otherwise uses `self.model_url()`. Replaces `{resources_version}`, `{lang}`, and `{filename}`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if the selected template, `resources_version`,
    /// `lang`, or `filename` is empty or whitespace-only.
    pub fn expand_model_url(
        &self,
        manifest_url_template: &str,
        lang: &str,
        filename: &str,
    ) -> Result<String> {
        let configured = self.model_url.trim();
        let template = if configured.eq_ignore_ascii_case(DEFAULT_MODEL_URL) {
            manifest_url_template.trim()
        } else {
            configured
        };
        if template.is_empty() {
            return Err(StanzaError::resource(
                "model URL template must not be empty",
            ));
        }

        let version = self.resources_version.trim();
        if version.is_empty() {
            return Err(StanzaError::resource("resources_version must not be empty"));
        }

        let lang_trimmed = lang.trim();
        if lang_trimmed.is_empty() {
            return Err(StanzaError::resource(
                "language code for model URL expansion must not be empty",
            ));
        }

        let file_trimmed = filename.trim();
        if file_trimmed.is_empty() {
            return Err(StanzaError::resource(
                "filename for model URL expansion must not be empty",
            ));
        }

        Ok(template
            .replace("{resources_version}", version)
            .replace("{lang}", lang_trimmed)
            .replace("{filename}", file_trimmed))
    }
}

fn read_optional_env<F>(get_env: &F, var: &str, default_value: &str) -> Result<String>
where
    F: Fn(&str) -> Option<String>,
{
    match get_env(var) {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(StanzaError::environment(
                    var,
                    "environment variable is set but empty or whitespace-only",
                ));
            }
            Ok(trimmed.to_owned())
        }
        None => Ok(default_value.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_infra::paths::ENV_RESOURCES_DIR;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn config_types_are_send_and_sync() {
        assert_send_sync::<DownloadMethod>();
        assert_send_sync::<ResourceConfig>();
    }

    #[test]
    fn download_method_default_display_parse_and_codes() {
        assert_eq!(DownloadMethod::default(), DownloadMethod::DownloadResources);

        let cases = [
            (DownloadMethod::None, "none", 1u8),
            (DownloadMethod::ReuseResources, "reuse_resources", 2u8),
            (DownloadMethod::DownloadResources, "download_resources", 3u8),
        ];

        for (method, text, code) in cases {
            assert_eq!(method.as_str(), text);
            assert_eq!(method.to_string(), text);
            assert_eq!(method.as_code(), code);
            assert_eq!(DownloadMethod::from_code(code).unwrap(), method);
            assert_eq!(text.parse::<DownloadMethod>().unwrap(), method);
            assert_eq!(
                format!("  {}  ", text.to_ascii_uppercase())
                    .parse::<DownloadMethod>()
                    .unwrap(),
                method
            );

            let json = stanza_resf_infra::serde::to_json_string_pretty(&method).unwrap();
            assert_eq!(json, format!("\"{text}\""));
            let roundtrip: DownloadMethod = stanza_resf_infra::serde::from_json_str(&json).unwrap();
            assert_eq!(roundtrip, method);
        }

        assert_eq!(
            "unknown".parse::<DownloadMethod>().unwrap_err().code(),
            "E201"
        );
        assert_eq!("".parse::<DownloadMethod>().unwrap_err().code(), "E201");
        assert_eq!(DownloadMethod::from_code(0).unwrap_err().code(), "E201");
        assert_eq!(DownloadMethod::from_code(4).unwrap_err().code(), "E201");
    }

    #[test]
    fn resolve_with_env_uses_defaults_and_overrides() {
        let cache_root = Path::new("/tmp/stanza-cache");
        let cfg = ResourceConfig::resolve_with_env(|_| None, Some(cache_root)).unwrap();
        assert_eq!(cfg.resources_url(), DEFAULT_RESOURCES_URL);
        assert_eq!(cfg.resources_version(), RESOURCES_VERSION);
        assert_eq!(cfg.model_url(), DEFAULT_MODEL_URL);
        assert!(cfg.model_dir().ends_with("resources"));

        let custom = ResourceConfig::resolve_with_env(
            |key| match key {
                ENV_RESOURCES_DIR => Some(" /opt/stanza/models ".to_owned()),
                ENV_RESOURCES_URL => Some(" https://mirror.example.org/resources ".to_owned()),
                ENV_RESOURCES_VERSION => Some(" 1.15.0 ".to_owned()),
                ENV_MODEL_URL => Some(" https://mirror.example.org/{lang}/{filename} ".to_owned()),
                _ => None,
            },
            None,
        )
        .unwrap();
        assert_eq!(custom.model_dir(), Path::new("/opt/stanza/models"));
        assert_eq!(
            custom.resources_url(),
            "https://mirror.example.org/resources"
        );
        assert_eq!(custom.resources_version(), "1.15.0");
        assert_eq!(
            custom.model_url(),
            "https://mirror.example.org/{lang}/{filename}"
        );
    }

    #[test]
    fn resolve_with_env_rejects_empty_or_whitespace_vars() {
        let cache_root = Path::new("/tmp/stanza-cache");
        for var in [
            ENV_RESOURCES_DIR,
            ENV_RESOURCES_URL,
            ENV_RESOURCES_VERSION,
            ENV_MODEL_URL,
        ] {
            for bad in ["", "   ", "\t\n"] {
                let err = ResourceConfig::resolve_with_env(
                    |key| {
                        if key == var {
                            Some(bad.to_owned())
                        } else {
                            None
                        }
                    },
                    Some(cache_root),
                )
                .unwrap_err();
                assert_eq!(err.code(), "E004", "expected E004 for {var}={bad:?}");
            }
        }
    }

    #[test]
    fn pure_url_assembly_handles_aliases_branches_and_templates() {
        let cfg = ResourceConfig::new("/tmp/models");
        assert_eq!(
            cfg.resolve_resources_json_url().unwrap(),
            "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.15.0.json"
        );

        let dev_branch = cfg.clone().with_resources_branch("dev");
        assert_eq!(
            dev_branch.resolve_resources_json_url().unwrap(),
            "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/dev/resources_1.15.0.json"
        );

        for alias in ["stanford", "STANFORD", "stanfordnlp", "StanfordNLP"] {
            let aliased = cfg.clone().with_resources_url(alias);
            assert_eq!(
                aliased.resolve_resources_json_url().unwrap(),
                "https://nlp.stanford.edu/software/stanza/stanza-resources/resources_1.15.0.json"
            );
        }

        let custom_with_branch = cfg
            .clone()
            .with_resources_url("https://custom.example.org/res/")
            .with_resources_branch("dev");
        assert_eq!(
            custom_with_branch.resolve_resources_json_url().unwrap(),
            "https://custom.example.org/res/resources_1.15.0.json"
        );

        let manifest_tpl = "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}";
        assert_eq!(
            cfg.expand_model_url(manifest_tpl, "en", "default.zip")
                .unwrap(),
            "https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.15.0/models/default.zip"
        );

        let overridden = cfg
            .clone()
            .with_model_url("https://cdn.example.org/{resources_version}/{lang}/{filename}");
        assert_eq!(
            overridden
                .expand_model_url(manifest_tpl, "ko", "pos/kaist.pt")
                .unwrap(),
            "https://cdn.example.org/1.15.0/ko/pos/kaist.pt"
        );

        assert_eq!(
            cfg.clone()
                .with_resources_url("   ")
                .resolve_resources_json_url()
                .unwrap_err()
                .code(),
            "E201"
        );
        assert_eq!(
            cfg.expand_model_url("", "en", "default.zip")
                .unwrap_err()
                .code(),
            "E201"
        );
    }

    #[test]
    fn pretrain_names_match_upstream() {
        assert_eq!(
            PRETRAIN_NAMES,
            &["pretrain", "forward_charlm", "backward_charlm"]
        );
    }
}
