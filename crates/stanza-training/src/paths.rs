//! Training and dataset workspace path resolution matching Stanford Stanza `default_paths.py`.
//!
//! Models all 24 canonical environment variables from `stanza/utils/default_paths.py` behind a
//! strongly typed [`TrainingPaths`] struct with pure environment-injected resolution, strict
//! rejection of empty or whitespace-only overrides (`E004`), TOML/JSON configuration loading, and
//! deterministic builders.

// DD:DQ-14 — Separates pure environment-injected resolution from process environment reads.
// DD:DQ-17 — Implements the 24 training and dataset working paths delegated from layer-1.
// DD:DQ-200 — Exposes no external concrete types and maintains Send + Sync semantics.
// DD:DQ-201 — Models default_paths.py 24-path contract with DATA_ROOT inheritance and E004 strictness.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

/// Environment variable for the processed training data root (default: `"data"`).
pub const ENV_DATA_ROOT: &str = "DATA_ROOT";
/// Environment variable for tokenizer training data (default: `<DATA_ROOT>/tokenize`).
pub const ENV_TOKENIZE_DATA_DIR: &str = "TOKENIZE_DATA_DIR";
/// Environment variable for MWT expander training data (default: `<DATA_ROOT>/mwt`).
pub const ENV_MWT_DATA_DIR: &str = "MWT_DATA_DIR";
/// Environment variable for lemmatizer training data (default: `<DATA_ROOT>/lemma`).
pub const ENV_LEMMA_DATA_DIR: &str = "LEMMA_DATA_DIR";
/// Environment variable for POS/morphological tagger training data (default: `<DATA_ROOT>/pos`).
pub const ENV_POS_DATA_DIR: &str = "POS_DATA_DIR";
/// Environment variable for dependency parser training data (default: `<DATA_ROOT>/depparse`).
pub const ENV_DEPPARSE_DATA_DIR: &str = "DEPPARSE_DATA_DIR";
/// Environment variable for end-to-end evaluation data (default: `<DATA_ROOT>/ete`).
pub const ENV_ETE_DATA_DIR: &str = "ETE_DATA_DIR";
/// Environment variable for NER training data (default: `<DATA_ROOT>/ner`).
pub const ENV_NER_DATA_DIR: &str = "NER_DATA_DIR";
/// Environment variable for character language model training data (default: `<DATA_ROOT>/charlm`).
pub const ENV_CHARLM_DATA_DIR: &str = "CHARLM_DATA_DIR";
/// Environment variable for sentiment/text classifier training data (default: `<DATA_ROOT>/sentiment`).
pub const ENV_SENTIMENT_DATA_DIR: &str = "SENTIMENT_DATA_DIR";
/// Environment variable for constituency parser training data (default: `<DATA_ROOT>/constituency`).
pub const ENV_CONSTITUENCY_DATA_DIR: &str = "CONSTITUENCY_DATA_DIR";
/// Environment variable for coreference resolver training data (default: `<DATA_ROOT>/coref`).
pub const ENV_COREF_DATA_DIR: &str = "COREF_DATA_DIR";
/// Environment variable for lemma classifier training data (default: `<DATA_ROOT>/lemma_classifier`).
pub const ENV_LEMMA_CLASSIFIER_DATA_DIR: &str = "LEMMA_CLASSIFIER_DATA_DIR";
/// Environment variable for external word vector directory (default: `"extern_data/wordvec"`).
pub const ENV_WORDVEC_DIR: &str = "WORDVEC_DIR";
/// Environment variable for external Universal Dependencies treebank base (default: `"extern_data/ud2/ud-treebanks-v2.18"`).
pub const ENV_UDBASE: &str = "UDBASE";
/// Environment variable for external Universal Dependencies git mirror (default: `"extern_data/ud2/git"`).
pub const ENV_UDBASE_GIT: &str = "UDBASE_GIT";
/// Environment variable for external NER corpora base (default: `"extern_data/ner"`).
pub const ENV_NERBASE: &str = "NERBASE";
/// Environment variable for external constituency treebank base (default: `"extern_data/constituency"`).
pub const ENV_CONSTITUENCY_BASE: &str = "CONSTITUENCY_BASE";
/// Environment variable for external sentiment corpora base (default: `"extern_data/sentiment"`).
pub const ENV_SENTIMENT_BASE: &str = "SENTIMENT_BASE";
/// Environment variable for external coreference corpora base (default: `"extern_data/coref"`).
pub const ENV_COREF_BASE: &str = "COREF_BASE";
/// Environment variable for handparsed treebank repository (default: `"extern_data/handparsed-treebank"`).
pub const ENV_HANDPARSED_DIR: &str = "HANDPARSED_DIR";
/// Environment variable for biomedical UD corpora (default: `"extern_data/bio"`).
pub const ENV_BIO_UD_DIR: &str = "BIO_UD_DIR";
/// Environment variable for external lemma dictionaries (default: `"extern_data/dictionary"`).
pub const ENV_DICTIONARY_DIR: &str = "DICTIONARY_DIR";
/// Environment variable for general external data root (default: `"extern_data"`).
pub const ENV_STANZA_EXTERN_DIR: &str = "STANZA_EXTERN_DIR";

/// Ordered inventory of all 24 canonical environment variable names from `default_paths.py`.
pub const ALL_TRAINING_PATH_ENV_VARS: [&str; 24] = [
    ENV_DATA_ROOT,
    ENV_TOKENIZE_DATA_DIR,
    ENV_MWT_DATA_DIR,
    ENV_LEMMA_DATA_DIR,
    ENV_POS_DATA_DIR,
    ENV_DEPPARSE_DATA_DIR,
    ENV_ETE_DATA_DIR,
    ENV_NER_DATA_DIR,
    ENV_CHARLM_DATA_DIR,
    ENV_SENTIMENT_DATA_DIR,
    ENV_CONSTITUENCY_DATA_DIR,
    ENV_COREF_DATA_DIR,
    ENV_LEMMA_CLASSIFIER_DATA_DIR,
    ENV_WORDVEC_DIR,
    ENV_UDBASE,
    ENV_UDBASE_GIT,
    ENV_NERBASE,
    ENV_CONSTITUENCY_BASE,
    ENV_SENTIMENT_BASE,
    ENV_COREF_BASE,
    ENV_HANDPARSED_DIR,
    ENV_BIO_UD_DIR,
    ENV_DICTIONARY_DIR,
    ENV_STANZA_EXTERN_DIR,
];

const DEFAULT_DATA_ROOT: &str = "data";
const DEFAULT_WORDVEC_DIR: &str = "extern_data/wordvec";
const DEFAULT_UDBASE: &str = "extern_data/ud2/ud-treebanks-v2.18";
const DEFAULT_UDBASE_GIT: &str = "extern_data/ud2/git";
const DEFAULT_NERBASE: &str = "extern_data/ner";
const DEFAULT_CONSTITUENCY_BASE: &str = "extern_data/constituency";
const DEFAULT_SENTIMENT_BASE: &str = "extern_data/sentiment";
const DEFAULT_COREF_BASE: &str = "extern_data/coref";
const DEFAULT_HANDPARSED_DIR: &str = "extern_data/handparsed-treebank";
const DEFAULT_BIO_UD_DIR: &str = "extern_data/bio";
const DEFAULT_DICTIONARY_DIR: &str = "extern_data/dictionary";
const DEFAULT_STANZA_EXTERN_DIR: &str = "extern_data";

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to TrainingPaths.
/// Strongly typed workspace paths for all 24 Stanza training and dataset directories.
///
/// # Errors
///
/// Resolution returns [`StanzaError::Environment`] (`E004`) if any overridden environment
/// variable is set to an empty or whitespace-only string.
///
/// # Thread Safety
///
/// `TrainingPaths` is `Clone + Send + Sync + Serialize + Deserialize`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Mirrors `stanza.utils.default_paths.get_default_paths` while supporting pure lookup closures
/// via [`TrainingPaths::resolve_with_env`] without mutating global process state.
///
/// # Examples
///
/// ```rust
/// use std::path::PathBuf;
/// use stanza_resf_training::TrainingPaths;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let paths = TrainingPaths::resolve_with_env(|key| {
///     (key == "DATA_ROOT").then(|| "/tmp/stanza-data".to_string())
/// })?;
/// assert_eq!(paths.data_root, PathBuf::from("/tmp/stanza-data"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrainingPaths {
    /// Root directory for processed training datasets (`DATA_ROOT`).
    pub data_root: PathBuf,
    /// Tokenizer training data directory (`TOKENIZE_DATA_DIR`).
    pub tokenize_data_dir: PathBuf,
    /// MWT expander training data directory (`MWT_DATA_DIR`).
    pub mwt_data_dir: PathBuf,
    /// Lemmatizer training data directory (`LEMMA_DATA_DIR`).
    pub lemma_data_dir: PathBuf,
    /// POS tagger training data directory (`POS_DATA_DIR`).
    pub pos_data_dir: PathBuf,
    /// Dependency parser training data directory (`DEPPARSE_DATA_DIR`).
    pub depparse_data_dir: PathBuf,
    /// End-to-end evaluation data directory (`ETE_DATA_DIR`).
    pub ete_data_dir: PathBuf,
    /// NER training data directory (`NER_DATA_DIR`).
    pub ner_data_dir: PathBuf,
    /// CharLM training data directory (`CHARLM_DATA_DIR`).
    pub charlm_data_dir: PathBuf,
    /// Sentiment/text classifier training data directory (`SENTIMENT_DATA_DIR`).
    pub sentiment_data_dir: PathBuf,
    /// Constituency parser training data directory (`CONSTITUENCY_DATA_DIR`).
    pub constituency_data_dir: PathBuf,
    /// Coreference resolver training data directory (`COREF_DATA_DIR`).
    pub coref_data_dir: PathBuf,
    /// Lemma classifier training data directory (`LEMMA_CLASSIFIER_DATA_DIR`).
    pub lemma_classifier_data_dir: PathBuf,
    /// External word vectors directory (`WORDVEC_DIR`).
    pub wordvec_dir: PathBuf,
    /// External UD treebanks directory (`UDBASE`).
    pub udbase: PathBuf,
    /// External UD git mirror directory (`UDBASE_GIT`).
    pub udbase_git: PathBuf,
    /// External NER corpora directory (`NERBASE`).
    pub nerbase: PathBuf,
    /// External constituency corpora directory (`CONSTITUENCY_BASE`).
    pub constituency_base: PathBuf,
    /// External sentiment corpora directory (`SENTIMENT_BASE`).
    pub sentiment_base: PathBuf,
    /// External coreference corpora directory (`COREF_BASE`).
    pub coref_base: PathBuf,
    /// Handparsed treebank directory (`HANDPARSED_DIR`).
    pub handparsed_dir: PathBuf,
    /// Biomedical UD corpora directory (`BIO_UD_DIR`).
    pub bio_ud_dir: PathBuf,
    /// External lemma dictionary directory (`DICTIONARY_DIR`).
    pub dictionary_dir: PathBuf,
    /// General external data root directory (`STANZA_EXTERN_DIR`).
    pub stanza_extern_dir: PathBuf,
}

impl Default for TrainingPaths {
    fn default() -> Self {
        Self::from_data_root(DEFAULT_DATA_ROOT)
    }
}

impl TrainingPaths {
    /// Creates [`TrainingPaths`] populated with Stanford Stanza `default_paths.py` defaults.
    pub fn defaults() -> Self {
        Self::default()
    }

    /// Creates [`TrainingPaths`] deriving all 12 `*_DATA_DIR` entries from `data_root` while
    /// keeping the 11 external dataset paths at their canonical `"extern_data/..."` defaults.
    pub fn from_data_root(data_root: impl Into<PathBuf>) -> Self {
        let root = data_root.into();
        Self {
            tokenize_data_dir: root.join("tokenize"),
            mwt_data_dir: root.join("mwt"),
            lemma_data_dir: root.join("lemma"),
            pos_data_dir: root.join("pos"),
            depparse_data_dir: root.join("depparse"),
            ete_data_dir: root.join("ete"),
            ner_data_dir: root.join("ner"),
            charlm_data_dir: root.join("charlm"),
            sentiment_data_dir: root.join("sentiment"),
            constituency_data_dir: root.join("constituency"),
            coref_data_dir: root.join("coref"),
            lemma_classifier_data_dir: root.join("lemma_classifier"),
            data_root: root,
            wordvec_dir: PathBuf::from(DEFAULT_WORDVEC_DIR),
            udbase: PathBuf::from(DEFAULT_UDBASE),
            udbase_git: PathBuf::from(DEFAULT_UDBASE_GIT),
            nerbase: PathBuf::from(DEFAULT_NERBASE),
            constituency_base: PathBuf::from(DEFAULT_CONSTITUENCY_BASE),
            sentiment_base: PathBuf::from(DEFAULT_SENTIMENT_BASE),
            coref_base: PathBuf::from(DEFAULT_COREF_BASE),
            handparsed_dir: PathBuf::from(DEFAULT_HANDPARSED_DIR),
            bio_ud_dir: PathBuf::from(DEFAULT_BIO_UD_DIR),
            dictionary_dir: PathBuf::from(DEFAULT_DICTIONARY_DIR),
            stanza_extern_dir: PathBuf::from(DEFAULT_STANZA_EXTERN_DIR),
        }
    }

    /// Resolves all 24 training and dataset paths from an injected environment lookup closure.
    ///
    /// Mirrors `stanza/utils/default_paths.py`:
    /// - `DATA_ROOT` overrides propagate to the 12 `*_DATA_DIR` defaults when their individual
    ///   environment variables are unset.
    /// - The 11 external data paths retain literal `"extern_data/..."` defaults unless overridden
    ///   by their own environment variables.
    /// - Any set environment variable that is empty or whitespace-only fails immediately with
    ///   [`StanzaError::Environment`] (`E004`) instead of silently falling back.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Environment`] (`E004`) if any of the 24 environment variables is
    /// present with an empty or whitespace-only value.
    pub fn resolve_with_env<F>(get_env: F) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        // DD:DQ-201 — Validates DATA_ROOT first and propagates it strictly to the 12 *_DATA_DIR defaults.
        let data_root =
            read_env_path_or(&get_env, ENV_DATA_ROOT, PathBuf::from(DEFAULT_DATA_ROOT))?;
        let base = Self::from_data_root(data_root);

        Ok(Self {
            data_root: base.data_root,
            tokenize_data_dir: read_env_path_or(
                &get_env,
                ENV_TOKENIZE_DATA_DIR,
                base.tokenize_data_dir,
            )?,
            mwt_data_dir: read_env_path_or(&get_env, ENV_MWT_DATA_DIR, base.mwt_data_dir)?,
            lemma_data_dir: read_env_path_or(&get_env, ENV_LEMMA_DATA_DIR, base.lemma_data_dir)?,
            pos_data_dir: read_env_path_or(&get_env, ENV_POS_DATA_DIR, base.pos_data_dir)?,
            depparse_data_dir: read_env_path_or(
                &get_env,
                ENV_DEPPARSE_DATA_DIR,
                base.depparse_data_dir,
            )?,
            ete_data_dir: read_env_path_or(&get_env, ENV_ETE_DATA_DIR, base.ete_data_dir)?,
            ner_data_dir: read_env_path_or(&get_env, ENV_NER_DATA_DIR, base.ner_data_dir)?,
            charlm_data_dir: read_env_path_or(&get_env, ENV_CHARLM_DATA_DIR, base.charlm_data_dir)?,
            sentiment_data_dir: read_env_path_or(
                &get_env,
                ENV_SENTIMENT_DATA_DIR,
                base.sentiment_data_dir,
            )?,
            constituency_data_dir: read_env_path_or(
                &get_env,
                ENV_CONSTITUENCY_DATA_DIR,
                base.constituency_data_dir,
            )?,
            coref_data_dir: read_env_path_or(&get_env, ENV_COREF_DATA_DIR, base.coref_data_dir)?,
            lemma_classifier_data_dir: read_env_path_or(
                &get_env,
                ENV_LEMMA_CLASSIFIER_DATA_DIR,
                base.lemma_classifier_data_dir,
            )?,
            wordvec_dir: read_env_path_or(&get_env, ENV_WORDVEC_DIR, base.wordvec_dir)?,
            udbase: read_env_path_or(&get_env, ENV_UDBASE, base.udbase)?,
            udbase_git: read_env_path_or(&get_env, ENV_UDBASE_GIT, base.udbase_git)?,
            nerbase: read_env_path_or(&get_env, ENV_NERBASE, base.nerbase)?,
            constituency_base: read_env_path_or(
                &get_env,
                ENV_CONSTITUENCY_BASE,
                base.constituency_base,
            )?,
            sentiment_base: read_env_path_or(&get_env, ENV_SENTIMENT_BASE, base.sentiment_base)?,
            coref_base: read_env_path_or(&get_env, ENV_COREF_BASE, base.coref_base)?,
            handparsed_dir: read_env_path_or(&get_env, ENV_HANDPARSED_DIR, base.handparsed_dir)?,
            bio_ud_dir: read_env_path_or(&get_env, ENV_BIO_UD_DIR, base.bio_ud_dir)?,
            dictionary_dir: read_env_path_or(&get_env, ENV_DICTIONARY_DIR, base.dictionary_dir)?,
            stanza_extern_dir: read_env_path_or(
                &get_env,
                ENV_STANZA_EXTERN_DIR,
                base.stanza_extern_dir,
            )?,
        })
    }

    /// Resolves all 24 training paths from the current process environment.
    ///
    /// # Errors
    ///
    /// Propagates [`StanzaError::Environment`] (`E004`) from [`Self::resolve_with_env`].
    pub fn from_env() -> Result<Self> {
        Self::resolve_with_env(|var| std::env::var(var).ok())
    }

    /// Parses [`TrainingPaths`] from a TOML string, filling omitted fields from defaults.
    ///
    /// Accepts either `snake_case` field names (e.g. `data_root`) or canonical `UPPER_SNAKE_CASE`
    /// environment variable keys (e.g. `DATA_ROOT`).
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Serialization`] (`E002`) on invalid TOML or unknown keys, or
    /// [`StanzaError::Config`] (`E005`) if any configured path value is empty or whitespace-only.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let partial: PartialTrainingPaths = stanza_resf_infra::serde::from_toml_str(input)?;
        partial.into_paths()
    }

    /// Loads [`TrainingPaths`] from a TOML file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Io`] (`E001`), [`StanzaError::Serialization`] (`E002`), or
    /// [`StanzaError::Config`] (`E005`).
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let partial: PartialTrainingPaths = stanza_resf_infra::serde::read_toml(path.as_ref())?;
        partial.into_paths()
    }

    /// Parses [`TrainingPaths`] from a JSON string, filling omitted fields from defaults.
    ///
    /// Accepts either `snake_case` field names or canonical `UPPER_SNAKE_CASE` environment keys.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Serialization`] (`E002`) on invalid JSON or unknown keys, or
    /// [`StanzaError::Config`] (`E005`) if any configured path value is empty or whitespace-only.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let partial: PartialTrainingPaths = stanza_resf_infra::serde::from_json_str(input)?;
        partial.into_paths()
    }

    /// Loads [`TrainingPaths`] from a JSON file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Io`] (`E001`), [`StanzaError::Serialization`] (`E002`), or
    /// [`StanzaError::Config`] (`E005`).
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let partial: PartialTrainingPaths = stanza_resf_infra::serde::read_json(path.as_ref())?;
        partial.into_paths()
    }

    /// Exports all 24 paths keyed by their canonical `default_paths.py` environment variable names
    /// in deterministic sorted order.
    pub fn to_env_map(&self) -> BTreeMap<String, PathBuf> {
        let mut map = BTreeMap::new();
        map.insert(ENV_DATA_ROOT.to_string(), self.data_root.clone());
        map.insert(
            ENV_TOKENIZE_DATA_DIR.to_string(),
            self.tokenize_data_dir.clone(),
        );
        map.insert(ENV_MWT_DATA_DIR.to_string(), self.mwt_data_dir.clone());
        map.insert(ENV_LEMMA_DATA_DIR.to_string(), self.lemma_data_dir.clone());
        map.insert(ENV_POS_DATA_DIR.to_string(), self.pos_data_dir.clone());
        map.insert(
            ENV_DEPPARSE_DATA_DIR.to_string(),
            self.depparse_data_dir.clone(),
        );
        map.insert(ENV_ETE_DATA_DIR.to_string(), self.ete_data_dir.clone());
        map.insert(ENV_NER_DATA_DIR.to_string(), self.ner_data_dir.clone());
        map.insert(
            ENV_CHARLM_DATA_DIR.to_string(),
            self.charlm_data_dir.clone(),
        );
        map.insert(
            ENV_SENTIMENT_DATA_DIR.to_string(),
            self.sentiment_data_dir.clone(),
        );
        map.insert(
            ENV_CONSTITUENCY_DATA_DIR.to_string(),
            self.constituency_data_dir.clone(),
        );
        map.insert(ENV_COREF_DATA_DIR.to_string(), self.coref_data_dir.clone());
        map.insert(
            ENV_LEMMA_CLASSIFIER_DATA_DIR.to_string(),
            self.lemma_classifier_data_dir.clone(),
        );
        map.insert(ENV_WORDVEC_DIR.to_string(), self.wordvec_dir.clone());
        map.insert(ENV_UDBASE.to_string(), self.udbase.clone());
        map.insert(ENV_UDBASE_GIT.to_string(), self.udbase_git.clone());
        map.insert(ENV_NERBASE.to_string(), self.nerbase.clone());
        map.insert(
            ENV_CONSTITUENCY_BASE.to_string(),
            self.constituency_base.clone(),
        );
        map.insert(ENV_SENTIMENT_BASE.to_string(), self.sentiment_base.clone());
        map.insert(ENV_COREF_BASE.to_string(), self.coref_base.clone());
        map.insert(ENV_HANDPARSED_DIR.to_string(), self.handparsed_dir.clone());
        map.insert(ENV_BIO_UD_DIR.to_string(), self.bio_ud_dir.clone());
        map.insert(ENV_DICTIONARY_DIR.to_string(), self.dictionary_dir.clone());
        map.insert(
            ENV_STANZA_EXTERN_DIR.to_string(),
            self.stanza_extern_dir.clone(),
        );
        map
    }

    /// Overrides `data_root` without modifying already-set individual data directories.
    pub fn with_data_root(mut self, path: impl Into<PathBuf>) -> Self {
        self.data_root = path.into();
        self
    }

    /// Overrides `tokenize_data_dir`.
    pub fn with_tokenize_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.tokenize_data_dir = path.into();
        self
    }

    /// Overrides `mwt_data_dir`.
    pub fn with_mwt_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.mwt_data_dir = path.into();
        self
    }

    /// Overrides `lemma_data_dir`.
    pub fn with_lemma_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.lemma_data_dir = path.into();
        self
    }

    /// Overrides `pos_data_dir`.
    pub fn with_pos_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.pos_data_dir = path.into();
        self
    }

    /// Overrides `depparse_data_dir`.
    pub fn with_depparse_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.depparse_data_dir = path.into();
        self
    }

    /// Overrides `ete_data_dir`.
    pub fn with_ete_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.ete_data_dir = path.into();
        self
    }

    /// Overrides `ner_data_dir`.
    pub fn with_ner_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.ner_data_dir = path.into();
        self
    }

    /// Overrides `charlm_data_dir`.
    pub fn with_charlm_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.charlm_data_dir = path.into();
        self
    }

    /// Overrides `sentiment_data_dir`.
    pub fn with_sentiment_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.sentiment_data_dir = path.into();
        self
    }

    /// Overrides `constituency_data_dir`.
    pub fn with_constituency_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.constituency_data_dir = path.into();
        self
    }

    /// Overrides `coref_data_dir`.
    pub fn with_coref_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.coref_data_dir = path.into();
        self
    }

    /// Overrides `lemma_classifier_data_dir`.
    pub fn with_lemma_classifier_data_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.lemma_classifier_data_dir = path.into();
        self
    }

    /// Overrides `wordvec_dir`.
    pub fn with_wordvec_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.wordvec_dir = path.into();
        self
    }

    /// Overrides `udbase`.
    pub fn with_udbase(mut self, path: impl Into<PathBuf>) -> Self {
        self.udbase = path.into();
        self
    }

    /// Overrides `udbase_git`.
    pub fn with_udbase_git(mut self, path: impl Into<PathBuf>) -> Self {
        self.udbase_git = path.into();
        self
    }

    /// Overrides `nerbase`.
    pub fn with_nerbase(mut self, path: impl Into<PathBuf>) -> Self {
        self.nerbase = path.into();
        self
    }

    /// Overrides `constituency_base`.
    pub fn with_constituency_base(mut self, path: impl Into<PathBuf>) -> Self {
        self.constituency_base = path.into();
        self
    }

    /// Overrides `sentiment_base`.
    pub fn with_sentiment_base(mut self, path: impl Into<PathBuf>) -> Self {
        self.sentiment_base = path.into();
        self
    }

    /// Overrides `coref_base`.
    pub fn with_coref_base(mut self, path: impl Into<PathBuf>) -> Self {
        self.coref_base = path.into();
        self
    }

    /// Overrides `handparsed_dir`.
    pub fn with_handparsed_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.handparsed_dir = path.into();
        self
    }

    /// Overrides `bio_ud_dir`.
    pub fn with_bio_ud_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.bio_ud_dir = path.into();
        self
    }

    /// Overrides `dictionary_dir`.
    pub fn with_dictionary_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.dictionary_dir = path.into();
        self
    }

    /// Overrides `stanza_extern_dir`.
    pub fn with_stanza_extern_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.stanza_extern_dir = path.into();
        self
    }
}

fn read_env_path_or<F>(get_env: &F, var: &str, default: PathBuf) -> Result<PathBuf>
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
            Ok(PathBuf::from(trimmed))
        }
        None => Ok(default),
    }
}

fn resolve_config_path(field: &str, raw: Option<String>, default: PathBuf) -> Result<PathBuf> {
    match raw {
        Some(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                return Err(StanzaError::config(format!(
                    "training path field '{field}' must not be empty or whitespace-only"
                )));
            }
            Ok(PathBuf::from(trimmed))
        }
        None => Ok(default),
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PartialTrainingPaths {
    #[serde(alias = "DATA_ROOT")]
    data_root: Option<String>,
    #[serde(alias = "TOKENIZE_DATA_DIR")]
    tokenize_data_dir: Option<String>,
    #[serde(alias = "MWT_DATA_DIR")]
    mwt_data_dir: Option<String>,
    #[serde(alias = "LEMMA_DATA_DIR")]
    lemma_data_dir: Option<String>,
    #[serde(alias = "POS_DATA_DIR")]
    pos_data_dir: Option<String>,
    #[serde(alias = "DEPPARSE_DATA_DIR")]
    depparse_data_dir: Option<String>,
    #[serde(alias = "ETE_DATA_DIR")]
    ete_data_dir: Option<String>,
    #[serde(alias = "NER_DATA_DIR")]
    ner_data_dir: Option<String>,
    #[serde(alias = "CHARLM_DATA_DIR")]
    charlm_data_dir: Option<String>,
    #[serde(alias = "SENTIMENT_DATA_DIR")]
    sentiment_data_dir: Option<String>,
    #[serde(alias = "CONSTITUENCY_DATA_DIR")]
    constituency_data_dir: Option<String>,
    #[serde(alias = "COREF_DATA_DIR")]
    coref_data_dir: Option<String>,
    #[serde(alias = "LEMMA_CLASSIFIER_DATA_DIR")]
    lemma_classifier_data_dir: Option<String>,
    #[serde(alias = "WORDVEC_DIR")]
    wordvec_dir: Option<String>,
    #[serde(alias = "UDBASE")]
    udbase: Option<String>,
    #[serde(alias = "UDBASE_GIT")]
    udbase_git: Option<String>,
    #[serde(alias = "NERBASE")]
    nerbase: Option<String>,
    #[serde(alias = "CONSTITUENCY_BASE")]
    constituency_base: Option<String>,
    #[serde(alias = "SENTIMENT_BASE")]
    sentiment_base: Option<String>,
    #[serde(alias = "COREF_BASE")]
    coref_base: Option<String>,
    #[serde(alias = "HANDPARSED_DIR")]
    handparsed_dir: Option<String>,
    #[serde(alias = "BIO_UD_DIR")]
    bio_ud_dir: Option<String>,
    #[serde(alias = "DICTIONARY_DIR")]
    dictionary_dir: Option<String>,
    #[serde(alias = "STANZA_EXTERN_DIR")]
    stanza_extern_dir: Option<String>,
}

impl PartialTrainingPaths {
    fn into_paths(self) -> Result<TrainingPaths> {
        let data_root = resolve_config_path(
            "data_root",
            self.data_root,
            PathBuf::from(DEFAULT_DATA_ROOT),
        )?;
        let base = TrainingPaths::from_data_root(data_root);
        Ok(TrainingPaths {
            data_root: base.data_root,
            tokenize_data_dir: resolve_config_path(
                "tokenize_data_dir",
                self.tokenize_data_dir,
                base.tokenize_data_dir,
            )?,
            mwt_data_dir: resolve_config_path(
                "mwt_data_dir",
                self.mwt_data_dir,
                base.mwt_data_dir,
            )?,
            lemma_data_dir: resolve_config_path(
                "lemma_data_dir",
                self.lemma_data_dir,
                base.lemma_data_dir,
            )?,
            pos_data_dir: resolve_config_path(
                "pos_data_dir",
                self.pos_data_dir,
                base.pos_data_dir,
            )?,
            depparse_data_dir: resolve_config_path(
                "depparse_data_dir",
                self.depparse_data_dir,
                base.depparse_data_dir,
            )?,
            ete_data_dir: resolve_config_path(
                "ete_data_dir",
                self.ete_data_dir,
                base.ete_data_dir,
            )?,
            ner_data_dir: resolve_config_path(
                "ner_data_dir",
                self.ner_data_dir,
                base.ner_data_dir,
            )?,
            charlm_data_dir: resolve_config_path(
                "charlm_data_dir",
                self.charlm_data_dir,
                base.charlm_data_dir,
            )?,
            sentiment_data_dir: resolve_config_path(
                "sentiment_data_dir",
                self.sentiment_data_dir,
                base.sentiment_data_dir,
            )?,
            constituency_data_dir: resolve_config_path(
                "constituency_data_dir",
                self.constituency_data_dir,
                base.constituency_data_dir,
            )?,
            coref_data_dir: resolve_config_path(
                "coref_data_dir",
                self.coref_data_dir,
                base.coref_data_dir,
            )?,
            lemma_classifier_data_dir: resolve_config_path(
                "lemma_classifier_data_dir",
                self.lemma_classifier_data_dir,
                base.lemma_classifier_data_dir,
            )?,
            wordvec_dir: resolve_config_path("wordvec_dir", self.wordvec_dir, base.wordvec_dir)?,
            udbase: resolve_config_path("udbase", self.udbase, base.udbase)?,
            udbase_git: resolve_config_path("udbase_git", self.udbase_git, base.udbase_git)?,
            nerbase: resolve_config_path("nerbase", self.nerbase, base.nerbase)?,
            constituency_base: resolve_config_path(
                "constituency_base",
                self.constituency_base,
                base.constituency_base,
            )?,
            sentiment_base: resolve_config_path(
                "sentiment_base",
                self.sentiment_base,
                base.sentiment_base,
            )?,
            coref_base: resolve_config_path("coref_base", self.coref_base, base.coref_base)?,
            handparsed_dir: resolve_config_path(
                "handparsed_dir",
                self.handparsed_dir,
                base.handparsed_dir,
            )?,
            bio_ud_dir: resolve_config_path("bio_ud_dir", self.bio_ud_dir, base.bio_ud_dir)?,
            dictionary_dir: resolve_config_path(
                "dictionary_dir",
                self.dictionary_dir,
                base.dictionary_dir,
            )?,
            stanza_extern_dir: resolve_config_path(
                "stanza_extern_dir",
                self.stanza_extern_dir,
                base.stanza_extern_dir,
            )?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-resf-training-paths-{label}-{}-{seq}",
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

    #[test]
    fn training_paths_is_send_and_sync() {
        assert_send_sync::<TrainingPaths>();
    }

    #[test]
    fn default_paths_match_all_24_stanza_entries() {
        let paths = TrainingPaths::resolve_with_env(|_| None).unwrap();
        let env_map = paths.to_env_map();
        assert_eq!(env_map.len(), 24);
        for key in ALL_TRAINING_PATH_ENV_VARS {
            assert!(env_map.contains_key(key), "missing key {key}");
        }

        assert_eq!(paths.data_root, PathBuf::from("data"));
        assert_eq!(paths.tokenize_data_dir, PathBuf::from("data/tokenize"));
        assert_eq!(paths.mwt_data_dir, PathBuf::from("data/mwt"));
        assert_eq!(paths.lemma_data_dir, PathBuf::from("data/lemma"));
        assert_eq!(paths.pos_data_dir, PathBuf::from("data/pos"));
        assert_eq!(paths.depparse_data_dir, PathBuf::from("data/depparse"));
        assert_eq!(paths.ete_data_dir, PathBuf::from("data/ete"));
        assert_eq!(paths.ner_data_dir, PathBuf::from("data/ner"));
        assert_eq!(paths.charlm_data_dir, PathBuf::from("data/charlm"));
        assert_eq!(paths.sentiment_data_dir, PathBuf::from("data/sentiment"));
        assert_eq!(
            paths.constituency_data_dir,
            PathBuf::from("data/constituency")
        );
        assert_eq!(paths.coref_data_dir, PathBuf::from("data/coref"));
        assert_eq!(
            paths.lemma_classifier_data_dir,
            PathBuf::from("data/lemma_classifier")
        );
        assert_eq!(paths.wordvec_dir, PathBuf::from("extern_data/wordvec"));
        assert_eq!(
            paths.udbase,
            PathBuf::from("extern_data/ud2/ud-treebanks-v2.18")
        );
        assert_eq!(paths.udbase_git, PathBuf::from("extern_data/ud2/git"));
        assert_eq!(paths.nerbase, PathBuf::from("extern_data/ner"));
        assert_eq!(
            paths.constituency_base,
            PathBuf::from("extern_data/constituency")
        );
        assert_eq!(paths.sentiment_base, PathBuf::from("extern_data/sentiment"));
        assert_eq!(paths.coref_base, PathBuf::from("extern_data/coref"));
        assert_eq!(
            paths.handparsed_dir,
            PathBuf::from("extern_data/handparsed-treebank")
        );
        assert_eq!(paths.bio_ud_dir, PathBuf::from("extern_data/bio"));
        assert_eq!(
            paths.dictionary_dir,
            PathBuf::from("extern_data/dictionary")
        );
        assert_eq!(paths.stanza_extern_dir, PathBuf::from("extern_data"));
    }

    #[test]
    fn data_root_propagates_to_data_dirs_while_extern_defaults_stay_literal() {
        let resolved = TrainingPaths::resolve_with_env(|key| match key {
            ENV_DATA_ROOT => Some("  /srv/stanza-data  ".to_string()),
            ENV_POS_DATA_DIR => Some("/override/pos".to_string()),
            ENV_STANZA_EXTERN_DIR => Some("/srv/extern".to_string()),
            ENV_UDBASE => Some("/srv/ud".to_string()),
            _ => None,
        })
        .unwrap();

        assert_eq!(resolved.data_root, PathBuf::from("/srv/stanza-data"));
        assert_eq!(
            resolved.tokenize_data_dir,
            PathBuf::from("/srv/stanza-data/tokenize")
        );
        assert_eq!(
            resolved.lemma_classifier_data_dir,
            PathBuf::from("/srv/stanza-data/lemma_classifier")
        );
        assert_eq!(resolved.pos_data_dir, PathBuf::from("/override/pos"));
        assert_eq!(resolved.stanza_extern_dir, PathBuf::from("/srv/extern"));
        assert_eq!(resolved.udbase, PathBuf::from("/srv/ud"));
        // External subpaths keep literal defaults per default_paths.py parity.
        assert_eq!(resolved.wordvec_dir, PathBuf::from("extern_data/wordvec"));
        assert_eq!(resolved.nerbase, PathBuf::from("extern_data/ner"));
    }

    #[test]
    fn empty_or_whitespace_env_var_rejects_with_e004_for_every_key() {
        for var in ALL_TRAINING_PATH_ENV_VARS {
            for bad in ["", "   ", "\t\n"] {
                let err = TrainingPaths::resolve_with_env(|k| {
                    if k == var {
                        Some(bad.to_string())
                    } else {
                        None
                    }
                })
                .unwrap_err();
                assert_eq!(err.code(), "E004", "expected E004 for {var}={bad:?}");
            }
        }
    }

    #[test]
    fn toml_and_json_config_loading_and_builders_work() {
        let dir = TempDirGuard::new("config");
        let toml_path = dir.path.join("paths.toml");
        fs::write(
            &toml_path,
            "DATA_ROOT = \"/work/data\"\nUDBASE = \"/work/ud\"\nner_data_dir = \"/work/ner\"\n",
        )
        .unwrap();
        let from_toml = TrainingPaths::from_toml_file(&toml_path).unwrap();
        assert_eq!(from_toml.data_root, PathBuf::from("/work/data"));
        assert_eq!(
            from_toml.tokenize_data_dir,
            PathBuf::from("/work/data/tokenize")
        );
        assert_eq!(from_toml.ner_data_dir, PathBuf::from("/work/ner"));
        assert_eq!(from_toml.udbase, PathBuf::from("/work/ud"));

        let json_path = dir.path.join("paths.json");
        let rendered = stanza_resf_infra::serde::to_json_string_pretty(&from_toml).unwrap();
        fs::write(&json_path, rendered).unwrap();
        let from_json = TrainingPaths::from_json_file(&json_path).unwrap();
        assert_eq!(from_json, from_toml);

        let built = TrainingPaths::defaults()
            .with_data_root("/b/data")
            .with_tokenize_data_dir("/b/tok")
            .with_mwt_data_dir("/b/mwt")
            .with_lemma_data_dir("/b/lem")
            .with_pos_data_dir("/b/pos")
            .with_depparse_data_dir("/b/dep")
            .with_ete_data_dir("/b/ete")
            .with_ner_data_dir("/b/ner")
            .with_charlm_data_dir("/b/charlm")
            .with_sentiment_data_dir("/b/sent")
            .with_constituency_data_dir("/b/con")
            .with_coref_data_dir("/b/coref")
            .with_lemma_classifier_data_dir("/b/lc")
            .with_wordvec_dir("/b/wv")
            .with_udbase("/b/ud")
            .with_udbase_git("/b/udgit")
            .with_nerbase("/b/nerbase")
            .with_constituency_base("/b/conbase")
            .with_sentiment_base("/b/sentbase")
            .with_coref_base("/b/corefbase")
            .with_handparsed_dir("/b/hp")
            .with_bio_ud_dir("/b/bio")
            .with_dictionary_dir("/b/dict")
            .with_stanza_extern_dir("/b/ext");
        assert_eq!(built.stanza_extern_dir, PathBuf::from("/b/ext"));
        assert_eq!(built.dictionary_dir, PathBuf::from("/b/dict"));

        let bad_empty = TrainingPaths::from_toml_str("DATA_ROOT = \"   \"").unwrap_err();
        assert_eq!(bad_empty.code(), "E005");

        let bad_unknown = TrainingPaths::from_json_str(r#"{"unknown_key": "x"}"#).unwrap_err();
        assert_eq!(bad_unknown.code(), "E002");
    }
}
