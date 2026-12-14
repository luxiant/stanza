//! Extended Universal Dependencies CoNLL-U Level 1–5 validator.
//!
//! Delegates Level 1 and Level 2 structural validation to frozen layer-2 `stanza-resf-doc::validate`,
//! then runs universal Level 3 checks and language-specific Level 4–5 checks backed by
//! [`UdLanguageMetadata`] using official `udtools` kebab-case `testid` identifiers.

// DD:DQ-39 — Delegates Level 1 and Level 2 checks to frozen layer-2 stanza-resf-doc without modification.
// DD:DQ-40 — Completes the O-1 Level 3-5 validation boundary in layer-8 stanza-resf-training.
// DD:DQ-199 — Reports missing required metadata and corrupt JSON schemas via StanzaError::Evaluation (E512).
// DD:DQ-200 — Exposes no external concrete types and keeps all public types Send + Sync.
// DD:DQ-212 — Consumes deferred item O-1 with UdLanguageMetadata and Level 1-5 validation entry points.

/// Strongly typed UD language metadata loader for official `udtools` JSON files.
pub mod metadata;
/// Official `udtools` Level 3, Level 4, and Level 5 validation rules and `testid` inventories.
pub mod rules;

use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::conll::CoNLL;
use stanza_resf_doc::doc::Document;
use stanza_resf_doc::validate::{
    ValidationIssue, ValidationLevel, ValidationOptions, ValidationReport,
    validate_conllu_str_with_options, validate_document,
};
use stanza_resf_infra::{Result, StanzaError};

pub use metadata::{UD_METADATA_FILES, UdFeatureSpec, UdLanguageMetadata};
pub use rules::{UD_LEVEL3_TESTIDS, UD_LEVEL4_TESTIDS, UD_LEVEL5_TESTIDS};

/// Universal Dependencies validation level from Level 1 through Level 5.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum UdExtendedValidationLevel {
    /// Level 1: low-level CoNLL-U format and ID structure (delegated to layer-2).
    Level1,
    /// Level 2: universal tree structure, 17 UPOS, FEATS sorting, 37 universal DEPRELs, Enhanced DEPS (delegated to layer-2).
    Level2,
    /// Level 3: universal deep syntax and relation-UPOS constraints (22 official `testid`s).
    Level3,
    /// Level 4: language-specific DEPRELs, enhanced DEPRELs, FEATS, and tokens-with-space (6 official `testid`s).
    Level4,
    /// Level 5: language-specific lexical auxiliary/copula lemma and UPOS rules (4 official `testid`s).
    #[default]
    Level5,
}

impl fmt::Display for UdExtendedValidationLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Level1 => f.write_str("L1"),
            Self::Level2 => f.write_str("L2"),
            Self::Level3 => f.write_str("L3"),
            Self::Level4 => f.write_str("L4"),
            Self::Level5 => f.write_str("L5"),
        }
    }
}

/// Configuration options for extended CoNLL-U Level 1–5 validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UdExtendedValidationOptions {
    /// Highest UD validation level to execute (default: [`UdExtendedValidationLevel::Level5`]).
    pub max_level: UdExtendedValidationLevel,
    /// Layer-2 structural validation options forwarded to `stanza-resf-doc::validate`.
    pub base_options: ValidationOptions,
    /// When `true` (default), returns `StanzaError::Evaluation(E512)` if Level 4 or Level 5 is
    /// requested without corresponding populated metadata in [`UdLanguageMetadata`].
    pub strict_metadata: bool,
}

impl Default for UdExtendedValidationOptions {
    fn default() -> Self {
        Self {
            max_level: UdExtendedValidationLevel::Level5,
            base_options: ValidationOptions::default(),
            strict_metadata: true,
        }
    }
}

impl UdExtendedValidationOptions {
    /// Creates default [`UdExtendedValidationOptions`] (`max_level = Level5`, `strict_metadata = true`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Self::max_level`].
    pub const fn with_max_level(mut self, max_level: UdExtendedValidationLevel) -> Self {
        self.max_level = max_level;
        self
    }

    /// Sets [`Self::base_options`].
    pub fn with_base_options(mut self, base_options: ValidationOptions) -> Self {
        self.base_options = base_options;
        self
    }

    /// Sets [`Self::strict_metadata`].
    pub const fn with_strict_metadata(mut self, strict: bool) -> Self {
        self.strict_metadata = strict;
        self
    }
}

/// Single diagnostic issue emitted by extended UD Level 1–5 validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UdExtendedValidationIssue {
    /// Validation level at which this diagnostic was emitted (`Level1`..=`Level5`).
    pub level: UdExtendedValidationLevel,
    /// Official `udtools` kebab-case test identifier (e.g., `"leaf-fixed"`, `"aux-lemma"`).
    pub testid: String,
    /// Optional 1-indexed source line number.
    pub line: Option<usize>,
    /// Optional 0-indexed sentence index.
    pub sentence_index: Option<usize>,
    /// Optional token/word ID string (e.g., `"3"` or `"3.1"`).
    pub token_id: Option<String>,
    /// Human-readable English diagnostic explanation.
    pub message: String,
}

/// Aggregated multi-diagnostic report produced by extended UD Level 1–5 validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UdExtendedValidationReport {
    /// Language code associated with the validation run.
    pub lang: String,
    /// Highest executed validation level.
    pub max_level: UdExtendedValidationLevel,
    /// All collected diagnostic issues across Levels 1..=`max_level`.
    pub issues: Vec<UdExtendedValidationIssue>,
}

impl UdExtendedValidationReport {
    /// Returns `true` when zero validation issues were detected.
    pub fn is_valid(&self) -> bool {
        self.issues.is_empty()
    }

    /// Returns the total number of detected issues.
    pub fn error_count(&self) -> usize {
        self.issues.len()
    }

    /// Returns all issues emitted at `level`.
    pub fn issues_at_level(
        &self,
        level: UdExtendedValidationLevel,
    ) -> Vec<&UdExtendedValidationIssue> {
        self.issues.iter().filter(|i| i.level == level).collect()
    }

    /// Returns all issues matching the exact kebab-case `testid`.
    pub fn issues_by_testid(&self, testid: &str) -> Vec<&UdExtendedValidationIssue> {
        self.issues.iter().filter(|i| i.testid == testid).collect()
    }

    /// Renders a pure deterministic diagnostic summary without writing to stdout.
    pub fn format_summary(&self) -> String {
        if self.issues.is_empty() {
            return format!(
                "UD validation PASSED (lang={}, level={}, errors=0)",
                self.lang, self.max_level
            );
        }
        let mut lines = vec![format!(
            "UD validation FAILED (lang={}, level={}, errors={})",
            self.lang,
            self.max_level,
            self.issues.len()
        )];
        for issue in &self.issues {
            let loc = match (issue.line, &issue.token_id) {
                (Some(l), Some(t)) => format!("line {l} id {t}"),
                (Some(l), None) => format!("line {l}"),
                (None, Some(t)) => format!("id {t}"),
                (None, None) => "doc".to_string(),
            };
            lines.push(format!(
                "  [{} {}] ({loc}): {}",
                issue.level, issue.testid, issue.message
            ));
        }
        lines.join("\n")
    }
}

/// Validates a CoNLL-U string through `options.max_level` (Levels 1–5) using `metadata`.
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) when `options.strict_metadata == true` and
/// required Level 4 or Level 5 metadata is missing from `metadata`.
pub fn validate_conllu_extended_str(
    input: &str,
    metadata: &UdLanguageMetadata,
    options: &UdExtendedValidationOptions,
) -> Result<UdExtendedValidationReport> {
    enforce_metadata_requirements(metadata, options)?;

    let mut base_opts = options.base_options.clone();
    base_opts.max_level = match options.max_level {
        UdExtendedValidationLevel::Level1 => ValidationLevel::Level1,
        _ => ValidationLevel::Level2,
    };
    let base_report = validate_conllu_str_with_options(input, &base_opts);
    let mut issues = convert_base_issues(&base_report);

    if options.max_level >= UdExtendedValidationLevel::Level3
        && let Ok(doc) = CoNLL::conll2doc(input)
    {
        run_extended_rules_on_doc(&doc, metadata, options, &mut issues);
    }

    Ok(UdExtendedValidationReport {
        lang: metadata.lang.clone(),
        max_level: options.max_level,
        issues,
    })
}

/// Reads and validates a CoNLL-U file on disk through `options.max_level` (Levels 1–5).
///
/// # Errors
///
/// Returns [`StanzaError::Io`] (`E001`) if reading fails, or [`StanzaError::Evaluation`] (`E512`)
/// when required metadata is absent under `strict_metadata`.
pub fn validate_conllu_extended_file(
    path: impl AsRef<Path>,
    metadata: &UdLanguageMetadata,
    options: &UdExtendedValidationOptions,
) -> Result<UdExtendedValidationReport> {
    let p = path.as_ref();
    let raw = fs::read_to_string(p).map_err(|err| {
        StanzaError::io(
            "read CoNLL-U file for UD validation",
            Some(p.to_path_buf()),
            err,
        )
    })?;
    validate_conllu_extended_str(&raw, metadata, options)
}

/// Validates an in-memory layer-2 [`Document`] through `options.max_level` (Levels 1–5).
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) when required metadata is absent under `strict_metadata`.
pub fn validate_document_extended(
    doc: &Document,
    metadata: &UdLanguageMetadata,
    options: &UdExtendedValidationOptions,
) -> Result<UdExtendedValidationReport> {
    enforce_metadata_requirements(metadata, options)?;

    let mut base_opts = options.base_options.clone();
    base_opts.max_level = match options.max_level {
        UdExtendedValidationLevel::Level1 => ValidationLevel::Level1,
        _ => ValidationLevel::Level2,
    };
    let base_report = validate_document(doc, &base_opts);
    let mut issues = convert_base_issues(&base_report);

    if options.max_level >= UdExtendedValidationLevel::Level3 {
        run_extended_rules_on_doc(doc, metadata, options, &mut issues);
    }

    Ok(UdExtendedValidationReport {
        lang: metadata.lang.clone(),
        max_level: options.max_level,
        issues,
    })
}

fn enforce_metadata_requirements(
    metadata: &UdLanguageMetadata,
    options: &UdExtendedValidationOptions,
) -> Result<()> {
    if !options.strict_metadata {
        return Ok(());
    }
    if options.max_level >= UdExtendedValidationLevel::Level4 && !metadata.has_level4_metadata() {
        return Err(StanzaError::evaluation(format!(
            "UD {} validation for language '{}' requires Level 4 metadata (deprels/feats/edeprels/tokens_w_space)",
            options.max_level, metadata.lang
        )));
    }
    if options.max_level >= UdExtendedValidationLevel::Level5 && !metadata.has_level5_metadata() {
        return Err(StanzaError::evaluation(format!(
            "UD Level 5 validation for language '{}' requires Level 5 lexical metadata (auxiliaries/copulas)",
            metadata.lang
        )));
    }
    Ok(())
}

fn convert_base_issues(base: &ValidationReport) -> Vec<UdExtendedValidationIssue> {
    base.issues()
        .iter()
        .map(convert_single_base_issue)
        .collect()
}

fn convert_single_base_issue(issue: &ValidationIssue) -> UdExtendedValidationIssue {
    let level = match issue.level() {
        ValidationLevel::Level1 => UdExtendedValidationLevel::Level1,
        _ => UdExtendedValidationLevel::Level2,
    };
    UdExtendedValidationIssue {
        level,
        testid: issue.code().to_string(),
        line: issue.line(),
        sentence_index: issue.sentence_index(),
        token_id: issue.token_id().map(ToString::to_string),
        message: issue.message().to_string(),
    }
}

fn run_extended_rules_on_doc(
    doc: &Document,
    metadata: &UdLanguageMetadata,
    options: &UdExtendedValidationOptions,
    issues: &mut Vec<UdExtendedValidationIssue>,
) {
    for (sent_idx, sentence) in doc.sentences().iter().enumerate() {
        if options.max_level >= UdExtendedValidationLevel::Level3 {
            rules::validate_sentence_level3(sentence, sent_idx, issues);
        }
        if options.max_level >= UdExtendedValidationLevel::Level4 {
            rules::validate_sentence_level4(sentence, sent_idx, metadata, issues);
        }
        if options.max_level >= UdExtendedValidationLevel::Level5 {
            rules::validate_sentence_level5(sentence, sent_idx, metadata, issues);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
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
                "stanza-resf-training-udval-{label}-{}-{seq}",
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

    fn write_sample_en_metadata_dir(dir: &Path) {
        fs::write(
            dir.join("deprels.json"),
            r#"{"deprels":{"ud":{"nsubj":{"permitted":1},"root":{"permitted":1},"aux":{"permitted":1},"cop":{"permitted":1},"det":{"permitted":1},"punct":{"permitted":1},"fixed":{"permitted":1},"conj":{"permitted":1}},"en":{"nsubj:pass":{"permitted":1}}}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("edeprels.json"),
            r#"{"edeprels":{"en":["nsubj","root","aux","cop","det","punct"]}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("feats.json"),
            r#"{"features":{"en":{"Number":{"uvalues":["Sing","Plur"],"upos":["NOUN","PRON","AUX","VERB"]},"Definite":{"uvalues":["Def","Ind"],"upos":["DET"]}}}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("tokens_w_space.json"),
            r#"{"tokens_w_space":{"en":["New York"]}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("auxiliaries.json"),
            r#"{"auxiliaries":{"en":{"be":{"upos":["AUX"]},"have":{"upos":["AUX"]}}}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("copulas.json"),
            r#"{"copulas":{"en":{"be":{"upos":["AUX"]}}}}"#,
        )
        .unwrap();
    }

    #[test]
    fn ud_validate_types_are_send_and_sync() {
        assert_send_sync::<UdFeatureSpec>();
        assert_send_sync::<UdLanguageMetadata>();
        assert_send_sync::<UdExtendedValidationLevel>();
        assert_send_sync::<UdExtendedValidationOptions>();
        assert_send_sync::<UdExtendedValidationIssue>();
        assert_send_sync::<UdExtendedValidationReport>();
    }

    #[test]
    fn level1_to_level5_passes_valid_conllu_and_detects_violations() {
        let dir = TempDirGuard::new("en");
        write_sample_en_metadata_dir(&dir.path);

        let meta = UdLanguageMetadata::from_dir(&dir.path, "en").unwrap();
        assert_eq!(meta.loaded_files.len(), 6);
        assert!(meta.has_level4_metadata());
        assert!(meta.has_level5_metadata());

        let valid_conllu = "\
# sent_id = 1
# text = The dog is happy.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t2:det\t_
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t4\tnsubj\t4:nsubj\t_
3\tis\tbe\tAUX\tVBZ\tNumber=Sing\t4\tcop\t4:cop\t_
4\thappy\thappy\tADJ\tJJ\t_\t0\troot\t0:root\tSpaceAfter=No
5\t.\t.\tPUNCT\t.\t_\t4\tpunct\t4:punct\t_

";
        let report =
            validate_conllu_extended_str(valid_conllu, &meta, &UdExtendedValidationOptions::new())
                .unwrap();
        assert!(report.is_valid(), "unexpected issues: {:?}", report.issues);
        assert!(report.format_summary().contains("PASSED"));

        // Inject Level 3 (rel-upos-cop, right-to-left-conj), Level 4 (deprel-unknown, feat-value-unknown,
        // feat-upos-not-permitted), and Level 5 (cop-lemma) violations.
        let invalid_conllu = "\
# sent_id = 2
1\tcat\tcat\tNOUN\tNN\tNumber=Dual\t2\tconj\t_\t_
2\tdog\tdog\tNOUN\tNN\tDefinite=Def\t4\tnsubj:badsub\t_\t_
3\tseems\tseem\tVERB\tVBZ\t_\t4\tcop\t_\t_
4\thappy\thappy\tADJ\tJJ\t_\t0\troot\t_\t_

";
        let bad_rep = validate_conllu_extended_str(
            invalid_conllu,
            &meta,
            &UdExtendedValidationOptions::new(),
        )
        .unwrap();
        assert!(!bad_rep.is_valid());
        assert!(!bad_rep.issues_by_testid("right-to-left-conj").is_empty());
        assert!(!bad_rep.issues_by_testid("rel-upos-cop").is_empty());
        assert!(!bad_rep.issues_by_testid("deprel-unknown").is_empty());
        assert!(!bad_rep.issues_by_testid("feat-value-unknown").is_empty());
        assert!(
            !bad_rep
                .issues_by_testid("feat-upos-not-permitted")
                .is_empty()
        );
        assert!(!bad_rep.issues_by_testid("cop-lemma").is_empty());
        assert!(bad_rep.format_summary().contains("FAILED"));
    }

    #[test]
    fn missing_metadata_and_corrupt_json_fail_with_e512() {
        let empty = UdLanguageMetadata::empty_for_lang("en");
        let simple = "1\tdog\tdog\tNOUN\tNN\t_\t0\troot\t_\t_\n\n";

        // Level 3 requires no language metadata -> succeeds.
        let l3 = validate_conllu_extended_str(
            simple,
            &empty,
            &UdExtendedValidationOptions::new().with_max_level(UdExtendedValidationLevel::Level3),
        )
        .unwrap();
        assert!(l3.is_valid());

        // Level 4/5 with strict_metadata=true and empty metadata -> E512.
        assert_eq!(
            validate_conllu_extended_str(
                simple,
                &empty,
                &UdExtendedValidationOptions::new()
                    .with_max_level(UdExtendedValidationLevel::Level4),
            )
            .unwrap_err()
            .code(),
            "E512"
        );
        assert_eq!(
            validate_conllu_extended_str(
                simple,
                &empty,
                &UdExtendedValidationOptions::new()
                    .with_max_level(UdExtendedValidationLevel::Level5),
            )
            .unwrap_err()
            .code(),
            "E512"
        );

        // Corrupt JSON metadata file -> E512.
        let dir = TempDirGuard::new("corrupt");
        fs::write(dir.path.join("deprels.json"), "{ invalid json").unwrap();
        assert_eq!(
            UdLanguageMetadata::from_dir(&dir.path, "en")
                .unwrap_err()
                .code(),
            "E512"
        );
    }
}
