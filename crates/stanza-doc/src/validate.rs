//! Pure-Rust CoNLL-U structural validator (Universal Dependencies Level 1 and Level 2).
//!
//! Validates language-independent CoNLL-U format rules (Level 1) and universal
//! syntactic/morphological structural integrity (Level 2) using only the Rust
//! standard library, returning multi-diagnostic [`ValidationReport`] values
//! without polluting layer-1 [`StanzaError`].

// DD:DQ-20 — Keeps multi-diagnostic validation reports in layer-2 stanza-resf-doc instead of layer-1 StanzaError.
// DD:DQ-21 — Maintains Send + Sync value semantics without external concrete types in public APIs.
// DD:DQ-39 — Provides ValidationLevel, ValidationOptions, ValidationIssue, ValidationReport, and 6 entry points.
// DD:DQ-40 — Implements language-independent Level 1 and Level 2 CoNLL-U structural validation rules.
// DD:O-1 — Defers language-specific Level 3-5 metadata validation rules to future arcs.
// DD:DQ-44 — Adopts udtools kebab-case test IDs, 37 universal DEPRELs, ValidationOptions defaults, and Level 1 invalid-utf/b==e MWT checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use crate::conll::{CONLL_FIELD_COUNT, CoNLL, ConllWriteOptions};
use crate::doc::{Document, Sentence};

/// Official Universal Dependencies 17-tag UPOS inventory.
pub const UD_UPOS_TAGS: [&str; 17] = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN",
    "PUNCT", "SCONJ", "SYM", "VERB", "X",
];

/// Official Universal Dependencies 37 universal main `DEPREL` labels.
pub const UD_UNIVERSAL_DEPRELS: [&str; 37] = [
    "acl",
    "advcl",
    "advmod",
    "amod",
    "appos",
    "aux",
    "case",
    "cc",
    "ccomp",
    "clf",
    "compound",
    "conj",
    "cop",
    "csubj",
    "dep",
    "det",
    "discourse",
    "dislocated",
    "expl",
    "fixed",
    "flat",
    "goeswith",
    "iobj",
    "list",
    "mark",
    "nmod",
    "nsubj",
    "nummod",
    "obj",
    "obl",
    "orphan",
    "parataxis",
    "punct",
    "reparandum",
    "root",
    "vocative",
    "xcomp",
];

/// Validation level aligned with Universal Dependencies (`udtools`).
///
/// Language-dependent Universal Dependencies Levels 3–5 are provided by
/// the extended validator in `stanza-resf-training::ud_validate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ValidationLevel {
    /// Level 1: low-level CoNLL-U format, column count, whitespace, ID sequence, MWT/empty-node bounds, and HEAD integer syntax.
    Level1,
    /// Level 2: universal tree structure, single root, acyclicity, 17 UPOS, FEATS grammar/sorting, 37 universal DEPRELs + root consistency, and Enhanced DEPS.
    Level2,
}

impl fmt::Display for ValidationLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Level1 => f.write_str("L1"),
            Self::Level2 => f.write_str("L2"),
        }
    }
}

/// Configurable options controlling CoNLL-U structural validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ValidationOptions {
    /// Highest validation level to execute (defaults to [`ValidationLevel::Level2`]).
    pub max_level: ValidationLevel,
    /// When `true`, an empty document containing zero sentences is accepted (defaults to `false`).
    pub allow_empty_document: bool,
    /// When `true`, validates Enhanced UD `DEPS` syntax, ordering, references, and graph connectivity (defaults to `true`).
    pub check_enhanced_deps: bool,
    /// When `true`, requires a unique, well-formed `# sent_id = ...` comment per sentence (defaults to `false`).
    pub require_sent_id: bool,
    /// When `true`, requires a non-empty `# text = ...` comment per sentence (defaults to `false`).
    pub require_text_comment: bool,
    /// When `true`, rejects Windows CRLF line endings with `non-unix-newline` (defaults to `false`).
    pub require_unix_newlines: bool,
}

// DD:DQ-44 — Fixes ValidationOptions defaults for doc-1 minimal CoNLL-U compatibility.
impl Default for ValidationOptions {
    fn default() -> Self {
        Self {
            max_level: ValidationLevel::Level2,
            allow_empty_document: false,
            check_enhanced_deps: true,
            require_sent_id: false,
            require_text_comment: false,
            require_unix_newlines: false,
        }
    }
}

impl ValidationOptions {
    /// Creates [`ValidationOptions`] with standard defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`ValidationOptions::max_level`].
    pub const fn with_max_level(mut self, max_level: ValidationLevel) -> Self {
        self.max_level = max_level;
        self
    }

    /// Sets [`ValidationOptions::allow_empty_document`].
    pub const fn with_allow_empty_document(mut self, allow: bool) -> Self {
        self.allow_empty_document = allow;
        self
    }

    /// Sets [`ValidationOptions::check_enhanced_deps`].
    pub const fn with_check_enhanced_deps(mut self, check: bool) -> Self {
        self.check_enhanced_deps = check;
        self
    }

    /// Sets [`ValidationOptions::require_sent_id`].
    pub const fn with_require_sent_id(mut self, require: bool) -> Self {
        self.require_sent_id = require;
        self
    }

    /// Sets [`ValidationOptions::require_text_comment`].
    pub const fn with_require_text_comment(mut self, require: bool) -> Self {
        self.require_text_comment = require;
        self
    }

    /// Sets [`ValidationOptions::require_unix_newlines`].
    pub const fn with_require_unix_newlines(mut self, require: bool) -> Self {
        self.require_unix_newlines = require;
        self
    }
}

/// A single diagnostic issue recorded during CoNLL-U validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssue {
    level: ValidationLevel,
    code: String,
    sentence_index: Option<usize>,
    line: Option<usize>,
    token_id: Option<String>,
    message: String,
}

impl ValidationIssue {
    /// Constructs a new [`ValidationIssue`].
    pub fn new(
        level: ValidationLevel,
        code: impl Into<String>,
        sentence_index: Option<usize>,
        line: Option<usize>,
        token_id: Option<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            level,
            code: code.into(),
            sentence_index,
            line,
            token_id,
            message: message.into(),
        }
    }

    /// Returns the validation level at which this issue was detected.
    pub const fn level(&self) -> ValidationLevel {
        self.level
    }

    /// Returns the `udtools`-compatible kebab-case diagnostic code (e.g., `"unknown-upos"`).
    pub fn code(&self) -> &str {
        &self.code
    }

    /// Returns the 0-based sentence index associated with this issue, if applicable.
    pub const fn sentence_index(&self) -> Option<usize> {
        self.sentence_index
    }

    /// Returns the 1-indexed source line number, if validated from text or a file.
    pub const fn line(&self) -> Option<usize> {
        self.line
    }

    /// Returns the CoNLL-U token/word ID string on the offending row, if applicable.
    pub fn token_id(&self) -> Option<&str> {
        self.token_id.as_deref()
    }

    /// Returns the human-readable diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ValidationIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{} {}]", self.level, self.code)?;
        if let Some(line) = self.line {
            write!(f, " line {line}")?;
        }
        if let Some(sent_idx) = self.sentence_index {
            write!(f, " sent {sent_idx}")?;
        }
        if let Some(ref tid) = self.token_id {
            write!(f, " id={tid}")?;
        }
        write!(f, ": {}", self.message)
    }
}

/// Aggregated multi-diagnostic report produced by CoNLL-U validation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ValidationReport {
    issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    /// Constructs a [`ValidationReport`] from a vector of issues.
    pub fn new(issues: Vec<ValidationIssue>) -> Self {
        Self { issues }
    }

    /// Returns `true` if zero validation issues were detected.
    pub fn is_valid(&self) -> bool {
        self.issues.is_empty()
    }

    /// Returns all recorded validation issues in detection order.
    pub fn issues(&self) -> &[ValidationIssue] {
        &self.issues
    }

    /// Returns the total number of recorded validation issues.
    pub fn error_count(&self) -> usize {
        self.issues.len()
    }

    /// Returns all issues recorded at the requested [`ValidationLevel`].
    pub fn issues_at_level(&self, level: ValidationLevel) -> Vec<&ValidationIssue> {
        self.issues
            .iter()
            .filter(|issue| issue.level == level)
            .collect()
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline validation doctest to validate_conllu_str.
/// Validates a CoNLL-U text string at Universal Dependencies Levels 1 and 2 using default
/// [`ValidationOptions`].
///
/// # Returns
///
/// A [`ValidationReport`] listing all detected format, tree-structure, UPOS, FEATS, DEPREL,
/// and enhanced-dependency issues in deterministic order.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Runs offline in pure Rust without invoking external `udtools` Python scripts. Language-specific
/// Levels 3 through 5 are provided by `stanza-resf-training::ud_validate`.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::validate_conllu_str;
///
/// let valid = concat!(
///     "# sent_id = 1\n",
///     "# text = Birds fly.\n",
///     "1\tBirds\tbird\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
///     "2\tfly\tfly\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No\n",
///     "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
/// );
/// let report = validate_conllu_str(valid);
/// assert!(report.is_valid());
/// ```
pub fn validate_conllu_str(input: &str) -> ValidationReport {
    validate_conllu_str_with_options(input, &ValidationOptions::default())
}

/// Validates a CoNLL-U text string using custom [`ValidationOptions`].
pub fn validate_conllu_str_with_options(
    input: &str,
    options: &ValidationOptions,
) -> ValidationReport {
    let mut issues = Vec::new();

    if options.require_unix_newlines && input.contains('\r') {
        let cr_line = input
            .split('\n')
            .enumerate()
            .find_map(|(idx, line)| line.contains('\r').then_some(idx + 1));
        issues.push(ValidationIssue::new(
            ValidationLevel::Level1,
            "non-unix-newline",
            None,
            cr_line,
            None,
            "only Unix-style LF line terminators are allowed",
        ));
    }

    if input.is_empty() {
        if !options.allow_empty_document {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "empty-sentence",
                None,
                Some(1),
                None,
                "document must not be empty",
            ));
        }
        return ValidationReport::new(issues);
    }

    let blocks = split_sentence_blocks(input);
    if blocks.is_empty() {
        if !options.allow_empty_document {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "empty-sentence",
                None,
                Some(1),
                None,
                "document must contain at least one sentence",
            ));
        }
        return ValidationReport::new(issues);
    }

    let mut known_sent_ids = BTreeSet::new();
    for (sent_idx, block) in blocks.into_iter().enumerate() {
        validate_sentence_block(&block, sent_idx, options, &mut known_sent_ids, &mut issues);
    }

    ValidationReport::new(issues)
}

/// Validates a UTF-8 CoNLL-U file using default [`ValidationOptions`].
///
/// Propagates [`StanzaError::Io`] (`E001`) if the file cannot be read.
pub fn validate_conllu_file(path: impl AsRef<Path>) -> Result<ValidationReport> {
    validate_conllu_file_with_options(path, &ValidationOptions::default())
}

/// Validates a UTF-8 CoNLL-U file using custom [`ValidationOptions`].
///
/// Propagates [`StanzaError::Io`] (`E001`) if the file cannot be read.
pub fn validate_conllu_file_with_options(
    path: impl AsRef<Path>,
    options: &ValidationOptions,
) -> Result<ValidationReport> {
    let path_ref = path.as_ref();
    let content = fs::read_to_string(path_ref)
        .map_err(|err| StanzaError::io("read CoNLL-U file", Some(path_ref.to_path_buf()), err))?;
    Ok(validate_conllu_str_with_options(&content, options))
}

/// Validates an in-memory [`Document`] against Level 1 and Level 2 CoNLL-U rules.
pub fn validate_document(doc: &Document, options: &ValidationOptions) -> ValidationReport {
    let mut issues = Vec::new();
    if doc.sentences().is_empty() {
        if !options.allow_empty_document {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "empty-sentence",
                None,
                None,
                None,
                "document must contain at least one sentence",
            ));
        }
        return ValidationReport::new(issues);
    }

    let write_opts = ConllWriteOptions::new();
    let mut known_sent_ids = BTreeSet::new();
    for (sent_idx, sentence) in doc.sentences().iter().enumerate() {
        let block = sentence_to_block(sentence, &write_opts);
        validate_sentence_block(&block, sent_idx, options, &mut known_sent_ids, &mut issues);
    }
    ValidationReport::new(issues)
}

/// Validates a single in-memory [`Sentence`] against Level 1 and Level 2 CoNLL-U rules.
pub fn validate_sentence(sentence: &Sentence, options: &ValidationOptions) -> ValidationReport {
    let write_opts = ConllWriteOptions::new();
    let block = sentence_to_block(sentence, &write_opts);
    let mut known_sent_ids = BTreeSet::new();
    let mut issues = Vec::new();
    validate_sentence_block(&block, 0, options, &mut known_sent_ids, &mut issues);
    ValidationReport::new(issues)
}

struct LineEntry {
    line_no: Option<usize>,
    text: String,
}

struct SentenceBlock {
    lines: Vec<LineEntry>,
    terminated_by_blank: bool,
}

fn sentence_to_block(sentence: &Sentence, write_opts: &ConllWriteOptions) -> SentenceBlock {
    let mut lines = Vec::new();
    for comment in sentence.comments() {
        lines.push(LineEntry {
            line_no: None,
            text: comment.clone(),
        });
    }
    let single_doc = Document::new(vec![sentence.clone()]);
    let rows = CoNLL::doc2conll_with_options(&single_doc, write_opts);
    if let Some(sent_rows) = rows.into_iter().next() {
        for row in sent_rows {
            lines.push(LineEntry {
                line_no: None,
                text: row.join("\t"),
            });
        }
    }
    SentenceBlock {
        lines,
        terminated_by_blank: true,
    }
}

fn split_sentence_blocks(input: &str) -> Vec<SentenceBlock> {
    let mut raw_lines: Vec<String> = input
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();

    // A standard trailing '\n' creates one final empty split element that is the line terminator,
    // not an extra blank line.
    if input.ends_with('\n') {
        raw_lines.pop();
    }

    let mut blocks = Vec::new();
    let mut current: Vec<LineEntry> = Vec::new();

    for (idx, line) in raw_lines.into_iter().enumerate() {
        let line_no = idx + 1;
        let is_blank = line.is_empty() || line.chars().all(char::is_whitespace);
        if is_blank {
            current.push(LineEntry {
                line_no: Some(line_no),
                text: line,
            });
            blocks.push(SentenceBlock {
                lines: std::mem::take(&mut current),
                terminated_by_blank: true,
            });
        } else {
            current.push(LineEntry {
                line_no: Some(line_no),
                text: line,
            });
        }
    }

    if !current.is_empty() {
        blocks.push(SentenceBlock {
            lines: current,
            terminated_by_blank: false,
        });
    }

    blocks
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParsedIdKind {
    Word(u32),
    Mwt { start: u32, end: u32 },
    Empty { major: u32, minor: u32 },
}

struct TokenRow<'a> {
    line_no: Option<usize>,
    cols: Vec<&'a str>,
    id_kind: Option<ParsedIdKind>,
}

fn validate_sentence_block(
    block: &SentenceBlock,
    sent_idx: usize,
    options: &ValidationOptions,
    known_sent_ids: &mut BTreeSet<String>,
    issues: &mut Vec<ValidationIssue>,
) {
    let mut seen_non_comment = false;
    let mut seen_token = false;
    let mut comments: Vec<(Option<usize>, &str)> = Vec::new();
    let mut token_lines: Vec<(Option<usize>, &str)> = Vec::new();
    let mut lines_ok = true;

    let n_lines = block.lines.len();
    for (i, entry) in block.lines.iter().enumerate() {
        let text = entry.text.as_str();
        if text.contains('\u{FFFD}') {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "invalid-utf",
                Some(sent_idx),
                entry.line_no,
                None,
                "line contains Unicode replacement character U+FFFD",
            ));
        }

        if text.starts_with('#') {
            if seen_non_comment {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level1,
                    "misplaced-comment",
                    Some(sent_idx),
                    entry.line_no,
                    None,
                    "comment lines are only allowed before sentence token lines",
                ));
                lines_ok = false;
            } else {
                comments.push((entry.line_no, text));
            }
        } else if text.is_empty() || text.chars().all(char::is_whitespace) {
            seen_non_comment = true;
            if !text.is_empty() {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level1,
                    "pseudo-empty-line",
                    Some(sent_idx),
                    entry.line_no,
                    None,
                    "line appears empty but contains whitespace characters",
                ));
            }
            if i + 1 != n_lines {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level1,
                    "extra-empty-line",
                    Some(sent_idx),
                    entry.line_no,
                    None,
                    "spurious empty line before the end of a sentence",
                ));
                lines_ok = false;
            } else if !seen_token {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level1,
                    "empty-sentence",
                    Some(sent_idx),
                    entry.line_no,
                    None,
                    "sentence must contain at least one token or word line",
                ));
                lines_ok = false;
            }
        } else if text.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            seen_non_comment = true;
            seen_token = true;
            token_lines.push((entry.line_no, text));
        } else {
            seen_non_comment = true;
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "invalid-line",
                Some(sent_idx),
                entry.line_no,
                None,
                format!("spurious line '{text}': non-empty lines must start with a digit or '#'"),
            ));
            lines_ok = false;
        }
    }

    if !block.terminated_by_blank {
        let last_line = block.lines.last().and_then(|e| e.line_no);
        issues.push(ValidationIssue::new(
            ValidationLevel::Level1,
            "missing-empty-line",
            Some(sent_idx),
            last_line,
            None,
            "missing terminating blank line after sentence",
        ));
    }

    if !seen_token {
        if block.terminated_by_blank && block.lines.is_empty() {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "empty-sentence",
                Some(sent_idx),
                None,
                None,
                "sentence must contain at least one token or word line",
            ));
        }
        return;
    }

    if !lines_ok {
        return;
    }

    // Level 1: column count and whitespace constraints.
    let mut rows: Vec<TokenRow<'_>> = Vec::with_capacity(token_lines.len());
    let mut cols_ok = true;
    for (line_no, line_text) in token_lines {
        let cols: Vec<&str> = line_text.split('\t').collect();
        if cols.len() != CONLL_FIELD_COUNT {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "number-of-columns",
                Some(sent_idx),
                line_no,
                cols.first().map(|s| (*s).to_string()),
                format!(
                    "expected {CONLL_FIELD_COUNT} tab-separated columns, found {}",
                    cols.len()
                ),
            ));
            cols_ok = false;
            continue;
        }
        check_whitespace(sent_idx, line_no, &cols, issues);
        let id_kind = parse_id_kind(cols[0]);
        rows.push(TokenRow {
            line_no,
            cols,
            id_kind,
        });
    }

    if !cols_ok {
        return;
    }

    // Level 1: ID sequence, MWT ranges, empty node positions, and HEAD integer syntax.
    let (id_ok, word_count) = check_id_sequence_and_head_syntax(sent_idx, &rows, issues);
    if !id_ok || options.max_level < ValidationLevel::Level2 {
        return;
    }

    // Level 2: tree structure, universal tags/feats/deprels, enhanced deps, and optional comments.
    validate_level2(
        sent_idx,
        &comments,
        &rows,
        word_count,
        options,
        known_sent_ids,
        issues,
    );
}

const COL_NAMES: [&str; CONLL_FIELD_COUNT] = [
    "ID", "FORM", "LEMMA", "UPOS", "XPOS", "FEATS", "HEAD", "DEPREL", "DEPS", "MISC",
];

fn check_whitespace(
    sent_idx: usize,
    line_no: Option<usize>,
    cols: &[&str],
    issues: &mut Vec<ValidationIssue>,
) {
    let tid = Some(cols[0].to_string());
    let is_mwt = matches!(parse_id_kind(cols[0]), Some(ParsedIdKind::Mwt { .. }));

    for (idx, col) in cols.iter().enumerate() {
        let has_ws = col.chars().any(char::is_whitespace);
        if is_mwt && (idx == 1 || idx == 2) && has_ws {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "invalid-whitespace-mwt",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!(
                    "whitespace is not allowed in multi-word token column {}: '{col}'",
                    COL_NAMES[idx]
                ),
            ));
        } else if matches!(idx, 0 | 3 | 4 | 5 | 6 | 7 | 8) && has_ws {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "invalid-whitespace",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!(
                    "whitespace is not allowed in column {}: '{col}'",
                    COL_NAMES[idx]
                ),
            ));
        } else if col.is_empty() {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "empty-column",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("column {} must not be empty", COL_NAMES[idx]),
            ));
        } else {
            if col.chars().next().is_some_and(char::is_whitespace) {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level1,
                    "leading-whitespace",
                    Some(sent_idx),
                    line_no,
                    tid.clone(),
                    format!(
                        "leading whitespace is not allowed in column {}",
                        COL_NAMES[idx]
                    ),
                ));
            }
            if col.chars().last().is_some_and(char::is_whitespace) {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level1,
                    "trailing-whitespace",
                    Some(sent_idx),
                    line_no,
                    tid.clone(),
                    format!(
                        "trailing whitespace is not allowed in column {}",
                        COL_NAMES[idx]
                    ),
                ));
            }
            if has_consecutive_whitespace(col) {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level1,
                    "repeated-whitespace",
                    Some(sent_idx),
                    line_no,
                    tid.clone(),
                    format!(
                        "consecutive whitespace characters are not allowed in column {}",
                        COL_NAMES[idx]
                    ),
                ));
            }
        }
    }
}

fn has_consecutive_whitespace(s: &str) -> bool {
    let mut prev_ws = false;
    for ch in s.chars() {
        let is_ws = ch.is_whitespace();
        if is_ws && prev_ws {
            return true;
        }
        prev_ws = is_ws;
    }
    false
}

fn check_id_sequence_and_head_syntax(
    sent_idx: usize,
    rows: &[TokenRow<'_>],
    issues: &mut Vec<ValidationIssue>,
) -> (bool, u32) {
    let mut ok = true;
    let mut words: Vec<u32> = Vec::new();
    let mut mwt_intervals: Vec<(u32, u32, Option<usize>, String)> = Vec::new();
    let mut last_interval_start: Option<(u32, u32)> = None;
    let mut covered_mwt_words: BTreeSet<u32> = BTreeSet::new();
    let mut current_word_id: u32 = 0;
    let mut next_empty_id: u32 = 1;

    for row in rows {
        let raw_id = row.cols[0];
        let tid = Some(raw_id.to_string());
        let Some(kind) = row.id_kind else {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "invalid-word-id",
                Some(sent_idx),
                row.line_no,
                tid,
                format!("unexpected CoNLL-U ID format '{raw_id}'"),
            ));
            ok = false;
            continue;
        };

        if !matches!(kind, ParsedIdKind::Empty { .. }) {
            next_empty_id = 1;
        }

        match kind {
            ParsedIdKind::Word(w_id) => {
                current_word_id = w_id;
                words.push(w_id);
                if let Some((b, e)) = last_interval_start {
                    if w_id < b || w_id > e {
                        last_interval_start = Some((w_id, w_id));
                    }
                } else {
                    last_interval_start = Some((w_id, w_id));
                }

                // DD:DQ-40 — Validates HEAD integer syntax for regular words at Level 1.
                if !is_valid_head_syntax(row.cols[6]) {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level1,
                        "invalid-head",
                        Some(sent_idx),
                        row.line_no,
                        tid,
                        format!(
                            "invalid HEAD value '{}': expected non-negative integer",
                            row.cols[6]
                        ),
                    ));
                }
            }
            ParsedIdKind::Mwt { start, end } => {
                if end < start {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level1,
                        "reversed-word-interval",
                        Some(sent_idx),
                        row.line_no,
                        tid,
                        format!("reversed multi-word token interval '{raw_id}'"),
                    ));
                    ok = false;
                    continue;
                }
                if start == end {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level1,
                        "invalid-word-interval",
                        Some(sent_idx),
                        row.line_no,
                        tid,
                        format!(
                            "multi-word token interval '{raw_id}' must span at least two words"
                        ),
                    ));
                    ok = false;
                    continue;
                }
                let expected_min = words.last().copied().unwrap_or(0) + 1;
                if start < expected_min {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level1,
                        "misplaced-word-interval",
                        Some(sent_idx),
                        row.line_no,
                        tid.clone(),
                        format!("multi-word token interval '{raw_id}' is not placed before its first word"),
                    ));
                    ok = false;
                    continue;
                }
                if (start..=end).any(|w| covered_mwt_words.contains(&w)) {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level1,
                        "overlapping-word-intervals",
                        Some(sent_idx),
                        row.line_no,
                        tid.clone(),
                        format!(
                            "multi-word token interval '{raw_id}' overlaps with an earlier interval"
                        ),
                    ));
                    ok = false;
                } else {
                    for w in start..=end {
                        covered_mwt_words.insert(w);
                    }
                }
                last_interval_start = Some((start, end));
                mwt_intervals.push((start, end, row.line_no, raw_id.to_string()));
            }
            ParsedIdKind::Empty { major, minor } => {
                if major != current_word_id || minor != next_empty_id {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level1,
                        "misplaced-empty-node",
                        Some(sent_idx),
                        row.line_no,
                        tid.clone(),
                        format!(
                            "empty node ID '{raw_id}' out of sequence; expected '{current_word_id}.{next_empty_id}'"
                        ),
                    ));
                    ok = false;
                }
                if major == current_word_id
                    && let Some((tok_start, tok_end)) = last_interval_start
                    && major < tok_start
                {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level1,
                        "misplaced-empty-node",
                        Some(sent_idx),
                        row.line_no,
                        tid,
                        format!(
                            "empty node ID '{raw_id}' must occur before multi-word token '{tok_start}-{tok_end}'"
                        ),
                    ));
                    ok = false;
                }
                next_empty_id += 1;
            }
        }
    }

    let word_count = u32::try_from(words.len()).unwrap_or(u32::MAX);
    let expected_seq_ok = words
        .iter()
        .enumerate()
        .all(|(idx, &w)| u32::try_from(idx + 1).ok() == Some(w));
    if !expected_seq_ok {
        let got = words
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let expected = (1..=words.len())
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let first_line = rows.first().and_then(|r| r.line_no);
        issues.push(ValidationIssue::new(
            ValidationLevel::Level1,
            "word-id-sequence",
            Some(sent_idx),
            first_line,
            None,
            format!("word IDs must form a strictly increasing 1..N sequence: got '{got}', expected '{expected}'"),
        ));
        ok = false;
    }

    for (start, end, line_no, raw_id) in mwt_intervals {
        if start < 1 || end > word_count {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level1,
                "word-interval-out",
                Some(sent_idx),
                line_no,
                Some(raw_id.clone()),
                format!("multi-word token interval '{raw_id}' exceeds word range 1..={word_count}"),
            ));
            ok = false;
        }
    }

    (ok, word_count)
}

fn validate_level2(
    sent_idx: usize,
    comments: &[(Option<usize>, &str)],
    rows: &[TokenRow<'_>],
    word_count: u32,
    options: &ValidationOptions,
    known_sent_ids: &mut BTreeSet<String>,
    issues: &mut Vec<ValidationIssue>,
) {
    let mut all_node_ids: BTreeSet<&str> = BTreeSet::new();
    let mut word_id_set: BTreeSet<u32> = BTreeSet::new();
    for row in rows {
        match row.id_kind {
            Some(ParsedIdKind::Word(id)) => {
                all_node_ids.insert(row.cols[0]);
                word_id_set.insert(id);
            }
            Some(ParsedIdKind::Empty { .. }) => {
                all_node_ids.insert(row.cols[0]);
            }
            Some(ParsedIdKind::Mwt { .. }) | None => {}
        }
    }

    // Check MWT and Empty Node empty-column rules.
    for row in rows {
        let tid = Some(row.cols[0].to_string());
        match row.id_kind {
            Some(ParsedIdKind::Mwt { .. }) => {
                for (idx, col_name) in COL_NAMES.iter().enumerate().take(9).skip(2) {
                    if idx == 5 && row.cols[idx] == "Typo=Yes" {
                        continue;
                    }
                    if row.cols[idx] != "_" {
                        issues.push(ValidationIssue::new(
                            ValidationLevel::Level2,
                            "mwt-nonempty-field",
                            Some(sent_idx),
                            row.line_no,
                            tid.clone(),
                            format!(
                                "multi-word token line must have '_' in column {col_name}, found '{}'",
                                row.cols[idx]
                            ),
                        ));
                    }
                }
            }
            Some(ParsedIdKind::Empty { .. }) => {
                for idx in [6, 7] {
                    if row.cols[idx] != "_" {
                        issues.push(ValidationIssue::new(
                            ValidationLevel::Level2,
                            "empty-node-nonempty-field",
                            Some(sent_idx),
                            row.line_no,
                            tid.clone(),
                            format!(
                                "empty node must have '_' in column {}, found '{}'",
                                COL_NAMES[idx], row.cols[idx]
                            ),
                        ));
                    }
                }
            }
            Some(ParsedIdKind::Word(_)) | None => {}
        }
    }

    // Check HEAD references and build basic dependency tree.
    let mut head_refs_ok = true;
    let mut children: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut has_self_loop = false;

    for row in rows {
        let Some(ParsedIdKind::Word(word_id)) = row.id_kind else {
            continue;
        };
        let tid = Some(row.cols[0].to_string());
        let Ok(head) = row.cols[6].parse::<u32>() else {
            head_refs_ok = false;
            continue;
        };
        if !is_valid_head_syntax(row.cols[6]) {
            head_refs_ok = false;
            continue;
        }
        if head != 0 && !word_id_set.contains(&head) {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "unknown-head",
                Some(sent_idx),
                row.line_no,
                tid,
                format!("undefined HEAD reference '{head}'"),
            ));
            head_refs_ok = false;
            continue;
        }
        if head == word_id {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "head-self-loop",
                Some(sent_idx),
                row.line_no,
                tid,
                format!("word {word_id} cannot be its own HEAD"),
            ));
            has_self_loop = true;
            continue;
        }
        children.entry(head).or_default().push(word_id);
    }

    if head_refs_ok && !has_self_loop {
        let first_line = rows.first().and_then(|r| r.line_no);
        let roots = children.get(&0).map(Vec::as_slice).unwrap_or(&[]);
        if roots.len() > 1 {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "multiple-roots",
                Some(sent_idx),
                first_line,
                None,
                format!("sentence has multiple root words: {roots:?}"),
            ));
        }

        // BFS from virtual root 0 detects both missing root (0 roots) and dependency cycles.
        let mut reachable: BTreeSet<u32> = BTreeSet::new();
        let mut stack = vec![0u32];
        while let Some(node) = stack.pop() {
            if let Some(kids) = children.get(&node) {
                for &kid in kids {
                    if reachable.insert(kid) {
                        stack.push(kid);
                    }
                }
            }
        }
        let unreachable: Vec<u32> = (1..=word_count)
            .filter(|w| !reachable.contains(w))
            .collect();
        if !unreachable.is_empty() {
            let list = unreachable
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "non-tree",
                Some(sent_idx),
                first_line,
                None,
                format!(
                    "non-tree dependency structure: words {list} are not reachable from root 0"
                ),
            ));
        }
    }

    // Per-node UPOS, FEATS, DEPREL, and Enhanced DEPS validation.
    let mut egraph_exists = false;
    let mut egraph_parsable = true;
    let mut egraph_children: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

    for row in rows {
        let Some(kind) = row.id_kind else {
            continue;
        };
        if matches!(kind, ParsedIdKind::Mwt { .. }) {
            continue;
        }
        let is_empty = matches!(kind, ParsedIdKind::Empty { .. });
        let tid = Some(row.cols[0].to_string());

        // UPOS check (standard UD 17 tags; '_' allowed for empty nodes).
        let upos = row.cols[3];
        let upos_allowed = (is_empty && upos == "_") || UD_UPOS_TAGS.contains(&upos);
        if !upos_allowed {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "unknown-upos",
                Some(sent_idx),
                row.line_no,
                tid.clone(),
                format!("unknown UPOS tag '{upos}'"),
            ));
        }

        // FEATS check.
        check_feats(sent_idx, row.line_no, row.cols[0], row.cols[5], issues);

        // DEPREL and root consistency check (for regular words).
        if !is_empty {
            let deprel = row.cols[7];
            if !is_valid_deprel_syntax(deprel) {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level2,
                    "invalid-deprel",
                    Some(sent_idx),
                    row.line_no,
                    tid.clone(),
                    format!("invalid DEPREL value '{deprel}': expected lowercase ASCII letters with optional ':subtype'"),
                ));
            } else {
                let main_rel = deprel.split(':').next().unwrap_or(deprel);
                if !UD_UNIVERSAL_DEPRELS.contains(&main_rel) {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level2,
                        "unknown-udeprel",
                        Some(sent_idx),
                        row.line_no,
                        tid.clone(),
                        format!("unknown universal main DEPREL type '{main_rel}'"),
                    ));
                }
                if let Ok(head) = row.cols[6].parse::<u32>()
                    && is_valid_head_syntax(row.cols[6])
                {
                    if head == 0 && main_rel != "root" {
                        issues.push(ValidationIssue::new(
                            ValidationLevel::Level2,
                            "0-is-not-root",
                            Some(sent_idx),
                            row.line_no,
                            tid.clone(),
                            format!("DEPREL must be 'root' when HEAD is 0, found '{deprel}'"),
                        ));
                    } else if head != 0 && main_rel == "root" {
                        issues.push(ValidationIssue::new(
                            ValidationLevel::Level2,
                            "root-is-not-0",
                            Some(sent_idx),
                            row.line_no,
                            tid.clone(),
                            format!("DEPREL cannot be 'root' when HEAD is {head}"),
                        ));
                    }
                }
            }
        }

        // Enhanced DEPS check.
        if options.check_enhanced_deps {
            if is_empty || row.cols[8] != "_" {
                egraph_exists = true;
            }
            if row.cols[8] != "_" {
                let ok = check_enhanced_deps(
                    sent_idx,
                    row.line_no,
                    row.cols[0],
                    row.cols[8],
                    &all_node_ids,
                    &mut egraph_children,
                    issues,
                );
                if !ok {
                    egraph_parsable = false;
                }
            }
        }
    }

    // Check enhanced graph connectivity from virtual root "0".
    if options.check_enhanced_deps && egraph_exists && egraph_parsable {
        let mut reachable: BTreeSet<&str> = BTreeSet::new();
        let mut stack = vec!["0"];
        while let Some(curr) = stack.pop() {
            if let Some(kids) = egraph_children.get(curr) {
                for &kid in kids {
                    if reachable.insert(kid) {
                        stack.push(kid);
                    }
                }
            }
        }
        let unreachable: Vec<&str> = all_node_ids
            .iter()
            .copied()
            .filter(|id| !reachable.contains(id))
            .collect();
        if !unreachable.is_empty() {
            let first_line = rows.first().and_then(|r| r.line_no);
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "unconnected-egraph",
                Some(sent_idx),
                first_line,
                Some(unreachable[0].to_string()),
                format!(
                    "enhanced dependency graph is not connected; unreachable nodes: {}",
                    unreachable.join(",")
                ),
            ));
        }
    }

    // Optional metadata comment checks.
    if options.require_sent_id {
        check_sent_id_comments(sent_idx, comments, rows, known_sent_ids, issues);
    }
    if options.require_text_comment {
        check_text_comments(sent_idx, comments, rows, issues);
    }
}

fn check_feats(
    sent_idx: usize,
    line_no: Option<usize>,
    token_id: &str,
    feats: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    if feats == "_" {
        return;
    }
    let tid = Some(token_id.to_string());
    let feat_list: Vec<&str> = feats.split('|').collect();

    let lowered: Vec<String> = feat_list.iter().map(|f| f.to_ascii_lowercase()).collect();
    let mut sorted_lowered = lowered.clone();
    sorted_lowered.sort();
    if lowered != sorted_lowered {
        issues.push(ValidationIssue::new(
            ValidationLevel::Level2,
            "unsorted-features",
            Some(sent_idx),
            line_no,
            tid.clone(),
            format!(
                "morphological features must be sorted alphabetically (case-insensitive): '{feats}'"
            ),
        ));
    }

    let mut seen_attrs: BTreeSet<&str> = BTreeSet::new();
    for &entry in &feat_list {
        let Some((attr, raw_vals)) = entry.split_once('=') else {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "invalid-feature",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("spurious morphological feature '{entry}': expected Feature=Value"),
            ));
            continue;
        };
        if !is_valid_feat_name(attr) || raw_vals.is_empty() || raw_vals.contains('=') {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "invalid-feature",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!(
                    "spurious morphological feature '{entry}': feature name must match [A-Z][A-Za-z0-9]*(\\[[a-z0-9]+\\])?"
                ),
            ));
            continue;
        }
        if !seen_attrs.insert(attr) {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "repeated-feature",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("repeated morphological feature '{attr}' in '{feats}'"),
            ));
        }

        let values: Vec<&str> = raw_vals.split(',').collect();
        let mut seen_vals: BTreeSet<&str> = BTreeSet::new();
        let mut has_dup_val = false;
        for &val in &values {
            if !seen_vals.insert(val) {
                has_dup_val = true;
            }
            if !is_valid_feat_value(val) {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level2,
                    "invalid-feature-value",
                    Some(sent_idx),
                    line_no,
                    tid.clone(),
                    format!(
                        "spurious feature value '{val}' in '{entry}': must match [A-Z0-9][A-Za-z0-9]*"
                    ),
                ));
            }
        }
        if has_dup_val {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "repeated-feature-value",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("repeated feature values are disallowed in '{feats}'"),
            ));
        }

        let lowered_vals: Vec<String> = values.iter().map(|v| v.to_ascii_lowercase()).collect();
        let mut sorted_vals = lowered_vals.clone();
        sorted_vals.sort();
        if lowered_vals != sorted_vals {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "unsorted-feature-values",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("multiple values for feature '{entry}' must be sorted alphabetically"),
            ));
        }
    }
}

fn check_enhanced_deps<'a>(
    sent_idx: usize,
    line_no: Option<usize>,
    token_id: &'a str,
    deps_col: &'a str,
    all_node_ids: &BTreeSet<&str>,
    egraph_children: &mut BTreeMap<&'a str, Vec<&'a str>>,
    issues: &mut Vec<ValidationIssue>,
) -> bool {
    let tid = Some(token_id.to_string());
    let mut parsed: Vec<(&'a str, (u32, u32), &'a str)> = Vec::new();
    let mut refs_ok = true;

    for part in deps_col.split('|') {
        let Some((ehead, edeprel)) = part.split_once(':') else {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "invalid-deps",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("malformed DEPS entry '{part}' in '{deps_col}': expected head:deprel"),
            ));
            return false;
        };

        let Some(head_tuple) = parse_ehead_tuple(ehead) else {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "invalid-ehead",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("invalid enhanced head reference '{ehead}'"),
            ));
            refs_ok = false;
            continue;
        };
        if ehead != "0" && !all_node_ids.contains(ehead) {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "unknown-ehead",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("undefined enhanced head reference '{ehead}'"),
            ));
            refs_ok = false;
            continue;
        }
        parsed.push((ehead, head_tuple, edeprel));
    }

    if !refs_ok {
        return false;
    }

    let head_tuples: Vec<(u32, u32)> = parsed.iter().map(|(_, t, _)| *t).collect();
    let mut sorted_heads = head_tuples.clone();
    sorted_heads.sort();
    if head_tuples != sorted_heads {
        issues.push(ValidationIssue::new(
            ValidationLevel::Level2,
            "unsorted-deps",
            Some(sent_idx),
            line_no,
            tid.clone(),
            format!("DEPS entries must be sorted by head index: '{deps_col}'"),
        ));
    } else {
        let mut prev: Option<(&str, &str)> = None;
        for &(ehead, _, edeprel) in &parsed {
            if let Some((prev_h, prev_d)) = prev
                && prev_h == ehead
            {
                if edeprel < prev_d {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level2,
                        "unsorted-deps-2",
                        Some(sent_idx),
                        line_no,
                        tid.clone(),
                        format!(
                            "DEPS entries pointing to head '{ehead}' must be sorted by relation: '{deps_col}'"
                        ),
                    ));
                } else if edeprel == prev_d {
                    issues.push(ValidationIssue::new(
                        ValidationLevel::Level2,
                        "repeated-deps",
                        Some(sent_idx),
                        line_no,
                        tid.clone(),
                        format!("DEPS contains duplicate relation '{ehead}:{edeprel}'"),
                    ));
                }
            }
            prev = Some((ehead, edeprel));
        }
    }

    for &(ehead, _, edeprel) in &parsed {
        if ehead == token_id {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "deps-self-loop",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("self-loop in DEPS for node '{token_id}'"),
            ));
        }
        if !is_valid_edeprel_syntax(edeprel) {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "invalid-edeprel",
                Some(sent_idx),
                line_no,
                tid.clone(),
                format!("invalid enhanced dependency relation '{edeprel}' in '{deps_col}'"),
            ));
        } else {
            let main_rel = edeprel.split(':').next().unwrap_or(edeprel);
            if main_rel != "ref" && !UD_UNIVERSAL_DEPRELS.contains(&main_rel) {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level2,
                    "unknown-eudeprel",
                    Some(sent_idx),
                    line_no,
                    tid.clone(),
                    format!(
                        "unknown universal enhanced relation '{main_rel}' in '{ehead}:{edeprel}'"
                    ),
                ));
            }
            if ehead == "0" && main_rel != "root" {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level2,
                    "enhanced-0-is-not-root",
                    Some(sent_idx),
                    line_no,
                    tid.clone(),
                    format!("enhanced relation must be 'root' when head is 0, found '{edeprel}'"),
                ));
            } else if ehead != "0" && main_rel == "root" {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level2,
                    "enhanced-root-is-not-0",
                    Some(sent_idx),
                    line_no,
                    tid.clone(),
                    format!("enhanced relation cannot be 'root' when head is '{ehead}'"),
                ));
            }
        }
        egraph_children.entry(ehead).or_default().push(token_id);
    }

    true
}

fn check_sent_id_comments(
    sent_idx: usize,
    comments: &[(Option<usize>, &str)],
    rows: &[TokenRow<'_>],
    known_sent_ids: &mut BTreeSet<String>,
    issues: &mut Vec<ValidationIssue>,
) {
    let fallback_line = rows.first().and_then(|r| r.line_no);
    let mut matched: Vec<(Option<usize>, String)> = Vec::new();
    for &(line_no, line) in comments {
        let rest = line.trim_start_matches('#').trim_start();
        if let Some((raw_k, raw_v)) = rest.split_once('=')
            && raw_k.trim() == "sent_id"
        {
            let val = raw_v.trim();
            if val.is_empty() || val.chars().any(char::is_whitespace) {
                issues.push(ValidationIssue::new(
                    ValidationLevel::Level2,
                    "invalid-sent-id",
                    Some(sent_idx),
                    line_no.or(fallback_line),
                    None,
                    format!("invalid sent_id comment '{line}': value must be non-empty without whitespace"),
                ));
            } else {
                matched.push((line_no, val.to_string()));
            }
        } else if line.starts_with("# sent_id") || line.starts_with("#sent_id") {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "invalid-sent-id",
                Some(sent_idx),
                line_no.or(fallback_line),
                None,
                format!("malformed sent_id comment '{line}'"),
            ));
        }
    }

    if matched.is_empty() {
        issues.push(ValidationIssue::new(
            ValidationLevel::Level2,
            "missing-sent-id",
            Some(sent_idx),
            fallback_line,
            None,
            "missing '# sent_id = ...' comment",
        ));
    } else if matched.len() > 1 {
        issues.push(ValidationIssue::new(
            ValidationLevel::Level2,
            "multiple-sent-id",
            Some(sent_idx),
            matched[1].0.or(fallback_line),
            None,
            "multiple '# sent_id' comments in a single sentence",
        ));
    } else {
        let (line_no, sid) = &matched[0];
        if !known_sent_ids.insert(sid.clone()) {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "non-unique-sent-id",
                Some(sent_idx),
                (*line_no).or(fallback_line),
                None,
                format!("duplicate sent_id '{sid}' across sentences"),
            ));
        }
    }
}

fn check_text_comments(
    sent_idx: usize,
    comments: &[(Option<usize>, &str)],
    rows: &[TokenRow<'_>],
    issues: &mut Vec<ValidationIssue>,
) {
    let fallback_line = rows.first().and_then(|r| r.line_no);
    let mut matched: Vec<(Option<usize>, &str)> = Vec::new();
    for &(line_no, line) in comments {
        let rest = line.trim_start_matches('#').trim_start();
        if let Some((raw_k, raw_v)) = rest.split_once('=')
            && raw_k.trim() == "text"
        {
            let val = raw_v.strip_prefix(' ').unwrap_or(raw_v);
            matched.push((line_no, val));
        }
    }

    if matched.is_empty() {
        issues.push(ValidationIssue::new(
            ValidationLevel::Level2,
            "missing-text",
            Some(sent_idx),
            fallback_line,
            None,
            "missing '# text = ...' comment",
        ));
    } else if matched.len() > 1 {
        issues.push(ValidationIssue::new(
            ValidationLevel::Level2,
            "multiple-text",
            Some(sent_idx),
            matched[1].0.or(fallback_line),
            None,
            "multiple '# text' comments in a single sentence",
        ));
    } else {
        let (line_no, text_val) = matched[0];
        if text_val.is_empty() {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "empty-text",
                Some(sent_idx),
                line_no.or(fallback_line),
                None,
                "'# text' comment value must not be empty",
            ));
        } else if text_val.chars().last().is_some_and(char::is_whitespace) {
            issues.push(ValidationIssue::new(
                ValidationLevel::Level2,
                "text-trailing-whitespace",
                Some(sent_idx),
                line_no.or(fallback_line),
                None,
                "'# text' comment must not end with trailing whitespace",
            ));
        }
    }
}

fn is_positive_decimal(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && matches!(bytes[0], b'1'..=b'9')
        && bytes[1..].iter().all(u8::is_ascii_digit)
}

fn is_non_negative_decimal(s: &str) -> bool {
    s == "0" || is_positive_decimal(s)
}

fn parse_id_kind(raw: &str) -> Option<ParsedIdKind> {
    if let Some((a, b)) = raw.split_once('-') {
        if !is_positive_decimal(a) || !is_positive_decimal(b) {
            return None;
        }
        let start = a.parse::<u32>().ok()?;
        let end = b.parse::<u32>().ok()?;
        return Some(ParsedIdKind::Mwt { start, end });
    }
    if let Some((a, b)) = raw.split_once('.') {
        if !is_non_negative_decimal(a) || !is_positive_decimal(b) {
            return None;
        }
        let major = a.parse::<u32>().ok()?;
        let minor = b.parse::<u32>().ok()?;
        return Some(ParsedIdKind::Empty { major, minor });
    }
    if !is_positive_decimal(raw) {
        return None;
    }
    let id = raw.parse::<u32>().ok()?;
    Some(ParsedIdKind::Word(id))
}

fn is_valid_head_syntax(raw: &str) -> bool {
    is_non_negative_decimal(raw) && raw.parse::<u32>().is_ok()
}

fn parse_ehead_tuple(raw: &str) -> Option<(u32, u32)> {
    if let Some((a, b)) = raw.split_once('.') {
        if !is_non_negative_decimal(a) || !is_positive_decimal(b) {
            return None;
        }
        Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?))
    } else if is_non_negative_decimal(raw) {
        Some((raw.parse::<u32>().ok()?, 0))
    } else {
        None
    }
}

fn is_valid_feat_name(attr: &str) -> bool {
    let (base, layer) = match attr.split_once('[') {
        Some((b, rest)) => {
            let Some(inner) = rest.strip_suffix(']') else {
                return false;
            };
            (b, Some(inner))
        }
        None => {
            if attr.contains(']') {
                return false;
            }
            (attr, None)
        }
    };
    let bytes = base.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_uppercase() {
        return false;
    }
    if !bytes[1..].iter().all(u8::is_ascii_alphanumeric) {
        return false;
    }
    if let Some(layer_str) = layer
        && (layer_str.is_empty()
            || !layer_str
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()))
    {
        return false;
    }
    true
}

fn is_valid_feat_value(val: &str) -> bool {
    let bytes = val.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_uppercase() || bytes[0].is_ascii_digit())
        && bytes[1..].iter().all(u8::is_ascii_alphanumeric)
}

fn is_ascii_lower_word(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase())
}

fn is_valid_deprel_syntax(deprel: &str) -> bool {
    match deprel.split_once(':') {
        Some((main_rel, sub)) => is_ascii_lower_word(main_rel) && is_ascii_lower_word(sub),
        None => is_ascii_lower_word(deprel),
    }
}

fn is_valid_edeprel_lexical_part(part: &str) -> bool {
    if part.is_empty() || part.starts_with('_') || part.ends_with('_') || part.contains("__") {
        return false;
    }
    part.chars().all(|c| {
        c == '_'
            || c.is_lowercase()
            || (c.is_alphabetic() && !c.is_uppercase())
            || (!c.is_alphanumeric()
                && !c.is_whitespace()
                && !c.is_ascii_punctuation()
                && !c.is_control())
    })
}

fn is_valid_edeprel_syntax(edeprel: &str) -> bool {
    let parts: Vec<&str> = edeprel.split(':').collect();
    match parts.as_slice() {
        [main] => is_ascii_lower_word(main),
        [main, p2] => {
            is_ascii_lower_word(main)
                && (is_ascii_lower_word(p2) || is_valid_edeprel_lexical_part(p2))
        }
        [main, p2, p3] => {
            is_ascii_lower_word(main)
                && ((is_ascii_lower_word(p2) && is_valid_edeprel_lexical_part(p3))
                    || (is_valid_edeprel_lexical_part(p2) && is_ascii_lower_word(p3)))
        }
        [main, sub, lex, case_part] => {
            is_ascii_lower_word(main)
                && is_ascii_lower_word(sub)
                && is_valid_edeprel_lexical_part(lex)
                && is_ascii_lower_word(case_part)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::process;

    fn assert_send_sync<T: Send + Sync>() {}

    const VALID_RICH_CONLLU: &str = "\
# sent_id = s1
# text = Alice saw du parc.
1\tAlice\tAlice\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t2:nsubj\t_
2\tsaw\tsee\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t0:root\t_
3-4\tdu\t_\t_\t_\t_\t_\t_\t_\t_
3\tde\tde\tADP\t_\t_\t5\tcase\t5:case\t_
3.1\telided\telide\tVERB\t_\tNumber[psor]=Sing\t_\t_\t2:conj\t_
4\tle\tle\tDET\t_\tCase=Acc,Nom|Definite=Def\t5\tdet\t5:det\t_
5\tparc\tparc\tNOUN\t_\tNumber=Sing\t2\tobl\t2:obl:de\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t2\tpunct\t2:punct\t_

";

    #[test]
    fn validation_types_are_send_and_sync() {
        assert_send_sync::<ValidationLevel>();
        assert_send_sync::<ValidationOptions>();
        assert_send_sync::<ValidationIssue>();
        assert_send_sync::<ValidationReport>();
    }

    #[test]
    fn valid_rich_conllu_passes_level1_and_level2_and_document_validation() {
        let report = validate_conllu_str(VALID_RICH_CONLLU);
        assert!(
            report.is_valid(),
            "unexpected issues: {:?}",
            report.issues()
        );
        assert_eq!(report.error_count(), 0);

        let strict_opts = ValidationOptions::new()
            .with_require_sent_id(true)
            .with_require_text_comment(true)
            .with_require_unix_newlines(true);
        let strict_report = validate_conllu_str_with_options(VALID_RICH_CONLLU, &strict_opts);
        assert!(
            strict_report.is_valid(),
            "unexpected strict issues: {:?}",
            strict_report.issues()
        );

        let doc = CoNLL::conll2doc(VALID_RICH_CONLLU).unwrap();
        assert!(validate_document(&doc, &strict_opts).is_valid());
        assert!(validate_sentence(&doc.sentences()[0], &strict_opts).is_valid());
    }

    #[test]
    fn detects_level1_violations_and_respects_max_level_filtering() {
        // 9 columns -> number-of-columns.
        let bad_cols = "1\tHi\thi\tINTJ\t_\t_\t0\troot\t_\n\n";
        let r = validate_conllu_str(bad_cols);
        assert!(
            r.issues()
                .iter()
                .any(|i| i.code() == "number-of-columns" && i.level() == ValidationLevel::Level1)
        );

        // Single-word MWT range 1-1 -> invalid-word-interval.
        let bad_mwt = "1-1\tHi\t_\t_\t_\t_\t_\t_\t_\t_\n1\tHi\thi\tINTJ\t_\t_\t0\troot\t_\t_\n\n";
        let r = validate_conllu_str(bad_mwt);
        assert!(
            r.issues().iter().any(
                |i| i.code() == "invalid-word-interval" && i.level() == ValidationLevel::Level1
            )
        );

        // Non-integer HEAD -> Level 1 invalid-head (DQ-40).
        let bad_head = "1\tHi\thi\tBADUPOS\t_\t_\txxx\troot\t_\t_\n\n";
        let l1_opts = ValidationOptions::new().with_max_level(ValidationLevel::Level1);
        let r_l1 = validate_conllu_str_with_options(bad_head, &l1_opts);
        assert!(
            r_l1.issues()
                .iter()
                .any(|i| i.code() == "invalid-head" && i.level() == ValidationLevel::Level1)
        );
        assert!(r_l1.issues_at_level(ValidationLevel::Level2).is_empty());

        // U+FFFD replacement character -> invalid-utf, CRLF -> non-unix-newline when enabled.
        let utf_crlf = "1\t\u{FFFD}\t_\tNOUN\t_\t_\t0\troot\t_\t_\r\n\r\n";
        let unix_opts = ValidationOptions::new().with_require_unix_newlines(true);
        let r_utf = validate_conllu_str_with_options(utf_crlf, &unix_opts);
        assert!(r_utf.issues().iter().any(|i| i.code() == "invalid-utf"));
        assert!(
            r_utf
                .issues()
                .iter()
                .any(|i| i.code() == "non-unix-newline")
        );
    }

    #[test]
    fn detects_level2_tree_upos_feats_deprel_and_enhanced_deps_violations() {
        // Multiple roots, unknown UPOS, unsorted/repeated FEATS, unknown universal DEPREL, root-is-not-0.
        let broken = "\
1\tA\ta\tFAKEPOS\t_\tTense=Past|Case=Nom|Case=Acc\t0\troot\t_\t_
2\tB\tb\tNOUN\t_\tCase=Nom,Acc\t0\tnsubj\t_\t_
3\tC\tc\tVERB\t_\t_\t1\troot\t_\t_
4\tD\td\tNOUN\t_\t_\t1\tnotarel\t_\t_

";
        let r = validate_conllu_str(broken);
        let codes: BTreeSet<&str> = r.issues().iter().map(ValidationIssue::code).collect();
        assert!(codes.contains("multiple-roots"), "codes: {codes:?}");
        assert!(codes.contains("unknown-upos"), "codes: {codes:?}");
        assert!(codes.contains("unsorted-features"), "codes: {codes:?}");
        assert!(codes.contains("repeated-feature"), "codes: {codes:?}");
        assert!(
            codes.contains("unsorted-feature-values"),
            "codes: {codes:?}"
        );
        assert!(codes.contains("0-is-not-root"), "codes: {codes:?}");
        assert!(codes.contains("root-is-not-0"), "codes: {codes:?}");
        assert!(codes.contains("unknown-udeprel"), "codes: {codes:?}");

        // Cycle -> non-tree.
        let cycle = "\
1\tA\ta\tNOUN\t_\t_\t2\tdep\t_\t_
2\tB\tb\tVERB\t_\t_\t1\tdep\t_\t_

";
        let r_cycle = validate_conllu_str(cycle);
        assert!(r_cycle.issues().iter().any(|i| i.code() == "non-tree"));

        // Self-loop and unsorted DEPS + unconnected enhanced graph.
        let bad_deps = "\
1\tA\ta\tNOUN\t_\t_\t2\tnsubj\t2:nsubj|1:dep\t_
2\tB\tb\tVERB\t_\t_\t0\troot\t_\t_

";
        let r_deps = validate_conllu_str(bad_deps);
        let dep_codes: BTreeSet<&str> = r_deps.issues().iter().map(ValidationIssue::code).collect();
        assert!(dep_codes.contains("unsorted-deps"), "codes: {dep_codes:?}");
        assert!(dep_codes.contains("deps-self-loop"), "codes: {dep_codes:?}");
        assert!(
            dep_codes.contains("unconnected-egraph"),
            "codes: {dep_codes:?}"
        );
    }

    #[test]
    fn file_validation_succeeds_and_propagates_io_error_e001() {
        let tmp_path = env::temp_dir().join(format!("stanza_validate_{}.conllu", process::id()));
        fs::write(&tmp_path, VALID_RICH_CONLLU).unwrap();
        let report = validate_conllu_file(&tmp_path).unwrap();
        let _ = fs::remove_file(&tmp_path);
        assert!(report.is_valid());

        let missing = env::temp_dir().join("stanza_definitely_missing_validate_file.conllu");
        let err = validate_conllu_file(&missing).unwrap_err();
        assert_eq!(err.code(), "E001");
        assert!(matches!(err, StanzaError::Io { .. }));
    }
}
