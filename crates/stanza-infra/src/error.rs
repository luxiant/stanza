//! Unified error type and result alias for the Rust Stanza workspace.

// DD:DQ-10 — Defines non-exhaustive StanzaError with the six foundational variants and Result alias.
// DD:DQ-11 — Isolates third-party error types and provides stable classification codes without DD: leaks.
// DD:DQ-12 — Enforces deferred ID citation via StanzaError::Unimplemented for unimplemented paths.
// DD:DQ-20 — Adds layer-2 Document (E101) and Conll (E102) variants and layer error code bands.
// DD:DQ-42 — Extends layer-2 StanzaError with Tree (E103) and Vocab (E104) variants.
// DD:DQ-46 — Extends layer-3 StanzaError with Resource (E201) and Manifest (E202) variants.
// DD:DQ-62 — Extends layer-3 StanzaError with Network (E203), Checksum (E204), and Archive (E205) variants.
// DD:DQ-75 — Extends layer-4 StanzaError with Pipeline (E301), PipelineRequirement (E302), and Processor (E303) variants.
// DD:DQ-101 — Extends layer-5 StanzaError with Tensor (E401), Device (E402), Checkpoint (E403), Layer (E404), and Optimizer (E405) variants.
// DD:DQ-135 — Extends layer-6 StanzaError with Model (E406) for task-model configuration, vocabulary, and decoding errors.
// DD:DQ-171 — Extends layer-7 StanzaError with QueryParse (E501) and QueryExec (E502) variants.
// DD:DQ-199 — Extends layer-8 StanzaError with Training (E510), Dataset (E511), and Evaluation (E512) variants.

use std::path::PathBuf;

// DD:DQ-269 — Documents Result and StanzaError with layer code bands, Python differences, and offline examples.
/// Workspace-wide result alias backed by [`StanzaError`].
///
/// Every fallible operation across layers 1 through 8 returns `Result<T>` rather than panicking
/// or raising exceptions.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_infra::{Result, StanzaError};
///
/// fn check_non_empty(value: &str) -> Result<&str> {
///     if value.is_empty() {
///         return Err(StanzaError::invalid_input("value", "must not be empty"));
///     }
///     Ok(value)
/// }
///
/// # fn main() -> Result<()> {
/// assert_eq!(check_non_empty("en")?, "en");
/// assert!(check_non_empty("").is_err());
/// # Ok(())
/// # }
/// ```
pub type Result<T> = std::result::Result<T, StanzaError>;

/// Unified error enumeration shared across all eight layers of the `stanza-resf` workspace.
///
/// Error codes follow deterministic layer bands accessible via [`StanzaError::code`]:
/// `E001`–`E099` (infrastructure), `E101`–`E104` (document/CoNLL-U/tree/vocab), `E201`–`E205`
/// (resources/network/checksum/archive), `E301`–`E303` (pipeline/processor), `E401`–`E406`
/// (tensor/device/checkpoint/layer/optimizer/model), and `E501`–`E512` (query/training/dataset/eval).
///
/// External crate error types are intentionally isolated behind structured string messages
/// so public API signatures remain independent of third-party dependency upgrades.
/// Only [`std::io::Error`] is retained as an explicit error source.
///
/// # Thread Safety
///
/// `StanzaError` implements `Send + Sync + 'static`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Python exceptions (`ValueError`, `FileNotFoundError`, `ResourcesFileNotFoundError`,
/// `RuntimeError`) with a typed, `#[non_exhaustive]` Rust enum carrying stable diagnostic codes.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_infra::StanzaError;
///
/// let err = StanzaError::invalid_input("lang", "empty language code");
/// assert_eq!(err.code(), "E003");
/// assert!(err.to_string().contains("lang"));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StanzaError {
    /// Filesystem or stream I/O failure.
    #[error("I/O error during {operation}{}: {source}", format_optional_path(path))]
    Io {
        /// Short description of the I/O operation being attempted.
        operation: String,
        /// Optional filesystem path associated with the failure.
        path: Option<PathBuf>,
        /// Underlying standard library I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Serialization or deserialization failure for a structured data format.
    #[error("{format} serialization error: {message}")]
    Serialization {
        /// Data format identifier such as `"json"` or `"toml"`.
        format: &'static str,
        /// Diagnostic description of the serialization failure.
        message: String,
    },

    /// Caller-supplied argument or data violated domain constraints.
    #[error("invalid input for '{field}': {message}")]
    InvalidInput {
        /// Name of the invalid argument, field, or domain value.
        field: String,
        /// Explanation of why the input was rejected.
        message: String,
    },

    /// Environment variable or platform directory resolution failure.
    #[error("environment error for '{var}': {message}")]
    Environment {
        /// Environment variable name associated with the failure.
        var: String,
        /// Explanation of the environment resolution error.
        message: String,
    },

    /// Configuration validation or composition failure.
    #[error("configuration error: {message}")]
    Config {
        /// Explanation of the configuration failure.
        message: String,
    },

    /// Explicitly tracked unimplemented functionality tied to a deferred ledger entry.
    #[error("feature '{feature}' is not yet implemented (tracked under {deferred_id})")]
    Unimplemented {
        /// Active deferred ledger identifier in `O-<n>` form.
        deferred_id: &'static str,
        /// Name of the unimplemented feature or code path.
        feature: &'static str,
    },

    /// Document model construction, invariant, or annotation error.
    #[error("document error: {message}")]
    Document {
        /// Explanation of the document model violation.
        message: String,
    },

    /// CoNLL-U parsing or serialization error with optional 1-indexed location.
    #[error("CoNLL-U error{}: {message}", format_optional_location(*line, *column))]
    Conll {
        /// Optional 1-indexed source line number where the error occurred.
        line: Option<usize>,
        /// Optional 1-indexed field column number where the error occurred.
        column: Option<usize>,
        /// Explanation of the CoNLL-U format or consistency error.
        message: String,
    },

    /// Constituency tree or PTB S-expression parsing/mutation error with optional 1-indexed location.
    #[error("constituency tree error{}: {message}", format_optional_location(*line, *column))]
    Tree {
        /// Optional 1-indexed source line number where the error occurred.
        line: Option<usize>,
        /// Optional 1-indexed source column number where the error occurred.
        column: Option<usize>,
        /// Explanation of the constituency tree syntax or invariant error.
        message: String,
    },

    /// Vocabulary construction, lookup, or integrity validation error.
    #[error("vocabulary error: {message}")]
    Vocab {
        /// Explanation of the vocabulary error.
        message: String,
    },

    /// Resource resolution, lookup, cache path, or policy error.
    #[error("resource error: {message}")]
    Resource {
        /// Explanation of the resource error.
        message: String,
    },

    /// Resource manifest parsing, schema, or referential integrity error.
    #[error("manifest error: {message}")]
    Manifest {
        /// Explanation of the manifest error.
        message: String,
    },

    /// Remote HTTP transport, proxy, redirect, timeout, or status error.
    #[error("network error{}: {message}", format_optional_status(*status))]
    Network {
        /// Optional HTTP status code associated with the failure.
        status: Option<u16>,
        /// Explanation of the network error.
        message: String,
    },

    /// Resource integrity checksum mismatch error.
    #[error("checksum error (expected '{expected}', actual '{actual}'): {message}")]
    Checksum {
        /// Expected digest specification from the manifest.
        expected: String,
        /// Actual digest computed from the local or downloaded artifact.
        actual: String,
        /// Explanation of the checksum mismatch.
        message: String,
    },

    /// Archive format, Zip Slip security, or extraction limit error.
    #[error("archive error: {message}")]
    Archive {
        /// Explanation of the archive error.
        message: String,
    },

    /// General layer-4 pipeline orchestration, registry, or context error.
    #[error("pipeline error: {message}")]
    Pipeline {
        /// Explanation of the pipeline error.
        message: String,
    },

    /// Processor prerequisite, ordering, or cyclic dependency error.
    #[error(
        "pipeline requirement error for '{processor}'{}: {message}",
        format_optional_missing(missing)
    )]
    PipelineRequirement {
        /// Name of the processor whose requirement check failed.
        processor: String,
        /// Lexicographically sorted list of missing prerequisite identifiers.
        missing: Vec<String>,
        /// Explanation of the requirement or dependency graph failure.
        message: String,
    },

    /// Individual processor execution error.
    #[error("processor '{processor}' error: {message}")]
    Processor {
        /// Name of the processor that reported the error.
        processor: String,
        /// Explanation of the processor execution failure.
        message: String,
    },

    /// Neural tensor shape, dtype, indexing, or autograd error.
    #[error("tensor error: {message}")]
    Tensor {
        /// Explanation of the tensor operation failure.
        message: String,
    },

    /// Compute device selection, availability, or mismatch error.
    #[error("device error: {message}")]
    Device {
        /// Explanation of the compute device failure.
        message: String,
    },

    /// Model weight checkpoint format, security, or integrity error.
    #[error("checkpoint error: {message}")]
    Checkpoint {
        /// Explanation of the checkpoint loading or saving failure.
        message: String,
    },

    /// Neural network layer configuration or forward execution error.
    #[error("layer error: {message}")]
    Layer {
        /// Explanation of the neural layer failure.
        message: String,
    },

    /// Optimizer, gradient clipping, accumulation, or scheduler error.
    #[error("optimizer error: {message}")]
    Optimizer {
        /// Explanation of the optimizer or scheduler failure.
        message: String,
    },

    /// Task-specific neural model configuration, vocabulary, or decoding error.
    #[error("model '{model}' error: {message}")]
    Model {
        /// Logical name of the task model that reported the error.
        model: String,
        /// Explanation of the task model failure.
        message: String,
    },

    /// Pattern query DSL syntax, compilation, or unsupported construct error.
    #[error("query parse error in '{engine}'{}: {message}", format_optional_position(*position))]
    QueryParse {
        /// Logical name of the query engine (e.g., `"tokensregex"`, `"semgrex"`, `"ssurgeon"`).
        engine: String,
        /// Optional 1-indexed character position where parsing failed.
        position: Option<usize>,
        /// Explanation of the syntax or compilation failure.
        message: String,
    },

    /// Pattern query matching, graph rewriting, or execution guard error.
    #[error("query execution error in '{engine}': {message}")]
    QueryExec {
        /// Logical name of the query engine that reported the failure.
        engine: String,
        /// Explanation of the runtime query or rewrite failure.
        message: String,
    },

    /// Training loop configuration, autograd step, checkpointing, or resume error.
    #[error("training error: {message}")]
    Training {
        /// Explanation of the training execution failure.
        message: String,
    },

    /// Dataset indexing, batching, or dataloader configuration error.
    #[error("dataset error: {message}")]
    Dataset {
        /// Explanation of the dataset or dataloader failure.
        message: String,
    },

    /// Evaluation metric, confusion matrix, or extended UD validation error.
    #[error("evaluation error: {message}")]
    Evaluation {
        /// Explanation of the evaluation or validation failure.
        message: String,
    },
}

impl StanzaError {
    /// Constructs a [`StanzaError::Io`] variant.
    pub fn io(operation: impl Into<String>, path: Option<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            operation: operation.into(),
            path,
            source,
        }
    }

    /// Constructs a [`StanzaError::Serialization`] variant.
    pub fn serialization(format: &'static str, message: impl Into<String>) -> Self {
        Self::Serialization {
            format,
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::InvalidInput`] variant.
    pub fn invalid_input(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidInput {
            field: field.into(),
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Environment`] variant.
    pub fn environment(var: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Environment {
            var: var.into(),
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Config`] variant.
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Unimplemented`] variant citing an active deferred ID.
    pub const fn unimplemented(deferred_id: &'static str, feature: &'static str) -> Self {
        Self::Unimplemented {
            deferred_id,
            feature,
        }
    }

    /// Constructs a [`StanzaError::Document`] variant.
    pub fn document(message: impl Into<String>) -> Self {
        Self::Document {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Conll`] variant with optional 1-indexed line and column.
    pub fn conll(line: Option<usize>, column: Option<usize>, message: impl Into<String>) -> Self {
        Self::Conll {
            line,
            column,
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Tree`] variant with optional 1-indexed line and column.
    pub fn tree(line: Option<usize>, column: Option<usize>, message: impl Into<String>) -> Self {
        Self::Tree {
            line,
            column,
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Vocab`] variant.
    pub fn vocab(message: impl Into<String>) -> Self {
        Self::Vocab {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Resource`] variant.
    pub fn resource(message: impl Into<String>) -> Self {
        Self::Resource {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Manifest`] variant.
    pub fn manifest(message: impl Into<String>) -> Self {
        Self::Manifest {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Network`] variant with an optional HTTP status code.
    pub fn network(status: Option<u16>, message: impl Into<String>) -> Self {
        Self::Network {
            status,
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Checksum`] variant.
    pub fn checksum(
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::Checksum {
            expected: expected.into(),
            actual: actual.into(),
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Archive`] variant.
    pub fn archive(message: impl Into<String>) -> Self {
        Self::Archive {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Pipeline`] variant.
    pub fn pipeline(message: impl Into<String>) -> Self {
        Self::Pipeline {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::PipelineRequirement`] variant.
    pub fn pipeline_requirement(
        processor: impl Into<String>,
        missing: Vec<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::PipelineRequirement {
            processor: processor.into(),
            missing,
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Processor`] variant.
    pub fn processor(processor: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Processor {
            processor: processor.into(),
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Tensor`] variant.
    pub fn tensor(message: impl Into<String>) -> Self {
        Self::Tensor {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Device`] variant.
    pub fn device(message: impl Into<String>) -> Self {
        Self::Device {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Checkpoint`] variant.
    pub fn checkpoint(message: impl Into<String>) -> Self {
        Self::Checkpoint {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Layer`] variant.
    pub fn layer(message: impl Into<String>) -> Self {
        Self::Layer {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Optimizer`] variant.
    pub fn optimizer(message: impl Into<String>) -> Self {
        Self::Optimizer {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Model`] variant.
    pub fn model(model: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Model {
            model: model.into(),
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::QueryParse`] variant with an optional 1-indexed position.
    pub fn query_parse(
        engine: impl Into<String>,
        position: Option<usize>,
        message: impl Into<String>,
    ) -> Self {
        Self::QueryParse {
            engine: engine.into(),
            position,
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::QueryExec`] variant.
    pub fn query_exec(engine: impl Into<String>, message: impl Into<String>) -> Self {
        Self::QueryExec {
            engine: engine.into(),
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Training`] variant.
    pub fn training(message: impl Into<String>) -> Self {
        Self::Training {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Dataset`] variant.
    pub fn dataset(message: impl Into<String>) -> Self {
        Self::Dataset {
            message: message.into(),
        }
    }

    /// Constructs a [`StanzaError::Evaluation`] variant.
    pub fn evaluation(message: impl Into<String>) -> Self {
        Self::Evaluation {
            message: message.into(),
        }
    }

    /// Returns the stable machine-readable error classification code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Io { .. } => "E001",
            Self::Serialization { .. } => "E002",
            Self::InvalidInput { .. } => "E003",
            Self::Environment { .. } => "E004",
            Self::Config { .. } => "E005",
            Self::Unimplemented { .. } => "E099",
            Self::Document { .. } => "E101",
            Self::Conll { .. } => "E102",
            Self::Tree { .. } => "E103",
            Self::Vocab { .. } => "E104",
            Self::Resource { .. } => "E201",
            Self::Manifest { .. } => "E202",
            Self::Network { .. } => "E203",
            Self::Checksum { .. } => "E204",
            Self::Archive { .. } => "E205",
            Self::Pipeline { .. } => "E301",
            Self::PipelineRequirement { .. } => "E302",
            Self::Processor { .. } => "E303",
            Self::Tensor { .. } => "E401",
            Self::Device { .. } => "E402",
            Self::Checkpoint { .. } => "E403",
            Self::Layer { .. } => "E404",
            Self::Optimizer { .. } => "E405",
            Self::Model { .. } => "E406",
            Self::QueryParse { .. } => "E501",
            Self::QueryExec { .. } => "E502",
            Self::Training { .. } => "E510",
            Self::Dataset { .. } => "E511",
            Self::Evaluation { .. } => "E512",
        }
    }
}

fn format_optional_path(path: &Option<PathBuf>) -> String {
    match path {
        Some(p) => format!(" on '{}'", p.display()),
        None => String::new(),
    }
}

fn format_optional_location(line: Option<usize>, column: Option<usize>) -> String {
    match (line, column) {
        (Some(l), Some(c)) => format!(" at line {l}, column {c}"),
        (Some(l), None) => format!(" at line {l}"),
        (None, Some(c)) => format!(" at column {c}"),
        (None, None) => String::new(),
    }
}

fn format_optional_status(status: Option<u16>) -> String {
    match status {
        Some(code) => format!(" (HTTP {code})"),
        None => String::new(),
    }
}

fn format_optional_missing(missing: &[String]) -> String {
    if missing.is_empty() {
        String::new()
    } else {
        format!(" (missing: {})", missing.join(", "))
    }
}

fn format_optional_position(position: Option<usize>) -> String {
    match position {
        Some(pos) => format!(" at position {pos}"),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn error_codes_and_display_outputs_match_contract() {
        let io_with_path = StanzaError::io(
            "read file",
            Some(PathBuf::from("/tmp/missing.json")),
            std::io::Error::new(std::io::ErrorKind::NotFound, "file not found"),
        );
        let io_without_path = StanzaError::io(
            "flush buffer",
            None,
            std::io::Error::new(std::io::ErrorKind::BrokenPipe, "broken pipe"),
        );
        let serialization = StanzaError::serialization("json", "unexpected end of input");
        let invalid_input = StanzaError::invalid_input("lang", "must not be empty");
        let environment = StanzaError::environment("STANZA_RESOURCES_DIR", "empty value");
        let config = StanzaError::config("missing processor entry");
        let unimplemented = StanzaError::unimplemented("O-1", "example feature");
        let document = StanzaError::document("invalid NER tag prefix");
        let conll_full = StanzaError::conll(Some(12), Some(7), "invalid HEAD value");
        let conll_line = StanzaError::conll(Some(4), None, "expected 10 columns");
        let conll_col = StanzaError::conll(None, Some(1), "malformed ID");
        let conll_none = StanzaError::conll(None, None, "unexpected end of sentence");
        let tree_full = StanzaError::tree(Some(2), Some(9), "unclosed parenthesis");
        let tree_line = StanzaError::tree(Some(5), None, "empty parentheses");
        let tree_col = StanzaError::tree(None, Some(3), "trailing token");
        let tree_none = StanzaError::tree(None, None, "replacement word count mismatch");
        let vocab = StanzaError::vocab("vocabulary ID 99 out of bounds");
        let resource = StanzaError::resource("unknown language 'xx'");
        let manifest = StanzaError::manifest("circular language alias detected");
        let network_status = StanzaError::network(Some(404), "model file not found");
        let network_transport = StanzaError::network(None, "connection timed out");
        let checksum = StanzaError::checksum(
            "d41d8cd98f00b204e9800998ecf8427e",
            "00000000000000000000000000000000",
            "MD5 mismatch for en/default.zip",
        );
        let archive = StanzaError::archive("zip entry escapes target directory");
        let pipeline = StanzaError::pipeline("processor 'pos' is not registered");
        let pipeline_req_missing = StanzaError::pipeline_requirement(
            "depparse",
            vec!["lemma".to_string(), "pos".to_string()],
            "unmet prerequisites",
        );
        let pipeline_req_cycle =
            StanzaError::pipeline_requirement("custom_a", Vec::new(), "cyclic dependency detected");
        let processor = StanzaError::processor("tokenize", "invalid pretokenized payload");
        let tensor = StanzaError::tensor("backward requires a scalar float tensor");
        let device = StanzaError::device("CUDA device 0 is unavailable");
        let checkpoint = StanzaError::checkpoint("disallowed pickle global symbol os.system");
        let layer = StanzaError::layer("dropout probability must be in [0.0, 1.0)");
        let optimizer = StanzaError::optimizer("non-finite gradient detected before step");
        let model = StanzaError::model("tokenize", "missing required config key 'hidden_dim'");
        let query_parse_pos =
            StanzaError::query_parse("tokensregex", Some(14), "unclosed character bracket");
        let query_parse_none =
            StanzaError::query_parse("semgrex", None, "lookaround assertions are not supported");
        let query_exec = StanzaError::query_exec("ssurgeon", "max_iterations limit exceeded");
        let training = StanzaError::training("model has zero trainable parameters");
        let dataset = StanzaError::dataset("batch_size must be at least 1");
        let evaluation = StanzaError::evaluation("gold and predicted sentence counts differ");

        let cases: [(&StanzaError, &str, bool); 39] = [
            (&io_with_path, "E001", true),
            (&io_without_path, "E001", true),
            (&serialization, "E002", false),
            (&invalid_input, "E003", false),
            (&environment, "E004", false),
            (&config, "E005", false),
            (&unimplemented, "E099", false),
            (&document, "E101", false),
            (&conll_full, "E102", false),
            (&conll_line, "E102", false),
            (&conll_col, "E102", false),
            (&conll_none, "E102", false),
            (&tree_full, "E103", false),
            (&tree_line, "E103", false),
            (&tree_col, "E103", false),
            (&tree_none, "E103", false),
            (&vocab, "E104", false),
            (&resource, "E201", false),
            (&manifest, "E202", false),
            (&network_status, "E203", false),
            (&network_transport, "E203", false),
            (&checksum, "E204", false),
            (&archive, "E205", false),
            (&pipeline, "E301", false),
            (&pipeline_req_missing, "E302", false),
            (&pipeline_req_cycle, "E302", false),
            (&processor, "E303", false),
            (&tensor, "E401", false),
            (&device, "E402", false),
            (&checkpoint, "E403", false),
            (&layer, "E404", false),
            (&optimizer, "E405", false),
            (&model, "E406", false),
            (&query_parse_pos, "E501", false),
            (&query_parse_none, "E501", false),
            (&query_exec, "E502", false),
            (&training, "E510", false),
            (&dataset, "E511", false),
            (&evaluation, "E512", false),
        ];

        for (err, expected_code, expects_source) in cases {
            assert_eq!(err.code(), expected_code);
            assert_eq!(err.source().is_some(), expects_source);
            let rendered = err.to_string();
            assert!(!rendered.is_empty());
            assert!(
                !rendered.contains("DD:"),
                "Display output must never contain DD: markers: {rendered}"
            );
        }

        assert!(io_with_path.to_string().contains("/tmp/missing.json"));
        assert!(!io_without_path.to_string().contains(" on '"));
        assert!(unimplemented.to_string().contains("O-1"));
        assert_eq!(
            document.to_string(),
            "document error: invalid NER tag prefix"
        );
        assert_eq!(
            conll_full.to_string(),
            "CoNLL-U error at line 12, column 7: invalid HEAD value"
        );
        assert_eq!(
            conll_line.to_string(),
            "CoNLL-U error at line 4: expected 10 columns"
        );
        assert_eq!(
            conll_col.to_string(),
            "CoNLL-U error at column 1: malformed ID"
        );
        assert_eq!(
            conll_none.to_string(),
            "CoNLL-U error: unexpected end of sentence"
        );
        assert_eq!(
            tree_full.to_string(),
            "constituency tree error at line 2, column 9: unclosed parenthesis"
        );
        assert_eq!(
            tree_line.to_string(),
            "constituency tree error at line 5: empty parentheses"
        );
        assert_eq!(
            tree_col.to_string(),
            "constituency tree error at column 3: trailing token"
        );
        assert_eq!(
            tree_none.to_string(),
            "constituency tree error: replacement word count mismatch"
        );
        assert_eq!(
            vocab.to_string(),
            "vocabulary error: vocabulary ID 99 out of bounds"
        );
        assert_eq!(
            resource.to_string(),
            "resource error: unknown language 'xx'"
        );
        assert_eq!(
            manifest.to_string(),
            "manifest error: circular language alias detected"
        );
        assert_eq!(
            network_status.to_string(),
            "network error (HTTP 404): model file not found"
        );
        assert_eq!(
            network_transport.to_string(),
            "network error: connection timed out"
        );
        assert_eq!(
            checksum.to_string(),
            "checksum error (expected 'd41d8cd98f00b204e9800998ecf8427e', actual '00000000000000000000000000000000'): MD5 mismatch for en/default.zip"
        );
        assert_eq!(
            archive.to_string(),
            "archive error: zip entry escapes target directory"
        );
        assert_eq!(
            pipeline.to_string(),
            "pipeline error: processor 'pos' is not registered"
        );
        assert_eq!(
            pipeline_req_missing.to_string(),
            "pipeline requirement error for 'depparse' (missing: lemma, pos): unmet prerequisites"
        );
        assert_eq!(
            pipeline_req_cycle.to_string(),
            "pipeline requirement error for 'custom_a': cyclic dependency detected"
        );
        assert_eq!(
            processor.to_string(),
            "processor 'tokenize' error: invalid pretokenized payload"
        );
        assert_eq!(
            tensor.to_string(),
            "tensor error: backward requires a scalar float tensor"
        );
        assert_eq!(
            device.to_string(),
            "device error: CUDA device 0 is unavailable"
        );
        assert_eq!(
            checkpoint.to_string(),
            "checkpoint error: disallowed pickle global symbol os.system"
        );
        assert_eq!(
            layer.to_string(),
            "layer error: dropout probability must be in [0.0, 1.0)"
        );
        assert_eq!(
            optimizer.to_string(),
            "optimizer error: non-finite gradient detected before step"
        );
        assert_eq!(
            model.to_string(),
            "model 'tokenize' error: missing required config key 'hidden_dim'"
        );
        assert_eq!(
            query_parse_pos.to_string(),
            "query parse error in 'tokensregex' at position 14: unclosed character bracket"
        );
        assert_eq!(
            query_parse_none.to_string(),
            "query parse error in 'semgrex': lookaround assertions are not supported"
        );
        assert_eq!(
            query_exec.to_string(),
            "query execution error in 'ssurgeon': max_iterations limit exceeded"
        );
        assert_eq!(
            training.to_string(),
            "training error: model has zero trainable parameters"
        );
        assert_eq!(
            dataset.to_string(),
            "dataset error: batch_size must be at least 1"
        );
        assert_eq!(
            evaluation.to_string(),
            "evaluation error: gold and predicted sentence counts differ"
        );
    }
}
