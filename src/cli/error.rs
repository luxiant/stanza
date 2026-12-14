//! Deterministic CLI exit codes and structured error formatting.

// DD:DQ-11 — Never leaks DD: markers into rendered CLI error messages or JSON envelopes.
// DD:DQ-242 — Defines CliExitCode (0/1/2/3) and text/json structured error output formats.

use std::fmt;
use std::process::ExitCode;

use serde::Serialize;

use crate::StanzaError;

// DD:DQ-269 — Adds 4-part Rustdoc and offline doctest to CliExitCode.
/// Deterministic process exit code contract for the `stanza-resf` CLI.
///
/// Maps every CLI outcome to a stable POSIX status code (`0`, `1`, `2`, or `3`) suitable for
/// shell pipelines and automated verification scripts.
///
/// # Thread Safety
///
/// `CliExitCode` is `Copy + Send + Sync + Hash`.
///
/// # Examples
///
/// ```rust
/// use stanza_resf::cli::CliExitCode;
///
/// assert_eq!(CliExitCode::Success.code(), 0);
/// assert_eq!(CliExitCode::RuntimeError.code(), 1);
/// assert_eq!(CliExitCode::UsageError.code(), 2);
/// assert_eq!(CliExitCode::ValidationFailed.code(), 3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CliExitCode {
    /// Command completed without error (`0`).
    Success = 0,
    /// Runtime, I/O, model, resource, query, evaluation, or conversion failure (`1`).
    RuntimeError = 1,
    /// Invalid command-line arguments, flags, or configuration input (`2`).
    UsageError = 2,
    /// CoNLL-U validation completed and detected one or more violations (`3`).
    ValidationFailed = 3,
}

impl CliExitCode {
    /// Returns the numeric POSIX exit status (`0`, `1`, `2`, or `3`).
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Converts this deterministic CLI status into a standard [`ExitCode`].
    pub fn to_exit_code(self) -> ExitCode {
        ExitCode::from(self.code())
    }
}

impl From<CliExitCode> for ExitCode {
    fn from(value: CliExitCode) -> Self {
        value.to_exit_code()
    }
}

/// Output serialization format for CLI diagnostics written to `stderr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CliErrorFormat {
    /// Human-readable single-line `error[<code>]: <message>` output (default).
    #[default]
    Text,
    /// Machine-readable JSON object `{"ok":false,"code":"...","message":"..."}`.
    Json,
}

/// Internal CLI failure classifying usage errors (`2`) separately from runtime errors (`1`).
#[derive(Debug)]
pub(crate) enum CliError {
    /// Argument, flag, or configuration usage failure (`CliExitCode::UsageError`).
    Usage(String),
    /// Library or runtime failure originating from [`StanzaError`] (`CliExitCode::RuntimeError`).
    Runtime(StanzaError),
}

impl CliError {
    pub(crate) fn usage(message: impl Into<String>) -> Self {
        Self::Usage(message.into())
    }

    pub(crate) fn exit_code(&self) -> CliExitCode {
        match self {
            Self::Usage(_) => CliExitCode::UsageError,
            Self::Runtime(_) => CliExitCode::RuntimeError,
        }
    }

    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::Usage(_) => "USAGE",
            Self::Runtime(err) => err.code(),
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::Usage(msg) => msg.clone(),
            Self::Runtime(err) => err.to_string(),
        }
    }
}

impl From<StanzaError> for CliError {
    fn from(value: StanzaError) -> Self {
        Self::Runtime(value)
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}]: {}", self.code(), self.message())
    }
}

/// Result alias used internally across CLI command handlers.
pub(crate) type CliResult<T> = std::result::Result<T, CliError>;

#[derive(Debug, Serialize)]
struct JsonErrorEnvelope<'a> {
    ok: bool,
    code: &'a str,
    message: String,
}

/// Renders a [`CliError`] in the requested [`CliErrorFormat`] without trailing whitespace surprises.
pub(crate) fn format_cli_error(err: &CliError, format: CliErrorFormat) -> String {
    match format {
        CliErrorFormat::Text => format!("error[{}]: {}", err.code(), err.message()),
        CliErrorFormat::Json => {
            let envelope = JsonErrorEnvelope {
                ok: false,
                code: err.code(),
                message: err.message(),
            };
            match serde_json::to_string(&envelope) {
                Ok(rendered) => rendered,
                Err(_) => format!(
                    "{{\"ok\":false,\"code\":\"{}\",\"message\":\"failed to serialize error\"}}",
                    err.code()
                ),
            }
        }
    }
}
