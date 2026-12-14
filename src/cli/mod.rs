//! Pure-Rust command-line interface for the `stanza-resf` binary.
//!
//! Enabled strictly via the optional `cli` Cargo feature so default library consumers
//! incur zero CLI dependencies. All third-party parser types (`clap`) remain isolated
//! inside this module, and every public symbol is `Send + Sync`.

// DD:DQ-240 — Exposes the optional stanza_resf::cli surface with Send + Sync types and clap isolation.
// DD:DQ-261 — Aligns CLI binary name, command usage, and facade references to stanza-resf.
// DD:DQ-242 — Separates stdout data output from stderr diagnostics with deterministic CliExitCode.
// DD:DQ-249 — Provides injectable CliContext and run_cli_with_context for offline deterministic tests.

mod args;
mod error;
mod eval;
mod io;
mod logging;
mod query;
mod release;
mod resources;
mod run;
mod train;
mod validate;

use std::collections::BTreeMap;
use std::fmt;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::path::Path;
use std::sync::Arc;

use clap::Parser;
use clap::error::ErrorKind;

use crate::resources::ResourceTransport;
use crate::{ResourceConfig, Result};

pub use error::{CliErrorFormat, CliExitCode};
pub use logging::{CliLogLevel, CliTracingSubscriber, resolve_log_level};

use args::{CliArgs, Command};
use error::{CliError, format_cli_error};

type EnvLookupFn = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

// DD:DQ-269 — Adds 4-part Rustdoc and cli-gated offline doctests to CliContext, run_cli, and run_cli_with_context.
/// Injectable I/O, network transport, and environment boundary for CLI execution.
///
/// Production runs construct [`CliContext::stdio`]; offline callers construct [`CliContext::new`]
/// or [`CliContext::with_stdin_str`] with in-memory buffers, a mock [`ResourceTransport`], and
/// a pure environment lookup map without mutating global process state.
///
/// # Thread Safety
///
/// `CliContext` implements `Send + Sync`.
///
/// # Examples
///
/// ```rust
/// use stanza_resf::cli::{CliContext, CliExitCode, run_cli_with_context};
///
/// let mut ctx = CliContext::with_stdin_str("", Box::new(Vec::new()), Box::new(Vec::new()));
/// let code = run_cli_with_context(["stanza-resf", "--version"], &mut ctx);
/// assert_eq!(code, CliExitCode::Success);
/// ```
pub struct CliContext {
    stdin: Box<dyn BufRead + Send + Sync>,
    stdout: Box<dyn Write + Send + Sync>,
    stderr: Box<dyn Write + Send + Sync>,
    transport: Option<Arc<dyn ResourceTransport>>,
    env_lookup: EnvLookupFn,
}

impl fmt::Debug for CliContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CliContext")
            .field("has_transport", &self.transport.is_some())
            .finish_non_exhaustive()
    }
}

impl CliContext {
    /// Creates a [`CliContext`] wired to real process `stdin`, `stdout`, `stderr`, and `std::env::var`.
    pub fn stdio() -> Self {
        Self {
            stdin: Box::new(BufReader::new(std::io::stdin())),
            stdout: Box::new(std::io::stdout()),
            stderr: Box::new(std::io::stderr()),
            transport: None,
            env_lookup: Box::new(|key| std::env::var(key).ok()),
        }
    }

    /// Creates a [`CliContext`] using custom thread-safe `stdin`, `stdout`, and `stderr` streams.
    pub fn new(
        stdin: Box<dyn BufRead + Send + Sync>,
        stdout: Box<dyn Write + Send + Sync>,
        stderr: Box<dyn Write + Send + Sync>,
    ) -> Self {
        Self {
            stdin,
            stdout,
            stderr,
            transport: None,
            env_lookup: Box::new(|key| std::env::var(key).ok()),
        }
    }

    /// Convenience constructor backed by an in-memory UTF-8 `stdin` string and custom writers.
    pub fn with_stdin_str(
        stdin_text: impl Into<String>,
        stdout: Box<dyn Write + Send + Sync>,
        stderr: Box<dyn Write + Send + Sync>,
    ) -> Self {
        let bytes = stdin_text.into().into_bytes();
        Self::new(Box::new(Cursor::new(bytes)), stdout, stderr)
    }

    /// Injects an explicit layer-3 [`ResourceTransport`] used by `download` and `run`.
    pub fn with_transport(mut self, transport: Arc<dyn ResourceTransport>) -> Self {
        self.transport = Some(transport);
        self
    }

    /// Injects a pure environment variable lookup closure (never mutating global process env).
    pub fn with_env_lookup<F>(mut self, lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String> + Send + Sync + 'static,
    {
        self.env_lookup = Box::new(lookup);
        self
    }

    /// Injects a deterministic environment variable map for offline tests.
    pub fn with_env_map(self, vars: BTreeMap<String, String>) -> Self {
        self.with_env_lookup(move |key| vars.get(key).cloned())
    }

    /// Queries an environment variable through the configured lookup closure.
    pub fn env_var(&self, key: &str) -> Option<String> {
        (self.env_lookup)(key)
    }

    /// Returns the injected [`ResourceTransport`], if any.
    pub fn transport(&self) -> Option<&Arc<dyn ResourceTransport>> {
        self.transport.as_ref()
    }

    pub(crate) fn stdin_mut(&mut self) -> &mut (dyn BufRead + Send + Sync) {
        self.stdin.as_mut()
    }

    pub(crate) fn stdout_mut(&mut self) -> &mut (dyn Write + Send + Sync) {
        self.stdout.as_mut()
    }

    pub(crate) fn stderr_mut(&mut self) -> &mut (dyn Write + Send + Sync) {
        self.stderr.as_mut()
    }

    pub(crate) fn resolve_resource_config(
        &self,
        model_dir: Option<&Path>,
    ) -> Result<ResourceConfig> {
        let mut cfg = ResourceConfig::resolve_with_env(|key| self.env_var(key), model_dir)?;
        if let Some(dir) = model_dir {
            cfg = cfg.with_model_dir(dir);
        }
        Ok(cfg)
    }
}

/// Inspects raw CLI arguments to determine the effective [`CliLogLevel`] before command parsing.
///
/// Intended for binary entry points (`src/bin/stanza-resf.rs`) installing [`CliTracingSubscriber`].
pub fn parse_log_level_from_args<I, S>(args: I) -> CliLogLevel
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let items: Vec<String> = args
        .into_iter()
        .map(|item| item.as_ref().to_string())
        .collect();
    let mut explicit: Option<CliLogLevel> = None;
    let mut quiet = false;
    let mut verbose: u8 = 0;

    let mut idx = 1usize;
    while idx < items.len() {
        let arg = items[idx].as_str();
        if arg == "--" {
            break;
        }
        if arg == "-q" || arg == "--quiet" {
            quiet = true;
        } else if arg == "--verbose" {
            verbose = verbose.saturating_add(1);
        } else if arg.starts_with("-v") && arg[1..].bytes().all(|b| b == b'v') {
            let count = u8::try_from(arg.len() - 1).unwrap_or(u8::MAX);
            verbose = verbose.saturating_add(count);
        } else if arg == "--log-level" {
            if let Some(next) = items.get(idx + 1) {
                explicit = CliLogLevel::parse_label(next);
                idx += 1;
            }
        } else if let Some(val) = arg.strip_prefix("--log-level=") {
            explicit = CliLogLevel::parse_label(val);
        }
        idx += 1;
    }

    resolve_log_level(explicit, quiet, verbose)
}

/// Runs the `stanza-resf` CLI against standard process I/O and environment variables.
///
/// # Returns
///
/// A deterministic [`CliExitCode`] (`0` success, `1` runtime error, `2` usage error, `3`
/// validation failure). Data output goes to `stdout`; diagnostics and errors go to `stderr`.
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf::cli::{CliExitCode, run_cli};
///
/// let code = run_cli(["stanza-resf", "--help"]);
/// assert_eq!(code, CliExitCode::Success);
/// ```
pub fn run_cli<I, S>(args: I) -> CliExitCode
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut ctx = CliContext::stdio();
    run_cli_with_context(args, &mut ctx)
}

/// Runs the `stanza-resf` CLI with an injected [`CliContext`].
///
/// # Returns
///
/// A deterministic [`CliExitCode`] after writing command output to the context's `stdout`
/// writer and diagnostics or formatted errors to its `stderr` writer.
///
/// # Examples
///
/// ```rust
/// use stanza_resf::cli::{CliContext, CliExitCode, run_cli_with_context};
///
/// let mut ctx = CliContext::with_stdin_str("", Box::new(Vec::new()), Box::new(Vec::new()));
/// assert_eq!(run_cli_with_context(["stanza-resf", "--help"], &mut ctx), CliExitCode::Success);
/// assert_eq!(run_cli_with_context(["stanza-resf", "unknown-cmd"], &mut ctx), CliExitCode::UsageError);
/// ```
pub fn run_cli_with_context<I, S>(args: I, ctx: &mut CliContext) -> CliExitCode
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let raw_args: Vec<String> = args.into_iter().map(Into::into).collect();
    let fallback_error_format = detect_error_format_hint(&raw_args);

    let parsed = match CliArgs::try_parse_from(&raw_args) {
        Ok(cli) => cli,
        Err(err) => {
            return handle_clap_error(err, fallback_error_format, ctx);
        }
    };

    let error_format = parsed
        .error_format
        .map(CliErrorFormat::from)
        .unwrap_or(fallback_error_format);

    let result = match parsed.command {
        Command::Download(cmd) => resources::run_download(cmd, ctx),
        Command::ListInstalled(cmd) => resources::run_list_installed(cmd, ctx),
        Command::Run(cmd) => run::run_pipeline(cmd, ctx),
        Command::Query(cmd) => query::run_query(cmd, ctx),
        Command::Validate(cmd) => validate::run_validate(cmd, ctx),
        Command::Eval(cmd) => eval::run_eval(cmd, ctx),
        Command::Train(cmd) => train::run_train(*cmd, ctx),
        Command::Convert(cmd) => release::run_convert(cmd, ctx),
        Command::Manifest(cmd) => release::run_manifest(cmd, ctx),
    };

    match result {
        Ok(exit_code) => exit_code,
        Err(cli_err) => {
            write_error_line(&cli_err, error_format, ctx);
            cli_err.exit_code()
        }
    }
}

fn handle_clap_error(
    err: clap::Error,
    error_format: CliErrorFormat,
    ctx: &mut CliContext,
) -> CliExitCode {
    match err.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
            let rendered = err.to_string();
            if ctx.stdout_mut().write_all(rendered.as_bytes()).is_err() {
                return CliExitCode::RuntimeError;
            }
            if ctx.stdout_mut().flush().is_err() {
                return CliExitCode::RuntimeError;
            }
            CliExitCode::Success
        }
        _ => {
            let message = err.to_string().trim().to_string();
            let cli_err = CliError::usage(message);
            write_error_line(&cli_err, error_format, ctx);
            CliExitCode::UsageError
        }
    }
}

fn write_error_line(err: &CliError, format: CliErrorFormat, ctx: &mut CliContext) {
    let mut rendered = format_cli_error(err, format);
    rendered.push('\n');
    if ctx.stderr_mut().write_all(rendered.as_bytes()).is_err() {
        // Best-effort stderr write; process exit code still communicates failure.
    }
    if ctx.stderr_mut().flush().is_err() {
        // Best-effort flush.
    }
}

fn detect_error_format_hint(args: &[String]) -> CliErrorFormat {
    let mut idx = 1usize;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if arg == "--" {
            break;
        }
        if arg == "--error-format" {
            if let Some(next) = args.get(idx + 1)
                && next.eq_ignore_ascii_case("json")
            {
                return CliErrorFormat::Json;
            }
            idx += 1;
        } else if let Some(val) = arg.strip_prefix("--error-format=")
            && val.eq_ignore_ascii_case("json")
        {
            return CliErrorFormat::Json;
        }
        idx += 1;
    }
    CliErrorFormat::Text
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    pub(crate) struct SharedBuffer(pub(crate) Arc<Mutex<Vec<u8>>>);

    impl SharedBuffer {
        pub(crate) fn as_string(&self) -> String {
            let bytes = self.0.lock().unwrap().clone();
            String::from_utf8(bytes).unwrap()
        }
    }

    impl Write for SharedBuffer {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    pub(crate) fn make_test_context(stdin_text: &str) -> (CliContext, SharedBuffer, SharedBuffer) {
        let stdout = SharedBuffer::default();
        let stderr = SharedBuffer::default();
        let ctx = CliContext::with_stdin_str(
            stdin_text,
            Box::new(stdout.clone()),
            Box::new(stderr.clone()),
        );
        (ctx, stdout, stderr)
    }

    #[test]
    fn public_cli_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CliExitCode>();
        assert_send_sync::<CliErrorFormat>();
        assert_send_sync::<CliLogLevel>();
        assert_send_sync::<CliTracingSubscriber>();
        assert_send_sync::<CliContext>();
    }

    #[test]
    fn help_and_version_return_success_on_stdout() {
        let (mut ctx, stdout, stderr) = make_test_context("");
        let code = run_cli_with_context(["stanza-resf", "--help"], &mut ctx);
        assert_eq!(code, CliExitCode::Success);
        assert!(stdout.as_string().contains("download"));
        assert!(stderr.as_string().is_empty());

        let (mut ctx2, stdout2, stderr2) = make_test_context("");
        let code2 = run_cli_with_context(["stanza-resf", "--version"], &mut ctx2);
        assert_eq!(code2, CliExitCode::Success);
        assert!(stdout2.as_string().contains("stanza-resf"));
        assert!(stderr2.as_string().is_empty());
    }

    #[test]
    fn usage_error_supports_json_format_without_dd_leaks() {
        let (mut ctx, stdout, stderr) = make_test_context("");
        let code = run_cli_with_context(
            ["stanza-resf", "--error-format", "json", "unknown-cmd"],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::UsageError);
        assert!(stdout.as_string().is_empty());

        let err_out = stderr.as_string();
        assert!(!err_out.contains("DD:"));
        let parsed: serde_json::Value = serde_json::from_str(&err_out).unwrap();
        assert_eq!(parsed["ok"], serde_json::Value::Bool(false));
        assert_eq!(parsed["code"], serde_json::Value::String("USAGE".into()));
    }

    #[test]
    fn parse_log_level_respects_quiet_verbose_and_explicit_flags() {
        assert_eq!(
            parse_log_level_from_args(["stanza-resf"]),
            CliLogLevel::Warn
        );
        assert_eq!(
            parse_log_level_from_args(["stanza-resf", "-v"]),
            CliLogLevel::Info
        );
        assert_eq!(
            parse_log_level_from_args(["stanza-resf", "-vv"]),
            CliLogLevel::Debug
        );
        assert_eq!(
            parse_log_level_from_args(["stanza-resf", "-vvv"]),
            CliLogLevel::Trace
        );
        assert_eq!(
            parse_log_level_from_args(["stanza-resf", "-q", "-vv"]),
            CliLogLevel::Error
        );
        assert_eq!(
            parse_log_level_from_args(["stanza-resf", "--log-level=debug"]),
            CliLogLevel::Debug
        );
        assert_eq!(
            parse_log_level_from_args(["stanza-resf", "--log-level", "off", "-q"]),
            CliLogLevel::Off
        );
    }

    #[test]
    fn resolve_resource_config_honors_explicit_model_dir_and_validates_other_env() {
        // DD:DQ-252 — Offline synthetic regression test for D-7 (explicit --model-dir without STANZA_RESOURCES_DIR).
        let ctx_empty_env =
            CliContext::with_stdin_str("", Box::new(Vec::new()), Box::new(Vec::new()))
                .with_env_lookup(|_| None);
        let custom_dir = std::path::Path::new("/tmp/custom-stanza-models");
        let cfg = ctx_empty_env
            .resolve_resource_config(Some(custom_dir))
            .expect("explicit --model-dir must resolve even when STANZA_RESOURCES_DIR is unset");
        assert_eq!(cfg.model_dir(), custom_dir);

        // Missing both --model-dir and STANZA_RESOURCES_DIR still returns E004.
        let err_missing = ctx_empty_env.resolve_resource_config(None).unwrap_err();
        assert_eq!(err_missing.code(), "E004");

        // Invalid whitespace-only STANZA_RESOURCES_URL must still fail with E004 even when --model-dir is given.
        let ctx_bad_url =
            CliContext::with_stdin_str("", Box::new(Vec::new()), Box::new(Vec::new()))
                .with_env_lookup(|k| (k == "STANZA_RESOURCES_URL").then(|| "   ".to_string()));
        let err_url = ctx_bad_url
            .resolve_resource_config(Some(custom_dir))
            .unwrap_err();
        assert_eq!(err_url.code(), "E004");
    }
}
