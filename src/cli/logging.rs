//! Pure-`std` `tracing` subscriber for the `stanza-resf` CLI binary (`DQ-15`, `DQ-241`).

// DD:DQ-15 — Library crates never install a global subscriber; only the CLI binary opts in.
// DD:DQ-241 — Implements CliTracingSubscriber purely with std writing formatted diagnostics to stderr.

use std::fmt;
use std::io::{self, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// Log verbosity level accepted by the `stanza-resf` CLI (`DQ-241`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[non_exhaustive]
pub enum CliLogLevel {
    /// Disables all tracing event emission.
    Off,
    /// Emits `ERROR` events only.
    Error,
    /// Emits `WARN` and `ERROR` events (default).
    #[default]
    Warn,
    /// Emits `INFO`, `WARN`, and `ERROR` events.
    Info,
    /// Emits `DEBUG` and higher severity events.
    Debug,
    /// Emits all events including `TRACE`.
    Trace,
}

impl CliLogLevel {
    /// Parses a case-insensitive log level label (`off`, `error`, `warn`, `info`, `debug`, `trace`).
    pub fn parse_label(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "error" => Some(Self::Error),
            "warn" | "warning" => Some(Self::Warn),
            "info" => Some(Self::Info),
            "debug" => Some(Self::Debug),
            "trace" => Some(Self::Trace),
            _ => None,
        }
    }

    fn allows_level(self, level: &Level) -> bool {
        match self {
            Self::Off => false,
            Self::Error => *level == Level::ERROR,
            Self::Warn => *level <= Level::WARN,
            Self::Info => *level <= Level::INFO,
            Self::Debug => *level <= Level::DEBUG,
            Self::Trace => true,
        }
    }
}

/// Resolves the effective [`CliLogLevel`] from `--log-level`, `-q/--quiet`, and `-v/--verbose`.
pub fn resolve_log_level(
    explicit: Option<CliLogLevel>,
    quiet: bool,
    verbose_count: u8,
) -> CliLogLevel {
    if quiet {
        return match explicit {
            Some(CliLogLevel::Off) => CliLogLevel::Off,
            _ => CliLogLevel::Error,
        };
    }
    if let Some(level) = explicit {
        return level;
    }
    match verbose_count {
        0 => CliLogLevel::Warn,
        1 => CliLogLevel::Info,
        2 => CliLogLevel::Debug,
        _ => CliLogLevel::Trace,
    }
}

/// Minimal thread-safe `tracing` subscriber that writes diagnostics strictly to `stderr` (`DQ-241`).
#[derive(Debug)]
pub struct CliTracingSubscriber {
    max_level: CliLogLevel,
    next_span_id: AtomicU64,
    stderr_guard: Mutex<()>,
}

impl CliTracingSubscriber {
    /// Creates a new [`CliTracingSubscriber`] filtering events by `max_level`.
    pub const fn new(max_level: CliLogLevel) -> Self {
        Self {
            max_level,
            next_span_id: AtomicU64::new(1),
            stderr_guard: Mutex::new(()),
        }
    }

    /// Returns the configured maximum [`CliLogLevel`].
    pub const fn max_level(&self) -> CliLogLevel {
        self.max_level
    }

    /// Installs this subscriber as the process-wide `tracing` default.
    ///
    /// Returns `true` if installation succeeded, or `false` if another global subscriber
    /// was already installed earlier in the process lifetime.
    pub fn install_global(max_level: CliLogLevel) -> bool {
        tracing::subscriber::set_global_default(Self::new(max_level)).is_ok()
    }
}

struct FieldCollector {
    message: Option<String>,
    fields: Vec<(String, String)>,
}

impl FieldCollector {
    fn new() -> Self {
        Self {
            message: None,
            fields: Vec::new(),
        }
    }

    fn record_value(&mut self, field: &Field, rendered: String) {
        if field.name() == "message" {
            self.message = Some(rendered);
        } else {
            self.fields.push((field.name().to_string(), rendered));
        }
    }
}

impl Visit for FieldCollector {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.record_value(field, value.to_string());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.record_value(field, format!("{value:?}"));
    }
}

impl Subscriber for CliTracingSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        self.max_level.allows_level(metadata.level())
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        let raw = self.next_span_id.fetch_add(1, Ordering::Relaxed);
        Id::from_u64(if raw == 0 { 1 } else { raw })
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let meta = event.metadata();
        if !self.enabled(meta) {
            return;
        }
        let mut collector = FieldCollector::new();
        event.record(&mut collector);

        let mut line = format!("[{}] {}", meta.level(), meta.target());
        if let Some(msg) = collector.message {
            line.push_str(": ");
            line.push_str(&msg);
        }
        for (key, val) in collector.fields {
            line.push(' ');
            line.push_str(&key);
            line.push('=');
            line.push_str(&val);
        }
        line.push('\n');

        if let Ok(_guard) = self.stderr_guard.lock() {
            let mut stderr = io::stderr().lock();
            if stderr.write_all(line.as_bytes()).is_err() {
                // Best-effort stderr diagnostic write; never panic on broken pipe.
            }
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}
