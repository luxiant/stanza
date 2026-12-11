//! Subscriber-free `tracing` diagnostic helpers for the Stanza workspace.
//!
//! This module emits structured diagnostic events through `tracing` without installing
//! or mutating any global tracing subscriber. Host applications retain full control
//! over log filtering, formatting, and sink registration.

// DD:DQ-15 — Emits structured tracing diagnostics without initializing a global subscriber.

/// Emits a structured warning diagnostic event tagged with a domain code.
pub fn warn_with_code(code: &str, message: &str) {
    tracing::warn!(target: "stanza", code = %code, "{message}");
}

/// Emits a structured informational diagnostic event tagged with a domain code.
pub fn info_with_code(code: &str, message: &str) {
    tracing::info!(target: "stanza", code = %code, "{message}");
}

/// Emits a structured debug diagnostic event tagged with a domain code.
pub fn debug_with_code(code: &str, message: &str) {
    tracing::debug!(target: "stanza", code = %code, "{message}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_helpers_do_not_panic_without_subscriber() {
        warn_with_code("W001", "warning without subscriber");
        info_with_code("I001", "info without subscriber");
        debug_with_code("D001", "debug without subscriber");
    }
}
