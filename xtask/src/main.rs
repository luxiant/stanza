#![deny(unsafe_code)]
//! Pure-Rust governance and CI automation tool for the Stanza workspace.
//!
//! Supported commands:
//! - `cargo xtask check-ledger`: validates the five decision ledgers, `DD:` markers,
//!   deferred ID cross-references, and production banned-pattern / `unsafe` rules.
//! - `cargo xtask ci`: executes the five-stage quality and governance pipeline.

// DD:DQ-4 — Enforce memory safety at the crate root via deny(unsafe_code).
// DD:DQ-7 — Implements ledger schema and DD marker cross-validation.
// DD:DQ-8 — Implements static scanning for banned production patterns and unsafe usage.
// DD:DQ-9 — Orchestrates the five-stage CI pipeline using only std, serde, and serde_json.

mod ci;
mod ledger;
mod lexer;
mod scanner;

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::FAILURE;
    };

    let root = match workspace_root() {
        Ok(path) => path,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let result = match cmd {
        "check-ledger" if args.len() == 1 => run_check_ledger(&root),
        "ci" if args.len() == 1 => ci::run_ci(&root),
        "-h" | "--help" | "help" => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("error: unknown or malformed xtask arguments: {:?}", args);
            print_usage();
            return ExitCode::FAILURE;
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  cargo xtask check-ledger");
    eprintln!("  cargo xtask ci");
}

fn workspace_root() -> Result<PathBuf, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.parent().map(Path::to_path_buf).ok_or_else(|| {
        format!(
            "cannot determine workspace root from {}",
            manifest_dir.display()
        )
    })
}

pub(crate) fn run_check_ledger(root: &Path) -> Result<(), String> {
    let ledger_dir = root.join("docs").join("decisions");
    let ledger_summary = ledger::validate_ledger_dir(&ledger_dir)?;
    let scan_summary = scanner::scan_workspace(root, &ledger_summary)?;

    println!("=== check-ledger summary ===");
    println!("invariants: {}", ledger_summary.invariants_count);
    println!("decisions: {}", ledger_summary.decisions_count);
    println!("deferred: {}", ledger_summary.deferred_count);
    println!("rejected: {}", ledger_summary.rejected_count);
    println!("glossary: {}", ledger_summary.glossary_count);
    println!("total_ledger_entries: {}", ledger_summary.total_entries());
    println!("dd_markers: {}", scan_summary.dd_marker_count);
    println!("deferred_id_refs: {}", scan_summary.deferred_ref_count);
    println!("banned_patterns: {}", scan_summary.banned_pattern_count);
    println!("unsafe_occurrences: {}", scan_summary.unsafe_count);

    if !scan_summary.violations.is_empty() {
        eprintln!(
            "check-ledger failed with {} violation(s):",
            scan_summary.violations.len()
        );
        for violation in &scan_summary.violations {
            eprintln!("  - {violation}");
        }
        return Err(format!(
            "check-ledger found {} source violation(s)",
            scan_summary.violations.len()
        ));
    }

    println!("check-ledger: OK");
    Ok(())
}
