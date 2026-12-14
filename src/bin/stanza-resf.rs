#![deny(unsafe_code)]
//! Unified `stanza-resf` CLI binary entry point (`DQ-240`, `DQ-241`, `DQ-261`).

// DD:DQ-4 — Enforces deny(unsafe_code) at the CLI binary root.
// DD:DQ-240 — Keeps src/bin/stanza-resf.rs as a thin entry point delegating to stanza_resf::cli.
// DD:DQ-241 — Installs the pure-std CliTracingSubscriber only inside the binary process.
// DD:DQ-261 — Aligns the CLI binary entry point and crate import to stanza-resf / stanza_resf.

use std::process::ExitCode;

use stanza_resf::cli::{CliTracingSubscriber, parse_log_level_from_args, run_cli};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let log_level = parse_log_level_from_args(&args);
    let _installed = CliTracingSubscriber::install_global(log_level);
    run_cli(args).to_exit_code()
}
