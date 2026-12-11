//! Five-stage CI runner for `cargo xtask ci`.

// DD:DQ-9 — Runs check-ledger, fmt, clippy, test, and rustdoc with warnings denied.

use std::env;
use std::path::Path;
use std::process::Command;

pub(crate) fn run_ci(root: &Path) -> Result<(), String> {
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());

    println!("[1/5] cargo xtask check-ledger");
    crate::run_check_ledger(root)?;

    run_cargo_step(
        "[2/5] cargo fmt --all -- --check",
        &cargo,
        root,
        &["fmt", "--all", "--", "--check"],
        &[],
    )?;

    run_cargo_step(
        "[3/5] cargo clippy --workspace --all-targets -- -D warnings",
        &cargo,
        root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        &[],
    )?;

    run_cargo_step(
        "[4/5] cargo test --workspace",
        &cargo,
        root,
        &["test", "--workspace"],
        &[],
    )?;

    run_cargo_step(
        "[5/5] RUSTDOCFLAGS=\"-D warnings\" cargo doc --workspace --no-deps",
        &cargo,
        root,
        &["doc", "--workspace", "--no-deps"],
        &[("RUSTDOCFLAGS", "-D warnings")],
    )?;

    println!("cargo xtask ci: ALL 5 STAGES PASSED");
    Ok(())
}

fn run_cargo_step(
    label: &str,
    cargo: &str,
    root: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
) -> Result<(), String> {
    println!("{label}");
    let mut cmd = Command::new(cargo);
    cmd.current_dir(root).args(args);
    for (key, value) in envs {
        cmd.env(key, value);
    }

    let status = cmd
        .status()
        .map_err(|err| format!("failed to spawn '{label}': {err}"))?;

    if !status.success() {
        return Err(format!("step failed ({status}): {label}"));
    }

    Ok(())
}
