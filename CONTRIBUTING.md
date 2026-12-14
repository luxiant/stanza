# Contributing to `stanza-resf`

Thank you for your interest in contributing to `stanza-resf`. This guide describes local verification commands, real-model parity testing, hardware and platform verification priorities, and engineering rules enforced across the workspace.

## Development & Local Verification

The workspace requires Rust 1.95.0 or later (`edition = "2024"`). On memory-constrained hosts, serialize Cargo jobs and test threads with `CARGO_BUILD_JOBS=1 RUST_TEST_THREADS=1`.

Run the standard verification sequence before opening a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p stanza-resf --features cli --all-targets -- -D warnings
cargo test --workspace
cargo test -p stanza-resf --features cli
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc -p stanza-resf --features cli --no-deps
```

Run the bundled offline examples to verify top-level facade ergonomics:

```bash
cargo run --example offline_pipeline_and_query
cargo run --example train_and_export
```

## Running Real-Model Parity Tests

Integration tests that load official Stanford Stanza `.pt` models and compare outputs against Python Stanza `v1.15.1` baselines live in [tests/real_model_parity.rs](tests/real_model_parity.rs) and are marked `#[ignore]` so default `cargo test --workspace` runs completely offline.

Store downloaded models, converted `safetensors` bundles, and Python baseline files outside the repository using `STANZA_PARITY_DIR` (defaults to `<temp_dir>/stanza-parity`):

```bash
export STANZA_PARITY_DIR=/tmp/stanza-parity
cargo test --test real_model_parity --features cli -- --ignored --nocapture --test-threads=1
```

Never commit model weight binaries (`.pt`, `.pth`, `.safetensors`, `.bin`), downloaded archives, or local datasets to Git.

## Community Verification Priorities (`1.0.0`)

Because local release verification ran on a single Linux `x86_64` CPU host with 7.4 GiB RAM, five environments remain unverified locally. Reports, fixes, and test logs for any of these areas are especially helpful:

1. **NVIDIA CUDA (`--features cuda`)**:
   ```bash
   cargo check --workspace --features cuda
   cargo test --workspace --features cuda
   ```
   Include GPU model, driver/CUDA toolkit version, and any inference or training results with `--device cuda:0`.

2. **Apple Silicon Metal (`--features metal`)**:
   ```bash
   cargo check --workspace --features metal
   cargo test --workspace --features metal
   ```
   Include macOS version, Apple Silicon chip, and inference results with `--device metal`.

3. **Native macOS and Windows runtime execution**:
   ```bash
   cargo test --workspace
   cargo test -p stanza-resf --features cli
   ```
   Verify atomic file replacement, path resolution (`STANZA_RESOURCES_DIR` and platform cache defaults), and `stanza-resf` CLI execution on native macOS and Windows.

4. **Large Transformer presets (`en/coref`, `default_accurate`) and long training runs**:
   Verify full inference parity against Python Stanza `v1.15.1` on hosts with 16 GiB+ RAM or GPU memory, simultaneous loading of all eleven processors, and multi-epoch training convergence.

5. **Additional languages beyond `en`, `es`, and multilingual `langid`**:
   Test `stanza-resf convert` and `stanza-resf run` on official `.pt` checkpoints from `resources_1.15.0.json` for other languages (for example `zh`, `ja`, `ko`, `ar`, `de`, `fr`, `ru`, `hi`) and report any checkpoint key layout, vocabulary, or post-processing discrepancies.

When opening an issue or pull request for any verification area above, please include:
- Operating system, architecture, CPU/GPU model, and available RAM
- Output of `rustc -V` and `cargo -V`
- Exact `stanza-resf` commit or crate version and Stanza model package/version
- Exact command executed and full stderr/stdout logs (without truncating error messages)

## Engineering Standards

- **Safe Rust only:** All workspace crates enforce `#![deny(unsafe_code)]`.
- **Documentation completeness:** `[workspace.lints.rust]` enforces `missing_docs = "deny"`, `deprecated = "deny"`, `future_incompatible = "deny"`, and `rustdoc::broken_intra_doc_links = "deny"`.
- **Third-party isolation:** External crate types and error types must not appear in public API signatures; isolate them behind workspace types and `StanzaError`.
- **No panics or silent fallbacks in production code:** Propagate fallible results via `Result<T, StanzaError>`. Do not use `.unwrap()`, `panic!()`, `todo!()`, `unimplemented!()`, or `.unwrap_or_default()` in production code paths.
- **Determinism:** Use `BTreeMap`/`BTreeSet` for ordered maps and explicit seeds for pseudo-random operations.
- **License:** All contributions are submitted under the Apache License, Version 2.0 ([LICENSE](LICENSE)).
