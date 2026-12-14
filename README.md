# stanza-resf

[![Crates.io](https://img.shields.io/crates/v/stanza-resf.svg?style=flat)](https://crates.io/crates/stanza-resf)
[![docs.rs](https://img.shields.io/docsrs/stanza-resf?style=flat)](https://docs.rs/stanza-resf)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg?style=flat)](LICENSE)
[![Unsafe Code](https://img.shields.io/badge/unsafe-denied-brightgreen.svg?style=flat)](Cargo.toml)

`stanza-resf` (library crate `stanza_resf`) is a pure-Rust implementation of Stanford NLP Group's Python library Stanza (`v1.15.1` baseline). It provides Universal Dependencies (UD) document structures, CoNLL-U codecs, resource management, single-language and multilingual pipelines, Candle-backed neural inference and training, pattern query and rewriting engines, and evaluators in a unidirectional eight-layer workspace. Default builds execute on CPU with `#![deny(unsafe_code)]` and zero Java or Python runtime dependencies.

## Key Capabilities & Architecture

- **Memory safety and determinism:** Every workspace crate enforces `#![deny(unsafe_code)]`, stores ordered tables in `BTreeMap`, and uses explicit PRNG seeds for reproducible outputs.
- **Lock-free concurrent inference:** Loaded models, vocabularies, caches, and `Pipeline` handles implement `Send + Sync` without mutable global registries.
- **Eleven neural tasks plus two built-in processors:** Covers `tokenize`, `mwt`, `pos`, `lemma` (with contextual lemma classifiers), `depparse`, `ner`, `sentiment` (CNN and constituency-backed), `langid`, `morphseg`, `constituency` (with tree embeddings and ensembles), `coref`, plus non-neural `pretokenized` and `identity` processors.
- **Pure-Rust query, rewriting, and UD enhancement:** Implements `TokensRegex`, `Semgrex`, `Ssurgeon`, `Tregex`, `Tsurgeon`, and `UdEnhancer` without a JVM or CoreNLP server.
- **Training, evaluation, and validation:** Includes a Candle-backed training engine, task trainers for all eleven tasks plus `CharLm` and `Pretrain` builders, pure-Rust CoNLL-18, Evalb/Parseval, NER, MWT, Lemma, MorphSeg, and CoNLL-2012 Coref evaluators, and Universal Dependencies CoNLL-U Level 1–5 validation.

```text
stanza-resf (top-level facade + optional `cli` binary)
  └── stanza-resf-training  (layer 8: training engine, 11 trainers, evaluators, UD L1–5, release tools)
        └── stanza-resf-query     (layer 7: TokensRegex, Semgrex, Ssurgeon, Tregex, Tsurgeon, UdEnhancer)
              └── stanza-resf-models    (layer 6: 11 neural task models, subword tokenizer, registry)
                    └── stanza-resf-nn        (layer 5: Candle tensor adapter, layers, safe checkpoints, LoRA)
                          └── stanza-resf-pipeline  (layer 4: Processor traits, Pipeline, MultilingualPipeline)
                                └── stanza-resf-resources (layer 3: manifests, MD5, safe ZIP, downloader)
                                      └── stanza-resf-doc       (layer 2: Document, Tree, Vocab, CoNLL-U, L1–2)
                                            └── stanza-resf-infra     (layer 1: StanzaError, constants, paths)
```

## Installation & Feature Flags

Requires Rust 1.95.0 or later (`edition = "2024"`). Add `stanza-resf` to `Cargo.toml`:

```toml
[dependencies]
stanza-resf = "1.0"
```

Install the optional `stanza-resf` command-line binary:

```bash
cargo install stanza-resf --features cli
```

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Complete layers 1–8 library API on CPU (`stanza_resf`) | Pure-Rust core workspace dependencies only |
| `cli` | No | `stanza_resf::cli` module and `stanza-resf` binary (9 subcommands) | Adds optional `clap`, `serde`, `serde_json`, `toml`, `tracing` to root crate |
| `cuda` | No | NVIDIA CUDA backend forwarding (`stanza-resf-nn`, `stanza-resf-models`, `stanza-resf-training`) | Enables `candle-core/cuda` and `candle-nn/cuda` (requires CUDA toolkit) |
| `metal` | No | Apple Silicon Metal backend forwarding (`stanza-resf-nn`, `stanza-resf-models`, `stanza-resf-training`) | Enables `candle-core/metal` and `candle-nn/metal` (macOS only) |

## Quick Start

### Offline Library Usage

Parse CoNLL-U in memory, run non-neural processors, and execute pattern queries without network access or model downloads:

```rust
use stanza_resf::pipeline::{IdentityLemmatizer, PretokenizedTokenizer};
use stanza_resf::{CoNLL, Pipeline, SemgrexPattern, TokensRegexPattern};

fn main() -> stanza_resf::Result<()> {
    let conllu = concat!(
        "# sent_id = 1\n",
        "# text = Cats sleep.\n",
        "1\tCats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
        "2\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No\n",
        "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
    );

    let doc = CoNLL::conll2doc(conllu)?;
    let nouns = TokensRegexPattern::compile("[{upos:NOUN}]")?.find_doc(&doc)?;
    let subjects = SemgrexPattern::compile("{upos:VERB} >nsubj {upos:NOUN}")?.find_doc(&doc)?;
    assert_eq!(nouns.total_matches(), 1);
    assert_eq!(subjects.total_matches(), 1);

    let pipe = Pipeline::from_processors(
        "en",
        vec![
            Box::new(PretokenizedTokenizer::new()),
            Box::new(IdentityLemmatizer::new()),
        ],
    )?;
    let annotated = pipe.process("Cats sleep")?;
    assert_eq!(annotated.sentences()[0].words().count(), 2);
    Ok(())
}
```

### Pretrained Model Inference

Download official Stanford Stanza models and run the default neural pipeline:

```rust
use stanza_resf::{Pipeline, default_pipeline_options, download};

fn main() -> stanza_resf::Result<()> {
    download("en")?;
    let pipe = Pipeline::with_options(default_pipeline_options("en"))?;
    let doc = pipe.process("Stanford University is in California.")?;
    println!("{}", stanza_resf::CoNLL::doc2conll_text(&doc));
    Ok(())
}
```

### Command-Line Interface

```bash
stanza-resf download en
printf "Stanford University is in California.\n" | stanza-resf run -l en | stanza-resf validate -
stanza-resf convert ./pt_models ./safetensors_models
```

See [docs/reference/cli.md](docs/reference/cli.md) for all nine subcommands, flags, exit codes, and shell pipeline recipes.

## Model Formats & Security

- **Canonical `safetensors` format:** Training and conversion write canonical open `safetensors` single files or bundle directories (`weights.safetensors`, `metadata.json`, optional `vocab.json`).
- **Non-executing `.pt` loader:** Official PyTorch `.pt`/`.pth` checkpoints (both ZIP archives and legacy sequential containers) load through a strict whitelist parser that extracts tensor metadata and storage offsets without executing Python Pickle bytecode. Disallowed opcodes and oversized structures return `StanzaError::Checkpoint` (`E403`).
- **Two-phase safe archive extraction:** `default.zip` extraction verifies MD5 digests, rejects path-traversal (`..`, absolute paths, symlinks), and enforces entry count and uncompressed byte caps before writing files.

## Compatibility with Python Stanza (`v1.15.1`)

`stanza-resf` preserves core Stanza surface types (`Document`, `Sentence`, `Token`, `Word`, `Span`, `CoNLL`, `Pipeline`, `MultilingualPipeline`, `DownloadMethod`, `download`), `STANZA_*` environment variables, and CoNLL-U conventions. On Linux `x86_64` CPU, official `resources_1.15.0.json` `.pt` checkpoints for English (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`, `ner`, `sentiment`, `constituency`), Spanish (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`), and multilingual `langid` have been converted losslessly to `safetensors` (zero elementwise error) and verified for exact discrete label agreement against Python Stanza `v1.15.1`.

| Aspect | Python Stanza (`v1.15.1`) | `stanza-resf` (`1.0`) |
| --- | --- | --- |
| Error handling | Exceptions | Typed `Result<T, StanzaError>` with layer error codes (`E001`–`E512`) |
| Ownership & concurrency | Parent back-pointers, GIL-bound | Single ownership, `Send + Sync` lock-free inference |
| Checkpoint loading | `torch.load` (Pickle execution) | Non-executing whitelist `.pt` reader + canonical `safetensors` |
| Pattern query & evaluation | Java CoreNLP server & external scripts | Pure-Rust `stanza-resf-query` and `stanza-resf-training::eval` |
| Intentional exclusions | CoreNLP bridge, Pickle exec, `spacy`/`jieba`/`sudachipy` | Permanently omitted |

## Workspace Crates & Documentation

Most users should depend on `stanza-resf`, which re-exports core types directly at the crate root without a `prelude` module.

| Crate | Layer / Role | Documentation |
| --- | --- | --- |
| `stanza-resf` | Top-level facade and optional `cli` binary | [docs.rs/stanza-resf](https://docs.rs/stanza-resf) |
| [`stanza-resf-infra`](crates/stanza-infra/README.md) | Layer 1: `StanzaError`, constants, paths, JSON/TOML, diagnostics | [docs.rs/stanza-resf-infra](https://docs.rs/stanza-resf-infra) |
| [`stanza-resf-doc`](crates/stanza-doc/README.md) | Layer 2: `Document`, `Tree`, `Vocab`, CoNLL-U codec, UD L1–2 validation | [docs.rs/stanza-resf-doc](https://docs.rs/stanza-resf-doc) |
| [`stanza-resf-resources`](crates/stanza-resources/README.md) | Layer 3: manifests, language catalog, MD5, safe ZIP, HTTP downloader | [docs.rs/stanza-resf-resources](https://docs.rs/stanza-resf-resources) |
| [`stanza-resf-pipeline`](crates/stanza-pipeline/README.md) | Layer 4: `Processor`, `ProcessorRegistry`, `Pipeline`, `MultilingualPipeline` | [docs.rs/stanza-resf-pipeline](https://docs.rs/stanza-resf-pipeline) |
| [`stanza-resf-nn`](crates/stanza-nn/README.md) | Layer 5: Candle tensor adapter, layers, safe checkpoints, `FoundationCache`, LoRA | [docs.rs/stanza-resf-nn](https://docs.rs/stanza-resf-nn) |
| [`stanza-resf-models`](crates/stanza-models/README.md) | Layer 6: 11 neural task models, `HfSubwordTokenizer`, default registry | [docs.rs/stanza-resf-models](https://docs.rs/stanza-resf-models) |
| [`stanza-resf-query`](crates/stanza-query/README.md) | Layer 7: `TokensRegex`, `Semgrex`, `Ssurgeon`, `Tregex`, `Tsurgeon`, `UdEnhancer` | [docs.rs/stanza-resf-query](https://docs.rs/stanza-resf-query) |
| [`stanza-resf-training`](crates/stanza-training/README.md) | Layer 8: training engine, 11 trainers, evaluators, UD L1–5, release tools | [docs.rs/stanza-resf-training](https://docs.rs/stanza-resf-training) |

Additional resources:
- [docs/reference/cli.md](docs/reference/cli.md) — full CLI reference for all nine subcommands
- [examples/offline_pipeline_and_query.rs](examples/offline_pipeline_and_query.rs) — offline CoNLL-U, pipeline, query, and UD validation example
- [examples/train_and_export.rs](examples/train_and_export.rs) — offline `LangIdTrainer`, `best/` bundle inference, and manifest validation example
- [CHANGELOG.md](CHANGELOG.md) — release history
- [CONTRIBUTING.md](CONTRIBUTING.md) — local verification, parity tests, and community testing priorities

## Verification Scope & Known Limitations

**Verified in `1.0`:**
- Linux `x86_64` CPU builds, offline test suites, doc-tests, and `RUSTDOCFLAGS="-D warnings"` documentation builds for both default features and `--features cli`.
- Official `.pt` to `safetensors` lossless conversion (including `en/coref`) and exact inference parity against Python Stanza `v1.15.1` for `en` (8 processors), `es` (5 UD processors including `mwt`), and multilingual `langid`.
- Cross-compilation syntax and type checking to `x86_64-pc-windows-gnu` (`cargo check --workspace` and `--features cli`).

**Unverified locally (community verification requested):**

| Area | Current Status | Hardware / OS Constraint |
| --- | --- | --- |
| `--features cuda` | Unverified locally | Requires NVIDIA GPU and CUDA toolkit |
| `--features metal` | Unverified locally | Requires Apple Silicon / macOS Metal |
| Native macOS & Windows runtime tests | Unverified locally (`x86_64-pc-windows-gnu` `cargo check` only) | Requires native macOS and Windows hosts |
| `en/coref` & `default_accurate` Transformer inference / long training | Conversion verified; full inference and multi-model concurrent runs unverified | Exceeds 7.4 GiB local RAM limit |
| Remaining ~60 languages in `resources_1.15.0.json` | Unverified beyond `en`, `es`, and multilingual `langid` | Requires per-language model downloads and Python baseline comparison |

If you have access to CUDA, Metal, macOS, Windows, high-RAM hosts, or additional language models, see [CONTRIBUTING.md](CONTRIBUTING.md) for reproduction commands and issue-reporting guidelines.

## License & Attribution

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).

`stanza-resf` is an independent pure-Rust implementation informed by Stanford NLP Group's [Stanza](https://github.com/stanfordnlp/stanza) (`v1.15.1`, Apache-2.0) and public CoreNLP pattern specifications. Stanford NLP Group does not endorse or maintain this crate.
