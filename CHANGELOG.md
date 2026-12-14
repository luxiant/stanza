# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-14

### Added
- Initial pure-Rust implementation of Stanford Stanza (`v1.15.1` baseline) published under the top-level facade crate `stanza-resf` (`stanza_resf`) and eight unidirectional layer crates (`stanza-resf-infra`, `stanza-resf-doc`, `stanza-resf-resources`, `stanza-resf-pipeline`, `stanza-resf-nn`, `stanza-resf-models`, `stanza-resf-query`, `stanza-resf-training`).
- Universal Dependencies document model (`Document`, `Sentence`, `Token`, `Word`, `Span`, coreference chains), Penn Treebank constituency `Tree`, deterministic `Vocab`/`MultiVocab`, lossless CoNLL-U codec (`CoNLL`), and CoNLL-U Level 1–5 validation.
- Resource management (`ResourceManifest`, `ResourceCache`, `DownloadMethod`, `download`, `download_with_options`, `prepare_pipeline_resources`) with streaming MD5 checks, blocking HTTP transport, proxy/HF token support, and two-phase safe ZIP extraction.
- Thread-safe `Pipeline`, `MultilingualPipeline` (LRU-cached), `Processor` and `ProcessorFactory` traits, `ProcessorRegistry`, streaming and parallel batch execution, and built-in `pretokenized` and `identity` processors.
- Candle-backed pure-Rust neural engine (`stanza-resf-nn`) with `ComputeDevice`, `Tensor`, `ParamStore`, `FoundationCache`, BiLSTM/HighwayLSTM, Biaffine scorers, Linear-Chain CRF, Seq2Seq, Chu-Liu/Edmonds MST, `TransformerEncoder`, and PEFT `LoraAdapter`.
- All eleven standard neural NLP task models and processors (`tokenize`, `mwt`, `pos`, `lemma` with contextual lemma classifiers, `depparse`, `ner`, `sentiment` CNN and constituency-backed, `langid`, `morphseg`, `constituency` with `TreeEmbedding` and ensembles, `coref`) plus pure-Rust `HfSubwordTokenizer`.
- Java-free pure-Rust query, rewriting, and UD enhancement engines (`TokensRegex`, `Semgrex`, `Ssurgeon`, `Tregex`, `Tsurgeon`, `UdEnhancer`).
- Training engine (`TrainingEngine`, `TrainingCheckpointer`), corpus preprocessing, `Pretrain`/`CharLm` builders, all eleven task trainers, pure-Rust benchmark evaluators (CoNLL-18, Evalb/Parseval, NER, Classification, MWT, Lemma, MorphSeg, CoNLL-2012 Coref, `ConfusionMatrix`), batch `.pt` to `safetensors` converter, and `resources_<ver>.json` manifest builder.
- Optional `cli` feature and `stanza-resf` binary covering nine subcommands (`download`, `list-installed`, `run`/`annotate`, `query`, `validate`, `eval`, `train`, `convert`, `manifest`) with deterministic exit codes (`0`/`1`/`2`/`3`) and `text`/`json` error output.
- Offline runnable library examples (`examples/offline_pipeline_and_query.rs`, `examples/train_and_export.rs`), API documentation with doc-tests, and CLI reference (`docs/reference/cli.md`).

### Changed
- Require Rust 1.95.0 (`edition = "2024"`).

### Security
- Enforced `#![deny(unsafe_code)]` across all workspace crates.
- Implemented a non-executing whitelist parser for PyTorch ZIP and legacy sequential `.pt`/`.pth` checkpoints; arbitrary Python Pickle bytecode execution is rejected with `StanzaError::Checkpoint` (`E403`).
- Enforced two-phase Zip Slip, symlink, entry-count, and uncompressed-byte limits during `default.zip` extraction (`E205`), plus path-traversal validation across `ResourceCache` (`E201`).

### Known Limitations
- `--features cuda` builds and NVIDIA GPU execution are unverified locally.
- `--features metal` builds and Apple Silicon Metal execution are unverified locally.
- Native macOS and Windows runtime test execution is unverified locally (`x86_64-pc-windows-gnu` has been verified with `cargo check` only).
- Full inference on `en/coref` and `default_accurate` Transformer presets, simultaneous loading of all eleven models, and long training runs are unverified locally due to host memory limits (lossless `.pt` to `safetensors` conversion of `en/coref` is verified).
- Official `.pt` conversion and inference parity against Python Stanza `v1.15.1` have been verified for `en` (8 processors), `es` (5 UD processors including `mwt`), and multilingual `langid`; remaining languages in `resources_1.15.0.json` await community testing.

[Unreleased]: https://github.com/luxiant/stanza/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/luxiant/stanza/releases/tag/v1.0.0
