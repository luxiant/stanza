# `stanza-resf` CLI Reference

> **Scope:** Authoritative command-line specification for the `stanza-resf` binary (`--features cli`): installation, global flags, exit codes, all nine subcommands, and shell pipeline recipes. Library APIs are documented on `docs.rs`.
> **Audience:** Command-line users, shell automation authors, and contributors.

## Overview & Installation

The `stanza-resf` binary is gated behind the optional `cli` Cargo feature so default library consumers incur zero CLI dependencies.

Install the binary with Cargo:

```bash
cargo install stanza-resf --features cli
```

Or run directly from a workspace checkout:

```bash
cargo run -p stanza-resf --features cli -- --help
```

Data output is always written to `stdout` (or atomically to `-o`/`--output`). Logs, progress messages, and formatted errors are written strictly to `stderr`.

## Global Flags

Global flags may appear before or after any subcommand:

| Flag | Values | Default | Description |
| --- | --- | --- | --- |
| `--error-format` | `text`, `json` | `text` | Format for errors on `stderr`. `text` writes `error[<code>]: <message>`; `json` writes `{"ok":false,"code":"...","message":"..."}`. |
| `--log-level` | `off`, `error`, `warn`, `info`, `debug`, `trace` | `warn` | Explicit `tracing` log verbosity written to `stderr`. Overrides `-q` and `-v`. |
| `-q`, `--quiet` | flag | `false` | Suppress non-error logs (`error` level). |
| `-v`, `--verbose` | repeatable | `0` | Increase verbosity on `stderr`: `-v` (`info`), `-vv` (`debug`), `-vvv` (`trace`). |
| `-h`, `--help` | flag | — | Print help text to `stdout` and exit `0`. |
| `-V`, `--version` | flag | — | Print `stanza-resf` version to `stdout` and exit `0`. |

## Deterministic Exit Codes

| Exit Code | Variant | Meaning |
| --- | --- | --- |
| `0` | `Success` | Command completed without error (including `--help`, `--version`, and `--print-default-config`). |
| `1` | `RuntimeError` | Runtime, I/O, network, manifest, checksum, archive, model, query, evaluation, training, or conversion error (`E001`–`E512`). |
| `2` | `UsageError` | Invalid CLI arguments, flags, unknown config keys, or malformed `--option` syntax (`USAGE`). |
| `3` | `ValidationFailed` | `stanza-resf validate` completed and detected one or more CoNLL-U rule violations. |

## Subcommands

### 1. `download`

Download official Stanford Stanza language resources into the local cache.

```bash
stanza-resf download <LANG> [OPTIONS]
```

| Argument / Flag | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `<LANG>` | string (required) | — | Canonical or aliased language code (e.g., `en`, `es`, `ko`, `zh`). |
| `--package` | string | manifest default | Package override (`default`, `ewt`, or `pos=ewt,depparse=gum`). |
| `--processors` | string | manifest default | Comma-separated processor list or overrides (`tokenize,pos` or `tokenize=combined,pos=ewt`). |
| `--model-dir` | path | `STANZA_RESOURCES_DIR` or OS cache | Local resource cache directory. |
| `--download-method` | `none`, `reuse` (`reuse_resources`), `download` (`download_resources`) | `download` | Local reuse vs. remote fetch policy. |
| `--no-default-zip` | flag | `false` | Disable downloading `default.zip` for default package requests. |
| `--no-mwt` | flag | `false` | Disable automatic `mwt` processor expansion. |
| `--no-pretrain` | flag | `false` | Disable automatic auxiliary `pretrain`/`charlm` dependency downloads. |
| `--resources-url` | URL | upstream default | Override `resources.json` base URL. |
| `--resources-branch` | string | `main` | Override GitHub resources branch. |
| `--resources-version` | string | baseline version | Override Stanza resources version label. |
| `--model-url` | string | `default` | Override model download URL template. |
| `--proxy` | URI | none | HTTP/HTTPS/SOCKS proxy URI for remote downloads. |
| `--no-proxy` | host pattern (repeatable) | none | Host patterns bypassing proxy routing. |
| `--hf-token` | string | env fallback | Explicit Hugging Face bearer token for gated repositories. |
| `--format` | `text`, `json` | `text` | Report output format. |
| `-o`, `--output` | path | `stdout` | Atomically write report to file. |

### 2. `list-installed`

List locally installed models in the resource cache directory.

```bash
stanza-resf list-installed [OPTIONS]
```

| Flag | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `--model-dir` | path | `STANZA_RESOURCES_DIR` or OS cache | Local resource cache directory to inspect. |
| `--lang` | string | all | Optional language code filter. |
| `--format` | `text`, `json` | `text` | Output format (`text` renders a 5-column aligned table). |
| `-o`, `--output` | path | `stdout` | Atomically write output to file. |

### 3. `run` (alias `annotate`)

Run a single-language or multilingual Stanza NLP pipeline.

```bash
stanza-resf run [OPTIONS]
stanza-resf annotate [OPTIONS]
```

| Flag | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `-i`, `--input` | path or `-` | `-` (`stdin`) | Input file path or `-` for standard input. |
| `--input-format` | `text`, `conllu`, `pretokenized` | `text` | Input interpretation (`pretokenized` treats each line as whitespace-separated tokens). |
| `-l`, `--lang` | string | `en` | Language code; pass `multilingual` or `--multilingual` for automatic routing. |
| `--multilingual` | flag | `false` | Enable automatic language detection and LRU-cached multilingual routing. |
| `--max-cache-size` | usize | `10` | Maximum cached per-language pipelines in multilingual mode. |
| `--restrict` | `true`, `false` | none | Restrict multilingual execution to allowed languages. |
| `--allow-lang` | string (repeatable) | none | Allowed language codes in restricted multilingual mode. |
| `-p`, `--processors` | string | default | Comma-separated processor list or overrides. |
| `--package` | string | default | Package override (`default`, `<pkg>`, or `proc=pkg,...`). |
| `--model-dir` | path | `STANZA_RESOURCES_DIR` or OS cache | Local model cache directory. |
| `--download-method` | `none`, `reuse`, `download` | pipeline default | Resource download mode. |
| `--offline` | flag | `false` | Force offline mode (`DownloadMethod::None`). |
| `--no-resources` | flag | `false` | Bypass layer-3 manifest resolution (for explicit local bundle paths or built-in processors). |
| `--device` | string | `auto` | Compute device (`cpu`, `cuda`, `cuda:<idx>`, `metal`, `metal:<idx>`, `auto`). |
| `--use-gpu` | flag | `false` | Prefer GPU execution when available. |
| `--cpu` | flag | `false` | Force CPU execution. |
| `--pretagged` | flag | `false` | Mark input as already POS-tagged. |
| `--tokenize-pretokenized` | flag | `false` | Mark input as pretokenized. |
| `--option` | `key=value` (repeatable) | none | Flat pipeline option (`str:<raw>` forces string; otherwise infers bool/int/float/string). |
| `--stream` | flag | `false` | Process multi-document text input lazily via `Pipeline::stream`. |
| `--batch-size` | usize | `50` | Batch size for streaming or batched execution. |
| `--threads` | usize | `1` | Worker threads (`> 1` enables parallel bulk processing; `0` exits with code `2`). |
| `--format` | `conllu`, `json`, `text`, `ptb` | `conllu` | Output format (`ptb` requires constituency trees on every sentence). |
| `-o`, `--output` | path | `stdout` | Atomically write output to file. |

### 4. `query`

Run pure-Rust pattern matching, graph/tree rewriting, and UD enhanced dependency conversion across six subcommands:

```bash
stanza-resf query <tokensregex|semgrex|ssurgeon|tregex|tsurgeon|enhance> [OPTIONS]
```

| Subcommand | Key Flags & Defaults |
| --- | --- |
| `tokensregex` | `-p`/`--pattern` (repeatable), `--pattern-file`, `-i`/`--input` (`stdin`), `--case-insensitive`, `--filter`, `--max-steps`, `--format <text\|json>` (`text`), `-o`/`--output` |
| `semgrex` | `-p`/`--pattern` (repeatable), `--pattern-file`, `-i`/`--input` (`stdin`), `--graph-mode <auto\|basic\|enhanced>` (`auto`), `--case-insensitive`, `--no-dedup`, `--max-steps`, `--format <text\|json>` (`text`), `-o`/`--output` |
| `ssurgeon` | `-p`/`--pattern`, `-e`/`--edit` (repeatable), `--script`, `--rule-file` (JSON/TOML), `-i`/`--input` (`stdin`), `--graph-mode <auto\|basic\|enhanced>` (`basic`), `--max-iterations`, `--max-steps`, `--validate`, `--add-missing-text`, `--format <conllu\|json\|text>` (`conllu`), `-o`/`--output` |
| `tregex` | `-p`/`--pattern` (repeatable), `--pattern-file`, `-i`/`--input` (`stdin`), `--input-format <ptb\|conllu>` (`ptb`), `--no-dedup`, `--max-steps`, `--format <text\|json>` (`text`), `-o`/`--output` |
| `tsurgeon` | `-p`/`--pattern`, `--op` (repeatable), `--script`, `-i`/`--input` (`stdin`), `--input-format <ptb\|conllu>` (`ptb`), `--max-iterations`, `--max-steps`, `--format <ptb\|conllu\|json\|text>` (`ptb`), `-o`/`--output` |
| `enhance` | `-i`/`--input` (`stdin`), `-l`/`--lang` (`universal`), `--strict-language`, `--overwrite`, `--keep-empty`, `--validate`, `--no-copy-basic`, `--no-gapping`, `--no-conj`, `--no-xcomp`, `--no-relcl`, `--no-lexicalize`, `--format <conllu\|json\|text>` (`conllu`), `-o`/`--output` |

### 5. `validate`

Validate CoNLL-U documents at Universal Dependencies Levels 1 through 5. Exits `0` when valid, `3` when violations are detected, and `1` on I/O, parse, or metadata errors.

```bash
stanza-resf validate [INPUT] [OPTIONS]
```

| Argument / Flag | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `[INPUT]` | path or `-` | `-` (`stdin`) | CoNLL-U file path or `-` for standard input. |
| `--level` | `1`..=`5` | `2` | Maximum UD validation level. |
| `-l`, `--lang` | string | `ud` | Canonical UD language code for Level 4–5 metadata lookup. |
| `--metadata-dir` | path | none | Directory containing official UD JSON metadata (`deprels.json`, `feats.json`, etc.). |
| `--non-strict-metadata` | flag | `false` | Allow Level 4–5 validation to proceed when optional metadata files are absent. |
| `--no-enhanced-deps` | flag | `false` | Skip Level 2 `DEPS` checks. |
| `--require-sent-id` | flag | `false` | Require `# sent_id = ...` on every sentence. |
| `--require-text` | flag | `false` | Require `# text = ...` on every sentence. |
| `--require-unix-newlines` | flag | `false` | Reject CRLF (`\r\n`) line endings. |
| `--allow-empty` | flag | `false` | Treat an empty input document as valid. |
| `--format` | `text`, `json` | `text` | Validation report format. |
| `-o`, `--output` | path | `stdout` | Atomically write report to file. |

### 6. `eval`

Run pure-Rust benchmark evaluators and confusion-matrix analysis across nine subcommands. Every subcommand takes positional `<GOLD> <SYSTEM|PREDICTED>` paths plus `--format <text|json>` (default `text`) and `-o`/`--output`:

```bash
stanza-resf eval <conll18|evalb|ner|classification|mwt|lemma|morphseg|coref|confusion> <GOLD> <PREDICTED> [OPTIONS]
```

| Subcommand | Specific Flags & Defaults |
| --- | --- |
| `conll18` | `--include-enhanced`, `--no-empty-nodes`, `--multiple-roots-okay`, `--enhancements` (repeatable: `no-gapping`, `no-shared-parents`, `no-shared-dependents`, `no-control`, `no-relcl`, `no-case`), `--detailed`, `--counts` |
| `evalb` | `--keep-root`, `--keep-punct`, `--no-simplify-labels`, `--no-prt-to-advp`, `--multiset`, `--max-len`, `--stats` |
| `ner` | `--input-format <conllu\|tags>` (`conllu`), `--multi-ner-column`, `--ignore-tags` (repeatable), `--by-token`, `--non-strict-tags` |
| `classification` | `--merge-hyphen-prefix`, `--remap <from=to>` (repeatable) |
| `mwt` | Common flags only (`--format`, `-o`/`--output`) |
| `lemma` | `--input-format <lines\|conllu>` (`lines`), `--ignore-underscore`, `--case-insensitive` |
| `morphseg` | `--delimiter` (`+`) |
| `coref` | `--input-format <conllu\|json>` (inferred from `.json`), `--aggregation <micro\|macro-document>` (`micro`), `--include-singletons` |
| `confusion` | `--hide-zeroes`, `--hide-blank`, `--transpose`, `--top` (default `10`) |

### 7. `train`

Train models, convert word vectors to `Pretrain`, or package constituency ensembles across fifteen subcommands:

```bash
stanza-resf train <TASK> [OPTIONS]
```

Supported `<TASK>` values:
- Preparation & auxiliary: `pretrain`, `charlm`
- Core UD: `tokenize`, `mwt`, `pos`, `lemma`, `lemma-classifier`, `depparse`
- Applied: `ner`, `sentiment`, `langid`, `morphseg`
- Structure & document: `constituency`, `constituency-ensemble`, `coref`

All fifteen tasks accept shared configuration and override flags:

| Flag | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `--config` | path (`.toml`/`.json`) | none | Partial or full config file deep-merged into task defaults (unknown keys exit `2`). |
| `--print-default-config` | optional `toml` or `json` | `toml` when flag present | Print default configuration template to `stdout` and exit `0`. |
| `-l`, `--lang` | string | config default | Canonical language code override. |
| `--train` | path | config default | Training data path (or input word-vector file for `pretrain`). |
| `--dev` | path | none | Validation data path. |
| `--input-format` | `conllu`, `jsonl`, `tsv`, `ptb`, `text` | inferred | Explicit input corpus format override. |
| `--output-dir` | path | config default | Output run directory (or output file path for `pretrain`). |
| `--resume` | path | none | Existing `checkpoints/<snapshot>` directory to resume from. |
| `--device` | string | `cpu` | Compute device override (`cpu`, `cuda`, `cuda:0`, `metal`, `auto`). |
| `--epochs` | usize | task default | Maximum training epochs. |
| `--batch-size` | usize | task default | Minibatch size. |
| `--lr` | f64 | task default | Learning rate. |
| `--seed` | u64 | task default | Deterministic RNG seed. |
| `--pretrain`, `--forward-charlm`, `--backward-charlm` | path | none | Auxiliary pretrained representation paths. |
| `--bert-model` | path | none | Local Hugging Face transformer model directory. |
| `--lora` | flag | `false` | Enable default LoRA fine-tuning on `--bert-model`. |
| `--paths-config` | path (`.toml`/`.json`) | env lookup | Explicit `TrainingPaths` configuration file. |
| `--attach-to`, `--target-words`, `--target-upos` | path / repeatable strings | none | Options for `lemma-classifier` extraction and attachment onto a `LemmaModel` bundle. |
| `--model-type`, `--constituency-model` | string / path | none | Model variant (`cnn`/`constituency` for `sentiment`; `forward`/`backward` for `charlm`) and parser bundle path. |
| `--models` | path (repeatable) | none | Member bundle directories for `constituency-ensemble`. |
| `--dict-only` | flag | `false` | Dictionary-only training mode for `mwt` or `lemma`. |
| `--format` | `text`, `json` | `text` | Training report output format. |
| `-o`, `--output` | path | `stdout` | Atomically write report to file. |

### 8. `convert`

Convert PyTorch `.pt`/`.pth` checkpoints (single file or directory tree) into canonical `safetensors` format via the non-executing whitelist parser with round-trip verification.

```bash
stanza-resf convert <INPUT> <OUTPUT> [OPTIONS]
```

| Argument / Flag | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `<INPUT>` | path (required) | — | Input `.pt`/`.pth` file or root directory. |
| `<OUTPUT>` | path (required) | — | Output `safetensors` file/bundle path or target directory. |
| `--output-format` | `bundle`, `file` | `bundle` | Canonical `safetensors` bundle directory or single `.safetensors` file. |
| `--no-verify` | flag | `false` | Skip post-write round-trip tensor parity verification. |
| `--continue-on-error` | flag | `false` | Continue converting remaining files on failure (prints full report, exits `1` if any failed). |
| `--overwrite` | flag | `false` | Overwrite existing conversion targets instead of skipping. |
| `--flat` | flag | `false` | Flatten directory outputs into a single directory instead of mirroring subdirectories. |
| `--allow-non-finite` | flag | `false` | Allow `NaN`/`Inf` tensor elements during conversion. |
| `--format` | `text`, `json` | `text` | Conversion report format on `stdout`. |
| `--report-output` | path | none | Atomically save a copy of the report to file. |

### 9. `manifest`

Build and validate a Stanford Stanza `resources_<ver>.json` release manifest from a local model directory tree.

```bash
stanza-resf manifest --models-dir <DIR> --spec <FILE> [OPTIONS]
```

| Flag | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `--models-dir` | path (required) | — | Root directory containing `<lang>/<processor>/<pkg>` artifacts. |
| `--spec` | path (`.toml`/`.json`, required) | — | Language package and alias specification file. |
| `--url` | string | from `--spec` | Remote model URL template stored in `resources["url"]`. |
| `--resources-version` | string | from `--spec` | Logical Stanza resources version label. |
| `--previous-manifest` | path | none | Previous manifest JSON for `alternate_md5` rolling carry-over. |
| `--clear-alternate-md5` | flag | `false` | Clear all `alternate_md5` and `alternate_default_md5` fields. |
| `-o`, `--output` | path | none | Atomically write validated manifest JSON to file. |
| `--format` | `text`, `json` | `text` | Summary output format written to `stdout`. |

## Shell Pipeline Examples

Annotate text from `stdin`, enhance UD dependencies, and validate at Level 2:

```bash
printf "The quick brown fox jumps over the lazy dog.\n" \
  | stanza-resf run -l en -p tokenize,pos,lemma,depparse --offline \
  | stanza-resf query enhance -l en \
  | stanza-resf validate - --level 2
```

Run built-in offline tokenization and lemmatization with zero downloaded models:

```bash
printf "Cats sleep\n" \
  | stanza-resf run --no-resources --input-format pretokenized -p tokenize=pretokenized,lemma=identity --format conllu
```

Emit a default JSON training template and convert local `.pt` checkpoints into verified `safetensors` bundles:

```bash
stanza-resf train langid --print-default-config json > langid_config.json
stanza-resf convert ./stanza_pt ./stanza_safetensors --format json
```
