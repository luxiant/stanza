//! Internal `clap` argument definitions for the `stanza-resf` CLI (`DQ-240`, `DQ-241`, `DQ-261`).
//!
//! All `clap` types remain `pub(crate)` so third-party parser types never leak into
//! public `stanza_resf::cli` signatures (`F-2`).

// DD:DQ-240 — Organizes subcommands under the top-level stanza-resf binary without leaking clap types.
// DD:DQ-241 — Uses minimal-feature clap derive for deterministic parsing, help, and usage errors.
// DD:DQ-261 — Aligns the clap root command name to stanza-resf.

use std::path::PathBuf;

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};

use super::error::CliErrorFormat;
use super::logging::CliLogLevel;

/// Top-level `stanza-resf` CLI argument tree.
#[derive(Debug, Parser)]
#[command(
    name = "stanza-resf",
    version,
    about = "Pure-Rust Stanford Stanza NLP command-line interface",
    propagate_version = false
)]
pub(crate) struct CliArgs {
    /// Format for diagnostic errors written to stderr (`text` or `json`).
    #[arg(long, value_enum, global = true)]
    pub(crate) error_format: Option<ErrorFormatArg>,

    /// Explicit tracing log verbosity written to stderr.
    #[arg(long, value_enum, global = true)]
    pub(crate) log_level: Option<LogLevelArg>,

    /// Suppress non-error log messages on stderr.
    #[arg(short = 'q', long, global = true)]
    pub(crate) quiet: bool,

    /// Increase diagnostic verbosity on stderr (repeatable: `-v`, `-vv`, `-vvv`).
    #[arg(short = 'v', long, action = ArgAction::Count, global = true)]
    pub(crate) verbose: u8,

    /// Subcommand to execute.
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ErrorFormatArg {
    Text,
    Json,
}

impl From<ErrorFormatArg> for CliErrorFormat {
    fn from(value: ErrorFormatArg) -> Self {
        match value {
            ErrorFormatArg::Text => Self::Text,
            ErrorFormatArg::Json => Self::Json,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum LogLevelArg {
    Off,
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

impl From<LogLevelArg> for CliLogLevel {
    fn from(value: LogLevelArg) -> Self {
        match value {
            LogLevelArg::Off => Self::Off,
            LogLevelArg::Error => Self::Error,
            LogLevelArg::Warn => Self::Warn,
            LogLevelArg::Info => Self::Info,
            LogLevelArg::Debug => Self::Debug,
            LogLevelArg::Trace => Self::Trace,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum TextJsonFormat {
    Text,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ConfigFormatArg {
    Toml,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum DownloadMethodArg {
    None,
    #[value(alias = "reuse_resources")]
    Reuse,
    #[value(alias = "download_resources")]
    Download,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum RunInputFormat {
    Text,
    Conllu,
    Pretokenized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum RunOutputFormat {
    Conllu,
    Json,
    Text,
    Ptb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum GraphModeArg {
    Auto,
    Basic,
    Enhanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum RewriteOutputFormat {
    Conllu,
    Json,
    Text,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum TreeInputFormat {
    Ptb,
    Conllu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum TsurgeonOutputFormat {
    Ptb,
    Conllu,
    Json,
    Text,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum NerInputFormatArg {
    Conllu,
    Tags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum LemmaInputFormatArg {
    Lines,
    Conllu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CorefInputFormatArg {
    Conllu,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CorefAggArg {
    Micro,
    #[value(name = "macro-document", alias = "macro_document")]
    MacroDocument,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ConvertFormatArg {
    Bundle,
    File,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Download Stanza language models and resources into the local cache.
    Download(DownloadArgs),
    /// List locally installed Stanza models in the cache directory.
    #[command(name = "list-installed")]
    ListInstalled(ListInstalledArgs),
    /// Run a single-language or multilingual Stanza NLP pipeline.
    #[command(alias = "annotate")]
    Run(RunArgs),
    /// Run pure-Rust pattern queries, graph/tree rewrites, and UD enhancement.
    Query(QueryArgs),
    /// Validate CoNLL-U documents at UD Levels 1 through 5.
    Validate(ValidateArgs),
    /// Run standard Stanza benchmark evaluators and confusion matrix analysis.
    Eval(EvalArgs),
    /// Train Stanza models, prepare pretrain vectors, or build constituency ensembles.
    Train(Box<TrainArgs>),
    /// Convert PyTorch .pt/.pth checkpoints into canonical safetensors format.
    Convert(ConvertArgs),
    /// Build and validate a Stanford Stanza resources_<ver>.json release manifest.
    Manifest(ManifestArgs),
}

#[derive(Debug, Args)]
pub(crate) struct DownloadArgs {
    /// Canonical or aliased language code (e.g., `en`, `ko`, `zh`).
    pub(crate) lang: String,
    /// Package override (e.g., `default`, `ewt`, or `pos=ewt,depparse=gum`).
    #[arg(long)]
    pub(crate) package: Option<String>,
    /// Comma-separated processor list or overrides (e.g., `tokenize,pos` or `tokenize=combined,pos=ewt`).
    #[arg(long)]
    pub(crate) processors: Option<String>,
    /// Local resource cache directory overriding `STANZA_RESOURCES_DIR`.
    #[arg(long)]
    pub(crate) model_dir: Option<PathBuf>,
    /// Resource download mode (`none`, `reuse`, or `download`).
    #[arg(long, value_enum, default_value_t = DownloadMethodArg::Download)]
    pub(crate) download_method: DownloadMethodArg,
    /// Disable downloading `default.zip` even for default package requests.
    #[arg(long)]
    pub(crate) no_default_zip: bool,
    /// Disable automatic `mwt` processor expansion.
    #[arg(long)]
    pub(crate) no_mwt: bool,
    /// Disable automatic auxiliary pretrain/charlm dependency downloads.
    #[arg(long)]
    pub(crate) no_pretrain: bool,
    /// Override `resources.json` base URL.
    #[arg(long)]
    pub(crate) resources_url: Option<String>,
    /// Override GitHub resources branch (e.g., `main`).
    #[arg(long)]
    pub(crate) resources_branch: Option<String>,
    /// Override Stanza resources version label.
    #[arg(long)]
    pub(crate) resources_version: Option<String>,
    /// Override model download URL template.
    #[arg(long)]
    pub(crate) model_url: Option<String>,
    /// HTTP/HTTPS/SOCKS proxy URI applied to remote downloads.
    #[arg(long)]
    pub(crate) proxy: Option<String>,
    /// Host patterns bypassing proxy routing (repeatable).
    #[arg(long = "no-proxy")]
    pub(crate) no_proxy: Vec<String>,
    /// Explicit Hugging Face bearer token for gated model repositories.
    #[arg(long)]
    pub(crate) hf_token: Option<String>,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct ListInstalledArgs {
    /// Local resource cache directory overriding `STANZA_RESOURCES_DIR`.
    #[arg(long)]
    pub(crate) model_dir: Option<PathBuf>,
    /// Optional language code filter.
    #[arg(long)]
    pub(crate) lang: Option<String>,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct RunArgs {
    /// Input file path or `-` for stdin (defaults to stdin).
    #[arg(short = 'i', long)]
    pub(crate) input: Option<PathBuf>,
    /// Input interpretation format (`text`, `conllu`, or `pretokenized`).
    #[arg(long, value_enum, default_value_t = RunInputFormat::Text)]
    pub(crate) input_format: RunInputFormat,
    /// Language code (default `en`; pass `multilingual` or `--multilingual` for automatic routing).
    #[arg(short = 'l', long, default_value = "en")]
    pub(crate) lang: String,
    /// Enable automatic language detection and multilingual LRU pipeline routing.
    #[arg(long)]
    pub(crate) multilingual: bool,
    /// Maximum cached per-language pipelines in multilingual mode.
    #[arg(long)]
    pub(crate) max_cache_size: Option<usize>,
    /// Restrict multilingual execution to allowed languages.
    #[arg(long)]
    pub(crate) restrict: Option<bool>,
    /// Allowed language codes in restricted multilingual mode (repeatable).
    #[arg(long = "allow-lang")]
    pub(crate) allow_lang: Vec<String>,
    /// Comma-separated processor list or overrides.
    #[arg(short = 'p', long)]
    pub(crate) processors: Option<String>,
    /// Package override (`default`, `<pkg>`, or `proc=pkg,...`).
    #[arg(long)]
    pub(crate) package: Option<String>,
    /// Local resource cache directory overriding `STANZA_RESOURCES_DIR`.
    #[arg(long)]
    pub(crate) model_dir: Option<PathBuf>,
    /// Resource download mode (`none`, `reuse`, or `download`).
    #[arg(long, value_enum)]
    pub(crate) download_method: Option<DownloadMethodArg>,
    /// Force offline mode (`DownloadMethod::None`).
    #[arg(long)]
    pub(crate) offline: bool,
    /// Bypass layer-3 manifest resolution (use explicit local bundle paths or built-in processors).
    #[arg(long)]
    pub(crate) no_resources: bool,
    /// Compute device specification (`cpu`, `cuda`, `cuda:<idx>`, `metal`, `metal:<idx>`, `auto`).
    #[arg(long)]
    pub(crate) device: Option<String>,
    /// Prefer GPU execution when available.
    #[arg(long)]
    pub(crate) use_gpu: bool,
    /// Force CPU execution.
    #[arg(long)]
    pub(crate) cpu: bool,
    /// Mark input as already POS-tagged (`pretagged = true`).
    #[arg(long)]
    pub(crate) pretagged: bool,
    /// Mark input as pretokenized (`tokenize_pretokenized = true`).
    #[arg(long)]
    pub(crate) tokenize_pretokenized: bool,
    /// Flat pipeline option `key=value` (repeatable; use `str:<raw>` to force a string value).
    #[arg(long = "option")]
    pub(crate) options: Vec<String>,
    /// Process multi-document text input lazily via `Pipeline::stream`.
    #[arg(long)]
    pub(crate) stream: bool,
    /// Batch size for streaming or batched execution.
    #[arg(long)]
    pub(crate) batch_size: Option<usize>,
    /// Number of worker threads (`> 1` enables parallel bulk processing; `0` is an error).
    #[arg(long, default_value_t = 1)]
    pub(crate) threads: usize,
    /// Output format (`conllu`, `json`, `text`, or `ptb`).
    #[arg(long, value_enum, default_value_t = RunOutputFormat::Conllu)]
    pub(crate) format: RunOutputFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct QueryArgs {
    /// Query or rewriting engine subcommand.
    #[command(subcommand)]
    pub(crate) engine: QuerySubcommand,
}

#[derive(Debug, Subcommand)]
pub(crate) enum QuerySubcommand {
    /// Match token-sequence patterns using pure-Rust TokensRegex.
    Tokensregex(TokensRegexArgs),
    /// Match dependency-graph patterns using pure-Rust Semgrex.
    Semgrex(SemgrexArgs),
    /// Rewrite dependency graphs using pure-Rust Ssurgeon rules.
    Ssurgeon(SsurgeonArgs),
    /// Match constituency tree patterns using pure-Rust Tregex.
    Tregex(TregexArgs),
    /// Rewrite constituency trees using pure-Rust Tsurgeon scripts.
    Tsurgeon(TsurgeonArgs),
    /// Generate Universal Dependencies enhanced graphs (`DEPS` and empty nodes).
    Enhance(EnhanceArgs),
}

#[derive(Debug, Args)]
pub(crate) struct TokensRegexArgs {
    /// TokensRegex pattern expression (repeatable).
    #[arg(short = 'p', long = "pattern")]
    pub(crate) patterns: Vec<String>,
    /// File containing one TokensRegex pattern per non-empty line.
    #[arg(long)]
    pub(crate) pattern_file: Option<PathBuf>,
    /// CoNLL-U input file path or `-` for stdin (defaults to stdin).
    #[arg(short = 'i', long)]
    pub(crate) input: Option<PathBuf>,
    /// Enable case-insensitive string and regex matching.
    #[arg(long)]
    pub(crate) case_insensitive: bool,
    /// Require full-sentence match (filter mode).
    #[arg(long)]
    pub(crate) filter: bool,
    /// Maximum backtracking step cap.
    #[arg(long)]
    pub(crate) max_steps: Option<usize>,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct SemgrexArgs {
    /// Semgrex pattern expression (repeatable).
    #[arg(short = 'p', long = "pattern")]
    pub(crate) patterns: Vec<String>,
    /// File containing one Semgrex pattern per non-empty line.
    #[arg(long)]
    pub(crate) pattern_file: Option<PathBuf>,
    /// CoNLL-U input file path or `-` for stdin (defaults to stdin).
    #[arg(short = 'i', long)]
    pub(crate) input: Option<PathBuf>,
    /// Dependency graph view (`auto`, `basic`, or `enhanced`).
    #[arg(long, value_enum, default_value_t = GraphModeArg::Auto)]
    pub(crate) graph_mode: GraphModeArg,
    /// Enable case-insensitive attribute matching.
    #[arg(long)]
    pub(crate) case_insensitive: bool,
    /// Report all binding variants instead of deduplicating by primary match node.
    #[arg(long)]
    pub(crate) no_dedup: bool,
    /// Maximum search step cap.
    #[arg(long)]
    pub(crate) max_steps: Option<usize>,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct SsurgeonArgs {
    /// Semgrex trigger pattern for an inline single rule.
    #[arg(short = 'p', long)]
    pub(crate) pattern: Option<String>,
    /// Ssurgeon edit operation applied when `--pattern` matches (repeatable).
    #[arg(short = 'e', long = "edit")]
    pub(crate) edits: Vec<String>,
    /// Ssurgeon script file containing one or more rule blocks.
    #[arg(long)]
    pub(crate) script: Option<PathBuf>,
    /// JSON or TOML file containing an array of `SsurgeonRuleSpec` objects.
    #[arg(long)]
    pub(crate) rule_file: Option<PathBuf>,
    /// CoNLL-U input file path or `-` for stdin (defaults to stdin).
    #[arg(short = 'i', long)]
    pub(crate) input: Option<PathBuf>,
    /// Dependency graph view (`auto`, `basic`, or `enhanced`).
    #[arg(long, value_enum, default_value_t = GraphModeArg::Basic)]
    pub(crate) graph_mode: GraphModeArg,
    /// Maximum rewrite iterations per sentence.
    #[arg(long)]
    pub(crate) max_iterations: Option<usize>,
    /// Maximum Semgrex search steps per iteration.
    #[arg(long)]
    pub(crate) max_steps: Option<usize>,
    /// Validate rewritten sentences against UD Level 2 rules.
    #[arg(long)]
    pub(crate) validate: bool,
    /// Synthesize missing sentence text after edits.
    #[arg(long)]
    pub(crate) add_missing_text: bool,
    /// Output format (`conllu`, `json`, or `text`).
    #[arg(long, value_enum, default_value_t = RewriteOutputFormat::Conllu)]
    pub(crate) format: RewriteOutputFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct TregexArgs {
    /// Tregex pattern expression (repeatable).
    #[arg(short = 'p', long = "pattern")]
    pub(crate) patterns: Vec<String>,
    /// File containing one Tregex pattern per non-empty line.
    #[arg(long)]
    pub(crate) pattern_file: Option<PathBuf>,
    /// Input file path (PTB treebank or CoNLL-U) or `-` for stdin (defaults to stdin).
    #[arg(short = 'i', long)]
    pub(crate) input: Option<PathBuf>,
    /// Input format (`ptb` or `conllu`).
    #[arg(long, value_enum, default_value_t = TreeInputFormat::Ptb)]
    pub(crate) input_format: TreeInputFormat,
    /// Report all binding variants instead of deduplicating by primary matched node.
    #[arg(long)]
    pub(crate) no_dedup: bool,
    /// Maximum Tregex backtracking steps.
    #[arg(long)]
    pub(crate) max_steps: Option<usize>,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct TsurgeonArgs {
    /// Tregex trigger pattern for an inline single rule.
    #[arg(short = 'p', long)]
    pub(crate) pattern: Option<String>,
    /// Tsurgeon operation applied when `--pattern` matches (repeatable).
    #[arg(long = "op")]
    pub(crate) ops: Vec<String>,
    /// Tsurgeon script file containing one or more rule blocks.
    #[arg(long)]
    pub(crate) script: Option<PathBuf>,
    /// Input file path (PTB treebank or CoNLL-U) or `-` for stdin (defaults to stdin).
    #[arg(short = 'i', long)]
    pub(crate) input: Option<PathBuf>,
    /// Input format (`ptb` or `conllu`).
    #[arg(long, value_enum, default_value_t = TreeInputFormat::Ptb)]
    pub(crate) input_format: TreeInputFormat,
    /// Maximum rewrite iterations per tree.
    #[arg(long)]
    pub(crate) max_iterations: Option<usize>,
    /// Maximum Tregex search steps per iteration.
    #[arg(long)]
    pub(crate) max_steps: Option<usize>,
    /// Output format (`ptb`, `conllu`, `json`, or `text`).
    #[arg(long, value_enum, default_value_t = TsurgeonOutputFormat::Ptb)]
    pub(crate) format: TsurgeonOutputFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EnhanceArgs {
    /// CoNLL-U input file path or `-` for stdin (defaults to stdin).
    #[arg(short = 'i', long)]
    pub(crate) input: Option<PathBuf>,
    /// Language rule profile (`universal`, `en`, `zh`, etc.).
    #[arg(short = 'l', long, default_value = "universal")]
    pub(crate) lang: String,
    /// Reject unregistered language codes instead of falling back to `universal`.
    #[arg(long)]
    pub(crate) strict_language: bool,
    /// Recompute enhanced dependencies even when `DEPS` is already populated.
    #[arg(long)]
    pub(crate) overwrite: bool,
    /// Preserve existing empty nodes when `--overwrite` is enabled.
    #[arg(long)]
    pub(crate) keep_empty: bool,
    /// Validate enhanced sentences against UD Level 2 rules after transformation.
    #[arg(long)]
    pub(crate) validate: bool,
    /// Disable copying basic dependencies into `DEPS`.
    #[arg(long)]
    pub(crate) no_copy_basic: bool,
    /// Disable gapping (`orphan`) empty-node reconstruction.
    #[arg(long)]
    pub(crate) no_gapping: bool,
    /// Disable coordination (`conj`) head/dependent propagation.
    #[arg(long)]
    pub(crate) no_conj: bool,
    /// Disable control/raising (`xcomp`) shared-subject propagation.
    #[arg(long)]
    pub(crate) no_xcomp: bool,
    /// Disable relative clause (`acl:relcl`) `ref` enhancement.
    #[arg(long)]
    pub(crate) no_relcl: bool,
    /// Disable `case`/`mark`/`cc` lexicalization.
    #[arg(long)]
    pub(crate) no_lexicalize: bool,
    /// Output format (`conllu`, `json`, or `text`).
    #[arg(long, value_enum, default_value_t = RewriteOutputFormat::Conllu)]
    pub(crate) format: RewriteOutputFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct ValidateArgs {
    /// CoNLL-U input file path or `-` for stdin (defaults to stdin).
    #[arg(default_value = "-")]
    pub(crate) input: PathBuf,
    /// Maximum UD validation level (`1` through `5`, default `2`).
    #[arg(long, default_value_t = 2)]
    pub(crate) level: u8,
    /// Canonical UD language code used for Level 4-5 metadata lookup.
    #[arg(short = 'l', long, default_value = "ud")]
    pub(crate) lang: String,
    /// Directory containing official UD JSON metadata files (`deprels.json`, `feats.json`, etc.).
    #[arg(long)]
    pub(crate) metadata_dir: Option<PathBuf>,
    /// Allow Level 4-5 validation to proceed when optional metadata files are absent.
    #[arg(long)]
    pub(crate) non_strict_metadata: bool,
    /// Skip Level 2 enhanced dependency (`DEPS`) checks.
    #[arg(long)]
    pub(crate) no_enhanced_deps: bool,
    /// Require `# sent_id = ...` comments on every sentence.
    #[arg(long)]
    pub(crate) require_sent_id: bool,
    /// Require `# text = ...` comments on every sentence.
    #[arg(long)]
    pub(crate) require_text: bool,
    /// Reject CRLF (`\r\n`) line endings.
    #[arg(long)]
    pub(crate) require_unix_newlines: bool,
    /// Treat an empty input document as valid.
    #[arg(long)]
    pub(crate) allow_empty: bool,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalArgs {
    /// Evaluation metric subcommand.
    #[command(subcommand)]
    pub(crate) metric: EvalSubcommand,
}

#[derive(Debug, Subcommand)]
pub(crate) enum EvalSubcommand {
    /// CoNLL-2018 Universal Dependencies evaluation (Tokens through BLEX, optional ELAS/EULAS).
    Conll18(EvalConll18Args),
    /// Pure-Rust Evalb/Parseval constituency treebank evaluation.
    Evalb(EvalEvalbArgs),
    /// Named Entity Recognition entity-span and token-level evaluation.
    Ner(EvalNerArgs),
    /// General label classification accuracy, macro/micro/weighted F1 evaluation.
    Classification(EvalClassificationArgs),
    /// Multi-word token expansion accuracy and word-level F1 evaluation.
    Mwt(EvalMwtArgs),
    /// Lemmatization accuracy evaluation.
    Lemma(EvalLemmaArgs),
    /// Morphological segmentation word accuracy, morpheme F1, and boundary F1 evaluation.
    Morphseg(EvalMorphsegArgs),
    /// CoNLL-2012 coreference evaluation (MUC, B3, CEAF-e, CoNLL F1, LEA, Mention F1).
    Coref(EvalCorefArgs),
    /// Detailed confusion matrix and top-confusion analysis.
    Confusion(EvalConfusionArgs),
}

#[derive(Debug, Args)]
pub(crate) struct EvalConll18Args {
    /// Gold CoNLL-U file path.
    pub(crate) gold: PathBuf,
    /// System prediction CoNLL-U file path.
    pub(crate) system: PathBuf,
    /// Include enhanced dependency scores (`ELAS` and `EULAS`).
    #[arg(long)]
    pub(crate) include_enhanced: bool,
    /// Ignore empty nodes when evaluating enhanced dependencies.
    #[arg(long)]
    pub(crate) no_empty_nodes: bool,
    /// Allow multiple roots per sentence without failing.
    #[arg(long)]
    pub(crate) multiple_roots_okay: bool,
    /// Comma-separated enhancement filters (`no-gapping`, `no-shared-parents`, `no-shared-dependents`, `no-control`, `no-relcl`, `no-case`).
    #[arg(long = "enhancements")]
    pub(crate) enhancements: Vec<String>,
    /// Display detailed Precision/Recall/F1/Aligned table columns.
    #[arg(long)]
    pub(crate) detailed: bool,
    /// Display raw aligned counts alongside percentages.
    #[arg(long)]
    pub(crate) counts: bool,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalEvalbArgs {
    /// Gold PTB treebank file path.
    pub(crate) gold: PathBuf,
    /// Predicted PTB treebank file path.
    pub(crate) predicted: PathBuf,
    /// Keep top-level `ROOT`/`TOP` symbols during comparison.
    #[arg(long)]
    pub(crate) keep_root: bool,
    /// Keep punctuation leaves and tags during comparison.
    #[arg(long)]
    pub(crate) keep_punct: bool,
    /// Disable PTB functional category simplification (e.g., `NP-SBJ` -> `NP`).
    #[arg(long)]
    pub(crate) no_simplify_labels: bool,
    /// Disable `PRT` -> `ADVP` normalization.
    #[arg(long)]
    pub(crate) no_prt_to_advp: bool,
    /// Compare brackets as multisets instead of deduplicated sets.
    #[arg(long)]
    pub(crate) multiset: bool,
    /// Optional maximum sentence length filter.
    #[arg(long)]
    pub(crate) max_len: Option<usize>,
    /// Include 9-metric `TreebankStats` for both gold and predicted treebanks.
    #[arg(long)]
    pub(crate) stats: bool,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalNerArgs {
    /// Gold file path (CoNLL-U or tag-per-line file).
    pub(crate) gold: PathBuf,
    /// Predicted file path (CoNLL-U or tag-per-line file).
    pub(crate) predicted: PathBuf,
    /// Input file format (`conllu` or `tags`).
    #[arg(long, value_enum, default_value_t = NerInputFormatArg::Conllu)]
    pub(crate) input_format: NerInputFormatArg,
    /// Optional 0-based `multi_ner` column index when reading CoNLL-U.
    #[arg(long)]
    pub(crate) multi_ner_column: Option<usize>,
    /// Entity types to ignore (repeatable or comma-separated).
    #[arg(long = "ignore-tags")]
    pub(crate) ignore_tags: Vec<String>,
    /// Also compute token-level NER micro scores and confusion matrix.
    #[arg(long)]
    pub(crate) by_token: bool,
    /// Allow tolerant BIO/BIOES tag parsing instead of rejecting malformed sequences.
    #[arg(long)]
    pub(crate) non_strict_tags: bool,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalClassificationArgs {
    /// Gold labels file (one label per non-empty line).
    pub(crate) gold: PathBuf,
    /// Predicted labels file (one label per non-empty line).
    pub(crate) predicted: PathBuf,
    /// Collapse hyphenated subtags (e.g., `zh-hans` -> `zh`).
    #[arg(long)]
    pub(crate) merge_hyphen_prefix: bool,
    /// Label remap rule `from=to` (repeatable).
    #[arg(long = "remap")]
    pub(crate) remap: Vec<String>,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalMwtArgs {
    /// Gold MWT expansions file (one space-separated expansion per line).
    pub(crate) gold: PathBuf,
    /// Predicted MWT expansions file (one space-separated expansion per line).
    pub(crate) predicted: PathBuf,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalLemmaArgs {
    /// Gold lemmas file.
    pub(crate) gold: PathBuf,
    /// Predicted lemmas file.
    pub(crate) predicted: PathBuf,
    /// Input format (`lines` or `conllu`).
    #[arg(long, value_enum, default_value_t = LemmaInputFormatArg::Lines)]
    pub(crate) input_format: LemmaInputFormatArg,
    /// Skip entries where the gold lemma is `"_"`.
    #[arg(long)]
    pub(crate) ignore_underscore: bool,
    /// Compare lemmas case-insensitively.
    #[arg(long)]
    pub(crate) case_insensitive: bool,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalMorphsegArgs {
    /// Gold segmented words file (one delimited morpheme sequence per line).
    pub(crate) gold: PathBuf,
    /// Predicted segmented words file (one delimited morpheme sequence per line).
    pub(crate) predicted: PathBuf,
    /// Morpheme delimiter string (default `+`).
    #[arg(long, default_value = "+")]
    pub(crate) delimiter: String,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalCorefArgs {
    /// Gold coreference file (CoNLL-U or JSON span clusters).
    pub(crate) gold: PathBuf,
    /// Predicted coreference file (CoNLL-U or JSON span clusters).
    pub(crate) predicted: PathBuf,
    /// Explicit input format (`conllu` or `json`; inferred from `.json` extension when omitted).
    #[arg(long, value_enum)]
    pub(crate) input_format: Option<CorefInputFormatArg>,
    /// Score aggregation mode (`micro` or `macro-document`).
    #[arg(long, value_enum, default_value_t = CorefAggArg::Micro)]
    pub(crate) aggregation: CorefAggArg,
    /// Retain singleton clusters instead of filtering them out.
    #[arg(long)]
    pub(crate) include_singletons: bool,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct EvalConfusionArgs {
    /// Gold labels file (one label per non-empty line).
    pub(crate) gold: PathBuf,
    /// Predicted labels file (one label per non-empty line).
    pub(crate) predicted: PathBuf,
    /// Render zero counts as blank cells.
    #[arg(long)]
    pub(crate) hide_zeroes: bool,
    /// Omit rows/columns with zero total count.
    #[arg(long)]
    pub(crate) hide_blank: bool,
    /// Transpose confusion matrix (`p\t` instead of `t\p`).
    #[arg(long)]
    pub(crate) transpose: bool,
    /// Number of top off-diagonal confusions to list (default `10`).
    #[arg(long)]
    pub(crate) top: Option<usize>,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path (writes atomically; defaults to stdout).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct TrainArgs {
    /// Training or preparation task subcommand.
    #[command(subcommand)]
    pub(crate) task: TrainSubcommand,
}

#[derive(Debug, Subcommand)]
pub(crate) enum TrainSubcommand {
    /// Convert text word vectors into a canonical Pretrain safetensors artifact.
    Pretrain(TrainCommonArgs),
    /// Train a forward or backward character language model (CharLm).
    Charlm(TrainCommonArgs),
    /// Train a neural tokenizer and sentence splitter.
    Tokenize(TrainCommonArgs),
    /// Train a multi-word token (MWT) expander.
    Mwt(TrainCommonArgs),
    /// Train a part-of-speech and morphological features tagger.
    Pos(TrainCommonArgs),
    /// Train an ensemble lemmatizer.
    Lemma(TrainCommonArgs),
    /// Train a contextual lemma classifier and optionally attach it to a LemmaModel bundle.
    #[command(name = "lemma-classifier")]
    LemmaClassifier(TrainCommonArgs),
    /// Train a biaffine dependency parser.
    Depparse(TrainCommonArgs),
    /// Train a BiLSTM-CRF named entity recognizer.
    Ner(TrainCommonArgs),
    /// Train a CNN or constituency-backed sentiment/text classifier.
    Sentiment(TrainCommonArgs),
    /// Train a BiLSTM language identification classifier.
    Langid(TrainCommonArgs),
    /// Train a BiLSTM(-CRF) morphological segmenter.
    Morphseg(TrainCommonArgs),
    /// Train a transition-based constituency parser.
    Constituency(TrainCommonArgs),
    /// Package multiple compatible constituency models into a single DQ-169 ensemble bundle.
    #[command(name = "constituency-ensemble")]
    ConstituencyEnsemble(TrainCommonArgs),
    /// Train a neural coreference resolver.
    Coref(TrainCommonArgs),
}

/// Shared CLI flags across all 15 `stanza-resf train` subcommands (`DQ-247`, branches `2-A` & `4-A`).
#[derive(Debug, Args)]
pub(crate) struct TrainCommonArgs {
    /// Optional TOML or JSON configuration file (supports partial config deep-merge).
    #[arg(long)]
    pub(crate) config: Option<PathBuf>,
    /// Print default configuration template (`toml` or `json`, defaults to `toml`) and exit `0`.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "toml")]
    pub(crate) print_default_config: Option<ConfigFormatArg>,
    /// Canonical language code override (e.g., `en`, `ko`, `zh`).
    #[arg(short = 'l', long)]
    pub(crate) lang: Option<String>,
    /// Training data path (or input vector file for `pretrain`).
    #[arg(long)]
    pub(crate) train: Option<PathBuf>,
    /// Optional development/validation data path.
    #[arg(long)]
    pub(crate) dev: Option<PathBuf>,
    /// Explicit input format override (`conllu`, `jsonl`, `tsv`, `ptb`, `text`).
    #[arg(long)]
    pub(crate) input_format: Option<String>,
    /// Output directory (or output file path for `pretrain`).
    #[arg(long)]
    pub(crate) output_dir: Option<PathBuf>,
    /// Existing training checkpoint directory to resume from.
    #[arg(long)]
    pub(crate) resume: Option<PathBuf>,
    /// Compute device override (`cpu`, `cuda`, `cuda:0`, `metal`, `auto`).
    #[arg(long)]
    pub(crate) device: Option<String>,
    /// Maximum training epochs override.
    #[arg(long)]
    pub(crate) epochs: Option<usize>,
    /// Training batch size override.
    #[arg(long)]
    pub(crate) batch_size: Option<usize>,
    /// Learning rate override.
    #[arg(long)]
    pub(crate) lr: Option<f64>,
    /// Deterministic RNG seed override.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// Optional pretrain bundle or checkpoint path.
    #[arg(long)]
    pub(crate) pretrain: Option<PathBuf>,
    /// Optional forward CharLm bundle or checkpoint path.
    #[arg(long)]
    pub(crate) forward_charlm: Option<PathBuf>,
    /// Optional backward CharLm bundle or checkpoint path.
    #[arg(long)]
    pub(crate) backward_charlm: Option<PathBuf>,
    /// Optional local Hugging Face transformer model directory.
    #[arg(long)]
    pub(crate) bert_model: Option<PathBuf>,
    /// Enable default LoRA fine-tuning on `--bert-model`.
    #[arg(long)]
    pub(crate) lora: bool,
    /// Optional TOML or JSON `TrainingPaths` configuration file.
    #[arg(long)]
    pub(crate) paths_config: Option<PathBuf>,
    /// Existing `LemmaModel` bundle directory to attach trained `lemma-classifier` onto.
    #[arg(long)]
    pub(crate) attach_to: Option<PathBuf>,
    /// Target words (comma-separated or repeatable) for CoNLL-U `lemma-classifier` extraction.
    #[arg(long = "target-words")]
    pub(crate) target_words: Vec<String>,
    /// Target UPOS tags (comma-separated or repeatable) for CoNLL-U `lemma-classifier` extraction.
    #[arg(long = "target-upos")]
    pub(crate) target_upos: Vec<String>,
    /// Model type override (`cnn`/`constituency` for sentiment; `forward`/`backward` for charlm).
    #[arg(long)]
    pub(crate) model_type: Option<String>,
    /// Pretrained constituency parser bundle path for constituency-backed `sentiment` training.
    #[arg(long)]
    pub(crate) constituency_model: Option<PathBuf>,
    /// Member model bundle directories for `constituency-ensemble` (repeatable).
    #[arg(long = "models")]
    pub(crate) models: Vec<PathBuf>,
    /// Train dictionary-only mode (`mwt` / `lemma`).
    #[arg(long)]
    pub(crate) dict_only: bool,
    /// Report output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional destination file path for the training report (writes atomically).
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct ConvertArgs {
    /// Input `.pt`/`.pth` checkpoint file or root directory.
    pub(crate) input: PathBuf,
    /// Output safetensors file/bundle path or target directory.
    pub(crate) output: PathBuf,
    /// Output container format (`bundle` or `file`, default `bundle`).
    #[arg(long, value_enum, default_value_t = ConvertFormatArg::Bundle)]
    pub(crate) output_format: ConvertFormatArg,
    /// Skip post-write round-trip tensor parity verification.
    #[arg(long)]
    pub(crate) no_verify: bool,
    /// Continue converting remaining files after failures (exits with status `1` if any failed).
    #[arg(long)]
    pub(crate) continue_on_error: bool,
    /// Overwrite existing conversion targets instead of skipping them.
    #[arg(long)]
    pub(crate) overwrite: bool,
    /// Flatten directory layout into a single output directory instead of mirroring subdirectories.
    #[arg(long)]
    pub(crate) flat: bool,
    /// Allow non-finite (`NaN`/`Inf`) floating-point tensor elements during conversion.
    #[arg(long)]
    pub(crate) allow_non_finite: bool,
    /// Report output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
    /// Optional path to atomically save a copy of the conversion report.
    #[arg(long)]
    pub(crate) report_output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub(crate) struct ManifestArgs {
    /// Root directory containing language model artifacts (`<lang>/<processor>/<pkg>`).
    #[arg(long)]
    pub(crate) models_dir: PathBuf,
    /// Language package/alias specification file (`.toml` or `.json`).
    #[arg(long)]
    pub(crate) spec: PathBuf,
    /// Remote download URL template stored in `resources["url"]` (overrides `--spec` `url`).
    #[arg(long)]
    pub(crate) url: Option<String>,
    /// Resources version label (overrides `--spec` `resources_version`).
    #[arg(long)]
    pub(crate) resources_version: Option<String>,
    /// Previous `resources_<ver>.json` manifest for `alternate_md5` rolling carry-over.
    #[arg(long)]
    pub(crate) previous_manifest: Option<PathBuf>,
    /// Clear all `alternate_md5` and `alternate_default_md5` fields instead of carrying over.
    #[arg(long)]
    pub(crate) clear_alternate_md5: bool,
    /// Optional destination path to atomically write the validated manifest JSON.
    #[arg(short = 'o', long)]
    pub(crate) output: Option<PathBuf>,
    /// Output format written to stdout (`text` or `json`).
    #[arg(long, value_enum, default_value_t = TextJsonFormat::Text)]
    pub(crate) format: TextJsonFormat,
}
