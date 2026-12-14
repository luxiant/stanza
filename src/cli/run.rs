//! Inference CLI subcommand (`stanza-resf run` / alias `stanza-resf annotate`) (`DQ-244`).

// DD:DQ-244 — Connects single-language and multilingual pipelines with streaming, parallel batch, and flat options.

use crate::models::{default_multilingual_options, default_pipeline_options};
use crate::pipeline::{
    ConfigValue, DEFAULT_STREAM_BATCH_SIZE, DeviceSpec, MultilingualPipeline, Pipeline,
    PipelineInput,
};
use crate::resources::DownloadMethod;
use crate::{CoNLL, Document, StanzaError};

use super::CliContext;
use super::args::{RunArgs, RunInputFormat, RunOutputFormat};
use super::error::{CliError, CliExitCode, CliResult};
use super::io::{read_input_text, write_json_output, write_output_text};
use super::resources::{parse_package_spec, parse_processor_spec};

/// Parses a single `--option <key=value>` entry according to `STOP-0` branch `5-A`:
/// `str:<raw>` forces a string; otherwise infers `Bool` -> `Int` -> finite `Float` -> `String`.
pub(crate) fn parse_flat_option(raw: &str) -> CliResult<(String, ConfigValue)> {
    let Some((key, value)) = raw.split_once('=') else {
        return Err(CliError::usage(format!(
            "invalid --option '{raw}'; expected 'key=value'"
        )));
    };
    let key = key.trim();
    if key.is_empty() {
        return Err(CliError::usage(format!(
            "invalid --option '{raw}'; key must not be empty"
        )));
    }
    let parsed_val = parse_config_value(value);
    Ok((key.to_string(), parsed_val))
}

fn parse_config_value(raw: &str) -> ConfigValue {
    if let Some(forced) = raw.strip_prefix("str:") {
        return ConfigValue::String(forced.to_string());
    }
    if raw == "true" {
        return ConfigValue::Bool(true);
    }
    if raw == "false" {
        return ConfigValue::Bool(false);
    }
    if let Ok(int_val) = raw.parse::<i64>() {
        return ConfigValue::Int(int_val);
    }
    if let Ok(float_val) = raw.parse::<f64>()
        && float_val.is_finite()
    {
        return ConfigValue::Float(float_val);
    }
    ConfigValue::String(raw.to_string())
}

fn parse_device_spec(raw: &str) -> CliResult<DeviceSpec> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::usage("--device value must not be empty"));
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "auto" => Ok(DeviceSpec::Auto),
        "cpu" => Ok(DeviceSpec::Cpu),
        "cuda" | "gpu" => Ok(DeviceSpec::Gpu(0)),
        _ => {
            if let Some(idx_str) = lower
                .strip_prefix("cuda:")
                .or_else(|| lower.strip_prefix("gpu:"))
            {
                let idx = idx_str.parse::<usize>().map_err(|_| {
                    CliError::usage(format!("invalid GPU device index in '--device {trimmed}'"))
                })?;
                Ok(DeviceSpec::Gpu(idx))
            } else {
                Ok(DeviceSpec::Named(trimmed.to_string()))
            }
        }
    }
}

pub(crate) fn run_pipeline(args: RunArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if args.threads == 0 {
        return Err(CliError::usage("--threads must be at least 1"));
    }
    if args.batch_size == Some(0) {
        return Err(CliError::usage("--batch-size must be at least 1"));
    }
    if args.cpu && args.use_gpu {
        return Err(CliError::usage("--cpu and --use-gpu cannot both be set"));
    }

    let device = match (&args.device, args.cpu) {
        (Some(spec), _) => Some(parse_device_spec(spec)?),
        (None, true) => Some(DeviceSpec::Cpu),
        (None, false) => None,
    };

    let mut flat_options = Vec::with_capacity(args.options.len());
    for raw_opt in &args.options {
        flat_options.push(parse_flat_option(raw_opt)?);
    }

    let raw_input = read_input_text(args.input.as_deref(), ctx)?;
    let is_multilingual = args.multilingual || args.lang.eq_ignore_ascii_case("multilingual");

    let download_method = if args.offline {
        Some(DownloadMethod::None)
    } else {
        args.download_method.map(DownloadMethod::from)
    };

    let resource_config = if args.no_resources {
        None
    } else {
        Some(ctx.resolve_resource_config(args.model_dir.as_deref())?)
    };

    let docs = if is_multilingual {
        run_multilingual(
            &args,
            &raw_input,
            device,
            download_method,
            resource_config,
            ctx,
        )?
    } else {
        run_single_language(
            &args,
            &raw_input,
            device,
            download_method,
            resource_config,
            flat_options,
            ctx,
        )?
    };

    emit_documents(&docs, args.format, args.output.as_deref(), ctx)?;
    Ok(CliExitCode::Success)
}

fn run_single_language(
    args: &RunArgs,
    raw_input: &str,
    device: Option<DeviceSpec>,
    download_method: Option<DownloadMethod>,
    resource_config: Option<crate::ResourceConfig>,
    flat_options: Vec<(String, ConfigValue)>,
    ctx: &CliContext,
) -> CliResult<Vec<Document>> {
    let mut opts = default_pipeline_options(&args.lang)
        .with_use_resources(!args.no_resources)
        .with_pretagged(args.pretagged)
        .with_tokenize_pretokenized(args.tokenize_pretokenized);

    if let Some(pkg_raw) = &args.package {
        opts = opts.with_package(parse_package_spec(pkg_raw)?);
    }
    if let Some(proc_raw) = &args.processors {
        opts = opts.with_processors(parse_processor_spec(proc_raw)?);
    }
    if let Some(method) = download_method {
        opts = opts.with_download_method(method);
    }
    if let Some(cfg) = resource_config {
        opts = opts.with_resource_config(cfg);
    } else if let Some(dir) = &args.model_dir {
        opts = opts.with_model_dir(dir);
    }
    if let Some(dev) = device {
        opts = opts.with_device(dev);
    } else if args.use_gpu {
        opts = opts.with_use_gpu(true);
    }
    for (k, v) in flat_options {
        opts = opts.with_flat_option(k, v);
    }

    let pipeline = match ctx.transport() {
        Some(transport) => Pipeline::with_options_and_transport(opts, transport.as_ref())?,
        None => Pipeline::with_options(opts)?,
    };

    let inputs = build_inputs(
        raw_input,
        args.input_format,
        args.stream || args.threads > 1,
    )?;
    if args.stream {
        let batch_size = args.batch_size.unwrap_or(DEFAULT_STREAM_BATCH_SIZE);
        let mut results = Vec::new();
        for doc_res in pipeline.stream(inputs, batch_size)? {
            results.push(doc_res?);
        }
        return Ok(results);
    }
    if args.threads > 1 {
        return Ok(pipeline.bulk_process_parallel(inputs, args.threads)?);
    }
    let mut results = Vec::with_capacity(inputs.len());
    for item in inputs {
        results.push(pipeline.process(item)?);
    }
    Ok(results)
}

fn run_multilingual(
    args: &RunArgs,
    raw_input: &str,
    device: Option<DeviceSpec>,
    download_method: Option<DownloadMethod>,
    resource_config: Option<crate::ResourceConfig>,
    ctx: &CliContext,
) -> CliResult<Vec<Document>> {
    let mut opts = default_multilingual_options().with_use_resources(!args.no_resources);
    if let Some(method) = download_method {
        opts = opts.with_download_method(method);
    }
    if let Some(cfg) = resource_config {
        opts = opts.with_resource_config(cfg);
    } else if let Some(dir) = &args.model_dir {
        opts = opts.with_model_dir(dir);
    }
    if let Some(dev) = device {
        opts = opts.with_device(dev);
    } else if args.use_gpu {
        opts = opts.with_use_gpu(true);
    }
    if let Some(cache_size) = args.max_cache_size {
        if cache_size == 0 {
            return Err(CliError::usage("--max-cache-size must be at least 1"));
        }
        opts = opts.with_max_cache_size(cache_size);
    }
    if let Some(restrict) = args.restrict {
        opts = opts.with_restrict(restrict);
    }
    if !args.allow_lang.is_empty() {
        opts = opts.with_allowed_languages(args.allow_lang.clone());
    }
    if let Some(proc_raw) = &args.processors {
        let spec = parse_processor_spec(proc_raw)?;
        if let crate::resources::ProcessorSpec::List(list) = spec {
            opts = opts.with_default_processors(list);
        }
    }

    let ml = match ctx.transport() {
        Some(transport) => {
            MultilingualPipeline::with_options_and_transport(opts, transport.clone())?
        }
        None => MultilingualPipeline::with_options(opts)?,
    };

    let inputs = build_inputs(
        raw_input,
        args.input_format,
        args.stream || args.threads > 1,
    )?;
    Ok(ml.bulk_process(inputs)?)
}

fn build_inputs(
    raw: &str,
    format: RunInputFormat,
    split_paragraphs: bool,
) -> CliResult<Vec<PipelineInput>> {
    match format {
        RunInputFormat::Text => {
            if split_paragraphs {
                let normalized = raw.replace("\r\n", "\n");
                let blocks: Vec<PipelineInput> = normalized
                    .split("\n\n")
                    .map(str::trim)
                    .filter(|block| !block.is_empty())
                    .map(|block| PipelineInput::Text(block.to_string()))
                    .collect();
                if blocks.is_empty() {
                    Ok(vec![PipelineInput::Text(String::new())])
                } else {
                    Ok(blocks)
                }
            } else {
                Ok(vec![PipelineInput::Text(raw.to_string())])
            }
        }
        RunInputFormat::Conllu => {
            let doc = CoNLL::conll2doc(raw)?;
            Ok(vec![PipelineInput::Document(doc)])
        }
        RunInputFormat::Pretokenized => {
            let sents: Vec<Vec<String>> = raw
                .lines()
                .map(|line| {
                    line.split_whitespace()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                })
                .filter(|tokens| !tokens.is_empty())
                .collect();
            Ok(vec![PipelineInput::Pretokenized(sents)])
        }
    }
}

fn emit_documents(
    docs: &[Document],
    format: RunOutputFormat,
    output: Option<&std::path::Path>,
    ctx: &mut CliContext,
) -> CliResult<()> {
    match format {
        RunOutputFormat::Conllu => {
            let mut rendered = String::new();
            for (idx, doc) in docs.iter().enumerate() {
                if idx > 0 && !rendered.ends_with("\n\n") {
                    rendered.push('\n');
                }
                rendered.push_str(&CoNLL::doc2conll_text(doc));
            }
            write_output_text(output, &rendered, ctx)?;
        }
        RunOutputFormat::Json => {
            if docs.len() == 1 {
                write_json_output(output, &docs[0].to_dict(), ctx)?;
            } else {
                let dicts: Vec<_> = docs.iter().map(Document::to_dict).collect();
                write_json_output(output, &dicts, ctx)?;
            }
        }
        RunOutputFormat::Text => {
            let mut rendered = String::new();
            for doc in docs {
                for sent in doc.sentences() {
                    if let Some(text) = sent.text() {
                        rendered.push_str(text);
                    } else {
                        let joined: Vec<&str> = sent.words().map(|w| w.text()).collect();
                        rendered.push_str(&joined.join(" "));
                    }
                    rendered.push('\n');
                }
            }
            write_output_text(output, &rendered, ctx)?;
        }
        RunOutputFormat::Ptb => {
            let mut rendered = String::new();
            for (doc_idx, doc) in docs.iter().enumerate() {
                for (sent_idx, sent) in doc.sentences().iter().enumerate() {
                    let Some(tree) = sent.constituency() else {
                        return Err(CliError::Runtime(StanzaError::pipeline(format!(
                            "document {doc_idx} sentence {sent_idx} has no constituency tree for '--format ptb'"
                        ))));
                    };
                    rendered.push_str(&tree.to_ptb_string());
                    rendered.push('\n');
                }
            }
            write_output_text(output, &rendered, ctx)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::run_cli_with_context;
    use crate::cli::tests::make_test_context;

    #[test]
    fn parse_flat_option_follows_branch_5a_precedence() {
        assert_eq!(
            parse_flat_option("flag=true").unwrap(),
            ("flag".into(), ConfigValue::Bool(true))
        );
        assert_eq!(
            parse_flat_option("flag=false").unwrap(),
            ("flag".into(), ConfigValue::Bool(false))
        );
        assert_eq!(
            parse_flat_option("batch=32").unwrap(),
            ("batch".into(), ConfigValue::Int(32))
        );
        assert_eq!(
            parse_flat_option("lr=0.25").unwrap(),
            ("lr".into(), ConfigValue::Float(0.25))
        );
        assert_eq!(
            parse_flat_option("nan_str=NaN").unwrap(),
            ("nan_str".into(), ConfigValue::String("NaN".into()))
        );
        assert_eq!(
            parse_flat_option("forced=str:42").unwrap(),
            ("forced".into(), ConfigValue::String("42".into()))
        );
        assert_eq!(
            parse_flat_option("forced_bool=str:true").unwrap(),
            ("forced_bool".into(), ConfigValue::String("true".into()))
        );
        assert!(parse_flat_option("missing_equals").is_err());
        assert!(parse_flat_option("=value").is_err());
    }

    #[test]
    fn run_offline_no_resources_identity_lemma_and_annotate_alias() {
        let conllu = "# text = Cats run.\n1\tCats\t_\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\trun\t_\tVERB\tVBP\t_\t0\troot\t_\t_\n\n";
        let (mut ctx, stdout, stderr) = make_test_context(conllu);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "annotate",
                "--lang",
                "en",
                "--no-resources",
                "--processors",
                "tokenize=pretokenized,lemma=identity",
                "--input-format",
                "conllu",
                "--format",
                "conllu",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", stderr.as_string());
        let out = stdout.as_string();
        assert!(out.contains("1\tCats\tCats\tNOUN"));
        assert!(out.contains("2\trun\trun\tVERB"));
    }

    #[test]
    fn run_pretokenized_stream_and_parallel_threads_work() {
        let (mut ctx, stdout, stderr) = make_test_context("Hello world\nCats run\n");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "run",
                "--lang",
                "en",
                "--no-resources",
                "--processors",
                "tokenize=pretokenized,lemma=identity",
                "--input-format",
                "pretokenized",
                "--stream",
                "--batch-size",
                "2",
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", stderr.as_string());
        let parsed: serde_json::Value = serde_json::from_str(&stdout.as_string()).unwrap();
        assert!(parsed.is_array());

        let (mut ctx2, stdout2, stderr2) = make_test_context("First doc.\n\nSecond doc.\n");
        let code2 = run_cli_with_context(
            [
                "stanza-resf",
                "run",
                "--lang",
                "en",
                "--no-resources",
                "--processors",
                "tokenize=pretokenized,lemma=identity",
                "--threads",
                "2",
                "--format",
                "text",
            ],
            &mut ctx2,
        );
        assert_eq!(
            code2,
            CliExitCode::Success,
            "stderr={}",
            stderr2.as_string()
        );
        let text_out = stdout2.as_string();
        assert!(text_out.contains("First doc."));
        assert!(text_out.contains("Second doc."));
    }

    #[test]
    fn run_ptb_format_fails_with_e301_when_trees_missing() {
        let conllu = "# text = Hello\n1\tHello\tHello\tINTJ\tUH\t_\t0\troot\t_\t_\n\n";
        let (mut ctx, _stdout, stderr) = make_test_context(conllu);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "run",
                "--lang",
                "en",
                "--no-resources",
                "--processors",
                "tokenize=pretokenized,lemma=identity",
                "--input-format",
                "conllu",
                "--format",
                "ptb",
                "--error-format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::RuntimeError);
        let err_json: serde_json::Value = serde_json::from_str(&stderr.as_string()).unwrap();
        assert_eq!(err_json["code"], "E301");
    }

    #[test]
    fn run_threads_zero_returns_usage_error() {
        let (mut ctx, _stdout, _stderr) = make_test_context("hello");
        let code = run_cli_with_context(["stanza-resf", "run", "--threads", "0"], &mut ctx);
        assert_eq!(code, CliExitCode::UsageError);
    }
}
