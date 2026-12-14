//! Resource management CLI subcommands (`stanza-resf download`, `stanza-resf list-installed`) (`DQ-243`).

// DD:DQ-243 — Exposes layer-3 download and list-installed operations with injectable transport and text/json formatting.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::resources::{
    DownloadMethod, DownloadOptions, InstalledLanguage, PackageSpec, ProcessorSpec, ProxyConfig,
    ResourceCache, TransportConfig, download_with_options, download_with_transport,
};
use crate::{DownloadReport, normalize_lang_code};

use super::CliContext;
use super::args::{DownloadArgs, DownloadMethodArg, ListInstalledArgs, TextJsonFormat};
use super::error::{CliError, CliExitCode, CliResult};
use super::io::{write_json_output, write_output_text};

impl From<DownloadMethodArg> for DownloadMethod {
    fn from(value: DownloadMethodArg) -> Self {
        match value {
            DownloadMethodArg::None => Self::None,
            DownloadMethodArg::Reuse => Self::ReuseResources,
            DownloadMethodArg::Download => Self::DownloadResources,
        }
    }
}

/// Parses a CLI `--package` specification into a layer-3 [`PackageSpec`].
pub(crate) fn parse_package_spec(raw: &str) -> CliResult<PackageSpec> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::usage("--package value must not be empty"));
    }
    if trimmed.eq_ignore_ascii_case("default") {
        return Ok(PackageSpec::Default);
    }
    if trimmed.eq_ignore_ascii_case("none") {
        return Ok(PackageSpec::None);
    }
    if trimmed.contains('=') {
        let mut map = BTreeMap::new();
        for item in trimmed.split(',') {
            let entry = item.trim();
            if entry.is_empty() {
                continue;
            }
            let Some((proc_name, pkg_name)) = entry.split_once('=') else {
                return Err(CliError::usage(format!(
                    "invalid --package entry '{entry}'; expected 'processor=package'"
                )));
            };
            let proc_name = proc_name.trim();
            let pkg_name = pkg_name.trim();
            if proc_name.is_empty() || pkg_name.is_empty() {
                return Err(CliError::usage(format!(
                    "invalid --package entry '{entry}'; processor and package must be non-empty"
                )));
            }
            map.insert(proc_name.to_string(), pkg_name.to_string());
        }
        if map.is_empty() {
            return Err(CliError::usage("--package mapping must not be empty"));
        }
        return Ok(PackageSpec::PerProcessor(map));
    }
    Ok(PackageSpec::Single(trimmed.to_string()))
}

/// Parses a CLI `--processors` specification into a layer-3 [`ProcessorSpec`].
pub(crate) fn parse_processor_spec(raw: &str) -> CliResult<ProcessorSpec> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::usage("--processors value must not be empty"));
    }
    if trimmed.contains('=') {
        let mut overrides: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for item in trimmed.split(',') {
            let entry = item.trim();
            if entry.is_empty() {
                continue;
            }
            if let Some((proc_name, pkg_spec)) = entry.split_once('=') {
                let proc_name = proc_name.trim();
                let pkg_spec = pkg_spec.trim();
                if proc_name.is_empty() || pkg_spec.is_empty() {
                    return Err(CliError::usage(format!(
                        "invalid --processors entry '{entry}'; processor and package must be non-empty"
                    )));
                }
                let pkgs: Vec<String> = pkg_spec
                    .split('+')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect();
                if pkgs.is_empty() {
                    return Err(CliError::usage(format!(
                        "invalid --processors entry '{entry}'; package list must be non-empty"
                    )));
                }
                overrides.insert(proc_name.to_string(), pkgs);
            } else {
                overrides.insert(entry.to_string(), vec!["default".to_string()]);
            }
        }
        if overrides.is_empty() {
            return Err(CliError::usage("--processors overrides must not be empty"));
        }
        return Ok(ProcessorSpec::Overrides(overrides));
    }
    ProcessorSpec::from_comma_separated(trimmed).map_err(CliError::from)
}

pub(crate) fn run_download(args: DownloadArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let mut cfg = ctx.resolve_resource_config(args.model_dir.as_deref())?;
    if let Some(url) = &args.resources_url {
        cfg = cfg.with_resources_url(url);
    }
    if let Some(branch) = &args.resources_branch {
        cfg = cfg.with_resources_branch(branch);
    }
    if let Some(version) = &args.resources_version {
        cfg = cfg.with_resources_version(version);
    }
    if let Some(model_url) = &args.model_url {
        cfg = cfg.with_model_url(model_url);
    }

    let mut transport_cfg = TransportConfig::new();
    if args.proxy.is_some() || !args.no_proxy.is_empty() {
        let mut proxy = ProxyConfig::default();
        if let Some(uri) = &args.proxy {
            proxy = proxy.with_all(uri);
        }
        if !args.no_proxy.is_empty() {
            proxy = proxy.with_no_proxy(args.no_proxy.clone());
        }
        transport_cfg = transport_cfg.with_proxy(proxy);
    }
    if let Some(token) = &args.hf_token {
        transport_cfg = transport_cfg.with_hf_token(token)?;
    }

    let mut options = DownloadOptions::new(&args.lang)
        .with_resource_config(cfg)
        .with_download_method(DownloadMethod::from(args.download_method))
        .with_prefer_default_zip(!args.no_default_zip)
        .with_maybe_add_mwt(!args.no_mwt)
        .with_allow_pretrain(!args.no_pretrain)
        .with_transport_config(transport_cfg);

    if let Some(pkg_raw) = &args.package {
        options = options.with_package(parse_package_spec(pkg_raw)?);
    }
    if let Some(proc_raw) = &args.processors {
        options = options.with_processors(parse_processor_spec(proc_raw)?);
    }

    let report = match ctx.transport() {
        Some(transport) => download_with_transport(&options, transport.as_ref())?,
        None => download_with_options(&options)?,
    };

    match args.format {
        TextJsonFormat::Text => {
            let rendered = format_download_report(&report);
            write_output_text(args.output.as_deref(), &rendered, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &report, ctx)?;
        }
    }

    Ok(CliExitCode::Success)
}

fn format_download_report(report: &DownloadReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Downloaded resources for '{}'\n  model_dir: {}\n  method: {}\n  manifest_fetched: {}\n  artifacts: {}\n  extracted_files: {}\n  bytes: {}\n",
        report.lang(),
        report.model_dir().display(),
        report.download_method().as_str(),
        report.manifest_fetched(),
        report.artifacts().len(),
        report.extracted_files().len(),
        report.total_downloaded_bytes(),
    ));
    for artifact in report.artifacts() {
        out.push_str(&format!(
            "  - {}/{}: {}\n",
            artifact.processor(),
            artifact.package(),
            artifact.local_path().display()
        ));
    }
    out
}

#[derive(Debug, Serialize)]
struct FilteredInstalledView<'a> {
    root_dir: String,
    languages: BTreeMap<String, &'a InstalledLanguage>,
}

pub(crate) fn run_list_installed(
    args: ListInstalledArgs,
    ctx: &mut CliContext,
) -> CliResult<CliExitCode> {
    let cfg = ctx.resolve_resource_config(args.model_dir.as_deref())?;
    let cache = ResourceCache::from_config(&cfg);
    let inventory = cache.list_installed()?;

    let filter_lang = match args.lang.as_deref() {
        Some(raw) => Some(normalize_lang_code(raw)?),
        None => None,
    };

    match args.format {
        TextJsonFormat::Text => {
            let rendered = match filter_lang.as_deref() {
                None => {
                    let mut text = inventory.format_installed();
                    if !text.ends_with('\n') {
                        text.push('\n');
                    }
                    text
                }
                Some(lang_code) => format_filtered_installed(inventory.language(lang_code)),
            };
            write_output_text(args.output.as_deref(), &rendered, ctx)?;
        }
        TextJsonFormat::Json => match filter_lang.as_deref() {
            None => {
                write_json_output(args.output.as_deref(), &inventory, ctx)?;
            }
            Some(lang_code) => {
                let mut languages = BTreeMap::new();
                if let Some(lang_entry) = inventory.language(lang_code) {
                    languages.insert(lang_code.to_string(), lang_entry);
                }
                let view = FilteredInstalledView {
                    root_dir: inventory.root_dir().display().to_string(),
                    languages,
                };
                write_json_output(args.output.as_deref(), &view, ctx)?;
            }
        },
    }

    Ok(CliExitCode::Success)
}

fn format_filtered_installed(entry: Option<&InstalledLanguage>) -> String {
    let Some(lang) = entry else {
        return "No installed models found.\n".to_string();
    };
    let mut rows: Vec<[String; 5]> = Vec::new();
    for model in lang.models() {
        rows.push([
            lang.lang().to_string(),
            lang.lang_name().to_string(),
            model.processor().to_string(),
            model.package().unwrap_or("-").to_string(),
            format!("{} B", model.size_bytes()),
        ]);
    }
    if rows.is_empty() {
        return "No installed models found.\n".to_string();
    }
    let headers = ["Lang", "Language", "Processor", "Package", "Size"];
    let mut widths = [
        headers[0].len(),
        headers[1].len(),
        headers[2].len(),
        headers[3].len(),
        headers[4].len(),
    ];
    for row in &rows {
        for (idx, cell) in row.iter().enumerate() {
            if cell.len() > widths[idx] {
                widths[idx] = cell.len();
            }
        }
    }
    let mut out = format!(
        "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {:>w4$}\n",
        headers[0],
        headers[1],
        headers[2],
        headers[3],
        headers[4],
        w0 = widths[0],
        w1 = widths[1],
        w2 = widths[2],
        w3 = widths[3],
        w4 = widths[4],
    );
    for row in rows {
        out.push_str(&format!(
            "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {:>w4$}\n",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3],
            w4 = widths[4],
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::run_cli_with_context;
    use crate::cli::tests::make_test_context;
    use crate::resources::{
        Md5Hasher, ResourceTransport, TransferRequest, TransferResponse, md5_bytes,
    };
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-cli-res-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct MockTransport {
        responses: BTreeMap<String, Vec<u8>>,
    }

    impl ResourceTransport for MockTransport {
        fn fetch_to_writer(
            &self,
            request: &TransferRequest,
            writer: &mut dyn Write,
        ) -> crate::Result<TransferResponse> {
            let data = self.responses.get(request.url()).ok_or_else(|| {
                crate::StanzaError::resource(format!("missing URL {}", request.url()))
            })?;
            writer
                .write_all(data)
                .map_err(|err| crate::StanzaError::io("mock write", None, err))?;
            Ok(TransferResponse::new(
                request.url(),
                200,
                data.len() as u64,
                Some(data.len() as u64),
            ))
        }
    }

    #[test]
    fn download_and_list_installed_work_with_mock_transport_and_env_map() {
        let dir = TempDir::new("download-list");
        let payload = b"synthetic-tokenize-model-bytes".to_vec();
        let md5 = md5_bytes(&payload);
        let mut hasher = Md5Hasher::new();
        hasher.update(&payload);
        assert_eq!(md5, hasher.finalize_hex());

        let manifest_json = format!(
            r#"{{
  "url": "https://mock.local/models/{{lang}}/{{filename}}",
  "en": {{
    "lang_name": "English",
    "tokenize": {{
      "ewt": {{ "md5": "{md5}" }}
    }},
    "packages": {{
      "default": {{ "tokenize": "ewt" }}
    }},
    "default_processors": {{ "tokenize": "ewt" }}
  }}
}}"#
        );

        let mut responses = BTreeMap::new();
        responses.insert(
            "https://mock.local/resources/resources_1.15.0.json".to_string(),
            manifest_json.into_bytes(),
        );
        responses.insert(
            "https://mock.local/models/en/tokenize/ewt.pt".to_string(),
            payload,
        );

        let transport = Arc::new(MockTransport { responses });
        let mut env_map = BTreeMap::new();
        env_map.insert(
            crate::ENV_RESOURCES_DIR.to_string(),
            dir.path.display().to_string(),
        );

        let (ctx, stdout, stderr) = make_test_context("");
        let mut ctx = ctx.with_transport(transport).with_env_map(env_map.clone());
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "download",
                "en",
                "--processors",
                "tokenize",
                "--no-default-zip",
                "--no-mwt",
                "--no-pretrain",
                "--resources-url",
                "https://mock.local/resources",
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", stderr.as_string());
        let report_val: serde_json::Value = serde_json::from_str(&stdout.as_string()).unwrap();
        assert_eq!(report_val["lang"], "en");
        assert_eq!(report_val["artifacts"].as_array().unwrap().len(), 1);

        let (ctx2, stdout2, stderr2) = make_test_context("");
        let mut ctx2 = ctx2.with_env_map(env_map);
        let code2 = run_cli_with_context(
            [
                "stanza-resf",
                "list-installed",
                "--lang",
                "en",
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
        let table = stdout2.as_string();
        assert!(table.contains("tokenize"));
        assert!(table.contains("ewt"));
    }

    #[test]
    fn invalid_package_or_processors_returns_usage_error() {
        assert!(parse_package_spec("").is_err());
        assert!(parse_package_spec("pos=").is_err());
        assert!(parse_processor_spec("pos=").is_err());
    }
}
