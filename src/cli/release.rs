//! Checkpoint conversion (`stanza-resf convert`) and release manifest builder (`stanza-resf manifest`) (`DQ-248`).

// DD:DQ-248 — Exposes layer-8 batch .pt->safetensors converter and release manifest builder via CLI.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::nn::CheckpointLoadOptions;
use crate::resources::ResourceManifest;
use crate::training::release::{
    BatchConvertConfig, ConvertOutputFormat, LanguageReleaseSpec, ManifestBuildConfig,
    batch_convert_directory, build_resource_manifest, convert_checkpoint_file,
    write_resource_manifest,
};
use crate::{RESOURCES_VERSION, StanzaError};

use super::CliContext;
use super::args::{ConvertArgs, ConvertFormatArg, ManifestArgs, TextJsonFormat};
use super::error::{CliError, CliExitCode, CliResult};
use super::io::{write_json_output, write_output_text, write_text_atomic};

impl From<ConvertFormatArg> for ConvertOutputFormat {
    fn from(value: ConvertFormatArg) -> Self {
        match value {
            ConvertFormatArg::Bundle => Self::SafetensorsBundle,
            ConvertFormatArg::File => Self::SafetensorsFile,
        }
    }
}

pub(crate) fn run_convert(args: ConvertArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if !args.input.exists() {
        return Err(CliError::Runtime(StanzaError::io(
            "inspect convert input path",
            Some(args.input.clone()),
            std::io::Error::new(std::io::ErrorKind::NotFound, "input path does not exist"),
        )));
    }

    let load_opts = CheckpointLoadOptions::new().with_check_finite(!args.allow_non_finite);
    let config = BatchConvertConfig::new()
        .with_output_format(ConvertOutputFormat::from(args.output_format))
        .with_verify_roundtrip(!args.no_verify)
        .with_fail_fast(!args.continue_on_error)
        .with_overwrite(args.overwrite)
        .with_preserve_layout(!args.flat)
        .with_load_options(load_opts);

    if args.input.is_file() {
        let report = convert_checkpoint_file(&args.input, &args.output, &config)?;
        emit_single_convert_report(&report, args.format, args.report_output.as_deref(), ctx)?;
        return Ok(CliExitCode::Success);
    }

    if args.input.is_dir() {
        let report = batch_convert_directory(&args.input, &args.output, &config)?;
        emit_batch_convert_report(&report, args.format, args.report_output.as_deref(), ctx)?;
        // Branch 3-A: emit complete report even with --continue-on-error, then return exit code 1 if any failures occurred.
        if report.failures.is_empty() {
            return Ok(CliExitCode::Success);
        }
        return Ok(CliExitCode::RuntimeError);
    }

    Err(CliError::usage(format!(
        "convert input '{}' is neither a regular file nor a directory",
        args.input.display()
    )))
}

fn emit_single_convert_report(
    report: &crate::training::release::ConvertedArtifactReport,
    format: TextJsonFormat,
    report_output: Option<&Path>,
    ctx: &mut CliContext,
) -> CliResult<()> {
    match format {
        TextJsonFormat::Text => {
            let line = format!(
                "Converted {} -> {} (tensors={}, bytes={}, verified={}, skipped={})\n",
                report.source_path.display(),
                report.output_path.display(),
                report.tensor_count,
                report.total_bytes,
                report.verified_roundtrip,
                report.skipped
            );
            write_output_text(None, &line, ctx)?;
            if let Some(path) = report_output {
                write_text_atomic(path, &line)?;
            }
        }
        TextJsonFormat::Json => {
            write_json_output(None, report, ctx)?;
            if let Some(path) = report_output {
                let mut rendered = crate::serde::to_json_string_pretty(report)?;
                rendered.push('\n');
                write_text_atomic(path, &rendered)?;
            }
        }
    }
    Ok(())
}

fn emit_batch_convert_report(
    report: &crate::training::release::BatchConvertReport,
    format: TextJsonFormat,
    report_output: Option<&Path>,
    ctx: &mut CliContext,
) -> CliResult<()> {
    match format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(None, &summary, ctx)?;
            if let Some(path) = report_output {
                write_text_atomic(path, &summary)?;
            }
        }
        TextJsonFormat::Json => {
            write_json_output(None, report, ctx)?;
            if let Some(path) = report_output {
                let mut rendered = crate::serde::to_json_string_pretty(report)?;
                rendered.push('\n');
                write_text_atomic(path, &rendered)?;
            }
        }
    }
    Ok(())
}

/// Internal CLI-only per-language DTO allowing optional `dependencies` / `packages` in TOML/JSON specs.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LanguageSpecDto {
    #[serde(default)]
    lang_name: Option<String>,
    #[serde(default)]
    packages: BTreeMap<String, crate::resources::PackageProcessors>,
    #[serde(default)]
    default_processors: Option<crate::resources::PackageProcessors>,
    #[serde(default)]
    dependencies: BTreeMap<String, BTreeMap<String, Vec<crate::resources::ModelDependency>>>,
}

impl From<LanguageSpecDto> for LanguageReleaseSpec {
    fn from(dto: LanguageSpecDto) -> Self {
        let mut spec = LanguageReleaseSpec::new();
        if let Some(name) = dto.lang_name {
            spec = spec.with_lang_name(name);
        }
        for (pkg, procs) in dto.packages {
            spec = spec.with_package(pkg, procs);
        }
        if let Some(def_procs) = dto.default_processors {
            spec = spec.with_default_processors(def_procs);
        }
        for (proc_name, pkg_map) in dto.dependencies {
            for (pkg_name, deps) in pkg_map {
                spec = spec.with_dependencies(proc_name.clone(), pkg_name, deps);
            }
        }
        spec
    }
}

/// Internal CLI-only DTO for `stanza-resf manifest --spec <toml|json>` (`STOP-0` branch `3-A`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestSpecDto {
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    resources_version: Option<String>,
    languages: BTreeMap<String, LanguageSpecDto>,
    #[serde(default)]
    aliases: BTreeMap<String, String>,
}

fn load_manifest_spec(path: &Path) -> CliResult<ManifestSpecDto> {
    let raw = fs::read_to_string(path).map_err(|err| {
        CliError::Runtime(StanzaError::io(
            "read manifest spec file",
            Some(path.to_path_buf()),
            err,
        ))
    })?;
    let is_toml = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"));
    let parsed = if is_toml {
        toml::from_str::<ManifestSpecDto>(&raw)
            .map_err(|err| CliError::usage(format!("invalid TOML manifest spec: {err}")))?
    } else {
        serde_json::from_str::<ManifestSpecDto>(&raw)
            .map_err(|err| CliError::usage(format!("invalid JSON manifest spec: {err}")))?
    };
    Ok(parsed)
}

pub(crate) fn run_manifest(args: ManifestArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let spec = load_manifest_spec(&args.spec)?;

    let url = args.url.or(spec.url).ok_or_else(|| {
        CliError::usage(
            "manifest requires '--url <template>' or a top-level 'url' field inside --spec",
        )
    })?;
    let resources_version = args
        .resources_version
        .or(spec.resources_version)
        .unwrap_or_else(|| RESOURCES_VERSION.to_string());

    let mut cfg = ManifestBuildConfig::new(url)
        .with_resources_version(resources_version)
        .with_clear_alternate_md5(args.clear_alternate_md5);

    for (lang, lang_spec) in spec.languages {
        cfg = cfg.with_language(lang, lang_spec.into());
    }
    for (alias, target) in spec.aliases {
        cfg = cfg.with_alias(alias, target);
    }
    if let Some(prev_path) = &args.previous_manifest {
        let prev = ResourceManifest::load_file(prev_path)?;
        cfg = cfg.with_previous_manifest(prev);
    }

    if let Some(out_path) = &args.output {
        let (_manifest, report) = write_resource_manifest(&args.models_dir, out_path, &cfg)?;
        match args.format {
            TextJsonFormat::Text => {
                let mut summary = report.format_summary();
                if !summary.ends_with('\n') {
                    summary.push('\n');
                }
                write_output_text(None, &summary, ctx)?;
            }
            TextJsonFormat::Json => {
                write_json_output(None, &report, ctx)?;
            }
        }
    } else {
        let (manifest, report) = build_resource_manifest(&args.models_dir, &cfg)?;
        match args.format {
            TextJsonFormat::Text => {
                let mut summary = report.format_summary();
                if !summary.ends_with('\n') {
                    summary.push('\n');
                }
                write_output_text(None, &summary, ctx)?;
            }
            TextJsonFormat::Json => {
                write_json_output(None, &manifest, ctx)?;
            }
        }
    }

    Ok(CliExitCode::Success)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::run_cli_with_context;
    use crate::cli::tests::make_test_context;
    use crate::nn::{Checkpoint, CheckpointFormat, ComputeDevice, Tensor};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static REL_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = REL_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-cli-rel-{label}-{}-{seq}",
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

    fn write_malicious_pickle(path: &Path) {
        // Pickle protocol 2: GLOBAL 'os' 'system'
        let bytes = b"\x80\x02cos\nsystem\n.";
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn convert_continue_on_error_returns_exit_code_1_and_prints_full_report() {
        let dir = TempDir::new("convert-fail");
        let src_dir = dir.path.join("src");
        let out_dir = dir.path.join("out");
        fs::create_dir_all(&src_dir).unwrap();
        write_malicious_pickle(&src_dir.join("bad.pt"));

        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "convert",
                src_dir.to_str().unwrap(),
                out_dir.to_str().unwrap(),
                "--continue-on-error",
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(
            code,
            CliExitCode::RuntimeError,
            "stderr={}",
            err.as_string()
        );
        let val: serde_json::Value = serde_json::from_str(&out.as_string()).unwrap();
        assert_eq!(val["failures"].as_array().unwrap().len(), 1);
        assert_eq!(val["failures"][0]["error_code"], "E403");
    }

    #[test]
    fn manifest_cli_builds_validates_and_writes_manifest_with_alternate_md5() {
        let dir = TempDir::new("manifest");
        let models_dir = dir.path.join("models");
        let tok_bundle = models_dir.join("en/tokenize/ewt");
        fs::create_dir_all(&tok_bundle).unwrap();
        let dev = ComputeDevice::cpu();
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle);
        ckpt.insert_tensor("w", Tensor::from_slice_f32(&[1.0, 2.0], [2], &dev).unwrap());
        crate::nn::save_checkpoint(&tok_bundle, &ckpt).unwrap();

        let spec_path = dir.path.join("spec.json");
        fs::write(
            &spec_path,
            r#"{
  "url": "https://example.org/models/{lang}/{filename}",
  "resources_version": "1.15.0",
  "languages": {
    "en": {
      "lang_name": "English",
      "packages": {
        "default": { "tokenize": "ewt" }
      },
      "default_processors": { "tokenize": "ewt" },
      "dependencies": {}
    }
  },
  "aliases": { "english": "en" }
}"#,
        )
        .unwrap();

        let out_manifest = dir.path.join("resources_1.15.0.json");
        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "manifest",
                "--models-dir",
                models_dir.to_str().unwrap(),
                "--spec",
                spec_path.to_str().unwrap(),
                "--output",
                out_manifest.to_str().unwrap(),
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        let rep: serde_json::Value = serde_json::from_str(&out.as_string()).unwrap();
        assert_eq!(rep["language_count"], 1);
        assert_eq!(rep["model_count"], 1);

        let loaded = ResourceManifest::load_file(&out_manifest).unwrap();
        assert!(loaded.validate().is_ok());
    }
}
