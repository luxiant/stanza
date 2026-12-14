//! Integrated CoNLL-U Level 1-5 validation subcommand (`stanza-resf validate`) (`DQ-245`).

// DD:DQ-245 — Runs layer-2/layer-8 CoNLL-U validation and maps detected violations to CliExitCode::ValidationFailed (3).

use crate::training::ud_validate::{
    UdExtendedValidationLevel, UdExtendedValidationOptions, UdLanguageMetadata,
    validate_conllu_extended_str,
};
use crate::{ValidationLevel, ValidationOptions};

use super::CliContext;
use super::args::{TextJsonFormat, ValidateArgs};
use super::error::{CliError, CliExitCode, CliResult};
use super::io::{read_input_text, write_json_output, write_output_text};

pub(crate) fn run_validate(args: ValidateArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let ext_level = match args.level {
        1 => UdExtendedValidationLevel::Level1,
        2 => UdExtendedValidationLevel::Level2,
        3 => UdExtendedValidationLevel::Level3,
        4 => UdExtendedValidationLevel::Level4,
        5 => UdExtendedValidationLevel::Level5,
        other => {
            return Err(CliError::usage(format!(
                "invalid --level {other}; expected an integer in 1..=5"
            )));
        }
    };

    let base_max = if args.level == 1 {
        ValidationLevel::Level1
    } else {
        ValidationLevel::Level2
    };

    let base_opts = ValidationOptions::new()
        .with_max_level(base_max)
        .with_allow_empty_document(args.allow_empty)
        .with_check_enhanced_deps(!args.no_enhanced_deps)
        .with_require_sent_id(args.require_sent_id)
        .with_require_text_comment(args.require_text)
        .with_require_unix_newlines(args.require_unix_newlines);

    let metadata = match &args.metadata_dir {
        Some(dir) => UdLanguageMetadata::from_dir(dir, &args.lang)?,
        None => UdLanguageMetadata::empty_for_lang(&args.lang),
    };

    let ext_opts = UdExtendedValidationOptions::new()
        .with_max_level(ext_level)
        .with_base_options(base_opts)
        .with_strict_metadata(!args.non_strict_metadata);

    let raw = read_input_text(Some(&args.input), ctx)?;
    let report = validate_conllu_extended_str(&raw, &metadata, &ext_opts)?;

    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &report, ctx)?;
        }
    }

    if report.is_valid() {
        Ok(CliExitCode::Success)
    } else {
        Ok(CliExitCode::ValidationFailed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::run_cli_with_context;
    use crate::cli::tests::make_test_context;

    const VALID_CONLLU: &str = "# sent_id = 1\n# text = Hello.\n1\tHello\thello\tINTJ\tUH\t_\t0\troot\t_\t_\n2\t.\t.\tPUNCT\t.\t_\t1\tpunct\t_\t_\n\n";
    const INVALID_CONLLU: &str =
        "# text = Bad.\n1\tBad\tbad\tINVALID_UPOS\t_\t_\t0\troot\t_\t_\n\n";

    #[test]
    fn validate_valid_returns_zero_and_invalid_returns_three() {
        let (mut ctx, out, err) = make_test_context(VALID_CONLLU);
        let code = run_cli_with_context(["stanza-resf", "validate", "-", "--level", "3"], &mut ctx);
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(!out.as_string().is_empty());

        let (mut ctx2, out2, err2) = make_test_context(INVALID_CONLLU);
        let code2 = run_cli_with_context(
            [
                "stanza-resf",
                "validate",
                "-",
                "--level",
                "2",
                "--format",
                "json",
            ],
            &mut ctx2,
        );
        assert_eq!(
            code2,
            CliExitCode::ValidationFailed,
            "stderr={}",
            err2.as_string()
        );
        let json: serde_json::Value = serde_json::from_str(&out2.as_string()).unwrap();
        assert!(!json["issues"].as_array().unwrap().is_empty());
    }

    #[test]
    fn validate_level4_missing_metadata_returns_runtime_error_and_level6_returns_usage_error() {
        let (mut ctx, _out, err) = make_test_context(VALID_CONLLU);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "validate",
                "-",
                "--level",
                "4",
                "--error-format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::RuntimeError);
        let json: serde_json::Value = serde_json::from_str(&err.as_string()).unwrap();
        assert_eq!(json["code"], "E512");

        let (mut ctx2, _out2, _err2) = make_test_context(VALID_CONLLU);
        let code2 =
            run_cli_with_context(["stanza-resf", "validate", "-", "--level", "6"], &mut ctx2);
        assert_eq!(code2, CliExitCode::UsageError);
    }
}
