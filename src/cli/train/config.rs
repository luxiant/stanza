//! Partial configuration deep-merge, default template emission, and pure `TrainingPaths`
//! resolution for `stanza-resf train` (`DQ-247`, `STOP-0` branches `2-A` & `4-A`).

// DD:DQ-247 — Supports partial TOML/JSON config deep-merge with strict unknown-key rejection and pure env TrainingPaths.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::StanzaError;
use crate::training::paths::{
    ENV_BIO_UD_DIR, ENV_CHARLM_DATA_DIR, ENV_CONSTITUENCY_BASE, ENV_CONSTITUENCY_DATA_DIR,
    ENV_COREF_BASE, ENV_COREF_DATA_DIR, ENV_DATA_ROOT, ENV_DEPPARSE_DATA_DIR, ENV_DICTIONARY_DIR,
    ENV_ETE_DATA_DIR, ENV_HANDPARSED_DIR, ENV_LEMMA_CLASSIFIER_DATA_DIR, ENV_LEMMA_DATA_DIR,
    ENV_MWT_DATA_DIR, ENV_NER_DATA_DIR, ENV_NERBASE, ENV_POS_DATA_DIR, ENV_SENTIMENT_BASE,
    ENV_SENTIMENT_DATA_DIR, ENV_STANZA_EXTERN_DIR, ENV_TOKENIZE_DATA_DIR, ENV_UDBASE,
    ENV_UDBASE_GIT, ENV_WORDVEC_DIR, TrainingPaths,
};

use crate::cli::CliContext;
use crate::cli::args::ConfigFormatArg;
use crate::cli::error::{CliError, CliExitCode, CliResult};
use crate::cli::io::{write_json_output, write_output_text};

/// Emits the default configuration template in TOML or JSON format (`--print-default-config`).
pub(crate) fn print_default_config<T: Serialize>(
    config: &T,
    format: ConfigFormatArg,
    output: Option<&Path>,
    ctx: &mut CliContext,
) -> CliResult<CliExitCode> {
    match format {
        ConfigFormatArg::Toml => {
            let mut rendered = toml::to_string_pretty(config).map_err(|err| {
                CliError::Runtime(StanzaError::serialization("toml", err.to_string()))
            })?;
            if !rendered.ends_with('\n') {
                rendered.push('\n');
            }
            write_output_text(output, &rendered, ctx)?;
        }
        ConfigFormatArg::Json => {
            write_json_output(output, config, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

/// Loads an optional partial TOML or JSON config file and deep-merges it into `default_cfg`,
/// rejecting unknown keys with [`CliError::Usage`] (exit code `2`, `STOP-0` branch `2-A`).
pub(crate) fn merge_partial_config<T>(default_cfg: T, config_path: Option<&Path>) -> CliResult<T>
where
    T: Serialize + DeserializeOwned,
{
    let Some(path) = config_path else {
        return Ok(default_cfg);
    };

    let raw = fs::read_to_string(path).map_err(|err| {
        CliError::Runtime(StanzaError::io(
            "read training config file",
            Some(path.to_path_buf()),
            err,
        ))
    })?;

    let is_toml = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"));

    let overlay: Value = if is_toml {
        let toml_val: toml::Value = toml::from_str(&raw)
            .map_err(|err| CliError::usage(format!("invalid TOML config file: {err}")))?;
        serde_json::to_value(toml_val)
            .map_err(|err| CliError::usage(format!("failed to convert TOML config: {err}")))?
    } else {
        serde_json::from_str(&raw)
            .map_err(|err| CliError::usage(format!("invalid JSON config file: {err}")))?
    };

    let mut base = serde_json::to_value(&default_cfg)
        .map_err(|err| CliError::Runtime(StanzaError::serialization("json", err.to_string())))?;

    deep_merge_strict(&mut base, overlay, "")?;

    serde_json::from_value(base)
        .map_err(|err| CliError::usage(format!("invalid training configuration value: {err}")))
}

fn deep_merge_strict(base: &mut Value, overlay: Value, path_prefix: &str) -> CliResult<()> {
    match (base, overlay) {
        (Value::Object(base_map), Value::Object(overlay_map)) => {
            // If this is a tagged enum object (`strategy`, `interval`, `kind`, `type`) and the
            // user changed the variant tag, replace the entire object cleanly so old variant
            // fields do not collide with the new variant.
            for tag_key in ["strategy", "interval", "kind", "type"] {
                if let (Some(base_tag), Some(over_tag)) =
                    (base_map.get(tag_key), overlay_map.get(tag_key))
                    && base_tag != over_tag
                {
                    *base_map = overlay_map;
                    return Ok(());
                }
            }

            for (key, over_val) in overlay_map {
                let full_key = if path_prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{path_prefix}.{key}")
                };
                let Some(base_slot) = base_map.get_mut(&key) else {
                    return Err(CliError::usage(format!(
                        "unknown configuration key '{full_key}'"
                    )));
                };
                if base_slot.is_null() {
                    // Optional nested field (`Option<T>`) defaulted to `None`; accept user value
                    // and let final typed deserialization validate its schema.
                    *base_slot = over_val;
                } else {
                    deep_merge_strict(base_slot, over_val, &full_key)?;
                }
            }
            Ok(())
        }
        (base_slot, over_val) => {
            *base_slot = over_val;
            Ok(())
        }
    }
}

/// Resolves [`TrainingPaths`] from `--paths-config <toml|json>` or purely via [`CliContext`]'s
/// environment variable closure (`STOP-0` branch `4-A`, zero global env mutation).
pub(crate) fn resolve_training_paths(
    paths_config: Option<&Path>,
    ctx: &CliContext,
) -> CliResult<TrainingPaths> {
    if let Some(path) = paths_config {
        let is_toml = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"));
        let loaded = if is_toml {
            TrainingPaths::from_toml_file(path)?
        } else {
            TrainingPaths::from_json_file(path)?
        };
        return Ok(loaded);
    }

    let read_non_empty_env = |key: &str| -> crate::Result<Option<PathBuf>> {
        match ctx.env_var(key) {
            None => Ok(None),
            Some(val) => {
                if val.trim().is_empty() {
                    Err(StanzaError::environment(
                        key,
                        "environment variable is set but empty or whitespace",
                    ))
                } else {
                    Ok(Some(PathBuf::from(val)))
                }
            }
        }
    };

    let mut paths = match read_non_empty_env(ENV_DATA_ROOT)? {
        Some(root) => TrainingPaths::from_data_root(root),
        None => TrainingPaths::defaults(),
    };

    if let Some(v) = read_non_empty_env(ENV_TOKENIZE_DATA_DIR)? {
        paths = paths.with_tokenize_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_MWT_DATA_DIR)? {
        paths = paths.with_mwt_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_LEMMA_DATA_DIR)? {
        paths = paths.with_lemma_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_POS_DATA_DIR)? {
        paths = paths.with_pos_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_DEPPARSE_DATA_DIR)? {
        paths = paths.with_depparse_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_ETE_DATA_DIR)? {
        paths = paths.with_ete_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_NER_DATA_DIR)? {
        paths = paths.with_ner_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_CHARLM_DATA_DIR)? {
        paths = paths.with_charlm_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_SENTIMENT_DATA_DIR)? {
        paths = paths.with_sentiment_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_CONSTITUENCY_DATA_DIR)? {
        paths = paths.with_constituency_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_COREF_DATA_DIR)? {
        paths = paths.with_coref_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_LEMMA_CLASSIFIER_DATA_DIR)? {
        paths = paths.with_lemma_classifier_data_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_WORDVEC_DIR)? {
        paths = paths.with_wordvec_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_UDBASE)? {
        paths = paths.with_udbase(v);
    }
    if let Some(v) = read_non_empty_env(ENV_UDBASE_GIT)? {
        paths = paths.with_udbase_git(v);
    }
    if let Some(v) = read_non_empty_env(ENV_NERBASE)? {
        paths = paths.with_nerbase(v);
    }
    if let Some(v) = read_non_empty_env(ENV_CONSTITUENCY_BASE)? {
        paths = paths.with_constituency_base(v);
    }
    if let Some(v) = read_non_empty_env(ENV_SENTIMENT_BASE)? {
        paths = paths.with_sentiment_base(v);
    }
    if let Some(v) = read_non_empty_env(ENV_COREF_BASE)? {
        paths = paths.with_coref_base(v);
    }
    if let Some(v) = read_non_empty_env(ENV_HANDPARSED_DIR)? {
        paths = paths.with_handparsed_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_BIO_UD_DIR)? {
        paths = paths.with_bio_ud_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_DICTIONARY_DIR)? {
        paths = paths.with_dictionary_dir(v);
    }
    if let Some(v) = read_non_empty_env(ENV_STANZA_EXTERN_DIR)? {
        paths = paths.with_stanza_extern_dir(v);
    }

    Ok(paths)
}
