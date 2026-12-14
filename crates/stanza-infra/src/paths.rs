//! Platform-aware Stanza resource directory resolution with a pure testable boundary.

// DD:DQ-14 — Separates pure environment-injected path resolution from OS process environment lookups.
// DD:F-1 — Mirrors Stanford Stanza v1.15.1 platformdirs cache directory layout and STANZA_RESOURCES_DIR precedence.

use std::path::{Path, PathBuf};

use crate::constants::RESOURCES_VERSION;
use crate::error::{Result, StanzaError};

/// Environment variable overriding the default Stanza resources directory.
pub const ENV_RESOURCES_DIR: &str = "STANZA_RESOURCES_DIR";

const STANZA_APP_NAME: &str = "stanza";
const RESOURCES_SUBDIR: &str = "resources";

#[cfg(windows)]
const STANZA_APP_AUTHOR: &str = "StanfordNLP";
#[cfg(windows)]
const WINDOWS_CACHE_SUBDIR: &str = "Cache";

/// Resolves the Stanza resources directory using an injected environment lookup and platform cache root.
///
/// Resolution precedence matches Stanford Stanza `v1.15.1`:
// DD:DQ-269 — Adds 4-part Rustdoc and offline doctests to resolve_resources_dir and default_resources_dir.
/// Resolves the local Stanza resources directory from an injected environment lookup and optional
/// fallback cache directory.
///
/// Resolution follows three rules:
/// 1. If `STANZA_RESOURCES_DIR` is set and contains non-whitespace characters, returns its trimmed path.
/// 2. If `STANZA_RESOURCES_DIR` is set but empty or whitespace-only, returns [`StanzaError::Environment`] (`E004`)
///    rather than silently falling back.
/// 3. If `STANZA_RESOURCES_DIR` is unset, derives the platform cache path from `default_cache_dir`:
///    - Non-Windows: `<default_cache_dir>/stanza/<RESOURCES_VERSION>/resources`
///    - Windows: `<default_cache_dir>/StanfordNLP/stanza/Cache/<RESOURCES_VERSION>/resources`
///
/// # Errors
///
/// Returns [`StanzaError::Environment`] (`E004`) if `STANZA_RESOURCES_DIR` is set to an empty or
/// whitespace-only string, or if `STANZA_RESOURCES_DIR` is unset and `default_cache_dir` is `None`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Accepts a pure lookup closure instead of reading global `os.environ` directly, enabling
/// deterministic offline resolution without mutating process environment variables.
///
/// # Examples
///
/// ```rust
/// use std::path::PathBuf;
/// use stanza_resf_infra::paths::{ENV_RESOURCES_DIR, resolve_resources_dir};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let resolved = resolve_resources_dir(
///     |var| (var == ENV_RESOURCES_DIR).then(|| "/tmp/stanza-cache".to_string()),
///     None,
/// )?;
/// assert_eq!(resolved, PathBuf::from("/tmp/stanza-cache"));
/// # Ok(())
/// # }
/// ```
pub fn resolve_resources_dir<F>(get_env: F, default_cache_dir: Option<&Path>) -> Result<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(raw_dir) = get_env(ENV_RESOURCES_DIR) {
        // DD:DQ-17 — Rejects empty or whitespace-only STANZA_RESOURCES_DIR with E004 instead of falling back.
        let trimmed = raw_dir.trim();
        if trimmed.is_empty() {
            return Err(StanzaError::environment(
                ENV_RESOURCES_DIR,
                "environment variable is set but empty or whitespace-only",
            ));
        }
        return Ok(PathBuf::from(trimmed));
    }

    let Some(cache_dir) = default_cache_dir else {
        return Err(StanzaError::environment(
            ENV_RESOURCES_DIR,
            "cannot determine platform cache directory and STANZA_RESOURCES_DIR is not set",
        ));
    };

    // DD:DQ-17 — Builds OS-specific platformdirs cache fallback path under default_cache_dir.
    Ok(build_default_cache_resources_path(cache_dir))
}

/// Resolves the default Stanza resources directory using the current process environment
/// and the OS user cache directory.
///
/// # Errors
///
/// Returns [`StanzaError::Environment`] (`E004`) if `STANZA_RESOURCES_DIR` is empty or
/// whitespace-only, or if the OS cache directory cannot be determined when the variable is unset.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Mirrors `stanza.resources.common.DEFAULT_MODEL_DIR` using OS-native cache paths while
/// returning a typed error instead of falling back to an invalid home path.
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf_infra::paths::default_resources_dir;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let dir = default_resources_dir()?;
/// assert!(dir.ends_with("resources"));
/// # Ok(())
/// # }
/// ```
pub fn default_resources_dir() -> Result<PathBuf> {
    let base_dirs = directories::BaseDirs::new();
    let cache_dir = base_dirs.as_ref().map(directories::BaseDirs::cache_dir);
    resolve_resources_dir(|var| std::env::var(var).ok(), cache_dir)
}

#[cfg(not(windows))]
fn build_default_cache_resources_path(cache_dir: &Path) -> PathBuf {
    cache_dir
        .join(STANZA_APP_NAME)
        .join(RESOURCES_VERSION)
        .join(RESOURCES_SUBDIR)
}

#[cfg(windows)]
fn build_default_cache_resources_path(cache_dir: &Path) -> PathBuf {
    cache_dir
        .join(STANZA_APP_AUTHOR)
        .join(STANZA_APP_NAME)
        .join(WINDOWS_CACHE_SUBDIR)
        .join(RESOURCES_VERSION)
        .join(RESOURCES_SUBDIR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_var_takes_precedence_over_cache_dir() {
        let resolved = resolve_resources_dir(
            |key| {
                if key == ENV_RESOURCES_DIR {
                    Some("  /custom/stanza-resf-models  ".to_string())
                } else {
                    None
                }
            },
            Some(Path::new("/ignored/cache")),
        )
        .unwrap();

        assert_eq!(resolved, PathBuf::from("/custom/stanza-resf-models"));
    }

    #[test]
    fn env_var_succeeds_even_without_cache_dir() {
        let resolved = resolve_resources_dir(
            |key| {
                if key == ENV_RESOURCES_DIR {
                    Some("/opt/stanza".to_string())
                } else {
                    None
                }
            },
            None,
        )
        .unwrap();

        assert_eq!(resolved, PathBuf::from("/opt/stanza"));
    }

    #[test]
    fn empty_or_whitespace_env_var_returns_environment_error() {
        for empty in ["", "   ", "\t\n "] {
            let err = resolve_resources_dir(
                |key| {
                    if key == ENV_RESOURCES_DIR {
                        Some(empty.to_string())
                    } else {
                        None
                    }
                },
                Some(Path::new("/home/user/.cache")),
            )
            .unwrap_err();

            assert_eq!(err.code(), "E004", "expected E004 for {empty:?}");
        }
    }

    #[test]
    fn falls_back_to_platform_cache_layout_when_env_unset() {
        let cache_root = Path::new("/var/cache/test-user");
        let resolved = resolve_resources_dir(|_| None, Some(cache_root)).unwrap();

        #[cfg(not(windows))]
        let expected = cache_root
            .join("stanza")
            .join(RESOURCES_VERSION)
            .join("resources");

        #[cfg(windows)]
        let expected = cache_root
            .join("StanfordNLP")
            .join("stanza")
            .join("Cache")
            .join(RESOURCES_VERSION)
            .join("resources");

        assert_eq!(resolved, expected);
    }

    #[test]
    fn missing_cache_dir_without_env_var_returns_environment_error() {
        let err = resolve_resources_dir(|_| None, None).unwrap_err();
        assert_eq!(err.code(), "E004");
    }
}
