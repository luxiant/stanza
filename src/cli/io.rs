//! Pure stdin/stdout/file I/O helpers with atomic file replacement (`DQ-242`, `DQ-249`).

// DD:DQ-242 — Keeps data output on stdout or atomic files separated from stderr diagnostics.
// DD:DQ-249 — Routes stdin and stdout through injectable CliContext streams for offline tests.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

use crate::{Result, StanzaError};

use super::CliContext;

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when `path` denotes standard I/O (`None` or `"-"`).
pub(crate) fn is_stdio_path(path: Option<&Path>) -> bool {
    match path {
        None => true,
        Some(p) => p == Path::new("-"),
    }
}

/// Reads UTF-8 input from `path`, or from [`CliContext`]'s `stdin` when `path` is `None` or `"-"`.
pub(crate) fn read_input_text(path: Option<&Path>, ctx: &mut CliContext) -> Result<String> {
    if is_stdio_path(path) {
        let mut buf = String::new();
        ctx.stdin_mut()
            .read_to_string(&mut buf)
            .map_err(|err| StanzaError::io("read CLI stdin", None, err))?;
        return Ok(buf);
    }
    let Some(file_path) = path else {
        return Ok(String::new());
    };
    fs::read_to_string(file_path)
        .map_err(|err| StanzaError::io("read input file", Some(file_path.to_path_buf()), err))
}

/// Writes UTF-8 output to [`CliContext`]'s `stdout` (when `output` is `None` or `"-"`)
/// or atomically replaces the target file on disk.
pub(crate) fn write_output_text(
    output: Option<&Path>,
    content: &str,
    ctx: &mut CliContext,
) -> Result<()> {
    if is_stdio_path(output) {
        ctx.stdout_mut()
            .write_all(content.as_bytes())
            .map_err(|err| StanzaError::io("write CLI stdout", None, err))?;
        ctx.stdout_mut()
            .flush()
            .map_err(|err| StanzaError::io("flush CLI stdout", None, err))?;
        return Ok(());
    }
    let Some(file_path) = output else {
        return Ok(());
    };
    write_text_atomic(file_path, content)
}

/// Serializes `value` as deterministic pretty JSON (with trailing newline) and writes it
/// to `stdout` or atomically to `output`.
pub(crate) fn write_json_output<T: Serialize>(
    output: Option<&Path>,
    value: &T,
    ctx: &mut CliContext,
) -> Result<()> {
    let mut rendered = crate::serde::to_json_string_pretty(value)?;
    rendered.push('\n');
    write_output_text(output, &rendered, ctx)
}

/// Writes `content` to a sibling temporary file and atomically renames it onto `target`.
pub(crate) fn write_text_atomic(target: &Path, content: &str) -> Result<()> {
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            StanzaError::io("create output directory", Some(parent.to_path_buf()), err)
        })?;
    }

    let tmp_path = staging_path_for(target);
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        if fs::remove_file(&tmp_path).is_err() {
            // Best-effort cleanup of partially created staging file.
        }
        return Err(StanzaError::io(
            "write temporary output file",
            Some(tmp_path),
            err,
        ));
    }

    // DD:DQ-264 — Provides Windows fallback file removal before atomic rename onto existing targets.
    let rename_res = match fs::rename(&tmp_path, target) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(err) if target.exists() => {
            fs::remove_file(target).map_err(|rm_err| {
                StanzaError::io(
                    "remove existing output file before atomic replacement",
                    Some(target.to_path_buf()),
                    rm_err,
                )
            })?;
            fs::rename(&tmp_path, target).map_err(|rename_err| {
                StanzaError::io(
                    &format!("atomically replace output file after initial rename error ({err})"),
                    Some(target.to_path_buf()),
                    rename_err,
                )
            })
        }
        Err(err) => Err(StanzaError::io(
            "atomically replace output file",
            Some(target.to_path_buf()),
            err,
        )),
    };

    if let Err(err) = rename_res {
        if fs::remove_file(&tmp_path).is_err() {
            // Best-effort cleanup when atomic rename fails.
        }
        return Err(err);
    }

    Ok(())
}

fn staging_path_for(target: &Path) -> PathBuf {
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let tmp_name = format!(".{file_name}.stanza-tmp-{}-{seq}", std::process::id());
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}
