//! Safe two-phase ZIP extraction with Zip Slip and Zip Bomb defenses.
//!
//! All `zip` crate concrete types and errors are isolated inside this module and mapped to
//! [`StanzaError::Archive`] (`E205`) or [`StanzaError::Io`] (`E001`).

// DD:DQ-4 — Enforces pure safe Rust without unsafe blocks.
// DD:DQ-61 — Isolates the zip crate (deflate-only) behind an internal adapter module.
// DD:DQ-68 — Uses same-filesystem unique temporary files with Drop cleanup guards for atomic writes.
// DD:DQ-69 — Enforces two-phase Zip Slip and Zip Bomb defenses with bounded actual-byte streaming.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::error::{Result, StanzaError};
use zip::ZipArchive;
use zip::result::ZipError;

use crate::checksum::STREAM_BUFFER_SIZE;

/// Default maximum number of entries permitted in a single ZIP archive (4,096).
pub const DEFAULT_MAX_ENTRIES: usize = 4_096;

/// Default maximum uncompressed size permitted for a single ZIP entry (2 GiB).
pub const DEFAULT_MAX_ENTRY_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Default maximum total uncompressed size permitted across an entire ZIP archive (8 GiB).
pub const DEFAULT_MAX_TOTAL_BYTES: u64 = 8 * 1024 * 1024 * 1024;

const UNIX_FILE_TYPE_MASK: u32 = 0o170_000;
const UNIX_FILE_TYPE_REGULAR: u32 = 0o100_000;
const UNIX_FILE_TYPE_DIR: u32 = 0o040_000;
const UNIX_FILE_TYPE_SYMLINK: u32 = 0o120_000;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Extraction safety limits and overwrite policy for [`extract_zip_safely`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExtractOptions {
    max_entries: usize,
    max_entry_bytes: u64,
    max_total_bytes: u64,
    overwrite: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtractOptions {
    /// Creates extraction options with default limits (`max_entries = 4,096`,
    /// `max_entry_bytes = 2 GiB`, `max_total_bytes = 8 GiB`, `overwrite = true`).
    pub const fn new() -> Self {
        Self {
            max_entries: DEFAULT_MAX_ENTRIES,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            overwrite: true,
        }
    }

    /// Sets the maximum number of entries allowed in the archive.
    pub const fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }

    /// Sets the maximum uncompressed byte size allowed for any single entry.
    pub const fn with_max_entry_bytes(mut self, max_entry_bytes: u64) -> Self {
        self.max_entry_bytes = max_entry_bytes;
        self
    }

    /// Sets the maximum total uncompressed byte size allowed across all entries.
    pub const fn with_max_total_bytes(mut self, max_total_bytes: u64) -> Self {
        self.max_total_bytes = max_total_bytes;
        self
    }

    /// Controls whether existing files in the destination directory may be overwritten.
    pub const fn with_overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }

    /// Returns the maximum entry count limit.
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Returns the per-entry uncompressed byte limit.
    pub const fn max_entry_bytes(&self) -> u64 {
        self.max_entry_bytes
    }

    /// Returns the archive-wide uncompressed byte limit.
    pub const fn max_total_bytes(&self) -> u64 {
        self.max_total_bytes
    }

    /// Returns whether existing files may be overwritten during extraction.
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }
}

/// Summary report returned by [`extract_zip_safely`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExtractReport {
    extracted_files: Vec<PathBuf>,
    total_bytes: u64,
}

impl ExtractReport {
    /// Returns the list of regular files extracted under the destination directory.
    pub fn extracted_files(&self) -> &[PathBuf] {
        &self.extracted_files
    }

    /// Returns the total number of uncompressed bytes extracted across all files.
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// Safely extracts a ZIP archive at `archive_path` into `dest_dir` using two-phase validation.
///
/// Phase 1 inspects every archive entry before any filesystem write:
/// - Rejects entry counts exceeding `options.max_entries()`.
/// - Rejects encrypted entries, NUL bytes, backslashes, leading slashes, Windows drive prefixes,
///   any `..` path segment, and any path rejected by `enclosed_name()`.
/// - Rejects symlinks and special Unix file types (FIFOs, sockets, device nodes).
/// - Rejects declared entry or cumulative sizes exceeding `options` limits.
/// - Rejects overwriting pre-existing files when `options.overwrite()` is `false` and rejects
///   existing symlinks along target paths.
///
/// Phase 2 streams each regular file through a bounded reader (`max_entry_bytes + 1`) into a
/// same-filesystem temporary file and atomically replaces the destination only after flushing
/// and verifying actual decompressed byte counts.
///
/// # Errors
///
/// - Returns [`StanzaError::Archive`] (`E205`) for malformed archives, Zip Slip violations,
///   symlinks/special files, overwrite conflicts, or entry/byte limit violations.
/// - Returns [`StanzaError::Io`] (`E001`) for underlying OS filesystem I/O failures.
pub fn extract_zip_safely(
    archive_path: impl AsRef<Path>,
    dest_dir: impl AsRef<Path>,
    options: &ExtractOptions,
) -> Result<ExtractReport> {
    let archive_path = archive_path.as_ref();
    let dest_dir = dest_dir.as_ref();

    let file = File::open(archive_path).map_err(|err| {
        StanzaError::io("open ZIP archive", Some(archive_path.to_path_buf()), err)
    })?;
    let mut archive = ZipArchive::new(file).map_err(|err| map_zip_error(err, archive_path))?;

    let entry_count = archive.len();
    if entry_count > options.max_entries {
        return Err(StanzaError::archive(format!(
            "ZIP archive '{}' contains {entry_count} entries, exceeding limit {}",
            archive_path.display(),
            options.max_entries
        )));
    }

    // Phase 1: Inspect every entry completely before creating or modifying any files on disk.
    let mut plan: Vec<ValidatedEntry> = Vec::with_capacity(entry_count);
    let mut declared_total: u64 = 0;

    for index in 0..entry_count {
        let entry = archive
            .by_index(index)
            .map_err(|err| map_zip_error(err, archive_path))?;

        if entry.encrypted() {
            return Err(StanzaError::archive(format!(
                "ZIP archive '{}' contains an unsupported encrypted entry at index {index}",
                archive_path.display()
            )));
        }

        let raw_bytes = entry.name_raw();
        if raw_bytes.contains(&0u8) {
            return Err(StanzaError::archive(format!(
                "ZIP archive '{}' entry at index {index} contains a NUL byte in its name",
                archive_path.display()
            )));
        }

        let raw_name = entry
            .name()
            .map_err(|err| map_zip_error(err, archive_path))?;
        let raw_name_owned = raw_name.into_owned();
        let rel_path = validate_entry_path(&raw_name_owned, entry.enclosed_name(), archive_path)?;

        let is_dir = entry.is_dir();
        validate_entry_file_type(
            entry.is_symlink(),
            entry.unix_mode(),
            is_dir,
            &raw_name_owned,
            archive_path,
        )?;

        let declared_size = entry.size();
        if !is_dir {
            if declared_size > options.max_entry_bytes {
                return Err(StanzaError::archive(format!(
                    "ZIP entry '{}' declares {declared_size} bytes, exceeding per-entry limit {}",
                    raw_name_owned, options.max_entry_bytes
                )));
            }
            declared_total = declared_total.checked_add(declared_size).ok_or_else(|| {
                StanzaError::archive(format!(
                    "ZIP archive '{}' declared total uncompressed size overflows u64",
                    archive_path.display()
                ))
            })?;
            if declared_total > options.max_total_bytes {
                return Err(StanzaError::archive(format!(
                    "ZIP archive '{}' declares {declared_total} total bytes, exceeding limit {}",
                    archive_path.display(),
                    options.max_total_bytes
                )));
            }
        }

        let target_path = dest_dir.join(&rel_path);
        ensure_no_symlink_components(dest_dir, &rel_path)?;
        if !is_dir && !options.overwrite && target_path.exists() {
            return Err(StanzaError::archive(format!(
                "refusing to overwrite existing file '{}' (overwrite disabled)",
                target_path.display()
            )));
        }

        plan.push(ValidatedEntry {
            index,
            raw_name: raw_name_owned,
            rel_path,
            target_path,
            is_dir,
        });
    }

    // Phase 2: Create destination root and extract entries with bounded actual-byte streaming.
    fs::create_dir_all(dest_dir).map_err(|err| {
        StanzaError::io(
            "create ZIP extraction destination directory",
            Some(dest_dir.to_path_buf()),
            err,
        )
    })?;
    ensure_path_not_symlink(dest_dir)?;

    let mut extracted_files: Vec<PathBuf> = Vec::new();
    let mut actual_total_bytes: u64 = 0;
    let mut copy_buf = vec![0u8; STREAM_BUFFER_SIZE];

    for item in plan {
        ensure_no_symlink_components(dest_dir, &item.rel_path)?;

        if item.is_dir {
            fs::create_dir_all(&item.target_path).map_err(|err| {
                StanzaError::io(
                    "create directory from ZIP entry",
                    Some(item.target_path.clone()),
                    err,
                )
            })?;
            continue;
        }

        let parent = item.target_path.parent().ok_or_else(|| {
            StanzaError::archive(format!(
                "ZIP extraction target '{}' has no parent directory",
                item.target_path.display()
            ))
        })?;
        fs::create_dir_all(parent).map_err(|err| {
            StanzaError::io(
                "create parent directory for ZIP entry",
                Some(parent.to_path_buf()),
                err,
            )
        })?;
        ensure_no_symlink_components(dest_dir, &item.rel_path)?;

        let mut entry = archive
            .by_index(item.index)
            .map_err(|err| map_zip_error(err, archive_path))?;

        let (mut temp_file, mut guard) = create_unique_temp_file(parent, "stanza_zip")?;
        let mut limited = (&mut entry).take(options.max_entry_bytes.saturating_add(1));
        let mut entry_bytes: u64 = 0;

        loop {
            let read = limited.read(&mut copy_buf).map_err(|err| {
                StanzaError::archive(format!(
                    "failed reading decompressed data for ZIP entry '{}': {err}",
                    item.raw_name
                ))
            })?;
            if read == 0 {
                break;
            }
            entry_bytes = entry_bytes.saturating_add(read as u64);
            if entry_bytes > options.max_entry_bytes {
                return Err(StanzaError::archive(format!(
                    "ZIP entry '{}' decompressed beyond per-entry limit {} bytes",
                    item.raw_name, options.max_entry_bytes
                )));
            }
            actual_total_bytes = actual_total_bytes.checked_add(read as u64).ok_or_else(|| {
                StanzaError::archive(format!(
                    "ZIP archive '{}' total extracted bytes overflowed u64",
                    archive_path.display()
                ))
            })?;
            if actual_total_bytes > options.max_total_bytes {
                return Err(StanzaError::archive(format!(
                    "ZIP archive '{}' decompressed beyond total limit {} bytes",
                    archive_path.display(),
                    options.max_total_bytes
                )));
            }

            temp_file.write_all(&copy_buf[..read]).map_err(|err| {
                StanzaError::io(
                    "write extracted ZIP entry to temporary file",
                    Some(guard.path().to_path_buf()),
                    err,
                )
            })?;
        }

        temp_file.flush().map_err(|err| {
            StanzaError::io(
                "flush extracted temporary file",
                Some(guard.path().to_path_buf()),
                err,
            )
        })?;
        temp_file.sync_data().map_err(|err| {
            StanzaError::io(
                "sync extracted temporary file",
                Some(guard.path().to_path_buf()),
                err,
            )
        })?;
        drop(temp_file);

        replace_file_atomically(guard.path(), &item.target_path)?;
        guard.commit();
        extracted_files.push(item.target_path);
    }

    Ok(ExtractReport {
        extracted_files,
        total_bytes: actual_total_bytes,
    })
}

struct ValidatedEntry {
    index: usize,
    raw_name: String,
    rel_path: PathBuf,
    target_path: PathBuf,
    is_dir: bool,
}

// DD:DQ-73 — Combines raw path inspection (.., backslash, drive prefix, NUL) with enclosed_name().
fn validate_entry_path(
    raw_name: &str,
    enclosed: Option<PathBuf>,
    archive_path: &Path,
) -> Result<PathBuf> {
    if raw_name.is_empty() {
        return Err(StanzaError::archive(format!(
            "ZIP archive '{}' contains an entry with an empty name",
            archive_path.display()
        )));
    }
    if raw_name.contains('\0') {
        return Err(StanzaError::archive(format!(
            "ZIP entry '{raw_name}' contains a NUL character"
        )));
    }
    if raw_name.contains('\\') {
        return Err(StanzaError::archive(format!(
            "ZIP entry '{raw_name}' contains a forbidden backslash separator"
        )));
    }
    if raw_name.starts_with('/') {
        return Err(StanzaError::archive(format!(
            "ZIP entry '{raw_name}' uses a forbidden absolute path"
        )));
    }
    let bytes = raw_name.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(StanzaError::archive(format!(
            "ZIP entry '{raw_name}' uses a forbidden drive prefix"
        )));
    }
    for segment in raw_name.split('/') {
        if segment == ".." {
            return Err(StanzaError::archive(format!(
                "ZIP entry '{raw_name}' contains a forbidden parent traversal segment '..'"
            )));
        }
    }

    let safe_path = enclosed.ok_or_else(|| {
        StanzaError::archive(format!(
            "ZIP entry '{raw_name}' failed enclosed path validation"
        ))
    })?;

    if safe_path.as_os_str().is_empty() {
        return Err(StanzaError::archive(format!(
            "ZIP entry '{raw_name}' resolved to an empty relative path"
        )));
    }

    for component in safe_path.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(StanzaError::archive(format!(
                    "ZIP entry '{raw_name}' contains a disallowed path component"
                )));
            }
        }
    }

    Ok(safe_path)
}

// DD:DQ-73 — Rejects symlinks and non-regular/non-directory special Unix file types during phase 1.
fn validate_entry_file_type(
    is_symlink: bool,
    unix_mode: Option<u32>,
    is_dir: bool,
    raw_name: &str,
    archive_path: &Path,
) -> Result<()> {
    if is_symlink {
        return Err(StanzaError::archive(format!(
            "ZIP archive '{}' contains a forbidden symbolic link entry '{raw_name}'",
            archive_path.display()
        )));
    }

    if let Some(mode) = unix_mode {
        let file_type = mode & UNIX_FILE_TYPE_MASK;
        if file_type != 0 {
            if file_type == UNIX_FILE_TYPE_SYMLINK {
                return Err(StanzaError::archive(format!(
                    "ZIP archive '{}' contains a forbidden symbolic link entry '{raw_name}'",
                    archive_path.display()
                )));
            }
            if is_dir && file_type != UNIX_FILE_TYPE_DIR {
                return Err(StanzaError::archive(format!(
                    "ZIP directory entry '{raw_name}' has unexpected Unix file type mode {mode:#o}"
                )));
            }
            if !is_dir && file_type != UNIX_FILE_TYPE_REGULAR {
                return Err(StanzaError::archive(format!(
                    "ZIP entry '{raw_name}' has forbidden special Unix file type mode {mode:#o}"
                )));
            }
        }
    }

    Ok(())
}

fn ensure_path_not_symlink(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(StanzaError::archive(format!(
                    "extraction path '{}' traverses a symbolic link",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(StanzaError::io(
            "inspect extraction path metadata",
            Some(path.to_path_buf()),
            err,
        )),
    }
}

fn ensure_no_symlink_components(dest_dir: &Path, rel_path: &Path) -> Result<()> {
    ensure_path_not_symlink(dest_dir)?;
    let mut current = dest_dir.to_path_buf();
    for component in rel_path.components() {
        if let Component::Normal(part) = component {
            current.push(part);
            ensure_path_not_symlink(&current)?;
        }
    }
    Ok(())
}

fn map_zip_error(err: ZipError, archive_path: &Path) -> StanzaError {
    match err {
        ZipError::Io(io_err) => {
            StanzaError::io("read ZIP archive", Some(archive_path.to_path_buf()), io_err)
        }
        other => StanzaError::archive(format!(
            "invalid or unsupported ZIP archive '{}': {other}",
            archive_path.display()
        )),
    }
}

/// Drop guard that deletes a temporary file unless [`Self::commit`] is called.
pub(crate) struct TempFileGuard {
    path: PathBuf,
    committed: bool,
}

impl TempFileGuard {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if !self.committed
            && self.path.exists()
            && let Err(err) = fs::remove_file(&self.path)
        {
            stanza_resf_infra::diag::warn_with_code(
                "E001",
                &format!(
                    "failed to remove temporary file '{}': {err}",
                    self.path.display()
                ),
            );
        }
    }
}

/// Creates a unique temporary file in `parent_dir` using the process ID and an atomic counter.
pub(crate) fn create_unique_temp_file(
    parent_dir: &Path,
    prefix: &str,
) -> Result<(File, TempFileGuard)> {
    fs::create_dir_all(parent_dir).map_err(|err| {
        StanzaError::io(
            "create parent directory for temporary file",
            Some(parent_dir.to_path_buf()),
            err,
        )
    })?;

    let pid = std::process::id();
    for _ in 0..1024 {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent_dir.join(format!(".{prefix}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                return Ok((
                    file,
                    TempFileGuard {
                        path: candidate,
                        committed: false,
                    },
                ));
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(StanzaError::io(
                    "create temporary file",
                    Some(candidate),
                    err,
                ));
            }
        }
    }

    Err(StanzaError::io(
        "allocate unique temporary file name",
        Some(parent_dir.to_path_buf()),
        io::Error::new(
            io::ErrorKind::AlreadyExists,
            "exhausted unique temporary filename attempts",
        ),
    ))
}

/// Atomically moves `temp_path` onto `target_path` on the same filesystem.
pub(crate) fn replace_file_atomically(temp_path: &Path, target_path: &Path) -> Result<()> {
    match fs::rename(temp_path, target_path) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(err) if target_path.exists() => {
            fs::remove_file(target_path).map_err(|rm_err| {
                StanzaError::io(
                    "remove existing target file before atomic replacement",
                    Some(target_path.to_path_buf()),
                    rm_err,
                )
            })?;
            fs::rename(temp_path, target_path).map_err(|rename_err| {
                StanzaError::io(
                    &format!("replace target file after initial rename error ({err})"),
                    Some(target_path.to_path_buf()),
                    rename_err,
                )
            })
        }
        Err(err) => Err(StanzaError::io(
            "atomically replace target file",
            Some(target_path.to_path_buf()),
            err,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::CompressionMethod;
    use zip::write::SimpleFileOptions;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_test_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_archive_test_{}_{}_{}",
            std::process::id(),
            seq,
            label
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_zip_entries(
        zip_path: &Path,
        entries: &[(&str, &[u8], Option<u32>, CompressionMethod)],
    ) {
        let file = File::create(zip_path).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        for &(name, data, mode, method) in entries {
            let mut opts = SimpleFileOptions::default().compression_method(method);
            if let Some(m) = mode {
                opts = opts.unix_permissions(m);
            }
            writer.start_file(name, opts).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap();
    }

    #[test]
    fn archive_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ExtractOptions>();
        assert_send_sync::<ExtractReport>();
    }

    #[test]
    fn extract_zip_safely_extracts_valid_deflated_entries() {
        let root = unique_test_dir("valid");
        let zip_path = root.join("default.zip");
        let dest = root.join("out");

        write_zip_entries(
            &zip_path,
            &[
                (
                    "tokenize/ewt.pt",
                    b"tok-weights",
                    Some(0o100_644),
                    CompressionMethod::Deflated,
                ),
                (
                    "pos/ewt.pt",
                    b"pos-weights-data",
                    Some(0o100_644),
                    CompressionMethod::Stored,
                ),
            ],
        );

        let report = extract_zip_safely(&zip_path, &dest, &ExtractOptions::new()).unwrap();
        assert_eq!(report.extracted_files().len(), 2);
        assert_eq!(
            report.total_bytes(),
            (b"tok-weights".len() + b"pos-weights-data".len()) as u64
        );
        assert_eq!(
            fs::read(dest.join("tokenize/ewt.pt")).unwrap(),
            b"tok-weights"
        );
        assert_eq!(
            fs::read(dest.join("pos/ewt.pt")).unwrap(),
            b"pos-weights-data"
        );

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn extract_zip_safely_blocks_zip_slip_and_bad_paths_before_any_write() {
        let bad_names = [
            "../evil.pt",
            "tokenize/../../evil.pt",
            "tokenize/../sneaky.pt",
            "/etc/passwd",
            "C:/windows/evil.pt",
            "tokenize\\evil.pt",
        ];

        for (idx, bad_name) in bad_names.iter().enumerate() {
            let root = unique_test_dir(&format!("slip_{idx}"));
            let zip_path = root.join("malicious.zip");
            let dest = root.join("out");

            write_zip_entries(
                &zip_path,
                &[
                    (
                        "good/ok.pt",
                        b"safe",
                        Some(0o100_644),
                        CompressionMethod::Stored,
                    ),
                    (
                        bad_name,
                        b"evil",
                        Some(0o100_644),
                        CompressionMethod::Stored,
                    ),
                ],
            );

            let err = extract_zip_safely(&zip_path, &dest, &ExtractOptions::new()).unwrap_err();
            assert_eq!(err.code(), "E205", "bad_name={bad_name}");
            // Phase 1 must reject before creating or writing any file in dest.
            assert!(!dest.join("good/ok.pt").exists(), "bad_name={bad_name}");
            fs::remove_dir_all(&root).unwrap();
        }
    }

    #[test]
    fn extract_zip_safely_blocks_symlinks_and_special_unix_file_types() {
        let root = unique_test_dir("symlink_and_fifo");
        let dest = root.join("out");

        let sym_zip = root.join("sym.zip");
        {
            let file = File::create(&sym_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            writer
                .add_symlink("link.pt", "/etc/passwd", SimpleFileOptions::default())
                .unwrap();
            writer.finish().unwrap();
        }
        let err = extract_zip_safely(&sym_zip, &dest, &ExtractOptions::new()).unwrap_err();
        assert_eq!(err.code(), "E205");

        // Build a valid ZIP then patch the central directory external attributes to a Unix FIFO
        // (0o010_644) because ZipWriter normalizes start_file() permissions to regular files.
        let fifo_zip = root.join("fifo.zip");
        write_zip_entries(
            &fifo_zip,
            &[("pipe.pt", b"", Some(0o100_644), CompressionMethod::Stored)],
        );
        let mut raw_zip = fs::read(&fifo_zip).unwrap();
        let cd_pos = raw_zip
            .windows(4)
            .position(|w| w == [0x50, 0x4b, 0x01, 0x02])
            .expect("central directory signature");
        let fifo_ext_attr = (0o010_644u32 << 16).to_le_bytes();
        raw_zip[cd_pos + 38..cd_pos + 42].copy_from_slice(&fifo_ext_attr);
        fs::write(&fifo_zip, &raw_zip).unwrap();

        let err = extract_zip_safely(&fifo_zip, &dest, &ExtractOptions::new()).unwrap_err();
        assert_eq!(err.code(), "E205");

        // Also validate other Unix special file types directly.
        for special_mode in [0o020_644u32, 0o060_644, 0o120_777, 0o140_755] {
            let err =
                validate_entry_file_type(false, Some(special_mode), false, "dev.pt", &fifo_zip)
                    .unwrap_err();
            assert_eq!(err.code(), "E205");
        }

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn extract_zip_safely_enforces_entry_count_and_byte_limits_and_corrupt_archive() {
        let root = unique_test_dir("limits");
        let dest = root.join("out");

        let zip_path = root.join("bomb.zip");
        let payload = vec![b'A'; 4096];
        write_zip_entries(
            &zip_path,
            &[
                (
                    "a.pt",
                    &payload,
                    Some(0o100_644),
                    CompressionMethod::Deflated,
                ),
                (
                    "b.pt",
                    &payload,
                    Some(0o100_644),
                    CompressionMethod::Deflated,
                ),
            ],
        );

        let err_entries =
            extract_zip_safely(&zip_path, &dest, &ExtractOptions::new().with_max_entries(1))
                .unwrap_err();
        assert_eq!(err_entries.code(), "E205");

        let err_entry_bytes = extract_zip_safely(
            &zip_path,
            &dest,
            &ExtractOptions::new().with_max_entry_bytes(1024),
        )
        .unwrap_err();
        assert_eq!(err_entry_bytes.code(), "E205");

        let err_total_bytes = extract_zip_safely(
            &zip_path,
            &dest,
            &ExtractOptions::new().with_max_total_bytes(5000),
        )
        .unwrap_err();
        assert_eq!(err_total_bytes.code(), "E205");

        let corrupt_path = root.join("corrupt.zip");
        fs::write(&corrupt_path, b"not a zip archive at all").unwrap();
        let err_corrupt =
            extract_zip_safely(&corrupt_path, &dest, &ExtractOptions::new()).unwrap_err();
        assert_eq!(err_corrupt.code(), "E205");

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn extract_zip_safely_respects_overwrite_false() {
        let root = unique_test_dir("overwrite");
        let zip_path = root.join("ok.zip");
        let dest = root.join("out");
        fs::create_dir_all(&dest).unwrap();
        fs::write(dest.join("a.pt"), b"original").unwrap();

        write_zip_entries(
            &zip_path,
            &[(
                "a.pt",
                b"replacement",
                Some(0o100_644),
                CompressionMethod::Stored,
            )],
        );

        let err = extract_zip_safely(
            &zip_path,
            &dest,
            &ExtractOptions::new().with_overwrite(false),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E205");
        assert_eq!(fs::read(dest.join("a.pt")).unwrap(), b"original");

        extract_zip_safely(&zip_path, &dest, &ExtractOptions::new()).unwrap();
        assert_eq!(fs::read(dest.join("a.pt")).unwrap(), b"replacement");

        fs::remove_dir_all(&root).unwrap();
    }
}
