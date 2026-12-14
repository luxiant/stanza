//! Non-executing batch PyTorch `.pt`/`.pth` -> canonical `safetensors` converter with
//! full tensor round-trip verification.
//!
//! Supports both modern PyTorch ZIP archives and legacy sequential containers
//! strictly through layer-5's non-executing whitelist loader, writes
//! output files/bundles atomically via staging paths, and optionally reloads every written
//! artifact via `stanza_resf_nn::load_checkpoint` to assert exact key, shape, dtype, and numerical parity.

// DD:DQ-235 — Implements batch .pt/.pth to safetensors conversion with atomic writes and round-trip parity verification.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, Tolerance, compare_tensor,
    detect_checkpoint_format, load_checkpoint, save_checkpoint,
};

/// Canonical `safetensors` output container format produced by [`convert_checkpoint_file`]
/// and [`batch_convert_directory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ConvertOutputFormat {
    /// Single `.safetensors` file with embedded `__metadata__`.
    SafetensorsFile,
    /// Canonical bundle directory (`model.safetensors`, `metadata.json`, optional `vocab.json`, default).
    #[default]
    SafetensorsBundle,
}

impl ConvertOutputFormat {
    /// Returns the corresponding layer-5 [`CheckpointFormat`].
    pub const fn to_checkpoint_format(self) -> CheckpointFormat {
        match self {
            Self::SafetensorsFile => CheckpointFormat::SafetensorsFile,
            Self::SafetensorsBundle => CheckpointFormat::SafetensorsBundle,
        }
    }

    /// Returns a short display label for summary tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SafetensorsFile => "safetensors_file",
            Self::SafetensorsBundle => "safetensors_bundle",
        }
    }
}

/// Configuration governing single-file and directory batch checkpoint conversion.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BatchConvertConfig {
    /// Target canonical `safetensors` container format (default [`ConvertOutputFormat::SafetensorsBundle`]).
    pub output_format: ConvertOutputFormat,
    /// When `true` (default), reloads every converted output via [`load_checkpoint`] and asserts
    /// exact tensor key, shape, dtype, and elementwise numerical match against the loaded source.
    pub verify_roundtrip: bool,
    /// When `true` (default), aborts [`batch_convert_directory`] immediately on the first failure;
    /// when `false`, records each failure in [`BatchConvertReport::failures`] and continues.
    pub fail_fast: bool,
    /// When `false` (default), skips existing output targets without overwriting them.
    pub overwrite: bool,
    /// When `true` (default), preserves relative subdirectory layout from `source_dir` under `output_dir`.
    pub preserve_layout: bool,
    /// Layer-5 [`CheckpointLoadOptions`] applied when reading source `.pt`/`.pth` checkpoints
    /// (resource caps, key mapper, target dtype, finiteness checks).
    pub load_options: CheckpointLoadOptions,
}

impl Default for BatchConvertConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchConvertConfig {
    /// Creates a [`BatchConvertConfig`] with strict safe defaults (`SafetensorsBundle`,
    /// `verify_roundtrip = true`, `fail_fast = true`, `overwrite = false`, `preserve_layout = true`).
    pub fn new() -> Self {
        Self {
            output_format: ConvertOutputFormat::SafetensorsBundle,
            verify_roundtrip: true,
            fail_fast: true,
            overwrite: false,
            preserve_layout: true,
            load_options: CheckpointLoadOptions::new(),
        }
    }

    /// Sets [`Self::output_format`].
    pub const fn with_output_format(mut self, format: ConvertOutputFormat) -> Self {
        self.output_format = format;
        self
    }

    /// Sets [`Self::verify_roundtrip`].
    pub const fn with_verify_roundtrip(mut self, verify: bool) -> Self {
        self.verify_roundtrip = verify;
        self
    }

    /// Sets [`Self::fail_fast`].
    pub const fn with_fail_fast(mut self, fail_fast: bool) -> Self {
        self.fail_fast = fail_fast;
        self
    }

    /// Sets [`Self::overwrite`].
    pub const fn with_overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }

    /// Sets [`Self::preserve_layout`].
    pub const fn with_preserve_layout(mut self, preserve_layout: bool) -> Self {
        self.preserve_layout = preserve_layout;
        self
    }

    /// Sets [`Self::load_options`].
    pub fn with_load_options(mut self, options: CheckpointLoadOptions) -> Self {
        self.load_options = options;
        self
    }
}

/// Per-artifact report emitted by [`convert_checkpoint_file`] and [`batch_convert_directory`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConvertedArtifactReport {
    /// Source checkpoint path.
    pub source_path: PathBuf,
    /// Destination canonical `safetensors` file or bundle directory path.
    pub output_path: PathBuf,
    /// Detected source [`CheckpointFormat`].
    pub source_format: CheckpointFormat,
    /// Written [`ConvertOutputFormat`].
    pub output_format: ConvertOutputFormat,
    /// Number of tensors contained in the checkpoint (`0` when skipped without reading).
    pub tensor_count: usize,
    /// Total byte size on disk of the converted file or bundle directory.
    pub total_bytes: u64,
    /// `true` when post-write reload verification ran and passed.
    pub verified_roundtrip: bool,
    /// `true` when conversion was skipped because `output_path` already existed and `overwrite == false`.
    pub skipped: bool,
}

/// Failure diagnostic recorded when `fail_fast == false` during [`batch_convert_directory`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConvertFailureRecord {
    /// Source checkpoint path that failed conversion or verification.
    pub source_path: PathBuf,
    /// Structured Stanza error code (e.g., `"E403"`, `"E001"`).
    pub error_code: String,
    /// Human-readable English failure diagnostic.
    pub message: String,
}

/// Aggregated summary report returned by [`batch_convert_directory`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BatchConvertReport {
    /// Successfully converted artifacts in deterministic relative-path order.
    pub converted: Vec<ConvertedArtifactReport>,
    /// Existing artifacts skipped because `overwrite == false`.
    pub skipped: Vec<ConvertedArtifactReport>,
    /// Failed artifacts recorded when `fail_fast == false`.
    pub failures: Vec<ConvertFailureRecord>,
}

impl BatchConvertReport {
    /// Returns the total number of discovered candidate checkpoints.
    pub fn total_discovered(&self) -> usize {
        self.converted.len() + self.skipped.len() + self.failures.len()
    }

    /// Formats a deterministic, pure-string summary table suitable for logs or CLI output.
    pub fn format_summary(&self) -> String {
        let total_tensors: usize = self.converted.iter().map(|c| c.tensor_count).sum();
        let total_bytes: u64 = self.converted.iter().map(|c| c.total_bytes).sum();
        let verified_count = self
            .converted
            .iter()
            .filter(|c| c.verified_roundtrip)
            .count();

        let mut out = String::new();
        out.push_str("=== Batch Checkpoint Conversion Summary ===\n");
        out.push_str(&format!(
            "discovered: {} | converted: {} (verified: {}) | skipped: {} | failures: {}\n",
            self.total_discovered(),
            self.converted.len(),
            verified_count,
            self.skipped.len(),
            self.failures.len()
        ));
        out.push_str(&format!(
            "converted_tensors: {total_tensors} | output_bytes: {total_bytes}\n"
        ));
        for item in &self.converted {
            out.push_str(&format!(
                "  [OK] {} -> {} ({}, tensors={}, bytes={}, verified={})\n",
                item.source_path.display(),
                item.output_path.display(),
                item.output_format.as_str(),
                item.tensor_count,
                item.total_bytes,
                item.verified_roundtrip
            ));
        }
        for item in &self.skipped {
            out.push_str(&format!(
                "  [SKIP] {} -> {} (already exists)\n",
                item.source_path.display(),
                item.output_path.display()
            ));
        }
        for fail in &self.failures {
            out.push_str(&format!(
                "  [FAIL] {} [{}]: {}\n",
                fail.source_path.display(),
                fail.error_code,
                fail.message
            ));
        }
        out
    }
}

fn recursive_byte_size(path: &Path) -> Result<u64> {
    let meta = std::fs::metadata(path)
        .map_err(|err| StanzaError::io("stat converted artifact", Some(path.to_path_buf()), err))?;
    if meta.is_file() {
        return Ok(meta.len());
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry_res in std::fs::read_dir(&dir)
            .map_err(|err| StanzaError::io("read converted bundle dir", Some(dir.clone()), err))?
        {
            let entry = entry_res.map_err(|err| {
                StanzaError::io("read converted bundle entry", Some(dir.clone()), err)
            })?;
            let p = entry.path();
            let m = entry
                .metadata()
                .map_err(|err| StanzaError::io("stat converted entry", Some(p.clone()), err))?;
            if m.is_dir() {
                stack.push(p);
            } else if m.is_file() {
                total = total.saturating_add(m.len());
            }
        }
    }
    Ok(total)
}

fn write_checkpoint_atomically(output: &Path, ckpt: &Checkpoint, overwrite: bool) -> Result<()> {
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|err| {
        StanzaError::io(
            "create converted output parent dir",
            Some(parent.to_path_buf()),
            err,
        )
    })?;
    let name = output
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("checkpoint");
    let staging = parent.join(format!(".{name}.convert_tmp_{}", std::process::id()));
    if staging.exists() {
        if staging.is_dir() {
            let _rm = std::fs::remove_dir_all(&staging);
        } else {
            let _rm = std::fs::remove_file(&staging);
        }
    }

    let write_res = save_checkpoint(&staging, ckpt);
    if let Err(err) = write_res {
        if staging.is_dir() {
            let _rm = std::fs::remove_dir_all(&staging);
        } else if staging.exists() {
            let _rm = std::fs::remove_file(&staging);
        }
        return Err(err);
    }

    if output.exists() {
        if !overwrite {
            if staging.is_dir() {
                let _rm = std::fs::remove_dir_all(&staging);
            } else {
                let _rm = std::fs::remove_file(&staging);
            }
            return Err(StanzaError::checkpoint(format!(
                "refusing to overwrite existing output '{}' when overwrite == false",
                output.display()
            )));
        }
        if output.is_dir() {
            std::fs::remove_dir_all(output).map_err(|err| {
                StanzaError::io(
                    "remove existing output bundle before replace",
                    Some(output.to_path_buf()),
                    err,
                )
            })?;
        } else {
            std::fs::remove_file(output).map_err(|err| {
                StanzaError::io(
                    "remove existing output file before replace",
                    Some(output.to_path_buf()),
                    err,
                )
            })?;
        }
    }

    // DD:DQ-264 — Provides Windows fallback target removal before atomic rename onto existing outputs.
    match std::fs::rename(&staging, output) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(err) if output.exists() => {
            if output.is_dir() {
                std::fs::remove_dir_all(output).map_err(|rm_err| {
                    StanzaError::io(
                        "remove existing output bundle before Windows rename fallback",
                        Some(output.to_path_buf()),
                        rm_err,
                    )
                })?;
            } else {
                std::fs::remove_file(output).map_err(|rm_err| {
                    StanzaError::io(
                        "remove existing output file before Windows rename fallback",
                        Some(output.to_path_buf()),
                        rm_err,
                    )
                })?;
            }
            std::fs::rename(&staging, output).map_err(|rename_err| {
                StanzaError::io(
                    &format!(
                        "commit converted checkpoint atomically after initial rename error ({err})"
                    ),
                    Some(output.to_path_buf()),
                    rename_err,
                )
            })
        }
        Err(err) => Err(StanzaError::io(
            "commit converted checkpoint atomically",
            Some(output.to_path_buf()),
            err,
        )),
    }
}

fn verify_roundtrip_parity(
    original: &Checkpoint,
    output_path: &Path,
    config: &BatchConvertConfig,
) -> Result<()> {
    let verify_opts = CheckpointLoadOptions::new()
        .with_device(config.load_options.device().clone())
        .with_check_finite(config.load_options.check_finite());
    let reloaded = load_checkpoint(output_path, &verify_opts)?;

    let orig_keys: BTreeSet<&String> = original.tensors.keys().collect();
    let reload_keys: BTreeSet<&String> = reloaded.tensors.keys().collect();
    if orig_keys != reload_keys {
        let missing: Vec<&String> = orig_keys.difference(&reload_keys).copied().collect();
        let unexpected: Vec<&String> = reload_keys.difference(&orig_keys).copied().collect();
        return Err(StanzaError::checkpoint(format!(
            "round-trip verification failed for '{}': missing keys {:?}, unexpected keys {:?}",
            output_path.display(),
            missing,
            unexpected
        )));
    }

    let exact_tol = Tolerance::new(0.0, 0.0)?;
    for (name, orig_tensor) in &original.tensors {
        let Some(reloaded_tensor) = reloaded.tensors.get(name) else {
            return Err(StanzaError::checkpoint(format!(
                "round-trip verification missing tensor '{name}'"
            )));
        };
        let diff = compare_tensor(name, reloaded_tensor, orig_tensor, exact_tol)?;
        if !diff.passed {
            return Err(StanzaError::checkpoint(format!(
                "round-trip verification mismatch for tensor '{name}' in '{}': shape={:?}, dtype={:?}, max_abs_diff={}, mismatches={}",
                output_path.display(),
                diff.shape_mismatch,
                diff.dtype_mismatch,
                diff.max_abs_diff,
                diff.num_mismatches
            )));
        }
    }
    Ok(())
}

/// Converts a single checkpoint file (`PytorchZip`, `PyTorchLegacy`, or `safetensors`) into a
/// canonical `safetensors` file or bundle directory.
///
/// Rejects raw Pickle streams, legacy TAR archives, and non-whitelisted Pickle globals with
/// [`StanzaError::Checkpoint`] (`E403`) without executing arbitrary Python code.
pub fn convert_checkpoint_file(
    source: impl AsRef<Path>,
    output: impl AsRef<Path>,
    config: &BatchConvertConfig,
) -> Result<ConvertedArtifactReport> {
    // DD:DQ-235 — Safely converts one checkpoint to canonical safetensors with optional round-trip check.
    let src = source.as_ref();
    let dst = output.as_ref();
    let source_format = detect_checkpoint_format(src)?;

    if dst.exists() && !config.overwrite {
        let total_bytes = recursive_byte_size(dst)?;
        return Ok(ConvertedArtifactReport {
            source_path: src.to_path_buf(),
            output_path: dst.to_path_buf(),
            source_format,
            output_format: config.output_format,
            tensor_count: 0,
            total_bytes,
            verified_roundtrip: false,
            skipped: true,
        });
    }

    let mut loaded = load_checkpoint(src, &config.load_options)?;
    loaded.format = config.output_format.to_checkpoint_format();
    let tensor_count = loaded.tensors.len();

    write_checkpoint_atomically(dst, &loaded, config.overwrite)?;
    if config.verify_roundtrip {
        verify_roundtrip_parity(&loaded, dst, config)?;
    }

    let total_bytes = recursive_byte_size(dst)?;
    Ok(ConvertedArtifactReport {
        source_path: src.to_path_buf(),
        output_path: dst.to_path_buf(),
        source_format,
        output_format: config.output_format,
        tensor_count,
        total_bytes,
        verified_roundtrip: config.verify_roundtrip,
        skipped: false,
    })
}

fn collect_pt_files_sorted(root: &Path) -> Result<Vec<PathBuf>> {
    if !root.is_dir() {
        return Err(StanzaError::dataset(format!(
            "batch conversion source '{}' does not exist or is not a directory",
            root.display()
        )));
    }
    let mut found: Vec<PathBuf> = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry_res in std::fs::read_dir(&dir).map_err(|err| {
            StanzaError::io("scan source checkpoint directory", Some(dir.clone()), err)
        })? {
            let entry = entry_res.map_err(|err| {
                StanzaError::io("read directory entry during scan", Some(dir.clone()), err)
            })?;
            let path = entry.path();
            let meta = entry
                .metadata()
                .map_err(|err| StanzaError::io("stat directory entry", Some(path.clone()), err))?;
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file()
                && let Some(ext) = path.extension().and_then(|e| e.to_str())
                && (ext.eq_ignore_ascii_case("pt") || ext.eq_ignore_ascii_case("pth"))
            {
                let rel = path.strip_prefix(root).map_err(|err| {
                    StanzaError::dataset(format!(
                        "failed to compute relative path for '{}': {err}",
                        path.display()
                    ))
                })?;
                found.push(rel.to_path_buf());
            }
        }
    }
    found.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    Ok(found)
}

// DD:DQ-269 — Adds 4-part Rustdoc and no_run example to batch_convert_directory.
/// Recursively discovers all `.pt` and `.pth` checkpoints under `source_dir` in deterministic
/// lexicographical order and converts them into canonical `safetensors` artifacts under `output_dir`.
///
/// # Errors
///
/// Returns [`StanzaError::Checkpoint`] (`E403`) on disallowed Pickle opcodes or round-trip
/// parity mismatches, [`StanzaError::Dataset`] (`E511`) on invalid file stems, or
/// [`StanzaError::Io`] (`E001`) on filesystem failures (unless `config.fail_fast == false`,
/// in which case per-file failures are recorded in [`BatchConvertReport::failures`]).
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Reads both ZIP and legacy sequential `.pt` archives without executing Python Pickle bytecode
/// and verifies bit-exact tensor round-trip parity after writing `safetensors`.
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf_training::{BatchConvertConfig, batch_convert_directory};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let cfg = BatchConvertConfig::new();
/// let report = batch_convert_directory("models_pt", "models_safetensors", &cfg)?;
/// assert!(report.failures.is_empty());
/// # Ok(())
/// # }
/// ```
pub fn batch_convert_directory(
    source_dir: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    config: &BatchConvertConfig,
) -> Result<BatchConvertReport> {
    // DD:DQ-235 — Recursively converts .pt/.pth checkpoints in deterministic order with fail_fast control.
    let src_root = source_dir.as_ref();
    let dst_root = output_dir.as_ref();
    let rel_paths = collect_pt_files_sorted(src_root)?;

    let mut report = BatchConvertReport::default();
    let mut seen_outputs: BTreeSet<PathBuf> = BTreeSet::new();

    for rel in rel_paths {
        let src_path = src_root.join(&rel);
        let stem = rel.file_stem().and_then(|s| s.to_str()).ok_or_else(|| {
            StanzaError::dataset(format!(
                "checkpoint '{}' has non-UTF-8 or empty file stem",
                src_path.display()
            ))
        })?;
        let leaf_name = match config.output_format {
            ConvertOutputFormat::SafetensorsFile => format!("{stem}.safetensors"),
            ConvertOutputFormat::SafetensorsBundle => stem.to_string(),
        };
        let dst_path = if config.preserve_layout {
            match rel.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => {
                    dst_root.join(parent).join(&leaf_name)
                }
                _ => dst_root.join(&leaf_name),
            }
        } else {
            dst_root.join(&leaf_name)
        };

        if !seen_outputs.insert(dst_path.clone()) {
            let err = StanzaError::dataset(format!(
                "flat batch conversion output path collision at '{}' from '{}'",
                dst_path.display(),
                src_path.display()
            ));
            if config.fail_fast {
                return Err(err);
            }
            report.failures.push(ConvertFailureRecord {
                source_path: src_path,
                error_code: err.code().to_string(),
                message: err.to_string(),
            });
            continue;
        }

        match convert_checkpoint_file(&src_path, &dst_path, config) {
            Ok(item) => {
                if item.skipped {
                    report.skipped.push(item);
                } else {
                    report.converted.push(item);
                }
            }
            Err(err) => {
                if config.fail_fast {
                    return Err(err);
                }
                report.failures.push(ConvertFailureRecord {
                    source_path: src_path,
                    error_code: err.code().to_string(),
                    message: err.to_string(),
                });
            }
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_nn::{CheckpointValue, ComputeDevice, DType, Tensor};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CONVERT_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = CONVERT_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_release_convert_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
        let bytes = s.as_bytes();
        if bytes.len() <= 255 {
            buf.push(0x8c);
            buf.push(bytes.len() as u8);
        } else {
            buf.push(b'X');
            buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        }
        buf.extend_from_slice(bytes);
    }

    fn push_int(buf: &mut Vec<u8>, v: i64) {
        if (0..=255).contains(&v) {
            buf.push(b'K');
            buf.push(v as u8);
        } else {
            buf.push(b'J');
            buf.extend_from_slice(&(v as i32).to_le_bytes());
        }
    }

    fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
        buf.push(b'c');
        buf.extend_from_slice(module.as_bytes());
        buf.push(b'\n');
        buf.extend_from_slice(name.as_bytes());
        buf.push(b'\n');
    }

    fn build_simple_pt_pickle(
        tensors: &BTreeMap<String, Tensor>,
    ) -> (Vec<u8>, Vec<(String, Vec<f32>)>) {
        let mut pkl = Vec::new();
        let mut storages = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
        push_binunicode(&mut pkl, "model");
        pkl.extend_from_slice(b"}(");
        for (idx, (name, tensor)) in tensors.iter().enumerate() {
            push_binunicode(&mut pkl, name);
            let vals = tensor
                .to_device(&ComputeDevice::cpu())
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let dims = tensor.dims().to_vec();
            let mut strides = vec![1usize; dims.len()];
            for i in (0..dims.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * dims[i + 1];
            }
            let key = idx.to_string();
            push_global(&mut pkl, "torch._utils", "_rebuild_tensor_v2");
            pkl.push(b'(');
            pkl.push(b'(');
            push_binunicode(&mut pkl, "storage");
            push_global(&mut pkl, "torch", "FloatStorage");
            push_binunicode(&mut pkl, &key);
            push_binunicode(&mut pkl, "cpu");
            push_int(&mut pkl, vals.len() as i64);
            pkl.push(b't');
            pkl.push(b'Q');
            push_int(&mut pkl, 0);
            pkl.push(b'(');
            for &d in &dims {
                push_int(&mut pkl, d as i64);
            }
            pkl.push(b't');
            pkl.push(b'(');
            for &st in &strides {
                push_int(&mut pkl, st as i64);
            }
            pkl.push(b't');
            pkl.push(0x89);
            push_global(&mut pkl, "collections", "OrderedDict");
            pkl.push(b')');
            pkl.push(b'R');
            pkl.push(b't');
            pkl.push(b'R');
            storages.push((key, vals));
        }
        pkl.push(b'u');
        push_binunicode(&mut pkl, "config");
        pkl.extend_from_slice(b"}(");
        push_binunicode(&mut pkl, "lang");
        push_binunicode(&mut pkl, "en");
        pkl.push(b'u');
        pkl.push(b'u');
        pkl.push(b'.');
        (pkl, storages)
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn write_store_zip(path: &Path, entries: &[(&str, &[u8])]) {
        let mut out = Vec::new();
        let mut central_dir = Vec::new();
        for &(name, data) in entries {
            let local_offset = out.len() as u32;
            let crc = crc32_ieee(data);
            let size = data.len() as u32;
            let name_bytes = name.as_bytes();
            let name_len = name_bytes.len() as u16;
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central_dir.extend_from_slice(&20u16.to_le_bytes());
            central_dir.extend_from_slice(&20u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&crc.to_le_bytes());
            central_dir.extend_from_slice(&size.to_le_bytes());
            central_dir.extend_from_slice(&size.to_le_bytes());
            central_dir.extend_from_slice(&name_len.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes());
            central_dir.extend_from_slice(&0u32.to_le_bytes());
            central_dir.extend_from_slice(&local_offset.to_le_bytes());
            central_dir.extend_from_slice(name_bytes);
        }
        let cd_offset = out.len() as u32;
        let cd_size = central_dir.len() as u32;
        let count = entries.len() as u16;
        out.extend_from_slice(&central_dir);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        std::fs::write(path, out).unwrap();
    }

    fn write_synthetic_zip_pt(path: &Path, tensors: &BTreeMap<String, Tensor>) {
        let (pkl, storages) = build_simple_pt_pickle(tensors);
        let mut storage_bytes = Vec::new();
        for (key, vals) in storages {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            storage_bytes.push((format!("archive/data/{key}"), raw));
        }
        let mut entries: Vec<(&str, &[u8])> =
            vec![("archive/data.pkl", &pkl), ("archive/version", b"3\n")];
        for (name, bytes) in &storage_bytes {
            entries.push((name.as_str(), bytes.as_slice()));
        }
        write_store_zip(path, &entries);
    }

    fn write_synthetic_legacy_pt(path: &Path, tensors: &BTreeMap<String, Tensor>) {
        let (root_pkl, storages) = build_simple_pt_pickle(tensors);
        let mut stream = Vec::new();
        stream.extend_from_slice(&[0x80, 0x02, 0x8a, 10]);
        stream.extend_from_slice(&[0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19]);
        stream.push(b'.');
        stream.extend_from_slice(&[0x80, 0x02, b'M']);
        stream.extend_from_slice(&1001u16.to_le_bytes());
        stream.push(b'.');
        stream.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
        push_binunicode(&mut stream, "little_endian");
        stream.push(0x88);
        stream.extend_from_slice(b"u.");
        stream.extend_from_slice(&root_pkl);
        stream.extend_from_slice(&[0x80, 0x02, b']', b'(']);
        for (key, _) in &storages {
            push_binunicode(&mut stream, key);
        }
        stream.extend_from_slice(b"e.");
        for (_, vals) in storages {
            stream.extend_from_slice(&(vals.len() as i64).to_le_bytes());
            for v in vals {
                stream.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, stream).unwrap();
    }

    fn write_malicious_pickle_zip_pt(path: &Path) {
        let mut pkl = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02]);
        push_global(&mut pkl, "os", "system");
        push_binunicode(&mut pkl, "echo pwned");
        pkl.push(0x85); // TUPLE1
        pkl.push(b'R'); // REDUCE
        pkl.push(b'.');
        write_store_zip(
            path,
            &[("archive/data.pkl", &pkl), ("archive/version", b"3\n")],
        );
    }

    #[test]
    fn release_convert_types_are_send_and_sync() {
        assert_send_sync::<ConvertOutputFormat>();
        assert_send_sync::<BatchConvertConfig>();
        assert_send_sync::<ConvertedArtifactReport>();
        assert_send_sync::<ConvertFailureRecord>();
        assert_send_sync::<BatchConvertReport>();
    }

    #[test]
    fn batch_convert_handles_zip_legacy_roundtrip_skip_and_malicious_pickle_e403() {
        let root = temp_dir("all");
        let src_dir = root.join("src");
        let dst_bundle = root.join("dst_bundle");
        let dst_file = root.join("dst_file");
        std::fs::create_dir_all(src_dir.join("en/pos")).unwrap();
        std::fs::create_dir_all(src_dir.join("en/tokenize")).unwrap();

        let dev = ComputeDevice::cpu();
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "linear.weight".to_string(),
            Tensor::from_slice_f32(&[1.0, -2.5, 3.25, 0.5], [2, 2], &dev).unwrap(),
        );
        tensors.insert(
            "linear.bias".to_string(),
            Tensor::from_slice_f32(&[0.125, -0.75], [2], &dev).unwrap(),
        );

        let zip_pt = src_dir.join("en/pos/ewt.pt");
        let legacy_pt = src_dir.join("en/tokenize/combined.pth");
        write_synthetic_zip_pt(&zip_pt, &tensors);
        write_synthetic_legacy_pt(&legacy_pt, &tensors);

        // 1. Convert directory to SafetensorsBundle with round-trip verification
        let cfg = BatchConvertConfig::new()
            .with_output_format(ConvertOutputFormat::SafetensorsBundle)
            .with_verify_roundtrip(true)
            .with_fail_fast(true);
        let rep = batch_convert_directory(&src_dir, &dst_bundle, &cfg).unwrap();
        assert_eq!(rep.converted.len(), 2);
        assert_eq!(rep.skipped.len(), 0);
        assert_eq!(rep.failures.len(), 0);
        assert_eq!(rep.converted[0].source_format, CheckpointFormat::PytorchZip);
        assert_eq!(
            rep.converted[1].source_format,
            CheckpointFormat::PyTorchLegacy
        );
        assert!(rep.converted.iter().all(|c| c.verified_roundtrip));
        assert!(rep.format_summary().contains("[OK]"));

        // Verify metadata preserved in reloaded bundle
        let reloaded =
            load_checkpoint(dst_bundle.join("en/pos/ewt"), &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(
            reloaded.metadata.config.get("lang"),
            Some(&CheckpointValue::String("en".to_string()))
        );

        // 2. Re-running with overwrite = false skips both existing targets
        let rep_skip = batch_convert_directory(&src_dir, &dst_bundle, &cfg).unwrap();
        assert_eq!(rep_skip.converted.len(), 0);
        assert_eq!(rep_skip.skipped.len(), 2);
        assert!(rep_skip.format_summary().contains("[SKIP]"));

        // 3. Single-file SafetensorsFile output format
        let file_cfg = BatchConvertConfig::new()
            .with_output_format(ConvertOutputFormat::SafetensorsFile)
            .with_verify_roundtrip(true);
        let rep_file = batch_convert_directory(&src_dir, &dst_file, &file_cfg).unwrap();
        assert_eq!(rep_file.converted.len(), 2);
        assert!(dst_file.join("en/pos/ewt.safetensors").is_file());
        assert!(dst_file.join("en/tokenize/combined.safetensors").is_file());

        // 4. Malicious Pickle .pt is blocked with E403 under fail_fast=true and recorded under fail_fast=false
        let evil_pt = src_dir.join("en/pos/evil.pt");
        write_malicious_pickle_zip_pt(&evil_pt);

        let dst_failfast = root.join("dst_failfast");
        let err = batch_convert_directory(&src_dir, &dst_failfast, &cfg).unwrap_err();
        assert_eq!(err.code(), "E403");

        let dst_tolerant = root.join("dst_tolerant");
        let tol_cfg = BatchConvertConfig::new()
            .with_fail_fast(false)
            .with_verify_roundtrip(true);
        let rep_tol = batch_convert_directory(&src_dir, &dst_tolerant, &tol_cfg).unwrap();
        assert_eq!(rep_tol.converted.len(), 2);
        assert_eq!(rep_tol.failures.len(), 1);
        assert_eq!(rep_tol.failures[0].error_code, "E403");
        assert!(rep_tol.format_summary().contains("[FAIL]"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
