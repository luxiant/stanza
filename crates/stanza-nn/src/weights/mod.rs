//! Safe checkpoint persistence (`safetensors` canonical format) and non-executing PyTorch `.pt` ZIP loader.

// DD:DQ-107 — Establishes canonical safetensors single-file and bundle formats with atomic writes.
// DD:DQ-108 — Implements non-executing whitelist PyTorch ZIP reader with Zip Slip and resource limits.
// DD:DQ-109 — Provides format-neutral Checkpoint inspection, strict loading, and .pt->safetensors conversion.
// DD:rej:pickle-execution — Never executes Python Pickle bytecode; rejects non-whitelisted globals with E403.

mod pytorch_zip;
mod safetensors_io;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_doc::vocab::MultiVocab;
use stanza_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::params::{LoadReport, ParamStore};
use crate::tensor::{Shape, Tensor};

/// Current schema version recorded in canonical Stanza checkpoint metadata.
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// Default maximum number of ZIP entries permitted in a `.pt` archive.
pub const DEFAULT_MAX_ENTRIES: usize = 4_096;

/// Default maximum uncompressed size of `data.pkl` inside a `.pt` archive (64 MiB).
pub const DEFAULT_MAX_PICKLE_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum cumulative uncompressed tensor bytes loaded from a checkpoint (8 GiB).
pub const DEFAULT_MAX_TOTAL_TENSOR_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Default maximum container nesting depth permitted during Pickle metadata parsing.
pub const DEFAULT_MAX_NESTING_DEPTH: usize = 64;

/// Canonical tensor weights filename inside a safetensors bundle directory.
pub const BUNDLE_WEIGHTS_FILENAME: &str = "model.safetensors";

/// Canonical metadata filename inside a safetensors bundle directory.
pub const BUNDLE_METADATA_FILENAME: &str = "metadata.json";

/// Optional vocabulary filename inside a safetensors bundle directory.
pub const BUNDLE_VOCAB_FILENAME: &str = "vocab.json";

/// Self-owned, backend-neutral checkpoint metadata value (no `serde_json::Value` exposure).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckpointValue {
    /// Null / absent value.
    Null,
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer value.
    Int(i64),
    /// 64-bit floating-point value.
    Float(f64),
    /// UTF-8 string value.
    String(String),
    /// Raw byte sequence.
    Bytes(Vec<u8>),
    /// Ordered sequence of nested values.
    List(Vec<CheckpointValue>),
    /// Deterministic sorted key-value map.
    Map(BTreeMap<String, CheckpointValue>),
}

/// Structured checkpoint metadata persisted alongside model tensors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CheckpointMetadata {
    /// Stanza checkpoint metadata schema version.
    pub schema_version: u32,
    /// Optional logical model kind identifier (e.g., `"pos"`, `"depparse"`, `"charlm"`).
    pub model_kind: Option<String>,
    /// Model hyperparameter configuration map in deterministic sorted key order.
    pub config: BTreeMap<String, CheckpointValue>,
    /// Additional non-tensor checkpoint attributes (e.g., training step, vocab metadata).
    pub extras: BTreeMap<String, CheckpointValue>,
}

impl Default for CheckpointMetadata {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointMetadata {
    /// Creates an empty metadata record using [`CHECKPOINT_SCHEMA_VERSION`].
    pub fn new() -> Self {
        Self {
            schema_version: CHECKPOINT_SCHEMA_VERSION,
            model_kind: None,
            config: BTreeMap::new(),
            extras: BTreeMap::new(),
        }
    }

    /// Sets the logical model kind identifier.
    pub fn with_model_kind(mut self, model_kind: impl Into<String>) -> Self {
        self.model_kind = Some(model_kind.into());
        self
    }

    /// Inserts a configuration key-value entry.
    pub fn with_config_entry(mut self, key: impl Into<String>, value: CheckpointValue) -> Self {
        self.config.insert(key.into(), value);
        self
    }

    /// Inserts an extra metadata key-value entry.
    pub fn with_extra_entry(mut self, key: impl Into<String>, value: CheckpointValue) -> Self {
        self.extras.insert(key.into(), value);
        self
    }
}

/// Supported checkpoint container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckpointFormat {
    /// Single `.safetensors` file with embedded `__metadata__`.
    SafetensorsFile,
    /// Bundle directory containing `model.safetensors`, `metadata.json`, and optional `vocab.json`.
    SafetensorsBundle,
    /// Modern PyTorch 1.6+ ZIP archive (`.pt` / `.pth`) read via the non-executing whitelist loader.
    PytorchZip,
}

/// Lightweight tensor descriptor returned during header-only checkpoint inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorInfo {
    /// Full parameter key name.
    pub name: String,
    /// Tensor dimensions.
    pub shape: Shape,
    /// Tensor element data type.
    pub dtype: DType,
    /// Uncompressed tensor payload size in bytes.
    pub byte_len: usize,
}

/// Lightweight checkpoint inspection report without loading full tensor buffers.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CheckpointInspection {
    /// Detected checkpoint format.
    pub format: CheckpointFormat,
    /// Extracted checkpoint metadata.
    pub metadata: CheckpointMetadata,
    /// Tensor descriptors keyed by deterministic sorted parameter name.
    pub tensors: BTreeMap<String, TensorInfo>,
}

/// Format-neutral in-memory checkpoint holding tensors, metadata, and optional vocabulary.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Checkpoint {
    /// Source or target checkpoint format.
    pub format: CheckpointFormat,
    /// Associated checkpoint metadata.
    pub metadata: CheckpointMetadata,
    /// Loaded tensors in deterministic sorted key order.
    pub tensors: BTreeMap<String, Tensor>,
    /// Optional structured vocabulary (persisted as `vocab.json` in bundle format).
    pub vocab: Option<MultiVocab>,
}

impl Checkpoint {
    /// Creates an empty checkpoint targeting `format`.
    pub fn new(format: CheckpointFormat) -> Self {
        Self {
            format,
            metadata: CheckpointMetadata::new(),
            tensors: BTreeMap::new(),
            vocab: None,
        }
    }

    /// Attaches checkpoint metadata.
    pub fn with_metadata(mut self, metadata: CheckpointMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Attaches a [`MultiVocab`] for bundle persistence.
    pub fn with_vocab(mut self, vocab: MultiVocab) -> Self {
        self.vocab = Some(vocab);
        self
    }

    /// Inserts a tensor under `name`.
    pub fn insert_tensor(&mut self, name: impl Into<String>, tensor: Tensor) -> Option<Tensor> {
        self.tensors.insert(name.into(), tensor)
    }

    /// Retrieves a tensor by `name`.
    pub fn get_tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// Lists all tensor names in deterministic lexicographical order.
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Loads this checkpoint's tensors into `store`, reporting checkpoint errors as `E403`.
    pub fn load_into_store(&self, store: &ParamStore, strict: bool) -> Result<LoadReport> {
        // DD:DQ-109 — Wraps strict checkpoint loading failures as StanzaError::Checkpoint (E403).
        for (name, tensor) in &self.tensors {
            if !tensor.is_all_finite()? {
                return Err(StanzaError::checkpoint(format!(
                    "checkpoint tensor '{name}' contains non-finite (NaN/Inf) values"
                )));
            }
        }
        store
            .load_tensors(&self.tensors, strict)
            .map_err(|err| StanzaError::checkpoint(err.to_string()))
    }
}

/// Deterministic key remapper applied when loading or converting checkpoints.
#[derive(Debug, Clone, Default)]
pub struct TensorKeyMapper {
    strip_prefix: Option<String>,
    add_prefix: Option<String>,
    prefix_replacements: Vec<(String, String)>,
    exact_renames: BTreeMap<String, String>,
}

impl TensorKeyMapper {
    /// Creates an identity key mapper.
    pub fn new() -> Self {
        Self::default()
    }

    /// Strips `prefix` from matching keys before applying other rules.
    pub fn with_strip_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.strip_prefix = Some(prefix.into());
        self
    }

    /// Prepends `prefix` to keys after stripping and replacements.
    pub fn with_add_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.add_prefix = Some(prefix.into());
        self
    }

    /// Replaces `from` prefix with `to` prefix when matched (checked in insertion order).
    pub fn with_replace_prefix(mut self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.prefix_replacements.push((from.into(), to.into()));
        self
    }

    /// Maps an exact source key name to a replacement key name.
    pub fn with_exact_rename(mut self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.exact_renames.insert(from.into(), to.into());
        self
    }

    /// Applies the configured remapping rules to `key`.
    pub fn map_key(&self, key: &str) -> String {
        if let Some(exact) = self.exact_renames.get(key) {
            return exact.clone();
        }
        let mut current = key.to_string();
        if let Some(prefix) = &self.strip_prefix
            && let Some(rest) = current.strip_prefix(prefix.as_str())
        {
            current = rest.to_string();
        }
        for (from, to) in &self.prefix_replacements {
            if let Some(rest) = current.strip_prefix(from.as_str()) {
                current = format!("{to}{rest}");
                break;
            }
        }
        if let Some(prefix) = &self.add_prefix {
            current = format!("{prefix}{current}");
        }
        if let Some(exact) = self.exact_renames.get(&current) {
            return exact.clone();
        }
        current
    }
}

/// Builder-style configuration governing checkpoint inspection and loading.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CheckpointLoadOptions {
    device: ComputeDevice,
    target_dtype: Option<DType>,
    strict: bool,
    check_finite: bool,
    top_level_key: Option<String>,
    key_mapper: Option<TensorKeyMapper>,
    max_entries: usize,
    max_pickle_bytes: u64,
    max_total_tensor_bytes: u64,
    max_nesting_depth: usize,
}

impl Default for CheckpointLoadOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointLoadOptions {
    /// Creates default load options (`CPU`, preserve dtype, `strict = true`, `check_finite = true`).
    pub fn new() -> Self {
        Self {
            device: ComputeDevice::cpu(),
            target_dtype: None,
            strict: true,
            check_finite: true,
            top_level_key: None,
            key_mapper: None,
            max_entries: DEFAULT_MAX_ENTRIES,
            max_pickle_bytes: DEFAULT_MAX_PICKLE_BYTES,
            max_total_tensor_bytes: DEFAULT_MAX_TOTAL_TENSOR_BYTES,
            max_nesting_depth: DEFAULT_MAX_NESTING_DEPTH,
        }
    }

    /// Sets the target [`ComputeDevice`] onto which tensors are loaded.
    pub fn with_device(mut self, device: ComputeDevice) -> Self {
        self.device = device;
        self
    }

    /// Casts loaded floating-point tensors to `dtype` when set.
    pub fn with_target_dtype(mut self, dtype: Option<DType>) -> Self {
        self.target_dtype = dtype;
        self
    }

    /// Configures strict key/shape/dtype checking (default `true`).
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Configures finiteness verification (`NaN`/`Inf` rejection, default `true`).
    pub fn with_check_finite(mut self, check_finite: bool) -> Self {
        self.check_finite = check_finite;
        self
    }

    /// Selects an explicit top-level dictionary key when reading a PyTorch `.pt` checkpoint.
    pub fn with_top_level_key(mut self, key: impl Into<String>) -> Self {
        self.top_level_key = Some(key.into());
        self
    }

    /// Sets a deterministic [`TensorKeyMapper`] applied to loaded tensor names.
    pub fn with_key_mapper(mut self, mapper: TensorKeyMapper) -> Self {
        self.key_mapper = Some(mapper);
        self
    }

    /// Sets the maximum number of archive entries accepted in `.pt` ZIP files.
    pub fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }

    /// Sets the maximum uncompressed byte limit for `data.pkl` inside `.pt` ZIP files.
    pub fn with_max_pickle_bytes(mut self, max_pickle_bytes: u64) -> Self {
        self.max_pickle_bytes = max_pickle_bytes;
        self
    }

    /// Sets the maximum cumulative uncompressed tensor bytes loaded from a checkpoint.
    pub fn with_max_total_tensor_bytes(mut self, max_total_tensor_bytes: u64) -> Self {
        self.max_total_tensor_bytes = max_total_tensor_bytes;
        self
    }

    /// Sets the maximum container nesting depth permitted during Pickle metadata parsing.
    pub fn with_max_nesting_depth(mut self, max_nesting_depth: usize) -> Self {
        self.max_nesting_depth = max_nesting_depth;
        self
    }

    /// Returns the target compute device.
    pub fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the optional target floating-point dtype.
    pub const fn target_dtype(&self) -> Option<DType> {
        self.target_dtype
    }

    /// Returns whether strict checking is enabled.
    pub const fn is_strict(&self) -> bool {
        self.strict
    }

    /// Returns whether non-finite tensor values are rejected.
    pub const fn check_finite(&self) -> bool {
        self.check_finite
    }

    /// Returns the optional explicit top-level `.pt` dictionary key.
    pub fn top_level_key(&self) -> Option<&str> {
        self.top_level_key.as_deref()
    }

    /// Returns the optional key mapper.
    pub fn key_mapper(&self) -> Option<&TensorKeyMapper> {
        self.key_mapper.as_ref()
    }

    /// Returns the configured maximum ZIP entry count.
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Returns the configured maximum `data.pkl` byte limit.
    pub const fn max_pickle_bytes(&self) -> u64 {
        self.max_pickle_bytes
    }

    /// Returns the configured maximum cumulative tensor byte limit.
    pub const fn max_total_tensor_bytes(&self) -> u64 {
        self.max_total_tensor_bytes
    }

    /// Returns the configured maximum Pickle container nesting depth.
    pub const fn max_nesting_depth(&self) -> usize {
        self.max_nesting_depth
    }

    pub(crate) fn map_key(&self, key: &str) -> String {
        match &self.key_mapper {
            Some(mapper) => mapper.map_key(key),
            None => key.to_string(),
        }
    }
}

/// Detects the [`CheckpointFormat`] at `path` by inspecting directory structure or magic bytes.
///
/// Rejects legacy raw pickle, legacy PyTorch non-ZIP sequential checkpoints, and tar archives
/// with [`StanzaError::Checkpoint`] (`E403`).
pub fn detect_checkpoint_format(path: &Path) -> Result<CheckpointFormat> {
    // DD:DQ-108 — Rejects legacy non-ZIP pickle/tar checkpoints with E403 and conversion guidance.
    // DD:DQ-109 — Auto-detects safetensors single file, safetensors bundle, or modern PyTorch ZIP.
    if !path.exists() {
        return Err(StanzaError::checkpoint(format!(
            "checkpoint path '{}' does not exist",
            path.display()
        )));
    }
    if path.is_dir() {
        let weights = path.join(BUNDLE_WEIGHTS_FILENAME);
        if !weights.is_file() {
            return Err(StanzaError::checkpoint(format!(
                "checkpoint bundle directory '{}' is missing '{}'",
                path.display(),
                BUNDLE_WEIGHTS_FILENAME
            )));
        }
        return Ok(CheckpointFormat::SafetensorsBundle);
    }

    let mut file = File::open(path)
        .map_err(|err| StanzaError::io("open checkpoint", Some(path.to_path_buf()), err))?;
    let mut header = [0u8; 512];
    let n = file
        .read(&mut header)
        .map_err(|err| StanzaError::io("read checkpoint header", Some(path.to_path_buf()), err))?;
    if n < 4 {
        return Err(StanzaError::checkpoint(format!(
            "checkpoint file '{}' is too small ({n} bytes) to be valid",
            path.display()
        )));
    }

    // Modern PyTorch 1.6+ ZIP archive magic: PK\x03\x04 (or empty ZIP PK\x05\x06).
    if &header[..4] == b"PK\x03\x04" || &header[..4] == b"PK\x05\x06" {
        return Ok(CheckpointFormat::PytorchZip);
    }

    // TAR archive check (`ustar` at offset 257).
    if n >= 262 && &header[257..262] == b"ustar" {
        return Err(StanzaError::checkpoint(format!(
            "checkpoint '{}' uses legacy TAR format which is unsupported for security reasons; \
             please re-save as modern PyTorch ZIP or convert to safetensors",
            path.display()
        )));
    }

    // Legacy PyTorch non-ZIP sequential pickle container or raw pickle stream (0x80 <proto>).
    if header[0] == 0x80 && header[1] <= 5 {
        return Err(StanzaError::checkpoint(format!(
            "checkpoint '{}' uses legacy non-ZIP PyTorch pickle format \
             (_use_new_zipfile_serialization=False) or raw pickle which is rejected in nn-1; \
             please re-save with modern PyTorch ZIP serialization or convert to safetensors",
            path.display()
        )));
    }

    // Canonical safetensors file starts with 8-byte little-endian header length followed by `{`.
    if n >= 9 {
        let header_len = u64::from_le_bytes([
            header[0], header[1], header[2], header[3], header[4], header[5], header[6], header[7],
        ]);
        if header_len > 0 && header_len <= 100 * 1024 * 1024 && header[8] == b'{' {
            return Ok(CheckpointFormat::SafetensorsFile);
        }
    }

    Err(StanzaError::checkpoint(format!(
        "unrecognized or unsupported checkpoint format at '{}'",
        path.display()
    )))
}

/// Inspects checkpoint metadata and tensor shapes/dtypes using default options.
pub fn inspect_checkpoint(path: impl AsRef<Path>) -> Result<CheckpointInspection> {
    inspect_checkpoint_with_options(path, &CheckpointLoadOptions::new())
}

/// Inspects checkpoint metadata and tensor descriptors under explicit [`CheckpointLoadOptions`].
pub fn inspect_checkpoint_with_options(
    path: impl AsRef<Path>,
    options: &CheckpointLoadOptions,
) -> Result<CheckpointInspection> {
    let path = path.as_ref();
    match detect_checkpoint_format(path)? {
        CheckpointFormat::SafetensorsFile => {
            safetensors_io::inspect_safetensors_file(path, options)
        }
        CheckpointFormat::SafetensorsBundle => {
            safetensors_io::inspect_safetensors_bundle(path, options)
        }
        CheckpointFormat::PytorchZip => pytorch_zip::inspect_pytorch_zip(path, options),
    }
}

/// Loads a checkpoint of any supported format (`safetensors` file, bundle, or `.pt` ZIP).
pub fn load_checkpoint(
    path: impl AsRef<Path>,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    let path = path.as_ref();
    match detect_checkpoint_format(path)? {
        CheckpointFormat::SafetensorsFile => load_safetensors_file(path, options),
        CheckpointFormat::SafetensorsBundle => load_safetensors_bundle(path, options),
        CheckpointFormat::PytorchZip => load_pytorch_checkpoint(path, options),
    }
}

/// Loads a single `.safetensors` file into a [`Checkpoint`].
pub fn load_safetensors_file(
    path: impl AsRef<Path>,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    safetensors_io::load_safetensors_file(path.as_ref(), options)
}

/// Loads a canonical safetensors bundle directory into a [`Checkpoint`].
pub fn load_safetensors_bundle(
    dir: impl AsRef<Path>,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    safetensors_io::load_safetensors_bundle(dir.as_ref(), options)
}

/// Loads a modern PyTorch `.pt` ZIP archive safely using the non-executing whitelist reader.
pub fn load_pytorch_checkpoint(
    path: impl AsRef<Path>,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    let path = path.as_ref();
    let format = detect_checkpoint_format(path)?;
    if format != CheckpointFormat::PytorchZip {
        return Err(StanzaError::checkpoint(format!(
            "expected a modern PyTorch ZIP archive at '{}', detected {format:?}",
            path.display()
        )));
    }
    pytorch_zip::load_pytorch_zip(path, options)
}

/// Atomically writes `tensors` and `metadata` to a single canonical `.safetensors` file.
pub fn save_safetensors(
    path: impl AsRef<Path>,
    tensors: &BTreeMap<String, Tensor>,
    metadata: &CheckpointMetadata,
) -> Result<()> {
    safetensors_io::save_safetensors_file(path.as_ref(), tensors, metadata)
}

/// Atomically writes a [`Checkpoint`] as either a `.safetensors` file or a bundle directory.
///
/// Writing a [`CheckpointFormat::PytorchZip`] checkpoint is rejected because Stanza writes
/// only canonical open `safetensors` formats (`rej:pickle-execution`).
pub fn save_checkpoint(path: impl AsRef<Path>, checkpoint: &Checkpoint) -> Result<()> {
    let path = path.as_ref();
    match checkpoint.format {
        CheckpointFormat::SafetensorsFile => {
            safetensors_io::save_safetensors_file(path, &checkpoint.tensors, &checkpoint.metadata)
        }
        CheckpointFormat::SafetensorsBundle => {
            safetensors_io::save_safetensors_bundle(path, checkpoint)
        }
        CheckpointFormat::PytorchZip => Err(StanzaError::checkpoint(
            "writing PyTorch pickle checkpoints is prohibited; save as SafetensorsFile or SafetensorsBundle",
        )),
    }
}

/// Safely loads a PyTorch `.pt` ZIP checkpoint and converts it into a canonical `safetensors`
/// file (when `dst_path` ends with `.safetensors`) or a canonical bundle directory.
pub fn convert_pytorch_to_safetensors(
    src_pt: impl AsRef<Path>,
    dst_path: impl AsRef<Path>,
    options: &CheckpointLoadOptions,
) -> Result<CheckpointInspection> {
    // DD:DQ-109 — Converts verified .pt ZIP weights and metadata into canonical safetensors format.
    let mut checkpoint = load_pytorch_checkpoint(src_pt, options)?;
    let dst = dst_path.as_ref();
    let is_single_file = dst
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
    checkpoint.format = if is_single_file {
        CheckpointFormat::SafetensorsFile
    } else {
        CheckpointFormat::SafetensorsBundle
    };
    save_checkpoint(dst, &checkpoint)?;
    inspect_checkpoint_with_options(dst, options)
}

pub(crate) fn finalize_loaded_tensor(
    name: &str,
    tensor: Tensor,
    options: &CheckpointLoadOptions,
) -> Result<Tensor> {
    let tensor = if let Some(target_dt) = options.target_dtype() {
        if tensor.dtype().is_float() && tensor.dtype() != target_dt {
            tensor.to_dtype(target_dt)?
        } else {
            tensor
        }
    } else {
        tensor
    };
    let tensor = if tensor.device().same_device(options.device()) {
        tensor
    } else {
        tensor.to_device(options.device())?
    };
    if options.check_finite() && !tensor.is_all_finite()? {
        return Err(StanzaError::checkpoint(format!(
            "checkpoint tensor '{name}' contains non-finite (NaN/Inf) values"
        )));
    }
    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_doc::vocab::{Vocab, VocabEntry};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_test_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_nn_weights_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    /// Builds a minimal Pickle protocol 2 stream for a PyTorch checkpoint dict:
    /// `{ "config": {"hidden": 4, "model_name": "demo"}, "model": OrderedDict([("linear.weight", <tensor>)]) }`
    fn build_valid_pt_zip(path: &Path, values: &[f32], shape: &[usize], extra_entry: Option<&str>) {
        let mut pkl = Vec::new();
        // PROTO 2
        pkl.extend_from_slice(&[0x80, 0x02]);
        // EMPTY_DICT
        pkl.push(b'}');
        // MARK
        pkl.push(b'(');

        // Key "config" -> {"hidden": 4, "model_name": "demo"}
        push_binunicode(&mut pkl, "config");
        pkl.push(b'}');
        pkl.push(b'(');
        push_binunicode(&mut pkl, "hidden");
        pkl.extend_from_slice(&[b'K', 4]);
        push_binunicode(&mut pkl, "model_name");
        push_binunicode(&mut pkl, "demo");
        pkl.push(b'u'); // SETITEMS

        // Key "model" -> collections.OrderedDict() populated with "linear.weight"
        push_binunicode(&mut pkl, "model");
        push_global(&mut pkl, "collections", "OrderedDict");
        pkl.push(b')'); // EMPTY_TUPLE
        pkl.push(b'R'); // REDUCE -> OrderedDict()
        pkl.push(b'('); // MARK
        push_binunicode(&mut pkl, "linear.weight");

        // torch._utils._rebuild_tensor_v2((storage, offset, shape, stride, requires_grad, hooks))
        push_global(&mut pkl, "torch._utils", "_rebuild_tensor_v2");
        pkl.push(b'('); // MARK for rebuild args tuple
        // Persistent storage tuple: ('storage', torch.FloatStorage, '0', 'cpu', num_elems)
        pkl.push(b'(');
        push_binunicode(&mut pkl, "storage");
        push_global(&mut pkl, "torch", "FloatStorage");
        push_binunicode(&mut pkl, "0");
        push_binunicode(&mut pkl, "cpu");
        pkl.push(b'J');
        pkl.extend_from_slice(&(values.len() as i32).to_le_bytes());
        pkl.push(b't'); // TUPLE
        pkl.push(b'Q'); // BINPERSID
        // storage_offset = 0
        pkl.extend_from_slice(&[b'K', 0]);
        // shape tuple
        pkl.push(b'(');
        for &d in shape {
            pkl.push(b'J');
            pkl.extend_from_slice(&(d as i32).to_le_bytes());
        }
        pkl.push(b't');
        // stride tuple (row-major)
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        pkl.push(b'(');
        for &s in &strides {
            pkl.push(b'J');
            pkl.extend_from_slice(&(s as i32).to_le_bytes());
        }
        pkl.push(b't');
        // requires_grad = False
        pkl.push(0x89);
        // backward_hooks = OrderedDict()
        push_global(&mut pkl, "collections", "OrderedDict");
        pkl.push(b')');
        pkl.push(b'R');
        pkl.push(b't'); // TUPLE (6 args)
        pkl.push(b'R'); // REDUCE _rebuild_tensor_v2

        pkl.push(b'u'); // SETITEMS on model OrderedDict
        pkl.push(b'u'); // SETITEMS on root dict
        pkl.push(b'.'); // STOP

        let mut raw_bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let file = File::create(path).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zip.start_file("archive/data.pkl", opts).unwrap();
        zip.write_all(&pkl).unwrap();
        zip.start_file("archive/data/0", opts).unwrap();
        zip.write_all(&raw_bytes).unwrap();
        zip.start_file("archive/byteorder", opts).unwrap();
        zip.write_all(b"little").unwrap();
        if let Some(bad_name) = extra_entry {
            zip.start_file(bad_name, opts).unwrap();
            zip.write_all(b"evil").unwrap();
        }
        zip.finish().unwrap();
    }

    fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
        buf.push(b'X');
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
        buf.push(b'c');
        buf.extend_from_slice(module.as_bytes());
        buf.push(b'\n');
        buf.extend_from_slice(name.as_bytes());
        buf.push(b'\n');
    }

    #[test]
    fn weights_types_are_send_and_sync() {
        assert_send_sync::<CheckpointValue>();
        assert_send_sync::<CheckpointMetadata>();
        assert_send_sync::<CheckpointFormat>();
        assert_send_sync::<TensorInfo>();
        assert_send_sync::<CheckpointInspection>();
        assert_send_sync::<Checkpoint>();
        assert_send_sync::<TensorKeyMapper>();
        assert_send_sync::<CheckpointLoadOptions>();
    }

    #[test]
    fn safetensors_single_and_bundle_round_trip_with_vocab_and_strict_store() {
        let dir = temp_test_dir("safetensors_rt");
        let dev = ComputeDevice::cpu();

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "linear.weight".to_string(),
            Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2], &dev).unwrap(),
        );
        tensors.insert(
            "linear.bias".to_string(),
            Tensor::from_slice_f32(&[0.5, -0.5], [2], &dev).unwrap(),
        );

        let metadata = CheckpointMetadata::new()
            .with_model_kind("pos_tagger")
            .with_config_entry("hidden_dim", CheckpointValue::Int(2))
            .with_extra_entry("bytes_tag", CheckpointValue::Bytes(vec![1, 2, 3]));

        // Single-file round-trip.
        let single_path = dir.join("model.safetensors");
        save_safetensors(&single_path, &tensors, &metadata).unwrap();
        let inspected = inspect_checkpoint(&single_path).unwrap();
        assert_eq!(inspected.format, CheckpointFormat::SafetensorsFile);
        assert_eq!(inspected.metadata.model_kind.as_deref(), Some("pos_tagger"));
        assert_eq!(inspected.tensors.len(), 2);

        let loaded = load_checkpoint(&single_path, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(loaded.metadata, metadata);
        assert_eq!(
            loaded
                .get_tensor("linear.weight")
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        // Bundle directory round-trip with MultiVocab.
        let bundle_dir = dir.join("bundle");
        let mut mv = MultiVocab::new();
        mv.insert(
            "upos",
            VocabEntry::Base(Vocab::from_units(["NOUN", "VERB"], "en", false)),
        );
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(metadata.clone())
            .with_vocab(mv.clone());
        for (k, v) in tensors {
            ckpt.insert_tensor(k, v);
        }
        save_checkpoint(&bundle_dir, &ckpt).unwrap();
        let loaded_bundle = load_checkpoint(&bundle_dir, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(loaded_bundle.format, CheckpointFormat::SafetensorsBundle);
        assert_eq!(loaded_bundle.vocab.as_ref(), Some(&mv));

        // Load into ParamStore strictly.
        let store = ParamStore::new(dev.clone(), DType::F32);
        let _w = store
            .insert_tensor(
                "linear.weight",
                Tensor::zeros([2, 2], DType::F32, &dev).unwrap(),
                true,
            )
            .unwrap();
        let _b = store
            .insert_tensor(
                "linear.bias",
                Tensor::zeros([2], DType::F32, &dev).unwrap(),
                true,
            )
            .unwrap();
        let report = loaded_bundle.load_into_store(&store, true).unwrap();
        assert!(report.is_exact());
        assert_eq!(
            store
                .get("linear.bias")
                .unwrap()
                .unwrap()
                .as_eval_tensor()
                .to_vec_f32()
                .unwrap(),
            vec![0.5, -0.5]
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pytorch_zip_loads_valid_checkpoint_and_converts_to_safetensors() {
        let dir = temp_test_dir("pt_valid");
        let pt_path = dir.join("demo.pt");
        let st_path = dir.join("demo.safetensors");
        build_valid_pt_zip(&pt_path, &[1.5, -2.5, 3.0, 4.25], &[2, 2], None);

        let mapper = TensorKeyMapper::new().with_replace_prefix("linear.", "head.");
        let opts = CheckpointLoadOptions::new().with_key_mapper(mapper);
        let ckpt = load_checkpoint(&pt_path, &opts).unwrap();
        assert_eq!(ckpt.format, CheckpointFormat::PytorchZip);
        assert_eq!(
            ckpt.metadata.config.get("hidden"),
            Some(&CheckpointValue::Int(4))
        );
        assert_eq!(
            ckpt.get_tensor("head.weight")
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            vec![1.5, -2.5, 3.0, 4.25]
        );

        let converted = convert_pytorch_to_safetensors(&pt_path, &st_path, &opts).unwrap();
        assert_eq!(converted.format, CheckpointFormat::SafetensorsFile);
        assert!(converted.tensors.contains_key("head.weight"));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn security_guards_block_malicious_pickle_zip_slip_legacy_depth_and_nan() {
        let dir = temp_test_dir("pt_security");

        // 1. Disallowed global symbol (os.system) -> E403.
        let evil_global = dir.join("evil_global.pt");
        {
            let mut pkl = vec![0x80, 0x02];
            push_global(&mut pkl, "os", "system");
            push_binunicode(&mut pkl, "echo pwned");
            pkl.push(0x85); // TUPLE1
            pkl.push(b'R'); // REDUCE
            pkl.push(b'.'); // STOP
            let file = File::create(&evil_global).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zip.start_file("archive/data.pkl", opts).unwrap();
            zip.write_all(&pkl).unwrap();
            zip.finish().unwrap();
        }
        let err = load_pytorch_checkpoint(&evil_global, &CheckpointLoadOptions::new()).unwrap_err();
        assert_eq!(err.code(), "E403");
        assert!(err.to_string().contains("os.system"));

        // 2. Zip Slip entry (`../escape.txt`) -> E403.
        let zip_slip = dir.join("zip_slip.pt");
        build_valid_pt_zip(&zip_slip, &[1.0, 2.0], &[2], Some("../escape.txt"));
        let err = load_pytorch_checkpoint(&zip_slip, &CheckpointLoadOptions::new()).unwrap_err();
        assert_eq!(err.code(), "E403");

        // 3. Legacy non-ZIP pickle stream -> E403.
        let legacy_pt = dir.join("legacy.pt");
        std::fs::write(&legacy_pt, [0x80u8, 0x02, b'}', b'.']).unwrap();
        let err = load_checkpoint(&legacy_pt, &CheckpointLoadOptions::new()).unwrap_err();
        assert_eq!(err.code(), "E403");

        // 4. Excessive container nesting depth -> E403.
        let deep_pt = dir.join("deep.pt");
        {
            let mut pkl = vec![0x80, 0x02];
            pkl.extend(std::iter::repeat_n(b'(', 10));
            pkl.push(b'N');
            pkl.extend(std::iter::repeat_n(b't', 10));
            pkl.push(b'.');
            let file = File::create(&deep_pt).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zip.start_file("archive/data.pkl", opts).unwrap();
            zip.write_all(&pkl).unwrap();
            zip.finish().unwrap();
        }
        let err = load_pytorch_checkpoint(
            &deep_pt,
            &CheckpointLoadOptions::new().with_max_nesting_depth(4),
        )
        .unwrap_err();
        assert_eq!(err.code(), "E403");

        // 5. Non-finite (NaN) tensor weights -> E403 when check_finite = true.
        let nan_pt = dir.join("nan.pt");
        build_valid_pt_zip(&nan_pt, &[1.0, f32::NAN], &[2], None);
        let err = load_pytorch_checkpoint(&nan_pt, &CheckpointLoadOptions::new()).unwrap_err();
        assert_eq!(err.code(), "E403");

        // Allowed when check_finite = false.
        let ok = load_pytorch_checkpoint(
            &nan_pt,
            &CheckpointLoadOptions::new().with_check_finite(false),
        )
        .unwrap();
        assert_eq!(ok.tensors.len(), 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
