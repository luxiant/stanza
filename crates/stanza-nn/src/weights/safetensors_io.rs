//! Canonical `safetensors` single-file and bundle directory atomic persistence.

// DD:DQ-107 — Implements deterministic BTreeMap safetensors serialization and atomic file replacement.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use safetensors::tensor::{SafeTensors, View};
use stanza_resf_doc::vocab::MultiVocab;
use stanza_resf_infra::serde as infra_serde;
use stanza_resf_infra::{Result, StanzaError};

use crate::device::DType;
use crate::tensor::{Shape, Tensor};
use crate::weights::{
    BUNDLE_METADATA_FILENAME, BUNDLE_VOCAB_FILENAME, BUNDLE_WEIGHTS_FILENAME,
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, CheckpointFormat, CheckpointInspection,
    CheckpointLoadOptions, CheckpointMetadata, TensorInfo, finalize_loaded_tensor,
};

const META_KEY_SCHEMA_VERSION: &str = "stanza_schema_version";
const META_KEY_MODEL_KIND: &str = "model_kind";
const META_KEY_METADATA_JSON: &str = "stanza_metadata_json";

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

struct RawTensorView {
    dtype: safetensors::Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for RawTensorView {
    fn dtype(&self) -> safetensors::Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed && fs::remove_file(&self.path).is_err() {
            // Best-effort cleanup during error unwind; primary error is already propagating.
        }
    }
}

fn write_bytes_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent).map_err(|err| {
        StanzaError::io("create parent directory", Some(parent.to_path_buf()), err)
    })?;

    let file_name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        StanzaError::checkpoint(format!("invalid output path '{}'", path.display()))
    })?;
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    let mut guard = TempFileGuard::new(tmp_path.clone());

    {
        let mut file = File::create(&tmp_path)
            .map_err(|err| StanzaError::io("create temp file", Some(tmp_path.clone()), err))?;
        file.write_all(bytes)
            .map_err(|err| StanzaError::io("write temp file", Some(tmp_path.clone()), err))?;
        file.flush()
            .map_err(|err| StanzaError::io("flush temp file", Some(tmp_path.clone()), err))?;
        file.sync_data()
            .map_err(|err| StanzaError::io("sync temp file", Some(tmp_path.clone()), err))?;
    }

    replace_file_atomically(&tmp_path, path)?;
    guard.disarm();
    Ok(())
}

fn replace_file_atomically(src: &Path, dst: &Path) -> Result<()> {
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(_) if dst.exists() => {
            fs::remove_file(dst).map_err(|err| {
                StanzaError::io("remove existing destination", Some(dst.to_path_buf()), err)
            })?;
            fs::rename(src, dst)
                .map_err(|err| StanzaError::io("rename temp file", Some(dst.to_path_buf()), err))
        }
        Err(err) => Err(StanzaError::io(
            "replace destination file",
            Some(dst.to_path_buf()),
            err,
        )),
    }
}

pub(crate) fn save_safetensors_file(
    path: &Path,
    tensors: &BTreeMap<String, Tensor>,
    metadata: &CheckpointMetadata,
) -> Result<()> {
    // DD:DQ-107 — Serializes tensors in deterministic BTreeMap order with embedded __metadata__.
    let mut prepared: Vec<(String, RawTensorView)> = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        if !tensor.is_all_finite()? {
            return Err(StanzaError::checkpoint(format!(
                "refusing to save non-finite (NaN/Inf) tensor '{name}'"
            )));
        }
        let raw_bytes = tensor.to_raw_bytes()?;
        prepared.push((
            name.clone(),
            RawTensorView {
                dtype: tensor.dtype().to_safetensors(),
                shape: tensor.dims(),
                data: raw_bytes,
            },
        ));
    }

    let meta_json = infra_serde::to_json_string_pretty(metadata)?;
    let mut header_meta: HashMap<String, String> = HashMap::new();
    header_meta.insert(
        META_KEY_SCHEMA_VERSION.to_string(),
        metadata.schema_version.to_string(),
    );
    if let Some(kind) = &metadata.model_kind {
        header_meta.insert(META_KEY_MODEL_KIND.to_string(), kind.clone());
    }
    header_meta.insert(META_KEY_METADATA_JSON.to_string(), meta_json);

    let serialized = safetensors::serialize(prepared, Some(header_meta)).map_err(|err| {
        StanzaError::checkpoint(format!("safetensors serialization failed: {err}"))
    })?;
    write_bytes_atomically(path, &serialized)
}

pub(crate) fn save_safetensors_bundle(dir: &Path, checkpoint: &Checkpoint) -> Result<()> {
    fs::create_dir_all(dir)
        .map_err(|err| StanzaError::io("create bundle directory", Some(dir.to_path_buf()), err))?;

    let weights_path = dir.join(BUNDLE_WEIGHTS_FILENAME);
    save_safetensors_file(&weights_path, &checkpoint.tensors, &checkpoint.metadata)?;

    let meta_json = infra_serde::to_json_string_pretty(&checkpoint.metadata)?;
    let meta_path = dir.join(BUNDLE_METADATA_FILENAME);
    write_bytes_atomically(&meta_path, meta_json.as_bytes())?;

    if let Some(vocab) = &checkpoint.vocab {
        let vocab_json = vocab.to_json_string_pretty()?;
        let vocab_path = dir.join(BUNDLE_VOCAB_FILENAME);
        write_bytes_atomically(&vocab_path, vocab_json.as_bytes())?;
    }
    Ok(())
}

pub(crate) fn inspect_safetensors_file(
    path: &Path,
    options: &CheckpointLoadOptions,
) -> Result<CheckpointInspection> {
    let bytes = fs::read(path)
        .map_err(|err| StanzaError::io("read safetensors file", Some(path.to_path_buf()), err))?;
    let (_, header) = SafeTensors::read_metadata(&bytes)
        .map_err(|err| StanzaError::checkpoint(format!("invalid safetensors header: {err}")))?;

    let metadata = decode_header_metadata(header.metadata())?;
    let mut tensors = BTreeMap::new();
    let mut total_bytes: u64 = 0;

    for (raw_name, info) in header.tensors() {
        let dtype = DType::from_safetensors(info.dtype)?;
        let shape = Shape::new(info.shape.clone());
        let byte_len = info
            .data_offsets
            .1
            .checked_sub(info.data_offsets.0)
            .ok_or_else(|| {
                StanzaError::checkpoint(format!(
                    "invalid safetensors byte offsets for '{raw_name}'"
                ))
            })?;
        total_bytes = total_bytes
            .checked_add(byte_len as u64)
            .ok_or_else(|| StanzaError::checkpoint("cumulative checkpoint tensor size overflow"))?;
        if total_bytes > options.max_total_tensor_bytes() {
            return Err(StanzaError::checkpoint(format!(
                "checkpoint tensor payload exceeds max_total_tensor_bytes limit ({total_bytes} > {})",
                options.max_total_tensor_bytes()
            )));
        }
        let mapped_name = options.map_key(&raw_name);
        tensors.insert(
            mapped_name.clone(),
            TensorInfo {
                name: mapped_name,
                shape,
                dtype,
                byte_len,
            },
        );
    }

    Ok(CheckpointInspection {
        format: CheckpointFormat::SafetensorsFile,
        metadata,
        tensors,
    })
}

pub(crate) fn inspect_safetensors_bundle(
    dir: &Path,
    options: &CheckpointLoadOptions,
) -> Result<CheckpointInspection> {
    let weights_path = dir.join(BUNDLE_WEIGHTS_FILENAME);
    let mut inspection = inspect_safetensors_file(&weights_path, options)?;
    inspection.format = CheckpointFormat::SafetensorsBundle;
    let meta_path = dir.join(BUNDLE_METADATA_FILENAME);
    if meta_path.is_file() {
        inspection.metadata = read_bundle_metadata(&meta_path)?;
    }
    Ok(inspection)
}

pub(crate) fn load_safetensors_file(
    path: &Path,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    let bytes = fs::read(path)
        .map_err(|err| StanzaError::io("read safetensors file", Some(path.to_path_buf()), err))?;
    let (_, header) = SafeTensors::read_metadata(&bytes)
        .map_err(|err| StanzaError::checkpoint(format!("invalid safetensors header: {err}")))?;
    let metadata = decode_header_metadata(header.metadata())?;

    let st = SafeTensors::deserialize(&bytes)
        .map_err(|err| StanzaError::checkpoint(format!("failed to parse safetensors: {err}")))?;

    let mut total_bytes: u64 = 0;
    let mut loaded = BTreeMap::new();
    let mut sorted_names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    sorted_names.sort();

    for raw_name in sorted_names {
        let view = st.tensor(&raw_name).map_err(|err| {
            StanzaError::checkpoint(format!("failed to read tensor '{raw_name}': {err}"))
        })?;
        let data = view.data();
        total_bytes = total_bytes
            .checked_add(data.len() as u64)
            .ok_or_else(|| StanzaError::checkpoint("cumulative checkpoint tensor size overflow"))?;
        if total_bytes > options.max_total_tensor_bytes() {
            return Err(StanzaError::checkpoint(format!(
                "checkpoint tensor payload exceeds max_total_tensor_bytes limit ({total_bytes} > {})",
                options.max_total_tensor_bytes()
            )));
        }
        let dtype = DType::from_safetensors(view.dtype())?;
        let shape = Shape::new(view.shape().to_vec());
        let mapped_name = options.map_key(&raw_name);
        if loaded.contains_key(&mapped_name) {
            return Err(StanzaError::checkpoint(format!(
                "key mapper produced duplicate tensor key '{mapped_name}'"
            )));
        }
        let raw_tensor = Tensor::from_raw_bytes(data, shape, dtype, options.device())?;
        let tensor = finalize_loaded_tensor(&mapped_name, raw_tensor, options)?;
        loaded.insert(mapped_name, tensor);
    }

    Ok(Checkpoint {
        format: CheckpointFormat::SafetensorsFile,
        metadata,
        tensors: loaded,
        vocab: None,
    })
}

pub(crate) fn load_safetensors_bundle(
    dir: &Path,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    let weights_path = dir.join(BUNDLE_WEIGHTS_FILENAME);
    if !weights_path.is_file() {
        return Err(StanzaError::checkpoint(format!(
            "safetensors bundle '{}' is missing '{}'",
            dir.display(),
            BUNDLE_WEIGHTS_FILENAME
        )));
    }
    let mut ckpt = load_safetensors_file(&weights_path, options)?;
    ckpt.format = CheckpointFormat::SafetensorsBundle;

    let meta_path = dir.join(BUNDLE_METADATA_FILENAME);
    if meta_path.is_file() {
        ckpt.metadata = read_bundle_metadata(&meta_path)?;
    }

    let vocab_path = dir.join(BUNDLE_VOCAB_FILENAME);
    if vocab_path.is_file() {
        let vocab_text = fs::read_to_string(&vocab_path).map_err(|err| {
            StanzaError::io("read bundle vocab.json", Some(vocab_path.clone()), err)
        })?;
        let vocab = MultiVocab::from_json_str(&vocab_text)?;
        ckpt.vocab = Some(vocab);
    }

    Ok(ckpt)
}

fn read_bundle_metadata(path: &Path) -> Result<CheckpointMetadata> {
    let text = fs::read_to_string(path).map_err(|err| {
        StanzaError::io("read bundle metadata.json", Some(path.to_path_buf()), err)
    })?;
    let meta: CheckpointMetadata = infra_serde::from_json_str(&text)
        .map_err(|err| StanzaError::checkpoint(format!("invalid bundle metadata.json: {err}")))?;
    if meta.schema_version != CHECKPOINT_SCHEMA_VERSION {
        return Err(StanzaError::checkpoint(format!(
            "unsupported checkpoint schema_version {}, expected {CHECKPOINT_SCHEMA_VERSION}",
            meta.schema_version
        )));
    }
    Ok(meta)
}

fn decode_header_metadata(raw: &Option<HashMap<String, String>>) -> Result<CheckpointMetadata> {
    let Some(map) = raw else {
        return Ok(CheckpointMetadata::new());
    };
    if let Some(json_str) = map.get(META_KEY_METADATA_JSON) {
        let meta: CheckpointMetadata = infra_serde::from_json_str(json_str).map_err(|err| {
            StanzaError::checkpoint(format!("invalid safetensors __metadata__ JSON: {err}"))
        })?;
        if meta.schema_version != CHECKPOINT_SCHEMA_VERSION {
            return Err(StanzaError::checkpoint(format!(
                "unsupported checkpoint schema_version {}, expected {CHECKPOINT_SCHEMA_VERSION}",
                meta.schema_version
            )));
        }
        return Ok(meta);
    }

    let mut meta = CheckpointMetadata::new();
    if let Some(ver) = map.get(META_KEY_SCHEMA_VERSION) {
        let parsed = ver.parse::<u32>().map_err(|err| {
            StanzaError::checkpoint(format!("invalid stanza_schema_version '{ver}': {err}"))
        })?;
        if parsed != CHECKPOINT_SCHEMA_VERSION {
            return Err(StanzaError::checkpoint(format!(
                "unsupported checkpoint schema_version {parsed}, expected {CHECKPOINT_SCHEMA_VERSION}"
            )));
        }
        meta.schema_version = parsed;
    }
    if let Some(kind) = map.get(META_KEY_MODEL_KIND) {
        meta.model_kind = Some(kind.clone());
    }
    Ok(meta)
}
