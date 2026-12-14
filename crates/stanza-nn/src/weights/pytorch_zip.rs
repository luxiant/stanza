//! Non-executing whitelist-based PyTorch `.pt` ZIP archive safe reader.

// DD:DQ-108 — Parses modern PyTorch ZIP archives with Zip Slip guards, resource limits, and strict symbol whitelist.
// DD:rej:pickle-execution — Refuses any non-whitelisted Python global symbol immediately with E403.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Component, Path};

use stanza_resf_infra::{Result, StanzaError};
use zip::ZipArchive;

use crate::tensor::{Shape, Tensor};
use crate::weights::pickle_safe::{
    TensorSpec, extract_tensors_and_metadata, materialize_tensor_bytes, parse_whitelisted_pickle,
};
use crate::weights::{
    Checkpoint, CheckpointFormat, CheckpointInspection, CheckpointLoadOptions, CheckpointMetadata,
    TensorInfo, finalize_loaded_tensor,
};

struct ParsedPtArchive {
    root_prefix: String,
    metadata: CheckpointMetadata,
    tensors: BTreeMap<String, TensorSpec>,
}

pub(crate) fn inspect_pytorch_zip(
    path: &Path,
    options: &CheckpointLoadOptions,
) -> Result<CheckpointInspection> {
    let file = File::open(path).map_err(|err| {
        StanzaError::io("open PyTorch ZIP checkpoint", Some(path.to_path_buf()), err)
    })?;
    let mut archive = ZipArchive::new(BufReader::new(file))
        .map_err(|err| StanzaError::checkpoint(format!("invalid PyTorch ZIP archive: {err}")))?;

    let parsed = parse_archive_metadata(&mut archive, options)?;
    let mut tensors = BTreeMap::new();
    let mut total_bytes: u64 = 0;

    for (raw_name, spec) in parsed.tensors {
        let shape = Shape::new(spec.shape.clone());
        let elem_count = shape.checked_elem_count()?;
        let byte_len = elem_count
            .checked_mul(spec.dtype.size_in_bytes())
            .ok_or_else(|| {
                StanzaError::checkpoint(format!("tensor '{raw_name}' byte size overflow"))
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
        let mapped = options.map_key(&raw_name);
        if tensors.contains_key(&mapped) {
            return Err(StanzaError::checkpoint(format!(
                "key mapper produced duplicate tensor key '{mapped}'"
            )));
        }
        tensors.insert(
            mapped.clone(),
            TensorInfo {
                name: mapped,
                shape,
                dtype: spec.dtype,
                byte_len,
            },
        );
    }

    Ok(CheckpointInspection {
        format: CheckpointFormat::PytorchZip,
        metadata: parsed.metadata,
        tensors,
    })
}

pub(crate) fn load_pytorch_zip(path: &Path, options: &CheckpointLoadOptions) -> Result<Checkpoint> {
    let file = File::open(path).map_err(|err| {
        StanzaError::io("open PyTorch ZIP checkpoint", Some(path.to_path_buf()), err)
    })?;
    let mut archive = ZipArchive::new(BufReader::new(file))
        .map_err(|err| StanzaError::checkpoint(format!("invalid PyTorch ZIP archive: {err}")))?;

    let parsed = parse_archive_metadata(&mut archive, options)?;
    let mut loaded_storages: HashMap<String, Vec<u8>> = HashMap::new();
    let mut loaded_tensors = BTreeMap::new();
    let mut cumulative_bytes: u64 = 0;

    for (raw_name, spec) in parsed.tensors {
        let shape = Shape::new(spec.shape.clone());
        let elem_count = shape.checked_elem_count()?;
        let out_byte_len = elem_count
            .checked_mul(spec.dtype.size_in_bytes())
            .ok_or_else(|| {
                StanzaError::checkpoint(format!("tensor '{raw_name}' byte size overflow"))
            })?;
        cumulative_bytes = cumulative_bytes
            .checked_add(out_byte_len as u64)
            .ok_or_else(|| StanzaError::checkpoint("cumulative checkpoint tensor size overflow"))?;
        if cumulative_bytes > options.max_total_tensor_bytes() {
            return Err(StanzaError::checkpoint(format!(
                "checkpoint tensor payload exceeds max_total_tensor_bytes limit ({cumulative_bytes} > {})",
                options.max_total_tensor_bytes()
            )));
        }

        let entry_path = if parsed.root_prefix.is_empty() {
            format!("data/{}", spec.storage.key)
        } else {
            format!("{}/data/{}", parsed.root_prefix, spec.storage.key)
        };
        validate_safe_entry_name(&entry_path)?;

        if !loaded_storages.contains_key(&entry_path) {
            let max_storage_bytes = options.max_total_tensor_bytes();
            let raw = read_zip_entry_bounded(&mut archive, &entry_path, max_storage_bytes)?;
            loaded_storages.insert(entry_path.clone(), raw);
        }
        let storage_bytes = loaded_storages.get(&entry_path).ok_or_else(|| {
            StanzaError::checkpoint(format!("missing storage entry '{entry_path}' in archive"))
        })?;

        let contiguous_bytes = materialize_tensor_bytes(&raw_name, &spec, storage_bytes)?;
        let mapped = options.map_key(&raw_name);
        if loaded_tensors.contains_key(&mapped) {
            return Err(StanzaError::checkpoint(format!(
                "key mapper produced duplicate tensor key '{mapped}'"
            )));
        }
        let raw_tensor =
            Tensor::from_raw_bytes(&contiguous_bytes, shape, spec.dtype, options.device())?;
        let tensor = finalize_loaded_tensor(&mapped, raw_tensor, options)?;
        loaded_tensors.insert(mapped, tensor);
    }

    Ok(Checkpoint {
        format: CheckpointFormat::PytorchZip,
        metadata: parsed.metadata,
        tensors: loaded_tensors,
        vocab: None,
    })
}

fn parse_archive_metadata(
    archive: &mut ZipArchive<BufReader<File>>,
    options: &CheckpointLoadOptions,
) -> Result<ParsedPtArchive> {
    // DD:DQ-108 — Pre-scans every ZIP entry for Zip Slip, symlinks, and entry-count limits before reading.
    if archive.len() > options.max_entries() {
        return Err(StanzaError::checkpoint(format!(
            "PyTorch ZIP archive has {} entries, exceeding max_entries limit {}",
            archive.len(),
            options.max_entries()
        )));
    }

    let mut data_pkl_entries = Vec::new();
    let mut byteorder_entry: Option<String> = None;

    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            StanzaError::checkpoint(format!("failed to read ZIP entry #{idx}: {err}"))
        })?;
        let raw_name_bytes = entry.name_raw();
        let raw_name = std::str::from_utf8(raw_name_bytes).map_err(|_| {
            StanzaError::checkpoint(format!("ZIP entry #{idx} name is not valid UTF-8"))
        })?;
        let name = entry
            .name()
            .map_err(|err| {
                StanzaError::checkpoint(format!("ZIP entry #{idx} has invalid name: {err}"))
            })?
            .into_owned();
        validate_safe_entry_name(raw_name)?;
        validate_safe_entry_name(&name)?;
        if entry.enclosed_name().is_none() {
            return Err(StanzaError::checkpoint(format!(
                "ZIP entry '{name}' escapes archive boundary"
            )));
        }
        if entry.is_symlink() {
            return Err(StanzaError::checkpoint(format!(
                "ZIP entry '{name}' is a symbolic link, which is forbidden"
            )));
        }
        if let Some(mode) = entry.unix_mode() {
            let file_type = mode & 0o170000;
            if file_type != 0 && file_type != 0o100000 && file_type != 0o040000 {
                return Err(StanzaError::checkpoint(format!(
                    "ZIP entry '{name}' has forbidden special file mode {mode:#o}"
                )));
            }
        }
        if name == "data.pkl" || name.ends_with("/data.pkl") {
            if entry.size() > options.max_pickle_bytes() {
                return Err(StanzaError::checkpoint(format!(
                    "pickle entry '{name}' declares {} bytes, exceeding max_pickle_bytes {}",
                    entry.size(),
                    options.max_pickle_bytes()
                )));
            }
            data_pkl_entries.push(name.clone());
        }
        if name == "byteorder" || name.ends_with("/byteorder") {
            byteorder_entry = Some(name);
        }
    }

    if data_pkl_entries.len() != 1 {
        return Err(StanzaError::checkpoint(format!(
            "expected exactly one 'data.pkl' entry in PyTorch ZIP archive, found {}",
            data_pkl_entries.len()
        )));
    }
    let pkl_name = data_pkl_entries.remove(0);
    let root_prefix = pkl_name.strip_suffix("/data.pkl").unwrap_or("").to_string();

    if let Some(bo_name) = byteorder_entry {
        let bo_bytes = read_zip_entry_bounded(archive, &bo_name, 64)?;
        let bo_str = String::from_utf8_lossy(&bo_bytes);
        if bo_str.trim() != "little" {
            return Err(StanzaError::checkpoint(format!(
                "unsupported PyTorch checkpoint byteorder '{}'; only little-endian is supported",
                bo_str.trim()
            )));
        }
    }

    let pkl_bytes = read_zip_entry_bounded(archive, &pkl_name, options.max_pickle_bytes())?;
    let root_obj = parse_whitelisted_pickle(&pkl_bytes, options.max_nesting_depth())?;

    let mut metadata = CheckpointMetadata::new();
    let mut tensors = BTreeMap::new();
    extract_tensors_and_metadata(
        &root_obj,
        options.top_level_key(),
        options.max_nesting_depth(),
        &mut metadata,
        &mut tensors,
    )?;

    Ok(ParsedPtArchive {
        root_prefix,
        metadata,
        tensors,
    })
}

fn validate_safe_entry_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.contains('\0')
        || name.contains('\\')
        || name.starts_with('/')
        || name.as_bytes().get(1) == Some(&b':')
    {
        return Err(StanzaError::checkpoint(format!(
            "unsafe ZIP entry path '{name}'"
        )));
    }
    for comp in Path::new(name).components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(StanzaError::checkpoint(format!(
                    "ZIP entry '{name}' contains forbidden path traversal component"
                )));
            }
        }
    }
    Ok(())
}

fn read_zip_entry_bounded(
    archive: &mut ZipArchive<BufReader<File>>,
    entry_name: &str,
    max_bytes: u64,
) -> Result<Vec<u8>> {
    let entry = archive.by_name(entry_name).map_err(|err| {
        StanzaError::checkpoint(format!(
            "missing or unreadable ZIP entry '{entry_name}': {err}"
        ))
    })?;
    let limit = max_bytes.saturating_add(1);
    let mut limited = entry.take(limit);
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf).map_err(|err| {
        StanzaError::checkpoint(format!(
            "failed to decompress ZIP entry '{entry_name}': {err}"
        ))
    })?;
    if (buf.len() as u64) > max_bytes {
        return Err(StanzaError::checkpoint(format!(
            "ZIP entry '{entry_name}' exceeded byte limit of {max_bytes} bytes"
        )));
    }
    Ok(buf)
}
