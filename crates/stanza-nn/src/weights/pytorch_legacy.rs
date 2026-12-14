//! Non-executing whitelist-based PyTorch legacy sequential `.pt` container safe reader.
//!
//! Reads checkpoints written with `torch.save(..., _use_new_zipfile_serialization=False)`
//! (magic `0x1950a86a20f9469cfc6c`, protocol version `1001`) without executing Python Pickle bytecode
//! and strict resource limits.

// DD:DQ-118 — Consumes O-2 by implementing a non-executing whitelist reader for PyTorch legacy sequential .pt containers.
// DD:rej:pickle-execution — Refuses non-whitelisted global symbols, big-endian streams, and malformed storage headers with E403.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use stanza_resf_infra::{Result, StanzaError};

use crate::tensor::{Shape, Tensor};
use crate::weights::pickle_safe::{
    PickleObj, StorageSpec, TensorSpec, dict_key_to_string, extract_tensors_and_metadata,
    materialize_tensor_bytes, parse_whitelisted_pickle_stream,
};
use crate::weights::{
    Checkpoint, CheckpointFormat, CheckpointInspection, CheckpointLoadOptions, CheckpointMetadata,
    TensorInfo, finalize_loaded_tensor,
};

/// PyTorch legacy sequential container magic number (`0x1950a86a20f9469cfc6c`).
pub(crate) const LEGACY_MAGIC_NUMBER: i128 = 0x1950_a86a_20f9_469c_fc6c;

/// Little-endian 10-byte representation of `LEGACY_MAGIC_NUMBER` inside `LONG1`.
pub(crate) const LEGACY_MAGIC_LE_BYTES: [u8; 10] =
    [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];

/// Decimal ASCII representation of `LEGACY_MAGIC_NUMBER` used by Pickle protocol 0/1.
pub(crate) const LEGACY_MAGIC_ASCII: &[u8] = b"119547037146038801333356";

/// Required PyTorch legacy container protocol version (`1001`).
const LEGACY_PROTOCOL_VERSION: i64 = 1001;

/// Returns `true` when `header` starts with a PyTorch legacy sequential container magic pickle.
pub(crate) fn looks_like_pytorch_legacy(header: &[u8]) -> bool {
    let window_len = header.len().min(64);
    let window = &header[..window_len];
    let has_magic = window
        .windows(LEGACY_MAGIC_LE_BYTES.len())
        .any(|w| w == LEGACY_MAGIC_LE_BYTES)
        || window
            .windows(LEGACY_MAGIC_ASCII.len())
            .any(|w| w == LEGACY_MAGIC_ASCII);
    if !has_magic {
        return false;
    }
    matches!(header.first(), Some(0x80) | Some(b'L'))
}

#[derive(Debug, Clone, Copy)]
struct LegacyStorageLayout {
    header_offset: u64,
    num_elements: usize,
    byte_len: usize,
}

struct ParsedLegacyContainer {
    metadata: CheckpointMetadata,
    tensors: BTreeMap<String, TensorSpec>,
    storages: BTreeMap<String, LegacyStorageLayout>,
}

pub(crate) fn inspect_pytorch_legacy(
    path: &Path,
    options: &CheckpointLoadOptions,
) -> Result<CheckpointInspection> {
    let file = File::open(path).map_err(|err| {
        StanzaError::io(
            "open PyTorch legacy checkpoint",
            Some(path.to_path_buf()),
            err,
        )
    })?;
    let file_len = file
        .metadata()
        .map_err(|err| {
            StanzaError::io(
                "stat PyTorch legacy checkpoint",
                Some(path.to_path_buf()),
                err,
            )
        })?
        .len();
    let mut reader = BufReader::new(file);
    let parsed = parse_legacy_header(&mut reader, file_len, options)?;

    // Verify each 8-byte storage element-count header matches the Pickle declaration.
    for (key, layout) in &parsed.storages {
        verify_storage_numel_header(&mut reader, key, *layout)?;
    }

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
        format: CheckpointFormat::PyTorchLegacy,
        metadata: parsed.metadata,
        tensors,
    })
}

pub(crate) fn load_pytorch_legacy(
    path: &Path,
    options: &CheckpointLoadOptions,
) -> Result<Checkpoint> {
    let file = File::open(path).map_err(|err| {
        StanzaError::io(
            "open PyTorch legacy checkpoint",
            Some(path.to_path_buf()),
            err,
        )
    })?;
    let file_len = file
        .metadata()
        .map_err(|err| {
            StanzaError::io(
                "stat PyTorch legacy checkpoint",
                Some(path.to_path_buf()),
                err,
            )
        })?
        .len();
    let mut reader = BufReader::new(file);
    let parsed = parse_legacy_header(&mut reader, file_len, options)?;

    let mut loaded_storages: BTreeMap<String, Vec<u8>> = BTreeMap::new();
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

        let key = &spec.storage.key;
        if !loaded_storages.contains_key(key) {
            let layout = parsed.storages.get(key).copied().ok_or_else(|| {
                StanzaError::checkpoint(format!(
                    "missing legacy storage '{key}' in sequential checkpoint"
                ))
            })?;
            verify_storage_numel_header(&mut reader, key, layout)?;
            let mut buf = vec![0u8; layout.byte_len];
            reader.read_exact(&mut buf).map_err(|err| {
                StanzaError::checkpoint(format!("truncated legacy storage '{key}': {err}"))
            })?;
            loaded_storages.insert(key.clone(), buf);
        }

        let storage_bytes = loaded_storages.get(key).ok_or_else(|| {
            StanzaError::checkpoint(format!("missing loaded legacy storage '{key}'"))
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
        format: CheckpointFormat::PyTorchLegacy,
        metadata: parsed.metadata,
        tensors: loaded_tensors,
        vocab: None,
    })
}

fn parse_legacy_header(
    reader: &mut BufReader<File>,
    file_len: u64,
    options: &CheckpointLoadOptions,
) -> Result<ParsedLegacyContainer> {
    let mut remaining_pickle_budget = options.max_pickle_bytes();
    let max_depth = options.max_nesting_depth();
    let mut ignored_storages = Vec::new();

    // Pickle #0: magic number (0x1950a86a20f9469cfc6c)
    let (magic_obj, used) = parse_whitelisted_pickle_stream(
        reader,
        remaining_pickle_budget,
        max_depth,
        false,
        &mut ignored_storages,
    )?;
    remaining_pickle_budget = remaining_pickle_budget.saturating_sub(used);
    match magic_obj {
        PickleObj::BigInt(v) if v == LEGACY_MAGIC_NUMBER => {}
        _ => {
            return Err(StanzaError::checkpoint(
                "invalid PyTorch legacy checkpoint magic number",
            ));
        }
    }

    // Pickle #1: protocol version (must be 1001)
    let (proto_obj, used) = parse_whitelisted_pickle_stream(
        reader,
        remaining_pickle_budget,
        max_depth,
        false,
        &mut ignored_storages,
    )?;
    remaining_pickle_budget = remaining_pickle_budget.saturating_sub(used);
    match proto_obj {
        PickleObj::Int(LEGACY_PROTOCOL_VERSION) => {}
        other => {
            return Err(StanzaError::checkpoint(format!(
                "unsupported PyTorch legacy protocol version (expected {LEGACY_PROTOCOL_VERSION}, got {other:?})"
            )));
        }
    }

    // Pickle #2: sys_info dict (must declare little_endian == true)
    let (sys_info_obj, used) = parse_whitelisted_pickle_stream(
        reader,
        remaining_pickle_budget,
        max_depth,
        false,
        &mut ignored_storages,
    )?;
    remaining_pickle_budget = remaining_pickle_budget.saturating_sub(used);
    validate_sys_info_little_endian(&sys_info_obj)?;

    // Pickle #3: root checkpoint object (collects persistent storage declarations)
    let mut declared_list: Vec<StorageSpec> = Vec::new();
    let (root_obj, used) = parse_whitelisted_pickle_stream(
        reader,
        remaining_pickle_budget,
        max_depth,
        true,
        &mut declared_list,
    )?;
    remaining_pickle_budget = remaining_pickle_budget.saturating_sub(used);

    // Pickle #4: ordered storage_keys list
    let (keys_obj, _used) = parse_whitelisted_pickle_stream(
        reader,
        remaining_pickle_budget,
        max_depth,
        false,
        &mut ignored_storages,
    )?;
    let storage_keys = match keys_obj {
        PickleObj::List(items) => {
            let mut keys = Vec::with_capacity(items.len());
            for item in &items {
                keys.push(dict_key_to_string(item)?);
            }
            keys
        }
        _ => {
            return Err(StanzaError::checkpoint(
                "PyTorch legacy checkpoint storage_keys pickle must be a list",
            ));
        }
    };

    if storage_keys.len() > options.max_entries() {
        return Err(StanzaError::checkpoint(format!(
            "PyTorch legacy checkpoint declares {} storages, exceeding max_entries limit {}",
            storage_keys.len(),
            options.max_entries()
        )));
    }

    // Build declared storage byte-length map, verifying consistency for shared storage keys.
    let mut declared_map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for spec in &declared_list {
        let elem_size = spec.dtype.map_or(1, |dt| dt.size_in_bytes());
        let byte_len = spec.num_elements.checked_mul(elem_size).ok_or_else(|| {
            StanzaError::checkpoint(format!(
                "legacy storage '{}' byte length overflows usize",
                spec.key
            ))
        })?;
        if let Some(&(prev_elems, prev_bytes)) = declared_map.get(&spec.key) {
            if prev_elems != spec.num_elements || prev_bytes != byte_len {
                return Err(StanzaError::checkpoint(format!(
                    "legacy storage '{}' declared inconsistently ({prev_bytes} vs {byte_len} bytes)",
                    spec.key
                )));
            }
        } else {
            declared_map.insert(spec.key.clone(), (spec.num_elements, byte_len));
        }
    }

    // Compute and validate exact sequential byte offsets for every storage key.
    let mut offset = reader.stream_position().map_err(|err| {
        StanzaError::checkpoint(format!("failed to read legacy stream position: {err}"))
    })?;
    let mut storages = BTreeMap::new();
    let mut cumulative_storage_bytes: u64 = 0;

    for key in &storage_keys {
        if storages.contains_key(key) {
            return Err(StanzaError::checkpoint(format!(
                "duplicate storage key '{key}' in legacy storage_keys list"
            )));
        }
        let &(num_elements, byte_len) = declared_map.get(key).ok_or_else(|| {
            StanzaError::checkpoint(format!(
                "legacy storage key '{key}' is listed in storage_keys but never declared in object pickle"
            ))
        })?;
        cumulative_storage_bytes = cumulative_storage_bytes
            .checked_add(byte_len as u64)
            .ok_or_else(|| StanzaError::checkpoint("cumulative legacy storage size overflow"))?;
        if cumulative_storage_bytes > options.max_total_tensor_bytes() {
            return Err(StanzaError::checkpoint(format!(
                "legacy checkpoint storage payload exceeds max_total_tensor_bytes limit ({cumulative_storage_bytes} > {})",
                options.max_total_tensor_bytes()
            )));
        }
        let end = offset
            .checked_add(8)
            .and_then(|s| s.checked_add(byte_len as u64))
            .ok_or_else(|| StanzaError::checkpoint("legacy storage file offset overflow"))?;
        if end > file_len {
            return Err(StanzaError::checkpoint(format!(
                "legacy storage '{key}' ({byte_len} bytes) extends beyond end of file ({end} > {file_len})"
            )));
        }
        storages.insert(
            key.clone(),
            LegacyStorageLayout {
                header_offset: offset,
                num_elements,
                byte_len,
            },
        );
        offset = end;
    }

    let mut metadata = CheckpointMetadata::new();
    let mut tensors = BTreeMap::new();
    extract_tensors_and_metadata(
        &root_obj,
        options.top_level_key(),
        max_depth,
        &mut metadata,
        &mut tensors,
    )?;

    Ok(ParsedLegacyContainer {
        metadata,
        tensors,
        storages,
    })
}

fn validate_sys_info_little_endian(sys_info: &PickleObj) -> Result<()> {
    let PickleObj::Dict(pairs) = sys_info else {
        return Err(StanzaError::checkpoint(
            "PyTorch legacy checkpoint sys_info must be a dictionary",
        ));
    };
    let little = pairs.iter().find_map(|(k, v)| match k {
        PickleObj::String(name) if name == "little_endian" => Some(v),
        _ => None,
    });
    match little {
        Some(PickleObj::Bool(true)) => Ok(()),
        Some(PickleObj::Bool(false)) => Err(StanzaError::checkpoint(
            "unsupported big-endian PyTorch legacy checkpoint; only little-endian is supported",
        )),
        _ => Err(StanzaError::checkpoint(
            "PyTorch legacy checkpoint sys_info missing boolean 'little_endian' field",
        )),
    }
}

fn verify_storage_numel_header(
    reader: &mut BufReader<File>,
    key: &str,
    layout: LegacyStorageLayout,
) -> Result<()> {
    reader
        .seek(SeekFrom::Start(layout.header_offset))
        .map_err(|err| {
            StanzaError::checkpoint(format!("failed to seek to legacy storage '{key}': {err}"))
        })?;
    let mut raw = [0u8; 8];
    reader.read_exact(&mut raw).map_err(|err| {
        StanzaError::checkpoint(format!(
            "truncated element-count header for legacy storage '{key}': {err}"
        ))
    })?;
    let stored = i64::from_le_bytes(raw);
    let expected = i64::try_from(layout.num_elements).map_err(|_| {
        StanzaError::checkpoint(format!(
            "legacy storage '{key}' element count overflows i64"
        ))
    })?;
    if stored != expected {
        return Err(StanzaError::checkpoint(format!(
            "legacy storage '{key}' header declares {stored} elements, expected {expected}"
        )));
    }
    Ok(())
}
