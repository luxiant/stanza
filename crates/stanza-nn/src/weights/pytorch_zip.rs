//! Non-executing whitelist-based PyTorch `.pt` ZIP archive safe reader.

// DD:DQ-108 — Parses modern PyTorch ZIP archives with Zip Slip guards, resource limits, and strict symbol whitelist.
// DD:rej:pickle-execution — Refuses any non-whitelisted Python global symbol immediately with E403.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::{Component, Path};

use stanza_infra::{Result, StanzaError};
use zip::ZipArchive;

use crate::device::DType;
use crate::tensor::{Shape, Tensor};
use crate::weights::{
    Checkpoint, CheckpointFormat, CheckpointInspection, CheckpointLoadOptions, CheckpointMetadata,
    CheckpointValue, TensorInfo, finalize_loaded_tensor,
};

const STANZA_CANDIDATE_WEIGHT_KEYS: [&str; 4] =
    ["model", "state_dict", "model_state_dict", "params"];

#[derive(Debug, Clone)]
struct StorageSpec {
    dtype: Option<DType>,
    key: String,
    num_elements: usize,
}

#[derive(Debug, Clone)]
struct TensorSpec {
    storage: StorageSpec,
    storage_offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
    dtype: DType,
}

#[derive(Debug, Clone)]
enum PickleObj {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
    Tuple(Vec<PickleObj>),
    List(Vec<PickleObj>),
    Dict(Vec<(PickleObj, PickleObj)>),
    Global { module: String, name: String },
    Storage(StorageSpec),
    Tensor(TensorSpec),
    Mark,
}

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

fn is_whitelisted_global(module: &str, name: &str) -> bool {
    matches!(
        (module, name),
        (
            "torch._utils",
            "_rebuild_tensor"
                | "_rebuild_tensor_v2"
                | "_rebuild_tensor_v3"
                | "_rebuild_parameter"
                | "_rebuild_parameter_with_state"
        ) | ("torch._tensor", "_rebuild_from_type_v2")
            | (
                "torch",
                "FloatStorage"
                    | "DoubleStorage"
                    | "HalfStorage"
                    | "BFloat16Storage"
                    | "LongStorage"
                    | "IntStorage"
                    | "ShortStorage"
                    | "CharStorage"
                    | "ByteStorage"
                    | "BoolStorage"
                    | "UntypedStorage"
                    | "Size"
                    | "float32"
                    | "float64"
                    | "float16"
                    | "bfloat16"
                    | "int64"
                    | "uint8"
                    | "uint32"
            )
            | ("torch.storage", "_TypedStorage")
            | ("collections", "OrderedDict")
            | ("builtins" | "__builtin__", "set" | "frozenset")
    )
}

fn storage_class_to_dtype(class_name: &str) -> Result<Option<DType>> {
    match class_name {
        "FloatStorage" => Ok(Some(DType::F32)),
        "DoubleStorage" => Ok(Some(DType::F64)),
        "HalfStorage" => Ok(Some(DType::F16)),
        "BFloat16Storage" => Ok(Some(DType::BF16)),
        "LongStorage" => Ok(Some(DType::I64)),
        "ByteStorage" => Ok(Some(DType::U8)),
        "UntypedStorage" => Ok(None),
        other => Err(StanzaError::checkpoint(format!(
            "unsupported PyTorch storage class '{other}'"
        ))),
    }
}

fn torch_dtype_name_to_dtype(name: &str) -> Result<DType> {
    match name {
        "float32" => Ok(DType::F32),
        "float64" => Ok(DType::F64),
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        "int64" => Ok(DType::I64),
        "uint32" => Ok(DType::U32),
        "uint8" => Ok(DType::U8),
        other => Err(StanzaError::checkpoint(format!(
            "unsupported PyTorch tensor dtype '{other}'"
        ))),
    }
}

fn parse_whitelisted_pickle(bytes: &[u8], max_nesting_depth: usize) -> Result<PickleObj> {
    // DD:rej:pickle-execution — Interprets only pure data literals and whitelisted tensor rebuild descriptors.
    let mut cursor = Cursor::new(bytes);
    let mut stack: Vec<PickleObj> = Vec::with_capacity(256);
    let mut memo: HashMap<u32, PickleObj> = HashMap::new();
    let mut next_memo_id: u32 = 0;

    loop {
        let op = read_u8(&mut cursor)?;
        match op {
            // PROTO (protocol 2..=5)
            0x80 => {
                let proto = read_u8(&mut cursor)?;
                if proto > 5 {
                    return Err(StanzaError::checkpoint(format!(
                        "unsupported pickle protocol version {proto}"
                    )));
                }
            }
            // FRAME (protocol 4 framing hint: 8-byte little-endian length)
            0x95 => {
                let _frame_len = read_u64_le(&mut cursor)?;
            }
            // STOP
            b'.' => {
                let root = pop_stack(&mut stack)?;
                check_nesting_depth(&root, 0, max_nesting_depth)?;
                return Ok(root);
            }
            // MARK
            b'(' => stack.push(PickleObj::Mark),
            // POP
            b'0' => {
                pop_stack(&mut stack)?;
            }
            // POP_MARK
            b'1' => {
                pop_to_mark(&mut stack)?;
            }
            // DUP
            b'2' => {
                let top = stack
                    .last()
                    .ok_or_else(|| StanzaError::checkpoint("pickle stack underflow on DUP"))?
                    .clone();
                stack.push(top);
            }
            // NONE
            b'N' => stack.push(PickleObj::None),
            // NEWTRUE / NEWFALSE
            0x88 => stack.push(PickleObj::Bool(true)),
            0x89 => stack.push(PickleObj::Bool(false)),
            // BININT1 / BININT2 / BININT
            b'K' => stack.push(PickleObj::Int(read_u8(&mut cursor)? as i64)),
            b'M' => stack.push(PickleObj::Int(read_u16_le(&mut cursor)? as i64)),
            b'J' => stack.push(PickleObj::Int(read_i32_le(&mut cursor)? as i64)),
            // LONG1 / LONG4
            0x8a => {
                let n = read_u8(&mut cursor)? as usize;
                let v = read_signed_le_int(&mut cursor, n)?;
                stack.push(PickleObj::Int(v));
            }
            0x8b => {
                let n = read_i32_le(&mut cursor)?;
                if n < 0 {
                    return Err(StanzaError::checkpoint("negative length in pickle LONG4"));
                }
                let v = read_signed_le_int(&mut cursor, n as usize)?;
                stack.push(PickleObj::Int(v));
            }
            // INT (protocol 0 ASCII)
            b'I' => {
                let line = read_line_utf8(&mut cursor)?;
                if line == "01" {
                    stack.push(PickleObj::Bool(true));
                } else if line == "00" {
                    stack.push(PickleObj::Bool(false));
                } else {
                    let v = line.parse::<i64>().map_err(|err| {
                        StanzaError::checkpoint(format!("invalid pickle INT '{line}': {err}"))
                    })?;
                    stack.push(PickleObj::Int(v));
                }
            }
            // FLOAT (protocol 0 ASCII)
            b'F' => {
                let line = read_line_utf8(&mut cursor)?;
                let v = line.parse::<f64>().map_err(|err| {
                    StanzaError::checkpoint(format!("invalid pickle FLOAT '{line}': {err}"))
                })?;
                stack.push(PickleObj::Float(v));
            }
            // BINFLOAT (IEEE-754 big-endian f64)
            b'G' => {
                let mut raw = [0u8; 8];
                read_exact_bytes(&mut cursor, &mut raw)?;
                stack.push(PickleObj::Float(f64::from_be_bytes(raw)));
            }
            // SHORT_BINUNICODE / BINUNICODE / BINUNICODE8
            0x8c => {
                let len = read_u8(&mut cursor)? as usize;
                stack.push(PickleObj::String(read_utf8_len(&mut cursor, len)?));
            }
            b'X' => {
                let len = read_u32_le(&mut cursor)? as usize;
                stack.push(PickleObj::String(read_utf8_len(&mut cursor, len)?));
            }
            0x8d => {
                let len = read_u64_le(&mut cursor)? as usize;
                stack.push(PickleObj::String(read_utf8_len(&mut cursor, len)?));
            }
            // SHORT_BINSTRING / BINSTRING
            b'U' => {
                let len = read_u8(&mut cursor)? as usize;
                stack.push(PickleObj::String(read_utf8_len(&mut cursor, len)?));
            }
            b'T' => {
                let len = read_i32_le(&mut cursor)?;
                if len < 0 {
                    return Err(StanzaError::checkpoint("negative BINSTRING length"));
                }
                stack.push(PickleObj::String(read_utf8_len(&mut cursor, len as usize)?));
            }
            // SHORT_BINBYTES / BINBYTES / BINBYTES8
            b'C' => {
                let len = read_u8(&mut cursor)? as usize;
                stack.push(PickleObj::Bytes(read_bytes_len(&mut cursor, len)?));
            }
            b'B' => {
                let len = read_u32_le(&mut cursor)? as usize;
                stack.push(PickleObj::Bytes(read_bytes_len(&mut cursor, len)?));
            }
            0x8e => {
                let len = read_u64_le(&mut cursor)? as usize;
                stack.push(PickleObj::Bytes(read_bytes_len(&mut cursor, len)?));
            }
            // EMPTY_TUPLE / TUPLE / TUPLE1 / TUPLE2 / TUPLE3
            b')' => stack.push(PickleObj::Tuple(Vec::new())),
            b't' => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(PickleObj::Tuple(items));
            }
            0x85 => {
                let a = pop_stack(&mut stack)?;
                stack.push(PickleObj::Tuple(vec![a]));
            }
            0x86 => {
                let b = pop_stack(&mut stack)?;
                let a = pop_stack(&mut stack)?;
                stack.push(PickleObj::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = pop_stack(&mut stack)?;
                let b = pop_stack(&mut stack)?;
                let a = pop_stack(&mut stack)?;
                stack.push(PickleObj::Tuple(vec![a, b, c]));
            }
            // EMPTY_LIST / LIST / APPEND / APPENDS
            b']' => stack.push(PickleObj::List(Vec::new())),
            b'l' => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(PickleObj::List(items));
            }
            b'a' => {
                let val = pop_stack(&mut stack)?;
                match stack.last_mut() {
                    Some(PickleObj::List(list)) => list.push(val),
                    _ => {
                        return Err(StanzaError::checkpoint(
                            "pickle APPEND target is not a list",
                        ));
                    }
                }
            }
            b'e' => {
                let items = pop_to_mark(&mut stack)?;
                match stack.last_mut() {
                    Some(PickleObj::List(list)) => list.extend(items),
                    _ => {
                        return Err(StanzaError::checkpoint(
                            "pickle APPENDS target is not a list",
                        ));
                    }
                }
            }
            // EMPTY_SET / ADDITEMS / FROZENSET (represented as List)
            0x8f => stack.push(PickleObj::List(Vec::new())),
            0x90 => {
                let items = pop_to_mark(&mut stack)?;
                match stack.last_mut() {
                    Some(PickleObj::List(list)) => list.extend(items),
                    _ => {
                        return Err(StanzaError::checkpoint(
                            "pickle ADDITEMS target is not a set",
                        ));
                    }
                }
            }
            0x91 => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(PickleObj::List(items));
            }
            // EMPTY_DICT / DICT / SETITEM / SETITEMS
            b'}' => stack.push(PickleObj::Dict(Vec::new())),
            b'd' => {
                let items = pop_to_mark(&mut stack)?;
                let pairs = items_to_pairs(items)?;
                stack.push(PickleObj::Dict(pairs));
            }
            b's' => {
                let val = pop_stack(&mut stack)?;
                let key = pop_stack(&mut stack)?;
                match stack.last_mut() {
                    Some(PickleObj::Dict(dict)) => dict.push((key, val)),
                    _ => {
                        return Err(StanzaError::checkpoint(
                            "pickle SETITEM target is not a dict",
                        ));
                    }
                }
            }
            b'u' => {
                let items = pop_to_mark(&mut stack)?;
                let pairs = items_to_pairs(items)?;
                match stack.last_mut() {
                    Some(PickleObj::Dict(dict)) => dict.extend(pairs),
                    _ => {
                        return Err(StanzaError::checkpoint(
                            "pickle SETITEMS target is not a dict",
                        ));
                    }
                }
            }
            // Memo operations: BINPUT / LONG_BINPUT / MEMOIZE / BINGET / LONG_BINGET / PUT / GET
            b'q' => {
                let id = read_u8(&mut cursor)? as u32;
                memo_put(&stack, &mut memo, id)?;
            }
            b'r' => {
                let id = read_u32_le(&mut cursor)?;
                memo_put(&stack, &mut memo, id)?;
            }
            0x94 => {
                let id = next_memo_id;
                next_memo_id = next_memo_id
                    .checked_add(1)
                    .ok_or_else(|| StanzaError::checkpoint("pickle memo counter overflow"))?;
                memo_put(&stack, &mut memo, id)?;
            }
            b'p' => {
                let id_str = read_line_utf8(&mut cursor)?;
                let id = id_str.parse::<u32>().map_err(|err| {
                    StanzaError::checkpoint(format!("invalid pickle PUT id '{id_str}': {err}"))
                })?;
                memo_put(&stack, &mut memo, id)?;
            }
            b'h' => {
                let id = read_u8(&mut cursor)? as u32;
                stack.push(memo_get(&memo, id)?);
            }
            b'j' => {
                let id = read_u32_le(&mut cursor)?;
                stack.push(memo_get(&memo, id)?);
            }
            b'g' => {
                let id_str = read_line_utf8(&mut cursor)?;
                let id = id_str.parse::<u32>().map_err(|err| {
                    StanzaError::checkpoint(format!("invalid pickle GET id '{id_str}': {err}"))
                })?;
                stack.push(memo_get(&memo, id)?);
            }
            // GLOBAL / STACK_GLOBAL — STRICT WHITELIST CHECK
            b'c' => {
                let module = read_line_utf8(&mut cursor)?;
                let name = read_line_utf8(&mut cursor)?;
                if !is_whitelisted_global(&module, &name) {
                    return Err(StanzaError::checkpoint(format!(
                        "disallowed pickle global symbol '{module}.{name}'"
                    )));
                }
                stack.push(PickleObj::Global { module, name });
            }
            0x93 => {
                let name_obj = pop_stack(&mut stack)?;
                let module_obj = pop_stack(&mut stack)?;
                let (module, name) = match (module_obj, name_obj) {
                    (PickleObj::String(m), PickleObj::String(n)) => (m, n),
                    _ => {
                        return Err(StanzaError::checkpoint(
                            "STACK_GLOBAL requires string module and symbol names",
                        ));
                    }
                };
                if !is_whitelisted_global(&module, &name) {
                    return Err(StanzaError::checkpoint(format!(
                        "disallowed pickle global symbol '{module}.{name}'"
                    )));
                }
                stack.push(PickleObj::Global { module, name });
            }
            // BINPERSID — PyTorch persistent storage descriptor
            b'Q' => {
                let pid = pop_stack(&mut stack)?;
                let storage = decode_persistent_storage(pid)?;
                stack.push(PickleObj::Storage(storage));
            }
            // REDUCE / NEWOBJ / NEWOBJ_EX
            b'R' | 0x81 => {
                let args = pop_stack(&mut stack)?;
                let callable = pop_stack(&mut stack)?;
                let reduced = apply_whitelisted_reduce(callable, args)?;
                stack.push(reduced);
            }
            0x92 => {
                let _kwargs = pop_stack(&mut stack)?;
                let args = pop_stack(&mut stack)?;
                let callable = pop_stack(&mut stack)?;
                let reduced = apply_whitelisted_reduce(callable, args)?;
                stack.push(reduced);
            }
            // BUILD
            b'b' => {
                let state = pop_stack(&mut stack)?;
                let target = pop_stack(&mut stack)?;
                let built = apply_build(target, state)?;
                stack.push(built);
            }
            other => {
                return Err(StanzaError::checkpoint(format!(
                    "unsupported or forbidden pickle opcode 0x{other:02x}"
                )));
            }
        }
    }
}

fn decode_persistent_storage(pid: PickleObj) -> Result<StorageSpec> {
    let PickleObj::Tuple(mut items) = pid else {
        return Err(StanzaError::checkpoint(
            "PyTorch persistent id must be a tuple",
        ));
    };
    if items.len() < 5 {
        return Err(StanzaError::checkpoint(format!(
            "PyTorch persistent storage tuple expected >= 5 fields, got {}",
            items.len()
        )));
    }
    let tag = match &items[0] {
        PickleObj::String(s) => s.as_str(),
        _ => {
            return Err(StanzaError::checkpoint(
                "PyTorch persistent storage tag must be a string",
            ));
        }
    };
    if tag != "storage" {
        return Err(StanzaError::checkpoint(format!(
            "unsupported PyTorch persistent id tag '{tag}'"
        )));
    }
    let dtype = match &items[1] {
        PickleObj::Global { module, name } if module == "torch" => storage_class_to_dtype(name)?,
        _ => {
            return Err(StanzaError::checkpoint(
                "PyTorch persistent storage missing valid torch storage class",
            ));
        }
    };
    let key = match std::mem::replace(&mut items[2], PickleObj::None) {
        PickleObj::String(k) => k,
        PickleObj::Int(i) => i.to_string(),
        _ => {
            return Err(StanzaError::checkpoint(
                "PyTorch persistent storage key must be string or int",
            ));
        }
    };
    let num_elements = match &items[4] {
        PickleObj::Int(n) if *n >= 0 => *n as usize,
        _ => {
            return Err(StanzaError::checkpoint(
                "PyTorch persistent storage size must be a non-negative integer",
            ));
        }
    };
    Ok(StorageSpec {
        dtype,
        key,
        num_elements,
    })
}

fn apply_whitelisted_reduce(callable: PickleObj, args: PickleObj) -> Result<PickleObj> {
    let PickleObj::Global { module, name } = callable else {
        return Err(StanzaError::checkpoint(
            "pickle REDUCE target must be a whitelisted global symbol",
        ));
    };
    if !is_whitelisted_global(&module, &name) {
        return Err(StanzaError::checkpoint(format!(
            "disallowed pickle REDUCE callable '{module}.{name}'"
        )));
    }
    match (module.as_str(), name.as_str()) {
        ("collections", "OrderedDict") => decode_ordered_dict(args),
        ("builtins" | "__builtin__", "set" | "frozenset") => decode_set_arg(args),
        ("torch", "Size") => decode_size_arg(args),
        ("torch._utils", "_rebuild_tensor") => decode_rebuild_tensor(args, false, false),
        ("torch._utils", "_rebuild_tensor_v2") => decode_rebuild_tensor(args, true, false),
        ("torch._utils", "_rebuild_tensor_v3") => decode_rebuild_tensor(args, true, true),
        ("torch._utils", "_rebuild_parameter" | "_rebuild_parameter_with_state") => {
            let PickleObj::Tuple(mut items) = args else {
                return Err(StanzaError::checkpoint(
                    "_rebuild_parameter expects tuple arguments",
                ));
            };
            if items.is_empty() {
                return Err(StanzaError::checkpoint(
                    "_rebuild_parameter expects at least 1 argument",
                ));
            }
            Ok(items.remove(0))
        }
        ("torch._tensor", "_rebuild_from_type_v2") => {
            let PickleObj::Tuple(mut items) = args else {
                return Err(StanzaError::checkpoint(
                    "_rebuild_from_type_v2 expects tuple arguments",
                ));
            };
            if items.len() < 3 {
                return Err(StanzaError::checkpoint(
                    "_rebuild_from_type_v2 expects at least 3 arguments",
                ));
            }
            let inner_args = std::mem::replace(&mut items[2], PickleObj::None);
            let inner_fn = std::mem::replace(&mut items[0], PickleObj::None);
            apply_whitelisted_reduce(inner_fn, inner_args)
        }
        other => Err(StanzaError::checkpoint(format!(
            "unsupported whitelisted callable '{}.{}' in REDUCE",
            other.0, other.1
        ))),
    }
}

fn apply_build(target: PickleObj, state: PickleObj) -> Result<PickleObj> {
    match (target, state) {
        (PickleObj::Dict(mut base), PickleObj::Dict(extra)) => {
            base.extend(extra);
            Ok(PickleObj::Dict(base))
        }
        (PickleObj::Dict(base), PickleObj::None) => Ok(PickleObj::Dict(base)),
        (PickleObj::Tensor(spec), PickleObj::Dict(_) | PickleObj::None | PickleObj::Tuple(_)) => {
            Ok(PickleObj::Tensor(spec))
        }
        _ => Err(StanzaError::checkpoint(
            "unsupported pickle BUILD target or state",
        )),
    }
}

fn decode_ordered_dict(args: PickleObj) -> Result<PickleObj> {
    let PickleObj::Tuple(mut items) = args else {
        return Err(StanzaError::checkpoint("OrderedDict expects tuple args"));
    };
    if items.is_empty() {
        return Ok(PickleObj::Dict(Vec::new()));
    }
    if items.len() != 1 {
        return Err(StanzaError::checkpoint(
            "OrderedDict expects at most 1 argument",
        ));
    }
    match items.remove(0) {
        PickleObj::List(pairs) | PickleObj::Tuple(pairs) => {
            let mut out = Vec::with_capacity(pairs.len());
            for pair in pairs {
                match pair {
                    PickleObj::Tuple(mut kv) | PickleObj::List(mut kv) if kv.len() == 2 => {
                        let v = kv
                            .pop()
                            .ok_or_else(|| StanzaError::checkpoint("malformed OrderedDict pair"))?;
                        let k = kv
                            .pop()
                            .ok_or_else(|| StanzaError::checkpoint("malformed OrderedDict pair"))?;
                        out.push((k, v));
                    }
                    _ => {
                        return Err(StanzaError::checkpoint(
                            "OrderedDict items must be 2-element pairs",
                        ));
                    }
                }
            }
            Ok(PickleObj::Dict(out))
        }
        PickleObj::Dict(pairs) => Ok(PickleObj::Dict(pairs)),
        _ => Err(StanzaError::checkpoint(
            "OrderedDict argument must be a sequence of pairs or dict",
        )),
    }
}

fn decode_set_arg(args: PickleObj) -> Result<PickleObj> {
    let PickleObj::Tuple(mut items) = args else {
        return Err(StanzaError::checkpoint("set expects tuple args"));
    };
    if items.is_empty() {
        return Ok(PickleObj::List(Vec::new()));
    }
    match items.remove(0) {
        PickleObj::List(seq) | PickleObj::Tuple(seq) => Ok(PickleObj::List(seq)),
        _ => Err(StanzaError::checkpoint(
            "set argument must be list or tuple",
        )),
    }
}

fn decode_size_arg(args: PickleObj) -> Result<PickleObj> {
    let PickleObj::Tuple(mut items) = args else {
        return Err(StanzaError::checkpoint("torch.Size expects tuple args"));
    };
    if items.len() == 1 {
        match items.remove(0) {
            PickleObj::List(seq) | PickleObj::Tuple(seq) => Ok(PickleObj::Tuple(seq)),
            _ => Err(StanzaError::checkpoint(
                "torch.Size argument must be sequence of ints",
            )),
        }
    } else {
        Ok(PickleObj::Tuple(items))
    }
}

fn decode_rebuild_tensor(args: PickleObj, is_v2_plus: bool, is_v3: bool) -> Result<PickleObj> {
    let PickleObj::Tuple(mut fields) = args else {
        return Err(StanzaError::checkpoint(
            "tensor rebuild expects a tuple of arguments",
        ));
    };
    let min_arity = if is_v3 {
        7
    } else if is_v2_plus {
        6
    } else {
        4
    };
    if fields.len() < min_arity {
        return Err(StanzaError::checkpoint(format!(
            "tensor rebuild expected at least {min_arity} arguments, got {}",
            fields.len()
        )));
    }
    let storage = match std::mem::replace(&mut fields[0], PickleObj::None) {
        PickleObj::Storage(s) => s,
        _ => {
            return Err(StanzaError::checkpoint(
                "tensor rebuild first argument must be persistent storage",
            ));
        }
    };
    let storage_offset = match &fields[1] {
        PickleObj::Int(n) if *n >= 0 => *n as usize,
        _ => {
            return Err(StanzaError::checkpoint(
                "tensor storage_offset must be a non-negative integer",
            ));
        }
    };
    let shape = parse_usize_seq(&fields[2], "shape")?;
    let stride = parse_usize_seq(&fields[3], "stride")?;
    if shape.len() != stride.len() {
        return Err(StanzaError::checkpoint(format!(
            "tensor shape rank {} does not match stride rank {}",
            shape.len(),
            stride.len()
        )));
    }
    let dtype = if is_v3 {
        match &fields[6] {
            PickleObj::Global { module, name } if module == "torch" => {
                torch_dtype_name_to_dtype(name)?
            }
            _ => {
                return Err(StanzaError::checkpoint(
                    "_rebuild_tensor_v3 requires a torch dtype descriptor",
                ));
            }
        }
    } else {
        storage.dtype.ok_or_else(|| {
            StanzaError::checkpoint(
                "untyped PyTorch storage requires explicit dtype via _rebuild_tensor_v3",
            )
        })?
    };

    Ok(PickleObj::Tensor(TensorSpec {
        storage,
        storage_offset,
        shape,
        stride,
        dtype,
    }))
}

fn parse_usize_seq(obj: &PickleObj, label: &str) -> Result<Vec<usize>> {
    let items = match obj {
        PickleObj::Tuple(v) | PickleObj::List(v) => v,
        _ => {
            return Err(StanzaError::checkpoint(format!(
                "tensor {label} must be a tuple or list"
            )));
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            PickleObj::Int(n) if *n >= 0 => out.push(*n as usize),
            _ => {
                return Err(StanzaError::checkpoint(format!(
                    "tensor {label} contains invalid dimension"
                )));
            }
        }
    }
    Ok(out)
}

fn check_nesting_depth(obj: &PickleObj, depth: usize, max_depth: usize) -> Result<()> {
    if depth > max_depth {
        return Err(StanzaError::checkpoint(format!(
            "pickle container nesting depth exceeded limit ({max_depth})"
        )));
    }
    match obj {
        PickleObj::Tuple(items) | PickleObj::List(items) => {
            for item in items {
                check_nesting_depth(item, depth + 1, max_depth)?;
            }
        }
        PickleObj::Dict(pairs) => {
            for (k, v) in pairs {
                check_nesting_depth(k, depth + 1, max_depth)?;
                check_nesting_depth(v, depth + 1, max_depth)?;
            }
        }
        PickleObj::None
        | PickleObj::Bool(_)
        | PickleObj::Int(_)
        | PickleObj::Float(_)
        | PickleObj::String(_)
        | PickleObj::Bytes(_)
        | PickleObj::Global { .. }
        | PickleObj::Storage(_)
        | PickleObj::Tensor(_)
        | PickleObj::Mark => {}
    }
    Ok(())
}

fn extract_tensors_and_metadata(
    root: &PickleObj,
    top_level_key: Option<&str>,
    max_depth: usize,
    metadata: &mut CheckpointMetadata,
    tensors: &mut BTreeMap<String, TensorSpec>,
) -> Result<()> {
    let PickleObj::Dict(root_pairs) = root else {
        return Err(StanzaError::checkpoint(
            "PyTorch checkpoint root object must be a dictionary",
        ));
    };

    if let Some(explicit_key) = top_level_key {
        let mut found = false;
        for (k, v) in root_pairs {
            let key_str = dict_key_to_string(k)?;
            if key_str == explicit_key {
                collect_tensors_from_obj("", v, tensors, 0, max_depth)?;
                found = true;
            } else {
                store_metadata_entry(&key_str, v, metadata, max_depth)?;
            }
        }
        if !found {
            return Err(StanzaError::checkpoint(format!(
                "top-level key '{explicit_key}' not found in PyTorch checkpoint"
            )));
        }
        return Ok(());
    }

    // Auto-detect Stanza's standard top-level weight dict keys when present.
    let weight_key = STANZA_CANDIDATE_WEIGHT_KEYS.iter().copied().find(|cand| {
        root_pairs
            .iter()
            .any(|(k, v)| matches!(k, PickleObj::String(s) if s == cand) && contains_any_tensor(v))
    });

    if let Some(chosen) = weight_key {
        for (k, v) in root_pairs {
            let key_str = dict_key_to_string(k)?;
            if key_str == chosen {
                collect_tensors_from_obj("", v, tensors, 0, max_depth)?;
            } else {
                store_metadata_entry(&key_str, v, metadata, max_depth)?;
            }
        }
    } else {
        // Direct state_dict or pretrain checkpoint (`{"emb": <tensor>, "vocab": ...}`).
        for (k, v) in root_pairs {
            let key_str = dict_key_to_string(k)?;
            if contains_any_tensor(v) {
                collect_tensors_from_obj(&key_str, v, tensors, 0, max_depth)?;
            } else {
                store_metadata_entry(&key_str, v, metadata, max_depth)?;
            }
        }
    }

    Ok(())
}

fn contains_any_tensor(obj: &PickleObj) -> bool {
    match obj {
        PickleObj::Tensor(_) => true,
        PickleObj::Dict(pairs) => pairs.iter().any(|(_, v)| contains_any_tensor(v)),
        PickleObj::List(items) | PickleObj::Tuple(items) => items.iter().any(contains_any_tensor),
        _ => false,
    }
}

fn collect_tensors_from_obj(
    prefix: &str,
    obj: &PickleObj,
    out: &mut BTreeMap<String, TensorSpec>,
    depth: usize,
    max_depth: usize,
) -> Result<()> {
    if depth > max_depth {
        return Err(StanzaError::checkpoint(format!(
            "tensor dictionary nesting exceeded limit ({max_depth})"
        )));
    }
    match obj {
        PickleObj::Tensor(spec) => {
            if prefix.is_empty() {
                return Err(StanzaError::checkpoint("unnamed tensor at checkpoint root"));
            }
            out.insert(prefix.to_string(), spec.clone());
        }
        PickleObj::Dict(pairs) => {
            for (k, v) in pairs {
                let seg = dict_key_to_string(k)?;
                let full = if prefix.is_empty() {
                    seg
                } else {
                    format!("{prefix}.{seg}")
                };
                if contains_any_tensor(v) {
                    collect_tensors_from_obj(&full, v, out, depth + 1, max_depth)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn store_metadata_entry(
    key: &str,
    obj: &PickleObj,
    metadata: &mut CheckpointMetadata,
    max_depth: usize,
) -> Result<()> {
    let converted = pickle_to_checkpoint_value(obj, 0, max_depth)?;
    if key == "config" || key == "args" {
        if let CheckpointValue::Map(map) = converted {
            for (ck, cv) in map {
                metadata.config.insert(ck, cv);
            }
        } else {
            metadata.extras.insert(key.to_string(), converted);
        }
    } else {
        metadata.extras.insert(key.to_string(), converted);
    }
    Ok(())
}

fn pickle_to_checkpoint_value(
    obj: &PickleObj,
    depth: usize,
    max_depth: usize,
) -> Result<CheckpointValue> {
    if depth > max_depth {
        return Err(StanzaError::checkpoint(format!(
            "metadata nesting depth exceeded limit ({max_depth})"
        )));
    }
    match obj {
        PickleObj::None => Ok(CheckpointValue::Null),
        PickleObj::Bool(b) => Ok(CheckpointValue::Bool(*b)),
        PickleObj::Int(i) => Ok(CheckpointValue::Int(*i)),
        PickleObj::Float(f) => Ok(CheckpointValue::Float(*f)),
        PickleObj::String(s) => Ok(CheckpointValue::String(s.clone())),
        PickleObj::Bytes(b) => Ok(CheckpointValue::Bytes(b.clone())),
        PickleObj::Tuple(items) | PickleObj::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(pickle_to_checkpoint_value(item, depth + 1, max_depth)?);
            }
            Ok(CheckpointValue::List(out))
        }
        PickleObj::Dict(pairs) => {
            let mut map = BTreeMap::new();
            for (k, v) in pairs {
                let ks = dict_key_to_string(k)?;
                map.insert(ks, pickle_to_checkpoint_value(v, depth + 1, max_depth)?);
            }
            Ok(CheckpointValue::Map(map))
        }
        PickleObj::Global { module, name } => {
            Ok(CheckpointValue::String(format!("{module}.{name}")))
        }
        PickleObj::Storage(_) | PickleObj::Tensor(_) | PickleObj::Mark => Ok(CheckpointValue::Null),
    }
}

fn dict_key_to_string(obj: &PickleObj) -> Result<String> {
    match obj {
        PickleObj::String(s) => Ok(s.clone()),
        PickleObj::Int(i) => Ok(i.to_string()),
        PickleObj::Bool(b) => Ok(b.to_string()),
        _ => Err(StanzaError::checkpoint(
            "checkpoint dictionary keys must be strings, ints, or bools",
        )),
    }
}

fn materialize_tensor_bytes(name: &str, spec: &TensorSpec, storage: &[u8]) -> Result<Vec<u8>> {
    let elem_size = spec.dtype.size_in_bytes();
    let shape = Shape::new(spec.shape.clone());
    let num_elems = shape.checked_elem_count()?;
    let out_bytes = num_elems
        .checked_mul(elem_size)
        .ok_or_else(|| StanzaError::checkpoint(format!("tensor '{name}' byte count overflow")))?;
    if num_elems == 0 {
        return Ok(Vec::new());
    }

    // Validate storage bounds for all accessed elements before reading.
    let mut max_elem_idx = spec.storage_offset;
    for (&dim, &st) in spec.shape.iter().zip(spec.stride.iter()) {
        let span = (dim - 1).checked_mul(st).ok_or_else(|| {
            StanzaError::checkpoint(format!("tensor '{name}' stride span overflow"))
        })?;
        max_elem_idx = max_elem_idx.checked_add(span).ok_or_else(|| {
            StanzaError::checkpoint(format!("tensor '{name}' storage extent overflow"))
        })?;
    }
    let required_elems = max_elem_idx.checked_add(1).ok_or_else(|| {
        StanzaError::checkpoint(format!("tensor '{name}' storage extent overflow"))
    })?;
    if required_elems > spec.storage.num_elements {
        return Err(StanzaError::checkpoint(format!(
            "tensor '{name}' requires {required_elems} elements but storage declares {}",
            spec.storage.num_elements
        )));
    }
    let required_bytes = required_elems
        .checked_mul(elem_size)
        .ok_or_else(|| StanzaError::checkpoint(format!("tensor '{name}' byte extent overflow")))?;
    if required_bytes > storage.len() {
        return Err(StanzaError::checkpoint(format!(
            "tensor '{name}' requires {required_bytes} bytes but storage entry holds only {}",
            storage.len()
        )));
    }

    if is_contiguous_row_major(&spec.shape, &spec.stride) {
        let start = spec
            .storage_offset
            .checked_mul(elem_size)
            .ok_or_else(|| StanzaError::checkpoint(format!("tensor '{name}' offset overflow")))?;
        let end = start.checked_add(out_bytes).ok_or_else(|| {
            StanzaError::checkpoint(format!("tensor '{name}' end offset overflow"))
        })?;
        return Ok(storage[start..end].to_vec());
    }

    // Repack strided tensor view into logical row-major bytes.
    let mut out = Vec::with_capacity(out_bytes);
    let rank = spec.shape.len();
    let mut coords = vec![0usize; rank];
    for _ in 0..num_elems {
        let mut elem_idx = spec.storage_offset;
        for (&coord, &st) in coords.iter().zip(spec.stride.iter()) {
            elem_idx += coord * st;
        }
        let byte_start = elem_idx * elem_size;
        out.extend_from_slice(&storage[byte_start..byte_start + elem_size]);

        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < spec.shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(out)
}

fn is_contiguous_row_major(shape: &[usize], stride: &[usize]) -> bool {
    let mut expected = 1usize;
    for (&dim, &st) in shape.iter().zip(stride.iter()).rev() {
        if dim > 1 && st != expected {
            return false;
        }
        match expected.checked_mul(dim) {
            Some(next) => expected = next,
            None => return false,
        }
    }
    true
}

fn pop_stack(stack: &mut Vec<PickleObj>) -> Result<PickleObj> {
    stack
        .pop()
        .ok_or_else(|| StanzaError::checkpoint("unexpected pickle stack underflow"))
}

fn pop_to_mark(stack: &mut Vec<PickleObj>) -> Result<Vec<PickleObj>> {
    let pos = stack
        .iter()
        .rposition(|o| matches!(o, PickleObj::Mark))
        .ok_or_else(|| StanzaError::checkpoint("missing MARK in pickle stack"))?;
    let items = stack.split_off(pos + 1);
    stack.pop();
    Ok(items)
}

fn items_to_pairs(items: Vec<PickleObj>) -> Result<Vec<(PickleObj, PickleObj)>> {
    if !items.len().is_multiple_of(2) {
        return Err(StanzaError::checkpoint(
            "pickle dict construction received an odd number of key/value items",
        ));
    }
    let mut pairs = Vec::with_capacity(items.len() / 2);
    let mut iter = items.into_iter();
    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
        pairs.push((k, v));
    }
    Ok(pairs)
}

fn memo_put(stack: &[PickleObj], memo: &mut HashMap<u32, PickleObj>, id: u32) -> Result<()> {
    let top = stack
        .last()
        .ok_or_else(|| StanzaError::checkpoint("pickle memo put on empty stack"))?
        .clone();
    memo.insert(id, top);
    Ok(())
}

fn memo_get(memo: &HashMap<u32, PickleObj>, id: u32) -> Result<PickleObj> {
    memo.get(&id)
        .cloned()
        .ok_or_else(|| StanzaError::checkpoint(format!("missing pickle memo entry {id}")))
}

fn read_exact_bytes(cursor: &mut Cursor<&[u8]>, out: &mut [u8]) -> Result<()> {
    cursor
        .read_exact(out)
        .map_err(|err| StanzaError::checkpoint(format!("truncated pickle stream: {err}")))
}

fn read_u8(cursor: &mut Cursor<&[u8]>) -> Result<u8> {
    let mut b = [0u8; 1];
    read_exact_bytes(cursor, &mut b)?;
    Ok(b[0])
}

fn read_u16_le(cursor: &mut Cursor<&[u8]>) -> Result<u16> {
    let mut b = [0u8; 2];
    read_exact_bytes(cursor, &mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_i32_le(cursor: &mut Cursor<&[u8]>) -> Result<i32> {
    let mut b = [0u8; 4];
    read_exact_bytes(cursor, &mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u32_le(cursor: &mut Cursor<&[u8]>) -> Result<u32> {
    let mut b = [0u8; 4];
    read_exact_bytes(cursor, &mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(cursor: &mut Cursor<&[u8]>) -> Result<u64> {
    let mut b = [0u8; 8];
    read_exact_bytes(cursor, &mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_bytes_len(cursor: &mut Cursor<&[u8]>, len: usize) -> Result<Vec<u8>> {
    let remaining = cursor
        .get_ref()
        .len()
        .saturating_sub(cursor.position() as usize);
    if len > remaining {
        return Err(StanzaError::checkpoint(format!(
            "pickle declared length {len} exceeds remaining stream bytes ({remaining})"
        )));
    }
    let mut buf = vec![0u8; len];
    read_exact_bytes(cursor, &mut buf)?;
    Ok(buf)
}

fn read_utf8_len(cursor: &mut Cursor<&[u8]>, len: usize) -> Result<String> {
    let buf = read_bytes_len(cursor, len)?;
    String::from_utf8(buf)
        .map_err(|err| StanzaError::checkpoint(format!("invalid UTF-8 string in pickle: {err}")))
}

fn read_line_utf8(cursor: &mut Cursor<&[u8]>) -> Result<String> {
    let mut bytes = Vec::new();
    loop {
        let b = read_u8(cursor)?;
        if b == b'\n' {
            break;
        }
        bytes.push(b);
    }
    if bytes.last() == Some(&b'\r') {
        bytes.pop();
    }
    String::from_utf8(bytes)
        .map_err(|err| StanzaError::checkpoint(format!("invalid UTF-8 line in pickle: {err}")))
}

fn read_signed_le_int(cursor: &mut Cursor<&[u8]>, n: usize) -> Result<i64> {
    if n == 0 {
        return Ok(0);
    }
    if n > 8 {
        return Err(StanzaError::checkpoint(format!(
            "pickle integer width {n} bytes exceeds 64-bit signed range"
        )));
    }
    let raw = read_bytes_len(cursor, n)?;
    let is_neg = (raw[n - 1] & 0x80) != 0;
    let mut padded = [if is_neg { 0xFF } else { 0x00 }; 8];
    padded[..n].copy_from_slice(&raw);
    Ok(i64::from_le_bytes(padded))
}
