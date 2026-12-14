//! Shared non-executing whitelist-based Pickle parser and tensor descriptor extractor.
//!
//! Used by both the modern PyTorch ZIP reader (`pytorch_zip`) and the legacy sequential
//! container reader (`pytorch_legacy`) without executing Python Pickle bytecode.

// DD:DQ-108 — Shares strict non-executing Pickle whitelist parsing across PyTorch checkpoint loaders.
// DD:DQ-118 — Extends shared parser with streaming STOP offsets, 128-bit LONG magic support, and storage view metadata.
// DD:rej:pickle-execution — Interprets only pure data literals and whitelisted tensor rebuild descriptors.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;

use stanza_resf_infra::{Result, StanzaError};

use crate::device::DType;
use crate::tensor::Shape;
use crate::weights::{CheckpointMetadata, CheckpointValue};

pub(crate) const STANZA_CANDIDATE_WEIGHT_KEYS: [&str; 4] =
    ["model", "state_dict", "model_state_dict", "params"];

#[derive(Debug, Clone)]
pub(crate) struct StorageSpec {
    pub(crate) dtype: Option<DType>,
    pub(crate) key: String,
    pub(crate) num_elements: usize,
    pub(crate) view_offset: usize,
    pub(crate) reachable_elements: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct TensorSpec {
    pub(crate) storage: StorageSpec,
    pub(crate) storage_offset: usize,
    pub(crate) shape: Vec<usize>,
    pub(crate) stride: Vec<usize>,
    pub(crate) dtype: DType,
}

#[derive(Debug, Clone)]
pub(crate) enum PickleObj {
    None,
    Bool(bool),
    Int(i64),
    BigInt(i128),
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

/// Bounded single-stream reader that enforces a strict byte cap while reading a single Pickle.
struct BoundedPickleReader<'a, R: Read> {
    inner: &'a mut R,
    bytes_read: u64,
    max_bytes: u64,
}

impl<'a, R: Read> BoundedPickleReader<'a, R> {
    fn new(inner: &'a mut R, max_bytes: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            max_bytes,
        }
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    fn read_exact_bytes(&mut self, out: &mut [u8]) -> Result<()> {
        let next = self
            .bytes_read
            .checked_add(out.len() as u64)
            .ok_or_else(|| StanzaError::checkpoint("pickle stream byte counter overflow"))?;
        if next > self.max_bytes {
            return Err(StanzaError::checkpoint(format!(
                "pickle stream exceeded max_pickle_bytes limit ({} bytes)",
                self.max_bytes
            )));
        }
        self.inner
            .read_exact(out)
            .map_err(|err| StanzaError::checkpoint(format!("truncated pickle stream: {err}")))?;
        self.bytes_read = next;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    fn read_u16_le(&mut self) -> Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_i32_le(&mut self) -> Result<i32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u32_le(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64_le(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_bytes_len(&mut self, len: usize) -> Result<Vec<u8>> {
        let remaining = self.max_bytes.saturating_sub(self.bytes_read);
        if (len as u64) > remaining {
            return Err(StanzaError::checkpoint(format!(
                "pickle declared length {len} exceeds remaining max_pickle_bytes budget ({remaining})"
            )));
        }
        let mut buf = vec![0u8; len];
        self.read_exact_bytes(&mut buf)?;
        Ok(buf)
    }

    fn read_utf8_len(&mut self, len: usize) -> Result<String> {
        let buf = self.read_bytes_len(len)?;
        String::from_utf8(buf).map_err(|err| {
            StanzaError::checkpoint(format!("invalid UTF-8 string in pickle: {err}"))
        })
    }

    fn read_line_utf8(&mut self) -> Result<String> {
        let mut bytes = Vec::new();
        loop {
            let b = self.read_u8()?;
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

    fn read_signed_le_int(&mut self, n: usize) -> Result<PickleObj> {
        if n == 0 {
            return Ok(PickleObj::Int(0));
        }
        if n > 16 {
            return Err(StanzaError::checkpoint(format!(
                "pickle integer width {n} bytes exceeds 128-bit signed range"
            )));
        }
        let raw = self.read_bytes_len(n)?;
        let is_neg = (raw[n - 1] & 0x80) != 0;
        let mut padded = [if is_neg { 0xFF } else { 0x00 }; 16];
        padded[..n].copy_from_slice(&raw);
        let value = i128::from_le_bytes(padded);
        if let Ok(narrow) = i64::try_from(value) {
            Ok(PickleObj::Int(narrow))
        } else {
            Ok(PickleObj::BigInt(value))
        }
    }
}

pub(crate) fn is_whitelisted_global(module: &str, name: &str) -> bool {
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
            | ("_codecs", "encode")
    )
}

pub(crate) fn storage_class_to_dtype(class_name: &str) -> Result<Option<DType>> {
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

pub(crate) fn torch_dtype_name_to_dtype(name: &str) -> Result<DType> {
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

/// Parses a single Pickle object from a byte slice, enforcing whitelist and nesting depth.
pub(crate) fn parse_whitelisted_pickle(
    bytes: &[u8],
    max_nesting_depth: usize,
) -> Result<PickleObj> {
    let mut cursor = std::io::Cursor::new(bytes);
    let mut storages = Vec::new();
    let (obj, _consumed) = parse_whitelisted_pickle_stream(
        &mut cursor,
        bytes.len() as u64,
        max_nesting_depth,
        true,
        &mut storages,
    )?;
    Ok(obj)
}

/// Parses a single Pickle object from `reader`, stopping immediately after the `STOP` opcode
/// and returning `(object, bytes_consumed)`.
///
/// Any `BINPERSID` storage declarations encountered are appended to `declared_storages` when
/// `allow_persistent_ids` is `true`; otherwise encountering `BINPERSID` returns `E403`.
pub(crate) fn parse_whitelisted_pickle_stream<R: Read>(
    reader: &mut R,
    max_pickle_bytes: u64,
    max_nesting_depth: usize,
    allow_persistent_ids: bool,
    declared_storages: &mut Vec<StorageSpec>,
) -> Result<(PickleObj, u64)> {
    // DD:DQ-118 — Reads exactly one Pickle stream up to STOP without over-reading trailing binary payloads.
    // DD:rej:pickle-execution — Interprets only pure data literals and whitelisted tensor rebuild descriptors.
    let mut stream = BoundedPickleReader::new(reader, max_pickle_bytes);
    let mut stack: Vec<PickleObj> = Vec::with_capacity(256);
    let mut memo: HashMap<u32, PickleObj> = HashMap::new();
    let mut next_memo_id: u32 = 0;

    loop {
        let op = stream.read_u8()?;
        match op {
            // PROTO (protocol 2..=5)
            0x80 => {
                let proto = stream.read_u8()?;
                if proto > 5 {
                    return Err(StanzaError::checkpoint(format!(
                        "unsupported pickle protocol version {proto}"
                    )));
                }
            }
            // FRAME (protocol 4 framing hint: 8-byte little-endian length)
            0x95 => {
                let _frame_len = stream.read_u64_le()?;
            }
            // STOP
            b'.' => {
                let root = pop_stack(&mut stack)?;
                check_nesting_depth(&root, 0, max_nesting_depth)?;
                return Ok((root, stream.bytes_read()));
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
            b'K' => stack.push(PickleObj::Int(stream.read_u8()? as i64)),
            b'M' => stack.push(PickleObj::Int(stream.read_u16_le()? as i64)),
            b'J' => stack.push(PickleObj::Int(stream.read_i32_le()? as i64)),
            // LONG1 / LONG4 (supports up to 16-byte signed integers including 10-byte legacy magic)
            0x8a => {
                let n = stream.read_u8()? as usize;
                stack.push(stream.read_signed_le_int(n)?);
            }
            0x8b => {
                let n = stream.read_i32_le()?;
                if n < 0 {
                    return Err(StanzaError::checkpoint("negative length in pickle LONG4"));
                }
                stack.push(stream.read_signed_le_int(n as usize)?);
            }
            // LONG (protocol 0/1 ASCII decimal integer with optional trailing 'L')
            b'L' => {
                let raw = stream.read_line_utf8()?;
                let trimmed = raw.strip_suffix('L').unwrap_or(&raw);
                let value = trimmed.parse::<i128>().map_err(|err| {
                    StanzaError::checkpoint(format!("invalid pickle LONG '{raw}': {err}"))
                })?;
                if let Ok(narrow) = i64::try_from(value) {
                    stack.push(PickleObj::Int(narrow));
                } else {
                    stack.push(PickleObj::BigInt(value));
                }
            }
            // INT (protocol 0 ASCII)
            b'I' => {
                let line = stream.read_line_utf8()?;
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
                let line = stream.read_line_utf8()?;
                let v = line.parse::<f64>().map_err(|err| {
                    StanzaError::checkpoint(format!("invalid pickle FLOAT '{line}': {err}"))
                })?;
                stack.push(PickleObj::Float(v));
            }
            // BINFLOAT (IEEE-754 big-endian f64)
            b'G' => {
                let mut raw = [0u8; 8];
                stream.read_exact_bytes(&mut raw)?;
                stack.push(PickleObj::Float(f64::from_be_bytes(raw)));
            }
            // SHORT_BINUNICODE / BINUNICODE / BINUNICODE8
            0x8c => {
                let len = stream.read_u8()? as usize;
                stack.push(PickleObj::String(stream.read_utf8_len(len)?));
            }
            b'X' => {
                let len = stream.read_u32_le()? as usize;
                stack.push(PickleObj::String(stream.read_utf8_len(len)?));
            }
            0x8d => {
                let len_u64 = stream.read_u64_le()?;
                let len = usize::try_from(len_u64).map_err(|_| {
                    StanzaError::checkpoint("BINUNICODE8 length exceeds platform usize")
                })?;
                stack.push(PickleObj::String(stream.read_utf8_len(len)?));
            }
            // SHORT_BINSTRING / BINSTRING
            b'U' => {
                let len = stream.read_u8()? as usize;
                stack.push(PickleObj::String(stream.read_utf8_len(len)?));
            }
            b'T' => {
                let len = stream.read_i32_le()?;
                if len < 0 {
                    return Err(StanzaError::checkpoint("negative BINSTRING length"));
                }
                stack.push(PickleObj::String(stream.read_utf8_len(len as usize)?));
            }
            // SHORT_BINBYTES / BINBYTES / BINBYTES8
            b'C' => {
                let len = stream.read_u8()? as usize;
                stack.push(PickleObj::Bytes(stream.read_bytes_len(len)?));
            }
            b'B' => {
                let len = stream.read_u32_le()? as usize;
                stack.push(PickleObj::Bytes(stream.read_bytes_len(len)?));
            }
            0x8e => {
                let len_u64 = stream.read_u64_le()?;
                let len = usize::try_from(len_u64).map_err(|_| {
                    StanzaError::checkpoint("BINBYTES8 length exceeds platform usize")
                })?;
                stack.push(PickleObj::Bytes(stream.read_bytes_len(len)?));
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
                let id = stream.read_u8()? as u32;
                memo_put(&stack, &mut memo, id)?;
            }
            b'r' => {
                let id = stream.read_u32_le()?;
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
                let id_str = stream.read_line_utf8()?;
                let id = id_str.parse::<u32>().map_err(|err| {
                    StanzaError::checkpoint(format!("invalid pickle PUT id '{id_str}': {err}"))
                })?;
                memo_put(&stack, &mut memo, id)?;
            }
            b'h' => {
                let id = stream.read_u8()? as u32;
                stack.push(memo_get(&memo, id)?);
            }
            b'j' => {
                let id = stream.read_u32_le()?;
                stack.push(memo_get(&memo, id)?);
            }
            b'g' => {
                let id_str = stream.read_line_utf8()?;
                let id = id_str.parse::<u32>().map_err(|err| {
                    StanzaError::checkpoint(format!("invalid pickle GET id '{id_str}': {err}"))
                })?;
                stack.push(memo_get(&memo, id)?);
            }
            // GLOBAL / STACK_GLOBAL — STRICT WHITELIST CHECK
            b'c' => {
                let module = stream.read_line_utf8()?;
                let name = stream.read_line_utf8()?;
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
                if !allow_persistent_ids {
                    return Err(StanzaError::checkpoint(
                        "unexpected BINPERSID opcode in non-object pickle header",
                    ));
                }
                let pid = pop_stack(&mut stack)?;
                let storage = decode_persistent_storage(pid)?;
                declared_storages.push(storage.clone());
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
        PickleObj::String(name) => storage_class_to_dtype(name)?,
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

    // DD:DQ-118 — Handles optional 6th view_metadata tuple (view_key, offset, view_size) in legacy checkpoints.
    let (view_offset, reachable_elements) = match items.get(5) {
        None | Some(PickleObj::None) => (0, num_elements),
        Some(PickleObj::Tuple(view)) if view.len() == 3 => {
            if dtype.is_none() {
                return Err(StanzaError::checkpoint(format!(
                    "untyped storage '{key}' cannot carry view metadata"
                )));
            }
            let offset = match &view[1] {
                PickleObj::Int(n) if *n >= 0 => *n as usize,
                _ => {
                    return Err(StanzaError::checkpoint(format!(
                        "storage '{key}' view offset must be a non-negative integer"
                    )));
                }
            };
            let view_size = match &view[2] {
                PickleObj::Int(n) if *n >= 0 => *n as usize,
                _ => {
                    return Err(StanzaError::checkpoint(format!(
                        "storage '{key}' view size must be a non-negative integer"
                    )));
                }
            };
            let end = offset.checked_add(view_size).ok_or_else(|| {
                StanzaError::checkpoint(format!("storage '{key}' view range overflow"))
            })?;
            if end > num_elements {
                return Err(StanzaError::checkpoint(format!(
                    "storage '{key}' view [{offset}..{end}] exceeds storage length {num_elements}"
                )));
            }
            (offset, end)
        }
        Some(_) => {
            return Err(StanzaError::checkpoint(format!(
                "storage '{key}' view_metadata must be None or a 3-tuple"
            )));
        }
    };

    Ok(StorageSpec {
        dtype,
        key,
        num_elements,
        view_offset,
        reachable_elements,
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
        ("_codecs", "encode") => decode_codecs_encode_latin1(args),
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

fn decode_codecs_encode_latin1(args: PickleObj) -> Result<PickleObj> {
    // DD:DQ-118 — Allows pure latin1 string-to-bytes conversion emitted by Python Pickle protocol 2 for raw bytes payloads.
    let PickleObj::Tuple(items) = args else {
        return Err(StanzaError::checkpoint(
            "_codecs.encode expects a 2-element tuple argument",
        ));
    };
    if items.len() != 2 {
        return Err(StanzaError::checkpoint(format!(
            "_codecs.encode expects exactly 2 arguments, got {}",
            items.len()
        )));
    }
    let (PickleObj::String(raw), PickleObj::String(encoding)) = (&items[0], &items[1]) else {
        return Err(StanzaError::checkpoint(
            "_codecs.encode arguments must be (str, str)",
        ));
    };
    let enc_lower = encoding.to_ascii_lowercase();
    if !matches!(enc_lower.as_str(), "latin1" | "latin-1" | "iso-8859-1") {
        return Err(StanzaError::checkpoint(format!(
            "disallowed _codecs.encode encoding '{encoding}'; only latin1 is permitted"
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        let cp = u32::from(ch);
        if cp > 0xFF {
            return Err(StanzaError::checkpoint(format!(
                "_codecs.encode latin1 string contains non-latin1 scalar U+{cp:04X}"
            )));
        }
        out.push(cp as u8);
    }
    Ok(PickleObj::Bytes(out))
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
        | PickleObj::BigInt(_)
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

pub(crate) fn extract_tensors_and_metadata(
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
                // Preserve non-tensor nested metadata inside trainer wrapper dicts such as CharLM `model`.
                if let PickleObj::Dict(nested_pairs) = v {
                    for (nk, nv) in nested_pairs {
                        if !contains_any_tensor(nv) {
                            let nested_key = dict_key_to_string(nk)?;
                            store_metadata_entry(&nested_key, nv, metadata, max_depth)?;
                        }
                    }
                }
            } else {
                store_metadata_entry(&key_str, v, metadata, max_depth)?;
            }
        }
    } else {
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
        PickleObj::BigInt(v) => Ok(CheckpointValue::String(v.to_string())),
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

pub(crate) fn dict_key_to_string(obj: &PickleObj) -> Result<String> {
    match obj {
        PickleObj::String(s) => Ok(s.clone()),
        PickleObj::Int(i) => Ok(i.to_string()),
        PickleObj::BigInt(i) => Ok(i.to_string()),
        PickleObj::Bool(b) => Ok(b.to_string()),
        _ => Err(StanzaError::checkpoint(
            "checkpoint dictionary keys must be strings, ints, or bools",
        )),
    }
}

pub(crate) fn materialize_tensor_bytes(
    name: &str,
    spec: &TensorSpec,
    storage: &[u8],
) -> Result<Vec<u8>> {
    let elem_size = spec.dtype.size_in_bytes();
    let shape = Shape::new(spec.shape.clone());
    let num_elems = shape.checked_elem_count()?;
    let out_bytes = num_elems
        .checked_mul(elem_size)
        .ok_or_else(|| StanzaError::checkpoint(format!("tensor '{name}' byte count overflow")))?;
    if num_elems == 0 {
        return Ok(Vec::new());
    }

    let base_offset = spec
        .storage
        .view_offset
        .checked_add(spec.storage_offset)
        .ok_or_else(|| StanzaError::checkpoint(format!("tensor '{name}' offset overflow")))?;

    let mut max_elem_idx = base_offset;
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
    if required_elems > spec.storage.reachable_elements {
        return Err(StanzaError::checkpoint(format!(
            "tensor '{name}' requires element index {required_elems} but storage view permits {}",
            spec.storage.reachable_elements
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
        let start = base_offset
            .checked_mul(elem_size)
            .ok_or_else(|| StanzaError::checkpoint(format!("tensor '{name}' offset overflow")))?;
        let end = start.checked_add(out_bytes).ok_or_else(|| {
            StanzaError::checkpoint(format!("tensor '{name}' end offset overflow"))
        })?;
        return Ok(storage[start..end].to_vec());
    }

    let mut out = Vec::with_capacity(out_bytes);
    let rank = spec.shape.len();
    let mut coords = vec![0usize; rank];
    for _ in 0..num_elems {
        let mut elem_idx = base_offset;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_short_binunicode(buf: &mut Vec<u8>, s: &str) {
        buf.push(b'X');
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_codecs_encode_pickle(raw_str: &str, encoding: &str) -> Vec<u8> {
        let mut pkl = vec![0x80, 0x02];
        pkl.push(b'c');
        pkl.extend_from_slice(b"_codecs\nencode\n");
        push_short_binunicode(&mut pkl, raw_str);
        push_short_binunicode(&mut pkl, encoding);
        pkl.push(0x86); // TUPLE2
        pkl.push(b'R'); // REDUCE
        pkl.push(b'.'); // STOP
        pkl
    }

    #[test]
    fn codecs_encode_latin1_decodes_raw_bytes_and_rejects_disallowed_invocations() {
        // DD:DQ-252 — Offline synthetic regression test for D-1 (_codecs.encode latin1 bytes).
        let latin1_str: String = [0x1fu8, 0x8b, 0x08, 0x00, 0xff, b'A']
            .into_iter()
            .map(char::from)
            .collect();
        for enc in ["latin1", "latin-1", "ISO-8859-1"] {
            let pkl = build_codecs_encode_pickle(&latin1_str, enc);
            let mut cursor = Cursor::new(pkl.as_slice());
            let mut storages = Vec::new();
            let (root, _) =
                parse_whitelisted_pickle_stream(&mut cursor, 4096, 16, false, &mut storages)
                    .unwrap();
            match root {
                PickleObj::Bytes(bytes) => {
                    assert_eq!(bytes, vec![0x1f, 0x8b, 0x08, 0x00, 0xff, b'A']);
                }
                other => panic!("expected PickleObj::Bytes, got {other:?}"),
            }
        }

        // Disallowed encodings must be rejected with E403.
        for bad_enc in ["utf-8", "base64", "hex"] {
            let pkl = build_codecs_encode_pickle("abc", bad_enc);
            let mut cursor = Cursor::new(pkl.as_slice());
            let mut storages = Vec::new();
            let err = parse_whitelisted_pickle_stream(&mut cursor, 4096, 16, false, &mut storages)
                .unwrap_err();
            assert_eq!(err.code(), "E403");
        }

        // Unicode scalars > 0xFF must be rejected with E403.
        let pkl_wide = build_codecs_encode_pickle("a\u{0100}b", "latin1");
        let mut cursor = Cursor::new(pkl_wide.as_slice());
        let mut storages = Vec::new();
        assert_eq!(
            parse_whitelisted_pickle_stream(&mut cursor, 4096, 16, false, &mut storages)
                .unwrap_err()
                .code(),
            "E403"
        );

        // Wrong arity (1 arg instead of 2) must be rejected with E403.
        let mut pkl_one = vec![0x80, 0x02, b'c'];
        pkl_one.extend_from_slice(b"_codecs\nencode\n");
        push_short_binunicode(&mut pkl_one, "abc");
        pkl_one.push(0x85); // TUPLE1
        pkl_one.push(b'R');
        pkl_one.push(b'.');
        let mut cursor = Cursor::new(pkl_one.as_slice());
        let mut storages = Vec::new();
        assert_eq!(
            parse_whitelisted_pickle_stream(&mut cursor, 4096, 16, false, &mut storages)
                .unwrap_err()
                .code(),
            "E403"
        );
    }
}
