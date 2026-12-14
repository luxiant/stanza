//! Real-model parity integration test suite (`parity-1`, `DQ-252`~`DQ-258`).
//!
//! Every test function in this file is marked `#[ignore]` so that offline CI
//! (`cargo test --workspace` and `cargo xtask ci`) runs without external network
//! access, Python runtimes, or large `.pt` checkpoints.
//!
//! All external artifacts (official `.pt` checkpoints, converted `.safetensors`
//! bundles, and 1st-stage Python Stanza `v1.15.1` baselines) reside strictly
//! outside the repository under `STANZA_PARITY_DIR` (default: `<tmp>/stanza-parity`).

// DD:DQ-252 — Isolates all real-model parity tests under #[ignore] and an external STANZA_PARITY_DIR.
// DD:DQ-253 — Executes 2nd-stage Rust parity sequentially per processor group with immediate drop to respect 7.4 GiB RAM.
// DD:DQ-254 — Uses zero new external crates (pure-std JSON baseline reader) and preserves default = [] feature hygiene.
// DD:DQ-255 — Covers 6 real processor groups (en ud_core/ner/sentiment/constituency, es ud_core with MWT, multilingual langid) plus layer-7 query and 21-model conversion including coref.
// DD:DQ-256 — Enforces 3-tier parity: lossless .pt->safetensors round-trip (max_abs == 0.0), Rust .pt vs .safetensors Exact Match, and Python v1.15.1 label/offset/UD-Level-2 parity.
// DD:DQ-257 — Reads neutral JSON/CoNLL-U 1st-stage baselines from $STANZA_PARITY_DIR/baselines/<lang>/.
// DD:DQ-258 — Provides structured mismatch diagnostics and #[cfg(feature = "cli")] real-binary convert/run/validate E2E parity.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use stanza_resf::nn::{
    CheckpointFormat, CheckpointLoadOptions, DType, Tensor, compare_tensor,
    detect_checkpoint_format, load_checkpoint,
};
use stanza_resf::pipeline::ConfigValue;
use stanza_resf::training::release::{
    BatchConvertConfig, ConvertOutputFormat, convert_checkpoint_file,
};
use stanza_resf::{
    CoNLL, DeviceSpec, Document, DownloadMethod, EnhancerLanguageRules, GraphViewMode, Pipeline,
    ProcessorSpec, SemgrexOptions, SemgrexPattern, SsurgeonOptions, SsurgeonRuleSet,
    SsurgeonRuleSpec, TokenId, TokensRegexPattern, TregexPattern, TsurgeonOptions,
    TsurgeonRuleSpec, TsurgeonScript, UdEnhancer, UdEnhancerOptions, default_pipeline_options,
    validate_conllu_str,
};

// ---------------------------------------------------------------------------
// External parity workspace & Linux RSS helper
// ---------------------------------------------------------------------------

fn parity_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("STANZA_PARITY_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    std::env::temp_dir().join("stanza-parity")
}

fn models_dir() -> PathBuf {
    parity_dir().join("models")
}

fn converted_dir() -> PathBuf {
    parity_dir().join("converted")
}

fn baselines_dir() -> PathBuf {
    parity_dir().join("baselines")
}

fn read_vm_hwm_mib() -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kib: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kib / 1024.0 * 100.0).round() / 100.0);
        }
    }
    None
}

fn log_rss(label: &str) {
    match read_vm_hwm_mib() {
        Some(mib) => eprintln!("[parity-rss] {label}: VmHWM = {mib:.2} MiB"),
        None => eprintln!("[parity-rss] {label}: VmHWM unavailable"),
    }
}

// ---------------------------------------------------------------------------
// Minimal pure-std JSON reader for 1st-stage Python baseline exchange files
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    fn field(&self, key: &str) -> &JsonVal {
        self.as_obj()
            .and_then(|m| m.get(key))
            .unwrap_or_else(|| panic!("missing JSON field '{key}'"))
    }

    fn opt_str(&self, key: &str) -> Option<&str> {
        let v = self.as_obj()?.get(key)?;
        if v.is_null() { None } else { v.as_str() }
    }

    fn opt_i64(&self, key: &str) -> Option<i64> {
        let v = self.as_obj()?.get(key)?;
        if v.is_null() { None } else { v.as_i64() }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonVal::Null),
            Some(b't') => self.parse_literal(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonVal::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(format!("unexpected byte '{}' at {}", ch as char, self.pos)),
            None => Err("unexpected EOF in JSON".to_string()),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated JSON escape".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err("missing low surrogate".to_string());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                let cp = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| format!("invalid surrogate {cp:#x}"))?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| format!("invalid unicode scalar {code:#x}"))?;
                                out.push(ch);
                            }
                        }
                        other => return Err(format!("unsupported escape \\{}", other as char)),
                    }
                }
                _ if b < 0x80 => out.push(b as char),
                _ => {
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                    let ch = s.chars().next().ok_or_else(|| "empty UTF-8".to_string())?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let s =
            std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|e| e.to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|e| format!("invalid hex '{s}': {e}"))
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        if is_float {
            let v: f64 = raw.parse().map_err(|e| format!("bad float '{raw}': {e}"))?;
            Ok(JsonVal::Float(v))
        } else {
            let v: i64 = raw.parse().map_err(|e| format!("bad int '{raw}': {e}"))?;
            Ok(JsonVal::Int(v))
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' in array, got {other:?}")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key '{key}' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => return Err(format!("expected ',' or '}}' in object, got {other:?}")),
            }
        }
    }
}

fn read_json_file(path: &Path) -> JsonVal {
    let raw = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read baseline JSON '{}': {e}", path.display()));
    let mut parser = JsonParser::new(&raw);
    let val = parser
        .parse_value()
        .unwrap_or_else(|e| panic!("failed to parse JSON '{}': {e}", path.display()));
    // Touch Bool/Float variants in a dead-code-free diagnostic check.
    let _ = match &val {
        JsonVal::Bool(b) => *b,
        JsonVal::Float(f) => f.is_finite(),
        _ => true,
    };
    val
}

// ---------------------------------------------------------------------------
// Structured mismatch diagnostics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ParityMismatch {
    sentence_idx: usize,
    item_idx: usize,
    field: String,
    expected: String,
    actual: String,
}

impl std::fmt::Display for ParityMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "sent[{}][{}].{}: python={:?} vs rust={:?}",
            self.sentence_idx, self.item_idx, self.field, self.expected, self.actual
        )
    }
}

fn push_mismatch(
    out: &mut Vec<ParityMismatch>,
    sentence_idx: usize,
    item_idx: usize,
    field: impl Into<String>,
    expected: impl Into<String>,
    actual: impl Into<String>,
) {
    out.push(ParityMismatch {
        sentence_idx,
        item_idx,
        field: field.into(),
        expected: expected.into(),
        actual: actual.into(),
    });
}

fn verify_utf8_char_offsets(doc: &Document, mismatches: &mut Vec<ParityMismatch>) {
    let chars: Vec<char> = doc.text().unwrap_or("").chars().collect();
    for (s_idx, sent) in doc.sentences().iter().enumerate() {
        for (t_idx, tok) in sent.tokens().iter().enumerate() {
            match (tok.start_char(), tok.end_char()) {
                (Some(start), Some(end)) if start <= end && end <= chars.len() => {
                    let slice: String = chars[start..end].iter().collect();
                    if slice != tok.text() {
                        push_mismatch(
                            mismatches,
                            s_idx,
                            t_idx,
                            "token.utf8_offset_slice",
                            tok.text(),
                            slice,
                        );
                    }
                }
                (start, end) => {
                    push_mismatch(
                        mismatches,
                        s_idx,
                        t_idx,
                        "token.utf8_offset_bounds",
                        format!("Some(start..end <= {})", chars.len()),
                        format!("({start:?}, {end:?})"),
                    );
                }
            }
        }
    }
}

fn token_id_to_vec(id: TokenId) -> Vec<i64> {
    match id {
        TokenId::Single(i) => vec![i as i64],
        TokenId::Range { start, end } => vec![start as i64, end as i64],
        other => panic!("unexpected TokenId variant: {other:?}"),
    }
}

fn compare_ud_document_against_baseline(
    doc: &Document,
    baseline: &JsonVal,
    check_pos_lemma_dep: bool,
) -> Vec<ParityMismatch> {
    let mut mismatches = Vec::new();
    verify_utf8_char_offsets(doc, &mut mismatches);

    let py_sents = baseline
        .field("sentences")
        .as_arr()
        .expect("baseline sentences array");
    if doc.sentences().len() != py_sents.len() {
        push_mismatch(
            &mut mismatches,
            0,
            0,
            "doc.sentences.len",
            py_sents.len().to_string(),
            doc.sentences().len().to_string(),
        );
        return mismatches;
    }

    for (s_idx, (rs_sent, py_sent)) in doc.sentences().iter().zip(py_sents.iter()).enumerate() {
        let py_toks = py_sent.field("tokens").as_arr().expect("tokens array");
        if rs_sent.tokens().len() != py_toks.len() {
            push_mismatch(
                &mut mismatches,
                s_idx,
                0,
                "sentence.tokens.len",
                py_toks.len().to_string(),
                rs_sent.tokens().len().to_string(),
            );
        } else {
            for (t_idx, (rt, pt)) in rs_sent.tokens().iter().zip(py_toks.iter()).enumerate() {
                let py_id: Vec<i64> = pt
                    .field("id")
                    .as_arr()
                    .expect("token.id array")
                    .iter()
                    .map(|v| v.as_i64().expect("token.id int"))
                    .collect();
                let rs_id = token_id_to_vec(rt.id());
                if rs_id != py_id {
                    push_mismatch(
                        &mut mismatches,
                        s_idx,
                        t_idx,
                        "token.id",
                        format!("{py_id:?}"),
                        format!("{rs_id:?}"),
                    );
                }
                let py_text = pt.field("text").as_str().expect("token.text");
                if rt.text() != py_text {
                    push_mismatch(
                        &mut mismatches,
                        s_idx,
                        t_idx,
                        "token.text",
                        py_text,
                        rt.text(),
                    );
                }
                let py_sc = pt.opt_i64("start_char").map(|v| v as usize);
                if rt.start_char() != py_sc {
                    push_mismatch(
                        &mut mismatches,
                        s_idx,
                        t_idx,
                        "token.start_char",
                        format!("{py_sc:?}"),
                        format!("{:?}", rt.start_char()),
                    );
                }
                let py_ec = pt.opt_i64("end_char").map(|v| v as usize);
                if rt.end_char() != py_ec {
                    push_mismatch(
                        &mut mismatches,
                        s_idx,
                        t_idx,
                        "token.end_char",
                        format!("{py_ec:?}"),
                        format!("{:?}", rt.end_char()),
                    );
                }
            }
        }

        if !check_pos_lemma_dep {
            continue;
        }

        let py_words = py_sent.field("words").as_arr().expect("words array");
        let rs_words: Vec<_> = rs_sent.words().collect();
        if rs_words.len() != py_words.len() {
            push_mismatch(
                &mut mismatches,
                s_idx,
                0,
                "sentence.words.len",
                py_words.len().to_string(),
                rs_words.len().to_string(),
            );
            continue;
        }

        for (w_idx, (rw, pw)) in rs_words.iter().zip(py_words.iter()).enumerate() {
            let py_text = pw.field("text").as_str().expect("word.text");
            if rw.text() != py_text {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    w_idx,
                    "word.text",
                    py_text,
                    rw.text(),
                );
            }
            let py_upos = pw.opt_str("upos");
            if rw.upos() != py_upos {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    w_idx,
                    "word.upos",
                    format!("{py_upos:?}"),
                    format!("{:?}", rw.upos()),
                );
            }
            let py_xpos = pw.opt_str("xpos");
            if rw.xpos() != py_xpos {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    w_idx,
                    "word.xpos",
                    format!("{py_xpos:?}"),
                    format!("{:?}", rw.xpos()),
                );
            }
            let py_feats = pw.opt_str("feats");
            if rw.feats() != py_feats {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    w_idx,
                    "word.feats",
                    format!("{py_feats:?}"),
                    format!("{:?}", rw.feats()),
                );
            }
            let py_lemma = pw.opt_str("lemma");
            if rw.lemma() != py_lemma {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    w_idx,
                    "word.lemma",
                    format!("{py_lemma:?}"),
                    format!("{:?}", rw.lemma()),
                );
            }
            let py_head = pw.opt_i64("head").map(|v| v as u32);
            if rw.head() != py_head {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    w_idx,
                    "word.head",
                    format!("{py_head:?}"),
                    format!("{:?}", rw.head()),
                );
            }
            let py_deprel = pw.opt_str("deprel");
            if rw.deprel() != py_deprel {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    w_idx,
                    "word.deprel",
                    format!("{py_deprel:?}"),
                    format!("{:?}", rw.deprel()),
                );
            }
        }
    }
    mismatches
}

fn assert_no_mismatches(label: &str, mismatches: &[ParityMismatch]) {
    if !mismatches.is_empty() {
        let preview: Vec<String> = mismatches
            .iter()
            .take(25)
            .map(ToString::to_string)
            .collect();
        panic!(
            "{label}: {} parity mismatches (showing first {}):\n{}",
            mismatches.len(),
            preview.len(),
            preview.join("\n")
        );
    }
}

fn assert_conllu_level2_valid(label: &str, doc: &Document) -> String {
    let conllu = CoNLL::doc2conll_text(doc);
    let report = validate_conllu_str(&conllu);
    assert!(
        report.is_valid(),
        "{label}: CoNLL-U Level 2 validation failed with {} errors: {:?}",
        report.error_count(),
        report.issues()
    );
    conllu
}

fn bundle_path_str(rel_without_pt: &str) -> ConfigValue {
    ConfigValue::String(
        converted_dir()
            .join(rel_without_pt)
            .to_string_lossy()
            .into_owned(),
    )
}

fn check_tensor_finite(name: &str, tensor: &Tensor) -> Result<(), String> {
    match tensor.dtype() {
        DType::F32 => {
            let vals = tensor.to_vec_f32().map_err(|e| format!("{name}: {e}"))?;
            if let Some(idx) = vals.iter().position(|v| !v.is_finite()) {
                return Err(format!("{name}: non-finite f32 at flat index {idx}"));
            }
        }
        DType::F64 => {
            let vals = tensor.to_vec_f64().map_err(|e| format!("{name}: {e}"))?;
            if let Some(idx) = vals.iter().position(|v| !v.is_finite()) {
                return Err(format!("{name}: non-finite f64 at flat index {idx}"));
            }
        }
        DType::F16 | DType::BF16 => {
            let f32_t = tensor
                .to_dtype(DType::F32)
                .map_err(|e| format!("{name}: {e}"))?;
            let vals = f32_t.to_vec_f32().map_err(|e| format!("{name}: {e}"))?;
            if let Some(idx) = vals.iter().position(|v| !v.is_finite()) {
                return Err(format!("{name}: non-finite f16/bf16 at flat index {idx}"));
            }
        }
        DType::I64 | DType::U32 | DType::U8 => {}
        other => return Err(format!("{name}: unexpected dtype {other:?}")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Test 1: 21 Official .pt -> .safetensors Conversion & Bit-Exact Round-Trip
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn parity_convert_real_checkpoints_roundtrip() {
    // DD:DQ-255 — Validates all 21 downloaded official .pt files (19 PyTorchLegacy + 2 PytorchZip, including en/coref).
    // DD:DQ-256 — Verifies tensor key sets, shapes, dtypes, finiteness (0 NaN/Inf), and max_abs == 0.0 on reload.
    let files: &[(&str, CheckpointFormat)] = &[
        (
            "en/tokenize/combined_nocharlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        ("en/mwt/combined.pt", CheckpointFormat::PyTorchLegacy),
        ("en/pos/combined_charlm.pt", CheckpointFormat::PyTorchLegacy),
        (
            "en/lemma/combined_nocharlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "en/depparse/combined_charlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "en/ner/ontonotes-ww-multi_charlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "en/sentiment/sstplus_charlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "en/constituency/ptb3-revised_charlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        ("en/pretrain/conll17.pt", CheckpointFormat::PyTorchLegacy),
        (
            "en/forward_charlm/1billion.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "en/backward_charlm/1billion.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "en/coref/udcoref_xlm-roberta-lora.pt",
            CheckpointFormat::PytorchZip,
        ),
        (
            "es/tokenize/combined_nocharlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        ("es/mwt/combined.pt", CheckpointFormat::PyTorchLegacy),
        ("es/pos/combined_charlm.pt", CheckpointFormat::PyTorchLegacy),
        (
            "es/lemma/combined_nocharlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "es/depparse/combined_charlm.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        ("es/pretrain/conll17.pt", CheckpointFormat::PyTorchLegacy),
        (
            "es/forward_charlm/newswiki.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        (
            "es/backward_charlm/newswiki.pt",
            CheckpointFormat::PyTorchLegacy,
        ),
        ("multilingual/langid/ud.pt", CheckpointFormat::PytorchZip),
    ];

    let load_opts = CheckpointLoadOptions::new().with_check_finite(true);
    let convert_cfg = BatchConvertConfig::new()
        .with_output_format(ConvertOutputFormat::SafetensorsBundle)
        .with_verify_roundtrip(true)
        .with_overwrite(true)
        .with_load_options(load_opts.clone());

    let mut failures = Vec::new();
    let mut passed = 0usize;

    for &(rel, expected_fmt) in files {
        let src = models_dir().join(rel);
        let dst = converted_dir().join(rel.trim_end_matches(".pt"));
        let detected = detect_checkpoint_format(&src);
        match detected {
            Ok(fmt) if fmt == expected_fmt => {}
            Ok(other) => {
                failures.push(format!(
                    "{rel}: expected format {expected_fmt:?}, got {other:?}"
                ));
                continue;
            }
            Err(err) => {
                failures.push(format!("{rel}: detect_checkpoint_format failed: {err}"));
                continue;
            }
        }

        let report = match convert_checkpoint_file(&src, &dst, &convert_cfg) {
            Ok(r) => r,
            Err(err) => {
                failures.push(format!("{rel}: convert_checkpoint_file failed: {err}"));
                continue;
            }
        };
        if !report.verified_roundtrip {
            failures.push(format!("{rel}: convert report verified_roundtrip=false"));
            continue;
        }

        // Independent reload parity verification (key set, shape, dtype, finite, max_abs == 0.0).
        let pt_ckpt = match load_checkpoint(&src, &load_opts) {
            Ok(c) => c,
            Err(err) => {
                failures.push(format!("{rel}: direct .pt reload failed: {err}"));
                continue;
            }
        };
        let st_ckpt = match load_checkpoint(&dst, &load_opts) {
            Ok(c) => c,
            Err(err) => {
                failures.push(format!("{rel}: safetensors bundle reload failed: {err}"));
                continue;
            }
        };

        let pt_keys: Vec<&String> = pt_ckpt.tensors.keys().collect();
        let st_keys: Vec<&String> = st_ckpt.tensors.keys().collect();
        if pt_keys != st_keys {
            failures.push(format!(
                "{rel}: tensor key mismatch (pt={}, safetensors={})",
                pt_keys.len(),
                st_keys.len()
            ));
            continue;
        }

        let mut file_err: Option<String> = None;
        for (name, pt_t) in &pt_ckpt.tensors {
            let st_t = &st_ckpt.tensors[name];
            if pt_t.shape() != st_t.shape() || pt_t.dtype() != st_t.dtype() {
                file_err = Some(format!(
                    "{rel}[{name}]: shape/dtype mismatch pt=({:?},{:?}) vs st=({:?},{:?})",
                    pt_t.shape(),
                    pt_t.dtype(),
                    st_t.shape(),
                    st_t.dtype()
                ));
                break;
            }
            if let Err(msg) = check_tensor_finite(name, st_t) {
                file_err = Some(format!("{rel}: {msg}"));
                break;
            }
            if matches!(
                pt_t.dtype(),
                DType::F32 | DType::F64 | DType::F16 | DType::BF16
            ) {
                let pt_f32 = pt_t.to_dtype(DType::F32).unwrap();
                let st_f32 = st_t.to_dtype(DType::F32).unwrap();
                let tol = stanza_resf::nn::Tolerance::new(0.0, 0.0).unwrap();
                let cmp = compare_tensor(name, &pt_f32, &st_f32, tol).unwrap();
                if !cmp.passed || cmp.max_abs_diff != 0.0 {
                    file_err = Some(format!(
                        "{rel}[{name}]: non-zero round-trip error max_abs={}",
                        cmp.max_abs_diff
                    ));
                    break;
                }
            }
        }
        drop(pt_ckpt);
        drop(st_ckpt);

        if let Some(err) = file_err {
            failures.push(err);
        } else {
            passed += 1;
            eprintln!(
                "[convert-ok] {rel} ({expected_fmt:?}, tensors={})",
                report.tensor_count
            );
        }
    }

    log_rss("parity_convert_real_checkpoints_roundtrip");
    assert!(
        failures.is_empty(),
        "real checkpoint conversion/round-trip failed on {}/{} files ({passed} passed):\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}

// ---------------------------------------------------------------------------
// Test 2: English UD Core (tokenize,mwt,pos,lemma,depparse) + Layer-7 Query
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn parity_en_ud_core_pt_and_safetensors() {
    let baseline = read_json_file(&baselines_dir().join("en/ud_core.json"));
    let text = baseline.field("text").as_str().expect("baseline text");

    // 1. Direct .pt pipeline via layer-3 resources.json (DownloadMethod::None)
    let pt_opts = default_pipeline_options("en")
        .with_model_dir(models_dir())
        .with_download_method(DownloadMethod::None)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,mwt,pos,lemma,depparse").unwrap(),
        );
    let pt_pipe = Pipeline::with_options(pt_opts)
        .unwrap_or_else(|e| panic!("en_ud_core direct .pt pipeline load failed: {e}"));
    let pt_doc = pt_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_ud_core direct .pt inference failed: {e}"));
    drop(pt_pipe);

    // 2. Converted .safetensors bundle pipeline
    let st_opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,mwt,pos,lemma,depparse").unwrap(),
        )
        .with_processor_option(
            "tokenize",
            "model_path",
            bundle_path_str("en/tokenize/combined_nocharlm"),
        )
        .with_processor_option("mwt", "model_path", bundle_path_str("en/mwt/combined"))
        .with_processor_option(
            "pos",
            "model_path",
            bundle_path_str("en/pos/combined_charlm"),
        )
        .with_processor_option(
            "pos",
            "pretrain_path",
            bundle_path_str("en/pretrain/conll17"),
        )
        .with_processor_option(
            "pos",
            "forward_charlm_path",
            bundle_path_str("en/forward_charlm/1billion"),
        )
        .with_processor_option(
            "pos",
            "backward_charlm_path",
            bundle_path_str("en/backward_charlm/1billion"),
        )
        .with_processor_option(
            "lemma",
            "model_path",
            bundle_path_str("en/lemma/combined_nocharlm"),
        )
        .with_processor_option(
            "depparse",
            "model_path",
            bundle_path_str("en/depparse/combined_charlm"),
        )
        .with_processor_option(
            "depparse",
            "pretrain_path",
            bundle_path_str("en/pretrain/conll17"),
        )
        .with_processor_option(
            "depparse",
            "forward_charlm_path",
            bundle_path_str("en/forward_charlm/1billion"),
        )
        .with_processor_option(
            "depparse",
            "backward_charlm_path",
            bundle_path_str("en/backward_charlm/1billion"),
        );
    let st_pipe = Pipeline::with_options(st_opts)
        .unwrap_or_else(|e| panic!("en_ud_core safetensors pipeline load failed: {e}"));
    let st_doc = st_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_ud_core safetensors inference failed: {e}"));
    drop(st_pipe);

    let pt_conllu = assert_conllu_level2_valid("en_ud_core(.pt)", &pt_doc);
    let st_conllu = assert_conllu_level2_valid("en_ud_core(.safetensors)", &st_doc);
    assert_eq!(
        pt_conllu, st_conllu,
        "en_ud_core: direct .pt and converted .safetensors outputs must be Exact Match"
    );

    let mismatches = compare_ud_document_against_baseline(&pt_doc, &baseline, true);
    assert_no_mismatches("en_ud_core", &mismatches);

    // 3. Layer-7 query integration (TokensRegex, Semgrex, Ssurgeon, UdEnhancer)
    let tr = TokensRegexPattern::compile("[cpos:PROPN]+").unwrap();
    let tr_res = tr.find_doc(&pt_doc).unwrap();
    assert!(
        tr_res.total_matches() > 0,
        "en_ud_core TokensRegex expected at least 1 PROPN match"
    );

    let sem = SemgrexPattern::compile_with_options(
        "{cpos:VERB}=v >nsubj {}=subj",
        SemgrexOptions::new().with_graph_mode(GraphViewMode::Basic),
    )
    .unwrap();
    let sem_res = sem.find_doc(&pt_doc).unwrap();
    assert!(
        sem_res.total_matches() > 0,
        "en_ud_core Semgrex expected at least 1 VERB >nsubj match"
    );

    let rules = SsurgeonRuleSet::compile_all_with_options(
        &[SsurgeonRuleSpec::new(
            "{cpos:PROPN}=p",
            ["editNode -node p -misc ParityVisited=Yes"],
        )],
        SsurgeonOptions::new().with_validate_after_edit(true),
    )
    .unwrap();
    let ss_res = rules.apply_doc(&pt_doc).unwrap();
    assert!(
        ss_res.total_edits_applied() > 0,
        "en_ud_core Ssurgeon expected edits"
    );
    let _ = assert_conllu_level2_valid("en_ud_core(ssurgeon)", ss_res.document());

    let enhancer = UdEnhancer::with_options(
        UdEnhancerOptions::new()
            .with_language_rules(EnhancerLanguageRules::english())
            .with_validate_after_enhance(true),
    )
    .unwrap();
    let enh_res = enhancer.enhance_doc(&pt_doc).unwrap();
    assert_eq!(enh_res.reports().len(), 7);
    let _ = assert_conllu_level2_valid("en_ud_core(enhanced)", enh_res.document());

    log_rss("parity_en_ud_core_pt_and_safetensors");
}

// ---------------------------------------------------------------------------
// Test 3: Spanish UD Core with MWT (tokenize,mwt,pos,lemma,depparse)
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn parity_es_ud_core_pt_and_safetensors() {
    let baseline = read_json_file(&baselines_dir().join("es/ud_core.json"));
    let text = baseline.field("text").as_str().expect("baseline text");

    let pt_opts = default_pipeline_options("es")
        .with_model_dir(models_dir())
        .with_download_method(DownloadMethod::None)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,mwt,pos,lemma,depparse").unwrap(),
        );
    let pt_pipe = Pipeline::with_options(pt_opts)
        .unwrap_or_else(|e| panic!("es_ud_core direct .pt pipeline load failed: {e}"));
    let pt_doc = pt_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("es_ud_core direct .pt inference failed: {e}"));
    drop(pt_pipe);

    let st_opts = default_pipeline_options("es")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,mwt,pos,lemma,depparse").unwrap(),
        )
        .with_processor_option(
            "tokenize",
            "model_path",
            bundle_path_str("es/tokenize/combined_nocharlm"),
        )
        .with_processor_option("mwt", "model_path", bundle_path_str("es/mwt/combined"))
        .with_processor_option(
            "pos",
            "model_path",
            bundle_path_str("es/pos/combined_charlm"),
        )
        .with_processor_option(
            "pos",
            "pretrain_path",
            bundle_path_str("es/pretrain/conll17"),
        )
        .with_processor_option(
            "pos",
            "forward_charlm_path",
            bundle_path_str("es/forward_charlm/newswiki"),
        )
        .with_processor_option(
            "pos",
            "backward_charlm_path",
            bundle_path_str("es/backward_charlm/newswiki"),
        )
        .with_processor_option(
            "lemma",
            "model_path",
            bundle_path_str("es/lemma/combined_nocharlm"),
        )
        .with_processor_option(
            "depparse",
            "model_path",
            bundle_path_str("es/depparse/combined_charlm"),
        )
        .with_processor_option(
            "depparse",
            "pretrain_path",
            bundle_path_str("es/pretrain/conll17"),
        )
        .with_processor_option(
            "depparse",
            "forward_charlm_path",
            bundle_path_str("es/forward_charlm/newswiki"),
        )
        .with_processor_option(
            "depparse",
            "backward_charlm_path",
            bundle_path_str("es/backward_charlm/newswiki"),
        );
    let st_pipe = Pipeline::with_options(st_opts)
        .unwrap_or_else(|e| panic!("es_ud_core safetensors pipeline load failed: {e}"));
    let st_doc = st_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("es_ud_core safetensors inference failed: {e}"));
    drop(st_pipe);

    let pt_conllu = assert_conllu_level2_valid("es_ud_core(.pt)", &pt_doc);
    let st_conllu = assert_conllu_level2_valid("es_ud_core(.safetensors)", &st_doc);
    assert_eq!(
        pt_conllu, st_conllu,
        "es_ud_core: direct .pt and converted .safetensors outputs must be Exact Match"
    );

    let mwt_count: usize = pt_doc
        .sentences()
        .iter()
        .flat_map(|s| s.tokens())
        .filter(|t| matches!(t.id(), TokenId::Range { .. }))
        .count();
    assert!(
        mwt_count >= 4,
        "es_ud_core expected MWT TokenId::Range tokens, got {mwt_count}"
    );

    let mismatches = compare_ud_document_against_baseline(&pt_doc, &baseline, true);
    assert_no_mismatches("es_ud_core", &mismatches);

    log_rss("parity_es_ud_core_pt_and_safetensors");
}

// ---------------------------------------------------------------------------
// Test 4: English NER (tokenize,ner)
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn parity_en_ner_pt_and_safetensors() {
    let baseline = read_json_file(&baselines_dir().join("en/ner.json"));
    let text = baseline.field("text").as_str().expect("baseline text");

    let pt_opts = default_pipeline_options("en")
        .with_model_dir(models_dir())
        .with_download_method(DownloadMethod::None)
        .with_device(DeviceSpec::Cpu)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize,ner").unwrap());
    let pt_pipe = Pipeline::with_options(pt_opts)
        .unwrap_or_else(|e| panic!("en_ner direct .pt pipeline load failed: {e}"));
    let pt_doc = pt_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_ner direct .pt inference failed: {e}"));
    drop(pt_pipe);

    let st_opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize,mwt,ner").unwrap())
        .with_processor_option(
            "tokenize",
            "model_path",
            bundle_path_str("en/tokenize/combined_nocharlm"),
        )
        .with_processor_option("mwt", "model_path", bundle_path_str("en/mwt/combined"))
        .with_processor_option(
            "ner",
            "model_path",
            bundle_path_str("en/ner/ontonotes-ww-multi_charlm"),
        )
        .with_processor_option(
            "ner",
            "pretrain_path",
            bundle_path_str("en/pretrain/conll17"),
        )
        .with_processor_option(
            "ner",
            "forward_charlm_path",
            bundle_path_str("en/forward_charlm/1billion"),
        )
        .with_processor_option(
            "ner",
            "backward_charlm_path",
            bundle_path_str("en/backward_charlm/1billion"),
        );
    let st_pipe = Pipeline::with_options(st_opts)
        .unwrap_or_else(|e| panic!("en_ner safetensors pipeline load failed: {e}"));
    let st_doc = st_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_ner safetensors inference failed: {e}"));
    drop(st_pipe);

    assert_eq!(
        CoNLL::doc2conll_text(&pt_doc),
        CoNLL::doc2conll_text(&st_doc),
        "en_ner: direct .pt and converted .safetensors outputs must be Exact Match"
    );

    let mut mismatches = compare_ud_document_against_baseline(&pt_doc, &baseline, false);
    let py_sents = baseline.field("sentences").as_arr().expect("sentences");
    for (s_idx, (rs_sent, py_sent)) in pt_doc.sentences().iter().zip(py_sents.iter()).enumerate() {
        let py_toks = py_sent.field("tokens").as_arr().expect("tokens");
        for (t_idx, (rt, pt)) in rs_sent.tokens().iter().zip(py_toks.iter()).enumerate() {
            let py_ner = pt.opt_str("ner");
            if rt.ner() != py_ner {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    t_idx,
                    "token.ner",
                    format!("{py_ner:?}"),
                    format!("{:?}", rt.ner()),
                );
            }
        }
        let py_ents = py_sent.field("ents").as_arr().expect("ents");
        if rs_sent.ents().len() != py_ents.len() {
            push_mismatch(
                &mut mismatches,
                s_idx,
                0,
                "sentence.ents.len",
                py_ents.len().to_string(),
                rs_sent.ents().len().to_string(),
            );
        } else {
            for (e_idx, (re, pe)) in rs_sent.ents().iter().zip(py_ents.iter()).enumerate() {
                let py_type = pe.field("type").as_str().expect("ent.type");
                let py_text = pe.field("text").as_str().expect("ent.text");
                if re.span_type() != py_type || re.text() != py_text {
                    push_mismatch(
                        &mut mismatches,
                        s_idx,
                        e_idx,
                        "ent",
                        format!("{py_type}:{py_text}"),
                        format!("{}:{}", re.span_type(), re.text()),
                    );
                }
            }
        }
    }
    assert_no_mismatches("en_ner", &mismatches);
    log_rss("parity_en_ner_pt_and_safetensors");
}

// ---------------------------------------------------------------------------
// Test 5: English Sentiment (tokenize,sentiment)
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn parity_en_sentiment_pt_and_safetensors() {
    let baseline = read_json_file(&baselines_dir().join("en/sentiment.json"));
    let text = baseline.field("text").as_str().expect("baseline text");

    let pt_opts = default_pipeline_options("en")
        .with_model_dir(models_dir())
        .with_download_method(DownloadMethod::None)
        .with_device(DeviceSpec::Cpu)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize,sentiment").unwrap());
    let pt_pipe = Pipeline::with_options(pt_opts)
        .unwrap_or_else(|e| panic!("en_sentiment direct .pt pipeline load failed: {e}"));
    let pt_doc = pt_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_sentiment direct .pt inference failed: {e}"));
    drop(pt_pipe);

    let st_opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize,mwt,sentiment").unwrap())
        .with_processor_option(
            "tokenize",
            "model_path",
            bundle_path_str("en/tokenize/combined_nocharlm"),
        )
        .with_processor_option("mwt", "model_path", bundle_path_str("en/mwt/combined"))
        .with_processor_option(
            "sentiment",
            "model_path",
            bundle_path_str("en/sentiment/sstplus_charlm"),
        )
        .with_processor_option(
            "sentiment",
            "pretrain_path",
            bundle_path_str("en/pretrain/conll17"),
        )
        .with_processor_option(
            "sentiment",
            "forward_charlm_path",
            bundle_path_str("en/forward_charlm/1billion"),
        )
        .with_processor_option(
            "sentiment",
            "backward_charlm_path",
            bundle_path_str("en/backward_charlm/1billion"),
        );
    let st_pipe = Pipeline::with_options(st_opts)
        .unwrap_or_else(|e| panic!("en_sentiment safetensors pipeline load failed: {e}"));
    let st_doc = st_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_sentiment safetensors inference failed: {e}"));
    drop(st_pipe);

    let pt_conllu = CoNLL::doc2conll_text(&pt_doc);
    let st_conllu = CoNLL::doc2conll_text(&st_doc);
    assert_eq!(
        pt_conllu, st_conllu,
        "en_sentiment: direct .pt and converted .safetensors outputs must be Exact Match"
    );

    let mut mismatches = compare_ud_document_against_baseline(&pt_doc, &baseline, false);
    let py_sents = baseline.field("sentences").as_arr().expect("sentences");
    for (s_idx, (rs_sent, py_sent)) in pt_doc.sentences().iter().zip(py_sents.iter()).enumerate() {
        let py_val = py_sent.opt_i64("sentiment").map(|v| v as i32);
        let rs_val = rs_sent
            .sentiment()
            .unwrap_or_else(|e| panic!("sent[{s_idx}].sentiment() parse error: {e}"));
        if rs_val != py_val {
            push_mismatch(
                &mut mismatches,
                s_idx,
                0,
                "sentence.sentiment",
                format!("{py_val:?}"),
                format!("{rs_val:?}"),
            );
        }
        if let Some(val) = rs_val {
            let expected_comment = format!("# sentiment = {val}");
            if !rs_sent.comments().iter().any(|c| c == &expected_comment) {
                push_mismatch(
                    &mut mismatches,
                    s_idx,
                    0,
                    "sentence.sentiment_comment",
                    expected_comment,
                    format!("{:?}", rs_sent.comments()),
                );
            }
        }
    }
    assert_no_mismatches("en_sentiment", &mismatches);
    log_rss("parity_en_sentiment_pt_and_safetensors");
}

// ---------------------------------------------------------------------------
// Test 6: English Constituency (tokenize,pos,constituency) + Tregex/Tsurgeon
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn parity_en_constituency_pt_and_safetensors() {
    let baseline = read_json_file(&baselines_dir().join("en/constituency.json"));
    let text = baseline.field("text").as_str().expect("baseline text");

    let pt_opts = default_pipeline_options("en")
        .with_model_dir(models_dir())
        .with_download_method(DownloadMethod::None)
        .with_device(DeviceSpec::Cpu)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize,pos,constituency").unwrap());
    let pt_pipe = Pipeline::with_options(pt_opts)
        .unwrap_or_else(|e| panic!("en_constituency direct .pt pipeline load failed: {e}"));
    let pt_doc = pt_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_constituency direct .pt inference failed: {e}"));
    drop(pt_pipe);

    let st_opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,mwt,pos,constituency").unwrap(),
        )
        .with_processor_option(
            "tokenize",
            "model_path",
            bundle_path_str("en/tokenize/combined_nocharlm"),
        )
        .with_processor_option("mwt", "model_path", bundle_path_str("en/mwt/combined"))
        .with_processor_option(
            "pos",
            "model_path",
            bundle_path_str("en/pos/combined_charlm"),
        )
        .with_processor_option(
            "pos",
            "pretrain_path",
            bundle_path_str("en/pretrain/conll17"),
        )
        .with_processor_option(
            "pos",
            "forward_charlm_path",
            bundle_path_str("en/forward_charlm/1billion"),
        )
        .with_processor_option(
            "pos",
            "backward_charlm_path",
            bundle_path_str("en/backward_charlm/1billion"),
        )
        .with_processor_option(
            "constituency",
            "model_path",
            bundle_path_str("en/constituency/ptb3-revised_charlm"),
        )
        .with_processor_option(
            "constituency",
            "pretrain_path",
            bundle_path_str("en/pretrain/conll17"),
        )
        .with_processor_option(
            "constituency",
            "forward_charlm_path",
            bundle_path_str("en/forward_charlm/1billion"),
        )
        .with_processor_option(
            "constituency",
            "backward_charlm_path",
            bundle_path_str("en/backward_charlm/1billion"),
        );
    let st_pipe = Pipeline::with_options(st_opts)
        .unwrap_or_else(|e| panic!("en_constituency safetensors pipeline load failed: {e}"));
    let st_doc = st_pipe
        .process(text)
        .unwrap_or_else(|e| panic!("en_constituency safetensors inference failed: {e}"));
    drop(st_pipe);

    assert_eq!(
        CoNLL::doc2conll_text(&pt_doc),
        CoNLL::doc2conll_text(&st_doc),
        "en_constituency: direct .pt and converted .safetensors outputs must be Exact Match"
    );

    let mut mismatches = compare_ud_document_against_baseline(&pt_doc, &baseline, false);
    let py_sents = baseline.field("sentences").as_arr().expect("sentences");
    for (s_idx, (rs_sent, py_sent)) in pt_doc.sentences().iter().zip(py_sents.iter()).enumerate() {
        let py_ptb = py_sent.opt_str("constituency");
        let rs_ptb = rs_sent.constituency().map(|t| t.to_ptb_string());
        if rs_ptb.as_deref() != py_ptb {
            push_mismatch(
                &mut mismatches,
                s_idx,
                0,
                "sentence.constituency",
                format!("{py_ptb:?}"),
                format!("{rs_ptb:?}"),
            );
        }
    }
    assert_no_mismatches("en_constituency", &mismatches);

    // Layer-7 Tregex & Tsurgeon integration on real constituency trees
    let tregex = TregexPattern::compile("NP=np").unwrap();
    let np_hits: usize = pt_doc
        .sentences()
        .iter()
        .map(|s| tregex.find_sentence(s).unwrap().len())
        .sum();
    assert!(np_hits > 0, "en_constituency Tregex expected NP matches");

    let mut ts_doc = pt_doc;
    let script = TsurgeonScript::compile_all_with_options(
        &[TsurgeonRuleSpec::new("NP=n", ["relabel n NP-PARITY"])],
        TsurgeonOptions::new().with_max_iterations(100),
    )
    .unwrap();
    let ts_rep = script.apply_doc(&mut ts_doc).unwrap();
    assert!(
        ts_rep.total_trees_changed > 0,
        "en_constituency Tsurgeon expected tree edits"
    );

    log_rss("parity_en_constituency_pt_and_safetensors");
}

// ---------------------------------------------------------------------------
// Test 7: Multilingual LangID (multilingual/langid)
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn parity_multilingual_langid_pt_and_safetensors() {
    let baseline = read_json_file(&baselines_dir().join("multilingual/langid.json"));
    let preds = baseline.field("predictions").as_arr().expect("predictions");

    let pt_opts = default_pipeline_options("multilingual")
        .with_model_dir(models_dir())
        .with_download_method(DownloadMethod::None)
        .with_device(DeviceSpec::Cpu)
        .with_processors(ProcessorSpec::from_comma_separated("langid").unwrap());
    let pt_pipe = Pipeline::with_options(pt_opts)
        .unwrap_or_else(|e| panic!("multilingual_langid direct .pt pipeline load failed: {e}"));

    let st_opts = default_pipeline_options("multilingual")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(ProcessorSpec::from_comma_separated("langid").unwrap())
        .with_processor_option(
            "langid",
            "model_path",
            bundle_path_str("multilingual/langid/ud"),
        );
    let st_pipe = Pipeline::with_options(st_opts)
        .unwrap_or_else(|e| panic!("multilingual_langid safetensors pipeline load failed: {e}"));

    let mut mismatches = Vec::new();
    for (idx, item) in preds.iter().enumerate() {
        let sample_text = item.field("text").as_str().expect("sample text");
        let py_lang = item.field("lang").as_str().expect("python lang");
        let pt_doc = pt_pipe
            .process(sample_text)
            .unwrap_or_else(|e| panic!("langid .pt inference failed on item {idx}: {e}"));
        let st_doc = st_pipe
            .process(sample_text)
            .unwrap_or_else(|e| panic!("langid .safetensors inference failed on item {idx}: {e}"));
        assert_eq!(
            pt_doc.lang(),
            st_doc.lang(),
            "multilingual_langid[{idx}]: direct .pt and converted .safetensors must match"
        );
        if pt_doc.lang() != Some(py_lang) {
            push_mismatch(
                &mut mismatches,
                idx,
                0,
                "doc.lang",
                py_lang,
                format!("{:?}", pt_doc.lang()),
            );
        }
    }
    drop(pt_pipe);
    drop(st_pipe);

    assert_no_mismatches("multilingual_langid", &mismatches);
    log_rss("parity_multilingual_langid_pt_and_safetensors");
}

// ---------------------------------------------------------------------------
// Test 8: Compiled CLI Binary E2E (convert -> run --no-resources -> validate)
// ---------------------------------------------------------------------------

#[cfg(feature = "cli")]
#[test]
#[ignore]
fn parity_cli_convert_run_validate_e2e() {
    // DD:DQ-258 — Verifies compiled stanza CLI binary end-to-end on real checkpoints (convert -> run -> validate).
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_stanza-resf");
    let cli_tmp = parity_dir().join("cli_e2e_tmp");
    let _ = fs::remove_dir_all(&cli_tmp);
    fs::create_dir_all(&cli_tmp).unwrap();

    // 1. Convert a real .pt checkpoint via CLI binary
    let tok_src = models_dir().join("en/tokenize/combined_nocharlm.pt");
    let tok_dst = cli_tmp.join("en_tokenize_bundle");
    let conv_out = Command::new(bin)
        .args([
            "convert",
            tok_src.to_str().unwrap(),
            tok_dst.to_str().unwrap(),
            "--output-format",
            "bundle",
            "--overwrite",
            "--format",
            "json",
        ])
        .output()
        .expect("spawn stanza convert");
    assert!(
        conv_out.status.success(),
        "stanza convert failed: stderr={}",
        String::from_utf8_lossy(&conv_out.stderr)
    );

    // 2. Run stanza binary (`run --no-resources`) on converted en/tokenize + en/mwt + en/pos + en/lemma + en/depparse
    let sample = "The committee met in Geneva to discuss the annual report.";
    let mut run_cmd = Command::new(bin)
        .args([
            "run",
            "--lang",
            "en",
            "--no-resources",
            "--cpu",
            "--processors",
            "tokenize,mwt,pos,lemma,depparse",
            "--format",
            "conllu",
            "--option",
            &format!("tokenize_model_path={}", tok_dst.display()),
            "--option",
            &format!(
                "mwt_model_path={}",
                converted_dir().join("en/mwt/combined").display()
            ),
            "--option",
            &format!(
                "pos_model_path={}",
                converted_dir().join("en/pos/combined_charlm").display()
            ),
            "--option",
            &format!(
                "pos_pretrain_path={}",
                converted_dir().join("en/pretrain/conll17").display()
            ),
            "--option",
            &format!(
                "pos_forward_charlm_path={}",
                converted_dir().join("en/forward_charlm/1billion").display()
            ),
            "--option",
            &format!(
                "pos_backward_charlm_path={}",
                converted_dir()
                    .join("en/backward_charlm/1billion")
                    .display()
            ),
            "--option",
            &format!(
                "lemma_model_path={}",
                converted_dir().join("en/lemma/combined_nocharlm").display()
            ),
            "--option",
            &format!(
                "depparse_model_path={}",
                converted_dir()
                    .join("en/depparse/combined_charlm")
                    .display()
            ),
            "--option",
            &format!(
                "depparse_pretrain_path={}",
                converted_dir().join("en/pretrain/conll17").display()
            ),
            "--option",
            &format!(
                "depparse_forward_charlm_path={}",
                converted_dir().join("en/forward_charlm/1billion").display()
            ),
            "--option",
            &format!(
                "depparse_backward_charlm_path={}",
                converted_dir()
                    .join("en/backward_charlm/1billion")
                    .display()
            ),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stanza run");
    run_cmd
        .stdin
        .take()
        .unwrap()
        .write_all(sample.as_bytes())
        .unwrap();
    let run_out = run_cmd.wait_with_output().expect("wait stanza run");
    assert!(
        run_out.status.success(),
        "stanza run failed (code={:?}): stderr={}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );

    // 3. Pipe CoNLL-U stdout into `stanza validate - --level 2`
    let mut val_cmd = Command::new(bin)
        .args(["validate", "-", "--level", "2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stanza validate");
    val_cmd
        .stdin
        .take()
        .unwrap()
        .write_all(&run_out.stdout)
        .unwrap();
    let val_out = val_cmd.wait_with_output().expect("wait stanza validate");
    assert!(
        val_out.status.success(),
        "stanza validate failed (code={:?}): stdout={}, stderr={}",
        val_out.status.code(),
        String::from_utf8_lossy(&val_out.stdout),
        String::from_utf8_lossy(&val_out.stderr)
    );

    let _ = fs::remove_dir_all(&cli_tmp);
    log_rss("parity_cli_convert_run_validate_e2e");
}
