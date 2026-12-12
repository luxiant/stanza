//! Static pretrained word vector loader (`Pretrain`), layer-2 `Vocab` bridge,
//! plain-text word2vec/GloVe/fastText reader, and `Embedding` conversion.
//!
//! Matches `stanza/models/common/pretrain.py` conventions (`STOP-0` ruling 4):
//! - Skips an optional 2-column numeric header line (`<num_words> <dim>`).
//! - Prepends `VOCAB_PREFIX` (`<PAD>`, `<UNK>`, `<EMPTY>`, `<ROOT>`) with zero vectors.
//! - Treats `max_vocab` as the total vocabulary cap including the 4 prefix rows.
//! - Loads a `"<unk>"` vector row directly into `UNK_ID` (row 1).
//! - Replaces interior spaces inside words with `"\u{00a0}"`.

// DD:DQ-125 — Implements Pretrain owning layer-2 Vocab and 2-D embedding Tensor with checkpoint, text, and Embedding bridges.

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufRead;
use std::path::Path;

use stanza_doc::vocab::{MultiVocab, UNK_ID, VOCAB_PREFIX, VOCAB_PREFIX_SIZE, Vocab, VocabEntry};
use stanza_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::layers::Embedding;
use crate::params::ParamScope;
use crate::tensor::Tensor;
use crate::weights::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    load_checkpoint, save_checkpoint, save_safetensors,
};

/// Options controlling plain-text word2vec / GloVe / fastText loading via [`Pretrain::from_text_reader`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PretrainTextOptions {
    /// Language or shorthand tag stored in the constructed [`Vocab`].
    pub lang: String,
    /// Whether vocabulary lookups normalize words to lowercase (default `false`).
    pub lower: bool,
    /// Optional upper bound on total vocabulary size **including** the 4 [`VOCAB_PREFIX`] rows.
    pub max_vocab: Option<usize>,
    /// Target floating-point [`DType`] for the embedding matrix (default [`DType::F32`]).
    pub dtype: DType,
}

impl Default for PretrainTextOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl PretrainTextOptions {
    /// Creates default [`PretrainTextOptions`] (`lang = ""`, `lower = false`, `max_vocab = None`, `dtype = F32`).
    pub fn new() -> Self {
        Self {
            lang: String::new(),
            lower: false,
            max_vocab: None,
            dtype: DType::F32,
        }
    }

    /// Sets the language tag recorded on the resulting [`Vocab`].
    pub fn with_lang(mut self, lang: impl Into<String>) -> Self {
        self.lang = lang.into();
        self
    }

    /// Enables or disables lowercase word normalization.
    pub const fn with_lower(mut self, lower: bool) -> Self {
        self.lower = lower;
        self
    }

    /// Sets the maximum total vocabulary size (including the 4 [`VOCAB_PREFIX`] rows).
    pub const fn with_max_vocab(mut self, max_vocab: Option<usize>) -> Self {
        self.max_vocab = max_vocab;
        self
    }

    /// Sets the target floating-point tensor [`DType`].
    pub const fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }
}

/// Immutable static pretrained word-vector table pairing a layer-2 [`Vocab`] with a 2-D [`Tensor`].
#[derive(Debug, Clone)]
pub struct Pretrain {
    vocab: Vocab,
    emb: Tensor,
}

impl Pretrain {
    /// Constructs a [`Pretrain`] directly from a [`Vocab`] and a 2-D floating-point [`Tensor`].
    ///
    /// Enforces 2-D shape, `emb.dims()[0] == vocab.len()`, `emb_dim > 0`, floating-point dtype,
    /// and finiteness, returning [`StanzaError::Layer`] (`E404`) on any violation.
    pub fn from_parts(vocab: Vocab, emb: Tensor) -> Result<Self> {
        validate_pretrain_parts(&vocab, &emb, false)?;
        Ok(Self {
            vocab,
            emb: emb.detach(),
        })
    }

    /// Loads a [`Pretrain`] from any supported checkpoint container (`safetensors` single file,
    /// `safetensors` bundle directory, modern PyTorch ZIP `.pt`, or legacy sequential `.pt`).
    ///
    /// Returns [`StanzaError::Checkpoint`] (`E403`) on missing/corrupt embeddings, missing vocab,
    /// row-count mismatch, or non-finite values.
    pub fn load(path: impl AsRef<Path>, options: &CheckpointLoadOptions) -> Result<Self> {
        // DD:DQ-125 — Loads Pretrain through the unified safe checkpoint loader across all 4 formats.
        let ckpt = load_checkpoint(path, options)?;
        Self::from_checkpoint(&ckpt)
    }

    /// Constructs a [`Pretrain`] from an already-loaded [`Checkpoint`].
    pub fn from_checkpoint(ckpt: &Checkpoint) -> Result<Self> {
        let emb = extract_pretrain_tensor(ckpt)?;
        let vocab = extract_pretrain_vocab(ckpt)?;
        validate_pretrain_parts(&vocab, &emb, true)?;
        Ok(Self {
            vocab,
            emb: emb.detach(),
        })
    }

    /// Reads static word vectors from a plain-text word2vec, GloVe, or fastText stream using `std` only.
    ///
    /// - Automatically skips a leading 2-column positive-integer header line (`<vocab> <dim>`).
    /// - Prepends the 4 [`VOCAB_PREFIX`] rows initialized to zeros.
    /// - Enforces `max_vocab` inclusive of the 4 [`VOCAB_PREFIX`] rows.
    /// - Loads any `"<unk>"` / `"<UNK>"` vector row directly into [`UNK_ID`] (row `1`).
    /// - Replaces interior spaces inside multi-token words with `"\u{00a0}"`.
    pub fn from_text_reader<R: BufRead>(
        reader: R,
        options: &PretrainTextOptions,
        device: &ComputeDevice,
    ) -> Result<Self> {
        // DD:DQ-125 — Implements std-only plain-text word2vec/GloVe/fastText loader matching pretrain.py rules.
        if !options.dtype.is_float() {
            return Err(StanzaError::layer(format!(
                "PretrainTextOptions dtype must be floating-point, got {}",
                options.dtype
            )));
        }
        if let Some(cap) = options.max_vocab
            && cap < VOCAB_PREFIX_SIZE
        {
            return Err(StanzaError::layer(format!(
                "PretrainTextOptions max_vocab ({cap}) must be >= VOCAB_PREFIX_SIZE ({VOCAB_PREFIX_SIZE})"
            )));
        }

        let mut expected_dim: Option<usize> = None;
        let mut first_non_empty = true;
        let mut words: Vec<String> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut unk_row: Option<Vec<f32>> = None;

        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|err| {
                StanzaError::io("read pretrained word vector text stream", None, err)
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();

            if first_non_empty {
                first_non_empty = false;
                if parts.len() == 2
                    && let (Ok(declared_n), Ok(declared_dim)) =
                        (parts[0].parse::<usize>(), parts[1].parse::<usize>())
                    && declared_n > 0
                    && declared_dim > 0
                {
                    expected_dim = Some(declared_dim);
                    continue;
                }
            }

            let (raw_word, vec_vals) = parse_vector_line(&parts, expected_dim, line_idx + 1)?;
            let dim = vec_vals.len();
            if expected_dim.is_none() {
                expected_dim = Some(dim);
            }

            // Handle special "<unk>" / "<UNK>" line by writing directly into UNK_ID (row 1).
            if raw_word == "<unk>" || raw_word == "<UNK>" {
                if unk_row.is_none() {
                    unk_row = Some(vec_vals);
                }
                continue;
            }

            if VOCAB_PREFIX.contains(&raw_word.as_str()) {
                continue;
            }

            // Respect max_vocab inclusive of the 4 VOCAB_PREFIX rows.
            if let Some(cap) = options.max_vocab
                && VOCAB_PREFIX_SIZE + words.len() >= cap
            {
                continue;
            }

            let normalized = if options.lower {
                raw_word.to_lowercase()
            } else {
                raw_word
            };
            if VOCAB_PREFIX.contains(&normalized.as_str()) || !seen.insert(normalized.clone()) {
                continue;
            }
            words.push(normalized);
            rows.push(vec_vals);
        }

        let emb_dim = expected_dim.ok_or_else(|| {
            StanzaError::layer(
                "pretrained word vector text stream contained no valid vector entries",
            )
        })?;
        if emb_dim == 0 {
            return Err(StanzaError::layer(
                "pretrained word vector embedding dimension must be > 0",
            ));
        }

        let vocab = Vocab::from_units(&words, &options.lang, options.lower);
        let total_rows = vocab.len();
        debug_assert_eq!(total_rows, VOCAB_PREFIX_SIZE + rows.len());

        let mut flat = vec![0.0f32; total_rows * emb_dim];
        if let Some(unk_vec) = unk_row {
            let start = UNK_ID * emb_dim;
            flat[start..start + emb_dim].copy_from_slice(&unk_vec);
        }
        for (i, row) in rows.iter().enumerate() {
            let start = (VOCAB_PREFIX_SIZE + i) * emb_dim;
            flat[start..start + emb_dim].copy_from_slice(row);
        }

        let emb_f32 = Tensor::from_slice_f32(&flat, [total_rows, emb_dim], device)?;
        let emb = if options.dtype == DType::F32 {
            emb_f32
        } else {
            emb_f32.to_dtype(options.dtype)?
        };
        Self::from_parts(vocab, emb)
    }

    /// Returns a reference to the associated layer-2 [`Vocab`].
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Returns a reference to the 2-D embedding matrix [`Tensor`] (`[vocab_size, emb_dim]`).
    pub fn emb(&self) -> &Tensor {
        &self.emb
    }

    /// Returns the number of vocabulary entries (`emb.dims()[0]`).
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns the embedding dimensionality (`emb.dims()[1]`).
    pub fn emb_dim(&self) -> usize {
        self.emb.dims()[1]
    }

    /// Returns the [`ComputeDevice`] hosting the embedding tensor.
    pub fn device(&self) -> ComputeDevice {
        self.emb.device()
    }

    /// Returns the element [`DType`] of the embedding tensor.
    pub fn dtype(&self) -> DType {
        self.emb.dtype()
    }

    /// Looks up the 1-D embedding vector (`[emb_dim]`) for `word`, falling back to [`UNK_ID`].
    pub fn lookup(&self, word: &str) -> Result<Tensor> {
        let id = self.vocab.unit2id(word);
        self.emb.narrow(0, id, 1)?.squeeze(0)
    }

    /// Converts this [`Pretrain`] table into a layer-5 [`Embedding`] registered under `scope`.
    pub fn to_embedding_layer(
        &self,
        scope: &ParamScope,
        padding_idx: Option<usize>,
        freeze: bool,
    ) -> Result<Embedding> {
        // DD:DQ-125 — Bridges Pretrain embeddings into Embedding::from_pretrained with freeze control.
        Embedding::from_pretrained(scope, self.emb.clone(), padding_idx, freeze)
    }

    /// Atomically saves this [`Pretrain`] table as a single canonical `.safetensors` file
    /// with the serialized layer-2 [`Vocab`] stored in `__metadata__`.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut tensors = BTreeMap::new();
        tensors.insert("emb".to_string(), self.emb.clone());
        let vocab_json = self.vocab.to_json_string_pretty()?;
        let metadata = CheckpointMetadata::new()
            .with_model_kind("pretrain")
            .with_config_entry("emb_dim", CheckpointValue::Int(self.emb_dim() as i64))
            .with_config_entry("vocab_size", CheckpointValue::Int(self.vocab_size() as i64))
            .with_extra_entry("vocab_json", CheckpointValue::String(vocab_json));
        save_safetensors(path, &tensors, &metadata)
    }

    /// Atomically saves this [`Pretrain`] table as a canonical `safetensors` bundle directory
    /// (`model.safetensors`, `metadata.json`, and `vocab.json`).
    pub fn save_bundle(&self, dir: impl AsRef<Path>) -> Result<()> {
        let mut mv = MultiVocab::new();
        mv.insert("word", VocabEntry::Base(self.vocab.clone()));
        let metadata = CheckpointMetadata::new()
            .with_model_kind("pretrain")
            .with_config_entry("emb_dim", CheckpointValue::Int(self.emb_dim() as i64))
            .with_config_entry("vocab_size", CheckpointValue::Int(self.vocab_size() as i64));
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(metadata)
            .with_vocab(mv);
        ckpt.insert_tensor("emb", self.emb.clone());
        save_checkpoint(dir, &ckpt)
    }
}

fn parse_vector_line(
    parts: &[&str],
    expected_dim: Option<usize>,
    line_num: usize,
) -> Result<(String, Vec<f32>)> {
    if parts.len() < 2 {
        return Err(StanzaError::layer(format!(
            "pretrained text line {line_num} has fewer than 2 whitespace-separated fields"
        )));
    }

    let word_end = if let Some(dim) = expected_dim {
        if parts.len() < dim + 1 {
            return Err(StanzaError::layer(format!(
                "pretrained text line {line_num} has {} fields, expected at least {} (word + {dim} floats)",
                parts.len(),
                dim + 1
            )));
        }
        parts.len() - dim
    } else {
        // Infer split point on first vector line: find rightmost token after index 0 that is not a finite float.
        let mut last_non_float = 0usize;
        for (idx, tok) in parts.iter().enumerate().skip(1) {
            match tok.parse::<f32>() {
                Ok(v) if v.is_finite() => {}
                _ => last_non_float = idx,
            }
        }
        let split = last_non_float + 1;
        if split >= parts.len() {
            return Err(StanzaError::layer(format!(
                "pretrained text line {line_num} contains no trailing finite vector components"
            )));
        }
        split
    };

    let word = parts[..word_end].join("\u{00a0}").replace(' ', "\u{00a0}");
    let mut vals = Vec::with_capacity(parts.len() - word_end);
    for tok in &parts[word_end..] {
        let v = tok.parse::<f32>().map_err(|err| {
            StanzaError::layer(format!(
                "pretrained text line {line_num} invalid float '{tok}': {err}"
            ))
        })?;
        if !v.is_finite() {
            return Err(StanzaError::layer(format!(
                "pretrained text line {line_num} contains non-finite value '{tok}'"
            )));
        }
        vals.push(v);
    }
    Ok((word, vals))
}

fn validate_pretrain_parts(vocab: &Vocab, emb: &Tensor, is_checkpoint: bool) -> Result<()> {
    let make_err = |msg: String| {
        if is_checkpoint {
            StanzaError::checkpoint(msg)
        } else {
            StanzaError::layer(msg)
        }
    };
    let dims = emb.dims();
    if dims.len() != 2 {
        return Err(make_err(format!(
            "Pretrain embedding tensor must be 2-D [vocab_size, emb_dim], got shape {}",
            emb.shape()
        )));
    }
    if !emb.dtype().is_float() {
        return Err(make_err(format!(
            "Pretrain embedding tensor must have floating-point dtype, got {}",
            emb.dtype()
        )));
    }
    if dims[1] == 0 {
        return Err(make_err(
            "Pretrain embedding dimensionality must be > 0, got 0".to_string(),
        ));
    }
    if dims[0] != vocab.len() {
        return Err(make_err(format!(
            "Pretrain embedding rows ({}) do not match vocab length ({})",
            dims[0],
            vocab.len()
        )));
    }
    if !emb.is_all_finite()? {
        return Err(make_err(
            "Pretrain embedding tensor contains non-finite (NaN/Inf) values".to_string(),
        ));
    }
    Ok(())
}

fn extract_pretrain_tensor(ckpt: &Checkpoint) -> Result<Tensor> {
    for key in ["emb", "embedding.weight", "weight"] {
        if let Some(t) = ckpt.get_tensor(key) {
            return Ok(t.clone());
        }
    }
    if ckpt.tensors.len() == 1
        && let Some(only) = ckpt.tensors.values().next()
    {
        return Ok(only.clone());
    }
    Err(StanzaError::checkpoint(
        "Pretrain checkpoint missing 'emb' tensor",
    ))
}

fn extract_pretrain_vocab(ckpt: &Checkpoint) -> Result<Vocab> {
    // 1. Bundle `vocab.json` (MultiVocab)
    if let Some(mv) = &ckpt.vocab {
        for key in ["word", "pretrain"] {
            if let Some(entry) = mv.get(key)
                && let Some(v) = entry.as_base()
            {
                return Ok(v.clone());
            }
        }
        for (_, entry) in mv.iter() {
            if let Some(v) = entry.as_base() {
                return Ok(v.clone());
            }
        }
    }

    // 2. Single-file safetensors `vocab_json` metadata
    if let Some(CheckpointValue::String(json)) = ckpt.metadata.extras.get("vocab_json") {
        return Vocab::from_json_str(json)
            .map_err(|err| StanzaError::checkpoint(format!("invalid Pretrain vocab_json: {err}")));
    }

    // 3. PyTorch `.pt` checkpoint `vocab` map (`_id2unit` / `id2unit`) or string list
    if let Some(val) = ckpt.metadata.extras.get("vocab") {
        return parse_checkpoint_value_vocab(val);
    }

    Err(StanzaError::checkpoint(
        "Pretrain checkpoint missing vocabulary metadata ('vocab' or 'vocab_json')",
    ))
}

pub(crate) fn parse_checkpoint_value_vocab(val: &CheckpointValue) -> Result<Vocab> {
    let (units_list, lang, lower) = match val {
        CheckpointValue::Map(map) => {
            let list = map
                .get("_id2unit")
                .or_else(|| map.get("id2unit"))
                .or_else(|| map.get("units"))
                .ok_or_else(|| {
                    StanzaError::checkpoint(
                        "checkpoint vocab dictionary missing '_id2unit' / 'id2unit' list",
                    )
                })?;
            let lang = match map.get("lang") {
                Some(CheckpointValue::String(s)) => s.clone(),
                _ => String::new(),
            };
            let lower = match map.get("lower") {
                Some(CheckpointValue::Bool(b)) => *b,
                _ => false,
            };
            (extract_string_list(list)?, lang, lower)
        }
        CheckpointValue::List(_) => (extract_string_list(val)?, String::new(), false),
        _ => {
            return Err(StanzaError::checkpoint(
                "checkpoint vocab metadata must be a dictionary or list of strings",
            ));
        }
    };

    if units_list.len() < VOCAB_PREFIX_SIZE {
        return Err(StanzaError::checkpoint(format!(
            "checkpoint vocab must contain at least {VOCAB_PREFIX_SIZE} prefix symbols, got {}",
            units_list.len()
        )));
    }
    for (idx, expected) in VOCAB_PREFIX.iter().enumerate() {
        if units_list[idx] != *expected {
            return Err(StanzaError::checkpoint(format!(
                "checkpoint vocab expected '{expected}' at index {idx}, got '{}'",
                units_list[idx]
            )));
        }
    }
    let vocab = Vocab::from_units(&units_list[VOCAB_PREFIX_SIZE..], lang, lower);
    if vocab.len() != units_list.len() {
        return Err(StanzaError::checkpoint(format!(
            "checkpoint vocab contains duplicate entries ({} raw vs {} unique)",
            units_list.len(),
            vocab.len()
        )));
    }
    Ok(vocab)
}

fn extract_string_list(val: &CheckpointValue) -> Result<Vec<String>> {
    let CheckpointValue::List(items) = val else {
        return Err(StanzaError::checkpoint(
            "expected list of strings in checkpoint vocab",
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            CheckpointValue::String(s) => out.push(s.clone()),
            _ => {
                return Err(StanzaError::checkpoint(
                    "checkpoint vocab entry must be a string",
                ));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ParamStore;
    use crate::tensor::ExecutionMode;
    use std::fs::File;
    use std::io::{Cursor, Write};
    use std::sync::atomic::{AtomicU64, Ordering};

    static PRETRAIN_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = PRETRAIN_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_nn_pretrain_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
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

    fn build_pretrain_object_pickle(
        vocab_units: &[&str],
        values: &[f32],
        shape: &[usize],
    ) -> Vec<u8> {
        let mut pkl = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02]);
        pkl.push(b'}');
        pkl.push(b'(');

        // "vocab": {"_id2unit": [...], "lang": "en", "lower": False}
        push_binunicode(&mut pkl, "vocab");
        pkl.push(b'}');
        pkl.push(b'(');
        push_binunicode(&mut pkl, "_id2unit");
        pkl.push(b']');
        pkl.push(b'(');
        for &u in vocab_units {
            push_binunicode(&mut pkl, u);
        }
        pkl.push(b'e');
        push_binunicode(&mut pkl, "lang");
        push_binunicode(&mut pkl, "en");
        push_binunicode(&mut pkl, "lower");
        pkl.push(0x89);
        pkl.push(b'u');

        // "emb": _rebuild_tensor_v2(...)
        push_binunicode(&mut pkl, "emb");
        push_global(&mut pkl, "torch._utils", "_rebuild_tensor_v2");
        pkl.push(b'(');
        pkl.push(b'(');
        push_binunicode(&mut pkl, "storage");
        push_global(&mut pkl, "torch", "FloatStorage");
        push_binunicode(&mut pkl, "0");
        push_binunicode(&mut pkl, "cpu");
        pkl.push(b'J');
        pkl.extend_from_slice(&(values.len() as i32).to_le_bytes());
        pkl.push(b't');
        pkl.push(b'Q');
        pkl.extend_from_slice(&[b'K', 0]);
        pkl.push(b'(');
        for &d in shape {
            pkl.push(b'J');
            pkl.extend_from_slice(&(d as i32).to_le_bytes());
        }
        pkl.push(b't');
        pkl.push(b'(');
        pkl.push(b'J');
        pkl.extend_from_slice(&(shape[1] as i32).to_le_bytes());
        pkl.push(b'J');
        pkl.extend_from_slice(&1i32.to_le_bytes());
        pkl.push(b't');
        pkl.push(0x89);
        push_global(&mut pkl, "collections", "OrderedDict");
        pkl.push(b')');
        pkl.push(b'R');
        pkl.push(b't');
        pkl.push(b'R');

        pkl.push(b'u');
        pkl.push(b'.');
        pkl
    }

    fn write_pretrain_zip_pt(path: &Path, vocab_units: &[&str], values: &[f32], shape: &[usize]) {
        let pkl = build_pretrain_object_pickle(vocab_units, values, shape);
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
        zip.finish().unwrap();
    }

    fn write_pretrain_legacy_pt(
        path: &Path,
        vocab_units: &[&str],
        values: &[f32],
        shape: &[usize],
    ) {
        let mut stream = Vec::new();
        // #0 magic
        stream.extend_from_slice(&[0x80, 0x02, 0x8a, 10]);
        stream.extend_from_slice(&[0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19]);
        stream.push(b'.');
        // #1 protocol 1001
        stream.extend_from_slice(&[0x80, 0x02, b'M']);
        stream.extend_from_slice(&1001u16.to_le_bytes());
        stream.push(b'.');
        // #2 sys_info
        stream.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
        push_binunicode(&mut stream, "little_endian");
        stream.push(0x88);
        stream.extend_from_slice(b"u.");
        // #3 object pickle
        stream.extend_from_slice(&build_pretrain_object_pickle(vocab_units, values, shape));
        // #4 storage_keys
        stream.extend_from_slice(&[0x80, 0x02, b']', b'(']);
        push_binunicode(&mut stream, "0");
        stream.extend_from_slice(b"e.");
        // storage header + payload
        stream.extend_from_slice(&(values.len() as i64).to_le_bytes());
        for &v in values {
            stream.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, stream).unwrap();
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pretrain_types_are_send_and_sync() {
        assert_send_sync::<PretrainTextOptions>();
        assert_send_sync::<Pretrain>();
    }

    #[test]
    fn pretrain_text_reader_handles_header_unk_spaces_and_max_vocab() {
        let dev = ComputeDevice::cpu();
        let text = "\
5 3
<unk> 0.5 0.5 0.5
hello 1.0 2.0 3.0
new york 4.0 5.0 6.0
world 7.0 8.0 9.0
ignored 10.0 11.0 12.0
";
        let opts = PretrainTextOptions::new()
            .with_lang("en")
            .with_max_vocab(Some(6)); // 4 VOCAB_PREFIX + 2 words ("hello", "new\u{00a0}york")
        let pt = Pretrain::from_text_reader(Cursor::new(text), &opts, &dev).unwrap();

        assert_eq!(pt.vocab_size(), 6);
        assert_eq!(pt.emb_dim(), 3);
        assert_eq!(pt.vocab().units()[0], "<PAD>");
        assert_eq!(pt.vocab().units()[1], "<UNK>");
        assert_eq!(pt.vocab().units()[4], "hello");
        assert_eq!(pt.vocab().units()[5], "new\u{00a0}york");
        assert!(!pt.vocab().contains("world"));

        // Prefix row 0 (<PAD>) is zeros; row 1 (<UNK>) received "<unk>" vector [0.5, 0.5, 0.5].
        assert_eq!(
            pt.lookup("<PAD>").unwrap().to_vec_f32().unwrap(),
            vec![0.0, 0.0, 0.0]
        );
        assert_eq!(
            pt.lookup("<UNK>").unwrap().to_vec_f32().unwrap(),
            vec![0.5, 0.5, 0.5]
        );
        assert_eq!(
            pt.lookup("oov_word").unwrap().to_vec_f32().unwrap(),
            vec![0.5, 0.5, 0.5]
        );
        assert_eq!(
            pt.lookup("hello").unwrap().to_vec_f32().unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            pt.lookup("new\u{00a0}york").unwrap().to_vec_f32().unwrap(),
            vec![4.0, 5.0, 6.0]
        );

        // Bridge into frozen Embedding layer.
        let store = ParamStore::new(dev.clone(), DType::F32);
        let emb_layer = pt
            .to_embedding_layer(&store.scope("word_emb"), Some(0), true)
            .unwrap();
        assert!(!emb_layer.weight().requires_grad());
        let ids = Tensor::from_slice_u32(&[0, 4, 5], [1, 3], &dev).unwrap();
        let out = emb_layer.forward(&ids, ExecutionMode::Eval).unwrap();
        assert_eq!(out.dims(), vec![1, 3, 3]);
        assert_eq!(
            out.to_vec_f32().unwrap(),
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn pretrain_loads_safetensors_zip_pt_and_legacy_pt_and_validates_errors() {
        let dir = temp_dir("formats");
        let dev = ComputeDevice::cpu();
        let vocab_units = ["<PAD>", "<UNK>", "<EMPTY>", "<ROOT>", "cat", "dog"];
        let vals = [
            0.0f32, 0.0, // PAD
            0.1, 0.2, // UNK
            0.0, 0.0, // EMPTY
            0.0, 0.0, // ROOT
            1.0, 2.0, // cat
            3.0, 4.0, // dog
        ];

        let vocab = Vocab::from_units(["cat", "dog"], "en", false);
        let emb = Tensor::from_slice_f32(&vals, [6, 2], &dev).unwrap();
        let pt = Pretrain::from_parts(vocab.clone(), emb).unwrap();

        // 1. Single-file safetensors round-trip
        let st_path = dir.join("pretrain.safetensors");
        pt.save_safetensors(&st_path).unwrap();
        let loaded_st = Pretrain::load(&st_path, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(loaded_st.vocab(), &vocab);
        assert_eq!(loaded_st.emb().to_vec_f32().unwrap(), vals.to_vec());

        // 2. Bundle directory round-trip
        let bundle_dir = dir.join("pretrain_bundle");
        pt.save_bundle(&bundle_dir).unwrap();
        let loaded_bundle = Pretrain::load(&bundle_dir, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(loaded_bundle.vocab(), &vocab);
        assert_eq!(loaded_bundle.emb().to_vec_f32().unwrap(), vals.to_vec());

        // 3. PyTorch ZIP .pt
        let zip_pt = dir.join("pretrain_zip.pt");
        write_pretrain_zip_pt(&zip_pt, &vocab_units, &vals, &[6, 2]);
        let loaded_zip = Pretrain::load(&zip_pt, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(loaded_zip.vocab().units(), vocab.units());
        assert_eq!(loaded_zip.emb().to_vec_f32().unwrap(), vals.to_vec());

        // 4. PyTorch legacy sequential .pt
        let legacy_pt = dir.join("pretrain_legacy.pt");
        write_pretrain_legacy_pt(&legacy_pt, &vocab_units, &vals, &[6, 2]);
        let loaded_legacy = Pretrain::load(&legacy_pt, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(loaded_legacy.vocab().units(), vocab.units());
        assert_eq!(loaded_legacy.emb().to_vec_f32().unwrap(), vals.to_vec());

        // Validation errors -> E404 for from_parts.
        let bad_rows = Tensor::zeros([5, 2], DType::F32, &dev).unwrap();
        assert_eq!(
            Pretrain::from_parts(vocab.clone(), bad_rows)
                .unwrap_err()
                .code(),
            "E404"
        );
        let nan_emb = Tensor::full(f64::NAN, [6, 2], DType::F32, &dev).unwrap();
        assert_eq!(
            Pretrain::from_parts(vocab, nan_emb).unwrap_err().code(),
            "E404"
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
