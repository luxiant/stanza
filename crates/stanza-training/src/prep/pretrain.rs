//! Plain-text and checkpoint static word-vector (`Pretrain`) builder and converter.
//!
//! Aligns with `stanza/models/common/pretrain.py` and `vector_files.py`:
//! - Automatically skips an optional leading 2-column integer header (`<rows> <cols>`).
//! - Replaces interior spaces inside multi-word entries with `"\u{00a0}"`.
//! - Loads `<unk>` / `<UNK>` rows directly into `UNK_ID` (row `1`).
//! - Enforces `max_vocab` inclusive of the 4 `VOCAB_PREFIX` rows.
//! - Supports corpus `filter_vocab` with exact-first and optional `lowercase_fallback`.
//! - Supports `l2_normalize` while leaving zero-norm vectors unchanged to avoid `NaN`.

// DD:DQ-218 — Implements plain-text and checkpoint Pretrain filtering, L2 normalization, and atomic safetensors export.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_resf_doc::vocab::{UNK_ID, VOCAB_PREFIX, VOCAB_PREFIX_SIZE, Vocab};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::device::{ComputeDevice, DType};
use stanza_resf_nn::pretrain::Pretrain;
use stanza_resf_nn::tensor::Tensor;
use stanza_resf_nn::weights::CheckpointLoadOptions;

/// Configuration governing static pretrained word-vector construction and conversion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PretrainBuildConfig {
    /// Language or shorthand tag recorded in the constructed `Vocab`.
    pub lang: String,
    /// When `true`, lowercases every entry in the resulting vocabulary.
    pub lower: bool,
    /// Optional upper bound on total vocabulary size **inclusive** of the 4 `VOCAB_PREFIX` rows.
    pub max_vocab: Option<usize>,
    /// Optional target vocabulary filter retaining only matching words.
    pub filter_vocab: Option<BTreeSet<String>>,
    /// When `true` (default), `filter_vocab` keeps exact matches first and falls back to lowercase matching.
    pub lowercase_fallback: bool,
    /// When `true`, L2-normalizes each non-zero vector row (zero-norm rows stay zero to avoid `NaN`).
    pub l2_normalize: bool,
    /// Optional required embedding dimensionality; mismatches are rejected with `E511`.
    pub expected_dim: Option<usize>,
    /// Floating-point storage dtype for the exported embedding matrix (`"f32"`, `"f64"`, `"f16"`, `"bf16"`).
    pub dtype: String,
    /// When `true`, saves output as a canonical `safetensors` bundle directory; otherwise writes a single `.safetensors` file.
    pub save_as_bundle: bool,
}

impl Default for PretrainBuildConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PretrainBuildConfig {
    /// Creates a [`PretrainBuildConfig`] with canonical defaults.
    pub fn new() -> Self {
        Self {
            lang: String::new(),
            lower: false,
            max_vocab: None,
            filter_vocab: None,
            lowercase_fallback: true,
            l2_normalize: false,
            expected_dim: None,
            dtype: "f32".to_string(),
            save_as_bundle: false,
        }
    }

    /// Sets the language tag.
    pub fn with_lang(mut self, lang: impl Into<String>) -> Self {
        self.lang = lang.into();
        self
    }

    /// Sets lowercase normalization for the output vocabulary.
    pub const fn with_lower(mut self, lower: bool) -> Self {
        self.lower = lower;
        self
    }

    /// Sets the total vocabulary cap inclusive of the 4 `VOCAB_PREFIX` rows.
    pub const fn with_max_vocab(mut self, max_vocab: Option<usize>) -> Self {
        self.max_vocab = max_vocab;
        self
    }

    /// Sets an optional target word filter set.
    pub fn with_filter_vocab(mut self, filter: Option<BTreeSet<String>>) -> Self {
        self.filter_vocab = filter;
        self
    }

    /// Sets lowercase fallback matching for [`Self::filter_vocab`].
    pub const fn with_lowercase_fallback(mut self, lowercase_fallback: bool) -> Self {
        self.lowercase_fallback = lowercase_fallback;
        self
    }

    /// Enables or disables L2 row normalization.
    pub const fn with_l2_normalize(mut self, l2_normalize: bool) -> Self {
        self.l2_normalize = l2_normalize;
        self
    }

    /// Enforces an exact embedding vector dimension.
    pub const fn with_expected_dim(mut self, expected_dim: Option<usize>) -> Self {
        self.expected_dim = expected_dim;
        self
    }

    /// Sets target storage dtype (`"f32"`, `"f64"`, `"f16"`, or `"bf16"`).
    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = match dtype {
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            _ => "invalid",
        }
        .to_string();
        self
    }

    /// Controls whether output is persisted as a bundle directory (`true`) or single `.safetensors` file (`false`).
    pub const fn with_save_as_bundle(mut self, save_as_bundle: bool) -> Self {
        self.save_as_bundle = save_as_bundle;
        self
    }

    fn resolve_dtype(&self) -> Result<DType> {
        match self.dtype.trim().to_ascii_lowercase().as_str() {
            "f32" | "float32" => Ok(DType::F32),
            "f64" | "float64" => Ok(DType::F64),
            "f16" | "float16" => Ok(DType::F16),
            "bf16" | "bfloat16" => Ok(DType::BF16),
            other => Err(StanzaError::dataset(format!(
                "PretrainBuildConfig::dtype must be a floating-point dtype (f32/f64/f16/bf16), got '{other}'"
            ))),
        }
    }

    fn validate(&self) -> Result<DType> {
        let dtype = self.resolve_dtype()?;
        if let Some(cap) = self.max_vocab
            && cap < VOCAB_PREFIX_SIZE
        {
            return Err(StanzaError::dataset(format!(
                "PretrainBuildConfig::max_vocab ({cap}) must be >= VOCAB_PREFIX_SIZE ({VOCAB_PREFIX_SIZE})"
            )));
        }
        if let Some(dim) = self.expected_dim
            && dim == 0
        {
            return Err(StanzaError::dataset(
                "PretrainBuildConfig::expected_dim must be >= 1",
            ));
        }
        Ok(dtype)
    }
}

/// Summary report produced by [`build_pretrain_from_reader`], [`build_pretrain_from_text`],
/// and [`convert_pretrain_checkpoint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PretrainBuildReport {
    /// Total vocabulary size including the 4 `VOCAB_PREFIX` rows.
    pub vocab_size: usize,
    /// Embedding vector dimension.
    pub emb_dim: usize,
    /// Number of non-prefix words retained.
    pub kept_words: usize,
    /// Number of input vector entries excluded by `filter_vocab`, `max_vocab`, or deduplication.
    pub filtered_out_words: usize,
    /// Whether row `UNK_ID` (`1`) was populated from an explicit `<unk>` / `<UNK>` entry.
    pub unk_initialized_from_input: bool,
    /// Whether L2 normalization was applied to non-zero rows.
    pub l2_normalized: bool,
    /// Destination path written on disk, if persistence was requested.
    pub output_path: Option<PathBuf>,
}

/// Builds a [`Pretrain`] from any plain-text word2vec, GloVe, or fastText buffered reader.
///
/// # Errors
///
/// Returns [`StanzaError::Dataset`] (`E511`) on empty input, dimension mismatch, malformed rows,
/// or non-finite floating-point values.
pub fn build_pretrain_from_reader<R: BufRead>(
    reader: R,
    config: &PretrainBuildConfig,
    device: &ComputeDevice,
) -> Result<(Pretrain, PretrainBuildReport)> {
    // DD:DQ-218 — Parses plain-text word vectors with optional header skip, interior-space normalization, filtering, and L2 norm.
    let target_dtype = config.validate()?;
    let lower_filter: Option<BTreeSet<String>> = config.filter_vocab.as_ref().map(|set| {
        if config.lowercase_fallback {
            set.iter().map(|s| s.to_lowercase()).collect()
        } else {
            BTreeSet::new()
        }
    });

    let mut inferred_dim: Option<usize> = config.expected_dim;
    let mut first_non_empty = true;
    let mut words: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut unk_row: Option<Vec<f32>> = None;
    let mut filtered_out_words: usize = 0;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res
            .map_err(|err| StanzaError::io("read pretrained word vector stream", None, err))?;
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
                if let Some(req_dim) = config.expected_dim
                    && declared_dim != req_dim
                {
                    return Err(StanzaError::dataset(format!(
                        "pretrain header declared dimension {declared_dim}, expected {req_dim}"
                    )));
                }
                inferred_dim = Some(declared_dim);
                continue;
            }
        }

        let (raw_word, mut vec_vals) = parse_vector_line(&parts, inferred_dim, line_idx + 1)?;
        if inferred_dim.is_none() {
            inferred_dim = Some(vec_vals.len());
        }

        if config.l2_normalize {
            l2_normalize_in_place(&mut vec_vals);
        }

        if raw_word == "<unk>" || raw_word == "<UNK>" {
            if unk_row.is_none() {
                unk_row = Some(vec_vals);
            }
            continue;
        }

        if VOCAB_PREFIX.contains(&raw_word.as_str()) {
            filtered_out_words = filtered_out_words.saturating_add(1);
            continue;
        }

        if let Some(ref filter) = config.filter_vocab {
            let exact_hit = filter.contains(&raw_word);
            let lower_hit = config.lowercase_fallback
                && lower_filter
                    .as_ref()
                    .is_some_and(|lf| lf.contains(&raw_word.to_lowercase()));
            if !exact_hit && !lower_hit {
                filtered_out_words = filtered_out_words.saturating_add(1);
                continue;
            }
        }

        if let Some(cap) = config.max_vocab
            && VOCAB_PREFIX_SIZE + words.len() >= cap
        {
            filtered_out_words = filtered_out_words.saturating_add(1);
            continue;
        }

        let normalized = if config.lower {
            raw_word.to_lowercase()
        } else {
            raw_word
        };
        if VOCAB_PREFIX.contains(&normalized.as_str()) || !seen.insert(normalized.clone()) {
            filtered_out_words = filtered_out_words.saturating_add(1);
            continue;
        }

        words.push(normalized);
        rows.push(vec_vals);
    }

    let emb_dim = inferred_dim.ok_or_else(|| {
        StanzaError::dataset("pretrained word vector input contained no vector entries")
    })?;
    if rows.is_empty() && unk_row.is_none() {
        return Err(StanzaError::dataset(
            "pretrained word vector input yielded zero retained entries",
        ));
    }

    let pretrain = assemble_pretrain(
        &words,
        &rows,
        unk_row.as_deref(),
        emb_dim,
        &config.lang,
        config.lower,
        target_dtype,
        device,
    )?;

    let report = PretrainBuildReport {
        vocab_size: pretrain.vocab_size(),
        emb_dim,
        kept_words: words.len(),
        filtered_out_words,
        unk_initialized_from_input: unk_row.is_some(),
        l2_normalized: config.l2_normalize,
        output_path: None,
    };

    Ok((pretrain, report))
}

/// Reads a plain-text word2vec / GloVe / fastText file, builds a [`Pretrain`], and optionally
/// persists it atomically to `output_path` in canonical `safetensors` format.
pub fn build_pretrain_from_text(
    input_path: impl AsRef<Path>,
    output_path: Option<&Path>,
    config: &PretrainBuildConfig,
    device: &ComputeDevice,
) -> Result<(Pretrain, PretrainBuildReport)> {
    let in_ref = input_path.as_ref();
    let file = File::open(in_ref).map_err(|err| {
        StanzaError::io(
            "open plain-text pretrained vector file",
            Some(in_ref.to_path_buf()),
            err,
        )
    })?;
    let reader = BufReader::new(file);
    let (pretrain, mut report) = build_pretrain_from_reader(reader, config, device)?;

    if let Some(out) = output_path {
        persist_pretrain(&pretrain, out, config.save_as_bundle)?;
        report.output_path = Some(out.to_path_buf());
    }
    Ok((pretrain, report))
}

/// Loads an existing `.pt` or `safetensors` [`Pretrain`] checkpoint, applies filtering /
/// capping / L2 normalization from `config`, and writes a canonical `safetensors` output atomically.
pub fn convert_pretrain_checkpoint(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    config: &PretrainBuildConfig,
    device: &ComputeDevice,
) -> Result<(Pretrain, PretrainBuildReport)> {
    // DD:DQ-218 — Converts legacy .pt or safetensors pretrains into filtered, normalized canonical safetensors.
    let target_dtype = config.validate()?;
    let opts = CheckpointLoadOptions::new().with_device(device.clone());
    let loaded = Pretrain::load(input_path, &opts)?;
    let emb_dim = loaded.emb_dim();
    if let Some(req_dim) = config.expected_dim
        && emb_dim != req_dim
    {
        return Err(StanzaError::dataset(format!(
            "loaded pretrain dimension {emb_dim} does not match expected_dim {req_dim}"
        )));
    }

    let emb_f32 = if loaded.emb().dtype() == DType::F32 {
        loaded.emb().clone()
    } else {
        loaded.emb().to_dtype(DType::F32)?
    };
    let flat = emb_f32.to_vec_f32()?;
    for &v in &flat {
        if !v.is_finite() {
            return Err(StanzaError::dataset(
                "loaded pretrain embedding contains non-finite values",
            ));
        }
    }

    let lower_filter: Option<BTreeSet<String>> = config.filter_vocab.as_ref().map(|set| {
        if config.lowercase_fallback {
            set.iter().map(|s| s.to_lowercase()).collect()
        } else {
            BTreeSet::new()
        }
    });

    let unk_slice = &flat[UNK_ID * emb_dim..(UNK_ID + 1) * emb_dim];
    let mut unk_vec = unk_slice.to_vec();
    let unk_non_zero = unk_vec.iter().any(|&v| v != 0.0);
    if config.l2_normalize && unk_non_zero {
        l2_normalize_in_place(&mut unk_vec);
    }

    let mut words: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut filtered_out_words: usize = 0;

    let src_vocab = loaded.vocab();
    for id in VOCAB_PREFIX_SIZE..src_vocab.len() {
        let unit = src_vocab.id2unit(id)?;
        let mut row = flat[id * emb_dim..(id + 1) * emb_dim].to_vec();
        if config.l2_normalize {
            l2_normalize_in_place(&mut row);
        }

        if let Some(ref filter) = config.filter_vocab {
            let exact_hit = filter.contains(unit);
            let lower_hit = config.lowercase_fallback
                && lower_filter
                    .as_ref()
                    .is_some_and(|lf| lf.contains(&unit.to_lowercase()));
            if !exact_hit && !lower_hit {
                filtered_out_words = filtered_out_words.saturating_add(1);
                continue;
            }
        }

        if let Some(cap) = config.max_vocab
            && VOCAB_PREFIX_SIZE + words.len() >= cap
        {
            filtered_out_words = filtered_out_words.saturating_add(1);
            continue;
        }

        let normalized = if config.lower {
            unit.to_lowercase()
        } else {
            unit.to_string()
        };
        if VOCAB_PREFIX.contains(&normalized.as_str()) || !seen.insert(normalized.clone()) {
            filtered_out_words = filtered_out_words.saturating_add(1);
            continue;
        }
        words.push(normalized);
        rows.push(row);
    }

    if rows.is_empty() && !unk_non_zero {
        return Err(StanzaError::dataset(
            "pretrain conversion yielded zero retained words after filtering",
        ));
    }

    let lang = if config.lang.is_empty() {
        src_vocab.lang()
    } else {
        config.lang.as_str()
    };

    let pretrain = assemble_pretrain(
        &words,
        &rows,
        if unk_non_zero { Some(&unk_vec) } else { None },
        emb_dim,
        lang,
        config.lower,
        target_dtype,
        device,
    )?;

    let out_ref = output_path.as_ref();
    persist_pretrain(&pretrain, out_ref, config.save_as_bundle)?;

    let report = PretrainBuildReport {
        vocab_size: pretrain.vocab_size(),
        emb_dim,
        kept_words: words.len(),
        filtered_out_words,
        unk_initialized_from_input: unk_non_zero,
        l2_normalized: config.l2_normalize,
        output_path: Some(out_ref.to_path_buf()),
    };

    Ok((pretrain, report))
}

#[allow(clippy::too_many_arguments)]
fn assemble_pretrain(
    words: &[String],
    rows: &[Vec<f32>],
    unk_row: Option<&[f32]>,
    emb_dim: usize,
    lang: &str,
    lower: bool,
    target_dtype: DType,
    device: &ComputeDevice,
) -> Result<Pretrain> {
    let vocab = Vocab::from_units(words, lang, lower);
    let total_rows = vocab.len();
    let mut flat = vec![0.0_f32; total_rows * emb_dim];

    if let Some(unk_vec) = unk_row {
        let start = UNK_ID * emb_dim;
        flat[start..start + emb_dim].copy_from_slice(unk_vec);
    }
    for (idx, row) in rows.iter().enumerate() {
        let start = (VOCAB_PREFIX_SIZE + idx) * emb_dim;
        flat[start..start + emb_dim].copy_from_slice(row);
    }

    let emb_f32 = Tensor::from_slice_f32(&flat, [total_rows, emb_dim], device)?;
    let emb = if target_dtype == DType::F32 {
        emb_f32
    } else {
        emb_f32.to_dtype(target_dtype)?
    };
    Pretrain::from_parts(vocab, emb)
}

fn persist_pretrain(pretrain: &Pretrain, out: &Path, save_as_bundle: bool) -> Result<()> {
    if save_as_bundle {
        pretrain.save_bundle(out)
    } else {
        pretrain.save_safetensors(out)
    }
}

fn l2_normalize_in_place(vals: &mut [f32]) {
    let sq_sum: f64 = vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if sq_sum > 0.0 && sq_sum.is_finite() {
        let inv_norm = (1.0 / sq_sum.sqrt()) as f32;
        for v in vals.iter_mut() {
            *v *= inv_norm;
        }
    }
}

fn parse_vector_line(
    parts: &[&str],
    expected_dim: Option<usize>,
    line_num: usize,
) -> Result<(String, Vec<f32>)> {
    if parts.len() < 2 {
        return Err(StanzaError::dataset(format!(
            "pretrain line {line_num} has fewer than 2 whitespace-separated fields"
        )));
    }

    let split_idx = if let Some(dim) = expected_dim {
        if parts.len() <= dim {
            return Err(StanzaError::dataset(format!(
                "pretrain line {line_num} dimension mismatch: expected {dim} floats plus word token, found {} fields",
                parts.len()
            )));
        }
        parts.len() - dim
    } else {
        // Without a known dimension, treat the first token as the word and remaining tokens as floats.
        1
    };

    let raw_word = parts[..split_idx].join("\u{00a0}");
    if raw_word.is_empty() {
        return Err(StanzaError::dataset(format!(
            "pretrain line {line_num} has an empty word token"
        )));
    }

    let mut values = Vec::with_capacity(parts.len() - split_idx);
    for &tok in &parts[split_idx..] {
        let val = tok.parse::<f32>().map_err(|_| {
            StanzaError::dataset(format!(
                "pretrain line {line_num} contains invalid float '{tok}'"
            ))
        })?;
        if !val.is_finite() {
            return Err(StanzaError::dataset(format!(
                "pretrain line {line_num} contains non-finite float '{tok}'"
            )));
        }
        values.push(val);
    }

    if let Some(dim) = expected_dim
        && values.len() != dim
    {
        return Err(StanzaError::dataset(format!(
            "pretrain line {line_num} has dimension {}, expected {dim}",
            values.len()
        )));
    }
    if values.is_empty() {
        return Err(StanzaError::dataset(format!(
            "pretrain line {line_num} has zero vector dimensions"
        )));
    }

    Ok((raw_word, values))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pretrain_types_are_send_and_sync() {
        assert_send_sync::<PretrainBuildConfig>();
        assert_send_sync::<PretrainBuildReport>();
    }

    #[test]
    fn build_pretrain_handles_header_unk_interior_space_filter_and_l2_zero_guard() {
        let text = "\
6 3
<unk> 3.0 4.0 0.0
Apple 1.0 0.0 0.0
banana 0.0 0.0 0.0
New York 0.0 3.0 4.0
ignored 9.0 9.0 9.0
";
        let mut filter = BTreeSet::new();
        filter.insert("Apple".to_string());
        filter.insert("BANANA".to_string()); // tests lowercase_fallback matching "banana"
        filter.insert("New\u{00a0}York".to_string());

        let cfg = PretrainBuildConfig::new()
            .with_lang("en")
            .with_filter_vocab(Some(filter))
            .with_lowercase_fallback(true)
            .with_l2_normalize(true);

        let (pt, report) =
            build_pretrain_from_reader(Cursor::new(text), &cfg, &ComputeDevice::cpu()).unwrap();
        assert_eq!(report.emb_dim, 3);
        assert_eq!(report.kept_words, 3);
        assert_eq!(report.filtered_out_words, 1);
        assert!(report.unk_initialized_from_input);
        assert!(report.l2_normalized);
        assert_eq!(pt.vocab_size(), VOCAB_PREFIX_SIZE + 3);

        let flat = pt.emb().to_vec_f32().unwrap();
        // UNK row normalized from [3, 4, 0] -> [0.6, 0.8, 0.0]
        assert!((flat[UNK_ID * 3] - 0.6).abs() < 1e-5);
        assert!((flat[UNK_ID * 3 + 1] - 0.8).abs() < 1e-5);

        // Zero vector ("banana") must stay finite zeros, never NaN.
        let banana_id = pt.vocab().unit2id("banana");
        assert!(banana_id >= VOCAB_PREFIX_SIZE);
        for d in 0..3 {
            let v = flat[banana_id * 3 + d];
            assert!(v.is_finite());
            assert_eq!(v, 0.0);
        }

        // Interior space word ("New\u{00a0}York") normalized to unit norm.
        let ny_id = pt.vocab().unit2id("New\u{00a0}York");
        assert!(ny_id >= VOCAB_PREFIX_SIZE);
        assert!((flat[ny_id * 3 + 1] - 0.6).abs() < 1e-5);
        assert!((flat[ny_id * 3 + 2] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn pretrain_rejects_empty_dim_mismatch_and_non_finite_with_e511() {
        let cfg = PretrainBuildConfig::new();
        let dev = ComputeDevice::cpu();

        let err_empty = build_pretrain_from_reader(Cursor::new("   \n"), &cfg, &dev).unwrap_err();
        assert_eq!(err_empty.code(), "E511");

        let bad_dim = "2 3\nhello 1.0 2.0\n";
        let err_dim = build_pretrain_from_reader(Cursor::new(bad_dim), &cfg, &dev).unwrap_err();
        assert_eq!(err_dim.code(), "E511");

        let bad_nan = "hello 1.0 NaN 2.0\n";
        let err_nan = build_pretrain_from_reader(Cursor::new(bad_nan), &cfg, &dev).unwrap_err();
        assert_eq!(err_nan.code(), "E511");
    }

    #[test]
    fn build_pretrain_text_and_convert_checkpoint_roundtrip() {
        let dir =
            std::env::temp_dir().join(format!("stanza_pretrain_prep_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let txt_path = dir.join("vecs.txt");
        let st_path = dir.join("pretrain.safetensors");
        let bundle_dir = dir.join("pretrain_bundle");
        std::fs::write(&txt_path, "3 2\ncat 3.0 4.0\ndog 0.0 5.0\nbird 1.0 0.0\n").unwrap();

        let dev = ComputeDevice::cpu();
        let cfg = PretrainBuildConfig::new().with_lang("en");
        let (pt, rep) = build_pretrain_from_text(&txt_path, Some(&st_path), &cfg, &dev).unwrap();
        assert_eq!(rep.vocab_size, VOCAB_PREFIX_SIZE + 3);
        assert!(st_path.is_file());
        assert_eq!(pt.emb_dim(), 2);

        let conv_cfg = PretrainBuildConfig::new()
            .with_max_vocab(Some(VOCAB_PREFIX_SIZE + 2))
            .with_l2_normalize(true)
            .with_save_as_bundle(true);
        let (pt2, rep2) =
            convert_pretrain_checkpoint(&st_path, &bundle_dir, &conv_cfg, &dev).unwrap();
        assert_eq!(rep2.vocab_size, VOCAB_PREFIX_SIZE + 2);
        assert_eq!(pt2.vocab_size(), VOCAB_PREFIX_SIZE + 2);
        assert!(bundle_dir.is_dir());

        let reloaded = Pretrain::load(&bundle_dir, &CheckpointLoadOptions::new()).unwrap();
        assert_eq!(reloaded.vocab_size(), VOCAB_PREFIX_SIZE + 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
