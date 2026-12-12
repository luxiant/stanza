//! Pure-Rust character-level BiLSTM(+CRF) morphological segmenter (`MorphSegModel`, `DQ-155`).
//!
//! Canonical parameter layout (`STOP-0` ruling 6):
//! - `char_emb.weight`: character `Embedding(char_vocab_size, char_emb_dim, padding_idx=PAD_ID)`
//! - `encoder.*`: multi-layer bidirectional `BiLstm` (`PackedSequence`)
//! - `tag_clf.{weight, bias}`: `Linear(hidden_dim * 2, tag_vocab_size)`
//! - `crf._transitions`: optional `LinearChainCrf` when `use_crf == true`
//!
//! Supports single-struct inference (`forward`, `segment_words`, `segment_to_string`),
//! differentiable training (`forward_loss` + `Tensor::backward()`), and round-trip loading
//! across canonical `safetensors` bundles, PyTorch ZIP `.pt`, and legacy sequential `.pt`.

// DD:DQ-155 — Implements pure-Rust MorphSegModel with character BiLSTM, optional CRF, BMES boundary decoding, and casing/punctuation safeguards.
// DD:DQ-138 — Owns ParamStore and supports canonical safetensors bundles plus PyTorch .pt checkpoints.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_doc::vocab::{CharVocab, MultiVocab, PAD_ID, VOCAB_PREFIX_SIZE, Vocab, VocabEntry};
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    BiLstm, Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata,
    CheckpointValue, ComputeDevice, CrfConfig, DeterministicRng, Dropout, Embedding, ExecutionMode,
    Linear, LinearChainCrf, LstmConfig, ParamStore, Tensor, save_checkpoint,
};

use crate::common::{
    ConfigReader, extract_multi_vocab, load_model_bundle, new_param_store, nll_loss_with_ignore,
    sort_by_length_desc, unsort_vec, usize_slice_to_u32_tensor,
};

/// Default morpheme delimiter matching upstream `MorphSegProcessor` (`" @@"`).
pub const DEFAULT_MORPHSEG_DELIMITER: &str = " @@";

/// Default word batch size for [`MorphSegModel`].
pub const DEFAULT_MORPHSEG_BATCH_SIZE: usize = 64;

/// Canonical BMES character boundary tags used by [`MorphSegModel`].
pub const MORPHSEG_BMES_TAGS: [&str; 4] = ["B", "M", "E", "S"];

/// Builds the canonical BMES tag [`Vocab`] (`<PAD>`, `<UNK>`, `<EMPTY>`, `<ROOT>`, `B`, `M`, `E`, `S`).
pub fn build_default_bmes_vocab() -> Vocab {
    Vocab::from_units(MORPHSEG_BMES_TAGS, "", false)
}

/// Returns `true` if `word` is non-empty and contains only non-alphanumeric characters
/// (punctuation/symbols preserved unsegmented).
pub fn is_punctuation_only(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|c| !c.is_alphanumeric())
}

/// Encodes a gold morpheme sequence into character-level BMES tags.
///
/// - 1-char morpheme → `["S"]`
/// - 2-char morpheme → `["B", "E"]`
/// - `k`-char morpheme (`k >= 3`) → `["B", "M", ..., "M", "E"]`
pub fn encode_morphemes_to_bmes(morphemes: &[&str]) -> Vec<&'static str> {
    let mut tags = Vec::new();
    for morpheme in morphemes {
        let count = morpheme.chars().count();
        match count {
            0 => {}
            1 => tags.push("S"),
            2 => {
                tags.push("B");
                tags.push("E");
            }
            n => {
                tags.push("B");
                tags.extend(std::iter::repeat_n("M", n - 2));
                tags.push("E");
            }
        }
    }
    tags
}

/// Decodes a character sequence and aligned BMES tags into non-empty morpheme strings.
///
/// Guarantees that every input character is preserved in order and that a non-empty input
/// always yields at least one morpheme (falling back to the joined surface string if needed).
pub fn decode_bmes_morphemes(chars: &[char], tags: &[&str]) -> Vec<String> {
    if chars.is_empty() {
        return Vec::new();
    }
    let mut morphemes: Vec<String> = Vec::new();
    let mut current = String::new();

    for (idx, &ch) in chars.iter().enumerate() {
        let tag = tags.get(idx).copied().unwrap_or("M");
        match tag {
            "B" => {
                if !current.is_empty() {
                    morphemes.push(std::mem::take(&mut current));
                }
                current.push(ch);
            }
            "E" => {
                current.push(ch);
                morphemes.push(std::mem::take(&mut current));
            }
            "S" => {
                if !current.is_empty() {
                    morphemes.push(std::mem::take(&mut current));
                }
                morphemes.push(ch.to_string());
            }
            _ => {
                // "M" or any unexpected special tag continues the active morpheme without dropping chars.
                current.push(ch);
            }
        }
    }
    if !current.is_empty() {
        morphemes.push(current);
    }
    if morphemes.is_empty() {
        morphemes.push(chars.iter().collect());
    }
    morphemes
}

/// Hyperparameter configuration for [`MorphSegModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MorphSegConfig {
    /// Language code associated with the segmentation model.
    pub lang: String,
    /// Character embedding dimension (default `64`).
    pub char_emb_dim: usize,
    /// BiLSTM hidden dimension per direction (default `128`).
    pub hidden_dim: usize,
    /// Number of stacked bidirectional LSTM layers (default `2`).
    pub num_layers: usize,
    /// Dropout probability applied after embeddings and encoder outputs (default `0.2`).
    pub dropout: f64,
    /// Whether to attach a layer-5 [`LinearChainCrf`] decoder (`crf._transitions`, default `true`).
    pub use_crf: bool,
    /// Whether surface words are lowercased prior to segmentation (default `true`).
    pub lowercase: bool,
    /// String delimiter used by [`MorphSegModel::segment_to_string`] (default `" @@"`).
    pub delimiter: String,
    /// Default word batch size for inference (default `64`).
    pub batch_size: usize,
}

impl MorphSegConfig {
    /// Creates a [`MorphSegConfig`] with canonical pure-Rust defaults.
    pub fn new(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            char_emb_dim: 64,
            hidden_dim: 128,
            num_layers: 2,
            dropout: 0.2,
            use_crf: true,
            lowercase: true,
            delimiter: DEFAULT_MORPHSEG_DELIMITER.to_string(),
            batch_size: DEFAULT_MORPHSEG_BATCH_SIZE,
        }
    }

    /// Parses a [`MorphSegConfig`] from checkpoint hyperparameter maps.
    pub fn from_checkpoint_metadata(metadata: &CheckpointMetadata) -> Result<Self> {
        let cfg = ConfigReader::new("morphseg", &metadata.config);
        let ext = ConfigReader::new("morphseg", &metadata.extras);

        let lang = cfg
            .optional_str("lang")?
            .or(ext.optional_str("lang")?)
            .unwrap_or("en")
            .to_string();
        let char_emb_dim = cfg
            .optional_usize("char_emb_dim")?
            .or(ext.optional_usize("char_emb_dim")?)
            .unwrap_or(64);
        let hidden_dim = cfg
            .optional_usize("hidden_dim")?
            .or(ext.optional_usize("hidden_dim")?)
            .unwrap_or(128);
        let num_layers = cfg
            .optional_usize("num_layers")?
            .or(ext.optional_usize("num_layers")?)
            .unwrap_or(2);
        let dropout = cfg
            .optional_f64("dropout")?
            .or(ext.optional_f64("dropout")?)
            .unwrap_or(0.2);
        let use_crf = cfg
            .optional_bool("use_crf")?
            .or(ext.optional_bool("use_crf")?)
            .unwrap_or(true);
        let lowercase = cfg
            .optional_bool("lowercase")?
            .or(ext.optional_bool("lowercase")?)
            .unwrap_or(true);
        let delimiter = cfg
            .optional_str("delimiter")?
            .or(ext.optional_str("delimiter")?)
            .unwrap_or(DEFAULT_MORPHSEG_DELIMITER)
            .to_string();
        let batch_size = cfg
            .optional_usize("batch_size")?
            .or(ext.optional_usize("batch_size")?)
            .unwrap_or(DEFAULT_MORPHSEG_BATCH_SIZE);

        Ok(Self {
            lang,
            char_emb_dim,
            hidden_dim,
            num_layers,
            dropout,
            use_crf,
            lowercase,
            delimiter,
            batch_size,
        })
    }

    /// Serializes hyperparameters into a checkpoint metadata config map.
    pub fn to_checkpoint_map(&self) -> BTreeMap<String, CheckpointValue> {
        let mut map = BTreeMap::new();
        map.insert(
            "lang".to_string(),
            CheckpointValue::String(self.lang.clone()),
        );
        map.insert(
            "char_emb_dim".to_string(),
            CheckpointValue::Int(self.char_emb_dim as i64),
        );
        map.insert(
            "hidden_dim".to_string(),
            CheckpointValue::Int(self.hidden_dim as i64),
        );
        map.insert(
            "num_layers".to_string(),
            CheckpointValue::Int(self.num_layers as i64),
        );
        map.insert("dropout".to_string(), CheckpointValue::Float(self.dropout));
        map.insert("use_crf".to_string(), CheckpointValue::Bool(self.use_crf));
        map.insert(
            "lowercase".to_string(),
            CheckpointValue::Bool(self.lowercase),
        );
        map.insert(
            "delimiter".to_string(),
            CheckpointValue::String(self.delimiter.clone()),
        );
        map.insert(
            "batch_size".to_string(),
            CheckpointValue::Int(self.batch_size as i64),
        );
        map
    }
}

/// Single-struct pure-Rust morphological segmentation model (`DQ-155`).
#[derive(Debug)]
pub struct MorphSegModel {
    config: MorphSegConfig,
    device: ComputeDevice,
    store: ParamStore,
    vocab: MultiVocab,
    char_vocab: CharVocab,
    tag_vocab: Vocab,
    char_emb: Embedding,
    drop: Dropout,
    encoder: BiLstm,
    tag_clf: Linear,
    crf: Option<LinearChainCrf>,
}

impl MorphSegModel {
    /// Initializes a new [`MorphSegModel`] from `config` and a [`MultiVocab`] containing
    /// `"char"` ([`CharVocab`]) and `"tag"` ([`Vocab`] with BMES tags).
    pub fn new(
        config: MorphSegConfig,
        vocab: MultiVocab,
        device: ComputeDevice,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        if config.char_emb_dim == 0 || config.hidden_dim == 0 || config.num_layers == 0 {
            return Err(StanzaError::model(
                "morphseg",
                "char_emb_dim, hidden_dim, and num_layers must all be positive",
            ));
        }

        let char_vocab = extract_char_vocab_from_multi(&vocab)?;
        let tag_vocab = extract_tag_vocab_from_multi(&vocab)?;
        if tag_vocab.len() <= VOCAB_PREFIX_SIZE {
            return Err(StanzaError::model(
                "morphseg",
                "morphseg 'tag' vocabulary must include BMES boundary tags beyond VOCAB_PREFIX",
            ));
        }

        let store = new_param_store(&device);
        let root = store.scope("");

        let char_emb = Embedding::new(
            &root.push("char_emb"),
            char_vocab.len(),
            config.char_emb_dim,
            Some(PAD_ID),
            rng,
        )?;
        let drop = Dropout::new(config.dropout)?;
        let inter_layer_dropout = if config.num_layers > 1 {
            config.dropout
        } else {
            0.0
        };
        let lstm_cfg = LstmConfig::new(config.char_emb_dim, config.hidden_dim)
            .with_num_layers(config.num_layers)
            .with_bidirectional(true)
            .with_dropout(inter_layer_dropout);
        let encoder = BiLstm::new(&root.push("encoder"), lstm_cfg, rng)?;
        let tag_clf = Linear::new(
            &root.push("tag_clf"),
            config.hidden_dim * 2,
            tag_vocab.len(),
            true,
            rng,
        )?;
        let crf = if config.use_crf {
            Some(LinearChainCrf::new(
                &root.push("crf"),
                CrfConfig::new(tag_vocab.len()),
            )?)
        } else {
            None
        };

        Ok(Self {
            config,
            device,
            store,
            vocab,
            char_vocab,
            tag_vocab,
            char_emb,
            drop,
            encoder,
            tag_clf,
            crf,
        })
    }

    /// Loads a [`MorphSegModel`] from a canonical `safetensors` bundle, PyTorch ZIP `.pt`,
    /// or legacy sequential `.pt` checkpoint.
    pub fn load(
        path: impl AsRef<Path>,
        device: ComputeDevice,
        options: &CheckpointLoadOptions,
    ) -> Result<Self> {
        let ckpt = load_model_bundle(path, &device, options)?;
        Self::from_checkpoint(&ckpt, device)
    }

    /// Constructs a [`MorphSegModel`] from an already-loaded [`Checkpoint`].
    pub fn from_checkpoint(ckpt: &Checkpoint, device: ComputeDevice) -> Result<Self> {
        let config = MorphSegConfig::from_checkpoint_metadata(&ckpt.metadata)?;
        let vocab = if let Some(ref v) = ckpt.vocab {
            v.clone()
        } else if let Some(raw_vocab) = ckpt.metadata.extras.get("vocab") {
            extract_multi_vocab(raw_vocab)?
        } else {
            return Err(StanzaError::model(
                "morphseg",
                "checkpoint missing 'vocab' MultiVocab (char, tag)",
            ));
        };

        let mut rng = DeterministicRng::from_u64(0);
        let model = Self::new(config, vocab, device, &mut rng)?;
        let mut clean_tensors = BTreeMap::new();
        for (name, tensor) in &ckpt.tensors {
            let key = name
                .strip_prefix("model.")
                .or_else(|| name.strip_prefix("model_state_dict."))
                .unwrap_or(name)
                .to_string();
            clean_tensors.insert(key, tensor.clone());
        }
        model.store.load_tensors(&clean_tensors, true)?;
        Ok(model)
    }

    /// Exports this [`MorphSegModel`] into a canonical `safetensors` bundle [`Checkpoint`].
    pub fn to_checkpoint(&self) -> Result<Checkpoint> {
        let mut meta = CheckpointMetadata::new().with_model_kind("morphseg");
        meta.config = self.config.to_checkpoint_map();
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(meta)
            .with_vocab(self.vocab.clone());
        for (name, tensor) in self.store.export_tensors()? {
            ckpt.insert_tensor(name, tensor);
        }
        Ok(ckpt)
    }

    /// Saves this [`MorphSegModel`] as a canonical `safetensors` bundle directory.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let ckpt = self.to_checkpoint()?;
        save_checkpoint(dir, &ckpt)
    }

    /// Returns the model configuration.
    pub const fn config(&self) -> &MorphSegConfig {
        &self.config
    }

    /// Returns the active [`ComputeDevice`].
    pub const fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the underlying [`ParamStore`].
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the character vocabulary.
    pub const fn char_vocab(&self) -> &CharVocab {
        &self.char_vocab
    }

    /// Returns the BMES tag vocabulary.
    pub const fn tag_vocab(&self) -> &Vocab {
        &self.tag_vocab
    }

    /// Returns the full [`MultiVocab`].
    pub const fn vocab(&self) -> &MultiVocab {
        &self.vocab
    }

    /// Runs the forward pass on padded character IDs `[B, T]` with true character `lengths`
    /// and returns emission logits of shape `[B, T, tag_vocab_size]`.
    pub fn forward(
        &self,
        char_ids: &Tensor,
        lengths: &[usize],
        mode: ExecutionMode,
        mut rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let dims = char_ids.dims();
        if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
            return Err(StanzaError::model(
                "morphseg",
                format!(
                    "char_ids must be non-empty 2D [B, T], got shape {}",
                    char_ids.shape()
                ),
            ));
        }
        if lengths.len() != dims[0] {
            return Err(StanzaError::model(
                "morphseg",
                format!(
                    "lengths count ({}) does not match batch size ({})",
                    lengths.len(),
                    dims[0]
                ),
            ));
        }

        let mut x = self.char_emb.forward(char_ids, mode)?;
        x = self.drop.forward(&x, mode, rng.as_deref_mut())?;
        let (mut enc, _) = self.encoder.forward_padded_with_lengths(
            &x,
            lengths,
            None,
            mode,
            rng.as_deref_mut(),
        )?;
        enc = self.drop.forward(&enc, mode, rng)?;
        self.tag_clf.forward(&enc, mode)
    }

    /// Segments `words` into morpheme vectors, applying configured casing, punctuation and
    /// single-character bypass rules, and non-empty fallback guarantees.
    pub fn segment_words(&self, words: &[&str]) -> Result<Vec<Vec<String>>> {
        self.segment_words_batched(words, self.config.batch_size.max(1))
    }

    /// Segments `words` into morpheme vectors in length-sorted mini-batches of at most `batch_size`.
    pub fn segment_words_batched(
        &self,
        words: &[&str],
        batch_size: usize,
    ) -> Result<Vec<Vec<String>>> {
        self.segment_words_with_options(words, batch_size, self.config.lowercase)
    }

    /// Segments `words` with explicit batch size and casing override.
    pub fn segment_words_with_options(
        &self,
        words: &[&str],
        batch_size: usize,
        lowercase: bool,
    ) -> Result<Vec<Vec<String>>> {
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let eff_batch = batch_size.max(1);
        let mut results: Vec<Option<Vec<String>>> = vec![None; words.len()];

        // Partition words into bypass cases (empty, punctuation-only, single-char) vs neural batch.
        let mut neural_items: Vec<(usize, String, Vec<char>)> = Vec::new();
        for (idx, &raw_word) in words.iter().enumerate() {
            if raw_word.is_empty() || is_punctuation_only(raw_word) {
                results[idx] = Some(vec![raw_word.to_string()]);
                continue;
            }
            let normalized = if lowercase {
                raw_word.to_lowercase()
            } else {
                raw_word.to_string()
            };
            let chars: Vec<char> = normalized.chars().collect();
            if chars.len() <= 1 {
                results[idx] = Some(vec![normalized]);
                continue;
            }
            neural_items.push((idx, raw_word.to_string(), chars));
        }

        if !neural_items.is_empty() {
            let (sorted, orig_order) = sort_by_length_desc(neural_items, |item| item.2.len());
            let mut sorted_outputs: Vec<Vec<String>> = Vec::with_capacity(sorted.len());

            for chunk in sorted.chunks(eff_batch) {
                let bsz = chunk.len();
                let lengths: Vec<usize> = chunk.iter().map(|item| item.2.len()).collect();
                let max_len = lengths.iter().copied().max().unwrap_or(1);
                let mut flat_chars = vec![PAD_ID; bsz * max_len];
                for (row, item) in chunk.iter().enumerate() {
                    for (col, &ch) in item.2.iter().enumerate() {
                        flat_chars[row * max_len + col] = self.char_vocab.char2id(ch);
                    }
                }
                let char_t = usize_slice_to_u32_tensor(&flat_chars, [bsz, max_len], &self.device)?;
                let emissions = self.forward(&char_t, &lengths, ExecutionMode::Eval, None)?;
                let decoded_ids = self.decode_tag_ids(&emissions, &lengths)?;

                for (item, tag_ids) in chunk.iter().zip(decoded_ids) {
                    let tag_strs: Vec<&str> = tag_ids
                        .into_iter()
                        .map(|id| {
                            let clamped = id.max(VOCAB_PREFIX_SIZE);
                            self.tag_vocab.id2unit(clamped).unwrap_or("M")
                        })
                        .collect();
                    let mut segs = decode_bmes_morphemes(&item.2, &tag_strs);
                    if segs.is_empty() {
                        segs.push(item.1.clone());
                    }
                    sorted_outputs.push(segs);
                }
            }

            let restored_outputs = unsort_vec(sorted_outputs, &orig_order)?;
            // Map back to original word slots using the original sorted items' slot index.
            let mut slot_indices = vec![0usize; orig_order.len()];
            for (sorted_pos, item) in sorted.iter().enumerate() {
                slot_indices[orig_order[sorted_pos]] = item.0;
            }
            for (slot_idx, segs) in slot_indices.into_iter().zip(restored_outputs) {
                results[slot_idx] = Some(segs);
            }
        }

        let mut out = Vec::with_capacity(words.len());
        for (idx, maybe) in results.into_iter().enumerate() {
            out.push(maybe.unwrap_or_else(|| vec![words[idx].to_string()]));
        }
        Ok(out)
    }

    /// Segments a single word and joins the predicted morphemes with `self.config.delimiter`.
    pub fn segment_to_string(&self, word: &str) -> Result<String> {
        let segs = self.segment_words(&[word])?;
        let parts = segs
            .into_iter()
            .next()
            .unwrap_or_else(|| vec![word.to_string()]);
        Ok(parts.join(&self.config.delimiter))
    }

    fn decode_tag_ids(&self, emissions: &Tensor, lengths: &[usize]) -> Result<Vec<Vec<usize>>> {
        if let Some(ref crf) = self.crf {
            let paths = crf.viterbi_decode(emissions, lengths)?;
            return Ok(paths.into_iter().map(|p| p.tags).collect());
        }
        let dims = emissions.dims();
        let (_bsz, max_len, num_tags) = (dims[0], dims[1], dims[2]);
        let values = emissions.to_vec_f32()?;
        let mut out = Vec::with_capacity(lengths.len());
        for (b, &len) in lengths.iter().enumerate() {
            let mut seq = Vec::with_capacity(len);
            for t in 0..len {
                let base = (b * max_len + t) * num_tags;
                let step = &values[base..base + num_tags];
                let mut best_id = VOCAB_PREFIX_SIZE;
                let mut best_score = f32::NEG_INFINITY;
                for (id, &score) in step.iter().enumerate().skip(VOCAB_PREFIX_SIZE) {
                    if score > best_score {
                        best_score = score;
                        best_id = id;
                    }
                }
                seq.push(best_id);
            }
            out.push(seq);
        }
        Ok(out)
    }

    /// Computes differentiable training loss from surface `words` and aligned gold morpheme lists
    /// (`gold_morphemes[i]` concatenated must match the character length of `words[i]`).
    pub fn forward_loss(
        &self,
        words: &[&str],
        gold_morphemes: &[Vec<&str>],
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        if words.is_empty() || words.len() != gold_morphemes.len() {
            return Err(StanzaError::model(
                "morphseg",
                format!(
                    "words ({}) and gold_morphemes ({}) must be non-empty and equal length",
                    words.len(),
                    gold_morphemes.len()
                ),
            ));
        }

        let mut encoded_words: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(words.len());
        for (idx, (&word, morphemes)) in words.iter().zip(gold_morphemes.iter()).enumerate() {
            let normalized = if self.config.lowercase {
                word.to_lowercase()
            } else {
                word.to_string()
            };
            let char_ids: Vec<usize> = normalized
                .chars()
                .map(|c| self.char_vocab.char2id(c))
                .collect();
            let bmes_tags = encode_morphemes_to_bmes(morphemes);
            if char_ids.is_empty() || char_ids.len() != bmes_tags.len() {
                return Err(StanzaError::model(
                    "morphseg",
                    format!(
                        "word {idx} ('{word}') character length ({}) does not match gold morphemes length ({})",
                        char_ids.len(),
                        bmes_tags.len()
                    ),
                ));
            }
            let tag_ids: Vec<usize> = bmes_tags
                .into_iter()
                .map(|t| self.tag_vocab.unit2id(t))
                .collect();
            encoded_words.push((char_ids, tag_ids));
        }

        let (sorted, _) = sort_by_length_desc(encoded_words, |(c, _)| c.len());
        let bsz = sorted.len();
        let lengths: Vec<usize> = sorted.iter().map(|(c, _)| c.len()).collect();
        let max_len = lengths.iter().copied().max().unwrap_or(1);

        let mut flat_chars = vec![PAD_ID; bsz * max_len];
        let mut gold_tag_rows = Vec::with_capacity(bsz);
        for (row, (chars, tags)) in sorted.into_iter().enumerate() {
            for (col, cid) in chars.into_iter().enumerate() {
                flat_chars[row * max_len + col] = cid;
            }
            gold_tag_rows.push(tags);
        }

        let char_t = usize_slice_to_u32_tensor(&flat_chars, [bsz, max_len], &self.device)?;
        self.forward_loss_ids(&char_t, &lengths, &gold_tag_rows, rng)
    }

    /// Computes differentiable training loss from pre-encoded padded `char_ids` `[B, T]`,
    /// `lengths`, and unpadded per-word `gold_tag_ids`.
    pub fn forward_loss_ids(
        &self,
        char_ids: &Tensor,
        lengths: &[usize],
        gold_tag_ids: &[Vec<usize>],
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Tensor> {
        let emissions = self.forward(char_ids, lengths, ExecutionMode::Train, rng)?;
        let dims = emissions.dims();
        let (bsz, max_len, num_tags) = (dims[0], dims[1], dims[2]);
        if gold_tag_ids.len() != bsz {
            return Err(StanzaError::model(
                "morphseg",
                format!(
                    "gold_tag_ids batch length ({}) does not match emissions batch size ({bsz})",
                    gold_tag_ids.len()
                ),
            ));
        }

        if let Some(ref crf) = self.crf {
            let mut flat_tags = vec![PAD_ID; bsz * max_len];
            let mut pad_mask = vec![1usize; bsz * max_len];
            for (b, (tags, &len)) in gold_tag_ids.iter().zip(lengths.iter()).enumerate() {
                if tags.len() != len {
                    return Err(StanzaError::model(
                        "morphseg",
                        format!(
                            "gold_tag_ids[{b}] length ({}) does not match word length ({len})",
                            tags.len()
                        ),
                    ));
                }
                for (t, &tid) in tags.iter().enumerate() {
                    flat_tags[b * max_len + t] = tid;
                    pad_mask[b * max_len + t] = 0;
                }
            }
            let tags_t = usize_slice_to_u32_tensor(&flat_tags, [bsz, max_len], &self.device)?;
            let mask_t = usize_slice_to_u32_tensor(&pad_mask, [bsz, max_len], &self.device)?;
            return crf.forward_loss(&emissions, &mask_t, &tags_t, ExecutionMode::Train);
        }

        let flat_emissions = emissions.reshape([bsz * max_len, num_tags])?;
        let log_probs = flat_emissions.log_softmax(1)?;
        let mut targets = vec![PAD_ID as i64; bsz * max_len];
        for (b, (tags, &len)) in gold_tag_ids.iter().zip(lengths.iter()).enumerate() {
            if tags.len() != len {
                return Err(StanzaError::model(
                    "morphseg",
                    format!(
                        "gold_tag_ids[{b}] length ({}) does not match word length ({len})",
                        tags.len()
                    ),
                ));
            }
            for (t, &tid) in tags.iter().enumerate() {
                targets[b * max_len + t] = tid as i64;
            }
        }
        nll_loss_with_ignore(&log_probs, &targets, PAD_ID as i64)
    }
}

fn extract_char_vocab_from_multi(vocab: &MultiVocab) -> Result<CharVocab> {
    match vocab.get("char") {
        Some(VocabEntry::Char(cv)) => Ok(cv.clone()),
        Some(VocabEntry::Base(v)) => {
            let mut chars = Vec::new();
            for idx in VOCAB_PREFIX_SIZE..v.len() {
                if let Ok(unit) = v.id2unit(idx) {
                    chars.push(unit.to_string());
                }
            }
            let joined = chars.join("");
            Ok(CharVocab::build_from_texts([joined.as_str()], "", 0, false))
        }
        _ => Err(StanzaError::model(
            "morphseg",
            "MultiVocab missing required 'char' vocabulary",
        )),
    }
}

fn extract_tag_vocab_from_multi(vocab: &MultiVocab) -> Result<Vocab> {
    match vocab.get("tag") {
        Some(VocabEntry::Base(v)) => Ok(v.clone()),
        _ => Err(StanzaError::model(
            "morphseg",
            "MultiVocab missing required 'tag' BMES vocabulary",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_nn::{Adam, Optimizer, ParityReport, Tolerance, compare_tensor};

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_morphseg_model(use_crf: bool) -> MorphSegModel {
        let char_vocab = CharVocab::build_from_texts(
            ["unbelievable", "cats", "running", "walked"],
            "en",
            0,
            false,
        );
        let tag_vocab = build_default_bmes_vocab();
        let mut mv = MultiVocab::new();
        mv.insert("char", VocabEntry::Char(char_vocab));
        mv.insert("tag", VocabEntry::Base(tag_vocab));

        let mut cfg = MorphSegConfig::new("en");
        cfg.char_emb_dim = 8;
        cfg.hidden_dim = 12;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.use_crf = use_crf;

        let mut rng = DeterministicRng::from_u64(155);
        MorphSegModel::new(cfg, mv, ComputeDevice::cpu(), &mut rng).unwrap()
    }

    #[test]
    fn morphseg_model_is_send_sync() {
        assert_send_sync::<MorphSegConfig>();
        assert_send_sync::<MorphSegModel>();
    }

    #[test]
    fn bmes_encode_and_decode_roundtrip_and_safeguards() {
        let morphemes = ["un", "believ", "able"];
        let tags = encode_morphemes_to_bmes(&morphemes);
        assert_eq!(
            tags,
            vec!["B", "E", "B", "M", "M", "M", "M", "E", "B", "M", "M", "E"]
        );
        let chars: Vec<char> = "unbelievable".chars().collect();
        let decoded = decode_bmes_morphemes(&chars, &tags);
        assert_eq!(decoded, vec!["un", "believ", "able"]);

        let single_tags = encode_morphemes_to_bmes(&["a", "cat", "s"]);
        assert_eq!(single_tags, vec!["S", "B", "M", "E", "S"]);
        let single_chars: Vec<char> = "acats".chars().collect();
        assert_eq!(
            decode_bmes_morphemes(&single_chars, &single_tags),
            vec!["a", "cat", "s"]
        );

        assert!(is_punctuation_only(","));
        assert!(is_punctuation_only("..."));
        assert!(is_punctuation_only("—"));
        assert!(!is_punctuation_only("cats"));
        assert!(!is_punctuation_only(""));
    }

    #[test]
    fn morphseg_punctuation_single_char_and_delimiter() {
        let model = sample_morphseg_model(true);
        let segs = model
            .segment_words(&["I", ",", "unbelievable", "!"])
            .unwrap();
        assert_eq!(segs[0], vec!["i"]);
        assert_eq!(segs[1], vec![","]);
        assert!(!segs[2].is_empty());
        assert_eq!(segs[2].concat(), "unbelievable");
        assert_eq!(segs[3], vec!["!"]);

        let formatted = model.segment_to_string("unbelievable").unwrap();
        assert_eq!(
            formatted.replace(DEFAULT_MORPHSEG_DELIMITER, ""),
            "unbelievable"
        );
    }

    #[test]
    fn morphseg_bundle_roundtrip_parity_and_training_step() {
        for use_crf in [true, false] {
            let model = sample_morphseg_model(use_crf);
            let words = ["unbelievable", "cats"];
            let lengths = [12usize, 4usize];
            let mut flat = vec![PAD_ID; 2 * 12];
            for (r, w) in words.iter().enumerate() {
                for (c, ch) in w.chars().enumerate() {
                    flat[r * 12 + c] = model.char_vocab().char2id(ch);
                }
            }
            let char_t = usize_slice_to_u32_tensor(&flat, [2, 12], &ComputeDevice::cpu()).unwrap();
            let em_before = model
                .forward(&char_t, &lengths, ExecutionMode::Eval, None)
                .unwrap();

            let dir = std::env::temp_dir().join(format!(
                "stanza_morphseg_unit_{use_crf}_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            model.save(&dir).unwrap();
            let reloaded =
                MorphSegModel::load(&dir, ComputeDevice::cpu(), &CheckpointLoadOptions::new())
                    .unwrap();
            let em_after = reloaded
                .forward(&char_t, &lengths, ExecutionMode::Eval, None)
                .unwrap();

            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    "morphseg.emissions",
                    &em_before,
                    &em_after,
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            assert!(report.all_passed(), "parity failed: {report:?}");

            // Training step: forward_loss + backward + Adam step.
            let before_w = model
                .param_store()
                .export_tensors()
                .unwrap()
                .get("tag_clf.weight")
                .unwrap()
                .to_vec_f32()
                .unwrap();
            let mut train_rng = DeterministicRng::from_u64(9);
            let loss = model
                .forward_loss(
                    &["unbelievable", "cats"],
                    &[vec!["un", "believ", "able"], vec!["cat", "s"]],
                    Some(&mut train_rng),
                )
                .unwrap();
            assert!(loss.to_scalar_f32().unwrap().is_finite());
            let grads = loss.backward().unwrap();
            let mut optim = Adam::new(1e-2).unwrap();
            optim.step(model.param_store(), &grads).unwrap();
            let after_w = model
                .param_store()
                .export_tensors()
                .unwrap()
                .get("tag_clf.weight")
                .unwrap()
                .to_vec_f32()
                .unwrap();
            assert_ne!(before_w, after_w);

            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
