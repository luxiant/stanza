//! Shared optimizer, learning-rate scheduler, compute-device, and engine assembly helpers.

// DD:DQ-217 — Centralizes OptimizerConfig, LrScheduleConfig, device resolution, and engine assembly across trainers.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use stanza_resf_doc::vocab::{CharVocab, CompositeVocab, Vocab, VocabEntry};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_models::bridge::resolve_compute_device as bridge_resolve_device;
use stanza_resf_models::subword::{HfSubwordTokenizer, load_hf_transformer_config};
use stanza_resf_nn::device::{ComputeDevice, DType};
use stanza_resf_nn::optim::{
    ConstantLr, LinearWarmupCosineLr, LrScheduler, ReduceOnPlateauLr, StepLr,
};
pub use stanza_resf_nn::optim::{OptimizerConfig, ParamGroupRule, PlateauMode, build_optimizer};
use stanza_resf_nn::params::ParamStore;
use stanza_resf_nn::pretrain::Pretrain;
use stanza_resf_nn::tensor::{DeterministicRng, ExecutionMode, Tensor};
use stanza_resf_nn::transformer::{
    ContextualEmbedder, DEFAULT_SLIDING_WINDOW_OVERLAP, LayerMix, LayerMixMode, LoraConfig,
    SlidingWindowConfig, SubwordBatch, SubwordPoolingStrategy, SubwordTokenizer,
    TransformerEncoder, merge_window_embeddings, pool_subwords_to_words, split_into_windows,
};
use stanza_resf_nn::weights::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    TensorKeyMapper, load_checkpoint,
};
use stanza_resf_pipeline::DeviceSpec;

/// Default word frequency cutoff when a large [`Pretrain`] (`>= 5000` words) is supplied.
pub const DEFAULT_WORD_CUTOFF: usize = 7;

/// Minimum `Pretrain` vocabulary size above which [`resolve_word_cutoff`] defaults to [`DEFAULT_WORD_CUTOFF`].
pub const DEFAULT_PRETRAIN_CUTOFF_THRESHOLD: usize = 5000;

/// Maximum unique XPOS tag count before [`XposVocabMode::Auto`] evaluates composite separators.
pub const XPOS_AUTO_COMPOSITE_THRESHOLD: usize = 20;

/// Candidate separators evaluated by [`choose_simplest_xpos_vocab`] matching upstream `pos/vocab.py`.
pub const XPOS_COMPOSITE_SEPARATORS: [&str; 6] = ["", "-", "+", "|", ",", ":"];

const HF_WEIGHT_PREFIXES: [&str; 9] = [
    "bert.",
    "roberta.",
    "electra.",
    "xlm_roberta.",
    "camembert.",
    "albert.",
    "deberta.",
    "distilbert.",
    "transformer.",
];

use crate::engine::{
    CheckpointingStrategy, TrainingCallback, TrainingCheckpointer, TrainingConfig, TrainingEngine,
};

/// Declarative learning-rate schedule configuration shared by all task trainers.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum LrScheduleConfig {
    /// Keep the initial learning rate constant throughout training.
    #[default]
    Constant,
    /// Multiply learning rate by `gamma` every `step_size` optimizer steps.
    Step {
        /// Number of steps between decay events (`>= 1`).
        step_size: u64,
        /// Multiplicative decay factor (`> 0.0`).
        gamma: f64,
    },
    /// Linearly warm up for `warmup_steps`, then decay via cosine annealing to `min_lr`.
    LinearWarmupCosine {
        /// Minimum learning rate reached at `total_steps`.
        min_lr: f64,
        /// Number of linear warmup steps (`<= total_steps`).
        warmup_steps: u64,
        /// Total number of scheduled steps (`>= 1`).
        total_steps: u64,
    },
    /// Metric-driven plateau decay (steps on evaluation epochs rather than every optimizer step).
    ReduceOnPlateau {
        /// Whether lower (`Min`) or higher (`Max`) monitored metric values are better.
        mode: PlateauMode,
        /// Multiplicative decay factor (`0.0 < factor < 1.0`).
        factor: f64,
        /// Number of non-improving evaluations before reducing the learning rate.
        patience: u64,
        /// Number of evaluations to wait after an LR reduction before resuming tracking.
        cooldown: u64,
        /// Minimum improvement threshold (`>= 0.0`).
        threshold: f64,
        /// Lower bound on the learning rate (`0.0 <= min_lr <= initial_lr`).
        min_lr: f64,
    },
}

impl LrScheduleConfig {
    /// Returns `true` when this schedule must be stepped on evaluation metrics rather than
    /// on individual optimizer steps.
    pub const fn is_eval_driven(&self) -> bool {
        matches!(self, Self::ReduceOnPlateau { .. })
    }
}

/// Builds a boxed layer-5 [`LrScheduler`] from `initial_lr` and `config`.
pub fn build_lr_scheduler(
    initial_lr: f64,
    config: &LrScheduleConfig,
) -> Result<Box<dyn LrScheduler>> {
    // DD:DQ-217 — Maps declarative LrScheduleConfig variants onto layer-5 LrScheduler implementations.
    match *config {
        LrScheduleConfig::Constant => Ok(Box::new(ConstantLr::new(initial_lr)?)),
        LrScheduleConfig::Step { step_size, gamma } => {
            Ok(Box::new(StepLr::new(initial_lr, step_size, gamma)?))
        }
        LrScheduleConfig::LinearWarmupCosine {
            min_lr,
            warmup_steps,
            total_steps,
        } => Ok(Box::new(LinearWarmupCosineLr::new(
            initial_lr,
            min_lr,
            warmup_steps,
            total_steps,
        )?)),
        LrScheduleConfig::ReduceOnPlateau {
            mode,
            factor,
            patience,
            cooldown,
            threshold,
            min_lr,
        } => Ok(Box::new(ReduceOnPlateauLr::new(
            initial_lr, mode, factor, patience, cooldown, threshold, min_lr,
        )?)),
    }
}

/// Resolves a string device specification (`"cpu"`, `"auto"`, `"cuda"`, `"cuda:0"`, `"metal"`)
/// into a layer-5 [`ComputeDevice`].
pub fn resolve_compute_device(spec: &str) -> Result<ComputeDevice> {
    let trimmed = spec.trim().to_ascii_lowercase();
    let parsed = match trimmed.as_str() {
        "" | "cpu" => DeviceSpec::Cpu,
        "auto" => DeviceSpec::Auto,
        "cuda" => DeviceSpec::Gpu(0),
        "metal" | "mps" => DeviceSpec::Named(trimmed),
        other => {
            if let Some(rest) = other.strip_prefix("cuda:") {
                let idx = rest.parse::<usize>().map_err(|_| {
                    StanzaError::training(format!("invalid CUDA device specifier '{spec}'"))
                })?;
                DeviceSpec::Gpu(idx)
            } else if other.starts_with("metal:") || other.starts_with("mps:") {
                DeviceSpec::Named(other.to_string())
            } else {
                return Err(StanzaError::training(format!(
                    "unsupported device specifier '{spec}' (expected cpu, auto, cuda[:idx], or metal[:idx])"
                )));
            }
        }
    };
    bridge_resolve_device(&parsed)
}

/// Assembles a [`TrainingEngine`] with optional [`TrainingCheckpointer`] and callbacks.
pub fn build_training_engine(
    config: TrainingConfig,
    output_dir: Option<&Path>,
    checkpoint_strategy: CheckpointingStrategy,
    callbacks: Vec<Box<dyn TrainingCallback>>,
) -> Result<TrainingEngine> {
    let direction = config.monitor_direction;
    let mut engine = TrainingEngine::new(config)?;
    if let Some(dir) = output_dir {
        let checkpointer = TrainingCheckpointer::new(dir, checkpoint_strategy, direction)?;
        engine = engine.with_checkpointer(checkpointer);
    }
    for cb in callbacks {
        engine = engine.with_callback(cb);
    }
    Ok(engine)
}

/// Computes the weighted harmonic mean of `values` with non-negative `weights`.
///
/// Mirrors upstream `stanza/models/common/utils.py::harmonic_mean`:
/// if any entry with positive weight is `<= 0.0`, returns `0.0`.
///
/// # Errors
///
/// Returns [`StanzaError::Evaluation`] (`E512`) if slices are empty, differ in length,
/// contain non-finite values, have negative weights, or have zero total weight.
pub fn harmonic_mean(values: &[f64], weights: &[f64]) -> Result<f64> {
    if values.is_empty() || values.len() != weights.len() {
        return Err(StanzaError::evaluation(format!(
            "harmonic_mean requires non-empty slices of equal length (got {} values and {} weights)",
            values.len(),
            weights.len()
        )));
    }
    let mut weight_sum = 0.0_f64;
    let mut denom = 0.0_f64;
    let mut has_zero_positive_weight = false;

    for (&v, &w) in values.iter().zip(weights.iter()) {
        if !v.is_finite() || !w.is_finite() || w < 0.0 {
            return Err(StanzaError::evaluation(format!(
                "harmonic_mean received invalid value/weight pair ({v}, {w})"
            )));
        }
        if w == 0.0 {
            continue;
        }
        weight_sum += w;
        if v <= 0.0 {
            has_zero_positive_weight = true;
        } else {
            denom += w / v;
        }
    }

    if weight_sum <= 0.0 {
        return Err(StanzaError::evaluation(
            "harmonic_mean requires total positive weight > 0.0",
        ));
    }
    if has_zero_positive_weight || denom <= 0.0 {
        return Ok(0.0);
    }
    Ok(weight_sum / denom)
}

/// Strategy controlling whether `xpos` uses a flat [`Vocab`] or a positional [`CompositeVocab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum XposVocabMode {
    /// Automatically selects flat [`Vocab`] when unique XPOS `<= 20`, otherwise chooses the
    /// smallest vocabulary across the 6 candidate separators (`""`, `"-"`, `"+"`, `"|"`, `","`, `":"`).
    #[default]
    Auto,
    /// Always builds a single flat [`Vocab`].
    Single,
    /// Always builds a positional [`CompositeVocab`] choosing the smallest separator representation.
    Composite,
}

/// Resolves the effective word frequency cutoff (`0` when `pretrain` is absent or `< 5000` words,
/// otherwise [`DEFAULT_WORD_CUTOFF`]).
pub fn resolve_word_cutoff(word_cutoff: Option<usize>, pretrain: Option<&Pretrain>) -> usize {
    if let Some(explicit) = word_cutoff {
        return explicit;
    }
    match pretrain {
        Some(pt) if pt.vocab_size() >= DEFAULT_PRETRAIN_CUTOFF_THRESHOLD => DEFAULT_WORD_CUTOFF,
        _ => 0,
    }
}

/// Builds a deterministic frequency-ordered [`Vocab`] keeping entries with `count >= cutoff`.
pub fn build_frequency_vocab(items: &[String], lang: &str, cutoff: usize, lower: bool) -> Vocab {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for raw in items {
        let key = if lower {
            raw.to_lowercase()
        } else {
            raw.clone()
        };
        if key.is_empty() {
            continue;
        }
        *counts.entry(key).or_insert(0) += 1;
    }
    let min_cnt = cutoff.max(1);
    let mut ranked: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(_, cnt)| cutoff == 0 || *cnt >= min_cnt)
        .collect();
    ranked.sort_by(|a, b| Reverse(a.1).cmp(&Reverse(b.1)).then_with(|| a.0.cmp(&b.0)));
    let units: Vec<String> = ranked.into_iter().map(|(u, _)| u).collect();
    Vocab::from_units(units, lang, lower)
}

/// Builds a lowercased word [`Vocab`] together with an optional deterministic `word_ignore` list
/// sampled from singleton words according to `word_unk_drop`.
pub fn build_word_vocab_with_unk_drop(
    words: &[String],
    lang: &str,
    cutoff: usize,
    word_unk_drop: f64,
    seed: u64,
) -> (Vocab, Vec<String>) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for raw in words {
        let key = raw.to_lowercase();
        if !key.is_empty() {
            *counts.entry(key).or_insert(0) += 1;
        }
    }

    let mut ignore: Vec<String> = Vec::new();
    if word_unk_drop > 0.0 {
        let mut rng = DeterministicRng::from_u64(seed ^ 0x574F_5244_554E_4B01);
        for (w, &cnt) in &counts {
            if cnt == 1 && rng.next_f64() < word_unk_drop {
                ignore.push(w.clone());
            }
        }
    }

    let min_cnt = cutoff.max(1);
    let mut ranked: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(_, cnt)| cutoff == 0 || *cnt >= min_cnt)
        .collect();
    ranked.sort_by(|a, b| Reverse(a.1).cmp(&Reverse(b.1)).then_with(|| a.0.cmp(&b.0)));
    let units: Vec<String> = ranked.into_iter().map(|(u, _)| u).collect();
    (Vocab::from_units(units, lang, true), ignore)
}

/// Builds a deterministic [`CharVocab`] from observed word strings.
pub fn build_char_vocab_from_words(words: &[String], lang: &str) -> CharVocab {
    let mut counts: BTreeMap<char, usize> = BTreeMap::new();
    for w in words {
        for ch in w.chars() {
            *counts.entry(ch).or_insert(0) += 1;
        }
    }
    let mut ranked: Vec<(char, usize)> = counts.into_iter().collect();
    ranked.sort_by_key(|&(ch, cnt)| (Reverse(cnt), ch));
    let units: Vec<String> = ranked.into_iter().map(|(ch, _)| ch.to_string()).collect();
    CharVocab::from_vocab(Vocab::from_units(units, lang, false))
}

/// Builds an XPOS [`VocabEntry`] according to [`XposVocabMode`] matching `pos/vocab.py::choose_simplest_factory`.
pub fn choose_simplest_xpos_vocab(
    xpos_values: &[String],
    lang: &str,
    mode: XposVocabMode,
) -> VocabEntry {
    let flat = build_frequency_vocab(xpos_values, lang, 0, false);
    let unique_non_prefix = flat.len().saturating_sub(4);

    match mode {
        XposVocabMode::Single => VocabEntry::Base(flat),
        XposVocabMode::Auto if unique_non_prefix <= XPOS_AUTO_COMPOSITE_THRESHOLD => {
            VocabEntry::Base(flat)
        }
        XposVocabMode::Auto | XposVocabMode::Composite => {
            let mut best_comp: Option<(usize, CompositeVocab)> = None;
            for sep in XPOS_COMPOSITE_SEPARATORS {
                let comp = CompositeVocab::build_positional(xpos_values, lang, sep);
                let total_size: usize = comp.lens().into_iter().sum();
                let is_better = match &best_comp {
                    None => true,
                    Some((best_sz, _)) => total_size < *best_sz,
                };
                if is_better {
                    best_comp = Some((total_size, comp));
                }
            }
            if let Some((best_sz, comp)) = best_comp
                && (mode == XposVocabMode::Composite || best_sz < flat.len())
            {
                return VocabEntry::Composite(comp);
            }
            VocabEntry::Base(flat)
        }
    }
}

/// Contextual embedder wrapper that freezes an arbitrary [`ContextualEmbedder`] into
/// deterministic evaluation mode (`ExecutionMode::Eval`) and detaches all output tensors.
///
/// Prevents `E404` missing-RNG dropout errors and eliminates unnecessary autograd tape
/// retention when a frozen Hugging Face backbone (with `dropout > 0`) is attached to any
/// trainer whose forward pass propagates `ExecutionMode::Train`.
pub struct FrozenEvalEmbedder {
    inner: Arc<dyn ContextualEmbedder>,
}

impl std::fmt::Debug for FrozenEvalEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrozenEvalEmbedder")
            .field("model_name", &self.inner.model_name())
            .field("hidden_size", &self.inner.hidden_size())
            .field("num_layers", &self.inner.num_layers())
            .finish()
    }
}

impl FrozenEvalEmbedder {
    /// Wraps `inner` so every embedding call runs in `ExecutionMode::Eval` and returns
    /// detached tensors.
    pub fn new(inner: Arc<dyn ContextualEmbedder>) -> Self {
        // DD:DQ-228 — Isolates frozen contextual backbones in Eval mode with detached outputs.
        Self { inner }
    }

    /// Returns a shared reference to the wrapped [`ContextualEmbedder`].
    pub fn inner(&self) -> &Arc<dyn ContextualEmbedder> {
        &self.inner
    }
}

impl ContextualEmbedder for FrozenEvalEmbedder {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }

    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn device(&self) -> &ComputeDevice {
        self.inner.device()
    }

    fn embed_subwords(&self, batch: &SubwordBatch, _mode: ExecutionMode) -> Result<Tensor> {
        let out = self.inner.embed_subwords(batch, ExecutionMode::Eval)?;
        Ok(out.detach())
    }

    fn embed_sentences(
        &self,
        sentences: &[Vec<String>],
        _mode: ExecutionMode,
    ) -> Result<Vec<Tensor>> {
        let reps = self.inner.embed_sentences(sentences, ExecutionMode::Eval)?;
        Ok(reps.into_iter().map(|t| t.detach()).collect())
    }
}

/// Wraps a frozen [`ContextualEmbedder`] inside a [`FrozenEvalEmbedder`] trait object.
pub fn wrap_frozen_contextual_embedder(
    inner: Arc<dyn ContextualEmbedder>,
) -> Arc<dyn ContextualEmbedder> {
    Arc::new(FrozenEvalEmbedder::new(inner))
}

/// Contextual embedder wrapping a frozen Hugging Face [`TransformerEncoder`] with trainable
/// PEFT/LoRA adapters stored in a dedicated auxiliary [`ParamStore`].
struct TrainableLoraEmbedder {
    model_name: String,
    encoder: TransformerEncoder,
    tokenizer: Arc<dyn SubwordTokenizer>,
    layer_mix: LayerMix,
    sliding_window: Option<SlidingWindowConfig>,
    rng: Mutex<DeterministicRng>,
    // Retained for lifetime of frozen base encoder parameters.
    _base_store: ParamStore,
}

impl TrainableLoraEmbedder {
    fn embed_single_subword_ids(&self, ids: &[u32], mode: ExecutionMode) -> Result<Tensor> {
        let dev = self.encoder.device();
        let len = ids.len();
        let input_ids = Tensor::from_slice_u32(ids, [1, len], dev)?;
        let attention_mask = Tensor::from_slice_u8(&vec![1u8; len], [1, len], dev)?;
        let batch = SubwordBatch::new(input_ids, attention_mask, None)?;
        let out = self.embed_subwords(&batch, mode)?;
        out.squeeze(0)
    }
}

impl ContextualEmbedder for TrainableLoraEmbedder {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn hidden_size(&self) -> usize {
        self.encoder.config().hidden_size
    }

    fn num_layers(&self) -> usize {
        self.encoder.config().num_hidden_layers
    }

    fn device(&self) -> &ComputeDevice {
        self.encoder.device()
    }

    fn embed_subwords(&self, batch: &SubwordBatch, mode: ExecutionMode) -> Result<Tensor> {
        let all_layers = if mode.is_train() {
            let mut guard = self.rng.lock().map_err(|_| {
                StanzaError::training("TrainableLoraEmbedder RNG mutex was poisoned")
            })?;
            self.encoder
                .forward_all_layers(batch, mode, Some(&mut *guard))?
        } else {
            self.encoder.forward_all_layers(batch, mode, None)?
        };
        self.layer_mix.forward(&all_layers, mode)
    }

    fn embed_sentences(
        &self,
        sentences: &[Vec<String>],
        mode: ExecutionMode,
    ) -> Result<Vec<Tensor>> {
        let dev = self.encoder.device();
        let dtype = DType::F32;
        let mut results = Vec::with_capacity(sentences.len());

        for words in sentences {
            if words.is_empty() {
                results.push(Tensor::zeros([0, self.hidden_size()], dtype, dev)?);
                continue;
            }
            let tokenized = self.tokenizer.tokenize_sentence(words)?;
            let seq_len = tokenized.input_ids.len();

            let subword_reps = if let Some(win_cfg) = &self.sliding_window
                && seq_len > win_cfg.max_length
            {
                let windows = split_into_windows(seq_len, win_cfg)?;
                let mut win_embs = Vec::with_capacity(windows.len());
                for range in &windows {
                    let slice = &tokenized.input_ids[range.start..range.end];
                    win_embs.push(self.embed_single_subword_ids(slice, mode)?);
                }
                merge_window_embeddings(&win_embs, &windows, seq_len)?
            } else {
                self.embed_single_subword_ids(&tokenized.input_ids, mode)?
            };

            let pooled = pool_subwords_to_words(
                &subword_reps,
                &tokenized.word_spans,
                SubwordPoolingStrategy::Last,
            )?;
            results.push(pooled);
        }
        Ok(results)
    }
}

/// Loads a local Hugging Face transformer directory (`config.json`, `tokenizer.json`, weights),
/// freezes every base encoder weight, attaches trainable LoRA adapters into a dedicated
/// auxiliary [`ParamStore`], and returns `(embedder, lora_store)` ready for
/// [`crate::engine::TrainingEngine::fit_or_resume_with_aux`].
pub fn build_lora_contextual_embedder(
    model_dir: &Path,
    lora_config: &LoraConfig,
    bert_hidden_layers: Option<usize>,
    device: &ComputeDevice,
    seed: u64,
) -> Result<(Arc<dyn ContextualEmbedder>, ParamStore)> {
    // DD:DQ-216 — Isolates trainable LoRA weights in a dedicated auxiliary ParamStore while freezing the HF base encoder.
    lora_config.validate()?;
    let config_path = model_dir.join("config.json");
    let tokenizer_path = model_dir.join("tokenizer.json");
    let hf_cfg = load_hf_transformer_config(&config_path)?;
    let tokenizer: Arc<dyn SubwordTokenizer> =
        Arc::new(HfSubwordTokenizer::from_file(&tokenizer_path)?);

    let weights_path = ["model.safetensors", "pytorch_model.bin", "pytorch_model.pt"]
        .into_iter()
        .map(|f| model_dir.join(f))
        .find(|p| p.is_file())
        .ok_or_else(|| {
            StanzaError::dataset(format!(
                "no supported HF weights file found in '{}'",
                model_dir.display()
            ))
        })?;

    let load_opts = CheckpointLoadOptions::new()
        .with_device(device.clone())
        .with_key_mapper(TensorKeyMapper::new());
    let ckpt = load_checkpoint(&weights_path, &load_opts)?;

    let base_store = ParamStore::new(device.clone(), DType::F32);
    let mut init_rng = DeterministicRng::from_u64(seed);
    let mut encoder =
        TransformerEncoder::new(&base_store.scope(""), hf_cfg.clone(), &mut init_rng)?;

    let expected_names: BTreeMap<String, ()> = base_store
        .named_params()?
        .into_keys()
        .map(|n| (n, ()))
        .collect();
    let mut mapped: BTreeMap<String, Tensor> = BTreeMap::new();
    for (raw_key, tensor) in ckpt.tensors {
        let norm_key = normalize_hf_key(&raw_key);
        if expected_names.contains_key(&norm_key) {
            mapped.insert(norm_key, tensor);
        }
    }
    base_store.load_tensors(&mapped, true)?;
    for (_, param) in base_store.named_params()? {
        param.freeze();
    }

    let lora_store = ParamStore::new(device.clone(), DType::F32);
    let attached = encoder.attach_lora(&lora_store.scope(""), lora_config, &mut init_rng)?;
    if attached == 0 {
        return Err(StanzaError::training(
            "LoraConfig::target_modules matched zero projections in TransformerEncoder",
        ));
    }

    let max_layers = hf_cfg.num_hidden_layers + 1;
    let mix_mode = match bert_hidden_layers {
        Some(k) if k > 0 => LayerMixMode::MeanLastK(k.min(max_layers)),
        _ => LayerMixMode::LastLayer,
    };
    let layer_mix = LayerMix::new(&base_store.scope("_layer_mix"), mix_mode)?;
    for (_, param) in base_store.named_params()? {
        param.freeze();
    }

    let max_pos = hf_cfg.max_position_embeddings;
    let sliding_window = if max_pos > 1 {
        let overlap = DEFAULT_SLIDING_WINDOW_OVERLAP.min(max_pos - 1);
        Some(SlidingWindowConfig::new(max_pos, overlap))
    } else {
        None
    };

    let model_name = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf_lora")
        .to_string();

    let embedder = TrainableLoraEmbedder {
        model_name,
        encoder,
        tokenizer,
        layer_mix,
        sliding_window,
        rng: Mutex::new(DeterministicRng::from_u64(seed ^ 0x4C6F_5241)),
        _base_store: base_store,
    };

    Ok((Arc::new(embedder), lora_store))
}

/// Exports trainable LoRA tensors from `lora_store` into a single-file `safetensors` [`Checkpoint`]
/// with `lora_rank`, `lora_alpha`, `lora_dropout`, and `lora_target_modules` metadata so
/// layer-6 `stanza_resf_models::bridge::load_lora_adapter_from_path` loads `best/bert_lora.safetensors`
/// directly.
pub fn export_lora_checkpoint(
    lora_store: &ParamStore,
    lora_config: &LoraConfig,
) -> Result<Checkpoint> {
    let targets: Vec<CheckpointValue> = lora_config
        .target_modules
        .iter()
        .cloned()
        .map(CheckpointValue::String)
        .collect();
    let metadata = CheckpointMetadata::new()
        .with_model_kind("bert_lora")
        .with_config_entry("lora_rank", CheckpointValue::Int(lora_config.rank as i64))
        .with_config_entry("lora_alpha", CheckpointValue::Float(lora_config.alpha))
        .with_config_entry("lora_dropout", CheckpointValue::Float(lora_config.dropout))
        .with_config_entry("lora_target_modules", CheckpointValue::List(targets));
    let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsFile).with_metadata(metadata);
    for (name, tensor) in lora_store.export_tensors()? {
        ckpt.insert_tensor(name, tensor);
    }
    Ok(ckpt)
}

fn normalize_hf_key(raw: &str) -> String {
    let mut key = raw.to_string();
    for pref in HF_WEIGHT_PREFIXES {
        if let Some(rest) = key.strip_prefix(pref) {
            key = rest.to_string();
            break;
        }
    }
    if let Some(stem) = key.strip_suffix(".gamma") {
        key = format!("{stem}.weight");
    } else if let Some(stem) = key.strip_suffix(".beta") {
        key = format!("{stem}.bias");
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn common_trainer_types_are_send_and_sync() {
        assert_send_sync::<OptimizerConfig>();
        assert_send_sync::<ParamGroupRule>();
        assert_send_sync::<LrScheduleConfig>();
    }

    #[test]
    fn optimizer_and_scheduler_factories_cover_all_variants() {
        for name in [
            "sgd", "adam", "adamw", "adagrad", "adadelta", "rmsprop", "amsgrad", "amsgradw",
        ] {
            let opt = build_optimizer(&OptimizerConfig::new(name, 1e-3)).unwrap();
            assert!((opt.learning_rate() - 1e-3).abs() < 1e-12);
        }

        let mut s_const = build_lr_scheduler(1e-3, &LrScheduleConfig::Constant).unwrap();
        assert!((s_const.step(None).unwrap() - 1e-3).abs() < 1e-12);

        let mut s_step = build_lr_scheduler(
            1e-2,
            &LrScheduleConfig::Step {
                step_size: 2,
                gamma: 0.5,
            },
        )
        .unwrap();
        assert!((s_step.step(None).unwrap() - 1e-2).abs() < 1e-12);
        assert!((s_step.step(None).unwrap() - 5e-3).abs() < 1e-12);

        let mut s_cos = build_lr_scheduler(
            1e-2,
            &LrScheduleConfig::LinearWarmupCosine {
                min_lr: 1e-4,
                warmup_steps: 2,
                total_steps: 10,
            },
        )
        .unwrap();
        assert!((s_cos.step(None).unwrap() - 5e-3).abs() < 1e-12);

        let plat_cfg = LrScheduleConfig::ReduceOnPlateau {
            mode: PlateauMode::Max,
            factor: 0.5,
            patience: 1,
            cooldown: 0,
            threshold: 0.0,
            min_lr: 1e-5,
        };
        assert!(plat_cfg.is_eval_driven());
        let mut s_plat = build_lr_scheduler(1e-2, &plat_cfg).unwrap();
        assert!((s_plat.step(Some(0.8)).unwrap() - 1e-2).abs() < 1e-12);
    }

    #[test]
    fn device_resolution_and_harmonic_mean() {
        let cpu = resolve_compute_device("cpu").unwrap();
        assert!(cpu.is_cpu());
        assert_eq!(resolve_compute_device("tpu:0").unwrap_err().code(), "E510");

        let hm = harmonic_mean(&[0.9, 0.8, 0.5], &[1.0, 1.0, 0.01]).unwrap();
        let expected = 2.01 / (1.0 / 0.9 + 1.0 / 0.8 + 0.01 / 0.5);
        assert!((hm - expected).abs() < 1e-12);
        assert_eq!(harmonic_mean(&[0.9, 0.0], &[1.0, 1.0]).unwrap(), 0.0);
        assert_eq!(
            harmonic_mean(&[0.9], &[1.0, 1.0]).unwrap_err().code(),
            "E512"
        );
    }

    #[test]
    fn layer6_internal_bug_fixes_allow_lemma_decoder_grads_and_charlm_dropout_training() {
        use stanza_resf_doc::vocab::{CharVocab, CompositeVocab, MultiVocab, Vocab, VocabEntry};
        use stanza_resf_models::common::{SEQ2SEQ_EOS_ID, SEQ2SEQ_SOS_ID, Seq2SeqVocab};
        use stanza_resf_models::depparse::{
            DepparseConfig, DepparseGoldArc, DepparseModel, DepparseWordInput,
        };
        use stanza_resf_models::lemma::{LemmaConfig, LemmaModel};
        use stanza_resf_models::pos::{PosConfig, PosGoldTags, PosModel};
        use stanza_resf_nn::charlm::{CharLm, CharLmConfig, CharLmDirection};
        use stanza_resf_nn::device::DType;
        use stanza_resf_nn::params::ParamStore;
        use stanza_resf_nn::tensor::DeterministicRng;
        use std::collections::BTreeMap;
        use std::sync::Arc;

        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(7);

        // 1. Regression check for LemmaNeuralCore::decode_step_raw Train-mode gradients.
        let char_vocab = Seq2SeqVocab::from_units(vec!["a", "b", "c"], "en");
        let pos_vocab = Seq2SeqVocab::from_units(vec!["NOUN", "VERB"], "en");
        let mut lemma_cfg = LemmaConfig::new("en", char_vocab.len(), pos_vocab.len());
        lemma_cfg.emb_dim = 6;
        lemma_cfg.pos_dim = 6;
        lemma_cfg.hidden_dim = 8;
        lemma_cfg.dropout = 0.0;
        lemma_cfg.emb_dropout = 0.0;
        lemma_cfg.pos_dropout = 0.0;
        let lemma_model = LemmaModel::new(
            lemma_cfg,
            char_vocab.clone(),
            pos_vocab.clone(),
            BTreeMap::new(),
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let a_id = char_vocab.char2id('a');
        let b_id = char_vocab.char2id('b');
        let loss = lemma_model
            .forward_loss(
                &[vec![SEQ2SEQ_SOS_ID, a_id, b_id, SEQ2SEQ_EOS_ID]],
                &[vec![SEQ2SEQ_SOS_ID, a_id]],
                &[vec![a_id, SEQ2SEQ_EOS_ID]],
                Some(&[4]),
                Some(&[0]),
                &mut rng,
            )
            .unwrap();
        let grads = loss.backward().unwrap();
        let mut found_dec_grad = false;
        for (name, param) in lemma_model.param_store().named_params().unwrap() {
            if name.contains("decoder")
                && name.contains("weight_ih")
                && let Some(g) = grads.get(&param.as_tensor())
            {
                let norm_sq: f32 = g.to_vec_f32().unwrap().iter().map(|v| v * v).sum();
                assert!(
                    norm_sq.is_finite() && norm_sq > 0.0,
                    "expected non-zero grad on {name}"
                );
                found_dec_grad = true;
            }
        }
        assert!(
            found_dec_grad,
            "expected gradient on LemmaModel decoder LSTM weight_ih"
        );

        // 2. Regression check for PosModel & DepparseModel with frozen CharLm having dropout > 0.
        let cv = CharVocab::from_vocab(Vocab::from_units(
            ["\n", " ", "c", "a", "t", "s", "i"],
            "en",
            false,
        ));
        let fwd_store = ParamStore::new(dev.clone(), DType::F32);
        let fwd_clm = Arc::new(
            CharLm::new(
                &fwd_store.scope(""),
                CharLmConfig::new(cv.len(), 6, 8)
                    .with_dropout(0.05)
                    .with_direction(CharLmDirection::Forward),
                cv.clone(),
                &mut rng,
            )
            .unwrap(),
        );
        let bwd_store = ParamStore::new(dev.clone(), DType::F32);
        let bwd_clm = Arc::new(
            CharLm::new(
                &bwd_store.scope(""),
                CharLmConfig::new(cv.len(), 6, 8)
                    .with_dropout(0.05)
                    .with_direction(CharLmDirection::Backward),
                cv.clone(),
                &mut rng,
            )
            .unwrap(),
        );

        let mut mv = MultiVocab::new();
        mv.insert(
            "word",
            VocabEntry::Base(Vocab::from_units(["cat", "sat"], "en", false)),
        );
        mv.insert(
            "lemma",
            VocabEntry::Base(Vocab::from_units(["cat", "sit"], "en", false)),
        );
        mv.insert("char", VocabEntry::Char(cv.clone()));
        mv.insert(
            "upos",
            VocabEntry::Base(Vocab::from_units(["NOUN", "VERB"], "en", false)),
        );
        mv.insert(
            "xpos",
            VocabEntry::Base(Vocab::from_units(["NN", "VBD"], "en", false)),
        );
        mv.insert(
            "feats",
            VocabEntry::Composite(CompositeVocab::build_keyed(["Number=Sing"], "en", "|").unwrap()),
        );
        mv.insert(
            "deprel",
            VocabEntry::Base(Vocab::from_units(["root", "nsubj"], "en", false)),
        );

        let mut pos_cfg = PosConfig::new("en", 12);
        pos_cfg.word_emb_dim = 6;
        pos_cfg.char = true;
        pos_cfg.charlm = true;
        pos_cfg.char_emb_dim = 6;
        pos_cfg.char_hidden_dim = 8;
        pos_cfg.charlm_transform_dim = 8;
        pos_cfg.pretrain = false;
        pos_cfg.dropout = 0.0;
        pos_cfg.word_dropout = 0.0;
        pos_cfg.rec_dropout = 0.0;
        let pos_model = PosModel::new(
            pos_cfg,
            mv.clone(),
            Vec::new(),
            None,
            Some(Arc::clone(&fwd_clm)),
            Some(Arc::clone(&bwd_clm)),
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let pos_loss = pos_model
            .forward_loss(
                &[vec!["cat".to_string(), "sat".to_string()]],
                &[PosGoldTags {
                    upos: Some(vec!["NOUN".to_string(), "VERB".to_string()]),
                    xpos: Some(vec!["NN".to_string(), "VBD".to_string()]),
                    feats: Some(vec!["_".to_string(), "_".to_string()]),
                }],
                &mut rng,
            )
            .unwrap();
        assert!(pos_loss.to_scalar_f32().unwrap().is_finite());

        let mut dep_cfg = DepparseConfig::new("en", 12);
        dep_cfg.word_emb_dim = 6;
        dep_cfg.tag_emb_dim = 6;
        dep_cfg.char = true;
        dep_cfg.charlm = true;
        dep_cfg.char_emb_dim = 6;
        dep_cfg.char_hidden_dim = 8;
        dep_cfg.deep_biaff_hidden_dim = 8;
        dep_cfg.pretrain = false;
        dep_cfg.dropout = 0.0;
        dep_cfg.word_dropout = 0.0;
        dep_cfg.rec_dropout = 0.0;
        let dep_model = DepparseModel::new(
            dep_cfg,
            mv,
            Vec::new(),
            None,
            Some(fwd_clm),
            Some(bwd_clm),
            None,
            dev,
            &mut rng,
        )
        .unwrap();
        let dep_loss = dep_model
            .forward_loss(
                &[vec![
                    DepparseWordInput::new("cat", None, Some("NOUN"), Some("NN"), None),
                    DepparseWordInput::new("sat", None, Some("VERB"), Some("VBD"), None),
                ]],
                &[vec![
                    DepparseGoldArc {
                        head: 2,
                        deprel: "nsubj".to_string(),
                    },
                    DepparseGoldArc {
                        head: 0,
                        deprel: "root".to_string(),
                    },
                ]],
                &mut rng,
            )
            .unwrap();
        assert!(dep_loss.to_scalar_f32().unwrap().is_finite());
    }

    #[test]
    fn frozen_eval_embedder_and_training_3_layer6_fixes_regression() {
        use stanza_resf_doc::Tree;
        use stanza_resf_doc::vocab::MultiVocab;
        use stanza_resf_models::constituency::{
            ConstituencyConfig, ConstituencyModel, ConstituencyVocabs,
        };
        use stanza_resf_models::ner::{NerConfig, NerModel};
        use stanza_resf_models::sentiment::{ConvFilterSpec, SentimentConfig, SentimentModel};
        use stanza_resf_nn::{
            CharLm, CharLmConfig, CharLmDirection, Pretrain, TransformerConfig, save_safetensors,
        };

        assert_send_sync::<FrozenEvalEmbedder>();

        let dev = ComputeDevice::cpu();
        let mut rng = DeterministicRng::from_u64(303);

        // 1. Build a tiny local HF directory WITH dropout > 0 to verify FrozenEvalEmbedder
        //    and TrainableLoraEmbedder gradient propagation on NerModel & SentimentModel.
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_common_l6_fix_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg_json = r#"{
            "model_type": "bert",
            "vocab_size": 16,
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "pad_token_id": 0,
            "hidden_dropout_prob": 0.2,
            "attention_probs_dropout_prob": 0.2
        }"#;
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();
        let tok_json = r#"{
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                    "alice": 4, "met": 5, "bob": 6, "great": 7, "movie": 8
                }
            },
            "post_processor": {
                "type": "BertProcessing",
                "cls": ["[CLS]", 1],
                "sep": ["[SEP]", 2]
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let base_store = ParamStore::new(dev.clone(), DType::F32);
        let tcfg = TransformerConfig::new(16, 8, 1, 2, 16, 32)
            .with_type_vocab_size(2)
            .with_pad_token_id(0)
            .with_hidden_dropout_prob(0.2)
            .with_attention_probs_dropout_prob(0.2);
        let _enc = TransformerEncoder::new(&base_store.scope(""), tcfg, &mut rng).unwrap();
        save_safetensors(
            dir.join("model.safetensors"),
            &base_store.export_tensors().unwrap(),
            &stanza_resf_nn::CheckpointMetadata::new(),
        )
        .unwrap();

        // FrozenEvalEmbedder must succeed even in ExecutionMode::Train with dropout > 0.
        let raw_frozen =
            stanza_resf_models::load_transformer_embedder(&dir, Some(1), &dev).unwrap();
        let wrapped_frozen = wrap_frozen_contextual_embedder(raw_frozen);
        let frozen_reps = wrapped_frozen
            .embed_sentences(
                &[vec!["Alice".to_string(), "met".to_string()]],
                ExecutionMode::Train,
            )
            .unwrap();
        assert_eq!(frozen_reps[0].dims(), vec![2, 8]);

        // LoRA gradient flow on NerModel (previously blocked by hardcoded ExecutionMode::Eval).
        let lora_cfg = LoraConfig::new(2, 4.0)
            .with_dropout(0.0)
            .with_target_modules(["query", "value"]);
        let (ner_embedder, ner_lora_store) =
            build_lora_contextual_embedder(&dir, &lora_cfg, Some(1), &dev, 11).unwrap();
        let mut ner_mv = MultiVocab::new();
        ner_mv.insert(
            "char",
            VocabEntry::Char(CharVocab::build_from_texts(
                ["Alice", "met", "Bob"],
                "en",
                0,
                false,
            )),
        );
        ner_mv.insert(
            "tag",
            VocabEntry::Composite(
                CompositeVocab::from_positional_vocabs(
                    "en",
                    "",
                    vec![Vocab::from_units(["S-PER", "O"], "en", false)],
                )
                .unwrap(),
            ),
        );
        let mut ner_cfg = NerConfig::new("en");
        ner_cfg.word_emb_dim = 0;
        ner_cfg.char = false;
        ner_cfg.hidden_dim = 8;
        ner_cfg.dropout = 0.0;
        ner_cfg.word_dropout = 0.0;
        ner_cfg.locked_dropout = 0.0;
        ner_cfg.bert_model = Some(dir.to_string_lossy().to_string());
        let ner_model = NerModel::new(
            ner_cfg,
            ner_mv,
            None,
            None,
            None,
            Some(ner_embedder),
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let ner_loss = ner_model
            .forward_loss(
                &[vec![
                    "Alice".to_string(),
                    "met".to_string(),
                    "Bob".to_string(),
                ]],
                &[vec![
                    vec!["S-PER".to_string()],
                    vec!["O".to_string()],
                    vec!["S-PER".to_string()],
                ]],
                &mut rng,
            )
            .unwrap();
        let ner_grads = ner_loss.backward().unwrap();
        let ner_lora_has_grad = ner_lora_store
            .named_params()
            .unwrap()
            .values()
            .any(|p| ner_grads.get(&p.as_tensor()).is_some());
        assert!(
            ner_lora_has_grad,
            "NerModel::forward_loss must propagate gradients into bert_lora"
        );

        // LoRA gradient flow on SentimentModel CNN (previously blocked by hardcoded ExecutionMode::Eval).
        let (sent_embedder, sent_lora_store) =
            build_lora_contextual_embedder(&dir, &lora_cfg, Some(1), &dev, 22).unwrap();
        let pt_vocab = Vocab::from_units(["great", "movie", "alice", "bob"], "en", false);
        let pt_mat = Tensor::ones([pt_vocab.len(), 6], DType::F32, &dev).unwrap();
        let pretrain = Arc::new(Pretrain::from_parts(pt_vocab, pt_mat).unwrap());
        let mut sent_cfg = SentimentConfig::new(2);
        sent_cfg.filter_sizes = vec![ConvFilterSpec::OneDim(1), ConvFilterSpec::OneDim(2)];
        sent_cfg.filter_channels = vec![4, 4];
        sent_cfg.fc_shapes = vec![4];
        sent_cfg.dropout = 0.0;
        sent_cfg.bilstm = false;
        sent_cfg.bert_model = Some(dir.to_string_lossy().to_string());
        let sent_model = SentimentModel::new(
            sent_cfg,
            vec!["0".to_string(), "1".to_string()],
            Arc::clone(&pretrain),
            None,
            None,
            None,
            Some(sent_embedder),
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let sent_loss = sent_model
            .forward_loss(
                &[vec!["great".to_string(), "movie".to_string()]],
                &[1],
                &mut rng,
            )
            .unwrap();
        let sent_grads = sent_loss.backward().unwrap();
        let sent_lora_has_grad = sent_lora_store
            .named_params()
            .unwrap()
            .values()
            .any(|p| sent_grads.get(&p.as_tensor()).is_some());
        assert!(
            sent_lora_has_grad,
            "SentimentModel::forward_loss must propagate gradients into bert_lora"
        );

        // ConstituencyModel with dropout > 0 CharLm must succeed in forward_loss (Eval-pinned CharLm).
        let cv = CharVocab::build_from_texts(["great", "movie", " "], "en", 0, false);
        let fwd_store = ParamStore::new(dev.clone(), DType::F32);
        let bwd_store = ParamStore::new(dev.clone(), DType::F32);
        let fwd_cfg = CharLmConfig::new(cv.len(), 6, 8)
            .with_dropout(0.3)
            .with_direction(CharLmDirection::Forward);
        let bwd_cfg = CharLmConfig::new(cv.len(), 6, 8)
            .with_dropout(0.3)
            .with_direction(CharLmDirection::Backward);
        let fwd_clm =
            Arc::new(CharLm::new(&fwd_store.scope(""), fwd_cfg, cv.clone(), &mut rng).unwrap());
        let bwd_clm = Arc::new(CharLm::new(&bwd_store.scope(""), bwd_cfg, cv, &mut rng).unwrap());
        let tree = Tree::from_ptb_str("(ROOT (NP (JJ great) (NN movie)))").unwrap();
        let mut con_cfg = ConstituencyConfig::new();
        con_cfg.hidden_size = 8;
        con_cfg.transition_embedding_dim = 4;
        con_cfg.transition_hidden_size = 6;
        con_cfg.tag_embedding_dim = 4;
        con_cfg.delta_embedding_dim = 4;
        con_cfg.num_lstm_layers = 1;
        con_cfg.num_tree_lstm_layers = 1;
        con_cfg.num_output_layers = 1;
        con_cfg.word_dropout = 0.0;
        con_cfg.predict_dropout = 0.0;
        con_cfg.lstm_input_dropout = 0.0;
        con_cfg.lstm_layer_dropout = 0.0;
        let con_vocabs = ConstituencyVocabs::from_trees(
            std::slice::from_ref(&tree),
            con_cfg.transition_scheme,
            con_cfg.reversed,
        )
        .unwrap();
        let con_model = ConstituencyModel::new(
            con_cfg,
            con_vocabs,
            pretrain,
            Some(fwd_clm),
            Some(bwd_clm),
            None,
            dev,
            &mut rng,
        )
        .unwrap();
        let con_loss = con_model.forward_loss(&[tree], &mut rng).unwrap();
        assert!(con_loss.to_scalar_f32().unwrap().is_finite());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
