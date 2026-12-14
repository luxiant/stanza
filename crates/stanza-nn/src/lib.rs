//! Layer-5 pure-Rust neural network foundation engine for the `stanza-resf` workspace.
//!
//! `stanza-resf-nn` depends unidirectionally on layers 1 and 2 (`stanza-resf-infra`, `stanza-resf-doc`) and
//! isolates third-party tensor (`candle-core`, `candle-nn`) and checkpoint (`safetensors`)
//! crates behind `Send + Sync` Stanza-owned abstractions. Default builds execute on CPU;
//! optional `cuda` and `metal` features forward GPU support. Most users should depend on the
//! top-level `stanza-resf` facade crate rather than this component directly.
//!
//! # Feature Flags
//!
//! | Feature | Default | Enabled Capabilities | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | CPU tensor execution, safe checkpoints, layers, optimizers | Pure-Rust `candle-core`, `candle-nn`, `safetensors` |
//! | `cuda` | No | NVIDIA CUDA acceleration | Enables `candle-core/cuda`, `candle-nn/cuda` |
//! | `metal` | No | Apple Silicon Metal acceleration | Enables `candle-core/metal`, `candle-nn/metal` |
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`device`], [`tensor`] | [`ComputeDevice`], [`DeviceRequest`], [`DType`], [`Tensor`], and deterministic RNG |
//! | [`params`], [`weights`] | [`ParamStore`] and non-executing `.pt` / canonical `safetensors` [`Checkpoint`] I/O |
//! | [`layers`], [`rnn`], [`biaffine`], [`crf`], [`seq2seq`], [`mst`] | Core layers, BiLSTM/HighwayLSTM, biaffine scorers, CRF, Seq2Seq, and Chu-Liu/Edmonds MST |
//! | [`pretrain`], [`charlm`], [`cache`], [`transformer`] | [`Pretrain`], [`CharLm`], [`FoundationCache`], [`TransformerEncoder`], and [`LoraAdapter`] |
//! | [`optim`], [`parity`] | Optimizers, LR schedulers, gradient clipping, and golden-tensor parity checks |
//!
//! # Quick Start
//!
//! ```rust
//! use stanza_resf_nn::{ComputeDevice, Tensor};
//!
//! # fn main() -> stanza_resf_infra::Result<()> {
//! let device = ComputeDevice::cpu();
//! let tensor = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], vec![2, 2], &device)?;
//! assert_eq!(tensor.dims(), vec![2, 2]);
//! assert_eq!(tensor.to_vec_f32()?, vec![1.0, 2.0, 3.0, 4.0]);
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

// DD:DQ-99 — Uses Candle as the primary pure-Rust tensor backend isolated behind internal adapters.
// DD:DQ-100 — Establishes layer-5 crates/stanza-nn with unidirectional dependency on layers 1 and 2 only.
// DD:DQ-102 — Keeps default CPU execution with optional accelerator features and Send + Sync contracts.
// DD:DQ-117 — Completes 16-module layer-5 crates/stanza-nn non-destructively with zero new external dependencies.
// DD:DQ-267 — Declares CPU-default docs.rs target metadata without enabling GPU features.
// DD:DQ-268 — Formats layer-5 crate documentation with feature table, module table, facade note, and offline doctest.

pub mod biaffine;
pub mod cache;
pub mod charlm;
pub mod crf;
pub mod device;
pub mod layers;
pub mod mst;
pub mod optim;
pub mod params;
pub mod parity;
pub mod pretrain;
pub mod rnn;
pub mod seq2seq;
pub mod tensor;
pub mod transformer;
pub mod weights;

pub use biaffine::{
    BiaffineScorer, DeepBiaffineConfig, DeepBiaffineScorer, PairwiseBiaffineScorer,
    PairwiseBilinear,
};
pub use cache::{CacheKey, CacheStats, FoundationCache};
pub use charlm::{CHARLM_END, CHARLM_START, CharLm, CharLmConfig, CharLmDirection};
pub use crf::{CrfConfig, LinearChainCrf, ViterbiPath};
pub use device::{ComputeDevice, DType, DeviceKind, DeviceRequest};
pub use layers::{
    Activation, Conv1d, Conv1dConfig, Dropout, Embedding, InitStrategy, LayerNorm, Linear,
    LockedDropout, TextCnn, TextCnnConfig, WordDropout,
};
pub use mst::{
    chuliu_edmonds, chuliu_edmonds_one_root, chuliu_edmonds_one_root_tensor, chuliu_edmonds_tensor,
};
pub use optim::{
    AdaDelta, AdaGrad, Adam, AdamW, ConstantLr, GradAccumulator, GradClip, LinearWarmupCosineLr,
    LrScheduler, Optimizer, OptimizerConfig, OptimizerState, ParamGroupRule, ParamOptimState,
    PlateauMode, ReduceOnPlateauLr, RmsProp, SchedulerState, Sgd, StepLr, StepStats,
    build_optimizer, clip_gradients,
};
pub use params::{LoadReport, Param, ParamId, ParamScope, ParamStore};
pub use parity::{
    GoldenCase, ParityDiff, ParityReport, Tolerance, compare_tensor, compare_tensor_maps,
    verify_golden_case,
};
pub use pretrain::{Pretrain, PretrainTextOptions};
pub use rnn::{
    BiLstm, CharModelConfig, CharacterModel, HighwayLstm, HighwayLstmConfig, LstmConfig, LstmState,
    PackedSequence, pack_padded_sequence, pad_packed_sequence,
};
pub use seq2seq::{
    AttentionKind, BasicAttention, BeamHypothesis, BeamSearchConfig, Seq2SeqConfig, Seq2SeqDecoder,
    Seq2SeqEncoded, Seq2SeqEncoder, decode_beam, decode_greedy, forward_train,
};
pub use tensor::{DeterministicRng, ExecutionMode, GradStore, RngSeed, Shape, Tensor, TensorId};
pub use transformer::{
    ContextualEmbedder, DEFAULT_LORA_ALPHA, DEFAULT_LORA_DROPOUT, DEFAULT_LORA_RANK,
    DEFAULT_LORA_TARGET_MODULES, DEFAULT_SLIDING_WINDOW_MAX_LENGTH, DEFAULT_SLIDING_WINDOW_OVERLAP,
    LayerMix, LayerMixMode, LoraAdapter, LoraBiasMode, LoraConfig, LoraLinear,
    MultiHeadSelfAttention, SlidingWindowConfig, SubwordBatch, SubwordPoolingStrategy,
    SubwordTokenizer, TokenizedSentence, TransformerConfig, TransformerEmbedder,
    TransformerEmbeddings, TransformerEncoder, TransformerEncoderLayer, VocabSubwordTokenizer,
    merge_window_embeddings, normalize_lora_key, pool_subwords_to_words, split_into_windows,
};
pub use weights::{
    BUNDLE_METADATA_FILENAME, BUNDLE_VOCAB_FILENAME, BUNDLE_WEIGHTS_FILENAME,
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, CheckpointFormat, CheckpointInspection,
    CheckpointLoadOptions, CheckpointMetadata, CheckpointValue, DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_NESTING_DEPTH, DEFAULT_MAX_PICKLE_BYTES, DEFAULT_MAX_TOTAL_TENSOR_BYTES,
    TensorInfo, TensorKeyMapper, convert_pytorch_to_safetensors, detect_checkpoint_format,
    inspect_checkpoint, inspect_checkpoint_with_options, load_checkpoint, load_pytorch_checkpoint,
    load_safetensors_bundle, load_safetensors_file, save_checkpoint, save_safetensors,
};
