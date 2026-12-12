//! Layer-5 neural network foundation engine for the Rust Stanza workspace.
//!
//! This crate isolates third-party tensor and checkpoint crates behind Stanza-owned,
//! `Send + Sync` abstractions while depending unidirectionally only on layer-1
//! `stanza-infra` and layer-2 `stanza-doc`. Complete 16-module layer-5 architecture
//! spanning device/tensor/autograd, parameter storage, safe checkpoints (canonical
//! `safetensors`, PyTorch ZIP `.pt`, and legacy sequential `.pt`), foundational layers
//! and 1-D CNNs, optimizers/schedulers, RNNs (`PackedSequence`, `BiLstm`, `HighwayLstm`,
//! `CharacterModel`), structural scorers and decoders (`Biaffine`, `LinearChainCrf`,
//! `Seq2Seq`, `Chu-Liu/Edmonds MST`), shared representations (`Pretrain`, `CharLm`,
//! `FoundationCache`), built-in `TransformerEncoder`/`ContextualEmbedder`/PEFT(`LoRA`),
//! and offline golden-tensor parity verification.

#![deny(unsafe_code)]

// DD:DQ-99 — Uses Candle as the primary pure-Rust tensor backend isolated behind internal adapters.
// DD:DQ-100 — Establishes layer-5 crates/stanza-nn with unidirectional dependency on layers 1 and 2 only.
// DD:DQ-102 — Keeps default CPU execution with optional accelerator features and Send + Sync contracts.
// DD:DQ-117 — Completes 16-module layer-5 crates/stanza-nn non-destructively with zero new external dependencies.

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
