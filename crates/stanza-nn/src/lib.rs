//! Layer-5 neural network foundation engine for the Rust Stanza workspace.
//!
//! This crate isolates third-party tensor and checkpoint crates behind Stanza-owned,
//! `Send + Sync` abstractions while depending unidirectionally only on layer-1
//! `stanza-infra` and layer-2 `stanza-doc`.

#![deny(unsafe_code)]

// DD:DQ-99 — Uses Candle as the primary pure-Rust tensor backend isolated behind internal adapters.
// DD:DQ-100 — Establishes layer-5 crates/stanza-nn with unidirectional dependency on layers 1 and 2 only.
// DD:DQ-102 — Keeps default CPU execution with optional accelerator features and Send + Sync contracts.

pub mod device;
pub mod layers;
pub mod optim;
pub mod params;
pub mod parity;
pub mod tensor;
pub mod weights;

pub use device::{ComputeDevice, DType, DeviceKind, DeviceRequest};
pub use layers::{
    Activation, Dropout, Embedding, InitStrategy, LayerNorm, Linear, LockedDropout, WordDropout,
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
pub use tensor::{DeterministicRng, ExecutionMode, GradStore, RngSeed, Shape, Tensor, TensorId};
pub use weights::{
    BUNDLE_METADATA_FILENAME, BUNDLE_VOCAB_FILENAME, BUNDLE_WEIGHTS_FILENAME,
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, CheckpointFormat, CheckpointInspection,
    CheckpointLoadOptions, CheckpointMetadata, CheckpointValue, DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_NESTING_DEPTH, DEFAULT_MAX_PICKLE_BYTES, DEFAULT_MAX_TOTAL_TENSOR_BYTES,
    TensorInfo, TensorKeyMapper, convert_pytorch_to_safetensors, detect_checkpoint_format,
    inspect_checkpoint, inspect_checkpoint_with_options, load_checkpoint, load_pytorch_checkpoint,
    load_safetensors_bundle, load_safetensors_file, save_checkpoint, save_safetensors,
};
