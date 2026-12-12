//! Pure-Rust character-level BiLSTM(+CRF) morphological segmentation model and processor
//! (`DQ-155`, `STOP-0` ruling 6).
//!
//! Segments surface words into morpheme sequences using character-level BMES boundary tagging
//! (`char_emb` → `Dropout` → multi-layer `BiLstm` `encoder` → `Dropout` → `Linear` `tag_clf`
//! → optional `LinearChainCrf` `crf`), without any external runtime or third-party crate
//! dependencies.

// DD:DQ-155 — Exposes pure-Rust MorphSegConfig, MorphSegModel, MorphSegProcessor, MorphSegProcessorFactory, and BMES utilities.

pub mod model;
pub mod processor;

pub use model::{
    DEFAULT_MORPHSEG_BATCH_SIZE, DEFAULT_MORPHSEG_DELIMITER, MORPHSEG_BMES_TAGS, MorphSegConfig,
    MorphSegModel, build_default_bmes_vocab, decode_bmes_morphemes, encode_morphemes_to_bmes,
    is_punctuation_only,
};
pub use processor::{MorphSegProcessor, MorphSegProcessorFactory};
