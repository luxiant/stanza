//! Part-of-speech and morphological feature tagger (`PosModel`, `PosProcessor`).
//!
//! Mirrors `stanza/models/pos/{model.py, trainer.py, data.py}` (`v1.15.1` `tag_columns`
//! canonical parameter naming with automatic legacy state-dict key remapping) and
//! `stanza/pipeline/pos_processor.py`.

// DD:DQ-142 — Exposes PosConfig, TagColumnLink, PosModel, PosProcessor, and PosProcessorFactory.

mod model;
mod processor;

pub use model::{
    PosBatchLogits, PosConfig, PosGoldTags, PosModel, PosPrediction, TagColumnLink,
    remap_legacy_state_dict,
};
pub(crate) use model::{
    encode_char_tensor, encode_pretrain_ids, load_optional_bert_lora, pad_sentence_tensors,
};
pub use processor::{PosProcessor, PosProcessorFactory};
