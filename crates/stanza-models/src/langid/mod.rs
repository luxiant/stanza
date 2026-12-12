//! Character-level BiLSTM language identification model and processor (`DQ-154`).
//!
//! Mirrors Stanford Stanza `v1.15.1` `stanza/models/langid/{model.py, data.py}` and
//! `stanza/pipeline/langid_processor.py`, providing pure-`std` text cleaning (`clean_text`),
//! `(5-2)` `lang_subset` intersection filtering with `E406` rejection on empty subsets or
//! empty intersections, empty-text `<PAD>` safety, and seamless wiring into layer-4
//! [`stanza_pipeline::MultilingualPipeline`].

// DD:DQ-154 — Exposes LangIdConfig, LangIdModel, LangIdProcessor, LangIdProcessorFactory, and clean_text.

pub mod model;
pub mod processor;

pub use model::{
    DEFAULT_LANGID_BATCH_SIZE, DEFAULT_LANGID_MAX_SEQ_LENGTH, LANGID_PAD_TOKEN, LANGID_UNK_TOKEN,
    LangIdConfig, LangIdModel, clean_text, normalize_langid_code,
};
pub use processor::{LangIdProcessor, LangIdProcessorFactory};
