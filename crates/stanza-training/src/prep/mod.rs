//! Corpus preprocessing utilities and static pretrained word-vector builders.
//!
//! Provides deterministic dataset splitting, CoNLL-U corpus loading with optional
//! extended UD validation, task-specific annotation stripping, layer-7 query
//! transformations (`UdEnhancer`, `SsurgeonRuleSet`, `TsurgeonScript`), and
//! plain-text / checkpoint `Pretrain` conversion into canonical `safetensors`.

// DD:DQ-216 — Establishes the prep module under layer-8 stanza-resf-training.
// DD:DQ-217 — Exposes deterministic corpus splitting, annotation stripping, and layer-7 query transforms.
// DD:DQ-218 — Exposes plain-text and checkpoint Pretrain builders with filtering and L2 normalization.

/// Deterministic corpus splitting, CoNLL-U loading, annotation stripping, and layer-7 transforms.
pub mod corpus;
/// Plain-text and checkpoint static word-vector (`Pretrain`) conversion and filtering.
pub mod pretrain;

pub use corpus::{
    AnnotationStripTarget, CorpusSplit, CorpusSplitOptions, CorpusTransformConfig,
    extract_text_from_document, load_conllu_corpus, load_conllu_corpus_str,
    split_document_sentences, split_items, strip_annotations, transform_document,
};
pub use pretrain::{
    PretrainBuildConfig, PretrainBuildReport, build_pretrain_from_reader, build_pretrain_from_text,
    convert_pretrain_checkpoint,
};
