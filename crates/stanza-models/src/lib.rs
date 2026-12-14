//! Layer-6 task-specific neural NLP models and pipeline processors for `stanza-resf`.
//!
//! `stanza-resf-models` depends unidirectionally on layers 1 through 5 (`stanza-resf-infra`,
//! `stanza-resf-doc`, `stanza-resf-resources`, `stanza-resf-pipeline`, `stanza-resf-nn`) and exposes `Send + Sync`
//! inference and training models paired with layer-4 [`stanza_resf_pipeline::Processor`] and
//! [`stanza_resf_pipeline::ProcessorFactory`] implementations across all 11 standard tasks. Most
//! users should depend on the top-level `stanza-resf` facade crate rather than this component
//! directly.
//!
//! # Feature Flags
//!
//! | Feature | Default | Enabled Capabilities | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | All 11 neural task models and processors on CPU | Pure-Rust layer 1–5 dependencies |
//! | `cuda` | No | NVIDIA CUDA backend forwarding | Enables `stanza-resf-nn/cuda` |
//! | `metal` | No | Apple Silicon Metal backend forwarding | Enables `stanza-resf-nn/metal` |
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`bridge`], [`common`], [`subword`] | Layer-4/5 context bridges, shared vocab/bundle helpers, pure-Rust [`HfSubwordTokenizer`] |
//! | [`tokenize`], [`mwt`], [`pos`], [`lemma`], [`depparse`] | Core Universal Dependencies models and processors |
//! | [`ner`], [`sentiment`], [`langid`], [`morphseg`] | Applied sequence, classification, language ID, and morphological segmentation models |
//! | [`constituency`], [`coref`] | Transition-based constituency parser ([`TreeEmbedding`]) and neural coreference resolver |
//! | [`registry`] | Standard 11-processor registration ([`default_registry`], [`register_models`]) |
//!
//! # Quick Start
//!
//! ```rust
//! use stanza_resf_models::default_registry;
//!
//! # fn main() -> stanza_resf_infra::Result<()> {
//! let registry = default_registry();
//! assert!(registry.contains("tokenize", None));
//! assert!(registry.contains("depparse", None));
//! assert!(registry.contains("coref", None));
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]

// DD:DQ-134 — Establishes layer-6 crates/stanza-models with unidirectional dependencies on layers 1 through 5.
// DD:DQ-136 — Keeps zero new workspace dependencies, isolates external types, and guarantees Send + Sync public contracts.
// DD:DQ-144 — Exposes layer-6 registry bundle and pipeline option builders.
// DD:DQ-148 — Expands crates/stanza-models non-destructively to 13 modules with zero new workspace crates.
// DD:DQ-156 — Exposes register_applied_models alongside register_ud_models.
// DD:DQ-160 — Completes 15-module layer-6 crates/stanza-models with constituency and coref while keeping unidirectional boundaries and zero new crates.
// DD:DQ-166 — Exposes register_structure_models and 11-factory register_models covering ProcessorName::ALL.
// DD:DQ-267 — Declares CPU-default docs.rs target metadata without enabling GPU features.
// DD:DQ-268 — Formats layer-6 crate documentation with feature table, module table, facade note, and offline doctest.

pub mod bridge;
pub mod common;
pub mod constituency;
pub mod coref;
pub mod depparse;
pub mod langid;
pub mod lemma;
pub mod morphseg;
pub mod mwt;
pub mod ner;
pub mod pos;
pub mod registry;
pub mod sentiment;
pub mod subword;
pub mod tokenize;

pub use bridge::{
    backward_charlm_path, bert_model_dir_from_config, dependency_path, device_spec_to_request,
    forward_charlm_path, foundation_cache_from_context, get_or_load_contextual_embedder,
    load_lora_adapter_from_path, load_transformer_embedder, load_transformer_embedder_with_lora,
    optional_model_path, pretrain_path, primary_model_path, resolve_compute_device,
};
pub use common::{
    ConfigReader, DeltaVocab, SEQ2SEQ_EOS, SEQ2SEQ_EOS_ID, SEQ2SEQ_PAD_ID, SEQ2SEQ_SOS,
    SEQ2SEQ_SOS_ID, SEQ2SEQ_UNK_ID, SEQ2SEQ_VOCAB_PREFIX, Seq2SeqVocab, TOKEN_PAD_ID, TOKEN_UNK_ID,
    TOKEN_VOCAB_PREFIX, TokenVocab, WordVocabAdapter, chunk_by_max_tokens, extract_char_vocab,
    extract_composite_vocab, extract_multi_vocab, extract_vocab, extract_word_vocab_with_ignore,
    load_model_bundle, save_model_bundle, sort_by_length_desc, unsort_vec,
};
pub use constituency::{
    BinarizeDirection, BinarizeOptions, ConstituencyComposition, ConstituencyConfig,
    ConstituencyEnsemble, ConstituencyModel, ConstituencyProcessor, ConstituencyProcessorFactory,
    ConstituencyVocabs, DEFAULT_CONSTITUENCY_BATCH_SIZE, DEFAULT_UNARY_JOINER, DEFAULT_UNARY_LIMIT,
    DEFAULT_VIRTUAL_NODE_PREFIX, ParseResult, ParserState, ScoredTree, SentenceBoundary,
    StackHistory, StackItem, Transition, TransitionScheme, TreeEmbedding, TreeEmbeddingConfig,
    binarize, binarize_with_options, build_transition_sequence, collapse_unary, collect_open_nodes,
    debinarize, debinarize_with_options, too_many_unary_nodes, uncollapse_unary,
};
pub use coref::{
    CorefConfig, CorefDocInput, CorefDocMention, CorefForwardOutput, CorefGoldAnnotation,
    CorefModel, CorefProcessor, CorefProcessorFactory, DEFAULT_A_SCORING_BATCH_SIZE,
    DEFAULT_BCE_LOSS_WEIGHT, DEFAULT_BERT_WINDOW_SIZE, DEFAULT_DROPOUT_RATE,
    DEFAULT_EMBEDDING_SIZE, DEFAULT_HIDDEN_SIZE, DEFAULT_MAX_SPAN_LEN, DEFAULT_N_HIDDEN_LAYERS,
    DEFAULT_ROUGH_K, DEFAULT_SP_CONV_CHANNELS, DEFAULT_SP_EMBEDDING_SIZE, DEFAULT_SP_HIDDEN_SIZE,
    cluster_mentions, cluster_word_heads, extract_mention_text, select_representative_mention,
    sigmoid_focal_loss,
};
pub use depparse::{
    DepparseBatchScores, DepparseConfig, DepparseGoldArc, DepparseModel, DepparsePrediction,
    DepparseProcessor, DepparseProcessorFactory, DepparseWordInput, HeadConstraintViolation,
    deprel_constraint_group, find_head_constraint_violations, resolve_head_constraint_violations,
};
pub use langid::{
    DEFAULT_LANGID_BATCH_SIZE, DEFAULT_LANGID_MAX_SEQ_LENGTH, LANGID_PAD_TOKEN, LANGID_UNK_TOKEN,
    LangIdConfig, LangIdModel, LangIdProcessor, LangIdProcessorFactory, clean_text,
    normalize_langid_code,
};
pub use lemma::{
    EditOperation, LemmaClassifierConfig, LemmaClassifierKind, LemmaClassifierModel, LemmaConfig,
    LemmaModel, LemmaProcessor, LemmaProcessorFactory,
};
pub use morphseg::{
    DEFAULT_MORPHSEG_BATCH_SIZE, DEFAULT_MORPHSEG_DELIMITER, MORPHSEG_BMES_TAGS, MorphSegConfig,
    MorphSegModel, MorphSegProcessor, MorphSegProcessorFactory, build_default_bmes_vocab,
    decode_bmes_morphemes, encode_morphemes_to_bmes, is_punctuation_only,
};
pub use mwt::{MwtConfig, MwtModel, MwtProcessor, MwtProcessorFactory};
pub use ner::{
    DEFAULT_NER_BATCH_SIZE, DEFAULT_NER_MAX_BATCH_WORDS, NerConfig, NerModel, NerProcessor,
    NerProcessorFactory, basic_to_bio, bio2_to_bioes, fix_singleton_tags, is_basic_scheme,
    is_bio_scheme, merge_tags, remap_legacy_ner_state_dict, to_bio2,
};
pub use pos::{
    PosBatchLogits, PosConfig, PosGoldTags, PosModel, PosPrediction, PosProcessor,
    PosProcessorFactory, TagColumnLink, remap_legacy_state_dict,
};
pub use registry::{
    default_multilingual_options, default_pipeline_options, default_registry,
    register_applied_models, register_models, register_structure_models, register_ud_models,
};
pub use sentiment::{
    ClassifierModelType, ConvFilterSpec, DEFAULT_SENTIMENT_BATCH_SIZE, ExtraVectorsMode,
    SentimentConfig, SentimentModel, SentimentProcessor, SentimentProcessorFactory, WordVecType,
};
pub use subword::{HfSubwordTokenizer, load_hf_transformer_config};
pub use tokenize::{TokenizeProcessor, TokenizeProcessorFactory, TokenizerConfig, TokenizerModel};
