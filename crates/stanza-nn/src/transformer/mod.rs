//! Contextual Transformer encoder (`TransformerEncoder`), object-safe [`ContextualEmbedder`]
//! abstraction, subword-to-word pooling, sliding windows, multi-layer mixing, and PEFT/LoRA.

// DD:DQ-128 — Exposes ContextualEmbedder, SubwordBatch, SubwordPoolingStrategy, SlidingWindowConfig, and LayerMix.
// DD:DQ-129 — Exposes pure-adapter TransformerEncoder, SubwordTokenizer, VocabSubwordTokenizer, and TransformerEmbedder.
// DD:DQ-130 — Exposes PEFT/LoRA LoraConfig, LoraBiasMode, LoraLinear, and LoraAdapter.

pub mod encoder;
pub mod lora;
pub mod pooling;

pub use encoder::{
    MultiHeadSelfAttention, SubwordTokenizer, TokenizedSentence, TransformerConfig,
    TransformerEmbedder, TransformerEmbeddings, TransformerEncoder, TransformerEncoderLayer,
    VocabSubwordTokenizer,
};
pub use lora::{
    DEFAULT_LORA_ALPHA, DEFAULT_LORA_DROPOUT, DEFAULT_LORA_RANK, DEFAULT_LORA_TARGET_MODULES,
    LoraAdapter, LoraBiasMode, LoraConfig, LoraLinear, normalize_lora_key,
};
pub use pooling::{
    ContextualEmbedder, DEFAULT_SLIDING_WINDOW_MAX_LENGTH, DEFAULT_SLIDING_WINDOW_OVERLAP,
    LayerMix, LayerMixMode, SlidingWindowConfig, SubwordBatch, SubwordPoolingStrategy,
    merge_window_embeddings, pool_subwords_to_words, split_into_windows,
};
