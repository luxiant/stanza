//! Task-specific model trainers built atop the common Burn-to-Candle training engine.
//!
//! Organizes shared optimizer/scheduler/device/LoRA helpers (`common`), character language model
//! training (`charlm`), and the five core UD task trainers (`tokenize`, `mwt`, `pos`, `lemma`,
//! `depparse`). Remaining task trainers (`ner`, `sentiment`, `langid`, `morphseg`, `constituency`,
//! `coref`) are added in `training-3`.

// DD:DQ-216 — Establishes the trainers module under layer-8 stanza-training.
// DD:DQ-217 — Exposes shared optimizer, scheduler, device, and engine assembly helpers.
// DD:DQ-219 — Exposes forward/backward CharLm trainer, dataset, and vocab builder.
// DD:DQ-220 — Exposes neural tokenizer/sentence-splitter trainer, dataset, and batcher.
// DD:DQ-221 — Exposes hybrid dictionary + Seq2Seq/CharacterClassifier MWT expander trainer.
// DD:DQ-222 — Exposes multi-representation POS/morphological feature tagger trainer.
// DD:DQ-223 — Exposes ensemble lemmatizer, contextual lemma classifier trainer, and bundle merger.
// DD:DQ-224 — Exposes DeepBiaffine + Chu-Liu/Edmonds dependency parser trainer.

/// Forward and backward character language model (`CharLm`) trainer.
pub mod charlm;
/// Shared optimizer, LR scheduler, compute-device, vocab, LoRA, and engine assembly helpers.
pub mod common;
/// DeepBiaffine + Chu-Liu/Edmonds dependency parser (`DepparseModel`) trainer.
pub mod depparse;
/// Ensemble lemmatizer (`LemmaModel`) and contextual lemma classifier (`LemmaClassifierModel`) trainers.
pub mod lemma;
/// Multi-word token (`MwtModel`) expander trainer.
pub mod mwt;
/// Multi-representation POS and morphological feature tagger (`PosModel`) trainer.
pub mod pos;
/// Neural tokenizer and sentence splitter (`TokenizerModel`) trainer.
pub mod tokenize;

pub use charlm::{
    CharLmBatch, CharLmBatcher, CharLmDataset, CharLmSequenceSample, CharLmTrainer,
    CharLmTrainerConfig, CharLmTrainingReport, build_charlm_vocab,
};
pub use common::{
    DEFAULT_PRETRAIN_CUTOFF_THRESHOLD, DEFAULT_WORD_CUTOFF, LrScheduleConfig, OptimizerConfig,
    ParamGroupRule, PlateauMode, XPOS_AUTO_COMPOSITE_THRESHOLD, XPOS_COMPOSITE_SEPARATORS,
    XposVocabMode, build_char_vocab_from_words, build_frequency_vocab,
    build_lora_contextual_embedder, build_lr_scheduler, build_optimizer, build_training_engine,
    build_word_vocab_with_unk_drop, choose_simplest_xpos_vocab, export_lora_checkpoint,
    harmonic_mean, resolve_compute_device, resolve_word_cutoff,
};
pub use depparse::{
    DepparseBatch, DepparseBatcher, DepparseDataset, DepparseSentenceSample, DepparseTrainer,
    DepparseTrainerConfig, DepparseTrainingReport, build_depparse_vocab,
};
pub use lemma::{
    LemmaBatch, LemmaBatcher, LemmaClassifierBatch, LemmaClassifierBatcher, LemmaClassifierDataset,
    LemmaClassifierExample, LemmaClassifierTrainer, LemmaClassifierTrainerConfig,
    LemmaClassifierTrainingReport, LemmaDataset, LemmaExample, LemmaTrainer, LemmaTrainerConfig,
    LemmaTrainingReport, attach_contextual_classifiers, build_lemma_pos_dict, build_lemma_vocabs,
    check_has_informative_lemmas, extract_lemma_examples,
};
pub use mwt::{
    MwtBatch, MwtBatcher, MwtDataset, MwtExample, MwtTrainer, MwtTrainerConfig, MwtTrainingReport,
    build_mwt_expansion_dict, build_mwt_vocab, extract_mwt_examples, mwts_composed_of_words,
};
pub use pos::{
    PosBatch, PosBatcher, PosDataset, PosSentenceSample, PosTrainer, PosTrainerConfig,
    PosTrainingReport, build_pos_vocab, select_pos_primary_metric,
};
pub use tokenize::{
    TokenizerBatch, TokenizerBatcher, TokenizerDataset, TokenizerSample, TokenizerTrainer,
    TokenizerTrainerConfig, TokenizerTrainingReport, build_tokenizer_lexicon,
    build_tokenizer_vocab,
};
