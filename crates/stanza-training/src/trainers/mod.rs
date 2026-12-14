//! Task-specific model trainers built atop the common Burn-to-Candle training engine.
//!
//! Organizes shared optimizer/scheduler/device/LoRA helpers (`common`), character language model
//! training (`charlm`), the five core UD task trainers (`tokenize`, `mwt`, `pos`, `lemma`,
//! `depparse`), the four applied task trainers (`ner`, `sentiment`, `langid`, `morphseg`), and
//! the two structure/document task trainers (`constituency`, `coref`).

// DD:DQ-216 — Establishes the trainers module under layer-8 stanza-resf-training.
// DD:DQ-217 — Exposes shared optimizer, scheduler, device, and engine assembly helpers.
// DD:DQ-219 — Exposes forward/backward CharLm trainer, dataset, and vocab builder.
// DD:DQ-220 — Exposes neural tokenizer/sentence-splitter trainer, dataset, and batcher.
// DD:DQ-221 — Exposes hybrid dictionary + Seq2Seq/CharacterClassifier MWT expander trainer.
// DD:DQ-222 — Exposes multi-representation POS/morphological feature tagger trainer.
// DD:DQ-223 — Exposes ensemble lemmatizer, contextual lemma classifier trainer, and bundle merger.
// DD:DQ-224 — Exposes DeepBiaffine + Chu-Liu/Edmonds dependency parser trainer.
// DD:DQ-228 — Extends trainers module with stage-3 applied model trainers without new external crates.
// DD:DQ-229 — Exposes multi-representation CRF named entity recognition trainer.
// DD:DQ-230 — Exposes dual-path (CNN and TreeEmbedding Constituency) sentiment classifier trainer.
// DD:DQ-231 — Exposes character-level BiLSTM language identification trainer.
// DD:DQ-232 — Exposes character-level BMES morphological segmentation trainer.
// DD:DQ-233 — Exposes transition-based constituency parser trainer and DQ-169 ensemble bundler.
// DD:DQ-234 — Exposes document-level neural coreference resolution trainer.

/// Forward and backward character language model (`CharLm`) trainer.
pub mod charlm;
/// Shared optimizer, LR scheduler, compute-device, vocab, LoRA, and engine assembly helpers.
pub mod common;
/// Transition-based constituency parser (`ConstituencyModel`) trainer and ensemble builder.
pub mod constituency;
/// Document-level neural coreference resolution (`CorefModel`) trainer.
pub mod coref;
/// DeepBiaffine + Chu-Liu/Edmonds dependency parser (`DepparseModel`) trainer.
pub mod depparse;
/// Character-level BiLSTM language identification (`LangIdModel`) trainer.
pub mod langid;
/// Ensemble lemmatizer (`LemmaModel`) and contextual lemma classifier (`LemmaClassifierModel`) trainers.
pub mod lemma;
/// Character-level BMES morphological segmentation (`MorphSegModel`) trainer.
pub mod morphseg;
/// Multi-word token (`MwtModel`) expander trainer.
pub mod mwt;
/// Multi-representation CRF named entity recognition (`NerModel`) trainer.
pub mod ner;
/// Multi-representation POS and morphological feature tagger (`PosModel`) trainer.
pub mod pos;
/// Sentence sentiment and text classification (`SentimentModel`, CNN & Constituency) trainer.
pub mod sentiment;
/// Neural tokenizer and sentence splitter (`TokenizerModel`) trainer.
pub mod tokenize;

pub use charlm::{
    CharLmBatch, CharLmBatcher, CharLmDataset, CharLmSequenceSample, CharLmTrainer,
    CharLmTrainerConfig, CharLmTrainingReport, build_charlm_vocab,
};
pub use common::{
    DEFAULT_PRETRAIN_CUTOFF_THRESHOLD, DEFAULT_WORD_CUTOFF, FrozenEvalEmbedder, LrScheduleConfig,
    OptimizerConfig, ParamGroupRule, PlateauMode, XPOS_AUTO_COMPOSITE_THRESHOLD,
    XPOS_COMPOSITE_SEPARATORS, XposVocabMode, build_char_vocab_from_words, build_frequency_vocab,
    build_lora_contextual_embedder, build_lr_scheduler, build_optimizer, build_training_engine,
    build_word_vocab_with_unk_drop, choose_simplest_xpos_vocab, export_lora_checkpoint,
    harmonic_mean, resolve_compute_device, resolve_word_cutoff, wrap_frozen_contextual_embedder,
};
pub use constituency::{
    ConstituencyBatch, ConstituencyBatcher, ConstituencyDataset, ConstituencyEnsembleConfig,
    ConstituencyEnsembleReport, ConstituencyExample, ConstituencyTrainer,
    ConstituencyTrainerConfig, ConstituencyTrainingReport, DEFAULT_RARE_WORD_PROB,
    DEFAULT_RARE_WORD_THRESHOLD, build_constituency_ensemble,
    build_constituency_ensemble_from_models, build_constituency_vocabs,
};
pub use coref::{
    CorefBatch, CorefBatcher, CorefDataset, CorefDevMetric, CorefDocumentSample, CorefHeadStrategy,
    CorefTrainer, CorefTrainerConfig, CorefTrainingReport,
};
pub use depparse::{
    DepparseBatch, DepparseBatcher, DepparseDataset, DepparseSentenceSample, DepparseTrainer,
    DepparseTrainerConfig, DepparseTrainingReport, build_depparse_vocab,
};
pub use langid::{
    LangIdBatch, LangIdBatcher, LangIdDataset, LangIdDevMetric, LangIdExample, LangIdTrainer,
    LangIdTrainerConfig, LangIdTrainingReport, LangIdVocabs, build_langid_vocabs,
};
pub use lemma::{
    LemmaBatch, LemmaBatcher, LemmaClassifierBatch, LemmaClassifierBatcher, LemmaClassifierDataset,
    LemmaClassifierExample, LemmaClassifierTrainer, LemmaClassifierTrainerConfig,
    LemmaClassifierTrainingReport, LemmaDataset, LemmaExample, LemmaTrainer, LemmaTrainerConfig,
    LemmaTrainingReport, attach_contextual_classifiers, build_lemma_pos_dict, build_lemma_vocabs,
    check_has_informative_lemmas, extract_lemma_examples,
};
pub use morphseg::{
    MorphSegBatch, MorphSegBatcher, MorphSegDataset, MorphSegDevMetric, MorphSegExample,
    MorphSegTrainer, MorphSegTrainerConfig, MorphSegTrainingReport, build_morphseg_vocab,
};
pub use mwt::{
    MwtBatch, MwtBatcher, MwtDataset, MwtExample, MwtTrainer, MwtTrainerConfig, MwtTrainingReport,
    build_mwt_expansion_dict, build_mwt_vocab, extract_mwt_examples, mwts_composed_of_words,
};
pub use ner::{
    NerBatch, NerBatcher, NerDataset, NerSentenceSample, NerTagScheme, NerTrainer,
    NerTrainerConfig, NerTrainingReport, build_ner_vocab, normalize_ner_tag_column,
    summarize_ner_tag_counts,
};
pub use pos::{
    PosBatch, PosBatcher, PosDataset, PosSentenceSample, PosTrainer, PosTrainerConfig,
    PosTrainingReport, build_pos_vocab, select_pos_primary_metric,
};
pub use sentiment::{
    ConstituencySentimentBatch, ConstituencySentimentBatcher, ConstituencySentimentDataset,
    ConstituencySentimentExample, SentimentBatch, SentimentBatcher, SentimentDataset,
    SentimentDevMetric, SentimentExample, SentimentLossKind, SentimentTrainer,
    SentimentTrainerConfig, SentimentTrainingReport,
};
pub use tokenize::{
    TokenizerBatch, TokenizerBatcher, TokenizerDataset, TokenizerSample, TokenizerTrainer,
    TokenizerTrainerConfig, TokenizerTrainingReport, build_tokenizer_lexicon,
    build_tokenizer_vocab,
};
