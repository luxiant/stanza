//! Ensemble dictionary + edit classifier + character Seq2Seq lemmatizer (`DQ-141`).

pub mod edit;
pub mod gzip_std;
pub mod model;
pub mod processor;

pub use edit::EditOperation;
pub use gzip_std::{DEFAULT_MAX_GZIP_OUTPUT_BYTES, crc32, gunzip_with_limit, is_gzip_bytes};
pub use model::{
    DEFAULT_LEMMA_BATCH_SIZE, DEFAULT_LEMMA_MAX_DEC_LEN, DEFAULT_STORE_RESULTS_SIZE, LemmaConfig,
    LemmaModel, POS_INDEPENDENT_KEY,
};
pub use processor::{LemmaProcessor, LemmaProcessorFactory};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_doc::{Document, Sentence, Token, Word, WordId};
    use stanza_infra::constants::ProcessorName;
    use stanza_nn::{
        Checkpoint, CheckpointFormat, CheckpointMetadata, CheckpointValue, ComputeDevice,
        DeterministicRng,
    };
    use stanza_pipeline::{ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement};

    use crate::common::{SEQ2SEQ_EOS_ID, SEQ2SEQ_SOS_ID, Seq2SeqVocab};
    use crate::lemma::gzip_std::gzip_stored_for_test;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_lemma_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn lemma_types_are_send_and_sync() {
        assert_send_sync::<EditOperation>();
        assert_send_sync::<LemmaConfig>();
        assert_send_sync::<LemmaModel>();
        assert_send_sync::<LemmaProcessor>();
        assert_send_sync::<LemmaProcessorFactory>();
    }

    #[test]
    fn lemma_pos_prepend_edit_copy_loss_and_bundle_parity() {
        let char_vocab =
            Seq2SeqVocab::from_units(["a", "c", "e", "g", "i", "n", "r", "s", "t", "u"], "en");
        let pos_vocab = Seq2SeqVocab::from_units(["NOUN", "VERB", "ADJ"], "en");

        let mut word_dict = BTreeMap::new();
        word_dict.insert("cats".to_string(), "cat".to_string());
        word_dict.insert("saw".to_string(), "saw".to_string());
        let mut comp_dict = BTreeMap::new();
        comp_dict.insert(("saw".to_string(), "VERB".to_string()), "see".to_string());
        let pos_dict = LemmaModel::pos_dict_from_legacy(&word_dict, &comp_dict);

        let mut cfg = LemmaConfig::new("en", char_vocab.len(), pos_vocab.len());
        cfg.emb_dim = 8;
        cfg.pos_dim = 8;
        cfg.hidden_dim = 12;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.emb_dropout = 0.0;
        cfg.pos_dropout = 0.0;
        cfg.use_pos = true;
        cfg.edit = true;
        cfg.copy = true;
        cfg.beam_size = 2;
        cfg.max_dec_len = 12;

        let mut rng = DeterministicRng::from_u64(19);
        let model = LemmaModel::new(
            cfg,
            char_vocab.clone(),
            pos_vocab.clone(),
            pos_dict,
            ComputeDevice::cpu(),
            &mut rng,
        )
        .unwrap();

        // Dictionary lookup: composite overrides pos-independent fallback.
        assert_eq!(model.lookup_dict("saw", "VERB"), Some("see"));
        assert_eq!(model.lookup_dict("saw", "NOUN"), Some("saw"));
        assert_eq!(model.lookup_dict("cats", "NOUN"), Some("cat"));
        assert_eq!(model.lookup_dict("ãntennae", "NOUN"), None);

        // Inference with DeltaVocab OOV character ("ã") and copy gate enabled.
        let preds = model
            .predict_lemmas(&[("saw", "VERB"), ("cats", "NOUN"), ("ãntennae", "NOUN")])
            .unwrap();
        assert_eq!(preds[0], "see");
        assert_eq!(preds[1], "cat");
        assert!(!preds[2].is_empty());

        // MixLoss training forward + backward yields finite gradients (including pos_embedding, edit_clf, copy_gate).
        let src = vec![vec![
            SEQ2SEQ_SOS_ID,
            char_vocab.unit2id("c"),
            char_vocab.unit2id("a"),
            char_vocab.unit2id("t"),
            char_vocab.unit2id("s"),
            SEQ2SEQ_EOS_ID,
        ]];
        let ti = vec![vec![
            SEQ2SEQ_SOS_ID,
            char_vocab.unit2id("c"),
            char_vocab.unit2id("a"),
            char_vocab.unit2id("t"),
        ]];
        let to = vec![vec![
            char_vocab.unit2id("c"),
            char_vocab.unit2id("a"),
            char_vocab.unit2id("t"),
            SEQ2SEQ_EOS_ID,
        ]];
        let pos_ids = vec![pos_vocab.unit2id("NOUN")];
        let edits = vec![EditOperation::None.as_id() as i64];

        let loss = model
            .forward_loss(&src, &ti, &to, Some(&pos_ids), Some(&edits), &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.is_empty());
        assert!(!grads.has_non_finite().unwrap());

        // Bundle round-trip preserves exact predictions.
        let dir = temp_dir("bundle");
        model.save_bundle(&dir).unwrap();
        let reloaded = LemmaModel::load(&dir, ComputeDevice::cpu()).unwrap();
        assert_eq!(
            reloaded
                .predict_lemmas(&[("saw", "VERB"), ("running", "VERB")])
                .unwrap(),
            model
                .predict_lemmas(&[("saw", "VERB"), ("running", "VERB")])
                .unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lemma_v3_gzip_dict_loading_v2_rejection_and_contextual_rejection() {
        let char_vocab = Seq2SeqVocab::from_units(["a", "b"], "en");
        let pos_vocab = Seq2SeqVocab::from_units(["NOUN", "VERB"], "en");
        let mut cfg = LemmaConfig::new("en", char_vocab.len(), pos_vocab.len());
        cfg.dict_only = true;

        let mut vocab_map = BTreeMap::new();
        vocab_map.insert("char".to_string(), char_vocab.to_checkpoint_value());
        vocab_map.insert("pos".to_string(), pos_vocab.to_checkpoint_value());

        // v3 gzip+JSON dict loads cleanly without external decompression crates.
        let json_payload = br#"{"*":{"dogs":"dog"},"VERB":{"went":"go"}}"#;
        let gz_bytes = gzip_stored_for_test(json_payload);
        let mut meta = CheckpointMetadata::new().with_model_kind("lemma");
        meta.config = cfg.to_checkpoint_map();
        meta.extras
            .insert("vocab".to_string(), CheckpointValue::Map(vocab_map.clone()));
        meta.extras
            .insert("dicts".to_string(), CheckpointValue::Bytes(gz_bytes));
        meta.extras
            .insert("dicts_version".to_string(), CheckpointValue::Int(3));
        meta.extras
            .insert("contextual".to_string(), CheckpointValue::List(Vec::new()));
        let ckpt_v3 = Checkpoint::new(CheckpointFormat::PytorchZip).with_metadata(meta);
        let loaded = LemmaModel::from_checkpoint(&ckpt_v3, ComputeDevice::cpu()).unwrap();
        assert_eq!(loaded.lookup_dict("dogs", "NOUN"), Some("dog"));
        assert_eq!(loaded.lookup_dict("went", "VERB"), Some("go"));

        // v2 pickle dict must be rejected with E403.
        let mut meta_v2 = CheckpointMetadata::new().with_model_kind("lemma");
        meta_v2.config = cfg.to_checkpoint_map();
        meta_v2
            .extras
            .insert("vocab".to_string(), CheckpointValue::Map(vocab_map.clone()));
        meta_v2
            .extras
            .insert("dicts".to_string(), CheckpointValue::Bytes(vec![1, 2, 3]));
        meta_v2
            .extras
            .insert("dicts_version".to_string(), CheckpointValue::Int(2));
        let ckpt_v2 = Checkpoint::new(CheckpointFormat::PytorchZip).with_metadata(meta_v2);
        assert_eq!(
            LemmaModel::from_checkpoint(&ckpt_v2, ComputeDevice::cpu())
                .unwrap_err()
                .code(),
            "E403"
        );

        // Non-empty contextual LemmaClassifier list must fail explicitly with E406.
        let mut meta_ctx = CheckpointMetadata::new().with_model_kind("lemma");
        meta_ctx.config = cfg.to_checkpoint_map();
        meta_ctx
            .extras
            .insert("vocab".to_string(), CheckpointValue::Map(vocab_map));
        meta_ctx.extras.insert(
            "contextual".to_string(),
            CheckpointValue::List(vec![CheckpointValue::Map(BTreeMap::new())]),
        );
        let ckpt_ctx = Checkpoint::new(CheckpointFormat::PytorchZip).with_metadata(meta_ctx);
        assert_eq!(
            LemmaModel::from_checkpoint(&ckpt_ctx, ComputeDevice::cpu())
                .unwrap_err()
                .code(),
            "E406"
        );
    }

    #[test]
    fn lemma_processor_conditional_requires_lru_cache_and_empty_words_preservation() {
        let factory = LemmaProcessorFactory;
        assert_eq!(
            factory.requires(&ProcessorConfig::new("lemma")).unwrap(),
            vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
            ]
        );
        assert_eq!(
            factory
                .requires(&ProcessorConfig::new("lemma").with_option("use_pos", false))
                .unwrap(),
            vec![Requirement::from(ProcessorName::Tokenize)]
        );
        assert!(
            factory
                .requires(&ProcessorConfig::new("lemma").with_option("pretagged", true))
                .unwrap()
                .is_empty()
        );

        let char_vocab = Seq2SeqVocab::from_units(["a", "c", "t", "s"], "en");
        let pos_vocab = Seq2SeqVocab::from_units(["NOUN"], "en");
        let mut pos_dict = BTreeMap::new();
        let mut star = BTreeMap::new();
        star.insert("cats".to_string(), "cat".to_string());
        pos_dict.insert(POS_INDEPENDENT_KEY.to_string(), star);

        let mut cfg = LemmaConfig::new("en", char_vocab.len(), pos_vocab.len());
        cfg.dict_only = true;
        let mut rng = DeterministicRng::from_u64(5);
        let model = LemmaModel::new(
            cfg,
            char_vocab,
            pos_vocab,
            pos_dict,
            ComputeDevice::cpu(),
            &mut rng,
        )
        .unwrap();
        let dir = temp_dir("proc");
        model.save_bundle(&dir).unwrap();

        let pcfg = ProcessorConfig::new("lemma").with_model_path(&dir);
        let ctx = ProcessorContext::new("en");
        let proc_box = factory.build(&pcfg, &ctx).unwrap();

        let mut w1 = Word::new(WordId::Single(1), "cats");
        w1.set_upos(Some("NOUN".to_string()));
        let mut w2 = Word::new(WordId::Single(2), "dogs");
        w2.set_upos(Some("NOUN".to_string()));
        let t1 = Token::from_word(w1).unwrap();
        let t2 = Token::from_word(w2).unwrap();
        let empty = Word::new(WordId::empty(1, 1).unwrap(), "ghost");
        let sent = Sentence::with_empty_words(vec![t1, t2], vec![empty]).unwrap();
        let mut doc = Document::with_text(vec![sent], "cats dogs");

        proc_box.process(&mut doc).unwrap();
        let words: Vec<&Word> = doc.sentences()[0].words().collect();
        assert_eq!(words[0].lemma(), Some("cat"));
        assert_eq!(words[1].lemma(), Some("dogs"));
        assert_eq!(doc.sentences()[0].empty_words()[0].lemma(), None);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
