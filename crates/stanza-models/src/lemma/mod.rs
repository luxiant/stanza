//! Ensemble dictionary + edit classifier + character Seq2Seq lemmatizer.

pub mod contextual;
pub mod edit;
pub mod gzip_std;
pub mod model;
pub mod processor;

pub use contextual::{LemmaClassifierConfig, LemmaClassifierKind, LemmaClassifierModel};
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

    use stanza_resf_doc::{Document, Sentence, Token, Word, WordId};
    use stanza_resf_infra::constants::ProcessorName;
    use stanza_resf_nn::{
        Checkpoint, CheckpointFormat, CheckpointMetadata, CheckpointValue, ComputeDevice,
        DeterministicRng,
    };
    use stanza_resf_pipeline::{ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement};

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
        assert_send_sync::<LemmaClassifierConfig>();
        assert_send_sync::<LemmaClassifierKind>();
        assert_send_sync::<LemmaClassifierModel>();
        assert_send_sync::<LemmaConfig>();
        assert_send_sync::<LemmaModel>();
        assert_send_sync::<LemmaProcessor>();
        assert_send_sync::<LemmaProcessorFactory>();
    }

    #[test]
    fn lemma_contextual_lstm_attn_transformer_and_processor_precedence() {
        use stanza_resf_doc::vocab::{VOCAB_PREFIX, Vocab};
        use stanza_resf_nn::{
            DType, LayerMix, LayerMixMode, ParamStore, Pretrain, Tensor, TransformerConfig,
            TransformerEmbedder, TransformerEncoder, VocabSubwordTokenizer,
        };
        use std::collections::BTreeSet;
        use std::sync::Arc;

        let dev = ComputeDevice::cpu();
        let pt_vocab = Vocab::from_units(["he", "'s", "happy", "eaten"], "en", false);
        let pt_mat = Tensor::ones([pt_vocab.len(), 6], DType::F32, &dev).unwrap();
        let pretrain = Arc::new(Pretrain::from_parts(pt_vocab, pt_mat).unwrap());

        let mut label_dec = BTreeMap::new();
        label_dec.insert("be".to_string(), 0usize);
        label_dec.insert("have".to_string(), 1usize);
        let mut target_words = BTreeSet::new();
        target_words.insert("'s".to_string());
        let mut target_upos = BTreeSet::new();
        target_upos.insert("AUX".to_string());

        let mut known_words: Vec<String> = VOCAB_PREFIX.iter().map(|s| (*s).to_string()).collect();
        known_words.extend(
            ["he", "'s", "happy", "eaten"]
                .into_iter()
                .map(str::to_string),
        );

        let mut upos_to_id = BTreeMap::new();
        for (i, u) in VOCAB_PREFIX.iter().enumerate() {
            upos_to_id.insert((*u).to_string(), i);
        }
        upos_to_id.insert("PRON".to_string(), 4);
        upos_to_id.insert("AUX".to_string(), 5);
        upos_to_id.insert("ADJ".to_string(), 6);
        upos_to_id.insert("VERB".to_string(), 7);

        // 1. LSTM contextual classifier (num_heads == 0) + forward_loss + backward.
        let mut lstm_cfg = LemmaClassifierConfig::lstm(8);
        lstm_cfg.upos_emb_dim = 4;
        lstm_cfg.upos_dropout = 0.2;
        lstm_cfg.mlp_hidden_dim = 8;
        let mut rng = DeterministicRng::from_u64(31);
        let lstm_clf = LemmaClassifierModel::new_lstm(
            lstm_cfg,
            label_dec.clone(),
            target_words.clone(),
            target_upos.clone(),
            known_words.clone(),
            Some(upos_to_id.clone()),
            Arc::clone(&pretrain),
            None,
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        // Verify upstream `len(known_words) + 1` delta embedding row count.
        assert_eq!(
            lstm_clf
                .param_store()
                .get("delta_embedding.weight")
                .unwrap()
                .unwrap()
                .shape()
                .dims(),
            &[known_words.len() + 1, 6]
        );

        let sents = vec![
            vec!["He".to_string(), "'s".to_string(), "happy".to_string()],
            vec!["He".to_string(), "'s".to_string(), "eaten".to_string()],
        ];
        let tags = vec![
            vec!["PRON".to_string(), "AUX".to_string(), "ADJ".to_string()],
            vec!["PRON".to_string(), "AUX".to_string(), "VERB".to_string()],
        ];
        let loss = lstm_clf
            .forward_loss(&[1, 1], &sents, &tags, &[0, 1], &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());

        // 2. Causal Self-Attention contextual classifier (num_heads == 2).
        let mut attn_cfg = LemmaClassifierConfig::lstm(8);
        attn_cfg.num_heads = 2;
        attn_cfg.upos_emb_dim = 3; // forces rounding up input_size=9 -> 10
        attn_cfg.mlp_hidden_dim = 8;
        let attn_clf = LemmaClassifierModel::new_lstm(
            attn_cfg,
            label_dec.clone(),
            target_words.clone(),
            target_upos.clone(),
            known_words.clone(),
            Some(upos_to_id.clone()),
            Arc::clone(&pretrain),
            None,
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let attn_loss = attn_clf
            .forward_loss(&[1, 1], &sents, &tags, &[0, 1], &mut rng)
            .unwrap();
        assert!(attn_loss.to_scalar_f32().unwrap().is_finite());
        assert!(!attn_loss.backward().unwrap().has_non_finite().unwrap());

        // 3. Transformer contextual classifier + LemmaModel bundle round-trip + LemmaProcessor override.
        let t_store = ParamStore::new(dev.clone(), DType::F32);
        let t_cfg = TransformerConfig::new(16, 8, 2, 2, 16, 32)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        let t_enc = TransformerEncoder::new(&t_store.scope(""), t_cfg, &mut rng).unwrap();
        let t_tok = Arc::new(
            VocabSubwordTokenizer::from_tokens(
                [
                    "[PAD]", "[CLS]", "[SEP]", "[UNK]", "He", "'s", "happy", "eaten",
                ],
                0,
                3,
            )
            .unwrap(),
        );
        let t_mix = LayerMix::new(&t_store.scope("mix"), LayerMixMode::MeanLastK(2)).unwrap();
        let embedder: Arc<dyn stanza_resf_nn::ContextualEmbedder> =
            Arc::new(TransformerEmbedder::new("tiny-bert", t_enc, t_tok, t_mix));

        let mut tf_cfg = LemmaClassifierConfig::transformer("tiny-bert");
        tf_cfg.mlp_hidden_dim = 8;
        let tf_clf = LemmaClassifierModel::new_transformer(
            tf_cfg,
            label_dec,
            target_words,
            target_upos,
            Arc::clone(&embedder),
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let tf_loss = tf_clf
            .forward_loss(&[1, 1], &sents, &tags, &[0, 1], &mut rng)
            .unwrap();
        assert!(tf_loss.to_scalar_f32().unwrap().is_finite());
        assert!(!tf_loss.backward().unwrap().has_non_finite().unwrap());

        // Embed LSTM classifier inside LemmaModel and round-trip through safetensors bundle.
        let char_vocab = Seq2SeqVocab::from_units(["a", "b", "e", "h", "p", "s", "v", "'"], "en");
        let pos_vocab = Seq2SeqVocab::from_units(["PRON", "AUX", "ADJ", "VERB"], "en");
        let mut lemma_cfg = LemmaConfig::new("en", char_vocab.len(), pos_vocab.len());
        lemma_cfg.emb_dim = 8;
        lemma_cfg.pos_dim = 8;
        lemma_cfg.hidden_dim = 12;
        lemma_cfg.dropout = 0.0;
        lemma_cfg.emb_dropout = 0.0;
        lemma_cfg.pos_dropout = 0.0;
        let mut dict = BTreeMap::new();
        let mut star = BTreeMap::new();
        star.insert("'s".to_string(), "dict_fallback".to_string());
        dict.insert(POS_INDEPENDENT_KEY.to_string(), star);

        let expected_ctx = lstm_clf.predict(&[1], &sents[0..1], &tags[0..1]).unwrap();
        let lemma_model = LemmaModel::new(
            lemma_cfg,
            char_vocab,
            pos_vocab,
            dict,
            dev.clone(),
            &mut rng,
        )
        .unwrap()
        .with_contextual_lemmatizers(vec![Arc::new(lstm_clf)]);
        let dir = temp_dir("contextual_bundle");
        lemma_model.save_bundle(&dir).unwrap();
        let reloaded = LemmaModel::load_with_aux(
            &dir,
            dev,
            &stanza_resf_nn::CheckpointLoadOptions::new(),
            Some(pretrain),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(reloaded.contextual_lemmatizers().len(), 1);
        assert!(reloaded.is_contextual_target("'s", "AUX"));
        assert!(!reloaded.is_contextual_target("'s", "PART"));

        let proc = LemmaProcessor::new(Arc::new(reloaded));
        let mut w1 = Word::new(WordId::Single(1), "He");
        w1.set_upos(Some("PRON".to_string()));
        let mut w2 = Word::new(WordId::Single(2), "'s");
        w2.set_upos(Some("AUX".to_string()));
        let mut w3 = Word::new(WordId::Single(3), "happy");
        w3.set_upos(Some("ADJ".to_string()));
        let sent = Sentence::new(vec![
            Token::from_word(w1).unwrap(),
            Token::from_word(w2).unwrap(),
            Token::from_word(w3).unwrap(),
        ]);
        let mut doc = Document::with_text(vec![sent], "He 's happy");
        stanza_resf_pipeline::Processor::process(&proc, &mut doc).unwrap();
        let words: Vec<&Word> = doc.sentences()[0].words().collect();
        assert_eq!(words[1].lemma(), Some(expected_ctx[0].as_str()));
        let _ = std::fs::remove_dir_all(&dir);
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
