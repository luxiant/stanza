//! Named entity recognition module (`NerModel`, `NerProcessor`, `NerProcessorFactory`).

pub mod model;
pub mod processor;
pub mod tags;

pub use model::{DEFAULT_NER_BATCH_SIZE, DEFAULT_NER_MAX_BATCH_WORDS, NerConfig, NerModel};
pub use processor::{NerProcessor, NerProcessorFactory};
pub use tags::{
    basic_to_bio, bio2_to_bioes, fix_singleton_tags, is_basic_scheme, is_bio_scheme, merge_tags,
    remap_legacy_ner_state_dict, to_bio2,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::vocab::{CharVocab, CompositeVocab, MultiVocab, Vocab, VocabEntry};
    use stanza_resf_doc::{Document, Sentence, Token, Word, WordId};
    use stanza_resf_nn::{
        Adam, CheckpointLoadOptions, ComputeDevice, DType, DeterministicRng, ExecutionMode,
        Optimizer, ParityReport, Pretrain, Tensor, Tolerance, compare_tensor,
    };
    use stanza_resf_pipeline::{ProcessorConfig, ProcessorContext, ProcessorFactory};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_ner_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn ner_types_are_send_and_sync() {
        assert_send_sync::<NerConfig>();
        assert_send_sync::<NerModel>();
        assert_send_sync::<NerProcessor>();
        assert_send_sync::<NerProcessorFactory>();
    }

    #[test]
    fn bio_bioes_fix_singleton_and_merge_tags_rules() {
        assert!(is_bio_scheme(&["O", "B-PER", "I-PER"]));
        assert!(!is_basic_scheme(&["O", "B-PER", "I-PER"]));
        assert!(is_basic_scheme(&["O", "PER", "PER"]));

        let bio = basic_to_bio(&["PER".into(), "PER".into(), "O".into(), "ORG".into()]);
        assert_eq!(bio, vec!["B-PER", "I-PER", "O", "B-ORG"]);
        let bioes = bio2_to_bioes(&bio).unwrap();
        assert_eq!(bioes, vec!["B-PER", "E-PER", "O", "S-ORG"]);

        let repaired = fix_singleton_tags(&["I-PER".into(), "O".into(), "B-LOC".into()]);
        assert_eq!(repaired, vec!["S-PER", "O", "S-LOC"]);

        // Earlier model wins: overlapping span from model 2 is rejected atomically while non-overlapping span is merged.
        let m1 = vec!["B-PER".into(), "E-PER".into(), "O".into(), "O".into()];
        let m2 = vec!["O".into(), "B-ORG".into(), "E-ORG".into(), "S-LOC".into()];
        let merged = merge_tags(&[m1, m2]).unwrap();
        assert_eq!(merged, vec!["B-PER", "E-PER", "O", "S-LOC"]);
    }

    fn build_tiny_ner_model(seed: u64, tags: &[&str]) -> (NerModel, Arc<Pretrain>) {
        let dev = ComputeDevice::cpu();
        let words = Vocab::from_units(["alice", "visited", "paris", "today"], "en", false);
        let delta = Vocab::from_units(["alice", "paris"], "en", false);
        let chars = CharVocab::build_from_texts(["alice visited paris today"], "en", 1, false);
        let tag_col = Vocab::from_units(tags.iter().copied(), "en", false);
        let tag_vocab = CompositeVocab::from_positional_vocabs("en", "", vec![tag_col]).unwrap();

        let mut multi = MultiVocab::new();
        multi.insert("word", VocabEntry::Base(words.clone()));
        multi.insert("delta", VocabEntry::Base(delta));
        multi.insert("char", VocabEntry::Char(chars));
        multi.insert("tag", VocabEntry::Composite(tag_vocab));

        let pt_mat = Tensor::ones([words.len(), 6], DType::F32, &dev).unwrap();
        let pretrain = Arc::new(Pretrain::from_parts(words, pt_mat).unwrap());

        let mut cfg = NerConfig::new("en");
        cfg.word_emb_dim = 6;
        cfg.char = true;
        cfg.charlm = false;
        cfg.char_emb_dim = 4;
        cfg.char_hidden_dim = 4;
        cfg.hidden_dim = 8;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg.locked_dropout = 0.0;
        cfg.input_transform = true;

        let mut rng = DeterministicRng::from_u64(seed);
        let model = NerModel::new(
            cfg,
            multi,
            Some(Arc::clone(&pretrain)),
            None,
            None,
            None,
            dev,
            &mut rng,
        )
        .unwrap();
        (model, pretrain)
    }

    #[test]
    fn ner_forward_loss_backward_adam_step_parity_and_multi_package_processor() {
        let (model, pretrain) = build_tiny_ner_model(7, &["O", "S-PER", "B-LOC", "E-LOC"]);
        let sents = vec![vec![
            "Alice".to_string(),
            "visited".to_string(),
            "Paris".to_string(),
        ]];
        let gold = vec![vec![
            vec!["S-PER".to_string()],
            vec!["O".to_string()],
            vec!["O".to_string()],
        ]];

        // Forward + backward + Adam 1-step parameter update.
        let mut rng = DeterministicRng::from_u64(9);
        let before_w = model
            .param_store()
            .get("tag_clfs.0.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        let loss = model.forward_loss(&sents, &gold, &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut optim = Adam::new(1e-2).unwrap();
        optim.step(model.param_store(), &grads).unwrap();
        let after_w = model
            .param_store()
            .get("tag_clfs.0.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        assert_ne!(before_w, after_w);

        // Canonical bundle round-trip + ParityReport verification.
        let dir1 = temp_dir("bundle1");
        model.save_bundle(&dir1).unwrap();
        let reloaded = NerModel::load(
            &dir1,
            ComputeDevice::cpu(),
            &CheckpointLoadOptions::new(),
            Some(Arc::clone(&pretrain)),
            None,
            None,
            None,
        )
        .unwrap();
        let logits_a = model.forward(&sents, ExecutionMode::Eval, None).unwrap();
        let logits_b = reloaded.forward(&sents, ExecutionMode::Eval, None).unwrap();
        let diff = compare_tensor(
            "ner_logits",
            &logits_a[0],
            &logits_b[0],
            Tolerance::forward_f32(),
        )
        .unwrap();
        let mut report = ParityReport::new();
        report.insert(diff);
        assert!(report.all_passed());

        // Legacy single-column checkpoint key remapping.
        let mut legacy_ckpt = model.to_checkpoint().unwrap();
        let crf_t = legacy_ckpt.tensors.remove("crits.0._transitions").unwrap();
        let clf_w = legacy_ckpt.tensors.remove("tag_clfs.0.weight").unwrap();
        let clf_b = legacy_ckpt.tensors.remove("tag_clfs.0.bias").unwrap();
        legacy_ckpt.insert_tensor("crit._transitions", crf_t);
        legacy_ckpt.insert_tensor("tag_clf.weight", clf_w);
        legacy_ckpt.insert_tensor("tag_clf.bias", clf_b);
        let from_legacy = NerModel::from_checkpoint(
            &legacy_ckpt,
            ComputeDevice::cpu(),
            Some(Arc::clone(&pretrain)),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            from_legacy.predict_tags(&sents).unwrap(),
            model.predict_tags(&sents).unwrap()
        );

        // Multi-package NerProcessor updates token.ner, token.multi_ner, and builds Document::ents.
        let (model2, _) = build_tiny_ner_model(11, &["O", "S-ORG"]);
        let dir2 = temp_dir("bundle2");
        model2.save_bundle(&dir2).unwrap();
        let pt_dir = temp_dir("pretrain");
        let pt_file = pt_dir.join("en.pretrain.safetensors");
        pretrain.save_safetensors(&pt_file).unwrap();

        let pcfg = ProcessorConfig::new("ner")
            .with_model_path(&dir1)
            .with_model_path(&dir2)
            .with_option("pretrain_path", pt_file.to_string_lossy().as_ref());
        let ctx = ProcessorContext::new("en");
        let proc = NerProcessorFactory.build(&pcfg, &ctx).unwrap();

        let t1 = Token::from_word(Word::new(WordId::Single(1), "Alice")).unwrap();
        let t2 = Token::from_word(Word::new(WordId::Single(2), "visited")).unwrap();
        let t3 = Token::from_word(Word::new(WordId::Single(3), "Paris")).unwrap();
        let mut doc =
            Document::with_text(vec![Sentence::new(vec![t1, t2, t3])], "Alice visited Paris");
        proc.process(&mut doc).unwrap();
        for tok in doc.sentences()[0].tokens() {
            assert!(tok.ner().is_some());
            assert_eq!(tok.multi_ner().map(<[String]>::len), Some(2));
        }

        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
        let _ = std::fs::remove_dir_all(&pt_dir);
    }

    #[test]
    fn ner_packed_lstm_and_pretrained_word_vocab_load_and_collision_e406() {
        // DD:DQ-252 — Offline synthetic regression test for D-2 (NER taggerlstm.lstm.*) and D-4 (PretrainedWordVocab).
        let dev = ComputeDevice::cpu();
        let (model, pretrain) = build_tiny_ner_model(77, &["O", "B-PER", "E-PER", "S-LOC"]);
        let orig_ckpt = model.to_checkpoint().unwrap();

        let mut meta = orig_ckpt.metadata.clone();
        let mut vocab_val =
            crate::common::multi_vocab_to_checkpoint_value(orig_ckpt.vocab.as_ref().unwrap());
        if let stanza_resf_nn::CheckpointValue::Map(vmap) = &mut vocab_val
            && let Some(stanza_resf_nn::CheckpointValue::Map(k2c)) = vmap.get_mut("_key2class")
        {
            k2c.insert(
                "word".to_string(),
                stanza_resf_nn::CheckpointValue::String("PretrainedWordVocab".to_string()),
            );
        }
        meta.extras.insert("vocab".to_string(), vocab_val);
        let mut nested_ckpt = stanza_resf_nn::Checkpoint::new(orig_ckpt.format).with_metadata(meta);
        let mut remapped_count = 0usize;
        for (k, t) in &orig_ckpt.tensors {
            let new_k = if let Some(rest) = k.strip_prefix("taggerlstm.") {
                remapped_count += 1;
                format!("taggerlstm.lstm.{rest}")
            } else {
                k.clone()
            };
            nested_ckpt.insert_tensor(new_k, t.clone());
        }
        assert!(remapped_count >= 8);

        let reloaded = NerModel::from_checkpoint(
            &nested_ckpt,
            dev.clone(),
            Some(Arc::clone(&pretrain)),
            None,
            None,
            None,
            None,
        )
        .expect("NER checkpoint with PretrainedWordVocab and taggerlstm.lstm.* must load cleanly");

        let sents = vec![vec![
            "Alice".to_string(),
            "visited".to_string(),
            "Paris".to_string(),
        ]];
        assert_eq!(
            model.predict_tags(&sents).unwrap(),
            reloaded.predict_tags(&sents).unwrap()
        );

        // Collision between canonical taggerlstm.* and nested taggerlstm.lstm.* must fail with E406.
        let canon_key = "taggerlstm.weight_ih_l0".to_string();
        nested_ckpt.insert_tensor(canon_key.clone(), orig_ckpt.tensors[&canon_key].clone());
        let err =
            NerModel::from_checkpoint(&nested_ckpt, dev, Some(pretrain), None, None, None, None)
                .unwrap_err();
        assert_eq!(err.code(), "E406");
    }
}
