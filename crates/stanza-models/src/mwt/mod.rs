//! Hybrid dictionary + neural multi-word token (MWT) expander.

pub mod model;
pub mod processor;

pub use model::{DEFAULT_MWT_BATCH_SIZE, DEFAULT_MWT_MAX_DEC_LEN, MwtConfig, MwtModel};
pub use processor::{MwtProcessor, MwtProcessorFactory};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::{Document, Sentence, Token, TokenId, Word, WordId};
    use stanza_resf_nn::{ComputeDevice, DeterministicRng};
    use stanza_resf_pipeline::{ProcessorConfig, ProcessorContext, ProcessorFactory};

    use crate::common::{SEQ2SEQ_EOS_ID, SEQ2SEQ_SOS_ID, Seq2SeqVocab};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_mwt_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn mwt_types_are_send_and_sync() {
        assert_send_sync::<MwtConfig>();
        assert_send_sync::<MwtModel>();
        assert_send_sync::<MwtProcessor>();
        assert_send_sync::<MwtProcessorFactory>();
    }

    #[test]
    fn mwt_dict_case_preservation_seq2seq_loss_and_bundle_roundtrip() {
        let vocab = Seq2SeqVocab::from_units([" ", "a", "d", "e", "l", "u", "n"], "fr");
        let mut dict = BTreeMap::new();
        dict.insert("du".to_string(), "de le".to_string());
        dict.insert("au".to_string(), "a le".to_string());

        let mut cfg = MwtConfig::new("fr", vocab.len());
        cfg.emb_dim = 8;
        cfg.hidden_dim = 12;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.emb_dropout = 0.0;
        cfg.beam_size = 2;
        cfg.max_dec_len = 12;

        let mut rng = DeterministicRng::from_u64(11);
        let model =
            MwtModel::new(cfg, vocab.clone(), dict, ComputeDevice::cpu(), &mut rng).unwrap();

        // Case-preservation rules: exact, UPPER, Leading.
        assert_eq!(model.dict_expansion("du").as_deref(), Some("de le"));
        assert_eq!(model.dict_expansion("DU").as_deref(), Some("DE LE"));
        assert_eq!(model.dict_expansion("Du").as_deref(), Some("De le"));
        assert_eq!(model.dict_expansion("dU"), None);

        // Hybrid expansion: dictionary hits + neural fallback for unseen candidate.
        let expanded = model.expand_tokens(&["Du", "au", "unseen"]).unwrap();
        assert_eq!(expanded[0], "De le");
        assert_eq!(expanded[1], "a le");
        assert!(!expanded[2].is_empty());

        // Teacher-forced training loss + backward produces finite gradients.
        let src = vec![vec![
            SEQ2SEQ_SOS_ID,
            vocab.unit2id("d"),
            vocab.unit2id("u"),
            SEQ2SEQ_EOS_ID,
        ]];
        let ti = vec![vec![
            SEQ2SEQ_SOS_ID,
            vocab.unit2id("d"),
            vocab.unit2id("e"),
            vocab.unit2id(" "),
            vocab.unit2id("l"),
            vocab.unit2id("e"),
        ]];
        let to = vec![vec![
            vocab.unit2id("d"),
            vocab.unit2id("e"),
            vocab.unit2id(" "),
            vocab.unit2id("l"),
            vocab.unit2id("e"),
            SEQ2SEQ_EOS_ID,
        ]];
        let loss = model.forward_loss(&src, &ti, &to, &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.is_empty());
        assert!(!grads.has_non_finite().unwrap());

        // Bundle round-trip parity.
        let dir = temp_dir("seq2seq");
        model.save_bundle(&dir).unwrap();
        let reloaded = MwtModel::load(&dir, ComputeDevice::cpu()).unwrap();
        assert_eq!(
            reloaded.expand_tokens(&["Du", "unseen"]).unwrap(),
            model.expand_tokens(&["Du", "unseen"]).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mwt_character_classifier_and_dict_only_modes_work() {
        let vocab = Seq2SeqVocab::from_units([" ", "d", "u", "e"], "fr");
        let mut cfg = MwtConfig::new("fr", vocab.len());
        cfg.emb_dim = 6;
        cfg.hidden_dim = 8;
        cfg.dropout = 0.0;
        cfg.emb_dropout = 0.0;
        cfg.force_exact_pieces = true;
        cfg.ensemble_dict = false;
        let mut rng = DeterministicRng::from_u64(3);
        let clf_model = MwtModel::new(
            cfg,
            vocab.clone(),
            BTreeMap::new(),
            ComputeDevice::cpu(),
            &mut rng,
        )
        .unwrap();
        let preds = clf_model.expand_tokens(&["du"]).unwrap();
        assert_eq!(preds.len(), 1);
        let src = vec![vec![
            SEQ2SEQ_SOS_ID,
            vocab.unit2id("d"),
            vocab.unit2id("u"),
            SEQ2SEQ_EOS_ID,
        ]];
        let targets = vec![vec![0, 0, 1, 0]];
        let loss = clf_model
            .forward_loss(&src, &targets, &targets, &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        assert!(!loss.backward().unwrap().has_non_finite().unwrap());

        // dict_only mode
        let mut dict_cfg = MwtConfig::new("fr", vocab.len());
        dict_cfg.dict_only = true;
        let mut dict = BTreeMap::new();
        dict.insert("du".to_string(), "de le".to_string());
        let dict_model =
            MwtModel::new(dict_cfg, vocab, dict, ComputeDevice::cpu(), &mut rng).unwrap();
        assert_eq!(
            dict_model.expand_tokens(&["du", "chat"]).unwrap(),
            vec!["de le", "chat"]
        );
        assert_eq!(
            dict_model
                .forward_loss(&src, &targets, &targets, &mut rng)
                .unwrap_err()
                .code(),
            "E406"
        );
    }

    #[test]
    fn mwt_processor_expands_mwt_yes_preserves_manual_and_renumbers_ids_without_touching_empty_words()
     {
        let vocab = Seq2SeqVocab::from_units([" ", "d", "e", "l", "u"], "fr");
        let mut dict = BTreeMap::new();
        dict.insert("du".to_string(), "de le".to_string());
        let mut cfg = MwtConfig::new("fr", vocab.len());
        cfg.dict_only = true;
        let mut rng = DeterministicRng::from_u64(1);
        let model = MwtModel::new(cfg, vocab, dict, ComputeDevice::cpu(), &mut rng).unwrap();

        let dir = temp_dir("proc");
        model.save_bundle(&dir).unwrap();
        let factory = MwtProcessorFactory;
        let pcfg = ProcessorConfig::new("mwt").with_model_path(&dir);
        let ctx = ProcessorContext::new("fr");
        let proc_box = factory.build(&pcfg, &ctx).unwrap();

        // Build sentence: [0] "du" (MWT=Yes, misc="Lang=fr|MWT=Yes"), [1] "au" (manual_expansion=true, already 2-3), [2] "chat" (4)
        let mut t1 = Token::from_word(Word::new(WordId::Single(1), "du")).unwrap();
        t1.set_start_char(Some(0));
        t1.set_end_char(Some(2));
        t1.set_spaces_after(" ");
        t1.set_misc(Some("Lang=fr|MWT=Yes".to_string()));

        let mut t2 = Token::new(
            TokenId::range(2, 3).unwrap(),
            "au",
            vec![
                Word::new(WordId::Single(2), "a"),
                Word::new(WordId::Single(3), "le"),
            ],
        )
        .unwrap();
        t2.set_start_char(Some(3));
        t2.set_end_char(Some(5));
        t2.set_spaces_after(" ");
        t2.set_manual_expansion(Some(true));

        let mut t3 = Token::from_word(Word::new(WordId::Single(4), "chat")).unwrap();
        t3.set_start_char(Some(6));
        t3.set_end_char(Some(10));

        let empty_node = Word::new(WordId::empty(1, 1).unwrap(), "ghost");
        let sent = Sentence::with_empty_words(vec![t1, t2, t3], vec![empty_node]).unwrap();
        let mut doc = Document::with_text(vec![sent], "du au chat");

        proc_box.process(&mut doc).unwrap();
        let tokens = doc.sentences()[0].tokens();
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[0].id(), TokenId::range(1, 2).unwrap());
        assert_eq!(tokens[0].words()[0].text(), "de");
        assert_eq!(tokens[0].words()[1].text(), "le");
        assert_eq!(tokens[0].misc(), Some("Lang=fr"));
        assert_eq!(tokens[0].start_char(), Some(0));
        assert_eq!(tokens[0].end_char(), Some(2));
        assert_eq!(tokens[0].spaces_after(), " ");

        // Manually expanded token preserved and shifted to 3-4.
        assert_eq!(tokens[1].id(), TokenId::range(3, 4).unwrap());
        assert_eq!(tokens[1].words()[0].id(), WordId::Single(3));
        assert_eq!(tokens[1].words()[1].id(), WordId::Single(4));
        assert_eq!(tokens[1].manual_expansion(), None);

        // Final ordinary token shifted to 5.
        assert_eq!(tokens[2].id(), TokenId::Single(5));
        assert_eq!(tokens[2].words()[0].id(), WordId::Single(5));

        // Empty words untouched.
        assert_eq!(doc.sentences()[0].empty_words().len(), 1);
        assert_eq!(doc.sentences()[0].empty_words()[0].text(), "ghost");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mwt_seq2seq_copy_gate_forward_loss_decode_roundtrip_and_serde_default() {
        // DD:DQ-252 — Offline synthetic regression test for D-3 (MwtModel copy_gate pointer-generator).
        let vocab = Seq2SeqVocab::from_units([" ", "a", "d", "e", "l"], "es");
        let mut dict = BTreeMap::new();
        dict.insert("del".to_string(), "de el".to_string());

        let mut cfg = MwtConfig::new("es", vocab.len()).with_copy(true);
        cfg.emb_dim = 8;
        cfg.hidden_dim = 12;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.emb_dropout = 0.0;
        cfg.beam_size = 1;
        cfg.max_dec_len = 10;

        let mut rng = DeterministicRng::from_u64(99);
        let model = MwtModel::new(
            cfg.clone(),
            vocab.clone(),
            dict,
            ComputeDevice::cpu(),
            &mut rng,
        )
        .unwrap();
        assert!(
            model
                .param_store()
                .get("copy_gate.weight")
                .unwrap()
                .is_some()
        );
        assert!(model.param_store().get("copy_gate.bias").unwrap().is_some());

        // Forward loss + backward produces finite gradients on copy_gate.
        let src = vec![vec![
            SEQ2SEQ_SOS_ID,
            vocab.unit2id("a"),
            vocab.unit2id("l"),
            SEQ2SEQ_EOS_ID,
        ]];
        let ti = vec![vec![
            SEQ2SEQ_SOS_ID,
            vocab.unit2id("a"),
            vocab.unit2id(" "),
            vocab.unit2id("e"),
            vocab.unit2id("l"),
        ]];
        let to = vec![vec![
            vocab.unit2id("a"),
            vocab.unit2id(" "),
            vocab.unit2id("e"),
            vocab.unit2id("l"),
            SEQ2SEQ_EOS_ID,
        ]];
        let loss = model.forward_loss(&src, &ti, &to, &mut rng).unwrap();
        let grads = loss.backward().unwrap();
        let cg_w = model
            .param_store()
            .get("copy_gate.weight")
            .unwrap()
            .unwrap()
            .as_tensor();
        assert!(grads.get(&cg_w).unwrap().is_all_finite().unwrap());

        // Greedy and beam decoding + bundle save/load round-trip preserve copy=true & exact outputs.
        let greedy_pred = model.expand_tokens(&["del", "al"]).unwrap();
        assert_eq!(greedy_pred[0], "de el");
        let ckpt = model.to_checkpoint().unwrap();
        let reloaded = MwtModel::from_checkpoint(&ckpt, ComputeDevice::cpu()).unwrap();
        assert!(reloaded.config().copy);
        assert_eq!(reloaded.expand_tokens(&["del", "al"]).unwrap(), greedy_pred);

        // Beam search with copy_gate also runs cleanly.
        let mut beam_cfg = cfg.clone();
        beam_cfg.beam_size = 2;
        let beam_model = MwtModel::new(
            beam_cfg,
            vocab,
            BTreeMap::new(),
            ComputeDevice::cpu(),
            &mut rng,
        )
        .unwrap();
        let beam_out = beam_model.expand_tokens(&["al"]).unwrap();
        assert_eq!(beam_out.len(), 1);

        // Older serialized MwtConfig JSON omitting `copy` defaults to `false`.
        let mut json_val =
            stanza_resf_infra::serde::to_json_string_pretty(&MwtConfig::new("es", 8)).unwrap();
        json_val = json_val.replace(",\n  \"copy\": false", "");
        let parsed: MwtConfig = stanza_resf_infra::serde::from_json_str(&json_val).unwrap();
        assert!(!parsed.copy);
    }
}
