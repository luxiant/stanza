//! Sentence sentiment and text classification module (`SentimentModel`, `SentimentProcessor`,
//! `SentimentProcessorFactory`).

pub mod model;
pub mod processor;

pub use model::{
    ClassifierModelType, ConvFilterSpec, DEFAULT_SENTIMENT_BATCH_SIZE, ExtraVectorsMode,
    SentimentConfig, SentimentModel, WordVecType,
};
pub use processor::{SentimentProcessor, SentimentProcessorFactory};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::vocab::{PAD, UNK, Vocab};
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
            "stanza_models_sentiment_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn sentiment_types_are_send_and_sync() {
        assert_send_sync::<ClassifierModelType>();
        assert_send_sync::<ExtraVectorsMode>();
        assert_send_sync::<WordVecType>();
        assert_send_sync::<ConvFilterSpec>();
        assert_send_sync::<SentimentConfig>();
        assert_send_sync::<SentimentModel>();
        assert_send_sync::<SentimentProcessor>();
        assert_send_sync::<SentimentProcessorFactory>();
    }

    fn make_pretrain(dev: &ComputeDevice) -> Arc<Pretrain> {
        let vocab = Vocab::from_units(["good", "bad", "movie", "great", "awful"], "en", false);
        let mat = Tensor::ones([vocab.len(), 6], DType::F32, dev).unwrap();
        Arc::new(Pretrain::from_parts(vocab, mat).unwrap())
    }

    #[test]
    fn sentiment_cnn_1d_2d_bilstm_training_parity_and_comment_sync() {
        let dev = ComputeDevice::cpu();
        let pretrain = make_pretrain(&dev);
        let labels = vec!["0".to_string(), "1".to_string(), "2".to_string()];
        let extra_vocab = vec![
            PAD.to_string(),
            UNK.to_string(),
            "good".to_string(),
            "awful".to_string(),
        ];

        let mut cfg = SentimentConfig::new(labels.len());
        cfg.filter_sizes = vec![ConvFilterSpec::OneDim(2), ConvFilterSpec::TwoDim(2, 4)];
        cfg.filter_channels = vec![8, 4];
        cfg.fc_shapes = vec![8];
        cfg.dropout = 0.0;
        cfg.extra_wordvec_method = ExtraVectorsMode::Concat;
        cfg.extra_wordvec_dim = 4;
        cfg.extra_wordvec_max_norm = Some(1.0);
        cfg.bilstm = true;
        cfg.bilstm_hidden_dim = 4; // conv_input_dim = 8 (divisible by 2D width 4)
        cfg.maxpool_width = 2;

        let mut rng = DeterministicRng::from_u64(13);
        let model = SentimentModel::new(
            cfg,
            labels,
            Arc::clone(&pretrain),
            Some(extra_vocab),
            None,
            None,
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();

        let sents = vec![
            vec!["good".to_string(), "great".to_string(), "movie".to_string()],
            vec![
                "awful".to_string(),
                "bad".to_string(),
                "unknown_tok".to_string(),
            ],
        ];

        // Training forward_loss + backward + Adam 1-step update.
        let before_unk = model
            .param_store()
            .get("unk")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        let loss = model.forward_loss(&sents, &[2, 0], &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut optim = Adam::new(1e-2).unwrap();
        optim.step(model.param_store(), &grads).unwrap();
        let after_unk = model
            .param_store()
            .get("unk")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        assert_ne!(before_unk, after_unk);

        // Bundle round-trip + ParityReport.
        let dir = temp_dir("bundle");
        model.save_bundle(&dir).unwrap();
        let reloaded = SentimentModel::load(
            &dir,
            dev.clone(),
            &CheckpointLoadOptions::new(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
        )
        .unwrap();
        let logits_a = model.forward(&sents, ExecutionMode::Eval, None).unwrap();
        let logits_b = reloaded.forward(&sents, ExecutionMode::Eval, None).unwrap();
        let diff = compare_tensor(
            "sentiment_logits",
            &logits_a,
            &logits_b,
            Tolerance::forward_f32(),
        )
        .unwrap();
        let mut report = ParityReport::new();
        report.insert(diff);
        assert!(report.all_passed());

        // Simulate upstream nested `'params': {'model': ...}` `.pt` with 4-D Conv2d weight for 1-D filter.
        let mut pt_sim = model.to_checkpoint().unwrap();
        let mut new_tensors = std::collections::BTreeMap::new();
        for (k, v) in pt_sim.tensors {
            let t = if k == "conv_layers.0.weight" {
                // Convert [C_out, D, k] -> PyTorch Conv2d [C_out, 1, k, D].
                v.transpose(1, 2)
                    .unwrap()
                    .unsqueeze(1)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            } else {
                v
            };
            new_tensors.insert(format!("model.{k}"), t);
        }
        pt_sim.tensors = new_tensors;
        let from_pt_sim = SentimentModel::from_checkpoint(
            &pt_sim,
            dev.clone(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let logits_c = from_pt_sim
            .forward(&sents, ExecutionMode::Eval, None)
            .unwrap();
        let diff2 = compare_tensor(
            "conv2d_import",
            &logits_a,
            &logits_c,
            Tolerance::forward_f32(),
        )
        .unwrap();
        let mut report2 = ParityReport::new();
        report2.insert(diff2);
        assert!(report2.all_passed());

        // SentimentProcessorFactory + `# sentiment = <n>` comment sync.
        let pt_dir = temp_dir("pretrain");
        let pt_file = pt_dir.join("en.pretrain.safetensors");
        pretrain.save_safetensors(&pt_file).unwrap();
        let pcfg = ProcessorConfig::new("sentiment")
            .with_model_path(&dir)
            .with_option("pretrain_path", pt_file.to_string_lossy().as_ref());
        let ctx = ProcessorContext::new("en");
        let proc = SentimentProcessorFactory.build(&pcfg, &ctx).unwrap();

        let t1 = Token::from_word(Word::new(WordId::Single(1), "good")).unwrap();
        let t2 = Token::from_word(Word::new(WordId::Single(2), "movie")).unwrap();
        let mut doc = Document::with_text(vec![Sentence::new(vec![t1, t2])], "good movie");
        proc.process(&mut doc).unwrap();
        let sent_val = doc.sentences()[0].sentiment().unwrap();
        assert!(sent_val.is_some());
        assert!(
            doc.sentences()[0]
                .comments()
                .iter()
                .any(|c| c.starts_with("# sentiment = "))
        );

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&pt_dir);
    }

    #[test]
    fn sentiment_rejects_constituency_elmo_and_non_integer_labels_with_e406() {
        let dev = ComputeDevice::cpu();
        let pretrain = make_pretrain(&dev);
        let mut rng = DeterministicRng::from_u64(5);

        let mut cfg_const = SentimentConfig::new_constituency(2);
        cfg_const.fc_shapes = vec![6];
        cfg_const.dropout = 0.0;
        // Calling CNN constructor `SentimentModel::new` with Constituency model_type directs callers to `new_constituency` via E406.
        assert_eq!(
            SentimentModel::new(
                cfg_const.clone(),
                vec!["0".into(), "1".into()],
                Arc::clone(&pretrain),
                None,
                None,
                None,
                None,
                dev.clone(),
                &mut rng
            )
            .unwrap_err()
            .code(),
            "E406"
        );

        let mut cfg_elmo = SentimentConfig::new(2);
        cfg_elmo.use_elmo = true;
        assert_eq!(
            SentimentModel::new(
                cfg_elmo,
                vec!["0".into(), "1".into()],
                Arc::clone(&pretrain),
                None,
                None,
                None,
                None,
                dev.clone(),
                &mut rng
            )
            .unwrap_err()
            .code(),
            "E406"
        );

        // Non-integer labels ("positive"/"negative") must fail with E406 in SentimentProcessor (no 0 fallback).
        let mut cfg = SentimentConfig::new(2);
        cfg.filter_sizes = vec![ConvFilterSpec::OneDim(2)];
        cfg.filter_channels = vec![4];
        cfg.fc_shapes = vec![];
        cfg.dropout = 0.0;
        let model = SentimentModel::new(
            cfg,
            vec!["negative".into(), "positive".into()],
            pretrain,
            None,
            None,
            None,
            None,
            dev,
            &mut rng,
        )
        .unwrap();
        let err = model
            .predict_sentiment_ints(&[vec!["good".into(), "movie".into()]])
            .unwrap_err();
        assert_eq!(err.code(), "E406");
    }

    #[test]
    fn sentiment_constituency_classifier_training_three_format_parity_and_conditional_requires() {
        use crate::constituency::{
            ConstituencyComposition, ConstituencyConfig, ConstituencyModel, ConstituencyVocabs,
        };
        use stanza_resf_doc::Tree;
        use stanza_resf_infra::constants::ProcessorName;
        use stanza_resf_pipeline::Requirement;

        let dev = ComputeDevice::cpu();
        let pretrain = make_pretrain(&dev);
        let trees = vec![
            Tree::from_ptb_str("(ROOT (NP (JJ good) (NN movie)))").unwrap(),
            Tree::from_ptb_str("(ROOT (NP (JJ bad) (NN movie)))").unwrap(),
        ];

        let mut p_cfg = ConstituencyConfig::new();
        p_cfg.hidden_size = 6;
        p_cfg.transition_embedding_dim = 4;
        p_cfg.transition_hidden_size = 4;
        p_cfg.tag_embedding_dim = 4;
        p_cfg.delta_embedding_dim = 4;
        p_cfg.num_lstm_layers = 1;
        p_cfg.num_output_layers = 2;
        p_cfg.constituency_composition = ConstituencyComposition::Max;
        p_cfg.word_dropout = 0.0;
        p_cfg.predict_dropout = 0.0;
        p_cfg.lstm_input_dropout = 0.0;
        let vocabs =
            ConstituencyVocabs::from_trees(&trees, p_cfg.transition_scheme, false).unwrap();

        let mut rng = DeterministicRng::from_u64(31);
        let parser = Arc::new(
            ConstituencyModel::new(
                p_cfg,
                vocabs,
                Arc::clone(&pretrain),
                None,
                None,
                None,
                dev.clone(),
                &mut rng,
            )
            .unwrap(),
        );

        let mut cfg = SentimentConfig::new_constituency(3);
        cfg.fc_shapes = vec![8];
        cfg.dropout = 0.0;
        cfg.constituency_node_attn = true;
        cfg.constituency_all_words = true;
        cfg.constituency_top_layer = false;
        cfg.constituency_backprop = true;

        let labels = vec!["0".to_string(), "1".to_string(), "2".to_string()];
        let model = SentimentModel::new_constituency(
            cfg,
            labels,
            Arc::clone(&parser),
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        assert!(model.tree_embedding().is_some());

        // Training forward_loss_trees + backward + Adam 1-step updates both fc_layers and tree_embedding.query.
        let before_fc = model
            .param_store()
            .get("fc_layers.0.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        let before_q = model
            .param_store()
            .get("tree_embedding.query.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();

        let loss = model.forward_loss_trees(&trees, &[2, 0], &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut optim = Adam::new(1e-2).unwrap();
        optim.step(model.param_store(), &grads).unwrap();

        let after_fc = model
            .param_store()
            .get("fc_layers.0.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        let after_q = model
            .param_store()
            .get("tree_embedding.query.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        assert_ne!(before_fc, after_fc);
        assert_ne!(before_q, after_q);

        // 3-format checkpoint round-trip (safetensors bundle, PyTorch ZIP `.pt`, legacy `.pt`) + ParityReport.
        let dir = temp_dir("const_sent");
        model.save_bundle(&dir).unwrap();
        let ckpt = model.to_checkpoint().unwrap();
        let mut top = ckpt.metadata.extras.clone();
        top.insert(
            "config".to_string(),
            stanza_resf_nn::CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        let zip_pt = dir.join("const_sent_zip.pt");
        let legacy_pt = dir.join("const_sent_legacy.pt");
        crate::common::pt_test_helpers::write_zip_pt(&zip_pt, "params", &ckpt.tensors, &top);
        crate::common::pt_test_helpers::write_legacy_pt(&legacy_pt, "params", &ckpt.tensors, &top);

        let ref_logits = model
            .forward_trees(&trees, ExecutionMode::Eval, None)
            .unwrap();
        let mut report = ParityReport::new();
        for (tag, path) in [
            ("bundle", dir.as_path()),
            ("zip_pt", zip_pt.as_path()),
            ("legacy_pt", legacy_pt.as_path()),
        ] {
            let reloaded = SentimentModel::load(
                path,
                dev.clone(),
                &CheckpointLoadOptions::new(),
                Arc::clone(&pretrain),
                None,
                None,
                None,
            )
            .unwrap();
            let got = reloaded
                .forward_trees(&trees, ExecutionMode::Eval, None)
                .unwrap();
            let diff = compare_tensor(tag, &ref_logits, &got, Tolerance::forward_f32()).unwrap();
            report.insert(diff);
        }
        assert!(report.all_passed(), "parity failures: {report:?}");

        // Conditional SentimentProcessorFactory::requires: CNN -> [tokenize], Constituency -> [tokenize, pos, constituency].
        let cnn_req = SentimentProcessorFactory
            .requires(&ProcessorConfig::new("sentiment"))
            .unwrap();
        assert_eq!(cnn_req, vec![Requirement::from(ProcessorName::Tokenize)]);

        let opt_const_req = SentimentProcessorFactory
            .requires(&ProcessorConfig::new("sentiment").with_option("model_type", "CONSTITUENCY"))
            .unwrap();
        assert_eq!(
            opt_const_req,
            vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
                Requirement::from(ProcessorName::Constituency),
            ]
        );

        let bundle_const_req = SentimentProcessorFactory
            .requires(&ProcessorConfig::new("sentiment").with_model_path(&dir))
            .unwrap();
        assert_eq!(bundle_const_req, opt_const_req);

        // Build SentimentProcessor from bundle and annotate a document with constituency trees.
        let pt_dir = temp_dir("const_sent_pt");
        let pt_file = pt_dir.join("en.pretrain.safetensors");
        pretrain.save_safetensors(&pt_file).unwrap();
        let pcfg = ProcessorConfig::new("sentiment")
            .with_model_path(&dir)
            .with_option("pretrain_path", pt_file.to_string_lossy().as_ref());
        let ctx = ProcessorContext::new("en");
        let proc = SentimentProcessorFactory.build(&pcfg, &ctx).unwrap();
        assert_eq!(proc.requires(), opt_const_req.as_slice());

        let t1 = Token::from_word(Word::new(WordId::Single(1), "good")).unwrap();
        let t2 = Token::from_word(Word::new(WordId::Single(2), "movie")).unwrap();
        let mut sent = Sentence::new(vec![t1, t2]);
        sent.set_constituency(Some(trees[0].clone()));
        let mut doc = Document::with_text(vec![sent], "good movie");
        proc.process(&mut doc).unwrap();
        assert!(doc.sentences()[0].sentiment().unwrap().is_some());
        assert!(
            doc.sentences()[0]
                .comments()
                .iter()
                .any(|c| c.starts_with("# sentiment = "))
        );

        // Missing constituency tree on a non-empty sentence must fail with E406.
        let t3 = Token::from_word(Word::new(WordId::Single(1), "bad")).unwrap();
        let mut bad_doc = Document::with_text(vec![Sentence::new(vec![t3])], "bad");
        assert_eq!(proc.process(&mut bad_doc).unwrap_err().code(), "E406");

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&pt_dir);
    }

    #[test]
    fn sentiment_scalar_filter_channels_2d_scaling_vs_explicit_list() {
        // DD:DQ-252 — Offline synthetic regression test for D-5 (scalar filter_channels 2D scaling).
        let dev = ComputeDevice::cpu();
        let pretrain = make_pretrain(&dev);
        let labels = vec!["0".to_string(), "1".to_string(), "2".to_string()];

        // Build canonical model with conv_input_dim = 8 (bilstm_hidden_dim = 4),
        // filter_sizes = [OneDim(2), TwoDim(2, 4)] -> n_cols = 8 / 4 = 2.
        // Scalar filter_channels = 12 => 1D uses 12, 2D uses 12 / 2 = 6.
        let mut cfg = SentimentConfig::new(labels.len());
        cfg.filter_sizes = vec![ConvFilterSpec::OneDim(2), ConvFilterSpec::TwoDim(2, 4)];
        cfg.filter_channels = vec![12, 6];
        cfg.fc_shapes = vec![8];
        cfg.dropout = 0.0;
        cfg.bilstm = true;
        cfg.bilstm_hidden_dim = 4;
        cfg.maxpool_width = 1;

        let mut rng = DeterministicRng::from_u64(55);
        let model = SentimentModel::new(
            cfg,
            labels,
            Arc::clone(&pretrain),
            None,
            None,
            None,
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();

        // Simulate upstream .pt checkpoint where filter_channels is stored as a single scalar Int(12).
        let mut scalar_ckpt = model.to_checkpoint().unwrap();
        scalar_ckpt.metadata.config.insert(
            "filter_channels".to_string(),
            stanza_resf_nn::CheckpointValue::Int(12),
        );
        let reloaded_scalar = SentimentModel::from_checkpoint(
            &scalar_ckpt,
            dev.clone(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
            None,
        )
        .expect("scalar filter_channels=12 must scale 2D branch to 6 channels");
        assert_eq!(reloaded_scalar.config().filter_channels, vec![12, 6]);

        let sents = vec![vec!["good".to_string(), "movie".to_string()]];
        assert_eq!(
            model.predict_indices(&sents).unwrap(),
            reloaded_scalar.predict_indices(&sents).unwrap()
        );

        // Explicit list filter_channels = [12, 6] must not be re-divided.
        let list_ckpt = model.to_checkpoint().unwrap();
        let reloaded_list =
            SentimentModel::from_checkpoint(&list_ckpt, dev, pretrain, None, None, None, None)
                .expect("explicit list filter_channels must remain unchanged");
        assert_eq!(reloaded_list.config().filter_channels, vec![12, 6]);
    }
}
