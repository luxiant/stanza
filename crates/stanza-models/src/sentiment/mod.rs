//! Sentence sentiment and text classification module (`SentimentModel`, `SentimentProcessor`,
//! `SentimentProcessorFactory`, `DQ-153`).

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

    use stanza_doc::vocab::{PAD, UNK, Vocab};
    use stanza_doc::{Document, Sentence, Token, Word, WordId};
    use stanza_nn::{
        Adam, CheckpointLoadOptions, ComputeDevice, DType, DeterministicRng, ExecutionMode,
        Optimizer, ParityReport, Pretrain, Tensor, Tolerance, compare_tensor,
    };
    use stanza_pipeline::{ProcessorConfig, ProcessorContext, ProcessorFactory};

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

        let mut cfg_const = SentimentConfig::new(2);
        cfg_const.model_type = ClassifierModelType::Constituency;
        assert_eq!(
            SentimentModel::new(
                cfg_const,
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
}
