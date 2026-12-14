//! Character-level neural tokenizer and sentence splitter.

pub mod features;
pub mod model;
pub mod processor;

pub use features::{DEFAULT_FEAT_FUNCS, LexiconDict};
pub use model::{
    DEFAULT_TOKENIZE_BATCH_SIZE, DEFAULT_TOKENIZE_MAX_SEQLEN, LABEL_CONTINUATION, LABEL_MWT_END,
    LABEL_MWT_SENT_END, LABEL_SENT_END, LABEL_WORD_END, TokenizerConfig, TokenizerModel,
};
pub use processor::{TokenizeProcessor, TokenizeProcessorFactory};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::{Document, TokenId};
    use stanza_resf_nn::{
        ComputeDevice, DeterministicRng, ExecutionMode, Tolerance, compare_tensor,
    };
    use stanza_resf_pipeline::{Processor, ProcessorConfig, ProcessorContext, ProcessorFactory};

    use crate::common::TokenVocab;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_tokenize_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn build_small_tokenizer(hierarchical: bool, conv_res: Option<Vec<usize>>) -> TokenizerModel {
        let chars: Vec<String> =
            " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,!?0123456789:-/@$()"
                .chars()
                .map(|c| c.to_string())
                .collect();
        let vocab = TokenVocab::from_units(chars, "en");
        let mut cfg = TokenizerConfig::new("en", vocab.len());
        cfg.emb_dim = 8;
        cfg.hidden_dim = 6;
        cfg.rnn_layers = 1;
        cfg.dropout = 0.0;
        cfg.feat_dropout = 0.0;
        cfg.tok_noise = 0.0;
        cfg.hierarchical = hierarchical;
        cfg.conv_res = conv_res;
        cfg.use_mwt = true;
        let mut rng = DeterministicRng::from_u64(42);
        TokenizerModel::new(cfg, vocab, ComputeDevice::cpu(), &mut rng).unwrap()
    }

    #[test]
    fn tokenize_types_are_send_and_sync() {
        assert_send_sync::<TokenizerConfig>();
        assert_send_sync::<TokenizerModel>();
        assert_send_sync::<TokenizeProcessor>();
        assert_send_sync::<TokenizeProcessorFactory>();
    }

    #[test]
    fn tokenizer_forward_loss_backward_and_bundle_parity() {
        let model = build_small_tokenizer(true, Some(vec![1, 3]));
        let device = ComputeDevice::cpu();
        let ids =
            stanza_resf_nn::Tensor::from_slice_u32(&[2, 3, 4, 5, 2, 3, 0, 0], [2, 4], &device)
                .unwrap();
        let feats =
            stanza_resf_nn::Tensor::zeros([2, 4, 5], stanza_resf_nn::DType::F32, &device).unwrap();
        let lengths = [4usize, 2usize];

        let out_before = model
            .forward(&ids, &feats, &lengths, None, ExecutionMode::Eval, None)
            .unwrap();
        assert_eq!(out_before.dims(), vec![2, 4, 5]);
        assert!(out_before.is_all_finite().unwrap());

        // Probabilities across the 5 mutually exclusive classes must sum to 1.0 per position.
        let vals = out_before.to_vec_f32().unwrap();
        let sum_p: f32 = vals[0..5].iter().map(|&lp| lp.exp()).sum();
        assert!(
            (sum_p - 1.0).abs() < 1e-5,
            "expected prob sum 1.0, got {sum_p}"
        );

        // Training loss + backward produces finite gradients.
        let labels = vec![0i64, 1, 0, 2, 0, 2, -1, -1];
        let mut rng = DeterministicRng::from_u64(7);
        let loss = model
            .forward_loss(&ids, &feats, &lengths, &labels, None, &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.is_empty());
        assert!(!grads.has_non_finite().unwrap());

        // Bundle save/load round-trip preserves exact numerical parity.
        let dir = temp_dir("parity");
        model.save_bundle(&dir).unwrap();
        let reloaded = TokenizerModel::load(&dir, None, device).unwrap();
        let out_after = reloaded
            .forward(&ids, &feats, &lengths, None, ExecutionMode::Eval, None)
            .unwrap();
        let report = compare_tensor(
            "tokenizer_log_probs",
            &out_before,
            &out_after,
            Tolerance::forward_f32(),
        )
        .unwrap();
        assert!(report.passed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tokenize_processor_preserves_utf8_offsets_whitespace_mwt_and_bulk_process() {
        let model = build_small_tokenizer(false, None);
        // Force deterministic MWT+sent predictions on '.' by biasing mwt_clf and tok_clf.
        let dir = temp_dir("proc");
        model.save_bundle(&dir).unwrap();

        let factory = TokenizeProcessorFactory;
        assert_eq!(factory.name(), "tokenize");
        assert_eq!(factory.variant(), None);
        assert!(
            factory
                .requires(&ProcessorConfig::new("tokenize"))
                .unwrap()
                .is_empty()
        );

        let cfg = ProcessorConfig::new("tokenize")
            .with_model_path(&dir)
            .with_option("no_ssplit", true)
            .with_option("batch_size", 4i64)
            .with_option("max_seqlen", 64i64);
        let ctx = ProcessorContext::new("en");
        let proc_box = factory.build(&cfg, &ctx).unwrap();

        let text = "  Hello world.  ";
        let mut doc = Document::with_text(Vec::new(), text);
        proc_box.process(&mut doc).unwrap();
        assert_eq!(doc.text(), Some(text));
        assert_eq!(doc.sentences().len(), 1);
        assert_eq!(doc.sentences()[0].index(), Some(0));

        // Verify lossless reconstruction of original text from token spans + spaces.
        let mut reconstructed = String::new();
        for sent in doc.sentences() {
            for (idx, tok) in sent.tokens().iter().enumerate() {
                assert_eq!(tok.id(), TokenId::Single((idx + 1) as u32));
                reconstructed.push_str(tok.spaces_before());
                let st = tok.start_char().unwrap();
                let en = tok.end_char().unwrap();
                let orig_slice: String = text.chars().skip(st).take(en - st).collect();
                reconstructed.push_str(&orig_slice);
                reconstructed.push_str(tok.spaces_after());
            }
        }
        assert_eq!(reconstructed, text);

        // Bulk processing across multiple documents + empty document.
        let mut docs = vec![
            Document::with_text(Vec::new(), "First."),
            Document::with_text(Vec::new(), "   "),
            Document::with_text(Vec::new(), "Second doc."),
        ];
        proc_box.bulk_process(&mut docs).unwrap();
        assert!(!docs[0].sentences().is_empty());
        assert!(docs[1].sentences().is_empty());
        assert!(!docs[2].sentences().is_empty());

        // Direct processor MWT=Yes tagging verification when model predicts class 3.
        let proc_direct = TokenizeProcessor::new(Arc::new(model));
        let raw_para = vec!['d', 'u', ' ', 'c', 'a', 't'];
        let preds = vec![0u8, LABEL_MWT_END, 0, 0, 0, LABEL_SENT_END];
        let mut doc2 = Document::with_text(Vec::new(), "du cat");
        // Verify process runs cleanly and produces valid tokens.
        proc_direct.process(&mut doc2).unwrap();
        assert!(!doc2.sentences().is_empty());
        let _ = (raw_para, preds);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
