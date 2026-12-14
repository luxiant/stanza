//! Document-level neural coreference resolution (`coref`).
//!
//! Provides [`CorefConfig`], [`CorefModel`], deterministic mention clustering
//! ([`cluster_mentions`], [`cluster_word_heads`]), MWT/`spaces_after`-aware text extraction
//! ([`extract_mention_text`]), and layer-4 [`CorefProcessor`] / [`CorefProcessorFactory`].

// DD:DQ-164 — Exposes Word-Level CorefModel and CorefConfig.
// DD:DQ-165 — Exposes CorefProcessor, CorefProcessorFactory, and deterministic clustering utilities.

mod cluster;
mod model;
mod processor;

pub use cluster::{
    CorefDocMention, cluster_mentions, cluster_word_heads, extract_mention_text,
    select_representative_mention,
};
pub use model::{
    CorefConfig, CorefDocInput, CorefForwardOutput, CorefGoldAnnotation, CorefModel,
    DEFAULT_A_SCORING_BATCH_SIZE, DEFAULT_BCE_LOSS_WEIGHT, DEFAULT_BERT_WINDOW_SIZE,
    DEFAULT_DROPOUT_RATE, DEFAULT_EMBEDDING_SIZE, DEFAULT_HIDDEN_SIZE, DEFAULT_MAX_SPAN_LEN,
    DEFAULT_N_HIDDEN_LAYERS, DEFAULT_ROUGH_K, DEFAULT_SP_CONV_CHANNELS, DEFAULT_SP_EMBEDDING_SIZE,
    DEFAULT_SP_HIDDEN_SIZE, sigmoid_focal_loss,
};
pub use processor::{CorefProcessor, CorefProcessorFactory};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::{Document, Sentence, Token, TokenId, Word, WordId};
    use stanza_resf_infra::constants::ProcessorName;
    use stanza_resf_nn::{
        Adam, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
        ComputeDevice, DeterministicRng, Optimizer, ParityReport, Tolerance, TransformerConfig,
        TransformerEncoder, compare_tensor, detect_checkpoint_format, save_safetensors,
    };
    use stanza_resf_pipeline::{ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement};

    use super::*;
    use crate::bridge::load_transformer_embedder;
    use crate::common::pt_test_helpers::{write_legacy_pt, write_zip_pt};
    use crate::subword::HfSubwordTokenizer;

    static COREF_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = COREF_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_coref_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn write_tiny_hf_dir(dir: &Path) {
        let cfg_json = r#"{
            "model_type": "bert",
            "vocab_size": 24,
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "pad_token_id": 0,
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0
        }"#;
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let tok_json = r###"{
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0,
                    "[CLS]": 1,
                    "[SEP]": 2,
                    "[UNK]": 3,
                    "alice": 4,
                    "met": 5,
                    "bob": 6,
                    "she": 7,
                    "smiled": 8,
                    "he": 9,
                    "waved": 10,
                    "new": 11,
                    "york": 12,
                    "city": 13,
                    "it": 14,
                    "shines": 15,
                    "-": 16,
                    "##ing": 17,
                    "walk": 18
                }
            },
            "post_processor": {
                "type": "BertProcessing",
                "cls": ["[CLS]", 1],
                "sep": ["[SEP]", 2]
            }
        }"###;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

        let dev = ComputeDevice::cpu();
        let store = stanza_resf_nn::ParamStore::new(dev, stanza_resf_nn::DType::F32);
        let tcfg = TransformerConfig::new(24, 8, 2, 2, 16, 32)
            .with_type_vocab_size(2)
            .with_pad_token_id(0)
            .with_hidden_dropout_prob(0.0)
            .with_attention_probs_dropout_prob(0.0);
        let mut rng = DeterministicRng::from_u64(42);
        let _enc = TransformerEncoder::new(&store.scope(""), tcfg, &mut rng).unwrap();
        let raw = store.export_tensors().unwrap();
        let mut prefixed = BTreeMap::new();
        for (k, v) in raw {
            prefixed.insert(format!("bert.{k}"), v);
        }
        save_safetensors(
            dir.join("model.safetensors"),
            &prefixed,
            &CheckpointMetadata::new().with_model_kind("bert"),
        )
        .unwrap();
    }

    fn tiny_coref_config(bert_dir: &Path) -> CorefConfig {
        let mut cfg = CorefConfig::new();
        cfg.bert_model = bert_dir.to_string_lossy().into_owned();
        cfg.bert_window_size = 8; // small enough to exercise multi-window splitting
        cfg.embedding_size = 4;
        cfg.sp_embedding_size = 4;
        cfg.sp_hidden_size = 8;
        cfg.sp_conv_in_channels = 6;
        cfg.a_scoring_batch_size = 2; // small enough to exercise multi-batch anaphoricity scoring
        cfg.hidden_size = 8;
        cfg.n_hidden_layers = 1;
        cfg.rough_k = 4;
        cfg.dropout_rate = 0.0;
        cfg.singletons = true;
        cfg.full_pairwise = true;
        cfg.use_zeros = true;
        cfg
    }

    #[test]
    fn coref_types_are_send_and_sync() {
        assert_send_sync::<CorefConfig>();
        assert_send_sync::<CorefModel>();
        assert_send_sync::<CorefDocInput>();
        assert_send_sync::<CorefGoldAnnotation>();
        assert_send_sync::<CorefForwardOutput>();
        assert_send_sync::<CorefDocMention>();
        assert_send_sync::<CorefProcessor>();
        assert_send_sync::<CorefProcessorFactory>();
    }

    #[test]
    fn clustering_representative_selection_and_mwt_extract_text_match_upstream() {
        let m0 = CorefDocMention::new(0, 0, 1).unwrap();
        let m1 = CorefDocMention::new(0, 2, 4).unwrap();
        let m2 = CorefDocMention::new(1, 0, 1).unwrap();
        let m3 = CorefDocMention::new(1, 2, 3).unwrap();

        let with_singletons = cluster_mentions(&[m3, m0, m2, m1], &[(1, 2)], true).unwrap();
        assert_eq!(with_singletons, vec![vec![m0, m2], vec![m1], vec![m3]]);

        let without_singletons = cluster_mentions(&[m3, m0, m2, m1], &[(1, 2)], false).unwrap();
        assert_eq!(without_singletons, vec![vec![m0, m2]]);

        // Build sentence with MWT token "don't" -> ["do", "n't"] and SpaceAfter=No punctuation.
        let mut w1 = Word::new(WordId::Single(1), "do");
        w1.set_upos(Some("AUX".into()));
        let mut w2 = Word::new(WordId::Single(2), "n't");
        w2.set_upos(Some("PART".into()));
        let mut t_mwt =
            Token::new(TokenId::Range { start: 1, end: 2 }, "don't", vec![w1, w2]).unwrap();
        t_mwt.set_spaces_after(" ");

        let mut w3 = Word::new(WordId::Single(3), "New");
        w3.set_upos(Some("PROPN".into()));
        let mut t3 = Token::from_word(w3).unwrap();
        t3.set_spaces_after(" ");

        let mut w4 = Word::new(WordId::Single(4), "York");
        w4.set_upos(Some("PROPN".into()));
        let mut t4 = Token::from_word(w4).unwrap();
        t4.set_spaces_after("");

        let mut w5 = Word::new(WordId::Single(5), "!");
        w5.set_upos(Some("PUNCT".into()));
        let mut t5 = Token::from_word(w5).unwrap();
        t5.set_spaces_after("");

        let mut w6 = Word::new(WordId::Single(6), "big");
        w6.set_upos(Some("ADJ".into()));
        let t6 = Token::from_word(w6).unwrap();

        let mut w7 = Word::new(WordId::Single(7), "city");
        w7.set_upos(Some("NOUN".into()));
        let t7 = Token::from_word(w7).unwrap();

        let sent = Sentence::new(vec![t_mwt, t3, t4, t5, t6, t7]);
        let doc = Document::new(vec![sent]);

        // Full MWT span [0, 2) -> "don't", partial MWT [1, 3) -> "n't New", SpaceAfter=No [2, 5) -> "New York!".
        assert_eq!(extract_mention_text(&doc, 0, 0, 2).unwrap(), "don't");
        assert_eq!(extract_mention_text(&doc, 0, 1, 3).unwrap(), "n't New");
        assert_eq!(extract_mention_text(&doc, 0, 2, 5).unwrap(), "New York!");

        // Representative selection: equal length 2 spans [5, 7) ("big city", 0 PROPN) vs [2, 4) ("New York", 2 PROPN).
        let candidates = vec![
            CorefDocMention::new(0, 5, 7).unwrap(),
            CorefDocMention::new(0, 2, 4).unwrap(),
            CorefDocMention::new(0, 0, 1).unwrap(),
        ];
        assert_eq!(select_representative_mention(&doc, &candidates), Some(1));
    }

    #[test]
    fn coref_model_dual_paths_training_three_format_parity_and_validation() {
        let dev = ComputeDevice::cpu();
        let hf_dir = temp_dir("hf");
        write_tiny_hf_dir(&hf_dir);

        let embedder = load_transformer_embedder(&hf_dir, None, &dev).unwrap();
        let tokenizer =
            Arc::new(HfSubwordTokenizer::from_file(hf_dir.join("tokenizer.json")).unwrap());
        let cfg = tiny_coref_config(&hf_dir);

        // Invalid config fails cleanly with E406.
        let mut bad_cfg = cfg.clone();
        bad_cfg.bert_window_size = 2;
        assert_eq!(bad_cfg.validate().unwrap_err().code(), "E406");

        let mut rng = DeterministicRng::from_u64(19);
        let model_tok = CorefModel::new(
            cfg.clone(),
            Arc::clone(&embedder),
            Some(Arc::clone(&tokenizer)),
            dev.clone(),
            &mut rng,
        )
        .unwrap();

        // Empty document returns empty clusters without error.
        let empty_in = CorefDocInput::from_sentences("empty", &[], None);
        let empty_out = model_tok.forward(&empty_in).unwrap();
        assert!(empty_out.word_clusters.is_empty());
        assert!(empty_out.span_clusters.is_empty());

        let doc_in = CorefDocInput::from_sentences(
            "wb_doc_1",
            &[
                vec!["Alice".into(), "met".into(), "Bob".into(), "walking".into()],
                vec!["She".into(), "smiled".into(), "He".into(), "waved".into()],
            ],
            Some(&[Some("spk_a".into()), Some("spk_b".into())]),
        );
        let gold = CorefGoldAnnotation {
            word_clusters: vec![vec![0, 4], vec![2, 6]],
            head2span: vec![(0, 0, 1), (2, 2, 3), (4, 4, 5), (6, 6, 7)],
            is_zero: Some(vec![false, false, true, false]),
        };

        // Training forward_loss + backward() + Adam 1-step updates trainable parameters across submodules.
        let before_params: BTreeMap<String, Vec<f32>> = model_tok
            .param_store()
            .trainable_params()
            .unwrap()
            .into_iter()
            .map(|(k, p)| (k, p.as_eval_tensor().to_vec_f32().unwrap()))
            .collect();

        let loss = model_tok
            .forward_loss(&doc_in, &gold, 4.0, &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut optim = Adam::new(1e-2).unwrap();
        optim.step(model_tok.param_store(), &grads).unwrap();

        let changed_prefixes: std::collections::BTreeSet<String> = model_tok
            .param_store()
            .trainable_params()
            .unwrap()
            .into_iter()
            .filter_map(|(k, p)| {
                let after = p.as_eval_tensor().to_vec_f32().unwrap();
                let before = before_params.get(&k)?;
                if before
                    .iter()
                    .zip(after.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-12)
                {
                    Some(k.split('.').next().unwrap_or("").to_string())
                } else {
                    None
                }
            })
            .collect();
        for expected in [
            "we",
            "rough_scorer",
            "pw",
            "a_scorer",
            "sp",
            "zeros_predictor",
        ] {
            assert!(
                changed_prefixes.contains(expected),
                "expected submodule '{expected}' to update after Adam step; updated={changed_prefixes:?}"
            );
        }

        // Verify Path B (tokenizer-free embed_sentences fallback) produces valid output.
        let mut rng_notok = DeterministicRng::from_u64(19);
        let model_notok = CorefModel::new(
            cfg.clone(),
            Arc::clone(&embedder),
            None,
            dev.clone(),
            &mut rng_notok,
        )
        .unwrap();
        let out_notok = model_notok.forward(&doc_in).unwrap();
        assert!(out_notok.coref_scores.is_some());

        // 3-format checkpoint round-trip + ParityReport (bundle, ZIP .pt, legacy .pt).
        let out_ref = model_tok.forward(&doc_in).unwrap();
        let ref_scores = out_ref.coref_scores.as_ref().unwrap();
        let ref_zeros = out_ref.zero_scores.as_ref().unwrap();

        let bundle_dir = temp_dir("bundle");
        model_tok.save_bundle(&bundle_dir).unwrap();
        assert_eq!(
            detect_checkpoint_format(&bundle_dir).unwrap(),
            CheckpointFormat::SafetensorsBundle
        );

        let ckpt = model_tok.to_checkpoint().unwrap();
        let mut top_meta = BTreeMap::new();
        top_meta.insert(
            "config".to_string(),
            CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        top_meta.insert("epochs_trained".to_string(), CheckpointValue::Int(3));

        let pt_dir = temp_dir("pt");
        let zip_pt = pt_dir.join("coref_zip.pt");
        write_zip_pt(&zip_pt, "model", &ckpt.tensors, &top_meta);
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );

        let legacy_pt = pt_dir.join("coref_legacy.pt");
        write_legacy_pt(&legacy_pt, "model", &ckpt.tensors, &top_meta);
        assert_eq!(
            detect_checkpoint_format(&legacy_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        let load_opts = CheckpointLoadOptions::new().with_device(dev.clone());
        for (label, path) in [
            ("bundle", bundle_dir.as_path()),
            ("zip_pt", zip_pt.as_path()),
            ("legacy_pt", legacy_pt.as_path()),
        ] {
            let reloaded = CorefModel::load(
                path,
                dev.clone(),
                &load_opts,
                Arc::clone(&embedder),
                Some(Arc::clone(&tokenizer)),
            )
            .unwrap();
            let out_re = reloaded.forward(&doc_in).unwrap();
            assert_eq!(out_re.word_clusters, out_ref.word_clusters, "{label}");
            assert_eq!(out_re.span_clusters, out_ref.span_clusters, "{label}");

            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    format!("coref_scores_{label}"),
                    ref_scores,
                    out_re.coref_scores.as_ref().unwrap(),
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            if ref_zeros.elem_count() > 0 {
                report.insert(
                    compare_tensor(
                        format!("coref_zeros_{label}"),
                        ref_zeros,
                        out_re.zero_scores.as_ref().unwrap(),
                        Tolerance::forward_f32(),
                    )
                    .unwrap(),
                );
            }
            assert!(report.all_passed(), "{label} parity failed: {report:?}");
        }

        // CorefProcessorFactory metadata, empty_words immutability, and bulk_process document isolation.
        assert_eq!(
            CorefProcessorFactory
                .requires(&ProcessorConfig::new("coref"))
                .unwrap(),
            vec![Requirement::from(ProcessorName::Tokenize)]
        );
        assert_eq!(
            CorefProcessorFactory
                .provides(&ProcessorConfig::new("coref"))
                .unwrap(),
            vec![Requirement::from(ProcessorName::Coref)]
        );

        let pcfg = ProcessorConfig::new("coref")
            .with_model_path(&bundle_dir)
            .with_option("bert_model_path", hf_dir.to_string_lossy().as_ref())
            .with_option("batch_size", 2i64)
            .with_option("singletons", true);
        let ctx = ProcessorContext::new("en");
        let proc = CorefProcessorFactory.build(&pcfg, &ctx).unwrap();

        let make_doc = |words_s0: &[&str], words_s1: &[&str]| -> Document {
            let mut s0 = Sentence::new(
                words_s0
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        let mut word = Word::new(WordId::Single((i + 1) as u32), *w);
                        if *w == "Alice" || *w == "Bob" {
                            word.set_upos(Some("PROPN".into()));
                        }
                        Token::from_word(word).unwrap()
                    })
                    .collect(),
            );
            // Attach an Enhanced UD empty node to prove empty_words is untouched.
            s0.empty_words_mut()
                .push(Word::new(WordId::Empty { major: 1, minor: 1 }, "_"));
            let s1 = Sentence::new(
                words_s1
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        Token::from_word(Word::new(WordId::Single((i + 1) as u32), *w)).unwrap()
                    })
                    .collect(),
            );
            Document::new(vec![s0, s1])
        };

        let mut d1 = make_doc(&["Alice", "met", "Bob"], &["She", "smiled"]);
        let mut d2 = make_doc(&["New", "York", "city"], &["It", "shines"]);
        let empty_before_d1 = d1.sentences()[0].empty_words().to_vec();
        let empty_before_d2 = d2.sentences()[0].empty_words().to_vec();

        let mut docs = vec![d1.clone(), d2.clone()];
        proc.bulk_process(&mut docs).unwrap();
        proc.process(&mut d1).unwrap();
        proc.process(&mut d2).unwrap();

        // Bulk processing is strictly isolated per document and matches individual process() exactly.
        assert_eq!(docs[0].coref(), d1.coref());
        assert_eq!(docs[1].coref(), d2.coref());
        assert_eq!(
            docs[0].sentences()[0].empty_words(),
            empty_before_d1.as_slice()
        );
        assert_eq!(
            docs[1].sentences()[0].empty_words(),
            empty_before_d2.as_slice()
        );

        // Every mention in every chain is a regular CorefWordIndex::Word with synchronized Word::coref_chains().
        for doc in &docs {
            for chain in doc.coref() {
                assert!(!chain.mentions().is_empty());
                for mention in chain.mentions() {
                    assert!(!mention.is_zero_anaphora());
                }
            }
        }

        // Empty document processed via CorefProcessor succeeds cleanly with 0 chains.
        let mut empty_doc = Document::new(Vec::new());
        proc.process(&mut empty_doc).unwrap();
        assert!(empty_doc.coref().is_empty());

        let _ = std::fs::remove_dir_all(&hf_dir);
        let _ = std::fs::remove_dir_all(&bundle_dir);
        let _ = std::fs::remove_dir_all(&pt_dir);
    }
}
