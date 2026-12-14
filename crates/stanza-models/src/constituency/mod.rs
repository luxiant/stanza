//! Transition-based neural constituency parser, tree binarization utilities, and
//! [`TreeEmbedding`] representation extractor.

pub mod model;
pub mod processor;
pub mod transition;
pub mod tree_embedding;
pub mod tree_ops;

pub use model::{
    ConstituencyComposition, ConstituencyConfig, ConstituencyEnsemble, ConstituencyModel,
    ConstituencyVocabs, ParseResult, ScoredTree, SentenceBoundary, StackHistory,
};
pub use processor::{
    ConstituencyProcessor, ConstituencyProcessorFactory, DEFAULT_CONSTITUENCY_BATCH_SIZE,
};
pub use transition::{
    DEFAULT_UNARY_LIMIT, ParserState, StackItem, Transition, TransitionScheme,
    build_transition_sequence, collect_open_nodes, too_many_unary_nodes,
};
pub use tree_embedding::{TreeEmbedding, TreeEmbeddingConfig};
pub use tree_ops::{
    BinarizeDirection, BinarizeOptions, DEFAULT_UNARY_JOINER, DEFAULT_VIRTUAL_NODE_PREFIX,
    binarize, binarize_with_options, collapse_unary, debinarize, debinarize_with_options,
    uncollapse_unary,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::vocab::Vocab;
    use stanza_resf_doc::{Document, Sentence, Token, Tree, Word, WordId};
    use stanza_resf_nn::{
        Adam, CheckpointLoadOptions, ComputeDevice, DType, DeterministicRng, ExecutionMode,
        Optimizer, ParityReport, Pretrain, Tensor, Tolerance, compare_tensor,
    };
    use stanza_resf_pipeline::{ProcessorConfig, ProcessorContext, ProcessorFactory};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_constituency_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn constituency_types_are_send_and_sync() {
        assert_send_sync::<BinarizeDirection>();
        assert_send_sync::<BinarizeOptions>();
        assert_send_sync::<TransitionScheme>();
        assert_send_sync::<Transition>();
        assert_send_sync::<StackItem>();
        assert_send_sync::<ParserState>();
        assert_send_sync::<SentenceBoundary>();
        assert_send_sync::<StackHistory>();
        assert_send_sync::<ConstituencyComposition>();
        assert_send_sync::<ConstituencyConfig>();
        assert_send_sync::<ConstituencyVocabs>();
        assert_send_sync::<ScoredTree>();
        assert_send_sync::<ParseResult>();
        assert_send_sync::<ConstituencyModel>();
        assert_send_sync::<ConstituencyEnsemble>();
        assert_send_sync::<ConstituencyProcessor>();
        assert_send_sync::<ConstituencyProcessorFactory>();
        assert_send_sync::<TreeEmbeddingConfig>();
        assert_send_sync::<TreeEmbedding>();
    }

    fn sample_trees() -> Vec<Tree> {
        vec![
            Tree::from_ptb_str(
                "(ROOT (S (NP (DT The) (JJ big) (NN cat)) (VP (VBZ sleeps) (ADVP (RB quietly))) (. .)))",
            )
            .unwrap(),
            Tree::from_ptb_str("(ROOT (S (NP (NNP Alice)) (VP (VBD ran)) (. .)))").unwrap(),
            Tree::from_ptb_str("(ROOT (INTJ (UH Hello)))").unwrap(),
        ]
    }

    fn make_pretrain(dev: &ComputeDevice) -> Arc<Pretrain> {
        let vocab = Vocab::from_units(
            [
                "The", "big", "cat", "sleeps", "quietly", ".", "Alice", "ran", "Hello",
            ],
            "en",
            false,
        );
        let mat = Tensor::ones([vocab.len(), 6], DType::F32, dev).unwrap();
        Arc::new(Pretrain::from_parts(vocab, mat).unwrap())
    }

    fn tiny_config(comp: ConstituencyComposition) -> ConstituencyConfig {
        let mut cfg = ConstituencyConfig::new();
        cfg.hidden_size = 8;
        cfg.transition_embedding_dim = 4;
        cfg.transition_hidden_size = 6;
        cfg.tag_embedding_dim = 4;
        cfg.delta_embedding_dim = 4;
        cfg.num_lstm_layers = 1;
        cfg.num_tree_lstm_layers = if comp.is_tree_lstm() { 2 } else { 1 };
        cfg.num_output_layers = 2;
        cfg.constituency_composition = comp;
        cfg.word_dropout = 0.0;
        cfg.predict_dropout = 0.0;
        cfg.lstm_input_dropout = 0.0;
        cfg.lstm_layer_dropout = 0.0;
        cfg
    }

    #[test]
    fn binarize_debinarize_roundtrip_single_word_nary_and_chained_unary() {
        let nary = Tree::from_ptb_str(
            "(ROOT (S (NP (DT The) (JJ very) (JJ big) (NN cat)) (VP (VBZ sits) (PP (IN on) (NP (DT the) (NN mat))) (ADVP (RB now))) (. .)))",
        )
        .unwrap();
        let single_word = Tree::from_ptb_str("(ROOT (INTJ (UH Hello)))").unwrap();
        let chained = Tree::from_ptb_str("(ROOT (S (NP (NML (NN cat)))))").unwrap();

        for tree in [&nary, &single_word, &chained] {
            // Default right-branching
            let bin_r = binarize(tree);
            bin_r.visit_preorder(|n| assert!(n.children().len() <= 2));
            assert_eq!(bin_r.label(), tree.label());
            assert_eq!(&debinarize(&bin_r), tree);

            // Left-branching
            let left_opts = BinarizeOptions::new().with_direction(BinarizeDirection::Left);
            let bin_l = binarize_with_options(tree, &left_opts).unwrap();
            bin_l.visit_preorder(|n| assert!(n.children().len() <= 2));
            assert_eq!(debinarize_with_options(&bin_l, &left_opts).unwrap(), *tree);

            // Unary collapsing + binarization
            let unary_opts = BinarizeOptions::new().with_collapse_unary(true);
            let bin_u = binarize_with_options(tree, &unary_opts).unwrap();
            assert_eq!(bin_u.label(), tree.label());
            assert_eq!(debinarize_with_options(&bin_u, &unary_opts).unwrap(), *tree);
        }

        // Verify chained unary actually collapses and restores.
        let collapsed = collapse_unary(&chained, "+").unwrap();
        assert_eq!(collapsed.label(), "ROOT");
        assert_eq!(collapsed.children()[0].label(), "S+NP+NML");
        assert_eq!(uncollapse_unary(&collapsed, "+").unwrap(), chained);
    }

    #[test]
    fn parser_state_all_six_schemes_roundtrip_and_rejects_illegal_or_incomplete_with_e406() {
        let trees = sample_trees();
        let schemes = [
            TransitionScheme::TopDown,
            TransitionScheme::TopDownCompound,
            TransitionScheme::TopDownUnary,
            TransitionScheme::InOrder,
            TransitionScheme::InOrderCompound,
            TransitionScheme::InOrderUnary,
        ];

        for scheme in schemes {
            for tree in &trees {
                let seq = build_transition_sequence(tree, scheme, false).unwrap();
                let preterms: Vec<Tree> = tree.preterminals().into_iter().cloned().collect();
                let mut state = ParserState::new(
                    preterms,
                    scheme,
                    vec!["ROOT".to_string()],
                    DEFAULT_UNARY_LIMIT,
                    false,
                )
                .unwrap();

                // Incomplete finish must fail with E406.
                assert_eq!(state.finish().unwrap_err().code(), "E406");

                for trans in &seq {
                    // Verify repr roundtrip on every emitted transition.
                    let reparsed = Transition::from_repr(&trans.to_repr()).unwrap();
                    assert_eq!(&reparsed, trans);

                    assert!(
                        state.is_legal(trans),
                        "gold transition {trans} was illegal under {:?}",
                        scheme
                    );
                    state = state.apply(trans).unwrap();
                }
                assert!(state.is_finished());
                assert_eq!(state.finish().unwrap(), *tree);
            }
        }

        // Illegal transition (CloseConstituent on initial empty state) must fail with E406.
        let init = ParserState::from_tagged_words(
            &[("cat".to_string(), "NN".to_string())],
            TransitionScheme::InOrder,
            vec!["ROOT".to_string()],
            DEFAULT_UNARY_LIMIT,
            false,
        )
        .unwrap();
        let candidates = vec![
            Transition::Shift,
            Transition::CloseConstituent,
            Transition::open("NP"),
        ];
        let legal = init.legal_transitions(&candidates);
        assert_eq!(legal, vec![&Transition::Shift]);
        assert_eq!(
            init.apply(&Transition::CloseConstituent)
                .unwrap_err()
                .code(),
            "E406"
        );
    }

    #[test]
    fn constituency_model_training_checkpoint_parity_ensemble_and_processor() {
        let dev = ComputeDevice::cpu();
        let pretrain = make_pretrain(&dev);
        let trees = sample_trees();
        let cfg = tiny_config(ConstituencyComposition::Max);
        let vocabs = ConstituencyVocabs::from_trees(&trees, cfg.transition_scheme, false).unwrap();

        let mut rng = DeterministicRng::from_u64(42);
        let model = ConstituencyModel::new(
            cfg.clone(),
            vocabs.clone(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();

        // Teacher-forcing forward_loss + backward + Adam 1-step update.
        let before = model
            .param_store()
            .get("word_to_constituent.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        let loss = model.forward_loss(&trees, &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut optim = Adam::new(1e-2).unwrap();
        optim.step(model.param_store(), &grads).unwrap();
        let after = model
            .param_store()
            .get("word_to_constituent.weight")
            .unwrap()
            .unwrap()
            .as_eval_tensor()
            .to_vec_f32()
            .unwrap();
        assert_ne!(before, after);

        // Save/load canonical safetensors bundle + ParityReport on initial step logits.
        let dir = temp_dir("single");
        model.save_bundle(&dir).unwrap();
        let reloaded = ConstituencyModel::load(
            &dir,
            dev.clone(),
            &CheckpointLoadOptions::new(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
        )
        .unwrap();

        let tagged = vec![
            vec![
                ("Alice".to_string(), "NNP".to_string()),
                ("ran".to_string(), "VBD".to_string()),
                (".".to_string(), ".".to_string()),
            ],
            vec![("Hello".to_string(), "UH".to_string())],
        ];
        let states_a = model
            .initial_states_from_tagged(&tagged, ExecutionMode::Eval, None)
            .unwrap();
        let states_b = reloaded
            .initial_states_from_tagged(&tagged, ExecutionMode::Eval, None)
            .unwrap();
        let logits_a = model
            .score_states(&states_a, ExecutionMode::Eval, None)
            .unwrap();
        let logits_b = reloaded
            .score_states(&states_b, ExecutionMode::Eval, None)
            .unwrap();
        let diff = compare_tensor(
            "constituency_logits",
            &logits_a,
            &logits_b,
            Tolerance::forward_f32(),
        )
        .unwrap();
        let mut report = ParityReport::new();
        report.insert(diff);
        assert!(report.all_passed());

        let parsed_a = model.parse_sentences(&tagged, 2).unwrap();
        let parsed_b = reloaded.parse_sentences(&tagged, 2).unwrap();
        assert_eq!(parsed_a, parsed_b);
        assert_eq!(parsed_a[0].leaf_labels(), vec!["Alice", "ran", "."]);
        assert_eq!(parsed_a[1].leaf_labels(), vec!["Hello"]);

        // PyTorch ZIP `.pt` and legacy sequential `.pt` round-trip + ParityReport.
        let ckpt = model.to_checkpoint().unwrap();
        let mut top = ckpt.metadata.extras.clone();
        top.insert(
            "config".to_string(),
            stanza_resf_nn::CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        let zip_pt = dir.join("const_zip.pt");
        let legacy_pt = dir.join("const_legacy.pt");
        crate::common::pt_test_helpers::write_zip_pt(&zip_pt, "params", &ckpt.tensors, &top);
        crate::common::pt_test_helpers::write_legacy_pt(&legacy_pt, "params", &ckpt.tensors, &top);
        assert_eq!(
            stanza_resf_nn::detect_checkpoint_format(&zip_pt).unwrap(),
            stanza_resf_nn::CheckpointFormat::PytorchZip
        );
        assert_eq!(
            stanza_resf_nn::detect_checkpoint_format(&legacy_pt).unwrap(),
            stanza_resf_nn::CheckpointFormat::PyTorchLegacy
        );
        for (label, pt_path) in [("zip_pt", &zip_pt), ("legacy_pt", &legacy_pt)] {
            let loaded_pt = ConstituencyModel::load(
                pt_path,
                dev.clone(),
                &CheckpointLoadOptions::new(),
                Arc::clone(&pretrain),
                None,
                None,
                None,
            )
            .unwrap();
            let st_pt = loaded_pt
                .initial_states_from_tagged(&tagged, ExecutionMode::Eval, None)
                .unwrap();
            let lg_pt = loaded_pt
                .score_states(&st_pt, ExecutionMode::Eval, None)
                .unwrap();
            let d = compare_tensor(label, &logits_a, &lg_pt, Tolerance::forward_f32()).unwrap();
            assert!(d.passed, "{label} parity diff failed: {d:?}");
            assert_eq!(loaded_pt.parse_sentences(&tagged, 2).unwrap(), parsed_a);
        }

        // Ensemble voting + bundle round-trip.
        let mut rng2 = DeterministicRng::from_u64(99);
        let member2 = Arc::new(
            ConstituencyModel::new(
                cfg,
                vocabs,
                Arc::clone(&pretrain),
                None,
                None,
                None,
                dev.clone(),
                &mut rng2,
            )
            .unwrap(),
        );
        let ws = Tensor::full(0.25, [2, model.transitions().len()], DType::F32, &dev).unwrap();
        let ensemble =
            ConstituencyEnsemble::from_models(vec![Arc::new(reloaded), member2], Some(ws)).unwrap();
        let ens_dir = temp_dir("ensemble");
        ensemble.save_bundle(&ens_dir).unwrap();
        let ens_reloaded = ConstituencyEnsemble::load_bundle(
            &ens_dir,
            dev.clone(),
            &CheckpointLoadOptions::new(),
            Arc::clone(&pretrain),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            ensemble.parse_sentences(&tagged, 2).unwrap(),
            ens_reloaded.parse_sentences(&tagged, 2).unwrap()
        );

        // ConstituencyProcessorFactory conditional requires + `# constituency` sync + empty_words preservation.
        let default_req = ConstituencyProcessorFactory
            .requires(&ProcessorConfig::new("constituency"))
            .unwrap();
        assert_eq!(default_req.len(), 2);
        let pretagged_req = ConstituencyProcessorFactory
            .requires(&ProcessorConfig::new("constituency").with_option("pretagged", true))
            .unwrap();
        assert!(pretagged_req.is_empty());

        let pt_dir = temp_dir("pretrain");
        let pt_file = pt_dir.join("en.pretrain.safetensors");
        pretrain.save_safetensors(&pt_file).unwrap();
        let pcfg = ProcessorConfig::new("constituency")
            .with_model_path(&ens_dir)
            .with_option("pretrain_path", pt_file.to_string_lossy().as_ref());
        let ctx = ProcessorContext::new("en");
        let proc = ConstituencyProcessorFactory.build(&pcfg, &ctx).unwrap();

        let mut w1 = Word::new(WordId::Single(1), "Alice");
        w1.set_upos(Some("NNP".to_string()));
        let mut w2 = Word::new(WordId::Single(2), "ran");
        w2.set_upos(Some("VBD".to_string()));
        let mut w3 = Word::new(WordId::Single(3), ".");
        w3.set_upos(Some(".".to_string()));
        let empty = Word::new(WordId::empty(1, 1).unwrap(), "elided");
        let sent = Sentence::with_empty_words(
            vec![
                Token::from_word(w1).unwrap(),
                Token::from_word(w2).unwrap(),
                Token::from_word(w3).unwrap(),
            ],
            vec![empty.clone()],
        )
        .unwrap();
        let mut doc = Document::with_text(vec![sent], "Alice ran .");
        proc.process(&mut doc).unwrap();
        assert!(doc.sentences()[0].constituency().is_some());
        assert!(doc.sentences()[0].has_comment("constituency"));
        assert_eq!(doc.sentences()[0].empty_words(), &[empty]);

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&ens_dir);
        let _ = std::fs::remove_dir_all(&pt_dir);
    }

    #[test]
    fn constituency_rejects_experimental_options_and_pt_ensemble_list_with_e406() {
        let mut cfg_attn = tiny_config(ConstituencyComposition::Max);
        cfg_attn.transition_stack = StackHistory::Attn;
        assert_eq!(cfg_attn.validate().unwrap_err().code(), "E406");

        let mut cfg_pattn = tiny_config(ConstituencyComposition::Max);
        cfg_pattn.pattn_num_layers = 2;
        cfg_pattn.pattn_num_heads = 2;
        assert_eq!(cfg_pattn.validate().unwrap_err().code(), "E406");

        let mut cfg_rattn = tiny_config(ConstituencyComposition::Max);
        cfg_rattn.use_rattn = true;
        assert_eq!(cfg_rattn.validate().unwrap_err().code(), "E406");

        let mut cfg_maxout = tiny_config(ConstituencyComposition::Max);
        cfg_maxout.maxout_k = Some(2);
        assert_eq!(cfg_maxout.validate().unwrap_err().code(), "E406");

        let cfg_bigram = tiny_config(ConstituencyComposition::Bigram);
        assert_eq!(cfg_bigram.validate().unwrap_err().code(), "E406");

        // Simulated `.pt` ensemble with model_type == ENSEMBLE and no extracted models.0.* tensors.
        let dev = ComputeDevice::cpu();
        let pretrain = make_pretrain(&dev);
        let mut meta = stanza_resf_nn::CheckpointMetadata::new();
        meta.extras.insert(
            "model_type".to_string(),
            stanza_resf_nn::CheckpointValue::String("ENSEMBLE".to_string()),
        );
        let fake_pt_ens =
            stanza_resf_nn::Checkpoint::new(stanza_resf_nn::CheckpointFormat::PytorchZip)
                .with_metadata(meta);
        assert_eq!(
            ConstituencyModel::from_checkpoint(
                &fake_pt_ens,
                dev.clone(),
                Arc::clone(&pretrain),
                None,
                None,
                None,
                None,
            )
            .unwrap_err()
            .code(),
            "E406"
        );
        assert_eq!(
            ConstituencyEnsemble::from_checkpoint(&fake_pt_ens, dev, pretrain, None, None, None)
                .unwrap_err()
                .code(),
            "E406"
        );
    }

    #[test]
    fn tree_embedding_covers_all_four_config_flags_and_compositions() {
        let dev = ComputeDevice::cpu();
        let pretrain = make_pretrain(&dev);
        let trees = sample_trees();

        // Exercise BiLstm, BiLstmMax, UntiedMax, TreeLstm, TreeLstmCx compositions.
        for comp in [
            ConstituencyComposition::BiLstm,
            ConstituencyComposition::BiLstmMax,
            ConstituencyComposition::UntiedMax,
            ConstituencyComposition::TreeLstm,
            ConstituencyComposition::TreeLstmCx,
        ] {
            let cfg = tiny_config(comp);
            let vocabs =
                ConstituencyVocabs::from_trees(&trees, cfg.transition_scheme, false).unwrap();
            let mut rng = DeterministicRng::from_u64(7);
            let m = ConstituencyModel::new(
                cfg,
                vocabs,
                Arc::clone(&pretrain),
                None,
                None,
                None,
                dev.clone(),
                &mut rng,
            )
            .unwrap();
            let loss = m.forward_loss(&trees[..2], &mut rng).unwrap();
            assert!(loss.to_scalar_f32().unwrap().is_finite());
        }

        // Exercise TreeEmbedding across all 4 configuration flags.
        let cfg = tiny_config(ConstituencyComposition::Max);
        let vocabs = ConstituencyVocabs::from_trees(&trees, cfg.transition_scheme, false).unwrap();
        let mut rng = DeterministicRng::from_u64(19);
        let parser = Arc::new(
            ConstituencyModel::new(cfg, vocabs, pretrain, None, None, None, dev, &mut rng).unwrap(),
        );

        for all_words in [false, true] {
            for node_attn in [false, true] {
                for top_layer in [false, true] {
                    let te_cfg = TreeEmbeddingConfig {
                        all_words,
                        backprop: false,
                        node_attn,
                        top_layer,
                    };
                    let te = TreeEmbedding::new(Arc::clone(&parser), te_cfg, &mut rng).unwrap();
                    let embs = te.embed_trees(&trees, ExecutionMode::Eval, None).unwrap();
                    assert_eq!(embs.len(), trees.len());
                    for (e, tree) in embs.iter().zip(trees.iter()) {
                        let expected_rows = if all_words { tree.num_leaves() + 2 } else { 1 };
                        assert_eq!(e.dims(), vec![expected_rows, te.output_size()]);
                        assert!(e.is_all_finite().unwrap());
                    }
                }
            }
        }
    }
}
