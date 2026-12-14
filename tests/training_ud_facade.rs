//! End-to-end vertical facade integration tests for layer-8 stage-2 (`training-2`).
//!
//! Exercises the top-level `stanza_resf::` surface (`stanza_resf::training` 8-module crate + 16 newly
//! re-exported `training-2` root symbols, 32 layer-8 root symbols total) across:
//! 1. Static compile-time `Send + Sync` assertions for all 16 newly exposed root symbols.
//! 2. Full offline vertical UD training-to-inference round-trip strictly through `stanza_resf::`:
//!    - `build_pretrain_from_text` -> canonical `safetensors` `Pretrain` bundle
//!    - Forward & backward `CharLmTrainer` -> `best/` `CharLm` bundles
//!    - Core UD 5 trainers (`TokenizerTrainer`, `MwtTrainer`, `PosTrainer`, `LemmaTrainer` +
//!      `LemmaClassifierTrainer` + `attach_contextual_classifiers`, `DepparseTrainer`), including
//!      interrupt/resume trajectory verification and CoNLL-18 evaluation
//!    - Direct loading of all produced `best/` bundles into `stanza_resf::Pipeline`
//!      (`default_pipeline_options` / `default_registry()`) without any conversion step
//!    - Raw text -> full UD CoNLL-U (`CoNLL::doc2conll_text`), asserting layer-2
//!      `validate_conllu_str` passes with 0 errors and `FoundationCache` shares `Pretrain`
//!      and both `CharLm` models across `pos` and `depparse` without duplicate loading.
//! 3. `E511` dataset error boundary verification via top-level `stanza_resf::` APIs.

// DD:DQ-5 — Exercises flat top-level stanza_resf:: root re-exports without any prelude module.
// DD:DQ-218 — Verifies Pretrain vector conversion and E511 validation through top-level APIs.
// DD:DQ-225 — Verifies stage-2 layer-8 root facade re-exports (16 new symbols, 32 total).
// DD:DQ-226 — Vertical offline E2E test from synthetic corpus training to Pipeline UD inference and Level-2 validation.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stanza_resf::models::foundation_cache_from_context;
use stanza_resf::nn::CharLmDirection;
use stanza_resf::training::engine::CheckpointingStrategy;
use stanza_resf::training::eval::evaluate_documents;
use stanza_resf::training::prep::{extract_text_from_document, load_conllu_corpus_str};
use stanza_resf::training::trainers::{
    LrScheduleConfig, OptimizerConfig, attach_contextual_classifiers,
};
use stanza_resf::{
    CharLm, CharLmTrainer, CharLmTrainerConfig, CheckpointLoadOptions, CoNLL, ComputeDevice,
    DepparseTrainer, DepparseTrainerConfig, DeviceSpec, Document, LemmaClassifierTrainer,
    LemmaClassifierTrainerConfig, LemmaTrainer, LemmaTrainerConfig, MwtTrainer, MwtTrainerConfig,
    Pipeline, PosTrainer, PosTrainerConfig, Pretrain, PretrainBuildConfig, ProcessorSpec,
    TokenizerTrainer, TokenizerTrainerConfig, TrainingConfig, build_pretrain_from_text,
    default_pipeline_options, validate_conllu_str,
};

static UD_FACADE_TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = UD_FACADE_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "stanza-resf-training-ud-facade-{label}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn assert_send_sync<T: Send + Sync>() {}

const SYNTHETIC_UD_CORPUS: &str = "\
# text = The cat cannot sit.
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\tcat\tcat\tNOUN\tNN\tNumber=Sing\t5\tnsubj\t_\t_
3-4\tcannot\t_\t_\t_\t_\t_\t_\t_\t_
3\tcan\tcan\tAUX\tMD\tVerbForm=Fin\t5\taux\t_\t_
4\tnot\tnot\tPART\tRB\tPolarity=Neg\t5\tadvmod\t_\t_
5\tsit\tsit\tVERB\tVB\tVerbForm=Inf\t0\troot\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t5\tpunct\t_\t_

# text = The dog saw a saw.
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\tsaw\tsee\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t_\t_
4\ta\ta\tDET\tDT\tDefinite=Ind|PronType=Art\t5\tdet\t_\t_
5\tsaw\tsaw\tNOUN\tNN\tNumber=Sing\t3\tobj\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# text = The bird don't fly.
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\tbird\tbird\tNOUN\tNN\tNumber=Sing\t5\tnsubj\t_\t_
3-4\tdon't\t_\t_\t_\t_\t_\t_\t_\t_
3\tdo\tdo\tAUX\tVBP\tMood=Ind|Tense=Pres|VerbForm=Fin\t5\taux\t_\t_
4\tnot\tnot\tPART\tRB\tPolarity=Neg\t5\tadvmod\t_\t_
5\tfly\tfly\tVERB\tVB\tVerbForm=Inf\t0\troot\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t5\tpunct\t_\t_

# text = A cat saw a dog.
1\tA\ta\tDET\tDT\tDefinite=Ind|PronType=Art\t2\tdet\t_\t_
2\tcat\tcat\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\tsaw\tsee\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t_\t_
4\ta\ta\tDET\tDT\tDefinite=Ind|PronType=Art\t5\tdet\t_\t_
5\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tobj\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_
";

const SYNTHETIC_WORD_VECTORS: &str = "\
12 4
<unk> 0.1 0.1 0.1 0.1
the 1.0 0.0 0.0 0.0
a 0.9 0.1 0.0 0.0
cat 0.0 1.0 0.0 0.0
dog 0.0 0.9 0.1 0.0
bird 0.0 0.8 0.2 0.0
can 0.0 0.0 1.0 0.0
do 0.0 0.1 0.9 0.0
not 0.0 0.0 0.8 0.2
sit 0.0 0.0 0.0 1.0
fly 0.0 0.0 0.1 0.9
saw 0.2 0.2 0.2 0.9
";

#[test]
fn training_stage2_root_reexports_are_send_and_sync() {
    assert_send_sync::<PretrainBuildConfig>();
    assert_send_sync::<CharLmTrainerConfig>();
    assert_send_sync::<CharLmTrainer>();
    assert_send_sync::<TokenizerTrainerConfig>();
    assert_send_sync::<TokenizerTrainer>();
    assert_send_sync::<MwtTrainerConfig>();
    assert_send_sync::<MwtTrainer>();
    assert_send_sync::<PosTrainerConfig>();
    assert_send_sync::<PosTrainer>();
    assert_send_sync::<LemmaTrainerConfig>();
    assert_send_sync::<LemmaTrainer>();
    assert_send_sync::<LemmaClassifierTrainerConfig>();
    assert_send_sync::<LemmaClassifierTrainer>();
    assert_send_sync::<DepparseTrainerConfig>();
    assert_send_sync::<DepparseTrainer>();
    // Confirm the 16th root symbol (`build_pretrain_from_text`) is directly accessible and Send+Sync.
    type PretrainBuilderFn =
        fn(
            PathBuf,
            Option<&std::path::Path>,
            &PretrainBuildConfig,
            &ComputeDevice,
        )
            -> stanza_resf::Result<(Pretrain, stanza_resf::training::prep::PretrainBuildReport)>;
    fn assert_fn_send_sync<F: Send + Sync>(_: F) {}
    let pretrain_builder: PretrainBuilderFn = build_pretrain_from_text;
    assert_fn_send_sync(pretrain_builder);
}

#[test]
fn vertical_ud_training_to_pipeline_inference_e2e() {
    let tmp = TempDirGuard::new("vertical_e2e");
    let root = &tmp.path;
    let cpu = ComputeDevice::cpu();

    let corpus = load_conllu_corpus_str(SYNTHETIC_UD_CORPUS, None).unwrap();
    assert_eq!(corpus.sentences().len(), 4);

    // -----------------------------------------------------------------------
    // 1. Build Pretrain safetensors bundle from text vectors
    // -----------------------------------------------------------------------
    let vec_file = root.join("vectors.txt");
    fs::write(&vec_file, SYNTHETIC_WORD_VECTORS).unwrap();
    let pretrain_dir = root.join("pretrain");
    let pt_cfg = PretrainBuildConfig::new()
        .with_l2_normalize(true)
        .with_max_vocab(Some(64));
    let (_pt_built, pt_report) =
        build_pretrain_from_text(&vec_file, Some(&pretrain_dir), &pt_cfg, &cpu).unwrap();
    assert_eq!(pt_report.emb_dim, 4);
    assert!(pt_report.vocab_size >= 15);

    let pretrain = Arc::new(Pretrain::load(&pretrain_dir, &CheckpointLoadOptions::new()).unwrap());

    // -----------------------------------------------------------------------
    // 2. Train Forward & Backward CharLm models
    // -----------------------------------------------------------------------
    let raw_corpus_text = extract_text_from_document(&corpus);
    let charlm_texts = vec![
        raw_corpus_text,
        "The cat cannot sit. The dog saw a saw.".to_string(),
    ];

    let fwd_dir = root.join("charlm_fwd");
    let fwd_cfg = CharLmTrainerConfig::new("en", CharLmDirection::Forward)
        .with_dims(8, 12)
        .with_sequence_and_batch(16, 2)
        .with_dropout(0.0, 0.0)
        .with_optimizer(OptimizerConfig::new("adam", 0.04))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(2).with_seed(11));
    let (_fwd_model, fwd_rep) = CharLmTrainer::new(fwd_cfg)
        .unwrap()
        .train(&charlm_texts, Some(&charlm_texts), Some(&fwd_dir))
        .unwrap();
    assert!(fwd_rep.best_perplexity.unwrap().is_finite());
    let fwd_best = fwd_rep.best_bundle_dir.clone().unwrap();

    let bwd_dir = root.join("charlm_bwd");
    let bwd_cfg = CharLmTrainerConfig::new("en", CharLmDirection::Backward)
        .with_dims(8, 12)
        .with_sequence_and_batch(16, 2)
        .with_dropout(0.0, 0.0)
        .with_optimizer(OptimizerConfig::new("adam", 0.04))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(2).with_seed(13));
    let (_bwd_model, bwd_rep) = CharLmTrainer::new(bwd_cfg)
        .unwrap()
        .train(&charlm_texts, Some(&charlm_texts), Some(&bwd_dir))
        .unwrap();
    assert!(bwd_rep.best_perplexity.unwrap().is_finite());
    let bwd_best = bwd_rep.best_bundle_dir.clone().unwrap();

    let fwd_charlm = Arc::new(CharLm::load(&fwd_best, &CheckpointLoadOptions::new()).unwrap());
    let bwd_charlm = Arc::new(CharLm::load(&bwd_best, &CheckpointLoadOptions::new()).unwrap());

    // -----------------------------------------------------------------------
    // 3. Train Tokenizer (with interrupt & resume verification)
    // -----------------------------------------------------------------------
    let tok_full_dir = root.join("tok_full");
    let tok_split_dir = root.join("tok_split");
    let mut tok_cfg = TokenizerTrainerConfig::new("en")
        .with_dims(8, 16)
        .with_dropouts(0.0, 0.0, 0.0)
        .with_optimizer(OptimizerConfig::new("adam", 0.05))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(4).with_seed(17))
        .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);
    tok_cfg.batch_size = 4;

    let (_tok_model, tok_rep_full) = TokenizerTrainer::new(tok_cfg.clone())
        .unwrap()
        .train(&corpus, Some(&corpus), Some(&tok_full_dir))
        .unwrap();
    assert!(tok_rep_full.best_score.is_some());
    assert!(
        tok_rep_full.training.history[3].train_loss < tok_rep_full.training.history[0].train_loss,
        "tokenizer train loss should decrease"
    );

    // Interrupt at epoch 2 and resume through epoch 4 -> bit-exact trajectory.
    let mut tok_p1 = tok_cfg.clone();
    tok_p1.training.max_epochs = 2;
    TokenizerTrainer::new(tok_p1)
        .unwrap()
        .train(&corpus, Some(&corpus), Some(&tok_split_dir))
        .unwrap();
    let tok_snap2 = tok_split_dir.join("checkpoints").join("epoch_000002");
    let (_tok_resumed, tok_rep_resumed) = TokenizerTrainer::new(tok_cfg)
        .unwrap()
        .train_or_resume(
            &corpus,
            Some(&corpus),
            Some(&tok_split_dir),
            Some(&tok_snap2),
        )
        .unwrap();
    assert_eq!(tok_rep_resumed.training.history.len(), 2);
    for (idx, (full_ep, res_ep)) in tok_rep_full.training.history[2..]
        .iter()
        .zip(tok_rep_resumed.training.history.iter())
        .enumerate()
    {
        assert_eq!(
            full_ep.train_loss.to_bits(),
            res_ep.train_loss.to_bits(),
            "tokenizer resume mismatch at resumed epoch {}",
            idx + 3
        );
    }
    let tok_best = tok_rep_full.best_bundle_dir.clone().unwrap();

    // -----------------------------------------------------------------------
    // 4. Train MWT Expander
    // -----------------------------------------------------------------------
    let mwt_dir = root.join("mwt");
    let mwt_cfg = MwtTrainerConfig::new("en")
        .with_dims(8, 12)
        .with_dropouts(0.0, 0.0)
        .with_batch_size(2)
        .with_optimizer(OptimizerConfig::new("adam", 0.05))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(3).with_seed(19));
    let (_mwt_model, mwt_rep) = MwtTrainer::new(mwt_cfg)
        .unwrap()
        .train(&corpus, Some(&corpus), Some(&mwt_dir))
        .unwrap();
    assert!(mwt_rep.best_words_f1.is_some());
    assert!(mwt_rep.best_mwt_accuracy.is_some());
    let mwt_best = mwt_rep.best_bundle_dir.clone().unwrap();

    // -----------------------------------------------------------------------
    // 5. Train POS Tagger (shared Pretrain + fwd/bwd CharLm, with resume)
    // -----------------------------------------------------------------------
    let pos_full_dir = root.join("pos_full");
    let pos_split_dir = root.join("pos_split");
    let pos_cfg = PosTrainerConfig::new("en")
        .with_dims(8, 12, 1, 10, 8)
        .with_char_config(true, 6, 8, 8)
        .with_dropouts(0.0, 0.0, 0.0)
        .with_batch_size(2, 0)
        .with_optimizer(OptimizerConfig::new("adam", 0.05))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(4).with_seed(23))
        .with_checkpoint_strategy(CheckpointingStrategy::KeepAll);

    let (_pos_model, pos_rep_full) = PosTrainer::new(pos_cfg.clone())
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .with_charlms(Arc::clone(&fwd_charlm), Arc::clone(&bwd_charlm))
        .train(&corpus, Some(&corpus), Some(&pos_full_dir))
        .unwrap();
    assert!(pos_rep_full.best_score.is_some());
    assert!(
        pos_rep_full.training.history[3].train_loss < pos_rep_full.training.history[0].train_loss,
        "pos train loss should decrease"
    );

    let mut pos_p1 = pos_cfg.clone();
    pos_p1.training.max_epochs = 2;
    PosTrainer::new(pos_p1)
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .with_charlms(Arc::clone(&fwd_charlm), Arc::clone(&bwd_charlm))
        .train(&corpus, Some(&corpus), Some(&pos_split_dir))
        .unwrap();
    let pos_snap2 = pos_split_dir.join("checkpoints").join("epoch_000002");
    let (_pos_resumed, pos_rep_resumed) = PosTrainer::new(pos_cfg)
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .with_charlms(Arc::clone(&fwd_charlm), Arc::clone(&bwd_charlm))
        .train_or_resume(
            &corpus,
            Some(&corpus),
            Some(&pos_split_dir),
            Some(&pos_snap2),
        )
        .unwrap();
    assert_eq!(pos_rep_resumed.training.history.len(), 2);
    for (idx, (full_ep, res_ep)) in pos_rep_full.training.history[2..]
        .iter()
        .zip(pos_rep_resumed.training.history.iter())
        .enumerate()
    {
        assert_eq!(
            full_ep.train_loss.to_bits(),
            res_ep.train_loss.to_bits(),
            "pos resume mismatch at resumed epoch {}",
            idx + 3
        );
    }
    let pos_best = pos_rep_full.best_bundle_dir.clone().unwrap();

    // -----------------------------------------------------------------------
    // 6. Train Lemma + Contextual LemmaClassifier and merge into Lemma bundle
    // -----------------------------------------------------------------------
    let lemma_dir = root.join("lemma");
    let lemma_cfg = LemmaTrainerConfig::new("en")
        .with_dims(8, 12)
        .with_dropouts(0.0, 0.0, 0.0)
        .with_batch_size(4)
        .with_optimizer(OptimizerConfig::new("adam", 0.04))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(3).with_seed(29));
    let (lemma_model, lemma_rep) = LemmaTrainer::new(lemma_cfg)
        .unwrap()
        .train(&corpus, Some(&corpus), Some(&lemma_dir))
        .unwrap();
    assert!(lemma_rep.best_lemmas_f1.is_some());
    assert!(lemma_rep.best_lemma_accuracy.is_some());

    let clf_dir = root.join("lemma_clf");
    let clf_cfg = LemmaClassifierTrainerConfig::lstm(12)
        .with_mlp_hidden_dim(8)
        .with_upos(6, 0.0)
        .with_weighted_loss(true)
        .with_batch_size(2)
        .with_optimizer(OptimizerConfig::new("adam", 0.05))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(3).with_seed(31));
    let target_words: BTreeSet<String> = ["saw".to_string()].into_iter().collect();
    let target_upos: BTreeSet<String> = ["NOUN".to_string(), "VERB".to_string()]
        .into_iter()
        .collect();
    let (clf_model, clf_rep) = LemmaClassifierTrainer::new(clf_cfg)
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .train_from_document(
            &corpus,
            Some(&corpus),
            &target_words,
            &target_upos,
            Some(&clf_dir),
        )
        .unwrap();
    assert!(clf_rep.best_weighted_f1.is_some());

    let merged_lemma_dir = root.join("lemma_merged");
    let _merged_lemma = attach_contextual_classifiers(
        &lemma_model,
        vec![Arc::new(clf_model)],
        Some(&merged_lemma_dir),
    )
    .unwrap();

    // -----------------------------------------------------------------------
    // 7. Train Depparse (shared Pretrain + fwd/bwd CharLm)
    // -----------------------------------------------------------------------
    let dep_dir = root.join("depparse");
    let dep_cfg = DepparseTrainerConfig::new("en")
        .with_dims(8, 6, 12, 1, 10)
        .with_char_config(true, 6, 8, 8)
        .with_aux_losses(true, true)
        .with_dropouts(0.0, 0.0, 0.0)
        .with_batch_size(2, 0)
        .with_optimizer(OptimizerConfig::new("adam", 0.05))
        .with_lr_schedule(LrScheduleConfig::Constant)
        .with_training(TrainingConfig::new(3).with_seed(37));
    let (_dep_model, dep_rep) = DepparseTrainer::new(dep_cfg)
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .with_charlms(Arc::clone(&fwd_charlm), Arc::clone(&bwd_charlm))
        .train(&corpus, Some(&corpus), Some(&dep_dir))
        .unwrap();
    assert!(dep_rep.best_las.is_some());
    let dep_best = dep_rep.best_bundle_dir.clone().unwrap();

    // -----------------------------------------------------------------------
    // 8. Load ALL trained best/ bundles directly into stanza_resf::Pipeline!
    // -----------------------------------------------------------------------
    let pipe_opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,mwt,pos,lemma,depparse").unwrap(),
        )
        .with_processor_option(
            "tokenize",
            "model_path",
            tok_best.to_string_lossy().as_ref(),
        )
        .with_processor_option("mwt", "model_path", mwt_best.to_string_lossy().as_ref())
        .with_processor_option("pos", "model_path", pos_best.to_string_lossy().as_ref())
        .with_processor_option(
            "pos",
            "pretrain_path",
            pretrain_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "pos",
            "forward_charlm_path",
            fwd_best.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "pos",
            "backward_charlm_path",
            bwd_best.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "lemma",
            "model_path",
            merged_lemma_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "lemma",
            "pretrain_path",
            pretrain_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "depparse",
            "model_path",
            dep_best.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "depparse",
            "pretrain_path",
            pretrain_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "depparse",
            "forward_charlm_path",
            fwd_best.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "depparse",
            "backward_charlm_path",
            bwd_best.to_string_lossy().as_ref(),
        );

    let pipeline = Pipeline::with_options(pipe_opts).unwrap();
    assert_eq!(
        pipeline.processor_names(),
        vec!["tokenize", "mwt", "pos", "lemma", "depparse"]
    );

    // Confirm FoundationCache shares Pretrain and fwd/bwd CharLm across pos and depparse!
    let shared_cache = foundation_cache_from_context(pipeline.context()).unwrap();
    let cache_stats = shared_cache.stats().unwrap();
    assert_eq!(
        cache_stats.pretrain_entries, 1,
        "Pretrain must be loaded once and shared across pos and depparse"
    );
    assert_eq!(
        cache_stats.charlm_entries, 2,
        "Forward and backward CharLm must be loaded once each and shared across pos and depparse"
    );

    // Run raw text vertically through all 5 trained UD processors!
    let predicted = pipeline
        .process("The cat cannot sit. The dog saw a saw.")
        .unwrap();
    assert!(
        !predicted.sentences().is_empty(),
        "pipeline must produce at least one sentence"
    );
    for sent in predicted.sentences() {
        assert!(!sent.tokens().is_empty());
        for word in sent.words() {
            assert!(word.upos().is_some(), "missing UPOS on '{}'", word.text());
            assert!(word.lemma().is_some(), "missing lemma on '{}'", word.text());
            assert!(word.head().is_some(), "missing head on '{}'", word.text());
            assert!(
                word.deprel().is_some(),
                "missing deprel on '{}'",
                word.text()
            );
        }
    }

    // CoNLL-18 evaluation on the predicted document vs the first two gold sentences succeeds.
    let gold_two = Document::new(vec![
        corpus.sentences()[0].clone(),
        corpus.sentences()[1].clone(),
    ]);
    let eval_report = evaluate_documents(&gold_two, &predicted).unwrap();
    assert!(eval_report.get("Tokens").unwrap().f1 >= 0.0);
    assert!(eval_report.get("LAS").unwrap().f1 >= 0.0);

    // Serialize to CoNLL-U and verify layer-2 Level 2 validation passes with 0 errors!
    let conllu_out = CoNLL::doc2conll_text(&predicted);
    let val_report = validate_conllu_str(&conllu_out);
    assert!(
        val_report.is_valid(),
        "trained Pipeline output failed UD Level 2 validation:\n{conllu_out}\nissues: {:?}",
        val_report.issues()
    );
}

#[test]
fn training_stage2_facade_e511_dataset_error_boundaries() {
    let tmp = TempDirGuard::new("e511_boundaries");
    let root = &tmp.path;
    let cpu = ComputeDevice::cpu();

    // 1. Pretrain dimension mismatch (fewer columns than first row) -> E511
    let bad_vec = root.join("bad_vec.txt");
    fs::write(&bad_vec, "cat 1.0 2.0 3.0\ndog 1.0\n").unwrap();
    let pt_out = root.join("pt_out");
    let err = build_pretrain_from_text(&bad_vec, Some(&pt_out), &PretrainBuildConfig::new(), &cpu)
        .unwrap_err();
    assert_eq!(err.code(), "E511");

    // 2. MWT corpus without MWT tokens -> E511 (by default allow_empty_mwt = false)
    let no_mwt = load_conllu_corpus_str(
        "1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_\n2\tcat\tcat\tNOUN\tNN\t_\t0\troot\t_\t_\n",
        None,
    )
    .unwrap();
    let err = MwtTrainer::new(MwtTrainerConfig::new("en"))
        .unwrap()
        .train(&no_mwt, None, None)
        .unwrap_err();
    assert_eq!(err.code(), "E511");

    // 3. Depparse out-of-range head -> E511
    let bad_head = load_conllu_corpus_str(
        "1\tThe\tthe\tDET\tDT\t_\t99\tdet\t_\t_\n2\tcat\tcat\tNOUN\tNN\t_\t0\troot\t_\t_\n",
        None,
    )
    .unwrap();
    let err = DepparseTrainer::new(DepparseTrainerConfig::new("en"))
        .unwrap()
        .train(&bad_head, None, None)
        .unwrap_err();
    assert_eq!(err.code(), "E511");
}
