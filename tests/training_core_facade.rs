//! End-to-end vertical facade integration tests for layer-8 stage-1 (`training-1`).
//!
//! Exercises `TrainingPaths`, `DataLoader`, `TrainingEngine` (train, interrupt, resume, and
//! `best/` `safetensors` inference bundle loading), the standard evaluation suite (CoNLL-18,
//! Evalb, NER, Tasks, CoNLL-2012 Coref, and `ConfusionMatrix`), `O-1` UD Level 1–5 extended
//! validation, error code taxonomy (`E004`, `E510`, `E511`, `E512`), and compile-time
//! `Send + Sync` contracts strictly through the top-level `stanza_resf::` crate surface.

// DD:DQ-5 — Exercises flat top-level stanza_resf:: root re-exports without any prelude module.
// DD:DQ-199 — Verifies E510 (Training), E511 (Dataset), and E512 (Evaluation) error codes end-to-end.
// DD:DQ-200 — Asserts Send + Sync statically on all 16 newly exposed layer-8 root symbols.
// DD:DQ-212 — Verifies O-1 UD Level 1-5 extended validation through stanza_resf:: facade APIs.
// DD:DQ-213 — Verifies top-level stanza_resf::training module and 16 direct root re-exports.
// DD:DQ-214 — Vertical offline E2E test spanning paths, data loading, Candle training, evals, and UD validation.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use stanza_resf::nn::optim::{AdamW, LinearWarmupCosineLr};
use stanza_resf::nn::params::Param;
use stanza_resf::nn::tensor::{DeterministicRng, ExecutionMode};
use stanza_resf::nn::weights::load_checkpoint;
use stanza_resf::training::confusion::ConfusionFormatOptions;
use stanza_resf::training::dataset::InMemoryDataset;
use stanza_resf::training::engine::{
    CheckpointingStrategy, EvalStepOutput, HistoryCallback, JsonlMetricsCallback, MetricDirection,
    TrainStepOutput,
};
use stanza_resf::training::eval::{
    Conll18EvalOptions, TreebankStats, evaluate_classification, evaluate_conllu_str_with_options,
    evaluate_coref_clusters, evaluate_lemma, evaluate_morphseg, evaluate_mwt, evaluate_ner_tags,
    evaluate_ptb_str,
};
use stanza_resf::training::ud_validate::{
    UdExtendedValidationLevel, UdExtendedValidationOptions, validate_conllu_extended_str,
};
use stanza_resf::{
    Batcher, CheckpointLoadOptions, ComputeDevice, ConfusionMatrix, DType, DataLoader,
    DataLoaderConfig, Dataset, EarlyStoppingConfig, EvalStep, ParamStore, Result, Tensor,
    TrainStep, TrainableModel, TrainingCheckpointer, TrainingConfig, TrainingEngine, TrainingPaths,
    TrainingReport, Tree, UdExtendedValidationReport, UdLanguageMetadata,
};

static FACADE_TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = FACADE_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "stanza-resf-training-facade-{label}-{}-{seq}",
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

// ---------------------------------------------------------------------------
// Toy Candle linear regression model (pure stanza_resf::nn + stanza_resf::training)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SamplePair {
    x: [f32; 2],
    y: f32,
}

struct SampleBatch {
    x: Tensor,
    y: Tensor,
    len: usize,
}

#[derive(Debug, Clone, Default)]
struct PairBatcher;

impl Batcher<SamplePair, SampleBatch> for PairBatcher {
    fn batch(&self, items: Vec<SamplePair>, device: &ComputeDevice) -> Result<SampleBatch> {
        let len = items.len();
        let mut xs = Vec::with_capacity(len * 2);
        let mut ys = Vec::with_capacity(len);
        for item in items {
            xs.extend_from_slice(&item.x);
            ys.push(item.y);
        }
        let x = Tensor::from_slice_f32(&xs, [len, 2], device)?;
        let y = Tensor::from_slice_f32(&ys, [len, 1], device)?;
        Ok(SampleBatch { x, y, len })
    }
}

struct LinearRegressionModel {
    store: ParamStore,
    weight: Param,
    bias: Param,
}

impl LinearRegressionModel {
    fn new(dev: &ComputeDevice, init_w: [f32; 2], init_b: f32) -> Result<Self> {
        let store = ParamStore::new(dev.clone(), DType::F32);
        let weight = store.insert_tensor(
            "linear.weight",
            Tensor::from_slice_f32(&init_w, [2, 1], dev)?,
            true,
        )?;
        let bias = store.insert_tensor(
            "linear.bias",
            Tensor::from_slice_f32(&[init_b], [1, 1], dev)?,
            true,
        )?;
        Ok(Self {
            store,
            weight,
            bias,
        })
    }

    fn weights_vec(&self) -> Vec<f32> {
        self.weight.as_eval_tensor().to_vec_f32().unwrap()
    }

    fn bias_vec(&self) -> Vec<f32> {
        self.bias.as_eval_tensor().to_vec_f32().unwrap()
    }
}

impl TrainableModel for LinearRegressionModel {
    fn param_store(&self) -> &ParamStore {
        &self.store
    }

    fn model_kind(&self) -> &str {
        "facade_linear"
    }
}

impl TrainStep<SampleBatch> for LinearRegressionModel {
    fn train_step(
        &self,
        batch: &SampleBatch,
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<TrainStepOutput> {
        let mut input = batch.x.clone();
        if mode.is_train()
            && let Some(rng) = rng
        {
            let count = input.elem_count();
            let mut mask = Vec::with_capacity(count);
            for _ in 0..count {
                let keep = !rng.bernoulli(0.15)?;
                mask.push(if keep { 1.0 / 0.85_f32 } else { 0.0 });
            }
            let mask_t = Tensor::from_slice_f32(&mask, input.shape(), &input.device())?;
            input = input.mul(&mask_t)?;
        }
        let pred = input
            .matmul(&self.weight.as_tensor())?
            .broadcast_add(&self.bias.as_tensor())?;
        let loss = pred.mse_loss(&batch.y)?;
        Ok(TrainStepOutput::new(loss, batch.len))
    }
}

impl EvalStep<SampleBatch> for LinearRegressionModel {
    fn eval_step(&self, batch: &SampleBatch, _mode: ExecutionMode) -> Result<EvalStepOutput> {
        let pred = batch
            .x
            .matmul(&self.weight.as_eval_tensor())?
            .broadcast_add(&self.bias.as_eval_tensor())?;
        let loss_scalar = f64::from(pred.mse_loss(&batch.y)?.to_scalar_f32()?);
        Ok(EvalStepOutput::new(loss_scalar, batch.len)
            .with_metric("dev_score", 1.0 / (1.0 + loss_scalar)))
    }
}

// ---------------------------------------------------------------------------
// Compile-time Send + Sync assertions on all 16 root re-exports
// ---------------------------------------------------------------------------

fn assert_send_sync<T: Send + Sync>() {}
fn assert_trait_object_send_sync<T: ?Sized + Send + Sync>() {}

#[test]
fn all_16_layer8_root_reexports_are_send_and_sync() {
    // 11 concrete root types:
    assert_send_sync::<TrainingPaths>();
    assert_send_sync::<DataLoader<InMemoryDataset<SamplePair>, PairBatcher, SamplePair, SampleBatch>>(
    );
    assert_send_sync::<DataLoaderConfig>();
    assert_send_sync::<TrainingConfig>();
    assert_send_sync::<TrainingEngine>();
    assert_send_sync::<TrainingCheckpointer>();
    assert_send_sync::<EarlyStoppingConfig>();
    assert_send_sync::<TrainingReport>();
    assert_send_sync::<ConfusionMatrix>();
    assert_send_sync::<UdLanguageMetadata>();
    assert_send_sync::<UdExtendedValidationReport>();

    // 5 root traits:
    assert_trait_object_send_sync::<dyn Dataset<SamplePair>>();
    assert_trait_object_send_sync::<dyn Batcher<SamplePair, SampleBatch>>();
    assert_trait_object_send_sync::<dyn TrainableModel>();
    assert_trait_object_send_sync::<dyn TrainStep<SampleBatch>>();
    assert_trait_object_send_sync::<dyn EvalStep<SampleBatch>>();
}

// ---------------------------------------------------------------------------
// Vertical E2E Test 1: TrainingPaths -> DataLoader -> TrainingEngine (resume + best/)
// ---------------------------------------------------------------------------

#[test]
fn e2e_paths_dataloader_training_interrupt_resume_and_best_bundle() {
    // 1. TrainingPaths resolution and E004 validation
    let env_map = BTreeMap::from([(
        "DATA_ROOT".to_string(),
        "/workspace/custom_data".to_string(),
    )]);
    let paths = TrainingPaths::resolve_with_env(|k| env_map.get(k).cloned()).unwrap();
    assert_eq!(paths.data_root, PathBuf::from("/workspace/custom_data"));
    assert_eq!(
        paths.pos_data_dir,
        PathBuf::from("/workspace/custom_data/pos")
    );
    assert_eq!(
        paths.udbase,
        PathBuf::from("extern_data/ud2/ud-treebanks-v2.18")
    );

    let blank_err = TrainingPaths::resolve_with_env(|k| {
        if k == "UDBASE" {
            Some("   ".to_string())
        } else {
            None
        }
    })
    .unwrap_err();
    assert_eq!(blank_err.code(), "E004");

    // 2. DataLoader deterministic batching + E511 validation
    let dev = ComputeDevice::cpu();
    let samples: Vec<SamplePair> = (0..8)
        .map(|i| {
            let x0 = (i as f32 - 3.5) * 0.4;
            let x1 = ((i % 3) as f32 - 1.0) * 0.5;
            SamplePair {
                x: [x0, x1],
                y: 2.0 * x0 - 1.5 * x1 + 0.5,
            }
        })
        .collect();
    let train_loader = DataLoader::new(
        InMemoryDataset::new(samples.clone()),
        PairBatcher,
        DataLoaderConfig::new(2)
            .with_shuffle(true)
            .with_seed(2026)
            .with_max_tokens(Some(6)),
        dev.clone(),
    )
    .unwrap();
    let dev_loader = DataLoader::new(
        InMemoryDataset::new(samples.clone()),
        PairBatcher,
        DataLoaderConfig::new(4).with_shuffle(false),
        dev.clone(),
    )
    .unwrap();

    let bad_loader_err = DataLoader::new(
        InMemoryDataset::new(samples),
        PairBatcher,
        DataLoaderConfig::new(0),
        dev.clone(),
    )
    .err()
    .expect("batch_size=0 must fail");
    assert_eq!(bad_loader_err.code(), "E511");

    // 3. Uninterrupted 4-epoch reference run
    let dir_full = TempDirGuard::new("full");
    let full_ckpt = TrainingCheckpointer::new(
        &dir_full.path,
        CheckpointingStrategy::KeepLastAndBest {
            keep_last: 2,
            keep_best: 1,
        },
        MetricDirection::Maximize,
    )
    .unwrap();
    let cfg_full = TrainingConfig::new(4)
        .with_seed(42)
        .with_monitor("dev_score", MetricDirection::Maximize)
        .with_early_stopping(Some(EarlyStoppingConfig::new(
            "dev_score",
            MetricDirection::Maximize,
            10,
        )));
    let model_full = LinearRegressionModel::new(&dev, [0.1, -0.2], 0.0).unwrap();
    let mut opt_full = AdamW::new(0.1).unwrap();
    let mut sched_full = LinearWarmupCosineLr::new(0.1, 0.01, 2, 16).unwrap();
    let (hist_cb, hist_handle) = HistoryCallback::new();
    let jsonl_path = dir_full.path.join("metrics.jsonl");
    let jsonl_cb = JsonlMetricsCallback::new(&jsonl_path, true).unwrap();

    let mut engine_full = TrainingEngine::new(cfg_full)
        .unwrap()
        .with_checkpointer(full_ckpt.clone())
        .with_callback(Box::new(hist_cb))
        .with_callback(Box::new(jsonl_cb));
    let report_full = engine_full
        .fit(
            &model_full,
            &mut opt_full,
            Some(&mut sched_full),
            &train_loader,
            Some(&dev_loader),
        )
        .unwrap();

    assert_eq!(report_full.completed_epochs, 4);
    assert!(
        report_full.history[3].train_loss < report_full.history[0].train_loss,
        "training loss must decrease across epochs"
    );
    assert!(report_full.format_summary().contains("epochs=4"));
    assert!(!hist_handle.snapshot().unwrap().is_empty());
    assert!(jsonl_path.exists());

    // Verify `best/` safetensors inference bundle is loadable through layer-5 Checkpoint API.
    let best_weights = full_ckpt.best_dir().join("model.safetensors");
    assert!(best_weights.exists());
    let loaded_ckpt = load_checkpoint(full_ckpt.best_dir(), &CheckpointLoadOptions::new()).unwrap();
    assert!(loaded_ckpt.get_tensor("linear.weight").is_some());
    assert!(loaded_ckpt.get_tensor("linear.bias").is_some());

    // 4. Interrupted (2 epochs) + resumed (to 4 epochs) run must match full run bit-for-bit
    let dir_split = TempDirGuard::new("split");
    let split_ckpt = TrainingCheckpointer::new(
        &dir_split.path,
        CheckpointingStrategy::KeepAll,
        MetricDirection::Maximize,
    )
    .unwrap();
    let cfg_part1 = TrainingConfig::new(2)
        .with_seed(42)
        .with_monitor("dev_score", MetricDirection::Maximize);
    let model_part1 = LinearRegressionModel::new(&dev, [0.1, -0.2], 0.0).unwrap();
    let mut opt_part1 = AdamW::new(0.1).unwrap();
    let mut sched_part1 = LinearWarmupCosineLr::new(0.1, 0.01, 2, 16).unwrap();
    let mut engine_part1 = TrainingEngine::new(cfg_part1)
        .unwrap()
        .with_checkpointer(split_ckpt.clone());
    engine_part1
        .fit(
            &model_part1,
            &mut opt_part1,
            Some(&mut sched_part1),
            &train_loader,
            Some(&dev_loader),
        )
        .unwrap();

    let snap_epoch2 = split_ckpt.epoch_snapshot_dir(2);
    assert!(snap_epoch2.exists());

    // Resume into fresh model/optimizer/scheduler up to epoch 4.
    let model_resumed = LinearRegressionModel::new(&dev, [99.0, -99.0], 50.0).unwrap();
    let mut opt_resumed = AdamW::new(0.1).unwrap();
    let mut sched_resumed = LinearWarmupCosineLr::new(0.1, 0.01, 2, 16).unwrap();
    let cfg_part2 = TrainingConfig::new(4)
        .with_seed(42)
        .with_monitor("dev_score", MetricDirection::Maximize);
    let mut engine_part2 = TrainingEngine::new(cfg_part2)
        .unwrap()
        .with_checkpointer(split_ckpt);
    let report_resumed = engine_part2
        .fit_or_resume(
            &model_resumed,
            &mut opt_resumed,
            Some(&mut sched_resumed),
            &train_loader,
            Some(&dev_loader),
            Some(&snap_epoch2),
        )
        .unwrap();

    assert_eq!(report_resumed.completed_epochs, 4);
    assert_eq!(report_resumed.global_step, report_full.global_step);
    assert_eq!(model_full.weights_vec(), model_resumed.weights_vec());
    assert_eq!(model_full.bias_vec(), model_resumed.bias_vec());

    // 5. Invalid TrainingConfig -> E510
    let bad_cfg = TrainingConfig::new(0);
    assert_eq!(
        TrainingEngine::new(bad_cfg)
            .err()
            .expect("max_epochs=0 must fail")
            .code(),
        "E510"
    );
}

// ---------------------------------------------------------------------------
// Vertical E2E Test 2: Standard Evaluation Suite & ConfusionMatrix
// ---------------------------------------------------------------------------

#[test]
fn e2e_standard_evaluation_suite_and_confusion_matrix() {
    // 1. CoNLL-18 UD evaluation (with Enhanced ELAS/EULAS enabled)
    let conllu = "\
# sent_id = 1
# text = The dog barks.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t2:det\t_
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t3:nsubj\t_
3\tbarks\tbark\tVERB\tVBZ\tNumber=Sing\t0\troot\t0:root\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t3:punct\t_

";
    let conll_rep = evaluate_conllu_str_with_options(
        conllu,
        conllu,
        &Conll18EvalOptions::new().with_include_enhanced(true),
    )
    .unwrap();
    assert!((conll_rep.las().unwrap().f1 - 1.0).abs() < 1e-12);
    assert!((conll_rep.blex().unwrap().f1 - 1.0).abs() < 1e-12);
    assert!((conll_rep.get("ELAS").unwrap().f1 - 1.0).abs() < 1e-12);
    assert!(conll_rep.format_table(true, false).contains("LAS"));
    assert_eq!(
        evaluate_conllu_str_with_options(
            conllu,
            "1\tdifferent\t_\tNOUN\t_\t_\t0\troot\t_\t_\n\n",
            &Conll18EvalOptions::new(),
        )
        .unwrap_err()
        .code(),
        "E512"
    );

    // 2. Evalb / Parseval + TreebankStats
    let ptb = "(ROOT (S (NP (DT The) (NN dog)) (VP (VBZ barks)) (. .)))\n";
    let evalb_rep = evaluate_ptb_str(ptb, ptb).unwrap();
    assert!((evalb_rep.labeled_f1 - 1.0).abs() < 1e-12);
    assert!((evalb_rep.exact_match - 1.0).abs() < 1e-12);
    let parsed_tree = Tree::from_ptb_str(ptb.trim()).unwrap();
    let stats = TreebankStats::from_trees(&[parsed_tree]);
    assert_eq!(stats.num_trees, 1);
    assert_eq!(stats.word_counts.values().sum::<usize>(), 4);

    // 3. NER span + token evaluation + E512 on malformed tag
    let ner_gold = vec![vec!["B-PER", "E-PER", "O", "S-LOC"]];
    let ner_rep = evaluate_ner_tags(&ner_gold, &ner_gold).unwrap();
    assert!((ner_rep.entity_micro.f1 - 1.0).abs() < 1e-12);
    assert_eq!(
        evaluate_ner_tags(&[vec!["BROKEN"]], &[vec!["BROKEN"]])
            .unwrap_err()
            .code(),
        "E512"
    );

    // 4. Tasks: Classification, MWT, Lemma, MorphSeg
    let cls_rep = evaluate_classification(&["pos", "neg", "pos"], &["pos", "neg", "neg"]).unwrap();
    assert!((cls_rep.accuracy - (2.0 / 3.0)).abs() < 1e-12);
    let mwt_rep = evaluate_mwt(&[vec!["de", "le"]], &[vec!["de", "le"]]).unwrap();
    assert_eq!(mwt_rep.exact_matches, 1);
    assert!((mwt_rep.exact_match_accuracy - 1.0).abs() < 1e-12);
    let lem_rep = evaluate_lemma(&["run", "be"], &["run", "be"]).unwrap();
    assert!((lem_rep.accuracy - 1.0).abs() < 1e-12);
    let morph_rep = evaluate_morphseg(&[vec!["un", "happy"]], &[vec!["un", "happy"]]).unwrap();
    assert!((morph_rep.word_exact_accuracy - 1.0).abs() < 1e-12);

    // 5. CoNLL-2012 Coref (Hungarian CEAF-e + MUC + B³ + LEA)
    let coref_clusters = vec![vec![vec!["m1", "m2"], vec!["m3", "m4"]]];
    let coref_rep = evaluate_coref_clusters(&coref_clusters, &coref_clusters).unwrap();
    assert!((coref_rep.conll_f1 - 1.0).abs() < 1e-12);
    assert!((coref_rep.lea.f1 - 1.0).abs() < 1e-12);

    // 6. ConfusionMatrix
    let cm = ConfusionMatrix::from_pairs(&["O", "B-PER", "E-PER"], &["O", "B-PER", "O"]).unwrap();
    assert!((cm.accuracy() - (2.0 / 3.0)).abs() < 1e-12);
    assert!(
        cm.format_confusion(&ConfusionFormatOptions::new())
            .contains("t\\p")
    );
    assert_eq!(
        ConfusionMatrix::from_pairs(&["O"], &["O", "B-PER"])
            .unwrap_err()
            .code(),
        "E512"
    );
}

// ---------------------------------------------------------------------------
// Vertical E2E Test 3: O-1 Extended UD Level 1–5 Validation
// ---------------------------------------------------------------------------

fn write_ud_metadata(dir: &Path) {
    fs::write(
        dir.join("deprels.json"),
        r#"{"deprels":{"ud":{"det":{"permitted":1},"nsubj":{"permitted":1},"cop":{"permitted":1},"root":{"permitted":1},"punct":{"permitted":1}},"en":{"nsubj:pass":{"permitted":1}}}}"#,
    )
    .unwrap();
    fs::write(
        dir.join("edeprels.json"),
        r#"{"edeprels":{"en":["det","nsubj","cop","root","punct"]}}"#,
    )
    .unwrap();
    fs::write(
        dir.join("feats.json"),
        r#"{"features":{"en":{"Number":{"uvalues":["Sing","Plur"],"upos":["NOUN","AUX"]},"Definite":{"uvalues":["Def","Ind"],"upos":["DET"]}}}}"#,
    )
    .unwrap();
    fs::write(
        dir.join("tokens_w_space.json"),
        r#"{"tokens_w_space":{"en":["New York"]}}"#,
    )
    .unwrap();
    fs::write(
        dir.join("auxiliaries.json"),
        r#"{"auxiliaries":{"en":{"be":{"upos":["AUX"]}}}}"#,
    )
    .unwrap();
    fs::write(
        dir.join("copulas.json"),
        r#"{"copulas":{"en":{"be":{"upos":["AUX"]}}}}"#,
    )
    .unwrap();
}

#[test]
fn e2e_ud_level1_to_level5_validation_consumes_o1() {
    let dir = TempDirGuard::new("udmeta");
    write_ud_metadata(&dir.path);

    let meta = UdLanguageMetadata::from_dir(&dir.path, "en").unwrap();
    let valid = "\
# sent_id = 1
# text = The dog is happy.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t2:det\t_
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t4\tnsubj\t4:nsubj\t_
3\tis\tbe\tAUX\tVBZ\tNumber=Sing\t4\tcop\t4:cop\t_
4\thappy\thappy\tADJ\tJJ\t_\t0\troot\t0:root\tSpaceAfter=No
5\t.\t.\tPUNCT\t.\t_\t4\tpunct\t4:punct\t_

";
    let ok_rep: UdExtendedValidationReport =
        validate_conllu_extended_str(valid, &meta, &UdExtendedValidationOptions::new()).unwrap();
    assert!(ok_rep.is_valid(), "unexpected issues: {:?}", ok_rep.issues);

    // Violate Level 3 (rel-upos-cop) and Level 5 (cop-lemma)
    let bad = "\
# sent_id = 2
1\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
2\tseems\tseem\tVERB\tVBZ\t_\t3\tcop\t_\t_
3\thappy\thappy\tADJ\tJJ\t_\t0\troot\t_\t_

";
    let bad_rep =
        validate_conllu_extended_str(bad, &meta, &UdExtendedValidationOptions::new()).unwrap();
    assert!(!bad_rep.is_valid());
    assert!(!bad_rep.issues_by_testid("rel-upos-cop").is_empty());
    assert!(!bad_rep.issues_by_testid("cop-lemma").is_empty());

    // Missing Level 5 metadata under strict_metadata=true -> E512
    let empty_meta = UdLanguageMetadata::empty_for_lang("en");
    let err = validate_conllu_extended_str(
        valid,
        &empty_meta,
        &UdExtendedValidationOptions::new().with_max_level(UdExtendedValidationLevel::Level5),
    )
    .unwrap_err();
    assert_eq!(err.code(), "E512");
}
