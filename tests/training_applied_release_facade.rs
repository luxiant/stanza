//! End-to-end vertical facade integration tests for layer-8 final opening (`training-3`).
//!
//! Exercises strictly the top-level `stanza_resf::` surface (`stanza_resf::training` 9-module crate +
//! 19 newly re-exported `training-3` root symbols, 51 layer-8 root symbols total) across:
//! 1. Static compile-time `Send + Sync` assertions for all 19 newly exposed root symbols.
//! 2. Applied 4 (`NerTrainer`, `SentimentTrainer` [CNN + `TreeEmbedding` Constituency],
//!    `LangIdTrainer`, `MorphSegTrainer`) and Structure/Document 2 (`ConstituencyTrainer`
//!    [+ `build_constituency_ensemble`], `CorefTrainer`) training, interrupt/resume parity,
//!    and immediate `best/` loading into `stanza_resf::Pipeline` & `stanza_resf::MultilingualPipeline`
//!    (using the trained `langid` bundle directly as the built-in `LanguageDetector`),
//!    verifying raw-text inference, `FoundationCache` sharing, and `empty_words` immutability.
//! 3. Synthetic `.pt` (ZIP + Legacy) directory -> `stanza_resf::batch_convert_directory` ->
//!    `stanza_resf::build_resource_manifest` / `write_resource_manifest` -> layer-3
//!    `stanza_resf::ResourceManifest::load_file` & `validate()` offline release round-trip.

// DD:DQ-5 — Exercises flat top-level stanza_resf:: root re-exports without any prelude module.
// DD:DQ-237 — Verifies complete layer-8 top-level facade surface (19 new symbols, 51 total).
// DD:DQ-238 — Verifies offline E2E vertical flow for applied/structure/document trainers, MultilingualPipeline, and release tools.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stanza_resf::models::foundation_cache_from_context;
use stanza_resf::models::sentiment::ConvFilterSpec;
use stanza_resf::nn::{
    CheckpointMetadata, DeterministicRng, GradClip, TransformerConfig, TransformerEncoder,
    save_safetensors,
};
use stanza_resf::resources::{ModelDependency, PackageProcessors};
use stanza_resf::training::engine::MetricDirection;
use stanza_resf::training::release::{
    ConvertOutputFormat, LanguageReleaseSpec, write_resource_manifest,
};
use stanza_resf::training::trainers::{
    ConstituencyEnsembleConfig, ConstituencySentimentExample, CorefDocumentSample,
    CorefHeadStrategy, LangIdExample, MorphSegExample, NerSentenceSample, OptimizerConfig,
    SentimentExample,
};
use stanza_resf::{
    BatchConvertConfig, BatchConvertReport, CheckpointLoadOptions, ComputeDevice, ConfigValue,
    ConstituencyTrainer, ConstituencyTrainerConfig, CorefChain, CorefMention, CorefTrainer,
    CorefTrainerConfig, DType, DeviceSpec, Document, LangIdTrainer, LangIdTrainerConfig,
    ManifestBuildConfig, ManifestBuildReport, MorphSegTrainer, MorphSegTrainerConfig,
    MultilingualPipeline, NerTrainer, NerTrainerConfig, ParamStore, Pipeline, PipelineOptions,
    Pretrain, PretrainBuildConfig, ProcessorSpec, ResourceManifest, Sentence, SentimentTrainer,
    SentimentTrainerConfig, Tensor, Token, TrainingConfig, Tree, Word, WordId,
    batch_convert_directory, build_constituency_ensemble, build_pretrain_from_text,
    build_resource_manifest, default_multilingual_options, default_pipeline_options,
};

static STAGE3_TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = STAGE3_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "stanza-resf-training-stage3-facade-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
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
fn assert_fn_send_sync<F: Send + Sync>(_: F) {}

fn write_tiny_hf_dir(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let cfg_json = r#"{
        "model_type": "bert",
        "vocab_size": 24,
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "pad_token_id": 0,
        "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1
    }"#;
    fs::write(dir.join("config.json"), cfg_json).unwrap();
    let tok_json = r#"{
        "normalizer": { "type": "Lowercase" },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                "alice": 4, "visited": 5, "paris": 6, "she": 7,
                "smiled": 8, "the": 9, "cat": 10, "sleeps": 11,
                "bonjour": 12, "ami": 13, "lyon": 14, ".": 15,
                "ran": 16, "dog": 17, "barks": 18, "hello": 19
            }
        },
        "post_processor": { "type": "BertProcessing", "cls": ["[CLS]", 1], "sep": ["[SEP]", 2] }
    }"#;
    fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
    let dev = ComputeDevice::cpu();
    let store = ParamStore::new(dev, DType::F32);
    let tcfg = TransformerConfig::new(24, 8, 1, 2, 16, 32)
        .with_type_vocab_size(2)
        .with_pad_token_id(0)
        .with_hidden_dropout_prob(0.1)
        .with_attention_probs_dropout_prob(0.1);
    let mut rng = DeterministicRng::from_u64(77);
    let _enc = TransformerEncoder::new(&store.scope(""), tcfg, &mut rng).unwrap();
    let tensors = store.export_tensors().unwrap();
    save_safetensors(
        dir.join("model.safetensors"),
        &tensors,
        &CheckpointMetadata::new(),
    )
    .unwrap();
}

// Minimal pure-std ZIP and Legacy .pt writers for offline release round-trip test.
fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.push(b'X');
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_int(buf: &mut Vec<u8>, v: i64) {
    if (0..=255).contains(&v) {
        buf.push(b'K');
        buf.push(v as u8);
    } else {
        buf.push(b'J');
        buf.extend_from_slice(&(v as i32).to_le_bytes());
    }
}

fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
    buf.push(b'c');
    buf.extend_from_slice(module.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(name.as_bytes());
    buf.push(b'\n');
}

fn build_pt_pickle(tensors: &BTreeMap<String, Tensor>) -> (Vec<u8>, Vec<(String, Vec<f32>)>) {
    let mut pkl = Vec::new();
    let mut storages = Vec::new();
    pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
    push_binunicode(&mut pkl, "model");
    pkl.extend_from_slice(b"}(");
    for (idx, (name, tensor)) in tensors.iter().enumerate() {
        push_binunicode(&mut pkl, name);
        let vals = tensor.to_vec_f32().unwrap();
        let dims = tensor.dims().to_vec();
        let mut strides = vec![1usize; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        let key = idx.to_string();
        push_global(&mut pkl, "torch._utils", "_rebuild_tensor_v2");
        pkl.push(b'(');
        pkl.push(b'(');
        push_binunicode(&mut pkl, "storage");
        push_global(&mut pkl, "torch", "FloatStorage");
        push_binunicode(&mut pkl, &key);
        push_binunicode(&mut pkl, "cpu");
        push_int(&mut pkl, vals.len() as i64);
        pkl.push(b't');
        pkl.push(b'Q');
        push_int(&mut pkl, 0);
        pkl.push(b'(');
        for &d in &dims {
            push_int(&mut pkl, d as i64);
        }
        pkl.push(b't');
        pkl.push(b'(');
        for &st in &strides {
            push_int(&mut pkl, st as i64);
        }
        pkl.push(b't');
        pkl.push(0x89);
        push_global(&mut pkl, "collections", "OrderedDict");
        pkl.push(b')');
        pkl.push(b'R');
        pkl.push(b't');
        pkl.push(b'R');
        storages.push((key, vals));
    }
    pkl.push(b'u');
    pkl.push(b'u');
    pkl.push(b'.');
    (pkl, storages)
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn write_zip_pt(path: &Path, tensors: &BTreeMap<String, Tensor>) {
    let (pkl, storages) = build_pt_pickle(tensors);
    let mut storage_bytes = Vec::new();
    for (key, vals) in storages {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        storage_bytes.push((format!("archive/data/{key}"), raw));
    }
    let mut entries: Vec<(&str, &[u8])> =
        vec![("archive/data.pkl", &pkl), ("archive/version", b"3\n")];
    for (name, bytes) in &storage_bytes {
        entries.push((name.as_str(), bytes.as_slice()));
    }

    let mut out = Vec::new();
    let mut central_dir = Vec::new();
    for &(name, data) in &entries {
        let local_offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u32.to_le_bytes());
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }
    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    let count = entries.len() as u16;
    out.extend_from_slice(&central_dir);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    fs::write(path, out).unwrap();
}

fn write_legacy_pt(path: &Path, tensors: &BTreeMap<String, Tensor>) {
    let (root_pkl, storages) = build_pt_pickle(tensors);
    let mut stream = Vec::new();
    stream.extend_from_slice(&[0x80, 0x02, 0x8a, 10]);
    stream.extend_from_slice(&[0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19]);
    stream.push(b'.');
    stream.extend_from_slice(&[0x80, 0x02, b'M']);
    stream.extend_from_slice(&1001u16.to_le_bytes());
    stream.push(b'.');
    stream.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
    push_binunicode(&mut stream, "little_endian");
    stream.push(0x88);
    stream.extend_from_slice(b"u.");
    stream.extend_from_slice(&root_pkl);
    stream.extend_from_slice(&[0x80, 0x02, b']', b'(']);
    for (key, _) in &storages {
        push_binunicode(&mut stream, key);
    }
    stream.extend_from_slice(b"e.");
    for (_, vals) in storages {
        stream.extend_from_slice(&(vals.len() as i64).to_le_bytes());
        for v in vals {
            stream.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, stream).unwrap();
}

#[test]
fn training_stage3_all_19_root_reexports_are_send_and_sync() {
    assert_send_sync::<NerTrainerConfig>();
    assert_send_sync::<NerTrainer>();
    assert_send_sync::<SentimentTrainerConfig>();
    assert_send_sync::<SentimentTrainer>();
    assert_send_sync::<LangIdTrainerConfig>();
    assert_send_sync::<LangIdTrainer>();
    assert_send_sync::<MorphSegTrainerConfig>();
    assert_send_sync::<MorphSegTrainer>();
    assert_send_sync::<ConstituencyTrainerConfig>();
    assert_send_sync::<ConstituencyTrainer>();
    assert_send_sync::<CorefTrainerConfig>();
    assert_send_sync::<CorefTrainer>();
    assert_send_sync::<BatchConvertConfig>();
    assert_send_sync::<BatchConvertReport>();
    assert_send_sync::<ManifestBuildConfig>();
    assert_send_sync::<ManifestBuildReport>();

    let ens_fn: fn(&ConstituencyEnsembleConfig) -> stanza_resf::Result<_> =
        build_constituency_ensemble;
    let convert_fn: fn(
        PathBuf,
        PathBuf,
        &BatchConvertConfig,
    ) -> stanza_resf::Result<BatchConvertReport> = batch_convert_directory;
    let manifest_fn: fn(
        PathBuf,
        &ManifestBuildConfig,
    ) -> stanza_resf::Result<(ResourceManifest, ManifestBuildReport)> = build_resource_manifest;
    assert_fn_send_sync(ens_fn);
    assert_fn_send_sync(convert_fn);
    assert_fn_send_sync(manifest_fn);
}

#[test]
fn vertical_applied_structure_document_trainers_to_pipeline_and_multilingual_e2e() {
    let tmp = TempDirGuard::new("vertical_e2e");
    let root = &tmp.path;
    let cpu = ComputeDevice::cpu();

    // 1. Build shared Pretrain bundle and local HF Transformer directory.
    let vec_path = root.join("vectors.vec");
    fs::write(
        &vec_path,
        "\
12 4
<unk> 0.1 0.1 0.1 0.1
Alice 1.0 0.0 0.0 0.0
visited 0.0 1.0 0.0 0.0
Paris 0.0 0.0 1.0 0.0
She 0.9 0.1 0.0 0.0
smiled 0.0 0.9 0.1 0.0
The 0.5 0.5 0.0 0.0
cat 0.2 0.8 0.0 0.0
sleeps 0.0 0.2 0.8 0.0
Bonjour 0.0 0.0 0.5 0.5
ami 0.0 0.0 0.4 0.6
. 0.1 0.1 0.1 0.1
",
    )
    .unwrap();
    let pt_dir = root.join("pretrain");
    let (pretrain, _pt_rep) =
        build_pretrain_from_text(&vec_path, Some(&pt_dir), &PretrainBuildConfig::new(), &cpu)
            .unwrap();
    let pretrain = Arc::new(pretrain);

    let hf_dir = root.join("hf_bert");
    write_tiny_hf_dir(&hf_dir);

    // 2. Train NER (with interrupt/resume check).
    let ner_samples = vec![
        NerSentenceSample::single_column(
            vec!["Alice".into(), "visited".into(), "Paris".into(), ".".into()],
            vec!["B-PER".into(), "O".into(), "B-LOC".into(), "O".into()],
        )
        .unwrap(),
        NerSentenceSample::single_column(
            vec!["She".into(), "smiled".into(), ".".into()],
            vec!["O".into(), "O".into(), "O".into()],
        )
        .unwrap(),
    ];
    let make_ner_cfg = |epochs: usize| {
        let mut cfg = NerTrainerConfig::new("en");
        cfg.char = false;
        cfg.hidden_dim = 8;
        cfg.num_layers = 1;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg.locked_dropout = 0.0;
        cfg.batch_size = 2;
        cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(11)
            .with_monitor("entity_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    };
    let ner_full_dir = root.join("ner_full");
    let ner_part_dir = root.join("ner_part");
    let (_, ner_full_rep) = NerTrainer::new(make_ner_cfg(3))
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .train_samples(
            ner_samples.clone(),
            Some(ner_samples.clone()),
            Some(&ner_full_dir),
        )
        .unwrap();
    NerTrainer::new(make_ner_cfg(1))
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .train_samples(
            ner_samples.clone(),
            Some(ner_samples.clone()),
            Some(&ner_part_dir),
        )
        .unwrap();
    let (_, ner_res_rep) = NerTrainer::new(make_ner_cfg(3))
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .train_samples_or_resume(
            ner_samples.clone(),
            Some(ner_samples),
            Some(&ner_part_dir),
            Some(&ner_part_dir.join("checkpoints/epoch_000001")),
        )
        .unwrap();
    assert_eq!(
        ner_full_rep.training.history[2].train_loss.to_bits(),
        ner_res_rep.training.history[1].train_loss.to_bits()
    );
    let ner_best = ner_full_rep.best_bundle_dir.unwrap();

    // 3. Train Constituency (2 seeds) + package DQ-169 ensemble bundle.
    let trees = vec![
        Tree::from_ptb_str("(ROOT (S (NP (NNP Alice)) (VP (VBD visited) (NP (NNP Paris))) (. .)))")
            .unwrap(),
        Tree::from_ptb_str("(ROOT (S (NP (PRP She)) (VP (VBD smiled)) (. .)))").unwrap(),
        Tree::from_ptb_str("(ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps)) (. .)))").unwrap(),
    ];
    let make_const_cfg = |epochs: usize, seed: u64| {
        let mut cfg = ConstituencyTrainerConfig::new();
        cfg.hidden_size = 8;
        cfg.transition_embedding_dim = 4;
        cfg.transition_hidden_size = 6;
        cfg.tag_embedding_dim = 4;
        cfg.delta_embedding_dim = 4;
        cfg.num_lstm_layers = 1;
        cfg.num_output_layers = 2;
        cfg.word_dropout = 0.0;
        cfg.predict_dropout = 0.0;
        cfg.lstm_input_dropout = 0.0;
        cfg.batch_size = 2;
        cfg.eval_batch_size = 4;
        cfg.rare_word_prob = 0.0;
        cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
        cfg.training = TrainingConfig::new(epochs)
            .with_seed(seed)
            .with_monitor("evalb_f1", MetricDirection::Maximize)
            .with_grad_clip(Some(GradClip::max_norm(5.0)));
        cfg
    };
    let const1_dir = root.join("const1");
    let const2_dir = root.join("const2");
    let (const_model1, const1_rep) = ConstituencyTrainer::new(make_const_cfg(3, 19))
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .train(trees.clone(), Some(trees.clone()), Some(&const1_dir))
        .unwrap();
    let (_, const2_rep) = ConstituencyTrainer::new(make_const_cfg(2, 29))
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .train(trees.clone(), Some(trees.clone()), Some(&const2_dir))
        .unwrap();
    let const_ens_dir = root.join("const_ensemble");
    let ens_rep = build_constituency_ensemble(&ConstituencyEnsembleConfig::new(
        vec![
            const1_rep.best_bundle_dir.unwrap(),
            const2_rep.best_bundle_dir.unwrap(),
        ],
        &pt_dir,
        &const_ens_dir,
    ))
    .unwrap();
    assert_eq!(ens_rep.num_models, 2);

    // 4. Train Sentiment (both CNN and TreeEmbedding Constituency paths).
    let sent_cnn_examples = vec![
        SentimentExample::new(vec!["Alice".into(), "visited".into(), "Paris".into()], "2").unwrap(),
        SentimentExample::new(vec!["She".into(), "smiled".into()], "2").unwrap(),
        SentimentExample::new(vec!["The".into(), "cat".into(), "sleeps".into()], "0").unwrap(),
    ];
    let mut cnn_cfg = SentimentTrainerConfig::new();
    cnn_cfg.filter_sizes = vec![ConvFilterSpec::OneDim(1), ConvFilterSpec::OneDim(2)];
    cnn_cfg.filter_channels = vec![4, 4];
    cnn_cfg.fc_shapes = vec![8];
    cnn_cfg.dropout = 0.0;
    cnn_cfg.batch_size = 2;
    cnn_cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
    cnn_cfg.training = TrainingConfig::new(3)
        .with_seed(23)
        .with_monitor("weighted_f1", MetricDirection::Maximize)
        .with_grad_clip(Some(GradClip::max_norm(5.0)));
    let sent_cnn_dir = root.join("sentiment_cnn");
    let (_, sent_cnn_rep) = SentimentTrainer::new(cnn_cfg)
        .unwrap()
        .with_pretrain(Arc::clone(&pretrain))
        .train_cnn(
            sent_cnn_examples.clone(),
            Some(sent_cnn_examples),
            Some(&sent_cnn_dir),
        )
        .unwrap();
    let sent_cnn_best = sent_cnn_rep.best_bundle_dir.unwrap();

    // Also verify Constituency Sentiment trainer path end-to-end.
    let const_sent_examples = vec![
        ConstituencySentimentExample::new(trees[0].clone(), "2").unwrap(),
        ConstituencySentimentExample::new(trees[1].clone(), "2").unwrap(),
        ConstituencySentimentExample::new(trees[2].clone(), "0").unwrap(),
    ];
    let mut csent_cfg = SentimentTrainerConfig::new_constituency();
    csent_cfg.fc_shapes = vec![8];
    csent_cfg.dropout = 0.0;
    csent_cfg.batch_size = 2;
    csent_cfg.constituency_backprop = false;
    csent_cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
    csent_cfg.training = TrainingConfig::new(2)
        .with_seed(27)
        .with_monitor("weighted_f1", MetricDirection::Maximize);
    let sent_const_dir = root.join("sentiment_const");
    let (_, sent_const_rep) = SentimentTrainer::new(csent_cfg)
        .unwrap()
        .with_constituency_parser(Arc::new(const_model1))
        .train_constituency(
            const_sent_examples.clone(),
            Some(const_sent_examples),
            Some(&sent_const_dir),
        )
        .unwrap();
    assert!(sent_const_rep.best_bundle_dir.unwrap().is_dir());

    // 5. Train LangId (en vs fr) so MultilingualPipeline routes directly with it.
    let langid_examples = vec![
        LangIdExample::new("Alice visited Paris", "en").unwrap(),
        LangIdExample::new("The cat sleeps", "en").unwrap(),
        LangIdExample::new("She smiled today", "en").unwrap(),
        LangIdExample::new("Bonjour ami Lyon", "fr").unwrap(),
        LangIdExample::new("Merci beaucoup ami", "fr").unwrap(),
        LangIdExample::new("Bonjour tout le monde", "fr").unwrap(),
    ];
    let mut lid_cfg = LangIdTrainerConfig::new();
    lid_cfg.num_layers = 1;
    lid_cfg.embedding_dim = 8;
    lid_cfg.hidden_dim = 8;
    lid_cfg.batch_size = 3;
    lid_cfg.optimizer = OptimizerConfig::new("adamw", 0.08).with_weight_decay(0.0);
    lid_cfg.training = TrainingConfig::new(8)
        .with_seed(31)
        .with_monitor("accuracy", MetricDirection::Maximize)
        .with_grad_clip(Some(GradClip::max_norm(5.0)));
    let langid_dir = root.join("langid");
    let (_, langid_rep) = LangIdTrainer::new(lid_cfg)
        .unwrap()
        .train(
            langid_examples.clone(),
            Some(langid_examples),
            Some(&langid_dir),
        )
        .unwrap();
    let langid_best = langid_rep.best_bundle_dir.unwrap();

    // 6. Train MorphSeg.
    let morph_examples = vec![
        MorphSegExample::new("visited", vec!["visit".into(), "ed".into()], false).unwrap(),
        MorphSegExample::new("smiled", vec!["smil".into(), "ed".into()], false).unwrap(),
        MorphSegExample::new("sleeps", vec!["sleep".into(), "s".into()], false).unwrap(),
        MorphSegExample::new("Alice", vec!["Alice".into()], false).unwrap(),
    ];
    let mut mseg_cfg = MorphSegTrainerConfig::new("en");
    mseg_cfg.char_emb_dim = 8;
    mseg_cfg.hidden_dim = 8;
    mseg_cfg.num_layers = 1;
    mseg_cfg.dropout = 0.0;
    mseg_cfg.use_crf = true;
    mseg_cfg.batch_size = 2;
    mseg_cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
    mseg_cfg.training = TrainingConfig::new(3)
        .with_seed(37)
        .with_monitor("morpheme_f1", MetricDirection::Maximize)
        .with_grad_clip(Some(GradClip::max_norm(5.0)));
    let mseg_dir = root.join("morphseg");
    let (_, mseg_rep) = MorphSegTrainer::new(mseg_cfg)
        .unwrap()
        .train(
            morph_examples.clone(),
            Some(morph_examples),
            Some(&mseg_dir),
        )
        .unwrap();
    let mseg_best = mseg_rep.best_bundle_dir.unwrap();

    // 7. Train Coref (Path A with local HF dir + tokenizer.json).
    let mut s0_w1 = Word::new(WordId::single(1).unwrap(), "Alice");
    s0_w1.set_head(Some(2));
    let mut s0_w2 = Word::new(WordId::single(2).unwrap(), "visited");
    s0_w2.set_head(Some(0));
    let mut s0_w3 = Word::new(WordId::single(3).unwrap(), "Paris");
    s0_w3.set_head(Some(2));
    let mut s1_w1 = Word::new(WordId::single(1).unwrap(), "She");
    s1_w1.set_head(Some(2));
    let mut s1_w2 = Word::new(WordId::single(2).unwrap(), "smiled");
    s1_w2.set_head(Some(0));
    let coref_sent0 = Sentence::new(vec![
        Token::from_word(s0_w1).unwrap(),
        Token::from_word(s0_w2).unwrap(),
        Token::from_word(s0_w3).unwrap(),
    ]);
    let coref_sent1 = Sentence::new(vec![
        Token::from_word(s1_w1).unwrap(),
        Token::from_word(s1_w2).unwrap(),
    ]);
    let mut coref_doc = Document::with_text(
        vec![coref_sent0, coref_sent1],
        "Alice visited Paris She smiled",
    );
    let chain = CorefChain::new(
        0,
        vec![
            CorefMention::from_word_span(0, 0, 1).unwrap(),
            CorefMention::from_word_span(1, 0, 1).unwrap(),
        ],
        "Alice",
        Some(0),
    )
    .unwrap();
    coref_doc.set_coref(vec![chain]).unwrap();
    let coref_sample =
        CorefDocumentSample::from_document(&coref_doc, CorefHeadStrategy::DependencyOrFirst)
            .unwrap();
    let mut coref_cfg = CorefTrainerConfig::new();
    coref_cfg.bert_model_dir = Some(hf_dir.clone());
    coref_cfg.bert_window_size = 16;
    coref_cfg.embedding_size = 4;
    coref_cfg.sp_embedding_size = 4;
    coref_cfg.sp_hidden_size = 8;
    coref_cfg.sp_conv_in_channels = 4;
    coref_cfg.a_scoring_batch_size = 16;
    coref_cfg.hidden_size = 8;
    coref_cfg.n_hidden_layers = 1;
    coref_cfg.rough_k = 4;
    coref_cfg.dropout_rate = 0.0;
    coref_cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
    coref_cfg.training = TrainingConfig::new(2)
        .with_seed(41)
        .with_monitor("conll_f1", MetricDirection::Maximize)
        .with_grad_clip(Some(GradClip::max_norm(5.0)));
    let coref_dir = root.join("coref");
    let (_, coref_rep) = CorefTrainer::new(coref_cfg)
        .unwrap()
        .train_samples_or_resume(
            vec![coref_sample.clone()],
            Some(vec![coref_sample]),
            Some(&coref_dir),
            None,
        )
        .unwrap();
    let coref_best = coref_rep.best_bundle_dir.unwrap();

    // 8. Wire ALL trained best/ bundles into `stanza_resf::Pipeline` (`default_registry()`) and
    // verify inference + shared FoundationCache + `empty_words` immutability!
    let make_full_pipeline_opts = |lang: &str| -> PipelineOptions {
        default_pipeline_options(lang)
            .with_use_resources(false)
            .with_device(DeviceSpec::Cpu)
            .with_processors(
                ProcessorSpec::from_comma_separated(
                    "tokenize,ner,sentiment,morphseg,constituency,coref",
                )
                .unwrap(),
            )
            .with_processor_option("tokenize", "pretokenized", true)
            .with_processor_option("ner", "model_path", ner_best.to_string_lossy().as_ref())
            .with_processor_option("ner", "pretrain_path", pt_dir.to_string_lossy().as_ref())
            .with_processor_option(
                "sentiment",
                "model_path",
                sent_cnn_best.to_string_lossy().as_ref(),
            )
            .with_processor_option(
                "sentiment",
                "pretrain_path",
                pt_dir.to_string_lossy().as_ref(),
            )
            .with_processor_option(
                "morphseg",
                "morphseg_model_path",
                mseg_best.to_string_lossy().as_ref(),
            )
            .with_processor_option(
                "constituency",
                "model_path",
                const_ens_dir.to_string_lossy().as_ref(),
            )
            .with_processor_option(
                "constituency",
                "pretrain_path",
                pt_dir.to_string_lossy().as_ref(),
            )
            .with_processor_option("constituency", "pretagged", true)
            .with_processor_option("coref", "model_path", coref_best.to_string_lossy().as_ref())
            .with_processor_option("coref", "bert_model_dir", hf_dir.to_string_lossy().as_ref())
    };

    let pipe = Pipeline::with_options(make_full_pipeline_opts("en")).unwrap();
    // Shared FoundationCache: ner, sentiment, and constituency share a SINGLE Pretrain entry!
    let fcache = foundation_cache_from_context(pipe.context()).unwrap();
    let stats = fcache.stats().unwrap();
    assert_eq!(stats.pretrain_entries, 1);
    assert_eq!(stats.embedder_entries, 1);

    // Prepare a pre-annotated document with an empty_word to verify immutability across all 5 neural processors.
    let mut w1 = Word::new(WordId::single(1).unwrap(), "Alice");
    w1.set_upos(Some("NNP".to_string()));
    let mut w2 = Word::new(WordId::single(2).unwrap(), "visited");
    w2.set_upos(Some("VBD".to_string()));
    let mut w3 = Word::new(WordId::single(3).unwrap(), "Paris");
    w3.set_upos(Some("NNP".to_string()));
    let mut w4 = Word::new(WordId::single(4).unwrap(), ".");
    w4.set_upos(Some(".".to_string()));
    let mut test_sent = Sentence::new(vec![
        Token::from_word(w1).unwrap(),
        Token::from_word(w2).unwrap(),
        Token::from_word(w3).unwrap(),
        Token::from_word(w4).unwrap(),
    ]);
    test_sent
        .empty_words_mut()
        .push(Word::new(WordId::empty(2, 1).unwrap(), "elided"));
    let input_doc = Document::with_text(vec![test_sent], "Alice visited Paris .");

    let out_doc = pipe.process(input_doc).unwrap();
    let out_sent = &out_doc.sentences()[0];
    assert!(out_sent.sentiment().unwrap().is_some());
    assert!(out_sent.constituency().is_some());
    assert!(out_sent.tokens().iter().all(|t| t.ner().is_some()));
    assert!(out_sent.words().all(|w| w.morphemes().is_some()));
    assert_eq!(out_sent.empty_words().len(), 1);
    assert_eq!(out_sent.empty_words()[0].text(), "elided");

    // 9. Wire the trained LangId best/ bundle directly into MultilingualPipeline WITHOUT a custom LanguageDetector!
    let multi_opts = default_multilingual_options()
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_restrict(true)
        .with_allowed_languages(["en", "fr"])
        .with_lang_id_option("model_path", ConfigValue::Path(langid_best))
        .with_lang_config("en", make_full_pipeline_opts("en"))
        .with_lang_config("fr", make_full_pipeline_opts("fr"));
    let multi = MultilingualPipeline::with_options(multi_opts).unwrap();
    let multi_out = multi
        .bulk_process(vec![
            Document::with_text(Vec::new(), "Alice visited Paris"),
            Document::with_text(Vec::new(), "Bonjour ami Lyon"),
        ])
        .unwrap();
    assert_eq!(multi_out.len(), 2);
    assert!(multi_out[0].lang().is_some());
    assert!(multi_out[1].lang().is_some());
    assert!(multi_out[0].sentences()[0].constituency().is_some());
    assert!(multi_out[1].sentences()[0].sentiment().unwrap().is_some());
    let _loaded_pt = Pretrain::load(&pt_dir, &CheckpointLoadOptions::new()).unwrap();
}

#[test]
fn release_batch_convert_to_manifest_and_layer3_validate_roundtrip_e2e() {
    let tmp = TempDirGuard::new("release_e2e");
    let root = &tmp.path;
    let pt_src = root.join("legacy_models");
    let converted_root = root.join("converted_models");
    fs::create_dir_all(pt_src.join("en/tokenize")).unwrap();
    fs::create_dir_all(pt_src.join("en/pos")).unwrap();
    fs::create_dir_all(pt_src.join("en/pretrain")).unwrap();

    let cpu = ComputeDevice::cpu();
    let mut t1 = BTreeMap::new();
    t1.insert(
        "weight".to_string(),
        Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2], &cpu).unwrap(),
    );
    let mut t2 = BTreeMap::new();
    t2.insert(
        "emb".to_string(),
        Tensor::from_slice_f32(&[0.5, -0.5, 0.25, 0.75], [2, 2], &cpu).unwrap(),
    );

    write_zip_pt(&pt_src.join("en/tokenize/combined.pt"), &t1);
    write_legacy_pt(&pt_src.join("en/pos/ewt.pt"), &t1);
    write_zip_pt(&pt_src.join("en/pretrain/conll17.pt"), &t2);

    // 1. Batch-convert .pt directory (both ZIP and Legacy) to canonical safetensors bundles.
    let convert_cfg = BatchConvertConfig::new()
        .with_output_format(ConvertOutputFormat::SafetensorsBundle)
        .with_verify_roundtrip(true)
        .with_fail_fast(true);
    let conv_rep = batch_convert_directory(&pt_src, &converted_root, &convert_cfg).unwrap();
    assert_eq!(conv_rep.converted.len(), 3);
    assert_eq!(conv_rep.failures.len(), 0);
    assert!(conv_rep.converted.iter().all(|c| c.verified_roundtrip));

    // Add a default.zip in converted_root/en/ to exercise default_md5 as well.
    fs::write(
        converted_root.join("en/default.zip"),
        b"synthetic-default-zip",
    )
    .unwrap();

    // 2. Build and atomically write resources_1.15.1.json via top-level release APIs.
    let en_spec = LanguageReleaseSpec::new()
        .with_package(
            "default",
            PackageProcessors::new()
                .with_processor("tokenize", "combined")
                .with_processor("pos", "ewt"),
        )
        .with_default_processors(
            PackageProcessors::new()
                .with_processor("tokenize", "combined")
                .with_processor("pos", "ewt"),
        )
        .with_dependencies(
            "pos",
            "ewt",
            vec![ModelDependency::new("pretrain", "conll17")],
        );
    let manifest_cfg = ManifestBuildConfig::new(
        "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}",
    )
    .with_resources_version("1.15.1")
    .with_language("en", en_spec)
    .with_alias("english", "en");

    let (built_manifest, built_rep) =
        build_resource_manifest(&converted_root, &manifest_cfg).unwrap();
    assert_eq!(built_rep.language_count, 1);
    assert_eq!(built_rep.alias_count, 1);
    assert_eq!(built_rep.model_count, 3);
    assert_eq!(built_rep.default_zip_count, 1);

    let manifest_path = root.join("resources_1.15.1.json");
    let (written_manifest, write_rep) =
        write_resource_manifest(&converted_root, &manifest_path, &manifest_cfg).unwrap();
    assert_eq!(built_manifest, written_manifest);
    assert!(write_rep.format_summary().contains("models: 3"));

    // 3. Reload via layer-3 ResourceManifest::load_file and validate full referential integrity!
    let reloaded = ResourceManifest::load_file(&manifest_path).unwrap();
    reloaded.validate().unwrap();
    assert_eq!(reloaded, written_manifest);
    let (resolved_code, res) = reloaded.resolve_lang("english").unwrap();
    assert_eq!(resolved_code, "en");
    assert_eq!(res.lang_name(), Some("English"));
    assert!(res.model("pos", "ewt").is_some());
    assert!(res.model("tokenize", "combined").is_some());
    assert!(res.model("pretrain", "conll17").is_some());
}
