//! End-to-end integration tests verifying the stage-2 layer-6 `stanza` facade surface
//! (`stanza_resf::models` 13-module crate + 24 root re-exports) across:
//! 1. Compile-time `Send + Sync` static assertions for all new public models, processors,
//!    and factories plus nine-factory registry registration (`register_applied_models`,
//!    `register_models`, `default_registry`, `E301` duplicate rejection).
//! 2. `subword` (`HfSubwordTokenizer` WordPiece/BPE/Unigram + `E406` rejection),
//!    `bridge` (local HF backbone sharing & isolated `'bert_lora'` without base pollution),
//!    and `lemma::contextual` (LSTM, Multi-Head Self-Attention, Transformer inference/training
//!    and reverse-order contextual override).
//! 3. Applied 4 models (`NerModel`, `SentimentModel`, `LangIdModel`, `MorphSegModel`) across
//!    all 3 checkpoint formats (canonical `safetensors` bundle, PyTorch ZIP `.pt`, PyTorch
//!    legacy sequential `.pt`) with 5-layer `ParityReport` numerical parity.
//! 4. Differentiable `forward_loss` + `Tensor::backward()` + `Adam` 1-step parameter updates
//!    for all 4 applied models.
//! 5. Top-level facade `stanza_resf::default_multilingual_options()` WITHOUT a custom
//!    `LanguageDetector`, routing a mixed-language document batch through built-in neural
//!    `LangIdProcessor` -> `tokenize` -> `lemma` (contextual) -> `ner` (multi-package merge
//!    and `Span`) -> `sentiment` (`# sentiment` comment sync) -> `morphseg` (`Word::morphemes`),
//!    confirming original document order preservation and `empty_words` immutability.

// DD:DQ-148 — Verifies non-destructive layer-6 expansion across 13 modules with zero new workspace crates.
// DD:DQ-156 — Verifies nine-factory registry registration including applied models and built-in langid.
// DD:DQ-157 — Verifies stage-2 layer-6 top-level facade surface (24 root re-exports, no prelude).
// DD:DQ-158 — Verifies offline 3-format checkpoint parity, training steps, and multilingual applied E2E.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use stanza_resf::models::common::multi_vocab_to_checkpoint_value;
use stanza_resf::models::langid::{
    LANGID_PAD_TOKEN, LANGID_UNK_TOKEN, LangIdConfig, LangIdProcessorFactory,
};
use stanza_resf::models::lemma::{LemmaClassifierConfig, LemmaClassifierKind, LemmaConfig};
use stanza_resf::models::morphseg::{
    MorphSegConfig, MorphSegProcessorFactory, build_default_bmes_vocab,
};
use stanza_resf::models::ner::{NerConfig, NerProcessorFactory};
use stanza_resf::models::sentiment::{ConvFilterSpec, SentimentConfig, SentimentProcessorFactory};
use stanza_resf::models::tokenize::TokenizerConfig;
use stanza_resf::models::{
    Seq2SeqVocab, TokenVocab, get_or_load_contextual_embedder, register_applied_models,
};
use stanza_resf::nn::{
    Adam, CheckpointMetadata, CheckpointValue, DeterministicRng, ExecutionMode, Optimizer,
    ParityReport, SubwordTokenizer, Tolerance, TransformerConfig, TransformerEncoder,
    compare_tensor, detect_checkpoint_format, save_checkpoint, save_safetensors,
};
use stanza_resf::vocab::VOCAB_PREFIX;
use stanza_resf::{
    CharVocab, Checkpoint, CheckpointFormat, CheckpointLoadOptions, CompositeVocab, ComputeDevice,
    ConfigValue, DType, DeviceSpec, Document, FoundationCache, HfSubwordTokenizer, LangIdModel,
    LangIdProcessor, LemmaClassifierModel, LemmaModel, LemmaProcessor, MorphSegModel,
    MorphSegProcessor, MultiVocab, MultilingualPipeline, NerModel, NerProcessor, ParamStore,
    PipelineOptions, Pretrain, Processor, ProcessorSpec, Sentence, SentimentModel,
    SentimentProcessor, Tensor, Token, TokenizerModel, Vocab, VocabEntry, Word, WordId,
    default_multilingual_options, default_pipeline_options, default_registry, register_models,
};

static APPLIED_E2E_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = APPLIED_E2E_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "stanza_models_applied_facade_{prefix}_{}_{id}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn assert_send_sync<T: Send + Sync>() {}

// ---------------------------------------------------------------------------
// Pure-std PyTorch ZIP (.pt) and Legacy Sequential (.pt) writer helpers
// ---------------------------------------------------------------------------

fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
    buf.push(b'X');
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_short_binbytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.push(b'B');
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_int(buf: &mut Vec<u8>, v: i64) {
    if (0..=255).contains(&v) {
        buf.push(b'K');
        buf.push(v as u8);
    } else if i32::try_from(v).is_ok() {
        buf.push(b'J');
        buf.extend_from_slice(&(v as i32).to_le_bytes());
    } else {
        let le = v.to_le_bytes();
        buf.push(0x8a);
        buf.push(8);
        buf.extend_from_slice(&le);
    }
}

fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
    buf.push(b'c');
    buf.extend_from_slice(module.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(name.as_bytes());
    buf.push(b'\n');
}

fn push_checkpoint_value(buf: &mut Vec<u8>, val: &CheckpointValue) {
    match val {
        CheckpointValue::Null => buf.push(b'N'),
        CheckpointValue::Bool(true) => buf.push(0x88),
        CheckpointValue::Bool(false) => buf.push(0x89),
        CheckpointValue::Int(i) => push_int(buf, *i),
        CheckpointValue::Float(f) => {
            buf.push(b'G');
            buf.extend_from_slice(&f.to_be_bytes());
        }
        CheckpointValue::String(s) => push_binunicode(buf, s),
        CheckpointValue::Bytes(b) => push_short_binbytes(buf, b),
        CheckpointValue::List(items) => {
            buf.push(b']');
            buf.push(b'(');
            for item in items {
                push_checkpoint_value(buf, item);
            }
            buf.push(b'e');
        }
        CheckpointValue::Map(map) => {
            buf.push(b'}');
            buf.push(b'(');
            for (k, v) in map {
                push_binunicode(buf, k);
                push_checkpoint_value(buf, v);
            }
            buf.push(b'u');
        }
        _ => buf.push(b'N'),
    }
}

fn push_tensor_entry(
    buf: &mut Vec<u8>,
    storage_key: &str,
    tensor: &Tensor,
    storages: &mut Vec<(String, Vec<f32>)>,
) {
    let cpu_f32 = tensor
        .to_device(&ComputeDevice::cpu())
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let dims = cpu_f32.dims().to_vec();
    let vals = cpu_f32.to_vec_f32().unwrap();
    let numel = vals.len();

    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }

    push_global(buf, "torch._utils", "_rebuild_tensor_v2");
    buf.push(b'(');
    buf.push(b'(');
    push_binunicode(buf, "storage");
    push_global(buf, "torch", "FloatStorage");
    push_binunicode(buf, storage_key);
    push_binunicode(buf, "cpu");
    push_int(buf, numel as i64);
    buf.push(b't');
    buf.push(b'Q');
    push_int(buf, 0);
    buf.push(b'(');
    for &d in &dims {
        push_int(buf, d as i64);
    }
    buf.push(b't');
    buf.push(b'(');
    for &st in &strides {
        push_int(buf, st as i64);
    }
    buf.push(b't');
    buf.push(0x89);
    push_global(buf, "collections", "OrderedDict");
    buf.push(b')');
    buf.push(b'R');
    buf.push(b't');
    buf.push(b'R');

    storages.push((storage_key.to_string(), vals));
}

fn build_pt_pickle(
    weight_key: &str,
    tensors: &BTreeMap<String, Tensor>,
    top_entries: &BTreeMap<String, CheckpointValue>,
) -> (Vec<u8>, Vec<(String, Vec<f32>)>) {
    let mut pkl = Vec::new();
    let mut storages = Vec::new();

    pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);

    push_binunicode(&mut pkl, weight_key);
    pkl.extend_from_slice(b"}(");
    for (next_storage, (name, tensor)) in tensors.iter().enumerate() {
        push_binunicode(&mut pkl, name);
        let key = next_storage.to_string();
        push_tensor_entry(&mut pkl, &key, tensor, &mut storages);
    }
    pkl.push(b'u');

    for (k, v) in top_entries {
        push_binunicode(&mut pkl, k);
        push_checkpoint_value(&mut pkl, v);
    }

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

fn write_store_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let mut out = Vec::new();
    let mut central_dir = Vec::new();

    for &(name, data) in entries {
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

    std::fs::write(path, out).unwrap();
}

fn write_zip_pt(
    path: &Path,
    weight_key: &str,
    tensors: &BTreeMap<String, Tensor>,
    top_entries: &BTreeMap<String, CheckpointValue>,
) {
    let (pkl, storages) = build_pt_pickle(weight_key, tensors, top_entries);
    let mut storage_bytes: Vec<(String, Vec<u8>)> = Vec::with_capacity(storages.len());
    for (key, vals) in storages {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        storage_bytes.push((format!("archive/data/{key}"), raw));
    }
    let mut entries: Vec<(&str, &[u8])> = Vec::with_capacity(storage_bytes.len() + 2);
    entries.push(("archive/data.pkl", &pkl));
    entries.push(("archive/version", b"3\n"));
    for (name, bytes) in &storage_bytes {
        entries.push((name.as_str(), bytes.as_slice()));
    }
    write_store_zip(path, &entries);
}

fn write_legacy_pt(
    path: &Path,
    weight_key: &str,
    tensors: &BTreeMap<String, Tensor>,
    top_entries: &BTreeMap<String, CheckpointValue>,
) {
    let (root_pkl, storages) = build_pt_pickle(weight_key, tensors, top_entries);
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
    std::fs::write(path, stream).unwrap();
}

// ---------------------------------------------------------------------------
// Synthetic small fixture builders
// ---------------------------------------------------------------------------

fn snapshot_params(store: &ParamStore) -> BTreeMap<String, Vec<f32>> {
    let mut out = BTreeMap::new();
    for (name, param) in store.trainable_params().unwrap() {
        out.insert(name, param.as_eval_tensor().to_vec_f32().unwrap());
    }
    out
}

fn count_changed_params(
    before: &BTreeMap<String, Vec<f32>>,
    after: &BTreeMap<String, Vec<f32>>,
) -> usize {
    let mut changed = 0usize;
    for (k, v_before) in before {
        if let Some(v_after) = after.get(k)
            && v_before
                .iter()
                .zip(v_after.iter())
                .any(|(a, b)| (a - b).abs() > 1e-12)
        {
            changed += 1;
        }
    }
    changed
}

fn write_tiny_hf_dir(dir: &Path, model_type: &str) {
    let is_roberta = model_type == "roberta";
    let pad_id = if is_roberta { 1 } else { 0 };
    let cfg_json = format!(
        r#"{{
            "model_type": "{model_type}",
            "vocab_size": 16,
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
            "type_vocab_size": {},
            "pad_token_id": {pad_id},
            "hidden_dropout_prob": 0.0,
            "attention_probs_dropout_prob": 0.0
        }}"#,
        if is_roberta { 1 } else { 2 }
    );
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();

    let tok_json = r#"{
        "normalizer": { "type": "Lowercase" },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0,
                "<pad>": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "[UNK]": 4,
                "he": 5,
                "'": 6,
                "s": 7,
                "happy": 8,
                "eaten": 9,
                "alice": 10,
                "paris": 11,
                "-": 12
            }
        },
        "post_processor": {
            "type": "BertProcessing",
            "cls": ["[CLS]", 2],
            "sep": ["[SEP]", 3]
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

    let dev = ComputeDevice::cpu();
    let store = ParamStore::new(dev, DType::F32);
    let mut rng = DeterministicRng::from_u64(4242);
    let mut tcfg = TransformerConfig::new(16, 8, 2, 2, 16, 32)
        .with_pad_token_id(pad_id)
        .with_hidden_dropout_prob(0.0)
        .with_attention_probs_dropout_prob(0.0);
    if is_roberta {
        tcfg = tcfg.with_type_vocab_size(1).with_position_offset(2);
    }
    let _enc = TransformerEncoder::new(&store.scope(""), tcfg, &mut rng).unwrap();
    let mut prefixed = BTreeMap::new();
    for (k, v) in store.export_tensors().unwrap() {
        prefixed.insert(format!("{model_type}.{k}"), v);
    }
    save_safetensors(
        dir.join("model.safetensors"),
        &prefixed,
        &CheckpointMetadata::new(),
    )
    .unwrap();
}

fn build_shared_pretrain(dev: &ComputeDevice) -> Arc<Pretrain> {
    let words = [
        "alice",
        "visited",
        "paris",
        "he",
        "'s",
        "happy",
        "eaten",
        "unbelievable",
        "bonjour",
        "monde",
        "marie",
        "aime",
        "lyon",
        ".",
    ];
    let vocab = Vocab::from_units(words, "en", true);
    let n = vocab.len();
    let emb_dim = 6usize;
    let data: Vec<f32> = (0..n * emb_dim)
        .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.1)
        .collect();
    let emb = Tensor::from_slice_f32(&data, [n, emb_dim], dev).unwrap();
    Arc::new(Pretrain::from_parts(vocab, emb).unwrap())
}

fn build_small_ner(dev: &ComputeDevice, pt: Arc<Pretrain>, seed: u64) -> NerModel {
    let mut mv = MultiVocab::new();
    mv.insert("word", VocabEntry::Base(pt.vocab().clone()));
    mv.insert(
        "delta",
        VocabEntry::Base(Vocab::from_units(
            ["alice", "paris", "marie", "lyon"],
            "en",
            true,
        )),
    );
    mv.insert(
        "char",
        VocabEntry::Char(CharVocab::build_from_texts(
            ["Alice", "visited", "Paris", "Marie", "aime", "Lyon", "."],
            "en",
            0,
            false,
        )),
    );
    let tag_comp = CompositeVocab::build_positional(
        ["O", "S-PER", "B-PER", "E-PER", "S-LOC", "B-LOC", "E-LOC"],
        "en",
        "|",
    );
    mv.insert("tag", VocabEntry::Composite(tag_comp));

    let mut cfg = NerConfig::new("en");
    cfg.word_emb_dim = pt.emb_dim();
    cfg.char = true;
    cfg.charlm = false;
    cfg.char_emb_dim = 4;
    cfg.char_hidden_dim = 6;
    cfg.hidden_dim = 8;
    cfg.num_layers = 1;
    cfg.dropout = 0.0;
    cfg.word_dropout = 0.0;
    cfg.locked_dropout = 0.0;
    cfg.input_transform = true;

    let mut rng = DeterministicRng::from_u64(seed);
    NerModel::new(cfg, mv, Some(pt), None, None, None, dev.clone(), &mut rng).unwrap()
}

fn build_small_sentiment(dev: &ComputeDevice, pt: Arc<Pretrain>, seed: u64) -> SentimentModel {
    let mut cfg = SentimentConfig::new(3);
    cfg.filter_sizes = vec![ConvFilterSpec::OneDim(2), ConvFilterSpec::OneDim(3)];
    cfg.filter_channels = vec![4, 4];
    cfg.fc_shapes = vec![6];
    cfg.bilstm = true;
    cfg.bilstm_hidden_dim = 6;
    cfg.dropout = 0.0;

    let labels = vec!["0".to_string(), "1".to_string(), "2".to_string()];
    let mut rng = DeterministicRng::from_u64(seed);
    SentimentModel::new(
        cfg,
        labels,
        pt,
        None,
        None,
        None,
        None,
        dev.clone(),
        &mut rng,
    )
    .unwrap()
}

fn build_small_langid(dev: &ComputeDevice, seed: u64) -> LangIdModel {
    let mut char_to_idx = BTreeMap::new();
    char_to_idx.insert(LANGID_PAD_TOKEN.to_string(), 0);
    char_to_idx.insert(LANGID_UNK_TOKEN.to_string(), 1);
    for (i, ch) in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .,'éàç"
        .chars()
        .enumerate()
    {
        char_to_idx.insert(ch.to_string(), i + 2);
    }
    let mut tag_to_idx = BTreeMap::new();
    tag_to_idx.insert("en".to_string(), 0);
    tag_to_idx.insert("fr".to_string(), 1);

    let mut cfg = LangIdConfig::new();
    cfg.num_layers = 1;
    cfg.embedding_dim = 8;
    cfg.hidden_dim = 10;
    cfg.dropout = 0.0;
    let mut rng = DeterministicRng::from_u64(seed);
    LangIdModel::new(cfg, char_to_idx, tag_to_idx, dev.clone(), &mut rng).unwrap()
}

fn build_small_morphseg(dev: &ComputeDevice, seed: u64) -> MorphSegModel {
    let cv = CharVocab::build_from_texts(
        [
            "alice",
            "visited",
            "paris",
            "unbelievable",
            "marie",
            "aime",
            "lyon",
        ],
        "en",
        0,
        false,
    );
    let tv = build_default_bmes_vocab();
    let mut mv = MultiVocab::new();
    mv.insert("char", VocabEntry::Char(cv));
    mv.insert("tag", VocabEntry::Base(tv));

    let mut cfg = MorphSegConfig::new("en");
    cfg.char_emb_dim = 6;
    cfg.hidden_dim = 8;
    cfg.num_layers = 1;
    cfg.dropout = 0.0;
    cfg.use_crf = true;
    let mut rng = DeterministicRng::from_u64(seed);
    MorphSegModel::new(cfg, mv, dev.clone(), &mut rng).unwrap()
}

// ---------------------------------------------------------------------------
// Test 1: Send + Sync static assertions & stage-2 facade / registry surface
// ---------------------------------------------------------------------------

#[test]
fn facade_applied_types_are_send_sync_and_registry_has_nine_neural_factories() {
    // Models & configs
    assert_send_sync::<HfSubwordTokenizer>();
    assert_send_sync::<LemmaClassifierConfig>();
    assert_send_sync::<LemmaClassifierKind>();
    assert_send_sync::<LemmaClassifierModel>();
    assert_send_sync::<NerConfig>();
    assert_send_sync::<NerModel>();
    assert_send_sync::<SentimentConfig>();
    assert_send_sync::<SentimentModel>();
    assert_send_sync::<LangIdConfig>();
    assert_send_sync::<LangIdModel>();
    assert_send_sync::<MorphSegConfig>();
    assert_send_sync::<MorphSegModel>();

    // Processors
    assert_send_sync::<NerProcessor>();
    assert_send_sync::<SentimentProcessor>();
    assert_send_sync::<LangIdProcessor>();
    assert_send_sync::<MorphSegProcessor>();

    // Factories
    assert_send_sync::<NerProcessorFactory>();
    assert_send_sync::<SentimentProcessorFactory>();
    assert_send_sync::<LangIdProcessorFactory>();
    assert_send_sync::<MorphSegProcessorFactory>();

    // Verify 9 neural factories + 2 built-ins in default_registry().
    let reg = default_registry();
    for name in [
        "tokenize",
        "mwt",
        "pos",
        "lemma",
        "depparse",
        "ner",
        "sentiment",
        "langid",
        "morphseg",
    ] {
        assert!(reg.contains(name, None), "missing neural factory '{name}'");
    }
    assert!(reg.contains("tokenize", Some("pretokenized")));
    assert!(reg.contains("lemma", Some("identity")));

    // Verify register_applied_models + register_models atomic E301 duplicate rejection.
    let mut custom = stanza_resf::ProcessorRegistry::empty();
    register_applied_models(&mut custom).unwrap();
    let err = register_models(&mut custom).expect_err("duplicate registration must return E301");
    assert_eq!(err.code(), "E301");
    assert!(!custom.contains("tokenize", None));

    let _opts = default_pipeline_options("en");
    let _multi = default_multilingual_options();
}

// ---------------------------------------------------------------------------
// Test 2: subword, bridge HF/LoRA isolation, and lemma::contextual variants
// ---------------------------------------------------------------------------

#[test]
fn subword_bridge_hf_lora_isolation_and_lemma_contextual_variants() {
    // 2A. HfSubwordTokenizer: WordPiece (+ fix_blank_tokens), BPE, Unigram, E406 rejection.
    let wp = HfSubwordTokenizer::from_json_str(
        r###"{
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "Whitespace" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": { "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "play": 4, "##ing": 5, "-": 6 }
            },
            "post_processor": { "type": "BertProcessing", "cls": ["[CLS]", 2], "sep": ["[SEP]", 3] }
        }"###,
    )
    .unwrap();
    let tok_sent = wp
        .tokenize_sentence(&["Playing".to_string(), "   ".to_string()])
        .unwrap();
    assert_eq!(tok_sent.word_spans.len(), 2);
    // Blank word must be rescued via fix_blank_tokens ("-" -> id 6).
    let blank_span = &tok_sent.word_spans[1];
    assert_eq!(tok_sent.input_ids[blank_span.start], 6);

    let bpe = HfSubwordTokenizer::from_json_str(
        r#"{
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": { "<unk>": 0, "c": 1, "a": 2, "t": 3, "ca": 4, "cat": 5 },
                "merges": ["c a", "ca t"]
            }
        }"#,
    )
    .unwrap();
    let bpe_sent = bpe.tokenize_sentence(&["cat".to_string()]).unwrap();
    assert_eq!(bpe_sent.input_ids, vec![5]);

    let unigram = HfSubwordTokenizer::from_json_str(
        r#"{
            "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "add_prefix_space": true },
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [["<unk>", 0.0], ["▁cat", -1.0], ["▁", -5.0], ["c", -5.0], ["a", -5.0], ["t", -5.0]]
            }
        }"#,
    )
    .unwrap();
    let uni_sent = unigram.tokenize_sentence(&["cat".to_string()]).unwrap();
    assert_eq!(uni_sent.input_ids, vec![1]);

    let bad_json = HfSubwordTokenizer::from_json_str("{not valid json");
    assert_eq!(bad_json.unwrap_err().code(), "E406");
    let unsupported =
        HfSubwordTokenizer::from_json_str(r#"{"model": {"type": "WordLevel", "vocab": {}}}"#);
    assert_eq!(unsupported.unwrap_err().code(), "E406");

    // 2B. Bridge local HF sharing & isolated 'bert_lora' without polluting shared base.
    let dir = temp_dir("hf_lora_contextual");
    let hf_dir = dir.join("hf_bert");
    std::fs::create_dir_all(&hf_dir).unwrap();
    write_tiny_hf_dir(&hf_dir, "bert");

    let dev = ComputeDevice::cpu();
    let cache = FoundationCache::new();
    let base1 =
        get_or_load_contextual_embedder(&cache, &hf_dir, None, None, Some(2), &dev).unwrap();
    let base2 =
        get_or_load_contextual_embedder(&cache, &hf_dir, None, None, Some(2), &dev).unwrap();
    assert!(Arc::ptr_eq(&base1, &base2));

    let probe = vec![vec![
        "He".to_string(),
        "'s".to_string(),
        "happy".to_string(),
    ]];
    let base_before = base1.embed_sentences(&probe, ExecutionMode::Eval).unwrap()[0].clone();

    let lora_dir = dir.join("lora_adapter");
    let mut lora_meta = CheckpointMetadata::new();
    lora_meta
        .config
        .insert("lora_rank".to_string(), CheckpointValue::Int(2));
    lora_meta
        .config
        .insert("lora_alpha".to_string(), CheckpointValue::Float(4.0));
    let mut lora_ckpt =
        Checkpoint::new(CheckpointFormat::SafetensorsBundle).with_metadata(lora_meta);
    let a_vals: Vec<f32> = (0..16)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let b_vals: Vec<f32> = (0..16)
        .map(|i| if i % 3 == 0 { 0.5 } else { -0.25 })
        .collect();
    lora_ckpt.insert_tensor(
        "bert_lora.base_model.model.encoder.layer.0.attention.self.query.lora_A.weight",
        Tensor::from_slice_f32(&a_vals, [2, 8], &dev).unwrap(),
    );
    lora_ckpt.insert_tensor(
        "bert_lora.base_model.model.encoder.layer.0.attention.self.query.lora_B.weight",
        Tensor::from_slice_f32(&b_vals, [8, 2], &dev).unwrap(),
    );
    save_checkpoint(&lora_dir, &lora_ckpt).unwrap();

    let lora_emb =
        get_or_load_contextual_embedder(&cache, &hf_dir, Some(&lora_dir), None, Some(2), &dev)
            .unwrap();
    assert!(!Arc::ptr_eq(&base1, &lora_emb));
    let base_after = base1.embed_sentences(&probe, ExecutionMode::Eval).unwrap()[0].clone();
    let mut parity = ParityReport::new();
    parity.insert(
        compare_tensor(
            "hf.base_unpolluted",
            &base_before,
            &base_after,
            Tolerance::forward_f32(),
        )
        .unwrap(),
    );
    assert!(parity.all_passed());

    let lora_out = lora_emb
        .embed_sentences(&probe, ExecutionMode::Eval)
        .unwrap()[0]
        .to_vec_f32()
        .unwrap();
    let base_vals = base_before.to_vec_f32().unwrap();
    let max_delta = base_vals
        .iter()
        .zip(lora_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_delta > 1e-3,
        "LoRA adapter must alter contextual embeddings"
    );

    // 2C. lemma::contextual — LSTM, Multi-Head Self-Attention, Transformer inference & training.
    let pt = build_shared_pretrain(&dev);
    let mut label_dec = BTreeMap::new();
    label_dec.insert("be".to_string(), 0usize);
    label_dec.insert("have".to_string(), 1usize);
    let mut target_words = BTreeSet::new();
    target_words.insert("'s".to_string());
    let mut target_upos = BTreeSet::new();
    target_upos.insert("AUX".to_string());
    let mut known_words: Vec<String> = VOCAB_PREFIX.iter().map(|s| (*s).to_string()).collect();
    known_words.extend(
        ["he", "'s", "happy", "eaten"]
            .into_iter()
            .map(str::to_string),
    );
    let mut upos_to_id = BTreeMap::new();
    for (i, u) in VOCAB_PREFIX.iter().enumerate() {
        upos_to_id.insert((*u).to_string(), i);
    }
    upos_to_id.insert("PRON".to_string(), 4);
    upos_to_id.insert("AUX".to_string(), 5);
    upos_to_id.insert("ADJ".to_string(), 6);
    upos_to_id.insert("VERB".to_string(), 7);

    let sents = vec![
        vec!["He".to_string(), "'s".to_string(), "happy".to_string()],
        vec!["He".to_string(), "'s".to_string(), "eaten".to_string()],
    ];
    let tags = vec![
        vec!["PRON".to_string(), "AUX".to_string(), "ADJ".to_string()],
        vec!["PRON".to_string(), "AUX".to_string(), "VERB".to_string()],
    ];

    // LSTM (num_heads == 0)
    let mut rng = DeterministicRng::from_u64(11);
    let mut lstm_cfg = LemmaClassifierConfig::lstm(8);
    lstm_cfg.upos_emb_dim = 4;
    lstm_cfg.mlp_hidden_dim = 8;
    let lstm_clf = LemmaClassifierModel::new_lstm(
        lstm_cfg,
        label_dec.clone(),
        target_words.clone(),
        target_upos.clone(),
        known_words.clone(),
        Some(upos_to_id.clone()),
        Arc::clone(&pt),
        None,
        None,
        dev.clone(),
        &mut rng,
    )
    .unwrap();
    let before = snapshot_params(lstm_clf.param_store());
    let loss = lstm_clf
        .forward_loss(&[1, 1], &sents, &tags, &[0, 1], &mut rng)
        .unwrap();
    assert!(loss.to_scalar_f32().unwrap().is_finite());
    let grads = loss.backward().unwrap();
    let mut opt = Adam::new(1e-2).unwrap();
    opt.step(lstm_clf.param_store(), &grads).unwrap();
    assert!(count_changed_params(&before, &snapshot_params(lstm_clf.param_store())) > 0);

    // Causal Multi-Head Self-Attention (num_heads == 2)
    let mut attn_cfg = LemmaClassifierConfig::lstm(8);
    attn_cfg.num_heads = 2;
    attn_cfg.upos_emb_dim = 4;
    attn_cfg.mlp_hidden_dim = 8;
    let attn_clf = LemmaClassifierModel::new_lstm(
        attn_cfg,
        label_dec.clone(),
        target_words.clone(),
        target_upos.clone(),
        known_words,
        Some(upos_to_id),
        Arc::clone(&pt),
        None,
        None,
        dev.clone(),
        &mut rng,
    )
    .unwrap();
    let before_a = snapshot_params(attn_clf.param_store());
    let loss_a = attn_clf
        .forward_loss(&[1, 1], &sents, &tags, &[0, 1], &mut rng)
        .unwrap();
    let grads_a = loss_a.backward().unwrap();
    let mut opt_a = Adam::new(1e-2).unwrap();
    opt_a.step(attn_clf.param_store(), &grads_a).unwrap();
    assert!(count_changed_params(&before_a, &snapshot_params(attn_clf.param_store())) > 0);

    // Transformer backbone
    let mut tf_cfg = LemmaClassifierConfig::transformer(hf_dir.to_string_lossy().as_ref());
    tf_cfg.mlp_hidden_dim = 8;
    let tf_clf = LemmaClassifierModel::new_transformer(
        tf_cfg,
        label_dec,
        target_words,
        target_upos,
        Arc::clone(&base1),
        dev.clone(),
        &mut rng,
    )
    .unwrap();
    let before_t = snapshot_params(tf_clf.param_store());
    let loss_t = tf_clf
        .forward_loss(&[1, 1], &sents, &tags, &[0, 1], &mut rng)
        .unwrap();
    let grads_t = loss_t.backward().unwrap();
    let mut opt_t = Adam::new(1e-2).unwrap();
    opt_t.step(tf_clf.param_store(), &grads_t).unwrap();
    assert!(count_changed_params(&before_t, &snapshot_params(tf_clf.param_store())) > 0);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Test 3: Applied 4 models 3-format checkpoint compatibility & ParityReport
// ---------------------------------------------------------------------------

#[test]
fn applied_four_models_three_format_checkpoints_and_parity() {
    let dir = temp_dir("three_formats");
    let dev = ComputeDevice::cpu();
    let load_opts = CheckpointLoadOptions::new().with_device(dev.clone());
    let pt = build_shared_pretrain(&dev);

    // 1. NerModel (bundle, ZIP .pt, legacy .pt)
    {
        let ner = build_small_ner(&dev, Arc::clone(&pt), 101);
        let sample = vec![vec![
            "Alice".to_string(),
            "visited".to_string(),
            "Paris".to_string(),
        ]];
        let ref_logits = ner.forward(&sample, ExecutionMode::Eval, None).unwrap();

        let bundle_dir = dir.join("ner_bundle");
        let zip_pt = dir.join("ner_zip.pt");
        let legacy_pt = dir.join("ner_legacy.pt");
        ner.save_bundle(&bundle_dir).unwrap();

        let ckpt = ner.to_checkpoint().unwrap();
        let mut top = BTreeMap::new();
        top.insert(
            "config".to_string(),
            CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        top.insert(
            "vocab".to_string(),
            multi_vocab_to_checkpoint_value(ckpt.vocab.as_ref().unwrap()),
        );
        write_zip_pt(&zip_pt, "model", &ckpt.tensors, &top);
        write_legacy_pt(&legacy_pt, "model", &ckpt.tensors, &top);

        assert_eq!(
            detect_checkpoint_format(&bundle_dir).unwrap(),
            CheckpointFormat::SafetensorsBundle
        );
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&legacy_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        for (label, path) in [
            ("bundle", &bundle_dir),
            ("zip", &zip_pt),
            ("legacy", &legacy_pt),
        ] {
            let loaded = NerModel::load(
                path,
                dev.clone(),
                &load_opts,
                Some(Arc::clone(&pt)),
                None,
                None,
                None,
            )
            .unwrap();
            let got = loaded.forward(&sample, ExecutionMode::Eval, None).unwrap();
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    format!("ner.{label}"),
                    &ref_logits[0],
                    &got[0],
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            assert!(report.all_passed(), "NER {label} parity failed: {report:?}");
        }
    }

    // 2. SentimentModel (bundle, ZIP .pt with nested 'params', legacy .pt)
    {
        let sent_model = build_small_sentiment(&dev, Arc::clone(&pt), 202);
        let sample = vec![vec![
            "Alice".to_string(),
            "visited".to_string(),
            "Paris".to_string(),
        ]];
        let ref_logits = sent_model
            .forward(&sample, ExecutionMode::Eval, None)
            .unwrap();

        let bundle_dir = dir.join("sent_bundle");
        let zip_pt = dir.join("sent_zip.pt");
        let legacy_pt = dir.join("sent_legacy.pt");
        sent_model.save_bundle(&bundle_dir).unwrap();

        let ckpt = sent_model.to_checkpoint().unwrap();
        let mut params_map = BTreeMap::new();
        params_map.insert(
            "config".to_string(),
            CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        for (k, v) in &ckpt.metadata.extras {
            params_map.insert(k.clone(), v.clone());
        }
        write_zip_pt(&zip_pt, "params", &ckpt.tensors, &params_map);
        write_legacy_pt(&legacy_pt, "params", &ckpt.tensors, &params_map);

        assert_eq!(
            detect_checkpoint_format(&bundle_dir).unwrap(),
            CheckpointFormat::SafetensorsBundle
        );
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&legacy_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        for (label, path) in [
            ("bundle", &bundle_dir),
            ("zip", &zip_pt),
            ("legacy", &legacy_pt),
        ] {
            let loaded = SentimentModel::load(
                path,
                dev.clone(),
                &load_opts,
                Arc::clone(&pt),
                None,
                None,
                None,
            )
            .unwrap();
            let got = loaded.forward(&sample, ExecutionMode::Eval, None).unwrap();
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    format!("sentiment.{label}"),
                    &ref_logits,
                    &got,
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            assert!(
                report.all_passed(),
                "Sentiment {label} parity failed: {report:?}"
            );
        }
    }

    // 3. LangIdModel (bundle, ZIP .pt with 'model_state_dict' + top-level keys, legacy .pt)
    {
        let langid = build_small_langid(&dev, 303);
        let batch = langid
            .encode_equal_length_texts(&["Alice", "Marie"])
            .unwrap();
        let ref_logits = langid.forward(&batch, ExecutionMode::Eval, None).unwrap();

        let bundle_dir = dir.join("langid_bundle");
        let zip_pt = dir.join("langid_zip.pt");
        let legacy_pt = dir.join("langid_legacy.pt");
        langid.save(&bundle_dir).unwrap();

        let ckpt = langid.to_checkpoint().unwrap();
        let mut top = BTreeMap::new();
        for (k, v) in &ckpt.metadata.extras {
            top.insert(k.clone(), v.clone());
        }
        for key in ["num_layers", "embedding_dim", "hidden_dim"] {
            if let Some(val) = ckpt.metadata.config.get(key) {
                top.insert(key.to_string(), val.clone());
            }
        }
        write_zip_pt(&zip_pt, "model_state_dict", &ckpt.tensors, &top);
        write_legacy_pt(&legacy_pt, "model_state_dict", &ckpt.tensors, &top);

        assert_eq!(
            detect_checkpoint_format(&bundle_dir).unwrap(),
            CheckpointFormat::SafetensorsBundle
        );
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&legacy_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        for (label, path) in [
            ("bundle", &bundle_dir),
            ("zip", &zip_pt),
            ("legacy", &legacy_pt),
        ] {
            let loaded = LangIdModel::load(path, dev.clone(), &load_opts).unwrap();
            let got = loaded.forward(&batch, ExecutionMode::Eval, None).unwrap();
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    format!("langid.{label}"),
                    &ref_logits,
                    &got,
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            assert!(
                report.all_passed(),
                "LangId {label} parity failed: {report:?}"
            );
        }
    }

    // 4. MorphSegModel (bundle, ZIP .pt, legacy .pt)
    {
        let mseg = build_small_morphseg(&dev, 404);
        let words = ["unbelievable", "visited"];
        let lengths = [12usize, 7usize];
        let mut flat = vec![0u32; 2 * 12];
        for (r, w) in words.iter().enumerate() {
            for (c, ch) in w.chars().enumerate() {
                flat[r * 12 + c] = mseg.char_vocab().char2id(ch) as u32;
            }
        }
        let char_t = Tensor::from_slice_u32(&flat, [2, 12], &dev).unwrap();
        let ref_em = mseg
            .forward(&char_t, &lengths, ExecutionMode::Eval, None)
            .unwrap();

        let bundle_dir = dir.join("morphseg_bundle");
        let zip_pt = dir.join("morphseg_zip.pt");
        let legacy_pt = dir.join("morphseg_legacy.pt");
        mseg.save(&bundle_dir).unwrap();

        let ckpt = mseg.to_checkpoint().unwrap();
        let mut top = BTreeMap::new();
        top.insert(
            "config".to_string(),
            CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        top.insert(
            "vocab".to_string(),
            multi_vocab_to_checkpoint_value(ckpt.vocab.as_ref().unwrap()),
        );
        write_zip_pt(&zip_pt, "model", &ckpt.tensors, &top);
        write_legacy_pt(&legacy_pt, "model", &ckpt.tensors, &top);

        assert_eq!(
            detect_checkpoint_format(&bundle_dir).unwrap(),
            CheckpointFormat::SafetensorsBundle
        );
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&legacy_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        for (label, path) in [
            ("bundle", &bundle_dir),
            ("zip", &zip_pt),
            ("legacy", &legacy_pt),
        ] {
            let loaded = MorphSegModel::load(path, dev.clone(), &load_opts).unwrap();
            let got = loaded
                .forward(&char_t, &lengths, ExecutionMode::Eval, None)
                .unwrap();
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    format!("morphseg.{label}"),
                    &ref_em,
                    &got,
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            assert!(
                report.all_passed(),
                "MorphSeg {label} parity failed: {report:?}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Test 4: Applied 4 models forward_loss + backward() + Adam 1-step updates
// ---------------------------------------------------------------------------

#[test]
fn applied_four_models_forward_loss_backward_and_adam_step() {
    let dev = ComputeDevice::cpu();
    let pt = build_shared_pretrain(&dev);

    // 1. NerModel
    {
        let ner = build_small_ner(&dev, Arc::clone(&pt), 511);
        let before = snapshot_params(ner.param_store());
        let sents = vec![vec![
            "Alice".to_string(),
            "visited".to_string(),
            "Paris".to_string(),
        ]];
        let gold = vec![vec![
            vec!["S-PER".to_string()],
            vec!["O".to_string()],
            vec!["S-LOC".to_string()],
        ]];
        let mut rng = DeterministicRng::from_u64(1);
        let loss = ner.forward_loss(&sents, &gold, &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(ner.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        assert!(count_changed_params(&before, &snapshot_params(ner.param_store())) > 0);
    }

    // 2. SentimentModel
    {
        let sent_model = build_small_sentiment(&dev, Arc::clone(&pt), 512);
        let before = snapshot_params(sent_model.param_store());
        let sents = vec![
            vec![
                "Alice".to_string(),
                "visited".to_string(),
                "Paris".to_string(),
            ],
            vec!["He".to_string(), "'s".to_string(), "happy".to_string()],
        ];
        let mut rng = DeterministicRng::from_u64(2);
        let loss = sent_model.forward_loss(&sents, &[2, 1], &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(sent_model.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        assert!(count_changed_params(&before, &snapshot_params(sent_model.param_store())) > 0);
    }

    // 3. LangIdModel
    {
        let langid = build_small_langid(&dev, 513);
        let before = snapshot_params(langid.param_store());
        let batch = langid
            .encode_equal_length_texts(&["Alice", "Marie"])
            .unwrap();
        let loss = langid.forward_loss(&batch, &[0, 1], None).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(langid.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        assert!(count_changed_params(&before, &snapshot_params(langid.param_store())) > 0);
    }

    // 4. MorphSegModel
    {
        let mseg = build_small_morphseg(&dev, 514);
        let before = snapshot_params(mseg.param_store());
        let mut rng = DeterministicRng::from_u64(4);
        let loss = mseg
            .forward_loss(
                &["unbelievable", "visited"],
                &[vec!["un", "believ", "able"], vec!["visit", "ed"]],
                Some(&mut rng),
            )
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(mseg.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        assert!(count_changed_params(&before, &snapshot_params(mseg.param_store())) > 0);
    }
}

// ---------------------------------------------------------------------------
// Test 5: Multilingual facade E2E with built-in neural LangIdProcessor
// ---------------------------------------------------------------------------

fn train_tiny_tokenizer(
    lang: &str,
    text: &str,
    targets: &[i64],
    dev: &ComputeDevice,
    seed: u64,
) -> TokenizerModel {
    let chars: Vec<String> = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .,'éàç\n"
        .chars()
        .map(|c| c.to_string())
        .collect();
    let vocab = TokenVocab::from_units(chars, lang);
    let mut cfg = TokenizerConfig::new(lang, vocab.len());
    cfg.emb_dim = 6;
    cfg.hidden_dim = 8;
    cfg.rnn_layers = 1;
    cfg.dropout = 0.0;
    cfg.feat_dropout = 0.0;
    cfg.hierarchical = false;
    cfg.conv_res = None;
    cfg.use_mwt = false;

    let mut rng = DeterministicRng::from_u64(seed);
    let tok = TokenizerModel::new(cfg, vocab, dev.clone(), &mut rng).unwrap();

    let raw_chars: Vec<char> = text.chars().collect();
    let norm_chars: Vec<usize> = raw_chars.iter().map(|&c| tok.vocab().char2id(c)).collect();
    let feats_2d = stanza_resf::models::tokenize::features::extract_paragraph_features(
        &raw_chars,
        &tok.config().feat_funcs,
        None,
        tok.config().num_dict_feat,
    )
    .unwrap();
    let feats_flat: Vec<f32> = feats_2d.into_iter().flatten().collect();
    let seq_len = norm_chars.len();
    assert_eq!(seq_len, targets.len());

    let ids_u32: Vec<u32> = norm_chars.iter().map(|&id| id as u32).collect();
    let ids_t = Tensor::from_slice_u32(&ids_u32, [1, seq_len], dev).unwrap();
    let feats_t =
        Tensor::from_slice_f32(&feats_flat, [1, seq_len, tok.config().feat_dim], dev).unwrap();

    let mut opt = Adam::new(0.08).unwrap();
    for _ in 0..80 {
        let loss = tok
            .forward_loss(&ids_t, &feats_t, &[seq_len], targets, None, &mut rng)
            .unwrap();
        let grads = loss.backward().unwrap();
        opt.step(tok.param_store(), &grads).unwrap();
    }
    tok
}

fn build_lemma_with_contextual(
    lang: &str,
    pt: Arc<Pretrain>,
    target_word: &str,
    override_lemma: &str,
    dev: &ComputeDevice,
    seed: u64,
) -> LemmaModel {
    let chars: Vec<String> = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .,'éàç"
        .chars()
        .map(|c| c.to_string())
        .collect();
    let char_vocab = Seq2SeqVocab::from_units(chars, lang);
    let pos_vocab = Seq2SeqVocab::from_units(["_", "NOUN", "VERB", "PROPN"], lang);

    let mut cfg = LemmaConfig::new(lang, char_vocab.len(), pos_vocab.len());
    cfg.use_pos = false;
    cfg.emb_dim = 6;
    cfg.pos_dim = 4;
    cfg.hidden_dim = 8;
    cfg.num_layers = 1;
    cfg.dropout = 0.0;
    cfg.emb_dropout = 0.0;
    cfg.beam_size = 1;
    cfg.ensemble_dict = true;

    let mut pos_dict: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut star = BTreeMap::new();
    star.insert("Alice".to_string(), "Alice".to_string());
    star.insert("visited".to_string(), "visit".to_string());
    star.insert("Paris".to_string(), "Paris".to_string());
    star.insert("Marie".to_string(), "Marie".to_string());
    star.insert("aime".to_string(), "aimer".to_string());
    star.insert("Lyon".to_string(), "Lyon".to_string());
    star.insert(".".to_string(), ".".to_string());
    pos_dict.insert("*".to_string(), star);

    let mut rng = DeterministicRng::from_u64(seed);
    let lemma =
        LemmaModel::new(cfg, char_vocab, pos_vocab, pos_dict, dev.clone(), &mut rng).unwrap();

    // Attach a contextual LemmaClassifierModel that deterministically overrides `target_word`.
    let mut clf_cfg = LemmaClassifierConfig::lstm(6);
    clf_cfg.upos_emb_dim = 0;
    clf_cfg.mlp_hidden_dim = 6;
    let mut target_words = BTreeSet::new();
    target_words.insert(target_word.to_lowercase());
    let mut target_upos = BTreeSet::new();
    target_upos.insert("_".to_string());
    let mut known_words: Vec<String> = VOCAB_PREFIX.iter().map(|s| (*s).to_string()).collect();
    known_words.extend(
        ["alice", "visited", "paris", "marie", "aime", "lyon"]
            .into_iter()
            .map(str::to_string),
    );
    let mut label_dec = BTreeMap::new();
    label_dec.insert(override_lemma.to_string(), 0usize);
    label_dec.insert("other_lemma".to_string(), 1usize);
    let clf = LemmaClassifierModel::new_lstm(
        clf_cfg,
        label_dec,
        target_words,
        target_upos,
        known_words,
        None,
        pt,
        None,
        None,
        dev.clone(),
        &mut rng,
    )
    .unwrap();
    // Bias classifier output strongly toward index 0 (`override_lemma`).
    let out_bias = clf.param_store().get("mlp.2.bias").unwrap().unwrap();
    out_bias
        .set(&Tensor::from_slice_f32(&[8.0, -8.0], [2], dev).unwrap())
        .unwrap();

    lemma.with_contextual_lemmatizers(vec![Arc::new(clf)])
}

fn bias_ner_to_tag(ner: &NerModel, tag_str: &str, dev: &ComputeDevice) {
    let tag_vocab = ner.tag_vocab().get_positional_vocab(0).unwrap();
    let tid = tag_vocab.unit2id(tag_str);
    let bias = ner.param_store().get("tag_clfs.0.bias").unwrap().unwrap();
    let n = bias.shape().dims()[0];
    let mut vals = vec![-6.0f32; n];
    vals[tid] = 8.0;
    bias.set(&Tensor::from_slice_f32(&vals, [n], dev).unwrap())
        .unwrap();
    // Zero out CRF transitions so biased emissions deterministically select `tag_str`.
    let crf = ner
        .param_store()
        .get("crits.0._transitions")
        .unwrap()
        .unwrap();
    crf.set(&Tensor::zeros([n, n], DType::F32, dev).unwrap())
        .unwrap();
}

#[test]
fn multilingual_facade_e2e_builtin_langid_routing_applied_chain_and_empty_words() {
    let dir = temp_dir("multilingual_e2e");
    let dev = ComputeDevice::cpu();
    let pt = build_shared_pretrain(&dev);
    let pt_dir = dir.join("pretrain");
    pt.save_bundle(&pt_dir).unwrap();

    // 1. Train tiny LangIdModel to separate English ("Alice visited Paris.") from French ("Marie aime Lyon.").
    let en_text = "Alice visited Paris.";
    let fr_text = "Marie aime Lyon.";
    let langid = build_small_langid(&dev, 701);
    {
        let en_t = langid.encode_equal_length_texts(&[en_text]).unwrap();
        let fr_t = langid.encode_equal_length_texts(&[fr_text]).unwrap();
        let mut opt = Adam::new(0.05).unwrap();
        for _ in 0..50 {
            let l_en = langid.forward_loss(&en_t, &[0], None).unwrap();
            let g_en = l_en.backward().unwrap();
            opt.step(langid.param_store(), &g_en).unwrap();
            let l_fr = langid.forward_loss(&fr_t, &[1], None).unwrap();
            let g_fr = l_fr.backward().unwrap();
            opt.step(langid.param_store(), &g_fr).unwrap();
        }
        let check = langid.predict_languages(&[en_text, fr_text]).unwrap();
        assert_eq!(check, vec!["en".to_string(), "fr".to_string()]);
    }
    let langid_dir = dir.join("langid");
    langid.save(&langid_dir).unwrap();

    // 2. Train tiny EN and FR tokenizers.
    // "Alice visited Paris." (20 chars): 'e'(4)->1, 'd'(12)->1, 's'(18)->1, '.'(19)->2
    let mut en_targets = vec![0i64; en_text.chars().count()];
    en_targets[4] = 1;
    en_targets[12] = 1;
    en_targets[18] = 1;
    en_targets[19] = 2;
    let en_tok = train_tiny_tokenizer("en", en_text, &en_targets, &dev, 702);
    let en_tok_dir = dir.join("en_tok");
    en_tok.save_bundle(&en_tok_dir).unwrap();

    // "Marie aime Lyon." (16 chars): 'e'(4)->1, 'e'(9)->1, 'n'(14)->1, '.'(15)->2
    let mut fr_targets = vec![0i64; fr_text.chars().count()];
    fr_targets[4] = 1;
    fr_targets[9] = 1;
    fr_targets[14] = 1;
    fr_targets[15] = 2;
    let fr_tok = train_tiny_tokenizer("fr", fr_text, &fr_targets, &dev, 703);
    let fr_tok_dir = dir.join("fr_tok");
    fr_tok.save_bundle(&fr_tok_dir).unwrap();

    // 3. Build EN and FR LemmaModels with contextual overrides.
    let en_lemma =
        build_lemma_with_contextual("en", Arc::clone(&pt), "visited", "visit_ctx", &dev, 704);
    let fr_lemma =
        build_lemma_with_contextual("fr", Arc::clone(&pt), "aime", "aimer_ctx", &dev, 705);
    let en_lemma_dir = dir.join("en_lemma");
    let fr_lemma_dir = dir.join("fr_lemma");
    en_lemma.save_bundle(&en_lemma_dir).unwrap();
    fr_lemma.save_bundle(&fr_lemma_dir).unwrap();

    // 4. Build 2 NER models for multi-package merge (model 1 emits O, model 2 emits S-LOC -> merged uses S-LOC!).
    let ner_primary = build_small_ner(&dev, Arc::clone(&pt), 706);
    bias_ner_to_tag(&ner_primary, "O", &dev);
    let ner_secondary = build_small_ner(&dev, Arc::clone(&pt), 707);
    bias_ner_to_tag(&ner_secondary, "S-LOC", &dev);
    let ner_dir_1 = dir.join("ner_pkg1");
    let ner_dir_2 = dir.join("ner_pkg2");
    ner_primary.save_bundle(&ner_dir_1).unwrap();
    ner_secondary.save_bundle(&ner_dir_2).unwrap();
    let multi_ner_opt = format!(
        "{};{}",
        ner_dir_1.to_string_lossy(),
        ner_dir_2.to_string_lossy()
    );

    // 5. Build SentimentModel biased to class index 2 (integer label 2 -> "# sentiment = 2").
    let sent_model = build_small_sentiment(&dev, Arc::clone(&pt), 708);
    let sent_bias = sent_model
        .param_store()
        .get("fc_layers.1.bias")
        .unwrap()
        .unwrap();
    sent_bias
        .set(&Tensor::from_slice_f32(&[-6.0, -6.0, 8.0], [3], &dev).unwrap())
        .unwrap();
    let sent_dir = dir.join("sentiment");
    sent_model.save_bundle(&sent_dir).unwrap();

    // 6. Build MorphSegModel.
    let mseg = build_small_morphseg(&dev, 709);
    let mseg_dir = dir.join("morphseg");
    mseg.save(&mseg_dir).unwrap();

    // 7. Wire EN and FR per-language PipelineOptions.
    let make_lang_opts = |lang: &str, tok_path: &Path, lemma_path: &Path| -> PipelineOptions {
        default_pipeline_options(lang)
            .with_use_resources(false)
            .with_device(DeviceSpec::Cpu)
            .with_processors(
                ProcessorSpec::from_comma_separated("tokenize,lemma,ner,sentiment,morphseg")
                    .unwrap(),
            )
            .with_processor_option(
                "tokenize",
                "model_path",
                tok_path.to_string_lossy().as_ref(),
            )
            .with_processor_option("lemma", "model_path", lemma_path.to_string_lossy().as_ref())
            .with_processor_option("lemma", "pretrain_path", pt_dir.to_string_lossy().as_ref())
            .with_processor_option("lemma", "use_pos", false)
            .with_processor_option("ner", "model_path", multi_ner_opt.as_str())
            .with_processor_option("ner", "pretrain_path", pt_dir.to_string_lossy().as_ref())
            .with_processor_option(
                "sentiment",
                "model_path",
                sent_dir.to_string_lossy().as_ref(),
            )
            .with_processor_option(
                "sentiment",
                "pretrain_path",
                pt_dir.to_string_lossy().as_ref(),
            )
            .with_processor_option(
                "morphseg",
                "morphseg_model_path",
                mseg_dir.to_string_lossy().as_ref(),
            )
    };

    let en_opts = make_lang_opts("en", &en_tok_dir, &en_lemma_dir);
    let fr_opts = make_lang_opts("fr", &fr_tok_dir, &fr_lemma_dir);

    // 8. Build MultilingualPipeline via top-level `default_multilingual_options()` WITHOUT custom LanguageDetector!
    let multi_opts = default_multilingual_options()
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_restrict(true)
        .with_allowed_languages(["en", "fr"])
        .with_lang_id_option("model_path", ConfigValue::Path(langid_dir))
        .with_lang_config("en", en_opts)
        .with_lang_config("fr", fr_opts);

    let multi = MultilingualPipeline::with_options(multi_opts).unwrap();

    // 9. Process a mixed-order multilingual batch [fr, en, fr] and verify order + every annotation.
    let inputs = vec![
        Document::with_text(Vec::new(), fr_text),
        Document::with_text(Vec::new(), en_text),
        Document::with_text(Vec::new(), fr_text),
    ];
    let outputs = multi.bulk_process(inputs).unwrap();
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0].lang(), Some("fr"));
    assert_eq!(outputs[1].lang(), Some("en"));
    assert_eq!(outputs[2].lang(), Some("fr"));
    assert_eq!(outputs[0].text(), Some(fr_text));
    assert_eq!(outputs[1].text(), Some(en_text));
    assert_eq!(outputs[2].text(), Some(fr_text));

    // Verify contextual lemma override on both EN ("visit_ctx") and FR ("aimer_ctx").
    let en_words: Vec<&Word> = outputs[1].sentences()[0].words().collect();
    assert_eq!(
        en_words.iter().map(|w| w.text()).collect::<Vec<_>>(),
        vec!["Alice", "visited", "Paris", "."]
    );
    assert_eq!(en_words[1].lemma(), Some("visit_ctx"));

    let fr_words: Vec<&Word> = outputs[0].sentences()[0].words().collect();
    assert_eq!(
        fr_words.iter().map(|w| w.text()).collect::<Vec<_>>(),
        vec!["Marie", "aime", "Lyon", "."]
    );
    assert_eq!(fr_words[1].lemma(), Some("aimer_ctx"));

    // Verify multi-package NER merge, multi_ner recording, and Span entity construction.
    for doc in &outputs {
        let sent = &doc.sentences()[0];
        for tok in sent.tokens() {
            assert_eq!(tok.ner(), Some("S-LOC"));
            assert_eq!(
                tok.multi_ner(),
                Some(&["O".to_string(), "S-LOC".to_string()][..])
            );
        }
        assert_eq!(doc.ents().len(), sent.tokens().len());
        assert!(doc.ents().iter().all(|span| span.span_type() == "LOC"));

        // Verify Sentiment integer label and `# sentiment = 2` comment synchronization.
        assert_eq!(sent.sentiment().unwrap(), Some(2));
        assert!(
            sent.comments().iter().any(|c| c == "# sentiment = 2"),
            "missing '# sentiment = 2' comment in {:?}",
            sent.comments()
        );

        // Verify MorphSeg morphemes populated on every regular word (punctuation preserved as ["."]).
        let words: Vec<&Word> = sent.words().collect();
        for w in &words {
            let m = w.morphemes().expect("morphemes must be populated");
            assert!(!m.is_empty());
            if w.text() == "." {
                assert_eq!(m, &[".".to_string()]);
            } else {
                assert_eq!(m.concat(), w.text().to_lowercase());
            }
        }
    }

    // 10. Explicitly verify `empty_words` immutability across lemma, ner, sentiment, and morphseg.
    let mut sent_with_empty = Sentence::new(vec![
        Token::from_word(Word::new(WordId::single(1).unwrap(), "Alice")).unwrap(),
        Token::from_word(Word::new(WordId::single(2).unwrap(), "visited")).unwrap(),
        Token::from_word(Word::new(WordId::single(3).unwrap(), "Paris")).unwrap(),
    ]);
    let empty_word = Word::new(WordId::empty(1, 1).unwrap(), "elided");
    sent_with_empty.empty_words_mut().push(empty_word);
    let mut empty_doc = Document::with_text(vec![sent_with_empty], "Alice visited Paris");

    let lemma_proc = LemmaProcessor::new(Arc::new(en_lemma));
    let ner_proc =
        NerProcessor::from_models(vec![Arc::new(ner_primary), Arc::new(ner_secondary)]).unwrap();
    let sent_proc = SentimentProcessor::new(Arc::new(sent_model));
    let morph_proc = MorphSegProcessor::new(Arc::new(mseg));

    lemma_proc.process(&mut empty_doc).unwrap();
    ner_proc.process(&mut empty_doc).unwrap();
    sent_proc.process(&mut empty_doc).unwrap();
    morph_proc.process(&mut empty_doc).unwrap();

    let checked_sent = &empty_doc.sentences()[0];
    assert_eq!(checked_sent.empty_words().len(), 1);
    assert_eq!(
        checked_sent.empty_words()[0].id(),
        WordId::empty(1, 1).unwrap()
    );
    assert_eq!(checked_sent.empty_words()[0].text(), "elided");
    assert_eq!(checked_sent.empty_words()[0].lemma(), None);
    assert_eq!(checked_sent.empty_words()[0].morphemes(), None);

    let _ = std::fs::remove_dir_all(&dir);
}
