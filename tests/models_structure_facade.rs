//! End-to-end integration tests verifying the complete stage-3 layer-6 `stanza` facade surface
//! (`stanza_resf::models` 15-module crate + 29 root re-exports, covering all 11 `ProcessorName::ALL`
//! neural factories plus 2 built-ins = 13 entries) across:
//! 1. Compile-time `Send + Sync` static assertions for all new structure/document public types,
//!    processors, and factories, plus 11-factory registry completeness (`default_registry`,
//!    `register_structure_models`, `register_models`, `resolve`, atomic `E301` rejection).
//! 2. `ConstituencyModel` (single & ensemble), `SentimentModel` (`ClassifierModelType::Constituency`
//!    with `TreeEmbedding`), and `CorefModel` across all 3 checkpoint formats (canonical
//!    `safetensors` bundle, PyTorch ZIP `.pt`, PyTorch legacy sequential `.pt`) with 5-layer
//!    `ParityReport` numerical parity and differentiable `forward_loss` + `Tensor::backward()` +
//!    `Adam` 1-step parameter updates.
//! 3. Top-level facade `stanza_resf::default_pipeline_options` vertical E2E execution of
//!    `tokenize` -> `pos` -> `constituency` (ensemble, `# constituency` comment sync) ->
//!    `sentiment` (`ModelType::Constituency`, `# sentiment` comment sync) -> `coref`
//!    (`CorefChain` + `Word::coref_chains`), verifying shared `FoundationCache` reuse,
//!    `Sentence::empty_words` immutability, multi-document `bulk_process` chain isolation, and
//!    `CoNLL::doc2conll_text` round-trip integrity.

// DD:DQ-160 — Verifies non-destructive 15-module layer-6 completion with zero new workspace crates.
// DD:DQ-166 — Verifies 11-factory neural registry completion covering ProcessorName::ALL and atomic E301 rejection.
// DD:DQ-167 — Verifies final layer-6 top-level facade surface (29 root re-exports, no prelude).
// DD:DQ-168 — Verifies offline 3-format checkpoint parity, training steps, and full vertical structure E2E.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use stanza_resf::models::bridge::{foundation_cache_from_context, load_transformer_embedder};
use stanza_resf::models::constituency::{
    ConstituencyComposition, ConstituencyConfig, ConstituencyEnsemble,
    ConstituencyProcessorFactory, ConstituencyVocabs, ParseResult, ParserState, ScoredTree,
    Transition, TransitionScheme, TreeEmbeddingConfig,
};
use stanza_resf::models::coref::{
    CorefConfig, CorefDocInput, CorefDocMention, CorefForwardOutput, CorefGoldAnnotation,
    CorefProcessorFactory,
};
use stanza_resf::models::pos::PosConfig;
use stanza_resf::models::sentiment::{
    ClassifierModelType, SentimentConfig, SentimentProcessorFactory,
};
use stanza_resf::models::tokenize::TokenizerConfig;
use stanza_resf::models::{TokenVocab, register_structure_models};
use stanza_resf::nn::{
    Adam, CheckpointFormat, CheckpointLoadOptions, CheckpointMetadata, CheckpointValue,
    ComputeDevice, DType, DeterministicRng, ExecutionMode, Optimizer, ParamStore, ParityReport,
    Tolerance, TransformerConfig, TransformerEncoder, compare_tensor, detect_checkpoint_format,
    save_safetensors,
};
use stanza_resf::pipeline::ProcessorFactory;
use stanza_resf::{
    CharVocab, CoNLL, CompositeVocab, ConstituencyModel, ConstituencyProcessor, CorefModel,
    CorefProcessor, DepparseModel, DepparseProcessor, DeviceSpec, Document, HfSubwordTokenizer,
    LangIdModel, LangIdProcessor, LemmaClassifierModel, LemmaModel, LemmaProcessor, MorphSegModel,
    MorphSegProcessor, MultiVocab, MwtModel, MwtProcessor, NerModel, NerProcessor, Pipeline,
    PipelineInput, PosModel, PosProcessor, Pretrain, ProcessorName, ProcessorRegistry,
    ProcessorSpec, Requirement, Sentence, SentimentModel, SentimentProcessor, Tensor, Token,
    TokenizeProcessor, TokenizerModel, Tree, TreeEmbedding, Vocab, VocabEntry, Word, WordId,
    default_multilingual_options, default_pipeline_options, default_registry, register_models,
};

static STRUCT_E2E_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = STRUCT_E2E_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "stanza_models_structure_facade_{prefix}_{}_{id}",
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
                "it": 13,
                "shines": 14,
                ".": 15,
                "-": 16,
                "good": 17,
                "movie": 18,
                "bad": 19,
                "film": 20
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
    let store = ParamStore::new(dev, DType::F32);
    let tcfg = TransformerConfig::new(24, 8, 2, 2, 16, 32)
        .with_type_vocab_size(2)
        .with_pad_token_id(0)
        .with_hidden_dropout_prob(0.0)
        .with_attention_probs_dropout_prob(0.0);
    let mut rng = DeterministicRng::from_u64(51);
    let _enc = TransformerEncoder::new(&store.scope(""), tcfg, &mut rng).unwrap();
    let mut prefixed = BTreeMap::new();
    for (k, v) in store.export_tensors().unwrap() {
        prefixed.insert(format!("bert.{k}"), v);
    }
    save_safetensors(
        dir.join("model.safetensors"),
        &prefixed,
        &CheckpointMetadata::new().with_model_kind("bert"),
    )
    .unwrap();
}

fn build_small_pretrain(dev: &ComputeDevice) -> Arc<Pretrain> {
    let words = [
        "alice", "met", "bob", "she", "smiled", "he", "waved", "new", "york", "it", "shines", ".",
        "good", "movie", "bad", "film",
    ];
    let vocab = Vocab::from_units(words, "en", true);
    let n = vocab.len();
    let dim = 4usize;
    let mut data = vec![0.0f32; n * dim];
    for i in 0..n {
        for j in 0..dim {
            data[i * dim + j] = ((i * 5 + j + 1) as f32) * 0.05;
        }
    }
    let emb = Tensor::from_slice_f32(&data, [n, dim], dev).unwrap();
    Arc::new(Pretrain::from_parts(vocab, emb).unwrap())
}

fn build_small_tokenizer(dev: &ComputeDevice) -> TokenizerModel {
    let chars: Vec<String> = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .,'-!\n"
        .chars()
        .map(|c| c.to_string())
        .collect();
    let vocab = TokenVocab::from_units(chars, "en");
    let mut cfg = TokenizerConfig::new("en", vocab.len());
    cfg.emb_dim = 6;
    cfg.hidden_dim = 8;
    cfg.rnn_layers = 1;
    cfg.dropout = 0.0;
    cfg.feat_dropout = 0.0;
    cfg.hierarchical = false;
    cfg.conv_res = None;
    cfg.use_mwt = false;
    let mut rng = DeterministicRng::from_u64(101);
    TokenizerModel::new(cfg, vocab, dev.clone(), &mut rng).unwrap()
}

fn build_small_pos(dev: &ComputeDevice, pt: Arc<Pretrain>) -> PosModel {
    let mut mv = MultiVocab::new();
    mv.insert(
        "word",
        VocabEntry::Base(Vocab::from_units(
            [
                "alice", "met", "bob", "she", "smiled", "new", "york", "it", "shines", ".",
            ],
            "en",
            true,
        )),
    );
    mv.insert(
        "char",
        VocabEntry::Char(CharVocab::build_from_texts(
            [
                "Alice", "met", "Bob", "She", "smiled", "New", "York", "It", "shines", ".",
            ],
            "en",
            0,
            false,
        )),
    );
    mv.insert(
        "upos",
        VocabEntry::Base(Vocab::from_units(
            ["PROPN", "VERB", "PRON", "PUNCT", "NOUN", "ADJ"],
            "en",
            false,
        )),
    );
    mv.insert(
        "xpos",
        VocabEntry::Base(Vocab::from_units(
            ["NNP", "VBD", "PRP", ".", "NN", "JJ"],
            "en",
            false,
        )),
    );
    mv.insert(
        "feats",
        VocabEntry::Composite(
            CompositeVocab::build_keyed(["Number=Sing", "Tense=Past", "_"], "en", "|").unwrap(),
        ),
    );

    let mut cfg = PosConfig::new("en", 6);
    cfg.word_emb_dim = 4;
    cfg.transformed_dim = 4;
    cfg.char = true;
    cfg.charlm = false;
    cfg.char_emb_dim = 4;
    cfg.char_hidden_dim = 4;
    cfg.char_num_layers = 1;
    cfg.deep_biaff_hidden_dim = 6;
    cfg.composite_deep_biaff_hidden_dim = 6;
    cfg.tag_emb_dim = 4;
    cfg.num_layers = 1;
    cfg.dropout = 0.0;
    cfg.word_dropout = 0.0;
    cfg.rec_dropout = 0.0;
    cfg.pretrain = true;

    let mut rng = DeterministicRng::from_u64(102);
    PosModel::new(
        cfg,
        mv,
        Vec::new(),
        Some(pt),
        None,
        None,
        None,
        dev.clone(),
        &mut rng,
    )
    .unwrap()
}

fn build_small_constituency(
    dev: &ComputeDevice,
    pt: Arc<Pretrain>,
    bert: Option<Arc<dyn stanza_resf::ContextualEmbedder>>,
    bert_model: Option<String>,
    seed: u64,
) -> (ConstituencyModel, Vec<Tree>) {
    let trees = vec![
        Tree::from_ptb_str("(ROOT (S (NP (NNP Alice)) (VP (VBD met) (NP (NNP Bob))) (. .)))")
            .unwrap(),
        Tree::from_ptb_str("(ROOT (S (NP (PRP She)) (VP (VBD smiled)) (. .)))").unwrap(),
        Tree::from_ptb_str("(ROOT (S (NP (JJ good) (NN movie))))").unwrap(),
        Tree::from_ptb_str("(ROOT (S (NP (JJ bad) (NN film))))").unwrap(),
    ];

    let mut cfg = ConstituencyConfig::new();
    cfg.hidden_size = 8;
    cfg.delta_embedding_dim = 4;
    cfg.tag_embedding_dim = 4;
    cfg.transition_embedding_dim = 4;
    cfg.transition_hidden_size = 8;
    cfg.num_lstm_layers = 1;
    cfg.num_tree_lstm_layers = 1;
    cfg.num_output_layers = 1;
    cfg.word_dropout = 0.0;
    cfg.predict_dropout = 0.0;
    cfg.lstm_layer_dropout = 0.0;
    cfg.constituency_composition = ConstituencyComposition::Max;
    cfg.bert_model = bert_model;

    let vocabs = ConstituencyVocabs::from_trees(&trees, cfg.transition_scheme, false).unwrap();

    let mut rng = DeterministicRng::from_u64(seed);
    let model =
        ConstituencyModel::new(cfg, vocabs, pt, None, None, bert, dev.clone(), &mut rng).unwrap();
    (model, trees)
}

fn build_small_constituency_sentiment(
    dev: &ComputeDevice,
    pt: Arc<Pretrain>,
    seed: u64,
) -> (SentimentModel, Vec<Tree>) {
    let (parser, trees) = build_small_constituency(dev, Arc::clone(&pt), None, None, seed);
    let mut cfg = SentimentConfig::new_constituency(3);
    cfg.fc_shapes = vec![8];
    cfg.dropout = 0.0;
    cfg.constituency_all_words = true;
    cfg.constituency_backprop = true;
    cfg.constituency_node_attn = true;
    cfg.constituency_top_layer = false;

    let labels = vec!["0".to_string(), "1".to_string(), "2".to_string()];
    let mut rng = DeterministicRng::from_u64(seed + 10);
    let model =
        SentimentModel::new_constituency(cfg, labels, Arc::new(parser), dev.clone(), &mut rng)
            .unwrap();
    (model, trees)
}

fn build_small_coref(
    dev: &ComputeDevice,
    hf_dir: &Path,
    embedder: Arc<dyn stanza_resf::ContextualEmbedder>,
    tokenizer: Option<Arc<HfSubwordTokenizer>>,
    seed: u64,
) -> CorefModel {
    let mut cfg = CorefConfig::new();
    cfg.bert_model = hf_dir.to_string_lossy().into_owned();
    cfg.bert_window_size = 8;
    cfg.embedding_size = 4;
    cfg.sp_embedding_size = 4;
    cfg.sp_hidden_size = 8;
    cfg.sp_conv_in_channels = 6;
    cfg.a_scoring_batch_size = 2;
    cfg.hidden_size = 8;
    cfg.n_hidden_layers = 1;
    cfg.rough_k = 4;
    cfg.dropout_rate = 0.0;
    cfg.singletons = true;
    cfg.full_pairwise = true;
    cfg.use_zeros = true;

    let mut rng = DeterministicRng::from_u64(seed);
    CorefModel::new(cfg, embedder, tokenizer, dev.clone(), &mut rng).unwrap()
}

// ---------------------------------------------------------------------------
// Test 1: Send + Sync static assertions, 11-factory registry & 29-symbol facade
// ---------------------------------------------------------------------------

#[test]
fn facade_structure_types_are_send_sync_and_registry_has_all_eleven_neural_factories() {
    // Verify all 29 layer-6 root re-exports are reachable and Send + Sync (types) or callable.
    assert_send_sync::<TokenizerModel>();
    assert_send_sync::<MwtModel>();
    assert_send_sync::<PosModel>();
    assert_send_sync::<LemmaModel>();
    assert_send_sync::<DepparseModel>();
    assert_send_sync::<TokenizeProcessor>();
    assert_send_sync::<MwtProcessor>();
    assert_send_sync::<PosProcessor>();
    assert_send_sync::<LemmaProcessor>();
    assert_send_sync::<DepparseProcessor>();
    assert_send_sync::<HfSubwordTokenizer>();
    assert_send_sync::<LemmaClassifierModel>();
    assert_send_sync::<NerModel>();
    assert_send_sync::<SentimentModel>();
    assert_send_sync::<LangIdModel>();
    assert_send_sync::<MorphSegModel>();
    assert_send_sync::<NerProcessor>();
    assert_send_sync::<SentimentProcessor>();
    assert_send_sync::<LangIdProcessor>();
    assert_send_sync::<MorphSegProcessor>();
    assert_send_sync::<ConstituencyModel>();
    assert_send_sync::<ConstituencyProcessor>();
    assert_send_sync::<TreeEmbedding>();
    assert_send_sync::<CorefModel>();
    assert_send_sync::<CorefProcessor>();

    // Additional structure/document public types & factories.
    assert_send_sync::<ConstituencyConfig>();
    assert_send_sync::<ConstituencyEnsemble>();
    assert_send_sync::<ConstituencyProcessorFactory>();
    assert_send_sync::<TreeEmbeddingConfig>();
    assert_send_sync::<ParseResult>();
    assert_send_sync::<ScoredTree>();
    assert_send_sync::<Transition>();
    assert_send_sync::<TransitionScheme>();
    assert_send_sync::<ParserState>();
    assert_send_sync::<CorefConfig>();
    assert_send_sync::<CorefDocInput>();
    assert_send_sync::<CorefGoldAnnotation>();
    assert_send_sync::<CorefForwardOutput>();
    assert_send_sync::<CorefDocMention>();
    assert_send_sync::<CorefProcessorFactory>();

    // Verify default_registry() contains 2 built-ins + all 11 ProcessorName::ALL neural factories (13 total).
    let reg = default_registry();
    assert_eq!(reg.len(), 13);
    for proc in ProcessorName::ALL {
        assert!(
            reg.contains(proc.as_str(), None),
            "default_registry missing '{}'",
            proc.as_str()
        );
        let factory = reg
            .resolve(proc.as_str(), None)
            .unwrap_or_else(|e| panic!("failed to resolve '{}': {e}", proc.as_str()));
        assert_eq!(factory.name(), proc.as_str());
    }
    assert!(reg.resolve("tokenize", Some("pretokenized")).is_ok());
    assert!(reg.resolve("lemma", Some("identity")).is_ok());

    // Atomic E301 duplicate rejection on register_structure_models and register_models.
    let mut custom = ProcessorRegistry::empty();
    register_structure_models(&mut custom).unwrap();
    assert!(custom.contains("constituency", None));
    assert!(custom.contains("coref", None));
    let err = register_models(&mut custom).expect_err("duplicate registration must fail with E301");
    assert_eq!(err.code(), "E301");
    assert!(!custom.contains("tokenize", None));

    let _p = default_pipeline_options("en");
    let _m = default_multilingual_options();
}

// ---------------------------------------------------------------------------
// Test 2: 3-format checkpoint parity + training steps for constituency,
//         constituency sentiment (TreeEmbedding), and coref
// ---------------------------------------------------------------------------

#[test]
fn structure_models_three_format_checkpoints_parity_and_training_steps() {
    let dir = temp_dir("parity_and_train");
    let dev = ComputeDevice::cpu();
    let tol = Tolerance::forward_f32();
    let pt = build_small_pretrain(&dev);
    let hf_dir = dir.join("hf");
    std::fs::create_dir_all(&hf_dir).unwrap();
    write_tiny_hf_dir(&hf_dir);
    let embedder = load_transformer_embedder(&hf_dir, None, &dev).unwrap();
    let tokenizer = Arc::new(HfSubwordTokenizer::from_file(hf_dir.join("tokenizer.json")).unwrap());
    let load_opts = CheckpointLoadOptions::new().with_device(dev.clone());

    // 2A. ConstituencyModel (single + 2-member ensemble): 3-format parity & Adam training step.
    {
        let (model, trees) = build_small_constituency(&dev, Arc::clone(&pt), None, None, 201);
        let before = snapshot_params(model.param_store());
        let mut rng = DeterministicRng::from_u64(301);
        let loss = model.forward_loss(&trees[..2], &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut opt = Adam::new(1e-2).unwrap();
        opt.step(model.param_store(), &grads).unwrap();
        let after = snapshot_params(model.param_store());
        assert!(count_changed_params(&before, &after) > 0);

        let tagged = vec![vec![
            ("Alice".to_string(), "NNP".to_string()),
            ("met".to_string(), "VBD".to_string()),
            ("Bob".to_string(), "NNP".to_string()),
            (".".to_string(), ".".to_string()),
        ]];
        let ref_parse = model.parse_sentences(&tagged, 4).unwrap();
        let mut ref_rng = DeterministicRng::from_u64(99);
        let ref_loss = model.forward_loss(&trees[..2], &mut ref_rng).unwrap();

        let bundle_dir = dir.join("const_bundle");
        model.save_bundle(&bundle_dir).unwrap();
        assert_eq!(
            detect_checkpoint_format(&bundle_dir).unwrap(),
            CheckpointFormat::SafetensorsBundle
        );

        let ckpt = model.to_checkpoint().unwrap();
        let mut top_meta = BTreeMap::new();
        top_meta.insert(
            "config".to_string(),
            CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        for (k, v) in &ckpt.metadata.extras {
            top_meta.insert(k.clone(), v.clone());
        }
        let zip_pt = dir.join("const_zip.pt");
        let leg_pt = dir.join("const_legacy.pt");
        write_zip_pt(&zip_pt, "model", &ckpt.tensors, &top_meta);
        write_legacy_pt(&leg_pt, "model", &ckpt.tensors, &top_meta);
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&leg_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        for (label, path) in [
            ("const_bundle", bundle_dir.as_path()),
            ("const_zip", zip_pt.as_path()),
            ("const_legacy", leg_pt.as_path()),
        ] {
            let reloaded = ConstituencyModel::load(
                path,
                dev.clone(),
                &load_opts,
                Arc::clone(&pt),
                None,
                None,
                None,
            )
            .unwrap();
            assert_eq!(
                reloaded.parse_sentences(&tagged, 4).unwrap()[0],
                ref_parse[0],
                "{label}"
            );
            let mut cmp_rng = DeterministicRng::from_u64(99);
            let loss_re = reloaded.forward_loss(&trees[..2], &mut cmp_rng).unwrap();
            let mut report = ParityReport::new();
            report.insert(compare_tensor(label, &loss_re, &ref_loss, tol).unwrap());
            assert!(report.all_passed(), "{}", report.format_summary());
        }

        // Ensemble bundle save/reload parity.
        let (member2, _) = build_small_constituency(&dev, Arc::clone(&pt), None, None, 202);
        let ens = ConstituencyEnsemble::from_models(vec![Arc::new(model), Arc::new(member2)], None)
            .unwrap();
        let ens_ref = ens.parse_sentences(&tagged, 4).unwrap();
        let ens_dir = dir.join("const_ensemble");
        ens.save_bundle(&ens_dir).unwrap();
        let ens_ckpt = stanza_resf::nn::load_checkpoint(&ens_dir, &load_opts).unwrap();
        let ens_reloaded = ConstituencyEnsemble::from_checkpoint(
            &ens_ckpt,
            dev.clone(),
            Arc::clone(&pt),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            ens_reloaded.parse_sentences(&tagged, 4).unwrap()[0],
            ens_ref[0]
        );
    }

    // 2B. SentimentModel (ClassifierModelType::Constituency / TreeEmbedding): 3-format parity & Adam step.
    {
        let (sent_model, trees) = build_small_constituency_sentiment(&dev, Arc::clone(&pt), 210);
        assert_eq!(
            sent_model.config().model_type,
            ClassifierModelType::Constituency
        );
        let before = snapshot_params(sent_model.param_store());
        let mut rng = DeterministicRng::from_u64(310);
        let loss = sent_model
            .forward_loss_trees(&trees[2..4], &[2, 0], &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut opt = Adam::new(1e-2).unwrap();
        opt.step(sent_model.param_store(), &grads).unwrap();
        let after = snapshot_params(sent_model.param_store());
        assert!(count_changed_params(&before, &after) > 0);

        let ref_logits = sent_model
            .forward_trees(&trees[2..4], ExecutionMode::Eval, None)
            .unwrap();
        let bundle_dir = dir.join("sent_const_bundle");
        sent_model.save_bundle(&bundle_dir).unwrap();

        let ckpt = sent_model.to_checkpoint().unwrap();
        let mut top_meta = BTreeMap::new();
        top_meta.insert(
            "config".to_string(),
            CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        for (k, v) in &ckpt.metadata.extras {
            top_meta.insert(k.clone(), v.clone());
        }
        let zip_pt = dir.join("sent_const_zip.pt");
        let leg_pt = dir.join("sent_const_legacy.pt");
        write_zip_pt(&zip_pt, "model", &ckpt.tensors, &top_meta);
        write_legacy_pt(&leg_pt, "model", &ckpt.tensors, &top_meta);

        // Conditional SentimentProcessorFactory::requires detects CONSTITUENCY from bundle & .pt!
        for path in [bundle_dir.as_path(), zip_pt.as_path(), leg_pt.as_path()] {
            let pcfg = stanza_resf::ProcessorConfig::new("sentiment").with_model_path(path);
            let reqs = SentimentProcessorFactory.requires(&pcfg).unwrap();
            assert_eq!(
                reqs,
                vec![
                    Requirement::from(ProcessorName::Tokenize),
                    Requirement::from(ProcessorName::Pos),
                    Requirement::from(ProcessorName::Constituency),
                ]
            );
        }

        for (label, path) in [
            ("sent_const_bundle", bundle_dir.as_path()),
            ("sent_const_zip", zip_pt.as_path()),
            ("sent_const_legacy", leg_pt.as_path()),
        ] {
            let reloaded = SentimentModel::load(
                path,
                dev.clone(),
                &load_opts,
                Arc::clone(&pt),
                None,
                None,
                None,
            )
            .unwrap();
            let logits = reloaded
                .forward_trees(&trees[2..4], ExecutionMode::Eval, None)
                .unwrap();
            let mut report = ParityReport::new();
            report.insert(compare_tensor(label, &logits, &ref_logits, tol).unwrap());
            assert!(report.all_passed(), "{}", report.format_summary());
        }
    }

    // 2C. CorefModel: 3-format parity + Adam 1-step across all 6 submodules + dual paths.
    {
        let coref = build_small_coref(
            &dev,
            &hf_dir,
            Arc::clone(&embedder),
            Some(Arc::clone(&tokenizer)),
            220,
        );
        let doc_in = CorefDocInput::from_sentences(
            "wb_doc_1",
            &[
                vec!["Alice".into(), "met".into(), "Bob".into(), ".".into()],
                vec!["She".into(), "smiled".into(), ".".into()],
            ],
            Some(&[Some("s1".into()), Some("s1".into())]),
        );
        let gold = CorefGoldAnnotation {
            word_clusters: vec![vec![0, 4]],
            head2span: vec![(0, 0, 1), (4, 4, 5)],
            is_zero: Some(vec![false, true]),
        };

        let before = snapshot_params(coref.param_store());
        let mut rng = DeterministicRng::from_u64(320);
        let loss = coref.forward_loss(&doc_in, &gold, 2.0, &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        assert!(!grads.has_non_finite().unwrap());
        let mut opt = Adam::new(1e-2).unwrap();
        opt.step(coref.param_store(), &grads).unwrap();
        let after = snapshot_params(coref.param_store());
        assert!(count_changed_params(&before, &after) >= 6);

        // Tokenizer-free fallback path succeeds cleanly too.
        let coref_notok = build_small_coref(&dev, &hf_dir, Arc::clone(&embedder), None, 221);
        assert!(coref_notok.forward(&doc_in).unwrap().coref_scores.is_some());

        let ref_out = coref.forward(&doc_in).unwrap();
        let ref_scores = ref_out.coref_scores.as_ref().unwrap();
        let bundle_dir = dir.join("coref_bundle");
        coref.save_bundle(&bundle_dir).unwrap();

        let ckpt = coref.to_checkpoint().unwrap();
        let mut top_meta = BTreeMap::new();
        top_meta.insert(
            "config".to_string(),
            CheckpointValue::Map(ckpt.metadata.config.clone()),
        );
        top_meta.insert("epochs_trained".to_string(), CheckpointValue::Int(2));
        let zip_pt = dir.join("coref_zip.pt");
        let leg_pt = dir.join("coref_legacy.pt");
        write_zip_pt(&zip_pt, "model", &ckpt.tensors, &top_meta);
        write_legacy_pt(&leg_pt, "model", &ckpt.tensors, &top_meta);

        for (label, path) in [
            ("coref_bundle", bundle_dir.as_path()),
            ("coref_zip", zip_pt.as_path()),
            ("coref_legacy", leg_pt.as_path()),
        ] {
            let reloaded = CorefModel::load(
                path,
                dev.clone(),
                &load_opts,
                Arc::clone(&embedder),
                Some(Arc::clone(&tokenizer)),
            )
            .unwrap();
            let out = reloaded.forward(&doc_in).unwrap();
            assert_eq!(out.span_clusters, ref_out.span_clusters, "{label}");
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(label, out.coref_scores.as_ref().unwrap(), ref_scores, tol).unwrap(),
            );
            assert!(report.all_passed(), "{}", report.format_summary());
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Test 3: Full vertical structure & document pipeline via top-level facade
// ---------------------------------------------------------------------------

#[test]
fn facade_vertical_structure_pipeline_e2e_cache_sharing_empty_words_isolation_and_conllu() {
    let dir = temp_dir("vertical_structure_e2e");
    let dev = ComputeDevice::cpu();

    // 1. Train tiny TokenizerModel briefly on "Alice met Bob. She smiled." -> 2 sentences.
    let tok = build_small_tokenizer(&dev);
    let raw_text = "Alice met Bob. She smiled.";
    let raw_chars: Vec<char> = raw_text.chars().collect();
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
    // "Alice met Bob. She smiled."
    //  01234567890123456789012345
    //  'e'(4)->1, 't'(8)->1, 'b'(12)->1, '.'(13)->2 (sent end), 'e'(17)->1, 'd'(24)->1, '.'(25)->2
    assert_eq!(seq_len, 26);
    let mut targets = vec![0i64; seq_len];
    targets[4] = 1;
    targets[8] = 1;
    targets[12] = 1;
    targets[13] = 2;
    targets[17] = 1;
    targets[24] = 1;
    targets[25] = 2;
    let ids_u32: Vec<u32> = norm_chars.iter().map(|&id| id as u32).collect();
    let ids_t = Tensor::from_slice_u32(&ids_u32, [1, seq_len], &dev).unwrap();
    let feats_t =
        Tensor::from_slice_f32(&feats_flat, [1, seq_len, tok.config().feat_dim], &dev).unwrap();
    let mut opt = Adam::new(0.08).unwrap();
    let mut rng = DeterministicRng::from_u64(777);
    for _ in 0..100 {
        let loss = tok
            .forward_loss(&ids_t, &feats_t, &[seq_len], &targets, None, &mut rng)
            .unwrap();
        let grads = loss.backward().unwrap();
        opt.step(tok.param_store(), &grads).unwrap();
    }

    // 2. Build shared assets (Pretrain + local HF BERT directory) and all 5 models.
    let pt = build_small_pretrain(&dev);
    let hf_dir = dir.join("hf_bert");
    std::fs::create_dir_all(&hf_dir).unwrap();
    write_tiny_hf_dir(&hf_dir);
    let embedder = load_transformer_embedder(&hf_dir, None, &dev).unwrap();
    let tokenizer = Arc::new(HfSubwordTokenizer::from_file(hf_dir.join("tokenizer.json")).unwrap());

    let pos = build_small_pos(&dev, Arc::clone(&pt));
    let (const_m1, _) = build_small_constituency(
        &dev,
        Arc::clone(&pt),
        Some(Arc::clone(&embedder)),
        Some(hf_dir.to_string_lossy().into_owned()),
        401,
    );
    let (const_m2, _) = build_small_constituency(
        &dev,
        Arc::clone(&pt),
        Some(Arc::clone(&embedder)),
        Some(hf_dir.to_string_lossy().into_owned()),
        402,
    );
    let const_ensemble =
        ConstituencyEnsemble::from_models(vec![Arc::new(const_m1), Arc::new(const_m2)], None)
            .unwrap();
    let (sent_const, _) = build_small_constituency_sentiment(&dev, Arc::clone(&pt), 403);
    let coref = build_small_coref(
        &dev,
        &hf_dir,
        Arc::clone(&embedder),
        Some(Arc::clone(&tokenizer)),
        404,
    );

    // 3. Persist bundles to disk.
    let pt_dir = dir.join("pretrain");
    let tok_dir = dir.join("tokenize");
    let pos_dir = dir.join("pos");
    let const_dir = dir.join("constituency_ensemble");
    let sent_dir = dir.join("sentiment_constituency");
    let coref_dir = dir.join("coref");

    pt.save_bundle(&pt_dir).unwrap();
    tok.save_bundle(&tok_dir).unwrap();
    pos.save_bundle(&pos_dir).unwrap();
    const_ensemble.save_bundle(&const_dir).unwrap();
    sent_const.save_bundle(&sent_dir).unwrap();
    coref.save_bundle(&coref_dir).unwrap();

    // 4. Assemble full vertical pipeline via top-level stanza_resf::default_pipeline_options.
    let opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,pos,constituency,sentiment,coref")
                .unwrap(),
        )
        .with_processor_option("tokenize", "model_path", tok_dir.to_string_lossy().as_ref())
        .with_processor_option("pos", "model_path", pos_dir.to_string_lossy().as_ref())
        .with_processor_option("pos", "pretrain_path", pt_dir.to_string_lossy().as_ref())
        .with_processor_option(
            "constituency",
            "model_path",
            const_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "constituency",
            "pretrain_path",
            pt_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "constituency",
            "bert_model_path",
            hf_dir.to_string_lossy().as_ref(),
        )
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
        .with_processor_option("coref", "model_path", coref_dir.to_string_lossy().as_ref())
        .with_processor_option(
            "coref",
            "bert_model_path",
            hf_dir.to_string_lossy().as_ref(),
        );

    let pipeline = Pipeline::with_options(opts).unwrap();
    assert_eq!(
        pipeline.processor_names(),
        vec!["tokenize", "pos", "constituency", "sentiment", "coref"]
    );

    // Confirm shared FoundationCache loaded Pretrain once (shared by pos, constituency ensemble, sentiment)
    // and the local HF ContextualEmbedder once (shared by constituency ensemble and coref).
    let shared_cache = foundation_cache_from_context(pipeline.context()).unwrap();
    let stats = shared_cache.stats().unwrap();
    assert_eq!(
        stats.pretrain_entries, 1,
        "Pretrain must be loaded once and shared across pos, constituency, and sentiment"
    );
    assert_eq!(
        stats.embedder_entries, 1,
        "HF ContextualEmbedder must be loaded once and shared across constituency and coref"
    );

    // 5. Execute raw multi-sentence text end-to-end.
    let doc = pipeline.process(raw_text).unwrap();
    assert_eq!(doc.sentences().len(), 2);
    for sent in doc.sentences() {
        assert!(sent.constituency().is_some(), "missing constituency tree");
        assert!(
            sent.comments()
                .iter()
                .any(|c| c.starts_with("# constituency = ")),
            "missing synchronized # constituency comment"
        );
        assert!(
            sent.sentiment().unwrap().is_some(),
            "missing constituency-backed sentiment prediction"
        );
        assert!(
            sent.comments()
                .iter()
                .any(|c| c.starts_with("# sentiment = ")),
            "missing synchronized # sentiment comment"
        );
    }

    // Verify coreference chains and synchronized word-level attachments are consistent.
    for chain in doc.coref() {
        assert!(!chain.mentions().is_empty());
        assert!(!chain.representative_text().is_empty());
        for mention in chain.mentions() {
            assert!(!mention.is_zero_anaphora());
            let s = &doc.sentences()[mention.sentence()];
            if let (
                stanza_resf::CorefWordIndex::Word(start),
                stanza_resf::CorefWordIndex::Word(end),
            ) = (mention.start_word(), mention.end_word())
            {
                for (w_idx, w) in s.words().enumerate() {
                    if w_idx >= start && w_idx < end {
                        assert!(
                            w.coref_chains()
                                .iter()
                                .any(|a| a.chain_index() == chain.index()),
                            "word '{}' missing synchronized CorefAttachment for chain {}",
                            w.text(),
                            chain.index()
                        );
                    }
                }
            }
        }
    }

    // 6. Verify CoNLL::doc2conll_text -> CoNLL::conll2doc lossless round-trip of comments, trees, and sentiment.
    let conllu = CoNLL::doc2conll_text(&doc);
    let reparsed = CoNLL::conll2doc(&conllu).unwrap();
    assert_eq!(reparsed.sentences().len(), doc.sentences().len());
    for (orig, rt) in doc.sentences().iter().zip(reparsed.sentences().iter()) {
        assert_eq!(rt.constituency(), orig.constituency());
        assert_eq!(rt.sentiment().unwrap(), orig.sentiment().unwrap());
    }

    // 7. Verify Sentence::empty_words immutability and multi-document bulk_process chain isolation.
    let pretok_opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,pos,constituency,sentiment,coref")
                .unwrap(),
        )
        .with_processor_option("tokenize", "pretokenized", true)
        .with_processor_option("pos", "model_path", pos_dir.to_string_lossy().as_ref())
        .with_processor_option("pos", "pretrain_path", pt_dir.to_string_lossy().as_ref())
        .with_processor_option(
            "constituency",
            "model_path",
            const_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "constituency",
            "pretrain_path",
            pt_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "constituency",
            "bert_model_path",
            hf_dir.to_string_lossy().as_ref(),
        )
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
        .with_processor_option("coref", "model_path", coref_dir.to_string_lossy().as_ref())
        .with_processor_option(
            "coref",
            "bert_model_path",
            hf_dir.to_string_lossy().as_ref(),
        );
    let pretok_pipe = Pipeline::with_options(pretok_opts).unwrap();

    let make_doc_with_empty = |s0_words: &[&str], s1_words: &[&str]| -> Document {
        let mut s0 = Sentence::new(
            s0_words
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    Token::from_word(Word::new(WordId::Single((i + 1) as u32), *w)).unwrap()
                })
                .collect(),
        );
        s0.empty_words_mut()
            .push(Word::new(WordId::Empty { major: 1, minor: 1 }, "_"));
        let s1 = Sentence::new(
            s1_words
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    Token::from_word(Word::new(WordId::Single((i + 1) as u32), *w)).unwrap()
                })
                .collect(),
        );
        Document::new(vec![s0, s1])
    };

    let d1 = make_doc_with_empty(&["Alice", "met", "Bob", "."], &["She", "smiled", "."]);
    let d2 = make_doc_with_empty(&["New", "York", "."], &["It", "shines", "."]);
    let empty_before_1 = d1.sentences()[0].empty_words().to_vec();
    let empty_before_2 = d2.sentences()[0].empty_words().to_vec();

    let single_1 = pretok_pipe
        .process(PipelineInput::Document(d1.clone()))
        .unwrap();
    let single_2 = pretok_pipe
        .process(PipelineInput::Document(d2.clone()))
        .unwrap();
    let bulk_out = pretok_pipe
        .bulk_process(vec![
            PipelineInput::Document(d1),
            PipelineInput::Document(d2),
        ])
        .unwrap();
    assert_eq!(bulk_out.len(), 2);
    assert_eq!(bulk_out[0].coref(), single_1.coref());
    assert_eq!(bulk_out[1].coref(), single_2.coref());
    assert_eq!(
        bulk_out[0].sentences()[0].empty_words(),
        empty_before_1.as_slice()
    );
    assert_eq!(
        bulk_out[1].sentences()[0].empty_words(),
        empty_before_2.as_slice()
    );

    // CoNLL-U round-trip preserves Enhanced UD empty nodes alongside constituency & sentiment.
    let conllu_empty = CoNLL::doc2conll_text(&bulk_out[0]);
    let reparsed_empty = CoNLL::conll2doc(&conllu_empty).unwrap();
    assert_eq!(
        reparsed_empty.sentences()[0].empty_words().len(),
        empty_before_1.len()
    );
    assert_eq!(
        reparsed_empty.sentences()[0].constituency(),
        bulk_out[0].sentences()[0].constituency()
    );

    let _ = std::fs::remove_dir_all(&dir);
}
