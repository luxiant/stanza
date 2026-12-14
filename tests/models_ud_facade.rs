//! End-to-end integration tests verifying the stage-1 layer-6 `stanza` facade surface
//! (`stanza_resf::models` 8-module crate + 14 root re-exports) across:
//! 1. All 5 core UD models (`TokenizerModel`, `MwtModel`, `PosModel`, `LemmaModel`, `DepparseModel`)
//!    checkpoint round-trips across canonical `safetensors` bundle, PyTorch ZIP `.pt`, and
//!    PyTorch legacy sequential `.pt`, plus 5-layer `ParityReport` numerical parity and
//!    second-pass `'bert_lora'` adapter loading.
//! 2. Differentiable `forward_loss` + `Tensor::backward()` finite gradients + `Adam` 1-step
//!    parameter updates for all 5 UD models.
//! 3. Compile-time `Send + Sync` static assertions for all public models, processors, and factories.
//! 4. Full vertical UD pipeline execution via `default_pipeline_options` + `Pipeline::with_options`
//!    (`tokenize` -> `mwt` -> `pos` -> `lemma` -> `depparse`), confirming `CoNLL::doc2conll_text`
//!    passes layer-2 `validate_conllu_str` (Level 2) with 0 errors and that `pos` and `depparse`
//!    share a single `FoundationCache` without duplicate auxiliary model loading.

// DD:DQ-136 — Verifies Send + Sync contracts and zero external concrete types across top-level facade.
// DD:DQ-145 — Verifies stage-1 layer-6 root facade re-exports alongside preserved layer-4 pipeline types.
// DD:DQ-146 — Verifies offline checkpoint compatibility, parity, training updates, and vertical UD E2E.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use stanza_resf::models::depparse::{
    DepparseConfig, DepparseGoldArc, DepparseProcessorFactory, DepparseWordInput,
};
use stanza_resf::models::lemma::{LemmaConfig, LemmaProcessorFactory};
use stanza_resf::models::mwt::{MwtConfig, MwtProcessorFactory};
use stanza_resf::models::pos::{PosConfig, PosGoldTags, PosProcessorFactory};
use stanza_resf::models::tokenize::{TokenizeProcessorFactory, TokenizerConfig};
use stanza_resf::models::{
    SEQ2SEQ_EOS_ID, SEQ2SEQ_SOS_ID, Seq2SeqVocab, TokenVocab, foundation_cache_from_context,
    register_ud_models,
};
use stanza_resf::nn::{
    Adam, CharLmConfig, CharLmDirection, CheckpointValue, DeterministicRng, ExecutionMode,
    Optimizer, ParityReport, Tolerance, compare_tensor, detect_checkpoint_format,
};
use stanza_resf::{
    CharLm, CharVocab, Checkpoint, CheckpointFormat, CheckpointLoadOptions, CoNLL, CompositeVocab,
    ComputeDevice, DType, DepparseModel, DepparseProcessor, DeviceSpec, LemmaModel, LemmaProcessor,
    MultiVocab, MwtModel, MwtProcessor, ParamStore, Pipeline, PosModel, PosProcessor, Pretrain,
    ProcessorSpec, Tensor, TokenId, TokenizeProcessor, TokenizerModel, Vocab, VocabEntry,
    default_multilingual_options, default_pipeline_options, default_registry, register_models,
    validate_conllu_str,
};

static E2E_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = E2E_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "stanza_models_ud_facade_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn assert_send_sync<T: Send + Sync>() {}

// ---------------------------------------------------------------------------
// Minimal pure-std PyTorch ZIP (.pt) and Legacy Sequential (.pt) writer helpers
// ---------------------------------------------------------------------------

fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
    buf.push(b'X');
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_short_binbytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    // Protocol 2 BINBYTES (0x42) or LONG_BINBYTES via BINSTRING/SHORT_BINSTRING isn't needed;
    // pickle_safe supports BINBYTES (b'B' + u32 len) and SHORT_BINBYTES (b'C' + u8 len).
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
        buf.push(0x8a); // LONG1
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

    // Row-major strides
    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }

    push_global(buf, "torch._utils", "_rebuild_tensor_v2");
    buf.push(b'(');
    // Persistent storage tuple: ('storage', FloatStorage, key, 'cpu', numel)
    buf.push(b'(');
    push_binunicode(buf, "storage");
    push_global(buf, "torch", "FloatStorage");
    push_binunicode(buf, storage_key);
    push_binunicode(buf, "cpu");
    push_int(buf, numel as i64);
    buf.push(b't');
    buf.push(b'Q'); // BINPERSID
    // storage_offset = 0
    push_int(buf, 0);
    // size tuple
    buf.push(b'(');
    for &d in &dims {
        push_int(buf, d as i64);
    }
    buf.push(b't');
    // stride tuple
    buf.push(b'(');
    for &st in &strides {
        push_int(buf, st as i64);
    }
    buf.push(b't');
    // requires_grad = False
    buf.push(0x89);
    // backward_hooks = OrderedDict()
    push_global(buf, "collections", "OrderedDict");
    buf.push(b')');
    buf.push(b'R');
    buf.push(b't');
    buf.push(b'R');

    storages.push((storage_key.to_string(), vals));
}

fn build_pt_pickle_and_storages(
    ckpt: &Checkpoint,
    extra_state_dicts: &[(&str, &BTreeMap<String, Tensor>)],
) -> (Vec<u8>, Vec<(String, Vec<f32>)>) {
    let mut pkl = Vec::new();
    let mut storages = Vec::new();
    let mut next_storage = 0usize;

    pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);

    // "model" state_dict
    push_binunicode(&mut pkl, "model");
    pkl.extend_from_slice(b"}(");
    for (name, tensor) in &ckpt.tensors {
        push_binunicode(&mut pkl, name);
        let key = next_storage.to_string();
        next_storage += 1;
        push_tensor_entry(&mut pkl, &key, tensor, &mut storages);
    }
    pkl.push(b'u');

    // "config" map
    push_binunicode(&mut pkl, "config");
    push_checkpoint_value(
        &mut pkl,
        &CheckpointValue::Map(ckpt.metadata.config.clone()),
    );

    // All metadata.extras top-level keys (vocab, dict, dicts, etc.)
    for (k, v) in &ckpt.metadata.extras {
        if extra_state_dicts.iter().any(|(ek, _)| ek == k) {
            continue;
        }
        push_binunicode(&mut pkl, k);
        push_checkpoint_value(&mut pkl, v);
    }

    // Optional extra top-level tensor dicts (e.g., "bert_lora")
    for (top_key, tensor_map) in extra_state_dicts {
        push_binunicode(&mut pkl, top_key);
        pkl.extend_from_slice(b"}(");
        for (name, tensor) in *tensor_map {
            push_binunicode(&mut pkl, name);
            let key = next_storage.to_string();
            next_storage += 1;
            push_tensor_entry(&mut pkl, &key, tensor, &mut storages);
        }
        pkl.push(b'u');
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

        // Local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // STORE
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // flags
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // STORE
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central_dir.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    let count = entries.len() as u16;
    out.extend_from_slice(&central_dir);

    // End of central directory record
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

fn write_pytorch_zip_pt(
    path: &Path,
    ckpt: &Checkpoint,
    extra_state_dicts: &[(&str, &BTreeMap<String, Tensor>)],
) {
    let (pkl, storages) = build_pt_pickle_and_storages(ckpt, extra_state_dicts);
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

fn write_pytorch_legacy_pt(
    path: &Path,
    ckpt: &Checkpoint,
    extra_state_dicts: &[(&str, &BTreeMap<String, Tensor>)],
) {
    let (root_pkl, storages) = build_pt_pickle_and_storages(ckpt, extra_state_dicts);
    let mut stream = Vec::new();
    // #0 magic 0x1950a86a20f9469cfc6c
    stream.extend_from_slice(&[0x80, 0x02, 0x8a, 10]);
    stream.extend_from_slice(&[0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19]);
    stream.push(b'.');
    // #1 protocol 1001
    stream.extend_from_slice(&[0x80, 0x02, b'M']);
    stream.extend_from_slice(&1001u16.to_le_bytes());
    stream.push(b'.');
    // #2 sys_info
    stream.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
    push_binunicode(&mut stream, "little_endian");
    stream.push(0x88);
    stream.extend_from_slice(b"u.");
    // #3 root dict pickle
    stream.extend_from_slice(&root_pkl);
    // #4 storage_keys list
    stream.extend_from_slice(&[0x80, 0x02, b']', b'(']);
    for (key, _) in &storages {
        push_binunicode(&mut stream, key);
    }
    stream.extend_from_slice(b"e.");
    // Raw storages: 8-byte little-endian numel + f32 data
    for (_, vals) in storages {
        stream.extend_from_slice(&(vals.len() as i64).to_le_bytes());
        for v in vals {
            stream.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, stream).unwrap();
}

// ---------------------------------------------------------------------------
// Synthetic small UD model builders
// ---------------------------------------------------------------------------

fn build_small_tokenizer(dev: &ComputeDevice) -> TokenizerModel {
    let chars: Vec<String> = "Thecanotsat. \n".chars().map(|c| c.to_string()).collect();
    let vocab = TokenVocab::from_units(chars, "en");
    let mut cfg = TokenizerConfig::new("en", vocab.len());
    cfg.emb_dim = 6;
    cfg.hidden_dim = 8;
    cfg.rnn_layers = 1;
    cfg.dropout = 0.0;
    cfg.feat_dropout = 0.0;
    cfg.hierarchical = false;
    cfg.conv_res = None;
    cfg.use_mwt = true;
    let mut rng = DeterministicRng::from_u64(101);
    TokenizerModel::new(cfg, vocab, dev.clone(), &mut rng).unwrap()
}

fn build_small_mwt(dev: &ComputeDevice) -> MwtModel {
    let chars: Vec<String> = "cannot ".chars().map(|c| c.to_string()).collect();
    let vocab = Seq2SeqVocab::from_units(chars, "en");
    let mut cfg = MwtConfig::new("en", vocab.len());
    cfg.emb_dim = 6;
    cfg.hidden_dim = 8;
    cfg.num_layers = 1;
    cfg.dropout = 0.0;
    cfg.emb_dropout = 0.0;
    cfg.beam_size = 1;
    cfg.ensemble_dict = true;
    let mut dict = BTreeMap::new();
    dict.insert("cannot".to_string(), "can not".to_string());
    let mut rng = DeterministicRng::from_u64(202);
    MwtModel::new(cfg, vocab, dict, dev.clone(), &mut rng).unwrap()
}

fn build_small_lemma(dev: &ComputeDevice) -> LemmaModel {
    let chars: Vec<String> = "Thecanotsat.".chars().map(|c| c.to_string()).collect();
    let char_vocab = Seq2SeqVocab::from_units(chars, "en");
    let pos_vocab = Seq2SeqVocab::from_units(["DET", "AUX", "PART", "VERB", "NOUN", "PUNCT"], "en");
    let mut cfg = LemmaConfig::new("en", char_vocab.len(), pos_vocab.len());
    cfg.emb_dim = 6;
    cfg.pos_dim = 6;
    cfg.hidden_dim = 8;
    cfg.num_layers = 1;
    cfg.dropout = 0.0;
    cfg.emb_dropout = 0.0;
    cfg.beam_size = 1;
    cfg.ensemble_dict = true;
    let mut pos_dict: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut star = BTreeMap::new();
    star.insert("The".to_string(), "the".to_string());
    star.insert("can".to_string(), "can".to_string());
    star.insert("not".to_string(), "not".to_string());
    star.insert("sat".to_string(), "sit".to_string());
    star.insert(".".to_string(), ".".to_string());
    pos_dict.insert("*".to_string(), star);
    let mut rng = DeterministicRng::from_u64(303);
    LemmaModel::new(cfg, char_vocab, pos_vocab, pos_dict, dev.clone(), &mut rng).unwrap()
}

fn build_shared_ud_vocab() -> MultiVocab {
    let mut mv = MultiVocab::new();
    mv.insert(
        "word",
        VocabEntry::Base(Vocab::from_units(
            ["the", "can", "not", "sat", "cat", "."],
            "en",
            true,
        )),
    );
    mv.insert(
        "lemma",
        VocabEntry::Base(Vocab::from_units(
            ["the", "can", "not", "sit", "cat", "."],
            "en",
            true,
        )),
    );
    mv.insert(
        "upos",
        VocabEntry::Base(Vocab::from_units(
            ["DET", "AUX", "PART", "VERB", "NOUN", "PUNCT"],
            "en",
            false,
        )),
    );
    mv.insert(
        "xpos",
        VocabEntry::Base(Vocab::from_units(
            ["DT", "MD", "RB", "VBD", "NN", "."],
            "en",
            false,
        )),
    );
    let feats =
        CompositeVocab::build_keyed(["Number=Sing", "Tense=Past|VerbForm=Fin", "_"], "en", "|")
            .unwrap();
    mv.insert("feats", VocabEntry::Composite(feats));
    mv.insert(
        "deprel",
        VocabEntry::Base(Vocab::from_units(
            ["root", "det", "aux", "advmod", "nsubj", "obj", "punct"],
            "en",
            false,
        )),
    );
    mv.insert(
        "char",
        VocabEntry::Char(CharVocab::build_from_texts(
            ["The", "can", "not", "sat", "cat", ".", "<ROOT>"],
            "en",
            0,
            false,
        )),
    );
    mv
}

fn build_small_pretrain(dev: &ComputeDevice) -> Arc<Pretrain> {
    let vocab = Vocab::from_units(["the", "can", "not", "sat", "cat", "."], "en", true);
    let n = vocab.len();
    let data: Vec<f32> = (0..n * 4).map(|i| ((i % 7) as f32) * 0.12 - 0.3).collect();
    let emb = Tensor::from_slice_f32(&data, [n, 4], dev).unwrap();
    Arc::new(Pretrain::from_parts(vocab, emb).unwrap())
}

fn build_small_charlm(
    dir: CharLmDirection,
    dev: &ComputeDevice,
    seed: u64,
) -> (Arc<CharLm>, ParamStore) {
    let cv = CharVocab::build_from_texts(
        ["The", "can", "not", "sat", "cat", ".", "\n", " "],
        "en",
        0,
        false,
    );
    let cfg = CharLmConfig::new(cv.len(), 4, 6)
        .with_direction(dir)
        .with_num_layers(1);
    let store = ParamStore::new(dev.clone(), DType::F32);
    let mut rng = DeterministicRng::from_u64(seed);
    let clm = CharLm::new(&store.scope(""), cfg, cv, &mut rng).unwrap();
    (Arc::new(clm), store)
}

fn build_small_pos(
    dev: &ComputeDevice,
    pt: Option<Arc<Pretrain>>,
    fwd: Option<Arc<CharLm>>,
    bwd: Option<Arc<CharLm>>,
) -> PosModel {
    let vocab = build_shared_ud_vocab();
    let mut cfg = PosConfig::new("en", 8);
    cfg.word_emb_dim = 6;
    cfg.transformed_dim = 6;
    cfg.char = true;
    cfg.charlm = fwd.is_some() && bwd.is_some();
    cfg.char_emb_dim = 4;
    cfg.char_hidden_dim = 6;
    cfg.char_num_layers = 1;
    cfg.num_layers = 1;
    cfg.deep_biaff_hidden_dim = 8;
    cfg.composite_deep_biaff_hidden_dim = 6;
    cfg.tag_emb_dim = 4;
    cfg.dropout = 0.0;
    cfg.rec_dropout = 0.0;
    cfg.word_dropout = 0.0;
    let mut rng = DeterministicRng::from_u64(404);
    let model = PosModel::new(
        cfg,
        vocab,
        Vec::new(),
        pt,
        fwd,
        bwd,
        None,
        dev.clone(),
        &mut rng,
    )
    .unwrap();
    // Bias upos_clf toward valid UD UPOS tag "VERB" (index 7) so untrained weights emit valid UD tags.
    let upos_bias = model.param_store().get("upos_clf.bias").unwrap().unwrap();
    let upos_len = upos_bias.shape().dims()[0];
    let mut bias_vals = vec![-1.0f32; upos_len];
    bias_vals[7] = 2.0; // "VERB"
    upos_bias
        .set(&Tensor::from_slice_f32(&bias_vals, [upos_len], dev).unwrap())
        .unwrap();
    model
}

fn build_small_depparse(
    dev: &ComputeDevice,
    pt: Option<Arc<Pretrain>>,
    fwd: Option<Arc<CharLm>>,
    bwd: Option<Arc<CharLm>>,
) -> DepparseModel {
    let vocab = build_shared_ud_vocab();
    let mut cfg = DepparseConfig::new("en", 8);
    cfg.word_emb_dim = 6;
    cfg.tag_emb_dim = 4;
    cfg.transformed_dim = 6;
    cfg.char = true;
    cfg.charlm = fwd.is_some() && bwd.is_some();
    cfg.char_emb_dim = 4;
    cfg.char_hidden_dim = 6;
    cfg.char_num_layers = 1;
    cfg.num_layers = 1;
    cfg.deep_biaff_hidden_dim = 8;
    cfg.deep_biaff_output_dim = 6;
    cfg.dropout = 0.0;
    cfg.rec_dropout = 0.0;
    cfg.word_dropout = 0.0;
    let mut rng = DeterministicRng::from_u64(505);
    DepparseModel::new(
        cfg,
        vocab,
        Vec::new(),
        pt,
        fwd,
        bwd,
        None,
        dev.clone(),
        &mut rng,
    )
    .unwrap()
}

fn encode_seq2seq_src(vocab: &Seq2SeqVocab, text: &str) -> Vec<usize> {
    let mut seq = Vec::with_capacity(text.chars().count() + 2);
    seq.push(SEQ2SEQ_SOS_ID);
    for ch in text.chars() {
        seq.push(vocab.char2id(ch));
    }
    seq.push(SEQ2SEQ_EOS_ID);
    seq
}

fn encode_seq2seq_tgt(vocab: &Seq2SeqVocab, text: &str) -> (Vec<usize>, Vec<usize>) {
    let mut tgt_in = Vec::with_capacity(text.chars().count() + 1);
    let mut tgt_out = Vec::with_capacity(text.chars().count() + 1);
    tgt_in.push(SEQ2SEQ_SOS_ID);
    for ch in text.chars() {
        let id = vocab.char2id(ch);
        tgt_in.push(id);
        tgt_out.push(id);
    }
    tgt_out.push(SEQ2SEQ_EOS_ID);
    (tgt_in, tgt_out)
}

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

// ---------------------------------------------------------------------------
// Test 1: Compile-time Send + Sync contracts and facade surface
// ---------------------------------------------------------------------------

#[test]
fn facade_models_types_are_send_and_sync() {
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

    assert_send_sync::<TokenizeProcessorFactory>();
    assert_send_sync::<MwtProcessorFactory>();
    assert_send_sync::<PosProcessorFactory>();
    assert_send_sync::<LemmaProcessorFactory>();
    assert_send_sync::<DepparseProcessorFactory>();

    // Verify top-level registry helpers work without global mutable state.
    let mut reg = stanza_resf::ProcessorRegistry::empty();
    register_ud_models(&mut reg).unwrap();
    let mut reg2 = stanza_resf::ProcessorRegistry::with_builtins();
    register_models(&mut reg2).unwrap();
    let def_reg = default_registry();
    for name in ["tokenize", "mwt", "pos", "lemma", "depparse"] {
        assert!(reg.contains(name, None));
        assert!(reg2.contains(name, None));
        assert!(def_reg.contains(name, None));
    }
    let _p_opts = default_pipeline_options("en");
    let _m_opts = default_multilingual_options();
}

// ---------------------------------------------------------------------------
// Test 2: All 5 UD models 3-format checkpoint round-trip + ParityReport + bert_lora
// ---------------------------------------------------------------------------

#[test]
fn facade_five_ud_models_checkpoint_formats_parity_and_lora() {
    let dir = temp_dir("ckpt_formats");
    let dev = ComputeDevice::cpu();
    let tol = Tolerance::forward_f32();
    let pt = build_small_pretrain(&dev);

    // 1. TokenizerModel: bundle + ZIP .pt + legacy .pt + ParityReport
    {
        let tok = build_small_tokenizer(&dev);
        let ckpt = tok.to_checkpoint().unwrap();
        let bundle_dir = dir.join("tok_bundle");
        let zip_pt = dir.join("tok_zip.pt");
        let leg_pt = dir.join("tok_legacy.pt");
        tok.save_bundle(&bundle_dir).unwrap();
        write_pytorch_zip_pt(&zip_pt, &ckpt, &[]);
        write_pytorch_legacy_pt(&leg_pt, &ckpt, &[]);
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&leg_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        let sample_ids = Tensor::from_slice_u32(&[2, 3, 4, 5], [1, 4], &dev).unwrap();
        let sample_feats = Tensor::zeros([1, 4, 5], DType::F32, &dev).unwrap();
        let ref_out = tok
            .forward(
                &sample_ids,
                &sample_feats,
                &[4],
                None,
                ExecutionMode::Eval,
                None,
            )
            .unwrap();

        for (label, path) in [
            ("tok_bundle", bundle_dir.as_path()),
            ("tok_zip", zip_pt.as_path()),
            ("tok_legacy", leg_pt.as_path()),
        ] {
            let loaded = TokenizerModel::load(path, None, dev.clone()).unwrap();
            let out = loaded
                .forward(
                    &sample_ids,
                    &sample_feats,
                    &[4],
                    None,
                    ExecutionMode::Eval,
                    None,
                )
                .unwrap();
            let mut report = ParityReport::new();
            report.insert(compare_tensor(label, &out, &ref_out, tol).unwrap());
            assert!(report.all_passed(), "{}", report.format_summary());
        }
    }

    // 2. MwtModel: bundle + ZIP .pt + legacy .pt + deterministic output parity
    {
        let mwt = build_small_mwt(&dev);
        let ckpt = mwt.to_checkpoint().unwrap();
        let bundle_dir = dir.join("mwt_bundle");
        let zip_pt = dir.join("mwt_zip.pt");
        let leg_pt = dir.join("mwt_legacy.pt");
        mwt.save_bundle(&bundle_dir).unwrap();
        write_pytorch_zip_pt(&zip_pt, &ckpt, &[]);
        write_pytorch_legacy_pt(&leg_pt, &ckpt, &[]);
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&leg_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        let ref_exp = mwt.expand_tokens(&["cannot", "cat"]).unwrap();
        let src_seq = encode_seq2seq_src(mwt.vocab(), "cannot");
        let (tgt_in, tgt_out) = encode_seq2seq_tgt(mwt.vocab(), "can not");
        let mut ref_rng = DeterministicRng::from_u64(77);
        let ref_loss = mwt
            .forward_loss(
                std::slice::from_ref(&src_seq),
                std::slice::from_ref(&tgt_in),
                std::slice::from_ref(&tgt_out),
                &mut ref_rng,
            )
            .unwrap();
        for (label, path) in [
            ("mwt_bundle", bundle_dir.as_path()),
            ("mwt_zip", zip_pt.as_path()),
            ("mwt_legacy", leg_pt.as_path()),
        ] {
            let loaded = MwtModel::load(path, dev.clone()).unwrap();
            assert_eq!(loaded.expand_tokens(&["cannot", "cat"]).unwrap(), ref_exp);
            let mut rng = DeterministicRng::from_u64(77);
            let loss = loaded
                .forward_loss(
                    std::slice::from_ref(&src_seq),
                    std::slice::from_ref(&tgt_in),
                    std::slice::from_ref(&tgt_out),
                    &mut rng,
                )
                .unwrap();
            let mut report = ParityReport::new();
            report.insert(compare_tensor(label, &loss, &ref_loss, tol).unwrap());
            assert!(report.all_passed(), "{}", report.format_summary());
        }
    }

    // 3. LemmaModel: bundle + ZIP .pt + legacy .pt + ParityReport
    {
        let lemma = build_small_lemma(&dev);
        let ckpt = lemma.to_checkpoint().unwrap();
        let bundle_dir = dir.join("lemma_bundle");
        let zip_pt = dir.join("lemma_zip.pt");
        let leg_pt = dir.join("lemma_legacy.pt");
        lemma.save_bundle(&bundle_dir).unwrap();
        write_pytorch_zip_pt(&zip_pt, &ckpt, &[]);
        write_pytorch_legacy_pt(&leg_pt, &ckpt, &[]);
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&leg_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        let ref_pred = lemma
            .predict_lemmas(&[("sat", "VERB"), ("cat", "NOUN")])
            .unwrap();
        let src_seq = encode_seq2seq_src(lemma.char_vocab(), "sat");
        let (tgt_in, tgt_out) = encode_seq2seq_tgt(lemma.char_vocab(), "sit");
        let pos_id = lemma.pos_vocab().unit2id("VERB");
        let mut ref_rng = DeterministicRng::from_u64(88);
        let ref_loss = lemma
            .forward_loss(
                std::slice::from_ref(&src_seq),
                std::slice::from_ref(&tgt_in),
                std::slice::from_ref(&tgt_out),
                Some(&[pos_id]),
                Some(&[0]),
                &mut ref_rng,
            )
            .unwrap();
        for (label, path) in [
            ("lemma_bundle", bundle_dir.as_path()),
            ("lemma_zip", zip_pt.as_path()),
            ("lemma_legacy", leg_pt.as_path()),
        ] {
            let loaded = LemmaModel::load(path, dev.clone()).unwrap();
            assert_eq!(
                loaded
                    .predict_lemmas(&[("sat", "VERB"), ("cat", "NOUN")])
                    .unwrap(),
                ref_pred
            );
            let mut rng = DeterministicRng::from_u64(88);
            let loss = loaded
                .forward_loss(
                    std::slice::from_ref(&src_seq),
                    std::slice::from_ref(&tgt_in),
                    std::slice::from_ref(&tgt_out),
                    Some(&[pos_id]),
                    Some(&[0]),
                    &mut rng,
                )
                .unwrap();
            let mut report = ParityReport::new();
            report.insert(compare_tensor(label, &loss, &ref_loss, tol).unwrap());
            assert!(report.all_passed(), "{}", report.format_summary());
        }
    }

    // Build synthetic PEFT 'bert_lora' delta map to verify second-pass LoRA loading on POS & Depparse.
    let mut bert_lora = BTreeMap::new();
    bert_lora.insert(
        "base_model.model.encoder.layer.0.attention.self.query.lora_A.default.weight".to_string(),
        Tensor::from_slice_f32(&[0.1, -0.2, 0.3, 0.4], [2, 2], &dev).unwrap(),
    );
    bert_lora.insert(
        "base_model.model.encoder.layer.0.attention.self.query.lora_B.default.weight".to_string(),
        Tensor::from_slice_f32(&[0.05, 0.0, -0.05, 0.1], [2, 2], &dev).unwrap(),
    );

    // 4. PosModel: bundle + ZIP .pt (with bert_lora) + legacy .pt (with bert_lora) + ParityReport
    {
        let pos = build_small_pos(&dev, Some(Arc::clone(&pt)), None, None);
        let ckpt = pos.to_checkpoint().unwrap();
        let bundle_dir = dir.join("pos_bundle");
        let zip_pt = dir.join("pos_zip.pt");
        let leg_pt = dir.join("pos_legacy.pt");
        pos.save_bundle(&bundle_dir).unwrap();
        write_pytorch_zip_pt(&zip_pt, &ckpt, &[("bert_lora", &bert_lora)]);
        write_pytorch_legacy_pt(&leg_pt, &ckpt, &[("bert_lora", &bert_lora)]);
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&leg_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        let sents = vec![vec![
            "the".to_string(),
            "cat".to_string(),
            "sat".to_string(),
        ]];
        let ref_logits = pos.forward(&sents).unwrap();

        for (label, path, expect_lora) in [
            ("pos_bundle", bundle_dir.as_path(), false),
            ("pos_zip", zip_pt.as_path(), true),
            ("pos_legacy", leg_pt.as_path(), true),
        ] {
            let loaded = PosModel::load(
                path,
                dev.clone(),
                &CheckpointLoadOptions::new(),
                Some(Arc::clone(&pt)),
                None,
                None,
                None,
            )
            .unwrap();
            let logits = loaded.forward(&sents).unwrap();
            let mut report = ParityReport::new();
            report.insert(compare_tensor(label, &logits.upos, &ref_logits.upos, tol).unwrap());
            assert!(report.all_passed(), "{}", report.format_summary());
            if expect_lora {
                let adapter = loaded
                    .lora_adapter()
                    .expect("expected second-pass bert_lora adapter");
                assert!(
                    adapter
                        .tensors()
                        .contains_key("encoder.layer.0.attention.self.query.lora_A.weight")
                );
            }
        }
    }

    // 5. DepparseModel: bundle + ZIP .pt (with bert_lora) + legacy .pt (with bert_lora) + ParityReport
    {
        let dep = build_small_depparse(&dev, Some(Arc::clone(&pt)), None, None);
        let ckpt = dep.to_checkpoint().unwrap();
        let bundle_dir = dir.join("dep_bundle");
        let zip_pt = dir.join("dep_zip.pt");
        let leg_pt = dir.join("dep_legacy.pt");
        dep.save_bundle(&bundle_dir).unwrap();
        write_pytorch_zip_pt(&zip_pt, &ckpt, &[("bert_lora", &bert_lora)]);
        write_pytorch_legacy_pt(&leg_pt, &ckpt, &[("bert_lora", &bert_lora)]);
        assert_eq!(
            detect_checkpoint_format(&zip_pt).unwrap(),
            CheckpointFormat::PytorchZip
        );
        assert_eq!(
            detect_checkpoint_format(&leg_pt).unwrap(),
            CheckpointFormat::PyTorchLegacy
        );

        let sents = vec![vec![
            DepparseWordInput::new("the", Some("the"), Some("DET"), Some("DT"), None),
            DepparseWordInput::new(
                "cat",
                Some("cat"),
                Some("NOUN"),
                Some("NN"),
                Some("Number=Sing"),
            ),
            DepparseWordInput::new(
                "sat",
                Some("sit"),
                Some("VERB"),
                Some("VBD"),
                Some("Tense=Past|VerbForm=Fin"),
            ),
        ]];
        let ref_scores = dep.forward(&sents).unwrap();

        for (label, path, expect_lora) in [
            ("dep_bundle", bundle_dir.as_path(), false),
            ("dep_zip", zip_pt.as_path(), true),
            ("dep_legacy", leg_pt.as_path(), true),
        ] {
            let loaded = DepparseModel::load(
                path,
                dev.clone(),
                &CheckpointLoadOptions::new(),
                Some(Arc::clone(&pt)),
                None,
                None,
                None,
            )
            .unwrap();
            let scores = loaded.forward(&sents).unwrap();
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(label, &scores.deprel_scores, &ref_scores.deprel_scores, tol)
                    .unwrap(),
            );
            assert!(report.all_passed(), "{}", report.format_summary());
            if expect_lora {
                let adapter = loaded
                    .lora_adapter()
                    .expect("expected second-pass bert_lora adapter");
                assert!(
                    adapter
                        .tensors()
                        .contains_key("encoder.layer.0.attention.self.query.lora_B.weight")
                );
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Test 3: All 5 UD models forward_loss + backward() + Adam 1-step param update
// ---------------------------------------------------------------------------

#[test]
fn facade_five_ud_models_forward_loss_backward_and_optimizer_step() {
    let dev = ComputeDevice::cpu();
    let pt = build_small_pretrain(&dev);

    // 1. TokenizerModel
    {
        let tok = build_small_tokenizer(&dev);
        let before = snapshot_params(tok.param_store());
        let ids = Tensor::from_slice_u32(&[2, 3, 4, 5], [1, 4], &dev).unwrap();
        let feats = Tensor::zeros([1, 4, 5], DType::F32, &dev).unwrap();
        let mut rng = DeterministicRng::from_u64(1);
        let loss = tok
            .forward_loss(&ids, &feats, &[4], &[0, 1, 0, 2], None, &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(tok.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        let after = snapshot_params(tok.param_store());
        assert!(count_changed_params(&before, &after) > 0);
    }

    // 2. MwtModel
    {
        let mwt = build_small_mwt(&dev);
        let before = snapshot_params(mwt.param_store());
        let src_seq = encode_seq2seq_src(mwt.vocab(), "cannot");
        let (tgt_in, tgt_out) = encode_seq2seq_tgt(mwt.vocab(), "can not");
        let mut rng = DeterministicRng::from_u64(2);
        let loss = mwt
            .forward_loss(&[src_seq], &[tgt_in], &[tgt_out], &mut rng)
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(mwt.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        let after = snapshot_params(mwt.param_store());
        assert!(count_changed_params(&before, &after) > 0);
    }

    // 3. PosModel
    {
        let pos = build_small_pos(&dev, Some(Arc::clone(&pt)), None, None);
        let before = snapshot_params(pos.param_store());
        let sents = vec![vec![
            "the".to_string(),
            "cat".to_string(),
            "sat".to_string(),
        ]];
        let gold = vec![PosGoldTags {
            upos: Some(vec!["DET".into(), "NOUN".into(), "VERB".into()]),
            xpos: Some(vec!["DT".into(), "NN".into(), "VBD".into()]),
            feats: Some(vec![
                "_".into(),
                "Number=Sing".into(),
                "Tense=Past|VerbForm=Fin".into(),
            ]),
        }];
        let mut rng = DeterministicRng::from_u64(3);
        let loss = pos.forward_loss(&sents, &gold, &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(pos.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        let after = snapshot_params(pos.param_store());
        assert!(count_changed_params(&before, &after) > 0);
    }

    // 4. LemmaModel
    {
        let lemma = build_small_lemma(&dev);
        let before = snapshot_params(lemma.param_store());
        let src_seq = encode_seq2seq_src(lemma.char_vocab(), "sat");
        let (tgt_in, tgt_out) = encode_seq2seq_tgt(lemma.char_vocab(), "sit");
        let pos_id = lemma.pos_vocab().unit2id("VERB");
        let mut rng = DeterministicRng::from_u64(4);
        let loss = lemma
            .forward_loss(
                &[src_seq],
                &[tgt_in],
                &[tgt_out],
                Some(&[pos_id]),
                Some(&[0]),
                &mut rng,
            )
            .unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(lemma.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        let after = snapshot_params(lemma.param_store());
        assert!(count_changed_params(&before, &after) > 0);
    }

    // 5. DepparseModel
    {
        let dep = build_small_depparse(&dev, Some(Arc::clone(&pt)), None, None);
        let before = snapshot_params(dep.param_store());
        let sents = vec![vec![
            DepparseWordInput::new("the", Some("the"), Some("DET"), Some("DT"), None),
            DepparseWordInput::new(
                "cat",
                Some("cat"),
                Some("NOUN"),
                Some("NN"),
                Some("Number=Sing"),
            ),
            DepparseWordInput::new(
                "sat",
                Some("sit"),
                Some("VERB"),
                Some("VBD"),
                Some("Tense=Past|VerbForm=Fin"),
            ),
        ]];
        let gold = vec![vec![
            DepparseGoldArc {
                head: 2,
                deprel: "det".into(),
            },
            DepparseGoldArc {
                head: 3,
                deprel: "nsubj".into(),
            },
            DepparseGoldArc {
                head: 0,
                deprel: "root".into(),
            },
        ]];
        let mut rng = DeterministicRng::from_u64(5);
        let loss = dep.forward_loss(&sents, &gold, &mut rng).unwrap();
        assert!(loss.to_scalar_f32().unwrap().is_finite());
        let grads = loss.backward().unwrap();
        let mut opt = Adam::new(1e-2).unwrap();
        let stats = opt.step(dep.param_store(), &grads).unwrap();
        assert!(stats.updated_params > 0);
        let after = snapshot_params(dep.param_store());
        assert!(count_changed_params(&before, &after) > 0);
    }
}

// ---------------------------------------------------------------------------
// Test 4: Full vertical UD pipeline via top-level stanza facade
// ---------------------------------------------------------------------------

#[test]
fn facade_vertical_ud_pipeline_e2e_conllu_level2_and_shared_foundation_cache() {
    let dir = temp_dir("vertical_ud_e2e");
    let dev = ComputeDevice::cpu();

    // 1. Train tiny TokenizerModel briefly on "The cannot sat." so it deterministically emits:
    //    "The" (tok end=1), "cannot" (MWT end=3), "sat" (tok end=1), "." (sent end=2).
    let tok = build_small_tokenizer(&dev);
    let raw_text = "The cannot sat.";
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
    assert_eq!(seq_len, 15); // "T h e   c a n n o t   s a t ."
    // Targets per char: 'e'(2)->1, 't'(9)->3 (MWT!), 't'(13)->1, '.'(14)->2 (sent end)
    let mut targets = vec![0i64; seq_len];
    targets[2] = 1;
    targets[9] = 3;
    targets[13] = 1;
    targets[14] = 2;
    let ids_u32: Vec<u32> = norm_chars.iter().map(|&id| id as u32).collect();
    let ids_t = Tensor::from_slice_u32(&ids_u32, [1, seq_len], &dev).unwrap();
    let feats_t =
        Tensor::from_slice_f32(&feats_flat, [1, seq_len, tok.config().feat_dim], &dev).unwrap();
    let mut opt = Adam::new(0.08).unwrap();
    let mut rng = DeterministicRng::from_u64(999);
    for _ in 0..80 {
        let loss = tok
            .forward_loss(&ids_t, &feats_t, &[seq_len], &targets, None, &mut rng)
            .unwrap();
        let grads = loss.backward().unwrap();
        opt.step(tok.param_store(), &grads).unwrap();
    }

    // 2. Build MWT, POS, Lemma, Depparse models plus shared Pretrain + CharLm assets.
    let mwt = build_small_mwt(&dev);
    let lemma = build_small_lemma(&dev);
    let pt = build_small_pretrain(&dev);
    let (fwd_clm, fwd_store) = build_small_charlm(CharLmDirection::Forward, &dev, 601);
    let (bwd_clm, bwd_store) = build_small_charlm(CharLmDirection::Backward, &dev, 602);
    let pos = build_small_pos(
        &dev,
        Some(Arc::clone(&pt)),
        Some(Arc::clone(&fwd_clm)),
        Some(Arc::clone(&bwd_clm)),
    );
    let dep = build_small_depparse(
        &dev,
        Some(Arc::clone(&pt)),
        Some(Arc::clone(&fwd_clm)),
        Some(Arc::clone(&bwd_clm)),
    );

    // 3. Persist all models and shared auxiliary assets as canonical safetensors bundles.
    let tok_dir = dir.join("tokenize");
    let mwt_dir = dir.join("mwt");
    let pos_dir = dir.join("pos");
    let lemma_dir = dir.join("lemma");
    let dep_dir = dir.join("depparse");
    let pt_dir = dir.join("pretrain");
    let fwd_dir = dir.join("forward_charlm");
    let bwd_dir = dir.join("backward_charlm");

    tok.save_bundle(&tok_dir).unwrap();
    mwt.save_bundle(&mwt_dir).unwrap();
    pos.save_bundle(&pos_dir).unwrap();
    lemma.save_bundle(&lemma_dir).unwrap();
    dep.save_bundle(&dep_dir).unwrap();
    pt.save_bundle(&pt_dir).unwrap();
    fwd_clm
        .save_bundle_with_store(&fwd_dir, &fwd_store, "")
        .unwrap();
    bwd_clm
        .save_bundle_with_store(&bwd_dir, &bwd_store, "")
        .unwrap();

    // 4. Construct full vertical UD pipeline through top-level stanza facade!
    let opts = default_pipeline_options("en")
        .with_use_resources(false)
        .with_device(DeviceSpec::Cpu)
        .with_processors(
            ProcessorSpec::from_comma_separated("tokenize,mwt,pos,lemma,depparse").unwrap(),
        )
        .with_processor_option("tokenize", "model_path", tok_dir.to_string_lossy().as_ref())
        .with_processor_option("mwt", "model_path", mwt_dir.to_string_lossy().as_ref())
        .with_processor_option("pos", "model_path", pos_dir.to_string_lossy().as_ref())
        .with_processor_option("pos", "pretrain_path", pt_dir.to_string_lossy().as_ref())
        .with_processor_option(
            "pos",
            "forward_charlm_path",
            fwd_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "pos",
            "backward_charlm_path",
            bwd_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option("lemma", "model_path", lemma_dir.to_string_lossy().as_ref())
        .with_processor_option("depparse", "model_path", dep_dir.to_string_lossy().as_ref())
        .with_processor_option(
            "depparse",
            "pretrain_path",
            pt_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "depparse",
            "forward_charlm_path",
            fwd_dir.to_string_lossy().as_ref(),
        )
        .with_processor_option(
            "depparse",
            "backward_charlm_path",
            bwd_dir.to_string_lossy().as_ref(),
        );

    let pipeline = Pipeline::with_options(opts).unwrap();
    assert_eq!(
        pipeline.processor_names(),
        vec!["tokenize", "mwt", "pos", "lemma", "depparse"]
    );

    // Confirm POS and Depparse share a single FoundationCache without duplicate loading.
    let shared_cache = foundation_cache_from_context(pipeline.context()).unwrap();
    let cache_stats = shared_cache.stats().unwrap();
    assert_eq!(
        cache_stats.pretrain_entries, 1,
        "Pretrain must be loaded exactly once and shared between pos and depparse"
    );
    assert_eq!(
        cache_stats.charlm_entries, 2,
        "Forward and backward CharLm must be loaded once each and shared between pos and depparse"
    );

    // 5. Execute raw text vertically through all 5 UD processors.
    let doc = pipeline.process(raw_text).unwrap();
    assert_eq!(doc.sentences().len(), 1);
    let sent = &doc.sentences()[0];

    // Verify MWT expanded "cannot" into "can" + "not" with TokenId::Range(2, 3).
    assert_eq!(sent.tokens().len(), 4);
    assert_eq!(sent.tokens()[1].text(), "cannot");
    assert_eq!(sent.tokens()[1].id(), TokenId::Range { start: 2, end: 3 });

    let words: Vec<&stanza_resf::Word> = sent.words().collect();
    let word_texts: Vec<&str> = words.iter().map(|w| w.text()).collect();
    assert_eq!(word_texts, vec!["The", "can", "not", "sat", "."]);

    // Verify lemmas, POS tags, heads, and deprels are populated on every word.
    let lemmas: Vec<&str> = words.iter().map(|w| w.lemma().unwrap()).collect();
    assert_eq!(lemmas, vec!["the", "can", "not", "sit", "."]);
    for w in &words {
        assert!(w.upos().is_some(), "missing UPOS on word '{}'", w.text());
        assert!(w.head().is_some(), "missing head on word '{}'", w.text());
        assert!(
            w.deprel().is_some(),
            "missing deprel on word '{}'",
            w.text()
        );
    }

    // 6. Serialize to CoNLL-U and verify Level 2 UD validation passes with 0 errors!
    let conllu_text = CoNLL::doc2conll_text(&doc);
    let validation_report = validate_conllu_str(&conllu_text);
    assert!(
        validation_report.is_valid(),
        "CoNLL-U Level 2 validation failed:\n{conllu_text}\nIssues: {:?}",
        validation_report.issues()
    );

    let _ = std::fs::remove_dir_all(&dir);
}
