//! End-to-end integration tests exercising layer-5 neural foundation primitives exclusively
//! through the top-level `stanza` crate facade.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use stanza_resf::nn::{
    Activation, AdamW, CheckpointMetadata, CheckpointValue, ConstantLr, DeterministicRng, Dropout,
    Embedding, ExecutionMode, GoldenCase, GradAccumulator, GradClip, LayerNorm, Linear,
    LinearWarmupCosineLr, LockedDropout, LrScheduler, Optimizer, OptimizerConfig, OptimizerState,
    ParityReport, PlateauMode, ReduceOnPlateauLr, RngSeed, StepLr, Tolerance, WordDropout,
    build_optimizer, clip_gradients, compare_tensor, convert_pytorch_to_safetensors,
    inspect_checkpoint, load_checkpoint, save_checkpoint, verify_golden_case,
};
use stanza_resf::{
    Checkpoint, CheckpointFormat, CheckpointLoadOptions, ComputeDevice, DType, DeviceRequest,
    MultiVocab, ParamStore, Tensor, Vocab, VocabEntry,
};

static FACADE_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = FACADE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "stanza_nn_facade_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn assert_send_sync<T: Send + Sync>() {}

/// Standard IEEE CRC-32 for building minimal STORED ZIP test fixtures without external crates.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Builds a minimal valid STORED ZIP archive from `(entry_name, bytes)` pairs.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for &(name, data) in entries {
        let offset = out.len() as u32;
        let name_bytes = name.as_bytes();
        let checksum = crc32(data);
        let size = data.len() as u32;

        // Local file header
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // STORED
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&checksum.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u32.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory record
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out
}

fn push_short_binunicode(buf: &mut Vec<u8>, s: &str) {
    buf.push(0x8c);
    buf.push(s.len() as u8);
    buf.extend_from_slice(s.as_bytes());
}

/// Builds a synthetic safe PyTorch `.pt` ZIP archive containing a single 2x2 F32 tensor `"w"`.
fn build_synthetic_pytorch_zip() -> Vec<u8> {
    let mut pkl = vec![0x80, 0x02]; // PROTO 2
    pkl.push(b'}'); // EMPTY_DICT
    push_short_binunicode(&mut pkl, "w");
    // GLOBAL torch._utils _rebuild_tensor_v2
    pkl.push(b'c');
    pkl.extend_from_slice(b"torch._utils\n_rebuild_tensor_v2\n");
    // Tuple of 6 args: (BINPERSID, storage_offset=0, size=(2,2), stride=(2,1), requires_grad=False, OrderedDict())
    pkl.push(b'('); // MARK
    // BINPERSID payload: ('storage', FloatStorage, '0', 'cpu', 4)
    pkl.push(b'('); // MARK
    push_short_binunicode(&mut pkl, "storage");
    pkl.push(b'c');
    pkl.extend_from_slice(b"torch\nFloatStorage\n");
    push_short_binunicode(&mut pkl, "0");
    push_short_binunicode(&mut pkl, "cpu");
    pkl.push(b'K');
    pkl.push(4);
    pkl.push(b't'); // TUPLE
    pkl.push(b'Q'); // BINPERSID
    // storage_offset = 0
    pkl.push(b'K');
    pkl.push(0);
    // size = (2, 2)
    pkl.push(b'K');
    pkl.push(2);
    pkl.push(b'K');
    pkl.push(2);
    pkl.push(0x86); // TUPLE2
    // stride = (2, 1)
    pkl.push(b'K');
    pkl.push(2);
    pkl.push(b'K');
    pkl.push(1);
    pkl.push(0x86); // TUPLE2
    // requires_grad = False
    pkl.push(0x89); // NEWFALSE
    // backward_hooks = OrderedDict()
    pkl.push(b'c');
    pkl.extend_from_slice(b"collections\nOrderedDict\n");
    pkl.push(b')'); // EMPTY_TUPLE
    pkl.push(b'R'); // REDUCE
    pkl.push(b't'); // TUPLE (6 args)
    pkl.push(b'R'); // REDUCE _rebuild_tensor_v2
    pkl.push(b's'); // SETITEM
    pkl.push(b'.'); // STOP

    let mut raw_floats = Vec::with_capacity(16);
    for v in [1.5_f32, -2.0, 3.25, 4.0] {
        raw_floats.extend_from_slice(&v.to_le_bytes());
    }
    build_stored_zip(&[
        ("archive/version", b"3\n"),
        ("archive/data.pkl", &pkl),
        ("archive/data/0", &raw_floats),
    ])
}

#[test]
fn facade_core_types_are_send_and_sync() {
    assert_send_sync::<ComputeDevice>();
    assert_send_sync::<DeviceRequest>();
    assert_send_sync::<DType>();
    assert_send_sync::<Tensor>();
    assert_send_sync::<ParamStore>();
    assert_send_sync::<Checkpoint>();
    assert_send_sync::<CheckpointFormat>();
    assert_send_sync::<CheckpointLoadOptions>();
    assert_send_sync::<Linear>();
    assert_send_sync::<Embedding>();
    assert_send_sync::<LayerNorm>();
    assert_send_sync::<Dropout>();
    assert_send_sync::<LockedDropout>();
    assert_send_sync::<WordDropout>();
    assert_send_sync::<OptimizerState>();
    assert_send_sync::<ParityReport>();
}

#[test]
fn facade_device_resolution_tensor_autograd_and_param_store_work() {
    let cpu = ComputeDevice::resolve(DeviceRequest::Cpu).expect("cpu");
    assert!(cpu.is_cpu());

    // Explicit accelerator request fails with E402 when feature is not enabled (default CPU build).
    let cuda_err = ComputeDevice::resolve(DeviceRequest::Cuda(0)).expect_err("cuda unavailable");
    assert_eq!(cuda_err.code(), "E402");
    let metal_err = ComputeDevice::resolve(DeviceRequest::Metal(0)).expect_err("metal unavailable");
    assert_eq!(metal_err.code(), "E402");

    // Non-scalar backward rejected with E401
    let store = ParamStore::new(cpu.clone(), DType::F32);
    let p = store
        .insert_tensor(
            "w",
            Tensor::from_slice_f32(&[1.0, 2.0], [2], &cpu).expect("w"),
            true,
        )
        .expect("ins");
    let non_scalar_err = p.as_tensor().backward().expect_err("non-scalar");
    assert_eq!(non_scalar_err.code(), "E401");

    // Freezing detaches parameter from autograd
    p.freeze();
    assert!(!p.requires_grad());
    let frozen_loss = p.as_tensor().sum_all().expect("sum");
    let frozen_err = frozen_loss.backward().expect_err("detached");
    assert_eq!(frozen_err.code(), "E401");

    p.unfreeze();
    let grads = p
        .as_tensor()
        .sqr()
        .expect("sqr")
        .sum_all()
        .expect("sum")
        .backward()
        .expect("bwd");
    assert_eq!(
        grads
            .get_by_id(p.tensor_id())
            .expect("g")
            .to_vec_f32()
            .expect("v"),
        vec![2.0, 4.0]
    );
}

#[test]
fn facade_checkpoints_safetensors_pytorch_zip_and_security_guards_work() {
    let dir = temp_dir("ckpt");
    let cpu = ComputeDevice::cpu();

    // 1. Safetensors bundle with MultiVocab round-trip
    let mut vocab = MultiVocab::new();
    let word_vocab = Vocab::from_units(["the", "cat"], "en", true);
    vocab.insert("word", VocabEntry::Base(word_vocab));

    let mut bundle = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
        .with_metadata(
            CheckpointMetadata::new()
                .with_model_kind("pos")
                .with_config_entry("hidden_dim", CheckpointValue::Int(128)),
        )
        .with_vocab(vocab);
    bundle.insert_tensor(
        "head.weight",
        Tensor::from_slice_f32(&[0.5, -0.5, 1.0, 2.0], [2, 2], &cpu).expect("t"),
    );
    let bundle_dir = dir.join("pos_bundle");
    save_checkpoint(&bundle_dir, &bundle).expect("save bundle");

    let insp = inspect_checkpoint(&bundle_dir).expect("inspect");
    assert_eq!(insp.format, CheckpointFormat::SafetensorsBundle);
    assert!(insp.tensors.contains_key("head.weight"));

    let loaded = load_checkpoint(&bundle_dir, &CheckpointLoadOptions::default()).expect("load");
    assert!(loaded.vocab.is_some());
    assert_eq!(
        loaded
            .get_tensor("head.weight")
            .expect("w")
            .to_vec_f32()
            .expect("v"),
        vec![0.5, -0.5, 1.0, 2.0]
    );

    // 2. Synthetic safe PyTorch .pt ZIP load and conversion to safetensors
    let pt_path = dir.join("safe.pt");
    fs::write(&pt_path, build_synthetic_pytorch_zip()).expect("write pt");
    let st_path = dir.join("converted.safetensors");
    convert_pytorch_to_safetensors(&pt_path, &st_path, &CheckpointLoadOptions::default())
        .expect("convert");
    let conv = load_checkpoint(&st_path, &CheckpointLoadOptions::default()).expect("load conv");
    assert_eq!(
        conv.get_tensor("w").expect("w").to_vec_f32().expect("v"),
        vec![1.5, -2.0, 3.25, 4.0]
    );

    // 3. Malicious Pickle global (os.system) blocked with E403
    let evil_pkl = b"\x80\x02cos\nsystem\n(X\x02\x00\x00\x00id\x85R.";
    let evil_path = dir.join("evil.pt");
    fs::write(
        &evil_path,
        build_stored_zip(&[("archive/data.pkl", evil_pkl)]),
    )
    .expect("write evil");
    let evil_err =
        load_checkpoint(&evil_path, &CheckpointLoadOptions::default()).expect_err("evil");
    assert_eq!(evil_err.code(), "E403");

    // 4. Zip Slip path traversal blocked with E403
    let slip_path = dir.join("slip.pt");
    fs::write(
        &slip_path,
        build_stored_zip(&[
            ("../escape.txt", b"boom"),
            ("archive/data.pkl", b"\x80\x02}."),
        ]),
    )
    .expect("write slip");
    let slip_err =
        load_checkpoint(&slip_path, &CheckpointLoadOptions::default()).expect_err("slip");
    assert_eq!(slip_err.code(), "E403");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn facade_layers_optimizers_clipping_schedulers_and_parity_e2e_work() {
    let cpu = ComputeDevice::cpu();
    let store = ParamStore::new(cpu.clone(), DType::F32);
    let mut rng = DeterministicRng::from_seed(RngSeed::new(77));

    let emb = Embedding::new(&store.scope("emb"), 6, 4, Some(0), &mut rng).expect("emb");
    let fc1 = Linear::new(&store.scope("fc1"), 4, 4, true, &mut rng).expect("fc1");
    let ln = LayerNorm::new(&store.scope("ln"), 4, 1e-5, true).expect("ln");
    let fc2 = Linear::new(&store.scope("fc2"), 4, 3, true, &mut rng).expect("fc2");
    let drop = Dropout::new(0.1).expect("drop");
    let locked = LockedDropout::new(0.1).expect("locked");
    let word_drop = WordDropout::new(0.1).expect("wdrop");

    let tokens = Tensor::from_slice_u32(&[1, 2, 3, 4], [2, 2], &cpu).expect("tok");
    let targets = Tensor::from_slice_u32(&[0, 1, 2, 0], [4], &cpu).expect("tgt");

    let mut acc = GradAccumulator::new();
    for _ in 0..2 {
        let h = emb.forward(&tokens, ExecutionMode::Train).expect("emb");
        let h = word_drop
            .forward(&h, ExecutionMode::Train, Some(&mut rng))
            .expect("wd");
        let h = locked
            .forward(&h, ExecutionMode::Train, Some(&mut rng))
            .expect("ld");
        let h = fc1.forward(&h, ExecutionMode::Train).expect("fc1");
        let h = ln.forward(&h, ExecutionMode::Train).expect("ln");
        let h = Activation::Silu.forward(&h).expect("silu");
        let h = drop
            .forward(&h, ExecutionMode::Train, Some(&mut rng))
            .expect("d");
        let logits = fc2
            .forward(&h, ExecutionMode::Train)
            .expect("fc2")
            .reshape([4, 3])
            .expect("rs");
        let loss = logits.cross_entropy(&targets).expect("ce");
        let grads = loss.backward().expect("bwd");
        acc.accumulate(&grads).expect("acc");
    }

    let mut grads = acc.finish(true).expect("finish");
    let pre_norm = clip_gradients(&mut grads, GradClip::max_norm(1.0)).expect("clip");
    assert!(pre_norm.is_finite());

    // Exercise all 6 optimizers + Stanza aliases via build_optimizer and reject unsupported name
    for name in [
        "sgd", "adam", "adamw", "adagrad", "adadelta", "rmsprop", "amsgrad", "amsgradw",
    ] {
        let _opt = build_optimizer(&OptimizerConfig::new(name, 1e-3)).expect(name);
    }
    assert_eq!(
        build_optimizer(&OptimizerConfig::new("madgrad", 1e-3))
            .err()
            .expect("unsupported")
            .code(),
        "E405"
    );

    let mut opt = AdamW::new(1e-2).expect("adamw");
    let stats = opt.step(&store, &grads).expect("step");
    assert!(stats.updated_params >= 6);

    // Schedulers
    let mut c_lr = ConstantLr::new(1e-2).expect("c");
    assert!((c_lr.step(None).expect("s") - 1e-2).abs() < 1e-12);
    let mut s_lr = StepLr::new(1e-2, 1, 0.5).expect("st");
    assert!((s_lr.step(None).expect("s") - 5e-3).abs() < 1e-12);
    let mut w_lr = LinearWarmupCosineLr::new(1e-2, 1e-4, 2, 10).expect("w");
    assert!(w_lr.step(None).expect("s") > 0.0);
    let mut p_lr =
        ReduceOnPlateauLr::new(1e-2, PlateauMode::Min, 0.5, 1, 0, 1e-4, 1e-5).expect("p");
    assert_eq!(p_lr.step(None).expect_err("metric required").code(), "E405");
    assert!(p_lr.step(Some(1.0)).is_ok());

    // Parity harness pass & fail diagnostics
    let eval_out = fc2
        .forward(
            &ln.forward(
                &fc1.forward(
                    &emb.forward(&tokens, ExecutionMode::Eval).expect("e"),
                    ExecutionMode::Eval,
                )
                .expect("f1"),
                ExecutionMode::Eval,
            )
            .expect("ln"),
            ExecutionMode::Eval,
        )
        .expect("f2");
    let diff =
        compare_tensor("eval_out", &eval_out, &eval_out, Tolerance::forward_f32()).expect("cmp");
    assert!(diff.passed);

    let case = GoldenCase::new("facade_smoke", Tolerance::forward_f32())
        .with_expected_output("logits", eval_out.clone());
    let mut outs = BTreeMap::new();
    outs.insert("logits".to_string(), eval_out);
    let report = verify_golden_case(&case, &outs, &BTreeMap::new()).expect("verify");
    assert!(report.all_passed());
    report.ensure_passed().expect("pass");
}
