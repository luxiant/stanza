//! End-to-end integration tests verifying the complete layer-5 `stanza` facade surface
//! (`nn` 16-module engine + 13 root re-exports) across legacy `.pt` loading/conversion,
//! RNNs, structural scorers/decoders, shared representations, `FoundationCache`,
//! `TransformerEmbedder`, PEFT(`LoRA`), and `Send + Sync` thread-safety contracts.

// DD:DQ-132 — Verifies complete layer-5 facade opening through top-level stanza paths only.

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use stanza_resf::nn::{
    Activation, AttentionKind, BeamSearchConfig, BiLstm, CacheKey, CharLmConfig, CharLmDirection,
    CharModelConfig, CharacterModel, CrfConfig, DeepBiaffineConfig, DeepBiaffineScorer,
    DeterministicRng, ExecutionMode, HighwayLstm, HighwayLstmConfig, LayerMix, LayerMixMode,
    Linear, LinearChainCrf, LoraBiasMode, LoraConfig, LoraLinear, LstmConfig, PackedSequence,
    PretrainTextOptions, Seq2SeqConfig, Seq2SeqDecoder, Seq2SeqEncoder, SlidingWindowConfig,
    SubwordBatch, SubwordPoolingStrategy, SubwordTokenizer, TextCnn, TextCnnConfig,
    TransformerConfig, TransformerEmbedder, TransformerEncoder, VocabSubwordTokenizer,
    chuliu_edmonds_one_root, chuliu_edmonds_one_root_tensor, convert_pytorch_to_safetensors,
    decode_beam, decode_greedy, detect_checkpoint_format, forward_train, load_checkpoint,
    pack_padded_sequence, pad_packed_sequence,
};
use stanza_resf::{
    CharLm, CharVocab, CheckpointFormat, CheckpointLoadOptions, ComputeDevice, ContextualEmbedder,
    DType, FoundationCache, LoraAdapter, ParamStore, Pretrain, Tensor,
};

static FACADE_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_dir(prefix: &str) -> PathBuf {
    let id = FACADE_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "stanza_nn_blocks_facade_{prefix}_{}_{}",
        std::process::id(),
        id
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
    buf.push(b'X');
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
    buf.push(b'c');
    buf.extend_from_slice(module.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(name.as_bytes());
    buf.push(b'\n');
}

fn write_legacy_pt(path: &std::path::Path, values: &[f32], shape: &[usize]) {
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
    // #3 root dict {"model": {"proj.weight": tensor}}
    stream.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
    push_binunicode(&mut stream, "model");
    stream.extend_from_slice(b"}(");
    push_binunicode(&mut stream, "proj.weight");
    push_global(&mut stream, "torch._utils", "_rebuild_tensor_v2");
    stream.push(b'(');
    stream.push(b'(');
    push_binunicode(&mut stream, "storage");
    push_global(&mut stream, "torch", "FloatStorage");
    push_binunicode(&mut stream, "0");
    push_binunicode(&mut stream, "cpu");
    stream.push(b'J');
    stream.extend_from_slice(&(values.len() as i32).to_le_bytes());
    stream.push(b't');
    stream.push(b'Q');
    stream.extend_from_slice(&[b'K', 0]);
    stream.push(b'(');
    for &d in shape {
        stream.push(b'J');
        stream.extend_from_slice(&(d as i32).to_le_bytes());
    }
    stream.push(b't');
    stream.push(b'(');
    stream.push(b'J');
    stream.extend_from_slice(&(shape[1] as i32).to_le_bytes());
    stream.push(b'J');
    stream.extend_from_slice(&1i32.to_le_bytes());
    stream.push(b't');
    stream.push(0x89);
    push_global(&mut stream, "collections", "OrderedDict");
    stream.push(b')');
    stream.push(b'R');
    stream.push(b't');
    stream.push(b'R');
    stream.push(b'u');
    stream.push(b'u');
    stream.push(b'.');
    // #4 storage_keys ["0"]
    stream.extend_from_slice(&[0x80, 0x02, b']', b'(']);
    push_binunicode(&mut stream, "0");
    stream.extend_from_slice(b"e.");
    // storage numel + payload
    stream.extend_from_slice(&(values.len() as i64).to_le_bytes());
    for &v in values {
        stream.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, stream).unwrap();
}

fn assert_send_sync<T: Send + Sync>() {}
fn assert_send_sync_static<T: Send + Sync + 'static>() {}

#[test]
fn facade_nn_blocks_and_trait_objects_are_send_and_sync() {
    assert_send_sync_static::<FoundationCache>();
    assert_send_sync::<Pretrain>();
    assert_send_sync::<CharLm>();
    assert_send_sync::<LoraAdapter>();
    assert_send_sync::<Arc<dyn ContextualEmbedder>>();
    assert_send_sync::<Arc<dyn SubwordTokenizer>>();
    assert_send_sync::<PackedSequence>();
    assert_send_sync::<BiLstm>();
    assert_send_sync::<HighwayLstm>();
    assert_send_sync::<CharacterModel>();
    assert_send_sync::<DeepBiaffineScorer>();
    assert_send_sync::<LinearChainCrf>();
    assert_send_sync::<Seq2SeqEncoder>();
    assert_send_sync::<Seq2SeqDecoder>();
    assert_send_sync::<TextCnn>();
    assert_send_sync::<TransformerEncoder>();
    assert_send_sync::<TransformerEmbedder>();
    assert_send_sync::<LoraLinear>();
}

#[test]
fn facade_e2e_legacy_pt_rnn_biaffine_mst_crf_seq2seq_and_textcnn() {
    let dir = temp_dir("core_blocks");
    let dev = ComputeDevice::cpu();
    let mut rng = DeterministicRng::from_u64(5150);

    // 1. Legacy .pt detection, safe loading, and conversion to canonical safetensors.
    let legacy_pt = dir.join("legacy_model.pt");
    let st_out = dir.join("converted.safetensors");
    write_legacy_pt(&legacy_pt, &[1.5, -2.0, 3.0, 4.5], &[2, 2]);
    assert_eq!(
        detect_checkpoint_format(&legacy_pt).unwrap(),
        CheckpointFormat::PyTorchLegacy
    );
    let loaded_legacy = load_checkpoint(&legacy_pt, &CheckpointLoadOptions::new()).unwrap();
    assert_eq!(loaded_legacy.format, CheckpointFormat::PyTorchLegacy);
    let converted =
        convert_pytorch_to_safetensors(&legacy_pt, &st_out, &CheckpointLoadOptions::new()).unwrap();
    assert_eq!(converted.format, CheckpointFormat::SafetensorsFile);
    let reloaded = load_checkpoint(&st_out, &CheckpointLoadOptions::new()).unwrap();
    assert_eq!(
        reloaded
            .get_tensor("proj.weight")
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![1.5, -2.0, 3.0, 4.5]
    );

    // 2. PackedSequence + BiLstm + HighwayLstm + CharacterModel.
    let store = ParamStore::new(dev.clone(), DType::F32);
    let x = Tensor::from_slice_f32(
        &rng.fill_normal_f32(2 * 4 * 5, 0.0, 0.5).unwrap(),
        [2, 4, 5],
        &dev,
    )
    .unwrap();
    let packed = pack_padded_sequence(&x, &[4, 2], true, false).unwrap();
    let bilstm = BiLstm::new(
        &store.scope("bilstm"),
        LstmConfig::new(5, 4).with_bidirectional(true),
        &mut rng,
    )
    .unwrap();
    let (bilstm_packed, _) = bilstm
        .forward_packed(&packed, None, ExecutionMode::Train, None)
        .unwrap();
    let (bilstm_padded, lens) = pad_packed_sequence(&bilstm_packed, true, 0.0, Some(4)).unwrap();
    assert_eq!(lens, vec![4, 2]);
    assert_eq!(bilstm_padded.dims(), vec![2, 4, 8]);

    let hlstm = HighwayLstm::new(
        &store.scope("hlstm"),
        HighwayLstmConfig::new(8, 4)
            .with_num_layers(2)
            .with_highway_activation(Some(Activation::Tanh)),
        &mut rng,
    )
    .unwrap();
    let (hlstm_out, _) = hlstm
        .forward_padded_with_lengths(&bilstm_padded, &lens, None, ExecutionMode::Eval, None)
        .unwrap();
    assert_eq!(hlstm_out.dims(), vec![2, 4, 8]);

    let char_model = CharacterModel::new(
        &store.scope("char"),
        CharModelConfig::new(16, 4, 4).with_bidirectional(true),
        &mut rng,
    )
    .unwrap();
    let char_ids = Tensor::from_slice_u32(&[1, 2, 3, 4, 5, 0], [2, 3], &dev).unwrap();
    assert_eq!(
        char_model
            .forward_words(&char_ids, &[3, 2], ExecutionMode::Eval, None)
            .unwrap()
            .dims(),
        vec![2, 8]
    );

    // 3. DeepBiaffineScorer + Chu-Liu/Edmonds single-root dependency decoding.
    let biaffine = DeepBiaffineScorer::new(
        &store.scope("arc"),
        DeepBiaffineConfig::new(8, 8, 6, 1).with_pairwise(true),
        &mut rng,
    )
    .unwrap();
    let arc_scores = biaffine
        .forward(&hlstm_out, &hlstm_out, ExecutionMode::Eval, None)
        .unwrap();
    assert_eq!(arc_scores.dims(), vec![2, 4, 4, 1]);
    let sent0_matrix = arc_scores
        .narrow(0, 0, 1)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .squeeze(2)
        .unwrap();
    let tree = chuliu_edmonds_one_root_tensor(&sent0_matrix).unwrap();
    assert_eq!(tree.len(), 4);
    assert_eq!(tree[0], 0);
    assert_eq!(tree[1..].iter().filter(|&&h| h == 0).count(), 1);
    let explicit_tree = chuliu_edmonds_one_root(&[
        vec![0.0, -5.0, -5.0],
        vec![-1.0, 0.0, -0.2],
        vec![-1.5, -0.3, 0.0],
    ])
    .unwrap();
    assert_eq!(explicit_tree[1..].iter().filter(|&&h| h == 0).count(), 1);

    // 4. LinearChainCrf loss + Viterbi decoding.
    let crf = LinearChainCrf::new(&store.scope("crf"), CrfConfig::new(4)).unwrap();
    let emissions = Tensor::from_slice_f32(
        &rng.fill_normal_f32(2 * 3 * 4, 0.0, 0.5).unwrap(),
        [2, 3, 4],
        &dev,
    )
    .unwrap();
    let gold_tags = Tensor::from_slice_u32(&[0, 1, 2, 3, 1, 0], [2, 3], &dev).unwrap();
    let crf_loss = crf
        .forward_loss_with_lengths(&emissions, &[3, 2], &gold_tags, ExecutionMode::Train)
        .unwrap();
    assert!(
        crf_loss
            .backward()
            .unwrap()
            .get_by_id(crf.transitions().tensor_id())
            .is_some()
    );
    let paths = crf.viterbi_decode(&emissions, &[3, 2]).unwrap();
    assert_eq!(paths[0].tags.len(), 3);
    assert_eq!(paths[1].tags.len(), 2);

    // 5. Seq2Seq teacher forcing & deterministic beam search.
    let s2s_cfg = Seq2SeqConfig::new(10, 4, 6).with_attn_kind(AttentionKind::SoftDot);
    let s2s_enc = Seq2SeqEncoder::new(&store.scope("s2s"), s2s_cfg.clone(), &mut rng).unwrap();
    let s2s_dec = Seq2SeqDecoder::new(&store.scope("s2s"), s2s_cfg, &mut rng).unwrap();
    let src = Tensor::from_slice_u32(&[4, 5, 6, 0, 7, 8, 0, 0], [2, 4], &dev).unwrap();
    let tgt_in = Tensor::from_slice_u32(&[2, 4, 5, 2, 7, 3], [2, 3], &dev).unwrap();
    let lp = forward_train(
        &s2s_enc,
        &s2s_dec,
        &src,
        &[3, 2],
        &tgt_in,
        None,
        ExecutionMode::Train,
        None,
    )
    .unwrap();
    assert_eq!(lp.dims(), vec![2, 3, 10]);
    let greedy = decode_greedy(&s2s_enc, &s2s_dec, &src, &[3, 2], None, 4, 2, 3).unwrap();
    let beam1 = decode_beam(
        &s2s_enc,
        &s2s_dec,
        &src,
        &[3, 2],
        None,
        &BeamSearchConfig::new(1, 4),
    )
    .unwrap();
    assert_eq!(greedy[0].tokens, beam1[0][0].tokens);

    // 6. TextCnn multi-kernel forward & backward.
    let text_cnn = TextCnn::new(
        &store.scope("cnn"),
        TextCnnConfig::new(5, 3, vec![2, 3]),
        &mut rng,
    )
    .unwrap();
    let cnn_out = text_cnn.forward(&x, ExecutionMode::Train, None).unwrap();
    assert_eq!(cnn_out.dims(), vec![2, 6]);
    assert!(!cnn_out.sum_all().unwrap().backward().unwrap().is_empty());

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn facade_e2e_pretrain_charlm_foundation_cache_transformer_and_lora() {
    let dir = temp_dir("shared_and_transformer");
    let dev = ComputeDevice::cpu();
    let mut rng = DeterministicRng::from_u64(8080);

    // 1. Pretrain plain-text + safetensors save + FoundationCache multithreaded singleflight sharing.
    let pretrain_text =
        "3 4\n<unk> 0.1 0.2 0.3 0.4\nhello 1.0 0.0 0.0 0.0\nnew york 0.0 1.0 0.0 0.0\n";
    let pt = Pretrain::from_text_reader(
        Cursor::new(pretrain_text),
        &PretrainTextOptions::new().with_lang("en"),
        &dev,
    )
    .unwrap();
    let pt_path = dir.join("pretrain.safetensors");
    pt.save_safetensors(&pt_path).unwrap();

    // 2. CharLm forward + backward saved and shared via FoundationCache.
    let char_vocab = CharVocab::build_from_texts(["hello new york\n "], "en", 1, false);
    let clm_store = ParamStore::new(dev.clone(), DType::F32);
    let clm = CharLm::new(
        &clm_store.scope("clm"),
        CharLmConfig::new(char_vocab.len(), 4, 6).with_direction(CharLmDirection::Forward),
        char_vocab,
        &mut rng,
    )
    .unwrap();
    let clm_path = dir.join("charlm.safetensors");
    clm.save_safetensors_with_store(&clm_path, &clm_store, "clm")
        .unwrap();

    let cache = FoundationCache::new();
    let loads = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(4));
    let key = CacheKey::from_path(&pt_path, &dev);
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let c = cache.clone();
            let k = key.clone();
            let p = pt_path.clone();
            let cnt = Arc::clone(&loads);
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || {
                b.wait();
                c.get_or_load_pretrain(k, || {
                    cnt.fetch_add(1, Ordering::SeqCst);
                    Pretrain::load(&p, &CheckpointLoadOptions::new())
                })
                .unwrap()
            })
        })
        .collect();
    let shared_pts: Vec<Arc<Pretrain>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(Arc::ptr_eq(&shared_pts[0], &shared_pts[1]));

    let cached_clm = cache
        .load_charlm(&clm_path, &CheckpointLoadOptions::new())
        .unwrap();
    let clm_reps = cached_clm
        .hidden_representations(
            &[vec!["hello".to_string(), "york".to_string()]],
            ExecutionMode::Eval,
        )
        .unwrap();
    assert_eq!(clm_reps[0].dims(), vec![2, 6]);

    // 3. TransformerEmbedder + LoRA attach/merge/unmerge + LoraAdapter round-trip + cache embedder slot.
    let t_store = ParamStore::new(dev.clone(), DType::F32);
    let scope = t_store.scope("bert");
    let t_cfg = TransformerConfig::new(16, 8, 2, 2, 16, 32)
        .with_hidden_dropout_prob(0.0)
        .with_attention_probs_dropout_prob(0.0);
    let mut encoder = TransformerEncoder::new(&scope, t_cfg, &mut rng).unwrap();

    let default_lora = LoraConfig::default();
    assert_eq!(default_lora.rank, 64);
    assert_eq!(default_lora.alpha, 128.0);
    assert_eq!(default_lora.bias, LoraBiasMode::None);

    let lora_cfg = LoraConfig::new(2, 4.0).with_dropout(0.0);
    let attached = encoder.attach_lora(&scope, &lora_cfg, &mut rng).unwrap();
    assert!(attached > 0);
    // Set non-zero lora_B so merge/unmerge changes base weight measurably.
    t_store
        .get("bert.encoder.layer.0.attention.self.query.lora_B.weight")
        .unwrap()
        .unwrap()
        .set(&Tensor::ones([8, 2], DType::F32, &dev).unwrap())
        .unwrap();

    let batch = SubwordBatch::new(
        Tensor::from_slice_u32(&[1, 4, 5, 2], [1, 4], &dev).unwrap(),
        Tensor::from_slice_u8(&[1, 1, 1, 1], [1, 4], &dev).unwrap(),
        None,
    )
    .unwrap();
    let unmerged = encoder
        .forward(&batch, ExecutionMode::Eval, None)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    encoder.merge_lora().unwrap();
    let merged = encoder
        .forward(&batch, ExecutionMode::Eval, None)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    for (a, b) in unmerged.iter().zip(merged.iter()) {
        assert!((a - b).abs() < 1e-4);
    }
    encoder.unmerge_lora().unwrap();

    // Standalone LoraLinear + LoraAdapter safetensors round-trip.
    let fc_store = ParamStore::new(dev.clone(), DType::F32);
    let fc = Linear::new(&fc_store.scope("fc"), 4, 4, true, &mut rng).unwrap();
    let _lora_fc = LoraLinear::from_linear(fc, &fc_store.scope("fc"), &lora_cfg, &mut rng).unwrap();
    let adapter = LoraAdapter::from_param_store(lora_cfg.clone(), &t_store, "bert").unwrap();
    let adapter_path = dir.join("bert_lora.safetensors");
    adapter.save_safetensors(&adapter_path).unwrap();
    let reloaded_adapter = LoraAdapter::load(&adapter_path, &CheckpointLoadOptions::new()).unwrap();
    assert_eq!(reloaded_adapter.len(), adapter.len());

    let tokenizer = Arc::new(
        VocabSubwordTokenizer::from_tokens(
            ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "hello", "world"],
            0,
            3,
        )
        .unwrap(),
    );
    let mix = LayerMix::new(&t_store.scope("mix"), LayerMixMode::WeightedLastK(2)).unwrap();
    let embedder = Arc::new(
        TransformerEmbedder::new("mini-bert", encoder, tokenizer, mix)
            .with_pooling(SubwordPoolingStrategy::Last)
            .with_sliding_window(Some(SlidingWindowConfig::new(8, 2)))
            .unwrap(),
    ) as Arc<dyn ContextualEmbedder>;

    let emb_key = CacheKey::from_identifier("mini-bert", &dev);
    let cached_emb = cache
        .get_or_load_embedder(emb_key, || Ok(Arc::clone(&embedder)))
        .unwrap();
    let sent_embs = cached_emb
        .embed_sentences(
            &[vec!["hello".to_string(), "world".to_string()]],
            ExecutionMode::Eval,
        )
        .unwrap();
    assert_eq!(sent_embs[0].dims(), vec![2, 8]);
    assert_eq!(cache.stats().unwrap().total_entries, 3);

    std::fs::remove_dir_all(&dir).unwrap();
}
