//! Layer-4 [`Processor`] and [`ProcessorFactory`] for neural POS/XPOS/FEATS tagging (`PosProcessor`).

// DD:DQ-142 — Implements PosProcessor sharing Pretrain and CharLm via FoundationCache and updating Sentence::words_mut without touching empty_words.
// DD:DQ-78 — Satisfies object-safe Send + Sync Processor and ProcessorFactory contracts.

use std::sync::Arc;

use stanza_resf_doc::Document;
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::CheckpointLoadOptions;
use stanza_resf_pipeline::{
    Processor, ProcessorConfig, ProcessorContext, ProcessorFactory, Requirement,
};

use crate::bridge::{
    backward_charlm_path, forward_charlm_path, foundation_cache_from_context, pretrain_path,
    primary_model_path, resolve_compute_device, resolve_contextual_embedder_for_processor,
};
use crate::common::{chunk_by_max_tokens, load_model_bundle, sort_by_length_desc, unsort_vec};
use crate::pos::model::{PosModel, PosPrediction};

/// Neural POS/XPOS/UFEATS tagging processor (`name = "pos"`).
#[derive(Debug)]
pub struct PosProcessor {
    model: Arc<PosModel>,
    batch_size: usize,
    max_batch_tokens: usize,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl PosProcessor {
    /// Constructs a [`PosProcessor`] around an already-loaded [`PosModel`].
    pub fn new(model: Arc<PosModel>) -> Self {
        let batch_size = model.config().batch_size.max(1);
        let max_batch_tokens = model.config().max_batch_tokens;
        Self {
            model,
            batch_size,
            max_batch_tokens,
            requires: vec![Requirement::from(ProcessorName::Tokenize)],
            provides: vec![Requirement::from(ProcessorName::Pos)],
        }
    }

    /// Overrides the sentence batch size and optional token budget.
    pub const fn with_batching(mut self, batch_size: usize, max_batch_tokens: usize) -> Self {
        self.batch_size = if batch_size == 0 { 1 } else { batch_size };
        self.max_batch_tokens = max_batch_tokens;
        self
    }

    /// Returns a shared reference to the underlying [`PosModel`].
    pub const fn model(&self) -> &Arc<PosModel> {
        &self.model
    }

    fn annotate_documents(&self, docs: &mut [Document]) -> Result<()> {
        let mut flat_sentences: Vec<Vec<String>> = Vec::new();
        let mut locations: Vec<(usize, usize)> = Vec::new();

        for (doc_idx, doc) in docs.iter().enumerate() {
            for (sent_idx, sent) in doc.sentences().iter().enumerate() {
                let words: Vec<String> = sent.words().map(|w| w.text().to_string()).collect();
                if words.is_empty() {
                    continue;
                }
                flat_sentences.push(words);
                locations.push((doc_idx, sent_idx));
            }
        }

        if flat_sentences.is_empty() {
            return Ok(());
        }

        let (sorted_sents, orig_indices) = sort_by_length_desc(flat_sentences, |sent| sent.len());
        let sorted_lens: Vec<usize> = sorted_sents.iter().map(Vec::len).collect();
        let batches = chunk_by_max_tokens(&sorted_lens, self.batch_size, self.max_batch_tokens)?;

        let mut sorted_preds: Vec<Vec<PosPrediction>> = Vec::with_capacity(sorted_sents.len());
        for batch in batches {
            let batch_sents: Vec<Vec<String>> =
                batch.iter().map(|&idx| sorted_sents[idx].clone()).collect();
            let batch_preds = self.model.predict_sentences(&batch_sents)?;
            sorted_preds.extend(batch_preds);
        }

        let preds = unsort_vec(sorted_preds, &orig_indices)?;
        for ((doc_idx, sent_idx), sent_preds) in locations.into_iter().zip(preds) {
            let sent = &mut docs[doc_idx].sentences_mut()[sent_idx];
            let word_count = sent.words().count();
            if word_count != sent_preds.len() {
                return Err(StanzaError::processor(
                    self.name(),
                    format!(
                        "POS prediction count ({}) does not match sentence word count ({word_count})",
                        sent_preds.len(),
                    ),
                ));
            }
            for (word, pred) in sent.words_mut().zip(sent_preds) {
                word.set_upos(normalize_optional_tag(pred.upos));
                word.set_xpos(normalize_optional_tag(pred.xpos));
                word.set_feats(normalize_optional_tag(pred.feats));
            }
        }

        Ok(())
    }
}

fn normalize_optional_tag(raw: String) -> Option<String> {
    if raw.is_empty()
        || raw == "_"
        || raw == "<PAD>"
        || raw == "<UNK>"
        || raw == "<EMPTY>"
        || raw == "<ROOT>"
    {
        None
    } else {
        Some(raw)
    }
}

impl Processor for PosProcessor {
    fn name(&self) -> &str {
        ProcessorName::Pos.as_str()
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        self.annotate_documents(std::slice::from_mut(doc))
    }

    fn bulk_process(&self, docs: &mut [Document]) -> Result<()> {
        self.annotate_documents(docs)
    }
}

/// Factory constructing [`PosProcessor`] instances from layer-4 [`ProcessorConfig`] and [`ProcessorContext`].
#[derive(Debug, Default, Clone, Copy)]
pub struct PosProcessorFactory;

impl ProcessorFactory for PosProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Pos.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Tokenize)])
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Pos)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        context: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let device = resolve_compute_device(context.device())?;
        let model_path = primary_model_path(config)?;
        let cache = foundation_cache_from_context(context)?;
        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());

        let pretrain = match pretrain_path(config)? {
            Some(path) => Some(cache.load_pretrain(&path, &load_opts)?),
            None => None,
        };
        let forward_charlm = match forward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };
        let backward_charlm = match backward_charlm_path(config)? {
            Some(path) => Some(cache.load_charlm(&path, &load_opts)?),
            None => None,
        };
        let ckpt = load_model_bundle(&model_path, &device, &load_opts)?;
        let bert_embedder =
            resolve_contextual_embedder_for_processor(config, &cache, &model_path, &ckpt, &device)?;

        let model = PosModel::load(
            &model_path,
            device,
            &load_opts,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
        )?;
        let mut proc = PosProcessor::new(Arc::new(model));
        if let Some(bs) = config.get_usize("batch_size")? {
            let max_tokens = config
                .get_usize("max_batch_tokens")?
                .unwrap_or(proc.max_batch_tokens);
            proc = proc.with_batching(bs, max_tokens);
        }
        Ok(Box::new(proc))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::vocab::{CharVocab, CompositeVocab, MultiVocab, Vocab, VocabEntry};
    use stanza_resf_doc::{Sentence, Token, TokenId, Word, WordId};
    use stanza_resf_nn::{
        CharLm, CharLmConfig, CharLmDirection, ComputeDevice, DType, DeterministicRng, ParamStore,
        ParityReport, Pretrain, Tensor, Tolerance, compare_tensor,
    };

    use crate::pos::model::{
        PosConfig, PosGoldTags, PosModel, TagColumnLink, remap_legacy_state_dict,
    };

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_pos_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_vocab(composite_xpos: bool) -> MultiVocab {
        let mut mv = MultiVocab::new();
        mv.insert(
            "word",
            VocabEntry::Base(Vocab::from_units(["the", "cat", "sat", "."], "en", true)),
        );
        mv.insert(
            "upos",
            VocabEntry::Base(Vocab::from_units(
                ["DET", "NOUN", "VERB", "PUNCT"],
                "en",
                false,
            )),
        );
        if composite_xpos {
            let xpos = CompositeVocab::build_positional(["NN|S", "VB|P", "DT|S"], "en", "|");
            mv.insert("xpos", VocabEntry::Composite(xpos));
        } else {
            mv.insert(
                "xpos",
                VocabEntry::Base(Vocab::from_units(["DT", "NN", "VBD", "."], "en", false)),
            );
        }
        let feats = CompositeVocab::build_keyed(
            ["Number=Sing", "Number=Plur", "Tense=Past|VerbForm=Fin", "_"],
            "en",
            "|",
        )
        .unwrap();
        mv.insert("feats", VocabEntry::Composite(feats));
        mv.insert(
            "char",
            VocabEntry::Char(CharVocab::build_from_texts(
                ["the", "cat", "sat", "."],
                "en",
                0,
                false,
            )),
        );
        mv
    }

    fn small_pos_config() -> PosConfig {
        let mut cfg = PosConfig::new("en", 8);
        cfg.word_emb_dim = 6;
        cfg.transformed_dim = 6;
        cfg.char = true;
        cfg.char_emb_dim = 4;
        cfg.char_hidden_dim = 6;
        cfg.char_num_layers = 1;
        cfg.num_layers = 1;
        cfg.deep_biaff_hidden_dim = 8;
        cfg.composite_deep_biaff_hidden_dim = 6;
        cfg.tag_emb_dim = 5;
        cfg.dropout = 0.0;
        cfg.rec_dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg
    }

    fn small_pretrain(device: &ComputeDevice) -> Arc<Pretrain> {
        let vocab = Vocab::from_units(["the", "cat", "sat", "."], "en", true);
        let n = vocab.len();
        let data: Vec<f32> = (0..n * 4).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
        let emb = Tensor::from_slice_f32(&data, [n, 4], device).unwrap();
        Arc::new(Pretrain::from_parts(vocab, emb).unwrap())
    }

    fn small_charlm(
        dir: CharLmDirection,
        device: &ComputeDevice,
        seed: u64,
    ) -> (Arc<CharLm>, ParamStore) {
        let cv = CharVocab::build_from_texts(["the", "cat", "sat", ".", "\n", " "], "en", 0, false);
        let cfg = CharLmConfig::new(cv.len(), 4, 6)
            .with_direction(dir)
            .with_num_layers(1);
        let store = ParamStore::new(device.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(seed);
        let clm = CharLm::new(&store.scope(""), cfg, cv, &mut rng).unwrap();
        (Arc::new(clm), store)
    }

    #[test]
    fn pos_types_are_send_and_sync() {
        assert_send_sync::<PosConfig>();
        assert_send_sync::<TagColumnLink>();
        assert_send_sync::<PosModel>();
        assert_send_sync::<PosProcessor>();
        assert_send_sync::<PosProcessorFactory>();
    }

    #[test]
    fn remap_legacy_state_dict_maps_v1_keys_losslessly() {
        let dev = ComputeDevice::cpu();
        let t = Tensor::ones([2, 2], DType::F32, &dev).unwrap();
        let mut legacy = BTreeMap::new();
        legacy.insert("xpos_hid.weight".to_string(), t.clone());
        legacy.insert("xpos_clf.W_bilin.weight".to_string(), t.clone());
        legacy.insert("ufeats_hid.bias".to_string(), t.clone());
        legacy.insert("ufeats_clf.0.W_bilin.weight".to_string(), t.clone());
        legacy.insert("upos_hid.weight".to_string(), t);

        let mapped = remap_legacy_state_dict(&legacy).unwrap();
        assert!(mapped.contains_key("tag_hid.xpos.weight"));
        assert!(mapped.contains_key("tag_clf.xpos.W_bilin.weight"));
        assert!(mapped.contains_key("tag_hid.feats.bias"));
        assert!(mapped.contains_key("tag_clf.feats.0.W_bilin.weight"));
        assert!(mapped.contains_key("upos_hid.weight"));
        assert_eq!(mapped.len(), 5);
    }

    #[test]
    fn pos_model_variants_forward_backward_and_bundle_parity() {
        let dev = ComputeDevice::cpu();
        for (composite_xpos, share_hid, link) in [
            (false, false, TagColumnLink::TagEmb),
            (true, false, TagColumnLink::Hidden),
            (false, true, TagColumnLink::TagEmb),
        ] {
            let mut cfg = small_pos_config();
            cfg.share_hid = share_hid;
            cfg.tag_column_link = link;
            let vocab = sample_vocab(composite_xpos);
            let pt = small_pretrain(&dev);
            let mut rng = DeterministicRng::from_u64(42);
            let model = PosModel::new(
                cfg,
                vocab,
                Vec::new(),
                Some(Arc::clone(&pt)),
                None,
                None,
                None,
                dev.clone(),
                &mut rng,
            )
            .unwrap();

            let sents = vec![
                vec!["the".to_string(), "cat".to_string(), "sat".to_string()],
                vec!["cat".to_string(), ".".to_string()],
            ];
            let logits = model.forward(&sents).unwrap();
            let upos_len = match model.vocab().get("upos").unwrap() {
                VocabEntry::Base(v) => v.len(),
                _ => panic!("expected base upos vocab"),
            };
            assert_eq!(logits.upos.dims(), &[2, 3, upos_len]);

            // Training loss + backward finite gradients
            let gold = vec![
                PosGoldTags {
                    upos: Some(vec!["DET".into(), "NOUN".into(), "VERB".into()]),
                    xpos: Some(if composite_xpos {
                        vec!["DT|S".into(), "NN|S".into(), "VB|P".into()]
                    } else {
                        vec!["DT".into(), "NN".into(), "VBD".into()]
                    }),
                    feats: Some(vec![
                        "_".into(),
                        "Number=Sing".into(),
                        "Tense=Past|VerbForm=Fin".into(),
                    ]),
                },
                PosGoldTags {
                    upos: Some(vec!["NOUN".into(), "PUNCT".into()]),
                    xpos: Some(if composite_xpos {
                        vec!["NN|S".into(), "_".into()]
                    } else {
                        vec!["NN".into(), ".".into()]
                    }),
                    feats: Some(vec!["Number=Sing".into(), "_".into()]),
                },
            ];
            let mut train_rng = DeterministicRng::from_u64(7);
            let loss = model.forward_loss(&sents, &gold, &mut train_rng).unwrap();
            assert!(loss.to_scalar_f32().unwrap().is_finite());
            let grads = loss.backward().unwrap();
            let mut nonzero_grads = 0usize;
            for p in model.param_store().trainable_params().unwrap().values() {
                if let Some(g) = grads.get_by_id(p.tensor_id()) {
                    assert!(g.is_all_finite().unwrap());
                    if g.abs().unwrap().sum_all().unwrap().to_scalar_f32().unwrap() > 0.0 {
                        nonzero_grads += 1;
                    }
                }
            }
            assert!(nonzero_grads > 0);

            // Bundle save/load round-trip + ParityReport
            let dir = temp_dir("bundle");
            model.save_bundle(&dir).unwrap();
            let loaded = PosModel::load(
                &dir,
                dev.clone(),
                &CheckpointLoadOptions::new(),
                Some(Arc::clone(&pt)),
                None,
                None,
                None,
            )
            .unwrap();
            let logits2 = loaded.forward(&sents).unwrap();
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    "upos",
                    &logits.upos,
                    &logits2.upos,
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            assert!(report.all_passed());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn pos_processor_preserves_empty_words_and_shares_foundation_cache() {
        let dev = ComputeDevice::cpu();
        let mut cfg = small_pos_config();
        cfg.charlm = true;
        cfg.charlm_transform_dim = 4;
        let vocab = sample_vocab(false);
        let pt = small_pretrain(&dev);
        let (fwd_clm, fwd_store) = small_charlm(CharLmDirection::Forward, &dev, 11);
        let (bwd_clm, bwd_store) = small_charlm(CharLmDirection::Backward, &dev, 22);
        let mut rng = DeterministicRng::from_u64(99);
        let model = PosModel::new(
            cfg,
            vocab,
            Vec::new(),
            Some(Arc::clone(&pt)),
            Some(Arc::clone(&fwd_clm)),
            Some(Arc::clone(&bwd_clm)),
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();

        let dir = temp_dir("proc");
        let model_dir = dir.join("pos_bundle");
        let pt_dir = dir.join("pretrain_bundle");
        let fwd_dir = dir.join("fwd_charlm");
        let bwd_dir = dir.join("bwd_charlm");
        model.save_bundle(&model_dir).unwrap();
        pt.save_bundle(&pt_dir).unwrap();
        fwd_clm
            .save_bundle_with_store(&fwd_dir, &fwd_store, "")
            .unwrap();
        bwd_clm
            .save_bundle_with_store(&bwd_dir, &bwd_store, "")
            .unwrap();

        let ctx = ProcessorContext::new("en");
        let pcfg = ProcessorConfig::new("pos")
            .with_model_path(&model_dir)
            .with_dependency("pretrain", &pt_dir)
            .with_dependency("forward_charlm", &fwd_dir)
            .with_dependency("backward_charlm", &bwd_dir);

        let factory = PosProcessorFactory;
        let proc = factory.build(&pcfg, &ctx).unwrap();
        let cache = foundation_cache_from_context(&ctx).unwrap();
        let stats = cache.stats().unwrap();
        assert_eq!(stats.pretrain_entries, 1);
        assert_eq!(stats.charlm_entries, 2);

        // Build document with an empty node (1.1) and verify empty_words stay untouched.
        let mut sent = Sentence::new(vec![
            Token::new(
                TokenId::Single(1),
                "the",
                vec![Word::new(WordId::Single(1), "the")],
            )
            .unwrap(),
            Token::new(
                TokenId::Single(2),
                "cat",
                vec![Word::new(WordId::Single(2), "cat")],
            )
            .unwrap(),
        ]);
        let ew = Word::new(WordId::Empty { major: 1, minor: 1 }, "elided");
        sent.push_empty_word(ew.clone()).unwrap();
        let mut doc = Document::new(vec![sent]);

        proc.process(&mut doc).unwrap();
        assert_eq!(doc.sentences()[0].empty_words(), &[ew]);
        assert_eq!(doc.sentences()[0].words().count(), 2);

        // Verify bulk_process length-sorted mini-batching across multiple documents.
        let mut docs = vec![
            Document::new(vec![Sentence::new(vec![
                Token::new(
                    TokenId::Single(1),
                    "cat",
                    vec![Word::new(WordId::Single(1), "cat")],
                )
                .unwrap(),
            ])]),
            Document::new(vec![Sentence::new(vec![
                Token::new(
                    TokenId::Single(1),
                    "the",
                    vec![Word::new(WordId::Single(1), "the")],
                )
                .unwrap(),
                Token::new(
                    TokenId::Single(2),
                    "cat",
                    vec![Word::new(WordId::Single(2), "cat")],
                )
                .unwrap(),
                Token::new(
                    TokenId::Single(3),
                    "sat",
                    vec![Word::new(WordId::Single(3), "sat")],
                )
                .unwrap(),
            ])]),
        ];
        proc.bulk_process(&mut docs).unwrap();
        assert_eq!(docs[0].sentences()[0].words().count(), 1);
        assert_eq!(docs[1].sentences()[0].words().count(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pos_from_checkpoint_remaps_legacy_keys_end_to_end_with_parity() {
        let dev = ComputeDevice::cpu();
        let cfg = small_pos_config();
        let vocab = sample_vocab(false);
        let pt = small_pretrain(&dev);
        let mut rng = DeterministicRng::from_u64(123);
        let model = PosModel::new(
            cfg,
            vocab,
            Vec::new(),
            Some(Arc::clone(&pt)),
            None,
            None,
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();

        let mut ckpt = model.to_checkpoint().unwrap();
        let mut legacy_tensors = BTreeMap::new();
        for (k, v) in ckpt.tensors {
            let legacy_key = if let Some(rest) = k.strip_prefix("tag_hid.xpos.") {
                format!("xpos_hid.{rest}")
            } else if let Some(rest) = k.strip_prefix("tag_clf.xpos.") {
                format!("xpos_clf.{rest}")
            } else if let Some(rest) = k.strip_prefix("tag_hid.feats.") {
                format!("ufeats_hid.{rest}")
            } else if let Some(rest) = k.strip_prefix("tag_clf.feats.") {
                format!("ufeats_clf.{rest}")
            } else {
                k
            };
            legacy_tensors.insert(legacy_key, v);
        }
        assert!(legacy_tensors.contains_key("xpos_hid.weight"));
        assert!(legacy_tensors.contains_key("ufeats_hid.weight"));
        ckpt.tensors = legacy_tensors;

        let loaded =
            PosModel::from_checkpoint(&ckpt, Some(Arc::clone(&pt)), None, None, None, None, dev)
                .unwrap();
        let sents = vec![vec![
            "the".to_string(),
            "cat".to_string(),
            "sat".to_string(),
        ]];
        let ref_out = model.forward(&sents).unwrap();
        let got_out = loaded.forward(&sents).unwrap();
        let mut report = ParityReport::new();
        report.insert(
            compare_tensor(
                "upos",
                &got_out.upos,
                &ref_out.upos,
                Tolerance::forward_f32(),
            )
            .unwrap(),
        );
        report.insert(
            compare_tensor(
                "xpos",
                &got_out.xpos[0],
                &ref_out.xpos[0],
                Tolerance::forward_f32(),
            )
            .unwrap(),
        );
        assert!(report.all_passed(), "{}", report.format_summary());
    }

    #[test]
    fn pos_packed_lstm_nested_keys_remap_and_collision_e406() {
        // DD:DQ-252 — Offline synthetic regression test for D-2 (POS PackedLSTM nested .lstm. keys).
        let dev = ComputeDevice::cpu();
        let vocab = sample_vocab(false);
        let mut cfg = PosConfig::new("en", 8);
        cfg.word_emb_dim = 6;
        cfg.char = false;
        cfg.deep_biaff_hidden_dim = 6;
        cfg.num_layers = 2;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        let mut rng = DeterministicRng::from_u64(42);
        let model = PosModel::new(
            cfg,
            vocab,
            Vec::new(),
            None,
            None,
            None,
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let orig_ckpt = model.to_checkpoint().unwrap();

        let mut nested_ckpt = stanza_resf_nn::Checkpoint::new(orig_ckpt.format)
            .with_metadata(orig_ckpt.metadata.clone());
        if let Some(v) = orig_ckpt.vocab.clone() {
            nested_ckpt = nested_ckpt.with_vocab(v);
        }
        let mut remapped_count = 0usize;
        for (k, t) in &orig_ckpt.tensors {
            let new_k = if let Some(rest) = k.strip_prefix("taggerlstm.lstm.") {
                if let Some((idx, param)) = rest.split_once('.') {
                    remapped_count += 1;
                    format!("taggerlstm.lstm.{idx}.lstm.{param}")
                } else {
                    k.clone()
                }
            } else {
                k.clone()
            };
            nested_ckpt.insert_tensor(new_k, t.clone());
        }
        assert!(remapped_count >= 16);

        let reloaded = PosModel::from_checkpoint(&nested_ckpt, None, None, None, None, None, dev)
            .expect("nested PackedLSTM keys must load cleanly");
        let words = vec![vec!["the".to_string(), "cat".to_string()]];
        let ref_out = model.forward(&words).unwrap();
        let got_out = reloaded.forward(&words).unwrap();
        assert!(
            compare_tensor(
                "upos",
                &got_out.upos,
                &ref_out.upos,
                Tolerance::forward_f32()
            )
            .unwrap()
            .passed
        );

        // Collision between canonical and nested PackedLSTM keys must fail with E406.
        let mut collide = nested_ckpt.tensors.clone();
        let canon_key = "taggerlstm.lstm.0.weight_ih_l0".to_string();
        collide.insert(canon_key.clone(), orig_ckpt.tensors[&canon_key].clone());
        let err = remap_legacy_state_dict(&collide).unwrap_err();
        assert_eq!(err.code(), "E406");
    }
}
