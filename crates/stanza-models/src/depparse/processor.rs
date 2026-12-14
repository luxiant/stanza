//! Layer-4 [`Processor`] and [`ProcessorFactory`] for deep biaffine dependency parsing (`DepparseProcessor`).

// DD:DQ-143 — Implements DepparseProcessor sharing FoundationCache with PosProcessor, conditional pretagged requires, and Level-2 UD tree guarantees.
// DD:DQ-87 — Evaluates conditional pretagged requirement before model loading.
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
use crate::depparse::model::{DepparseModel, DepparsePrediction, DepparseWordInput};

/// Deep biaffine Universal Dependencies graph parser processor (`name = "depparse"`).
#[derive(Debug)]
pub struct DepparseProcessor {
    model: Arc<DepparseModel>,
    batch_size: usize,
    max_batch_tokens: usize,
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl DepparseProcessor {
    /// Constructs a [`DepparseProcessor`] around an already-loaded [`DepparseModel`].
    pub fn new(model: Arc<DepparseModel>) -> Self {
        let batch_size = model.config().batch_size.max(1);
        let max_batch_tokens = model.config().max_batch_tokens;
        Self {
            model,
            batch_size,
            max_batch_tokens,
            requires: vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
                Requirement::from(ProcessorName::Lemma),
            ],
            provides: vec![Requirement::from(ProcessorName::Depparse)],
        }
    }

    /// Overrides the declared prerequisites (used by [`DepparseProcessorFactory`] for `pretagged`).
    pub fn with_requires(mut self, requires: Vec<Requirement>) -> Self {
        self.requires = requires;
        self
    }

    /// Overrides the sentence batch size and optional token budget.
    pub const fn with_batching(mut self, batch_size: usize, max_batch_tokens: usize) -> Self {
        self.batch_size = if batch_size == 0 { 1 } else { batch_size };
        self.max_batch_tokens = max_batch_tokens;
        self
    }

    /// Returns a shared reference to the underlying [`DepparseModel`].
    pub const fn model(&self) -> &Arc<DepparseModel> {
        &self.model
    }

    fn annotate_documents(&self, docs: &mut [Document]) -> Result<()> {
        let mut flat_sentences: Vec<Vec<DepparseWordInput>> = Vec::new();
        let mut locations: Vec<(usize, usize)> = Vec::new();

        for (doc_idx, doc) in docs.iter().enumerate() {
            for (sent_idx, sent) in doc.sentences().iter().enumerate() {
                let inputs: Vec<DepparseWordInput> = sent
                    .words()
                    .map(|w| {
                        DepparseWordInput::new(w.text(), w.lemma(), w.upos(), w.xpos(), w.feats())
                    })
                    .collect();
                if inputs.is_empty() {
                    continue;
                }
                flat_sentences.push(inputs);
                locations.push((doc_idx, sent_idx));
            }
        }

        if flat_sentences.is_empty() {
            return Ok(());
        }

        let (sorted_sents, orig_indices) = sort_by_length_desc(flat_sentences, |sent| sent.len());
        let sorted_lens: Vec<usize> = sorted_sents.iter().map(Vec::len).collect();
        let batches = chunk_by_max_tokens(&sorted_lens, self.batch_size, self.max_batch_tokens)?;

        let mut sorted_preds: Vec<Vec<DepparsePrediction>> = Vec::with_capacity(sorted_sents.len());
        for batch in batches {
            let batch_sents: Vec<Vec<DepparseWordInput>> =
                batch.iter().map(|&idx| sorted_sents[idx].clone()).collect();
            let batch_preds = self.model.predict_trees(&batch_sents)?;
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
                        "depparse prediction count ({}) does not match sentence word count ({word_count})",
                        sent_preds.len(),
                    ),
                ));
            }
            for (word, pred) in sent.words_mut().zip(sent_preds) {
                let head_u32 = u32::try_from(pred.head).map_err(|_| {
                    StanzaError::processor(
                        self.name(),
                        format!("predicted head index {} exceeds u32::MAX", pred.head),
                    )
                })?;
                word.set_head(Some(head_u32));
                word.set_deprel(Some(pred.deprel));
            }
        }

        Ok(())
    }
}

impl Processor for DepparseProcessor {
    fn name(&self) -> &str {
        ProcessorName::Depparse.as_str()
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

/// Factory constructing [`DepparseProcessor`] instances from layer-4 [`ProcessorConfig`] and [`ProcessorContext`].
///
/// CoreNLP `converter` integration is permanently excluded.
#[derive(Debug, Default, Clone, Copy)]
pub struct DepparseProcessorFactory;

impl ProcessorFactory for DepparseProcessorFactory {
    fn name(&self) -> &str {
        ProcessorName::Depparse.as_str()
    }

    fn variant(&self) -> Option<&str> {
        None
    }

    fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        // DD:DQ-87 — Evaluates pretagged override before model loading.
        if config.get_bool("pretagged")?.unwrap_or(false) {
            Ok(Vec::new())
        } else {
            Ok(vec![
                Requirement::from(ProcessorName::Tokenize),
                Requirement::from(ProcessorName::Pos),
                Requirement::from(ProcessorName::Lemma),
            ])
        }
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Depparse)])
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

        let model = DepparseModel::load(
            &model_path,
            device,
            &load_opts,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
        )?;
        let reqs = self.requires(config)?;
        let mut proc = DepparseProcessor::new(Arc::new(model)).with_requires(reqs);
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
    use std::sync::atomic::{AtomicU64, Ordering};

    use stanza_resf_doc::validate::{ValidationLevel, ValidationOptions, validate_sentence};
    use stanza_resf_doc::vocab::{CharVocab, CompositeVocab, MultiVocab, Vocab, VocabEntry};
    use stanza_resf_doc::{Sentence, Token, TokenId, Word, WordId};
    use stanza_resf_nn::{
        CharLm, CharLmConfig, CharLmDirection, ComputeDevice, DType, DeterministicRng, ParamStore,
        ParityReport, Pretrain, Tensor, Tolerance, compare_tensor,
    };

    use crate::depparse::head_constraints::{
        find_head_constraint_violations, resolve_head_constraint_violations,
    };
    use crate::depparse::model::{
        DepparseConfig, DepparseGoldArc, DepparseModel, DepparseWordInput,
    };
    use crate::pos::{PosConfig, PosModel, PosProcessorFactory};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_models_depparse_{prefix}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_depparse_vocab() -> MultiVocab {
        let mut mv = MultiVocab::new();
        mv.insert(
            "word",
            VocabEntry::Base(Vocab::from_units(
                ["the", "cat", "chased", "mice", "."],
                "en",
                true,
            )),
        );
        mv.insert(
            "lemma",
            VocabEntry::Base(Vocab::from_units(
                ["the", "cat", "chase", "mouse", "."],
                "en",
                true,
            )),
        );
        mv.insert(
            "upos",
            VocabEntry::Base(Vocab::from_units(
                ["DET", "NOUN", "VERB", "PUNCT"],
                "en",
                false,
            )),
        );
        mv.insert(
            "xpos",
            VocabEntry::Base(Vocab::from_units(
                ["DT", "NN", "VBD", "NNS", "."],
                "en",
                false,
            )),
        );
        let feats = CompositeVocab::build_keyed(
            ["Number=Sing", "Number=Plur", "Tense=Past", "_"],
            "en",
            "|",
        )
        .unwrap();
        mv.insert("feats", VocabEntry::Composite(feats));
        mv.insert(
            "deprel",
            VocabEntry::Base(Vocab::from_units(
                ["root", "det", "nsubj", "obj", "iobj", "punct", "obl"],
                "en",
                false,
            )),
        );
        mv.insert(
            "char",
            VocabEntry::Char(CharVocab::build_from_texts(
                ["the", "cat", "chased", "mice", ".", "<ROOT>"],
                "en",
                0,
                false,
            )),
        );
        mv
    }

    fn small_depparse_config() -> DepparseConfig {
        let mut cfg = DepparseConfig::new("en", 8);
        cfg.word_emb_dim = 6;
        cfg.tag_emb_dim = 4;
        cfg.transformed_dim = 6;
        cfg.char = true;
        cfg.char_emb_dim = 4;
        cfg.char_hidden_dim = 6;
        cfg.char_num_layers = 1;
        cfg.num_layers = 1;
        cfg.deep_biaff_hidden_dim = 8;
        cfg.deep_biaff_output_dim = 6;
        cfg.dropout = 0.0;
        cfg.rec_dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg
    }

    fn sample_inputs() -> Vec<Vec<DepparseWordInput>> {
        vec![
            vec![
                DepparseWordInput::new("the", Some("the"), Some("DET"), Some("DT"), None),
                DepparseWordInput::new(
                    "cat",
                    Some("cat"),
                    Some("NOUN"),
                    Some("NN"),
                    Some("Number=Sing"),
                ),
                DepparseWordInput::new(
                    "chased",
                    Some("chase"),
                    Some("VERB"),
                    Some("VBD"),
                    Some("Tense=Past"),
                ),
                DepparseWordInput::new(
                    "mice",
                    Some("mouse"),
                    Some("NOUN"),
                    Some("NNS"),
                    Some("Number=Plur"),
                ),
            ],
            vec![
                DepparseWordInput::new(
                    "cat",
                    Some("cat"),
                    Some("NOUN"),
                    Some("NN"),
                    Some("Number=Sing"),
                ),
                DepparseWordInput::new(".", Some("."), Some("PUNCT"), Some("."), None),
            ],
        ]
    }

    fn small_pretrain(device: &ComputeDevice) -> Arc<Pretrain> {
        let vocab = Vocab::from_units(["the", "cat", "chased", "mice", "."], "en", true);
        let n = vocab.len();
        let data: Vec<f32> = (0..n * 4).map(|i| ((i % 9) as f32) * 0.1 - 0.4).collect();
        let emb = Tensor::from_slice_f32(&data, [n, 4], device).unwrap();
        Arc::new(Pretrain::from_parts(vocab, emb).unwrap())
    }

    fn small_charlm(
        dir: CharLmDirection,
        device: &ComputeDevice,
        seed: u64,
    ) -> (Arc<CharLm>, ParamStore) {
        let cv = CharVocab::build_from_texts(
            ["the", "cat", "chased", "mice", ".", "\n", " "],
            "en",
            0,
            false,
        );
        let cfg = CharLmConfig::new(cv.len(), 4, 6)
            .with_direction(dir)
            .with_num_layers(1);
        let store = ParamStore::new(device.clone(), DType::F32);
        let mut rng = DeterministicRng::from_u64(seed);
        let clm = CharLm::new(&store.scope(""), cfg, cv, &mut rng).unwrap();
        (Arc::new(clm), store)
    }

    #[test]
    fn depparse_types_are_send_and_sync() {
        assert_send_sync::<DepparseConfig>();
        assert_send_sync::<DepparseModel>();
        assert_send_sync::<DepparseProcessor>();
        assert_send_sync::<DepparseProcessorFactory>();
    }

    #[test]
    fn head_constraints_repair_duplicate_obj_violation() {
        // 3 words: 1=gave (root), 2=cat, 3=fish. Both 2 and 3 initially choose obj at head 1,
        // while word 2 has a strong second-best label `iobj` at head 1.
        let vocab = Vocab::from_units(["root", "obj", "iobj", "nsubj"], "en", false);
        // Raw indices: 0=root, 1=obj, 2=iobj, 3=nsubj
        let scores = vec![
            vec![f64::NEG_INFINITY, -10.0, -10.0, -10.0],
            vec![-0.1, f64::NEG_INFINITY, -5.0, -5.0],
            vec![-5.0, -0.1, f64::NEG_INFINITY, -5.0],
            vec![-5.0, -0.1, -5.0, f64::NEG_INFINITY],
        ];
        let mut label_lp = vec![vec![vec![-5.0; 4]; 4]; 4];
        label_lp[1][0][0] = -0.05; // gave -> root
        label_lp[2][1][1] = -0.2; // cat -> obj (slightly above iobj)
        label_lp[2][1][2] = -0.3; // cat -> iobj
        label_lp[3][1][1] = -0.05; // fish -> obj (very strong)
        label_lp[3][1][2] = -3.0; // fish -> iobj (weak)

        let init_tree = vec![0, 0, 1, 1];
        let (tree, raw_ids) =
            resolve_head_constraint_violations(&scores, &label_lp, init_tree, &vocab, 5).unwrap();
        let deprels: Vec<String> = raw_ids
            .iter()
            .map(|&r| vocab.id2unit(r + 4).unwrap().to_string())
            .collect();
        assert!(find_head_constraint_violations(&tree, &deprels).is_empty());
        assert_eq!(tree, vec![0, 0, 1, 1]);
        assert_eq!(deprels[1], "iobj");
        assert_eq!(deprels[2], "obj");
    }

    #[test]
    fn depparse_variants_forward_backward_bundle_parity_and_level2_validation() {
        let dev = ComputeDevice::cpu();
        let pt = small_pretrain(&dev);
        let sents = sample_inputs();
        let gold = vec![
            vec![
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
                DepparseGoldArc {
                    head: 3,
                    deprel: "obj".into(),
                },
            ],
            vec![
                DepparseGoldArc {
                    head: 0,
                    deprel: "root".into(),
                },
                DepparseGoldArc {
                    head: 1,
                    deprel: "punct".into(),
                },
            ],
        ];

        for (compat_dup, use_arc_emb, lin, dist) in [
            (true, false, true, true),
            (false, true, true, false),
            (true, false, false, false),
        ] {
            let mut cfg = small_depparse_config();
            cfg.compat_duplicate_pos_for_ufeats = compat_dup;
            cfg.use_arc_embedding = use_arc_emb;
            cfg.linearization = lin;
            cfg.distance = dist;

            let vocab = sample_depparse_vocab();
            let mut rng = DeterministicRng::from_u64(77);
            let model = DepparseModel::new(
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

            let scores = model.forward(&sents).unwrap();
            assert_eq!(scores.unlabeled_log_probs.dims(), &[2, 5, 5]);

            // Predict trees and verify UD Level 2 validation passes on every sentence.
            let trees = model.predict_trees(&sents).unwrap();
            let val_opts = ValidationOptions::new().with_max_level(ValidationLevel::Level2);
            for (sent_in, tree) in sents.iter().zip(&trees) {
                let mut tokens = Vec::new();
                for (idx, (w_in, pred)) in sent_in.iter().zip(tree).enumerate() {
                    let wid = (idx + 1) as u32;
                    let mut word = Word::new(WordId::Single(wid), &w_in.text);
                    word.set_lemma(Some(w_in.lemma.clone()));
                    word.set_upos(Some(w_in.upos.clone()));
                    word.set_head(Some(pred.head as u32));
                    word.set_deprel(Some(pred.deprel.clone()));
                    tokens.push(Token::new(TokenId::Single(wid), &w_in.text, vec![word]).unwrap());
                }
                let sent = Sentence::new(tokens);
                let report = validate_sentence(&sent, &val_opts);
                assert!(
                    report.is_valid(),
                    "Level-2 UD validation failed: {:?}",
                    report.issues()
                );
            }

            // Training loss + backward finite gradients
            let mut train_rng = DeterministicRng::from_u64(13);
            let loss = model.forward_loss(&sents, &gold, &mut train_rng).unwrap();
            assert!(loss.to_scalar_f32().unwrap().is_finite());
            let grads = loss.backward().unwrap();
            let mut nonzero = 0usize;
            for p in model.param_store().trainable_params().unwrap().values() {
                if let Some(g) = grads.get_by_id(p.tensor_id()) {
                    assert!(g.is_all_finite().unwrap());
                    if g.abs().unwrap().sum_all().unwrap().to_scalar_f32().unwrap() > 0.0 {
                        nonzero += 1;
                    }
                }
            }
            assert!(nonzero > 0);

            // Bundle save/load round-trip + ParityReport
            let dir = temp_dir("bundle");
            model.save_bundle(&dir).unwrap();
            let loaded = DepparseModel::load(
                &dir,
                dev.clone(),
                &CheckpointLoadOptions::new(),
                Some(Arc::clone(&pt)),
                None,
                None,
                None,
            )
            .unwrap();
            let scores2 = loaded.forward(&sents).unwrap();
            let mut report = ParityReport::new();
            report.insert(
                compare_tensor(
                    "deprel",
                    &scores.deprel_scores,
                    &scores2.deprel_scores,
                    Tolerance::forward_f32(),
                )
                .unwrap(),
            );
            assert!(report.all_passed());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn depparse_and_pos_share_single_foundation_cache_and_preserve_empty_words() {
        let dev = ComputeDevice::cpu();
        let pt = small_pretrain(&dev);
        let (fwd_clm, fwd_store) = small_charlm(CharLmDirection::Forward, &dev, 3);
        let (bwd_clm, bwd_store) = small_charlm(CharLmDirection::Backward, &dev, 4);

        let vocab = sample_depparse_vocab();
        let mut pos_cfg = PosConfig::new("en", 8);
        pos_cfg.word_emb_dim = 6;
        pos_cfg.transformed_dim = 6;
        pos_cfg.char = true;
        pos_cfg.charlm = true;
        pos_cfg.num_layers = 1;
        pos_cfg.deep_biaff_hidden_dim = 8;
        pos_cfg.composite_deep_biaff_hidden_dim = 6;
        pos_cfg.tag_emb_dim = 4;
        pos_cfg.dropout = 0.0;
        pos_cfg.word_dropout = 0.0;

        let mut dep_cfg = small_depparse_config();
        dep_cfg.charlm = true;

        let mut rng = DeterministicRng::from_u64(55);
        let pos_model = PosModel::new(
            pos_cfg,
            vocab.clone(),
            Vec::new(),
            Some(Arc::clone(&pt)),
            Some(Arc::clone(&fwd_clm)),
            Some(Arc::clone(&bwd_clm)),
            None,
            dev.clone(),
            &mut rng,
        )
        .unwrap();
        let dep_model = DepparseModel::new(
            dep_cfg,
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

        // Bias upos_clf toward a valid UD UPOS tag ("NOUN") so untrained synthetic weights
        // emit valid UD UPOS tags instead of zero-tie index 0 (<PAD>).
        let upos_bias = pos_model
            .param_store()
            .get("upos_clf.bias")
            .unwrap()
            .unwrap();
        let upos_len = upos_bias.shape().dims()[0];
        let mut bias_vals = vec![-1.0f32; upos_len];
        bias_vals[5] = 2.0; // "NOUN"
        upos_bias
            .set(&Tensor::from_slice_f32(&bias_vals, [upos_len], &dev).unwrap())
            .unwrap();

        let dir = temp_dir("shared_cache");
        let pos_dir = dir.join("pos");
        let dep_dir = dir.join("depparse");
        let pt_dir = dir.join("pretrain");
        let fwd_dir = dir.join("fwd");
        let bwd_dir = dir.join("bwd");
        pos_model.save_bundle(&pos_dir).unwrap();
        dep_model.save_bundle(&dep_dir).unwrap();
        pt.save_bundle(&pt_dir).unwrap();
        fwd_clm
            .save_bundle_with_store(&fwd_dir, &fwd_store, "")
            .unwrap();
        bwd_clm
            .save_bundle_with_store(&bwd_dir, &bwd_store, "")
            .unwrap();

        let ctx = ProcessorContext::new("en");
        let pos_pcfg = ProcessorConfig::new("pos")
            .with_model_path(&pos_dir)
            .with_dependency("pretrain", &pt_dir)
            .with_dependency("forward_charlm", &fwd_dir)
            .with_dependency("backward_charlm", &bwd_dir);
        let dep_pcfg = ProcessorConfig::new("depparse")
            .with_model_path(&dep_dir)
            .with_dependency("pretrain", &pt_dir)
            .with_dependency("forward_charlm", &fwd_dir)
            .with_dependency("backward_charlm", &bwd_dir);

        let pos_proc = PosProcessorFactory.build(&pos_pcfg, &ctx).unwrap();
        let dep_proc = DepparseProcessorFactory.build(&dep_pcfg, &ctx).unwrap();

        // Both processors loaded auxiliary assets through the exact same FoundationCache without duplication.
        let cache = foundation_cache_from_context(&ctx).unwrap();
        let stats = cache.stats().unwrap();
        assert_eq!(stats.pretrain_entries, 1);
        assert_eq!(stats.charlm_entries, 2);

        // Conditional pretagged requires check
        let pretagged_cfg = ProcessorConfig::new("depparse").with_option("pretagged", true);
        assert!(
            DepparseProcessorFactory
                .requires(&pretagged_cfg)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            DepparseProcessorFactory.requires(&dep_pcfg).unwrap().len(),
            3
        );

        let mut tokens = Vec::new();
        for (i, w) in ["the", "cat", "chased", "mice"].iter().enumerate() {
            let wid = (i + 1) as u32;
            let mut word = Word::new(WordId::Single(wid), *w);
            word.set_lemma(Some((*w).to_string()));
            tokens.push(Token::new(TokenId::Single(wid), *w, vec![word]).unwrap());
        }
        let mut sent = Sentence::new(tokens);
        let ew = Word::new(WordId::Empty { major: 2, minor: 1 }, "elided");
        sent.push_empty_word(ew.clone()).unwrap();
        let mut doc = Document::new(vec![sent]);

        pos_proc.process(&mut doc).unwrap();
        dep_proc.process(&mut doc).unwrap();
        assert_eq!(doc.sentences()[0].empty_words(), &[ew]);
        let val_opts = ValidationOptions::new()
            .with_max_level(ValidationLevel::Level2)
            .with_check_enhanced_deps(false);
        let report = validate_sentence(&doc.sentences()[0], &val_opts);
        assert!(
            report.is_valid(),
            "Level-2 validation failed: {:?}",
            report.issues()
        );

        // Verify bulk_process across multiple documents of different lengths.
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
            ])]),
        ];
        pos_proc.bulk_process(&mut docs).unwrap();
        dep_proc.bulk_process(&mut docs).unwrap();
        for d in &docs {
            let r = validate_sentence(&d.sentences()[0], &val_opts);
            assert!(
                r.is_valid(),
                "bulk_process Level-2 failed: {:?}",
                r.issues()
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn depparse_packed_lstm_nested_keys_remap_and_collision_e406() {
        // DD:DQ-252 — Offline synthetic regression test for D-2 (Depparse PackedLSTM nested .lstm. keys).
        let dev = ComputeDevice::cpu();
        let vocab = sample_depparse_vocab();
        let mut cfg = DepparseConfig::new("en", 8);
        cfg.word_emb_dim = 6;
        cfg.tag_emb_dim = 4;
        cfg.char = false;
        cfg.deep_biaff_hidden_dim = 6;
        cfg.num_layers = 2;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        let mut rng = DeterministicRng::from_u64(43);
        let model = DepparseModel::new(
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
            let new_k = if let Some(rest) = k.strip_prefix("parserlstm.lstm.") {
                if let Some((idx, param)) = rest.split_once('.') {
                    remapped_count += 1;
                    format!("parserlstm.lstm.{idx}.lstm.{param}")
                } else {
                    k.clone()
                }
            } else {
                k.clone()
            };
            nested_ckpt.insert_tensor(new_k, t.clone());
        }
        assert!(remapped_count >= 16);

        let reloaded =
            DepparseModel::from_checkpoint(&nested_ckpt, None, None, None, None, None, dev.clone())
                .expect("nested parserlstm PackedLSTM keys must load cleanly");
        let inputs = sample_inputs();
        let ref_out = model.forward(&inputs).unwrap();
        let got_out = reloaded.forward(&inputs).unwrap();
        assert!(
            compare_tensor(
                "deprel_scores",
                &got_out.deprel_scores,
                &ref_out.deprel_scores,
                Tolerance::forward_f32()
            )
            .unwrap()
            .passed
        );
        assert_eq!(
            model.predict_trees(&inputs).unwrap(),
            reloaded.predict_trees(&inputs).unwrap()
        );

        // Collision between canonical and nested PackedLSTM keys must fail with E406.
        let canon_key = "parserlstm.lstm.0.weight_ih_l0".to_string();
        nested_ckpt.insert_tensor(canon_key.clone(), orig_ckpt.tensors[&canon_key].clone());
        let err = DepparseModel::from_checkpoint(&nested_ckpt, None, None, None, None, None, dev)
            .unwrap_err();
        assert_eq!(err.code(), "E406");
    }
}
