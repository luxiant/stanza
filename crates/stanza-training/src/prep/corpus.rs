//! Deterministic corpus splitting, CoNLL-U loading, annotation stripping, and layer-7 transforms.

// DD:DQ-217 — Implements deterministic corpus splitting, CoNLL-U loading, annotation stripping, and layer-7 transforms.

use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::conll::CoNLL;
use stanza_resf_doc::{Document, Sentence, Token, Word, WordId};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::tensor::DeterministicRng;
use stanza_resf_query::enhancer::{UdEnhancer, UdEnhancerOptions};
use stanza_resf_query::ssurgeon::{SsurgeonOptions, SsurgeonRuleSet, SsurgeonRuleSpec};
use stanza_resf_query::tsurgeon::{TsurgeonOptions, TsurgeonScript};

use crate::ud_validate::{
    UdExtendedValidationOptions, UdLanguageMetadata, validate_document_extended,
};

const DEFAULT_TRAIN_RATIO: f64 = 0.8;
const DEFAULT_DEV_RATIO: f64 = 0.1;
const DEFAULT_TEST_RATIO: f64 = 0.1;
const DEFAULT_SPLIT_SEED: u64 = 42;

/// Options controlling deterministic train/dev/test corpus splitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CorpusSplitOptions {
    /// Relative weight assigned to the training partition (finite, `>= 0.0`).
    pub train_ratio: f64,
    /// Relative weight assigned to the development partition (finite, `>= 0.0`).
    pub dev_ratio: f64,
    /// Relative weight assigned to the test partition (finite, `>= 0.0`).
    pub test_ratio: f64,
    /// When `true`, shuffles items deterministically using [`Self::seed`] before partitioning.
    pub shuffle: bool,
    /// Deterministic PRNG seed used when [`Self::shuffle`] is `true`.
    pub seed: u64,
}

impl Default for CorpusSplitOptions {
    fn default() -> Self {
        Self::new(DEFAULT_TRAIN_RATIO, DEFAULT_DEV_RATIO, DEFAULT_TEST_RATIO)
    }
}

impl CorpusSplitOptions {
    /// Creates [`CorpusSplitOptions`] with explicit `(train, dev, test)` weights.
    pub const fn new(train_ratio: f64, dev_ratio: f64, test_ratio: f64) -> Self {
        Self {
            train_ratio,
            dev_ratio,
            test_ratio,
            shuffle: true,
            seed: DEFAULT_SPLIT_SEED,
        }
    }

    /// Sets whether items are deterministically shuffled before splitting.
    pub const fn with_shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// Sets the deterministic shuffle seed.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates split weights, rejecting negative, non-finite, or zero-sum ratios with `E511`.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("train_ratio", self.train_ratio),
            ("dev_ratio", self.dev_ratio),
            ("test_ratio", self.test_ratio),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(StanzaError::dataset(format!(
                    "CorpusSplitOptions::{name} must be finite and >= 0.0, got {val}"
                )));
            }
        }
        let total = self.train_ratio + self.dev_ratio + self.test_ratio;
        if !total.is_finite() || total <= 0.0 {
            return Err(StanzaError::dataset(
                "CorpusSplitOptions ratios must sum to a positive finite number",
            ));
        }
        Ok(())
    }
}

/// Three-way split result holding training, development, and test partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CorpusSplit<T> {
    /// Training partition.
    pub train: T,
    /// Development (validation) partition.
    pub dev: T,
    /// Held-out test partition.
    pub test: T,
}

/// Deterministically splits `items` into `(train, dev, test)` according to `options`.
///
/// # Errors
///
/// Returns [`StanzaError::Dataset`] (`E511`) if `items` is empty or `options` contains invalid ratios.
pub fn split_items<T: Clone>(
    items: &[T],
    options: &CorpusSplitOptions,
) -> Result<CorpusSplit<Vec<T>>> {
    // DD:DQ-217 — Uses layer-5 DeterministicRng Fisher-Yates shuffle and exact ratio rounding.
    options.validate()?;
    if items.is_empty() {
        return Err(StanzaError::dataset(
            "cannot split an empty corpus slice into train/dev/test partitions",
        ));
    }

    let n = items.len();
    let mut indices: Vec<usize> = (0..n).collect();
    if options.shuffle && n > 1 {
        let mut rng = DeterministicRng::from_u64(options.seed);
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }
    }

    let total = options.train_ratio + options.dev_ratio + options.test_ratio;
    let train_count = if options.dev_ratio == 0.0 && options.test_ratio == 0.0 {
        n
    } else {
        ((n as f64) * (options.train_ratio / total)).round() as usize
    }
    .min(n);
    let remaining_after_train = n - train_count;
    let dev_count = if options.test_ratio == 0.0 {
        remaining_after_train
    } else {
        ((n as f64) * (options.dev_ratio / total)).round() as usize
    }
    .min(remaining_after_train);

    let mut train = Vec::with_capacity(train_count);
    let mut dev = Vec::with_capacity(dev_count);
    let mut test = Vec::with_capacity(n - train_count - dev_count);

    for (pos, idx) in indices.into_iter().enumerate() {
        if pos < train_count {
            train.push(items[idx].clone());
        } else if pos < train_count + dev_count {
            dev.push(items[idx].clone());
        } else {
            test.push(items[idx].clone());
        }
    }

    Ok(CorpusSplit { train, dev, test })
}

/// Deterministically splits the sentences of `doc` into three [`Document`] partitions.
///
/// Preserves `doc.lang()` on each resulting partition.
///
/// # Errors
///
/// Returns [`StanzaError::Dataset`] (`E511`) if `doc` contains zero sentences or `options` is invalid.
pub fn split_document_sentences(
    doc: &Document,
    options: &CorpusSplitOptions,
) -> Result<CorpusSplit<Document>> {
    let split = split_items(doc.sentences(), options)?;
    let lang = doc.lang().map(str::to_string);

    let build_doc = |sentences: Vec<Sentence>| {
        let mut d = Document::new(sentences);
        if let Some(ref l) = lang {
            d.set_lang(Some(l.clone()));
        }
        d
    };

    Ok(CorpusSplit {
        train: build_doc(split.train),
        dev: build_doc(split.dev),
        test: build_doc(split.test),
    })
}

/// Loads a CoNLL-U corpus file into a [`Document`], optionally running extended UD validation.
///
/// # Errors
///
/// Returns [`StanzaError::Dataset`] (`E511`) if the corpus contains zero sentences or fails
/// `validate_options` checks, or propagates I/O / CoNLL-U parse errors.
pub fn load_conllu_corpus(
    path: impl AsRef<Path>,
    validate_options: Option<&UdExtendedValidationOptions>,
) -> Result<Document> {
    let path_ref = path.as_ref();
    let content = std::fs::read_to_string(path_ref).map_err(|err| {
        StanzaError::io(
            "read CoNLL-U corpus file",
            Some(path_ref.to_path_buf()),
            err,
        )
    })?;
    load_conllu_corpus_str(&content, validate_options)
}

/// Loads a CoNLL-U corpus string into a [`Document`], optionally running extended UD validation.
///
/// # Errors
///
/// Returns [`StanzaError::Dataset`] (`E511`) if the corpus contains zero sentences or fails
/// `validate_options` checks.
pub fn load_conllu_corpus_str(
    content: &str,
    validate_options: Option<&UdExtendedValidationOptions>,
) -> Result<Document> {
    // DD:DQ-217 — Parses CoNLL-U via layer-2 codec and optionally validates via layer-8 ud_validate.
    let doc = CoNLL::conll2doc(content)?;
    if doc.sentences().is_empty() {
        return Err(StanzaError::dataset(
            "CoNLL-U corpus contains zero sentences",
        ));
    }
    if let Some(opts) = validate_options {
        let lang = doc.lang().unwrap_or("");
        let metadata = UdLanguageMetadata::empty_for_lang(lang);
        let report = validate_document_extended(&doc, &metadata, opts)?;
        if !report.is_valid() {
            let preview = report
                .issues
                .first()
                .map(|iss| format!("{}: {}", iss.testid, iss.message))
                .unwrap_or_else(|| "unknown UD validation issue".to_string());
            return Err(StanzaError::dataset(format!(
                "CoNLL-U corpus failed UD validation with {} issue(s); first: {preview}",
                report.error_count()
            )));
        }
    }
    Ok(doc)
}

/// Task-specific annotation layer to remove when deriving evaluation or inference inputs from gold data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AnnotationStripTarget {
    /// Collapse the entire document into raw text only (for tokenizer evaluation/inference).
    Tokenize,
    /// Collapse MWT ranges back into unexpanded tokens marked `MWT=Yes` and renumber `1..=N`.
    Mwt,
    /// Clear `upos`, `xpos`, and `feats` on regular words.
    Pos,
    /// Clear `lemma` on regular words.
    Lemma,
    /// Clear `head`, `deprel`, and `deps` on regular words.
    Depparse,
    /// Clear token `ner` / `multi_ner` tags and sentence/document entity spans.
    Ner,
    /// Clear sentence constituency trees and `# constituency` comments.
    Constituency,
    /// Clear `deps` on words and remove `empty_words` from sentences.
    EnhancedDeps,
    /// Clear all word- and token-level linguistic annotations (`lemma`, `upos`, `xpos`, `feats`, `head`, `deprel`, `deps`, `ner`).
    AllWordAnnotations,
}

/// Reconstructs raw document text from a gold CoNLL-U [`Document`], honoring `SpacesBefore`,
/// `SpaceAfter=No`, `SpacesAfter`, and `# newpar` boundaries.
pub fn extract_text_from_document(doc: &Document) -> String {
    let mut paragraphs: Vec<String> = Vec::new();
    let mut current_para = String::new();

    for (sent_idx, sent) in doc.sentences().iter().enumerate() {
        let starts_new_par = sent.comments().iter().any(|c| {
            let t = c.trim();
            t == "# newpar" || t.starts_with("# newpar ") || t.starts_with("# newpar=")
        });
        if sent_idx > 0 && starts_new_par && !current_para.is_empty() {
            paragraphs.push(std::mem::take(&mut current_para));
        }

        let mut sent_buf = String::new();
        for (tok_idx, tok) in sent.tokens().iter().enumerate() {
            let before = tok.misc_get("SpacesBefore").map(unescape_conllu_spaces);
            if let Some(sb) = before {
                sent_buf.push_str(&sb);
            }
            sent_buf.push_str(tok.text());
            if let Some(sa) = tok.misc_get("SpacesAfter") {
                sent_buf.push_str(&unescape_conllu_spaces(sa));
            } else if tok.misc_get("SpaceAfter") == Some("No") {
                // Explicitly no trailing space.
            } else if tok_idx + 1 < sent.tokens().len() {
                sent_buf.push(' ');
            }
        }

        if !sent_buf.is_empty() {
            if !current_para.is_empty() && !current_para.ends_with(char::is_whitespace) {
                current_para.push(' ');
            }
            current_para.push_str(&sent_buf);
        }
    }

    if !current_para.is_empty() {
        paragraphs.push(current_para);
    }

    if !paragraphs.is_empty() {
        paragraphs.join("\n\n")
    } else if let Some(text) = doc.text() {
        text.to_string()
    } else {
        String::new()
    }
}

/// Returns a cloned [`Document`] with the annotations specified by `target` stripped.
///
/// The input `doc` is never mutated.
pub fn strip_annotations(doc: &Document, target: AnnotationStripTarget) -> Result<Document> {
    // DD:DQ-217 — Produces clean task-stripped evaluation inputs without mutating gold documents.
    match target {
        AnnotationStripTarget::Tokenize => {
            let raw_text = extract_text_from_document(doc);
            let mut stripped = Document::with_text(Vec::new(), raw_text);
            if let Some(lang) = doc.lang() {
                stripped.set_lang(Some(lang.to_string()));
            }
            Ok(stripped)
        }
        AnnotationStripTarget::Mwt => {
            let mut new_sentences = Vec::with_capacity(doc.sentences().len());
            for sent in doc.sentences() {
                let mut new_tokens = Vec::with_capacity(sent.tokens().len());
                let mut next_word_id: u32 = 1;
                for tok in sent.tokens() {
                    let word = Word::new(WordId::Single(next_word_id), tok.text());
                    next_word_id = next_word_id.saturating_add(1);
                    let mut new_tok = Token::from_word(word)?;
                    if let Some(misc) = tok.misc() {
                        new_tok.set_misc(Some(misc.to_string()));
                    }
                    if tok.is_mwt() {
                        new_tok.misc_set("MWT", "Yes");
                    }
                    new_tokens.push(new_tok);
                }
                let mut new_sent = Sentence::new(new_tokens);
                new_sent.set_text(sent.text().map(str::to_string));
                new_sent.set_sent_id(sent.sent_id());
                new_sent.set_doc_id(sent.doc_id());
                new_sentences.push(new_sent);
            }
            let mut out = Document::new(new_sentences);
            if let Some(text) = doc.text() {
                out.set_text(Some(text.to_string()));
            }
            if let Some(lang) = doc.lang() {
                out.set_lang(Some(lang.to_string()));
            }
            Ok(out)
        }
        AnnotationStripTarget::Pos => {
            let mut out = doc.clone();
            for sent in out.sentences_mut() {
                for word in sent.words_mut() {
                    word.set_upos(None);
                    word.set_xpos(None);
                    word.set_feats(None);
                }
            }
            Ok(out)
        }
        AnnotationStripTarget::Lemma => {
            let mut out = doc.clone();
            for sent in out.sentences_mut() {
                for word in sent.words_mut() {
                    word.set_lemma(None);
                }
            }
            Ok(out)
        }
        AnnotationStripTarget::Depparse => {
            let mut out = doc.clone();
            for sent in out.sentences_mut() {
                for word in sent.words_mut() {
                    word.set_head(None);
                    word.set_deprel(None);
                    word.set_deps(None);
                }
            }
            Ok(out)
        }
        AnnotationStripTarget::Ner => {
            let mut out = doc.clone();
            out.set_ents(Vec::new());
            for sent in out.sentences_mut() {
                sent.set_ents(Vec::new());
                for tok in sent.tokens_mut() {
                    tok.set_ner(None);
                    tok.set_multi_ner(None);
                }
            }
            Ok(out)
        }
        AnnotationStripTarget::Constituency => {
            let mut out = doc.clone();
            for sent in out.sentences_mut() {
                sent.set_constituency(None);
            }
            Ok(out)
        }
        AnnotationStripTarget::EnhancedDeps => {
            let mut out = doc.clone();
            for sent in out.sentences_mut() {
                for word in sent.words_mut() {
                    word.set_deps(None);
                }
                sent.empty_words_mut().clear();
            }
            Ok(out)
        }
        AnnotationStripTarget::AllWordAnnotations => {
            let mut out = doc.clone();
            out.set_ents(Vec::new());
            for sent in out.sentences_mut() {
                sent.set_ents(Vec::new());
                for tok in sent.tokens_mut() {
                    tok.set_ner(None);
                    tok.set_multi_ner(None);
                    for word in tok.words_mut() {
                        word.set_lemma(None);
                        word.set_upos(None);
                        word.set_xpos(None);
                        word.set_feats(None);
                        word.set_head(None);
                        word.set_deprel(None);
                        word.set_deps(None);
                    }
                }
            }
            Ok(out)
        }
    }
}

/// Configuration linking layer-7 `stanza-resf-query` transformations (`Ssurgeon`, `Tsurgeon`, `UdEnhancer`)
/// into corpus preprocessing pipelines.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct CorpusTransformConfig {
    /// Optional Ssurgeon dependency rewrite rules applied first.
    pub ssurgeon_rules: Vec<SsurgeonRuleSpec>,
    /// Options governing Ssurgeon execution.
    pub ssurgeon_options: SsurgeonOptions,
    /// Optional Tsurgeon treebank rewrite script applied to constituency trees.
    pub tsurgeon_script: Option<String>,
    /// Options governing Tsurgeon execution.
    pub tsurgeon_options: TsurgeonOptions,
    /// Optional UD Enhancer options applied to synthesize enhanced dependencies.
    pub ud_enhancer: Option<UdEnhancerOptions>,
}

impl CorpusTransformConfig {
    /// Creates an empty no-op [`CorpusTransformConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures Ssurgeon rewrite rules.
    pub fn with_ssurgeon_rules(mut self, rules: Vec<SsurgeonRuleSpec>) -> Self {
        self.ssurgeon_rules = rules;
        self
    }

    /// Configures Ssurgeon execution options.
    pub fn with_ssurgeon_options(mut self, options: SsurgeonOptions) -> Self {
        self.ssurgeon_options = options;
        self
    }

    /// Configures a Tsurgeon rewrite script string.
    pub fn with_tsurgeon_script(mut self, script: impl Into<String>) -> Self {
        self.tsurgeon_script = Some(script.into());
        self
    }

    /// Configures Tsurgeon execution options.
    pub fn with_tsurgeon_options(mut self, options: TsurgeonOptions) -> Self {
        self.tsurgeon_options = options;
        self
    }

    /// Configures optional UD Enhanced Dependencies generation.
    pub fn with_ud_enhancer(mut self, options: UdEnhancerOptions) -> Self {
        self.ud_enhancer = Some(options);
        self
    }
}

/// Applies configured layer-7 transformations (`Ssurgeon` -> `Tsurgeon` -> `UdEnhancer`) to a
/// cloned [`Document`], leaving `doc` untouched on error or success.
pub fn transform_document(doc: &Document, config: &CorpusTransformConfig) -> Result<Document> {
    // DD:DQ-217 — Chains layer-7 Ssurgeon, Tsurgeon, and UdEnhancer deterministically over a cloned document.
    let mut working = doc.clone();

    if !config.ssurgeon_rules.is_empty() {
        let ruleset = SsurgeonRuleSet::compile_all_with_options(
            &config.ssurgeon_rules,
            config.ssurgeon_options,
        )?;
        let res = ruleset.apply_doc(&working)?;
        working = res.into_document();
    }

    if let Some(ref script_src) = config.tsurgeon_script {
        let script =
            TsurgeonScript::parse_with_options(script_src, config.tsurgeon_options.clone())?;
        let _report = script.apply_doc(&mut working)?;
    }

    if let Some(ref enhancer_opts) = config.ud_enhancer {
        let enhancer = UdEnhancer::with_options(enhancer_opts.clone())?;
        let _reports = enhancer.enhance_doc_in_place(&mut working)?;
    }

    Ok(working)
}

fn unescape_conllu_spaces(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('s') => out.push(' '),
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::Tree;

    fn assert_send_sync<T: Send + Sync>() {}

    const SAMPLE_CONLLU: &str = "\
# sent_id = 1
# text = The cat sat.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcat\tcat\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_
3\tsat\tsit\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = Au parc.
1-2\tAu\t_\t_\t_\t_\t_\t_\t_\t_
1\tà\tà\tADP\t_\t_\t3\tcase\t_\t_
2\tle\tle\tDET\t_\t_\t3\tdet\t_\t_
3\tparc\tparc\tNOUN\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_

# sent_id = 3
# text = Birds fly.
1\tBirds\tbird\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_
2\tfly\tfly\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No
3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_
";

    #[test]
    fn corpus_types_are_send_and_sync() {
        assert_send_sync::<CorpusSplitOptions>();
        assert_send_sync::<CorpusSplit<Document>>();
        assert_send_sync::<AnnotationStripTarget>();
        assert_send_sync::<CorpusTransformConfig>();
    }

    #[test]
    fn deterministic_split_and_invalid_ratio_rejection() {
        let items: Vec<usize> = (0..10).collect();
        let opts = CorpusSplitOptions::new(0.6, 0.2, 0.2).with_seed(99);
        let a = split_items(&items, &opts).unwrap();
        let b = split_items(&items, &opts).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.train.len(), 6);
        assert_eq!(a.dev.len(), 2);
        assert_eq!(a.test.len(), 2);

        let err_empty = split_items::<usize>(&[], &opts).unwrap_err();
        assert_eq!(err_empty.code(), "E511");

        let bad_opts = CorpusSplitOptions::new(-0.1, 0.5, 0.6);
        assert_eq!(split_items(&items, &bad_opts).unwrap_err().code(), "E511");
        let zero_opts = CorpusSplitOptions::new(0.0, 0.0, 0.0);
        assert_eq!(split_items(&items, &zero_opts).unwrap_err().code(), "E511");
    }

    #[test]
    fn load_strip_and_split_document_sentences() {
        let doc = load_conllu_corpus_str(SAMPLE_CONLLU, None).unwrap();
        assert_eq!(doc.sentences().len(), 3);

        let split =
            split_document_sentences(&doc, &CorpusSplitOptions::new(2.0, 1.0, 0.0)).unwrap();
        assert_eq!(split.train.sentences().len(), 2);
        assert_eq!(split.dev.sentences().len(), 1);
        assert_eq!(split.test.sentences().len(), 0);

        let tok_doc = strip_annotations(&doc, AnnotationStripTarget::Tokenize).unwrap();
        assert!(tok_doc.sentences().is_empty());
        assert_eq!(tok_doc.text().unwrap(), "The cat sat. Au parc. Birds fly.");

        let mwt_doc = strip_annotations(&doc, AnnotationStripTarget::Mwt).unwrap();
        assert_eq!(mwt_doc.sentences()[1].tokens().len(), 3);
        assert_eq!(
            mwt_doc.sentences()[1].tokens()[0].misc_get("MWT"),
            Some("Yes")
        );

        let pos_doc = strip_annotations(&doc, AnnotationStripTarget::Pos).unwrap();
        assert!(
            pos_doc.sentences()[0]
                .words()
                .next()
                .unwrap()
                .upos()
                .is_none()
        );
        assert!(doc.sentences()[0].words().next().unwrap().upos().is_some());
    }

    #[test]
    fn transform_document_chains_ssurgeon_tsurgeon_and_ud_enhancer() {
        let mut doc = load_conllu_corpus_str(SAMPLE_CONLLU, None).unwrap();
        let tree =
            Tree::from_ptb_str("(ROOT (S (NP (DT The) (NN cat)) (VP (VBD sat)) (. .)))").unwrap();
        doc.sentences_mut()[0].set_constituency(Some(tree));

        let ssurgeon = SsurgeonRuleSpec::new(
            "{cpos:NOUN}=n",
            vec!["editNode -node n -upos PROPN".to_string()],
        );
        let cfg = CorpusTransformConfig::new()
            .with_ssurgeon_rules(vec![ssurgeon])
            .with_tsurgeon_script("NN=n\n\nrelabel n NNP")
            .with_ud_enhancer(UdEnhancerOptions::new().with_language("en"));

        let out = transform_document(&doc, &cfg).unwrap();
        assert_eq!(
            out.sentences()[0].words().nth(1).unwrap().upos(),
            Some("PROPN")
        );
        assert!(out.sentences()[0].words().nth(1).unwrap().deps().is_some());
        let tree_str = out.sentences()[0].constituency().unwrap().to_ptb_string();
        assert!(tree_str.contains("(NNP cat)"));
        // Original document must stay untouched.
        assert_eq!(
            doc.sentences()[0].words().nth(1).unwrap().upos(),
            Some("NOUN")
        );
    }
}
