//! Task-specific training corpus loaders for `stanza-resf train` (`DQ-247`, `STOP-0` branch `4-A`).

// DD:DQ-247 — Loads task-appropriate training formats (CoNLL-U, PTB, plain text, JSONL, TSV) with strict validation.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::models::coref::CorefDocInput;
use crate::training::eval::evalb::read_treebank_file;
use crate::training::trainers::coref::{CorefDocumentSample, CorefHeadStrategy};
use crate::training::trainers::langid::LangIdExample;
use crate::training::trainers::lemma::{LemmaClassifierDataset, LemmaClassifierExample};
use crate::training::trainers::morphseg::MorphSegExample;
use crate::training::trainers::ner::NerSentenceSample;
use crate::training::trainers::sentiment::{ConstituencySentimentExample, SentimentExample};
use crate::{CoNLL, Document, StanzaError, Tree};

use crate::cli::error::{CliError, CliResult};

fn read_text(path: &Path, label: &str) -> CliResult<String> {
    fs::read_to_string(path)
        .map_err(|err| CliError::Runtime(StanzaError::io(label, Some(path.to_path_buf()), err)))
}

fn infer_format(path: &Path, explicit: Option<&str>, default_fmt: &str) -> String {
    if let Some(fmt) = explicit {
        return fmt.trim().to_ascii_lowercase();
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jsonl" | "ndjson") => "jsonl".to_string(),
        Some("json") => "json".to_string(),
        Some("tsv") => "tsv".to_string(),
        Some("conllu" | "conll") => "conllu".to_string(),
        Some("mrg" | "ptb") => "ptb".to_string(),
        Some("txt") => default_fmt.to_string(),
        _ => default_fmt.to_string(),
    }
}

/// Loads plain-text documents/lines for `charlm` training.
pub(crate) fn load_plain_texts(path: &Path) -> CliResult<Vec<String>> {
    let raw = read_text(path, "read charlm text corpus")?;
    let lines: Vec<String> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToString::to_string)
        .collect();
    if lines.is_empty() {
        return Err(CliError::Runtime(StanzaError::dataset(format!(
            "plain text file '{}' contains no non-empty lines",
            path.display()
        ))));
    }
    Ok(lines)
}

#[derive(Debug, Deserialize)]
struct NerJsonlRow {
    tokens: Vec<String>,
    #[serde(default)]
    tags: Option<Vec<Vec<String>>>,
    #[serde(default)]
    ner: Option<Vec<String>>,
}

/// Loads NER training data as either a CoNLL-U [`Document`] or JSONL [`NerSentenceSample`] list.
pub(crate) enum NerCorpus {
    Document(Document),
    Samples(Vec<NerSentenceSample>),
}

pub(crate) fn load_ner_corpus(path: &Path, input_format: Option<&str>) -> CliResult<NerCorpus> {
    let fmt = infer_format(path, input_format, "conllu");
    match fmt.as_str() {
        "conllu" => Ok(NerCorpus::Document(CoNLL::conll2doc_file(path)?)),
        "jsonl" => {
            let raw = read_text(path, "read NER JSONL corpus")?;
            let mut samples = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: NerJsonlRow = serde_json::from_str(trimmed).map_err(|err| {
                    CliError::Runtime(StanzaError::dataset(format!(
                        "invalid NER JSONL at line {}: {err}",
                        idx + 1
                    )))
                })?;
                let tags = if let Some(multi) = row.tags {
                    multi
                } else if let Some(single) = row.ner {
                    vec![single]
                } else {
                    return Err(CliError::Runtime(StanzaError::dataset(format!(
                        "NER JSONL line {} must contain 'tags' or 'ner'",
                        idx + 1
                    ))));
                };
                samples.push(NerSentenceSample {
                    tokens: row.tokens,
                    tags,
                });
            }
            Ok(NerCorpus::Samples(samples))
        }
        other => Err(CliError::usage(format!(
            "unsupported ner --input-format '{other}'; expected 'conllu' or 'jsonl'"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct LemmaClassifierJsonlRow {
    words: Vec<String>,
    upos: Vec<String>,
    target_index: usize,
    gold_lemma: String,
}

/// Loads a [`LemmaClassifierDataset`] from CoNLL-U or JSONL.
pub(crate) fn load_lemma_classifier_dataset(
    path: &Path,
    input_format: Option<&str>,
    target_words: &BTreeSet<String>,
    target_upos: &BTreeSet<String>,
) -> CliResult<LemmaClassifierDataset> {
    let fmt = infer_format(path, input_format, "conllu");
    match fmt.as_str() {
        "conllu" => {
            if target_words.is_empty() && target_upos.is_empty() {
                return Err(CliError::usage(
                    "lemma-classifier with CoNLL-U input requires --target-words and/or --target-upos",
                ));
            }
            let doc = CoNLL::conll2doc_file(path)?;
            Ok(LemmaClassifierDataset::from_document(
                &doc,
                target_words,
                target_upos,
            )?)
        }
        "jsonl" => {
            let raw = read_text(path, "read lemma-classifier JSONL corpus")?;
            let mut examples = Vec::new();
            let mut inferred_words = target_words.clone();
            let mut inferred_upos = target_upos.clone();
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: LemmaClassifierJsonlRow =
                    serde_json::from_str(trimmed).map_err(|err| {
                        CliError::Runtime(StanzaError::dataset(format!(
                            "invalid lemma-classifier JSONL at line {}: {err}",
                            idx + 1
                        )))
                    })?;
                if let Some(w) = row.words.get(row.target_index) {
                    inferred_words.insert(w.to_lowercase());
                }
                if let Some(u) = row.upos.get(row.target_index) {
                    inferred_upos.insert(u.clone());
                }
                examples.push(LemmaClassifierExample::new(
                    row.words,
                    row.upos,
                    row.target_index,
                    row.gold_lemma,
                )?);
            }
            Ok(LemmaClassifierDataset::new(
                examples,
                inferred_words,
                inferred_upos,
            )?)
        }
        other => Err(CliError::usage(format!(
            "unsupported lemma-classifier --input-format '{other}'; expected 'conllu' or 'jsonl'"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct SentimentCnnJsonlRow {
    tokens: Vec<String>,
    label: String,
}

#[derive(Debug, Deserialize)]
struct SentimentConstituencyJsonlRow {
    tree: String,
    label: String,
}

pub(crate) enum SentimentCnnCorpus {
    Document(Document),
    Examples(Vec<SentimentExample>),
}

pub(crate) fn load_sentiment_cnn_corpus(
    path: &Path,
    input_format: Option<&str>,
) -> CliResult<SentimentCnnCorpus> {
    let fmt = infer_format(path, input_format, "jsonl");
    match fmt.as_str() {
        "conllu" => Ok(SentimentCnnCorpus::Document(CoNLL::conll2doc_file(path)?)),
        "jsonl" => {
            let raw = read_text(path, "read sentiment JSONL corpus")?;
            let mut examples = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: SentimentCnnJsonlRow = serde_json::from_str(trimmed).map_err(|err| {
                    CliError::Runtime(StanzaError::dataset(format!(
                        "invalid sentiment JSONL at line {}: {err}",
                        idx + 1
                    )))
                })?;
                examples.push(SentimentExample::new(row.tokens, row.label)?);
            }
            Ok(SentimentCnnCorpus::Examples(examples))
        }
        other => Err(CliError::usage(format!(
            "unsupported sentiment --input-format '{other}'; expected 'jsonl' or 'conllu'"
        ))),
    }
}

pub(crate) enum SentimentConstituencyCorpus {
    Document(Document),
    Examples(Vec<ConstituencySentimentExample>),
}

pub(crate) fn load_sentiment_constituency_corpus(
    path: &Path,
    input_format: Option<&str>,
) -> CliResult<SentimentConstituencyCorpus> {
    let fmt = infer_format(path, input_format, "jsonl");
    match fmt.as_str() {
        "conllu" => Ok(SentimentConstituencyCorpus::Document(
            CoNLL::conll2doc_file(path)?,
        )),
        "jsonl" => {
            let raw = read_text(path, "read constituency sentiment JSONL corpus")?;
            let mut examples = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: SentimentConstituencyJsonlRow =
                    serde_json::from_str(trimmed).map_err(|err| {
                        CliError::Runtime(StanzaError::dataset(format!(
                            "invalid constituency sentiment JSONL at line {}: {err}",
                            idx + 1
                        )))
                    })?;
                let tree = Tree::from_ptb_str(&row.tree)?;
                examples.push(ConstituencySentimentExample::new(tree, row.label)?);
            }
            Ok(SentimentConstituencyCorpus::Examples(examples))
        }
        other => Err(CliError::usage(format!(
            "unsupported sentiment --input-format '{other}'; expected 'jsonl' or 'conllu'"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct LangIdJsonlRow {
    text: String,
    lang: String,
}

/// Loads `LangIdExample` records from JSONL (`{"text": ..., "lang": ...}`) or TSV (`<lang>\t<text>`).
pub(crate) fn load_langid_examples(
    path: &Path,
    input_format: Option<&str>,
) -> CliResult<Vec<LangIdExample>> {
    let fmt = infer_format(path, input_format, "tsv");
    let raw = read_text(path, "read langid corpus")?;
    let mut examples = Vec::new();
    match fmt.as_str() {
        "jsonl" => {
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: LangIdJsonlRow = serde_json::from_str(trimmed).map_err(|err| {
                    CliError::Runtime(StanzaError::dataset(format!(
                        "invalid langid JSONL at line {}: {err}",
                        idx + 1
                    )))
                })?;
                examples.push(LangIdExample::new(row.text, row.lang)?);
            }
        }
        "tsv" | "text" => {
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some((lang, text)) = trimmed.split_once('\t') else {
                    return Err(CliError::Runtime(StanzaError::dataset(format!(
                        "invalid langid TSV at line {}; expected '<lang>\\t<text>'",
                        idx + 1
                    ))));
                };
                examples.push(LangIdExample::new(text.trim(), lang.trim())?);
            }
        }
        other => {
            return Err(CliError::usage(format!(
                "unsupported langid --input-format '{other}'; expected 'jsonl' or 'tsv'"
            )));
        }
    }
    Ok(examples)
}

#[derive(Debug, Deserialize)]
struct MorphSegJsonlRow {
    word: String,
    morphemes: Vec<String>,
}

pub(crate) enum MorphSegCorpus {
    Document(Document),
    Examples(Vec<MorphSegExample>),
}

/// Loads morphological segmentation training data from JSONL, TSV (`<word>\t<m1+m2>`), or CoNLL-U.
pub(crate) fn load_morphseg_corpus(
    path: &Path,
    input_format: Option<&str>,
    delimiter: &str,
    lowercase: bool,
) -> CliResult<MorphSegCorpus> {
    let fmt = infer_format(path, input_format, "tsv");
    match fmt.as_str() {
        "conllu" => Ok(MorphSegCorpus::Document(CoNLL::conll2doc_file(path)?)),
        "jsonl" => {
            let raw = read_text(path, "read morphseg JSONL corpus")?;
            let mut examples = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: MorphSegJsonlRow = serde_json::from_str(trimmed).map_err(|err| {
                    CliError::Runtime(StanzaError::dataset(format!(
                        "invalid morphseg JSONL at line {}: {err}",
                        idx + 1
                    )))
                })?;
                examples.push(MorphSegExample::new(row.word, row.morphemes, lowercase)?);
            }
            Ok(MorphSegCorpus::Examples(examples))
        }
        "tsv" | "text" => {
            let raw = read_text(path, "read morphseg TSV corpus")?;
            let mut examples = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some((word, segs_raw)) = trimmed.split_once('\t') else {
                    return Err(CliError::Runtime(StanzaError::dataset(format!(
                        "invalid morphseg TSV at line {}; expected '<word>\\t<m1{delimiter}m2>'",
                        idx + 1
                    ))));
                };
                let morphemes: Vec<String> = segs_raw
                    .trim()
                    .split(delimiter)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect();
                examples.push(MorphSegExample::new(word.trim(), morphemes, lowercase)?);
            }
            Ok(MorphSegCorpus::Examples(examples))
        }
        other => Err(CliError::usage(format!(
            "unsupported morphseg --input-format '{other}'; expected 'jsonl', 'tsv', or 'conllu'"
        ))),
    }
}

/// Loads constituency trees from PTB file or CoNLL-U `# constituency = ...` comments.
pub(crate) fn load_constituency_trees(
    path: &Path,
    input_format: Option<&str>,
) -> CliResult<Vec<Tree>> {
    let fmt = infer_format(path, input_format, "ptb");
    match fmt.as_str() {
        "ptb" => Ok(read_treebank_file(path)?),
        "conllu" => {
            let doc = CoNLL::conll2doc_file(path)?;
            let mut trees = Vec::new();
            for (idx, sent) in doc.sentences().iter().enumerate() {
                let Some(tree) = sent.constituency() else {
                    return Err(CliError::Runtime(StanzaError::dataset(format!(
                        "CoNLL-U sentence {idx} has no constituency tree"
                    ))));
                };
                trees.push(tree.clone());
            }
            Ok(trees)
        }
        other => Err(CliError::usage(format!(
            "unsupported constituency --input-format '{other}'; expected 'ptb' or 'conllu'"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct CorefJsonlRow {
    sentences: Vec<Vec<String>>,
    #[serde(default)]
    speakers: Option<Vec<String>>,
    clusters: Vec<Vec<(usize, usize)>>,
}

pub(crate) enum CorefCorpus {
    Documents(Vec<Document>),
    Samples(Vec<CorefDocumentSample>),
}

/// Loads coreference training data from CoNLL-U or JSONL (`{sentences, speakers?, clusters}`).
pub(crate) fn load_coref_corpus(
    path: &Path,
    input_format: Option<&str>,
    head_strategy: CorefHeadStrategy,
) -> CliResult<CorefCorpus> {
    let fmt = infer_format(path, input_format, "conllu");
    match fmt.as_str() {
        "conllu" => {
            let doc = CoNLL::conll2doc_file(path)?;
            Ok(CorefCorpus::Documents(vec![doc]))
        }
        "jsonl" => {
            let raw = read_text(path, "read coref JSONL corpus")?;
            let mut samples = Vec::new();
            for (idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let row: CorefJsonlRow = serde_json::from_str(trimmed).map_err(|err| {
                    CliError::Runtime(StanzaError::dataset(format!(
                        "invalid coref JSONL at line {}: {err}",
                        idx + 1
                    )))
                })?;
                let speakers_opt: Option<Vec<Option<String>>> = row
                    .speakers
                    .map(|items| items.into_iter().map(Some).collect());
                let input = CorefDocInput::from_sentences(
                    format!("doc-{idx}"),
                    &row.sentences,
                    speakers_opt.as_deref(),
                );
                let sample =
                    CorefDocumentSample::from_clusters(input, row.clusters, head_strategy)?;
                samples.push(sample);
            }
            Ok(CorefCorpus::Samples(samples))
        }
        other => Err(CliError::usage(format!(
            "unsupported coref --input-format '{other}'; expected 'conllu' or 'jsonl'"
        ))),
    }
}
