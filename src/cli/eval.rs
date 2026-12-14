//! Standard evaluation suite and confusion matrix CLI subcommands (`stanza-resf eval`) (`DQ-246`).

// DD:DQ-246 — Exposes all nine layer-8 evaluation and confusion matrix subcommands with text/json output.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Serialize;

use crate::training::confusion::{ConfusionFormatOptions, ConfusionMatrix};
use crate::training::eval::conll18::{
    Conll18EnhancementFilters, Conll18EvalOptions, evaluate_conllu_file_with_options,
};
use crate::training::eval::coref::{
    CorefAggregationMode, CorefEvalOptions, CorefSpanKey, evaluate_coref_clusters_with_options,
    evaluate_coref_documents_with_options,
};
use crate::training::eval::evalb::{
    EvalbOptions, TreebankStats, evaluate_trees_with_options, read_treebank_file,
};
use crate::training::eval::ner::{
    NerEvalOptions, evaluate_ner_documents_with_options, evaluate_ner_tags_with_options,
};
use crate::training::eval::tasks::{
    ClassificationEvalOptions, LemmaEvalOptions, evaluate_classification_with_options,
    evaluate_lemma_with_options, evaluate_morphseg, evaluate_mwt,
};
use crate::{CoNLL, StanzaError};

use super::CliContext;
use super::args::{
    CorefAggArg, CorefInputFormatArg, EvalArgs, EvalClassificationArgs, EvalConfusionArgs,
    EvalConll18Args, EvalCorefArgs, EvalEvalbArgs, EvalLemmaArgs, EvalMorphsegArgs, EvalMwtArgs,
    EvalNerArgs, EvalSubcommand, LemmaInputFormatArg, NerInputFormatArg, TextJsonFormat,
};
use super::error::{CliError, CliExitCode, CliResult};
use super::io::{write_json_output, write_output_text};

pub(crate) fn run_eval(args: EvalArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    match args.metric {
        EvalSubcommand::Conll18(cmd) => run_conll18(cmd, ctx),
        EvalSubcommand::Evalb(cmd) => run_evalb(cmd, ctx),
        EvalSubcommand::Ner(cmd) => run_ner(cmd, ctx),
        EvalSubcommand::Classification(cmd) => run_classification(cmd, ctx),
        EvalSubcommand::Mwt(cmd) => run_mwt(cmd, ctx),
        EvalSubcommand::Lemma(cmd) => run_lemma(cmd, ctx),
        EvalSubcommand::Morphseg(cmd) => run_morphseg(cmd, ctx),
        EvalSubcommand::Coref(cmd) => run_coref(cmd, ctx),
        EvalSubcommand::Confusion(cmd) => run_confusion(cmd, ctx),
    }
}

fn read_file_utf8(path: &Path, label: &str) -> CliResult<String> {
    fs::read_to_string(path)
        .map_err(|err| CliError::Runtime(StanzaError::io(label, Some(path.to_path_buf()), err)))
}

fn read_non_empty_lines(path: &Path, label: &str) -> CliResult<Vec<String>> {
    let raw = read_file_utf8(path, label)?;
    Ok(raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToString::to_string)
        .collect())
}

fn parse_enhancements(raw: &[String]) -> CliResult<Conll18EnhancementFilters> {
    let mut filters = Conll18EnhancementFilters::default();
    for entry in raw {
        for item in entry.split(',') {
            let tok = item.trim().to_ascii_lowercase().replace('_', "-");
            if tok.is_empty() {
                continue;
            }
            match tok.as_str() {
                "no-gapping" => filters.no_gapping = true,
                "no-shared-parents" | "no-shared-parents-in-coordination" => {
                    filters.no_shared_parents_in_coordination = true;
                }
                "no-shared-dependents" | "no-shared-dependents-in-coordination" => {
                    filters.no_shared_dependents_in_coordination = true;
                }
                "no-control" => filters.no_control = true,
                "no-relcl" | "no-external-arguments-of-relative-clauses" => {
                    filters.no_external_arguments_of_relative_clauses = true;
                }
                "no-case" | "no-case-info" => filters.no_case_info = true,
                other => {
                    return Err(CliError::usage(format!(
                        "unknown --enhancements filter '{other}'; expected one of no-gapping, no-shared-parents, no-shared-dependents, no-control, no-relcl, no-case"
                    )));
                }
            }
        }
    }
    Ok(filters)
}

fn run_conll18(args: EvalConll18Args, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let enhancements = parse_enhancements(&args.enhancements)?;
    let opts = Conll18EvalOptions::new()
        .with_include_enhanced(args.include_enhanced)
        .with_enhancements(enhancements)
        .with_no_empty_nodes(args.no_empty_nodes)
        .with_multiple_roots_okay(args.multiple_roots_okay);

    let report = evaluate_conllu_file_with_options(&args.gold, &args.system, &opts)?;
    match args.format {
        TextJsonFormat::Text => {
            let mut table = report.format_table(args.detailed, args.counts);
            if !table.ends_with('\n') {
                table.push('\n');
            }
            write_output_text(args.output.as_deref(), &table, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &report, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

#[derive(Debug, Serialize)]
struct EvalbWithStatsOutput<'a> {
    evalb: &'a crate::training::eval::evalb::EvalbReport,
    gold_stats: TreebankStats,
    predicted_stats: TreebankStats,
}

fn run_evalb(args: EvalEvalbArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let mut opts = EvalbOptions::new()
        .with_strip_root_symbols(!args.keep_root)
        .with_delete_punctuation(!args.keep_punct)
        .with_simplify_categories(!args.no_simplify_labels)
        .with_normalize_prt_to_advp(!args.no_prt_to_advp)
        .with_allow_multiset_brackets(args.multiset);
    if let Some(max_len) = args.max_len {
        opts = opts.with_max_sentence_length(Some(max_len));
    }

    let gold_trees = read_treebank_file(&args.gold)?;
    let pred_trees = read_treebank_file(&args.predicted)?;
    let report = evaluate_trees_with_options(&gold_trees, &pred_trees, &opts)?;

    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            if args.stats {
                let gold_stats = TreebankStats::from_trees(&gold_trees);
                let pred_stats = TreebankStats::from_trees(&pred_trees);
                let gold_words: usize = gold_stats.word_counts.values().sum();
                let pred_words: usize = pred_stats.word_counts.values().sum();
                summary.push_str(&format!(
                    "Gold treebank stats: trees={} words={} unique_words={} unique_tags={} unique_constituents={}\n",
                    gold_stats.num_trees,
                    gold_words,
                    gold_stats.word_counts.len(),
                    gold_stats.tag_counts.len(),
                    gold_stats.constituent_counts.len(),
                ));
                summary.push_str(&format!(
                    "Predicted treebank stats: trees={} words={} unique_words={} unique_tags={} unique_constituents={}\n",
                    pred_stats.num_trees,
                    pred_words,
                    pred_stats.word_counts.len(),
                    pred_stats.tag_counts.len(),
                    pred_stats.constituent_counts.len(),
                ));
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            if args.stats {
                let payload = EvalbWithStatsOutput {
                    evalb: &report,
                    gold_stats: TreebankStats::from_trees(&gold_trees),
                    predicted_stats: TreebankStats::from_trees(&pred_trees),
                };
                write_json_output(args.output.as_deref(), &payload, ctx)?;
            } else {
                write_json_output(args.output.as_deref(), &report, ctx)?;
            }
        }
    }
    Ok(CliExitCode::Success)
}

fn read_ner_tag_sentences(path: &Path) -> CliResult<Vec<Vec<String>>> {
    let raw = read_file_utf8(path, "read NER tags file")?;
    let mut sentences: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                sentences.push(std::mem::take(&mut current));
            }
            continue;
        }
        let tag = match trimmed.rsplit_once('\t') {
            Some((_, col)) => col.trim(),
            None => trimmed,
        };
        current.push(tag.to_string());
    }
    if !current.is_empty() {
        sentences.push(current);
    }
    Ok(sentences)
}

fn confusion_to_nested_map(matrix: &ConfusionMatrix) -> BTreeMap<String, BTreeMap<String, usize>> {
    let labels = matrix.labels();
    let mut rows: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for gold in &labels {
        let mut cols: BTreeMap<String, usize> = BTreeMap::new();
        for pred in &labels {
            let cnt = matrix.count(gold, pred);
            if cnt > 0 {
                cols.insert(pred.clone(), cnt);
            }
        }
        if !cols.is_empty() {
            rows.insert(gold.clone(), cols);
        }
    }
    rows
}

#[derive(Debug, Serialize)]
struct NerJsonOutput<'a> {
    entity_micro: &'a crate::training::eval::ScoreMetrics,
    by_entity: &'a BTreeMap<String, crate::training::eval::ScoreMetrics>,
    token_micro: Option<&'a crate::training::eval::ScoreMetrics>,
    token_confusion: Option<BTreeMap<String, BTreeMap<String, usize>>>,
}

fn run_ner(args: EvalNerArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let mut opts = NerEvalOptions::new()
        .with_include_token_scores(args.by_token)
        .with_strict_tags(!args.non_strict_tags)
        .with_multi_ner_column(args.multi_ner_column);
    for entry in &args.ignore_tags {
        for tag in entry.split(',') {
            let trimmed = tag.trim();
            if !trimmed.is_empty() {
                opts = opts.with_ignore_tag(trimmed);
            }
        }
    }

    let report = match args.input_format {
        NerInputFormatArg::Conllu => {
            let gold_doc = CoNLL::conll2doc_file(&args.gold)?;
            let pred_doc = CoNLL::conll2doc_file(&args.predicted)?;
            evaluate_ner_documents_with_options(&gold_doc, &pred_doc, &opts)?
        }
        NerInputFormatArg::Tags => {
            let gold_tags = read_ner_tag_sentences(&args.gold)?;
            let pred_tags = read_ner_tag_sentences(&args.predicted)?;
            evaluate_ner_tags_with_options(&gold_tags, &pred_tags, &opts)?
        }
    };

    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            let payload = NerJsonOutput {
                entity_micro: &report.entity_micro,
                by_entity: &report.by_entity,
                token_micro: report.token_micro.as_ref(),
                token_confusion: report.token_confusion.as_ref().map(confusion_to_nested_map),
            };
            write_json_output(args.output.as_deref(), &payload, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

#[derive(Debug, Serialize)]
struct ClassificationJsonOutput<'a> {
    accuracy: f64,
    macro_f1: f64,
    micro_f1: f64,
    weighted_f1: f64,
    per_class: &'a BTreeMap<String, crate::training::confusion::ClassMetrics>,
    confusion: BTreeMap<String, BTreeMap<String, usize>>,
    total_examples: usize,
    correct_examples: usize,
}

fn run_classification(
    args: EvalClassificationArgs,
    ctx: &mut CliContext,
) -> CliResult<CliExitCode> {
    let mut opts =
        ClassificationEvalOptions::new().with_merge_hyphen_prefix(args.merge_hyphen_prefix);
    for raw in &args.remap {
        let Some((from, to)) = raw.split_once('=') else {
            return Err(CliError::usage(format!(
                "invalid --remap '{raw}'; expected 'from=to'"
            )));
        };
        let from = from.trim();
        let to = to.trim();
        if from.is_empty() || to.is_empty() {
            return Err(CliError::usage(format!(
                "invalid --remap '{raw}'; source and target labels must be non-empty"
            )));
        }
        opts = opts.with_remap(from, to);
    }

    let gold = read_non_empty_lines(&args.gold, "read gold labels")?;
    let pred = read_non_empty_lines(&args.predicted, "read predicted labels")?;
    let report = evaluate_classification_with_options(&gold, &pred, &opts)?;

    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            let payload = ClassificationJsonOutput {
                accuracy: report.accuracy,
                macro_f1: report.macro_f1,
                micro_f1: report.micro_f1,
                weighted_f1: report.weighted_f1,
                per_class: &report.per_class,
                confusion: confusion_to_nested_map(&report.confusion),
                total_examples: report.total_examples,
                correct_examples: report.correct_examples,
            };
            write_json_output(args.output.as_deref(), &payload, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

fn read_mwt_expansions(path: &Path, label: &str) -> CliResult<Vec<Vec<String>>> {
    let raw = read_file_utf8(path, label)?;
    let mut rows = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let words: Vec<String> = trimmed
            .split_whitespace()
            .map(ToString::to_string)
            .collect();
        rows.push(words);
    }
    Ok(rows)
}

fn run_mwt(args: EvalMwtArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let gold = read_mwt_expansions(&args.gold, "read gold MWT expansions")?;
    let pred = read_mwt_expansions(&args.predicted, "read predicted MWT expansions")?;
    let report = evaluate_mwt(&gold, &pred)?;

    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &report, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

fn extract_conllu_lemmas(path: &Path) -> CliResult<Vec<String>> {
    let doc = CoNLL::conll2doc_file(path)?;
    let mut lemmas = Vec::new();
    for sent in doc.sentences() {
        for word in sent.words() {
            lemmas.push(word.lemma().unwrap_or("_").to_string());
        }
    }
    Ok(lemmas)
}

fn run_lemma(args: EvalLemmaArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let opts = LemmaEvalOptions::new()
        .with_ignore_gold_underscore(args.ignore_underscore)
        .with_case_sensitive(!args.case_insensitive);

    let (gold, pred) = match args.input_format {
        LemmaInputFormatArg::Lines => (
            read_non_empty_lines(&args.gold, "read gold lemmas")?,
            read_non_empty_lines(&args.predicted, "read predicted lemmas")?,
        ),
        LemmaInputFormatArg::Conllu => (
            extract_conllu_lemmas(&args.gold)?,
            extract_conllu_lemmas(&args.predicted)?,
        ),
    };

    let report = evaluate_lemma_with_options(&gold, &pred, &opts)?;
    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &report, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

fn read_morphseg_file(path: &Path, delimiter: &str, label: &str) -> CliResult<Vec<Vec<String>>> {
    if delimiter.is_empty() {
        return Err(CliError::usage("--delimiter must not be empty"));
    }
    let raw = read_file_utf8(path, label)?;
    let mut rows = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let segs: Vec<String> = trimmed
            .split(delimiter)
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(ToString::to_string)
            .collect();
        rows.push(segs);
    }
    Ok(rows)
}

fn run_morphseg(args: EvalMorphsegArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let gold = read_morphseg_file(&args.gold, &args.delimiter, "read gold morphseg")?;
    let pred = read_morphseg_file(&args.predicted, &args.delimiter, "read predicted morphseg")?;
    let report = evaluate_morphseg(&gold, &pred)?;

    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &report, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

fn run_coref(args: EvalCorefArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let agg = match args.aggregation {
        CorefAggArg::Micro => CorefAggregationMode::Micro,
        CorefAggArg::MacroDocument => CorefAggregationMode::MacroDocument,
    };
    let opts = CorefEvalOptions::new()
        .with_aggregation(agg)
        .with_include_singletons(args.include_singletons);

    let effective_format = match args.input_format {
        Some(explicit) => explicit,
        None => {
            if args.gold.extension().and_then(|e| e.to_str()) == Some("json") {
                CorefInputFormatArg::Json
            } else {
                CorefInputFormatArg::Conllu
            }
        }
    };

    let report = match effective_format {
        CorefInputFormatArg::Conllu => {
            let gold_doc = CoNLL::conll2doc_file(&args.gold)?;
            let pred_doc = CoNLL::conll2doc_file(&args.predicted)?;
            evaluate_coref_documents_with_options(&[gold_doc], &[pred_doc], &opts)?
        }
        CorefInputFormatArg::Json => {
            let gold_raw = read_file_utf8(&args.gold, "read gold coref clusters")?;
            let pred_raw = read_file_utf8(&args.predicted, "read predicted coref clusters")?;
            let gold_docs: Vec<Vec<Vec<CorefSpanKey>>> = crate::serde::from_json_str(&gold_raw)?;
            let pred_docs: Vec<Vec<Vec<CorefSpanKey>>> = crate::serde::from_json_str(&pred_raw)?;
            evaluate_coref_clusters_with_options(&gold_docs, &pred_docs, &opts)?
        }
    };

    match args.format {
        TextJsonFormat::Text => {
            let mut summary = report.format_summary();
            if !summary.ends_with('\n') {
                summary.push('\n');
            }
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &report, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

#[derive(Debug, Serialize)]
struct ConfusionJsonOutput {
    accuracy: f64,
    macro_f1: f64,
    micro_f1: f64,
    weighted_f1: f64,
    per_class: BTreeMap<String, crate::training::confusion::ClassMetrics>,
    top_confusions: Vec<crate::training::confusion::ConfusionEntry>,
    matrix: BTreeMap<String, BTreeMap<String, usize>>,
}

fn run_confusion(args: EvalConfusionArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let gold = read_non_empty_lines(&args.gold, "read gold labels")?;
    let pred = read_non_empty_lines(&args.predicted, "read predicted labels")?;
    let matrix = ConfusionMatrix::from_pairs(&gold, &pred)?;

    let fmt_opts = ConfusionFormatOptions::new()
        .with_hide_zeroes(args.hide_zeroes)
        .with_hide_blank(args.hide_blank)
        .with_transpose(args.transpose);

    let top_n = args.top.unwrap_or(10);
    let top_confusions = matrix.top_confusions(top_n);

    match args.format {
        TextJsonFormat::Text => {
            let mut out = matrix.format_confusion(&fmt_opts);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&format!(
                "Accuracy: {:.4}  Macro-F1: {:.4}  Micro-F1: {:.4}  Weighted-F1: {:.4}\n",
                matrix.accuracy(),
                matrix.macro_f1(),
                matrix.micro_f1(),
                matrix.weighted_f1()
            ));
            if !top_confusions.is_empty() {
                out.push_str("Top confusions:\n");
                for entry in &top_confusions {
                    out.push_str(&format!(
                        "  {} -> {}: {}\n",
                        entry.gold, entry.predicted, entry.count
                    ));
                }
            }
            write_output_text(args.output.as_deref(), &out, ctx)?;
        }
        TextJsonFormat::Json => {
            let payload = ConfusionJsonOutput {
                accuracy: matrix.accuracy(),
                macro_f1: matrix.macro_f1(),
                micro_f1: matrix.micro_f1(),
                weighted_f1: matrix.weighted_f1(),
                per_class: matrix.per_class_metrics(),
                top_confusions,
                matrix: confusion_to_nested_map(&matrix),
            };
            write_json_output(args.output.as_deref(), &payload, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::run_cli_with_context;
    use crate::cli::tests::make_test_context;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static EVAL_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = EVAL_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-cli-eval-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn write(&self, name: &str, content: &str) -> PathBuf {
            let p = self.path.join(name);
            fs::write(&p, content).unwrap();
            p
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn eval_all_nine_subcommands_succeed_and_e512_returns_runtime_error() {
        let dir = TempDir::new("all9");

        // 1. conll18
        let conllu = "# text = Cats run.\n1\tCats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n2\trun\trun\tVERB\tVBP\t_\t0\troot\t_\t_\n\n";
        let g_conll = dir.write("gold.conllu", conllu);
        let p_conll = dir.write("pred.conllu", conllu);
        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "conll18",
                g_conll.to_str().unwrap(),
                p_conll.to_str().unwrap(),
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        let val: serde_json::Value = serde_json::from_str(&out.as_string()).unwrap();
        assert_eq!(val["metrics"]["LAS"]["f1"], 1.0);

        // 2. evalb with --stats
        let ptb = "(ROOT (S (NP (DT The) (NN cat)) (VP (VBD sat))))\n";
        let g_ptb = dir.write("gold.mrg", ptb);
        let p_ptb = dir.write("pred.mrg", ptb);
        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "evalb",
                g_ptb.to_str().unwrap(),
                p_ptb.to_str().unwrap(),
                "--stats",
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("gold_stats"));

        // 3. ner (tags)
        let g_ner = dir.write("gold.ner", "B-PER\nE-PER\nO\n");
        let p_ner = dir.write("pred.ner", "B-PER\nE-PER\nO\n");
        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "ner",
                g_ner.to_str().unwrap(),
                p_ner.to_str().unwrap(),
                "--input-format",
                "tags",
                "--by-token",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("PER"));

        // 4. classification
        let g_cls = dir.write("gold.cls", "pos\nneg\npos\n");
        let p_cls = dir.write("pred.cls", "pos\npos\npos\n");
        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "classification",
                g_cls.to_str().unwrap(),
                p_cls.to_str().unwrap(),
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("weighted_f1"));

        // 5. mwt
        let g_mwt = dir.write("gold.mwt", "de le\na le\n");
        let p_mwt = dir.write("pred.mwt", "de le\na le\n");
        let (mut ctx, _out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "mwt",
                g_mwt.to_str().unwrap(),
                p_mwt.to_str().unwrap(),
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());

        // 6. lemma
        let g_lem = dir.write("gold.lem", "cat\nrun\n");
        let p_lem = dir.write("pred.lem", "cat\nrun\n");
        let (mut ctx, _out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "lemma",
                g_lem.to_str().unwrap(),
                p_lem.to_str().unwrap(),
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());

        // 7. morphseg
        let g_ms = dir.write("gold.ms", "un+happy+ness\ncat+s\n");
        let p_ms = dir.write("pred.ms", "un+happy+ness\ncat+s\n");
        let (mut ctx, _out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "morphseg",
                g_ms.to_str().unwrap(),
                p_ms.to_str().unwrap(),
                "--delimiter",
                "+",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());

        // 8. coref (json clusters)
        let clusters = r#"[[[{"sentence":0,"start":0,"end":1,"is_empty":false},{"sentence":0,"start":3,"end":4,"is_empty":false}]]]"#;
        let g_coref = dir.write("gold_coref.json", clusters);
        let p_coref = dir.write("pred_coref.json", clusters);
        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "coref",
                g_coref.to_str().unwrap(),
                p_coref.to_str().unwrap(),
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        let val: serde_json::Value = serde_json::from_str(&out.as_string()).unwrap();
        assert_eq!(val["conll_f1"], 1.0);

        // 9. confusion
        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "confusion",
                g_cls.to_str().unwrap(),
                p_cls.to_str().unwrap(),
                "--hide-zeroes",
                "--top",
                "5",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("Accuracy:"));

        // Error boundary: length mismatch -> E512 -> exit code 1
        let short_cls = dir.write("short.cls", "pos\n");
        let (mut ctx, _out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "eval",
                "classification",
                g_cls.to_str().unwrap(),
                short_cls.to_str().unwrap(),
                "--error-format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::RuntimeError);
        let err_json: serde_json::Value = serde_json::from_str(&err.as_string()).unwrap();
        assert_eq!(err_json["code"], "E512");
    }
}
