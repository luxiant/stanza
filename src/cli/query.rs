//! Pattern query, graph/tree rewriting, and UD enhancement subcommands (`stanza-resf query`) (`DQ-245`).

// DD:DQ-245 — Exposes all six layer-7 stanza-query engines (tokensregex, semgrex, ssurgeon, tregex, tsurgeon, enhance).

use std::fs;
use std::path::Path;

use serde::Serialize;

use crate::query::{
    GraphViewMode, SemgrexMatcher, SemgrexOptions, SsurgeonOptions, SsurgeonRuleSet,
    SsurgeonRuleSpec, TokensRegexMatcher, TokensRegexOptions, TregexMatcher, TregexOptions,
    TsurgeonOptions, TsurgeonRuleSpec, TsurgeonScript, UdEnhancer, UdEnhancerOptions,
};
use crate::{CoNLL, StanzaError, Tree};

use super::CliContext;
use super::args::{
    EnhanceArgs, GraphModeArg, QueryArgs, QuerySubcommand, RewriteOutputFormat, SemgrexArgs,
    SsurgeonArgs, TextJsonFormat, TokensRegexArgs, TreeInputFormat, TregexArgs, TsurgeonArgs,
    TsurgeonOutputFormat,
};
use super::error::{CliError, CliExitCode, CliResult};
use super::io::{read_input_text, write_json_output, write_output_text};

impl From<GraphModeArg> for GraphViewMode {
    fn from(value: GraphModeArg) -> Self {
        match value {
            GraphModeArg::Auto => Self::Auto,
            GraphModeArg::Basic => Self::Basic,
            GraphModeArg::Enhanced => Self::Enhanced,
        }
    }
}

pub(crate) fn run_query(args: QueryArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    match args.engine {
        QuerySubcommand::Tokensregex(cmd) => run_tokensregex(cmd, ctx),
        QuerySubcommand::Semgrex(cmd) => run_semgrex(cmd, ctx),
        QuerySubcommand::Ssurgeon(cmd) => run_ssurgeon(cmd, ctx),
        QuerySubcommand::Tregex(cmd) => run_tregex(cmd, ctx),
        QuerySubcommand::Tsurgeon(cmd) => run_tsurgeon(cmd, ctx),
        QuerySubcommand::Enhance(cmd) => run_enhance(cmd, ctx),
    }
}

fn load_patterns(inline: &[String], file: Option<&Path>) -> CliResult<Vec<String>> {
    let mut patterns = inline.to_vec();
    if let Some(path) = file {
        let raw = fs::read_to_string(path)
            .map_err(|err| StanzaError::io("read pattern file", Some(path.to_path_buf()), err))?;
        for line in raw.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                patterns.push(trimmed.to_string());
            }
        }
    }
    if patterns.is_empty() {
        return Err(CliError::usage(
            "at least one --pattern or --pattern-file entry is required",
        ));
    }
    Ok(patterns)
}

fn run_tokensregex(args: TokensRegexArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let patterns = load_patterns(&args.patterns, args.pattern_file.as_deref())?;
    let mut opts = TokensRegexOptions::new()
        .with_case_insensitive(args.case_insensitive)
        .with_filter(args.filter);
    if let Some(steps) = args.max_steps {
        opts = opts.with_max_steps(steps);
    }

    let matcher = TokensRegexMatcher::compile_all_with_options(&patterns, opts)?;
    let raw = read_input_text(args.input.as_deref(), ctx)?;
    let doc = CoNLL::conll2doc(&raw)?;
    let result = matcher.process_doc(&doc)?;

    match args.format {
        TextJsonFormat::Text => {
            let mut out = format!(
                "TokensRegex: {} matches across {} sentences\n",
                result.total_matches(),
                result.matched_sentence_count()
            );
            for sent in result.sentences() {
                for m in sent.matches() {
                    out.push_str(&format!(
                        "sent={} pattern={} span=[{},{}) text={}\n",
                        m.sentence_index(),
                        m.pattern_index(),
                        m.begin(),
                        m.end(),
                        m.text()
                    ));
                }
            }
            write_output_text(args.output.as_deref(), &out, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &result, ctx)?;
        }
    }

    Ok(CliExitCode::Success)
}

fn run_semgrex(args: SemgrexArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let patterns = load_patterns(&args.patterns, args.pattern_file.as_deref())?;
    let mut opts = SemgrexOptions::new()
        .with_graph_mode(GraphViewMode::from(args.graph_mode))
        .with_case_insensitive(args.case_insensitive)
        .with_dedup_by_match_node(!args.no_dedup);
    if let Some(steps) = args.max_steps {
        opts = opts.with_max_steps(steps);
    }

    let matcher = SemgrexMatcher::compile_all_with_options(&patterns, opts)?;
    let raw = read_input_text(args.input.as_deref(), ctx)?;
    let doc = CoNLL::conll2doc(&raw)?;
    let result = matcher.process_doc(&doc)?;

    match args.format {
        TextJsonFormat::Text => {
            let mut out = format!(
                "Semgrex: {} matches across {} sentences\n",
                result.total_matches(),
                result.matched_sentence_count()
            );
            for sent in result.sentences() {
                for pat in sent.patterns() {
                    for m in pat.matches() {
                        out.push_str(&format!(
                            "sent={} pattern={} node={} text={}\n",
                            m.sentence_index(),
                            m.pattern_index(),
                            m.match_word_id(),
                            m.match_text()
                        ));
                    }
                }
            }
            write_output_text(args.output.as_deref(), &out, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &result, ctx)?;
        }
    }

    Ok(CliExitCode::Success)
}

#[derive(Debug, Serialize)]
struct SsurgeonJsonOutput<'a> {
    changed_sentences: usize,
    total_edits_applied: usize,
    reports: &'a [crate::query::SsurgeonSentenceReport],
    conllu: String,
}

fn run_ssurgeon(args: SsurgeonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let mut opts = SsurgeonOptions::new()
        .with_graph_mode(GraphViewMode::from(args.graph_mode))
        .with_validate_after_edit(args.validate)
        .with_add_missing_text(args.add_missing_text);
    if let Some(iters) = args.max_iterations {
        opts = opts.with_max_iterations(iters);
    }
    if let Some(steps) = args.max_steps {
        opts = opts.with_max_semgrex_steps(steps);
    }

    let ruleset = if let Some(script_path) = &args.script {
        let script = fs::read_to_string(script_path).map_err(|err| {
            StanzaError::io("read ssurgeon script", Some(script_path.clone()), err)
        })?;
        SsurgeonRuleSet::compile_script(&script, opts)?
    } else if let Some(rule_path) = &args.rule_file {
        let raw = fs::read_to_string(rule_path)
            .map_err(|err| StanzaError::io("read ssurgeon rules", Some(rule_path.clone()), err))?;
        let specs: Vec<SsurgeonRuleSpec> =
            if rule_path.extension().and_then(|e| e.to_str()) == Some("toml") {
                #[derive(serde::Deserialize)]
                struct TomlRuleFile {
                    rules: Vec<SsurgeonRuleSpec>,
                }
                crate::serde::from_toml_str::<TomlRuleFile>(&raw)?.rules
            } else {
                crate::serde::from_json_str(&raw)?
            };
        SsurgeonRuleSet::compile_all_with_options(&specs, opts)?
    } else if let Some(pattern) = &args.pattern {
        if args.edits.is_empty() {
            return Err(CliError::usage(
                "ssurgeon --pattern requires at least one --edit operation",
            ));
        }
        let spec = SsurgeonRuleSpec::new(pattern, args.edits.clone());
        SsurgeonRuleSet::compile_all_with_options(&[spec], opts)?
    } else {
        return Err(CliError::usage(
            "ssurgeon requires --script, --rule-file, or --pattern with --edit",
        ));
    };

    let raw = read_input_text(args.input.as_deref(), ctx)?;
    let doc = CoNLL::conll2doc(&raw)?;
    let result = ruleset.apply_doc(&doc)?;

    match args.format {
        RewriteOutputFormat::Conllu => {
            let rendered = CoNLL::doc2conll_text(result.document());
            write_output_text(args.output.as_deref(), &rendered, ctx)?;
        }
        RewriteOutputFormat::Text => {
            let summary = format!(
                "Ssurgeon: changed_sentences={} total_edits_applied={}\n",
                result.changed_sentence_count(),
                result.total_edits_applied()
            );
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        RewriteOutputFormat::Json => {
            let payload = SsurgeonJsonOutput {
                changed_sentences: result.changed_sentence_count(),
                total_edits_applied: result.total_edits_applied(),
                reports: result.reports(),
                conllu: CoNLL::doc2conll_text(result.document()),
            };
            write_json_output(args.output.as_deref(), &payload, ctx)?;
        }
    }

    Ok(CliExitCode::Success)
}

fn load_trees_from_input(raw: &str, format: TreeInputFormat) -> CliResult<Vec<Tree>> {
    match format {
        TreeInputFormat::Ptb => Ok(Tree::parse_ptb_list(raw)?),
        TreeInputFormat::Conllu => {
            let doc = CoNLL::conll2doc(raw)?;
            let mut trees = Vec::new();
            for (idx, sent) in doc.sentences().iter().enumerate() {
                let Some(tree) = sent.constituency() else {
                    return Err(CliError::Runtime(StanzaError::query_exec(
                        "tregex",
                        format!("sentence {idx} has no constituency tree in CoNLL-U input"),
                    )));
                };
                trees.push(tree.clone());
            }
            Ok(trees)
        }
    }
}

fn run_tregex(args: TregexArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let patterns = load_patterns(&args.patterns, args.pattern_file.as_deref())?;
    let mut opts = TregexOptions::new().with_dedup_by_match_node(!args.no_dedup);
    if let Some(steps) = args.max_steps {
        opts = opts.with_max_steps(steps);
    }

    let matcher = TregexMatcher::compile_all_with_options(&patterns, opts)?;
    let raw = read_input_text(args.input.as_deref(), ctx)?;
    let trees = load_trees_from_input(&raw, args.input_format)?;

    let mut all_matches = Vec::with_capacity(trees.len());
    let mut total_matches = 0usize;
    for tree in &trees {
        let per_pat = matcher.find_tree(tree)?;
        for ms in &per_pat {
            total_matches += ms.len();
        }
        all_matches.push(per_pat);
    }

    match args.format {
        TextJsonFormat::Text => {
            let mut out = format!(
                "Tregex: {} matches across {} trees\n",
                total_matches,
                trees.len()
            );
            for (tree_idx, per_pat) in all_matches.iter().enumerate() {
                for (pat_idx, matches) in per_pat.iter().enumerate() {
                    for m in matches {
                        out.push_str(&format!(
                            "tree={} pattern={} label={} subtree={}\n",
                            tree_idx, pat_idx, m.matched_node.label, m.matched_node.ptb
                        ));
                    }
                }
            }
            write_output_text(args.output.as_deref(), &out, ctx)?;
        }
        TextJsonFormat::Json => {
            write_json_output(args.output.as_deref(), &all_matches, ctx)?;
        }
    }

    Ok(CliExitCode::Success)
}

#[derive(Debug, Serialize)]
struct TsurgeonJsonTrees<'a> {
    trees: Vec<Option<String>>,
    reports: &'a [crate::query::TsurgeonTreeReport],
}

fn run_tsurgeon(args: TsurgeonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let mut opts = TsurgeonOptions::new();
    if let Some(iters) = args.max_iterations {
        opts = opts.with_max_iterations(iters);
    }
    if let Some(steps) = args.max_steps {
        opts = opts.with_max_tregex_steps(steps);
    }

    let script = if let Some(script_path) = &args.script {
        let text = fs::read_to_string(script_path).map_err(|err| {
            StanzaError::io("read tsurgeon script", Some(script_path.clone()), err)
        })?;
        TsurgeonScript::parse_with_options(&text, opts)?
    } else if let Some(pattern) = &args.pattern {
        if args.ops.is_empty() {
            return Err(CliError::usage(
                "tsurgeon --pattern requires at least one --op operation",
            ));
        }
        let rule_spec = TsurgeonRuleSpec::new(pattern, args.ops.clone());
        TsurgeonScript::compile_all_with_options(&[rule_spec], opts)?
    } else {
        return Err(CliError::usage(
            "tsurgeon requires --script or --pattern with --op",
        ));
    };

    let raw = read_input_text(args.input.as_deref(), ctx)?;
    match args.input_format {
        TreeInputFormat::Ptb => {
            let trees = Tree::parse_ptb_list(&raw)?;
            let (updated, reports) = script.apply_trees(&trees)?;
            match args.format {
                TsurgeonOutputFormat::Ptb => {
                    let mut out = String::new();
                    for tree in updated.into_iter().flatten() {
                        out.push_str(&tree.to_ptb_string());
                        out.push('\n');
                    }
                    write_output_text(args.output.as_deref(), &out, ctx)?;
                }
                TsurgeonOutputFormat::Conllu => {
                    return Err(CliError::usage(
                        "'--format conllu' requires '--input-format conllu' for tsurgeon",
                    ));
                }
                TsurgeonOutputFormat::Text => {
                    let changed = reports.iter().filter(|r| r.changed).count();
                    let summary = format!(
                        "Tsurgeon: processed_trees={} changed_trees={}\n",
                        reports.len(),
                        changed
                    );
                    write_output_text(args.output.as_deref(), &summary, ctx)?;
                }
                TsurgeonOutputFormat::Json => {
                    let ptb_strings: Vec<Option<String>> = updated
                        .iter()
                        .map(|opt| opt.as_ref().map(Tree::to_ptb_string))
                        .collect();
                    let payload = TsurgeonJsonTrees {
                        trees: ptb_strings,
                        reports: &reports,
                    };
                    write_json_output(args.output.as_deref(), &payload, ctx)?;
                }
            }
        }
        TreeInputFormat::Conllu => {
            let mut doc = CoNLL::conll2doc(&raw)?;
            let result = script.apply_doc(&mut doc)?;
            match args.format {
                TsurgeonOutputFormat::Conllu => {
                    let rendered = CoNLL::doc2conll_text(&doc);
                    write_output_text(args.output.as_deref(), &rendered, ctx)?;
                }
                TsurgeonOutputFormat::Ptb => {
                    let mut out = String::new();
                    for sent in doc.sentences() {
                        if let Some(tree) = sent.constituency() {
                            out.push_str(&tree.to_ptb_string());
                            out.push('\n');
                        }
                    }
                    write_output_text(args.output.as_deref(), &out, ctx)?;
                }
                TsurgeonOutputFormat::Text => {
                    let summary = format!(
                        "Tsurgeon: changed_trees={} total_operations_applied={}\n",
                        result.total_trees_changed, result.total_operations_applied
                    );
                    write_output_text(args.output.as_deref(), &summary, ctx)?;
                }
                TsurgeonOutputFormat::Json => {
                    write_json_output(args.output.as_deref(), &result, ctx)?;
                }
            }
        }
    }

    Ok(CliExitCode::Success)
}

#[derive(Debug, Serialize)]
struct EnhanceJsonOutput<'a> {
    changed_sentences: usize,
    skipped_sentences: usize,
    total_added_edges: usize,
    total_empty_nodes_created: usize,
    reports: &'a [crate::query::UdEnhancerSentenceReport],
    conllu: String,
}

fn run_enhance(args: EnhanceArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    let options = UdEnhancerOptions::new()
        .with_language(&args.lang)
        .with_strict_language(args.strict_language)
        .with_overwrite_existing(args.overwrite)
        .with_keep_existing_empty_nodes(args.keep_empty)
        .with_validate_after_enhance(args.validate)
        .with_copy_basic_deps(!args.no_copy_basic)
        .with_enhance_gapping(!args.no_gapping)
        .with_enhance_conj_propagation(!args.no_conj)
        .with_enhance_xcomp_subject(!args.no_xcomp)
        .with_enhance_relcl(!args.no_relcl)
        .with_enhance_lexicalization(!args.no_lexicalize);

    let enhancer = UdEnhancer::with_options(options)?;
    let raw = read_input_text(args.input.as_deref(), ctx)?;
    let doc = CoNLL::conll2doc(&raw)?;
    let result = enhancer.enhance_doc(&doc)?;

    match args.format {
        RewriteOutputFormat::Conllu => {
            let rendered = CoNLL::doc2conll_text(result.document());
            write_output_text(args.output.as_deref(), &rendered, ctx)?;
        }
        RewriteOutputFormat::Text => {
            let summary = format!(
                "UdEnhancer: changed={} skipped={} added_edges={} empty_nodes={}\n",
                result.changed_sentence_count(),
                result.skipped_sentence_count(),
                result.total_added_edges(),
                result.total_empty_nodes_created()
            );
            write_output_text(args.output.as_deref(), &summary, ctx)?;
        }
        RewriteOutputFormat::Json => {
            let payload = EnhanceJsonOutput {
                changed_sentences: result.changed_sentence_count(),
                skipped_sentences: result.skipped_sentence_count(),
                total_added_edges: result.total_added_edges(),
                total_empty_nodes_created: result.total_empty_nodes_created(),
                reports: result.reports(),
                conllu: CoNLL::doc2conll_text(result.document()),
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

    const SAMPLE_CONLLU: &str = "# text = Alice saw Bob and Carol.\n\
1\tAlice\tAlice\tPROPN\tNNP\t_\t2\tnsubj\t_\t_\n\
2\tsaw\tsee\tVERB\tVBD\t_\t0\troot\t_\t_\n\
3\tBob\tBob\tPROPN\tNNP\t_\t2\tobj\t_\t_\n\
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t_\t_\n\
5\tCarol\tCarol\tPROPN\tNNP\t_\t3\tconj\t_\t_\n\
6\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n";

    #[test]
    fn query_all_six_engines_succeed() {
        // 1. tokensregex
        let (mut ctx, out, err) = make_test_context(SAMPLE_CONLLU);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "query",
                "tokensregex",
                "-p",
                "[{upos:PROPN}]",
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("Alice"));

        // 2. semgrex
        let (mut ctx, out, err) = make_test_context(SAMPLE_CONLLU);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "query",
                "semgrex",
                "-p",
                "{upos:VERB} >nsubj {}=subj",
                "--graph-mode",
                "basic",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("saw"));

        // 3. ssurgeon
        let (mut ctx, out, err) = make_test_context(SAMPLE_CONLLU);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "query",
                "ssurgeon",
                "-p",
                "{word:Alice}=a",
                "-e",
                "editNode -node a -upos NOUN",
                "--format",
                "conllu",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("1\tAlice\tAlice\tNOUN"));

        // 4. tregex
        let ptb = "(ROOT (S (NP (DT The) (NN cat)) (VP (VBD sat))))\n";
        let (mut ctx, out, err) = make_test_context(ptb);
        let code = run_cli_with_context(
            ["stanza-resf", "query", "tregex", "-p", "NP < NN"],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("(NP (DT The) (NN cat))"));

        // 5. tsurgeon
        let (mut ctx, out, err) = make_test_context(ptb);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "query",
                "tsurgeon",
                "-p",
                "NN=n",
                "--op",
                "relabel n NNS",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("(NNS cat)"));

        // 6. enhance
        let (mut ctx, out, err) = make_test_context(SAMPLE_CONLLU);
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "query",
                "enhance",
                "--lang",
                "en",
                "--validate",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        assert!(out.as_string().contains("conj:and"));
    }

    #[test]
    fn query_missing_pattern_returns_usage_error() {
        let (mut ctx, _out, _err) = make_test_context(SAMPLE_CONLLU);
        let code = run_cli_with_context(["stanza-resf", "query", "tokensregex"], &mut ctx);
        assert_eq!(code, CliExitCode::UsageError);
    }
}
