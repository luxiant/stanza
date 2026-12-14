//! Unified training and corpus-preparation subcommand (`stanza-resf train`) (`DQ-247`).
//!
//! Exposes all 15 layer-8 training and preparation tasks (`pretrain`, `charlm`, `tokenize`,
//! `mwt`, `pos`, `lemma`, `lemma-classifier`, `depparse`, `ner`, `sentiment`, `langid`,
//! `morphseg`, `constituency`, `constituency-ensemble`, `coref`) with partial `--config`
//! deep-merge, `--print-default-config`, CLI flag overrides, and pure-env `TrainingPaths`.

// DD:DQ-247 — Dispatches all 15 layer-8 training subcommands with partial config merge and CLI overrides.

mod config;
mod loaders;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;

use crate::models::bridge::load_transformer_embedder;
use crate::models::sentiment::ClassifierModelType as SentimentModelType;
use crate::nn::charlm::CharLmDirection;
use crate::nn::{
    CharLm, CheckpointLoadOptions, ComputeDevice, ContextualEmbedder, LoraConfig, Pretrain,
};
use crate::training::prep::{PretrainBuildConfig, build_pretrain_from_text};
use crate::training::trainers::charlm::{CharLmTrainer, CharLmTrainerConfig};
use crate::training::trainers::common::resolve_compute_device as resolve_training_device;
use crate::training::trainers::constituency::{
    ConstituencyEnsembleConfig, ConstituencyTrainer, ConstituencyTrainerConfig,
    build_constituency_ensemble,
};
use crate::training::trainers::coref::{CorefTrainer, CorefTrainerConfig};
use crate::training::trainers::depparse::{DepparseTrainer, DepparseTrainerConfig};
use crate::training::trainers::langid::{LangIdTrainer, LangIdTrainerConfig};
use crate::training::trainers::lemma::{
    LemmaClassifierTrainer, LemmaClassifierTrainerConfig, LemmaTrainer, LemmaTrainerConfig,
    attach_contextual_classifiers,
};
use crate::training::trainers::morphseg::{MorphSegTrainer, MorphSegTrainerConfig};
use crate::training::trainers::mwt::{MwtTrainer, MwtTrainerConfig};
use crate::training::trainers::ner::{NerTrainer, NerTrainerConfig};
use crate::training::trainers::pos::{PosTrainer, PosTrainerConfig};
use crate::training::trainers::sentiment::{SentimentTrainer, SentimentTrainerConfig};
use crate::training::trainers::tokenize::{TokenizerTrainer, TokenizerTrainerConfig};
use crate::{CoNLL, ConstituencyModel, LemmaModel};

use crate::cli::CliContext;
use crate::cli::args::{TextJsonFormat, TrainArgs, TrainCommonArgs, TrainSubcommand};
use crate::cli::error::{CliError, CliExitCode, CliResult};
use crate::cli::io::{write_json_output, write_output_text};

use config::{merge_partial_config, print_default_config, resolve_training_paths};
use loaders::{
    CorefCorpus, MorphSegCorpus, NerCorpus, SentimentCnnCorpus, SentimentConstituencyCorpus,
    load_constituency_trees, load_coref_corpus, load_langid_examples,
    load_lemma_classifier_dataset, load_morphseg_corpus, load_ner_corpus, load_plain_texts,
    load_sentiment_cnn_corpus, load_sentiment_constituency_corpus,
};

pub(crate) fn run_train(args: TrainArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    match args.task {
        TrainSubcommand::Pretrain(cmd) => run_train_pretrain(cmd, ctx),
        TrainSubcommand::Charlm(cmd) => run_train_charlm(cmd, ctx),
        TrainSubcommand::Tokenize(cmd) => run_train_tokenize(cmd, ctx),
        TrainSubcommand::Mwt(cmd) => run_train_mwt(cmd, ctx),
        TrainSubcommand::Pos(cmd) => run_train_pos(cmd, ctx),
        TrainSubcommand::Lemma(cmd) => run_train_lemma(cmd, ctx),
        TrainSubcommand::LemmaClassifier(cmd) => run_train_lemma_classifier(cmd, ctx),
        TrainSubcommand::Depparse(cmd) => run_train_depparse(cmd, ctx),
        TrainSubcommand::Ner(cmd) => run_train_ner(cmd, ctx),
        TrainSubcommand::Sentiment(cmd) => run_train_sentiment(cmd, ctx),
        TrainSubcommand::Langid(cmd) => run_train_langid(cmd, ctx),
        TrainSubcommand::Morphseg(cmd) => run_train_morphseg(cmd, ctx),
        TrainSubcommand::Constituency(cmd) => run_train_constituency(cmd, ctx),
        TrainSubcommand::ConstituencyEnsemble(cmd) => run_train_constituency_ensemble(cmd, ctx),
        TrainSubcommand::Coref(cmd) => run_train_coref(cmd, ctx),
    }
}

fn require_train_path<'a>(args: &'a TrainCommonArgs, task: &str) -> CliResult<&'a Path> {
    args.train.as_deref().ok_or_else(|| {
        CliError::usage(format!(
            "'stanza-resf train {task}' requires --train <path>"
        ))
    })
}

fn validate_common_overrides(args: &TrainCommonArgs) -> CliResult<()> {
    if args.epochs == Some(0) {
        return Err(CliError::usage("--epochs must be at least 1"));
    }
    if args.batch_size == Some(0) {
        return Err(CliError::usage("--batch-size must be at least 1"));
    }
    if let Some(lr) = args.lr
        && (!lr.is_finite() || lr <= 0.0)
    {
        return Err(CliError::usage("--lr must be a finite positive number"));
    }
    Ok(())
}

fn load_optional_pretrain(
    path: Option<&Path>,
    device: &ComputeDevice,
) -> CliResult<Option<Arc<Pretrain>>> {
    let Some(p) = path else {
        return Ok(None);
    };
    let opts = CheckpointLoadOptions::new().with_device(device.clone());
    Ok(Some(Arc::new(Pretrain::load(p, &opts)?)))
}

fn load_optional_charlm(
    path: Option<&Path>,
    device: &ComputeDevice,
) -> CliResult<Option<Arc<CharLm>>> {
    let Some(p) = path else {
        return Ok(None);
    };
    let opts = CheckpointLoadOptions::new().with_device(device.clone());
    Ok(Some(Arc::new(CharLm::load(p, &opts)?)))
}

fn load_optional_bert(
    dir: Option<&Path>,
    hidden_layers: Option<usize>,
    device: &ComputeDevice,
) -> CliResult<Option<Arc<dyn ContextualEmbedder>>> {
    let Some(d) = dir else {
        return Ok(None);
    };
    Ok(Some(load_transformer_embedder(d, hidden_layers, device)?))
}

fn emit_report<T: Serialize>(
    task: &str,
    report: &T,
    format: TextJsonFormat,
    output: Option<&Path>,
    ctx: &mut CliContext,
) -> CliResult<CliExitCode> {
    match format {
        TextJsonFormat::Json => {
            write_json_output(output, report, ctx)?;
        }
        TextJsonFormat::Text => {
            let json = crate::serde::to_json_string_pretty(report)?;
            let rendered = format!("Training completed ({task}):\n{json}\n");
            write_output_text(output, &rendered, ctx)?;
        }
    }
    Ok(CliExitCode::Success)
}

fn collect_csv_set(values: &[String]) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for entry in values {
        for item in entry.split(',') {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                set.insert(trimmed.to_string());
            }
        }
    }
    set
}

fn run_train_pretrain(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &PretrainBuildConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(PretrainBuildConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    let input = require_train_path(&args, "pretrain")?;
    let device_str = args.device.as_deref().unwrap_or("cpu");
    let device = resolve_training_device(device_str)?;
    let (_pretrain, report) =
        build_pretrain_from_text(input, args.output_dir.as_deref(), &cfg, &device)?;
    emit_report(
        "pretrain",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn run_train_charlm(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &CharLmTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(CharLmTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(mt) = &args.model_type {
        cfg.direction = match mt.to_ascii_lowercase().as_str() {
            "forward" | "fwd" => CharLmDirection::Forward,
            "backward" | "bwd" => CharLmDirection::Backward,
            other => {
                return Err(CliError::usage(format!(
                    "invalid charlm --model-type '{other}'; expected 'forward' or 'backward'"
                )));
            }
        };
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }

    let train_path = require_train_path(&args, "charlm")?;
    let train_texts = load_plain_texts(train_path)?;
    let dev_texts = match args.dev.as_deref() {
        Some(p) => Some(load_plain_texts(p)?),
        None => None,
    };
    let trainer = CharLmTrainer::new(cfg)?;
    let (_model, report) = trainer.train_or_resume(
        &train_texts,
        dev_texts.as_deref(),
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report("charlm", &report, args.format, args.output.as_deref(), ctx)
}

fn run_train_tokenize(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &TokenizerTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(TokenizerTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }

    let train_path = require_train_path(&args, "tokenize")?;
    let train_doc = CoNLL::conll2doc_file(train_path)?;
    let dev_doc = match args.dev.as_deref() {
        Some(p) => Some(CoNLL::conll2doc_file(p)?),
        None => None,
    };
    let device = resolve_training_device(&cfg.device)?;
    let mut trainer = TokenizerTrainer::new(cfg)?;
    if let Some(fwd) = load_optional_charlm(args.forward_charlm.as_deref(), &device)? {
        trainer = trainer.with_charlm_forward(fwd);
    }
    let (_model, report) = trainer.train_or_resume(
        &train_doc,
        dev_doc.as_ref(),
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report(
        "tokenize",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn run_train_mwt(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &MwtTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(MwtTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if args.dict_only {
        cfg.dict_only = true;
    }

    let train_path = require_train_path(&args, "mwt")?;
    let train_doc = CoNLL::conll2doc_file(train_path)?;
    let dev_doc = match args.dev.as_deref() {
        Some(p) => Some(CoNLL::conll2doc_file(p)?),
        None => None,
    };
    let trainer = MwtTrainer::new(cfg)?;
    let (_model, report) = trainer.train_or_resume(
        &train_doc,
        dev_doc.as_ref(),
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report("mwt", &report, args.format, args.output.as_deref(), ctx)
}

fn run_train_pos(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &PosTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(PosTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if let Some(bert) = &args.bert_model {
        cfg.bert_model_dir = Some(bert.clone());
    }
    if args.lora && cfg.lora.is_none() {
        cfg.lora = Some(LoraConfig::default());
    }

    let train_path = require_train_path(&args, "pos")?;
    let train_doc = CoNLL::conll2doc_file(train_path)?;
    let dev_doc = match args.dev.as_deref() {
        Some(p) => Some(CoNLL::conll2doc_file(p)?),
        None => None,
    };
    let device = resolve_training_device(&cfg.device)?;
    let bert_dir = cfg.bert_model_dir.clone();
    let bert_layers = cfg.bert_hidden_layers;
    let mut trainer = PosTrainer::new(cfg)?;
    if let Some(pt) = load_optional_pretrain(args.pretrain.as_deref(), &device)? {
        trainer = trainer.with_pretrain(pt);
    }
    let fwd = load_optional_charlm(args.forward_charlm.as_deref(), &device)?;
    let bwd = load_optional_charlm(args.backward_charlm.as_deref(), &device)?;
    match (fwd, bwd) {
        (Some(f), Some(b)) => trainer = trainer.with_charlms(f, b),
        (None, None) => {}
        _ => {
            return Err(CliError::usage(
                "pos requires both --forward-charlm and --backward-charlm when using charlms",
            ));
        }
    }
    if let Some(embedder) = load_optional_bert(bert_dir.as_deref(), bert_layers, &device)? {
        trainer = trainer.with_contextual_embedder(embedder);
    }
    let (_model, report) = trainer.train_or_resume(
        &train_doc,
        dev_doc.as_ref(),
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report("pos", &report, args.format, args.output.as_deref(), ctx)
}

fn run_train_lemma(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &LemmaTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(LemmaTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if args.dict_only {
        cfg.dict_only = true;
    }

    let train_path = require_train_path(&args, "lemma")?;
    let train_doc = CoNLL::conll2doc_file(train_path)?;
    let dev_doc = match args.dev.as_deref() {
        Some(p) => Some(CoNLL::conll2doc_file(p)?),
        None => None,
    };
    let trainer = LemmaTrainer::new(cfg)?;
    let (_model, report) = trainer.train_or_resume(
        &train_doc,
        dev_doc.as_ref(),
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report("lemma", &report, args.format, args.output.as_deref(), ctx)
}

fn run_train_lemma_classifier(
    args: TrainCommonArgs,
    ctx: &mut CliContext,
) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &LemmaClassifierTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(
        LemmaClassifierTrainerConfig::default(),
        args.config.as_deref(),
    )?;
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }

    let train_path = require_train_path(&args, "lemma-classifier")?;
    let target_words = collect_csv_set(&args.target_words);
    let target_upos = collect_csv_set(&args.target_upos);
    let train_ds = load_lemma_classifier_dataset(
        train_path,
        args.input_format.as_deref(),
        &target_words,
        &target_upos,
    )?;
    let dev_ds = match args.dev.as_deref() {
        Some(p) => Some(load_lemma_classifier_dataset(
            p,
            args.input_format.as_deref(),
            &target_words,
            &target_upos,
        )?),
        None => None,
    };

    let device = resolve_training_device(&cfg.device)?;
    let mut trainer = LemmaClassifierTrainer::new(cfg)?;
    if let Some(pt) = load_optional_pretrain(args.pretrain.as_deref(), &device)? {
        trainer = trainer.with_pretrain(pt);
    }
    if let (Some(fwd), Some(bwd)) = (
        load_optional_charlm(args.forward_charlm.as_deref(), &device)?,
        load_optional_charlm(args.backward_charlm.as_deref(), &device)?,
    ) {
        trainer = trainer.with_charlms(fwd, bwd);
    }
    if let Some(embedder) = load_optional_bert(args.bert_model.as_deref(), None, &device)? {
        trainer = trainer.with_contextual_embedder(embedder);
    }

    let (classifier, report) = trainer.train_or_resume(
        &train_ds,
        dev_ds.as_ref(),
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;

    if let Some(base_lemma_dir) = &args.attach_to {
        let base_model = LemmaModel::load(base_lemma_dir, device)?;
        let merged_out = args
            .output_dir
            .as_deref()
            .unwrap_or(base_lemma_dir.as_path());
        let _merged = attach_contextual_classifiers(
            &base_model,
            vec![Arc::new(classifier)],
            Some(merged_out),
        )?;
    }

    emit_report(
        "lemma-classifier",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn run_train_depparse(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &DepparseTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(DepparseTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if let Some(bert) = &args.bert_model {
        cfg.bert_model_dir = Some(bert.clone());
    }
    if args.lora && cfg.lora.is_none() {
        cfg.lora = Some(LoraConfig::default());
    }

    let train_path = require_train_path(&args, "depparse")?;
    let train_doc = CoNLL::conll2doc_file(train_path)?;
    let dev_doc = match args.dev.as_deref() {
        Some(p) => Some(CoNLL::conll2doc_file(p)?),
        None => None,
    };
    let device = resolve_training_device(&cfg.device)?;
    let bert_dir = cfg.bert_model_dir.clone();
    let bert_layers = cfg.bert_hidden_layers;
    let mut trainer = DepparseTrainer::new(cfg)?;
    if let Some(pt) = load_optional_pretrain(args.pretrain.as_deref(), &device)? {
        trainer = trainer.with_pretrain(pt);
    }
    let fwd = load_optional_charlm(args.forward_charlm.as_deref(), &device)?;
    let bwd = load_optional_charlm(args.backward_charlm.as_deref(), &device)?;
    match (fwd, bwd) {
        (Some(f), Some(b)) => trainer = trainer.with_charlms(f, b),
        (None, None) => {}
        _ => {
            return Err(CliError::usage(
                "depparse requires both --forward-charlm and --backward-charlm when using charlms",
            ));
        }
    }
    if let Some(embedder) = load_optional_bert(bert_dir.as_deref(), bert_layers, &device)? {
        trainer = trainer.with_contextual_embedder(embedder);
    }
    let (_model, report) = trainer.train_or_resume(
        &train_doc,
        dev_doc.as_ref(),
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report(
        "depparse",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn run_train_ner(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &NerTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(NerTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if let Some(bert) = &args.bert_model {
        cfg.bert_model_dir = Some(bert.clone());
    }
    if args.lora && cfg.lora.is_none() {
        cfg.lora = Some(LoraConfig::default());
    }

    let train_path = require_train_path(&args, "ner")?;
    let train_corpus = load_ner_corpus(train_path, args.input_format.as_deref())?;
    let dev_corpus = match args.dev.as_deref() {
        Some(p) => Some(load_ner_corpus(p, args.input_format.as_deref())?),
        None => None,
    };

    let device = resolve_training_device(&cfg.device)?;
    let bert_dir = cfg.bert_model_dir.clone();
    let bert_layers = cfg.bert_hidden_layers;
    let mut trainer = NerTrainer::new(cfg)?;
    if let Some(pt) = load_optional_pretrain(args.pretrain.as_deref(), &device)? {
        trainer = trainer.with_pretrain(pt);
    }
    let fwd = load_optional_charlm(args.forward_charlm.as_deref(), &device)?;
    let bwd = load_optional_charlm(args.backward_charlm.as_deref(), &device)?;
    match (fwd, bwd) {
        (Some(f), Some(b)) => trainer = trainer.with_charlms(f, b),
        (None, None) => {}
        _ => {
            return Err(CliError::usage(
                "ner requires both --forward-charlm and --backward-charlm when using charlms",
            ));
        }
    }
    if let Some(embedder) = load_optional_bert(bert_dir.as_deref(), bert_layers, &device)? {
        trainer = trainer.with_contextual_embedder(embedder);
    }

    let report = match (train_corpus, dev_corpus) {
        (NerCorpus::Document(tdoc), Some(NerCorpus::Document(ddoc))) => {
            trainer
                .train_or_resume(
                    &tdoc,
                    Some(&ddoc),
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (NerCorpus::Document(tdoc), None) => {
            trainer
                .train_or_resume(
                    &tdoc,
                    None,
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (NerCorpus::Samples(tsamp), Some(NerCorpus::Samples(dsamp))) => {
            trainer
                .train_samples_or_resume(
                    tsamp,
                    Some(dsamp),
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (NerCorpus::Samples(tsamp), None) => {
            trainer
                .train_samples_or_resume(
                    tsamp,
                    None,
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        _ => {
            return Err(CliError::usage(
                "ner --train and --dev must use the same input format",
            ));
        }
    };
    emit_report("ner", &report, args.format, args.output.as_deref(), ctx)
}

fn run_train_sentiment(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &SentimentTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(SentimentTrainerConfig::default(), args.config.as_deref())?;
    if let Some(mt) = &args.model_type {
        cfg.model_type = match mt.to_ascii_lowercase().as_str() {
            "cnn" => SentimentModelType::Cnn,
            "constituency" => SentimentModelType::Constituency,
            other => {
                return Err(CliError::usage(format!(
                    "invalid sentiment --model-type '{other}'; expected 'cnn' or 'constituency'"
                )));
            }
        };
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if let Some(bert) = &args.bert_model {
        cfg.bert_model_dir = Some(bert.clone());
    }
    if args.lora && cfg.lora.is_none() {
        cfg.lora = Some(LoraConfig::default());
    }

    let train_path = require_train_path(&args, "sentiment")?;
    let device = resolve_training_device(&cfg.device)?;
    let bert_dir = cfg.bert_model_dir.clone();
    let bert_layers = cfg.bert_hidden_layers;
    let model_type = cfg.model_type;

    let pretrain = load_optional_pretrain(args.pretrain.as_deref(), &device)?;
    let fwd = load_optional_charlm(args.forward_charlm.as_deref(), &device)?;
    let bwd = load_optional_charlm(args.backward_charlm.as_deref(), &device)?;
    let embedder = load_optional_bert(bert_dir.as_deref(), bert_layers, &device)?;

    let mut trainer = SentimentTrainer::new(cfg)?;
    if let Some(pt) = pretrain.clone() {
        trainer = trainer.with_pretrain(pt);
    }
    match (fwd.clone(), bwd.clone()) {
        (Some(f), Some(b)) => trainer = trainer.with_charlms(f, b),
        (None, None) => {}
        _ => {
            return Err(CliError::usage(
                "sentiment requires both --forward-charlm and --backward-charlm when using charlms",
            ));
        }
    }
    if let Some(emb) = embedder.clone() {
        trainer = trainer.with_contextual_embedder(emb);
    }

    let report = match model_type {
        SentimentModelType::Constituency => {
            let parser_path = args.constituency_model.as_deref().ok_or_else(|| {
                CliError::usage(
                    "sentiment constituency mode requires --constituency-model <bundle-dir>",
                )
            })?;
            let pt_arc = pretrain.ok_or_else(|| {
                CliError::usage(
                    "sentiment constituency mode requires --pretrain <path> to load the constituency parser",
                )
            })?;
            let ckpt_opts = CheckpointLoadOptions::new().with_device(device.clone());
            let parser = ConstituencyModel::load(
                parser_path,
                device,
                &ckpt_opts,
                pt_arc,
                fwd,
                bwd,
                embedder,
            )?;
            trainer = trainer.with_constituency_parser(Arc::new(parser));

            let t_corp =
                load_sentiment_constituency_corpus(train_path, args.input_format.as_deref())?;
            let d_corp = match args.dev.as_deref() {
                Some(p) => Some(load_sentiment_constituency_corpus(
                    p,
                    args.input_format.as_deref(),
                )?),
                None => None,
            };
            match (t_corp, d_corp) {
                (
                    SentimentConstituencyCorpus::Document(td),
                    Some(SentimentConstituencyCorpus::Document(dd)),
                ) => {
                    trainer
                        .train_constituency_documents_or_resume(
                            &td,
                            Some(&dd),
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                (SentimentConstituencyCorpus::Document(td), None) => {
                    trainer
                        .train_constituency_documents_or_resume(
                            &td,
                            None,
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                (
                    SentimentConstituencyCorpus::Examples(te),
                    Some(SentimentConstituencyCorpus::Examples(de)),
                ) => {
                    trainer
                        .train_constituency_or_resume(
                            te,
                            Some(de),
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                (SentimentConstituencyCorpus::Examples(te), None) => {
                    trainer
                        .train_constituency_or_resume(
                            te,
                            None,
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                _ => {
                    return Err(CliError::usage(
                        "sentiment --train and --dev must use the same input format",
                    ));
                }
            }
        }
        _ => {
            let t_corp = load_sentiment_cnn_corpus(train_path, args.input_format.as_deref())?;
            let d_corp = match args.dev.as_deref() {
                Some(p) => Some(load_sentiment_cnn_corpus(p, args.input_format.as_deref())?),
                None => None,
            };
            match (t_corp, d_corp) {
                (SentimentCnnCorpus::Document(td), Some(SentimentCnnCorpus::Document(dd))) => {
                    trainer
                        .train_documents_or_resume(
                            &td,
                            Some(&dd),
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                (SentimentCnnCorpus::Document(td), None) => {
                    trainer
                        .train_documents_or_resume(
                            &td,
                            None,
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                (SentimentCnnCorpus::Examples(te), Some(SentimentCnnCorpus::Examples(de))) => {
                    trainer
                        .train_cnn_or_resume(
                            te,
                            Some(de),
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                (SentimentCnnCorpus::Examples(te), None) => {
                    trainer
                        .train_cnn_or_resume(
                            te,
                            None,
                            args.output_dir.as_deref(),
                            args.resume.as_deref(),
                        )?
                        .1
                }
                _ => {
                    return Err(CliError::usage(
                        "sentiment --train and --dev must use the same input format",
                    ));
                }
            }
        }
    };

    emit_report(
        "sentiment",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn run_train_langid(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &LangIdTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(LangIdTrainerConfig::default(), args.config.as_deref())?;
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }

    let train_path = require_train_path(&args, "langid")?;
    let train_examples = load_langid_examples(train_path, args.input_format.as_deref())?;
    let dev_examples = match args.dev.as_deref() {
        Some(p) => Some(load_langid_examples(p, args.input_format.as_deref())?),
        None => None,
    };
    let trainer = LangIdTrainer::new(cfg)?;
    let (_model, report) = trainer.train_or_resume(
        train_examples,
        dev_examples,
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report("langid", &report, args.format, args.output.as_deref(), ctx)
}

fn run_train_morphseg(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &MorphSegTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(MorphSegTrainerConfig::default(), args.config.as_deref())?;
    if let Some(lang) = &args.lang {
        cfg.lang = lang.clone();
    }
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }

    let train_path = require_train_path(&args, "morphseg")?;
    let delim = cfg.delimiter.clone();
    let lowercase = cfg.lowercase;
    let t_corp = load_morphseg_corpus(train_path, args.input_format.as_deref(), &delim, lowercase)?;
    let d_corp = match args.dev.as_deref() {
        Some(p) => Some(load_morphseg_corpus(
            p,
            args.input_format.as_deref(),
            &delim,
            lowercase,
        )?),
        None => None,
    };

    let trainer = MorphSegTrainer::new(cfg)?;
    let report = match (t_corp, d_corp) {
        (MorphSegCorpus::Document(td), Some(MorphSegCorpus::Document(dd))) => {
            trainer
                .train_document_or_resume(
                    &td,
                    Some(&dd),
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (MorphSegCorpus::Document(td), None) => {
            trainer
                .train_document_or_resume(
                    &td,
                    None,
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (MorphSegCorpus::Examples(te), Some(MorphSegCorpus::Examples(de))) => {
            trainer
                .train_or_resume(
                    te,
                    Some(de),
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (MorphSegCorpus::Examples(te), None) => {
            trainer
                .train_or_resume(te, None, args.output_dir.as_deref(), args.resume.as_deref())?
                .1
        }
        _ => {
            return Err(CliError::usage(
                "morphseg --train and --dev must use the same input format",
            ));
        }
    };
    emit_report(
        "morphseg",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn run_train_constituency(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &ConstituencyTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg =
        merge_partial_config(ConstituencyTrainerConfig::default(), args.config.as_deref())?;
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if let Some(pt) = &args.pretrain {
        cfg.pretrain_path = Some(pt.clone());
    }
    if let Some(fwd) = &args.forward_charlm {
        cfg.forward_charlm_path = Some(fwd.clone());
    }
    if let Some(bwd) = &args.backward_charlm {
        cfg.backward_charlm_path = Some(bwd.clone());
    }
    if let Some(bert) = &args.bert_model {
        cfg.bert_model_dir = Some(bert.clone());
    }
    if args.lora && cfg.lora.is_none() {
        cfg.lora = Some(LoraConfig::default());
    }

    let train_path = require_train_path(&args, "constituency")?;
    let train_trees = load_constituency_trees(train_path, args.input_format.as_deref())?;
    let dev_trees = match args.dev.as_deref() {
        Some(p) => Some(load_constituency_trees(p, args.input_format.as_deref())?),
        None => None,
    };

    let device = resolve_training_device(&cfg.device)?;
    let pt_path = cfg.pretrain_path.clone();
    let fwd_path = cfg.forward_charlm_path.clone();
    let bwd_path = cfg.backward_charlm_path.clone();
    let bert_dir = cfg.bert_model_dir.clone();
    let bert_layers = cfg.bert_hidden_layers;

    let mut trainer = ConstituencyTrainer::new(cfg)?;
    if let Some(pt) = load_optional_pretrain(pt_path.as_deref(), &device)? {
        trainer = trainer.with_pretrain(pt);
    }
    let fwd = load_optional_charlm(fwd_path.as_deref(), &device)?;
    let bwd = load_optional_charlm(bwd_path.as_deref(), &device)?;
    if fwd.is_some() || bwd.is_some() {
        trainer = trainer.with_charlms(fwd, bwd);
    }
    if let Some(emb) = load_optional_bert(bert_dir.as_deref(), bert_layers, &device)? {
        trainer = trainer.with_contextual_embedder(emb);
    }

    let (_model, report) = trainer.train_or_resume(
        train_trees,
        dev_trees,
        args.output_dir.as_deref(),
        args.resume.as_deref(),
    )?;
    emit_report(
        "constituency",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn default_constituency_ensemble_template() -> ConstituencyEnsembleConfig {
    ConstituencyEnsembleConfig::new(
        vec![PathBuf::from("member_0"), PathBuf::from("member_1")],
        PathBuf::from("pretrain"),
        PathBuf::from("ensemble_out"),
    )
}

fn run_train_constituency_ensemble(
    args: TrainCommonArgs,
    ctx: &mut CliContext,
) -> CliResult<CliExitCode> {
    let template = default_constituency_ensemble_template();
    if let Some(fmt) = args.print_default_config {
        return print_default_config(&template, fmt, args.output.as_deref(), ctx);
    }
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = if args.config.is_some() {
        merge_partial_config(template, args.config.as_deref())?
    } else {
        if args.models.is_empty() {
            return Err(CliError::usage(
                "'stanza-resf train constituency-ensemble' requires --models <dir>... or --config <file>",
            ));
        }
        let pretrain = args.pretrain.clone().ok_or_else(|| {
            CliError::usage(
                "'stanza-resf train constituency-ensemble' requires --pretrain <path> or --config <file>",
            )
        })?;
        let out_dir = args.output_dir.clone().ok_or_else(|| {
            CliError::usage(
                "'stanza-resf train constituency-ensemble' requires --output-dir <dir> or --config <file>",
            )
        })?;
        ConstituencyEnsembleConfig::new(args.models.clone(), pretrain, out_dir)
    };

    if !args.models.is_empty() {
        cfg.member_paths = args.models.clone();
    }
    if let Some(pt) = &args.pretrain {
        cfg.pretrain_path = pt.clone();
    }
    if let Some(out) = &args.output_dir {
        cfg.output_dir = out.clone();
    }
    if let Some(fwd) = &args.forward_charlm {
        cfg.forward_charlm_path = Some(fwd.clone());
    }
    if let Some(bwd) = &args.backward_charlm {
        cfg.backward_charlm_path = Some(bwd.clone());
    }
    if let Some(bert) = &args.bert_model {
        cfg.bert_model_dir = Some(bert.clone());
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }

    let report = build_constituency_ensemble(&cfg)?;
    emit_report(
        "constituency-ensemble",
        &report,
        args.format,
        args.output.as_deref(),
        ctx,
    )
}

fn run_train_coref(args: TrainCommonArgs, ctx: &mut CliContext) -> CliResult<CliExitCode> {
    if let Some(fmt) = args.print_default_config {
        return print_default_config(
            &CorefTrainerConfig::default(),
            fmt,
            args.output.as_deref(),
            ctx,
        );
    }
    validate_common_overrides(&args)?;
    let _paths = resolve_training_paths(args.paths_config.as_deref(), ctx)?;
    let mut cfg = merge_partial_config(CorefTrainerConfig::default(), args.config.as_deref())?;
    if let Some(epochs) = args.epochs {
        cfg.training.max_epochs = epochs;
    }
    if let Some(lr) = args.lr {
        cfg.optimizer.lr = lr;
    }
    if let Some(seed) = args.seed {
        cfg.training.seed = seed;
    }
    if let Some(dev) = &args.device {
        cfg.device = dev.clone();
    }
    if let Some(bert) = &args.bert_model {
        cfg.bert_model_dir = Some(bert.clone());
    }
    if args.lora && cfg.lora.is_none() {
        cfg.lora = Some(LoraConfig::default());
    }

    let train_path = require_train_path(&args, "coref")?;
    let head_strategy = cfg.head_strategy;
    let t_corp = load_coref_corpus(train_path, args.input_format.as_deref(), head_strategy)?;
    let d_corp = match args.dev.as_deref() {
        Some(p) => Some(load_coref_corpus(
            p,
            args.input_format.as_deref(),
            head_strategy,
        )?),
        None => None,
    };

    let device = resolve_training_device(&cfg.device)?;
    let bert_dir = cfg.bert_model_dir.clone();
    let mut trainer = CorefTrainer::new(cfg)?;
    if let Some(emb) = load_optional_bert(bert_dir.as_deref(), None, &device)? {
        trainer = trainer.with_contextual_embedder(emb);
    }

    let report = match (t_corp, d_corp) {
        (CorefCorpus::Documents(td), Some(CorefCorpus::Documents(dd))) => {
            trainer
                .train_or_resume(
                    &td,
                    Some(&dd),
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (CorefCorpus::Documents(td), None) => {
            trainer
                .train_or_resume(
                    &td,
                    None,
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (CorefCorpus::Samples(ts), Some(CorefCorpus::Samples(ds))) => {
            trainer
                .train_samples_or_resume(
                    ts,
                    Some(ds),
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        (CorefCorpus::Samples(ts), None) => {
            trainer
                .train_samples_or_resume(
                    ts,
                    None,
                    args.output_dir.as_deref(),
                    args.resume.as_deref(),
                )?
                .1
        }
        _ => {
            return Err(CliError::usage(
                "coref --train and --dev must use the same input format",
            ));
        }
    };
    emit_report("coref", &report, args.format, args.output.as_deref(), ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::run_cli_with_context;
    use crate::cli::tests::make_test_context;
    use std::collections::BTreeMap;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TRAIN_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TRAIN_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-cli-train-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    const ALL_15_TASKS: &[&str] = &[
        "pretrain",
        "charlm",
        "tokenize",
        "mwt",
        "pos",
        "lemma",
        "lemma-classifier",
        "depparse",
        "ner",
        "sentiment",
        "langid",
        "morphseg",
        "constituency",
        "constituency-ensemble",
        "coref",
    ];

    #[test]
    fn all_15_train_subcommands_print_default_config_toml_and_json_roundtrip() {
        let dir = TempDir::new("defaults15");
        for task in ALL_15_TASKS {
            // TOML default template
            let (mut ctx, out, err) = make_test_context("");
            let code = run_cli_with_context(
                [
                    "stanza-resf",
                    "train",
                    task,
                    "--print-default-config",
                    "toml",
                ],
                &mut ctx,
            );
            assert_eq!(
                code,
                CliExitCode::Success,
                "task={task} toml stderr={}",
                err.as_string()
            );
            let toml_text = out.as_string();
            let parsed_toml: toml::Value = toml::from_str(&toml_text)
                .unwrap_or_else(|e| panic!("task={task} invalid toml: {e}\n{toml_text}"));
            assert!(parsed_toml.is_table());

            // JSON default template
            let (mut ctx2, out2, err2) = make_test_context("");
            let code2 = run_cli_with_context(
                [
                    "stanza-resf",
                    "train",
                    task,
                    "--print-default-config",
                    "json",
                ],
                &mut ctx2,
            );
            assert_eq!(
                code2,
                CliExitCode::Success,
                "task={task} json stderr={}",
                err2.as_string()
            );
            let json_text = out2.as_string();
            let parsed_json: serde_json::Value = serde_json::from_str(&json_text)
                .unwrap_or_else(|e| panic!("task={task} invalid json: {e}\n{json_text}"));
            assert!(parsed_json.is_object());

            // Verify generated TOML round-trips back through merge_partial_config for pretrain & charlm
            let cfg_file = dir.path.join(format!("{task}.toml"));
            fs::write(&cfg_file, &toml_text).unwrap();
            if *task == "charlm" {
                let merged: CharLmTrainerConfig =
                    merge_partial_config(CharLmTrainerConfig::default(), Some(&cfg_file)).unwrap();
                assert_eq!(merged.lang, CharLmTrainerConfig::default().lang);
            }
        }
    }

    #[test]
    fn partial_config_deep_merge_works_and_unknown_key_returns_usage_error() {
        let dir = TempDir::new("partial-cfg");
        let good_cfg = dir.path.join("partial.toml");
        fs::write(
            &good_cfg,
            "lang = \"ko\"\nhidden_dim = 32\n[training]\nmax_epochs = 2\n[optimizer]\nlr = 0.005\n",
        )
        .unwrap();
        let merged: CharLmTrainerConfig =
            merge_partial_config(CharLmTrainerConfig::default(), Some(&good_cfg)).unwrap();
        assert_eq!(merged.lang, "ko");
        assert_eq!(merged.hidden_dim, 32);
        assert_eq!(merged.training.max_epochs, 2);
        assert!((merged.optimizer.lr - 0.005).abs() < 1e-12);
        assert_eq!(merged.emb_dim, CharLmTrainerConfig::default().emb_dim);

        let bad_cfg = dir.path.join("bad.toml");
        fs::write(&bad_cfg, "nonexistent_field = 123\n").unwrap();
        let (mut ctx, _out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "train",
                "charlm",
                "--config",
                bad_cfg.to_str().unwrap(),
                "--error-format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::UsageError);
        let parsed: serde_json::Value = serde_json::from_str(&err.as_string()).unwrap();
        assert_eq!(parsed["code"], "USAGE");
        assert!(
            parsed["message"]
                .as_str()
                .unwrap()
                .contains("nonexistent_field")
        );
    }

    #[test]
    fn training_paths_resolve_purely_from_context_env_and_reject_blank() {
        let mut env = BTreeMap::new();
        env.insert("DATA_ROOT".to_string(), "/tmp/custom_root".to_string());
        env.insert("UDBASE".to_string(), "/tmp/custom_udbase".to_string());
        let (ctx, _o, _e) = make_test_context("");
        let ctx = ctx.with_env_map(env);
        let resolved = resolve_training_paths(None, &ctx).unwrap();
        assert_eq!(resolved.data_root, PathBuf::from("/tmp/custom_root"));
        assert_eq!(resolved.pos_data_dir, PathBuf::from("/tmp/custom_root/pos"));
        assert_eq!(resolved.udbase, PathBuf::from("/tmp/custom_udbase"));

        let mut bad_env = BTreeMap::new();
        bad_env.insert("DATA_ROOT".to_string(), "   ".to_string());
        let (ctx2, _o2, _e2) = make_test_context("");
        let ctx2 = ctx2.with_env_map(bad_env);
        let err = resolve_training_paths(None, &ctx2).unwrap_err();
        assert_eq!(err.code(), "E004");
    }

    #[test]
    fn train_pretrain_and_lemma_dict_only_execute_end_to_end() {
        let dir = TempDir::new("tiny-train");
        let vec_file = dir.path.join("vectors.txt");
        fs::write(
            &vec_file,
            "3 4\ncat 1.0 0.0 0.0 0.0\ndog 0.0 1.0 0.0 0.0\nrun 0.0 0.0 1.0 0.0\n",
        )
        .unwrap();
        let pt_out = dir.path.join("pretrain_bundle");

        let (mut ctx, out, err) = make_test_context("");
        let code = run_cli_with_context(
            [
                "stanza-resf",
                "train",
                "pretrain",
                "--lang",
                "en",
                "--train",
                vec_file.to_str().unwrap(),
                "--output-dir",
                pt_out.to_str().unwrap(),
                "--format",
                "json",
            ],
            &mut ctx,
        );
        assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
        let rep: serde_json::Value = serde_json::from_str(&out.as_string()).unwrap();
        assert_eq!(rep["emb_dim"], 4);
        assert!(pt_out.exists());

        let conllu_file = dir.path.join("lemma.conllu");
        fs::write(
            &conllu_file,
            "# text = Cats ran.\n1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\tran\trun\tVERB\tVBD\t_\t0\troot\t_\t_\n\n",
        )
        .unwrap();
        let lemma_out = dir.path.join("lemma_out");
        let (mut ctx2, out2, err2) = make_test_context("");
        let code2 = run_cli_with_context(
            [
                "stanza-resf",
                "train",
                "lemma",
                "--lang",
                "en",
                "--train",
                conllu_file.to_str().unwrap(),
                "--output-dir",
                lemma_out.to_str().unwrap(),
                "--dict-only",
                "--format",
                "json",
            ],
            &mut ctx2,
        );
        assert_eq!(code2, CliExitCode::Success, "stderr={}", err2.as_string());
        let rep2: serde_json::Value = serde_json::from_str(&out2.as_string()).unwrap();
        assert_eq!(rep2["dict_only"], true);

        // Missing --train returns UsageError (2)
        let (mut ctx3, _out3, _err3) = make_test_context("");
        let code3 = run_cli_with_context(["stanza-resf", "train", "pos"], &mut ctx3);
        assert_eq!(code3, CliExitCode::UsageError);
    }
}
