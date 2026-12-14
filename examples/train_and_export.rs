//! Offline example demonstrating neural language-ID training (`LangIdTrainer`),
//! canonical `safetensors` `best/` bundle persistence, single-processor `Pipeline`
//! inference (`LangIdProcessor`), and `ResourceManifest` generation and validation.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use stanza_resf::nn::optim::GradClip;
use stanza_resf::resources::PackageProcessors;
use stanza_resf::training::engine::MetricDirection;
use stanza_resf::training::release::LanguageReleaseSpec;
use stanza_resf::training::trainers::{LangIdExample, OptimizerConfig};
use stanza_resf::{
    CheckpointLoadOptions, ComputeDevice, LangIdModel, LangIdProcessor, LangIdTrainer,
    LangIdTrainerConfig, ManifestBuildConfig, Pipeline, Result, StanzaError, TrainingConfig,
    build_resource_manifest,
};

fn build_synthetic_corpus() -> Result<Vec<LangIdExample>> {
    Ok(vec![
        LangIdExample::new("hello world", "en")?,
        LangIdExample::new("good morning", "en")?,
        LangIdExample::new("the cat sat", "en")?,
        LangIdExample::new("bonjour ami", "fr")?,
        LangIdExample::new("merci beaucoup", "fr")?,
        LangIdExample::new("le chat dort", "fr")?,
        LangIdExample::new("你好世界朋友", "zh")?,
        LangIdExample::new("早上好今天", "zh")?,
    ])
}

fn run_example(work_dir: &Path) -> Result<()> {
    let run_dir = work_dir.join("run");
    let models_root = work_dir.join("release_models");

    // 1. Train a compact deterministic LangIdModel on synthetic examples.
    let examples = build_synthetic_corpus()?;
    let mut cfg = LangIdTrainerConfig::new();
    cfg.num_layers = 1;
    cfg.embedding_dim = 8;
    cfg.hidden_dim = 8;
    cfg.batch_size = 4;
    cfg.optimizer = OptimizerConfig::new("adamw", 0.05).with_weight_decay(0.0);
    cfg.training = TrainingConfig::new(5)
        .with_seed(23)
        .with_monitor("accuracy", MetricDirection::Maximize)
        .with_grad_clip(Some(GradClip::max_norm(5.0)));

    let trainer = LangIdTrainer::new(cfg)?;
    let (_trained, report) = trainer.train(examples.clone(), Some(examples), Some(&run_dir))?;
    let best_dir = report.best_bundle_dir.as_ref().ok_or_else(|| {
        StanzaError::training("expected best_bundle_dir to be populated after training")
    })?;
    println!(
        "Trained LangIdModel across {:?} (epochs = {}, best accuracy = {:?})",
        report.languages,
        report.training.history.len(),
        report.best_accuracy
    );

    // 2. Reload the canonical `best/` safetensors bundle and run single-processor Pipeline inference.
    let loaded = LangIdModel::load(
        best_dir,
        ComputeDevice::cpu(),
        &CheckpointLoadOptions::new(),
    )?;
    let processor = LangIdProcessor::new(Arc::new(loaded));
    let pipe = Pipeline::from_processors("multilingual", vec![Box::new(processor)])?;

    for sample in ["hello world", "bonjour ami", "你好世界朋友"] {
        let doc = pipe.process(sample)?;
        println!("Input: {:?} -> predicted lang = {:?}", sample, doc.lang());
        assert!(doc.lang().is_some());
    }

    // 3. Export the trained bundle into a Stanza release layout and validate the manifest.
    let release_bundle_dir = models_root.join("multilingual").join("langid").join("ud");
    let export_model = LangIdModel::load(
        best_dir,
        ComputeDevice::cpu(),
        &CheckpointLoadOptions::new(),
    )?;
    export_model.save(&release_bundle_dir)?;

    let langid_pkg = PackageProcessors::new().with_processor("langid", "ud");
    let spec = LanguageReleaseSpec::new()
        .with_package("default", langid_pkg.clone())
        .with_default_processors(langid_pkg);
    let manifest_cfg =
        ManifestBuildConfig::new("https://example.com/{resources_version}/{lang}/{filename}")
            .with_language("multilingual", spec);

    let (manifest, manifest_report) = build_resource_manifest(&models_root, &manifest_cfg)?;
    manifest.validate()?;
    println!(
        "Validated release manifest (version = {}, languages = {}, models = {})",
        manifest_report.resources_version,
        manifest_report.language_count,
        manifest_report.model_count
    );

    Ok(())
}

fn cleanup_dir(dir: &Path) -> Result<()> {
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|err| {
            StanzaError::io(
                "remove example temp directory",
                Some(dir.to_path_buf()),
                err,
            )
        })?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let work_dir: PathBuf =
        std::env::temp_dir().join(format!("stanza_resf_example_train_{}", std::process::id()));
    cleanup_dir(&work_dir)?;
    fs::create_dir_all(&work_dir).map_err(|err| {
        StanzaError::io("create example temp directory", Some(work_dir.clone()), err)
    })?;

    let outcome = run_example(&work_dir);
    let cleanup = cleanup_dir(&work_dir);
    outcome?;
    cleanup
}
