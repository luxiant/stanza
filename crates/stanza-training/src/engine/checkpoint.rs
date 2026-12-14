//! Dual-layout atomic checkpointing separating inference-ready best bundles from resume snapshots.
//!
//! Inspired by Burn's `Checkpointer` and `CheckpointingStrategy`, persists:
//! - `<root>/best/`: inference-ready canonical `safetensors` bundle.
//! - `<root>/checkpoints/epoch_<NNNNNN>/`: full resumable training snapshot containing model
//!   weights, `OptimizerState`, and `TrainingStateManifest` (including `SchedulerState`,
//!   `EarlyStoppingState`, and deterministic `RngCursor`).

// DD:DQ-68 — Uses same-filesystem temporary staging, Drop cleanup guard, sync_data, and atomic rename.
// DD:DQ-106 — Reconstructs per-step DeterministicRng streams from persisted RngCursor without mutating stanza-resf-nn.
// DD:DQ-107 — Persists best/ and snapshot model weights in canonical safetensors bundle format.
// DD:DQ-200 — Exposes no external concrete types and keeps all checkpoint types Send + Sync.
// DD:DQ-204 — Implements TrainingCheckpointer, CheckpointingStrategy, and TrainingStateManifest.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::device::ComputeDevice;
use stanza_resf_nn::optim::{OptimizerState, SchedulerState};
use stanza_resf_nn::tensor::{DeterministicRng, RngSeed};
use stanza_resf_nn::weights::{
    Checkpoint, CheckpointLoadOptions, load_checkpoint, save_checkpoint,
};

use super::early_stopping::{EarlyStoppingState, MetricDirection};

/// Current schema version of [`TrainingStateManifest`].
pub const TRAINING_STATE_SCHEMA_VERSION: u32 = 1;

const BEST_DIR_NAME: &str = "best";
const CHECKPOINTS_DIR_NAME: &str = "checkpoints";
const MODEL_SUBDIR_NAME: &str = "model";
const OPTIMIZER_SUBDIR_NAME: &str = "optimizer";
const AUX_MODEL_SUBDIR_NAME: &str = "aux_model";
const AUX_OPTIMIZER_SUBDIR_NAME: &str = "aux_optimizer";
const MANIFEST_FILENAME: &str = "training_state.json";
const STEP_RNG_DOMAIN_SALT: u64 = 0x51A2_57E9_0000_0003;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Retention policy governing which resumable snapshots under `checkpoints/` are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckpointingStrategy {
    /// Retain every saved epoch snapshot.
    KeepAll,
    /// Retain only the most recent `keep_last` epoch snapshots (`keep_last >= 1`).
    KeepLastN {
        /// Maximum number of most recent snapshots to keep.
        keep_last: usize,
    },
    /// Retain only the `keep_best` snapshots with the best monitored metric (`keep_best >= 1`).
    KeepBestK {
        /// Maximum number of top-ranked snapshots to keep.
        keep_best: usize,
    },
    /// Retain the union of the most recent `keep_last` and top `keep_best` snapshots.
    KeepLastAndBest {
        /// Number of most recent snapshots to retain.
        keep_last: usize,
        /// Number of best-scoring snapshots to retain.
        keep_best: usize,
    },
}

impl Default for CheckpointingStrategy {
    fn default() -> Self {
        Self::KeepLastAndBest {
            keep_last: 2,
            keep_best: 1,
        }
    }
}

impl CheckpointingStrategy {
    /// Validates strategy retention counts, returning `E510` on zero limits.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::KeepAll => Ok(()),
            Self::KeepLastN { keep_last } => {
                if keep_last == 0 {
                    return Err(StanzaError::training(
                        "CheckpointingStrategy::KeepLastN requires keep_last >= 1",
                    ));
                }
                Ok(())
            }
            Self::KeepBestK { keep_best } => {
                if keep_best == 0 {
                    return Err(StanzaError::training(
                        "CheckpointingStrategy::KeepBestK requires keep_best >= 1",
                    ));
                }
                Ok(())
            }
            Self::KeepLastAndBest {
                keep_last,
                keep_best,
            } => {
                if keep_last == 0 && keep_best == 0 {
                    return Err(StanzaError::training(
                        "CheckpointingStrategy::KeepLastAndBest requires keep_last >= 1 or keep_best >= 1",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Deterministic PRNG cursor persisted inside [`TrainingStateManifest`] for bit-exact resume.
///
/// Rather than mutating frozen layer-5 [`DeterministicRng`], each training micro-batch derives an
/// independent deterministic stream from `(base_seed, epoch, global_step, micro_step)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RngCursor {
    /// Root seed configured for the training run.
    pub base_seed: u64,
    /// Last completed 1-indexed epoch (`0` before any epoch finishes).
    pub epoch: usize,
    /// Cumulative optimizer global step count.
    pub global_step: u64,
}

impl RngCursor {
    /// Creates a new [`RngCursor`] for `base_seed`.
    pub const fn new(base_seed: u64, epoch: usize, global_step: u64) -> Self {
        Self {
            base_seed,
            epoch,
            global_step,
        }
    }

    /// Derives a reproducible [`DeterministicRng`] for `(epoch, global_step, micro_step)`.
    pub fn derive_step_rng(
        base_seed: u64,
        epoch: usize,
        global_step: u64,
        micro_step: usize,
    ) -> DeterministicRng {
        let seed = RngSeed::new(base_seed)
            .derive(STEP_RNG_DOMAIN_SALT)
            .derive(epoch as u64)
            .derive(global_step)
            .derive(micro_step as u64);
        DeterministicRng::from_seed(seed)
    }
}

/// Structured manifest stored alongside model weights and optimizer state in each resume snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrainingStateManifest {
    /// Schema version of this manifest (`TRAINING_STATE_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// 1-indexed completed epoch at which this snapshot was captured.
    pub epoch: usize,
    /// Cumulative optimizer global step at snapshot capture.
    pub global_step: u64,
    /// Cumulative skipped non-finite gradient steps up to this snapshot.
    pub skipped_non_finite_steps: u64,
    /// Name of the monitored metric used for best selection.
    pub best_metric_name: Option<String>,
    /// Best monitored metric observed up to and including this epoch.
    pub best_metric: Option<f64>,
    /// 1-indexed epoch that achieved [`Self::best_metric`].
    pub best_epoch: Option<usize>,
    /// Metric recorded specifically for this snapshot epoch (used by `KeepBestK` pruning).
    pub epoch_metric: Option<f64>,
    /// Serialized learning-rate scheduler state, if a scheduler was active.
    pub scheduler_state: Option<SchedulerState>,
    /// Serialized auxiliary learning-rate scheduler state (e.g., LoRA differential LR), if active.
    #[serde(default)]
    pub aux_scheduler_state: Option<SchedulerState>,
    /// Serialized early-stopping runtime state.
    pub early_stopping_state: EarlyStoppingState,
    /// Deterministic PRNG cursor for reproducible resume.
    pub rng_cursor: RngCursor,
    /// Optional user/trainer-defined string metadata in deterministic sorted order.
    pub extra_metadata: BTreeMap<String, String>,
}

impl TrainingStateManifest {
    /// Constructs a new [`TrainingStateManifest`] with [`TRAINING_STATE_SCHEMA_VERSION`].
    pub fn new(epoch: usize, global_step: u64, rng_cursor: RngCursor) -> Self {
        Self {
            schema_version: TRAINING_STATE_SCHEMA_VERSION,
            epoch,
            global_step,
            skipped_non_finite_steps: 0,
            best_metric_name: None,
            best_metric: None,
            best_epoch: None,
            epoch_metric: None,
            scheduler_state: None,
            aux_scheduler_state: None,
            early_stopping_state: EarlyStoppingState::new(),
            rng_cursor,
            extra_metadata: BTreeMap::new(),
        }
    }
}

/// Complete training snapshot restored from disk for lossless resumption.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LoadedTrainingSnapshot {
    /// Training state manifest (epoch, step, best metric, scheduler, early stopping, RNG cursor).
    pub manifest: TrainingStateManifest,
    /// Restored model checkpoint ready to load into a `ParamStore`.
    pub model_checkpoint: Checkpoint,
    /// Restored per-parameter optimizer moment buffers and counters.
    pub optimizer_state: OptimizerState,
    /// Optional restored auxiliary checkpoint (e.g., LoRA weights) when persisted in the snapshot.
    pub aux_checkpoint: Option<Checkpoint>,
    /// Optional restored auxiliary optimizer state when persisted in the snapshot.
    pub aux_optimizer_state: Option<OptimizerState>,
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to TrainingCheckpointer.
/// Manages dual-layout atomic persistence (`best/` inference bundle and `checkpoints/` training
/// snapshots) with configurable retention strategies.
///
/// # Errors
///
/// Construction and save/load methods return [`StanzaError::Training`] (`E510`) for invalid
/// strategies or corrupt manifests, [`StanzaError::Checkpoint`] (`E403`) for tensor format errors,
/// and [`StanzaError::Io`] (`E001`) on filesystem failures.
///
/// # Thread Safety
///
/// `TrainingCheckpointer` is `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Separates inference-ready `best/` `safetensors` bundles from resumable optimizer/RNG snapshots
/// and writes files atomically via temporary paths.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_training::engine::{CheckpointingStrategy, MetricDirection, TrainingCheckpointer};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let ckpt = TrainingCheckpointer::new(
///     "/tmp/stanza-run",
///     CheckpointingStrategy::KeepLastN { keep_last: 2 },
///     MetricDirection::Maximize,
/// )?;
/// assert!(ckpt.best_dir().ends_with("best"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct TrainingCheckpointer {
    root_dir: PathBuf,
    strategy: CheckpointingStrategy,
    direction: MetricDirection,
}

impl TrainingCheckpointer {
    /// Creates a [`TrainingCheckpointer`] rooted at `root_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Training`] (`E510`) if `strategy` is invalid.
    pub fn new(
        root_dir: impl AsRef<Path>,
        strategy: CheckpointingStrategy,
        direction: MetricDirection,
    ) -> Result<Self> {
        strategy.validate()?;
        Ok(Self {
            root_dir: root_dir.as_ref().to_path_buf(),
            strategy,
            direction,
        })
    }

    /// Returns the root directory managed by this checkpointer.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns the path of the inference-ready best model bundle (`<root>/best`).
    pub fn best_dir(&self) -> PathBuf {
        self.root_dir.join(BEST_DIR_NAME)
    }

    /// Returns the directory containing per-epoch resumable snapshots (`<root>/checkpoints`).
    pub fn checkpoints_dir(&self) -> PathBuf {
        self.root_dir.join(CHECKPOINTS_DIR_NAME)
    }

    /// Returns the canonical snapshot directory path for 1-indexed `epoch`.
    pub fn epoch_snapshot_dir(&self, epoch: usize) -> PathBuf {
        self.checkpoints_dir().join(format!("epoch_{epoch:06}"))
    }

    /// Returns the configured [`CheckpointingStrategy`].
    pub const fn strategy(&self) -> CheckpointingStrategy {
        self.strategy
    }

    /// Atomically persists the inference-ready `best/` canonical `safetensors` bundle.
    pub fn save_best_bundle(&self, checkpoint: &Checkpoint) -> Result<PathBuf> {
        self.save_best_bundle_with_aux(checkpoint, None)
    }

    /// Atomically persists the inference-ready `best/` bundle together with an optional companion
    /// auxiliary checkpoint file (such as `bert_lora.safetensors`).
    pub fn save_best_bundle_with_aux(
        &self,
        checkpoint: &Checkpoint,
        aux_companion: Option<(&str, &Checkpoint)>,
    ) -> Result<PathBuf> {
        // DD:DQ-216 — Stages main bundle and optional companion LoRA safetensors together for atomic swap.
        fs::create_dir_all(&self.root_dir).map_err(|err| {
            StanzaError::io(
                "create checkpoint root directory",
                Some(self.root_dir.clone()),
                err,
            )
        })?;
        let target = self.best_dir();
        let staging = make_staging_dir(&self.root_dir, "best")?;
        let mut guard = TempDirCleanupGuard::new(staging.clone());

        save_checkpoint(&staging, checkpoint)?;
        if let Some((filename, aux_ckpt)) = aux_companion {
            if filename.trim().is_empty()
                || filename.contains('/')
                || filename.contains('\\')
                || filename.contains("..")
            {
                return Err(StanzaError::training(format!(
                    "invalid auxiliary checkpoint filename '{filename}'"
                )));
            }
            save_checkpoint(staging.join(filename), aux_ckpt)?;
        }
        replace_dir_atomically(&staging, &target)?;
        guard.disarm();
        Ok(target)
    }

    /// Atomically persists a full resumable snapshot for `epoch` and applies retention pruning.
    pub fn save_snapshot(
        &self,
        checkpoint: &Checkpoint,
        optimizer_state: &OptimizerState,
        manifest: &TrainingStateManifest,
    ) -> Result<PathBuf> {
        self.save_snapshot_with_aux(checkpoint, optimizer_state, None, None, manifest)
    }

    /// Atomically persists a full resumable snapshot including optional auxiliary weights and
    /// auxiliary optimizer state (e.g., for LoRA fine-tuning), then applies retention pruning.
    pub fn save_snapshot_with_aux(
        &self,
        checkpoint: &Checkpoint,
        optimizer_state: &OptimizerState,
        aux_checkpoint: Option<&Checkpoint>,
        aux_optimizer_state: Option<&OptimizerState>,
        manifest: &TrainingStateManifest,
    ) -> Result<PathBuf> {
        let checkpoints_root = self.checkpoints_dir();
        fs::create_dir_all(&checkpoints_root).map_err(|err| {
            StanzaError::io(
                "create checkpoints directory",
                Some(checkpoints_root.clone()),
                err,
            )
        })?;

        let target = self.epoch_snapshot_dir(manifest.epoch);
        let staging = make_staging_dir(&checkpoints_root, &format!("epoch_{:06}", manifest.epoch))?;
        let mut guard = TempDirCleanupGuard::new(staging.clone());

        let model_dir = staging.join(MODEL_SUBDIR_NAME);
        let optim_dir = staging.join(OPTIMIZER_SUBDIR_NAME);
        save_checkpoint(&model_dir, checkpoint)?;
        optimizer_state.save_checkpoint(&optim_dir)?;

        if let Some(aux_ckpt) = aux_checkpoint {
            let aux_model_dir = staging.join(AUX_MODEL_SUBDIR_NAME);
            save_checkpoint(&aux_model_dir, aux_ckpt)?;
        }
        if let Some(aux_opt) = aux_optimizer_state {
            let aux_optim_dir = staging.join(AUX_OPTIMIZER_SUBDIR_NAME);
            aux_opt.save_checkpoint(&aux_optim_dir)?;
        }

        let manifest_path = staging.join(MANIFEST_FILENAME);
        write_json_file_atomic(&manifest_path, manifest)?;

        replace_dir_atomically(&staging, &target)?;
        guard.disarm();

        self.prune_snapshots()?;
        Ok(target)
    }

    /// Loads a full resumable snapshot from `snapshot_dir` onto `device`.
    pub fn load_snapshot(
        &self,
        snapshot_dir: impl AsRef<Path>,
        device: &ComputeDevice,
    ) -> Result<LoadedTrainingSnapshot> {
        let dir = snapshot_dir.as_ref();
        let manifest_path = dir.join(MANIFEST_FILENAME);
        let manifest: TrainingStateManifest = stanza_resf_infra::serde::read_json(&manifest_path)?;
        if manifest.schema_version != TRAINING_STATE_SCHEMA_VERSION {
            return Err(StanzaError::training(format!(
                "unsupported training state manifest schema_version {} (expected {})",
                manifest.schema_version, TRAINING_STATE_SCHEMA_VERSION
            )));
        }

        let load_opts = CheckpointLoadOptions::new().with_device(device.clone());
        let model_checkpoint = load_checkpoint(dir.join(MODEL_SUBDIR_NAME), &load_opts)?;
        let optimizer_state =
            OptimizerState::load_checkpoint(dir.join(OPTIMIZER_SUBDIR_NAME), &load_opts)?;

        let aux_model_dir = dir.join(AUX_MODEL_SUBDIR_NAME);
        let aux_checkpoint = if aux_model_dir.exists() {
            Some(load_checkpoint(&aux_model_dir, &load_opts)?)
        } else {
            None
        };
        let aux_optim_dir = dir.join(AUX_OPTIMIZER_SUBDIR_NAME);
        let aux_optimizer_state = if aux_optim_dir.exists() {
            Some(OptimizerState::load_checkpoint(&aux_optim_dir, &load_opts)?)
        } else {
            None
        };

        Ok(LoadedTrainingSnapshot {
            manifest,
            model_checkpoint,
            optimizer_state,
            aux_checkpoint,
            aux_optimizer_state,
        })
    }

    /// Loads the highest-epoch snapshot present under `checkpoints/`, or `Ok(None)` if none exist.
    pub fn load_latest_snapshot(
        &self,
        device: &ComputeDevice,
    ) -> Result<Option<LoadedTrainingSnapshot>> {
        let epochs = self.list_snapshot_epochs()?;
        let Some(&latest) = epochs.last() else {
            return Ok(None);
        };
        let snapshot = self.load_snapshot(self.epoch_snapshot_dir(latest), device)?;
        Ok(Some(snapshot))
    }

    /// Lists all persisted snapshot epoch numbers under `checkpoints/` in ascending order.
    pub fn list_snapshot_epochs(&self) -> Result<Vec<usize>> {
        let checkpoints_root = self.checkpoints_dir();
        if !checkpoints_root.exists() {
            return Ok(Vec::new());
        }
        let mut epochs = Vec::new();
        for entry in fs::read_dir(&checkpoints_root).map_err(|err| {
            StanzaError::io(
                "read checkpoints directory",
                Some(checkpoints_root.clone()),
                err,
            )
        })? {
            let entry = entry.map_err(|err| {
                StanzaError::io("read checkpoint entry", Some(checkpoints_root.clone()), err)
            })?;
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if let Some(rest) = name_str.strip_prefix("epoch_")
                && let Ok(ep) = rest.parse::<usize>()
                && entry.path().is_dir()
            {
                epochs.push(ep);
            }
        }
        epochs.sort_unstable();
        Ok(epochs)
    }

    fn prune_snapshots(&self) -> Result<()> {
        if matches!(self.strategy, CheckpointingStrategy::KeepAll) {
            return Ok(());
        }
        let epochs = self.list_snapshot_epochs()?;
        if epochs.is_empty() {
            return Ok(());
        }

        let mut keep: BTreeSet<usize> = BTreeSet::new();
        let (keep_last, keep_best) = match self.strategy {
            CheckpointingStrategy::KeepAll => (epochs.len(), 0),
            CheckpointingStrategy::KeepLastN { keep_last } => (keep_last, 0),
            CheckpointingStrategy::KeepBestK { keep_best } => (0, keep_best),
            CheckpointingStrategy::KeepLastAndBest {
                keep_last,
                keep_best,
            } => (keep_last, keep_best),
        };

        if keep_last > 0 {
            for &ep in epochs.iter().rev().take(keep_last) {
                keep.insert(ep);
            }
        }

        if keep_best > 0 {
            let mut scored: Vec<(usize, f64)> = Vec::new();
            for &ep in &epochs {
                let manifest_path = self.epoch_snapshot_dir(ep).join(MANIFEST_FILENAME);
                if manifest_path.exists()
                    && let Ok(manifest) =
                        stanza_resf_infra::serde::read_json::<TrainingStateManifest>(&manifest_path)
                    && let Some(metric) = manifest.epoch_metric
                    && metric.is_finite()
                {
                    scored.push((ep, metric));
                }
            }
            scored.sort_by(|(ep_a, val_a), (ep_b, val_b)| {
                let primary = match self.direction {
                    MetricDirection::Minimize => val_a.total_cmp(val_b),
                    MetricDirection::Maximize => val_b.total_cmp(val_a),
                };
                primary.then_with(|| ep_b.cmp(ep_a))
            });
            for &(ep, _) in scored.iter().take(keep_best) {
                keep.insert(ep);
            }
        }

        for ep in epochs {
            if !keep.contains(&ep) {
                let dir = self.epoch_snapshot_dir(ep);
                fs::remove_dir_all(&dir).map_err(|err| {
                    StanzaError::io("prune old checkpoint directory", Some(dir), err)
                })?;
            }
        }

        Ok(())
    }
}

struct TempDirCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl TempDirCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempDirCleanupGuard {
    fn drop(&mut self) {
        if self.armed
            && self.path.exists()
            && let Err(err) = fs::remove_dir_all(&self.path)
        {
            tracing::debug!(
                path = %self.path.display(),
                error = %err,
                "failed to clean temporary checkpoint staging directory"
            );
        }
    }
}

struct TempFileCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileCleanupGuard {
    fn drop(&mut self) {
        if self.armed
            && self.path.exists()
            && let Err(err) = fs::remove_file(&self.path)
        {
            tracing::debug!(
                path = %self.path.display(),
                error = %err,
                "failed to clean temporary checkpoint file"
            );
        }
    }
}

fn make_staging_dir(parent: &Path, label: &str) -> Result<PathBuf> {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = parent.join(format!(".tmp-{label}-{pid}-{seq}"));
    fs::create_dir_all(&dir)
        .map_err(|err| StanzaError::io("create checkpoint staging dir", Some(dir.clone()), err))?;
    Ok(dir)
}

fn write_json_file_atomic<T: Serialize>(target: &Path, value: &T) -> Result<()> {
    let parent = target.parent().ok_or_else(|| {
        StanzaError::training(format!(
            "checkpoint file '{}' has no parent directory",
            target.display()
        ))
    })?;
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = parent.join(format!(".tmp-manifest-{pid}-{seq}.json"));
    let mut guard = TempFileCleanupGuard::new(tmp.clone());

    let mut rendered = stanza_resf_infra::serde::to_json_string_pretty(value)?;
    rendered.push('\n');

    {
        let mut file = File::create(&tmp)
            .map_err(|err| StanzaError::io("create temporary manifest", Some(tmp.clone()), err))?;
        file.write_all(rendered.as_bytes())
            .map_err(|err| StanzaError::io("write temporary manifest", Some(tmp.clone()), err))?;
        file.sync_data()
            .map_err(|err| StanzaError::io("sync temporary manifest", Some(tmp.clone()), err))?;
    }

    // DD:DQ-264 — Provides Windows fallback file removal before atomic rename onto existing targets.
    match fs::rename(&tmp, target) {
        Ok(()) => {}
        #[cfg(windows)]
        Err(err) if target.exists() => {
            fs::remove_file(target).map_err(|rm_err| {
                StanzaError::io(
                    "remove existing manifest before atomic replacement",
                    Some(target.to_path_buf()),
                    rm_err,
                )
            })?;
            fs::rename(&tmp, target).map_err(|rename_err| {
                StanzaError::io(
                    &format!("rename manifest into place after initial rename error ({err})"),
                    Some(target.to_path_buf()),
                    rename_err,
                )
            })?;
        }
        Err(err) => {
            return Err(StanzaError::io(
                "rename manifest into place",
                Some(target.to_path_buf()),
                err,
            ));
        }
    }
    guard.disarm();
    Ok(())
}

fn replace_dir_atomically(staging: &Path, target: &Path) -> Result<()> {
    if !target.exists() {
        fs::rename(staging, target).map_err(|err| {
            StanzaError::io(
                "rename staging checkpoint into place",
                Some(target.to_path_buf()),
                err,
            )
        })?;
        return Ok(());
    }

    let parent = target.parent().ok_or_else(|| {
        StanzaError::training(format!(
            "target checkpoint directory '{}' has no parent",
            target.display()
        ))
    })?;
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let backup = parent.join(format!(".bak-checkpoint-{pid}-{seq}"));

    fs::rename(target, &backup).map_err(|err| {
        StanzaError::io(
            "move existing checkpoint to backup",
            Some(backup.clone()),
            err,
        )
    })?;

    if let Err(err) = fs::rename(staging, target) {
        // Attempt rollback of previous target before surfacing error.
        if let Err(rb_err) = fs::rename(&backup, target) {
            tracing::warn!(
                backup = %backup.display(),
                error = %rb_err,
                "failed to roll back previous checkpoint after rename failure"
            );
        }
        return Err(StanzaError::io(
            "replace target checkpoint directory",
            Some(target.to_path_buf()),
            err,
        ));
    }

    if let Err(err) = fs::remove_dir_all(&backup) {
        tracing::debug!(
            backup = %backup.display(),
            error = %err,
            "failed to remove superseded checkpoint backup directory"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_nn::device::DType;
    use stanza_resf_nn::tensor::Tensor;
    use stanza_resf_nn::weights::{CheckpointFormat, CheckpointMetadata};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn assert_send_sync<T: Send + Sync>() {}

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-resf-training-ckpt-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn dummy_checkpoint(val: f32) -> Checkpoint {
        let dev = ComputeDevice::cpu();
        let mut ckpt = Checkpoint::new(CheckpointFormat::SafetensorsBundle)
            .with_metadata(CheckpointMetadata::new().with_model_kind("toy"));
        ckpt.insert_tensor(
            "w",
            Tensor::full(f64::from(val), [2, 2], DType::F32, &dev).unwrap(),
        );
        ckpt
    }

    #[test]
    fn checkpoint_types_are_send_and_sync() {
        assert_send_sync::<CheckpointingStrategy>();
        assert_send_sync::<RngCursor>();
        assert_send_sync::<TrainingStateManifest>();
        assert_send_sync::<LoadedTrainingSnapshot>();
        assert_send_sync::<TrainingCheckpointer>();
    }

    #[test]
    fn checkpointing_strategies_prune_correctly() {
        let dev = ComputeDevice::cpu();
        let opt_state = OptimizerState::new("sgd", 10);

        // KeepLastN(2)
        let dir_last = TestDir::new("lastn");
        let ckptr_last = TrainingCheckpointer::new(
            &dir_last.path,
            CheckpointingStrategy::KeepLastN { keep_last: 2 },
            MetricDirection::Minimize,
        )
        .unwrap();
        for ep in 1..=4 {
            let mut m = TrainingStateManifest::new(
                ep,
                ep as u64 * 5,
                RngCursor::new(42, ep, ep as u64 * 5),
            );
            m.epoch_metric = Some(1.0 / (ep as f64));
            ckptr_last
                .save_snapshot(&dummy_checkpoint(ep as f32), &opt_state, &m)
                .unwrap();
        }
        assert_eq!(ckptr_last.list_snapshot_epochs().unwrap(), vec![3, 4]);

        // KeepBestK(2) minimizing
        let dir_best = TestDir::new("bestk");
        let ckptr_best = TrainingCheckpointer::new(
            &dir_best.path,
            CheckpointingStrategy::KeepBestK { keep_best: 2 },
            MetricDirection::Minimize,
        )
        .unwrap();
        let metrics = [(1, 0.9), (2, 0.2), (3, 0.7), (4, 0.3)];
        for (ep, val) in metrics {
            let mut m = TrainingStateManifest::new(
                ep,
                ep as u64 * 5,
                RngCursor::new(42, ep, ep as u64 * 5),
            );
            m.epoch_metric = Some(val);
            ckptr_best
                .save_snapshot(&dummy_checkpoint(ep as f32), &opt_state, &m)
                .unwrap();
        }
        assert_eq!(ckptr_best.list_snapshot_epochs().unwrap(), vec![2, 4]);

        // KeepLastAndBest(1, 1) maximizing
        let dir_both = TestDir::new("both");
        let ckptr_both = TrainingCheckpointer::new(
            &dir_both.path,
            CheckpointingStrategy::KeepLastAndBest {
                keep_last: 1,
                keep_best: 1,
            },
            MetricDirection::Maximize,
        )
        .unwrap();
        let max_metrics = [(1, 0.4), (2, 0.95), (3, 0.8), (4, 0.7)];
        for (ep, val) in max_metrics {
            let mut m = TrainingStateManifest::new(
                ep,
                ep as u64 * 5,
                RngCursor::new(42, ep, ep as u64 * 5),
            );
            m.epoch_metric = Some(val);
            ckptr_both
                .save_snapshot(&dummy_checkpoint(ep as f32), &opt_state, &m)
                .unwrap();
        }
        assert_eq!(ckptr_both.list_snapshot_epochs().unwrap(), vec![2, 4]);

        // Best bundle + latest snapshot round-trip
        let best_path = ckptr_both.save_best_bundle(&dummy_checkpoint(2.0)).unwrap();
        assert!(best_path.join("model.safetensors").exists());
        let latest = ckptr_both.load_latest_snapshot(&dev).unwrap().unwrap();
        assert_eq!(latest.manifest.epoch, 4);
        assert_eq!(
            latest
                .model_checkpoint
                .get_tensor("w")
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            vec![4.0; 4]
        );
    }
}
