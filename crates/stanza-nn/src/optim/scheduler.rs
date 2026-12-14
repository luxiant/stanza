//! Serializable learning-rate schedulers with a unified metric-aware interface.

// DD:DQ-99 — Uses explicit serializable scheduler state records inspired by Burn's training abstractions.
// DD:DQ-113 — Implements unified LrScheduler trait and four deterministic schedulers with state round-trip.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

/// Serializable learning-rate scheduler state supporting deterministic checkpoint round-trip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SchedulerState {
    /// Scheduler kind identifier (e.g., `"constant"`, `"step"`, `"linear_warmup_cosine"`, `"reduce_on_plateau"`).
    pub kind: String,
    /// Number of completed scheduler steps.
    pub step: u64,
    /// Current learning rate after the most recent step.
    pub current_lr: f64,
    /// Additional scheduler-specific scalar state values in deterministic sorted order.
    pub scalars: BTreeMap<String, f64>,
    /// Additional scheduler-specific boolean flags in deterministic sorted order.
    pub flags: BTreeMap<String, bool>,
}

impl SchedulerState {
    /// Serializes this scheduler state to deterministic pretty-printed JSON.
    pub fn to_json_string_pretty(&self) -> Result<String> {
        stanza_resf_infra::serde::to_json_string_pretty(self)
            .map_err(|err| StanzaError::optimizer(err.to_string()))
    }

    /// Deserializes a [`SchedulerState`] from JSON.
    pub fn from_json_str(json: &str) -> Result<Self> {
        stanza_resf_infra::serde::from_json_str(json)
            .map_err(|err| StanzaError::optimizer(err.to_string()))
    }
}

/// Unified learning-rate scheduler contract shared by step-driven and metric-driven schedulers.
pub trait LrScheduler: Send + Sync {
    /// Returns the canonical scheduler kind identifier.
    fn kind(&self) -> &'static str;

    /// Advances the scheduler by one step and returns the updated learning rate.
    ///
    /// Metric-driven schedulers (such as [`ReduceOnPlateauLr`]) require `metric == Some(v)` and
    /// return [`StanzaError::Optimizer`] (`E405`) when `metric` is `None` or non-finite.
    fn step(&mut self, metric: Option<f64>) -> Result<f64>;

    /// Returns the current learning rate without advancing the schedule.
    fn current_lr(&self) -> f64;

    /// Exports a serializable snapshot of the scheduler's internal state.
    fn export_state(&self) -> SchedulerState;

    /// Restores the scheduler's internal state from a previously exported [`SchedulerState`].
    fn load_state(&mut self, state: &SchedulerState) -> Result<()>;
}

/// Constant learning-rate schedule that never decays.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstantLr {
    lr: f64,
    step_count: u64,
}

impl ConstantLr {
    /// Creates a constant schedule fixed at `lr` (finite and `>= 0.0`).
    pub fn new(lr: f64) -> Result<Self> {
        validate_non_negative_lr(lr, "ConstantLr::lr")?;
        Ok(Self { lr, step_count: 0 })
    }
}

impl LrScheduler for ConstantLr {
    fn kind(&self) -> &'static str {
        "constant"
    }

    fn step(&mut self, _metric: Option<f64>) -> Result<f64> {
        self.step_count = self.step_count.saturating_add(1);
        Ok(self.lr)
    }

    fn current_lr(&self) -> f64 {
        self.lr
    }

    fn export_state(&self) -> SchedulerState {
        SchedulerState {
            kind: self.kind().to_string(),
            step: self.step_count,
            current_lr: self.lr,
            scalars: BTreeMap::new(),
            flags: BTreeMap::new(),
        }
    }

    fn load_state(&mut self, state: &SchedulerState) -> Result<()> {
        validate_scheduler_kind(self.kind(), state)?;
        validate_non_negative_lr(state.current_lr, "ConstantLr::current_lr")?;
        self.lr = state.current_lr;
        self.step_count = state.step;
        Ok(())
    }
}

/// Step-decay learning-rate schedule multiplying the learning rate by `gamma` every `step_size` steps.
#[derive(Debug, Clone, PartialEq)]
pub struct StepLr {
    initial_lr: f64,
    step_size: u64,
    gamma: f64,
    step_count: u64,
    current_lr: f64,
}

impl StepLr {
    /// Creates a [`StepLr`] schedule with `step_size >= 1` and finite `gamma > 0.0`.
    pub fn new(initial_lr: f64, step_size: u64, gamma: f64) -> Result<Self> {
        validate_non_negative_lr(initial_lr, "StepLr::initial_lr")?;
        if step_size == 0 {
            return Err(StanzaError::optimizer(
                "StepLr requires step_size >= 1, got 0",
            ));
        }
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(StanzaError::optimizer(format!(
                "StepLr requires finite gamma > 0.0, got {gamma}"
            )));
        }
        Ok(Self {
            initial_lr,
            step_size,
            gamma,
            step_count: 0,
            current_lr: initial_lr,
        })
    }
}

impl LrScheduler for StepLr {
    fn kind(&self) -> &'static str {
        "step"
    }

    fn step(&mut self, _metric: Option<f64>) -> Result<f64> {
        self.step_count = self.step_count.saturating_add(1);
        let epochs = (self.step_count / self.step_size) as f64;
        self.current_lr = self.initial_lr * self.gamma.powf(epochs);
        Ok(self.current_lr)
    }

    fn current_lr(&self) -> f64 {
        self.current_lr
    }

    fn export_state(&self) -> SchedulerState {
        let mut scalars = BTreeMap::new();
        scalars.insert("initial_lr".to_string(), self.initial_lr);
        scalars.insert("gamma".to_string(), self.gamma);
        scalars.insert("step_size".to_string(), self.step_size as f64);
        SchedulerState {
            kind: self.kind().to_string(),
            step: self.step_count,
            current_lr: self.current_lr,
            scalars,
            flags: BTreeMap::new(),
        }
    }

    fn load_state(&mut self, state: &SchedulerState) -> Result<()> {
        validate_scheduler_kind(self.kind(), state)?;
        validate_non_negative_lr(state.current_lr, "StepLr::current_lr")?;
        if let Some(&init) = state.scalars.get("initial_lr") {
            validate_non_negative_lr(init, "StepLr::initial_lr")?;
            self.initial_lr = init;
        }
        self.step_count = state.step;
        self.current_lr = state.current_lr;
        Ok(())
    }
}

/// Linear warmup followed by half-cycle cosine decay down to `min_lr`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearWarmupCosineLr {
    base_lr: f64,
    min_lr: f64,
    warmup_steps: u64,
    total_steps: u64,
    step_count: u64,
    current_lr: f64,
}

impl LinearWarmupCosineLr {
    /// Creates a [`LinearWarmupCosineLr`] schedule.
    ///
    /// Requires `total_steps >= 1`, `warmup_steps <= total_steps`, and `0.0 <= min_lr <= base_lr`.
    pub fn new(base_lr: f64, min_lr: f64, warmup_steps: u64, total_steps: u64) -> Result<Self> {
        validate_non_negative_lr(base_lr, "LinearWarmupCosineLr::base_lr")?;
        validate_non_negative_lr(min_lr, "LinearWarmupCosineLr::min_lr")?;
        if min_lr > base_lr {
            return Err(StanzaError::optimizer(format!(
                "LinearWarmupCosineLr requires min_lr ({min_lr}) <= base_lr ({base_lr})"
            )));
        }
        if total_steps == 0 {
            return Err(StanzaError::optimizer(
                "LinearWarmupCosineLr requires total_steps >= 1, got 0",
            ));
        }
        if warmup_steps > total_steps {
            return Err(StanzaError::optimizer(format!(
                "LinearWarmupCosineLr requires warmup_steps ({warmup_steps}) <= total_steps ({total_steps})"
            )));
        }
        let initial_lr = if warmup_steps > 0 { 0.0 } else { base_lr };
        Ok(Self {
            base_lr,
            min_lr,
            warmup_steps,
            total_steps,
            step_count: 0,
            current_lr: initial_lr,
        })
    }

    fn compute_lr(&self, step: u64) -> f64 {
        if self.warmup_steps > 0 && step <= self.warmup_steps {
            return self.base_lr * (step as f64 / self.warmup_steps as f64);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = (self.total_steps - self.warmup_steps) as f64;
        if decay_steps <= 0.0 {
            return self.min_lr;
        }
        let progress = (step - self.warmup_steps) as f64 / decay_steps;
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_lr + (self.base_lr - self.min_lr) * cosine
    }
}

impl LrScheduler for LinearWarmupCosineLr {
    fn kind(&self) -> &'static str {
        "linear_warmup_cosine"
    }

    fn step(&mut self, _metric: Option<f64>) -> Result<f64> {
        self.step_count = self.step_count.saturating_add(1);
        self.current_lr = self.compute_lr(self.step_count);
        Ok(self.current_lr)
    }

    fn current_lr(&self) -> f64 {
        self.current_lr
    }

    fn export_state(&self) -> SchedulerState {
        let mut scalars = BTreeMap::new();
        scalars.insert("base_lr".to_string(), self.base_lr);
        scalars.insert("min_lr".to_string(), self.min_lr);
        scalars.insert("warmup_steps".to_string(), self.warmup_steps as f64);
        scalars.insert("total_steps".to_string(), self.total_steps as f64);
        SchedulerState {
            kind: self.kind().to_string(),
            step: self.step_count,
            current_lr: self.current_lr,
            scalars,
            flags: BTreeMap::new(),
        }
    }

    fn load_state(&mut self, state: &SchedulerState) -> Result<()> {
        validate_scheduler_kind(self.kind(), state)?;
        validate_non_negative_lr(state.current_lr, "LinearWarmupCosineLr::current_lr")?;
        self.step_count = state.step;
        self.current_lr = state.current_lr;
        Ok(())
    }
}

/// Optimization direction for [`ReduceOnPlateauLr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PlateauMode {
    /// Lower metric values are better (e.g., validation loss).
    Min,
    /// Higher metric values are better (e.g., F1 or UAS/LAS score).
    Max,
}

/// Metric-driven scheduler that reduces the learning rate by `factor` when progress plateaus.
#[derive(Debug, Clone, PartialEq)]
pub struct ReduceOnPlateauLr {
    mode: PlateauMode,
    factor: f64,
    patience: u64,
    cooldown: u64,
    threshold: f64,
    min_lr: f64,
    step_count: u64,
    current_lr: f64,
    best: Option<f64>,
    num_bad_epochs: u64,
    cooldown_counter: u64,
}

impl ReduceOnPlateauLr {
    /// Creates a [`ReduceOnPlateauLr`] scheduler.
    ///
    /// Requires `0.0 < factor < 1.0`, `threshold >= 0.0`, and `0.0 <= min_lr <= initial_lr`.
    pub fn new(
        initial_lr: f64,
        mode: PlateauMode,
        factor: f64,
        patience: u64,
        cooldown: u64,
        threshold: f64,
        min_lr: f64,
    ) -> Result<Self> {
        validate_non_negative_lr(initial_lr, "ReduceOnPlateauLr::initial_lr")?;
        validate_non_negative_lr(min_lr, "ReduceOnPlateauLr::min_lr")?;
        if min_lr > initial_lr {
            return Err(StanzaError::optimizer(format!(
                "ReduceOnPlateauLr requires min_lr ({min_lr}) <= initial_lr ({initial_lr})"
            )));
        }
        if !factor.is_finite() || factor <= 0.0 || factor >= 1.0 {
            return Err(StanzaError::optimizer(format!(
                "ReduceOnPlateauLr requires 0.0 < factor < 1.0, got {factor}"
            )));
        }
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(StanzaError::optimizer(format!(
                "ReduceOnPlateauLr requires finite threshold >= 0.0, got {threshold}"
            )));
        }
        Ok(Self {
            mode,
            factor,
            patience,
            cooldown,
            threshold,
            min_lr,
            step_count: 0,
            current_lr: initial_lr,
            best: None,
            num_bad_epochs: 0,
            cooldown_counter: 0,
        })
    }

    fn is_better(&self, candidate: f64, best: f64) -> bool {
        match self.mode {
            PlateauMode::Min => candidate < best - self.threshold,
            PlateauMode::Max => candidate > best + self.threshold,
        }
    }
}

impl LrScheduler for ReduceOnPlateauLr {
    fn kind(&self) -> &'static str {
        "reduce_on_plateau"
    }

    fn step(&mut self, metric: Option<f64>) -> Result<f64> {
        // DD:DQ-113 — ReduceOnPlateauLr requires a finite metric value on every step and rejects None with E405.
        let value = metric.ok_or_else(|| {
            StanzaError::optimizer("ReduceOnPlateauLr::step requires Some(metric), got None")
        })?;
        if !value.is_finite() {
            return Err(StanzaError::optimizer(format!(
                "ReduceOnPlateauLr::step requires a finite metric, got {value}"
            )));
        }
        self.step_count = self.step_count.saturating_add(1);

        let improved = match self.best {
            None => true,
            Some(best) => self.is_better(value, best),
        };

        if improved {
            self.best = Some(value);
            self.num_bad_epochs = 0;
            if self.cooldown_counter > 0 {
                self.cooldown_counter -= 1;
            }
        } else if self.cooldown_counter > 0 {
            self.cooldown_counter -= 1;
            self.num_bad_epochs = 0;
        } else {
            self.num_bad_epochs = self.num_bad_epochs.saturating_add(1);
            if self.num_bad_epochs > self.patience {
                self.current_lr = (self.current_lr * self.factor).max(self.min_lr);
                self.cooldown_counter = self.cooldown;
                self.num_bad_epochs = 0;
            }
        }

        Ok(self.current_lr)
    }

    fn current_lr(&self) -> f64 {
        self.current_lr
    }

    fn export_state(&self) -> SchedulerState {
        let mut scalars = BTreeMap::new();
        scalars.insert("num_bad_epochs".to_string(), self.num_bad_epochs as f64);
        scalars.insert("cooldown_counter".to_string(), self.cooldown_counter as f64);
        if let Some(best) = self.best {
            scalars.insert("best".to_string(), best);
        }
        let mut flags = BTreeMap::new();
        flags.insert("has_best".to_string(), self.best.is_some());
        SchedulerState {
            kind: self.kind().to_string(),
            step: self.step_count,
            current_lr: self.current_lr,
            scalars,
            flags,
        }
    }

    fn load_state(&mut self, state: &SchedulerState) -> Result<()> {
        validate_scheduler_kind(self.kind(), state)?;
        validate_non_negative_lr(state.current_lr, "ReduceOnPlateauLr::current_lr")?;
        let has_best = state.flags.get("has_best").copied().unwrap_or(false);
        let best = if has_best {
            let val = state.scalars.get("best").copied().ok_or_else(|| {
                StanzaError::optimizer("ReduceOnPlateauLr state missing 'best' scalar")
            })?;
            if !val.is_finite() {
                return Err(StanzaError::optimizer(
                    "ReduceOnPlateauLr state has non-finite 'best' scalar",
                ));
            }
            Some(val)
        } else {
            None
        };
        let bad = state.scalars.get("num_bad_epochs").copied().unwrap_or(0.0);
        let cool = state
            .scalars
            .get("cooldown_counter")
            .copied()
            .unwrap_or(0.0);
        if !bad.is_finite() || bad < 0.0 || !cool.is_finite() || cool < 0.0 {
            return Err(StanzaError::optimizer(
                "ReduceOnPlateauLr state has invalid counter values",
            ));
        }
        self.step_count = state.step;
        self.current_lr = state.current_lr;
        self.best = best;
        self.num_bad_epochs = bad as u64;
        self.cooldown_counter = cool as u64;
        Ok(())
    }
}

fn validate_non_negative_lr(lr: f64, label: &str) -> Result<()> {
    if !lr.is_finite() || lr < 0.0 {
        return Err(StanzaError::optimizer(format!(
            "{label} must be finite and >= 0.0, got {lr}"
        )));
    }
    Ok(())
}

fn validate_scheduler_kind(expected: &str, state: &SchedulerState) -> Result<()> {
    if state.kind != expected {
        return Err(StanzaError::optimizer(format!(
            "scheduler state kind mismatch: expected '{expected}', got '{}'",
            state.kind
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn scheduler_types_are_send_and_sync() {
        assert_send_sync::<SchedulerState>();
        assert_send_sync::<ConstantLr>();
        assert_send_sync::<StepLr>();
        assert_send_sync::<LinearWarmupCosineLr>();
        assert_send_sync::<ReduceOnPlateauLr>();
        assert_send_sync::<PlateauMode>();
    }

    #[test]
    fn constant_step_and_warmup_cosine_schedules_and_state_round_trip_work() {
        let mut constant = ConstantLr::new(0.01).expect("const");
        assert!((constant.step(None).expect("s1") - 0.01).abs() < 1e-12);
        let st = constant.export_state();
        let json = st.to_json_string_pretty().expect("json");
        let back = SchedulerState::from_json_str(&json).expect("back");
        assert_eq!(st, back);

        let mut step_lr = StepLr::new(0.1, 2, 0.5).expect("step");
        assert!((step_lr.step(None).expect("1") - 0.1).abs() < 1e-12);
        assert!((step_lr.step(None).expect("2") - 0.05).abs() < 1e-12);
        assert!((step_lr.step(None).expect("3") - 0.05).abs() < 1e-12);
        assert!((step_lr.step(None).expect("4") - 0.025).abs() < 1e-12);

        let mut cosine = LinearWarmupCosineLr::new(0.1, 0.01, 2, 6).expect("cos");
        assert!((cosine.step(None).expect("w1") - 0.05).abs() < 1e-12);
        assert!((cosine.step(None).expect("w2") - 0.1).abs() < 1e-12);
        let mid_state = cosine.export_state();
        let lr3 = cosine.step(None).expect("d3");
        let lr4 = cosine.step(None).expect("d4");
        assert!(lr3 < 0.1 && lr4 < lr3);

        let mut resumed = LinearWarmupCosineLr::new(0.1, 0.01, 2, 6).expect("cos2");
        resumed.load_state(&mid_state).expect("load");
        assert!((resumed.step(None).expect("r3") - lr3).abs() < 1e-12);
        assert!((resumed.step(None).expect("r4") - lr4).abs() < 1e-12);
        let _ = resumed.step(None).expect("r5");
        assert!((resumed.step(None).expect("r6") - 0.01).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_requires_metric_and_decays_after_patience() {
        let mut plateau =
            ReduceOnPlateauLr::new(0.1, PlateauMode::Min, 0.5, 1, 1, 1e-4, 0.01).expect("p");
        let missing_err = plateau.step(None).expect_err("none");
        assert_eq!(missing_err.code(), "E405");

        assert!((plateau.step(Some(1.0)).expect("e1") - 0.1).abs() < 1e-12);
        assert!((plateau.step(Some(1.0)).expect("e2 bad 1") - 0.1).abs() < 1e-12);
        // patience = 1, so second bad epoch triggers decay
        assert!((plateau.step(Some(1.0)).expect("e3 bad 2 -> decay") - 0.05).abs() < 1e-12);
        let saved = plateau.export_state();
        let mut restored =
            ReduceOnPlateauLr::new(0.1, PlateauMode::Min, 0.5, 1, 1, 1e-4, 0.01).expect("p2");
        restored.load_state(&saved).expect("load");
        assert!((restored.current_lr() - 0.05).abs() < 1e-12);
    }
}
