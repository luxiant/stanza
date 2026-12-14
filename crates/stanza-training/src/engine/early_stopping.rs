//! Serializable early-stopping configuration and state tracking inspired by Burn.

// DD:DQ-199 — Reports invalid early-stopping hyperparameters and non-finite metrics via E510.
// DD:DQ-200 — Keeps all public types Send + Sync without external concrete types.
// DD:DQ-204 — Provides serializable EarlyStoppingConfig and EarlyStoppingState for checkpoint resume.

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

const DEFAULT_PATIENCE: usize = 5;
const DEFAULT_METRIC_NAME: &str = "val_loss";

/// Optimization direction for monitored training or validation metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MetricDirection {
    /// Lower metric values are better (e.g., validation loss).
    #[default]
    Minimize,
    /// Higher metric values are better (e.g., F1, LAS, or accuracy).
    Maximize,
}

impl MetricDirection {
    /// Returns `true` when `candidate` strictly improves on `best` by more than `min_delta`.
    pub fn is_improvement(self, candidate: f64, best: f64, min_delta: f64) -> bool {
        match self {
            Self::Minimize => candidate < best - min_delta,
            Self::Maximize => candidate > best + min_delta,
        }
    }
}

/// Configuration controlling patience-based early stopping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EarlyStoppingConfig {
    /// Name of the metric to monitor (e.g., `"val_loss"`, `"las"`, `"f1"`).
    pub metric_name: String,
    /// Optimization direction ([`MetricDirection::Minimize`] or [`MetricDirection::Maximize`]).
    pub direction: MetricDirection,
    /// Number of consecutive non-improving evaluations before triggering stop (must be `>= 1`).
    pub patience: usize,
    /// Minimum absolute improvement required to reset patience (finite and `>= 0.0`).
    pub min_delta: f64,
    /// Number of initial epochs during which early stopping will not trigger.
    pub warmup_epochs: usize,
}

impl Default for EarlyStoppingConfig {
    fn default() -> Self {
        Self {
            metric_name: DEFAULT_METRIC_NAME.to_string(),
            direction: MetricDirection::Minimize,
            patience: DEFAULT_PATIENCE,
            min_delta: 0.0,
            warmup_epochs: 0,
        }
    }
}

impl EarlyStoppingConfig {
    /// Creates an [`EarlyStoppingConfig`] monitoring `metric_name` with the given `direction` and `patience`.
    pub fn new(
        metric_name: impl Into<String>,
        direction: MetricDirection,
        patience: usize,
    ) -> Self {
        Self {
            metric_name: metric_name.into(),
            direction,
            patience,
            min_delta: 0.0,
            warmup_epochs: 0,
        }
    }

    /// Sets [`Self::min_delta`].
    pub const fn with_min_delta(mut self, min_delta: f64) -> Self {
        self.min_delta = min_delta;
        self
    }

    /// Sets [`Self::warmup_epochs`].
    pub const fn with_warmup_epochs(mut self, warmup_epochs: usize) -> Self {
        self.warmup_epochs = warmup_epochs;
        self
    }

    /// Validates early-stopping hyperparameters, returning `E510` on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.metric_name.trim().is_empty() {
            return Err(StanzaError::training(
                "EarlyStoppingConfig::metric_name must not be empty",
            ));
        }
        if self.patience == 0 {
            return Err(StanzaError::training(
                "EarlyStoppingConfig::patience must be >= 1",
            ));
        }
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            return Err(StanzaError::training(format!(
                "EarlyStoppingConfig::min_delta must be finite and >= 0.0, got {}",
                self.min_delta
            )));
        }
        Ok(())
    }
}

/// Outcome of a single [`EarlyStoppingState::observe`] update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct EarlyStoppingDecision {
    /// `true` if the observed metric established a new best value.
    pub improved: bool,
    /// `true` if the patience limit was reached and training should stop.
    pub should_stop: bool,
}

/// Serializable runtime state for patience-based early stopping.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EarlyStoppingState {
    /// Best metric value observed so far.
    pub best_value: Option<f64>,
    /// 1-indexed epoch in which [`Self::best_value`] was observed.
    pub best_epoch: Option<usize>,
    /// Number of consecutive evaluations without sufficient improvement.
    pub epochs_without_improvement: usize,
    /// Whether early stopping has triggered.
    pub stopped: bool,
}

impl EarlyStoppingState {
    /// Creates a fresh [`EarlyStoppingState`] with no recorded observations.
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates state with a new metric observation for 1-indexed `epoch`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Training`] (`E510`) if `config` is invalid or `value` is non-finite.
    pub fn observe(
        &mut self,
        config: &EarlyStoppingConfig,
        epoch: usize,
        value: f64,
    ) -> Result<EarlyStoppingDecision> {
        config.validate()?;
        if !value.is_finite() {
            return Err(StanzaError::training(format!(
                "early stopping received non-finite metric '{}' value: {value}",
                config.metric_name
            )));
        }

        let improved = match self.best_value {
            None => true,
            Some(best) => config
                .direction
                .is_improvement(value, best, config.min_delta),
        };

        if improved {
            self.best_value = Some(value);
            self.best_epoch = Some(epoch);
            self.epochs_without_improvement = 0;
            return Ok(EarlyStoppingDecision {
                improved: true,
                should_stop: false,
            });
        }

        if epoch <= config.warmup_epochs {
            return Ok(EarlyStoppingDecision {
                improved: false,
                should_stop: false,
            });
        }

        self.epochs_without_improvement = self.epochs_without_improvement.saturating_add(1);
        let should_stop = self.epochs_without_improvement >= config.patience;
        if should_stop {
            self.stopped = true;
        }
        Ok(EarlyStoppingDecision {
            improved: false,
            should_stop,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn early_stopping_types_are_send_and_sync() {
        assert_send_sync::<MetricDirection>();
        assert_send_sync::<EarlyStoppingConfig>();
        assert_send_sync::<EarlyStoppingDecision>();
        assert_send_sync::<EarlyStoppingState>();
    }

    #[test]
    fn early_stopping_patience_warmup_and_round_trip_work() {
        let cfg = EarlyStoppingConfig::new("val_loss", MetricDirection::Minimize, 2)
            .with_min_delta(0.01)
            .with_warmup_epochs(1);
        let mut state = EarlyStoppingState::new();

        let d1 = state.observe(&cfg, 1, 1.0).unwrap();
        assert!(d1.improved && !d1.should_stop);

        // Epoch 2 improves beyond min_delta.
        let d2 = state.observe(&cfg, 2, 0.90).unwrap();
        assert!(d2.improved && !d2.should_stop);

        // Epoch 3 improves less than min_delta -> 1 bad epoch.
        let d3 = state.observe(&cfg, 3, 0.895).unwrap();
        assert!(!d3.improved && !d3.should_stop);
        assert_eq!(state.epochs_without_improvement, 1);

        // Serialize and restore state mid-run.
        let json = stanza_resf_infra::serde::to_json_string_pretty(&state).unwrap();
        let mut restored: EarlyStoppingState =
            stanza_resf_infra::serde::from_json_str(&json).unwrap();
        assert_eq!(restored, state);

        // Epoch 4 fails again -> hits patience=2 and triggers stop.
        let d4 = restored.observe(&cfg, 4, 0.92).unwrap();
        assert!(!d4.improved && d4.should_stop);
        assert!(restored.stopped);
        assert_eq!(restored.best_epoch, Some(2));
        assert_eq!(restored.best_value, Some(0.90));
    }

    #[test]
    fn early_stopping_rejects_invalid_config_and_non_finite_metrics() {
        let bad_cfg = EarlyStoppingConfig::new("val_loss", MetricDirection::Minimize, 0);
        assert_eq!(bad_cfg.validate().unwrap_err().code(), "E510");

        let ok_cfg = EarlyStoppingConfig::new("f1", MetricDirection::Maximize, 3);
        let mut state = EarlyStoppingState::new();
        assert_eq!(
            state.observe(&ok_cfg, 1, f64::NAN).unwrap_err().code(),
            "E510"
        );
    }
}
