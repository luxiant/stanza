//! First-stage neural processor registry bundle and pipeline option builders.
//!
//! Explicitly wires the five core Universal Dependencies neural processor factories
//! (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`) into layer-4 [`ProcessorRegistry`]
//! without any global mutable state or import-time side effects.

// DD:DQ-144 — Provides register_ud_models, register_models, default_registry, default_pipeline_options, and default_multilingual_options without global state.
// DD:DQ-84 — Rejects duplicate factory registrations with StanzaError::Pipeline (E301).

use stanza_infra::Result;
use stanza_pipeline::{MultilingualPipelineOptions, PipelineOptions, ProcessorRegistry};

use crate::depparse::DepparseProcessorFactory;
use crate::lemma::LemmaProcessorFactory;
use crate::mwt::MwtProcessorFactory;
use crate::pos::PosProcessorFactory;
use crate::tokenize::TokenizeProcessorFactory;

/// Registers the five core Universal Dependencies neural processor factories
/// (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`) into `registry`.
///
/// # Errors
///
/// Returns [`stanza_infra::StanzaError::Pipeline`] (`E301`) if any of the five default
/// `(processor, None)` keys is already registered in `registry`.
pub fn register_ud_models(registry: &mut ProcessorRegistry) -> Result<()> {
    // DD:DQ-144 — Registers core UD neural processor factories atomically with duplicate rejection.
    let mut bundle = ProcessorRegistry::empty();
    bundle.register(TokenizeProcessorFactory)?;
    bundle.register(MwtProcessorFactory)?;
    bundle.register(PosProcessorFactory)?;
    bundle.register(LemmaProcessorFactory)?;
    bundle.register(DepparseProcessorFactory)?;
    registry.merge(&bundle)
}

/// Registers all currently implemented layer-6 neural processor factories into `registry`.
///
/// In `models-1`, this delegates directly to [`register_ud_models`]; subsequent phases
/// extend this bundle additively without breaking existing callers.
///
/// # Errors
///
/// Returns [`stanza_infra::StanzaError::Pipeline`] (`E301`) on duplicate registration.
pub fn register_models(registry: &mut ProcessorRegistry) -> Result<()> {
    register_ud_models(registry)
}

/// Constructs a fresh [`ProcessorRegistry`] pre-populated with layer-4 built-in processors
/// (`tokenize/pretokenized`, `lemma/identity`) and all layer-6 neural processor factories.
pub fn default_registry() -> ProcessorRegistry {
    let mut registry = ProcessorRegistry::with_builtins();
    // INVARIANT: Built-in variant keys (`tokenize/pretokenized`, `lemma/identity`) are strictly disjoint from default UD `(name, None)` keys.
    register_models(&mut registry).expect("built-in and default UD processor keys are disjoint");
    registry
}

/// Constructs [`PipelineOptions`] for `lang` pre-wired with [`default_registry`].
pub fn default_pipeline_options(lang: impl Into<String>) -> PipelineOptions {
    PipelineOptions::new(lang).with_registry(default_registry())
}

/// Constructs [`MultilingualPipelineOptions`] pre-wired with [`default_registry`].
pub fn default_multilingual_options() -> MultilingualPipelineOptions {
    MultilingualPipelineOptions::new().with_registry(default_registry())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_registry_contains_builtins_and_five_ud_factories() {
        let reg = default_registry();
        for name in ["tokenize", "mwt", "pos", "lemma", "depparse"] {
            assert!(
                reg.contains(name, None),
                "default_registry missing factory '{name}'"
            );
        }
        assert!(reg.contains("tokenize", Some("pretokenized")));
        assert!(reg.contains("lemma", Some("identity")));
    }

    #[test]
    fn duplicate_registration_returns_e301_atomically() {
        let mut reg = default_registry();
        let err = register_ud_models(&mut reg).expect_err("duplicate UD registration must fail");
        assert_eq!(err.code(), "E301");

        // Pre-register only "pos" and verify failed bundle registration leaves "tokenize" unregistered.
        let mut partial = ProcessorRegistry::empty();
        partial.register(PosProcessorFactory).unwrap();
        let err2 =
            register_ud_models(&mut partial).expect_err("partial collision must return E301");
        assert_eq!(err2.code(), "E301");
        assert!(partial.contains("pos", None));
        assert!(!partial.contains("tokenize", None));
        assert!(!partial.contains("mwt", None));
    }

    #[test]
    fn default_options_builders_return_valid_instances() {
        let opts = default_pipeline_options("en");
        assert_eq!(opts.lang(), "en");
        let _multi = default_multilingual_options();
    }
}
