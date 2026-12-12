//! Neural processor registry bundles and pipeline option builders (`DQ-144`, `DQ-156`).
//!
//! Explicitly wires the five core Universal Dependencies neural processor factories
//! (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`) and the four applied neural processor
//! factories (`ner`, `sentiment`, `langid`, `morphseg`) into layer-4 [`ProcessorRegistry`]
//! without any global mutable state or import-time side effects.

// DD:DQ-144 — Provides register_ud_models, register_models, default_registry, default_pipeline_options, and default_multilingual_options without global state.
// DD:DQ-156 — Adds register_applied_models (ner, sentiment, langid, morphseg) and expands register_models to nine neural processor factories.
// DD:DQ-84 — Rejects duplicate factory registrations atomically with StanzaError::Pipeline (E301).

use stanza_infra::Result;
use stanza_pipeline::{MultilingualPipelineOptions, PipelineOptions, ProcessorRegistry};

use crate::depparse::DepparseProcessorFactory;
use crate::langid::LangIdProcessorFactory;
use crate::lemma::LemmaProcessorFactory;
use crate::morphseg::MorphSegProcessorFactory;
use crate::mwt::MwtProcessorFactory;
use crate::ner::NerProcessorFactory;
use crate::pos::PosProcessorFactory;
use crate::sentiment::SentimentProcessorFactory;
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

/// Registers the four applied neural processor factories (`ner`, `sentiment`, `langid`,
/// `morphseg`) atomically into `registry`.
///
/// # Errors
///
/// Returns [`stanza_infra::StanzaError::Pipeline`] (`E301`) if any of the four default
/// `(processor, None)` keys is already registered in `registry`, leaving `registry` unmodified.
pub fn register_applied_models(registry: &mut ProcessorRegistry) -> Result<()> {
    // DD:DQ-156 — Registers applied neural processor factories atomically with duplicate rejection.
    let mut bundle = ProcessorRegistry::empty();
    bundle.register(NerProcessorFactory)?;
    bundle.register(SentimentProcessorFactory)?;
    bundle.register(LangIdProcessorFactory)?;
    bundle.register(MorphSegProcessorFactory)?;
    registry.merge(&bundle)
}

/// Registers all currently implemented layer-6 neural processor factories into `registry`
/// (five core UD factories plus four applied factories, nine total).
///
/// # Errors
///
/// Returns [`stanza_infra::StanzaError::Pipeline`] (`E301`) on duplicate registration,
/// leaving `registry` unchanged.
pub fn register_models(registry: &mut ProcessorRegistry) -> Result<()> {
    let mut bundle = ProcessorRegistry::empty();
    register_ud_models(&mut bundle)?;
    register_applied_models(&mut bundle)?;
    registry.merge(&bundle)
}

/// Constructs a fresh [`ProcessorRegistry`] pre-populated with layer-4 built-in processors
/// (`tokenize/pretokenized`, `lemma/identity`) and all nine layer-6 neural processor factories
/// (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`, `ner`, `sentiment`, `langid`, `morphseg`).
pub fn default_registry() -> ProcessorRegistry {
    let mut registry = ProcessorRegistry::with_builtins();
    let res = register_models(&mut registry);
    // INVARIANT: Built-in variant keys (`tokenize/pretokenized`, `lemma/identity`) are strictly disjoint from default layer-6 `(name, None)` keys.
    res.expect("built-in and default layer-6 processor keys are disjoint");
    registry
}

/// Constructs [`PipelineOptions`] for `lang` pre-wired with [`default_registry`].
pub fn default_pipeline_options(lang: impl Into<String>) -> PipelineOptions {
    PipelineOptions::new(lang).with_registry(default_registry())
}

/// Constructs [`MultilingualPipelineOptions`] pre-wired with [`default_registry`], including
/// the built-in neural `langid` factory for automatic language detection.
pub fn default_multilingual_options() -> MultilingualPipelineOptions {
    MultilingualPipelineOptions::new().with_registry(default_registry())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_registry_contains_builtins_and_nine_neural_factories() {
        let reg = default_registry();
        for name in [
            "tokenize",
            "mwt",
            "pos",
            "lemma",
            "depparse",
            "ner",
            "sentiment",
            "langid",
            "morphseg",
        ] {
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
        let err_app = register_applied_models(&mut reg)
            .expect_err("duplicate applied registration must fail");
        assert_eq!(err_app.code(), "E301");

        // Pre-register only "pos" and verify failed register_ud_models leaves "tokenize" unregistered.
        let mut partial = ProcessorRegistry::empty();
        partial.register(PosProcessorFactory).unwrap();
        let err2 =
            register_ud_models(&mut partial).expect_err("partial collision must return E301");
        assert_eq!(err2.code(), "E301");
        assert!(partial.contains("pos", None));
        assert!(!partial.contains("tokenize", None));
        assert!(!partial.contains("mwt", None));

        // Pre-register only "langid" and verify failed register_models leaves all other 8 unregistered.
        let mut partial_all = ProcessorRegistry::empty();
        partial_all.register(LangIdProcessorFactory).unwrap();
        let err3 =
            register_models(&mut partial_all).expect_err("partial collision must return E301");
        assert_eq!(err3.code(), "E301");
        assert!(partial_all.contains("langid", None));
        assert!(!partial_all.contains("tokenize", None));
        assert!(!partial_all.contains("ner", None));
        assert!(!partial_all.contains("sentiment", None));
        assert!(!partial_all.contains("morphseg", None));
    }

    #[test]
    fn default_options_builders_return_valid_instances() {
        let opts = default_pipeline_options("en");
        assert_eq!(opts.lang(), "en");
        let _multi = default_multilingual_options();
    }
}
