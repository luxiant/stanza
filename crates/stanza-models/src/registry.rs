//! Neural processor registry bundles and pipeline option builders.
//!
//! Explicitly wires all eleven standard layer-6 neural processor factories covering every
//! [`stanza_resf_infra::constants::ProcessorName::ALL`] entry: five core Universal Dependencies
//! factories (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`), four applied factories
//! (`ner`, `sentiment`, `langid`, `morphseg`), and two structure/document factories
//! (`constituency`, `coref`) into layer-4 [`ProcessorRegistry`] without any global mutable
//! state or import-time side effects.

// DD:DQ-144 — Provides register_ud_models, register_models, default_registry, default_pipeline_options, and default_multilingual_options without global state.
// DD:DQ-156 — Adds register_applied_models (ner, sentiment, langid, morphseg).
// DD:DQ-166 — Adds register_structure_models (constituency, coref) and completes 11-factory register_models covering ProcessorName::ALL.
// DD:DQ-84 — Rejects duplicate factory registrations atomically with StanzaError::Pipeline (E301).

use stanza_resf_infra::Result;
use stanza_resf_pipeline::{MultilingualPipelineOptions, PipelineOptions, ProcessorRegistry};

use crate::constituency::ConstituencyProcessorFactory;
use crate::coref::CorefProcessorFactory;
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
/// Returns [`stanza_resf_infra::StanzaError::Pipeline`] (`E301`) if any of the five default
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
/// Returns [`stanza_resf_infra::StanzaError::Pipeline`] (`E301`) if any of the four default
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

/// Registers the two structure and document-level neural processor factories
/// (`constituency`, `coref`) atomically into `registry`.
///
/// # Errors
///
/// Returns [`stanza_resf_infra::StanzaError::Pipeline`] (`E301`) if either default
/// `(processor, None)` key is already registered in `registry`, leaving `registry` unmodified.
pub fn register_structure_models(registry: &mut ProcessorRegistry) -> Result<()> {
    // DD:DQ-166 — Registers constituency and coref neural processor factories atomically with E301 duplicate rejection.
    let mut bundle = ProcessorRegistry::empty();
    bundle.register(ConstituencyProcessorFactory)?;
    bundle.register(CorefProcessorFactory)?;
    registry.merge(&bundle)
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline examples to register_models, default_registry, default_pipeline_options, and default_multilingual_options.
/// Registers all eleven standard layer-6 neural processor factories into `registry`
/// (five core UD factories, four applied factories, and two structure/document factories,
/// covering every [`stanza_resf_infra::constants::ProcessorName::ALL`] entry).
///
/// # Errors
///
/// Returns [`stanza_resf_infra::StanzaError::Pipeline`] (`E301`) on duplicate registration,
/// leaving `registry` unchanged.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces implicit import-time decorator registration with an explicit registration call.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_models::register_models;
/// use stanza_resf_pipeline::ProcessorRegistry;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let mut reg = ProcessorRegistry::with_builtins();
/// register_models(&mut reg)?;
/// assert!(reg.contains("pos", None));
/// # Ok(())
/// # }
/// ```
pub fn register_models(registry: &mut ProcessorRegistry) -> Result<()> {
    let mut bundle = ProcessorRegistry::empty();
    register_ud_models(&mut bundle)?;
    register_applied_models(&mut bundle)?;
    register_structure_models(&mut bundle)?;
    registry.merge(&bundle)
}

/// Constructs a fresh [`ProcessorRegistry`] pre-populated with layer-4 built-in processors
/// (`tokenize/pretokenized`, `lemma/identity`) and all eleven layer-6 neural processor factories
/// (`tokenize`, `mwt`, `pos`, `lemma`, `depparse`, `ner`, `sentiment`, `langid`, `morphseg`,
/// `constituency`, `coref`, 13 total entries).
///
/// # Thread Safety
///
/// The returned [`ProcessorRegistry`] is `Clone + Send + Sync`.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_models::default_registry;
///
/// let reg = default_registry();
/// assert_eq!(reg.len(), 13);
/// assert!(reg.contains("tokenize", None));
/// assert!(reg.contains("lemma", Some("identity")));
/// ```
pub fn default_registry() -> ProcessorRegistry {
    let mut registry = ProcessorRegistry::with_builtins();
    let res = register_models(&mut registry);
    // INVARIANT: Built-in variant keys (`tokenize/pretokenized`, `lemma/identity`) are strictly disjoint from default layer-6 `(name, None)` keys.
    res.expect("built-in and default layer-6 processor keys are disjoint");
    registry
}

/// Constructs [`PipelineOptions`] for `lang` pre-wired with [`default_registry`].
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Equivalent to initializing `stanza.Pipeline(lang=lang)` with the full standard processor
/// factory set, ready to pass to `Pipeline::with_options`.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_models::default_pipeline_options;
///
/// let opts = default_pipeline_options("en");
/// assert_eq!(opts.lang(), "en");
/// ```
pub fn default_pipeline_options(lang: impl Into<String>) -> PipelineOptions {
    PipelineOptions::new(lang).with_registry(default_registry())
}

/// Constructs [`MultilingualPipelineOptions`] pre-wired with [`default_registry`], including
/// the built-in neural `langid` factory for automatic language detection.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_models::default_multilingual_options;
///
/// let opts = default_multilingual_options().with_max_cache_size(4);
/// assert_eq!(opts.max_cache_size(), 4);
/// ```
pub fn default_multilingual_options() -> MultilingualPipelineOptions {
    MultilingualPipelineOptions::new().with_registry(default_registry())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_registry_contains_builtins_and_all_eleven_neural_factories() {
        let reg = default_registry();
        for proc in stanza_resf_infra::constants::ProcessorName::ALL {
            assert!(
                reg.contains(proc.as_str(), None),
                "default_registry missing factory '{}'",
                proc.as_str()
            );
            assert!(
                reg.resolve(proc.as_str(), None).is_ok(),
                "default_registry failed to resolve factory '{}'",
                proc.as_str()
            );
        }
        assert!(reg.contains("tokenize", Some("pretokenized")));
        assert!(reg.contains("lemma", Some("identity")));
        assert_eq!(reg.len(), 13);
    }

    #[test]
    fn duplicate_registration_returns_e301_atomically() {
        let mut reg = default_registry();
        let err = register_ud_models(&mut reg).expect_err("duplicate UD registration must fail");
        assert_eq!(err.code(), "E301");
        let err_app = register_applied_models(&mut reg)
            .expect_err("duplicate applied registration must fail");
        assert_eq!(err_app.code(), "E301");
        let err_struct = register_structure_models(&mut reg)
            .expect_err("duplicate structure registration must fail");
        assert_eq!(err_struct.code(), "E301");

        // Pre-register only "pos" and verify failed register_ud_models leaves "tokenize" unregistered.
        let mut partial = ProcessorRegistry::empty();
        partial.register(PosProcessorFactory).unwrap();
        let err2 =
            register_ud_models(&mut partial).expect_err("partial collision must return E301");
        assert_eq!(err2.code(), "E301");
        assert!(partial.contains("pos", None));
        assert!(!partial.contains("tokenize", None));
        assert!(!partial.contains("mwt", None));

        // Pre-register only "coref" and verify failed register_structure_models leaves "constituency" unregistered.
        let mut partial_struct = ProcessorRegistry::empty();
        partial_struct.register(CorefProcessorFactory).unwrap();
        let err_s = register_structure_models(&mut partial_struct)
            .expect_err("partial structure collision must return E301");
        assert_eq!(err_s.code(), "E301");
        assert!(partial_struct.contains("coref", None));
        assert!(!partial_struct.contains("constituency", None));

        // Pre-register only "langid" and verify failed register_models leaves all other 10 unregistered.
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
        assert!(!partial_all.contains("constituency", None));
        assert!(!partial_all.contains("coref", None));
    }

    #[test]
    fn default_options_builders_return_valid_instances() {
        let opts = default_pipeline_options("en");
        assert_eq!(opts.lang(), "en");
        let _multi = default_multilingual_options();
    }
}
