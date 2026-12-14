//! Object-safe, `Send + Sync` execution contracts for pipeline processors and factories.

// DD:DQ-78 — Defines object-safe Send + Sync Processor and ProcessorFactory traits.
// DD:DQ-76 — Verifies thread-safety across dynamic processor and factory trait objects.

use std::fmt;

use stanza_resf_doc::Document;
use stanza_resf_infra::error::Result;

use crate::config::ProcessorConfig;
use crate::context::ProcessorContext;
use crate::requirements::Requirement;

// DD:DQ-269 — Adds 4-part Rustdoc to Processor and ProcessorFactory traits.
/// Object-safe, thread-safe execution contract implemented by every pipeline processor.
///
/// Built-in non-neural processors, layer-6 neural task processors, and custom user
/// processors all implement this trait to annotate [`Document`] instances in place.
///
/// # Thread Safety
///
/// Implementations must be `Send + Sync` so a single loaded [`crate::Pipeline`] can serve concurrent
/// inference threads without mutating model weights.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces Python `Processor` inheritance and mutable attribute bags with a static trait
/// boundary declaring explicit [`Requirement`] dependencies.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::Document;
/// use stanza_resf_pipeline::{IdentityLemmatizer, PretokenizedTokenizer, Processor};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let mut doc = Document::with_text(Vec::new(), "Hello world");
/// PretokenizedTokenizer::new().process(&mut doc)?;
/// IdentityLemmatizer::new().process(&mut doc)?;
/// assert_eq!(doc.sentences()[0].words().next().and_then(|w| w.lemma()), Some("Hello"));
/// # Ok(())
/// # }
/// ```
pub trait Processor: Send + Sync {
    /// Returns the canonical lowercase processor name (for example `"tokenize"` or `"lemma"`).
    fn name(&self) -> &str;

    /// Returns the optional variant name (for example `Some("pretokenized")`), or `None` for the default implementation.
    fn variant(&self) -> Option<&str> {
        None
    }

    /// Returns the prerequisite annotations required before this processor runs.
    fn requires(&self) -> &[Requirement];

    /// Returns the annotations produced by this processor.
    fn provides(&self) -> &[Requirement];

    /// Annotates a single [`Document`] in place.
    ///
    /// # Errors
    ///
    /// Returns a [`stanza_resf_infra::StanzaError`] (typically [`stanza_resf_infra::StanzaError::Processor`]
    /// with code `E303`) if processing fails.
    fn process(&self, doc: &mut Document) -> Result<()>;

    /// Annotates a slice of [`Document`] values in order.
    ///
    /// The default implementation invokes [`Processor::process`] sequentially on each document.
    /// Neural processors may override this method to batch sentences across documents.
    ///
    /// # Errors
    ///
    /// Stops at and propagates the first error returned while processing a document.
    fn bulk_process(&self, docs: &mut [Document]) -> Result<()> {
        for doc in docs {
            self.process(doc)?;
        }
        Ok(())
    }
}

/// Object-safe, thread-safe factory contract used to validate requirements and instantiate [`Processor`]s.
///
/// Separating factory registration from processor instantiation allows pipelines to validate
/// conditional prerequisites and compute execution order before loading model weights.
///
/// # Thread Safety
///
/// Implementations must be `Send + Sync` so factories can be stored inside a shared
/// [`crate::ProcessorRegistry`].
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces `@register_processor` import-time side effects with explicit factory registration.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_pipeline::{IdentityLemmatizerFactory, ProcessorFactory};
///
/// let factory = IdentityLemmatizerFactory;
/// assert_eq!(factory.name(), "lemma");
/// assert_eq!(factory.variant(), Some("identity"));
/// assert!(!factory.requires_model_download());
/// ```
pub trait ProcessorFactory: Send + Sync {
    /// Returns the canonical lowercase processor name handled by this factory.
    fn name(&self) -> &str;

    /// Returns the optional variant name handled by this factory, or `None` for the default implementation.
    fn variant(&self) -> Option<&str> {
        None
    }

    /// Returns whether this factory requires downloadable model artifacts from layer-3 resources.
    ///
    /// Defaults to `true`. Non-neural built-in or external processors override this to `false`.
    fn requires_model_download(&self) -> bool {
        true
    }

    /// Computes the prerequisites required for the given [`ProcessorConfig`] prior to model loading.
    ///
    /// # Errors
    ///
    /// Returns [`stanza_resf_infra::StanzaError::Config`] (`E005`) if conditional requirement options
    /// in `config` have invalid types.
    fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>>;

    /// Computes the annotations provided for the given [`ProcessorConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`stanza_resf_infra::StanzaError::Config`] (`E005`) if configuration options are invalid.
    fn provides(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>>;

    /// Builds a ready-to-run [`Processor`] instance using `config` and shared `ctx`.
    ///
    /// # Errors
    ///
    /// Returns a [`stanza_resf_infra::StanzaError`] if configuration validation or resource/model
    /// initialization fails.
    fn build(&self, config: &ProcessorConfig, ctx: &ProcessorContext)
    -> Result<Box<dyn Processor>>;
}

impl fmt::Debug for dyn Processor + '_ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Processor")
            .field("name", &self.name())
            .field("variant", &self.variant())
            .finish()
    }
}

impl fmt::Debug for dyn ProcessorFactory + '_ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessorFactory")
            .field("name", &self.name())
            .field("variant", &self.variant())
            .field("requires_model_download", &self.requires_model_download())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_infra::constants::ProcessorName;
    use stanza_resf_infra::error::StanzaError;
    use std::sync::Arc;

    fn assert_send_sync<T: Send + Sync>() {}

    struct TagLangProcessor {
        lang: String,
        requires: Vec<Requirement>,
        provides: Vec<Requirement>,
    }

    impl Processor for TagLangProcessor {
        fn name(&self) -> &str {
            "tag_lang"
        }

        fn requires(&self) -> &[Requirement] {
            &self.requires
        }

        fn provides(&self) -> &[Requirement] {
            &self.provides
        }

        fn process(&self, doc: &mut Document) -> Result<()> {
            if doc.text() == Some("FAIL") {
                return Err(StanzaError::processor(self.name(), "injected test failure"));
            }
            doc.set_lang(Some(self.lang.clone()));
            Ok(())
        }
    }

    struct TagLangFactory;

    impl ProcessorFactory for TagLangFactory {
        fn name(&self) -> &str {
            "tag_lang"
        }

        fn requires_model_download(&self) -> bool {
            false
        }

        fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            if config.get_bool("require_tokenize")?.unwrap_or(false) {
                Ok(vec![Requirement::from(ProcessorName::Tokenize)])
            } else {
                Ok(Vec::new())
            }
        }

        fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
            Ok(vec![Requirement::new("tag_lang")?])
        }

        fn build(
            &self,
            config: &ProcessorConfig,
            ctx: &ProcessorContext,
        ) -> Result<Box<dyn Processor>> {
            let requires = self.requires(config)?;
            let provides = self.provides(config)?;
            Ok(Box::new(TagLangProcessor {
                lang: ctx.lang().to_string(),
                requires,
                provides,
            }))
        }
    }

    #[test]
    fn processor_and_factory_trait_objects_are_object_safe_send_and_sync() {
        assert_send_sync::<Box<dyn Processor>>();
        assert_send_sync::<Arc<dyn Processor>>();
        assert_send_sync::<Box<dyn ProcessorFactory>>();
        assert_send_sync::<Arc<dyn ProcessorFactory>>();
    }

    #[test]
    fn factory_builds_processor_and_default_bulk_process_runs_sequentially() {
        let factory: Box<dyn ProcessorFactory> = Box::new(TagLangFactory);
        assert_eq!(factory.name(), "tag_lang");
        assert_eq!(factory.variant(), None);
        assert!(!factory.requires_model_download());

        let cfg = ProcessorConfig::new("tag_lang").with_option("require_tokenize", true);
        let ctx = ProcessorContext::new("ko");
        let proc_obj = factory.build(&cfg, &ctx).unwrap();

        assert_eq!(
            proc_obj.requires(),
            &[Requirement::from(ProcessorName::Tokenize)]
        );
        assert_eq!(
            proc_obj.provides(),
            &[Requirement::new("tag_lang").unwrap()]
        );

        let mut docs = vec![
            Document::with_text(Vec::new(), "hello"),
            Document::with_text(Vec::new(), "world"),
        ];
        proc_obj.bulk_process(&mut docs).unwrap();
        assert_eq!(docs[0].lang(), Some("ko"));
        assert_eq!(docs[1].lang(), Some("ko"));

        let mut failing = vec![
            Document::with_text(Vec::new(), "ok"),
            Document::with_text(Vec::new(), "FAIL"),
            Document::with_text(Vec::new(), "skipped"),
        ];
        let err = proc_obj.bulk_process(&mut failing).unwrap_err();
        assert_eq!(err.code(), "E303");
        assert_eq!(failing[0].lang(), Some("ko"));
        assert_eq!(failing[2].lang(), None);
    }
}
