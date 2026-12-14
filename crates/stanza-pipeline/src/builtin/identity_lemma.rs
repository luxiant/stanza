//! Non-neural identity lemmatizer (`lemma`, variant `"identity"`).

// DD:DQ-85 — Implements IdentityLemmatizer and IdentityLemmatizerFactory copying surface text to lemma.
// DD:DQ-78 — Implements object-safe Send + Sync Processor and ProcessorFactory contracts.

use stanza_resf_doc::Document;
use stanza_resf_infra::constants::{LEMMA, ProcessorName};
use stanza_resf_infra::error::Result;
use stanza_resf_resources::resolver::IDENTITY_LEMMA_PACKAGE;

use crate::config::ProcessorConfig;
use crate::context::ProcessorContext;
use crate::processor::{Processor, ProcessorFactory};
use crate::requirements::Requirement;

/// Canonical variant identifier for [`IdentityLemmatizer`].
pub const IDENTITY_VARIANT: &str = IDENTITY_LEMMA_PACKAGE;

/// Non-neural lemmatizer that copies each regular word's surface form into its `lemma` field.
///
/// Mirrors Stanford Stanza's `lemma_use_identity=True` / `lemma="identity"` behavior:
/// Enhanced UD empty nodes (`Sentence::empty_words`) are left untouched, and empty surface
/// forms are mapped through `"_"` so CoNLL-U normalization never stores empty lemma strings.
#[derive(Debug, Clone)]
pub struct IdentityLemmatizer {
    requires: Vec<Requirement>,
    provides: Vec<Requirement>,
}

impl Default for IdentityLemmatizer {
    fn default() -> Self {
        Self::new()
    }
}

impl IdentityLemmatizer {
    /// Creates an [`IdentityLemmatizer`] requiring `tokenize` and providing `lemma`.
    pub fn new() -> Self {
        Self::with_pretagged(false)
    }

    /// Creates an [`IdentityLemmatizer`] with conditional `pretagged` requirement handling.
    ///
    /// When `pretagged` is `true`, `requires()` is empty; otherwise `requires()` contains `tokenize`.
    pub fn with_pretagged(pretagged: bool) -> Self {
        let requires = if pretagged {
            Vec::new()
        } else {
            vec![Requirement::from(ProcessorName::Tokenize)]
        };
        Self {
            requires,
            provides: vec![Requirement::from(ProcessorName::Lemma)],
        }
    }
}

impl Processor for IdentityLemmatizer {
    fn name(&self) -> &str {
        LEMMA
    }

    fn variant(&self) -> Option<&str> {
        Some(IDENTITY_VARIANT)
    }

    fn requires(&self) -> &[Requirement] {
        &self.requires
    }

    fn provides(&self) -> &[Requirement] {
        &self.provides
    }

    fn process(&self, doc: &mut Document) -> Result<()> {
        for sentence in doc.sentences_mut() {
            for word in sentence.words_mut() {
                let lemma = if word.text().is_empty() {
                    "_".to_string()
                } else {
                    word.text().to_string()
                };
                word.set_lemma(Some(lemma));
            }
        }
        Ok(())
    }
}

/// Factory registering [`IdentityLemmatizer`] under `("lemma", Some("identity"))`.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityLemmatizerFactory;

impl ProcessorFactory for IdentityLemmatizerFactory {
    fn name(&self) -> &str {
        LEMMA
    }

    fn variant(&self) -> Option<&str> {
        Some(IDENTITY_VARIANT)
    }

    fn requires_model_download(&self) -> bool {
        false
    }

    fn requires(&self, config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        if config.get_bool("pretagged")?.unwrap_or(false) {
            Ok(Vec::new())
        } else {
            Ok(vec![Requirement::from(ProcessorName::Tokenize)])
        }
    }

    fn provides(&self, _config: &ProcessorConfig) -> Result<Vec<Requirement>> {
        Ok(vec![Requirement::from(ProcessorName::Lemma)])
    }

    fn build(
        &self,
        config: &ProcessorConfig,
        _ctx: &ProcessorContext,
    ) -> Result<Box<dyn Processor>> {
        let pretagged = config.get_bool("pretagged")?.unwrap_or(false);
        Ok(Box::new(IdentityLemmatizer::with_pretagged(pretagged)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::pretokenized::PretokenizedTokenizer;
    use stanza_resf_doc::{Sentence, Token, Word, WordId};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn identity_lemmatizer_types_are_send_and_sync() {
        assert_send_sync::<IdentityLemmatizer>();
        assert_send_sync::<IdentityLemmatizerFactory>();
    }

    #[test]
    fn copies_surface_forms_preserves_empty_words_and_handles_blank_text() {
        let w1 = Word::new(WordId::Single(1), "Running");
        let w2 = Word::new(WordId::Single(2), "_");
        let w3 = Word::new(WordId::Single(3), "");
        let mut empty_node = Word::new(WordId::Empty { major: 1, minor: 1 }, "ghost");
        empty_node.set_lemma(Some("preserved_empty".to_string()));

        let sent = Sentence::with_empty_words(
            vec![
                Token::from_word(w1).unwrap(),
                Token::from_word(w2).unwrap(),
                Token::from_word(w3).unwrap(),
            ],
            vec![empty_node],
        )
        .unwrap();
        let mut doc = Document::new(vec![sent]);

        let lemmatizer = IdentityLemmatizer::new();
        lemmatizer.process(&mut doc).unwrap();

        let words: Vec<&Word> = doc.sentences()[0].words().collect();
        assert_eq!(words[0].lemma(), Some("Running"));
        assert_eq!(words[1].lemma(), Some("_"));
        // Empty surface form is mapped through "_" and normalized by Word::set_lemma to None
        // (rendered as "_" in CoNLL-U), never storing Some("").
        assert_eq!(words[2].lemma(), None);

        // Enhanced UD empty_words are not modified.
        assert_eq!(
            doc.sentences()[0].empty_words()[0].lemma(),
            Some("preserved_empty")
        );
    }

    #[test]
    fn factory_respects_pretagged_conditional_requirements() {
        let factory = IdentityLemmatizerFactory;
        assert!(!factory.requires_model_download());

        let default_cfg = ProcessorConfig::new("lemma").with_variant("identity");
        assert_eq!(
            factory.requires(&default_cfg).unwrap(),
            vec![Requirement::from(ProcessorName::Tokenize)]
        );
        assert_eq!(
            factory.provides(&default_cfg).unwrap(),
            vec![Requirement::from(ProcessorName::Lemma)]
        );

        let pretagged_cfg = ProcessorConfig::new("lemma")
            .with_variant("identity")
            .with_option("pretagged", true);
        assert!(factory.requires(&pretagged_cfg).unwrap().is_empty());

        let ctx = ProcessorContext::new("en");
        let proc_obj = factory.build(&pretagged_cfg, &ctx).unwrap();
        assert!(proc_obj.requires().is_empty());

        let invalid_cfg = ProcessorConfig::new("lemma").with_option("pretagged", "yes");
        assert_eq!(factory.requires(&invalid_cfg).unwrap_err().code(), "E005");
    }

    #[test]
    fn chains_with_pretokenized_tokenizer_and_bulk_process() {
        let tokenizer = PretokenizedTokenizer::new();
        let lemmatizer = IdentityLemmatizer::new();

        let mut docs = vec![
            Document::with_text(Vec::new(), "Hello world\nRust Stanza"),
            Document::with_text(Vec::new(), "한국어 테스트"),
        ];

        tokenizer.bulk_process(&mut docs).unwrap();
        lemmatizer.bulk_process(&mut docs).unwrap();

        let first_lemmas: Vec<Option<&str>> = docs[0].iter_words().map(Word::lemma).collect();
        assert_eq!(
            first_lemmas,
            vec![Some("Hello"), Some("world"), Some("Rust"), Some("Stanza")]
        );
        let second_lemmas: Vec<Option<&str>> = docs[1].iter_words().map(Word::lemma).collect();
        assert_eq!(second_lemmas, vec![Some("한국어"), Some("테스트")]);
    }
}
