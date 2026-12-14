//! Surface query, dependency extraction, pure `format_*`, and stdout `print_*`
//! methods for [`Document`] and [`Sentence`].

// DD:DQ-26 — Provides Sentence::dependencies() with safe root representation and pure format_* helpers.
// DD:DQ-32 — Matches upstream v1.15.1 pretty_print and ('text', head_id, 'deprel') formatting contracts.

use stanza_resf_infra::{Result, StanzaError};

use super::id::WordId;
use super::model::{Dependency, Document, Sentence, Span, Token, Word};

impl Sentence {
    /// Returns all root words (`head == Some(0)`) in this sentence.
    pub fn get_roots(&self) -> Vec<&Word> {
        self.words().filter(|w| w.head() == Some(0)).collect()
    }

    /// Builds the dependency edges `(governor, deprel, dependent)` for this sentence.
    ///
    /// Words with `head == Some(0)` produce a root [`Dependency`] with
    /// `governor() == None` (`governor_id() == 0`, `governor_text() == "ROOT"`).
    /// Words without a `head` annotation are omitted. Returns
    /// [`StanzaError::Document`] (`E101`) if a non-zero `head` does not match
    /// any regular word in this sentence.
    pub fn dependencies(&self) -> Result<Vec<Dependency<'_>>> {
        let mut edges = Vec::new();
        for word in self.words() {
            let Some(head_id) = word.head() else {
                continue;
            };
            if head_id == 0 {
                edges.push(Dependency::new(None, word.deprel(), word));
            } else {
                let target_id = WordId::single(head_id)?;
                let Some(governor) = self.word_by_id(target_id) else {
                    return Err(StanzaError::document(format!(
                        "word '{}' references missing head ID {head_id}",
                        word.id()
                    )));
                };
                edges.push(Dependency::new(Some(governor), word.deprel(), word));
            }
        }
        Ok(edges)
    }

    /// Formats all tokens in this sentence one per line using [`Token::pretty_print`].
    pub fn format_tokens(&self) -> String {
        self.tokens()
            .iter()
            .map(Token::pretty_print)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Prints all tokens in this sentence to standard output.
    pub fn print_tokens(&self) {
        let formatted = self.format_tokens();
        if !formatted.is_empty() {
            println!("{formatted}");
        }
    }

    /// Formats all regular syntactic words in this sentence one per line using [`Word::pretty_print`].
    pub fn format_words(&self) -> String {
        self.words()
            .map(Word::pretty_print)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Prints all regular syntactic words in this sentence to standard output.
    pub fn print_words(&self) {
        let formatted = self.format_words();
        if !formatted.is_empty() {
            println!("{formatted}");
        }
    }

    /// Formats dependency edges one per line in Python Stanza's
    /// `('<word.text>', <head_id>, '<deprel>')` format.
    pub fn format_dependencies(&self) -> Result<String> {
        let deps = self.dependencies()?;
        let lines = deps
            .into_iter()
            .map(|dep| {
                let word_repr = python_single_quoted(dep.dependent().text());
                let head_id = dep.governor_id();
                let deprel_repr = match dep.deprel() {
                    Some(rel) => python_single_quoted(rel),
                    None => "None".to_string(),
                };
                format!("({word_repr}, {head_id}, {deprel_repr})")
            })
            .collect::<Vec<_>>();
        Ok(lines.join("\n"))
    }

    /// Prints dependency edges for this sentence to standard output.
    pub fn print_dependencies(&self) -> Result<()> {
        let formatted = self.format_dependencies()?;
        if !formatted.is_empty() {
            println!("{formatted}");
        }
        Ok(())
    }

    /// Formats all named-entity spans in this sentence one per line using [`Span::pretty_print`].
    pub fn format_entities(&self) -> String {
        self.ents()
            .iter()
            .map(Span::pretty_print)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Prints all named-entity spans in this sentence to standard output.
    pub fn print_entities(&self) {
        let formatted = self.format_entities();
        if !formatted.is_empty() {
            println!("{formatted}");
        }
    }
}

impl Document {
    /// Formats all surface tokens across all sentences one per line.
    pub fn format_tokens(&self) -> String {
        self.iter_tokens()
            .map(Token::pretty_print)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Prints all surface tokens in this document to standard output.
    pub fn print_tokens(&self) {
        let formatted = self.format_tokens();
        if !formatted.is_empty() {
            println!("{formatted}");
        }
    }

    /// Formats all regular words across all sentences one per line.
    pub fn format_words(&self) -> String {
        self.iter_words()
            .map(Word::pretty_print)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Prints all regular words in this document to standard output.
    pub fn print_words(&self) {
        let formatted = self.format_words();
        if !formatted.is_empty() {
            println!("{formatted}");
        }
    }

    /// Formats dependency edges across all sentences one per line.
    pub fn format_dependencies(&self) -> Result<String> {
        let mut lines = Vec::new();
        for sentence in self.sentences() {
            let formatted = sentence.format_dependencies()?;
            if !formatted.is_empty() {
                lines.push(formatted);
            }
        }
        Ok(lines.join("\n"))
    }

    /// Prints dependency edges across all sentences to standard output.
    pub fn print_dependencies(&self) -> Result<()> {
        let formatted = self.format_dependencies()?;
        if !formatted.is_empty() {
            println!("{formatted}");
        }
        Ok(())
    }

    /// Formats all document-level named-entity spans one per line using [`Span::pretty_print`].
    pub fn format_entities(&self) -> String {
        self.ents()
            .iter()
            .map(Span::pretty_print)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Prints all document-level named-entity spans to standard output.
    pub fn print_entities(&self) {
        let formatted = self.format_entities();
        if !formatted.is_empty() {
            println!("{formatted}");
        }
    }
}

fn python_single_quoted(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('\'');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sentence() -> Sentence {
        let mut w1 = Word::new(WordId::single(1).unwrap(), "Chris");
        w1.set_lemma(Some("Chris".to_string()));
        w1.set_upos(Some("PROPN".to_string()));
        w1.set_head(Some(2));
        w1.set_deprel(Some("nsubj".to_string()));

        let mut w2 = Word::new(WordId::single(2).unwrap(), "wrote");
        w2.set_lemma(Some("write".to_string()));
        w2.set_upos(Some("VERB".to_string()));
        w2.set_head(Some(0));
        w2.set_deprel(Some("root".to_string()));

        let t1 = Token::from_word(w1).unwrap();
        let t2 = Token::from_word(w2).unwrap();
        let mut sentence = Sentence::new(vec![t1, t2]);
        sentence.set_ents(vec![Span::new("Chris", "PERSON", Some(0), Some(5), 0..1)]);
        sentence
    }

    #[test]
    fn sentence_dependencies_and_format_methods_match_upstream() {
        let sentence = sample_sentence();
        let deps = sentence.dependencies().unwrap();
        assert_eq!(deps.len(), 2);
        assert_eq!(deps[0].governor_id(), 2);
        assert_eq!(deps[0].governor_text(), "wrote");
        assert!(!deps[0].is_root());
        assert_eq!(deps[1].governor_id(), 0);
        assert_eq!(deps[1].governor_text(), "ROOT");
        assert!(deps[1].is_root());
        assert_eq!(sentence.get_roots().len(), 1);

        assert_eq!(
            sentence.format_dependencies().unwrap(),
            "('Chris', 2, 'nsubj')\n('wrote', 0, 'root')"
        );
        assert_eq!(
            sentence.format_words(),
            "<Word id=1;text=Chris;lemma=Chris;upos=PROPN;head=2;deprel=nsubj>\n\
             <Word id=2;text=wrote;lemma=write;upos=VERB;head=0;deprel=root>"
        );
        assert_eq!(
            sentence.format_tokens(),
            "<Token id=1;words=[<Word id=1;text=Chris;lemma=Chris;upos=PROPN;head=2;deprel=nsubj>]>\n\
             <Token id=2;words=[<Word id=2;text=wrote;lemma=write;upos=VERB;head=0;deprel=root>]>"
        );
        assert_eq!(
            sentence.format_entities(),
            "<Span text=Chris;type=PERSON;start_char=0;end_char=5>"
        );
    }

    #[test]
    fn invalid_head_reference_returns_document_error() {
        let mut w1 = Word::new(WordId::single(1).unwrap(), "Orphan");
        w1.set_head(Some(99));
        w1.set_deprel(Some("dep".to_string()));
        let sentence = Sentence::new(vec![Token::from_word(w1).unwrap()]);
        let err = sentence.dependencies().unwrap_err();
        assert_eq!(err.code(), "E101");
    }
}
