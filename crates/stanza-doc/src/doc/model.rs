//! Core single-ownership document structures (`Document`, `Sentence`, `Token`,
//! `Word`, `Span`, and `Dependency`).

// DD:DQ-21 — Guarantees Send + Sync value semantics across all core document types.
// DD:DQ-22 — Implements Document -> Sentence -> Token -> Word single ownership without parent pointers.
// DD:DQ-24 — Uses private fields, accessors, and lossless MISC/comment synchronization.
// DD:DQ-25 — Stores Span token indices via Range<usize> and connects via Sentence lookup methods.
// DD:DQ-26 — Provides Dependency<'a> with safe root representation and pretty_print formatting.
// DD:DQ-32 — Separates Sentence::empty_words with all_words ordering, governor_id/governor_text, and comment-backed fields.
// DD:DQ-35 — Synchronizes Sentence::constituency bidirectionally with # constituency CoNLL-U comments.
// DD:DQ-44 — Supports *NL* newline escaping and E103 rejection on empty or multi-tree # constituency comments.

use std::ops::Range;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};

use super::comment;
use super::coref::{CorefAttachment, CorefChain, CorefWordIndex};
use super::id::{TokenId, WordId};
use super::misc;
use crate::tree::{self, Tree};

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to Span.
/// Named-entity or textual span referencing a contiguous slice of tokens in a [`Sentence`].
///
/// # Thread Safety
///
/// `Span` is an owned, `Send + Sync` value type.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Uses `span_type` in Rust to avoid the reserved `type` keyword while serializing under the
/// `"type"` JSON key, and stores a token-index range (`Range<usize>`) instead of parent references.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::Span;
///
/// let span = Span::new("Stanford", "ORG", Some(0), Some(8), 0..1);
/// assert_eq!(span.text(), "Stanford");
/// assert_eq!(span.span_type(), "ORG");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    text: String,
    #[serde(rename = "type")]
    span_type: String,
    start_char: Option<usize>,
    end_char: Option<usize>,
    #[serde(skip)]
    token_range: Range<usize>,
}

impl Span {
    /// Constructs a new [`Span`].
    pub fn new(
        text: impl Into<String>,
        span_type: impl Into<String>,
        start_char: Option<usize>,
        end_char: Option<usize>,
        token_range: Range<usize>,
    ) -> Self {
        Self {
            text: text.into(),
            span_type: span_type.into(),
            start_char,
            end_char,
            token_range,
        }
    }

    /// Returns the surface text of this span.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the entity or span category (e.g., `"PERSON"`, `"ORG"`).
    pub fn span_type(&self) -> &str {
        &self.span_type
    }

    /// Returns the inclusive start character offset in the document text, if known.
    pub const fn start_char(&self) -> Option<usize> {
        self.start_char
    }

    /// Returns the exclusive end character offset in the document text, if known.
    pub const fn end_char(&self) -> Option<usize> {
        self.end_char
    }

    /// Returns the 0-based half-open token index range within the owning [`Sentence`].
    pub fn token_range(&self) -> Range<usize> {
        self.token_range.clone()
    }

    /// Formats the span in Python Stanza's single-line `Span.pretty_print()` style.
    pub fn pretty_print(&self) -> String {
        let start = format_optional_usize(self.start_char);
        let end = format_optional_usize(self.end_char);
        format!(
            "<Span text={};type={};start_char={};end_char={}>",
            self.text, self.span_type, start, end
        )
    }
}

/// Borrowed dependency edge connecting an optional governor [`Word`] to a dependent [`Word`].
///
/// When `governor` is `None`, the dependent word is attached to the virtual UD
/// root (`head == 0`, `governor_text() == "ROOT"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dependency<'a> {
    governor: Option<&'a Word>,
    deprel: Option<&'a str>,
    dependent: &'a Word,
}

impl<'a> Dependency<'a> {
    /// Constructs a new [`Dependency`] edge.
    pub const fn new(
        governor: Option<&'a Word>,
        deprel: Option<&'a str>,
        dependent: &'a Word,
    ) -> Self {
        Self {
            governor,
            deprel,
            dependent,
        }
    }

    /// Returns the governor word, or `None` when attached to the UD root (`head == 0`).
    pub const fn governor(&self) -> Option<&'a Word> {
        self.governor
    }

    /// Returns the dependency relation label, if present.
    pub const fn deprel(&self) -> Option<&'a str> {
        self.deprel
    }

    /// Returns the dependent word.
    pub const fn dependent(&self) -> &'a Word {
        self.dependent
    }

    /// Returns `true` if this edge attaches directly to the virtual root (`head == 0`).
    pub const fn is_root(&self) -> bool {
        self.governor.is_none()
    }

    /// Returns the 1-indexed governor word ID, or `0` for the virtual root.
    pub const fn governor_id(&self) -> u32 {
        match self.governor {
            Some(word) => word.id().major(),
            None => 0,
        }
    }

    /// Returns the governor's surface text, or `"ROOT"` for the virtual root.
    pub fn governor_text(&self) -> &str {
        match self.governor {
            Some(word) => word.text(),
            None => "ROOT",
        }
    }

    /// Returns the dependency edge as a `(governor, deprel, dependent)` tuple.
    pub const fn as_tuple(&self) -> (Option<&'a Word>, Option<&'a str>, &'a Word) {
        (self.governor, self.deprel, self.dependent)
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to Word.
/// Syntactic word or Enhanced UD empty node within a [`Sentence`].
///
/// Stores 1-indexed [`WordId`], surface `text`, optional `lemma`, `upos`, `xpos`, `feats`,
/// `head`, `deprel`, `deps`, `misc`, UTF-8 character offsets, and optional morpheme segments.
///
/// # Thread Safety
///
/// `Word` is an owned, `Send + Sync` value type without parent pointers.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Uses typed [`WordId`] (`Single(u32)` or `Empty(u32, u32)`) and `Option<String>` fields
/// instead of untyped attributes and mutable parent links.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::{Word, WordId};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let mut word = Word::new(WordId::single(1)?, "running");
/// word.set_lemma(Some("run".to_string()));
/// word.set_upos(Some("VERB".to_string()));
/// assert_eq!(word.lemma(), Some("run"));
/// assert_eq!(word.upos(), Some("VERB"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    id: WordId,
    text: String,
    lemma: Option<String>,
    upos: Option<String>,
    xpos: Option<String>,
    feats: Option<String>,
    head: Option<u32>,
    deprel: Option<String>,
    deps: Option<String>,
    misc: Option<String>,
    start_char: Option<usize>,
    end_char: Option<usize>,
    manual_expansion: Option<bool>,
    line_number: Option<usize>,
    morphemes: Option<Vec<String>>,
    coref_chains: Vec<CorefAttachment>,
}

impl Word {
    /// Constructs a new [`Word`] with required `id` and surface `text`.
    pub fn new(id: WordId, text: impl Into<String>) -> Self {
        Self {
            id,
            text: text.into(),
            lemma: None,
            upos: None,
            xpos: None,
            feats: None,
            head: None,
            deprel: None,
            deps: None,
            misc: None,
            start_char: None,
            end_char: None,
            manual_expansion: None,
            line_number: None,
            morphemes: None,
            coref_chains: Vec::new(),
        }
    }

    /// Returns the word identifier.
    pub const fn id(&self) -> WordId {
        self.id
    }

    /// Updates the word identifier.
    pub fn set_id(&mut self, id: WordId) {
        self.id = id;
    }

    /// Returns `true` if this word is an Enhanced UD empty node (`a.b`).
    pub const fn is_empty_node(&self) -> bool {
        self.id.is_empty_node()
    }

    /// Returns the word's surface form (`FORM`).
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Updates the word's surface form (`FORM`).
    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }

    /// Returns the lemma (`LEMMA`), if set.
    pub fn lemma(&self) -> Option<&str> {
        self.lemma.as_deref()
    }

    /// Sets the lemma (`LEMMA`), preserving `"_"` only when `text == "_"`.
    pub fn set_lemma(&mut self, value: Option<String>) {
        self.lemma = match value {
            Some(v) if v == "_" && self.text != "_" => None,
            other => other,
        };
    }

    /// Returns the universal part-of-speech tag (`UPOS`), if set.
    pub fn upos(&self) -> Option<&str> {
        self.upos.as_deref()
    }

    /// Alias for [`Word::upos`] matching Python Stanza's `word.pos` property.
    pub fn pos(&self) -> Option<&str> {
        self.upos()
    }

    /// Sets the universal part-of-speech tag (`UPOS`), normalizing `"_"` to `None`.
    pub fn set_upos(&mut self, value: Option<String>) {
        self.upos = normalize_nullable(value);
    }

    /// Alias for [`Word::set_upos`].
    pub fn set_pos(&mut self, value: Option<String>) {
        self.set_upos(value);
    }

    /// Returns the language-specific part-of-speech tag (`XPOS`), if set.
    pub fn xpos(&self) -> Option<&str> {
        self.xpos.as_deref()
    }

    /// Sets the language-specific part-of-speech tag (`XPOS`), normalizing `"_"` to `None`.
    pub fn set_xpos(&mut self, value: Option<String>) {
        self.xpos = normalize_nullable(value);
    }

    /// Returns the morphological features string (`FEATS`), if set.
    pub fn feats(&self) -> Option<&str> {
        self.feats.as_deref()
    }

    /// Sets the morphological features string (`FEATS`), normalizing `"_"` to `None`.
    pub fn set_feats(&mut self, value: Option<String>) {
        self.feats = normalize_nullable(value);
    }

    /// Returns the 1-indexed dependency head ID (`0` for root), if set.
    pub const fn head(&self) -> Option<u32> {
        self.head
    }

    /// Sets the dependency head ID (`0` for root).
    pub fn set_head(&mut self, value: Option<u32>) {
        self.head = value;
    }

    /// Returns the universal dependency relation (`DEPREL`), if set.
    pub fn deprel(&self) -> Option<&str> {
        self.deprel.as_deref()
    }

    /// Sets the universal dependency relation (`DEPREL`), normalizing `"_"` to `None`.
    pub fn set_deprel(&mut self, value: Option<String>) {
        self.deprel = normalize_nullable(value);
    }

    /// Returns the enhanced dependency graph column (`DEPS`), if set.
    pub fn deps(&self) -> Option<&str> {
        self.deps.as_deref()
    }

    /// Sets the enhanced dependency graph column (`DEPS`), normalizing `"_"` to `None`.
    pub fn set_deps(&mut self, value: Option<String>) {
        self.deps = normalize_nullable(value);
    }

    /// Returns the raw CoNLL-U `MISC` column string, if set.
    pub fn misc(&self) -> Option<&str> {
        self.misc.as_deref()
    }

    /// Sets the raw CoNLL-U `MISC` column string, normalizing `"_"` or empty string to `None`.
    pub fn set_misc(&mut self, value: Option<String>) {
        self.misc = normalize_misc(value);
    }

    /// Looks up a key in the pipe-delimited `MISC` column.
    pub fn misc_get(&self, key: &str) -> Option<&str> {
        misc::misc_get(self.misc.as_deref(), key)
    }

    /// Inserts or updates a `key=value` entry in the `MISC` column while preserving order.
    pub fn misc_set(&mut self, key: &str, value: &str) {
        self.misc = Some(misc::misc_set(self.misc.as_deref(), key, value));
    }

    /// Removes `key=...` entries from the `MISC` column while preserving remaining entries.
    pub fn misc_remove(&mut self, key: &str) {
        self.misc = misc::misc_remove(self.misc.as_deref(), key);
    }

    /// Returns the inclusive start character offset, if known.
    pub const fn start_char(&self) -> Option<usize> {
        self.start_char
    }

    /// Sets the inclusive start character offset.
    pub fn set_start_char(&mut self, value: Option<usize>) {
        self.start_char = value;
    }

    /// Returns the exclusive end character offset, if known.
    pub const fn end_char(&self) -> Option<usize> {
        self.end_char
    }

    /// Sets the exclusive end character offset.
    pub fn set_end_char(&mut self, value: Option<usize>) {
        self.end_char = value;
    }

    /// Returns whether this word originated from manual MWT expansion.
    pub const fn manual_expansion(&self) -> Option<bool> {
        self.manual_expansion
    }

    /// Sets the manual MWT expansion flag.
    pub fn set_manual_expansion(&mut self, value: Option<bool>) {
        self.manual_expansion = value;
    }

    /// Returns the 0-based source CoNLL-U line number if preserved on load.
    pub const fn line_number(&self) -> Option<usize> {
        self.line_number
    }

    /// Sets the source line number metadata.
    pub fn set_line_number(&mut self, value: Option<usize>) {
        self.line_number = value;
    }

    /// Returns morphological segmentation pieces (`Morphemes`), if populated.
    pub fn morphemes(&self) -> Option<&[String]> {
        self.morphemes.as_deref()
    }

    /// Sets the morphological segmentation pieces (`Morphemes`).
    pub fn set_morphemes(&mut self, value: Option<Vec<String>>) {
        self.morphemes = value;
    }

    /// Returns the coreference chain attachments associated with this word.
    pub fn coref_chains(&self) -> &[CorefAttachment] {
        &self.coref_chains
    }

    /// Returns a mutable reference to this word's coreference chain attachments.
    pub fn coref_chains_mut(&mut self) -> &mut Vec<CorefAttachment> {
        &mut self.coref_chains
    }

    /// Replaces the coreference chain attachments on this word.
    pub fn set_coref_chains(&mut self, chains: Vec<CorefAttachment>) {
        self.coref_chains = chains;
    }

    /// Formats the word in Python Stanza's single-line `Word.pretty_print()` style.
    pub fn pretty_print(&self) -> String {
        let mut parts = Vec::with_capacity(8);
        parts.push(format!("id={}", self.id));
        parts.push(format!("text={}", self.text));
        if let Some(lemma) = &self.lemma {
            parts.push(format!("lemma={lemma}"));
        }
        if let Some(upos) = &self.upos {
            parts.push(format!("upos={upos}"));
        }
        if let Some(xpos) = &self.xpos {
            parts.push(format!("xpos={xpos}"));
        }
        if let Some(feats) = &self.feats {
            parts.push(format!("feats={feats}"));
        }
        if let Some(head) = self.head {
            parts.push(format!("head={head}"));
        }
        if let Some(deprel) = &self.deprel {
            parts.push(format!("deprel={deprel}"));
        }
        format!("<Word {}>", parts.join(";"))
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to Token.
/// Surface token owning one standard [`Word`] or multiple multi-word token (MWT) [`Word`]s.
///
/// # Thread Safety
///
/// `Token` is an owned, `Send + Sync` value type.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Owns its child `words` directly as a `Vec<Word>` and encodes single vs. MWT spans using
/// [`TokenId::Single`] and [`TokenId::Range`] rather than 1- or 2-element Python tuples.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::{Token, Word, WordId};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let token = Token::from_word(Word::new(WordId::single(1)?, "hello"))?;
/// assert_eq!(token.text(), "hello");
/// assert_eq!(token.words().len(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    id: TokenId,
    text: String,
    words: Vec<Word>,
    misc: Option<String>,
    ner: Option<String>,
    multi_ner: Option<Vec<String>>,
    start_char: Option<usize>,
    end_char: Option<usize>,
    spaces_before: String,
    spaces_after: String,
    manual_expansion: Option<bool>,
    line_number: Option<usize>,
}

impl Token {
    /// Constructs a validated [`Token`] owning `words`.
    ///
    /// Enforces that [`TokenId::Single`] owns exactly one matching word,
    /// [`TokenId::Range`] owns the contiguous word sequence `start..=end`, and
    /// rejects [`TokenId::Empty`] (empty nodes belong in [`Sentence::empty_words`]).
    pub fn new(id: TokenId, text: impl Into<String>, words: Vec<Word>) -> Result<Self> {
        match id {
            TokenId::Single(expected_id) => {
                if words.len() != 1 || words[0].id() != WordId::Single(expected_id) {
                    return Err(StanzaError::document(format!(
                        "single-word token '{expected_id}' must own exactly one word with ID {expected_id}"
                    )));
                }
            }
            TokenId::Range { start, end } => {
                let expected_len = usize::try_from(end - start + 1).map_err(|_| {
                    StanzaError::document(format!("MWT range '{start}-{end}' exceeds usize bounds"))
                })?;
                if words.len() != expected_len {
                    return Err(StanzaError::document(format!(
                        "MWT token '{start}-{end}' expected {expected_len} words, found {}",
                        words.len()
                    )));
                }
                for (offset, word) in words.iter().enumerate() {
                    let expected_word_id = start
                        + u32::try_from(offset).map_err(|_| {
                            StanzaError::document("MWT word offset exceeds u32 bounds")
                        })?;
                    if word.id() != WordId::Single(expected_word_id) {
                        return Err(StanzaError::document(format!(
                            "MWT token '{start}-{end}' expected word ID {expected_word_id}, found {}",
                            word.id()
                        )));
                    }
                }
            }
            TokenId::Empty { major, minor } => {
                return Err(StanzaError::document(format!(
                    "empty node '{major}.{minor}' cannot be wrapped as a Token; store it in Sentence::empty_words"
                )));
            }
        }

        Ok(Self {
            id,
            text: text.into(),
            words,
            misc: None,
            ner: None,
            multi_ner: None,
            start_char: None,
            end_char: None,
            spaces_before: String::new(),
            spaces_after: " ".to_string(),
            manual_expansion: None,
            line_number: None,
        })
    }

    /// Convenience constructor wrapping a single regular [`Word`] into a [`Token`].
    pub fn from_word(word: Word) -> Result<Self> {
        let word_id = match word.id() {
            WordId::Single(id) => id,
            WordId::Empty { major, minor } => {
                return Err(StanzaError::document(format!(
                    "empty node '{major}.{minor}' cannot be converted into a Token"
                )));
            }
        };
        let text = word.text().to_string();
        let start_char = word.start_char();
        let end_char = word.end_char();
        let misc = word.misc().map(ToOwned::to_owned);
        let line_number = word.line_number();
        let manual_expansion = word.manual_expansion();
        let mut token = Self::new(TokenId::Single(word_id), text, vec![word])?;
        token.start_char = start_char;
        token.end_char = end_char;
        token.misc = misc;
        token.line_number = line_number;
        token.manual_expansion = manual_expansion;
        Ok(token)
    }

    /// Returns the token identifier.
    pub const fn id(&self) -> TokenId {
        self.id
    }

    /// Returns the surface text of this token.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Updates the surface text of this token.
    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }

    /// Returns the underlying syntactic words owned by this token.
    pub fn words(&self) -> &[Word] {
        &self.words
    }

    /// Returns a mutable slice of the underlying syntactic words owned by this token.
    pub fn words_mut(&mut self) -> &mut [Word] {
        &mut self.words
    }

    /// Returns `true` if this token is a multi-word token (MWT).
    pub const fn is_mwt(&self) -> bool {
        self.id.is_mwt() || self.words.len() > 1
    }

    /// Returns `true` if this token carries an empty-node identifier.
    pub const fn is_empty_node(&self) -> bool {
        self.id.is_empty_node()
    }

    /// Returns the raw CoNLL-U `MISC` string on this token, if set.
    pub fn misc(&self) -> Option<&str> {
        self.misc.as_deref()
    }

    /// Sets the raw CoNLL-U `MISC` string on this token, normalizing `"_"` or empty string to `None`.
    pub fn set_misc(&mut self, value: Option<String>) {
        self.misc = normalize_misc(value);
    }

    /// Looks up a key in the pipe-delimited `MISC` column.
    pub fn misc_get(&self, key: &str) -> Option<&str> {
        misc::misc_get(self.misc.as_deref(), key)
    }

    /// Inserts or updates a `key=value` entry in the `MISC` column while preserving order.
    pub fn misc_set(&mut self, key: &str, value: &str) {
        self.misc = Some(misc::misc_set(self.misc.as_deref(), key, value));
    }

    /// Removes `key=...` entries from the `MISC` column while preserving remaining entries.
    pub fn misc_remove(&mut self, key: &str) {
        self.misc = misc::misc_remove(self.misc.as_deref(), key);
    }

    /// Returns the token-level NER tag (e.g., `"B-ORG"`, `"S-PER"`, `"O"`), if set.
    pub fn ner(&self) -> Option<&str> {
        self.ner.as_deref()
    }

    /// Sets the token-level NER tag, normalizing `"_"` to `None`.
    pub fn set_ner(&mut self, value: Option<String>) {
        self.ner = normalize_nullable(value);
    }

    /// Returns multi-model NER tags when multiple NER taggers were run, if set.
    pub fn multi_ner(&self) -> Option<&[String]> {
        self.multi_ner.as_deref()
    }

    /// Sets multi-model NER tags.
    pub fn set_multi_ner(&mut self, value: Option<Vec<String>>) {
        self.multi_ner = value;
    }

    /// Returns the inclusive start character offset in the raw text, if known.
    pub const fn start_char(&self) -> Option<usize> {
        self.start_char
    }

    /// Sets the inclusive start character offset.
    pub fn set_start_char(&mut self, value: Option<usize>) {
        self.start_char = value;
    }

    /// Returns the exclusive end character offset in the raw text, if known.
    pub const fn end_char(&self) -> Option<usize> {
        self.end_char
    }

    /// Sets the exclusive end character offset.
    pub fn set_end_char(&mut self, value: Option<usize>) {
        self.end_char = value;
    }

    /// Returns the leading whitespace before this token (defaults to `""`).
    pub fn spaces_before(&self) -> &str {
        &self.spaces_before
    }

    /// Sets the leading whitespace before this token.
    pub fn set_spaces_before(&mut self, value: impl Into<String>) {
        self.spaces_before = value.into();
    }

    /// Returns the trailing whitespace after this token (defaults to `" "`).
    pub fn spaces_after(&self) -> &str {
        &self.spaces_after
    }

    /// Sets the trailing whitespace after this token.
    pub fn set_spaces_after(&mut self, value: impl Into<String>) {
        self.spaces_after = value.into();
    }

    /// Returns whether this token was manually expanded as an MWT.
    pub const fn manual_expansion(&self) -> Option<bool> {
        self.manual_expansion
    }

    /// Sets the manual MWT expansion flag.
    pub fn set_manual_expansion(&mut self, value: Option<bool>) {
        self.manual_expansion = value;
    }

    /// Returns the 0-based source CoNLL-U line number if preserved on load.
    pub const fn line_number(&self) -> Option<usize> {
        self.line_number
    }

    /// Sets the source line number metadata.
    pub fn set_line_number(&mut self, value: Option<usize>) {
        self.line_number = value;
    }

    /// Formats the token in Python Stanza's single-line `Token.pretty_print()` style.
    pub fn pretty_print(&self) -> String {
        let words_str = self
            .words
            .iter()
            .map(Word::pretty_print)
            .collect::<Vec<_>>()
            .join(", ");
        format!("<Token id={};words=[{}]>", self.id, words_str)
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to Sentence.
/// Sentence owning surface [`Token`]s, Enhanced UD `empty_words`, entity [`Span`]s, optional
/// constituency [`Tree`], and CoNLL-U comments.
///
/// # Thread Safety
///
/// `Sentence` is an owned, `Send + Sync` value type.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Keeps Enhanced UD empty nodes (`id = m.n`) separate in `empty_words` so `words()` iterates
/// strictly over regular syntactic words while preserving full CoNLL-U round-tripping.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::{Sentence, Token, Word, WordId};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let sent = Sentence::new(vec![
///     Token::from_word(Word::new(WordId::single(1)?, "Hello"))?,
/// ]);
/// assert_eq!(sent.tokens().len(), 1);
/// assert_eq!(sent.words().count(), 1);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Sentence {
    tokens: Vec<Token>,
    empty_words: Vec<Word>,
    text: Option<String>,
    ents: Vec<Span>,
    comments: Vec<String>,
    constituency: Option<Tree>,
    index: Option<usize>,
}

impl Sentence {
    /// Constructs a new [`Sentence`] from surface tokens.
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            empty_words: Vec::new(),
            text: None,
            ents: Vec::new(),
            comments: Vec::new(),
            constituency: None,
            index: None,
        }
    }

    /// Constructs a validated [`Sentence`] with both regular tokens and Enhanced UD empty words.
    pub fn with_empty_words(tokens: Vec<Token>, empty_words: Vec<Word>) -> Result<Self> {
        for word in &empty_words {
            if !word.is_empty_node() {
                return Err(StanzaError::document(format!(
                    "Sentence::empty_words only accepts empty-node WordId::Empty, got '{}'",
                    word.id()
                )));
            }
        }
        Ok(Self {
            tokens,
            empty_words,
            text: None,
            ents: Vec::new(),
            comments: Vec::new(),
            constituency: None,
            index: None,
        })
    }

    /// Returns the slice of surface tokens in this sentence.
    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    /// Returns a mutable reference to the sentence's tokens vector.
    pub fn tokens_mut(&mut self) -> &mut Vec<Token> {
        &mut self.tokens
    }

    /// Appends a surface token to this sentence.
    pub fn push_token(&mut self, token: Token) {
        self.tokens.push(token);
    }

    /// Returns the slice of Enhanced UD empty nodes owned by this sentence.
    pub fn empty_words(&self) -> &[Word] {
        &self.empty_words
    }

    /// Returns a mutable reference to the sentence's empty words vector.
    pub fn empty_words_mut(&mut self) -> &mut Vec<Word> {
        &mut self.empty_words
    }

    /// Appends a validated Enhanced UD empty node to this sentence.
    pub fn push_empty_word(&mut self, word: Word) -> Result<()> {
        if !word.is_empty_node() {
            return Err(StanzaError::document(format!(
                "push_empty_word requires WordId::Empty, got '{}'",
                word.id()
            )));
        }
        self.empty_words.push(word);
        Ok(())
    }

    /// Iterates over all regular syntactic words in token order.
    pub fn words(&self) -> impl Iterator<Item = &Word> {
        self.tokens.iter().flat_map(|token| token.words().iter())
    }

    /// Mutably iterates over all regular syntactic words in token order.
    pub fn words_mut(&mut self) -> impl Iterator<Item = &mut Word> {
        self.tokens
            .iter_mut()
            .flat_map(|token| token.words_mut().iter_mut())
    }

    /// Returns all regular words and empty nodes merged in ascending [`WordId`] order.
    pub fn all_words(&self) -> Vec<&Word> {
        let mut combined: Vec<&Word> = self.words().chain(self.empty_words.iter()).collect();
        combined.sort_by_key(|word| word.id());
        combined
    }

    /// Looks up a regular word or empty node by [`WordId`].
    pub fn word_by_id(&self, id: WordId) -> Option<&Word> {
        match id {
            WordId::Single(_) => self.words().find(|w| w.id() == id),
            WordId::Empty { .. } => self.empty_words.iter().find(|w| w.id() == id),
        }
    }

    /// Mutably looks up a regular word or empty node by [`WordId`].
    pub fn word_by_id_mut(&mut self, id: WordId) -> Option<&mut Word> {
        match id {
            WordId::Single(_) => self.words_mut().find(|w| w.id() == id),
            WordId::Empty { .. } => self.empty_words.iter_mut().find(|w| w.id() == id),
        }
    }

    /// Returns the number of regular syntactic words in this sentence.
    pub fn word_count(&self) -> usize {
        self.tokens.iter().map(|t| t.words().len()).sum()
    }

    /// Returns the number of surface tokens in this sentence.
    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    /// Resolves a [`Span`]'s token index range into the corresponding token slice.
    ///
    /// Returns an empty slice if `span.token_range()` is out of bounds.
    pub fn span_tokens(&self, span: &Span) -> &[Token] {
        self.tokens.get(span.token_range()).unwrap_or(&[])
    }

    /// Resolves a [`Span`]'s token index range into the underlying syntactic words.
    pub fn span_words(&self, span: &Span) -> Vec<&Word> {
        self.span_tokens(span)
            .iter()
            .flat_map(|token| token.words().iter())
            .collect()
    }

    /// Returns the raw text of this sentence, if known.
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    /// Sets the raw text of this sentence.
    pub fn set_text(&mut self, text: Option<String>) {
        self.text = text;
    }

    /// Returns the 0-based index of this sentence within its document, if assigned.
    pub const fn index(&self) -> Option<usize> {
        self.index
    }

    /// Sets the 0-based sentence index within its document.
    pub fn set_index(&mut self, index: Option<usize>) {
        self.index = index;
    }

    /// Returns the named-entity spans in this sentence.
    pub fn ents(&self) -> &[Span] {
        &self.ents
    }

    /// Alias for [`Sentence::ents`] matching Python Stanza's `sentence.entities`.
    pub fn entities(&self) -> &[Span] {
        self.ents()
    }

    /// Replaces the named-entity spans on this sentence.
    pub fn set_ents(&mut self, ents: Vec<Span>) {
        self.ents = ents;
    }

    /// Returns the CoNLL-U comment lines attached to this sentence in original order.
    pub fn comments(&self) -> &[String] {
        &self.comments
    }

    /// Replaces all CoNLL-U comments on this sentence and synchronizes [`Sentence::constituency`].
    ///
    /// Returns [`StanzaError::Tree`] (`E103`) without mutating this sentence if any
    /// `# constituency` comment contains an invalid or multi-tree PTB expression.
    pub fn set_comments(&mut self, comments: Vec<String>) -> Result<()> {
        let mut next_comments = Vec::with_capacity(comments.len());
        let mut next_constituency = None;
        for line in comments {
            let normalized = comment::normalize_comment_line(&line);
            if let Some((key, value)) = comment::split_comment(&normalized)
                && key == "constituency"
            {
                let parsed = tree::parse_constituency_comment(value)?;
                next_constituency = Some(parsed);
            }
            comment::add_comment(&mut next_comments, &normalized);
        }
        self.comments = next_comments;
        self.constituency = next_constituency;
        Ok(())
    }

    /// Adds a single CoNLL-U comment line, prepending `# ` if missing.
    ///
    /// If the comment specifies `# constituency = ...`, parses and synchronizes
    /// [`Sentence::constituency`], returning [`StanzaError::Tree`] (`E103`) on malformed PTB syntax.
    pub fn add_comment(&mut self, line: &str) -> Result<()> {
        let normalized = comment::normalize_comment_line(line);
        if let Some((key, value)) = comment::split_comment(&normalized)
            && key == "constituency"
        {
            let parsed = tree::parse_constituency_comment(value)?;
            comment::add_comment(&mut self.comments, &normalized);
            self.constituency = Some(parsed);
            return Ok(());
        }
        comment::add_comment(&mut self.comments, &normalized);
        Ok(())
    }

    /// Sets or removes a `# key = value` comment in place.
    ///
    /// When `key == "constituency"`, parses and synchronizes [`Sentence::constituency`],
    /// returning [`StanzaError::Tree`] (`E103`) if `value` is malformed.
    pub fn set_comment(&mut self, key: &str, value: Option<&str>) -> Result<()> {
        if key == "constituency" {
            match value {
                Some(raw) => {
                    let parsed = tree::parse_constituency_comment(raw)?;
                    comment::set_comment(&mut self.comments, "constituency", Some(raw));
                    self.constituency = Some(parsed);
                }
                None => {
                    comment::remove_comment(&mut self.comments, "constituency");
                    self.constituency = None;
                }
            }
            return Ok(());
        }
        comment::set_comment(&mut self.comments, key, value);
        Ok(())
    }

    /// Returns the value of the `# key = value` comment, if present.
    pub fn get_comment(&self, key: &str) -> Option<&str> {
        comment::get_comment(&self.comments, key)
    }

    /// Returns `true` if a comment with `key` exists on this sentence.
    pub fn has_comment(&self, key: &str) -> bool {
        comment::has_comment(&self.comments, key)
    }

    /// Removes comments matching a key or exact comment line; returns the number removed.
    ///
    /// Removing the `# constituency` comment clears [`Sentence::constituency`] as well.
    pub fn remove_comment(&mut self, target: &str) -> usize {
        let removed = comment::remove_comment(&mut self.comments, target);
        if !comment::has_comment(&self.comments, "constituency") {
            self.constituency = None;
        }
        removed
    }

    /// Returns the constituency parse [`Tree`] attached to this sentence in O(1), if present.
    pub fn constituency(&self) -> Option<&Tree> {
        self.constituency.as_ref()
    }

    /// Sets or clears the constituency parse [`Tree`], synchronizing the `# constituency` comment.
    pub fn set_constituency(&mut self, tree: Option<Tree>) {
        match tree {
            Some(parsed) => {
                let formatted = tree::format_constituency_comment(&parsed);
                comment::set_comment(&mut self.comments, "constituency", Some(&formatted));
                self.constituency = Some(parsed);
            }
            None => self.clear_constituency(),
        }
    }

    /// Clears the constituency parse [`Tree`] and removes the `# constituency` comment.
    pub fn clear_constituency(&mut self) {
        comment::remove_comment(&mut self.comments, "constituency");
        self.constituency = None;
    }

    /// Returns `# sent_id` from the synchronized sentence comments.
    pub fn sent_id(&self) -> Option<&str> {
        self.get_comment("sent_id")
    }

    /// Updates or removes `# sent_id` in the synchronized sentence comments.
    pub fn set_sent_id(&mut self, value: Option<&str>) {
        comment::set_comment(&mut self.comments, "sent_id", value);
    }

    /// Returns `# doc_id` from the synchronized sentence comments.
    pub fn doc_id(&self) -> Option<&str> {
        self.get_comment("doc_id")
    }

    /// Updates or removes `# doc_id` in the synchronized sentence comments.
    pub fn set_doc_id(&mut self, value: Option<&str>) {
        comment::set_comment(&mut self.comments, "doc_id", value);
    }

    /// Returns `# speaker` from the synchronized sentence comments.
    pub fn speaker(&self) -> Option<&str> {
        self.get_comment("speaker")
    }

    /// Updates or removes `# speaker` in the synchronized sentence comments.
    ///
    /// Passing `None` or `Some("")` removes the comment, matching upstream Stanza.
    pub fn set_speaker(&mut self, value: Option<&str>) {
        comment::set_comment(&mut self.comments, "speaker", value);
    }

    /// Parses `# sentiment` from the synchronized sentence comments as an integer.
    pub fn sentiment(&self) -> Result<Option<i32>> {
        let Some(raw) = self.get_comment("sentiment") else {
            return Ok(None);
        };
        let parsed = raw.parse::<i32>().map_err(|_| {
            StanzaError::document(format!("invalid integer in '# sentiment = {raw}'"))
        })?;
        Ok(Some(parsed))
    }

    /// Updates or removes `# sentiment` in the synchronized sentence comments.
    pub fn set_sentiment(&mut self, value: Option<i32>) {
        match value {
            Some(score) => {
                let formatted = score.to_string();
                comment::set_comment(&mut self.comments, "sentiment", Some(&formatted));
            }
            None => comment::set_comment(&mut self.comments, "sentiment", None),
        }
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to Document.
/// Top-level NLP document container owning [`Sentence`]s, entity [`Span`]s, and [`CorefChain`]s.
///
/// # Thread Safety
///
/// `Document` is an owned, `Send + Sync` value type with no parent back-pointers.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Mirrors `stanza.models.common.doc.Document` (`sentences`, `ents`, `coref`, `text`, `lang`,
/// `to_dict`/`from_dict`), replacing dynamic attributes and cyclic references with typed accessors.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::Document;
///
/// let mut doc = Document::with_text(Vec::new(), "Hello world.");
/// doc.set_lang(Some("en".to_string()));
/// assert_eq!(doc.text(), Some("Hello world."));
/// assert_eq!(doc.lang(), Some("en"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Document {
    sentences: Vec<Sentence>,
    text: Option<String>,
    lang: Option<String>,
    ents: Vec<Span>,
    coref: Vec<CorefChain>,
}

impl Document {
    /// Constructs a new [`Document`] from a list of sentences.
    pub fn new(mut sentences: Vec<Sentence>) -> Self {
        for (idx, sentence) in sentences.iter_mut().enumerate() {
            if sentence.index().is_none() {
                sentence.set_index(Some(idx));
            }
        }
        Self {
            sentences,
            text: None,
            lang: None,
            ents: Vec::new(),
            coref: Vec::new(),
        }
    }

    /// Constructs a new [`Document`] carrying raw document text.
    pub fn with_text(sentences: Vec<Sentence>, text: impl Into<String>) -> Self {
        let mut doc = Self::new(sentences);
        doc.text = Some(text.into());
        doc
    }

    /// Returns the slice of sentences in this document.
    pub fn sentences(&self) -> &[Sentence] {
        &self.sentences
    }

    /// Returns a mutable reference to the sentences vector.
    pub fn sentences_mut(&mut self) -> &mut Vec<Sentence> {
        &mut self.sentences
    }

    /// Appends a sentence to this document, assigning its 0-based index if unset.
    pub fn push_sentence(&mut self, mut sentence: Sentence) {
        if sentence.index().is_none() {
            sentence.set_index(Some(self.sentences.len()));
        }
        self.sentences.push(sentence);
    }

    /// Returns the raw text of this document, if set.
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    /// Sets the raw text of this document.
    pub fn set_text(&mut self, text: Option<String>) {
        self.text = text;
    }

    /// Returns the document's language code, if set.
    pub fn lang(&self) -> Option<&str> {
        self.lang.as_deref()
    }

    /// Sets the document's language code.
    pub fn set_lang(&mut self, lang: Option<String>) {
        self.lang = lang;
    }

    /// Returns the total number of surface tokens across all sentences.
    pub fn num_tokens(&self) -> usize {
        self.sentences.iter().map(Sentence::token_count).sum()
    }

    /// Returns the total number of regular syntactic words across all sentences.
    pub fn num_words(&self) -> usize {
        self.sentences.iter().map(Sentence::word_count).sum()
    }

    /// Iterates over all surface tokens in document order.
    pub fn iter_tokens(&self) -> impl Iterator<Item = &Token> {
        self.sentences.iter().flat_map(|s| s.tokens().iter())
    }

    /// Iterates over all regular syntactic words in document order.
    pub fn iter_words(&self) -> impl Iterator<Item = &Word> {
        self.sentences.iter().flat_map(Sentence::words)
    }

    /// Returns the document-level named-entity spans.
    pub fn ents(&self) -> &[Span] {
        &self.ents
    }

    /// Alias for [`Document::ents`] matching Python Stanza's `doc.entities`.
    pub fn entities(&self) -> &[Span] {
        self.ents()
    }

    /// Replaces the document-level named-entity spans.
    pub fn set_ents(&mut self, ents: Vec<Span>) {
        self.ents = ents;
    }

    /// Returns the coreference chains attached to this document.
    pub fn coref(&self) -> &[CorefChain] {
        &self.coref
    }

    /// Replaces the document's coreference chains and synchronizes word-level [`CorefAttachment`]s.
    ///
    /// Validates all sentence and word indices before mutating word attachments
    /// so an invalid chain leaves existing annotations intact.
    pub fn set_coref(&mut self, chains: Vec<CorefChain>) -> Result<()> {
        // Validate every mention coordinate before mutating document state.
        for chain in &chains {
            for mention in chain.mentions() {
                let Some(sentence) = self.sentences.get(mention.sentence()) else {
                    return Err(StanzaError::document(format!(
                        "coreference mention sentence index {} out of bounds (document has {} sentences)",
                        mention.sentence(),
                        self.sentences.len()
                    )));
                };
                match (mention.start_word(), mention.end_word()) {
                    (CorefWordIndex::Word(start), CorefWordIndex::Word(end)) => {
                        let word_count = sentence.word_count();
                        if end > word_count {
                            return Err(StanzaError::document(format!(
                                "coreference mention word range {start}..{end} out of bounds for sentence {} ({word_count} words)",
                                mention.sentence()
                            )));
                        }
                    }
                    (CorefWordIndex::Empty { empty_index, .. }, CorefWordIndex::Empty { .. }) => {
                        if empty_index == 0 || empty_index > sentence.empty_words().len() {
                            return Err(StanzaError::document(format!(
                                "coreference zero-anaphora empty_index {empty_index} out of bounds for sentence {} ({} empty words)",
                                mention.sentence(),
                                sentence.empty_words().len()
                            )));
                        }
                    }
                    _ => {
                        return Err(StanzaError::document(
                            "coreference mention has mismatched start_word and end_word kinds",
                        ));
                    }
                }
            }
        }

        // Clear previous attachments on all regular and empty words.
        for sentence in &mut self.sentences {
            for word in sentence.words_mut() {
                word.coref_chains_mut().clear();
            }
            for empty_word in sentence.empty_words_mut() {
                empty_word.coref_chains_mut().clear();
            }
        }

        // Attach new CorefAttachment values following upstream doc.py semantics.
        for chain in &chains {
            for (mention_idx, mention) in chain.mentions().iter().enumerate() {
                let sentence = &mut self.sentences[mention.sentence()];
                match (mention.start_word(), mention.end_word()) {
                    (CorefWordIndex::Word(start), CorefWordIndex::Word(end)) => {
                        let is_repr = chain.representative_index() == Some(mention_idx);
                        for (word_idx, word) in sentence.words_mut().enumerate() {
                            if word_idx >= start && word_idx < end {
                                let attachment = CorefAttachment::new(
                                    chain.index(),
                                    chain.representative_text(),
                                    word_idx == start,
                                    word_idx + 1 == end,
                                    is_repr,
                                );
                                word.coref_chains_mut().push(attachment);
                            }
                        }
                    }
                    (CorefWordIndex::Empty { empty_index, .. }, CorefWordIndex::Empty { .. }) => {
                        let attachment = CorefAttachment::new(
                            chain.index(),
                            chain.representative_text(),
                            true,
                            true,
                            false,
                        );
                        sentence.empty_words_mut()[empty_index - 1]
                            .coref_chains_mut()
                            .push(attachment);
                    }
                    _ => {}
                }
            }
        }

        self.coref = chains;
        Ok(())
    }

    /// Reassigns sequential `# sent_id` comments starting from `start_index`.
    pub fn reindex_sentences(&mut self, start_index: usize) {
        for (offset, sentence) in self.sentences.iter_mut().enumerate() {
            let new_id = (start_index + offset).to_string();
            sentence.set_sent_id(Some(&new_id));
        }
    }
}

fn normalize_nullable(value: Option<String>) -> Option<String> {
    match value {
        Some(v) if v == "_" => None,
        other => other,
    }
}

fn normalize_misc(value: Option<String>) -> Option<String> {
    match value {
        Some(v) if v.is_empty() || v == "_" => None,
        other => other,
    }
}

fn format_optional_usize(value: Option<usize>) -> String {
    match value {
        Some(n) => n.to_string(),
        None => "None".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::coref::CorefMention;
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn all_core_document_types_are_send_and_sync() {
        assert_send_sync::<TokenId>();
        assert_send_sync::<WordId>();
        assert_send_sync::<CorefWordIndex>();
        assert_send_sync::<CorefMention>();
        assert_send_sync::<CorefChain>();
        assert_send_sync::<CorefAttachment>();
        assert_send_sync::<Span>();
        assert_send_sync::<Word>();
        assert_send_sync::<Token>();
        assert_send_sync::<Sentence>();
        assert_send_sync::<Document>();
    }

    #[test]
    fn single_ownership_hierarchy_mwt_and_empty_word_ordering() {
        let mut w1 = Word::new(WordId::single(1).unwrap(), "de");
        w1.set_lemma(Some("de".to_string()));
        w1.set_upos(Some("ADP".to_string()));
        w1.set_head(Some(2));
        w1.set_deprel(Some("case".to_string()));

        let mut w2 = Word::new(WordId::single(2).unwrap(), "le");
        w2.set_lemma(Some("le".to_string()));
        w2.set_upos(Some("DET".to_string()));
        w2.set_head(Some(0));
        w2.set_deprel(Some("root".to_string()));

        let mwt = Token::new(TokenId::range(1, 2).unwrap(), "du", vec![w1, w2]).unwrap();
        assert!(mwt.is_mwt());

        let e0 = Word::new(WordId::empty(0, 1).unwrap(), "_");
        let e1 = Word::new(WordId::empty(1, 1).unwrap(), "elided");
        let mut sent = Sentence::with_empty_words(vec![mwt], vec![e1, e0]).unwrap();

        assert_eq!(sent.token_count(), 1);
        assert_eq!(sent.word_count(), 2);
        assert_eq!(sent.empty_words().len(), 2);

        let all_ids: Vec<WordId> = sent.all_words().into_iter().map(Word::id).collect();
        assert_eq!(
            all_ids,
            vec![
                WordId::empty(0, 1).unwrap(),
                WordId::single(1).unwrap(),
                WordId::empty(1, 1).unwrap(),
                WordId::single(2).unwrap(),
            ]
        );

        assert_eq!(
            sent.word_by_id(WordId::empty(1, 1).unwrap())
                .unwrap()
                .text(),
            "elided"
        );
        assert_eq!(
            sent.word_by_id(WordId::single(2).unwrap()).unwrap().pos(),
            Some("DET")
        );

        // Span resolves live token and word slices without duplicating ownership.
        let span = Span::new("du", "MISC", Some(0), Some(2), 0..1);
        assert_eq!(sent.span_tokens(&span).len(), 1);
        assert_eq!(sent.span_words(&span).len(), 2);
        assert_eq!(
            span.pretty_print(),
            "<Span text=du;type=MISC;start_char=0;end_char=2>"
        );

        // Comment-backed metadata synchronization.
        sent.add_comment("# newdoc").unwrap();
        sent.set_sent_id(Some("s1"));
        sent.set_doc_id(Some("d1"));
        sent.set_speaker(Some("Alice"));
        sent.set_sentiment(Some(2));
        assert_eq!(sent.sent_id(), Some("s1"));
        assert_eq!(sent.doc_id(), Some("d1"));
        assert_eq!(sent.speaker(), Some("Alice"));
        assert_eq!(sent.sentiment().unwrap(), Some(2));
        sent.set_speaker(Some(""));
        assert_eq!(sent.speaker(), None);
        assert!(!sent.has_comment("speaker"));
    }

    #[test]
    fn sentence_constituency_and_comment_bidirectional_sync() {
        let word = Word::new(WordId::single(1).unwrap(), "Hello");
        let token = Token::from_word(word).unwrap();
        let mut sent = Sentence::new(vec![token]);

        // Set via Tree API updates comment.
        let tree = Tree::from_ptb_str("(ROOT (INTJ (UH Hello)))").unwrap();
        sent.set_constituency(Some(tree.clone()));
        assert_eq!(sent.constituency(), Some(&tree));
        assert_eq!(
            sent.get_comment("constituency"),
            Some("(ROOT (INTJ (UH Hello)))")
        );

        // Clear via remove_comment clears Tree.
        assert_eq!(sent.remove_comment("constituency"), 1);
        assert_eq!(sent.constituency(), None);
        assert!(!sent.has_comment("constituency"));

        // Add via comment with *NL* newline escape parses into Tree.
        sent.add_comment("# constituency = (ROOT*NL*  (INTJ (UH Hello)))")
            .unwrap();
        assert_eq!(sent.constituency(), Some(&tree));

        // Malformed constituency comment returns E103 without corrupting existing state.
        let err = sent
            .add_comment("# constituency = (ROOT (UNCLOSED")
            .unwrap_err();
        assert_eq!(err.code(), "E103");
        assert_eq!(sent.constituency(), Some(&tree));

        let empty_err = sent.set_comment("constituency", Some("")).unwrap_err();
        assert_eq!(empty_err.code(), "E103");

        let multi_err = sent
            .set_comment("constituency", Some("(ROOT (UH A)) (ROOT (UH B))"))
            .unwrap_err();
        assert_eq!(multi_err.code(), "E103");

        // clear_constituency removes both tree and comment.
        sent.clear_constituency();
        assert_eq!(sent.constituency(), None);
        assert!(!sent.has_comment("constituency"));
    }

    #[test]
    fn literal_underscore_lemma_and_coref_attachment_sync() {
        let mut underscore_word = Word::new(WordId::single(1).unwrap(), "_");
        underscore_word.set_lemma(Some("_".to_string()));
        assert_eq!(underscore_word.lemma(), Some("_"));

        let mut normal_word = Word::new(WordId::single(2).unwrap(), "cat");
        normal_word.set_lemma(Some("_".to_string()));
        assert_eq!(normal_word.lemma(), None);

        let t1 = Token::from_word(underscore_word).unwrap();
        let t2 = Token::from_word(normal_word).unwrap();
        let sent = Sentence::new(vec![t1, t2]);
        let mut doc = Document::new(vec![sent]);

        let mention = CorefMention::from_word_span(0, 0, 2).unwrap();
        let chain = CorefChain::new(0, vec![mention], "_ cat", Some(0)).unwrap();
        doc.set_coref(vec![chain]).unwrap();

        let words: Vec<&Word> = doc.iter_words().collect();
        assert_eq!(words[0].coref_chains().len(), 1);
        assert!(words[0].coref_chains()[0].is_start());
        assert!(!words[0].coref_chains()[0].is_end());
        assert!(words[0].coref_chains()[0].is_representative());
        assert!(!words[1].coref_chains()[0].is_start());
        assert!(words[1].coref_chains()[0].is_end());
        assert!(words[1].coref_chains()[0].is_representative());
    }

    #[test]
    fn dependency_root_and_pretty_print_formats() {
        let mut w1 = Word::new(WordId::single(1).unwrap(), "Chris");
        w1.set_lemma(Some("Chris".to_string()));
        w1.set_upos(Some("PROPN".to_string()));
        w1.set_head(Some(2));
        w1.set_deprel(Some("nsubj".to_string()));

        let mut w2 = Word::new(WordId::single(2).unwrap(), "wrote");
        w2.set_upos(Some("VERB".to_string()));
        w2.set_head(Some(0));
        w2.set_deprel(Some("root".to_string()));

        assert_eq!(
            w1.pretty_print(),
            "<Word id=1;text=Chris;lemma=Chris;upos=PROPN;head=2;deprel=nsubj>"
        );
        let root_dep = Dependency::new(None, w2.deprel(), &w2);
        assert!(root_dep.is_root());
        assert_eq!(root_dep.governor_id(), 0);
        assert_eq!(root_dep.governor_text(), "ROOT");

        let child_dep = Dependency::new(Some(&w2), w1.deprel(), &w1);
        assert!(!child_dep.is_root());
        assert_eq!(child_dep.governor_id(), 2);
        assert_eq!(child_dep.governor_text(), "wrote");
    }
}
