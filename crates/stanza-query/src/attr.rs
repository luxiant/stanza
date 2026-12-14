//! Sentence-level attribute indexing view (`SentenceView`) bridging layer-2 `stanza-resf-doc`.
//!
//! Because layer-2 [`Sentence`] follows a single-ownership tree without parent pointers
//! (`Sentence -> Token -> Word`, with `ner` and character offsets stored on [`Token`]),
//! [`SentenceView`] builds an $O(1)$ lookup table linking every syntactic [`Word`] and
//! Enhanced UD empty node to its owning [`Token`] metadata and parsed morphological features.

// DD:DQ-173 — Implements SentenceView and AttrKey for O(1) Word/Token attribute lookup without modifying layer-2 stanza-resf-doc.
// DD:DQ-185 — Enforces strict xpos/upos separation (no xpos->upos fallback) and adjacent-offset group text joining.

use std::borrow::Cow;
use std::collections::BTreeMap;

use stanza_resf_doc::doc::misc_to_space_after;
use stanza_resf_doc::{Sentence, Token, Word, WordId};

/// Canonical attribute keys supported across TokensRegex, Semgrex, and Ssurgeon.
///
/// Follows upstream `stanza/server/java_protobuf_requests.py` and CoreNLP `AnnotationLookup`:
/// `pos`, `tag`, and `xpos` map strictly to [`Word::xpos`] without falling back to `upos`,
/// while `cpos` and `upos` map strictly to [`Word::upos`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AttrKey {
    /// Surface text (`word`, `text`, `value`, `current`).
    Word,
    /// Morphological lemma (`lemma`).
    Lemma,
    /// Language-specific POS tag (`pos`, `tag`, `xpos` -> [`Word::xpos`]).
    Xpos,
    /// Universal POS tag (`cpos`, `upos` -> [`Word::upos`]).
    Upos,
    /// Named-entity tag sourced from the owning [`Token::ner`] (`ner`).
    Ner,
    /// Raw CoNLL-U `FEATS` string (`feats`, `morpho`, `morphofeatures`).
    Feats,
    /// Individual morphological feature key lookup (`feats.<Key>`).
    FeatKey(String),
    /// Basic dependency relation label (`deprel`).
    Deprel,
    /// Basic dependency head index (`head`, `headidx`).
    Head,
    /// 1-indexed major word ID (`index`, `idx`).
    Index,
    /// Whether this node is an Enhanced UD empty node (`is_empty`).
    IsEmpty,
    /// Raw CoNLL-U `MISC` column (`misc`).
    Misc,
    /// Trailing whitespace (`after`).
    After,
    /// Leading whitespace (`before`).
    Before,
    /// Owning MWT surface text (`mwt_text`).
    MwtText,
    /// Whether this word belongs to a multi-word token (`is_mwt`).
    IsMwt,
    /// Whether this word is the first word of a multi-word token (`is_first_mwt`).
    IsFirstMwt,
    /// Raw CoNLL-U `MISC` column of the owning MWT token (`mwt_misc`).
    MwtMisc,
}

impl AttrKey {
    /// Parses a CoreNLP/Stanza attribute name into a canonical [`AttrKey`].
    ///
    /// Returns `None` for unrecognized attribute names so callers can reject them
    /// explicitly with [`stanza_resf_infra::StanzaError::QueryParse`] (`E501`).
    pub fn parse(raw: &str) -> Option<Self> {
        if let Some(feat_key) = raw.strip_prefix("feats.") {
            if !feat_key.is_empty() {
                return Some(Self::FeatKey(feat_key.to_string()));
            }
            return None;
        }
        match raw {
            "word" | "text" | "value" | "current" => Some(Self::Word),
            "lemma" => Some(Self::Lemma),
            "pos" | "tag" | "xpos" => Some(Self::Xpos),
            "cpos" | "upos" => Some(Self::Upos),
            "ner" => Some(Self::Ner),
            "feats" | "morpho" | "morphofeatures" => Some(Self::Feats),
            "deprel" => Some(Self::Deprel),
            "head" | "headidx" => Some(Self::Head),
            "index" | "idx" => Some(Self::Index),
            "is_empty" => Some(Self::IsEmpty),
            "misc" => Some(Self::Misc),
            "after" => Some(Self::After),
            "before" => Some(Self::Before),
            "mwt_text" => Some(Self::MwtText),
            "is_mwt" => Some(Self::IsMwt),
            "is_first_mwt" => Some(Self::IsFirstMwt),
            "mwt_misc" => Some(Self::MwtMisc),
            _ => None,
        }
    }

    /// Returns the canonical primary string label for this attribute key.
    pub fn canonical_name(&self) -> Cow<'_, str> {
        match self {
            Self::Word => Cow::Borrowed("word"),
            Self::Lemma => Cow::Borrowed("lemma"),
            Self::Xpos => Cow::Borrowed("pos"),
            Self::Upos => Cow::Borrowed("cpos"),
            Self::Ner => Cow::Borrowed("ner"),
            Self::Feats => Cow::Borrowed("morphofeatures"),
            Self::FeatKey(key) => Cow::Owned(format!("feats.{key}")),
            Self::Deprel => Cow::Borrowed("deprel"),
            Self::Head => Cow::Borrowed("head"),
            Self::Index => Cow::Borrowed("idx"),
            Self::IsEmpty => Cow::Borrowed("is_empty"),
            Self::Misc => Cow::Borrowed("misc"),
            Self::After => Cow::Borrowed("after"),
            Self::Before => Cow::Borrowed("before"),
            Self::MwtText => Cow::Borrowed("mwt_text"),
            Self::IsMwt => Cow::Borrowed("is_mwt"),
            Self::IsFirstMwt => Cow::Borrowed("is_first_mwt"),
            Self::MwtMisc => Cow::Borrowed("mwt_misc"),
        }
    }
}

/// Borrowed view of a single [`Word`] (regular syntactic word or Enhanced UD empty node)
/// paired with its owning [`Token`] metadata.
#[derive(Debug, Clone)]
pub struct WordView<'a> {
    word: &'a Word,
    token: Option<&'a Token>,
    regular_index: Option<usize>,
    is_mwt: bool,
    is_first_mwt: bool,
    is_last_mwt: bool,
    feats_map: BTreeMap<&'a str, &'a str>,
}

impl<'a> WordView<'a> {
    /// Returns the underlying layer-2 [`Word`].
    pub const fn word(&self) -> &'a Word {
        self.word
    }

    /// Returns the owning [`Token`], or `None` for Enhanced UD empty nodes.
    pub const fn token(&self) -> Option<&'a Token> {
        self.token
    }

    /// Returns the 0-based position among regular words (`None` for empty nodes).
    pub const fn regular_index(&self) -> Option<usize> {
        self.regular_index
    }

    /// Returns the CoNLL-U [`WordId`] of this word.
    pub const fn id(&self) -> WordId {
        self.word.id()
    }

    /// Returns `true` if this view represents an Enhanced UD empty node (`a.b`).
    pub const fn is_empty_node(&self) -> bool {
        self.word.is_empty_node()
    }

    /// Returns the inclusive start character offset from the word or its owning token.
    pub fn start_char(&self) -> Option<usize> {
        self.word
            .start_char()
            .or_else(|| self.token.and_then(Token::start_char))
    }

    /// Returns the exclusive end character offset from the word or its owning token.
    pub fn end_char(&self) -> Option<usize> {
        self.word
            .end_char()
            .or_else(|| self.token.and_then(Token::end_char))
    }

    /// Returns the parsed `FEATS` map (`Key -> Value`) in deterministic key order.
    pub const fn feats_map(&self) -> &BTreeMap<&'a str, &'a str> {
        &self.feats_map
    }

    /// Looks up a single morphological feature value by key (e.g., `"Number"` -> `Some("Sing")`).
    pub fn feat(&self, key: &str) -> Option<&'a str> {
        self.feats_map.get(key).copied()
    }

    /// Looks up the string value of `key` on this word view.
    ///
    /// Returns `None` when the attribute is absent (never coerces missing `xpos` to `upos`).
    pub fn attr(&self, key: &AttrKey) -> Option<Cow<'a, str>> {
        match key {
            AttrKey::Word => Some(Cow::Borrowed(self.word.text())),
            AttrKey::Lemma => self.word.lemma().map(Cow::Borrowed),
            AttrKey::Xpos => self.word.xpos().map(Cow::Borrowed),
            AttrKey::Upos => self.word.upos().map(Cow::Borrowed),
            AttrKey::Ner => self.token.and_then(Token::ner).map(Cow::Borrowed),
            AttrKey::Feats => self.word.feats().map(Cow::Borrowed),
            AttrKey::FeatKey(feat_key) => self.feat(feat_key).map(Cow::Borrowed),
            AttrKey::Deprel => self.word.deprel().map(Cow::Borrowed),
            AttrKey::Head => self.word.head().map(|h| Cow::Owned(h.to_string())),
            AttrKey::Index => Some(Cow::Owned(self.word.id().major().to_string())),
            AttrKey::IsEmpty => Some(Cow::Borrowed(if self.word.is_empty_node() {
                "true"
            } else {
                "false"
            })),
            AttrKey::Misc => self.word.misc().map(Cow::Borrowed),
            AttrKey::After => match self.token {
                Some(tok) => {
                    if self.is_mwt && !self.is_last_mwt {
                        Some(Cow::Borrowed(""))
                    } else {
                        Some(Cow::Borrowed(tok.spaces_after()))
                    }
                }
                None => Some(Cow::Owned(misc_to_space_after(self.word.misc()))),
            },
            AttrKey::Before => self.token.map(|tok| Cow::Borrowed(tok.spaces_before())),
            AttrKey::MwtText => {
                if self.is_mwt {
                    self.token.map(|tok| Cow::Borrowed(tok.text()))
                } else {
                    None
                }
            }
            AttrKey::IsMwt => Some(Cow::Borrowed(if self.is_mwt { "true" } else { "false" })),
            AttrKey::IsFirstMwt => Some(Cow::Borrowed(if self.is_first_mwt {
                "true"
            } else {
                "false"
            })),
            AttrKey::MwtMisc => {
                if self.is_mwt {
                    self.token.and_then(Token::misc).map(Cow::Borrowed)
                } else {
                    None
                }
            }
        }
    }

    /// Looks up an attribute by raw string name using [`AttrKey::parse`].
    pub fn attr_by_name(&self, name: &str) -> Option<Cow<'a, str>> {
        let key = AttrKey::parse(name)?;
        self.attr(&key)
    }
}

/// Sentence-level $O(1)$ attribute index view over a borrowed layer-2 [`Sentence`].
#[derive(Debug, Clone)]
pub struct SentenceView<'a> {
    sentence: &'a Sentence,
    regular_words: Vec<WordView<'a>>,
    empty_words: Vec<WordView<'a>>,
    by_id: BTreeMap<WordId, WordSlot>,
}

#[derive(Debug, Clone, Copy)]
enum WordSlot {
    Regular(usize),
    Empty(usize),
}

impl<'a> SentenceView<'a> {
    /// Builds an indexed view over all regular words and Enhanced UD empty nodes of `sentence`.
    pub fn new(sentence: &'a Sentence) -> Self {
        let mut regular_words = Vec::new();
        let mut by_id = BTreeMap::new();

        for token in sentence.tokens() {
            let words = token.words();
            let is_mwt = token.is_mwt();
            let last_idx = words.len().saturating_sub(1);
            for (offset, word) in words.iter().enumerate() {
                let reg_idx = regular_words.len();
                let feats_map = parse_feats_map(word.feats());
                regular_words.push(WordView {
                    word,
                    token: Some(token),
                    regular_index: Some(reg_idx),
                    is_mwt,
                    is_first_mwt: is_mwt && offset == 0,
                    is_last_mwt: is_mwt && offset == last_idx,
                    feats_map,
                });
                by_id.insert(word.id(), WordSlot::Regular(reg_idx));
            }
        }

        let mut empty_words = Vec::with_capacity(sentence.empty_words().len());
        for word in sentence.empty_words() {
            let emp_idx = empty_words.len();
            let feats_map = parse_feats_map(word.feats());
            empty_words.push(WordView {
                word,
                token: None,
                regular_index: None,
                is_mwt: false,
                is_first_mwt: false,
                is_last_mwt: false,
                feats_map,
            });
            by_id.insert(word.id(), WordSlot::Empty(emp_idx));
        }

        Self {
            sentence,
            regular_words,
            empty_words,
            by_id,
        }
    }

    /// Returns the underlying borrowed [`Sentence`].
    pub const fn sentence(&self) -> &'a Sentence {
        self.sentence
    }

    /// Returns the ordered slice of regular syntactic words (excluding empty nodes).
    pub fn regular_words(&self) -> &[WordView<'a>] {
        &self.regular_words
    }

    /// Returns the slice of Enhanced UD empty nodes.
    pub fn empty_words(&self) -> &[WordView<'a>] {
        &self.empty_words
    }

    /// Returns the number of regular syntactic words in the sentence.
    pub fn regular_len(&self) -> usize {
        self.regular_words.len()
    }

    /// Looks up a regular syntactic word by 0-based position.
    pub fn regular_word(&self, index: usize) -> Option<&WordView<'a>> {
        self.regular_words.get(index)
    }

    /// Looks up any regular word or empty node in $O(\log N)$ by its CoNLL-U [`WordId`].
    pub fn get_by_id(&self, id: WordId) -> Option<&WordView<'a>> {
        match self.by_id.get(&id).copied()? {
            WordSlot::Regular(idx) => self.regular_words.get(idx),
            WordSlot::Empty(idx) => self.empty_words.get(idx),
        }
    }

    /// Returns all regular words and empty nodes sorted in canonical CoNLL-U [`WordId`] order.
    pub fn all_words(&self) -> Vec<&WordView<'a>> {
        let mut out = Vec::with_capacity(self.by_id.len());
        for slot in self.by_id.values() {
            match *slot {
                WordSlot::Regular(idx) => {
                    if let Some(w) = self.regular_words.get(idx) {
                        out.push(w);
                    }
                }
                WordSlot::Empty(idx) => {
                    if let Some(w) = self.empty_words.get(idx) {
                        out.push(w);
                    }
                }
            }
        }
        out
    }

    /// Joins surface texts for the half-open regular-word span `[begin, end)` using CoreNLP's
    /// `ChunkAnnotationUtils.getTokenText` spacing rule.
    ///
    /// When consecutive words both carry character offsets and `prev_end == cur_start`, no
    /// delimiter is inserted (e.g., `"Opal"` + `"!"` -> `"Opal!"`); otherwise a single ASCII
    /// space `" "` separates adjacent tokens.
    pub fn join_span_text(&self, begin: usize, end: usize) -> String {
        let clamped_end = end.min(self.regular_words.len());
        if begin >= clamped_end {
            return String::new();
        }
        let mut out = String::new();
        let mut prev_end: Option<usize> = None;
        for view in &self.regular_words[begin..clamped_end] {
            let mut include_space = !out.is_empty();
            if let (Some(cur_start), Some(cur_end)) = (view.start_char(), view.end_char()) {
                if prev_end == Some(cur_start) {
                    include_space = false;
                }
                prev_end = Some(cur_end);
            } else {
                prev_end = None;
            }
            if include_space {
                out.push(' ');
            }
            out.push_str(view.word.text());
        }
        out
    }
}

/// Parses a CoNLL-U `FEATS` string (`Key1=Val1|Key2=Val2`) into a deterministic map.
pub(crate) fn parse_feats_map(feats: Option<&str>) -> BTreeMap<&str, &str> {
    let mut map = BTreeMap::new();
    let Some(raw) = feats else {
        return map;
    };
    if raw.is_empty() || raw == "_" {
        return map;
    }
    for item in raw.split('|') {
        if let Some((k, v)) = item.split_once('=')
            && !k.is_empty()
        {
            map.insert(k, v);
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::CoNLL;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn attr_types_are_send_and_sync() {
        assert_send_sync::<AttrKey>();
        assert_send_sync::<WordView<'static>>();
        assert_send_sync::<SentenceView<'static>>();
    }

    #[test]
    fn strict_xpos_upos_separation_and_token_ner_lookup() {
        let conllu = "\
# text = Unban Mox Opal!
1\tUnban\tunban\tVERB\t_\tMood=Imp|VerbForm=Fin\t0\troot\t_\tstart_char=0|end_char=5
2\tMox\tMox\tPROPN\tNNP\tNumber=Sing\t3\tcompound\t_\tstart_char=6|end_char=9
3\tOpal\tOpal\tPROPN\tNNP\tNumber=Sing\t1\tobj\t_\tSpaceAfter=No|start_char=10|end_char=14|ner=GEM
4\t!\t!\tPUNCT\t.\t_\t1\tpunct\t_\tSpaceAfter=No|start_char=14|end_char=15
";
        let doc = CoNLL::conll2doc(conllu).unwrap();
        let sent = &doc.sentences()[0];
        let view = SentenceView::new(sent);

        assert_eq!(view.regular_len(), 4);

        // Word 1 has UPOS="VERB" and XPOS=None; pos/tag/xpos must NOT fall back to UPOS.
        let w1 = view.regular_word(0).unwrap();
        assert_eq!(w1.attr(&AttrKey::Upos).as_deref(), Some("VERB"));
        assert_eq!(w1.attr(&AttrKey::Xpos), None);
        assert_eq!(w1.attr_by_name("pos"), None);
        assert_eq!(w1.attr_by_name("tag"), None);
        assert_eq!(w1.attr_by_name("cpos").as_deref(), Some("VERB"));
        assert_eq!(w1.feat("Mood"), Some("Imp"));
        assert_eq!(w1.attr_by_name("feats.VerbForm").as_deref(), Some("Fin"));

        // Word 3 carries token-level NER="GEM" and XPOS="NNP".
        let w3 = view.regular_word(2).unwrap();
        assert_eq!(w3.attr(&AttrKey::Xpos).as_deref(), Some("NNP"));
        assert_eq!(w3.attr(&AttrKey::Upos).as_deref(), Some("PROPN"));
        assert_eq!(w3.attr(&AttrKey::Ner).as_deref(), Some("GEM"));
        assert_eq!(w3.attr(&AttrKey::Deprel).as_deref(), Some("obj"));
        assert_eq!(w3.attr(&AttrKey::Index).as_deref(), Some("3"));
        assert_eq!(w3.attr(&AttrKey::IsEmpty).as_deref(), Some("false"));

        // CoreNLP ChunkAnnotationUtils.getTokenText rule: adjacent offsets join without space.
        assert_eq!(view.join_span_text(2, 4), "Opal!");
        assert_eq!(view.join_span_text(1, 3), "Mox Opal");
    }

    #[test]
    fn empty_nodes_and_mwt_attributes_are_indexed() {
        let conllu = "\
# text = It's coffee and Bill tea.
1-2\tIt's\t_\t_\t_\t_\t_\t_\t_\t_
1\tIt\tit\tPRON\tPRP\tNumber=Sing\t3\tnsubj\t3:nsubj\t_
2\t's\tbe\tAUX\tVBZ\tTense=Pres\t3\tcop\t3:cop\t_
3\tcoffee\tcoffee\tNOUN\tNN\tNumber=Sing\t0\troot\t0:root\t_
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t5.1:cc\t_
5\tBill\tBill\tPROPN\tNNP\tNumber=Sing\t3\tconj\t5.1:nsubj\t_
5.1\tlikes\tlike\tVERB\tVBZ\t_\t_\t_\t3:conj:and\tCopyOf=3
6\ttea\ttea\tNOUN\tNN\tNumber=Sing\t5\torphan\t5.1:obj\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t3\tpunct\t3:punct\t_
";
        let doc = CoNLL::conll2doc(conllu).unwrap();
        let view = SentenceView::new(&doc.sentences()[0]);

        assert_eq!(view.regular_len(), 7);
        assert_eq!(view.empty_words().len(), 1);
        assert_eq!(view.all_words().len(), 8);

        let w1 = view.regular_word(0).unwrap();
        assert_eq!(w1.attr(&AttrKey::IsMwt).as_deref(), Some("true"));
        assert_eq!(w1.attr(&AttrKey::IsFirstMwt).as_deref(), Some("true"));
        assert_eq!(w1.attr(&AttrKey::MwtText).as_deref(), Some("It's"));
        assert_eq!(w1.attr(&AttrKey::After).as_deref(), Some(""));

        let w2 = view.regular_word(1).unwrap();
        assert_eq!(w2.attr(&AttrKey::IsMwt).as_deref(), Some("true"));
        assert_eq!(w2.attr(&AttrKey::IsFirstMwt).as_deref(), Some("false"));
        assert_eq!(w2.attr(&AttrKey::After).as_deref(), Some(" "));

        let empty = view
            .get_by_id(WordId::Empty { major: 5, minor: 1 })
            .unwrap();
        assert_eq!(empty.attr(&AttrKey::IsEmpty).as_deref(), Some("true"));
        assert_eq!(empty.attr(&AttrKey::Word).as_deref(), Some("likes"));
        assert_eq!(empty.attr(&AttrKey::Index).as_deref(), Some("5"));

        // Without character offsets, join_span_text separates tokens by a single space.
        assert_eq!(view.join_span_text(5, 7), "tea .");
    }

    #[test]
    fn unknown_attr_key_returns_none() {
        assert_eq!(AttrKey::parse("unknown_attr"), None);
        assert_eq!(AttrKey::parse("feats."), None);
    }
}
