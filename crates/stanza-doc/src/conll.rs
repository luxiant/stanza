//! Pure-standard-library bidirectional CoNLL-U codec (`CoNLL`).
//!
//! Provides lossless round-trip parsing and serialization for Universal
//! Dependencies CoNLL-U documents including comments, multi-word tokens (MWT),
//! Enhanced UD empty nodes, literal `"_"` forms/lemmas, and 1-indexed error
//! locations (`StanzaError::Conll`, `E102`).

// DD:DQ-18 — Implements the CoNLL-U codec with std only and #[non_exhaustive] option structs.
// DD:DQ-30 — Exposes the CoNLL namespace with 8 entry points and *_with_options variants.
// DD:DQ-31 — Enforces lossless comment/MWT/empty-node round-trip and strict E102 diagnostics.
// DD:DQ-32 — Sets lossless CoNLL defaults (ignore_gapping=false, trailing "\n\n") with ConllReadOptions/ConllWriteOptions.

use std::fs;
use std::path::Path;

use stanza_resf_infra::{Result, StanzaError};

use crate::doc::dict::apply_whitespace_from_misc;
use crate::doc::{
    Document, DocumentDict, Sentence, Token, TokenDict, TokenId, Word, WordId, misc_get,
    split_comment,
};

/// Number of tab-separated columns mandated by the CoNLL-U specification.
pub const CONLL_FIELD_COUNT: usize = 10;

/// Options controlling CoNLL-U parsing behavior.
///
/// Defaults preserve lossless round-trip semantics (`ignore_gapping = false`,
/// `keep_line_numbers = false`, `reconstruct_text = false`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ConllReadOptions {
    /// When `true`, Enhanced UD empty-node rows (`a.b`) are skipped on load
    /// (matching Python Stanza's `ignore_gapping=True`). Defaults to `false`.
    pub ignore_gapping: bool,
    /// When `true`, records the 0-based source line index on parsed tokens and
    /// words via `line_number`. Defaults to `false`.
    pub keep_line_numbers: bool,
    /// When `true`, reconstructs `Document::text`, `Sentence::text`, token
    /// character offsets (`start_char`/`end_char`), and runs `Document::build_ents`.
    /// Defaults to `false`.
    pub reconstruct_text: bool,
}

impl ConllReadOptions {
    /// Creates a new [`ConllReadOptions`] with lossless default settings.
    pub const fn new() -> Self {
        Self {
            ignore_gapping: false,
            keep_line_numbers: false,
            reconstruct_text: false,
        }
    }

    /// Sets [`ConllReadOptions::ignore_gapping`].
    pub const fn with_ignore_gapping(mut self, ignore_gapping: bool) -> Self {
        self.ignore_gapping = ignore_gapping;
        self
    }

    /// Sets [`ConllReadOptions::keep_line_numbers`].
    pub const fn with_keep_line_numbers(mut self, keep_line_numbers: bool) -> Self {
        self.keep_line_numbers = keep_line_numbers;
        self
    }

    /// Sets [`ConllReadOptions::reconstruct_text`].
    pub const fn with_reconstruct_text(mut self, reconstruct_text: bool) -> Self {
        self.reconstruct_text = reconstruct_text;
        self
    }
}

/// Options controlling CoNLL-U serialization behavior.
///
/// Defaults preserve lossless round-trip semantics (`include_comments = true`,
/// `synthesize_comments = false`, `include_offsets = false`,
/// `insert_dummy_head = false`, `sort_feats = false`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConllWriteOptions {
    /// Whether to emit sentence `# ...` comment lines. Defaults to `true`.
    pub include_comments: bool,
    /// Whether to synthesize missing `# text = ...` and `# sent_id = <idx>`
    /// comments (matching Python Stanza's `Document` behavior). Defaults to `false`.
    pub synthesize_comments: bool,
    /// Whether to append `start_char=<n>` and `end_char=<n>` into column 10
    /// (`MISC`) when present on a token or word and not already in `MISC`.
    /// Defaults to `false`.
    pub include_offsets: bool,
    /// Whether to insert dummy `HEAD = id - 1` for regular words whose `head`
    /// is `None` (required by some UD evaluation scripts). Defaults to `false`.
    pub insert_dummy_head: bool,
    /// Whether to sort pipe-delimited `FEATS` case-insensitively on output.
    /// Defaults to `false`.
    pub sort_feats: bool,
}

impl Default for ConllWriteOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ConllWriteOptions {
    /// Creates a new [`ConllWriteOptions`] with lossless default settings.
    pub const fn new() -> Self {
        Self {
            include_comments: true,
            synthesize_comments: false,
            include_offsets: false,
            insert_dummy_head: false,
            sort_feats: false,
        }
    }

    /// Sets [`ConllWriteOptions::include_comments`].
    pub const fn with_include_comments(mut self, include_comments: bool) -> Self {
        self.include_comments = include_comments;
        self
    }

    /// Sets [`ConllWriteOptions::synthesize_comments`].
    pub const fn with_synthesize_comments(mut self, synthesize_comments: bool) -> Self {
        self.synthesize_comments = synthesize_comments;
        self
    }

    /// Sets [`ConllWriteOptions::include_offsets`].
    pub const fn with_include_offsets(mut self, include_offsets: bool) -> Self {
        self.include_offsets = include_offsets;
        self
    }

    /// Sets [`ConllWriteOptions::insert_dummy_head`].
    pub const fn with_insert_dummy_head(mut self, insert_dummy_head: bool) -> Self {
        self.insert_dummy_head = insert_dummy_head;
        self
    }

    /// Sets [`ConllWriteOptions::sort_feats`].
    pub const fn with_sort_feats(mut self, sort_feats: bool) -> Self {
        self.sort_feats = sort_feats;
        self
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline round-trip doctest to CoNLL.
/// Bidirectional Universal Dependencies CoNLL-U codec namespace.
///
/// Mirrors `stanza.utils.conll.CoNLL` with lossless round-tripping of comments, multi-word
/// tokens, empty nodes, `MISC` attributes, and optional `# constituency` annotations.
///
/// # Errors
///
/// Parsing methods return [`StanzaError::Conll`] (`E102`) on malformed columns, invalid IDs,
/// or out-of-range multi-word token spans, and [`StanzaError::Io`] (`E001`) on file I/O errors.
///
/// # Thread Safety
///
/// `CoNLL` is a stateless, `Copy + Send + Sync` namespace type.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// All serialization and parsing rules are deterministic, and optional settings are passed via
/// [`ConllReadOptions`] and [`ConllWriteOptions`] instead of keyword arguments.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_doc::CoNLL;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let input = concat!(
///     "# text = Hello.\n",
///     "1\tHello\thello\tINTJ\tUH\t_\t0\troot\t_\tSpaceAfter=No\n",
///     "2\t.\t.\tPUNCT\t.\t_\t1\tpunct\t_\t_\n\n",
/// );
/// let doc = CoNLL::conll2doc(input)?;
/// assert_eq!(doc.sentences().len(), 1);
/// assert!(CoNLL::doc2conll_text(&doc).contains("1\tHello\thello"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct CoNLL;

impl CoNLL {
    /// Parses a CoNLL-U string into a [`Document`] using default lossless options.
    pub fn conll2doc(input: &str) -> Result<Document> {
        Self::conll2doc_with_options(input, &ConllReadOptions::default())
    }

    /// Parses a CoNLL-U string into a [`Document`] using custom [`ConllReadOptions`].
    pub fn conll2doc_with_options(input: &str, options: &ConllReadOptions) -> Result<Document> {
        let mut sentences = parse_conll_sentences(input, options)?;
        for (idx, sent) in sentences.iter_mut().enumerate() {
            sent.set_index(Some(idx));
        }

        let mut doc = Document::new(sentences);
        if options.reconstruct_text {
            reconstruct_document_text(&mut doc);
            doc.build_ents()?;
        }
        Ok(doc)
    }

    /// Reads and parses a UTF-8 CoNLL-U file into a [`Document`] using default lossless options.
    pub fn conll2doc_file(path: impl AsRef<Path>) -> Result<Document> {
        Self::conll2doc_file_with_options(path, &ConllReadOptions::default())
    }

    /// Reads and parses a UTF-8 CoNLL-U file into a [`Document`] using custom [`ConllReadOptions`].
    pub fn conll2doc_file_with_options(
        path: impl AsRef<Path>,
        options: &ConllReadOptions,
    ) -> Result<Document> {
        let path_ref = path.as_ref();
        let content = fs::read_to_string(path_ref).map_err(|err| {
            StanzaError::io("read CoNLL-U file", Some(path_ref.to_path_buf()), err)
        })?;
        Self::conll2doc_with_options(&content, options)
    }

    /// Converts a [`Document`] into nested 10-column CoNLL-U rows (`sentences -> rows -> 10 fields`).
    pub fn doc2conll(doc: &Document) -> Vec<Vec<Vec<String>>> {
        Self::doc2conll_with_options(doc, &ConllWriteOptions::default())
    }

    /// Converts a [`Document`] into nested 10-column CoNLL-U rows using custom [`ConllWriteOptions`].
    pub fn doc2conll_with_options(
        doc: &Document,
        options: &ConllWriteOptions,
    ) -> Vec<Vec<Vec<String>>> {
        doc.sentences()
            .iter()
            .map(|sentence| sentence_to_conll_rows(sentence, options))
            .collect()
    }

    /// Serializes a [`Document`] into deterministic LF-delimited CoNLL-U text.
    ///
    /// Empty documents yield `""`. Non-empty documents separate sentences with
    /// `"\n\n"` and end with a trailing blank line (`"\n\n"`).
    pub fn doc2conll_text(doc: &Document) -> String {
        Self::doc2conll_text_with_options(doc, &ConllWriteOptions::default())
    }

    /// Serializes a [`Document`] into deterministic LF-delimited CoNLL-U text using custom options.
    pub fn doc2conll_text_with_options(doc: &Document, options: &ConllWriteOptions) -> String {
        if doc.sentences().is_empty() {
            return String::new();
        }

        let mut blocks = Vec::with_capacity(doc.sentences().len());
        for (idx, sentence) in doc.sentences().iter().enumerate() {
            let mut lines = Vec::new();
            if options.include_comments {
                let mut comments = sentence.comments().to_vec();
                if options.synthesize_comments {
                    if let Some(sent_text) = sentence.text()
                        && !sentence.has_comment("text")
                    {
                        let normalized = sent_text.split_whitespace().collect::<Vec<_>>().join(" ");
                        comments.push(format!("# text = {normalized}"));
                    }
                    if sentence.sent_id().is_none() {
                        let sent_idx = sentence.index().unwrap_or(idx);
                        comments.push(format!("# sent_id = {sent_idx}"));
                    }
                }
                lines.extend(comments);
            }
            for row in sentence_to_conll_rows(sentence, options) {
                lines.push(row.join("\t"));
            }
            blocks.push(lines.join("\n"));
        }

        format!("{}\n\n", blocks.join("\n\n"))
    }

    /// Writes a [`Document`] to a UTF-8 CoNLL-U file using default lossless options.
    pub fn write_doc2conll(doc: &Document, path: impl AsRef<Path>) -> Result<()> {
        Self::write_doc2conll_with_options(doc, path, &ConllWriteOptions::default())
    }

    /// Writes a [`Document`] to a UTF-8 CoNLL-U file using custom [`ConllWriteOptions`].
    pub fn write_doc2conll_with_options(
        doc: &Document,
        path: impl AsRef<Path>,
        options: &ConllWriteOptions,
    ) -> Result<()> {
        let path_ref = path.as_ref();
        let text = Self::doc2conll_text_with_options(doc, options);
        fs::write(path_ref, text)
            .map_err(|err| StanzaError::io("write CoNLL-U file", Some(path_ref.to_path_buf()), err))
    }

    /// Parses a CoNLL-U string directly into a [`DocumentDict`] using default lossless options.
    pub fn conll2dict(input: &str) -> Result<DocumentDict> {
        Self::conll2dict_with_options(input, &ConllReadOptions::default())
    }

    /// Parses a CoNLL-U string directly into a [`DocumentDict`] using custom [`ConllReadOptions`].
    pub fn conll2dict_with_options(
        input: &str,
        options: &ConllReadOptions,
    ) -> Result<DocumentDict> {
        let doc = Self::conll2doc_with_options(input, options)?;
        Ok(doc.to_dict())
    }

    /// Converts a [`DocumentDict`] into nested 10-column CoNLL-U rows.
    pub fn dict2conll(doc_dict: &DocumentDict) -> Result<Vec<Vec<Vec<String>>>> {
        Self::dict2conll_with_options(doc_dict, &ConllWriteOptions::default())
    }

    /// Converts a [`DocumentDict`] into nested 10-column CoNLL-U rows using custom options.
    pub fn dict2conll_with_options(
        doc_dict: &DocumentDict,
        options: &ConllWriteOptions,
    ) -> Result<Vec<Vec<Vec<String>>>> {
        let doc = Document::from_dict(doc_dict.clone())?;
        Ok(Self::doc2conll_with_options(&doc, options))
    }

    /// Converts a [`DocumentDict`] into deterministic LF-delimited CoNLL-U text.
    ///
    /// Empty documents yield `""`. Non-empty documents separate sentences with
    /// `"\n\n"` and end with a trailing blank line (`"\n\n"`).
    pub fn dict2conll_text(doc_dict: &DocumentDict) -> Result<String> {
        Self::dict2conll_text_with_options(doc_dict, &ConllWriteOptions::default())
    }

    /// Converts a [`DocumentDict`] into deterministic LF-delimited CoNLL-U text using custom options.
    pub fn dict2conll_text_with_options(
        doc_dict: &DocumentDict,
        options: &ConllWriteOptions,
    ) -> Result<String> {
        let doc = Document::from_dict(doc_dict.clone())?;
        Ok(Self::doc2conll_text_with_options(&doc, options))
    }
}

struct ParsedRow {
    line_no: usize,
    id: TokenId,
    form: String,
    lemma: Option<String>,
    upos: Option<String>,
    xpos: Option<String>,
    feats: Option<String>,
    head: Option<u32>,
    deprel: Option<String>,
    deps: Option<String>,
    misc: Option<String>,
}

fn parse_conll_sentences(input: &str, options: &ConllReadOptions) -> Result<Vec<Sentence>> {
    let mut sentences = Vec::new();
    let mut current_rows: Vec<ParsedRow> = Vec::new();
    let mut current_comments: Vec<String> = Vec::new();

    for (zero_idx, raw_line) in input.split('\n').enumerate() {
        let line_no = zero_idx + 1;
        // Strip CRLF carriage return and trailing ASCII whitespace while preserving NBSP.
        let trimmed_end = raw_line
            .strip_suffix('\r')
            .unwrap_or(raw_line)
            .trim_end_matches([' ', '\t']);
        let trimmed = trimmed_end.trim_start_matches([' ', '\t']);

        if trimmed.is_empty() {
            if !current_rows.is_empty() {
                let sentence = build_sentence_from_rows(
                    std::mem::take(&mut current_rows),
                    std::mem::take(&mut current_comments),
                    options,
                    line_no,
                )?;
                sentences.push(sentence);
            }
            continue;
        }

        if trimmed.starts_with('#') {
            current_comments.push(trimmed.to_string());
            continue;
        }

        let columns: Vec<&str> = trimmed.split('\t').collect();
        if columns.len() != CONLL_FIELD_COUNT {
            return Err(StanzaError::conll(
                Some(line_no),
                None,
                format!(
                    "expected {CONLL_FIELD_COUNT} tab-separated columns, found {}",
                    columns.len()
                ),
            ));
        }

        let id = columns[0].parse::<TokenId>().map_err(|err| {
            StanzaError::conll(
                Some(line_no),
                Some(1),
                format!("invalid ID '{}': {err}", columns[0]),
            )
        })?;

        if options.ignore_gapping && id.is_empty_node() {
            continue;
        }

        let form = columns[1];
        if form.is_empty() {
            return Err(StanzaError::conll(
                Some(line_no),
                Some(2),
                "FORM column must not be empty",
            ));
        }

        let lemma = if form == "_" {
            Some(columns[2].to_string())
        } else {
            parse_optional_field(columns[2])
        };

        let upos = parse_optional_field(columns[3]);
        let xpos = parse_optional_field(columns[4]);
        let feats = if columns[5].is_empty() {
            None
        } else {
            parse_optional_field(columns[5])
        };

        let head = if columns[6] == "_" {
            None
        } else {
            if id.is_mwt() {
                return Err(StanzaError::conll(
                    Some(line_no),
                    Some(7),
                    format!(
                        "MWT range row '{id}' must have '_' in HEAD column, found '{}'",
                        columns[6]
                    ),
                ));
            }
            let parsed_head = columns[6].parse::<u32>().map_err(|_| {
                StanzaError::conll(
                    Some(line_no),
                    Some(7),
                    format!(
                        "invalid HEAD value '{}': expected non-negative integer or '_'",
                        columns[6]
                    ),
                )
            })?;
            Some(parsed_head)
        };

        let deprel = parse_optional_field(columns[7]);
        let deps = parse_optional_field(columns[8]);
        let misc = parse_optional_field(columns[9]);

        current_rows.push(ParsedRow {
            line_no,
            id,
            form: form.to_string(),
            lemma,
            upos,
            xpos,
            feats,
            head,
            deprel,
            deps,
            misc,
        });
    }

    if !current_rows.is_empty() {
        let eof_line = input.split('\n').count();
        let sentence = build_sentence_from_rows(current_rows, current_comments, options, eof_line)?;
        sentences.push(sentence);
    }

    Ok(sentences)
}

fn build_sentence_from_rows(
    rows: Vec<ParsedRow>,
    comments: Vec<String>,
    options: &ConllReadOptions,
    sentence_end_line: usize,
) -> Result<Sentence> {
    struct PendingMwt {
        start: u32,
        end: u32,
        next_expected: u32,
        header: ParsedRow,
        words: Vec<Word>,
    }

    let mut tokens = Vec::new();
    let mut empty_words = Vec::new();
    let mut pending_mwt: Option<PendingMwt> = None;

    for row in rows {
        match row.id {
            TokenId::Empty { major, minor } => {
                let word = row_to_word(WordId::empty(major, minor)?, &row, options);
                empty_words.push(word);
            }
            TokenId::Range { start, end } => {
                if let Some(open) = pending_mwt {
                    return Err(StanzaError::conll(
                        Some(row.line_no),
                        Some(1),
                        format!(
                            "nested MWT range '{start}-{end}' while MWT '{}-{}' is still open",
                            open.start, open.end
                        ),
                    ));
                }
                pending_mwt = Some(PendingMwt {
                    start,
                    end,
                    next_expected: start,
                    header: row,
                    words: Vec::with_capacity((end - start + 1) as usize),
                });
            }
            TokenId::Single(word_num) => {
                let word = row_to_word(WordId::single(word_num)?, &row, options);
                if let Some(mut mwt) = pending_mwt.take() {
                    if word_num != mwt.next_expected {
                        return Err(StanzaError::conll(
                            Some(row.line_no),
                            Some(1),
                            format!(
                                "MWT range '{}-{}' expected word ID {}, found {word_num}",
                                mwt.start, mwt.end, mwt.next_expected
                            ),
                        ));
                    }
                    mwt.words.push(word);
                    if word_num == mwt.end {
                        let token = build_mwt_from_row(
                            mwt.start,
                            mwt.end,
                            &mwt.header,
                            mwt.words,
                            options,
                        )?;
                        tokens.push(token);
                    } else {
                        mwt.next_expected += 1;
                        pending_mwt = Some(mwt);
                    }
                } else {
                    let token = build_single_token_from_row(word, &row, options)?;
                    tokens.push(token);
                }
            }
        }
    }

    if let Some(open) = pending_mwt {
        return Err(StanzaError::conll(
            Some(sentence_end_line),
            Some(1),
            format!(
                "incomplete MWT range '{}-{}': expected word ID {} before end of sentence",
                open.start, open.end, open.next_expected
            ),
        ));
    }

    let mut sentence = Sentence::with_empty_words(tokens, empty_words)?;
    let text_from_comment = comments.iter().find_map(|line| {
        let (k, v) = split_comment(line)?;
        if k == "text" {
            Some(v.to_string())
        } else {
            None
        }
    });
    sentence.set_comments(comments)?;
    if let Some(text) = text_from_comment {
        sentence.set_text(Some(text));
    }
    Ok(sentence)
}

fn row_to_word(id: WordId, row: &ParsedRow, options: &ConllReadOptions) -> Word {
    let mut word = Word::new(id, &row.form);
    word.set_lemma(row.lemma.clone());
    word.set_upos(row.upos.clone());
    word.set_xpos(row.xpos.clone());
    word.set_feats(row.feats.clone());
    word.set_head(row.head);
    word.set_deprel(row.deprel.clone());
    word.set_deps(row.deps.clone());
    word.set_misc(row.misc.clone());
    if options.keep_line_numbers {
        word.set_line_number(Some(row.line_no - 1));
    }
    extract_word_misc_metadata(&mut word);
    word
}

fn build_single_token_from_row(
    word: Word,
    row: &ParsedRow,
    options: &ConllReadOptions,
) -> Result<Token> {
    let mut token = Token::from_word(word)?;
    token.set_misc(row.misc.clone());
    if options.keep_line_numbers {
        token.set_line_number(Some(row.line_no - 1));
    }
    extract_token_misc_metadata(&mut token);
    apply_whitespace_from_misc(&mut token);
    Ok(token)
}

fn build_mwt_from_row(
    start: u32,
    end: u32,
    header: &ParsedRow,
    words: Vec<Word>,
    options: &ConllReadOptions,
) -> Result<Token> {
    let mut token = Token::new(TokenId::range(start, end)?, &header.form, words)?;
    token.set_misc(header.misc.clone());
    if options.keep_line_numbers {
        token.set_line_number(Some(header.line_no - 1));
    }
    extract_token_misc_metadata(&mut token);
    apply_whitespace_from_misc(&mut token);
    Ok(token)
}

fn extract_word_misc_metadata(word: &mut Word) {
    let misc_owned = word.misc().map(ToOwned::to_owned);
    let Some(raw) = misc_owned.as_deref() else {
        return;
    };
    if let Some(sc) = misc_get(Some(raw), "start_char").and_then(|v| v.parse::<usize>().ok()) {
        word.set_start_char(Some(sc));
    }
    if let Some(ec) = misc_get(Some(raw), "end_char").and_then(|v| v.parse::<usize>().ok()) {
        word.set_end_char(Some(ec));
    }
    if let Some(ln) = misc_get(Some(raw), "line_number").and_then(|v| v.parse::<usize>().ok()) {
        word.set_line_number(Some(ln));
    }
}

fn extract_token_misc_metadata(token: &mut Token) {
    let misc_owned = token.misc().map(ToOwned::to_owned);
    let Some(raw) = misc_owned.as_deref() else {
        return;
    };
    if let Some(sc) = misc_get(Some(raw), "start_char").and_then(|v| v.parse::<usize>().ok()) {
        token.set_start_char(Some(sc));
    }
    if let Some(ec) = misc_get(Some(raw), "end_char").and_then(|v| v.parse::<usize>().ok()) {
        token.set_end_char(Some(ec));
    }
    if let Some(ner) = misc_get(Some(raw), "ner") {
        token.set_ner(Some(ner.to_string()));
    }
    if let Some(ln) = misc_get(Some(raw), "line_number").and_then(|v| v.parse::<usize>().ok()) {
        token.set_line_number(Some(ln));
    }
}

fn sentence_to_conll_rows(sentence: &Sentence, options: &ConllWriteOptions) -> Vec<Vec<String>> {
    sentence
        .to_dict()
        .into_iter()
        .map(|entry| token_dict_to_conll_row(&entry, options))
        .collect()
}

fn token_dict_to_conll_row(entry: &TokenDict, options: &ConllWriteOptions) -> Vec<String> {
    let id_col = entry.id.to_string();
    let form_col = entry.text.clone();
    let lemma_col = match &entry.lemma {
        Some(lemma) => lemma.clone(),
        None => "_".to_string(),
    };
    let upos_col = entry.upos.clone().unwrap_or_else(|| "_".to_string());
    let xpos_col = entry.xpos.clone().unwrap_or_else(|| "_".to_string());
    let feats_col = match &entry.feats {
        Some(feats) if options.sort_feats => {
            let mut pieces: Vec<&str> = feats.split('|').collect();
            pieces.sort_by_key(|p| p.to_lowercase());
            pieces.join("|")
        }
        Some(feats) => feats.clone(),
        None => "_".to_string(),
    };
    let head_col = match entry.head {
        Some(head) => head.to_string(),
        None => match entry.id {
            TokenId::Single(word_id) if options.insert_dummy_head => (word_id - 1).to_string(),
            _ => "_".to_string(),
        },
    };
    let deprel_col = entry.deprel.clone().unwrap_or_else(|| "_".to_string());
    let deps_col = entry.deps.clone().unwrap_or_else(|| "_".to_string());
    let misc_col = build_misc_column(entry, options);

    vec![
        id_col, form_col, lemma_col, upos_col, xpos_col, feats_col, head_col, deprel_col, deps_col,
        misc_col,
    ]
}

fn build_misc_column(entry: &TokenDict, options: &ConllWriteOptions) -> String {
    let mut parts: Vec<String> = match entry.misc.as_deref() {
        Some(raw) if !raw.is_empty() && raw != "_" => raw
            .split('|')
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        _ => Vec::new(),
    };

    if options.include_offsets {
        if let Some(sc) = entry.start_char
            && !has_misc_key(&parts, "start_char")
        {
            parts.push(format!("start_char={sc}"));
        }
        if let Some(ec) = entry.end_char
            && !has_misc_key(&parts, "end_char")
        {
            parts.push(format!("end_char={ec}"));
        }
    }

    if let Some(ner) = &entry.ner
        && !has_misc_key(&parts, "ner")
    {
        parts.push(format!("ner={ner}"));
    }

    if !entry.coref_chains.is_empty() && !has_misc_key(&parts, "coref_chains") {
        let formatted_chains: Vec<String> = entry
            .coref_chains
            .iter()
            .map(|att| {
                let pos = match (att.is_start(), att.is_end()) {
                    (true, true) => "unit-",
                    (true, false) => "start-",
                    (false, true) => "end-",
                    (false, false) => "middle-",
                };
                let repr = if att.is_representative() { "repr-" } else { "" };
                format!("{pos}{repr}id{}", att.chain_index())
            })
            .collect();
        parts.push(format!("coref_chains={}", formatted_chains.join(",")));
    }

    if let Some(morphemes) = &entry.morphemes
        && !morphemes.is_empty()
        && !has_misc_key(&parts, "Morphemes")
    {
        parts.push(format!("Morphemes={}", morphemes.join(",")));
    }

    if parts.is_empty() {
        "_".to_string()
    } else {
        parts.join("|")
    }
}

fn has_misc_key(parts: &[String], key: &str) -> bool {
    parts
        .iter()
        .any(|item| item.split_once('=').is_some_and(|(k, _)| k == key))
}

fn parse_optional_field(field: &str) -> Option<String> {
    if field == "_" {
        None
    } else {
        Some(field.to_string())
    }
}

fn reconstruct_document_text(doc: &mut Document) {
    let mut doc_pieces = Vec::new();
    let mut char_offset = 0usize;
    let mut previous_after: Option<String> = None;

    for sentence in doc.sentences_mut() {
        if sentence.tokens().is_empty() {
            continue;
        }

        let first_before = sentence.tokens()[0].spaces_before().to_string();
        let last_after = sentence
            .tokens()
            .last()
            .map(|t| t.spaces_after().to_string())
            .unwrap_or_else(|| " ".to_string());

        let separator = match previous_after.as_deref() {
            None => first_before,
            Some(prev) if prev != " " => prev.to_string(),
            Some(_) => {
                if first_before.is_empty() {
                    " ".to_string()
                } else {
                    first_before
                }
            }
        };

        if !separator.is_empty() {
            char_offset += separator.chars().count();
            doc_pieces.push(separator);
        }

        let existing_comment_text = sentence.get_comment("text").map(ToOwned::to_owned);
        let aligned_spans = existing_comment_text
            .as_deref()
            .and_then(|txt| align_tokens_to_text(sentence.tokens(), txt));

        let (sent_text, spans) =
            if let (Some(txt), Some(spans)) = (existing_comment_text, aligned_spans) {
                (txt, spans)
            } else {
                let mut local_text = String::new();
                let mut local_spans = Vec::with_capacity(sentence.tokens().len());
                let mut local_char_pos = 0usize;
                let num_tokens = sentence.tokens().len();
                for (idx, token) in sentence.tokens().iter().enumerate() {
                    let form_len = token.text().chars().count();
                    local_spans.push((local_char_pos, local_char_pos + form_len));
                    local_text.push_str(token.text());
                    local_char_pos += form_len;
                    if idx + 1 < num_tokens {
                        local_text.push_str(token.spaces_after());
                        local_char_pos += token.spaces_after().chars().count();
                    }
                }
                (local_text, local_spans)
            };

        for (token, (rel_start, rel_end)) in sentence.tokens_mut().iter_mut().zip(spans) {
            let abs_start = char_offset + rel_start;
            let abs_end = char_offset + rel_end;
            token.set_start_char(Some(abs_start));
            token.set_end_char(Some(abs_end));
            if !token.is_mwt()
                && let Some(word) = token.words_mut().first_mut()
            {
                word.set_start_char(Some(abs_start));
                word.set_end_char(Some(abs_end));
            }
        }

        if sentence.text().is_none() {
            sentence.set_text(Some(sent_text.clone()));
        }
        char_offset += sent_text.chars().count();
        doc_pieces.push(sent_text);
        previous_after = Some(last_after);
    }

    if let Some(after) = previous_after
        && !after.is_empty()
        && after != " "
    {
        doc_pieces.push(after);
    }

    doc.set_text(Some(doc_pieces.concat()));
}

fn align_tokens_to_text(tokens: &[Token], text: &str) -> Option<Vec<(usize, usize)>> {
    let mut byte_pos = 0usize;
    let mut char_pos = 0usize;
    let mut spans = Vec::with_capacity(tokens.len());

    for token in tokens {
        let form = token.text();
        let rel_byte = text[byte_pos..].find(form)?;
        let gap = &text[byte_pos..byte_pos + rel_byte];
        if !gap.trim().is_empty() {
            return None;
        }
        let start_char = char_pos + gap.chars().count();
        let form_chars = form.chars().count();
        let end_char = start_char + form_chars;
        spans.push((start_char, end_char));
        byte_pos += rel_byte + form.len();
        char_pos = end_char;
    }

    if !text[byte_pos..].trim().is_empty() {
        return None;
    }

    Some(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_CONLLU: &str = "\
# newdoc id = doc-1
# newpar
# sent_id = fr-1
# text = Il vient du parc.
1\tIl\til\tPRON\t_\tGender=Masc|Number=Sing\t2\tnsubj\t_\t_
2\tvient\tvenir\tVERB\t_\tMood=Ind|Number=Sing|Person=3\t0\troot\t_\t_
3-4\tdu\t_\t_\t_\t_\t_\t_\t_\tLang=fr
3\tde\tde\tADP\t_\t_\t5\tcase\t_\t_
3.1\telided\telide\tVERB\t_\t_\t_\t_\t2:conj\t_
4\tle\tle\tDET\t_\tDefinite=Def\t5\tdet\t_\t_
5\tparc\tparc\tNOUN\t_\tGender=Masc|Number=Sing\t2\tobl\t_\tSpaceAfter=No
6\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_

# sent_id = en-2
# text = _ ok
0.1\t_\t_\t_\t_\t_\t_\t_\t_\t_
1\t_\t_\tSYM\t_\t_\t2\tdep\t_\t_
2\tok\tok\tINTJ\t_\t_\t0\troot\t_\t_

";

    #[test]
    fn lossless_roundtrip_preserves_comments_mwt_empty_nodes_and_literal_underscore() {
        let doc = CoNLL::conll2doc(SAMPLE_CONLLU).unwrap();
        assert_eq!(doc.sentences().len(), 2);

        let s0 = &doc.sentences()[0];
        assert_eq!(s0.sent_id(), Some("fr-1"));
        assert_eq!(s0.text(), Some("Il vient du parc."));
        assert_eq!(s0.comments().len(), 4);
        assert_eq!(s0.tokens().len(), 5);
        assert!(s0.tokens()[2].is_mwt());
        assert_eq!(s0.empty_words().len(), 1);
        assert_eq!(s0.empty_words()[0].id(), WordId::empty(3, 1).unwrap());

        let s1 = &doc.sentences()[1];
        assert_eq!(s1.empty_words().len(), 1);
        assert_eq!(s1.empty_words()[0].id(), WordId::empty(0, 1).unwrap());
        let underscore_word = s1.word_by_id(WordId::single(1).unwrap()).unwrap();
        assert_eq!(underscore_word.text(), "_");
        assert_eq!(underscore_word.lemma(), Some("_"));

        let roundtripped = CoNLL::doc2conll_text(&doc);
        assert_eq!(roundtripped, SAMPLE_CONLLU);

        // CRLF input normalizes deterministically to LF output.
        let crlf_input = SAMPLE_CONLLU.replace('\n', "\r\n");
        let doc_from_crlf = CoNLL::conll2doc(&crlf_input).unwrap();
        assert_eq!(CoNLL::doc2conll_text(&doc_from_crlf), SAMPLE_CONLLU);
    }

    #[test]
    fn read_and_write_options_control_gapping_text_reconstruction_and_dummy_head() {
        let read_opts = ConllReadOptions::new()
            .with_ignore_gapping(true)
            .with_keep_line_numbers(true)
            .with_reconstruct_text(true);
        let doc = CoNLL::conll2doc_with_options(SAMPLE_CONLLU, &read_opts).unwrap();
        assert!(doc.sentences()[0].empty_words().is_empty());
        assert!(doc.sentences()[1].empty_words().is_empty());
        assert_eq!(doc.text(), Some("Il vient du parc. _ ok"));
        assert_eq!(doc.sentences()[0].tokens()[0].start_char(), Some(0));
        assert_eq!(doc.sentences()[0].tokens()[0].end_char(), Some(2));
        assert_eq!(doc.sentences()[0].tokens()[0].line_number(), Some(4));

        // Write options: dummy head, sorted feats, synthesized comments, offsets.
        let bare_input = "1\tHello\thello\tINTJ\t_\tZ=1|a=2\t_\t_\t_\t_\n\n";
        let bare_doc = CoNLL::conll2doc(bare_input).unwrap();
        // Lossless default keeps HEAD=_ and no auto-synthesized comments.
        assert_eq!(CoNLL::doc2conll_text(&bare_doc), bare_input);

        let write_opts = ConllWriteOptions::new()
            .with_synthesize_comments(true)
            .with_insert_dummy_head(true)
            .with_sort_feats(true);
        let transformed = CoNLL::doc2conll_text_with_options(&bare_doc, &write_opts);
        assert!(transformed.contains("# sent_id = 0\n"));
        assert!(transformed.contains("\ta=2|Z=1\t0\t_\t_\t_\n"));
    }

    #[test]
    fn conll_dict_and_empty_doc_roundtrips() {
        assert_eq!(CoNLL::doc2conll_text(&Document::default()), "");
        assert_eq!(CoNLL::dict2conll_text(&Vec::new()).unwrap(), "");

        let dict = CoNLL::conll2dict(SAMPLE_CONLLU).unwrap();
        let rows = CoNLL::dict2conll(&dict).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][2][0], "3-4");
        assert_eq!(rows[0][4][0], "3.1");

        let dict_text = CoNLL::dict2conll_text(&dict).unwrap();
        assert!(dict_text.ends_with("\n\n"));
        assert!(dict_text.contains("3-4\tdu\t_\t_\t_\t_\t_\t_\t_\tLang=fr"));
    }

    #[test]
    fn strict_conll_parsing_reports_1_indexed_line_and_column_with_e102() {
        // Wrong column count on line 2.
        let bad_cols = "# sent_id = 1\n1\tonly\tthree\n";
        let err = CoNLL::conll2doc(bad_cols).unwrap_err();
        assert_eq!(err.code(), "E102");
        assert!(matches!(
            err,
            StanzaError::Conll {
                line: Some(2),
                column: None,
                ..
            }
        ));

        // Invalid ID on line 1, column 1.
        let bad_id = "0\tBad\t_\t_\t_\t_\t_\t_\t_\t_\n";
        let err = CoNLL::conll2doc(bad_id).unwrap_err();
        assert_eq!(err.code(), "E102");
        assert!(matches!(
            err,
            StanzaError::Conll {
                line: Some(1),
                column: Some(1),
                ..
            }
        ));

        // Invalid HEAD on line 1, column 7.
        let bad_head = "1\tWord\t_\t_\t_\t_\tnot_int\t_\t_\t_\n";
        let err = CoNLL::conll2doc(bad_head).unwrap_err();
        assert_eq!(err.code(), "E102");
        assert!(matches!(
            err,
            StanzaError::Conll {
                line: Some(1),
                column: Some(7),
                ..
            }
        ));

        // Incomplete MWT range at end of sentence.
        let bad_mwt = "1-2\tdu\t_\t_\t_\t_\t_\t_\t_\t_\n1\tde\t_\t_\t_\t_\t_\t_\t_\t_\n";
        let err = CoNLL::conll2doc(bad_mwt).unwrap_err();
        assert_eq!(err.code(), "E102");
        assert!(matches!(
            err,
            StanzaError::Conll {
                line: Some(_),
                column: Some(1),
                ..
            }
        ));
    }

    #[test]
    fn conll_constituency_comment_roundtrip_and_e103_rejection() {
        let input = "\
# sent_id = c1
# constituency = (ROOT (S (NP (NNP Alice)) (VP (VBZ runs))))
1\tAlice\tAlice\tPROPN\tNNP\t_\t2\tnsubj\t_\t_
2\truns\trun\tVERB\tVBZ\t_\t0\troot\t_\t_

";
        let mut doc = CoNLL::conll2doc(input).unwrap();
        let tree = doc.sentences()[0].constituency().unwrap();
        assert_eq!(tree.label(), "ROOT");
        assert_eq!(tree.leaf_labels(), vec!["Alice", "runs"]);
        assert_eq!(CoNLL::doc2conll_text(&doc), input);

        // Mutating Sentence::constituency updates CoNLL-U output.
        let updated =
            crate::tree::Tree::from_ptb_str("(ROOT (S (NP (NNP Bob)) (VP (VBZ runs))))").unwrap();
        doc.sentences_mut()[0].set_constituency(Some(updated));
        let rendered = CoNLL::doc2conll_text(&doc);
        assert!(rendered.contains("# constituency = (ROOT (S (NP (NNP Bob)) (VP (VBZ runs))))"));

        // Malformed # constituency in CoNLL-U returns E103.
        let broken = "\
# constituency = (ROOT (S (NP (NNP Alice))
1\tAlice\tAlice\tPROPN\tNNP\t_\t0\troot\t_\t_

";
        let err = CoNLL::conll2doc(broken).unwrap_err();
        assert_eq!(err.code(), "E103");
        assert!(matches!(err, StanzaError::Tree { .. }));
    }
}
