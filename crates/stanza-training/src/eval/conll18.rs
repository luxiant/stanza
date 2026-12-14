//! Pure-Rust CoNLL-18 Universal Dependencies official evaluator (`conll18_ud_eval.py` parity).
//!
//! Mirrors Stanford Stanza's `conll18_ud_eval.py` (UD 2.14 / IWPT 2020 baseline, commit `b20cd3a0^`):
//! - Strips Unicode `Zs` whitespace from `FORM` and validates character-sequence identity (`E512`).
//! - Aligns regular tokens by character span and MWT spans via case-insensitive `FORM` LCS.
//! - Computes the 13 standard metrics (`Tokens`, `Sentences`, `Words`, `UPOS`, `XPOS`, `UFeats`,
//!   `AllTags`, `Lemmas`, `UAS`, `LAS`, `CLAS`, `MLAS`, `BLEX`) plus optional `ELAS`/`EULAS`.

// DD:DQ-199 — Reports text mismatches, cycles, invalid heads, and bad CoNLL-U via E512.
// DD:DQ-200 — Uses pure std + BTreeMap without external concrete types; all public types Send + Sync.
// DD:DQ-206 — Implements CoNLL-18 UD evaluation parity with CONTENT_DEPRELS, FUNCTIONAL_DEPRELS, and LCS alignment.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use stanza_resf_doc::conll::{CoNLL, ConllWriteOptions};
use stanza_resf_doc::doc::Document;
use stanza_resf_infra::{Result, StanzaError};

use super::ScoreMetrics;

/// Official CoNLL-18 / UD 2.14 content dependency relations (29 labels).
pub const CONTENT_DEPRELS: [&str; 29] = [
    "nsubj",
    "obj",
    "iobj",
    "csubj",
    "ccomp",
    "xcomp",
    "obl",
    "vocative",
    "expl",
    "dislocated",
    "advcl",
    "advmod",
    "discourse",
    "nmod",
    "appos",
    "nummod",
    "acl",
    "amod",
    "conj",
    "fixed",
    "flat",
    "compound",
    "list",
    "parataxis",
    "orphan",
    "goeswith",
    "reparandum",
    "root",
    "dep",
];

/// Official CoNLL-18 / UD 2.14 functional dependency relations (7 labels).
pub const FUNCTIONAL_DEPRELS: [&str; 7] = ["aux", "cop", "mark", "det", "clf", "case", "cc"];

/// Official CoNLL-18 / UD 2.14 universal morphological features (21 feature keys).
pub const UNIVERSAL_FEATURES: [&str; 21] = [
    "PronType", "NumType", "Poss", "Reflex", "Foreign", "Abbr", "Gender", "Animacy", "Number",
    "Case", "Definite", "Degree", "VerbForm", "Mood", "Tense", "Aspect", "Voice", "Evident",
    "Polarity", "Person", "Polite",
];

/// Ordered names of the 13 core CoNLL-18 metrics.
pub const CONLL18_CORE_METRICS: [&str; 13] = [
    "Tokens",
    "Sentences",
    "Words",
    "UPOS",
    "XPOS",
    "UFeats",
    "AllTags",
    "Lemmas",
    "UAS",
    "LAS",
    "CLAS",
    "MLAS",
    "BLEX",
];

const CASE_DEPRELS: [&str; 4] = ["obl", "nmod", "conj", "advcl"];
const UNIVERSAL_DEPREL_EXTENSIONS: [&str; 3] = ["pass", "relcl", "xsubj"];

/// IWPT 2020 / UD 2.14 enhancement normalization filters applied during `ELAS`/`EULAS` scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conll18EnhancementFilters {
    /// Enhancement 1: collapse gapping path edges (`rel1>rel2`) back to basic `(head, deprel)`.
    pub no_gapping: bool,
    /// Enhancement 2: drop non-`conj` shared parent edges on conjunct nodes.
    pub no_shared_parents_in_coordination: bool,
    /// Enhancement 3: drop duplicate shared dependent edges in coordination.
    pub no_shared_dependents_in_coordination: bool,
    /// Enhancement 4: ignore control-verb `xcomp` external `nsubj` edges.
    pub no_control: bool,
    /// Enhancement 5: ignore relative-clause `ref` and external-argument cycle edges.
    pub no_external_arguments_of_relative_clauses: bool,
    /// Enhancement 6: strip lexicalized case/mark/cc subtypes from `obl`/`nmod`/`conj`/`advcl`.
    pub no_case_info: bool,
}

impl Conll18EnhancementFilters {
    /// Creates default filters with all enhancement types evaluated (equivalent to `--enhancements 0`).
    pub const fn new() -> Self {
        Self {
            no_gapping: false,
            no_shared_parents_in_coordination: false,
            no_shared_dependents_in_coordination: false,
            no_control: false,
            no_external_arguments_of_relative_clauses: false,
            no_case_info: false,
        }
    }
}

/// Options controlling CoNLL-18 UD evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conll18EvalOptions {
    /// When `true`, also computes and includes `ELAS` and `EULAS` enhanced dependency metrics.
    pub include_enhanced: bool,
    /// Enhancement normalization filters applied when `include_enhanced == true`.
    pub enhancements: Conll18EnhancementFilters,
    /// When `true`, rejects any uncollapsed empty node (`i.k`) with `StanzaError::Evaluation(E512)`.
    pub no_empty_nodes: bool,
    /// When `true`, permits sentences containing more than one `HEAD == 0` root node.
    pub multiple_roots_okay: bool,
}

impl Conll18EvalOptions {
    /// Creates default [`Conll18EvalOptions`] (13 core metrics, empty nodes skipped, single root).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Self::include_enhanced`].
    pub const fn with_include_enhanced(mut self, include_enhanced: bool) -> Self {
        self.include_enhanced = include_enhanced;
        self
    }

    /// Sets [`Self::enhancements`].
    pub const fn with_enhancements(mut self, enhancements: Conll18EnhancementFilters) -> Self {
        self.enhancements = enhancements;
        self
    }

    /// Sets [`Self::no_empty_nodes`].
    pub const fn with_no_empty_nodes(mut self, no_empty_nodes: bool) -> Self {
        self.no_empty_nodes = no_empty_nodes;
        self
    }

    /// Sets [`Self::multiple_roots_okay`].
    pub const fn with_multiple_roots_okay(mut self, multiple_roots_okay: bool) -> Self {
        self.multiple_roots_okay = multiple_roots_okay;
        self
    }
}

/// Structured CoNLL-18 UD evaluation report containing all scored metrics in deterministic order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conll18EvalReport {
    /// Metric scores keyed by official CoNLL-18 metric name.
    pub metrics: BTreeMap<String, ScoreMetrics>,
    /// Whether enhanced metrics (`ELAS`, `EULAS`) were included.
    pub include_enhanced: bool,
}

impl Conll18EvalReport {
    /// Looks up a metric by official CoNLL-18 name (e.g., `"LAS"`, `"MLAS"`, `"BLEX"`).
    pub fn get(&self, name: &str) -> Option<&ScoreMetrics> {
        self.metrics.get(name)
    }

    /// Returns the `"UAS"` score if present.
    pub fn uas(&self) -> Option<&ScoreMetrics> {
        self.get("UAS")
    }

    /// Returns the `"LAS"` score if present.
    pub fn las(&self) -> Option<&ScoreMetrics> {
        self.get("LAS")
    }

    /// Returns the `"MLAS"` score if present.
    pub fn mlas(&self) -> Option<&ScoreMetrics> {
        self.get("MLAS")
    }

    /// Returns the `"BLEX"` score if present.
    pub fn blex(&self) -> Option<&ScoreMetrics> {
        self.get("BLEX")
    }

    /// Renders a pure deterministic CoNLL-18 table matching `conll18_ud_eval.py::build_evaluation_table`.
    pub fn format_table(&self, verbose: bool, counts: bool) -> String {
        let mut lines = Vec::new();
        if !verbose && !counts {
            if let Some(m) = self.get("LAS") {
                lines.push(format!("LAS F1 Score: {:.2}", 100.0 * m.f1));
            }
            if let Some(m) = self.get("MLAS") {
                lines.push(format!("MLAS Score: {:.2}", 100.0 * m.f1));
            }
            if let Some(m) = self.get("BLEX") {
                lines.push(format!("BLEX Score: {:.2}", 100.0 * m.f1));
            }
            if self.include_enhanced {
                if let Some(m) = self.get("ELAS") {
                    lines.push(format!("ELAS F1 Score: {:.2}", 100.0 * m.f1));
                }
                if let Some(m) = self.get("EULAS") {
                    lines.push(format!("EULAS F1 Score: {:.2}", 100.0 * m.f1));
                }
            }
            return lines.join("\n");
        }

        if counts {
            lines.push("Metric     | Correct   |      Gold | Predicted | Aligned".to_string());
        } else {
            lines.push("Metric     | Precision |    Recall |  F1 Score | AligndAcc".to_string());
        }
        lines.push("-----------+-----------+-----------+-----------+-----------".to_string());

        let mut order: Vec<&str> = CONLL18_CORE_METRICS.to_vec();
        if self.include_enhanced {
            order.push("ELAS");
            order.push("EULAS");
        }
        for name in order {
            let Some(m) = self.metrics.get(name) else {
                continue;
            };
            if counts {
                let aligned_str = match m.aligned_total {
                    Some(v) => format!("{v:10}"),
                    None if name == "Words" => format!("{:10}", m.correct),
                    None => format!("{:10}", ""),
                };
                lines.push(format!(
                    "{name:11}|{:10} |{:10} |{:10} |{aligned_str}",
                    m.correct, m.gold_total, m.system_total
                ));
            } else {
                let aligned_str = match m.aligned_accuracy {
                    Some(acc) => format!("{:10.2}", 100.0 * acc),
                    None => String::new(),
                };
                lines.push(format!(
                    "{name:11}|{:10.2} |{:10.2} |{:10.2} |{aligned_str}",
                    100.0 * m.precision,
                    100.0 * m.recall,
                    100.0 * m.f1
                ));
            }
        }
        lines.join("\n")
    }
}

/// Evaluates two layer-2 [`Document`]s using default [`Conll18EvalOptions`].
pub fn evaluate_documents(gold: &Document, system: &Document) -> Result<Conll18EvalReport> {
    evaluate_documents_with_options(gold, system, &Conll18EvalOptions::default())
}

/// Evaluates two layer-2 [`Document`]s using explicit [`Conll18EvalOptions`].
pub fn evaluate_documents_with_options(
    gold: &Document,
    system: &Document,
    options: &Conll18EvalOptions,
) -> Result<Conll18EvalReport> {
    let write_opts = ConllWriteOptions::default();
    let gold_conllu = CoNLL::doc2conll_text_with_options(gold, &write_opts);
    let system_conllu = CoNLL::doc2conll_text_with_options(system, &write_opts);
    evaluate_conllu_str_with_options(&gold_conllu, &system_conllu, options)
}

/// Evaluates gold and system CoNLL-U strings using default [`Conll18EvalOptions`].
pub fn evaluate_conllu_str(gold_conllu: &str, system_conllu: &str) -> Result<Conll18EvalReport> {
    evaluate_conllu_str_with_options(gold_conllu, system_conllu, &Conll18EvalOptions::default())
}

/// Evaluates gold and system CoNLL-U strings using explicit [`Conll18EvalOptions`].
pub fn evaluate_conllu_str_with_options(
    gold_conllu: &str,
    system_conllu: &str,
    options: &Conll18EvalOptions,
) -> Result<Conll18EvalReport> {
    let gold_ud = load_conllu_str(gold_conllu, options)?;
    let system_ud = load_conllu_str(system_conllu, options)?;
    evaluate_representations(&gold_ud, &system_ud, options)
}

/// Evaluates gold and system CoNLL-U files on disk using default [`Conll18EvalOptions`].
pub fn evaluate_conllu_file(
    gold_path: impl AsRef<Path>,
    system_path: impl AsRef<Path>,
) -> Result<Conll18EvalReport> {
    evaluate_conllu_file_with_options(gold_path, system_path, &Conll18EvalOptions::default())
}

/// Evaluates gold and system CoNLL-U files on disk using explicit [`Conll18EvalOptions`].
pub fn evaluate_conllu_file_with_options(
    gold_path: impl AsRef<Path>,
    system_path: impl AsRef<Path>,
    options: &Conll18EvalOptions,
) -> Result<Conll18EvalReport> {
    let gold_p = gold_path.as_ref();
    let sys_p = system_path.as_ref();
    let gold_raw = fs::read_to_string(gold_p).map_err(|err| {
        StanzaError::io("read gold CoNLL-U file", Some(gold_p.to_path_buf()), err)
    })?;
    let sys_raw = fs::read_to_string(sys_p).map_err(|err| {
        StanzaError::io("read system CoNLL-U file", Some(sys_p.to_path_buf()), err)
    })?;
    evaluate_conllu_str_with_options(&gold_raw, &sys_raw, options)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UdSpan {
    start: usize,
    end: usize,
}

#[derive(Debug, Clone)]
struct UdWord {
    span: UdSpan,
    form_lower: String,
    lemma: String,
    upos: String,
    xpos: String,
    universal_feats: String,
    head_raw: usize,
    parent: Option<usize>,
    deprel_main: String,
    is_multiword: bool,
    is_content_deprel: bool,
    is_functional_deprel: bool,
    functional_children: Vec<usize>,
    raw_deps: Vec<(String, Vec<String>)>,
    enhanced_deps: Vec<(Option<usize>, Vec<String>)>,
}

struct UdRepresentation {
    characters: Vec<char>,
    tokens: Vec<UdSpan>,
    words: Vec<UdWord>,
    sentences: Vec<UdSpan>,
}

fn is_unicode_zs(c: char) -> bool {
    matches!(
        c,
        '\u{0020}' | '\u{00A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

fn strip_zs_spaces(s: &str) -> String {
    s.chars().filter(|&c| !is_unicode_zs(c)).collect()
}

fn filter_universal_feats(raw: &str) -> String {
    if raw.is_empty() || raw == "_" {
        return String::new();
    }
    let mut kept: Vec<&str> = raw
        .split('|')
        .filter(|feat| {
            let key = feat.split_once('=').map_or(*feat, |(k, _)| k);
            UNIVERSAL_FEATURES.contains(&key)
        })
        .collect();
    kept.sort_unstable();
    kept.join("|")
}

fn parse_raw_deps(deps: &str) -> Result<Vec<(String, Vec<String>)>> {
    let mut out = Vec::new();
    if deps.is_empty() || deps == "_" {
        return Ok(out);
    }
    for edep in deps.split('|') {
        let Some((hd, path)) = edep.split_once(':') else {
            return Err(StanzaError::evaluation(format!(
                "malformed DEPS entry '{edep}' (expected head:relation)"
            )));
        };
        let steps: Vec<String> = path.split('>').map(ToString::to_string).collect();
        out.push((hd.to_string(), steps));
    }
    Ok(out)
}

fn load_conllu_str(input: &str, options: &Conll18EvalOptions) -> Result<UdRepresentation> {
    let mut ud = UdRepresentation {
        characters: Vec::new(),
        tokens: Vec::new(),
        words: Vec::new(),
        sentences: Vec::new(),
    };

    let mut char_index: usize = 0;
    let mut sentence_start: Option<usize> = None;
    let mut pending_mwt_end: Option<usize> = None;
    let mut pending_mwt_span: Option<UdSpan> = None;
    let mut sentence_word_count: usize = 0;

    let normalized = input.replace("\r\n", "\n");
    let mut lines: Vec<&str> = normalized.split('\n').collect();
    if !lines.last().is_some_and(|l| l.is_empty()) {
        lines.push("");
    }

    for (idx_zero, line) in lines.into_iter().enumerate() {
        let line_no = idx_zero + 1;
        if sentence_start.is_none() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            ud.sentences.push(UdSpan {
                start: char_index,
                end: char_index,
            });
            sentence_start = Some(ud.words.len());
            sentence_word_count = 0;
        }

        if line.is_empty() {
            if pending_mwt_end.is_some() {
                return Err(StanzaError::evaluation(format!(
                    "unterminated multi-word token at sentence ending at line {line_no}"
                )));
            }
            if let Some(s_start) = sentence_start {
                finalize_sentence(&mut ud, s_start, char_index, line_no, options)?;
                sentence_start = None;
            }
            continue;
        }

        if line.starts_with('#') {
            continue;
        }

        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 10 {
            return Err(StanzaError::evaluation(format!(
                "CoNLL-U line {line_no} does not have 10 tab-separated columns"
            )));
        }

        let id_col = cols[0];
        if id_col.contains('.') {
            if options.no_empty_nodes {
                return Err(StanzaError::evaluation(format!(
                    "collapsed CoNLL-U input still contains empty node '{id_col}' at line {line_no}"
                )));
            }
            continue;
        }

        if let Some((start_s, end_s)) = id_col.split_once('-') {
            if pending_mwt_end.is_some() {
                return Err(StanzaError::evaluation(format!(
                    "nested multi-word token '{id_col}' at line {line_no}"
                )));
            }
            let mwt_start: usize = start_s.parse().map_err(|_| {
                StanzaError::evaluation(format!(
                    "invalid multi-word token start ID '{id_col}' at line {line_no}"
                ))
            })?;
            let mwt_end: usize = end_s.parse().map_err(|_| {
                StanzaError::evaluation(format!(
                    "invalid multi-word token end ID '{id_col}' at line {line_no}"
                ))
            })?;
            if mwt_start != sentence_word_count + 1 || mwt_end < mwt_start {
                return Err(StanzaError::evaluation(format!(
                    "invalid multi-word token range '{id_col}' at line {line_no}"
                )));
            }
            let form_clean = strip_zs_spaces(cols[1]);
            if form_clean.is_empty() {
                return Err(StanzaError::evaluation(format!(
                    "empty FORM in multi-word token at line {line_no}"
                )));
            }
            let chars: Vec<char> = form_clean.chars().collect();
            let span = UdSpan {
                start: char_index,
                end: char_index + chars.len(),
            };
            ud.characters.extend(chars);
            ud.tokens.push(span);
            char_index = span.end;
            pending_mwt_end = Some(mwt_end);
            pending_mwt_span = Some(span);
            continue;
        }

        let word_id: usize = id_col.parse().map_err(|_| {
            StanzaError::evaluation(format!("invalid word ID '{id_col}' at line {line_no}"))
        })?;
        sentence_word_count += 1;
        if word_id != sentence_word_count {
            return Err(StanzaError::evaluation(format!(
                "non-sequential word ID '{word_id}' (expected {sentence_word_count}) at line {line_no}"
            )));
        }

        let form_clean = strip_zs_spaces(cols[1]);
        if form_clean.is_empty() {
            return Err(StanzaError::evaluation(format!(
                "empty FORM at line {line_no}"
            )));
        }

        let (span, is_multiword) =
            if let (Some(mwt_end), Some(mwt_span)) = (pending_mwt_end, pending_mwt_span) {
                if word_id == mwt_end {
                    pending_mwt_end = None;
                    pending_mwt_span = None;
                }
                (mwt_span, true)
            } else {
                let chars: Vec<char> = form_clean.chars().collect();
                let s = UdSpan {
                    start: char_index,
                    end: char_index + chars.len(),
                };
                ud.characters.extend(chars);
                ud.tokens.push(s);
                char_index = s.end;
                (s, false)
            };

        let head_raw: usize = if cols[6] == "_" {
            0
        } else {
            cols[6].parse().map_err(|_| {
                StanzaError::evaluation(format!("invalid HEAD '{}' at line {line_no}", cols[6]))
            })?
        };
        let deprel_main = cols[7].split(':').next().unwrap_or(cols[7]).to_string();
        let raw_deps = parse_raw_deps(cols[8])?;

        ud.words.push(UdWord {
            span,
            form_lower: form_clean.to_lowercase(),
            lemma: cols[2].to_string(),
            upos: cols[3].to_string(),
            xpos: cols[4].to_string(),
            universal_feats: filter_universal_feats(cols[5]),
            head_raw,
            parent: None,
            is_content_deprel: CONTENT_DEPRELS.contains(&deprel_main.as_str()),
            is_functional_deprel: FUNCTIONAL_DEPRELS.contains(&deprel_main.as_str()),
            deprel_main,
            is_multiword,
            functional_children: Vec::new(),
            raw_deps,
            enhanced_deps: Vec::new(),
        });
    }

    Ok(ud)
}

fn finalize_sentence(
    ud: &mut UdRepresentation,
    s_start: usize,
    char_index: usize,
    line_no: usize,
    options: &Conll18EvalOptions,
) -> Result<()> {
    let s_len = ud.words.len() - s_start;
    if s_len == 0 {
        return Err(StanzaError::evaluation(format!(
            "sentence ending at line {line_no} contains 0 tokens"
        )));
    }

    // Validate HEAD bounds and acyclicity, and assign parent global indices.
    let mut state = vec![0u8; s_len]; // 0 = unvisited, 1 = visiting, 2 = visited
    for local_i in 0..s_len {
        let head = ud.words[s_start + local_i].head_raw;
        if head > s_len {
            return Err(StanzaError::evaluation(format!(
                "HEAD '{head}' points outside sentence of length {s_len} ending at line {line_no}"
            )));
        }
        ud.words[s_start + local_i].parent = if head == 0 {
            None
        } else {
            Some(s_start + head - 1)
        };
    }

    for local_i in 0..s_len {
        if state[local_i] == 2 {
            continue;
        }
        let mut cur = local_i;
        let mut stack = Vec::new();
        while state[cur] == 0 {
            state[cur] = 1;
            stack.push(cur);
            let head = ud.words[s_start + cur].head_raw;
            if head == 0 {
                break;
            }
            let parent_local = head - 1;
            if state[parent_local] == 1 {
                return Err(StanzaError::evaluation(format!(
                    "dependency cycle detected in sentence ending at line {line_no}"
                )));
            }
            cur = parent_local;
        }
        for node in stack {
            state[node] = 2;
        }
    }

    let root_count = (s_start..ud.words.len())
        .filter(|&i| ud.words[i].parent.is_none())
        .count();
    if root_count == 0 {
        return Err(StanzaError::evaluation(format!(
            "sentence ending at line {line_no} has no root node"
        )));
    }
    if !options.multiple_roots_okay && root_count > 1 {
        return Err(StanzaError::evaluation(format!(
            "sentence ending at line {line_no} has {root_count} roots (expected 1)"
        )));
    }

    // Populate functional_children in deterministic word order.
    for i in s_start..ud.words.len() {
        if let Some(parent_idx) = ud.words[i].parent
            && ud.words[i].is_functional_deprel
        {
            ud.words[parent_idx].functional_children.push(i);
        }
    }

    // Process enhanced DEPS according to options.enhancements.
    let f = options.enhancements;
    for local_i in 0..s_len {
        let i = s_start + local_i;
        let mut edeps: Vec<(Option<usize>, Vec<String>)> = Vec::new();
        let raw_deps = ud.words[i].raw_deps.clone();
        for (hd_str, steps) in raw_deps {
            if hd_str.contains('.') {
                if options.no_empty_nodes {
                    return Err(StanzaError::evaluation(format!(
                        "collapsed CoNLL-U still references empty node '{hd_str}' at line {line_no}"
                    )));
                }
                continue;
            }
            let hd: usize = hd_str.parse().map_err(|_| {
                StanzaError::evaluation(format!(
                    "invalid enhanced DEPS head '{hd_str}' at line {line_no}"
                ))
            })?;
            if hd > s_len {
                return Err(StanzaError::evaluation(format!(
                    "enhanced DEPS head '{hd}' out of bounds in sentence ending at line {line_no}"
                )));
            }
            let parent = if hd == 0 {
                None
            } else {
                Some(s_start + hd - 1)
            };
            edeps.push((parent, steps));
        }

        if f.no_gapping {
            let basic_parent = ud.words[i].parent;
            let basic_rel = ud.words[i].deprel_main.clone();
            let mut next = Vec::new();
            for (parent, steps) in edeps {
                let candidate = if steps.len() > 1 {
                    (basic_parent, vec![basic_rel.clone()])
                } else {
                    (parent, steps)
                };
                if !next.contains(&candidate) {
                    next.push(candidate);
                }
            }
            edeps = next;
        }

        if f.no_shared_parents_in_coordination
            && let Some(conj_edge) = edeps
                .iter()
                .find(|(_, steps)| steps.len() == 1 && steps[0].starts_with("conj"))
                .cloned()
        {
            edeps = vec![conj_edge];
        }

        if f.no_shared_dependents_in_coordination {
            let basic_parent = ud.words[i].parent;
            let snapshot = edeps.clone();
            edeps.retain(|(hd, steps)| {
                !snapshot
                    .iter()
                    .any(|(hd2, steps2)| steps == steps2 && *hd2 == basic_parent && hd != hd2)
            });
        }

        if f.no_control {
            edeps.retain(|(parent, steps)| {
                let Some(p_idx) = parent else {
                    return true;
                };
                if ud.words[*p_idx].deprel_main == "xcomp"
                    && steps.iter().any(|r| r.starts_with("nsubj"))
                {
                    return false;
                }
                true
            });
        }

        if f.no_external_arguments_of_relative_clauses {
            let basic_parent = ud.words[i].parent;
            let basic_rel = ud.words[i].deprel_main.clone();
            let mut next = Vec::new();
            for (parent, steps) in edeps {
                if steps.first().is_some_and(|s| s == "ref") {
                    next.push((basic_parent, vec![basic_rel.clone()]));
                } else if let Some(p_idx) = parent
                    && ud.words[p_idx].deprel_main.starts_with("acl")
                    && ud.words[p_idx].head_raw == local_i + 1
                {
                    continue;
                } else {
                    next.push((parent, steps));
                }
            }
            edeps = next;
        }

        if f.no_case_info {
            for (_, steps) in &mut edeps {
                for dep in steps.iter_mut() {
                    let parts: Vec<&str> = dep.split(':').collect();
                    if parts.len() == 2
                        && CASE_DEPRELS.contains(&parts[0])
                        && !UNIVERSAL_DEPREL_EXTENSIONS.contains(&parts[1])
                    {
                        *dep = parts[0].to_string();
                    }
                }
            }
        }

        ud.words[i].enhanced_deps = edeps;
    }

    if let Some(last_sent) = ud.sentences.last_mut() {
        last_sent.end = char_index;
    }
    Ok(())
}

struct Alignment {
    matched_words: Vec<(usize, usize)>,
    sys_to_gold: BTreeMap<usize, usize>,
}

fn spans_score(gold_spans: &[UdSpan], sys_spans: &[UdSpan]) -> ScoreMetrics {
    let mut correct = 0usize;
    let (mut gi, mut si) = (0usize, 0usize);
    while gi < gold_spans.len() && si < sys_spans.len() {
        if sys_spans[si].start < gold_spans[gi].start {
            si += 1;
        } else if gold_spans[gi].start < sys_spans[si].start {
            gi += 1;
        } else {
            if gold_spans[gi].end == sys_spans[si].end {
                correct += 1;
            }
            gi += 1;
            si += 1;
        }
    }
    ScoreMetrics::from_counts(correct, gold_spans.len(), sys_spans.len(), None)
}

fn beyond_end(words: &[UdWord], i: usize, multiword_span_end: usize) -> bool {
    if i >= words.len() {
        return true;
    }
    if words[i].is_multiword {
        words[i].span.start >= multiword_span_end
    } else {
        words[i].span.end > multiword_span_end
    }
}

fn extend_end(word: &UdWord, multiword_span_end: usize) -> usize {
    if word.is_multiword && word.span.end > multiword_span_end {
        word.span.end
    } else {
        multiword_span_end
    }
}

fn find_multiword_span(
    gold_words: &[UdWord],
    sys_words: &[UdWord],
    mut gi: usize,
    mut si: usize,
) -> (usize, usize, usize, usize) {
    let mut span_end = if gold_words[gi].is_multiword {
        let end = gold_words[gi].span.end;
        if !sys_words[si].is_multiword && sys_words[si].span.start < gold_words[gi].span.start {
            si += 1;
        }
        end
    } else {
        let end = sys_words[si].span.end;
        if !gold_words[gi].is_multiword && gold_words[gi].span.start < sys_words[si].span.start {
            gi += 1;
        }
        end
    };

    let (gs, ss) = (gi, si);
    while !beyond_end(gold_words, gi, span_end) || !beyond_end(sys_words, si, span_end) {
        if gi < gold_words.len()
            && (si >= sys_words.len() || gold_words[gi].span.start <= sys_words[si].span.start)
        {
            span_end = extend_end(&gold_words[gi], span_end);
            gi += 1;
        } else {
            span_end = extend_end(&sys_words[si], span_end);
            si += 1;
        }
    }
    (gs, ss, gi, si)
}

fn align_words(gold_words: &[UdWord], sys_words: &[UdWord]) -> Alignment {
    let mut matched_words = Vec::new();
    let mut sys_to_gold = BTreeMap::new();
    let (mut gi, mut si) = (0usize, 0usize);

    while gi < gold_words.len() && si < sys_words.len() {
        if gold_words[gi].is_multiword || sys_words[si].is_multiword {
            let (gs, ss, ge, se) = find_multiword_span(gold_words, sys_words, gi, si);
            gi = ge;
            si = se;
            let glen = ge - gs;
            let slen = se - ss;
            if glen > 0 && slen > 0 {
                let mut lcs = vec![vec![0usize; slen + 1]; glen + 1];
                for g in (0..glen).rev() {
                    for s in (0..slen).rev() {
                        let diag = if gold_words[gs + g].form_lower == sys_words[ss + s].form_lower
                        {
                            1 + lcs[g + 1][s + 1]
                        } else {
                            0
                        };
                        lcs[g][s] = diag.max(lcs[g + 1][s]).max(lcs[g][s + 1]);
                    }
                }
                let (mut g, mut s) = (0usize, 0usize);
                while g < glen && s < slen {
                    if gold_words[gs + g].form_lower == sys_words[ss + s].form_lower {
                        matched_words.push((gs + g, ss + s));
                        sys_to_gold.insert(ss + s, gs + g);
                        g += 1;
                        s += 1;
                    } else if lcs[g][s] == lcs[g + 1][s] {
                        g += 1;
                    } else {
                        s += 1;
                    }
                }
            }
        } else if gold_words[gi].span == sys_words[si].span {
            matched_words.push((gi, si));
            sys_to_gold.insert(si, gi);
            gi += 1;
            si += 1;
        } else if gold_words[gi].span.start <= sys_words[si].span.start {
            gi += 1;
        } else {
            si += 1;
        }
    }

    Alignment {
        matched_words,
        sys_to_gold,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlignedNode {
    Root,
    GoldWord(usize),
    NotAligned,
}

fn map_gold_parent(parent: Option<usize>) -> AlignedNode {
    match parent {
        None => AlignedNode::Root,
        Some(idx) => AlignedNode::GoldWord(idx),
    }
}

fn map_sys_parent(parent: Option<usize>, alignment: &Alignment) -> AlignedNode {
    match parent {
        None => AlignedNode::Root,
        Some(sys_idx) => match alignment.sys_to_gold.get(&sys_idx) {
            Some(&gold_idx) => AlignedNode::GoldWord(gold_idx),
            None => AlignedNode::NotAligned,
        },
    }
}

fn evaluate_representations(
    gold: &UdRepresentation,
    system: &UdRepresentation,
    options: &Conll18EvalOptions,
) -> Result<Conll18EvalReport> {
    if gold.characters != system.characters {
        let mismatch_pos = gold
            .characters
            .iter()
            .zip(system.characters.iter())
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| gold.characters.len().min(system.characters.len()));
        return Err(StanzaError::evaluation(format!(
            "CoNLL-18 character text mismatch at non-space character offset {mismatch_pos} (gold len {}, system len {})",
            gold.characters.len(),
            system.characters.len()
        )));
    }

    let alignment = align_words(&gold.words, &system.words);
    let mut metrics = BTreeMap::new();

    metrics.insert(
        "Tokens".to_string(),
        spans_score(&gold.tokens, &system.tokens),
    );
    metrics.insert(
        "Sentences".to_string(),
        spans_score(&gold.sentences, &system.sentences),
    );
    metrics.insert(
        "Words".to_string(),
        ScoreMetrics::from_counts(
            alignment.matched_words.len(),
            gold.words.len(),
            system.words.len(),
            None,
        ),
    );

    let score_all = |pred_fn: &dyn Fn(&UdWord, &UdWord) -> bool| -> ScoreMetrics {
        let correct = alignment
            .matched_words
            .iter()
            .filter(|&&(gi, si)| pred_fn(&gold.words[gi], &system.words[si]))
            .count();
        ScoreMetrics::from_counts(
            correct,
            gold.words.len(),
            system.words.len(),
            Some(alignment.matched_words.len()),
        )
    };

    metrics.insert("UPOS".to_string(), score_all(&|g, s| g.upos == s.upos));
    metrics.insert("XPOS".to_string(), score_all(&|g, s| g.xpos == s.xpos));
    metrics.insert(
        "UFeats".to_string(),
        score_all(&|g, s| g.universal_feats == s.universal_feats),
    );
    metrics.insert(
        "AllTags".to_string(),
        score_all(&|g, s| {
            g.upos == s.upos && g.xpos == s.xpos && g.universal_feats == s.universal_feats
        }),
    );
    metrics.insert(
        "Lemmas".to_string(),
        score_all(&|g, s| g.lemma == "_" || g.lemma == s.lemma),
    );
    metrics.insert(
        "UAS".to_string(),
        score_all(&|g, s| map_gold_parent(g.parent) == map_sys_parent(s.parent, &alignment)),
    );
    metrics.insert(
        "LAS".to_string(),
        score_all(&|g, s| {
            map_gold_parent(g.parent) == map_sys_parent(s.parent, &alignment)
                && g.deprel_main == s.deprel_main
        }),
    );

    let gold_content = gold.words.iter().filter(|w| w.is_content_deprel).count();
    let sys_content = system.words.iter().filter(|w| w.is_content_deprel).count();
    let aligned_content = alignment
        .matched_words
        .iter()
        .filter(|&&(gi, _)| gold.words[gi].is_content_deprel)
        .count();

    let clas_correct = alignment
        .matched_words
        .iter()
        .filter(|&&(gi, si)| {
            let g = &gold.words[gi];
            let s = &system.words[si];
            g.is_content_deprel
                && map_gold_parent(g.parent) == map_sys_parent(s.parent, &alignment)
                && g.deprel_main == s.deprel_main
        })
        .count();
    metrics.insert(
        "CLAS".to_string(),
        ScoreMetrics::from_counts(
            clas_correct,
            gold_content,
            sys_content,
            Some(aligned_content),
        ),
    );

    let mlas_correct = alignment
        .matched_words
        .iter()
        .filter(|&&(gi, si)| {
            let g = &gold.words[gi];
            let s = &system.words[si];
            if !g.is_content_deprel
                || map_gold_parent(g.parent) != map_sys_parent(s.parent, &alignment)
                || g.deprel_main != s.deprel_main
                || g.upos != s.upos
                || g.universal_feats != s.universal_feats
            {
                return false;
            }
            let g_func: Vec<(AlignedNode, &str, &str, &str)> = g
                .functional_children
                .iter()
                .map(|&ci| {
                    let c = &gold.words[ci];
                    (
                        AlignedNode::GoldWord(ci),
                        c.deprel_main.as_str(),
                        c.upos.as_str(),
                        c.universal_feats.as_str(),
                    )
                })
                .collect();
            let s_func: Vec<(AlignedNode, &str, &str, &str)> = s
                .functional_children
                .iter()
                .map(|&ci| {
                    let c = &system.words[ci];
                    let mapped = match alignment.sys_to_gold.get(&ci) {
                        Some(&gci) => AlignedNode::GoldWord(gci),
                        None => AlignedNode::NotAligned,
                    };
                    (
                        mapped,
                        c.deprel_main.as_str(),
                        c.upos.as_str(),
                        c.universal_feats.as_str(),
                    )
                })
                .collect();
            g_func == s_func
        })
        .count();
    metrics.insert(
        "MLAS".to_string(),
        ScoreMetrics::from_counts(
            mlas_correct,
            gold_content,
            sys_content,
            Some(aligned_content),
        ),
    );

    let blex_correct = alignment
        .matched_words
        .iter()
        .filter(|&&(gi, si)| {
            let g = &gold.words[gi];
            let s = &system.words[si];
            g.is_content_deprel
                && map_gold_parent(g.parent) == map_sys_parent(s.parent, &alignment)
                && g.deprel_main == s.deprel_main
                && (g.lemma == "_" || g.lemma == s.lemma)
        })
        .count();
    metrics.insert(
        "BLEX".to_string(),
        ScoreMetrics::from_counts(
            blex_correct,
            gold_content,
            sys_content,
            Some(aligned_content),
        ),
    );

    if options.include_enhanced {
        metrics.insert(
            "ELAS".to_string(),
            enhanced_alignment_score(gold, system, &alignment, false),
        );
        metrics.insert(
            "EULAS".to_string(),
            enhanced_alignment_score(gold, system, &alignment, true),
        );
    }

    Ok(Conll18EvalReport {
        metrics,
        include_enhanced: options.include_enhanced,
    })
}

fn enhanced_alignment_score(
    gold: &UdRepresentation,
    system: &UdRepresentation,
    alignment: &Alignment,
    eulas: bool,
) -> ScoreMetrics {
    let gold_total: usize = gold.words.iter().map(|w| w.enhanced_deps.len()).sum();
    let sys_total: usize = system.words.iter().map(|w| w.enhanced_deps.len()).sum();
    let mut correct = 0usize;

    for &(gi, si) in &alignment.matched_words {
        let g_deps = &gold.words[gi].enhanced_deps;
        let s_deps = &system.words[si].enhanced_deps;
        let mut matched_sys: BTreeSet<usize> = BTreeSet::new();

        for (g_parent, g_steps) in g_deps {
            let g_parent_node = map_gold_parent(*g_parent);
            let g_eulas: Vec<&str> = g_steps
                .iter()
                .map(|d| d.split(':').next().unwrap_or(d))
                .collect();
            for (s_idx, (s_parent, s_steps)) in s_deps.iter().enumerate() {
                if matched_sys.contains(&s_idx) {
                    continue;
                }
                let label_match = if eulas {
                    let s_eulas: Vec<&str> = s_steps
                        .iter()
                        .map(|d| d.split(':').next().unwrap_or(d))
                        .collect();
                    g_eulas == s_eulas
                } else {
                    g_steps == s_steps
                };
                if label_match && g_parent_node == map_sys_parent(*s_parent, alignment) {
                    correct += 1;
                    matched_sys.insert(s_idx);
                    break;
                }
            }
        }
    }

    ScoreMetrics::from_counts(correct, gold_total, sys_total, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    const SAMPLE_GOLD: &str = "\
# sent_id = 1
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t2:det\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t3:nsubj\t_
3\trun\trun\tVERB\tVBP\tTense=Pres\t0\troot\t0:root\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t3:punct\t_

";

    #[test]
    fn conll18_types_are_send_and_sync() {
        assert_send_sync::<Conll18EnhancementFilters>();
        assert_send_sync::<Conll18EvalOptions>();
        assert_send_sync::<Conll18EvalReport>();
    }

    #[test]
    fn perfect_match_and_enhanced_scores_equal_one() {
        let opts = Conll18EvalOptions::new().with_include_enhanced(true);
        let report = evaluate_conllu_str_with_options(SAMPLE_GOLD, SAMPLE_GOLD, &opts).unwrap();
        assert_eq!(report.metrics.len(), 15);
        for name in CONLL18_CORE_METRICS {
            assert!(
                (report.get(name).unwrap().f1 - 1.0).abs() < 1e-12,
                "metric {name}"
            );
        }
        assert!((report.get("ELAS").unwrap().f1 - 1.0).abs() < 1e-12);
        assert!((report.get("EULAS").unwrap().f1 - 1.0).abs() < 1e-12);

        let doc = CoNLL::conll2doc(SAMPLE_GOLD).unwrap();
        let doc_rep = evaluate_documents(&doc, &doc).unwrap();
        assert_eq!(doc_rep.metrics.len(), 13);
        assert!((doc_rep.las().unwrap().f1 - 1.0).abs() < 1e-12);

        let table = report.format_table(true, false);
        assert!(table.contains("Metric     | Precision |"));
        assert!(table.contains("BLEX"));
        assert!(table.contains("ELAS"));
    }

    #[test]
    fn mwt_lcs_alignment_and_clas_mlas_blex_and_mismatch_e512_work() {
        let gold_mwt = "\
1-2\tabc\t_\t_\t_\t_\t_\t_\t_\t_
1\ta\ta\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tbc\tbc\tNOUN\tNN\tNumber=Sing\t0\troot\t_\t_

";
        let sys_mwt = "\
1\ta\ta\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tbc\txx\tNOUN\tNN\tNumber=Sing\t0\troot\t_\t_

";
        let report = evaluate_conllu_str(gold_mwt, sys_mwt).unwrap();
        // Token boundaries differ (1 MWT token vs 2 tokens), but Words align via LCS = 2/2.
        assert!((report.get("Tokens").unwrap().f1 - 0.0).abs() < 1e-12);
        assert!((report.get("Words").unwrap().f1 - 1.0).abs() < 1e-12);
        // LAS & CLAS & MLAS are 1.0, while BLEX drops to 0.0 because content word 'bc' has wrong lemma 'xx'.
        assert!((report.get("CLAS").unwrap().f1 - 1.0).abs() < 1e-12);
        assert!((report.get("MLAS").unwrap().f1 - 1.0).abs() < 1e-12);
        assert!((report.get("BLEX").unwrap().f1 - 0.0).abs() < 1e-12);

        // Text mismatch -> E512
        let bad_sys = "\
1\tCats\tcat\tNOUN\tNNS\t_\t0\troot\t_\t_

";
        let err = evaluate_conllu_str(SAMPLE_GOLD, bad_sys).unwrap_err();
        assert_eq!(err.code(), "E512");
    }
}
