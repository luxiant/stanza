//! Official UD v2 (`udtools`) Level 3, Level 4, and Level 5 validation rules.
//!
//! Emits canonical kebab-case `testid` diagnostics across:
//! - Level 3 (22 universal deep syntax & morphology rules)
//! - Level 4 (6 language-specific label, feature, and token-with-space rules)
//! - Level 5 (4 language-specific auxiliary/copula lemma and UPOS rules)

// DD:DQ-40 — Extends frozen layer-2 Level 1-2 validation with Level 3-5 rules in layer-8.
// DD:DQ-212 — Implements official udtools kebab-case testids for UD Levels 3, 4, and 5 (consuming O-1).

use std::collections::BTreeMap;

use stanza_resf_doc::doc::{Sentence, Word, WordId};

use super::metadata::UdLanguageMetadata;
use super::{UdExtendedValidationIssue, UdExtendedValidationLevel};

/// Ordered inventory of all 22 Level 3 universal kebab-case `testid`s implemented here.
pub const UD_LEVEL3_TESTIDS: [&str; 22] = [
    "leaf-fixed",
    "leaf-flat",
    "leaf-goeswith",
    "leaf-aux-cop",
    "leaf-mark-case",
    "leaf-cc",
    "leaf-punct",
    "right-to-left-conj",
    "right-to-left-fixed",
    "right-to-left-flat",
    "right-to-left-goeswith",
    "right-to-left-appos",
    "rel-upos-cop",
    "rel-upos-aux",
    "rel-upos-det",
    "rel-upos-case",
    "rel-upos-cc",
    "rel-upos-mark",
    "rel-upos-nummod",
    "rel-upos-punct",
    "too-many-subjects",
    "punct-causes-nonproj",
];

/// Ordered inventory of all 6 Level 4 language-specific kebab-case `testid`s.
pub const UD_LEVEL4_TESTIDS: [&str; 6] = [
    "deprel-unknown",
    "edeprel-unknown",
    "feat-unknown",
    "feat-value-unknown",
    "feat-upos-not-permitted",
    "invalid-word-with-spaces",
];

/// Ordered inventory of all 4 Level 5 language-specific lexical kebab-case `testid`s.
pub const UD_LEVEL5_TESTIDS: [&str; 4] = [
    "aux-lemma",
    "cop-lemma",
    "rel-upos-aux-lang",
    "rel-upos-cop-lang",
];

/// Runs Level 3 universal deep syntax and morphology checks on `sentence`.
pub(crate) fn validate_sentence_level3(
    sentence: &Sentence,
    sent_idx: usize,
    issues: &mut Vec<UdExtendedValidationIssue>,
) {
    let words: Vec<&Word> = sentence.words().collect();
    if words.is_empty() {
        return;
    }

    // Build head -> children index using 1-indexed regular word IDs.
    let mut children_by_head: BTreeMap<u32, Vec<&Word>> = BTreeMap::new();
    let mut arcs: Vec<(u32, u32, &str)> = Vec::new();
    for &w in &words {
        let Some(wid) = regular_id(w.id()) else {
            continue;
        };
        if let Some(head) = w.head() {
            children_by_head.entry(head).or_default().push(w);
            let main_rel = main_deprel(w.deprel().unwrap_or(""));
            if head != 0 {
                arcs.push((head, wid, main_rel));
            }
        }
    }

    for &w in &words {
        let Some(wid) = regular_id(w.id()) else {
            continue;
        };
        let tok_id = wid.to_string();
        let line = w.line_number();
        let full_rel = w.deprel().unwrap_or("");
        let main_rel = main_deprel(full_rel);
        let upos = w.upos().unwrap_or("");
        let head = w.head().unwrap_or(0);
        let kids = children_by_head.get(&wid).map(Vec::as_slice).unwrap_or(&[]);

        // 1-7: Leaf constraints.
        match main_rel {
            "fixed"
                if kids.iter().any(|c| {
                    !matches!(main_deprel(c.deprel().unwrap_or("")), "goeswith" | "punct")
                }) =>
            {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "leaf-fixed",
                    line,
                    sent_idx,
                    &tok_id,
                    "'fixed' node must not have non-punct/goeswith dependents",
                );
            }
            "flat"
                if kids.iter().any(|c| {
                    !matches!(main_deprel(c.deprel().unwrap_or("")), "goeswith" | "punct")
                }) =>
            {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "leaf-flat",
                    line,
                    sent_idx,
                    &tok_id,
                    "'flat' node must not have non-punct/goeswith dependents",
                );
            }
            "goeswith" if !kids.is_empty() => {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "leaf-goeswith",
                    line,
                    sent_idx,
                    &tok_id,
                    "'goeswith' node must not have dependents",
                );
            }
            "aux" | "cop"
                if kids.iter().any(|c| {
                    !matches!(
                        main_deprel(c.deprel().unwrap_or("")),
                        "conj" | "cc" | "punct" | "goeswith" | "fixed" | "reparandum"
                    )
                }) =>
            {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "leaf-aux-cop",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'{main_rel}' node must not have argument or modifier dependents"),
                );
            }
            "mark" | "case"
                if kids.iter().any(|c| {
                    !matches!(
                        main_deprel(c.deprel().unwrap_or("")),
                        "fixed" | "goeswith" | "conj" | "cc" | "punct" | "reparandum"
                    )
                }) =>
            {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "leaf-mark-case",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'{main_rel}' node must not have non-functional dependents"),
                );
            }
            "cc" if kids.iter().any(|c| {
                !matches!(
                    main_deprel(c.deprel().unwrap_or("")),
                    "fixed" | "goeswith" | "conj" | "punct" | "reparandum"
                )
            }) =>
            {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "leaf-cc",
                    line,
                    sent_idx,
                    &tok_id,
                    "'cc' node must not have non-fixed/punct dependents",
                );
            }
            "punct" if !kids.is_empty() => {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "leaf-punct",
                    line,
                    sent_idx,
                    &tok_id,
                    "'punct' node must not have dependents",
                );
            }
            _ => {}
        }

        // 8-12: Left-to-right directionality constraints (head must precede dependent).
        if head > 0 && head > wid {
            let dir_testid = match main_rel {
                "conj" => Some("right-to-left-conj"),
                "fixed" => Some("right-to-left-fixed"),
                "flat" => Some("right-to-left-flat"),
                "goeswith" => Some("right-to-left-goeswith"),
                "appos" => Some("right-to-left-appos"),
                _ => None,
            };
            if let Some(tid) = dir_testid {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    tid,
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'{main_rel}' relation must go left-to-right (head {head} > id {wid})"),
                );
            }
        }

        // 13-20: Relation-UPOS compatibility checks.
        if !upos.is_empty() && upos != "_" {
            match main_rel {
                "cop" if upos != "AUX" => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "rel-upos-cop",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'cop' should have UPOS 'AUX', got '{upos}'"),
                ),
                "aux" if upos != "AUX" => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "rel-upos-aux",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'aux' should have UPOS 'AUX', got '{upos}'"),
                ),
                "det" if !matches!(upos, "DET" | "PRON") => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "rel-upos-det",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'det' should have UPOS 'DET' or 'PRON', got '{upos}'"),
                ),
                "case" if !matches!(upos, "ADP" | "PART" | "SCONJ" | "SYM" | "ADV") => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "rel-upos-case",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'case' has incompatible UPOS '{upos}'"),
                ),
                "cc" if !matches!(upos, "CCONJ" | "SCONJ" | "ADV" | "SYM") => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "rel-upos-cc",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'cc' has incompatible UPOS '{upos}'"),
                ),
                "mark" if !matches!(upos, "SCONJ" | "PART" | "ADP" | "ADV" | "CCONJ") => {
                    push_issue(
                        issues,
                        UdExtendedValidationLevel::Level3,
                        "rel-upos-mark",
                        line,
                        sent_idx,
                        &tok_id,
                        format!("'mark' has incompatible UPOS '{upos}'"),
                    )
                }
                "nummod" if !matches!(upos, "NUM" | "SYM") => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "rel-upos-nummod",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'nummod' should have UPOS 'NUM' or 'SYM', got '{upos}'"),
                ),
                "punct" if upos != "PUNCT" => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "rel-upos-punct",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("'punct' should have UPOS 'PUNCT', got '{upos}'"),
                ),
                _ => {}
            }
        }

        // 21: Multiple core subjects under the same head (excluding `:outer`).
        let core_subj_count = kids
            .iter()
            .filter(|c| {
                let rel = c.deprel().unwrap_or("");
                let m = main_deprel(rel);
                matches!(m, "nsubj" | "csubj") && !rel.ends_with(":outer")
            })
            .count();
        if core_subj_count > 1 {
            push_issue(
                issues,
                UdExtendedValidationLevel::Level3,
                "too-many-subjects",
                line,
                sent_idx,
                &tok_id,
                format!("head {wid} has {core_subj_count} non-outer subjects"),
            );
        }

        // 22: Punctuation non-projectivity check.
        if main_rel == "punct" && head > 0 {
            let (p_lo, p_hi) = if head < wid { (head, wid) } else { (wid, head) };
            let crosses = arcs.iter().any(|&(ah, ad, _)| {
                let (a_lo, a_hi) = if ah < ad { (ah, ad) } else { (ad, ah) };
                (p_lo < a_lo && a_lo < p_hi && p_hi < a_hi)
                    || (a_lo < p_lo && p_lo < a_hi && a_hi < p_hi)
            });
            if crosses {
                push_issue(
                    issues,
                    UdExtendedValidationLevel::Level3,
                    "punct-causes-nonproj",
                    line,
                    sent_idx,
                    &tok_id,
                    format!("punctuation arc ({head} -> {wid}) causes non-projectivity"),
                );
            }
        }
    }
}

/// Runs Level 4 language-specific label, feature, and whitespace-token checks on `sentence`.
pub(crate) fn validate_sentence_level4(
    sentence: &Sentence,
    sent_idx: usize,
    metadata: &UdLanguageMetadata,
    issues: &mut Vec<UdExtendedValidationIssue>,
) {
    for w in sentence.all_words() {
        let tok_id = w.id().to_string();
        let line = w.line_number();
        let upos = w.upos().unwrap_or("");

        // 1: Language-specific DEPREL check (regular words only).
        if !metadata.deprels.is_empty()
            && let Some(rel) = w.deprel()
            && !rel.is_empty()
            && rel != "_"
            && !metadata.deprels.contains(rel)
        {
            push_issue(
                issues,
                UdExtendedValidationLevel::Level4,
                "deprel-unknown",
                line,
                sent_idx,
                &tok_id,
                format!(
                    "deprel '{rel}' is not permitted for language '{}'",
                    metadata.lang
                ),
            );
        }

        // 2: Language-specific Enhanced DEPREL check.
        if !metadata.edeprels.is_empty()
            && let Some(deps) = w.deps()
            && !deps.is_empty()
            && deps != "_"
        {
            for edge in deps.split('|') {
                if let Some((_, rel)) = edge.split_once(':') {
                    let is_known = metadata.edeprels.contains(rel)
                        || rel
                            .split(':')
                            .next()
                            .is_some_and(|main_part| metadata.edeprels.contains(main_part));
                    if !is_known {
                        push_issue(
                            issues,
                            UdExtendedValidationLevel::Level4,
                            "edeprel-unknown",
                            line,
                            sent_idx,
                            &tok_id,
                            format!(
                                "enhanced deprel '{rel}' is not permitted for language '{}'",
                                metadata.lang
                            ),
                        );
                    }
                }
            }
        }

        // 3-5: Language-specific FEATS checks.
        if !metadata.features.is_empty()
            && let Some(feats) = w.feats()
            && !feats.is_empty()
            && feats != "_"
        {
            for pair in feats.split('|') {
                let Some((key, vals_raw)) = pair.split_once('=') else {
                    continue;
                };
                // Strip layered feature bracket (e.g., Number[psor] -> Number) if exact key absent.
                let spec = metadata.features.get(key).or_else(|| {
                    key.split('[')
                        .next()
                        .and_then(|base| metadata.features.get(base))
                });
                let Some(spec) = spec else {
                    push_issue(
                        issues,
                        UdExtendedValidationLevel::Level4,
                        "feat-unknown",
                        line,
                        sent_idx,
                        &tok_id,
                        format!(
                            "feature '{key}' is not permitted for language '{}'",
                            metadata.lang
                        ),
                    );
                    continue;
                };

                if !spec.permitted_values.is_empty() {
                    for val in vals_raw.split(',') {
                        if !spec.permitted_values.contains(val) {
                            push_issue(
                                issues,
                                UdExtendedValidationLevel::Level4,
                                "feat-value-unknown",
                                line,
                                sent_idx,
                                &tok_id,
                                format!(
                                    "feature value '{key}={val}' is not permitted for language '{}'",
                                    metadata.lang
                                ),
                            );
                        }
                    }
                }

                if !spec.permitted_upos.is_empty()
                    && !upos.is_empty()
                    && upos != "_"
                    && !spec.permitted_upos.contains(upos)
                {
                    push_issue(
                        issues,
                        UdExtendedValidationLevel::Level4,
                        "feat-upos-not-permitted",
                        line,
                        sent_idx,
                        &tok_id,
                        format!(
                            "feature '{key}' is not permitted with UPOS '{upos}' for language '{}'",
                            metadata.lang
                        ),
                    );
                }
            }
        }

        // 6: Tokens containing embedded whitespace must match tokens_w_space.json.
        if w.text().chars().any(char::is_whitespace) && !metadata.allows_token_with_space(w.text())
        {
            push_issue(
                issues,
                UdExtendedValidationLevel::Level4,
                "invalid-word-with-spaces",
                line,
                sent_idx,
                &tok_id,
                format!(
                    "word '{}' contains whitespace not authorized in tokens_w_space for '{}'",
                    w.text(),
                    metadata.lang
                ),
            );
        }
    }
}

/// Runs Level 5 language-specific lexical checks (`auxiliaries.json`, `copulas.json`) on `sentence`.
pub(crate) fn validate_sentence_level5(
    sentence: &Sentence,
    sent_idx: usize,
    metadata: &UdLanguageMetadata,
    issues: &mut Vec<UdExtendedValidationIssue>,
) {
    for w in sentence.words() {
        let tok_id = w.id().to_string();
        let line = w.line_number();
        let main_rel = main_deprel(w.deprel().unwrap_or(""));
        let lemma = w.lemma().unwrap_or("");
        let upos = w.upos().unwrap_or("");

        if main_rel == "aux"
            && !metadata.auxiliaries.is_empty()
            && !lemma.is_empty()
            && lemma != "_"
        {
            match metadata.auxiliaries.get(lemma) {
                None => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level5,
                    "aux-lemma",
                    line,
                    sent_idx,
                    &tok_id,
                    format!(
                        "auxiliary lemma '{lemma}' is not listed in auxiliaries.json for '{}'",
                        metadata.lang
                    ),
                ),
                Some(allowed_upos)
                    if !allowed_upos.is_empty()
                        && !upos.is_empty()
                        && upos != "_"
                        && !allowed_upos.contains(upos) =>
                {
                    push_issue(
                        issues,
                        UdExtendedValidationLevel::Level5,
                        "rel-upos-aux-lang",
                        line,
                        sent_idx,
                        &tok_id,
                        format!(
                            "auxiliary lemma '{lemma}' does not permit UPOS '{upos}' for '{}'",
                            metadata.lang
                        ),
                    );
                }
                Some(_) => {}
            }
        }

        if main_rel == "cop" && !metadata.copulas.is_empty() && !lemma.is_empty() && lemma != "_" {
            match metadata.copulas.get(lemma) {
                None => push_issue(
                    issues,
                    UdExtendedValidationLevel::Level5,
                    "cop-lemma",
                    line,
                    sent_idx,
                    &tok_id,
                    format!(
                        "copula lemma '{lemma}' is not listed in copulas.json for '{}'",
                        metadata.lang
                    ),
                ),
                Some(allowed_upos)
                    if !allowed_upos.is_empty()
                        && !upos.is_empty()
                        && upos != "_"
                        && !allowed_upos.contains(upos) =>
                {
                    push_issue(
                        issues,
                        UdExtendedValidationLevel::Level5,
                        "rel-upos-cop-lang",
                        line,
                        sent_idx,
                        &tok_id,
                        format!(
                            "copula lemma '{lemma}' does not permit UPOS '{upos}' for '{}'",
                            metadata.lang
                        ),
                    );
                }
                Some(_) => {}
            }
        }
    }
}

fn regular_id(id: WordId) -> Option<u32> {
    match id {
        WordId::Single(n) => Some(n),
        WordId::Empty { .. } => None,
    }
}

fn main_deprel(rel: &str) -> &str {
    rel.split(':').next().unwrap_or(rel)
}

fn push_issue(
    issues: &mut Vec<UdExtendedValidationIssue>,
    level: UdExtendedValidationLevel,
    testid: &str,
    line: Option<usize>,
    sentence_index: usize,
    token_id: &str,
    message: impl Into<String>,
) {
    issues.push(UdExtendedValidationIssue {
        level,
        testid: testid.to_string(),
        line,
        sentence_index: Some(sentence_index),
        token_id: Some(token_id.to_string()),
        message: message.into(),
    });
}
