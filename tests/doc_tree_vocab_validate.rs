#![deny(unsafe_code)]
//! End-to-end integration tests for the complete layer-2 `doc-2` facade surface
//! (`Tree`, `Sentence::constituency`, `Vocab` hierarchy, CoNLL-U structural validator,
//! and `E103`/`E104` error codes) accessed directly via `stanza_resf::*`.

// DD:DQ-5 — Verifies flat top-level re-exports without a prelude module.
// DD:DQ-43 — Exercises Tree, Vocab hierarchy, CoNLL-U validation APIs, and modules via `stanza_resf::*`.

use std::env;
use std::fs;
use std::process;

use stanza_resf::vocab::{EMPTY_ID, PAD, PAD_ID, ROOT, ROOT_ID, UNK, UNK_ID};
use stanza_resf::{
    CharVocab, CoNLL, CompositeVocab, MultiVocab, StanzaError, Tree, ValidationIssue,
    ValidationLevel, ValidationOptions, ValidationReport, Vocab, VocabEntry, validate_conllu_file,
    validate_conllu_file_with_options, validate_conllu_str, validate_conllu_str_with_options,
    validate_document, validate_sentence,
};

const CONSTITUENCY_CONLLU: &str = "\
# sent_id = tree-1
# text = The cat sleeps.
# constituency = (ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps)) (. .)))
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t2:det\t_
2\tcat\tcat\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t3:nsubj\t_
3\tsleeps\tsleep\tVERB\tVBZ\tMood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin\t0\troot\t0:root\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t3:punct\t_

";

#[test]
fn facade_e2e_constituency_tree_vocab_json_and_conllu_validation() {
    // 1. Parse CoNLL-U with # constituency comment and verify Tree PTB round-trip.
    let mut doc = CoNLL::conll2doc(CONSTITUENCY_CONLLU).unwrap();
    let parsed_tree: &Tree = doc.sentences()[0].constituency().unwrap();
    assert_eq!(parsed_tree.label(), "ROOT");
    assert_eq!(parsed_tree.leaf_labels(), vec!["The", "cat", "sleeps", "."]);
    assert_eq!(
        parsed_tree.to_ptb_string(),
        "(ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps)) (. .)))"
    );
    let pretty = parsed_tree.pretty_print();
    assert!(!pretty.ends_with('\n'));
    assert_eq!(Tree::from_ptb_str(&pretty).unwrap(), *parsed_tree);
    assert_eq!(CoNLL::doc2conll_text(&doc), CONSTITUENCY_CONLLU);

    // Updating Sentence::constituency updates synchronized CoNLL-U comment.
    let updated_tree =
        Tree::from_ptb_str("((S (NP (DT The) (NN dog)) (VP (VBZ runs)) (. .)))").unwrap();
    doc.sentences_mut()[0].set_constituency(Some(updated_tree.clone()));
    assert_eq!(doc.sentences()[0].constituency(), Some(&updated_tree));
    assert!(
        CoNLL::doc2conll_text(&doc)
            .contains("# constituency = (ROOT (S (NP (DT The) (NN dog)) (VP (VBZ runs)) (. .)))")
    );

    // 2. Build MultiVocab (Vocab + CharVocab + keyed/positional CompositeVocab) & JSON round-trip.
    let words: Vec<(String, usize)> = doc
        .iter_words()
        .map(|w| (w.text().to_string(), 1usize))
        .collect();
    let word_vocab = Vocab::build_from_counts(words, "en", 1, true);
    assert_eq!(word_vocab.id2unit(PAD_ID).unwrap(), PAD);
    assert_eq!(word_vocab.id2unit(UNK_ID).unwrap(), UNK);
    assert_eq!(word_vocab.id2unit(ROOT_ID).unwrap(), ROOT);
    assert!(word_vocab.contains("the"));

    let char_vocab = CharVocab::build_from_texts(["cat", "sleeps"], "en", 1, false);
    assert_eq!(
        char_vocab
            .unmap_to_string(&char_vocab.map_str("cat"))
            .unwrap(),
        "cat"
    );

    let feats_vocab = CompositeVocab::build_keyed(
        doc.iter_words().map(|w| w.feats().unwrap_or("_")),
        "en",
        "|",
    )
    .unwrap();
    let feat_ids = feats_vocab.map_composite("Number=Sing").unwrap();
    assert!(feat_ids.contains(&EMPTY_ID));
    assert_eq!(
        feats_vocab.unmap_composite(&feat_ids).unwrap(),
        "Number=Sing"
    );

    let xpos_vocab = CompositeVocab::build_positional(["0123456789AB"], "cs", "");
    assert_eq!(xpos_vocab.len(), 12);
    let xpos_ids = xpos_vocab.map_composite("0123456789AB").unwrap();
    assert_eq!(
        xpos_vocab.unmap_composite(&xpos_ids).unwrap(),
        "0123456789AB"
    );

    let mut multi = MultiVocab::new();
    multi.insert("word", VocabEntry::Base(word_vocab));
    multi.insert("char", VocabEntry::Char(char_vocab));
    multi.insert("feats", VocabEntry::Composite(feats_vocab));
    multi.insert("xpos", VocabEntry::Composite(xpos_vocab));

    let json1 = multi.to_json_string_pretty().unwrap();
    let restored = MultiVocab::from_json_str(&json1).unwrap();
    assert_eq!(restored, multi);
    assert_eq!(restored.to_json_string_pretty().unwrap(), json1);

    // 3. Validate CoNLL-U text, file, Document, and Sentence via top-level facade.
    let report: ValidationReport = validate_conllu_str(CONSTITUENCY_CONLLU);
    assert!(
        report.is_valid(),
        "unexpected issues: {:?}",
        report.issues()
    );
    assert_eq!(report.error_count(), 0);

    let strict = ValidationOptions::new()
        .with_max_level(ValidationLevel::Level2)
        .with_require_sent_id(true)
        .with_require_text_comment(true)
        .with_require_unix_newlines(true);
    assert!(validate_conllu_str_with_options(CONSTITUENCY_CONLLU, &strict).is_valid());
    assert!(validate_document(&doc, &strict).is_valid());
    assert!(validate_sentence(&doc.sentences()[0], &strict).is_valid());

    let tmp_path = env::temp_dir().join(format!("stanza_doc2_facade_{}.conllu", process::id()));
    fs::write(&tmp_path, CONSTITUENCY_CONLLU).unwrap();
    assert!(validate_conllu_file(&tmp_path).unwrap().is_valid());
    assert!(
        validate_conllu_file_with_options(&tmp_path, &strict)
            .unwrap()
            .is_valid()
    );
    let _ = fs::remove_file(&tmp_path);
}

#[test]
fn facade_reports_e103_e104_and_multi_diagnostic_validation_issues() {
    // E103 on broken PTB tree and broken # constituency comment.
    let tree_err = Tree::from_ptb_str("()").unwrap_err();
    assert_eq!(tree_err.code(), "E103");
    assert!(matches!(tree_err, StanzaError::Tree { .. }));

    let broken_conll = "\
# constituency = (ROOT (S (NN unclosed)
1\tunclosed\tunclosed\tNOUN\t_\t_\t0\troot\t_\t_

";
    let conll_tree_err = CoNLL::conll2doc(broken_conll).unwrap_err();
    assert_eq!(conll_tree_err.code(), "E103");

    // E104 on out-of-bounds vocab ID and corrupted vocab JSON.
    let vocab = Vocab::new("en", 0, false);
    let oob_err = vocab.id2unit(42).unwrap_err();
    assert_eq!(oob_err.code(), "E104");
    assert!(matches!(oob_err, StanzaError::Vocab { .. }));

    let bad_vocab_json = r#"{
        "schema_version": 999,
        "kind": "base",
        "lang": "en",
        "cutoff": 0,
        "lower": false,
        "units": ["<PAD>", "<UNK>", "<EMPTY>", "<ROOT>"]
    }"#;
    assert_eq!(
        Vocab::from_json_str(bad_vocab_json).unwrap_err().code(),
        "E104"
    );

    // Multi-diagnostic report (Level 1 + Level 2) without polluting StanzaError.
    let invalid_conll = "\
1\tA\ta\tNOTUPOS\t_\tTense=Past|Case=Nom\t0\tnsubj\t_\t_
2\tB\tb\tVERB\t_\t_\t0\troot\t_\t_

";
    let report = validate_conllu_str(invalid_conll);
    assert!(!report.is_valid());
    let l2_issues: Vec<&ValidationIssue> = report.issues_at_level(ValidationLevel::Level2);
    assert!(l2_issues.iter().any(|i| i.code() == "unknown-upos"));
    assert!(l2_issues.iter().any(|i| i.code() == "unsorted-features"));
    assert!(l2_issues.iter().any(|i| i.code() == "0-is-not-root"));
    assert!(l2_issues.iter().any(|i| i.code() == "multiple-roots"));

    // Verify module re-exports are directly reachable.
    let _ = stanza_resf::tree::Tree::leaf("ok");
    let _ = stanza_resf::vocab::VOCAB_PREFIX_SIZE;
    let _ = stanza_resf::validate::UD_UPOS_TAGS.len();
}
