#![deny(unsafe_code)]
//! End-to-end integration tests for layer-2 document and CoNLL-U re-exports
//! exposed directly from the top-level `stanza` facade crate.

// DD:DQ-5 — Verifies flat top-level re-exports without a prelude module.
// DD:DQ-29 — Exercises Document, Sentence, Token, Word, Span, Coref*, Dependency, and CoNLL via `stanza_resf::*`.

use std::env;
use std::fs;
use std::process;

use stanza_resf::{
    CoNLL, ConllReadOptions, ConllWriteOptions, CorefChain, CorefMention, CorefWordIndex,
    Dependency, Document, Sentence, Span, StanzaError, Token, TokenId, Word, WordId,
};

const MULTI_SENTENCE_CONLLU: &str = "\
# newdoc id = news-01
# newpar
# sent_id = s1
# text = Barack Obama visited du parc.
1\tBarack\tBarack\tPROPN\tNNP\tNumber=Sing\t3\tnsubj\t_\tner=B-PERSON
2\tObama\tObama\tPROPN\tNNP\tNumber=Sing\t1\tflat\t_\tner=E-PERSON
3\tvisited\tvisit\tVERB\tVBD\tTense=Past\t0\troot\t_\tner=O
4-5\tdu\t_\t_\t_\t_\t_\t_\t_\tLang=fr|ner=O
4\tde\tde\tADP\t_\t_\t6\tcase\t_\t_
4.1\telided\telide\tVERB\t_\t_\t_\t_\t3:conj\t_
5\tle\tle\tDET\t_\tDefinite=Def\t6\tdet\t_\t_
6\tparc\tparc\tNOUN\t_\tNumber=Sing\t3\tobl\t_\tSpaceAfter=No|ner=S-LOC
7\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\tner=O

# sent_id = s2
# text = _ stays
0.1\t_\t_\t_\t_\t_\t_\t_\t_\t_
1\t_\t_\tSYM\t_\t_\t2\tnsubj\t_\t_
2\tstays\tstay\tVERB\tVBZ\t_\t0\troot\t_\t_

";

#[test]
fn facade_e2e_conll_parse_query_build_ents_dict_json_and_lossless_roundtrip() {
    let mut doc = CoNLL::conll2doc(MULTI_SENTENCE_CONLLU).unwrap();
    assert_eq!(doc.sentences().len(), 2);
    assert_eq!(doc.num_tokens(), 8);
    assert_eq!(doc.num_words(), 9);

    // Sentence 0 queries: MWT, empty word ordering, dependencies, and format_*.
    let s0 = &doc.sentences()[0];
    assert_eq!(s0.sent_id(), Some("s1"));
    assert_eq!(s0.text(), Some("Barack Obama visited du parc."));
    assert_eq!(s0.empty_words().len(), 1);
    assert_eq!(s0.all_words().len(), 8);
    assert_eq!(
        s0.word_by_id(WordId::empty(4, 1).unwrap()).unwrap().text(),
        "elided"
    );

    let deps: Vec<Dependency<'_>> = s0.dependencies().unwrap();
    assert_eq!(deps.len(), 7);
    let root_dep = deps.iter().find(|d| d.is_root()).unwrap();
    assert_eq!(root_dep.governor_id(), 0);
    assert_eq!(root_dep.governor_text(), "ROOT");
    assert_eq!(root_dep.dependent().text(), "visited");
    assert!(
        s0.format_dependencies()
            .unwrap()
            .contains("('visited', 0, 'root')")
    );

    // Entity reconstruction from token.ner via top-level Document::build_ents.
    doc.build_ents().unwrap();
    assert_eq!(doc.ents().len(), 2);
    assert_eq!(doc.entities().len(), 2);
    assert_eq!(doc.ents()[0].text(), "Barack Obama");
    assert_eq!(doc.ents()[0].span_type(), "PERSON");
    assert_eq!(doc.ents()[1].text(), "parc");
    assert_eq!(doc.ents()[1].span_type(), "LOC");
    assert_eq!(doc.sentences()[0].span_tokens(&doc.ents()[0]).len(), 2);
    assert_eq!(doc.sentences()[0].span_words(&doc.ents()[0]).len(), 2);
    assert!(
        doc.format_entities()
            .contains("<Span text=Barack Obama;type=PERSON;")
    );

    // Strongly-typed to_dict / from_dict and deterministic JSON round-trip.
    let dict = doc.to_dict();
    assert_eq!(dict.len(), 2);
    let rebuilt_from_dict = Document::from_dict(dict).unwrap();
    assert_eq!(rebuilt_from_dict.num_words(), doc.num_words());
    assert_eq!(
        rebuilt_from_dict.sentences()[0].empty_words().len(),
        doc.sentences()[0].empty_words().len()
    );

    let json1 = doc.to_json_string_pretty().unwrap();
    let rebuilt_from_json = Document::from_json_str(&json1).unwrap();
    let json2 = rebuilt_from_json.to_json_string_pretty().unwrap();
    assert_eq!(json1, json2);

    // Lossless CoNLL-U text and file round-trip.
    let rendered = CoNLL::doc2conll_text(&doc);
    assert_eq!(rendered, MULTI_SENTENCE_CONLLU);

    let tmp_path = env::temp_dir().join(format!("stanza_doc_facade_{}.conllu", process::id()));
    CoNLL::write_doc2conll(&doc, &tmp_path).unwrap();
    let reloaded = CoNLL::conll2doc_file(&tmp_path).unwrap();
    let _ = fs::remove_file(&tmp_path);
    assert_eq!(CoNLL::doc2conll_text(&reloaded), MULTI_SENTENCE_CONLLU);
}

#[test]
fn facade_exposes_coref_types_options_and_error_codes_e101_e102() {
    // CorefChain + CorefMention + CorefWordIndex + CorefAttachment via top-level facade.
    let mut w1 = Word::new(WordId::single(1).unwrap(), "Alice");
    w1.set_upos(Some("PROPN".to_string()));
    let mut w2 = Word::new(WordId::single(2).unwrap(), "smiled");
    w2.set_upos(Some("VERB".to_string()));
    let e1 = Word::new(WordId::empty(0, 1).unwrap(), "_");

    let t1 = Token::from_word(w1).unwrap();
    let t2 = Token::from_word(w2).unwrap();
    let sent = Sentence::with_empty_words(vec![t1, t2], vec![e1]).unwrap();
    let mut doc = Document::with_text(vec![sent], "Alice smiled");

    let m1 = CorefMention::new(0, CorefWordIndex::Word(0), CorefWordIndex::Word(1)).unwrap();
    let m2 = CorefMention::zero_anaphora(0, 0, 1).unwrap();
    let chain = CorefChain::new(0, vec![m1, m2], "Alice", Some(0)).unwrap();
    doc.set_coref(vec![chain]).unwrap();

    assert_eq!(doc.coref().len(), 1);
    assert_eq!(
        doc.sentences()[0].tokens()[0].words()[0]
            .coref_chains()
            .len(),
        1
    );
    assert_eq!(doc.sentences()[0].empty_words()[0].coref_chains().len(), 1);

    // ConllReadOptions & ConllWriteOptions exported directly at root.
    let read_opts = ConllReadOptions::new()
        .with_ignore_gapping(true)
        .with_reconstruct_text(true);
    let parsed = CoNLL::conll2doc_with_options(MULTI_SENTENCE_CONLLU, &read_opts).unwrap();
    assert!(parsed.sentences()[0].empty_words().is_empty());
    assert_eq!(parsed.text(), Some("Barack Obama visited du parc. _ stays"));

    let write_opts = ConllWriteOptions::new().with_include_offsets(true);
    let with_offsets = CoNLL::doc2conll_text_with_options(&parsed, &write_opts);
    assert!(with_offsets.contains("start_char=0"));
    assert!(with_offsets.contains("end_char=6"));

    // Span and TokenId direct facade availability.
    let span = Span::new("Alice", "PERSON", Some(0), Some(5), 0..1);
    assert_eq!(span.span_type(), "PERSON");
    assert_eq!(
        "1-2".parse::<TokenId>().unwrap(),
        TokenId::range(1, 2).unwrap()
    );

    // E101 (StanzaError::Document) on malformed NER tag.
    doc.sentences_mut()[0].tokens_mut()[0].set_ner(Some("BADTAG".to_string()));
    let doc_err = doc.build_ents().unwrap_err();
    assert_eq!(doc_err.code(), "E101");
    assert!(matches!(doc_err, StanzaError::Document { .. }));

    // E102 (StanzaError::Conll) with 1-indexed line & column on invalid HEAD.
    let conll_err = CoNLL::conll2doc("1\tHi\thi\tINTJ\t_\t_\tbad\troot\t_\t_\n").unwrap_err();
    assert_eq!(conll_err.code(), "E102");
    assert!(matches!(
        conll_err,
        StanzaError::Conll {
            line: Some(1),
            column: Some(7),
            ..
        }
    ));
}

// DD:DQ-263 — Verifies static Send + Sync bounds for CoNLL and Dependency root facade types.
#[test]
fn facade_conll_and_dependency_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CoNLL>();
    assert_send_sync::<ConllReadOptions>();
    assert_send_sync::<ConllWriteOptions>();
    assert_send_sync::<Dependency<'static>>();
}
