//! Top-level `stanza_resf::` facade end-to-end integration tests for layer-7 completion (`query-2`).
//!
//! Exercises strictly via `stanza_resf::` imports:
//! 1. PTB and `# constituency`-annotated CoNLL-U parsing -> `TregexPattern`/`TregexMatcher`
//!    matching -> `TsurgeonScript` multi-rule rewriting -> `Sentence::constituency()` and
//!    `# constituency` bidirectional synchronization and `CoNLL::doc2conll_text` round-trip.
//! 2. Basic UD CoNLL-U -> `UdEnhancer` (`validate_after_enhance = true`, `Word::deps`, gapping
//!    `Empty Node`) -> layer-2 `validate_conllu_str_with_options` (Level 2 `check_enhanced_deps`)
//!    0 errors -> `SemgrexPattern` (`@enhanced`) querying the newly generated Enhanced edges and
//!    `Empty Node`.
//! 3. `E501`/`E502` error contracts, Tsurgeon and UdEnhancer transactional non-corruption on
//!    failure, and compile-time `Send + Sync` static assertions for all 13 new root facade types.

use stanza_resf::{
    CoNLL, EnhancerLanguageRules, GraphViewMode, SemgrexOptions, SemgrexPattern, Tree, TregexMatch,
    TregexMatcher, TregexOptions, TregexPattern, TsurgeonDocResult, TsurgeonOptions,
    TsurgeonPattern, TsurgeonRuleSpec, TsurgeonScript, UdEnhancer, UdEnhancerDocResult,
    UdEnhancerOptions, ValidationLevel, ValidationOptions, WordId, query,
    validate_conllu_str_with_options,
};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn facade_query2_thirteen_new_root_types_are_send_and_sync() {
    assert_send_sync::<TregexPattern>();
    assert_send_sync::<TregexMatcher>();
    assert_send_sync::<TregexOptions>();
    assert_send_sync::<TregexMatch>();
    assert_send_sync::<TsurgeonPattern>();
    assert_send_sync::<TsurgeonScript>();
    assert_send_sync::<TsurgeonRuleSpec>();
    assert_send_sync::<TsurgeonOptions>();
    assert_send_sync::<TsurgeonDocResult>();
    assert_send_sync::<UdEnhancer>();
    assert_send_sync::<UdEnhancerOptions>();
    assert_send_sync::<EnhancerLanguageRules>();
    assert_send_sync::<UdEnhancerDocResult>();
}

#[test]
fn facade_e2e_ptb_conllu_tregex_tsurgeon_and_constituency_roundtrip() {
    let conllu = "\
# sent_id = tree-1
# text = The quick fox jumped over the dog.
# constituency = (ROOT (S (NP-SBJ (DT The) (JJ quick) (NN fox)) (VP (VBD jumped) (PP (IN over) (NP (DT the) (NN dog)))) (. .)))
1\tThe\tthe\tDET\tDT\tDefinite=Def\t3\tdet\t_\t_
2\tquick\tquick\tADJ\tJJ\tDegree=Pos\t3\tamod\t_\t_
3\tfox\tfox\tNOUN\tNN\tNumber=Sing\t4\tnsubj\t_\t_
4\tjumped\tjump\tVERB\tVBD\tTense=Past\t0\troot\t_\t_
5\tover\tover\tADP\tIN\t_\t7\tcase\t_\t_
6\tthe\tthe\tDET\tDT\tDefinite=Def\t7\tdet\t_\t_
7\tdog\tdog\tNOUN\tNN\tNumber=Sing\t4\tobl\t_\tSpaceAfter=No
8\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

";
    let mut doc = CoNLL::conll2doc(conllu).unwrap();

    // 1. Direct PTB tree & Sentence TregexPattern / TregexMatcher queries via root facade.
    let single_pat = TregexPattern::compile_with_options(
        "@NP=np < DT=det <# NN=head",
        TregexOptions::new().with_dedup_by_match_node(false),
    )
    .unwrap();
    let matches = single_pat.find_sentence(&doc.sentences()[0]).unwrap();
    assert_eq!(matches.len(), 2);
    assert_eq!(matches[0].named_nodes["np"].label, "NP-SBJ");
    assert_eq!(matches[0].named_nodes["head"].ptb, "(NN fox)");
    assert_eq!(matches[1].named_nodes["np"].label, "NP");
    assert_eq!(matches[1].named_nodes["head"].ptb, "(NN dog)");

    let batch_matcher = TregexMatcher::compile_all(["VP <# VBD=verb", "PP <1 IN=prep"]).unwrap();
    let batch_res = batch_matcher
        .find_tree(doc.sentences()[0].constituency().unwrap())
        .unwrap();
    assert_eq!(batch_res.len(), 2);
    assert_eq!(batch_res[0][0].named_nodes["verb"].ptb, "(VBD jumped)");
    assert_eq!(batch_res[1][0].named_nodes["prep"].ptb, "(IN over)");

    // 2. Multi-rule TsurgeonScript rewriting and `# constituency` synchronization.
    let rules = vec![
        TsurgeonRuleSpec::new("DT=d", ["relabel d DET"]),
        TsurgeonRuleSpec::new("VP=vp !< RB", ["insert (RB swiftly) >-1 vp"]),
    ];
    let script = TsurgeonScript::compile_all_with_options(
        &rules,
        TsurgeonOptions::new().with_max_iterations(50),
    )
    .unwrap();
    let report = script.apply_doc(&mut doc).unwrap();
    assert_eq!(report.total_trees_processed, 1);
    assert_eq!(report.total_trees_changed, 1);
    assert_eq!(report.total_trees_removed, 0);

    let expected_ptb = "(ROOT (S (NP-SBJ (DET The) (JJ quick) (NN fox)) (VP (VBD jumped) (PP (IN over) (NP (DET the) (NN dog))) (RB swiftly)) (. .)))";
    assert_eq!(
        doc.sentences()[0].constituency().unwrap().to_ptb_string(),
        expected_ptb
    );

    // 3. Round-trip CoNLL-U text preserves synchronized `# constituency` comment and parses back cleanly.
    let conllu_out = CoNLL::doc2conll_text(&doc);
    assert!(conllu_out.contains(&format!("# constituency = {expected_ptb}")));
    let reparsed = CoNLL::conll2doc(&conllu_out).unwrap();
    assert_eq!(
        reparsed.sentences()[0]
            .constituency()
            .unwrap()
            .to_ptb_string(),
        expected_ptb
    );

    // Verify convenience surface through `stanza_resf::query::tsurgeon`.
    let tree = Tree::from_ptb_str("(ROOT (NP (DT the) (NN cat)))").unwrap();
    let out_trees = query::tsurgeon::process_trees(&[tree], &rules[..1]).unwrap();
    assert_eq!(
        out_trees[0].as_ref().unwrap().to_ptb_string(),
        "(ROOT (NP (DET the) (NN cat)))"
    );
}

#[test]
fn facade_e2e_ud_enhancer_level2_validation_and_semgrex_enhanced_chaining() {
    let basic_ud = "\
# sent_id = enh-1
# text = Paul likes coffee and Mary tea.
1\tPaul\tPaul\tPROPN\tNNP\tNumber=Sing\t2\tnsubj\t_\t_
2\tlikes\tlike\tVERB\tVBZ\tNumber=Sing|Tense=Pres\t0\troot\t_\t_
3\tcoffee\tcoffee\tNOUN\tNN\tNumber=Sing\t2\tobj\t_\t_
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t_\t_
5\tMary\tMary\tPROPN\tNNP\tNumber=Sing\t2\tconj\t_\t_
6\ttea\ttea\tNOUN\tNN\tNumber=Sing\t5\torphan\t_\tSpaceAfter=No
7\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

# sent_id = enh-2
# text = This is the car that I bought in Paris.
1\tThis\tthis\tPRON\tDT\tNumber=Sing\t4\tnsubj\t_\t_
2\tis\tbe\tAUX\tVBZ\tTense=Pres\t4\tcop\t_\t_
3\tthe\tthe\tDET\tDT\tDefinite=Def\t4\tdet\t_\t_
4\tcar\tcar\tNOUN\tNN\tNumber=Sing\t0\troot\t_\t_
5\tthat\tthat\tPRON\tWDT\tPronType=Rel\t7\tobj\t_\t_
6\tI\tI\tPRON\tPRP\tCase=Nom\t7\tnsubj\t_\t_
7\tbought\tbuy\tVERB\tVBD\tTense=Past\t4\tacl:relcl\t_\t_
8\tin\tin\tADP\tIN\t_\t9\tcase\t_\t_
9\tParis\tParis\tPROPN\tNNP\tNumber=Sing\t7\tobl\t_\tSpaceAfter=No
10\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

";
    let doc = CoNLL::conll2doc(basic_ud).unwrap();

    // 1. Enhance with UdEnhancer (`validate_after_enhance = true`) via root facade.
    let enhancer = UdEnhancer::with_options(
        UdEnhancerOptions::new()
            .with_language_rules(EnhancerLanguageRules::universal())
            .with_validate_after_enhance(true),
    )
    .unwrap();
    let enh_res = enhancer.enhance_doc(&doc).unwrap();
    assert_eq!(enh_res.changed_sentence_count(), 2);
    assert_eq!(enh_res.total_empty_nodes_created(), 1);

    let enhanced_doc = enh_res.document();
    let s1 = &enhanced_doc.sentences()[0];
    assert_eq!(s1.empty_words().len(), 1);
    assert_eq!(
        s1.empty_words()[0].id(),
        WordId::Empty { major: 2, minor: 1 }
    );

    // 2. Serialize to CoNLL-U and verify layer-2 Level 2 `check_enhanced_deps = true` with 0 errors.
    let conllu_out = CoNLL::doc2conll_text(enhanced_doc);
    let val_report = validate_conllu_str_with_options(
        &conllu_out,
        &ValidationOptions::new()
            .with_max_level(ValidationLevel::Level2)
            .with_check_enhanced_deps(true),
    );
    assert!(
        val_report.is_valid(),
        "expected 0 UD Level 2 validation errors after UdEnhancer, got: {:?}",
        val_report.issues()
    );

    // 3. Chain directly into SemgrexPattern (`@enhanced`) querying the newly generated Enhanced edges & Empty Node.
    let empty_node_query = SemgrexPattern::compile_with_options(
        "{word:likes}=orig >/conj:and/@enhanced=e ({is_empty:true}=elided >obj@enhanced {word:tea}=obj)",
        SemgrexOptions::new().with_graph_mode(GraphViewMode::Enhanced),
    )
    .unwrap();
    let s1_matches = empty_node_query.find_sentence(s1).unwrap();
    assert_eq!(s1_matches.len(), 1);
    assert_eq!(
        s1_matches[0].node("elided").unwrap().word_id(),
        WordId::Empty { major: 2, minor: 1 }
    );
    assert_eq!(s1_matches[0].edge("e").unwrap().reln(), "conj:and");
    assert_eq!(s1_matches[0].node("obj").unwrap().text(), "tea");

    let relcl_and_case_query = SemgrexPattern::compile_with_options(
        "{word:bought}=v >/obl:relobj/@enhanced {word:car}=ant >/obl:in/@enhanced {word:Paris}=loc",
        SemgrexOptions::new().with_graph_mode(GraphViewMode::Enhanced),
    )
    .unwrap();
    let s2_matches = relcl_and_case_query
        .find_sentence(&enhanced_doc.sentences()[1])
        .unwrap();
    assert_eq!(s2_matches.len(), 1);
    assert_eq!(s2_matches[0].node("ant").unwrap().text(), "car");
    assert_eq!(s2_matches[0].node("loc").unwrap().text(), "Paris");

    // Verify `stanza_resf::query::enhancer` convenience surface works seamlessly too.
    let en_enhanced = query::enhancer::process_doc(&doc, "en").unwrap();
    let en_s2_car = en_enhanced.sentences()[1]
        .words()
        .find(|w| w.id() == WordId::Single(4))
        .unwrap();
    assert_eq!(en_s2_car.deps(), Some("0:root|7:obj"));
}

#[test]
fn facade_query2_e501_e502_and_transactional_non_corruption() {
    // E501 parse rejections across Tregex, Tsurgeon, and UdEnhancer
    assert_eq!(
        TregexPattern::compile("/^(?!cat)/").unwrap_err().code(),
        "E501"
    );
    assert_eq!(
        TsurgeonPattern::compile("NP=n", ["move n >+1 n"])
            .unwrap_err()
            .code(),
        "E501"
    );
    assert_eq!(
        UdEnhancer::with_options(
            UdEnhancerOptions::new()
                .with_language("nonexistent-lang")
                .with_strict_language(true),
        )
        .unwrap_err()
        .code(),
        "E501"
    );

    // Tsurgeon E502 infinite loop guard preserves original Sentence and Tree untouched
    let conllu_tree = "\
# constituency = (ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps))))
1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_
2\tcat\tcat\tNOUN\tNN\t_\t3\tnsubj\t_\t_
3\tsleeps\tsleep\tVERB\tVBZ\t_\t0\troot\t_\t_

";
    let mut tree_doc = CoNLL::conll2doc(conllu_tree).unwrap();
    let orig_tree_doc = tree_doc.clone();
    let loop_rule = TsurgeonPattern::compile_with_options(
        "S=s << NP",
        ["insert (NP loop) >-1 s"],
        TsurgeonOptions::new().with_max_iterations(4),
    )
    .unwrap();
    assert_eq!(
        loop_rule.apply_doc(&mut tree_doc).unwrap_err().code(),
        "E502"
    );
    assert_eq!(tree_doc, orig_tree_doc);

    // UdEnhancer E502 on unparsed sentence preserves original Document untouched
    let unparsed = "\
# text = Unparsed tokens.
1\tUnparsed\tunparsed\tADJ\tJJ\t_\t_\t_\t_\t_
2\ttokens\ttoken\tNOUN\tNNS\t_\t_\t_\t_\t_

";
    let mut unparsed_doc = CoNLL::conll2doc(unparsed).unwrap();
    let orig_unparsed_doc = unparsed_doc.clone();
    assert_eq!(
        UdEnhancer::new()
            .enhance_doc_in_place(&mut unparsed_doc)
            .unwrap_err()
            .code(),
        "E502"
    );
    assert_eq!(unparsed_doc, orig_unparsed_doc);
}
