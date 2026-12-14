//! Top-level `stanza_resf::` facade end-to-end integration tests for layer-7 stage-1 (`query-1`).
//!
//! Exercises CoNLL-U parsing (with MWT, Enhanced UD `deps`, and empty nodes), TokensRegex,
//! Semgrex (Basic, Enhanced, and `SemgrexStats`), Ssurgeon multi-rule transactional rewriting
//! (with `validate_after_edit = true`), CoNLL-U Level 2 round-trip validation, `E501`/`E502`
//! error contracts, and compile-time `Send + Sync` static assertions strictly via `stanza_resf::`.

use stanza_resf::{
    CoNLL, GraphViewMode, SemgrexDocResult, SemgrexMatcher, SemgrexOptions, SemgrexPattern,
    SsurgeonDocResult, SsurgeonOptions, SsurgeonPattern, SsurgeonRuleSet, SsurgeonRuleSpec,
    TokenId, TokensRegexDocResult, TokensRegexMatcher, TokensRegexOptions, TokensRegexPattern,
    ValidationLevel, ValidationOptions, WordId, query, validate_conllu_str_with_options,
};

fn assert_send_sync<T: Send + Sync>() {}

const RICH_TWO_SENTENCE_CONLLU: &str = "\
# sent_id = 1
# text = Hers is easy to clean.
1\tHers\thers\tPRON\tPRP\tGender=Fem|Number=Sing|Person=3|Poss=Yes|PronType=Prs\t3\tnsubj\t3:nsubj\tstart_char=0|end_char=4|ner=O
2\tis\tbe\tAUX\tVBZ\tMood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin\t3\tcop\t3:cop\tstart_char=5|end_char=7|ner=O
3\teasy\teasy\tADJ\tJJ\tDegree=Pos\t0\troot\t0:root\tstart_char=8|end_char=12|ner=O
4\tto\tto\tPART\tTO\t_\t5\tmark\t5:mark\tstart_char=13|end_char=15|ner=O
5\tclean\tclean\tVERB\tVB\tVerbForm=Inf\t3\tcsubj\t3:csubj\tSpaceAfter=No|start_char=16|end_char=21|ner=O
6\t.\t.\tPUNCT\t.\t_\t5\tpunct\t5:punct\tSpaceAfter=No|start_char=21|end_char=22|ner=O

# sent_id = 2
# text = It's coffee and Bill tea.
1-2\tIt's\t_\t_\t_\t_\t_\t_\t_\tstart_char=23|end_char=27
1\tIt\tit\tPRON\tPRP\tNumber=Sing|Person=3\t3\tnsubj\t3:nsubj\t_
2\t's\tbe\tAUX\tVBZ\tTense=Pres\t3\tcop\t3:cop\t_
3\tcoffee\tcoffee\tNOUN\tNN\tNumber=Sing\t0\troot\t0:root\tstart_char=28|end_char=34|ner=FOOD
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t5.1:cc\tstart_char=35|end_char=38|ner=O
5\tBill\tBill\tPROPN\tNNP\tNumber=Sing\t3\tconj\t5.1:nsubj\tstart_char=39|end_char=43|ner=PERSON
5.1\tlikes\tlike\tVERB\tVBZ\tNumber=Sing|Person=3|Tense=Pres\t_\t_\t3:conj:and\tCopyOf=3
6\ttea\ttea\tNOUN\tNN\tNumber=Sing\t5\torphan\t5.1:obj\tSpaceAfter=No|start_char=44|end_char=47|ner=FOOD
7\t.\t.\tPUNCT\t.\t_\t3\tpunct\t3:punct\tSpaceAfter=No|start_char=47|end_char=48|ner=O
";

#[test]
fn facade_query1_fourteen_root_types_are_send_and_sync() {
    assert_send_sync::<TokensRegexPattern>();
    assert_send_sync::<TokensRegexMatcher>();
    assert_send_sync::<TokensRegexOptions>();
    assert_send_sync::<TokensRegexDocResult>();
    assert_send_sync::<GraphViewMode>();
    assert_send_sync::<SemgrexPattern>();
    assert_send_sync::<SemgrexMatcher>();
    assert_send_sync::<SemgrexOptions>();
    assert_send_sync::<SemgrexDocResult>();
    assert_send_sync::<SsurgeonPattern>();
    assert_send_sync::<SsurgeonRuleSet>();
    assert_send_sync::<SsurgeonRuleSpec>();
    assert_send_sync::<SsurgeonOptions>();
    assert_send_sync::<SsurgeonDocResult>();
}

#[test]
fn facade_e2e_conllu_tokensregex_semgrex_ssurgeon_and_level2_roundtrip() {
    let doc = CoNLL::conll2doc(RICH_TWO_SENTENCE_CONLLU).unwrap();
    assert_eq!(doc.sentences().len(), 2);

    // 1. TokensRegex single-pattern and multi-pattern matching via root & query:: surfaces.
    let single_tr = TokensRegexPattern::compile("[ner:FOOD]").unwrap();
    let tr_single_res = single_tr.find_doc(&doc).unwrap();
    assert_eq!(tr_single_res.matched_sentence_count(), 1);
    assert_eq!(tr_single_res.total_matches(), 2);
    assert_eq!(tr_single_res.sentences()[1].matches()[0].text(), "coffee");
    assert_eq!(tr_single_res.sentences()[1].matches()[1].text(), "tea");

    let tr_multi_res =
        query::tokensregex::process_doc(&doc, &["[cpos:PART] [cpos:VERB] /\\./", "[ner:PERSON]"])
            .unwrap();
    assert_eq!(tr_multi_res.matched_sentence_count(), 2);
    assert_eq!(tr_multi_res.sentences()[0].matches()[0].text(), "to clean.");
    assert_eq!(tr_multi_res.sentences()[1].matches()[0].text(), "Bill");

    // 2. Semgrex basic + enhanced + empty-node matching and SemgrexStats aggregation.
    let sem_matcher = SemgrexMatcher::compile_all_with_options(
        &[
            "{}=head >nsubj {} >csubj=bad {}",
            "{word:coffee}=c >/conj.*/@enhanced=e {}=elided",
            "{} !< {} <@enhanced {}",
        ],
        SemgrexOptions::new().with_graph_mode(GraphViewMode::Auto),
    )
    .unwrap();
    let sem_res = sem_matcher.process_doc(&doc).unwrap();
    assert_eq!(sem_res.stats().total_sentences(), 2);
    assert_eq!(sem_res.stats().matched_sentences(), 2);
    assert_eq!(sem_res.stats().per_pattern_matches(), &[1, 1, 1]);

    let enh_match = &sem_res.sentences()[1].patterns()[1].matches()[0];
    assert_eq!(
        enh_match.node("elided").unwrap().word_id(),
        WordId::Empty { major: 5, minor: 1 }
    );
    assert_eq!(enh_match.edge("e").unwrap().reln(), "conj:and");

    // 3. Ssurgeon multi-rule rewriting with UD Level 2 validation enabled.
    let rules = vec![
        SsurgeonRuleSpec::new(
            "{}=source >nsubj {} >csubj=bad {}",
            ["relabelNamedEdge -edge bad -reln advcl"],
        )
        .with_id("fix-csubj"),
        SsurgeonRuleSpec::new(
            "{word:coffee}=c !> {word:hot}",
            ["addDep -gov c -reln amod -word hot -lemma hot -cpos ADJ -pos JJ -position -c -after \" \""],
        )
        .with_id("insert-hot"),
    ];
    let rule_set = SsurgeonRuleSet::compile_all_with_options(
        &rules,
        SsurgeonOptions::new()
            .with_graph_mode(GraphViewMode::Basic)
            .with_validate_after_edit(true),
    )
    .unwrap();
    let ssurg_res = rule_set.apply_doc(&doc).unwrap();
    assert_eq!(ssurg_res.changed_sentence_count(), 2);
    assert_eq!(ssurg_res.total_edits_applied(), 2);

    let rewritten = ssurg_res.document();
    // Sentence 1: csubj -> advcl
    let s1_words: Vec<_> = rewritten.sentences()[0].words().collect();
    assert_eq!(s1_words[4].deprel(), Some("advcl"));
    // Sentence 2: MWT 1-2 preserved, "hot" inserted at 3 before "coffee" (now 4), empty word preserved
    assert_eq!(
        rewritten.sentences()[1].tokens()[0].id(),
        TokenId::Range { start: 1, end: 2 }
    );
    let s2_words: Vec<_> = rewritten.sentences()[1].words().collect();
    assert_eq!(s2_words[2].text(), "hot");
    assert_eq!(s2_words[2].head(), Some(4));
    assert_eq!(s2_words[3].text(), "coffee");
    assert_eq!(rewritten.sentences()[1].empty_words().len(), 1);
    assert!(
        rewritten.sentences()[1]
            .comments()
            .iter()
            .any(|c| c == "# text = It's hot coffee and Bill tea.")
    );

    // 4. CoNLL-U serialization round-trip and UD Level 2 validation (0 errors).
    let conllu_out = CoNLL::doc2conll_text(rewritten);
    let val_opts = ValidationOptions::new().with_max_level(ValidationLevel::Level2);
    let report = validate_conllu_str_with_options(&conllu_out, &val_opts);
    assert!(
        report.is_valid(),
        "expected 0 UD Level 2 validation errors after Ssurgeon rewrite, got: {:?}",
        report.issues()
    );
}

#[test]
fn facade_error_codes_e501_and_e502_and_transactional_safety() {
    let basic_only = "\
# text = Unban Mox Opal!
1\tUnban\tunban\tVERB\tVB\t_\t0\troot\t_\t_
2\tMox\tMox\tPROPN\tNNP\t_\t3\tcompound\t_\t_
3\tOpal\tOpal\tPROPN\tNNP\t_\t1\tobj\t_\tSpaceAfter=No
4\t!\t!\tPUNCT\t.\t_\t1\tpunct\t_\t_
";
    let doc = CoNLL::conll2doc(basic_only).unwrap();

    // E501 parse errors across all three engines
    let err_tr = TokensRegexPattern::compile("[word:/^(?!Opal).*$/]").unwrap_err();
    assert_eq!(err_tr.code(), "E501");
    let err_sg = SemgrexPattern::compile("{} @ {}").unwrap_err();
    assert_eq!(err_sg.code(), "E501");
    let err_ss = SsurgeonPattern::compile("{}=w", &["lemmatize -node w"]).unwrap_err();
    assert_eq!(err_ss.code(), "E501");

    // E502 runtime errors across all three engines
    let err_tr_steps = TokensRegexPattern::compile_with_options(
        "([]* []* []* []* []*) [word:MISSING]",
        TokensRegexOptions::new().with_max_steps(50),
    )
    .unwrap()
    .find_doc(&doc)
    .unwrap_err();
    assert_eq!(err_tr_steps.code(), "E502");

    let err_sg_enh = query::semgrex::process_doc(&doc, &["{} <@enhanced {}"]).unwrap_err();
    assert_eq!(err_sg_enh.code(), "E502");

    let mut sent_copy = doc.sentences()[0].clone();
    let original_copy = sent_copy.clone();
    let bomb = SsurgeonPattern::compile_with_options(
        "{word:Opal}=o",
        &["addDep -gov o -reln amod -word shiny -position -o"],
        SsurgeonOptions::new().with_max_iterations(3),
    )
    .unwrap();
    let err_ss_iter = bomb.apply_sentence_in_place(&mut sent_copy).unwrap_err();
    assert_eq!(err_ss_iter.code(), "E502");
    assert_eq!(sent_copy, original_copy);
}
