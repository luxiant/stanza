//! Pure-Rust CoreNLP Tregex pattern query and Tsurgeon constituency tree rewriting engines.
//!
//! Operates directly on frozen 2-layer [`stanza_resf_doc::Tree`] and [`stanza_resf_doc::Sentence`]
//! structures without any JVM or CoreNLP runtime dependency.

// DD:DQ-186 — Adds layer-7 tsurgeon module depending strictly on layers 1 and 2 with zero new external crates.
// DD:DQ-187 — Exposes TregexPattern over preorder IndexedTree with CoreNLP operator and regex semantics.
// DD:DQ-188 — Exposes TregexOptions, TreeNodePath, TregexMatch, and TregexMatcher.
// DD:DQ-189 — Exposes TsurgeonOperation, TsurgeonRuleSpec, and Tsurgeon script/operation parsers.
// DD:DQ-190 — Guarantees iterative convergence rewriting, transactional safety, and # constituency synchronization.
// DD:DQ-191 — Provides compiled TsurgeonPattern/TsurgeonScript and process_trees/process_doc convenience APIs.
// DD:DQ-196 — Embeds offline Java CoreNLP v4.6.0 Tregex and Tsurgeon golden parity tests.

mod tree_index;
mod tregex_matcher;
mod tregex_parser;
mod tsurgeon_engine;
mod tsurgeon_parser;

pub use tregex_matcher::{
    DEFAULT_MAX_TREGEX_STEPS, TreeNodePath, TregexMatch, TregexMatcher, TregexOptions,
    TregexPattern,
};
pub use tsurgeon_engine::{
    DEFAULT_MAX_TSURGEON_ITERATIONS, TsurgeonDocResult, TsurgeonOptions, TsurgeonPattern,
    TsurgeonScript, TsurgeonTreeReport, process_doc, process_doc_with_options, process_trees,
    process_trees_with_options,
};
pub use tsurgeon_parser::{
    AuxiliaryTreeSpec, InsertSource, RelabelRegex, RelabelSpec, ReplaceTarget, TreeLocation,
    TreeLocationKind, TsurgeonOperation, TsurgeonRuleSpec, parse_tsurgeon_operation,
    parse_tsurgeon_script,
};

#[cfg(test)]
mod tests {
    use super::*;
    use stanza_resf_doc::{CoNLL, Tree};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_tsurgeon_and_tregex_types_are_send_and_sync() {
        assert_send_sync::<TregexOptions>();
        assert_send_sync::<TreeNodePath>();
        assert_send_sync::<TregexMatch>();
        assert_send_sync::<TregexPattern>();
        assert_send_sync::<TregexMatcher>();
        assert_send_sync::<TreeLocationKind>();
        assert_send_sync::<TreeLocation>();
        assert_send_sync::<RelabelRegex>();
        assert_send_sync::<RelabelSpec>();
        assert_send_sync::<AuxiliaryTreeSpec>();
        assert_send_sync::<ReplaceTarget>();
        assert_send_sync::<InsertSource>();
        assert_send_sync::<TsurgeonOperation>();
        assert_send_sync::<TsurgeonRuleSpec>();
        assert_send_sync::<TsurgeonOptions>();
        assert_send_sync::<TsurgeonTreeReport>();
        assert_send_sync::<TsurgeonDocResult>();
        assert_send_sync::<TsurgeonPattern>();
        assert_send_sync::<TsurgeonScript>();
    }

    /// Offline parity tests matching all 16 OpenJDK 21 + CoreNLP v4.6.0 reference Tregex goldens (`TR1`..`TR16`).
    #[test]
    fn tregex_corenlp_golden_parity_16_cases() {
        let t1 = Tree::from_ptb_str(
            "(ROOT (S (NP-SBJ (DT The) (JJ quick) (NNP Fox)) (VP (VBD jumped) (PP (IN over) (NP (DT the) (NN dog)))) (. .)))",
        )
        .unwrap();

        // TR1: `/regex/` uses substring find() semantics (matches both NNP and NN).
        let tr1 = TregexPattern::compile("/NN/=n")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        let tr1_ptbs: Vec<&str> = tr1.iter().map(|m| m.matched_node.ptb.as_str()).collect();
        assert_eq!(tr1_ptbs, vec!["(NNP Fox)", "(NN dog)"]);
        assert_eq!(tr1[0].named_nodes["n"].ptb, "(NNP Fox)");
        assert_eq!(tr1[1].named_nodes["n"].ptb, "(NN dog)");

        // TR2: Anchored `/^NN$/` matches only NN.
        let tr2 = TregexPattern::compile("/^NN$/=n")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr2.len(), 1);
        assert_eq!(tr2[0].matched_node.ptb, "(NN dog)");

        // TR3: `@NP` basic category matches both NP-SBJ and NP.
        let tr3 = TregexPattern::compile("@NP=np < DT=d")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr3.len(), 2);
        assert_eq!(tr3[0].named_nodes["np"].label, "NP-SBJ");
        assert_eq!(tr3[0].named_nodes["d"].ptb, "(DT The)");
        assert_eq!(tr3[1].named_nodes["np"].label, "NP");
        assert_eq!(tr3[1].named_nodes["d"].ptb, "(DT the)");

        // TR4: `<1` and `<-1` child positions.
        let tr4 = TregexPattern::compile("NP-SBJ=np <1 DT=first <-1 NNP=last")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr4.len(), 1);
        assert_eq!(tr4[0].named_nodes["first"].ptb, "(DT The)");
        assert_eq!(tr4[0].named_nodes["last"].ptb, "(NNP Fox)");

        // TR5: Sisters `$+` and `$++`.
        let tr5 = TregexPattern::compile("DT=d $+ JJ=next $++ NNP=right")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr5.len(), 1);
        assert_eq!(tr5[0].named_nodes["d"].ptb, "(DT The)");
        assert_eq!(tr5[0].named_nodes["next"].ptb, "(JJ quick)");
        assert_eq!(tr5[0].named_nodes["right"].ptb, "(NNP Fox)");

        // TR6: Precedence `..`.
        let tr6 = TregexPattern::compile("Fox .. dog")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr6.len(), 1);
        assert_eq!(tr6[0].matched_node.label, "Fox");

        // TR7: Immediate precedence `.`.
        let tr7 = TregexPattern::compile("quick . Fox")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr7.len(), 1);
        assert_eq!(tr7[0].matched_node.label, "quick");

        // TR8: Leftmost/rightmost descendants `<<,` and `<<-` (`find()` vs `dedup_by_match_node`).
        let tr8_all = TregexPattern::compile(r"S=s <<, The <<- /\./")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr8_all.len(), 2);
        let tr8_dedup = TregexPattern::compile_with_options(
            r"S=s <<, The <<- /\./",
            TregexOptions::new().with_dedup_by_match_node(true),
        )
        .unwrap()
        .find_tree(&t1)
        .unwrap();
        assert_eq!(tr8_dedup.len(), 1);
        assert_eq!(tr8_dedup[0].matched_node.label, "S");

        // TR9: `_ROOT_` and 1-based `<<<4` i-th leaf.
        let tr9 = TregexPattern::compile("_ROOT_ <<<4 jumped=v")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr9.len(), 1);
        assert_eq!(tr9[0].matched_node.label, "ROOT");
        assert_eq!(tr9[0].named_nodes["v"].label, "jumped");

        // TR10: CollinsHeadFinder immediate head `<#`.
        let tr10 = TregexPattern::compile("VP=vp <# VBD=h")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr10.len(), 1);
        assert_eq!(tr10[0].named_nodes["h"].ptb, "(VBD jumped)");

        // TR11: Unbroken category dominates `<+(NP)`.
        let t11 =
            Tree::from_ptb_str("(ROOT (S (NP (NP (NN a)) (PP (IN of) (NP (NN b))))))").unwrap();
        let tr11 = TregexPattern::compile("S <+(NP) NN=n")
            .unwrap()
            .find_tree(&t11)
            .unwrap();
        assert_eq!(tr11.len(), 1);
        assert_eq!(tr11[0].named_nodes["n"].ptb, "(NN a)");

        // TR12: Multi-relation `<... { ... }`.
        let tr12 = TregexPattern::compile("PP <... {IN=p ; NP=np }")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr12.len(), 1);
        assert_eq!(tr12[0].named_nodes["p"].ptb, "(IN over)");
        assert_eq!(tr12[0].named_nodes["np"].ptb, "(NP (DT the) (NN dog))");

        // TR13: Link `~w1=w2`.
        let t13 =
            Tree::from_ptb_str("(ROOT (S (NP (NN-1 cat)) (VP (VBD chased) (NP (NN-2 cat)))))")
                .unwrap();
        let tr13 = TregexPattern::compile("NP < (NN-1 < __=w1) .. (NP < (NN-2 < ~w1=w2))")
            .unwrap()
            .find_tree(&t13)
            .unwrap();
        assert_eq!(tr13.len(), 1);
        assert_eq!(tr13[0].named_nodes["w1"].label, "cat");
        assert_eq!(tr13[0].named_nodes["w2"].label, "cat");

        // TR14: Regex capture group `#1%form=word`.
        let t14 = Tree::from_ptb_str("(ROOT (NP (N-D tilfinningu$-tilfinning) (D-D $nni-hinn)))")
            .unwrap();
        let tr14 = TregexPattern::compile("/^(.+)-.+$/#1%form=word !< __")
            .unwrap()
            .find_tree(&t14)
            .unwrap();
        assert_eq!(tr14.len(), 2);
        assert_eq!(tr14[0].variables["form"], "tilfinningu$");
        assert_eq!(tr14[1].variables["form"], "$nni");

        // TR15: Exhaustive `find()` vs `dedup_by_match_node`.
        let t15 = Tree::from_ptb_str("(ROOT (NP (NN a) (NN b)))").unwrap();
        let tr15_all = TregexPattern::compile("NP < NN=n")
            .unwrap()
            .find_tree(&t15)
            .unwrap();
        assert_eq!(tr15_all.len(), 2);
        assert_eq!(tr15_all[0].named_nodes["n"].ptb, "(NN a)");
        assert_eq!(tr15_all[1].named_nodes["n"].ptb, "(NN b)");
        let tr15_dedup = TregexPattern::compile_with_options(
            "NP < NN=n",
            TregexOptions::new().with_dedup_by_match_node(true),
        )
        .unwrap()
        .find_tree(&t15)
        .unwrap();
        assert_eq!(tr15_dedup.len(), 1);

        // TR16: Negation `!<` and optional `?<`.
        let tr16 = TregexPattern::compile("@NP=np !< JJ ?< DT=det")
            .unwrap()
            .find_tree(&t1)
            .unwrap();
        assert_eq!(tr16.len(), 1);
        assert_eq!(tr16[0].named_nodes["np"].ptb, "(NP (DT the) (NN dog))");
        assert_eq!(tr16[0].named_nodes["det"].ptb, "(DT the)");
    }

    fn apply_single(tree_ptb: &str, tregex: &str, ops: &[&str]) -> Option<String> {
        let tree = Tree::from_ptb_str(tree_ptb).unwrap();
        let rule = TsurgeonPattern::compile(tregex, ops).unwrap();
        let (out, _) = rule.apply_tree(&tree).unwrap();
        out.map(|t| t.to_ptb_string())
    }

    /// Offline parity tests matching all 21 OpenJDK 21 + CoreNLP v4.6.0 reference Tsurgeon goldens
    /// (`TS1`..`TS19`) plus `delete` root `Ok(None)` fix and all 5 exception boundaries (`E1`..`E5`).
    #[test]
    fn tsurgeon_corenlp_golden_parity_21_cases_and_edge_bounds() {
        // TS1: relabel literal
        assert_eq!(
            apply_single(
                "(ROOT (SBARQ (WHNP (WP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))",
                "WP=wp",
                &["relabel wp WWWPPP"]
            )
            .as_deref(),
            Some("(ROOT (SBARQ (WHNP (WWWPPP Who)) (SQ (VP (VBZ sits) (PP (IN in) (NP (DT this) (NN seat))))) (. ?)))")
        );

        // TS2: relabel regex with `%{form}` captured variable
        assert_eq!(
            apply_single(
                "(ROOT (NP-OB1 (N-D tilfinningu$-tilfinning) (D-D $nni-hinn)))",
                "/^(.+)-.+$/#1%form=word !< __",
                &["relabel word /^.+$/%{form}/"]
            )
            .as_deref(),
            Some("(ROOT (NP-OB1 (N-D tilfinningu$) (D-D $nni)))")
        );

        // TS3: relabel concat two captured vars + prune
        assert_eq!(
            apply_single(
                "(ROOT (NP-OB1 (N-D tilfinningu$) (D-D $nni)))",
                "/^N-/ < /^([^$]+)[$]$/#1%noun=noun $+ (/^D-/ < /^[$]([^$]+)$/#1%det=det)",
                &["relabel noun /^.+$/%{noun}%{det}/", "prune det"]
            )
            .as_deref(),
            Some("(ROOT (NP-OB1 (N-D tilfinningunni)))")
        );

        // TS4: Arboretum move `$+`
        assert_eq!(
            apply_single(
                "(s (par (fcl (n s1_1) (vp (v-fin s1_2) (v-pcp2 s1_4)) (adv s1_3) (np (pron-poss s1_5) (n s1_6))) (pu s1_9)))",
                "s1_4 > (__=home > (__=parent $+ (__=move <<, s1_3 <<- s1_3)))",
                &["move move $+ home"]
            )
            .as_deref(),
            Some("(s (par (fcl (n s1_1) (vp (v-fin s1_2) (adv s1_3) (v-pcp2 s1_4)) (np (pron-poss s1_5) (n s1_6))) (pu s1_9)))")
        );

        // TS5: moveprune `$-`
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (DT the) (NN cat)) (VP (VBD sat) (ADVP (RB quietly)))))",
                "VBD=v $+ (ADVP < RB=adv)",
                &["moveprune adv $- v"]
            )
            .as_deref(),
            Some("(ROOT (S (NP (DT the) (NN cat)) (VP (VBD sat) (RB quietly))))")
        );

        // TS6: insert `>0` (prepend)
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (NN cat)) (VP (VBZ sleeps))))",
                "NP=np !< DT",
                &["insert (DT the) >0 np"]
            )
            .as_deref(),
            Some("(ROOT (S (NP (DT the) (NN cat)) (VP (VBZ sleeps))))")
        );

        // TS7: insert `>-1` (append)
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (NN cat)) (VP (VBZ sleeps))))",
                "VP=vp !< RB",
                &["insert (RB now) >-1 vp"]
            )
            .as_deref(),
            Some("(ROOT (S (NP (NN cat)) (VP (VBZ sleeps) (RB now))))")
        );

        // TS8: delete non-root
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (DT the) (JJ big) (NN cat)) (VP (VBZ sleeps))))",
                "JJ=j",
                &["delete j"]
            )
            .as_deref(),
            Some("(ROOT (S (NP (DT the) (NN cat)) (VP (VBZ sleeps))))")
        );

        // TS9: delete root returns Ok(None) (fixing Java DeleteNode NPE per STOP-0 2-A)
        assert_eq!(
            apply_single("(ROOT (NP (NN cat)))", "ROOT=r", &["delete r"]),
            None
        );

        // TS10: prune cascading non-root
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (DT the) (NN cat)) (ADVP (RB now))))",
                "RB=r",
                &["prune r"]
            )
            .as_deref(),
            Some("(ROOT (S (NP (DT the) (NN cat))))")
        );

        // TS11: prune cascading to root returns Ok(None)
        assert_eq!(
            apply_single("(ROOT (NP (NN cat)))", "NN=n", &["prune n"]),
            None
        );

        // TS12: excise non-root
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (NP (NNP Bank)) (PP (IN of) (NP (NNP America)))) (VP (VBD called))))",
                "NP <1 (NP << Bank) <2 PP=remove",
                &["excise remove remove"]
            )
            .as_deref(),
            Some("(ROOT (S (NP (NP (NNP Bank)) (IN of) (NP (NNP America))) (VP (VBD called))))")
        );

        // TS13: excise root with single child promotes child
        assert_eq!(
            apply_single("(ROOT (S (NN cat)))", "ROOT=r", &["excise r r"]).as_deref(),
            Some("(S (NN cat))")
        );

        // TS14: excise root with multiple children returns None
        assert_eq!(
            apply_single("(ROOT (NP (NN a)) (VP (VB b)))", "ROOT=r", &["excise r r"]),
            None
        );

        // TS15: replace with multiple trees
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (NN cat)) (VP (VBZ sleeps))))",
                "NN=n < cat",
                &["replace n (JJ happy) (NN feline)"]
            )
            .as_deref(),
            Some("(ROOT (S (NP (JJ happy) (NN feline)) (VP (VBZ sleeps))))")
        );

        // TS16: createSubtree with sibling range
        assert_eq!(
            apply_single(
                "(ROOT (NP (DT the) (JJ very) (JJ big) (NN cat)))",
                "NP < (JJ=a $+ JJ=b)",
                &["createSubtree ADJP a b"]
            )
            .as_deref(),
            Some("(ROOT (NP (DT the) (ADJP (JJ very) (JJ big)) (NN cat)))")
        );

        // TS17 / TS17b / TS17c: adjoin, adjoinH, adjoinF
        assert_eq!(
            apply_single("(A (B 1 2))", "B=b", &["adjoin (FOO (BAR@)) b"]).as_deref(),
            Some("(A (FOO (BAR 1 2)))")
        );
        assert_eq!(
            apply_single("(A (B 1 2))", "B=b !< BAR", &["adjoinH (FOO (BAR@)) b"]).as_deref(),
            Some("(A (B (BAR 1 2)))")
        );
        assert_eq!(
            apply_single("(A (B 1 2))", "B=b !> FOO", &["adjoinF (FOO (BAR@)) b"]).as_deref(),
            Some("(A (FOO (B 1 2)))")
        );

        // TS18: coindex respecting existing `-2` suffix -> allocates `-3`
        assert_eq!(
            apply_single(
                "(ROOT (S (NP-2 (PRP he)) (VP (VBD saw) (NP (NN x)) (NP (NN y)))))",
                "NP=a $+ NP=b",
                &["coindex a b"]
            )
            .as_deref(),
            Some("(ROOT (S (NP-2 (PRP he)) (VP (VBD saw) (NP-3 (NN x)) (NP-3 (NN y)))))")
        );

        // TS19: `if exists` with `[ ... ] [ ... ]` sequence
        assert_eq!(
            apply_single(
                "(ROOT (S (NP (DT the) (NN cat)) (VP (VBZ sleeps))))",
                "NP=np ?< DT=d",
                &["if exists d [relabel np NP-DEF] [relabel d DET]"]
            )
            .as_deref(),
            Some("(ROOT (S (NP-DEF (DET the) (NN cat)) (VP (VBZ sleeps))))")
        );

        // E3: replace root with single tree succeeds
        assert_eq!(
            apply_single(
                "(ROOT (NP (NN x)))",
                "ROOT=r",
                &["replace r (S (VP (VB go)))"]
            )
            .as_deref(),
            Some("(S (VP (VB go)))")
        );

        // E1, E2, E4, E5: structural violations return E502 without corrupting tree
        let illegal_cases = [
            (
                "(ROOT (NP (PP (IN of) (NP (NN x)))))",
                "NP=a < (PP < NP=b)",
                "move a >1 b",
            ),
            (
                "(ROOT (NP (NN x)))",
                "ROOT=r",
                "replace r (NP (NN a)) (NP (NN b))",
            ),
            (
                "(ROOT (NP (NN a)) (VP (VB b)))",
                "NN=a .. VB=b",
                "createSubtree X a b",
            ),
            ("(ROOT (NP (NN x)))", "ROOT=r", "insert (NP (NN y)) $+ r"),
        ];
        for (ptb, pat, op) in illegal_cases {
            let tree = Tree::from_ptb_str(ptb).unwrap();
            let rule = TsurgeonPattern::compile(pat, [op]).unwrap();
            let err = rule.apply_tree(&tree).unwrap_err();
            assert_eq!(err.code(), "E502", "expected E502 for op '{op}'");
        }
    }

    #[test]
    fn tsurgeon_parse_errors_and_rejected_constructs_return_e501() {
        let bad_tregex = [
            "",
            "NP !< (JJ=bad)",        // named node under negation
            "NP=a < NN=a",           // duplicate variable in same scope
            "NP < =missing",         // undeclared backreference
            "NP < ~missing",         // undeclared link
            "/^(?!Bill)/",           // lookaround rejected by linear-time regex
            r"/(\w+)\1/",            // backreference rejected
            "-hf CollinsHeadFinder", // Java CLI flag rejected
            "NP <0 NN",              // 0-index child rejected
        ];
        for pat in bad_tregex {
            let err = TregexPattern::compile(pat).unwrap_err();
            assert_eq!(err.code(), "E501", "expected E501 for tregex '{pat}'");
        }

        let bad_ops = [
            "",
            "unknownOp a",
            "move a >+1 b",         // non-canonical >+i rejected per STOP-0 2-A
            "move a >-0 b",         // invalid >-0
            "adjoin (FOO (BAR)) a", // missing foot `@`
            "adjoin (FOO (BAR@) (BAZ@)) a", // duplicate foot `@`
            "createSubtree (X (Y)) a", // multi-node createSubtree missing `@`
            "createSubtree X a b c", // >2 nodes for createSubtree
            "relabel a /unterminated",
            "relabel a /^(?!x)/y/", // lookaround in relabel regex
        ];
        for op in bad_ops {
            let err = parse_tsurgeon_operation(op).unwrap_err();
            assert_eq!(err.code(), "E501", "expected E501 for op '{op}'");
        }

        // Empty operations list in rule
        let empty_ops: [&str; 0] = [];
        let err = TsurgeonPattern::compile("NP=n", empty_ops).unwrap_err();
        assert_eq!(err.code(), "E501");
    }

    #[test]
    fn infinite_loop_max_iterations_e502_and_transactional_sentence_safety() {
        let conllu = "# sent_id = s1\n# text = The cat sleeps.\n# constituency = (ROOT (S (NP (DT The) (NN cat)) (VP (VBZ sleeps)) (. .)))\n1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_\n2\tcat\tcat\tNOUN\tNN\t_\t3\tnsubj\t_\t_\n3\tsleeps\tsleep\tVERB\tVBZ\t_\t0\troot\t_\tSpaceAfter=No\n4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_\n\n";
        let mut doc = CoNLL::conll2doc(conllu).unwrap();
        let orig_ptb = doc.sentences()[0].constituency().unwrap().to_ptb_string();

        // Self-retriggering insert without guard triggers max_iterations E502 and preserves doc.
        let loop_rule = TsurgeonPattern::compile_with_options(
            "S=s << NP",
            ["insert (NP foo) >-1 s"],
            TsurgeonOptions::new().with_max_iterations(5),
        )
        .unwrap();
        let err = loop_rule.apply_doc(&mut doc).unwrap_err();
        assert_eq!(err.code(), "E502");
        assert_eq!(
            doc.sentences()[0].constituency().unwrap().to_ptb_string(),
            orig_ptb
        );

        // Successful script updates both Tree and `# constituency` comment via Sentence::set_constituency.
        let script_text = "% Relabel DT to DET and append adverb\nDT=d\n\nrelabel d DET\n\nVP=vp !< RB\n\ninsert (RB quietly) >-1 vp\n";
        let script = TsurgeonScript::parse(script_text).unwrap();
        let report = script.apply_doc(&mut doc).unwrap();
        assert_eq!(report.total_trees_processed, 1);
        assert_eq!(report.total_trees_changed, 1);
        assert_eq!(report.total_trees_removed, 0);
        let expected_ptb =
            "(ROOT (S (NP (DET The) (NN cat)) (VP (VBZ sleeps) (RB quietly)) (. .)))";
        assert_eq!(
            doc.sentences()[0].constituency().unwrap().to_ptb_string(),
            expected_ptb
        );
        let serialized = CoNLL::doc2conll_text(&doc);
        assert!(serialized.contains(&format!("# constituency = {expected_ptb}")));

        // Backtracking max_steps guard E502 on TregexPattern.
        let tiny_steps = TregexPattern::compile_with_options(
            "__ << __ << __",
            TregexOptions::new().with_max_steps(3),
        )
        .unwrap();
        let step_err = tiny_steps.find_sentence(&doc.sentences()[0]).unwrap_err();
        assert_eq!(step_err.code(), "E502");
    }

    #[test]
    fn tregex_matcher_and_process_trees_convenience_surface() {
        let trees = vec![
            Tree::from_ptb_str("(ROOT (NP (DT the) (NN cat)))").unwrap(),
            Tree::from_ptb_str("(ROOT (NP (DT a) (NN dog)))").unwrap(),
        ];
        let matcher = TregexMatcher::compile_all(["DT=d", "NN=n"]).unwrap();
        let res = matcher.find_tree(&trees[0]).unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0][0].named_nodes["d"].ptb, "(DT the)");
        assert_eq!(res[1][0].named_nodes["n"].ptb, "(NN cat)");

        let rules = vec![TsurgeonRuleSpec::new("DT=d", ["relabel d DET"])];
        let rewritten = process_trees(&trees, &rules).unwrap();
        assert_eq!(
            rewritten[0].as_ref().unwrap().to_ptb_string(),
            "(ROOT (NP (DET the) (NN cat)))"
        );
        assert_eq!(
            rewritten[1].as_ref().unwrap().to_ptb_string(),
            "(ROOT (NP (DET a) (NN dog)))"
        );
    }

    #[test]
    fn extended_tregex_operators_and_tsurgeon_relabel_forms_and_root_removal() {
        // First Arboretum pattern from stanza/tests/server/test_tsurgeon.py using `=grandparent` backreference
        let arb_tree = "(s (par (fcl (n s1_1) (vp (v-fin s1_2) (v-pcp2 s1_4)) (adv s1_3) (np (pron-poss s1_5) (n s1_6))) (pu s1_9)))";
        assert_eq!(
            apply_single(
                arb_tree,
                "s1_4 > (__=home > (__=parent > __=grandparent)) . (s1_3 > (__=move > =grandparent))",
                &["move move $+ home"]
            )
            .as_deref(),
            Some("(s (par (fcl (n s1_1) (vp (v-fin s1_2) (adv s1_3) (v-pcp2 s1_4)) (np (pron-poss s1_5) (n s1_6))) (pu s1_9)))")
        );

        // Relabel with `$1` regex capture group, `={node}`, `|...|`, and `/FIXED/`
        assert_eq!(
            apply_single(
                "(ROOT (VP (VBD ran) (NP (NN home))))",
                "VBD=v $+ (NP < NN=n)",
                &[r"relabel v /^VB(.*)$/verb\/$1_={n}/"]
            )
            .as_deref(),
            Some("(ROOT (VP (verb/D_NN ran) (NP (NN home))))")
        );
        assert_eq!(
            apply_single("(ROOT (NN a))", "NN=n", &["relabel n |NN:SG|"]).as_deref(),
            Some("(ROOT (NN:SG a))")
        );
        assert_eq!(
            apply_single("(ROOT (NN a))", "NN=n", &[r"relabel n /N\/A/"]).as_deref(),
            Some("(ROOT (N/A a))")
        );

        // `if not exists` + auxiliary tree `=new` naming followed by `coindex`
        assert_eq!(
            apply_single(
                "(ROOT (NP (NN cat)))",
                "NP=np ?< DT=d",
                &["if not exists d [insert (DT=new the) >1 np] [coindex new np]"]
            )
            .as_deref(),
            Some("(ROOT (NP-1 (DT-1 the) (NN cat)))")
        );

        // Head relations (`<<#`, `>>#`, `>#`), unary (`<:`, `<<:`), disjunction (`|`), `<=`, `==`, `:`
        let tree =
            Tree::from_ptb_str("(ROOT (S (NP (DT the) (NN dog)) (VP (VBD barked))))").unwrap();
        let head_leaf = TregexPattern::compile("VP <<# barked=h")
            .unwrap()
            .find_tree(&tree)
            .unwrap();
        assert_eq!(head_leaf.len(), 1);
        assert_eq!(head_leaf[0].named_nodes["h"].label, "barked");

        let pipe_label = TregexPattern::compile("DT|VBD=x")
            .unwrap()
            .find_tree(&tree)
            .unwrap();
        assert_eq!(pipe_label.len(), 2);

        let root_disj = TregexPattern::compile("DT | VBD")
            .unwrap()
            .find_tree(&tree)
            .unwrap();
        assert_eq!(root_disj.len(), 2);

        let unary = TregexPattern::compile("VBD <: barked")
            .unwrap()
            .find_tree(&tree)
            .unwrap();
        assert_eq!(unary.len(), 1);

        // Non-dominating excise returns E502
        let bad_excise = TsurgeonPattern::compile("DT=a $+ NN=b", ["excise a b"]).unwrap();
        assert_eq!(bad_excise.apply_tree(&tree).unwrap_err().code(), "E502");

        // Root deletion on a Sentence clears `# constituency` cleanly via Sentence::set_constituency
        let conllu =
            "# constituency = (ROOT (NP (NN cat)))\n1\tcat\tcat\tNOUN\tNN\t_\t0\troot\t_\t_\n\n";
        let mut doc = CoNLL::conll2doc(conllu).unwrap();
        let report =
            process_doc(&mut doc, &[TsurgeonRuleSpec::new("ROOT=r", ["delete r"])]).unwrap();
        assert_eq!(report.total_trees_removed, 1);
        assert!(doc.sentences()[0].constituency().is_none());
        assert!(!CoNLL::doc2conll_text(&doc).contains("# constituency"));
    }

    #[test]
    fn remaining_branch1_and_branch2_edge_cases_are_verified() {
        let tree = Tree::from_ptb_str(
            "(ROOT (S (NP-SBJ (DT the) (JJ big) (NN cat)) (VP (VBD chased) (NP-OBJ (DT a) (NN mouse)))))",
        )
        .unwrap();

        // Exact literal match (NN must not match NNP/NNS)
        let nnp_tree = Tree::from_ptb_str("(ROOT (NP (NNP Alice) (NN cat)))").unwrap();
        let exact_nn = TregexPattern::compile("NN")
            .unwrap()
            .find_tree(&nnp_tree)
            .unwrap();
        assert_eq!(exact_nn.len(), 1);
        assert_eq!(exact_nn[0].matched_node.ptb, "(NN cat)");

        // `@~name` basic category link matches NP-SBJ with NP-OBJ
        let basic_link = TregexPattern::compile("@NP=a $++ @~a=b")
            .unwrap()
            .find_tree(&Tree::from_ptb_str("(ROOT (S (NP-SBJ (NN a)) (NP-OBJ (NN b))))").unwrap())
            .unwrap();
        assert_eq!(basic_link.len(), 1);
        assert_eq!(basic_link[0].named_nodes["a"].label, "NP-SBJ");
        assert_eq!(basic_link[0].named_nodes["b"].label, "NP-OBJ");

        // `>+`, `.+`, `,+`, `==`, `:`, `<=`, `$.`, `$..`, `$,`, `$,,`, `<` `, `>` `, `<<` `, `>>` `, `>#`, `>>#`, `<<<-1`
        let nested =
            Tree::from_ptb_str("(ROOT (S (NP (NP (NN a)) (NP (NN b))) (VP (VBD ran))))").unwrap();
        assert_eq!(
            TregexPattern::compile("NN >+(NP) S")
                .unwrap()
                .find_tree(&nested)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            TregexPattern::compile("DT .+(JJ) NN=n")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            TregexPattern::compile("NN ,+(JJ) DT=d")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            TregexPattern::compile("VP=v == VP <= VBD")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("DT : VBD")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            TregexPattern::compile("DT $. JJ $.. NN")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("NN $, JJ $,, DT")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("NP-SBJ <` NN")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("NN >` NP-SBJ")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("S <<` mouse")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("mouse >>` S")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("VBD ># VP")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            TregexPattern::compile("chased >># VP")
                .unwrap()
                .find_tree(&tree)
                .unwrap()
                .len(),
            1
        );
        let last_leaf = TregexPattern::compile("_ROOT_ <<<-1 __=last")
            .unwrap()
            .find_tree(&tree)
            .unwrap();
        assert_eq!(last_leaf[0].named_nodes["last"].label, "mouse");

        // Same `=name` is allowed across `|` disjunction branches
        let disj_reuse = TregexPattern::compile("(NP-SBJ < DT=x) | (VP < VBD=x)")
            .unwrap()
            .find_tree(&tree)
            .unwrap();
        assert_eq!(disj_reuse.len(), 2);

        // `#n%var` backtracking rollback: first NN (`a-x`) captures `prefix = "a"` then fails `$+ JJ`,
        // rolls back `prefix`, and second NN (`b-y`) succeeds with `prefix = "b"`.
        let bt_tree = Tree::from_ptb_str("(ROOT (NP (NN a-x) (NN b-y) (JJ good)))").unwrap();
        let bt =
            TregexPattern::compile("NP < (NN < /^([a-z])-[a-z]$/#1%prefix=w & $+ (JJ < good))")
                .unwrap()
                .find_tree(&bt_tree)
                .unwrap();
        assert_eq!(bt.len(), 1);
        assert_eq!(bt[0].variables["prefix"], "b");

        // Script parser `\%` escape preserves literal `%` while stripping unescaped `%` comments
        let script = parse_tsurgeon_script(
            "% header comment\nNN=n % inline comment\n\nrelabel n /100\\%/ % relabel to 100%\n",
        )
        .unwrap();
        assert_eq!(script.len(), 1);
        assert_eq!(script[0].tregex, "NN=n");
        assert_eq!(script[0].operations, vec!["relabel n /100%/"]);

        // Additional Branch 2 structural E502 guards: moveprune cycle, root `$-`, out-of-bounds `>i`, unbound node
        let extra_e502 = [
            (
                "(ROOT (NP (PP (IN of) (NP (NN x)))))",
                "NP=a < (PP < NP=b)",
                "moveprune a >1 b",
            ),
            ("(ROOT (NP (NN x)))", "ROOT=r", "insert (NP (NN y)) $- r"),
            ("(ROOT (NP (NN x)))", "NP=np", "insert (DT the) >9 np"),
            ("(ROOT (NP (NN x)))", "NP=np", "relabel ghost NEW"),
        ];
        for (ptb, pat, op) in extra_e502 {
            let t = Tree::from_ptb_str(ptb).unwrap();
            let rule = TsurgeonPattern::compile(pat, [op]).unwrap();
            assert_eq!(
                rule.apply_tree(&t).unwrap_err().code(),
                "E502",
                "expected E502 for '{op}'"
            );
        }
    }
}
