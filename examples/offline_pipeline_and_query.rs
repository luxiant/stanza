//! Offline example demonstrating CoNLL-U parsing, non-neural pipeline execution,
//! pure-Rust query and rewriting engines, and Universal Dependencies Level 2 validation.

use stanza_resf::pipeline::{IdentityLemmatizer, PretokenizedTokenizer};
use stanza_resf::{
    CoNLL, Pipeline, SemgrexPattern, SsurgeonPattern, TokensRegexPattern, Tree, TregexPattern,
    TsurgeonPattern, UdEnhancer, validate_conllu_str,
};

fn main() -> stanza_resf::Result<()> {
    let conllu = concat!(
        "# sent_id = example-1\n",
        "# text = Cats chase mice.\n",
        "1\tCats\tcat\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
        "2\tchase\tchase\tVERB\tVBP\tTense=Pres\t0\troot\t_\t_\n",
        "3\tmice\tmouse\tNOUN\tNNS\tNumber=Plur\t2\tobj\t_\tSpaceAfter=No\n",
        "4\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
    );

    // 1. Parse CoNLL-U and verify Level 1-2 UD compliance.
    let doc = CoNLL::conll2doc(conllu)?;
    let initial_report = validate_conllu_str(conllu);
    assert!(initial_report.is_valid());
    println!(
        "Parsed {} sentence(s); UD Level 2 valid = {}",
        doc.sentences().len(),
        initial_report.is_valid()
    );

    // 2. Run built-in non-neural processors (no model files or network required).
    let pipe = Pipeline::from_processors(
        "en",
        vec![
            Box::new(PretokenizedTokenizer::new()),
            Box::new(IdentityLemmatizer::new()),
        ],
    )?;
    let annotated = pipe.process("Cats chase mice")?;
    let lemmas: Vec<&str> = annotated.sentences()[0]
        .words()
        .filter_map(|w| w.lemma())
        .collect();
    assert_eq!(lemmas, vec!["Cats", "chase", "mice"]);
    println!("Non-neural pipeline lemmas: {:?}", lemmas);

    // 3. Query token sequences with TokensRegex and dependency graphs with Semgrex.
    let noun_matches = TokensRegexPattern::compile("[{upos:NOUN}]")?.find_doc(&doc)?;
    assert_eq!(noun_matches.total_matches(), 2);
    let svo_matches =
        SemgrexPattern::compile("{upos:VERB}=v >nsubj {upos:NOUN}=s >obj {upos:NOUN}=o")?
            .find_doc(&doc)?;
    assert_eq!(svo_matches.total_matches(), 1);
    println!(
        "TokensRegex noun matches: {}; Semgrex SVO matches: {}",
        noun_matches.total_matches(),
        svo_matches.total_matches()
    );

    // 4. Rewrite dependency annotations with Ssurgeon and generate enhanced UD DEPS.
    let ssurgeon = SsurgeonPattern::compile(
        "{upos:NOUN;lemma:cat}=subj",
        &["editNode -node subj -lemma feline"],
    )?;
    let rewritten = ssurgeon.apply_doc(&doc)?;
    let enhanced = UdEnhancer::for_language("en")?.enhance_doc(rewritten.document())?;
    let enhanced_conllu = CoNLL::doc2conll_text(enhanced.document());
    let enhanced_report = validate_conllu_str(&enhanced_conllu);
    assert!(enhanced_report.is_valid());
    println!(
        "Enhanced UD edges: {}; post-rewrite UD Level 2 valid = {}",
        enhanced.total_enhanced_edges(),
        enhanced_report.is_valid()
    );

    // 5. Match and rewrite a Penn Treebank constituency tree with Tregex and Tsurgeon.
    let tree = Tree::from_ptb_str("(ROOT (S (NP (NNS Cats)) (VP (VBP chase) (NP (NNS mice)))))")?;
    let np_matches = TregexPattern::compile("NP < NNS")?.find_tree(&tree)?;
    assert_eq!(np_matches.len(), 2);
    let tsurgeon = TsurgeonPattern::compile("NNS=tag", ["relabel tag NN"])?;
    let (updated_tree, tsurgeon_report) = tsurgeon.apply_tree(&tree)?;
    assert_eq!(tsurgeon_report.operations_applied, 2);
    if let Some(tree_out) = updated_tree {
        println!(
            "Tregex NP matches: {}; Tsurgeon rewritten tree: {}",
            np_matches.len(),
            tree_out.to_ptb_string()
        );
    }

    Ok(())
}
