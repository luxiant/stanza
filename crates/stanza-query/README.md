# stanza-resf-query

Layer 7 pure-Rust pattern matching, graph and constituency-tree rewriting, and Universal Dependencies enhanced graph conversion (`TokensRegex`, `Semgrex`, `Ssurgeon`, `Tregex`, `Tsurgeon`, `UdEnhancer`) for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace, with zero Java CoreNLP dependency.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly unless they need only offline query and rewriting engines over `stanza-resf-doc`.

## Usage

```toml
[dependencies]
stanza-resf-query = "1.0"
stanza-resf-doc = "1.0"
```

```rust
use stanza_resf_doc::CoNLL;
use stanza_resf_query::SemgrexPattern;

fn main() -> stanza_resf_infra::Result<()> {
    let conllu = "1\tCats\tcat\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_\n";
    let doc = CoNLL::conll2doc(conllu)?;
    let pattern = SemgrexPattern::compile("{upos:VERB}=v >nsubj {upos:NOUN}=s")?;
    assert_eq!(pattern.find_doc(&doc)?.total_matches(), 1);
    Ok(())
}
```

## Documentation & License

- API documentation: [docs.rs/stanza-resf-query](https://docs.rs/stanza-resf-query)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
