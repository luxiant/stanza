# stanza-resf-doc

Layer 2 Universal Dependencies document hierarchy (`Document`, `Sentence`, `Token`, `Word`, `Span`, coreference chains), Penn Treebank constituency `Tree`, deterministic `Vocab` and `MultiVocab`, bidirectional CoNLL-U codec (`CoNLL`), and pure-Rust Level 1–2 validation for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly unless they need only document and CoNLL-U data structures.

## Usage

```toml
[dependencies]
stanza-resf-doc = "1.0"
```

```rust
use stanza_resf_doc::{CoNLL, validate_conllu_str};

fn main() -> stanza_resf_infra::Result<()> {
    let conllu = concat!(
        "# sent_id = 1\n",
        "# text = Dogs bark.\n",
        "1\tDogs\tdog\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n",
        "2\tbark\tbark\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No\n",
        "3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
    );
    let doc = CoNLL::conll2doc(conllu)?;
    assert_eq!(doc.sentences().len(), 1);
    assert!(validate_conllu_str(conllu).is_valid());
    Ok(())
}
```

## Documentation & License

- API documentation: [docs.rs/stanza-resf-doc](https://docs.rs/stanza-resf-doc)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
