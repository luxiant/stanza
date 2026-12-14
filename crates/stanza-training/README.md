# stanza-resf-training

Layer 8 pure-Rust training engine, corpus preprocessing, 11-task neural trainers, standard NLP evaluators (CoNLL-18, Evalb/Parseval, NER, MWT, Lemma, MorphSeg, CoNLL-2012 Coref, `ConfusionMatrix`), extended UD CoNLL-U Level 1–5 validation, and `.pt` to `safetensors` release tooling for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly rather than importing layer-8 training APIs separately.

## Usage

```toml
[dependencies]
stanza-resf-training = "1.0"
```

```rust
use stanza_resf_training::ConfusionMatrix;

fn main() -> stanza_resf_infra::Result<()> {
    let cm = ConfusionMatrix::from_pairs(&["NOUN", "VERB", "NOUN"], &["NOUN", "VERB", "VERB"])?;
    assert_eq!(cm.total(), 3);
    assert_eq!(cm.correct(), 2);
    Ok(())
}
```

## Feature Flags

| Feature | Default | Effect |
| --- | --- | --- |
| `default` | Yes | CPU training, evaluation, validation, and release tools |
| `cuda` | No | Forwards `stanza-resf-nn/cuda` and `stanza-resf-models/cuda` |
| `metal` | No | Forwards `stanza-resf-nn/metal` and `stanza-resf-models/metal` |

## Documentation & License

- API documentation: [docs.rs/stanza-resf-training](https://docs.rs/stanza-resf-training)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
