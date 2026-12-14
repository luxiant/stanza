# stanza-resf-pipeline

Layer 4 `Send + Sync` `Processor` and `ProcessorFactory` traits, requirement graph ordering, explicit `ProcessorRegistry`, built-in non-neural processors, single-language `Pipeline`, and LRU-cached `MultilingualPipeline` for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly unless they are building custom pipeline orchestration without neural model crates.

## Usage

```toml
[dependencies]
stanza-resf-pipeline = "1.0"
```

```rust
use stanza_resf_pipeline::{IdentityLemmatizer, Pipeline, PretokenizedTokenizer};

fn main() -> stanza_resf_infra::Result<()> {
    let pipe = Pipeline::from_processors(
        "en",
        vec![
            Box::new(PretokenizedTokenizer::new()),
            Box::new(IdentityLemmatizer::new()),
        ],
    )?;
    let doc = pipe.process("Birds fly")?;
    assert_eq!(doc.sentences()[0].words().count(), 2);
    Ok(())
}
```

## Documentation & License

- API documentation: [docs.rs/stanza-resf-pipeline](https://docs.rs/stanza-resf-pipeline)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
