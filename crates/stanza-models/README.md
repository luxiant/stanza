# stanza-resf-models

Layer 6 neural NLP models, pipeline processors, pure-Rust `HfSubwordTokenizer`, and the standard 11-processor registry (`default_registry`, `register_models`) for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly rather than importing layer-6 models separately.

## Usage

```toml
[dependencies]
stanza-resf-models = "1.0"
```

```rust
use stanza_resf_models::default_registry;

fn main() {
    let registry = default_registry();
    assert!(registry.contains("tokenize", None));
    assert!(registry.contains("depparse", None));
}
```

## Feature Flags

| Feature | Default | Effect |
| --- | --- | --- |
| `default` | Yes | CPU inference and training across all 11 standard tasks |
| `cuda` | No | Forwards `stanza-resf-nn/cuda` for NVIDIA GPU execution |
| `metal` | No | Forwards `stanza-resf-nn/metal` for Apple Silicon execution |

## Documentation & License

- API documentation: [docs.rs/stanza-resf-models](https://docs.rs/stanza-resf-models)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
