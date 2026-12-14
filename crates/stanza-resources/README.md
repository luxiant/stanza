# stanza-resources

Layer 3 resource configuration, `resources_<ver>.json` manifest validation, language alias catalog, path-guarded local cache, streaming MD5 verification, two-phase safe ZIP extraction, and atomic model downloading for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly unless they require only resource management and downloading.

## Usage

```toml
[dependencies]
stanza-resources = "1.0"
```

```rust
use stanza_resources::{ResourceManifest, canonicalize_lang};

fn main() -> stanza_infra::Result<()> {
    assert_eq!(canonicalize_lang("English").as_deref(), Some("en"));
    let manifest = ResourceManifest::new(
        "https://example.com/{resources_version}/{lang}/{filename}",
    )?;
    manifest.validate()?;
    Ok(())
}
```

## Documentation & License

- API documentation: [docs.rs/stanza-resources](https://docs.rs/stanza-resources)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
