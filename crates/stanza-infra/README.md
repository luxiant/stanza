# stanza-infra

Layer 1 foundational utilities for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace: unified `StanzaError` (`E001`–`E512`) and `Result`, processor constants, environment-aware cache path resolution, deterministic JSON/TOML helpers, and subscriber-free tracing diagnostics.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly rather than this lower-layer crate.

## Usage

```toml
[dependencies]
stanza-infra = "1.0"
```

```rust
use std::path::PathBuf;
use stanza_infra::paths::{ENV_RESOURCES_DIR, resolve_resources_dir};

fn main() -> stanza_infra::Result<()> {
    let dir = resolve_resources_dir(
        |key| (key == ENV_RESOURCES_DIR).then(|| "/tmp/stanza-models".to_string()),
        None,
    )?;
    assert_eq!(dir, PathBuf::from("/tmp/stanza-models"));
    Ok(())
}
```

## Documentation & License

- API documentation: [docs.rs/stanza-infra](https://docs.rs/stanza-infra)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
