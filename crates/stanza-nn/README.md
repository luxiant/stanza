# stanza-resf-nn

Layer 5 pure-Rust neural network foundation for the [`stanza-resf`](https://github.com/luxiant/stanza) workspace: Candle-backed `Tensor` and `ParamStore`, non-executing `.pt` and canonical `safetensors` checkpoint I/O, RNN/CNN/Transformer/LoRA blocks, optimizers, `FoundationCache`, and golden-tensor parity checks.

Most users should depend on [`stanza-resf`](https://crates.io/crates/stanza-resf) directly unless they require only the low-level neural engine.

## Usage

```toml
[dependencies]
stanza-resf-nn = "1.0"
```

```rust
use stanza_resf_nn::{ComputeDevice, Tensor};

fn main() -> stanza_resf_infra::Result<()> {
    let device = ComputeDevice::cpu();
    let tensor = Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], vec![2, 2], &device)?;
    assert_eq!(tensor.dims(), vec![2, 2]);
    Ok(())
}
```

## Feature Flags

| Feature | Default | Effect |
| --- | --- | --- |
| `default` | Yes | CPU execution with pure-Rust `candle-core` and `candle-nn` |
| `cuda` | No | Enables `candle-core/cuda` and `candle-nn/cuda` |
| `metal` | No | Enables `candle-core/metal` and `candle-nn/metal` |

## Documentation & License

- API documentation: [docs.rs/stanza-resf-nn](https://docs.rs/stanza-resf-nn)
- Workspace repository: [github.com/luxiant/stanza](https://github.com/luxiant/stanza)
- Licensed under Apache-2.0. See [LICENSE](../../LICENSE) for details.
