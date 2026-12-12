//! Local Hugging Face model directory config & weight loader (`DQ-150`, `STOP-0` ruling 7).
//!
//! Reads `config.json`, `tokenizer.json`, and `model.safetensors` / `pytorch_model.bin` / `.pt`
//! from a local directory without network access or external transformer crates.

// DD:DQ-150 — Loads local Hugging Face TransformerConfig, weights, and prefix remapping without external crates.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    Activation, CheckpointLoadOptions, ComputeDevice, DType, DeterministicRng, ParamStore, Tensor,
    TensorKeyMapper, TransformerConfig, TransformerEncoder, load_checkpoint,
};

/// Known Hugging Face architecture prefixes automatically stripped when mapping weights
/// onto [`TransformerEncoder`]'s canonical `embeddings.*` / `encoder.layer.*` parameter paths.
const HF_PREFIXES: [&str; 6] = [
    "bert.",
    "roberta.",
    "electra.",
    "camembert.",
    "xlm_roberta.",
    "model.",
];

/// Parsed metadata from a local Hugging Face `config.json`.
#[derive(Debug, Clone)]
pub(crate) struct HfModelSpec {
    pub(crate) model_type: String,
    pub(crate) config: TransformerConfig,
}

/// Parses a Hugging Face `config.json` file into a validated [`TransformerConfig`].
pub(crate) fn load_hf_config(config_path: &Path) -> Result<HfModelSpec> {
    let raw = fs::read_to_string(config_path).map_err(|err| {
        StanzaError::io(
            "read Hugging Face config.json",
            Some(config_path.to_path_buf()),
            err,
        )
    })?;
    parse_hf_config_str(&raw)
}

/// Parses a Hugging Face `config.json` string into a validated [`TransformerConfig`].
pub(crate) fn parse_hf_config_str(json_str: &str) -> Result<HfModelSpec> {
    let root: Value = serde_json::from_str(json_str).map_err(|err| {
        StanzaError::model(
            "subword",
            format!("corrupt Hugging Face config.json: {err}"),
        )
    })?;
    let obj = root.as_object().ok_or_else(|| {
        StanzaError::model(
            "subword",
            "Hugging Face config.json root must be a JSON object",
        )
    })?;

    let model_type = obj
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("bert")
        .to_lowercase();

    let vocab_size = req_usize(obj, "vocab_size")?;
    let hidden_size = req_usize(obj, "hidden_size")?;
    let num_hidden_layers = req_usize(obj, "num_hidden_layers")?;
    let num_attention_heads = req_usize(obj, "num_attention_heads")?;
    let intermediate_size = req_usize(obj, "intermediate_size")?;
    let max_position_embeddings = opt_usize(obj, "max_position_embeddings").unwrap_or(512);

    let default_type_vocab = if is_roberta_family(&model_type) { 1 } else { 2 };
    let type_vocab_size = opt_usize(obj, "type_vocab_size").unwrap_or(default_type_vocab);
    let layer_norm_eps = obj
        .get("layer_norm_eps")
        .and_then(Value::as_f64)
        .unwrap_or(1e-12);
    let hidden_dropout_prob = obj
        .get("hidden_dropout_prob")
        .and_then(Value::as_f64)
        .unwrap_or(0.1);
    let attention_probs_dropout_prob = obj
        .get("attention_probs_dropout_prob")
        .and_then(Value::as_f64)
        .unwrap_or(0.1);
    let pad_token_id = opt_usize(obj, "pad_token_id")
        .unwrap_or(if is_roberta_family(&model_type) { 1 } else { 0 });

    // RoBERTa / XLM-RoBERTa / CamemBERT offset position IDs by `pad_token_id + 1`.
    let position_offset = opt_usize(obj, "position_offset").unwrap_or_else(|| {
        if is_roberta_family(&model_type) {
            pad_token_id + 1
        } else {
            0
        }
    });

    let hidden_act = match obj
        .get("hidden_act")
        .and_then(Value::as_str)
        .unwrap_or("gelu")
    {
        "gelu" | "gelu_new" | "gelu_fast" | "quick_gelu" => Activation::Gelu,
        "relu" => Activation::Relu,
        "tanh" => Activation::Tanh,
        "silu" | "swish" => Activation::Silu,
        "sigmoid" => Activation::Sigmoid,
        other => {
            return Err(StanzaError::model(
                "subword",
                format!("unsupported Hugging Face hidden_act '{other}'"),
            ));
        }
    };

    let config = TransformerConfig::new(
        vocab_size,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        intermediate_size,
        max_position_embeddings,
    )
    .with_type_vocab_size(type_vocab_size)
    .with_layer_norm_eps(layer_norm_eps)
    .with_hidden_dropout_prob(hidden_dropout_prob)
    .with_attention_probs_dropout_prob(attention_probs_dropout_prob)
    .with_hidden_act(hidden_act)
    .with_pad_token_id(pad_token_id)
    .with_position_offset(position_offset);

    config.validate()?;
    Ok(HfModelSpec { model_type, config })
}

/// Locates the weights artifact (`model.safetensors`, `pytorch_model.bin`, or `pytorch_model.pt`)
/// inside a local Hugging Face directory.
pub(crate) fn locate_hf_weights_file(model_dir: &Path) -> Result<PathBuf> {
    let candidates = ["model.safetensors", "pytorch_model.bin", "pytorch_model.pt"];
    for name in candidates {
        let candidate = model_dir.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(StanzaError::model(
        "subword",
        format!(
            "no supported weights file (model.safetensors, pytorch_model.bin, or pytorch_model.pt) found in '{}'",
            model_dir.display()
        ),
    ))
}

/// Builds a fresh [`ParamStore`] and [`TransformerEncoder`] loaded from `model_dir`.
///
/// Strips known model-family prefixes (`bert.`, `roberta.`, `electra.`, etc.), maps legacy
/// `gamma`/`beta` LayerNorm names to `weight`/`bias`, and ignores non-encoder heads such as
/// `pooler.*`, `cls.*`, `lm_head.*`, and `embeddings.position_ids`.
pub(crate) fn load_hf_transformer_encoder(
    model_dir: &Path,
    device: &ComputeDevice,
) -> Result<(ParamStore, TransformerEncoder, HfModelSpec)> {
    let config_path = model_dir.join("config.json");
    let spec = load_hf_config(&config_path)?;
    let weights_path = locate_hf_weights_file(model_dir)?;

    let opts = CheckpointLoadOptions::new()
        .with_device(device.clone())
        .with_key_mapper(TensorKeyMapper::new());
    let ckpt = load_checkpoint(&weights_path, &opts)?;

    let store = ParamStore::new(device.clone(), DType::F32);
    let mut rng = DeterministicRng::from_u64(0);
    let encoder = TransformerEncoder::new(&store.scope(""), spec.config.clone(), &mut rng)?;

    let expected_names: BTreeMap<String, ()> =
        store.named_params()?.into_keys().map(|n| (n, ())).collect();

    let mut mapped_tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    for (raw_key, tensor) in ckpt.tensors {
        let norm_key = normalize_hf_weight_key(&raw_key, &spec.model_type);
        if expected_names.contains_key(&norm_key) {
            mapped_tensors.insert(norm_key, tensor);
        }
    }

    store.load_tensors(&mapped_tensors, true)?;
    Ok((store, encoder, spec))
}

/// Normalizes a Hugging Face checkpoint parameter key to match [`TransformerEncoder`] paths.
pub(crate) fn normalize_hf_weight_key(raw: &str, model_type: &str) -> String {
    let mut key = raw.to_string();
    let type_prefix = format!("{model_type}.");
    if let Some(rest) = key.strip_prefix(&type_prefix) {
        key = rest.to_string();
    } else {
        for pref in HF_PREFIXES {
            if let Some(rest) = key.strip_prefix(pref) {
                key = rest.to_string();
                break;
            }
        }
    }
    if let Some(stem) = key.strip_suffix(".gamma") {
        key = format!("{stem}.weight");
    } else if let Some(stem) = key.strip_suffix(".beta") {
        key = format!("{stem}.bias");
    }
    key
}

fn is_roberta_family(model_type: &str) -> bool {
    matches!(
        model_type,
        "roberta" | "xlm-roberta" | "xlm_roberta" | "camembert"
    )
}

fn req_usize(obj: &serde_json::Map<String, Value>, key: &str) -> Result<usize> {
    opt_usize(obj, key).ok_or_else(|| {
        StanzaError::model(
            "subword",
            format!("Hugging Face config.json missing required positive integer '{key}'"),
        )
    })
}

fn opt_usize(obj: &serde_json::Map<String, Value>, key: &str) -> Option<usize> {
    obj.get(key).and_then(Value::as_u64).map(|v| v as usize)
}
