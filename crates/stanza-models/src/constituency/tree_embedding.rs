//! Constituency parse tree representation extractor (`TreeEmbedding`, `DQ-163`, `STOP-0` ruling 4).
//!
//! Mirrors `stanza/models/constituency/tree_embedding.py`: replays gold transitions through a
//! [`ConstituencyModel`] to extract word, transition, and constituent node representations,
//! supporting all four upstream configuration flags (`all_words`, `backprop`, `node_attn`,
//! `top_layer`) and canonical `query`/`key`/`value` node-attention parameter keys.

// DD:DQ-163 — Implements TreeEmbedding over ConstituencyModel with all_words, backprop, node_attn, and top_layer options.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_doc::Tree;
use stanza_infra::{Result, StanzaError};
use stanza_nn::{
    CharLm, Checkpoint, CheckpointValue, ComputeDevice, ContextualEmbedder, DeterministicRng,
    ExecutionMode, Linear, ParamScope, ParamStore, Pretrain, Tensor,
};

use crate::common::{ConfigReader, new_param_store};
use crate::constituency::model::ConstituencyModel;

/// Configuration for [`TreeEmbedding`] matching `tree_embedding.py::TreeEmbedding.config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TreeEmbeddingConfig {
    /// If `true`, builds a per-word key matrix across all word queue positions instead of
    /// only `[word_begin, word_end]`.
    pub all_words: bool,
    /// If `true`, propagates gradients into the underlying [`ConstituencyModel`] during training.
    pub backprop: bool,
    /// If `true`, attends over closed constituent node vectors using learned `query`/`key`/`value` projections.
    pub node_attn: bool,
    /// If `true`, reads `constituent_stack.output` (top layer); if `false`, reads the penultimate
    /// closed constituent (`constituents[-2]`, safely falling back to `last()` for 1-node trees).
    pub top_layer: bool,
}

impl TreeEmbeddingConfig {
    /// Creates a [`TreeEmbeddingConfig`] with all flags set to `false` (upstream defaults).
    pub const fn new() -> Self {
        Self {
            all_words: false,
            backprop: false,
            node_attn: false,
            top_layer: false,
        }
    }

    /// Exports this configuration into a checkpoint metadata map.
    pub(crate) fn to_checkpoint_map(self) -> BTreeMap<String, CheckpointValue> {
        let mut m = BTreeMap::new();
        m.insert(
            "all_words".to_string(),
            CheckpointValue::Bool(self.all_words),
        );
        m.insert("backprop".to_string(), CheckpointValue::Bool(self.backprop));
        m.insert(
            "node_attn".to_string(),
            CheckpointValue::Bool(self.node_attn),
        );
        m.insert(
            "top_layer".to_string(),
            CheckpointValue::Bool(self.top_layer),
        );
        m
    }

    /// Parses a [`TreeEmbeddingConfig`] from checkpoint metadata (accepting both short keys
    /// `"all_words"` and classifier-prefixed keys `"constituency_all_words"`).
    pub(crate) fn from_checkpoint_map(map: &BTreeMap<String, CheckpointValue>) -> Result<Self> {
        let reader = ConfigReader::new("tree_embedding", map);
        let all_words = reader
            .optional_bool("all_words")?
            .or(reader.optional_bool("constituency_all_words")?)
            .unwrap_or(false);
        let backprop = reader
            .optional_bool("backprop")?
            .or(reader.optional_bool("constituency_backprop")?)
            .unwrap_or(false);
        let node_attn = reader
            .optional_bool("node_attn")?
            .or(reader.optional_bool("constituency_node_attn")?)
            .unwrap_or(false);
        let top_layer = reader
            .optional_bool("top_layer")?
            .or(reader.optional_bool("constituency_top_layer")?)
            .unwrap_or(false);
        Ok(Self {
            all_words,
            backprop,
            node_attn,
            top_layer,
        })
    }
}

/// Structural tree representation extractor built atop [`ConstituencyModel`] (`Send + Sync`, `DQ-163`).
#[derive(Debug)]
pub struct TreeEmbedding {
    config: TreeEmbeddingConfig,
    parser: Arc<ConstituencyModel>,
    store: ParamStore,
    hidden_size: usize,
    output_size: usize,
    query: Option<Linear>,
    key: Option<Linear>,
    value: Option<Linear>,
}

impl TreeEmbedding {
    /// Creates a standalone [`TreeEmbedding`] wrapping `parser` with its own [`ParamStore`].
    pub fn new(
        parser: Arc<ConstituencyModel>,
        config: TreeEmbeddingConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let store = new_param_store(parser.device());
        Self::new_in_scope(&store.scope(""), store, parser, config, rng)
    }

    /// Creates a [`TreeEmbedding`] registering optional `query`/`key`/`value` projections
    /// under `scope` (used when embedded inside [`crate::sentiment::SentimentModel`]).
    pub(crate) fn new_in_scope(
        scope: &ParamScope,
        store: ParamStore,
        parser: Arc<ConstituencyModel>,
        config: TreeEmbeddingConfig,
        rng: &mut DeterministicRng,
    ) -> Result<Self> {
        let p_cfg = parser.config();
        let word_dim = p_cfg.hidden_size * p_cfg.num_tree_lstm_layers;
        let mut hidden_size = p_cfg.hidden_size + p_cfg.transition_hidden_size;
        if config.all_words {
            hidden_size += word_dim;
        } else {
            hidden_size += word_dim * 2;
        }

        let (query, key, value, output_size) = if config.node_attn {
            let q = Linear::new(
                &scope.push("query"),
                p_cfg.hidden_size,
                p_cfg.hidden_size,
                true,
                rng,
            )?;
            let k = Linear::new(
                &scope.push("key"),
                hidden_size,
                p_cfg.hidden_size,
                true,
                rng,
            )?;
            let v = Linear::new(
                &scope.push("value"),
                p_cfg.hidden_size,
                p_cfg.hidden_size,
                true,
                rng,
            )?;
            (Some(q), Some(k), Some(v), word_dim)
        } else {
            (None, None, None, hidden_size)
        };

        Ok(Self {
            config,
            parser,
            store,
            hidden_size,
            output_size,
            query,
            key,
            value,
        })
    }

    /// Returns the [`TreeEmbeddingConfig`].
    pub const fn config(&self) -> TreeEmbeddingConfig {
        self.config
    }

    /// Returns the underlying [`ConstituencyModel`].
    pub const fn parser(&self) -> &Arc<ConstituencyModel> {
        &self.parser
    }

    /// Returns the [`ParamStore`] holding optional node-attention projections.
    pub const fn param_store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns the pre-attention key vector dimension (`hidden_size`).
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Returns the per-position output vector dimension emitted by [`Self::embed_trees`].
    pub const fn output_size(&self) -> usize {
        self.output_size
    }

    /// Extracts one `[num_positions, output_size]` representation tensor for each input [`Tree`].
    ///
    /// Matches `stanza/models/constituency/tree_embedding.py::TreeEmbedding.embed_trees`:
    /// - When `config.all_words == false`: `num_positions = 1` using `[word_begin, word_end, trans_hx, const_hx]`.
    /// - When `config.all_words == true`: `num_positions = sentence_len + 2` stacking `[word_i, trans_hx, const_hx]`.
    /// - When `config.node_attn == true`: applies `softmax(Q K^T, dim=0)^T V` over closed constituent nodes.
    pub fn embed_trees(
        &self,
        trees: &[Tree],
        mode: ExecutionMode,
        rng: Option<&mut DeterministicRng>,
    ) -> Result<Vec<Tensor>> {
        if trees.is_empty() {
            return Ok(Vec::new());
        }
        let parser_mode = if self.config.backprop && mode == ExecutionMode::Train {
            ExecutionMode::Train
        } else {
            ExecutionMode::Eval
        };
        let parser_rng = if parser_mode == ExecutionMode::Train {
            rng
        } else {
            None
        };
        let analyzed = self.parser.analyze_trees(trees, parser_mode, parser_rng)?;

        let detach_if_needed = |t: Tensor| -> Tensor {
            if self.config.backprop && mode == ExecutionMode::Train {
                t
            } else {
                t.detach()
            }
        };

        let mut outputs = Vec::with_capacity(analyzed.len());
        for state in analyzed {
            let word_begin_hx = detach_if_needed(state.word_queue_hx[0].clone());
            // Upstream uses state.word_queue[state.word_position].hx; in our 1-indexed queue
            // with leading sentinel at 0, the end sentinel sits at `word_position + 1` and
            // the last word at `word_position`. Match upstream indexing safely within bounds.
            let end_idx = state
                .word_position
                .min(state.word_queue_hx.len().saturating_sub(1));
            let word_end_hx = detach_if_needed(state.word_queue_hx[end_idx].clone());
            let trans_hx = detach_if_needed(state.transition_output);

            let const_hx = if self.config.top_layer {
                detach_if_needed(state.constituent_output)
            } else if state.closed_constituents.len() >= 2 {
                let raw = &state.closed_constituents[state.closed_constituents.len() - 2];
                let last_row = raw.dims()[0] - 1;
                detach_if_needed(raw.narrow(0, last_row, 1)?.squeeze(0)?)
            } else if let Some(raw) = state.closed_constituents.last() {
                // STOP-0 ruling 4: safe fallback to last() for single-node trees.
                let last_row = raw.dims()[0] - 1;
                detach_if_needed(raw.narrow(0, last_row, 1)?.squeeze(0)?)
            } else {
                detach_if_needed(state.constituent_output)
            };

            let key_mat = if self.config.all_words {
                let mut rows = Vec::with_capacity(state.word_queue_hx.len());
                for w_hx in &state.word_queue_hx {
                    let w = detach_if_needed(w_hx.clone());
                    rows.push(Tensor::cat(&[&w, &trans_hx, &const_hx], 0)?);
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                Tensor::stack(&refs, 0)? // [N+2, hidden_size]
            } else {
                Tensor::cat(&[&word_begin_hx, &word_end_hx, &trans_hx, &const_hx], 0)?
                    .unsqueeze(0)? // [1, hidden_size]
            };

            if !self.config.node_attn {
                outputs.push(key_mat);
                continue;
            }

            let (Some(q_lin), Some(k_lin), Some(v_lin)) = (&self.query, &self.key, &self.value)
            else {
                return Err(StanzaError::model(
                    "tree_embedding",
                    "node_attn enabled but query/key/value linear layers are missing",
                ));
            };

            if state.closed_constituents.is_empty() {
                return Err(StanzaError::model(
                    "tree_embedding",
                    "node_attn requires at least one closed constituent node in the input tree",
                ));
            }
            let num_nodes = state.closed_constituents.len();
            let node_vecs: Vec<Tensor> = state
                .closed_constituents
                .iter()
                .map(|c| detach_if_needed(c.clone()))
                .collect();
            let node_refs: Vec<&Tensor> = node_vecs.iter().collect();
            let node_hx = Tensor::stack(&node_refs, 0)?; // [C, L_tree, H]

            let k_proj = k_lin.forward(&key_mat, mode)?; // [M, H]
            let q_proj = q_lin
                .forward(&node_hx, mode)?
                .reshape([num_nodes, self.output_size])?; // [C, L_tree*H]
            let v_proj = v_lin
                .forward(&node_hx, mode)?
                .reshape([num_nodes, self.output_size])?; // [C, L_tree*H]

            // When num_tree_lstm_layers == 1 (standard), q_proj is [C, H] and k_proj is [M, H].
            // For num_tree_lstm_layers > 1, broadcast/repeat k_proj along feature dim if needed.
            let k_aligned = if k_proj.dims()[1] == q_proj.dims()[1] {
                k_proj
            } else {
                let reps = q_proj.dims()[1] / k_proj.dims()[1];
                let copies: Vec<&Tensor> = std::iter::repeat_n(&k_proj, reps).collect();
                Tensor::cat(&copies, 1)?
            };
            let attn_logits = q_proj.matmul(&k_aligned.transpose(0, 1)?)?; // [C, M]
            let attn_weights = attn_logits.softmax(0)?; // [C, M]
            let attended = attn_weights.transpose(0, 1)?.matmul(&v_proj)?; // [M, output_size]
            outputs.push(attended);
        }

        Ok(outputs)
    }

    /// Exports `TreeEmbedding` metadata (including nested `constituency` metadata) and
    /// prefixed tensors (`tree_embedding.*` and `tree_embedding.constituency.*`) for
    /// embedding inside a classifier checkpoint.
    pub(crate) fn export_checkpoint_parts(
        &self,
    ) -> Result<(CheckpointValue, BTreeMap<String, Tensor>)> {
        let parser_ckpt = self.parser.to_checkpoint()?;
        let mut parser_meta = parser_ckpt.metadata.extras;
        parser_meta.insert(
            "config".to_string(),
            CheckpointValue::Map(parser_ckpt.metadata.config),
        );

        let mut te_meta = BTreeMap::new();
        te_meta.insert(
            "config".to_string(),
            CheckpointValue::Map(self.config.to_checkpoint_map()),
        );
        te_meta.insert(
            "constituency".to_string(),
            CheckpointValue::Map(parser_meta),
        );

        let mut tensors = BTreeMap::new();
        for (k, v) in self.store.export_tensors()? {
            if !k.starts_with("tree_embedding.") {
                tensors.insert(format!("tree_embedding.{k}"), v);
            } else {
                tensors.insert(k, v);
            }
        }
        for (k, v) in parser_ckpt.tensors {
            tensors.insert(format!("tree_embedding.constituency.{k}"), v);
        }
        Ok((CheckpointValue::Map(te_meta), tensors))
    }

    /// Reconstructs a [`TreeEmbedding`] embedded inside a classifier [`Checkpoint`]
    /// (supporting both canonical `safetensors` bundles and PyTorch `'params'` `.pt` layouts).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_embedded_checkpoint(
        ckpt: &Checkpoint,
        te_meta_map: &BTreeMap<String, CheckpointValue>,
        scope: &ParamScope,
        scope_prefix: &str,
        store: ParamStore,
        device: ComputeDevice,
        pretrain: Arc<Pretrain>,
        forward_charlm: Option<Arc<CharLm>>,
        backward_charlm: Option<Arc<CharLm>>,
        bert_embedder: Option<Arc<dyn ContextualEmbedder>>,
    ) -> Result<Self> {
        let te_cfg = match te_meta_map.get("config") {
            Some(CheckpointValue::Map(m)) => TreeEmbeddingConfig::from_checkpoint_map(m)?,
            _ => TreeEmbeddingConfig::new(),
        };
        let Some(CheckpointValue::Map(const_meta)) = te_meta_map.get("constituency") else {
            return Err(StanzaError::model(
                "tree_embedding",
                "embedded tree_embedding metadata missing 'constituency' sub-dictionary",
            ));
        };

        let parser_prefix = if ckpt
            .tensors
            .keys()
            .any(|k| k.starts_with("tree_embedding.constituency.model."))
        {
            "tree_embedding.constituency.model."
        } else {
            "tree_embedding.constituency."
        };
        let parser = ConstituencyModel::from_checkpoint_with_prefix(
            ckpt,
            parser_prefix,
            Some(const_meta),
            device,
            pretrain,
            forward_charlm,
            backward_charlm,
            bert_embedder,
            None,
        )?;

        let mut rng = DeterministicRng::from_u64(0);
        let te = Self::new_in_scope(scope, store, Arc::new(parser), te_cfg, &mut rng)?;

        // Load optional query/key/value weights if node_attn is enabled.
        if te_cfg.node_attn {
            let mut qkv_tensors = BTreeMap::new();
            let full_prefix = if scope_prefix.is_empty() {
                String::new()
            } else {
                format!("{scope_prefix}.")
            };
            for (k, v) in &ckpt.tensors {
                if let Some(rest) = k
                    .strip_prefix("tree_embedding.model.")
                    .or_else(|| k.strip_prefix("tree_embedding."))
                    && !rest.starts_with("constituency.")
                {
                    qkv_tensors.insert(format!("{full_prefix}{rest}"), v.clone());
                }
            }
            if !qkv_tensors.is_empty() {
                let _report = te.store.load_tensors(&qkv_tensors, false)?;
            }
        }
        Ok(te)
    }
}
