//! Ssurgeon command-line edit parser and multi-rule text script parser.

// DD:DQ-180 — Parses all 18 pure-Rust Ssurgeon edit commands case-insensitively and rejects lemmatize, illegal flags, and unknown edges with E501.
// DD:DQ-185 — Enforces known_edges validation on removeNamedEdge and implements parse_ssurgeon_edits multi-rule block scripts.

use std::collections::{BTreeMap, BTreeSet};

use stanza_resf_infra::{Result, StanzaError};

use crate::attr::{AttrKey, parse_feats_map};
use crate::matcher::{RegexFlags, StringMatcher};

use super::SsurgeonRuleSpec;
use super::edit::{AddNodePrototype, AddPosition, SplitPiece, SsurgeonEdit};

const ENGINE_NAME: &str = "ssurgeon";

/// Parses a Stanza `ssurgeon.py`-style multi-rule text script into [`SsurgeonRuleSpec`] items.
///
/// Blocks are separated by one or more blank lines (`\n\n+`). Leading `#` comment lines are
/// collected into `notes`; the first non-comment line is the Semgrex pattern and all
/// remaining lines in the block are Ssurgeon edit commands.
pub fn parse_ssurgeon_edits(script: &str) -> Result<Vec<SsurgeonRuleSpec>> {
    let trimmed = script.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    let mut rules = Vec::new();
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in trimmed.lines() {
        if line.trim().is_empty() {
            if !current.is_empty() {
                blocks.push(std::mem::take(&mut current));
            }
        } else {
            current.push(line);
        }
    }
    if !current.is_empty() {
        blocks.push(current);
    }

    for (idx, block) in blocks.into_iter().enumerate() {
        let mut comments = Vec::new();
        let mut code_lines = Vec::new();
        for line in block {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix('#') {
                comments.push(rest.trim().to_string());
            } else if !t.is_empty() {
                code_lines.push(t.to_string());
            }
        }
        if code_lines.is_empty() {
            continue;
        }
        if code_lines.len() < 2 {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(idx + 1),
                format!(
                    "Ssurgeon rule block {} has a Semgrex pattern without any edit operations",
                    idx + 1
                ),
            ));
        }
        let semgrex_pattern = code_lines[0].clone();
        let edits = code_lines[1..].to_vec();
        let notes = if comments.is_empty() {
            None
        } else {
            Some(comments.join(" "))
        };
        let mut spec = SsurgeonRuleSpec::new(semgrex_pattern, edits)
            .with_id(format!("{}", idx + 1))
            .with_language("UniversalEnglish");
        if let Some(n) = notes {
            spec = spec.with_notes(n);
        }
        rules.push(spec);
    }

    Ok(rules)
}

/// Parses a single Ssurgeon edit command line, validating against `known_edges` and
/// registering any newly named edges produced by `addEdge` or `splitWord`.
pub(crate) fn parse_edit_line(
    edit_line: &str,
    known_edges: &mut BTreeSet<String>,
) -> Result<SsurgeonEdit> {
    let trimmed = edit_line.trim();
    if trimmed.is_empty() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(1),
            "Ssurgeon edit line must not be empty",
        ));
    }

    let tokens = tokenize_args(trimmed)?;
    let (cmd_raw, cmd_pos) = tokens.first().ok_or_else(|| {
        StanzaError::query_parse(ENGINE_NAME, Some(1), "Ssurgeon edit line must not be empty")
    })?;
    let cmd = cmd_raw.to_ascii_lowercase();
    let rest = &tokens[1..];

    // Special positional / zero-arg commands.
    if cmd == "setroots" {
        if rest.is_empty() {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(*cmd_pos),
                "setRoots requires at least one named node argument",
            ));
        }
        let nodes = rest.iter().map(|(s, _)| s.clone()).collect();
        return Ok(SsurgeonEdit::SetRoots { nodes });
    }
    if cmd == "killnonrooted" || cmd == "killnonrootednodes" {
        if !rest.is_empty() {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(rest[0].1),
                "killNonRooted does not take arguments",
            ));
        }
        return Ok(SsurgeonEdit::KillNonRootedNodes);
    }
    if cmd == "reindexgraph" {
        if !rest.is_empty() {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(rest[0].1),
                "reindexGraph does not take arguments",
            ));
        }
        return Ok(SsurgeonEdit::ReindexGraph);
    }
    if cmd == "lemmatize" {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(*cmd_pos),
            "Ssurgeon 'lemmatize' requires an external morphological analyzer and is not supported in layer-7 stanza-resf-query",
        ));
    }

    let args = parse_flag_pairs(rest)?;

    match cmd.as_str() {
        "addedge" => {
            let gov = args.gov.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "addEdge requires -gov")
            })?;
            let dep = args.dep.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "addEdge requires -dep")
            })?;
            let reln = args.reln.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "addEdge requires -reln")
            })?;
            if let Some(ref e) = args.edge {
                known_edges.insert(e.clone());
            }
            Ok(SsurgeonEdit::AddEdge {
                gov,
                dep,
                reln,
                weight: args.weight,
                edge_name: args.edge,
            })
        }
        "removeedge" => {
            if args.gov.is_none() && args.dep.is_none() && args.reln.is_none() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "removeEdge requires at least one of -gov, -dep, or -reln",
                ));
            }
            Ok(SsurgeonEdit::RemoveEdge {
                gov: args.gov,
                dep: args.dep,
                reln: args.reln,
            })
        }
        "removenamededge" => {
            let edge = args.edge.ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "removeNamedEdge requires -edge",
                )
            })?;
            if !known_edges.contains(&edge) {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "removeNamedEdge references unknown edge '{edge}' not declared in Semgrex pattern"
                    ),
                ));
            }
            Ok(SsurgeonEdit::RemoveNamedEdge { edge })
        }
        "relabelnamededge" => {
            let edge = args.edge.ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "relabelNamedEdge requires -edge",
                )
            })?;
            if !known_edges.contains(&edge) {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "relabelNamedEdge references unknown edge '{edge}' not declared in Semgrex pattern"
                    ),
                ));
            }
            let reln = args.reln.ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "relabelNamedEdge requires -reln",
                )
            })?;
            Ok(SsurgeonEdit::RelabelNamedEdge { edge, reln })
        }
        "reattachnamededge" => {
            let edge = args.edge.ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "reattachNamedEdge requires -edge",
                )
            })?;
            if !known_edges.contains(&edge) {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "reattachNamedEdge references unknown edge '{edge}' not declared in Semgrex pattern"
                    ),
                ));
            }
            if args.gov.is_none() && args.dep.is_none() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "reattachNamedEdge requires at least one of -gov or -dep",
                ));
            }
            Ok(SsurgeonEdit::ReattachNamedEdge {
                edge,
                gov: args.gov,
                dep: args.dep,
            })
        }
        "killallincomingedges" => {
            if args.nodes.len() != 1 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "killAllIncomingEdges requires exactly one -node (got {})",
                        args.nodes.len()
                    ),
                ));
            }
            Ok(SsurgeonEdit::KillAllIncomingEdges {
                node: args.nodes[0].clone(),
            })
        }
        "editnode" => {
            if args.nodes.len() != 1 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "editNode requires exactly one -node (got {})",
                        args.nodes.len()
                    ),
                ));
            }
            check_illegal_node_attrs(&args.annotations, *cmd_pos)?;
            for rem in &args.remove {
                if AttrKey::parse(rem).is_none() {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(*cmd_pos),
                        format!("unknown attribute '{rem}' in editNode -remove"),
                    ));
                }
            }
            if args.annotations.is_empty()
                && args.update_morpho_features.is_empty()
                && args.remove.is_empty()
                && args.remove_morpho_features.is_empty()
            {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "editNode requires at least one attribute update, removal, or morpho feature edit",
                ));
            }
            Ok(SsurgeonEdit::EditNode {
                node: args.nodes[0].clone(),
                attributes: args.annotations,
                update_morpho_features: args.update_morpho_features,
                remove_attributes: args.remove,
                remove_morpho_features: args.remove_morpho_features,
            })
        }
        "adddep" => {
            let gov = args.gov.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "addDep requires -gov")
            })?;
            let reln = args.reln.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "addDep requires -reln")
            })?;
            check_illegal_node_attrs(&args.annotations, *cmd_pos)?;
            let position = parse_add_position(args.position.as_deref(), *cmd_pos)?;
            Ok(SsurgeonEdit::AddDep {
                gov,
                reln,
                position,
                attributes: args.annotations,
                weight: args.weight,
            })
        }
        "addnode" => {
            let raw_proto = args.node_string.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "addNode requires -nodearg")
            })?;
            let name = args.name.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "addNode requires -name")
            })?;
            let prototype = parse_add_node_prototype(&raw_proto, *cmd_pos)?;
            Ok(SsurgeonEdit::AddNode { prototype, name })
        }
        "delete" => {
            if args.nodes.len() != 1 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "delete requires exactly one -node (got {})",
                        args.nodes.len()
                    ),
                ));
            }
            Ok(SsurgeonEdit::DeleteGraphFromNode {
                node: args.nodes[0].clone(),
            })
        }
        "deleteleaf" => {
            if args.nodes.len() != 1 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "deleteLeaf requires exactly one -node (got {})",
                        args.nodes.len()
                    ),
                ));
            }
            Ok(SsurgeonEdit::DeleteLeaf {
                node: args.nodes[0].clone(),
            })
        }
        "combinemwt" => {
            if args.nodes.len() < 2 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "combineMWT requires at least 2 -node arguments (got {})",
                        args.nodes.len()
                    ),
                ));
            }
            let word = args.annotations.get("word").cloned();
            Ok(SsurgeonEdit::CombineMwt {
                nodes: args.nodes,
                word,
            })
        }
        "mergenodes" => {
            if args.nodes.len() < 2 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "mergeNodes requires at least 2 -node arguments (got {})",
                        args.nodes.len()
                    ),
                ));
            }
            check_illegal_node_attrs(&args.annotations, *cmd_pos)?;
            Ok(SsurgeonEdit::MergeNodes {
                nodes: args.nodes,
                attributes: args.annotations,
            })
        }
        "setphrasehead" => {
            if args.nodes.len() < 2 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "setPhraseHead requires at least 2 -node arguments",
                ));
            }
            let head_index = args.head_index.ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "setPhraseHead requires -headIndex",
                )
            })?;
            if head_index >= args.nodes.len() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "setPhraseHead -headIndex {head_index} is out of bounds for {} nodes",
                        args.nodes.len()
                    ),
                ));
            }
            let reln = args.reln.ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "setPhraseHead requires -reln",
                )
            })?;
            Ok(SsurgeonEdit::SetPhraseHead {
                nodes: args.nodes,
                head_index,
                reln,
                weight: args.weight,
            })
        }
        "splitword" => {
            if args.nodes.len() != 1 {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "splitWord requires exactly one -node (got {})",
                        args.nodes.len()
                    ),
                ));
            }
            let reln = args.reln.ok_or_else(|| {
                StanzaError::query_parse(ENGINE_NAME, Some(*cmd_pos), "splitWord requires -reln")
            })?;
            let head_index = args.head_index.ok_or_else(|| {
                StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "splitWord requires -headIndex",
                )
            })?;
            if !args.regex.is_empty() && !args.exact.is_empty() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "splitWord cannot combine -regex and -exact",
                ));
            }
            let pieces = if !args.regex.is_empty() {
                if args.regex.len() < 2 {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(*cmd_pos),
                        "splitWord requires at least two -regex arguments",
                    ));
                }
                let mut compiled = Vec::with_capacity(args.regex.len());
                for (pat, pos) in &args.regex {
                    let matcher =
                        StringMatcher::regex(ENGINE_NAME, pat, RegexFlags::new(), Some(*pos))?;
                    compiled.push(SplitPiece::Regex {
                        source: pat.clone(),
                        matcher,
                    });
                }
                compiled
            } else if args.exact.len() >= 2 {
                args.exact
                    .iter()
                    .map(|(s, _)| SplitPiece::Exact(s.clone()))
                    .collect()
            } else {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    "splitWord requires at least two -exact or -regex arguments",
                ));
            };
            if head_index >= pieces.len() {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!(
                        "splitWord -headIndex {head_index} is out of bounds for {} pieces",
                        pieces.len()
                    ),
                ));
            }
            let names =
                parse_indexed_bindings(args.name.as_deref(), pieces.len(), "name", *cmd_pos)?;
            let edge_names =
                parse_indexed_bindings(args.edge.as_deref(), pieces.len(), "edge", *cmd_pos)?;
            if edge_names.contains_key(&head_index) {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(*cmd_pos),
                    format!("splitWord cannot assign an edge name to headIndex {head_index}"),
                ));
            }
            for ename in edge_names.values() {
                known_edges.insert(ename.clone());
            }
            Ok(SsurgeonEdit::SplitWord {
                node: args.nodes[0].clone(),
                pieces,
                head_index,
                reln,
                siblings: args.siblings,
                names,
                edge_names,
            })
        }
        _ => Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(*cmd_pos),
            format!("unsupported Ssurgeon command '{cmd_raw}'"),
        )),
    }
}

#[derive(Default)]
struct ParsedArgs {
    gov: Option<String>,
    dep: Option<String>,
    edge: Option<String>,
    reln: Option<String>,
    nodes: Vec<String>,
    regex: Vec<(String, usize)>,
    exact: Vec<(String, usize)>,
    siblings: bool,
    node_string: Option<String>,
    weight: f64,
    name: Option<String>,
    position: Option<String>,
    head_index: Option<usize>,
    annotations: BTreeMap<String, String>,
    update_morpho_features: BTreeMap<String, String>,
    remove: Vec<String>,
    remove_morpho_features: Vec<String>,
}

fn parse_flag_pairs(tokens: &[(String, usize)]) -> Result<ParsedArgs> {
    if !tokens.len().is_multiple_of(2) {
        let last_pos = tokens.last().map(|t| t.1).unwrap_or(1);
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(last_pos),
            "Ssurgeon flag is missing its argument value",
        ));
    }
    let mut box_args = ParsedArgs::default();
    let mut i = 0;
    while i < tokens.len() {
        let (flag, flag_pos) = &tokens[i];
        let (val, val_pos) = &tokens[i + 1];
        if !flag.starts_with('-') || flag.len() < 2 {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(*flag_pos),
                format!("expected '-flag' argument, found '{flag}'"),
            ));
        }
        match flag.as_str() {
            "-gov" => box_args.gov = Some(val.clone()),
            "-dep" => box_args.dep = Some(val.clone()),
            "-edge" => box_args.edge = Some(val.clone()),
            "-reln" => box_args.reln = Some(val.clone()),
            "-node" => box_args.nodes.push(val.clone()),
            "-regex" => box_args.regex.push((val.clone(), *val_pos)),
            "-exact" => box_args.exact.push((val.clone(), *val_pos)),
            "-siblings" => {
                box_args.siblings = match val.to_ascii_lowercase().as_str() {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(StanzaError::query_parse(
                            ENGINE_NAME,
                            Some(*val_pos),
                            format!("expected boolean for -siblings, found '{val}'"),
                        ));
                    }
                };
            }
            "-nodearg" => box_args.node_string = Some(val.clone()),
            "-weight" => {
                let w = val.parse::<f64>().map_err(|_| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(*val_pos),
                        format!("invalid -weight value '{val}'"),
                    )
                })?;
                if !w.is_finite() {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(*val_pos),
                        "-weight must be finite",
                    ));
                }
                box_args.weight = w;
            }
            "-headIndex" | "-headindex" => {
                let idx = val.parse::<usize>().map_err(|_| {
                    StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(*val_pos),
                        format!("invalid -headIndex value '{val}'"),
                    )
                })?;
                box_args.head_index = Some(idx);
            }
            "-name" => box_args.name = Some(val.clone()),
            "-position" => box_args.position = Some(val.clone()),
            "-updateMorphoFeatures" | "-updatemorphofeatures" => {
                for (k, v) in parse_feats_map(Some(val)) {
                    box_args
                        .update_morpho_features
                        .insert(k.to_string(), v.to_string());
                }
            }
            "-remove" => box_args.remove.push(val.clone()),
            "-removeMorphoFeatures" | "-removemorphofeatures" => {
                box_args.remove_morpho_features.push(val.clone());
            }
            _ => {
                let attr_key = &flag[1..];
                if attr_key == "idx" || attr_key == "sentIndex" || attr_key == "docID" {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(*flag_pos),
                        format!("cannot manually set protected attribute '-{attr_key}'"),
                    ));
                }
                if AttrKey::parse(attr_key).is_none() {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(*flag_pos),
                        format!("unknown Ssurgeon flag '{flag}'"),
                    ));
                }
                box_args
                    .annotations
                    .insert(attr_key.to_string(), val.clone());
            }
        }
        i += 2;
    }
    Ok(box_args)
}

fn check_illegal_node_attrs(attrs: &BTreeMap<String, String>, pos: usize) -> Result<()> {
    for banned in ["idx", "index", "sentIndex", "docID"] {
        if attrs.contains_key(banned) {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                format!("cannot manually set protected attribute '{banned}'"),
            ));
        }
    }
    Ok(())
}

fn parse_add_position(raw: Option<&str>, pos: usize) -> Result<AddPosition> {
    let Some(s) = raw else {
        return Ok(AddPosition::SentenceEnd);
    };
    if s == "-" {
        Ok(AddPosition::SentenceStart)
    } else if s == "+" {
        Ok(AddPosition::SentenceEnd)
    } else if let Some(name) = s.strip_prefix('-') {
        if name.is_empty() {
            Ok(AddPosition::SentenceStart)
        } else {
            Ok(AddPosition::BeforeNode(name.to_string()))
        }
    } else if let Some(name) = s.strip_prefix('+') {
        if name.is_empty() {
            Ok(AddPosition::SentenceEnd)
        } else {
            Ok(AddPosition::AfterNode(name.to_string()))
        }
    } else {
        Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(pos),
            format!("invalid -position '{s}' (expected '-', '+', '-node', or '+node')"),
        ))
    }
}

fn parse_add_node_prototype(raw: &str, pos: usize) -> Result<AddNodePrototype> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                format!("invalid addNode -nodearg '{raw}' (expected '{{word=... ...}}')"),
            )
        })?;
    let mut word = String::new();
    let mut lemma = None;
    let mut xpos = None;
    let mut upos = None;
    for part in inner.split_whitespace() {
        if let Some((k, v)) = part.split_once('=') {
            let val = if v.is_empty() {
                None
            } else {
                Some(v.to_string())
            };
            match k {
                "word" | "value" => {
                    if let Some(w) = val {
                        word = w;
                    }
                }
                "lemma" => lemma = val,
                "POS" | "pos" | "tag" => xpos = val,
                "cpos" | "upos" => upos = val,
                _ => {}
            }
        }
    }
    if word.is_empty() {
        return Err(StanzaError::query_parse(
            ENGINE_NAME,
            Some(pos),
            "addNode -nodearg must specify a non-empty 'word=...'",
        ));
    }
    Ok(AddNodePrototype {
        word,
        lemma,
        xpos,
        upos,
    })
}

fn parse_indexed_bindings(
    raw: Option<&str>,
    num_pieces: usize,
    flag_kind: &str,
    pos: usize,
) -> Result<BTreeMap<usize, String>> {
    let mut out = BTreeMap::new();
    let Some(s) = raw else {
        return Ok(out);
    };
    for piece in s.split(',') {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let (idx_str, name) = piece.split_once('=').ok_or_else(|| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                format!("invalid -{flag_kind} entry '{piece}' (expected '<index>=<name>')"),
            )
        })?;
        let idx = idx_str.parse::<usize>().map_err(|_| {
            StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                format!("invalid piece index '{idx_str}' in -{flag_kind}"),
            )
        })?;
        if idx >= num_pieces {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                format!("-{flag_kind} index {idx} exceeds split piece count ({num_pieces})"),
            ));
        }
        if name.is_empty() {
            return Err(StanzaError::query_parse(
                ENGINE_NAME,
                Some(pos),
                format!("empty name in -{flag_kind} entry '{piece}'"),
            ));
        }
        out.insert(idx, name.to_string());
    }
    Ok(out)
}

fn tokenize_args(input: &str) -> Result<Vec<(String, usize)>> {
    let chars: Vec<char> = input.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let start_pos = i + 1;
        if chars[i] == '"' {
            i += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < chars.len() {
                if chars[i] == '"' {
                    closed = true;
                    i += 1;
                    break;
                }
                if chars[i] == '\\' && i + 1 < chars.len() && chars[i + 1] == '"' {
                    buf.push('"');
                    i += 2;
                } else {
                    buf.push(chars[i]);
                    i += 1;
                }
            }
            if !closed {
                return Err(StanzaError::query_parse(
                    ENGINE_NAME,
                    Some(start_pos),
                    "unterminated double-quoted argument in Ssurgeon edit line",
                ));
            }
            out.push((buf, start_pos));
        } else {
            let mut buf = String::new();
            while i < chars.len() && !chars[i].is_whitespace() {
                if chars[i] == '"' {
                    return Err(StanzaError::query_parse(
                        ENGINE_NAME,
                        Some(i + 1),
                        "unexpected quote inside unquoted Ssurgeon argument",
                    ));
                }
                buf.push(chars[i]);
                i += 1;
            }
            out.push((buf, start_pos));
        }
    }

    Ok(out)
}
