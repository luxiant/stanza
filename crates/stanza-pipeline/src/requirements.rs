//! Strongly typed processor requirement identifiers, chain validation, and
//! deterministic topological execution planning.

// DD:DQ-82 — Implements validated, normalized Requirement value type and RequirementSet alias.
// DD:DQ-83 — Implements validate_processor_chain and deterministic plan_execution_order.
// DD:DQ-76 — Guarantees Send + Sync deterministic BTreeSet-based requirement operations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use stanza_resf_infra::constants::ProcessorName;
use stanza_resf_infra::error::{Result, StanzaError};

/// Deterministic ordered set of processor requirements or provided annotations.
pub type RequirementSet = BTreeSet<Requirement>;

/// Validated, ASCII-lowercase identifier representing a processor prerequisite or provided annotation.
///
/// Supports both the eleven canonical [`ProcessorName`] values and custom user-defined
/// annotation stage names.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Requirement(String);

impl Requirement {
    /// Creates a validated [`Requirement`] by trimming surrounding whitespace and
    /// normalizing ASCII characters to lowercase.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if the trimmed identifier is empty or
    /// contains whitespace or Unicode control characters.
    pub fn new(raw: impl AsRef<str>) -> Result<Self> {
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty() {
            return Err(StanzaError::config(
                "requirement identifier must not be empty",
            ));
        }
        if trimmed.chars().any(char::is_whitespace) {
            return Err(StanzaError::config(format!(
                "requirement identifier '{trimmed}' must not contain whitespace"
            )));
        }
        if trimmed.chars().any(char::is_control) {
            return Err(StanzaError::config(
                "requirement identifier must not contain control characters",
            ));
        }
        Ok(Self(trimmed.to_ascii_lowercase()))
    }

    /// Returns the normalized lowercase requirement identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<ProcessorName> for Requirement {
    fn from(name: ProcessorName) -> Self {
        Self(name.as_str().to_string())
    }
}

impl AsRef<str> for Requirement {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Requirement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for Requirement {
    type Err = StanzaError;

    fn from_str(s: &str) -> Result<Self> {
        Self::new(s)
    }
}

impl Serialize for Requirement {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Requirement {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

/// Declarative processor specification used by [`validate_processor_chain`] and
/// [`plan_execution_order`] before model weights are loaded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProcessorSpecEntry {
    processor: String,
    variant: Option<String>,
    requires: RequirementSet,
    provides: RequirementSet,
}

impl ProcessorSpecEntry {
    /// Constructs a validated [`ProcessorSpecEntry`].
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `processor` is empty or contains whitespace
    /// or Unicode control characters.
    pub fn new(
        processor: impl Into<String>,
        requires: impl IntoIterator<Item = Requirement>,
        provides: impl IntoIterator<Item = Requirement>,
    ) -> Result<Self> {
        let normalized = normalize_identifier(processor.into().as_str(), "processor")?;
        Ok(Self {
            processor: normalized,
            variant: None,
            requires: requires.into_iter().collect(),
            provides: provides.into_iter().collect(),
        })
    }

    /// Attaches a processor variant name (for example `"pretokenized"` or `"identity"`).
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `variant` is empty or contains whitespace
    /// or Unicode control characters.
    pub fn with_variant(mut self, variant: impl Into<String>) -> Result<Self> {
        let normalized = normalize_identifier(variant.into().as_str(), "variant")?;
        self.variant = Some(normalized);
        Ok(self)
    }

    /// Attaches or clears an optional processor variant name.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Config`] (`E005`) if `variant` is `Some` and invalid.
    pub fn with_optional_variant(mut self, variant: Option<String>) -> Result<Self> {
        self.variant = match variant {
            Some(raw) => Some(normalize_identifier(&raw, "variant")?),
            None => None,
        };
        Ok(self)
    }

    /// Returns the normalized lowercase processor name.
    pub fn processor(&self) -> &str {
        &self.processor
    }

    /// Returns the optional normalized variant name.
    pub fn variant(&self) -> Option<&str> {
        self.variant.as_deref()
    }

    /// Returns the prerequisite set required before this step runs.
    pub fn requires(&self) -> &RequirementSet {
        &self.requires
    }

    /// Returns the annotation set provided by this step.
    pub fn provides(&self) -> &RequirementSet {
        &self.provides
    }
}

/// Validated, deterministically ordered pipeline execution plan produced by [`plan_execution_order`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExecutionPlan {
    steps: Vec<ProcessorSpecEntry>,
    final_provides: RequirementSet,
}

impl ExecutionPlan {
    /// Returns the ordered sequence of planned processor steps.
    pub fn steps(&self) -> &[ProcessorSpecEntry] {
        &self.steps
    }

    /// Returns the ordered list of planned processor names.
    pub fn processor_names(&self) -> Vec<&str> {
        self.steps
            .iter()
            .map(ProcessorSpecEntry::processor)
            .collect()
    }

    /// Returns the cumulative set of annotations satisfied after all planned steps complete.
    pub fn final_provides(&self) -> &RequirementSet {
        &self.final_provides
    }

    /// Returns the number of steps in this plan.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Returns `true` if this execution plan contains no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

/// Validates that an already-ordered slice of [`ProcessorSpecEntry`] steps satisfies every
/// prerequisite in sequence, starting from `initial_provides`.
///
/// # Errors
///
/// Returns [`StanzaError::PipelineRequirement`] (`E302`) with a lexicographically sorted
/// `missing` vector on the first step whose requirements are not met.
pub fn validate_processor_chain(
    steps: &[ProcessorSpecEntry],
    initial_provides: &RequirementSet,
) -> Result<RequirementSet> {
    let mut satisfied = initial_provides.clone();

    for step in steps {
        let missing: Vec<String> = step
            .requires
            .difference(&satisfied)
            .map(|req| req.as_str().to_string())
            .collect();
        if !missing.is_empty() {
            return Err(StanzaError::pipeline_requirement(
                step.processor.clone(),
                missing,
                format!(
                    "processor '{}' requires unmet prerequisite(s) in the configured chain",
                    step.processor
                ),
            ));
        }
        satisfied.extend(step.provides.iter().cloned());
    }

    Ok(satisfied)
}

/// Validates prerequisites and computes a deterministic [`ExecutionPlan`] for `entries`.
///
/// Canonical Stanza processors are prioritized by layer-1 [`ProcessorName::ALL`] order,
/// while custom processors and explicit `requires`/`provides` edges are resolved via a
/// deterministic `BTreeSet`-backed Kahn topological sort.
///
/// # Errors
///
/// Returns [`StanzaError::PipelineRequirement`] (`E302`) if:
/// - duplicate processor names appear in `entries`,
/// - any required annotation is neither in `initial_provides` nor provided by another entry,
/// - a processor has an unsatisfiable self-dependency, or
/// - the dependency graph contains a cycle.
pub fn plan_execution_order(
    entries: &[ProcessorSpecEntry],
    initial_provides: &RequirementSet,
) -> Result<ExecutionPlan> {
    let mut seen_processors: BTreeSet<&str> = BTreeSet::new();
    for entry in entries {
        if !seen_processors.insert(entry.processor.as_str()) {
            return Err(StanzaError::pipeline_requirement(
                entry.processor.clone(),
                Vec::new(),
                format!(
                    "duplicate processor '{}' in pipeline specification",
                    entry.processor
                ),
            ));
        }
    }

    let mut providers: BTreeMap<&Requirement, Vec<usize>> = BTreeMap::new();
    for (idx, entry) in entries.iter().enumerate() {
        for provided in &entry.provides {
            providers.entry(provided).or_default().push(idx);
        }
    }

    let mut adjacency: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); entries.len()];
    let mut in_degree: Vec<usize> = vec![0; entries.len()];

    for (idx, entry) in entries.iter().enumerate() {
        let mut missing = Vec::new();
        let mut self_dep_reqs = Vec::new();

        for req in &entry.requires {
            if initial_provides.contains(req) {
                continue;
            }
            match providers.get(req) {
                None => missing.push(req.as_str().to_string()),
                Some(provider_indices) => {
                    let external_providers: Vec<usize> = provider_indices
                        .iter()
                        .copied()
                        .filter(|&provider_idx| provider_idx != idx)
                        .collect();
                    if external_providers.is_empty() {
                        self_dep_reqs.push(req.as_str().to_string());
                    } else {
                        for provider_idx in external_providers {
                            if adjacency[provider_idx].insert(idx) {
                                in_degree[idx] += 1;
                            }
                        }
                    }
                }
            }
        }

        if !missing.is_empty() {
            return Err(StanzaError::pipeline_requirement(
                entry.processor.clone(),
                missing,
                format!(
                    "processor '{}' has prerequisite(s) not provided by any step in the pipeline",
                    entry.processor
                ),
            ));
        }

        if !self_dep_reqs.is_empty() {
            return Err(StanzaError::pipeline_requirement(
                entry.processor.clone(),
                self_dep_reqs,
                format!(
                    "processor '{}' depends on its own output without an external provider",
                    entry.processor
                ),
            ));
        }
    }

    let mut ready: BTreeSet<(u8, usize, String, usize)> = BTreeSet::new();
    for (idx, entry) in entries.iter().enumerate() {
        if in_degree[idx] == 0 {
            ready.insert(priority_key(entry, idx));
        }
    }

    let mut ordered = Vec::with_capacity(entries.len());
    while let Some((_, _, _, idx)) = ready.pop_first() {
        ordered.push(entries[idx].clone());
        for &dependent_idx in &adjacency[idx] {
            in_degree[dependent_idx] -= 1;
            if in_degree[dependent_idx] == 0 {
                ready.insert(priority_key(&entries[dependent_idx], dependent_idx));
            }
        }
    }

    if ordered.len() < entries.len() {
        let mut remaining: Vec<usize> = (0..entries.len())
            .filter(|&idx| in_degree[idx] > 0)
            .collect();
        remaining.sort_by_key(|&idx| priority_key(&entries[idx], idx));

        let satisfied_so_far: RequirementSet = initial_provides
            .iter()
            .cloned()
            .chain(
                ordered
                    .iter()
                    .flat_map(|step| step.provides.iter().cloned()),
            )
            .collect();

        let primary_idx = remaining[0];
        let primary = &entries[primary_idx];
        let missing: Vec<String> = primary
            .requires
            .difference(&satisfied_so_far)
            .map(|req| req.as_str().to_string())
            .collect();
        let cycle_members: Vec<&str> = remaining
            .iter()
            .map(|&idx| entries[idx].processor.as_str())
            .collect();

        return Err(StanzaError::pipeline_requirement(
            primary.processor.clone(),
            missing,
            format!(
                "cyclic dependency detected among processors: {}",
                cycle_members.join(", ")
            ),
        ));
    }

    let final_provides = validate_processor_chain(&ordered, initial_provides)?;
    Ok(ExecutionPlan {
        steps: ordered,
        final_provides,
    })
}

fn priority_key(entry: &ProcessorSpecEntry, idx: usize) -> (u8, usize, String, usize) {
    if let Some(rank) = standard_processor_rank(entry.processor.as_str()) {
        (0, rank, entry.processor.clone(), idx)
    } else {
        (1, 0, entry.processor.clone(), idx)
    }
}

fn standard_processor_rank(name: &str) -> Option<usize> {
    ProcessorName::ALL
        .iter()
        .position(|candidate| candidate.as_str() == name)
}

fn normalize_identifier(raw: &str, field: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(StanzaError::config(format!(
            "{field} identifier must not be empty"
        )));
    }
    if trimmed.chars().any(char::is_whitespace) || trimmed.chars().any(char::is_control) {
        return Err(StanzaError::config(format!(
            "{field} identifier '{trimmed}' must not contain whitespace or control characters"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    fn req(name: &str) -> Requirement {
        Requirement::new(name).unwrap()
    }

    #[test]
    fn requirement_and_plan_types_are_send_and_sync() {
        assert_send_sync::<Requirement>();
        assert_send_sync::<RequirementSet>();
        assert_send_sync::<ProcessorSpecEntry>();
        assert_send_sync::<ExecutionPlan>();
    }

    #[test]
    fn requirement_normalizes_and_converts_from_processor_name() {
        let parsed: Requirement = "  TOKENIZE  ".parse().unwrap();
        assert_eq!(parsed.as_str(), "tokenize");
        assert_eq!(parsed.to_string(), "tokenize");
        assert_eq!(parsed, Requirement::from(ProcessorName::Tokenize));

        let custom = Requirement::new("Custom_Stage-1").unwrap();
        assert_eq!(custom.as_str(), "custom_stage-1");
    }

    #[test]
    fn requirement_rejects_empty_whitespace_and_control_characters() {
        for invalid in ["", "   ", "pos tag", "pos\ttag", "pos\0tag", "pos\ntag"] {
            let err = Requirement::new(invalid).unwrap_err();
            assert_eq!(err.code(), "E005", "expected E005 for {invalid:?}");
        }
    }

    #[test]
    fn requirement_round_trips_json_and_rejects_invalid_json() {
        let requirement = Requirement::from(ProcessorName::Depparse);
        let json = stanza_resf_infra::serde::to_json_string_pretty(&requirement).unwrap();
        assert_eq!(json, "\"depparse\"");
        let decoded: Requirement = stanza_resf_infra::serde::from_json_str(&json).unwrap();
        assert_eq!(decoded, requirement);

        let normalized: Requirement =
            stanza_resf_infra::serde::from_json_str("\"  POS \"").unwrap();
        assert_eq!(normalized, Requirement::from(ProcessorName::Pos));

        let invalid = stanza_resf_infra::serde::from_json_str::<Requirement>("\"bad req\"");
        assert!(invalid.is_err());
    }

    #[test]
    fn validate_processor_chain_reports_sorted_missing_prerequisites() {
        let depparse = ProcessorSpecEntry::new(
            "depparse",
            [req("tokenize"), req("pos"), req("lemma")],
            [req("depparse")],
        )
        .unwrap();
        let tokenize = ProcessorSpecEntry::new("tokenize", [], [req("tokenize")]).unwrap();

        let err = validate_processor_chain(&[tokenize.clone(), depparse], &RequirementSet::new())
            .unwrap_err();
        assert_eq!(err.code(), "E302");
        match err {
            StanzaError::PipelineRequirement {
                processor, missing, ..
            } => {
                assert_eq!(processor, "depparse");
                assert_eq!(missing, vec!["lemma".to_string(), "pos".to_string()]);
            }
            other => panic!("unexpected error variant: {other:?}"),
        }

        let initial: RequirementSet = [req("tokenize")].into_iter().collect();
        let pos = ProcessorSpecEntry::new("pos", [req("tokenize")], [req("pos")]).unwrap();
        let provided = validate_processor_chain(&[pos], &initial).unwrap();
        assert!(provided.contains(&req("tokenize")));
        assert!(provided.contains(&req("pos")));
    }

    #[test]
    fn plan_execution_order_follows_processor_name_all_and_topological_edges() {
        let entries = vec![
            ProcessorSpecEntry::new(
                "depparse",
                [req("tokenize"), req("pos"), req("lemma")],
                [req("depparse")],
            )
            .unwrap(),
            ProcessorSpecEntry::new("ner", [req("tokenize")], [req("ner")]).unwrap(),
            ProcessorSpecEntry::new("lemma", [req("tokenize"), req("pos")], [req("lemma")])
                .unwrap(),
            ProcessorSpecEntry::new("pos", [req("tokenize")], [req("pos")]).unwrap(),
            ProcessorSpecEntry::new("mwt", [req("tokenize")], [req("mwt")]).unwrap(),
            ProcessorSpecEntry::new("tokenize", [], [req("tokenize")]).unwrap(),
            ProcessorSpecEntry::new(
                "constituency",
                [req("tokenize"), req("pos")],
                [req("constituency")],
            )
            .unwrap(),
        ];

        let plan = plan_execution_order(&entries, &RequirementSet::new()).unwrap();
        assert_eq!(
            plan.processor_names(),
            vec![
                "tokenize",
                "mwt",
                "pos",
                "lemma",
                "depparse",
                "ner",
                "constituency",
            ]
        );
        assert_eq!(plan.len(), 7);
        assert!(!plan.is_empty());

        // Explicit dependency edge overrides standard ProcessorName::ALL tie-break order.
        let custom_edge_entries = vec![
            ProcessorSpecEntry::new(
                "depparse",
                [req("tokenize"), req("constituency")],
                [req("depparse")],
            )
            .unwrap(),
            ProcessorSpecEntry::new(
                "constituency",
                [req("tokenize"), req("pos")],
                [req("constituency")],
            )
            .unwrap(),
            ProcessorSpecEntry::new("pos", [req("tokenize")], [req("pos")]).unwrap(),
            ProcessorSpecEntry::new("tokenize", [], [req("tokenize")]).unwrap(),
        ];
        let custom_plan =
            plan_execution_order(&custom_edge_entries, &RequirementSet::new()).unwrap();
        assert_eq!(
            custom_plan.processor_names(),
            vec!["tokenize", "pos", "constituency", "depparse"]
        );
    }

    #[test]
    fn plan_execution_order_sorts_custom_processors_and_blocks_cycles_and_missing() {
        let custom_entries = vec![
            ProcessorSpecEntry::new("z_post", [req("a_mid")], [req("z_post")]).unwrap(),
            ProcessorSpecEntry::new("a_mid", [req("tokenize")], [req("a_mid")]).unwrap(),
            ProcessorSpecEntry::new("b_side", [req("tokenize")], [req("b_side")]).unwrap(),
            ProcessorSpecEntry::new("tokenize", [], [req("tokenize")]).unwrap(),
        ];
        let plan = plan_execution_order(&custom_entries, &RequirementSet::new()).unwrap();
        assert_eq!(
            plan.processor_names(),
            vec!["tokenize", "a_mid", "b_side", "z_post"]
        );

        // Self-dependency without external provider -> E302
        let self_dep = vec![
            ProcessorSpecEntry::new("loop_self", [req("loop_self")], [req("loop_self")]).unwrap(),
        ];
        let err = plan_execution_order(&self_dep, &RequirementSet::new()).unwrap_err();
        assert_eq!(err.code(), "E302");

        // 2-node cycle -> E302
        let cycle = vec![
            ProcessorSpecEntry::new("alpha", [req("beta")], [req("alpha")]).unwrap(),
            ProcessorSpecEntry::new("beta", [req("alpha")], [req("beta")]).unwrap(),
        ];
        let err = plan_execution_order(&cycle, &RequirementSet::new()).unwrap_err();
        assert_eq!(err.code(), "E302");

        // Missing prerequisite -> E302
        let missing =
            vec![ProcessorSpecEntry::new("pos", [req("tokenize")], [req("pos")]).unwrap()];
        let err = plan_execution_order(&missing, &RequirementSet::new()).unwrap_err();
        assert_eq!(err.code(), "E302");

        // Duplicate processor -> E302
        let duplicate = vec![
            ProcessorSpecEntry::new("tokenize", [], [req("tokenize")]).unwrap(),
            ProcessorSpecEntry::new("tokenize", [], [req("tokenize")]).unwrap(),
        ];
        let err = plan_execution_order(&duplicate, &RequirementSet::new()).unwrap_err();
        assert_eq!(err.code(), "E302");
    }
}
