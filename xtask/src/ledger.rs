//! Decision ledger schema loader and integrity validator.

// DD:DQ-6 — Enforces the unified schema_version = 1 format across all five ledger registers.
// DD:DQ-7 — Validates ID syntax, global uniqueness, reference integrity, and deferred resolution rules.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde::de::DeserializeOwned;

const EXPECTED_SCHEMA_VERSION: u32 = 1;
const DEFERRED_STATUS_ALIVE: &str = "살아 있음";
const DEFERRED_STATUS_TRIGGERED: &str = "발화";
const DEFERRED_STATUS_CLOSED: &str = "닫힘";
const VALID_CLOSE_REASONS: [&str; 4] = ["소비", "해소", "철회", "기각"];

#[derive(Debug, Deserialize)]
struct LedgerFile<T> {
    schema_version: u32,
    entries: Vec<T>,
}

#[derive(Debug, Deserialize)]
struct InvariantEntry {
    id: String,
    title: String,
    phase: String,
    date: String,
    summary: String,
    enforcement: String,
    status: String,
}

#[derive(Debug, Deserialize)]
struct DecisionEntry {
    id: String,
    title: String,
    phase: String,
    date: String,
    summary: String,
    rationale: String,
    status: String,
    references: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct DeferredResolution {
    reason: String,
}

#[derive(Debug, Deserialize)]
struct DeferredEntry {
    id: String,
    title: String,
    phase: String,
    date: String,
    summary: String,
    trigger: String,
    status: String,
    resolution: Option<DeferredResolution>,
}

#[derive(Debug, Deserialize)]
struct RejectedEntry {
    id: String,
    title: String,
    phase: String,
    date: String,
    summary: String,
    rationale: String,
    alternative: String,
}

#[derive(Debug, Deserialize)]
struct GlossaryEntry {
    id: String,
    title: String,
    phase: String,
    date: String,
    summary: String,
    definition: String,
    aliases: Vec<String>,
}

/// Validated metadata and ID indexes extracted from the five decision ledgers.
#[derive(Debug)]
pub(crate) struct LedgerSummary {
    pub(crate) invariants_count: usize,
    pub(crate) decisions_count: usize,
    pub(crate) deferred_count: usize,
    pub(crate) rejected_count: usize,
    pub(crate) glossary_count: usize,
    pub(crate) all_ids: BTreeSet<String>,
    pub(crate) active_deferred_ids: BTreeSet<String>,
}

impl LedgerSummary {
    pub(crate) fn total_entries(&self) -> usize {
        self.invariants_count
            + self.decisions_count
            + self.deferred_count
            + self.rejected_count
            + self.glossary_count
    }
}

pub(crate) fn validate_ledger_dir(ledger_dir: &Path) -> Result<LedgerSummary, String> {
    let invariants: LedgerFile<InvariantEntry> =
        read_ledger_file(&ledger_dir.join("invariants.json"))?;
    let decisions: LedgerFile<DecisionEntry> =
        read_ledger_file(&ledger_dir.join("decisions.json"))?;
    let deferred: LedgerFile<DeferredEntry> = read_ledger_file(&ledger_dir.join("deferred.json"))?;
    let rejected: LedgerFile<RejectedEntry> = read_ledger_file(&ledger_dir.join("rejected.json"))?;
    let glossary: LedgerFile<GlossaryEntry> = read_ledger_file(&ledger_dir.join("glossary.json"))?;

    let mut errors = Vec::new();
    let mut all_ids = BTreeSet::new();
    let mut active_deferred_ids = BTreeSet::new();

    check_schema_version("invariants.json", invariants.schema_version, &mut errors);
    check_schema_version("decisions.json", decisions.schema_version, &mut errors);
    check_schema_version("deferred.json", deferred.schema_version, &mut errors);
    check_schema_version("rejected.json", rejected.schema_version, &mut errors);
    check_schema_version("glossary.json", glossary.schema_version, &mut errors);

    for entry in &invariants.entries {
        if !is_valid_invariant_id(&entry.id) {
            errors.push(format!("invariants.json: invalid ID syntax '{}'", entry.id));
        }
        register_unique_id("invariants.json", &entry.id, &mut all_ids, &mut errors);
        check_common_fields(
            "invariants.json",
            &entry.id,
            &entry.title,
            &entry.phase,
            &entry.date,
            &entry.summary,
            &mut errors,
        );
        check_non_empty(
            "invariants.json",
            &entry.id,
            "enforcement",
            &entry.enforcement,
            &mut errors,
        );
        check_non_empty(
            "invariants.json",
            &entry.id,
            "status",
            &entry.status,
            &mut errors,
        );
    }

    for entry in &decisions.entries {
        if !is_valid_decision_id(&entry.id) {
            errors.push(format!("decisions.json: invalid ID syntax '{}'", entry.id));
        }
        register_unique_id("decisions.json", &entry.id, &mut all_ids, &mut errors);
        check_common_fields(
            "decisions.json",
            &entry.id,
            &entry.title,
            &entry.phase,
            &entry.date,
            &entry.summary,
            &mut errors,
        );
        check_non_empty(
            "decisions.json",
            &entry.id,
            "rationale",
            &entry.rationale,
            &mut errors,
        );
        check_non_empty(
            "decisions.json",
            &entry.id,
            "status",
            &entry.status,
            &mut errors,
        );
    }

    for entry in &deferred.entries {
        if !is_valid_deferred_id(&entry.id) {
            errors.push(format!("deferred.json: invalid ID syntax '{}'", entry.id));
        }
        register_unique_id("deferred.json", &entry.id, &mut all_ids, &mut errors);
        check_common_fields(
            "deferred.json",
            &entry.id,
            &entry.title,
            &entry.phase,
            &entry.date,
            &entry.summary,
            &mut errors,
        );
        check_non_empty(
            "deferred.json",
            &entry.id,
            "trigger",
            &entry.trigger,
            &mut errors,
        );

        match entry.status.as_str() {
            DEFERRED_STATUS_ALIVE | DEFERRED_STATUS_TRIGGERED => {
                if entry.resolution.is_some() {
                    errors.push(format!(
                        "deferred.json: '{}' has status '{}' so resolution must be null",
                        entry.id, entry.status
                    ));
                } else {
                    active_deferred_ids.insert(entry.id.clone());
                }
            }
            DEFERRED_STATUS_CLOSED => match &entry.resolution {
                Some(res) => {
                    if !VALID_CLOSE_REASONS.contains(&res.reason.as_str()) {
                        errors.push(format!(
                            "deferred.json: '{}' has invalid close reason '{}'",
                            entry.id, res.reason
                        ));
                    }
                }
                None => {
                    errors.push(format!(
                        "deferred.json: '{}' has status '{}' so resolution must be non-null",
                        entry.id, DEFERRED_STATUS_CLOSED
                    ));
                }
            },
            other => {
                errors.push(format!(
                    "deferred.json: '{}' has invalid status '{}'",
                    entry.id, other
                ));
            }
        }
    }

    for entry in &rejected.entries {
        if !is_valid_rejected_id(&entry.id) {
            errors.push(format!("rejected.json: invalid ID syntax '{}'", entry.id));
        }
        register_unique_id("rejected.json", &entry.id, &mut all_ids, &mut errors);
        check_common_fields(
            "rejected.json",
            &entry.id,
            &entry.title,
            &entry.phase,
            &entry.date,
            &entry.summary,
            &mut errors,
        );
        check_non_empty(
            "rejected.json",
            &entry.id,
            "rationale",
            &entry.rationale,
            &mut errors,
        );
        check_non_empty(
            "rejected.json",
            &entry.id,
            "alternative",
            &entry.alternative,
            &mut errors,
        );
    }

    for entry in &glossary.entries {
        if !is_valid_glossary_id(&entry.id) {
            errors.push(format!("glossary.json: invalid ID syntax '{}'", entry.id));
        }
        register_unique_id("glossary.json", &entry.id, &mut all_ids, &mut errors);
        check_common_fields(
            "glossary.json",
            &entry.id,
            &entry.title,
            &entry.phase,
            &entry.date,
            &entry.summary,
            &mut errors,
        );
        check_non_empty(
            "glossary.json",
            &entry.id,
            "definition",
            &entry.definition,
            &mut errors,
        );
        for alias in &entry.aliases {
            if alias.trim().is_empty() {
                errors.push(format!(
                    "glossary.json: '{}' contains an empty alias entry",
                    entry.id
                ));
            }
        }
    }

    for entry in &decisions.entries {
        for reference in &entry.references {
            if !all_ids.contains(reference) {
                errors.push(format!(
                    "decisions.json: '{}' references unknown ledger ID '{}'",
                    entry.id, reference
                ));
            }
        }
    }

    if !errors.is_empty() {
        return Err(format!(
            "ledger validation failed:\n  - {}",
            errors.join("\n  - ")
        ));
    }

    Ok(LedgerSummary {
        invariants_count: invariants.entries.len(),
        decisions_count: decisions.entries.len(),
        deferred_count: deferred.entries.len(),
        rejected_count: rejected.entries.len(),
        glossary_count: glossary.entries.len(),
        all_ids,
        active_deferred_ids,
    })
}

fn read_ledger_file<T: DeserializeOwned>(path: &Path) -> Result<LedgerFile<T>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    serde_json::from_str(&raw).map_err(|err| format!("failed to parse {}: {err}", path.display()))
}

fn check_schema_version(file: &str, version: u32, errors: &mut Vec<String>) {
    if version != EXPECTED_SCHEMA_VERSION {
        errors.push(format!(
            "{file}: unsupported schema_version {version}, expected {EXPECTED_SCHEMA_VERSION}"
        ));
    }
}

fn register_unique_id(
    file: &str,
    id: &str,
    all_ids: &mut BTreeSet<String>,
    errors: &mut Vec<String>,
) {
    if !all_ids.insert(id.to_string()) {
        errors.push(format!("{file}: duplicate ledger ID '{id}'"));
    }
}

fn check_common_fields(
    file: &str,
    id: &str,
    title: &str,
    phase: &str,
    date: &str,
    summary: &str,
    errors: &mut Vec<String>,
) {
    check_non_empty(file, id, "id", id, errors);
    check_non_empty(file, id, "title", title, errors);
    check_non_empty(file, id, "phase", phase, errors);
    check_non_empty(file, id, "date", date, errors);
    check_non_empty(file, id, "summary", summary, errors);
}

fn check_non_empty(file: &str, id: &str, field: &str, value: &str, errors: &mut Vec<String>) {
    if value.trim().is_empty() {
        errors.push(format!("{file}: '{id}' has empty required field '{field}'"));
    }
}

pub(crate) fn is_valid_invariant_id(id: &str) -> bool {
    has_numeric_suffix(id, "F-")
}

pub(crate) fn is_valid_decision_id(id: &str) -> bool {
    has_numeric_suffix(id, "DQ-")
}

pub(crate) fn is_valid_deferred_id(id: &str) -> bool {
    has_numeric_suffix(id, "O-")
}

pub(crate) fn is_valid_rejected_id(id: &str) -> bool {
    has_slug_suffix(id, "rej:")
}

pub(crate) fn is_valid_glossary_id(id: &str) -> bool {
    has_slug_suffix(id, "term:")
}

fn has_numeric_suffix(id: &str, prefix: &str) -> bool {
    id.strip_prefix(prefix)
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn has_slug_suffix(id: &str, prefix: &str) -> bool {
    id.strip_prefix(prefix).is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "stanza-xtask-ledger-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn write(&self, name: &str, content: &str) {
            fs::write(self.path.join(name), content).unwrap();
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_valid_baseline(dir: &TempDir) {
        dir.write(
            "invariants.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "F-1",
                  "title": "API continuity",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Keep public API compatible.",
                  "enforcement": "Tests",
                  "status": "활성"
                }
              ]
            }"#,
        );
        dir.write(
            "decisions.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "DQ-1",
                  "title": "Baseline version",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Fix baseline version.",
                  "rationale": "Single target.",
                  "status": "확정",
                  "references": ["F-1"]
                }
              ]
            }"#,
        );
        dir.write(
            "deferred.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "O-1",
                  "title": "Deferred feature",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Deferred until later.",
                  "trigger": "Later arc",
                  "status": "살아 있음",
                  "resolution": null
                },
                {
                  "id": "O-2",
                  "title": "Closed deferred feature",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Already consumed.",
                  "trigger": "Later arc",
                  "status": "닫힘",
                  "resolution": { "reason": "소비" }
                }
              ]
            }"#,
        );
        dir.write(
            "rejected.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "rej:pickle-execution",
                  "title": "No pickle",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Reject pickle execution.",
                  "rationale": "Security",
                  "alternative": "Safe loader"
                }
              ]
            }"#,
        );
        dir.write(
            "glossary.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "term:mwt-span",
                  "title": "Multi-word token span",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Range of words.",
                  "definition": "A contiguous range of words.",
                  "aliases": ["mwt"]
                }
              ]
            }"#,
        );
    }

    #[test]
    fn valid_ledgers_pass_and_index_active_deferred_ids() {
        let dir = TempDir::new("valid");
        write_valid_baseline(&dir);

        let summary = validate_ledger_dir(&dir.path).unwrap();
        assert_eq!(summary.total_entries(), 6);
        assert!(summary.all_ids.contains("F-1"));
        assert!(summary.all_ids.contains("DQ-1"));
        assert!(summary.all_ids.contains("O-1"));
        assert!(summary.all_ids.contains("O-2"));
        assert!(summary.all_ids.contains("rej:pickle-execution"));
        assert!(summary.all_ids.contains("term:mwt-span"));
        assert!(summary.active_deferred_ids.contains("O-1"));
        assert!(!summary.active_deferred_ids.contains("O-2"));
    }

    #[test]
    fn rejects_duplicate_ids() {
        let dir = TempDir::new("duplicate");
        write_valid_baseline(&dir);
        dir.write(
            "decisions.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "DQ-1",
                  "title": "First",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "First.",
                  "rationale": "R1",
                  "status": "확정",
                  "references": []
                },
                {
                  "id": "DQ-1",
                  "title": "Second",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Second.",
                  "rationale": "R2",
                  "status": "확정",
                  "references": []
                }
              ]
            }"#,
        );

        let err = validate_ledger_dir(&dir.path).unwrap_err();
        assert!(err.contains("duplicate ledger ID 'DQ-1'"), "{err}");
    }

    #[test]
    fn rejects_broken_reference() {
        let dir = TempDir::new("broken-ref");
        write_valid_baseline(&dir);
        dir.write(
            "decisions.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "DQ-1",
                  "title": "Broken",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Summary.",
                  "rationale": "Rationale.",
                  "status": "확정",
                  "references": ["F-999"]
                }
              ]
            }"#,
        );

        let err = validate_ledger_dir(&dir.path).unwrap_err();
        assert!(err.contains("unknown ledger ID 'F-999'"), "{err}");
    }

    #[test]
    fn rejects_invalid_deferred_status_and_resolution_combinations() {
        let dir = TempDir::new("bad-deferred");
        write_valid_baseline(&dir);
        dir.write(
            "deferred.json",
            r#"{
              "schema_version": 1,
              "entries": [
                {
                  "id": "O-1",
                  "title": "Closed without resolution",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Missing resolution.",
                  "trigger": "Later",
                  "status": "닫힘",
                  "resolution": null
                },
                {
                  "id": "O-2",
                  "title": "Alive with resolution",
                  "phase": "infra-1",
                  "date": "2026-12-11",
                  "summary": "Unexpected resolution.",
                  "trigger": "Later",
                  "status": "살아 있음",
                  "resolution": { "reason": "소비" }
                }
              ]
            }"#,
        );

        let err = validate_ledger_dir(&dir.path).unwrap_err();
        assert!(err.contains("resolution must be non-null"), "{err}");
        assert!(err.contains("resolution must be null"), "{err}");
    }
}
