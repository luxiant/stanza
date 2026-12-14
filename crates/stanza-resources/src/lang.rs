//! Deterministic language code, language name, alias, and script-direction catalog.

// DD:DQ-51 — Implements full language code, name, and alias catalog delegated from layer 1.
// DD:DQ-47 — Ensures LanguageCatalog is deterministic (BTreeMap/BTreeSet) and Send + Sync.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use stanza_resf_infra::constants::normalize_lang_code;
use stanza_resf_infra::error::{Result, StanzaError};

use crate::lang_tables::{
    EXTRA_LANG_TO_LCODES_RAW, LCODE_TO_LANG_RAW, MANUAL_LCODE_TO_LANG, RIGHT_TO_LEFT_CODES,
    TWO_TO_THREE_LETTERS_RAW,
};

/// Canonical identifier for Stanza's multilingual language-identification model entry.
pub const MULTILINGUAL_LANG_CODE: &str = "multilingual";

/// Deterministic catalog of Stanza language codes, names, aliases, and RTL script flags.
///
/// Built from the complete Stanford Stanza `v1.15.1` `stanza/models/common/constant.py`
/// tables (`lcode2lang`, `lang2lcode`, `langlower2lcode`, `RIGHT_TO_LEFT`) and aligned
/// with `resources_1.15.0.json` canonical aliases (`"no" -> "nb"`, `"zh" -> "zh-hans"`,
/// and `"multilingual"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageCatalog {
    lcode2lang: BTreeMap<String, String>,
    lang2lcode: BTreeMap<String, String>,
    langlower2lcode: BTreeMap<String, String>,
    canonical_codes: BTreeSet<String>,
    canonical_aliases: BTreeMap<String, String>,
    right_to_left: BTreeSet<String>,
}

static GLOBAL_CATALOG: OnceLock<LanguageCatalog> = OnceLock::new();

impl LanguageCatalog {
    /// Returns a reference to the lazily initialized global [`LanguageCatalog`].
    pub fn global() -> &'static Self {
        GLOBAL_CATALOG.get_or_init(Self::new)
    }

    // DD:DQ-59 — Builds LanguageCatalog from v1.15.1 constant.py tables with no->nb, zh->zh-hans, and multilingual.
    /// Constructs a new [`LanguageCatalog`] populated from the upstream `v1.15.1` tables.
    pub fn new() -> Self {
        let mut lcode2lang: BTreeMap<String, String> = BTreeMap::new();
        let mut lang2lcode: BTreeMap<String, String> = BTreeMap::new();
        let mut canonical_codes: BTreeSet<String> = BTreeSet::new();
        let mut canonical_aliases: BTreeMap<String, String> = BTreeMap::new();

        for &(code, lang_name) in LCODE_TO_LANG_RAW {
            lcode2lang.insert(code.to_owned(), lang_name.to_owned());
            lang2lcode.insert(lang_name.to_owned(), code.to_owned());
            canonical_codes.insert(code.to_owned());
            canonical_aliases.insert(lang_name.to_lowercase(), code.to_owned());
        }
        canonical_codes.insert(MULTILINGUAL_LANG_CODE.to_owned());

        for &(two, three) in TWO_TO_THREE_LETTERS_RAW {
            if let Some(name) = lcode2lang.get(two).cloned() {
                lang2lcode.insert(three.to_owned(), two.to_owned());
                lcode2lang.insert(three.to_owned(), name);
                canonical_aliases.insert(three.to_owned(), two.to_owned());
            } else if let Some(name) = lcode2lang.get(three).cloned() {
                lang2lcode.insert(two.to_owned(), three.to_owned());
                lcode2lang.insert(two.to_owned(), name);
                canonical_aliases.insert(two.to_owned(), three.to_owned());
            }
        }

        for &(code, lang_name) in MANUAL_LCODE_TO_LANG {
            lcode2lang.insert(code.to_owned(), lang_name.to_owned());
        }

        // Align static aliases with resources_1.15.0.json canonical language entries.
        canonical_aliases.insert("no".to_owned(), "nb".to_owned());
        canonical_aliases.insert("zh".to_owned(), "zh-hans".to_owned());
        canonical_aliases.insert("bgd".to_owned(), "sab".to_owned());
        canonical_aliases.insert("swh".to_owned(), "sw".to_owned());

        for &(lang_name, code) in EXTRA_LANG_TO_LCODES_RAW {
            lang2lcode.insert(lang_name.to_owned(), code.to_owned());
            let canonical_target = match code {
                "zh" => "zh-hans",
                "no" => "nb",
                other => other,
            };
            canonical_aliases.insert(lang_name.to_lowercase(), canonical_target.to_owned());
        }

        let mut langlower2lcode: BTreeMap<String, String> = BTreeMap::new();
        for (name, code) in &lang2lcode {
            langlower2lcode.insert(name.to_lowercase(), code.clone());
        }

        let right_to_left: BTreeSet<String> = RIGHT_TO_LEFT_CODES
            .iter()
            .map(|&code| code.to_owned())
            .collect();

        Self {
            lcode2lang,
            lang2lcode,
            langlower2lcode,
            canonical_codes,
            canonical_aliases,
            right_to_left,
        }
    }

    /// Returns the raw upstream `lcode2lang` map (code to UD language name).
    pub fn lcode2lang_map(&self) -> &BTreeMap<String, String> {
        &self.lcode2lang
    }

    /// Returns the raw upstream `lang2lcode` map (case-sensitive language name/code to code).
    pub fn lang2lcode_map(&self) -> &BTreeMap<String, String> {
        &self.lang2lcode
    }

    /// Returns the raw upstream `langlower2lcode` map (lowercase language name/code to code).
    pub fn langlower2lcode_map(&self) -> &BTreeMap<String, String> {
        &self.langlower2lcode
    }

    /// Looks up the human-readable UD language name for a language code or alias.
    pub fn lcode2lang(&self, code: &str) -> Option<&str> {
        let key = normalize_lookup_key(code).ok()?;
        if let Some(name) = self.lcode2lang.get(&key) {
            return Some(name.as_str());
        }
        let canonical = self.canonical_aliases.get(&key)?;
        self.lcode2lang.get(canonical).map(String::as_str)
    }

    /// Alias for [`LanguageCatalog::lcode2lang`].
    pub fn lookup_lang_name(&self, code: &str) -> Option<&str> {
        self.lcode2lang(code)
    }

    /// Looks up the canonical language code for a language name, alias, or code.
    pub fn lang2lcode(&self, lang: &str) -> Option<&str> {
        let key = normalize_lookup_key(lang).ok()?;
        if let Some(target) = self.canonical_aliases.get(&key) {
            return Some(target.as_str());
        }
        if let Some(code) = self.canonical_codes.get(&key) {
            return Some(code.as_str());
        }
        None
    }

    /// Alias for [`LanguageCatalog::lang2lcode`].
    pub fn lookup_lang_code(&self, lang: &str) -> Option<&str> {
        self.lang2lcode(lang)
    }

    /// Canonicalizes a raw language identifier using the static catalog.
    ///
    /// Trims surrounding whitespace, replaces internal whitespace runs with `_`, converts to
    /// lowercase while preserving hyphens (for example `zh-hans`, `zh-hant`), and maps aliases
    /// such as `"no" -> "nb"`, `"zh" -> "zh-hans"`, and `"Simplified Chinese" -> "zh-hans"`.
    pub fn canonicalize_lang(&self, lang: &str) -> Option<String> {
        self.lang2lcode(lang).map(str::to_owned)
    }

    /// Canonicalizes a raw language identifier giving priority to dynamic manifest `aliases`
    /// before falling back to the static catalog.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Manifest`] (`E202`) if a cycle is detected while following
    /// `aliases`.
    pub fn canonicalize_lang_with_aliases(
        &self,
        lang: &str,
        aliases: &BTreeMap<String, String>,
    ) -> Result<Option<String>> {
        let Ok(key) = normalize_lookup_key(lang) else {
            return Ok(None);
        };

        if let Some(resolved) = follow_alias_map(&key, aliases)? {
            return Ok(Some(resolved));
        }

        let Some(static_code) = self.lang2lcode(&key) else {
            return Ok(None);
        };

        if let Some(resolved) = follow_alias_map(static_code, aliases)? {
            return Ok(Some(resolved));
        }

        Ok(Some(static_code.to_owned()))
    }

    /// Strictly resolves a language identifier to its canonical language code.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if `lang` is empty, contains control characters,
    /// or is not recognized by the catalog.
    pub fn resolve_lang_code(&self, lang: &str) -> Result<String> {
        let key = normalize_lookup_key(lang).map_err(|_| {
            StanzaError::resource(format!(
                "invalid language identifier '{lang}': must be non-empty without control characters"
            ))
        })?;

        self.lang2lcode(&key)
            .map(str::to_owned)
            .ok_or_else(|| StanzaError::resource(format!("unknown language identifier '{lang}'")))
    }

    /// Returns all known canonical language codes in deterministic sorted order.
    pub fn known_lang_codes(&self) -> Vec<&str> {
        self.canonical_codes.iter().map(String::as_str).collect()
    }

    /// Returns `true` if `lang` refers to a right-to-left script language in `RIGHT_TO_LEFT`.
    pub fn is_right_to_left(&self, lang: &str) -> bool {
        let Ok(key) = normalize_lookup_key(lang) else {
            return false;
        };
        if self.right_to_left.contains(&key) {
            return true;
        }
        if let Some(canonical) = self.lang2lcode(&key) {
            return self.right_to_left.contains(canonical);
        }
        false
    }
}

impl Default for LanguageCatalog {
    fn default() -> Self {
        Self::new()
    }
}

/// Looks up the human-readable UD language name for `code` using the global [`LanguageCatalog`].
pub fn lcode2lang(code: &str) -> Option<&'static str> {
    LanguageCatalog::global().lcode2lang(code)
}

/// Alias for [`lcode2lang`].
pub fn lookup_lang_name(code: &str) -> Option<&'static str> {
    LanguageCatalog::global().lookup_lang_name(code)
}

/// Looks up the canonical language code for `lang` using the global [`LanguageCatalog`].
pub fn lang2lcode(lang: &str) -> Option<&'static str> {
    LanguageCatalog::global().lang2lcode(lang)
}

/// Alias for [`lang2lcode`].
pub fn lookup_lang_code(lang: &str) -> Option<&'static str> {
    LanguageCatalog::global().lookup_lang_code(lang)
}

/// Canonicalizes `lang` using the global [`LanguageCatalog`].
pub fn canonicalize_lang(lang: &str) -> Option<String> {
    LanguageCatalog::global().canonicalize_lang(lang)
}

/// Canonicalizes `lang` using dynamic `aliases` first and falling back to the global
/// [`LanguageCatalog`].
///
/// # Errors
///
/// Returns [`StanzaError::Manifest`] (`E202`) if `aliases` contains a cycle reachable from `lang`.
pub fn canonicalize_lang_with_aliases(
    lang: &str,
    aliases: &BTreeMap<String, String>,
) -> Result<Option<String>> {
    LanguageCatalog::global().canonicalize_lang_with_aliases(lang, aliases)
}

/// Strictly resolves `lang` to its canonical language code using the global [`LanguageCatalog`].
///
/// # Errors
///
/// Returns [`StanzaError::Resource`] (`E201`) if `lang` is invalid or unrecognized.
pub fn resolve_lang_code(lang: &str) -> Result<String> {
    LanguageCatalog::global().resolve_lang_code(lang)
}

/// Returns all canonical language codes in deterministic sorted order.
pub fn known_lang_codes() -> Vec<&'static str> {
    LanguageCatalog::global().known_lang_codes()
}

/// Returns `true` if `lang` is a right-to-left script language in the global [`LanguageCatalog`].
pub fn is_right_to_left(lang: &str) -> bool {
    LanguageCatalog::global().is_right_to_left(lang)
}

// DD:DQ-59 — Normalizes internal whitespace to underscores while preserving hyphenated language codes.
pub(crate) fn normalize_lookup_key(raw: &str) -> Result<String> {
    // Validate non-empty and absence of control characters via layer-1 primitive.
    let _validated = normalize_lang_code(raw)?;
    let collapsed = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("_")
        .to_lowercase();
    Ok(collapsed)
}

fn follow_alias_map(start: &str, aliases: &BTreeMap<String, String>) -> Result<Option<String>> {
    let mut current = start;
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut followed = false;

    while let Some(next) = aliases.get(current) {
        if !visited.insert(current) {
            return Err(StanzaError::manifest(format!(
                "circular language alias detected involving '{current}'"
            )));
        }
        followed = true;
        current = next.as_str();
    }

    if followed {
        Ok(Some(current.to_owned()))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn language_catalog_is_send_and_sync() {
        assert_send_sync::<LanguageCatalog>();
    }

    #[test]
    fn upstream_table_counts_match_v1_15_1_constant_py() {
        let catalog = LanguageCatalog::global();
        assert_eq!(catalog.lcode2lang_map().len(), 519);
        assert_eq!(catalog.lang2lcode_map().len(), 565);
        assert_eq!(catalog.langlower2lcode_map().len(), 562);
        assert_eq!(catalog.known_lang_codes().len(), 421);
        assert!(catalog.known_lang_codes().contains(&"multilingual"));
        assert!(catalog.known_lang_codes().contains(&"zh-hans"));
        assert!(catalog.known_lang_codes().contains(&"zh-hant"));
    }

    #[test]
    fn bidirectional_lookups_and_canonicalization_rules() {
        assert_eq!(lcode2lang("en"), Some("English"));
        assert_eq!(lookup_lang_name("ENG"), Some("English"));
        assert_eq!(lcode2lang("nb"), Some("Norwegian"));
        assert_eq!(lcode2lang("no"), Some("Norwegian"));
        assert_eq!(lcode2lang("zh"), Some("Simplified_Chinese"));
        assert_eq!(lcode2lang("zh-hans"), Some("Simplified_Chinese"));
        assert_eq!(lcode2lang("zh-hant"), Some("Traditional_Chinese"));
        assert_eq!(lcode2lang("unknown"), None);
        assert_eq!(lcode2lang(""), None);

        assert_eq!(lang2lcode("English"), Some("en"));
        assert_eq!(lookup_lang_code("  eng  "), Some("en"));
        assert_eq!(lang2lcode("no"), Some("nb"));
        assert_eq!(lang2lcode("Norwegian"), Some("nb"));
        assert_eq!(lang2lcode("Norwegian Bokmaal"), Some("nb"));
        assert_eq!(lang2lcode("zh"), Some("zh-hans"));
        assert_eq!(lang2lcode("Chinese"), Some("zh-hans"));
        assert_eq!(lang2lcode("Simplified Chinese"), Some("zh-hans"));
        assert_eq!(lang2lcode("simplified_chinese"), Some("zh-hans"));
        assert_eq!(lang2lcode("Zh-Hant"), Some("zh-hant"));
        assert_eq!(lang2lcode("Traditional   Chinese"), Some("zh-hant"));
        assert_eq!(lang2lcode("se"), Some("sme"));
        assert_eq!(lang2lcode("swh"), Some("sw"));
        assert_eq!(lang2lcode("bgd"), Some("sab"));
        assert_eq!(lang2lcode("multilingual"), Some("multilingual"));
        assert_eq!(lang2lcode("Ghomálá'"), Some("bbj"));

        assert_eq!(canonicalize_lang("Ancient Greek").as_deref(), Some("grc"));
        assert_eq!(resolve_lang_code("Korean").unwrap(), "ko");
        assert_eq!(resolve_lang_code("zh").unwrap(), "zh-hans");
        assert_eq!(resolve_lang_code("multilingual").unwrap(), "multilingual");

        assert_eq!(resolve_lang_code("").unwrap_err().code(), "E201");
        assert_eq!(resolve_lang_code("   ").unwrap_err().code(), "E201");
        assert_eq!(resolve_lang_code("en\0us").unwrap_err().code(), "E201");
        assert_eq!(resolve_lang_code("klingon").unwrap_err().code(), "E201");
    }

    #[test]
    fn dynamic_aliases_take_priority_and_block_cycles() {
        let mut aliases = BTreeMap::new();
        aliases.insert("english".to_owned(), "en-custom".to_owned());
        aliases.insert("my_alias".to_owned(), "ko".to_owned());

        assert_eq!(
            canonicalize_lang_with_aliases("English", &aliases).unwrap(),
            Some("en-custom".to_owned())
        );
        assert_eq!(
            canonicalize_lang_with_aliases("My Alias", &aliases).unwrap(),
            Some("ko".to_owned())
        );
        assert_eq!(
            canonicalize_lang_with_aliases("French", &aliases).unwrap(),
            Some("fr".to_owned())
        );
        assert_eq!(
            canonicalize_lang_with_aliases("unknown_lang", &aliases).unwrap(),
            None
        );

        let mut cyclic = BTreeMap::new();
        cyclic.insert("a".to_owned(), "b".to_owned());
        cyclic.insert("b".to_owned(), "a".to_owned());
        let err = canonicalize_lang_with_aliases("a", &cyclic).unwrap_err();
        assert_eq!(err.code(), "E202");
    }

    #[test]
    fn right_to_left_detection_covers_codes_and_names() {
        assert!(is_right_to_left("ar"));
        assert!(is_right_to_left("Arabic"));
        assert!(is_right_to_left("he"));
        assert!(is_right_to_left("Hebrew"));
        assert!(is_right_to_left("fa"));
        assert!(is_right_to_left("ajb"));
        assert!(!is_right_to_left("en"));
        assert!(!is_right_to_left("ko"));
        assert!(!is_right_to_left("unknown"));
    }
}
