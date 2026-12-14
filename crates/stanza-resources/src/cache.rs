//! Local resource cache layout, path-traversal guards, and installed model inventory.

// DD:DQ-54 — Implements ResourceCache path validation, InstalledInventory scanning, and pure table formatting.
// DD:DQ-47 — Ensures cache and inventory types are deterministic (BTreeMap) and Send + Sync.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::error::{Result, StanzaError};

use crate::config::ResourceConfig;
use crate::lang::lookup_lang_name;
use crate::manifest::ResourceManifest;

/// Standard manifest filename stored directly inside `model_dir`.
pub const RESOURCES_MANIFEST_FILENAME: &str = "resources.json";

/// Standard default package archive filename stored inside `<model_dir>/<lang>/`.
pub const DEFAULT_ZIP_FILENAME: &str = "default.zip";

/// Standard model file extension used in Stanza's local cache layout.
pub const MODEL_FILE_EXTENSION: &str = "pt";

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to ResourceCache.
/// Safe local cache layout manager for downloaded Stanza resources.
///
/// Enforces the canonical `<model_dir>/<lang>/<processor>/<package>.pt` directory layout and
/// rejects path-traversal segments (`..`, `/`, `\`, NUL) with [`StanzaError::Resource`] (`E201`).
///
/// # Thread Safety
///
/// `ResourceCache` is `Clone + Send + Sync`.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Validates every path component before joining paths rather than formatting raw string paths.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_resources::ResourceCache;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let cache = ResourceCache::new("/tmp/stanza-cache");
/// let path = cache.model_path("en", "pos", "ewt")?;
/// assert!(path.ends_with("en/pos/ewt.pt"));
/// assert!(cache.model_path("../escape", "pos", "ewt").is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceCache {
    root_dir: PathBuf,
}

impl ResourceCache {
    /// Creates a cache handle rooted at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    /// Creates a cache handle using [`ResourceConfig::model_dir`].
    pub fn from_config(config: &ResourceConfig) -> Self {
        Self::new(config.model_dir().to_path_buf())
    }

    /// Returns the local cache root directory (`model_dir`).
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns the local path to `<model_dir>/resources.json`.
    pub fn resources_json_path(&self) -> PathBuf {
        self.root_dir.join(RESOURCES_MANIFEST_FILENAME)
    }

    /// Returns the local directory path `<model_dir>/<lang>`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if `lang` is empty or contains
    /// path separators, `.`/`..`, null bytes, or control characters.
    pub fn lang_dir(&self, lang: &str) -> Result<PathBuf> {
        let safe_lang = validate_path_segment("language", lang)?;
        Ok(self.root_dir.join(safe_lang))
    }

    // DD:DQ-59 — Exposes default_zip_path alongside validated model cache paths.
    /// Returns the local path `<model_dir>/<lang>/default.zip`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if `lang` fails path-segment validation.
    pub fn default_zip_path(&self, lang: &str) -> Result<PathBuf> {
        Ok(self.lang_dir(lang)?.join(DEFAULT_ZIP_FILENAME))
    }

    /// Returns the local directory path `<model_dir>/<lang>/<processor>`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if `lang` or `processor` fails
    /// path-segment validation.
    pub fn processor_dir(&self, lang: &str, processor: &str) -> Result<PathBuf> {
        let safe_proc = validate_path_segment("processor", processor)?;
        Ok(self.lang_dir(lang)?.join(safe_proc))
    }

    /// Returns the local model file path `<model_dir>/<lang>/<processor>/<package>.pt`.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if `lang`, `processor`, or `package`
    /// fails path-segment validation.
    pub fn model_path(&self, lang: &str, processor: &str, package: &str) -> Result<PathBuf> {
        let safe_pkg = validate_path_segment("package", package)?;
        Ok(self
            .processor_dir(lang, processor)?
            .join(format!("{safe_pkg}.{MODEL_FILE_EXTENSION}")))
    }

    /// Returns `true` if `<model_dir>/resources.json` exists as a regular file.
    pub fn has_manifest(&self) -> bool {
        self.resources_json_path().is_file()
    }

    /// Returns `true` if `<model_dir>/<lang>/default.zip` exists as a regular file.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if `lang` fails path-segment validation.
    pub fn has_default_zip(&self, lang: &str) -> Result<bool> {
        Ok(self.default_zip_path(lang)?.is_file())
    }

    /// Returns `true` if `<model_dir>/<lang>/<processor>/<package>.pt` exists as a regular file.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Resource`] (`E201`) if any segment fails path-segment validation.
    pub fn has_model(&self, lang: &str, processor: &str, package: &str) -> Result<bool> {
        Ok(self.model_path(lang, processor, package)?.is_file())
    }

    /// Scans `root_dir` and returns a deterministic [`InstalledInventory`] of all locally
    /// installed Stanza models.
    ///
    /// - If `root_dir` does not exist, returns an empty [`InstalledInventory`] (`Ok`).
    /// - Skips `resources.json` and non-directory files (such as `default.zip`).
    /// - Reports processor directories that contain no `.pt` files with `package: None`
    ///   and the recursive byte size of files inside that directory.
    /// - Resolves display `lang_name` using `<root_dir>/resources.json` first when valid,
    ///   falling back to the static [`crate::lang::LanguageCatalog`] and finally the raw `lang` code.
    ///
    /// # Errors
    ///
    /// Returns [`StanzaError::Io`] (`E001`) if an existing directory or file metadata cannot be read.
    pub fn list_installed(&self) -> Result<InstalledInventory> {
        if !self.root_dir.exists() {
            return Ok(InstalledInventory {
                root_dir: self.root_dir.clone(),
                languages: BTreeMap::new(),
            });
        }

        let manifest = load_optional_manifest(&self.resources_json_path());
        let lang_entries = read_sorted_dir_entries(&self.root_dir)?;
        let mut languages: BTreeMap<String, InstalledLanguage> = BTreeMap::new();

        for (lang, lang_path) in lang_entries {
            if lang == RESOURCES_MANIFEST_FILENAME || !lang_path.is_dir() {
                continue;
            }

            let lang_name = resolve_display_lang_name(&lang, manifest.as_ref());
            let proc_entries = read_sorted_dir_entries(&lang_path)?;
            let mut models: Vec<InstalledModel> = Vec::new();

            for (processor, proc_path) in proc_entries {
                if !proc_path.is_dir() {
                    continue;
                }

                let child_entries = read_sorted_dir_entries(&proc_path)?;
                let mut pt_files: Vec<(String, PathBuf)> = Vec::new();
                for (fname, fpath) in child_entries {
                    if let Some(stem) = fname.strip_suffix(".pt")
                        && fpath.is_file()
                    {
                        pt_files.push((stem.to_owned(), fpath));
                    }
                }

                if !pt_files.is_empty() {
                    for (package, fpath) in pt_files {
                        let meta = std::fs::metadata(&fpath).map_err(|err| {
                            StanzaError::io("stat model file", Some(fpath.clone()), err)
                        })?;
                        models.push(InstalledModel {
                            processor: processor.clone(),
                            package: Some(package),
                            path: fpath,
                            size_bytes: meta.len(),
                        });
                    }
                } else {
                    let size_bytes = recursive_dir_size_bytes(&proc_path)?;
                    models.push(InstalledModel {
                        processor,
                        package: None,
                        path: proc_path,
                        size_bytes,
                    });
                }
            }

            if !models.is_empty() {
                languages.insert(
                    lang.clone(),
                    InstalledLanguage {
                        lang,
                        lang_name,
                        models,
                    },
                );
            }
        }

        Ok(InstalledInventory {
            root_dir: self.root_dir.clone(),
            languages,
        })
    }
}

/// Metadata for a single locally installed model file or non-`.pt` processor directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InstalledModel {
    processor: String,
    package: Option<String>,
    path: PathBuf,
    size_bytes: u64,
}

impl InstalledModel {
    /// Returns the processor subdirectory name (for example `"pos"`, `"pretrain"`).
    pub fn processor(&self) -> &str {
        &self.processor
    }

    /// Returns the model package name (`.pt` stem), or `None` when reporting a non-`.pt` directory.
    pub fn package(&self) -> Option<&str> {
        self.package.as_deref()
    }

    /// Returns the filesystem path to the `.pt` file or processor directory.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the file size in bytes (or recursive directory size when `package()` is `None`).
    pub const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }
}

/// Collection of locally installed models for a single language directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InstalledLanguage {
    lang: String,
    lang_name: String,
    models: Vec<InstalledModel>,
}

impl InstalledLanguage {
    /// Returns the language directory code (for example `"en"`, `"zh-hans"`).
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Returns the resolved display name for this language.
    pub fn lang_name(&self) -> &str {
        &self.lang_name
    }

    /// Returns the deterministically sorted list of installed models for this language.
    pub fn models(&self) -> &[InstalledModel] {
        &self.models
    }

    /// Returns the total byte size of all installed models under this language.
    pub fn total_size_bytes(&self) -> u64 {
        self.models.iter().map(InstalledModel::size_bytes).sum()
    }
}

/// Deterministic snapshot of all locally installed Stanza models under a cache root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InstalledInventory {
    root_dir: PathBuf,
    languages: BTreeMap<String, InstalledLanguage>,
}

impl InstalledInventory {
    /// Returns the scanned cache root directory.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns all installed languages keyed by language code in sorted order.
    pub fn languages(&self) -> &BTreeMap<String, InstalledLanguage> {
        &self.languages
    }

    /// Looks up installed models for a specific language directory code.
    pub fn language(&self, lang: &str) -> Option<&InstalledLanguage> {
        self.languages.get(lang)
    }

    /// Returns `true` if no installed models were found.
    pub fn is_empty(&self) -> bool {
        self.model_count() == 0
    }

    /// Returns the total number of installed model entries across all languages.
    pub fn model_count(&self) -> usize {
        self.languages.values().map(|l| l.models.len()).sum()
    }

    /// Returns the total byte size across all installed models.
    pub fn total_size_bytes(&self) -> u64 {
        self.languages
            .values()
            .map(InstalledLanguage::total_size_bytes)
            .sum()
    }

    // DD:DQ-59 — Reports non-.pt directories and formats 5-column aligned table without trailing newline.
    /// Formats the installed inventory as a deterministic 5-column aligned table matching
    /// upstream `stanza.resources.list_installed`, without a trailing newline.
    pub fn format_installed(&self) -> String {
        if self.is_empty() {
            return format!("No models found under {}", self.root_dir.display());
        }

        const HEADERS: [&str; 5] = ["Language", "Code", "Processor", "Package", "Size"];
        const SEP: &str = "  ";

        let mut rows: Vec<[String; 5]> = Vec::new();
        for lang_entry in self.languages.values() {
            for model in &lang_entry.models {
                rows.push([
                    lang_entry.lang_name.clone(),
                    lang_entry.lang.clone(),
                    model.processor.clone(),
                    model
                        .package
                        .clone()
                        .unwrap_or_else(|| "(directory)".to_owned()),
                    format_human_size(model.size_bytes),
                ]);
            }
        }

        let mut widths = [0usize; 5];
        for (i, header) in HEADERS.iter().enumerate() {
            widths[i] = header.chars().count();
        }
        for row in &rows {
            for (i, value) in row.iter().enumerate() {
                widths[i] = widths[i].max(value.chars().count());
            }
        }

        let header_line = HEADERS
            .iter()
            .enumerate()
            .map(|(i, h)| pad_right(h, widths[i]))
            .collect::<Vec<_>>()
            .join(SEP);
        let rule_line = widths
            .iter()
            .map(|&w| "-".repeat(w))
            .collect::<Vec<_>>()
            .join(SEP);

        let mut lines: Vec<String> = Vec::with_capacity(rows.len() + 6);
        lines.push(self.root_dir.display().to_string());
        lines.push(header_line);
        lines.push(rule_line);

        let mut prev_lang: Option<&str> = None;
        for row in &rows {
            if let Some(prev) = prev_lang
                && prev != row[1]
            {
                lines.push(String::new());
            }
            prev_lang = Some(row[1].as_str());
            let formatted_row = row
                .iter()
                .enumerate()
                .map(|(i, v)| pad_right(v, widths[i]))
                .collect::<Vec<_>>()
                .join(SEP);
            lines.push(formatted_row);
        }

        lines.push(format!(
            "  ({} model(s), {})",
            self.model_count(),
            format_human_size(self.total_size_bytes())
        ));

        lines.join("\n")
    }
}

pub(crate) fn validate_path_segment<'a>(label: &str, value: &'a str) -> Result<&'a str> {
    if value.is_empty()
        || value.trim().is_empty()
        || value == "."
        || value == ".."
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0')
        || value.chars().any(char::is_control)
    {
        return Err(StanzaError::resource(format!(
            "invalid {label} path segment '{value}'"
        )));
    }

    let mut components = Path::new(value).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(value),
        _ => Err(StanzaError::resource(format!(
            "invalid {label} path segment '{value}'"
        ))),
    }
}

fn load_optional_manifest(manifest_path: &Path) -> Option<ResourceManifest> {
    if !manifest_path.is_file() {
        return None;
    }
    ResourceManifest::load_file(manifest_path).ok()
}

fn resolve_display_lang_name(lang: &str, manifest: Option<&ResourceManifest>) -> String {
    if let Some(manifest) = manifest
        && let Ok((_, res)) = manifest.resolve_lang(lang)
        && let Some(name) = res.lang_name()
    {
        return name.to_owned();
    }
    if let Some(name) = lookup_lang_name(lang) {
        return name.to_owned();
    }
    lang.to_owned()
}

fn read_sorted_dir_entries(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let read_dir = std::fs::read_dir(dir)
        .map_err(|err| StanzaError::io("read directory", Some(dir.to_path_buf()), err))?;

    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry_res in read_dir {
        let entry = entry_res
            .map_err(|err| StanzaError::io("read directory entry", Some(dir.to_path_buf()), err))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        entries.push((name, entry.path()));
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(entries)
}

fn recursive_dir_size_bytes(dir: &Path) -> Result<u64> {
    let mut total: u64 = 0;
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];

    while let Some(current) = stack.pop() {
        let entries = read_sorted_dir_entries(&current)?;
        for (_, path) in entries {
            let meta = std::fs::symlink_metadata(&path)
                .map_err(|err| StanzaError::io("stat file", Some(path.clone()), err))?;
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }

    Ok(total)
}

fn format_human_size(nbytes: u64) -> String {
    let mut value = nbytes as f64;
    for unit in ["B", "KB", "MB", "GB", "TB"] {
        if value < 1024.0 || unit == "TB" {
            return format!("{value:.1} {unit}");
        }
        value /= 1024.0;
    }
    format!("{value:.1} TB")
}

fn pad_right(s: &str, width: usize) -> String {
    let len = s.chars().count();
    if len >= width {
        s.to_owned()
    } else {
        let mut out = String::with_capacity(s.len() + (width - len));
        out.push_str(s);
        for _ in 0..(width - len) {
            out.push(' ');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    fn fresh_temp_dir(label: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "stanza-resf-resources-cache-{label}-{}-{n}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cache_and_inventory_types_are_send_and_sync() {
        assert_send_sync::<ResourceCache>();
        assert_send_sync::<InstalledModel>();
        assert_send_sync::<InstalledLanguage>();
        assert_send_sync::<InstalledInventory>();
    }

    #[test]
    fn path_assembly_and_traversal_guards() {
        let cfg = ResourceConfig::new("/opt/stanza-cache");
        let cache = ResourceCache::from_config(&cfg);
        assert_eq!(cache.root_dir(), Path::new("/opt/stanza-cache"));
        assert_eq!(
            cache.resources_json_path(),
            Path::new("/opt/stanza-cache/resources.json")
        );
        assert_eq!(
            cache.lang_dir("en").unwrap(),
            Path::new("/opt/stanza-cache/en")
        );
        assert_eq!(
            cache.default_zip_path("zh-hans").unwrap(),
            Path::new("/opt/stanza-cache/zh-hans/default.zip")
        );
        assert_eq!(
            cache.processor_dir("en", "pos").unwrap(),
            Path::new("/opt/stanza-cache/en/pos")
        );
        assert_eq!(
            cache.model_path("en", "pos", "combined_charlm").unwrap(),
            Path::new("/opt/stanza-cache/en/pos/combined_charlm.pt")
        );

        let bad_segments = [
            "", "   ", ".", "..", "../en", "en/pos", "en\\pos", "en\0pos", "en\npos",
        ];
        for bad in bad_segments {
            assert_eq!(cache.lang_dir(bad).unwrap_err().code(), "E201");
            assert_eq!(cache.default_zip_path(bad).unwrap_err().code(), "E201");
            assert_eq!(cache.processor_dir("en", bad).unwrap_err().code(), "E201");
            assert_eq!(
                cache.model_path("en", "pos", bad).unwrap_err().code(),
                "E201"
            );
        }
    }

    #[test]
    fn list_installed_handles_missing_dir_stray_files_and_directory_entries() {
        let nonexistent = std::env::temp_dir().join(format!(
            "stanza-resf-resources-missing-dir-{}",
            std::process::id()
        ));
        let missing_cache = ResourceCache::new(&nonexistent);
        let empty = missing_cache.list_installed().unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.model_count(), 0);
        assert_eq!(empty.total_size_bytes(), 0);
        assert_eq!(
            empty.format_installed(),
            format!("No models found under {}", nonexistent.display())
        );

        let root = fresh_temp_dir("inventory");
        let manifest_json = r#"{
  "url": "https://example.org/{lang}/{filename}",
  "de": { "lang_name": "German" },
  "en": { "lang_name": "English" }
}"#;
        std::fs::write(root.join("resources.json"), manifest_json).unwrap();
        std::fs::create_dir_all(root.join("en/pos")).unwrap();
        std::fs::write(root.join("en/pos/ewt.pt"), vec![b'a'; 2048]).unwrap();
        std::fs::write(root.join("en/default.zip"), vec![b'z'; 999]).unwrap();
        std::fs::create_dir_all(root.join("en/pretrain/nested")).unwrap();
        std::fs::write(root.join("en/pretrain/nested/model.bin"), vec![b'b'; 512]).unwrap();
        std::fs::create_dir_all(root.join("de/tokenize")).unwrap();
        std::fs::write(root.join("de/tokenize/gsd.pt"), vec![b'c'; 1024]).unwrap();
        // Language absent from resources.json falls back to static catalog ("ko" -> "Korean").
        std::fs::create_dir_all(root.join("ko/pos")).unwrap();
        std::fs::write(root.join("ko/pos/kaist.pt"), vec![b'd'; 256]).unwrap();

        let cache = ResourceCache::new(&root);
        assert!(cache.has_manifest());
        assert!(cache.has_default_zip("en").unwrap());
        assert!(cache.has_model("en", "pos", "ewt").unwrap());
        assert!(!cache.has_model("en", "pos", "missing").unwrap());

        let inventory = cache.list_installed().unwrap();
        assert_eq!(inventory.model_count(), 4);
        assert_eq!(inventory.total_size_bytes(), 2048 + 512 + 1024 + 256);

        let de = inventory.language("de").unwrap();
        assert_eq!(de.lang_name(), "German");
        assert_eq!(de.models().len(), 1);

        let en = inventory.language("en").unwrap();
        assert_eq!(en.lang_name(), "English");
        assert_eq!(en.models().len(), 2);
        assert_eq!(en.models()[0].processor(), "pos");
        assert_eq!(en.models()[0].package(), Some("ewt"));
        assert_eq!(en.models()[0].size_bytes(), 2048);
        assert_eq!(en.models()[1].processor(), "pretrain");
        assert_eq!(en.models()[1].package(), None);
        assert_eq!(en.models()[1].size_bytes(), 512);

        let ko = inventory.language("ko").unwrap();
        assert_eq!(ko.lang_name(), "Korean");

        let table = inventory.format_installed();
        assert!(!table.ends_with('\n'));
        assert!(table.contains("Language  Code  Processor  Package      Size"));
        assert!(table.contains("(directory)"));
        assert!(table.contains("2.0 KB"));
        assert!(table.contains("512.0 B"));
        assert!(table.contains("  (4 model(s), 3.8 KB)"));
        // Deterministic repeated formatting.
        assert_eq!(table, inventory.format_installed());

        // Blank line separator appears between languages.
        assert!(table.contains("\n\n"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_installed_propagates_io_error_when_root_is_regular_file() {
        let root = fresh_temp_dir("io-err");
        let file_path = root.join("not_a_dir");
        std::fs::write(&file_path, b"hello").unwrap();

        let cache = ResourceCache::new(&file_path);
        let err = cache.list_installed().unwrap_err();
        assert_eq!(err.code(), "E001");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn human_size_matches_upstream_formatting() {
        assert_eq!(format_human_size(0), "0.0 B");
        assert_eq!(format_human_size(512), "512.0 B");
        assert_eq!(format_human_size(2048), "2.0 KB");
        assert_eq!(format_human_size(3 * 1024 * 1024), "3.0 MB");
        assert_eq!(format_human_size(1024 * 1024 * 1024), "1.0 GB");
    }
}
