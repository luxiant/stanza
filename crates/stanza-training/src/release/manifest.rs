//! Deterministic Stanford Stanza `resources_<ver>.json` release manifest builder and atomic
//! writer.
//!
//! Mirrors `stanza/resources/prepare_resources.py` cleanly in pure Rust without duplicating
//! manifest or checksum logic:
//! - Enforces layer-3 `ResourceCache` path-segment guards (`E201`) for every language,
//!   processor, and package identifier.
//! - Computes MD5 digests via layer-3 `md5_file` for single files (`.pt`, `.safetensors`,
//!   `default.zip`) and deterministic relative-path-sorted streaming `Md5Hasher` over
//!   `(relative_posix_path + NUL + file_bytes)` for canonical `safetensors` bundle directories.
//! - Applies upstream `carry_alternate` rolling-release rules for both `alternate_md5` and
//!   `alternate_default_md5` when `previous_manifest` is supplied and `clear_alternate_md5 == false`.
//! - Validates the complete `ResourceManifest` via `ResourceManifest::validate` (`E202`)
//!   before returning or atomically writing via temporary file rename.

// DD:DQ-236 — Implements deterministic release manifest builder reusing layer-3 Md5Hasher, ResourceCache guards, and ResourceManifest::validate.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use stanza_resf_infra::constants::RESOURCES_VERSION;
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::BUNDLE_WEIGHTS_FILENAME;
use stanza_resf_resources::{
    LanguageManifestEntry, LanguageResources, Md5Hasher, ModelDependency, ModelEntry,
    PackageProcessors, ResourceCache, ResourceManifest, STREAM_BUFFER_SIZE, lookup_lang_name,
    md5_file,
};

/// Per-language package, default-processor, and dependency specification consumed by
/// [`build_resource_manifest`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LanguageReleaseSpec {
    /// Optional explicit human-readable language display name (`None` falls back to layer-3
    /// [`lookup_lang_name`]; omitted for `"multilingual"` unless explicitly provided).
    pub lang_name: Option<String>,
    /// Named package processor mappings (e.g., `"default"`, `"ewt"`).
    pub packages: BTreeMap<String, PackageProcessors>,
    /// Optional `default_processors` mapping.
    pub default_processors: Option<PackageProcessors>,
    /// Optional auxiliary model dependencies keyed by `processor -> package -> Vec<ModelDependency>`.
    pub dependencies: BTreeMap<String, BTreeMap<String, Vec<ModelDependency>>>,
}

impl LanguageReleaseSpec {
    /// Creates an empty [`LanguageReleaseSpec`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Self::lang_name`].
    pub fn with_lang_name(mut self, name: impl Into<String>) -> Self {
        self.lang_name = Some(name.into());
        self
    }

    /// Inserts a named package processor mapping.
    pub fn with_package(mut self, name: impl Into<String>, processors: PackageProcessors) -> Self {
        self.packages.insert(name.into(), processors);
        self
    }

    /// Sets [`Self::default_processors`].
    pub fn with_default_processors(mut self, processors: PackageProcessors) -> Self {
        self.default_processors = Some(processors);
        self
    }

    /// Declares auxiliary dependencies for `(processor, package)`.
    pub fn with_dependencies(
        mut self,
        processor: impl Into<String>,
        package: impl Into<String>,
        deps: Vec<ModelDependency>,
    ) -> Self {
        self.dependencies
            .entry(processor.into())
            .or_default()
            .insert(package.into(), deps);
        self
    }
}

/// Configuration driving [`build_resource_manifest`] and [`write_resource_manifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ManifestBuildConfig {
    /// Remote model download URL template stored in `resources["url"]`.
    pub url: String,
    /// Logical Stanza resources version label (e.g., `"1.15.1"`).
    pub resources_version: String,
    /// Per-language release specifications keyed by canonical language code.
    pub languages: BTreeMap<String, LanguageReleaseSpec>,
    /// Dynamic language aliases (`alias -> target_lang`) written into the manifest.
    pub aliases: BTreeMap<String, String>,
    /// Optional previous release manifest used for `alternate_md5` / `alternate_default_md5`
    /// rolling-release carry-over (`prepare_resources.py::carry_alternate`).
    pub previous_manifest: Option<ResourceManifest>,
    /// When `true`, clears all `alternate_md5` and `alternate_default_md5` fields instead of
    /// carrying them over from [`Self::previous_manifest`] (default `false`).
    pub clear_alternate_md5: bool,
}

impl ManifestBuildConfig {
    /// Creates a [`ManifestBuildConfig`] with the given remote URL template and
    /// [`RESOURCES_VERSION`].
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            resources_version: RESOURCES_VERSION.to_string(),
            languages: BTreeMap::new(),
            aliases: BTreeMap::new(),
            previous_manifest: None,
            clear_alternate_md5: false,
        }
    }

    /// Sets [`Self::resources_version`].
    pub fn with_resources_version(mut self, version: impl Into<String>) -> Self {
        self.resources_version = version.into();
        self
    }

    /// Registers a concrete language release specification.
    pub fn with_language(mut self, lang: impl Into<String>, spec: LanguageReleaseSpec) -> Self {
        self.languages.insert(lang.into(), spec);
        self
    }

    /// Registers a dynamic language alias (`alias -> target`).
    pub fn with_alias(mut self, alias: impl Into<String>, target: impl Into<String>) -> Self {
        self.aliases.insert(alias.into(), target.into());
        self
    }

    /// Attaches a previous [`ResourceManifest`] for rolling-release alternate MD5 carry-over.
    pub fn with_previous_manifest(mut self, previous: ResourceManifest) -> Self {
        self.previous_manifest = Some(previous);
        self
    }

    /// Sets [`Self::clear_alternate_md5`].
    pub const fn with_clear_alternate_md5(mut self, clear: bool) -> Self {
        self.clear_alternate_md5 = clear;
        self
    }
}

/// Summary report returned by [`build_resource_manifest`] and [`write_resource_manifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ManifestBuildReport {
    /// Resources version recorded for the build.
    pub resources_version: String,
    /// Number of concrete languages indexed in the manifest.
    pub language_count: usize,
    /// Number of dynamic language aliases included in the manifest.
    pub alias_count: usize,
    /// Total number of hashed model entries across all languages and processors.
    pub model_count: usize,
    /// Number of languages with a hashed `default.zip` archive.
    pub default_zip_count: usize,
    /// Number of model entries carrying an `alternate_md5` digest.
    pub carried_alternate_md5_count: usize,
    /// Number of languages carrying an `alternate_default_md5` digest.
    pub carried_alternate_default_md5_count: usize,
    /// Optional output path written by [`write_resource_manifest`].
    pub output_path: Option<PathBuf>,
}

impl ManifestBuildReport {
    /// Formats a deterministic, pure-string release manifest summary.
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str("=== Resource Manifest Build Summary ===\n");
        out.push_str(&format!(
            "resources_version: {} | languages: {} | aliases: {} | models: {} | default_zips: {}\n",
            self.resources_version,
            self.language_count,
            self.alias_count,
            self.model_count,
            self.default_zip_count
        ));
        out.push_str(&format!(
            "carried_alternate_md5: {} | carried_alternate_default_md5: {}\n",
            self.carried_alternate_md5_count, self.carried_alternate_default_md5_count
        ));
        if let Some(ref path) = self.output_path {
            out.push_str(&format!("output_path: {}\n", path.display()));
        }
        out
    }
}

/// Computes a deterministic 32-character lowercase hexadecimal MD5 digest for either:
/// - a single artifact file (`.pt`, `.safetensors`, `default.zip`) via layer-3 [`md5_file`], or
/// - a canonical `safetensors` bundle directory by walking all regular files in lexicographical
///   POSIX relative-path order and streaming `(rel_path_utf8 + NUL + file_bytes)` into a single
///   layer-3 [`Md5Hasher`].
pub fn compute_artifact_md5(path: impl AsRef<Path>) -> Result<String> {
    let p = path.as_ref();
    let meta = std::fs::metadata(p).map_err(|err| {
        StanzaError::io("stat model artifact for MD5", Some(p.to_path_buf()), err)
    })?;
    if meta.is_file() {
        return md5_file(p);
    }
    if !meta.is_dir() {
        return Err(StanzaError::resource(format!(
            "artifact '{}' is neither a regular file nor a bundle directory",
            p.display()
        )));
    }

    let mut rel_files: Vec<(String, PathBuf)> = Vec::new();
    let mut stack = vec![p.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry_res in std::fs::read_dir(&dir)
            .map_err(|err| StanzaError::io("read bundle dir for MD5", Some(dir.clone()), err))?
        {
            let entry = entry_res.map_err(|err| {
                StanzaError::io("read bundle dir entry for MD5", Some(dir.clone()), err)
            })?;
            let child = entry.path();
            let cmeta = entry
                .metadata()
                .map_err(|err| StanzaError::io("stat bundle file", Some(child.clone()), err))?;
            if cmeta.is_dir() {
                stack.push(child);
            } else if cmeta.is_file() {
                let rel = child.strip_prefix(p).map_err(|err| {
                    StanzaError::resource(format!(
                        "failed to strip bundle prefix from '{}': {err}",
                        child.display()
                    ))
                })?;
                let mut parts = Vec::new();
                for comp in rel.components() {
                    let s = comp.as_os_str().to_str().ok_or_else(|| {
                        StanzaError::resource(format!(
                            "bundle file '{}' has non-UTF-8 relative path",
                            child.display()
                        ))
                    })?;
                    parts.push(s);
                }
                rel_files.push((parts.join("/"), child));
            }
        }
    }
    if rel_files.is_empty() {
        return Err(StanzaError::manifest(format!(
            "safetensors bundle directory '{}' contains zero files",
            p.display()
        )));
    }
    rel_files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Md5Hasher::new();
    let mut buf = vec![0u8; STREAM_BUFFER_SIZE];
    for (rel_posix, file_path) in rel_files {
        hasher.update(rel_posix.as_bytes());
        hasher.update(&[0u8]);
        let mut f = File::open(&file_path).map_err(|err| {
            StanzaError::io("open bundle file for MD5", Some(file_path.clone()), err)
        })?;
        loop {
            let n = f.read(&mut buf).map_err(|err| {
                StanzaError::io("read bundle file for MD5", Some(file_path.clone()), err)
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }
    Ok(hasher.finalize_hex())
}

/// Applies upstream `prepare_resources.py::carry_alternate` rolling-release digest rule.
fn resolve_alternate_md5(
    new_md5: &str,
    prev_md5: Option<&str>,
    prev_alt: Option<&str>,
    clear_alternate: bool,
) -> Option<String> {
    if clear_alternate {
        return None;
    }
    let prev = prev_md5?;
    if prev != new_md5 {
        Some(prev.to_string())
    } else {
        prev_alt.map(ToOwned::to_owned)
    }
}

fn read_sorted_entries(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut out = Vec::new();
    for entry_res in std::fs::read_dir(dir)
        .map_err(|err| StanzaError::io("scan release directory", Some(dir.to_path_buf()), err))?
    {
        let entry = entry_res.map_err(|err| {
            StanzaError::io("read release directory entry", Some(dir.to_path_buf()), err)
        })?;
        let path = entry.path();
        let name = entry
            .file_name()
            .to_str()
            .map(ToOwned::to_owned)
            .ok_or_else(|| {
                StanzaError::resource(format!(
                    "non-UTF-8 directory entry encountered under '{}'",
                    dir.display()
                ))
            })?;
        out.push((name, path));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn lookup_prev_lang_resources<'a>(
    prev: Option<&'a ResourceManifest>,
    lang: &str,
) -> Option<&'a LanguageResources> {
    let manifest = prev?;
    match manifest.languages().get(lang)? {
        LanguageManifestEntry::Resources(res) => Some(res),
        _ => None,
    }
}

// DD:DQ-269 — Adds 4-part Rustdoc and no_run example to build_resource_manifest.
/// Scans `models_root` (`<models_root>/<lang>/<processor>/{<pkg>.pt, <pkg>.safetensors, <pkg>/}`)
/// and builds a validated [`ResourceManifest`] alongside a [`ManifestBuildReport`].
///
/// # Errors
///
/// - [`StanzaError::Resource`] (`E201`) on invalid or path-escaping language/processor/package segments.
/// - [`StanzaError::Manifest`] (`E202`) on empty URL, duplicate package artifacts, missing referenced
///   models, dangling/cyclic aliases, or cyclic dependencies.
/// - [`StanzaError::Io`] (`E001`) on filesystem read errors.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces `stanza/resources/prepare_resources.py` with a pure-Rust builder reusing layer-3
/// streaming MD5 verification, path-traversal guards, and [`ResourceManifest::validate`].
///
/// # Examples
///
/// ```rust,no_run
/// use stanza_resf_training::{ManifestBuildConfig, build_resource_manifest};
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let cfg = ManifestBuildConfig::new(
///     "https://example.com/{resources_version}/{lang}/{filename}",
/// );
/// let (manifest, report) = build_resource_manifest("release_models", &cfg)?;
/// manifest.validate()?;
/// assert_eq!(report.resources_version, cfg.resources_version);
/// # Ok(())
/// # }
/// ```
pub fn build_resource_manifest(
    models_root: impl AsRef<Path>,
    config: &ManifestBuildConfig,
) -> Result<(ResourceManifest, ManifestBuildReport)> {
    // DD:DQ-236 — Scans release directory, hashes artifacts deterministically, carries alternate_md5, and validates manifest.
    let root = models_root.as_ref();
    if !root.is_dir() {
        return Err(StanzaError::resource(format!(
            "models root directory '{}' does not exist or is not a directory",
            root.display()
        )));
    }
    if config.resources_version.trim().is_empty() {
        return Err(StanzaError::manifest(
            "ManifestBuildConfig.resources_version must not be empty",
        ));
    }

    let cache = ResourceCache::new(root);
    let mut manifest = ResourceManifest::new(&config.url)?;

    let mut report = ManifestBuildReport {
        resources_version: config.resources_version.clone(),
        language_count: 0,
        alias_count: 0,
        model_count: 0,
        default_zip_count: 0,
        carried_alternate_md5_count: 0,
        carried_alternate_default_md5_count: 0,
        output_path: None,
    };

    // Collect language list: explicit specs union discovered subdirectories under models_root.
    let mut lang_names: Vec<String> = config.languages.keys().cloned().collect();
    for (entry_name, entry_path) in read_sorted_entries(root)? {
        if entry_path.is_dir()
            && !config.languages.contains_key(&entry_name)
            && !config.aliases.contains_key(&entry_name)
        {
            lang_names.push(entry_name);
        }
    }
    lang_names.sort();
    lang_names.dedup();

    for lang in lang_names {
        let lang_dir = cache.lang_dir(&lang)?;
        let spec = config.languages.get(&lang);
        let prev_lang = lookup_prev_lang_resources(config.previous_manifest.as_ref(), &lang);

        let mut lang_res = LanguageResources::new();
        if let Some(explicit_name) = spec.and_then(|s| s.lang_name.as_deref()) {
            lang_res = lang_res.with_lang_name(explicit_name);
        } else if lang != "multilingual"
            && let Some(known) = lookup_lang_name(&lang)
        {
            lang_res = lang_res.with_lang_name(known);
        }

        let default_zip = cache.default_zip_path(&lang)?;
        if default_zip.is_file() {
            let zip_md5 = md5_file(&default_zip)?;
            let alt_zip = resolve_alternate_md5(
                &zip_md5,
                prev_lang.and_then(LanguageResources::default_md5),
                prev_lang.and_then(LanguageResources::alternate_default_md5),
                config.clear_alternate_md5,
            );
            lang_res = lang_res.with_default_md5(zip_md5);
            if let Some(alt) = alt_zip {
                lang_res = lang_res.with_alternate_default_md5(alt);
                report.carried_alternate_default_md5_count += 1;
            }
            report.default_zip_count += 1;
        }

        if let Some(s) = spec {
            for (pkg_name, pkg_procs) in &s.packages {
                lang_res = lang_res.with_package(pkg_name.clone(), pkg_procs.clone());
            }
            if let Some(ref dp) = s.default_processors {
                lang_res = lang_res.with_default_processors(dp.clone());
            }
        }

        if lang_dir.is_dir() {
            for (proc_name, proc_path) in read_sorted_entries(&lang_dir)? {
                if !proc_path.is_dir() {
                    continue;
                }
                let validated_proc_dir = cache.processor_dir(&lang, &proc_name)?;
                let mut seen_packages: BTreeMap<String, PathBuf> = BTreeMap::new();

                for (item_name, item_path) in read_sorted_entries(&validated_proc_dir)? {
                    let pkg_opt = if item_path.is_dir() {
                        if item_path.join(BUNDLE_WEIGHTS_FILENAME).is_file() {
                            Some(item_name)
                        } else {
                            None
                        }
                    } else if item_path.is_file() {
                        if let Some(stem) = item_name.strip_suffix(".pt") {
                            Some(stem.to_string())
                        } else {
                            item_name
                                .strip_suffix(".safetensors")
                                .map(ToOwned::to_owned)
                        }
                    } else {
                        None
                    };

                    let Some(pkg_name) = pkg_opt else {
                        continue;
                    };

                    // Enforce ResourceCache E201 path-segment guard on package identifier.
                    let _validated = cache.model_path(&lang, &proc_name, &pkg_name)?;
                    if let Some(prev_path) =
                        seen_packages.insert(pkg_name.clone(), item_path.clone())
                    {
                        return Err(StanzaError::manifest(format!(
                            "duplicate model artifact for '{lang}/{proc_name}/{pkg_name}': '{}' and '{}'",
                            prev_path.display(),
                            item_path.display()
                        )));
                    }

                    let digest = compute_artifact_md5(&item_path)?;
                    let prev_entry = prev_lang.and_then(|pl| pl.model(&proc_name, &pkg_name));
                    let alt_md5 = resolve_alternate_md5(
                        &digest,
                        prev_entry.map(ModelEntry::md5),
                        prev_entry.and_then(ModelEntry::alternate_md5),
                        config.clear_alternate_md5,
                    );

                    let mut entry = ModelEntry::new(digest);
                    if let Some(alt) = alt_md5 {
                        entry = entry.with_alternate_md5(alt);
                        report.carried_alternate_md5_count += 1;
                    }
                    if let Some(deps) = spec
                        .and_then(|s| s.dependencies.get(&proc_name))
                        .and_then(|m| m.get(&pkg_name))
                        && !deps.is_empty()
                    {
                        entry = entry.with_dependencies(deps.clone());
                    }

                    lang_res = lang_res.with_model(proc_name.clone(), pkg_name, entry);
                    report.model_count += 1;
                }
            }
        }

        manifest = manifest.with_language(lang, lang_res);
        report.language_count += 1;
    }

    for (alias, target) in &config.aliases {
        // Validate alias segment via ResourceCache to block path-escaping keys.
        let _valid_alias = cache.lang_dir(alias)?;
        manifest = manifest.with_alias(alias.clone(), target.clone());
        report.alias_count += 1;
    }

    // Strict full referential-integrity validation before returning.
    manifest.validate()?;
    Ok((manifest, report))
}

/// Builds, validates, and atomically writes `resources_<ver>.json` to `output_path` via a sibling
/// temporary file and rename.
pub fn write_resource_manifest(
    models_root: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    config: &ManifestBuildConfig,
) -> Result<(ResourceManifest, ManifestBuildReport)> {
    // DD:DQ-236 — Validates manifest and persists deterministic pretty JSON atomically.
    let (manifest, mut report) = build_resource_manifest(models_root, config)?;
    let out = output_path.as_ref();
    let json = manifest.to_json_string_pretty()?;

    let parent = out.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|err| {
        StanzaError::io(
            "create manifest output dir",
            Some(parent.to_path_buf()),
            err,
        )
    })?;
    let name = out
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("resources.json");
    let staging = parent.join(format!(".{name}.tmp_{}", std::process::id()));
    std::fs::write(&staging, json)
        .map_err(|err| StanzaError::io("write staging manifest", Some(staging.clone()), err))?;
    // DD:DQ-264 — Provides Windows fallback file removal before atomic rename onto existing targets.
    let commit_res = match std::fs::rename(&staging, out) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(err) if out.exists() => {
            std::fs::remove_file(out).map_err(|rm_err| {
                StanzaError::io(
                    "remove existing manifest before atomic replacement",
                    Some(out.to_path_buf()),
                    rm_err,
                )
            })?;
            std::fs::rename(&staging, out).map_err(|rename_err| {
                StanzaError::io(
                    &format!("commit manifest atomically after initial rename error ({err})"),
                    Some(out.to_path_buf()),
                    rename_err,
                )
            })
        }
        Err(err) => Err(StanzaError::io(
            "commit manifest atomically",
            Some(out.to_path_buf()),
            err,
        )),
    };
    if let Err(err) = commit_res {
        if std::fs::remove_file(&staging).is_err() {
            // Best-effort cleanup of staging file when atomic commit fails.
        }
        return Err(err);
    }

    report.output_path = Some(out.to_path_buf());
    Ok((manifest, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static MANIFEST_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let id = MANIFEST_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stanza_training_release_manifest_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn release_manifest_types_are_send_and_sync() {
        assert_send_sync::<LanguageReleaseSpec>();
        assert_send_sync::<ManifestBuildConfig>();
        assert_send_sync::<ManifestBuildReport>();
    }

    #[test]
    fn build_and_write_manifest_hashes_files_bundles_and_carries_alternate_md5() {
        let root = temp_dir("build");
        let models = root.join("models");
        std::fs::create_dir_all(models.join("en/tokenize")).unwrap();
        std::fs::create_dir_all(models.join("en/pos/ewt")).unwrap();
        std::fs::create_dir_all(models.join("en/pretrain")).unwrap();

        std::fs::write(models.join("en/default.zip"), b"zip-v1").unwrap();
        std::fs::write(models.join("en/tokenize/combined.pt"), b"tok-v1").unwrap();
        std::fs::write(models.join("en/pretrain/conll17.safetensors"), b"pt-v1").unwrap();
        // Canonical safetensors bundle directory for pos/ewt
        std::fs::write(
            models.join("en/pos/ewt/model.safetensors"),
            b"pos-weights-v1",
        )
        .unwrap();
        std::fs::write(models.join("en/pos/ewt/metadata.json"), b"{\"v\":1}").unwrap();

        let en_spec = LanguageReleaseSpec::new()
            .with_package(
                "default",
                PackageProcessors::new()
                    .with_processor("tokenize", "combined")
                    .with_processor("pos", "ewt"),
            )
            .with_default_processors(
                PackageProcessors::new()
                    .with_processor("tokenize", "combined")
                    .with_processor("pos", "ewt"),
            )
            .with_dependencies(
                "pos",
                "ewt",
                vec![ModelDependency::new("pretrain", "conll17")],
            );

        let url = "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}";
        let cfg1 = ManifestBuildConfig::new(url)
            .with_resources_version("1.15.1")
            .with_language("en", en_spec.clone())
            .with_alias("english", "en");

        let out_path = root.join("resources_1.15.1.json");
        let (m1, rep1) = write_resource_manifest(&models, &out_path, &cfg1).unwrap();
        assert!(out_path.is_file());
        assert_eq!(rep1.language_count, 1);
        assert_eq!(rep1.alias_count, 1);
        assert_eq!(rep1.model_count, 3);
        assert_eq!(rep1.default_zip_count, 1);
        assert_eq!(rep1.carried_alternate_md5_count, 0);
        assert_eq!(rep1.carried_alternate_default_md5_count, 0);
        assert!(rep1.format_summary().contains("resources_version: 1.15.1"));

        // Reload via layer-3 ResourceManifest::load_file and validate
        let reloaded1 = ResourceManifest::load_file(&out_path).unwrap();
        reloaded1.validate().unwrap();
        assert_eq!(reloaded1, m1);
        let (_, en_res1) = reloaded1.resolve_lang("english").unwrap();
        assert_eq!(en_res1.lang_name(), Some("English"));
        let pos_md5_v1 = en_res1.model("pos", "ewt").unwrap().md5().to_string();
        let tok_md5_v1 = en_res1
            .model("tokenize", "combined")
            .unwrap()
            .md5()
            .to_string();
        let zip_md5_v1 = en_res1.default_md5().unwrap().to_string();

        // Update pos/ewt bundle and default.zip, keep tokenize/combined unchanged -> verify carry_alternate!
        std::fs::write(
            models.join("en/pos/ewt/model.safetensors"),
            b"pos-weights-v2",
        )
        .unwrap();
        std::fs::write(models.join("en/default.zip"), b"zip-v2").unwrap();

        let cfg2 = ManifestBuildConfig::new(url)
            .with_resources_version("1.15.2")
            .with_language("en", en_spec.clone())
            .with_alias("english", "en")
            .with_previous_manifest(m1.clone());
        let (m2, rep2) = build_resource_manifest(&models, &cfg2).unwrap();
        m2.validate().unwrap();
        let (_, en_res2) = m2.resolve_lang("en").unwrap();
        assert_eq!(
            en_res2.model("pos", "ewt").unwrap().alternate_md5(),
            Some(pos_md5_v1.as_str())
        );
        assert_ne!(
            en_res2.model("pos", "ewt").unwrap().md5(),
            pos_md5_v1.as_str()
        );
        assert_eq!(
            en_res2.model("tokenize", "combined").unwrap().md5(),
            tok_md5_v1.as_str()
        );
        assert_eq!(
            en_res2
                .model("tokenize", "combined")
                .unwrap()
                .alternate_md5(),
            None
        );
        assert_eq!(en_res2.alternate_default_md5(), Some(zip_md5_v1.as_str()));
        assert_eq!(rep2.carried_alternate_md5_count, 1);
        assert_eq!(rep2.carried_alternate_default_md5_count, 1);

        // Third build with no changes preserves existing alternate_md5; clear_alternate_md5 clears it
        let cfg3 = ManifestBuildConfig::new(url)
            .with_language("en", en_spec.clone())
            .with_previous_manifest(m2.clone());
        let (m3, rep3) = build_resource_manifest(&models, &cfg3).unwrap();
        let (_, en_res3) = m3.resolve_lang("en").unwrap();
        assert_eq!(
            en_res3.model("pos", "ewt").unwrap().alternate_md5(),
            Some(pos_md5_v1.as_str())
        );
        assert_eq!(rep3.carried_alternate_md5_count, 1);

        let cfg4 = ManifestBuildConfig::new(url)
            .with_language("en", en_spec)
            .with_previous_manifest(m2)
            .with_clear_alternate_md5(true);
        let (m4, rep4) = build_resource_manifest(&models, &cfg4).unwrap();
        let (_, en_res4) = m4.resolve_lang("en").unwrap();
        assert_eq!(en_res4.model("pos", "ewt").unwrap().alternate_md5(), None);
        assert_eq!(en_res4.alternate_default_md5(), None);
        assert_eq!(rep4.carried_alternate_md5_count, 0);
        assert_eq!(rep4.carried_alternate_default_md5_count, 0);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_manifest_rejects_empty_url_cyclic_aliases_and_path_traversal() {
        let root = temp_dir("errors");
        let models = root.join("models");
        std::fs::create_dir_all(models.join("en/tokenize")).unwrap();
        std::fs::write(models.join("en/tokenize/combined.pt"), b"tok").unwrap();

        // Empty URL -> E202
        let bad_url = ManifestBuildConfig::new("   ");
        assert_eq!(
            build_resource_manifest(&models, &bad_url)
                .unwrap_err()
                .code(),
            "E202"
        );

        // Cyclic alias -> E202
        let cyc = ManifestBuildConfig::new("https://example.org/{lang}/{filename}")
            .with_alias("a", "b")
            .with_alias("b", "a");
        assert_eq!(
            build_resource_manifest(&models, &cyc).unwrap_err().code(),
            "E202"
        );

        // Path traversal in language key -> E201
        let trav = ManifestBuildConfig::new("https://example.org/{lang}/{filename}")
            .with_language("../escape", LanguageReleaseSpec::new());
        assert_eq!(
            build_resource_manifest(&models, &trav).unwrap_err().code(),
            "E201"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
