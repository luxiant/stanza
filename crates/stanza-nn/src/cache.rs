//! Two-stage key-level singleflight shared foundation model cache (`FoundationCache`).
//!
//! Built purely on `std::sync::{Arc, RwLock, Mutex}` and `std::collections::BTreeMap`
//! without any external locking crates. Holds the global `RwLock` only briefly
//! during key lookup/slot registration while performing disk I/O and tensor loading inside
//! per-key `Mutex` slots so distinct models load concurrently without global lock contention.

// DD:DQ-127 — Implements std-only two-stage key-level singleflight FoundationCache with E403 poison handling and failure non-caching.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

use stanza_resf_infra::{Result, StanzaError};

use crate::charlm::CharLm;
use crate::device::{ComputeDevice, DeviceKind};
use crate::pretrain::Pretrain;
use crate::transformer::ContextualEmbedder;
use crate::weights::CheckpointLoadOptions;

/// Composite deterministic cache key pairing a canonicalized path/identifier with a [`DeviceKind`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct CacheKey {
    /// Canonicalized file path or logical model identifier.
    pub identifier: String,
    /// Target compute device kind and ordinal.
    pub device_kind: DeviceKind,
}

impl CacheKey {
    /// Creates a [`CacheKey`] from a filesystem `path` and execution `device`.
    ///
    /// Canonicalizes existing paths via [`std::fs::canonicalize`] so equivalent relative/symlink
    /// paths share a single cache entry; falls back to the normalized display string if the path
    /// does not yet exist on disk.
    pub fn from_path(path: impl AsRef<Path>, device: &ComputeDevice) -> Self {
        let path_ref = path.as_ref();
        let canonical = std::fs::canonicalize(path_ref)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| path_ref.to_string_lossy().into_owned());
        Self {
            identifier: canonical,
            device_kind: device.kind(),
        }
    }

    /// Creates a [`CacheKey`] from a logical model identifier (e.g., `"bert-base-cased"`) and `device`.
    pub fn from_identifier(identifier: impl Into<String>, device: &ComputeDevice) -> Self {
        Self {
            identifier: identifier.into(),
            device_kind: device.kind(),
        }
    }

    /// Creates a [`CacheKey`] from an identifier and explicit [`DeviceKind`].
    pub fn with_device_kind(identifier: impl Into<String>, device_kind: DeviceKind) -> Self {
        Self {
            identifier: identifier.into(),
            device_kind,
        }
    }

    fn device_sort_key(&self) -> (u8, usize) {
        match self.device_kind {
            DeviceKind::Cpu => (0, 0),
            DeviceKind::Cuda(ord) => (1, ord),
            DeviceKind::Metal(ord) => (2, ord),
        }
    }
}

impl Ord for CacheKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.identifier
            .cmp(&other.identifier)
            .then_with(|| self.device_sort_key().cmp(&other.device_sort_key()))
    }
}

impl PartialOrd for CacheKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Snapshot of populated entry counts inside a [`FoundationCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct CacheStats {
    /// Number of loaded [`Pretrain`] entries.
    pub pretrain_entries: usize,
    /// Number of loaded [`CharLm`] entries.
    pub charlm_entries: usize,
    /// Number of loaded [`ContextualEmbedder`] entries.
    pub embedder_entries: usize,
    /// Sum of all populated entries across all three slots.
    pub total_entries: usize,
}

struct SingleflightSlot<V: ?Sized> {
    value: Mutex<Option<Arc<V>>>,
}

impl<V: ?Sized> SingleflightSlot<V> {
    fn new() -> Self {
        Self {
            value: Mutex::new(None),
        }
    }
}

struct SlotTable<V: ?Sized> {
    entries: RwLock<BTreeMap<CacheKey, Arc<SingleflightSlot<V>>>>,
}

impl<V: ?Sized> Default for SlotTable<V> {
    fn default() -> Self {
        Self {
            entries: RwLock::new(BTreeMap::new()),
        }
    }
}

impl<V: ?Sized> SlotTable<V> {
    fn get_or_create_slot(&self, key: CacheKey) -> Result<Arc<SingleflightSlot<V>>> {
        {
            let read = self
                .entries
                .read()
                .map_err(|_| StanzaError::checkpoint("foundation cache read lock poisoned"))?;
            if let Some(slot) = read.get(&key) {
                return Ok(Arc::clone(slot));
            }
        }
        let mut write = self
            .entries
            .write()
            .map_err(|_| StanzaError::checkpoint("foundation cache write lock poisoned"))?;
        let slot = write
            .entry(key)
            .or_insert_with(|| Arc::new(SingleflightSlot::new()));
        Ok(Arc::clone(slot))
    }

    fn get_or_try_load<F>(&self, key: CacheKey, loader: F) -> Result<Arc<V>>
    where
        F: FnOnce() -> Result<Arc<V>>,
    {
        // Stage 1: short global RwLock lookup/registration to obtain the per-key Mutex slot.
        let slot = self.get_or_create_slot(key)?;

        // Stage 2: serialize only concurrent callers requesting the exact same key.
        let mut guard = slot
            .value
            .lock()
            .map_err(|_| StanzaError::checkpoint("foundation cache entry lock poisoned"))?;
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }

        // Loading failure returns immediately while leaving `*guard` as `None` (no corrupt caching).
        let loaded = loader()?;
        *guard = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn insert(&self, key: CacheKey, value: Arc<V>) -> Result<()> {
        let slot = self.get_or_create_slot(key)?;
        let mut guard = slot
            .value
            .lock()
            .map_err(|_| StanzaError::checkpoint("foundation cache entry lock poisoned"))?;
        *guard = Some(value);
        Ok(())
    }

    fn populated_count(&self) -> Result<usize> {
        let read = self
            .entries
            .read()
            .map_err(|_| StanzaError::checkpoint("foundation cache read lock poisoned"))?;
        let mut count = 0usize;
        for slot in read.values() {
            let guard = slot
                .value
                .lock()
                .map_err(|_| StanzaError::checkpoint("foundation cache entry lock poisoned"))?;
            if guard.is_some() {
                count += 1;
            }
        }
        Ok(count)
    }

    fn clear(&self) -> Result<()> {
        let mut write = self
            .entries
            .write()
            .map_err(|_| StanzaError::checkpoint("foundation cache write lock poisoned"))?;
        write.clear();
        Ok(())
    }
}

struct FoundationCacheInner {
    pretrains: SlotTable<Pretrain>,
    charlms: SlotTable<CharLm>,
    embedders: SlotTable<dyn ContextualEmbedder>,
}

// DD:DQ-269 — Adds 4-part Rustdoc and offline example to FoundationCache.
/// Two-stage key-level singleflight cache sharing [`Pretrain`], [`CharLm`], and
/// [`ContextualEmbedder`] instances across processors and multilingual pipelines.
///
/// # Errors
///
/// Cache lookup and insertion methods propagate loader errors or [`StanzaError::Layer`] (`E404`)
/// if an internal lock is poisoned.
///
/// # Thread Safety
///
/// `FoundationCache` is `Clone + Send + Sync + 'static`. The table lock is held only briefly
/// during slot lookup; concurrent callers requesting the same key deduplicate work without
/// blocking unrelated keys.
///
/// # Differences from Python Stanza (`v1.15.1`)
///
/// Replaces implicit process-global caches with an explicit handle stored in layer-4
/// `ProcessorContext` so separate pipelines can share or isolate weights deterministically.
///
/// # Examples
///
/// ```rust
/// use stanza_resf_nn::FoundationCache;
///
/// # fn main() -> stanza_resf_infra::Result<()> {
/// let cache = FoundationCache::new();
/// let stats = cache.stats()?;
/// assert_eq!(stats.pretrain_entries, 0);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FoundationCache {
    inner: Arc<FoundationCacheInner>,
}

impl Default for FoundationCache {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FoundationCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.stats() {
            Ok(stats) => f
                .debug_struct("FoundationCache")
                .field("pretrain_entries", &stats.pretrain_entries)
                .field("charlm_entries", &stats.charlm_entries)
                .field("embedder_entries", &stats.embedder_entries)
                .finish(),
            Err(_) => f
                .debug_struct("FoundationCache")
                .field("state", &"poisoned")
                .finish(),
        }
    }
}

impl FoundationCache {
    /// Creates an empty [`FoundationCache`].
    pub fn new() -> Self {
        Self {
            inner: Arc::new(FoundationCacheInner {
                pretrains: SlotTable::default(),
                charlms: SlotTable::default(),
                embedders: SlotTable::default(),
            }),
        }
    }

    /// Returns a cached [`Pretrain`] for `key`, or invokes `loader` once under the key's mutex.
    pub fn get_or_load_pretrain<F>(&self, key: CacheKey, loader: F) -> Result<Arc<Pretrain>>
    where
        F: FnOnce() -> Result<Pretrain>,
    {
        // DD:DQ-127 — Singleflight per-key loading without holding global RwLock during disk I/O.
        self.inner
            .pretrains
            .get_or_try_load(key, || loader().map(Arc::new))
    }

    /// Loads or retrieves a [`Pretrain`] from `path` using `options`.
    pub fn load_pretrain(
        &self,
        path: impl AsRef<Path>,
        options: &CheckpointLoadOptions,
    ) -> Result<Arc<Pretrain>> {
        let path_ref = path.as_ref();
        let key = CacheKey::from_path(path_ref, options.device());
        self.get_or_load_pretrain(key, || Pretrain::load(path_ref, options))
    }

    /// Returns a cached [`CharLm`] for `key`, or invokes `loader` once under the key's mutex.
    pub fn get_or_load_charlm<F>(&self, key: CacheKey, loader: F) -> Result<Arc<CharLm>>
    where
        F: FnOnce() -> Result<CharLm>,
    {
        self.inner
            .charlms
            .get_or_try_load(key, || loader().map(Arc::new))
    }

    /// Loads or retrieves a [`CharLm`] from `path` using `options`.
    pub fn load_charlm(
        &self,
        path: impl AsRef<Path>,
        options: &CheckpointLoadOptions,
    ) -> Result<Arc<CharLm>> {
        let path_ref = path.as_ref();
        let key = CacheKey::from_path(path_ref, options.device());
        self.get_or_load_charlm(key, || CharLm::load(path_ref, options))
    }

    /// Returns a cached [`ContextualEmbedder`] for `key`, or invokes `loader` once under the key's mutex.
    pub fn get_or_load_embedder<F>(
        &self,
        key: CacheKey,
        loader: F,
    ) -> Result<Arc<dyn ContextualEmbedder>>
    where
        F: FnOnce() -> Result<Arc<dyn ContextualEmbedder>>,
    {
        self.inner.embedders.get_or_try_load(key, loader)
    }

    /// Inserts or replaces a [`Pretrain`] directly under `key`.
    pub fn insert_pretrain(&self, key: CacheKey, pretrain: Arc<Pretrain>) -> Result<()> {
        self.inner.pretrains.insert(key, pretrain)
    }

    /// Inserts or replaces a [`CharLm`] directly under `key`.
    pub fn insert_charlm(&self, key: CacheKey, charlm: Arc<CharLm>) -> Result<()> {
        self.inner.charlms.insert(key, charlm)
    }

    /// Inserts or replaces a [`ContextualEmbedder`] directly under `key`.
    pub fn insert_embedder(
        &self,
        key: CacheKey,
        embedder: Arc<dyn ContextualEmbedder>,
    ) -> Result<()> {
        self.inner.embedders.insert(key, embedder)
    }

    /// Returns counts of populated entries across all three foundation model slots.
    pub fn stats(&self) -> Result<CacheStats> {
        let pretrain_entries = self.inner.pretrains.populated_count()?;
        let charlm_entries = self.inner.charlms.populated_count()?;
        let embedder_entries = self.inner.embedders.populated_count()?;
        Ok(CacheStats {
            pretrain_entries,
            charlm_entries,
            embedder_entries,
            total_entries: pretrain_entries + charlm_entries + embedder_entries,
        })
    }

    /// Removes all cached entries across all three slots.
    pub fn clear(&self) -> Result<()> {
        self.inner.pretrains.clear()?;
        self.inner.charlms.clear()?;
        self.inner.embedders.clear()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DType;
    use crate::tensor::Tensor;
    use stanza_resf_doc::vocab::Vocab;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn foundation_cache_types_are_send_sync_static() {
        assert_send_sync_static::<CacheKey>();
        assert_send_sync_static::<CacheStats>();
        assert_send_sync_static::<FoundationCache>();
    }

    fn make_dummy_pretrain(scale: f32) -> Pretrain {
        let dev = ComputeDevice::cpu();
        let vocab = Vocab::from_units(["alpha"], "en", false);
        let vals = [
            0.0f32,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            scale,
            scale * 2.0,
        ];
        let emb = Tensor::from_slice_f32(&vals, [5, 2], &dev).unwrap();
        Pretrain::from_parts(vocab, emb).unwrap()
    }

    #[test]
    fn singleflight_loads_same_key_once_distinct_keys_in_parallel_and_does_not_cache_errors() {
        let cache = FoundationCache::new();
        let dev = ComputeDevice::cpu();

        // 1. Same-key singleflight across 6 concurrent threads: loader runs strictly ONCE.
        let load_count = Arc::new(AtomicUsize::new(0));
        let start_barrier = Arc::new(Barrier::new(6));
        let same_key = CacheKey::from_identifier("en/pretrain/conll17", &dev);

        let handles: Vec<_> = (0..6)
            .map(|_| {
                let c = cache.clone();
                let k = same_key.clone();
                let counter = Arc::clone(&load_count);
                let barrier = Arc::clone(&start_barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    c.get_or_load_pretrain(k, || {
                        counter.fetch_add(1, Ordering::SeqCst);
                        Ok(make_dummy_pretrain(3.0))
                    })
                    .unwrap()
                })
            })
            .collect();

        let results: Vec<Arc<Pretrain>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(load_count.load(Ordering::SeqCst), 1);
        for res in &results[1..] {
            assert!(Arc::ptr_eq(&results[0], res));
        }

        // 2. Distinct keys load concurrently without deadlocking each other (proved via Barrier inside loaders).
        let parallel_barrier = Arc::new(Barrier::new(2));
        let k1 = CacheKey::from_identifier("fr/pretrain/a", &dev);
        let k2 = CacheKey::from_identifier("de/pretrain/b", &dev);

        let c1 = cache.clone();
        let b1 = Arc::clone(&parallel_barrier);
        let t1 = std::thread::spawn(move || {
            c1.get_or_load_pretrain(k1, || {
                b1.wait();
                Ok(make_dummy_pretrain(1.0))
            })
            .unwrap()
        });
        let c2 = cache.clone();
        let b2 = Arc::clone(&parallel_barrier);
        let t2 = std::thread::spawn(move || {
            c2.get_or_load_pretrain(k2, || {
                b2.wait();
                Ok(make_dummy_pretrain(2.0))
            })
            .unwrap()
        });
        let p1 = t1.join().unwrap();
        let p2 = t2.join().unwrap();
        assert!(!Arc::ptr_eq(&p1, &p2));

        // 3. Failure is NOT cached; subsequent retry succeeds.
        let fail_key = CacheKey::from_identifier("corrupt/pretrain", &dev);
        let err = cache
            .get_or_load_pretrain(fail_key.clone(), || {
                Err(StanzaError::checkpoint("simulated load failure"))
            })
            .unwrap_err();
        assert_eq!(err.code(), "E403");
        assert_eq!(cache.stats().unwrap().pretrain_entries, 3);

        let recovered = cache
            .get_or_load_pretrain(fail_key, || Ok(make_dummy_pretrain(9.0)))
            .unwrap();
        assert_eq!(
            recovered.lookup("alpha").unwrap().to_vec_f32().unwrap(),
            vec![9.0, 18.0]
        );
        assert_eq!(cache.stats().unwrap().pretrain_entries, 4);

        // 4. Device separation in CacheKey.
        let cpu_key = CacheKey::with_device_kind("shared/model", DeviceKind::Cpu);
        let cuda0_key = CacheKey::with_device_kind("shared/model", DeviceKind::Cuda(0));
        assert_ne!(cpu_key, cuda0_key);
        let a = cache
            .get_or_load_pretrain(cpu_key, || Ok(make_dummy_pretrain(5.0)))
            .unwrap();
        let b = cache
            .get_or_load_pretrain(cuda0_key, || Ok(make_dummy_pretrain(6.0)))
            .unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(cache.stats().unwrap().pretrain_entries, 6);

        // Clear empties all slots.
        cache.clear().unwrap();
        assert_eq!(cache.stats().unwrap().total_entries, 0);

        // Ensure unused DType import warning doesn't occur.
        let _ = DType::F32;
    }
}
