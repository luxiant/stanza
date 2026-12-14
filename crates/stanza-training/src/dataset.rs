//! Composable dataset abstractions, batching contract, and deterministic data loader.
//!
//! Adapts Burn's `burn-dataset` composable dataset and batcher abstractions to pure standard
//! library Rust and layer-5 [`stanza_resf_nn::tensor::DeterministicRng`] /
//! [`stanza_resf_nn::device::ComputeDevice`], with explicit `E511`
//! error propagation instead of out-of-bounds panics or silent zero-step epochs.

// DD:DQ-106 — Uses layer-5 RngSeed and DeterministicRng for reproducible epoch shuffling.
// DD:DQ-199 — Reports invalid dataset/loader configuration and indexing bounds via E511.
// DD:DQ-200 — Keeps all public abstractions Send + Sync without external concrete types.
// DD:DQ-202 — Implements Burn-inspired Dataset, combinators, Batcher, DataLoaderConfig, and DataLoader.

use std::marker::PhantomData;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use stanza_resf_infra::{Result, StanzaError};
use stanza_resf_nn::device::ComputeDevice;
use stanza_resf_nn::tensor::{DeterministicRng, RngSeed};

const DEFAULT_BATCH_SIZE: usize = 32;
const DEFAULT_LOADER_SEED: u64 = 42;
const SHUFFLE_DOMAIN_SALT: u64 = 0x51A2_D47A_5EED_0001;
const BATCH_ORDER_SALT: u64 = 0x51A2_BA7C_4000_0002;

/// Random-access, thread-safe dataset abstraction inspired by Burn's `Dataset`.
///
/// Unlike Burn's slice-like panic semantics, out-of-bounds indices return
/// [`StanzaError::Dataset`] (`E511`).
pub trait Dataset<T>: Send + Sync {
    /// Returns the total number of items in the dataset.
    fn len(&self) -> usize;

    /// Returns `true` when the dataset contains zero items.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieves the item at `index`, returning [`StanzaError::Dataset`] (`E511`) if `index >= self.len()`.
    fn get(&self, index: usize) -> Result<T>;

    /// Retrieves multiple items in the order given by `indices`.
    fn get_many(&self, indices: &[usize]) -> Result<Vec<T>> {
        let mut items = Vec::with_capacity(indices.len());
        for &idx in indices {
            items.push(self.get(idx)?);
        }
        Ok(items)
    }
}

impl<D, T> Dataset<T> for Arc<D>
where
    D: Dataset<T>,
{
    fn len(&self) -> usize {
        self.as_ref().len()
    }

    fn get(&self, index: usize) -> Result<T> {
        self.as_ref().get(index)
    }
}

impl<T> Dataset<T> for Arc<dyn Dataset<T>> {
    fn len(&self) -> usize {
        self.as_ref().len()
    }

    fn get(&self, index: usize) -> Result<T> {
        self.as_ref().get(index)
    }
}

impl<D, T> Dataset<T> for Box<D>
where
    D: Dataset<T>,
{
    fn len(&self) -> usize {
        self.as_ref().len()
    }

    fn get(&self, index: usize) -> Result<T> {
        self.as_ref().get(index)
    }
}

impl<T> Dataset<T> for Box<dyn Dataset<T>> {
    fn len(&self) -> usize {
        self.as_ref().len()
    }

    fn get(&self, index: usize) -> Result<T> {
        self.as_ref().get(index)
    }
}

/// Owned in-memory dataset container backed by a `Vec<T>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InMemoryDataset<T> {
    items: Vec<T>,
}

impl<T> InMemoryDataset<T> {
    /// Wraps `items` in an [`InMemoryDataset`].
    pub fn new(items: Vec<T>) -> Self {
        Self { items }
    }

    /// Returns a read-only slice of the underlying items.
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }

    /// Consumes the dataset and returns the underlying `Vec<T>`.
    pub fn into_inner(self) -> Vec<T> {
        self.items
    }
}

impl<T> Dataset<T> for InMemoryDataset<T>
where
    T: Clone + Send + Sync,
{
    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<T> {
        self.items.get(index).cloned().ok_or_else(|| {
            StanzaError::dataset(format!(
                "dataset index {index} out of bounds for length {}",
                self.items.len()
            ))
        })
    }
}

/// Lazily transforms items retrieved from an inner [`Dataset`] using a pure closure.
pub struct MappedDataset<D, F, I> {
    inner: D,
    mapper: F,
    _input: PhantomData<fn() -> I>,
}

impl<D, F, I> MappedDataset<D, F, I> {
    /// Creates a [`MappedDataset`] applying `mapper` to every item fetched from `inner`.
    pub fn new<O>(inner: D, mapper: F) -> Self
    where
        D: Dataset<I>,
        F: Fn(I) -> O + Send + Sync,
    {
        Self {
            inner,
            mapper,
            _input: PhantomData,
        }
    }

    /// Returns a reference to the wrapped dataset.
    pub fn inner(&self) -> &D {
        &self.inner
    }
}

impl<D, F, I, O> Dataset<O> for MappedDataset<D, F, I>
where
    D: Dataset<I>,
    F: Fn(I) -> O + Send + Sync,
    I: Send + Sync,
    O: Send + Sync,
{
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize) -> Result<O> {
        let item = self.inner.get(index)?;
        Ok((self.mapper)(item))
    }
}

/// Filters items of an inner [`Dataset`] by precomputing kept indices deterministically.
pub struct FilteredDataset<D, T> {
    inner: D,
    indices: Vec<usize>,
    _item: PhantomData<fn() -> T>,
}

impl<D, T> FilteredDataset<D, T>
where
    D: Dataset<T>,
{
    /// Builds a [`FilteredDataset`] retaining items for which `predicate` returns `true`.
    ///
    /// # Errors
    ///
    /// Propagates any retrieval error returned by `inner.get(index)`.
    pub fn new<P>(inner: D, predicate: P) -> Result<Self>
    where
        P: Fn(&T) -> bool,
    {
        let mut indices = Vec::new();
        for idx in 0..inner.len() {
            let item = inner.get(idx)?;
            if predicate(&item) {
                indices.push(idx);
            }
        }
        Ok(Self {
            inner,
            indices,
            _item: PhantomData,
        })
    }

    /// Returns the retained original dataset indices in ascending order.
    pub fn retained_indices(&self) -> &[usize] {
        &self.indices
    }
}

impl<D, T> Dataset<T> for FilteredDataset<D, T>
where
    D: Dataset<T>,
    T: Send + Sync,
{
    fn len(&self) -> usize {
        self.indices.len()
    }

    fn get(&self, index: usize) -> Result<T> {
        let mapped = *self.indices.get(index).ok_or_else(|| {
            StanzaError::dataset(format!(
                "filtered dataset index {index} out of bounds for length {}",
                self.indices.len()
            ))
        })?;
        self.inner.get(mapped)
    }
}

/// Deterministic index-permutation wrapper around a [`Dataset`] backed by [`DeterministicRng`].
pub struct ShuffledDataset<D, T> {
    inner: D,
    indices: Vec<usize>,
    _item: PhantomData<fn() -> T>,
}

impl<D, T> ShuffledDataset<D, T>
where
    D: Dataset<T>,
{
    /// Creates a [`ShuffledDataset`] with a deterministic permutation derived from `seed`.
    pub fn new(inner: D, seed: u64) -> Result<Self> {
        let mut indices: Vec<usize> = (0..inner.len()).collect();
        let mut rng = DeterministicRng::from_seed(RngSeed::new(seed));
        fisher_yates_shuffle(&mut indices, &mut rng)?;
        Ok(Self {
            inner,
            indices,
            _item: PhantomData,
        })
    }

    /// Creates a [`ShuffledDataset`] using a seed derived from `(base_seed, epoch)`.
    pub fn for_epoch(inner: D, base_seed: u64, epoch: u64) -> Result<Self> {
        let derived = derive_epoch_shuffle_seed(base_seed, epoch);
        Self::new(inner, derived.value())
    }

    /// Returns the shuffled index permutation.
    pub fn permutation(&self) -> &[usize] {
        &self.indices
    }
}

impl<D, T> Dataset<T> for ShuffledDataset<D, T>
where
    D: Dataset<T>,
    T: Send + Sync,
{
    fn len(&self) -> usize {
        self.indices.len()
    }

    fn get(&self, index: usize) -> Result<T> {
        let mapped = *self.indices.get(index).ok_or_else(|| {
            StanzaError::dataset(format!(
                "shuffled dataset index {index} out of bounds for length {}",
                self.indices.len()
            ))
        })?;
        self.inner.get(mapped)
    }
}

/// Assembles a vector of raw dataset items into a device-placed batch `B`.
pub trait Batcher<I, B>: Send + Sync {
    /// Collates `items` into a single batch `B` targeting `device`.
    fn batch(&self, items: Vec<I>, device: &ComputeDevice) -> Result<B>;
}

/// Configuration controlling [`DataLoader`] batching, bucketing, and deterministic shuffling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DataLoaderConfig {
    /// Maximum number of items per batch (must be `>= 1`).
    pub batch_size: usize,
    /// Optional token-budget cap per batch for length-aware NLP bucketing (`Some(0)` is rejected).
    pub max_tokens: Option<usize>,
    /// When `true`, deterministically shuffles items (or length-sorted buckets) each epoch.
    pub shuffle: bool,
    /// When `true`, drops a trailing batch smaller than `batch_size` (only when `max_tokens` is `None`).
    pub drop_last: bool,
    /// When `true`, sorts items by length before forming batches to minimize padding waste.
    pub sort_by_length: bool,
    /// Base seed combined with epoch number to derive deterministic per-epoch permutations.
    pub seed: u64,
}

impl Default for DataLoaderConfig {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_BATCH_SIZE,
            max_tokens: None,
            shuffle: false,
            drop_last: false,
            sort_by_length: false,
            seed: DEFAULT_LOADER_SEED,
        }
    }
}

impl DataLoaderConfig {
    /// Creates a [`DataLoaderConfig`] with `batch_size` and default flags.
    pub fn new(batch_size: usize) -> Self {
        Self {
            batch_size,
            ..Self::default()
        }
    }

    /// Sets [`Self::batch_size`].
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Sets [`Self::max_tokens`].
    pub const fn with_max_tokens(mut self, max_tokens: Option<usize>) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets [`Self::shuffle`].
    pub const fn with_shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// Sets [`Self::drop_last`].
    pub const fn with_drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    /// Sets [`Self::sort_by_length`].
    pub const fn with_sort_by_length(mut self, sort_by_length: bool) -> Self {
        self.sort_by_length = sort_by_length;
        self
    }

    /// Sets [`Self::seed`].
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates loader hyperparameters, returning [`StanzaError::Dataset`] (`E511`) on invalid values.
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(StanzaError::dataset(
                "DataLoaderConfig::batch_size must be >= 1",
            ));
        }
        if self.max_tokens == Some(0) {
            return Err(StanzaError::dataset(
                "DataLoaderConfig::max_tokens must be >= 1 when specified",
            ));
        }
        Ok(())
    }
}

/// Object-safe epoch batch source consumed by [`crate::engine::TrainingEngine`].
pub trait EpochDataLoader<B>: Send + Sync {
    /// Materializes deterministic batches for `epoch` (0-indexed).
    fn load_epoch(&self, epoch: u64) -> Result<Vec<B>>;

    /// Returns the number of underlying dataset items.
    fn dataset_len(&self) -> usize;
}

type LengthFn<I> = Arc<dyn Fn(&I) -> usize + Send + Sync>;

/// Deterministic batch loader combining a [`Dataset`], a [`Batcher`], and [`DataLoaderConfig`].
pub struct DataLoader<D, Ba, I, B> {
    dataset: D,
    batcher: Ba,
    config: DataLoaderConfig,
    device: ComputeDevice,
    length_fn: Option<LengthFn<I>>,
    _markers: PhantomData<fn() -> (I, B)>,
}

impl<D, Ba, I, B> DataLoader<D, Ba, I, B>
where
    D: Dataset<I>,
    Ba: Batcher<I, B>,
    I: Send + Sync,
    B: Send + Sync,
{
    /// Constructs a validated [`DataLoader`], rejecting invalid config or empty datasets with `E511`.
    pub fn new(
        dataset: D,
        batcher: Ba,
        config: DataLoaderConfig,
        device: ComputeDevice,
    ) -> Result<Self> {
        // DD:DQ-202 — Rejects batch_size == 0, max_tokens == Some(0), and empty datasets with E511.
        config.validate()?;
        if dataset.is_empty() {
            return Err(StanzaError::dataset(
                "DataLoader cannot be constructed from an empty dataset",
            ));
        }
        if config.drop_last && config.max_tokens.is_none() && dataset.len() < config.batch_size {
            return Err(StanzaError::dataset(format!(
                "DataLoader with drop_last=true would yield 0 batches (dataset len {} < batch_size {})",
                dataset.len(),
                config.batch_size
            )));
        }
        Ok(Self {
            dataset,
            batcher,
            config,
            device,
            length_fn: None,
            _markers: PhantomData,
        })
    }

    /// Attaches a per-item token length extractor used for `sort_by_length` and `max_tokens` bucketing.
    pub fn with_length_fn<F>(mut self, length_fn: F) -> Self
    where
        F: Fn(&I) -> usize + Send + Sync + 'static,
    {
        self.length_fn = Some(Arc::new(length_fn));
        self
    }

    /// Returns the active [`DataLoaderConfig`].
    pub fn config(&self) -> &DataLoaderConfig {
        &self.config
    }

    /// Returns the target [`ComputeDevice`].
    pub fn device(&self) -> &ComputeDevice {
        &self.device
    }

    /// Returns the number of items in the wrapped dataset.
    pub fn dataset_len(&self) -> usize {
        self.dataset.len()
    }

    /// Computes deterministic per-batch index groups for `epoch` without collating tensors.
    pub fn plan_epoch_indices(&self, epoch: u64) -> Result<Vec<Vec<usize>>> {
        let n = self.dataset.len();
        if n == 0 {
            return Err(StanzaError::dataset(
                "cannot plan epoch batches for an empty dataset",
            ));
        }

        let needs_lengths = self.config.sort_by_length || self.config.max_tokens.is_some();
        let lengths: Vec<usize> = if needs_lengths {
            let mut out = Vec::with_capacity(n);
            for idx in 0..n {
                let len = match &self.length_fn {
                    Some(f) => {
                        let item = self.dataset.get(idx)?;
                        f(&item).max(1)
                    }
                    None => 1,
                };
                out.push(len);
            }
            out
        } else {
            Vec::new()
        };

        let mut order: Vec<usize> = (0..n).collect();
        if self.config.shuffle {
            let mut rng =
                DeterministicRng::from_seed(derive_epoch_shuffle_seed(self.config.seed, epoch));
            fisher_yates_shuffle(&mut order, &mut rng)?;
        }

        if self.config.sort_by_length {
            // Stable sort preserves shuffled tie order when shuffle=true and original order otherwise.
            order.sort_by_key(|&idx| lengths[idx]);
        }

        let mut batches: Vec<Vec<usize>> = Vec::new();
        if let Some(max_tokens) = self.config.max_tokens {
            let mut current: Vec<usize> = Vec::new();
            let mut current_max_len: usize = 0;

            for idx in order {
                let item_len = lengths[idx];
                let next_count = current.len() + 1;
                let next_max_len = current_max_len.max(item_len);
                let padded_tokens = next_max_len.saturating_mul(next_count);

                let exceeds_items = next_count > self.config.batch_size;
                let exceeds_tokens = !current.is_empty() && padded_tokens > max_tokens;

                if exceeds_items || exceeds_tokens {
                    batches.push(current);
                    current = vec![idx];
                    current_max_len = item_len;
                } else {
                    current.push(idx);
                    current_max_len = next_max_len;
                }
            }
            if !current.is_empty() {
                batches.push(current);
            }
        } else {
            for chunk in order.chunks(self.config.batch_size) {
                if self.config.drop_last && chunk.len() < self.config.batch_size {
                    continue;
                }
                batches.push(chunk.to_vec());
            }
        }

        if batches.is_empty() {
            return Err(StanzaError::dataset(
                "DataLoader produced zero batches for epoch",
            ));
        }

        if self.config.shuffle && self.config.sort_by_length {
            let mut batch_rng =
                DeterministicRng::from_seed(derive_batch_order_seed(self.config.seed, epoch));
            fisher_yates_shuffle(&mut batches, &mut batch_rng)?;
        }

        Ok(batches)
    }

    /// Returns a lazy iterator yielding collated batches for `epoch`.
    pub fn iter_epoch(&self, epoch: u64) -> Result<DataLoaderIter<'_, D, Ba, I, B>> {
        let plan = self.plan_epoch_indices(epoch)?;
        Ok(DataLoaderIter {
            loader: self,
            plan: plan.into_iter(),
        })
    }
}

impl<D, Ba, I, B> EpochDataLoader<B> for DataLoader<D, Ba, I, B>
where
    D: Dataset<I>,
    Ba: Batcher<I, B>,
    I: Send + Sync,
    B: Send + Sync,
{
    fn load_epoch(&self, epoch: u64) -> Result<Vec<B>> {
        let plan = self.plan_epoch_indices(epoch)?;
        let mut out = Vec::with_capacity(plan.len());
        for batch_indices in plan {
            let items = self.dataset.get_many(&batch_indices)?;
            out.push(self.batcher.batch(items, &self.device)?);
        }
        Ok(out)
    }

    fn dataset_len(&self) -> usize {
        self.dataset.len()
    }
}

/// Lazy per-epoch batch iterator produced by [`DataLoader::iter_epoch`].
pub struct DataLoaderIter<'a, D, Ba, I, B> {
    loader: &'a DataLoader<D, Ba, I, B>,
    plan: std::vec::IntoIter<Vec<usize>>,
}

impl<D, Ba, I, B> Iterator for DataLoaderIter<'_, D, Ba, I, B>
where
    D: Dataset<I>,
    Ba: Batcher<I, B>,
    I: Send + Sync,
    B: Send + Sync,
{
    type Item = Result<B>;

    fn next(&mut self) -> Option<Self::Item> {
        let indices = self.plan.next()?;
        let items = match self.loader.dataset.get_many(&indices) {
            Ok(items) => items,
            Err(err) => return Some(Err(err)),
        };
        Some(self.loader.batcher.batch(items, &self.loader.device))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.plan.size_hint()
    }
}

/// Derives the deterministic per-epoch shuffle seed from `(base_seed, epoch)`.
pub fn derive_epoch_shuffle_seed(base_seed: u64, epoch: u64) -> RngSeed {
    RngSeed::new(base_seed)
        .derive(SHUFFLE_DOMAIN_SALT)
        .derive(epoch)
}

fn derive_batch_order_seed(base_seed: u64, epoch: u64) -> RngSeed {
    RngSeed::new(base_seed)
        .derive(BATCH_ORDER_SALT)
        .derive(epoch)
}

fn fisher_yates_shuffle<T>(slice: &mut [T], rng: &mut DeterministicRng) -> Result<()> {
    for i in (1..slice.len()).rev() {
        let j = rng.gen_range_usize(i + 1)?;
        slice.swap(i, j);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct SeqSample {
        id: usize,
        tokens: Vec<u32>,
    }

    struct VecBatcher;

    impl Batcher<SeqSample, Vec<SeqSample>> for VecBatcher {
        fn batch(&self, items: Vec<SeqSample>, _device: &ComputeDevice) -> Result<Vec<SeqSample>> {
            Ok(items)
        }
    }

    #[test]
    fn dataset_and_loader_types_are_send_and_sync() {
        assert_send_sync::<InMemoryDataset<SeqSample>>();
        assert_send_sync::<FilteredDataset<InMemoryDataset<SeqSample>, SeqSample>>();
        assert_send_sync::<ShuffledDataset<InMemoryDataset<SeqSample>, SeqSample>>();
        assert_send_sync::<DataLoaderConfig>();
        assert_send_sync::<
            DataLoader<InMemoryDataset<SeqSample>, VecBatcher, SeqSample, Vec<SeqSample>>,
        >();
        assert_send_sync::<Box<dyn Dataset<SeqSample>>>();
        assert_send_sync::<Box<dyn Batcher<SeqSample, Vec<SeqSample>>>>();
        assert_send_sync::<Box<dyn EpochDataLoader<Vec<SeqSample>>>>();
    }

    #[test]
    fn dataset_combinators_and_bounds_errors_work() {
        let base = InMemoryDataset::new(vec![10usize, 20, 30, 40, 50]);
        assert_eq!(base.len(), 5);
        assert_eq!(base.get(2).unwrap(), 30);
        assert_eq!(base.get(5).unwrap_err().code(), "E511");

        let mapped = MappedDataset::new(base.clone(), |v: usize| v * 2);
        assert_eq!(mapped.get(1).unwrap(), 40);
        assert_eq!(mapped.get(9).unwrap_err().code(), "E511");

        let filtered = FilteredDataset::new(base.clone(), |&v| v >= 30).unwrap();
        assert_eq!(filtered.len(), 3);
        assert_eq!(filtered.get(0).unwrap(), 30);
        assert_eq!(filtered.get(2).unwrap(), 50);
        assert_eq!(filtered.get(3).unwrap_err().code(), "E511");

        let s1 = ShuffledDataset::for_epoch(base.clone(), 123, 0).unwrap();
        let s2 = ShuffledDataset::for_epoch(base.clone(), 123, 0).unwrap();
        let s3 = ShuffledDataset::for_epoch(base, 123, 1).unwrap();
        assert_eq!(s1.permutation(), s2.permutation());
        assert_ne!(s1.permutation(), s3.permutation());
        assert_eq!(s1.get(99).unwrap_err().code(), "E511");
    }

    #[test]
    fn dataloader_rejects_invalid_config_and_empty_dataset_with_e511() {
        let dev = ComputeDevice::cpu();
        let samples = InMemoryDataset::new(vec![SeqSample {
            id: 0,
            tokens: vec![1, 2],
        }]);
        let empty = InMemoryDataset::<SeqSample>::new(Vec::new());

        assert_eq!(
            DataLoader::new(
                samples.clone(),
                VecBatcher,
                DataLoaderConfig::new(0),
                dev.clone()
            )
            .err()
            .unwrap()
            .code(),
            "E511"
        );
        assert_eq!(
            DataLoader::new(
                samples.clone(),
                VecBatcher,
                DataLoaderConfig::new(2).with_max_tokens(Some(0)),
                dev.clone()
            )
            .err()
            .unwrap()
            .code(),
            "E511"
        );
        assert_eq!(
            DataLoader::new(empty, VecBatcher, DataLoaderConfig::new(2), dev.clone())
                .err()
                .unwrap()
                .code(),
            "E511"
        );
        assert_eq!(
            DataLoader::new(
                samples,
                VecBatcher,
                DataLoaderConfig::new(4).with_drop_last(true),
                dev
            )
            .err()
            .unwrap()
            .code(),
            "E511"
        );
    }

    #[test]
    fn dataloader_deterministic_shuffling_and_max_tokens_bucketing_work() {
        let dev = ComputeDevice::cpu();
        let items = vec![
            SeqSample {
                id: 0,
                tokens: vec![1; 10],
            },
            SeqSample {
                id: 1,
                tokens: vec![1; 2],
            },
            SeqSample {
                id: 2,
                tokens: vec![1; 3],
            },
            SeqSample {
                id: 3,
                tokens: vec![1; 8],
            },
            SeqSample {
                id: 4,
                tokens: vec![1; 2],
            },
            SeqSample {
                id: 5,
                tokens: vec![1; 4],
            },
        ];
        let dataset = InMemoryDataset::new(items);

        // Length-sorted token-budget bucketing (max_tokens = 12, batch_size = 4).
        let bucket_loader = DataLoader::new(
            dataset.clone(),
            VecBatcher,
            DataLoaderConfig::new(4)
                .with_max_tokens(Some(12))
                .with_sort_by_length(true)
                .with_shuffle(false),
            dev.clone(),
        )
        .unwrap()
        .with_length_fn(|s| s.tokens.len());

        let batches: Vec<Vec<SeqSample>> = bucket_loader
            .iter_epoch(0)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        // Sorted lengths: [2, 2, 3, 4, 8, 10]
        // Batch 1: [2, 2, 3] -> max_len 3 * 3 = 9 <= 12; adding 4 -> 4 * 4 = 16 > 12 -> split.
        // Batch 2: [4] -> adding 8 -> 8 * 2 = 16 > 12 -> split.
        // Batch 3: [8] -> adding 10 -> 10 * 2 = 20 > 12 -> split.
        // Batch 4: [10].
        let batch_lens: Vec<Vec<usize>> = batches
            .iter()
            .map(|b| b.iter().map(|s| s.tokens.len()).collect())
            .collect();
        assert_eq!(batch_lens, vec![vec![2, 2, 3], vec![4], vec![8], vec![10]]);

        // Shuffled epoch reproducibility: same (seed, epoch) gives identical batch sequence.
        let shuf_loader = DataLoader::new(
            dataset,
            VecBatcher,
            DataLoaderConfig::new(2).with_shuffle(true).with_seed(999),
            dev,
        )
        .unwrap();
        let e0_a = shuf_loader.plan_epoch_indices(0).unwrap();
        let e0_b = shuf_loader.plan_epoch_indices(0).unwrap();
        let e1 = shuf_loader.plan_epoch_indices(1).unwrap();
        assert_eq!(e0_a, e0_b);
        assert_ne!(e0_a, e1);
    }
}
