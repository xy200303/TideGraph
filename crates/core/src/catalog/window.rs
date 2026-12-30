//! A traversal owns one decoding window and may keep decoded, read-only blocks.
//! The backing files remain authoritative. Dropping a block never needs a write.
use super::{CsrChunk, DiskGraphCatalog};
use crate::budget::Reclaimable;
use crate::{Error, Headroom, Reservation, Resource, ResourceBudget, Result};
use lru::LruCache;
use std::sync::{
    Arc, Mutex, MutexGuard,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

/// Upper bound on optional reuse, never a preallocation or a fixed RAM share.
pub const DEFAULT_CHUNK_CACHE_BYTES: usize = 64 << 20;

impl CsrChunk {
    fn weight_bytes(&self) -> usize {
        fn bytes<T>(v: &Vec<T>) -> usize {
            v.capacity() * size_of::<T>()
        }
        size_of::<Self>()
            + bytes(&self.indptr)
            + bytes(&self.indices)
            + bytes(&self.weights)
            + self.edge_types.as_ref().map_or(0, bytes)
            + self.edge_seq_ids.as_ref().map_or(0, bytes)
            + self.timestamps_ms.as_ref().map_or(0, bytes)
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ChunkIo {
    pub reads: usize,
    /// Non-cached decoded blocks or borrowed CSR fragments.
    pub pages_read: usize,
    pub cache_hits: usize,
    pub cache_peak_bytes: usize,
    pub pressure_releases: usize,
}

enum Block {
    Direct(CsrChunk),
    Cached(Arc<CsrChunk>),
}
impl Block {
    fn data(&self) -> &CsrChunk {
        match self {
            Self::Direct(chunk) => chunk,
            Self::Cached(entry) => entry,
        }
    }
}

#[derive(Debug)]
struct Reuse {
    // The window retains one Arc while the current row is borrowed.
    // Entries are dropped before the reservation when the cache goes away.
    cache: LruCache<usize, Arc<CsrChunk>>,
    used_bytes: usize,
    quota: Reservation,
}

impl Reuse {
    /// Evict in the caller, before allocating an entry or returning quota.
    /// The byte bound comes from the current grant, never from a key count.
    fn trim_to(&mut self, keep_bytes: usize) {
        while self.used_bytes > keep_bytes {
            let Some((_, oldest)) = self.cache.pop_lru() else {
                self.used_bytes = 0;
                break;
            };
            self.used_bytes -= oldest.weight_bytes();
        }
    }
}

/// Reclaim only the extra LRU, never the mandatory decoding window.
/// The current row can be borrowed while a different task evicts its entry.
#[derive(Debug, Default)]
pub(crate) struct ChunkCache {
    state: Mutex<Option<Reuse>>,
    releases: AtomicUsize,
}

impl ChunkCache {
    fn lock(&self) -> Result<MutexGuard<'_, Option<Reuse>>> {
        self.state
            .lock()
            .map_err(|_| Error::Internal("chunk cache lock poisoned".into()))
    }

    fn evict(&self, state: &mut Option<Reuse>) -> usize {
        let Some(reuse) = state.take() else {
            return 0;
        };
        let bytes = reuse.quota.held_bytes(Resource::Host);
        // The mandatory decoding window still covers a pinned row.
        drop(reuse);
        self.releases.fetch_add(1, Ordering::Relaxed);
        bytes
    }
}

impl Reclaimable for ChunkCache {
    fn idle_bytes(&self) -> usize {
        self.state
            .try_lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|r| r.quota.held_bytes(Resource::Host)))
            .unwrap_or(0)
    }

    fn release_idle(&self, target_bytes: usize) -> Result<usize> {
        if target_bytes == 0 {
            return Ok(0);
        }
        let Ok(mut state) = self.state.try_lock() else {
            return Ok(0);
        };
        let Some(reuse) = state.as_mut() else {
            return Ok(0);
        };
        let held = reuse.quota.held_bytes(Resource::Host);
        let keep = held.saturating_sub(target_bytes);
        if keep == 0 {
            return Ok(self.evict(&mut state));
        }
        reuse.trim_to(keep);
        // A one-byte deficit may evict a whole block. Return its entire
        // weight after eviction. A borrowed row has its own live window.
        let retained = reuse.used_bytes;
        if retained == 0 {
            return Ok(self.evict(&mut state));
        }
        let Ok(released) = reuse.quota.shrink_host_to(retained) else {
            return Ok(self.evict(&mut state));
        };
        self.releases.fetch_add(1, Ordering::Relaxed);
        Ok(released)
    }
}

/// Keys are chunk indices within a single immutable graph and a single job.
/// Borrowed rows cannot escape a block switch or be retained after eviction.
pub struct ChunkWindow<'a> {
    catalog: &'a DiskGraphCatalog,
    budget: &'a Arc<ResourceBudget>,
    current: Option<Block>,
    reuse: Option<Arc<ChunkCache>>,
    last_sample: Option<Instant>,
    limit_bytes: usize,
    defer_until_backtrack: bool,
    io: ChunkIo,
}

impl<'a> ChunkWindow<'a> {
    /// The caller must have admitted one decoding window in the job budget.
    pub fn new(
        catalog: &'a DiskGraphCatalog,
        budget: &'a Arc<ResourceBudget>,
        limit_bytes: usize,
    ) -> Self {
        Self {
            catalog,
            budget,
            current: None,
            reuse: None,
            last_sample: None,
            limit_bytes: if catalog.num_chunks > 1 {
                limit_bytes
            } else {
                0
            },
            defer_until_backtrack: false,
            io: ChunkIo::default(),
        }
    }

    /// Increasing block IDs need only the live window. The first step back is
    /// a low-cost signal that subsequent graph layers may reuse decoded blocks.
    pub fn adaptive(
        catalog: &'a DiskGraphCatalog,
        budget: &'a Arc<ResourceBudget>,
        limit_bytes: usize,
    ) -> Self {
        Self {
            defer_until_backtrack: true,
            ..Self::new(catalog, budget, limit_bytes)
        }
    }

    pub fn num_nodes(&self) -> usize {
        self.catalog.num_nodes
    }

    pub fn stats(&self) -> ChunkIo {
        let mut io = self.io;
        if let Some(cache) = &self.reuse {
            io.pressure_releases = cache.releases.load(Ordering::Relaxed);
        }
        io
    }

    fn trim(&self, free_bytes: Option<usize>) -> Result<()> {
        if let Some(cache) = &self.reuse {
            let shortage = self
                .budget
                .usage(Resource::Host)?
                .shortfall_bytes(free_bytes, 0);
            cache.release_idle(shortage)?;
        }
        Ok(())
    }

    fn load(&mut self, idx: usize) -> Result<Block> {
        if let Some(then) = self.last_sample
            && then.elapsed() >= Duration::from_millis(25)
        {
            self.last_sample = Some(Instant::now());
            self.trim(Headroom::local(None).default_host_bytes())?;
        }
        if let Some(cache) = &self.reuse
            && let Some(entry) = cache
                .lock()?
                .as_mut()
                .and_then(|r| r.cache.get(&idx).cloned())
        {
            self.io.cache_hits += 1;
            return Ok(Block::Cached(entry));
        }
        // Neither disk I/O nor row traversal holds the cache lock.
        let chunk = self.catalog.read_chunk(idx)?;
        self.io.reads += 1;
        self.io.pages_read += 1;
        if self.defer_until_backtrack || self.limit_bytes == 0 {
            return Ok(Block::Direct(chunk));
        }
        let weight = chunk.weight_bytes();
        if weight > self.limit_bytes {
            return Ok(Block::Direct(chunk));
        }
        let cache = match &self.reuse {
            Some(cache) => cache,
            None => {
                let slot = Arc::new(ChunkCache::default());
                self.budget.register_chunks(&slot)?;
                self.last_sample = Some(Instant::now());
                self.reuse.insert(slot)
            }
        };
        let mut state = cache.lock()?;
        let (used, held) = state.as_ref().map_or((0, 0), |r| {
            (r.used_bytes, r.quota.held_bytes(Resource::Host))
        });
        let extra = used
            .saturating_add(weight)
            .min(self.limit_bytes)
            .saturating_sub(held);
        if extra > 0 {
            let measure = Headroom::measure_host;
            let request = [(Resource::Host, extra)];
            let grant = match state.as_mut() {
                Some(r) => r.quota.grow_spare(&request, measure),
                None => self.budget.reserve_spare(&request, measure).map(|quota| {
                    *state = Some(Reuse {
                        cache: LruCache::unbounded(),
                        used_bytes: 0,
                        quota,
                    });
                }),
            };
            match grant {
                // When growth is denied, reuse the existing grant without
                // displacing a hot block for a miss that cannot fit.
                Err(Error::BudgetExceeded { .. }) if weight > held => {
                    return Ok(Block::Direct(chunk));
                }
                Err(Error::BudgetExceeded { .. }) | Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let Some(r) = state.as_mut() else {
            return Err(Error::Internal("missing chunk cache reservation".into()));
        };
        let available = r.quota.held_bytes(Resource::Host);
        let keep = available
            .checked_sub(weight)
            .ok_or_else(|| Error::Internal("cache entry exceeds reservation".into()))?;
        r.trim_to(keep);
        let entry = Arc::new(chunk);
        if let Some(old) = r.cache.put(idx, Arc::clone(&entry)) {
            r.used_bytes -= old.weight_bytes();
        }
        r.used_bytes += weight;
        self.io.cache_peak_bytes = self.io.cache_peak_bytes.max(r.used_bytes);
        Ok(Block::Cached(entry))
    }

    pub fn row(&mut self, node: usize) -> Result<(&[u32], &[f32])> {
        Ok(self.chunk_for_row(node)?.neighbors_of_global(node))
    }

    /// The attributes and topology must refer to the same pinned block.
    /// Advancing the window requires dropping every outstanding row borrow.
    pub(crate) fn chunk_for_row(&mut self, node: usize) -> Result<&CsrChunk> {
        if node >= self.catalog.num_nodes {
            return Err(Error::InvalidArgument("node outside chunk window".into()));
        }
        let idx = node / self.catalog.chunk_nodes;
        if self
            .current
            .as_ref()
            .is_none_or(|b| b.data().chunk_idx != idx)
        {
            if self
                .current
                .as_ref()
                .is_some_and(|b| idx < b.data().chunk_idx)
            {
                self.defer_until_backtrack = false;
            }
            self.current = None;
            self.current = Some(self.load(idx)?);
        }
        let current = self
            .current
            .as_ref()
            .ok_or_else(|| Error::Internal("missing chunk".into()))?;
        Ok(current.data())
    }
}

impl DiskGraphCatalog {
    /// A forward scan followed by an identical scan has no LRU locality if
    /// its working set exceeds the cache. Avoid churn unless explicitly opted in.
    pub fn scan_cache_limit(
        &self,
        window_bytes: usize,
        available_bytes: usize,
        requested_bytes: Option<usize>,
        max_iters: u32,
    ) -> usize {
        self.scan_subset_cache_limit(
            self.num_chunks,
            window_bytes,
            available_bytes,
            requested_bytes,
            max_iters,
        )
    }

    pub(super) fn scan_subset_cache_limit(
        &self,
        touched_chunks: usize,
        window_bytes: usize,
        available_bytes: usize,
        requested_bytes: Option<usize>,
        max_iters: u32,
    ) -> usize {
        if touched_chunks <= 1 || max_iters <= 1 {
            return 0;
        }
        let bound = touched_chunks
            .min(self.num_chunks)
            .saturating_mul(window_bytes.saturating_add(size_of::<CsrChunk>()));
        if let Some(cap) = requested_bytes {
            return cap.min(available_bytes).min(bound);
        }
        if bound <= DEFAULT_CHUNK_CACHE_BYTES.min(available_bytes) {
            bound
        } else {
            0
        }
    }

    /// The decoding reservation spans every row borrow and drops with the window.
    pub fn with_adaptive_rows<T>(
        &self,
        run: impl FnOnce(ChunkWindow<'_>) -> Result<T>,
    ) -> Result<T> {
        let _window = self.reserve_window()?;
        run(ChunkWindow::adaptive(
            self,
            self.resource_budget(),
            DEFAULT_CHUNK_CACHE_BYTES,
        ))
    }

    pub(crate) fn reserve_window(&self) -> Result<Reservation> {
        let window_bytes = self.single_window_bytes()?;
        self.resource_budget()
            .reserve_measured(&[(Resource::Host, window_bytes)], Headroom::measure_host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CsrGraph, artifact::staging_dir, export_graph_ipc};
    use std::fs;

    #[test]
    fn another_job_can_evict_blocks_while_a_row_is_borrowed() -> Result<()> {
        use crate::Resource::Host;
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("snapshot");
        let csr = CsrGraph::from_edges(Some(3), &[(0, 1, 2.0), (1, 2, 3.0), (2, 0, 4.0)], true)?;
        export_graph_ipc(&csr, &prefix)?;
        {
            let disk = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
            let size = disk.read_chunk(0)?.weight_bytes();
            let mandatory = disk.single_window_bytes()?;
            let base = csr.estimated_heap_bytes();
            let index = csr.incoming_csc_bytes()?;
            let capacity = base + index + mandatory + 2 * size;
            let budget =
                ResourceBudget::new("two jobs", [(Host, ((capacity + 1) * 5).div_ceil(4))]);
            let csr = csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?;
            let old = Arc::downgrade(&csr.incoming_csc()?);
            let _window = budget.reserve(&[(Host, mandatory)])?;
            let mut rows = ChunkWindow::new(&disk, &budget, 2 * size);
            rows.row(0)?;
            let (indices, weights) = rows.row(1)?;
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity);
            assert_eq!(
                budget.plannable_host_bytes(Some(usize::MAX))?,
                Some(2 * size + index + 1)
            );
            assert!(budget.reserve(&[(Host, 2 * size + index + 2)]).is_err());
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity);

            let other = std::thread::scope(|scope| {
                scope.spawn(|| budget.reserve(&[(Host, 2 * size)])).join()
            })
            .map_err(|_| Error::Internal("competing job panicked".into()))??;
            // The held entry remains valid. Other cached rows yield before CSC.
            assert_eq!(indices, &[2]);
            assert_eq!(weights, &[3.0]);
            assert_eq!(rows.stats().pressure_releases, 1);
            assert!(old.upgrade().is_some());
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity);
            assert_eq!(rows.row(0)?.1, &[2.0]);
            assert_eq!(rows.stats().reads, 3);
            assert!(old.upgrade().is_some());
            drop(other);
            for idx in [1, 2, 1] {
                rows.row(idx)?;
            }
            assert_eq!(rows.stats().cache_hits, 1);
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity);
            let _both = budget.reserve(&[(Host, 2 * size + index)])?;
            assert_eq!(rows.stats().pressure_releases, 2);
            assert!(old.upgrade().is_none());
            assert_eq!(rows.row(1)?.1, &[3.0]);
            assert_eq!(budget.usage(Host)?.peak_bytes, capacity);
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn shrink_only_the_shortfall_and_retain_hot_blocks() -> Result<()> {
        use crate::Resource::Host;
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("weighted");
        let graph = CsrGraph::from_edges(
            Some(5),
            &[(0, 1, 1.), (1, 2, 2.), (2, 3, 3.), (3, 4, 4.), (4, 0, 5.)],
            true,
        )?;
        export_graph_ipc(&graph, &prefix)?;
        {
            let disk = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
            let block = disk.read_chunk(0)?.weight_bytes();
            let mandatory = disk.single_window_bytes()?;
            let capacity = mandatory + 4 * block;
            let raw = |bytes: usize| (5 * bytes).div_ceil(4);
            let budget = ResourceBudget::new("partial", [(Host, raw(capacity))]);
            let _window = budget.reserve(&[(Host, mandatory)])?;
            let mut rows = ChunkWindow::new(&disk, &budget, 4 * block);
            for id in 0..4 {
                rows.row(id)?;
            }
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity);
            rows.trim(Some(raw(capacity)))?;
            assert_eq!(rows.stats().pressure_releases, 0);
            assert_eq!(rows.row(2)?.1, &[3.]);
            let borrowed = rows.row(3)?;
            // A one-block loss of live headroom plus a one-block new
            // request must evict exactly two blocks on the first attempt.
            let mut probes = 0;
            let other = budget.reserve_measured(&[(Host, block)], || {
                probes += 1;
                [(Host, raw(capacity - block))]
            })?;
            assert_eq!(probes, 2);
            assert_eq!(borrowed.0, &[4]);
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity - block);
            assert_eq!(rows.stats().pressure_releases, 1);
            assert_eq!(rows.row(2)?.1, &[3.]);
            assert_eq!(rows.stats().reads, 4);
            assert_eq!(rows.stats().cache_hits, 3);
            let busy = budget.reserve(&[(Host, block)])?;
            // The LRU must stay bounded even when the next miss cannot
            // reserve another block. The newest resident remains usable.
            assert_eq!(rows.row(4)?.1, &[5.]);
            assert_eq!(rows.row(2)?.1, &[3.]);
            assert_eq!(rows.stats().reads, 5);
            assert_eq!(rows.stats().cache_hits, 4);
            assert_eq!(rows.stats().pressure_releases, 1);
            drop((busy, other));
            for id in [0, 1, 4, 2, 0, 1] {
                rows.row(id)?;
            }
            assert_eq!(rows.stats().reads, 7);
            assert_eq!(rows.stats().cache_hits, 8);
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity);
            // Even one byte over the cap releases the entire oldest block.
            rows.trim(Some(raw(capacity - 1)))?;
            assert_eq!(budget.usage(Host)?.reserved_bytes, capacity - block);
            assert_eq!(rows.stats().pressure_releases, 2);
            rows.trim(None)?;
            assert_eq!(budget.usage(Host)?.reserved_bytes, mandatory);
            assert_eq!(rows.row(1)?.1, &[2.]);
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn uneven_block_weights_evict_by_bytes_and_bypass_without_displacing_hits() -> Result<()> {
        use crate::Resource::Host;
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("hub");
        let mut edges = vec![(0, 1, 1.), (1, 2, 2.), (2, 3, 3.)];
        edges.extend((4..132).map(|id| (3, id, 4.)));
        let graph = CsrGraph::from_edges(Some(132), &edges, true)?;
        export_graph_ipc(&graph, &prefix)?;
        {
            let disk = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
            let small = disk.read_chunk(0)?.weight_bytes();
            let hub = disk.read_chunk(3)?.weight_bytes();
            assert!(hub > 3 * small);
            let cap = hub + small;
            let mandatory = disk.single_window_bytes()?;
            let total = mandatory + cap;
            let budget = ResourceBudget::new("uneven", [(Host, (5 * total).div_ceil(4))]);
            let _window = budget.reserve(&[(Host, mandatory)])?;
            let mut rows = ChunkWindow::new(&disk, &budget, cap);
            for id in [0, 1, 2, 0, 3, 0] {
                rows.row(id)?;
            }
            // The hub displaced two cold blocks together, preserving the hot row.
            assert_eq!(rows.stats().reads, 4);
            assert_eq!(rows.stats().cache_hits, 2);
            assert_eq!(rows.stats().cache_peak_bytes, cap);
            assert_eq!(budget.usage(Host)?.reserved_bytes, total);
            let other = budget.reserve(&[(Host, 1)])?;
            assert_eq!(budget.usage(Host)?.reserved_bytes, mandatory + small + 1);
            // One byte short of regrowing the grant. Only the active window
            // holds the hub, so the small block can still hit on the next step.
            assert_eq!(rows.row(3)?.0.len(), 128);
            assert_eq!(rows.row(0)?.0, &[1]);
            assert_eq!(rows.stats().cache_hits, 3);
            assert_eq!(budget.usage(Host)?.reserved_bytes, mandatory + small + 1);
            drop(other);
            for id in [3, 0, 3] {
                rows.row(id)?;
            }
            assert_eq!(rows.stats().cache_hits, 5);
            assert_eq!(rows.stats().reads, 6);
            assert_eq!(budget.usage(Host)?.peak_bytes, total);
            drop(rows);
            assert_eq!(budget.usage(Host)?.reserved_bytes, mandatory);
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn bounded_lru_evicts_and_worker_can_reclaim_every_block() -> Result<()> {
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("snapshot");
        let graph = CsrGraph::from_edges(
            Some(4),
            &[(0, 1, 1.), (1, 2, 2.), (2, 3, 3.), (3, 0, 4.)],
            true,
        )?
        .with_timestamps_ms(Some(vec![10, 20, 30, 40]))?
        .with_edge_types(Some(vec![0, 1, 2, 3]))?
        .with_edge_seq_ids(Some(vec![4, 5, 6, 7]))?;
        export_graph_ipc(&graph, &prefix)?;
        {
            let disk = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
            let window_bytes = disk.single_window_bytes()?;
            let bound = disk.num_chunks * (window_bytes + size_of::<CsrChunk>());
            assert_eq!(disk.scan_cache_limit(window_bytes, bound, None, 1), 0);
            assert_eq!(disk.scan_cache_limit(window_bytes, bound, None, 2), bound);
            assert_eq!(disk.scan_cache_limit(window_bytes, bound - 1, None, 2), 0);
            assert_eq!(disk.scan_cache_limit(window_bytes, bound, Some(0), 2), 0);
            assert_eq!(
                disk.scan_cache_limit(window_bytes, bound - 1, Some(bound), 2),
                bound - 1
            );
            assert_eq!(disk.scan_cache_limit(usize::MAX, bound, None, 2), 0);
            let _admission = disk.reserve_window()?;
            let size = disk.read_chunk(0)?.weight_bytes();
            assert!(size >= size_of::<CsrChunk>() + 42);
            let budget = ResourceBudget::new("optional", [(Resource::Host, 16 * size)]);
            let mut window = ChunkWindow::new(&disk, &budget, 2 * size);
            for i in [0, 1, 0, 2, 1] {
                assert_eq!(window.row(i)?.0, &[(i as u32 + 1) % 4]);
            }
            assert_eq!(window.stats().cache_peak_bytes, 2 * size);
            assert_eq!(window.stats().cache_hits, 1);
            assert_eq!(window.stats().reads, 4);
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 2 * size);
            window.current = None;
            window.trim(Some(0))?;
            assert_eq!(window.stats().pressure_releases, 1);
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
            budget.set_limit(Resource::Host, Some(0))?;
            assert_eq!(window.row(1)?.1, &[2.]);
            assert_eq!(window.stats().reads, 5);
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
            budget.set_limit(Resource::Host, Some(16 * size))?;
            for i in [2, 3, 2] {
                window.row(i)?;
            }
            assert_eq!(window.stats().cache_hits, 2);
            assert!(window.row(4).is_err());
            drop(window);
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
            for limit in [0, size - 1] {
                let mut bypass = ChunkWindow::new(&disk, &budget, limit);
                for i in [0, 1, 0] {
                    bypass.row(i)?;
                }
                assert_eq!(bypass.stats().reads, 3);
                assert_eq!(bypass.stats().cache_peak_bytes, 0);
            }
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
