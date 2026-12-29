//! Internal dual-state graph representation (`InMemoryGraphState`, `GraphBacking`) and `Graph` lifecycle.

use std::sync::{Arc, OnceLock};
use tg_core::{CsrGraph, DeltaOverlay, DiskGraphCatalog, Error, Result};
use tg_model::{BackendCache, Fragment};

const DEFAULT_DELTA_COMPACT_MIN_EDGES: usize = 16_384;

pub(super) struct InMemoryGraphState {
    pub(super) base_fragment: Fragment,
    pub(super) delta: DeltaOverlay,
    pub(super) compacted_snapshot: OnceLock<Fragment>,
    pub(super) auto_compact_threshold_edges: usize,
}

impl Clone for InMemoryGraphState {
    fn clone(&self) -> Self {
        let snap = OnceLock::new();
        if let Some(existing) = self.compacted_snapshot.get() {
            let _ = snap.set(existing.clone());
        }
        Self {
            base_fragment: self.base_fragment.clone(),
            delta: self.delta.clone(),
            compacted_snapshot: snap,
            auto_compact_threshold_edges: self.auto_compact_threshold_edges,
        }
    }
}

impl InMemoryGraphState {
    pub(super) fn new(fragment: Fragment) -> Self {
        let base_edges = fragment.csr.num_edges();
        let threshold = (base_edges / 8).max(DEFAULT_DELTA_COMPACT_MIN_EDGES);
        Self {
            base_fragment: fragment,
            delta: DeltaOverlay::new(),
            compacted_snapshot: OnceLock::new(),
            auto_compact_threshold_edges: threshold,
        }
    }

    #[inline]
    pub(super) fn active_fragment(&self) -> Result<&Fragment> {
        if self.delta.is_empty() {
            return Ok(&self.base_fragment);
        }
        if let Some(snap) = self.compacted_snapshot.get() {
            return Ok(snap);
        }
        let merged = self.delta.compact_with_base(&self.base_fragment.csr)?;
        let frag = Fragment::from_single_csr(Arc::new(merged));
        let _ = self.compacted_snapshot.set(frag);
        self.compacted_snapshot
            .get()
            .ok_or_else(|| Error::Internal("compacted_snapshot initialization race".into()))
    }

    pub(super) fn prepare_for_mutation(&mut self) {
        if let Some(snap) = self.compacted_snapshot.take() {
            self.base_fragment = snap;
            self.delta.clear();
        }
    }

    pub(super) fn maybe_auto_compact(&mut self) -> Result<()> {
        if self.delta.pending_entries() >= self.auto_compact_threshold_edges {
            self.compact_now()?;
        }
        Ok(())
    }

    pub(super) fn compact_now(&mut self) -> Result<()> {
        if let Some(snap) = self.compacted_snapshot.take() {
            self.base_fragment = snap;
            self.delta.clear();
            return Ok(());
        }
        if !self.delta.is_empty() {
            let merged = self.delta.compact_with_base(&self.base_fragment.csr)?;
            self.base_fragment = Fragment::from_single_csr(Arc::new(merged));
            self.delta.clear();
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) enum GraphBacking {
    InMemory { state: Box<InMemoryGraphState> },
    DiskScanned { catalog: Arc<DiskGraphCatalog> },
}

/// Unified all-scale [`Graph`] handle transparently encapsulating both in-memory CSR fragments
/// (with type-erased [`BackendCache`] device/session caching) and `< 1 MB` out-of-core disk-chunked graphs.
#[derive(Clone)]
pub struct Graph {
    pub(super) backing: GraphBacking,
    pub(super) cache: BackendCache,
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field(
                "mode",
                if self.is_disk_scanned() {
                    &"DiskScanned"
                } else {
                    &"InMemory"
                },
            )
            .field("num_nodes", &self.num_nodes())
            .field("num_edges", &self.num_edges())
            .field("directed", &self.is_directed())
            .finish()
    }
}

impl Graph {
    ///Wrap an already-shared `Arc<CsrGraph>` into a unified [`Graph`] handle with zero CSR array copying.
    pub fn from_csr_arc(csr: Arc<CsrGraph>) -> Self {
        crate::global_registry();
        Self {
            backing: GraphBacking::InMemory {
                state: Box::new(InMemoryGraphState::new(Fragment::from_single_csr(csr))),
            },
            cache: BackendCache::new(),
        }
    }

    /// Wrap an in-memory [`CsrGraph`] into a unified [`Graph`] handle.
    pub fn from_csr(csr: CsrGraph) -> Self {
        Self::from_csr_arc(Arc::new(csr))
    }

    /// Wrap a partitioned [`Fragment`] into a unified [`Graph`] handle.
    pub fn from_fragment(fragment: Fragment) -> Self {
        crate::global_registry();
        Self {
            backing: GraphBacking::InMemory {
                state: Box::new(InMemoryGraphState::new(fragment)),
            },
            cache: BackendCache::new(),
        }
    }

    /// Wrap an already-shared `Arc<DiskGraphCatalog>` into a unified `< 1 MB` [`Graph`] handle.
    pub fn from_catalog_arc(catalog: Arc<DiskGraphCatalog>) -> Self {
        crate::global_registry();
        Self {
            backing: GraphBacking::DiskScanned { catalog },
            cache: BackendCache::new(),
        }
    }

    /// Wrap an out-of-core [`DiskGraphCatalog`] into a unified `< 1 MB` [`Graph`] handle.
    pub fn from_catalog(catalog: DiskGraphCatalog) -> Self {
        Self::from_catalog_arc(Arc::new(catalog))
    }

    #[inline]
    pub fn backend_cache(&self) -> &BackendCache {
        &self.cache
    }

    /// True if this graph is backed by lazy on-demand disk chunks (`scan_*`).
    #[inline]
    pub fn is_disk_scanned(&self) -> bool {
        matches!(self.backing, GraphBacking::DiskScanned { .. })
    }

    /// True when the snapshot holds at least one device allocation.
    #[inline]
    pub fn has_gpu_cache(&self) -> bool {
        self.cache.has_device_entries()
    }

    /// Evict all cached backend handles (VRAM buffers, remote projected graphs, etc.).
    #[inline]
    pub fn clear_gpu_cache(&self) {
        self.cache.clear();
    }

    /// backing directly so this query never materializes a pending delta.
    pub fn resource_budget(&self) -> &std::sync::Arc<tg_core::ResourceBudget> {
        match &self.backing {
            GraphBacking::InMemory { state } => state.base_fragment.csr.resource_budget(),
            GraphBacking::DiskScanned { catalog } => catalog.resource_budget(),
        }
    }
}
