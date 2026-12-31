//! Typed `Implementation` kernel resolution on `BackendRegistry`.

use super::{BackendRegistry, Engine};
use crate::plugin::{AnalyticsOp, AnalyticsPlugin};
use std::sync::Arc;
use tg_core::Result;
use tg_model::{BackendCache, BackingKind};

impl crate::Implementation {
    /// Inventory only. A batch entry does not authorize a whole-column call.
    pub fn provides(&self, op: AnalyticsOp) -> bool {
        use AnalyticsOp::*;
        match self {
            Self::Graph(k) => {
                k.operation() == op || (op == ClusteringCoefficient && k.operation() == Triangles)
            }
            Self::ImplicitPpr(_) => op == ImplicitPpr,
            Self::Bfs(_) => op == Bfs,
            Self::Wcc(_) => op == Wcc,
            Self::Mst(_) => op == Mst,
            Self::PageRank(k) => {
                op == PageRank
                    || (op == Ppr
                        && matches!(
                            k.entry,
                            crate::PageRankEntry::Csc(_) | crate::PageRankEntry::Chunks(_)
                        ))
            }
            Self::Sbm(_) => op == SbmFit,
            Self::Ergm(k) => op == k.op,
            Self::ContextSubgraph(_) => op == ContextSubgraph,
            Self::CausalSubgraph(_) => op == CausalSubgraph,
            Self::Eigenvector(_) => op == EigenvectorCentrality,
            Self::Katz(_) => op == KatzCentrality,
            Self::Hits(_) => op == Hits,
            Self::Traversal(k) => op == k.kind().operation(),
            Self::Community(k) => k.kind().matches_operation(op),
            Self::MaskedBfs(_) | Self::MaskedRank(_) => false,
        }
    }
}

impl BackendRegistry {
    /// A whole-column plugin cannot satisfy an ordered cursor. A native
    /// registration must match the graph even for a whole-column request.
    pub fn resolve_bfs(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        whole: bool,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::BfsKernel>, u64)> {
        self.snapshot().resolve_matching(
            engine,
            AnalyticsOp::Bfs,
            backing,
            entries,
            Some(cache),
            |plugin, implementations| {
                if let Some(k) = crate::bfs::bfs_kernel(implementations, backing) {
                    return Ok(Some(k));
                }
                if !whole
                    || implementations
                        .iter()
                        .any(|i| matches!(i, crate::Implementation::Bfs(_)))
                {
                    return Err("no ordered BFS kernel for this input");
                }
                plugin
                    .supports(AnalyticsOp::Bfs, backing)
                    .unsupported_reason()
                    .map_or(Ok(None), Err)
            },
        )
    }

    /// A device or cluster plugin may only supply its own complete column.
    /// It cannot be used to satisfy a bounded cursor request.
    pub fn resolve_wcc(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        layout: crate::wcc::Layout,
        whole: bool,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::wcc::Kernel>, u64)> {
        use crate::wcc::{Layout, kernel};
        self.snapshot().resolve_matching(
            engine,
            AnalyticsOp::Wcc,
            backing,
            entries,
            Some(cache),
            |plugin, implementations| {
                if let Some(k) = kernel(implementations, layout).or_else(|| {
                    (layout == Layout::Prefetch)
                        .then(|| kernel(implementations, Layout::Chunks))
                        .flatten()
                }) {
                    return Ok(Some(k));
                }
                if !whole
                    || implementations
                        .iter()
                        .any(|i| matches!(i, crate::Implementation::Wcc(_)))
                {
                    return Err("no bounded WCC kernel for the requested graph and state layout");
                }
                plugin
                    .supports(AnalyticsOp::Wcc, backing)
                    .unsupported_reason()
                    .map_or(Ok(None), Err)
            },
        )
    }

    /// Full vectors use the native CSC pull or the flat ordered disk kernel.
    /// Device and cluster plugins can own the complete execution instead.
    pub fn resolve_rank_column(
        &self,
        engine: &Engine,
        personalized: bool,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::PageRankKernel>, u64)> {
        use crate::{Implementation, PageRankEntry};
        let op = if personalized {
            AnalyticsOp::Ppr
        } else {
            AnalyticsOp::PageRank
        };
        self.snapshot().resolve_matching(
            engine,
            op,
            backing,
            entries,
            Some(cache),
            |plugin, implementations| {
                let mut native = false;
                for implementation in implementations {
                    if let Implementation::PageRank(kernel) = implementation {
                        native = true;
                        if matches!(
                            (backing, kernel.entry),
                            (BackingKind::InMemory, PageRankEntry::Csc(_))
                                | (BackingKind::DiskScanned, PageRankEntry::Chunks(_))
                        ) {
                            return Ok(Some(*kernel));
                        }
                    }
                }
                if native {
                    Err("no full-column rank kernel for this input")
                } else {
                    plugin
                        .supports(op, backing)
                        .unsupported_reason()
                        .map_or(Ok(None), Err)
                }
            },
        )
    }

    /// Bind the exact operation and input before allocating any CPU workspace.
    /// A plugin without native entries for this operation owns its entire call.
    pub fn resolve_spectral(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        view: &tg_model::GraphView<'_>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::Implementation>)> {
        use crate::Implementation;
        let backing = view.backing_kind();
        self.resolve_column(
            engine,
            op,
            view,
            "missing spectral kernel for this input",
            |entry| {
                let layout = match (op, entry) {
                    (AnalyticsOp::EigenvectorCentrality, Implementation::Eigenvector(k)) => {
                        k.backing()
                    }
                    (AnalyticsOp::KatzCentrality, Implementation::Katz(k)) => k.backing(),
                    (AnalyticsOp::Hits, Implementation::Hits(k)) => k.backing(),
                    _ => return None,
                };
                Some((layout == backing, *entry))
            },
        )
    }

    pub fn resolve_traversal(
        &self,
        engine: &Engine,
        kind: crate::traversal::Kind,
        view: &tg_model::GraphView<'_>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::traversal::Kernel>)> {
        self.resolve_column(
            engine,
            kind.operation(),
            view,
            "missing requested traversal kernel",
            |entry| {
                if let crate::Implementation::Traversal(kernel) = entry
                    && kernel.kind().operation() == kind.operation()
                {
                    Some((kernel.kind() == kind, *kernel))
                } else {
                    None
                }
            },
        )
    }

    pub fn resolve_community(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        kind: crate::community::Kind,
        view: &tg_model::GraphView<'_>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::community::Kernel>)> {
        self.resolve_column(
            engine,
            op,
            view,
            "missing requested community kernel",
            |entry| {
                if let crate::Implementation::Community(kernel) = entry
                    && kernel.kind().matches_operation(op)
                {
                    Some((kernel.kind() == kind, *kernel))
                } else {
                    None
                }
            },
        )
    }

    /// None means an unrelated entry. A matching operation with an incompatible
    /// layout or method may not silently delegate to the plugin's whole call.
    fn resolve_column<K>(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        view: &tg_model::GraphView<'_>,
        missing: &'static str,
        select: impl Fn(&crate::Implementation) -> Option<(bool, K)>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<K>)> {
        let backing = view.backing_kind();
        let (owner, entry, _) = self.snapshot().resolve_matching(
            engine,
            op,
            backing,
            view.num_edges(),
            Some(view.cache),
            |plugin, entries| {
                let mut native = false;
                for (matches, kernel) in entries.iter().filter_map(&select) {
                    if matches {
                        return Ok(Some(kernel));
                    }
                    native = true;
                }
                if native {
                    Err(missing)
                } else {
                    plugin
                        .supports(op, backing)
                        .unsupported_reason()
                        .map_or(Ok(None), Err)
                }
            },
        )?;
        Ok((owner, entry))
    }

    pub fn resolve_pagerank_batches(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        storage: crate::PageRankStorage,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, crate::PageRankKernel, u64)> {
        self.resolve_implementation(
            engine,
            backing,
            entries,
            cache,
            AnalyticsOp::PageRank,
            |p| {
                crate::pagerank::pagerank_kernel(p, backing, storage)
                    .ok_or("no ordered PageRank kernel for this input and state layout")
            },
        )
    }

    pub(crate) fn resolve_implementation<K>(
        &self,
        engine: &Engine,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
        op: AnalyticsOp,
        lookup: impl Fn(&[crate::Implementation]) -> std::result::Result<K, &'static str>,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, K, u64)> {
        self.snapshot()
            .resolve_matching(engine, op, backing, entries, Some(cache), |_, entries| {
                lookup(entries)
            })
    }

    pub fn resolve_sbm(
        &self,
        engine: &Engine,
        method: crate::SbmMethod,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, crate::SbmKernel, u64)> {
        self.resolve_implementation(
            engine,
            backing,
            entries,
            cache,
            AnalyticsOp::SbmFit,
            |plugin| crate::sbm::sbm_kernel(plugin, method, backing),
        )
    }

    pub fn resolve_ergm(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        method: Option<crate::ErgmMethod>,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, Option<crate::ErgmKernel>, u64)> {
        self.snapshot().resolve_matching(
            engine,
            op,
            backing,
            entries,
            Some(cache),
            |plugin, implementations| {
                if let Some(reason) = plugin.supports(op, backing).unsupported_reason() {
                    return Err(reason);
                }
                crate::ergm::ergm_kernel(implementations, op, method)
            },
        )
    }

    /// Filter by the requested solver before applying hardware preferences.
    pub fn resolve_mst(
        &self,
        engine: &Engine,
        algorithm: crate::MstAlgorithm,
        backing: BackingKind,
        entries: usize,
        cache: &BackendCache,
    ) -> Result<(Arc<dyn AnalyticsPlugin>, crate::MstKernel, u64)> {
        self.resolve_implementation(
            engine,
            backing,
            entries,
            cache,
            AnalyticsOp::Mst,
            |plugin| {
                crate::mst::mst_kernel(plugin, algorithm, backing).ok_or(match algorithm {
                    crate::MstAlgorithm::Kruskal => "no Kruskal implementation for this input",
                    crate::MstAlgorithm::Boruvka => "no Boruvka implementation for this input",
                })
            },
        )
    }
}
