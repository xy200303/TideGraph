//! Bind the effective snapshot once. An overlay can be queried without
//! compacting it or allocating a second CSR before capability checks.
use super::{Graph, GraphBacking};
use crate::builtin::global_registry;
use tg_backend::{Engine, SubgraphView, resolve_engine};
use tg_core::{
    CausalNode, CausalSubgraphOpts, ContextEdge, ContextNode, ContextSubgraphOpts, Result,
    decode_roaring_bitmap, filter_catalog_roaring, filter_csr_roaring, filter_delta_roaring,
    subgraph_catalog_roaring, subgraph_csr_roaring, subgraph_delta_roaring,
};

impl Graph {
    pub(super) fn subgraph_view(&self) -> SubgraphView<'_> {
        match &self.backing {
            GraphBacking::DiskScanned { catalog } => SubgraphView::Chunks(catalog),
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    SubgraphView::Csr(&snap.csr)
                } else if state.delta.is_empty() {
                    SubgraphView::Csr(&state.base_fragment.csr)
                } else {
                    SubgraphView::Delta(&state.base_fragment.csr, &state.delta)
                }
            }
        }
    }

    /// Rank a bounded neighborhood by local push and optional anchor bridges.
    pub fn context_subgraph(&self, opts: &ContextSubgraphOpts) -> Result<ContextGraphResult> {
        self.context_subgraph_on(opts, resolve_engine(None)?)
    }

    pub fn context_subgraph_on(
        &self,
        opts: &ContextSubgraphOpts,
        engine: Engine,
    ) -> Result<ContextGraphResult> {
        opts.cancellation.check()?;
        let raw = global_registry().context_subgraph(
            &engine,
            self.subgraph_view(),
            self.backend_cache(),
            opts,
        )?;
        opts.cancellation.check()?;
        Ok(ContextGraphResult {
            nodes: raw.nodes,
            edges: raw.edges,
            subgraph: Self::from_csr(raw.subgraph),
        })
    }

    /// Expand timestamped paths in the requested temporal order.
    pub fn causal_subgraph(&self, opts: &CausalSubgraphOpts) -> Result<CausalGraphResult> {
        self.causal_subgraph_on(opts, resolve_engine(None)?)
    }

    pub fn causal_subgraph_on(
        &self,
        opts: &CausalSubgraphOpts,
        engine: Engine,
    ) -> Result<CausalGraphResult> {
        opts.cancellation.check()?;
        let raw = global_registry().causal_subgraph(
            &engine,
            self.subgraph_view(),
            self.backend_cache(),
            opts,
        )?;
        opts.cancellation.check()?;
        Ok(CausalGraphResult {
            nodes: raw.nodes,
            edges: raw.edges,
            subgraph: Self::from_csr(raw.subgraph),
        })
    }
}

impl Graph {
    /// Retain only edges whose millisecond timestamp lies within `[min_ts_ms, max_ts_ms]`.
    pub fn filter_time_window(&self, min_ts_ms: i64, max_ts_ms: i64) -> Result<Self> {
        let csr = self.as_csr()?;
        Ok(Self::from_csr(
            csr.filter_time_window(min_ts_ms, max_ts_ms)?,
        ))
    }

    /// Extract the $k$-hop neighborhood subgraph around `seeds` into an in-memory [`Graph`].
    ///
    /// When incremental delta mutations are buffered and uncompacted, traverses only the local
    /// visited frontier ($O(|V_{\text{local}}| + |E_{\text{local}}|)$) without copying or compacting
    /// the full base CSR.
    pub fn subgraph(&self, seeds: &[u32], hops: usize) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(snap.csr.subgraph(seeds, hops)?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(state.delta.subgraph(
                        &state.base_fragment.csr,
                        seeds,
                        hops,
                    )?));
                }
                Ok(Self::from_csr(
                    state.base_fragment.csr.subgraph(seeds, hops)?,
                ))
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(Self::from_csr(catalog.subgraph_on_demand(seeds, hops)?))
            }
        }
    }

    /// Extract the induced subgraph over `keep_nodes` without full-graph compaction when delta
    /// mutations are buffered.
    pub fn induced_subgraph(&self, keep_nodes: &[u32]) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(snap.csr.induced_subgraph(keep_nodes)?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(
                        state
                            .delta
                            .induced_subgraph(&state.base_fragment.csr, keep_nodes)?,
                    ));
                }
                Ok(Self::from_csr(
                    state.base_fragment.csr.induced_subgraph(keep_nodes)?,
                ))
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(Self::from_csr(catalog.subgraph_on_demand(keep_nodes, 0)?))
            }
        }
    }

    /// Extract the induced subgraph over vertices present in standard portable `RoaringBitmap`
    /// bytes (`roaring_bytes`), without full-graph compaction when delta mutations are buffered
    /// and reading only touched chunks on `< 1 MB` `DiskScanned` graphs.
    pub fn filter_nodes_roaring(&self, roaring_bytes: &[u8]) -> Result<Self> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(filter_csr_roaring(&snap.csr, &bm)?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(filter_delta_roaring(
                        &state.base_fragment.csr,
                        &state.delta,
                        &bm,
                    )?));
                }
                Ok(Self::from_csr(filter_csr_roaring(
                    &state.base_fragment.csr,
                    &bm,
                )?))
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(Self::from_csr(filter_catalog_roaring(catalog, &bm)?))
            }
        }
    }

    /// Extract the $k$-hop neighborhood subgraph around `seeds` restricted strictly to vertices
    /// in portable `RoaringBitmap` bytes (`roaring_bytes`). Disallowed vertices are never entered.
    pub fn subgraph_roaring(
        &self,
        seeds: &[u32],
        hops: usize,
        roaring_bytes: &[u8],
    ) -> Result<Self> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(subgraph_csr_roaring(
                        &snap.csr, seeds, hops, &bm,
                    )?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(subgraph_delta_roaring(
                        &state.base_fragment.csr,
                        &state.delta,
                        seeds,
                        hops,
                        &bm,
                    )?));
                }
                Ok(Self::from_csr(subgraph_csr_roaring(
                    &state.base_fragment.csr,
                    seeds,
                    hops,
                    &bm,
                )?))
            }
            GraphBacking::DiskScanned { catalog } => Ok(Self::from_csr(subgraph_catalog_roaring(
                catalog, seeds, hops, &bm,
            )?)),
        }
    }

    /// Filter edges retaining `weight >= min_weight`.
    pub fn filter_edges(&self, min_weight: f32) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(Self::from_csr(
                state.active_fragment()?.csr.filter_edges(min_weight)?,
            )),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_for("cpu", "filter_edges")?;
                Ok(Self::from_csr(mem.filter_edges(min_weight)?))
            }
        }
    }

    /// Symmetrize into an undirected [`Graph`].
    pub fn to_undirected(&self) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(Self::from_csr(
                state.active_fragment()?.csr.to_undirected()?,
            )),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_for("cpu", "to_undirected")?;
                Ok(Self::from_csr(mem.to_undirected()?))
            }
        }
    }

    /// Reverse all directed edges (`(u, v) -> (v, u)`).
    pub fn transpose(&self) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                Ok(Self::from_csr(state.active_fragment()?.csr.transpose()?))
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_for("cpu", "transpose")?;
                Ok(Self::from_csr(mem.transpose()?))
            }
        }
    }
}

/// Result of [`Graph::context_subgraph`] pairing ranked [`ContextNode`]s and [`ContextEdge`]s
/// with an executable induced [`Graph`].
#[derive(Debug)]
pub struct ContextGraphResult {
    pub nodes: tg_core::ResultBuffer<ContextNode>,
    pub edges: tg_core::ResultBuffer<ContextEdge>,
    pub subgraph: Graph,
}

/// Result of [`Graph::causal_subgraph`] pairing temporal [`CausalNode`]s and [`ContextEdge`]s
/// with an executable induced [`Graph`].
#[derive(Debug)]
pub struct CausalGraphResult {
    pub nodes: tg_core::ResultBuffer<CausalNode>,
    pub edges: tg_core::ResultBuffer<ContextEdge>,
    pub subgraph: Graph,
}
