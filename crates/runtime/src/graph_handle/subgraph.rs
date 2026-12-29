//! Bind the effective snapshot once. An overlay can be queried without
//! compacting it or allocating a second CSR before capability checks.
use super::{CausalGraphResult, ContextGraphResult, Graph, GraphBacking};
use crate::builtin::global_registry;
use tg_backend::{Engine, SubgraphView, resolve_engine};
use tg_core::{CausalSubgraphOpts, ContextSubgraphOpts, Result};

impl Graph {
    fn subgraph_view(&self) -> SubgraphView<'_> {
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
        let raw = global_registry().context_subgraph(
            &engine,
            self.subgraph_view(),
            self.backend_cache(),
            opts,
        )?;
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
        let raw = global_registry().causal_subgraph(
            &engine,
            self.subgraph_view(),
            self.backend_cache(),
            opts,
        )?;
        Ok(CausalGraphResult {
            nodes: raw.nodes,
            edges: raw.edges,
            subgraph: Self::from_csr(raw.subgraph),
        })
    }
}
