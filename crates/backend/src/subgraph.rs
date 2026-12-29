//! Local extraction can borrow a mutable graph's immutable base and delta
//! together. Resolving through a compacted GraphView would first copy the graph.
use crate::{AnalyticsOp, BackendRegistry, Engine, Implementation};
use tg_core::{
    CausalSubgraphOpts, CausalSubgraphResult, ContextSubgraphOpts, ContextSubgraphResult, CsrGraph,
    DeltaOverlay, DiskGraphCatalog, Error, Result,
};
use tg_model::{BackendCache, BackingKind};

#[derive(Clone, Copy)]
pub enum SubgraphView<'a> {
    Csr(&'a CsrGraph),
    Delta(&'a CsrGraph, &'a DeltaOverlay),
    Chunks(&'a DiskGraphCatalog),
}

pub enum SubgraphEntry<O, R> {
    Csr(fn(&CsrGraph, &O) -> Result<R>),
    Delta(fn(&CsrGraph, &DeltaOverlay, &O) -> Result<R>),
    Chunks(fn(&DiskGraphCatalog, &O) -> Result<R>),
}

// Copy function pointers without requiring options or output arrays to be Copy.
impl<O, R> Copy for SubgraphEntry<O, R> {}
impl<O, R> Clone for SubgraphEntry<O, R> {
    fn clone(&self) -> Self {
        *self
    }
}

pub type ContextEntry = SubgraphEntry<ContextSubgraphOpts, ContextSubgraphResult>;
pub type CausalEntry = SubgraphEntry<CausalSubgraphOpts, CausalSubgraphResult>;

impl BackendRegistry {
    pub fn context_subgraph(
        &self,
        engine: &Engine,
        view: SubgraphView<'_>,
        cache: &BackendCache,
        opts: &ContextSubgraphOpts,
    ) -> Result<ContextSubgraphResult> {
        self.run_subgraph(
            engine,
            view,
            cache,
            opts,
            AnalyticsOp::ContextSubgraph,
            |i| match i {
                Implementation::ContextSubgraph(k) => Some(*k),
                _ => None,
            },
        )
    }

    pub fn causal_subgraph(
        &self,
        engine: &Engine,
        view: SubgraphView<'_>,
        cache: &BackendCache,
        opts: &CausalSubgraphOpts,
    ) -> Result<CausalSubgraphResult> {
        self.run_subgraph(
            engine,
            view,
            cache,
            opts,
            AnalyticsOp::CausalSubgraph,
            |i| match i {
                Implementation::CausalSubgraph(k) => Some(*k),
                _ => None,
            },
        )
    }

    fn run_subgraph<O, R>(
        &self,
        engine: &Engine,
        view: SubgraphView<'_>,
        cache: &BackendCache,
        opts: &O,
        op: AnalyticsOp,
        select: fn(&Implementation) -> Option<SubgraphEntry<O, R>>,
    ) -> Result<R> {
        use SubgraphEntry as Entry;
        use SubgraphView as View;
        let (backing, entries) = match view {
            View::Csr(csr) => (BackingKind::InMemory, csr.num_edges()),
            View::Delta(csr, delta) => (BackingKind::InMemory, delta.effective_num_edges(csr)),
            View::Chunks(disk) => (BackingKind::DiskScanned, disk.num_edges),
        };
        let (_owner, entry, _generation) =
            self.resolve_implementation(engine, backing, entries, cache, op, |plugin| {
                let mut matching = plugin.iter().filter_map(select).filter(|entry| {
                    matches!(
                        (view, entry),
                        (View::Csr(_), Entry::Csr(_))
                            | (View::Delta(..), Entry::Delta(_))
                            | (View::Chunks(_), Entry::Chunks(_))
                    )
                });
                let entry = matching
                    .next()
                    .ok_or("no subgraph kernel registered for this layout")?;
                if matching.next().is_some() {
                    return Err("ambiguous subgraph kernel registration");
                }
                Ok(entry)
            })?;
        match (view, entry) {
            (View::Csr(csr), Entry::Csr(run)) => run(csr, opts),
            (View::Delta(csr, delta), Entry::Delta(run)) => run(csr, delta, opts),
            (View::Chunks(catalog), Entry::Chunks(run)) => run(catalog, opts),
            _ => Err(Error::Internal(
                "mismatched subgraph kernel and input".into(),
            )),
        }
    }
}
