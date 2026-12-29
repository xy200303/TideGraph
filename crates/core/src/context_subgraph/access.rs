//! Visit each edge while the row is pinned. A consumer receives the neighbor
//! type with the edge so it never needs to reborrow the graph during a scan.
use super::{CsrGraph, DegreeCache, DeltaOverlay, GraphSnapshot, Result, TypedNeighborEntry};
use crate::snapshot::SnapshotRowScratch;
use ahash::AHashMap;

/// Abstract neighborhood accessor unifying `CsrGraph`, `DeltaOverlay`, `GraphSnapshot`, and `DiskGraphCatalog`.
pub(super) trait LocalGraphAccess {
    fn budget(&self) -> &std::sync::Arc<crate::ResourceBudget>;
    // Edge selection only reads outgoing rows. Release optional reverse
    // projections before admitting the result arrays.
    fn finish_search(&mut self) {}
    fn num_nodes(&self) -> usize;
    fn is_directed(&self) -> bool;
    fn has_timestamps(&self) -> bool;
    fn node_type(&self, u: usize) -> u16;
    fn node_name(&self, u: usize) -> Option<&str>;
    fn approx_degree(&mut self, u: usize) -> Result<u32>;
    // Most layouts have a direct lookup. A source-only disk graph can
    // instead answer all missing degree queries with a single scan.
    fn resolve_degrees(&mut self, cache: &mut DegreeCache) -> Result<()> {
        cache.fill_with(|node| self.approx_degree(node as usize))
    }

    fn visit_outgoing(
        &mut self,
        u: usize,
        visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()>;
    fn visit_incoming(
        &mut self,
        u: usize,
        visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()>;
}

pub(super) struct CsrAccess<'a> {
    pub(super) csr: &'a CsrGraph,
}

impl LocalGraphAccess for CsrAccess<'_> {
    fn budget(&self) -> &std::sync::Arc<crate::ResourceBudget> {
        self.csr.resource_budget()
    }
    #[inline]
    fn num_nodes(&self) -> usize {
        self.csr.num_nodes
    }
    #[inline]
    fn is_directed(&self) -> bool {
        self.csr.directed
    }
    #[inline]
    fn has_timestamps(&self) -> bool {
        self.csr.timestamps_ms.is_some()
    }
    #[inline]
    fn node_type(&self, u: usize) -> u16 {
        self.csr.node_type(u)
    }
    #[inline]
    fn node_name(&self, u: usize) -> Option<&str> {
        self.csr
            .node_names
            .as_ref()
            .and_then(|v| v.get(u))
            .map(String::as_str)
    }
    #[inline]
    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        if u >= self.csr.num_nodes {
            return Ok(0);
        }
        let od = self.csr.degrees[u];
        let id = if self.csr.directed {
            self.csr.incoming_csc()?.in_degrees[u]
        } else {
            0
        };
        Ok(od.saturating_add(id))
    }
    fn visit_outgoing(
        &mut self,
        u: usize,
        mut visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        if u < self.csr.num_nodes {
            for pos in self.csr.indptr[u] as usize..self.csr.indptr[u + 1] as usize {
                let v = self.csr.indices[pos];
                visit(
                    with_attributes(self.csr, v, pos),
                    self.csr.node_type(v as usize),
                )?;
            }
        }
        Ok(())
    }

    fn visit_incoming(
        &mut self,
        u: usize,
        mut visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        if !self.csr.directed {
            return self.visit_outgoing(u, visit);
        }
        if u < self.csr.num_nodes {
            let csc = self.csr.incoming_csc()?;
            for slot in csc.indptr[u]..csc.indptr[u + 1] {
                let v = csc.srcs[slot];
                visit(
                    with_attributes(self.csr, v, csc.edge_ids[slot]),
                    self.csr.node_type(v as usize),
                )?;
            }
        }
        Ok(())
    }
}

fn with_attributes(csr: &CsrGraph, v: u32, pos: usize) -> TypedNeighborEntry {
    (
        v,
        csr.weights[pos],
        csr.timestamps_ms.as_ref().map(|t| t[pos]),
        csr.edge_type_at(pos),
        csr.edge_seq_id_at(pos),
    )
}

pub(super) struct DeltaAccess<'a> {
    base: &'a CsrGraph,
    delta: &'a DeltaOverlay,
    rev_delta: Option<AHashMap<u32, Vec<TypedNeighborEntry>>>,
    scratch: Vec<crate::snapshot::rows::RowEdge>,
}

impl<'a> DeltaAccess<'a> {
    pub(super) fn new(base: &'a CsrGraph, delta: &'a DeltaOverlay) -> Self {
        Self {
            base,
            delta,
            rev_delta: None,
            scratch: Vec::new(),
        }
    }

    fn ensure_rev_delta(&mut self) {
        if self.rev_delta.is_none() {
            let mut map: AHashMap<u32, Vec<TypedNeighborEntry>> = AHashMap::new();
            for (u, v, w, ts, et, seq) in self.delta.iter_upserts() {
                map.entry(v).or_default().push((u, w, ts, et, seq));
            }
            self.rev_delta = Some(map);
        }
    }
}

impl LocalGraphAccess for DeltaAccess<'_> {
    fn budget(&self) -> &std::sync::Arc<crate::ResourceBudget> {
        self.base.resource_budget()
    }
    fn num_nodes(&self) -> usize {
        self.delta.effective_num_nodes(self.base)
    }
    fn is_directed(&self) -> bool {
        self.base.directed
    }
    fn has_timestamps(&self) -> bool {
        self.base.timestamps_ms.is_some()
    }
    fn node_type(&self, u: usize) -> u16 {
        self.delta.node_type(self.base, u)
    }
    fn node_name(&self, u: usize) -> Option<&str> {
        self.base
            .node_names
            .as_ref()
            .and_then(|v| v.get(u))
            .map(String::as_str)
    }
    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        if u < self.base.num_nodes {
            let od = self.base.degrees[u];
            let id = if self.base.directed {
                self.base.incoming_csc()?.in_degrees[u]
            } else {
                0
            };
            Ok(od.saturating_add(id).max(1))
        } else {
            Ok(1)
        }
    }
    fn visit_outgoing(
        &mut self,
        u: usize,
        mut visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        let mut result = Ok(());
        if u < self.num_nodes() {
            self.delta.visit_merged_row_typed_with_scratch(
                self.base,
                u,
                &mut self.scratch,
                |v, w, ts, et, seq, _| {
                    if result.is_ok() {
                        result = visit(
                            (v, w, ts, et, seq),
                            self.delta.node_type(self.base, v as usize),
                        );
                    }
                },
            );
        }
        result
    }

    fn visit_incoming(
        &mut self,
        u: usize,
        mut visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        if !self.base.directed {
            return self.visit_outgoing(u, visit);
        }
        if u >= self.num_nodes() {
            return Ok(());
        }
        self.ensure_rev_delta();
        if let Some(entries) = self.rev_delta.as_ref().and_then(|map| map.get(&(u as u32))) {
            for &entry in entries {
                visit(entry, self.node_type(entry.0 as usize))?;
            }
        }
        if u < self.base.num_nodes {
            let csc = self.base.incoming_csc()?;
            for slot in csc.indptr[u]..csc.indptr[u + 1] {
                let src = csc.srcs[slot];
                if !self.delta.overrides_base_edge(
                    src,
                    u as u32,
                    self.base.edge_seq_id_at(csc.edge_ids[slot]),
                ) {
                    visit(
                        with_attributes(self.base, src, csc.edge_ids[slot]),
                        self.node_type(src as usize),
                    )?;
                }
            }
        }
        Ok(())
    }
}

pub(super) struct SnapshotAccess<'a> {
    snap: &'a GraphSnapshot,
    scratch: SnapshotRowScratch,
}

impl<'a> SnapshotAccess<'a> {
    #[inline]
    pub(super) fn new(snap: &'a GraphSnapshot) -> Self {
        Self {
            snap,
            scratch: SnapshotRowScratch::new(),
        }
    }
}

impl LocalGraphAccess for SnapshotAccess<'_> {
    fn budget(&self) -> &std::sync::Arc<crate::ResourceBudget> {
        self.snap.base.resource_budget()
    }
    #[inline]
    fn num_nodes(&self) -> usize {
        self.snap.effective_num_nodes
    }
    #[inline]
    fn is_directed(&self) -> bool {
        self.snap.base.directed
    }
    #[inline]
    fn has_timestamps(&self) -> bool {
        self.snap.has_timestamps()
    }
    #[inline]
    fn node_type(&self, u: usize) -> u16 {
        self.snap.node_type(u)
    }
    #[inline]
    fn node_name(&self, u: usize) -> Option<&str> {
        self.snap.node_name(u)
    }
    #[inline]
    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        self.snap.approx_total_degree(u)
    }
    fn visit_outgoing(
        &mut self,
        u: usize,
        mut visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        let mut result = Ok(());
        if u < self.num_nodes() {
            self.snap
                .visit_outgoing_row_with_scratch(u, &mut self.scratch, |v, w, ts, et, seq| {
                    if result.is_ok() {
                        result = visit((v, w, ts, et, seq), self.snap.node_type(v as usize));
                    }
                });
        }
        result
    }

    fn visit_incoming(
        &mut self,
        u: usize,
        mut visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        let mut result = Ok(());
        if u < self.num_nodes() {
            self.snap.visit_incoming_row_with_scratch(
                u,
                &mut self.scratch,
                |v, w, ts, et, seq| {
                    if result.is_ok() {
                        result = visit((v, w, ts, et, seq), self.snap.node_type(v as usize));
                    }
                },
            )?;
        }
        result
    }
}
