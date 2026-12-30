//! One pinned source block per query. Reverse traversal projects a bounded
//! range of destination IDs and keeps only source positions, never graph data.
use super::{
    ContextSubgraphOpts, Degree, DegreeCache, DegreeState, LocalGraphAccess, TypedNeighborEntry,
};
use crate::catalog::{ChunkWindow, CsrChunk, DEFAULT_CHUNK_CACHE_BYTES, DiskGraphCatalog};
use crate::{Error, Reservation, Resource, Result};
use std::ops::Range;

use crate::Headroom;

// The local position distinguishes parallel edges. Sorting by all three
// fields reproduces the source and edge order of the resident CSC.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Location {
    target: u32,
    source: u32,
    pos: usize,
}

#[derive(Default)]
struct ReverseRows {
    span: Range<usize>,
    entries: Vec<Location>,
    _quota: Option<Reservation>,
}

impl ReverseRows {
    fn try_new(catalog: &DiskGraphCatalog) -> Result<Self> {
        // A projection is optional. A busy worker must still be able to
        // answer from its one required source window.
        const LIMIT_BYTES: usize = 1 << 20;
        let count = catalog.num_edges.min(LIMIT_BYTES / size_of::<Location>());
        let bytes = count * size_of::<Location>();
        let quota = match catalog
            .resource_budget()
            .reserve_spare(&[(Resource::Host, bytes)], Headroom::measure_host)
        {
            Ok(r) => r,
            Err(Error::BudgetExceeded { .. }) => return Ok(Self::default()),
            Err(e) => return Err(e),
        };
        let mut entries = Vec::new();
        if entries.try_reserve_exact(count).is_err() || entries.capacity() > count {
            return Ok(Self::default());
        }
        Ok(Self {
            span: 0..0,
            entries,
            _quota: Some(quota),
        })
    }

    fn row(&self, target: usize) -> &[Location] {
        let start = self
            .entries
            .partition_point(|e| (e.target as usize) < target);
        let end = self
            .entries
            .partition_point(|e| (e.target as usize) <= target);
        &self.entries[start..end]
    }
}

pub(super) struct CatalogAccess<'a> {
    catalog: &'a DiskGraphCatalog,
    rows: ChunkWindow<'a>,
    reverse: Option<ReverseRows>,
    names: Option<Vec<String>>,
    node_types: Option<Vec<u16>>,
    _quota: Reservation,
}

fn edge(chunk: &CsrChunk, neighbor: u32, pos: usize) -> TypedNeighborEntry {
    (
        neighbor,
        chunk.weights[pos],
        chunk.timestamps_ms.as_ref().map(|ts| ts[pos]),
        chunk.edge_type_at(pos),
        chunk.edge_seq_id_at(pos),
    )
}

impl<'a> CatalogAccess<'a> {
    pub(super) fn for_context(
        catalog: &'a DiskGraphCatalog,
        opts: &ContextSubgraphOpts,
    ) -> Result<Self> {
        // Looking up incoming rows or total degrees can scan the entire source.
        // A local query should not fill the cache with a one-off sweep.
        if catalog.directed && (opts.reverse_weight_scale > 0.0 || opts.degree_penalty > 0.0) {
            return Self::adaptive(catalog);
        }
        // Ranking always revisits the selected rows to extract their edges.
        // Waiting for a backward seek misses the first pass of a short query.
        let rows = ChunkWindow::new(
            catalog,
            catalog.resource_budget(),
            DEFAULT_CHUNK_CACHE_BYTES,
        );
        Self::with_window(catalog, rows)
    }

    pub(super) fn adaptive(catalog: &'a DiskGraphCatalog) -> Result<Self> {
        let rows = ChunkWindow::adaptive(
            catalog,
            catalog.resource_budget(),
            DEFAULT_CHUNK_CACHE_BYTES,
        );
        Self::with_window(catalog, rows)
    }

    fn with_window(catalog: &'a DiskGraphCatalog, rows: ChunkWindow<'a>) -> Result<Self> {
        let mut quota = catalog.reserve_window()?;
        let bytes = catalog.context_column_bytes()?;
        if bytes > 0 {
            quota.grow_measured(&[(Resource::Host, bytes)], Headroom::measure_host)?;
        }
        let (names, node_types) = catalog.context_columns()?;
        Ok(Self {
            catalog,
            rows,
            reverse: None,
            names,
            node_types,
            _quota: quota,
        })
    }

    /// Count or gather one incoming row. No graph-sized transpose is needed.
    /// A cold range needs one forward scan. If the range overflows, the
    /// requested row is still complete and no partial index is published.
    fn incoming(
        &mut self,
        target: usize,
        mut visit: Option<impl FnMut(TypedNeighborEntry, u16) -> Result<()>>,
    ) -> Result<u32> {
        if self.catalog.num_edges == 0 {
            return Ok(0);
        }
        if self.reverse.is_none() {
            self.reverse = Some(ReverseRows::try_new(self.catalog)?);
        }
        let reverse = self
            .reverse
            .as_mut()
            .ok_or_else(|| Error::Internal("missing reverse window".into()))?;
        let overflow = || Error::InvalidArgument("incoming degree exceeds u32".into());
        if reverse.span.contains(&target) {
            let entries = reverse.row(target);
            if let Some(visit) = &mut visit {
                for loc in entries {
                    let chunk = self.rows.chunk_for_row(loc.source as usize)?;
                    if chunk.indices.get(loc.pos).copied() != Some(loc.target) {
                        return Err(Error::InvalidArgument(
                            "source block changed during query".into(),
                        ));
                    }
                    visit(
                        edge(chunk, loc.source, loc.pos),
                        node_type(&self.node_types, loc.source as usize),
                    )?;
                }
            }
            return u32::try_from(entries.len()).map_err(|_| overflow());
        }

        reverse.span = 0..0;
        reverse.entries.clear();
        let capacity = reverse.entries.capacity();
        let nodes = self.catalog.num_nodes;
        let width = if self.catalog.num_edges <= capacity {
            nodes
        } else {
            // Leave room for skew within the range.
            ((nodes as u128 * capacity as u128 / self.catalog.num_edges as u128 / 2) as usize)
                .max(1)
        };
        let first = target / width * width;
        let span = first..first.saturating_add(width).min(nodes);
        let mut complete = capacity > 0;
        let mut count = 0u32;
        for start in (0..nodes).step_by(self.catalog.chunk_nodes) {
            let chunk = self.rows.chunk_for_row(start)?;
            for (row, range) in chunk.indptr.windows(2).enumerate() {
                let source = (start + row) as u32;
                for pos in range[0] as usize..range[1] as usize {
                    let v = chunk.indices[pos];
                    if v as usize == target {
                        count = count.checked_add(1).ok_or_else(overflow)?;
                        if let Some(visit) = &mut visit {
                            visit(
                                edge(chunk, source, pos),
                                node_type(&self.node_types, source as usize),
                            )?;
                        }
                    }
                    if complete && span.contains(&(v as usize)) {
                        if reverse.entries.len() == capacity {
                            complete = false;
                            reverse.entries.clear();
                        } else {
                            reverse.entries.push(Location {
                                target: v,
                                source,
                                pos,
                            });
                        }
                    }
                }
            }
        }
        if complete {
            reverse.entries.sort_unstable();
            reverse.span = span;
        }
        Ok(count)
    }
}

fn node_type(types: &Option<Vec<u16>>, u: usize) -> u16 {
    types.as_ref().and_then(|v| v.get(u).copied()).unwrap_or(0)
}

impl LocalGraphAccess for CatalogAccess<'_> {
    fn budget(&self) -> &std::sync::Arc<crate::ResourceBudget> {
        self.catalog.resource_budget()
    }
    fn num_nodes(&self) -> usize {
        self.catalog.num_nodes
    }
    fn is_directed(&self) -> bool {
        self.catalog.directed
    }
    fn has_timestamps(&self) -> bool {
        self.catalog.has_timestamps
    }
    fn node_type(&self, u: usize) -> u16 {
        node_type(&self.node_types, u)
    }
    fn finish_search(&mut self) {
        self.reverse = None;
    }
    fn node_name(&self, u: usize) -> Option<&str> {
        self.names
            .as_ref()
            .and_then(|v| v.get(u))
            .map(String::as_str)
    }
    fn resolve_degrees(&mut self, cache: &mut DegreeCache) -> Result<()> {
        if cache.pending.is_empty() {
            return Ok(());
        }
        if !self.catalog.directed
            || self.reverse.as_ref().is_some_and(|index| {
                cache
                    .pending
                    .iter()
                    .all(|&v| index.span.contains(&(v as usize)))
            })
        {
            return cache.fill_with(|node| self.approx_degree(node as usize));
        }
        // Count all new IDs in one sweep. Cached degrees stay untouched.
        for start in (0..self.catalog.num_nodes).step_by(self.catalog.chunk_nodes) {
            let chunk = self.rows.chunk_for_row(start)?;
            for (row, range) in chunk.indptr.windows(2).enumerate() {
                if let Some(DegreeState::Counting(total)) =
                    cache.nodes.get_mut(&((start + row) as u32))
                {
                    *total = total.saturating_add((range[1] - range[0]) as u32);
                }
            }
            for dst in &chunk.indices {
                if let Some(DegreeState::Counting(total)) = cache.nodes.get_mut(dst) {
                    *total = total.saturating_add(1);
                }
            }
        }
        for &node in cache.pending.iter() {
            if let Some(state) = cache.nodes.get_mut(&node)
                && let DegreeState::Counting(total) = *state
            {
                *state = DegreeState::Ready(Degree::new(total, cache.gamma));
            }
        }
        cache.pending.clear();
        Ok(())
    }

    fn approx_degree(&mut self, u: usize) -> Result<u32> {
        if u >= self.catalog.num_nodes {
            return Ok(0);
        }
        let degree = self.rows.row(u)?.0.len() as u32;
        if self.catalog.directed {
            return Ok(degree.saturating_add(
                self.incoming(u, None::<fn(TypedNeighborEntry, u16) -> Result<()>>)?,
            ));
        }
        Ok(degree)
    }
    fn visit_outgoing(
        &mut self,
        u: usize,
        mut visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        if u < self.catalog.num_nodes {
            let chunk = self.rows.chunk_for_row(u)?;
            let (s, e) = chunk.row_span_of_global(u);
            for pos in s..e {
                let v = chunk.indices[pos];
                visit(edge(chunk, v, pos), node_type(&self.node_types, v as usize))?;
            }
        }
        Ok(())
    }

    fn visit_incoming(
        &mut self,
        u: usize,
        visit: impl FnMut(TypedNeighborEntry, u16) -> Result<()>,
    ) -> Result<()> {
        if !self.catalog.directed {
            return self.visit_outgoing(u, visit);
        }
        if u < self.catalog.num_nodes {
            self.incoming(u, Some(visit))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CsrGraph, ResourceBudget, artifact::staging_dir, export_graph_ipc};
    use std::{fs, sync::Arc};

    impl CatalogAccess<'_> {
        fn collect_out(&mut self, u: usize, row: &mut Vec<TypedNeighborEntry>) -> Result<()> {
            row.clear();
            self.visit_outgoing(u, |edge, _| {
                row.push(edge);
                Ok(())
            })
        }
        fn collect_in(&mut self, u: usize, row: &mut Vec<TypedNeighborEntry>) -> Result<()> {
            row.clear();
            self.visit_incoming(u, |edge, _| {
                row.push(edge);
                Ok(())
            })
        }
        fn prepare_degrees(
            &mut self,
            ids: impl Iterator<Item = u32>,
            cache: &mut DegreeCache,
        ) -> Result<()> {
            for id in ids {
                cache.request(id)?;
            }
            self.resolve_degrees(cache)
        }
    }

    fn mount(disk: &DiskGraphCatalog, room: usize) -> Result<DiskGraphCatalog> {
        let budget = ResourceBudget::new(
            "context test",
            [(Resource::Host, ((room + 8) * 5).div_ceil(4))],
        );
        disk.clone().retain_mount(
            budget.reserve(&[(Resource::Host, 8)])?,
            8,
            Arc::clone(&budget),
        )
    }

    #[test]
    fn many_neighbors_share_one_degree_pass() -> Result<()> {
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("hub");
        let mut edges = Vec::new();
        let mut reference = [0u32; 128];
        for v in 1u32..128 {
            for u in [0, (v & (v - 1)) / 2] {
                edges.push((u, v, 1.));
                reference[u as usize] += 1;
                reference[v as usize] += 1;
            }
        }
        let csr = CsrGraph::from_edges(Some(128), &edges, true)?;
        export_graph_ipc(&csr, &prefix)?;
        {
            let disk = DiskGraphCatalog::scan_ipc(&prefix, 8)?;
            let mandatory = disk.single_window_bytes()?;
            let low = mount(&disk, mandatory)?;
            {
                let mut acc = CatalogAccess::for_context(&low, &Default::default())?;
                let work = crate::Workspace::new(low.resource_budget());
                let mut cache = DegreeCache::new(0.5, &work)?;
                assert!(matches!(
                    acc.prepare_degrees(0..128, &mut cache),
                    Err(Error::BudgetExceeded { .. })
                ));
            }
            {
                // Isolate the one-window I/O assertion from degree workspace growth.
                let mut acc = CatalogAccess::for_context(&low, &Default::default())?;
                let work = crate::Workspace::new(disk.resource_budget());
                let mut cache = DegreeCache::new(0.5, &work)?;
                let ids = (0..128u32).chain(32..126);
                acc.prepare_degrees(ids.clone(), &mut cache)?;
                assert_eq!(acc.rows.stats().reads, 16);
                acc.prepare_degrees(ids, &mut cache)?;
                for (v, &expected) in reference.iter().enumerate() {
                    assert_eq!(cache.get(v as u32)?.total, expected);
                }
                let io = acc.rows.stats();
                assert_eq!((io.reads, io.cache_hits, io.cache_peak_bytes), (16, 0, 0));
                assert!(acc.reverse.is_none());
            }
            assert_eq!(
                low.resource_budget().usage(Resource::Host)?.reserved_bytes,
                8
            );
            let rich = mount(&disk, 1 << 20)?;
            {
                let mut acc = CatalogAccess::adaptive(&rich)?;
                let mut row = Vec::new();
                for v in [0, 64, 0, 64, 0, 64] {
                    acc.collect_out(v, &mut row)?;
                    assert_eq!(row.len(), csr.degrees[v] as usize);
                }
                let io = acc.rows.stats();
                assert_eq!((io.reads, io.cache_hits), (4, 2));
                assert!(io.cache_peak_bytes > 0);
            }
            {
                let opts = ContextSubgraphOpts {
                    reverse_weight_scale: 0.,
                    degree_penalty: 0.,
                    ..Default::default()
                };
                let mut acc = CatalogAccess::for_context(&rich, &opts)?;
                let mut row = Vec::new();
                // Three-hop expansion, then the four selected source rows.
                for v in [0, 8, 16, 0, 8, 16, 24] {
                    acc.collect_out(v, &mut row)?;
                    assert_eq!(row.len(), csr.degrees[v] as usize);
                }
                let io = acc.rows.stats();
                assert_eq!((io.reads, io.cache_hits), (4, 3));
            }
            for (reverse_weight_scale, degree_penalty) in [(1., 0.), (0., 0.5)] {
                let opts = ContextSubgraphOpts {
                    reverse_weight_scale,
                    degree_penalty,
                    ..Default::default()
                };
                let mut acc = CatalogAccess::for_context(&rich, &opts)?;
                let mut row = Vec::new();
                if reverse_weight_scale > 0. {
                    acc.collect_in(127, &mut row)?;
                    assert_eq!(row.len(), 2);
                } else {
                    let mut cache = DegreeCache::new(
                        degree_penalty,
                        &crate::Workspace::new(rich.resource_budget()),
                    )?;
                    acc.prepare_degrees(0..128, &mut cache)?;
                }
                let io = acc.rows.stats();
                assert_eq!((io.reads, io.cache_peak_bytes), (16, 0));
            }
            assert_eq!(
                rich.resource_budget().usage(Resource::Host)?.reserved_bytes,
                8
            );
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn partial_incoming_projection_is_never_published() -> Result<()> {
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("overflow");
        let edges = [(0, 3, 1.), (1, 3, 2.), (2, 3, 3.), (2, 3, 4.)];
        export_graph_ipc(&CsrGraph::from_edges(Some(4), &edges, true)?, &prefix)?;
        {
            let disk = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
            let mut acc = CatalogAccess::for_context(&disk, &Default::default())?;
            // Simulate a projection too small for one high-degree target.
            acc.reverse = Some(ReverseRows {
                entries: Vec::with_capacity(2),
                ..Default::default()
            });
            let mut row = Vec::new();
            for _ in 0..2 {
                acc.collect_in(3, &mut row)?;
                assert_eq!(
                    row.iter().map(|e| (e.0, e.1)).collect::<Vec<_>>(),
                    [(0, 1.), (1, 2.), (2, 3.), (2, 4.)]
                );
                assert!(
                    acc.reverse
                        .as_ref()
                        .is_some_and(|r| r.span.is_empty() && r.entries.is_empty())
                );
            }
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
