//! Ordered frontier access. Decode a selected GraphAr block once per pass.
//! Mapped IPC has a global row index, so it can skip unrelated edges entirely.
use super::{CatalogBacking, EdgeScan, RowCursor, invalid};
use crate::{
    CancellationToken, Error, Result,
    catalog::{ChunkIo, ChunkWindow},
};

/// Sources must be strictly increasing within a pass. The consumer can
/// change the next frontier but must not enqueue it into the current pass.
/// Empty source rows require no callback. No fragment outlives the callback.
pub trait RowSelection {
    fn next_source(&mut self) -> Result<Option<usize>>;
    fn accept(&mut self, source: usize, indices: &[u32], weights: &[f32]) -> Result<()>;
}

enum Access<'a> {
    Cached(ChunkWindow<'a>),
    Segments {
        scan: EdgeScan<'a>,
        limit: usize,
        local: Vec<i64>,
        io: ChunkIo,
    },
}

/// A job owns one reader across all its passes. The runtime admits the
/// full chunk window or a bounded scan before transferring it to the kernel.
pub struct SelectedRows<'a>(Access<'a>);

impl<'a> SelectedRows<'a> {
    pub fn chunks(window: ChunkWindow<'a>) -> Self {
        Self(Access::Cached(window))
    }

    pub fn pages(scan: EdgeScan<'a>) -> Result<Self> {
        let limit = scan.page_entries.ok_or_else(|| {
            Error::InvalidArgument("selected pages require a splittable snapshot".into())
        })?;
        let mut local = Vec::new();
        local
            .try_reserve_exact(limit.min(scan.disk.chunk_nodes.saturating_add(1)) + 1)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        Ok(Self(Access::Segments {
            scan,
            limit,
            local,
            io: ChunkIo::default(),
        }))
    }

    pub fn num_nodes(&self) -> usize {
        match &self.0 {
            Access::Cached(rows) => rows.num_nodes(),
            Access::Segments { scan, .. } => scan.num_nodes(),
        }
    }

    pub fn stats(&self) -> ChunkIo {
        match &self.0 {
            Access::Cached(rows) => rows.stats(),
            Access::Segments { io, .. } => *io,
        }
    }

    pub fn visit(
        &mut self,
        rows: &mut impl RowSelection,
        cancel: &CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        let nodes = self.num_nodes();
        let mut last = None;
        let mut advance = |rows: &mut _| {
            cancel.check()?;
            let next = RowSelection::next_source(rows)?;
            if let Some(node) = next {
                if node >= nodes || last.is_some_and(|prev| node <= prev) {
                    return Err(Error::InvalidArgument(
                        "expected ascending in-range source IDs".into(),
                    ));
                }
                last = Some(node);
            }
            Ok(next)
        };
        let mut source = advance(rows)?;
        let (scan, limit, local, io) = match &mut self.0 {
            Access::Segments {
                scan,
                limit,
                local,
                io,
            } => (scan, *limit, local, io),
            Access::Cached(window) => {
                while let Some(u) = source {
                    let (ids, weights) = window.row(u)?;
                    if !ids.is_empty() {
                        rows.accept(u, ids, weights)?;
                    }
                    source = advance(rows)?;
                }
                return Ok(());
            }
        };
        let disk = scan.disk;
        if source.is_none() {
            return Ok(());
        }
        if disk.chunk_nodes == 0 {
            return Err(invalid());
        }
        match &disk.backing {
            CatalogBacking::ArrowIpcPrefix { prefix, graph } => {
                let mut data = graph.edge_tables(prefix, disk.num_edges)?;
                let mut last_chunk = None;
                while let Some(u) = source {
                    let idx = u / disk.chunk_nodes;
                    if last_chunk != Some(idx) {
                        io.reads += 1;
                        last_chunk = Some(idx);
                    }
                    let mut cursor = RowCursor {
                        disk,
                        node: u,
                        end: u + 1,
                        position: graph.position(u)?,
                        limit,
                        local,
                        cancel,
                    };
                    let end = i64::try_from(graph.position(u + 1)?).map_err(|_| invalid())?;
                    cursor.push(&[end], &mut data, &mut |part| {
                        io.pages_read += 1;
                        rows.accept(u, part.indices, part.weights)
                    })?;
                    source = advance(rows)?;
                }
            }
            CatalogBacking::GraphArDir { .. } => {
                while let Some(start) = source {
                    let idx = start / disk.chunk_nodes;
                    io.reads += 1;
                    let mut entries = 0usize;
                    scan.scan_pages(idx, limit, cancel, local, &mut |page| {
                        io.pages_read += 1;
                        entries = entries
                            .checked_add(page.indices.len())
                            .ok_or_else(invalid)?;
                        let end = page.start_node + page.indptr.len() - 1;
                        while let Some(u) = source.filter(|&u| u < end) {
                            if u >= page.start_node {
                                let i = u - page.start_node;
                                let range = page.indptr[i] as usize..page.indptr[i + 1] as usize;
                                if !range.is_empty() {
                                    rows.accept(
                                        u,
                                        &page.indices[range.clone()],
                                        &page.weights[range],
                                    )?;
                                }
                                // The same active source must consume the next fragment.
                                if u + 1 == end && page.remaining_in_row > 0 {
                                    break;
                                }
                            }
                            source = advance(rows)?;
                        }
                        Ok(())
                    })?;
                    if disk.num_chunks == 1 && entries != disk.num_edges {
                        return Err(invalid());
                    }
                    // A chunk can end with one or more entirely empty pointer batches.
                    while source.is_some_and(|u| u / disk.chunk_nodes == idx) {
                        source = advance(rows)?;
                    }
                }
            }
        }
        cancel.check()
    }
}
