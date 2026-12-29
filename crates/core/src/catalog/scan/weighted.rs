//! An ordered edge page plus optional access to the rest of its last row.
//! IPC lends mapped slices. GraphAr opens at most one additional, forward-only
//! weight projection per partition, and only for a row spanning pages.
use super::{
    CatalogBacking, DiskGraphCatalog, EdgePage, EdgeScan, GROUP, column, invalid, open_chunk,
};
use crate::{CancellationToken, Result};
use arrow_array::{Float32Array, RecordBatch};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReader};

#[derive(Clone, Copy)]
pub struct WeightedScan<'a>(EdgeScan<'a>);

impl DiskGraphCatalog {
    /// Edited snapshots require a merge-aware chunk window.
    pub fn fit_weighted_scan(&self, available_bytes: usize) -> Result<Option<WeightedScan<'_>>> {
        if self.changes.is_some() {
            return Ok(None);
        }
        let mut scan = WeightedScan(EdgeScan {
            disk: self,
            page_entries: Some(GROUP),
        });
        while scan.page_entries() > 1 && scan.window_bytes()? > available_bytes {
            scan.0.page_entries = Some(scan.page_entries() / 2);
        }
        Ok(Some(scan))
    }
}

impl WeightedScan<'_> {
    pub fn num_nodes(self) -> usize {
        self.0.num_nodes()
    }

    pub fn num_chunks(self) -> usize {
        self.0.num_chunks()
    }

    pub fn page_entries(self) -> usize {
        self.0.page_entries.unwrap_or(1)
    }

    pub fn window_bytes(self) -> Result<usize> {
        let extra = if self.0.disk.is_graphar() {
            size_of::<f32>() * self.page_entries().min(self.0.num_edges())
        } else {
            0
        };
        Ok(self.0.window_bytes()? + extra)
    }

    /// Only the first fragment of a split row offers lookahead. The caller
    /// can fold that suffix once and reuse its scalar across later fragments.
    pub fn visit(
        self,
        cancel: &CancellationToken,
        mut consume: impl FnMut(EdgePage<'_>, Option<WeightTail<'_>>) -> Result<()>,
    ) -> Result<usize> {
        let disk = self.0.disk;
        if disk.chunk_nodes == 0 {
            return Err(invalid());
        }
        let mut chunk = None;
        let mut position = 0usize;
        let mut projection = None;
        let mut continued = None;
        self.0.for_each_page(cancel, |page| {
            let index = page.start_node / disk.chunk_nodes;
            if chunk != Some(index) {
                chunk = Some(index);
                projection = None;
                position = match &disk.backing {
                    CatalogBacking::GraphArDir { .. } => 0,
                    CatalogBacking::ArrowIpcPrefix { graph, .. } => {
                        graph.position(page.start_node)?
                    }
                };
            }
            position = position
                .checked_add(page.indices.len())
                .ok_or_else(invalid)?;
            let last = page.start_node + page.indptr.len() - 2;
            let split = (page.remaining_in_row > 0).then_some(last);
            let tail = (split.is_some() && continued != split).then_some(WeightTail {
                disk,
                index,
                position,
                remaining: page.remaining_in_row,
                limit: self.page_entries(),
                projection: &mut projection,
                cancel,
            });
            continued = split;
            consume(page, tail)
        })
    }
}

/// A single-use forward read. No destination, sidecar or per-vertex
/// normalization array is retained while summing a long neighborhood.
pub struct WeightTail<'a> {
    disk: &'a DiskGraphCatalog,
    index: usize,
    position: usize,
    remaining: usize,
    limit: usize,
    projection: &'a mut Option<Projection>,
    cancel: &'a CancellationToken,
}

impl WeightTail<'_> {
    pub fn visit(self, mut consume: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let mut position = self.position;
        let end = position
            .checked_add(self.remaining)
            .filter(|&n| n <= self.disk.num_edges)
            .ok_or_else(invalid)?;
        match &self.disk.backing {
            CatalogBacking::ArrowIpcPrefix { prefix, graph } => {
                let data = graph.edge_tables(prefix, self.disk.num_edges)?;
                while position < end {
                    self.cancel.check()?;
                    let w = data
                        .window(position, self.limit.min(end - position))?
                        .weights;
                    if w.is_empty() {
                        return Err(invalid());
                    }
                    consume(w)?;
                    position += w.len();
                }
            }
            CatalogBacking::GraphArDir { root_dir } => {
                let weights = match self.projection {
                    Some(reader) => reader,
                    None => {
                        let adj = open_chunk(root_dir, self.index, "adj_list", self.limit)?;
                        let field = adj.schema().index_of("weight")?;
                        let mask = ProjectionMask::roots(adj.parquet_schema(), [field]);
                        self.projection.insert(Projection {
                            reader: adj.with_projection(mask).with_offset(position).build()?,
                            batch: None,
                            start: position,
                        })
                    }
                };
                while position < end {
                    self.cancel.check()?;
                    if weights.batch.is_none() {
                        weights.batch = Some(weights.reader.next().ok_or_else(invalid)??);
                    }
                    let batch = weights.batch.as_ref().ok_or_else(invalid)?;
                    let next = weights
                        .start
                        .checked_add(batch.num_rows())
                        .ok_or_else(invalid)?;
                    if position < next {
                        let values = column::<Float32Array>(batch, "weight")?.values();
                        let stop = end.min(next);
                        consume(&values[position - weights.start..stop - weights.start])?;
                        position = stop;
                    }
                    if position >= next {
                        weights.batch = None;
                        weights.start = next;
                    }
                }
            }
        }
        Ok(())
    }
}

struct Projection {
    reader: ParquetRecordBatchReader,
    batch: Option<RecordBatch>,
    start: usize,
}
