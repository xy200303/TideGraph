//! Sequential edge access. A source can resume in the next page. Consumers
//! that require a complete neighborhood must use a row window instead.
use super::{
    CatalogBacking, DiskGraphCatalog,
    adjacency::{Columns, column},
};
use crate::{CancellationToken, Error, Result, artifact::check_entry, graphar::snapshot::GROUP};
use arrow_array::{Int64Array, RecordBatch};
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use std::fs::File;

mod lookup;
mod selected;
mod sweep;
mod weighted;
pub use selected::{RowSelection, SelectedRows};
pub use sweep::EdgeSweep;
pub use weighted::{WeightTail, WeightedScan};

/// Local CSR spans, global destination IDs. All columns have the same
/// lifetime. The callback cannot retain a page across a decoder refill.
pub struct EdgePage<'a> {
    pub start_node: usize,
    pub indptr: &'a [i64],
    pub indices: &'a [u32],
    pub weights: &'a [f32],
    pub edge_types: Option<&'a [u16]>,
    pub edge_seq_ids: Option<&'a [i64]>,
    pub timestamps_ms: Option<&'a [i64]>,
    /// Still unread in the last row. Zero at a complete row boundary.
    pub remaining_in_row: usize,
}

/// The plan and kernel share an immutable scan shape. A delta view must
/// use the merge-aware chunk reader to preserve visible edits.
#[derive(Clone, Copy)]
pub struct EdgeScan<'a> {
    disk: &'a DiskGraphCatalog,
    page_entries: Option<usize>,
}

fn invalid() -> Error {
    Error::InvalidArgument("inconsistent GraphAr edge page or row boundaries".into())
}

impl DiskGraphCatalog {
    /// Ordered traversal may split even a small immutable block when the
    /// active state leaves too little room for a complete decode. Edits must
    /// always use the merge-aware window.
    pub fn fit_selected_scan(&self, available_bytes: usize) -> Result<EdgeScan<'_>> {
        EdgeScan {
            disk: self,
            page_entries: self.changes.is_none().then_some(GROUP),
        }
        .fit_window(available_bytes)
    }

    pub fn edge_scan(&self) -> EdgeScan<'_> {
        let rows = self.chunk_nodes.min(self.num_nodes);
        let entries = self
            .num_edges
            .min(rows.saturating_mul(self.max_degree as usize));
        let paged = self.changes.is_none() && (rows >= GROUP || entries > GROUP);
        EdgeScan {
            disk: self,
            page_entries: paged.then_some(GROUP),
        }
    }
}

impl EdgeScan<'_> {
    pub fn num_nodes(self) -> usize {
        self.disk.num_nodes
    }
    pub fn num_chunks(self) -> usize {
        self.disk.num_chunks
    }
    pub fn num_edges(self) -> usize {
        self.disk.num_edges
    }
    pub fn page_entries(self) -> Option<usize> {
        self.page_entries
    }

    /// Reduce an Arrow batch before opening either decoder. One pointer
    /// and one adjacency are the lower bound, checked by admission.
    pub fn fit_window(mut self, available_bytes: usize) -> Result<Self> {
        if let Some(mut limit) = self.page_entries {
            while limit > 1 && self.window_bytes()? > available_bytes {
                limit /= 2;
                self.page_entries = Some(limit);
            }
        }
        Ok(self)
    }

    /// Decoded payload only. One Arrow row-pointer batch, a reusable local
    /// indptr and one adjacency batch including the quantized weight column.
    /// Parquet metadata, codec internals and OS caches are separate.
    pub fn window_bytes(self) -> Result<usize> {
        let Some(limit) = self.page_entries else {
            return self.disk.single_window_bytes();
        };
        let pointers = limit.min(self.disk.chunk_nodes.saturating_add(1));
        let width = 8
            + usize::from(self.disk.is_graphar())
            + usize::from(self.disk.has_timestamps) * 8
            + usize::from(self.disk.has_edge_types) * 2
            + usize::from(self.disk.has_edge_seq_ids) * 8;
        Ok((2 * pointers + 1) * 8 + width * limit.min(self.disk.num_edges))
    }

    /// Every physical adjacency is visited once, including repeated edges.
    /// Empty rows may be skipped. The caller publishes only after success.
    pub fn for_each_page(
        self,
        cancel: &CancellationToken,
        consume: impl FnMut(EdgePage<'_>) -> Result<()>,
    ) -> Result<usize> {
        self.visit_chunks(0..self.disk.num_chunks, cancel, consume)
    }

    fn visit_chunks(
        self,
        range: std::ops::Range<usize>,
        cancel: &CancellationToken,
        mut consume: impl FnMut(EdgePage<'_>) -> Result<()>,
    ) -> Result<usize> {
        cancel.check()?;
        let mut entries = 0usize;
        let mut pages = 0usize;
        let mut visit = |page: EdgePage<'_>| {
            cancel.check()?;
            entries = entries
                .checked_add(page.indices.len())
                .filter(|&n| n <= self.disk.num_edges)
                .ok_or_else(invalid)?;
            consume(page)?;
            pages += 1;
            cancel.check()
        };
        let mut local = Vec::new();
        if let Some(limit) = self.page_entries {
            local
                .try_reserve_exact(limit.min(self.disk.chunk_nodes.saturating_add(1)) + 1)
                .map_err(|e| Error::Runtime(e.to_string()))?;
        }
        let complete = range == (0..self.disk.num_chunks);
        for i in range {
            cancel.check()?;
            if let Some(limit) = self.page_entries {
                self.scan_pages(i, limit, cancel, &mut local, &mut visit)?;
            } else {
                let b = self.disk.read_chunk(i)?;
                visit(EdgePage::from_chunk(&b))?;
            }
        }
        if complete
            && (entries != self.disk.num_edges
                || (self.disk.num_chunks == 0 && self.disk.num_nodes != 0))
        {
            return Err(invalid());
        }
        Ok(pages)
    }

    fn scan_pages(
        self,
        index: usize,
        limit: usize,
        cancel: &CancellationToken,
        local: &mut Vec<i64>,
        visit: &mut impl FnMut(EdgePage<'_>) -> Result<()>,
    ) -> Result<()> {
        let disk = self.disk;
        let start = index
            .checked_mul(disk.chunk_nodes)
            .filter(|&v| v < disk.num_nodes)
            .ok_or_else(invalid)?;
        let rows = disk.chunk_nodes.min(disk.num_nodes - start);
        let mut cursor = RowCursor {
            disk,
            node: start,
            end: start + rows,
            position: 0,
            limit,
            local,
            cancel,
        };
        match &disk.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let pointers = open_chunk(root_dir, index, "offset", limit)?.build()?;
                let adj = open_chunk(root_dir, index, "adj_list", limit)?;
                let schema = adj.schema();
                if schema.index_of("edge_type").is_ok() != disk.has_edge_types
                    || schema.index_of("edge_seq_id").is_ok() != disk.has_edge_seq_ids
                    || schema.index_of("timestamp_ms").is_ok() != disk.has_timestamps
                    || schema.index_of("destination").is_err()
                    || schema.index_of("weight").is_err()
                {
                    return Err(invalid());
                }

                let mut data = ParquetPages {
                    reader: adj.build()?,
                    batch: None,
                    consumed: 0,
                };
                let mut initial = true;
                for block in pointers {
                    let block = block?;
                    let mut ends: &[i64] = column::<Int64Array>(&block, "offset")?.values();
                    if initial {
                        ends = ends.strip_prefix(&[0]).ok_or_else(invalid)?;
                        initial = false;
                    }
                    cursor.push(ends, &mut data, visit)?;
                }
                if initial
                    || data
                        .batch
                        .as_ref()
                        .is_some_and(|b| data.consumed != b.num_rows())
                    || data.reader.next().transpose()?.is_some()
                {
                    return Err(invalid());
                }
            }
            CatalogBacking::ArrowIpcPrefix { prefix, graph } => {
                let mut data = graph.edge_tables(prefix, disk.num_edges)?;
                cursor.position = graph.position(start)?;
                graph.visit_ends(start..cursor.end, limit, |ends| {
                    cursor.push(ends, &mut data, visit)
                })?;
            }
        }
        if cursor.node != cursor.end {
            return Err(invalid());
        }
        Ok(())
    }
}

fn open_chunk(
    root: &std::path::Path,
    index: usize,
    name: &str,
    limit: usize,
) -> Result<ParquetRecordBatchReaderBuilder<File>> {
    let path = root
        .join("edge/node_sim_node/ordered_by_source")
        .join(name)
        .join(format!("chunk{index}.parquet"));
    check_entry(&path, false)?;
    Ok(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.with_batch_size(limit))
}

/// A reader lends a nonempty prefix up to the next physical batch boundary.
trait EdgeInput {
    fn take_columns(&mut self, position: usize, count: usize) -> Result<Columns<'_>>;
}

impl EdgeInput for &crate::ipc::EdgeTables {
    fn take_columns(&mut self, position: usize, count: usize) -> Result<Columns<'_>> {
        self.window(position, count)
    }
}

struct ParquetPages {
    reader: ParquetRecordBatchReader,
    batch: Option<RecordBatch>,
    consumed: usize,
}

impl EdgeInput for ParquetPages {
    fn take_columns(&mut self, _: usize, count: usize) -> Result<Columns<'_>> {
        if self
            .batch
            .as_ref()
            .is_some_and(|b| self.consumed == b.num_rows())
        {
            self.batch = None;
        }
        if self.batch.is_none() {
            self.batch = Some(self.reader.next().ok_or_else(invalid)??);
            self.consumed = 0;
        }
        let data = Columns::borrow(self.batch.as_ref().ok_or_else(invalid)?)?;
        let begin = self.consumed;
        self.consumed += count.min(data.indices.len() - begin);
        Ok(data.slice(begin..self.consumed))
    }
}

/// Advance the source row only after its final edge. This joins independent
/// indptr and column batch boundaries for both mapped and decoded inputs.
struct RowCursor<'a> {
    disk: &'a DiskGraphCatalog,
    node: usize,
    end: usize,
    position: usize,
    limit: usize,
    local: &'a mut Vec<i64>,
    cancel: &'a CancellationToken,
}

impl RowCursor<'_> {
    fn push(
        &mut self,
        mut ends: &[i64],
        data: &mut impl EdgeInput,
        visit: &mut impl FnMut(EdgePage<'_>) -> Result<()>,
    ) -> Result<()> {
        self.cancel.check()?;
        if ends.len() > self.end - self.node || ends.len() > self.limit {
            return Err(invalid());
        }
        let mut last = self.position;
        for &end in ends {
            let next = usize::try_from(end).map_err(|_| invalid())?;
            if next < last
                || next - last > self.disk.max_degree as usize
                || next > self.disk.num_edges
            {
                return Err(invalid());
            }
            last = next;
        }
        while self.position < last {
            self.cancel.check()?;
            let count = self.limit.min(last - self.position);
            let cols = data.take_columns(self.position, count)?;
            let take = cols.indices.len();
            if take == 0
                || take > count
                || cols
                    .indices
                    .iter()
                    .any(|&v| v as usize >= self.disk.num_nodes)
                || cols.weights.iter().any(|w| !w.is_finite())
                || cols.edge_types.is_some() != self.disk.has_edge_types
                || cols.edge_seq_ids.is_some() != self.disk.has_edge_seq_ids
                || cols.timestamps_ms.is_some() != self.disk.has_timestamps
            {
                return Err(invalid());
            }
            let edge_end = self.position + take;
            let complete = ends.partition_point(|&end| end as usize <= edge_end);
            self.local.clear();
            self.local.push(0);
            self.local.extend(
                ends[..complete]
                    .iter()
                    .map(|&end| end - self.position as i64),
            );
            let mut remaining_in_row = 0;
            if self.local.last() != Some(&(take as i64)) {
                remaining_in_row = *ends.get(complete).ok_or_else(invalid)? as usize - edge_end;
                self.local.push(take as i64);
            }
            visit(EdgePage {
                start_node: self.node,
                remaining_in_row,
                indptr: self.local,
                indices: cols.indices,
                weights: cols.weights,
                edge_types: cols.edge_types,
                edge_seq_ids: cols.edge_seq_ids,
                timestamps_ms: cols.timestamps_ms,
            })?;
            self.node += complete;
            ends = &ends[complete..];
            self.position = edge_end;
        }
        self.node += ends.len();
        Ok(())
    }
}
