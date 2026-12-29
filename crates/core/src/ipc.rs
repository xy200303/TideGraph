//! Read the primitive, uncompressed IPC tables emitted by graph export and delta compaction.
//! A batch may contain the whole graph or straddle any number of source partitions.

use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use arrow_array::{
    Array, Float32Array, Int64Array, RecordBatch, StringArray, UInt16Array, UInt32Array,
};
use arrow_buffer::Buffer;
use arrow_ipc::convert::fb_to_schema;
use arrow_ipc::reader::{FileDecoder, read_footer_length};
use arrow_ipc::root_as_footer;

use crate::{CsrChunk, Error, Result};

fn invalid() -> Error {
    Error::InvalidArgument("invalid IPC graph block, column, or row count".into())
}

/// Sorted row ranges let a small query skip unrelated compaction batches.
#[derive(Debug)]
struct Table {
    batches: Vec<(Range<usize>, RecordBatch)>,
    rows: usize,
}

impl Table {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Graph files must remain immutable while a catalog is mounted. The
        // Arrow owner keeps this read-only mapping alive for every derived array.
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let ptr = NonNull::new(map.as_ptr().cast_mut()).ok_or_else(invalid)?;
        // SAFETY: ptr spans exactly map.len() initialized bytes owned by the Arc.
        let buf = unsafe { Buffer::from_custom_allocation(ptr, map.len(), Arc::new(map)) };
        let end = buf.len().checked_sub(10).ok_or_else(invalid)?;
        let len = read_footer_length(buf[end..].try_into().map_err(|_| invalid())?)?;
        let start = end.checked_sub(len).ok_or_else(invalid)?;
        let footer = root_as_footer(&buf[start..end]).map_err(|_| invalid())?;
        let schema = fb_to_schema(footer.schema().ok_or_else(invalid)?);
        let mut decoder = FileDecoder::new(Arc::new(schema), footer.version());
        let slice = |block: &arrow_ipc::Block| -> Result<Buffer> {
            let pos = usize::try_from(block.offset()).map_err(|_| invalid())?;
            let meta = usize::try_from(block.metaDataLength()).map_err(|_| invalid())?;
            let body = usize::try_from(block.bodyLength()).map_err(|_| invalid())?;
            let size = meta.checked_add(body).ok_or_else(invalid)?;
            if meta < 8 || pos.checked_add(size).is_none_or(|n| n > start) {
                return Err(invalid());
            }
            Ok(buf.slice_with_length(pos, size))
        };
        // GraphAr property columns may use dictionaries. Keep the mapped
        // dictionaries with their arrays and validate the same bounds as data.
        for block in footer.dictionaries().iter().flatten() {
            decoder.read_dictionary(block, &slice(block)?)?;
        }
        let mut batches = Vec::new();
        let mut rows = 0usize;
        for block in footer.recordBatches().ok_or_else(invalid)? {
            let data = slice(block)?;
            let batch = decoder
                .read_record_batch(block, &data)?
                .ok_or_else(invalid)?;
            let next = rows.checked_add(batch.num_rows()).ok_or_else(invalid)?;
            batches.push((rows..next, batch));
            rows = next;
        }
        Ok(Self { batches, rows })
    }

    fn checked(path: &Path, rows: usize) -> Result<Self> {
        let table = Self::open(path)?;
        if table.rows != rows {
            return Err(Error::InvalidArgument(format!(
                "IPC {} contains {} rows, expected {rows}",
                path.display(),
                table.rows
            )));
        }
        Ok(table)
    }

    fn optional(path: &Path, rows: usize) -> Result<Option<Self>> {
        if path.try_exists()? {
            Self::checked(path, rows).map(Some)
        } else {
            Ok(None)
        }
    }

    // Return a mapped slice ending at this column's next batch boundary.
    fn slice<T>(
        &self,
        start: usize,
        column: impl Fn(&RecordBatch) -> Result<&[T]>,
    ) -> Result<&[T]> {
        let i = self.batches.partition_point(|(r, _)| r.end <= start);
        let (range, batch) = self.batches.get(i).ok_or_else(invalid)?;
        column(batch)?
            .get(start - range.start..)
            .ok_or_else(invalid)
    }

    fn visit(
        &self,
        range: Range<usize>,
        mut f: impl FnMut(&RecordBatch, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        if range.start > range.end || range.end > self.rows {
            return Err(invalid());
        }
        let first = self.batches.partition_point(|(r, _)| r.end <= range.start);
        for (r, batch) in &self.batches[first..] {
            if r.start >= range.end {
                break;
            }
            f(
                batch,
                range.start.saturating_sub(r.start)..range.end.min(r.end) - r.start,
            )?;
        }
        Ok(())
    }

    fn values<T: Copy>(
        &self,
        range: Range<usize>,
        column: impl Fn(&RecordBatch) -> Result<&[T]>,
    ) -> Result<Vec<T>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(range.len())
            .map_err(|_| invalid())?;
        self.visit(range, |batch, part| {
            values.extend_from_slice(&column(batch)?[part]);
            Ok(())
        })?;
        Ok(values)
    }
}

fn column<A: Array + 'static>(batch: &RecordBatch, index: usize) -> Result<&A> {
    batch
        .columns()
        .get(index)
        .filter(|a| a.null_count() == 0)
        .and_then(|a| a.as_any().downcast_ref::<A>())
        .ok_or_else(invalid)
}

fn types(batch: &RecordBatch) -> Result<&[u16]> {
    Ok(column::<UInt16Array>(batch, 0)?.values())
}
fn ids(batch: &RecordBatch) -> Result<&[i64]> {
    Ok(column::<Int64Array>(batch, 0)?.values())
}

#[derive(Debug)]
pub(crate) struct EdgeTables {
    edges: Table,
    types: Option<Table>,
    seq: Option<Table>,
    timestamps: Option<Table>,
}

impl EdgeTables {
    /// Sidecars can have independent batch boundaries. Return the longest
    /// common prefix without concatenating or copying any mapped columns.
    pub(crate) fn window(
        &self,
        start: usize,
        limit: usize,
    ) -> Result<crate::catalog::adjacency::Columns<'_>> {
        use crate::catalog::adjacency::Columns;
        let columns = Columns {
            indices: self
                .edges
                .slice(start, |b| Ok(column::<UInt32Array>(b, 0)?.values()))?,
            weights: self
                .edges
                .slice(start, |b| Ok(column::<Float32Array>(b, 1)?.values()))?,
            edge_types: self
                .types
                .as_ref()
                .map(|t| t.slice(start, types))
                .transpose()?,
            edge_seq_ids: self.seq.as_ref().map(|t| t.slice(start, ids)).transpose()?,
            timestamps_ms: self
                .timestamps
                .as_ref()
                .map(|t| t.slice(start, ids))
                .transpose()?,
        };
        let take = limit
            .min(columns.indices.len())
            .min(columns.edge_types.map_or(limit, <[_]>::len))
            .min(columns.edge_seq_ids.map_or(limit, <[_]>::len))
            .min(columns.timestamps_ms.map_or(limit, <[_]>::len));
        Ok(columns.slice(0..take))
    }
}

#[derive(Debug)]
pub(crate) struct IpcGraph {
    indptr: Table,
    pub max_degree: u32,
    pub directed: bool,
    pub counts: crate::EdgeCounts,
    tables: OnceLock<EdgeTables>,
}

impl IpcGraph {
    pub fn open(prefix: &Path) -> Result<Self> {
        let table = Table::open(&prefix.with_extension("indptr.arrow"))?;
        let (_, batch) = table.batches.first().ok_or_else(invalid)?;
        let meta = batch.schema_ref().metadata();
        if meta.get("tg_layout").map(String::as_str) != Some("expanded-csr-v1") {
            return Err(Error::InvalidArgument(
                "IPC adjacency requires expanded-csr-v1 metadata".into(),
            ));
        }
        let directed = meta
            .get("directed")
            .and_then(|v| v.parse::<bool>().ok())
            .ok_or_else(invalid)?;
        let number = |name: &str| meta.get(name).and_then(|v| v.parse::<usize>().ok());
        let counts = crate::EdgeCounts::read(
            directed,
            number("edge_num").ok_or_else(invalid)?,
            number("logical_edges"),
            number("self_loops"),
        )?;
        if table.rows == 0 || table.rows - 1 > u32::MAX as usize {
            return Err(invalid());
        }
        // Batches split a single global index. The first entry after a split
        // closes the last row of the previous batch, without a second zero.
        let mut last = None;
        let mut max_degree = 0;
        for (_, part) in &table.batches {
            for &value in ids(part)? {
                if let Some(prev) = last {
                    let d = value
                        .checked_sub(prev)
                        .and_then(|d| u32::try_from(d).ok())
                        .ok_or_else(invalid)?;
                    max_degree = max_degree.max(d);
                } else if value != 0 {
                    return Err(invalid());
                }
                last = Some(value);
            }
        }
        if last.and_then(|v| usize::try_from(v).ok()) != Some(counts.entries) {
            return Err(Error::InvalidArgument(
                "IPC counts disagree with indptr".into(),
            ));
        }
        Ok(Self {
            indptr: table,
            max_degree,
            directed,
            counts,
            tables: OnceLock::new(),
        })
    }

    pub fn num_nodes(&self) -> usize {
        self.indptr.rows - 1
    }

    pub fn position(&self, row: usize) -> Result<usize> {
        let parts = &self.indptr.batches;
        let i = parts.partition_point(|(r, _)| r.end <= row);
        let (r, batch) = parts.get(i).ok_or_else(invalid)?;
        Ok(ids(batch)?[row - r.start] as usize)
    }

    pub fn degrees(&self) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.num_nodes())
            .map_err(|_| invalid())?;
        let mut prev = 0;
        self.indptr.visit(1..self.indptr.rows, |batch, part| {
            for &v in &ids(batch)?[part] {
                out.push((v - prev) as u32);
                prev = v;
            }
            Ok(())
        })?;
        Ok(out)
    }

    pub(crate) fn edge_tables(&self, prefix: &Path, num_edges: usize) -> Result<&EdgeTables> {
        if self.tables.get().is_none() {
            let tables = EdgeTables {
                edges: Table::checked(&prefix.with_extension("edges.arrow"), num_edges)?,
                types: Table::optional(&prefix.with_extension("edge_types.arrow"), num_edges)?,
                seq: Table::optional(&prefix.with_extension("edge_seq_ids.arrow"), num_edges)?,
                timestamps: Table::optional(&prefix.with_extension("timestamps.arrow"), num_edges)?,
            };
            // Concurrent first readers may race to publish equivalent immutable mappings.
            let _ = self.tables.set(tables);
        }
        self.tables.get().ok_or_else(invalid)
    }

    pub(crate) fn visit_ends(
        &self,
        nodes: Range<usize>,
        limit: usize,
        mut visit: impl FnMut(&[i64]) -> Result<()>,
    ) -> Result<()> {
        self.indptr
            .visit(nodes.start + 1..nodes.end + 1, |batch, range| {
                for ends in ids(batch)?[range].chunks(limit) {
                    visit(ends)?;
                }
                Ok(())
            })
    }

    pub fn read_chunk(
        &self,
        prefix: &Path,
        chunk_idx: usize,
        nodes: Range<usize>,
        num_edges: usize,
    ) -> Result<CsrChunk> {
        let mut indptr = self.indptr.values(
            nodes.start..nodes.end.checked_add(1).ok_or_else(invalid)?,
            ids,
        )?;
        let base = *indptr.first().ok_or_else(invalid)?;
        let range = base as usize..indptr[nodes.len()] as usize;
        for v in &mut indptr {
            *v -= base;
        }
        let tables = self.edge_tables(prefix, num_edges)?;
        Ok(CsrChunk {
            chunk_idx,
            start_node: nodes.start,
            num_nodes: nodes.len(),
            indptr,
            indices: tables
                .edges
                .values(range.clone(), |b| Ok(column::<UInt32Array>(b, 0)?.values()))?,
            weights: tables.edges.values(range.clone(), |b| {
                Ok(column::<Float32Array>(b, 1)?.values())
            })?,
            edge_types: tables
                .types
                .as_ref()
                .map(|t| t.values(range.clone(), types))
                .transpose()?,
            timestamps_ms: tables
                .timestamps
                .as_ref()
                .map(|t| t.values(range.clone(), ids))
                .transpose()?,
            edge_seq_ids: tables
                .seq
                .as_ref()
                .map(|t| t.values(range, ids))
                .transpose()?,
        })
    }
}

/// Read a row partition with global destination IDs. Full graph readers keep
/// enforcing square bounds independently of the checkpoint partition size.
pub fn read_csr_tile_ipc(
    prefix: &Path,
    rows: usize,
    edges: usize,
    total_nodes: usize,
) -> Result<crate::CsrGraph> {
    if rows > total_nodes {
        return Err(invalid());
    }
    let count = rows.checked_add(1).ok_or_else(invalid)?;
    let ptr = Table::checked(&prefix.with_extension("indptr.arrow"), count)?;
    let data = Table::checked(&prefix.with_extension("edges.arrow"), edges)?;
    let indptr = ptr.values(0..count, ids)?;
    let indices = data.values(0..edges, |batch| {
        Ok(column::<UInt32Array>(batch, 0)?.values())
    })?;
    if indices.iter().any(|&v| v as usize >= total_nodes) {
        return Err(invalid());
    }
    let weights = data.values(0..edges, |batch| {
        Ok(column::<Float32Array>(batch, 1)?.values())
    })?;
    crate::CsrGraph::new_tile(rows, indptr, indices, weights)
}

pub(crate) fn visit_node_names(
    prefix: &Path,
    n: usize,
    mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<bool> {
    let Some(table) = Table::optional(&prefix.with_extension("names.arrow"), n)? else {
        return Ok(false);
    };
    table.visit(0..n, |b, part| {
        let col = column::<StringArray>(b, 0)?;
        for i in part {
            visit(col.value(i))?;
        }
        Ok(())
    })?;
    Ok(true)
}

pub(crate) fn node_names(prefix: &Path, n: usize) -> Result<Option<Vec<String>>> {
    let mut names = Vec::new();
    let present = visit_node_names(prefix, n, |name| {
        if names.is_empty() {
            names.reserve_exact(n);
        }
        names.push(name.to_owned());
        Ok(())
    })?;
    Ok(present.then_some(names))
}

/// GraphAr extension tables are immutable, uncompressed Arrow IPC. Validate
/// the single record batch by mapping it, without copying its payload.
pub(crate) fn check_properties(path: &Path, rows: usize) -> Result<()> {
    if Table::checked(path, rows)?.batches.len() != 1 {
        return Err(invalid());
    }
    Ok(())
}

pub(crate) fn visit_node_types(
    prefix: &Path,
    n: usize,
    mut visit: impl FnMut(u16) -> Result<()>,
) -> Result<()> {
    let table = Table::checked(&prefix.with_extension("node_types.arrow"), n)?;
    table.visit(0..n, |batch, part| {
        for &value in &types(batch)?[part] {
            visit(value)?;
        }
        Ok(())
    })
}

pub(crate) fn node_type(prefix: &Path, n: usize, node: usize) -> Result<u16> {
    let table = Table::checked(&prefix.with_extension("node_types.arrow"), n)?;
    let mut value = None;
    table.visit(node..node + 1, |batch, part| {
        value = types(batch)?.get(part.start).copied();
        Ok(())
    })?;
    value.ok_or_else(invalid)
}

pub(crate) fn node_types(prefix: &Path, n: usize) -> Result<Option<Vec<u16>>> {
    Table::optional(&prefix.with_extension("node_types.arrow"), n)?
        .map(|t| t.values(0..n, types))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CsrGraph, DiskGraphCatalog, export_graph_ipc};
    use arrow_ipc::writer::FileWriter;

    #[test]
    fn split_index_rejects_inconsistent_global_positions() -> Result<()> {
        let root = std::env::temp_dir().join(format!("tg_split_index_{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let prefix = root.join("graph");
        let graph = CsrGraph::from_edges(Some(3), &[(0, 1, 1.), (1, 0, 2.), (2, 0, 3.)], true)?;
        let batch = RecordBatch::try_from_iter([(
            "indptr",
            Arc::new(Int64Array::from(vec![0_i64, 2])) as arrow_array::ArrayRef,
        )])?;
        let schema = batch
            .schema()
            .as_ref()
            .clone()
            .with_metadata(graph.edge_counts().ipc_metadata(true));
        for tail in [[1_i64, 3], [2, 2], [2, 3]] {
            {
                let mut file = FileWriter::try_new(
                    File::create(prefix.with_extension("indptr.arrow"))?,
                    &schema,
                )?;
                file.write(&batch)?;
                file.write(&RecordBatch::try_new(
                    Arc::new(schema.clone()),
                    vec![Arc::new(Int64Array::from(tail.to_vec()))],
                )?)?;
                file.finish()?;
            }
            if tail == [2, 3] {
                let loaded = IpcGraph::open(&prefix)?;
                assert_eq!(loaded.degrees()?, [2, 0, 1]);
                assert!(loaded.position(4).is_err());
            } else {
                assert!(IpcGraph::open(&prefix).is_err());
            }
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn mapped_rows_cross_batches_and_preserve_metadata() -> Result<()> {
        let root = std::env::temp_dir().join(format!("tg_ipc_batches_{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let prefix = root.join("cross");
        let graph = CsrGraph::from_edges(Some(4), &[(0, 1, 1.), (0, 2, 2.), (1, 2, 3.)], false)?
            .with_timestamps_ms(Some(vec![1, 2, 1, 3, 2, 3]))?
            .with_node_types(Some(vec![1, 2, 3, 4]))?
            .with_edge_types(Some(vec![1, 2, 1, 3, 2, 3]))?
            .with_edge_seq_ids(Some(vec![6, 5, 6, 4, 5, 4]))?;
        export_graph_ipc(&graph, &prefix)?;
        let edge_path = prefix.with_extension("edges.arrow");
        {
            let batch = RecordBatch::try_from_iter([
                (
                    "indices",
                    Arc::new(UInt32Array::from(graph.indices.clone())) as arrow_array::ArrayRef,
                ),
                (
                    "weights",
                    Arc::new(Float32Array::from(graph.weights.clone())) as arrow_array::ArrayRef,
                ),
            ])?;
            let mut writer = FileWriter::try_new(File::create(&edge_path)?, batch.schema_ref())?;
            writer.write(&batch.slice(0, 3))?;
            writer.write(&batch.slice(3, 3))?;
            writer.finish()?;
        }
        {
            let catalog = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
            let crossing = catalog.read_chunk(1)?;
            assert_eq!(crossing.indices, graph.indices[2..4]);
            assert_eq!(crossing.edge_types, Some(vec![1, 3]));
            assert_eq!(crossing.edge_seq_ids, Some(vec![6, 4]));
            let result =
                catalog.stream_chunks_ping_pong(|_| Err(Error::InvalidArgument("stop".into())));
            assert!(matches!(result, Err(Error::InvalidArgument(s)) if s=="stop"));
            let full = catalog.materialize_in_memory()?;
            assert!(!full.directed);
            assert_eq!(full.indices, graph.indices);
            assert_eq!(full.weights, graph.weights);
            assert_eq!(full.timestamps_ms, graph.timestamps_ms);
            assert_eq!(full.node_types, graph.node_types);
        }
        std::fs::write(edge_path, b"broken IPC")?;
        let catalog = DiskGraphCatalog::scan_ipc(&prefix, 1)?;
        assert!(catalog.read_chunk(0).is_err());
        drop(catalog);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
