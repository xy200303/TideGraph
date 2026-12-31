//! Optional TG GraphAr extension. IPC batches follow immutable CSR row
//! order across chunk boundaries. Scalar-only scans never decode it.

use crate::{Error, RecordBatch, Result};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

pub(crate) const NODES: &str = "tg_node_properties.arrow";
pub(crate) const EDGES: &str = "tg_edge_properties.arrow";

pub(crate) fn size(path: &Path) -> Result<usize> {
    if !path.try_exists()? {
        return Ok(0);
    }
    let bytes = usize::try_from(path.metadata()?.len())
        .map_err(|_| Error::InvalidArgument("property table exceeds address space".into()))?;
    if bytes == 0 {
        return Err(Error::InvalidArgument("empty property file".into()));
    }
    Ok(bytes)
}

pub(crate) fn write(path: &Path, properties: Option<&RecordBatch>) -> Result<()> {
    if let Some(batch) = properties {
        let file = File::create_new(path)?;
        let mut writer = FileWriter::try_new(file, batch.schema_ref())?;
        writer.write(batch)?;
        writer.finish()?;
    }
    Ok(())
}

fn mismatch() -> Error {
    Error::InvalidArgument("property table does not match CSR rows".into())
}

impl super::StreamingGraphArWriter {
    /// Run after the last source owner seals its output. Re-read one tile
    /// at a time so local, restored and remote rows share the same ordering.
    /// The IPC file stays inside the unpublished GraphAr generation.
    pub fn project_edges(
        &self,
        cancel: &crate::CancellationToken,
        mut project: impl FnMut(usize, crate::CsrGraph) -> Result<RecordBatch>,
    ) -> Result<()> {
        let n = self.encoder.total_nodes;
        let step = self.encoder.chunk_nodes;
        if self.num_chunks_written != n.div_ceil(step) {
            return Err(mismatch());
        }
        let dir = self.output.path();
        let mut writer = None;
        let mut remaining = self.totals.edges;
        for index in 0..self.num_chunks_written.max(1) {
            cancel.check()?;
            let first = index * step;
            let rows = step.min(n - first);
            let tile = if rows == 0 {
                crate::CsrGraph::new_tile(0, vec![0], vec![], vec![])?
            } else {
                let chunk = crate::DiskGraphCatalog::graphar_block(dir, index, first, rows)?;
                if chunk.indices.iter().any(|&v| v as usize >= n) {
                    return Err(mismatch());
                }
                crate::CsrGraph::new_tile(rows, chunk.indptr, chunk.indices, chunk.weights)?
            };
            let count = tile.num_edges();
            remaining = remaining.checked_sub(count).ok_or_else(mismatch)?;
            let batch = project(first, tile)?;
            if batch.num_rows() != count || batch.num_columns() == 0 {
                return Err(mismatch());
            }
            if writer.is_none() {
                writer = Some(FileWriter::try_new(
                    File::create_new(dir.join(EDGES))?,
                    batch.schema_ref(),
                )?);
            }
            writer.as_mut().ok_or_else(mismatch)?.write(&batch)?;
        }
        cancel.check()?;
        if remaining != 0 {
            return Err(mismatch());
        }
        writer.ok_or_else(mismatch)?.finish()?;
        Ok(())
    }
}

pub(crate) fn decode(
    input: impl Read + Seek,
    rows: usize,
    mut quota: Option<&mut crate::Reservation>,
) -> Result<RecordBatch> {
    let reader = FileReader::try_new(input, None)?;
    let mut remaining = rows;
    let mut batches = Vec::new();
    for batch in reader {
        let batch = batch?;
        remaining = remaining
            .checked_sub(batch.num_rows())
            .ok_or_else(mismatch)?;
        // Arrow owns decoder scratch. Retain each completed batch while
        // subsequent batches are decoded, without multiplying file size.
        if let Some(held) = quota.as_deref_mut() {
            held.grow_measured(
                &[(crate::Resource::Host, batch.get_array_memory_size())],
                crate::Headroom::measure_host,
            )?;
        }
        batches.push(batch);
    }
    if remaining != 0 {
        return Err(mismatch());
    }
    let output = crate::concat_record_batches(&batches)?.ok_or_else(mismatch)?;
    // A single batch is borrowed, multiple batches allocate a new table.
    if batches.len() > 1
        && let Some(held) = quota
    {
        held.grow_measured(
            &[(crate::Resource::Host, output.get_array_memory_size())],
            crate::Headroom::measure_host,
        )?;
    }
    Ok(output)
}

pub(crate) fn read(
    path: &Path,
    expected_bytes: usize,
    rows: usize,
    quota: Option<&mut crate::Reservation>,
) -> Result<Option<RecordBatch>> {
    if size(path)? != expected_bytes {
        return Err(Error::InvalidArgument(
            "property file size disagrees with catalog".into(),
        ));
    }
    if expected_bytes == 0 {
        return Ok(None);
    }
    decode(File::open(path)?, rows, quota).map(Some)
}
