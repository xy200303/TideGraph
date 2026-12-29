//! Import admission is based on simultaneous allocations, not just the final CSR.
//! Bounds are for TG's reservations. They are not a prediction of total process RSS.
use crate::{Error, Result, SourceStats};
use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct ByteRange {
    pub lower_bytes: usize,
    pub upper_bytes: Option<usize>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImportStage {
    Mount,
    Validate,
    Decode,
    Assemble,
    Bucket,
    Encode,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportCosts {
    pub resident_bytes: ByteRange,
    pub peak_host_bytes: ByteRange,
    pub peak_stage: ImportStage,
    pub lazy_host_bytes: Option<ByteRange>,
    pub lazy_stage: Option<ImportStage>,
    pub scratch_bytes: Option<ByteRange>,
}

fn narrow(bytes: u128) -> Result<usize> {
    usize::try_from(bytes).map_err(|_| Error::InvalidArgument("import byte count overflow".into()))
}

fn range(lower: u128, upper: u128, complete: bool) -> Result<ByteRange> {
    Ok(ByteRange {
        lower_bytes: narrow(lower)?,
        upper_bytes: if complete { Some(narrow(upper)?) } else { None },
    })
}

/// Peak of from_edges / from_temporal_edges, excluding the caller's input and labels.
/// The count buffer becomes the cursor array, then drops before splitting tuples.
/// CSR validation allocates degrees only after the tuples have been consumed.
pub(crate) fn edge_assembly_bytes(nodes: u128, entries: u128, temporal: bool) -> u128 {
    let indptr = 8 * (nodes + 1);
    let cursors = size_of::<usize>() as u128 * nodes;
    let tuples = entries
        * if temporal {
            size_of::<(u32, f32, i64)>()
        } else {
            size_of::<(u32, f32)>()
        } as u128;
    let columns = entries * if temporal { 16 } else { 8 };
    indptr + (tuples + cursors.max(columns)).max(columns + 4 * nodes)
}

impl SourceStats {
    /// Total retained capacity and one extra allocation for a Vec resize.
    /// A bucket is flushed at 64 KiB, so a small block count cannot use
    /// the entire global allowance. The writer enforces this same ceiling.
    pub(crate) fn bucket_staging_bytes(&self, chunk_nodes: usize) -> (usize, usize) {
        use crate::csv_stream::{BUCKET_FLUSH_THRESHOLD_BYTES, STAGING_CAPACITY_BYTES};
        let width = if self.temporal { 20 } else { 12 };
        let growth = 2 * (BUCKET_FLUSH_THRESHOLD_BYTES + width);
        let blocks = self.upper_nodes().div_ceil(chunk_nodes.max(1));
        let cap = STAGING_CAPACITY_BYTES
            .min(blocks.saturating_mul(growth))
            .min(self.entries.saturating_mul(2 * width));
        (cap, growth)
    }

    /// None means a borrowed direct-ID edge slice with no string dictionary.
    pub fn import_costs(&self, chunk_nodes: Option<usize>) -> Result<ImportCosts> {
        let complete = self.complete();
        let n = self.upper_nodes() as u128;
        let e = self.entries as u128;
        let low_n = self.nodes as u128;
        let edge_width = if self.temporal { 16u128 } else { 8 };
        let csr = |nodes: u128| 8 + 12 * nodes + edge_width * e;
        let names = if chunk_nodes.is_some() {
            size_of::<String>() as u128
        } else {
            0
        };
        let resident_lower = csr(low_n) + names * low_n + self.label_bytes as u128;
        let labels = self.upper_label_bytes() as u128;
        let resident = csr(n) + names * n + labels;
        let mut assemble = edge_assembly_bytes(n, e, self.temporal) + names * n + labels;
        let mut costs = ImportCosts {
            resident_bytes: range(resident_lower, resident, complete)?,
            peak_host_bytes: range(resident_lower, assemble, complete)?,
            peak_stage: ImportStage::Assemble,
            lazy_host_bytes: None,
            lazy_stage: None,
            scratch_bytes: None,
        };
        let Some(chunk_nodes) = chunk_nodes else {
            return Ok(costs);
        };
        let row = if self.temporal {
            size_of::<(u32, u32, f32, i64)>()
        } else {
            size_of::<(u32, u32, f32)>()
        };
        let rows = self.edge_rows as u128 * row as u128;
        // Hash table growth can retain the old table. Interned keys move into
        // the final node array. Field ends and named headers have separate storage.
        let map = 192 * n + labels;
        let parser = 128 * 1024 + 8 * self.max_record_bytes as u128 + 128 * self.max_fields as u128;
        let decode = parser + rows + map + names * n;
        assemble += rows;
        costs.peak_host_bytes = range(
            resident_lower.max(rows + low_n * names + self.label_bytes as u128),
            decode.max(assemble),
            complete,
        )?;
        if decode > assemble {
            costs.peak_stage = ImportStage::Decode;
        }

        self.graphar_costs(&mut costs, chunk_nodes, parser + map, true, 0)?;
        Ok(costs)
    }

    /// The source dictionary may remain live while writing labels, but it
    /// must be released before Parquet encoding starts.
    pub(crate) fn graphar_costs(
        &self,
        costs: &mut ImportCosts,
        chunk_nodes: usize,
        source_bytes: u128,
        named: bool,
        padding_bytes: u128,
    ) -> Result<()> {
        if !self.has_line_breaks {
            let n = self.upper_nodes() as u128;
            let low_n = self.nodes as u128;
            let e = self.entries as u128;
            let complete = self.complete();
            let labels = self.upper_label_bytes() as u128 + padding_bytes;
            let names = if named {
                size_of::<String>() as u128
            } else {
                0
            };
            let chunk = chunk_nodes.max(1) as u128;
            let blocks = n.div_ceil(chunk);
            let width = if self.temporal { 20 } else { 12 };
            let raw = width * e;
            let (cap, growth) = self.bucket_staging_bytes(chunk_nodes);
            let staging = (cap + growth) as u128;
            let bucket = source_bytes + 64 * 1024 + blocks * 64 + staging;
            let largest = self.max_bucket_entries as u128;
            // Peak includes raw bytes, reordered tuples, Arrow columns and
            // compression/page workspaces for the largest source block.
            let encode = 8 * 1024 * 1024 + 64 * n.min(chunk) + 192 * largest;
            costs.lazy_stage = Some(if bucket > encode {
                ImportStage::Bucket
            } else {
                ImportStage::Encode
            });
            costs.lazy_host_bytes = Some(range(
                self.label_bytes as u128 + low_n * names,
                bucket.max(encode),
                complete,
            )?);
            // Raw buckets coexist with names and encoded chunks until cleanup.
            costs.scratch_bytes = Some(range(
                raw + self.label_bytes as u128 + low_n * u128::from(named),
                raw + labels + 64 * n + 64 * e + blocks * 65536 + 131072,
                complete,
            )?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn assembly_tracks_the_largest_live_stage() {
        assert_eq!(edge_assembly_bytes(0, 0, false), 8);
        // Sparse input peaks while filling the row cursors.
        assert_eq!(
            edge_assembly_bytes(100, 1, false),
            808 + size_of::<usize>() as u128 * 100 + 8
        );
        // Dense rows peak while splitting sorted tuples into separate columns.
        assert_eq!(edge_assembly_bytes(3, 7, false), 32 + 2 * 7 * 8);
        assert_eq!(edge_assembly_bytes(3, 7, true), 32 + 2 * 7 * 16);
    }

    #[test]
    fn impossible_sizes_are_rejected_before_allocating() {
        let stats = SourceStats {
            entries: usize::MAX,
            ..Default::default()
        };
        assert!(stats.import_costs(None).is_err());
    }
}
