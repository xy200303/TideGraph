//! Repeated read-only passes. A reader owns its input strategy. Every
//! pass presents the same borrowed CSR segments to the consumer.
use super::{DiskGraphCatalog, EdgePage, EdgeScan};
use crate::{CancellationToken, CsrChunk, Result};

impl<'a> EdgePage<'a> {
    pub(super) fn from_chunk(chunk: &'a CsrChunk) -> Self {
        Self {
            start_node: chunk.start_node,
            indptr: &chunk.indptr,
            indices: &chunk.indices,
            weights: &chunk.weights,
            edge_types: chunk.edge_types.as_deref(),
            edge_seq_ids: chunk.edge_seq_ids.as_deref(),
            timestamps_ms: chunk.timestamps_ms.as_deref(),
            remaining_in_row: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct EdgeSweep<'a> {
    scan: EdgeScan<'a>,
    prefetch: bool,
    window_bytes: usize,
}

impl DiskGraphCatalog {
    /// Use two slots for small blocks when both fit. Reduce to one slot
    /// before splitting immutable input. Edits keep the merge-aware reader.
    pub fn fit_sweep(&self, available_bytes: usize) -> Result<EdgeSweep<'_>> {
        let mut scan = self.edge_scan();
        let mut window_bytes = scan.window_bytes()?;
        if window_bytes > available_bytes {
            let smaller = self.fit_selected_scan(available_bytes)?;
            let paged_bytes = smaller.window_bytes()?;
            // For tiny chunks a second indptr can cost more than a whole chunk.
            if paged_bytes < window_bytes {
                scan = smaller;
                window_bytes = paged_bytes;
            }
        }
        let prefetch = self.num_chunks > 1
            && scan.page_entries().is_none()
            && window_bytes <= available_bytes / 2;
        Ok(EdgeSweep {
            scan,
            prefetch,
            window_bytes: if prefetch {
                2 * window_bytes
            } else {
                window_bytes
            },
        })
    }
}

impl EdgeSweep<'_> {
    pub fn window_bytes(self) -> usize {
        self.window_bytes
    }
    pub fn page_entries(self) -> Option<usize> {
        self.scan.page_entries()
    }
    pub fn prefetch(self) -> bool {
        self.prefetch
    }

    pub fn for_each_page(
        self,
        cancel: &CancellationToken,
        mut consume: impl FnMut(EdgePage<'_>) -> Result<()>,
    ) -> Result<usize> {
        if !self.prefetch {
            return self.scan.for_each_page(cancel, consume);
        }
        cancel.check()?;
        self.scan.disk.stream_chunks_ping_pong(|chunk| {
            cancel.check()?;
            consume(EdgePage::from_chunk(&chunk))
        })?;
        cancel.check()?;
        Ok(self.scan.num_chunks())
    }
}
