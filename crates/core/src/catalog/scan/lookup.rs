//! Point queries borrow one row fragment at a time. Only the API returning
//! all neighbors needs a full row allocation.
use super::{Columns, DiskGraphCatalog, invalid};
use crate::{CancellationToken, Error, Headroom, Resource::Host, Result};

impl DiskGraphCatalog {
    fn row_parts(
        &self,
        node: usize,
        mut visit: impl FnMut(Columns<'_>, usize) -> Result<()>,
    ) -> Result<()> {
        if node >= self.num_nodes || self.chunk_nodes == 0 {
            return Err(Error::InvalidArgument("node outside graph".into()));
        }
        let index = node / self.chunk_nodes;
        let mut scan = self.edge_scan();
        // Ordinary small lookups keep the direct chunk path. In particular,
        // don't inspect every IPC chunk span to answer one point query.
        let _window = if scan.page_entries().is_some() {
            let budget = self.resource_budget();
            let room = budget.plannable_host_bytes(Headroom::local(None).default_host_bytes())?;
            scan = scan.fit_window(room.unwrap_or(0))?;
            Some(budget.reserve_measured(&[(Host, scan.window_bytes()?)], Headroom::measure_host)?)
        } else {
            None
        };
        scan.visit_chunks(index..index + 1, &CancellationToken::default(), |page| {
            let Some(row) = node.checked_sub(page.start_node) else {
                return Ok(());
            };
            if row >= page.indptr.len() - 1 {
                return Ok(());
            }
            let range = page.indptr[row] as usize..page.indptr[row + 1] as usize;
            if range.is_empty() {
                return Ok(());
            }
            let remaining = if row + 2 == page.indptr.len() {
                page.remaining_in_row
            } else {
                0
            };
            let data = Columns {
                indices: page.indices,
                weights: page.weights,
                edge_types: page.edge_types,
                edge_seq_ids: page.edge_seq_ids,
                timestamps_ms: page.timestamps_ms,
            };
            visit(data.slice(range), remaining)
        })?;
        Ok(())
    }

    /// The first occurrence in CSR order wins, including across page boundaries.
    pub fn edge_on_demand(&self, src: usize, dst: usize) -> Result<Option<(f32, Option<i64>)>> {
        if dst >= self.num_nodes {
            return Err(Error::InvalidArgument("edge endpoint outside graph".into()));
        }
        let mut edge = None;
        self.row_parts(src, |part, _| {
            if edge.is_none()
                && let Some(i) = part.indices.iter().position(|&v| v as usize == dst)
            {
                edge = Some((part.weights[i], part.timestamps_ms.map(|ts| ts[i])));
            }
            Ok(())
        })?;
        Ok(edge)
    }

    pub fn weighted_degree_on_demand(&self, node: usize) -> Result<f32> {
        let mut sum = 0.;
        self.row_parts(node, |part, _| {
            for w in part.weights {
                sum += w;
            }
            Ok(())
        })?;
        Ok(sum)
    }

    /// Allocate one exact output row. The caller takes ownership of both Vecs.
    pub fn neighbors_on_demand(&self, node: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut quota = None;
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        self.row_parts(node, |part, remaining| {
            if quota.is_none() {
                let len = part
                    .indices
                    .len()
                    .checked_add(remaining)
                    .ok_or_else(invalid)?;
                let bytes = len.checked_mul(8).ok_or_else(invalid)?;
                quota = Some(
                    self.resource_budget()
                        .reserve_measured(&[(Host, bytes)], Headroom::measure_host)?,
                );
                indices
                    .try_reserve_exact(len)
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                weights
                    .try_reserve_exact(len)
                    .map_err(|e| Error::Runtime(e.to_string()))?;
            }
            indices.extend_from_slice(part.indices);
            weights.extend_from_slice(part.weights);
            Ok(())
        })?;
        Ok((indices, weights))
    }
}
