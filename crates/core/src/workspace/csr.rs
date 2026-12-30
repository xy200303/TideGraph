//! Build a unit-weight CSR output while the generating state is still alive.
use super::Workspace;
use crate::{CsrGraph, Error, Result};
use std::collections::TryReserveError;

fn allocation(err: TryReserveError) -> Error {
    Error::Runtime(format!("CSR output allocation failed: {err}"))
}

fn column<T>(len: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(len).map_err(allocation)?;
    Ok(result)
}

impl Workspace {
    /// Preserve vertex IDs, names, types and direction. Edges belong to the new topology.
    pub fn unit_csr_from_rows(&self, source: &CsrGraph, rows: &[Vec<u32>]) -> Result<CsrGraph> {
        self.check_cancelled()?;
        let n = source.num_nodes;
        if rows.len() != n {
            return Err(Error::InvalidArgument(
                "CSR output row count mismatch".into(),
            ));
        }
        let entries: u128 = rows.iter().map(|row| row.len() as u128).sum();
        let mut total = (n as u128 + 1) * size_of::<i64>() as u128
            + n as u128 * size_of::<u32>() as u128
            + entries * (size_of::<u32>() + size_of::<f32>()) as u128;
        if let Some(names) = &source.node_names {
            total += size_of_val(names.as_slice()) as u128;
            total += names.iter().map(|name| name.len() as u128).sum::<u128>();
        }
        if let Some(types) = &source.node_types {
            total += size_of_val(types.as_slice()) as u128;
        }
        let bytes = usize::try_from(total)
            .map_err(|_| Error::InvalidArgument("CSR output size overflow".into()))?;
        let lease = self.lease_bytes(bytes)?;
        let mut indptr = column(n + 1)?;
        let mut indices = column(entries as usize)?;
        indptr.push(0);
        for (i, row) in rows.iter().enumerate() {
            if i % 4096 == 0 {
                self.check_cancelled()?;
            }
            indices.extend_from_slice(row);
            indptr.push(indices.len() as i64);
        }
        let mut weights = column(indices.len())?;
        weights.resize(indices.len(), 1.0);
        let mut graph = CsrGraph::new_with_direction(n, indptr, indices, weights, source.directed)?;
        if let Some(names) = &source.node_names {
            let mut copied = column(names.len())?;
            for (i, name) in names.iter().enumerate() {
                if i % 4096 == 0 {
                    self.check_cancelled()?;
                }
                let mut copy = String::new();
                copy.try_reserve_exact(name.len()).map_err(allocation)?;
                copy.push_str(name);
                copied.push(copy);
            }
            graph.node_names = Some(copied);
        }
        if let Some(types) = &source.node_types {
            let mut copied = column(types.len())?;
            copied.extend_from_slice(types);
            graph.node_types = Some(copied);
        }
        self.check_cancelled()?;
        graph.retain_import_quota(lease.quota)
    }
}
