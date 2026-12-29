//! Project selected rows for algorithms consuming a compact indexed graph.
//! Only the scalar adjacency and explicitly requested vertex types survive.
//! The current input block, optional reuse and output share the mount budget.
use super::{ChunkIo, ChunkWindow, DiskGraphCatalog, materialize::reserved};
use crate::{CsrGraph, Error, Headroom, Resource, Result};

impl DiskGraphCatalog {
    /// Build a proper subset in ascending source ID order. A whole-graph
    /// request belongs to materialize_for and its independent safety limit.
    /// Binary search reuses the selected IDs without a graph-sized remap.
    pub fn project_induced_topology(
        &self,
        selected: &[u32],
        include_types: bool,
    ) -> Result<(CsrGraph, ChunkIo)> {
        let n = selected.len();
        if n == 0
            || n >= self.num_nodes
            || self.chunk_nodes == 0
            || !selected.is_sorted_by(|a, b| a < b)
            || selected[n - 1] as usize >= self.num_nodes
        {
            return Err(Error::InvalidArgument(
                "expected a nonempty, strictly increasing proper subset of vertices".into(),
            ));
        }
        let overflow = || Error::InvalidArgument("induced CSR storage overflow".into());
        let budget = self.resource_budget();
        let vertex_bytes = n
            .checked_mul(12 + 2 * usize::from(include_types))
            .and_then(|v| v.checked_add(8))
            .ok_or_else(overflow)?;
        let mut output =
            budget.reserve_measured(&[(Resource::Host, vertex_bytes)], Headroom::measure_host)?;
        let types = if include_types {
            // The current GraphAr reader may hold both encoded and decoded
            // u16 values. Release both before asking for the edge window.
            let temp_bytes = self.num_nodes.checked_mul(4).ok_or_else(overflow)?;
            let _scratch =
                budget.reserve_measured(&[(Resource::Host, temp_bytes)], Headroom::measure_host)?;
            let source = self.load_node_types()?.ok_or_else(|| {
                Error::InvalidArgument("missing graph node types for induced topology".into())
            })?;
            if source.len() != self.num_nodes {
                return Err(Error::InvalidArgument(
                    "unexpected node type column length".into(),
                ));
            }
            let mut types = reserved(n)?;
            types.extend(selected.iter().map(|&id| source[id as usize]));
            Some(types)
        } else {
            None
        };
        let window_bytes = self.single_window_bytes()?;
        let active_window =
            budget.reserve_measured(&[(Resource::Host, window_bytes)], Headroom::measure_host)?;
        let touched = selected
            .chunk_by(|a, b| *a as usize / self.chunk_nodes == *b as usize / self.chunk_nodes)
            .count();
        let available = budget
            .usage(Resource::Host)?
            .available_bytes(Headroom::local(None).default_host_bytes())
            .unwrap_or(0);
        let limit = self.scan_subset_cache_limit(touched, window_bytes, available, None, 2);
        let mut window = ChunkWindow::new(self, budget, limit);
        let mut indptr = reserved(n + 1)?;
        indptr.push(0i64);
        let mut entries = 0usize;
        let mut max_degree = 0usize;
        for &id in selected {
            let (neighbors, _) = window.row(id as usize)?;
            let degree = neighbors
                .iter()
                .filter(|v| selected.binary_search(v).is_ok())
                .count();
            max_degree = max_degree.max(degree);
            entries = entries.checked_add(degree).ok_or_else(overflow)?;
            indptr.push(i64::try_from(entries).map_err(|_| overflow())?);
        }
        // Reclaim optional decoded blocks before declining the output. Keep
        // the active row pinned in the window even if its cache entry is gone.
        output.grow_measured(
            &[(Resource::Host, entries.checked_mul(8).ok_or_else(overflow)?)],
            Headroom::measure_host,
        )?;
        let mut indices = reserved(entries)?;
        let mut weights = reserved(entries)?;
        for (row, &id) in selected.iter().enumerate() {
            let (neighbors, values) = window.row(id as usize)?;
            let end = indptr[row + 1] as usize;
            for (&v, &w) in neighbors.iter().zip(values) {
                if let Ok(local) = selected.binary_search(&v) {
                    if indices.len() >= end {
                        return Err(Error::InvalidArgument(
                            "induced row grew between scans".into(),
                        ));
                    }
                    indices.push(local as u32);
                    weights.push(w);
                }
            }
            if indices.len() != end {
                return Err(Error::InvalidArgument(
                    "induced row shrank between scans".into(),
                ));
            }
        }
        let io = window.stats();
        drop(window);
        drop(active_window);
        let validate_bytes = self.validation_workspace_bytes(entries, max_degree)?;
        let _validation =
            budget.reserve_measured(&[(Resource::Host, validate_bytes)], Headroom::measure_host)?;
        let graph = CsrGraph::new_with_direction(n, indptr, indices, weights, self.directed)?
            .with_node_types(types)?
            .retain_import_quota(output)?;
        Ok((graph, io))
    }
}
