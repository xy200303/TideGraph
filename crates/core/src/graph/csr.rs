//! The import probe validates borrowed arrays without allocating a degree
//! vector. Construction runs the same checks while emitting one degree per row.
use super::{CsrGraph, Error, OnceLock, Result};
use crate::EdgeCounts;

fn validate_columns(
    num_nodes: usize,
    indptr: &[i64],
    indices: &[u32],
    weights: &[f32],
) -> Result<()> {
    if num_nodes > u32::MAX as usize
        || num_nodes.checked_add(1) != Some(indptr.len())
        || indptr.first() != Some(&0)
    {
        return Err(Error::InvalidArgument(format!(
            "expected {num_nodes} u32-addressable rows and a zero-based indptr of length N+1, got {} entries",
            indptr.len()
        )));
    }
    if indices.len() != weights.len() {
        return Err(Error::InvalidArgument(format!(
            "indices length {} != weights length {}",
            indices.len(),
            weights.len()
        )));
    }
    if let Some((idx, &bad_w)) = weights.iter().enumerate().find(|(_, w)| !w.is_finite()) {
        return Err(Error::InvalidArgument(format!(
            "non-finite edge weight {} at CSR edge index {}",
            bad_w, idx
        )));
    }
    let expected_edges = *indptr.last().unwrap_or(&0);
    if usize::try_from(expected_edges).ok() != Some(indices.len()) {
        return Err(Error::InvalidArgument(format!(
            "last indptr {} != edge count {}",
            expected_edges,
            indices.len()
        )));
    }

    Ok(())
}

fn inspect_rows(
    indptr: &[i64],
    indices: &[u32],
    enforce_square_col_bound: bool,
    mut degree: impl FnMut(u32),
) -> Result<(u32, bool, usize)> {
    let num_nodes = indptr.len() - 1;
    let expected_edges = indices.len() as i64;
    let mut max_degree = 0_u32;
    let mut rows_sorted = true;
    let mut self_loops = 0_usize;

    for i in 0..num_nodes {
        let s = indptr[i];
        let e = indptr[i + 1];
        if s < 0 || e < s || e > expected_edges || e - s > i64::from(u32::MAX) {
            return Err(Error::InvalidArgument(format!(
                "invalid indptr span at node {}: [{}..{}]",
                i, s, e
            )));
        }
        let deg = (e - s) as u32;
        if deg > max_degree {
            max_degree = deg;
        }
        degree(deg);

        let row = &indices[(s as usize)..(e as usize)];
        let mut prev: Option<u32> = None;
        for &v in row {
            self_loops += usize::from(v as usize == i);
            if enforce_square_col_bound && (v as usize) >= num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "neighbor ID {} at node {} exceeds num_nodes {}",
                    v, i, num_nodes
                )));
            }
            if let Some(p) = prev
                && v < p
            {
                rows_sorted = false;
            }
            prev = Some(v);
        }
    }

    Ok((max_degree, rows_sorted, self_loops))
}

impl CsrGraph {
    /// Allocate contiguous int64 sources followed by destinations in CSR entry order.
    /// The returned buffer owns its 16 bytes per entry independently of this graph.
    pub fn edge_index_i64(&self) -> Result<crate::ResultBuffer<i64>> {
        let entries = self.num_edges();
        let elements = entries
            .checked_mul(2)
            .ok_or_else(|| Error::InvalidArgument("COO length overflow".into()))?;
        validate_columns(self.num_nodes, &self.indptr, &self.indices, &self.weights)?;
        if self
            .timestamps_ms
            .as_ref()
            .is_some_and(|ts| ts.len() != entries)
        {
            return Err(Error::InvalidArgument(
                "COO timestamp length mismatch".into(),
            ));
        }
        let quota = self.resource_budget().reserve_output::<i64>(elements)?;
        crate::ExecutionWork::export_coo();
        let mut coo = Vec::new();
        coo.try_reserve_exact(elements)
            .map_err(|err| Error::Runtime(err.to_string()))?;
        for (node, pair) in self.indptr.windows(2).enumerate() {
            let end = pair[1] as usize;
            if end < coo.len() || end > entries {
                return Err(Error::InvalidArgument("invalid CSR row boundary".into()));
            }
            coo.resize(end, node as i64);
        }
        for &neighbor in &self.indices {
            if neighbor as usize >= self.num_nodes {
                return Err(Error::InvalidArgument(
                    "COO requires graph-local endpoints".into(),
                ));
            }
            coo.push(i64::from(neighbor));
        }
        quota.into_buffer(coo)
    }

    /// Validate a directed CSR without copying the caller's arrays or allocating degrees.
    pub fn inspect_directed_csr(
        num_nodes: usize,
        indptr: &[i64],
        indices: &[u32],
        weights: &[f32],
    ) -> Result<EdgeCounts> {
        validate_columns(num_nodes, indptr, indices, weights)?;
        let (_, _, loops) = inspect_rows(indptr, indices, true, |_| {})?;
        EdgeCounts::from_expanded(true, indices.len(), loops)
    }

    /// Validate CSR invariants and construct a directed [`CsrGraph`].
    pub fn new(
        num_nodes: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Self> {
        Self::new_with_direction(num_nodes, indptr, indices, weights, true)
    }

    /// Validate CSR invariants and construct a [`CsrGraph`] with explicit `directed` flag.
    pub fn new_with_direction(
        num_nodes: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        weights: Vec<f32>,
        directed: bool,
    ) -> Result<Self> {
        let graph = Self::build_validated(num_nodes, indptr, indices, weights, directed, true)?;
        graph.validate_undirected()?;
        Ok(graph)
    }

    /// Construct a row-partitioned CSR tile (`num_anchor_nodes` rows whose `indices` reference
    /// global destination IDs `>= num_anchor_nodes` prior to `concat_tiles` or across Flight ring partitions).
    pub fn new_tile(
        num_anchor_nodes: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Self> {
        Self::build_validated(num_anchor_nodes, indptr, indices, weights, true, false)
    }

    // Callers constructing undirected CSR must also establish mirror
    // equality after attaching the full scalar payload.
    pub(crate) fn build_validated(
        num_nodes: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        weights: Vec<f32>,
        directed: bool,
        enforce_square_col_bound: bool,
    ) -> Result<Self> {
        validate_columns(num_nodes, &indptr, &indices, &weights)?;
        let mut degrees = Vec::new();
        degrees
            .try_reserve_exact(num_nodes)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        let (max_degree, rows_sorted, self_loops) =
            inspect_rows(&indptr, &indices, enforce_square_col_bound, |d| {
                degrees.push(d)
            })?;
        Ok(Self {
            counts: crate::EdgeCounts::from_expanded(directed, indices.len(), self_loops)?,
            num_nodes,
            indptr,
            indices,
            weights,
            degrees,
            max_degree,
            directed,
            rows_sorted,
            node_names: None,
            node_types: None,
            edge_types: None,
            edge_seq_ids: None,
            timestamps_ms: None,
            node_properties: None,
            edge_properties: None,
            csc_cache: OnceLock::new(),
            name_to_id_cache: OnceLock::new(),
            import_quota: None,
        })
    }
}
