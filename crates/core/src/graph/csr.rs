//! The import probe validates borrowed arrays without allocating a degree
//! vector. Construction runs the same checks while emitting one degree per row.
use crate::EdgeCounts;
use crate::error::{Error, Result};
use ahash::AHashMap;
use arrow_array::RecordBatch;
use std::sync::{Arc, OnceLock};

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

/// Compressed Sparse Row (CSR) unipartite graph (`indptr`, `indices`, `weights`, `degrees`).
#[derive(Debug)]
pub struct CsrGraph {
    pub(super) counts: crate::EdgeCounts,
    /// Total number of vertices in the graph.
    pub num_nodes: usize,
    /// Row offset pointers (`i64`, length `num_nodes + 1`).
    pub indptr: Vec<i64>,
    /// Destination vertex IDs (`u32`, length `num_edges`).
    pub indices: Vec<u32>,
    /// Edge weights (`f32`, length `num_edges`).
    pub weights: Vec<f32>,
    /// Out-degree of each vertex (`u32`, length `num_nodes`).
    pub degrees: Vec<u32>,
    /// Maximum out-degree across all vertices.
    pub max_degree: u32,
    /// Whether edges are directed (`false` means undirected symmetric edges are stored in CSR).
    pub directed: bool,
    /// True when every row's `indices[s..e]` is sorted ascending, enabling $O(\log d_u)$ binary search.
    pub rows_sorted: bool,
    /// Optional external string identifiers mapped to vertex IDs `0..num_nodes`.
    pub node_names: Option<Vec<String>>,
    /// Optional compact 16-bit vertex type codes (`length == num_nodes`).
    pub node_types: Option<Vec<u16>>,
    /// Optional compact 16-bit edge type codes (`length == num_edges()`).
    pub edge_types: Option<Vec<u16>>,
    /// Optional upstream provenance edge sequence IDs (`length == num_edges()`, e.g. PG `kg_edges.seq_id`).
    pub edge_seq_ids: Option<Vec<i64>>,
    /// Optional per-edge epoch timestamps in milliseconds (`length == num_edges()`).
    pub timestamps_ms: Option<Vec<i64>>,
    /// Optional multi-column Apache Arrow vertex property table (`num_rows() == num_nodes`).
    pub node_properties: Option<RecordBatch>,
    /// Optional multi-column Apache Arrow edge property table (`num_rows() == num_edges()`).
    pub edge_properties: Option<RecordBatch>,
    /// Lazy cached incoming CSC index for $O(1)$ `in_degree` and incoming neighbor queries.
    pub(super) csc_cache: OnceLock<Arc<super::csc::CscCache>>,
    /// Lazy cached reverse vertex name index (`external_key -> u32`) for $O(1)$ key lookups.
    pub(super) name_to_id_cache: OnceLock<AHashMap<String, u32>>,
    // Owned by the allocation, including when a Graph releases an exported Arc.
    pub(super) import_quota: Option<crate::budget::Resident>,
}

impl Clone for CsrGraph {
    fn clone(&self) -> Self {
        Self {
            counts: self.counts,
            num_nodes: self.num_nodes,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            weights: self.weights.clone(),
            degrees: self.degrees.clone(),
            max_degree: self.max_degree,
            directed: self.directed,
            rows_sorted: self.rows_sorted,
            node_names: self.node_names.clone(),
            node_types: self.node_types.clone(),
            edge_types: self.edge_types.clone(),
            edge_seq_ids: self.edge_seq_ids.clone(),
            timestamps_ms: self.timestamps_ms.clone(),
            node_properties: self.node_properties.clone(),
            edge_properties: self.edge_properties.clone(),
            csc_cache: OnceLock::new(),
            name_to_id_cache: OnceLock::new(),
            import_quota: None,
        }
    }
}

impl CsrGraph {
    /// Execution shares the budget retained by the graph's imported arrays.
    pub fn resource_budget(&self) -> &Arc<crate::ResourceBudget> {
        match &self.import_quota {
            Some(owner) => owner.budget(),
            None => crate::process_budget(),
        }
    }

    pub fn retain_import_quota(mut self, quota: crate::Reservation) -> Result<Self> {
        // The derived layout holds a separate lease on its original worker.
        self.csc_cache = OnceLock::new();
        self.import_quota = Some(quota.into_resident(self.estimated_heap_bytes())?);
        Ok(self)
    }

    /// Estimate total heap memory occupied by this CSR graph in bytes (topology arrays,
    /// optional vertex names, typed/temporal attribute columns, and cached CSC/lookup indexes).
    pub fn estimated_heap_bytes(&self) -> usize {
        let mut total = self.indptr.capacity() * std::mem::size_of::<i64>()
            + self.indices.capacity() * std::mem::size_of::<u32>()
            + self.weights.capacity() * std::mem::size_of::<f32>()
            + self.degrees.capacity() * std::mem::size_of::<u32>();
        if let Some(ref ns) = self.node_names {
            total += ns.capacity() * std::mem::size_of::<String>();
            for s in ns {
                total += s.capacity();
            }
        }
        if let Some(ref nt) = self.node_types {
            total += nt.capacity() * std::mem::size_of::<u16>();
        }
        if let Some(ref et) = self.edge_types {
            total += et.capacity() * std::mem::size_of::<u16>();
        }
        if let Some(ref sq) = self.edge_seq_ids {
            total += sq.capacity() * std::mem::size_of::<i64>();
        }
        if let Some(ref ts) = self.timestamps_ms {
            total += ts.capacity() * std::mem::size_of::<i64>();
        }
        if let Some(ref np) = self.node_properties {
            total += np.get_array_memory_size();
        }
        if let Some(ref ep) = self.edge_properties {
            total += ep.get_array_memory_size();
        }
        if let Some(csc) = self.cached_incoming_csc() {
            total += csc.storage_bytes();
        }
        if let Some(map) = self.name_to_id_cache.get() {
            total += map.capacity() * (std::mem::size_of::<String>() + std::mem::size_of::<u32>());
        }
        total
    }

    /// Attach optional external string node labels (`length == num_nodes`).
    pub fn with_node_names(mut self, names: Option<Vec<String>>) -> Result<Self> {
        if let Some(ref list) = names
            && list.len() != self.num_nodes
        {
            return Err(Error::InvalidArgument(format!(
                "node_names length {} != num_nodes {}",
                list.len(),
                self.num_nodes
            )));
        }
        self.node_names = names;
        self.name_to_id_cache = OnceLock::new();
        Ok(self)
    }

    /// Resolve an external string/UUID vertex key to its dense `u32` ID in $O(1)$ (building the
    /// reverse hash map lazily at most once per [`CsrGraph`]).
    pub fn lookup_node_id(&self, key: &str) -> Option<u32> {
        let names = self.node_names.as_ref()?;
        let map = self.name_to_id_cache.get_or_init(|| {
            let mut m = AHashMap::with_capacity(names.len());
            for (idx, name) in names.iter().enumerate() {
                m.entry(name.clone()).or_insert(idx as u32);
            }
            m
        });
        map.get(key).copied()
    }

    /// Attach optional compact 16-bit vertex type codes (`length == num_nodes`).
    pub fn with_node_types(mut self, node_types: Option<Vec<u16>>) -> Result<Self> {
        if let Some(ref nt) = node_types
            && nt.len() != self.num_nodes
        {
            return Err(Error::InvalidArgument(format!(
                "node_types length {} != num_nodes {}",
                nt.len(),
                self.num_nodes
            )));
        }
        self.node_types = node_types;
        Ok(self)
    }

    /// Attach optional compact 16-bit edge type codes (`length == num_edges()`).
    pub fn with_edge_types(mut self, edge_types: Option<Vec<u16>>) -> Result<Self> {
        if let Some(ref et) = edge_types
            && et.len() != self.indices.len()
        {
            return Err(Error::InvalidArgument(format!(
                "edge_types length {} != num_edges {}",
                et.len(),
                self.indices.len()
            )));
        }
        self.edge_types = edge_types;
        Ok(self)
    }

    /// Attach optional upstream provenance edge sequence IDs (`length == num_edges()`).
    pub fn with_edge_seq_ids(mut self, edge_seq_ids: Option<Vec<i64>>) -> Result<Self> {
        if let Some(ref seqs) = edge_seq_ids
            && seqs.len() != self.indices.len()
        {
            return Err(Error::InvalidArgument(format!(
                "edge_seq_ids length {} != num_edges {}",
                seqs.len(),
                self.indices.len()
            )));
        }
        self.edge_seq_ids = edge_seq_ids;
        Ok(self)
    }

    /// Return the compact 16-bit type of `node_id` (`0` when untyped or out of range).
    #[inline]
    pub fn node_type(&self, node_id: usize) -> u16 {
        self.node_types
            .as_ref()
            .and_then(|v| v.get(node_id).copied())
            .unwrap_or(0)
    }

    /// Return the compact 16-bit type at raw CSR `edge_pos` (`0` when untyped or out of range).
    #[inline]
    pub fn edge_type_at(&self, edge_pos: usize) -> u16 {
        self.edge_types
            .as_ref()
            .and_then(|v| v.get(edge_pos).copied())
            .unwrap_or(0)
    }

    /// Return the upstream provenance `seq_id` at raw CSR `edge_pos` (`0` when absent).
    #[inline]
    pub fn edge_seq_id_at(&self, edge_pos: usize) -> i64 {
        self.edge_seq_ids
            .as_ref()
            .and_then(|v| v.get(edge_pos).copied())
            .unwrap_or(0)
    }

    /// Attach optional per-edge millisecond timestamps (`length == num_edges()`).
    pub fn with_timestamps_ms(mut self, timestamps_ms: Option<Vec<i64>>) -> Result<Self> {
        if let Some(ref ts) = timestamps_ms
            && ts.len() != self.indices.len()
        {
            return Err(Error::InvalidArgument(format!(
                "timestamps_ms length {} != num_edges {}",
                ts.len(),
                self.indices.len()
            )));
        }
        self.timestamps_ms = timestamps_ms;
        Ok(self)
    }

    /// Attach optional multi-column Apache Arrow vertex property table (`num_rows() == num_nodes`).
    pub fn with_node_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        if let Some(ref b) = batch
            && b.num_rows() != self.num_nodes
        {
            return Err(Error::InvalidArgument(format!(
                "node_properties num_rows {} != num_nodes {}",
                b.num_rows(),
                self.num_nodes
            )));
        }
        self.node_properties = batch;
        Ok(self)
    }

    /// Attach optional multi-column Apache Arrow edge property table (`num_rows() == num_edges()`).
    pub fn with_edge_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        if let Some(ref b) = batch
            && b.num_rows() != self.indices.len()
        {
            return Err(Error::InvalidArgument(format!(
                "edge_properties num_rows {} != num_edges {}",
                b.num_rows(),
                self.indices.len()
            )));
        }
        self.edge_properties = batch;
        Ok(self)
    }

    /// Concatenate disjoint row-ordered CSR tile outputs into a unified [`CsrGraph`].
    pub fn concat_tiles(tiles: &[CsrGraph]) -> Result<Self> {
        let total_nodes: usize = tiles.iter().map(|t| t.num_nodes).sum();
        let total_edges: usize = tiles.iter().map(|t| t.num_edges()).sum();

        let mut indptr = Vec::with_capacity(total_nodes + 1);
        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        indptr.push(0_i64);

        let mut running_offset = 0_i64;
        for tile in tiles {
            for i in 0..tile.num_nodes {
                let deg = tile.indptr[i + 1] - tile.indptr[i];
                running_offset += deg;
                indptr.push(running_offset);
            }
            indices.extend_from_slice(&tile.indices);
            weights.extend_from_slice(&tile.weights);
        }

        Self::new(total_nodes, indptr, indices, weights)
    }
}
