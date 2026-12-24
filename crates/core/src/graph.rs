//! Core CSR unipartite graph, rarity-ordered bipartite feature sets, dense vector sets,
//! routine topology queries, and zero-copy Arrow buffer views.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use ahash::AHashMap;
use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt32Array};
use arrow_buffer::{Buffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::dynamic::{PropertyPredicate, apply_predicate_to_array, take_record_batch_rows};
use crate::error::{Error, Result};

/// Zero-copy Arrow buffer view over a CSR graph (`indptr`, `indices`, `weights`).
pub struct ArrowCsrView<'a> {
    /// Row pointer array (`i64`, length `num_nodes + 1`).
    pub indptr: Int64Array,
    /// Neighbor / feature column indices (`u32`, length `num_edges`).
    pub indices: UInt32Array,
    /// Edge similarity or IDF weights (`f32`, length `num_edges`).
    pub weights: Float32Array,
    _marker: std::marker::PhantomData<&'a ()>,
}

/// Lazy incoming CSC index computed at most once on demand for directed incoming queries and Pull kernels.
#[derive(Debug, Clone)]
pub struct IncomingCscIndex {
    /// Column offset pointers (`usize`, length `num_nodes + 1`).
    pub indptr: Vec<usize>,
    /// Incoming source vertex IDs (`u32`, length `num_edges`).
    pub srcs: Vec<u32>,
    /// Original CSR edge index for each CSC entry (`usize`, length `num_edges`).
    pub edge_ids: Vec<usize>,
    /// In-degree per vertex (`u32`, length `num_nodes`).
    pub in_degrees: Vec<u32>,
}

/// Rarity-ordered bipartite node-feature dataset (`num_nodes` left vertices $\times$ `num_entities` features).
///
/// Feature IDs are ordered by ascending global document frequency (`0` = rarest feature,
/// `num_entities - 1` = super-hub feature), enabling lossless prefix pruning.
#[derive(Debug, Clone)]
pub struct BipartiteFeatureSet {
    /// Total number of left-side nodes.
    pub num_nodes: usize,
    /// Total number of unique right-side features.
    pub num_entities: usize,
    /// CSR row offset pointers (`i64`, length `num_nodes + 1`).
    pub indptr: Vec<i64>,
    /// Rarity-sorted feature IDs per node (`u32`, strictly increasing within each row).
    pub indices: Vec<u32>,
    /// Per-feature weight (`f32`, length `num_entities`; IDF weight or `1.0` if unweighted).
    pub idf_weights: Vec<f32>,
    /// Precomputed sum of feature weights for each node (`f32`, length `num_nodes`).
    pub node_weight_sums: Vec<f32>,
    /// Number of features attached to each node (`u32`, length `num_nodes`).
    pub degrees: Vec<u32>,
    /// Optional external string identifiers for left-side nodes.
    pub node_names: Option<Vec<String>>,
    /// Optional external string identifiers for right-side features (indexed by rarity ID).
    pub entity_names: Option<Vec<String>>,
}

/// Compatibility alias for [`BipartiteFeatureSet`].
pub type BipartiteEntitySets = BipartiteFeatureSet;

impl BipartiteFeatureSet {
    /// Validate CSR invariants and construct a [`BipartiteFeatureSet`].
    pub fn new(
        num_nodes: usize,
        num_entities: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        idf_weights: Vec<f32>,
        node_names: Option<Vec<String>>,
        entity_names: Option<Vec<String>>,
    ) -> Result<Self> {
        if indptr.len() != num_nodes + 1 {
            return Err(Error::InvalidArgument(format!(
                "indptr length {} must equal num_nodes + 1 ({})",
                indptr.len(),
                num_nodes + 1
            )));
        }
        if idf_weights.len() != num_entities {
            return Err(Error::InvalidArgument(format!(
                "idf_weights length {} must equal num_entities ({})",
                idf_weights.len(),
                num_entities
            )));
        }
        let last_offset = *indptr.last().unwrap_or(&0);
        if last_offset < 0 || (last_offset as usize) != indices.len() {
            return Err(Error::InvalidArgument(format!(
                "final indptr offset {} does not match indices length {}",
                last_offset,
                indices.len()
            )));
        }

        let mut degrees = Vec::with_capacity(num_nodes);
        let mut node_weight_sums = Vec::with_capacity(num_nodes);

        for node_idx in 0..num_nodes {
            let start = indptr[node_idx];
            let end = indptr[node_idx + 1];
            if start < 0 || end < start {
                return Err(Error::InvalidArgument(format!(
                    "non-monotonic indptr at node {}: [{}..{}]",
                    node_idx, start, end
                )));
            }
            let row = &indices[(start as usize)..(end as usize)];
            degrees.push(row.len() as u32);
            let mut sum_w = 0.0_f32;
            let mut prev: Option<u32> = None;
            for &eid in row {
                let eid_usize = eid as usize;
                if eid_usize >= num_entities {
                    return Err(Error::InvalidArgument(format!(
                        "feature ID {} exceeds num_entities {}",
                        eid, num_entities
                    )));
                }
                if let Some(p) = prev {
                    if eid <= p {
                        return Err(Error::InvalidArgument(format!(
                            "feature row at node {} is not strictly sorted ascending ({} <= {})",
                            node_idx, eid, p
                        )));
                    }
                }
                prev = Some(eid);
                sum_w += idf_weights[eid_usize];
            }
            node_weight_sums.push(sum_w);
        }

        Ok(Self {
            num_nodes,
            num_entities,
            indptr,
            indices,
            idf_weights,
            node_weight_sums,
            degrees,
            node_names,
            entity_names,
        })
    }

    /// Borrow the sorted feature slice for `node_id` in $O(1)$ without copying.
    #[inline]
    pub fn as_node_entities(&self, node_id: usize) -> Result<&[u32]> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} out of range {}",
                node_id, self.num_nodes
            )));
        }
        let start = self.indptr[node_id] as usize;
        let end = self.indptr[node_id + 1] as usize;
        Ok(&self.indices[start..end])
    }

    /// Extract a contiguous tile shard `[start_nodes .. start_nodes + count_nodes)`
    /// for out-of-core double buffering or distributed ring transmission.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<EntityTileShard> {
        if start_nodes > self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "start_nodes {} exceeds num_nodes {}",
                start_nodes, self.num_nodes
            )));
        }
        let end_nodes = start_nodes.saturating_add(count_nodes).min(self.num_nodes);
        let actual_nodes = end_nodes - start_nodes;
        let base_edge_offset = self.indptr[start_nodes];
        let end_edge_offset = self.indptr[end_nodes];

        let mut tile_indptr = Vec::with_capacity(actual_nodes + 1);
        for &ptr in &self.indptr[start_nodes..=end_nodes] {
            tile_indptr.push(ptr - base_edge_offset);
        }
        let tile_indices =
            self.indices[(base_edge_offset as usize)..(end_edge_offset as usize)].to_vec();
        let tile_weight_sums = self.node_weight_sums[start_nodes..end_nodes].to_vec();
        let tile_degrees = self.degrees[start_nodes..end_nodes].to_vec();

        Ok(EntityTileShard {
            start_node_id: start_nodes as u32,
            num_nodes: actual_nodes,
            num_entities: self.num_entities,
            indptr: tile_indptr,
            indices: tile_indices,
            node_weight_sums: tile_weight_sums,
            degrees: tile_degrees,
        })
    }
}

/// Self-contained tile shard of sparse feature sets streamed across NVMe double buffers or Arrow Flight rings.
#[derive(Debug, Clone)]
pub struct EntityTileShard {
    /// Global node ID of local row 0 in this tile.
    pub start_node_id: u32,
    /// Number of nodes contained in this tile.
    pub num_nodes: usize,
    /// Global feature vocabulary size.
    pub num_entities: usize,
    /// Local 0-based CSR row offsets (`i64`, length `num_nodes + 1`).
    pub indptr: Vec<i64>,
    /// Rarity-sorted feature IDs (`u32`).
    pub indices: Vec<u32>,
    /// Precomputed node total feature weights (`f32`, length `num_nodes`).
    pub node_weight_sums: Vec<f32>,
    /// Feature set cardinalities (`u32`, length `num_nodes`).
    pub degrees: Vec<u32>,
}

impl EntityTileShard {
    /// Approximate memory footprint of this shard in bytes.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.indptr.len() * std::mem::size_of::<i64>()
            + self.indices.len() * std::mem::size_of::<u32>()
            + self.node_weight_sums.len() * std::mem::size_of::<f32>()
            + self.degrees.len() * std::mem::size_of::<u32>()
            + 32
    }

    /// Borrow sorted feature slice for local row `local_row` (`0..self.num_nodes`).
    #[inline]
    pub fn row_entities(&self, local_row: usize) -> &[u32] {
        let start = self.indptr[local_row] as usize;
        let end = self.indptr[local_row + 1] as usize;
        &self.indices[start..end]
    }

    /// Consume this shard into two Arrow [`RecordBatch`]es for zero-copy Arrow IPC `mmap` or Flight streaming.
    pub fn into_arrow_batches(self) -> Result<[RecordBatch; 2]> {
        let mut meta = std::collections::HashMap::new();
        meta.insert("start_node_id".to_string(), self.start_node_id.to_string());
        meta.insert("num_nodes".to_string(), self.num_nodes.to_string());
        meta.insert("num_entities".to_string(), self.num_entities.to_string());

        let mut padded_sums = self.node_weight_sums;
        padded_sums.push(0.0);
        let mut padded_degrees = self.degrees;
        padded_degrees.push(0);

        let node_schema = Arc::new(
            Schema::new(vec![
                Field::new("indptr", DataType::Int64, false),
                Field::new("node_weight_sums", DataType::Float32, false),
                Field::new("degrees", DataType::UInt32, false),
            ])
            .with_metadata(meta),
        );

        let node_batch = RecordBatch::try_new(
            node_schema,
            vec![
                Arc::new(Int64Array::from(self.indptr)),
                Arc::new(Float32Array::from(padded_sums)),
                Arc::new(UInt32Array::from(padded_degrees)),
            ],
        )?;

        let idx_schema = Arc::new(Schema::new(vec![Field::new(
            "indices",
            DataType::UInt32,
            false,
        )]));
        let idx_batch =
            RecordBatch::try_new(idx_schema, vec![Arc::new(UInt32Array::from(self.indices))])?;

        Ok([node_batch, idx_batch])
    }

    /// Reconstruct an [`EntityTileShard`] from its two Arrow [`RecordBatch`]es.
    pub fn from_arrow_batches(node_batch: &RecordBatch, idx_batch: &RecordBatch) -> Result<Self> {
        let meta = node_batch.schema_ref().metadata();
        let start_node_id = meta
            .get("start_node_id")
            .and_then(|v| v.parse::<u32>().ok())
            .ok_or_else(|| Error::InvalidArgument("missing start_node_id metadata".into()))?;
        let num_nodes = meta
            .get("num_nodes")
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| Error::InvalidArgument("missing num_nodes metadata".into()))?;
        let num_entities = meta
            .get("num_entities")
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| Error::InvalidArgument("missing num_entities metadata".into()))?;

        let indptr_col = node_batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| Error::InvalidArgument("expected Int64 indptr column".into()))?;
        let sums_col = node_batch
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| {
                Error::InvalidArgument("expected Float32 node_weight_sums column".into())
            })?;
        let deg_col = node_batch
            .column(2)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| Error::InvalidArgument("expected UInt32 degrees column".into()))?;
        let idx_col = idx_batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| Error::InvalidArgument("expected UInt32 indices column".into()))?;

        if indptr_col.len() != num_nodes + 1 {
            return Err(Error::InvalidArgument(
                "corrupted tile indptr length".into(),
            ));
        }

        Ok(Self {
            start_node_id,
            num_nodes,
            num_entities,
            indptr: indptr_col.values().to_vec(),
            indices: idx_col.values().to_vec(),
            node_weight_sums: sums_col.values()[..num_nodes].to_vec(),
            degrees: deg_col.values()[..num_nodes].to_vec(),
        })
    }
}

/// L2-pre-normalized dense embedding matrix (`num_nodes x dim`) for `build_cosine_knn`.
#[derive(Debug, Clone)]
pub struct DenseVectorSet {
    /// Number of vectors (nodes).
    pub num_nodes: usize,
    /// Embedding dimensionality (`dim >= 1`).
    pub dim: usize,
    /// Row-major L2-normalized `f32` vector buffer (`length == num_nodes * dim`).
    pub normalized_data: Vec<f32>,
    /// True when a row's original L2 norm was zero (cannot match any neighbor).
    pub is_zero_vec: Vec<bool>,
    /// Optional external string identifiers for nodes.
    pub node_names: Option<Vec<String>>,
}

/// Contiguous row shard of L2-normalized dense embeddings for tiled / out-of-core / ring Cosine KNN.
#[derive(Debug, Clone)]
pub struct VectorTileShard {
    /// Global node ID of local row 0.
    pub start_node_id: u32,
    /// Number of vectors in this shard.
    pub num_nodes: usize,
    /// Embedding dimensionality.
    pub dim: usize,
    /// Row-major L2-normalized vectors (`num_nodes * dim`).
    pub normalized_data: Vec<f32>,
    /// Zero-vector flags (`num_nodes`).
    pub is_zero_vec: Vec<bool>,
}

impl DenseVectorSet {
    /// Construct and L2-normalize a row-major `num_nodes x dim` embedding buffer in parallel.
    pub fn from_flat_f32(
        data: &[f32],
        dim: usize,
        node_names: Option<Vec<String>>,
    ) -> Result<Self> {
        if dim == 0 {
            return Err(Error::InvalidArgument("vector dim must be >= 1".into()));
        }
        if data.len() % dim != 0 {
            return Err(Error::InvalidArgument(format!(
                "flat vector buffer length {} is not divisible by dim {}",
                data.len(),
                dim
            )));
        }
        let num_nodes = data.len() / dim;
        if let Some(ref names) = node_names {
            if names.len() != num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "node_names length {} != num_nodes {}",
                    names.len(),
                    num_nodes
                )));
            }
        }

        let mut normalized = data.to_vec();
        let mut is_zero = vec![false; num_nodes];

        if num_nodes > 0 {
            normalized
                .par_chunks_mut(dim)
                .zip(is_zero.par_iter_mut())
                .for_each(|(row, zero_flag)| {
                    let mut norm_sq = 0.0_f64;
                    for &x in row.iter() {
                        let xf = x as f64;
                        norm_sq += xf * xf;
                    }
                    if norm_sq <= 1e-24 || !norm_sq.is_finite() {
                        *zero_flag = true;
                        row.fill(0.0);
                    } else {
                        let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
                        for x in row.iter_mut() {
                            *x *= inv_norm;
                        }
                    }
                });
        }

        Ok(Self {
            num_nodes,
            dim,
            normalized_data: normalized,
            is_zero_vec: is_zero,
            node_names,
        })
    }

    /// Extract a contiguous row tile `[start_nodes .. start_nodes + count_nodes)`.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<VectorTileShard> {
        if start_nodes > self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "start_nodes {} exceeds num_nodes {}",
                start_nodes, self.num_nodes
            )));
        }
        let end_nodes = start_nodes.saturating_add(count_nodes).min(self.num_nodes);
        let actual = end_nodes - start_nodes;
        let data_slice =
            self.normalized_data[(start_nodes * self.dim)..(end_nodes * self.dim)].to_vec();
        let zero_slice = self.is_zero_vec[start_nodes..end_nodes].to_vec();
        Ok(VectorTileShard {
            start_node_id: start_nodes as u32,
            num_nodes: actual,
            dim: self.dim,
            normalized_data: data_slice,
            is_zero_vec: zero_slice,
        })
    }
}

/// Test whether a compact 16-bit vertex or edge type passes a 64-bit register bitmask.
///
/// A mask of `0` or `u64::MAX` admits all types (`0..=u16::MAX`). For any other non-zero mask,
/// type `ty` is admitted iff `ty < 64 && ((mask >> ty) & 1) != 0`.
#[inline]
pub const fn type_mask_allows(ty: u16, mask: u64) -> bool {
    if mask == 0 || mask == u64::MAX {
        true
    } else if ty < 64 {
        ((mask >> ty) & 1) != 0
    } else {
        false
    }
}

/// Compressed Sparse Row (CSR) unipartite graph (`indptr`, `indices`, `weights`, `degrees`).
#[derive(Debug)]
pub struct CsrGraph {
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
    csc_cache: OnceLock<IncomingCscIndex>,
}

/// Compatibility alias for [`CsrGraph`].
pub type CsrSimGraph = CsrGraph;

impl Clone for CsrGraph {
    fn clone(&self) -> Self {
        Self {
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
        }
    }
}

impl CsrGraph {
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
        Self::build_validated(num_nodes, indptr, indices, weights, directed, true)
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

    fn build_validated(
        num_nodes: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        weights: Vec<f32>,
        directed: bool,
        enforce_square_col_bound: bool,
    ) -> Result<Self> {
        if indptr.len() != num_nodes + 1 {
            return Err(Error::InvalidArgument(format!(
                "indptr length {} != num_nodes + 1 ({})",
                indptr.len(),
                num_nodes + 1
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
        if expected_edges < 0 || (expected_edges as usize) != indices.len() {
            return Err(Error::InvalidArgument(format!(
                "last indptr {} != edge count {}",
                expected_edges,
                indices.len()
            )));
        }

        let mut degrees = Vec::with_capacity(num_nodes);
        let mut max_degree = 0_u32;
        let mut rows_sorted = true;

        for i in 0..num_nodes {
            let s = indptr[i];
            let e = indptr[i + 1];
            if s < 0 || e < s {
                return Err(Error::InvalidArgument(format!(
                    "invalid indptr span at node {}: [{}..{}]",
                    i, s, e
                )));
            }
            let deg = (e - s) as u32;
            if deg > max_degree {
                max_degree = deg;
            }
            degrees.push(deg);

            let row = &indices[(s as usize)..(e as usize)];
            let mut prev: Option<u32> = None;
            for &v in row {
                if enforce_square_col_bound && (v as usize) >= num_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "neighbor ID {} at node {} exceeds num_nodes {}",
                        v, i, num_nodes
                    )));
                }
                if let Some(p) = prev {
                    if v < p {
                        rows_sorted = false;
                    }
                }
                prev = Some(v);
            }
        }

        Ok(Self {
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
        })
    }

    /// Attach optional external string node labels (`length == num_nodes`).
    pub fn with_node_names(mut self, names: Option<Vec<String>>) -> Result<Self> {
        if let Some(ref list) = names {
            if list.len() != self.num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "node_names length {} != num_nodes {}",
                    list.len(),
                    self.num_nodes
                )));
            }
        }
        self.node_names = names;
        Ok(self)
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

    /// Build a typed [`CsrGraph`] from `(src, dst, weight, edge_type, edge_seq_id)` tuples
    /// and optional `node_types` via two-pass counting sort + per-row destination sorting.
    pub fn from_typed_edges(
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32, u16, i64)],
        node_types: Option<Vec<u16>>,
        directed: bool,
    ) -> Result<Self> {
        let mut max_id: Option<u32> = None;
        for &(u, v, w, _, _) in edges {
            if !w.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite edge weight {} on ({}, {})",
                    w, u, v
                )));
            }
            let m = u.max(v);
            max_id = Some(max_id.map_or(m, |cur| cur.max(m)));
        }
        let inferred_from_edges = max_id.map_or(0_usize, |m| (m as usize) + 1);
        let inferred_nodes = node_types
            .as_ref()
            .map_or(inferred_from_edges, |nt| inferred_from_edges.max(nt.len()));
        let num_nodes = match num_nodes_hint {
            Some(hint) => {
                if hint < inferred_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "num_nodes_hint {} is smaller than inferred vertex count {}",
                        hint, inferred_nodes
                    )));
                }
                hint
            }
            None => inferred_nodes,
        };

        let padded_node_types = node_types.map(|mut nt| {
            if nt.len() < num_nodes {
                nt.resize(num_nodes, 0);
            }
            nt
        });

        if num_nodes == 0 {
            return Self::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed)?
                .with_node_types(padded_node_types)?
                .with_edge_types(Some(Vec::new()))?
                .with_edge_seq_ids(Some(Vec::new()));
        }

        let mut row_counts = vec![0_usize; num_nodes];
        let mut any_nonzero_seq = false;
        for &(u, v, _, _, seq) in edges {
            row_counts[u as usize] += 1;
            if !directed && u != v {
                row_counts[v as usize] += 1;
            }
            if seq != 0 {
                any_nonzero_seq = true;
            }
        }

        let mut indptr = Vec::with_capacity(num_nodes + 1);
        indptr.push(0_i64);
        let mut total_edges = 0_usize;
        for &c in &row_counts {
            total_edges += c;
            indptr.push(total_edges as i64);
        }

        let mut write_pos: Vec<usize> = indptr[..num_nodes]
            .iter()
            .map(|&off| off as usize)
            .collect();
        let mut quads = vec![(0_u32, 0.0_f32, 0_u16, 0_i64); total_edges];
        for &(u, v, w, et, seq) in edges {
            let pu = write_pos[u as usize];
            quads[pu] = (v, w, et, seq);
            write_pos[u as usize] = pu + 1;
            if !directed && u != v {
                let pv = write_pos[v as usize];
                quads[pv] = (u, w, et, seq);
                write_pos[v as usize] = pv + 1;
            }
        }

        for u in 0..num_nodes {
            let s = indptr[u] as usize;
            let e = indptr[u + 1] as usize;
            if e - s > 1 {
                quads[s..e].sort_unstable_by_key(|a| (a.0, a.2, a.3));
            }
        }

        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        let mut edge_types = Vec::with_capacity(total_edges);
        let mut edge_seq_ids = if any_nonzero_seq {
            Some(Vec::with_capacity(total_edges))
        } else {
            None
        };
        for (dst, w, et, seq) in quads {
            indices.push(dst);
            weights.push(w);
            edge_types.push(et);
            if let Some(ref mut sv) = edge_seq_ids {
                sv.push(seq);
            }
        }

        Self::new_with_direction(num_nodes, indptr, indices, weights, directed)?
            .with_node_types(padded_node_types)?
            .with_edge_types(Some(edge_types))?
            .with_edge_seq_ids(edge_seq_ids)
    }

    /// Attach optional per-edge millisecond timestamps (`length == num_edges()`).
    pub fn with_timestamps_ms(mut self, timestamps_ms: Option<Vec<i64>>) -> Result<Self> {
        if let Some(ref ts) = timestamps_ms {
            if ts.len() != self.indices.len() {
                return Err(Error::InvalidArgument(format!(
                    "timestamps_ms length {} != num_edges {}",
                    ts.len(),
                    self.indices.len()
                )));
            }
        }
        self.timestamps_ms = timestamps_ms;
        Ok(self)
    }

    /// Attach optional multi-column Apache Arrow vertex property table (`num_rows() == num_nodes`).
    pub fn with_node_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        if let Some(ref b) = batch {
            if b.num_rows() != self.num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "node_properties num_rows {} != num_nodes {}",
                    b.num_rows(),
                    self.num_nodes
                )));
            }
        }
        self.node_properties = batch;
        Ok(self)
    }

    /// Attach optional multi-column Apache Arrow edge property table (`num_rows() == num_edges()`).
    pub fn with_edge_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        if let Some(ref b) = batch {
            if b.num_rows() != self.indices.len() {
                return Err(Error::InvalidArgument(format!(
                    "edge_properties num_rows {} != num_edges {}",
                    b.num_rows(),
                    self.indices.len()
                )));
            }
        }
        self.edge_properties = batch;
        Ok(self)
    }

    /// Build a temporal [`CsrGraph`] from `(src, dst, weight, timestamp_ms)` tuples via two-pass
    /// counting sort + per-row destination sorting while keeping `timestamps_ms` aligned.
    pub fn from_temporal_edges(
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32, i64)],
        directed: bool,
    ) -> Result<Self> {
        let mut max_id: Option<u32> = None;
        for &(u, v, _, _) in edges {
            let m = u.max(v);
            max_id = Some(max_id.map_or(m, |cur| cur.max(m)));
        }
        let inferred_nodes = max_id.map_or(0_usize, |m| (m as usize) + 1);
        let num_nodes = match num_nodes_hint {
            Some(hint) => {
                if hint < inferred_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "num_nodes_hint {} is smaller than max vertex ID + 1 ({})",
                        hint, inferred_nodes
                    )));
                }
                hint
            }
            None => inferred_nodes,
        };

        if num_nodes == 0 {
            return Self::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed)?
                .with_timestamps_ms(Some(Vec::new()));
        }

        let mut row_counts = vec![0_usize; num_nodes];
        for &(u, v, _, _) in edges {
            row_counts[u as usize] += 1;
            if !directed && u != v {
                row_counts[v as usize] += 1;
            }
        }

        let mut indptr = Vec::with_capacity(num_nodes + 1);
        indptr.push(0_i64);
        let mut total_edges = 0_usize;
        for &c in &row_counts {
            total_edges += c;
            indptr.push(total_edges as i64);
        }

        let mut write_pos: Vec<usize> = indptr[..num_nodes]
            .iter()
            .map(|&off| off as usize)
            .collect();
        let mut triples = vec![(0_u32, 0.0_f32, 0_i64); total_edges];

        for &(u, v, w, ts) in edges {
            let pu = write_pos[u as usize];
            triples[pu] = (v, w, ts);
            write_pos[u as usize] = pu + 1;
            if !directed && u != v {
                let pv = write_pos[v as usize];
                triples[pv] = (u, w, ts);
                write_pos[v as usize] = pv + 1;
            }
        }

        for u in 0..num_nodes {
            let s = indptr[u] as usize;
            let e = indptr[u + 1] as usize;
            if e - s > 1 {
                triples[s..e].sort_unstable_by_key(|a| (a.0, a.2));
            }
        }

        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        let mut timestamps = Vec::with_capacity(total_edges);
        for (dst, w, ts) in triples {
            indices.push(dst);
            weights.push(w);
            timestamps.push(ts);
        }

        Self::new_with_direction(num_nodes, indptr, indices, weights, directed)?
            .with_timestamps_ms(Some(timestamps))
    }

    /// Build a [`CsrGraph`] from an in-memory `(src, dst, weight)` edge slice via two-pass counting sort
    /// followed by per-row destination sorting for $O(\log d_u)$ binary-search edge lookups.
    pub fn from_edges(
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32)],
        directed: bool,
    ) -> Result<Self> {
        let mut max_id: Option<u32> = None;
        for &(u, v, _) in edges {
            let m = u.max(v);
            max_id = Some(max_id.map_or(m, |cur| cur.max(m)));
        }
        let inferred_nodes = max_id.map_or(0_usize, |m| (m as usize) + 1);
        let num_nodes = match num_nodes_hint {
            Some(hint) => {
                if hint < inferred_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "num_nodes_hint {} is smaller than max vertex ID + 1 ({})",
                        hint, inferred_nodes
                    )));
                }
                hint
            }
            None => inferred_nodes,
        };

        if num_nodes == 0 {
            return Self::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed);
        }

        let mut row_counts = vec![0_usize; num_nodes];
        for &(u, v, _) in edges {
            row_counts[u as usize] += 1;
            if !directed && u != v {
                row_counts[v as usize] += 1;
            }
        }

        let mut indptr = Vec::with_capacity(num_nodes + 1);
        indptr.push(0_i64);
        let mut total_edges = 0_usize;
        for &c in &row_counts {
            total_edges += c;
            indptr.push(total_edges as i64);
        }

        let mut write_pos: Vec<usize> = indptr[..num_nodes]
            .iter()
            .map(|&off| off as usize)
            .collect();
        let mut pairs = vec![(0_u32, 0.0_f32); total_edges];

        for &(u, v, w) in edges {
            let pos_u = write_pos[u as usize];
            pairs[pos_u] = (v, w);
            write_pos[u as usize] = pos_u + 1;

            if !directed && u != v {
                let pos_v = write_pos[v as usize];
                pairs[pos_v] = (u, w);
                write_pos[v as usize] = pos_v + 1;
            }
        }

        // Sort each row's neighbors ascending by destination ID (enabling O(log d) binary search).
        for u in 0..num_nodes {
            let s = indptr[u] as usize;
            let e = indptr[u + 1] as usize;
            if e - s > 1 {
                pairs[s..e].sort_unstable_by_key(|a| a.0);
            }
        }

        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        for (dst, w) in pairs {
            indices.push(dst);
            weights.push(w);
        }

        Self::new_with_direction(num_nodes, indptr, indices, weights, directed)
    }

    // ========================================================================
    // ROUTINE TOPOLOGY PROPERTIES & QUERIES
    // ========================================================================

    /// Total number of stored CSR directed edge entries.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.indices.len()
    }

    /// Logical edge count (halves non-self symmetric pairs when `directed == false`).
    pub fn logical_num_edges(&self) -> usize {
        if self.directed {
            self.indices.len()
        } else {
            let mut self_loops = 0_usize;
            for u in 0..self.num_nodes {
                let s = self.indptr[u] as usize;
                let e = self.indptr[u + 1] as usize;
                let target = u as u32;
                if self.rows_sorted {
                    if self.indices[s..e].binary_search(&target).is_ok() {
                        self_loops += 1;
                    }
                } else if self.indices[s..e].contains(&target) {
                    self_loops += 1;
                }
            }
            self_loops + self.indices.len().saturating_sub(self_loops) / 2
        }
    }

    /// True when the graph has zero vertices or zero edges.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_nodes == 0 || self.indices.len() == 0
    }

    /// Graph density in `[0.0, 1.0]` ($\frac{|E|}{N(N-1)}$ for directed, $\frac{2|E_{\text{undir}}|}{N(N-1)}$ for undirected).
    #[inline]
    pub fn density(&self) -> f64 {
        if self.num_nodes <= 1 {
            return 0.0;
        }
        let denom = (self.num_nodes as f64) * ((self.num_nodes - 1) as f64);
        (self.indices.len() as f64 / denom).min(1.0)
    }

    /// Mean out-degree across all vertices.
    #[inline]
    pub fn average_degree(&self) -> f64 {
        if self.num_nodes == 0 {
            0.0
        } else {
            (self.indices.len() as f64) / (self.num_nodes as f64)
        }
    }

    /// Out-degree of `node_id` in $O(1)$.
    #[inline]
    pub fn out_degree(&self, node_id: usize) -> Result<u32> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
        }
        Ok(self.degrees[node_id])
    }

    /// Lazily build and cache incoming CSC index in $O(N + |E|)$ on first incoming query.
    pub fn incoming_csc(&self) -> &IncomingCscIndex {
        self.csc_cache.get_or_init(|| {
            let n = self.num_nodes;
            let mut in_counts = vec![0_usize; n];
            for &v in &self.indices {
                in_counts[v as usize] += 1;
            }
            let mut indptr = Vec::with_capacity(n + 1);
            indptr.push(0_usize);
            let mut acc = 0_usize;
            let mut in_degrees = Vec::with_capacity(n);
            for &c in &in_counts {
                acc += c;
                indptr.push(acc);
                in_degrees.push(c as u32);
            }
            let mut cursor = indptr[..n].to_vec();
            let mut srcs = vec![0_u32; acc];
            let mut edge_ids = vec![0_usize; acc];
            for u in 0..n {
                let s = self.indptr[u] as usize;
                let e = self.indptr[u + 1] as usize;
                for (offset, &raw_v) in self.indices[s..e].iter().enumerate() {
                    let v = raw_v as usize;
                    let slot = cursor[v];
                    srcs[slot] = u as u32;
                    edge_ids[slot] = s + offset;
                    cursor[v] = slot + 1;
                }
            }
            IncomingCscIndex {
                indptr,
                srcs,
                edge_ids,
                in_degrees,
            }
        })
    }

    /// In-degree of `node_id` ($O(1)$ after initial CSC cache build).
    #[inline]
    pub fn in_degree(&self, node_id: usize) -> Result<u32> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
        }
        if !self.directed {
            return Ok(self.degrees[node_id]);
        }
        Ok(self.incoming_csc().in_degrees[node_id])
    }

    /// Sum of outgoing edge weights for `node_id` (weighted strength).
    #[inline]
    pub fn weighted_degree(&self, node_id: usize) -> Result<f32> {
        let (_, w) = self.neighbors(node_id)?;
        Ok(w.iter().copied().sum())
    }

    /// Out-degree frequency histogram where `hist[d]` is the count of nodes with out-degree `d`.
    pub fn degree_histogram(&self) -> Vec<u64> {
        if self.num_nodes == 0 {
            return Vec::new();
        }
        let mut hist = vec![0_u64; (self.max_degree as usize) + 1];
        for &d in &self.degrees {
            hist[d as usize] += 1;
        }
        hist
    }

    /// Return neighbor IDs and weights for `node_id` in $O(1)$ without allocation.
    #[inline]
    pub fn neighbors(&self, node_id: usize) -> Result<(&[u32], &[f32])> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
        }
        let s = self.indptr[node_id] as usize;
        let e = self.indptr[node_id + 1] as usize;
        Ok((&self.indices[s..e], &self.weights[s..e]))
    }

    /// Query edge weight `(src, dst)` in $O(\log d_{\text{src}})$ via binary search when row-sorted.
    #[inline]
    pub fn edge_weight(&self, src: usize, dst: usize) -> Result<Option<f32>> {
        if src >= self.num_nodes || dst >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "vertex ({}, {}) out of bounds for num_nodes {}",
                src, dst, self.num_nodes
            )));
        }
        let s = self.indptr[src] as usize;
        let e = self.indptr[src + 1] as usize;
        let row_idx = &self.indices[s..e];
        let row_w = &self.weights[s..e];
        let target = dst as u32;

        if self.rows_sorted {
            if let Ok(pos) = row_idx.binary_search(&target) {
                return Ok(Some(row_w[pos]));
            }
            Ok(None)
        } else {
            for (pos, &nbr) in row_idx.iter().enumerate() {
                if nbr == target {
                    return Ok(Some(row_w[pos]));
                }
            }
            Ok(None)
        }
    }

    /// Query edge timestamp `(src, dst)` in milliseconds in $O(\log d_{\text{src}})$.
    #[inline]
    pub fn edge_timestamp_ms(&self, src: usize, dst: usize) -> Result<Option<i64>> {
        if src >= self.num_nodes || dst >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "vertex ({}, {}) out of bounds for num_nodes {}",
                src, dst, self.num_nodes
            )));
        }
        let Some(ref ts_vec) = self.timestamps_ms else {
            return Ok(None);
        };
        let s = self.indptr[src] as usize;
        let e = self.indptr[src + 1] as usize;
        let row_idx = &self.indices[s..e];
        let row_ts = &ts_vec[s..e];
        let target = dst as u32;
        if self.rows_sorted {
            if let Ok(pos) = row_idx.binary_search(&target) {
                return Ok(Some(row_ts[pos]));
            }
            Ok(None)
        } else {
            for (pos, &nbr) in row_idx.iter().enumerate() {
                if nbr == target {
                    return Ok(Some(row_ts[pos]));
                }
            }
            Ok(None)
        }
    }

    /// Return outgoing edge timestamps slice for `node_id` when timestamps are attached.
    #[inline]
    pub fn neighbor_timestamps_ms(&self, node_id: usize) -> Result<Option<&[i64]>> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
        }
        let Some(ref ts_vec) = self.timestamps_ms else {
            return Ok(None);
        };
        let s = self.indptr[node_id] as usize;
        let e = self.indptr[node_id + 1] as usize;
        Ok(Some(&ts_vec[s..e]))
    }

    /// Test whether edge `(src, dst)` exists in $O(\log d_{\text{src}})$.
    #[inline]
    pub fn has_edge(&self, src: usize, dst: usize) -> Result<bool> {
        Ok(self.edge_weight(src, dst)?.is_some())
    }

    /// Extract the induced subgraph over `keep_nodes` (deduplicated & sorted for deterministic vertex remapping).
    pub fn induced_subgraph(&self, keep_nodes: &[u32]) -> Result<Self> {
        let mut unique_nodes: Vec<u32> = keep_nodes.to_vec();
        for &u in &unique_nodes {
            if (u as usize) >= self.num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "node {} exceeds num_nodes {}",
                    u, self.num_nodes
                )));
            }
        }
        unique_nodes.sort_unstable();
        unique_nodes.dedup();

        let sub_n = unique_nodes.len();
        if sub_n == 0 {
            return Self::new_with_direction(0, vec![0], Vec::new(), Vec::new(), self.directed);
        }

        let mut old_to_new: AHashMap<u32, u32> = AHashMap::with_capacity(sub_n);
        for (new_id, &old_id) in unique_nodes.iter().enumerate() {
            old_to_new.insert(old_id, new_id as u32);
        }

        let mut indptr = Vec::with_capacity(sub_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut kept_edge_positions = Vec::new();

        for &old_u in &unique_nodes {
            let s = self.indptr[old_u as usize] as usize;
            let e = self.indptr[old_u as usize + 1] as usize;
            let start_out = indices.len();
            for pos in s..e {
                let old_v = self.indices[pos];
                if let Some(&new_v) = old_to_new.get(&old_v) {
                    indices.push(new_v);
                    weights.push(self.weights[pos]);
                    kept_edge_positions.push(pos);
                }
            }
            if !self.rows_sorted && indices.len() - start_out > 1 {
                // Ensure extracted subgraph rows are strictly sorted ascending.
                let mut triples: Vec<(u32, f32, usize)> = (start_out..indices.len())
                    .map(|idx| (indices[idx], weights[idx], kept_edge_positions[idx]))
                    .collect();
                triples.sort_unstable_by_key(|&(v, _, _)| v);
                for (k, (v, w, orig_pos)) in triples.into_iter().enumerate() {
                    indices[start_out + k] = v;
                    weights[start_out + k] = w;
                    kept_edge_positions[start_out + k] = orig_pos;
                }
            }
            indptr.push(indices.len() as i64);
        }

        let sub_names = self.node_names.as_ref().map(|names| {
            unique_nodes
                .iter()
                .map(|&old_id| names[old_id as usize].clone())
                .collect()
        });
        let sub_node_types = self.node_types.as_ref().map(|nt| {
            unique_nodes
                .iter()
                .map(|&old_id| nt[old_id as usize])
                .collect::<Vec<u16>>()
        });
        let sub_edge_types = self.edge_types.as_ref().map(|et| {
            kept_edge_positions
                .iter()
                .map(|&pos| et[pos])
                .collect::<Vec<u16>>()
        });
        let sub_edge_seqs = self.edge_seq_ids.as_ref().map(|seqs| {
            kept_edge_positions
                .iter()
                .map(|&pos| seqs[pos])
                .collect::<Vec<i64>>()
        });
        let sub_ts = self.timestamps_ms.as_ref().map(|ts| {
            kept_edge_positions
                .iter()
                .map(|&pos| ts[pos])
                .collect::<Vec<i64>>()
        });
        let sub_node_props = match self.node_properties {
            Some(ref np) => {
                let node_rows: Vec<usize> = unique_nodes.iter().map(|&id| id as usize).collect();
                Some(take_record_batch_rows(np, &node_rows)?)
            }
            None => None,
        };
        let sub_edge_props = match self.edge_properties {
            Some(ref ep) => Some(take_record_batch_rows(ep, &kept_edge_positions)?),
            None => None,
        };

        Self::new_with_direction(sub_n, indptr, indices, weights, self.directed)?
            .with_node_names(sub_names)?
            .with_node_types(sub_node_types)?
            .with_edge_types(sub_edge_types)?
            .with_edge_seq_ids(sub_edge_seqs)?
            .with_timestamps_ms(sub_ts)?
            .with_node_properties(sub_node_props)?
            .with_edge_properties(sub_edge_props)
    }

    /// Extract the $k$-hop outgoing neighborhood induced subgraph around `seeds`.
    pub fn subgraph(&self, seeds: &[u32], hops: usize) -> Result<Self> {
        let mut visited = AHashMap::<u32, usize>::new();
        let mut queue = VecDeque::<(u32, usize)>::new();

        for &s in seeds {
            if (s as usize) >= self.num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "seed {} exceeds num_nodes {}",
                    s, self.num_nodes
                )));
            }
            if !visited.contains_key(&s) {
                visited.insert(s, 0);
                queue.push_back((s, 0));
            }
        }

        while let Some((u, depth)) = queue.pop_front() {
            if depth >= hops {
                continue;
            }
            let s = self.indptr[u as usize] as usize;
            let e = self.indptr[u as usize + 1] as usize;
            for &v in &self.indices[s..e] {
                if !visited.contains_key(&v) {
                    visited.insert(v, depth + 1);
                    queue.push_back((v, depth + 1));
                }
            }
        }

        let keep: Vec<u32> = visited.into_keys().collect();
        self.induced_subgraph(&keep)
    }

    /// Retain only edges selected by `keep_edge` (`length == num_edges()`), preserving
    /// `node_names`, `node_properties`, and slicing `timestamps_ms` and `edge_properties`.
    pub fn filter_edges_by_mask(&self, keep_edge: &[bool]) -> Result<Self> {
        if keep_edge.len() != self.indices.len() {
            return Err(Error::InvalidArgument(format!(
                "edge mask length {} != num_edges {}",
                keep_edge.len(),
                self.indices.len()
            )));
        }
        let mut indptr = Vec::with_capacity(self.num_nodes + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut kept_positions = Vec::new();
        let track_pos = self.timestamps_ms.is_some()
            || self.edge_properties.is_some()
            || self.edge_types.is_some()
            || self.edge_seq_ids.is_some();

        for u in 0..self.num_nodes {
            let s = self.indptr[u] as usize;
            let e = self.indptr[u + 1] as usize;
            for pos in s..e {
                if keep_edge[pos] {
                    indices.push(self.indices[pos]);
                    weights.push(self.weights[pos]);
                    if track_pos {
                        kept_positions.push(pos);
                    }
                }
            }
            indptr.push(indices.len() as i64);
        }

        let sub_edge_types = self.edge_types.as_ref().map(|et| {
            kept_positions
                .iter()
                .map(|&pos| et[pos])
                .collect::<Vec<u16>>()
        });
        let sub_edge_seqs = self.edge_seq_ids.as_ref().map(|seqs| {
            kept_positions
                .iter()
                .map(|&pos| seqs[pos])
                .collect::<Vec<i64>>()
        });
        let sub_ts = self.timestamps_ms.as_ref().map(|ts| {
            kept_positions
                .iter()
                .map(|&pos| ts[pos])
                .collect::<Vec<i64>>()
        });
        let sub_edge_props = match self.edge_properties {
            Some(ref ep) => Some(take_record_batch_rows(ep, &kept_positions)?),
            None => None,
        };

        Self::new_with_direction(self.num_nodes, indptr, indices, weights, self.directed)?
            .with_node_names(self.node_names.clone())?
            .with_node_types(self.node_types.clone())?
            .with_edge_types(sub_edge_types)?
            .with_edge_seq_ids(sub_edge_seqs)?
            .with_timestamps_ms(sub_ts)?
            .with_node_properties(self.node_properties.clone())?
            .with_edge_properties(sub_edge_props)
    }

    /// Retain only edges with `weight >= min_weight`.
    pub fn filter_edges(&self, min_weight: f32) -> Result<Self> {
        let mask: Vec<bool> = self.weights.iter().map(|&w| w >= min_weight).collect();
        self.filter_edges_by_mask(&mask)
    }

    /// Retain only edges whose millisecond timestamp falls in `[min_ts_ms, max_ts_ms]`.
    ///
    /// Prevents temporal leakage when constructing historical snapshots for risk control or
    /// time-aware recommendation models.
    pub fn filter_time_window(&self, min_ts_ms: i64, max_ts_ms: i64) -> Result<Self> {
        if min_ts_ms > max_ts_ms {
            return Err(Error::InvalidArgument(format!(
                "min_ts_ms ({}) > max_ts_ms ({})",
                min_ts_ms, max_ts_ms
            )));
        }
        if let Some(ref ts) = self.timestamps_ms {
            let mask: Vec<bool> = ts
                .iter()
                .map(|&t| t >= min_ts_ms && t <= max_ts_ms)
                .collect();
            return self.filter_edges_by_mask(&mask);
        }
        if let Some(ref ep) = self.edge_properties {
            for candidate in ["timestamp_ms", "timestamp", "ts_ms", "ts"] {
                if ep.schema().index_of(candidate).is_ok() {
                    return self.filter_edges_by_properties(&[PropertyPredicate::range_i64(
                        candidate, min_ts_ms, max_ts_ms,
                    )]);
                }
            }
        }
        Err(Error::InvalidArgument(
            "graph has no edge timestamps attached (provide timestamps_ms or a timestamp_col)"
                .into(),
        ))
    }

    /// Filter edges conjunctively (`AND`) across built-in fields (`"weight"`, `"timestamp_ms"`, `"dst"`)
    /// and multi-column Arrow `edge_properties`.
    pub fn filter_edges_by_properties(&self, predicates: &[PropertyPredicate]) -> Result<Self> {
        if predicates.is_empty() {
            return Ok(self.clone());
        }
        let mut mask = vec![true; self.indices.len()];
        for pred in predicates {
            let col_name = pred.column_name();
            if let Some(ref ep) = self.edge_properties {
                if let Ok(cidx) = ep.schema().index_of(col_name) {
                    apply_predicate_to_array(ep.column(cidx), pred, &mut mask)?;
                    continue;
                }
            }
            match col_name {
                "weight" => {
                    let arr: Arc<dyn arrow_array::Array> =
                        Arc::new(Float32Array::from(self.weights.clone()));
                    apply_predicate_to_array(&arr, pred, &mut mask)?;
                }
                "timestamp_ms" => {
                    let ts = self.timestamps_ms.as_ref().ok_or_else(|| {
                        Error::InvalidArgument(
                            "graph has no timestamps_ms attached for predicate on 'timestamp_ms'"
                                .into(),
                        )
                    })?;
                    let arr: Arc<dyn arrow_array::Array> = Arc::new(Int64Array::from(ts.clone()));
                    apply_predicate_to_array(&arr, pred, &mut mask)?;
                }
                "dst" => {
                    let arr: Arc<dyn arrow_array::Array> =
                        Arc::new(UInt32Array::from(self.indices.clone()));
                    apply_predicate_to_array(&arr, pred, &mut mask)?;
                }
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unknown edge property column '{}'",
                        other
                    )));
                }
            }
        }
        self.filter_edges_by_mask(&mask)
    }

    /// Filter vertices conjunctively (`AND`) across built-in fields (`"id"`, `"name"`, `"degree"`)
    /// and multi-column Arrow `node_properties`, returning the induced subgraph.
    pub fn filter_nodes_by_properties(&self, predicates: &[PropertyPredicate]) -> Result<Self> {
        if predicates.is_empty() {
            return Ok(self.clone());
        }
        let mut mask = vec![true; self.num_nodes];
        for pred in predicates {
            let col_name = pred.column_name();
            if let Some(ref np) = self.node_properties {
                if let Ok(cidx) = np.schema().index_of(col_name) {
                    apply_predicate_to_array(np.column(cidx), pred, &mut mask)?;
                    continue;
                }
            }
            match col_name {
                "id" => {
                    let ids: Vec<u32> = (0..self.num_nodes as u32).collect();
                    let arr: Arc<dyn arrow_array::Array> = Arc::new(UInt32Array::from(ids));
                    apply_predicate_to_array(&arr, pred, &mut mask)?;
                }
                "degree" => {
                    let arr: Arc<dyn arrow_array::Array> =
                        Arc::new(UInt32Array::from(self.degrees.clone()));
                    apply_predicate_to_array(&arr, pred, &mut mask)?;
                }
                "name" => {
                    let names = self.node_names.as_ref().ok_or_else(|| {
                        Error::InvalidArgument(
                            "graph has no node_names attached for predicate on 'name'".into(),
                        )
                    })?;
                    let arr: Arc<dyn arrow_array::Array> =
                        Arc::new(arrow_array::StringArray::from(names.clone()));
                    apply_predicate_to_array(&arr, pred, &mut mask)?;
                }
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unknown node property column '{}'",
                        other
                    )));
                }
            }
        }
        let keep_nodes: Vec<u32> = mask
            .into_iter()
            .enumerate()
            .filter_map(|(u, keep)| if keep { Some(u as u32) } else { None })
            .collect();
        self.induced_subgraph(&keep_nodes)
    }

    /// Reverse all directed edges (`(u, v, w) -> (v, u, w)`), preserving vertex & edge types.
    pub fn transpose(&self) -> Result<Self> {
        if !self.directed {
            return Ok(self.clone());
        }
        if self.edge_types.is_some() || self.edge_seq_ids.is_some() {
            let mut typed_edges = Vec::with_capacity(self.indices.len());
            for u in 0..self.num_nodes {
                let s = self.indptr[u] as usize;
                let e = self.indptr[u + 1] as usize;
                for pos in s..e {
                    typed_edges.push((
                        self.indices[pos],
                        u as u32,
                        self.weights[pos],
                        self.edge_type_at(pos),
                        self.edge_seq_id_at(pos),
                    ));
                }
            }
            return Self::from_typed_edges(
                Some(self.num_nodes),
                &typed_edges,
                self.node_types.clone(),
                true,
            )?
            .with_node_names(self.node_names.clone());
        }
        let mut edges = Vec::with_capacity(self.indices.len());
        for u in 0..self.num_nodes {
            let s = self.indptr[u] as usize;
            let e = self.indptr[u + 1] as usize;
            for pos in s..e {
                edges.push((self.indices[pos], u as u32, self.weights[pos]));
            }
        }
        Self::from_edges(Some(self.num_nodes), &edges, true)?
            .with_node_names(self.node_names.clone())?
            .with_node_types(self.node_types.clone())
    }

    /// Symmetrize into an undirected CSR graph (merging duplicate `(u, v)` pairs by maximum weight).
    pub fn to_undirected(&self) -> Result<Self> {
        if !self.directed {
            return Ok(self.clone());
        }
        let n = self.num_nodes;
        let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        for u in 0..n {
            let s = self.indptr[u] as usize;
            let e = self.indptr[u + 1] as usize;
            for pos in s..e {
                let v = self.indices[pos] as usize;
                let w = self.weights[pos];
                adj[u].push((v as u32, w));
                if u != v {
                    adj[v].push((u as u32, w));
                }
            }
        }

        adj.par_iter_mut().for_each(|row| {
            row.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
            row.dedup_by(|a, b| a.0 == b.0);
        });

        let total_nnz: usize = adj.iter().map(Vec::len).sum();
        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::with_capacity(total_nnz);
        let mut weights = Vec::with_capacity(total_nnz);
        for row in adj {
            for (v, w) in row {
                indices.push(v);
                weights.push(w);
            }
            indptr.push(indices.len() as i64);
        }

        Self::new_with_direction(n, indptr, indices, weights, false)?
            .with_node_names(self.node_names.clone())?
            .with_node_types(self.node_types.clone())
    }

    /// Zero-copy $O(1)$ Arrow CSR view borrowing `self`'s contiguous memory buffers.
    pub fn as_arrow_csr(&self) -> ArrowCsrView<'_> {
        let indptr_buf = Buffer::from_slice_ref(self.indptr.as_slice());
        let indices_buf = Buffer::from_slice_ref(self.indices.as_slice());
        let weights_buf = Buffer::from_slice_ref(self.weights.as_slice());

        let indptr = Int64Array::new(
            ScalarBuffer::<i64>::new(indptr_buf, 0, self.indptr.len()),
            None,
        );
        let indices = UInt32Array::new(
            ScalarBuffer::<u32>::new(indices_buf, 0, self.indices.len()),
            None,
        );
        let weights = Float32Array::new(
            ScalarBuffer::<f32>::new(weights_buf, 0, self.weights.len()),
            None,
        );

        ArrowCsrView {
            indptr,
            indices,
            weights,
            _marker: std::marker::PhantomData,
        }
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
