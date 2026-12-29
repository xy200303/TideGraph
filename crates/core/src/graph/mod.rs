//! Core CSR unipartite graph, rarity-ordered bipartite feature sets, dense vector sets,
//! routine topology queries, and zero-copy Arrow buffer views.

pub(crate) mod csc;
mod csr;
pub(crate) mod pairing;
pub use csc::IncomingCscIndex;
pub(crate) mod edges;
pub use edges::EdgeColumns;

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use ahash::AHashMap;
use arrow_array::{Array, Float32Array, Int64Array, RecordBatch, UInt32Array};
use arrow_buffer::{Buffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::take_record_batch_rows;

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

/// Rarity-ordered bipartite node-feature dataset (`num_nodes` left vertices $\times$ `num_entities` features).
///
/// Feature IDs are ordered by ascending global document frequency (`0` = rarest feature,
/// `num_entities - 1` = super-hub feature), enabling lossless prefix pruning.
/// Share this allocation with Arc so all views retain the same quota.
#[derive(Debug)]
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
    pub(crate) resident: Option<crate::Resident>,
}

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
        if indptr.first() != Some(&0) || last_offset < 0 || (last_offset as usize) != indices.len()
        {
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
            if start < 0 || end < start || end as usize > indices.len() {
                return Err(Error::InvalidArgument(format!(
                    "invalid indptr at node {}: [{}..{}]",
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
                if let Some(p) = prev
                    && eid <= p
                {
                    return Err(Error::InvalidArgument(format!(
                        "feature row at node {} is not strictly sorted ascending ({} <= {})",
                        node_idx, eid, p
                    )));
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
            resident: None,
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
        if node_batch.num_columns() != 3
            || idx_batch.num_columns() != 1
            || node_batch
                .columns()
                .iter()
                .chain(idx_batch.columns())
                .any(|a| a.null_count() != 0)
        {
            return Err(Error::InvalidArgument(
                "invalid feature shard columns".into(),
            ));
        }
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

        let indptr = indptr_col.values();
        let indices = idx_col.values();
        if num_nodes.checked_add(1) != Some(indptr.len())
            || indptr.first() != Some(&0)
            || indptr.last() != Some(&(indices.len() as i64))
            || num_entities > u32::MAX as usize
        {
            return Err(Error::InvalidArgument(
                "corrupted tile indptr length".into(),
            ));
        }
        for (i, pair) in indptr.windows(2).enumerate() {
            let [start, end] = [pair[0] as usize, pair[1] as usize];
            let row = indices
                .get(start..end)
                .ok_or_else(|| Error::InvalidArgument("invalid feature row range".into()))?;
            if row.len() != deg_col.value(i) as usize
                || row.last().is_some_and(|&id| id as usize >= num_entities)
                || row.windows(2).any(|ids| ids[0] >= ids[1])
                || !sums_col.value(i).is_finite()
            {
                return Err(Error::InvalidArgument("invalid feature row".into()));
            }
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
        Self::check_shape(data.len(), dim, node_names.as_deref())?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(data.len())
            .map_err(|err| Error::Runtime(err.to_string()))?;
        owned.extend_from_slice(data);
        Self::normalize_validated(owned, dim, node_names)
    }

    fn check_shape(len: usize, dim: usize, names: Option<&[String]>) -> Result<()> {
        if dim == 0 || !len.is_multiple_of(dim) {
            return Err(Error::InvalidArgument("invalid dense vector shape".into()));
        }
        if names.is_some_and(|values| values.len() != len / dim) {
            return Err(Error::InvalidArgument(
                "node name count differs from vector rows".into(),
            ));
        }
        Ok(())
    }

    /// Construct directly from one owned, row-aligned block. No second float array.
    pub fn normalize_owned(
        normalized: Vec<f32>,
        dim: usize,
        node_names: Option<Vec<String>>,
    ) -> Result<Self> {
        Self::check_shape(normalized.len(), dim, node_names.as_deref())?;
        Self::normalize_validated(normalized, dim, node_names)
    }

    fn normalize_validated(
        mut normalized: Vec<f32>,
        dim: usize,
        node_names: Option<Vec<String>>,
    ) -> Result<Self> {
        let num_nodes = normalized.len() / dim;
        let mut is_zero = Vec::new();
        is_zero
            .try_reserve_exact(num_nodes)
            .map_err(|err| Error::Runtime(err.to_string()))?;
        is_zero.resize(num_nodes, false);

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
    counts: crate::EdgeCounts,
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
    csc_cache: OnceLock<Arc<csc::CscCache>>,
    /// Lazy cached reverse vertex name index (`external_key -> u32`) for $O(1)$ key lookups.
    name_to_id_cache: OnceLock<AHashMap<String, u32>>,
    // Owned by the allocation, including when a Graph releases an exported Arc.
    import_quota: Option<crate::budget::Resident>,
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

    // ========================================================================
    // ROUTINE TOPOLOGY PROPERTIES & QUERIES
    // ========================================================================

    /// Total number of stored CSR directed edge entries.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.indices.len()
    }

    /// Counts of the primary adjacency, computed during validation.
    pub fn edge_counts(&self) -> crate::EdgeCounts {
        self.counts
    }

    /// Number of logical edges, retaining parallel edges and every self-loop.
    pub fn logical_num_edges(&self) -> usize {
        self.counts.logical
    }

    /// Number of stored self-loops, including repeated loops at one node.
    pub fn num_self_loops(&self) -> usize {
        self.counts.self_loops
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
        Ok(self.incoming_csc()?.in_degrees[node_id])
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

    /// Endpoint lookups select the first visible occurrence, including ties.
    pub(crate) fn first_edge_pos(&self, src: usize, dst: usize) -> Result<Option<usize>> {
        if src >= self.num_nodes || dst >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "vertex ({src}, {dst}) out of bounds for num_nodes {}",
                self.num_nodes
            )));
        }
        let start = self.indptr[src] as usize;
        let row = &self.indices[start..self.indptr[src + 1] as usize];
        let target = dst as u32;
        if self.rows_sorted {
            let i = row.partition_point(|&v| v < target);
            Ok((row.get(i) == Some(&target)).then_some(start + i))
        } else {
            Ok(row.iter().position(|&v| v == target).map(|i| start + i))
        }
    }

    /// Weight of the first occurrence in row order.
    #[inline]
    pub fn edge_weight(&self, src: usize, dst: usize) -> Result<Option<f32>> {
        Ok(self.first_edge_pos(src, dst)?.map(|i| self.weights[i]))
    }

    /// Timestamp for the same occurrence selected by `edge_weight`.
    #[inline]
    pub fn edge_timestamp_ms(&self, src: usize, dst: usize) -> Result<Option<i64>> {
        Ok(self
            .first_edge_pos(src, dst)?
            .and_then(|i| self.timestamps_ms.as_ref().map(|ts| ts[i])))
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
        Err(Error::InvalidArgument(
            "graph has no edge timestamps attached (provide timestamps_ms or a timestamp_col)"
                .into(),
        ))
    }

    /// Reverse all directed edges (`(u, v, w) -> (v, u, w)`), preserving vertex & edge types.
    pub fn transpose(&self) -> Result<Self> {
        crate::ExecutionWork::transpose();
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
