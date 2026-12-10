//! CSR similarity graph, rarity-ordered bipartite entity sets, and zero-copy Arrow views.

use std::sync::Arc;

use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt32Array};
use arrow_buffer::{Buffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Schema};

use crate::error::{Result, TideGraphError};

/// Zero-copy Arrow buffer view over a CSR graph (`indptr`, `indices`, `weights`).
///
/// Lifetime `'a` borrows the underlying slice memory directly without copying bytes.
pub struct ArrowCsrView<'a> {
    /// Row pointer array (`i64`, length `num_nodes + 1`).
    pub indptr: Int64Array,
    /// Neighbor / entity column indices (`u32`, length `num_edges`).
    pub indices: UInt32Array,
    /// Edge similarity or IDF weights (`f32`, length `num_edges`).
    pub weights: Float32Array,
    _marker: std::marker::PhantomData<&'a ()>,
}

/// Rarity-ordered bipartite graph mapping `num_nodes` documents/patents to `num_entities`
/// normalized entities (e.g. genes and targets).
///
/// Entity IDs are ordered by ascending global document frequency (`0` = rarest entity,
/// `num_entities - 1` = highest-frequency hub entity), enabling lossless prefix filtering.
#[derive(Debug, Clone)]
pub struct BipartiteEntitySets {
    /// Total number of left-side nodes (e.g. patents).
    pub num_nodes: usize,
    /// Total number of unique right-side entities (e.g. genes/targets).
    pub num_entities: usize,
    /// CSR row offset pointers (`i64`, length `num_nodes + 1`).
    pub indptr: Vec<i64>,
    /// Rarity-sorted entity IDs per node (`u32`, strictly increasing within each row).
    pub indices: Vec<u32>,
    /// Per-entity weight (`f32`, length `num_entities`; IDF weight or `1.0` if unweighted).
    pub idf_weights: Vec<f32>,
    /// Precomputed sum of entity weights for each node (`f32`, length `num_nodes`).
    pub node_weight_sums: Vec<f32>,
    /// Number of entities in each node (`u32`, length `num_nodes`).
    pub degrees: Vec<u32>,
    /// Optional external string identifiers for left-side nodes.
    pub node_names: Option<Vec<String>>,
    /// Optional external string identifiers for right-side entities (indexed by rarity ID).
    pub entity_names: Option<Vec<String>>,
}

impl BipartiteEntitySets {
    /// Validate CSR structural invariants and construct a [`BipartiteEntitySets`].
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
            return Err(TideGraphError::InvalidArgument(format!(
                "indptr length {} must equal num_nodes + 1 ({})",
                indptr.len(),
                num_nodes + 1
            )));
        }
        if idf_weights.len() != num_entities {
            return Err(TideGraphError::InvalidArgument(format!(
                "idf_weights length {} must equal num_entities ({})",
                idf_weights.len(),
                num_entities
            )));
        }
        let last_offset = *indptr.last().unwrap_or(&0);
        if last_offset < 0 || (last_offset as usize) != indices.len() {
            return Err(TideGraphError::InvalidArgument(format!(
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
                return Err(TideGraphError::InvalidArgument(format!(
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
                    return Err(TideGraphError::InvalidArgument(format!(
                        "entity ID {} exceeds num_entities {}",
                        eid, num_entities
                    )));
                }
                if let Some(p) = prev {
                    if eid <= p {
                        return Err(TideGraphError::InvalidArgument(format!(
                            "entity row at node {} is not strictly sorted ascending ({} <= {})",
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

    /// Return the sorted entity slice for `node_id` in $O(1)$ without copying.
    #[inline]
    pub fn as_node_entities(&self, node_id: usize) -> Result<&[u32]> {
        if node_id >= self.num_nodes {
            return Err(TideGraphError::InvalidArgument(format!(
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
            return Err(TideGraphError::InvalidArgument(format!(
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

/// Self-contained tile shard of entity sets streamed across NVMe double buffers or Arrow Flight rings.
#[derive(Debug, Clone)]
pub struct EntityTileShard {
    /// Global node ID of local row 0 in this tile.
    pub start_node_id: u32,
    /// Number of nodes contained in this tile.
    pub num_nodes: usize,
    /// Global entity vocabulary size.
    pub num_entities: usize,
    /// Local 0-based CSR row offsets (`i64`, length `num_nodes + 1`).
    pub indptr: Vec<i64>,
    /// Rarity-sorted entity IDs (`u32`).
    pub indices: Vec<u32>,
    /// Precomputed node total entity weights (`f32`, length `num_nodes`).
    pub node_weight_sums: Vec<f32>,
    /// Entity set cardinalities (`u32`, length `num_nodes`).
    pub degrees: Vec<u32>,
}

impl EntityTileShard {
    /// Approximate memory footprint of this shard in bytes (used by token-bucket rate limiters).
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.indptr.len() * std::mem::size_of::<i64>()
            + self.indices.len() * std::mem::size_of::<u32>()
            + self.node_weight_sums.len() * std::mem::size_of::<f32>()
            + self.degrees.len() * std::mem::size_of::<u32>()
            + 32
    }

    /// Borrow sorted entity slice for local row `local_row` (`0..self.num_nodes`).
    #[inline]
    pub fn row_entities(&self, local_row: usize) -> &[u32] {
        let start = self.indptr[local_row] as usize;
        let end = self.indptr[local_row + 1] as usize;
        &self.indices[start..end]
    }

    /// Consume this shard into two Arrow [`RecordBatch`]es (node-level metadata + flat entity indices)
    /// for zero-copy Arrow IPC `mmap` persistence or Arrow Flight streaming.
    pub fn into_arrow_batches(self) -> Result<[RecordBatch; 2]> {
        let mut meta = std::collections::HashMap::new();
        meta.insert("start_node_id".to_string(), self.start_node_id.to_string());
        meta.insert("num_nodes".to_string(), self.num_nodes.to_string());
        meta.insert("num_entities".to_string(), self.num_entities.to_string());

        // Batch 0: length `num_nodes + 1` indptr, plus padded `node_weight_sums` and `degrees`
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
            .ok_or_else(|| {
                TideGraphError::InvalidArgument("missing start_node_id metadata".into())
            })?;
        let num_nodes = meta
            .get("num_nodes")
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| TideGraphError::InvalidArgument("missing num_nodes metadata".into()))?;
        let num_entities = meta
            .get("num_entities")
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| {
                TideGraphError::InvalidArgument("missing num_entities metadata".into())
            })?;

        let indptr_col = node_batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                TideGraphError::InvalidArgument("expected Int64 indptr column".into())
            })?;
        let sums_col = node_batch
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| {
                TideGraphError::InvalidArgument("expected Float32 node_weight_sums column".into())
            })?;
        let deg_col = node_batch
            .column(2)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                TideGraphError::InvalidArgument("expected UInt32 degrees column".into())
            })?;
        let idx_col = idx_batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                TideGraphError::InvalidArgument("expected UInt32 indices column".into())
            })?;

        if indptr_col.len() != num_nodes + 1 {
            return Err(TideGraphError::InvalidArgument(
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

/// Compressed Sparse Row (CSR) unipartite graph (`indptr`, `indices`, `weights`, `degrees`).
#[derive(Debug, Clone)]
pub struct CsrSimGraph {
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
    /// Optional external string identifiers mapped to vertex IDs `0..num_nodes`.
    pub node_names: Option<Vec<String>>,
}

impl CsrSimGraph {
    /// Validate CSR lengths and construct a [`CsrSimGraph`].
    pub fn new(
        num_nodes: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Self> {
        if indptr.len() != num_nodes + 1 {
            return Err(TideGraphError::InvalidArgument(format!(
                "indptr length {} != num_nodes + 1 ({})",
                indptr.len(),
                num_nodes + 1
            )));
        }
        if indices.len() != weights.len() {
            return Err(TideGraphError::InvalidArgument(format!(
                "indices length {} != weights length {}",
                indices.len(),
                weights.len()
            )));
        }
        let expected_edges = *indptr.last().unwrap_or(&0);
        if expected_edges < 0 || (expected_edges as usize) != indices.len() {
            return Err(TideGraphError::InvalidArgument(format!(
                "last indptr {} != edge count {}",
                expected_edges,
                indices.len()
            )));
        }

        let mut degrees = Vec::with_capacity(num_nodes);
        for i in 0..num_nodes {
            let s = indptr[i];
            let e = indptr[i + 1];
            if s < 0 || e < s {
                return Err(TideGraphError::InvalidArgument(format!(
                    "invalid indptr span at node {}: [{}..{}]",
                    i, s, e
                )));
            }
            degrees.push((e - s) as u32);
        }

        Ok(Self {
            num_nodes,
            indptr,
            indices,
            weights,
            degrees,
            node_names: None,
        })
    }

    /// Attach optional external string node labels (`length == num_nodes`) to this graph.
    pub fn with_node_names(mut self, names: Option<Vec<String>>) -> Result<Self> {
        if let Some(ref list) = names {
            if list.len() != self.num_nodes {
                return Err(TideGraphError::InvalidArgument(format!(
                    "node_names length {} != num_nodes {}",
                    list.len(),
                    self.num_nodes
                )));
            }
        }
        self.node_names = names;
        Ok(self)
    }

    /// Build a [`CsrSimGraph`] directly from an in-memory `(src, dst, weight)` edge slice
    /// via two-pass counting sort (supports small scripts and multi-million-edge graphs alike).
    ///
    /// When `directed == false`, each non-self edge `(u, v, w)` also inserts `(v, u, w)`.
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
                    return Err(TideGraphError::InvalidArgument(format!(
                        "num_nodes_hint {} is smaller than max vertex ID + 1 ({})",
                        hint, inferred_nodes
                    )));
                }
                hint
            }
            None => inferred_nodes,
        };

        if num_nodes == 0 {
            return Self::new(0, vec![0], Vec::new(), Vec::new());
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
        let mut indices = vec![0_u32; total_edges];
        let mut weights = vec![0.0_f32; total_edges];

        for &(u, v, w) in edges {
            let pos_u = write_pos[u as usize];
            indices[pos_u] = v;
            weights[pos_u] = w;
            write_pos[u as usize] = pos_u + 1;

            if !directed && u != v {
                let pos_v = write_pos[v as usize];
                indices[pos_v] = u;
                weights[pos_v] = w;
                write_pos[v as usize] = pos_v + 1;
            }
        }

        Self::new(num_nodes, indptr, indices, weights)
    }

    /// Total number of directed edges stored in CSR arrays.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.indices.len()
    }

    /// Return neighbor IDs and weights for `node_id` in $O(1)$ without allocation.
    #[inline]
    pub fn neighbors(&self, node_id: usize) -> Result<(&[u32], &[f32])> {
        if node_id >= self.num_nodes {
            return Err(TideGraphError::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
        }
        let s = self.indptr[node_id] as usize;
        let e = self.indptr[node_id + 1] as usize;
        Ok((&self.indices[s..e], &self.weights[s..e]))
    }

    /// Zero-copy $O(1)$ Arrow CSR view borrowing `self`'s underlying contiguous memory slices.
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

    /// Concatenate disjoint row-ordered CSR tile outputs into a unified [`CsrSimGraph`].
    pub fn concat_tiles(tiles: &[CsrSimGraph]) -> Result<Self> {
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
