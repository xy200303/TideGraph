//! IDF-weighted bipartite sparse feature set (`BipartiteFeatureSet`) and tile shard (`EntityTileShard`).

use crate::error::{Error, Result};
use arrow_array::{Array, Float32Array, Int64Array, RecordBatch, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use std::sync::Arc;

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

    /// Execution shares the worker budget retained by this feature table's imported arrays.
    pub fn resource_budget(&self) -> &Arc<crate::ResourceBudget> {
        match &self.resident {
            Some(owner) => owner.budget(),
            None => crate::process_budget(),
        }
    }

    /// Attach an import reservation matching [`Self::estimated_heap_bytes`] so operators and
    /// outputs execute against the same [`crate::ResourceBudget`].
    pub fn retain_import_quota(mut self, quota: crate::Reservation) -> Result<Self> {
        self.resident = Some(quota.retain_decoded(self.estimated_heap_bytes())?);
        Ok(self)
    }

    /// Estimate total heap memory occupied by this bipartite feature table in bytes.
    pub fn estimated_heap_bytes(&self) -> usize {
        let mut total = self.indptr.capacity() * std::mem::size_of::<i64>()
            + self.indices.capacity() * std::mem::size_of::<u32>()
            + self.idf_weights.capacity() * std::mem::size_of::<f32>()
            + self.node_weight_sums.capacity() * std::mem::size_of::<f32>()
            + self.degrees.capacity() * std::mem::size_of::<u32>();
        if let Some(ref ns) = self.node_names {
            total += ns.capacity() * std::mem::size_of::<String>();
            for s in ns {
                total += s.capacity();
            }
        }
        if let Some(ref es) = self.entity_names {
            total += es.capacity() * std::mem::size_of::<String>();
            for s in es {
                total += s.capacity();
            }
        }
        total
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
