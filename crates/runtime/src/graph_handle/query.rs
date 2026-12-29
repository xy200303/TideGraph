//! Routine topology metrics, vertex/edge point queries, and portable RoaringBitmap codecs.

use super::state::{Graph, GraphBacking};
use tg_core::{Error, Result, decode_roaring_nodes, encode_roaring_bitmap};

impl Graph {
    /// Return the compact 16-bit vertex type of `node_id` (`0` when untyped).
    pub fn node_type(&self, node_id: usize) -> Result<u16> {
        if node_id >= self.num_nodes() {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id,
                self.num_nodes()
            )));
        }
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(snap.csr.node_type(node_id));
                }
                Ok(state.delta.node_type(&state.base_fragment.csr, node_id))
            }
            GraphBacking::DiskScanned { catalog } => catalog.node_type_on_demand(node_id),
        }
    }

    /// Query edge timestamp `(src, dst)` in milliseconds.
    pub fn edge_timestamp_ms(&self, src: usize, dst: usize) -> Result<Option<i64>> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.edge_timestamp_ms(src, dst);
                }
                if !state.delta.is_empty() {
                    return state
                        .delta
                        .edge_timestamp_ms(&state.base_fragment.csr, src, dst);
                }
                state.base_fragment.csr.edge_timestamp_ms(src, dst)
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(catalog.edge_on_demand(src, dst)?.and_then(|(_, ts)| ts))
            }
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    snap.csr.num_nodes
                } else {
                    state.delta.effective_num_nodes(&state.base_fragment.csr)
                }
            }
            GraphBacking::DiskScanned { catalog } => catalog.num_nodes,
        }
    }

    /// Total number of stored directed CSR edge entries $|E|$ ($O(1)$ even on `scan_*` graphs).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_counts().entries
    }

    /// Includes each parallel edge and each loop exactly once.
    pub fn logical_num_edges(&self) -> usize {
        self.edge_counts().logical
    }

    /// Number of self-loops with multiplicity.
    pub fn num_self_loops(&self) -> usize {
        self.edge_counts().self_loops
    }

    /// Read counts without acquiring any adjacency block or compacting a delta.
    pub fn edge_counts(&self) -> tg_core::EdgeCounts {
        match &self.backing {
            GraphBacking::InMemory { state } => state.compacted_snapshot.get().map_or_else(
                || state.delta.effective_edge_counts(&state.base_fragment.csr),
                |snap| snap.csr.edge_counts(),
            ),
            GraphBacking::DiskScanned { catalog } => catalog.edge_counts(),
        }
    }

    /// True if edges are directed.
    #[inline]
    pub fn is_directed(&self) -> bool {
        match &self.backing {
            GraphBacking::InMemory { state } => state.base_fragment.csr.directed,
            GraphBacking::DiskScanned { catalog } => catalog.directed,
        }
    }

    /// True if vertex count or edge count is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_nodes() == 0 || self.num_edges() == 0
    }

    /// Graph density in `[0.0, 1.0]` ($O(1)$).
    #[inline]
    pub fn density(&self) -> f64 {
        let n = self.num_nodes();
        if n <= 1 {
            return 0.0;
        }
        ((self.num_edges() as f64) / ((n as f64) * ((n - 1) as f64))).min(1.0)
    }

    /// Average out-degree $\frac{|E|}{N}$ ($O(1)$).
    #[inline]
    pub fn average_degree(&self) -> f64 {
        let n = self.num_nodes();
        if n == 0 {
            0.0
        } else {
            (self.num_edges() as f64) / (n as f64)
        }
    }

    /// Maximum out-degree across all vertices ($O(1)$).
    #[inline]
    pub fn max_degree(&self) -> Result<u32> {
        Ok(match &self.backing {
            GraphBacking::InMemory { state } => state.active_fragment()?.csr.max_degree,
            GraphBacking::DiskScanned { catalog } => catalog.max_degree,
        })
    }

    /// Out-degree of vertex `node_id`.
    pub fn degree(&self, node_id: usize) -> Result<u32> {
        self.out_degree(node_id)
    }

    /// Out-degree of vertex `node_id`.
    pub fn out_degree(&self, node_id: usize) -> Result<u32> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.out_degree(node_id);
                }
                if !state.delta.is_empty() {
                    return state.delta.out_degree(&state.base_fragment.csr, node_id);
                }
                state.base_fragment.csr.out_degree(node_id)
            }
            GraphBacking::DiskScanned { catalog } => catalog.out_degree_on_demand(node_id),
        }
    }

    /// In-degree of vertex `node_id`.
    pub fn in_degree(&self, node_id: usize) -> Result<u32> {
        match &self.backing {
            GraphBacking::InMemory { state } => state.active_fragment()?.csr.in_degree(node_id),
            GraphBacking::DiskScanned { catalog } => {
                if node_id >= catalog.num_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "node_id {} >= num_nodes {}",
                        node_id, catalog.num_nodes
                    )));
                }
                if !catalog.directed {
                    return catalog.out_degree_on_demand(node_id);
                }
                let mut cnt = 0_u32;
                let target = node_id as u32;
                catalog.stream_chunks_ping_pong(|chunk| {
                    cnt += chunk.indices.iter().filter(|&&v| v == target).count() as u32;
                    Ok(())
                })?;
                Ok(cnt)
            }
        }
    }

    /// Weighted out-degree (sum of outgoing edge weights) of `node_id`.
    pub fn weighted_degree(&self, node_id: usize) -> Result<f32> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.weighted_degree(node_id);
                }
                if !state.delta.is_empty() {
                    let (_, wts) = state.delta.neighbors(&state.base_fragment.csr, node_id)?;
                    return Ok(wts.into_iter().sum());
                }
                state.base_fragment.csr.weighted_degree(node_id)
            }
            GraphBacking::DiskScanned { catalog } => catalog.weighted_degree_on_demand(node_id),
        }
    }

    /// Out-degrees of all $N$ vertices (on `DiskScanned`, reads only chunk offset headers).
    pub fn degrees(&self) -> Result<Vec<u32>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.degrees.clone()),
            GraphBacking::DiskScanned { catalog } => catalog.degrees_stream(),
        }
    }

    /// Degree frequency histogram `hist[d]` = count of vertices with out-degree `d`.
    pub fn degree_histogram(&self) -> Result<Vec<u64>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.degree_histogram()),
            GraphBacking::DiskScanned { catalog } => {
                let degs = catalog.degrees_stream()?;
                if degs.is_empty() {
                    return Ok(Vec::new());
                }
                let max_d = degs.iter().copied().max().unwrap_or(0) as usize;
                let mut hist = vec![0_u64; max_d + 1];
                for d in degs {
                    hist[d as usize] += 1;
                }
                Ok(hist)
            }
        }
    }

    /// Return `(neighbor_ids, edge_weights)` for `node_id`.
    pub fn neighbors(&self, node_id: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    let (idx, w) = snap.csr.neighbors(node_id)?;
                    return Ok((idx.to_vec(), w.to_vec()));
                }
                if !state.delta.is_empty() {
                    return state.delta.neighbors(&state.base_fragment.csr, node_id);
                }
                let (idx, w) = state.base_fragment.csr.neighbors(node_id)?;
                Ok((idx.to_vec(), w.to_vec()))
            }
            GraphBacking::DiskScanned { catalog } => catalog.neighbors_on_demand(node_id),
        }
    }

    /// Query edge weight `(src, dst)` ($O(\log d_{\text{src}})$ binary search).
    pub fn edge_weight(&self, src: usize, dst: usize) -> Result<Option<f32>> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.edge_weight(src, dst);
                }
                if !state.delta.is_empty() {
                    return state.delta.edge_weight(&state.base_fragment.csr, src, dst);
                }
                state.base_fragment.csr.edge_weight(src, dst)
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(catalog.edge_on_demand(src, dst)?.map(|(w, _)| w))
            }
        }
    }

    /// Test whether edge `(src, dst)` exists ($O(\log d_{\text{src}})$).
    pub fn has_edge(&self, src: usize, dst: usize) -> Result<bool> {
        Ok(self.edge_weight(src, dst)?.is_some())
    }
}

/// Encode `u32` vertex IDs into standard portable `RoaringBitmap` bytes.
pub fn encode_roaring(nodes: &[u32]) -> Result<Vec<u8>> {
    encode_roaring_bitmap(nodes)
}

/// Decode standard portable `RoaringBitmap` bytes into sorted `u32` vertex IDs.
pub fn decode_roaring(roaring_bytes: &[u8]) -> Result<Vec<u32>> {
    decode_roaring_nodes(roaring_bytes)
}
