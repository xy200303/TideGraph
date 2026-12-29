//! Zero-copy Arrow CSR view, routine topology metrics, point/row queries, and subgraph projections.

use super::CsrGraph;
use crate::arrow_input::take_record_batch_rows;
use crate::error::{Error, Result};
use ahash::AHashMap;
use arrow_array::{Float32Array, Int64Array, UInt32Array};
use arrow_buffer::{Buffer, ScalarBuffer};
use rayon::prelude::*;
use std::collections::VecDeque;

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

impl CsrGraph {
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
}
