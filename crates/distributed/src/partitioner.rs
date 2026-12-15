//! Graph [`Partitioner`] SPI and default contiguous [`RangePartitioner`] producing sparse
//! cross-worker boundary routing tables (zero messages between non-adjacent partitions).

use std::sync::{Arc, OnceLock};

use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use tg_backend::{OpaqueDeviceShard, PartitionShardView, ShardComputePlugin};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result};

/// Partitioned worker slice carrying both outgoing edges for `[start_node..end_node)` and
/// incoming Pull CSC edges for `[start_node..end_node)` along with exact sparse boundary tables.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphPartitionShard {
    /// Worker rank (`0 .. world_size`).
    pub rank: usize,
    /// Total workers $P$.
    pub world_size: usize,
    /// Global vertex count $N$.
    pub global_num_nodes: usize,
    /// First owned global vertex ID.
    pub start_node: usize,
    /// Number of owned vertices in this shard (`end_node - start_node`).
    pub num_local_nodes: usize,
    /// Outgoing CSR `indptr` (`length == num_local_nodes + 1`).
    pub out_indptr: Vec<i64>,
    /// Outgoing global neighbor IDs.
    pub out_indices: Vec<u32>,
    /// Outgoing edge weights.
    pub out_weights: Vec<f32>,
    /// Sum of outgoing edge weights for every owned vertex (`length == num_local_nodes`).
    pub local_out_weight_sums: Vec<f32>,
    /// Incoming CSC `indptr` for owned vertices (`length == num_local_nodes + 1`).
    pub in_indptr: Vec<i64>,
    /// Incoming edge source IDs mapped into `[0 .. num_local_nodes + mirror_gids.len())`:
    /// `< num_local_nodes` means local owned vertex; `>= num_local_nodes` indexes `mirror_gids`.
    pub in_local_or_mirror_srcs: Vec<u32>,
    /// Raw incoming edge weights (`w_{u -> v}`).
    pub in_raw_weights: Vec<f32>,
    /// Row-normalized incoming transition weights (`w_{u -> v} / out_weight_sum[u]`).
    pub in_norm_weights: Vec<f32>,
    /// Deduplicated remote global vertex IDs referenced by incoming edges into this shard.
    pub mirror_gids: Vec<u32>,
    /// For each remote peer `(peer_rank, requested_global_ids)` that this shard needs during Pull iterations.
    pub pull_requests_by_peer: Vec<(usize, Vec<u32>)>,
    /// Local `mirror_gids` slot positions matching each peer's response order.
    pub pull_mirror_slots_by_peer: Vec<(usize, Vec<u32>)>,
    /// Lazy persistent VRAM shard handle reused across distributed GPU supersteps.
    #[serde(skip, default)]
    pub(crate) device_cache: Arc<OnceLock<OpaqueDeviceShard>>,
}

impl GraphPartitionShard {
    /// Map a global vertex ID `gid` to its owner rank under uniform range partitioning.
    #[inline]
    pub fn owner_of(gid: u32, global_num_nodes: usize, world_size: usize) -> usize {
        let chunk = global_num_nodes.div_ceil(world_size).max(1);
        ((gid as usize) / chunk).min(world_size.saturating_sub(1))
    }

    #[inline]
    pub(crate) fn edge_work_estimate(&self) -> usize {
        self.out_indices
            .len()
            .max(self.in_local_or_mirror_srcs.len())
    }

    pub(crate) fn as_view(&self) -> PartitionShardView<'_> {
        PartitionShardView {
            global_num_nodes: self.global_num_nodes,
            start_node: self.start_node,
            num_local_nodes: self.num_local_nodes,
            out_indptr: &self.out_indptr,
            out_indices: &self.out_indices,
            out_weights: &self.out_weights,
            local_out_weight_sums: &self.local_out_weight_sums,
            in_indptr: &self.in_indptr,
            in_local_or_mirror_srcs: &self.in_local_or_mirror_srcs,
            in_raw_weights: &self.in_raw_weights,
            in_norm_weights: &self.in_norm_weights,
            mirror_gids: &self.mirror_gids,
        }
    }

    pub(crate) fn get_or_upload_device(
        &self,
        plugin: &dyn ShardComputePlugin,
    ) -> Result<OpaqueDeviceShard> {
        if let Some(existing) = self.device_cache.get() {
            return Ok(Arc::clone(existing));
        }
        let uploaded = plugin.upload_partition_shard(&self.as_view())?;
        let _ = self.device_cache.set(Arc::clone(&uploaded));
        Ok(self.device_cache.get().cloned().unwrap_or(uploaded))
    }
}

/// Pluggable graph partitioning strategy.
pub trait Partitioner: Send + Sync + 'static {
    /// Partition name (`"range"`, `"hash"`, `"vertex_cut_2d"`).
    fn name(&self) -> &'static str;

    /// Partition an in-memory [`CsrGraph`] into `world_size` sparse-boundary shards.
    fn partition_csr(
        &self,
        graph: &CsrGraph,
        world_size: usize,
    ) -> Result<Vec<GraphPartitionShard>>;
}

/// Contiguous vertex-interval partitioner (`rank = gid / chunk_nodes`), 1:1 aligned with Apache GraphAr chunks.
#[derive(Debug, Default, Clone, Copy)]
pub struct RangePartitioner;

impl Partitioner for RangePartitioner {
    fn name(&self) -> &'static str {
        "range"
    }

    fn partition_csr(
        &self,
        graph: &CsrGraph,
        world_size: usize,
    ) -> Result<Vec<GraphPartitionShard>> {
        if world_size == 0 {
            return Err(Error::InvalidArgument("world_size must be >= 1".into()));
        }
        let n = graph.num_nodes;
        let chunk = if n == 0 {
            1
        } else {
            n.div_ceil(world_size).max(1)
        };

        // Precompute global outgoing weight sum per vertex once in O(N + |E|):
        let mut global_out_sums = vec![0.0_f32; n];
        for u in 0..n {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let mut sum = 0.0_f32;
            for &w in &graph.weights[s..e] {
                sum += w;
            }
            global_out_sums[u] = sum;
        }

        // Group incoming edges `(src_u, dst_v, raw_w, norm_w)` by destination owner rank:
        let mut incoming_by_rank: Vec<Vec<(u32, u32, f32, f32)>> = vec![Vec::new(); world_size];
        for u in 0..n {
            let s = graph.indptr[u] as usize;
            let e = graph.indptr[u + 1] as usize;
            let out_sum = global_out_sums[u];
            let inv_out = if out_sum > 0.0 { 1.0 / out_sum } else { 0.0 };
            for pos in s..e {
                let v = graph.indices[pos];
                let raw_w = graph.weights[pos];
                let dst_rank = ((v as usize) / chunk).min(world_size - 1);
                incoming_by_rank[dst_rank].push((u as u32, v, raw_w, raw_w * inv_out));
            }
        }

        let mut shards = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            let start_node = (rank * chunk).min(n);
            let end_node = ((rank + 1) * chunk).min(n);
            let num_local = end_node - start_node;

            // 1. Slice outgoing CSR for `[start_node .. end_node)`:
            let base_out = graph.indptr[start_node];
            let end_out = graph.indptr[end_node];
            let mut out_indptr = Vec::with_capacity(num_local + 1);
            for &p in &graph.indptr[start_node..=end_node] {
                out_indptr.push(p - base_out);
            }
            let out_range = (base_out as usize)..(end_out as usize);
            let out_indices = graph.indices[out_range.clone()].to_vec();
            let out_weights = graph.weights[out_range].to_vec();
            let local_out_weight_sums = global_out_sums[start_node..end_node].to_vec();

            // 2. Build local CSC + deduplicated sparse `mirror_gids` table for `[start_node .. end_node)`:
            let inc = &incoming_by_rank[rank];
            let mut counts = vec![0_i64; num_local];
            let mut mirror_map: AHashMap<u32, u32> = AHashMap::new();
            let mut mirror_gids: Vec<u32> = Vec::new();

            for &(src_u, dst_v, _, _) in inc {
                counts[(dst_v as usize) - start_node] += 1;
                let src_usize = src_u as usize;
                if src_usize < start_node || src_usize >= end_node {
                    mirror_map.entry(src_u).or_insert_with(|| {
                        let slot = mirror_gids.len() as u32;
                        mirror_gids.push(src_u);
                        slot
                    });
                }
            }

            let mut in_indptr = vec![0_i64; num_local + 1];
            for i in 0..num_local {
                in_indptr[i + 1] = in_indptr[i] + counts[i];
            }
            let total_in = in_indptr[num_local] as usize;
            let mut write_cursor = in_indptr[..num_local].to_vec();
            let mut in_local_or_mirror_srcs = vec![0_u32; total_in];
            let mut in_raw_weights = vec![0.0_f32; total_in];
            let mut in_norm_weights = vec![0.0_f32; total_in];

            for &(src_u, dst_v, raw_w, norm_w) in inc {
                let local_v = (dst_v as usize) - start_node;
                let dst_pos = write_cursor[local_v] as usize;
                write_cursor[local_v] += 1;

                let src_usize = src_u as usize;
                let mapped_src = if src_usize >= start_node && src_usize < end_node {
                    (src_usize - start_node) as u32
                } else {
                    let mirror_slot = mirror_map[&src_u];
                    (num_local as u32) + mirror_slot
                };
                in_local_or_mirror_srcs[dst_pos] = mapped_src;
                in_raw_weights[dst_pos] = raw_w;
                in_norm_weights[dst_pos] = norm_w;
            }

            // 3. Group `mirror_gids` by their remote owner rank (skipping peers with 0 boundary edges!):
            let mut by_peer_gids: Vec<Vec<u32>> = vec![Vec::new(); world_size];
            let mut by_peer_slots: Vec<Vec<u32>> = vec![Vec::new(); world_size];
            for (slot_idx, &gid) in mirror_gids.iter().enumerate() {
                let owner = ((gid as usize) / chunk).min(world_size - 1);
                by_peer_gids[owner].push(gid);
                by_peer_slots[owner].push(slot_idx as u32);
            }

            let mut pull_requests_by_peer = Vec::new();
            let mut pull_mirror_slots_by_peer = Vec::new();
            for peer_rank in 0..world_size {
                if !by_peer_gids[peer_rank].is_empty() {
                    pull_requests_by_peer
                        .push((peer_rank, std::mem::take(&mut by_peer_gids[peer_rank])));
                    pull_mirror_slots_by_peer
                        .push((peer_rank, std::mem::take(&mut by_peer_slots[peer_rank])));
                }
            }

            shards.push(GraphPartitionShard {
                rank,
                world_size,
                global_num_nodes: n,
                start_node,
                num_local_nodes: num_local,
                out_indptr,
                out_indices,
                out_weights,
                local_out_weight_sums,
                in_indptr,
                in_local_or_mirror_srcs,
                in_raw_weights,
                in_norm_weights,
                mirror_gids,
                pull_requests_by_peer,
                pull_mirror_slots_by_peer,
                device_cache: Arc::new(OnceLock::new()),
            });
        }

        Ok(shards)
    }
}

/// 2D Vertex-Cut grid coordinate helper (`\sqrt{P} x \sqrt{P}` grid) for high-degree power-law super-hubs,
/// bounding each vertex's mirror replication to at most $2\sqrt{P}$ workers instead of $P$.
#[derive(Debug, Clone, Copy)]
pub struct VertexCut2DGrid {
    /// Grid row dimension $R$.
    pub rows: usize,
    /// Grid column dimension $C$ ($R \times C \le P$).
    pub cols: usize,
    /// Total workers $P$.
    pub world_size: usize,
}

impl VertexCut2DGrid {
    /// Factor `world_size` into the closest near-square $R \times C$ 2D processor grid.
    pub fn from_world_size(world_size: usize) -> Self {
        let w = world_size.max(1);
        let mut rows = (w as f64).sqrt().floor() as usize;
        while rows > 1 && w % rows != 0 {
            rows -= 1;
        }
        let cols = (w / rows).max(1);
        Self {
            rows,
            cols,
            world_size: w,
        }
    }

    /// Deterministically assign directed edge `(src, dst)` to a 2D grid worker rank `(row(src), col(dst))`,
    /// guaranteeing every super-hub's incident edges are split across `cols` workers and `rows` workers.
    #[inline]
    pub fn assign_edge_worker(&self, src: u32, dst: u32) -> usize {
        let r = (splitmix_u32(src) as usize) % self.rows;
        let c = (splitmix_u32(dst) as usize) % self.cols;
        (r * self.cols + c).min(self.world_size - 1)
    }

    /// Return the `cols` worker ranks in `src`'s processor row + `rows` worker ranks in `src`'s column
    /// (at most $R + C \approx 2\sqrt{P}$ workers holding mirrors of a super-hub).
    pub fn mirror_ranks_for_vertex(&self, vid: u32) -> Vec<usize> {
        let h = splitmix_u32(vid) as usize;
        let r = h % self.rows;
        let c = h % self.cols;
        let mut ranks = Vec::with_capacity(self.rows + self.cols);
        for col in 0..self.cols {
            ranks.push(r * self.cols + col);
        }
        for row in 0..self.rows {
            let rk = row * self.cols + c;
            if !ranks.contains(&rk) {
                ranks.push(rk);
            }
        }
        ranks.sort_unstable();
        ranks
    }
}

#[inline]
fn splitmix_u32(x: u32) -> u32 {
    let mut z = (x as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) & 0xFFFF_FFFF) as u32
}

/// Build a single worker's [`GraphPartitionShard`] directly from an on-disk [`DiskGraphCatalog`]
/// using 2-pass bounded-memory Ping-Pong chunk streaming.
///
/// Memory footprint per worker is $O(N + |E|/P)$: no worker or coordinator ever materializes
/// the full $O(|E|)$ edge array in RAM.
pub fn load_partition_shard_from_catalog(
    catalog: &DiskGraphCatalog,
    rank: usize,
    world_size: usize,
) -> Result<GraphPartitionShard> {
    if world_size == 0 || rank >= world_size {
        return Err(Error::InvalidArgument(format!(
            "invalid rank {} for world_size {}",
            rank, world_size
        )));
    }
    let n = catalog.num_nodes;
    let chunk = if n == 0 {
        1
    } else {
        n.div_ceil(world_size).max(1)
    };
    let start_node = (rank * chunk).min(n);
    let end_node = ((rank + 1) * chunk).min(n);
    let num_local = end_node - start_node;

    // Pass 1: stream chunks once to compute global outgoing weight sum per vertex (4*N bytes)
    // and exact incoming edge count for owned `[start_node .. end_node)` vertices:
    let mut global_out_sums = vec![0.0_f32; n];
    let mut in_counts = vec![0_i64; num_local];
    let mut out_edge_total = 0_usize;

    catalog.stream_chunks_ping_pong(|c| {
        for local_u in 0..c.num_nodes {
            let global_u = c.start_node + local_u;
            let s = c.indptr[local_u] as usize;
            let e = c.indptr[local_u + 1] as usize;
            let mut w_sum = 0.0_f32;
            for &w in &c.weights[s..e] {
                w_sum += w;
            }
            global_out_sums[global_u] = w_sum;
            if global_u >= start_node && global_u < end_node {
                out_edge_total += e - s;
            }
            for &dst_v in &c.indices[s..e] {
                let dv = dst_v as usize;
                if dv >= start_node && dv < end_node {
                    in_counts[dv - start_node] += 1;
                }
            }
        }
        Ok(())
    })?;

    let local_out_weight_sums = global_out_sums[start_node..end_node].to_vec();
    let mut out_indptr = vec![0_i64; num_local + 1];
    let mut out_indices = Vec::with_capacity(out_edge_total);
    let mut out_weights = Vec::with_capacity(out_edge_total);

    let mut in_indptr = vec![0_i64; num_local + 1];
    for i in 0..num_local {
        in_indptr[i + 1] = in_indptr[i] + in_counts[i];
    }
    let total_in = in_indptr[num_local] as usize;
    let mut write_cursor = in_indptr[..num_local].to_vec();
    let mut in_local_or_mirror_srcs = vec![0_u32; total_in];
    let mut in_raw_weights = vec![0.0_f32; total_in];
    let mut in_norm_weights = vec![0.0_f32; total_in];
    let mut mirror_map: AHashMap<u32, u32> = AHashMap::new();
    let mut mirror_gids: Vec<u32> = Vec::new();

    // Pass 2: populate only owned outgoing slice and owned incoming CSC + sparse boundary table:
    catalog.stream_chunks_ping_pong(|c| {
        for local_u in 0..c.num_nodes {
            let global_u = c.start_node + local_u;
            let s = c.indptr[local_u] as usize;
            let e = c.indptr[local_u + 1] as usize;

            if global_u >= start_node && global_u < end_node {
                let owned_idx = global_u - start_node;
                out_indices.extend_from_slice(&c.indices[s..e]);
                out_weights.extend_from_slice(&c.weights[s..e]);
                out_indptr[owned_idx + 1] = out_indices.len() as i64;
            }

            let out_sum = global_out_sums[global_u];
            let inv_out = if out_sum > 0.0 { 1.0 / out_sum } else { 0.0 };
            for pos in s..e {
                let dst_v = c.indices[pos] as usize;
                if dst_v >= start_node && dst_v < end_node {
                    let local_v = dst_v - start_node;
                    let slot_pos = write_cursor[local_v] as usize;
                    write_cursor[local_v] += 1;

                    let mapped_src = if global_u >= start_node && global_u < end_node {
                        (global_u - start_node) as u32
                    } else {
                        let g_u32 = global_u as u32;
                        let m_slot = *mirror_map.entry(g_u32).or_insert_with(|| {
                            let assigned = mirror_gids.len() as u32;
                            mirror_gids.push(g_u32);
                            assigned
                        });
                        (num_local as u32) + m_slot
                    };
                    let raw_w = c.weights[pos];
                    in_local_or_mirror_srcs[slot_pos] = mapped_src;
                    in_raw_weights[slot_pos] = raw_w;
                    in_norm_weights[slot_pos] = raw_w * inv_out;
                }
            }
        }
        Ok(())
    })?;

    // Ensure monotone `out_indptr` even if empty trailing rows occurred:
    for i in 0..num_local {
        if out_indptr[i + 1] < out_indptr[i] {
            out_indptr[i + 1] = out_indptr[i];
        }
    }

    let mut by_peer_gids: Vec<Vec<u32>> = vec![Vec::new(); world_size];
    let mut by_peer_slots: Vec<Vec<u32>> = vec![Vec::new(); world_size];
    for (slot_idx, &gid) in mirror_gids.iter().enumerate() {
        let owner = ((gid as usize) / chunk).min(world_size - 1);
        by_peer_gids[owner].push(gid);
        by_peer_slots[owner].push(slot_idx as u32);
    }

    let mut pull_requests_by_peer = Vec::new();
    let mut pull_mirror_slots_by_peer = Vec::new();
    for peer_rank in 0..world_size {
        if !by_peer_gids[peer_rank].is_empty() {
            pull_requests_by_peer.push((peer_rank, std::mem::take(&mut by_peer_gids[peer_rank])));
            pull_mirror_slots_by_peer
                .push((peer_rank, std::mem::take(&mut by_peer_slots[peer_rank])));
        }
    }

    Ok(GraphPartitionShard {
        rank,
        world_size,
        global_num_nodes: n,
        start_node,
        num_local_nodes: num_local,
        out_indptr,
        out_indices,
        out_weights,
        local_out_weight_sums,
        in_indptr,
        in_local_or_mirror_srcs,
        in_raw_weights,
        in_norm_weights,
        mirror_gids,
        pull_requests_by_peer,
        pull_mirror_slots_by_peer,
        device_cache: Arc::new(OnceLock::new()),
    })
}
