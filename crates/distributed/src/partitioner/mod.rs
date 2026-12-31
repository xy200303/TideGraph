//! Graph [`Partitioner`] SPI and default contiguous [`RangePartitioner`] producing sparse
//! cross-worker boundary routing tables (zero messages between non-adjacent partitions).

use crate::device::{Device, ShardDevice};

use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use tg_backend::{Engine, PartitionShardView};
use tg_core::{CsrGraph, DiskGraphCatalog, Error, Result, object_store_io::RemoteGraphAr};

/// Partitioned worker slice carrying both outgoing edges for `[start_node..end_node)` and
/// incoming Pull CSC edges for `[start_node..end_node)` along with exact sparse boundary tables.
#[derive(Debug, Serialize, Deserialize)]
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
    /// Path-independent content identity for a two-pass source.
    pub(crate) snapshot: Option<String>,
    /// Owned array lifetime, separate from the transport payload.
    #[serde(skip)]
    pub(crate) _resident: Option<tg_core::Resident>,
    #[cfg(feature = "flight")]
    #[serde(skip)]
    pub(crate) installation: Option<String>,
    /// Lazy persistent VRAM shard handle reused across distributed GPU supersteps.
    #[serde(skip, default)]
    pub(crate) device_cache: ShardDevice,
}

fn valid_ptr(ptr: &[i64], rows: usize, edges: usize) -> bool {
    ptr.len() == rows + 1
        && ptr.first() == Some(&0)
        && ptr.last() == Some(&(edges as i64))
        && ptr.windows(2).all(|p| p[0] <= p[1])
}

pub(crate) mod disk;
mod range;
pub(crate) use range::pull_shards;
mod sampling;

impl GraphPartitionShard {
    /// Address [owned rows | distinct remote rows] without copying weights.
    /// The ordering of neighbors, including parallel edges, is unchanged.
    pub(crate) fn compact_neighbors(
        &self,
        neighbors: &[u32],
    ) -> Result<(tg_core::WorkspaceBuffer<u32>, tg_core::ResultBuffer<u32>)> {
        let shard = self;
        let start = shard.start_node;
        let m = shard.num_local_nodes;
        let local = start..start + m;
        let ws = tg_core::Workspace::local();
        let mut indices = ws.with_capacity(neighbors.len())?;
        for &id in neighbors {
            if id as usize >= shard.global_num_nodes {
                return Err(Error::InvalidArgument(
                    "forward destination out of range".into(),
                ));
            }
            if !local.contains(&(id as usize)) {
                indices.push(id)?;
            }
        }
        // Use the final index allocation as sorting workspace during setup.
        indices.sort_unstable();
        indices.dedup();
        let destinations = ws.copy(&indices)?.into_result()?;
        indices.clear();
        for &id in neighbors {
            let slot = if local.contains(&(id as usize)) {
                id as usize - start
            } else {
                m + destinations
                    .binary_search(&id)
                    .map_err(|_| Error::InvalidArgument("missing destination slot".into()))?
            };
            indices.push(slot as u32)?;
        }
        Ok((indices, destinations))
    }

    pub(crate) fn data_bytes(&self) -> usize {
        let sizes = [
            size_of_val(self.out_indptr.as_slice()),
            size_of_val(self.out_indices.as_slice()),
            size_of_val(self.out_weights.as_slice()),
            size_of_val(self.local_out_weight_sums.as_slice()),
            size_of_val(self.in_indptr.as_slice()),
            size_of_val(self.in_local_or_mirror_srcs.as_slice()),
            size_of_val(self.in_raw_weights.as_slice()),
            size_of_val(self.in_norm_weights.as_slice()),
            size_of_val(self.mirror_gids.as_slice()),
        ];
        sizes.into_iter().fold(0, usize::saturating_add)
    }

    /// Compare only on a retry. Do not allocate or replace any live device cache.
    pub(crate) fn same_partition(&self, other: &Self) -> bool {
        let equal = |a: &[f32], b: &[f32]| {
            bytemuck::cast_slice::<f32, u32>(a) == bytemuck::cast_slice::<f32, u32>(b)
        };
        self.snapshot == other.snapshot
            && self.rank == other.rank
            && self.world_size == other.world_size
            && self.global_num_nodes == other.global_num_nodes
            && self.start_node == other.start_node
            && self.num_local_nodes == other.num_local_nodes
            && self.out_indptr == other.out_indptr
            && self.out_indices == other.out_indices
            && equal(&self.out_weights, &other.out_weights)
            && equal(&self.local_out_weight_sums, &other.local_out_weight_sums)
            && self.in_indptr == other.in_indptr
            && self.in_local_or_mirror_srcs == other.in_local_or_mirror_srcs
            && equal(&self.in_raw_weights, &other.in_raw_weights)
            && equal(&self.in_norm_weights, &other.in_norm_weights)
            && self.mirror_gids == other.mirror_gids
    }

    /// Validate all bounds used for unchecked-by-protocol kernel indexing.
    pub(crate) fn validate_shape(&self) -> Result<()> {
        let n = self.global_num_nodes;
        let world = self.world_size;
        let m = self.num_local_nodes;
        if world == 0 || self.rank >= world || n > u32::MAX as usize {
            return Err(Error::InvalidArgument("bad partition domain".into()));
        }
        let width = n.div_ceil(world);
        if self.start_node != width.saturating_mul(self.rank).min(n)
            || m != width.min(n - self.start_node)
            || self.local_out_weight_sums.len() != m
            || !valid_ptr(&self.out_indptr, m, self.out_indices.len())
            || !valid_ptr(&self.in_indptr, m, self.in_local_or_mirror_srcs.len())
            || self.in_raw_weights.len() != self.in_local_or_mirror_srcs.len()
            || self.in_norm_weights.len() != self.in_local_or_mirror_srcs.len()
            || self.out_weights.len() != self.out_indices.len()
            || self
                .in_local_or_mirror_srcs
                .iter()
                .any(|&id| id as usize >= m + self.mirror_gids.len())
        {
            return Err(Error::InvalidArgument("invalid partition shape".into()));
        }

        if self.out_indices.iter().any(|&id| id as usize >= n)
            || self.mirror_gids.len() > n - m
            || self.mirror_gids.iter().any(|&id| {
                id as usize >= n || (self.start_node..self.start_node + m).contains(&(id as usize))
            })
        {
            return Err(Error::InvalidArgument("invalid partition vertex".into()));
        }
        Ok(())
    }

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

    pub(crate) fn bind_device(
        &self,
        engine: &Engine,
        op: tg_backend::ShardOp,
    ) -> Result<Option<Device>> {
        self.device_cache
            .bind(engine, op, self.edge_work_estimate(), |plugin| {
                plugin.upload_partition_shard(&self.as_view())
            })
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
        range::build(graph, world_size, tg_core::process_budget())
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
        while rows > 1 && !w.is_multiple_of(rows) {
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

/// Read one owned range in two bounded scans, with at most one read-ahead.
pub fn load_partition_shard_from_catalog(
    catalog: &DiskGraphCatalog,
    rank: usize,
    world_size: usize,
) -> Result<GraphPartitionShard> {
    disk::Input::Disk(catalog).build(rank, world_size, None)
}

/// Intermediate worker shard state after Stage 1 of 2-stage distributed edge shuffle,
/// awaiting boundary `mirror_out_sums` (`len == mirror_gids.len()`) in Stage 2.
#[derive(Debug, Clone)]
pub struct ShuffleStage1State {
    pub rank: usize,
    pub world_size: usize,
    pub global_num_nodes: usize,
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub out_indptr: Vec<i64>,
    pub out_indices: Vec<u32>,
    pub out_weights: Vec<f32>,
    pub local_out_weight_sums: Vec<f32>,
    pub in_indptr: Vec<i64>,
    pub in_local_or_mirror_srcs: Vec<u32>,
    pub in_raw_weights: Vec<f32>,
    pub mirror_gids: Vec<u32>,
}

/// Build Stage-1 local CSR + unnormalized CSC + sparse `mirror_gids` from shuffled edge buckets
/// (`out_edges` owned by `src in [start_node..end_node)` and `in_edges` owned by `dst in [start_node..end_node)`).
pub fn build_shard_stage1_from_shuffled_edges(
    rank: usize,
    world_size: usize,
    global_num_nodes: usize,
    out_edges: &[(u32, u32, f32)],
    in_edges: &[(u32, u32, f32)],
) -> Result<ShuffleStage1State> {
    if world_size == 0 || rank >= world_size {
        return Err(Error::InvalidArgument(format!(
            "invalid shuffle rank {} for world_size {}",
            rank, world_size
        )));
    }
    let n = global_num_nodes;
    let chunk = if n == 0 {
        1
    } else {
        n.div_ceil(world_size).max(1)
    };
    let start_node = (rank * chunk).min(n);
    let end_node = ((rank + 1) * chunk).min(n);
    let num_local = end_node - start_node;

    let mut out_rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); num_local];
    for &(u, v, w) in out_edges {
        let u_idx = u as usize;
        if u_idx >= n || (v as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "shuffled edge ({}, {}) exceeds global_num_nodes {}",
                u, v, n
            )));
        }
        if !w.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "non-finite shuffled edge weight {} on ({}, {})",
                w, u, v
            )));
        }
        if u_idx >= start_node && u_idx < end_node {
            out_rows[u_idx - start_node].push((v, w));
        }
    }

    let mut out_indptr = Vec::with_capacity(num_local + 1);
    out_indptr.push(0_i64);
    let total_out: usize = out_rows.iter().map(Vec::len).sum();
    let mut out_indices = Vec::with_capacity(total_out);
    let mut out_weights = Vec::with_capacity(total_out);
    let mut local_out_weight_sums = Vec::with_capacity(num_local);

    for mut row in out_rows {
        row.sort_unstable_by_key(|&(dst, _)| dst);
        let mut row_sum = 0.0_f32;
        for (dst, w) in row {
            out_indices.push(dst);
            out_weights.push(w);
            row_sum += w;
        }
        out_indptr.push(out_indices.len() as i64);
        local_out_weight_sums.push(row_sum);
    }

    // Sort incoming edges per owned destination by `(dst, src)` for deterministic CSC layout:
    let mut filtered_in: Vec<(u32, u32, f32)> = in_edges
        .iter()
        .copied()
        .filter(|&(_u, v, _w)| {
            let vi = v as usize;
            vi >= start_node && vi < end_node
        })
        .collect();
    filtered_in.sort_unstable_by_key(|&(u, v, _)| (v, u));

    let mut counts = vec![0_i64; num_local];
    let mut mirror_map: AHashMap<u32, u32> = AHashMap::new();
    let mut mirror_gids: Vec<u32> = Vec::new();
    for &(src_u, dst_v, _) in &filtered_in {
        counts[(dst_v as usize) - start_node] += 1;
        let su = src_u as usize;
        if su < start_node || su >= end_node {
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

    for (src_u, dst_v, raw_w) in filtered_in {
        let local_v = (dst_v as usize) - start_node;
        let pos = write_cursor[local_v] as usize;
        write_cursor[local_v] += 1;
        let su = src_u as usize;
        let mapped_src = if su >= start_node && su < end_node {
            (su - start_node) as u32
        } else {
            (num_local as u32) + mirror_map[&src_u]
        };
        in_local_or_mirror_srcs[pos] = mapped_src;
        in_raw_weights[pos] = raw_w;
    }

    Ok(ShuffleStage1State {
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
        mirror_gids,
    })
}

/// Complete Stage 2 of distributed edge shuffle by normalizing incoming weights using owned
/// `local_out_weight_sums` and sparse boundary `mirror_out_sums` (`len == mirror_gids.len()`).
pub fn finalize_shuffled_shard(
    st: ShuffleStage1State,
    mirror_out_sums: &[f32],
) -> Result<GraphPartitionShard> {
    if mirror_out_sums.len() != st.mirror_gids.len() {
        return Err(Error::InvalidArgument(format!(
            "shuffle finalize mirror_out_sums length {} != mirror_gids {}",
            mirror_out_sums.len(),
            st.mirror_gids.len()
        )));
    }
    let m = st.num_local_nodes;
    let mut in_norm_weights = Vec::with_capacity(st.in_raw_weights.len());
    for (pos, &raw_w) in st.in_raw_weights.iter().enumerate() {
        let mapped = st.in_local_or_mirror_srcs[pos] as usize;
        let out_sum = if mapped < m {
            st.local_out_weight_sums[mapped]
        } else {
            mirror_out_sums[mapped - m]
        };
        in_norm_weights.push(if out_sum > 0.0 { raw_w / out_sum } else { 0.0 });
    }
    Ok(GraphPartitionShard {
        rank: st.rank,
        world_size: st.world_size,
        global_num_nodes: st.global_num_nodes,
        start_node: st.start_node,
        num_local_nodes: st.num_local_nodes,
        out_indptr: st.out_indptr,
        out_indices: st.out_indices,
        out_weights: st.out_weights,
        local_out_weight_sums: st.local_out_weight_sums,
        in_indptr: st.in_indptr,
        in_local_or_mirror_srcs: st.in_local_or_mirror_srcs,
        in_raw_weights: st.in_raw_weights,
        in_norm_weights,
        mirror_gids: st.mirror_gids,
        snapshot: None,
        _resident: None,
        #[cfg(feature = "flight")]
        installation: None,
        device_cache: Default::default(),
    })
}

/// Bind one remote handle and read the same snapshot on both passes.
pub fn load_partition_shard_from_uri(
    uri: &str,
    rank: usize,
    world_size: usize,
) -> Result<GraphPartitionShard> {
    let source = RemoteGraphAr::open(uri)?;
    disk::Input::Object(&source).build(rank, world_size, None)
}
