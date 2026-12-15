//! Zero-GPU-dependency worker shard compute contract ([`ShardComputePlugin`]) for persistent VRAM
//! shard caching and distributed superstep GPU execution inside `tg-distributed` workers.
//!
//! Keeps `tg-distributed` 100% pure-CPU in default `cargo build` while allowing `tg-analytics-gpu`
//! (`--features gpu`) to register physical GPU shard executors into [`crate::BackendRegistry`].

use std::any::Any;
use std::sync::Arc;

use tg_core::{EntityTileShard, Error, Result};

use crate::programmable::PropagateSpec;

/// Type-erased device-resident shard handle cached per `job_id` inside distributed workers.
pub type OpaqueDeviceShard = Arc<dyn Any + Send + Sync>;

/// Borrowed view of a worker's `1/P` partitioned CSR + incoming CSC shard.
pub struct PartitionShardView<'a> {
    pub global_num_nodes: usize,
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub out_indptr: &'a [i64],
    pub out_indices: &'a [u32],
    pub out_weights: &'a [f32],
    pub local_out_weight_sums: &'a [f32],
    pub in_indptr: &'a [i64],
    pub in_local_or_mirror_srcs: &'a [u32],
    pub in_raw_weights: &'a [f32],
    pub in_norm_weights: &'a [f32],
    pub mirror_gids: &'a [u32],
}

/// Borrowed view of a worker's symmetrized undirected & modularity CSR shard.
pub struct SymShardView<'a> {
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub sym_indptr: &'a [usize],
    pub sym_indices: &'a [u32],
    pub sym_weights: &'a [f32],
    pub simple_deg: &'a [u32],
    pub mod_indptr: &'a [usize],
    pub mod_indices: &'a [u32],
    pub mod_weights: &'a [f64],
    pub mod_self_loops: &'a [f64],
    pub mod_node_strengths: &'a [f64],
    pub mod_local_total_weight: f64,
}

/// Borrowed view of a worker's Degree-Ordered DAG shard for 2-phase distributed triangle counting.
pub struct DagShardView<'a> {
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub dag_indptr: &'a [usize],
    pub dag_indices: &'a [u32],
    pub mirror_vids: &'a [u32],
}

/// Borrowed view of a worker's bipartite node-entity shard for distributed `implicit_ppr`.
pub struct BipartiteShardView<'a> {
    pub tile: &'a EntityTileShard,
    pub idf_weights: &'a [f32],
    pub seed_slice: &'a [f32],
}

/// Iterative pull-SpMV equation selector shared across PageRank, PPR, Eigenvector, Katz, and HITS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardPullMode {
    PageRank,
    Eigenvector,
    Katz,
}

/// Worker-local output of one pull-SpMV superstep.
#[derive(Debug)]
pub struct ShardPullOutput {
    pub next_owned: Vec<f32>,
    pub local_l1_diff: f64,
    pub local_l2_sq: f64,
    pub local_dangling_sum: f64,
}

/// Pluggable physical-GPU executor for `1/P`-partitioned distributed graph analytics supersteps.
pub trait ShardComputePlugin: Send + Sync + 'static {
    /// Registered backend identifier (`"wgpu"` or `"cuda"`).
    fn name(&self) -> &str;

    /// Probe physical device availability right now (must reject CPU software adapters).
    fn check_available(&self) -> std::result::Result<(), String>;

    /// Upload a `1/P` partition shard (outgoing CSR + incoming CSC + super-hub lists) into VRAM once.
    fn upload_partition_shard(&self, shard: &PartitionShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Upload a symmetrized undirected + modularity shard into VRAM once.
    fn upload_sym_shard(&self, sym: &SymShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Upload a Degree-Ordered DAG shard into VRAM once.
    fn upload_dag_shard(&self, dag: &DagShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Upload a bipartite node-entity shard (and its transposed entity CSR) into VRAM once.
    fn upload_bipartite_shard(&self, bsh: &BipartiteShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Execute one Pull-CSC SpMV superstep (`pagerank`, `ppr`, `eigenvector`, `katz`, `hits` auth).
    #[allow(clippy::too_many_arguments)]
    fn pull_step(
        &self,
        handle: &OpaqueDeviceShard,
        mode: ShardPullMode,
        alpha: f32,
        beta_base: f32,
        owned_values: &[f32],
        mirror_values: &[f32],
        owned_teleport: Option<&[f32]>,
    ) -> Result<ShardPullOutput>;

    /// Execute one Forward-CSR SpMV superstep (`hits` hub update `h = A * auth`).
    fn forward_spmv_step(
        &self,
        handle: &OpaqueDeviceShard,
        auth_vec: &[f32],
    ) -> Result<(Vec<f32>, f64)>;

    /// Compute normalized out-degree or weighted strength centrality on owned vertices.
    fn degree_shard(
        &self,
        handle: &OpaqueDeviceShard,
        weighted: bool,
        global_n: usize,
    ) -> Result<Vec<f32>>;

    /// Relax outgoing edges for `wcc` min-label propagation, returning `(vid, candidate_min_label)`.
    fn wcc_relax(
        &self,
        handle: &OpaqueDeviceShard,
        global_labels: &[u32],
    ) -> Result<Vec<(u32, u32)>>;

    /// Expand owned `bfs` frontier vertices by one hop, returning sorted deduplicated neighbor GIDs.
    fn bfs_expand(
        &self,
        handle: &OpaqueDeviceShard,
        cur_depth: u32,
        owned_frontier: &[u32],
    ) -> Result<Vec<u32>>;

    /// Relax outgoing edges from active owned `(gid, dist)` vertices for `sssp`.
    fn sssp_relax(
        &self,
        handle: &OpaqueDeviceShard,
        active_owned: &[(u32, f32)],
    ) -> Result<Vec<(u32, f32)>>;

    /// Execute one Montresor parallel $h$-index `k_core` coreness superstep on owned vertices.
    fn kcore_hindex_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        global_core: &[u32],
    ) -> Result<(Vec<u32>, u64)>;

    /// Execute one synchronous weighted `lpa` voting superstep on owned vertices.
    fn lpa_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        iter: u32,
        cur_labels: &[u32],
    ) -> Result<(Vec<u32>, u64)>;

    /// Compute worker-local Newman-Girvan modularity accumulators `(internal_w, tot_strength, total_w)`.
    fn modularity_shard(
        &self,
        sym_handle: &OpaqueDeviceShard,
        num_comm: usize,
        comm_labels: &[u32],
    ) -> Result<(Vec<f64>, Vec<f64>, f64)>;

    /// Count triangles across owned Degree-Ordered DAG wedges using 1-hop `mirror_dag_*` rows.
    fn triangles_shard(
        &self,
        dag_handle: &OpaqueDeviceShard,
        global_num_nodes: usize,
        mirror_dag_indptr: &[usize],
        mirror_dag_indices: &[u32],
    ) -> Result<(u64, Vec<(u32, u64)>)>;

    /// Execute `implicit_ppr` `Node -> Entity` scatter step over VRAM-cached transposed entity CSR.
    fn bipartite_scatter(
        &self,
        bip_handle: &OpaqueDeviceShard,
        cur_x_owned: &[f32],
    ) -> Result<(Vec<f32>, f32)>;

    /// Execute `implicit_ppr` `Entity -> Node` gather step over VRAM-cached node-entity CSR.
    fn bipartite_gather(
        &self,
        bip_handle: &OpaqueDeviceShard,
        restart_coeff: f32,
        alpha: f32,
        cur_x_owned: &[f32],
        z_scaled: &[f32],
    ) -> Result<(Vec<f32>, f32)>;

    /// Execute one programmable `propagate` superstep over a VRAM-cached worker shard.
    #[allow(clippy::too_many_arguments)]
    fn propagate_step(
        &self,
        handle: &OpaqueDeviceShard,
        spec: &PropagateSpec,
        iter: u32,
        global_states: &[f32],
        global_out_degs: &[u32],
        global_in_degs: &[u32],
        global_out_wsums: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        let _ = (
            handle,
            spec,
            iter,
            global_states,
            global_out_degs,
            global_in_degs,
            global_out_wsums,
        );
        Err(Error::BackendUnsupported {
            backend: self.name().to_string(),
            algorithm: "propagate".to_string(),
            reason: "distributed GPU shard propagate_step is not implemented on this plugin".into(),
        })
    }
}
