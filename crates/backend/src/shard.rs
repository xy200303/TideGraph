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

/// Only the adjacency selected for this job. All input columns share one
/// index domain. Shared jobs use global rows and a nonzero owner start,
/// Flight jobs address owned rows followed by their remote neighbors.
/// Degree and weight sum slices are empty for statistics unused by the rules.
/// The state domain is `spec.init_state.len() / spec.channels`.
pub struct PropagationShardView<'a> {
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub indptr: &'a [i64],
    pub indices: &'a [u32],
    pub weights: &'a [f32],
    pub out_degrees: &'a [u32],
    pub in_degrees: &'a [u32],
    pub out_weight_sums: &'a [f32],
    pub spec: &'a PropagateSpec,
}

/// Both index columns address [owned rows | unique remote mirrors].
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
    pub num_slots: usize,
    pub weighted: bool,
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

    /// Bind HITS, BFS and SSSP with outgoing CSR destination slots into [owned | mirrors].
    /// `out_mirror_gids` lists remote destinations in strictly increasing order.
    /// Each slot must resolve to the original global ID at that CSR position.
    /// The resulting handle is private to this job, never a general CSR handle.
    fn upload_compact_shard(
        &self,
        shard: &PartitionShardView<'_>,
        out_slots: &[u32],
        out_mirror_gids: &[u32],
    ) -> Result<OpaqueDeviceShard>;

    /// Upload a symmetrized undirected + modularity shard into VRAM once.
    fn upload_sym_shard(&self, sym: &SymShardView<'_>) -> Result<OpaqueDeviceShard>;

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
        owned: &[f32],
        mirrors: &[f32],
    ) -> Result<(Vec<f32>, f64)>;

    /// Compute normalized out-degree or weighted strength centrality on owned vertices.
    fn degree_shard(
        &self,
        handle: &OpaqueDeviceShard,
        weighted: bool,
        global_n: usize,
    ) -> Result<Vec<f32>>;

    /// Link incoming CSC endpoints into a local forest. The returned parents
    /// address [owned nodes | distinct mirrors], and only decrease slot IDs.
    fn wcc_forest(&self, handle: &OpaqueDeviceShard) -> Result<Vec<u32>>;

    /// Read local row IDs. Output one bit per [owned | remote destination] slot.
    fn bfs_expand(&self, handle: &OpaqueDeviceShard, active: &[u32]) -> Result<Vec<u32>>;

    /// Relax local rows with their packed active distances. Output the
    /// minimum candidate per compact slot, infinity for untouched slots.
    fn sssp_relax(
        &self,
        handle: &OpaqueDeviceShard,
        active: &[u32],
        costs: &[f32],
    ) -> Result<Vec<f32>>;

    /// Execute one Montresor parallel $h$-index `k_core` coreness superstep on owned vertices.
    fn kcore_hindex_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        slot_core: &[u32],
    ) -> Result<(Vec<u32>, u64)>;

    /// Execute one synchronous weighted `lpa` voting superstep on owned vertices.
    fn lpa_step(
        &self,
        sym_handle: &OpaqueDeviceShard,
        iter: u32,
        cur_labels: &[u32],
    ) -> Result<(Vec<u32>, u64)>;

    /// Internal off-diagonal weight for the local rows. Self loops stay on the host.
    fn modularity_shard(&self, sym_handle: &OpaqueDeviceShard, comm_labels: &[u32]) -> Result<f64>;

    /// One bounded intersection stream per job. Row IDs are compact worker
    /// slots. No global node count or device-resident replica is required.
    fn triangle_batches(
        &self,
        slots: usize,
        edges: usize,
        largest_row: usize,
    ) -> Result<Box<dyn crate::triangles::Intersection>>;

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

    /// Bind immutable columns and topology once per job and direction.
    fn upload_propagation_shard(
        &self,
        _view: &PropagationShardView<'_>,
    ) -> Result<OpaqueDeviceShard> {
        Err(Error::BackendUnsupported {
            backend: self.name().to_string(),
            algorithm: "propagate".into(),
            reason: "missing propagation shard upload".into(),
        })
    }

    /// Execute one superstep with the same state index domain as the uploaded job.
    fn propagate_step(
        &self,
        _handle: &OpaqueDeviceShard,
        _iter: u32,
        _states: &[f32],
    ) -> Result<(Vec<f32>, f64)> {
        Err(Error::BackendUnsupported {
            backend: self.name().to_string(),
            algorithm: "propagate".to_string(),
            reason: "distributed GPU shard propagate_step is not implemented on this plugin".into(),
        })
    }
}
