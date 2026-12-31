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

/// The worker binds one operation before allocating or uploading a shard.
/// Pull is the shared incoming-edge primitive used by rank and spectral methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardOp {
    Pull,
    Hits,
    Degree,
    Wcc,
    Bfs,
    Sssp,
    KCore,
    Lpa,
    Triangles,
    ImplicitPpr,
    Propagate,
}

// The same signature declares a registration slot and its checked call.
// A platform can register just one layout uploader and its own operations.
macro_rules! shard_entries {
    ($($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $out:ty;)+) => {
        #[derive(Default)]
        #[allow(clippy::type_complexity)]
        pub struct ShardKernels {
            $($(#[$doc])* pub $name: Option<fn($($ty),*) -> $out>,)+
        }

        pub trait ShardComputePlugin: Send + Sync + 'static {
            fn name(&self) -> &str;
            fn check_available(&self) -> std::result::Result<(), String>;
            /// Function pointers must stay fixed for the registration lifetime.
            fn kernels(&self) -> &ShardKernels;

            $(
                $(#[$doc])*
                #[allow(clippy::too_many_arguments)]
                fn $name(&self, $($arg: $ty),*) -> $out {
                    let run = self.kernels().$name.ok_or_else(|| Error::BackendUnsupported {
                        backend: self.name().into(),
                        algorithm: stringify!($name).into(),
                        reason: "worker kernel not registered".into(),
                    })?;
                    run($($arg),*)
                }
            )+
        }
    };
}

shard_entries! {
    /// Upload a `1/P` partition shard (outgoing CSR + incoming CSC + super-hub lists) into VRAM once.
    fn upload_partition_shard(shard: &PartitionShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Bind HITS, BFS and SSSP with outgoing CSR destination slots into [owned | mirrors].
    /// `out_mirror_gids` lists remote destinations in strictly increasing order.
    /// Each slot must resolve to the original global ID at that CSR position.
    /// The resulting handle is private to this job, never a general CSR handle.
    fn upload_compact_shard(
        shard: &PartitionShardView<'_>,
        out_slots: &[u32],
        out_mirror_gids: &[u32],
    ) -> Result<OpaqueDeviceShard>;

    /// Upload a symmetrized undirected + modularity shard into VRAM once.
    fn upload_sym_shard(sym: &SymShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Upload a bipartite node-entity shard (and its transposed entity CSR) into VRAM once.
    fn upload_bipartite_shard(bsh: &BipartiteShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Execute one Pull-CSC SpMV superstep (`pagerank`, `ppr`, `eigenvector`, `katz`, `hits` auth).
    fn pull_step(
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
        handle: &OpaqueDeviceShard,
        owned: &[f32],
        mirrors: &[f32],
    ) -> Result<(Vec<f32>, f64)>;

    /// Compute normalized out-degree or weighted strength centrality on owned vertices.
    fn degree_shard(
        handle: &OpaqueDeviceShard,
        weighted: bool,
        global_n: usize,
    ) -> Result<Vec<f32>>;

    /// Link incoming CSC endpoints into a local forest. The returned parents
    /// address [owned nodes | distinct mirrors], and only decrease slot IDs.
    fn wcc_forest(handle: &OpaqueDeviceShard) -> Result<Vec<u32>>;

    /// Read local row IDs. Output one bit per [owned | remote destination] slot.
    fn bfs_expand(handle: &OpaqueDeviceShard, active: &[u32]) -> Result<Vec<u32>>;

    /// Relax local rows with their packed active distances. Output the
    /// minimum candidate per compact slot, infinity for untouched slots.
    fn sssp_relax(
        handle: &OpaqueDeviceShard,
        active: &[u32],
        costs: &[f32],
    ) -> Result<Vec<f32>>;

    /// Execute one Montresor parallel $h$-index `k_core` coreness superstep on owned vertices.
    fn kcore_hindex_step(
        sym_handle: &OpaqueDeviceShard,
        slot_core: &[u32],
    ) -> Result<(Vec<u32>, u64)>;

    /// Execute one synchronous weighted `lpa` voting superstep on owned vertices.
    fn lpa_step(
        sym_handle: &OpaqueDeviceShard,
        iter: u32,
        cur_labels: &[u32],
    ) -> Result<(Vec<u32>, u64)>;

    /// Internal off-diagonal weight for the local rows. Self loops stay on the host.
    fn modularity_shard(sym_handle: &OpaqueDeviceShard, comm_labels: &[u32]) -> Result<f64>;

    /// One bounded intersection stream per job. Row IDs are compact worker
    /// slots. No global node count or device-resident replica is required.
    fn triangle_batches(
        slots: usize,
        edges: usize,
        largest_row: usize,
    ) -> Result<Box<dyn crate::triangles::Intersection>>;

    /// Execute `implicit_ppr` `Node -> Entity` scatter step over VRAM-cached transposed entity CSR.
    fn bipartite_scatter(
        bip_handle: &OpaqueDeviceShard,
        cur_x_owned: &[f32],
    ) -> Result<(Vec<f32>, f32)>;

    /// Execute `implicit_ppr` `Entity -> Node` gather step over VRAM-cached node-entity CSR.
    fn bipartite_gather(
        bip_handle: &OpaqueDeviceShard,
        restart_coeff: f32,
        alpha: f32,
        cur_x_owned: &[f32],
        z_scaled: &[f32],
    ) -> Result<(Vec<f32>, f32)>;

    /// Bind immutable columns and topology once per job and direction.
    fn upload_propagation_shard(view: &PropagationShardView<'_>) -> Result<OpaqueDeviceShard>;

    /// Execute one superstep with the same state index domain as the uploaded job.
    fn propagate_step(handle: &OpaqueDeviceShard, iter: u32, states: &[f32]) -> Result<(Vec<f32>, f64)>;
}

impl ShardKernels {
    pub fn supports(&self, op: ShardOp) -> bool {
        match op {
            ShardOp::Pull => self.upload_partition_shard.is_some() && self.pull_step.is_some(),
            ShardOp::Hits => {
                self.upload_compact_shard.is_some()
                    && self.pull_step.is_some()
                    && self.forward_spmv_step.is_some()
            }
            ShardOp::Degree => self.upload_partition_shard.is_some() && self.degree_shard.is_some(),
            ShardOp::Wcc => self.upload_partition_shard.is_some() && self.wcc_forest.is_some(),
            ShardOp::Bfs => self.upload_compact_shard.is_some() && self.bfs_expand.is_some(),
            ShardOp::Sssp => self.upload_compact_shard.is_some() && self.sssp_relax.is_some(),
            ShardOp::KCore => self.upload_sym_shard.is_some() && self.kcore_hindex_step.is_some(),
            ShardOp::Lpa => {
                self.upload_sym_shard.is_some()
                    && self.lpa_step.is_some()
                    && self.modularity_shard.is_some()
            }
            ShardOp::Triangles => self.triangle_batches.is_some(),
            ShardOp::ImplicitPpr => {
                self.upload_bipartite_shard.is_some()
                    && self.bipartite_scatter.is_some()
                    && self.bipartite_gather.is_some()
            }
            ShardOp::Propagate => {
                self.upload_propagation_shard.is_some() && self.propagate_step.is_some()
            }
        }
    }
}
