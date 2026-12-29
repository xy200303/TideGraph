//! Pluggable distributed cluster plugin ([`DistributedClusterPlugin`] & [`ClusterHandle`])
//! registered once in [`tg_backend::BackendRegistry`] for analytics and construction.
//!
//! 1. [`connect_cluster`] and [`connect_cluster_with_options`] connect to `tidegraphd`
//!    or [`crate::WorkerServer`] over persistent Arrow Flight `DoExchange` streams.
//!    Workers can load GraphAr or IPC shards directly from local storage.
//! 2. [`register_inproc_cluster`] runs local partitions over shared memory.
//!    Shared Top-K workers borrow inputs and write disjoint source ranges.

mod bipartite;
mod coordinator;
mod neighbors;
mod paths;
mod propagate;
mod topk;
mod triangles;
mod wcc;
use bytes::Bytes;
use coordinator::RemoteJobGuard;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use rayon::prelude::*;
use tg_backend::DistributedFeatureBuilder;
use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendPlugins, BackendRegistration, BackendTier,
    CommunityResult, EdgeKernelSpec, Engine, HitsResult, ImplicitPprResult, NodeFeatureTable,
    PageRankResult, PropagateResult, PropagateSpec, QualityObjective, Support, TriangleResult,
    compact_labels_inplace,
};
use tg_core::{
    ContextSubgraphOpts, ContextSubgraphResult, CsrGraph, Error, Result, context_subgraph_csr,
};
use tg_model::{BackingKind, FeatureView, GraphView};
use tg_runtime::ensure_builtin_backends;

use crate::ops::{
    LocalSymShard, build_coarsened_leiden_shards, execute_build_custom_kernel_tile,
    execute_leiden_coarsen_shard, execute_leiden_intra_wcc_shard, execute_leiden_move_shard,
    execute_leiden_quality_shard, execute_shard_neighbors,
};
use crate::partitioner::disk;
use crate::partitioner::{
    GraphPartitionShard, build_shard_stage1_from_shuffled_edges, finalize_shuffled_shard,
    load_partition_shard_from_uri,
};
use crate::protocol::mount;
use crate::protocol::{
    OP_BUILD_KERNEL_TILE, OP_DEGREE_SHARD, OP_INSTALL_LEIDEN_LEVEL, OP_LEIDEN_COARSEN_SHARD,
    OP_LEIDEN_INTRA_WCC, OP_LEIDEN_MOVE_SHARD, OP_LEIDEN_QUALITY_SHARD, OP_PING,
    OP_SHARD_NEIGHBORS, OP_SHUFFLE_FINALIZE, OP_SHUFFLE_STAGE1, PeerConnectionPool, ShardMeta,
    execute_degree_shard, normalize_peer_addr,
};
use crate::rank::PullStepMode;
use crate::transport::{
    TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL, TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT,
    TRAFFIC_MODEL_MULTILEVEL_LEIDEN, TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE, TransportStats,
};
use crate::wire::{
    CoarsenedShardPart, DecodedLeidenMoveReq, LeidenLevelShard, LeidenQualityPart,
    ShardVertexNeighborhood, WireReader, decode_csr_tile_wire, decode_f32_vec_payload,
    decode_leiden_coarsen_resp, decode_leiden_quality_resp, decode_shard_neighbors_resp,
    decode_shuffle_stage1_resp, decode_u32_pairs_payload, decode_u32_vec_and_u64,
    encode_build_kernel_tile_req, encode_degree_req, encode_f32_slice_payload,
    encode_leiden_intra_wcc_req, encode_leiden_labels, encode_leiden_level_shard,
    encode_leiden_move_req, encode_shard_neighbors_req, encode_shuffle_stage1_req,
};

// Give independently started controllers distinct job namespaces. The worker
// maps are shared by all authenticated clients, not scoped to one connection.
fn next_job_id() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    use std::sync::LazyLock;
    static IDS: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    IDS.hash_one(SEQUENCE.fetch_add(1, Ordering::Relaxed))
}

// The shard summary lists incoming owners. Undirected projections also
// need the reverse subscriptions, even for a directed input graph.
fn symmetric_peers(
    metas: &[ShardMeta],
    job: u64,
    workers: usize,
    n: usize,
) -> Result<Vec<std::collections::BTreeSet<usize>>> {
    if metas.len() != workers {
        return Err(Error::InvalidArgument("wrong partition count".into()));
    }
    let mut adjacent = vec![std::collections::BTreeSet::new(); workers];
    for (rank, meta) in metas.iter().enumerate() {
        meta.check(job, rank, workers, n)?;
        for &owner in &meta.owners {
            adjacent[rank].insert(owner);
            adjacent[owner].insert(rank);
        }
    }
    Ok(adjacent)
}

/// Fan out blocking peer RPCs or barrier-synchronized in-process worker rounds across `count`
/// peers on scoped OS threads (`std::thread::scope`) rather than the global Rayon compute pool.
/// Keeping socket reads and multi-worker barriers off Rayon prevents thread-pool starvation when
/// in-process `WorkerServer` threads share the same global Rayon pool on `1..=4`-core machines.
pub(crate) fn fanout_peers<T, F>(count: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    fanout_items(0..count, f)
}

fn fanout_items<I: Send, T: Send>(
    items: impl ExactSizeIterator<Item = I>,
    f: impl Fn(I) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let count = items.len();
    if count < 2 {
        return items.map(f).collect();
    }
    thread::scope(|s| {
        let f_ref = &f;
        let handles: Vec<_> = items.map(|item| s.spawn(move || f_ref(item))).collect();
        let mut out = Vec::with_capacity(count);
        for h in handles {
            let item = h
                .join()
                .map_err(|_| Error::Internal("distributed peer fanout thread panicked".into()))??;
            out.push(item);
        }
        Ok(out)
    })
}

#[derive(Clone)]
enum ClusterMode {
    InProc {
        world_size: usize,
        local_engine: Engine,
    },
    TcpPeers {
        pool: Arc<PeerConnectionPool>,
    },
}

/// Configuration options for connecting to a TCP `tidegraphd` worker cluster.
#[derive(Clone)]
pub struct ClusterOptions {
    /// Worker TCP endpoints (`"host:port"` or `"tcp://host:port"`).
    pub peers: Vec<String>,
    /// Backend registry name (defaults to `"distributed"`).
    pub name: Option<String>,
    /// Optional cluster worker join token; falls back to `TIDEGRAPH_JOIN_TOKEN` env var when `None`.
    pub auth_token: Option<String>,
    /// Private content-addressed job directories under this root hold Arrow IPC checkpoints.
    pub checkpoint_dir: Option<PathBuf>,
    /// Controller root for direct worker reads or new Top-K stages.
    /// Workers grant read and write access independently. None sends owned shards.
    /// When set, errors do not change the installation plan.
    pub shared_root: Option<PathBuf>,
    /// Superstep interval between atomic checkpoints when `checkpoint_dir` is configured (default `10`).
    pub checkpoint_interval: u32,
}

impl std::fmt::Debug for ClusterOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterOptions")
            .field("peer_count", &self.peers.len())
            .field("explicit_token", &self.auth_token.is_some())
            .field("checkpoint_enabled", &self.checkpoint_dir.is_some())
            .field("shared_storage", &self.shared_root.is_some())
            .field("checkpoint_interval", &self.checkpoint_interval)
            .finish_non_exhaustive()
    }
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            peers: Vec::new(),
            name: None,
            auth_token: None,
            checkpoint_dir: None,
            shared_root: None,
            checkpoint_interval: 10,
        }
    }
}

/// Active handle to a registered `tg-distributed` cluster plugin.
#[derive(Clone)]
pub struct ClusterHandle {
    registration: BackendRegistration,
    plugin: Arc<DistributedClusterPlugin>,
}

impl std::fmt::Debug for ClusterHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterHandle")
            .field("name", &self.plugin.name)
            .field("world_size", &self.world_size())
            .finish()
    }
}

impl ClusterHandle {
    fn publish(
        plugin: Arc<DistributedClusterPlugin>,
        expected: Option<&BackendRegistration>,
    ) -> Result<Self> {
        let group = BackendPlugins::analytics(plugin.clone());
        let registry = tg_backend::global_registry();
        let registration = match expected {
            None => registry.register(group)?,
            Some(previous) => registry.replace(previous, group)?,
        };
        Ok(Self {
            plugin,
            registration,
        })
    }

    pub fn registration(&self) -> &BackendRegistration {
        &self.registration
    }

    /// Remove only this installation. A stale handle cannot remove its successor.
    pub fn unregister(&self) -> bool {
        tg_backend::unregister_plugin(&self.registration)
    }

    /// Publish the new owner set only if this handle is still current.
    pub fn replace_inproc(&self, world_size: usize, local_engine: Engine) -> Result<Self> {
        inproc(
            world_size,
            Some(self.name()),
            local_engine,
            Some(&self.registration),
        )
    }

    pub fn replace_peers(&self, mut opts: ClusterOptions) -> Result<Self> {
        if opts.name.is_none() {
            opts.name = Some(self.name().into());
        }
        connect(opts, Some(&self.registration))
    }

    /// Registered backend name (e.g. `"distributed"`).
    pub fn name(&self) -> &str {
        &self.plugin.name
    }

    /// Return [`Engine::Named`] selecting this cluster.
    pub fn engine(&self) -> Engine {
        Engine::named(&self.plugin.name)
    }

    /// Number of workers in this cluster.
    pub fn world_size(&self) -> usize {
        self.plugin.world_size()
    }

    /// Peer TCP addresses (empty for `inproc` clusters).
    pub fn peers(&self) -> &[String] {
        match &self.plugin.mode {
            ClusterMode::InProc { .. } => &[],
            ClusterMode::TcpPeers { pool } => pool.peers(),
        }
    }

    /// Verify connectivity (and token authentication, if configured) to every worker.
    pub fn ping_all(&self) -> Result<()> {
        self.plugin.probe()
    }

    /// Logical Top-K payloads on this cluster. See stats() for retries and framing.
    pub fn top_k_stats(&self) -> crate::TopKStats {
        *self
            .plugin
            .top_k_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Cumulative pull counters. Logical boundary bytes also count shared-memory reads.
    pub fn pull_stats(&self) -> crate::PullStats {
        *self
            .plugin
            .pull_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Cumulative partition sizes and logical payload on successful WCC jobs.
    pub fn wcc_stats(&self) -> crate::WccStats {
        *self
            .plugin
            .wcc_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Cumulative unthrottled byte and message telemetry across jobs run on this cluster handle.
    pub fn stats(&self) -> TransportStats {
        self.plugin.stats()
    }

    /// Peer releases without an acknowledgement. A lost response does
    /// not prove that the worker still holds the partition.
    pub fn release_failures(&self) -> u64 {
        self.plugin.release_failures.load(Ordering::Relaxed)
    }

    /// Partition raw unpartitioned edges `(src, dst, weight)` across workers via 2-stage
    /// distributed owner shuffle (`TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE`) and execute Pull PageRank
    /// without constructing a single-machine `CsrGraph`.
    pub fn pagerank_shuffled_edges(
        &self,
        num_nodes: usize,
        edges: &[(u32, u32, f32)],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        self.plugin
            .pagerank_on_shuffled_edges(num_nodes, edges, alpha, max_iters, tol_l1)
    }

    /// Run Pull PageRank from an immutable GraphAr dataset. Flight workers
    /// require an exact authorized object URI. Each worker scans the input
    /// twice and keeps only its own CSR, CSC and remote source mapping.
    pub fn pagerank_graphar_uri(
        &self,
        uri: &str,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        self.plugin
            .pagerank_on_graphar_uri(uri, alpha, max_iters, tol_l1)
    }

    /// Extract a `hops`-hop local induced subgraph across partitioned shards by contacting ONLY
    /// workers owning active frontier vertices (`TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT`).
    pub fn distributed_subgraph(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        hops: usize,
    ) -> Result<CsrGraph> {
        self.plugin.distributed_subgraph(g, seeds, hops)
    }

    /// Extract a hub-damped, budget-bounded `ContextSubgraph` across partitioned shards by
    /// pushing local PPR mass only across active frontier owners (`TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT`).
    pub fn distributed_context_subgraph(
        &self,
        g: &GraphView<'_>,
        opts: &ContextSubgraphOpts,
    ) -> Result<ContextSubgraphResult> {
        self.plugin.distributed_context_subgraph(g, opts)
    }
}

/// Connect to a list of single-process `tidegraphd` TCP worker endpoints and register the cluster
/// into [`tg_backend::BackendRegistry`] under `name` (defaults to `"distributed"`).
pub fn connect_cluster(peers: Vec<String>, name: Option<&str>) -> Result<ClusterHandle> {
    connect_cluster_with_options(ClusterOptions {
        peers,
        name: name.map(str::to_owned),
        ..ClusterOptions::default()
    })
}

/// Connect to a TCP `tidegraphd` cluster with explicit [`ClusterOptions`] (auth token, checkpoints, custom name).
pub fn connect_cluster_with_options(opts: ClusterOptions) -> Result<ClusterHandle> {
    connect(opts, None)
}

fn connect(opts: ClusterOptions, expected: Option<&BackendRegistration>) -> Result<ClusterHandle> {
    ensure_builtin_backends()?;
    if opts.peers.is_empty() {
        return Err(Error::InvalidArgument(
            "connect_cluster requires at least one worker host:port".into(),
        ));
    }
    let clean_peers = opts
        .peers
        .iter()
        .map(|p| normalize_peer_addr(p).map(str::to_owned))
        .collect::<Result<Vec<_>>>()?;

    let resolved_token = opts.auth_token.or_else(|| {
        std::env::var("TIDEGRAPH_JOIN_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });

    let backend_name = opts
        .name
        .as_deref()
        .unwrap_or("distributed")
        .trim()
        .to_ascii_lowercase();
    let pool = Arc::new(PeerConnectionPool::new(clean_peers, resolved_token)?);
    let plugin = Arc::new(DistributedClusterPlugin {
        name: backend_name,
        mode: ClusterMode::TcpPeers { pool },
        shared_root: opts
            .shared_root
            .as_deref()
            .map(mount::directory)
            .transpose()?,
        checkpoint_dir: opts.checkpoint_dir,
        checkpoint_interval: opts.checkpoint_interval.max(1),
        tx_bytes: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
        messages_sent: AtomicU64::new(0),
        release_failures: AtomicU64::new(0),
        top_k_stats: Default::default(),
        pull_stats: std::sync::Mutex::default(),
        wcc_stats: std::sync::Mutex::default(),
    });
    ClusterHandle::publish(plugin, expected)
}

/// Register a zero-network in-process distributed cluster of `world_size` virtual workers
/// under `name` (defaults to `"distributed"`), executing each shard on CPU.
pub fn register_inproc_cluster(world_size: usize, name: Option<&str>) -> Result<ClusterHandle> {
    register_inproc_cluster_with_engine(world_size, name, Engine::Cpu)
}

/// Register a zero-network in-process distributed cluster of `world_size` virtual workers
/// under `name` (defaults to `"distributed"`), executing each worker shard
/// on `local_engine` (e.g. [`Engine::Cpu`], [`Engine::Gpu`], [`Engine::GpuWgpu`], or [`Engine::Auto`]).
pub fn register_inproc_cluster_with_engine(
    world_size: usize,
    name: Option<&str>,
    local_engine: Engine,
) -> Result<ClusterHandle> {
    inproc(world_size, name, local_engine, None)
}

fn inproc(
    world_size: usize,
    name: Option<&str>,
    local_engine: Engine,
    expected: Option<&BackendRegistration>,
) -> Result<ClusterHandle> {
    ensure_builtin_backends()?;
    if world_size == 0 {
        return Err(Error::InvalidArgument("world_size must be >= 1".into()));
    }
    let backend_name = name.unwrap_or("distributed").trim().to_ascii_lowercase();
    let plugin = Arc::new(DistributedClusterPlugin {
        name: backend_name,
        mode: ClusterMode::InProc {
            world_size,
            local_engine,
        },
        shared_root: None,
        checkpoint_dir: None,
        checkpoint_interval: 10,
        tx_bytes: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
        messages_sent: AtomicU64::new(0),
        release_failures: AtomicU64::new(0),
        top_k_stats: Default::default(),
        pull_stats: std::sync::Mutex::default(),
        wcc_stats: std::sync::Mutex::default(),
    });
    ClusterHandle::publish(plugin, expected)
}

/// Distributed execution plugin implementing partitioned PIE/BSP graph analytics and distributed
/// similarity graph construction without unidirectional rings or bandwidth rate-limiters.
pub struct DistributedClusterPlugin {
    name: String,
    mode: ClusterMode,
    shared_root: Option<PathBuf>,
    checkpoint_dir: Option<PathBuf>,
    checkpoint_interval: u32,
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    messages_sent: AtomicU64,
    release_failures: AtomicU64,
    top_k_stats: std::sync::Mutex<crate::TopKStats>,
    pull_stats: std::sync::Mutex<crate::PullStats>,
    wcc_stats: std::sync::Mutex<crate::WccStats>,
}

impl DistributedClusterPlugin {
    fn probe(&self) -> Result<()> {
        match &self.mode {
            ClusterMode::InProc { .. } => Ok(()),
            ClusterMode::TcpPeers { pool } => {
                coordinator::controls(pool.len(), |rank| {
                    pool.call(
                        rank,
                        OP_PING,
                        0,
                        Bytes::new(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    Ok(())
                })
                .0
            }
        }
    }

    fn world_size(&self) -> usize {
        match &self.mode {
            ClusterMode::InProc { world_size, .. } => *world_size,
            ClusterMode::TcpPeers { pool } => pool.len(),
        }
    }

    fn stats(&self) -> TransportStats {
        TransportStats {
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
            messages_sent: self.messages_sent.load(Ordering::Relaxed),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_distributed_pull(
        &self,
        g: &GraphView<'_>,
        mode: PullStepMode,
        seeds: Option<&[u32]>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }

        let teleport = seeds
            .map(|ids| crate::rank::Seeds::new(ids, n))
            .transpose()?;

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                crate::rank::inproc(
                    &self.pull_stats,
                    &shards,
                    local_engine,
                    mode,
                    teleport.as_ref(),
                    alpha,
                    beta_param,
                    max_iters,
                    tol,
                )
            }
            ClusterMode::TcpPeers { pool } => self.run_tcp_pull(
                pool,
                g,
                mode,
                teleport.as_ref(),
                alpha,
                beta_param,
                max_iters,
                tol,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tcp_pull(
        &self,
        pool: &PeerConnectionPool,
        g: &GraphView<'_>,
        mode: PullStepMode,
        teleport: Option<&crate::rank::Seeds>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let n = g.num_nodes();
        let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;
        self.run_tcp_pull_installed(
            pool, job_id, &metas, n, mode, teleport, alpha, beta_param, max_iters, tol,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tcp_pull_installed(
        &self,
        pool: &PeerConnectionPool,
        job_id: u64,
        metas: &[ShardMeta],
        n: usize,
        mode: PullStepMode,
        teleport: Option<&crate::rank::Seeds>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        self.rank_job(pool, job_id, metas, n, max_iters, tol)
            .execute_pull(crate::rank::PullSpec {
                mode,
                teleport,
                alpha,
                beta_param,
                checkpoint_dir: self.checkpoint_dir.as_deref(),
                checkpoint_interval: self.checkpoint_interval,
            })
    }

    fn rank_job<'a>(
        &'a self,
        pool: &'a PeerConnectionPool,
        job_id: u64,
        metas: &'a [ShardMeta],
        n: usize,
        max_iters: u32,
        tol: f32,
    ) -> crate::rank::Job<'a> {
        crate::rank::Job {
            pool,
            job_id,
            metas,
            n,
            max_iters,
            tol,
            tx: &self.tx_bytes,
            rx: &self.rx_bytes,
            messages: &self.messages_sent,
            stats: &self.pull_stats,
        }
    }

    fn pagerank_on_shuffled_edges(
        &self,
        num_nodes: usize,
        edges: &[(u32, u32, f32)],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        let _ = TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE;
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        if num_nodes == 0 {
            return Ok(PageRankResult {
                scores: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let world_size = self.world_size();
        let mut out_buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); world_size];
        let mut in_buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); world_size];
        for &(u, v, w) in edges {
            if (u as usize) >= num_nodes || (v as usize) >= num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "shuffled edge ({}, {}) exceeds num_nodes {}",
                    u, v, num_nodes
                )));
            }
            let src_owner = GraphPartitionShard::owner_of(u, num_nodes, world_size);
            let dst_owner = GraphPartitionShard::owner_of(v, num_nodes, world_size);
            out_buckets[src_owner].push((u, v, w));
            in_buckets[dst_owner].push((u, v, w));
        }

        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let stage1s: Vec<_> = (0..*world_size)
                    .into_par_iter()
                    .map(|r| {
                        build_shard_stage1_from_shuffled_edges(
                            r,
                            *world_size,
                            num_nodes,
                            &out_buckets[r],
                            &in_buckets[r],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut global_out_sums = vec![0.0_f32; num_nodes];
                for st in &stage1s {
                    global_out_sums[st.start_node..(st.start_node + st.num_local_nodes)]
                        .copy_from_slice(&st.local_out_weight_sums);
                }
                let shards: Vec<GraphPartitionShard> = stage1s
                    .into_iter()
                    .map(|st| {
                        let mirror_sums: Vec<f32> = st
                            .mirror_gids
                            .iter()
                            .map(|&gid| global_out_sums[gid as usize])
                            .collect();
                        finalize_shuffled_shard(st, &mirror_sums)
                    })
                    .collect::<Result<Vec<_>>>()?;
                crate::rank::inproc(
                    &self.pull_stats,
                    &shards,
                    local_engine,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = next_job_id();
                let _guard = RemoteJobGuard::new(self, pool, job_id);
                // Stage 1: Route per-owner edge buckets to workers
                let stage1_resps: Vec<(usize, Vec<f32>, Vec<u32>)> =
                    fanout_peers(world_size, |r| {
                        let req = encode_shuffle_stage1_req(
                            num_nodes,
                            r,
                            world_size,
                            &out_buckets[r],
                            &in_buckets[r],
                        );
                        let resp = pool.call(
                            r,
                            OP_SHUFFLE_STAGE1,
                            job_id,
                            Bytes::from(req),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_shuffle_stage1_resp(&resp)
                    })?;

                let mut global_out_sums = vec![0.0_f32; num_nodes];
                let mut mirror_lists: Vec<Vec<u32>> = Vec::with_capacity(world_size);
                for (start_node, sums, mirrors) in stage1_resps {
                    global_out_sums[start_node..(start_node + sums.len())].copy_from_slice(&sums);
                    mirror_lists.push(mirrors);
                }

                // Stage 2: Send sparse boundary `mirror_out_sums` ONLY (`O(|V_boundary|)`)
                let metas: Vec<ShardMeta> = fanout_peers(world_size, |r| {
                    let mirror_sums: Vec<f32> = mirror_lists[r]
                        .iter()
                        .map(|&gid| global_out_sums[gid as usize])
                        .collect();
                    let req = encode_f32_slice_payload(&mirror_sums);
                    let resp = pool.call(
                        r,
                        OP_SHUFFLE_FINALIZE,
                        job_id,
                        Bytes::from(req),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    ShardMeta::decode(&resp, job_id, r, world_size)
                })?;

                self.run_tcp_pull_installed(
                    pool,
                    job_id,
                    &metas,
                    num_nodes,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
        }
    }

    fn pagerank_on_graphar_uri(
        &self,
        uri: &str,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let shards = disk::consistent(
                    (0..*world_size)
                        .into_par_iter()
                        .map(|r| load_partition_shard_from_uri(uri, r, *world_size))
                        .collect::<Result<Vec<_>>>()?,
                )?;
                if shards.is_empty() || shards[0].global_num_nodes == 0 {
                    return Ok(PageRankResult {
                        scores: Default::default(),
                        iterations: 0,
                        residual_l1: 0.0,
                    });
                }
                crate::rank::inproc(
                    &self.pull_stats,
                    &shards,
                    local_engine,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = next_job_id();
                let _guard = RemoteJobGuard::new(self, pool, job_id);
                let metas = self.mount_all(
                    pool,
                    job_id,
                    mount::Source::Object {
                        uri: uri.to_owned(),
                    },
                )?;
                let n = metas.first().map_or(0, |m| m.global_num_nodes);
                if n == 0 {
                    return Ok(PageRankResult {
                        scores: Default::default(),
                        iterations: 0,
                        residual_l1: 0.0,
                    });
                }
                self.run_tcp_pull_installed(
                    pool,
                    job_id,
                    &metas,
                    n,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )
            }
        }
    }

    fn distributed_subgraph(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        hops: usize,
    ) -> Result<CsrGraph> {
        let _ = TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT;
        let n = g.num_nodes();
        let directed = g.is_directed();
        if seeds.is_empty() || n == 0 {
            return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), directed);
        }
        let mut visited_set = ahash::AHashSet::<u32>::with_capacity(seeds.len() * 8);
        let mut frontier = Vec::<u32>::new();
        for &s in seeds {
            if (s as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "subgraph seed {} >= num_nodes {}",
                    s, n
                )));
            }
            if visited_set.insert(s) {
                frontier.push(s);
            }
        }

        let world_size = self.world_size();
        let mut row_cache: ahash::AHashMap<u32, Vec<(u32, f32)>> = ahash::AHashMap::new();

        match &self.mode {
            ClusterMode::InProc { .. } => {
                let shards = self.build_inproc_shards(g)?;
                for round in 0..=hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let mut per_worker = vec![Vec::new(); world_size];
                    for &u in &frontier {
                        per_worker[GraphPartitionShard::owner_of(u, n, world_size)].push(u);
                    }
                    let active_ranks: Vec<usize> = (0..world_size)
                        .filter(|&r| !per_worker[r].is_empty())
                        .collect();
                    self.messages_sent
                        .fetch_add(active_ranks.len() as u64, Ordering::Relaxed);
                    let batches: Vec<Vec<ShardVertexNeighborhood>> = active_ranks
                        .par_iter()
                        .map(|&r| execute_shard_neighbors(&shards[r], false, &per_worker[r]))
                        .collect();
                    let mut next_frontier = Vec::new();
                    for rows in batches {
                        for row in rows {
                            if round < hops {
                                for &(v, _) in &row.out_edges {
                                    if visited_set.insert(v) {
                                        next_frontier.push(v);
                                    }
                                }
                            }
                            row_cache.insert(row.vid, row.out_edges);
                        }
                    }
                    frontier = next_frontier;
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;
                for round in 0..=hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let mut per_worker = vec![Vec::new(); world_size];
                    for &u in &frontier {
                        per_worker[GraphPartitionShard::owner_of(u, n, world_size)].push(u);
                    }
                    let active_ranks: Vec<usize> = (0..world_size)
                        .filter(|&r| !per_worker[r].is_empty())
                        .collect();
                    let batches: Vec<Vec<ShardVertexNeighborhood>> =
                        fanout_peers(active_ranks.len(), |idx| {
                            let r = active_ranks[idx];
                            let req = encode_shard_neighbors_req(false, &per_worker[r]);
                            let resp = pool.call(
                                r,
                                OP_SHARD_NEIGHBORS,
                                job_id,
                                Bytes::from(req),
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            decode_shard_neighbors_resp(&resp)
                        })?;
                    let mut next_frontier = Vec::new();
                    for rows in batches {
                        for row in rows {
                            if round < hops {
                                for &(v, _) in &row.out_edges {
                                    if visited_set.insert(v) {
                                        next_frontier.push(v);
                                    }
                                }
                            }
                            row_cache.insert(row.vid, row.out_edges);
                        }
                    }
                    frontier = next_frontier;
                }
            }
        }

        let mut sorted_vids: Vec<u32> = visited_set.into_iter().collect();
        sorted_vids.sort_unstable();
        let g2l: ahash::AHashMap<u32, u32> = sorted_vids
            .iter()
            .enumerate()
            .map(|(idx, &gid)| (gid, idx as u32))
            .collect();
        let sub_n = sorted_vids.len();
        let mut indptr = Vec::with_capacity(sub_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for &gid in &sorted_vids {
            if let Some(edges) = row_cache.get(&gid) {
                let mut local_row: Vec<(u32, f32)> = edges
                    .iter()
                    .filter_map(|&(dst, w)| g2l.get(&dst).map(|&ld| (ld, w)))
                    .collect();
                local_row.sort_unstable_by_key(|&(ld, _)| ld);
                for (ld, w) in local_row {
                    indices.push(ld);
                    weights.push(w);
                }
            }
            indptr.push(indices.len() as i64);
        }
        let names = sorted_vids.iter().map(|&id| id.to_string()).collect();
        CsrGraph::new_with_direction(sub_n, indptr, indices, weights, directed)?
            .with_node_names(Some(names))
    }

    fn distributed_context_subgraph(
        &self,
        g: &GraphView<'_>,
        opts: &ContextSubgraphOpts,
    ) -> Result<ContextSubgraphResult> {
        let _ = TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT;
        let n = g.num_nodes();
        let directed = g.is_directed();
        if n == 0 || opts.anchors.is_empty() || opts.max_nodes == 0 {
            return Ok(ContextSubgraphResult {
                nodes: Default::default(),
                edges: Default::default(),
                subgraph: CsrGraph::new_with_direction(
                    0,
                    vec![0],
                    Vec::new(),
                    Vec::new(),
                    directed,
                )?,
            });
        }
        for &(aid, w) in &opts.anchors {
            if !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "non-finite or negative anchor weight {} on {}",
                    w, aid
                )));
            }
            if (aid as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "anchor {} >= num_nodes {}",
                    aid, n
                )));
            }
        }

        // Expand `max_hops + 1` neighborhood around anchors across active shard owners only,
        // remapping into a compact active CSR so exact bidirectional hub-damped local push +
        // Steiner bridge retention runs without touching unvisited shards!
        let world_size = self.world_size();
        let expand_hops = opts.max_hops.saturating_add(1).min(6);
        let bidir = opts.reverse_weight_scale > 0.0 && directed;
        let mut fetched: ahash::AHashMap<u32, ShardVertexNeighborhood> = ahash::AHashMap::new();
        let mut frontier: Vec<u32> = opts.anchors.iter().map(|&(u, _)| u).collect();
        frontier.sort_unstable();
        frontier.dedup();

        let fetch_batch = |batch: &[u32],
                           shards_opt: Option<&[GraphPartitionShard]>,
                           pool_job: Option<(&PeerConnectionPool, u64)>|
         -> Result<Vec<ShardVertexNeighborhood>> {
            let mut per_worker = vec![Vec::new(); world_size];
            for &u in batch {
                per_worker[GraphPartitionShard::owner_of(u, n, world_size)].push(u);
            }
            let active_ranks: Vec<usize> = (0..world_size)
                .filter(|&r| !per_worker[r].is_empty())
                .collect();
            if let Some(shards) = shards_opt {
                self.messages_sent
                    .fetch_add(active_ranks.len() as u64, Ordering::Relaxed);
                let nested: Vec<Vec<ShardVertexNeighborhood>> = active_ranks
                    .par_iter()
                    .map(|&r| execute_shard_neighbors(&shards[r], bidir, &per_worker[r]))
                    .collect();
                Ok(nested.into_iter().flatten().collect())
            } else if let Some((pool, job_id)) = pool_job {
                let nested: Vec<Vec<ShardVertexNeighborhood>> =
                    fanout_peers(active_ranks.len(), |idx| {
                        let r = active_ranks[idx];
                        let req = encode_shard_neighbors_req(bidir, &per_worker[r]);
                        let resp = pool.call(
                            r,
                            OP_SHARD_NEIGHBORS,
                            job_id,
                            Bytes::from(req),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_shard_neighbors_resp(&resp)
                    })?;
                Ok(nested.into_iter().flatten().collect())
            } else {
                Ok(Vec::new())
            }
        };

        match &self.mode {
            ClusterMode::InProc { .. } => {
                let shards = self.build_inproc_shards(g)?;
                for round in 0..=expand_hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let rows = fetch_batch(&frontier, Some(&shards), None)?;
                    let mut next = Vec::new();
                    for row in rows {
                        if round < expand_hops {
                            for &(v, _) in &row.out_edges {
                                if !fetched.contains_key(&v) {
                                    next.push(v);
                                }
                            }
                            if bidir {
                                for &(u, _) in &row.in_edges {
                                    if !fetched.contains_key(&u) {
                                        next.push(u);
                                    }
                                }
                            }
                        }
                        fetched.insert(row.vid, row);
                    }
                    next.sort_unstable();
                    next.dedup();
                    next.retain(|v| !fetched.contains_key(v));
                    frontier = next;
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;
                for round in 0..=expand_hops {
                    if frontier.is_empty() {
                        break;
                    }
                    let rows = fetch_batch(&frontier, None, Some((pool, job_id)))?;
                    let mut next = Vec::new();
                    for row in rows {
                        if round < expand_hops {
                            for &(v, _) in &row.out_edges {
                                if !fetched.contains_key(&v) {
                                    next.push(v);
                                }
                            }
                            if bidir {
                                for &(u, _) in &row.in_edges {
                                    if !fetched.contains_key(&u) {
                                        next.push(u);
                                    }
                                }
                            }
                        }
                        fetched.insert(row.vid, row);
                    }
                    next.sort_unstable();
                    next.dedup();
                    next.retain(|v| !fetched.contains_key(v));
                    frontier = next;
                }
            }
        }

        let mut gids: Vec<u32> = fetched.keys().copied().collect();
        gids.sort_unstable();
        let g2l: ahash::AHashMap<u32, u32> = gids
            .iter()
            .enumerate()
            .map(|(i, &gid)| (gid, i as u32))
            .collect();
        let mut edge_set: ahash::AHashMap<(u32, u32), f32> = ahash::AHashMap::new();
        for (&gid, row) in &fetched {
            let lu = g2l[&gid];
            for &(dst, w) in &row.out_edges {
                if let Some(&lv) = g2l.get(&dst) {
                    edge_set.insert((lu, lv), w);
                }
            }
            for &(src, w) in &row.in_edges {
                if let Some(&ls) = g2l.get(&src) {
                    edge_set.entry((ls, lu)).or_insert(w);
                }
            }
        }
        let tri_edges: Vec<(u32, u32, f32)> =
            edge_set.into_iter().map(|((u, v), w)| (u, v, w)).collect();
        let local_csr = CsrGraph::from_edges(Some(gids.len()), &tri_edges, directed)?;

        let mut local_opts = opts.clone();
        local_opts.anchors = opts
            .anchors
            .iter()
            .filter_map(|&(gid, w)| g2l.get(&gid).map(|&lid| (lid, w)))
            .collect();
        if let Some(ref raw_mask) = opts.roaring_mask {
            let allowed_global = tg_core::decode_roaring_bitmap(raw_mask)?;
            let mapped_allowed: Vec<u32> = gids
                .iter()
                .enumerate()
                .filter_map(|(lid, &gid)| allowed_global.contains(gid).then_some(lid as u32))
                .collect();
            local_opts.roaring_mask = Some(tg_core::encode_roaring_bitmap(&mapped_allowed)?);
        }

        let mut res = context_subgraph_csr(&local_csr, &local_opts)?;
        for node in &mut res.nodes {
            node.node_id = gids[node.node_id as usize];
        }
        for edge in &mut res.edges {
            edge.src = gids[edge.src as usize];
            edge.dst = gids[edge.dst as usize];
        }
        Ok(res)
    }

    fn run_distributed_leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        let _ = TRAFFIC_MODEL_MULTILEVEL_LEIDEN;
        if resolution <= 0.0 || !resolution.is_finite() {
            return Err(Error::InvalidArgument(
                "resolution must be finite and > 0.0".into(),
            ));
        }
        let n = g.num_nodes();
        if n == 0 {
            return Ok(CommunityResult {
                labels: Vec::new(),
                num_communities: 0,
                modularity: 0.0,
            });
        }

        let gamma = resolution as f64;
        let is_cpm = matches!(objective, QualityObjective::Cpm);
        let mut fine_to_cur: Vec<u32> = (0..n as u32).collect();

        let compute_final_score = |parts: Vec<LeidenQualityPart>, num_comm: usize| -> f64 {
            let mut internal_w = vec![0.0_f64; num_comm];
            let mut tot_strength = vec![0.0_f64; num_comm];
            let mut tot_size = vec![0.0_f64; num_comm];
            let mut total_2m = 0.0_f64;
            for (iw, ts, sz, lw) in parts {
                total_2m += lw;
                for c in 0..num_comm {
                    internal_w[c] += iw[c];
                    tot_strength[c] += ts[c];
                    tot_size[c] += sz[c];
                }
            }
            if total_2m <= 0.0 {
                return 0.0;
            }
            let inv_2m = 1.0 / total_2m;
            let mut score = 0.0_f64;
            for c in 0..num_comm {
                if is_cpm {
                    let n_c = tot_size[c];
                    score += 0.5 * internal_w[c] - 0.5 * gamma * n_c * (n_c - 1.0);
                } else {
                    let e_c = internal_w[c] * inv_2m;
                    let a_c = tot_strength[c] * inv_2m;
                    score += e_c - gamma * a_c * a_c;
                }
            }
            score
        };

        let decode_init_stats = |bytes: &[u8]| -> Result<(usize, f64, Vec<f64>, Vec<f64>)> {
            let mut r = WireReader::new(bytes);
            let start = r.read_usize()?;
            let lw = r.read_f64()?;
            let n1 = r.read_usize()?;
            let mut st = Vec::with_capacity(n1);
            for _ in 0..n1 {
                st.push(r.read_f64()?);
            }
            let n2 = r.read_usize()?;
            let mut sz = Vec::with_capacity(n2);
            for _ in 0..n2 {
                sz.push(r.read_f64()?);
            }
            Ok((start, lw, st, sz))
        };

        match &self.mode {
            ClusterMode::InProc { world_size, .. } => {
                let shards = self.build_inproc_shards(g)?;
                let base_syms: Vec<LocalSymShard> = shards
                    .par_iter()
                    .map(LocalSymShard::from_partition_shard)
                    .collect::<Result<_>>()?;
                let base_levels: Vec<LeidenLevelShard> = base_syms
                    .iter()
                    .map(LeidenLevelShard::from_local_sym)
                    .collect();
                let total_2m: f64 = base_levels.iter().map(|s| s.local_total_weight).sum();
                if total_2m <= 0.0 {
                    return Ok(CommunityResult {
                        labels: fine_to_cur,
                        num_communities: n,
                        modularity: 0.0,
                    });
                }

                let mut cur_shards = base_levels.clone();
                let mut cur_n = n;
                let color_mod = if *world_size <= 1 { 1_u32 } else { 4_u32 };

                for _level in 0..8 {
                    let mut strengths = vec![0.0_f64; cur_n];
                    let mut sizes = vec![0.0_f64; cur_n];
                    for sh in &cur_shards {
                        strengths[sh.start_node..(sh.start_node + sh.num_local_nodes)]
                            .copy_from_slice(&sh.mod_node_strengths);
                        sizes[sh.start_node..(sh.start_node + sh.num_local_nodes)]
                            .copy_from_slice(&sh.node_sizes);
                    }
                    let penalty_scale = if is_cpm { gamma } else { gamma / total_2m };
                    let mut labels: Vec<u32> = (0..cur_n as u32).collect();
                    let mut comm_mass = vec![0.0_f64; cur_n];
                    let mut ever_moved = false;

                    for _sweep in 0..12 {
                        let mut sweep_moved = 0_u64;
                        for bucket in 0..color_mod {
                            comm_mass.fill(0.0);
                            for u in 0..cur_n {
                                let m = if is_cpm { sizes[u] } else { strengths[u] };
                                comm_mass[labels[u] as usize] += m;
                            }
                            let req = DecodedLeidenMoveReq {
                                penalty_scale,
                                is_cpm,
                                color_bucket: bucket,
                                color_mod,
                                labels: labels.clone(),
                                comm_mass: comm_mass.clone(),
                            };
                            let outs: Vec<(usize, Vec<u32>, u64)> = cur_shards
                                .par_iter()
                                .map(|sh| {
                                    let (nl, mv) = execute_leiden_move_shard(sh, &req);
                                    (sh.start_node, nl, mv)
                                })
                                .collect();
                            for (s, nl, mv) in outs {
                                if !nl.is_empty() {
                                    labels[s..(s + nl.len())].copy_from_slice(&nl);
                                }
                                sweep_moved += mv;
                            }
                            self.messages_sent
                                .fetch_add(cur_shards.len() as u64, Ordering::Relaxed);
                        }
                        if sweep_moved > 0 {
                            ever_moved = true;
                        } else {
                            break;
                        }
                    }

                    let _ = compact_labels_inplace(&mut labels);
                    // Connected subcommunity refinement:
                    let mut comp: Vec<u32> = (0..cur_n as u32).collect();
                    loop {
                        let props: Vec<Vec<(u32, u32)>> = cur_shards
                            .par_iter()
                            .map(|sh| execute_leiden_intra_wcc_shard(sh, &labels, &comp))
                            .collect();
                        let mut changed = 0_u64;
                        for list in props {
                            for (v, cand) in list {
                                if cand < comp[v as usize] {
                                    comp[v as usize] = cand;
                                    changed += 1;
                                }
                            }
                        }
                        if changed == 0 {
                            break;
                        }
                        for u in 0..cur_n {
                            let p = comp[u] as usize;
                            comp[u] = comp[p];
                        }
                    }
                    let num_next = compact_labels_inplace(&mut comp);
                    for c in &mut fine_to_cur {
                        *c = comp[*c as usize];
                    }
                    if !ever_moved || num_next >= cur_n || num_next <= 1 {
                        break;
                    }
                    let parts: Vec<CoarsenedShardPart> = cur_shards
                        .par_iter()
                        .map(|sh| execute_leiden_coarsen_shard(sh, num_next, &comp))
                        .collect();
                    cur_shards = build_coarsened_leiden_shards(num_next, *world_size, parts);
                    cur_n = num_next;
                }

                let num_communities = compact_labels_inplace(&mut fine_to_cur);
                let q_parts: Vec<LeidenQualityPart> = base_levels
                    .par_iter()
                    .map(|sh| execute_leiden_quality_shard(sh, num_communities, &fine_to_cur))
                    .collect();
                let modularity = compute_final_score(q_parts, num_communities);
                Ok(CommunityResult {
                    labels: fine_to_cur,
                    num_communities,
                    modularity,
                })
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;

                // Initialize level-0 Leiden symmetric shards on workers:
                let init_raws: Vec<Bytes> = fanout_peers(world_size, |r| {
                    pool.call(
                        r,
                        OP_INSTALL_LEIDEN_LEVEL,
                        job_id,
                        Bytes::new(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )
                })?;

                let mut cur_n = n;
                let mut strengths = vec![0.0_f64; cur_n];
                let mut sizes = vec![0.0_f64; cur_n];
                let mut start_nodes = vec![0_usize; world_size];
                let mut total_2m = 0.0_f64;
                for (r, bytes) in init_raws.into_iter().enumerate() {
                    let (s, lw, st, sz) = decode_init_stats(&bytes)?;
                    start_nodes[r] = s;
                    total_2m += lw;
                    if !st.is_empty() {
                        strengths[s..(s + st.len())].copy_from_slice(&st);
                        sizes[s..(s + sz.len())].copy_from_slice(&sz);
                    }
                }
                if total_2m <= 0.0 {
                    return Ok(CommunityResult {
                        labels: fine_to_cur,
                        num_communities: n,
                        modularity: 0.0,
                    });
                }

                let color_mod = if world_size <= 1 { 1_u32 } else { 4_u32 };

                for _level in 0..8 {
                    let penalty_scale = if is_cpm { gamma } else { gamma / total_2m };
                    let mut labels: Vec<u32> = (0..cur_n as u32).collect();
                    let mut comm_mass = vec![0.0_f64; cur_n];
                    let mut ever_moved = false;

                    for _sweep in 0..12 {
                        let mut sweep_moved = 0_u64;
                        for bucket in 0..color_mod {
                            comm_mass.fill(0.0);
                            for u in 0..cur_n {
                                let m = if is_cpm { sizes[u] } else { strengths[u] };
                                comm_mass[labels[u] as usize] += m;
                            }
                            let req_bytes = Bytes::from(encode_leiden_move_req(
                                penalty_scale,
                                is_cpm,
                                bucket,
                                color_mod,
                                &labels,
                                &comm_mass,
                            ));
                            let steps: Vec<(Vec<u32>, u64)> = fanout_peers(world_size, |r| {
                                let resp = pool.call(
                                    r,
                                    OP_LEIDEN_MOVE_SHARD,
                                    job_id,
                                    req_bytes.clone(),
                                    &self.tx_bytes,
                                    &self.rx_bytes,
                                    &self.messages_sent,
                                )?;
                                decode_u32_vec_and_u64(&resp)
                            })?;
                            for (r, (nl, mv)) in steps.into_iter().enumerate() {
                                let s = start_nodes[r];
                                if !nl.is_empty() {
                                    labels[s..(s + nl.len())].copy_from_slice(&nl);
                                }
                                sweep_moved += mv;
                            }
                        }
                        if sweep_moved > 0 {
                            ever_moved = true;
                        } else {
                            break;
                        }
                    }

                    let _ = compact_labels_inplace(&mut labels);
                    // Connected subcommunity refinement across workers:
                    let mut comp: Vec<u32> = (0..cur_n as u32).collect();
                    loop {
                        let req_bytes = Bytes::from(encode_leiden_intra_wcc_req(&labels, &comp));
                        let props: Vec<Vec<(u32, u32)>> = fanout_peers(world_size, |r| {
                            let resp = pool.call(
                                r,
                                OP_LEIDEN_INTRA_WCC,
                                job_id,
                                req_bytes.clone(),
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            decode_u32_pairs_payload(&resp)
                        })?;
                        let mut changed = 0_u64;
                        for list in props {
                            for (v, cand) in list {
                                if cand < comp[v as usize] {
                                    comp[v as usize] = cand;
                                    changed += 1;
                                }
                            }
                        }
                        if changed == 0 {
                            break;
                        }
                        for u in 0..cur_n {
                            let p = comp[u] as usize;
                            comp[u] = comp[p];
                        }
                    }

                    let num_next = compact_labels_inplace(&mut comp);
                    for c in &mut fine_to_cur {
                        *c = comp[*c as usize];
                    }
                    if !ever_moved || num_next >= cur_n || num_next <= 1 {
                        break;
                    }

                    let c_req = Bytes::from(encode_leiden_labels(num_next as u32, &comp));
                    let parts: Vec<CoarsenedShardPart> = fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_LEIDEN_COARSEN_SHARD,
                            job_id,
                            c_req.clone(),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_leiden_coarsen_resp(&resp)
                    })?;

                    let next_shards = build_coarsened_leiden_shards(num_next, world_size, parts);
                    cur_n = num_next;
                    strengths = vec![0.0_f64; cur_n];
                    sizes = vec![0.0_f64; cur_n];
                    let next_stats: Vec<Bytes> = fanout_peers(world_size, |r| {
                        let payload = encode_leiden_level_shard(&next_shards[r]);
                        pool.call(
                            r,
                            OP_INSTALL_LEIDEN_LEVEL,
                            job_id,
                            Bytes::from(payload),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )
                    })?;
                    for (r, bytes) in next_stats.into_iter().enumerate() {
                        let (s, _lw, st, sz) = decode_init_stats(&bytes)?;
                        start_nodes[r] = s;
                        if !st.is_empty() {
                            strengths[s..(s + st.len())].copy_from_slice(&st);
                            sizes[s..(s + sz.len())].copy_from_slice(&sz);
                        }
                    }
                }

                let num_communities = compact_labels_inplace(&mut fine_to_cur);
                let q_req = Bytes::from(encode_leiden_labels(num_communities as u32, &fine_to_cur));
                let q_parts: Vec<LeidenQualityPart> = fanout_peers(world_size, |r| {
                    let resp = pool.call(
                        r,
                        OP_LEIDEN_QUALITY_SHARD,
                        job_id,
                        q_req.clone(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_leiden_quality_resp(&resp)
                })?;
                let modularity = compute_final_score(q_parts, num_communities);
                Ok(CommunityResult {
                    labels: fine_to_cur,
                    num_communities,
                    modularity,
                })
            }
        }
    }
}

impl AnalyticsPlugin for DistributedClusterPlugin {
    fn distributed_builder(self: Arc<Self>) -> Option<Arc<dyn DistributedFeatureBuilder>> {
        Some(self)
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn tier(&self) -> BackendTier {
        BackendTier::Distributed
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        self.probe().map_err(|error| error.to_string())
    }

    fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
        match op {
            AnalyticsOp::DegreeCentrality
            | AnalyticsOp::EigenvectorCentrality
            | AnalyticsOp::KatzCentrality
            | AnalyticsOp::PageRank
            | AnalyticsOp::Ppr
            | AnalyticsOp::ImplicitPpr
            | AnalyticsOp::Hits
            | AnalyticsOp::Bfs
            | AnalyticsOp::Sssp
            | AnalyticsOp::Wcc
            | AnalyticsOp::Leiden
            | AnalyticsOp::Lpa
            | AnalyticsOp::KCore
            | AnalyticsOp::Triangles
            | AnalyticsOp::ClusteringCoefficient
            | AnalyticsOp::Propagate => Support::Full,
            _ => Support::None(
                "operator is not implemented on tg-distributed; use Engine::Cpu, Engine::Gpu, or Engine::named(\"graphscope\")",
            ),
        }
    }

    fn degree_centrality(&self, g: &GraphView<'_>, weighted: bool) -> Result<Vec<f32>> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0_f32; n];

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                let parts: Vec<(usize, Vec<f32>)> = shards
                    .par_iter()
                    .map(|sh| -> Result<(usize, Vec<f32>)> {
                        Ok((
                            sh.start_node,
                            execute_degree_shard(local_engine, sh, weighted, n)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (start, vec_part) in parts {
                    out[start..(start + vec_part.len())].copy_from_slice(&vec_part);
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;
                let arg_bytes = Bytes::from(encode_degree_req(weighted, n));
                let parts: Vec<(usize, Vec<f32>)> = fanout_peers(pool.len(), |r| {
                    let resp = pool.call(
                        r,
                        OP_DEGREE_SHARD,
                        job_id,
                        arg_bytes.clone(),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    Ok((metas[r].start_node, decode_f32_vec_payload(&resp)?))
                })?;
                for (start, vec_part) in parts {
                    out[start..(start + vec_part.len())].copy_from_slice(&vec_part);
                }
            }
        }
        Ok(out)
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        self.run_distributed_pull(g, PullStepMode::Eigenvector, None, 1.0, 0.0, max_iters, tol)
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        if alpha <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
            return Err(Error::InvalidArgument(
                "Katz alpha must be > 0 and finite, beta must be finite".into(),
            ));
        }
        let mut res =
            self.run_distributed_pull(g, PullStepMode::Katz, None, alpha, beta, max_iters, tol)?;
        let norm_sq: f64 = res
            .scores
            .par_iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum();
        if norm_sq > 1e-24 && norm_sq.is_finite() {
            let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
            res.scores.par_iter_mut().for_each(|x| *x *= inv_norm);
        }
        Ok(res)
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        self.run_distributed_pull(
            g,
            PullStepMode::PageRank,
            None,
            alpha,
            0.0,
            max_iters,
            tol_l1,
        )
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        self.run_distributed_pull(
            g,
            PullStepMode::PageRank,
            Some(seeds),
            alpha,
            0.0,
            max_iters,
            tol_l1,
        )
    }

    fn wcc(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        self.run_wcc(g)
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        self.run_paths(g, source, crate::paths::Algorithm::Bfs, |bits| bits)
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        self.run_bipartite(features, seeds, alpha, max_iters, tol_l1)
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(HitsResult {
                hubs: Default::default(),
                authorities: Default::default(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let rounds = crate::rank::hits_rounds(max_iters)?;
        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                crate::rank::inproc_hits(&self.pull_stats, &shards, local_engine, rounds, tol)
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, metas) = self.install_tcp_shards(pool, g)?;
                self.rank_job(pool, job_id, &metas, n, rounds, tol)
                    .execute_hits()
            }
        }
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, _delta: f32) -> Result<Vec<f32>> {
        self.run_paths(g, source, crate::paths::Algorithm::Sssp, f32::from_bits)
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        self.run_neighbors(g, crate::neighbors::Algorithm::Core, u32::MAX)
            .map(|x| x.labels)
    }

    fn leiden(
        &self,
        g: &GraphView<'_>,
        resolution: f32,
        objective: QualityObjective,
    ) -> Result<CommunityResult> {
        self.run_distributed_leiden(g, resolution, objective)
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> Result<CommunityResult> {
        self.run_neighbors(g, crate::neighbors::Algorithm::Labels, max_iters.max(1))
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        self.run_triangles(g)
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        self.run_propagation(g, spec)
    }
}

impl DistributedFeatureBuilder for DistributedClusterPlugin {
    fn shared_top_k(&self) -> Option<(usize, Engine)> {
        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => Some((*world_size, local_engine.clone())),
            ClusterMode::TcpPeers { .. } => None,
        }
    }

    fn dispatch_top_k(
        &self,
        workers: usize,
        run: &(dyn Fn(usize) -> Result<()> + Sync),
    ) -> Result<()> {
        let _ = crate::transport::TRAFFIC_MODEL_SHARED_TOP_K;
        if !matches!(&self.mode, ClusterMode::InProc { .. }) || workers > self.world_size() {
            return Err(Error::InvalidArgument(
                "invalid shared Top-K dispatch".into(),
            ));
        }
        // Each rank receives an index and writes directly to disjoint output
        // files or slices. No transport messages, row arrays or per-rank mesh.
        // Nested kernel parallelism shares the same pool. No peer barrier.
        (0..workers).into_par_iter().try_for_each(run)
    }

    fn top_k_layout(
        &self,
        request: tg_backend::TopKRequest<'_>,
        destination: &std::path::Path,
    ) -> Result<tg_backend::TopKLayout> {
        self.layout(request, destination)
    }

    fn write_top_k(
        &self,
        request: tg_backend::TopKRequest<'_>,
        writer: &mut tg_core::StreamingGraphArWriter,
        cancel: &tg_core::CancellationToken,
    ) -> Result<Vec<tg_backend::TopKReceipt>> {
        self.remote_graphar(request, writer, cancel)
    }

    fn build_top_k(&self, request: tg_backend::TopKRequest<'_>) -> Result<CsrGraph> {
        let ClusterMode::TcpPeers { pool } = &self.mode else {
            return Err(Error::BackendUnsupported {
                backend: self.name.clone(),
                algorithm: "build_top_k".into(),
                reason: "shared clusters require source-range dispatch".into(),
            });
        };
        self.remote_top_k(pool, request)
    }

    fn build_rule_choices(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
    ) -> Result<CsrGraph> {
        let _ = TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL;
        let total_nodes = nodes.num_nodes;
        if total_nodes == 0 {
            return CsrGraph::new(0, vec![0], Vec::new(), Vec::new());
        }

        let world_size = self.world_size();
        let part_nodes = total_nodes.div_ceil(world_size).max(1);
        let slices: Vec<(usize, usize)> = (0..world_size)
            .filter_map(|r| {
                let start = r * part_nodes;
                (start < total_nodes)
                    .then(|| (start, (start + part_nodes).min(total_nodes) - start))
            })
            .collect();

        // Traffic model (`TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL`):
        // - 1 tile dispatch + 1 Top-K CSR tile response per worker (P messages total, O(P * |NodeFeatureTable| + N * top_k) bytes).
        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let tiles: Vec<CsrGraph> = slices
                    .par_iter()
                    .map(|&(a_start, a_cnt)| -> Result<CsrGraph> {
                        let wire = execute_build_custom_kernel_tile(
                            local_engine,
                            a_start,
                            a_cnt,
                            nodes,
                            spec,
                        )?;
                        CsrGraph::new_tile(wire.num_nodes, wire.indptr, wire.indices, wire.weights)
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.messages_sent
                    .fetch_add(slices.len() as u64, Ordering::Relaxed);
                CsrGraph::concat_tiles(&tiles)
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = next_job_id();
                let tiles: Vec<CsrGraph> = fanout_peers(slices.len(), |idx| {
                    let (a_start, a_cnt) = slices[idx];
                    let payload = encode_build_kernel_tile_req(a_start, a_cnt, nodes, spec)?;
                    let resp = pool.call(
                        idx % pool.len(),
                        OP_BUILD_KERNEL_TILE,
                        job_id,
                        Bytes::from(payload),
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    let wire = decode_csr_tile_wire(&resp)?;
                    CsrGraph::new_tile(wire.num_nodes, wire.indptr, wire.indices, wire.weights)
                })?;
                CsrGraph::concat_tiles(&tiles)
            }
        }
    }
}
