//! Pluggable distributed cluster plugin ([`DistributedClusterPlugin`] & [`ClusterHandle`])
//! registering into [`tg_backend::BackendRegistry`] and [`tg_runtime::register_distributed_builder`].
//!
//! Supports two zero-daemon execution backends under one unified interface:
//! 1. **Single-process raw TCP Worker Mesh (`connect_cluster` / `connect_cluster_with_options`)**:
//!    talks directly to `tidegraphd` or [`crate::WorkerServer`] endpoints over a persistent
//!    [`TcpConnectionPool`] with binary wire framing, optional token auth, direct worker-side
//!    GraphAr / IPC disk shard loading, and superstep checkpointing.
//! 2. **Zero-socket In-Process Mesh (`register_inproc_cluster`)**: runs $P$ partitioned workers over
//!    [`InProcTransport`] with real sparse boundary exchanges for instant local / CI verification.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use rayon::prelude::*;
use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BackendTier, CommunityResult, CompiledExpr, EdgeDirectionMode,
    EdgeKernelSpec, Engine, HitsResult, ImplicitPprResult, NodeFeatureTable, PageRankResult,
    PropagateDirection, PropagateResult, PropagateSpec, QualityObjective, SimilarityMode, Support,
    TopKHeapWorkspace, TriangleResult, UNREACHABLE_HOP, compact_labels_inplace,
    register_analytics_plugin,
};
use tg_core::{
    ContextSubgraphOpts, ContextSubgraphResult, CsrGraph, EntityTileShard, Error, Result,
    context_subgraph_csr,
};
use tg_model::{BackingKind, FeatureView, GraphStorageView, GraphView};
use tg_runtime::{
    BuildOpts, DistributedFeatureBuilder, FeatureSet, VectorSet, ensure_builtin_backends,
    register_distributed_builder,
};

use crate::ops::{
    LocalBipartiteShard, LocalPropagateJob, LocalSymShard, build_coarsened_leiden_shards,
    build_local_dag_shard, compute_bipartite_shard_df, execute_bipartite_gather,
    execute_bipartite_scatter, execute_build_cosine_tile, execute_build_custom_kernel_tile,
    execute_forward_spmv_step, execute_kcore_hindex_step, execute_leiden_coarsen_shard,
    execute_leiden_intra_wcc_shard, execute_leiden_move_shard, execute_leiden_quality_shard,
    execute_lpa_step, execute_modularity_shard, execute_propagate_step, execute_shard_neighbors,
    execute_sssp_relax, execute_triangles_shard, validate_distributed_propagate_spec,
    validate_nonneg_weights,
};
use crate::partitioner::{
    GraphPartitionShard, Partitioner, RangePartitioner, build_shard_stage1_from_shuffled_edges,
    finalize_shuffled_shard, load_partition_shard_from_catalog, load_partition_shard_from_uri,
};
use crate::protocol::{
    BuildTileReq, FeatureShardWire, OP_BFS_EXPAND, OP_BIPARTITE_GATHER, OP_BIPARTITE_SCATTER,
    OP_BUILD_COSINE_TILE, OP_BUILD_KERNEL_TILE, OP_BUILD_SIM_TILE, OP_DEGREE_SHARD,
    OP_EXPORT_DAG_SHARD, OP_FORWARD_SPMV_STEP, OP_INSTALL_BIPARTITE_SHARD, OP_INSTALL_LEIDEN_LEVEL,
    OP_INSTALL_PROPAGATE_JOB, OP_INSTALL_SHARD, OP_KCORE_HINDEX_STEP, OP_LEIDEN_COARSEN_SHARD,
    OP_LEIDEN_INTRA_WCC, OP_LEIDEN_MOVE_SHARD, OP_LEIDEN_QUALITY_SHARD, OP_LOAD_DISK_SHARD,
    OP_LOAD_URI_SHARD, OP_LPA_STEP, OP_MODULARITY_SHARD, OP_PING, OP_PROPAGATE_STEP, OP_PULL_STEP,
    OP_RELEASE_JOB, OP_SHARD_NEIGHBORS, OP_SHUFFLE_FINALIZE, OP_SHUFFLE_STAGE1,
    OP_SSSP_CHECK_NONNEG, OP_SSSP_RELAX, OP_TRIANGLES_SHARD, OP_UNDIR_DEG_SHARD, OP_WCC_RELAX,
    PeerConnectionPool, PullStepMode, PullStepReq, PullStepResp, ShardMeta, execute_bfs_expand,
    execute_degree_shard, execute_pull_step, execute_wcc_relax, normalize_peer_addr,
};
use crate::transport::{
    InProcTransport, ReduceOp, TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL,
    TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT, TRAFFIC_MODEL_MULTILEVEL_LEIDEN,
    TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY, TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE, Transport,
    TransportStats,
};
use crate::wire::{
    CoarsenedShardPart, DecodedLeidenMoveReq, LeidenLevelShard, LeidenQualityPart,
    ShardVertexNeighborhood, WireReader, decode_csr_tile_wire, decode_dag_export_resp,
    decode_f32_vec_and_f64, decode_f32_vec_payload, decode_leiden_coarsen_resp,
    decode_leiden_quality_resp, decode_modularity_resp, decode_pull_checkpoint,
    decode_pull_step_resp, decode_shard_meta, decode_shard_neighbors_resp,
    decode_shuffle_stage1_resp, decode_triangles_resp, decode_u32_f32_pairs,
    decode_u32_pairs_payload, decode_u32_vec_and_u64, decode_u32_vec_payload, encode_bfs_req,
    encode_bipartite_gather_req, encode_build_cosine_req, encode_build_kernel_tile_req,
    encode_build_tile_req, encode_degree_req, encode_f32_slice_payload,
    encode_install_bipartite_req, encode_install_propagate_req, encode_leiden_intra_wcc_req,
    encode_leiden_level_shard, encode_leiden_move_req, encode_load_disk_shard_req,
    encode_load_uri_shard_req, encode_partition_shard, encode_propagate_step_req,
    encode_pull_checkpoint, encode_pull_step_req, encode_shard_neighbors_req,
    encode_shuffle_stage1_req, encode_triangles_req, encode_u32_f32_pairs,
    encode_u32_slice_payload,
};

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

/// Fan out blocking peer RPCs or barrier-synchronized in-process worker rounds across `count`
/// peers on scoped OS threads (`std::thread::scope`) rather than the global Rayon compute pool.
/// Keeping socket reads and multi-worker barriers off Rayon prevents thread-pool starvation when
/// in-process `WorkerServer` threads share the same global Rayon pool on `1..=4`-core machines.
fn fanout_peers<T, F>(count: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    if count == 0 {
        return Ok(Vec::new());
    }
    if count == 1 {
        return Ok(vec![f(0)?]);
    }
    thread::scope(|s| {
        let f_ref = &f;
        let handles: Vec<_> = (0..count).map(|idx| s.spawn(move || f_ref(idx))).collect();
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
#[derive(Debug, Clone)]
pub struct ClusterOptions {
    /// Worker TCP endpoints (`"host:port"` or `"tcp://host:port"`).
    pub peers: Vec<String>,
    /// Backend registry name (defaults to `"distributed"`).
    pub name: Option<String>,
    /// Optional cluster worker join token; falls back to `TIDEGRAPH_JOIN_TOKEN` env var when `None`.
    pub auth_token: Option<String>,
    /// Optional directory for atomic superstep checkpoint files (`pull_ckpt_*.bin`).
    pub checkpoint_dir: Option<PathBuf>,
    /// Superstep interval between atomic checkpoints when `checkpoint_dir` is configured (default `10`).
    pub checkpoint_interval: u32,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            peers: Vec::new(),
            name: None,
            auth_token: None,
            checkpoint_dir: None,
            checkpoint_interval: 10,
        }
    }
}

struct RemoteJobGuard<'a> {
    pool: &'a PeerConnectionPool,
    job_id: u64,
    tx_bytes: &'a AtomicU64,
    rx_bytes: &'a AtomicU64,
    messages_sent: &'a AtomicU64,
}

impl Drop for RemoteJobGuard<'_> {
    fn drop(&mut self) {
        for idx in 0..self.pool.len() {
            let _ = self.pool.call(
                idx,
                OP_RELEASE_JOB,
                self.job_id,
                &[],
                self.tx_bytes,
                self.rx_bytes,
                self.messages_sent,
            );
        }
    }
}

/// Active handle to a registered `tg-distributed` cluster plugin.
#[derive(Clone)]
pub struct ClusterHandle {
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
        self.plugin.check_available().map_err(Error::Runtime)
    }

    /// Cumulative unthrottled byte and message telemetry across jobs run on this cluster handle.
    pub fn stats(&self) -> TransportStats {
        self.plugin.stats()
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

    /// Stream an Apache GraphAr URI (`s3://`, `oss://`, `cos://`, `http(s)://`, `file://`, `memory://`)
    /// directly onto workers (`1/P` shard per worker, $O(N + |E|/P)$ worker RAM) and run Pull PageRank.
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
    ensure_builtin_backends();
    if opts.peers.is_empty() {
        return Err(Error::InvalidArgument(
            "connect_cluster requires at least one worker host:port".into(),
        ));
    }
    let clean_peers: Vec<String> = opts
        .peers
        .into_iter()
        .map(|p| normalize_peer_addr(&p).to_string())
        .collect();
    if clean_peers.iter().any(|p| p.is_empty()) {
        return Err(Error::InvalidArgument(
            "worker address must not be empty".into(),
        ));
    }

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
        checkpoint_dir: opts.checkpoint_dir,
        checkpoint_interval: opts.checkpoint_interval.max(1),
        tx_bytes: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
        messages_sent: AtomicU64::new(0),
    });
    register_analytics_plugin(Arc::clone(&plugin) as _);
    register_distributed_builder(Arc::clone(&plugin) as _);
    Ok(ClusterHandle { plugin })
}

/// Register a zero-network in-process distributed cluster of `world_size` virtual workers over
/// [`InProcTransport`] under `name` (defaults to `"distributed"`), executing each shard on CPU.
pub fn register_inproc_cluster(world_size: usize, name: Option<&str>) -> Result<ClusterHandle> {
    register_inproc_cluster_with_engine(world_size, name, Engine::Cpu)
}

/// Register a zero-network in-process distributed cluster of `world_size` virtual workers over
/// [`InProcTransport`] under `name` (defaults to `"distributed"`), executing each worker shard
/// on `local_engine` (e.g. [`Engine::Cpu`], [`Engine::Gpu`], [`Engine::GpuWgpu`], or [`Engine::Auto`]).
pub fn register_inproc_cluster_with_engine(
    world_size: usize,
    name: Option<&str>,
    local_engine: Engine,
) -> Result<ClusterHandle> {
    ensure_builtin_backends();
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
        checkpoint_dir: None,
        checkpoint_interval: 10,
        tx_bytes: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
        messages_sent: AtomicU64::new(0),
    });
    register_analytics_plugin(Arc::clone(&plugin) as _);
    register_distributed_builder(Arc::clone(&plugin) as _);
    Ok(ClusterHandle { plugin })
}

/// Distributed execution plugin implementing partitioned PIE/BSP graph analytics and distributed
/// similarity graph construction without unidirectional rings or bandwidth rate-limiters.
pub struct DistributedClusterPlugin {
    name: String,
    mode: ClusterMode,
    checkpoint_dir: Option<PathBuf>,
    checkpoint_interval: u32,
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    messages_sent: AtomicU64,
}

impl DistributedClusterPlugin {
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

    fn record_inproc_stats(&self, transports: &[Arc<InProcTransport>]) {
        for t in transports {
            let s = t.stats();
            self.tx_bytes.fetch_add(s.tx_bytes, Ordering::Relaxed);
            self.rx_bytes.fetch_add(s.rx_bytes, Ordering::Relaxed);
            self.messages_sent
                .fetch_add(s.messages_sent, Ordering::Relaxed);
        }
    }

    /// Build `world_size` local partition shards without materializing full `DiskScanned` graphs.
    fn build_inproc_shards(&self, g: &GraphView<'_>) -> Result<Vec<GraphPartitionShard>> {
        let world_size = self.world_size();
        match g.storage {
            GraphStorageView::InMemory(frag) => {
                RangePartitioner.partition_csr(&frag.csr, world_size)
            }
            GraphStorageView::DiskScanned(cat) => (0..world_size)
                .into_par_iter()
                .map(|r| load_partition_shard_from_catalog(cat, r, world_size))
                .collect(),
        }
    }

    /// Install partition shards across remote TCP workers, preferring direct worker-side disk streaming
    /// (`OP_LOAD_DISK_SHARD`, $O(N + |E|/P)$ worker RAM) when `g` is `DiskScanned` on a accessible path,
    /// and falling back cleanly to per-rank streaming `OP_INSTALL_SHARD` without full-graph materialization.
    fn install_tcp_shards<'a>(
        &'a self,
        pool: &'a PeerConnectionPool,
        g: &GraphView<'_>,
    ) -> Result<(u64, RemoteJobGuard<'a>, Vec<ShardMeta>)> {
        let world_size = pool.len();
        let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
        let guard = RemoteJobGuard {
            pool,
            job_id,
            tx_bytes: &self.tx_bytes,
            rx_bytes: &self.rx_bytes,
            messages_sent: &self.messages_sent,
        };

        match g.storage {
            GraphStorageView::InMemory(frag) => {
                let shards = RangePartitioner.partition_csr(&frag.csr, world_size)?;
                let metas: Vec<ShardMeta> = shards.iter().map(ShardMeta::from_shard).collect();
                let _ = fanout_peers(world_size, |r| {
                    let bytes = encode_partition_shard(&shards[r]);
                    let _ = pool.call(
                        r,
                        OP_INSTALL_SHARD,
                        job_id,
                        &bytes,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    Ok(())
                })?;
                Ok((job_id, guard, metas))
            }
            GraphStorageView::DiskScanned(cat) => {
                if let Some(path_str) = cat.backing_path().to_str() {
                    let direct_res: Result<Vec<ShardMeta>> = fanout_peers(world_size, |r| {
                        let req = encode_load_disk_shard_req(
                            path_str,
                            cat.is_graphar(),
                            cat.chunk_nodes,
                            r,
                            world_size,
                        );
                        let resp = pool.call(
                            r,
                            OP_LOAD_DISK_SHARD,
                            job_id,
                            &req,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_shard_meta(&resp)
                    });

                    if let Ok(metas) = direct_res {
                        return Ok((job_id, guard, metas));
                    }
                }

                // Fallback when workers do not share the disk mount: stream one shard per worker
                // in O(N + |E|/P) coordinator RAM without full-graph materialization:
                let mut metas = Vec::with_capacity(world_size);
                for r in 0..world_size {
                    let shard = load_partition_shard_from_catalog(cat, r, world_size)?;
                    let meta = ShardMeta::from_shard(&shard);
                    let bytes = encode_partition_shard(&shard);
                    let _ = pool.call(
                        r,
                        OP_INSTALL_SHARD,
                        job_id,
                        &bytes,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    metas.push(meta);
                }
                Ok((job_id, guard, metas))
            }
        }
    }

    fn checkpoint_file_path(
        dir: &Path,
        num_nodes: usize,
        num_edges: usize,
        mode: PullStepMode,
        alpha: f32,
        has_seeds: bool,
    ) -> PathBuf {
        dir.join(format!(
            "pull_ckpt_n{}_e{}_m{}_a{:08x}_s{}.bin",
            num_nodes,
            num_edges,
            mode.tag(),
            alpha.to_bits(),
            u8::from(has_seeds)
        ))
    }

    fn save_checkpoint_atomic(
        ckpt_path: &Path,
        completed_iter: u32,
        dangling_sum: f64,
        scores: &[f32],
    ) -> Result<()> {
        if let Some(parent) = ckpt_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = ckpt_path.with_extension("bin.tmp");
        let bytes = encode_pull_checkpoint(completed_iter, dangling_sum, scores);
        fs::write(&tmp_path, bytes)?;
        fs::rename(&tmp_path, ckpt_path)?;
        Ok(())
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
                scores: Vec::new(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }

        let mut teleport: Option<Vec<f32>> = None;
        if let Some(seed_list) = seeds {
            if seed_list.is_empty() {
                return Err(Error::InvalidArgument("PPR seeds must not be empty".into()));
            }
            let mut tp = vec![0.0_f32; n];
            for &s in seed_list {
                if (s as usize) >= n {
                    return Err(Error::InvalidArgument(format!(
                        "PPR seed {} >= num_nodes {}",
                        s, n
                    )));
                }
                tp[s as usize] += 1.0;
            }
            let sum: f32 = tp.iter().sum();
            for v in &mut tp {
                *v /= sum;
            }
            teleport = Some(tp);
        }

        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let shards = self.build_inproc_shards(g)?;
                let mesh = InProcTransport::create_mesh(*world_size)?;
                let res = run_inproc_pull(
                    &shards,
                    &mesh,
                    local_engine,
                    mode,
                    teleport.as_deref(),
                    alpha,
                    beta_param,
                    max_iters,
                    tol,
                )?;
                self.record_inproc_stats(&mesh);
                Ok(res)
            }
            ClusterMode::TcpPeers { pool } => self.run_tcp_pull(
                pool,
                g,
                mode,
                teleport.as_deref(),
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
        teleport: Option<&[f32]>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let n = g.num_nodes();
        let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;
        self.run_tcp_pull_installed(
            pool,
            job_id,
            &metas,
            n,
            g.num_edges(),
            mode,
            teleport,
            alpha,
            beta_param,
            max_iters,
            tol,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tcp_pull_installed(
        &self,
        pool: &PeerConnectionPool,
        job_id: u64,
        metas: &[ShardMeta],
        n: usize,
        num_edges_hint: usize,
        mode: PullStepMode,
        teleport: Option<&[f32]>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let world_size = pool.len();

        let ckpt_path = self.checkpoint_dir.as_ref().map(|dir| {
            Self::checkpoint_file_path(dir, n, num_edges_hint, mode, alpha, teleport.is_some())
        });

        let init_val = match mode {
            PullStepMode::PageRank => 1.0 / (n as f32),
            PullStepMode::Eigenvector => 1.0 / ((n as f32).sqrt()),
            PullStepMode::Katz => 0.0,
        };

        let mut start_iter = 1_u32;
        let (mut global_scores, mut dangling_sum) = if let Some(ref cp) = ckpt_path
            && cp.exists()
            && let Ok(bytes) = fs::read(cp)
            && let Ok((saved_iter, saved_dangling, saved_scores)) =
                decode_pull_checkpoint(&bytes, n)
            && saved_iter < max_iters
        {
            start_iter = saved_iter + 1;
            (saved_scores, saved_dangling)
        } else {
            let scores = if let (PullStepMode::PageRank, Some(tp)) = (mode, teleport) {
                tp.to_vec()
            } else {
                vec![init_val; n]
            };
            let init_dangling: f64 = metas
                .iter()
                .map(|m| {
                    m.dangling_local_nodes
                        .iter()
                        .map(|&local_i| scores[m.start_node + (local_i as usize)] as f64)
                        .sum::<f64>()
                })
                .sum();
            (scores, init_dangling)
        };

        let mut executed_iters = start_iter.saturating_sub(1);
        let mut final_res = 0.0_f32;

        for iter in start_iter..=max_iters {
            executed_iters = iter;
            let beta_base = match mode {
                PullStepMode::PageRank => {
                    if teleport.is_some() {
                        (1.0 - alpha) + alpha * (dangling_sum as f32)
                    } else {
                        ((1.0 - alpha) + alpha * (dangling_sum as f32)) / (n as f32)
                    }
                }
                PullStepMode::Eigenvector => 0.0,
                PullStepMode::Katz => beta_param,
            };

            let resps: Vec<PullStepResp> = fanout_peers(world_size, |r| {
                let meta = &metas[r];
                let mirror_values: Vec<f32> = meta
                    .mirror_gids
                    .iter()
                    .map(|&gid| global_scores[gid as usize])
                    .collect();
                let owned_values = global_scores
                    [meta.start_node..(meta.start_node + meta.num_local_nodes)]
                    .to_vec();
                let owned_teleport = teleport.map(|tp| {
                    tp[meta.start_node..(meta.start_node + meta.num_local_nodes)].to_vec()
                });
                let req = PullStepReq {
                    job_id,
                    mode,
                    alpha,
                    beta_base,
                    mirror_values,
                    owned_values,
                    owned_teleport,
                };
                let req_bytes = encode_pull_step_req(&req);
                let resp_bytes = pool.call(
                    r,
                    OP_PULL_STEP,
                    job_id,
                    &req_bytes,
                    &self.tx_bytes,
                    &self.rx_bytes,
                    &self.messages_sent,
                )?;
                decode_pull_step_resp(&resp_bytes)
            })?;

            let mut next_global = vec![0.0_f32; n];
            let mut total_l1 = 0.0_f64;
            let mut total_l2_sq = 0.0_f64;
            let mut next_dangling = 0.0_f64;

            for (r, resp) in resps.into_iter().enumerate() {
                let meta = &metas[r];
                next_global[meta.start_node..(meta.start_node + meta.num_local_nodes)]
                    .copy_from_slice(&resp.next_owned);
                total_l1 += resp.local_l1_diff;
                total_l2_sq += resp.local_l2_sq;
                next_dangling += resp.local_dangling_sum;
            }

            if matches!(mode, PullStepMode::Eigenvector) {
                let norm = total_l2_sq.sqrt() as f32;
                if norm > 0.0 {
                    for x in &mut next_global {
                        *x /= norm;
                    }
                }
                total_l1 = next_global
                    .iter()
                    .zip(global_scores.iter())
                    .map(|(a, b)| (a - b).abs() as f64)
                    .sum();
            }

            global_scores = next_global;
            dangling_sum = next_dangling;
            final_res = total_l1 as f32;

            if let Some(ref cp) = ckpt_path
                && iter % self.checkpoint_interval == 0
            {
                let _ = Self::save_checkpoint_atomic(cp, iter, dangling_sum, &global_scores);
            }

            if final_res <= tol {
                if let Some(ref cp) = ckpt_path {
                    let _ = fs::remove_file(cp);
                }
                break;
            }
        }

        Ok(PageRankResult {
            scores: global_scores,
            iterations: executed_iters,
            residual_l1: final_res,
        })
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
                scores: Vec::new(),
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
                let mesh = InProcTransport::create_mesh(*world_size)?;
                let res = run_inproc_pull(
                    &shards,
                    &mesh,
                    local_engine,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )?;
                self.record_inproc_stats(&mesh);
                Ok(res)
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                let _guard = RemoteJobGuard {
                    pool,
                    job_id,
                    tx_bytes: &self.tx_bytes,
                    rx_bytes: &self.rx_bytes,
                    messages_sent: &self.messages_sent,
                };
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
                            &req,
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
                        &req,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_shard_meta(&resp)
                })?;

                self.run_tcp_pull_installed(
                    pool,
                    job_id,
                    &metas,
                    num_nodes,
                    edges.len(),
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
                let shards: Vec<GraphPartitionShard> = (0..*world_size)
                    .into_par_iter()
                    .map(|r| load_partition_shard_from_uri(uri, r, *world_size))
                    .collect::<Result<Vec<_>>>()?;
                if shards.is_empty() || shards[0].global_num_nodes == 0 {
                    return Ok(PageRankResult {
                        scores: Vec::new(),
                        iterations: 0,
                        residual_l1: 0.0,
                    });
                }
                let mesh = InProcTransport::create_mesh(*world_size)?;
                let res = run_inproc_pull(
                    &shards,
                    &mesh,
                    local_engine,
                    PullStepMode::PageRank,
                    None,
                    alpha,
                    0.0,
                    max_iters,
                    tol_l1,
                )?;
                self.record_inproc_stats(&mesh);
                Ok(res)
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                let _guard = RemoteJobGuard {
                    pool,
                    job_id,
                    tx_bytes: &self.tx_bytes,
                    rx_bytes: &self.rx_bytes,
                    messages_sent: &self.messages_sent,
                };
                let metas: Vec<ShardMeta> = fanout_peers(world_size, |r| {
                    let req = encode_load_uri_shard_req(uri, r, world_size);
                    let resp = pool.call(
                        r,
                        OP_LOAD_URI_SHARD,
                        job_id,
                        &req,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_shard_meta(&resp)
                })?;
                let n = metas.first().map_or(0, |m| m.global_num_nodes);
                if n == 0 {
                    return Ok(PageRankResult {
                        scores: Vec::new(),
                        iterations: 0,
                        residual_l1: 0.0,
                    });
                }
                self.run_tcp_pull_installed(
                    pool,
                    job_id,
                    &metas,
                    n,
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
                                &req,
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
                nodes: Vec::new(),
                edges: Vec::new(),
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
                            &req,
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
                    .collect();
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
                let init_raws: Vec<Vec<u8>> = fanout_peers(world_size, |r| {
                    pool.call(
                        r,
                        OP_INSTALL_LEIDEN_LEVEL,
                        job_id,
                        &[],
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
                            let req_bytes = encode_leiden_move_req(
                                penalty_scale,
                                is_cpm,
                                bucket,
                                color_mod,
                                &labels,
                                &comm_mass,
                            );
                            let steps: Vec<(Vec<u32>, u64)> = fanout_peers(world_size, |r| {
                                let resp = pool.call(
                                    r,
                                    OP_LEIDEN_MOVE_SHARD,
                                    job_id,
                                    &req_bytes,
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
                        let req_bytes = encode_leiden_intra_wcc_req(&labels, &comp);
                        let props: Vec<Vec<(u32, u32)>> = fanout_peers(world_size, |r| {
                            let resp = pool.call(
                                r,
                                OP_LEIDEN_INTRA_WCC,
                                job_id,
                                &req_bytes,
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

                    let c_req = encode_bfs_req(num_next as u32, &comp);
                    let parts: Vec<CoarsenedShardPart> = fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_LEIDEN_COARSEN_SHARD,
                            job_id,
                            &c_req,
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
                    let next_stats: Vec<Vec<u8>> = fanout_peers(world_size, |r| {
                        let payload = encode_leiden_level_shard(&next_shards[r]);
                        pool.call(
                            r,
                            OP_INSTALL_LEIDEN_LEVEL,
                            job_id,
                            &payload,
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
                let q_req = encode_bfs_req(num_communities as u32, &fine_to_cur);
                let q_parts: Vec<LeidenQualityPart> = fanout_peers(world_size, |r| {
                    let resp = pool.call(
                        r,
                        OP_LEIDEN_QUALITY_SHARD,
                        job_id,
                        &q_req,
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

#[allow(clippy::too_many_arguments)]
fn run_inproc_pull(
    shards: &[GraphPartitionShard],
    mesh: &[Arc<InProcTransport>],
    local_engine: &Engine,
    mode: PullStepMode,
    teleport: Option<&[f32]>,
    alpha: f32,
    beta_param: f32,
    max_iters: u32,
    tol: f32,
) -> Result<PageRankResult> {
    let n = shards[0].global_num_nodes;
    let world_size = shards.len();

    type WorkerPullOut = (usize, Vec<f32>, u32, f32);
    let worker_results: Vec<Result<WorkerPullOut>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            let shard = &shards[rank];
            let transport = Arc::clone(&mesh[rank]);
            handles.push(s.spawn(move || -> Result<(usize, Vec<f32>, u32, f32)> {
                let m = shard.num_local_nodes;
                let init_val = match mode {
                    PullStepMode::PageRank => 1.0 / (n as f32),
                    PullStepMode::Eigenvector => 1.0 / ((n as f32).sqrt()),
                    PullStepMode::Katz => 0.0,
                };
                let owned_tp =
                    teleport.map(|tp| tp[shard.start_node..(shard.start_node + m)].to_vec());
                let mut owned_vals = if let (PullStepMode::PageRank, Some(tp)) = (mode, &owned_tp) {
                    tp.clone()
                } else {
                    vec![init_val; m]
                };

                // Pre-exchange static pull subscription lists once (`step_tag = 0`) so each peer knows
                // which owned vertex scores to push directly P2P on every superstep:
                let sub_out: Vec<(usize, Vec<u8>)> = shard
                    .pull_requests_by_peer
                    .iter()
                    .map(|(peer, gids)| {
                        let bytes: Vec<u8> = bytemuck::cast_slice(gids.as_slice()).to_vec();
                        (*peer, bytes)
                    })
                    .collect();
                let sub_in = transport.exchange_bytes(0, &sub_out)?;
                let push_lists: Vec<(usize, Vec<u32>)> = sub_in
                    .into_iter()
                    .map(|(requester, bytes)| {
                        let gids: Vec<u32> = bytemuck::cast_slice(&bytes).to_vec();
                        (requester, gids)
                    })
                    .collect();

                let local_init_dangling: f64 = (0..m)
                    .filter(|&i| shard.local_out_weight_sums[i] <= 0.0)
                    .map(|i| owned_vals[i] as f64)
                    .sum();
                let mut dangling_sum =
                    transport.all_reduce_f64(&[local_init_dangling], ReduceOp::Sum)?[0];

                let mut iters = 0_u32;
                let mut residual = 0.0_f32;
                let mut mirror_buf = vec![0.0_f32; shard.mirror_gids.len()];

                for iter in 1..=max_iters {
                    iters = iter;
                    // 1. P2P Sparse Boundary Exchange (ONLY active adjacent partition pairs!):
                    let mut outbound = Vec::with_capacity(push_lists.len());
                    for (dst_peer, requested_gids) in &push_lists {
                        let mut vals = Vec::with_capacity(requested_gids.len());
                        for &gid in requested_gids {
                            vals.push(owned_vals[(gid as usize) - shard.start_node]);
                        }
                        outbound.push((*dst_peer, bytemuck::cast_slice(&vals).to_vec()));
                    }
                    let inbound = transport.exchange_bytes(iter, &outbound)?;
                    for (src_peer, payload) in inbound {
                        let recv_vals: &[f32] = bytemuck::cast_slice(&payload);
                        if let Some((_, slots)) = shard
                            .pull_mirror_slots_by_peer
                            .iter()
                            .find(|(p, _)| *p == src_peer)
                        {
                            for (&slot, &v) in slots.iter().zip(recv_vals.iter()) {
                                mirror_buf[slot as usize] = v;
                            }
                        }
                    }

                    let beta_base = match mode {
                        PullStepMode::PageRank => {
                            if owned_tp.is_some() {
                                (1.0 - alpha) + alpha * (dangling_sum as f32)
                            } else {
                                ((1.0 - alpha) + alpha * (dangling_sum as f32)) / (n as f32)
                            }
                        }
                        PullStepMode::Eigenvector => 0.0,
                        PullStepMode::Katz => beta_param,
                    };

                    let step_req = PullStepReq {
                        job_id: 0,
                        mode,
                        alpha,
                        beta_base,
                        mirror_values: mirror_buf.clone(),
                        owned_values: owned_vals.clone(),
                        owned_teleport: owned_tp.clone(),
                    };
                    let mut resp = execute_pull_step(local_engine, shard, &step_req)?;

                    if matches!(mode, PullStepMode::Eigenvector) {
                        let reduced =
                            transport.all_reduce_f64(&[resp.local_l2_sq], ReduceOp::Sum)?;
                        let norm = reduced[0].sqrt() as f32;
                        if norm > 0.0 {
                            for x in &mut resp.next_owned {
                                *x /= norm;
                            }
                        }
                        let local_diff: f64 = resp
                            .next_owned
                            .iter()
                            .zip(owned_vals.iter())
                            .map(|(a, b)| (a - b).abs() as f64)
                            .sum();
                        let diff_red = transport.all_reduce_f64(&[local_diff], ReduceOp::Sum)?;
                        owned_vals = resp.next_owned;
                        residual = diff_red[0] as f32;
                    } else {
                        let reduced = transport.all_reduce_f64(
                            &[resp.local_l1_diff, resp.local_dangling_sum],
                            ReduceOp::Sum,
                        )?;
                        owned_vals = resp.next_owned;
                        residual = reduced[0] as f32;
                        dangling_sum = reduced[1];
                    }

                    if residual <= tol {
                        break;
                    }
                }

                Ok((shard.start_node, owned_vals, iters, residual))
            }));
        }

        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| Error::Internal("inproc distributed worker panicked".into()))?
            })
            .collect()
    });

    let mut scores = vec![0.0_f32; n];
    let mut final_iters = 0_u32;
    let mut final_res = 0.0_f32;
    for item in worker_results {
        let (start, part, iters, res) = item?;
        scores[start..(start + part.len())].copy_from_slice(&part);
        final_iters = iters;
        final_res = res;
    }

    Ok(PageRankResult {
        scores,
        iterations: final_iters,
        residual_l1: final_res,
    })
}

impl AnalyticsPlugin for DistributedClusterPlugin {
    fn name(&self) -> &str {
        &self.name
    }

    fn tier(&self) -> BackendTier {
        BackendTier::Distributed
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        match &self.mode {
            ClusterMode::InProc { .. } => Ok(()),
            ClusterMode::TcpPeers { pool } => {
                for r in 0..pool.len() {
                    pool.call(
                        r,
                        OP_PING,
                        0,
                        &[],
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )
                    .map_err(|e| e.to_string())?;
                }
                Ok(())
            }
        }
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
                let arg_bytes = encode_degree_req(weighted, n);
                let parts: Vec<(usize, Vec<f32>)> = fanout_peers(pool.len(), |r| {
                    let resp = pool.call(
                        r,
                        OP_DEGREE_SHARD,
                        job_id,
                        &arg_bytes,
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
        let n = g.num_nodes();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut labels: Vec<u32> = (0..(n as u32)).collect();

        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let shards = self.build_inproc_shards(g)?;
                let mesh = InProcTransport::create_mesh(*world_size)?;
                loop {
                    let all_props: Vec<Vec<(u32, u32)>> = shards
                        .par_iter()
                        .map(|sh| execute_wcc_relax(local_engine, sh, &labels))
                        .collect::<Result<Vec<_>>>()?;
                    let mut changed = 0_u64;
                    for props in all_props {
                        for (v, cand) in props {
                            if cand < labels[v as usize] {
                                labels[v as usize] = cand;
                                changed += 1;
                            }
                        }
                    }
                    let _ = mesh[0].stats();
                    self.messages_sent
                        .fetch_add(*world_size as u64, Ordering::Relaxed);
                    if changed == 0 {
                        break;
                    }
                    for u in 0..n {
                        let p = labels[u] as usize;
                        labels[u] = labels[p];
                    }
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _job_guard, _metas) = self.install_tcp_shards(pool, g)?;
                let world_size = pool.len();

                loop {
                    let lbl_bytes = encode_u32_slice_payload(&labels);
                    let all_props: Vec<Vec<(u32, u32)>> = fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_WCC_RELAX,
                            job_id,
                            &lbl_bytes,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_u32_pairs_payload(&resp)
                    })?;

                    let mut changed = 0_u64;
                    for props in all_props {
                        for (v, cand) in props {
                            if cand < labels[v as usize] {
                                labels[v as usize] = cand;
                                changed += 1;
                            }
                        }
                    }
                    if changed == 0 {
                        break;
                    }
                    for u in 0..n {
                        let p = labels[u] as usize;
                        labels[u] = labels[p];
                    }
                }
            }
        }

        compact_labels_inplace(&mut labels);
        Ok(labels)
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        let n = g.num_nodes();
        if (source as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "BFS source {} >= num_nodes {}",
                source, n
            )));
        }
        let world_size = self.world_size();
        let mut dist = vec![UNREACHABLE_HOP; n];
        dist[source as usize] = 0;
        let mut frontier = vec![source];
        let mut depth = 0_u32;

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                while !frontier.is_empty() {
                    let mut per_worker_frontiers = vec![Vec::new(); world_size];
                    for &u in &frontier {
                        let owner = GraphPartitionShard::owner_of(u, n, world_size);
                        per_worker_frontiers[owner].push(u);
                    }
                    let discovered_lists: Vec<Vec<u32>> = shards
                        .par_iter()
                        .enumerate()
                        .map(|(r, sh)| -> Result<Vec<u32>> {
                            if per_worker_frontiers[r].is_empty() {
                                Ok(Vec::new())
                            } else {
                                execute_bfs_expand(
                                    local_engine,
                                    sh,
                                    depth,
                                    &per_worker_frontiers[r],
                                )
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;

                    let mut next_frontier = Vec::new();
                    for list in discovered_lists {
                        for v in list {
                            if dist[v as usize] == UNREACHABLE_HOP {
                                dist[v as usize] = depth + 1;
                                next_frontier.push(v);
                            }
                        }
                    }
                    frontier = next_frontier;
                    depth += 1;
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _job_guard, _metas) = self.install_tcp_shards(pool, g)?;

                while !frontier.is_empty() {
                    let mut per_worker_frontiers = vec![Vec::new(); world_size];
                    for &u in &frontier {
                        let owner = GraphPartitionShard::owner_of(u, n, world_size);
                        per_worker_frontiers[owner].push(u);
                    }

                    // Only contact workers that actually own active frontier vertices!
                    let active_ranks: Vec<usize> = (0..world_size)
                        .filter(|&r| !per_worker_frontiers[r].is_empty())
                        .collect();
                    let discovered_lists: Vec<Vec<u32>> =
                        fanout_peers(active_ranks.len(), |idx| {
                            let r = active_ranks[idx];
                            let req = encode_bfs_req(depth, &per_worker_frontiers[r]);
                            let resp = pool.call(
                                r,
                                OP_BFS_EXPAND,
                                job_id,
                                &req,
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            decode_u32_vec_payload(&resp)
                        })?;

                    let mut next_frontier = Vec::new();
                    for list in discovered_lists {
                        for v in list {
                            if dist[v as usize] == UNREACHABLE_HOP {
                                dist[v as usize] = depth + 1;
                                next_frontier.push(v);
                            }
                        }
                    }
                    frontier = next_frontier;
                    depth += 1;
                }
            }
        }

        Ok(dist)
    }

    fn implicit_ppr(
        &self,
        features: &FeatureView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        if !(0.0..1.0).contains(&alpha) {
            return Err(Error::InvalidArgument(format!(
                "damping factor alpha {} must lie in [0.0, 1.0)",
                alpha
            )));
        }
        if seeds.is_empty() {
            return Err(Error::InvalidArgument("seed_nodes cannot be empty".into()));
        }
        let (num_nodes, num_entities, idf_weights): (usize, usize, &[f32]) = match features {
            FeatureView::InMemory(b) => (b.num_nodes, b.num_entities, &b.idf_weights),
            FeatureView::DiskSharded(c) => (c.num_nodes, c.num_entities, &c.idf_weights),
        };
        if num_nodes == 0 {
            return Ok(ImplicitPprResult {
                node_scores: Vec::new(),
                entity_scores: vec![0.0; num_entities],
                iterations: 0,
                residual_l1: 0.0,
            });
        }

        let mut seed_vec = vec![0.0_f32; num_nodes];
        for &sid in seeds {
            let idx = sid as usize;
            if idx >= num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "seed node {} exceeds num_nodes {}",
                    sid, num_nodes
                )));
            }
            seed_vec[idx] += 1.0;
        }
        let total_seed_mass: f32 = seed_vec.iter().sum();
        for v in &mut seed_vec {
            *v /= total_seed_mass;
        }

        let world_size = self.world_size();
        let part_nodes = num_nodes.div_ceil(world_size).max(1);
        let tiles: Vec<EntityTileShard> = (0..world_size)
            .filter_map(|r| {
                let start = r * part_nodes;
                if start >= num_nodes {
                    None
                } else {
                    Some(match features {
                        FeatureView::InMemory(b) => b.slice_tile(start, part_nodes),
                        FeatureView::DiskSharded(c) => c.slice_tile(start, part_nodes),
                    })
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mut cur_x = seed_vec.clone();
        let mut next_x = vec![0.0_f32; num_nodes];
        let mut entity_z = vec![0.0_f32; num_entities];
        let mut z_scaled = vec![0.0_f32; num_entities];
        let mut executed_iters = 0_u32;
        let mut residual = f32::MAX;

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let bshards: Vec<LocalBipartiteShard> = tiles
                    .into_iter()
                    .map(|tile| {
                        let s = tile.start_node_id as usize;
                        let e = s + tile.num_nodes;
                        LocalBipartiteShard {
                            seed_slice: seed_vec[s..e].to_vec(),
                            idf_weights: idf_weights.to_vec(),
                            tile,
                            device_cache: Arc::new(std::sync::OnceLock::new()),
                        }
                    })
                    .collect();
                let mut entity_df = vec![0_u32; num_entities];
                for bsh in &bshards {
                    for (e_idx, c) in compute_bipartite_shard_df(bsh).into_iter().enumerate() {
                        entity_df[e_idx] += c;
                    }
                }
                let inv_entity_df: Vec<f32> = entity_df
                    .iter()
                    .map(|&df| if df > 0 { 1.0 / (df as f32) } else { 0.0 })
                    .collect();

                for iter in 0..max_iters.max(1) {
                    let scatters: Vec<(Vec<f32>, f32)> = bshards
                        .par_iter()
                        .map(|bsh| {
                            let s = bsh.tile.start_node_id as usize;
                            let e = s + bsh.tile.num_nodes;
                            execute_bipartite_scatter(local_engine, bsh, &cur_x[s..e])
                        })
                        .collect::<Result<Vec<_>>>()?;
                    entity_z.fill(0.0);
                    let mut dangling_mass = 0.0_f32;
                    for (part_z, d_mass) in scatters {
                        dangling_mass += d_mass;
                        for (dst, val) in entity_z.iter_mut().zip(part_z) {
                            *dst += val;
                        }
                    }
                    for ((oz, &z), &inv_df) in z_scaled
                        .iter_mut()
                        .zip(entity_z.iter())
                        .zip(inv_entity_df.iter())
                    {
                        *oz = z * inv_df;
                    }
                    let restart_coeff = (1.0 - alpha) + alpha * dangling_mass;
                    let gathers: Vec<(usize, Vec<f32>, f32)> = bshards
                        .par_iter()
                        .map(|bsh| -> Result<(usize, Vec<f32>, f32)> {
                            let s = bsh.tile.start_node_id as usize;
                            let e = s + bsh.tile.num_nodes;
                            let (nx, diff) = execute_bipartite_gather(
                                local_engine,
                                bsh,
                                restart_coeff,
                                alpha,
                                &cur_x[s..e],
                                &z_scaled,
                            )?;
                            Ok((s, nx, diff))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut total_diff = 0.0_f32;
                    for (s, nx, diff) in gathers {
                        next_x[s..(s + nx.len())].copy_from_slice(&nx);
                        total_diff += diff;
                    }
                    self.messages_sent
                        .fetch_add((bshards.len() * 2) as u64, Ordering::Relaxed);
                    std::mem::swap(&mut cur_x, &mut next_x);
                    residual = total_diff;
                    executed_iters = iter + 1;
                    if residual <= tol_l1 {
                        break;
                    }
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                let _guard = RemoteJobGuard {
                    pool,
                    job_id,
                    tx_bytes: &self.tx_bytes,
                    rx_bytes: &self.rx_bytes,
                    messages_sent: &self.messages_sent,
                };
                let active_workers = tiles.len();
                let ranges: Vec<(usize, usize)> = tiles
                    .iter()
                    .map(|t| (t.start_node_id as usize, t.num_nodes))
                    .collect();

                let dfs: Vec<Vec<u32>> = fanout_peers(tiles.len(), |r| {
                    let tile = &tiles[r];
                    let s = tile.start_node_id as usize;
                    let e = s + tile.num_nodes;
                    let req = encode_install_bipartite_req(tile, idf_weights, &seed_vec[s..e]);
                    let resp = pool.call(
                        r % pool.len(),
                        OP_INSTALL_BIPARTITE_SHARD,
                        job_id,
                        &req,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_u32_vec_payload(&resp)
                })?;

                let mut entity_df = vec![0_u32; num_entities];
                for df_part in dfs {
                    for (e_idx, c) in df_part.into_iter().enumerate() {
                        entity_df[e_idx] += c;
                    }
                }
                let inv_entity_df: Vec<f32> = entity_df
                    .iter()
                    .map(|&df| if df > 0 { 1.0 / (df as f32) } else { 0.0 })
                    .collect();

                for iter in 0..max_iters.max(1) {
                    let scatters: Vec<(Vec<f32>, f64)> = fanout_peers(active_workers, |r| {
                        let (s, cnt) = ranges[r];
                        let req = encode_f32_slice_payload(&cur_x[s..(s + cnt)]);
                        let resp = pool.call(
                            r % pool.len(),
                            OP_BIPARTITE_SCATTER,
                            job_id,
                            &req,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_f32_vec_and_f64(&resp)
                    })?;

                    entity_z.fill(0.0);
                    let mut dangling_mass = 0.0_f32;
                    for (part_z, d_mass) in scatters {
                        dangling_mass += d_mass as f32;
                        for (dst, val) in entity_z.iter_mut().zip(part_z) {
                            *dst += val;
                        }
                    }
                    for ((oz, &z), &inv_df) in z_scaled
                        .iter_mut()
                        .zip(entity_z.iter())
                        .zip(inv_entity_df.iter())
                    {
                        *oz = z * inv_df;
                    }
                    let restart_coeff = (1.0 - alpha) + alpha * dangling_mass;

                    let gathers: Vec<(usize, Vec<f32>, f64)> = fanout_peers(active_workers, |r| {
                        let (s, cnt) = ranges[r];
                        let req = encode_bipartite_gather_req(
                            restart_coeff,
                            alpha,
                            &cur_x[s..(s + cnt)],
                            &z_scaled,
                        );
                        let resp = pool.call(
                            r % pool.len(),
                            OP_BIPARTITE_GATHER,
                            job_id,
                            &req,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        let (nx, diff) = decode_f32_vec_and_f64(&resp)?;
                        Ok((s, nx, diff))
                    })?;

                    let mut total_diff = 0.0_f32;
                    for (s, nx, diff) in gathers {
                        next_x[s..(s + nx.len())].copy_from_slice(&nx);
                        total_diff += diff as f32;
                    }
                    std::mem::swap(&mut cur_x, &mut next_x);
                    residual = total_diff;
                    executed_iters = iter + 1;
                    if residual <= tol_l1 {
                        break;
                    }
                }
            }
        }

        Ok(ImplicitPprResult {
            node_scores: cur_x,
            entity_scores: entity_z,
            iterations: executed_iters,
            residual_l1: residual,
        })
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> Result<HitsResult> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(HitsResult {
                hubs: Vec::new(),
                authorities: Vec::new(),
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        let init = 1.0 / ((n as f32).sqrt());
        let mut hubs = vec![init; n];
        let mut auth = vec![init; n];
        let mut iterations = 0_u32;
        let mut residual = f32::MAX;

        let normalize_l2 = |v: &mut [f32], l2_sq: f64| {
            if l2_sq > 1e-24 && l2_sq.is_finite() {
                let inv = (1.0 / l2_sq.sqrt()) as f32;
                for x in v.iter_mut() {
                    *x *= inv;
                }
            } else {
                v.fill(0.0);
            }
        };

        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let shards = self.build_inproc_shards(g)?;
                for iter in 0..max_iters.max(1) {
                    // 1. Authority step: next_auth = A^T * hubs
                    let auth_parts: Vec<(usize, PullStepResp)> = shards
                        .par_iter()
                        .map(|sh| -> Result<(usize, PullStepResp)> {
                            let mirror_values: Vec<f32> = sh
                                .mirror_gids
                                .iter()
                                .map(|&gid| hubs[gid as usize])
                                .collect();
                            let owned_values =
                                hubs[sh.start_node..(sh.start_node + sh.num_local_nodes)].to_vec();
                            let req = PullStepReq {
                                job_id: 0,
                                mode: PullStepMode::Eigenvector,
                                alpha: 1.0,
                                beta_base: 0.0,
                                mirror_values,
                                owned_values,
                                owned_teleport: None,
                            };
                            Ok((sh.start_node, execute_pull_step(local_engine, sh, &req)?))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut next_auth = vec![0.0_f32; n];
                    let mut auth_l2_sq = 0.0_f64;
                    for (s, resp) in auth_parts {
                        next_auth[s..(s + resp.next_owned.len())].copy_from_slice(&resp.next_owned);
                        auth_l2_sq += resp.local_l2_sq;
                    }
                    normalize_l2(&mut next_auth, auth_l2_sq);

                    // 2. Hub step: next_hubs = A * next_auth
                    let hub_parts: Vec<(usize, Vec<f32>, f64)> = shards
                        .par_iter()
                        .map(|sh| -> Result<(usize, Vec<f32>, f64)> {
                            let (nh, l2) = execute_forward_spmv_step(local_engine, sh, &next_auth)?;
                            Ok((sh.start_node, nh, l2))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut next_hubs = vec![0.0_f32; n];
                    let mut hub_l2_sq = 0.0_f64;
                    for (s, nh, l2) in hub_parts {
                        next_hubs[s..(s + nh.len())].copy_from_slice(&nh);
                        hub_l2_sq += l2;
                    }
                    normalize_l2(&mut next_hubs, hub_l2_sq);

                    self.messages_sent
                        .fetch_add((*world_size * 2) as u64, Ordering::Relaxed);

                    let dh: f32 = next_hubs
                        .iter()
                        .zip(hubs.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .sum();
                    let da: f32 = next_auth
                        .iter()
                        .zip(auth.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .sum();
                    residual = dh + da;
                    hubs = next_hubs;
                    auth = next_auth;
                    iterations = iter + 1;
                    if residual <= tol {
                        break;
                    }
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let (job_id, _guard, metas) = self.install_tcp_shards(pool, g)?;

                for iter in 0..max_iters.max(1) {
                    let auth_resps: Vec<PullStepResp> = fanout_peers(world_size, |r| {
                        let meta = &metas[r];
                        let mirror_values: Vec<f32> = meta
                            .mirror_gids
                            .iter()
                            .map(|&gid| hubs[gid as usize])
                            .collect();
                        let owned_values = hubs
                            [meta.start_node..(meta.start_node + meta.num_local_nodes)]
                            .to_vec();
                        let req = PullStepReq {
                            job_id,
                            mode: PullStepMode::Eigenvector,
                            alpha: 1.0,
                            beta_base: 0.0,
                            mirror_values,
                            owned_values,
                            owned_teleport: None,
                        };
                        let resp = pool.call(
                            r,
                            OP_PULL_STEP,
                            job_id,
                            &encode_pull_step_req(&req),
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_pull_step_resp(&resp)
                    })?;

                    let mut next_auth = vec![0.0_f32; n];
                    let mut auth_l2_sq = 0.0_f64;
                    for (r, resp) in auth_resps.into_iter().enumerate() {
                        let s = metas[r].start_node;
                        next_auth[s..(s + resp.next_owned.len())].copy_from_slice(&resp.next_owned);
                        auth_l2_sq += resp.local_l2_sq;
                    }
                    normalize_l2(&mut next_auth, auth_l2_sq);

                    let auth_payload = encode_f32_slice_payload(&next_auth);
                    let hub_resps: Vec<(Vec<f32>, f64)> = fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_FORWARD_SPMV_STEP,
                            job_id,
                            &auth_payload,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_f32_vec_and_f64(&resp)
                    })?;

                    let mut next_hubs = vec![0.0_f32; n];
                    let mut hub_l2_sq = 0.0_f64;
                    for (r, (nh, l2)) in hub_resps.into_iter().enumerate() {
                        let s = metas[r].start_node;
                        next_hubs[s..(s + nh.len())].copy_from_slice(&nh);
                        hub_l2_sq += l2;
                    }
                    normalize_l2(&mut next_hubs, hub_l2_sq);

                    let dh: f32 = next_hubs
                        .iter()
                        .zip(hubs.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .sum();
                    let da: f32 = next_auth
                        .iter()
                        .zip(auth.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .sum();
                    residual = dh + da;
                    hubs = next_hubs;
                    auth = next_auth;
                    iterations = iter + 1;
                    if residual <= tol {
                        break;
                    }
                }
            }
        }

        Ok(HitsResult {
            hubs,
            authorities: auth,
            iterations,
            residual_l1: residual,
        })
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, _delta: f32) -> Result<Vec<f32>> {
        let n = g.num_nodes();
        if (source as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "SSSP source {} >= num_nodes {}",
                source, n
            )));
        }
        let world_size = self.world_size();
        let mut dist = vec![f32::INFINITY; n];
        dist[source as usize] = 0.0;
        let mut active = vec![source];

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                for sh in &shards {
                    validate_nonneg_weights(sh)?;
                }
                while !active.is_empty() {
                    let mut per_worker: Vec<Vec<(u32, f32)>> = vec![Vec::new(); world_size];
                    for &u in &active {
                        let owner = GraphPartitionShard::owner_of(u, n, world_size);
                        per_worker[owner].push((u, dist[u as usize]));
                    }
                    let proposals: Vec<Vec<(u32, f32)>> = shards
                        .par_iter()
                        .enumerate()
                        .map(|(r, sh)| -> Result<Vec<(u32, f32)>> {
                            if per_worker[r].is_empty() {
                                Ok(Vec::new())
                            } else {
                                execute_sssp_relax(local_engine, sh, &per_worker[r])
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut next_active = Vec::new();
                    for list in proposals {
                        for (v, cand) in list {
                            if cand + 1e-7 < dist[v as usize] {
                                dist[v as usize] = cand;
                                next_active.push(v);
                            }
                        }
                    }
                    next_active.sort_unstable();
                    next_active.dedup();
                    active = next_active;
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _guard, _metas) = self.install_tcp_shards(pool, g)?;
                let _ = fanout_peers(world_size, |r| {
                    let _ = pool.call(
                        r,
                        OP_SSSP_CHECK_NONNEG,
                        job_id,
                        &[],
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    Ok(())
                })?;

                while !active.is_empty() {
                    let mut per_worker: Vec<Vec<(u32, f32)>> = vec![Vec::new(); world_size];
                    for &u in &active {
                        let owner = GraphPartitionShard::owner_of(u, n, world_size);
                        per_worker[owner].push((u, dist[u as usize]));
                    }
                    let active_ranks: Vec<usize> = (0..world_size)
                        .filter(|&r| !per_worker[r].is_empty())
                        .collect();
                    let proposals: Vec<Vec<(u32, f32)>> =
                        fanout_peers(active_ranks.len(), |idx| {
                            let r = active_ranks[idx];
                            let req = encode_u32_f32_pairs(&per_worker[r]);
                            let resp = pool.call(
                                r,
                                OP_SSSP_RELAX,
                                job_id,
                                &req,
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            decode_u32_f32_pairs(&resp)
                        })?;

                    let mut next_active = Vec::new();
                    for list in proposals {
                        for (v, cand) in list {
                            if cand + 1e-7 < dist[v as usize] {
                                dist[v as usize] = cand;
                                next_active.push(v);
                            }
                        }
                    }
                    next_active.sort_unstable();
                    next_active.dedup();
                    active = next_active;
                }
            }
        }

        Ok(dist)
    }

    fn k_core(&self, g: &GraphView<'_>) -> Result<Vec<u32>> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut core = vec![0_u32; n];

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                let syms: Vec<LocalSymShard> = shards
                    .par_iter()
                    .map(LocalSymShard::from_partition_shard)
                    .collect();
                for sym in &syms {
                    core[sym.start_node..(sym.start_node + sym.num_local_nodes)]
                        .copy_from_slice(&sym.simple_deg);
                }
                loop {
                    let steps: Vec<(usize, Vec<u32>, u64)> = syms
                        .par_iter()
                        .map(|sym| -> Result<(usize, Vec<u32>, u64)> {
                            let (next_part, ch) =
                                execute_kcore_hindex_step(local_engine, sym, &core)?;
                            Ok((sym.start_node, next_part, ch))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut total_changed = 0_u64;
                    for (s, next_part, ch) in steps {
                        core[s..(s + next_part.len())].copy_from_slice(&next_part);
                        total_changed += ch;
                    }
                    self.messages_sent
                        .fetch_add(syms.len() as u64, Ordering::Relaxed);
                    if total_changed == 0 {
                        break;
                    }
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let (job_id, _guard, metas) = self.install_tcp_shards(pool, g)?;
                let init_degs: Vec<Vec<u32>> = fanout_peers(world_size, |r| {
                    let resp = pool.call(
                        r,
                        OP_UNDIR_DEG_SHARD,
                        job_id,
                        &[],
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_u32_vec_payload(&resp)
                })?;
                for (r, deg_part) in init_degs.into_iter().enumerate() {
                    let s = metas[r].start_node;
                    core[s..(s + deg_part.len())].copy_from_slice(&deg_part);
                }

                loop {
                    let payload = encode_u32_slice_payload(&core);
                    let steps: Vec<(Vec<u32>, u64)> = fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_KCORE_HINDEX_STEP,
                            job_id,
                            &payload,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_u32_vec_and_u64(&resp)
                    })?;
                    let mut total_changed = 0_u64;
                    for (r, (next_part, ch)) in steps.into_iter().enumerate() {
                        let s = metas[r].start_node;
                        core[s..(s + next_part.len())].copy_from_slice(&next_part);
                        total_changed += ch;
                    }
                    if total_changed == 0 {
                        break;
                    }
                }
            }
        }

        Ok(core)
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
        let n = g.num_nodes();
        if n == 0 {
            return Ok(CommunityResult {
                labels: Vec::new(),
                num_communities: 0,
                modularity: 0.0,
            });
        }
        let mut cur_labels: Vec<u32> = (0..(n as u32)).collect();
        let mut next_labels = cur_labels.clone();

        let finalize_modularity = |parts: Vec<(Vec<f64>, Vec<f64>, f64)>, num_comm: usize| -> f64 {
            let mut internal_w = vec![0.0_f64; num_comm];
            let mut tot_strength = vec![0.0_f64; num_comm];
            let mut total_edge_weight = 0.0_f64;
            for (iw, ts, lw) in parts {
                total_edge_weight += lw;
                for c in 0..num_comm {
                    internal_w[c] += iw[c];
                    tot_strength[c] += ts[c];
                }
            }
            if total_edge_weight <= 0.0 {
                return 0.0;
            }
            let inv_2m = 1.0 / total_edge_weight;
            let mut q = 0.0_f64;
            for c in 0..num_comm {
                let e_c = internal_w[c] * inv_2m;
                let a_c = tot_strength[c] * inv_2m;
                q += e_c - a_c * a_c;
            }
            q
        };

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                let syms: Vec<LocalSymShard> = shards
                    .par_iter()
                    .map(LocalSymShard::from_partition_shard)
                    .collect();

                for iter in 0..max_iters.max(1) {
                    let steps: Vec<(usize, Vec<u32>, u64)> = syms
                        .par_iter()
                        .map(|sym| -> Result<(usize, Vec<u32>, u64)> {
                            let (nl, ch) = execute_lpa_step(local_engine, sym, iter, &cur_labels)?;
                            Ok((sym.start_node, nl, ch))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut changed = 0_u64;
                    for (s, nl, ch) in steps {
                        next_labels[s..(s + nl.len())].copy_from_slice(&nl);
                        changed += ch;
                    }
                    self.messages_sent
                        .fetch_add(syms.len() as u64, Ordering::Relaxed);
                    std::mem::swap(&mut cur_labels, &mut next_labels);
                    if changed == 0 {
                        break;
                    }
                }

                let num_communities = compact_labels_inplace(&mut cur_labels);
                let mod_parts: Vec<(Vec<f64>, Vec<f64>, f64)> = syms
                    .par_iter()
                    .map(|sym| {
                        execute_modularity_shard(local_engine, sym, num_communities, &cur_labels)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let modularity = finalize_modularity(mod_parts, num_communities);
                Ok(CommunityResult {
                    labels: cur_labels,
                    num_communities,
                    modularity,
                })
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let (job_id, _guard, metas) = self.install_tcp_shards(pool, g)?;

                for iter in 0..max_iters.max(1) {
                    let req = encode_bfs_req(iter, &cur_labels);
                    let steps: Vec<(Vec<u32>, u64)> = fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_LPA_STEP,
                            job_id,
                            &req,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_u32_vec_and_u64(&resp)
                    })?;

                    let mut changed = 0_u64;
                    for (r, (nl, ch)) in steps.into_iter().enumerate() {
                        let s = metas[r].start_node;
                        next_labels[s..(s + nl.len())].copy_from_slice(&nl);
                        changed += ch;
                    }
                    std::mem::swap(&mut cur_labels, &mut next_labels);
                    if changed == 0 {
                        break;
                    }
                }

                let num_communities = compact_labels_inplace(&mut cur_labels);
                let mod_req = encode_bfs_req(num_communities as u32, &cur_labels);
                let mod_parts: Vec<(Vec<f64>, Vec<f64>, f64)> = fanout_peers(world_size, |r| {
                    let resp = pool.call(
                        r,
                        OP_MODULARITY_SHARD,
                        job_id,
                        &mod_req,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_modularity_resp(&resp)
                })?;
                let modularity = finalize_modularity(mod_parts, num_communities);
                Ok(CommunityResult {
                    labels: cur_labels,
                    num_communities,
                    modularity,
                })
            }
        }
    }

    fn triangles(&self, g: &GraphView<'_>) -> Result<TriangleResult> {
        let n = g.num_nodes();
        if n == 0 {
            return Ok(TriangleResult {
                total_triangles: 0,
                per_node_triangles: Vec::new(),
                local_clustering: Vec::new(),
                average_clustering: 0.0,
                transitivity: 0.0,
            });
        }
        let mut simple_deg = vec![0_u32; n];
        let mut per_node_triangles = vec![0_u64; n];
        let mut total_triangles = 0_u64;

        let pack_mirror_dag_rows = |mirror_vids: &[u32],
                                    all_dags: &[(usize, Vec<usize>, Vec<u32>)]|
         -> (Vec<usize>, Vec<u32>) {
            let world_size = all_dags.len();
            let mut m_indptr = Vec::with_capacity(mirror_vids.len() + 1);
            m_indptr.push(0);
            let mut m_indices = Vec::new();
            for &vid in mirror_vids {
                let owner = GraphPartitionShard::owner_of(vid, n, world_size);
                let (start, ref ip, ref idx) = all_dags[owner];
                let lv = (vid as usize) - start;
                m_indices.extend_from_slice(&idx[ip[lv]..ip[lv + 1]]);
                m_indptr.push(m_indices.len());
            }
            (m_indptr, m_indices)
        };

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let shards = self.build_inproc_shards(g)?;
                let syms: Vec<LocalSymShard> = shards
                    .par_iter()
                    .map(LocalSymShard::from_partition_shard)
                    .collect();
                for sym in &syms {
                    simple_deg[sym.start_node..(sym.start_node + sym.num_local_nodes)]
                        .copy_from_slice(&sym.simple_deg);
                }
                let dags: Vec<_> = syms
                    .par_iter()
                    .map(|sym| build_local_dag_shard(sym, &simple_deg))
                    .collect();
                let exported: Vec<(usize, Vec<usize>, Vec<u32>)> = dags
                    .iter()
                    .map(|d| (d.start_node, d.dag_indptr.clone(), d.dag_indices.clone()))
                    .collect();
                let results: Vec<(u64, Vec<(u32, u64)>)> = dags
                    .par_iter()
                    .map(|d| {
                        let (mip, midx) = pack_mirror_dag_rows(&d.mirror_vids, &exported);
                        execute_triangles_shard(local_engine, d, n, &mip, &midx)
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (lt, incs) in results {
                    total_triangles += lt;
                    for (vid, c) in incs {
                        per_node_triangles[vid as usize] += c;
                    }
                }
                self.messages_sent
                    .fetch_add((syms.len() * 3) as u64, Ordering::Relaxed);
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let (job_id, _guard, metas) = self.install_tcp_shards(pool, g)?;

                let deg_parts: Vec<Vec<u32>> = fanout_peers(world_size, |r| {
                    let resp = pool.call(
                        r,
                        OP_UNDIR_DEG_SHARD,
                        job_id,
                        &[],
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_u32_vec_payload(&resp)
                })?;
                for (r, dp) in deg_parts.into_iter().enumerate() {
                    let s = metas[r].start_node;
                    simple_deg[s..(s + dp.len())].copy_from_slice(&dp);
                }

                let deg_payload = encode_u32_slice_payload(&simple_deg);
                let dag_exports: Vec<(Vec<usize>, Vec<u32>, Vec<u32>)> =
                    fanout_peers(world_size, |r| {
                        let resp = pool.call(
                            r,
                            OP_EXPORT_DAG_SHARD,
                            job_id,
                            &deg_payload,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        decode_dag_export_resp(&resp)
                    })?;

                let mut mirror_lists = Vec::with_capacity(world_size);
                let mut all_dags = Vec::with_capacity(world_size);
                for (r, (ip, idx, mv)) in dag_exports.into_iter().enumerate() {
                    mirror_lists.push(mv);
                    all_dags.push((metas[r].start_node, ip, idx));
                }

                let tri_resps: Vec<(u64, Vec<(u32, u64)>)> = fanout_peers(world_size, |r| {
                    let (mip, midx) = pack_mirror_dag_rows(&mirror_lists[r], &all_dags);
                    let req = encode_triangles_req(n, &mip, &midx);
                    let resp = pool.call(
                        r,
                        OP_TRIANGLES_SHARD,
                        job_id,
                        &req,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_triangles_resp(&resp)
                })?;

                for (lt, incs) in tri_resps {
                    total_triangles += lt;
                    for (vid, c) in incs {
                        per_node_triangles[vid as usize] += c;
                    }
                }
            }
        }

        let mut local_clustering = Vec::with_capacity(n);
        let mut sum_cc = 0.0_f64;
        let mut total_triplets = 0_u64;
        for u in 0..n {
            let d = simple_deg[u] as u64;
            let t = per_node_triangles[u];
            if d >= 2 {
                let pairs = d * (d - 1) / 2;
                total_triplets += pairs;
                let cc = ((t as f64) / (pairs as f64)).min(1.0);
                local_clustering.push(cc as f32);
                sum_cc += cc;
            } else {
                local_clustering.push(0.0);
            }
        }
        let average_clustering = sum_cc / (n as f64);
        let transitivity = if total_triplets > 0 {
            (((3 * total_triangles) as f64) / (total_triplets as f64)).min(1.0)
        } else {
            0.0
        };

        Ok(TriangleResult {
            total_triangles,
            per_node_triangles,
            local_clustering,
            average_clustering,
            transitivity,
        })
    }

    fn propagate(&self, g: &GraphView<'_>, spec: &PropagateSpec) -> Result<PropagateResult> {
        let _ = TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY;
        validate_distributed_propagate_spec(&self.name, spec)?;
        let n = g.num_nodes();
        let channels = spec.channels.max(1);
        if n == 0 {
            return Ok(PropagateResult {
                states: Vec::new(),
                channels,
                iterations: 0,
                residual_l1: 0.0,
            });
        }
        if spec.init_state.len() != n * channels {
            return Err(Error::InvalidArgument(format!(
                "PropagateSpec init_state length {} != num_nodes ({}) * channels ({})",
                spec.init_state.len(),
                n,
                channels
            )));
        }
        if let Some(ref nt) = spec.node_features
            && nt.num_nodes != n
        {
            return Err(Error::InvalidArgument(format!(
                "PropagateSpec node_features num_nodes {} != graph num_nodes {}",
                nt.num_nodes, n
            )));
        }

        // Gather global vertex degree statistics (`out_deg`, `in_deg`, `out_wsum`) in O(N + |E|) without OOC OOM:
        let (global_out_degs, global_in_degs, global_out_wsums) = match g.storage {
            GraphStorageView::InMemory(frag) => {
                let csr = &frag.csr;
                let csc = csr.incoming_csc();
                let mut ws = vec![0.0_f32; n];
                for u in 0..n {
                    let s = csr.indptr[u] as usize;
                    let e = csr.indptr[u + 1] as usize;
                    ws[u] = csr.weights[s..e].iter().copied().sum();
                }
                (csr.degrees.clone(), csc.in_degrees.clone(), ws)
            }
            GraphStorageView::DiskScanned(cat) => {
                let mut od = vec![0_u32; n];
                let mut id = vec![0_u32; n];
                let mut ws = vec![0.0_f32; n];
                cat.stream_chunks_ping_pong(|chunk| {
                    for local_u in 0..chunk.num_nodes {
                        let u = chunk.start_node + local_u;
                        let s = chunk.indptr[local_u] as usize;
                        let e = chunk.indptr[local_u + 1] as usize;
                        od[u] = (e - s) as u32;
                        let mut sum_w = 0.0_f32;
                        for pos in s..e {
                            id[chunk.indices[pos] as usize] += 1;
                            sum_w += chunk.weights[pos];
                        }
                        ws[u] = sum_w;
                    }
                    Ok(())
                })?;
                (od, id, ws)
            }
        };

        // Traffic model (`TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY`):
        // - Per superstep: P messages, byte volume O(|V_boundary| * C + N * C), strictly linear in
        //   partition cut boundary vertices `boundary_gids` (never broadcasting full N * C state per worker).
        match &self.mode {
            ClusterMode::InProc {
                world_size,
                local_engine,
            } => {
                let shards = self.build_inproc_shards(g)?;
                let mesh = InProcTransport::create_mesh(*world_size)?;
                let syms: Vec<Option<LocalSymShard>> = shards
                    .par_iter()
                    .map(|sh| {
                        (spec.direction == PropagateDirection::Undirected)
                            .then(|| LocalSymShard::from_partition_shard(sh))
                    })
                    .collect();
                let jobs: Vec<LocalPropagateJob> = (0..shards.len())
                    .map(|r| {
                        LocalPropagateJob::new(
                            spec.clone(),
                            &shards[r],
                            syms[r].as_ref(),
                            global_out_degs.clone(),
                            global_in_degs.clone(),
                            global_out_wsums.clone(),
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;

                let mut global_states = spec.init_state.clone();
                let mut executed_iters = 0_u32;
                let mut residual = f32::MAX;

                for iter in 0..spec.max_iters.max(1) {
                    let step_outs: Vec<(usize, Vec<f32>, f64, u64)> =
                        fanout_peers(shards.len(), |r| {
                            let b_gids = &jobs[r].boundary_gids;
                            let mut b_vals = Vec::with_capacity(b_gids.len() * channels);
                            for &gid in b_gids {
                                let g_idx = gid as usize;
                                b_vals.extend_from_slice(
                                    &global_states[(g_idx * channels)..((g_idx + 1) * channels)],
                                );
                            }
                            let wire_bytes = (b_vals.len() * 4) as u64;
                            let (next_owned, local_diff) = execute_propagate_step(
                                local_engine,
                                &jobs[r],
                                &shards[r],
                                syms[r].as_ref(),
                                iter,
                                &b_vals,
                            )?;
                            let _ = mesh[r].barrier();
                            Ok((shards[r].start_node, next_owned, local_diff, wire_bytes))
                        })?;

                    let mut total_diff = 0.0_f64;
                    let mut round_bytes = 0_u64;
                    for (start_node, next_owned, ldiff, wb) in step_outs {
                        let s_off = start_node * channels;
                        global_states[s_off..(s_off + next_owned.len())]
                            .copy_from_slice(&next_owned);
                        total_diff += ldiff;
                        round_bytes += wb + (next_owned.len() * 4) as u64;
                    }
                    self.tx_bytes.fetch_add(round_bytes, Ordering::Relaxed);
                    self.rx_bytes.fetch_add(round_bytes, Ordering::Relaxed);
                    self.messages_sent
                        .fetch_add(shards.len() as u64, Ordering::Relaxed);

                    residual = total_diff as f32;
                    executed_iters = iter + 1;
                    if residual <= spec.tol_l1 {
                        break;
                    }
                }
                self.record_inproc_stats(&mesh);
                Ok(PropagateResult {
                    states: global_states,
                    channels,
                    iterations: executed_iters,
                    residual_l1: residual,
                })
            }
            ClusterMode::TcpPeers { pool } => {
                let world_size = pool.len();
                let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;
                let setup_payload = encode_install_propagate_req(
                    spec,
                    &global_out_degs,
                    &global_in_degs,
                    &global_out_wsums,
                )?;
                let boundary_lists: Vec<Vec<u32>> = fanout_peers(world_size, |r| {
                    let resp = pool.call(
                        r,
                        OP_INSTALL_PROPAGATE_JOB,
                        job_id,
                        &setup_payload,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    decode_u32_vec_payload(&resp)
                })?;

                let mut global_states = spec.init_state.clone();
                let mut executed_iters = 0_u32;
                let mut residual = f32::MAX;

                for iter in 0..spec.max_iters.max(1) {
                    let step_outs: Vec<(usize, Vec<f32>, f64)> = fanout_peers(world_size, |r| {
                        let b_gids = &boundary_lists[r];
                        let mut b_vals = Vec::with_capacity(b_gids.len() * channels);
                        for &gid in b_gids {
                            let g_idx = gid as usize;
                            b_vals.extend_from_slice(
                                &global_states[(g_idx * channels)..((g_idx + 1) * channels)],
                            );
                        }
                        let req = encode_propagate_step_req(iter, &b_vals);
                        let resp = pool.call(
                            r,
                            OP_PROPAGATE_STEP,
                            job_id,
                            &req,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        let (next_owned, ldiff) = decode_f32_vec_and_f64(&resp)?;
                        Ok((metas[r].start_node, next_owned, ldiff))
                    })?;

                    let mut total_diff = 0.0_f64;
                    for (start_node, next_owned, ldiff) in step_outs {
                        let s_off = start_node * channels;
                        global_states[s_off..(s_off + next_owned.len())]
                            .copy_from_slice(&next_owned);
                        total_diff += ldiff;
                    }
                    residual = total_diff as f32;
                    executed_iters = iter + 1;
                    if residual <= spec.tol_l1 {
                        break;
                    }
                }

                Ok(PropagateResult {
                    states: global_states,
                    channels,
                    iterations: executed_iters,
                    residual_l1: residual,
                })
            }
        }
    }
}

impl DistributedFeatureBuilder for DistributedClusterPlugin {
    fn name(&self) -> &str {
        &self.name
    }

    fn build_similarity_graph(
        &self,
        features: &FeatureSet,
        opts: &BuildOpts,
        mode: SimilarityMode,
    ) -> Result<CsrGraph> {
        let total_nodes = features.num_nodes();
        if total_nodes == 0 {
            return CsrGraph::new(0, vec![0], Vec::new(), Vec::new());
        }
        let world_size = self.world_size();
        let part_nodes = total_nodes.div_ceil(world_size).max(1);
        let all_tiles: Vec<_> = (0..world_size)
            .filter_map(|r| {
                let start = r * part_nodes;
                if start >= total_nodes {
                    None
                } else {
                    Some(features.slice_tile(start, part_nodes))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let mesh = InProcTransport::create_mesh(all_tiles.len())?;
                let idf = features.idf_weights();
                let tiles: Vec<CsrGraph> = fanout_peers(all_tiles.len(), |r| {
                    let anchor = &all_tiles[r];
                    let mut ws =
                        TopKHeapWorkspace::new(anchor.start_node_id, anchor.num_nodes, opts.top_k)?;
                    let kernel_op = match mode {
                        SimilarityMode::Exact => tg_backend::KernelOp::Jaccard,
                        SimilarityMode::ApproxDoph => tg_backend::KernelOp::MinHash,
                    };
                    let kernel = tg_backend::global_registry().resolve_kernel(
                        local_engine,
                        kernel_op,
                        anchor.num_nodes * anchor.num_nodes,
                        opts.top_k,
                    )?;
                    for incoming in &all_tiles {
                        match mode {
                            SimilarityMode::Exact => kernel.jaccard_tile(
                                anchor,
                                incoming,
                                idf,
                                opts.threshold_tau,
                                &mut ws,
                            )?,
                            SimilarityMode::ApproxDoph => {
                                let sa = tg_backend::encode_doph_signatures(
                                    anchor,
                                    idf,
                                    tg_backend::DEFAULT_DOPH_SEED,
                                )?;
                                let sb = tg_backend::encode_doph_signatures(
                                    incoming,
                                    idf,
                                    tg_backend::DEFAULT_DOPH_SEED,
                                )?;
                                kernel.minhash_tile(&sa, &sb, opts.threshold_tau, &mut ws)?;
                            }
                        }
                    }
                    let _ = mesh[r].barrier();
                    ws.into_csr_tile()
                })?;
                self.tx_bytes.fetch_add(
                    all_tiles.iter().map(|t| t.size_bytes() as u64).sum::<u64>(),
                    Ordering::Relaxed,
                );
                self.messages_sent
                    .fetch_add(all_tiles.len() as u64, Ordering::Relaxed);
                CsrGraph::concat_tiles(&tiles)
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                let wires: Vec<FeatureShardWire> =
                    all_tiles.iter().map(FeatureShardWire::from_tile).collect();
                let idf_vec = features.idf_weights().to_vec();

                let csr_tiles: Vec<CsrGraph> = fanout_peers(wires.len(), |idx| {
                    let req = BuildTileReq {
                        top_k: opts.top_k,
                        threshold_tau: opts.threshold_tau,
                        mode,
                        idf_weights: idf_vec.clone(),
                        anchor_shard: wires[idx].clone(),
                        all_shards: wires.clone(),
                    };
                    let payload = encode_build_tile_req(&req);
                    let resp = pool.call(
                        idx % pool.len(),
                        OP_BUILD_SIM_TILE,
                        job_id,
                        &payload,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    let tile_wire = decode_csr_tile_wire(&resp)?;
                    CsrGraph::new_tile(
                        tile_wire.num_nodes,
                        tile_wire.indptr,
                        tile_wire.indices,
                        tile_wire.weights,
                    )
                })?;

                CsrGraph::concat_tiles(&csr_tiles)
            }
        }
    }

    fn build_cosine_knn_graph(&self, vectors: &VectorSet, opts: &BuildOpts) -> Result<CsrGraph> {
        let total_nodes = vectors.num_nodes();
        if total_nodes == 0 {
            return CsrGraph::new(0, vec![0], Vec::new(), Vec::new());
        }
        let world_size = self.world_size();
        let part_nodes = total_nodes.div_ceil(world_size).max(1);
        let all_tiles: Vec<_> = (0..world_size)
            .filter_map(|r| {
                let start = r * part_nodes;
                if start >= total_nodes {
                    None
                } else {
                    Some(vectors.slice_tile(start, part_nodes))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        match &self.mode {
            ClusterMode::InProc { local_engine, .. } => {
                let tiles: Vec<CsrGraph> = all_tiles
                    .par_iter()
                    .map(|anchor| -> Result<CsrGraph> {
                        let wire = execute_build_cosine_tile(
                            local_engine,
                            opts.top_k,
                            opts.threshold_tau,
                            anchor.clone(),
                            all_tiles.clone(),
                        )?;
                        CsrGraph::new_tile(wire.num_nodes, wire.indptr, wire.indices, wire.weights)
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.tx_bytes.fetch_add(
                    all_tiles
                        .iter()
                        .map(|t| (t.normalized_data.len() * 4) as u64)
                        .sum::<u64>(),
                    Ordering::Relaxed,
                );
                self.messages_sent
                    .fetch_add(all_tiles.len() as u64, Ordering::Relaxed);
                CsrGraph::concat_tiles(&tiles)
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                let csr_tiles: Vec<CsrGraph> = fanout_peers(all_tiles.len(), |idx| {
                    let payload = encode_build_cosine_req(
                        opts.top_k,
                        opts.threshold_tau,
                        &all_tiles[idx],
                        &all_tiles,
                    );
                    let resp = pool.call(
                        idx % pool.len(),
                        OP_BUILD_COSINE_TILE,
                        job_id,
                        &payload,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    let tile_wire = decode_csr_tile_wire(&resp)?;
                    CsrGraph::new_tile(
                        tile_wire.num_nodes,
                        tile_wire.indptr,
                        tile_wire.indices,
                        tile_wire.weights,
                    )
                })?;
                CsrGraph::concat_tiles(&csr_tiles)
            }
        }
    }

    fn build_custom_kernel_graph(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
    ) -> Result<CsrGraph> {
        let _ = TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL;
        let total_nodes = nodes.num_nodes;
        if total_nodes == 0 {
            let mut g = CsrGraph::new(0, vec![0], Vec::new(), Vec::new())?;
            g.directed = spec.direction != EdgeDirectionMode::Undirected;
            return Ok(g);
        }

        let mut attr_progs = Vec::with_capacity(spec.edge_attrs.len());
        for (name, expr) in &spec.edge_attrs {
            attr_progs.push((
                name.clone(),
                CompiledExpr::compile(expr, Some(nodes), None)?,
            ));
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
        let mut csr = match &self.mode {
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
                CsrGraph::concat_tiles(&tiles)?
            }
            ClusterMode::TcpPeers { pool } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                let tiles: Vec<CsrGraph> = fanout_peers(slices.len(), |idx| {
                    let (a_start, a_cnt) = slices[idx];
                    let payload = encode_build_kernel_tile_req(a_start, a_cnt, nodes, spec)?;
                    let resp = pool.call(
                        idx % pool.len(),
                        OP_BUILD_KERNEL_TILE,
                        job_id,
                        &payload,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    let wire = decode_csr_tile_wire(&resp)?;
                    CsrGraph::new_tile(wire.num_nodes, wire.indptr, wire.indices, wire.weights)
                })?;
                CsrGraph::concat_tiles(&tiles)?
            }
        };

        if spec.direction == EdgeDirectionMode::Undirected {
            csr = csr.to_undirected()?;
        } else {
            csr.directed = true;
        }
        csr.node_names.clone_from(&nodes.node_names);
        if !attr_progs.is_empty() {
            tg_runtime::attach_computed_edge_attrs(&mut csr, Some(nodes), None, &attr_progs)?;
        }
        Ok(csr)
    }
}
