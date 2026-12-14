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
    AnalyticsOp, AnalyticsPlugin, BackendTier, Engine, PageRankResult, SimilarityMode, Support,
    TopKHeapWorkspace, UNREACHABLE_HOP, compact_labels_inplace, register_analytics_plugin,
};
use tg_core::{CsrGraph, Error, Result};
use tg_model::{BackingKind, GraphStorageView, GraphView};
use tg_runtime::{
    BuildOpts, DistributedFeatureBuilder, FeatureSet, ensure_builtin_backends,
    register_distributed_builder,
};

use crate::partitioner::{
    GraphPartitionShard, Partitioner, RangePartitioner, load_partition_shard_from_catalog,
};
use crate::protocol::{
    BuildTileReq, FeatureShardWire, OP_BFS_EXPAND, OP_BUILD_SIM_TILE, OP_DEGREE_SHARD,
    OP_INSTALL_SHARD, OP_LOAD_DISK_SHARD, OP_PING, OP_PULL_STEP, OP_RELEASE_JOB, OP_WCC_RELAX,
    PullStepMode, PullStepReq, PullStepResp, ShardMeta, TcpConnectionPool, execute_bfs_expand,
    execute_degree_shard, execute_pull_step, execute_wcc_relax, normalize_peer_addr,
};
use crate::transport::{InProcTransport, ReduceOp, Transport, TransportStats};
use crate::wire::{
    decode_csr_tile_wire, decode_f32_vec_payload, decode_pull_checkpoint, decode_pull_step_resp,
    decode_shard_meta, decode_u32_pairs_payload, decode_u32_vec_payload, encode_bfs_req,
    encode_build_tile_req, encode_degree_req, encode_load_disk_shard_req, encode_partition_shard,
    encode_pull_checkpoint, encode_pull_step_req, encode_u32_slice_payload,
};

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
enum ClusterMode {
    InProc { world_size: usize },
    TcpPeers { pool: Arc<TcpConnectionPool> },
}

/// Configuration options for connecting to a TCP `tidegraphd` worker cluster.
#[derive(Debug, Clone)]
pub struct ClusterOptions {
    /// Worker TCP endpoints (`"host:port"` or `"tcp://host:port"`).
    pub peers: Vec<String>,
    /// Backend registry name (defaults to `"distributed"`).
    pub name: Option<String>,
    /// Optional shared-secret token; falls back to `TIDEGRAPH_CLUSTER_TOKEN` env var when `None`.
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
    pool: &'a TcpConnectionPool,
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
        std::env::var("TIDEGRAPH_CLUSTER_TOKEN")
            .ok()
            .filter(|s| !s.is_empty())
    });

    let backend_name = opts
        .name
        .as_deref()
        .unwrap_or("distributed")
        .trim()
        .to_ascii_lowercase();
    let pool = Arc::new(TcpConnectionPool::new(clean_peers, resolved_token));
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
/// [`InProcTransport`] under `name` (defaults to `"distributed"`).
pub fn register_inproc_cluster(world_size: usize, name: Option<&str>) -> Result<ClusterHandle> {
    ensure_builtin_backends();
    if world_size == 0 {
        return Err(Error::InvalidArgument("world_size must be >= 1".into()));
    }
    let backend_name = name.unwrap_or("distributed").trim().to_ascii_lowercase();
    let plugin = Arc::new(DistributedClusterPlugin {
        name: backend_name,
        mode: ClusterMode::InProc { world_size },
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
            ClusterMode::InProc { world_size } => *world_size,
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
        pool: &'a TcpConnectionPool,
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
                (0..world_size)
                    .into_par_iter()
                    .try_for_each(|r| -> Result<()> {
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
                    let direct_res: Result<Vec<ShardMeta>> = (0..world_size)
                        .into_par_iter()
                        .map(|r| -> Result<ShardMeta> {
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
                        })
                        .collect();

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
            ClusterMode::InProc { world_size } => {
                let shards = self.build_inproc_shards(g)?;
                let mesh = InProcTransport::create_mesh(*world_size)?;
                let res = run_inproc_pull(
                    &shards,
                    &mesh,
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
        pool: &TcpConnectionPool,
        g: &GraphView<'_>,
        mode: PullStepMode,
        teleport: Option<&[f32]>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let n = g.num_nodes();
        let world_size = pool.len();
        let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;

        let ckpt_path = self.checkpoint_dir.as_ref().map(|dir| {
            Self::checkpoint_file_path(dir, n, g.num_edges(), mode, alpha, teleport.is_some())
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

            let resps: Vec<PullStepResp> = (0..world_size)
                .into_par_iter()
                .map(|r| -> Result<PullStepResp> {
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
                })
                .collect::<Result<Vec<_>>>()?;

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
}

#[allow(clippy::too_many_arguments)]
fn run_inproc_pull(
    shards: &[GraphPartitionShard],
    mesh: &[Arc<InProcTransport>],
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
                    let mut resp = execute_pull_step(shard, &step_req);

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
            | AnalyticsOp::Bfs
            | AnalyticsOp::Wcc => Support::Full,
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
            ClusterMode::InProc { .. } => {
                let shards = self.build_inproc_shards(g)?;
                let parts: Vec<(usize, Vec<f32>)> = shards
                    .par_iter()
                    .map(|sh| (sh.start_node, execute_degree_shard(sh, weighted, n)))
                    .collect();
                for (start, vec_part) in parts {
                    out[start..(start + vec_part.len())].copy_from_slice(&vec_part);
                }
            }
            ClusterMode::TcpPeers { pool } => {
                let (job_id, _job_guard, metas) = self.install_tcp_shards(pool, g)?;
                let arg_bytes = encode_degree_req(weighted, n);
                let parts: Vec<(usize, Vec<f32>)> = (0..pool.len())
                    .into_par_iter()
                    .map(|r| -> Result<(usize, Vec<f32>)> {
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
                    })
                    .collect::<Result<Vec<_>>>()?;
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
        self.run_distributed_pull(g, PullStepMode::Katz, None, alpha, beta, max_iters, tol)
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
            ClusterMode::InProc { world_size } => {
                let shards = self.build_inproc_shards(g)?;
                let mesh = InProcTransport::create_mesh(*world_size)?;
                loop {
                    let all_props: Vec<Vec<(u32, u32)>> = shards
                        .par_iter()
                        .map(|sh| execute_wcc_relax(sh, &labels))
                        .collect();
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
                    let all_props: Vec<Vec<(u32, u32)>> = (0..world_size)
                        .into_par_iter()
                        .map(|r| -> Result<Vec<(u32, u32)>> {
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
                        })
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
            ClusterMode::InProc { .. } => {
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
                        .map(|(r, sh)| {
                            if per_worker_frontiers[r].is_empty() {
                                Vec::new()
                            } else {
                                execute_bfs_expand(sh, depth, &per_worker_frontiers[r])
                            }
                        })
                        .collect();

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
                    let discovered_lists: Vec<Vec<u32>> = active_ranks
                        .into_par_iter()
                        .map(|r| -> Result<Vec<u32>> {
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
        }

        Ok(dist)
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
            ClusterMode::InProc { .. } => {
                let mesh = InProcTransport::create_mesh(all_tiles.len())?;
                let idf = features.idf_weights();
                let tiles: Vec<CsrGraph> = all_tiles
                    .par_iter()
                    .enumerate()
                    .map(|(r, anchor)| -> Result<CsrGraph> {
                        let mut ws = TopKHeapWorkspace::new(
                            anchor.start_node_id,
                            anchor.num_nodes,
                            opts.top_k,
                        )?;
                        let kernel_op = match mode {
                            SimilarityMode::Exact => tg_backend::KernelOp::Jaccard,
                            SimilarityMode::ApproxDoph => tg_backend::KernelOp::MinHash,
                        };
                        let kernel = tg_backend::global_registry().resolve_kernel(
                            &Engine::Cpu,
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
                    })
                    .collect::<Result<Vec<_>>>()?;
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

                let csr_tiles: Vec<CsrGraph> = wires
                    .par_iter()
                    .enumerate()
                    .map(|(idx, anchor_wire)| -> Result<CsrGraph> {
                        let req = BuildTileReq {
                            top_k: opts.top_k,
                            threshold_tau: opts.threshold_tau,
                            mode,
                            idf_weights: idf_vec.clone(),
                            anchor_shard: anchor_wire.clone(),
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
                    })
                    .collect::<Result<Vec<_>>>()?;

                CsrGraph::concat_tiles(&csr_tiles)
            }
        }
    }
}
