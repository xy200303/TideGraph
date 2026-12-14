//! Pluggable distributed cluster plugin ([`DistributedClusterPlugin`] & [`ClusterHandle`])
//! registering into [`tg_backend::BackendRegistry`] and [`tg_runtime::register_distributed_builder`].
//!
//! Supports two zero-daemon execution backends under one unified interface:
//! 1. **Single-process raw TCP Worker Mesh (`connect_cluster`)**: talks directly to `tidegraphd`
//!    or `WorkerServer` endpoints without `tokio` / `gRPC` / artificial rate limiting.
//! 2. **Zero-socket In-Process Mesh (`register_inproc_cluster`)**: runs $P$ partitioned workers over
//!    [`InProcTransport`] with real sparse boundary exchanges for instant local / CI verification.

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

use crate::partitioner::{GraphPartitionShard, Partitioner, RangePartitioner};
use crate::protocol::{
    BuildTileReq, CsrTileWire, FeatureShardWire, OP_BFS_EXPAND, OP_BUILD_SIM_TILE, OP_DEGREE_SHARD,
    OP_INSTALL_SHARD, OP_PING, OP_PULL_STEP, OP_RELEASE_JOB, OP_WCC_RELAX, PullStepMode,
    PullStepReq, PullStepResp, execute_bfs_expand, execute_degree_shard, execute_pull_step,
    execute_wcc_relax, normalize_peer_addr, rpc_call,
};
use crate::transport::{InProcTransport, ReduceOp, Transport, TransportStats};

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
enum ClusterMode {
    InProc { world_size: usize },
    TcpPeers { peers: Vec<String> },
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
            ClusterMode::TcpPeers { peers } => peers.as_slice(),
        }
    }

    /// Verify connectivity to every configured worker.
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
    ensure_builtin_backends();
    if peers.is_empty() {
        return Err(Error::InvalidArgument(
            "connect_cluster requires at least one worker host:port".into(),
        ));
    }
    let clean_peers: Vec<String> = peers
        .into_iter()
        .map(|p| normalize_peer_addr(&p).to_string())
        .collect();
    if clean_peers.iter().any(|p| p.is_empty()) {
        return Err(Error::InvalidArgument(
            "worker address must not be empty".into(),
        ));
    }

    let backend_name = name.unwrap_or("distributed").trim().to_ascii_lowercase();
    let plugin = Arc::new(DistributedClusterPlugin {
        name: backend_name,
        mode: ClusterMode::TcpPeers { peers: clean_peers },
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
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    messages_sent: AtomicU64,
}

impl DistributedClusterPlugin {
    fn world_size(&self) -> usize {
        match &self.mode {
            ClusterMode::InProc { world_size } => *world_size,
            ClusterMode::TcpPeers { peers } => peers.len(),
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

    fn extract_csr<'a>(&self, g: &'a GraphView<'a>) -> Result<std::borrow::Cow<'a, CsrGraph>> {
        match g.storage {
            GraphStorageView::InMemory(frag) => Ok(std::borrow::Cow::Borrowed(frag.csr.as_ref())),
            GraphStorageView::DiskScanned(cat) => {
                Ok(std::borrow::Cow::Owned(cat.materialize_in_memory()?))
            }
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
        let csr = self.extract_csr(g)?;
        let n = csr.num_nodes;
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

        let shards = RangePartitioner.partition_csr(&csr, self.world_size())?;

        match &self.mode {
            ClusterMode::InProc { world_size } => {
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
            ClusterMode::TcpPeers { peers } => self.run_tcp_pull(
                peers,
                &shards,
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
        peers: &[String],
        shards: &[GraphPartitionShard],
        mode: PullStepMode,
        teleport: Option<&[f32]>,
        alpha: f32,
        beta_param: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        let n = shards[0].global_num_nodes;
        let world_size = peers.len();
        let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);

        // 1. Scatter partition shards in parallel over raw TCP:
        peers
            .par_iter()
            .zip(shards.par_iter())
            .try_for_each(|(addr, shard)| -> Result<()> {
                let bytes = serde_json::to_vec(shard)?;
                let _ = rpc_call(
                    addr,
                    OP_INSTALL_SHARD,
                    job_id,
                    &bytes,
                    &self.tx_bytes,
                    &self.rx_bytes,
                    &self.messages_sent,
                )?;
                Ok(())
            })?;

        let init_val = match mode {
            PullStepMode::PageRank => 1.0 / (n as f32),
            PullStepMode::Eigenvector => 1.0 / ((n as f32).sqrt()),
            PullStepMode::Katz => 0.0,
        };

        let mut global_scores = if let (PullStepMode::PageRank, Some(tp)) = (mode, teleport) {
            tp.to_vec()
        } else {
            vec![init_val; n]
        };

        let mut dangling_sum: f64 = shards
            .iter()
            .map(|sh| {
                (0..sh.num_local_nodes)
                    .filter(|&i| sh.local_out_weight_sums[i] <= 0.0)
                    .map(|i| global_scores[sh.start_node + i] as f64)
                    .sum::<f64>()
            })
            .sum();

        let mut executed_iters = 0_u32;
        let mut final_res = 0.0_f32;

        for iter in 1..=max_iters {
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
                    let sh = &shards[r];
                    let mirror_values: Vec<f32> = sh
                        .mirror_gids
                        .iter()
                        .map(|&gid| global_scores[gid as usize])
                        .collect();
                    let owned_values =
                        global_scores[sh.start_node..(sh.start_node + sh.num_local_nodes)].to_vec();
                    let owned_teleport = teleport
                        .map(|tp| tp[sh.start_node..(sh.start_node + sh.num_local_nodes)].to_vec());
                    let req = PullStepReq {
                        job_id,
                        mode,
                        alpha,
                        beta_base,
                        mirror_values,
                        owned_values,
                        owned_teleport,
                    };
                    let req_bytes = serde_json::to_vec(&req)?;
                    let resp_bytes = rpc_call(
                        &peers[r],
                        OP_PULL_STEP,
                        job_id,
                        &req_bytes,
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    )?;
                    Ok(serde_json::from_slice(&resp_bytes)?)
                })
                .collect::<Result<Vec<_>>>()?;

            let mut next_global = vec![0.0_f32; n];
            let mut total_l1 = 0.0_f64;
            let mut total_l2_sq = 0.0_f64;
            let mut next_dangling = 0.0_f64;

            for (r, resp) in resps.into_iter().enumerate() {
                let sh = &shards[r];
                next_global[sh.start_node..(sh.start_node + sh.num_local_nodes)]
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
            if final_res <= tol {
                break;
            }
        }

        for addr in peers {
            let _ = rpc_call(
                addr,
                OP_RELEASE_JOB,
                job_id,
                &[],
                &self.tx_bytes,
                &self.rx_bytes,
                &self.messages_sent,
            );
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
            ClusterMode::TcpPeers { peers } => {
                for addr in peers {
                    rpc_call(
                        addr,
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
        let csr = self.extract_csr(g)?;
        let n = csr.num_nodes;
        let shards = RangePartitioner.partition_csr(&csr, self.world_size())?;
        let mut out = vec![0.0_f32; n];

        match &self.mode {
            ClusterMode::InProc { .. } => {
                let parts: Vec<(usize, Vec<f32>)> = shards
                    .par_iter()
                    .map(|sh| (sh.start_node, execute_degree_shard(sh, weighted, n)))
                    .collect();
                for (start, vec_part) in parts {
                    out[start..(start + vec_part.len())].copy_from_slice(&vec_part);
                }
            }
            ClusterMode::TcpPeers { peers } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                let arg_bytes = serde_json::to_vec(&(weighted, n))?;
                let parts: Vec<(usize, Vec<f32>)> = peers
                    .par_iter()
                    .zip(shards.par_iter())
                    .map(|(addr, sh)| -> Result<(usize, Vec<f32>)> {
                        let sh_bytes = serde_json::to_vec(sh)?;
                        let _ = rpc_call(
                            addr,
                            OP_INSTALL_SHARD,
                            job_id,
                            &sh_bytes,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        let resp = rpc_call(
                            addr,
                            OP_DEGREE_SHARD,
                            job_id,
                            &arg_bytes,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        let _ = rpc_call(
                            addr,
                            OP_RELEASE_JOB,
                            job_id,
                            &[],
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        );
                        Ok((sh.start_node, serde_json::from_slice(&resp)?))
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
        let csr = self.extract_csr(g)?;
        let n = csr.num_nodes;
        if n == 0 {
            return Ok(Vec::new());
        }
        let shards = RangePartitioner.partition_csr(&csr, self.world_size())?;
        let mut labels: Vec<u32> = (0..(n as u32)).collect();

        match &self.mode {
            ClusterMode::InProc { world_size } => {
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
                    // Pointer jumping shortcut pass:
                    for u in 0..n {
                        let p = labels[u] as usize;
                        labels[u] = labels[p];
                    }
                }
            }
            ClusterMode::TcpPeers { peers } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                peers.par_iter().zip(shards.par_iter()).try_for_each(
                    |(addr, sh)| -> Result<()> {
                        let bytes = serde_json::to_vec(sh)?;
                        let _ = rpc_call(
                            addr,
                            OP_INSTALL_SHARD,
                            job_id,
                            &bytes,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        Ok(())
                    },
                )?;

                loop {
                    let lbl_bytes = serde_json::to_vec(&labels)?;
                    let all_props: Vec<Vec<(u32, u32)>> = peers
                        .par_iter()
                        .map(|addr| -> Result<Vec<(u32, u32)>> {
                            let resp = rpc_call(
                                addr,
                                OP_WCC_RELAX,
                                job_id,
                                &lbl_bytes,
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            Ok(serde_json::from_slice(&resp)?)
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

                for addr in peers {
                    let _ = rpc_call(
                        addr,
                        OP_RELEASE_JOB,
                        job_id,
                        &[],
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    );
                }
            }
        }

        compact_labels_inplace(&mut labels);
        Ok(labels)
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> Result<Vec<u32>> {
        let csr = self.extract_csr(g)?;
        let n = csr.num_nodes;
        if (source as usize) >= n {
            return Err(Error::InvalidArgument(format!(
                "BFS source {} >= num_nodes {}",
                source, n
            )));
        }
        let world_size = self.world_size();
        let shards = RangePartitioner.partition_csr(&csr, world_size)?;
        let mut dist = vec![UNREACHABLE_HOP; n];
        dist[source as usize] = 0;
        let mut frontier = vec![source];
        let mut depth = 0_u32;

        match &self.mode {
            ClusterMode::InProc { .. } => {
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
            ClusterMode::TcpPeers { peers } => {
                let job_id = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
                peers.par_iter().zip(shards.par_iter()).try_for_each(
                    |(addr, sh)| -> Result<()> {
                        let bytes = serde_json::to_vec(sh)?;
                        let _ = rpc_call(
                            addr,
                            OP_INSTALL_SHARD,
                            job_id,
                            &bytes,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        Ok(())
                    },
                )?;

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
                            let req = serde_json::to_vec(&(depth, &per_worker_frontiers[r]))?;
                            let resp = rpc_call(
                                &peers[r],
                                OP_BFS_EXPAND,
                                job_id,
                                &req,
                                &self.tx_bytes,
                                &self.rx_bytes,
                                &self.messages_sent,
                            )?;
                            Ok(serde_json::from_slice(&resp)?)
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

                for addr in peers {
                    let _ = rpc_call(
                        addr,
                        OP_RELEASE_JOB,
                        job_id,
                        &[],
                        &self.tx_bytes,
                        &self.rx_bytes,
                        &self.messages_sent,
                    );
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
            ClusterMode::TcpPeers { peers } => {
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
                        let payload = serde_json::to_vec(&req)?;
                        let resp = rpc_call(
                            &peers[idx % peers.len()],
                            OP_BUILD_SIM_TILE,
                            job_id,
                            &payload,
                            &self.tx_bytes,
                            &self.rx_bytes,
                            &self.messages_sent,
                        )?;
                        let tile_wire: CsrTileWire = serde_json::from_slice(&resp)?;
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
