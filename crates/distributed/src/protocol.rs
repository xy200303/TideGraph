//! Standard `Apache Arrow Flight` (`DoExchange` HTTP/2 bidirectional gRPC stream) distributed
//! worker transport, persistent [`PeerConnectionPool`], shared [`WorkerState`] superstep engine,
//! and standalone [`WorkerServer`].
//!
//! - Both standalone [`WorkerServer`] and `tidegraphd` expose `FlightService::do_exchange`
//!   (`FlightDescriptor.cmd = "tg.worker.exchange"`) and `FlightService::do_action("ping")`
//!   on one standard Arrow Flight port.
//! - [`PeerConnectionPool`] keeps persistent open `DoExchange` bidirectional streams per worker
//!   so iterative supersteps (PageRank, Leiden, Propagate, Shuffle, Subgraph) exchange binary
//!   array frames with zero per-superstep connection or HTTP/2 stream setup overhead.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use rayon::prelude::*;
use tg_backend::{
    DEFAULT_DOPH_SEED, Engine, KernelOp, PropagateDirection, ShardPullMode, SimilarityMode,
    TopKHeapWorkspace, encode_doph_signatures, global_registry,
};
use tg_core::{DiskGraphCatalog, EntityTileShard, Error, Result};
use tg_runtime::ensure_builtin_backends;

use crate::ops::{
    LocalBipartiteShard, LocalDagShard, LocalPropagateJob, LocalSymShard, build_local_dag_shard,
    compute_bipartite_shard_df, execute_bipartite_gather, execute_bipartite_scatter,
    execute_build_cosine_tile, execute_build_custom_kernel_tile, execute_forward_spmv_step,
    execute_kcore_hindex_step, execute_leiden_coarsen_shard, execute_leiden_intra_wcc_shard,
    execute_leiden_move_shard, execute_leiden_quality_shard, execute_lpa_step,
    execute_modularity_shard, execute_propagate_step, execute_shard_neighbors, execute_sssp_relax,
    execute_triangles_shard, validate_nonneg_weights,
};
use crate::partitioner::{
    GraphPartitionShard, ShuffleStage1State, build_shard_stage1_from_shuffled_edges,
    finalize_shuffled_shard, load_partition_shard_from_catalog, load_partition_shard_from_uri,
};
use crate::transport::TransportStats;
use crate::wire::{
    DecodedBuildTileReq, LeidenLevelShard, WireWriter, decode_bfs_req, decode_bipartite_gather_req,
    decode_build_cosine_req, decode_build_kernel_tile_req, decode_build_tile_req,
    decode_degree_req, decode_f32_vec_payload, decode_install_bipartite_req,
    decode_install_propagate_req, decode_leiden_intra_wcc_req, decode_leiden_level_shard,
    decode_leiden_move_req, decode_load_disk_shard_req, decode_load_uri_shard_req,
    decode_partition_shard, decode_propagate_step_req, decode_pull_step_req,
    decode_shard_neighbors_req, decode_shuffle_stage1_req, decode_triangles_req,
    decode_u32_f32_pairs, decode_u32_vec_payload, encode_csr_tile_wire, encode_dag_export_resp,
    encode_f32_slice_and_f64, encode_f32_slice_payload, encode_leiden_coarsen_resp,
    encode_leiden_quality_resp, encode_modularity_resp, encode_pull_step_resp, encode_shard_meta,
    encode_shard_neighbors_resp, encode_shuffle_stage1_resp, encode_triangles_resp,
    encode_u32_f32_pairs, encode_u32_pairs_payload, encode_u32_slice_and_u64,
    encode_u32_slice_payload,
};

/// `FlightDescriptor.cmd` identifying a distributed worker superstep `DoExchange` stream.
pub const WORKER_EXCHANGE_CMD: &[u8] = b"tg.worker.exchange";

/// Maximum gRPC / Arrow Flight message size for distributed worker shard exchanges (`512 MiB`).
pub const MAX_FLIGHT_WORKER_MSG_BYTES: usize = 512 * 1024 * 1024;

pub(crate) const OP_PING: u32 = 1;
pub(crate) const OP_INSTALL_SHARD: u32 = 2;
pub(crate) const OP_PULL_STEP: u32 = 3;
pub(crate) const OP_DEGREE_SHARD: u32 = 4;
pub(crate) const OP_WCC_RELAX: u32 = 5;
pub(crate) const OP_BFS_EXPAND: u32 = 6;
pub(crate) const OP_BUILD_SIM_TILE: u32 = 7;
pub(crate) const OP_RELEASE_JOB: u32 = 8;
pub(crate) const OP_LOAD_DISK_SHARD: u32 = 11;
pub(crate) const OP_FORWARD_SPMV_STEP: u32 = 16;
pub(crate) const OP_SSSP_CHECK_NONNEG: u32 = 17;
pub(crate) const OP_SSSP_RELAX: u32 = 18;
pub(crate) const OP_UNDIR_DEG_SHARD: u32 = 19;
pub(crate) const OP_KCORE_HINDEX_STEP: u32 = 20;
pub(crate) const OP_LPA_STEP: u32 = 21;
pub(crate) const OP_MODULARITY_SHARD: u32 = 22;
pub(crate) const OP_EXPORT_DAG_SHARD: u32 = 23;
pub(crate) const OP_TRIANGLES_SHARD: u32 = 24;
pub(crate) const OP_INSTALL_BIPARTITE_SHARD: u32 = 25;
pub(crate) const OP_BIPARTITE_SCATTER: u32 = 26;
pub(crate) const OP_BIPARTITE_GATHER: u32 = 27;
pub(crate) const OP_BUILD_COSINE_TILE: u32 = 28;
pub(crate) const OP_BUILD_KERNEL_TILE: u32 = 29;
pub(crate) const OP_INSTALL_PROPAGATE_JOB: u32 = 30;
pub(crate) const OP_PROPAGATE_STEP: u32 = 31;
pub(crate) const OP_LOAD_URI_SHARD: u32 = 32;
pub(crate) const OP_SHUFFLE_STAGE1: u32 = 33;
pub(crate) const OP_SHUFFLE_FINALIZE: u32 = 34;
pub(crate) const OP_SHARD_NEIGHBORS: u32 = 35;
pub(crate) const OP_INSTALL_LEIDEN_LEVEL: u32 = 36;
pub(crate) const OP_LEIDEN_INIT_STATS: u32 = 37;
pub(crate) const OP_LEIDEN_MOVE_SHARD: u32 = 38;
pub(crate) const OP_LEIDEN_INTRA_WCC: u32 = 39;
pub(crate) const OP_LEIDEN_COARSEN_SHARD: u32 = 40;
pub(crate) const OP_LEIDEN_QUALITY_SHARD: u32 = 41;

/// `DoExchange` frame response status codes encoded in `FlightData.app_metadata[0..4]`.
pub const RESP_OK: u32 = 200;
pub const RESP_ERR_INVALID_ARG: u32 = 400;
pub const RESP_ERR: u32 = 500;
pub const RESP_ERR_BACKEND_UNSUPPORTED: u32 = 501;
pub const RESP_ERR_BACKEND_UNAVAILABLE: u32 = 503;

/// Encode `(code, job_id)` into the 12-byte `FlightData.app_metadata` header.
#[inline]
pub fn encode_exchange_meta(code: u32, job_id: u64) -> [u8; 12] {
    let mut out = [0_u8; 12];
    out[0..4].copy_from_slice(&code.to_le_bytes());
    out[4..12].copy_from_slice(&job_id.to_le_bytes());
    out
}

/// Decode `(code, job_id)` from a 12-byte `FlightData.app_metadata` header.
#[inline]
pub fn decode_exchange_meta(meta: &[u8]) -> Result<(u32, u64)> {
    if meta.len() < 12 {
        return Err(Error::InvalidArgument(format!(
            "Arrow Flight worker exchange app_metadata requires 12 bytes, got {}",
            meta.len()
        )));
    }
    let code = u32::from_le_bytes([meta[0], meta[1], meta[2], meta[3]]);
    let job_id = u64::from_le_bytes([
        meta[4], meta[5], meta[6], meta[7], meta[8], meta[9], meta[10], meta[11],
    ]);
    Ok((code, job_id))
}

/// Compact coordinator-side summary of an installed worker partition shard.
#[derive(Debug, Clone)]
pub(crate) struct ShardMeta {
    pub global_num_nodes: usize,
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub mirror_gids: Vec<u32>,
    pub dangling_local_nodes: Vec<u32>,
}

impl ShardMeta {
    pub fn from_shard(sh: &GraphPartitionShard) -> Self {
        let dangling_local_nodes = (0..sh.num_local_nodes)
            .filter(|&i| sh.local_out_weight_sums[i] <= 0.0)
            .map(|i| i as u32)
            .collect();
        Self {
            global_num_nodes: sh.global_num_nodes,
            start_node: sh.start_node,
            num_local_nodes: sh.num_local_nodes,
            mirror_gids: sh.mirror_gids.clone(),
            dangling_local_nodes,
        }
    }
}

#[derive(Debug)]
pub(crate) struct PullStepReq {
    pub job_id: u64,
    pub mode: PullStepMode,
    pub alpha: f32,
    pub beta_base: f32,
    pub mirror_values: Vec<f32>,
    pub owned_values: Vec<f32>,
    pub owned_teleport: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PullStepMode {
    PageRank,
    Eigenvector,
    Katz,
}

impl PullStepMode {
    pub(crate) fn tag(self) -> u8 {
        match self {
            Self::PageRank => 0,
            Self::Eigenvector => 1,
            Self::Katz => 2,
        }
    }
}

#[derive(Debug)]
pub(crate) struct PullStepResp {
    pub next_owned: Vec<f32>,
    pub local_l1_diff: f64,
    pub local_l2_sq: f64,
    pub local_dangling_sum: f64,
}

#[derive(Debug)]
pub(crate) struct BuildTileReq {
    pub top_k: usize,
    pub threshold_tau: f32,
    pub mode: SimilarityMode,
    pub idf_weights: Vec<f32>,
    pub anchor_shard: FeatureShardWire,
    pub all_shards: Vec<FeatureShardWire>,
}

#[derive(Debug, Clone)]
pub(crate) struct FeatureShardWire {
    pub start_node_id: u32,
    pub num_nodes: usize,
    pub num_entities: usize,
    pub indptr: Vec<i64>,
    pub indices: Vec<u32>,
    pub node_weight_sums: Vec<f32>,
    pub degrees: Vec<u32>,
}

impl FeatureShardWire {
    pub fn from_tile(tile: &EntityTileShard) -> Self {
        Self {
            start_node_id: tile.start_node_id,
            num_nodes: tile.num_nodes,
            num_entities: tile.num_entities,
            indptr: tile.indptr.clone(),
            indices: tile.indices.clone(),
            node_weight_sums: tile.node_weight_sums.clone(),
            degrees: tile.degrees.clone(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct CsrTileWire {
    pub num_nodes: usize,
    pub indptr: Vec<i64>,
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Constant-time byte comparison preventing timing side-channels on shared-secret tokens.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Normalize `"10.0.0.1:7687"`, `"http://10.0.0.1:7687"`, `"grpc://10.0.0.1:7687"`, or `"tcp://10.0.0.1:7687"`
/// into a bare `"host:port"` endpoint string.
pub fn normalize_peer_addr(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .or_else(|| trimmed.strip_prefix("grpc://"))
        .or_else(|| trimmed.strip_prefix("flight://"))
        .or_else(|| trimmed.strip_prefix("tcp://"))
        .unwrap_or(trimmed)
}

/// Shared worker partition & superstep execution engine embedded inside both [`WorkerServer`]
/// and `tidegraphd`'s unified single-port Arrow Flight server.
pub struct WorkerState {
    local_engine: Engine,
    auth_token: Option<String>,
    jobs: RwLock<HashMap<u64, Arc<GraphPartitionShard>>>,
    shuffle_stage1: RwLock<HashMap<u64, ShuffleStage1State>>,
    sym_jobs: RwLock<HashMap<u64, Arc<LocalSymShard>>>,
    leiden_levels: RwLock<HashMap<u64, Arc<LeidenLevelShard>>>,
    dag_jobs: RwLock<HashMap<u64, Arc<LocalDagShard>>>,
    bipartite_jobs: RwLock<HashMap<u64, Arc<LocalBipartiteShard>>>,
    propagate_jobs: RwLock<HashMap<u64, Arc<LocalPropagateJob>>>,
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    messages_handled: AtomicU64,
}

impl WorkerState {
    /// Construct a new worker superstep state dispatching node-local compute onto `local_engine`.
    pub fn new(local_engine: Engine, auth_token: Option<String>) -> Self {
        ensure_builtin_backends();
        Self {
            local_engine,
            auth_token: auth_token.filter(|s| !s.is_empty()),
            jobs: RwLock::new(HashMap::new()),
            shuffle_stage1: RwLock::new(HashMap::new()),
            sym_jobs: RwLock::new(HashMap::new()),
            leiden_levels: RwLock::new(HashMap::new()),
            dag_jobs: RwLock::new(HashMap::new()),
            bipartite_jobs: RwLock::new(HashMap::new()),
            propagate_jobs: RwLock::new(HashMap::new()),
            tx_bytes: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
            messages_handled: AtomicU64::new(0),
        }
    }

    /// Configured local compute engine on this worker.
    #[inline]
    pub fn local_engine(&self) -> &Engine {
        &self.local_engine
    }

    /// True if an auth token is configured on this worker.
    #[inline]
    pub fn has_auth_token(&self) -> bool {
        self.auth_token.is_some()
    }

    /// Constant-time verification of a bearer token string against `self.auth_token`.
    pub fn verify_token(&self, provided: Option<&str>) -> bool {
        let Some(ref expected) = self.auth_token else {
            return true;
        };
        let Some(raw) = provided else {
            return false;
        };
        let clean = raw
            .strip_prefix("Bearer ")
            .or_else(|| raw.strip_prefix("bearer "))
            .unwrap_or(raw);
        constant_time_eq(clean.as_bytes(), expected.as_bytes())
    }

    /// Snapshot cumulative bytes and messages handled by this worker engine.
    pub fn stats(&self) -> TransportStats {
        TransportStats {
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
            messages_sent: self.messages_handled.load(Ordering::Relaxed),
        }
    }

    /// Execute one distributed worker operation frame `(op_code, job_id, payload)` and return
    /// `(status_code, response_bytes)` ready to send back over Arrow Flight `DoExchange`.
    pub fn dispatch_frame(&self, op_code: u32, job_id: u64, payload: &[u8]) -> (u32, Vec<u8>) {
        self.rx_bytes
            .fetch_add((12 + payload.len()) as u64, Ordering::Relaxed);
        self.messages_handled.fetch_add(1, Ordering::Relaxed);

        let result = self.execute_op(op_code, job_id, payload);
        match result {
            Ok(bytes) => {
                self.tx_bytes
                    .fetch_add((12 + bytes.len()) as u64, Ordering::Relaxed);
                (RESP_OK, bytes)
            }
            Err(err) => {
                let (code, err_bytes) = match &err {
                    Error::BackendNotAvailable { backend, reason } => (
                        RESP_ERR_BACKEND_UNAVAILABLE,
                        format!("{backend}\n{reason}").into_bytes(),
                    ),
                    Error::BackendUnsupported {
                        backend,
                        algorithm,
                        reason,
                    } => (
                        RESP_ERR_BACKEND_UNSUPPORTED,
                        format!("{backend}\n{algorithm}\n{reason}").into_bytes(),
                    ),
                    Error::InvalidArgument(msg) => (RESP_ERR_INVALID_ARG, msg.clone().into_bytes()),
                    _ => (RESP_ERR, err.to_string().into_bytes()),
                };
                self.tx_bytes
                    .fetch_add((12 + err_bytes.len()) as u64, Ordering::Relaxed);
                (code, err_bytes)
            }
        }
    }

    fn execute_op(&self, op_code: u32, job_id: u64, payload: &[u8]) -> Result<Vec<u8>> {
        match op_code {
            OP_PING => Ok(self.local_engine.as_str().as_bytes().to_vec()),
            OP_INSTALL_SHARD => {
                let shard = decode_partition_shard(payload)?;
                let mut guard = self
                    .jobs
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
                guard.insert(job_id, Arc::new(shard));
                Ok(Vec::new())
            }
            OP_LOAD_DISK_SHARD => {
                let (backing_path, is_graphar, chunk_nodes, rank, world_size) =
                    decode_load_disk_shard_req(payload)?;
                let p = Path::new(&backing_path);
                let catalog = if is_graphar {
                    DiskGraphCatalog::scan_graphar(p)?
                } else {
                    DiskGraphCatalog::scan_ipc(p, chunk_nodes)?
                };
                let shard = load_partition_shard_from_catalog(&catalog, rank, world_size)?;
                let meta = ShardMeta::from_shard(&shard);
                let mut guard = self
                    .jobs
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
                guard.insert(job_id, Arc::new(shard));
                Ok(encode_shard_meta(&meta))
            }
            OP_LOAD_URI_SHARD => {
                let (uri, rank, world_size) = decode_load_uri_shard_req(payload)?;
                let shard = load_partition_shard_from_uri(&uri, rank, world_size)?;
                let meta = ShardMeta::from_shard(&shard);
                let mut guard = self
                    .jobs
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
                guard.insert(job_id, Arc::new(shard));
                Ok(encode_shard_meta(&meta))
            }
            OP_SHUFFLE_STAGE1 => {
                let (global_n, rank, world_size, out_edges, in_edges) =
                    decode_shuffle_stage1_req(payload)?;
                let st1 = build_shard_stage1_from_shuffled_edges(
                    rank, world_size, global_n, &out_edges, &in_edges,
                )?;
                let resp = encode_shuffle_stage1_resp(
                    st1.start_node,
                    &st1.local_out_weight_sums,
                    &st1.mirror_gids,
                );
                let mut guard = self
                    .shuffle_stage1
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker shuffle_stage1 table".into()))?;
                guard.insert(job_id, st1);
                Ok(resp)
            }
            OP_SHUFFLE_FINALIZE => {
                let mirror_out_sums = decode_f32_vec_payload(payload)?;
                let st1 = {
                    let mut guard = self.shuffle_stage1.write().map_err(|_| {
                        Error::Internal("poisoned worker shuffle_stage1 table".into())
                    })?;
                    guard.remove(&job_id).ok_or_else(|| {
                        Error::Runtime(format!("shuffle stage1 state {} not found", job_id))
                    })?
                };
                let shard = finalize_shuffled_shard(st1, &mirror_out_sums)?;
                let meta = ShardMeta::from_shard(&shard);
                let mut guard = self
                    .jobs
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
                guard.insert(job_id, Arc::new(shard));
                Ok(encode_shard_meta(&meta))
            }
            OP_SHARD_NEIGHBORS => {
                let (include_incoming, frontier) = decode_shard_neighbors_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let rows = execute_shard_neighbors(&shard, include_incoming, &frontier);
                Ok(encode_shard_neighbors_resp(&rows))
            }
            OP_RELEASE_JOB => {
                if let Ok(mut guard) = self.jobs.write() {
                    guard.remove(&job_id);
                }
                if let Ok(mut guard) = self.shuffle_stage1.write() {
                    guard.remove(&job_id);
                }
                if let Ok(mut guard) = self.sym_jobs.write() {
                    guard.remove(&job_id);
                }
                if let Ok(mut guard) = self.leiden_levels.write() {
                    guard.remove(&job_id);
                }
                if let Ok(mut guard) = self.dag_jobs.write() {
                    guard.remove(&job_id);
                }
                if let Ok(mut guard) = self.bipartite_jobs.write() {
                    guard.remove(&job_id);
                }
                if let Ok(mut guard) = self.propagate_jobs.write() {
                    guard.remove(&job_id);
                }
                Ok(Vec::new())
            }
            OP_PULL_STEP => {
                let req = decode_pull_step_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let resp = execute_pull_step(&self.local_engine, &shard, &req)?;
                Ok(encode_pull_step_resp(&resp))
            }
            OP_FORWARD_SPMV_STEP => {
                let auth_vec = decode_f32_vec_payload(payload)?;
                let shard = get_shard(self, job_id)?;
                let (next_hub, local_l2_sq) =
                    execute_forward_spmv_step(&self.local_engine, &shard, &auth_vec)?;
                Ok(encode_f32_slice_and_f64(&next_hub, local_l2_sq))
            }
            OP_DEGREE_SHARD => {
                let (weighted, global_n) = decode_degree_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let scores = execute_degree_shard(&self.local_engine, &shard, weighted, global_n)?;
                Ok(encode_f32_slice_payload(&scores))
            }
            OP_WCC_RELAX => {
                let global_labels = decode_u32_vec_payload(payload)?;
                let shard = get_shard(self, job_id)?;
                let updates = execute_wcc_relax(&self.local_engine, &shard, &global_labels)?;
                Ok(encode_u32_pairs_payload(&updates))
            }
            OP_BFS_EXPAND => {
                let (cur_depth, frontier) = decode_bfs_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let next_vertices =
                    execute_bfs_expand(&self.local_engine, &shard, cur_depth, &frontier)?;
                Ok(encode_u32_slice_payload(&next_vertices))
            }
            OP_SSSP_CHECK_NONNEG => {
                let shard = get_shard(self, job_id)?;
                validate_nonneg_weights(&shard)?;
                Ok(Vec::new())
            }
            OP_SSSP_RELAX => {
                let active_owned = decode_u32_f32_pairs(payload)?;
                let shard = get_shard(self, job_id)?;
                let proposals = execute_sssp_relax(&self.local_engine, &shard, &active_owned)?;
                Ok(encode_u32_f32_pairs(&proposals))
            }
            OP_UNDIR_DEG_SHARD => {
                let sym = get_or_build_sym_shard(self, job_id)?;
                Ok(encode_u32_slice_payload(&sym.simple_deg))
            }
            OP_KCORE_HINDEX_STEP => {
                let global_core = decode_u32_vec_payload(payload)?;
                let sym = get_or_build_sym_shard(self, job_id)?;
                let (next_owned, changed) =
                    execute_kcore_hindex_step(&self.local_engine, &sym, &global_core)?;
                Ok(encode_u32_slice_and_u64(&next_owned, changed))
            }
            OP_LPA_STEP => {
                let (iter, cur_labels) = decode_bfs_req(payload)?;
                let sym = get_or_build_sym_shard(self, job_id)?;
                let (next_owned, changed) =
                    execute_lpa_step(&self.local_engine, &sym, iter, &cur_labels)?;
                Ok(encode_u32_slice_and_u64(&next_owned, changed))
            }
            OP_MODULARITY_SHARD => {
                let (num_comm_u32, labels) = decode_bfs_req(payload)?;
                let sym = get_or_build_sym_shard(self, job_id)?;
                let (iw, ts, tot) = execute_modularity_shard(
                    &self.local_engine,
                    &sym,
                    num_comm_u32 as usize,
                    &labels,
                )?;
                Ok(encode_modularity_resp(&iw, &ts, tot))
            }
            OP_INSTALL_LEIDEN_LEVEL => {
                let lsh = if payload.is_empty() {
                    let sym = get_or_build_sym_shard(self, job_id)?;
                    Arc::new(LeidenLevelShard::from_local_sym(&sym))
                } else {
                    Arc::new(decode_leiden_level_shard(payload)?)
                };
                let mut w = WireWriter::with_capacity(
                    32 + (lsh.mod_node_strengths.len() + lsh.node_sizes.len()) * 8,
                );
                w.write_usize(lsh.start_node);
                w.write_f64(lsh.local_total_weight);
                w.write_usize(lsh.mod_node_strengths.len());
                for &st in &lsh.mod_node_strengths {
                    w.write_f64(st);
                }
                w.write_usize(lsh.node_sizes.len());
                for &sz in &lsh.node_sizes {
                    w.write_f64(sz);
                }
                let bytes = w.into_bytes();
                let mut guard = self
                    .leiden_levels
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker leiden_levels table".into()))?;
                guard.insert(job_id, lsh);
                Ok(bytes)
            }
            OP_LEIDEN_INIT_STATS => {
                let lsh = get_leiden_level(self, job_id)?;
                let mut w = WireWriter::with_capacity(
                    32 + (lsh.mod_node_strengths.len() + lsh.node_sizes.len()) * 8,
                );
                w.write_usize(lsh.start_node);
                w.write_f64(lsh.local_total_weight);
                w.write_usize(lsh.mod_node_strengths.len());
                for &st in &lsh.mod_node_strengths {
                    w.write_f64(st);
                }
                w.write_usize(lsh.node_sizes.len());
                for &sz in &lsh.node_sizes {
                    w.write_f64(sz);
                }
                Ok(w.into_bytes())
            }
            OP_LEIDEN_MOVE_SHARD => {
                let req = decode_leiden_move_req(payload)?;
                let lsh = get_leiden_level(self, job_id)?;
                let (next_owned, moved) = execute_leiden_move_shard(&lsh, &req);
                Ok(encode_u32_slice_and_u64(&next_owned, moved))
            }
            OP_LEIDEN_INTRA_WCC => {
                let (comm_labels, comp_labels) = decode_leiden_intra_wcc_req(payload)?;
                let lsh = get_leiden_level(self, job_id)?;
                let props = execute_leiden_intra_wcc_shard(&lsh, &comm_labels, &comp_labels);
                Ok(encode_u32_pairs_payload(&props))
            }
            OP_LEIDEN_COARSEN_SHARD => {
                let (num_comm_u32, labels) = decode_bfs_req(payload)?;
                let lsh = get_leiden_level(self, job_id)?;
                let (sl, sz, edges) =
                    execute_leiden_coarsen_shard(&lsh, num_comm_u32 as usize, &labels);
                Ok(encode_leiden_coarsen_resp(&sl, &sz, &edges))
            }
            OP_LEIDEN_QUALITY_SHARD => {
                let (num_comm_u32, labels) = decode_bfs_req(payload)?;
                let sym = get_or_build_sym_shard(self, job_id)?;
                let base_lsh = LeidenLevelShard::from_local_sym(&sym);
                let (iw, ts, sz, tot) =
                    execute_leiden_quality_shard(&base_lsh, num_comm_u32 as usize, &labels);
                Ok(encode_leiden_quality_resp(&iw, &ts, &sz, tot))
            }
            OP_EXPORT_DAG_SHARD => {
                let global_deg = decode_u32_vec_payload(payload)?;
                let sym = get_or_build_sym_shard(self, job_id)?;
                let dag = Arc::new(build_local_dag_shard(&sym, &global_deg));
                let encoded =
                    encode_dag_export_resp(&dag.dag_indptr, &dag.dag_indices, &dag.mirror_vids);
                let mut guard = self
                    .dag_jobs
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker dag table".into()))?;
                guard.insert(job_id, dag);
                Ok(encoded)
            }
            OP_TRIANGLES_SHARD => {
                let (global_n, mirror_ip, mirror_idx) = decode_triangles_req(payload)?;
                let dag = get_dag_shard(self, job_id)?;
                let (local_total, inc) = execute_triangles_shard(
                    &self.local_engine,
                    &dag,
                    global_n,
                    &mirror_ip,
                    &mirror_idx,
                )?;
                Ok(encode_triangles_resp(local_total, &inc))
            }
            OP_INSTALL_BIPARTITE_SHARD => {
                let bsh = Arc::new(decode_install_bipartite_req(payload)?);
                let df = compute_bipartite_shard_df(&bsh);
                let mut guard = self
                    .bipartite_jobs
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker bipartite table".into()))?;
                guard.insert(job_id, bsh);
                Ok(encode_u32_slice_payload(&df))
            }
            OP_BIPARTITE_SCATTER => {
                let cur_x_owned = decode_f32_vec_payload(payload)?;
                let bsh = get_bipartite_shard(self, job_id)?;
                let (entity_z, dangling) =
                    execute_bipartite_scatter(&self.local_engine, &bsh, &cur_x_owned)?;
                Ok(encode_f32_slice_and_f64(&entity_z, dangling as f64))
            }
            OP_BIPARTITE_GATHER => {
                let (restart_coeff, alpha, cur_x_owned, z_scaled) =
                    decode_bipartite_gather_req(payload)?;
                let bsh = get_bipartite_shard(self, job_id)?;
                let (next_x, diff) = execute_bipartite_gather(
                    &self.local_engine,
                    &bsh,
                    restart_coeff,
                    alpha,
                    &cur_x_owned,
                    &z_scaled,
                )?;
                Ok(encode_f32_slice_and_f64(&next_x, diff as f64))
            }
            OP_BUILD_SIM_TILE => {
                let decoded = decode_build_tile_req(payload)?;
                let wire = execute_build_sim_tile(&self.local_engine, decoded)?;
                Ok(encode_csr_tile_wire(&wire))
            }
            OP_BUILD_COSINE_TILE => {
                let decoded = decode_build_cosine_req(payload)?;
                let wire = execute_build_cosine_tile(
                    &self.local_engine,
                    decoded.top_k,
                    decoded.threshold_tau,
                    decoded.anchor,
                    decoded.all_shards,
                )?;
                Ok(encode_csr_tile_wire(&wire))
            }
            OP_BUILD_KERNEL_TILE => {
                let decoded = decode_build_kernel_tile_req(payload)?;
                let wire = execute_build_custom_kernel_tile(
                    &self.local_engine,
                    decoded.anchor_start,
                    decoded.anchor_count,
                    &decoded.nodes,
                    &decoded.spec,
                )?;
                Ok(encode_csr_tile_wire(&wire))
            }
            OP_INSTALL_PROPAGATE_JOB => {
                let decoded = decode_install_propagate_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let sym = if decoded.spec.direction == PropagateDirection::Undirected {
                    Some(get_or_build_sym_shard(self, job_id)?)
                } else {
                    None
                };
                let pjob = Arc::new(LocalPropagateJob::new(
                    decoded.spec,
                    &shard,
                    sym.as_deref(),
                    decoded.global_out_degs,
                    decoded.global_in_degs,
                    decoded.global_out_wsums,
                )?);
                let resp = encode_u32_slice_payload(&pjob.boundary_gids);
                let mut guard = self
                    .propagate_jobs
                    .write()
                    .map_err(|_| Error::Internal("poisoned worker propagate_jobs table".into()))?;
                guard.insert(job_id, pjob);
                Ok(resp)
            }
            OP_PROPAGATE_STEP => {
                let (iter, boundary_states) = decode_propagate_step_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let pjob = get_propagate_job(self, job_id)?;
                let sym = if pjob.spec.direction == PropagateDirection::Undirected {
                    Some(get_or_build_sym_shard(self, job_id)?)
                } else {
                    None
                };
                let (next_owned, local_diff) = execute_propagate_step(
                    &self.local_engine,
                    &pjob,
                    &shard,
                    sym.as_deref(),
                    iter,
                    &boundary_states,
                )?;
                Ok(encode_f32_slice_and_f64(&next_owned, local_diff))
            }
            other => Err(Error::InvalidArgument(format!(
                "unknown worker op_code {}",
                other
            ))),
        }
    }
}

fn get_shard(state: &WorkerState, job_id: u64) -> Result<Arc<GraphPartitionShard>> {
    let guard = state
        .jobs
        .read()
        .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
    guard
        .get(&job_id)
        .cloned()
        .ok_or_else(|| Error::Runtime(format!("job_id {} not installed on worker", job_id)))
}

fn get_or_build_sym_shard(state: &WorkerState, job_id: u64) -> Result<Arc<LocalSymShard>> {
    if let Ok(guard) = state.sym_jobs.read()
        && let Some(existing) = guard.get(&job_id)
    {
        return Ok(Arc::clone(existing));
    }
    let shard = get_shard(state, job_id)?;
    let built = Arc::new(LocalSymShard::from_partition_shard(&shard));
    let mut guard = state
        .sym_jobs
        .write()
        .map_err(|_| Error::Internal("poisoned worker sym_jobs table".into()))?;
    Ok(Arc::clone(
        guard.entry(job_id).or_insert_with(|| Arc::clone(&built)),
    ))
}

fn get_leiden_level(state: &WorkerState, job_id: u64) -> Result<Arc<LeidenLevelShard>> {
    if let Ok(guard) = state.leiden_levels.read()
        && let Some(existing) = guard.get(&job_id)
    {
        return Ok(Arc::clone(existing));
    }
    let sym = get_or_build_sym_shard(state, job_id)?;
    let built = Arc::new(LeidenLevelShard::from_local_sym(&sym));
    let mut guard = state
        .leiden_levels
        .write()
        .map_err(|_| Error::Internal("poisoned worker leiden_levels table".into()))?;
    Ok(Arc::clone(
        guard.entry(job_id).or_insert_with(|| Arc::clone(&built)),
    ))
}

fn get_dag_shard(state: &WorkerState, job_id: u64) -> Result<Arc<LocalDagShard>> {
    let guard = state
        .dag_jobs
        .read()
        .map_err(|_| Error::Internal("poisoned worker dag table".into()))?;
    guard
        .get(&job_id)
        .cloned()
        .ok_or_else(|| Error::Runtime(format!("dag shard for job {} not exported", job_id)))
}

fn get_bipartite_shard(state: &WorkerState, job_id: u64) -> Result<Arc<LocalBipartiteShard>> {
    let guard = state
        .bipartite_jobs
        .read()
        .map_err(|_| Error::Internal("poisoned worker bipartite table".into()))?;
    guard
        .get(&job_id)
        .cloned()
        .ok_or_else(|| Error::Runtime(format!("bipartite shard for job {} not installed", job_id)))
}

fn get_propagate_job(state: &WorkerState, job_id: u64) -> Result<Arc<LocalPropagateJob>> {
    let guard = state
        .propagate_jobs
        .read()
        .map_err(|_| Error::Internal("poisoned worker propagate_jobs table".into()))?;
    guard
        .get(&job_id)
        .cloned()
        .ok_or_else(|| Error::Runtime(format!("propagate job {} not installed", job_id)))
}

// ============================================================================
// ARROW FLIGHT `DoExchange` TRANSPORT (`--features flight`)
// ============================================================================

#[cfg(feature = "flight")]
#[allow(clippy::result_large_err)]
mod flight_transport {
    use super::*;
    use std::pin::Pin;
    use std::sync::Mutex;
    use std::sync::mpsc as std_mpsc;

    use arrow_flight::flight_service_client::FlightServiceClient;
    use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
    use arrow_flight::{
        Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo,
        HandshakeRequest, HandshakeResponse, PollInfo, PutResult, Result as FlightActionResult,
        SchemaResult, Ticket,
    };
    use bytes::Bytes;
    use futures_core::Stream;
    use tokio::net::TcpListener;
    use tokio::sync::{mpsc as tokio_mpsc, oneshot};
    use tonic::metadata::MetadataValue;
    use tonic::transport::{Channel, Endpoint, Server};
    use tonic::{Request, Response, Status, Streaming};

    type BoxFlightStream<T> = Pin<Box<dyn Stream<Item = std::result::Result<T, Status>> + Send>>;

    type StreamRpcCmd = (u32, u64, Vec<u8>, std_mpsc::SyncSender<Result<Vec<u8>>>);

    struct FlightPeerStream {
        cmd_tx: tokio_mpsc::UnboundedSender<StreamRpcCmd>,
    }

    fn decode_error_status(addr: &str, status: u32, resp: &[u8]) -> Error {
        let msg = String::from_utf8_lossy(resp).into_owned();
        match status {
            RESP_ERR_BACKEND_UNAVAILABLE => {
                let (backend, reason) = msg
                    .split_once('\n')
                    .map(|(b, r)| (b.to_string(), r.to_string()))
                    .unwrap_or_else(|| ("gpu".to_string(), msg));
                Error::BackendNotAvailable {
                    backend,
                    reason: format!("worker '{}': {}", addr, reason),
                }
            }
            RESP_ERR_BACKEND_UNSUPPORTED => {
                let mut parts = msg.splitn(3, '\n');
                let backend = parts.next().unwrap_or("gpu").to_string();
                let algorithm = parts.next().unwrap_or("unknown").to_string();
                let reason = parts.next().unwrap_or(&msg).to_string();
                Error::BackendUnsupported {
                    backend,
                    algorithm,
                    reason: format!("worker '{}': {}", addr, reason),
                }
            }
            RESP_ERR_INVALID_ARG => Error::InvalidArgument(format!("worker '{}': {}", addr, msg)),
            _ => Error::Runtime(format!("worker '{}' error: {}", addr, msg)),
        }
    }

    /// Persistent per-peer `Apache Arrow Flight` `DoExchange` connection pool.
    pub(crate) struct PeerConnectionPool {
        peers: Vec<String>,
        idle_streams: Vec<Mutex<Vec<FlightPeerStream>>>,
        auth_token: Option<String>,
        rt: Option<tokio::runtime::Runtime>,
    }

    impl Drop for PeerConnectionPool {
        fn drop(&mut self) {
            for slot in &self.idle_streams {
                if let Ok(mut guard) = slot.lock() {
                    guard.clear();
                }
            }
            if let Some(rt) = self.rt.take() {
                rt.shutdown_background();
            }
        }
    }

    impl PeerConnectionPool {
        pub fn new(peers: Vec<String>, auth_token: Option<String>) -> Result<Self> {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .map_err(|e| {
                    Error::Runtime(format!("Flight worker pool runtime init failed: {}", e))
                })?;
            let mut idle_streams = Vec::with_capacity(peers.len());
            for _ in 0..peers.len() {
                idle_streams.push(Mutex::new(Vec::new()));
            }
            Ok(Self {
                peers,
                idle_streams,
                auth_token: auth_token.filter(|s| !s.is_empty()),
                rt: Some(rt),
            })
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.peers.len()
        }

        #[inline]
        pub fn peers(&self) -> &[String] {
            &self.peers
        }

        fn open_peer_stream(&self, peer_idx: usize) -> Result<FlightPeerStream> {
            let addr = self.peers[peer_idx].clone();
            let token = self.auth_token.clone();
            let Some(ref rt) = self.rt else {
                return Err(Error::Internal("Flight exchange runtime shut down".into()));
            };

            let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<()>>(1);
            let (cmd_tx, mut cmd_rx) = tokio_mpsc::unbounded_channel::<StreamRpcCmd>();

            rt.spawn(async move {
                let uri = format!("http://{}", addr);
                let ep = match Endpoint::from_shared(uri) {
                    Ok(e) => e.tcp_nodelay(true),
                    Err(e) => {
                        let _ = ready_tx.send(Err(Error::InvalidArgument(format!(
                            "invalid Flight worker endpoint '{}': {}",
                            addr, e
                        ))));
                        return;
                    }
                };
                let channel: Channel = match ep.connect().await {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ready_tx.send(Err(Error::Runtime(format!(
                            "connect Flight worker '{}' failed: {}",
                            addr, e
                        ))));
                        return;
                    }
                };
                let mut client = FlightServiceClient::new(channel)
                    .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                    .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);

                let (out_tx, mut out_rx) = tokio_mpsc::unbounded_channel::<FlightData>();
                let outbound_stream = async_stream_from_rx(&mut out_rx);
                let mut req = Request::new(outbound_stream);
                if let Some(ref tok) = token {
                    if let Ok(v) = MetadataValue::try_from(format!("Bearer {}", tok)) {
                        req.metadata_mut().insert("authorization", v);
                    }
                    if let Ok(v) = MetadataValue::try_from(tok.as_str()) {
                        req.metadata_mut().insert("x-tidegraph-token", v);
                    }
                }

                //Note: Tonic begins `do_exchange` as soon as headers are exchanged or first frame arrives;
                // push an initial descriptor frame or await `do_exchange` concurrently with `cmd_rx`!
                let mut inbound: Streaming<FlightData> = match client.do_exchange(req).await {
                    Ok(resp) => resp.into_inner(),
                    Err(status) => {
                        let _ = ready_tx.send(Err(Error::Runtime(format!(
                            "Flight worker '{}' rejected DoExchange: {}",
                            addr,
                            status.message()
                        ))));
                        return;
                    }
                };

                let _ = ready_tx.send(Ok(()));
                let mut first_frame = true;

                while let Some((op_code, job_id, payload, reply_tx)) = cmd_rx.recv().await {
                    let meta = encode_exchange_meta(op_code, job_id);
                    let descriptor = if first_frame {
                        first_frame = false;
                        Some(FlightDescriptor::new_cmd(WORKER_EXCHANGE_CMD.to_vec()))
                    } else {
                        None
                    };
                    let frame = FlightData {
                        flight_descriptor: descriptor,
                        data_header: Bytes::new(),
                        app_metadata: Bytes::copy_from_slice(&meta),
                        data_body: Bytes::from(payload),
                    };
                    if out_tx.send(frame).is_err() {
                        let _ = reply_tx.send(Err(Error::Io(std::io::Error::new(
                            std::io::ErrorKind::BrokenPipe,
                            "Flight outbound stream closed",
                        ))));
                        break;
                    }
                    match inbound.message().await {
                        Ok(Some(resp_frame)) => {
                            match decode_exchange_meta(&resp_frame.app_metadata) {
                                Ok((status, _job)) => {
                                    if status == RESP_OK {
                                        let _ = reply_tx.send(Ok(resp_frame.data_body.to_vec()));
                                    } else {
                                        let _ = reply_tx.send(Err(decode_error_status(
                                            &addr,
                                            status,
                                            &resp_frame.data_body,
                                        )));
                                    }
                                }
                                Err(e) => {
                                    let _ = reply_tx.send(Err(e));
                                    break;
                                }
                            }
                        }
                        Ok(None) => {
                            let _ = reply_tx.send(Err(Error::Io(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "Flight peer closed DoExchange stream",
                            ))));
                            break;
                        }
                        Err(status) => {
                            if status.code() == tonic::Code::Unauthenticated {
                                let _ = reply_tx.send(Err(Error::Runtime(format!(
                                    "worker '{}' authentication rejected: {}",
                                    addr,
                                    status.message()
                                ))));
                            } else {
                                let _ = reply_tx.send(Err(Error::Io(std::io::Error::other(
                                    format!("Flight stream error from '{}': {}", addr, status),
                                ))));
                            }
                            break;
                        }
                    }
                }
            });

            match ready_rx.recv() {
                Ok(Ok(())) => Ok(FlightPeerStream { cmd_tx }),
                Ok(Err(e)) => Err(e),
                Err(_) => Err(Error::Runtime(
                    "Flight peer stream task terminated during connect".into(),
                )),
            }
        }

        fn roundtrip_on_stream(
            stream: &FlightPeerStream,
            op_code: u32,
            job_id: u64,
            payload: &[u8],
            tx_counter: &AtomicU64,
            rx_counter: &AtomicU64,
            msg_counter: &AtomicU64,
        ) -> Result<Vec<u8>> {
            let (reply_tx, reply_rx) = std_mpsc::sync_channel::<Result<Vec<u8>>>(1);
            let wire_tx = (12 + payload.len()) as u64;
            stream
                .cmd_tx
                .send((op_code, job_id, payload.to_vec(), reply_tx))
                .map_err(|_| {
                    Error::Io(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "Flight peer command channel closed",
                    ))
                })?;
            tx_counter.fetch_add(wire_tx, Ordering::Relaxed);
            msg_counter.fetch_add(1, Ordering::Relaxed);

            let res = reply_rx.recv().map_err(|_| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "Flight peer reply channel dropped",
                ))
            })??;
            rx_counter.fetch_add((12 + res.len()) as u64, Ordering::Relaxed);
            Ok(res)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn call(
            &self,
            peer_idx: usize,
            op_code: u32,
            job_id: u64,
            payload: &[u8],
            tx_counter: &AtomicU64,
            rx_counter: &AtomicU64,
            msg_counter: &AtomicU64,
        ) -> Result<Vec<u8>> {
            let pooled = self
                .idle_streams
                .get(peer_idx)
                .and_then(|m| m.lock().ok().and_then(|mut v| v.pop()));

            if let Some(stream) = pooled {
                match Self::roundtrip_on_stream(
                    &stream,
                    op_code,
                    job_id,
                    payload,
                    tx_counter,
                    rx_counter,
                    msg_counter,
                ) {
                    Ok(resp) => {
                        if let Ok(mut guard) = self.idle_streams[peer_idx].lock() {
                            guard.push(stream);
                        }
                        return Ok(resp);
                    }
                    Err(Error::Io(_)) => {
                        // Pooled HTTP/2 stream dropped; reconnect once below.
                    }
                    Err(other) => return Err(other),
                }
            }

            let fresh = self.open_peer_stream(peer_idx)?;
            let resp = Self::roundtrip_on_stream(
                &fresh,
                op_code,
                job_id,
                payload,
                tx_counter,
                rx_counter,
                msg_counter,
            )?;
            if let Ok(mut guard) = self.idle_streams[peer_idx].lock() {
                guard.push(fresh);
            }
            Ok(resp)
        }
    }

    fn async_stream_from_rx(
        rx: &mut tokio_mpsc::UnboundedReceiver<FlightData>,
    ) -> impl Stream<Item = FlightData> + Send + 'static {
        // Move ownership into an unfold stream by swapping with a fresh channel receiver:
        let (_, dummy_rx) = tokio_mpsc::unbounded_channel();
        let owned_rx = std::mem::replace(rx, dummy_rx);
        futures_util::stream::unfold(owned_rx, |mut r| async move {
            let item = r.recv().await?;
            Some((item, r))
        })
    }

    #[derive(Clone)]
    struct WorkerFlightService {
        state: Arc<WorkerState>,
    }

    impl WorkerFlightService {
        fn check_auth<T>(&self, req: &Request<T>) -> std::result::Result<(), Status> {
            let tok = req
                .metadata()
                .get("x-tidegraph-token")
                .and_then(|v| v.to_str().ok())
                .or_else(|| {
                    req.metadata()
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                });
            if self.state.verify_token(tok) {
                Ok(())
            } else {
                Err(Status::unauthenticated(
                    "missing or invalid TideGraph cluster token",
                ))
            }
        }
    }

    #[tonic::async_trait]
    impl FlightService for WorkerFlightService {
        type HandshakeStream = BoxFlightStream<HandshakeResponse>;
        type ListFlightsStream = BoxFlightStream<FlightInfo>;
        type DoGetStream = BoxFlightStream<FlightData>;
        type DoPutStream = BoxFlightStream<PutResult>;
        type DoActionStream = BoxFlightStream<FlightActionResult>;
        type ListActionsStream = BoxFlightStream<ActionType>;
        type DoExchangeStream = BoxFlightStream<FlightData>;

        async fn handshake(
            &self,
            request: Request<Streaming<HandshakeRequest>>,
        ) -> std::result::Result<Response<Self::HandshakeStream>, Status> {
            self.check_auth(&request)?;
            let mut s = request.into_inner();
            let payload = if let Some(first) = s.message().await? {
                first.payload
            } else {
                Bytes::new()
            };
            Ok(Response::new(Box::pin(futures_util::stream::once(async {
                Ok(HandshakeResponse {
                    protocol_version: 0,
                    payload,
                })
            }))))
        }

        async fn list_flights(
            &self,
            request: Request<Criteria>,
        ) -> std::result::Result<Response<Self::ListFlightsStream>, Status> {
            self.check_auth(&request)?;
            Ok(Response::new(Box::pin(futures_util::stream::empty())))
        }

        async fn get_flight_info(
            &self,
            _request: Request<FlightDescriptor>,
        ) -> std::result::Result<Response<FlightInfo>, Status> {
            Err(Status::unimplemented(
                "standalone worker handles DoExchange",
            ))
        }

        async fn poll_flight_info(
            &self,
            _request: Request<FlightDescriptor>,
        ) -> std::result::Result<Response<PollInfo>, Status> {
            Err(Status::unimplemented("poll_flight_info is not used"))
        }

        async fn get_schema(
            &self,
            _request: Request<FlightDescriptor>,
        ) -> std::result::Result<Response<SchemaResult>, Status> {
            Err(Status::unimplemented("get_schema is not used"))
        }

        async fn do_get(
            &self,
            _request: Request<Ticket>,
        ) -> std::result::Result<Response<Self::DoGetStream>, Status> {
            Err(Status::unimplemented(
                "standalone worker handles DoExchange",
            ))
        }

        async fn do_put(
            &self,
            _request: Request<Streaming<FlightData>>,
        ) -> std::result::Result<Response<Self::DoPutStream>, Status> {
            Err(Status::unimplemented(
                "standalone worker handles DoExchange",
            ))
        }

        async fn do_exchange(
            &self,
            request: Request<Streaming<FlightData>>,
        ) -> std::result::Result<Response<Self::DoExchangeStream>, Status> {
            self.check_auth(&request)?;
            let mut inbound = request.into_inner();
            let state = Arc::clone(&self.state);
            let (tx, mut rx) =
                tokio_mpsc::unbounded_channel::<std::result::Result<FlightData, Status>>();

            tokio::spawn(async move {
                while let Some(frame_res) = inbound.message().await.transpose() {
                    let frame = match frame_res {
                        Ok(f) => f,
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            break;
                        }
                    };
                    let (op_code, job_id) = match decode_exchange_meta(&frame.app_metadata) {
                        Ok(pair) => pair,
                        Err(e) => {
                            let _ = tx.send(Err(Status::invalid_argument(e.to_string())));
                            break;
                        }
                    };
                    let payload = frame.data_body;
                    let st = Arc::clone(&state);
                    let (status_code, resp_bytes) = if op_code == OP_PING {
                        st.dispatch_frame(op_code, job_id, &payload)
                    } else {
                        match tokio::task::spawn_blocking(move || {
                            st.dispatch_frame(op_code, job_id, &payload)
                        })
                        .await
                        {
                            Ok(pair) => pair,
                            Err(e) => (
                                RESP_ERR,
                                format!("worker compute task panicked: {}", e).into_bytes(),
                            ),
                        }
                    };
                    let meta = encode_exchange_meta(status_code, job_id);
                    let out_frame = FlightData {
                        flight_descriptor: None,
                        data_header: Bytes::new(),
                        app_metadata: Bytes::copy_from_slice(&meta),
                        data_body: Bytes::from(resp_bytes),
                    };
                    if tx.send(Ok(out_frame)).is_err() {
                        break;
                    }
                }
            });

            let out_stream = futures_util::stream::unfold(
                std::mem::replace(&mut rx, tokio_mpsc::unbounded_channel().1),
                |mut r| async move {
                    let item = r.recv().await?;
                    Some((item, r))
                },
            );
            Ok(Response::new(Box::pin(out_stream)))
        }

        async fn do_action(
            &self,
            request: Request<Action>,
        ) -> std::result::Result<Response<Self::DoActionStream>, Status> {
            self.check_auth(&request)?;
            let action = request.into_inner();
            match action.r#type.as_str() {
                "ping" => {
                    let body = format!(
                        "{{\"status\":\"ok\",\"version\":\"{}\",\"engine\":\"{}\"}}",
                        env!("CARGO_PKG_VERSION"),
                        self.state.local_engine().as_str()
                    );
                    let res = FlightActionResult {
                        body: Bytes::from(body.into_bytes()),
                    };
                    Ok(Response::new(Box::pin(futures_util::stream::once(async {
                        Ok(res)
                    }))))
                }
                other => Err(Status::unimplemented(format!(
                    "unknown worker Flight action '{}'",
                    other
                ))),
            }
        }

        async fn list_actions(
            &self,
            request: Request<Empty>,
        ) -> std::result::Result<Response<Self::ListActionsStream>, Status> {
            self.check_auth(&request)?;
            let actions = vec![Ok(ActionType {
                r#type: "ping".into(),
                description: "Return worker status and active local engine".into(),
            })];
            Ok(Response::new(Box::pin(futures_util::stream::iter(actions))))
        }
    }

    /// Lightweight single-process Arrow Flight distributed worker server.
    pub struct WorkerServer {
        local_addr: SocketAddr,
        state: Arc<WorkerState>,
        shutdown_tx: Option<oneshot::Sender<()>>,
        accept_thread: Option<std::thread::JoinHandle<()>>,
    }

    impl WorkerServer {
        /// Start a background Arrow Flight worker listening on `bind_addr` (pass `"127.0.0.1:0"` for ephemeral port)
        /// and dispatching node-local computations onto `local_engine`.
        pub fn spawn(bind_addr: &str, local_engine: Engine) -> Result<Self> {
            let env_token = std::env::var("TIDEGRAPH_CLUSTER_TOKEN")
                .ok()
                .filter(|s| !s.is_empty());
            Self::spawn_with_token(bind_addr, local_engine, env_token)
        }

        /// Start a background Arrow Flight worker with an explicit optional shared-secret token.
        pub fn spawn_with_token(
            bind_addr: &str,
            local_engine: Engine,
            auth_token: Option<String>,
        ) -> Result<Self> {
            let std_listener = std::net::TcpListener::bind(normalize_peer_addr(bind_addr))?;
            std_listener.set_nonblocking(true)?;
            let local_addr = std_listener.local_addr()?;
            let state = Arc::new(WorkerState::new(local_engine, auth_token));
            let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

            let state_clone = Arc::clone(&state);
            let handle = std::thread::spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                else {
                    return;
                };
                rt.block_on(async move {
                    let Ok(listener) = TcpListener::from_std(std_listener) else {
                        return;
                    };
                    let incoming = futures_util::stream::unfold(listener, |l| async move {
                        let res = l.accept().await.map(|(stream, _)| {
                            let _ = stream.set_nodelay(true);
                            stream
                        });
                        Some((res, l))
                    });
                    let svc = FlightServiceServer::new(WorkerFlightService { state: state_clone })
                        .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                        .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
                    let server_fut = Server::builder()
                        .tcp_nodelay(true)
                        .add_service(svc)
                        .serve_with_incoming(incoming);
                    tokio::select! {
                        _ = server_fut => {}
                        _ = shutdown_rx => {}
                    }
                });
            });

            Ok(Self {
                local_addr,
                state,
                shutdown_tx: Some(shutdown_tx),
                accept_thread: Some(handle),
            })
        }

        /// Run a foreground blocking Arrow Flight worker daemon until interrupted.
        pub fn serve_blocking(bind_addr: &str, local_engine: Engine) -> Result<()> {
            let env_token = std::env::var("TIDEGRAPH_CLUSTER_TOKEN")
                .ok()
                .filter(|s| !s.is_empty());
            Self::serve_blocking_with_token(bind_addr, local_engine, env_token)
        }

        /// Run a foreground blocking Arrow Flight worker daemon with an explicit optional token.
        pub fn serve_blocking_with_token(
            bind_addr: &str,
            local_engine: Engine,
            auth_token: Option<String>,
        ) -> Result<()> {
            let mut srv = Self::spawn_with_token(bind_addr, local_engine, auth_token)?;
            println!(
                "tidegraphd Flight worker listening on {} (local_engine={}, auth={})",
                srv.local_addr,
                srv.state.local_engine().as_str(),
                if srv.state.has_auth_token() {
                    "token"
                } else {
                    "open"
                }
            );
            if let Some(handle) = srv.accept_thread.take() {
                let _ = handle.join();
            }
            Ok(())
        }

        /// Bound TCP [`SocketAddr`] of this Arrow Flight worker.
        pub fn local_addr(&self) -> SocketAddr {
            self.local_addr
        }

        /// Snapshot cumulative bytes and messages handled by this worker process.
        pub fn stats(&self) -> TransportStats {
            self.state.stats()
        }

        /// Gracefully stop the Arrow Flight listener loop.
        pub fn shutdown(&mut self) {
            if let Some(tx) = self.shutdown_tx.take() {
                let _ = tx.send(());
            }
            if let Some(handle) = self.accept_thread.take() {
                let _ = handle.join();
            }
        }
    }

    impl Drop for WorkerServer {
        fn drop(&mut self) {
            self.shutdown();
        }
    }
}

#[cfg(not(feature = "flight"))]
mod flight_transport {
    use super::*;

    fn flight_disabled_err() -> Error {
        Error::BackendNotAvailable {
            backend: "flight".into(),
            reason: "enable Cargo feature `flight` on tidegraph / tg-distributed for remote Arrow Flight workers, or use register_inproc_cluster".into(),
        }
    }

    pub(crate) struct PeerConnectionPool {
        peers: Vec<String>,
    }

    impl PeerConnectionPool {
        pub fn new(peers: Vec<String>, _auth_token: Option<String>) -> Result<Self> {
            let _ = peers;
            Err(flight_disabled_err())
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.peers.len()
        }

        #[inline]
        pub fn peers(&self) -> &[String] {
            &self.peers
        }

        #[allow(clippy::too_many_arguments)]
        pub fn call(
            &self,
            _peer_idx: usize,
            _op_code: u32,
            _job_id: u64,
            _payload: &[u8],
            _tx_counter: &AtomicU64,
            _rx_counter: &AtomicU64,
            _msg_counter: &AtomicU64,
        ) -> Result<Vec<u8>> {
            Err(flight_disabled_err())
        }
    }

    /// Stub handle when `tg-distributed` is built without `--features flight`.
    pub struct WorkerServer {
        local_addr: SocketAddr,
    }

    impl WorkerServer {
        pub fn spawn(bind_addr: &str, local_engine: Engine) -> Result<Self> {
            Self::spawn_with_token(bind_addr, local_engine, None)
        }

        pub fn spawn_with_token(
            _bind_addr: &str,
            _local_engine: Engine,
            _auth_token: Option<String>,
        ) -> Result<Self> {
            Err(flight_disabled_err())
        }

        pub fn serve_blocking(bind_addr: &str, local_engine: Engine) -> Result<()> {
            Self::serve_blocking_with_token(bind_addr, local_engine, None)
        }

        pub fn serve_blocking_with_token(
            _bind_addr: &str,
            _local_engine: Engine,
            _auth_token: Option<String>,
        ) -> Result<()> {
            Err(flight_disabled_err())
        }

        pub fn local_addr(&self) -> SocketAddr {
            self.local_addr
        }

        pub fn stats(&self) -> TransportStats {
            TransportStats::default()
        }

        pub fn shutdown(&mut self) {}
    }
}

pub(crate) use flight_transport::PeerConnectionPool;
pub use flight_transport::WorkerServer;

// ============================================================================
// SHARED WORKER KERNELS
// ============================================================================

pub(crate) fn execute_pull_step(
    local_engine: &Engine,
    shard: &GraphPartitionShard,
    req: &PullStepReq,
) -> Result<PullStepResp> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, shard.edge_work_estimate())?
    {
        let dev = shard.get_or_upload_device(gpu.as_ref())?;
        let mode = match req.mode {
            PullStepMode::PageRank => ShardPullMode::PageRank,
            PullStepMode::Eigenvector => ShardPullMode::Eigenvector,
            PullStepMode::Katz => ShardPullMode::Katz,
        };
        let out = gpu.pull_step(
            &dev,
            mode,
            req.alpha,
            req.beta_base,
            &req.owned_values,
            &req.mirror_values,
            req.owned_teleport.as_deref(),
        )?;
        return Ok(PullStepResp {
            next_owned: out.next_owned,
            local_l1_diff: out.local_l1_diff,
            local_l2_sq: out.local_l2_sq,
            local_dangling_sum: out.local_dangling_sum,
        });
    }
    let m = shard.num_local_nodes;
    let mut next_owned = vec![0.0_f32; m];

    next_owned
        .par_iter_mut()
        .enumerate()
        .for_each(|(local_v, out_val)| {
            let s = shard.in_indptr[local_v] as usize;
            let e = shard.in_indptr[local_v + 1] as usize;
            let mut acc = 0.0_f64;
            for pos in s..e {
                let idx = shard.in_local_or_mirror_srcs[pos] as usize;
                let src_score = if idx < m {
                    req.owned_values[idx]
                } else {
                    req.mirror_values[idx - m]
                };
                let w = match req.mode {
                    PullStepMode::PageRank => shard.in_norm_weights[pos],
                    PullStepMode::Eigenvector | PullStepMode::Katz => shard.in_raw_weights[pos],
                };
                acc += (src_score as f64) * (w as f64);
            }
            *out_val = match req.mode {
                PullStepMode::PageRank => {
                    if let Some(tp) = &req.owned_teleport {
                        ((req.beta_base as f64) * (tp[local_v] as f64) + (req.alpha as f64) * acc)
                            as f32
                    } else {
                        ((req.beta_base as f64) + (req.alpha as f64) * acc) as f32
                    }
                }
                PullStepMode::Eigenvector => acc as f32,
                PullStepMode::Katz => ((req.beta_base as f64) + (req.alpha as f64) * acc) as f32,
            };
        });

    let mut local_l1_diff = 0.0_f64;
    let mut local_l2_sq = 0.0_f64;
    let mut local_dangling_sum = 0.0_f64;
    for i in 0..m {
        local_l1_diff += (next_owned[i] - req.owned_values[i]).abs() as f64;
        local_l2_sq += (next_owned[i] as f64) * (next_owned[i] as f64);
        if shard.local_out_weight_sums[i] <= 0.0 {
            local_dangling_sum += next_owned[i] as f64;
        }
    }

    Ok(PullStepResp {
        next_owned,
        local_l1_diff,
        local_l2_sq,
        local_dangling_sum,
    })
}

pub(crate) fn execute_degree_shard(
    local_engine: &Engine,
    shard: &GraphPartitionShard,
    weighted: bool,
    global_n: usize,
) -> Result<Vec<f32>> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, shard.edge_work_estimate())?
    {
        let dev = shard.get_or_upload_device(gpu.as_ref())?;
        return gpu.degree_shard(&dev, weighted, global_n);
    }
    let m = shard.num_local_nodes;
    if global_n <= 1 {
        return Ok(vec![0.0; m]);
    }
    let scale = 1.0 / ((global_n - 1) as f32);
    let mut out = vec![0.0_f32; m];
    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        if weighted {
            *slot = shard.local_out_weight_sums[i] * scale;
        } else {
            let deg = (shard.out_indptr[i + 1] - shard.out_indptr[i]) as f32;
            *slot = deg * scale;
        }
    });
    Ok(out)
}

pub(crate) fn execute_wcc_relax(
    local_engine: &Engine,
    shard: &GraphPartitionShard,
    global_labels: &[u32],
) -> Result<Vec<(u32, u32)>> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, shard.edge_work_estimate())?
    {
        let dev = shard.get_or_upload_device(gpu.as_ref())?;
        return gpu.wcc_relax(&dev, global_labels);
    }
    let mut proposals = Vec::new();
    for local_u in 0..shard.num_local_nodes {
        let gid_u = (shard.start_node + local_u) as u32;
        let lbl_u = global_labels[gid_u as usize];
        let s = shard.out_indptr[local_u] as usize;
        let e = shard.out_indptr[local_u + 1] as usize;
        for &gid_v in &shard.out_indices[s..e] {
            let lbl_v = global_labels[gid_v as usize];
            if lbl_u < lbl_v {
                proposals.push((gid_v, lbl_u));
            } else if lbl_v < lbl_u {
                proposals.push((gid_u, lbl_v));
            }
        }
    }
    Ok(proposals)
}

pub(crate) fn execute_bfs_expand(
    local_engine: &Engine,
    shard: &GraphPartitionShard,
    cur_depth: u32,
    owned_frontier: &[u32],
) -> Result<Vec<u32>> {
    if let Some(gpu) =
        global_registry().resolve_shard_plugin(local_engine, shard.edge_work_estimate())?
    {
        let dev = shard.get_or_upload_device(gpu.as_ref())?;
        return gpu.bfs_expand(&dev, cur_depth, owned_frontier);
    }
    let mut discovered = Vec::new();
    for &gid_u in owned_frontier {
        let u = gid_u as usize;
        if u >= shard.start_node && u < shard.start_node + shard.num_local_nodes {
            let local_u = u - shard.start_node;
            let s = shard.out_indptr[local_u] as usize;
            let e = shard.out_indptr[local_u + 1] as usize;
            discovered.extend_from_slice(&shard.out_indices[s..e]);
        }
    }
    discovered.sort_unstable();
    discovered.dedup();
    Ok(discovered)
}

fn execute_build_sim_tile(local_engine: &Engine, req: DecodedBuildTileReq) -> Result<CsrTileWire> {
    let anchor = req.anchor;
    let mut workspace = TopKHeapWorkspace::new(anchor.start_node_id, anchor.num_nodes, req.top_k)?;
    let kernel_op = match req.mode {
        SimilarityMode::Exact => KernelOp::Jaccard,
        SimilarityMode::ApproxDoph => KernelOp::MinHash,
    };

    for incoming in req.all_shards {
        let work_est = anchor.num_nodes.saturating_mul(incoming.num_nodes);
        let kernel =
            global_registry().resolve_kernel(local_engine, kernel_op, work_est, req.top_k)?;
        match req.mode {
            SimilarityMode::Exact => {
                kernel.jaccard_tile(
                    &anchor,
                    &incoming,
                    &req.idf_weights,
                    req.threshold_tau,
                    &mut workspace,
                )?;
            }
            SimilarityMode::ApproxDoph => {
                let a_sig = encode_doph_signatures(&anchor, &req.idf_weights, DEFAULT_DOPH_SEED)?;
                let b_sig = encode_doph_signatures(&incoming, &req.idf_weights, DEFAULT_DOPH_SEED)?;
                kernel.minhash_tile(&a_sig, &b_sig, req.threshold_tau, &mut workspace)?;
            }
        }
    }

    let csr = workspace.into_csr_tile()?;
    Ok(CsrTileWire {
        num_nodes: csr.num_nodes,
        indptr: csr.indptr,
        indices: csr.indices,
        weights: csr.weights,
    })
}
