//! Fixed 24-byte framed `std::net::TcpStream` RPC protocol, persistent [`TcpConnectionPool`],
//! optional shared-secret token auth, and single-process [`WorkerServer`].
//!
//! Frame layout (little-endian, 24 bytes):
//! - `[0..4]`: Magic `*b"TGD1"`
//! - `[4..8]`: `op_code: u32`
//! - `[8..16]`: `job_id: u64`
//! - `[16..24]`: `payload_len: u64`
//!
//! Followed immediately by `payload_len` binary payload bytes encoded via [`crate::wire`].
//! Zero tokio/gRPC/Protobuf/JSON dependencies on the wire.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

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
    execute_kcore_hindex_step, execute_lpa_step, execute_modularity_shard, execute_propagate_step,
    execute_sssp_relax, execute_triangles_shard, validate_nonneg_weights,
};
use crate::partitioner::{GraphPartitionShard, load_partition_shard_from_catalog};
use crate::transport::TransportStats;
use crate::wire::{
    DecodedBuildTileReq, decode_bfs_req, decode_bipartite_gather_req, decode_build_cosine_req,
    decode_build_kernel_tile_req, decode_build_tile_req, decode_degree_req, decode_f32_vec_payload,
    decode_install_bipartite_req, decode_install_propagate_req, decode_load_disk_shard_req,
    decode_partition_shard, decode_propagate_step_req, decode_pull_step_req, decode_triangles_req,
    decode_u32_f32_pairs, decode_u32_vec_payload, encode_csr_tile_wire, encode_dag_export_resp,
    encode_f32_slice_and_f64, encode_f32_slice_payload, encode_modularity_resp,
    encode_pull_step_resp, encode_shard_meta, encode_triangles_resp, encode_u32_f32_pairs,
    encode_u32_pairs_payload, encode_u32_slice_and_u64, encode_u32_slice_payload,
};

const FRAME_MAGIC: [u8; 4] = *b"TGD1";
const MAX_PREAUTH_FRAME_BYTES: usize = 4096;
const MAX_AUTHED_FRAME_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB safety ceiling per RPC frame

pub(crate) const OP_PING: u32 = 1;
pub(crate) const OP_INSTALL_SHARD: u32 = 2;
pub(crate) const OP_PULL_STEP: u32 = 3;
pub(crate) const OP_DEGREE_SHARD: u32 = 4;
pub(crate) const OP_WCC_RELAX: u32 = 5;
pub(crate) const OP_BFS_EXPAND: u32 = 6;
pub(crate) const OP_BUILD_SIM_TILE: u32 = 7;
pub(crate) const OP_RELEASE_JOB: u32 = 8;
pub(crate) const OP_AUTH: u32 = 10;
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
pub(crate) const OP_SHUTDOWN: u32 = 99;

const RESP_OK: u32 = 200;
const RESP_ERR_INVALID_ARG: u32 = 400;
const RESP_ERR: u32 = 500;
const RESP_ERR_BACKEND_UNSUPPORTED: u32 = 501;
const RESP_ERR_BACKEND_UNAVAILABLE: u32 = 503;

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
    /// Sparse boundary values pushed into this worker's `mirror_gids` slots (`len == shard.mirror_gids.len()`).
    pub mirror_values: Vec<f32>,
    /// Current local owned values (`len == shard.num_local_nodes`).
    pub owned_values: Vec<f32>,
    /// Optional teleport weights for owned vertices (`PPR`).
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

pub(crate) fn write_frame(
    stream: &mut TcpStream,
    op_code: u32,
    job_id: u64,
    payload: &[u8],
) -> Result<()> {
    let mut hdr = [0_u8; 24];
    hdr[0..4].copy_from_slice(&FRAME_MAGIC);
    hdr[4..8].copy_from_slice(&op_code.to_le_bytes());
    hdr[8..16].copy_from_slice(&job_id.to_le_bytes());
    hdr[16..24].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    stream.write_all(&hdr)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()?;
    Ok(())
}

fn decode_header(hdr: &[u8; 24], max_len_bytes: usize) -> Result<(u32, u64, usize)> {
    if hdr[0..4] != FRAME_MAGIC {
        return Err(Error::Runtime(
            "invalid TGD1 frame magic on TCP stream".into(),
        ));
    }
    let op_code = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let job_id = u64::from_le_bytes([
        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
    ]);
    let len_u64 = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    if len_u64 > (max_len_bytes as u64) {
        return Err(Error::Runtime(format!(
            "frame payload {} bytes exceeds limit {} bytes",
            len_u64, max_len_bytes
        )));
    }
    Ok((op_code, job_id, len_u64 as usize))
}

pub(crate) fn read_frame(
    stream: &mut TcpStream,
    max_len_bytes: usize,
) -> Result<(u32, u64, Vec<u8>)> {
    let mut hdr = [0_u8; 24];
    stream.read_exact(&mut hdr)?;
    let (op_code, job_id, len) = decode_header(&hdr, max_len_bytes)?;
    let mut buf = vec![0_u8; len];
    if len > 0 {
        stream.read_exact(&mut buf)?;
    }
    Ok((op_code, job_id, buf))
}

fn read_frame_or_eof(
    stream: &mut TcpStream,
    max_len_bytes: usize,
) -> Result<Option<(u32, u64, Vec<u8>)>> {
    let mut hdr = [0_u8; 24];
    match stream.read(&mut hdr[0..1]) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::UnexpectedEof
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(Error::Io(e)),
    }
    stream.read_exact(&mut hdr[1..24])?;
    let (op_code, job_id, len) = decode_header(&hdr, max_len_bytes)?;
    let mut buf = vec![0_u8; len];
    if len > 0 {
        stream.read_exact(&mut buf)?;
    }
    Ok(Some((op_code, job_id, buf)))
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

/// Normalize `"10.0.0.1:7687"` or `"tcp://10.0.0.1:7687"` into a raw `"host:port"` endpoint string.
pub fn normalize_peer_addr(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("tcp://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed)
}

/// Persistent per-peer TCP connection pool with optional shared-secret authentication handshake
/// and automatic 1-shot reconnect if an idle socket was closed by the remote peer.
pub(crate) struct TcpConnectionPool {
    peers: Vec<String>,
    idle_conns: Vec<Mutex<Vec<TcpStream>>>,
    auth_token: Option<String>,
}

impl TcpConnectionPool {
    pub fn new(peers: Vec<String>, auth_token: Option<String>) -> Self {
        let mut idle_conns = Vec::with_capacity(peers.len());
        for _ in 0..peers.len() {
            idle_conns.push(Mutex::new(Vec::new()));
        }
        Self {
            peers,
            idle_conns,
            auth_token: auth_token.filter(|s| !s.is_empty()),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.peers.len()
    }

    #[inline]
    pub fn peers(&self) -> &[String] {
        &self.peers
    }

    fn dial_fresh(
        &self,
        peer_idx: usize,
        tx_counter: &AtomicU64,
        rx_counter: &AtomicU64,
        msg_counter: &AtomicU64,
    ) -> Result<TcpStream> {
        let addr = &self.peers[peer_idx];
        let mut stream = TcpStream::connect(addr)
            .map_err(|e| Error::Runtime(format!("connect worker '{}' failed: {}", addr, e)))?;
        let _ = stream.set_nodelay(true);
        stream.set_read_timeout(Some(Duration::from_secs(120)))?;
        stream.set_write_timeout(Some(Duration::from_secs(120)))?;

        if let Some(token) = &self.auth_token {
            let tok_bytes = token.as_bytes();
            write_frame(&mut stream, OP_AUTH, 0, tok_bytes)?;
            tx_counter.fetch_add((24 + tok_bytes.len()) as u64, Ordering::Relaxed);
            msg_counter.fetch_add(1, Ordering::Relaxed);

            let (status, _job, resp) = read_frame(&mut stream, MAX_PREAUTH_FRAME_BYTES)?;
            rx_counter.fetch_add((24 + resp.len()) as u64, Ordering::Relaxed);
            if status != RESP_OK {
                let msg = String::from_utf8_lossy(&resp).into_owned();
                return Err(Error::Runtime(format!(
                    "worker '{}' authentication rejected: {}",
                    addr, msg
                )));
            }
        }
        Ok(stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn exchange_once(
        stream: &mut TcpStream,
        addr: &str,
        op_code: u32,
        job_id: u64,
        payload: &[u8],
        tx_counter: &AtomicU64,
        rx_counter: &AtomicU64,
        msg_counter: &AtomicU64,
    ) -> Result<Vec<u8>> {
        write_frame(stream, op_code, job_id, payload)?;
        tx_counter.fetch_add((24 + payload.len()) as u64, Ordering::Relaxed);
        msg_counter.fetch_add(1, Ordering::Relaxed);

        let (status, _job, resp) = read_frame(stream, MAX_AUTHED_FRAME_BYTES)?;
        rx_counter.fetch_add((24 + resp.len()) as u64, Ordering::Relaxed);

        if status == RESP_OK {
            Ok(resp)
        } else {
            let msg = String::from_utf8_lossy(&resp).into_owned();
            match status {
                RESP_ERR_BACKEND_UNAVAILABLE => {
                    let (backend, reason) = msg
                        .split_once('\n')
                        .map(|(b, r)| (b.to_string(), r.to_string()))
                        .unwrap_or_else(|| ("gpu".to_string(), msg));
                    Err(Error::BackendNotAvailable {
                        backend,
                        reason: format!("worker '{}': {}", addr, reason),
                    })
                }
                RESP_ERR_BACKEND_UNSUPPORTED => {
                    let mut parts = msg.splitn(3, '\n');
                    let backend = parts.next().unwrap_or("gpu").to_string();
                    let algorithm = parts.next().unwrap_or("unknown").to_string();
                    let reason = parts.next().unwrap_or(&msg).to_string();
                    Err(Error::BackendUnsupported {
                        backend,
                        algorithm,
                        reason: format!("worker '{}': {}", addr, reason),
                    })
                }
                RESP_ERR_INVALID_ARG => Err(Error::InvalidArgument(format!(
                    "worker '{}': {}",
                    addr, msg
                ))),
                _ => Err(Error::Runtime(format!("worker '{}' error: {}", addr, msg))),
            }
        }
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
        let addr = &self.peers[peer_idx];
        let pooled = self
            .idle_conns
            .get(peer_idx)
            .and_then(|m| m.lock().ok().and_then(|mut v| v.pop()));

        if let Some(mut stream) = pooled {
            match Self::exchange_once(
                &mut stream,
                addr,
                op_code,
                job_id,
                payload,
                tx_counter,
                rx_counter,
                msg_counter,
            ) {
                Ok(resp) => {
                    if let Ok(mut guard) = self.idle_conns[peer_idx].lock() {
                        guard.push(stream);
                    }
                    return Ok(resp);
                }
                Err(Error::Io(_)) => {
                    // Idle pooled TCP connection dropped by OS/peer; dial fresh once below.
                }
                Err(other) => return Err(other),
            }
        }

        let mut fresh = self.dial_fresh(peer_idx, tx_counter, rx_counter, msg_counter)?;
        let resp = Self::exchange_once(
            &mut fresh,
            addr,
            op_code,
            job_id,
            payload,
            tx_counter,
            rx_counter,
            msg_counter,
        )?;
        if let Ok(mut guard) = self.idle_conns[peer_idx].lock() {
            guard.push(fresh);
        }
        Ok(resp)
    }
}

struct WorkerState {
    local_engine: Engine,
    auth_token: Option<String>,
    jobs: RwLock<HashMap<u64, Arc<GraphPartitionShard>>>,
    sym_jobs: RwLock<HashMap<u64, Arc<LocalSymShard>>>,
    dag_jobs: RwLock<HashMap<u64, Arc<LocalDagShard>>>,
    bipartite_jobs: RwLock<HashMap<u64, Arc<LocalBipartiteShard>>>,
    propagate_jobs: RwLock<HashMap<u64, Arc<LocalPropagateJob>>>,
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    messages_handled: AtomicU64,
}

/// Lightweight single-process distributed worker server (`tidegraphd` / `python -m tidegraph worker`).
pub struct WorkerServer {
    local_addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
    state: Arc<WorkerState>,
    accept_thread: Option<JoinHandle<()>>,
}

impl WorkerServer {
    /// Start a background single-process worker listening on `bind_addr` (pass `"127.0.0.1:0"` for ephemeral port)
    /// and dispatching node-local computations onto `local_engine`.
    ///
    /// Automatically enforces `TIDEGRAPH_CLUSTER_TOKEN` if set in the environment.
    pub fn spawn(bind_addr: &str, local_engine: Engine) -> Result<Self> {
        let env_token = std::env::var("TIDEGRAPH_CLUSTER_TOKEN")
            .ok()
            .filter(|s| !s.is_empty());
        Self::spawn_with_token(bind_addr, local_engine, env_token)
    }

    /// Start a background single-process worker with an explicit optional shared-secret token.
    pub fn spawn_with_token(
        bind_addr: &str,
        local_engine: Engine,
        auth_token: Option<String>,
    ) -> Result<Self> {
        ensure_builtin_backends();
        let listener = TcpListener::bind(normalize_peer_addr(bind_addr))?;
        let local_addr = listener.local_addr()?;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let state = Arc::new(WorkerState {
            local_engine,
            auth_token: auth_token.filter(|s| !s.is_empty()),
            jobs: RwLock::new(HashMap::new()),
            sym_jobs: RwLock::new(HashMap::new()),
            dag_jobs: RwLock::new(HashMap::new()),
            bipartite_jobs: RwLock::new(HashMap::new()),
            propagate_jobs: RwLock::new(HashMap::new()),
            tx_bytes: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
            messages_handled: AtomicU64::new(0),
        });

        let stop_clone = Arc::clone(&stop_flag);
        let state_clone = Arc::clone(&state);
        let handle = thread::spawn(move || {
            for incoming in listener.incoming() {
                if stop_clone.load(Ordering::Relaxed) {
                    break;
                }
                if let Ok(mut stream) = incoming {
                    let _ = stream.set_nodelay(true);
                    let st = Arc::clone(&state_clone);
                    let sf = Arc::clone(&stop_clone);
                    thread::spawn(move || {
                        let _ = handle_connection(&mut stream, &st, &sf);
                    });
                }
            }
        });

        Ok(Self {
            local_addr,
            stop_flag,
            state,
            accept_thread: Some(handle),
        })
    }

    /// Run a foreground blocking worker daemon until interrupted or sent `OP_SHUTDOWN`.
    pub fn serve_blocking(bind_addr: &str, local_engine: Engine) -> Result<()> {
        let env_token = std::env::var("TIDEGRAPH_CLUSTER_TOKEN")
            .ok()
            .filter(|s| !s.is_empty());
        Self::serve_blocking_with_token(bind_addr, local_engine, env_token)
    }

    /// Run a foreground blocking worker daemon with an explicit optional shared-secret token.
    pub fn serve_blocking_with_token(
        bind_addr: &str,
        local_engine: Engine,
        auth_token: Option<String>,
    ) -> Result<()> {
        let mut srv = Self::spawn_with_token(bind_addr, local_engine, auth_token)?;
        println!(
            "tidegraphd listening on {} (local_engine={}, auth={})",
            srv.local_addr,
            srv.state.local_engine.as_str(),
            if srv.state.auth_token.is_some() {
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

    /// Bound TCP [`SocketAddr`] of this worker.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Snapshot cumulative bytes and messages handled by this worker process.
    pub fn stats(&self) -> TransportStats {
        TransportStats {
            tx_bytes: self.state.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.state.rx_bytes.load(Ordering::Relaxed),
            messages_sent: self.state.messages_handled.load(Ordering::Relaxed),
        }
    }

    /// Gracefully stop the listener loop.
    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Ok(mut stream) = TcpStream::connect(self.local_addr) {
            if let Some(tok) = &self.state.auth_token {
                let _ = write_frame(&mut stream, OP_AUTH, 0, tok.as_bytes());
                let _ = read_frame(&mut stream, MAX_PREAUTH_FRAME_BYTES);
            }
            let _ = write_frame(&mut stream, OP_SHUTDOWN, 0, &[]);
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

fn handle_connection(
    stream: &mut TcpStream,
    state: &WorkerState,
    stop_flag: &AtomicBool,
) -> Result<()> {
    let mut authenticated = state.auth_token.is_none();

    loop {
        if stop_flag.load(Ordering::Relaxed) {
            break;
        }
        let max_len = if authenticated {
            MAX_AUTHED_FRAME_BYTES
        } else {
            MAX_PREAUTH_FRAME_BYTES
        };
        let Some((op_code, job_id, payload)) = read_frame_or_eof(stream, max_len)? else {
            break;
        };

        state
            .rx_bytes
            .fetch_add((24 + payload.len()) as u64, Ordering::Relaxed);
        state.messages_handled.fetch_add(1, Ordering::Relaxed);

        if !authenticated && op_code != OP_AUTH {
            let err_bytes = b"unauthorized: TIDEGRAPH_CLUSTER_TOKEN required";
            state
                .tx_bytes
                .fetch_add((24 + err_bytes.len()) as u64, Ordering::Relaxed);
            write_frame(stream, RESP_ERR, job_id, err_bytes)?;
            break;
        }

        let mut should_close = false;
        let result: Result<Vec<u8>> = (|| -> Result<Vec<u8>> {
            match op_code {
                OP_AUTH => match &state.auth_token {
                    None => {
                        authenticated = true;
                        Ok(b"ok".to_vec())
                    }
                    Some(expected) => {
                        if constant_time_eq(&payload, expected.as_bytes()) {
                            authenticated = true;
                            Ok(b"ok".to_vec())
                        } else {
                            should_close = true;
                            Err(Error::Runtime("invalid cluster auth token".into()))
                        }
                    }
                },
                OP_PING => Ok(state.local_engine.as_str().as_bytes().to_vec()),
                OP_SHUTDOWN => {
                    stop_flag.store(true, Ordering::Relaxed);
                    should_close = true;
                    Ok(b"bye".to_vec())
                }
                OP_INSTALL_SHARD => {
                    let shard = decode_partition_shard(&payload)?;
                    let mut guard = state
                        .jobs
                        .write()
                        .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
                    guard.insert(job_id, Arc::new(shard));
                    Ok(Vec::new())
                }
                OP_LOAD_DISK_SHARD => {
                    let (backing_path, is_graphar, chunk_nodes, rank, world_size) =
                        decode_load_disk_shard_req(&payload)?;
                    let p = Path::new(&backing_path);
                    let catalog = if is_graphar {
                        DiskGraphCatalog::scan_graphar(p)?
                    } else {
                        DiskGraphCatalog::scan_ipc(p, chunk_nodes)?
                    };
                    let shard = load_partition_shard_from_catalog(&catalog, rank, world_size)?;
                    let meta = ShardMeta::from_shard(&shard);
                    let mut guard = state
                        .jobs
                        .write()
                        .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
                    guard.insert(job_id, Arc::new(shard));
                    Ok(encode_shard_meta(&meta))
                }
                OP_RELEASE_JOB => {
                    if let Ok(mut guard) = state.jobs.write() {
                        guard.remove(&job_id);
                    }
                    if let Ok(mut guard) = state.sym_jobs.write() {
                        guard.remove(&job_id);
                    }
                    if let Ok(mut guard) = state.dag_jobs.write() {
                        guard.remove(&job_id);
                    }
                    if let Ok(mut guard) = state.bipartite_jobs.write() {
                        guard.remove(&job_id);
                    }
                    if let Ok(mut guard) = state.propagate_jobs.write() {
                        guard.remove(&job_id);
                    }
                    Ok(Vec::new())
                }
                OP_PULL_STEP => {
                    let req = decode_pull_step_req(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let resp = execute_pull_step(&state.local_engine, &shard, &req)?;
                    Ok(encode_pull_step_resp(&resp))
                }
                OP_FORWARD_SPMV_STEP => {
                    let auth_vec = decode_f32_vec_payload(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let (next_hub, local_l2_sq) =
                        execute_forward_spmv_step(&state.local_engine, &shard, &auth_vec)?;
                    Ok(encode_f32_slice_and_f64(&next_hub, local_l2_sq))
                }
                OP_DEGREE_SHARD => {
                    let (weighted, global_n) = decode_degree_req(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let scores =
                        execute_degree_shard(&state.local_engine, &shard, weighted, global_n)?;
                    Ok(encode_f32_slice_payload(&scores))
                }
                OP_WCC_RELAX => {
                    let global_labels = decode_u32_vec_payload(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let updates = execute_wcc_relax(&state.local_engine, &shard, &global_labels)?;
                    Ok(encode_u32_pairs_payload(&updates))
                }
                OP_BFS_EXPAND => {
                    let (cur_depth, frontier) = decode_bfs_req(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let next_vertices =
                        execute_bfs_expand(&state.local_engine, &shard, cur_depth, &frontier)?;
                    Ok(encode_u32_slice_payload(&next_vertices))
                }
                OP_SSSP_CHECK_NONNEG => {
                    let shard = get_shard(state, job_id)?;
                    validate_nonneg_weights(&shard)?;
                    Ok(Vec::new())
                }
                OP_SSSP_RELAX => {
                    let active_owned = decode_u32_f32_pairs(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let proposals = execute_sssp_relax(&state.local_engine, &shard, &active_owned)?;
                    Ok(encode_u32_f32_pairs(&proposals))
                }
                OP_UNDIR_DEG_SHARD => {
                    let sym = get_or_build_sym_shard(state, job_id)?;
                    Ok(encode_u32_slice_payload(&sym.simple_deg))
                }
                OP_KCORE_HINDEX_STEP => {
                    let global_core = decode_u32_vec_payload(&payload)?;
                    let sym = get_or_build_sym_shard(state, job_id)?;
                    let (next_owned, changed) =
                        execute_kcore_hindex_step(&state.local_engine, &sym, &global_core)?;
                    Ok(encode_u32_slice_and_u64(&next_owned, changed))
                }
                OP_LPA_STEP => {
                    let (iter, cur_labels) = decode_bfs_req(&payload)?;
                    let sym = get_or_build_sym_shard(state, job_id)?;
                    let (next_owned, changed) =
                        execute_lpa_step(&state.local_engine, &sym, iter, &cur_labels)?;
                    Ok(encode_u32_slice_and_u64(&next_owned, changed))
                }
                OP_MODULARITY_SHARD => {
                    let (num_comm_u32, labels) = decode_bfs_req(&payload)?;
                    let sym = get_or_build_sym_shard(state, job_id)?;
                    let (iw, ts, tot) = execute_modularity_shard(
                        &state.local_engine,
                        &sym,
                        num_comm_u32 as usize,
                        &labels,
                    )?;
                    Ok(encode_modularity_resp(&iw, &ts, tot))
                }
                OP_EXPORT_DAG_SHARD => {
                    let global_deg = decode_u32_vec_payload(&payload)?;
                    let sym = get_or_build_sym_shard(state, job_id)?;
                    let dag = Arc::new(build_local_dag_shard(&sym, &global_deg));
                    let encoded =
                        encode_dag_export_resp(&dag.dag_indptr, &dag.dag_indices, &dag.mirror_vids);
                    let mut guard = state
                        .dag_jobs
                        .write()
                        .map_err(|_| Error::Internal("poisoned worker dag table".into()))?;
                    guard.insert(job_id, dag);
                    Ok(encoded)
                }
                OP_TRIANGLES_SHARD => {
                    let (global_n, mirror_ip, mirror_idx) = decode_triangles_req(&payload)?;
                    let dag = get_dag_shard(state, job_id)?;
                    let (local_total, inc) = execute_triangles_shard(
                        &state.local_engine,
                        &dag,
                        global_n,
                        &mirror_ip,
                        &mirror_idx,
                    )?;
                    Ok(encode_triangles_resp(local_total, &inc))
                }
                OP_INSTALL_BIPARTITE_SHARD => {
                    let bsh = Arc::new(decode_install_bipartite_req(&payload)?);
                    let df = compute_bipartite_shard_df(&bsh);
                    let mut guard = state
                        .bipartite_jobs
                        .write()
                        .map_err(|_| Error::Internal("poisoned worker bipartite table".into()))?;
                    guard.insert(job_id, bsh);
                    Ok(encode_u32_slice_payload(&df))
                }
                OP_BIPARTITE_SCATTER => {
                    let cur_x_owned = decode_f32_vec_payload(&payload)?;
                    let bsh = get_bipartite_shard(state, job_id)?;
                    let (entity_z, dangling) =
                        execute_bipartite_scatter(&state.local_engine, &bsh, &cur_x_owned)?;
                    Ok(encode_f32_slice_and_f64(&entity_z, dangling as f64))
                }
                OP_BIPARTITE_GATHER => {
                    let (restart_coeff, alpha, cur_x_owned, z_scaled) =
                        decode_bipartite_gather_req(&payload)?;
                    let bsh = get_bipartite_shard(state, job_id)?;
                    let (next_x, diff) = execute_bipartite_gather(
                        &state.local_engine,
                        &bsh,
                        restart_coeff,
                        alpha,
                        &cur_x_owned,
                        &z_scaled,
                    )?;
                    Ok(encode_f32_slice_and_f64(&next_x, diff as f64))
                }
                OP_BUILD_SIM_TILE => {
                    let decoded = decode_build_tile_req(&payload)?;
                    let wire = execute_build_sim_tile(&state.local_engine, decoded)?;
                    Ok(encode_csr_tile_wire(&wire))
                }
                OP_BUILD_COSINE_TILE => {
                    let decoded = decode_build_cosine_req(&payload)?;
                    let wire = execute_build_cosine_tile(
                        &state.local_engine,
                        decoded.top_k,
                        decoded.threshold_tau,
                        decoded.anchor,
                        decoded.all_shards,
                    )?;
                    Ok(encode_csr_tile_wire(&wire))
                }
                OP_BUILD_KERNEL_TILE => {
                    let decoded = decode_build_kernel_tile_req(&payload)?;
                    let wire = execute_build_custom_kernel_tile(
                        &state.local_engine,
                        decoded.anchor_start,
                        decoded.anchor_count,
                        &decoded.nodes,
                        &decoded.spec,
                    )?;
                    Ok(encode_csr_tile_wire(&wire))
                }
                OP_INSTALL_PROPAGATE_JOB => {
                    let decoded = decode_install_propagate_req(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let sym = if decoded.spec.direction == PropagateDirection::Undirected {
                        Some(get_or_build_sym_shard(state, job_id)?)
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
                    let mut guard = state.propagate_jobs.write().map_err(|_| {
                        Error::Internal("poisoned worker propagate_jobs table".into())
                    })?;
                    guard.insert(job_id, pjob);
                    Ok(resp)
                }
                OP_PROPAGATE_STEP => {
                    let (iter, boundary_states) = decode_propagate_step_req(&payload)?;
                    let shard = get_shard(state, job_id)?;
                    let pjob = get_propagate_job(state, job_id)?;
                    let sym = if pjob.spec.direction == PropagateDirection::Undirected {
                        Some(get_or_build_sym_shard(state, job_id)?)
                    } else {
                        None
                    };
                    let (next_owned, local_diff) = execute_propagate_step(
                        &state.local_engine,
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
        })();

        match result {
            Ok(bytes) => {
                state
                    .tx_bytes
                    .fetch_add((24 + bytes.len()) as u64, Ordering::Relaxed);
                write_frame(stream, RESP_OK, job_id, &bytes)?;
            }
            Err(err) => {
                let (status_code, err_bytes) = match &err {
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
                state
                    .tx_bytes
                    .fetch_add((24 + err_bytes.len()) as u64, Ordering::Relaxed);
                write_frame(stream, status_code, job_id, &err_bytes)?;
            }
        }

        if should_close {
            break;
        }
    }
    Ok(())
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
            let mut acc = 0.0_f32;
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
                acc += src_score * w;
            }
            *out_val = match req.mode {
                PullStepMode::PageRank => {
                    if let Some(tp) = &req.owned_teleport {
                        req.beta_base * tp[local_v] + req.alpha * acc
                    } else {
                        req.beta_base + req.alpha * acc
                    }
                }
                PullStepMode::Eigenvector => acc,
                PullStepMode::Katz => req.beta_base + req.alpha * acc,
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
