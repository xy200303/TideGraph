//! Fixed 24-byte framed `std::net::TcpStream` RPC protocol and single-process [`WorkerServer`].
//!
//! Frame layout (little-endian, 24 bytes):
//! - `[0..4]`: Magic `*b"TGD1"`
//! - `[4..8]`: `op_code: u32`
//! - `[8..16]`: `job_id: u64`
//! - `[16..24]`: `payload_len: u64`
//!
//! Followed immediately by `payload_len` payload bytes. Zero tokio/gRPC/Protobuf dependencies.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tg_backend::{
    DEFAULT_DOPH_SEED, Engine, KernelOp, SimilarityMode, TopKHeapWorkspace, encode_doph_signatures,
    global_registry,
};
use tg_core::{EntityTileShard, Error, Result};
use tg_runtime::ensure_builtin_backends;

use crate::partitioner::GraphPartitionShard;
use crate::transport::TransportStats;

const FRAME_MAGIC: [u8; 4] = *b"TGD1";

pub(crate) const OP_PING: u32 = 1;
pub(crate) const OP_INSTALL_SHARD: u32 = 2;
pub(crate) const OP_PULL_STEP: u32 = 3;
pub(crate) const OP_DEGREE_SHARD: u32 = 4;
pub(crate) const OP_WCC_RELAX: u32 = 5;
pub(crate) const OP_BFS_EXPAND: u32 = 6;
pub(crate) const OP_BUILD_SIM_TILE: u32 = 7;
pub(crate) const OP_RELEASE_JOB: u32 = 8;
pub(crate) const OP_SHUTDOWN: u32 = 99;

const RESP_OK: u32 = 200;
const RESP_ERR: u32 = 500;

#[derive(Debug, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum PullStepMode {
    PageRank,
    Eigenvector,
    Katz,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct PullStepResp {
    pub next_owned: Vec<f32>,
    pub local_l1_diff: f64,
    pub local_l2_sq: f64,
    pub local_dangling_sum: f64,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct BuildTileReq {
    pub top_k: usize,
    pub threshold_tau: f32,
    pub mode: SimilarityMode,
    pub idf_weights: Vec<f32>,
    pub anchor_shard: FeatureShardWire,
    pub all_shards: Vec<FeatureShardWire>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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

    pub fn into_tile(self) -> EntityTileShard {
        EntityTileShard {
            start_node_id: self.start_node_id,
            num_nodes: self.num_nodes,
            num_entities: self.num_entities,
            indptr: self.indptr,
            indices: self.indices,
            node_weight_sums: self.node_weight_sums,
            degrees: self.degrees,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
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

pub(crate) fn read_frame(stream: &mut TcpStream) -> Result<(u32, u64, Vec<u8>)> {
    let mut hdr = [0_u8; 24];
    stream.read_exact(&mut hdr)?;
    if hdr[0..4] != FRAME_MAGIC {
        return Err(Error::Runtime(
            "invalid TGD1 frame magic on TCP stream".into(),
        ));
    }
    let op_code = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let job_id = u64::from_le_bytes([
        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
    ]);
    let len = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]) as usize;
    let mut buf = vec![0_u8; len];
    if len > 0 {
        stream.read_exact(&mut buf)?;
    }
    Ok((op_code, job_id, buf))
}

/// Normalize `"10.0.0.1:7687"` or `"tcp://10.0.0.1:7687"` into a raw `"host:port"` endpoint string.
pub fn normalize_peer_addr(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("tcp://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed)
}

pub(crate) fn rpc_call(
    addr: &str,
    op_code: u32,
    job_id: u64,
    payload: &[u8],
    tx_counter: &AtomicU64,
    rx_counter: &AtomicU64,
    msg_counter: &AtomicU64,
) -> Result<Vec<u8>> {
    let clean = normalize_peer_addr(addr);
    let mut stream = TcpStream::connect(clean)
        .map_err(|e| Error::Runtime(format!("connect worker '{}' failed: {}", clean, e)))?;
    let _ = stream.set_nodelay(true);
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(120)))?;

    write_frame(&mut stream, op_code, job_id, payload)?;
    tx_counter.fetch_add((24 + payload.len()) as u64, Ordering::Relaxed);
    msg_counter.fetch_add(1, Ordering::Relaxed);

    let (status, _job, resp) = read_frame(&mut stream)?;
    rx_counter.fetch_add((24 + resp.len()) as u64, Ordering::Relaxed);

    if status == RESP_OK {
        Ok(resp)
    } else {
        let msg = String::from_utf8_lossy(&resp).into_owned();
        Err(Error::Runtime(format!("worker '{}' error: {}", clean, msg)))
    }
}

struct WorkerState {
    local_engine: Engine,
    jobs: RwLock<HashMap<u64, Arc<GraphPartitionShard>>>,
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
    /// and dispatching node-local computations onto `local_engine` (`Engine::Cpu`, `Engine::Gpu`, etc.).
    pub fn spawn(bind_addr: &str, local_engine: Engine) -> Result<Self> {
        ensure_builtin_backends();
        let listener = TcpListener::bind(normalize_peer_addr(bind_addr))?;
        let local_addr = listener.local_addr()?;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let state = Arc::new(WorkerState {
            local_engine,
            jobs: RwLock::new(HashMap::new()),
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
        let mut srv = Self::spawn(bind_addr, local_engine)?;
        println!(
            "tidegraphd listening on {} (local_engine={})",
            srv.local_addr,
            srv.state.local_engine.as_str()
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
    let (op_code, job_id, payload) = read_frame(stream)?;
    state
        .rx_bytes
        .fetch_add((24 + payload.len()) as u64, Ordering::Relaxed);
    state.messages_handled.fetch_add(1, Ordering::Relaxed);

    let result: Result<Vec<u8>> = match op_code {
        OP_PING => Ok(format!(
            r#"{{"status":"ok","engine":"{}"}}"#,
            state.local_engine.as_str()
        )
        .into_bytes()),
        OP_SHUTDOWN => {
            stop_flag.store(true, Ordering::Relaxed);
            Ok(b"bye".to_vec())
        }
        OP_INSTALL_SHARD => {
            let shard: GraphPartitionShard = serde_json::from_slice(&payload)?;
            let mut guard = state
                .jobs
                .write()
                .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
            guard.insert(job_id, Arc::new(shard));
            Ok(Vec::new())
        }
        OP_RELEASE_JOB => {
            if let Ok(mut guard) = state.jobs.write() {
                guard.remove(&job_id);
            }
            Ok(Vec::new())
        }
        OP_PULL_STEP => {
            let req: PullStepReq = serde_json::from_slice(&payload)?;
            let shard = get_shard(state, job_id)?;
            let resp = execute_pull_step(&shard, &req);
            Ok(serde_json::to_vec(&resp)?)
        }
        OP_DEGREE_SHARD => {
            let (weighted, global_n): (bool, usize) = serde_json::from_slice(&payload)?;
            let shard = get_shard(state, job_id)?;
            let scores = execute_degree_shard(&shard, weighted, global_n);
            Ok(serde_json::to_vec(&scores)?)
        }
        OP_WCC_RELAX => {
            let global_labels: Vec<u32> = serde_json::from_slice(&payload)?;
            let shard = get_shard(state, job_id)?;
            let updates = execute_wcc_relax(&shard, &global_labels);
            Ok(serde_json::to_vec(&updates)?)
        }
        OP_BFS_EXPAND => {
            let (cur_depth, frontier): (u32, Vec<u32>) = serde_json::from_slice(&payload)?;
            let shard = get_shard(state, job_id)?;
            let next_vertices = execute_bfs_expand(&shard, cur_depth, &frontier);
            Ok(serde_json::to_vec(&next_vertices)?)
        }
        OP_BUILD_SIM_TILE => {
            let req: BuildTileReq = serde_json::from_slice(&payload)?;
            let wire = execute_build_sim_tile(&state.local_engine, req)?;
            Ok(serde_json::to_vec(&wire)?)
        }
        other => Err(Error::InvalidArgument(format!(
            "unknown worker op_code {}",
            other
        ))),
    };

    match result {
        Ok(bytes) => {
            state
                .tx_bytes
                .fetch_add((24 + bytes.len()) as u64, Ordering::Relaxed);
            write_frame(stream, RESP_OK, job_id, &bytes)?;
        }
        Err(err) => {
            let err_bytes = err.to_string().into_bytes();
            state
                .tx_bytes
                .fetch_add((24 + err_bytes.len()) as u64, Ordering::Relaxed);
            write_frame(stream, RESP_ERR, job_id, &err_bytes)?;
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

pub(crate) fn execute_pull_step(shard: &GraphPartitionShard, req: &PullStepReq) -> PullStepResp {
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
                    if let Some(ref tp) = req.owned_teleport {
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

    PullStepResp {
        next_owned,
        local_l1_diff,
        local_l2_sq,
        local_dangling_sum,
    }
}

pub(crate) fn execute_degree_shard(
    shard: &GraphPartitionShard,
    weighted: bool,
    global_n: usize,
) -> Vec<f32> {
    let m = shard.num_local_nodes;
    if global_n <= 1 {
        return vec![0.0; m];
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
    out
}

pub(crate) fn execute_wcc_relax(
    shard: &GraphPartitionShard,
    global_labels: &[u32],
) -> Vec<(u32, u32)> {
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
    proposals
}

pub(crate) fn execute_bfs_expand(
    shard: &GraphPartitionShard,
    _cur_depth: u32,
    owned_frontier: &[u32],
) -> Vec<u32> {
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
    discovered
}

fn execute_build_sim_tile(local_engine: &Engine, req: BuildTileReq) -> Result<CsrTileWire> {
    let anchor = req.anchor_shard.into_tile();
    let mut workspace = TopKHeapWorkspace::new(anchor.start_node_id, anchor.num_nodes, req.top_k)?;
    let kernel_op = match req.mode {
        SimilarityMode::Exact => KernelOp::Jaccard,
        SimilarityMode::ApproxDoph => KernelOp::MinHash,
    };

    for incoming_wire in req.all_shards {
        let incoming = incoming_wire.into_tile();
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
