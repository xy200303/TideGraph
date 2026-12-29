//! Standard `Apache Arrow Flight` (`DoExchange` HTTP/2 bidirectional gRPC stream) distributed
//! worker transport, persistent `PeerConnectionPool`, shared [`WorkerState`] superstep engine,
//! and standalone [`WorkerServer`].
//!
//! - Both standalone [`WorkerServer`] and `tidegraphd` expose `FlightService::do_exchange`
//!   (`FlightDescriptor.cmd = "tg.worker.exchange"`) and `FlightService::do_action("ping")`
//!   on one standard Arrow Flight port.
//! - `PeerConnectionPool` keeps persistent open `DoExchange` bidirectional streams per worker
//!   so iterative supersteps (PageRank, Leiden, Propagate, Shuffle, Subgraph) exchange binary
//!   array frames over the same connection until a reconnect is necessary.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::ops::bipartite::flight::Jobs;
use crate::ops::propagate::ipc::Scope;
use rayon::prelude::*;
use tg_backend::Engine;
use tg_core::{Error, Result};

use crate::ops::{
    LocalPropagateJob, LocalSymShard, execute_build_custom_kernel_tile,
    execute_leiden_coarsen_shard, execute_leiden_intra_wcc_shard, execute_leiden_move_shard,
    execute_leiden_quality_shard, execute_shard_neighbors,
};
use crate::partitioner::{
    GraphPartitionShard, ShuffleStage1State, build_shard_stage1_from_shuffled_edges,
    finalize_shuffled_shard,
};
use crate::transport::TransportStats;
use crate::wire::{
    LeidenLevelShard, WireWriter, decode_build_kernel_tile_req, decode_degree_req,
    decode_f32_vec_payload, decode_leiden_intra_wcc_req, decode_leiden_labels,
    decode_leiden_level_shard, decode_leiden_move_req, decode_shard_neighbors_req,
    decode_shuffle_stage1_req, encode_csr_tile_wire, encode_f32_slice_payload,
    encode_leiden_coarsen_resp, encode_leiden_quality_resp, encode_shard_neighbors_resp,
    encode_shuffle_stage1_resp, encode_u32_pairs_payload, encode_u32_slice_and_u64,
};

/// `FlightDescriptor.cmd` identifying a distributed worker superstep `DoExchange` stream.
pub const WORKER_EXCHANGE_CMD: &[u8] = b"tg.worker.exchange";

/// Maximum gRPC / Arrow Flight message size for distributed worker shard exchanges (`512 MiB`).
pub const MAX_FLIGHT_WORKER_MSG_BYTES: usize = 512 * 1024 * 1024;

pub(crate) const OP_PING: u32 = 1;
// Flight schema followed by a typed RecordBatch. The retired opaque
// installation code (2) must never dispatch as a versioned partition.
#[cfg(feature = "flight")]
pub(crate) const OP_INSTALL_SHARD: u32 = 44;
pub(crate) const OP_DEGREE_SHARD: u32 = 4;
// Retire 5: its request carried a global column for every round.
pub(crate) const OP_NEIGHBORS: u32 = 54;
pub(crate) const OP_WCC_FOREST: u32 = 53;

pub(crate) const OP_RELEASE_JOB: u32 = 8;
pub(crate) const OP_MOUNT: u32 = 45;
// Operations 6, 17 and 18 used coordinator-owned traversal state.
pub(crate) const OP_PATHS: u32 = 57;
pub(crate) const OP_TRIANGLES: u32 = 55;
pub(crate) const OP_TRIANGLE_ROWS: u32 = 56;
// Operations 25-27 used unscoped arrays. Do not reinterpret old frames.
pub(crate) const OP_BIP_INSTALL: u32 = 59;
pub(crate) const OP_BIP_READ: u32 = 60;
pub(crate) const OP_BIP_ADVANCE: u32 = 61;
pub(crate) const OP_BUILD_KERNEL_TILE: u32 = 29;
// A compact job cannot consume the global-array operations 30 and 31.
pub(crate) const OP_PROPAGATE_LAYOUT: u32 = 50;
pub(crate) const OP_INSTALL_PROPAGATE_JOB: u32 = 51;
// Retire 52, which returned every owned row to the coordinator.
pub(crate) const OP_PROPAGATE_CONTROL: u32 = 58;
pub(crate) const OP_SHUFFLE_STAGE1: u32 = 33;
pub(crate) const OP_SHUFFLE_FINALIZE: u32 = 34;
pub(crate) const OP_SHARD_NEIGHBORS: u32 = 35;
pub(crate) const OP_INSTALL_LEIDEN_LEVEL: u32 = 36;
pub(crate) const OP_LEIDEN_INIT_STATS: u32 = 37;
pub(crate) const OP_LEIDEN_MOVE_SHARD: u32 = 38;
pub(crate) const OP_LEIDEN_INTRA_WCC: u32 = 39;
pub(crate) const OP_LEIDEN_COARSEN_SHARD: u32 = 40;
pub(crate) const OP_LEIDEN_QUALITY_SHARD: u32 = 41;
pub(crate) const OP_PULL_COLUMN: u32 = 42;
pub(crate) const OP_PULL_CONTROL: u32 = 43;
// Retired operations 7 and 28 duplicated full candidate sets per anchor.
pub(crate) const OP_TOP_K_START: u32 = 46;
pub(crate) const OP_TOP_K_INSTALL: u32 = 47;
pub(crate) const OP_TOP_K_RUN: u32 = 48;
pub(crate) const OP_TOP_K_WRITE: u32 = 49;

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
    if meta.len() != 12 {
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

pub(crate) mod mount;
pub use mount::{MountStats, WorkerStorage};
mod summary;
pub(crate) use summary::ShardMeta;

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

/// Parse a plaintext listener or peer authority. Never reconstruct an HTTP
/// endpoint from a TLS URI or include an untrusted URI in diagnostics.
pub fn normalize_peer_addr(raw: &str) -> Result<&str> {
    let address = match raw.trim().split_once("://") {
        Some(("http" | "grpc" | "flight" | "tcp", authority)) => authority,
        Some(_) => {
            return Err(Error::InvalidArgument(
                "unsupported worker transport, expected plaintext host:port".into(),
            ));
        }
        None => raw.trim(),
    };
    let invalid = || {
        Error::InvalidArgument(
            "expected a worker host:port without credentials, path or query".into(),
        )
    };
    let (host, port) = address.rsplit_once(':').ok_or_else(invalid)?;
    let valid_host = if host.starts_with('[') {
        host.strip_prefix('[')
            .and_then(|v| v.strip_suffix(']'))
            .is_some_and(|v| v.parse::<std::net::Ipv6Addr>().is_ok())
    } else {
        !host.is_empty()
            && host
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
    };
    if !valid_host || !port.bytes().all(|c| c.is_ascii_digit()) || port.parse::<u16>().is_err() {
        return Err(invalid());
    }
    Ok(address)
}

/// Shared worker partition & superstep execution engine embedded inside both [`WorkerServer`]
/// and `tidegraphd`'s unified single-port Arrow Flight server.
pub struct WorkerState {
    mounts: mount::MountCounters,
    storage: WorkerStorage,
    local_engine: Engine,
    auth_token: Option<String>,
    jobs: RwLock<HashMap<u64, Arc<GraphPartitionShard>>>,
    pull: crate::rank::Workers,
    top_k: crate::topk::Workers,
    shuffle_stage1: RwLock<HashMap<u64, ShuffleStage1State>>,
    sym_jobs: RwLock<HashMap<u64, Arc<LocalSymShard>>>,
    leiden_levels: RwLock<HashMap<u64, Arc<LeidenLevelShard>>>,
    bipartite_jobs: Jobs,
    propagate_jobs: RwLock<HashMap<u64, Arc<LocalPropagateJob>>>,
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    messages_handled: AtomicU64,
}

impl WorkerState {
    /// Construct a new worker superstep state dispatching node-local compute onto `local_engine`.
    pub fn new(local_engine: Engine, auth_token: Option<String>) -> Self {
        tg_runtime::global_registry();
        Self {
            local_engine,
            auth_token: auth_token.filter(|s| !s.is_empty()),
            storage: WorkerStorage::default(),
            mounts: mount::MountCounters::default(),
            jobs: RwLock::new(HashMap::new()),
            pull: crate::rank::Workers::default(),
            top_k: crate::topk::Workers::default(),
            shuffle_stage1: RwLock::new(HashMap::new()),
            sym_jobs: RwLock::new(HashMap::new()),
            leiden_levels: RwLock::new(HashMap::new()),
            bipartite_jobs: Jobs::default(),
            propagate_jobs: RwLock::new(HashMap::new()),
            tx_bytes: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
            messages_handled: AtomicU64::new(0),
        }
    }

    /// Set worker file capabilities before serving requests.
    pub fn with_storage(mut self, storage: WorkerStorage) -> Self {
        self.storage = storage;
        self
    }

    pub fn set_storage(&mut self, storage: WorkerStorage) {
        self.storage = storage;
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

    /// Cumulative I/O for candidate blocks, separate from mounts and Flight.
    pub fn top_k_io(&self) -> tg_core::workspace::BlockIo {
        self.top_k.stats()
    }

    /// Number of partition jobs still held by this worker.
    pub fn installed_partitions(&self) -> Result<usize> {
        self.jobs
            .read()
            .map_err(|_| Error::Internal("poisoned worker job table".into()))
            .and_then(|jobs| Ok(jobs.len() + self.top_k.count()?))
    }

    /// Snapshot cumulative bytes and messages handled by this worker engine.
    pub fn stats(&self) -> TransportStats {
        TransportStats {
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
            messages_sent: self.messages_handled.load(Ordering::Relaxed),
        }
    }

    /// Execute one worker operation. Borrowing the returned Bytes also
    /// retains the corresponding host and worker payload reservations.
    pub fn dispatch_frame(
        &self,
        op_code: u32,
        job_id: u64,
        payload: bytes::Bytes,
    ) -> Result<(u32, bytes::Bytes)> {
        self.dispatch_admitted(op_code, job_id, Payload::admit(payload)?)
    }

    fn dispatch_admitted(
        &self,
        op_code: u32,
        job_id: u64,
        body: Payload,
    ) -> Result<(u32, bytes::Bytes)> {
        if op_code == OP_MOUNT {
            return self.finish_mount(job_id, self.prepare_mount(job_id, body));
        }
        let payload = body.into_bytes();
        self.rx_bytes
            .fetch_add((12 + payload.len()) as u64, Ordering::Relaxed);
        self.messages_handled.fetch_add(1, Ordering::Relaxed);

        let result = match op_code {
            OP_TOP_K_START | OP_TOP_K_INSTALL | OP_TOP_K_RUN | OP_TOP_K_WRITE => {
                self.top_k
                    .handle(&self.local_engine, op_code, job_id, payload, &self.storage)
            }
            OP_PATHS => get_shard(self, job_id).and_then(|s| {
                crate::paths::serve(
                    job_id,
                    &s,
                    &self.local_engine,
                    &self.pull.peers,
                    self.auth_token.as_deref(),
                    &payload,
                )
            }),
            OP_TRIANGLES => get_shard(self, job_id).and_then(|s| {
                crate::triangles::serve(
                    job_id,
                    &s,
                    &self.local_engine,
                    &self.pull.peers,
                    self.auth_token.as_deref(),
                    &payload,
                )
            }),
            OP_TRIANGLE_ROWS => get_shard(self, job_id)
                .and_then(|s| crate::triangles::serve_rows(job_id, &s, payload)),
            OP_NEIGHBORS => get_shard(self, job_id).and_then(|shard| {
                crate::neighbors::serve(
                    job_id,
                    &shard,
                    &self.local_engine,
                    &self.pull.peers,
                    self.auth_token.as_deref(),
                    &payload,
                )
            }),
            OP_WCC_FOREST => get_shard(self, job_id)
                .and_then(|s| crate::wcc::serve(job_id, &s, &self.local_engine, &payload)),
            OP_BIP_INSTALL | OP_BIP_READ | OP_BIP_ADVANCE => {
                self.bipartite_jobs
                    .handle(&self.local_engine, op_code, job_id, payload)
            }
            OP_PROPAGATE_LAYOUT => self.propagation_layout(job_id, &payload),
            OP_INSTALL_PROPAGATE_JOB => get_propagate_job(self, job_id).and_then(|p| {
                p.install(
                    &self.local_engine,
                    &self.pull.peers,
                    self.auth_token.as_deref(),
                    payload,
                )
            }),
            OP_PROPAGATE_CONTROL => {
                get_propagate_job(self, job_id).and_then(|p| p.control(&payload))
            }
            OP_PULL_CONTROL => self.pull.control(job_id, &payload),
            OP_PULL_COLUMN => get_shard(self, job_id)
                .and_then(|shard| {
                    self.pull.install(
                        job_id,
                        shard,
                        &self.local_engine,
                        self.auth_token.as_deref(),
                        &payload,
                    )
                })
                .and_then(|data| Payload::admit(data.into()).map(Payload::into_bytes)),
            _ => self
                .execute_op(op_code, job_id, &payload)
                .and_then(|data| Payload::admit(data.into()).map(Payload::into_bytes)),
        };
        self.response(result)
    }

    fn propagation_layout(&self, job_id: u64, payload: &[u8]) -> Result<bytes::Bytes> {
        if payload.len() > 512 {
            return Err(Error::InvalidArgument("oversized layout request".into()));
        }
        let scope: Scope = serde_json::from_slice(payload)?;
        let shard = get_shard(self, job_id)?;
        scope.check(job_id, &shard)?;
        if let Some(active) = self
            .propagate_jobs
            .read()
            .map_err(|_| Error::Internal("propagation jobs lock".into()))?
            .get(&job_id)
            .cloned()
        {
            return active.receipt(&scope, &shard);
        }
        let job = Arc::new(LocalPropagateJob::prepare(
            scope.clone(),
            Arc::clone(&shard),
        )?);
        // Publish only if the graph survived preparation. Release takes these
        // locks in the same order and cannot leave an orphaned state.
        let active = {
            let graphs = self
                .jobs
                .read()
                .map_err(|_| Error::Internal("worker jobs lock".into()))?;
            if !graphs.get(&job_id).is_some_and(|g| Arc::ptr_eq(g, &shard)) {
                return Err(Error::InvalidArgument("released propagation graph".into()));
            }
            self.propagate_jobs
                .write()
                .map_err(|_| Error::Internal("propagation jobs lock".into()))?
                .entry(job_id)
                .or_insert(job)
                .clone()
        };
        active.receipt(&scope, &shard)
    }

    fn response(&self, result: Result<bytes::Bytes>) -> Result<(u32, bytes::Bytes)> {
        match result {
            Ok(bytes) => {
                self.tx_bytes
                    .fetch_add((12 + bytes.len()) as u64, Ordering::Relaxed);
                Ok((RESP_OK, bytes))
            }
            Err(err @ Error::BudgetExceeded { .. }) => Err(err),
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
                let bytes = Payload::admit(err_bytes.into())?.into_bytes();
                self.tx_bytes
                    .fetch_add((12 + bytes.len()) as u64, Ordering::Relaxed);
                Ok((code, bytes))
            }
        }
    }

    fn install_local_job(&self, job: u64, shard: GraphPartitionShard) -> Result<Vec<u8>> {
        shard.validate_shape()?;
        let response = serde_json::to_vec(&ShardMeta::from_shard(&shard, job))?;
        self.publish_local(job, shard)?;
        Ok(response)
    }

    fn publish_local(&self, job: u64, shard: GraphPartitionShard) -> Result<()> {
        let mut jobs = self
            .jobs
            .write()
            .map_err(|_| Error::Internal("poisoned worker job table".into()))?;
        match jobs.entry(job) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(Arc::new(shard));
            }
            std::collections::hash_map::Entry::Occupied(slot) => {
                let old = Arc::clone(slot.get());
                drop(jobs);
                if !old.same_partition(&shard) {
                    return Err(Error::InvalidArgument(
                        "job already owns another partition".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn execute_op(&self, op_code: u32, job_id: u64, payload: &[u8]) -> Result<Vec<u8>> {
        match op_code {
            OP_PING => Ok(self.local_engine.as_str().as_bytes().to_vec()),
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
                self.install_local_job(job_id, shard)
            }
            OP_SHARD_NEIGHBORS => {
                let (include_incoming, frontier) = decode_shard_neighbors_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let rows = execute_shard_neighbors(&shard, include_incoming, &frontier);
                Ok(encode_shard_neighbors_resp(&rows))
            }
            OP_RELEASE_JOB => {
                self.pull.release(job_id)?;
                self.top_k.release(job_id)?;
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
                self.bipartite_jobs.release(job_id)?;
                if let Ok(mut guard) = self.propagate_jobs.write() {
                    guard.remove(&job_id);
                }
                Ok(Vec::new())
            }
            OP_DEGREE_SHARD => {
                let (weighted, global_n) = decode_degree_req(payload)?;
                let shard = get_shard(self, job_id)?;
                let scores = execute_degree_shard(&self.local_engine, &shard, weighted, global_n)?;
                Ok(encode_f32_slice_payload(&scores))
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
                let (num_comm_u32, labels) = decode_leiden_labels(payload)?;
                let lsh = get_leiden_level(self, job_id)?;
                let (sl, sz, edges) =
                    execute_leiden_coarsen_shard(&lsh, num_comm_u32 as usize, &labels);
                Ok(encode_leiden_coarsen_resp(&sl, &sz, &edges))
            }
            OP_LEIDEN_QUALITY_SHARD => {
                let (num_comm_u32, labels) = decode_leiden_labels(payload)?;
                let sym = get_or_build_sym_shard(self, job_id)?;
                let base_lsh = LeidenLevelShard::from_local_sym(&sym);
                let (iw, ts, sz, tot) =
                    execute_leiden_quality_shard(&base_lsh, num_comm_u32 as usize, &labels);
                Ok(encode_leiden_quality_resp(&iw, &ts, &sz, tot))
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
    let built = Arc::new(LocalSymShard::from_partition_shard(&shard)?);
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

pub(crate) mod ipc;
pub(crate) mod lists;
mod payload;
#[cfg(test)]
mod propagation_tests;
pub(crate) use payload::Payload;

#[cfg(feature = "flight")]
#[allow(clippy::result_large_err)]
mod flight_transport;
#[cfg(feature = "flight")]
pub use flight_transport::worker_exchange;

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

        pub fn install_shard(
            &self,
            _peer: usize,
            _job: u64,
            _shard: GraphPartitionShard,
            _tx: &AtomicU64,
            _rx: &AtomicU64,
            _messages: &AtomicU64,
        ) -> Result<()> {
            Err(flight_disabled_err())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn call_prepared(
            &self,
            _peer_idx: usize,
            _op_code: u32,
            _job_id: u64,
            _payload: Payload,
            _tx_counter: &AtomicU64,
            _rx_counter: &AtomicU64,
            _msg_counter: &AtomicU64,
        ) -> Result<bytes::Bytes> {
            Err(flight_disabled_err())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn call(
            &self,
            _peer_idx: usize,
            _op_code: u32,
            _job_id: u64,
            _payload: bytes::Bytes,
            _tx_counter: &AtomicU64,
            _rx_counter: &AtomicU64,
            _msg_counter: &AtomicU64,
        ) -> Result<bytes::Bytes> {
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

        pub fn spawn_with_storage(
            _bind_addr: &str,
            _local_engine: Engine,
            _auth_token: Option<String>,
            _storage: WorkerStorage,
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

        pub fn top_k_io(&self) -> tg_core::workspace::BlockIo {
            tg_core::workspace::BlockIo::default()
        }

        pub fn mount_stats(&self) -> MountStats {
            MountStats::default()
        }

        pub fn installed_partitions(&self) -> Result<usize> {
            Err(flight_disabled_err())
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

pub(crate) fn execute_degree_shard(
    local_engine: &Engine,
    shard: &GraphPartitionShard,
    weighted: bool,
    global_n: usize,
) -> Result<Vec<f32>> {
    if let Some((gpu, dev)) = shard.bind_device(local_engine)? {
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
