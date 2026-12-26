//! Standard `Apache Arrow Flight` (gRPC / HTTP2) data-plane service for `tidegraphd` (`--features flight`).
//!
//! Co-hosted on the same `tonic` port as strongly-typed `TideGraphService` gRPC and `/readyz`:
//! - Zero-copy Arrow `RecordBatch` edge upload & incremental delta append (`DoPut`) directly into [`SpaceManager`],
//! - Zero-copy Arrow `RecordBatch` analytics & `RoaringBitmap`-masked operator streaming (`DoGet` / `GetFlightInfo`),
//! - Inter-worker `DoExchange` superstep streaming & `DoAction("ping")` health checks across `tg-distributed` peer nodes.

#![allow(clippy::result_large_err)]

use std::collections::HashMap;
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::{
    ArrayRef, Float32Array, Float64Array, Int64Array, RecordBatch, StringArray, UInt16Array,
    UInt32Array,
};
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightEndpoint, FlightInfo,
    HandshakeRequest, HandshakeResponse, PollInfo, PutResult, Result as FlightActionResult,
    SchemaResult, Ticket,
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use futures_core::Stream;
use futures_util::{StreamExt, TryStreamExt};
use http_body::{Body as HttpBody, Frame as HttpFrame};
use serde::Deserialize;
use tokio::net::TcpListener;
use tokio::sync::{mpsc as tokio_mpsc, oneshot};
use tonic::body::BoxBody;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};
use tower::{Layer, Service};

use tg_core::{ArrowEdgeOpts, DeltaEdgeRecord, Error, LocalMetaStore, Result, SpaceManager};
use tg_distributed::{
    MAX_FLIGHT_WORKER_MSG_BYTES, RESP_ERR, WorkerState, decode_exchange_meta, encode_exchange_meta,
};
use tg_runtime::{
    Engine, ErgmFitOpts, ErgmGofOpts, ErgmTerm, Graph, PropagateSpec, ensure_builtin_backends,
    has_object_store_backend, has_postgres_backend, has_redb_backend, import_arrow,
};

use crate::auth::{ApiPermissions, AuthManager};
use crate::grpc_service::{TideGraphGrpcService, TideGraphServiceServer};

type BoxFlightStream<T> = Pin<Box<dyn Stream<Item = std::result::Result<T, Status>> + Send>>;

/// Hard ceiling on total uncompressed Arrow batch bytes buffered in a single `DoPut` stream (`512 MiB`).
const MAX_DOPUT_BUFFERED_BYTES: usize = 512 * 1024 * 1024;
/// Hard ceiling on iterative solver steps per online `DoGet` query (`10_000`).
const MAX_ONLINE_QUERY_ITERS: u32 = 10_000;
/// Bounded backpressure queue depth for distributed worker `DoExchange` frames.
const WORKER_EXCHANGE_CHANNEL_CAP: usize = 32;

fn default_true() -> bool {
    true
}
fn default_alpha() -> f32 {
    0.85
}
fn default_max_iters() -> u32 {
    50
}
fn default_tol() -> f32 {
    1e-6
}
fn default_hops() -> usize {
    1
}
fn default_resolution() -> f32 {
    1.0
}

fn null_as_empty_vec<'de, D, T>(deserializer: D) -> std::result::Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}

fn tg_err_to_status(err: Error) -> Status {
    match err {
        Error::InvalidArgument(msg) => Status::invalid_argument(msg),
        Error::BackendNotAvailable { backend, reason } => {
            Status::failed_precondition(format!("backend '{}' unavailable: {}", backend, reason))
        }
        Error::BackendUnsupported {
            backend,
            algorithm,
            reason,
        } => Status::unimplemented(format!(
            "backend '{}' does not support '{}': {}",
            backend, algorithm, reason
        )),
        other => Status::internal(other.to_string()),
    }
}

fn decode_hex_bytes(hex_str: &str) -> std::result::Result<Vec<u8>, Status> {
    let trimmed = hex_str.trim();
    if trimmed.len() % 2 != 0 {
        return Err(Status::invalid_argument(
            "roaring_mask_hex must have an even number of hex digits",
        ));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    for pair in bytes.chunks_exact(2) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| Status::invalid_argument("invalid hex character in roaring_mask_hex"))?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| Status::invalid_argument("invalid hex character in roaring_mask_hex"))?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

#[derive(Debug, Deserialize)]
struct PutEdgesSpec {
    name: String,
    #[serde(default = "default_true")]
    directed: bool,
    #[serde(default)]
    append: bool,
    #[serde(default)]
    seq_id: Option<i64>,
    #[serde(default)]
    src_col: Option<String>,
    #[serde(default)]
    dst_col: Option<String>,
    #[serde(default)]
    weight_col: Option<String>,
    #[serde(default)]
    timestamp_col: Option<String>,
    #[serde(default)]
    edge_type_col: Option<String>,
    #[serde(default)]
    edge_seq_id_col: Option<String>,
    #[serde(default)]
    num_nodes_hint: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct QueryTicket {
    graph: String,
    op: String,
    #[serde(default)]
    min_required_seq: i64,
    #[serde(default)]
    engine: Option<String>,
    #[serde(default = "default_alpha")]
    alpha: f32,
    #[serde(default = "default_max_iters")]
    max_iters: u32,
    #[serde(default = "default_tol")]
    tol_l1: f32,
    #[serde(default)]
    tol: Option<f32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    seeds: Vec<u32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    seed_keys: Vec<String>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    nodes: Vec<u32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    node_keys: Vec<String>,
    #[serde(default)]
    source: Option<u32>,
    #[serde(default)]
    source_key: Option<String>,
    #[serde(default)]
    target: Option<u32>,
    #[serde(default)]
    target_key: Option<String>,
    #[serde(default)]
    sink: Option<u32>,
    #[serde(default)]
    sink_key: Option<String>,
    #[serde(default)]
    k: Option<usize>,
    #[serde(default)]
    metric: Option<String>,
    #[serde(default)]
    max_cardinality: bool,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    terminals: Vec<u32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    terminal_keys: Vec<String>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pairs: Vec<[u32; 2]>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pair_keys: Vec<[String; 2]>,
    #[serde(default)]
    delta: f32,
    #[serde(default)]
    k_samples: usize,
    #[serde(default = "default_true")]
    normalized: bool,
    #[serde(default)]
    spec: Option<serde_json::Value>,
    #[serde(default)]
    include_external_id: bool,
    #[serde(default = "default_hops")]
    hops: usize,
    #[serde(default = "default_resolution")]
    resolution: f32,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    only_nonzero: bool,
    #[serde(default)]
    roaring_mask_hex: Option<String>,
    #[serde(default)]
    roaring_mask: Option<Vec<u8>>,
}

impl QueryTicket {
    fn effective_source(&self) -> u32 {
        self.source
            .or_else(|| self.seeds.first().copied())
            .unwrap_or(0)
    }

    fn effective_max_iters(&self) -> u32 {
        self.max_iters.clamp(1, MAX_ONLINE_QUERY_ITERS)
    }

    fn effective_tol(&self) -> f32 {
        self.tol.filter(|&v| v > 0.0).unwrap_or(self.tol_l1)
    }

    fn resolve_roaring_mask(&self) -> std::result::Result<Option<Vec<u8>>, Status> {
        if let Some(ref raw) = self.roaring_mask
            && !raw.is_empty()
        {
            return Ok(Some(raw.clone()));
        }
        if let Some(ref hex_s) = self.roaring_mask_hex
            && !hex_s.trim().is_empty()
        {
            return Ok(Some(decode_hex_bytes(hex_s)?));
        }
        Ok(None)
    }
}

/// Shared state for co-hosted [`TideGraphFlightService`], [`TideGraphGrpcService`],
/// [`AuthManager`], and distributed peer [`WorkerState`].
#[derive(Clone)]
pub struct TideGraphFlightService {
    space_mgr: Arc<SpaceManager>,
    worker_state: Arc<WorkerState>,
    meta_store: Option<LocalMetaStore>,
    default_engine: Engine,
    auth: Arc<AuthManager>,
}

impl TideGraphFlightService {
    /// Create a unified service instance with default cache directory, optional `LocalMetaStore`, and bearer token.
    pub fn new(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth_token: Option<String>,
    ) -> Self {
        let default_cache = std::env::temp_dir().join("tidegraphd_spaces");
        Self::with_space_config(
            default_engine,
            meta_store,
            auth_token,
            default_cache,
            128,
            1_800_000,
        )
    }

    /// Create a unified service instance with explicit [`SpaceManager`] hibernation configuration.
    pub fn with_space_config(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth_token: Option<String>,
        cache_dir: PathBuf,
        max_resident_spaces: usize,
        idle_ttl_ms: i64,
    ) -> Self {
        let clean_token = auth_token.filter(|s| !s.is_empty());
        let auth = AuthManager::from_optional_token(clean_token.clone(), meta_store.clone());
        Self::with_production_config(
            default_engine,
            meta_store,
            auth,
            clean_token,
            cache_dir,
            max_resident_spaces,
            None,
            idle_ttl_ms,
        )
    }

    /// Create a production service instance with full multi-tier [`AuthManager`], independent
    /// cluster `worker_join_token`, and optional byte-level resident memory budget (`max_resident_bytes`).
    #[allow(clippy::too_many_arguments)]
    pub fn with_production_config(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth: Arc<AuthManager>,
        worker_join_token: Option<String>,
        cache_dir: PathBuf,
        max_resident_spaces: usize,
        max_resident_bytes: Option<usize>,
        idle_ttl_ms: i64,
    ) -> Self {
        ensure_builtin_backends();
        let space_mgr = Arc::new(SpaceManager::with_memory_budget(
            cache_dir,
            meta_store.clone(),
            max_resident_spaces,
            max_resident_bytes,
            idle_ttl_ms,
        ));
        let worker_state = Arc::new(WorkerState::new(
            default_engine.clone(),
            worker_join_token.filter(|s| !s.is_empty()),
        ));
        Self {
            space_mgr,
            worker_state,
            meta_store,
            default_engine,
            auth,
        }
    }

    /// Borrow the multi-tenant [`SpaceManager`].
    pub fn space_manager(&self) -> &Arc<SpaceManager> {
        &self.space_mgr
    }

    /// Borrow the multi-tier [`AuthManager`].
    pub fn auth_manager(&self) -> &Arc<AuthManager> {
        &self.auth
    }

    /// Borrow the distributed peer [`WorkerState`].
    pub fn worker_state(&self) -> &Arc<WorkerState> {
        &self.worker_state
    }

    /// Construct the companion strongly-typed [`TideGraphGrpcService`] sharing this service's
    /// [`SpaceManager`] and [`AuthManager`].
    pub fn grpc_service(&self) -> TideGraphGrpcService {
        TideGraphGrpcService::with_auth(
            Arc::clone(&self.space_mgr),
            self.default_engine.clone(),
            Arc::clone(&self.auth),
        )
    }

    /// Pre-register an in-memory or disk-scanned [`Graph`] directly in [`SpaceManager`].
    pub fn insert_graph(&self, name: impl Into<String>, graph: Graph) -> Result<()> {
        let key = name.into();
        if let Some(catalog) = graph.as_disk_catalog_arc() {
            let _ = self.space_mgr.mount_disk_catalog(&key, catalog, 0)?;
        } else {
            let csr = graph.as_csr()?;
            let _ = self
                .space_mgr
                .mount_space(&key, csr.clone(), 0, None, None)?;
        }
        Ok(())
    }

    fn resolve_ticket_engine(&self, raw: Option<&str>) -> std::result::Result<Engine, Status> {
        match raw {
            Some(s) if !s.trim().is_empty() => Engine::parse_str(s).map_err(tg_err_to_status),
            _ => Ok(self.default_engine.clone()),
        }
    }

    fn resolve_single_key(
        &self,
        space_id: &str,
        key: &str,
        snap_opt: Option<&tg_core::GraphSnapshot>,
        cat_names_opt: Option<&HashMap<&str, u32>>,
    ) -> Option<u32> {
        if let Some(ref store) = self.meta_store
            && let Ok(Some(uid)) = store.lookup_space_id(space_id, key)
        {
            return Some(uid);
        }
        if let Some(snap) = snap_opt
            && let Some(uid) = snap.lookup_node_id(key)
        {
            return Some(uid);
        }
        if let Some(cmap) = cat_names_opt
            && let Some(&uid) = cmap.get(key)
        {
            return Some(uid);
        }
        key.parse::<u32>().ok()
    }

    fn resolve_ticket_string_keys(
        &self,
        ticket: &mut QueryTicket,
        snap_opt: Option<&tg_core::GraphSnapshot>,
        cat_opt: Option<&tg_core::DiskGraphCatalog>,
    ) -> std::result::Result<(), Status> {
        if ticket.source_key.is_none() && ticket.seed_keys.is_empty() && ticket.node_keys.is_empty()
        {
            return Ok(());
        }
        let cat_loaded = match cat_opt {
            Some(c) => c.load_node_names().map_err(tg_err_to_status)?,
            None => None,
        };
        let cat_map: Option<HashMap<&str, u32>> = cat_loaded.as_ref().map(|ns| {
            ns.iter()
                .enumerate()
                .map(|(idx, s)| (s.as_str(), idx as u32))
                .collect()
        });

        if let Some(ref sk) = ticket.source_key
            && !sk.trim().is_empty()
        {
            let uid = self
                .resolve_single_key(&ticket.graph, sk.trim(), snap_opt, cat_map.as_ref())
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "source_key '{}' not found in space '{}'",
                        sk.trim(),
                        ticket.graph
                    ))
                })?;
            ticket.source = Some(uid);
        }

        if let Some(ref tk) = ticket.target_key
            && !tk.trim().is_empty()
        {
            let uid = self
                .resolve_single_key(&ticket.graph, tk.trim(), snap_opt, cat_map.as_ref())
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "target_key '{}' not found in space '{}'",
                        tk.trim(),
                        ticket.graph
                    ))
                })?;
            ticket.target = Some(uid);
        }

        if let Some(ref sk) = ticket.sink_key
            && !sk.trim().is_empty()
        {
            let uid = self
                .resolve_single_key(&ticket.graph, sk.trim(), snap_opt, cat_map.as_ref())
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "sink_key '{}' not found in space '{}'",
                        sk.trim(),
                        ticket.graph
                    ))
                })?;
            ticket.sink = Some(uid);
        }

        for key in &ticket.terminal_keys {
            let k = key.trim();
            if k.is_empty() {
                continue;
            }
            let uid = self
                .resolve_single_key(&ticket.graph, k, snap_opt, cat_map.as_ref())
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "terminal_key '{}' not found in space '{}'",
                        k, ticket.graph
                    ))
                })?;
            if !ticket.terminals.contains(&uid) {
                ticket.terminals.push(uid);
            }
        }

        for [ku, kv] in &ticket.pair_keys {
            let uid = self
                .resolve_single_key(&ticket.graph, ku.trim(), snap_opt, cat_map.as_ref())
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "pair_key '{}' not found in space '{}'",
                        ku.trim(),
                        ticket.graph
                    ))
                })?;
            let vid = self
                .resolve_single_key(&ticket.graph, kv.trim(), snap_opt, cat_map.as_ref())
                .ok_or_else(|| {
                    Status::not_found(format!(
                        "pair_key '{}' not found in space '{}'",
                        kv.trim(),
                        ticket.graph
                    ))
                })?;
            ticket.pairs.push([uid, vid]);
        }

        for key in &ticket.seed_keys {
            let k = key.trim();
            if k.is_empty() {
                continue;
            }
            if let Some(uid) = self.resolve_single_key(&ticket.graph, k, snap_opt, cat_map.as_ref())
                && !ticket.seeds.contains(&uid)
            {
                ticket.seeds.push(uid);
            }
        }

        for key in &ticket.node_keys {
            let k = key.trim();
            if k.is_empty() {
                continue;
            }
            if let Some(uid) = self.resolve_single_key(&ticket.graph, k, snap_opt, cat_map.as_ref())
                && !ticket.nodes.contains(&uid)
            {
                ticket.nodes.push(uid);
            }
        }
        Ok(())
    }

    fn execute_query_batch(
        &self,
        mut ticket: QueryTicket,
    ) -> std::result::Result<RecordBatch, Status> {
        let engine = self.resolve_ticket_engine(ticket.engine.as_deref())?;
        let mask_opt = ticket.resolve_roaring_mask()?;
        ticket.max_iters = ticket.effective_max_iters();

        if self.space_mgr.space_info(&ticket.graph).is_err() {
            return Err(Status::not_found(format!(
                "space '{}' is not mounted",
                ticket.graph
            )));
        }

        if let Some((catalog, applied_seq)) = self
            .space_mgr
            .get_disk_catalog(&ticket.graph)
            .map_err(tg_err_to_status)?
        {
            if ticket.min_required_seq > 0 && applied_seq < ticket.min_required_seq {
                return Err(Status::failed_precondition(format!(
                    "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                    ticket.graph, applied_seq, ticket.min_required_seq
                )));
            }
            self.resolve_ticket_string_keys(&mut ticket, None, Some(&catalog))?;
            let temp_g = Graph::from_catalog_arc(catalog);
            let batch = Self::run_query_on_graph(&temp_g, &ticket, engine, mask_opt.as_deref())?;
            return self.maybe_attach_external_ids(
                batch,
                &ticket.graph,
                ticket.include_external_id,
            );
        }

        let snap = self
            .space_mgr
            .load_snapshot_at_least(&ticket.graph, ticket.min_required_seq)
            .map_err(crate::grpc_service::tg_err_to_grpc_status)?;
        self.resolve_ticket_string_keys(&mut ticket, Some(&snap), None)?;
        let csr_arc = snap
            .materialize_csr_arc()
            .map_err(crate::grpc_service::tg_err_to_grpc_status)?;
        let temp_g = Graph::from_csr_arc(csr_arc);
        let batch = Self::run_query_on_graph(&temp_g, &ticket, engine, mask_opt.as_deref())?;
        self.maybe_attach_external_ids(batch, &ticket.graph, ticket.include_external_id)
    }

    fn maybe_attach_external_ids(
        &self,
        batch: RecordBatch,
        space_id: &str,
        include_external_id: bool,
    ) -> std::result::Result<RecordBatch, Status> {
        if !include_external_id {
            return Ok(batch);
        }
        let Ok(node_col_idx) = batch.schema().index_of("node_id") else {
            return Ok(batch);
        };
        let Some(id_arr) = batch
            .column(node_col_idx)
            .as_any()
            .downcast_ref::<UInt32Array>()
        else {
            return Ok(batch);
        };
        let ids = id_arr.values();
        let keys: Vec<String> = self
            .space_mgr
            .resolve_space_nodes(space_id, ids)
            .unwrap_or_else(|_| ids.iter().map(u32::to_string).collect());

        let old_schema = batch.schema();
        let mut fields: Vec<Field> = old_schema.fields().iter().map(|f| (**f).clone()).collect();
        fields.push(Field::new("external_id", DataType::Utf8, false));
        let new_schema = Arc::new(Schema::new(fields).with_metadata(old_schema.metadata().clone()));
        let mut cols = batch.columns().to_vec();
        cols.push(Arc::new(StringArray::from(keys)));
        RecordBatch::try_new(new_schema, cols)
            .map_err(|e| Status::internal(format!("failed to attach external_id column: {}", e)))
    }

    fn run_query_on_graph(
        g: &Graph,
        ticket: &QueryTicket,
        engine: Engine,
        mask_opt: Option<&[u8]>,
    ) -> std::result::Result<RecordBatch, Status> {
        match ticket.op.as_str() {
            "pagerank" | "ppr" => {
                let res = if let Some(mask) = mask_opt {
                    if !matches!(engine, Engine::Auto | Engine::Cpu | Engine::CpuRoaring) {
                        // Validate explicit GPU/plugin availability fail-fast (Red Line 1):
                        let dummy = Graph::from_csr(
                            tg_core::CsrGraph::new_with_direction(
                                0,
                                vec![0],
                                Vec::new(),
                                Vec::new(),
                                g.is_directed(),
                            )
                            .map_err(tg_err_to_status)?,
                        );
                        let _ = dummy
                            .pagerank_on(ticket.alpha, 1, ticket.tol_l1, engine)
                            .map_err(tg_err_to_status)?;
                    }
                    if ticket.op == "pagerank" {
                        g.pagerank_roaring(ticket.alpha, ticket.max_iters, ticket.tol_l1, mask)
                            .map_err(tg_err_to_status)?
                    } else {
                        g.ppr_roaring(
                            &ticket.seeds,
                            ticket.alpha,
                            ticket.max_iters,
                            ticket.tol_l1,
                            mask,
                        )
                        .map_err(tg_err_to_status)?
                    }
                } else if ticket.op == "pagerank" {
                    g.pagerank_on(ticket.alpha, ticket.max_iters, ticket.tol_l1, engine)
                        .map_err(tg_err_to_status)?
                } else {
                    g.ppr_on(
                        &ticket.seeds,
                        ticket.alpha,
                        ticket.max_iters,
                        ticket.tol_l1,
                        engine,
                    )
                    .map_err(tg_err_to_status)?
                };

                let mut meta = HashMap::new();
                meta.insert("iterations".to_string(), res.iterations.to_string());
                meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
                build_score_batch(&res.scores, ticket.only_nonzero, ticket.top_k, meta)
            }
            "bfs" => {
                let src = ticket.effective_source();
                let hops = if let Some(mask) = mask_opt {
                    if !matches!(engine, Engine::Auto | Engine::Cpu | Engine::CpuRoaring) {
                        let dummy = Graph::from_csr(
                            tg_core::CsrGraph::new_with_direction(
                                1,
                                vec![0, 0],
                                Vec::new(),
                                Vec::new(),
                                g.is_directed(),
                            )
                            .map_err(tg_err_to_status)?,
                        );
                        let _ = dummy.bfs_on(0, engine).map_err(tg_err_to_status)?;
                    }
                    g.bfs_roaring(src, mask).map_err(tg_err_to_status)?
                } else {
                    g.bfs_on(src, engine).map_err(tg_err_to_status)?
                };
                build_u32_column_batch("hops", &hops, HashMap::new())
            }
            "sssp" => {
                let src = ticket.effective_source();
                let delta = ticket.delta.max(0.0);
                let n = g.num_nodes();
                if (src as usize) >= n {
                    return Err(Status::invalid_argument(format!(
                        "sssp source {} out of bounds for num_nodes {}",
                        src, n
                    )));
                }
                let dists = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    if let Ok(sub_src) = allowed.binary_search(&src) {
                        let sub_dists = sub
                            .sssp_on(sub_src as u32, delta, engine)
                            .map_err(tg_err_to_status)?;
                        let mut full = vec![f32::INFINITY; n];
                        for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                            full[orig_u as usize] = sub_dists[sub_idx];
                        }
                        full
                    } else {
                        // Validate explicit engine even when `source` itself was masked out:
                        if sub.num_nodes() > 0 {
                            let _ = sub.sssp_on(0, delta, engine).map_err(tg_err_to_status)?;
                        } else {
                            let dummy = Graph::from_csr(
                                tg_core::CsrGraph::new_with_direction(
                                    1,
                                    vec![0, 0],
                                    Vec::new(),
                                    Vec::new(),
                                    g.is_directed(),
                                )
                                .map_err(tg_err_to_status)?,
                            );
                            let _ = dummy.sssp_on(0, delta, engine).map_err(tg_err_to_status)?;
                        }
                        vec![f32::INFINITY; n]
                    }
                } else {
                    g.sssp_on(src, delta, engine).map_err(tg_err_to_status)?
                };
                build_f32_dense_column_batch("distance", &dists, HashMap::new())
            }
            "leiden" => {
                let comm = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_res = sub
                        .leiden_on(
                            ticket.resolution,
                            tg_runtime::QualityObjective::Modularity,
                            engine,
                        )
                        .map_err(tg_err_to_status)?;
                    let mut full_labels = vec![u32::MAX; g.num_nodes()];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full_labels[orig_u as usize] = sub_res.labels[sub_idx];
                    }
                    tg_runtime::CommunityResult {
                        labels: full_labels,
                        num_communities: sub_res.num_communities,
                        modularity: sub_res.modularity,
                    }
                } else {
                    g.leiden_on(
                        ticket.resolution,
                        tg_runtime::QualityObjective::Modularity,
                        engine,
                    )
                    .map_err(tg_err_to_status)?
                };
                let mut meta = HashMap::new();
                meta.insert(
                    "num_communities".to_string(),
                    comm.num_communities.to_string(),
                );
                meta.insert("modularity".to_string(), comm.modularity.to_string());
                build_u32_column_batch("community", &comm.labels, meta)
            }
            "louvain" => {
                let comm = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_res = sub
                        .louvain_on(ticket.resolution, engine)
                        .map_err(tg_err_to_status)?;
                    let mut full_labels = vec![u32::MAX; g.num_nodes()];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full_labels[orig_u as usize] = sub_res.labels[sub_idx];
                    }
                    tg_runtime::CommunityResult {
                        labels: full_labels,
                        num_communities: sub_res.num_communities,
                        modularity: sub_res.modularity,
                    }
                } else {
                    g.louvain_on(ticket.resolution, engine)
                        .map_err(tg_err_to_status)?
                };
                let mut meta = HashMap::new();
                meta.insert(
                    "num_communities".to_string(),
                    comm.num_communities.to_string(),
                );
                meta.insert("modularity".to_string(), comm.modularity.to_string());
                build_u32_column_batch("community", &comm.labels, meta)
            }
            "wcc" => {
                let (labels, num_comp) = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_labels = sub.wcc_on(engine).map_err(tg_err_to_status)?;
                    let nc = count_distinct_labels(&sub_labels);
                    let mut full = vec![u32::MAX; g.num_nodes()];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full[orig_u as usize] = sub_labels[sub_idx];
                    }
                    (full, nc)
                } else {
                    let lbs = g.wcc_on(engine).map_err(tg_err_to_status)?;
                    let nc = count_distinct_labels(&lbs);
                    (lbs, nc)
                };
                let mut meta = HashMap::new();
                meta.insert("num_components".to_string(), num_comp.to_string());
                build_u32_column_batch("component", &labels, meta)
            }
            "scc" => {
                let (labels, num_comp) = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_labels = sub.scc_on(engine).map_err(tg_err_to_status)?;
                    let nc = count_distinct_labels(&sub_labels);
                    let mut full = vec![u32::MAX; g.num_nodes()];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full[orig_u as usize] = sub_labels[sub_idx];
                    }
                    (full, nc)
                } else {
                    let lbs = g.scc_on(engine).map_err(tg_err_to_status)?;
                    let nc = count_distinct_labels(&lbs);
                    (lbs, nc)
                };
                let mut meta = HashMap::new();
                meta.insert("num_components".to_string(), num_comp.to_string());
                build_u32_column_batch("component", &labels, meta)
            }
            "kcore" | "k_core" => {
                let (cores, max_core) = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_cores = sub.k_core_on(engine).map_err(tg_err_to_status)?;
                    let mc = sub_cores.iter().copied().max().unwrap_or(0);
                    let mut full = vec![u32::MAX; g.num_nodes()];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full[orig_u as usize] = sub_cores[sub_idx];
                    }
                    (full, mc)
                } else {
                    let cs = g.k_core_on(engine).map_err(tg_err_to_status)?;
                    let mc = cs.iter().copied().max().unwrap_or(0);
                    (cs, mc)
                };
                let mut meta = HashMap::new();
                meta.insert("max_core".to_string(), max_core.to_string());
                build_u32_column_batch("coreness", &cores, meta)
            }
            "betweenness" | "betweenness_centrality" => {
                let k_opt = (ticket.k_samples > 0).then_some(ticket.k_samples);
                if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_scores = sub
                        .betweenness_centrality_on(k_opt, ticket.normalized, engine)
                        .map_err(tg_err_to_status)?;
                    build_indexed_score_batch(
                        &allowed,
                        &sub_scores,
                        ticket.only_nonzero,
                        ticket.top_k,
                        HashMap::new(),
                    )
                } else {
                    let scores = g
                        .betweenness_centrality_on(k_opt, ticket.normalized, engine)
                        .map_err(tg_err_to_status)?;
                    build_score_batch(&scores, ticket.only_nonzero, ticket.top_k, HashMap::new())
                }
            }
            "hits" => {
                let tol = ticket.effective_tol();
                if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let res = sub
                        .hits_on(ticket.max_iters, tol, engine)
                        .map_err(tg_err_to_status)?;
                    let mut meta = HashMap::new();
                    meta.insert("iterations".to_string(), res.iterations.to_string());
                    meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
                    build_hits_batch(
                        Some(&allowed),
                        &res.hubs,
                        &res.authorities,
                        ticket.only_nonzero,
                        ticket.top_k,
                        meta,
                    )
                } else {
                    let res = g
                        .hits_on(ticket.max_iters, tol, engine)
                        .map_err(tg_err_to_status)?;
                    let mut meta = HashMap::new();
                    meta.insert("iterations".to_string(), res.iterations.to_string());
                    meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
                    build_hits_batch(
                        None,
                        &res.hubs,
                        &res.authorities,
                        ticket.only_nonzero,
                        ticket.top_k,
                        meta,
                    )
                }
            }
            "propagate" => {
                let raw_spec = ticket.spec.as_ref().ok_or_else(|| {
                    Status::invalid_argument("op 'propagate' requires non-empty 'spec'")
                })?;
                let spec = parse_propagate_ticket_spec(g, ticket, raw_spec)?;
                if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_spec = slice_propagate_spec_for_mask(&spec, g.num_nodes(), &allowed)?;
                    let res = sub
                        .propagate_on(&sub_spec, engine)
                        .map_err(tg_err_to_status)?;
                    let mut meta = HashMap::new();
                    meta.insert("iterations".to_string(), res.iterations.to_string());
                    meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
                    meta.insert("channels".to_string(), res.channels.to_string());
                    build_propagate_batch(
                        Some(&allowed),
                        sub.num_nodes(),
                        res.channels,
                        &res.states,
                        ticket.only_nonzero,
                        ticket.top_k,
                        meta,
                    )
                } else {
                    let res = g.propagate_on(&spec, engine).map_err(tg_err_to_status)?;
                    let mut meta = HashMap::new();
                    meta.insert("iterations".to_string(), res.iterations.to_string());
                    meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
                    meta.insert("channels".to_string(), res.channels.to_string());
                    build_propagate_batch(
                        None,
                        g.num_nodes(),
                        res.channels,
                        &res.states,
                        ticket.only_nonzero,
                        ticket.top_k,
                        meta,
                    )
                }
            }
            "degrees" => {
                let degs = g.degrees().map_err(tg_err_to_status)?;
                build_u32_column_batch("degree", &degs, HashMap::new())
            }
            "bellman_ford" => {
                let src = ticket.effective_source();
                let n = g.num_nodes();
                let (has_neg_cycle, dists, preds) = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    if let Ok(sub_src) = allowed.binary_search(&src) {
                        let sub_res = sub
                            .bellman_ford_on(sub_src as u32, engine)
                            .map_err(tg_err_to_status)?;
                        let mut full_d = vec![f32::INFINITY; n];
                        let mut full_p = vec![u32::MAX; n];
                        for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                            full_d[orig_u as usize] = sub_res.distances[sub_idx];
                            let p = sub_res.predecessors[sub_idx];
                            if p != u32::MAX {
                                full_p[orig_u as usize] = allowed[p as usize];
                            }
                        }
                        (sub_res.has_negative_cycle, full_d, full_p)
                    } else {
                        (false, vec![f32::INFINITY; n], vec![u32::MAX; n])
                    }
                } else {
                    let res = g.bellman_ford_on(src, engine).map_err(tg_err_to_status)?;
                    (res.has_negative_cycle, res.distances, res.predecessors)
                };
                let mut meta = HashMap::new();
                meta.insert("has_negative_cycle".to_string(), has_neg_cycle.to_string());
                let ids: Vec<u32> = (0..(n as u32)).collect();
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("node_id", DataType::UInt32, false),
                        Field::new("distance", DataType::Float32, false),
                        Field::new("predecessor", DataType::UInt32, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(ids)),
                        Arc::new(Float32Array::from(dists)),
                        Arc::new(UInt32Array::from(preds)),
                    ],
                )
                .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
            }
            "k_shortest_paths" => {
                let src = ticket.effective_source();
                let dst = ticket.target.or(ticket.sink).ok_or_else(|| {
                    Status::invalid_argument("k_shortest_paths requires 'target'")
                })?;
                let k = ticket.k.or(ticket.top_k).unwrap_or(5);
                let paths = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    if let (Ok(sub_src), Ok(sub_dst)) =
                        (allowed.binary_search(&src), allowed.binary_search(&dst))
                    {
                        let sub_paths = sub
                            .k_shortest_paths_on(sub_src as u32, sub_dst as u32, k, engine)
                            .map_err(tg_err_to_status)?;
                        sub_paths
                            .into_iter()
                            .map(|p| tg_runtime::ShortestPath {
                                distance: p.distance,
                                nodes: p.nodes.into_iter().map(|u| allowed[u as usize]).collect(),
                            })
                            .collect()
                    } else {
                        Vec::new()
                    }
                } else {
                    g.k_shortest_paths_on(src, dst, k, engine)
                        .map_err(tg_err_to_status)?
                };
                let mut meta = HashMap::new();
                meta.insert("num_paths".to_string(), paths.len().to_string());
                let total_rows: usize = paths.iter().map(|p| p.nodes.len()).sum();
                let mut rank_col = Vec::with_capacity(total_rows);
                let mut step_col = Vec::with_capacity(total_rows);
                let mut node_col = Vec::with_capacity(total_rows);
                let mut dist_col = Vec::with_capacity(total_rows);
                for (r_idx, p) in paths.iter().enumerate() {
                    for (s_idx, &u) in p.nodes.iter().enumerate() {
                        rank_col.push(r_idx as u32);
                        step_col.push(s_idx as u32);
                        node_col.push(u);
                        dist_col.push(p.distance);
                    }
                }
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("path_rank", DataType::UInt32, false),
                        Field::new("step", DataType::UInt32, false),
                        Field::new("node_id", DataType::UInt32, false),
                        Field::new("distance", DataType::Float32, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(rank_col)),
                        Arc::new(UInt32Array::from(step_col)),
                        Arc::new(UInt32Array::from(node_col)),
                        Arc::new(Float32Array::from(dist_col)),
                    ],
                )
                .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
            }
            "find_cycle" => {
                let cyc = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_src = match ticket.source {
                        Some(s) => match allowed.binary_search(&s) {
                            Ok(idx) => Some(Some(idx as u32)),
                            Err(_) => None,
                        },
                        None => Some(None),
                    };
                    match sub_src {
                        Some(src_opt) => sub
                            .find_cycle_on(src_opt, engine)
                            .map_err(tg_err_to_status)?
                            .map(|v| {
                                v.into_iter()
                                    .map(|u| allowed[u as usize])
                                    .collect::<Vec<_>>()
                            }),
                        None => None,
                    }
                } else {
                    g.find_cycle_on(ticket.source, engine)
                        .map_err(tg_err_to_status)?
                };
                let mut meta = HashMap::new();
                let nodes = cyc.unwrap_or_default();
                meta.insert("has_cycle".to_string(), (!nodes.is_empty()).to_string());
                let steps: Vec<u32> = (0..(nodes.len() as u32)).collect();
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("step", DataType::UInt32, false),
                        Field::new("node_id", DataType::UInt32, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(steps)),
                        Arc::new(UInt32Array::from(nodes)),
                    ],
                )
                .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
            }
            "max_flow" => {
                let src = ticket.effective_source();
                let sink = ticket.sink.or(ticket.target).ok_or_else(|| {
                    Status::invalid_argument("max_flow requires 'sink' or 'target'")
                })?;
                let n = g.num_nodes();
                let (flow, cut_col) = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_src = allowed.binary_search(&src).map_err(|_| {
                        Status::invalid_argument("max_flow source is excluded by roaring_mask")
                    })?;
                    let sub_sink = allowed.binary_search(&sink).map_err(|_| {
                        Status::invalid_argument("max_flow sink is excluded by roaring_mask")
                    })?;
                    let res = sub
                        .max_flow_on(sub_src as u32, sub_sink as u32, engine)
                        .map_err(tg_err_to_status)?;
                    let mut full = vec![u32::MAX; n];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full[orig_u as usize] = u32::from(res.source_partition[sub_idx]);
                    }
                    (res.max_flow, full)
                } else {
                    let res = g.max_flow_on(src, sink, engine).map_err(tg_err_to_status)?;
                    let col: Vec<u32> = res.source_partition.into_iter().map(u32::from).collect();
                    (res.max_flow, col)
                };
                let mut meta = HashMap::new();
                meta.insert("max_flow".to_string(), flow.to_string());
                build_u32_column_batch("in_source_cut", &cut_col, meta)
            }
            "k_truss" | "ktruss" => {
                let (max_truss, edges) = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let res = sub.k_truss_on(engine).map_err(tg_err_to_status)?;
                    let mapped: Vec<tg_runtime::TrussEdge> = res
                        .edges
                        .into_iter()
                        .map(|e| tg_runtime::TrussEdge {
                            src: allowed[e.src as usize],
                            dst: allowed[e.dst as usize],
                            trussness: e.trussness,
                        })
                        .collect();
                    (res.max_truss, mapped)
                } else {
                    let res = g.k_truss_on(engine).map_err(tg_err_to_status)?;
                    (res.max_truss, res.edges)
                };
                let mut meta = HashMap::new();
                meta.insert("max_truss".to_string(), max_truss.to_string());
                let mut srcs = Vec::with_capacity(edges.len());
                let mut dsts = Vec::with_capacity(edges.len());
                let mut trs = Vec::with_capacity(edges.len());
                for e in edges {
                    srcs.push(e.src);
                    dsts.push(e.dst);
                    trs.push(e.trussness);
                }
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("src", DataType::UInt32, false),
                        Field::new("dst", DataType::UInt32, false),
                        Field::new("trussness", DataType::UInt32, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(srcs)),
                        Arc::new(UInt32Array::from(dsts)),
                        Arc::new(UInt32Array::from(trs)),
                    ],
                )
                .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
            }
            "greedy_coloring" | "coloring" => {
                let (num_colors, colors) = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let res = sub.greedy_coloring_on(engine).map_err(tg_err_to_status)?;
                    let mut full = vec![u32::MAX; g.num_nodes()];
                    for (sub_idx, &orig_u) in allowed.iter().enumerate() {
                        full[orig_u as usize] = res.colors[sub_idx];
                    }
                    (res.num_colors, full)
                } else {
                    let res = g.greedy_coloring_on(engine).map_err(tg_err_to_status)?;
                    (res.num_colors, res.colors)
                };
                let mut meta = HashMap::new();
                meta.insert("num_colors".to_string(), num_colors.to_string());
                build_u32_column_batch("color", &colors, meta)
            }
            "link_prediction" => {
                let metric_raw = ticket.metric.as_deref().unwrap_or("adamic_adar");
                let metric = tg_runtime::LinkPredictionMetric::parse_str(metric_raw)
                    .map_err(tg_err_to_status)?;
                let pair_tuples: Vec<(u32, u32)> =
                    ticket.pairs.iter().map(|&[u, v]| (u, v)).collect();
                let scores = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let mut sub_pairs = Vec::new();
                    let mut valid_indices = Vec::new();
                    for (idx, &(u, v)) in pair_tuples.iter().enumerate() {
                        if let (Ok(su), Ok(sv)) =
                            (allowed.binary_search(&u), allowed.binary_search(&v))
                        {
                            sub_pairs.push((su as u32, sv as u32));
                            valid_indices.push(idx);
                        }
                    }
                    let sub_scores = sub
                        .link_prediction_on(&sub_pairs, metric, engine)
                        .map_err(tg_err_to_status)?;
                    let mut full_scores = vec![0.0_f32; pair_tuples.len()];
                    for (idx, sc) in valid_indices.into_iter().zip(sub_scores) {
                        full_scores[idx] = sc;
                    }
                    full_scores
                } else {
                    g.link_prediction_on(&pair_tuples, metric, engine)
                        .map_err(tg_err_to_status)?
                };
                let mut meta = HashMap::new();
                meta.insert("metric".to_string(), metric.as_str().to_string());
                let srcs: Vec<u32> = pair_tuples.iter().map(|p| p.0).collect();
                let dsts: Vec<u32> = pair_tuples.iter().map(|p| p.1).collect();
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("src", DataType::UInt32, false),
                        Field::new("dst", DataType::UInt32, false),
                        Field::new("score", DataType::Float32, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(srcs)),
                        Arc::new(UInt32Array::from(dsts)),
                        Arc::new(Float32Array::from(scores)),
                    ],
                )
                .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
            }
            "max_weight_matching" | "matching" => {
                let res = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let sub_res = sub
                        .max_weight_matching_on(ticket.max_cardinality, engine)
                        .map_err(tg_err_to_status)?;
                    tg_runtime::MatchingResult {
                        total_weight: sub_res.total_weight,
                        pairs: sub_res
                            .pairs
                            .into_iter()
                            .map(|(u, v, w)| {
                                let ou = allowed[u as usize];
                                let ov = allowed[v as usize];
                                if ou < ov { (ou, ov, w) } else { (ov, ou, w) }
                            })
                            .collect(),
                    }
                } else {
                    g.max_weight_matching_on(ticket.max_cardinality, engine)
                        .map_err(tg_err_to_status)?
                };
                let mut meta = HashMap::new();
                meta.insert("total_weight".to_string(), res.total_weight.to_string());
                meta.insert("num_matches".to_string(), res.pairs.len().to_string());
                let mut srcs = Vec::with_capacity(res.pairs.len());
                let mut dsts = Vec::with_capacity(res.pairs.len());
                let mut wts = Vec::with_capacity(res.pairs.len());
                for (u, v, w) in res.pairs {
                    srcs.push(u);
                    dsts.push(v);
                    wts.push(w);
                }
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("src", DataType::UInt32, false),
                        Field::new("dst", DataType::UInt32, false),
                        Field::new("weight", DataType::Float32, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(srcs)),
                        Arc::new(UInt32Array::from(dsts)),
                        Arc::new(Float32Array::from(wts)),
                    ],
                )
                .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
            }
            "steiner_tree" => {
                let terms: &[u32] = if !ticket.terminals.is_empty() {
                    &ticket.terminals
                } else {
                    &ticket.seeds
                };
                let edges = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let mut sub_terms = Vec::with_capacity(terms.len());
                    for &t in terms {
                        let idx = allowed.binary_search(&t).map_err(|_| {
                            Status::invalid_argument(format!(
                                "steiner_tree terminal {} is excluded by roaring_mask",
                                t
                            ))
                        })?;
                        sub_terms.push(idx as u32);
                    }
                    let sub_edges = sub
                        .steiner_tree_on(&sub_terms, engine)
                        .map_err(tg_err_to_status)?;
                    sub_edges
                        .into_iter()
                        .map(|(u, v, w)| {
                            let ou = allowed[u as usize];
                            let ov = allowed[v as usize];
                            if ou < ov { (ou, ov, w) } else { (ov, ou, w) }
                        })
                        .collect()
                } else {
                    g.steiner_tree_on(terms, engine).map_err(tg_err_to_status)?
                };
                let total_w: f64 = edges.iter().map(|e| e.2 as f64).sum();
                let mut meta = HashMap::new();
                meta.insert("total_weight".to_string(), total_w.to_string());
                let mut srcs = Vec::with_capacity(edges.len());
                let mut dsts = Vec::with_capacity(edges.len());
                let mut wts = Vec::with_capacity(edges.len());
                for (u, v, w) in edges {
                    srcs.push(u);
                    dsts.push(v);
                    wts.push(w);
                }
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("src", DataType::UInt32, false),
                        Field::new("dst", DataType::UInt32, false),
                        Field::new("weight", DataType::Float32, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt32Array::from(srcs)),
                        Arc::new(UInt32Array::from(dsts)),
                        Arc::new(Float32Array::from(wts)),
                    ],
                )
                .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
            }
            "ergm" | "ergm_fit" => {
                let spec_val = ticket.spec.as_ref().ok_or_else(|| {
                    Status::invalid_argument(
                        "op 'ergm_fit' requires a 'spec' object containing ERGM 'terms'",
                    )
                })?;
                let mut opts: ErgmFitOpts =
                    serde_json::from_value(spec_val.clone()).map_err(|e| {
                        Status::invalid_argument(format!("invalid ErgmFitOpts in ticket.spec: {e}"))
                    })?;
                let res = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let full_n = g.num_nodes();
                    slice_ergm_terms_for_mask(&mut opts.terms, full_n, &allowed)?;
                    sub.ergm_fit_on(&opts, engine).map_err(tg_err_to_status)?
                } else {
                    g.ergm_fit_on(&opts, engine).map_err(tg_err_to_status)?
                };
                let mut meta = HashMap::new();
                meta.insert("method_used".to_string(), res.method_used);
                meta.insert("is_approximate".to_string(), res.is_approximate.to_string());
                meta.insert("precision_note".to_string(), res.precision_note);
                meta.insert("log_likelihood".to_string(), res.log_likelihood.to_string());
                meta.insert("aic".to_string(), res.aic.to_string());
                meta.insert("bic".to_string(), res.bic.to_string());
                meta.insert("num_nodes".to_string(), res.num_nodes.to_string());
                meta.insert("num_edges".to_string(), res.num_edges.to_string());
                meta.insert(
                    "evaluated_dyads".to_string(),
                    res.evaluated_dyads.to_string(),
                );
                meta.insert("iterations".to_string(), res.iterations.to_string());
                meta.insert("converged".to_string(), res.converged.to_string());
                meta.insert(
                    "degeneracy_warning".to_string(),
                    res.degeneracy_warning.to_string(),
                );

                let m = res.estimates.len();
                let mut names = Vec::with_capacity(m);
                let mut thetas = Vec::with_capacity(m);
                let mut ses = Vec::with_capacity(m);
                let mut zs = Vec::with_capacity(m);
                let mut ps = Vec::with_capacity(m);
                let mut obs = Vec::with_capacity(m);
                let mut trs: Vec<Option<f64>> = Vec::with_capacity(m);
                let mut lag1s: Vec<Option<f64>> = Vec::with_capacity(m);
                let mut ess_vec: Vec<Option<f64>> = Vec::with_capacity(m);
                for est in res.estimates {
                    names.push(est.name);
                    thetas.push(est.theta);
                    ses.push(est.std_error);
                    zs.push(est.z_score);
                    ps.push(est.p_value);
                    obs.push(est.observed_stat);
                    trs.push(est.mcmc_t_ratio);
                    lag1s.push(est.mcmc_lag1_autocorr);
                    ess_vec.push(est.mcmc_ess);
                }
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("term", DataType::Utf8, false),
                        Field::new("estimate", DataType::Float64, false),
                        Field::new("std_error", DataType::Float64, false),
                        Field::new("z_score", DataType::Float64, false),
                        Field::new("p_value", DataType::Float64, false),
                        Field::new("observed_stat", DataType::Float64, false),
                        Field::new("mcmc_t_ratio", DataType::Float64, true),
                        Field::new("mcmc_lag1_autocorr", DataType::Float64, true),
                        Field::new("mcmc_ess", DataType::Float64, true),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(StringArray::from(names)),
                        Arc::new(Float64Array::from(thetas)),
                        Arc::new(Float64Array::from(ses)),
                        Arc::new(Float64Array::from(zs)),
                        Arc::new(Float64Array::from(ps)),
                        Arc::new(Float64Array::from(obs)),
                        Arc::new(Float64Array::from(trs)),
                        Arc::new(Float64Array::from(lag1s)),
                        Arc::new(Float64Array::from(ess_vec)),
                    ],
                )
                .map_err(|e| Status::internal(format!("ERGM RecordBatch construction failed: {e}")))
            }
            "ergm_gof" => {
                let spec_val = ticket.spec.as_ref().ok_or_else(|| {
                    Status::invalid_argument(
                        "op 'ergm_gof' requires 'spec' JSON object (ErgmGofOpts with 'terms' and 'theta')",
                    )
                })?;
                let mut opts: ErgmGofOpts =
                    serde_json::from_value(spec_val.clone()).map_err(|e| {
                        Status::invalid_argument(format!("invalid ErgmGofOpts in ticket.spec: {e}"))
                    })?;
                let res = if let Some(mask) = mask_opt {
                    let (allowed, sub) = extract_masked_subgraph(g, mask)?;
                    let full_n = g.num_nodes();
                    slice_ergm_terms_for_mask(&mut opts.terms, full_n, &allowed)?;
                    sub.ergm_gof_on(&opts, engine).map_err(tg_err_to_status)?
                } else {
                    g.ergm_gof_on(&opts, engine).map_err(tg_err_to_status)?
                };

                let mut meta = HashMap::new();
                meta.insert("nsim".to_string(), res.nsim.to_string());
                meta.insert("burn_in".to_string(), res.burn_in.to_string());
                meta.insert("interval".to_string(), res.interval.to_string());
                meta.insert("num_nodes".to_string(), res.num_nodes.to_string());
                meta.insert("num_edges".to_string(), res.num_edges.to_string());
                meta.insert("is_directed".to_string(), res.is_directed.to_string());
                meta.insert("is_approximate".to_string(), res.is_approximate.to_string());
                meta.insert("precision_note".to_string(), res.precision_note);
                meta.insert(
                    "max_model_abs_t_ratio".to_string(),
                    res.max_model_abs_t_ratio.to_string(),
                );
                meta.insert("min_p_value".to_string(), res.min_p_value.to_string());
                meta.insert("pass_rate_05".to_string(), res.pass_rate_05.to_string());

                let m = res.bins.len();
                let mut cats = Vec::with_capacity(m);
                let mut labels = Vec::with_capacity(m);
                let mut idxs = Vec::with_capacity(m);
                let mut obs = Vec::with_capacity(m);
                let mut means = Vec::with_capacity(m);
                let mut sds = Vec::with_capacity(m);
                let mut mins = Vec::with_capacity(m);
                let mut q025s = Vec::with_capacity(m);
                let mut medians = Vec::with_capacity(m);
                let mut q975s = Vec::with_capacity(m);
                let mut maxs = Vec::with_capacity(m);
                let mut zs = Vec::with_capacity(m);
                let mut ps = Vec::with_capacity(m);
                for b in res.bins {
                    cats.push(b.category);
                    labels.push(b.label);
                    idxs.push(b.bin_index);
                    obs.push(b.observed);
                    means.push(b.sim_mean);
                    sds.push(b.sim_sd);
                    mins.push(b.sim_min);
                    q025s.push(b.sim_q025);
                    medians.push(b.sim_median);
                    q975s.push(b.sim_q975);
                    maxs.push(b.sim_max);
                    zs.push(b.z_score);
                    ps.push(b.p_value);
                }
                let schema = Arc::new(
                    Schema::new(vec![
                        Field::new("category", DataType::Utf8, false),
                        Field::new("label", DataType::Utf8, false),
                        Field::new("bin_index", DataType::UInt32, false),
                        Field::new("observed", DataType::Float64, false),
                        Field::new("sim_mean", DataType::Float64, false),
                        Field::new("sim_sd", DataType::Float64, false),
                        Field::new("sim_min", DataType::Float64, false),
                        Field::new("sim_q025", DataType::Float64, false),
                        Field::new("sim_median", DataType::Float64, false),
                        Field::new("sim_q975", DataType::Float64, false),
                        Field::new("sim_max", DataType::Float64, false),
                        Field::new("z_score", DataType::Float64, false),
                        Field::new("p_value", DataType::Float64, false),
                    ])
                    .with_metadata(meta),
                );
                RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(StringArray::from(cats)),
                        Arc::new(StringArray::from(labels)),
                        Arc::new(UInt32Array::from(idxs)),
                        Arc::new(Float64Array::from(obs)),
                        Arc::new(Float64Array::from(means)),
                        Arc::new(Float64Array::from(sds)),
                        Arc::new(Float64Array::from(mins)),
                        Arc::new(Float64Array::from(q025s)),
                        Arc::new(Float64Array::from(medians)),
                        Arc::new(Float64Array::from(q975s)),
                        Arc::new(Float64Array::from(maxs)),
                        Arc::new(Float64Array::from(zs)),
                        Arc::new(Float64Array::from(ps)),
                    ],
                )
                .map_err(|e| {
                    Status::internal(format!("ERGM GOF RecordBatch construction failed: {e}"))
                })
            }
            "subgraph" | "induced_subgraph" | "filter_nodes" => {
                let sub = match ticket.op.as_str() {
                    "subgraph" => {
                        if let Some(mask) = mask_opt {
                            g.subgraph_roaring(&ticket.seeds, ticket.hops, mask)
                                .map_err(tg_err_to_status)?
                        } else {
                            g.subgraph(&ticket.seeds, ticket.hops)
                                .map_err(tg_err_to_status)?
                        }
                    }
                    "induced_subgraph" => g
                        .induced_subgraph(&ticket.nodes)
                        .map_err(tg_err_to_status)?,
                    _ => {
                        let mask = mask_opt.ok_or_else(|| {
                            Status::invalid_argument(
                                "op 'filter_nodes' requires 'roaring_mask_hex' or 'roaring_mask'",
                            )
                        })?;
                        g.filter_nodes_roaring(mask).map_err(tg_err_to_status)?
                    }
                };
                build_edge_batch_from_graph(&sub)
            }
            other => Err(Status::invalid_argument(format!(
                "unsupported Flight query op '{}'",
                other
            ))),
        }
    }
}

fn extract_masked_subgraph(
    g: &Graph,
    mask: &[u8],
) -> std::result::Result<(Vec<u32>, Graph), Status> {
    let bm = tg_core::decode_roaring_bitmap(mask).map_err(tg_err_to_status)?;
    let limit = g.num_nodes().min(u32::MAX as usize) as u32;
    let allowed: Vec<u32> = bm.iter().take_while(|&u| u < limit).collect();
    let sub = g.filter_nodes_roaring(mask).map_err(tg_err_to_status)?;
    Ok((allowed, sub))
}

fn slice_ergm_terms_for_mask(
    terms: &mut [ErgmTerm],
    full_num_nodes: usize,
    allowed: &[u32],
) -> std::result::Result<(), Status> {
    let sub_n = allowed.len();
    for term in terms {
        match term {
            ErgmTerm::NodeMatch {
                values: Some(vals), ..
            } => {
                if vals.len() == full_num_nodes {
                    *vals = allowed.iter().map(|&u| vals[u as usize]).collect();
                } else if vals.len() != sub_n {
                    return Err(Status::invalid_argument(format!(
                        "ERGM nodematch values length ({}) matches neither full graph ({full_num_nodes}) nor masked subgraph ({sub_n})",
                        vals.len()
                    )));
                }
            }
            ErgmTerm::NodeCov { values, .. }
            | ErgmTerm::NodeOutCov { values, .. }
            | ErgmTerm::NodeInCov { values, .. }
            | ErgmTerm::AbsDiff { values, .. } => {
                if values.len() == full_num_nodes {
                    *values = allowed.iter().map(|&u| values[u as usize]).collect();
                } else if values.len() != sub_n {
                    return Err(Status::invalid_argument(format!(
                        "ERGM covariate values length ({}) matches neither full graph ({full_num_nodes}) nor masked subgraph ({sub_n})",
                        values.len()
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn count_distinct_labels(labels: &[u32]) -> usize {
    let mut uniq: Vec<u32> = labels.iter().copied().filter(|&v| v != u32::MAX).collect();
    uniq.sort_unstable();
    uniq.dedup();
    uniq.len()
}

fn parse_channel_init_vec(
    val: Option<&serde_json::Value>,
    channels: usize,
    fallback_scalar: f32,
    field_name: &str,
) -> std::result::Result<Vec<f32>, Status> {
    let Some(v) = val else {
        return Ok(vec![fallback_scalar; channels]);
    };
    if let Some(num) = v.as_f64() {
        return Ok(vec![num as f32; channels]);
    }
    if let Some(arr) = v.as_array() {
        if arr.len() != channels {
            return Err(Status::invalid_argument(format!(
                "propagate spec '{}' length ({}) must match channels ({})",
                field_name,
                arr.len(),
                channels
            )));
        }
        let mut out = Vec::with_capacity(channels);
        for item in arr {
            let f = item.as_f64().ok_or_else(|| {
                Status::invalid_argument(format!(
                    "propagate spec '{}' must contain numbers",
                    field_name
                ))
            })?;
            out.push(f as f32);
        }
        return Ok(out);
    }
    Err(Status::invalid_argument(format!(
        "propagate spec '{}' must be a number or float array",
        field_name
    )))
}

fn parse_propagate_ticket_spec(
    g: &Graph,
    ticket: &QueryTicket,
    raw_spec: &serde_json::Value,
) -> std::result::Result<PropagateSpec, Status> {
    let mut spec_val: serde_json::Value = match raw_spec {
        serde_json::Value::String(s) => serde_json::from_str(s).map_err(|e| {
            Status::invalid_argument(format!("invalid propagate 'spec' JSON string: {}", e))
        })?,
        other => other.clone(),
    };
    let obj = spec_val
        .as_object_mut()
        .ok_or_else(|| Status::invalid_argument("propagate 'spec' must be a JSON object"))?;

    let has_explicit_max_iters = obj.contains_key("max_iters");
    let has_explicit_tol = obj.contains_key("tol_l1");

    let channels = obj
        .get("channels")
        .and_then(|v| v.as_u64())
        .map_or(1_usize, |c| c as usize);
    if channels == 0 {
        return Err(Status::invalid_argument(
            "propagate 'spec.channels' must be >= 1",
        ));
    }

    let need_auto_init = match obj.get("init_state") {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Array(arr)) => arr.is_empty(),
        _ => false,
    };

    let auto_init_state = if need_auto_init {
        obj.remove("init_state");
        let n = g.num_nodes();
        let default_vec =
            parse_channel_init_vec(obj.get("default_init"), channels, 0.0, "default_init")?;
        let seed_vec = parse_channel_init_vec(obj.get("seed_init"), channels, 1.0, "seed_init")?;

        let mut init_state = Vec::with_capacity(n * channels);
        for _ in 0..n {
            init_state.extend_from_slice(&default_vec);
        }

        let mut seed_ids: Vec<u32> = ticket.seeds.clone();
        if let Some(arr) = obj.get("seeds").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(u) = item.as_u64() {
                    seed_ids.push(u as u32);
                }
            }
        }
        if let Some(arr) = obj.get("seed_keys").and_then(|v| v.as_array())
            && !arr.is_empty()
        {
            if let Ok(csr) = g.as_csr() {
                for item in arr {
                    if let Some(k) = item.as_str()
                        && let Some(uid) = csr.lookup_node_id(k)
                    {
                        seed_ids.push(uid);
                    }
                }
            } else if let Ok(Some(names)) = g.load_node_names() {
                let name_to_id: HashMap<&str, u32> = names
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.as_str(), idx as u32))
                    .collect();
                for item in arr {
                    if let Some(k) = item.as_str()
                        && let Some(&uid) = name_to_id.get(k)
                    {
                        seed_ids.push(uid);
                    }
                }
            }
        }

        for uid in seed_ids {
            let u = uid as usize;
            if u < n {
                let base = u * channels;
                init_state[base..(base + channels)].copy_from_slice(&seed_vec);
            }
        }
        Some(init_state)
    } else {
        None
    };

    let mut spec: PropagateSpec = serde_json::from_value(spec_val)
        .map_err(|e| Status::invalid_argument(format!("invalid PropagateSpec: {}", e)))?;
    if let Some(init_state) = auto_init_state {
        spec.init_state = init_state;
    }
    if !has_explicit_max_iters {
        spec.max_iters = ticket.max_iters.max(1);
    }
    if !has_explicit_tol {
        spec.tol_l1 = ticket.effective_tol();
    }
    Ok(spec)
}

fn slice_propagate_spec_for_mask(
    spec: &PropagateSpec,
    full_num_nodes: usize,
    allowed: &[u32],
) -> std::result::Result<PropagateSpec, Status> {
    let c = spec.channels.max(1);
    let sub_n = allowed.len();
    let mut sub_spec = spec.clone();
    if spec.init_state.len() == full_num_nodes * c {
        let mut sub_init = Vec::with_capacity(sub_n * c);
        for &orig_u in allowed {
            let start = (orig_u as usize) * c;
            sub_init.extend_from_slice(&spec.init_state[start..(start + c)]);
        }
        sub_spec.init_state = sub_init;
    } else if spec.init_state.len() != sub_n * c {
        return Err(Status::invalid_argument(format!(
            "propagate init_state length ({}) matches neither full graph ({}) nor masked subgraph ({}) for {} channels",
            spec.init_state.len(),
            full_num_nodes * c,
            sub_n * c,
            c
        )));
    }
    if let Some(ref nf) = spec.node_features
        && nf.num_nodes == full_num_nodes
    {
        sub_spec.node_features = Some(nf.select_rows(allowed));
    }
    Ok(sub_spec)
}

fn build_f32_dense_column_batch(
    col_name: &str,
    values: &[f32],
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let ids: Vec<u32> = (0..(values.len() as u32)).collect();
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new(col_name, DataType::Float32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(Float32Array::from(values.to_vec())),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
}

fn build_indexed_score_batch(
    node_ids: &[u32],
    scores: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let mut pairs: Vec<(u32, f32)> = node_ids
        .iter()
        .copied()
        .zip(scores.iter().copied())
        .filter(|&(_, s)| !only_nonzero || s != 0.0)
        .collect();
    if let Some(k) = top_k {
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if pairs.len() > k {
            pairs.truncate(k);
        }
    }
    let mut ids = Vec::with_capacity(pairs.len());
    let mut vals = Vec::with_capacity(pairs.len());
    for (u, s) in pairs {
        ids.push(u);
        vals.push(s);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new("score", DataType::Float32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(Float32Array::from(vals)),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
}

fn build_hits_batch(
    node_ids_opt: Option<&[u32]>,
    hubs: &[f32],
    authorities: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let n = hubs.len().min(authorities.len());
    let mut rows: Vec<(u32, f32, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let uid = node_ids_opt.map_or(i as u32, |ids| ids[i]);
        let h = hubs[i];
        let a = authorities[i];
        if only_nonzero && h == 0.0 && a == 0.0 {
            continue;
        }
        rows.push((uid, h, a));
    }
    if let Some(k) = top_k {
        rows.sort_unstable_by(|x, y| {
            y.1.total_cmp(&x.1)
                .then_with(|| y.2.total_cmp(&x.2))
                .then_with(|| x.0.cmp(&y.0))
        });
        if rows.len() > k {
            rows.truncate(k);
        }
    }
    let mut ids = Vec::with_capacity(rows.len());
    let mut h_col = Vec::with_capacity(rows.len());
    let mut a_col = Vec::with_capacity(rows.len());
    for (u, h, a) in rows {
        ids.push(u);
        h_col.push(h);
        a_col.push(a);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new("hub", DataType::Float32, false),
            Field::new("authority", DataType::Float32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(Float32Array::from(h_col)),
        Arc::new(Float32Array::from(a_col)),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("HITS RecordBatch construction failed: {}", e)))
}

fn build_propagate_batch(
    node_ids_opt: Option<&[u32]>,
    num_rows: usize,
    channels: usize,
    states: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let c = channels.max(1);
    let mut selected: Vec<usize> = Vec::with_capacity(num_rows);
    for row_idx in 0..num_rows {
        let start = row_idx * c;
        let slice = &states[start..(start + c)];
        if only_nonzero && slice.iter().all(|&v| v == 0.0) {
            continue;
        }
        selected.push(row_idx);
    }
    if let Some(k) = top_k {
        selected.sort_unstable_by(|&a, &b| {
            let sa = states[a * c];
            let sb = states[b * c];
            sb.total_cmp(&sa).then_with(|| {
                let ua = node_ids_opt.map_or(a as u32, |ids| ids[a]);
                let ub = node_ids_opt.map_or(b as u32, |ids| ids[b]);
                ua.cmp(&ub)
            })
        });
        if selected.len() > k {
            selected.truncate(k);
        }
    }

    let out_len = selected.len();
    let mut ids = Vec::with_capacity(out_len);
    let mut chan_vecs: Vec<Vec<f32>> = (0..c).map(|_| Vec::with_capacity(out_len)).collect();
    for &row_idx in &selected {
        let uid = node_ids_opt.map_or(row_idx as u32, |ids_slice| ids_slice[row_idx]);
        ids.push(uid);
        let base = row_idx * c;
        for (ch, dst) in chan_vecs.iter_mut().enumerate() {
            dst.push(states[base + ch]);
        }
    }

    let mut fields = Vec::with_capacity(1 + c);
    fields.push(Field::new("node_id", DataType::UInt32, false));
    for ch in 0..c {
        fields.push(Field::new(format!("ch_{}", ch), DataType::Float32, false));
    }
    let schema = Arc::new(Schema::new(fields).with_metadata(metadata));

    let mut cols: Vec<ArrayRef> = Vec::with_capacity(1 + c);
    cols.push(Arc::new(UInt32Array::from(ids)));
    for col_data in chan_vecs {
        cols.push(Arc::new(Float32Array::from(col_data)));
    }
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("propagate RecordBatch construction failed: {}", e)))
}

fn build_score_batch(
    scores: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let mut pairs: Vec<(u32, f32)> = if only_nonzero || top_k.is_some() {
        scores
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, s)| !only_nonzero || s != 0.0)
            .map(|(i, s)| (i as u32, s))
            .collect()
    } else {
        let ids: Vec<u32> = (0..(scores.len() as u32)).collect();
        let schema = Arc::new(
            Schema::new(vec![
                Field::new("node_id", DataType::UInt32, false),
                Field::new("score", DataType::Float32, false),
            ])
            .with_metadata(metadata),
        );
        let cols: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from(ids)),
            Arc::new(Float32Array::from(scores.to_vec())),
        ];
        return RecordBatch::try_new(schema, cols)
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)));
    };

    if let Some(k) = top_k {
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if pairs.len() > k {
            pairs.truncate(k);
        }
    }

    let mut ids = Vec::with_capacity(pairs.len());
    let mut vals = Vec::with_capacity(pairs.len());
    for (u, s) in pairs {
        ids.push(u);
        vals.push(s);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new("score", DataType::Float32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(Float32Array::from(vals)),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
}

fn build_u32_column_batch(
    col_name: &str,
    values: &[u32],
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let ids: Vec<u32> = (0..(values.len() as u32)).collect();
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new(col_name, DataType::UInt32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(UInt32Array::from(values.to_vec())),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
}

fn build_edge_batch_from_graph(g: &Graph) -> std::result::Result<RecordBatch, Status> {
    let csr = g.as_csr().map_err(tg_err_to_status)?;
    let num_edges = csr.num_edges();
    let mut srcs = Vec::with_capacity(num_edges);
    for u in 0..csr.num_nodes {
        let s = csr.indptr[u] as usize;
        let e = csr.indptr[u + 1] as usize;
        let count = e.saturating_sub(s);
        srcs.resize(srcs.len() + count, u as u32);
    }
    let mut meta = HashMap::new();
    meta.insert("num_nodes".to_string(), csr.num_nodes.to_string());
    meta.insert("num_edges".to_string(), num_edges.to_string());
    meta.insert("directed".to_string(), csr.directed.to_string());

    let schema = Arc::new(
        Schema::new(vec![
            Field::new("src", DataType::UInt32, false),
            Field::new("dst", DataType::UInt32, false),
            Field::new("weight", DataType::Float32, false),
        ])
        .with_metadata(meta),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(srcs)),
        Arc::new(UInt32Array::from(csr.indices.clone())),
        Arc::new(Float32Array::from(csr.weights.clone())),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("edge RecordBatch construction failed: {}", e)))
}

fn parse_put_spec(desc: Option<FlightDescriptor>) -> std::result::Result<PutEdgesSpec, Status> {
    let Some(d) = desc else {
        return Err(Status::invalid_argument(
            "DoPut requires a FlightDescriptor with graph path or JSON cmd",
        ));
    };
    if !d.cmd.is_empty() {
        if d.cmd.first().copied() == Some(b'{') {
            return serde_json::from_slice(&d.cmd)
                .map_err(|e| Status::invalid_argument(format!("invalid DoPut JSON cmd: {}", e)));
        }
        let name = std::str::from_utf8(&d.cmd)
            .map_err(|e| Status::invalid_argument(format!("non-UTF8 DoPut cmd: {}", e)))?
            .trim()
            .to_string();
        if !name.is_empty() {
            return Ok(PutEdgesSpec {
                name,
                directed: true,
                append: false,
                seq_id: None,
                src_col: None,
                dst_col: None,
                weight_col: None,
                timestamp_col: None,
                edge_type_col: None,
                edge_seq_id_col: None,
                num_nodes_hint: None,
            });
        }
    }
    if let Some(first) = d.path.first() {
        let name = first.trim().to_string();
        if name.is_empty() {
            return Err(Status::invalid_argument(
                "DoPut graph name must not be empty",
            ));
        }
        let mut directed = true;
        let mut append = false;
        for flag in d.path.iter().skip(1) {
            match flag.as_str() {
                "undirected" => directed = false,
                "directed" => directed = true,
                "append" => append = true,
                _ => {}
            }
        }
        return Ok(PutEdgesSpec {
            name,
            directed,
            append,
            seq_id: None,
            src_col: None,
            dst_col: None,
            weight_col: None,
            timestamp_col: None,
            edge_type_col: None,
            edge_seq_id_col: None,
            num_nodes_hint: None,
        });
    }
    Err(Status::invalid_argument(
        "DoPut FlightDescriptor did not specify a target graph name",
    ))
}

fn extract_delta_records_from_batches(
    batches: &[RecordBatch],
    src_col: &str,
    dst_col: &str,
    weight_col: Option<&str>,
    default_seq_id: i64,
) -> std::result::Result<Vec<DeltaEdgeRecord>, Status> {
    let mut records = Vec::new();
    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let schema = batch.schema();
        let src_idx = schema.index_of(src_col).map_err(|e| {
            Status::invalid_argument(format!("missing src column '{}': {}", src_col, e))
        })?;
        let dst_idx = schema.index_of(dst_col).map_err(|e| {
            Status::invalid_argument(format!("missing dst column '{}': {}", dst_col, e))
        })?;
        let src_arr = batch
            .column(src_idx)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| Status::invalid_argument("append DoPut requires UInt32 src column"))?;
        let dst_arr = batch
            .column(dst_idx)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| Status::invalid_argument("append DoPut requires UInt32 dst column"))?;
        let wt_arr = match weight_col.or_else(|| schema.index_of("weight").ok().map(|_| "weight")) {
            Some(wname) => {
                let widx = schema.index_of(wname).map_err(|e| {
                    Status::invalid_argument(format!("missing weight column '{}': {}", wname, e))
                })?;
                Some(
                    batch
                        .column(widx)
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .ok_or_else(|| {
                            Status::invalid_argument("append DoPut requires Float32 weight column")
                        })?,
                )
            }
            None => None,
        };
        let ts_arr = schema
            .index_of("timestamp_ms")
            .ok()
            .and_then(|idx| batch.column(idx).as_any().downcast_ref::<Int64Array>());
        let et_arr = schema
            .index_of("edge_type")
            .ok()
            .and_then(|idx| batch.column(idx).as_any().downcast_ref::<UInt16Array>());
        let seq_arr = schema
            .index_of("edge_seq_id")
            .ok()
            .and_then(|idx| batch.column(idx).as_any().downcast_ref::<Int64Array>());

        records.reserve(batch.num_rows());
        for i in 0..batch.num_rows() {
            let u = src_arr.value(i);
            let v = dst_arr.value(i);
            let w = wt_arr.map_or(1.0_f32, |arr| arr.value(i));
            records.push(DeltaEdgeRecord {
                src: u,
                dst: v,
                weight: w,
                timestamp_ms: ts_arr.map(|a| a.value(i)),
                edge_type: et_arr.map_or(0, |a| a.value(i)),
                edge_seq_id: seq_arr.map_or(default_seq_id, |a| a.value(i)),
            });
        }
    }
    Ok(records)
}

#[tonic::async_trait]
impl FlightService for TideGraphFlightService {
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
        let _ = self.auth.authorize_ping(&request)?;
        let mut inbound = request.into_inner();
        let payload = if let Some(first) = inbound.message().await? {
            first.payload
        } else {
            Bytes::new()
        };
        let resp = HandshakeResponse {
            protocol_version: 0,
            payload,
        };
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(resp)
        }))))
    }

    async fn list_flights(
        &self,
        request: Request<Criteria>,
    ) -> std::result::Result<Response<Self::ListFlightsStream>, Status> {
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        let spaces = self.space_mgr.list_spaces().map_err(tg_err_to_status)?;

        let infos: Vec<std::result::Result<FlightInfo, Status>> = spaces
            .into_iter()
            .filter(|s| principal.allows_space(&s.space_id))
            .map(|s| {
                let ticket_json = serde_json::json!({
                    "graph": s.space_id,
                    "op": "degrees",
                })
                .to_string();
                Ok(FlightInfo::new()
                    .with_descriptor(FlightDescriptor::new_path(vec![s.space_id]))
                    .with_total_records(s.num_nodes as i64)
                    .with_endpoint(
                        FlightEndpoint::new().with_ticket(Ticket::new(ticket_json.into_bytes())),
                    ))
            })
            .collect();

        Ok(Response::new(Box::pin(futures_util::stream::iter(infos))))
    }

    async fn get_flight_info(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<FlightInfo>, Status> {
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        let desc = request.into_inner();
        let ticket_bytes = if !desc.cmd.is_empty() {
            desc.cmd.to_vec()
        } else if let Some(name) = desc.path.first() {
            serde_json::to_vec(&serde_json::json!({
                "graph": name,
                "op": "degrees",
            }))
            .map_err(|e| Status::internal(e.to_string()))?
        } else {
            return Err(Status::invalid_argument(
                "FlightDescriptor must specify cmd JSON ticket or graph path",
            ));
        };

        let parsed: QueryTicket = serde_json::from_slice(&ticket_bytes)
            .map_err(|e| Status::invalid_argument(format!("invalid query ticket JSON: {}", e)))?;
        if !principal.allows_space(&parsed.graph) {
            return Err(Status::permission_denied(format!(
                "principal '{}' is not authorized to access space '{}'",
                principal.principal_id, parsed.graph
            )));
        }
        let info_meta = self
            .space_mgr
            .space_info(&parsed.graph)
            .map_err(|_| Status::not_found(format!("space '{}' is not mounted", parsed.graph)))?;

        let info = FlightInfo::new()
            .with_descriptor(desc)
            .with_total_records(info_meta.num_nodes as i64)
            .with_endpoint(FlightEndpoint::new().with_ticket(Ticket::new(ticket_bytes)));
        Ok(Response::new(info))
    }

    async fn poll_flight_info(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<PollInfo>, Status> {
        let _ = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        Err(Status::unimplemented("poll_flight_info is not used"))
    }

    async fn get_schema(
        &self,
        request: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<SchemaResult>, Status> {
        let _ = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        Err(Status::unimplemented("use DoGet or GetFlightInfo"))
    }

    async fn do_get(
        &self,
        request: Request<Ticket>,
    ) -> std::result::Result<Response<Self::DoGetStream>, Status> {
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::READ)?;
        let raw_ticket = request.into_inner().ticket;
        let parsed: QueryTicket = serde_json::from_slice(&raw_ticket)
            .map_err(|e| Status::invalid_argument(format!("invalid Ticket JSON: {}", e)))?;
        if !principal.allows_space(&parsed.graph) {
            return Err(Status::permission_denied(format!(
                "principal '{}' is not authorized to access space '{}'",
                principal.principal_id, parsed.graph
            )));
        }

        let svc = self.clone();
        let batch = tokio::task::spawn_blocking(move || svc.execute_query_batch(parsed))
            .await
            .map_err(|e| Status::internal(format!("query worker panicked: {}", e)))??;

        let schema = batch.schema();
        let flight_stream = FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(futures_util::stream::once(async move { Ok(batch) }))
            .map_err(|e| Status::internal(format!("Arrow Flight encoding error: {}", e)));

        Ok(Response::new(Box::pin(flight_stream)))
    }

    async fn do_put(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoPutStream>, Status> {
        // Pre-authenticate caller before reading payload stream:
        let principal = self
            .auth
            .authenticate_business(&request, ApiPermissions::WRITE)?;
        let mut peekable = request.into_inner().peekable();
        let first = Pin::new(&mut peekable)
            .peek()
            .await
            .ok_or_else(|| Status::invalid_argument("empty DoPut stream"))?
            .as_ref()
            .map_err(|e| Status::invalid_argument(format!("DoPut transport error: {}", e)))?;
        let spec = parse_put_spec(first.flight_descriptor.clone())?;

        // Enforce space scope and full-replace ADMIN requirement BEFORE buffering incoming RecordBatches:
        if !principal.allows_space(&spec.name) {
            return Err(Status::permission_denied(format!(
                "principal '{}' is not authorized to write to space '{}'",
                principal.principal_id, spec.name
            )));
        }
        if !spec.append && !principal.has_permission(ApiPermissions::ADMIN) {
            return Err(Status::permission_denied(format!(
                "principal '{}' has 'write' permission (append=true allowed), but mounting or replacing space '{}' requires 'admin'",
                principal.principal_id, spec.name
            )));
        }

        let mapped = peekable.map_err(|e| FlightError::ExternalError(Box::new(e)));
        let mut reader = FlightRecordBatchStream::new_from_flight_data(mapped);
        let mut batches = Vec::new();
        let mut buffered_bytes: usize = 0;
        while let Some(batch) =
            reader.next().await.transpose().map_err(|e| {
                Status::invalid_argument(format!("invalid Arrow Flight stream: {}", e))
            })?
        {
            buffered_bytes = buffered_bytes.saturating_add(batch.get_array_memory_size());
            if buffered_bytes > MAX_DOPUT_BUFFERED_BYTES {
                return Err(Status::resource_exhausted(format!(
                    "DoPut batch stream exceeded {} MiB single-request memory cap; stream smaller delta chunks",
                    MAX_DOPUT_BUFFERED_BYTES / (1024 * 1024)
                )));
            }
            batches.push(batch);
        }

        let svc = self.clone();
        let space_info = tokio::task::spawn_blocking(
            move || -> std::result::Result<tg_core::ManagedSpaceInfo, Status> {
                let src_col = spec.src_col.as_deref().unwrap_or("src");
                let dst_col = spec.dst_col.as_deref().unwrap_or("dst");
                if spec.append && svc.space_mgr.space_info(&spec.name).is_ok() {
                    let records = extract_delta_records_from_batches(
                        &batches,
                        src_col,
                        dst_col,
                        spec.weight_col.as_deref(),
                        spec.seq_id.unwrap_or(0),
                    )?;
                    let sp = svc
                        .space_mgr
                        .get_or_wake_space(&spec.name)
                        .map_err(tg_err_to_status)?;
                    let next_seq = spec
                        .seq_id
                        .unwrap_or_else(|| sp.applied_seq())
                        .max(sp.applied_seq());
                    let _ = sp
                        .apply_delta(next_seq, &records, &[], &[], None)
                        .map_err(tg_err_to_status)?;
                    if let Some(ref store) = svc.meta_store {
                        let _ = store.set_watermark(&spec.name, next_seq, None);
                    }
                    let _ = svc.space_mgr.enforce_memory_budget(Some(&spec.name));
                    return svc
                        .space_mgr
                        .space_info(&spec.name)
                        .map_err(tg_err_to_status);
                }

                let opts = ArrowEdgeOpts {
                    src_col: src_col.to_string(),
                    dst_col: dst_col.to_string(),
                    weight_col: spec.weight_col.or_else(|| {
                        batches.first().and_then(|b| {
                            b.schema()
                                .index_of("weight")
                                .ok()
                                .map(|_| "weight".to_string())
                        })
                    }),
                    timestamp_col: spec.timestamp_col.or_else(|| {
                        batches.first().and_then(|b| {
                            b.schema()
                                .index_of("timestamp_ms")
                                .ok()
                                .map(|_| "timestamp_ms".to_string())
                        })
                    }),
                    edge_type_col: spec.edge_type_col.or_else(|| {
                        batches.first().and_then(|b| {
                            b.schema()
                                .index_of("edge_type")
                                .ok()
                                .map(|_| "edge_type".to_string())
                        })
                    }),
                    edge_seq_id_col: spec.edge_seq_id_col.or_else(|| {
                        batches.first().and_then(|b| {
                            b.schema()
                                .index_of("edge_seq_id")
                                .ok()
                                .map(|_| "edge_seq_id".to_string())
                        })
                    }),
                    directed: spec.directed,
                    num_nodes_hint: spec.num_nodes_hint,
                    retain_extra_properties: true,
                };
                let g = import_arrow(&batches, &opts).map_err(tg_err_to_status)?;
                let csr = g.as_csr().map_err(tg_err_to_status)?.clone();
                svc.space_mgr
                    .mount_space(&spec.name, csr, spec.seq_id.unwrap_or(0), None, None)
                    .map_err(tg_err_to_status)
            },
        )
        .await
        .map_err(|e| Status::internal(format!("DoPut worker panicked: {}", e)))??;

        let payload =
            serde_json::to_vec(&space_info).map_err(|e| Status::internal(e.to_string()))?;
        let res = PutResult {
            app_metadata: Bytes::from(payload),
        };
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(res)
        }))))
    }

    async fn do_exchange(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoExchangeStream>, Status> {
        self.auth.authorize_worker_exchange(&request)?;
        let mut inbound = request.into_inner();
        let state = Arc::clone(&self.worker_state);
        let (tx, mut rx) = tokio_mpsc::channel::<std::result::Result<FlightData, Status>>(
            WORKER_EXCHANGE_CHANNEL_CAP,
        );

        tokio::spawn(async move {
            while let Some(frame_res) = inbound.message().await.transpose() {
                let frame = match frame_res {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        break;
                    }
                };
                let (op_code, job_id) = match decode_exchange_meta(&frame.app_metadata) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = tx.send(Err(Status::invalid_argument(e.to_string()))).await;
                        break;
                    }
                };
                let payload = frame.data_body;
                let st = Arc::clone(&state);
                let (status_code, resp_bytes) = if op_code == 1 {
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
                if tx.send(Ok(out_frame)).await.is_err() {
                    break;
                }
            }
        });

        let out_stream = futures_util::stream::unfold(
            std::mem::replace(&mut rx, tokio_mpsc::channel(1).1),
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
        let principal_opt = self.auth.authorize_ping(&request)?;
        let action = request.into_inner();
        let svc = self.clone();

        let body_bytes =
            tokio::task::spawn_blocking(move || -> std::result::Result<Vec<u8>, Status> {
                match action.r#type.as_str() {
                    "ping" => {
                        let space_names: Vec<String> = match principal_opt {
                            Some(ref p) => svc
                                .space_mgr
                                .list_spaces()
                                .map(|v| {
                                    v.into_iter()
                                        .filter(|s| p.allows_space(&s.space_id))
                                        .map(|s| s.space_id)
                                        .collect()
                                })
                                .unwrap_or_default(),
                            None => Vec::new(),
                        };
                        let resp = serde_json::json!({
                            "status": "ok",
                            "version": env!("CARGO_PKG_VERSION"),
                            "engine": svc.default_engine.as_str(),
                            "spaces": space_names,
                            "has_postgres": has_postgres_backend(),
                            "has_redb": has_redb_backend(),
                            "has_object_store": has_object_store_backend(),
                            "has_meta_store": svc.meta_store.is_some(),
                        });
                        serde_json::to_vec(&resp).map_err(|e| Status::internal(e.to_string()))
                    }
                    other => Err(Status::unimplemented(format!(
                        "Flight DoAction '{}' is not supported; use strongly-typed TideGraphService gRPC on the same port",
                        other
                    ))),
                }
            })
            .await
            .map_err(|e| Status::internal(format!("action worker panicked: {}", e)))??;

        let out = FlightActionResult {
            body: Bytes::from(body_bytes),
        };
        Ok(Response::new(Box::pin(futures_util::stream::once(async {
            Ok(out)
        }))))
    }

    async fn list_actions(
        &self,
        request: Request<Empty>,
    ) -> std::result::Result<Response<Self::ListActionsStream>, Status> {
        let _ = self.auth.authorize_ping(&request)?;
        let actions = vec![Ok(ActionType {
            r#type: "ping".into(),
            description:
                "Return server version, active engine, capabilities, and mounted space IDs".into(),
        })];
        Ok(Response::new(Box::pin(futures_util::stream::iter(actions))))
    }
}

/// Handle to a background Arrow Flight server spawned for embedding or integration tests.
pub struct FlightServerHandle {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl FlightServerHandle {
    /// Bound `host:port` socket address (useful when binding `127.0.0.1:0`).
    #[inline]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Gracefully stop the background Flight server thread.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }
}

impl Drop for FlightServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Spawn a non-blocking single-port server co-hosting `TideGraphService` gRPC,
/// `Apache Arrow Flight` (`FlightService` + distributed worker `DoExchange`),
/// and HTTP `/readyz` & `/healthz` readiness probes on `listen_addr` (supports `"127.0.0.1:0"`).
pub fn start_flight_server(
    listen_addr: &str,
    service: TideGraphFlightService,
) -> Result<FlightServerHandle> {
    let std_listener = std::net::TcpListener::bind(listen_addr)?;
    std_listener.set_nonblocking(true)?;
    let local_addr = std_listener.local_addr()?;
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let join_handle = std::thread::spawn(move || {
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
            let engine_name = service.default_engine.as_str().to_string();
            let probe_layer = HealthProbeLayer {
                engine_name,
                space_mgr: Arc::clone(service.space_manager()),
                auth: Arc::clone(service.auth_manager()),
                worker_state: Arc::clone(service.worker_state()),
            };
            let space_mgr_idle = Arc::clone(service.space_manager());
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(std::time::Duration::from_secs(30));
                ticker.tick().await;
                loop {
                    ticker.tick().await;
                    let _ = space_mgr_idle.evict_idle_spaces();
                }
            });

            let grpc_svc = TideGraphServiceServer::new(service.grpc_service())
                .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
            let flight_svc = FlightServiceServer::new(service)
                .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
                .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
            let server_fut = Server::builder()
                .tcp_nodelay(true)
                .accept_http1(true)
                .layer(probe_layer)
                .add_service(grpc_svc)
                .add_service(flight_svc)
                .serve_with_incoming(incoming);
            tokio::select! {
                _ = server_fut => {}
                _ = shutdown_rx => {}
            }
        });
    });

    Ok(FlightServerHandle {
        addr: local_addr,
        shutdown_tx: Some(shutdown_tx),
        join_handle: Some(join_handle),
    })
}

/// Serve co-hosted `TideGraphService` gRPC + `Apache Arrow Flight` + `/readyz` blocking until terminated.
pub fn serve_flight_blocking(listen_addr: &str, service: TideGraphFlightService) -> Result<()> {
    let std_listener = std::net::TcpListener::bind(listen_addr)?;
    std_listener.set_nonblocking(true)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| Error::Io(std::io::Error::other(format!("tokio runtime error: {}", e))))?;

    rt.block_on(async move {
        let listener = TcpListener::from_std(std_listener)?;
        let incoming = futures_util::stream::unfold(listener, |l| async move {
            let res = l.accept().await.map(|(stream, _)| {
                let _ = stream.set_nodelay(true);
                stream
            });
            Some((res, l))
        });
        let engine_name = service.default_engine.as_str().to_string();
        let probe_layer = HealthProbeLayer {
            engine_name,
            space_mgr: Arc::clone(service.space_manager()),
            auth: Arc::clone(service.auth_manager()),
            worker_state: Arc::clone(service.worker_state()),
        };
        let space_mgr_idle = Arc::clone(service.space_manager());
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_secs(30));
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let _ = space_mgr_idle.evict_idle_spaces();
            }
        });

        let grpc_svc = TideGraphServiceServer::new(service.grpc_service())
            .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
            .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
        let flight_svc = FlightServiceServer::new(service)
            .max_decoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES)
            .max_encoding_message_size(MAX_FLIGHT_WORKER_MSG_BYTES);
        Server::builder()
            .tcp_nodelay(true)
            .accept_http1(true)
            .layer(probe_layer)
            .add_service(grpc_svc)
            .add_service(flight_svc)
            .serve_with_incoming_shutdown(incoming, shutdown_signal())
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("Flight gRPC error: {}", e))))
    })
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        match sigterm.as_mut() {
            Some(term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            None => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

struct FixedJsonBody(Option<Bytes>);

impl HttpBody for FixedJsonBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<HttpFrame<Self::Data>, Self::Error>>> {
        Poll::Ready(self.0.take().map(|b| Ok(HttpFrame::data(b))))
    }

    fn is_end_stream(&self) -> bool {
        self.0.is_none()
    }
}

#[derive(Clone)]
struct HealthProbeLayer {
    engine_name: String,
    space_mgr: Arc<SpaceManager>,
    auth: Arc<AuthManager>,
    worker_state: Arc<WorkerState>,
}

impl<S> Layer<S> for HealthProbeLayer {
    type Service = HealthProbeService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        HealthProbeService {
            inner,
            engine_name: self.engine_name.clone(),
            space_mgr: Arc::clone(&self.space_mgr),
            auth: Arc::clone(&self.auth),
            worker_state: Arc::clone(&self.worker_state),
        }
    }
}

#[derive(Clone)]
struct HealthProbeService<S> {
    inner: S,
    engine_name: String,
    space_mgr: Arc<SpaceManager>,
    auth: Arc<AuthManager>,
    worker_state: Arc<WorkerState>,
}

fn render_prometheus_metrics(
    engine_name: &str,
    space_mgr: &SpaceManager,
    auth: &AuthManager,
    worker_state: &WorkerState,
) -> String {
    let spaces = space_mgr.list_spaces().unwrap_or_default();
    let mut resident = 0_usize;
    let mut hibernated = 0_usize;
    let mut disk_scanned = 0_usize;
    let mut total_nodes = 0_u64;
    let mut total_edges = 0_u64;
    let mut resident_bytes = 0_usize;
    for s in &spaces {
        total_nodes = total_nodes.saturating_add(s.num_nodes as u64);
        total_edges = total_edges.saturating_add(s.num_edges as u64);
        resident_bytes = resident_bytes.saturating_add(s.resident_bytes);
        if s.disk_scanned {
            disk_scanned += 1;
        } else if s.hibernated {
            hibernated += 1;
        } else {
            resident += 1;
        }
    }
    let max_bytes = space_mgr.max_resident_bytes().unwrap_or(0);
    let wstats = worker_state.stats();
    format!(
        "# HELP tidegraph_info Static daemon version and default compute engine.\n\
         # TYPE tidegraph_info gauge\n\
         tidegraph_info{{version=\"{ver}\",engine=\"{eng}\",auth=\"{auth_mode}\"}} 1\n\
         # HELP tidegraph_spaces_total Number of mounted graph spaces by residency state.\n\
         # TYPE tidegraph_spaces_total gauge\n\
         tidegraph_spaces_total{{state=\"resident\"}} {resident}\n\
         tidegraph_spaces_total{{state=\"hibernated\"}} {hibernated}\n\
         tidegraph_spaces_total{{state=\"disk_scanned\"}} {disk_scanned}\n\
         # HELP tidegraph_resident_memory_bytes Estimated heap bytes occupied by resident CSR spaces.\n\
         # TYPE tidegraph_resident_memory_bytes gauge\n\
         tidegraph_resident_memory_bytes {resident_bytes}\n\
         # HELP tidegraph_max_resident_memory_bytes Configured byte budget before automatic LRU mmap hibernation (0 = unlimited).\n\
         # TYPE tidegraph_max_resident_memory_bytes gauge\n\
         tidegraph_max_resident_memory_bytes {max_bytes}\n\
         # HELP tidegraph_space_nodes_total Total vertices across all mounted spaces.\n\
         # TYPE tidegraph_space_nodes_total gauge\n\
         tidegraph_space_nodes_total {total_nodes}\n\
         # HELP tidegraph_space_edges_total Total edges across all mounted spaces.\n\
         # TYPE tidegraph_space_edges_total gauge\n\
         tidegraph_space_edges_total {total_edges}\n\
         # HELP tidegraph_scoped_tokens_active Number of active scoped tg_... API tokens.\n\
         # TYPE tidegraph_scoped_tokens_active gauge\n\
         tidegraph_scoped_tokens_active {toks}\n\
         # HELP tidegraph_rpc_requests_total Cumulative RPC authorization checks evaluated.\n\
         # TYPE tidegraph_rpc_requests_total counter\n\
         tidegraph_rpc_requests_total {reqs}\n\
         # HELP tidegraph_rpc_auth_denied_total Cumulative unauthenticated or permission-denied RPC rejections.\n\
         # TYPE tidegraph_rpc_auth_denied_total counter\n\
         tidegraph_rpc_auth_denied_total {denied}\n\
         # HELP tidegraph_worker_tx_bytes_total Cumulative distributed worker DoExchange bytes sent.\n\
         # TYPE tidegraph_worker_tx_bytes_total counter\n\
         tidegraph_worker_tx_bytes_total {tx}\n\
         # HELP tidegraph_worker_rx_bytes_total Cumulative distributed worker DoExchange bytes received.\n\
         # TYPE tidegraph_worker_rx_bytes_total counter\n\
         tidegraph_worker_rx_bytes_total {rx}\n\
         # HELP tidegraph_worker_messages_total Cumulative distributed worker DoExchange frames handled.\n\
         # TYPE tidegraph_worker_messages_total counter\n\
         tidegraph_worker_messages_total {msgs}\n",
        ver = env!("CARGO_PKG_VERSION"),
        eng = engine_name,
        auth_mode = auth.mode_summary(),
        toks = auth.num_scoped_tokens(),
        reqs = auth.rpc_requests_total(),
        denied = auth.rpc_auth_denied_total(),
        tx = wstats.tx_bytes,
        rx = wstats.rx_bytes,
        msgs = wstats.messages_sent,
    )
}

impl<S, ReqBody> Service<http::Request<ReqBody>> for HealthProbeService<S>
where
    S: Service<http::Request<ReqBody>, Response = http::Response<BoxBody>> + Clone + Send + 'static,
    S::Future: Send + 'static,
    ReqBody: Send + 'static,
{
    type Response = http::Response<BoxBody>;
    type Error = S::Error;
    type Future =
        Pin<Box<dyn Future<Output = std::result::Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: http::Request<ReqBody>) -> Self::Future {
        let path = req.uri().path();
        if path == "/readyz" || path == "/healthz" {
            let space_count = self.space_mgr.list_spaces().map(|v| v.len()).unwrap_or(0);
            let body_json = format!(
                "{{\"status\":\"ok\",\"service\":\"tidegraphd\",\"version\":\"{}\",\"engine\":\"{}\",\"auth\":\"{}\",\"spaces\":{}}}",
                env!("CARGO_PKG_VERSION"),
                self.engine_name,
                self.auth.mode_summary(),
                space_count,
            );
            let boxed =
                tonic::body::boxed(FixedJsonBody(Some(Bytes::from(body_json.into_bytes()))));
            let mut resp = http::Response::new(boxed);
            *resp.status_mut() = http::StatusCode::OK;
            resp.headers_mut().insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("application/json"),
            );
            return Box::pin(async move { Ok(resp) });
        }
        if path == "/metrics" {
            let body_txt = render_prometheus_metrics(
                &self.engine_name,
                &self.space_mgr,
                &self.auth,
                &self.worker_state,
            );
            let boxed = tonic::body::boxed(FixedJsonBody(Some(Bytes::from(body_txt.into_bytes()))));
            let mut resp = http::Response::new(boxed);
            *resp.status_mut() = http::StatusCode::OK;
            resp.headers_mut().insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
            );
            return Box::pin(async move { Ok(resp) });
        }
        let fut = self.inner.call(req);
        Box::pin(fut)
    }
}
