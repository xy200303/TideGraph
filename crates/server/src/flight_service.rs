//! Standard `Apache Arrow Flight` (gRPC / HTTP2) service for `tidegraphd` (`--features flight`).
//!
//! Exposes zero-copy Arrow `RecordBatch` edge upload (`DoPut`), Arrow `RecordBatch` analytics
//! & `RoaringBitmap`-masked retrieval (`DoGet` / `GetFlightInfo`), and JSON control actions
//! (`DoAction`: `ping`, `list_graphs`, `load_graph`, `mutate_delta`, `drop_graph`, `intern_nodes`).
//! Compatible out of the box with Go `github.com/apache/arrow-go/v18/arrow/flight` (`CGO_ENABLED=0`),
//! Python `pyarrow.flight`, and C++/Java Flight clients, as well as persistent inter-worker
//! `DoExchange` superstep streaming across `tg-distributed` peer nodes.

#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};

use arrow_array::{
    ArrayRef, Float32Array, Int64Array, RecordBatch, StringArray, UInt16Array, UInt32Array,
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
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::{mpsc as tokio_mpsc, oneshot};
use tonic::body::BoxBody;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};
use tower::{Layer, Service};

use tg_core::{
    ArrowEdgeOpts, CsvEdgeOpts, DeltaEdgeRecord, Error, LocalMetaStore, PgEdgeOpts, Result,
    SpaceManager,
};
use tg_distributed::{
    MAX_FLIGHT_WORKER_MSG_BYTES, RESP_ERR, WorkerState, decode_exchange_meta, encode_exchange_meta,
};
use tg_runtime::{
    Engine, Graph, PropagateSpec, ensure_builtin_backends, has_object_store_backend,
    has_postgres_backend, has_redb_backend, import_arrow, import_csv_with, import_edges,
    import_graphar, import_ipc_mmap, import_pg_with, scan_csv_with, scan_graphar, scan_ipc,
    scan_pg_with,
};

use crate::grpc_service::{TideGraphGrpcService, TideGraphServiceServer};

type BoxFlightStream<T> = Pin<Box<dyn Stream<Item = std::result::Result<T, Status>> + Send>>;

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

/// Summary metadata describing a named [`Graph`] hosted inside [`TideGraphFlightService`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostedGraphSummary {
    pub name: String,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub directed: bool,
    pub disk_scanned: bool,
    pub pending_delta_edges: usize,
}

impl HostedGraphSummary {
    fn from_graph(name: &str, g: &Graph) -> Self {
        Self {
            name: name.to_string(),
            num_nodes: g.num_nodes(),
            num_edges: g.num_edges(),
            directed: g.is_directed(),
            disk_scanned: g.is_disk_scanned(),
            pending_delta_edges: g.pending_delta_edges(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct LoadGraphReq {
    name: String,
    format: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    dsn: Option<String>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default = "default_true")]
    directed: bool,
    #[serde(default = "default_true")]
    has_header: bool,
    #[serde(default)]
    src_col: Option<String>,
    #[serde(default)]
    dst_col: Option<String>,
    #[serde(default)]
    weight_col: Option<String>,
    #[serde(default)]
    cache_dir: Option<String>,
    #[serde(default)]
    chunk_nodes: Option<usize>,
    #[serde(default)]
    num_nodes_hint: Option<usize>,
    #[serde(default)]
    direct_node_ids: bool,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    edges: Vec<(u32, u32, f32)>,
    #[serde(default)]
    replay_meta_delta: bool,
}

#[derive(Debug, Deserialize)]
struct MutateDeltaReq {
    name: String,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    add_edges: Vec<(u32, u32, f32)>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    remove_edges: Vec<(u32, u32)>,
    #[serde(default)]
    seq_id: Option<i64>,
    #[serde(default)]
    compact: bool,
    #[serde(default)]
    compact_to_ipc: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DropGraphReq {
    name: String,
}

#[derive(Debug, Deserialize)]
struct InternNodesReq {
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    keys: Vec<String>,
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
    nodes: Vec<u32>,
    #[serde(default)]
    source: Option<u32>,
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
/// and distributed peer [`WorkerState`].
#[derive(Clone)]
pub struct TideGraphFlightService {
    graphs: Arc<RwLock<BTreeMap<String, Arc<RwLock<Graph>>>>>,
    space_mgr: Arc<SpaceManager>,
    worker_state: Arc<WorkerState>,
    meta_store: Option<LocalMetaStore>,
    default_engine: Engine,
    auth_token: Option<String>,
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
        ensure_builtin_backends();
        let clean_token = auth_token.filter(|s| !s.is_empty());
        let space_mgr = Arc::new(SpaceManager::new(
            cache_dir,
            meta_store.clone(),
            max_resident_spaces,
            idle_ttl_ms,
        ));
        let worker_state = Arc::new(WorkerState::new(
            default_engine.clone(),
            clean_token.clone(),
        ));
        Self {
            graphs: Arc::new(RwLock::new(BTreeMap::new())),
            space_mgr,
            worker_state,
            meta_store,
            default_engine,
            auth_token: clean_token,
        }
    }

    /// Borrow the multi-tenant [`SpaceManager`].
    pub fn space_manager(&self) -> &Arc<SpaceManager> {
        &self.space_mgr
    }

    /// Borrow the distributed peer [`WorkerState`].
    pub fn worker_state(&self) -> &Arc<WorkerState> {
        &self.worker_state
    }

    /// Construct the companion strongly-typed [`TideGraphGrpcService`] sharing this service's [`SpaceManager`].
    pub fn grpc_service(&self) -> TideGraphGrpcService {
        let graphs_map = Arc::clone(&self.graphs);
        TideGraphGrpcService::new(
            Arc::clone(&self.space_mgr),
            self.default_engine.clone(),
            self.auth_token.clone(),
        )
        .with_hosted_graphs_provider(move || {
            graphs_map
                .read()
                .map(|g| g.keys().cloned().collect())
                .unwrap_or_default()
        })
    }

    /// Pre-register an in-memory or disk-scanned [`Graph`] under `name` (also mounting in `SpaceManager` if in-memory).
    pub fn insert_graph(&self, name: impl Into<String>, graph: Graph) -> Result<()> {
        let key = name.into();
        if let Ok(csr) = graph.as_csr() {
            let _ = self.space_mgr.mount_space(&key, csr.clone(), 0, None, None);
        }
        let mut guard = self
            .graphs
            .write()
            .map_err(|_| Error::Internal("Flight graph registry lock poisoned".into()))?;
        guard.insert(key, Arc::new(RwLock::new(graph)));
        Ok(())
    }

    fn verify_auth<T>(&self, req: &Request<T>) -> std::result::Result<(), Status> {
        let Some(ref expected) = self.auth_token else {
            return Ok(());
        };
        if let Some(val) = req.metadata().get("x-tidegraph-token")
            && val.to_str().ok() == Some(expected.as_str())
        {
            return Ok(());
        }
        if let Some(val) = req.metadata().get("authorization")
            && let Ok(raw) = val.to_str()
        {
            let token = raw
                .strip_prefix("Bearer ")
                .or_else(|| raw.strip_prefix("bearer "))
                .unwrap_or(raw);
            if token == expected {
                return Ok(());
            }
        }
        Err(Status::unauthenticated(
            "missing or invalid TideGraph bearer token",
        ))
    }

    fn get_graph_arc(&self, name: &str) -> std::result::Result<Arc<RwLock<Graph>>, Status> {
        let guard = self
            .graphs
            .read()
            .map_err(|_| Status::internal("Flight graph registry lock poisoned"))?;
        guard
            .get(name)
            .cloned()
            .ok_or_else(|| Status::not_found(format!("hosted graph '{}' not found", name)))
    }

    fn resolve_ticket_engine(&self, raw: Option<&str>) -> std::result::Result<Engine, Status> {
        match raw {
            Some(s) if !s.trim().is_empty() => Engine::parse_str(s).map_err(tg_err_to_status),
            _ => Ok(self.default_engine.clone()),
        }
    }

    fn handle_load_graph(
        &self,
        req: LoadGraphReq,
    ) -> std::result::Result<HostedGraphSummary, Status> {
        let name = req.name.trim().to_string();
        if name.is_empty() {
            return Err(Status::invalid_argument("graph 'name' must not be empty"));
        }
        let chunk_nodes = req.chunk_nodes.unwrap_or(250_000).max(1);
        let mut g =
            match req.format.as_str() {
                "edges" => import_edges(req.num_nodes_hint, &req.edges, req.directed)
                    .map_err(tg_err_to_status)?,
                "csv" => {
                    let p = req
                        .path
                        .as_deref()
                        .ok_or_else(|| Status::invalid_argument("format 'csv' requires 'path'"))?;
                    let opts = CsvEdgeOpts {
                        has_header: req.has_header,
                        directed: req.directed,
                        src_col: req.src_col,
                        dst_col: req.dst_col,
                        weight_col: req.weight_col,
                        ..CsvEdgeOpts::default()
                    };
                    import_csv_with(Path::new(p), &opts).map_err(tg_err_to_status)?
                }
                "scan_csv" => {
                    let p = req.path.as_deref().ok_or_else(|| {
                        Status::invalid_argument("format 'scan_csv' requires 'path'")
                    })?;
                    let opts = CsvEdgeOpts {
                        has_header: req.has_header,
                        directed: req.directed,
                        src_col: req.src_col,
                        dst_col: req.dst_col,
                        weight_col: req.weight_col,
                        chunk_nodes,
                        cache_dir: req.cache_dir.map(PathBuf::from),
                        ..CsvEdgeOpts::default()
                    };
                    scan_csv_with(Path::new(p), &opts).map_err(tg_err_to_status)?
                }
                "graphar" => {
                    let p = req.path.as_deref().ok_or_else(|| {
                        Status::invalid_argument("format 'graphar' requires 'path'")
                    })?;
                    import_graphar(Path::new(p)).map_err(tg_err_to_status)?
                }
                "scan_graphar" => {
                    let p = req.path.as_deref().ok_or_else(|| {
                        Status::invalid_argument("format 'scan_graphar' requires 'path'")
                    })?;
                    scan_graphar(Path::new(p)).map_err(tg_err_to_status)?
                }
                "ipc" => {
                    let p = req
                        .path
                        .as_deref()
                        .ok_or_else(|| Status::invalid_argument("format 'ipc' requires 'path'"))?;
                    import_ipc_mmap(Path::new(p)).map_err(tg_err_to_status)?
                }
                "scan_ipc" => {
                    let p = req.path.as_deref().ok_or_else(|| {
                        Status::invalid_argument("format 'scan_ipc' requires 'path'")
                    })?;
                    scan_ipc(Path::new(p), chunk_nodes).map_err(tg_err_to_status)?
                }
                "pg" => {
                    let dsn = req
                        .dsn
                        .as_deref()
                        .ok_or_else(|| Status::invalid_argument("format 'pg' requires 'dsn'"))?;
                    let query = req
                        .query
                        .as_deref()
                        .ok_or_else(|| Status::invalid_argument("format 'pg' requires 'query'"))?;
                    let opts = PgEdgeOpts::new()
                        .with_directed(req.directed)
                        .with_direct_node_ids(req.direct_node_ids)
                        .with_num_nodes_hint(req.num_nodes_hint);
                    import_pg_with(dsn, query, &opts).map_err(tg_err_to_status)?
                }
                "scan_pg" => {
                    let dsn = req.dsn.as_deref().ok_or_else(|| {
                        Status::invalid_argument("format 'scan_pg' requires 'dsn'")
                    })?;
                    let query = req.query.as_deref().ok_or_else(|| {
                        Status::invalid_argument("format 'scan_pg' requires 'query'")
                    })?;
                    let mut opts = PgEdgeOpts::new()
                        .with_directed(req.directed)
                        .with_direct_node_ids(req.direct_node_ids)
                        .with_num_nodes_hint(req.num_nodes_hint)
                        .with_chunk_nodes(req.chunk_nodes.unwrap_or(65_536).max(1));
                    if let Some(dir) = req.cache_dir {
                        opts = opts.with_cache_dir(dir);
                    }
                    scan_pg_with(dsn, query, &opts).map_err(tg_err_to_status)?
                }
                other => {
                    return Err(Status::invalid_argument(format!(
                        "unsupported load_graph format '{}'",
                        other
                    )));
                }
            };

        if req.replay_meta_delta
            && let Some(ref store) = self.meta_store
        {
            g.apply_meta_delta(store, &name).map_err(tg_err_to_status)?;
        }

        let summary = HostedGraphSummary::from_graph(&name, &g);
        if let Ok(csr) = g.as_csr() {
            let _ = self
                .space_mgr
                .mount_space(&name, csr.clone(), 0, None, None);
        }
        let mut guard = self
            .graphs
            .write()
            .map_err(|_| Status::internal("Flight graph registry lock poisoned"))?;
        guard.insert(name, Arc::new(RwLock::new(g)));
        Ok(summary)
    }

    fn handle_mutate_delta(
        &self,
        req: MutateDeltaReq,
    ) -> std::result::Result<HostedGraphSummary, Status> {
        let g_arc = self.get_graph_arc(&req.name)?;
        let mut g = g_arc
            .write()
            .map_err(|_| Status::internal("graph write lock poisoned"))?;

        if let Some(seq_id) = req.seq_id
            && let Some(ref store) = self.meta_store
        {
            store
                .append_delta(&req.name, seq_id, &req.add_edges, &req.remove_edges)
                .map_err(tg_err_to_status)?;
        }

        if !req.add_edges.is_empty() {
            g.add_edges(&req.add_edges).map_err(tg_err_to_status)?;
        }
        if !req.remove_edges.is_empty() {
            g.remove_edges(&req.remove_edges)
                .map_err(tg_err_to_status)?;
        }
        if let Some(ref ipc_path) = req.compact_to_ipc {
            g.compact_to_ipc(Path::new(ipc_path))
                .map_err(tg_err_to_status)?;
            if let (Some(seq_id), Some(store)) = (req.seq_id, self.meta_store.as_ref()) {
                store
                    .set_watermark(&req.name, seq_id, Some(ipc_path.as_str()))
                    .map_err(tg_err_to_status)?;
                let _ = store
                    .clear_delta_up_to(&req.name, seq_id)
                    .map_err(tg_err_to_status)?;
            }
        }
        if req.compact {
            g.compact().map_err(tg_err_to_status)?;
        }

        Ok(HostedGraphSummary::from_graph(&req.name, &g))
    }

    fn execute_query_batch(&self, ticket: QueryTicket) -> std::result::Result<RecordBatch, Status> {
        let engine = self.resolve_ticket_engine(ticket.engine.as_deref())?;
        let mask_opt = ticket.resolve_roaring_mask()?;

        // 1. Always prioritize `SpaceManager` when `ticket.graph` is a mounted multi-tenant space
        //    so live `ApplyDelta` mutations and `min_required_seq` Read-Your-Writes checks apply:
        if self.space_mgr.space_info(&ticket.graph).is_ok() {
            let snap = self
                .space_mgr
                .load_snapshot_at_least(&ticket.graph, ticket.min_required_seq)
                .map_err(crate::grpc_service::tg_err_to_grpc_status)?;
            let csr_arc = snap
                .materialize_csr_arc()
                .map_err(crate::grpc_service::tg_err_to_grpc_status)?;
            let temp_g = Graph::from_csr_arc(csr_arc);
            let batch = Self::run_query_on_graph(&temp_g, &ticket, engine, mask_opt.as_deref())?;
            return self.maybe_attach_external_ids(
                batch,
                &ticket.graph,
                ticket.include_external_id,
            );
        }

        // 2. Fallback to standalone hosted graphs (`DoAction("load_graph")` / `DoPut`, including `DiskScanned`):
        let hosted_opt = {
            let guard = self
                .graphs
                .read()
                .map_err(|_| Status::internal("Flight graph registry lock poisoned"))?;
            guard.get(&ticket.graph).cloned()
        };
        let g_arc = hosted_opt.ok_or_else(|| {
            Status::not_found(format!(
                "hosted graph or space '{}' not found",
                ticket.graph
            ))
        })?;
        if ticket.min_required_seq > 0
            && let Some(ref store) = self.meta_store
        {
            let applied = store
                .get_watermark(&ticket.graph)
                .map_err(tg_err_to_status)?
                .map_or(0, |w| w.last_seq_id);
            if applied < ticket.min_required_seq {
                return Err(Status::failed_precondition(format!(
                    "stale watermark on graph '{}': applied_seq ({}) < min_required_seq ({})",
                    ticket.graph, applied, ticket.min_required_seq
                )));
            }
        }
        let g = g_arc
            .read()
            .map_err(|_| Status::internal("graph read lock poisoned"))?;
        let batch = Self::run_query_on_graph(&g, &ticket, engine, mask_opt.as_deref())?;
        let names_fallback = if ticket.include_external_id {
            g.load_node_names().ok().flatten()
        } else {
            None
        };
        drop(g);
        self.maybe_attach_external_ids_with_fallback(
            batch,
            &ticket.graph,
            ticket.include_external_id,
            names_fallback.as_deref(),
        )
    }

    fn maybe_attach_external_ids(
        &self,
        batch: RecordBatch,
        space_or_graph: &str,
        include_external_id: bool,
    ) -> std::result::Result<RecordBatch, Status> {
        self.maybe_attach_external_ids_with_fallback(
            batch,
            space_or_graph,
            include_external_id,
            None,
        )
    }

    fn maybe_attach_external_ids_with_fallback(
        &self,
        batch: RecordBatch,
        space_or_graph: &str,
        include_external_id: bool,
        names_fallback: Option<&[String]>,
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
        let keys: Vec<String> =
            if let Ok(resolved) = self.space_mgr.resolve_space_nodes(space_or_graph, ids) {
                resolved
            } else if let Some(ns) = names_fallback {
                ids.iter()
                    .map(|&id| ns.get(id as usize).cloned().unwrap_or_default())
                    .collect()
            } else if let Some(ref store) = self.meta_store {
                ids.iter()
                    .map(|&id| store.lookup_key(id).ok().flatten().unwrap_or_default())
                    .collect()
            } else {
                ids.iter().map(u32::to_string).collect()
            };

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

    if need_auto_init {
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
            && let Ok(Some(names)) = g.load_node_names()
        {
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

        for uid in seed_ids {
            let u = uid as usize;
            if u < n {
                let base = u * channels;
                init_state[base..(base + channels)].copy_from_slice(&seed_vec);
            }
        }

        let init_json: Vec<serde_json::Value> = init_state
            .into_iter()
            .map(|f| serde_json::Value::from(f as f64))
            .collect();
        obj.insert(
            "init_state".to_string(),
            serde_json::Value::Array(init_json),
        );
    }

    let mut spec: PropagateSpec = serde_json::from_value(spec_val)
        .map_err(|e| Status::invalid_argument(format!("invalid PropagateSpec: {}", e)))?;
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

type ExtractedDeltaPair = (Vec<(u32, u32, f32)>, Vec<DeltaEdgeRecord>);

fn extract_delta_records_from_batches(
    batches: &[RecordBatch],
    src_col: &str,
    dst_col: &str,
    weight_col: Option<&str>,
    default_seq_id: i64,
) -> std::result::Result<ExtractedDeltaPair, Status> {
    let mut simple = Vec::new();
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

        simple.reserve(batch.num_rows());
        records.reserve(batch.num_rows());
        for i in 0..batch.num_rows() {
            let u = src_arr.value(i);
            let v = dst_arr.value(i);
            let w = wt_arr.map_or(1.0_f32, |arr| arr.value(i));
            simple.push((u, v, w));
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
    Ok((simple, records))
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
        self.verify_auth(&request)?;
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
        self.verify_auth(&request)?;
        let summaries: Vec<HostedGraphSummary> = {
            let guard = self
                .graphs
                .read()
                .map_err(|_| Status::internal("Flight graph registry lock poisoned"))?;
            let mut list = Vec::with_capacity(guard.len());
            for (name, g_arc) in guard.iter() {
                let g = g_arc
                    .read()
                    .map_err(|_| Status::internal("graph read lock poisoned"))?;
                list.push(HostedGraphSummary::from_graph(name, &g));
            }
            list
        };

        let infos: Vec<std::result::Result<FlightInfo, Status>> = summaries
            .into_iter()
            .map(|s| {
                let ticket_json = serde_json::json!({
                    "graph": s.name,
                    "op": "degrees",
                })
                .to_string();
                Ok(FlightInfo::new()
                    .with_descriptor(FlightDescriptor::new_path(vec![s.name]))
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
        self.verify_auth(&request)?;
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
        let n = if let Ok(info) = self.space_mgr.space_info(&parsed.graph) {
            info.num_nodes
        } else {
            let g_arc = self.get_graph_arc(&parsed.graph)?;
            let n_val = g_arc
                .read()
                .map_err(|_| Status::internal("graph read lock poisoned"))?
                .num_nodes();
            drop(g_arc);
            n_val
        };

        let info = FlightInfo::new()
            .with_descriptor(desc)
            .with_total_records(n as i64)
            .with_endpoint(FlightEndpoint::new().with_ticket(Ticket::new(ticket_bytes)));
        Ok(Response::new(info))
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
        Err(Status::unimplemented("use DoGet or GetFlightInfo"))
    }

    async fn do_get(
        &self,
        request: Request<Ticket>,
    ) -> std::result::Result<Response<Self::DoGetStream>, Status> {
        self.verify_auth(&request)?;
        let raw_ticket = request.into_inner().ticket;
        let parsed: QueryTicket = serde_json::from_slice(&raw_ticket)
            .map_err(|e| Status::invalid_argument(format!("invalid Ticket JSON: {}", e)))?;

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
        self.verify_auth(&request)?;
        let mut peekable = request.into_inner().peekable();
        let first = Pin::new(&mut peekable)
            .peek()
            .await
            .ok_or_else(|| Status::invalid_argument("empty DoPut stream"))?
            .as_ref()
            .map_err(|e| Status::invalid_argument(format!("DoPut transport error: {}", e)))?;
        let spec = parse_put_spec(first.flight_descriptor.clone())?;

        let mapped = peekable.map_err(|e| FlightError::ExternalError(Box::new(e)));
        let mut reader = FlightRecordBatchStream::new_from_flight_data(mapped);
        let mut batches = Vec::new();
        while let Some(batch) =
            reader.next().await.transpose().map_err(|e| {
                Status::invalid_argument(format!("invalid Arrow Flight stream: {}", e))
            })?
        {
            batches.push(batch);
        }

        let svc = self.clone();
        let summary = tokio::task::spawn_blocking(
            move || -> std::result::Result<HostedGraphSummary, Status> {
                let src_col = spec.src_col.as_deref().unwrap_or("src");
                let dst_col = spec.dst_col.as_deref().unwrap_or("dst");
                if spec.append {
                    let (edges, records) = extract_delta_records_from_batches(
                        &batches,
                        src_col,
                        dst_col,
                        spec.weight_col.as_deref(),
                        spec.seq_id.unwrap_or(0),
                    )?;
                    if let Ok(sp) = svc.space_mgr.get_or_wake_space(&spec.name) {
                        let next_seq = spec
                            .seq_id
                            .unwrap_or_else(|| sp.applied_seq())
                            .max(sp.applied_seq());
                        let _ = sp
                            .apply_delta(next_seq, &records, &[], &[], None)
                            .map_err(tg_err_to_status)?;
                    }
                    if let Ok(existing_arc) = svc.get_graph_arc(&spec.name) {
                        let mut g = existing_arc
                            .write()
                            .map_err(|_| Status::internal("graph write lock poisoned"))?;
                        g.add_edges(&edges).map_err(tg_err_to_status)?;
                        return Ok(HostedGraphSummary::from_graph(&spec.name, &g));
                    }
                    if let Ok(info) = svc.space_mgr.space_info(&spec.name) {
                        return Ok(HostedGraphSummary {
                            name: info.space_id,
                            num_nodes: info.num_nodes,
                            num_edges: info.num_edges,
                            directed: info.directed,
                            disk_scanned: false,
                            pending_delta_edges: info.pending_delta_entries,
                        });
                    }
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
                if let Ok(csr) = g.as_csr() {
                    let _ = svc.space_mgr.mount_space(
                        &spec.name,
                        csr.clone(),
                        spec.seq_id.unwrap_or(0),
                        None,
                        None,
                    );
                }
                let summary = HostedGraphSummary::from_graph(&spec.name, &g);
                let mut guard = svc
                    .graphs
                    .write()
                    .map_err(|_| Status::internal("Flight graph registry lock poisoned"))?;
                guard.insert(spec.name, Arc::new(RwLock::new(g)));
                Ok(summary)
            },
        )
        .await
        .map_err(|e| Status::internal(format!("DoPut worker panicked: {}", e)))??;

        let payload = serde_json::to_vec(&summary).map_err(|e| Status::internal(e.to_string()))?;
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
        self.verify_auth(&request)?;
        let mut inbound = request.into_inner();
        let state = Arc::clone(&self.worker_state);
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
        self.verify_auth(&request)?;
        let action = request.into_inner();
        let svc = self.clone();

        let body_bytes =
            tokio::task::spawn_blocking(move || -> std::result::Result<Vec<u8>, Status> {
                match action.r#type.as_str() {
                    "ping" => {
                        let graph_names: Vec<String> = svc
                            .graphs
                            .read()
                            .map_err(|_| Status::internal("lock poisoned"))?
                            .keys()
                            .cloned()
                            .collect();
                        let space_names: Vec<String> = svc
                            .space_mgr
                            .list_spaces()
                            .map(|v| v.into_iter().map(|s| s.space_id).collect())
                            .unwrap_or_default();
                        let resp = serde_json::json!({
                            "status": "ok",
                            "version": env!("CARGO_PKG_VERSION"),
                            "engine": svc.default_engine.as_str(),
                            "spaces": space_names,
                            "graphs": graph_names,
                            "has_postgres": has_postgres_backend(),
                            "has_redb": has_redb_backend(),
                            "has_object_store": has_object_store_backend(),
                            "has_meta_store": svc.meta_store.is_some(),
                        });
                        serde_json::to_vec(&resp).map_err(|e| Status::internal(e.to_string()))
                    }
                    "list_graphs" => {
                        let guard = svc
                            .graphs
                            .read()
                            .map_err(|_| Status::internal("lock poisoned"))?;
                        let mut list = Vec::with_capacity(guard.len());
                        for (name, g_arc) in guard.iter() {
                            let g = g_arc
                                .read()
                                .map_err(|_| Status::internal("graph lock poisoned"))?;
                            list.push(HostedGraphSummary::from_graph(name, &g));
                        }
                        serde_json::to_vec(&list).map_err(|e| Status::internal(e.to_string()))
                    }
                    "load_graph" => {
                        let req: LoadGraphReq =
                            serde_json::from_slice(&action.body).map_err(|e| {
                                Status::invalid_argument(format!("invalid load_graph JSON: {}", e))
                            })?;
                        let summary = svc.handle_load_graph(req)?;
                        serde_json::to_vec(&summary).map_err(|e| Status::internal(e.to_string()))
                    }
                    "mutate_delta" => {
                        let req: MutateDeltaReq =
                            serde_json::from_slice(&action.body).map_err(|e| {
                                Status::invalid_argument(format!(
                                    "invalid mutate_delta JSON: {}",
                                    e
                                ))
                            })?;
                        let summary = svc.handle_mutate_delta(req)?;
                        serde_json::to_vec(&summary).map_err(|e| Status::internal(e.to_string()))
                    }
                    "drop_graph" => {
                        let req: DropGraphReq =
                            serde_json::from_slice(&action.body).map_err(|e| {
                                Status::invalid_argument(format!("invalid drop_graph JSON: {}", e))
                            })?;
                        let mut guard = svc
                            .graphs
                            .write()
                            .map_err(|_| Status::internal("lock poisoned"))?;
                        let dropped_graph = guard.remove(&req.name).is_some();
                        let dropped_space = svc.space_mgr.unmount_space(&req.name).unwrap_or(false);
                        serde_json::to_vec(&serde_json::json!({
                            "name": req.name,
                            "dropped": dropped_graph || dropped_space,
                        }))
                        .map_err(|e| Status::internal(e.to_string()))
                    }
                    "intern_nodes" => {
                        let store = svc.meta_store.as_ref().ok_or_else(|| {
                            Status::failed_precondition(
                                "tidegraphd was started without --meta-db <redb_path>",
                            )
                        })?;
                        let req: InternNodesReq =
                            serde_json::from_slice(&action.body).map_err(|e| {
                                Status::invalid_argument(format!(
                                    "invalid intern_nodes JSON: {}",
                                    e
                                ))
                            })?;
                        let refs: Vec<&str> = req.keys.iter().map(String::as_str).collect();
                        let ids = store.intern_nodes(&refs).map_err(tg_err_to_status)?;
                        serde_json::to_vec(&serde_json::json!({ "ids": ids }))
                            .map_err(|e| Status::internal(e.to_string()))
                    }
                    other => Err(Status::unimplemented(format!(
                        "unknown TideGraph Flight action '{}'",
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
        self.verify_auth(&request)?;
        let actions = vec![
            Ok(ActionType {
                r#type: "ping".into(),
                description: "Return server version, active engine, capabilities, and hosted graph names".into(),
            }),
            Ok(ActionType {
                r#type: "list_graphs".into(),
                description: "List all hosted graphs and their node/edge/delta counts".into(),
            }),
            Ok(ActionType {
                r#type: "load_graph".into(),
                description: "Load or lazy-scan a graph from CSV, GraphAr, Arrow IPC, PostgreSQL, or edges JSON".into(),
            }),
            Ok(ActionType {
                r#type: "mutate_delta".into(),
                description: "Insert/delete edges in O(1) via DeltaOverlay and optionally compact to Arrow IPC".into(),
            }),
            Ok(ActionType {
                r#type: "drop_graph".into(),
                description: "Unload a hosted graph by name".into(),
            }),
            Ok(ActionType {
                r#type: "intern_nodes".into(),
                description: "Intern external string/UUID vertex keys into dense u32 IDs via embedded redb".into(),
            }),
        ];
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
                .layer(HealthProbeLayer { engine_name })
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
            .layer(HealthProbeLayer { engine_name })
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
}

impl<S> Layer<S> for HealthProbeLayer {
    type Service = HealthProbeService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        HealthProbeService {
            inner,
            engine_name: self.engine_name.clone(),
        }
    }
}

#[derive(Clone)]
struct HealthProbeService<S> {
    inner: S,
    engine_name: String,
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
            let body_json = format!(
                "{{\"status\":\"ok\",\"service\":\"tidegraphd\",\"version\":\"{}\",\"engine\":\"{}\"}}",
                env!("CARGO_PKG_VERSION"),
                self.engine_name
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
        let fut = self.inner.call(req);
        Box::pin(fut)
    }
}
