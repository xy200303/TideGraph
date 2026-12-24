//! Standard `Apache Arrow Flight` (gRPC / HTTP2) service for `tidegraphd` (`--features flight`).
//!
//! Exposes zero-copy Arrow `RecordBatch` edge upload (`DoPut`), Arrow `RecordBatch` analytics
//! & `RoaringBitmap`-masked retrieval (`DoGet` / `GetFlightInfo`), and JSON control actions
//! (`DoAction`: `ping`, `list_graphs`, `load_graph`, `mutate_delta`, `drop_graph`, `intern_nodes`).
//! Compatible out of the box with Go `github.com/apache/arrow-go/v18/arrow/flight` (`CGO_ENABLED=0`),
//! Python `pyarrow.flight`, and C++/Java Flight clients while keeping `TGD1` internal to peer workers.

#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt32Array};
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
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};

use tg_core::{ArrowEdgeOpts, CsvEdgeOpts, Error, LocalMetaStore, PgEdgeOpts, Result};
use tg_runtime::{
    Engine, Graph, ensure_builtin_backends, has_postgres_backend, has_redb_backend, import_arrow,
    import_csv_with, import_edges, import_graphar, import_ipc_mmap, import_pg_with, scan_csv_with,
    scan_graphar, scan_ipc, scan_pg_with,
};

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
    src_col: Option<String>,
    #[serde(default)]
    dst_col: Option<String>,
    #[serde(default)]
    weight_col: Option<String>,
    #[serde(default)]
    timestamp_col: Option<String>,
    #[serde(default)]
    num_nodes_hint: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct QueryTicket {
    graph: String,
    op: String,
    #[serde(default)]
    engine: Option<String>,
    #[serde(default = "default_alpha")]
    alpha: f32,
    #[serde(default = "default_max_iters")]
    max_iters: u32,
    #[serde(default = "default_tol")]
    tol_l1: f32,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    seeds: Vec<u32>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    nodes: Vec<u32>,
    #[serde(default)]
    source: u32,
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

/// Shared state for [`TideGraphFlightService`].
#[derive(Clone)]
pub struct TideGraphFlightService {
    graphs: Arc<RwLock<BTreeMap<String, Arc<RwLock<Graph>>>>>,
    meta_store: Option<LocalMetaStore>,
    default_engine: Engine,
    auth_token: Option<String>,
}

impl TideGraphFlightService {
    /// Create a new Flight service instance with optional `LocalMetaStore` and bearer token.
    pub fn new(
        default_engine: Engine,
        meta_store: Option<LocalMetaStore>,
        auth_token: Option<String>,
    ) -> Self {
        ensure_builtin_backends();
        Self {
            graphs: Arc::new(RwLock::new(BTreeMap::new())),
            meta_store,
            default_engine,
            auth_token: auth_token.filter(|s| !s.is_empty()),
        }
    }

    /// Pre-register an in-memory or disk-scanned [`Graph`] under `name`.
    pub fn insert_graph(&self, name: impl Into<String>, graph: Graph) -> Result<()> {
        let mut guard = self
            .graphs
            .write()
            .map_err(|_| Error::Internal("Flight graph registry lock poisoned".into()))?;
        guard.insert(name.into(), Arc::new(RwLock::new(graph)));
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
        let g_arc = self.get_graph_arc(&ticket.graph)?;
        let engine = self.resolve_ticket_engine(ticket.engine.as_deref())?;
        let mask_opt = ticket.resolve_roaring_mask()?;
        let g = g_arc
            .read()
            .map_err(|_| Status::internal("graph read lock poisoned"))?;

        match ticket.op.as_str() {
            "pagerank" | "ppr" => {
                let res = if let Some(ref mask) = mask_opt {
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
                let hops = if let Some(ref mask) = mask_opt {
                    g.bfs_roaring(ticket.source, mask)
                        .map_err(tg_err_to_status)?
                } else {
                    g.bfs_on(ticket.source, engine).map_err(tg_err_to_status)?
                };
                build_u32_column_batch("hops", &hops, HashMap::new())
            }
            "leiden" => {
                let comm = if let Some(ref mask) = mask_opt {
                    g.leiden_roaring(ticket.resolution, mask)
                        .map_err(tg_err_to_status)?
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
                let comm = g
                    .louvain_on(ticket.resolution, engine)
                    .map_err(tg_err_to_status)?;
                let mut meta = HashMap::new();
                meta.insert(
                    "num_communities".to_string(),
                    comm.num_communities.to_string(),
                );
                meta.insert("modularity".to_string(), comm.modularity.to_string());
                build_u32_column_batch("community", &comm.labels, meta)
            }
            "wcc" => {
                let labels = g.wcc_on(engine).map_err(tg_err_to_status)?;
                build_u32_column_batch("component", &labels, HashMap::new())
            }
            "scc" => {
                let labels = g.scc_on(engine).map_err(tg_err_to_status)?;
                build_u32_column_batch("component", &labels, HashMap::new())
            }
            "k_core" => {
                let cores = g.k_core_on(engine).map_err(tg_err_to_status)?;
                build_u32_column_batch("core", &cores, HashMap::new())
            }
            "degrees" => {
                let degs = g.degrees().map_err(tg_err_to_status)?;
                build_u32_column_batch("degree", &degs, HashMap::new())
            }
            "subgraph" | "induced_subgraph" | "filter_nodes" => {
                let sub = match ticket.op.as_str() {
                    "subgraph" => {
                        if let Some(ref mask) = mask_opt {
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
                        let mask = mask_opt.as_deref().ok_or_else(|| {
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
                src_col: None,
                dst_col: None,
                weight_col: None,
                timestamp_col: None,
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
            src_col: None,
            dst_col: None,
            weight_col: None,
            timestamp_col: None,
            num_nodes_hint: None,
        });
    }
    Err(Status::invalid_argument(
        "DoPut FlightDescriptor did not specify a target graph name",
    ))
}

fn extract_edges_from_batches(
    batches: &[RecordBatch],
    src_col: &str,
    dst_col: &str,
    weight_col: Option<&str>,
) -> std::result::Result<Vec<(u32, u32, f32)>, Status> {
    let mut out = Vec::new();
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
        out.reserve(batch.num_rows());
        for i in 0..batch.num_rows() {
            let w = wt_arr.map_or(1.0_f32, |arr| arr.value(i));
            out.push((src_arr.value(i), dst_arr.value(i), w));
        }
    }
    Ok(out)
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
        let g_arc = self.get_graph_arc(&parsed.graph)?;
        let n = g_arc
            .read()
            .map_err(|_| Status::internal("graph read lock poisoned"))?
            .num_nodes();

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
                if spec.append
                    && let Ok(existing_arc) = svc.get_graph_arc(&spec.name)
                {
                    let edges = extract_edges_from_batches(
                        &batches,
                        src_col,
                        dst_col,
                        spec.weight_col.as_deref(),
                    )?;
                    let mut g = existing_arc
                        .write()
                        .map_err(|_| Status::internal("graph write lock poisoned"))?;
                    g.add_edges(&edges).map_err(tg_err_to_status)?;
                    return Ok(HostedGraphSummary::from_graph(&spec.name, &g));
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
                    timestamp_col: spec.timestamp_col,
                    directed: spec.directed,
                    num_nodes_hint: spec.num_nodes_hint,
                    retain_extra_properties: true,
                };
                let g = import_arrow(&batches, &opts).map_err(tg_err_to_status)?;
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
        _request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoExchangeStream>, Status> {
        Err(Status::unimplemented("use DoPut and DoGet"))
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
                        let resp = serde_json::json!({
                            "status": "ok",
                            "version": env!("CARGO_PKG_VERSION"),
                            "engine": svc.default_engine.as_str(),
                            "graphs": graph_names,
                            "has_postgres": has_postgres_backend(),
                            "has_redb": has_redb_backend(),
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
                        let dropped = guard.remove(&req.name).is_some();
                        serde_json::to_vec(&serde_json::json!({
                            "name": req.name,
                            "dropped": dropped,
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

/// Spawn a non-blocking Arrow Flight gRPC server on `listen_addr` (supports `"127.0.0.1:0"`).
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
                let res = l.accept().await.map(|(stream, _)| stream);
                Some((res, l))
            });
            let svc = FlightServiceServer::new(service)
                .max_decoding_message_size(256 * 1024 * 1024)
                .max_encoding_message_size(256 * 1024 * 1024);
            let server_fut = Server::builder()
                .add_service(svc)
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

/// Serve Arrow Flight gRPC blocking on the current thread until the process terminates.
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
            let res = l.accept().await.map(|(stream, _)| stream);
            Some((res, l))
        });
        let svc = FlightServiceServer::new(service)
            .max_decoding_message_size(256 * 1024 * 1024)
            .max_encoding_message_size(256 * 1024 * 1024);
        Server::builder()
            .add_service(svc)
            .serve_with_incoming(incoming)
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("Flight gRPC error: {}", e))))
    })
}
