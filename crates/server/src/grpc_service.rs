//! Strongly-typed Protobuf v3 gRPC service (`tidegraph.v1.TideGraphService`) co-hosted on the
//! exact same `tonic::transport::Server` port as `Apache Arrow Flight` (`FlightService`).
//!
//! Uses `prost` wire derivation + `tonic::codec::ProstCodec` directly so builds succeed on every
//! platform without requiring an external `protoc` binary, while staying 100% wire-compatible with
//! `proto/tidegraph/v1/tidegraph.proto`.

#![allow(clippy::result_large_err)]

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use futures_core::Stream;
use tokio::sync::{Mutex as AsyncMutex, mpsc};
use tonic::body::BoxBody;
use tonic::codec::ProstCodec;
use tonic::server::{Grpc, NamedService, ServerStreamingService, UnaryService};
use tonic::{Request, Response, Status};
use tower::Service;

use tg_core::{
    CatalogSource, CausalSubgraphOpts, CausalTimeOrder, ContextEdge, ContextSubgraphOpts, CsrGraph,
    CsvEdgeOpts, DeltaEdgeRecord, Error, GraphSnapshot, ManagedSpaceInfo, PgEdgeOpts, SpaceManager,
    StoredApiToken, causal_subgraph_catalog, causal_subgraph_snapshot, context_subgraph_catalog,
    context_subgraph_snapshot, import_graphar_uri,
};
use tg_runtime::{
    BuildOpts, Engine, ExecutionPlanner, Graph, GraphSource, ImportedGraph, LoadMode,
    PreflightOpts, QualityObjective, export_node_labels_pg, export_node_scores_pg, export_pg,
    has_object_store_backend, has_postgres_backend, has_redb_backend, load_vectors_pg,
};

use crate::auth::{ApiPermissions, AuthManager};

// ============================================================================
// PROTOBUF V3 WIRE MESSAGES (`proto/tidegraph/v1/tidegraph.proto`)
// ============================================================================

pub mod pb {
    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct PingRequest {}

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct PingResponse {
        #[prost(string, tag = "1")]
        pub status: String,
        #[prost(string, tag = "2")]
        pub version: String,
        #[prost(string, tag = "3")]
        pub engine: String,
        #[prost(string, repeated, tag = "4")]
        pub spaces: Vec<String>,
        #[prost(bool, tag = "5")]
        pub has_postgres: bool,
        #[prost(bool, tag = "6")]
        pub has_redb: bool,
        #[prost(bool, tag = "7")]
        pub has_object_store: bool,
        #[prost(bool, tag = "8")]
        pub has_meta_store: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct SpaceInfo {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(uint64, tag = "2")]
        pub num_nodes: u64,
        #[prost(uint64, tag = "3")]
        pub num_edges: u64,
        #[prost(uint64, tag = "4")]
        pub pending_segments: u64,
        #[prost(uint64, tag = "5")]
        pub pending_delta_entries: u64,
        #[prost(int64, tag = "6")]
        pub applied_seq: i64,
        #[prost(bool, tag = "7")]
        pub directed: bool,
        #[prost(bool, tag = "8")]
        pub hibernated: bool,
        #[prost(bool, tag = "9")]
        pub has_pg_sync: bool,
        #[prost(uint64, tag = "10")]
        pub resident_bytes: u64,
        #[prost(bool, tag = "11")]
        pub disk_scanned: bool,
        #[prost(uint64, tag = "12")]
        pub logical_num_edges: u64,
        #[prost(uint64, tag = "13")]
        pub num_self_loops: u64,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct DeltaEdge {
        #[prost(uint32, tag = "1")]
        pub src: u32,
        #[prost(uint32, tag = "2")]
        pub dst: u32,
        #[prost(float, tag = "3")]
        pub weight: f32,
        #[prost(bool, tag = "4")]
        pub has_timestamp: bool,
        #[prost(int64, tag = "5")]
        pub timestamp_ms: i64,
        #[prost(uint32, tag = "6")]
        pub edge_type: u32,
        #[prost(int64, tag = "7")]
        pub edge_seq_id: i64,
        #[prost(string, tag = "8")]
        pub src_key: String,
        #[prost(string, tag = "9")]
        pub dst_key: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct EdgeKey {
        #[prost(uint32, tag = "1")]
        pub src: u32,
        #[prost(uint32, tag = "2")]
        pub dst: u32,
        #[prost(string, tag = "3")]
        pub src_key: String,
        #[prost(string, tag = "4")]
        pub dst_key: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct NodeTypeEntry {
        #[prost(uint32, tag = "1")]
        pub node_id: u32,
        #[prost(uint32, tag = "2")]
        pub node_type: u32,
        #[prost(string, tag = "3")]
        pub node_key: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct MountSpaceRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(string, tag = "2")]
        pub format: String,
        #[prost(string, tag = "3")]
        pub path: String,
        #[prost(string, tag = "4")]
        pub dsn: String,
        #[prost(string, tag = "5")]
        pub query: String,
        #[prost(bool, tag = "6")]
        pub directed: bool,
        #[prost(int64, tag = "7")]
        pub applied_seq: i64,
        #[prost(string, tag = "8")]
        pub pg_delta_query_template: String,
        #[prost(message, repeated, tag = "9")]
        pub inline_edges: Vec<DeltaEdge>,
        #[prost(string, repeated, tag = "10")]
        pub node_keys: Vec<String>,
        #[prost(message, repeated, tag = "11")]
        pub node_types: Vec<NodeTypeEntry>,
        #[prost(bool, tag = "12")]
        pub direct_node_ids: bool,
        #[prost(uint64, tag = "13")]
        pub num_nodes_hint: u64,
        #[prost(string, tag = "14")]
        pub mode: String,
        #[prost(string, tag = "15")]
        pub timestamp_col: String,
        #[prost(uint64, tag = "16")]
        pub chunk_nodes: u64,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct UnmountSpaceRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct UnmountSpaceResponse {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(bool, tag = "2")]
        pub unmounted: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct GetSpaceRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(int64, tag = "2")]
        pub min_required_seq: i64,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ListSpacesRequest {}

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ListSpacesResponse {
        #[prost(message, repeated, tag = "1")]
        pub spaces: Vec<SpaceInfo>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct HibernateSpaceRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct HibernateSpaceResponse {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(bool, tag = "2")]
        pub hibernated: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct InternSpaceNodesRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(string, repeated, tag = "2")]
        pub keys: Vec<String>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct InternSpaceNodesResponse {
        #[prost(uint32, repeated, tag = "1")]
        pub ids: Vec<u32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ResolveSpaceNodesRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(uint32, repeated, tag = "2")]
        pub ids: Vec<u32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ResolveSpaceNodesResponse {
        #[prost(string, repeated, tag = "1")]
        pub keys: Vec<String>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ApplyDeltaRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(int64, tag = "2")]
        pub seq_id: i64,
        #[prost(message, repeated, tag = "3")]
        pub upserts: Vec<DeltaEdge>,
        #[prost(message, repeated, tag = "4")]
        pub removals: Vec<EdgeKey>,
        #[prost(message, repeated, tag = "5")]
        pub node_types: Vec<NodeTypeEntry>,
        #[prost(bool, tag = "6")]
        pub compact: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct SyncSpaceDeltaRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(int64, tag = "2")]
        pub min_required_seq: i64,
        #[prost(string, tag = "3")]
        pub override_dsn: String,
        #[prost(string, tag = "4")]
        pub override_query: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CompactSpaceRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(bool, tag = "2")]
        pub reclaim_holes: bool,
        #[prost(float, tag = "3")]
        pub hole_ratio_threshold: f32,
        #[prost(uint64, tag = "4")]
        pub min_nodes_for_reindex: u64,
        #[prost(string, tag = "5")]
        pub ipc_output_path: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CompactSpaceResponse {
        #[prost(message, optional, tag = "1")]
        pub space: Option<SpaceInfo>,
        #[prost(bool, tag = "2")]
        pub reindexed_holes: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ContextAnchor {
        #[prost(uint32, tag = "1")]
        pub node_id: u32,
        #[prost(string, tag = "2")]
        pub external_id: String,
        #[prost(float, tag = "3")]
        pub score: f32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ContextSubgraphRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(int64, tag = "2")]
        pub min_required_seq: i64,
        #[prost(message, repeated, tag = "3")]
        pub anchors: Vec<ContextAnchor>,
        #[prost(float, tag = "4")]
        pub alpha: f32,
        #[prost(float, tag = "5")]
        pub eps: f32,
        #[prost(float, tag = "6")]
        pub degree_penalty: f32,
        #[prost(float, tag = "7")]
        pub reverse_weight_scale: f32,
        #[prost(uint32, tag = "8")]
        pub max_nodes: u32,
        #[prost(uint32, tag = "9")]
        pub max_edges: u32,
        #[prost(uint32, tag = "10")]
        pub max_hops: u32,
        #[prost(bool, tag = "11")]
        pub disable_bridge_anchors: bool,
        #[prost(uint64, tag = "12")]
        pub node_type_mask: u64,
        #[prost(uint64, tag = "13")]
        pub edge_type_mask: u64,
        #[prost(bytes = "vec", tag = "14")]
        pub roaring_mask: Vec<u8>,
        #[prost(int64, tag = "15")]
        pub time_half_life_ms: i64,
        #[prost(bool, tag = "16")]
        pub has_reference_ts: bool,
        #[prost(int64, tag = "17")]
        pub reference_ts_ms: i64,
        #[prost(bool, tag = "18")]
        pub has_time_window: bool,
        #[prost(int64, tag = "19")]
        pub min_ts_ms: i64,
        #[prost(int64, tag = "20")]
        pub max_ts_ms: i64,
        #[prost(uint32, tag = "21")]
        pub causal_order: u32,
        #[prost(bool, tag = "22")]
        pub has_max_hop_lag: bool,
        #[prost(int64, tag = "23")]
        pub max_hop_lag_ms: i64,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ContextNodeProto {
        #[prost(uint32, tag = "1")]
        pub node_id: u32,
        #[prost(string, tag = "2")]
        pub external_id: String,
        #[prost(uint32, tag = "3")]
        pub node_type: u32,
        #[prost(float, tag = "4")]
        pub anchor_score: f32,
        #[prost(float, tag = "5")]
        pub ppr_score: f32,
        #[prost(float, tag = "6")]
        pub fused_score: f32,
        #[prost(uint32, tag = "7")]
        pub hop: u32,
        #[prost(bool, tag = "8")]
        pub is_anchor: bool,
        #[prost(bool, tag = "9")]
        pub is_bridge: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ContextEdgeProto {
        #[prost(uint32, tag = "1")]
        pub src: u32,
        #[prost(uint32, tag = "2")]
        pub dst: u32,
        #[prost(float, tag = "3")]
        pub weight: f32,
        #[prost(uint32, tag = "4")]
        pub edge_type: u32,
        #[prost(int64, tag = "5")]
        pub edge_seq_id: i64,
        #[prost(bool, tag = "6")]
        pub has_timestamp: bool,
        #[prost(int64, tag = "7")]
        pub timestamp_ms: i64,
        #[prost(bool, tag = "8")]
        pub is_bridge: bool,
        #[prost(string, tag = "9")]
        pub src_external_id: String,
        #[prost(string, tag = "10")]
        pub dst_external_id: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ContextSubgraphResponse {
        #[prost(int64, tag = "1")]
        pub applied_seq: i64,
        #[prost(message, repeated, tag = "2")]
        pub nodes: Vec<ContextNodeProto>,
        #[prost(message, repeated, tag = "3")]
        pub edges: Vec<ContextEdgeProto>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CausalSeedProto {
        #[prost(uint32, tag = "1")]
        pub node_id: u32,
        #[prost(string, tag = "2")]
        pub external_id: String,
        #[prost(bool, tag = "3")]
        pub has_initial_ts: bool,
        #[prost(int64, tag = "4")]
        pub initial_ts_ms: i64,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CausalSubgraphRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(int64, tag = "2")]
        pub min_required_seq: i64,
        #[prost(message, repeated, tag = "3")]
        pub seeds: Vec<CausalSeedProto>,
        #[prost(uint32, tag = "4")]
        pub max_hops: u32,
        #[prost(uint32, tag = "5")]
        pub max_nodes: u32,
        #[prost(uint32, tag = "6")]
        pub max_edges: u32,
        #[prost(uint32, tag = "7")]
        pub order: u32,
        #[prost(bool, tag = "8")]
        pub has_time_window: bool,
        #[prost(int64, tag = "9")]
        pub min_ts_ms: i64,
        #[prost(int64, tag = "10")]
        pub max_ts_ms: i64,
        #[prost(bool, tag = "11")]
        pub has_max_hop_lag: bool,
        #[prost(int64, tag = "12")]
        pub max_hop_lag_ms: i64,
        #[prost(uint64, tag = "13")]
        pub node_type_mask: u64,
        #[prost(uint64, tag = "14")]
        pub edge_type_mask: u64,
        #[prost(bytes = "vec", tag = "15")]
        pub roaring_mask: Vec<u8>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CausalNodeProto {
        #[prost(uint32, tag = "1")]
        pub node_id: u32,
        #[prost(string, tag = "2")]
        pub external_id: String,
        #[prost(uint32, tag = "3")]
        pub node_type: u32,
        #[prost(uint32, tag = "4")]
        pub hop: u32,
        #[prost(bool, tag = "5")]
        pub has_earliest_arrival_ts: bool,
        #[prost(int64, tag = "6")]
        pub earliest_arrival_ts_ms: i64,
        #[prost(float, tag = "7")]
        pub path_score: f32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CausalSubgraphResponse {
        #[prost(int64, tag = "1")]
        pub applied_seq: i64,
        #[prost(message, repeated, tag = "2")]
        pub nodes: Vec<CausalNodeProto>,
        #[prost(message, repeated, tag = "3")]
        pub edges: Vec<ContextEdgeProto>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RunPgPipelineRequest {
        #[prost(string, tag = "1")]
        pub space_id: String,
        #[prost(string, tag = "2")]
        pub dsn: String,
        #[prost(string, tag = "3")]
        pub edges_query: String,
        #[prost(string, tag = "4")]
        pub vectors_query: String,
        #[prost(uint32, tag = "5")]
        pub knn_top_k: u32,
        #[prost(float, tag = "6")]
        pub knn_threshold: f32,
        #[prost(bool, tag = "7")]
        pub run_pagerank: bool,
        #[prost(float, tag = "8")]
        pub pagerank_alpha: f32,
        #[prost(bool, tag = "9")]
        pub run_leiden: bool,
        #[prost(float, tag = "10")]
        pub leiden_resolution: f32,
        #[prost(string, tag = "11")]
        pub scores_out_table: String,
        #[prost(string, tag = "12")]
        pub communities_out_table: String,
        #[prost(string, tag = "13")]
        pub knn_edges_out_table: String,
        #[prost(int64, tag = "14")]
        pub applied_seq: i64,
        #[prost(string, tag = "15")]
        pub pg_delta_query_template: String,
        #[prost(bool, tag = "16")]
        pub directed: bool,
        #[prost(string, tag = "17")]
        pub engine: String,
        #[prost(uint32, tag = "18")]
        pub stage_delay_ms: u32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct PipelineProgress {
        #[prost(string, tag = "1")]
        pub stage: String,
        #[prost(uint32, tag = "2")]
        pub percent: u32,
        #[prost(string, tag = "3")]
        pub message: String,
        #[prost(uint64, tag = "4")]
        pub num_nodes: u64,
        #[prost(uint64, tag = "5")]
        pub num_edges: u64,
        #[prost(uint32, tag = "6")]
        pub num_communities: u32,
        #[prost(double, tag = "7")]
        pub modularity: f64,
        #[prost(bool, tag = "8")]
        pub done: bool,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CreateTokenRequest {
        #[prost(string, tag = "1")]
        pub name: String,
        #[prost(string, tag = "2")]
        pub role: String,
        #[prost(string, repeated, tag = "3")]
        pub space_patterns: Vec<String>,
        #[prost(uint64, tag = "4")]
        pub ttl_sec: u64,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct TokenInfoProto {
        #[prost(string, tag = "1")]
        pub id: String,
        #[prost(string, tag = "2")]
        pub name: String,
        #[prost(string, tag = "3")]
        pub token_preview: String,
        #[prost(string, tag = "4")]
        pub role: String,
        #[prost(string, repeated, tag = "5")]
        pub space_patterns: Vec<String>,
        #[prost(int64, tag = "6")]
        pub created_at_ms: i64,
        #[prost(bool, tag = "7")]
        pub has_expiry: bool,
        #[prost(int64, tag = "8")]
        pub expires_at_ms: i64,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct CreateTokenResponse {
        #[prost(string, tag = "1")]
        pub token: String,
        #[prost(message, optional, tag = "2")]
        pub info: Option<TokenInfoProto>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ListTokensRequest {}

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct ListTokensResponse {
        #[prost(message, repeated, tag = "1")]
        pub tokens: Vec<TokenInfoProto>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RevokeTokenRequest {
        #[prost(string, tag = "1")]
        pub token_id: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RevokeTokenResponse {
        #[prost(string, tag = "1")]
        pub token_id: String,
        #[prost(bool, tag = "2")]
        pub revoked: bool,
    }
}

fn to_token_info_proto(rec: StoredApiToken) -> pb::TokenInfoProto {
    pb::TokenInfoProto {
        id: rec.id,
        name: rec.name,
        token_preview: rec.token_preview,
        role: rec.role,
        space_patterns: rec.space_patterns,
        created_at_ms: rec.created_at_ms,
        has_expiry: rec.expires_at_ms.is_some(),
        expires_at_ms: rec.expires_at_ms.unwrap_or(0),
    }
}

fn to_space_proto(info: ManagedSpaceInfo) -> pb::SpaceInfo {
    pb::SpaceInfo {
        space_id: info.space_id,
        num_nodes: info.num_nodes as u64,
        num_edges: info.num_edges as u64,
        logical_num_edges: info.logical_num_edges as u64,
        num_self_loops: info.num_self_loops as u64,
        pending_segments: info.pending_segments as u64,
        pending_delta_entries: info.pending_delta_entries as u64,
        applied_seq: info.applied_seq,
        directed: info.directed,
        hibernated: info.hibernated,
        has_pg_sync: info.has_pg_sync,
        resident_bytes: info.resident_bytes as u64,
        disk_scanned: info.disk_scanned,
    }
}

pub(crate) fn tg_err_to_grpc_status(err: Error) -> Status {
    match err {
        Error::InvalidArgument(msg) => Status::invalid_argument(msg),
        Error::Cancelled => Status::cancelled(err.to_string()),
        Error::VersionUnavailable { .. } => Status::failed_precondition(err.to_string()),
        Error::BudgetExceeded { .. } => Status::resource_exhausted(err.to_string()),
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
        Error::Runtime(msg) if msg.starts_with("stale watermark") => {
            Status::failed_precondition(msg)
        }
        other => Status::internal(other.to_string()),
    }
}

fn map_context_edge_proto(snap: &GraphSnapshot, e: ContextEdge) -> pb::ContextEdgeProto {
    pb::ContextEdgeProto {
        src: e.src,
        dst: e.dst,
        weight: e.weight,
        edge_type: u32::from(e.edge_type),
        edge_seq_id: e.edge_seq_id,
        has_timestamp: e.timestamp_ms.is_some(),
        timestamp_ms: e.timestamp_ms.unwrap_or(0),
        is_bridge: e.is_bridge,
        src_external_id: snap
            .node_name(e.src as usize)
            .unwrap_or_default()
            .to_string(),
        dst_external_id: snap
            .node_name(e.dst as usize)
            .unwrap_or_default()
            .to_string(),
    }
}

fn resolve_snapshot_key(
    snap: &GraphSnapshot,
    space_mgr: &SpaceManager,
    space_id: &str,
    key: &str,
) -> Option<u32> {
    if let Some(store) = space_mgr.meta_store()
        && let Ok(Some(id)) = store.lookup_space_id(space_id, key)
    {
        return Some(id);
    }
    if let Some(id) = snap.lookup_node_id(key) {
        return Some(id);
    }
    key.parse::<u32>().ok()
}

/// Hard upper caps on online subgraph query parameters to prevent single-request memory exhaustion.
const MAX_ONLINE_SUBGRAPH_NODES: usize = 50_000;
const MAX_ONLINE_SUBGRAPH_EDGES: usize = 250_000;
const MAX_ONLINE_SUBGRAPH_HOPS: usize = 32;

/// Core `TideGraphService` gRPC implementation backed by [`SpaceManager`] and [`AuthManager`].
#[derive(Clone)]
pub struct TideGraphGrpcService {
    space_mgr: Arc<SpaceManager>,
    default_engine: Engine,
    auth: Arc<AuthManager>,
    /// Per-space async single-flight pipeline locks (`try_lock_owned()` rejects duplicate PG rebuilds).
    pipeline_locks: Arc<Mutex<BTreeMap<String, Arc<AsyncMutex<()>>>>>,
}

impl TideGraphGrpcService {
    pub fn new(
        space_mgr: Arc<SpaceManager>,
        default_engine: Engine,
        auth_token: Option<String>,
    ) -> Self {
        let meta = space_mgr.meta_store().cloned();
        let auth = AuthManager::from_optional_token(auth_token, meta);
        Self::with_auth(space_mgr, default_engine, auth)
    }

    pub fn with_auth(
        space_mgr: Arc<SpaceManager>,
        default_engine: Engine,
        auth: Arc<AuthManager>,
    ) -> Self {
        Self {
            space_mgr,
            default_engine,
            auth,
            pipeline_locks: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    pub fn space_manager(&self) -> &Arc<SpaceManager> {
        &self.space_mgr
    }

    pub fn auth_manager(&self) -> &Arc<AuthManager> {
        &self.auth
    }

    fn space_pipeline_mutex(&self, space_id: &str) -> Result<Arc<AsyncMutex<()>>, Status> {
        let mut guard = self
            .pipeline_locks
            .lock()
            .map_err(|_| Status::internal("pipeline lock table poisoned"))?;
        Ok(Arc::clone(
            guard
                .entry(space_id.trim().to_string())
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        ))
    }

    pub async fn handle_ping(
        &self,
        req: Request<pb::PingRequest>,
    ) -> Result<Response<pb::PingResponse>, Status> {
        let principal = self
            .auth
            .authenticate_business(&req, ApiPermissions::READ)?;
        let spaces: Vec<String> = self
            .space_mgr
            .list_spaces()
            .map_err(tg_err_to_grpc_status)?
            .into_iter()
            .filter(|s| principal.allows_space(&s.space_id))
            .map(|s| s.space_id)
            .collect();
        Ok(Response::new(pb::PingResponse {
            status: "ok".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            engine: self.default_engine.as_str().into(),
            spaces,
            has_postgres: has_postgres_backend(),
            has_redb: has_redb_backend(),
            has_object_store: has_object_store_backend(),
            has_meta_store: self.space_mgr.meta_store().is_some(),
        }))
    }

    pub async fn handle_mount_space(
        &self,
        req: Request<pb::MountSpaceRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        let sid_check = req.get_ref().space_id.trim();
        if sid_check.is_empty() {
            return Err(Status::invalid_argument("space_id must not be empty"));
        }
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, sid_check)?;
        let inner = req.into_inner();
        let svc = self.clone();
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            let sid = inner.space_id.trim().to_string();
            let fmt = if inner.format.trim().is_empty() {
                if !inner.inline_edges.is_empty()
                    || inner.node_keys.is_empty() && inner.path.is_empty() && inner.dsn.is_empty()
                {
                    if inner.inline_edges.is_empty() {
                        "empty"
                    } else {
                        "edges"
                    }
                } else {
                    "edges"
                }
            } else {
                inner.format.trim()
            };

            if !matches!(fmt, "csv" | "graphar" | "ipc" | "pg") && !inner.mode.is_empty() {
                return Err(Status::invalid_argument(
                    "mode requires CSV, GraphAr, IPC or PostgreSQL",
                ));
            }
            if fmt != "csv" && !inner.timestamp_col.is_empty() {
                return Err(Status::invalid_argument("timestamp_col requires CSV"));
            }
            if !matches!(fmt, "ipc" | "pg") && inner.chunk_nodes != 0 {
                return Err(Status::invalid_argument(
                    "chunk_nodes requires IPC or PostgreSQL",
                ));
            }
            if matches!(fmt, "ipc" | "graphar") && inner.num_nodes_hint != 0 {
                return Err(Status::invalid_argument(
                    "catalog node counts come from the index",
                ));
            }
            let mut csr = match fmt {
                "empty" => {
                    let n = inner.node_keys.len().max(inner.num_nodes_hint as usize);
                    let g = CsrGraph::new_with_direction(
                        n,
                        vec![0_i64; n + 1],
                        Vec::new(),
                        Vec::new(),
                        inner.directed,
                    )
                    .map_err(tg_err_to_grpc_status)?;
                    if !inner.node_keys.is_empty() {
                        g.with_node_names(Some(inner.node_keys.clone()))
                            .map_err(tg_err_to_grpc_status)?
                    } else {
                        g
                    }
                }
                "edges" => {
                    let mut names = inner.node_keys.clone();
                    let mut key_map: HashMap<String, u32> = names
                        .iter()
                        .enumerate()
                        .map(|(i, k)| (k.clone(), i as u32))
                        .collect();
                    let mut intern = |id: u32, key: &str| -> u32 {
                        if !key.is_empty() {
                            if let Some(&existing) = key_map.get(key) {
                                existing
                            } else {
                                let assigned = names.len() as u32;
                                names.push(key.to_string());
                                key_map.insert(key.to_string(), assigned);
                                assigned
                            }
                        } else {
                            id
                        }
                    };

                    let mut typed_edges = Vec::with_capacity(inner.inline_edges.len());
                    let mut timestamps = inner
                        .inline_edges
                        .iter()
                        .any(|e| e.has_timestamp)
                        .then(|| Vec::with_capacity(inner.inline_edges.len()));
                    for e in &inner.inline_edges {
                        let u = intern(e.src, &e.src_key);
                        let v = intern(e.dst, &e.dst_key);
                        typed_edges.push((
                            u,
                            v,
                            e.weight,
                            u16::try_from(e.edge_type)
                                .map_err(|_| Status::invalid_argument("edge type exceeds u16"))?,
                            e.edge_seq_id,
                        ));
                        if let Some(ts) = &mut timestamps {
                            ts.push(if e.has_timestamp { e.timestamp_ms } else { 0 });
                        }
                    }
                    let hint = (inner.num_nodes_hint as usize).max(names.len());
                    let mut g = CsrGraph::from_typed_observations(
                        (hint > 0).then_some(hint),
                        &typed_edges,
                        None,
                        inner.directed,
                        timestamps.as_deref(),
                    )
                    .map_err(tg_err_to_grpc_status)?;
                    if !names.is_empty() {
                        if names.len() < g.num_nodes {
                            for idx in names.len()..g.num_nodes {
                                names.push(idx.to_string());
                            }
                        }
                        g = g
                            .with_node_names(Some(names))
                            .map_err(tg_err_to_grpc_status)?;
                    }
                    g
                }
                "csv" | "graphar" | "ipc" | "pg" => {
                    // IPC takes a prefix. Its parent must resolve inside the sandbox
                    // even though the prefix itself is not an existing file.
                    if fmt == "ipc"
                        && std::path::Path::new(inner.path.trim())
                            .file_name()
                            .is_none()
                    {
                        return Err(Status::invalid_argument("IPC requires a file prefix"));
                    }
                    let safe_path = if fmt == "pg" {
                        svc.auth.validate_remote_target(&inner.dsn)?;
                        std::path::PathBuf::new()
                    } else {
                        svc.auth.validate_local_path(&inner.path, fmt == "ipc")?
                    };
                    let requires_resident = !inner.node_types.is_empty()
                        || (fmt != "pg" && !inner.dsn.trim().is_empty())
                        || !inner.pg_delta_query_template.trim().is_empty();
                    let requested = if inner.mode.is_empty() {
                        LoadMode::Auto
                    } else {
                        inner
                            .mode
                            .parse::<LoadMode>()
                            .map_err(tg_err_to_grpc_status)?
                    };
                    let mode = match (requested, requires_resident) {
                        (LoadMode::Lazy, true) => {
                            return Err(Status::invalid_argument(
                                "lazy import cannot attach node_types or PG delta sync",
                            ));
                        }
                        (LoadMode::Auto, true) => LoadMode::Full,
                        _ => requested,
                    };
                    let opts = CsvEdgeOpts {
                        directed: inner.directed,
                        timestamp_col: (!inner.timestamp_col.is_empty())
                            .then_some(inner.timestamp_col),
                        cache_dir: Some(svc.space_mgr.cache_dir().join("csv")),
                        ..CsvEdgeOpts::default()
                    };
                    let pg_opts;
                    let source = if fmt == "pg" {
                        let hint = usize::try_from(inner.num_nodes_hint).map_err(|_| {
                            Status::invalid_argument("num_nodes_hint overflows usize")
                        })?;
                        let mut options = PgEdgeOpts::new()
                            .with_directed(inner.directed)
                            .with_direct_node_ids(inner.direct_node_ids)
                            .with_num_nodes_hint((hint > 0).then_some(hint))
                            .with_cache_dir(svc.space_mgr.cache_dir().join("pg"));
                        if inner.chunk_nodes != 0 {
                            options.chunk_nodes =
                                usize::try_from(inner.chunk_nodes).map_err(|_| {
                                    Status::invalid_argument("chunk_nodes overflows usize")
                                })?;
                        }
                        pg_opts = options;
                        GraphSource::Postgres {
                            dsn: &inner.dsn,
                            query: &inner.query,
                            opts: &pg_opts,
                        }
                    } else if fmt == "csv" {
                        GraphSource::Csv {
                            path: &safe_path,
                            opts: &opts,
                        }
                    } else {
                        let chunk_nodes = usize::try_from(inner.chunk_nodes)
                            .map_err(|_| Status::invalid_argument("chunk_nodes overflows usize"))?;
                        GraphSource::Catalog(
                            CatalogSource::from_format(fmt, &safe_path, chunk_nodes)
                                .map_err(tg_err_to_grpc_status)?,
                        )
                    };
                    match ExecutionPlanner::default()
                        .load(source, mode, &PreflightOpts::default())
                        .map_err(tg_err_to_grpc_status)?
                    {
                        ImportedGraph::Resident(graph) => *graph,
                        ImportedGraph::Catalog(catalog) => {
                            return svc
                                .space_mgr
                                .mount_disk_catalog(&sid, catalog, inner.applied_seq)
                                .map_err(tg_err_to_grpc_status);
                        }
                    }
                }
                "graphar_uri" => {
                    svc.auth.validate_remote_target(&inner.path)?;
                    import_graphar_uri(&inner.path).map_err(tg_err_to_grpc_status)?
                }
                other => {
                    return Err(Status::invalid_argument(format!(
                        "unsupported MountSpace format '{}'",
                        other
                    )));
                }
            };

            if !inner.node_types.is_empty() && csr.num_nodes > 0 {
                let mut nt_col = csr
                    .node_types
                    .take()
                    .unwrap_or_else(|| vec![0_u16; csr.num_nodes]);
                for entry in &inner.node_types {
                    let resolved = if !entry.node_key.is_empty() {
                        csr.lookup_node_id(&entry.node_key)
                    } else {
                        Some(entry.node_id)
                    };
                    if let Some(uid) = resolved
                        && (uid as usize) < nt_col.len()
                    {
                        nt_col[uid as usize] = u16::try_from(entry.node_type)
                            .map_err(|_| Status::invalid_argument("node type exceeds u16"))?;
                    }
                }
                csr = csr
                    .with_node_types(Some(nt_col))
                    .map_err(tg_err_to_grpc_status)?;
            }

            // Source credentials are only needed for an explicit delta subscription.
            let pg_dsn = (!inner.dsn.trim().is_empty()
                && !inner.pg_delta_query_template.trim().is_empty())
            .then_some(inner.dsn);
            let pg_tpl = (!inner.pg_delta_query_template.trim().is_empty())
                .then_some(inner.pg_delta_query_template);
            svc.space_mgr
                .mount_space(&sid, csr, inner.applied_seq, pg_dsn, pg_tpl)
                .map_err(tg_err_to_grpc_status)
        })
        .await
        .map_err(|e| Status::internal(format!("MountSpace worker panicked: {}", e)))??;

        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_unmount_space(
        &self,
        req: Request<pb::UnmountSpaceRequest>,
    ) -> Result<Response<pb::UnmountSpaceResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, &req.get_ref().space_id)?;
        let sid = req.into_inner().space_id;
        let unmounted = self
            .space_mgr
            .unmount_space(&sid)
            .map_err(tg_err_to_grpc_status)?;
        Ok(Response::new(pb::UnmountSpaceResponse {
            space_id: sid,
            unmounted,
        }))
    }

    pub async fn handle_get_space(
        &self,
        req: Request<pb::GetSpaceRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let svc = self.clone();
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            if inner.min_required_seq > 0 {
                if let Some((_, applied)) = svc
                    .space_mgr
                    .get_disk_catalog(&inner.space_id)
                    .map_err(tg_err_to_grpc_status)?
                {
                    if applied < inner.min_required_seq {
                        return Err(Status::failed_precondition(format!(
                            "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                            inner.space_id, applied, inner.min_required_seq
                        )));
                    }
                } else {
                    let _ = svc
                        .space_mgr
                        .load_snapshot_at_least(&inner.space_id, inner.min_required_seq)
                        .map_err(tg_err_to_grpc_status)?;
                }
            }
            svc.space_mgr
                .space_info(&inner.space_id)
                .map_err(tg_err_to_grpc_status)
        })
        .await
        .map_err(|e| Status::internal(format!("GetSpace worker panicked: {}", e)))??;
        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_list_spaces(
        &self,
        req: Request<pb::ListSpacesRequest>,
    ) -> Result<Response<pb::ListSpacesResponse>, Status> {
        let principal = self
            .auth
            .authenticate_business(&req, ApiPermissions::READ)?;
        let spaces = self
            .space_mgr
            .list_spaces()
            .map_err(tg_err_to_grpc_status)?
            .into_iter()
            .filter(|s| principal.allows_space(&s.space_id))
            .map(to_space_proto)
            .collect();
        Ok(Response::new(pb::ListSpacesResponse { spaces }))
    }

    pub async fn handle_hibernate_space(
        &self,
        req: Request<pb::HibernateSpaceRequest>,
    ) -> Result<Response<pb::HibernateSpaceResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, &req.get_ref().space_id)?;
        let sid = req.into_inner().space_id;
        let mgr = Arc::clone(&self.space_mgr);
        let sid_cl = sid.clone();
        let hibernated = tokio::task::spawn_blocking(move || mgr.hibernate_space(&sid_cl))
            .await
            .map_err(|e| Status::internal(format!("HibernateSpace worker panicked: {}", e)))?
            .map_err(tg_err_to_grpc_status)?;
        Ok(Response::new(pb::HibernateSpaceResponse {
            space_id: sid,
            hibernated,
        }))
    }

    pub async fn handle_intern_space_nodes(
        &self,
        req: Request<pb::InternSpaceNodesRequest>,
    ) -> Result<Response<pb::InternSpaceNodesResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::WRITE, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        if let Some(store) = self.space_mgr.meta_store() {
            let refs: Vec<&str> = inner.keys.iter().map(String::as_str).collect();
            let ids = store
                .intern_space_nodes(&inner.space_id, &refs)
                .map_err(tg_err_to_grpc_status)?;
            return Ok(Response::new(pb::InternSpaceNodesResponse { ids }));
        }
        // Ephemeral in-memory fallback when started without `--meta-db` and `space_id` is mounted:
        if let Ok(space) = self.space_mgr.get_or_wake_space(&inner.space_id) {
            let snap = space.load();
            if let Some(names) = snap
                .node_names_override
                .as_deref()
                .map(Vec::as_slice)
                .or(snap.base.node_names.as_deref())
            {
                let map: HashMap<&str, u32> = names
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.as_str(), idx as u32))
                    .collect();
                let mut next = names.len() as u32;
                let mut ids = Vec::with_capacity(inner.keys.len());
                for k in &inner.keys {
                    if let Some(&id) = map.get(k.as_str()) {
                        ids.push(id);
                    } else {
                        ids.push(next);
                        next = next.saturating_add(1);
                    }
                }
                return Ok(Response::new(pb::InternSpaceNodesResponse { ids }));
            }
        }
        Err(Status::failed_precondition(
            "tidegraphd was started without --meta-db <redb_path>",
        ))
    }

    pub async fn handle_resolve_space_nodes(
        &self,
        req: Request<pb::ResolveSpaceNodesRequest>,
    ) -> Result<Response<pb::ResolveSpaceNodesResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let mgr = Arc::clone(&self.space_mgr);
        let keys = tokio::task::spawn_blocking(move || {
            mgr.resolve_space_nodes(&inner.space_id, &inner.ids)
        })
        .await
        .map_err(|e| Status::internal(format!("ResolveSpaceNodes worker panicked: {}", e)))?
        .map_err(tg_err_to_grpc_status)?;
        Ok(Response::new(pb::ResolveSpaceNodesResponse { keys }))
    }

    pub async fn handle_apply_delta(
        &self,
        req: Request<pb::ApplyDeltaRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::WRITE, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let svc = self.clone();
        let cancel = tg_core::CancellationToken::default();
        let _guard = crate::CancelOnDrop(cancel.clone());
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            cancel.check().map_err(tg_err_to_grpc_status)?;
            let space = svc
                .space_mgr
                .get_or_wake_space(&inner.space_id)
                .map_err(tg_err_to_grpc_status)?;
            let cur = space.load();
            let mut keys = tg_core::DeltaKeys::new(&cur);
            let mut resolve_id = |raw_id: u32, key: &str| -> Result<u32, Status> {
                if key.is_empty() {
                    Ok(raw_id)
                } else {
                    keys.resolve(key).map_err(tg_err_to_grpc_status)
                }
            };

            let mut upserts = Vec::with_capacity(inner.upserts.len());
            for e in &inner.upserts {
                let u = resolve_id(e.src, &e.src_key)?;
                let v = resolve_id(e.dst, &e.dst_key)?;
                upserts.push(DeltaEdgeRecord {
                    src: u,
                    dst: v,
                    weight: e.weight,
                    timestamp_ms: e.has_timestamp.then_some(e.timestamp_ms),
                    edge_type: u16::try_from(e.edge_type)
                        .map_err(|_| Status::invalid_argument("edge type exceeds u16"))?,
                    edge_seq_id: if e.edge_seq_id != 0 {
                        e.edge_seq_id
                    } else {
                        inner.seq_id
                    },
                });
            }

            let mut removals = Vec::with_capacity(inner.removals.len());
            for r in &inner.removals {
                let u = resolve_id(r.src, &r.src_key)?;
                let v = resolve_id(r.dst, &r.dst_key)?;
                removals.push((u, v));
            }

            let mut nt_updates = Vec::with_capacity(inner.node_types.len());
            for nt in &inner.node_types {
                let u = resolve_id(nt.node_id, &nt.node_key)?;
                nt_updates.push((
                    u,
                    u16::try_from(nt.node_type)
                        .map_err(|_| Status::invalid_argument("node type exceeds u16"))?,
                ));
            }

            let segment = tg_core::MicroDeltaSegment::build(
                inner.seq_id,
                &upserts,
                &removals,
                &nt_updates,
                cur.base.directed,
            )
            .map_err(tg_err_to_grpc_status)?;
            let info = svc
                .space_mgr
                .commit_delta(&space, &cur, segment, keys, inner.compact, &cancel)
                .map_err(tg_err_to_grpc_status)?;
            let _ = svc.space_mgr.enforce_memory_budget(Some(&inner.space_id));
            Ok(info)
        })
        .await
        .map_err(|e| Status::internal(format!("ApplyDelta worker panicked: {}", e)))??;

        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_sync_space_delta(
        &self,
        req: Request<pb::SyncSpaceDeltaRequest>,
    ) -> Result<Response<pb::SpaceInfo>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::WRITE, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        if !inner.override_dsn.trim().is_empty() {
            self.auth.validate_remote_target(&inner.override_dsn)?;
        }
        let mgr = Arc::clone(&self.space_mgr);
        let info = tokio::task::spawn_blocking(move || -> Result<ManagedSpaceInfo, Status> {
            let dsn_opt =
                (!inner.override_dsn.trim().is_empty()).then_some(inner.override_dsn.as_str());
            let qry_opt =
                (!inner.override_query.trim().is_empty()).then_some(inner.override_query.as_str());
            let info = mgr
                .sync_space_from_pg(&inner.space_id, dsn_opt, qry_opt)
                .map_err(tg_err_to_grpc_status)?;
            let _ = mgr.enforce_memory_budget(Some(&inner.space_id));
            if inner.min_required_seq > 0 && info.applied_seq < inner.min_required_seq {
                return Err(Status::failed_precondition(format!(
                    "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                    inner.space_id, info.applied_seq, inner.min_required_seq
                )));
            }
            Ok(info)
        })
        .await
        .map_err(|e| Status::internal(format!("SyncSpaceDelta worker panicked: {}", e)))??;

        Ok(Response::new(to_space_proto(info)))
    }

    pub async fn handle_compact_space(
        &self,
        req: Request<pb::CompactSpaceRequest>,
    ) -> Result<Response<pb::CompactSpaceResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let validated_ipc_out = if !inner.ipc_output_path.trim().is_empty() {
            Some(
                self.auth
                    .validate_local_path(&inner.ipc_output_path, true)?,
            )
        } else {
            None
        };
        let mgr = Arc::clone(&self.space_mgr);
        let (info, reindexed) =
            tokio::task::spawn_blocking(move || -> Result<(ManagedSpaceInfo, bool), Status> {
                let space = mgr
                    .get_or_wake_space(&inner.space_id)
                    .map_err(tg_err_to_grpc_status)?;
                let thresh = if inner.hole_ratio_threshold > 0.0 {
                    inner.hole_ratio_threshold
                } else {
                    0.5
                };
                let min_nodes = if inner.min_nodes_for_reindex > 0 {
                    inner.min_nodes_for_reindex as usize
                } else {
                    16
                };
                let ipc_path = validated_ipc_out.as_deref();
                let (_, did_reindex) = space
                    .compact(
                        inner.reclaim_holes,
                        thresh,
                        min_nodes,
                        mgr.meta_store(),
                        ipc_path,
                    )
                    .map_err(tg_err_to_grpc_status)?;
                let info = mgr
                    .space_info(&inner.space_id)
                    .map_err(tg_err_to_grpc_status)?;
                Ok((info, did_reindex))
            })
            .await
            .map_err(|e| Status::internal(format!("CompactSpace worker panicked: {}", e)))??;

        Ok(Response::new(pb::CompactSpaceResponse {
            space: Some(to_space_proto(info)),
            reindexed_holes: reindexed,
        }))
    }

    pub async fn handle_query_context_subgraph(
        &self,
        req: Request<pb::ContextSubgraphRequest>,
    ) -> Result<Response<pb::ContextSubgraphResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let mgr = Arc::clone(&self.space_mgr);
        let resp =
            tokio::task::spawn_blocking(move || -> Result<pb::ContextSubgraphResponse, Status> {
                let causal_order = match inner.causal_order {
                    1 => CausalTimeOrder::NonDecreasing,
                    2 => CausalTimeOrder::StrictlyIncreasing,
                    _ => CausalTimeOrder::None,
                };

                if let Some((catalog, applied_seq)) = mgr
                    .get_disk_catalog(&inner.space_id)
                    .map_err(tg_err_to_grpc_status)?
                {
                    if inner.min_required_seq > 0 && applied_seq < inner.min_required_seq {
                        return Err(Status::failed_precondition(format!(
                            "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                            inner.space_id, applied_seq, inner.min_required_seq
                        )));
                    }
                    let cat_names = catalog.load_node_names().map_err(tg_err_to_grpc_status)?;
                    let name_map: Option<HashMap<&str, u32>> = cat_names.as_ref().map(|ns| {
                        ns.iter()
                            .enumerate()
                            .map(|(i, s)| (s.as_str(), i as u32))
                            .collect()
                    });
                    let mut anchors = Vec::with_capacity(inner.anchors.len());
                    for a in &inner.anchors {
                        let score = if a.score > 0.0 { a.score } else { 1.0 };
                        if !a.external_id.is_empty() {
                            let resolved = mgr
                                .meta_store()
                                .and_then(|st| {
                                    st.lookup_space_id(&inner.space_id, &a.external_id)
                                        .ok()
                                        .flatten()
                                })
                                .or_else(|| {
                                    name_map
                                        .as_ref()
                                        .and_then(|m| m.get(a.external_id.as_str()).copied())
                                })
                                .or_else(|| a.external_id.parse::<u32>().ok());
                            if let Some(uid) = resolved {
                                anchors.push((uid, score));
                            }
                        } else {
                            anchors.push((a.node_id, score));
                        }
                    }
                    let opts = ContextSubgraphOpts {
                        anchors,
                        alpha: if inner.alpha > 0.0 { inner.alpha } else { 0.85 },
                        eps: if inner.eps > 0.0 { inner.eps } else { 1e-4 },
                        degree_penalty: if inner.degree_penalty > 0.0 {
                            inner.degree_penalty
                        } else {
                            0.5
                        },
                        reverse_weight_scale: if inner.reverse_weight_scale > 0.0 {
                            inner.reverse_weight_scale
                        } else {
                            0.7
                        },
                        max_nodes: if inner.max_nodes > 0 {
                            (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                        } else {
                            48
                        },
                        max_edges: if inner.max_edges > 0 {
                            (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                        } else {
                            128
                        },
                        max_hops: if inner.max_hops > 0 {
                            (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                        } else {
                            3
                        },
                        bridge_anchors: !inner.disable_bridge_anchors,
                        node_type_mask: inner.node_type_mask,
                        edge_type_mask: inner.edge_type_mask,
                        roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                        time_half_life_ms: (inner.time_half_life_ms > 0)
                            .then_some(inner.time_half_life_ms),
                        reference_ts_ms: inner.has_reference_ts.then_some(inner.reference_ts_ms),
                        time_window_ms: inner
                            .has_time_window
                            .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                        causal_order,
                        max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                    };
                    let res = context_subgraph_catalog(&catalog, &opts)
                        .map_err(tg_err_to_grpc_status)?;
                    let nodes = res
                        .nodes
                        .into_iter()
                        .map(|n| pb::ContextNodeProto {
                            node_id: n.node_id,
                            external_id: n.external_id.unwrap_or_default(),
                            node_type: u32::from(n.node_type),
                            anchor_score: n.anchor_score,
                            ppr_score: n.ppr_score,
                            fused_score: n.fused_score,
                            hop: n.hop,
                            is_anchor: n.is_anchor,
                            is_bridge: n.is_bridge,
                        })
                        .collect();
                    let edges = res
                        .edges
                        .into_iter()
                        .map(|e| pb::ContextEdgeProto {
                            src: e.src,
                            dst: e.dst,
                            weight: e.weight,
                            edge_type: u32::from(e.edge_type),
                            edge_seq_id: e.edge_seq_id,
                            has_timestamp: e.timestamp_ms.is_some(),
                            timestamp_ms: e.timestamp_ms.unwrap_or(0),
                            is_bridge: e.is_bridge,
                            src_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.src as usize).cloned())
                                .unwrap_or_default(),
                            dst_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.dst as usize).cloned())
                                .unwrap_or_default(),
                        })
                        .collect();
                    return Ok(pb::ContextSubgraphResponse {
                        applied_seq,
                        nodes,
                        edges,
                    });
                }

                // Enforce Read-Your-Writes watermark before reading snapshot:
                let snap = mgr
                    .load_snapshot_at_least(&inner.space_id, inner.min_required_seq)
                    .map_err(tg_err_to_grpc_status)?;

                let mut anchors = Vec::with_capacity(inner.anchors.len());
                for a in &inner.anchors {
                    let score = if a.score > 0.0 { a.score } else { 1.0 };
                    if !a.external_id.is_empty() {
                        if let Some(uid) =
                            resolve_snapshot_key(&snap, &mgr, &inner.space_id, &a.external_id)
                        {
                            anchors.push((uid, score));
                        }
                    } else {
                        anchors.push((a.node_id, score));
                    }
                }

                let opts = ContextSubgraphOpts {
                    anchors,
                    alpha: if inner.alpha > 0.0 { inner.alpha } else { 0.85 },
                    eps: if inner.eps > 0.0 { inner.eps } else { 1e-4 },
                    degree_penalty: if inner.degree_penalty > 0.0 {
                        inner.degree_penalty
                    } else {
                        0.5
                    },
                    reverse_weight_scale: if inner.reverse_weight_scale > 0.0 {
                        inner.reverse_weight_scale
                    } else {
                        0.7
                    },
                    max_nodes: if inner.max_nodes > 0 {
                        (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                    } else {
                        48
                    },
                    max_edges: if inner.max_edges > 0 {
                        (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                    } else {
                        128
                    },
                    max_hops: if inner.max_hops > 0 {
                        (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                    } else {
                        3
                    },
                    bridge_anchors: !inner.disable_bridge_anchors,
                    node_type_mask: inner.node_type_mask,
                    edge_type_mask: inner.edge_type_mask,
                    roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                    time_half_life_ms: (inner.time_half_life_ms > 0)
                        .then_some(inner.time_half_life_ms),
                    reference_ts_ms: inner.has_reference_ts.then_some(inner.reference_ts_ms),
                    time_window_ms: inner
                        .has_time_window
                        .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                    causal_order,
                    max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                };

                let res = context_subgraph_snapshot(&snap, &opts).map_err(tg_err_to_grpc_status)?;
                let nodes = res
                    .nodes
                    .into_iter()
                    .map(|n| pb::ContextNodeProto {
                        node_id: n.node_id,
                        external_id: n.external_id.unwrap_or_default(),
                        node_type: u32::from(n.node_type),
                        anchor_score: n.anchor_score,
                        ppr_score: n.ppr_score,
                        fused_score: n.fused_score,
                        hop: n.hop,
                        is_anchor: n.is_anchor,
                        is_bridge: n.is_bridge,
                    })
                    .collect();
                let edges = res
                    .edges
                    .into_iter()
                    .map(|e| map_context_edge_proto(&snap, e))
                    .collect();

                Ok(pb::ContextSubgraphResponse {
                    applied_seq: snap.applied_seq,
                    nodes,
                    edges,
                })
            })
            .await
            .map_err(|e| Status::internal(format!("QueryContextSubgraph panicked: {}", e)))??;

        Ok(Response::new(resp))
    }

    pub async fn handle_query_causal_subgraph(
        &self,
        req: Request<pb::CausalSubgraphRequest>,
    ) -> Result<Response<pb::CausalSubgraphResponse>, Status> {
        self.auth
            .authorize_space(&req, ApiPermissions::READ, &req.get_ref().space_id)?;
        let inner = req.into_inner();
        let mgr = Arc::clone(&self.space_mgr);
        let resp =
            tokio::task::spawn_blocking(move || -> Result<pb::CausalSubgraphResponse, Status> {
                let order = match inner.order {
                    2 => CausalTimeOrder::StrictlyIncreasing,
                    _ => CausalTimeOrder::NonDecreasing,
                };

                if let Some((catalog, applied_seq)) = mgr
                    .get_disk_catalog(&inner.space_id)
                    .map_err(tg_err_to_grpc_status)?
                {
                    if inner.min_required_seq > 0 && applied_seq < inner.min_required_seq {
                        return Err(Status::failed_precondition(format!(
                            "stale watermark on space '{}': applied_seq ({}) < min_required_seq ({})",
                            inner.space_id, applied_seq, inner.min_required_seq
                        )));
                    }
                    let cat_names = catalog.load_node_names().map_err(tg_err_to_grpc_status)?;
                    let name_map: Option<HashMap<&str, u32>> = cat_names.as_ref().map(|ns| {
                        ns.iter()
                            .enumerate()
                            .map(|(i, s)| (s.as_str(), i as u32))
                            .collect()
                    });
                    let mut seeds = Vec::with_capacity(inner.seeds.len());
                    for s in &inner.seeds {
                        let init_ts = s.has_initial_ts.then_some(s.initial_ts_ms);
                        if !s.external_id.is_empty() {
                            let resolved = mgr
                                .meta_store()
                                .and_then(|st| {
                                    st.lookup_space_id(&inner.space_id, &s.external_id)
                                        .ok()
                                        .flatten()
                                })
                                .or_else(|| {
                                    name_map
                                        .as_ref()
                                        .and_then(|m| m.get(s.external_id.as_str()).copied())
                                })
                                .or_else(|| s.external_id.parse::<u32>().ok());
                            if let Some(uid) = resolved {
                                seeds.push((uid, init_ts));
                            }
                        } else {
                            seeds.push((s.node_id, init_ts));
                        }
                    }
                    let opts = CausalSubgraphOpts {
                        seeds,
                        max_hops: if inner.max_hops > 0 {
                            (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                        } else {
                            4
                        },
                        max_nodes: if inner.max_nodes > 0 {
                            (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                        } else {
                            64
                        },
                        max_edges: if inner.max_edges > 0 {
                            (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                        } else {
                            192
                        },
                        order,
                        time_window_ms: inner
                            .has_time_window
                            .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                        max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                        node_type_mask: inner.node_type_mask,
                        edge_type_mask: inner.edge_type_mask,
                        roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                    };
                    let res =
                        causal_subgraph_catalog(&catalog, &opts).map_err(tg_err_to_grpc_status)?;
                    let nodes = res
                        .nodes
                        .into_iter()
                        .map(|n| pb::CausalNodeProto {
                            node_id: n.node_id,
                            external_id: n.external_id.unwrap_or_default(),
                            node_type: u32::from(n.node_type),
                            hop: n.hop,
                            has_earliest_arrival_ts: n.earliest_arrival_ts_ms.is_some(),
                            earliest_arrival_ts_ms: n.earliest_arrival_ts_ms.unwrap_or(0),
                            path_score: 1.0 / ((n.hop + 1) as f32),
                        })
                        .collect();
                    let edges = res
                        .edges
                        .into_iter()
                        .map(|e| pb::ContextEdgeProto {
                            src: e.src,
                            dst: e.dst,
                            weight: e.weight,
                            edge_type: u32::from(e.edge_type),
                            edge_seq_id: e.edge_seq_id,
                            has_timestamp: e.timestamp_ms.is_some(),
                            timestamp_ms: e.timestamp_ms.unwrap_or(0),
                            is_bridge: e.is_bridge,
                            src_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.src as usize).cloned())
                                .unwrap_or_default(),
                            dst_external_id: cat_names
                                .as_deref()
                                .and_then(|ns| ns.get(e.dst as usize).cloned())
                                .unwrap_or_default(),
                        })
                        .collect();
                    return Ok(pb::CausalSubgraphResponse {
                        applied_seq,
                        nodes,
                        edges,
                    });
                }

                // Enforce Read-Your-Writes watermark before reading snapshot:
                let snap = mgr
                    .load_snapshot_at_least(&inner.space_id, inner.min_required_seq)
                    .map_err(tg_err_to_grpc_status)?;

                let mut seeds = Vec::with_capacity(inner.seeds.len());
                for s in &inner.seeds {
                    let init_ts = s.has_initial_ts.then_some(s.initial_ts_ms);
                    if !s.external_id.is_empty() {
                        if let Some(uid) =
                            resolve_snapshot_key(&snap, &mgr, &inner.space_id, &s.external_id)
                        {
                            seeds.push((uid, init_ts));
                        }
                    } else {
                        seeds.push((s.node_id, init_ts));
                    }
                }
                let opts = CausalSubgraphOpts {
                    seeds,
                    max_hops: if inner.max_hops > 0 {
                        (inner.max_hops as usize).min(MAX_ONLINE_SUBGRAPH_HOPS)
                    } else {
                        4
                    },
                    max_nodes: if inner.max_nodes > 0 {
                        (inner.max_nodes as usize).min(MAX_ONLINE_SUBGRAPH_NODES)
                    } else {
                        64
                    },
                    max_edges: if inner.max_edges > 0 {
                        (inner.max_edges as usize).min(MAX_ONLINE_SUBGRAPH_EDGES)
                    } else {
                        192
                    },
                    order,
                    time_window_ms: inner
                        .has_time_window
                        .then_some((inner.min_ts_ms, inner.max_ts_ms)),
                    max_hop_lag_ms: inner.has_max_hop_lag.then_some(inner.max_hop_lag_ms),
                    node_type_mask: inner.node_type_mask,
                    edge_type_mask: inner.edge_type_mask,
                    roaring_mask: (!inner.roaring_mask.is_empty()).then_some(inner.roaring_mask),
                };

                let res = causal_subgraph_snapshot(&snap, &opts).map_err(tg_err_to_grpc_status)?;
                let nodes = res
                    .nodes
                    .into_iter()
                    .map(|n| pb::CausalNodeProto {
                        node_id: n.node_id,
                        external_id: n.external_id.unwrap_or_default(),
                        node_type: u32::from(n.node_type),
                        hop: n.hop,
                        has_earliest_arrival_ts: n.earliest_arrival_ts_ms.is_some(),
                        earliest_arrival_ts_ms: n.earliest_arrival_ts_ms.unwrap_or(0),
                        path_score: 1.0 / ((n.hop + 1) as f32),
                    })
                    .collect();
                let edges = res
                    .edges
                    .into_iter()
                    .map(|e| map_context_edge_proto(&snap, e))
                    .collect();

                Ok(pb::CausalSubgraphResponse {
                    applied_seq: snap.applied_seq,
                    nodes,
                    edges,
                })
            })
            .await
            .map_err(|e| Status::internal(format!("QueryCausalSubgraph panicked: {}", e)))??;

        Ok(Response::new(resp))
    }

    pub async fn handle_run_pg_pipeline(
        &self,
        req: Request<pb::RunPgPipelineRequest>,
    ) -> Result<
        Response<Pin<Box<dyn Stream<Item = Result<pb::PipelineProgress, Status>> + Send>>>,
        Status,
    > {
        let sid_check = req.get_ref().space_id.trim();
        if sid_check.is_empty() {
            return Err(Status::invalid_argument("space_id must not be empty"));
        }
        self.auth
            .authorize_space(&req, ApiPermissions::ADMIN, sid_check)?;
        let inner = req.into_inner();
        if !inner.dsn.trim().is_empty() {
            self.auth.validate_remote_target(&inner.dsn)?;
        }
        let sid = inner.space_id.trim().to_string();

        // Single-flight per-space guard: reject duplicate concurrent pipeline clicks immediately!
        let lock = self.space_pipeline_mutex(&sid)?;
        let Ok(owned_guard) = lock.try_lock_owned() else {
            return Err(Status::already_exists(format!(
                "pipeline is already running for space '{}'",
                sid
            )));
        };

        let engine = if inner.engine.trim().is_empty() {
            self.default_engine.clone()
        } else {
            Engine::parse_str(&inner.engine).map_err(tg_err_to_grpc_status)?
        };
        let mgr = Arc::clone(&self.space_mgr);
        let (tx, mut rx) = mpsc::channel::<Result<pb::PipelineProgress, Status>>(16);

        tokio::spawn(async move {
            let _hold_single_flight = owned_guard;
            let delay = inner.stage_delay_ms as u64;

            macro_rules! send_stage {
                ($stage:expr, $pct:expr, $msg:expr, $n:expr, $e:expr, $c:expr, $q:expr, $done:expr) => {{
                    if tx.is_closed() {
                        return;
                    }
                    let evt = pb::PipelineProgress {
                        stage: $stage.to_string(),
                        percent: $pct,
                        message: $msg,
                        num_nodes: $n as u64,
                        num_edges: $e as u64,
                        num_communities: $c as u32,
                        modularity: $q,
                        done: $done,
                    };
                    if tx.send(Ok(evt)).await.is_err() {
                        return;
                    }
                    if delay > 0 && !$done {
                        tokio::select! {
                            _ = tx.closed() => return,
                            _ = tokio::time::sleep(std::time::Duration::from_millis(delay)) => {}
                        }
                    }
                }};
            }

            // Stage 1: Load from PostgreSQL (`edges_query` / `vectors_query`) or load existing mounted space
            send_stage!(
                "pull_source",
                10,
                "loading source graph or embeddings".into(),
                0,
                0,
                0,
                0.0,
                false
            );
            if tx.is_closed() {
                return;
            }

            let mgr_load = Arc::clone(&mgr);
            let sid_load = sid.clone();
            let dsn = inner.dsn.clone();
            let edges_query = inner.edges_query.clone();
            let vectors_query = inner.vectors_query.clone();
            let knn_k = if inner.knn_top_k > 0 {
                inner.knn_top_k as usize
            } else {
                16
            };
            let knn_tau = inner.knn_threshold;
            let directed = inner.directed;
            let eng_build = engine.clone();

            let graph_res: Result<(Graph, Option<Graph>), Status> =
                tokio::task::spawn_blocking(move || {
                    if !edges_query.trim().is_empty() {
                        let opts = PgEdgeOpts::new().with_directed(directed);
                        let g =
                            tg_runtime::import_pg_with(&dsn, &edges_query, &opts, LoadMode::Auto)
                                .map_err(tg_err_to_grpc_status)?;
                        let knn_g = if !vectors_query.trim().is_empty() {
                            let vecs = load_vectors_pg(&dsn, &vectors_query)
                                .map_err(tg_err_to_grpc_status)?;
                            let bopts = BuildOpts::new(knn_k, knn_tau);
                            Some(
                                vecs.build_cosine_knn_on(&bopts, eng_build)
                                    .map_err(tg_err_to_grpc_status)?,
                            )
                        } else {
                            None
                        };
                        Ok((g, knn_g))
                    } else if !vectors_query.trim().is_empty() {
                        let vecs =
                            load_vectors_pg(&dsn, &vectors_query).map_err(tg_err_to_grpc_status)?;
                        let bopts = BuildOpts::new(knn_k, knn_tau);
                        let g = vecs
                            .build_cosine_knn_on(&bopts, eng_build)
                            .map_err(tg_err_to_grpc_status)?;
                        Ok((g, None))
                    } else {
                        let sp = mgr_load
                            .get_or_wake_space(&sid_load)
                            .map_err(tg_err_to_grpc_status)?;
                        let csr = sp.load().materialize_csr().map_err(tg_err_to_grpc_status)?;
                        Ok((Graph::from_csr(csr), None))
                    }
                })
                .await
                .map_err(|e| Status::internal(format!("pipeline load panicked: {}", e)))
                .and_then(|r| r);

            let (g, knn_opt) = match graph_res {
                Ok(pair) => pair,
                Err(st) => {
                    let _ = tx.send(Err(st)).await;
                    return;
                }
            };

            let n_nodes = g.num_nodes();
            let n_edges = g.num_edges();
            send_stage!(
                "source_ready",
                35,
                format!("loaded {} nodes and {} edges", n_nodes, n_edges),
                n_nodes,
                n_edges,
                0,
                0.0,
                false
            );
            if tx.is_closed() {
                return;
            }

            let g_arc = Arc::new(g);
            let knn_arc = knn_opt.map(Arc::new);

            // Stage 2: Optional PageRank
            let mut pr_scores = None;
            if inner.run_pagerank {
                send_stage!(
                    "pagerank",
                    55,
                    "computing PageRank".into(),
                    n_nodes,
                    n_edges,
                    0,
                    0.0,
                    false
                );
                if tx.is_closed() {
                    return;
                }
                let g_pr = Arc::clone(&g_arc);
                let alpha = if inner.pagerank_alpha > 0.0 {
                    inner.pagerank_alpha
                } else {
                    0.85
                };
                let eng_pr = engine.clone();
                let res = tokio::task::spawn_blocking(move || {
                    g_pr.pagerank_on(alpha, 50, 1e-6, eng_pr)
                        .map_err(tg_err_to_grpc_status)
                })
                .await
                .map_err(|e| Status::internal(format!("PageRank panicked: {}", e)))
                .and_then(|r| r);
                match res {
                    Ok(pr) => pr_scores = Some(pr.scores),
                    Err(st) => {
                        let _ = tx.send(Err(st)).await;
                        return;
                    }
                }
            }

            // Stage 3: Optional Leiden community clustering
            let mut comm_labels: Option<Vec<u32>> = None;
            let mut num_comms = 0_usize;
            let mut modularity = 0.0_f64;
            if inner.run_leiden {
                send_stage!(
                    "leiden",
                    75,
                    "running Leiden community clustering".into(),
                    n_nodes,
                    n_edges,
                    0,
                    0.0,
                    false
                );
                if tx.is_closed() {
                    return;
                }
                let g_ld = Arc::clone(&g_arc);
                let res_gamma = if inner.leiden_resolution > 0.0 {
                    inner.leiden_resolution
                } else {
                    1.0
                };
                let eng_ld = engine.clone();
                let res = tokio::task::spawn_blocking(move || {
                    g_ld.leiden_on(res_gamma, QualityObjective::Modularity, eng_ld)
                        .map_err(tg_err_to_grpc_status)
                })
                .await
                .map_err(|e| Status::internal(format!("Leiden panicked: {}", e)))
                .and_then(|r| r);
                match res {
                    Ok(c) => {
                        num_comms = c.num_communities;
                        modularity = c.modularity;
                        comm_labels = Some(c.labels);
                    }
                    Err(st) => {
                        let _ = tx.send(Err(st)).await;
                        return;
                    }
                }
            }

            if tx.is_closed() {
                return;
            }

            // Stage 4: Optional PostgreSQL COPY write-back + atomic SpaceManager mount
            send_stage!(
                "finalize",
                90,
                "writing results and publishing space snapshot".into(),
                n_nodes,
                n_edges,
                num_comms,
                modularity,
                false
            );
            if tx.is_closed() {
                return;
            }

            let dsn_out = inner.dsn.clone();
            let scores_tbl = inner.scores_out_table.clone();
            let comm_tbl = inner.communities_out_table.clone();
            let knn_tbl = inner.knn_edges_out_table.clone();
            let applied_seq = inner.applied_seq;
            let pg_tpl = inner.pg_delta_query_template.clone();
            let sid_mount = sid.clone();

            let fin_res = tokio::task::spawn_blocking(move || -> Result<(), Status> {
                if !dsn_out.trim().is_empty() {
                    if !scores_tbl.trim().is_empty()
                        && let Some(ref sc) = pr_scores
                    {
                        export_node_scores_pg(&g_arc, &dsn_out, &scores_tbl, sc)
                            .map_err(tg_err_to_grpc_status)?;
                    }
                    if !comm_tbl.trim().is_empty()
                        && let Some(ref lb) = comm_labels
                    {
                        export_node_labels_pg(&g_arc, &dsn_out, &comm_tbl, lb)
                            .map_err(tg_err_to_grpc_status)?;
                    }
                    if !knn_tbl.trim().is_empty()
                        && let Some(ref kg) = knn_arc
                    {
                        export_pg(kg, &dsn_out, &knn_tbl).map_err(tg_err_to_grpc_status)?;
                    }
                }
                if !inner.edges_query.trim().is_empty() || !inner.vectors_query.trim().is_empty() {
                    let csr = g_arc.as_csr().map_err(tg_err_to_grpc_status)?.clone();
                    let dsn_opt = (!dsn_out.trim().is_empty()).then_some(dsn_out);
                    let tpl_opt = (!pg_tpl.trim().is_empty()).then_some(pg_tpl);
                    let _ = mgr
                        .mount_space(&sid_mount, csr, applied_seq, dsn_opt, tpl_opt)
                        .map_err(tg_err_to_grpc_status)?;
                }
                Ok(())
            })
            .await
            .map_err(|e| Status::internal(format!("pipeline finalize panicked: {}", e)))
            .and_then(|r| r);

            if let Err(st) = fin_res {
                let _ = tx.send(Err(st)).await;
                return;
            }

            send_stage!(
                "done",
                100,
                "pipeline completed".into(),
                n_nodes,
                n_edges,
                num_comms,
                modularity,
                true
            );
        });

        let out_stream = futures_util::stream::unfold(
            std::mem::replace(&mut rx, mpsc::channel(1).1),
            |mut r| async move {
                let item = r.recv().await?;
                Some((item, r))
            },
        );
        Ok(Response::new(Box::pin(out_stream)))
    }

    pub async fn handle_create_token(
        &self,
        req: Request<pb::CreateTokenRequest>,
    ) -> Result<Response<pb::CreateTokenResponse>, Status> {
        self.auth
            .authenticate_business(&req, ApiPermissions::TOKEN_MANAGE)?;
        let inner = req.into_inner();
        let ttl = (inner.ttl_sec > 0).then_some(inner.ttl_sec);
        let issued = self
            .auth
            .create_scoped_token(&inner.name, &inner.role, &inner.space_patterns, ttl)
            .map_err(tg_err_to_grpc_status)?;
        Ok(Response::new(pb::CreateTokenResponse {
            token: issued.raw_token,
            info: Some(to_token_info_proto(issued.record)),
        }))
    }

    pub async fn handle_list_tokens(
        &self,
        req: Request<pb::ListTokensRequest>,
    ) -> Result<Response<pb::ListTokensResponse>, Status> {
        self.auth
            .authenticate_business(&req, ApiPermissions::TOKEN_MANAGE)?;
        let tokens = self
            .auth
            .list_scoped_tokens()
            .into_iter()
            .map(to_token_info_proto)
            .collect();
        Ok(Response::new(pb::ListTokensResponse { tokens }))
    }

    pub async fn handle_revoke_token(
        &self,
        req: Request<pb::RevokeTokenRequest>,
    ) -> Result<Response<pb::RevokeTokenResponse>, Status> {
        self.auth
            .authenticate_business(&req, ApiPermissions::TOKEN_MANAGE)?;
        let tid = req.into_inner().token_id;
        let revoked = self
            .auth
            .revoke_scoped_token(&tid)
            .map_err(tg_err_to_grpc_status)?;
        Ok(Response::new(pb::RevokeTokenResponse {
            token_id: tid,
            revoked,
        }))
    }
}

// ============================================================================
// TONIC `NamedService` + `tower::Service` ROUTER FOR `TideGraphService`
// ============================================================================

/// Tonic gRPC server wrapper for [`TideGraphGrpcService`] (`tidegraph.v1.TideGraphService`).
#[derive(Clone)]
pub struct TideGraphServiceServer {
    inner: TideGraphGrpcService,
    max_decoding_message_size: usize,
    max_encoding_message_size: usize,
}

impl TideGraphServiceServer {
    pub fn new(inner: TideGraphGrpcService) -> Self {
        Self {
            inner,
            max_decoding_message_size: 256 * 1024 * 1024,
            max_encoding_message_size: 256 * 1024 * 1024,
        }
    }

    pub fn max_decoding_message_size(mut self, limit: usize) -> Self {
        self.max_decoding_message_size = limit;
        self
    }

    pub fn max_encoding_message_size(mut self, limit: usize) -> Self {
        self.max_encoding_message_size = limit;
        self
    }
}

impl NamedService for TideGraphServiceServer {
    const NAME: &'static str = "tidegraph.v1.TideGraphService";
}

macro_rules! dispatch_unary {
    ($svc:expr, $max_dec:expr, $max_enc:expr, $req:expr, $req_ty:ty, $resp_ty:ty, $method:ident) => {{
        struct Handler(TideGraphGrpcService);
        impl UnaryService<$req_ty> for Handler {
            type Response = $resp_ty;
            type Future = Pin<Box<dyn Future<Output = Result<Response<$resp_ty>, Status>> + Send>>;
            fn call(&mut self, request: Request<$req_ty>) -> Self::Future {
                let s = self.0.clone();
                Box::pin(async move { s.$method(request).await })
            }
        }
        let mut g = Grpc::new(ProstCodec::<$resp_ty, $req_ty>::default())
            .max_decoding_message_size($max_dec)
            .max_encoding_message_size($max_enc);
        Box::pin(async move { Ok(g.unary(Handler($svc), $req).await) })
    }};
}

impl Service<http::Request<BoxBody>> for TideGraphServiceServer {
    type Response = http::Response<BoxBody>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<BoxBody>) -> Self::Future {
        let inner = self.inner.clone();
        let max_dec = self.max_decoding_message_size;
        let max_enc = self.max_encoding_message_size;

        match req.uri().path() {
            "/tidegraph.v1.TideGraphService/Ping" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::PingRequest,
                    pb::PingResponse,
                    handle_ping
                )
            }
            "/tidegraph.v1.TideGraphService/MountSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::MountSpaceRequest,
                    pb::SpaceInfo,
                    handle_mount_space
                )
            }
            "/tidegraph.v1.TideGraphService/UnmountSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::UnmountSpaceRequest,
                    pb::UnmountSpaceResponse,
                    handle_unmount_space
                )
            }
            "/tidegraph.v1.TideGraphService/GetSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::GetSpaceRequest,
                    pb::SpaceInfo,
                    handle_get_space
                )
            }
            "/tidegraph.v1.TideGraphService/ListSpaces" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ListSpacesRequest,
                    pb::ListSpacesResponse,
                    handle_list_spaces
                )
            }
            "/tidegraph.v1.TideGraphService/HibernateSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::HibernateSpaceRequest,
                    pb::HibernateSpaceResponse,
                    handle_hibernate_space
                )
            }
            "/tidegraph.v1.TideGraphService/InternSpaceNodes" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::InternSpaceNodesRequest,
                    pb::InternSpaceNodesResponse,
                    handle_intern_space_nodes
                )
            }
            "/tidegraph.v1.TideGraphService/ResolveSpaceNodes" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ResolveSpaceNodesRequest,
                    pb::ResolveSpaceNodesResponse,
                    handle_resolve_space_nodes
                )
            }
            "/tidegraph.v1.TideGraphService/ApplyDelta" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ApplyDeltaRequest,
                    pb::SpaceInfo,
                    handle_apply_delta
                )
            }
            "/tidegraph.v1.TideGraphService/SyncSpaceDelta" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::SyncSpaceDeltaRequest,
                    pb::SpaceInfo,
                    handle_sync_space_delta
                )
            }
            "/tidegraph.v1.TideGraphService/CompactSpace" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::CompactSpaceRequest,
                    pb::CompactSpaceResponse,
                    handle_compact_space
                )
            }
            "/tidegraph.v1.TideGraphService/QueryContextSubgraph" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ContextSubgraphRequest,
                    pb::ContextSubgraphResponse,
                    handle_query_context_subgraph
                )
            }
            "/tidegraph.v1.TideGraphService/QueryCausalSubgraph" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::CausalSubgraphRequest,
                    pb::CausalSubgraphResponse,
                    handle_query_causal_subgraph
                )
            }
            "/tidegraph.v1.TideGraphService/CreateToken" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::CreateTokenRequest,
                    pb::CreateTokenResponse,
                    handle_create_token
                )
            }
            "/tidegraph.v1.TideGraphService/ListTokens" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::ListTokensRequest,
                    pb::ListTokensResponse,
                    handle_list_tokens
                )
            }
            "/tidegraph.v1.TideGraphService/RevokeToken" => {
                dispatch_unary!(
                    inner,
                    max_dec,
                    max_enc,
                    req,
                    pb::RevokeTokenRequest,
                    pb::RevokeTokenResponse,
                    handle_revoke_token
                )
            }
            "/tidegraph.v1.TideGraphService/RunPGPipeline" => {
                struct StreamHandler(TideGraphGrpcService);
                impl ServerStreamingService<pb::RunPgPipelineRequest> for StreamHandler {
                    type Response = pb::PipelineProgress;
                    type ResponseStream =
                        Pin<Box<dyn Stream<Item = Result<pb::PipelineProgress, Status>> + Send>>;
                    type Future = Pin<
                        Box<
                            dyn Future<Output = Result<Response<Self::ResponseStream>, Status>>
                                + Send,
                        >,
                    >;
                    fn call(&mut self, request: Request<pb::RunPgPipelineRequest>) -> Self::Future {
                        let s = self.0.clone();
                        Box::pin(async move { s.handle_run_pg_pipeline(request).await })
                    }
                }
                let mut g = Grpc::new(
                    ProstCodec::<pb::PipelineProgress, pb::RunPgPipelineRequest>::default(),
                )
                .max_decoding_message_size(max_dec)
                .max_encoding_message_size(max_enc);
                Box::pin(async move { Ok(g.server_streaming(StreamHandler(inner), req).await) })
            }
            _ => Box::pin(async move {
                let mut resp = http::Response::new(tonic::body::empty_body());
                *resp.status_mut() = http::StatusCode::OK;
                resp.headers_mut().insert(
                    http::header::CONTENT_TYPE,
                    http::HeaderValue::from_static("application/grpc"),
                );
                resp.headers_mut()
                    .insert("grpc-status", http::HeaderValue::from_static("12"));
                Ok(resp)
            }),
        }
    }
}
