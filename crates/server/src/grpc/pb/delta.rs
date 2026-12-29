//! Incremental delta append, sync, and compaction Protobuf v3 messages.

use super::common::{DeltaEdge, EdgeKey, NodeTypeEntry, SpaceInfo};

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
