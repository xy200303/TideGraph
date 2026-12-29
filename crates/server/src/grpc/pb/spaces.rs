//! Space lifecycle and node-dictionary Protobuf v3 messages.

use super::common::{DeltaEdge, NodeTypeEntry, SpaceInfo};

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
