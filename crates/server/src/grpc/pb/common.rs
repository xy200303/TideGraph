//! Common Protobuf v3 messages (`Ping*`, `SpaceInfo`, `DeltaEdge`, `EdgeKey`, `NodeTypeEntry`).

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
