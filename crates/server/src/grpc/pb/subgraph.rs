//! GraphRAG `ContextSubgraph` and temporal `CausalSubgraph` Protobuf v3 messages.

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
