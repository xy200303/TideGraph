//! Server-streaming PostgreSQL pipeline Protobuf v3 messages.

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
