//! `tg-distributed`: Peer-to-peer distributed graph engine over standard `Apache Arrow Flight`
//! (`DoExchange` bidirectional streams) and zero-socket `InProcTransport`.
//!
//! Provides:
//! - [`Partitioner`], [`RangePartitioner`], [`VertexCut2DGrid`], [`load_partition_shard_from_catalog`],
//!   [`load_partition_shard_from_uri`], & 2-stage owner shuffle:
//!   1:1 GraphAr-aligned partitioning with sparse boundary tables and $O(N + |E|/P)$ worker streaming.
//! - [`Transport`] & [`InProcTransport`]: Unthrottled P2P message exchange + $O(\log P)$ reductions with [`TransportStats`].
//! - [`WorkerServer`] & [`WorkerState`]: Lightweight single-process `Apache Arrow Flight` worker
//!   (`tidegraphd --listen 0.0.0.0:7687`) with persistent `DoExchange` streams and Bearer token auth.
//! - [`connect_cluster`], [`connect_cluster_with_options`], & [`register_inproc_cluster`]:
//!   Mounts distributed execution (including multi-level coarsening `Leiden`, 2-stage edge shuffle,
//!   and active-owner `ContextSubgraph` fan-out) into [`tg_backend::BackendRegistry`].

pub mod cluster;
pub mod ops;
pub mod partitioner;
pub mod protocol;
pub mod transport;
pub mod wire;

pub use cluster::{
    ClusterHandle, ClusterOptions, DistributedClusterPlugin, connect_cluster,
    connect_cluster_with_options, register_inproc_cluster, register_inproc_cluster_with_engine,
};
pub use partitioner::{
    GraphPartitionShard, Partitioner, RangePartitioner, ShuffleStage1State, VertexCut2DGrid,
    build_shard_stage1_from_shuffled_edges, finalize_shuffled_shard,
    load_partition_shard_from_catalog, load_partition_shard_from_uri,
};
pub use protocol::{
    MAX_FLIGHT_WORKER_MSG_BYTES, RESP_ERR, RESP_ERR_BACKEND_UNAVAILABLE,
    RESP_ERR_BACKEND_UNSUPPORTED, RESP_ERR_INVALID_ARG, RESP_OK, WORKER_EXCHANGE_CMD, WorkerServer,
    WorkerState, decode_exchange_meta, encode_exchange_meta, normalize_peer_addr,
};
pub use transport::{
    InProcTransport, ReduceOp, TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL,
    TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT, TRAFFIC_MODEL_MULTILEVEL_LEIDEN,
    TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY, TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE, TrafficModel,
    Transport, TransportStats,
};

/// True when `tg-distributed` was compiled with `--features flight` (`Apache Arrow Flight` gRPC mesh).
#[inline]
pub const fn has_flight_transport() -> bool {
    cfg!(feature = "flight")
}
