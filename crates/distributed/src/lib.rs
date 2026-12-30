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
mod coordinator;
mod device;
mod jobs;
mod memory;
pub mod ops;
pub mod partitioner;
pub mod protocol;
#[cfg(feature = "flight")]
pub mod remote;
pub use ops::rank::PullStats;
pub use ops::topk::TopKStats;
pub use ops::wcc::WccStats;
pub mod transport;
pub use protocol::wire;

pub use cluster::{
    ClusterHandle, ClusterOptions, DistributedClusterPlugin, PullPartitioning, connect_cluster,
    connect_cluster_with_options, register_inproc_cluster, register_inproc_cluster_with_engine,
    register_inproc_cluster_with_pull_policy,
};
pub use partitioner::{
    GraphPartitionShard, Partitioner, RangePartitioner, ShuffleStage1State, VertexCut2DGrid,
    build_shard_stage1_from_shuffled_edges, finalize_shuffled_shard,
    load_partition_shard_from_catalog, load_partition_shard_from_uri,
};
pub use protocol::{
    MAX_FLIGHT_WORKER_MSG_BYTES, MountStats, RESP_ERR, RESP_ERR_BACKEND_UNAVAILABLE,
    RESP_ERR_BACKEND_UNSUPPORTED, RESP_ERR_INVALID_ARG, RESP_OK, WORKER_EXCHANGE_CMD, WorkerServer,
    WorkerState, WorkerStorage, decode_exchange_meta, encode_exchange_meta, normalize_peer_addr,
};
pub use transport::{
    InProcTransport, ReduceOp, TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL,
    TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT, TRAFFIC_MODEL_MULTILEVEL_LEIDEN,
    TRAFFIC_MODEL_PARTITION_INSTALL, TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY,
    TRAFFIC_MODEL_REMOTE_BIPARTITE, TRAFFIC_MODEL_REMOTE_HITS, TRAFFIC_MODEL_REMOTE_NEIGHBORS,
    TRAFFIC_MODEL_REMOTE_PATHS, TRAFFIC_MODEL_REMOTE_PULL, TRAFFIC_MODEL_REMOTE_TOP_K,
    TRAFFIC_MODEL_REMOTE_TRIANGLES, TRAFFIC_MODEL_REMOTE_WCC, TRAFFIC_MODEL_SHARED_MOUNT,
    TRAFFIC_MODEL_SHARED_TOP_K, TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE, TrafficModel, Transport,
    TransportStats,
};

/// True when `tg-distributed` was compiled with `--features flight` (`Apache Arrow Flight` gRPC mesh).
#[inline]
pub const fn has_flight_transport() -> bool {
    cfg!(feature = "flight")
}
