//! `tg-distributed`: Single-process, zero-daemon peer-to-peer distributed graph engine.
//!
//! Provides:
//! - [`Partitioner`], [`RangePartitioner`], [`VertexCut2DGrid`], & [`load_partition_shard_from_catalog`]:
//!   1:1 GraphAr-aligned partitioning with sparse boundary tables and $O(N + |E|/P)$ worker disk streaming.
//! - [`Transport`] & [`InProcTransport`]: Unthrottled P2P message exchange + $O(\log P)$ reductions with [`TransportStats`].
//! - [`WorkerServer`]: Lightweight single-process raw-TCP worker (`tidegraphd --listen 0.0.0.0:7687`)
//!   with zero-JSON binary [`wire`] framing, persistent connection pooling, and optional token auth.
//! - [`connect_cluster`], [`connect_cluster_with_options`], & [`register_inproc_cluster`]:
//!   Mounts distributed execution into [`tg_backend::BackendRegistry`].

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
    GraphPartitionShard, Partitioner, RangePartitioner, VertexCut2DGrid,
    load_partition_shard_from_catalog,
};
pub use protocol::{WorkerServer, normalize_peer_addr};
pub use transport::{
    InProcTransport, ReduceOp, TRAFFIC_MODEL_BUILD_CUSTOM_KERNEL,
    TRAFFIC_MODEL_PROPAGATE_SPARSE_BOUNDARY, TrafficModel, Transport, TransportStats,
};
