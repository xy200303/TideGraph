//! `tg-distributed`: Single-process, zero-daemon peer-to-peer distributed graph engine.
//!
//! Provides:
//! - [`Partitioner`] & [`RangePartitioner`]: 1:1 GraphAr-aligned partitioning with sparse boundary tables.
//! - [`Transport`] & [`InProcTransport`]: Unthrottled P2P message exchange + $O(\log P)$ reductions with [`TransportStats`].
//! - [`WorkerServer`]: Lightweight single-process raw-TCP worker (`tidegraphd --listen 0.0.0.0:7687`).
//! - [`connect_cluster`] & [`register_inproc_cluster`]: Mounts distributed execution into [`tg_backend::BackendRegistry`].

pub mod cluster;
pub mod partitioner;
pub mod protocol;
pub mod transport;

pub use cluster::{
    ClusterHandle, DistributedClusterPlugin, connect_cluster, register_inproc_cluster,
};
pub use partitioner::{GraphPartitionShard, Partitioner, RangePartitioner};
pub use protocol::{WorkerServer, normalize_peer_addr};
pub use transport::{InProcTransport, ReduceOp, TrafficModel, Transport, TransportStats};
