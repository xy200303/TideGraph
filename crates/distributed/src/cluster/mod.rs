//! Distributed cluster configuration, connection handle, and `BackendRegistry` plugin.

mod handle;
mod options;
mod plugin;

pub(crate) use crate::coordinator::fanout_peers;
pub use handle::{
    ClusterHandle, PullPartitioning, connect_cluster, connect_cluster_with_options,
    register_inproc_cluster, register_inproc_cluster_with_engine,
    register_inproc_cluster_with_pull_policy,
};
pub use options::ClusterOptions;
pub(crate) use plugin::ClusterMode;
pub use plugin::DistributedClusterPlugin;
