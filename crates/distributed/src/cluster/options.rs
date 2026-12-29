//! Client and coordinator configuration (`ClusterOptions`) for distributed worker pools.

use std::path::PathBuf;

/// Configuration options for connecting to a TCP `tidegraphd` worker cluster.
#[derive(Clone)]
pub struct ClusterOptions {
    /// Worker TCP endpoints (`"host:port"` or `"tcp://host:port"`).
    pub peers: Vec<String>,
    /// Backend registry name (defaults to `"distributed"`).
    pub name: Option<String>,
    /// Optional cluster worker join token; falls back to `TIDEGRAPH_JOIN_TOKEN` env var when `None`.
    pub auth_token: Option<String>,
    /// Private content-addressed job directories under this root hold Arrow IPC checkpoints.
    pub checkpoint_dir: Option<PathBuf>,
    /// Controller root for direct worker reads or new Top-K stages.
    /// Workers grant read and write access independently. None sends owned shards.
    /// When set, errors do not change the installation plan.
    pub shared_root: Option<PathBuf>,
    /// Superstep interval between atomic checkpoints when `checkpoint_dir` is configured (default `10`).
    pub checkpoint_interval: u32,
}

impl std::fmt::Debug for ClusterOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterOptions")
            .field("peer_count", &self.peers.len())
            .field("explicit_token", &self.auth_token.is_some())
            .field("checkpoint_enabled", &self.checkpoint_dir.is_some())
            .field("shared_storage", &self.shared_root.is_some())
            .field("checkpoint_interval", &self.checkpoint_interval)
            .finish_non_exhaustive()
    }
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            peers: Vec::new(),
            name: None,
            auth_token: None,
            checkpoint_dir: None,
            shared_root: None,
            checkpoint_interval: 10,
        }
    }
}
