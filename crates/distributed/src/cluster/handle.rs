//! Registered cluster handle (`ClusterHandle`) and Flight / in-process connection constructors.

use super::options::ClusterOptions;
use super::plugin::{ClusterMode, DistributedClusterPlugin};
use crate::TransportStats;
use crate::protocol::{PeerConnectionPool, mount, normalize_peer_addr};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tg_backend::{BackendPlugins, BackendRegistration, Engine, PageRankResult};
use tg_core::{ContextSubgraphOpts, ContextSubgraphResult, CsrGraph, Error, Result};
use tg_model::GraphView;
use tg_runtime::ensure_builtin_backends;

/// Ownership policy for in-process resident PageRank, PPR, Eigenvector and Katz.
/// Disk mounts and network workers use their stored uniform ownership.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PullPartitioning {
    #[default]
    Uniform,
    /// Partition contiguous ranges by incoming edge count plus one per row.
    IncomingWork,
}

/// Active handle to a registered `tg-distributed` cluster plugin.
#[derive(Clone)]
pub struct ClusterHandle {
    pub(crate) registration: BackendRegistration,
    pub(crate) plugin: Arc<DistributedClusterPlugin>,
}

impl std::fmt::Debug for ClusterHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterHandle")
            .field("name", &self.plugin.name)
            .field("world_size", &self.world_size())
            .finish()
    }
}

impl ClusterHandle {
    fn publish(
        plugin: Arc<DistributedClusterPlugin>,
        expected: Option<&BackendRegistration>,
    ) -> Result<Self> {
        let group = BackendPlugins::analytics(plugin.clone());
        let registry = tg_backend::global_registry();
        let registration = match expected {
            None => registry.register(group)?,
            Some(previous) => registry.replace(previous, group)?,
        };
        Ok(Self {
            plugin,
            registration,
        })
    }

    pub fn registration(&self) -> &BackendRegistration {
        &self.registration
    }

    /// Remove only this installation. A stale handle cannot remove its successor.
    pub fn unregister(&self) -> bool {
        tg_backend::unregister_plugin(&self.registration)
    }

    /// Publish the new owner set only if this handle is still current.
    pub fn replace_inproc(&self, world_size: usize, local_engine: Engine) -> Result<Self> {
        inproc(
            world_size,
            Some(self.name()),
            local_engine,
            self.plugin.pull_partitioning,
            Some(&self.registration),
        )
    }

    pub fn replace_peers(&self, mut opts: ClusterOptions) -> Result<Self> {
        if opts.name.is_none() {
            opts.name = Some(self.name().into());
        }
        connect(opts, Some(&self.registration))
    }

    /// Registered backend name (e.g. `"distributed"`).
    pub fn name(&self) -> &str {
        &self.plugin.name
    }

    /// Return [`Engine::Named`] selecting this cluster.
    pub fn engine(&self) -> Engine {
        Engine::named(&self.plugin.name)
    }

    /// Number of workers in this cluster.
    pub fn world_size(&self) -> usize {
        self.plugin.world_size()
    }

    /// Peer TCP addresses (empty for `inproc` clusters).
    pub fn peers(&self) -> &[String] {
        match &self.plugin.mode {
            ClusterMode::InProc { .. } => &[],
            ClusterMode::TcpPeers { pool } => pool.peers(),
        }
    }

    /// Verify connectivity (and token authentication, if configured) to every worker.
    pub fn ping_all(&self) -> Result<()> {
        self.plugin.probe()
    }

    /// Logical Top-K payloads on this cluster. See stats() for retries and framing.
    pub fn top_k_stats(&self) -> crate::TopKStats {
        *self
            .plugin
            .top_k_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Cumulative pull counters. Logical boundary bytes also count shared-memory reads.
    pub fn pull_stats(&self) -> crate::PullStats {
        *self
            .plugin
            .pull_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Cumulative partition sizes and logical payload on successful WCC jobs.
    pub fn wcc_stats(&self) -> crate::WccStats {
        *self
            .plugin
            .wcc_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Cumulative unthrottled byte and message telemetry across jobs run on this cluster handle.
    pub fn stats(&self) -> TransportStats {
        self.plugin.stats()
    }

    /// Peer releases without an acknowledgement. A lost response does
    /// not prove that the worker still holds the partition.
    pub fn release_failures(&self) -> u64 {
        self.plugin.release_failures.load(Ordering::Relaxed)
    }

    /// Partition raw unpartitioned edges `(src, dst, weight)` across workers via 2-stage
    /// distributed owner shuffle (`TRAFFIC_MODEL_TWO_STAGE_HASH_SHUFFLE`) and execute Pull PageRank
    /// without constructing a single-machine `CsrGraph`.
    pub fn pagerank_shuffled_edges(
        &self,
        num_nodes: usize,
        edges: &[(u32, u32, f32)],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        self.plugin
            .pagerank_on_shuffled_edges(num_nodes, edges, alpha, max_iters, tol_l1)
    }

    /// Run Pull PageRank from an immutable GraphAr dataset. Flight workers
    /// require an exact authorized object URI. Each worker scans the input
    /// twice and keeps only its own CSR, CSC and remote source mapping.
    pub fn pagerank_graphar_uri(
        &self,
        uri: &str,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        self.plugin
            .pagerank_on_graphar_uri(uri, alpha, max_iters, tol_l1)
    }

    /// Extract a `hops`-hop local induced subgraph across partitioned shards by contacting ONLY
    /// workers owning active frontier vertices (`TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT`).
    pub fn distributed_subgraph(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        hops: usize,
    ) -> Result<CsrGraph> {
        self.plugin.distributed_subgraph(g, seeds, hops)
    }

    /// Extract a hub-damped, budget-bounded `ContextSubgraph` across partitioned shards by
    /// pushing local PPR mass only across active frontier owners (`TRAFFIC_MODEL_DISTRIBUTED_SUBGRAPH_FANOUT`).
    pub fn distributed_context_subgraph(
        &self,
        g: &GraphView<'_>,
        opts: &ContextSubgraphOpts,
    ) -> Result<ContextSubgraphResult> {
        self.plugin.distributed_context_subgraph(g, opts)
    }
}

/// Connect to a list of single-process `tidegraphd` TCP worker endpoints and register the cluster
/// into [`tg_backend::BackendRegistry`] under `name` (defaults to `"distributed"`).
pub fn connect_cluster(peers: Vec<String>, name: Option<&str>) -> Result<ClusterHandle> {
    connect_cluster_with_options(ClusterOptions {
        peers,
        name: name.map(str::to_owned),
        ..ClusterOptions::default()
    })
}

/// Connect to a TCP `tidegraphd` cluster with explicit [`ClusterOptions`] (auth token, checkpoints, custom name).
pub fn connect_cluster_with_options(opts: ClusterOptions) -> Result<ClusterHandle> {
    connect(opts, None)
}

fn connect(opts: ClusterOptions, expected: Option<&BackendRegistration>) -> Result<ClusterHandle> {
    ensure_builtin_backends()?;
    if opts.peers.is_empty() {
        return Err(Error::InvalidArgument(
            "connect_cluster requires at least one worker host:port".into(),
        ));
    }
    let clean_peers = opts
        .peers
        .iter()
        .map(|p| normalize_peer_addr(p).map(str::to_owned))
        .collect::<Result<Vec<_>>>()?;

    let resolved_token = opts.auth_token.or_else(|| {
        std::env::var("TIDEGRAPH_JOIN_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });

    let backend_name = opts
        .name
        .as_deref()
        .unwrap_or("distributed")
        .trim()
        .to_ascii_lowercase();
    let pool = Arc::new(PeerConnectionPool::new(clean_peers, resolved_token)?);
    let plugin = Arc::new(DistributedClusterPlugin {
        name: backend_name,
        pull_partitioning: PullPartitioning::Uniform,
        mode: ClusterMode::TcpPeers { pool },
        shared_root: opts
            .shared_root
            .as_deref()
            .map(mount::directory)
            .transpose()?,
        checkpoint_dir: opts.checkpoint_dir,
        checkpoint_interval: opts.checkpoint_interval.max(1),
        tx_bytes: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
        messages_sent: AtomicU64::new(0),
        release_failures: AtomicU64::new(0),
        top_k_stats: Default::default(),
        pull_stats: std::sync::Mutex::default(),
        wcc_stats: std::sync::Mutex::default(),
    });
    ClusterHandle::publish(plugin, expected)
}

/// Register a zero-network in-process distributed cluster of `world_size` virtual workers
/// under `name` (defaults to `"distributed"`), executing each shard on CPU.
pub fn register_inproc_cluster(world_size: usize, name: Option<&str>) -> Result<ClusterHandle> {
    register_inproc_cluster_with_engine(world_size, name, Engine::Cpu)
}

/// Register a zero-network in-process distributed cluster of `world_size` virtual workers
/// under `name` (defaults to `"distributed"`), executing each worker shard
/// on `local_engine` (e.g. [`Engine::Cpu`], [`Engine::Gpu`], [`Engine::GpuWgpu`], or [`Engine::Auto`]).
pub fn register_inproc_cluster_with_engine(
    world_size: usize,
    name: Option<&str>,
    local_engine: Engine,
) -> Result<ClusterHandle> {
    register_inproc_cluster_with_pull_policy(
        world_size,
        name,
        local_engine,
        PullPartitioning::Uniform,
    )
}

pub fn register_inproc_cluster_with_pull_policy(
    world_size: usize,
    name: Option<&str>,
    local_engine: Engine,
    policy: PullPartitioning,
) -> Result<ClusterHandle> {
    inproc(world_size, name, local_engine, policy, None)
}

fn inproc(
    world_size: usize,
    name: Option<&str>,
    local_engine: Engine,
    pull_partitioning: PullPartitioning,
    expected: Option<&BackendRegistration>,
) -> Result<ClusterHandle> {
    ensure_builtin_backends()?;
    if world_size == 0 {
        return Err(Error::InvalidArgument("world_size must be >= 1".into()));
    }
    let backend_name = name.unwrap_or("distributed").trim().to_ascii_lowercase();
    let plugin = Arc::new(DistributedClusterPlugin {
        name: backend_name,
        pull_partitioning,
        mode: ClusterMode::InProc {
            world_size,
            local_engine,
        },
        shared_root: None,
        checkpoint_dir: None,
        checkpoint_interval: 10,
        tx_bytes: AtomicU64::new(0),
        rx_bytes: AtomicU64::new(0),
        messages_sent: AtomicU64::new(0),
        release_failures: AtomicU64::new(0),
        top_k_stats: Default::default(),
        pull_stats: std::sync::Mutex::default(),
        wcc_stats: std::sync::Mutex::default(),
    });
    ClusterHandle::publish(plugin, expected)
}
