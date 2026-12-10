//! Unified Execution Context and Ping-Pong double-buffered tile scheduler
//! bridging local in-memory, local NVMe `mmap` out-of-core, and multi-node Arrow Flight rings.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use tidegraph_analytics::{
    compute_implicit_ppr, compute_leiden, compute_pagerank, compute_wcc_cpu_rayon,
    AnalyticsBackend, CommunityResult, ImplicitPprResult, PageRankResult,
};
use tidegraph_core::{
    encode_idf_rarity_csr, encode_idf_rarity_strings, load_edges_csv, load_entity_sets_csv,
    load_entity_sets_parquet, load_graphar, load_tile_arrow_ipc_mmap, save_graphar,
    save_tile_arrow_ipc, BipartiteEntitySets, CsrSimGraph, EntityTileShard, Result, TideGraphError,
};
use tidegraph_kernels::{
    fused_jaccard_topk_inplace, ComputeDevice, SimilarityMode, TopKHeapWorkspace,
};

use crate::checkpoint::CheckpointManifest;
use crate::flight_ring::pull_ring_shard_flight;
use crate::rate_limiter::TokenBucketLimiter;

/// Cluster topology configuration for [`Context`].
#[derive(Debug, Clone)]
pub enum ClusterMode {
    /// Zero-network single-node execution (in-memory or local NVMe out-of-core double buffering).
    Local,
    /// Unidirectional Arrow Flight ring across `peer_urls` (e.g. `["http://127.0.0.1:9001", ...]`).
    FlightRing {
        /// Ordered ring peer endpoints (`rank -> url`), where each peer hosts shard `tile_id == rank`.
        peer_urls: Vec<String>,
        /// Zero-based rank of the current worker in `peer_urls`.
        local_rank: usize,
    },
}

/// Configuration parameters for a TideGraph [`Context`].
#[derive(Debug, Clone)]
pub struct ContextConfig {
    /// Cluster execution mode (`Local` vs `FlightRing`).
    pub cluster: ClusterMode,
    /// Compute hardware target (`Auto`, `CpuSimd`, `CpuRoaring`, `Gpu`).
    pub device: ComputeDevice,
    /// Analytics plugin preference (`Auto`, `CpuRayon`, `PluginCuGraph`, `PluginHipGraph`, `PluginGraphBlas`).
    pub analytics_backend: AnalyticsBackend,
    /// Hard outbound/inbound NIC bandwidth cap in bytes/second (`0` = unlimited).
    pub max_net_bw_bps: u64,
    /// Default number of nodes per streaming tile (`tile_nodes`).
    pub tile_nodes: usize,
    /// Optional local NVMe directory for Arrow IPC `mmap` double-buffered staging & checkpoints.
    pub work_dir: Option<PathBuf>,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            cluster: ClusterMode::Local,
            device: ComputeDevice::Auto,
            analytics_backend: AnalyticsBackend::Auto,
            max_net_bw_bps: 150 * 1024 * 1024, // 150 MiB/s safe default for shared LAN switches
            tile_nodes: 250_000,
            work_dir: None,
        }
    }
}

/// Parameters controlling streaming Top-K Jaccard similarity graph construction.
#[derive(Debug, Clone)]
pub struct JaccardBuildOptions {
    /// Maximum highest-similarity neighbors kept per node (`K`).
    pub top_k: usize,
    /// Minimum similarity threshold $\tau \in [0.0, 1.0]$.
    pub threshold_tau: f32,
    /// Exact rarity-prefix filtering (`Exact`) vs 64-byte DOPH 4-bit signature scanning (`ApproxDoph`).
    pub mode: SimilarityMode,
    /// Optional override for tile size (`tile_nodes`); falls back to `ContextConfig::tile_nodes`.
    pub tile_nodes: Option<usize>,
    /// Optional Apache GraphAr output directory path for persistent chunked Parquet output.
    pub save_graphar_dir: Option<PathBuf>,
}

impl Default for JaccardBuildOptions {
    fn default() -> Self {
        Self {
            top_k: 50,
            threshold_tau: 0.3,
            mode: SimilarityMode::Exact,
            tile_nodes: None,
            save_graphar_dir: None,
        }
    }
}

/// Unified TideGraph execution handle decoupling cluster topology and hardware selection from graph logic.
#[derive(Clone)]
pub struct Context {
    config: ContextConfig,
    rate_limiter: TokenBucketLimiter,
}

impl Context {
    /// Create a new TideGraph [`Context`] after validating configuration parameters.
    pub fn new(config: ContextConfig) -> Result<Self> {
        if config.tile_nodes == 0 {
            return Err(TideGraphError::InvalidArgument(
                "config.tile_nodes must be >= 1".into(),
            ));
        }
        if let ClusterMode::FlightRing {
            ref peer_urls,
            local_rank,
        } = config.cluster
        {
            if peer_urls.is_empty() || local_rank >= peer_urls.len() {
                return Err(TideGraphError::InvalidArgument(
                    "FlightRing requires non-empty peer_urls and local_rank < peer_urls.len()"
                        .into(),
                ));
            }
        }
        let rate_limiter = TokenBucketLimiter::new(config.max_net_bw_bps);
        Ok(Self {
            config,
            rate_limiter,
        })
    }

    /// Borrow active configuration.
    pub fn config(&self) -> &ContextConfig {
        &self.config
    }

    /// Borrow active token-bucket bandwidth limiter.
    pub fn rate_limiter(&self) -> &TokenBucketLimiter {
        &self.rate_limiter
    }

    /// Encode in-memory string entity sets (e.g. patent IDs and gene/target lists) with rarity ordering.
    pub fn encode_string_sets(
        &self,
        node_names: &[String],
        entity_sets: &[Vec<String>],
        weighted_idf: bool,
    ) -> Result<BipartiteEntitySets> {
        encode_idf_rarity_strings(node_names, entity_sets, weighted_idf)
    }

    /// Encode pre-tokenized CSR integer entity sets (`indptr`, `indices`) with rarity ordering.
    pub fn encode_csr_sets(
        &self,
        num_nodes: usize,
        raw_indptr: &[i64],
        raw_indices: &[u32],
        weighted_idf: bool,
    ) -> Result<BipartiteEntitySets> {
        encode_idf_rarity_csr(num_nodes, raw_indptr, raw_indices, weighted_idf)
    }

    /// Load and rarity-encode entity sets from a Parquet file on disk.
    pub fn load_entity_sets(
        &self,
        parquet_path: &Path,
        node_col: &str,
        entities_col: &str,
        weighted_idf: bool,
    ) -> Result<BipartiteEntitySets> {
        load_entity_sets_parquet(parquet_path, node_col, entities_col, weighted_idf)
    }

    /// Load and rarity-encode sparse node-feature sets from a 2-column CSV file (`node_id,f1|f2|f3`).
    pub fn load_entity_sets_csv(
        &self,
        csv_path: &Path,
        has_header: bool,
        delimiter: u8,
        item_sep: char,
        weighted_idf: bool,
    ) -> Result<BipartiteEntitySets> {
        load_entity_sets_csv(csv_path, has_header, delimiter, item_sep, weighted_idf)
    }

    /// Load a general graph directly from a CSV edge list (`src,dst` or `src,dst,weight`).
    pub fn load_edges_csv(
        &self,
        csv_path: &Path,
        has_header: bool,
        delimiter: u8,
        directed: bool,
    ) -> Result<CsrSimGraph> {
        load_edges_csv(csv_path, has_header, delimiter, directed)
    }

    /// Build a [`CsrSimGraph`] directly from an in-memory `(src, dst, weight)` edge slice.
    pub fn build_graph_from_edges(
        &self,
        num_nodes_hint: Option<usize>,
        edges: &[(u32, u32, f32)],
        directed: bool,
    ) -> Result<CsrSimGraph> {
        CsrSimGraph::from_edges(num_nodes_hint, edges, directed)
    }

    /// Load a persisted [`CsrSimGraph`] from an Apache GraphAr directory.
    pub fn load_graphar(&self, root_dir: &Path) -> Result<CsrSimGraph> {
        load_graphar(root_dir)
    }

    /// Build a Top-K Jaccard similarity graph using Ping-Pong double-buffered tile streaming
    /// (local in-memory, local NVMe `mmap` out-of-core, or Arrow Flight unidirectional ring).
    pub fn build_jaccard_graph(
        &self,
        bipartite: &BipartiteEntitySets,
        opts: &JaccardBuildOptions,
    ) -> Result<CsrSimGraph> {
        if opts.top_k == 0 {
            return Err(TideGraphError::InvalidArgument(
                "opts.top_k must be >= 1".into(),
            ));
        }
        if !(0.0..=1.0).contains(&opts.threshold_tau) {
            return Err(TideGraphError::InvalidArgument(format!(
                "opts.threshold_tau {} must lie in [0.0, 1.0]",
                opts.threshold_tau
            )));
        }

        let tile_nodes = opts.tile_nodes.unwrap_or(self.config.tile_nodes).max(1);
        if bipartite.num_nodes == 0 {
            let empty = CsrSimGraph::new(0, vec![0], Vec::new(), Vec::new())?;
            if let Some(ref dir) = opts.save_graphar_dir {
                save_graphar(&empty, dir, tile_nodes)?;
            }
            return Ok(empty);
        }

        let graph = match self.config.cluster {
            ClusterMode::Local => self.build_local_ping_pong(bipartite, opts, tile_nodes)?,
            ClusterMode::FlightRing {
                ref peer_urls,
                local_rank,
            } => self.build_flight_ring_partition(bipartite, opts, peer_urls, local_rank)?,
        };

        if let Some(ref dir) = opts.save_graphar_dir {
            save_graphar(&graph, dir, tile_nodes)?;
        }
        Ok(graph)
    }

    /// Execute projection-free Personalized PageRank directly on the sparse bipartite graph.
    pub fn compute_implicit_ppr(
        &self,
        bipartite: &BipartiteEntitySets,
        seed_nodes: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        compute_implicit_ppr(bipartite, seed_nodes, alpha, max_iters, tol_l1, None)
    }

    /// Execute PageRank over a constructed [`CsrSimGraph`].
    pub fn compute_pagerank(
        &self,
        graph: &CsrSimGraph,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        compute_pagerank(
            graph,
            alpha,
            max_iters,
            tol_l1,
            self.config.analytics_backend,
        )
    }

    /// Execute multi-level Leiden community clustering over a constructed [`CsrSimGraph`].
    pub fn compute_leiden(&self, graph: &CsrSimGraph, resolution: f32) -> Result<CommunityResult> {
        compute_leiden(graph, resolution, 10, self.config.analytics_backend)
    }

    /// Execute parallel Afforest Weakly Connected Components over a constructed [`CsrSimGraph`].
    pub fn compute_wcc(&self, graph: &CsrSimGraph) -> Vec<u32> {
        compute_wcc_cpu_rayon(graph)
    }

    fn build_local_ping_pong(
        &self,
        bipartite: &BipartiteEntitySets,
        opts: &JaccardBuildOptions,
        tile_nodes: usize,
    ) -> Result<CsrSimGraph> {
        let num_tiles = bipartite.num_nodes.div_ceil(tile_nodes);

        // If `work_dir` is configured, stage shards as Arrow IPC `mmap` files + track atomic checkpoints!
        if let Some(ref work_dir) = self.config.work_dir {
            let shard_dir = work_dir.join("arrow_shards");
            let ckpt_dir = work_dir.join("completed_tiles");
            let manifest_path = work_dir.join("manifest.json");

            let mut shard_paths = Vec::with_capacity(num_tiles);
            for t in 0..num_tiles {
                let start = t * tile_nodes;
                let shard = bipartite.slice_tile(start, tile_nodes)?;
                let p = shard_dir.join(format!("shard_{}", t));
                save_tile_arrow_ipc(&shard, &p)?;
                shard_paths.push(p);
            }

            let mut manifest = CheckpointManifest::load_or_init(
                &manifest_path,
                num_tiles,
                tile_nodes,
                opts.top_k,
                opts.threshold_tau,
            )?;

            let mut completed_csr_tiles = Vec::with_capacity(num_tiles);
            for anchor_idx in 0..num_tiles {
                let tile_out_dir = ckpt_dir.join(format!("tile_{}.graphar", anchor_idx));
                if manifest.is_tile_completed(anchor_idx) && tile_out_dir.exists() {
                    let cached_tile = load_graphar(&tile_out_dir)?;
                    completed_csr_tiles.push(cached_tile);
                    continue;
                }

                let anchor_shard = load_tile_arrow_ipc_mmap(&shard_paths[anchor_idx])?;
                let mut workspace = TopKHeapWorkspace::new(
                    anchor_shard.start_node_id,
                    anchor_shard.num_nodes,
                    opts.top_k,
                )?;

                // Ping-Pong Double-Buffered Out-of-Core Stream (`sync_channel(1)` bounds RAM to 2 slots:
                // 1 active slot computing on CPU/GPU + 1 background slot prefetching via `mmap`!).
                let paths_for_reader = shard_paths.clone();
                let (tx, rx) = mpsc::sync_channel::<Result<EntityTileShard>>(1);
                let producer = thread::spawn(move || {
                    for p in &paths_for_reader {
                        let loaded = load_tile_arrow_ipc_mmap(p);
                        if tx.send(loaded).is_err() {
                            break;
                        }
                    }
                });

                let mut io_bytes = 0_u64;
                for incoming_res in rx {
                    let incoming_shard = incoming_res?;
                    io_bytes += incoming_shard.size_bytes() as u64;
                    fused_jaccard_topk_inplace(
                        &anchor_shard,
                        &incoming_shard,
                        &bipartite.idf_weights,
                        opts.threshold_tau,
                        opts.mode,
                        self.config.device,
                        &mut workspace,
                    )?;
                }
                let _ = producer.join();

                let csr_tile = workspace.into_csr_tile()?;
                save_graphar(&csr_tile, &tile_out_dir, csr_tile.num_nodes.max(1))?;
                manifest.mark_tile_completed(&manifest_path, anchor_idx, io_bytes)?;
                completed_csr_tiles.push(csr_tile);
            }

            return CsrSimGraph::concat_tiles(&completed_csr_tiles);
        }

        // Pure in-memory tiled Ping-Pong pipeline (when `work_dir` is None):
        let shards: Vec<EntityTileShard> = (0..num_tiles)
            .map(|t| bipartite.slice_tile(t * tile_nodes, tile_nodes))
            .collect::<Result<Vec<_>>>()?;

        let mut csr_tiles = Vec::with_capacity(num_tiles);
        for anchor_shard in &shards {
            let mut workspace = TopKHeapWorkspace::new(
                anchor_shard.start_node_id,
                anchor_shard.num_nodes,
                opts.top_k,
            )?;

            // Scoped Ping-Pong double-buffered channel overlapping next-shard preparation and compute:
            let csr_tile = thread::scope(|s| -> Result<CsrSimGraph> {
                let (tx, rx) = mpsc::sync_channel::<&EntityTileShard>(1);
                let shards_ref = &shards;
                s.spawn(move || {
                    for incoming in shards_ref {
                        if tx.send(incoming).is_err() {
                            break;
                        }
                    }
                });

                for incoming_shard in rx {
                    fused_jaccard_topk_inplace(
                        anchor_shard,
                        incoming_shard,
                        &bipartite.idf_weights,
                        opts.threshold_tau,
                        opts.mode,
                        self.config.device,
                        &mut workspace,
                    )?;
                }
                workspace.into_csr_tile()
            })?;

            csr_tiles.push(csr_tile);
        }

        CsrSimGraph::concat_tiles(&csr_tiles)
    }

    fn build_flight_ring_partition(
        &self,
        bipartite: &BipartiteEntitySets,
        opts: &JaccardBuildOptions,
        peer_urls: &[String],
        local_rank: usize,
    ) -> Result<CsrSimGraph> {
        let world_size = peer_urls.len();
        let part_nodes = bipartite.num_nodes.div_ceil(world_size);
        let local_start = (local_rank * part_nodes).min(bipartite.num_nodes);
        let anchor_shard = bipartite.slice_tile(local_start, part_nodes)?;

        let mut workspace = TopKHeapWorkspace::new(
            anchor_shard.start_node_id,
            anchor_shard.num_nodes,
            opts.top_k,
        )?;

        // Step 0: compare local anchor shard against itself in memory (zero network traffic!).
        fused_jaccard_topk_inplace(
            &anchor_shard,
            &anchor_shard,
            &bipartite.idf_weights,
            opts.threshold_tau,
            opts.mode,
            self.config.device,
            &mut workspace,
        )?;

        if world_size <= 1 {
            return workspace.into_csr_tile();
        }

        // Steps 1..world_size-1: Unidirectional Ring Pipeline with Ping-Pong prefetch + TokenBucketLimiter!
        let urls_owned = peer_urls.to_vec();
        let limiter = self.rate_limiter.clone();
        let (tx, rx) = mpsc::sync_channel::<Result<EntityTileShard>>(1);

        let prefetch_handle = thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(Err(TideGraphError::Runtime(e.to_string())));
                    return;
                }
            };

            for step in 1..world_size {
                let target_rank = (local_rank + step) % world_size;
                let url = &urls_owned[target_rank];
                let pulled = rt.block_on(pull_ring_shard_flight(
                    url,
                    target_rank as u32,
                    Some(&limiter),
                ));
                if tx.send(pulled).is_err() {
                    break;
                }
            }
        });

        for remote_res in rx {
            let incoming_shard = remote_res?;
            fused_jaccard_topk_inplace(
                &anchor_shard,
                &incoming_shard,
                &bipartite.idf_weights,
                opts.threshold_tau,
                opts.mode,
                self.config.device,
                &mut workspace,
            )?;
        }
        let _ = prefetch_handle.join();

        workspace.into_csr_tile()
    }
}
