//! Zero-`ctx`, zero-`to_gpu` unified dual-state [`Graph`] (`InMemory` + `DiskScanned`),
//! [`FeatureSet`], [`VectorSet`], [`BuildOpts`], and top-level `import_*` / `scan_*` / `load_*` entry points.

use std::path::{Path, PathBuf};
#[cfg(feature = "gpu")]
use std::sync::RwLock;
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;

use tg_analytics::{
    CommunityResult, HitsResult, ImplicitPprResult, PageRankResult, QualityObjective,
    TriangleResult, compute_articulation_points_and_bridges_cpu, compute_astar_cpu_rustworkx,
    compute_betweenness_centrality_cpu, compute_bfs_cpu_rayon, compute_bfs_ooc_on_demand,
    compute_closeness_or_harmonic_cpu, compute_degree_centrality_cpu_rayon,
    compute_degree_centrality_ooc_stream, compute_eigenvector_centrality_cpu_rayon,
    compute_eigenvector_centrality_ooc_stream, compute_hits_cpu_rayon, compute_hits_ooc_stream,
    compute_implicit_ppr, compute_implicit_ppr_disk_sharded, compute_k_core_cpu,
    compute_k_core_ooc_stream, compute_katz_centrality_cpu_rayon,
    compute_katz_centrality_ooc_stream, compute_leiden_with_objective_cpu_rayon,
    compute_louvain_cpu_rayon, compute_lpa_cpu_rayon, compute_lpa_ooc_stream, compute_mst_cpu,
    compute_pagerank_cpu_rayon, compute_pagerank_ooc_stream, compute_ppr_cpu_rayon,
    compute_ppr_ooc_stream, compute_scc_cpu_tarjan, compute_sssp_cpu_rayon,
    compute_sssp_ooc_on_demand, compute_toposort_cpu, compute_toposort_ooc_stream,
    compute_triangles_cpu_rayon, compute_wcc_cpu_rayon, compute_wcc_ooc_stream,
};
#[cfg(feature = "gpu")]
use tg_analytics::{GpuCsrHandle, ensure_gpu_device_available};
use tg_core::{
    ArrowCsrView, BipartiteFeatureSet, CsrGraph, CsvEdgeOpts, CsvFeatureOpts, DenseVectorSet,
    DiskFeatureCatalog, DiskGraphCatalog, EntityTileShard, Error, Result, StreamingGraphArWriter,
    VectorTileShard, encode_features_csr as core_encode_csr,
    encode_features_slice as core_encode_slice, export_graph_csv, export_graph_graphar,
    export_graph_ipc, import_graph_csr, import_graph_csv, import_graph_csv_with,
    import_graph_edges, import_graph_graphar, import_graph_ipc_mmap,
    load_features_csv as core_load_feat_csv, load_features_csv_with as core_load_feat_csv_with,
    load_features_parquet as core_load_feat_parquet, load_tile_arrow_ipc_mmap,
    load_vectors as core_load_vectors, save_tile_arrow_ipc,
    scan_features_csv_sharded as core_scan_feat_csv_sharded,
    scan_features_csv_with as core_scan_feat_csv_with, scan_graph_csv, scan_graph_csv_with,
};
use tg_kernels::{
    SimilarityMode, TopKHeapWorkspace, fused_cosine_knn_topk_inplace, fused_jaccard_topk_inplace,
};

use crate::checkpoint::CheckpointManifest;
use crate::engine::{Engine, RingCluster, resolve_engine};
use crate::flight_ring::pull_ring_shard_flight;

/// Edge threshold below which `Engine::Auto` prefers multi-core CPU to skip GPU dispatch overhead.
#[cfg(feature = "gpu")]
const AUTO_GPU_MIN_EDGES: usize = 50_000;

/// Options controlling streaming Top-K graph construction (`build_jaccard`, `build_minhash`, `build_cosine_knn`).
#[derive(Debug, Clone)]
pub struct BuildOpts {
    /// Maximum highest-similarity neighbors kept per node (`K`).
    pub top_k: usize,
    /// Minimum similarity threshold $\tau$.
    pub threshold_tau: f32,
    /// Number of nodes per streaming tile (`tile_nodes`; defaults to `250_000`).
    pub tile_nodes: usize,
    /// Optional local NVMe staging directory for Arrow IPC `mmap` double buffering & atomic `manifest.json` resume.
    pub work_dir: Option<PathBuf>,
    /// Optional Apache GraphAr output directory (`out_dir`) for persistent chunked Parquet output.
    pub out_dir: Option<PathBuf>,
    /// When `true` and `out_dir` is specified, returns a `< 1 MB` `DiskScanned` [`Graph`] instead of concatenating all tiles in RAM.
    pub return_disk_scanned: bool,
}

impl Default for BuildOpts {
    fn default() -> Self {
        Self {
            top_k: 32,
            threshold_tau: 0.30,
            tile_nodes: 250_000,
            work_dir: None,
            out_dir: None,
            return_disk_scanned: false,
        }
    }
}

impl BuildOpts {
    /// Construct [`BuildOpts`] with `top_k` and `threshold_tau`.
    pub fn new(top_k: usize, threshold_tau: f32) -> Self {
        Self {
            top_k,
            threshold_tau,
            ..Self::default()
        }
    }

    /// Configure tile shard size (`tile_nodes`).
    pub fn with_tile_nodes(mut self, tile_nodes: usize) -> Self {
        self.tile_nodes = tile_nodes.max(1);
        self
    }

    /// Configure local NVMe Arrow IPC `mmap` staging and checkpoint directory.
    pub fn with_work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = Some(dir.into());
        self
    }

    /// Configure persistent Apache GraphAr chunked Parquet output directory.
    pub fn with_out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    /// Return a `< 1 MB` `DiskScanned` [`Graph`] mounted over `out_dir` without assembling full RAM arrays.
    pub fn with_disk_scanned_output(mut self, disk_scanned: bool) -> Self {
        self.return_disk_scanned = disk_scanned;
        self
    }
}

enum GraphBacking {
    InMemory {
        csr: Arc<CsrGraph>,
        #[cfg(feature = "gpu")]
        gpu_cache: Arc<RwLock<Option<Arc<GpuCsrHandle>>>>,
    },
    DiskScanned {
        catalog: Arc<DiskGraphCatalog>,
    },
}

/// Unified all-scale [`Graph`] handle transparently encapsulating both in-memory CSR
/// (with lazy internal GPU VRAM caching) and `< 1 MB` out-of-core disk-chunked graphs.
#[derive(Clone)]
pub struct Graph {
    backing: GraphBacking,
}

impl Clone for GraphBacking {
    fn clone(&self) -> Self {
        match self {
            Self::InMemory {
                csr,
                #[cfg(feature = "gpu")]
                gpu_cache,
            } => Self::InMemory {
                csr: Arc::clone(csr),
                #[cfg(feature = "gpu")]
                gpu_cache: Arc::clone(gpu_cache),
            },
            Self::DiskScanned { catalog } => Self::DiskScanned {
                catalog: Arc::clone(catalog),
            },
        }
    }
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field(
                "mode",
                if self.is_disk_scanned() {
                    &"DiskScanned"
                } else {
                    &"InMemory"
                },
            )
            .field("num_nodes", &self.num_nodes())
            .field("num_edges", &self.num_edges())
            .field("directed", &self.is_directed())
            .finish()
    }
}

impl Graph {
    /// Wrap an in-memory [`CsrGraph`] into a unified [`Graph`] handle.
    pub fn from_csr(csr: CsrGraph) -> Self {
        Self {
            backing: GraphBacking::InMemory {
                csr: Arc::new(csr),
                #[cfg(feature = "gpu")]
                gpu_cache: Arc::new(RwLock::new(None)),
            },
        }
    }

    /// Wrap an out-of-core [`DiskGraphCatalog`] into a unified `< 1 MB` [`Graph`] handle.
    pub fn from_catalog(catalog: DiskGraphCatalog) -> Self {
        Self {
            backing: GraphBacking::DiskScanned {
                catalog: Arc::new(catalog),
            },
        }
    }

    /// True if this graph is backed by lazy on-demand disk chunks (`scan_*`).
    #[inline]
    pub fn is_disk_scanned(&self) -> bool {
        matches!(self.backing, GraphBacking::DiskScanned { .. })
    }

    /// True if this graph currently holds a cached VRAM CSR handle.
    pub fn has_gpu_cache(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            if let GraphBacking::InMemory { ref gpu_cache, .. } = self.backing {
                return gpu_cache.read().map(|g| g.is_some()).unwrap_or(false);
            }
        }
        false
    }

    /// Explicitly evict any cached GPU VRAM buffers while keeping host memory intact.
    pub fn clear_gpu_cache(&self) {
        #[cfg(feature = "gpu")]
        {
            if let GraphBacking::InMemory { ref gpu_cache, .. } = self.backing {
                if let Ok(mut guard) = gpu_cache.write() {
                    *guard = None;
                }
            }
        }
    }

    #[cfg(feature = "gpu")]
    fn get_or_upload_gpu(&self, csr: &CsrGraph, eng: &Engine) -> Result<Arc<GpuCsrHandle>> {
        ensure_gpu_device_available(eng.to_compute_device())?;
        if let GraphBacking::InMemory { ref gpu_cache, .. } = self.backing {
            if let Ok(read_guard) = gpu_cache.read() {
                if let Some(ref handle) = *read_guard {
                    return Ok(Arc::clone(handle));
                }
            }
            let uploaded = GpuCsrHandle::upload(csr)?;
            if let Ok(mut write_guard) = gpu_cache.write() {
                *write_guard = Some(Arc::clone(&uploaded));
            }
            return Ok(uploaded);
        }
        GpuCsrHandle::upload(csr)
    }

    fn should_use_gpu(&self, eng: &Engine, num_edges: usize) -> Result<bool> {
        if eng.is_explicit_cpu() {
            return Ok(false);
        }
        if eng.is_explicit_gpu() {
            #[cfg(feature = "gpu")]
            {
                ensure_gpu_device_available(eng.to_compute_device())?;
                return Ok(true);
            }
            #[cfg(not(feature = "gpu"))]
            {
                return Err(Error::BackendNotAvailable {
                    backend: eng.label().into(),
                    reason:
                        "binary was built without `--features gpu`; refusing silent CPU fallback"
                            .into(),
                });
            }
        }
        if matches!(eng, Engine::Auto) {
            #[cfg(feature = "gpu")]
            {
                if (self.has_gpu_cache() || num_edges >= AUTO_GPU_MIN_EDGES)
                    && tg_kernels::has_gpu_backend()
                {
                    return Ok(true);
                }
            }
            let _ = num_edges;
        }
        Ok(false)
    }

    fn reject_if_unsupported_cpu_only(eng: &Engine, algorithm: &str, alt_hint: &str) -> Result<()> {
        if eng.is_explicit_gpu() {
            return Err(Error::BackendUnsupported {
                backend: eng.label().into(),
                algorithm: algorithm.into(),
                reason: format!(
                    "{} is a CPU-only exact algorithm; {} or use Engine::Auto / Engine::Cpu",
                    algorithm, alt_hint
                ),
            });
        }
        if matches!(eng, Engine::Ring(_)) {
            return Err(Error::BackendUnsupported {
                backend: "ring".into(),
                algorithm: algorithm.into(),
                reason: format!(
                    "{} does not run across distributed unidirectional rings; extract a subgraph first or {}",
                    algorithm, alt_hint
                ),
            });
        }
        Ok(())
    }

    // ========================================================================
    // ZERO-COPY VIEWS & EXPORT
    // ========================================================================

    /// Borrow underlying [`CsrGraph`] in $O(1)$ if `InMemory` (returns error on `DiskScanned`).
    pub fn as_csr(&self) -> Result<&CsrGraph> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(csr.as_ref()),
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "zero-copy CSR slice view requires an InMemory graph (use import_* or subgraph first)".into(),
            )),
        }
    }

    /// Borrow zero-copy Arrow CSR buffers (`indptr`, `indices`, `weights`) in $O(1)$.
    pub fn as_arrow_csr(&self) -> Result<ArrowCsrView<'_>> {
        Ok(self.as_csr()?.as_arrow_csr())
    }

    /// Borrow raw `indptr` slice (`length == num_nodes + 1`) in $O(1)$.
    pub fn as_indptr(&self) -> Result<&[i64]> {
        Ok(&self.as_csr()?.indptr)
    }

    /// Borrow raw `indices` slice (`length == num_edges`) in $O(1)$.
    pub fn as_indices(&self) -> Result<&[u32]> {
        Ok(&self.as_csr()?.indices)
    }

    /// Borrow raw `weights` slice (`length == num_edges`) in $O(1)$.
    pub fn as_weights(&self) -> Result<&[f32]> {
        Ok(&self.as_csr()?.weights)
    }

    /// Borrow optional external string node labels (`length == num_nodes`) for `InMemory` graphs.
    pub fn node_names(&self) -> Option<&[String]> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.node_names.as_deref(),
            GraphBacking::DiskScanned { .. } => None,
        }
    }

    /// Load optional external string node labels (`length == num_nodes`) for either `InMemory` or `DiskScanned` graphs.
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(csr.node_names.clone()),
            GraphBacking::DiskScanned { catalog } => catalog.load_node_names(),
        }
    }

    /// Export graph topology to an Apache GraphAr chunked Snappy Parquet directory.
    pub fn export_graphar(&self, root_dir: &Path, chunk_nodes: usize) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => export_graph_graphar(csr, root_dir, chunk_nodes),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                export_graph_graphar(&mem, root_dir, chunk_nodes)
            }
        }
    }

    /// Export graph topology to 64-byte aligned Arrow IPC files for 0ms `mmap`.
    pub fn export_ipc(&self, ipc_prefix: &Path) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => export_graph_ipc(csr, ipc_prefix),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                export_graph_ipc(&mem, ipc_prefix)
            }
        }
    }

    /// Export top `max_edges` highest-weight edges to a human-readable CSV file.
    pub fn export_csv(&self, csv_path: &Path, max_edges: usize) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                export_graph_csv(csr, csr.node_names.as_deref(), csv_path, max_edges)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                export_graph_csv(&mem, mem.node_names.as_deref(), csv_path, max_edges)
            }
        }
    }

    // ========================================================================
    // ROUTINE GRAPH TOPOLOGY PROPERTIES, QUERIES & SUBGRAPHS
    // ========================================================================

    /// Total number of vertices $N$ ($O(1)$ even on billion-edge `scan_*` graphs).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.num_nodes,
            GraphBacking::DiskScanned { catalog } => catalog.num_nodes,
        }
    }

    /// Total number of stored directed CSR edge entries $|E|$ ($O(1)$ even on `scan_*` graphs).
    #[inline]
    pub fn num_edges(&self) -> usize {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.num_edges(),
            GraphBacking::DiskScanned { catalog } => catalog.num_edges,
        }
    }

    /// True if edges are directed.
    #[inline]
    pub fn is_directed(&self) -> bool {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.directed,
            GraphBacking::DiskScanned { catalog } => catalog.directed,
        }
    }

    /// True if vertex count or edge count is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_nodes() == 0 || self.num_edges() == 0
    }

    /// Graph density in `[0.0, 1.0]` ($O(1)$).
    #[inline]
    pub fn density(&self) -> f64 {
        let n = self.num_nodes();
        if n <= 1 {
            return 0.0;
        }
        ((self.num_edges() as f64) / ((n as f64) * ((n - 1) as f64))).min(1.0)
    }

    /// Average out-degree $\frac{|E|}{N}$ ($O(1)$).
    #[inline]
    pub fn average_degree(&self) -> f64 {
        let n = self.num_nodes();
        if n == 0 {
            0.0
        } else {
            (self.num_edges() as f64) / (n as f64)
        }
    }

    /// Maximum out-degree across all vertices ($O(1)$).
    #[inline]
    pub fn max_degree(&self) -> u32 {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.max_degree,
            GraphBacking::DiskScanned { catalog } => catalog.max_degree,
        }
    }

    /// Out-degree of vertex `node_id`.
    pub fn degree(&self, node_id: usize) -> Result<u32> {
        self.out_degree(node_id)
    }

    /// Out-degree of vertex `node_id`.
    pub fn out_degree(&self, node_id: usize) -> Result<u32> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.out_degree(node_id),
            GraphBacking::DiskScanned { catalog } => catalog.out_degree_on_demand(node_id),
        }
    }

    /// In-degree of vertex `node_id`.
    pub fn in_degree(&self, node_id: usize) -> Result<u32> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.in_degree(node_id),
            GraphBacking::DiskScanned { catalog } => {
                if node_id >= catalog.num_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "node_id {} >= num_nodes {}",
                        node_id, catalog.num_nodes
                    )));
                }
                if !catalog.directed {
                    return catalog.out_degree_on_demand(node_id);
                }
                let mut cnt = 0_u32;
                let target = node_id as u32;
                catalog.stream_chunks_ping_pong(|chunk| {
                    cnt += chunk.indices.iter().filter(|&&v| v == target).count() as u32;
                    Ok(())
                })?;
                Ok(cnt)
            }
        }
    }

    /// Weighted out-degree (sum of outgoing edge weights) of `node_id`.
    pub fn weighted_degree(&self, node_id: usize) -> Result<f32> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.weighted_degree(node_id),
            GraphBacking::DiskScanned { catalog } => {
                let (_, wts) = catalog.neighbors_on_demand(node_id)?;
                Ok(wts.into_iter().sum())
            }
        }
    }

    /// Out-degrees of all $N$ vertices (on `DiskScanned`, reads only chunk offset headers).
    pub fn degrees(&self) -> Result<Vec<u32>> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(csr.degrees.clone()),
            GraphBacking::DiskScanned { catalog } => catalog.degrees_stream(),
        }
    }

    /// Degree frequency histogram `hist[d]` = count of vertices with out-degree `d`.
    pub fn degree_histogram(&self) -> Result<Vec<u64>> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(csr.degree_histogram()),
            GraphBacking::DiskScanned { catalog } => {
                let degs = catalog.degrees_stream()?;
                if degs.is_empty() {
                    return Ok(Vec::new());
                }
                let max_d = degs.iter().copied().max().unwrap_or(0) as usize;
                let mut hist = vec![0_u64; max_d + 1];
                for d in degs {
                    hist[d as usize] += 1;
                }
                Ok(hist)
            }
        }
    }

    /// Return `(neighbor_ids, edge_weights)` for `node_id`.
    pub fn neighbors(&self, node_id: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                let (idx, w) = csr.neighbors(node_id)?;
                Ok((idx.to_vec(), w.to_vec()))
            }
            GraphBacking::DiskScanned { catalog } => catalog.neighbors_on_demand(node_id),
        }
    }

    /// Query edge weight `(src, dst)` ($O(\log d_{\text{src}})$ binary search).
    pub fn edge_weight(&self, src: usize, dst: usize) -> Result<Option<f32>> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => csr.edge_weight(src, dst),
            GraphBacking::DiskScanned { catalog } => {
                if src >= catalog.num_nodes || dst >= catalog.num_nodes {
                    return Err(Error::InvalidArgument(format!(
                        "vertex ({}, {}) out of bounds for num_nodes {}",
                        src, dst, catalog.num_nodes
                    )));
                }
                let (nbrs, wts) = catalog.neighbors_on_demand(src)?;
                let target = dst as u32;
                if let Ok(pos) = nbrs.binary_search(&target) {
                    return Ok(Some(wts[pos]));
                }
                for (pos, &v) in nbrs.iter().enumerate() {
                    if v == target {
                        return Ok(Some(wts[pos]));
                    }
                }
                Ok(None)
            }
        }
    }

    /// Test whether edge `(src, dst)` exists ($O(\log d_{\text{src}})$).
    pub fn has_edge(&self, src: usize, dst: usize) -> Result<bool> {
        Ok(self.edge_weight(src, dst)?.is_some())
    }

    /// Extract the $k$-hop neighborhood subgraph around `seeds` into an in-memory [`Graph`].
    /// On `DiskScanned` graphs, reads **only** the disk chunks touched by the BFS frontier!
    pub fn subgraph(&self, seeds: &[u32], hops: usize) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(Self::from_csr(csr.subgraph(seeds, hops)?)),
            GraphBacking::DiskScanned { catalog } => {
                Ok(Self::from_csr(catalog.subgraph_on_demand(seeds, hops)?))
            }
        }
    }

    /// Extract the induced subgraph over `keep_nodes`.
    pub fn induced_subgraph(&self, keep_nodes: &[u32]) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                Ok(Self::from_csr(csr.induced_subgraph(keep_nodes)?))
            }
            GraphBacking::DiskScanned { catalog } => {
                // Zero-hop subgraph over keep_nodes loads only the chunks containing keep_nodes!
                Ok(Self::from_csr(catalog.subgraph_on_demand(keep_nodes, 0)?))
            }
        }
    }

    /// Filter edges retaining `weight >= min_weight`.
    pub fn filter_edges(&self, min_weight: f32) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(Self::from_csr(csr.filter_edges(min_weight)?)),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(Self::from_csr(mem.filter_edges(min_weight)?))
            }
        }
    }

    /// Symmetrize into an undirected [`Graph`].
    pub fn to_undirected(&self) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(Self::from_csr(csr.to_undirected()?)),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(Self::from_csr(mem.to_undirected()?))
            }
        }
    }

    /// Reverse all directed edges (`(u, v) -> (v, u)`).
    pub fn transpose(&self) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(Self::from_csr(csr.transpose()?)),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(Self::from_csr(mem.transpose()?))
            }
        }
    }

    // ========================================================================
    // 7-CENTRALITY FAMILY
    // ========================================================================

    /// Normalized out-degree centrality ($\frac{d(u)}{N-1}$).
    pub fn degree_centrality(&self) -> Result<Vec<f32>> {
        self.degree_centrality_on(false, resolve_engine(None)?)
    }

    /// Normalized degree or weighted strength centrality with explicit [`Engine`].
    pub fn degree_centrality_on(&self, weighted: bool, engine: Engine) -> Result<Vec<f32>> {
        let _use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                Ok(compute_degree_centrality_cpu_rayon(csr, weighted))
            }
            GraphBacking::DiskScanned { catalog } => {
                if weighted {
                    let mem = catalog.materialize_in_memory()?;
                    Ok(compute_degree_centrality_cpu_rayon(&mem, true))
                } else {
                    compute_degree_centrality_ooc_stream(catalog)
                }
            }
        }
    }

    /// Eigenvector centrality (`max_iters = 100`, `tol = 1e-6`).
    pub fn eigenvector_centrality(&self, max_iters: u32, tol: f32) -> Result<PageRankResult> {
        self.eigenvector_centrality_on(max_iters, tol, resolve_engine(None)?)
    }

    /// Eigenvector centrality with explicit [`Engine`].
    pub fn eigenvector_centrality_on(
        &self,
        max_iters: u32,
        tol: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.eigenvector_gpu_wgpu(max_iters, tol);
                }
                let _ = use_gpu;
                compute_eigenvector_centrality_cpu_rayon(csr, max_iters, tol)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.eigenvector_gpu_wgpu(max_iters, tol);
                    }
                }
                compute_eigenvector_centrality_ooc_stream(catalog, max_iters, tol)
            }
        }
    }

    /// Katz attenuated path centrality ($x^{(t+1)} = \alpha A^T x^{(t)} + \beta$).
    pub fn katz_centrality(
        &self,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> Result<PageRankResult> {
        self.katz_centrality_on(alpha, beta, max_iters, tol, resolve_engine(None)?)
    }

    /// Katz centrality with explicit [`Engine`].
    pub fn katz_centrality_on(
        &self,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.katz_gpu_wgpu(alpha, beta, max_iters, tol);
                }
                let _ = use_gpu;
                compute_katz_centrality_cpu_rayon(csr, alpha, beta, max_iters, tol)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.katz_gpu_wgpu(alpha, beta, max_iters, tol);
                    }
                }
                compute_katz_centrality_ooc_stream(catalog, alpha, beta, max_iters, tol)
            }
        }
    }

    /// PageRank stationary centrality (`alpha = 0.85`).
    pub fn pagerank(&self, alpha: f32, max_iters: u32, tol_l1: f32) -> Result<PageRankResult> {
        self.pagerank_on(alpha, max_iters, tol_l1, resolve_engine(None)?)
    }

    /// PageRank with explicit [`Engine`].
    pub fn pagerank_on(
        &self,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.pagerank_or_ppr_gpu_wgpu(None, alpha, max_iters, tol_l1);
                }
                let _ = use_gpu;
                compute_pagerank_cpu_rayon(csr, alpha, max_iters, tol_l1)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.pagerank_or_ppr_gpu_wgpu(None, alpha, max_iters, tol_l1);
                    }
                }
                compute_pagerank_ooc_stream(catalog, alpha, max_iters, tol_l1)
            }
        }
    }

    /// Explicit-graph Personalized PageRank over `seeds`.
    pub fn ppr(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<PageRankResult> {
        self.ppr_on(seeds, alpha, max_iters, tol_l1, resolve_engine(None)?)
    }

    /// Explicit-graph Personalized PageRank with explicit [`Engine`].
    pub fn ppr_on(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
    ) -> Result<PageRankResult> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.pagerank_or_ppr_gpu_wgpu(Some(seeds), alpha, max_iters, tol_l1);
                }
                let _ = use_gpu;
                compute_ppr_cpu_rayon(csr, seeds, alpha, max_iters, tol_l1)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.pagerank_or_ppr_gpu_wgpu(
                            Some(seeds),
                            alpha,
                            max_iters,
                            tol_l1,
                        );
                    }
                }
                compute_ppr_ooc_stream(catalog, seeds, alpha, max_iters, tol_l1)
            }
        }
    }

    /// Kleinberg `HITS` Hub & Authority centrality.
    pub fn hits(&self, max_iters: u32, tol: f32) -> Result<HitsResult> {
        self.hits_on(max_iters, tol, resolve_engine(None)?)
    }

    /// Kleinberg `HITS` with explicit [`Engine`].
    pub fn hits_on(&self, max_iters: u32, tol: f32, engine: Engine) -> Result<HitsResult> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.hits_gpu_wgpu(max_iters, tol);
                }
                let _ = use_gpu;
                compute_hits_cpu_rayon(csr, max_iters, tol)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.hits_gpu_wgpu(max_iters, tol);
                    }
                }
                compute_hits_ooc_stream(catalog, max_iters, tol)
            }
        }
    }

    /// Brandes Betweenness Centrality (`k_samples = None` runs exact `rustworkx-core` Brandes;
    /// `Some(K)` runs parallel $K$-pivot sampling approximation).
    pub fn betweenness_centrality(
        &self,
        k_samples: Option<usize>,
        normalized: bool,
    ) -> Result<Vec<f32>> {
        self.betweenness_centrality_on(k_samples, normalized, resolve_engine(None)?)
    }

    /// Betweenness Centrality with explicit [`Engine`].
    pub fn betweenness_centrality_on(
        &self,
        k_samples: Option<usize>,
        normalized: bool,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        if matches!(engine, Engine::Ring(_)) {
            return Err(Error::BackendUnsupported {
                backend: "ring".into(),
                algorithm: "betweenness_centrality".into(),
                reason: "global shortest-path betweenness is not supported on distributed rings; use pagerank/ppr or extract a subgraph".into(),
            });
        }
        if engine.is_explicit_gpu() && k_samples.is_none() {
            return Err(Error::BackendUnsupported {
                backend: engine.label().into(),
                algorithm: "betweenness_centrality".into(),
                reason: "exact all-pairs Brandes betweenness is CPU-only; pass k_samples=Some(K) for GPU-validated pivot sampling or use Engine::Auto/Cpu".into(),
            });
        }
        let _use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                compute_betweenness_centrality_cpu(csr, k_samples, normalized)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_betweenness_centrality_cpu(&mem, k_samples, normalized)
            }
        }
    }

    /// Wasserman-Faust disconnected-safe Closeness Centrality.
    pub fn closeness_centrality(&self, k_samples: Option<usize>) -> Result<Vec<f32>> {
        self.closeness_centrality_on(k_samples, resolve_engine(None)?)
    }

    /// Closeness Centrality with explicit [`Engine`].
    pub fn closeness_centrality_on(
        &self,
        k_samples: Option<usize>,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        if matches!(engine, Engine::Ring(_)) {
            return Err(Error::BackendUnsupported {
                backend: "ring".into(),
                algorithm: "closeness_centrality".into(),
                reason: "all-pairs closeness centrality is not supported on distributed rings"
                    .into(),
            });
        }
        let _use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                compute_closeness_or_harmonic_cpu(csr, k_samples, false)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_closeness_or_harmonic_cpu(&mem, k_samples, false)
            }
        }
    }

    /// Harmonic Centrality ($\frac{1}{N-1} \sum_{v \neq u} \frac{1}{d(u, v)}$).
    pub fn harmonic_centrality(&self, k_samples: Option<usize>) -> Result<Vec<f32>> {
        self.harmonic_centrality_on(k_samples, resolve_engine(None)?)
    }

    /// Harmonic Centrality with explicit [`Engine`].
    pub fn harmonic_centrality_on(
        &self,
        k_samples: Option<usize>,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        if matches!(engine, Engine::Ring(_)) {
            return Err(Error::BackendUnsupported {
                backend: "ring".into(),
                algorithm: "harmonic_centrality".into(),
                reason: "all-pairs harmonic centrality is not supported on distributed rings"
                    .into(),
            });
        }
        let _use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                compute_closeness_or_harmonic_cpu(csr, k_samples, true)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_closeness_or_harmonic_cpu(&mem, k_samples, true)
            }
        }
    }

    // ========================================================================
    // TRAVERSAL, SHORTEST PATHS, CONNECTIVITY, DAG & SPANNING TREES
    // ========================================================================

    /// Beamer Direction-Optimizing Breadth-First Search returning hop distances (`u32::MAX` if unreachable).
    pub fn bfs(&self, source: u32) -> Result<Vec<u32>> {
        self.bfs_on(source, resolve_engine(None)?)
    }

    /// BFS with explicit [`Engine`].
    pub fn bfs_on(&self, source: u32, engine: Engine) -> Result<Vec<u32>> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.bfs_gpu_wgpu(source);
                }
                let _ = use_gpu;
                compute_bfs_cpu_rayon(csr, source)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.bfs_gpu_wgpu(source);
                    }
                }
                compute_bfs_ooc_on_demand(catalog, source)
            }
        }
    }

    /// Single-Source Shortest Paths (`Delta-Stepping` + `Dijkstra`).
    pub fn sssp(&self, source: u32, delta: f32) -> Result<Vec<f32>> {
        self.sssp_on(source, delta, resolve_engine(None)?)
    }

    /// SSSP with explicit [`Engine`].
    pub fn sssp_on(&self, source: u32, delta: f32, engine: Engine) -> Result<Vec<f32>> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.sssp_gpu_wgpu(csr, source);
                }
                let _ = use_gpu;
                compute_sssp_cpu_rayon(csr, source, delta)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.sssp_gpu_wgpu(&mem, source);
                    }
                }
                compute_sssp_ooc_on_demand(catalog, source)
            }
        }
    }

    /// Point-to-point shortest path via zero-copy `rustworkx-core` `A*` (`heuristic = 0.0`).
    pub fn astar(&self, source: u32, target: u32) -> Result<Option<(f32, Vec<u32>)>> {
        self.astar_with_heuristic_on(source, target, |_| 0.0, resolve_engine(None)?)
    }

    /// Point-to-point `A*` with custom admissible heuristic and explicit [`Engine`].
    pub fn astar_with_heuristic_on<H>(
        &self,
        source: u32,
        target: u32,
        heuristic: H,
        engine: Engine,
    ) -> Result<Option<(f32, Vec<u32>)>>
    where
        H: FnMut(u32) -> f32,
    {
        Self::reject_if_unsupported_cpu_only(
            &engine,
            "astar",
            "use sssp for parallel GPU shortest paths",
        )?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                compute_astar_cpu_rustworkx(csr, source, target, heuristic)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_astar_cpu_rustworkx(&mem, source, target, heuristic)
            }
        }
    }

    /// Weakly Connected Components (`Afforest` on CPU, `Shiloach-Vishkin` on GPU, single-pass union-find on `scan_*`).
    pub fn wcc(&self) -> Result<Vec<u32>> {
        self.wcc_on(resolve_engine(None)?)
    }

    /// WCC with explicit [`Engine`].
    pub fn wcc_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.wcc_gpu_wgpu();
                }
                let _ = use_gpu;
                Ok(compute_wcc_cpu_rayon(csr))
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.wcc_gpu_wgpu();
                    }
                }
                compute_wcc_ooc_stream(catalog)
            }
        }
    }

    /// Strongly Connected Components (Forward-Backward degree-0 trim + iterative stack-safe Tarjan).
    pub fn scc(&self) -> Result<Vec<u32>> {
        self.scc_on(resolve_engine(None)?)
    }

    /// SCC with explicit [`Engine`].
    pub fn scc_on(&self, engine: Engine) -> Result<Vec<u32>> {
        Self::reject_if_unsupported_cpu_only(
            &engine,
            "scc",
            "use wcc for GPU/distributed weak connectivity",
        )?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(compute_scc_cpu_tarjan(csr)),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(compute_scc_cpu_tarjan(&mem))
            }
        }
    }

    /// Directed Acyclic Graph topological ordering (returns error if cycle detected).
    pub fn toposort(&self) -> Result<Vec<u32>> {
        self.toposort_on(resolve_engine(None)?)
    }

    /// Topological sort with explicit [`Engine`].
    pub fn toposort_on(&self, engine: Engine) -> Result<Vec<u32>> {
        Self::reject_if_unsupported_cpu_only(
            &engine,
            "toposort",
            "use Engine::Auto or Engine::Cpu",
        )?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => compute_toposort_cpu(csr),
            GraphBacking::DiskScanned { catalog } => compute_toposort_ooc_stream(catalog),
        }
    }

    /// Minimum Spanning Forest returning `(u, v, weight)` edges.
    pub fn mst(&self) -> Result<Vec<(u32, u32, f32)>> {
        self.mst_on(resolve_engine(None)?)
    }

    /// Minimum Spanning Forest with explicit [`Engine`].
    pub fn mst_on(&self, engine: Engine) -> Result<Vec<(u32, u32, f32)>> {
        Self::reject_if_unsupported_cpu_only(&engine, "mst", "use wcc for GPU connectivity")?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => Ok(compute_mst_cpu(csr)),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(compute_mst_cpu(&mem))
            }
        }
    }

    /// Cut-vertices (articulation points) whose removal disconnects a component.
    pub fn articulation_points(&self) -> Result<Vec<u32>> {
        self.articulation_points_on(resolve_engine(None)?)
    }

    /// Articulation points with explicit [`Engine`].
    pub fn articulation_points_on(&self, engine: Engine) -> Result<Vec<u32>> {
        Self::reject_if_unsupported_cpu_only(
            &engine,
            "articulation_points",
            "use k_core for GPU cohesive pruning",
        )?;
        let (aps, _) = match &self.backing {
            GraphBacking::InMemory { csr, .. } => compute_articulation_points_and_bridges_cpu(csr)?,
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_articulation_points_and_bridges_cpu(&mem)?
            }
        };
        Ok(aps)
    }

    /// Bridge edges `(u, v)` whose removal disconnects a component.
    pub fn bridges(&self) -> Result<Vec<(u32, u32)>> {
        self.bridges_on(resolve_engine(None)?)
    }

    /// Bridge edges with explicit [`Engine`].
    pub fn bridges_on(&self, engine: Engine) -> Result<Vec<(u32, u32)>> {
        Self::reject_if_unsupported_cpu_only(
            &engine,
            "bridges",
            "use k_core for GPU cohesive pruning",
        )?;
        let (_, br) = match &self.backing {
            GraphBacking::InMemory { csr, .. } => compute_articulation_points_and_bridges_cpu(csr)?,
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_articulation_points_and_bridges_cpu(&mem)?
            }
        };
        Ok(br)
    }

    // ========================================================================
    // COMMUNITY DETECTION & COHESIVE STRUCTURE
    // ========================================================================

    /// Multi-level Leiden community clustering with Modularity ($Q$).
    pub fn leiden(&self, resolution: f32) -> Result<CommunityResult> {
        self.leiden_on(
            resolution,
            QualityObjective::Modularity,
            resolve_engine(None)?,
        )
    }

    /// Multi-level Leiden clustering with explicit [`QualityObjective`] (`Modularity` or `Cpm`) and [`Engine`].
    pub fn leiden_on(
        &self,
        resolution: f32,
        objective: QualityObjective,
        engine: Engine,
    ) -> Result<CommunityResult> {
        Self::reject_if_unsupported_cpu_only(
            &engine,
            "leiden",
            "use lpa for GPU or distributed community clustering",
        )?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                compute_leiden_with_objective_cpu_rayon(csr, resolution, 10, objective)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_leiden_with_objective_cpu_rayon(&mem, resolution, 10, objective)
            }
        }
    }

    /// Fast multi-level Louvain modularity community clustering.
    pub fn louvain(&self, resolution: f32) -> Result<CommunityResult> {
        self.louvain_on(resolution, resolve_engine(None)?)
    }

    /// Louvain clustering with explicit [`Engine`].
    pub fn louvain_on(&self, resolution: f32, engine: Engine) -> Result<CommunityResult> {
        Self::reject_if_unsupported_cpu_only(
            &engine,
            "louvain",
            "use lpa for GPU or distributed community clustering",
        )?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => compute_louvain_cpu_rayon(csr, resolution, 10),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                compute_louvain_cpu_rayon(&mem, resolution, 10)
            }
        }
    }

    /// Parallel weighted Label Propagation (`lpa`) supporting CPU, GPU, and `scan_*` Out-of-Core streaming.
    pub fn lpa(&self, max_iters: u32) -> Result<CommunityResult> {
        self.lpa_on(max_iters, resolve_engine(None)?)
    }

    /// Label Propagation with explicit [`Engine`].
    pub fn lpa_on(&self, max_iters: u32, engine: Engine) -> Result<CommunityResult> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.lpa_gpu_wgpu(csr, max_iters);
                }
                let _ = use_gpu;
                compute_lpa_cpu_rayon(csr, max_iters)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.lpa_gpu_wgpu(&mem, max_iters);
                    }
                }
                compute_lpa_ooc_stream(catalog, max_iters)
            }
        }
    }

    /// Batagelj-Zaversnik $O(N + |E|)$ K-Core decomposition.
    pub fn k_core(&self) -> Result<Vec<u32>> {
        self.k_core_on(resolve_engine(None)?)
    }

    /// K-Core decomposition with explicit [`Engine`].
    pub fn k_core_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.k_core_gpu_wgpu(csr);
                }
                let _ = use_gpu;
                compute_k_core_cpu(csr)
            }
            GraphBacking::DiskScanned { catalog } => {
                if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        let mem = catalog.materialize_in_memory()?;
                        let handle = GpuCsrHandle::upload(&mem)?;
                        return handle.k_core_gpu_wgpu(&mem);
                    }
                }
                compute_k_core_ooc_stream(catalog)
            }
        }
    }

    /// Degree-Ordered DAG Wedge Intersection triangle counting & local/global clustering coefficients.
    pub fn triangles(&self) -> Result<TriangleResult> {
        self.triangles_on(resolve_engine(None)?)
    }

    /// Triangle counting & clustering coefficients with explicit [`Engine`].
    pub fn triangles_on(&self, engine: Engine) -> Result<TriangleResult> {
        let use_gpu = self.should_use_gpu(&engine, self.num_edges())?;
        match &self.backing {
            GraphBacking::InMemory { csr, .. } => {
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = self.get_or_upload_gpu(csr, &engine)?;
                    return handle.triangles_gpu_wgpu(csr);
                }
                let _ = use_gpu;
                compute_triangles_cpu_rayon(csr)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                #[cfg(feature = "gpu")]
                if use_gpu {
                    let handle = GpuCsrHandle::upload(&mem)?;
                    return handle.triangles_gpu_wgpu(&mem);
                }
                let _ = use_gpu;
                compute_triangles_cpu_rayon(&mem)
            }
        }
    }

    /// Per-vertex local clustering coefficients (`length == num_nodes`).
    pub fn clustering_coefficient(&self) -> Result<Vec<f32>> {
        Ok(self.triangles()?.local_clustering)
    }
}

// ============================================================================
// FEATURE SET & VECTOR SET HANDLES (`build_jaccard`, `build_minhash`, `build_cosine_knn`)
// ============================================================================

#[derive(Debug, Clone)]
enum FeatureBacking {
    InMemory(Arc<BipartiteFeatureSet>),
    DiskSharded {
        catalog: Arc<DiskFeatureCatalog>,
        materialized: Arc<OnceLock<BipartiteFeatureSet>>,
    },
}

/// Rarity-encoded sparse node-feature dataset handle for projection-free `implicit_ppr`
/// and Top-K similarity graph construction (`build_jaccard`, `build_minhash`).
///
/// Encapsulates both eager `InMemory` (`load_features_*`) and out-of-core `DiskSharded`
/// (`scan_features_csv*`) feature shards behind a single unified API.
#[derive(Debug, Clone)]
pub struct FeatureSet {
    backing: FeatureBacking,
}

impl FeatureSet {
    /// Wrap an in-memory [`BipartiteFeatureSet`].
    pub fn from_raw(inner: BipartiteFeatureSet) -> Self {
        Self {
            backing: FeatureBacking::InMemory(Arc::new(inner)),
        }
    }

    /// Wrap an out-of-core [`DiskFeatureCatalog`] (`scan_features_csv*`).
    pub fn from_disk_catalog(catalog: DiskFeatureCatalog) -> Self {
        Self {
            backing: FeatureBacking::DiskSharded {
                catalog: Arc::new(catalog),
                materialized: Arc::new(OnceLock::new()),
            },
        }
    }

    /// True if this feature set streams Arrow IPC shards on demand from disk (`scan_features_csv*`).
    #[inline]
    pub fn is_disk_scanned(&self) -> bool {
        matches!(self.backing, FeatureBacking::DiskSharded { .. })
    }

    /// Borrow underlying [`BipartiteFeatureSet`] (lazily materializing disk shards if `DiskSharded`).
    pub fn try_as_raw(&self) -> Result<&BipartiteFeatureSet> {
        match &self.backing {
            FeatureBacking::InMemory(b) => Ok(b.as_ref()),
            FeatureBacking::DiskSharded {
                catalog,
                materialized,
            } => {
                if let Some(m) = materialized.get() {
                    return Ok(m);
                }
                let built = catalog.materialize_in_memory()?;
                let _ = materialized.set(built);
                materialized
                    .get()
                    .ok_or_else(|| Error::Internal("OnceLock initialization failed".into()))
            }
        }
    }

    /// Borrow underlying [`BipartiteFeatureSet`].
    #[inline]
    pub fn as_raw(&self) -> &BipartiteFeatureSet {
        static EMPTY_BIPARTITE: OnceLock<BipartiteFeatureSet> = OnceLock::new();
        if let Ok(raw) = self.try_as_raw() {
            return raw;
        }
        EMPTY_BIPARTITE.get_or_init(|| BipartiteFeatureSet {
            num_nodes: 0,
            num_entities: 0,
            indptr: vec![0],
            indices: Vec::new(),
            idf_weights: Vec::new(),
            node_weight_sums: Vec::new(),
            degrees: Vec::new(),
            node_names: None,
            entity_names: None,
        })
    }

    /// Borrow rarity-ascending IDF weights (`length == num_features`).
    #[inline]
    pub fn idf_weights(&self) -> &[f32] {
        match &self.backing {
            FeatureBacking::InMemory(b) => &b.idf_weights,
            FeatureBacking::DiskSharded { catalog, .. } => &catalog.idf_weights,
        }
    }

    /// Load optional external string node names (`length == num_nodes`).
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        match &self.backing {
            FeatureBacking::InMemory(b) => Ok(b.node_names.clone()),
            FeatureBacking::DiskSharded { catalog, .. } => catalog.load_node_names(),
        }
    }

    /// Number of left-side nodes.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        match &self.backing {
            FeatureBacking::InMemory(b) => b.num_nodes,
            FeatureBacking::DiskSharded { catalog, .. } => catalog.num_nodes,
        }
    }

    /// Number of unique right-side features.
    #[inline]
    pub fn num_features(&self) -> usize {
        match &self.backing {
            FeatureBacking::InMemory(b) => b.num_entities,
            FeatureBacking::DiskSharded { catalog, .. } => catalog.num_entities,
        }
    }

    /// Extract a contiguous tile shard `[start_nodes .. start_nodes + count_nodes)` for ring services or out-of-core tiling.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<EntityTileShard> {
        match &self.backing {
            FeatureBacking::InMemory(b) => b.slice_tile(start_nodes, count_nodes),
            FeatureBacking::DiskSharded { catalog, .. } => {
                catalog.slice_tile(start_nodes, count_nodes)
            }
        }
    }

    /// Projection-free Personalized PageRank directly over node-feature incidence without materializing $O(N^2)$ edges.
    pub fn implicit_ppr(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        self.implicit_ppr_on(seeds, alpha, max_iters, tol_l1, resolve_engine(None)?)
    }

    /// Projection-free Personalized PageRank with explicit [`Engine`].
    pub fn implicit_ppr_on(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
    ) -> Result<ImplicitPprResult> {
        if engine.is_explicit_gpu() {
            #[cfg(feature = "gpu")]
            {
                ensure_gpu_device_available(engine.to_compute_device())?;
            }
            #[cfg(not(feature = "gpu"))]
            {
                return Err(Error::BackendNotAvailable {
                    backend: engine.label().into(),
                    reason: "binary was built without `--features gpu`".into(),
                });
            }
        }
        match &self.backing {
            FeatureBacking::InMemory(b) => {
                compute_implicit_ppr(b, seeds, alpha, max_iters, tol_l1, None)
            }
            FeatureBacking::DiskSharded { catalog, .. } => {
                compute_implicit_ppr_disk_sharded(catalog, seeds, alpha, max_iters, tol_l1, None)
            }
        }
    }

    /// Build an exact Top-K Jaccard similarity [`Graph`] via lossless PPJoin rarity prefix filtering.
    pub fn build_jaccard(&self, opts: &BuildOpts) -> Result<Graph> {
        self.build_jaccard_on(opts, resolve_engine(None)?)
    }

    /// Build an exact Top-K Jaccard similarity [`Graph`] with explicit [`Engine`].
    pub fn build_jaccard_on(&self, opts: &BuildOpts, engine: Engine) -> Result<Graph> {
        self.build_with_mode(opts, SimilarityMode::Exact, engine)
    }

    /// Build an approximate Top-K Jaccard similarity [`Graph`] via 64-byte DOPH 4-bit MinHash signatures.
    pub fn build_minhash(&self, opts: &BuildOpts) -> Result<Graph> {
        self.build_minhash_on(opts, resolve_engine(None)?)
    }

    /// Build an approximate Top-K MinHash similarity [`Graph`] with explicit [`Engine`].
    pub fn build_minhash_on(&self, opts: &BuildOpts, engine: Engine) -> Result<Graph> {
        self.build_with_mode(opts, SimilarityMode::ApproxDoph, engine)
    }

    fn build_with_mode(
        &self,
        opts: &BuildOpts,
        mode: SimilarityMode,
        engine: Engine,
    ) -> Result<Graph> {
        if opts.top_k == 0 {
            return Err(Error::InvalidArgument("opts.top_k must be >= 1".into()));
        }
        if !(0.0..=1.0).contains(&opts.threshold_tau) {
            return Err(Error::InvalidArgument(format!(
                "opts.threshold_tau {} must lie in [0.0, 1.0]",
                opts.threshold_tau
            )));
        }
        if mode == SimilarityMode::Exact && engine.is_explicit_gpu() {
            return Err(Error::BackendUnsupported {
                backend: engine.label().into(),
                algorithm: "build_jaccard".into(),
                reason: "exact rarity-prefix filtered Jaccard (build_jaccard) is a CPU-only algorithm; use build_minhash or build_cosine_knn for GPU execution, or set engine to Auto/Cpu".into(),
            });
        }

        let tile_nodes = opts.tile_nodes.max(1);
        let num_nodes = self.num_nodes();
        if num_nodes == 0 {
            let empty = CsrGraph::new(0, vec![0], Vec::new(), Vec::new())?;
            if let Some(ref dir) = opts.out_dir {
                export_graph_graphar(&empty, dir, tile_nodes)?;
                if opts.return_disk_scanned {
                    return scan_graphar(dir);
                }
            }
            return Ok(Graph::from_csr(empty));
        }

        // True end-to-end out-of-core output streaming when `out_dir` + `return_disk_scanned` are set on local engines:
        if !matches!(engine, Engine::Ring(_)) && opts.return_disk_scanned {
            if let Some(ref out_dir) = opts.out_dir {
                let catalog =
                    self.build_local_streaming_graphar(opts, mode, tile_nodes, &engine, out_dir)?;
                return Ok(Graph::from_catalog(catalog));
            }
        }

        let mut csr = match engine {
            Engine::Ring(ref ring) => self.build_flight_ring_partition(opts, mode, ring)?,
            ref local_eng => self.build_local_ping_pong(opts, mode, tile_nodes, local_eng)?,
        };

        if csr.node_names.is_none() && csr.num_nodes == num_nodes {
            csr.node_names = self.load_node_names()?;
        }

        if let Some(ref dir) = opts.out_dir {
            export_graph_graphar(&csr, dir, tile_nodes)?;
            if opts.return_disk_scanned {
                return scan_graphar(dir);
            }
        }
        Ok(Graph::from_csr(csr))
    }

    fn build_local_streaming_graphar(
        &self,
        opts: &BuildOpts,
        mode: SimilarityMode,
        tile_nodes: usize,
        engine: &Engine,
        out_dir: &Path,
    ) -> Result<DiskGraphCatalog> {
        let total_nodes = self.num_nodes();
        let num_tiles = total_nodes.div_ceil(tile_nodes);
        let device = engine.to_compute_device();
        let mut writer = StreamingGraphArWriter::new(out_dir, total_nodes, tile_nodes)?;

        match &self.backing {
            FeatureBacking::InMemory(b) => {
                if let Some(ref names) = b.node_names {
                    writer.write_node_names(names)?;
                }
            }
            FeatureBacking::DiskSharded { catalog, .. } => {
                writer.copy_node_names_file(&catalog.cache_dir.join("node_names.txt"))?;
            }
        }

        for anchor_idx in 0..num_tiles {
            let anchor_shard = self.slice_tile(anchor_idx * tile_nodes, tile_nodes)?;
            let mut workspace = TopKHeapWorkspace::new(
                anchor_shard.start_node_id,
                anchor_shard.num_nodes,
                opts.top_k,
            )?;

            let self_clone = self.clone();
            let (tx, rx) = mpsc::sync_channel::<Result<EntityTileShard>>(1);
            let producer = thread::spawn(move || {
                for t in 0..num_tiles {
                    let loaded = self_clone.slice_tile(t * tile_nodes, tile_nodes);
                    if tx.send(loaded).is_err() {
                        break;
                    }
                }
            });

            for incoming_res in rx {
                let incoming_shard = incoming_res?;
                fused_jaccard_topk_inplace(
                    &anchor_shard,
                    &incoming_shard,
                    self.idf_weights(),
                    opts.threshold_tau,
                    mode,
                    device,
                    &mut workspace,
                )?;
            }
            let _ = producer.join();

            let csr_tile = workspace.into_csr_tile()?;
            writer.write_tile(anchor_idx, &csr_tile)?;
        }

        writer.finish_and_scan(true)
    }

    fn build_local_ping_pong(
        &self,
        opts: &BuildOpts,
        mode: SimilarityMode,
        tile_nodes: usize,
        engine: &Engine,
    ) -> Result<CsrGraph> {
        let total_nodes = self.num_nodes();
        let num_tiles = total_nodes.div_ceil(tile_nodes);
        let device = engine.to_compute_device();
        let idf_weights = self.idf_weights();

        if let Some(ref work_dir) = opts.work_dir {
            let shard_dir = work_dir.join("arrow_shards");
            let ckpt_dir = work_dir.join("completed_tiles");
            let manifest_path = work_dir.join("manifest.json");

            let mut shard_paths = Vec::with_capacity(num_tiles);
            for t in 0..num_tiles {
                let start = t * tile_nodes;
                let shard = self.slice_tile(start, tile_nodes)?;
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
                    let cached_tile = tg_core::DiskGraphCatalog::scan_graphar(&tile_out_dir)
                        .and_then(|cat| {
                            let mut indptr = Vec::with_capacity(cat.num_nodes + 1);
                            indptr.push(0_i64);
                            let mut indices = Vec::with_capacity(cat.num_edges);
                            let mut weights = Vec::with_capacity(cat.num_edges);
                            let mut running = 0_i64;
                            cat.stream_chunks_ping_pong(|chunk| {
                                for w in chunk.indptr.windows(2) {
                                    running += w[1] - w[0];
                                    indptr.push(running);
                                }
                                indices.extend_from_slice(&chunk.indices);
                                weights.extend_from_slice(&chunk.weights);
                                Ok(())
                            })?;
                            CsrGraph::new_tile(cat.num_nodes, indptr, indices, weights)
                        })?;
                    completed_csr_tiles.push(cached_tile);
                    continue;
                }

                let anchor_shard = load_tile_arrow_ipc_mmap(&shard_paths[anchor_idx])?;
                let mut workspace = TopKHeapWorkspace::new(
                    anchor_shard.start_node_id,
                    anchor_shard.num_nodes,
                    opts.top_k,
                )?;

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
                        idf_weights,
                        opts.threshold_tau,
                        mode,
                        device,
                        &mut workspace,
                    )?;
                }
                let _ = producer.join();

                let csr_tile = workspace.into_csr_tile()?;
                export_graph_graphar(&csr_tile, &tile_out_dir, csr_tile.num_nodes.max(1))?;
                manifest.mark_tile_completed(&manifest_path, anchor_idx, io_bytes)?;
                completed_csr_tiles.push(csr_tile);
            }

            return CsrGraph::concat_tiles(&completed_csr_tiles);
        }

        // DiskSharded out-of-core path: stream shards via 1-slot double buffer without holding all shards in RAM
        if self.is_disk_scanned() {
            let mut csr_tiles = Vec::with_capacity(num_tiles);
            for anchor_idx in 0..num_tiles {
                let anchor_shard = self.slice_tile(anchor_idx * tile_nodes, tile_nodes)?;
                let mut workspace = TopKHeapWorkspace::new(
                    anchor_shard.start_node_id,
                    anchor_shard.num_nodes,
                    opts.top_k,
                )?;

                let self_clone = self.clone();
                let (tx, rx) = mpsc::sync_channel::<Result<EntityTileShard>>(1);
                let producer = thread::spawn(move || {
                    for t in 0..num_tiles {
                        let loaded = self_clone.slice_tile(t * tile_nodes, tile_nodes);
                        if tx.send(loaded).is_err() {
                            break;
                        }
                    }
                });

                for incoming_res in rx {
                    let incoming_shard = incoming_res?;
                    fused_jaccard_topk_inplace(
                        &anchor_shard,
                        &incoming_shard,
                        idf_weights,
                        opts.threshold_tau,
                        mode,
                        device,
                        &mut workspace,
                    )?;
                }
                let _ = producer.join();

                csr_tiles.push(workspace.into_csr_tile()?);
            }
            return CsrGraph::concat_tiles(&csr_tiles);
        }

        let shards: Vec<EntityTileShard> = (0..num_tiles)
            .map(|t| self.slice_tile(t * tile_nodes, tile_nodes))
            .collect::<Result<Vec<_>>>()?;

        let mut csr_tiles = Vec::with_capacity(num_tiles);
        for anchor_shard in &shards {
            let mut workspace = TopKHeapWorkspace::new(
                anchor_shard.start_node_id,
                anchor_shard.num_nodes,
                opts.top_k,
            )?;

            let csr_tile = thread::scope(|s| -> Result<CsrGraph> {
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
                        idf_weights,
                        opts.threshold_tau,
                        mode,
                        device,
                        &mut workspace,
                    )?;
                }
                workspace.into_csr_tile()
            })?;

            csr_tiles.push(csr_tile);
        }

        CsrGraph::concat_tiles(&csr_tiles)
    }

    fn build_flight_ring_partition(
        &self,
        opts: &BuildOpts,
        mode: SimilarityMode,
        ring: &RingCluster,
    ) -> Result<CsrGraph> {
        let total_nodes = self.num_nodes();
        let world_size = ring.peer_urls.len();
        let part_nodes = total_nodes.div_ceil(world_size);
        let local_start = (ring.local_rank * part_nodes).min(total_nodes);
        let anchor_shard = self.slice_tile(local_start, part_nodes)?;
        let idf_weights = self.idf_weights();

        let mut workspace = TopKHeapWorkspace::new(
            anchor_shard.start_node_id,
            anchor_shard.num_nodes,
            opts.top_k,
        )?;

        let local_device = resolve_engine(None)?.to_compute_device();
        fused_jaccard_topk_inplace(
            &anchor_shard,
            &anchor_shard,
            idf_weights,
            opts.threshold_tau,
            mode,
            local_device,
            &mut workspace,
        )?;

        if world_size <= 1 {
            return workspace.into_csr_tile();
        }

        let urls_owned = ring.peer_urls.clone();
        let local_rank = ring.local_rank;
        let limiter = ring.rate_limiter.clone();
        let (tx, rx) = mpsc::sync_channel::<Result<EntityTileShard>>(1);

        let prefetch_handle = thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(Err(Error::Runtime(e.to_string())));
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
                idf_weights,
                opts.threshold_tau,
                mode,
                local_device,
                &mut workspace,
            )?;
        }
        let _ = prefetch_handle.join();

        workspace.into_csr_tile()
    }
}

/// L2-normalized dense embedding dataset handle for `build_cosine_knn`.
#[derive(Debug, Clone)]
pub struct VectorSet {
    inner: Arc<DenseVectorSet>,
}

impl VectorSet {
    /// Wrap a [`DenseVectorSet`].
    pub fn from_raw(inner: DenseVectorSet) -> Self {
        Self {
            inner: Arc::new(inner),
        }
    }

    /// Number of vectors (nodes).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    /// Vector dimensionality.
    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim
    }

    /// Build a Top-K Cosine KNN similarity [`Graph`] via tiled SIMD GEMM or GPU shaders.
    pub fn build_cosine_knn(&self, opts: &BuildOpts) -> Result<Graph> {
        self.build_cosine_knn_on(opts, resolve_engine(None)?)
    }

    /// Build a Top-K Cosine KNN similarity [`Graph`] with explicit [`Engine`].
    pub fn build_cosine_knn_on(&self, opts: &BuildOpts, engine: Engine) -> Result<Graph> {
        if opts.top_k == 0 {
            return Err(Error::InvalidArgument("opts.top_k must be >= 1".into()));
        }
        if !(-1.0..=1.0).contains(&opts.threshold_tau) {
            return Err(Error::InvalidArgument(format!(
                "cosine threshold_tau {} must lie in [-1.0, 1.0]",
                opts.threshold_tau
            )));
        }
        if matches!(engine, Engine::Ring(_)) {
            return Err(Error::BackendUnsupported {
                backend: "ring".into(),
                algorithm: "build_cosine_knn".into(),
                reason: "use single-node multi-core SIMD / GPU tiled build_cosine_knn or feature-based build_minhash on ring".into(),
            });
        }

        let tile_nodes = opts.tile_nodes.max(1);
        if self.inner.num_nodes == 0 {
            let empty = CsrGraph::new(0, vec![0], Vec::new(), Vec::new())?;
            if let Some(ref dir) = opts.out_dir {
                export_graph_graphar(&empty, dir, tile_nodes)?;
                if opts.return_disk_scanned {
                    return scan_graphar(dir);
                }
            }
            return Ok(Graph::from_csr(empty));
        }

        let num_tiles = self.inner.num_nodes.div_ceil(tile_nodes);
        let shards: Vec<VectorTileShard> = (0..num_tiles)
            .map(|t| self.inner.slice_tile(t * tile_nodes, tile_nodes))
            .collect::<Result<Vec<_>>>()?;

        let device = engine.to_compute_device();
        let mut csr_tiles = Vec::with_capacity(num_tiles);
        for anchor in &shards {
            let mut workspace =
                TopKHeapWorkspace::new(anchor.start_node_id, anchor.num_nodes, opts.top_k)?;
            for incoming in &shards {
                fused_cosine_knn_topk_inplace(
                    anchor,
                    incoming,
                    opts.threshold_tau,
                    device,
                    &mut workspace,
                )?;
            }
            csr_tiles.push(workspace.into_csr_tile()?);
        }

        let mut csr = CsrGraph::concat_tiles(&csr_tiles)?;
        if csr.node_names.is_none() && csr.num_nodes == self.inner.num_nodes {
            csr.node_names.clone_from(&self.inner.node_names);
        }
        if let Some(ref dir) = opts.out_dir {
            export_graph_graphar(&csr, dir, tile_nodes)?;
            if opts.return_disk_scanned {
                return scan_graphar(dir);
            }
        }
        Ok(Graph::from_csr(csr))
    }
}

// ============================================================================
// TOP-LEVEL MODULE VERB ENTRY POINTS (`import_*`, `scan_*`, `export_*`, `load_*`, `encode_*`)
// ============================================================================

/// Import an existing graph into memory from a CSV/TSV edge list (`src,dst` or `src,dst,weight`).
pub fn import_csv(path: &Path, has_header: bool, delimiter: u8, directed: bool) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_csv(
        path, has_header, delimiter, directed,
    )?))
}

/// Import an existing graph into memory from a CSV/TSV edge list with explicit column names
/// (`src_col`, `dst_col`, `weight_col`) and/or a separate vertex CSV (`nodes_path` + `node_col`).
pub fn import_csv_with(path: &Path, opts: &CsvEdgeOpts) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_csv_with(path, opts)?))
}

/// Lazily mount a large CSV/TSV edge list via external 2-pass bucket-sorting into chunked disk files,
/// returning a `< 1 MB` `DiskScanned` [`Graph`] supporting out-of-core streaming & on-demand subgraphs.
pub fn scan_csv(path: &Path, has_header: bool, delimiter: u8, directed: bool) -> Result<Graph> {
    Ok(Graph::from_catalog(scan_graph_csv(
        path, has_header, delimiter, directed,
    )?))
}

/// Lazily mount a large CSV/TSV edge list with explicit column names (`src_col`, `dst_col`, `weight_col`),
/// optional companion `nodes_path` (`node_col`), custom `chunk_nodes`, and persistent `cache_dir`.
pub fn scan_csv_with(path: &Path, opts: &CsvEdgeOpts) -> Result<Graph> {
    Ok(Graph::from_catalog(scan_graph_csv_with(path, opts)?))
}

/// Import an existing graph into memory from `(src, dst, weight)` edge tuples.
pub fn import_edges(
    num_nodes_hint: Option<usize>,
    edges: &[(u32, u32, f32)],
    directed: bool,
) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_edges(
        num_nodes_hint,
        edges,
        directed,
    )?))
}

/// Import an existing graph into memory directly from CSR arrays (`indptr`, `indices`, `weights`).
pub fn import_csr(
    num_nodes: usize,
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_csr(
        num_nodes, indptr, indices, weights,
    )?))
}

/// Import an existing graph eagerly into memory from an Apache GraphAr directory.
pub fn import_graphar(root_dir: &Path) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_graphar(root_dir)?))
}

/// Import an existing graph eagerly via OS `mmap` from 64-byte aligned Arrow IPC files.
pub fn import_ipc_mmap(ipc_prefix: &Path) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_ipc_mmap(ipc_prefix)?))
}

/// Lazily mount an Apache GraphAr directory (`< 1 MB` initial RAM) for out-of-core streaming & on-demand chunk queries.
pub fn scan_graphar(root_dir: &Path) -> Result<Graph> {
    Ok(Graph::from_catalog(DiskGraphCatalog::scan_graphar(
        root_dir,
    )?))
}

/// Lazily mount 64-byte aligned Arrow IPC graph files (`< 1 MB` initial RAM) for sliding-window out-of-core streaming.
pub fn scan_ipc(ipc_prefix: &Path, chunk_nodes: usize) -> Result<Graph> {
    Ok(Graph::from_catalog(DiskGraphCatalog::scan_ipc(
        ipc_prefix,
        chunk_nodes,
    )?))
}

/// Export a [`Graph`] to an Apache GraphAr chunked Parquet directory.
pub fn export_graphar(graph: &Graph, root_dir: &Path, chunk_nodes: usize) -> Result<()> {
    graph.export_graphar(root_dir, chunk_nodes)
}

/// Export a [`Graph`] to 64-byte aligned Arrow IPC files.
pub fn export_ipc(graph: &Graph, ipc_prefix: &Path) -> Result<()> {
    graph.export_ipc(ipc_prefix)
}

/// Export top `max_edges` highest-weight edges of a [`Graph`] to CSV.
pub fn export_csv(graph: &Graph, csv_path: &Path, max_edges: usize) -> Result<()> {
    graph.export_csv(csv_path, max_edges)
}

/// Load and rarity-encode sparse node-feature sets from a CSV (`node_id,f1|f2|f3`).
pub fn load_features_csv(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    item_sep: char,
    weighted_idf: bool,
) -> Result<FeatureSet> {
    Ok(FeatureSet::from_raw(core_load_feat_csv(
        path,
        has_header,
        delimiter,
        item_sep,
        weighted_idf,
    )?))
}

/// Load and rarity-encode sparse node-feature sets from a CSV with explicit `node_col` and `features_col`.
pub fn load_features_csv_with(path: &Path, opts: &CsvFeatureOpts) -> Result<FeatureSet> {
    Ok(FeatureSet::from_raw(core_load_feat_csv_with(path, opts)?))
}

/// Load and rarity-encode sparse node-feature sets from a Parquet file (`node_col`, `features_col`).
pub fn load_features_parquet(
    path: &Path,
    node_col: &str,
    features_col: &str,
    weighted_idf: bool,
) -> Result<FeatureSet> {
    Ok(FeatureSet::from_raw(core_load_feat_parquet(
        path,
        node_col,
        features_col,
        weighted_idf,
    )?))
}

/// Scan and rarity-encode sparse node-feature sets from Parquet for out-of-core tiled construction.
pub fn scan_features_parquet(
    path: &Path,
    node_col: &str,
    features_col: &str,
    weighted_idf: bool,
) -> Result<FeatureSet> {
    load_features_parquet(path, node_col, features_col, weighted_idf)
}

/// Lazily shard and rarity-encode a multi-gigabyte CSV feature table onto Arrow IPC disk tiles
/// (`< 1 MB` + vocabulary IDF in RAM) for out-of-core `build_jaccard`, `build_minhash`, and `implicit_ppr`.
pub fn scan_features_csv(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    item_sep: char,
    weighted_idf: bool,
) -> Result<FeatureSet> {
    Ok(FeatureSet::from_disk_catalog(core_scan_feat_csv_sharded(
        path,
        has_header,
        delimiter,
        item_sep,
        weighted_idf,
    )?))
}

/// Lazily shard and rarity-encode a CSV feature table onto Arrow IPC disk tiles with explicit
/// `node_col` / `features_col`, `tile_nodes`, and optional `cache_dir`.
pub fn scan_features_csv_with(path: &Path, opts: &CsvFeatureOpts) -> Result<FeatureSet> {
    Ok(FeatureSet::from_disk_catalog(core_scan_feat_csv_with(
        path, opts,
    )?))
}

/// Encode in-memory string feature lists into a rarity-ordered [`FeatureSet`].
pub fn encode_features_slice(
    node_names: &[String],
    feature_sets: &[Vec<String>],
    weighted_idf: bool,
) -> Result<FeatureSet> {
    Ok(FeatureSet::from_raw(core_encode_slice(
        node_names,
        feature_sets,
        weighted_idf,
    )?))
}

/// Encode pre-tokenized integer CSR feature sets (`indptr`, `indices`) into a rarity-ordered [`FeatureSet`].
pub fn encode_features_csr(
    num_nodes: usize,
    raw_indptr: &[i64],
    raw_indices: &[u32],
    weighted_idf: bool,
) -> Result<FeatureSet> {
    Ok(FeatureSet::from_raw(core_encode_csr(
        num_nodes,
        raw_indptr,
        raw_indices,
        weighted_idf,
    )?))
}

/// Load and L2-normalize an in-memory dense embedding matrix (`num_nodes x dim`) into a [`VectorSet`].
pub fn load_vectors(
    flat_data: &[f32],
    dim: usize,
    node_names: Option<Vec<String>>,
) -> Result<VectorSet> {
    Ok(VectorSet::from_raw(core_load_vectors(
        flat_data, dim, node_names,
    )?))
}
