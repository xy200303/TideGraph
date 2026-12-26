//! Zero-`ctx`, zero-`to_gpu` unified dual-state [`Graph`] (`InMemory` + `DiskScanned`),
//! [`FeatureSet`], [`VectorSet`], [`BuildOpts`], and top-level `import_*` / `scan_*` / `load_*` entry points.
//!
//! Contains **zero** `#[cfg(feature = "gpu")]` conditionals: all compute and distributed dispatch
//! flows through [`tg_backend::BackendRegistry`] and type-erased [`tg_model::BackendCache`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock, mpsc};
use std::thread;

use tg_backend::{
    AnalyticsOp, AnalyticsPlugin, BellmanFordResult, CandidateBlocking, ColoringResult,
    CommunityResult, CompiledExpr, DEFAULT_DOPH_SEED, EdgeDirectionMode, EdgeKernelSpec, Engine,
    ErgmFitOpts, ErgmFitResult, ErgmGofOpts, ErgmGofResult, ErgmSimulateOpts, HitsResult,
    ImplicitPprResult, KTrussResult, KernelOp, LinkPredictionMetric, MatchingResult, MaxFlowResult,
    NodeFeatureTable, PageRankResult, PropagateResult, PropagateSpec, QualityObjective,
    ShortestPath, SimilarityMode, TopKHeapWorkspace, TriangleResult, VectorPrecision,
    encode_doph_signatures, global_registry, resolve_engine,
};
use tg_core::{
    ArrowCsrView, ArrowEdgeOpts, BipartiteFeatureSet, CausalNode, CausalSubgraphOpts,
    CausalSubgraphResult, ContextEdge, ContextNode, ContextSubgraphOpts, ContextSubgraphResult,
    CsrGraph, CsvEdgeOpts, CsvFeatureOpts, DeltaOverlay, DenseVectorSet, DiskFeatureCatalog,
    DiskGraphCatalog, EntityTileShard, Error, PgEdgeOpts, RecordBatch, Result,
    StreamingGraphArWriter, VectorTileShard, bfs_catalog_roaring, bfs_csr_roaring,
    bfs_delta_roaring, causal_subgraph_csr, causal_subgraph_delta, context_subgraph_catalog,
    context_subgraph_csr, context_subgraph_delta, core_export_node_labels_pg,
    core_export_node_scores_pg, core_load_vectors_pg, decode_roaring_bitmap, decode_roaring_nodes,
    encode_features_csr as core_encode_csr, encode_features_slice as core_encode_slice,
    encode_roaring_bitmap, export_catalog_pg, export_graph_csv, export_graph_graphar,
    export_graph_ipc, export_graph_pg, filter_catalog_roaring, filter_csr_roaring,
    filter_delta_roaring, has_object_store_connector, has_postgres_connector, has_redb_store,
    import_graph_arrow_batches, import_graph_csr, import_graph_csv, import_graph_csv_with,
    import_graph_edges, import_graph_graphar, import_graph_ipc_mmap, import_graph_pg,
    import_graph_pg_with, import_graphar_uri as core_import_graphar_uri,
    load_features_csv as core_load_feat_csv, load_features_csv_with as core_load_feat_csv_with,
    load_features_parquet as core_load_feat_parquet, load_tile_arrow_ipc_mmap,
    load_vectors as core_load_vectors, ppr_catalog_roaring, ppr_csr_roaring, ppr_delta_roaring,
    save_tile_arrow_ipc, scan_features_csv_sharded as core_scan_feat_csv_sharded,
    scan_features_csv_with as core_scan_feat_csv_with, scan_graph_csv, scan_graph_csv_with,
    scan_graph_pg, scan_graph_pg_with, subgraph_catalog_roaring, subgraph_csr_roaring,
    subgraph_delta_roaring,
};
use tg_model::{BackendCache, FeatureView, Fragment, GraphView};

use crate::builtin::ensure_builtin_backends;
use crate::checkpoint::CheckpointManifest;
use crate::viz::{
    Layout2D, VizOpts, compute_layout_forceatlas2, export_interactive_html, render_interactive_html,
};

/// Pluggable multi-worker similarity & KNN graph construction hook (implemented by `tg-distributed`).
pub trait DistributedFeatureBuilder: Send + Sync + 'static {
    /// Registered backend name matching [`Engine::Named`].
    fn name(&self) -> &str;

    /// Build a Top-K sparse-feature similarity CSR (`Jaccard` / `MinHash`) across distributed workers.
    fn build_similarity_graph(
        &self,
        features: &FeatureSet,
        opts: &BuildOpts,
        mode: SimilarityMode,
    ) -> Result<CsrGraph>;

    /// Build a Top-K dense-vector Cosine KNN CSR across distributed workers.
    fn build_cosine_knn_graph(&self, vectors: &VectorSet, opts: &BuildOpts) -> Result<CsrGraph>;

    /// Build a programmable [`EdgeKernelSpec`] graph across distributed workers.
    fn build_custom_kernel_graph(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
    ) -> Result<CsrGraph> {
        let _ = (nodes, spec);
        Err(Error::BackendUnsupported {
            backend: self.name().to_string(),
            algorithm: "build_edge_kernel".to_string(),
            reason: "programmable edge kernel is not supported on this distributed builder".into(),
        })
    }
}

static DISTRIBUTED_BUILDERS: OnceLock<
    RwLock<BTreeMap<String, Arc<dyn DistributedFeatureBuilder>>>,
> = OnceLock::new();

/// Register or replace a named [`DistributedFeatureBuilder`] for `build_jaccard` / `build_minhash`.
pub fn register_distributed_builder(builder: Arc<dyn DistributedFeatureBuilder>) {
    let map = DISTRIBUTED_BUILDERS.get_or_init(|| RwLock::new(BTreeMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(builder.name().trim().to_ascii_lowercase(), builder);
    }
}

fn lookup_distributed_builder(name: &str) -> Option<Arc<dyn DistributedFeatureBuilder>> {
    let map = DISTRIBUTED_BUILDERS.get()?;
    let guard = map.read().ok()?;
    guard.get(&name.trim().to_ascii_lowercase()).cloned()
}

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
    /// Numerical storage precision for `build_cosine_knn` (`VectorPrecision::F32` or `VectorPrecision::F16`).
    pub precision: VectorPrecision,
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
            precision: VectorPrecision::F32,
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

    /// Select half-precision (`f16` packed storage, `f32` accumulation) or full `f32` for `build_cosine_knn`.
    pub fn with_precision(mut self, precision: VectorPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Convenience toggle for half-precision (`f16`) `build_cosine_knn`.
    pub fn with_f16(mut self, enable_f16: bool) -> Self {
        self.precision = if enable_f16 {
            VectorPrecision::F16
        } else {
            VectorPrecision::F32
        };
        self
    }
}

const DEFAULT_DELTA_COMPACT_MIN_EDGES: usize = 16_384;

struct InMemoryGraphState {
    base_fragment: Fragment,
    delta: DeltaOverlay,
    compacted_snapshot: OnceLock<Fragment>,
    auto_compact_threshold_edges: usize,
}

impl Clone for InMemoryGraphState {
    fn clone(&self) -> Self {
        let snap = OnceLock::new();
        if let Some(existing) = self.compacted_snapshot.get() {
            let _ = snap.set(existing.clone());
        }
        Self {
            base_fragment: self.base_fragment.clone(),
            delta: self.delta.clone(),
            compacted_snapshot: snap,
            auto_compact_threshold_edges: self.auto_compact_threshold_edges,
        }
    }
}

impl InMemoryGraphState {
    fn new(fragment: Fragment) -> Self {
        let base_edges = fragment.csr.num_edges();
        let threshold = (base_edges / 8).max(DEFAULT_DELTA_COMPACT_MIN_EDGES);
        Self {
            base_fragment: fragment,
            delta: DeltaOverlay::new(),
            compacted_snapshot: OnceLock::new(),
            auto_compact_threshold_edges: threshold,
        }
    }

    #[inline]
    fn active_fragment(&self) -> Result<&Fragment> {
        if self.delta.is_empty() {
            return Ok(&self.base_fragment);
        }
        if let Some(snap) = self.compacted_snapshot.get() {
            return Ok(snap);
        }
        let merged = self.delta.compact_with_base(&self.base_fragment.csr)?;
        let frag = Fragment::from_single_csr(Arc::new(merged));
        let _ = self.compacted_snapshot.set(frag);
        self.compacted_snapshot
            .get()
            .ok_or_else(|| Error::Internal("compacted_snapshot initialization race".into()))
    }

    fn active_fragment_infallible(&self) -> &Fragment {
        self.active_fragment().unwrap_or(&self.base_fragment)
    }

    fn prepare_for_mutation(&mut self) {
        if let Some(snap) = self.compacted_snapshot.take() {
            self.base_fragment = snap;
            self.delta.clear();
        }
    }

    fn maybe_auto_compact(&mut self) -> Result<()> {
        if self.delta.pending_entries() >= self.auto_compact_threshold_edges {
            self.compact_now()?;
        }
        Ok(())
    }

    fn compact_now(&mut self) -> Result<()> {
        if let Some(snap) = self.compacted_snapshot.take() {
            self.base_fragment = snap;
            self.delta.clear();
            return Ok(());
        }
        if !self.delta.is_empty() {
            let merged = self.delta.compact_with_base(&self.base_fragment.csr)?;
            self.base_fragment = Fragment::from_single_csr(Arc::new(merged));
            self.delta.clear();
        }
        Ok(())
    }
}

#[derive(Clone)]
enum GraphBacking {
    InMemory { state: Box<InMemoryGraphState> },
    DiskScanned { catalog: Arc<DiskGraphCatalog> },
}

/// Unified all-scale [`Graph`] handle transparently encapsulating both in-memory CSR fragments
/// (with type-erased [`BackendCache`] device/session caching) and `< 1 MB` out-of-core disk-chunked graphs.
#[derive(Clone)]
pub struct Graph {
    backing: GraphBacking,
    cache: BackendCache,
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
    ///Wrap an already-shared `Arc<CsrGraph>` into a unified [`Graph`] handle with zero CSR array copying.
    pub fn from_csr_arc(csr: Arc<CsrGraph>) -> Self {
        ensure_builtin_backends();
        Self {
            backing: GraphBacking::InMemory {
                state: Box::new(InMemoryGraphState::new(Fragment::from_single_csr(csr))),
            },
            cache: BackendCache::new(),
        }
    }

    /// Wrap an in-memory [`CsrGraph`] into a unified [`Graph`] handle.
    pub fn from_csr(csr: CsrGraph) -> Self {
        Self::from_csr_arc(Arc::new(csr))
    }

    /// Wrap a partitioned [`Fragment`] into a unified [`Graph`] handle.
    pub fn from_fragment(fragment: Fragment) -> Self {
        ensure_builtin_backends();
        Self {
            backing: GraphBacking::InMemory {
                state: Box::new(InMemoryGraphState::new(fragment)),
            },
            cache: BackendCache::new(),
        }
    }

    /// Wrap an already-shared `Arc<DiskGraphCatalog>` into a unified `< 1 MB` [`Graph`] handle.
    pub fn from_catalog_arc(catalog: Arc<DiskGraphCatalog>) -> Self {
        ensure_builtin_backends();
        Self {
            backing: GraphBacking::DiskScanned { catalog },
            cache: BackendCache::new(),
        }
    }

    /// Wrap an out-of-core [`DiskGraphCatalog`] into a unified `< 1 MB` [`Graph`] handle.
    pub fn from_catalog(catalog: DiskGraphCatalog) -> Self {
        Self::from_catalog_arc(Arc::new(catalog))
    }

    /// Clone the underlying `Arc<DiskGraphCatalog>` when this [`Graph`] is out-of-core (`DiskScanned`).
    pub fn as_disk_catalog_arc(&self) -> Option<Arc<DiskGraphCatalog>> {
        match &self.backing {
            GraphBacking::DiskScanned { catalog } => Some(Arc::clone(catalog)),
            GraphBacking::InMemory { .. } => None,
        }
    }

    /// Construct a borrowed [`GraphView`] for plugin execution (lazily compacting pending delta edges if any).
    #[inline]
    pub fn view(&self) -> GraphView<'_> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                GraphView::from_fragment(state.active_fragment_infallible(), &self.cache)
            }
            GraphBacking::DiskScanned { catalog } => GraphView::from_catalog(catalog, &self.cache),
        }
    }

    /// Borrow the per-graph type-erased [`BackendCache`].
    #[inline]
    pub fn backend_cache(&self) -> &BackendCache {
        &self.cache
    }

    /// True if this graph is backed by lazy on-demand disk chunks (`scan_*`).
    #[inline]
    pub fn is_disk_scanned(&self) -> bool {
        matches!(self.backing, GraphBacking::DiskScanned { .. })
    }

    /// True if any device or remote-session handle is currently cached on this graph.
    #[inline]
    pub fn has_gpu_cache(&self) -> bool {
        !self.cache.is_empty()
    }

    /// Evict all cached backend handles (VRAM buffers, remote projected graphs, etc.).
    #[inline]
    pub fn clear_gpu_cache(&self) {
        self.cache.clear();
    }

    #[inline]
    fn resolve_plugin(
        &self,
        engine: &Engine,
        op: AnalyticsOp,
        view: &GraphView<'_>,
    ) -> Result<Arc<dyn AnalyticsPlugin>> {
        ensure_builtin_backends();
        global_registry().resolve_analytics(
            engine,
            op,
            view.backing_kind(),
            view.num_edges(),
            !self.cache.is_empty(),
        )
    }

    // ========================================================================
    // ZERO-COPY VIEWS & EXPORT
    // ========================================================================

    /// Borrow underlying [`CsrGraph`] in $O(1)$ if `InMemory` (lazily compacting pending delta edges if any).
    pub fn as_csr(&self) -> Result<&CsrGraph> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.as_ref()),
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "zero-copy CSR slice view requires an InMemory graph (use import_* or subgraph first)".into(),
            )),
        }
    }

    /// Borrow shared `Arc<CsrGraph>` for zero-copy DLPack / Arrow FFI buffer ownership pinning.
    pub fn shared_csr(&self) -> Result<Arc<CsrGraph>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(Arc::clone(&state.active_fragment()?.csr)),
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "zero-copy shared CSR requires an InMemory graph (use import_* or subgraph first)"
                    .into(),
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
            GraphBacking::InMemory { state } => {
                state.active_fragment().ok()?.csr.node_names.as_deref()
            }
            GraphBacking::DiskScanned { .. } => None,
        }
    }

    /// Load optional external string node labels (`length == num_nodes`) for either `InMemory` or `DiskScanned` graphs.
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.node_names.clone()),
            GraphBacking::DiskScanned { catalog } => catalog.load_node_names(),
        }
    }

    /// Export graph topology to an Apache GraphAr chunked Snappy Parquet directory.
    pub fn export_graphar(&self, root_dir: &Path, chunk_nodes: usize) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                export_graph_graphar(&state.active_fragment()?.csr, root_dir, chunk_nodes)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                export_graph_graphar(&mem, root_dir, chunk_nodes)
            }
        }
    }

    /// Export graph topology to 64-byte aligned Arrow IPC files for 0ms `mmap`.
    pub fn export_ipc(&self, ipc_prefix: &Path) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                export_graph_ipc(&state.active_fragment()?.csr, ipc_prefix)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                export_graph_ipc(&mem, ipc_prefix)
            }
        }
    }

    /// Export top `max_edges` highest-weight edges to a human-readable CSV file.
    pub fn export_csv(&self, csv_path: &Path, max_edges: usize) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                let csr = &state.active_fragment()?.csr;
                export_graph_csv(csr, csr.node_names.as_deref(), csv_path, max_edges)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                export_graph_csv(&mem, mem.node_names.as_deref(), csv_path, max_edges)
            }
        }
    }

    /// Bulk-write graph edges (`(src, dst[, weight])`) into PostgreSQL `table` via binary `COPY`.
    pub fn export_pg(&self, dsn: &str, table: &str) -> Result<usize> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                let csr = &state.active_fragment()?.csr;
                export_graph_pg(csr, dsn, table)
            }
            GraphBacking::DiskScanned { catalog } => export_catalog_pg(catalog, dsn, table),
        }
    }

    /// Bulk-write per-vertex `f32` scores (`(node_id, score)`) into PostgreSQL `table` via binary `COPY`.
    pub fn export_node_scores_pg(&self, dsn: &str, table: &str, scores: &[f32]) -> Result<usize> {
        let num_nodes = self.num_nodes();
        let names = match &self.backing {
            GraphBacking::InMemory { state } => {
                let csr = &state.active_fragment()?.csr;
                csr.node_names.clone()
            }
            GraphBacking::DiskScanned { .. } => None,
        };
        core_export_node_scores_pg(num_nodes, names.as_deref(), scores, dsn, table)
    }

    /// Bulk-write per-vertex `u32` discrete labels (`(node_id, label)`) into PostgreSQL `table` via binary `COPY`.
    pub fn export_node_labels_pg(&self, dsn: &str, table: &str, labels: &[u32]) -> Result<usize> {
        let num_nodes = self.num_nodes();
        let names = match &self.backing {
            GraphBacking::InMemory { state } => {
                let csr = &state.active_fragment()?.csr;
                csr.node_names.clone()
            }
            GraphBacking::DiskScanned { .. } => None,
        };
        core_export_node_labels_pg(num_nodes, names.as_deref(), labels, dsn, table)
    }

    pub(crate) fn disk_catalog(&self) -> Result<&DiskGraphCatalog> {
        match &self.backing {
            GraphBacking::DiskScanned { catalog } => Ok(catalog),
            GraphBacking::InMemory { .. } => Err(Error::InvalidArgument(
                "disk_catalog requested on an InMemory graph".into(),
            )),
        }
    }

    /// Explicitly compute 2D Barnes-Hut ForceAtlas2 layout coordinates (`[-1.0, 1.0]`) in parallel.
    pub fn layout_forceatlas2(&self, iterations: u32) -> Result<Layout2D> {
        compute_layout_forceatlas2(self, iterations, None)
    }

    /// Explicitly compute 2D Barnes-Hut ForceAtlas2 layout coordinates with optional caller-provided `communities`.
    pub fn layout_forceatlas2_with(
        &self,
        iterations: u32,
        communities: Option<&[u32]>,
    ) -> Result<Layout2D> {
        compute_layout_forceatlas2(self, iterations, communities)
    }

    /// Pure zero-compute serialization into an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML string.
    pub fn to_html(&self) -> Result<String> {
        render_interactive_html(self, &VizOpts::default())
    }

    /// Pure zero-compute serialization into an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML string with [`VizOpts`].
    pub fn to_html_with(&self, opts: &VizOpts) -> Result<String> {
        render_interactive_html(self, opts)
    }

    /// Pure zero-compute export of an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML file to `html_path`.
    pub fn export_html(&self, html_path: &Path) -> Result<()> {
        export_interactive_html(self, html_path, &VizOpts::default())
    }

    /// Pure zero-compute export of an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML file with [`VizOpts`].
    pub fn export_html_with(&self, html_path: &Path, opts: &VizOpts) -> Result<()> {
        export_interactive_html(self, html_path, opts)
    }

    // ========================================================================
    // DYNAMIC INCREMENTAL GRAPH (`DeltaOverlay`), TEMPORAL & ARROW PROPERTIES
    // ========================================================================

    /// Insert or update `(src, dst, weight)` edges in $O(1)$ per edge via the incremental delta buffer.
    ///
    /// Point and neighborhood queries reflect mutations immediately without rebuilding the base CSR;
    /// full-graph CSR compaction runs lazily on analytics execution or when `pending_delta_edges`
    /// reaches the auto-compaction threshold.
    pub fn add_edges(&mut self, edges: &[(u32, u32, f32)]) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                state.prepare_for_mutation();
                let directed = state.base_fragment.csr.directed;
                state.delta.add_edges(edges, directed)?;
                self.cache.clear();
                state.maybe_auto_compact()
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "incremental add_edges requires an InMemory graph (use import_* first)".into(),
            )),
        }
    }

    /// Insert or update timestamped `(src, dst, weight, timestamp_ms)` edges in $O(1)$ per edge.
    pub fn add_temporal_edges(&mut self, edges: &[(u32, u32, f32, i64)]) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                state.prepare_for_mutation();
                let directed = state.base_fragment.csr.directed;
                state.delta.add_temporal_edges(edges, directed)?;
                self.cache.clear();
                state.maybe_auto_compact()
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "incremental add_temporal_edges requires an InMemory graph".into(),
            )),
        }
    }

    /// Insert or update typed provenance edges `(src, dst, weight, edge_type, edge_seq_id)` in $O(1)$ per edge.
    pub fn add_typed_edges(&mut self, edges: &[(u32, u32, f32, u16, i64)]) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                state.prepare_for_mutation();
                let directed = state.base_fragment.csr.directed;
                state.delta.add_typed_edges(edges, directed)?;
                self.cache.clear();
                state.maybe_auto_compact()
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "incremental add_typed_edges requires an InMemory graph".into(),
            )),
        }
    }

    /// Override compact 16-bit vertex type codes `(node_id, node_type)` on an `InMemory` graph.
    pub fn set_node_types(&mut self, updates: &[(u32, u16)]) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                state.prepare_for_mutation();
                state.delta.set_node_types(updates);
                self.cache.clear();
                Ok(())
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "set_node_types requires an InMemory graph".into(),
            )),
        }
    }

    /// Return the compact 16-bit vertex type of `node_id` (`0` when untyped).
    pub fn node_type(&self, node_id: usize) -> Result<u16> {
        if node_id >= self.num_nodes() {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id,
                self.num_nodes()
            )));
        }
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(snap.csr.node_type(node_id));
                }
                Ok(state.delta.node_type(&state.base_fragment.csr, node_id))
            }
            GraphBacking::DiskScanned { catalog } => Ok(catalog
                .load_node_types()?
                .and_then(|v| v.get(node_id).copied())
                .unwrap_or(0)),
        }
    }

    /// Delete `(src, dst)` edges in $O(1)$ per edge via delta tombstones.
    pub fn remove_edges(&mut self, pairs: &[(u32, u32)]) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                state.prepare_for_mutation();
                let directed = state.base_fragment.csr.directed;
                state.delta.remove_edges(pairs, directed);
                self.cache.clear();
                state.maybe_auto_compact()
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "incremental remove_edges requires an InMemory graph".into(),
            )),
        }
    }

    /// Explicitly compact buffered delta insertions and tombstones into the base 64B-aligned CSR.
    pub fn compact(&mut self) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                if !state.delta.is_empty() {
                    self.cache.clear();
                }
                state.compact_now()
            }
            GraphBacking::DiskScanned { .. } => Ok(()),
        }
    }

    /// Stream a single-pass two-pointer linear merge of the base CSR and any pending delta
    /// insertions/tombstones directly to 64-byte aligned Arrow IPC files (`<path>.indptr.arrow`,
    /// `<path>.edges.arrow`) without duplicating the base CSR in memory.
    pub fn compact_to_ipc(&self, path: &Path) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return export_graph_ipc(&snap.csr, path);
                }
                state.delta.compact_to_ipc(&state.base_fragment.csr, path)
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                export_graph_ipc(&mem, path)
            }
        }
    }

    /// Number of uncompacted delta upsert and tombstone entries currently buffered.
    pub fn pending_delta_edges(&self) -> usize {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if state.compacted_snapshot.get().is_some() {
                    0
                } else {
                    state.delta.pending_entries()
                }
            }
            GraphBacking::DiskScanned { .. } => 0,
        }
    }

    /// Configure the buffered delta entry threshold triggering automatic background CSR compaction.
    pub fn set_auto_compact_threshold(&mut self, threshold_edges: usize) {
        if let GraphBacking::InMemory { state } = &mut self.backing {
            state.auto_compact_threshold_edges = threshold_edges.max(1);
        }
    }

    /// True if per-edge millisecond timestamps are attached to this graph.
    pub fn has_timestamps(&self) -> bool {
        match &self.backing {
            GraphBacking::InMemory { state } => state
                .active_fragment()
                .ok()
                .is_some_and(|f| f.csr.timestamps_ms.is_some()),
            GraphBacking::DiskScanned { .. } => false,
        }
    }

    /// Borrow per-edge millisecond timestamps (`length == num_edges`) when attached.
    pub fn as_timestamps_ms(&self) -> Result<Option<&[i64]>> {
        Ok(self.as_csr()?.timestamps_ms.as_deref())
    }

    /// Query edge timestamp `(src, dst)` in milliseconds.
    pub fn edge_timestamp_ms(&self, src: usize, dst: usize) -> Result<Option<i64>> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.edge_timestamp_ms(src, dst);
                }
                if !state.delta.is_empty() {
                    return state
                        .delta
                        .edge_timestamp_ms(&state.base_fragment.csr, src, dst);
                }
                state.base_fragment.csr.edge_timestamp_ms(src, dst)
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "edge_timestamp_ms requires an InMemory graph".into(),
            )),
        }
    }

    /// Retain only edges whose millisecond timestamp lies within `[min_ts_ms, max_ts_ms]`.
    pub fn filter_time_window(&self, min_ts_ms: i64, max_ts_ms: i64) -> Result<Self> {
        let csr = self.as_csr()?;
        Ok(Self::from_csr(
            csr.filter_time_window(min_ts_ms, max_ts_ms)?,
        ))
    }

    /// Attach or replace multi-column Apache Arrow vertex properties (`num_rows == num_nodes`).
    pub fn set_node_properties(&mut self, batch: Option<RecordBatch>) -> Result<()> {
        self.compact()?;
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                let updated = state
                    .base_fragment
                    .csr
                    .as_ref()
                    .clone()
                    .with_node_properties(batch)?;
                state.base_fragment = Fragment::from_single_csr(Arc::new(updated));
                Ok(())
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "set_node_properties requires an InMemory graph".into(),
            )),
        }
    }

    /// Builder-style attachment of multi-column Apache Arrow vertex properties.
    pub fn with_node_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        self.set_node_properties(batch)?;
        Ok(self)
    }

    /// Attach or replace multi-column Apache Arrow edge properties (`num_rows == num_edges`).
    pub fn set_edge_properties(&mut self, batch: Option<RecordBatch>) -> Result<()> {
        self.compact()?;
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                let updated = state
                    .base_fragment
                    .csr
                    .as_ref()
                    .clone()
                    .with_edge_properties(batch)?;
                state.base_fragment = Fragment::from_single_csr(Arc::new(updated));
                Ok(())
            }
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "set_edge_properties requires an InMemory graph".into(),
            )),
        }
    }

    /// Builder-style attachment of multi-column Apache Arrow edge properties.
    pub fn with_edge_properties(mut self, batch: Option<RecordBatch>) -> Result<Self> {
        self.set_edge_properties(batch)?;
        Ok(self)
    }

    /// Borrow attached multi-column Apache Arrow vertex property table if present.
    pub fn node_properties(&self) -> Result<Option<&RecordBatch>> {
        Ok(self.as_csr()?.node_properties.as_ref())
    }

    /// Borrow attached multi-column Apache Arrow edge property table if present.
    pub fn edge_properties(&self) -> Result<Option<&RecordBatch>> {
        Ok(self.as_csr()?.edge_properties.as_ref())
    }

    // ========================================================================
    // ROUTINE GRAPH TOPOLOGY PROPERTIES, QUERIES & SUBGRAPHS
    // ========================================================================

    /// Total number of vertices $N$ ($O(1)$ even on billion-edge `scan_*` graphs).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    snap.csr.num_nodes
                } else {
                    state.delta.effective_num_nodes(&state.base_fragment.csr)
                }
            }
            GraphBacking::DiskScanned { catalog } => catalog.num_nodes,
        }
    }

    /// Total number of stored directed CSR edge entries $|E|$ ($O(1)$ even on `scan_*` graphs).
    #[inline]
    pub fn num_edges(&self) -> usize {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    snap.csr.num_edges()
                } else {
                    state.delta.effective_num_edges(&state.base_fragment.csr)
                }
            }
            GraphBacking::DiskScanned { catalog } => catalog.num_edges,
        }
    }

    /// True if edges are directed.
    #[inline]
    pub fn is_directed(&self) -> bool {
        match &self.backing {
            GraphBacking::InMemory { state } => state.base_fragment.csr.directed,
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
            GraphBacking::InMemory { state } => state.active_fragment_infallible().csr.max_degree,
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
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.out_degree(node_id);
                }
                if !state.delta.is_empty() {
                    return state.delta.out_degree(&state.base_fragment.csr, node_id);
                }
                state.base_fragment.csr.out_degree(node_id)
            }
            GraphBacking::DiskScanned { catalog } => catalog.out_degree_on_demand(node_id),
        }
    }

    /// In-degree of vertex `node_id`.
    pub fn in_degree(&self, node_id: usize) -> Result<u32> {
        match &self.backing {
            GraphBacking::InMemory { state } => state.active_fragment()?.csr.in_degree(node_id),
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
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.weighted_degree(node_id);
                }
                if !state.delta.is_empty() {
                    let (_, wts) = state.delta.neighbors(&state.base_fragment.csr, node_id)?;
                    return Ok(wts.into_iter().sum());
                }
                state.base_fragment.csr.weighted_degree(node_id)
            }
            GraphBacking::DiskScanned { catalog } => {
                let (_, wts) = catalog.neighbors_on_demand(node_id)?;
                Ok(wts.into_iter().sum())
            }
        }
    }

    /// Out-degrees of all $N$ vertices (on `DiskScanned`, reads only chunk offset headers).
    pub fn degrees(&self) -> Result<Vec<u32>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.degrees.clone()),
            GraphBacking::DiskScanned { catalog } => catalog.degrees_stream(),
        }
    }

    /// Degree frequency histogram `hist[d]` = count of vertices with out-degree `d`.
    pub fn degree_histogram(&self) -> Result<Vec<u64>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.degree_histogram()),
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
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    let (idx, w) = snap.csr.neighbors(node_id)?;
                    return Ok((idx.to_vec(), w.to_vec()));
                }
                if !state.delta.is_empty() {
                    return state.delta.neighbors(&state.base_fragment.csr, node_id);
                }
                let (idx, w) = state.base_fragment.csr.neighbors(node_id)?;
                Ok((idx.to_vec(), w.to_vec()))
            }
            GraphBacking::DiskScanned { catalog } => catalog.neighbors_on_demand(node_id),
        }
    }

    /// Query edge weight `(src, dst)` ($O(\log d_{\text{src}})$ binary search).
    pub fn edge_weight(&self, src: usize, dst: usize) -> Result<Option<f32>> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return snap.csr.edge_weight(src, dst);
                }
                if !state.delta.is_empty() {
                    return state.delta.edge_weight(&state.base_fragment.csr, src, dst);
                }
                state.base_fragment.csr.edge_weight(src, dst)
            }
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
    ///
    /// When incremental delta mutations are buffered and uncompacted, traverses only the local
    /// visited frontier ($O(|V_{\text{local}}| + |E_{\text{local}}|)$) without copying or compacting
    /// the full base CSR.
    pub fn subgraph(&self, seeds: &[u32], hops: usize) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(snap.csr.subgraph(seeds, hops)?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(state.delta.subgraph(
                        &state.base_fragment.csr,
                        seeds,
                        hops,
                    )?));
                }
                Ok(Self::from_csr(
                    state.base_fragment.csr.subgraph(seeds, hops)?,
                ))
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(Self::from_csr(catalog.subgraph_on_demand(seeds, hops)?))
            }
        }
    }

    /// Extract the induced subgraph over `keep_nodes` without full-graph compaction when delta
    /// mutations are buffered.
    pub fn induced_subgraph(&self, keep_nodes: &[u32]) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(snap.csr.induced_subgraph(keep_nodes)?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(
                        state
                            .delta
                            .induced_subgraph(&state.base_fragment.csr, keep_nodes)?,
                    ));
                }
                Ok(Self::from_csr(
                    state.base_fragment.csr.induced_subgraph(keep_nodes)?,
                ))
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(Self::from_csr(catalog.subgraph_on_demand(keep_nodes, 0)?))
            }
        }
    }

    /// Extract the induced subgraph over vertices present in standard portable `RoaringBitmap`
    /// bytes (`roaring_bytes`), without full-graph compaction when delta mutations are buffered
    /// and reading only touched chunks on `< 1 MB` `DiskScanned` graphs.
    pub fn filter_nodes_roaring(&self, roaring_bytes: &[u8]) -> Result<Self> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(filter_csr_roaring(&snap.csr, &bm)?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(filter_delta_roaring(
                        &state.base_fragment.csr,
                        &state.delta,
                        &bm,
                    )?));
                }
                Ok(Self::from_csr(filter_csr_roaring(
                    &state.base_fragment.csr,
                    &bm,
                )?))
            }
            GraphBacking::DiskScanned { catalog } => {
                Ok(Self::from_csr(filter_catalog_roaring(catalog, &bm)?))
            }
        }
    }

    /// Extract the $k$-hop neighborhood subgraph around `seeds` restricted strictly to vertices
    /// in portable `RoaringBitmap` bytes (`roaring_bytes`). Disallowed vertices are never entered.
    pub fn subgraph_roaring(
        &self,
        seeds: &[u32],
        hops: usize,
        roaring_bytes: &[u8],
    ) -> Result<Self> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return Ok(Self::from_csr(subgraph_csr_roaring(
                        &snap.csr, seeds, hops, &bm,
                    )?));
                }
                if !state.delta.is_empty() {
                    return Ok(Self::from_csr(subgraph_delta_roaring(
                        &state.base_fragment.csr,
                        &state.delta,
                        seeds,
                        hops,
                        &bm,
                    )?));
                }
                Ok(Self::from_csr(subgraph_csr_roaring(
                    &state.base_fragment.csr,
                    seeds,
                    hops,
                    &bm,
                )?))
            }
            GraphBacking::DiskScanned { catalog } => Ok(Self::from_csr(subgraph_catalog_roaring(
                catalog, seeds, hops, &bm,
            )?)),
        }
    }

    /// Breadth-First Search hop distances (`0..num_nodes`, `u32::MAX` if unreachable or masked out)
    /// restricted strictly to vertices in portable `RoaringBitmap` bytes (`roaring_bytes`).
    pub fn bfs_roaring(&self, source: u32, roaring_bytes: &[u8]) -> Result<Vec<u32>> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    return bfs_csr_roaring(&snap.csr, source, &bm);
                }
                if !state.delta.is_empty() {
                    return bfs_delta_roaring(&state.base_fragment.csr, &state.delta, source, &bm);
                }
                bfs_csr_roaring(&state.base_fragment.csr, source, &bm)
            }
            GraphBacking::DiskScanned { catalog } => bfs_catalog_roaring(catalog, source, &bm),
        }
    }

    /// Zero-copy PageRank restricted strictly to vertices in portable `RoaringBitmap` bytes
    /// (`roaring_bytes`), preserving `0..num_nodes` indexing (`0.0` outside the bitmap).
    pub fn pagerank_roaring(
        &self,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        roaring_bytes: &[u8],
    ) -> Result<PageRankResult> {
        self.ppr_roaring(&[], alpha, max_iters, tol_l1, roaring_bytes)
    }

    /// Zero-copy Personalized PageRank from `seeds` restricted strictly to vertices in portable
    /// `RoaringBitmap` bytes (`roaring_bytes`), preserving `0..num_nodes` indexing (`0.0` outside).
    pub fn ppr_roaring(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        roaring_bytes: &[u8],
    ) -> Result<PageRankResult> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        let (scores, iterations, l1_residual, _converged) = match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    ppr_csr_roaring(&snap.csr, seeds, alpha, max_iters, tol_l1, &bm)?
                } else if !state.delta.is_empty() {
                    ppr_delta_roaring(
                        &state.base_fragment.csr,
                        &state.delta,
                        seeds,
                        alpha,
                        max_iters,
                        tol_l1,
                        &bm,
                    )?
                } else {
                    ppr_csr_roaring(
                        &state.base_fragment.csr,
                        seeds,
                        alpha,
                        max_iters,
                        tol_l1,
                        &bm,
                    )?
                }
            }
            GraphBacking::DiskScanned { catalog } => {
                ppr_catalog_roaring(catalog, seeds, alpha, max_iters, tol_l1, &bm)?
            }
        };
        Ok(PageRankResult {
            scores,
            iterations,
            residual_l1: l1_residual,
        })
    }

    /// Extract an anti-context-explosion GraphRAG [`ContextGraphResult`] (`[Heuristic / Local Push Approx]`:
    /// $\varepsilon$-truncated bidirectional degree-penalized forward push + greedy multi-anchor
    /// bridge retention under strict `max_nodes` / `max_edges` / `RoaringBitmap` / `type_mask` budgets).
    pub fn context_subgraph(&self, opts: &ContextSubgraphOpts) -> Result<ContextGraphResult> {
        let raw: ContextSubgraphResult = match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    context_subgraph_csr(&snap.csr, opts)?
                } else if !state.delta.is_empty() {
                    context_subgraph_delta(&state.base_fragment.csr, &state.delta, opts)?
                } else {
                    context_subgraph_csr(&state.base_fragment.csr, opts)?
                }
            }
            GraphBacking::DiskScanned { catalog } => context_subgraph_catalog(catalog, opts)?,
        };
        Ok(ContextGraphResult {
            nodes: raw.nodes,
            edges: raw.edges,
            subgraph: Self::from_csr(raw.subgraph),
        })
    }

    /// Extract a cross-hop monotonic temporal [`CausalGraphResult`] (`edge_ts >= prev_arrival_ts`
    /// or strictly `>`) across multi-hop causal chains.
    pub fn causal_subgraph(&self, opts: &CausalSubgraphOpts) -> Result<CausalGraphResult> {
        let raw: CausalSubgraphResult = match &self.backing {
            GraphBacking::InMemory { state } => {
                if let Some(snap) = state.compacted_snapshot.get() {
                    causal_subgraph_csr(&snap.csr, opts)?
                } else if !state.delta.is_empty() {
                    causal_subgraph_delta(&state.base_fragment.csr, &state.delta, opts)?
                } else {
                    causal_subgraph_csr(&state.base_fragment.csr, opts)?
                }
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                causal_subgraph_csr(&mem, opts)?
            }
        };
        Ok(CausalGraphResult {
            nodes: raw.nodes,
            edges: raw.edges,
            subgraph: Self::from_csr(raw.subgraph),
        })
    }

    /// Leiden community detection restricted to vertices in portable `RoaringBitmap` bytes
    /// (`roaring_bytes`), mapping community IDs back to `0..num_nodes` (`u32::MAX` outside mask).
    pub fn leiden_roaring(&self, resolution: f32, roaring_bytes: &[u8]) -> Result<CommunityResult> {
        let bm = decode_roaring_bitmap(roaring_bytes)?;
        let n = self.num_nodes();
        let limit = n.min(u32::MAX as usize) as u32;
        let allowed: Vec<u32> = bm.iter().take_while(|&u| u < limit).collect();
        if allowed.is_empty() {
            return Ok(CommunityResult {
                labels: vec![u32::MAX; n],
                num_communities: 0,
                modularity: 0.0,
            });
        }
        let sub = self.filter_nodes_roaring(roaring_bytes)?;
        let sub_res = sub.leiden(resolution)?;
        let mut full_labels = vec![u32::MAX; n];
        for (sub_idx, &orig_u) in allowed.iter().enumerate() {
            full_labels[orig_u as usize] = sub_res.labels[sub_idx];
        }
        Ok(CommunityResult {
            labels: full_labels,
            num_communities: sub_res.num_communities,
            modularity: sub_res.modularity,
        })
    }

    /// Filter edges retaining `weight >= min_weight`.
    pub fn filter_edges(&self, min_weight: f32) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(Self::from_csr(
                state.active_fragment()?.csr.filter_edges(min_weight)?,
            )),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(Self::from_csr(mem.filter_edges(min_weight)?))
            }
        }
    }

    /// Symmetrize into an undirected [`Graph`].
    pub fn to_undirected(&self) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(Self::from_csr(
                state.active_fragment()?.csr.to_undirected()?,
            )),
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(Self::from_csr(mem.to_undirected()?))
            }
        }
    }

    /// Reverse all directed edges (`(u, v) -> (v, u)`).
    pub fn transpose(&self) -> Result<Self> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                Ok(Self::from_csr(state.active_fragment()?.csr.transpose()?))
            }
            GraphBacking::DiskScanned { catalog } => {
                let mem = catalog.materialize_in_memory()?;
                Ok(Self::from_csr(mem.transpose()?))
            }
        }
    }

    // ========================================================================
    // PLUGGABLE ANALYTICS DISPATCH (37 OPERATORS VIA BackendRegistry; SEE AnalyticsOp::precision())
    // ========================================================================

    /// Normalized out-degree centrality ($\frac{d(u)}{N-1}$).
    pub fn degree_centrality(&self) -> Result<Vec<f32>> {
        self.degree_centrality_on(false, resolve_engine(None)?)
    }

    /// Normalized degree or weighted strength centrality with explicit [`Engine`].
    pub fn degree_centrality_on(&self, weighted: bool, engine: Engine) -> Result<Vec<f32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::DegreeCentrality, &view)?
            .degree_centrality(&view, weighted)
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
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::EigenvectorCentrality, &view)?
            .eigenvector_centrality(&view, max_iters, tol)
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
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::KatzCentrality, &view)?
            .katz_centrality(&view, alpha, beta, max_iters, tol)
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
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::PageRank, &view)?
            .pagerank(&view, alpha, max_iters, tol_l1)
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
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Ppr, &view)?
            .ppr(&view, seeds, alpha, max_iters, tol_l1)
    }

    /// Kleinberg `HITS` Hub & Authority centrality.
    pub fn hits(&self, max_iters: u32, tol: f32) -> Result<HitsResult> {
        self.hits_on(max_iters, tol, resolve_engine(None)?)
    }

    /// Kleinberg `HITS` with explicit [`Engine`].
    pub fn hits_on(&self, max_iters: u32, tol: f32, engine: Engine) -> Result<HitsResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Hits, &view)?
            .hits(&view, max_iters, tol)
    }

    /// Brandes Betweenness Centrality (`k_samples = None` runs exact Brandes; `Some(K)` runs parallel $K$-pivot sampling).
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
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::BetweennessCentrality, &view)?
            .betweenness_centrality(&view, k_samples, normalized)
    }

    /// Wasserman-Faust disconnected-safe Closeness Centrality (`k_samples = None` exact all-pairs;
    /// `Some(K)` unbiased $K$-pivot sampling approximation with $O(1/\sqrt{K})$ error).
    pub fn closeness_centrality(&self, k_samples: Option<usize>) -> Result<Vec<f32>> {
        self.closeness_centrality_on(k_samples, resolve_engine(None)?)
    }

    /// Closeness Centrality with explicit [`Engine`].
    pub fn closeness_centrality_on(
        &self,
        k_samples: Option<usize>,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::ClosenessCentrality, &view)?
            .closeness_centrality(&view, k_samples)
    }

    /// Harmonic Centrality ($\frac{1}{N-1} \sum_{v \neq u} \frac{1}{d(u, v)}$; `k_samples = None`
    /// exact all-pairs, `Some(K)` $K$-pivot sampling approximation).
    pub fn harmonic_centrality(&self, k_samples: Option<usize>) -> Result<Vec<f32>> {
        self.harmonic_centrality_on(k_samples, resolve_engine(None)?)
    }

    /// Harmonic Centrality with explicit [`Engine`].
    pub fn harmonic_centrality_on(
        &self,
        k_samples: Option<usize>,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::HarmonicCentrality, &view)?
            .harmonic_centrality(&view, k_samples)
    }

    /// Beamer Direction-Optimizing Breadth-First Search returning hop distances (`u32::MAX` if unreachable).
    pub fn bfs(&self, source: u32) -> Result<Vec<u32>> {
        self.bfs_on(source, resolve_engine(None)?)
    }

    /// BFS with explicit [`Engine`].
    pub fn bfs_on(&self, source: u32, engine: Engine) -> Result<Vec<u32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Bfs, &view)?
            .bfs(&view, source)
    }

    /// Single-Source Shortest Paths (`Delta-Stepping` + `Dijkstra`).
    pub fn sssp(&self, source: u32, delta: f32) -> Result<Vec<f32>> {
        self.sssp_on(source, delta, resolve_engine(None)?)
    }

    /// SSSP with explicit [`Engine`].
    pub fn sssp_on(&self, source: u32, delta: f32, engine: Engine) -> Result<Vec<f32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Sssp, &view)?
            .sssp(&view, source, delta)
    }

    /// Point-to-point shortest path via native CSR binary-heap `A*` (`heuristic = 0.0`).
    pub fn astar(&self, source: u32, target: u32) -> Result<Option<(f32, Vec<u32>)>> {
        self.astar_with_heuristic_on(source, target, |_| 0.0, resolve_engine(None)?)
    }

    /// Point-to-point `A*` with custom admissible heuristic and explicit [`Engine`].
    pub fn astar_with_heuristic_on<H>(
        &self,
        source: u32,
        target: u32,
        mut heuristic: H,
        engine: Engine,
    ) -> Result<Option<(f32, Vec<u32>)>>
    where
        H: FnMut(u32) -> f32,
    {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Astar, &view)?
            .astar(&view, source, target, &mut heuristic)
    }

    /// Weakly Connected Components.
    pub fn wcc(&self) -> Result<Vec<u32>> {
        self.wcc_on(resolve_engine(None)?)
    }

    /// WCC with explicit [`Engine`].
    pub fn wcc_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Wcc, &view)?
            .wcc(&view)
    }

    /// Strongly Connected Components (Forward-Backward degree-0 trim + iterative stack-safe Tarjan).
    pub fn scc(&self) -> Result<Vec<u32>> {
        self.scc_on(resolve_engine(None)?)
    }

    /// SCC with explicit [`Engine`].
    pub fn scc_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Scc, &view)?
            .scc(&view)
    }

    /// Directed Acyclic Graph topological ordering (returns error if cycle detected).
    pub fn toposort(&self) -> Result<Vec<u32>> {
        self.toposort_on(resolve_engine(None)?)
    }

    /// Topological sort with explicit [`Engine`].
    pub fn toposort_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Toposort, &view)?
            .toposort(&view)
    }

    /// Minimum Spanning Forest returning `(u, v, weight)` edges.
    pub fn mst(&self) -> Result<Vec<(u32, u32, f32)>> {
        self.mst_on(resolve_engine(None)?)
    }

    /// Minimum Spanning Forest with explicit [`Engine`].
    pub fn mst_on(&self, engine: Engine) -> Result<Vec<(u32, u32, f32)>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Mst, &view)?
            .mst(&view)
    }

    /// Cut-vertices (articulation points) whose removal disconnects a component.
    pub fn articulation_points(&self) -> Result<Vec<u32>> {
        self.articulation_points_on(resolve_engine(None)?)
    }

    /// Articulation points with explicit [`Engine`].
    pub fn articulation_points_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::ArticulationPoints, &view)?
            .articulation_points(&view)
    }

    /// Bridge edges `(u, v)` whose removal disconnects a component.
    pub fn bridges(&self) -> Result<Vec<(u32, u32)>> {
        self.bridges_on(resolve_engine(None)?)
    }

    /// Bridge edges with explicit [`Engine`].
    pub fn bridges_on(&self, engine: Engine) -> Result<Vec<(u32, u32)>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Bridges, &view)?
            .bridges(&view)
    }

    /// Multi-level Leiden community clustering with Modularity ($Q$) (`[Heuristic]`: modularity/CPM
    /// maximization is NP-hard; uses local moving + connectivity-guaranteed refinement).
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
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Leiden, &view)?
            .leiden(&view, resolution, objective)
    }

    /// Multi-level Louvain modularity community clustering (`[Heuristic]` local modularity aggregation).
    pub fn louvain(&self, resolution: f32) -> Result<CommunityResult> {
        self.louvain_on(resolution, resolve_engine(None)?)
    }

    /// Louvain clustering with explicit [`Engine`].
    pub fn louvain_on(&self, resolution: f32, engine: Engine) -> Result<CommunityResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Louvain, &view)?
            .louvain(&view, resolution)
    }

    /// Parallel weighted Label Propagation (`lpa`, `[Heuristic]` iterative neighbor-weight voting).
    pub fn lpa(&self, max_iters: u32) -> Result<CommunityResult> {
        self.lpa_on(max_iters, resolve_engine(None)?)
    }

    /// Label Propagation with explicit [`Engine`].
    pub fn lpa_on(&self, max_iters: u32, engine: Engine) -> Result<CommunityResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Lpa, &view)?
            .lpa(&view, max_iters)
    }

    /// Batagelj-Zaversnik $O(N + |E|)$ K-Core decomposition.
    pub fn k_core(&self) -> Result<Vec<u32>> {
        self.k_core_on(resolve_engine(None)?)
    }

    /// K-Core decomposition with explicit [`Engine`].
    pub fn k_core_on(&self, engine: Engine) -> Result<Vec<u32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::KCore, &view)?
            .k_core(&view)
    }

    /// Degree-Ordered DAG Wedge Intersection triangle counting & local/global clustering coefficients.
    pub fn triangles(&self) -> Result<TriangleResult> {
        self.triangles_on(resolve_engine(None)?)
    }

    /// Triangle counting & clustering coefficients with explicit [`Engine`].
    pub fn triangles_on(&self, engine: Engine) -> Result<TriangleResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Triangles, &view)?
            .triangles(&view)
    }

    /// Per-vertex local clustering coefficients (`length == num_nodes`).
    pub fn clustering_coefficient(&self) -> Result<Vec<f32>> {
        self.clustering_coefficient_on(resolve_engine(None)?)
    }

    /// Per-vertex local clustering coefficients with explicit [`Engine`].
    pub fn clustering_coefficient_on(&self, engine: Engine) -> Result<Vec<f32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::ClusteringCoefficient, &view)?
            .clustering_coefficient(&view)
    }

    /// Synchronous programmable message passing / generalized semiring (`propagate`) on current [`Engine`].
    pub fn propagate(&self, spec: &PropagateSpec) -> Result<PropagateResult> {
        self.propagate_on(spec, resolve_engine(None)?)
    }

    /// Synchronous programmable message passing / generalized semiring with explicit [`Engine`].
    pub fn propagate_on(&self, spec: &PropagateSpec, engine: Engine) -> Result<PropagateResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::Propagate, &view)?
            .propagate(&view, spec)
    }

    /// Single-source negative-weight shortest paths + reachable negative-cycle detection (`bellman_ford`).
    pub fn bellman_ford(&self, source: u32) -> Result<BellmanFordResult> {
        self.bellman_ford_on(source, resolve_engine(None)?)
    }

    /// Bellman-Ford shortest paths with explicit [`Engine`].
    pub fn bellman_ford_on(&self, source: u32, engine: Engine) -> Result<BellmanFordResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::BellmanFord, &view)?
            .bellman_ford(&view, source)
    }

    /// Yen's Top-$K$ loopless simple shortest paths from `source` to `target`.
    pub fn k_shortest_paths(
        &self,
        source: u32,
        target: u32,
        k: usize,
    ) -> Result<Vec<ShortestPath>> {
        self.k_shortest_paths_on(source, target, k, resolve_engine(None)?)
    }

    /// Yen's Top-$K$ loopless simple shortest paths with explicit [`Engine`].
    pub fn k_shortest_paths_on(
        &self,
        source: u32,
        target: u32,
        k: usize,
        engine: Engine,
    ) -> Result<Vec<ShortestPath>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::KShortestPaths, &view)?
            .k_shortest_paths(&view, source, target, k)
    }

    /// Iterative cycle witness extraction (`None` if acyclic; `Some(vertices)` if a cycle exists).
    pub fn find_cycle(&self, source: Option<u32>) -> Result<Option<Vec<u32>>> {
        self.find_cycle_on(source, resolve_engine(None)?)
    }

    /// Cycle witness extraction with explicit [`Engine`].
    pub fn find_cycle_on(&self, source: Option<u32>, engine: Engine) -> Result<Option<Vec<u32>>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::FindCycle, &view)?
            .find_cycle(&view, source)
    }

    /// Dinic maximum `s-t` flow and minimum `s-t` cut partition using edge weights as capacities.
    pub fn max_flow(&self, source: u32, sink: u32) -> Result<MaxFlowResult> {
        self.max_flow_on(source, sink, resolve_engine(None)?)
    }

    /// Dinic maximum `s-t` flow and minimum `s-t` cut with explicit [`Engine`].
    pub fn max_flow_on(&self, source: u32, sink: u32, engine: Engine) -> Result<MaxFlowResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::MaxFlow, &view)?
            .max_flow(&view, source, sink)
    }

    /// Wang-Cheng $O(|E|^{1.5})$ triangle-support edge peeling (`k_truss`).
    pub fn k_truss(&self) -> Result<KTrussResult> {
        self.k_truss_on(resolve_engine(None)?)
    }

    /// K-Truss edge decomposition with explicit [`Engine`].
    pub fn k_truss_on(&self, engine: Engine) -> Result<KTrussResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::KTruss, &view)?
            .k_truss(&view)
    }

    /// Welsh-Powell degree-descending greedy proper vertex coloring (`[Heuristic Upper Bound]`:
    /// minimum chromatic number $\chi(G)$ is NP-hard; guarantees conflict-free coloring with `num_colors >= χ(G)`).
    pub fn greedy_coloring(&self) -> Result<ColoringResult> {
        self.greedy_coloring_on(resolve_engine(None)?)
    }

    /// Greedy vertex coloring with explicit [`Engine`].
    pub fn greedy_coloring_on(&self, engine: Engine) -> Result<ColoringResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::GreedyColoring, &view)?
            .greedy_coloring(&view)
    }

    /// Parallel topological link prediction scores over `(u, v)` candidate pairs.
    pub fn link_prediction(
        &self,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
    ) -> Result<Vec<f32>> {
        self.link_prediction_on(pairs, metric, resolve_engine(None)?)
    }

    /// Link prediction scores with explicit [`Engine`].
    pub fn link_prediction_on(
        &self,
        pairs: &[(u32, u32)],
        metric: LinkPredictionMetric,
        engine: Engine,
    ) -> Result<Vec<f32>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::LinkPrediction, &view)?
            .link_prediction(&view, pairs, metric)
    }

    /// General-graph Edmonds Blossom maximum-weight matching.
    pub fn max_weight_matching(&self, max_cardinality: bool) -> Result<MatchingResult> {
        self.max_weight_matching_on(max_cardinality, resolve_engine(None)?)
    }

    /// Edmonds Blossom maximum-weight matching with explicit [`Engine`].
    pub fn max_weight_matching_on(
        &self,
        max_cardinality: bool,
        engine: Engine,
    ) -> Result<MatchingResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::MaxWeightMatching, &view)?
            .max_weight_matching(&view, max_cardinality)
    }

    /// Kou-Markowsky-Berman $2(1 - 1/|L|)$-approximation Steiner Tree over `terminals`
    /// (general graph Steiner Tree is NP-hard; returns a bounded-ratio approximate tree).
    pub fn steiner_tree(&self, terminals: &[u32]) -> Result<Vec<(u32, u32, f32)>> {
        self.steiner_tree_on(terminals, resolve_engine(None)?)
    }

    /// Kou-Markowsky-Berman $2(1 - 1/|L|)$-approximation Steiner Tree with explicit [`Engine`].
    pub fn steiner_tree_on(
        &self,
        terminals: &[u32],
        engine: Engine,
    ) -> Result<Vec<(u32, u32, f32)>> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::SteinerTree, &view)?
            .steiner_tree(&view, terminals)
    }

    /// Fit an Exponential Random Graph Model (`ERGM`) using Exact MPLE, Raftery Horvitz-Thompson
    /// Case-Control Sampled MPLE, or parallel multi-chain Tie-No-Tie (`TNT`) MCMC-MLE (`statistical_estimator`).
    pub fn ergm_fit(&self, opts: &ErgmFitOpts) -> Result<ErgmFitResult> {
        self.ergm_fit_on(opts, resolve_engine(None)?)
    }

    /// Fit an Exponential Random Graph Model (`ERGM`) with explicit [`Engine`].
    pub fn ergm_fit_on(&self, opts: &ErgmFitOpts, engine: Engine) -> Result<ErgmFitResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::ErgmFit, &view)?
            .ergm_fit(&view, opts)
    }

    /// Fit an Exponential Random Graph Model from a JSON [`ErgmFitOpts`] payload, returning JSON [`ErgmFitResult`].
    pub fn ergm_fit_json(&self, opts_json: &str, engine: Engine) -> Result<String> {
        let opts: ErgmFitOpts = serde_json::from_str(opts_json)
            .map_err(|e| Error::InvalidArgument(format!("invalid ErgmFitOpts JSON: {e}")))?;
        let res = self.ergm_fit_on(&opts, engine)?;
        serde_json::to_string(&res)
            .map_err(|e| Error::InvalidArgument(format!("ErgmFitResult JSON serialize error: {e}")))
    }

    /// Simulate a new binary simple [`Graph`] from an Exponential Random Graph Model via Tie-No-Tie (`TNT`) MCMC.
    pub fn ergm_simulate(&self, opts: &ErgmSimulateOpts) -> Result<Graph> {
        self.ergm_simulate_on(opts, resolve_engine(None)?)
    }

    /// Simulate an Exponential Random Graph Model network with explicit [`Engine`].
    pub fn ergm_simulate_on(&self, opts: &ErgmSimulateOpts, engine: Engine) -> Result<Graph> {
        let view = self.view();
        let csr = self
            .resolve_plugin(&engine, AnalyticsOp::ErgmSimulate, &view)?
            .ergm_simulate(&view, opts)?;
        Ok(Graph::from_csr(csr))
    }

    /// Simulate an Exponential Random Graph Model network from a JSON [`ErgmSimulateOpts`] payload.
    pub fn ergm_simulate_json(&self, opts_json: &str, engine: Engine) -> Result<Graph> {
        let opts: ErgmSimulateOpts = serde_json::from_str(opts_json)
            .map_err(|e| Error::InvalidArgument(format!("invalid ErgmSimulateOpts JSON: {e}")))?;
        self.ergm_simulate_on(&opts, engine)
    }

    /// Run parallel Tie-No-Tie (`TNT`) Monte Carlo Goodness-of-Fit diagnostics (`ergm_gof`)
    /// comparing observed degree, edgewise shared partner (`ESP`), and geodesic distance
    /// distributions against `opts.nsim` simulated ERGM networks (`statistical_estimator`).
    pub fn ergm_gof(&self, opts: &ErgmGofOpts) -> Result<ErgmGofResult> {
        self.ergm_gof_on(opts, resolve_engine(None)?)
    }

    /// Run ERGM Goodness-of-Fit diagnostics (`ergm_gof`) with explicit [`Engine`].
    pub fn ergm_gof_on(&self, opts: &ErgmGofOpts, engine: Engine) -> Result<ErgmGofResult> {
        let view = self.view();
        self.resolve_plugin(&engine, AnalyticsOp::ErgmGof, &view)?
            .ergm_gof(&view, opts)
    }

    /// Run ERGM Goodness-of-Fit diagnostics from a JSON [`ErgmGofOpts`] payload, returning JSON [`ErgmGofResult`].
    pub fn ergm_gof_json(&self, opts_json: &str, engine: Engine) -> Result<String> {
        let opts: ErgmGofOpts = serde_json::from_str(opts_json)
            .map_err(|e| Error::InvalidArgument(format!("invalid ErgmGofOpts JSON: {e}")))?;
        let res = self.ergm_gof_on(&opts, engine)?;
        serde_json::to_string(&res)
            .map_err(|e| Error::InvalidArgument(format!("ErgmGofResult JSON serialize error: {e}")))
    }

    /// Two-stage candidate edge refinement over this graph's existing edges: evaluates `spec`
    /// (`where_expr`, `weight_expr`, `direction`, `top_k`, `threshold_tau`, and `edge_attrs`) in $O(|E|)$.
    pub fn map_edges_kernel(
        &self,
        nodes: Option<&NodeFeatureTable>,
        spec: &EdgeKernelSpec,
    ) -> Result<Graph> {
        let mut owned_nodes = nodes.cloned();
        if let Some(ref mut nt) = owned_nodes {
            nt.ensure_derived_caches()?;
        }
        let csr_ref = self.as_csr()?;
        let refined = tg_kernels_cpu::map_edges_kernel_cpu(csr_ref, owned_nodes.as_ref(), spec)?;
        Ok(Graph::from_csr(refined))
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
#[derive(Debug, Clone)]
pub struct FeatureSet {
    backing: FeatureBacking,
}

impl FeatureSet {
    /// Wrap an in-memory [`BipartiteFeatureSet`].
    pub fn from_raw(inner: BipartiteFeatureSet) -> Self {
        ensure_builtin_backends();
        Self {
            backing: FeatureBacking::InMemory(Arc::new(inner)),
        }
    }

    /// Wrap an out-of-core [`DiskFeatureCatalog`] (`scan_features_csv*`).
    pub fn from_disk_catalog(catalog: DiskFeatureCatalog) -> Self {
        ensure_builtin_backends();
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

    /// Borrow a [`FeatureView`] for plugin execution.
    #[inline]
    pub fn view(&self) -> FeatureView<'_> {
        match &self.backing {
            FeatureBacking::InMemory(b) => FeatureView::InMemory(b),
            FeatureBacking::DiskSharded { catalog, .. } => FeatureView::DiskSharded(catalog),
        }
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

    /// Extract a contiguous tile shard `[start_nodes .. start_nodes + count_nodes)` for out-of-core tiling or distributed scatter.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<EntityTileShard> {
        match &self.backing {
            FeatureBacking::InMemory(b) => b.slice_tile(start_nodes, count_nodes),
            FeatureBacking::DiskSharded { catalog, .. } => {
                catalog.slice_tile(start_nodes, count_nodes)
            }
        }
    }

    /// Return an `Arc<BipartiteFeatureSet>` (materializing disk-sharded features if necessary).
    pub fn to_bipartite_arc(&self) -> Result<Arc<BipartiteFeatureSet>> {
        match &self.backing {
            FeatureBacking::InMemory(b) => Ok(Arc::clone(b)),
            FeatureBacking::DiskSharded { catalog, .. } => {
                let tile = catalog.slice_tile(0, catalog.num_nodes)?;
                let fs = BipartiteFeatureSet::new(
                    tile.num_nodes,
                    tile.num_entities,
                    tile.indptr,
                    tile.indices,
                    catalog.idf_weights.clone(),
                    catalog.load_node_names()?,
                    None,
                )?;
                Ok(Arc::new(fs))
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
        ensure_builtin_backends();
        let fview = self.view();
        let plugin = global_registry().resolve_analytics(
            &engine,
            AnalyticsOp::ImplicitPpr,
            fview.backing_kind(),
            self.num_nodes(),
            false,
        )?;
        plugin.implicit_ppr(&fview, seeds, alpha, max_iters, tol_l1)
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

    fn dispatch_tile_pair(
        &self,
        anchor_shard: &EntityTileShard,
        incoming_shard: &EntityTileShard,
        threshold_tau: f32,
        mode: SimilarityMode,
        engine: &Engine,
        workspace: &mut TopKHeapWorkspace,
    ) -> Result<()> {
        let idf_weights = self.idf_weights();
        let work_estimate = anchor_shard
            .num_nodes
            .saturating_mul(incoming_shard.num_nodes);
        match mode {
            SimilarityMode::Exact => {
                let kernel = global_registry().resolve_kernel(
                    engine,
                    KernelOp::Jaccard,
                    work_estimate,
                    workspace.top_k,
                )?;
                kernel.jaccard_tile(
                    anchor_shard,
                    incoming_shard,
                    idf_weights,
                    threshold_tau,
                    workspace,
                )
            }
            SimilarityMode::ApproxDoph => {
                let kernel = global_registry().resolve_kernel(
                    engine,
                    KernelOp::MinHash,
                    work_estimate,
                    workspace.top_k,
                )?;
                let anchor_sigs =
                    encode_doph_signatures(anchor_shard, idf_weights, DEFAULT_DOPH_SEED)?;
                let incoming_sigs =
                    encode_doph_signatures(incoming_shard, idf_weights, DEFAULT_DOPH_SEED)?;
                kernel.minhash_tile(&anchor_sigs, &incoming_sigs, threshold_tau, workspace)
            }
        }
    }

    fn build_with_mode(
        &self,
        opts: &BuildOpts,
        mode: SimilarityMode,
        engine: Engine,
    ) -> Result<Graph> {
        ensure_builtin_backends();
        if opts.top_k == 0 {
            return Err(Error::InvalidArgument("opts.top_k must be >= 1".into()));
        }
        if !(0.0..=1.0).contains(&opts.threshold_tau) {
            return Err(Error::InvalidArgument(format!(
                "opts.threshold_tau {} must lie in [0.0, 1.0]",
                opts.threshold_tau
            )));
        }

        let kernel_op = match mode {
            SimilarityMode::Exact => KernelOp::Jaccard,
            SimilarityMode::ApproxDoph => KernelOp::MinHash,
        };

        // Check if `engine` selects a registered distributed similarity builder first:
        if let Engine::Named(ref name) = engine {
            if let Some(dist_builder) = lookup_distributed_builder(name) {
                let mut csr = dist_builder.build_similarity_graph(self, opts, mode)?;
                if csr.node_names.is_none() && csr.num_nodes == self.num_nodes() {
                    csr.node_names = self.load_node_names()?;
                }
                let tile_nodes = opts.tile_nodes.max(1);
                if let Some(ref dir) = opts.out_dir {
                    export_graph_graphar(&csr, dir, tile_nodes)?;
                    if opts.return_disk_scanned {
                        return scan_graphar(dir);
                    }
                }
                return Ok(Graph::from_csr(csr));
            }
        }

        // Validate explicit backend capability & availability upfront before touching disk or shards:
        let _ = global_registry().resolve_kernel(&engine, kernel_op, 0, opts.top_k)?;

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

        if opts.return_disk_scanned {
            if let Some(ref out_dir) = opts.out_dir {
                let catalog =
                    self.build_local_streaming_graphar(opts, mode, tile_nodes, &engine, out_dir)?;
                return Ok(Graph::from_catalog(catalog));
            }
        }

        let mut csr = self.build_local_ping_pong(opts, mode, tile_nodes, &engine)?;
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
                self.dispatch_tile_pair(
                    &anchor_shard,
                    &incoming_shard,
                    opts.threshold_tau,
                    mode,
                    engine,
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
                    self.dispatch_tile_pair(
                        &anchor_shard,
                        &incoming_shard,
                        opts.threshold_tau,
                        mode,
                        engine,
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
                    self.dispatch_tile_pair(
                        &anchor_shard,
                        &incoming_shard,
                        opts.threshold_tau,
                        mode,
                        engine,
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
                    self.dispatch_tile_pair(
                        anchor_shard,
                        incoming_shard,
                        opts.threshold_tau,
                        mode,
                        engine,
                        &mut workspace,
                    )?;
                }
                workspace.into_csr_tile()
            })?;

            csr_tiles.push(csr_tile);
        }

        CsrGraph::concat_tiles(&csr_tiles)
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
        ensure_builtin_backends();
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

    /// Borrow underlying `Arc<DenseVectorSet>` in $O(1)$.
    #[inline]
    pub fn as_dense_arc(&self) -> Arc<DenseVectorSet> {
        Arc::clone(&self.inner)
    }

    /// Extract a contiguous L2-normalized vector tile `[start_nodes .. start_nodes + count_nodes)`.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<VectorTileShard> {
        self.inner.slice_tile(start_nodes, count_nodes)
    }

    /// Build a Top-K Cosine KNN similarity [`Graph`] via tiled SIMD GEMM, GPU shaders, or distributed workers.
    pub fn build_cosine_knn(&self, opts: &BuildOpts) -> Result<Graph> {
        self.build_cosine_knn_on(opts, resolve_engine(None)?)
    }

    /// Build a Top-K Cosine KNN similarity [`Graph`] with explicit [`Engine`].
    pub fn build_cosine_knn_on(&self, opts: &BuildOpts, engine: Engine) -> Result<Graph> {
        ensure_builtin_backends();
        if opts.top_k == 0 {
            return Err(Error::InvalidArgument("opts.top_k must be >= 1".into()));
        }
        if !(-1.0..=1.0).contains(&opts.threshold_tau) {
            return Err(Error::InvalidArgument(format!(
                "cosine threshold_tau {} must lie in [-1.0, 1.0]",
                opts.threshold_tau
            )));
        }

        if let Engine::Named(ref name) = engine
            && let Some(dist_builder) = lookup_distributed_builder(name)
        {
            let mut csr = dist_builder.build_cosine_knn_graph(self, opts)?;
            if csr.node_names.is_none() && csr.num_nodes == self.inner.num_nodes {
                csr.node_names.clone_from(&self.inner.node_names);
            }
            let tile_nodes = opts.tile_nodes.max(1);
            if let Some(ref dir) = opts.out_dir {
                export_graph_graphar(&csr, dir, tile_nodes)?;
                if opts.return_disk_scanned {
                    return scan_graphar(dir);
                }
            }
            return Ok(Graph::from_csr(csr));
        }

        // Validate explicit backend upfront:
        let _ = global_registry().resolve_kernel(&engine, KernelOp::CosineKnn, 0, opts.top_k)?;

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

        let mut csr_tiles = Vec::with_capacity(num_tiles);
        for anchor in &shards {
            let mut workspace =
                TopKHeapWorkspace::new(anchor.start_node_id, anchor.num_nodes, opts.top_k)?;
            for incoming in &shards {
                let work_est = anchor
                    .num_nodes
                    .saturating_mul(incoming.num_nodes)
                    .saturating_mul(anchor.dim);
                let kernel = global_registry().resolve_kernel(
                    &engine,
                    KernelOp::CosineKnn,
                    work_est,
                    opts.top_k,
                )?;
                match opts.precision {
                    VectorPrecision::F32 => {
                        kernel.cosine_knn_tile(
                            anchor,
                            incoming,
                            opts.threshold_tau,
                            &mut workspace,
                        )?;
                    }
                    VectorPrecision::F16 => {
                        kernel.cosine_knn_f16_tile(
                            anchor,
                            incoming,
                            opts.threshold_tau,
                            &mut workspace,
                        )?;
                    }
                }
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

/// Import an existing graph into memory from a CSV/TSV edge list with explicit column names.
pub fn import_csv_with(path: &Path, opts: &CsvEdgeOpts) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_csv_with(path, opts)?))
}

/// Lazily mount a large CSV/TSV edge list via external 2-pass bucket-sorting into chunked disk files.
pub fn scan_csv(path: &Path, has_header: bool, delimiter: u8, directed: bool) -> Result<Graph> {
    Ok(Graph::from_catalog(scan_graph_csv(
        path, has_header, delimiter, directed,
    )?))
}

/// Lazily mount a large CSV/TSV edge list with explicit column names and persistent `cache_dir`.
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

/// Import a temporal graph into memory from `(src, dst, weight, timestamp_ms)` edge tuples.
pub fn import_temporal_edges(
    num_nodes_hint: Option<usize>,
    edges: &[(u32, u32, f32, i64)],
    directed: bool,
) -> Result<Graph> {
    Ok(Graph::from_csr(CsrGraph::from_temporal_edges(
        num_nodes_hint,
        edges,
        directed,
    )?))
}

/// Import an existing graph directly from in-memory Apache Arrow [`RecordBatch`]es.
pub fn import_arrow(batches: &[RecordBatch], opts: &ArrowEdgeOpts) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_arrow_batches(batches, opts)?))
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

/// Lazily mount an Apache GraphAr directory (`< 1 MB` initial RAM) for out-of-core streaming.
pub fn scan_graphar(root_dir: &Path) -> Result<Graph> {
    Ok(Graph::from_catalog(DiskGraphCatalog::scan_graphar(
        root_dir,
    )?))
}

/// Lazily mount 64-byte aligned Arrow IPC graph files (`< 1 MB` initial RAM).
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

/// Import an existing graph into memory from PostgreSQL via `COPY (<query>) TO STDOUT (FORMAT BINARY)`.
pub fn import_pg(dsn: &str, query: &str, directed: bool) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_pg(dsn, query, directed)?))
}

/// Import an existing graph into memory from PostgreSQL with [`PgEdgeOpts`].
pub fn import_pg_with(dsn: &str, query: &str, opts: &PgEdgeOpts) -> Result<Graph> {
    Ok(Graph::from_csr(import_graph_pg_with(dsn, query, opts)?))
}

/// Stream a larger-than-RAM PostgreSQL edge query into an out-of-core disk-scanned [`Graph`] (`< 1 MB` RAM).
pub fn scan_pg(dsn: &str, query: &str, cache_dir: Option<&Path>, directed: bool) -> Result<Graph> {
    Ok(Graph::from_catalog(scan_graph_pg(
        dsn, query, cache_dir, directed,
    )?))
}

/// Stream a larger-than-RAM PostgreSQL edge query into an out-of-core [`Graph`] with [`PgEdgeOpts`].
pub fn scan_pg_with(dsn: &str, query: &str, opts: &PgEdgeOpts) -> Result<Graph> {
    Ok(Graph::from_catalog(scan_graph_pg_with(dsn, query, opts)?))
}

/// Stream `pgvector` (`vector` / `halfvec`) or `float4[]` / `float8[]` embeddings from PostgreSQL
/// via binary `COPY` into an L2-normalized [`VectorSet`].
pub fn load_vectors_pg(dsn: &str, query: &str) -> Result<VectorSet> {
    Ok(VectorSet::from_raw(core_load_vectors_pg(dsn, query)?))
}

/// Bulk-write edges of `graph` into PostgreSQL `table` via `COPY ... FROM STDIN (FORMAT BINARY)`.
pub fn export_pg(graph: &Graph, dsn: &str, table: &str) -> Result<usize> {
    graph.export_pg(dsn, table)
}

/// Bulk-write per-vertex `f32` scores (`(node_id, score)`) into PostgreSQL `table` via binary `COPY`.
pub fn export_node_scores_pg(
    graph: &Graph,
    dsn: &str,
    table: &str,
    scores: &[f32],
) -> Result<usize> {
    graph.export_node_scores_pg(dsn, table, scores)
}

/// Bulk-write per-vertex `u32` labels (`(node_id, label)`) into PostgreSQL `table` via binary `COPY`.
pub fn export_node_labels_pg(
    graph: &Graph,
    dsn: &str,
    table: &str,
    labels: &[u32],
) -> Result<usize> {
    graph.export_node_labels_pg(dsn, table, labels)
}

/// Return `true` when TideGraph was compiled with `--features postgres`.
#[inline]
pub const fn has_postgres_backend() -> bool {
    has_postgres_connector()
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

/// Lazily shard and rarity-encode a multi-gigabyte CSV feature table onto Arrow IPC disk tiles.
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

/// Lazily shard and rarity-encode a CSV feature table onto Arrow IPC disk tiles with explicit options.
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

/// Pure zero-compute export of an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML viewer to `html_path`.
pub fn export_html(graph: &Graph, html_path: &Path) -> Result<()> {
    graph.export_html(html_path)
}

/// Pure zero-compute export of an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML viewer with [`VizOpts`].
pub fn export_html_with(graph: &Graph, html_path: &Path, opts: &VizOpts) -> Result<()> {
    graph.export_html_with(html_path, opts)
}

/// Stream a single-pass linear merge of `graph`'s base CSR and pending delta mutations directly into Arrow IPC files.
pub fn compact_to_ipc(graph: &Graph, ipc_path: &Path) -> Result<()> {
    graph.compact_to_ipc(ipc_path)
}

/// Result of [`Graph::context_subgraph`] pairing ranked [`ContextNode`]s and [`ContextEdge`]s
/// with an executable induced [`Graph`].
#[derive(Debug, Clone)]
pub struct ContextGraphResult {
    pub nodes: Vec<ContextNode>,
    pub edges: Vec<ContextEdge>,
    pub subgraph: Graph,
}

/// Result of [`Graph::causal_subgraph`] pairing temporal [`CausalNode`]s and [`ContextEdge`]s
/// with an executable induced [`Graph`].
#[derive(Debug, Clone)]
pub struct CausalGraphResult {
    pub nodes: Vec<CausalNode>,
    pub edges: Vec<ContextEdge>,
    pub subgraph: Graph,
}

/// True when TideGraph was compiled with `--features redb` (`LocalMetaStore`).
#[inline]
pub const fn has_redb_backend() -> bool {
    has_redb_store()
}

/// True when TideGraph was compiled with `--features object-store` (`s3://`, `oss://`, `cos://` GraphAr).
#[inline]
pub const fn has_object_store_backend() -> bool {
    has_object_store_connector()
}

/// Import a typed provenance [`Graph`] from `(src, dst, weight, edge_type, edge_seq_id)` tuples
/// and optional per-vertex `node_types`.
pub fn import_typed_edges(
    num_nodes_hint: Option<usize>,
    edges: &[(u32, u32, f32, u16, i64)],
    node_types: Option<Vec<u16>>,
    directed: bool,
) -> Result<Graph> {
    ensure_builtin_backends();
    Ok(Graph::from_csr(CsrGraph::from_typed_edges(
        num_nodes_hint,
        edges,
        node_types,
        directed,
    )?))
}

/// Import an Apache `GraphAr` graph directly from an object store URI (`s3://`, `oss://`, `cos://`, `http(s)://`, `file://`, `memory://`).
pub fn import_graphar_uri(uri: &str) -> Result<Graph> {
    ensure_builtin_backends();
    Ok(Graph::from_csr(core_import_graphar_uri(uri)?))
}

/// Encode `u32` vertex IDs into standard portable `RoaringBitmap` bytes.
pub fn encode_roaring(nodes: &[u32]) -> Result<Vec<u8>> {
    encode_roaring_bitmap(nodes)
}

/// Decode standard portable `RoaringBitmap` bytes into sorted `u32` vertex IDs.
pub fn decode_roaring(roaring_bytes: &[u8]) -> Result<Vec<u32>> {
    decode_roaring_nodes(roaring_bytes)
}

/// Build a [`Graph`] from multi-modal [`NodeFeatureTable`] and programmable [`EdgeKernelSpec`] on the current [`Engine`].
pub fn build_from_kernel(nodes: &NodeFeatureTable, spec: &EdgeKernelSpec) -> Result<Graph> {
    build_from_kernel_on(nodes, spec, resolve_engine(None)?)
}

/// Build a [`Graph`] from multi-modal [`NodeFeatureTable`] and programmable [`EdgeKernelSpec`] on an explicit [`Engine`].
pub fn build_from_kernel_on(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    engine: Engine,
) -> Result<Graph> {
    ensure_builtin_backends();
    let mut prepared = nodes.clone();
    prepared.ensure_derived_caches()?;

    if let Engine::Named(ref name) = engine
        && let Some(dist_builder) = lookup_distributed_builder(name)
    {
        let csr = dist_builder.build_custom_kernel_graph(&prepared, spec)?;
        return Ok(Graph::from_csr(csr));
    }

    let n = prepared.num_nodes;
    let work_est = match spec.blocking {
        CandidateBlocking::AllPairs => n.saturating_mul(n),
        _ => 0,
    };
    let eff_topk = spec.top_k.max(1);
    let kernel = global_registry().resolve_kernel(
        &engine,
        KernelOp::CustomEdgeKernel,
        work_est,
        eff_topk,
    )?;

    // GPU tiled path when `kernel.tier() == LocalGpu` and `spec.top_k > 0` under `AllPairs`:
    if kernel.tier() == tg_backend::BackendTier::LocalGpu {
        if spec.top_k == 0 {
            return Err(Error::BackendUnsupported {
                backend: engine.as_str().to_string(),
                algorithm: "build_edge_kernel".into(),
                reason: "GPU edge kernel requires bounded top_k >= 1; pass top_k >= 1 or use Engine::Cpu for unbounded output"
                    .into(),
            });
        }
        if !matches!(spec.blocking, CandidateBlocking::AllPairs) {
            return Err(Error::BackendUnsupported {
                backend: engine.as_str().to_string(),
                algorithm: "build_edge_kernel".into(),
                reason: "bucket/window/LSH candidate blocking runs on multi-core CPU; use CandidateBlocking::AllPairs for GPU tile sweep or Engine::Auto / Engine::Cpu"
                    .into(),
            });
        }
        if n == 0 {
            let mut g = CsrGraph::new(0, vec![0], Vec::new(), Vec::new())?;
            g.directed = spec.direction != EdgeDirectionMode::Undirected;
            return Ok(Graph::from_csr(g));
        }

        let mut attr_progs = Vec::with_capacity(spec.edge_attrs.len());
        for (name, expr) in &spec.edge_attrs {
            attr_progs.push((
                name.clone(),
                CompiledExpr::compile(expr, Some(&prepared), None)?,
            ));
        }

        let tile = spec.tile_nodes.max(1);
        let num_tiles = n.div_ceil(tile);
        let mut csr_tiles = Vec::with_capacity(num_tiles);
        for ta in 0..num_tiles {
            let a_start = ta * tile;
            let a_cnt = (a_start + tile).min(n) - a_start;
            let mut ws = TopKHeapWorkspace::new(a_start as u32, a_cnt, spec.top_k)?;
            for tb in 0..num_tiles {
                let b_start = tb * tile;
                let b_cnt = (b_start + tile).min(n) - b_start;
                kernel.custom_edge_kernel_tile(
                    &prepared, spec, a_start, a_cnt, b_start, b_cnt, &mut ws,
                )?;
            }
            csr_tiles.push(ws.into_csr_tile()?);
        }
        let mut csr = CsrGraph::concat_tiles(&csr_tiles)?;
        if spec.direction == EdgeDirectionMode::Undirected {
            csr = csr.to_undirected()?;
        } else {
            csr.directed = true;
        }
        csr.node_names.clone_from(&prepared.node_names);
        if !attr_progs.is_empty() {
            tg_kernels_cpu::attach_computed_edge_attrs(
                &mut csr,
                Some(&prepared),
                None,
                &attr_progs,
            )?;
        }
        return Ok(Graph::from_csr(csr));
    }

    let csr = tg_kernels_cpu::build_from_kernel_cpu(&prepared, spec)?;
    Ok(Graph::from_csr(csr))
}
