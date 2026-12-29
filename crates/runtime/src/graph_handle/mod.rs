//! Zero-`ctx`, zero-`to_gpu` unified dual-state [`Graph`] (`InMemory` + `DiskScanned`),
//! [`FeatureSet`], [`VectorSet`], [`BuildOpts`], and top-level `import_*` / `load_*` entry points.
//!
//! Contains **zero** `#[cfg(feature = "gpu")]` conditionals: all compute and distributed dispatch
//! flows through [`tg_backend::BackendRegistry`] and type-erased [`tg_model::BackendCache`].

mod analytics;
mod edits;
pub use edits::DiskCompaction;
mod rules;
pub use rules::{build_from_kernel, build_from_kernel_on, build_rule_rows};
mod build;
mod statistics;
mod subgraph;
pub use build::{
    BuildOpts, RuleColumn, RulePageStats, ScoredRows, TopKExecution, TopKPartition, TopKPlan,
    TopKSource,
};

use std::path::Path;
use std::sync::{Arc, OnceLock};
pub use tg_backend::DistributedFeatureBuilder;

use tg_backend::{
    AnalyticsOp, CommunityResult, Engine, ImplicitPprResult, PageRankResult, SimilarityMode,
    global_registry, resolve_engine,
};
use tg_core::{
    ArrowCsrView, BipartiteFeatureSet, CausalNode, ContextEdge, ContextNode, CsrGraph,
    DeltaOverlay, DenseVectorSet, DiskFeatureCatalog, DiskGraphCatalog, EntityTileShard, Error,
    FeatureFormat, FeatureLoadOpts, LoadedFeatures, RecordBatch, Result, VectorTileShard,
    bfs_catalog_roaring, bfs_csr_roaring, bfs_delta_roaring, core_export_node_labels_pg,
    core_export_node_scores_pg, core_load_vectors_pg, decode_roaring_bitmap, decode_roaring_nodes,
    encode_features_csr as core_encode_csr, encode_features_slice as core_encode_slice,
    encode_roaring_bitmap, export_catalog_pg, export_graph_csv, export_graph_graphar,
    export_graph_ipc, export_graph_pg, filter_catalog_roaring, filter_csr_roaring,
    filter_delta_roaring, has_object_store_connector, has_postgres_connector, has_redb_store,
    import_graphar_uri as core_import_graphar_uri, load_vectors as core_load_vectors,
    ppr_catalog_roaring, ppr_csr_roaring, ppr_delta_roaring, subgraph_catalog_roaring,
    subgraph_csr_roaring, subgraph_delta_roaring,
};
use tg_model::{BackendCache, FeatureView, Fragment, GraphView};

use crate::builtin::ensure_builtin_backends;
use crate::viz::{
    Layout2D, VizOpts, compute_layout_forceatlas2, export_interactive_html, render_interactive_html,
};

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
        crate::global_registry();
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
        crate::global_registry();
        Self {
            backing: GraphBacking::InMemory {
                state: Box::new(InMemoryGraphState::new(fragment)),
            },
            cache: BackendCache::new(),
        }
    }

    /// Wrap an already-shared `Arc<DiskGraphCatalog>` into a unified `< 1 MB` [`Graph`] handle.
    pub fn from_catalog_arc(catalog: Arc<DiskGraphCatalog>) -> Self {
        crate::global_registry();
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
    pub fn view(&self) -> Result<GraphView<'_>> {
        Ok(match &self.backing {
            GraphBacking::InMemory { state } => {
                GraphView::from_fragment(state.active_fragment()?, &self.cache)
            }
            GraphBacking::DiskScanned { catalog } => GraphView::from_catalog(catalog, &self.cache),
        })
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

    /// True when the snapshot holds at least one device allocation.
    #[inline]
    pub fn has_gpu_cache(&self) -> bool {
        self.cache.has_device_entries()
    }

    /// Evict all cached backend handles (VRAM buffers, remote projected graphs, etc.).
    #[inline]
    pub fn clear_gpu_cache(&self) {
        self.cache.clear();
    }

    // ========================================================================
    // ZERO-COPY VIEWS & EXPORT
    // ========================================================================

    /// Borrow underlying [`CsrGraph`] in $O(1)$ if `InMemory` (lazily compacting pending delta edges if any).
    pub fn as_csr(&self) -> Result<&CsrGraph> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(state.active_fragment()?.csr.as_ref()),
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "zero-copy CSR slice view requires an InMemory graph (use mode=full or subgraph first)".into(),
            )),
        }
    }

    /// Borrow shared `Arc<CsrGraph>` for zero-copy DLPack / Arrow FFI buffer ownership pinning.
    pub fn shared_csr(&self) -> Result<Arc<CsrGraph>> {
        match &self.backing {
            GraphBacking::InMemory { state } => Ok(Arc::clone(&state.active_fragment()?.csr)),
            GraphBacking::DiskScanned { .. } => Err(Error::InvalidArgument(
                "zero-copy shared CSR requires an InMemory graph (use mode=full or subgraph first)"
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
            GraphBacking::DiskScanned { catalog } => catalog.export_graphar(root_dir, chunk_nodes),
        }
    }

    /// Write Arrow IPC tables. A disk catalog requires a new prefix and streams its blocks.
    pub fn export_ipc(&self, ipc_prefix: &Path) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                export_graph_ipc(&state.active_fragment()?.csr, ipc_prefix)
            }
            GraphBacking::DiskScanned { catalog } => catalog.export_ipc(ipc_prefix),
        }
    }

    /// Export top `max_edges` highest-weight edges to a human-readable CSV file.
    pub fn export_csv(&self, csv_path: &Path, max_edges: usize) -> Result<()> {
        match &self.backing {
            GraphBacking::InMemory { state } => {
                let csr = &state.active_fragment()?.csr;
                export_graph_csv(csr, csr.node_names.as_deref(), csv_path, max_edges)
            }
            GraphBacking::DiskScanned { catalog } => catalog.export_csv(csv_path, max_edges),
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
            GraphBacking::DiskScanned { catalog } => catalog.node_type_on_demand(node_id),
        }
    }

    /// Explicitly compact buffered delta insertions and tombstones into the base 64B-aligned CSR.
    pub fn compact(&mut self) -> Result<()> {
        match &mut self.backing {
            GraphBacking::InMemory { state } => {
                // Physical compaction leaves the logical snapshot unchanged.
                state.compact_now()
            }
            GraphBacking::DiskScanned { catalog } if catalog.has_pending_changes() => Err(Error::InvalidArgument(
                "disk compaction needs a fresh IPC destination, use compact_to_ipc or prepare_disk_compaction".into(),
            )),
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
            GraphBacking::DiskScanned { catalog } => catalog.export_ipc(path),
        }
    }

    /// Only a mutable resident overlay requires constructing a complete CSR
    /// before a consumer can pin its contents. Disk batches are already sealed.
    pub(crate) fn needs_csr_compaction(&self) -> bool {
        matches!(&self.backing,GraphBacking::InMemory {state} if state.compacted_snapshot.get().is_none() && !state.delta.is_empty())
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
            GraphBacking::DiskScanned { catalog } => catalog.pending_delta_edges(),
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
            GraphBacking::InMemory { state } => {
                state.delta.has_timestamps(&state.base_fragment.csr)
            }
            GraphBacking::DiskScanned { catalog } => catalog.has_timestamps,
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
            GraphBacking::DiskScanned { catalog } => {
                Ok(catalog.edge_on_demand(src, dst)?.and_then(|(_, ts)| ts))
            }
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
        match &self.backing {
            GraphBacking::InMemory { .. } => Ok(self.as_csr()?.node_properties.as_ref()),
            GraphBacking::DiskScanned { catalog } => catalog.node_properties(),
        }
    }

    /// Borrow attached multi-column Apache Arrow edge property table if present.
    pub fn edge_properties(&self) -> Result<Option<&RecordBatch>> {
        match &self.backing {
            GraphBacking::InMemory { .. } => Ok(self.as_csr()?.edge_properties.as_ref()),
            GraphBacking::DiskScanned { catalog } => catalog.edge_properties(),
        }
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
        self.edge_counts().entries
    }

    /// Includes each parallel edge and each loop exactly once.
    pub fn logical_num_edges(&self) -> usize {
        self.edge_counts().logical
    }

    /// Number of self-loops with multiplicity.
    pub fn num_self_loops(&self) -> usize {
        self.edge_counts().self_loops
    }

    /// Read counts without acquiring any adjacency block or compacting a delta.
    pub fn edge_counts(&self) -> tg_core::EdgeCounts {
        match &self.backing {
            GraphBacking::InMemory { state } => state.compacted_snapshot.get().map_or_else(
                || state.delta.effective_edge_counts(&state.base_fragment.csr),
                |snap| snap.csr.edge_counts(),
            ),
            GraphBacking::DiskScanned { catalog } => catalog.edge_counts(),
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
    pub fn max_degree(&self) -> Result<u32> {
        Ok(match &self.backing {
            GraphBacking::InMemory { state } => state.active_fragment()?.csr.max_degree,
            GraphBacking::DiskScanned { catalog } => catalog.max_degree,
        })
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
            GraphBacking::DiskScanned { catalog } => catalog.weighted_degree_on_demand(node_id),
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
                Ok(catalog.edge_on_demand(src, dst)?.map(|(w, _)| w))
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

    /// The graph's worker owns results sent to external consumers. Inspect the
    /// backing directly so this query never materializes a pending delta.
    pub fn resource_budget(&self) -> &std::sync::Arc<tg_core::ResourceBudget> {
        match &self.backing {
            GraphBacking::InMemory { state } => state.base_fragment.csr.resource_budget(),
            GraphBacking::DiskScanned { catalog } => catalog.resource_budget(),
        }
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
        let budget = self.resource_budget();
        let output = budget.reserve_output::<f32>(self.num_nodes())?;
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
            scores: output.into_buffer(scores)?,
            iterations,
            residual_l1: l1_residual,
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
                let mem = catalog.materialize_for("cpu", "filter_edges")?;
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
                let mem = catalog.materialize_for("cpu", "to_undirected")?;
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
                let mem = catalog.materialize_for("cpu", "transpose")?;
                Ok(Self::from_csr(mem.transpose()?))
            }
        }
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
        materialized: Arc<OnceLock<Arc<BipartiteFeatureSet>>>,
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
        crate::global_registry();
        Self {
            backing: FeatureBacking::InMemory(Arc::new(inner)),
        }
    }

    /// Wrap an out-of-core [`DiskFeatureCatalog`].
    pub fn from_disk_catalog(catalog: DiskFeatureCatalog) -> Self {
        crate::global_registry();
        Self {
            backing: FeatureBacking::DiskSharded {
                catalog: Arc::new(catalog),
                materialized: Arc::new(OnceLock::new()),
            },
        }
    }

    /// True if this feature set streams Arrow IPC shards on demand from disk.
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
        Ok(self.materialized()?.as_ref())
    }

    fn materialized(&self) -> Result<&Arc<BipartiteFeatureSet>> {
        match &self.backing {
            FeatureBacking::InMemory(b) => Ok(b),
            FeatureBacking::DiskSharded {
                catalog,
                materialized,
            } => {
                if let Some(b) = materialized.get() {
                    return Ok(b);
                }
                let built = Arc::new(catalog.materialize_in_memory()?);
                Ok(materialized.get_or_init(|| built))
            }
        }
    }

    /// Borrow rarity-ascending IDF weights (`length == num_features`).
    #[inline]
    pub fn idf_weights(&self) -> &[f32] {
        self.view().idf_weights()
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
        self.view().slice_tile(start_nodes, count_nodes)
    }

    /// Return an `Arc<BipartiteFeatureSet>` (materializing disk-sharded features if necessary).
    pub fn to_bipartite_arc(&self) -> Result<Arc<BipartiteFeatureSet>> {
        self.materialized().map(Arc::clone)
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
        ensure_builtin_backends()?;
        let fview = self.view();
        let plugin = global_registry().resolve_analytics(
            &engine,
            AnalyticsOp::ImplicitPpr,
            fview.backing_kind(),
            self.num_nodes(),
            None,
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
}

/// L2-normalized dense embedding dataset handle for `build_cosine_knn`.
#[derive(Debug, Clone)]
pub struct VectorSet {
    inner: Arc<DenseVectorSet>,
}

impl VectorSet {
    /// Wrap a [`DenseVectorSet`].
    pub fn from_raw(inner: DenseVectorSet) -> Self {
        crate::global_registry();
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
}

// ============================================================================
// TOP-LEVEL MODULE VERB ENTRY POINTS (`import_*`, `scan_*`, `export_*`, `load_*`, `encode_*`)
// ============================================================================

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

impl crate::ExecutionPlanner {
    /// Use the worker quota shared by imports, operators and feature storage.
    pub fn load_features(
        &self,
        path: &Path,
        format: FeatureFormat,
        opts: &FeatureLoadOpts,
    ) -> Result<FeatureSet> {
        match tg_core::read_features(path, format, opts, self.worker_budget())? {
            LoadedFeatures::Full(features) => Ok(FeatureSet::from_raw(features)),
            LoadedFeatures::Lazy(catalog) => Ok(FeatureSet::from_disk_catalog(catalog)),
        }
    }
}

/// Read delimited feature lists using auto, full or lazy placement.
pub fn load_features_csv(path: &Path, opts: &FeatureLoadOpts) -> Result<FeatureSet> {
    crate::ExecutionPlanner::default().load_features(path, FeatureFormat::Csv, opts)
}

/// Read projected Utf8 and List<Utf8> columns using the same placement policy.
pub fn load_features_parquet(path: &Path, opts: &FeatureLoadOpts) -> Result<FeatureSet> {
    crate::ExecutionPlanner::default().load_features(path, FeatureFormat::Parquet, opts)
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
#[derive(Debug)]
pub struct ContextGraphResult {
    pub nodes: tg_core::ResultBuffer<ContextNode>,
    pub edges: tg_core::ResultBuffer<ContextEdge>,
    pub subgraph: Graph,
}

/// Result of [`Graph::causal_subgraph`] pairing temporal [`CausalNode`]s and [`ContextEdge`]s
/// with an executable induced [`Graph`].
#[derive(Debug)]
pub struct CausalGraphResult {
    pub nodes: tg_core::ResultBuffer<CausalNode>,
    pub edges: tg_core::ResultBuffer<ContextEdge>,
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
    ensure_builtin_backends()?;
    Ok(Graph::from_csr(CsrGraph::from_typed_edges(
        num_nodes_hint,
        edges,
        node_types,
        directed,
    )?))
}

/// Import an Apache `GraphAr` graph directly from an object store URI (`s3://`, `oss://`, `cos://`, `http(s)://`, `file://`, `memory://`).
pub fn import_graphar_uri(uri: &str) -> Result<Graph> {
    ensure_builtin_backends()?;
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
