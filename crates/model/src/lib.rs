//! `tg-model`: GraphAr-aligned [`GraphSchema`], partitioned [`Fragment`], unified [`GraphView`] /
//! [`FeatureView`] descriptors, and type-erased [`BackendCache`] for pluggable compute and
//! distributed backends.

mod cache;
pub use cache::{BackendCache, CacheLayout, CacheScope};

use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tg_core::{BipartiteFeatureSet, CsrGraph, DiskFeatureCatalog, DiskGraphCatalog};

/// Storage residency mode of a graph or feature handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackingKind {
    /// Full 64-byte aligned CSR resident in host RAM (`import_*`).
    InMemory,
    /// `< 1 MB` chunked disk catalog streamed on demand (`scan_*`).
    DiskScanned,
}

/// Logical data type of a vertex or edge property column in [`GraphSchema`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PropertyType {
    /// 32-bit IEEE-754 float (`float` in GraphAr).
    Float32,
    /// 64-bit IEEE-754 float (`double` in GraphAr).
    Float64,
    /// Signed 64-bit integer (`int64` in GraphAr).
    Int64,
    /// Unsigned 32-bit integer (`int32`/`uint32` in GraphAr).
    UInt32,
    /// UTF-8 string (`string` in GraphAr).
    Utf8,
}

impl PropertyType {
    /// Return the Apache GraphAr `gar/v1` canonical type name.
    pub fn graphar_type_name(self) -> &'static str {
        match self {
            Self::Float32 => "float",
            Self::Float64 => "double",
            Self::Int64 => "int64",
            Self::UInt32 => "int64",
            Self::Utf8 => "string",
        }
    }
}

/// Property column descriptor aligned with Apache GraphAr property groups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropertyDef {
    /// Column name (e.g. `"weight"`, `"name"`).
    pub name: String,
    /// Logical column value type.
    pub dtype: PropertyType,
    /// True if this column serves as the primary vertex identifier.
    pub is_primary: bool,
}

/// Graph schema aligned with Apache GraphAr (`gar/v1`) and GraphScope property graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphSchema {
    /// Logical graph name (`name` in `<graph>.graph.yml`).
    pub graph_name: String,
    /// Vertex label (`type` in `<vertex>.vertex.yml`, defaults to `"node"`).
    pub vertex_label: String,
    /// Edge label (`edge_type` in `<edge>.edge.yml`, defaults to `"sim"`).
    pub edge_label: String,
    /// Whether edges are directed.
    pub directed: bool,
    /// Optional vertex property definitions.
    pub vertex_properties: Vec<PropertyDef>,
    /// Optional edge property definitions (defaults to `weight: Float32`).
    pub edge_properties: Vec<PropertyDef>,
}

impl Default for GraphSchema {
    fn default() -> Self {
        Self::standard(true)
    }
}

impl GraphSchema {
    /// Standard TideGraph single-label weighted graph schema (`node` -> `sim` -> `node`).
    pub fn standard(directed: bool) -> Self {
        Self {
            graph_name: "tidegraph".to_string(),
            vertex_label: "node".to_string(),
            edge_label: "sim".to_string(),
            directed,
            vertex_properties: vec![PropertyDef {
                name: "id".to_string(),
                dtype: PropertyType::Int64,
                is_primary: true,
            }],
            edge_properties: vec![PropertyDef {
                name: "weight".to_string(),
                dtype: PropertyType::Float32,
                is_primary: false,
            }],
        }
    }

    /// Override vertex and edge labels for GraphScope / GraphAr export alignment.
    pub fn with_labels(
        mut self,
        vertex_label: impl Into<String>,
        edge_label: impl Into<String>,
    ) -> Self {
        self.vertex_label = vertex_label.into();
        self.edge_label = edge_label.into();
        self
    }
}

/// Partitioned graph fragment unifying single-node graphs (`num_fragments == 1`) and distributed
/// worker partitions (`inner` owned vertices + `outer` mirror boundary vertices).
#[derive(Debug, Clone)]
pub struct Fragment {
    /// Zero-based partition ID (`0 .. num_fragments`).
    pub fragment_id: u32,
    /// Total number of partitions across the cluster (`1` for single-node graphs).
    pub num_fragments: u32,
    /// Global vertex count $N$ across the entire graph.
    pub global_num_nodes: usize,
    /// Global directed edge count $|E|$ across the entire graph.
    pub global_num_edges: usize,
    /// Starting global vertex ID of this fragment's contiguous owned `inner` vertex range.
    pub inner_start: u32,
    /// Number of owned `inner` vertices (`local_id` in `0 .. inner_count`).
    pub inner_count: u32,
    /// Global vertex IDs of referenced remote `outer` (ghost/mirror) vertices.
    /// Empty slice on single-node graphs (`0` bytes overhead).
    pub outer_gids: Arc<[u32]>,
    /// Local outgoing CSR over owned vertices (`csr.num_nodes == inner_count` or `global_num_nodes`).
    pub csr: Arc<CsrGraph>,
    /// Logical GraphAr / GraphScope schema metadata.
    pub schema: GraphSchema,
}

impl Fragment {
    /// Wrap a single-node [`CsrGraph`] in $O(1)$ without copying any arrays.
    pub fn from_single_csr(csr: Arc<CsrGraph>) -> Self {
        let n = csr.num_nodes;
        let e = csr.num_edges();
        let directed = csr.directed;
        Self {
            fragment_id: 0,
            num_fragments: 1,
            global_num_nodes: n,
            global_num_edges: e,
            inner_start: 0,
            inner_count: n as u32,
            outer_gids: Arc::from([]),
            csr,
            schema: GraphSchema::standard(directed),
        }
    }

    /// True if this fragment represents an unpartitioned whole graph on one node.
    #[inline]
    pub fn is_single_partition(&self) -> bool {
        self.num_fragments == 1 && self.inner_start == 0 && self.outer_gids.is_empty()
    }

    /// Map a local vertex index (`0 .. inner_count + outer_gids.len()`) to its global vertex ID.
    #[inline]
    pub fn local_to_global(&self, local_id: u32) -> Option<u32> {
        if local_id < self.inner_count {
            Some(self.inner_start + local_id)
        } else {
            let outer_idx = (local_id - self.inner_count) as usize;
            self.outer_gids.get(outer_idx).copied()
        }
    }
}

/// Borrowed backing storage variant inside [`GraphView`].
#[derive(Debug, Clone, Copy)]
pub enum GraphStorageView<'a> {
    /// Eager in-memory CSR fragment.
    InMemory(&'a Fragment),
    /// Lazy `< 1 MB` out-of-core disk catalog.
    DiskScanned(&'a DiskGraphCatalog),
}

/// Read-only view passed from `Graph` into a `tg-backend` analytics plugin.
#[derive(Debug, Clone, Copy)]
pub struct GraphView<'a> {
    /// Underlying in-memory fragment or disk catalog.
    pub storage: GraphStorageView<'a>,
    /// Per-graph type-erased device/session cache.
    pub cache: &'a BackendCache,
}

impl<'a> GraphView<'a> {
    /// Construct an `InMemory` [`GraphView`].
    #[inline]
    pub fn from_fragment(fragment: &'a Fragment, cache: &'a BackendCache) -> Self {
        Self {
            storage: GraphStorageView::InMemory(fragment),
            cache,
        }
    }

    /// Construct a `DiskScanned` [`GraphView`].
    #[inline]
    pub fn from_catalog(catalog: &'a DiskGraphCatalog, cache: &'a BackendCache) -> Self {
        Self {
            storage: GraphStorageView::DiskScanned(catalog),
            cache,
        }
    }

    /// Dispatch once, outside the computation. Each kernel receives just the
    /// representation it knows how to consume. No edge data is converted here.
    pub fn dispatch<T>(
        &self,
        resident: impl FnOnce(&'a Fragment) -> tg_core::Result<T>,
        scanned: impl FnOnce(&'a DiskGraphCatalog) -> tg_core::Result<T>,
    ) -> tg_core::Result<T> {
        match self.storage {
            GraphStorageView::InMemory(frag) => resident(frag),
            GraphStorageView::DiskScanned(catalog) => scanned(catalog),
        }
    }

    /// Execute a CSR-only kernel. Disk inputs go through the common admission
    /// check before the first chunk is read. Resident inputs borrow the CSR.
    pub fn with_csr<T>(
        &self,
        backend: &str,
        algorithm: &str,
        kernel: impl FnOnce(&CsrGraph) -> tg_core::Result<T>,
    ) -> tg_core::Result<T> {
        match self.storage {
            GraphStorageView::InMemory(frag) => kernel(&frag.csr),
            GraphStorageView::DiskScanned(catalog) => {
                let graph = catalog.materialize_for(backend, algorithm)?;
                kernel(&graph)
            }
        }
    }

    /// Execute a CSR-only kernel with a pre-admitted `num_nodes` output column on the graph's budget.
    pub fn with_csr_output<T: Copy + Default, R>(
        &self,
        backend: &str,
        algorithm: &str,
        kernel: impl FnOnce(&CsrGraph, tg_core::ResultBuffer<T>) -> tg_core::Result<R>,
    ) -> tg_core::Result<R> {
        let output = self
            .resource_budget()
            .allocate_output::<T>(self.num_nodes())?;
        self.with_csr(backend, algorithm, |csr| kernel(csr, output))
    }

    /// Create a dynamic task [`tg_core::Workspace`] bound to this view's [`tg_core::ResourceBudget`].
    pub fn workspace(&self) -> tg_core::Workspace {
        tg_core::Workspace::new(self.resource_budget())
    }

    /// Create a cancellable dynamic task [`tg_core::Workspace`] bound to this view's [`tg_core::ResourceBudget`].
    pub fn workspace_with_cancellation(
        &self,
        cancellation: tg_core::CancellationToken,
    ) -> tg_core::Workspace {
        tg_core::Workspace::with_cancellation(self.resource_budget(), cancellation)
    }

    /// Execute a CSR-only kernel with a dynamic task [`tg_core::Workspace`] bound to the graph's budget.
    pub fn with_csr_workspace<T>(
        &self,
        backend: &str,
        algorithm: &str,
        kernel: impl FnOnce(&CsrGraph, &tg_core::Workspace) -> tg_core::Result<T>,
    ) -> tg_core::Result<T> {
        let ws = self.workspace();
        self.with_csr(backend, algorithm, |csr| kernel(csr, &ws))
    }

    /// Storage residency kind (`InMemory` vs `DiskScanned`).
    #[inline]
    pub fn backing_kind(&self) -> BackingKind {
        match self.storage {
            GraphStorageView::InMemory(_) => BackingKind::InMemory,
            GraphStorageView::DiskScanned(_) => BackingKind::DiskScanned,
        }
    }

    /// Retain output arrays on the same worker as their input.
    pub fn resource_budget(&self) -> &std::sync::Arc<tg_core::ResourceBudget> {
        match self.storage {
            GraphStorageView::InMemory(f) => f.csr.resource_budget(),
            GraphStorageView::DiskScanned(c) => c.resource_budget(),
        }
    }

    /// Total vertices $N$.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        match self.storage {
            GraphStorageView::InMemory(f) => f.csr.num_nodes,
            GraphStorageView::DiskScanned(c) => c.num_nodes,
        }
    }

    /// Total directed CSR edges $|E|$.
    #[inline]
    pub fn num_edges(&self) -> usize {
        match self.storage {
            GraphStorageView::InMemory(f) => f.csr.num_edges(),
            GraphStorageView::DiskScanned(c) => c.num_edges,
        }
    }

    /// True if edges are directed.
    #[inline]
    pub fn is_directed(&self) -> bool {
        match self.storage {
            GraphStorageView::InMemory(f) => f.csr.directed,
            GraphStorageView::DiskScanned(c) => c.directed,
        }
    }

    /// Maximum vertex out-degree.
    #[inline]
    pub fn max_degree(&self) -> u32 {
        match self.storage {
            GraphStorageView::InMemory(f) => f.csr.max_degree,
            GraphStorageView::DiskScanned(c) => c.max_degree,
        }
    }

    /// Borrow [`CsrGraph`] if `InMemory`.
    #[inline]
    pub fn as_csr(&self) -> Option<&'a CsrGraph> {
        match self.storage {
            GraphStorageView::InMemory(f) => Some(f.csr.as_ref()),
            GraphStorageView::DiskScanned(_) => None,
        }
    }

    /// Borrow [`DiskGraphCatalog`] if `DiskScanned`.
    #[inline]
    pub fn as_catalog(&self) -> Option<&'a DiskGraphCatalog> {
        match self.storage {
            GraphStorageView::InMemory(_) => None,
            GraphStorageView::DiskScanned(c) => Some(c),
        }
    }

    /// Return the on-disk root directory or IPC prefix path when backed by a `DiskScanned` catalog.
    #[inline]
    pub fn disk_root_dir(&self) -> Option<&'a Path> {
        match self.storage {
            GraphStorageView::InMemory(_) => None,
            GraphStorageView::DiskScanned(c) => {
                (!c.has_pending_changes()).then(|| c.backing_path())
            }
        }
    }
}

/// Read-only view over a sparse node-feature dataset (`InMemory` or `DiskSharded`) for `implicit_ppr`.
#[derive(Debug, Clone, Copy)]
pub enum FeatureView<'a> {
    /// Eager rarity-encoded bipartite CSR in host RAM.
    InMemory(&'a BipartiteFeatureSet),
    /// Out-of-core Arrow IPC disk-sharded feature catalog.
    DiskSharded(&'a DiskFeatureCatalog),
}

impl<'a> FeatureView<'a> {
    pub fn idf_weights(self) -> &'a [f32] {
        match self {
            Self::InMemory(b) => &b.idf_weights,
            Self::DiskSharded(c) => &c.idf_weights,
        }
    }

    pub fn slice_tile(
        self,
        start_nodes: usize,
        count_nodes: usize,
    ) -> tg_core::Result<tg_core::EntityTileShard> {
        match self {
            Self::InMemory(b) => b.slice_tile(start_nodes, count_nodes),
            Self::DiskSharded(c) => c.slice_tile(start_nodes, count_nodes),
        }
    }

    /// Storage residency kind.
    #[inline]
    pub fn backing_kind(&self) -> BackingKind {
        match self {
            Self::InMemory(_) => BackingKind::InMemory,
            Self::DiskSharded(_) => BackingKind::DiskScanned,
        }
    }

    /// Number of left-side nodes.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        match self {
            Self::InMemory(b) => b.num_nodes,
            Self::DiskSharded(c) => c.num_nodes,
        }
    }

    /// Number of unique right-side features.
    #[inline]
    pub fn num_entities(&self) -> usize {
        match self {
            Self::InMemory(b) => b.num_entities,
            Self::DiskSharded(c) => c.num_entities,
        }
    }

    /// Worker [`tg_core::ResourceBudget`] owning this feature dataset.
    #[inline]
    pub fn resource_budget(&self) -> &Arc<tg_core::ResourceBudget> {
        match self {
            Self::InMemory(b) => b.resource_budget(),
            Self::DiskSharded(c) => c.resource_budget(),
        }
    }

    /// Create a dynamic task [`tg_core::Workspace`] bound to this view's [`tg_core::ResourceBudget`].
    pub fn workspace(&self) -> tg_core::Workspace {
        tg_core::Workspace::new(self.resource_budget())
    }

    /// Create a cancellable dynamic task [`tg_core::Workspace`] bound to this view's [`tg_core::ResourceBudget`].
    pub fn workspace_with_cancellation(
        &self,
        cancellation: tg_core::CancellationToken,
    ) -> tg_core::Workspace {
        tg_core::Workspace::with_cancellation(self.resource_budget(), cancellation)
    }
}
