//! Out-of-core disk graph catalog types, shared mount state, and submodule exports.

use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) use crate::graphar::properties;
use crate::ipc::IpcGraph;

mod access;
pub(crate) mod adjacency;
mod delta;
mod export;
mod import;
mod induced;
mod materialize;
mod meta;
mod scan;
mod snapshot;
mod window;

pub use export::export_graph_csv;
pub use import::{CatalogSource, DEFAULT_IPC_CHUNK_NODES};
pub use materialize::{MaterializationPlan, MaterializedCsr};
use meta::validate_indptr;
pub use scan::{
    EdgePage, EdgeScan, EdgeSweep, RowSelection, SelectedRows, WeightTail, WeightedScan,
};
pub(crate) use window::ChunkCache;
pub use window::{ChunkIo, ChunkWindow, DEFAULT_CHUNK_CACHE_BYTES};

/// Single source-partitioned CSR chunk read on demand from disk (`[start_node .. start_node + num_nodes)`).
#[derive(Debug, Clone)]
pub struct CsrChunk {
    /// Zero-based chunk index.
    pub chunk_idx: usize,
    /// Global node ID of local row 0 in this chunk.
    pub start_node: usize,
    /// Number of source vertices in this chunk.
    pub num_nodes: usize,
    /// Local 0-based CSR row offsets (`i64`, length `num_nodes + 1`).
    pub indptr: Vec<i64>,
    /// Global destination vertex IDs (`u32`, length `num_edges_in_chunk`).
    pub indices: Vec<u32>,
    /// Edge weights (`f32`, length `num_edges_in_chunk`).
    pub weights: Vec<f32>,
    /// Optional compact 16-bit edge type codes (`length == indices.len()`).
    pub edge_types: Option<Vec<u16>>,
    /// Optional upstream provenance edge sequence IDs (`length == indices.len()`).
    pub edge_seq_ids: Option<Vec<i64>>,
    /// Epoch milliseconds aligned with indices, including parallel edges.
    pub timestamps_ms: Option<Vec<i64>>,
}

impl CsrChunk {
    /// Borrow outgoing `(neighbors, weights)` for global vertex `global_u` residing inside this chunk.
    #[inline]
    pub fn neighbors_of_global(&self, global_u: usize) -> (&[u32], &[f32]) {
        let local_u = global_u - self.start_node;
        let s = self.indptr[local_u] as usize;
        let e = self.indptr[local_u + 1] as usize;
        (&self.indices[s..e], &self.weights[s..e])
    }

    /// Return local edge span `(start, end)` within this chunk for global vertex `global_u`.
    #[inline]
    pub fn row_span_of_global(&self, global_u: usize) -> (usize, usize) {
        let local_u = global_u - self.start_node;
        (
            self.indptr[local_u] as usize,
            self.indptr[local_u + 1] as usize,
        )
    }

    /// Return compact 16-bit edge type at chunk-local `pos` (`0` when untyped).
    #[inline]
    pub fn edge_type_at(&self, pos: usize) -> u16 {
        self.edge_types
            .as_ref()
            .and_then(|v| v.get(pos).copied())
            .unwrap_or(0)
    }

    /// Return provenance `edge_seq_id` at chunk-local `pos` (`0` when absent).
    #[inline]
    pub fn edge_seq_id_at(&self, pos: usize) -> i64 {
        self.edge_seq_ids
            .as_ref()
            .and_then(|v| v.get(pos).copied())
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub(in crate::catalog) enum CatalogBacking {
    GraphArDir {
        root_dir: PathBuf,
    },
    ArrowIpcPrefix {
        prefix: PathBuf,
        graph: Arc<IpcGraph>,
    },
}

#[derive(Debug)]
pub(in crate::catalog) struct PropertyTable {
    pub(in crate::catalog) batch: crate::RecordBatch,
    pub(in crate::catalog) _quota: crate::Resident,
}

#[derive(Debug)]
pub(in crate::catalog) struct Mount {
    pub(in crate::catalog) _index: crate::Resident,
    pub(in crate::catalog) budget: Arc<crate::ResourceBudget>,
    pub(in crate::catalog) properties: [std::sync::OnceLock<PropertyTable>; 2],
}

/// Shared read-only graph catalog. IPC keeps its validated row index mapped.
#[derive(Debug, Clone)]
pub struct DiskGraphCatalog {
    pub(in crate::catalog) backing: CatalogBacking,
    pub(in crate::catalog) mount: Option<Arc<Mount>>,
    pub(in crate::catalog) meta: CatalogMeta,
    pub(in crate::catalog) changes: Option<Arc<delta::Changes>>,
}

impl std::ops::Deref for DiskGraphCatalog {
    type Target = CatalogMeta;
    fn deref(&self) -> &Self::Target {
        &self.meta
    }
}

/// Read-only layout facts shared by local files and object-store partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogMeta {
    /// Total number of vertices $N$.
    pub num_nodes: usize,
    /// Total number of stored directed edges $|E|$.
    pub num_edges: usize,
    pub(super) counts: crate::EdgeCounts,
    /// Fixed number of source vertices per chunk (`chunk_id = node_id / chunk_nodes`).
    pub chunk_nodes: usize,
    /// Total number of disk chunks.
    pub num_chunks: usize,
    /// Whether edges are directed.
    pub directed: bool,
    /// Maximum out-degree across all vertices.
    pub max_degree: u32,
    /// Whether every adjacency row has an epoch timestamp.
    pub has_timestamps: bool,
    pub(super) has_edge_types: bool,
    pub(super) has_edge_seq_ids: bool,
    pub(super) has_node_types: bool,
    pub(super) has_node_names: bool,
    pub(crate) node_properties_bytes: usize,
    pub(crate) edge_properties_bytes: usize,
}

impl CatalogMeta {
    /// Counts are published by the writer. Property access never scans edge data.
    pub fn edge_counts(&self) -> crate::EdgeCounts {
        self.counts
    }
}

impl DiskGraphCatalog {
    /// Return the underlying GraphAr directory or Arrow IPC prefix path on disk.
    #[inline]
    pub fn backing_path(&self) -> &Path {
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => root_dir.as_path(),
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => prefix.as_path(),
        }
    }

    /// True if this catalog points to an Apache GraphAr chunked Parquet directory.
    #[inline]
    pub fn is_graphar(&self) -> bool {
        matches!(self.backing, CatalogBacking::GraphArDir { .. })
    }

    /// Jobs over this catalog share the same pool that admitted its index.
    pub fn resource_budget(&self) -> &Arc<crate::ResourceBudget> {
        match &self.mount {
            Some(mount) => &mount.budget,
            None => crate::process_budget(),
        }
    }

    pub fn has_node_names(&self) -> bool {
        self.has_node_names
    }
}
