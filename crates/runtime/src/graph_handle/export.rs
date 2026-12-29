//! Graph topology persistence (`export_*`), ForceAtlas2 layout, interactive HTML, and connector probes.

use super::state::{Graph, GraphBacking};
use crate::builtin::ensure_builtin_backends;
use crate::viz::{
    Layout2D, VizOpts, compute_layout_forceatlas2, export_interactive_html, render_interactive_html,
};
use std::path::Path;
use tg_core::{
    CsrGraph, Result, core_export_node_labels_pg, core_export_node_scores_pg, export_catalog_pg,
    export_graph_csv, export_graph_graphar, export_graph_ipc, export_graph_pg,
    has_object_store_connector, has_postgres_connector, has_redb_store,
    import_graphar_uri as core_import_graphar_uri,
};

impl Graph {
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

/// Pure zero-compute export of an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML viewer to `html_path`.
pub fn export_html(graph: &Graph, html_path: &Path) -> Result<()> {
    graph.export_html(html_path)
}

/// Pure zero-compute export of an interactive Cosmos.gl (`@cosmos.gl/graph`) HTML viewer with [`VizOpts`].
pub fn export_html_with(graph: &Graph, html_path: &Path, opts: &VizOpts) -> Result<()> {
    graph.export_html_with(html_path, opts)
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
