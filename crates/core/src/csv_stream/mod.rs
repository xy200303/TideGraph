//! Named-column CSV/TSV options and streaming CSV ingestion entry points:
//! - [`CsvEdgeOpts`]: explicit `src_col` / `dst_col` / `weight_col` + optional companion `nodes_path` (`node_col`),
//!   powering both eager [`import_graph_csv_with`] and external bucket-sorted [`read_csv_lazy`].

#[cfg(test)]
mod bucket_tests;
mod columns;
mod full;
mod lazy;
mod probe;
mod rows;

use std::path::PathBuf;

pub(crate) use columns::{find_header_index, parse_header_names, trim_ascii_and_bom};
use columns::{graph_identity, graph_options, resolve_edge_columns, trim_ascii_bytes};
pub use full::{import_graph_csv_with, read_csv_full};
pub use lazy::read_csv_lazy;
pub(crate) use lazy::{BoundedBucketWriter, bucket_path, finalize_buckets_to_graphar_catalog};
pub use probe::{ProbeLimits, SourceStats, StopReason, probe_csv};

const DEFAULT_CSV_CHUNK_NODES: usize = 250_000;
pub(crate) const BUCKET_FLUSH_THRESHOLD_BYTES: usize = 64 * 1024;
pub(crate) const STAGING_CAPACITY_BYTES: usize = 16 * 1024 * 1024;

/// Configuration for CSV/TSV graph edge-list ingestion (`import_csv_with`).
///
/// Supports both single-file edge tables (`src_col`, `dst_col`, optional `weight_col`) and two-file
/// separate vertex/edge tables (`nodes_path` with `node_col` + edge CSV with `src_col`, `dst_col`).
#[derive(Debug, Clone)]
pub struct CsvEdgeOpts {
    /// Whether the edge CSV starts with a header row (`default = true`).
    pub has_header: bool,
    /// Column delimiter byte (`default = b','`).
    pub delimiter: u8,
    /// Whether edges are directed (`default = false`).
    pub directed: bool,
    /// Explicit source vertex column name in the edge CSV (`None` uses column `0`).
    pub src_col: Option<String>,
    /// Explicit destination vertex column name in the edge CSV (`None` uses column `1`).
    pub dst_col: Option<String>,
    /// Explicit edge weight column name (`None` uses column `2` when `src_col/dst_col` are unset, or `1.0` when named).
    pub weight_col: Option<String>,
    /// Optional explicit edge timestamp column name (`Int64` epoch milliseconds).
    pub timestamp_col: Option<String>,
    /// Optional companion vertex CSV table pre-registering canonical `0..N-1` vertex IDs (including isolated nodes).
    pub nodes_path: Option<PathBuf>,
    /// Explicit vertex ID column name inside `nodes_path` (`None` uses column `0`).
    pub node_col: Option<String>,
    /// Whether `nodes_path` starts with a header row (`default = true`).
    pub nodes_has_header: bool,
    /// Number of source vertices per out-of-core GraphAr chunk for lazy loading (`default = 250_000`).
    pub chunk_nodes: usize,
    /// Optional persistent cache directory for lazy loading out-of-core index reuse.
    pub cache_dir: Option<PathBuf>,
    /// Job-local signal. Does not affect the identity of reusable input data.
    pub cancellation: crate::CancellationToken,
}

impl Default for CsvEdgeOpts {
    fn default() -> Self {
        Self {
            has_header: true,
            delimiter: b',',
            directed: false,
            src_col: None,
            dst_col: None,
            weight_col: None,
            timestamp_col: None,
            nodes_path: None,
            node_col: None,
            nodes_has_header: true,
            chunk_nodes: DEFAULT_CSV_CHUNK_NODES,
            cache_dir: None,
            cancellation: Default::default(),
        }
    }
}

impl CsvEdgeOpts {
    /// Create default CSV edge ingestion options (`has_header = true`, `delimiter = ','`, `directed = false`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Interrupt reads and stop publication before the atomic rename.
    pub fn with_cancellation(mut self, cancellation: crate::CancellationToken) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Set whether the edge CSV contains a header row.
    pub fn with_header(mut self, has_header: bool) -> Self {
        self.has_header = has_header;
        self
    }

    /// Set field delimiter byte (e.g. `b','` or `b'\t'`).
    pub fn with_delimiter(mut self, delimiter: u8) -> Self {
        self.delimiter = if delimiter == 0 { b',' } else { delimiter };
        self
    }

    /// Set edge directionality (`true` = directed, `false` = undirected).
    pub fn with_directed(mut self, directed: bool) -> Self {
        self.directed = directed;
        self
    }

    /// Explicitly select source, destination, and optional weight columns by header name.
    pub fn with_columns(
        mut self,
        src_col: impl Into<String>,
        dst_col: impl Into<String>,
        weight_col: Option<&str>,
    ) -> Self {
        self.src_col = Some(src_col.into());
        self.dst_col = Some(dst_col.into());
        self.weight_col = weight_col.map(ToOwned::to_owned);
        self
    }

    /// Explicitly set the source endpoint column name.
    pub fn with_src_col(mut self, col: impl Into<String>) -> Self {
        self.src_col = Some(col.into());
        self
    }

    /// Explicitly set the destination endpoint column name.
    pub fn with_dst_col(mut self, col: impl Into<String>) -> Self {
        self.dst_col = Some(col.into());
        self
    }

    /// Explicitly set the numeric edge-weight column name.
    pub fn with_weight_col(mut self, col: impl Into<String>) -> Self {
        self.weight_col = Some(col.into());
        self
    }

    /// Explicitly set the integer millisecond timestamp column name.
    pub fn with_timestamp_col(mut self, col: impl Into<String>) -> Self {
        self.timestamp_col = Some(col.into());
        self
    }

    /// Attach a companion vertex CSV file (`nodes.csv`) and optional vertex ID column name (`node_col`).
    pub fn with_nodes_csv(
        mut self,
        nodes_path: impl Into<PathBuf>,
        node_col: Option<&str>,
    ) -> Self {
        self.nodes_path = Some(nodes_path.into());
        self.node_col = node_col.map(ToOwned::to_owned);
        self
    }

    /// Set source vertices per disk chunk for lazy loading.
    pub fn with_chunk_nodes(mut self, chunk_nodes: usize) -> Self {
        self.chunk_nodes = chunk_nodes.max(1);
        self
    }

    /// Set explicit cache directory for lazy loading out-of-core GraphAr chunks.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}
