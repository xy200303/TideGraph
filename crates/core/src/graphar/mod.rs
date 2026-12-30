//! GraphAr snapshot writer contracts, partition capabilities, and submodule exports.

mod metadata;
mod pairs;
mod partition;
pub(crate) mod properties;
pub(crate) mod snapshot;
mod writer;

pub(super) use std::fs::{self, File};
pub(super) use std::path::{Path, PathBuf};
pub(super) use std::sync::Arc;

pub(super) use arrow_array::{
    Array, Float32Array, Int64Array, RecordBatch, UInt8Array, UInt16Array, UInt32Array,
};
pub(super) use arrow_schema::{DataType, Field, Schema};
pub(super) use parquet::arrow::ArrowWriter;
pub(super) use parquet::basic::Compression;
pub(super) use parquet::file::properties::WriterProperties;

use crate::artifact::OutputStage;
pub(super) use crate::{CsrGraph, DiskGraphCatalog, Error, Result};

#[cfg(feature = "object-store")]
pub(crate) use metadata::read_labels;
pub(crate) use metadata::{
    GraphArMetadata, read_optional_labels, read_types, visit_labels, write_label,
};
pub use pairs::PairBuckets;
use partition::{ChunkFile, Totals};
pub use partition::{GraphArPartition, PartitionReceipt, SealedPartition, SharedOutput};
pub use writer::export_graph_graphar;

/// Incremental GraphAr directory writer allowing out-of-core `build_jaccard` / `build_minhash`
/// to stream finished anchor CSR tiles straight to disk one by one without holding all output tiles in RAM.
pub struct StreamingGraphArWriter {
    pub(in crate::graphar) output: OutputStage,
    pub(in crate::graphar) encoder: ChunkEncoder,
    pub(in crate::graphar) totals: Totals,
    pub(in crate::graphar) num_chunks_written: usize,
    pub(in crate::graphar) shared: Option<SharedOutput>,
}

/// The same encoder runs inside the coordinator or a separately authorized worker.
/// It cannot publish, clean up, or replace the directory.
pub(in crate::graphar) struct ChunkEncoder {
    pub(in crate::graphar) offset_dir: PathBuf,
    pub(in crate::graphar) adj_dir: PathBuf,
    pub(in crate::graphar) chunk_nodes: usize,
    pub(in crate::graphar) total_nodes: usize,
    pub(in crate::graphar) generation: Arc<()>,
    pub(in crate::graphar) props: WriterProperties,
    pub(in crate::graphar) offset_schema: Arc<Schema>,
    pub(in crate::graphar) adj_schema: Arc<Schema>,
}
