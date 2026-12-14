//! `tg-core`: 64-byte aligned CSR & bipartite structures, zero-copy `petgraph::visit` adapters,
//! `< 1 MB` `DiskGraphCatalog` & `DiskFeatureCatalog` out-of-core chunk indexing, parallel IDF encoder,
//! and fast SIMD CSV / Parquet / Apache GraphAr / Arrow IPC `mmap` I/O.

pub mod catalog;
pub mod csv_stream;
pub mod dynamic;
pub mod encoder;
pub mod error;
pub mod graph;
pub mod petgraph_adapter;
pub mod storage;

pub use arrow_array::RecordBatch;
pub use catalog::{CsrChunk, DiskGraphCatalog};
pub use csv_stream::{
    CsvEdgeOpts, CsvFeatureOpts, DiskFeatureCatalog, StreamingGraphArWriter, import_graph_csv_with,
    load_features_csv_with, scan_features_csv_sharded, scan_features_csv_with, scan_graph_csv,
    scan_graph_csv_with,
};
pub use dynamic::{
    ArrowEdgeOpts, DeltaOverlay, PropertyPredicate, apply_predicate_to_array,
    concat_record_batches, import_graph_arrow_batches, take_record_batch_rows,
};
pub use encoder::{encode_features_csr, encode_features_slice};
pub use error::{Error, Result};
pub use graph::{
    ArrowCsrView, BipartiteEntitySets, BipartiteFeatureSet, CsrGraph, CsrSimGraph, DenseVectorSet,
    EntityTileShard, IncomingCscIndex, VectorTileShard,
};
pub use petgraph_adapter::{BitVisitMap, CsrEdgeRef};
pub use storage::{
    export_graph_csv, export_graph_graphar, export_graph_ipc, import_graph_csr, import_graph_csv,
    import_graph_edges, import_graph_graphar, import_graph_ipc_mmap, load_features_csv,
    load_features_parquet, load_tile_arrow_ipc_mmap, load_vectors, save_tile_arrow_ipc,
};
