//! `tg-core`: 64-byte aligned CSR & bipartite structures, zero-copy `petgraph::visit` adapters,
//! `< 1 MB` `DiskGraphCatalog` & `DiskFeatureCatalog` out-of-core chunk indexing, parallel IDF encoder,
//! and fast SIMD CSV / Parquet / Apache GraphAr / Arrow IPC `mmap` I/O.

pub mod catalog;
pub mod csv_stream;
pub mod dynamic;
pub mod encoder;
pub mod error;
pub mod graph;
pub mod meta_store;
pub mod petgraph_adapter;
pub mod pg_stream;
pub mod roaring_mask;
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
pub use meta_store::{LocalMetaStore, SnapshotWatermark, has_redb_store};
pub use petgraph_adapter::{BitVisitMap, CsrEdgeRef};
pub use pg_stream::{
    DEFAULT_PG_CHUNK_NODES, PG_COPY_BINARY_SIGNATURE, PgColKind, PgEdgeOpts,
    encode_pg_copy_catalog_edges_binary, encode_pg_copy_edges_binary,
    encode_pg_copy_node_labels_binary, encode_pg_copy_node_scores_binary, export_catalog_pg,
    export_graph_pg, export_node_labels_pg as core_export_node_labels_pg,
    export_node_scores_pg as core_export_node_scores_pg, has_postgres_connector, import_graph_pg,
    import_graph_pg_with, load_vectors_pg as core_load_vectors_pg, parse_pg_copy_edges_binary,
    parse_pg_copy_nodes_binary, parse_pg_copy_target, parse_pg_copy_vectors_binary,
    sanitize_pg_select_query, scan_graph_pg, scan_graph_pg_with,
};
pub use roaring_mask::{
    UNREACHABLE_MASKED_HOP, bfs_catalog_roaring, bfs_csr_roaring, bfs_delta_roaring,
    decode_roaring_bitmap, decode_roaring_nodes, encode_roaring_bitmap, filter_catalog_roaring,
    filter_csr_roaring, filter_delta_roaring, ppr_catalog_roaring, ppr_csr_roaring,
    ppr_delta_roaring, subgraph_catalog_roaring, subgraph_csr_roaring, subgraph_delta_roaring,
};
pub use storage::{
    export_graph_csv, export_graph_graphar, export_graph_ipc, import_graph_csr, import_graph_csv,
    import_graph_edges, import_graph_graphar, import_graph_ipc_mmap, load_features_csv,
    load_features_parquet, load_tile_arrow_ipc_mmap, load_vectors, save_tile_arrow_ipc,
};
