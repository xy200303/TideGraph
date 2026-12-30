//! `tg-core`: 64-byte aligned CSR & bipartite structures, zero-copy `petgraph::visit` adapters,
//! `< 1 MB` `DiskGraphCatalog` & `DiskFeatureCatalog` out-of-core chunk indexing, parallel IDF encoder,
//! and fast SIMD CSV / Parquet / Apache GraphAr / Arrow IPC `mmap` I/O.

pub mod artifact;
mod budget;
pub use budget::{
    BudgetUsage, DEFAULT_MEMORY_WATERMARK_PCT, Reservation, Resident, Resource, ResourceBudget,
    ResultBuffer, process_budget,
};
mod cancellation;
pub mod catalog;
pub mod context_subgraph;
mod counts;
pub mod csv_stream;
pub mod dynamic;
mod edits;
pub use edits::{EdgeTargets, GraphEdit};
pub mod encoder;
mod features;
pub use cancellation::CancellationToken;
pub use features::{
    DiskFeatureCatalog, FeatureFormat, FeatureLoadOpts, LoadMode, LoadedFeatures, read_features,
};
pub mod error;
pub use counts::EdgeCounts;
pub mod graph;
mod headroom;
mod import_costs;
pub use graph::pairing::NeighborPolicy;
pub use headroom::Headroom;
pub use import_costs::{ByteRange, ImportCosts, ImportStage};
mod graphar;
pub use graphar::{
    GraphArPartition, PairBuckets, PartitionReceipt, SealedPartition, SharedOutput,
    StreamingGraphArWriter, export_graph_graphar,
};
mod ipc;
pub use ipc::read_csr_tile_ipc;
pub mod meta_store;
pub mod object_store_io;
pub mod petgraph_adapter;
pub mod pg;
pub mod roaring_mask;
pub mod sampling;
pub mod snapshot;
pub mod storage;
mod work;
pub use work::ExecutionWork;
pub mod workspace;
pub use workspace::{Workspace, WorkspaceBuffer, WorkspaceLease};

pub use arrow_array::RecordBatch;
pub use catalog::{CatalogSource, CsrChunk, DEFAULT_IPC_CHUNK_NODES, DiskGraphCatalog};
pub use context_subgraph::{
    CausalNode, CausalSubgraphOpts, CausalSubgraphResult, CausalTimeOrder, ContextEdge,
    ContextNode, ContextSubgraphOpts, ContextSubgraphResult, causal_subgraph_catalog,
    causal_subgraph_csr, causal_subgraph_delta, causal_subgraph_snapshot, context_subgraph_catalog,
    context_subgraph_csr, context_subgraph_delta, context_subgraph_snapshot,
};
pub use csv_stream::{
    CsvEdgeOpts, ProbeLimits, SourceStats, StopReason, import_graph_csv_with, probe_csv,
    read_csv_full, read_csv_lazy,
};
mod arrow_input;
pub mod edge_stage;
pub use arrow_input::{
    ArrowEdgeOpts, ArrowInput, ArrowRows, concat_record_batches, take_record_batch_rows,
};
pub use dynamic::DeltaOverlay;
pub use encoder::{encode_features_csr, encode_features_slice};
pub use error::{Error, Result};
pub use graph::{
    ArrowCsrView, BipartiteFeatureSet, CsrGraph, DenseVectorSet, EdgeColumns, EntityTileShard,
    IncomingCscIndex, VectorTileShard, type_mask_allows,
};
pub use meta_store::{
    DEFAULT_META_SPACE_ID, LocalMetaStore, SnapshotWatermark, StoredApiToken, StoredSpaceManifest,
    has_redb_store,
};
pub use object_store_io::{
    RemoteGraphArMeta, clear_memory_objects, has_object_store_connector, import_graphar_uri,
    load_graphar_chunk_uri, put_memory_object, read_graphar_meta_uri,
};
pub use petgraph_adapter::{BitVisitMap, CsrEdgeRef, UndirectedCsrView};
pub use pg::{
    DEFAULT_PG_CHUNK_NODES, PG_COPY_BINARY_SIGNATURE, PgColKind, PgDeltaRow, PgEdgeOpts,
    encode_pg_copy_catalog_edges_binary, encode_pg_copy_edges_binary,
    encode_pg_copy_node_labels_binary, encode_pg_copy_node_scores_binary, export_catalog_pg,
    export_graph_pg, export_node_labels_pg as core_export_node_labels_pg,
    export_node_scores_pg as core_export_node_scores_pg, has_postgres_connector,
    load_vectors_pg as core_load_vectors_pg, parse_pg_copy_delta_rows_binary, parse_pg_copy_target,
    parse_pg_copy_vectors_binary, pull_pg_delta_rows, sanitize_pg_select_query,
};
pub use roaring_mask::{
    UNREACHABLE_MASKED_HOP, bfs_catalog_roaring, bfs_csr_roaring, bfs_delta_roaring,
    decode_roaring_bitmap, decode_roaring_nodes, encode_roaring_bitmap, filter_catalog_roaring,
    filter_csr_roaring, filter_delta_roaring, ppr_catalog_roaring, ppr_csr_roaring,
    ppr_delta_roaring, subgraph_catalog_roaring, subgraph_csr_roaring, subgraph_delta_roaring,
};
pub use snapshot::{
    CompactionReport, DeltaEdgeRecord, DeltaKeys, EdgeIdentity, GraphSnapshot, ManagedSpaceInfo,
    MicroDeltaSegment, RemovalBatch, SnapshotRowScratch, SnapshotSpace, SpaceManager,
};
pub use storage::{
    export_graph_csv, export_graph_ipc, import_graph_csr, import_graph_csv, import_graph_edges,
    load_tile_arrow_ipc_mmap, load_vectors, save_tile_arrow_ipc,
};
