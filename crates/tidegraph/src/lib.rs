//! # TideGraph (`tidegraph`)
//!
//! Unified Rust facade for the TideGraph all-scale graph computing and information mining engine.
//!
//! - **Zero mandatory `Context` & zero manual `.to_gpu()`**: `import_*` (eager in-memory with lazy internal VRAM caching)
//!   and `scan_*` (`< 1 MB` out-of-core disk-chunked streaming) return the unified [`Graph`] handle.
//! - **Strict explicit-GPU contract**: `Engine::Auto` routes intelligently across hardware; explicit `Engine::Gpu`
//!   (`"gpu"`, `"cuda"`, `"wgpu"`) strictly locks physical GPU execution and fails fast without silent CPU fallback.

pub use tg_analytics::{
    AnalyticsBackend, CommunityResult, HitsResult, ImplicitPprResult, PageRankResult,
    PluginAvailability, QualityObjective, TriangleResult, UNREACHABLE_HOP, probe_external_plugins,
};
pub use tg_core::{
    ArrowCsrView, BipartiteFeatureSet, CsrChunk, CsrGraph, CsvEdgeOpts, CsvFeatureOpts,
    DenseVectorSet, DiskFeatureCatalog, DiskGraphCatalog, EntityTileShard, Error, Result,
    StreamingGraphArWriter, VectorTileShard,
};
pub use tg_kernels::{
    ComputeDevice, SimilarityMode, has_cuda_backend, has_gpu_backend, has_wgpu_backend,
};
pub use tg_runtime::{
    BuildOpts, CheckpointManifest, Engine, FeatureSet, Graph, RingCluster, RingFlightService,
    TokenBucketLimiter, VectorSet, connect_ring, current_engine, encode_features_csr,
    encode_features_slice, export_csv, export_graphar, export_ipc, import_csr, import_csv,
    import_csv_with, import_edges, import_graphar, import_ipc_mmap, load_features_csv,
    load_features_csv_with, load_features_parquet, load_vectors, pop_scoped_engine,
    pull_ring_shard_flight, push_scoped_engine, reset_engine, resolve_engine, scan_csv,
    scan_csv_with, scan_features_csv, scan_features_csv_with, scan_features_parquet, scan_graphar,
    scan_ipc, set_engine, with_engine,
};
