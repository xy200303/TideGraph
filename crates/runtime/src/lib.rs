//! `tg-runtime`: Zero-`ctx`, zero-`to_gpu` unified `Graph` / `FeatureSet` / `VectorSet` handles,
//! 4-level `Engine` policy router, transparent `OnceLock`/RwLock VRAM cache, Ping-Pong out-of-core
//! double-buffered streaming, rate-limited Arrow Flight ring transport, and atomic checkpointing.

pub mod checkpoint;
pub mod engine;
pub mod flight_ring;
pub mod graph_handle;
pub mod rate_limiter;

pub use checkpoint::CheckpointManifest;
pub use engine::{
    Engine, RingCluster, connect_ring, current_engine, pop_scoped_engine, push_scoped_engine,
    reset_engine, resolve_engine, set_engine, with_engine,
};
pub use flight_ring::{RingFlightService, pull_ring_shard_flight};
pub use graph_handle::{
    BuildOpts, FeatureSet, Graph, VectorSet, encode_features_csr, encode_features_slice,
    export_csv, export_graphar, export_ipc, import_csr, import_csv, import_csv_with, import_edges,
    import_graphar, import_ipc_mmap, load_features_csv, load_features_csv_with,
    load_features_parquet, load_vectors, scan_csv, scan_csv_with, scan_features_csv,
    scan_features_csv_with, scan_features_parquet, scan_graphar, scan_ipc,
};
pub use rate_limiter::TokenBucketLimiter;
