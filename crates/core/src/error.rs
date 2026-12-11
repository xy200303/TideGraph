//! Unified prefix-free error types for TideGraph.

use thiserror::Error;

/// Unified error enumeration across all TideGraph crates.
#[derive(Debug, Error)]
pub enum Error {
    /// Caller supplied invalid configuration, shape, or parameter bounds.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Filesystem or memory-map I/O failure.
    #[error("I/O failure: {0}")]
    Io(#[from] std::io::Error),

    /// SIMD CSV parser failure.
    #[error("CSV parse failure: {0}")]
    Csv(#[from] csv::Error),

    /// Apache Arrow memory or IPC failure.
    #[error("Arrow failure: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    /// Apache Parquet read/write failure.
    #[error("Parquet failure: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    /// JSON checkpoint or metadata serialization failure.
    #[error("JSON failure: {0}")]
    Json(#[from] serde_json::Error),

    /// Requested hardware backend or dynamic C plugin is not compiled in or physically absent.
    #[error("backend '{backend}' is unavailable: {reason}")]
    BackendNotAvailable {
        /// Backend identifier (e.g. `"gpu"`, `"cuda"`, `"wgpu"`, `"plugin-cugraph"`).
        backend: String,
        /// Actionable explanation without silent fallback.
        reason: String,
    },

    /// Algorithm does not support the explicitly requested execution backend.
    #[error("algorithm '{algorithm}' is unsupported on explicit backend '{backend}': {reason}")]
    BackendUnsupported {
        /// Requested backend identifier (e.g. `"gpu"`, `"ring"`).
        backend: String,
        /// Algorithm method name (e.g. `"build_jaccard"`, `"leiden"`, `"scc"`).
        algorithm: String,
        /// Recommended GPU/distributed alternative or engine hint.
        reason: String,
    },

    /// Distributed Arrow Flight transport or rate-limiter failure.
    #[error("distributed runtime failure: {0}")]
    Runtime(String),

    /// Internal invariant violation caught safely without panicking across FFI.
    #[error("internal invariant error: {0}")]
    Internal(String),
}

/// Standard Result alias for TideGraph operations.
pub type Result<T> = std::result::Result<T, Error>;
