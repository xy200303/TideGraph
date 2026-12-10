//! Error types for TideGraph operations.

use thiserror::Error;

/// Unified error enumeration across all TideGraph core crates.
#[derive(Debug, Error)]
pub enum TideGraphError {
    /// Caller supplied invalid configuration, shape, or parameter bounds.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Filesystem or memory-map I/O failure.
    #[error("I/O failure: {0}")]
    Io(#[from] std::io::Error),

    /// Apache Arrow memory or IPC error.
    #[error("Arrow failure: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    /// Apache Parquet read/write error.
    #[error("Parquet failure: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    /// JSON checkpoint manifest serialization failure.
    #[error("JSON failure: {0}")]
    Json(#[from] serde_json::Error),

    /// Optional GPU or external C-ABI graph library is not available at runtime.
    #[error("backend '{backend}' is unavailable: {reason}")]
    BackendNotAvailable {
        /// Backend identifier (e.g. "gpu-wgpu", "plugin-cugraph").
        backend: String,
        /// Actionable explanation or installation hint.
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
pub type Result<T> = std::result::Result<T, TideGraphError>;
