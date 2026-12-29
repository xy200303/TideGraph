use crate::{Error, Result};
use std::path::PathBuf;
/// Default vertex partition size (`65_536` vertices per GraphAr chunk) for lazy imports.
pub const DEFAULT_PG_CHUNK_NODES: usize = 65_536;
/// Options controlling PostgreSQL binary `COPY` edge ingestion.
#[derive(Debug, Clone)]
pub struct PgEdgeOpts {
    /// Whether edges are directed (`true` by default).
    pub directed: bool,
    /// When `true`, treat integer `src` and `dst` columns directly as compact `0..N-1` `u32` IDs
    /// without hash-table interning. When `false` (default), intern arbitrary integer, UUID, or
    /// text identifiers into `0..N-1` and preserve external keys in `Graph::node_names`.
    pub direct_node_ids: bool,
    /// Optional exact vertex count when `direct_node_ids == true`.
    pub num_nodes_hint: Option<usize>,
    /// Optional companion read-only SQL `SELECT node_id FROM ...` executed in the same transaction
    /// prior to the edge query so degree-0 isolated vertices are preserved in deterministic order.
    pub nodes_query: Option<String>,
    /// Vertex partition size (`chunk_nodes`, default `65_536`) used by lazy imports.
    pub chunk_nodes: usize,
    /// Optional output GraphAr directory for lazy imports (`None` allocates a temp directory).
    pub cache_dir: Option<PathBuf>,
    /// Job-local signal. Does not affect the identity of reusable input data.
    pub cancellation: crate::CancellationToken,
}

impl Default for PgEdgeOpts {
    fn default() -> Self {
        Self {
            directed: true,
            direct_node_ids: false,
            num_nodes_hint: None,
            nodes_query: None,
            chunk_nodes: DEFAULT_PG_CHUNK_NODES,
            cache_dir: None,
            cancellation: Default::default(),
        }
    }
}

impl PgEdgeOpts {
    /// Construct default [`PgEdgeOpts`] (`directed = true`, `direct_node_ids = false`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Interrupt reads and stop publication before the atomic rename.
    pub fn with_cancellation(mut self, cancellation: crate::CancellationToken) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Set graph directionality.
    pub fn with_directed(mut self, directed: bool) -> Self {
        self.directed = directed;
        self
    }

    /// Configure whether integer endpoint columns map directly to `0..N-1` `u32` IDs without interning.
    pub fn with_direct_node_ids(mut self, direct: bool) -> Self {
        self.direct_node_ids = direct;
        self
    }

    /// Set optional exact vertex count (used when `direct_node_ids == true`).
    pub fn with_num_nodes_hint(mut self, hint: Option<usize>) -> Self {
        self.num_nodes_hint = hint;
        self
    }

    /// Set optional companion `SELECT node_id FROM ...` query preserving isolated vertices.
    pub fn with_nodes_query(mut self, query: Option<String>) -> Self {
        self.nodes_query = query;
        self
    }

    /// Set source vertex chunk size for out-of-core lazy imports.
    pub fn with_chunk_nodes(mut self, chunk_nodes: usize) -> Self {
        self.chunk_nodes = chunk_nodes.max(1);
        self
    }

    /// Set explicit GraphAr output directory for out-of-core lazy imports.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}

/// Supported PostgreSQL column wire formats in `COPY (FORMAT BINARY)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PgColKind {
    /// `BOOLEAN` (`bool`, OID 16, 1-byte `0`/`1`).
    Bool,
    /// `SMALLINT` (`int2`, OID 21, 2-byte big-endian signed integer).
    Int2,
    /// `INTEGER` (`int4`, OID 23, 4-byte big-endian signed integer).
    Int4,
    /// `OID` (`oid`, OID 26, 4-byte big-endian unsigned integer).
    Oid,
    /// `BIGINT` (`int8`, OID 20, 8-byte big-endian signed integer).
    Int8,
    /// `REAL` (`float4`, OID 700, 4-byte big-endian IEEE-754 float).
    Float4,
    /// `DOUBLE PRECISION` (`float8`, OID 701, 8-byte big-endian IEEE-754 float).
    Float8,
    /// `NUMERIC` / `DECIMAL` (`numeric`, OID 1700, base-10000 big-endian limbs).
    Numeric,
    /// `TEXT` / `VARCHAR` / `BPCHAR` / `NAME` (OIDs 25, 1043, 1042, 19; raw UTF-8 bytes).
    Text,
    /// `UUID` (`uuid`, OID 2950, 16-byte binary RFC 4122 UUID).
    Uuid,
    /// `TIMESTAMP` / `TIMESTAMPTZ` (OIDs 1114, 1184; `i64` microseconds since `2000-01-01 UTC`).
    Timestamp,
    /// `REAL[]` (`_float4`, OID 1021; 1D binary PostgreSQL float4 array).
    Float4Array,
    /// `DOUBLE PRECISION[]` (`_float8`, OID 1022; 1D binary PostgreSQL float8 array).
    Float8Array,
    /// `pgvector` `vector` (`[dim: u16 BE, unused: u16 BE (0), values: dim * f32 BE]`).
    PgVector,
    /// `pgvector` `halfvec` (`[dim: u16 BE, unused: u16 BE (0), values: dim * f16 BE]`).
    PgHalfVec,
}

impl PgColKind {
    /// Resolve a PostgreSQL column OID and type name into a [`PgColKind`].
    pub fn from_oid_and_name(oid: u32, type_name: &str) -> Result<Self> {
        match oid {
            16 => Ok(Self::Bool),
            21 => Ok(Self::Int2),
            23 => Ok(Self::Int4),
            26 => Ok(Self::Oid),
            20 => Ok(Self::Int8),
            700 => Ok(Self::Float4),
            701 => Ok(Self::Float8),
            1700 => Ok(Self::Numeric),
            25 | 1043 | 1042 | 19 => Ok(Self::Text),
            2950 => Ok(Self::Uuid),
            1114 | 1184 => Ok(Self::Timestamp),
            1021 => Ok(Self::Float4Array),
            1022 => Ok(Self::Float8Array),
            _ => {
                if type_name.eq_ignore_ascii_case("vector") {
                    Ok(Self::PgVector)
                } else if type_name.eq_ignore_ascii_case("halfvec") {
                    Ok(Self::PgHalfVec)
                } else {
                    Err(Error::InvalidArgument(format!(
                        "unsupported PostgreSQL binary COPY column type '{}' (OID {})",
                        type_name, oid
                    )))
                }
            }
        }
    }
}
