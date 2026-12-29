/// Options controlling Arrow `RecordBatch` graph ingestion.
#[derive(Debug, Clone)]
pub struct ArrowEdgeOpts {
    /// Source endpoint column name (defaults to `"src"`).
    pub src_col: String,
    /// Destination endpoint column name (defaults to `"dst"`).
    pub dst_col: String,
    /// Optional edge weight column name (`None` assigns `1.0`).
    pub weight_col: Option<String>,
    /// Optional compact 16-bit edge type column name (`UInt8`/`UInt16`/`Int16`/`Int32`/`Int64`).
    pub edge_type_col: Option<String>,
    /// Optional provenance sequence ID column name (`Int64`, e.g. PostgreSQL `kg_edges.seq_id`).
    pub edge_seq_id_col: Option<String>,
    /// Optional edge timestamp column name (`Int64` ms or Arrow `Timestamp`).
    pub timestamp_col: Option<String>,
    /// Whether edges are directed (`true` by default).
    pub directed: bool,
    /// Optional minimum vertex count hint (preserves trailing isolated vertices).
    pub num_nodes_hint: Option<usize>,
    /// Retain any non-endpoint/non-weight extra Arrow columns in `CsrGraph::edge_properties`.
    pub retain_extra_properties: bool,
    /// Maximum source rows per GraphAr bucket on a lazy import.
    pub chunk_nodes: usize,
    /// Private output directory parent. Existing entries are never replaced.
    pub cache_dir: Option<std::path::PathBuf>,
    pub cancellation: crate::CancellationToken,
}

impl Default for ArrowEdgeOpts {
    fn default() -> Self {
        Self {
            src_col: "src".to_string(),
            dst_col: "dst".to_string(),
            weight_col: None,
            edge_type_col: None,
            edge_seq_id_col: None,
            timestamp_col: None,
            directed: true,
            num_nodes_hint: None,
            retain_extra_properties: true,
            chunk_nodes: crate::DEFAULT_IPC_CHUNK_NODES,
            cache_dir: None,
            cancellation: crate::CancellationToken::default(),
        }
    }
}

impl ArrowEdgeOpts {
    /// Construct default [`ArrowEdgeOpts`] (`src_col = "src"`, `dst_col = "dst"`, `directed = true`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set source and destination column names.
    pub fn with_endpoints(
        mut self,
        src_col: impl Into<String>,
        dst_col: impl Into<String>,
    ) -> Self {
        self.src_col = src_col.into();
        self.dst_col = dst_col.into();
        self
    }

    /// Set optional weight column name.
    pub fn with_weight_col(mut self, col: Option<String>) -> Self {
        self.weight_col = col;
        self
    }

    /// Set optional timestamp column name.
    pub fn with_timestamp_col(mut self, col: Option<String>) -> Self {
        self.timestamp_col = col;
        self
    }

    /// Set optional compact 16-bit edge type column name.
    pub fn with_edge_type_col(mut self, col: Option<String>) -> Self {
        self.edge_type_col = col;
        self
    }

    /// Set optional upstream provenance sequence ID column name (`seq_id`).
    pub fn with_edge_seq_id_col(mut self, col: Option<String>) -> Self {
        self.edge_seq_id_col = col;
        self
    }

    /// Set graph directionality.
    pub fn with_directed(mut self, directed: bool) -> Self {
        self.directed = directed;
        self
    }

    /// Set explicit vertex count hint.
    pub fn with_num_nodes_hint(mut self, num_nodes: Option<usize>) -> Self {
        self.num_nodes_hint = num_nodes;
        self
    }

    /// Set whether extra columns are retained on `CsrGraph::edge_properties`.
    pub fn with_retain_extra_properties(mut self, retain: bool) -> Self {
        self.retain_extra_properties = retain;
        self
    }
}
