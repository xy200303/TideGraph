//! Out-of-core disk graph catalog for expanded CSR and mapped Arrow IPC
//! supporting $O(1)$ metadata queries, 2-slot Ping-Pong sliding-window streaming,
//! and on-demand chunk-indexed $k$-hop neighborhood extraction.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::thread;

use ahash::AHashMap;
use arrow_array::Int64Array;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::graphar::properties;
use crate::ipc::{self, IpcGraph};

pub(crate) mod adjacency;
mod delta;
mod export;
mod import;
pub use export::export_graph_csv;
mod induced;
mod scan;
pub use scan::{
    EdgePage, EdgeScan, EdgeSweep, RowSelection, SelectedRows, WeightTail, WeightedScan,
};
mod snapshot;
pub use import::{CatalogSource, DEFAULT_IPC_CHUNK_NODES};
mod window;
pub(crate) use window::ChunkCache;
pub use window::{ChunkIo, ChunkWindow, DEFAULT_CHUNK_CACHE_BYTES};
mod materialize;
pub use materialize::{MaterializationPlan, MaterializedCsr};

/// Single source-partitioned CSR chunk read on demand from disk (`[start_node .. start_node + num_nodes)`).
#[derive(Debug, Clone)]
pub struct CsrChunk {
    /// Zero-based chunk index.
    pub chunk_idx: usize,
    /// Global node ID of local row 0 in this chunk.
    pub start_node: usize,
    /// Number of source vertices in this chunk.
    pub num_nodes: usize,
    /// Local 0-based CSR row offsets (`i64`, length `num_nodes + 1`).
    pub indptr: Vec<i64>,
    /// Global destination vertex IDs (`u32`, length `num_edges_in_chunk`).
    pub indices: Vec<u32>,
    /// Edge weights (`f32`, length `num_edges_in_chunk`).
    pub weights: Vec<f32>,
    /// Optional compact 16-bit edge type codes (`length == indices.len()`).
    pub edge_types: Option<Vec<u16>>,
    /// Optional upstream provenance edge sequence IDs (`length == indices.len()`).
    pub edge_seq_ids: Option<Vec<i64>>,
    /// Epoch milliseconds aligned with indices, including parallel edges.
    pub timestamps_ms: Option<Vec<i64>>,
}

impl CsrChunk {
    /// Borrow outgoing `(neighbors, weights)` for global vertex `global_u` residing inside this chunk.
    #[inline]
    pub fn neighbors_of_global(&self, global_u: usize) -> (&[u32], &[f32]) {
        let local_u = global_u - self.start_node;
        let s = self.indptr[local_u] as usize;
        let e = self.indptr[local_u + 1] as usize;
        (&self.indices[s..e], &self.weights[s..e])
    }

    /// Return local edge span `(start, end)` within this chunk for global vertex `global_u`.
    #[inline]
    pub fn row_span_of_global(&self, global_u: usize) -> (usize, usize) {
        let local_u = global_u - self.start_node;
        (
            self.indptr[local_u] as usize,
            self.indptr[local_u + 1] as usize,
        )
    }

    /// Return compact 16-bit edge type at chunk-local `pos` (`0` when untyped).
    #[inline]
    pub fn edge_type_at(&self, pos: usize) -> u16 {
        self.edge_types
            .as_ref()
            .and_then(|v| v.get(pos).copied())
            .unwrap_or(0)
    }

    /// Return provenance `edge_seq_id` at chunk-local `pos` (`0` when absent).
    #[inline]
    pub fn edge_seq_id_at(&self, pos: usize) -> i64 {
        self.edge_seq_ids
            .as_ref()
            .and_then(|v| v.get(pos).copied())
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
enum CatalogBacking {
    GraphArDir {
        root_dir: PathBuf,
    },
    ArrowIpcPrefix {
        prefix: PathBuf,
        graph: Arc<IpcGraph>,
    },
}

#[derive(Debug)]
struct PropertyTable {
    batch: crate::RecordBatch,
    _quota: crate::Resident,
}

#[derive(Debug)]
struct Mount {
    _index: crate::Resident,
    budget: Arc<crate::ResourceBudget>,
    properties: [std::sync::OnceLock<PropertyTable>; 2],
}

/// Shared read-only graph catalog. IPC keeps its validated row index mapped.
#[derive(Debug, Clone)]
pub struct DiskGraphCatalog {
    backing: CatalogBacking,
    mount: Option<Arc<Mount>>,
    meta: CatalogMeta,
    changes: Option<Arc<delta::Changes>>,
}

impl std::ops::Deref for DiskGraphCatalog {
    type Target = CatalogMeta;
    fn deref(&self) -> &Self::Target {
        &self.meta
    }
}

/// Read-only layout facts shared by local files and object-store partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogMeta {
    /// Total number of vertices $N$.
    pub num_nodes: usize,
    /// Total number of stored directed edges $|E|$.
    pub num_edges: usize,
    counts: crate::EdgeCounts,
    /// Fixed number of source vertices per chunk (`chunk_id = node_id / chunk_nodes`).
    pub chunk_nodes: usize,
    /// Total number of disk chunks.
    pub num_chunks: usize,
    /// Whether edges are directed.
    pub directed: bool,
    /// Maximum out-degree across all vertices.
    pub max_degree: u32,
    /// Whether every adjacency row has an epoch timestamp.
    pub has_timestamps: bool,
    has_edge_types: bool,
    has_edge_seq_ids: bool,
    has_node_types: bool,
    has_node_names: bool,
    pub(crate) node_properties_bytes: usize,
    pub(crate) edge_properties_bytes: usize,
}

impl CatalogMeta {
    /// Counts are published by the writer. Property access never scans edge data.
    pub fn edge_counts(&self) -> crate::EdgeCounts {
        self.counts
    }

    pub(crate) fn parse_graphar(text: &str) -> Result<Self> {
        let mut meta = std::collections::HashMap::new();
        for line in text.lines() {
            if let Some((key, value)) = line.split_once(':')
                && meta.insert(key.trim(), value.trim()).is_some()
            {
                return Err(Error::InvalidArgument(format!(
                    "duplicate GraphAr key {key}"
                )));
            }
        }
        let invalid =
            || Error::InvalidArgument("invalid or missing GraphAr expanded-csr-v1 metadata".into());
        if meta.get("tg_layout") != Some(&"expanded-csr-v1") {
            return Err(invalid());
        }
        let number = |name: &str| meta.get(name).and_then(|s| s.parse::<usize>().ok());
        let flag = |name: &str| {
            meta.get(name)
                .and_then(|s| s.parse::<bool>().ok())
                .ok_or_else(invalid)
        };
        let num_nodes = number("vertex_num").ok_or_else(invalid)?;
        let num_edges = number("edge_num").ok_or_else(invalid)?;
        let chunk_nodes = number("chunk_nodes")
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        let num_chunks = number("num_chunks").ok_or_else(invalid)?;
        let max_degree = number("max_degree")
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(invalid)?;
        let directed = flag("directed")?;
        let counts = crate::EdgeCounts::read(
            directed,
            num_edges,
            number("logical_edges"),
            number("self_loops"),
        )?;
        let edge_properties_bytes = number("edge_properties_bytes").ok_or_else(invalid)?;
        if (!directed && edge_properties_bytes != 0)
            || num_nodes > u32::MAX as usize
            || num_chunks != num_nodes.div_ceil(chunk_nodes)
            || max_degree as usize > num_edges
            || num_nodes.saturating_mul(max_degree as usize) < num_edges
        {
            return Err(invalid());
        }
        Ok(Self {
            num_nodes,
            num_edges,
            counts,
            chunk_nodes,
            num_chunks,
            directed,
            max_degree,
            has_timestamps: flag("timestamps_ms")?,
            has_edge_types: flag("edge_types")?,
            has_edge_seq_ids: flag("edge_seq_ids")?,
            has_node_types: flag("node_types")?,
            has_node_names: flag("node_names")?,
            node_properties_bytes: number("node_properties_bytes").ok_or_else(invalid)?,
            edge_properties_bytes,
        })
    }

    pub(crate) fn validate_chunk(&self, chunk: &CsrChunk) -> Result<()> {
        let chunk_idx = chunk.chunk_idx;
        let num_nodes = chunk.num_nodes;
        let (edges, max_degree) = validate_indptr(&chunk.indptr, num_nodes)?;
        if edges > self.num_edges
            || max_degree > self.max_degree
            || edges != chunk.indices.len()
            || edges != chunk.weights.len()
            || chunk.indices.iter().any(|&v| v as usize >= self.num_nodes)
            || chunk.weights.iter().any(|w| !w.is_finite())
            || chunk.edge_types.is_some() != self.has_edge_types
            || chunk.edge_seq_ids.is_some() != self.has_edge_seq_ids
            || chunk.timestamps_ms.is_some() != self.has_timestamps
            || chunk
                .timestamps_ms
                .as_ref()
                .is_some_and(|v| v.len() != edges)
            || chunk.edge_types.as_ref().is_some_and(|v| v.len() != edges)
            || chunk
                .edge_seq_ids
                .as_ref()
                .is_some_and(|v| v.len() != edges)
        {
            return Err(Error::InvalidArgument(format!(
                "inconsistent CSR data in chunk {chunk_idx}"
            )));
        }
        Ok(())
    }
}

impl DiskGraphCatalog {
    /// Return the underlying GraphAr directory or Arrow IPC prefix path on disk.
    #[inline]
    pub fn backing_path(&self) -> &Path {
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => root_dir.as_path(),
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => prefix.as_path(),
        }
    }

    /// True if this catalog points to an Apache GraphAr chunked Parquet directory.
    #[inline]
    pub fn is_graphar(&self) -> bool {
        matches!(self.backing, CatalogBacking::GraphArDir { .. })
    }

    /// Mount a TG expanded CSR layout. Missing direction or counts make a
    /// legacy directory ambiguous and must not trigger a hidden full import.
    pub fn scan_graphar(root_dir: &Path) -> Result<Self> {
        let (meta, _) = Self::read_graphar_header(root_dir)?;
        Ok(Self {
            meta,
            mount: None,
            changes: None,
            backing: CatalogBacking::GraphArDir {
                root_dir: root_dir.to_path_buf(),
            },
        })
    }

    fn read_graphar_header(root_dir: &Path) -> Result<(CatalogMeta, String)> {
        let text = fs::read_to_string(root_dir.join("tidegraph.graph.yml"))?;
        let meta = CatalogMeta::parse_graphar(&text)?;
        if meta.node_properties_bytes != properties::size(&root_dir.join(properties::NODES))?
            || meta.edge_properties_bytes != properties::size(&root_dir.join(properties::EDGES))?
            || meta.has_node_names != root_dir.join("vertex/node/names.txt").try_exists()?
            || meta.has_node_types != root_dir.join("vertex/node/node_types.bin").try_exists()?
        {
            return Err(Error::InvalidArgument(
                "vertex files disagree with GraphAr header".into(),
            ));
        }
        Ok((meta, text))
    }

    /// Mount 64-byte aligned Arrow IPC graph files lazily for sliding-window out-of-core scanning.
    pub fn scan_ipc(ipc_prefix: &Path, chunk_nodes: usize) -> Result<Self> {
        let c_nodes = chunk_nodes.max(1);
        let graph = Arc::new(IpcGraph::open(ipc_prefix)?);
        let num_nodes = graph.num_nodes();
        let num_edges = graph.counts.entries;
        let max_degree = graph.max_degree;
        let meta = CatalogMeta {
            counts: graph.counts,
            node_properties_bytes: 0,
            edge_properties_bytes: 0,
            directed: graph.directed,
            has_edge_types: ipc_prefix.with_extension("edge_types.arrow").try_exists()?,
            has_edge_seq_ids: ipc_prefix
                .with_extension("edge_seq_ids.arrow")
                .try_exists()?,
            has_node_names: ipc_prefix.with_extension("names.arrow").try_exists()?,
            has_node_types: ipc_prefix.with_extension("node_types.arrow").try_exists()?,
            has_timestamps: ipc_prefix.with_extension("timestamps.arrow").try_exists()?,
            num_nodes,
            num_edges,
            chunk_nodes: c_nodes,
            num_chunks: num_nodes.div_ceil(c_nodes),
            max_degree,
        };
        Ok(Self {
            meta,
            mount: None,
            changes: None,
            backing: CatalogBacking::ArrowIpcPrefix {
                prefix: ipc_prefix.to_path_buf(),
                graph,
            },
        })
    }

    fn read_parquet_i64_col(path: &Path) -> Result<Vec<i64>> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
        let mut out = Vec::new();
        for b in reader {
            let batch = b?;
            let col = adjacency::column::<Int64Array>(&batch, "offset")?;
            out.extend_from_slice(col.values());
        }
        Ok(out)
    }

    /// Jobs over this catalog share the same pool that admitted its index.
    pub fn resource_budget(&self) -> &Arc<crate::ResourceBudget> {
        match &self.mount {
            Some(mount) => &mount.budget,
            None => crate::process_budget(),
        }
    }

    /// One decoded chunk at a time. IPC carries exact chunk spans in the mapped
    /// index. GraphAr uses the maximum degree and allows for Vec growth.
    pub fn single_window_bytes(&self) -> Result<usize> {
        if let Some(changes) = &self.changes {
            return Ok(changes.window_bytes());
        }
        let rows = self.chunk_nodes.min(self.num_nodes);
        if rows == 0 {
            return Ok(0);
        }
        let CatalogBacking::ArrowIpcPrefix { graph, .. } = &self.backing else {
            return self.graphar_window_bytes();
        };
        let mut entries = 0;
        for start in (0..self.num_nodes).step_by(rows) {
            let end = start.saturating_add(rows).min(self.num_nodes);
            entries = entries.max(graph.position(end)? - graph.position(start)?);
        }
        let width = 8
            + 8 * usize::from(self.has_timestamps)
            + 2 * usize::from(self.has_edge_types)
            + 8 * usize::from(self.has_edge_seq_ids);
        let bytes = 8 * (rows as u128 + 1) + width as u128 * entries as u128;
        usize::try_from(bytes)
            .map_err(|_| Error::InvalidArgument("chunk byte count overflow".into()))
    }

    /// Read a single partition chunk `chunk_idx` from disk on demand.
    pub fn read_chunk(&self, chunk_idx: usize) -> Result<CsrChunk> {
        if chunk_idx >= self.num_chunks {
            return Err(Error::InvalidArgument(format!(
                "chunk_idx {} >= num_chunks {}",
                chunk_idx, self.num_chunks
            )));
        }
        let start_node = chunk_idx
            .checked_mul(self.chunk_nodes)
            .filter(|&s| s < self.num_nodes)
            .ok_or_else(|| Error::InvalidArgument("invalid chunk index or size".into()))?;
        let end_node = start_node
            .saturating_add(self.chunk_nodes)
            .min(self.num_nodes);
        let num_nodes = end_node - start_node;

        if let Some(changes) = &self.changes {
            return changes.read(&self.meta, chunk_idx, start_node, num_nodes);
        }
        let chunk = match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let offset_path = root_dir
                    .join("edge")
                    .join("node_sim_node")
                    .join("ordered_by_source")
                    .join("offset")
                    .join(format!("chunk{}.parquet", chunk_idx));
                let adj_path = root_dir
                    .join("edge")
                    .join("node_sim_node")
                    .join("ordered_by_source")
                    .join("adj_list")
                    .join(format!("chunk{}.parquet", chunk_idx));

                crate::artifact::check_entry(&offset_path, false)?;
                crate::artifact::check_entry(&adj_path, false)?;
                let indptr = Self::read_parquet_i64_col(&offset_path)?;
                let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&adj_path)?)?;
                let schema = Arc::clone(builder.schema());
                let data = adjacency::read_adjacency(&schema, builder.build()?)?;
                CsrChunk {
                    chunk_idx,
                    start_node,
                    num_nodes,
                    indptr,
                    indices: data.indices,
                    weights: data.weights,
                    edge_types: data.edge_types,
                    edge_seq_ids: data.edge_seq_ids,
                    timestamps_ms: data.timestamps_ms,
                }
            }
            CatalogBacking::ArrowIpcPrefix { prefix, graph } => {
                graph.read_chunk(prefix, chunk_idx, start_node..end_node, self.num_edges)?
            }
        };
        self.validate_chunk(&chunk)?;
        Ok(chunk)
    }

    /// Stream all disk chunks sequentially through a bounded 2-slot Ping-Pong prefetch channel (`sync_channel(0)`).
    ///
    /// While `consumer` executes on chunk `k`, a background reader thread prefetches chunk `k + 1`
    /// from NVMe/SSD; chunk `k` is dropped immediately after `consumer` returns so RAM stays bounded.
    pub fn stream_chunks_ping_pong<F>(&self, mut consumer: F) -> Result<()>
    where
        F: FnMut(CsrChunk) -> Result<()>,
    {
        if self.num_chunks == 0 {
            if self.num_nodes != 0 || self.num_edges != 0 {
                return Err(Error::InvalidArgument(
                    "nonempty catalog without chunks".into(),
                ));
            }
            return Ok(());
        }
        let catalog_clone = self.clone();
        let (tx, rx) = mpsc::sync_channel::<Result<CsrChunk>>(0);

        // A rendezvous channel bounds residency to the active chunk and one read-ahead.
        // Drop the receiver on early return before joining the reader.
        let reader = thread::Builder::new().spawn(move || {
            for idx in 0..catalog_clone.num_chunks {
                let loaded = catalog_clone.read_chunk(idx);
                let failed = loaded.is_err();
                if tx.send(loaded).is_err() || failed {
                    break;
                }
            }
        })?;
        let mut edges = 0usize;
        let result = rx.into_iter().try_for_each(|item| {
            let chunk = item?;
            edges = edges
                .checked_add(chunk.indices.len())
                .filter(|&n| n <= self.num_edges)
                .ok_or_else(|| Error::InvalidArgument("chunk edges exceed catalog count".into()))?;
            consumer(chunk)
        });
        reader
            .join()
            .map_err(|_| Error::Internal("disk reader panicked".into()))?;
        result?;
        if edges != self.num_edges {
            return Err(Error::InvalidArgument(
                "incomplete catalog edge data".into(),
            ));
        }
        Ok(())
    }

    /// Stream out-degrees of all $N$ vertices by reading ONLY lightweight `offset` headers (`0` bytes of `adj_list` read).
    pub fn degrees_stream(&self) -> Result<Vec<u32>> {
        if self.changes.is_none()
            && let CatalogBacking::ArrowIpcPrefix { graph, .. } = &self.backing
        {
            return graph.degrees();
        }
        let mut degrees = materialize::reserved(self.num_nodes)?;
        self.visit_visible_degrees(|_, d| degrees.push(d))?;
        Ok(degrees)
    }

    /// Query out-degree of a single vertex `node_id` by reading only its chunk's offset header.
    pub fn out_degree_on_demand(&self, node_id: usize) -> Result<u32> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
        }
        if let Some(d) = self.changes.as_ref().and_then(|c| c.degree(node_id)) {
            return Ok(d);
        }
        if let Some(c) = &self.changes {
            return c.base().out_degree_on_demand(node_id);
        }
        let chunk_idx = node_id / self.chunk_nodes;
        let local_u = node_id - chunk_idx * self.chunk_nodes;
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let p = root_dir
                    .join("edge")
                    .join("node_sim_node")
                    .join("ordered_by_source")
                    .join("offset")
                    .join(format!("chunk{}.parquet", chunk_idx));
                let indptr = Self::read_parquet_i64_col(&p)?;
                validate_indptr(
                    &indptr,
                    self.chunk_nodes
                        .min(self.num_nodes - chunk_idx * self.chunk_nodes),
                )?;
                Ok((indptr[local_u + 1] - indptr[local_u]) as u32)
            }
            CatalogBacking::ArrowIpcPrefix { graph, .. } => {
                Ok((graph.position(node_id + 1)? - graph.position(node_id)?) as u32)
            }
        }
    }

    /// Read each touched chunk once for sorted global vertex IDs. The callback
    /// borrows a row only until it returns, so previous chunks can be dropped.
    pub fn visit_sorted_rows(
        &self,
        nodes: &[u32],
        mut visit: impl FnMut(usize, &[u32], &[f32]),
    ) -> Result<()> {
        if self.chunk_nodes == 0
            || !nodes.is_sorted()
            || nodes.last().is_some_and(|&u| u as usize >= self.num_nodes)
        {
            return Err(Error::InvalidArgument(
                "expected sorted, in-range source vertices".into(),
            ));
        }
        for group in
            nodes.chunk_by(|a, b| *a as usize / self.chunk_nodes == *b as usize / self.chunk_nodes)
        {
            let chunk = self.read_chunk(group[0] as usize / self.chunk_nodes)?;
            for &u in group {
                let (indices, weights) = chunk.neighbors_of_global(u as usize);
                visit(u as usize, indices, weights);
            }
        }
        Ok(())
    }

    /// Keep the selected vertices, not every disk chunk touched along the way.
    pub fn subgraph_on_demand(&self, seeds: &[u32], hops: usize) -> Result<CsrGraph> {
        let mut ids = AHashMap::<u32, u32>::new();
        let mut frontier = Vec::with_capacity(seeds.len());
        let mut next = Vec::new();
        for &u in seeds {
            if u as usize >= self.num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "seed {u} exceeds num_nodes {}",
                    self.num_nodes
                )));
            }
            if ids.insert(u, 0).is_none() {
                frontier.push(u);
            }
        }
        for _ in 0..hops {
            if frontier.is_empty() {
                break;
            }
            frontier.sort_unstable();
            next.clear();
            self.visit_sorted_rows(&frontier, |_, neighbors, _| {
                for &v in neighbors {
                    if ids.insert(v, 0).is_none() {
                        next.push(v);
                    }
                }
            })?;
            std::mem::swap(&mut frontier, &mut next);
        }
        let mut keep: Vec<u32> = ids.keys().copied().collect();
        keep.sort_unstable();
        for (id, &u) in keep.iter().enumerate() {
            ids.insert(u, id as u32);
        }
        let mut indptr = Vec::with_capacity(keep.len() + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut pairs = Vec::new();
        self.visit_sorted_rows(&keep, |_, neighbors, values| {
            pairs.clear();
            pairs.extend(
                neighbors
                    .iter()
                    .zip(values)
                    .filter_map(|(v, &w)| ids.get(v).map(|&id| (id, w))),
            );
            if !pairs.is_sorted_by_key(|p| p.0) {
                pairs.sort_unstable_by_key(|p| p.0);
            }
            for &(v, w) in &pairs {
                indices.push(v);
                weights.push(w);
            }
            indptr.push(indices.len() as i64);
        })?;
        CsrGraph::new_with_direction(keep.len(), indptr, indices, weights, self.directed)
    }

    pub fn has_node_names(&self) -> bool {
        self.has_node_names
    }

    /// Feed the space dictionary without materializing all vertex names.
    pub fn visit_node_names(&self, visit: &mut dyn FnMut(&str) -> Result<()>) -> Result<()> {
        if !self.has_node_names {
            return Ok(());
        }
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let input = File::open(root_dir.join("vertex/node/names.txt"))?;
                crate::graphar::visit_labels(std::io::BufReader::new(input), self.num_nodes, visit)
            }
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => {
                if !ipc::visit_node_names(prefix, self.num_nodes, visit)? {
                    return Err(Error::InvalidArgument("missing IPC node names".into()));
                }
                Ok(())
            }
        }
    }

    pub(crate) fn context_columns(&self) -> Result<ContextColumns> {
        let names = if self.has_node_names {
            Some(
                self.load_node_names()?
                    .ok_or_else(|| Error::InvalidArgument("missing node names".into()))?,
            )
        } else {
            None
        };
        let types = if self.has_node_types {
            Some(
                self.load_node_types()?
                    .ok_or_else(|| Error::InvalidArgument("missing node types".into()))?,
            )
        } else {
            None
        };
        Ok((names, types))
    }

    /// Read optional canonical `0..N-1` vertex labels persisted on disk (`vertex/node/names.txt`).
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let np = root_dir.join("vertex").join("node").join("names.txt");
                crate::graphar::read_optional_labels(&np, self.num_nodes)
            }
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => {
                ipc::node_names(prefix, self.num_nodes)
            }
        }
    }

    /// Read optional compact 16-bit vertex type codes persisted on disk (`vertex/node/node_types.bin`).
    pub fn node_type_on_demand(&self, node: usize) -> Result<u16> {
        use std::io::{Read, Seek, SeekFrom};
        if node >= self.num_nodes {
            return Err(Error::InvalidArgument("node outside graph".into()));
        }
        let base = if let Some(changes) = &self.changes {
            if let Some(ty) = changes.type_override(node) {
                return Ok(ty);
            }
            changes.base()
        } else {
            self
        };
        if !base.has_node_types || node >= base.num_nodes {
            return Ok(0);
        }
        match &base.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let path = root_dir.join("vertex/node/node_types.bin");
                crate::artifact::check_entry(&path, false)?;
                let mut file = fs::File::open(path)?;
                if file.metadata()?.len() != 2 * base.num_nodes as u64 {
                    return Err(Error::InvalidArgument("invalid node type table".into()));
                }
                file.seek(SeekFrom::Start(2 * node as u64))?;
                let mut bytes = [0; 2];
                file.read_exact(&mut bytes)?;
                Ok(u16::from_le_bytes(bytes))
            }
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => {
                ipc::node_type(prefix, base.num_nodes, node)
            }
        }
    }

    pub fn load_node_types(&self) -> Result<Option<Vec<u16>>> {
        if self.changes.is_some() {
            if !self.has_node_types {
                return Ok(None);
            }
            let mut types = materialize::reserved(self.num_nodes)?;
            self.visit_types(|t| {
                types.push(t);
                Ok(())
            })?;
            return Ok(Some(types));
        }
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let tp = root_dir.join("vertex").join("node").join("node_types.bin");
                if tp.try_exists()? {
                    return crate::graphar::read_types(&fs::read(tp)?, self.num_nodes).map(Some);
                }
                Ok(None)
            }
            CatalogBacking::ArrowIpcPrefix { prefix, .. } => {
                ipc::node_types(prefix, self.num_nodes)
            }
        }
    }
}

type ContextColumns = (Option<Vec<String>>, Option<Vec<u16>>);

fn validate_indptr(indptr: &[i64], num_nodes: usize) -> Result<(usize, u32)> {
    if num_nodes > u32::MAX as usize
        || num_nodes.checked_add(1) != Some(indptr.len())
        || indptr.first() != Some(&0)
    {
        return Err(Error::InvalidArgument(
            "invalid CSR indptr length or initial value".into(),
        ));
    }
    let mut max_degree = 0;
    for w in indptr.windows(2) {
        let degree = w[1]
            .checked_sub(w[0])
            .and_then(|d| u32::try_from(d).ok())
            .ok_or_else(|| Error::InvalidArgument("invalid CSR row span".into()))?;
        max_degree = max_degree.max(degree);
    }
    let edges = usize::try_from(indptr[num_nodes])
        .map_err(|_| Error::InvalidArgument("edge count overflow".into()))?;
    Ok((edges, max_degree))
}
