//! `< 1 MB` lazy out-of-core disk graph catalog (`scan_graphar`, `scan_ipc`)
//! supporting $O(1)$ metadata queries, 2-slot Ping-Pong sliding-window streaming,
//! and on-demand chunk-indexed $k$-hop neighborhood extraction.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use ahash::AHashMap;
use arrow_array::{Float32Array, Int64Array, UInt16Array, UInt32Array};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::storage::import_graph_ipc_mmap;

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
    GraphArDir { root_dir: PathBuf },
    ArrowIpcPrefix { prefix: PathBuf },
}

/// Lightweight out-of-core graph catalog (`< 1 MB` initial RAM) indexing partitioned CSR chunks on disk.
#[derive(Debug, Clone)]
pub struct DiskGraphCatalog {
    backing: CatalogBacking,
    /// Total number of vertices $N$.
    pub num_nodes: usize,
    /// Total number of stored directed edges $|E|$.
    pub num_edges: usize,
    /// Fixed number of source vertices per chunk (`chunk_id = node_id / chunk_nodes`).
    pub chunk_nodes: usize,
    /// Total number of disk chunks.
    pub num_chunks: usize,
    /// Whether edges are directed.
    pub directed: bool,
    /// Maximum out-degree across all vertices.
    pub max_degree: u32,
}

impl DiskGraphCatalog {
    /// Return the underlying GraphAr directory or Arrow IPC prefix path on disk.
    #[inline]
    pub fn backing_path(&self) -> &Path {
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => root_dir.as_path(),
            CatalogBacking::ArrowIpcPrefix { prefix } => prefix.as_path(),
        }
    }

    /// True if this catalog points to an Apache GraphAr chunked Parquet directory.
    #[inline]
    pub fn is_graphar(&self) -> bool {
        matches!(self.backing, CatalogBacking::GraphArDir { .. })
    }

    /// Mount an Apache GraphAr directory lazily without loading `adj_list` edge data into memory.
    ///
    /// Reads header metadata (`tidegraph.graph.yml`) in $O(1)$; if legacy GraphAr directories omit
    /// `edge_num` or `max_degree` in `tidegraph.graph.yml`, scans only lightweight `offset/chunk*.parquet` headers.
    pub fn scan_graphar(root_dir: &Path) -> Result<Self> {
        let yml_path = root_dir.join("tidegraph.graph.yml");
        let mut vertex_num: Option<usize> = None;
        let mut edge_num: Option<usize> = None;
        let mut chunk_nodes: Option<usize> = None;
        let mut num_chunks: Option<usize> = None;
        let mut directed = true;
        let mut max_degree: Option<u32> = None;

        if yml_path.exists() {
            let text = fs::read_to_string(&yml_path)?;
            for line in text.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim();
                    let val = v.trim();
                    match key {
                        "vertex_num" => vertex_num = val.parse().ok(),
                        "edge_num" => edge_num = val.parse().ok(),
                        "chunk_nodes" => chunk_nodes = val.parse().ok(),
                        "num_chunks" => num_chunks = val.parse().ok(),
                        "directed" => directed = val != "false",
                        "max_degree" => max_degree = val.parse().ok(),
                        _ => {}
                    }
                }
            }
        }

        let total_nodes = match vertex_num {
            Some(v) => v,
            None => {
                let s =
                    fs::read_to_string(root_dir.join("vertex").join("node").join("vertex_count"))?;
                s.trim()
                    .parse::<usize>()
                    .map_err(|e| Error::InvalidArgument(format!("invalid vertex_count: {}", e)))?
            }
        };

        let c_nodes = chunk_nodes.unwrap_or_else(|| total_nodes.max(1)).max(1);
        let c_count = num_chunks.unwrap_or_else(|| {
            if total_nodes == 0 {
                0
            } else {
                total_nodes.div_ceil(c_nodes)
            }
        });

        let (resolved_edges, resolved_max_deg) = match (edge_num, max_degree) {
            (Some(e), Some(md)) => (e, md),
            _ => Self::scan_offset_headers_only(root_dir, c_count)?,
        };

        Ok(Self {
            backing: CatalogBacking::GraphArDir {
                root_dir: root_dir.to_path_buf(),
            },
            num_nodes: total_nodes,
            num_edges: resolved_edges,
            chunk_nodes: c_nodes,
            num_chunks: c_count,
            directed,
            max_degree: resolved_max_deg,
        })
    }

    /// Mount 64-byte aligned Arrow IPC graph files lazily for sliding-window out-of-core scanning.
    pub fn scan_ipc(ipc_prefix: &Path, chunk_nodes: usize) -> Result<Self> {
        let c_nodes = chunk_nodes.max(1);
        let indptr_path = ipc_prefix.with_extension("indptr.arrow");
        if !indptr_path.exists() {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("IPC indptr file not found: {}", indptr_path.display()),
            )));
        }
        let file = File::open(&indptr_path)?;
        // SAFETY: Read-only memory map of immutable local Arrow IPC indptr header file.
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let mut reader =
            arrow_ipc::reader::FileReader::try_new(std::io::Cursor::new(&mmap[..]), None)?;
        let batch = reader
            .next()
            .ok_or_else(|| Error::InvalidArgument("empty IPC indptr file".into()))??;
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| Error::InvalidArgument("expected Int64 indptr column".into()))?;
        let vals = col.values();
        if vals.is_empty() {
            return Err(Error::InvalidArgument("empty indptr values".into()));
        }
        let num_nodes = vals.len() - 1;
        let num_edges = (*vals.last().unwrap_or(&0)).max(0) as usize;
        let mut max_deg = 0_u32;
        for i in 0..num_nodes {
            let d = (vals[i + 1] - vals[i]).max(0) as u32;
            if d > max_deg {
                max_deg = d;
            }
        }
        let num_chunks = if num_nodes == 0 {
            0
        } else {
            num_nodes.div_ceil(c_nodes)
        };

        Ok(Self {
            backing: CatalogBacking::ArrowIpcPrefix {
                prefix: ipc_prefix.to_path_buf(),
            },
            num_nodes,
            num_edges,
            chunk_nodes: c_nodes,
            num_chunks,
            directed: true,
            max_degree: max_deg,
        })
    }

    fn scan_offset_headers_only(root_dir: &Path, num_chunks: usize) -> Result<(usize, u32)> {
        let offset_dir = root_dir
            .join("edge")
            .join("node_sim_node")
            .join("ordered_by_source")
            .join("offset");
        let mut total_edges = 0_usize;
        let mut max_deg = 0_u32;

        for chunk_idx in 0..num_chunks {
            let p = offset_dir.join(format!("chunk{}.parquet", chunk_idx));
            if !p.exists() {
                break;
            }
            let offsets = Self::read_parquet_i64_col(&p)?;
            if let Some(&last) = offsets.last() {
                total_edges += last.max(0) as usize;
            }
            for w in offsets.windows(2) {
                let d = (w[1] - w[0]).max(0) as u32;
                if d > max_deg {
                    max_deg = d;
                }
            }
        }
        Ok((total_edges, max_deg))
    }

    fn read_parquet_i64_col(path: &Path) -> Result<Vec<i64>> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
        let mut out = Vec::new();
        for b in reader {
            let batch = b?;
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| Error::InvalidArgument("expected Int64 column".into()))?;
            out.extend_from_slice(col.values());
        }
        Ok(out)
    }

    /// Read a single partition chunk `chunk_idx` from disk on demand.
    pub fn read_chunk(&self, chunk_idx: usize) -> Result<CsrChunk> {
        if chunk_idx >= self.num_chunks {
            return Err(Error::InvalidArgument(format!(
                "chunk_idx {} >= num_chunks {}",
                chunk_idx, self.num_chunks
            )));
        }
        let start_node = chunk_idx * self.chunk_nodes;
        let end_node = ((chunk_idx + 1) * self.chunk_nodes).min(self.num_nodes);
        let num_nodes = end_node - start_node;

        match &self.backing {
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

                let indptr = Self::read_parquet_i64_col(&offset_path)?;
                let adj_reader =
                    ParquetRecordBatchReaderBuilder::try_new(File::open(&adj_path)?)?.build()?;
                let mut indices = Vec::new();
                let mut weights = Vec::new();
                let mut edge_types: Option<Vec<u16>> = None;
                let mut edge_seq_ids: Option<Vec<i64>> = None;
                for b in adj_reader {
                    let batch = b?;
                    let schema = batch.schema();
                    let dst_col = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .ok_or_else(|| {
                            Error::InvalidArgument("expected UInt32 dst column".into())
                        })?;
                    let w_col = batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .ok_or_else(|| {
                            Error::InvalidArgument("expected Float32 weight col".into())
                        })?;
                    indices.extend_from_slice(dst_col.values());
                    weights.extend_from_slice(w_col.values());
                    if let Ok(et_idx) = schema.index_of("edge_type")
                        && let Some(et_col) =
                            batch.column(et_idx).as_any().downcast_ref::<UInt16Array>()
                    {
                        edge_types
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(et_col.values());
                    }
                    if let Ok(seq_idx) = schema.index_of("edge_seq_id")
                        && let Some(seq_col) =
                            batch.column(seq_idx).as_any().downcast_ref::<Int64Array>()
                    {
                        edge_seq_ids
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(seq_col.values());
                    }
                }

                Ok(CsrChunk {
                    chunk_idx,
                    start_node,
                    num_nodes,
                    indptr,
                    indices,
                    weights,
                    edge_types,
                    edge_seq_ids,
                })
            }
            CatalogBacking::ArrowIpcPrefix { prefix } => {
                let full = import_graph_ipc_mmap(prefix)?;
                let base_edge = full.indptr[start_node];
                let end_edge = full.indptr[end_node];
                let indptr: Vec<i64> = full.indptr[start_node..=end_node]
                    .iter()
                    .map(|&p| p - base_edge)
                    .collect();
                let range = (base_edge as usize)..(end_edge as usize);
                Ok(CsrChunk {
                    chunk_idx,
                    start_node,
                    num_nodes,
                    indptr,
                    indices: full.indices[range.clone()].to_vec(),
                    weights: full.weights[range.clone()].to_vec(),
                    edge_types: full
                        .edge_types
                        .as_ref()
                        .map(|et| et[range.clone()].to_vec()),
                    edge_seq_ids: full.edge_seq_ids.as_ref().map(|s| s[range].to_vec()),
                })
            }
        }
    }

    /// Stream all disk chunks sequentially through a bounded 2-slot Ping-Pong prefetch channel (`sync_channel(1)`).
    ///
    /// While `consumer` executes on chunk `k`, a background reader thread prefetches chunk `k + 1`
    /// from NVMe/SSD; chunk `k` is dropped immediately after `consumer` returns so RAM stays bounded.
    pub fn stream_chunks_ping_pong<F>(&self, mut consumer: F) -> Result<()>
    where
        F: FnMut(CsrChunk) -> Result<()>,
    {
        if self.num_chunks == 0 {
            return Ok(());
        }
        let catalog_clone = self.clone();
        let (tx, rx) = mpsc::sync_channel::<Result<CsrChunk>>(1);

        let reader_handle = thread::spawn(move || {
            for idx in 0..catalog_clone.num_chunks {
                let loaded = catalog_clone.read_chunk(idx);
                if tx.send(loaded).is_err() {
                    break;
                }
            }
        });

        for item in rx {
            let chunk = item?;
            consumer(chunk)?;
        }
        let _ = reader_handle.join();
        Ok(())
    }

    /// Stream out-degrees of all $N$ vertices by reading ONLY lightweight `offset` headers (`0` bytes of `adj_list` read).
    pub fn degrees_stream(&self) -> Result<Vec<u32>> {
        if self.num_nodes == 0 {
            return Ok(Vec::new());
        }
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let offset_dir = root_dir
                    .join("edge")
                    .join("node_sim_node")
                    .join("ordered_by_source")
                    .join("offset");
                let mut degs = Vec::with_capacity(self.num_nodes);
                for chunk_idx in 0..self.num_chunks {
                    let p = offset_dir.join(format!("chunk{}.parquet", chunk_idx));
                    let offsets = Self::read_parquet_i64_col(&p)?;
                    for w in offsets.windows(2) {
                        degs.push((w[1] - w[0]).max(0) as u32);
                    }
                }
                Ok(degs)
            }
            CatalogBacking::ArrowIpcPrefix { prefix } => {
                let g = import_graph_ipc_mmap(prefix)?;
                Ok(g.degrees)
            }
        }
    }

    /// Query out-degree of a single vertex `node_id` by reading only its chunk's offset header.
    pub fn out_degree_on_demand(&self, node_id: usize) -> Result<u32> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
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
                let offsets = Self::read_parquet_i64_col(&p)?;
                Ok((offsets[local_u + 1] - offsets[local_u]).max(0) as u32)
            }
            CatalogBacking::ArrowIpcPrefix { .. } => {
                let chunk = self.read_chunk(chunk_idx)?;
                Ok((chunk.indptr[local_u + 1] - chunk.indptr[local_u]).max(0) as u32)
            }
        }
    }

    /// Fetch `(neighbors, weights)` of `node_id` on demand by loading ONLY `node_id / chunk_nodes`.
    pub fn neighbors_on_demand(&self, node_id: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        if node_id >= self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, self.num_nodes
            )));
        }
        let chunk_idx = node_id / self.chunk_nodes;
        let chunk = self.read_chunk(chunk_idx)?;
        let (nbrs, wts) = chunk.neighbors_of_global(node_id);
        Ok((nbrs.to_vec(), wts.to_vec()))
    }

    /// Extract the $k$-hop neighborhood induced subgraph around `seeds` by reading **only**
    /// the disk chunks touched by the active BFS frontier!
    pub fn subgraph_on_demand(&self, seeds: &[u32], hops: usize) -> Result<CsrGraph> {
        let mut visited = AHashMap::<u32, usize>::new();
        let mut queue = VecDeque::<(u32, usize)>::new();
        let mut chunk_cache = AHashMap::<usize, CsrChunk>::new();

        for &s in seeds {
            if (s as usize) >= self.num_nodes {
                return Err(Error::InvalidArgument(format!(
                    "seed {} exceeds num_nodes {}",
                    s, self.num_nodes
                )));
            }
            if !visited.contains_key(&s) {
                visited.insert(s, 0);
                queue.push_back((s, 0));
            }
        }

        while let Some((u, depth)) = queue.pop_front() {
            if depth >= hops {
                continue;
            }
            let u_usize = u as usize;
            let c_idx = u_usize / self.chunk_nodes;
            if !chunk_cache.contains_key(&c_idx) {
                chunk_cache.insert(c_idx, self.read_chunk(c_idx)?);
            }
            if let Some(chunk) = chunk_cache.get(&c_idx) {
                let (nbrs, _) = chunk.neighbors_of_global(u_usize);
                for &v in nbrs {
                    if !visited.contains_key(&v) {
                        visited.insert(v, depth + 1);
                        queue.push_back((v, depth + 1));
                    }
                }
            }
        }

        let mut keep: Vec<u32> = visited.into_keys().collect();
        keep.sort_unstable();
        let sub_n = keep.len();
        if sub_n == 0 {
            return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), self.directed);
        }

        let mut old_to_new: AHashMap<u32, u32> = AHashMap::with_capacity(sub_n);
        for (new_id, &old_id) in keep.iter().enumerate() {
            old_to_new.insert(old_id, new_id as u32);
        }

        let mut indptr = Vec::with_capacity(sub_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();

        for &old_u in &keep {
            let u_usize = old_u as usize;
            let c_idx = u_usize / self.chunk_nodes;
            if !chunk_cache.contains_key(&c_idx) {
                chunk_cache.insert(c_idx, self.read_chunk(c_idx)?);
            }
            if let Some(chunk) = chunk_cache.get(&c_idx) {
                let (nbrs, wts) = chunk.neighbors_of_global(u_usize);
                let start_out = indices.len();
                for (pos, &old_v) in nbrs.iter().enumerate() {
                    if let Some(&new_v) = old_to_new.get(&old_v) {
                        indices.push(new_v);
                        weights.push(wts[pos]);
                    }
                }
                if indices.len() - start_out > 1 {
                    let mut pairs: Vec<(u32, f32)> = indices[start_out..]
                        .iter()
                        .copied()
                        .zip(weights[start_out..].iter().copied())
                        .collect();
                    pairs.sort_unstable_by_key(|&(v, _)| v);
                    for (k, (v, w)) in pairs.into_iter().enumerate() {
                        indices[start_out + k] = v;
                        weights[start_out + k] = w;
                    }
                }
            }
            indptr.push(indices.len() as i64);
        }

        CsrGraph::new_with_direction(sub_n, indptr, indices, weights, self.directed)
    }

    /// Read optional canonical `0..N-1` vertex labels persisted on disk (`vertex/node/names.txt`).
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let np = root_dir.join("vertex").join("node").join("names.txt");
                if np.exists() {
                    let text = fs::read_to_string(&np)?;
                    let lines: Vec<String> = text.lines().map(ToOwned::to_owned).collect();
                    if lines.len() == self.num_nodes {
                        Ok(Some(lines))
                    } else {
                        Ok(None)
                    }
                } else {
                    Ok(None)
                }
            }
            CatalogBacking::ArrowIpcPrefix { prefix } => Ok(import_graph_ipc_mmap(prefix)
                .ok()
                .and_then(|g| g.node_names)),
        }
    }

    /// Read optional compact 16-bit vertex type codes persisted on disk (`vertex/node/node_types.bin`).
    pub fn load_node_types(&self) -> Result<Option<Vec<u16>>> {
        match &self.backing {
            CatalogBacking::GraphArDir { root_dir } => {
                let tp = root_dir.join("vertex").join("node").join("node_types.bin");
                if tp.exists() {
                    let raw = fs::read(&tp)?;
                    if raw.len() == self.num_nodes * 2 {
                        let out: Vec<u16> = raw
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]))
                            .collect();
                        return Ok(Some(out));
                    }
                }
                Ok(None)
            }
            CatalogBacking::ArrowIpcPrefix { prefix } => Ok(import_graph_ipc_mmap(prefix)
                .ok()
                .and_then(|g| g.node_types)),
        }
    }

    /// Materialize the full catalog into an in-memory [`CsrGraph`].
    pub fn materialize_in_memory(&self) -> Result<CsrGraph> {
        let mut indptr = Vec::with_capacity(self.num_nodes + 1);
        indptr.push(0_i64);
        let mut indices = Vec::with_capacity(self.num_edges);
        let mut weights = Vec::with_capacity(self.num_edges);
        let mut edge_types: Option<Vec<u16>> = None;
        let mut edge_seq_ids: Option<Vec<i64>> = None;
        let mut running = 0_i64;

        self.stream_chunks_ping_pong(|chunk| {
            for w in chunk.indptr.windows(2) {
                running += w[1] - w[0];
                indptr.push(running);
            }
            indices.extend_from_slice(&chunk.indices);
            weights.extend_from_slice(&chunk.weights);
            if let Some(ref et) = chunk.edge_types {
                edge_types
                    .get_or_insert_with(|| Vec::with_capacity(self.num_edges))
                    .extend_from_slice(et);
            }
            if let Some(ref seqs) = chunk.edge_seq_ids {
                edge_seq_ids
                    .get_or_insert_with(|| Vec::with_capacity(self.num_edges))
                    .extend_from_slice(seqs);
            }
            Ok(())
        })?;

        let names_opt = self.load_node_names()?;
        let node_types_opt = self.load_node_types()?;
        let edge_types_opt = edge_types.filter(|v| v.len() == indices.len());
        let edge_seqs_opt = edge_seq_ids.filter(|v| v.len() == indices.len());

        CsrGraph::new_with_direction(self.num_nodes, indptr, indices, weights, self.directed)?
            .with_node_names(names_opt)?
            .with_node_types(node_types_opt)?
            .with_edge_types(edge_types_opt)?
            .with_edge_seq_ids(edge_seqs_opt)
    }
}
