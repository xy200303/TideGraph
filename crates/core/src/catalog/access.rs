//! On-demand chunk reading, double-buffered streaming, neighborhood extraction, and vertex metadata I/O.

use std::fs::{self, File};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::thread;

use ahash::AHashMap;
use arrow_array::Int64Array;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::{CatalogBacking, CsrChunk, DiskGraphCatalog, adjacency, materialize, validate_indptr};
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::ipc;

type ContextColumns = (Option<Vec<String>>, Option<Vec<u16>>);

impl DiskGraphCatalog {
    pub(super) fn read_parquet_i64_col(path: &Path) -> Result<Vec<i64>> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()?;
        let mut out = Vec::new();
        for b in reader {
            let batch = b?;
            let col = adjacency::column::<Int64Array>(&batch, "offset")?;
            out.extend_from_slice(col.values());
        }
        Ok(out)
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

    /// Decode one staged or mounted GraphAr block. The caller validates
    /// its global range against the catalog or the staged output lease.
    pub(crate) fn graphar_block(
        root_dir: &Path,
        chunk_idx: usize,
        start_node: usize,
        num_nodes: usize,
    ) -> Result<CsrChunk> {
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
        Ok(CsrChunk {
            chunk_idx,
            start_node,
            num_nodes,
            indptr,
            indices: data.indices,
            weights: data.weights,
            edge_types: data.edge_types,
            edge_seq_ids: data.edge_seq_ids,
            timestamps_ms: data.timestamps_ms,
        })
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
                Self::graphar_block(root_dir, chunk_idx, start_node, num_nodes)?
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
