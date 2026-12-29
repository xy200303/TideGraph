//! Resident GraphAr snapshot export and incremental tile-by-tile [`StreamingGraphArWriter`].

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt8Array, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use super::metadata::{GraphArMetadata, write_label, write_labels};
use super::{ChunkEncoder, ChunkFile, StreamingGraphArWriter, Totals, properties, snapshot};
use crate::artifact::OutputStage;
use crate::{CsrGraph, DiskGraphCatalog, Error, Result};

/// Export a [`CsrGraph`] following the Apache GraphAr directory layout
/// (`tidegraph.graph.yml`, vertex/edge `property_groups` YAML metadata, and Snappy-compressed chunked Parquet files).
pub fn export_graph_graphar(graph: &CsrGraph, root_dir: &Path, chunk_nodes: usize) -> Result<()> {
    graph.validate_persisted_fields()?;
    if chunk_nodes == 0 {
        return Err(Error::InvalidArgument("chunk_nodes must be >= 1".into()));
    }

    let output = OutputStage::new(root_dir)?;
    let root_dir = output.path();
    properties::write(
        &root_dir.join(properties::NODES),
        graph.node_properties.as_ref(),
    )?;
    properties::write(
        &root_dir.join(properties::EDGES),
        graph.edge_properties.as_ref(),
    )?;
    if let Some(types) = graph.node_types.as_deref() {
        let vertex = root_dir.join("vertex/node");
        fs::create_dir_all(&vertex)?;
        let mut writer = BufWriter::new(File::create_new(vertex.join("node_types.bin"))?);
        for value in types {
            writer.write_all(&value.to_le_bytes())?;
        }
        writer.flush()?;
    }
    let mut sink = snapshot::Rechunk::new(
        root_dir,
        graph.num_nodes,
        chunk_nodes,
        graph.edge_types.is_some(),
        graph.edge_seq_ids.is_some(),
        graph.timestamps_ms.is_some(),
    )?;
    sink.resident(graph)?;
    sink.finish()?;

    GraphArMetadata {
        total_nodes: graph.num_nodes,
        counts: graph.edge_counts(),
        chunk_nodes,
        directed: graph.directed,
        max_degree: graph.max_degree,
        temporal: graph.timestamps_ms.is_some(),
        edge_types: graph.edge_types.is_some(),
        edge_seq_ids: graph.edge_seq_ids.is_some(),
    }
    .write(root_dir, graph.node_names.as_deref())?;

    output.publish(&crate::CancellationToken::default())?;
    Ok(())
}

impl StreamingGraphArWriter {
    /// Initialize a new GraphAr directory for incremental chunk-by-chunk writing.
    pub fn new(root_dir: &Path, total_nodes: usize, chunk_nodes: usize) -> Result<Self> {
        if chunk_nodes == 0 {
            return Err(Error::InvalidArgument("chunk_nodes must be >= 1".into()));
        }
        let output = OutputStage::new(root_dir)?;
        let root_dir = output.path();
        let vertex_dir = root_dir.join("vertex").join("node");
        let offset_dir = root_dir
            .join("edge")
            .join("node_sim_node")
            .join("ordered_by_source")
            .join("offset");
        let adj_dir = root_dir
            .join("edge")
            .join("node_sim_node")
            .join("ordered_by_source")
            .join("adj_list");
        fs::create_dir_all(&vertex_dir)?;
        fs::create_dir_all(&offset_dir)?;
        fs::create_dir_all(&adj_dir)?;
        fs::write(vertex_dir.join("vertex_count"), total_nodes.to_string())?;

        Ok(Self {
            output,
            encoder: ChunkEncoder::new(offset_dir, adj_dir, total_nodes, chunk_nodes),
            totals: Totals::default(),
            num_chunks_written: 0,
            shared: None,
        })
    }

    /// Write a single completed row-partitioned CSR tile as `chunk{chunk_idx}.parquet` and release it.
    pub fn write_tile(&mut self, chunk_idx: usize, tile: &CsrGraph) -> Result<()> {
        if self.shared.is_some() || chunk_idx != self.num_chunks_written {
            return Err(Error::InvalidArgument(
                "expected consecutive output chunks".into(),
            ));
        }
        let chunk = self.encoder.encode_chunk(chunk_idx, tile, None)?;
        self.totals.merge(&chunk)?;
        self.num_chunks_written += 1;
        Ok(())
    }

    /// Persist external string vertex names to `vertex/node/names.txt`.
    pub fn write_node_names(&self, names: &[String]) -> Result<()> {
        write_labels(
            &self.output.path().join("vertex/node/names.txt"),
            names,
            self.encoder.total_nodes,
        )
    }

    /// Keep the source ID mapping in global row order without a full dictionary.
    pub fn write_catalog_names(
        &self,
        source: &DiskGraphCatalog,
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        if source.num_nodes != self.encoder.total_nodes {
            return Err(Error::InvalidArgument("inconsistent node count".into()));
        }
        if source.has_node_names() {
            let file = File::create_new(self.output.path().join("vertex/node/names.txt"))?;
            let mut out = BufWriter::new(file);
            source.visit_node_names(&mut |name| {
                cancel.check()?;
                write_label(&mut out, name)
            })?;
            out.flush()?;
        }
        Ok(())
    }

    /// TG metadata shares the atomic publication of the enclosing GraphAr directory.
    pub fn write_training_receipt(&self, bytes: &[u8]) -> Result<()> {
        crate::artifact::write_new(&self.output.path().join("tg_training.json"), bytes)
    }

    /// Copy an existing line-delimited `node_names.txt` file into `vertex/node/names.txt` in $O(1)$ RAM.
    pub fn copy_node_names_file(&self, src_names_file: &Path) -> Result<()> {
        if src_names_file.try_exists()? {
            let dst = self
                .output
                .path()
                .join("vertex")
                .join("node")
                .join("names.txt");
            let _ = fs::copy(src_names_file, dst)?;
        }
        Ok(())
    }

    /// Finalize GraphAr YAML metadata + vertex property chunks and mount a `< 1 MB` [`DiskGraphCatalog`].
    pub fn finish_and_scan(self, directed: bool) -> Result<DiskGraphCatalog> {
        self.finish_cancellable(directed, &crate::CancellationToken::default())
    }

    /// Cancellation may abort staged metadata and flushes up to the atomic rename.
    pub fn finish_cancellable(
        self,
        directed: bool,
        cancel: &crate::CancellationToken,
    ) -> Result<DiskGraphCatalog> {
        cancel.check()?;
        if !directed {
            return Err(Error::InvalidArgument(
                "undirected output requires paired choices".into(),
            ));
        }
        self.finish_layout(true, cancel)
    }

    pub(in crate::graphar) fn finish_layout(
        self,
        directed: bool,
        cancel: &crate::CancellationToken,
    ) -> Result<DiskGraphCatalog> {
        cancel.check()?;
        if self.num_chunks_written != self.encoder.total_nodes.div_ceil(self.encoder.chunk_nodes) {
            return Err(Error::InvalidArgument("incomplete Top-K output".into()));
        }
        self.revoke_shared()?;
        GraphArMetadata {
            total_nodes: self.encoder.total_nodes,
            counts: crate::EdgeCounts::from_expanded(
                directed,
                self.totals.edges,
                self.totals.loops,
            )?,
            chunk_nodes: self.encoder.chunk_nodes,
            directed,
            max_degree: self.totals.max_degree,
            temporal: false,
            edge_types: false,
            edge_seq_ids: false,
        }
        .write_cancellable(self.output.path(), None, cancel)?;
        DiskGraphCatalog::scan_graphar(&self.output.publish(cancel)?)
    }
}

impl ChunkEncoder {
    pub(in crate::graphar) fn new(
        offset_dir: PathBuf,
        adj_dir: PathBuf,
        total_nodes: usize,
        chunk_nodes: usize,
    ) -> Self {
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_size(snapshot::GROUP)
            .build();
        let offset_schema = Arc::new(Schema::new(vec![Field::new(
            "offset",
            DataType::Int64,
            false,
        )]));
        let adj_schema = Arc::new(Schema::new(vec![
            Field::new("destination", DataType::UInt32, false),
            Field::new("weight", DataType::Float32, false),
            Field::new("weight_q8", DataType::UInt8, false),
        ]));

        Self {
            offset_dir,
            adj_dir,
            chunk_nodes,
            total_nodes,
            generation: Arc::new(()),
            props,
            offset_schema,
            adj_schema,
        }
    }

    pub(in crate::graphar) fn adjacency_batch(
        &self,
        indices: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<RecordBatch> {
        let chunk_q8: Vec<u8> = weights
            .iter()
            .map(|&w| (w.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok(RecordBatch::try_new(
            Arc::clone(&self.adj_schema),
            vec![
                Arc::new(UInt32Array::from(indices)),
                Arc::new(Float32Array::from(weights)),
                Arc::new(UInt8Array::from(chunk_q8)),
            ],
        )?)
    }

    pub(in crate::graphar) fn write_indptr(
        &self,
        chunk_idx: usize,
        indptr: Vec<i64>,
        digest: Option<&mut sha2::Sha256>,
    ) -> Result<()> {
        let offset_batch = RecordBatch::try_new(
            Arc::clone(&self.offset_schema),
            vec![Arc::new(Int64Array::from(indptr))],
        )?;
        let offset_file = ChunkFile::create(&self.offset_dir, chunk_idx, digest)?;
        let mut offset_writer = ArrowWriter::try_new(
            offset_file,
            Arc::clone(&self.offset_schema),
            Some(self.props.clone()),
        )?;
        offset_writer.write(&offset_batch)?;
        offset_writer.close()?;

        Ok(())
    }

    pub(in crate::graphar) fn encode_chunk(
        &self,
        chunk_idx: usize,
        tile: &CsrGraph,
        mut digest: Option<&mut sha2::Sha256>,
    ) -> Result<Totals> {
        let start = chunk_idx
            .checked_mul(self.chunk_nodes)
            .filter(|&start| start < self.total_nodes)
            .ok_or_else(|| Error::InvalidArgument("output tile exceeds total nodes".into()))?;
        if tile.num_nodes != self.chunk_nodes.min(self.total_nodes - start)
            || tile.node_names.is_some()
            || tile.weights.len() != tile.indices.len()
            || tile.indptr.len() != tile.num_nodes + 1
            || tile.indptr.first() != Some(&0)
            || tile.indptr.last().copied() != Some(tile.indices.len() as i64)
            || !tile.indptr.is_sorted()
            || tile.edge_types.is_some()
            || tile.timestamps_ms.is_some()
            || tile.edge_seq_ids.is_some()
            || tile.edge_properties.is_some()
            || tile.node_properties.is_some()
            || tile.node_types.is_some()
            || tile.indices.iter().any(|&v| v as usize >= self.total_nodes)
        {
            return Err(Error::InvalidArgument(
                "expected contiguous weighted output tiles with global destinations".into(),
            ));
        }
        let loops: usize = tile
            .indptr
            .windows(2)
            .enumerate()
            .map(|(i, span)| {
                tile.indices[span[0] as usize..span[1] as usize]
                    .iter()
                    .filter(|&&v| v as usize == start + i)
                    .count()
            })
            .sum();
        self.write_indptr(chunk_idx, tile.indptr.clone(), digest.as_deref_mut())?;
        let adj_batch = self.adjacency_batch(tile.indices.clone(), tile.weights.clone())?;
        let adj_file = ChunkFile::create(&self.adj_dir, chunk_idx, digest)?;
        let mut adj_writer = ArrowWriter::try_new(
            adj_file,
            Arc::clone(&self.adj_schema),
            Some(self.props.clone()),
        )?;
        adj_writer.write(&adj_batch)?;
        adj_writer.close()?;

        Ok(Totals {
            edges: tile.indices.len(),
            loops,
            largest_tile_edges: tile.indices.len(),
            max_degree: tile.max_degree,
        })
    }
}
