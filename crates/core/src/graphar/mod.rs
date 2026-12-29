//! Publish immutable GraphAr snapshots. Vertex properties use at most one
//! chunk plus a reusable line buffer when names come from a disk-backed input.
mod pairs;
mod partition;
pub(crate) mod snapshot;
pub use pairs::PairBuckets;
use partition::{ChunkFile, Totals};
pub use partition::{GraphArPartition, PartitionReceipt, SealedPartition, SharedOutput};
pub(crate) mod properties;
use arrow_array::builder::StringBuilder;
use arrow_array::{
    Array, Float32Array, Int64Array, RecordBatch, UInt8Array, UInt16Array, UInt32Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::artifact::OutputStage;
use crate::{CsrGraph, DiskGraphCatalog, Error, Result};

fn validate_label(name: &str) -> Result<()> {
    if name.contains(['\r', '\n']) {
        return Err(Error::InvalidArgument(
            "node names cannot contain line breaks in this layout".into(),
        ));
    }
    Ok(())
}

pub(crate) fn write_label(out: &mut impl Write, name: &str) -> Result<()> {
    validate_label(name)?;
    writeln!(out, "{name}")?;
    Ok(())
}

pub(crate) fn visit_labels(
    mut reader: impl BufRead,
    total_nodes: usize,
    mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    // A catalog mount needs just the current key. The buffer grows to the
    // longest label and is reused for the rest of the stream.
    let mut line = String::new();
    let mut count = 0;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if count == total_nodes {
            return Err(Error::InvalidArgument("excess node names".into()));
        }
        let name = match line.strip_suffix('\n') {
            Some(label) => label.strip_suffix('\r').unwrap_or(label),
            None => &line,
        };
        validate_label(name)?;
        visit(name)?;
        count += 1;
    }
    if count != total_nodes {
        return Err(Error::InvalidArgument("missing node name".into()));
    }
    Ok(())
}

pub(crate) fn read_labels(reader: impl BufRead, total_nodes: usize) -> Result<Vec<String>> {
    let mut labels = Vec::with_capacity(total_nodes);
    visit_labels(reader, total_nodes, |label| {
        labels.push(label.to_owned());
        Ok(())
    })?;
    Ok(labels)
}

pub(crate) fn read_optional_labels(path: &Path, total_nodes: usize) -> Result<Option<Vec<String>>> {
    if !path.try_exists()? {
        return Ok(None);
    }
    read_labels(BufReader::new(File::open(path)?), total_nodes).map(Some)
}

pub(crate) fn read_types(bytes: &[u8], total_nodes: usize) -> Result<Vec<u16>> {
    let (pairs, tail) = bytes.as_chunks::<2>();
    if !tail.is_empty() || pairs.len() != total_nodes {
        return Err(Error::InvalidArgument(
            "invalid node type column length".into(),
        ));
    }
    Ok(pairs.iter().copied().map(u16::from_le_bytes).collect())
}

fn write_labels(path: &Path, names: &[String], total_nodes: usize) -> Result<()> {
    if names.len() != total_nodes {
        return Err(Error::InvalidArgument(
            "node names do not match vertex count".into(),
        ));
    }
    let mut writer = BufWriter::with_capacity(64 * 1024, File::create(path)?);
    for name in names {
        write_label(&mut writer, name)?;
    }
    writer.flush()?;
    Ok(())
}

pub(crate) struct GraphArMetadata {
    pub total_nodes: usize,
    pub counts: crate::EdgeCounts,
    pub chunk_nodes: usize,
    pub directed: bool,
    pub max_degree: u32,
    pub temporal: bool,
    pub edge_types: bool,
    pub edge_seq_ids: bool,
}

impl GraphArMetadata {
    pub(crate) fn write(self, root_dir: &Path, node_names_opt: Option<&[String]>) -> Result<()> {
        self.write_cancellable(
            root_dir,
            node_names_opt,
            &crate::CancellationToken::default(),
        )
    }

    fn write_cancellable(
        self,
        root_dir: &Path,
        node_names_opt: Option<&[String]>,
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        let Self {
            total_nodes,
            counts,
            chunk_nodes,
            directed,
            max_degree,
            temporal,
            edge_types,
            edge_seq_ids,
        } = self;
        let num_chunks = total_nodes.div_ceil(chunk_nodes);
        let vertex_dir = root_dir.join("vertex").join("node");
        let vertex_id_dir = vertex_dir.join("id");
        fs::create_dir_all(&vertex_id_dir)?;

        let has_names = node_names_opt.is_some() || vertex_dir.join("names.txt").try_exists()?;
        let node_types = vertex_dir.join("node_types.bin").try_exists()?;
        let node_properties_bytes = properties::size(&root_dir.join(properties::NODES))?;
        let edge_properties_bytes = properties::size(&root_dir.join(properties::EDGES))?;
        let graph_yml = format!(
            "name: tidegraph\nvertices:\n  - node.vertex.yml\nedges:\n  - node_sim_node.edge.yml\nversion: gar/v1\nvertex_num: {}\nedge_num: {}\nchunk_nodes: {}\nnum_chunks: {}\ndirected: {}\nmax_degree: {}\ntimestamps_ms: {}\nnode_names: {has_names}\nnode_types: {node_types}\nedge_types: {edge_types}\nedge_seq_ids: {edge_seq_ids}\nnode_properties_bytes: {node_properties_bytes}\nedge_properties_bytes: {edge_properties_bytes}\ntg_layout: expanded-csr-v1\nlogical_edges: {}\nself_loops: {}\n",
            total_nodes,
            counts.entries,
            chunk_nodes,
            num_chunks,
            directed,
            max_degree,
            temporal,
            counts.logical,
            counts.self_loops
        );

        let disk_names_file = vertex_dir.join("names.txt");
        let mut disk_names = if node_names_opt.is_none() && disk_names_file.try_exists()? {
            Some(BufReader::new(File::open(&disk_names_file)?))
        } else {
            None
        };
        let with_names = disk_names.is_some() || node_names_opt.is_some();
        let mut label = String::new();
        let extra_name_prop = if with_names {
            "        - name: name\n          data_type: string\n          is_primary: false\n          is_nullable: false\n"
        } else {
            ""
        };
        let vertex_yml = format!(
            "type: node\nchunk_size: {}\nprefix: vertex/node/\nproperty_groups:\n  - prefix: id/\n    file_type: parquet\n    properties:\n      - name: id\n        data_type: int64\n        is_primary: true\n        is_nullable: false\n{}version: gar/v1\n",
            chunk_nodes, extra_name_prop
        );
        fs::write(root_dir.join("node.vertex.yml"), vertex_yml)?;

        let timestamp_property = if temporal {
            "          - name: timestamp_ms\n            data_type: int64\n            is_primary: false\n            is_nullable: false\n"
        } else {
            ""
        };
        let edge_yml = format!(
            "src_type: node\nedge_type: sim\ndst_type: node\nchunk_size: {}\nsrc_chunk_size: {}\ndst_chunk_size: {}\ndirected: {}\nprefix: edge/node_sim_node/\nadj_lists:\n  - ordered: true\n    aligned_by: src\n    prefix: ordered_by_source/\n    file_type: parquet\n    property_groups:\n      - prefix: adj_list/\n        file_type: parquet\n        properties:\n          - name: weight\n            data_type: float\n            is_primary: false\n            is_nullable: false\n{timestamp_property}version: gar/v1\n",
            chunk_nodes.saturating_mul(32),
            chunk_nodes,
            chunk_nodes,
            directed
        );
        fs::write(root_dir.join("node_sim_node.edge.yml"), edge_yml)?;

        fs::write(vertex_dir.join("vertex_count"), total_nodes.to_string())?;
        if let Some(names) = node_names_opt {
            write_labels(&disk_names_file, names, total_nodes)?;
        }

        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let v_schema = if with_names {
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8, false),
            ]))
        } else {
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
        };

        for chunk_idx in 0..num_chunks {
            cancel.check()?;
            let start_node = chunk_idx * chunk_nodes;
            let end_node = ((chunk_idx + 1) * chunk_nodes).min(total_nodes);
            let ids: Vec<i64> = (start_node..end_node).map(|x| x as i64).collect();
            let mut cols: Vec<Arc<dyn Array>> = vec![Arc::new(Int64Array::from(ids))];
            if with_names {
                let len = end_node - start_node;
                let mut values = StringBuilder::with_capacity(len, len.saturating_mul(8));
                if let Some(names) = node_names_opt {
                    for name in &names[start_node..end_node] {
                        values.append_value(name);
                    }
                } else if let Some(reader) = &mut disk_names {
                    for _ in start_node..end_node {
                        label.clear();
                        if reader.read_line(&mut label)? == 0 {
                            return Err(Error::InvalidArgument("missing node name".into()));
                        }
                        let name = label.strip_suffix('\n').unwrap_or(&label);
                        let name = name.strip_suffix('\r').unwrap_or(name);
                        validate_label(name)?;
                        values.append_value(name);
                    }
                }
                cols.push(Arc::new(values.finish()));
            }
            let batch = RecordBatch::try_new(Arc::clone(&v_schema), cols)?;
            let v_file = File::create(vertex_id_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
            let mut v_writer =
                ArrowWriter::try_new(v_file, Arc::clone(&v_schema), Some(props.clone()))?;
            v_writer.write(&batch)?;
            v_writer.close()?;
        }

        if let Some(reader) = &mut disk_names
            && !reader.fill_buf()?.is_empty()
        {
            return Err(Error::InvalidArgument("excess node names".into()));
        }
        fs::write(root_dir.join("tidegraph.graph.yml"), graph_yml)?;
        Ok(())
    }
}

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

/// Incremental GraphAr directory writer allowing out-of-core `build_jaccard` / `build_minhash`
/// to stream finished anchor CSR tiles straight to disk one by one without holding all output tiles in RAM.
pub struct StreamingGraphArWriter {
    output: OutputStage,
    encoder: ChunkEncoder,
    totals: Totals,
    num_chunks_written: usize,
    shared: Option<SharedOutput>,
}

/// The same encoder runs inside the coordinator or a separately authorized worker.
/// It cannot publish, clean up, or replace the directory.
struct ChunkEncoder {
    offset_dir: PathBuf,
    adj_dir: PathBuf,
    chunk_nodes: usize,
    total_nodes: usize,
    generation: Arc<()>,
    props: WriterProperties,
    offset_schema: Arc<Schema>,
    adj_schema: Arc<Schema>,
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

    fn finish_layout(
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
    fn new(offset_dir: PathBuf, adj_dir: PathBuf, total_nodes: usize, chunk_nodes: usize) -> Self {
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

    fn adjacency_batch(&self, indices: Vec<u32>, weights: Vec<f32>) -> Result<RecordBatch> {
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

    fn write_indptr(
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

    fn encode_chunk(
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
