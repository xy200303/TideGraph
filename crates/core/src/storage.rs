//! Persistent graph & shard I/O:
//! - SIMD zero-row-allocation CSV/TSV edge & feature parsing (`csv::ByteRecord` + `fast-float2`).
//! - Apache GraphAr chunked Snappy Parquet persistence (`export_graphar` / `import_graphar`).
//! - 64-byte aligned Arrow IPC `mmap` persistence (`export_ipc` / `import_ipc_mmap`).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, Float32Array, Int64Array, ListArray, RecordBatch, StringArray, UInt8Array, UInt16Array,
    UInt32Array,
};
use arrow_ipc::reader::FileReader as IpcFileReader;
use arrow_ipc::writer::FileWriter as IpcFileWriter;
use arrow_schema::{DataType, Field, Schema};
use memmap2::MmapOptions;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::encoder::encode_features_slice;
use crate::error::{Error, Result};
use crate::graph::{BipartiteFeatureSet, CsrGraph, DenseVectorSet, EntityTileShard};

/// Save an [`EntityTileShard`] as 64-byte aligned Arrow IPC files for local NVMe `mmap`.
pub fn save_tile_arrow_ipc(shard: &EntityTileShard, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let [node_batch, idx_batch] = shard.clone().into_arrow_batches()?;
    let node_path = path.with_extension("nodes.arrow");
    let idx_path = path.with_extension("indices.arrow");

    {
        let file = File::create(&node_path)?;
        let mut writer = IpcFileWriter::try_new(file, node_batch.schema_ref())?;
        writer.write(&node_batch)?;
        writer.finish()?;
    }
    {
        let file = File::create(&idx_path)?;
        let mut writer = IpcFileWriter::try_new(file, idx_batch.schema_ref())?;
        writer.write(&idx_batch)?;
        writer.finish()?;
    }
    Ok(())
}

/// Load an [`EntityTileShard`] via OS memory mapping (`mmap`) from Arrow IPC files.
pub fn load_tile_arrow_ipc_mmap(path: &Path) -> Result<EntityTileShard> {
    let node_path = path.with_extension("nodes.arrow");
    let idx_path = path.with_extension("indices.arrow");

    let node_file = File::open(&node_path)?;
    // SAFETY: Read-only memory mapping over an immutable local Arrow IPC shard file.
    let node_mmap = unsafe { MmapOptions::new().map(&node_file)? };
    let mut node_reader = IpcFileReader::try_new(std::io::Cursor::new(&node_mmap[..]), None)?;
    let node_batch = node_reader
        .next()
        .ok_or_else(|| Error::InvalidArgument("empty node IPC shard".into()))??;

    let idx_file = File::open(&idx_path)?;
    // SAFETY: Read-only memory mapping over an immutable local Arrow IPC shard file.
    let idx_mmap = unsafe { MmapOptions::new().map(&idx_file)? };
    let mut idx_reader = IpcFileReader::try_new(std::io::Cursor::new(&idx_mmap[..]), None)?;
    let idx_batch = idx_reader
        .next()
        .ok_or_else(|| Error::InvalidArgument("empty indices IPC shard".into()))??;

    EntityTileShard::from_arrow_batches(&node_batch, &idx_batch)
}

// ============================================================================
// 1. IMPORT / EXPORT EXISTING GRAPHS
// ============================================================================

/// Import an existing graph from in-memory `(src, dst, weight)` edge tuples.
pub fn import_graph_edges(
    num_nodes_hint: Option<usize>,
    edges: &[(u32, u32, f32)],
    directed: bool,
) -> Result<CsrGraph> {
    CsrGraph::from_edges(num_nodes_hint, edges, directed)
}

/// Import an existing graph directly from pre-built CSR arrays (`indptr`, `indices`, `weights`).
pub fn import_graph_csr(
    num_nodes: usize,
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
) -> Result<CsrGraph> {
    CsrGraph::new(num_nodes, indptr, indices, weights)
}

/// Import an existing graph directly from a CSV/TSV edge list (`src,dst` or `src,dst,weight`)
/// using zero-allocation `csv::ByteRecord` buffer reuse and `fast-float2` parsing.
pub fn import_graph_csv(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    directed: bool,
) -> Result<CsrGraph> {
    let opts = crate::csv_stream::CsvEdgeOpts::new()
        .with_header(has_header)
        .with_delimiter(delimiter)
        .with_directed(directed);
    crate::csv_stream::import_graph_csv_with(path, &opts)
}

/// Export a [`CsrGraph`] as 64-byte aligned Arrow IPC files (`<path>.indptr.arrow`, `<path>.edges.arrow`,
/// and optional `<path>.names.arrow`) for instant `mmap` reloading.
pub fn export_graph_ipc(graph: &CsrGraph, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut meta = std::collections::HashMap::new();
    meta.insert("directed".to_string(), graph.directed.to_string());

    let indptr_schema = Arc::new(
        Schema::new(vec![Field::new("indptr", DataType::Int64, false)]).with_metadata(meta),
    );
    let indptr_batch = RecordBatch::try_new(
        Arc::clone(&indptr_schema),
        vec![Arc::new(Int64Array::from(graph.indptr.clone()))],
    )?;
    {
        let file = File::create(path.with_extension("indptr.arrow"))?;
        let mut writer = IpcFileWriter::try_new(file, &indptr_schema)?;
        writer.write(&indptr_batch)?;
        writer.finish()?;
    }

    let edges_schema = Arc::new(Schema::new(vec![
        Field::new("indices", DataType::UInt32, false),
        Field::new("weights", DataType::Float32, false),
    ]));
    let edges_batch = RecordBatch::try_new(
        Arc::clone(&edges_schema),
        vec![
            Arc::new(UInt32Array::from(graph.indices.clone())),
            Arc::new(Float32Array::from(graph.weights.clone())),
        ],
    )?;
    {
        let file = File::create(path.with_extension("edges.arrow"))?;
        let mut writer = IpcFileWriter::try_new(file, &edges_schema)?;
        writer.write(&edges_batch)?;
        writer.finish()?;
    }

    let names_path = path.with_extension("names.arrow");
    if let Some(ref names) = graph.node_names {
        let names_schema = Arc::new(Schema::new(vec![Field::new("name", DataType::Utf8, false)]));
        let names_batch = RecordBatch::try_new(
            Arc::clone(&names_schema),
            vec![Arc::new(StringArray::from(names.clone()))],
        )?;
        let file = File::create(&names_path)?;
        let mut writer = IpcFileWriter::try_new(file, &names_schema)?;
        writer.write(&names_batch)?;
        writer.finish()?;
    } else if names_path.exists() {
        let _ = fs::remove_file(&names_path);
    }

    let ts_path = path.with_extension("timestamps.arrow");
    if let Some(ref ts) = graph.timestamps_ms {
        let ts_schema = Arc::new(Schema::new(vec![Field::new(
            "timestamp_ms",
            DataType::Int64,
            false,
        )]));
        let ts_batch = RecordBatch::try_new(
            Arc::clone(&ts_schema),
            vec![Arc::new(Int64Array::from(ts.clone()))],
        )?;
        let file = File::create(&ts_path)?;
        let mut writer = IpcFileWriter::try_new(file, &ts_schema)?;
        writer.write(&ts_batch)?;
        writer.finish()?;
    } else if ts_path.exists() {
        let _ = fs::remove_file(&ts_path);
    }

    let nt_path = path.with_extension("node_types.arrow");
    if let Some(ref nt) = graph.node_types {
        let nt_schema = Arc::new(Schema::new(vec![Field::new(
            "node_type",
            DataType::UInt16,
            false,
        )]));
        let nt_batch = RecordBatch::try_new(
            Arc::clone(&nt_schema),
            vec![Arc::new(UInt16Array::from(nt.clone()))],
        )?;
        let file = File::create(&nt_path)?;
        let mut writer = IpcFileWriter::try_new(file, &nt_schema)?;
        writer.write(&nt_batch)?;
        writer.finish()?;
    } else if nt_path.exists() {
        let _ = fs::remove_file(&nt_path);
    }

    let et_path = path.with_extension("edge_types.arrow");
    if let Some(ref et) = graph.edge_types {
        let et_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_type",
            DataType::UInt16,
            false,
        )]));
        let et_batch = RecordBatch::try_new(
            Arc::clone(&et_schema),
            vec![Arc::new(UInt16Array::from(et.clone()))],
        )?;
        let file = File::create(&et_path)?;
        let mut writer = IpcFileWriter::try_new(file, &et_schema)?;
        writer.write(&et_batch)?;
        writer.finish()?;
    } else if et_path.exists() {
        let _ = fs::remove_file(&et_path);
    }

    let seq_path = path.with_extension("edge_seq_ids.arrow");
    if let Some(ref seqs) = graph.edge_seq_ids {
        let seq_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_seq_id",
            DataType::Int64,
            false,
        )]));
        let seq_batch = RecordBatch::try_new(
            Arc::clone(&seq_schema),
            vec![Arc::new(Int64Array::from(seqs.clone()))],
        )?;
        let file = File::create(&seq_path)?;
        let mut writer = IpcFileWriter::try_new(file, &seq_schema)?;
        writer.write(&seq_batch)?;
        writer.finish()?;
    } else if seq_path.exists() {
        let _ = fs::remove_file(&seq_path);
    }

    Ok(())
}

/// Import an existing [`CsrGraph`] from 64-byte aligned Arrow IPC files via OS `mmap`.
pub fn import_graph_ipc_mmap(path: &Path) -> Result<CsrGraph> {
    let indptr_file = File::open(path.with_extension("indptr.arrow"))?;
    // SAFETY: Read-only memory mapping over local immutable Arrow IPC graph buffers.
    let indptr_mmap = unsafe { MmapOptions::new().map(&indptr_file)? };
    let mut indptr_reader = IpcFileReader::try_new(std::io::Cursor::new(&indptr_mmap[..]), None)?;
    let indptr_batch = indptr_reader
        .next()
        .ok_or_else(|| Error::InvalidArgument("empty graph indptr IPC file".into()))??;
    let directed = indptr_batch
        .schema_ref()
        .metadata()
        .get("directed")
        .map(|s| s != "false")
        .unwrap_or(true);
    let indptr_col = indptr_batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| Error::InvalidArgument("expected Int64 indptr column".into()))?;
    let indptr = indptr_col.values().to_vec();
    if indptr.is_empty() {
        return Err(Error::InvalidArgument(
            "indptr IPC column must contain at least 1 element".into(),
        ));
    }
    let num_nodes = indptr.len() - 1;

    let edges_file = File::open(path.with_extension("edges.arrow"))?;
    // SAFETY: Read-only memory mapping over local immutable Arrow IPC graph buffers.
    let edges_mmap = unsafe { MmapOptions::new().map(&edges_file)? };
    let mut edges_reader = IpcFileReader::try_new(std::io::Cursor::new(&edges_mmap[..]), None)?;
    let mut all_indices: Vec<u32> = Vec::new();
    let mut all_weights: Vec<f32> = Vec::new();
    let mut saw_edges_batch = false;
    for batch_res in &mut edges_reader {
        saw_edges_batch = true;
        let edges_batch = batch_res?;
        let indices_col = edges_batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| Error::InvalidArgument("expected UInt32 indices column".into()))?;
        let weights_col = edges_batch
            .column(1)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| Error::InvalidArgument("expected Float32 weights column".into()))?;
        all_indices.extend_from_slice(indices_col.values());
        all_weights.extend_from_slice(weights_col.values());
    }
    if !saw_edges_batch {
        return Err(Error::InvalidArgument("empty graph edges IPC file".into()));
    }

    let mut graph =
        CsrGraph::new_with_direction(num_nodes, indptr, all_indices, all_weights, directed)?;

    let names_path = path.with_extension("names.arrow");
    if names_path.exists() {
        let names_file = File::open(&names_path)?;
        // SAFETY: Read-only memory mapping over local immutable Arrow IPC node name table.
        let names_mmap = unsafe { MmapOptions::new().map(&names_file)? };
        let mut names_reader = IpcFileReader::try_new(std::io::Cursor::new(&names_mmap[..]), None)?;
        let mut names = Vec::with_capacity(num_nodes);
        for batch_res in &mut names_reader {
            let names_batch = batch_res?;
            let names_col = names_batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| Error::InvalidArgument("expected Utf8 node name column".into()))?;
            for i in 0..names_col.len() {
                names.push(names_col.value(i).to_string());
            }
        }
        if !names.is_empty() || num_nodes == 0 {
            graph = graph.with_node_names(Some(names))?;
        }
    }

    let ts_path = path.with_extension("timestamps.arrow");
    if ts_path.exists() {
        let ts_file = File::open(&ts_path)?;
        // SAFETY: Read-only memory mapping over local immutable Arrow IPC edge timestamp table.
        let ts_mmap = unsafe { MmapOptions::new().map(&ts_file)? };
        let mut ts_reader = IpcFileReader::try_new(std::io::Cursor::new(&ts_mmap[..]), None)?;
        let mut all_ts: Vec<i64> = Vec::new();
        let mut saw_ts_batch = false;
        for batch_res in &mut ts_reader {
            saw_ts_batch = true;
            let ts_batch = batch_res?;
            let ts_col = ts_batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| {
                    Error::InvalidArgument("expected Int64 timestamp_ms column".into())
                })?;
            all_ts.extend_from_slice(ts_col.values());
        }
        if saw_ts_batch {
            graph = graph.with_timestamps_ms(Some(all_ts))?;
        }
    }

    let nt_path = path.with_extension("node_types.arrow");
    if nt_path.exists() {
        let nt_file = File::open(&nt_path)?;
        // SAFETY: Read-only memory mapping over local immutable Arrow IPC vertex type table.
        let nt_mmap = unsafe { MmapOptions::new().map(&nt_file)? };
        let mut nt_reader = IpcFileReader::try_new(std::io::Cursor::new(&nt_mmap[..]), None)?;
        let mut all_nt: Vec<u16> = Vec::with_capacity(num_nodes);
        let mut saw_nt = false;
        for batch_res in &mut nt_reader {
            saw_nt = true;
            let b = batch_res?;
            let col = b
                .column(0)
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| Error::InvalidArgument("expected UInt16 node_type column".into()))?;
            all_nt.extend_from_slice(col.values());
        }
        if saw_nt {
            graph = graph.with_node_types(Some(all_nt))?;
        }
    }

    let et_path = path.with_extension("edge_types.arrow");
    if et_path.exists() {
        let et_file = File::open(&et_path)?;
        // SAFETY: Read-only memory mapping over local immutable Arrow IPC edge type table.
        let et_mmap = unsafe { MmapOptions::new().map(&et_file)? };
        let mut et_reader = IpcFileReader::try_new(std::io::Cursor::new(&et_mmap[..]), None)?;
        let mut all_et: Vec<u16> = Vec::new();
        let mut saw_et = false;
        for batch_res in &mut et_reader {
            saw_et = true;
            let b = batch_res?;
            let col = b
                .column(0)
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| Error::InvalidArgument("expected UInt16 edge_type column".into()))?;
            all_et.extend_from_slice(col.values());
        }
        if saw_et {
            graph = graph.with_edge_types(Some(all_et))?;
        }
    }

    let seq_path = path.with_extension("edge_seq_ids.arrow");
    if seq_path.exists() {
        let seq_file = File::open(&seq_path)?;
        // SAFETY: Read-only memory mapping over local immutable Arrow IPC edge seq_id table.
        let seq_mmap = unsafe { MmapOptions::new().map(&seq_file)? };
        let mut seq_reader = IpcFileReader::try_new(std::io::Cursor::new(&seq_mmap[..]), None)?;
        let mut all_seq: Vec<i64> = Vec::new();
        let mut saw_seq = false;
        for batch_res in &mut seq_reader {
            saw_seq = true;
            let b = batch_res?;
            let col = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| {
                    Error::InvalidArgument("expected Int64 edge_seq_id column".into())
                })?;
            all_seq.extend_from_slice(col.values());
        }
        if saw_seq {
            graph = graph.with_edge_seq_ids(Some(all_seq))?;
        }
    }

    Ok(graph)
}

/// Write standard Apache GraphAr `gar/v1` YAML descriptors (`tidegraph.graph.yml`, `node.vertex.yml`,
/// `node_sim_node.edge.yml`), `vertex/node/vertex_count`, and chunked `vertex/node/id/chunk*.parquet`
/// primary-key property tables so external Apache GraphAr / GraphScope readers can ingest the directory directly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_standard_graphar_metadata_and_vertices(
    root_dir: &Path,
    total_nodes: usize,
    total_edges: usize,
    chunk_nodes: usize,
    num_chunks: usize,
    directed: bool,
    max_degree: u32,
    node_names_opt: Option<&[String]>,
) -> Result<()> {
    let vertex_dir = root_dir.join("vertex").join("node");
    let vertex_id_dir = vertex_dir.join("id");
    fs::create_dir_all(&vertex_id_dir)?;

    let graph_yml = format!(
        "name: tidegraph\nvertices:\n  - node.vertex.yml\nedges:\n  - node_sim_node.edge.yml\nversion: gar/v1\nvertex_num: {}\nedge_num: {}\nchunk_nodes: {}\nnum_chunks: {}\ndirected: {}\nmax_degree: {}\n",
        total_nodes, total_edges, chunk_nodes, num_chunks, directed, max_degree
    );
    fs::write(root_dir.join("tidegraph.graph.yml"), graph_yml)?;

    let disk_names_file = vertex_dir.join("names.txt");
    let loaded_disk_names: Option<Vec<String>> =
        if node_names_opt.is_none() && disk_names_file.exists() {
            fs::read_to_string(&disk_names_file)
                .ok()
                .map(|txt| txt.lines().map(str::to_owned).collect::<Vec<_>>())
                .filter(|v| v.len() == total_nodes)
        } else {
            None
        };
    let resolved_names = node_names_opt.or(loaded_disk_names.as_deref());

    let extra_name_prop = if resolved_names.is_some() {
        "        - name: name\n          data_type: string\n          is_primary: false\n          is_nullable: false\n"
    } else {
        ""
    };
    let vertex_yml = format!(
        "type: node\nchunk_size: {}\nprefix: vertex/node/\nproperty_groups:\n  - prefix: id/\n    file_type: parquet\n    properties:\n      - name: id\n        data_type: int64\n        is_primary: true\n        is_nullable: false\n{}version: gar/v1\n",
        chunk_nodes, extra_name_prop
    );
    fs::write(root_dir.join("node.vertex.yml"), vertex_yml)?;

    let edge_yml = format!(
        "src_type: node\nedge_type: sim\ndst_type: node\nchunk_size: {}\nsrc_chunk_size: {}\ndst_chunk_size: {}\ndirected: {}\nprefix: edge/node_sim_node/\nadj_lists:\n  - ordered: true\n    aligned_by: src\n    prefix: ordered_by_source/\n    file_type: parquet\n    property_groups:\n      - prefix: adj_list/\n        file_type: parquet\n        properties:\n          - name: weight\n            data_type: float\n            is_primary: false\n            is_nullable: false\nversion: gar/v1\n",
        chunk_nodes.saturating_mul(32),
        chunk_nodes,
        chunk_nodes,
        directed
    );
    fs::write(root_dir.join("node_sim_node.edge.yml"), edge_yml)?;

    fs::write(vertex_dir.join("vertex_count"), total_nodes.to_string())?;
    if let Some(names) = node_names_opt {
        let mut nw = BufWriter::new(File::create(&disk_names_file)?);
        for name in names {
            writeln!(nw, "{}", name)?;
        }
        nw.flush()?;
    }

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let v_schema = if resolved_names.is_some() {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]))
    } else {
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
    };

    for chunk_idx in 0..num_chunks {
        let start_node = chunk_idx * chunk_nodes;
        let end_node = ((chunk_idx + 1) * chunk_nodes).min(total_nodes);
        let ids: Vec<i64> = (start_node..end_node).map(|x| x as i64).collect();
        let cols: Vec<Arc<dyn Array>> = if let Some(names) = resolved_names {
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(names[start_node..end_node].to_vec())),
            ]
        } else {
            vec![Arc::new(Int64Array::from(ids))]
        };
        let batch = RecordBatch::try_new(Arc::clone(&v_schema), cols)?;
        let v_file = File::create(vertex_id_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut v_writer =
            ArrowWriter::try_new(v_file, Arc::clone(&v_schema), Some(props.clone()))?;
        v_writer.write(&batch)?;
        v_writer.close()?;
    }

    Ok(())
}

/// Export a [`CsrGraph`] following the Apache GraphAr directory layout
/// (`tidegraph.graph.yml`, vertex/edge `property_groups` YAML metadata, and Snappy-compressed chunked Parquet files).
pub fn export_graph_graphar(graph: &CsrGraph, root_dir: &Path, chunk_nodes: usize) -> Result<()> {
    if chunk_nodes == 0 {
        return Err(Error::InvalidArgument("chunk_nodes must be >= 1".into()));
    }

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

    fs::create_dir_all(&offset_dir)?;
    fs::create_dir_all(&adj_dir)?;

    let num_chunks = if graph.num_nodes == 0 {
        0
    } else {
        graph.num_nodes.div_ceil(chunk_nodes)
    };

    write_standard_graphar_metadata_and_vertices(
        root_dir,
        graph.num_nodes,
        graph.num_edges(),
        chunk_nodes,
        num_chunks,
        graph.directed,
        graph.max_degree,
        graph.node_names.as_deref(),
    )?;

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();

    let offset_schema = Arc::new(Schema::new(vec![Field::new(
        "offset",
        DataType::Int64,
        false,
    )]));
    let has_edge_types = graph.edge_types.is_some();
    let has_edge_seqs = graph.edge_seq_ids.is_some();
    let mut adj_fields = vec![
        Field::new("destination", DataType::UInt32, false),
        Field::new("weight", DataType::Float32, false),
        Field::new("weight_q8", DataType::UInt8, false),
    ];
    if has_edge_types {
        adj_fields.push(Field::new("edge_type", DataType::UInt16, false));
    }
    if has_edge_seqs {
        adj_fields.push(Field::new("edge_seq_id", DataType::Int64, false));
    }
    let adj_schema = Arc::new(Schema::new(adj_fields));

    if let Some(ref nt) = graph.node_types {
        let mut raw_nt = Vec::with_capacity(nt.len() * 2);
        for &t in nt {
            raw_nt.extend_from_slice(&t.to_le_bytes());
        }
        fs::write(
            root_dir.join("vertex").join("node").join("node_types.bin"),
            raw_nt,
        )?;
    }

    for chunk_idx in 0..num_chunks {
        let start_node = chunk_idx * chunk_nodes;
        let end_node = ((chunk_idx + 1) * chunk_nodes).min(graph.num_nodes);
        let base_edge = graph.indptr[start_node];
        let end_edge = graph.indptr[end_node];

        let mut local_offsets = Vec::with_capacity(end_node - start_node + 1);
        for &ptr in &graph.indptr[start_node..=end_node] {
            local_offsets.push(ptr - base_edge);
        }
        let offset_batch = RecordBatch::try_new(
            Arc::clone(&offset_schema),
            vec![Arc::new(Int64Array::from(local_offsets))],
        )?;
        let offset_file = File::create(offset_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut offset_writer =
            ArrowWriter::try_new(offset_file, Arc::clone(&offset_schema), Some(props.clone()))?;
        offset_writer.write(&offset_batch)?;
        offset_writer.close()?;

        let edge_range = (base_edge as usize)..(end_edge as usize);
        let chunk_dst = &graph.indices[edge_range.clone()];
        let chunk_w = &graph.weights[edge_range.clone()];
        let chunk_q8: Vec<u8> = chunk_w
            .iter()
            .map(|&w| (w.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();

        let mut cols: Vec<Arc<dyn Array>> = vec![
            Arc::new(UInt32Array::from(chunk_dst.to_vec())),
            Arc::new(Float32Array::from(chunk_w.to_vec())),
            Arc::new(UInt8Array::from(chunk_q8)),
        ];
        if let Some(ref et) = graph.edge_types {
            cols.push(Arc::new(UInt16Array::from(et[edge_range.clone()].to_vec())));
        }
        if let Some(ref seqs) = graph.edge_seq_ids {
            cols.push(Arc::new(Int64Array::from(seqs[edge_range].to_vec())));
        }
        let adj_batch = RecordBatch::try_new(Arc::clone(&adj_schema), cols)?;
        let adj_file = File::create(adj_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut adj_writer =
            ArrowWriter::try_new(adj_file, Arc::clone(&adj_schema), Some(props.clone()))?;
        adj_writer.write(&adj_batch)?;
        adj_writer.close()?;
    }

    Ok(())
}

/// Import an existing [`CsrGraph`] into memory from an Apache GraphAr directory.
pub fn import_graph_graphar(root_dir: &Path) -> Result<CsrGraph> {
    crate::catalog::DiskGraphCatalog::scan_graphar(root_dir)?.materialize_in_memory()
}

/// Export at most `max_edges` highest-weight edges of [`CsrGraph`] to a human-readable CSV file.
pub fn export_graph_csv(
    graph: &CsrGraph,
    node_names: Option<&[String]>,
    path: &Path,
    max_edges: usize,
) -> Result<()> {
    let resolved_names = node_names.or(graph.node_names.as_deref());
    let mut top_edges: Vec<(u32, u32, f32)> =
        Vec::with_capacity(graph.num_edges().min(max_edges.saturating_mul(2).max(1024)));
    for src in 0..graph.num_nodes {
        let s = graph.indptr[src] as usize;
        let e = graph.indptr[src + 1] as usize;
        for pos in s..e {
            top_edges.push((src as u32, graph.indices[pos], graph.weights[pos]));
        }
    }
    top_edges.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
    top_edges.truncate(max_edges);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "source,destination,weight")?;
    for (src, dst, w) in top_edges {
        if let Some(names) = resolved_names {
            let s_name = names
                .get(src as usize)
                .map(String::as_str)
                .unwrap_or("unknown");
            let d_name = names
                .get(dst as usize)
                .map(String::as_str)
                .unwrap_or("unknown");
            writeln!(writer, "{},{},{:.6}", s_name, d_name, w)?;
        } else {
            writeln!(writer, "{},{},{:.6}", src, dst, w)?;
        }
    }
    writer.flush()?;
    Ok(())
}

// ============================================================================
// 2. LOAD RAW FEATURE SETS & DENSE VECTORS
// ============================================================================

/// Load sparse node-feature sets from a Parquet file containing a string ID column
/// and a `List<Utf8>` feature column, encoding them into rarity-ascending order.
pub fn load_features_parquet(
    path: &Path,
    node_col: &str,
    features_col: &str,
    weighted_idf: bool,
) -> Result<BipartiteFeatureSet> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut node_names = Vec::new();
    let mut raw_sets = Vec::new();

    for maybe_batch in reader {
        let batch = maybe_batch?;
        let id_array = batch
            .column_by_name(node_col)
            .ok_or_else(|| Error::InvalidArgument(format!("missing node column '{}'", node_col)))?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                Error::InvalidArgument(format!("column '{}' must be Utf8 StringArray", node_col))
            })?;

        let list_array = batch
            .column_by_name(features_col)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("missing features column '{}'", features_col))
            })?
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| {
                Error::InvalidArgument(format!("column '{}' must be List<Utf8>", features_col))
            })?;

        for row_idx in 0..batch.num_rows() {
            node_names.push(id_array.value(row_idx).to_string());
            if list_array.is_null(row_idx) {
                raw_sets.push(Vec::new());
            } else {
                let values = list_array.value(row_idx);
                let str_vals = values
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| {
                        Error::InvalidArgument("list inner values must be Utf8".into())
                    })?;
                let mut features = Vec::with_capacity(str_vals.len());
                for j in 0..str_vals.len() {
                    if !str_vals.is_null(j) {
                        features.push(str_vals.value(j).to_string());
                    }
                }
                raw_sets.push(features);
            }
        }
    }

    encode_features_slice(&node_names, &raw_sets, weighted_idf)
}

/// Load sparse node-feature sets from a 2-column CSV file (`node_id,feat1|feat2|feat3`)
/// via zero-allocation `csv::ByteRecord` buffer reuse.
pub fn load_features_csv(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    item_sep: char,
    weighted_idf: bool,
) -> Result<BipartiteFeatureSet> {
    let opts = crate::csv_stream::CsvFeatureOpts::new()
        .with_header(has_header)
        .with_delimiter(delimiter)
        .with_item_sep(item_sep)
        .with_weighted_idf(weighted_idf);
    crate::csv_stream::load_features_csv_with(path, &opts)
}

/// Load and L2-normalize an in-memory dense embedding matrix (`num_nodes x dim`) for `build_cosine_knn`.
pub fn load_vectors(
    flat_data: &[f32],
    dim: usize,
    node_names: Option<Vec<String>>,
) -> Result<DenseVectorSet> {
    DenseVectorSet::from_flat_f32(flat_data, dim, node_names)
}
