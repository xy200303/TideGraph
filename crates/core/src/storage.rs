//! Persistent graph & shard I/O:
//! - SIMD zero-row-allocation CSV/TSV edge & feature parsing (`csv::ByteRecord` + `fast-float2`).
//! - Apache GraphAr chunked Snappy Parquet persistence (`export_graphar` / `import_graphar`).
//! - 64-byte aligned Arrow IPC `mmap` persistence (`export_ipc` / `import_ipc_mmap`).

pub mod training;

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Float32Array, Int64Array, RecordBatch, UInt16Array, UInt32Array, builder::StringBuilder,
};
use arrow_ipc::reader::FileReader as IpcFileReader;
use arrow_ipc::writer::FileWriter as IpcFileWriter;
use arrow_schema::{DataType, Field, Schema};
use memmap2::MmapOptions;

use crate::error::{Error, Result};
use crate::graph::{CsrGraph, DenseVectorSet, EntityTileShard};

/// Save an [`EntityTileShard`] as 64-byte aligned Arrow IPC files for local NVMe `mmap`.
pub fn save_tile_arrow_ipc(shard: EntityTileShard, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let [node_batch, idx_batch] = shard.into_arrow_batches()?;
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

// Arrow IPC needs contiguous buffers. Copy a bounded slice of borrowed
// values at a time, including during hibernation and tile checkpointing.
pub(crate) fn write_batches<W: Write>(
    out: W,
    schema: Schema,
    count: usize,
    mut columns: impl FnMut(std::ops::Range<usize>) -> Vec<arrow_array::ArrayRef>,
) -> Result<()> {
    const BATCH: usize = 32_768;
    let schema = Arc::new(schema);
    let mut writer = IpcFileWriter::try_new(out, &schema)?;
    if count == 0 {
        writer.write(&RecordBatch::new_empty(schema.clone()))?;
    }
    for start in (0..count).step_by(BATCH) {
        let end = count.min(start.saturating_add(BATCH));
        writer.write(&RecordBatch::try_new(schema.clone(), columns(start..end))?)?;
    }
    writer.finish()?;
    Ok(())
}

/// Write only the two Arrow IPC topology streams. Durable tile publishers
/// supply exclusive files in their private staging directory. Full exporters
/// write the optional aligned attribute columns separately.
pub fn write_topology_ipc<W: Write>(
    graph: &CsrGraph,
    mut open: impl FnMut(&str) -> std::io::Result<W>,
) -> Result<()> {
    graph.validate_persisted_fields()?;
    let meta = graph.edge_counts().ipc_metadata(graph.directed);

    write_batches(
        open("indptr.arrow")?,
        Schema::new(vec![Field::new("indptr", DataType::Int64, false)]).with_metadata(meta),
        graph.indptr.len(),
        |part| vec![Arc::new(Int64Array::from(graph.indptr[part].to_vec()))],
    )?;
    write_batches(
        open("edges.arrow")?,
        Schema::new(vec![
            Field::new("indices", DataType::UInt32, false),
            Field::new("weights", DataType::Float32, false),
        ]),
        graph.indices.len(),
        |part| {
            vec![
                Arc::new(UInt32Array::from(graph.indices[part.clone()].to_vec())),
                Arc::new(Float32Array::from(graph.weights[part].to_vec())),
            ]
        },
    )
}

pub(crate) const NAME_BATCH_BYTES: usize = 256 << 10;
pub(crate) const NAME_BATCH_ROWS: usize = 8192;

pub(crate) fn write_ipc_names(
    dir: &Path,
    nodes: usize,
    visit: impl FnOnce(&mut dyn FnMut(&str) -> Result<()>) -> Result<()>,
) -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("name", DataType::Utf8, false)]));
    let mut file = IpcFileWriter::try_new(File::create_new(dir.join("names.arrow"))?, &schema)?;
    let mut names = StringBuilder::with_capacity(NAME_BATCH_ROWS, NAME_BATCH_BYTES);
    let (mut total, mut count, mut payload) = (0usize, 0, 0usize);
    visit(&mut |s| {
        if total >= nodes || s.len() > i32::MAX as usize {
            return Err(Error::InvalidArgument(
                "invalid IPC label count or size".into(),
            ));
        }
        if count != 0
            && (count == NAME_BATCH_ROWS || payload.saturating_add(s.len()) > NAME_BATCH_BYTES)
        {
            file.write(&RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(names.finish())],
            )?)?;
            count = 0;
            payload = 0;
        }
        names.append_value(s);
        count += 1;
        total += 1;
        payload += s.len();
        Ok(())
    })?;
    if total != nodes {
        return Err(Error::InvalidArgument("missing IPC labels".into()));
    }
    file.write(&RecordBatch::try_new(
        schema,
        vec![Arc::new(names.finish())],
    )?)?;
    file.finish()?;
    Ok(())
}

pub(crate) fn ipc_files(
    names: bool,
    node_types: bool,
    timestamps: bool,
    edge_types: bool,
    seq: bool,
) -> [(&'static str, bool); 7] {
    [
        ("edges.arrow", true),
        ("names.arrow", names),
        ("node_types.arrow", node_types),
        ("timestamps.arrow", timestamps),
        ("edge_types.arrow", edge_types),
        ("edge_seq_ids.arrow", seq),
        ("indptr.arrow", true),
    ]
}

/// Export immutable IPC columns to a new prefix, installing the index last.
pub fn export_graph_ipc(graph: &CsrGraph, path: &Path) -> Result<()> {
    use crate::artifact::FileStage;
    graph.require_scalar_ipc()?;
    let files = ipc_files(
        graph.node_names.is_some(),
        graph.node_types.is_some(),
        graph.timestamps_ms.is_some(),
        graph.edge_types.is_some(),
        graph.edge_seq_ids.is_some(),
    );
    FileStage::preflight(path, &files)?;
    let stage = FileStage::new(path)?;
    let dir = stage.path();
    write_topology_ipc(graph, |suffix| File::create_new(dir.join(suffix)))?;

    if let Some(names) = &graph.node_names {
        write_ipc_names(dir, graph.num_nodes, |push| {
            for name in names {
                push(name)?;
            }
            Ok(())
        })?;
    }
    for (file, field, column) in [
        (
            "timestamps.arrow",
            "timestamp_ms",
            graph.timestamps_ms.as_deref(),
        ),
        (
            "edge_seq_ids.arrow",
            "edge_seq_id",
            graph.edge_seq_ids.as_deref(),
        ),
    ] {
        if let Some(values) = column {
            write_batches(
                File::create_new(dir.join(file))?,
                Schema::new(vec![Field::new(field, DataType::Int64, false)]),
                values.len(),
                |part| vec![Arc::new(Int64Array::from(values[part].to_vec()))],
            )?;
        }
    }
    for (file, field, column) in [
        ("node_types.arrow", "node_type", graph.node_types.as_deref()),
        ("edge_types.arrow", "edge_type", graph.edge_types.as_deref()),
    ] {
        if let Some(values) = column {
            write_batches(
                File::create_new(dir.join(file))?,
                Schema::new(vec![Field::new(field, DataType::UInt16, false)]),
                values.len(),
                |part| vec![Arc::new(UInt16Array::from(values[part].to_vec()))],
            )?;
        }
    }

    stage.publish(&files)
}

/// Import an existing [`CsrGraph`] from 64-byte aligned Arrow IPC files via OS `mmap`.
pub(crate) fn import_graph_ipc_mmap(path: &Path) -> Result<CsrGraph> {
    crate::DiskGraphCatalog::scan_ipc(path, 65_536)?.materialize_in_memory()
}

pub use crate::catalog::export_graph_csv;

// ============================================================================
// 2. LOAD RAW FEATURE SETS & DENSE VECTORS
// ============================================================================

/// Load and L2-normalize an in-memory dense embedding matrix (`num_nodes x dim`) for `build_cosine_knn`.
pub fn load_vectors(
    flat_data: &[f32],
    dim: usize,
    node_names: Option<Vec<String>>,
) -> Result<DenseVectorSet> {
    DenseVectorSet::from_flat_f32(flat_data, dim, node_names)
}
