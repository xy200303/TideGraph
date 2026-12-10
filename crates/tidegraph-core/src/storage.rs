//! Persistent graph & shard I/O: Apache GraphAr (chunked Parquet), Arrow IPC `mmap`, and CSV summary export.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use ahash::AHashMap;

use arrow_array::{
    Array, Float32Array, Int64Array, ListArray, RecordBatch, StringArray, UInt32Array, UInt8Array,
};
use arrow_ipc::reader::FileReader as IpcFileReader;
use arrow_ipc::writer::FileWriter as IpcFileWriter;
use arrow_schema::{DataType, Field, Schema};
use memmap2::MmapOptions;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::encoder::encode_idf_rarity_strings;
use crate::error::{Result, TideGraphError};
use crate::graph::{BipartiteEntitySets, CsrSimGraph, EntityTileShard};

/// Save an [`EntityTileShard`] as an uncompressed 64-byte aligned Arrow IPC file for local NVMe `mmap`.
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
        .ok_or_else(|| TideGraphError::InvalidArgument("empty node IPC shard".into()))??;

    let idx_file = File::open(&idx_path)?;
    // SAFETY: Read-only memory mapping over an immutable local Arrow IPC shard file.
    let idx_mmap = unsafe { MmapOptions::new().map(&idx_file)? };
    let mut idx_reader = IpcFileReader::try_new(std::io::Cursor::new(&idx_mmap[..]), None)?;
    let idx_batch = idx_reader
        .next()
        .ok_or_else(|| TideGraphError::InvalidArgument("empty indices IPC shard".into()))??;

    EntityTileShard::from_arrow_batches(&node_batch, &idx_batch)
}

/// Load patent-entity sets from a Parquet file containing a string ID column and a `List<Utf8>` entity column.
pub fn load_entity_sets_parquet(
    path: &Path,
    node_col: &str,
    entities_col: &str,
    weighted_idf: bool,
) -> Result<BipartiteEntitySets> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut node_names = Vec::new();
    let mut raw_sets = Vec::new();

    for maybe_batch in reader {
        let batch = maybe_batch?;
        let id_array = batch
            .column_by_name(node_col)
            .ok_or_else(|| {
                TideGraphError::InvalidArgument(format!("missing node column '{}'", node_col))
            })?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                TideGraphError::InvalidArgument(format!(
                    "column '{}' must be Utf8 StringArray",
                    node_col
                ))
            })?;

        let list_array = batch
            .column_by_name(entities_col)
            .ok_or_else(|| {
                TideGraphError::InvalidArgument(format!(
                    "missing entities column '{}'",
                    entities_col
                ))
            })?
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| {
                TideGraphError::InvalidArgument(format!(
                    "column '{}' must be List<Utf8>",
                    entities_col
                ))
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
                        TideGraphError::InvalidArgument("list inner values must be Utf8".into())
                    })?;
                let mut entities = Vec::with_capacity(str_vals.len());
                for j in 0..str_vals.len() {
                    if !str_vals.is_null(j) {
                        entities.push(str_vals.value(j).to_string());
                    }
                }
                raw_sets.push(entities);
            }
        }
    }

    encode_idf_rarity_strings(&node_names, &raw_sets, weighted_idf)
}

/// Persist a [`CsrSimGraph`] following the Apache GraphAr directory layout
/// (`graph.yml`, vertex/edge YAML metadata, and Snappy-compressed chunked CSR Parquet files).
///
/// Edge weights are stored both as `Float32` and 1-byte quantized `UInt8` (`weight_q8`).
pub fn save_graphar(graph: &CsrSimGraph, root_dir: &Path, chunk_nodes: usize) -> Result<()> {
    if chunk_nodes == 0 {
        return Err(TideGraphError::InvalidArgument(
            "chunk_nodes must be >= 1".into(),
        ));
    }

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

    let num_chunks = if graph.num_nodes == 0 {
        0
    } else {
        graph.num_nodes.div_ceil(chunk_nodes)
    };

    // Write GraphAr human-readable YAML descriptors + vertex_count marker.
    let graph_yml = format!(
        "name: tidegraph_similarity\nvertices:\n  - node.vertex.yml\nedges:\n  - node_sim_node.edge.yml\nversion: gar/v1\nvertex_num: {}\nchunk_nodes: {}\nnum_chunks: {}\n",
        graph.num_nodes, chunk_nodes, num_chunks
    );
    fs::write(root_dir.join("tidegraph.graph.yml"), graph_yml)?;
    fs::write(
        root_dir.join("node.vertex.yml"),
        format!(
            "type: node\nchunk_size: {}\nprefix: vertex/node/\nversion: gar/v1\n",
            chunk_nodes
        ),
    )?;
    fs::write(
        root_dir.join("node_sim_node.edge.yml"),
        format!(
            "src_type: node\nedge_type: sim\ndst_type: node\nchunk_size: {}\nsrc_chunk_size: {}\ndst_chunk_size: {}\ndirected: true\nprefix: edge/node_sim_node/\nadj_lists:\n  - ordered: true\n    aligned_by: src\n    file_type: parquet\nversion: gar/v1\n",
            chunk_nodes.saturating_mul(32),
            chunk_nodes,
            chunk_nodes
        ),
    )?;
    fs::write(vertex_dir.join("vertex_count"), graph.num_nodes.to_string())?;

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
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

    for chunk_idx in 0..num_chunks {
        let start_node = chunk_idx * chunk_nodes;
        let end_node = ((chunk_idx + 1) * chunk_nodes).min(graph.num_nodes);
        let base_edge = graph.indptr[start_node];
        let end_edge = graph.indptr[end_node];

        // 1. Write CSR local offset chunk (length = chunk_vertex_count + 1).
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

        // 2. Write CSR adjacency list chunk (destination IDs + float32 & uint8 quantized weights).
        let edge_range = (base_edge as usize)..(end_edge as usize);
        let chunk_dst = &graph.indices[edge_range.clone()];
        let chunk_w = &graph.weights[edge_range];
        let chunk_q8: Vec<u8> = chunk_w
            .iter()
            .map(|&w| (w.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();

        let adj_batch = RecordBatch::try_new(
            Arc::clone(&adj_schema),
            vec![
                Arc::new(UInt32Array::from(chunk_dst.to_vec())),
                Arc::new(Float32Array::from(chunk_w.to_vec())),
                Arc::new(UInt8Array::from(chunk_q8)),
            ],
        )?;
        let adj_file = File::create(adj_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut adj_writer =
            ArrowWriter::try_new(adj_file, Arc::clone(&adj_schema), Some(props.clone()))?;
        adj_writer.write(&adj_batch)?;
        adj_writer.close()?;
    }

    Ok(())
}

/// Load a [`CsrSimGraph`] from an Apache GraphAr directory previously written by [`save_graphar`].
pub fn load_graphar(root_dir: &Path) -> Result<CsrSimGraph> {
    let vertex_count_str =
        fs::read_to_string(root_dir.join("vertex").join("node").join("vertex_count"))?;
    let total_nodes = vertex_count_str
        .trim()
        .parse::<usize>()
        .map_err(|e| TideGraphError::InvalidArgument(format!("invalid vertex_count: {}", e)))?;

    if total_nodes == 0 {
        return CsrSimGraph::new(0, vec![0], Vec::new(), Vec::new());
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

    let mut indptr = Vec::with_capacity(total_nodes + 1);
    indptr.push(0_i64);
    let mut indices = Vec::new();
    let mut weights = Vec::new();

    let mut chunk_idx = 0_usize;
    let mut running_edge_offset = 0_i64;

    loop {
        let offset_path = offset_dir.join(format!("chunk{}.parquet", chunk_idx));
        if !offset_path.exists() {
            break;
        }
        let adj_path = adj_dir.join(format!("chunk{}.parquet", chunk_idx));

        // Read offset chunk.
        let offset_reader =
            ParquetRecordBatchReaderBuilder::try_new(File::open(&offset_path)?)?.build()?;
        let mut chunk_offsets = Vec::new();
        for batch in offset_reader {
            let b = batch?;
            let col = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| {
                    TideGraphError::InvalidArgument("expected Int64 offset column".into())
                })?;
            chunk_offsets.extend_from_slice(col.values());
        }
        for i in 0..chunk_offsets.len().saturating_sub(1) {
            let deg = chunk_offsets[i + 1] - chunk_offsets[i];
            running_edge_offset += deg;
            indptr.push(running_edge_offset);
        }

        // Read adjacency chunk.
        let adj_reader =
            ParquetRecordBatchReaderBuilder::try_new(File::open(&adj_path)?)?.build()?;
        for batch in adj_reader {
            let b = batch?;
            let dst_col = b
                .column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    TideGraphError::InvalidArgument("expected UInt32 destination column".into())
                })?;
            let w_col = b
                .column(1)
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| {
                    TideGraphError::InvalidArgument("expected Float32 weight column".into())
                })?;
            indices.extend_from_slice(dst_col.values());
            weights.extend_from_slice(w_col.values());
        }

        chunk_idx += 1;
    }

    CsrSimGraph::new(total_nodes, indptr, indices, weights)
}

/// Load a general graph directly from a delimited text/CSV edge list (`src,dst` or `src,dst,weight`).
///
/// Automatically maps string or non-contiguous node labels into compact `0..num_nodes` vertex IDs
/// and stores original labels on `CsrSimGraph::node_names`. Unweighted 2-column rows default to weight `1.0`.
pub fn load_edges_csv(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    directed: bool,
) -> Result<CsrSimGraph> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let sep = delimiter as char;

    let mut label_to_id: AHashMap<String, u32> = AHashMap::new();
    let mut node_names: Vec<String> = Vec::new();
    let mut edges: Vec<(u32, u32, f32)> = Vec::new();
    let mut skipped_header = !has_header;

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !skipped_header {
            skipped_header = true;
            continue;
        }

        let mut parts = trimmed.split(sep);
        let src_raw = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                TideGraphError::InvalidArgument(format!(
                    "missing source column at CSV line {}",
                    line_no + 1
                ))
            })?;
        let dst_raw = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                TideGraphError::InvalidArgument(format!(
                    "missing destination column at CSV line {}",
                    line_no + 1
                ))
            })?;

        let weight = match parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            Some(w_str) => w_str.parse::<f32>().map_err(|e| {
                TideGraphError::InvalidArgument(format!(
                    "invalid float weight '{}' at CSV line {}: {}",
                    w_str,
                    line_no + 1,
                    e
                ))
            })?,
            None => 1.0_f32,
        };

        let src_id = intern_csv_node(src_raw, &mut label_to_id, &mut node_names);
        let dst_id = intern_csv_node(dst_raw, &mut label_to_id, &mut node_names);
        edges.push((src_id, dst_id, weight));
    }

    CsrSimGraph::from_edges(Some(node_names.len()), &edges, directed)?
        .with_node_names(Some(node_names))
}

#[inline]
fn intern_csv_node(raw: &str, map: &mut AHashMap<String, u32>, names: &mut Vec<String>) -> u32 {
    if let Some(&existing) = map.get(raw) {
        return existing;
    }
    let id = names.len() as u32;
    let owned = raw.to_string();
    names.push(owned.clone());
    map.insert(owned, id);
    id
}

/// Load sparse node-feature sets from a 2-column CSV file (`node_id,feat1|feat2|feat3`)
/// and encode them into rarity-ordered [`BipartiteEntitySets`] for co-occurrence / Jaccard mining.
pub fn load_entity_sets_csv(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    item_sep: char,
    weighted_idf: bool,
) -> Result<BipartiteEntitySets> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let col_sep = delimiter as char;

    let mut node_names = Vec::new();
    let mut entity_sets = Vec::new();
    let mut skipped_header = !has_header;

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !skipped_header {
            skipped_header = true;
            continue;
        }

        let (node_raw, items_raw) = trimmed.split_once(col_sep).ok_or_else(|| {
            TideGraphError::InvalidArgument(format!(
                "expected 2 columns separated by '{}' at CSV line {}",
                col_sep,
                line_no + 1
            ))
        })?;

        node_names.push(node_raw.trim().to_string());
        let items: Vec<String> = items_raw
            .split(item_sep)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        entity_sets.push(items);
    }

    encode_idf_rarity_strings(&node_names, &entity_sets, weighted_idf)
}

/// Export at most `max_edges` highest-weight edges to a human-readable CSV file.
pub fn to_csv_top_edges(
    graph: &CsrSimGraph,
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
