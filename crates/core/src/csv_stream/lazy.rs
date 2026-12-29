//! Out-of-core external bucket-sorted CSV ingestion (`BoundedBucketWriter`, `read_csv_lazy`).

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ahash::AHashMap;
use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt8Array, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use super::rows::{self, Row};
use super::{
    BUCKET_FLUSH_THRESHOLD_BYTES, CsvEdgeOpts, STAGING_CAPACITY_BYTES, SourceStats, graph_identity,
};
use crate::artifact::scan_cache;
use crate::catalog::DiskGraphCatalog;
use crate::error::{Error, Result};

pub(crate) fn bucket_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("bucket_{index}.bin"))
}

pub(crate) struct BoundedBucketWriter {
    tmp_dir: PathBuf,
    pub(super) buffers: Vec<Vec<u8>>,
    pub(super) retained_bytes: usize,
    pub(super) staging_limit_bytes: usize,
}

impl BoundedBucketWriter {
    pub(crate) fn new(tmp_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&tmp_dir)?;
        Ok(Self {
            tmp_dir,
            buffers: Vec::new(),
            retained_bytes: 0,
            staging_limit_bytes: STAGING_CAPACITY_BYTES,
        })
    }

    pub(crate) fn with_staging_limit(mut self, limit_bytes: usize) -> Self {
        self.staging_limit_bytes = limit_bytes.min(STAGING_CAPACITY_BYTES);
        self
    }

    #[inline]
    pub(crate) fn push(
        &mut self,
        chunk_idx: usize,
        src: u32,
        dst: u32,
        weight: f32,
        timestamp_ms: Option<i64>,
    ) -> Result<()> {
        if !weight.is_finite() || src == u32::MAX || dst == u32::MAX {
            return Err(Error::InvalidArgument(
                "non-finite weight or out-of-range vertex".into(),
            ));
        }
        self.append(chunk_idx, |buf| {
            buf.extend_from_slice(&src.to_le_bytes());
            buf.extend_from_slice(&dst.to_le_bytes());
            buf.extend_from_slice(&weight.to_le_bytes());
            if let Some(ts) = timestamp_ms {
                buf.extend_from_slice(&ts.to_le_bytes());
            }
        })
    }

    #[inline]
    pub(crate) fn append(
        &mut self,
        chunk_idx: usize,
        write: impl FnOnce(&mut Vec<u8>),
    ) -> Result<()> {
        if chunk_idx >= self.buffers.len() {
            self.buffers.resize_with(chunk_idx + 1, Vec::new);
        }
        let buf = &mut self.buffers[chunk_idx];
        let old_capacity = buf.capacity();
        write(buf);

        // A flushed hot bucket retains its allocation. Count capacity across
        // all buckets so rotating between many hot buckets stays bounded.
        self.retained_bytes += buf.capacity() - old_capacity;
        if self.retained_bytes >= self.staging_limit_bytes {
            self.flush_all()?;
        } else if buf.len() >= BUCKET_FLUSH_THRESHOLD_BYTES {
            self.flush_bucket(chunk_idx)?;
        }
        Ok(())
    }

    fn flush_bucket(&mut self, chunk_idx: usize) -> Result<()> {
        let buf = &mut self.buffers[chunk_idx];
        if buf.is_empty() {
            return Ok(());
        }
        let p = bucket_path(&self.tmp_dir, chunk_idx);
        let mut f = OpenOptions::new().create(true).append(true).open(&p)?;
        f.write_all(buf)?;
        buf.clear();
        Ok(())
    }

    pub(crate) fn flush_all(&mut self) -> Result<()> {
        for idx in 0..self.buffers.len() {
            if !self.buffers[idx].is_empty() {
                self.flush_bucket(idx)?;
            }
        }
        self.buffers.clear();
        self.retained_bytes = 0;
        Ok(())
    }
}

#[inline]
fn intern_stream_node(
    raw: &[u8],
    map: &mut AHashMap<Vec<u8>, u32>,
    names_writer: &mut BufWriter<File>,
    next_id: &mut u32,
) -> Result<u32> {
    if let Some(&existing) = map.get(raw) {
        return Ok(existing);
    }
    let s = std::str::from_utf8(raw)
        .map_err(|e| Error::InvalidArgument(format!("invalid UTF-8 vertex label: {}", e)))?;
    if s.contains(['\r', '\n']) {
        return Err(Error::InvalidArgument(
            "disk node labels cannot contain line breaks".into(),
        ));
    }
    crate::graphar::write_label(names_writer, s)?;
    let id = *next_id;
    *next_id = next_id
        .checked_add(1)
        .ok_or_else(|| Error::InvalidArgument("CSV vertex count exceeds u32::MAX".into()))?;
    map.insert(raw.to_vec(), id);
    Ok(id)
}

/// Build or reuse the bucketed representation of a fully probed CSV.
pub fn read_csv_lazy(
    path: &Path,
    opts: &CsvEdgeOpts,
    stats: &SourceStats,
) -> Result<DiskGraphCatalog> {
    let key = stats
        .source_version
        .as_deref()
        .ok_or_else(|| Error::InvalidArgument("CSV has no complete fingerprint".into()))?;
    if key != graph_identity(path, opts)? {
        return Err(Error::InvalidArgument("CSV changed since preflight".into()));
    }
    let root = opts
        .cache_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("tg-scans"));
    scan_cache(
        &root,
        key,
        &opts.cancellation,
        // The CSV walker verifies the exact bytes it wrote before encoding
        // any buckets. A later source edit belongs to the next snapshot.
        |dir| write_csv_graph(path, opts, dir, stats),
        DiskGraphCatalog::scan_graphar,
    )
}

fn write_csv_graph(
    path: &Path,
    opts: &CsvEdgeOpts,
    cache_dir: &Path,
    stats: &SourceStats,
) -> Result<()> {
    let chunk_nodes = opts.chunk_nodes.max(1);
    let vertex_dir = cache_dir.join("vertex").join("node");
    let offset_dir = cache_dir
        .join("edge")
        .join("node_sim_node")
        .join("ordered_by_source")
        .join("offset");
    let adj_dir = cache_dir
        .join("edge")
        .join("node_sim_node")
        .join("ordered_by_source")
        .join("adj_list");
    let tmp_bucket_dir = cache_dir.join("_tmp_buckets");
    fs::create_dir_all(&vertex_dir)?;
    fs::create_dir_all(&offset_dir)?;
    fs::create_dir_all(&adj_dir)?;

    // Pass 1: Stream optional `nodes_path` + `edges.csv`, interning vertex IDs while streaming names to disk
    // and partitioning weighted edges and optional timestamps into disk buckets.
    let total_nodes: usize;
    {
        let mut label_to_id: AHashMap<Vec<u8>, u32> = AHashMap::new();
        let mut names_writer =
            BufWriter::with_capacity(64 * 1024, File::create(vertex_dir.join("names.txt"))?);
        let mut next_id = 0_u32;

        let mut buckets = BoundedBucketWriter::new(tmp_bucket_dir.clone())?
            .with_staging_limit(stats.bucket_staging_bytes(chunk_nodes).0);
        let mut edges = 0;
        let mut name_bytes = 0usize;
        let mut intern = |raw: &[u8]| -> Result<u32> {
            if let Some(&id) = label_to_id.get(raw) {
                return Ok(id);
            }
            name_bytes = name_bytes.saturating_add(raw.len());
            if label_to_id.len() >= stats.upper_nodes() || name_bytes > stats.upper_label_bytes() {
                return Err(Error::InvalidArgument(
                    "CSV labels changed during import".into(),
                ));
            }
            intern_stream_node(raw, &mut label_to_id, &mut names_writer, &mut next_id)
        };
        let progress = rows::walk(path, opts, stats.limits()?, |event| {
            match event {
                Row::Node(label) => {
                    intern(label)?;
                }
                Row::Edge {
                    src,
                    dst,
                    weight,
                    timestamp,
                } => {
                    edges += 1;
                    if edges > stats.edge_rows || timestamp.is_some() != stats.temporal {
                        return Err(Error::InvalidArgument(
                            "CSV edges changed during import".into(),
                        ));
                    }
                    let (u, v) = (intern(src)?, intern(dst)?);
                    buckets.push((u as usize) / chunk_nodes, u, v, weight, timestamp)?;
                    if !opts.directed && u != v {
                        buckets.push((v as usize) / chunk_nodes, v, u, weight, timestamp)?;
                    }
                }
            }
            Ok(())
        })?;
        stats.verify(progress)?;
        buckets.flush_all()?;
        names_writer.flush()?;
        total_nodes = next_id as usize;
    }

    finalize_buckets_to_graphar_catalog(
        cache_dir,
        &tmp_bucket_dir,
        total_nodes,
        chunk_nodes,
        opts.directed,
        opts.timestamp_col.is_some(),
        &opts.cancellation,
    )
}

pub(crate) fn finalize_buckets_to_graphar_catalog(
    cache_dir: &Path,
    tmp_bucket_dir: &Path,
    total_nodes: usize,
    chunk_nodes: usize,
    directed: bool,
    temporal: bool,
    cancel: &crate::CancellationToken,
) -> Result<()> {
    cancel.check()?;
    let offset_dir = cache_dir
        .join("edge")
        .join("node_sim_node")
        .join("ordered_by_source")
        .join("offset");
    let adj_dir = cache_dir
        .join("edge")
        .join("node_sim_node")
        .join("ordered_by_source")
        .join("adj_list");
    fs::create_dir_all(&offset_dir)?;
    fs::create_dir_all(&adj_dir)?;

    // Pass 2: Sort one bucket (`chunk_nodes` vertices) at a time into GraphAr Snappy Parquet chunks.
    let num_chunks = if total_nodes == 0 {
        0
    } else {
        total_nodes.div_ceil(chunk_nodes)
    };

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let offset_schema = Arc::new(Schema::new(vec![Field::new(
        "offset",
        DataType::Int64,
        false,
    )]));
    let mut fields = vec![
        Field::new("destination", DataType::UInt32, false),
        Field::new("weight", DataType::Float32, false),
        Field::new("weight_q8", DataType::UInt8, false),
    ];
    if temporal {
        fields.push(Field::new("timestamp_ms", DataType::Int64, false));
    }
    let adj_schema = Arc::new(Schema::new(fields));

    let mut global_edges = 0_usize;
    let mut global_max_deg = 0_u32;
    let mut self_loops = 0usize;

    for chunk_idx in 0..num_chunks {
        cancel.check()?;
        let start_node = chunk_idx * chunk_nodes;
        let end_node = start_node.saturating_add(chunk_nodes).min(total_nodes);
        let local_n = end_node - start_node;
        let bucket_path = bucket_path(tmp_bucket_dir, chunk_idx);

        let mut row_counts = vec![0_usize; local_n];
        let mut raw_bytes = Vec::new();
        if bucket_path.exists() {
            File::open(&bucket_path)?.read_to_end(&mut raw_bytes)?;
            fs::remove_file(&bucket_path)?;
        }
        let width = if temporal { 20 } else { 12 };
        if raw_bytes.len() % width != 0 {
            return Err(Error::InvalidArgument("incomplete edge bucket".into()));
        }
        let malformed = || Error::InvalidArgument("invalid edge bucket".into());
        let row_index = |data: &[u8]| -> Result<usize> {
            let src = u32::from_le_bytes(data[..4].try_into().map_err(|_| malformed())?) as usize;
            src.checked_sub(start_node)
                .filter(|&i| i < local_n)
                .ok_or_else(malformed)
        };
        for row in raw_bytes.chunks_exact(width) {
            row_counts[row_index(row)?] += 1;
        }

        let mut local_offsets = Vec::with_capacity(local_n + 1);
        local_offsets.push(0_i64);
        let mut acc = 0_usize;
        for &c in &row_counts {
            if (c as u32) > global_max_deg {
                global_max_deg = c as u32;
            }
            acc += c;
            local_offsets.push(acc as i64);
        }
        global_edges += acc;

        let mut write_pos: Vec<usize> = local_offsets[..local_n]
            .iter()
            .map(|&o| o as usize)
            .collect();
        // Keep each payload intact through the same permutation as the destination.
        let mut pairs = vec![(0_u32, 0.0_f32, 0_i64, 0usize); acc];
        for (ordinal, row) in raw_bytes.chunks_exact(width).enumerate() {
            let u = row_index(row)?;
            let v = u32::from_le_bytes(row[4..8].try_into().map_err(|_| malformed())?);
            let w = f32::from_le_bytes(row[8..12].try_into().map_err(|_| malformed())?);
            let ts = if temporal {
                i64::from_le_bytes(row[12..20].try_into().map_err(|_| malformed())?)
            } else {
                0
            };
            if v as usize >= total_nodes || !w.is_finite() {
                return Err(malformed());
            }
            self_loops += usize::from(u + start_node == v as usize);
            pairs[write_pos[u]] = (v, w, ts, ordinal);
            write_pos[u] += 1;
        }
        drop(raw_bytes);
        cancel.check()?;
        for range in local_offsets.windows(2) {
            pairs[range[0] as usize..range[1] as usize].sort_unstable_by_key(|e| (e.0, e.2, e.3));
        }
        let mut chunk_dst = Vec::with_capacity(acc);
        let mut chunk_w = Vec::with_capacity(acc);
        let mut chunk_q8 = Vec::with_capacity(acc);
        let mut timestamps = temporal.then(|| Vec::with_capacity(acc));
        for (dst, w, ts, _) in pairs {
            chunk_dst.push(dst);
            chunk_w.push(w);
            chunk_q8.push((w.clamp(0.0, 1.0) * 255.0).round() as u8);
            if let Some(values) = timestamps.as_mut() {
                values.push(ts);
            }
        }

        cancel.check()?;
        let offset_batch = RecordBatch::try_new(
            Arc::clone(&offset_schema),
            vec![Arc::new(Int64Array::from(local_offsets))],
        )?;
        let offset_file = File::create(offset_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut offset_writer =
            ArrowWriter::try_new(offset_file, Arc::clone(&offset_schema), Some(props.clone()))?;
        offset_writer.write(&offset_batch)?;
        offset_writer.close()?;

        let mut columns: Vec<arrow_array::ArrayRef> = vec![
            Arc::new(UInt32Array::from(chunk_dst)),
            Arc::new(Float32Array::from(chunk_w)),
            Arc::new(UInt8Array::from(chunk_q8)),
        ];
        if let Some(values) = timestamps {
            columns.push(Arc::new(Int64Array::from(values)));
        }
        let adj_batch = RecordBatch::try_new(Arc::clone(&adj_schema), columns)?;
        let adj_file = File::create(adj_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut adj_writer =
            ArrowWriter::try_new(adj_file, Arc::clone(&adj_schema), Some(props.clone()))?;
        adj_writer.write(&adj_batch)?;
        adj_writer.close()?;
    }

    fs::remove_dir(tmp_bucket_dir)?;

    crate::graphar::GraphArMetadata {
        total_nodes,
        counts: crate::EdgeCounts::from_expanded(directed, global_edges, self_loops)?,
        chunk_nodes,
        directed,
        max_degree: global_max_deg,
        temporal,
        edge_types: false,
        edge_seq_ids: false,
    }
    .write(cache_dir, None)?;
    Ok(())
}
