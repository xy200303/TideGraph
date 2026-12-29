//! Named-column CSV/TSV options and true out-of-core streaming CSV ingestion:
//! - [`CsvEdgeOpts`]: explicit `src_col` / `dst_col` / `weight_col` + optional companion `nodes_path` (`node_col`),
//!   powering both eager [`import_graph_csv_with`] and external bucket-sorted [`read_csv_lazy`].

mod probe;
mod rows;
use crate::artifact::{Fingerprint, scan_cache};
pub use probe::{ProbeLimits, SourceStats, StopReason, probe_csv};
use rows::Row;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ahash::AHashMap;
use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt8Array, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use csv::ByteRecord;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::catalog::DiskGraphCatalog;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;

const DEFAULT_CSV_CHUNK_NODES: usize = 250_000;
pub(crate) const BUCKET_FLUSH_THRESHOLD_BYTES: usize = 64 * 1024;
pub(crate) const STAGING_CAPACITY_BYTES: usize = 16 * 1024 * 1024;

/// Configuration for CSV/TSV graph edge-list ingestion (`import_csv_with`).
///
/// Supports both single-file edge tables (`src_col`, `dst_col`, optional `weight_col`) and two-file
/// separate vertex/edge tables (`nodes_path` with `node_col` + edge CSV with `src_col`, `dst_col`).
#[derive(Debug, Clone)]
pub struct CsvEdgeOpts {
    /// Whether the edge CSV starts with a header row (`default = true`).
    pub has_header: bool,
    /// Column delimiter byte (`default = b','`).
    pub delimiter: u8,
    /// Whether edges are directed (`default = false`).
    pub directed: bool,
    /// Explicit source vertex column name in the edge CSV (`None` uses column `0`).
    pub src_col: Option<String>,
    /// Explicit destination vertex column name in the edge CSV (`None` uses column `1`).
    pub dst_col: Option<String>,
    /// Explicit edge weight column name (`None` uses column `2` when `src_col/dst_col` are unset, or `1.0` when named).
    pub weight_col: Option<String>,
    /// Optional explicit edge timestamp column name (`Int64` epoch milliseconds).
    pub timestamp_col: Option<String>,
    /// Optional companion vertex CSV table pre-registering canonical `0..N-1` vertex IDs (including isolated nodes).
    pub nodes_path: Option<PathBuf>,
    /// Explicit vertex ID column name inside `nodes_path` (`None` uses column `0`).
    pub node_col: Option<String>,
    /// Whether `nodes_path` starts with a header row (`default = true`).
    pub nodes_has_header: bool,
    /// Number of source vertices per out-of-core GraphAr chunk for lazy loading (`default = 250_000`).
    pub chunk_nodes: usize,
    /// Optional persistent cache directory for lazy loading out-of-core index reuse.
    pub cache_dir: Option<PathBuf>,
    /// Job-local signal. Does not affect the identity of reusable input data.
    pub cancellation: crate::CancellationToken,
}

impl Default for CsvEdgeOpts {
    fn default() -> Self {
        Self {
            has_header: true,
            delimiter: b',',
            directed: false,
            src_col: None,
            dst_col: None,
            weight_col: None,
            timestamp_col: None,
            nodes_path: None,
            node_col: None,
            nodes_has_header: true,
            chunk_nodes: DEFAULT_CSV_CHUNK_NODES,
            cache_dir: None,
            cancellation: Default::default(),
        }
    }
}

impl CsvEdgeOpts {
    /// Create default CSV edge ingestion options (`has_header = true`, `delimiter = ','`, `directed = false`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Interrupt reads and stop publication before the atomic rename.
    pub fn with_cancellation(mut self, cancellation: crate::CancellationToken) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Set whether the edge CSV contains a header row.
    pub fn with_header(mut self, has_header: bool) -> Self {
        self.has_header = has_header;
        self
    }

    /// Set field delimiter byte (e.g. `b','` or `b'\t'`).
    pub fn with_delimiter(mut self, delimiter: u8) -> Self {
        self.delimiter = if delimiter == 0 { b',' } else { delimiter };
        self
    }

    /// Set edge directionality (`true` = directed, `false` = undirected).
    pub fn with_directed(mut self, directed: bool) -> Self {
        self.directed = directed;
        self
    }

    /// Explicitly select source, destination, and optional weight columns by header name.
    pub fn with_columns(
        mut self,
        src_col: impl Into<String>,
        dst_col: impl Into<String>,
        weight_col: Option<&str>,
    ) -> Self {
        self.src_col = Some(src_col.into());
        self.dst_col = Some(dst_col.into());
        self.weight_col = weight_col.map(ToOwned::to_owned);
        self
    }

    /// Explicitly set the source endpoint column name.
    pub fn with_src_col(mut self, col: impl Into<String>) -> Self {
        self.src_col = Some(col.into());
        self
    }

    /// Explicitly set the destination endpoint column name.
    pub fn with_dst_col(mut self, col: impl Into<String>) -> Self {
        self.dst_col = Some(col.into());
        self
    }

    /// Explicitly set the numeric edge-weight column name.
    pub fn with_weight_col(mut self, col: impl Into<String>) -> Self {
        self.weight_col = Some(col.into());
        self
    }

    /// Explicitly set the integer millisecond timestamp column name.
    pub fn with_timestamp_col(mut self, col: impl Into<String>) -> Self {
        self.timestamp_col = Some(col.into());
        self
    }

    /// Attach a companion vertex CSV file (`nodes.csv`) and optional vertex ID column name (`node_col`).
    pub fn with_nodes_csv(
        mut self,
        nodes_path: impl Into<PathBuf>,
        node_col: Option<&str>,
    ) -> Self {
        self.nodes_path = Some(nodes_path.into());
        self.node_col = node_col.map(ToOwned::to_owned);
        self
    }

    /// Set source vertices per disk chunk for lazy loading.
    pub fn with_chunk_nodes(mut self, chunk_nodes: usize) -> Self {
        self.chunk_nodes = chunk_nodes.max(1);
        self
    }

    /// Set explicit cache directory for lazy loading out-of-core GraphAr chunks.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}

// ============================================================================
// HEADER RESOLUTION & FINGERPRINT HELPERS
// ============================================================================

#[inline]
pub(crate) fn trim_ascii_and_bom(mut s: &[u8]) -> &[u8] {
    if s.starts_with(&[0xEF, 0xBB, 0xBF]) {
        s = &s[3..];
    }
    while let Some(&first) = s.first() {
        if first.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

pub(crate) fn parse_header_names(hdr: &ByteRecord, path: &Path) -> Result<Vec<String>> {
    let mut cols = Vec::with_capacity(hdr.len());
    for (idx, raw) in hdr.iter().enumerate() {
        let cleaned = if idx == 0 {
            trim_ascii_and_bom(raw)
        } else {
            trim_ascii_bytes(raw)
        };
        let s = std::str::from_utf8(cleaned).map_err(|e| {
            Error::InvalidArgument(format!(
                "invalid UTF-8 in CSV header column {} of '{}': {}",
                idx,
                path.display(),
                e
            ))
        })?;
        cols.push(s.to_string());
    }
    Ok(cols)
}

#[inline]
fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

pub(crate) fn find_header_index(headers: &[String], target: &str, _path: &Path) -> Result<usize> {
    let want = target.trim();
    // A unique exact spelling wins. Duplicate exact names must not silently
    // select the first column, even if every row has compatible types.
    if !want.is_empty() {
        let mut exact = headers
            .iter()
            .enumerate()
            .filter(|(_, h)| h.as_str() == want);
        if let Some((i, _)) = exact.next() {
            if exact.next().is_none() {
                return Ok(i);
            }
        } else {
            let mut folded = headers
                .iter()
                .enumerate()
                .filter(|(_, h)| h.eq_ignore_ascii_case(want));
            if let Some((i, _)) = folded.next()
                && folded.next().is_none()
            {
                return Ok(i);
            }
        }
    }
    Err(Error::InvalidArgument(format!(
        "column '{want}' missing or ambiguous in CSV header"
    )))
}

fn resolve_edge_columns(
    headers: &[String],
    path: &Path,
    opts: &CsvEdgeOpts,
) -> Result<(usize, usize, Option<usize>)> {
    let any_named = opts.src_col.is_some() || opts.dst_col.is_some() || opts.weight_col.is_some();
    if !opts.has_header {
        if any_named {
            return Err(Error::InvalidArgument(
                "explicit CSV column names (src_col/dst_col/weight_col) require has_header = true"
                    .into(),
            ));
        }
        return Ok((0, 1, Some(2)));
    }

    let src_idx = match opts.src_col.as_deref() {
        Some(name) => find_header_index(headers, name, path)?,
        None => 0,
    };
    let dst_idx = match opts.dst_col.as_deref() {
        Some(name) => find_header_index(headers, name, path)?,
        None => 1,
    };
    if src_idx == dst_idx {
        return Err(Error::InvalidArgument(format!(
            "src_col and dst_col cannot resolve to the same column index {}",
            src_idx
        )));
    }
    let weight_idx = match opts.weight_col.as_deref() {
        Some(name) => Some(find_header_index(headers, name, path)?),
        None if opts.src_col.is_none() && opts.dst_col.is_none() => {
            if headers.len() >= 3 {
                Some(2)
            } else {
                None
            }
        }
        None => None,
    };
    if weight_idx.is_some_and(|idx| idx == src_idx || idx == dst_idx) {
        return Err(Error::InvalidArgument(
            "weight_col must be distinct from src_col and dst_col".into(),
        ));
    }
    Ok((src_idx, dst_idx, weight_idx))
}

fn graph_options(opts: &CsvEdgeOpts) -> Result<Fingerprint> {
    let mut h = Fingerprint::new("tg/csv-graph/v8");
    h.number(u64::from(opts.nodes_path.is_some()));
    h.bytes(&serde_json::to_vec(&(
        opts.has_header,
        opts.delimiter,
        opts.directed,
        &opts.src_col,
        &opts.dst_col,
        &opts.weight_col,
        &opts.timestamp_col,
        &opts.node_col,
        opts.nodes_has_header,
        opts.chunk_nodes.max(1),
    ))?);
    Ok(h)
}

fn graph_identity(path: &Path, opts: &CsvEdgeOpts) -> Result<String> {
    let mut h = graph_options(opts)?;
    if let Some(nodes) = opts.nodes_path.as_deref() {
        h.file_checked(nodes, Some(&opts.cancellation))?;
    }
    h.file_checked(path, Some(&opts.cancellation))?;
    Ok(h.finish())
}

// ============================================================================
// 1. EAGER NAMED-COLUMN EDGE CSV LOADERS
// ============================================================================

/// Import an existing graph into memory from a CSV/TSV edge list with [`CsvEdgeOpts`]
/// (supporting explicit `src_col`, `dst_col`, `weight_col`, and optional companion `nodes_path` + `node_col`).
pub fn import_graph_csv_with(path: &Path, opts: &CsvEdgeOpts) -> Result<CsrGraph> {
    let stats = probe_csv(path, opts, ProbeLimits::complete(16 << 20))?;
    read_csv_full(path, opts, &stats)
}

/// The planner admits both the edge vectors and final CSR before this call.
pub fn read_csv_full(path: &Path, opts: &CsvEdgeOpts, stats: &SourceStats) -> Result<CsrGraph> {
    let mut map: AHashMap<Vec<u8>, u32> = AHashMap::new();
    let mut edges = Vec::new();
    let mut temporal = Vec::new();
    if stats.temporal {
        temporal.try_reserve_exact(stats.edge_rows)
    } else {
        edges.try_reserve_exact(stats.edge_rows)
    }
    .map_err(|e| Error::Runtime(format!("cannot reserve edge rows: {e}")))?;
    let mut name_bytes = 0usize;
    let mut intern = |raw: &[u8]| -> Result<u32> {
        if let Some(&id) = map.get(raw) {
            return Ok(id);
        }
        name_bytes = name_bytes.saturating_add(raw.len());
        if map.len() >= stats.upper_nodes() || name_bytes > stats.upper_label_bytes() {
            return Err(Error::InvalidArgument(
                "CSV labels changed during import".into(),
            ));
        }
        let id = map.len() as u32;
        map.insert(raw.to_vec(), id);
        Ok(id)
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
                if edges.len() + temporal.len() >= stats.edge_rows
                    || timestamp.is_some() != stats.temporal
                {
                    return Err(Error::InvalidArgument(
                        "CSV edges changed during import".into(),
                    ));
                }
                let (u, v) = (intern(src)?, intern(dst)?);
                if let Some(ts) = timestamp {
                    temporal.push((u, v, weight, ts));
                } else {
                    edges.push((u, v, weight));
                }
            }
        }
        Ok(())
    })?;
    stats.verify(progress)?;
    // Move the interned bytes to their final IDs, then free the map before assembly.
    let mut names = vec![String::new(); map.len()];
    for (bytes, id) in map {
        names[id as usize] = String::from_utf8(bytes)
            .map_err(|_| Error::InvalidArgument("invalid UTF-8 vertex label".into()))?;
    }
    let graph = if stats.temporal {
        CsrGraph::from_temporal_edges(Some(names.len()), &temporal, opts.directed)?
    } else {
        CsrGraph::from_edges(Some(names.len()), &edges, opts.directed)?
    };
    opts.cancellation.check()?;
    graph.with_node_names(Some(names))
}

// ============================================================================
// 2. OUT-OF-CORE EXTERNAL BUCKET-SORTED `read_csv_lazy`
// ============================================================================

pub(crate) fn bucket_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("bucket_{index}.bin"))
}

pub(crate) struct BoundedBucketWriter {
    tmp_dir: PathBuf,
    buffers: Vec<Vec<u8>>,
    retained_bytes: usize,
    staging_limit_bytes: usize,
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
pub(crate) fn intern_stream_node(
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

#[cfg(test)]
mod bucket_tests {
    use super::*;

    #[test]
    fn small_catalog_flushes_at_its_planned_capacity() -> Result<()> {
        let dir = crate::artifact::staging_dir(&std::env::temp_dir())?;
        let mut writer = BoundedBucketWriter::new(dir.clone())?;
        let stats = SourceStats {
            nodes: 16,
            entries: 200_000,
            temporal: true,
            ..Default::default()
        };
        let (cap, growth) = stats.bucket_staging_bytes(8);
        assert_eq!(cap, 2 * growth);
        assert!(cap < STAGING_CAPACITY_BYTES);
        writer.staging_limit_bytes = cap;
        for row in 0..stats.entries {
            writer.push(row % 2, 1, 2, 1., Some(row as i64))?;
            assert!(writer.retained_bytes < cap);
        }
        writer.flush_all()?;
        for bucket in 0..2 {
            assert_eq!(
                fs::metadata(dir.join(format!("bucket_{bucket}.bin")))?.len(),
                2_000_000
            );
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn rotating_hot_buckets_count_retained_capacity() -> Result<()> {
        let dir = crate::artifact::staging_dir(&std::env::temp_dir())?;
        let mut writer = BoundedBucketWriter::new(dir.clone())?;
        let per_bucket = BUCKET_FLUSH_THRESHOLD_BYTES.div_ceil(20);
        for bucket in 0..140 {
            for row in 0..per_bucket {
                writer.push(bucket, 1, 2, 1., Some(row as i64))?;
            }
            let allocated: usize = writer.buffers.iter().map(Vec::capacity).sum();
            assert_eq!(writer.retained_bytes, allocated);
            assert!(allocated < STAGING_CAPACITY_BYTES);
        }
        writer.flush_all()?;
        assert_eq!(writer.retained_bytes, 0);
        for bucket in 0..140 {
            let path = dir.join(format!("bucket_{bucket}.bin"));
            assert_eq!(fs::metadata(path)?.len() as usize, 20 * per_bucket);
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
