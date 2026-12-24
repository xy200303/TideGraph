//! Named-column CSV/TSV options and true out-of-core streaming CSV ingestion:
//! - [`CsvEdgeOpts`]: explicit `src_col` / `dst_col` / `weight_col` + optional companion `nodes_path` (`node_col`),
//!   powering both eager [`import_graph_csv_with`] and `< 1 MB` external bucket-sorted [`scan_graph_csv_with`].
//! - [`CsvFeatureOpts`] & [`DiskFeatureCatalog`]: explicit `node_col` / `features_col` and two-pass disk-sharded
//!   [`scan_features_csv_with`] so multi-gigabyte raw feature tables build Top-K similarity graphs without OOM.

use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use ahash::AHashMap;
use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt8Array, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use csv::{ByteRecord, ReaderBuilder};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};

use crate::catalog::DiskGraphCatalog;
use crate::encoder::encode_features_slice;
use crate::error::{Error, Result};
use crate::graph::{BipartiteFeatureSet, CsrGraph, EntityTileShard};
use crate::storage::{load_tile_arrow_ipc_mmap, save_tile_arrow_ipc};

const DEFAULT_CSV_CHUNK_NODES: usize = 250_000;
const BUCKET_FLUSH_THRESHOLD_BYTES: usize = 64 * 1024;
const TOTAL_STAGING_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Configuration for CSV/TSV graph edge-list ingestion (`import_csv_with`, `scan_csv`, `scan_csv_with`).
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
    /// Number of source vertices per out-of-core GraphAr chunk for `scan_csv` (`default = 250_000`).
    pub chunk_nodes: usize,
    /// Optional persistent cache directory for `scan_csv` out-of-core index reuse.
    pub cache_dir: Option<PathBuf>,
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
        }
    }
}

impl CsvEdgeOpts {
    /// Create default CSV edge ingestion options (`has_header = true`, `delimiter = ','`, `directed = false`).
    pub fn new() -> Self {
        Self::default()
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

    /// Set source vertices per disk chunk for out-of-core `scan_csv`.
    pub fn with_chunk_nodes(mut self, chunk_nodes: usize) -> Self {
        self.chunk_nodes = chunk_nodes.max(1);
        self
    }

    /// Set explicit cache directory for `scan_csv` out-of-core GraphAr chunks.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}

/// Configuration for CSV/TSV node-feature ingestion (`load_features_csv_with`, `scan_features_csv_with`).
#[derive(Debug, Clone)]
pub struct CsvFeatureOpts {
    /// Whether the CSV starts with a header row (`default = true`).
    pub has_header: bool,
    /// Column delimiter byte (`default = b','`).
    pub delimiter: u8,
    /// Intra-cell multi-feature separator character (`default = '|'`).
    pub item_sep: char,
    /// Enable smoothed IDF weighting (`default = true`).
    pub weighted_idf: bool,
    /// Explicit node ID column name (`None` uses column `0`).
    pub node_col: Option<String>,
    /// Explicit delimited features column name (`None` uses column `1`).
    pub features_col: Option<String>,
    /// Number of nodes per disk shard for out-of-core `scan_features_csv` (`default = 250_000`).
    pub tile_nodes: usize,
    /// Optional persistent cache directory for `scan_features_csv` Arrow IPC shards.
    pub cache_dir: Option<PathBuf>,
}

impl Default for CsvFeatureOpts {
    fn default() -> Self {
        Self {
            has_header: true,
            delimiter: b',',
            item_sep: '|',
            weighted_idf: true,
            node_col: None,
            features_col: None,
            tile_nodes: DEFAULT_CSV_CHUNK_NODES,
            cache_dir: None,
        }
    }
}

impl CsvFeatureOpts {
    /// Create default CSV feature ingestion options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set whether the CSV starts with a header row.
    pub fn with_header(mut self, has_header: bool) -> Self {
        self.has_header = has_header;
        self
    }

    /// Set field delimiter byte (e.g. `b','` or `b'\t'`).
    pub fn with_delimiter(mut self, delimiter: u8) -> Self {
        self.delimiter = if delimiter == 0 { b',' } else { delimiter };
        self
    }

    /// Set intra-cell feature separator character (e.g. `'|'` or `';'`).
    pub fn with_item_sep(mut self, sep: char) -> Self {
        self.item_sep = sep;
        self
    }

    /// Toggle smoothed IDF feature weighting.
    pub fn with_weighted_idf(mut self, weighted_idf: bool) -> Self {
        self.weighted_idf = weighted_idf;
        self
    }

    /// Explicitly select node ID and delimited feature columns by header name.
    pub fn with_columns(
        mut self,
        node_col: impl Into<String>,
        features_col: impl Into<String>,
    ) -> Self {
        self.node_col = Some(node_col.into());
        self.features_col = Some(features_col.into());
        self
    }

    /// Set nodes per disk tile shard for out-of-core `scan_features_csv`.
    pub fn with_tile_nodes(mut self, tile_nodes: usize) -> Self {
        self.tile_nodes = tile_nodes.max(1);
        self
    }

    /// Set explicit cache directory for `scan_features_csv` disk shards.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskFeatureMeta {
    num_nodes: usize,
    num_entities: usize,
    tile_nodes: usize,
    num_tiles: usize,
    idf_weights: Vec<f32>,
}

/// Out-of-core disk-sharded bipartite feature catalog (`< 1 MB` + vocabulary IDF vector in RAM)
/// produced by [`scan_features_csv_with`].
#[derive(Debug, Clone)]
pub struct DiskFeatureCatalog {
    /// Root cache directory holding `shard_*.{nodes,indices}.arrow` and `node_names.txt`.
    pub cache_dir: PathBuf,
    /// Total number of left-side nodes $N$.
    pub num_nodes: usize,
    /// Total number of unique rarity-ordered features $M$.
    pub num_entities: usize,
    /// Fixed number of nodes per shard (`num_tiles = num_nodes.div_ceil(tile_nodes)`).
    pub tile_nodes: usize,
    /// Total number of on-disk Arrow IPC shards.
    pub num_tiles: usize,
    /// Rarity-ascending per-feature IDF weights (`length == num_entities`).
    pub idf_weights: Vec<f32>,
    shard_paths: Vec<PathBuf>,
}

impl DiskFeatureCatalog {
    /// Load a single [`EntityTileShard`] (`0 <= tile_idx < num_tiles`) on demand via OS `mmap`.
    pub fn load_shard(&self, tile_idx: usize) -> Result<EntityTileShard> {
        let path = self.shard_paths.get(tile_idx).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "tile_idx {} out of bounds (num_tiles = {})",
                tile_idx, self.num_tiles
            ))
        })?;
        load_tile_arrow_ipc_mmap(path)
    }

    /// Load an arbitrary contiguous row slice `[start_nodes .. start_nodes + count_nodes)` across disk shards.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<EntityTileShard> {
        if start_nodes >= self.num_nodes || count_nodes == 0 {
            return Ok(EntityTileShard {
                start_node_id: start_nodes.min(self.num_nodes) as u32,
                num_nodes: 0,
                num_entities: self.num_entities,
                indptr: vec![0],
                indices: Vec::new(),
                node_weight_sums: Vec::new(),
                degrees: Vec::new(),
            });
        }
        let end_nodes = (start_nodes + count_nodes).min(self.num_nodes);
        // Fast path when aligned to an existing on-disk tile:
        if start_nodes % self.tile_nodes == 0 {
            let t_idx = start_nodes / self.tile_nodes;
            if t_idx < self.num_tiles {
                let expected_end = ((t_idx + 1) * self.tile_nodes).min(self.num_nodes);
                if end_nodes == expected_end {
                    return self.load_shard(t_idx);
                }
            }
        }

        let first_tile = start_nodes / self.tile_nodes;
        let last_tile = (end_nodes - 1) / self.tile_nodes;
        let out_n = end_nodes - start_nodes;
        let mut indptr = Vec::with_capacity(out_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut node_weight_sums = Vec::with_capacity(out_n);
        let mut degrees = Vec::with_capacity(out_n);

        for t_idx in first_tile..=last_tile {
            let shard = self.load_shard(t_idx)?;
            let sh_start = shard.start_node_id as usize;
            let sh_end = sh_start + shard.num_nodes;
            let ov_start = start_nodes.max(sh_start);
            let ov_end = end_nodes.min(sh_end);
            for global_u in ov_start..ov_end {
                let local_u = global_u - sh_start;
                let rs = shard.indptr[local_u] as usize;
                let re = shard.indptr[local_u + 1] as usize;
                indices.extend_from_slice(&shard.indices[rs..re]);
                indptr.push(indices.len() as i64);
                node_weight_sums.push(shard.node_weight_sums[local_u]);
                degrees.push(shard.degrees[local_u]);
            }
        }

        Ok(EntityTileShard {
            start_node_id: start_nodes as u32,
            num_nodes: out_n,
            num_entities: self.num_entities,
            indptr,
            indices,
            node_weight_sums,
            degrees,
        })
    }

    /// Read optional external string vertex names stored on disk (`node_names.txt`).
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        let names_path = self.cache_dir.join("node_names.txt");
        if !names_path.exists() {
            return Ok(None);
        }
        let file = File::open(&names_path)?;
        let reader = BufReader::new(file);
        let mut names = Vec::with_capacity(self.num_nodes);
        for line in reader.lines() {
            names.push(line?);
        }
        if names.len() == self.num_nodes {
            Ok(Some(names))
        } else {
            Ok(None)
        }
    }

    /// Materialize the full [`BipartiteFeatureSet`] in memory when explicitly requested.
    pub fn materialize_in_memory(&self) -> Result<BipartiteFeatureSet> {
        let mut indptr = Vec::with_capacity(self.num_nodes + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        for t_idx in 0..self.num_tiles {
            let shard = self.load_shard(t_idx)?;
            for local_u in 0..shard.num_nodes {
                let rs = shard.indptr[local_u] as usize;
                let re = shard.indptr[local_u + 1] as usize;
                indices.extend_from_slice(&shard.indices[rs..re]);
                indptr.push(indices.len() as i64);
            }
        }
        let node_names = self.load_node_names()?;
        BipartiteFeatureSet::new(
            self.num_nodes,
            self.num_entities,
            indptr,
            indices,
            self.idf_weights.clone(),
            node_names,
            None,
        )
    }
}

// ============================================================================
// HEADER RESOLUTION & FINGERPRINT HELPERS
// ============================================================================

#[inline]
fn trim_ascii_and_bom(mut s: &[u8]) -> &[u8] {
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

fn parse_header_names(hdr: &ByteRecord, path: &Path) -> Result<Vec<String>> {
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

fn find_header_index(headers: &[String], target: &str, path: &Path) -> Result<usize> {
    let want = target.trim();
    if let Some(pos) = headers.iter().position(|h| h == want) {
        return Ok(pos);
    }
    let ci_matches: Vec<usize> = headers
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.eq_ignore_ascii_case(want).then_some(i))
        .collect();
    if ci_matches.len() == 1 {
        return Ok(ci_matches[0]);
    }
    Err(Error::InvalidArgument(format!(
        "column '{}' not found in CSV '{}' header {:?}",
        want,
        path.display(),
        headers
    )))
}

fn resolve_edge_columns(
    rdr: &mut csv::Reader<File>,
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

    let hdr = rdr.byte_headers()?.clone();
    let headers = parse_header_names(&hdr, path)?;
    let src_idx = match opts.src_col.as_deref() {
        Some(name) => find_header_index(&headers, name, path)?,
        None => 0,
    };
    let dst_idx = match opts.dst_col.as_deref() {
        Some(name) => find_header_index(&headers, name, path)?,
        None => 1,
    };
    if src_idx == dst_idx {
        return Err(Error::InvalidArgument(format!(
            "src_col and dst_col cannot resolve to the same column index {}",
            src_idx
        )));
    }
    let weight_idx = match opts.weight_col.as_deref() {
        Some(name) => Some(find_header_index(&headers, name, path)?),
        None if opts.src_col.is_none() && opts.dst_col.is_none() => {
            if headers.len() >= 3 {
                Some(2)
            } else {
                None
            }
        }
        None => None,
    };
    Ok((src_idx, dst_idx, weight_idx))
}

fn resolve_feature_columns(
    rdr: &mut csv::Reader<File>,
    path: &Path,
    opts: &CsvFeatureOpts,
) -> Result<(usize, usize)> {
    let any_named = opts.node_col.is_some() || opts.features_col.is_some();
    if !opts.has_header {
        if any_named {
            return Err(Error::InvalidArgument(
                "explicit CSV column names (node_col/features_col) require has_header = true"
                    .into(),
            ));
        }
        return Ok((0, 1));
    }
    let hdr = rdr.byte_headers()?.clone();
    let headers = parse_header_names(&hdr, path)?;
    let node_idx = match opts.node_col.as_deref() {
        Some(name) => find_header_index(&headers, name, path)?,
        None => 0,
    };
    let feat_idx = match opts.features_col.as_deref() {
        Some(name) => find_header_index(&headers, name, path)?,
        None => 1,
    };
    if node_idx == feat_idx {
        return Err(Error::InvalidArgument(format!(
            "node_col and features_col cannot resolve to the same column index {}",
            node_idx
        )));
    }
    Ok((node_idx, feat_idx))
}

fn file_fingerprint_token(path: &Path) -> Result<String> {
    let meta = fs::metadata(path)?;
    let len = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0_u128, |d| d.as_nanos());
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok(format!("{}|{}|{}", abs.display(), len, mtime_ns))
}

// ============================================================================
// 1. EAGER NAMED-COLUMN EDGE & FEATURE CSV LOADERS
// ============================================================================

/// Import an existing graph into memory from a CSV/TSV edge list with [`CsvEdgeOpts`]
/// (supporting explicit `src_col`, `dst_col`, `weight_col`, and optional companion `nodes_path` + `node_col`).
pub fn import_graph_csv_with(path: &Path, opts: &CsvEdgeOpts) -> Result<CsrGraph> {
    let delim = if opts.delimiter == 0 {
        b','
    } else {
        opts.delimiter
    };
    let mut label_to_id: AHashMap<Vec<u8>, u32> = AHashMap::new();
    let mut node_names: Vec<String> = Vec::new();

    if let Some(ref nodes_csv) = opts.nodes_path {
        let mut nrdr = ReaderBuilder::new()
            .has_headers(opts.nodes_has_header)
            .delimiter(delim)
            .comment(Some(b'#'))
            .flexible(true)
            .from_path(nodes_csv)?;
        let node_idx = if opts.nodes_has_header {
            let hdr = nrdr.byte_headers()?.clone();
            let headers = parse_header_names(&hdr, nodes_csv)?;
            match opts.node_col.as_deref() {
                Some(col) => find_header_index(&headers, col, nodes_csv)?,
                None => 0,
            }
        } else {
            if opts.node_col.is_some() {
                return Err(Error::InvalidArgument(
                    "node_col requires nodes_has_header = true".into(),
                ));
            }
            0
        };
        let mut rec = ByteRecord::new();
        while nrdr.read_byte_record(&mut rec)? {
            if rec.is_empty() {
                continue;
            }
            let raw = trim_ascii_and_bom(rec.get(node_idx).unwrap_or(&[]));
            if raw.is_empty() {
                continue;
            }
            intern_mem_node(raw, &mut label_to_id, &mut node_names)?;
        }
    }

    let mut rdr = ReaderBuilder::new()
        .has_headers(opts.has_header)
        .delimiter(delim)
        .comment(Some(b'#'))
        .flexible(true)
        .from_path(path)?;
    let (src_idx, dst_idx, weight_idx) = resolve_edge_columns(&mut rdr, path, opts)?;
    let ts_idx = match opts.timestamp_col.as_deref() {
        Some(tname) => {
            if !opts.has_header {
                return Err(Error::InvalidArgument(
                    "timestamp_col requires has_header = true".into(),
                ));
            }
            let hdr = rdr.byte_headers()?.clone();
            let headers = parse_header_names(&hdr, path)?;
            Some(find_header_index(&headers, tname, path)?)
        }
        None => None,
    };

    let mut edges: Vec<(u32, u32, f32)> = Vec::new();
    let mut temporal_edges: Vec<(u32, u32, f32, i64)> = Vec::new();
    let mut record = ByteRecord::new();
    let mut row_no = usize::from(opts.has_header);

    while rdr.read_byte_record(&mut record)? {
        row_no += 1;
        if record.is_empty() {
            continue;
        }
        let src_raw = trim_ascii_and_bom(record.get(src_idx).unwrap_or(&[]));
        if src_raw.is_empty() && record.len() <= 1 {
            continue;
        }
        if src_raw.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "missing source vertex at CSV row {} (col {})",
                row_no, src_idx
            )));
        }
        let dst_raw = trim_ascii_bytes(record.get(dst_idx).unwrap_or(&[]));
        if dst_raw.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "missing destination vertex at CSV row {} (col {})",
                row_no, dst_idx
            )));
        }

        let weight = match weight_idx
            .and_then(|wi| record.get(wi))
            .map(trim_ascii_bytes)
            .filter(|b| !b.is_empty())
        {
            Some(w_bytes) => fast_float2::parse::<f32, &[u8]>(w_bytes).map_err(|e| {
                Error::InvalidArgument(format!(
                    "invalid float weight '{}' at CSV row {}: {}",
                    String::from_utf8_lossy(w_bytes),
                    row_no,
                    e
                ))
            })?,
            None => 1.0_f32,
        };

        let src_id = intern_mem_node(src_raw, &mut label_to_id, &mut node_names)?;
        let dst_id = intern_mem_node(dst_raw, &mut label_to_id, &mut node_names)?;
        if let Some(ti) = ts_idx {
            let ts_raw = trim_ascii_bytes(record.get(ti).unwrap_or(&[]));
            let ts_str = std::str::from_utf8(ts_raw).map_err(|e| {
                Error::InvalidArgument(format!("invalid UTF-8 timestamp at row {}: {}", row_no, e))
            })?;
            let ts_ms = ts_str.parse::<i64>().map_err(|e| {
                Error::InvalidArgument(format!(
                    "invalid integer timestamp '{}' at CSV row {}: {}",
                    ts_str, row_no, e
                ))
            })?;
            temporal_edges.push((src_id, dst_id, weight, ts_ms));
        } else {
            edges.push((src_id, dst_id, weight));
        }
    }

    if ts_idx.is_some() {
        CsrGraph::from_temporal_edges(Some(node_names.len()), &temporal_edges, opts.directed)?
            .with_node_names(Some(node_names))
    } else {
        CsrGraph::from_edges(Some(node_names.len()), &edges, opts.directed)?
            .with_node_names(Some(node_names))
    }
}

#[inline]
fn intern_mem_node(
    raw: &[u8],
    map: &mut AHashMap<Vec<u8>, u32>,
    names: &mut Vec<String>,
) -> Result<u32> {
    if let Some(&existing) = map.get(raw) {
        return Ok(existing);
    }
    let s = std::str::from_utf8(raw)
        .map_err(|e| Error::InvalidArgument(format!("invalid UTF-8 vertex label: {}", e)))?;
    let id = names.len() as u32;
    names.push(s.to_string());
    map.insert(raw.to_vec(), id);
    Ok(id)
}

/// Load sparse node-feature sets into memory from a CSV/TSV file with [`CsvFeatureOpts`]
/// (supporting explicit `node_col` and `features_col` header names).
pub fn load_features_csv_with(path: &Path, opts: &CsvFeatureOpts) -> Result<BipartiteFeatureSet> {
    let delim = if opts.delimiter == 0 {
        b','
    } else {
        opts.delimiter
    };
    let mut rdr = ReaderBuilder::new()
        .has_headers(opts.has_header)
        .delimiter(delim)
        .comment(Some(b'#'))
        .flexible(true)
        .from_path(path)?;
    let (node_idx, feat_idx) = resolve_feature_columns(&mut rdr, path, opts)?;

    let mut node_names = Vec::new();
    let mut feature_sets = Vec::new();
    let mut record = ByteRecord::new();
    let mut row_no = usize::from(opts.has_header);

    while rdr.read_byte_record(&mut record)? {
        row_no += 1;
        if record.is_empty() {
            continue;
        }
        let node_bytes = trim_ascii_and_bom(record.get(node_idx).unwrap_or(&[]));
        if node_bytes.is_empty() && record.len() <= 1 {
            continue;
        }
        if node_bytes.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "missing node ID at feature CSV row {} (col {})",
                row_no, node_idx
            )));
        }
        let items_bytes = record.get(feat_idx).unwrap_or(&[]);

        let node_str = std::str::from_utf8(node_bytes).map_err(|e| {
            Error::InvalidArgument(format!("invalid UTF-8 at row {}: {}", row_no, e))
        })?;
        let items_str = std::str::from_utf8(items_bytes).map_err(|e| {
            Error::InvalidArgument(format!("invalid UTF-8 features at row {}: {}", row_no, e))
        })?;

        node_names.push(node_str.to_string());
        let items: Vec<String> = items_str
            .split(opts.item_sep)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        feature_sets.push(items);
    }

    encode_features_slice(&node_names, &feature_sets, opts.weighted_idf)
}

// ============================================================================
// 2. OUT-OF-CORE EXTERNAL BUCKET-SORTED `scan_graph_csv_with` (`< 1 MB` CATALOG)
// ============================================================================

pub(crate) struct BoundedBucketWriter {
    tmp_dir: PathBuf,
    buffers: Vec<Vec<u8>>,
    total_buffered: usize,
}

impl BoundedBucketWriter {
    pub(crate) fn new(tmp_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&tmp_dir)?;
        Ok(Self {
            tmp_dir,
            buffers: Vec::new(),
            total_buffered: 0,
        })
    }

    #[inline]
    pub(crate) fn push(&mut self, chunk_idx: usize, src: u32, dst: u32, weight: f32) -> Result<()> {
        if chunk_idx >= self.buffers.len() {
            self.buffers.resize_with(chunk_idx + 1, Vec::new);
        }
        let buf = &mut self.buffers[chunk_idx];
        buf.extend_from_slice(&src.to_le_bytes());
        buf.extend_from_slice(&dst.to_le_bytes());
        buf.extend_from_slice(&weight.to_le_bytes());
        self.total_buffered += 12;

        if buf.len() >= BUCKET_FLUSH_THRESHOLD_BYTES {
            self.flush_bucket(chunk_idx)?;
        } else if self.total_buffered >= TOTAL_STAGING_BUDGET_BYTES {
            self.flush_all()?;
        }
        Ok(())
    }

    fn flush_bucket(&mut self, chunk_idx: usize) -> Result<()> {
        let buf = &mut self.buffers[chunk_idx];
        if buf.is_empty() {
            return Ok(());
        }
        let p = self.tmp_dir.join(format!("bucket_{}.bin", chunk_idx));
        let mut f = OpenOptions::new().create(true).append(true).open(&p)?;
        f.write_all(buf)?;
        self.total_buffered = self.total_buffered.saturating_sub(buf.len());
        buf.clear();
        Ok(())
    }

    pub(crate) fn flush_all(&mut self) -> Result<()> {
        for idx in 0..self.buffers.len() {
            if !self.buffers[idx].is_empty() {
                self.flush_bucket(idx)?;
            }
        }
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
    writeln!(names_writer, "{}", s)?;
    let id = *next_id;
    *next_id = next_id
        .checked_add(1)
        .ok_or_else(|| Error::InvalidArgument("CSV vertex count exceeds u32::MAX".into()))?;
    map.insert(raw.to_vec(), id);
    Ok(id)
}

/// Out-of-core lazy CSV mount (`< 1 MB` initial catalog RAM) with default options.
pub fn scan_graph_csv(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    directed: bool,
) -> Result<DiskGraphCatalog> {
    let opts = CsvEdgeOpts::new()
        .with_header(has_header)
        .with_delimiter(delimiter)
        .with_directed(directed);
    scan_graph_csv_with(path, &opts)
}

/// Out-of-core lazy CSV mount (`< 1 MB` initial catalog RAM) via external disk bucket-sorting.
///
/// - **Bounded conversion memory**: Streams `path` in a single pass with `< 16 MiB` staging buffers
///   and zero open-FD explosion, sorts one source chunk (`chunk_nodes`) at a time into Snappy GraphAr
///   Parquet chunks, and mounts a `< 1 MB` [`DiskGraphCatalog`].
/// - **Sub-millisecond fingerprint cache hit**: Re-opening an unchanged CSV file remounts existing
///   chunks in `< 1 ms` without re-parsing text.
pub fn scan_graph_csv_with(path: &Path, opts: &CsvEdgeOpts) -> Result<DiskGraphCatalog> {
    let chunk_nodes = opts.chunk_nodes.max(1);
    let delim = if opts.delimiter == 0 {
        b','
    } else {
        opts.delimiter
    };

    let edge_fp = file_fingerprint_token(path)?;
    let nodes_fp = match opts.nodes_path.as_deref() {
        Some(np) => file_fingerprint_token(np)?,
        None => "none".to_string(),
    };
    let fingerprint = format!(
        "v1|edge={}|nodes={}|hdr={}|delim={}|dir={}|src={:?}|dst={:?}|wt={:?}|ncol={:?}|nhdr={}|chunk={}",
        edge_fp,
        nodes_fp,
        opts.has_header,
        delim,
        opts.directed,
        opts.src_col,
        opts.dst_col,
        opts.weight_col,
        opts.node_col,
        opts.nodes_has_header,
        chunk_nodes
    );

    let cache_dir = match opts.cache_dir.as_ref() {
        Some(d) => d.clone(),
        None => {
            let mut hasher = DefaultHasher::new();
            fingerprint.hash(&mut hasher);
            std::env::temp_dir().join(format!(
                "tidegraph_csv_scan_{:016x}.graphar",
                hasher.finish()
            ))
        }
    };

    let fp_path = cache_dir.join("csv_fingerprint.txt");
    let yml_path = cache_dir.join("tidegraph.graph.yml");
    if fp_path.exists() && yml_path.exists() {
        if let Ok(saved_fp) = fs::read_to_string(&fp_path) {
            if saved_fp == fingerprint {
                return DiskGraphCatalog::scan_graphar(&cache_dir);
            }
        }
    }

    if cache_dir.exists() {
        let _ = fs::remove_dir_all(&cache_dir);
    }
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
    // and partitioning `(src, dst, weight)` 12-byte tuples into chunk bucket files on disk.
    let total_nodes: usize;
    {
        let mut label_to_id: AHashMap<Vec<u8>, u32> = AHashMap::new();
        let mut names_writer =
            BufWriter::with_capacity(64 * 1024, File::create(vertex_dir.join("names.txt"))?);
        let mut next_id = 0_u32;

        if let Some(ref nodes_csv) = opts.nodes_path {
            let mut nrdr = ReaderBuilder::new()
                .has_headers(opts.nodes_has_header)
                .delimiter(delim)
                .comment(Some(b'#'))
                .flexible(true)
                .from_path(nodes_csv)?;
            let node_idx = if opts.nodes_has_header {
                let hdr = nrdr.byte_headers()?.clone();
                let headers = parse_header_names(&hdr, nodes_csv)?;
                match opts.node_col.as_deref() {
                    Some(col) => find_header_index(&headers, col, nodes_csv)?,
                    None => 0,
                }
            } else {
                if opts.node_col.is_some() {
                    return Err(Error::InvalidArgument(
                        "node_col requires nodes_has_header = true".into(),
                    ));
                }
                0
            };
            let mut rec = ByteRecord::new();
            while nrdr.read_byte_record(&mut rec)? {
                if rec.is_empty() {
                    continue;
                }
                let raw = trim_ascii_and_bom(rec.get(node_idx).unwrap_or(&[]));
                if raw.is_empty() {
                    continue;
                }
                intern_stream_node(raw, &mut label_to_id, &mut names_writer, &mut next_id)?;
            }
        }

        let mut rdr = ReaderBuilder::new()
            .has_headers(opts.has_header)
            .delimiter(delim)
            .comment(Some(b'#'))
            .flexible(true)
            .from_path(path)?;
        let (src_idx, dst_idx, weight_idx) = resolve_edge_columns(&mut rdr, path, opts)?;

        let mut buckets = BoundedBucketWriter::new(tmp_bucket_dir.clone())?;
        let mut record = ByteRecord::new();
        let mut row_no = usize::from(opts.has_header);

        while rdr.read_byte_record(&mut record)? {
            row_no += 1;
            if record.is_empty() {
                continue;
            }
            let src_raw = trim_ascii_and_bom(record.get(src_idx).unwrap_or(&[]));
            if src_raw.is_empty() && record.len() <= 1 {
                continue;
            }
            if src_raw.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "missing source vertex at CSV row {} (col {})",
                    row_no, src_idx
                )));
            }
            let dst_raw = trim_ascii_bytes(record.get(dst_idx).unwrap_or(&[]));
            if dst_raw.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "missing destination vertex at CSV row {} (col {})",
                    row_no, dst_idx
                )));
            }

            let weight = match weight_idx
                .and_then(|wi| record.get(wi))
                .map(trim_ascii_bytes)
                .filter(|b| !b.is_empty())
            {
                Some(w_bytes) => fast_float2::parse::<f32, &[u8]>(w_bytes).map_err(|e| {
                    Error::InvalidArgument(format!(
                        "invalid float weight '{}' at CSV row {}: {}",
                        String::from_utf8_lossy(w_bytes),
                        row_no,
                        e
                    ))
                })?,
                None => 1.0_f32,
            };

            let u = intern_stream_node(src_raw, &mut label_to_id, &mut names_writer, &mut next_id)?;
            let v = intern_stream_node(dst_raw, &mut label_to_id, &mut names_writer, &mut next_id)?;

            buckets.push((u as usize) / chunk_nodes, u, v, weight)?;
            if !opts.directed && u != v {
                buckets.push((v as usize) / chunk_nodes, v, u, weight)?;
            }
        }

        buckets.flush_all()?;
        names_writer.flush()?;
        total_nodes = next_id as usize;
    }

    finalize_buckets_to_graphar_catalog(
        &cache_dir,
        &tmp_bucket_dir,
        total_nodes,
        chunk_nodes,
        opts.directed,
        Some((&fp_path, &fingerprint)),
    )
}

pub(crate) fn finalize_buckets_to_graphar_catalog(
    cache_dir: &Path,
    tmp_bucket_dir: &Path,
    total_nodes: usize,
    chunk_nodes: usize,
    directed: bool,
    fingerprint: Option<(&Path, &str)>,
) -> Result<DiskGraphCatalog> {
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
    let adj_schema = Arc::new(Schema::new(vec![
        Field::new("destination", DataType::UInt32, false),
        Field::new("weight", DataType::Float32, false),
        Field::new("weight_q8", DataType::UInt8, false),
    ]));

    let mut global_edges = 0_usize;
    let mut global_max_deg = 0_u32;

    for chunk_idx in 0..num_chunks {
        let start_node = chunk_idx * chunk_nodes;
        let end_node = ((chunk_idx + 1) * chunk_nodes).min(total_nodes);
        let local_n = end_node - start_node;
        let bucket_path = tmp_bucket_dir.join(format!("bucket_{}.bin", chunk_idx));

        let mut row_counts = vec![0_usize; local_n];
        let mut raw_bytes = Vec::new();
        if bucket_path.exists() {
            File::open(&bucket_path)?.read_to_end(&mut raw_bytes)?;
            let _ = fs::remove_file(&bucket_path);
        }
        let edge_count = raw_bytes.len() / 12;
        for i in 0..edge_count {
            let base = i * 12;
            let u = u32::from_le_bytes([
                raw_bytes[base],
                raw_bytes[base + 1],
                raw_bytes[base + 2],
                raw_bytes[base + 3],
            ]) as usize;
            row_counts[u - start_node] += 1;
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
        let mut pairs = vec![(0_u32, 0.0_f32); acc];

        for i in 0..edge_count {
            let base = i * 12;
            let u = u32::from_le_bytes([
                raw_bytes[base],
                raw_bytes[base + 1],
                raw_bytes[base + 2],
                raw_bytes[base + 3],
            ]) as usize;
            let v = u32::from_le_bytes([
                raw_bytes[base + 4],
                raw_bytes[base + 5],
                raw_bytes[base + 6],
                raw_bytes[base + 7],
            ]);
            let w = f32::from_le_bytes([
                raw_bytes[base + 8],
                raw_bytes[base + 9],
                raw_bytes[base + 10],
                raw_bytes[base + 11],
            ]);
            let local_u = u - start_node;
            let pos = write_pos[local_u];
            pairs[pos] = (v, w);
            write_pos[local_u] = pos + 1;
        }
        drop(raw_bytes);

        for local_u in 0..local_n {
            let s = local_offsets[local_u] as usize;
            let e = local_offsets[local_u + 1] as usize;
            if e - s > 1 {
                pairs[s..e].sort_unstable_by_key(|a| a.0);
            }
        }

        let mut chunk_dst = Vec::with_capacity(acc);
        let mut chunk_w = Vec::with_capacity(acc);
        let mut chunk_q8 = Vec::with_capacity(acc);
        for (dst, w) in pairs {
            chunk_dst.push(dst);
            chunk_w.push(w);
            chunk_q8.push((w.clamp(0.0, 1.0) * 255.0).round() as u8);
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

        let adj_batch = RecordBatch::try_new(
            Arc::clone(&adj_schema),
            vec![
                Arc::new(UInt32Array::from(chunk_dst)),
                Arc::new(Float32Array::from(chunk_w)),
                Arc::new(UInt8Array::from(chunk_q8)),
            ],
        )?;
        let adj_file = File::create(adj_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut adj_writer =
            ArrowWriter::try_new(adj_file, Arc::clone(&adj_schema), Some(props.clone()))?;
        adj_writer.write(&adj_batch)?;
        adj_writer.close()?;
    }

    let _ = fs::remove_dir_all(tmp_bucket_dir);

    crate::storage::write_standard_graphar_metadata_and_vertices(
        cache_dir,
        total_nodes,
        global_edges,
        chunk_nodes,
        num_chunks,
        directed,
        global_max_deg,
        None,
    )?;
    if let Some((fp_file, fp_val)) = fingerprint {
        fs::write(fp_file, fp_val)?;
    }

    DiskGraphCatalog::scan_graphar(cache_dir)
}

// ============================================================================
// 3. OUT-OF-CORE TWO-PASS DISK-SHARDED `scan_features_csv_with`
// ============================================================================

/// Out-of-core two-pass disk-sharded feature CSV scan with default positional columns.
pub fn scan_features_csv_sharded(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    item_sep: char,
    weighted_idf: bool,
) -> Result<DiskFeatureCatalog> {
    let opts = CsvFeatureOpts::new()
        .with_header(has_header)
        .with_delimiter(delimiter)
        .with_item_sep(item_sep)
        .with_weighted_idf(weighted_idf);
    scan_features_csv_with(path, &opts)
}

/// Out-of-core two-pass disk-sharded feature CSV scan with [`CsvFeatureOpts`].
///
/// - **Pass 1**: Streams `path` once with a single reused `ByteRecord` to count global feature
///   document frequencies (`df`), compute rarity-ascending IDs (`0` = rarest, `M - 1` = super-hub)
///   and smoothed IDF weights, while streaming `node_names` directly to disk.
/// - **Pass 2**: Streams `tile_nodes` rows at a time, writes each encoded [`EntityTileShard`] as
///   64-byte aligned Arrow IPC files on disk, and returns a lightweight [`DiskFeatureCatalog`].
pub fn scan_features_csv_with(path: &Path, opts: &CsvFeatureOpts) -> Result<DiskFeatureCatalog> {
    let tile_nodes = opts.tile_nodes.max(1);
    let delim = if opts.delimiter == 0 {
        b','
    } else {
        opts.delimiter
    };

    let feat_fp = file_fingerprint_token(path)?;
    let fingerprint = format!(
        "v1|feat={}|hdr={}|delim={}|sep={}|idf={}|ncol={:?}|fcol={:?}|tile={}",
        feat_fp,
        opts.has_header,
        delim,
        opts.item_sep as u32,
        opts.weighted_idf,
        opts.node_col,
        opts.features_col,
        tile_nodes
    );

    let cache_dir = match opts.cache_dir.as_ref() {
        Some(d) => d.clone(),
        None => {
            let mut hasher = DefaultHasher::new();
            fingerprint.hash(&mut hasher);
            std::env::temp_dir().join(format!("tidegraph_feat_scan_{:016x}", hasher.finish()))
        }
    };

    let fp_path = cache_dir.join("features_fingerprint.txt");
    let meta_path = cache_dir.join("catalog_meta.json");
    let shard_dir = cache_dir.join("shards");

    if fp_path.exists() && meta_path.exists() {
        if let Ok(saved_fp) = fs::read_to_string(&fp_path) {
            if saved_fp == fingerprint {
                if let Ok(meta_bytes) = fs::read(&meta_path) {
                    if let Ok(meta) = serde_json::from_slice::<DiskFeatureMeta>(&meta_bytes) {
                        let shard_paths = (0..meta.num_tiles)
                            .map(|t| shard_dir.join(format!("shard_{}", t)))
                            .collect();
                        return Ok(DiskFeatureCatalog {
                            cache_dir,
                            num_nodes: meta.num_nodes,
                            num_entities: meta.num_entities,
                            tile_nodes: meta.tile_nodes,
                            num_tiles: meta.num_tiles,
                            idf_weights: meta.idf_weights,
                            shard_paths,
                        });
                    }
                }
            }
        }
    }

    if cache_dir.exists() {
        let _ = fs::remove_dir_all(&cache_dir);
    }
    fs::create_dir_all(&shard_dir)?;

    // Pass 1: Streaming vocabulary & DF count + node_names disk write
    let mut df_map: AHashMap<String, u32> = AHashMap::new();
    let mut num_nodes = 0_usize;
    let (node_idx, feat_idx);
    {
        let mut rdr = ReaderBuilder::new()
            .has_headers(opts.has_header)
            .delimiter(delim)
            .comment(Some(b'#'))
            .flexible(true)
            .from_path(path)?;
        let cols = resolve_feature_columns(&mut rdr, path, opts)?;
        node_idx = cols.0;
        feat_idx = cols.1;

        let mut names_writer =
            BufWriter::with_capacity(64 * 1024, File::create(cache_dir.join("node_names.txt"))?);
        let mut record = ByteRecord::new();
        let mut row_no = usize::from(opts.has_header);
        let mut row_spans: Vec<(usize, usize)> = Vec::with_capacity(32);

        while rdr.read_byte_record(&mut record)? {
            row_no += 1;
            if record.is_empty() {
                continue;
            }
            let node_bytes = trim_ascii_and_bom(record.get(node_idx).unwrap_or(&[]));
            if node_bytes.is_empty() && record.len() <= 1 {
                continue;
            }
            if node_bytes.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "missing node ID at feature CSV row {} (col {})",
                    row_no, node_idx
                )));
            }
            let node_str = std::str::from_utf8(node_bytes).map_err(|e| {
                Error::InvalidArgument(format!("invalid UTF-8 at row {}: {}", row_no, e))
            })?;
            writeln!(names_writer, "{}", node_str)?;
            num_nodes += 1;

            let items_bytes = record.get(feat_idx).unwrap_or(&[]);
            let items_str = std::str::from_utf8(items_bytes).map_err(|e| {
                Error::InvalidArgument(format!("invalid UTF-8 features at row {}: {}", row_no, e))
            })?;

            row_spans.clear();
            let base_ptr = items_str.as_ptr() as usize;
            for tok in items_str.split(opts.item_sep) {
                let t = tok.trim();
                if !t.is_empty() {
                    let start = (t.as_ptr() as usize) - base_ptr;
                    row_spans.push((start, start + t.len()));
                }
            }
            row_spans.sort_unstable_by(|a, b| items_str[a.0..a.1].cmp(&items_str[b.0..b.1]));
            row_spans.dedup_by(|a, b| items_str[a.0..a.1] == items_str[b.0..b.1]);
            for &(s, e) in &row_spans {
                let sym = &items_str[s..e];
                if let Some(cnt) = df_map.get_mut(sym) {
                    *cnt += 1;
                } else {
                    df_map.insert(sym.to_string(), 1);
                }
            }
        }
        names_writer.flush()?;
    }

    let mut vocab: Vec<(String, u32)> = df_map.into_iter().collect();
    vocab.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let num_entities = vocab.len();
    let mut sym_to_rarity_id: AHashMap<String, u32> = AHashMap::with_capacity(num_entities);
    let mut idf_weights = Vec::with_capacity(num_entities);
    let n_f64 = num_nodes as f64;
    for (new_id, (sym, df)) in vocab.into_iter().enumerate() {
        let w = if opts.weighted_idf {
            (((n_f64 + 1.0) / (df as f64 + 1.0)).ln() + 0.1) as f32
        } else {
            1.0_f32
        };
        idf_weights.push(w);
        sym_to_rarity_id.insert(sym, new_id as u32);
    }

    // Pass 2: Stream `tile_nodes` rows at a time and flush each encoded `EntityTileShard` to disk.
    let num_tiles = if num_nodes == 0 {
        0
    } else {
        num_nodes.div_ceil(tile_nodes)
    };
    let mut shard_paths = Vec::with_capacity(num_tiles);

    if num_nodes > 0 {
        let mut rdr = ReaderBuilder::new()
            .has_headers(opts.has_header)
            .delimiter(delim)
            .comment(Some(b'#'))
            .flexible(true)
            .from_path(path)?;
        if opts.has_header {
            let _ = rdr.byte_headers()?;
        }

        let mut record = ByteRecord::new();
        let mut cur_tile_start = 0_usize;
        let mut cur_tile_nodes = 0_usize;
        let mut tile_indptr = Vec::with_capacity(tile_nodes + 1);
        tile_indptr.push(0_i64);
        let mut tile_indices: Vec<u32> = Vec::new();
        let mut tile_weight_sums: Vec<f32> = Vec::with_capacity(tile_nodes);
        let mut tile_degrees: Vec<u32> = Vec::with_capacity(tile_nodes);
        let mut row_ids: Vec<u32> = Vec::with_capacity(32);

        while rdr.read_byte_record(&mut record)? {
            if record.is_empty() {
                continue;
            }
            let node_bytes = trim_ascii_and_bom(record.get(node_idx).unwrap_or(&[]));
            if node_bytes.is_empty() && record.len() <= 1 {
                continue;
            }
            let items_str = std::str::from_utf8(record.get(feat_idx).unwrap_or(&[]))
                .map_err(|e| Error::InvalidArgument(format!("invalid UTF-8 features: {}", e)))?;

            row_ids.clear();
            for tok in items_str.split(opts.item_sep) {
                let t = tok.trim();
                if !t.is_empty() {
                    if let Some(&fid) = sym_to_rarity_id.get(t) {
                        row_ids.push(fid);
                    }
                }
            }
            row_ids.sort_unstable();
            row_ids.dedup();

            let mut w_sum = 0.0_f32;
            for &fid in &row_ids {
                w_sum += idf_weights[fid as usize];
            }
            tile_indices.extend_from_slice(&row_ids);
            tile_indptr.push(tile_indices.len() as i64);
            tile_weight_sums.push(w_sum);
            tile_degrees.push(row_ids.len() as u32);
            cur_tile_nodes += 1;

            if cur_tile_nodes == tile_nodes {
                let t_idx = shard_paths.len();
                let shard_path = shard_dir.join(format!("shard_{}", t_idx));
                let shard = EntityTileShard {
                    start_node_id: cur_tile_start as u32,
                    num_nodes: cur_tile_nodes,
                    num_entities,
                    indptr: std::mem::take(&mut tile_indptr),
                    indices: std::mem::take(&mut tile_indices),
                    node_weight_sums: std::mem::take(&mut tile_weight_sums),
                    degrees: std::mem::take(&mut tile_degrees),
                };
                save_tile_arrow_ipc(&shard, &shard_path)?;
                shard_paths.push(shard_path);

                cur_tile_start += cur_tile_nodes;
                cur_tile_nodes = 0;
                tile_indptr = Vec::with_capacity(tile_nodes + 1);
                tile_indptr.push(0_i64);
                tile_weight_sums = Vec::with_capacity(tile_nodes);
                tile_degrees = Vec::with_capacity(tile_nodes);
            }
        }

        if cur_tile_nodes > 0 {
            let t_idx = shard_paths.len();
            let shard_path = shard_dir.join(format!("shard_{}", t_idx));
            let shard = EntityTileShard {
                start_node_id: cur_tile_start as u32,
                num_nodes: cur_tile_nodes,
                num_entities,
                indptr: tile_indptr,
                indices: tile_indices,
                node_weight_sums: tile_weight_sums,
                degrees: tile_degrees,
            };
            save_tile_arrow_ipc(&shard, &shard_path)?;
            shard_paths.push(shard_path);
        }
    }

    let meta = DiskFeatureMeta {
        num_nodes,
        num_entities,
        tile_nodes,
        num_tiles,
        idf_weights: idf_weights.clone(),
    };
    let meta_json = serde_json::to_vec(&meta)
        .map_err(|e| Error::Internal(format!("serialize DiskFeatureMeta failed: {}", e)))?;
    fs::write(&meta_path, meta_json)?;
    fs::write(&fp_path, fingerprint)?;

    Ok(DiskFeatureCatalog {
        cache_dir,
        num_nodes,
        num_entities,
        tile_nodes,
        num_tiles,
        idf_weights,
        shard_paths,
    })
}

/// Incremental GraphAr directory writer allowing out-of-core `build_jaccard` / `build_minhash`
/// to stream finished anchor CSR tiles straight to disk one by one without holding all output tiles in RAM.
pub struct StreamingGraphArWriter {
    root_dir: PathBuf,
    offset_dir: PathBuf,
    adj_dir: PathBuf,
    chunk_nodes: usize,
    total_nodes: usize,
    total_edges: usize,
    max_degree: u32,
    num_chunks_written: usize,
    props: WriterProperties,
    offset_schema: Arc<Schema>,
    adj_schema: Arc<Schema>,
}

impl StreamingGraphArWriter {
    /// Initialize a new GraphAr directory for incremental chunk-by-chunk writing.
    pub fn new(root_dir: &Path, total_nodes: usize, chunk_nodes: usize) -> Result<Self> {
        let c_nodes = chunk_nodes.max(1);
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

        Ok(Self {
            root_dir: root_dir.to_path_buf(),
            offset_dir,
            adj_dir,
            chunk_nodes: c_nodes,
            total_nodes,
            total_edges: 0,
            max_degree: 0,
            num_chunks_written: 0,
            props,
            offset_schema,
            adj_schema,
        })
    }

    /// Write a single completed row-partitioned CSR tile as `chunk{chunk_idx}.parquet` and release it.
    pub fn write_tile(&mut self, chunk_idx: usize, tile: &CsrGraph) -> Result<()> {
        let offset_batch = RecordBatch::try_new(
            Arc::clone(&self.offset_schema),
            vec![Arc::new(Int64Array::from(tile.indptr.clone()))],
        )?;
        let offset_file =
            File::create(self.offset_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut offset_writer = ArrowWriter::try_new(
            offset_file,
            Arc::clone(&self.offset_schema),
            Some(self.props.clone()),
        )?;
        offset_writer.write(&offset_batch)?;
        offset_writer.close()?;

        let chunk_q8: Vec<u8> = tile
            .weights
            .iter()
            .map(|&w| (w.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let adj_batch = RecordBatch::try_new(
            Arc::clone(&self.adj_schema),
            vec![
                Arc::new(UInt32Array::from(tile.indices.clone())),
                Arc::new(Float32Array::from(tile.weights.clone())),
                Arc::new(UInt8Array::from(chunk_q8)),
            ],
        )?;
        let adj_file = File::create(self.adj_dir.join(format!("chunk{}.parquet", chunk_idx)))?;
        let mut adj_writer = ArrowWriter::try_new(
            adj_file,
            Arc::clone(&self.adj_schema),
            Some(self.props.clone()),
        )?;
        adj_writer.write(&adj_batch)?;
        adj_writer.close()?;

        self.total_edges += tile.num_edges();
        if tile.max_degree > self.max_degree {
            self.max_degree = tile.max_degree;
        }
        self.num_chunks_written += 1;
        Ok(())
    }

    /// Persist external string vertex names to `vertex/node/names.txt`.
    pub fn write_node_names(&self, names: &[String]) -> Result<()> {
        if names.len() != self.total_nodes {
            return Ok(());
        }
        let names_path = self.root_dir.join("vertex").join("node").join("names.txt");
        let mut writer = BufWriter::with_capacity(64 * 1024, File::create(names_path)?);
        for name in names {
            writeln!(writer, "{}", name)?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Copy an existing line-delimited `node_names.txt` file into `vertex/node/names.txt` in $O(1)$ RAM.
    pub fn copy_node_names_file(&self, src_names_file: &Path) -> Result<()> {
        if src_names_file.exists() {
            let dst = self.root_dir.join("vertex").join("node").join("names.txt");
            let _ = fs::copy(src_names_file, dst)?;
        }
        Ok(())
    }

    /// Finalize GraphAr YAML metadata + vertex property chunks and mount a `< 1 MB` [`DiskGraphCatalog`].
    pub fn finish_and_scan(self, directed: bool) -> Result<DiskGraphCatalog> {
        crate::storage::write_standard_graphar_metadata_and_vertices(
            &self.root_dir,
            self.total_nodes,
            self.total_edges,
            self.chunk_nodes,
            self.num_chunks_written,
            directed,
            self.max_degree,
            None,
        )?;
        DiskGraphCatalog::scan_graphar(&self.root_dir)
    }
}
