#![allow(unused_imports)]
//! Versioned C99 option structs, enums, and pointer-safe C string/path parsers.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use tg_core::{CsvEdgeOpts, Error, FeatureLoadOpts, PgEdgeOpts};
use tg_runtime::{
    BuildOpts, Engine, LinkPredictionMetric, LoadMode, PreflightOpts, VectorPrecision,
    resolve_engine,
};

/// C-ABI execution engine selector (`TgEngine`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgEngine {
    /// Use current scoped/global/`TIDEGRAPH_ENGINE` setting (defaults to `Auto`).
    Default = -1,
    /// Smart cost router (`CUDA PTX > physical wgpu > multi-core CPU`).
    Auto = 0,
    /// Strict 100% pure CPU execution (zero GPU initialization or VRAM touch).
    Cpu = 1,
    /// Explicit CPU CRoaring bitmap track.
    CpuRoaring = 2,
    /// Strict physical GPU (`CUDA PTX > physical wgpu`; errors if absent or unsupported).
    Gpu = 3,
    /// Strict NVIDIA CUDA PTX (`cudarc`; refuses fallback to `wgpu` or `CPU`).
    GpuCuda = 4,
    /// Strict cross-vendor physical `wgpu` (`Vulkan/DX12/Metal`; refuses fallback to `CPU`).
    GpuWgpu = 5,
}

pub(crate) fn resolve_c_engine(eng: TgEngine) -> Result<Engine, Error> {
    match eng {
        TgEngine::Default => resolve_engine(None),
        TgEngine::Auto => Ok(Engine::Auto),
        TgEngine::Cpu => Ok(Engine::Cpu),
        TgEngine::CpuRoaring => Ok(Engine::CpuRoaring),
        TgEngine::Gpu => Ok(Engine::Gpu),
        TgEngine::GpuCuda => Ok(Engine::GpuCuda),
        TgEngine::GpuWgpu => Ok(Engine::GpuWgpu),
    }
}

/// C-ABI link prediction similarity metric (`TgLinkPredictionMetric`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgLinkPredictionMetric {
    /// Count of shared neighbors $|N(u) \cap N(v)|$.
    CommonNeighbors = 0,
    /// Jaccard similarity $|N(u) \cap N(v)| / |N(u) \cup N(v)|$.
    Jaccard = 1,
    /// Adamic-Adar score $\sum_{w \in N(u) \cap N(v)} 1 / \ln d(w)$.
    AdamicAdar = 2,
    /// Resource-Allocation score $\sum_{w \in N(u) \cap N(v)} 1 / d(w)$.
    ResourceAllocation = 3,
}

pub(crate) fn resolve_c_lp_metric(m: TgLinkPredictionMetric) -> LinkPredictionMetric {
    match m {
        TgLinkPredictionMetric::CommonNeighbors => LinkPredictionMetric::CommonNeighbors,
        TgLinkPredictionMetric::Jaccard => LinkPredictionMetric::Jaccard,
        TgLinkPredictionMetric::AdamicAdar => LinkPredictionMetric::AdamicAdar,
        TgLinkPredictionMetric::ResourceAllocation => LinkPredictionMetric::ResourceAllocation,
    }
}

pub const TG_IMPORT_OPTIONS_VERSION: u32 = 1;
pub const TG_IMPORT_HOST_LIMIT: u32 = 1;
pub const TG_IMPORT_SCRATCH_LIMIT: u32 = 2;

/// # Safety
/// The non-null pointer must provide two aligned u32 fields. For a recognized
/// revision and sufficient size it must then provide valid fields of T.
/// Each repr(C) options layout starts with version, struct_size and flags.
pub(crate) unsafe fn checked_options<'a, T>(
    raw: *const T,
    version: u32,
    allowed: u32,
) -> Result<&'a T, Error> {
    let header = raw.cast::<u32>();
    let (actual, bytes) = unsafe { (header.read(), header.add(1).read()) };
    if actual != version || (bytes as usize) < size_of::<T>() {
        return Err(Error::InvalidArgument(
            "unsupported options version or size".into(),
        ));
    }
    if unsafe { header.add(2).read() } & !allowed != 0 {
        return Err(Error::InvalidArgument("unknown option flags".into()));
    }
    Ok(unsafe { &*raw })
}

/// Extended CSV/TSV edge ingestion options (`tg_import_csv_ex`, `tg_preflight_csv_json`).
#[repr(C)]
pub struct TgCsvEdgeOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    /// Whether the edge CSV starts with a header row.
    pub has_header: bool,
    /// Column delimiter byte (`0` defaults to `','`).
    pub delimiter: u8,
    /// Whether edges are directed.
    pub directed: bool,
    /// Optional null-terminated source vertex column name (`NULL` or `""` uses column `0`).
    pub src_col: *const c_char,
    /// Optional null-terminated destination vertex column name (`NULL` or `""` uses column `1`).
    pub dst_col: *const c_char,
    /// Optional null-terminated edge weight column name (`NULL` or `""` defaults to `1.0` when named, or col `2` when positional).
    pub weight_col: *const c_char,
    /// Optional null-terminated companion vertex table CSV path (`nodes.csv`).
    pub nodes_csv_path: *const c_char,
    /// Optional null-terminated vertex ID column name inside `nodes_csv_path` (`NULL` or `""` uses column `0`).
    pub node_col: *const c_char,
    /// Whether `nodes_csv_path` starts with a header row.
    pub nodes_has_header: bool,
    /// Source vertices per disk chunk for lazy imports (`0` defaults to `250_000`).
    pub chunk_nodes: usize,
    /// Optional persistent cache directory for lazy imports.
    pub cache_dir: *const c_char,
    /// Optional millisecond timestamp column.
    pub timestamp_col: *const c_char,
    /// UTF-8 auto, full or lazy. NULL selects auto.
    pub mode: *const c_char,
}

/// Shared CSV/Parquet feature input. CSV separators are ignored for Parquet.
#[repr(C)]
pub struct TgFeatureLoadOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    /// Whether the feature CSV starts with a header row.
    pub has_header: bool,
    /// Column delimiter byte (`0` defaults to `','`).
    pub delimiter: u8,
    /// Intra-cell multi-feature separator byte (`0` defaults to `'|'`).
    pub item_sep: u8,
    /// Enable smoothed IDF feature weighting.
    pub weighted_idf: bool,
    /// Optional null-terminated node ID column name (`NULL` or `""` uses column `0`).
    pub node_col: *const c_char,
    /// Optional null-terminated delimited features column name (`NULL` or `""` uses column `1`).
    pub features_col: *const c_char,
    pub tile_nodes: usize,
    pub cache_dir: *const c_char,
    pub mode: *const c_char,
    pub host_limit_bytes: usize,
}

/// PostgreSQL binary `COPY` edge ingestion options (`tg_import_pg_ex`, `tg_preflight_pg_json`).
#[repr(C)]
pub struct TgPgEdgeOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    /// Whether edges are directed.
    pub directed: bool,
    /// When `true`, treat integer `src`/`dst` columns directly as compact `0..N-1` `u32` IDs.
    pub direct_node_ids: bool,
    /// Exact vertex count hint when `direct_node_ids == true` (`0` infers automatically).
    pub num_nodes_hint: usize,
    /// Optional companion `SELECT node_id FROM ...` SQL query preserving isolated vertices.
    pub nodes_query: *const c_char,
    /// Source vertices per disk chunk for lazy loading (`0` defaults to `65_536`).
    pub chunk_nodes: usize,
    /// Optional persistent GraphAr cache directory for lazy loading.
    pub cache_dir: *const c_char,
    pub mode: *const c_char,
    pub host_limit_bytes: usize,
    pub scratch_limit_bytes: usize,
}

pub(crate) unsafe fn cstr_to_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, Error> {
    if ptr.is_null() {
        return Err(Error::InvalidArgument(format!(
            "null C string pointer for '{}'",
            name
        )));
    }
    // SAFETY: Caller guarantees null-terminated valid C string pointer.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| Error::InvalidArgument(format!("invalid UTF-8 in '{}': {}", name, e)))
}

pub(crate) fn parse_optional_path(
    ptr: *const c_char,
    name: &str,
) -> Result<Option<std::path::PathBuf>, Error> {
    if ptr.is_null() {
        Ok(None)
    } else {
        let s = unsafe { cstr_to_str(ptr, name)? };
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(s.into()))
        }
    }
}

pub(crate) fn parse_optional_string(
    ptr: *const c_char,
    name: &str,
) -> Result<Option<String>, Error> {
    if ptr.is_null() {
        Ok(None)
    } else {
        let s = unsafe { cstr_to_str(ptr, name)? };
        if s.is_empty() {
            Ok(None)
        } else {
            Ok(Some(s.to_string()))
        }
    }
}

pub(crate) unsafe fn preflight_target(
    operator: *const c_char,
    algorithm: *const c_char,
) -> Result<Option<tg_runtime::ImportTarget>, Error> {
    let op = parse_optional_string(operator, "target_op")?;
    let solver = parse_optional_string(algorithm, "algorithm")?;
    tg_runtime::ImportTarget::from_request(op.as_deref(), solver.as_deref())
}

pub(crate) unsafe fn parse_csv_edge_opts(
    opts: *const TgCsvEdgeOptions,
) -> Result<(CsvEdgeOpts, LoadMode), Error> {
    if opts.is_null() {
        return Ok((CsvEdgeOpts::default(), LoadMode::Auto));
    }
    let o = unsafe { checked_options(opts, TG_IMPORT_OPTIONS_VERSION, 0)? };
    let mode = if o.mode.is_null() {
        LoadMode::Auto
    } else {
        unsafe { cstr_to_str(o.mode, "mode")? }.parse()?
    };
    Ok((
        CsvEdgeOpts {
            has_header: o.has_header,
            delimiter: if o.delimiter == 0 { b',' } else { o.delimiter },
            directed: o.directed,
            src_col: parse_optional_string(o.src_col, "src_col")?,
            dst_col: parse_optional_string(o.dst_col, "dst_col")?,
            weight_col: parse_optional_string(o.weight_col, "weight_col")?,
            nodes_path: parse_optional_path(o.nodes_csv_path, "nodes_csv_path")?,
            node_col: parse_optional_string(o.node_col, "node_col")?,
            nodes_has_header: o.nodes_has_header,
            chunk_nodes: if o.chunk_nodes == 0 {
                250_000
            } else {
                o.chunk_nodes
            },
            cache_dir: parse_optional_path(o.cache_dir, "cache_dir")?,
            cancellation: Default::default(),
            timestamp_col: parse_optional_string(o.timestamp_col, "timestamp_col")?,
        },
        mode,
    ))
}

pub(crate) unsafe fn parse_feature_opts(
    opts: *const TgFeatureLoadOptions,
) -> Result<FeatureLoadOpts, Error> {
    if opts.is_null() {
        return Ok(FeatureLoadOpts::default());
    }
    let o = unsafe { checked_options(opts, TG_IMPORT_OPTIONS_VERSION, TG_IMPORT_HOST_LIMIT)? };
    Ok(FeatureLoadOpts {
        mode: if o.mode.is_null() {
            LoadMode::Auto
        } else {
            unsafe { cstr_to_str(o.mode, "mode")? }.parse()?
        },
        host_limit_bytes: (o.flags & TG_IMPORT_HOST_LIMIT != 0).then_some(o.host_limit_bytes),
        has_header: o.has_header,
        delimiter: if o.delimiter == 0 { b',' } else { o.delimiter },
        item_sep: if o.item_sep == 0 {
            '|'
        } else {
            o.item_sep as char
        },
        weighted_idf: o.weighted_idf,
        node_col: parse_optional_string(o.node_col, "node_col")?,
        features_col: parse_optional_string(o.features_col, "features_col")?,
        tile_nodes: if o.tile_nodes == 0 {
            250_000
        } else {
            o.tile_nodes
        },
        cache_dir: parse_optional_path(o.cache_dir, "cache_dir")?,
        cancellation: Default::default(),
    })
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TgCatalogOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    pub mode: *const c_char,
    pub chunk_nodes: usize,
    pub host_limit_bytes: usize,
}

pub(crate) unsafe fn catalog_options(
    opts: *const TgCatalogOptions,
) -> Result<(LoadMode, usize, PreflightOpts), Error> {
    if opts.is_null() {
        return Ok((LoadMode::Auto, 0, PreflightOpts::default()));
    }
    let opts = unsafe { checked_options(opts, TG_IMPORT_OPTIONS_VERSION, TG_IMPORT_HOST_LIMIT)? };
    let mode = if opts.mode.is_null() {
        LoadMode::Auto
    } else {
        unsafe { cstr_to_str(opts.mode, "mode")? }.parse()?
    };
    Ok((
        mode,
        opts.chunk_nodes,
        PreflightOpts {
            host_limit_bytes: (opts.flags & TG_IMPORT_HOST_LIMIT != 0)
                .then_some(opts.host_limit_bytes),
            ..Default::default()
        },
    ))
}

pub(crate) unsafe fn parse_pg_edge_opts(
    opts: *const TgPgEdgeOptions,
) -> Result<(PgEdgeOpts, LoadMode, PreflightOpts), Error> {
    if opts.is_null() {
        return Ok((
            PgEdgeOpts::default(),
            LoadMode::Auto,
            PreflightOpts::default(),
        ));
    }
    let o = unsafe {
        checked_options(
            opts,
            TG_IMPORT_OPTIONS_VERSION,
            TG_IMPORT_HOST_LIMIT | TG_IMPORT_SCRATCH_LIMIT,
        )?
    };
    let mode = if o.mode.is_null() {
        LoadMode::Auto
    } else {
        unsafe { cstr_to_str(o.mode, "mode")? }.parse()?
    };
    let limits = PreflightOpts {
        host_limit_bytes: (o.flags & TG_IMPORT_HOST_LIMIT != 0).then_some(o.host_limit_bytes),
        scratch_limit_bytes: (o.flags & TG_IMPORT_SCRATCH_LIMIT != 0)
            .then_some(o.scratch_limit_bytes),
        ..Default::default()
    };
    Ok((
        PgEdgeOpts {
            directed: o.directed,
            direct_node_ids: o.direct_node_ids,
            num_nodes_hint: if o.num_nodes_hint == 0 {
                None
            } else {
                Some(o.num_nodes_hint)
            },
            nodes_query: parse_optional_string(o.nodes_query, "nodes_query")?,
            chunk_nodes: if o.chunk_nodes == 0 {
                65_536
            } else {
                o.chunk_nodes
            },
            cache_dir: parse_optional_path(o.cache_dir, "cache_dir")?,
            cancellation: Default::default(),
        },
        mode,
        limits,
    ))
}

pub const TG_BUILD_OPTIONS_VERSION: u32 = 1;
pub const TG_BUILD_DISK_OUTPUT: u32 = 1;

#[repr(C)]
pub struct TgBuildOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    pub top_k: usize,
    pub threshold_tau: f32,
    pub tile_nodes: usize,
    pub neighbors: *const c_char,
    pub work_dir: *const c_char,
    pub out_dir: *const c_char,
}

impl TgBuildOptions {
    pub fn new(top_k: usize, threshold_tau: f32) -> Self {
        Self {
            version: TG_BUILD_OPTIONS_VERSION,
            struct_size: size_of::<Self>() as u32,
            flags: 0,
            top_k,
            threshold_tau,
            tile_nodes: 0,
            neighbors: std::ptr::null(),
            work_dir: std::ptr::null(),
            out_dir: std::ptr::null(),
        }
    }
}

pub(crate) unsafe fn parse_build_opts(
    raw: *const TgBuildOptions,
    default_tau: f32,
) -> Result<BuildOpts, Error> {
    if raw.is_null() {
        return Ok(BuildOpts {
            threshold_tau: default_tau,
            ..Default::default()
        });
    }
    let o = unsafe { checked_options(raw, TG_BUILD_OPTIONS_VERSION, TG_BUILD_DISK_OUTPUT)? };
    let mut opts = BuildOpts::new(o.top_k, o.threshold_tau)
        .with_disk_scanned_output(o.flags & TG_BUILD_DISK_OUTPUT != 0);
    if o.tile_nodes != 0 {
        opts.tile_nodes = o.tile_nodes;
    }
    if let Some(name) = parse_optional_string(o.neighbors, "neighbors")? {
        opts.neighbors = name.parse()?;
    }
    opts.work_dir = parse_optional_path(o.work_dir, "work_dir")?;
    opts.out_dir = parse_optional_path(o.out_dir, "out_dir")?;
    Ok(opts)
}

// Safety follows the four exported functions. Clear the output before
// inspecting the input so every recoverable failure has the same ownership.
