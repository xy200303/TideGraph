//! Pure C99 ABI boundary (`include/tidegraph.h`) for TideGraph.
//!
//! Zero mandatory `TgContext`: `TgGraph` transparently manages both `InMemory` CSR (with internal
//! lazy GPU VRAM cache) and `< 1 MB` `DiskScanned` out-of-core chunked graphs. Every exported
//! `extern "C"` function wraps execution inside [`std::panic::catch_unwind`].

#![allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    linker_messages
)]

mod build;
pub use build::{
    TG_BUILD_DISK_OUTPUT, TG_BUILD_OPTIONS_VERSION, TgBuildOptions, tg_build_cosine_knn,
    tg_build_cosine_knn_f16, tg_build_jaccard, tg_build_minhash,
};
mod arrow_input;
pub use arrow_input::{
    TgArrowEdgeOptions, tg_import_arrow_batch, tg_import_arrow_stream, tg_preflight_arrow_json,
};
mod remote;
pub use remote::*;
mod edits;
pub use edits::{tg_graph_compact_disk, tg_graph_remove_edges_by_id};
mod columns;
use columns::IntoColumn;
mod scores;
pub use scores::*;
mod batches;
pub use batches::*;
mod subgraph;
pub use subgraph::{tg_graph_causal_subgraph_json, tg_graph_context_subgraph_json};
mod sbm;
pub use sbm::tg_graph_sbm_fit;
mod graph_counts;
pub use graph_counts::{tg_graph_edge_counts, tg_graph_stats};

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::Mutex;

use arrow::array::{Array, StructArray};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
use tg_core::{ArrowEdgeOpts, CsvEdgeOpts, Error, FeatureLoadOpts, PgEdgeOpts, RecordBatch};
use tg_distributed::connect_cluster;
use tg_runtime::{
    CatalogSource, EdgeKernelSpec, Engine, ExecutionPlanner, FeatureSet, Graph, GraphSource,
    ImplicitFeatureMap, ImplicitGraph, LinkPredictionMetric, LoadMode, LocalMetaStore,
    NodeFeatureTable, PreflightOpts, PropagateSpec, VectorSet, VizOpts, current_engine,
    decode_roaring, encode_features_csr, encode_roaring, ensure_builtin_backends, export_csv,
    export_graphar, export_html_with, export_ipc, export_node_labels_pg, export_node_scores_pg,
    export_pg, has_object_store_backend, has_postgres_backend, has_redb_backend, import_csv,
    import_csv_with, import_graphar_uri, import_pg, import_typed_edges, list_backends_json,
    load_features_csv, load_features_parquet, load_vectors, load_vectors_pg, preflight_import,
    reset_engine, resolve_engine, set_engine, set_engine_by_name,
};

/// Monotonic FFI call sequence counter coordinating per-thread TLS error buffers with a
/// process-wide fallback for Go goroutines that migrate OS threads between a failing `cgo`
/// call and `tg_last_error_message()`.
static FFI_CALL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static LAST_FFI_ERROR: Mutex<(u64, String)> = Mutex::new((0, String::new()));

struct TlsFfiError {
    err_seq: u64,
    ok_seq: u64,
    buf: Vec<u8>,
}

std::thread_local! {
    static TLS_FFI_ERROR: std::cell::RefCell<TlsFfiError> = const {
        std::cell::RefCell::new(TlsFfiError {
            err_seq: 0,
            ok_seq: 0,
            buf: Vec::new(),
        })
    };
}

fn set_last_error(msg: impl Into<String>) {
    let clean: String = msg.into().chars().filter(|&c| c != '\0').collect();
    let seq = FFI_CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    TLS_FFI_ERROR.with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.err_seq = seq;
        tls.buf.clear();
        tls.buf.extend_from_slice(clean.as_bytes());
        tls.buf.push(0);
    });
    if let Ok(mut slot) = LAST_FFI_ERROR.lock() {
        *slot = (seq, clean);
    }
}

fn mark_call_ok() {
    let seq = FFI_CALL_SEQ.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    TLS_FFI_ERROR.with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.ok_seq = seq;
        tls.buf.clear();
    });
}

/// C-ABI return status codes (`TgStatus`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgStatus {
    /// Operation succeeded.
    Ok = 0,
    /// Null pointer, out-of-range index, or invalid configuration value.
    InvalidArgument = 1,
    /// Disk, CSV, Parquet, or Arrow IPC `mmap` I/O failure.
    IoError = 2,
    /// Explicitly requested GPU or C plugin is not compiled in or physically absent.
    BackendUnavailable = 3,
    /// Distributed Arrow Flight transport or internal runtime error.
    RuntimeError = 4,
    /// Explicitly requested backend does not support the target algorithm (zero silent fallback).
    BackendUnsupported = 5,
    /// The caller cancelled the operation.
    Cancelled = 6,
    /// The operation exceeds a resource budget (host, device or scratch).
    BudgetExceeded = 7,
    /// Unexpected Rust panic intercepted safely at FFI boundary.
    PanicCaught = 99,
}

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

fn resolve_c_engine(eng: TgEngine) -> Result<Engine, Error> {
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

fn resolve_c_lp_metric(m: TgLinkPredictionMetric) -> LinkPredictionMetric {
    match m {
        TgLinkPredictionMetric::CommonNeighbors => LinkPredictionMetric::CommonNeighbors,
        TgLinkPredictionMetric::Jaccard => LinkPredictionMetric::Jaccard,
        TgLinkPredictionMetric::AdamicAdar => LinkPredictionMetric::AdamicAdar,
        TgLinkPredictionMetric::ResourceAllocation => LinkPredictionMetric::ResourceAllocation,
    }
}

/// Opaque FFI handle wrapping unified [`Graph`] (`InMemory` or `DiskScanned`).
pub struct TgGraph {
    inner: Graph,
}

/// Opaque FFI handle wrapping rarity-ordered [`FeatureSet`].
pub struct TgFeatureSet {
    inner: FeatureSet,
}

/// Opaque FFI handle wrapping L2-normalized [`VectorSet`].
pub struct TgVectorSet {
    inner: VectorSet,
}

/// Opaque FFI handle wrapping zero-edge factorized [`ImplicitGraph`].
pub struct TgImplicitGraph {
    inner: ImplicitGraph,
}

/// Opaque FFI handle wrapping embedded pure-Rust `redb` [`LocalMetaStore`].
pub struct TgMetaStore {
    inner: LocalMetaStore,
}

/// Owned `u8` byte buffer allocated by Rust and freed via [`tg_byte_buffer_free`].
#[repr(C)]
pub struct TgByteBuffer {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

pub const TG_IMPORT_OPTIONS_VERSION: u32 = 1;
pub const TG_IMPORT_HOST_LIMIT: u32 = 1;
pub const TG_IMPORT_SCRATCH_LIMIT: u32 = 2;

/// # Safety
/// The non-null pointer must provide two aligned u32 fields. For a recognized
/// revision and sufficient size it must then provide valid fields of T.
/// Each repr(C) options layout starts with version, struct_size and flags.
unsafe fn checked_options<'a, T>(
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

fn map_err_to_status(err: Error) -> TgStatus {
    set_last_error(err.to_string());
    match err {
        Error::Cancelled => TgStatus::Cancelled,
        Error::InvalidArgument(_) | Error::VersionUnavailable { .. } => TgStatus::InvalidArgument,
        Error::Io(_) | Error::Csv(_) | Error::Arrow(_) | Error::Parquet(_) => TgStatus::IoError,
        Error::BackendNotAvailable { .. } => TgStatus::BackendUnavailable,
        Error::BackendUnsupported { .. } => TgStatus::BackendUnsupported,
        Error::BudgetExceeded { .. } => TgStatus::BudgetExceeded,
        Error::Json(_) | Error::Runtime(_) | Error::Internal(_) => TgStatus::RuntimeError,
    }
}

fn ffi_guard<F>(f: F) -> TgStatus
where
    F: FnOnce() -> Result<(), Error>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            mark_call_ok();
            TgStatus::Ok
        }
        Ok(Err(e)) => map_err_to_status(e),
        Err(_) => {
            set_last_error("caught unexpected panic across C-ABI boundary");
            TgStatus::PanicCaught
        }
    }
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, Error> {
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

fn parse_optional_path(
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

fn parse_optional_string(ptr: *const c_char, name: &str) -> Result<Option<String>, Error> {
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

unsafe fn parse_csv_edge_opts(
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

unsafe fn parse_feature_opts(opts: *const TgFeatureLoadOptions) -> Result<FeatureLoadOpts, Error> {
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

static EMPTY: &[u8] = b"\0";

/// Return the message for the most recent failed call, as a NUL-terminated UTF-8 string.
///
/// The returned pointer lives in the calling thread's TLS buffer (never null, immune to concurrent
/// reallocation on other threads) and falls back to the latest global error when a Go goroutine
/// migrates OS threads between the failing `cgo` call and `tg_last_error_message()`.
#[unsafe(no_mangle)]
pub extern "C" fn tg_last_error_message() -> *const c_char {
    catch_unwind(|| {
        TLS_FFI_ERROR.with(|cell| {
            let mut tls = cell.borrow_mut();
            if tls.err_seq > tls.ok_seq && !tls.buf.is_empty() {
                return tls.buf.as_ptr().cast::<c_char>();
            }
            if let Ok(global) = LAST_FFI_ERROR.lock()
                && global.0 > tls.ok_seq
                && !global.1.is_empty()
            {
                tls.buf.clear();
                tls.buf.extend_from_slice(global.1.as_bytes());
                tls.buf.push(0);
                return tls.buf.as_ptr().cast::<c_char>();
            }
            EMPTY.as_ptr().cast::<c_char>()
        })
    })
    .unwrap_or_else(|_| EMPTY.as_ptr().cast())
}

/// Set the process-wide default execution engine (`tg_set_engine`).
#[unsafe(no_mangle)]
pub extern "C" fn tg_set_engine(engine: TgEngine) -> TgStatus {
    ffi_guard(|| {
        if engine == TgEngine::Default {
            reset_engine();
        } else {
            set_engine(resolve_c_engine(engine)?);
        }
        Ok(())
    })
}

/// Clear any process-wide `tg_set_engine` override.
#[unsafe(no_mangle)]
pub extern "C" fn tg_reset_engine() {
    let _ = catch_unwind(AssertUnwindSafe(reset_engine));
}

fn alloc_c_string(text: String) -> Result<*mut c_char, Error> {
    let clean = text.replace('\0', " ");
    CString::new(clean)
        .map(CString::into_raw)
        .map_err(|e| Error::Internal(format!("NUL byte in FFI string: {}", e)))
}

/// Set the process-wide default engine by registered plugin name (e.g. `"cpu"`, `"gpu"`,
/// `"cuda"`, `"wgpu"`, `"distributed"`, `"graphscope"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_set_engine_name(engine_name: *const c_char) -> TgStatus {
    ffi_guard(|| {
        ensure_builtin_backends()?;
        let name = unsafe { cstr_to_str(engine_name, "engine_name")? };
        set_engine_by_name(name)
    })
}

/// Query the currently active engine name on the calling thread (`*out_name` must be freed via [`tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_current_engine_name(out_name: *mut *mut c_char) -> TgStatus {
    ffi_guard(|| {
        if out_name.is_null() {
            return Err(Error::InvalidArgument("null out_name pointer".into()));
        }
        ensure_builtin_backends()?;
        let eng = current_engine()?;
        let raw = alloc_c_string(eng.as_str().to_string())?;
        unsafe {
            *out_name = raw;
        }
        Ok(())
    })
}

/// Serialize all registered backends, availability status, and supported operators as JSON
/// (`*out_json` must be freed via [`tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_list_backends_json(out_json: *mut *mut c_char) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(Error::InvalidArgument("null out_json pointer".into()));
        }
        ensure_builtin_backends()?;
        let json = list_backends_json()?;
        let raw = alloc_c_string(json)?;
        unsafe {
            *out_json = raw;
        }
        Ok(())
    })
}

/// Register a `tg-distributed` peer-to-peer worker cluster in the global `BackendRegistry` under
/// `cluster_name` (pass NULL or `""` for `"distributed"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_connect_cluster(
    peer_addrs: *const *const c_char,
    peer_count: usize,
    cluster_name: *const c_char,
) -> TgStatus {
    ffi_guard(|| {
        if peer_addrs.is_null() || peer_count == 0 {
            return Err(Error::InvalidArgument(
                "peer_addrs must be non-null and peer_count >= 1".into(),
            ));
        }
        let ptr_slice = unsafe { slice::from_raw_parts(peer_addrs, peer_count) };
        let mut peers = Vec::with_capacity(peer_count);
        for &p in ptr_slice {
            let s = unsafe { cstr_to_str(p, "peer_addr")? };
            peers.push(s.to_string());
        }
        let name_opt = parse_optional_string(cluster_name, "cluster_name")?;
        let _ = connect_cluster(peers, name_opt.as_deref())?;
        Ok(())
    })
}

/// Free a heap-allocated NUL-terminated string returned by `tg_current_engine_name` or `tg_list_backends_json`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_string_free(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !s.is_null() {
            unsafe {
                drop(CString::from_raw(s));
            }
        }
    }));
}

/// C layout and calling convention revision, independent of package releases.
/// Zero denotes failure and is never a valid ABI revision.
#[unsafe(no_mangle)]
pub extern "C" fn tg_abi_version() -> u32 {
    catch_unwind(|| 2).unwrap_or(0)
}

/// Version of the linked library, taken from the crate manifest at compile time.
static VERSION_CSTR: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");

/// Return the `tg-ffi` crate version as a NUL-terminated static string.
///
/// The pointer stays valid for the lifetime of the process and is never null, so callers do not
/// free it. The value follows the Cargo manifest, which keeps it in step with the workspace version.
#[unsafe(no_mangle)]
pub extern "C" fn tg_version_string() -> *const c_char {
    catch_unwind(|| VERSION_CSTR.as_ptr().cast::<c_char>()).unwrap_or(std::ptr::null())
}

// ============================================================================
// 1. IMPORT / SCAN / EXPORT EXISTING GRAPHS (`tg_import_*`, `tg_scan_*`, `tg_export_*`)
// ============================================================================

/// Import an existing graph into memory from a CSV/TSV edge list (`src,dst` or `src,dst,weight`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_csv(
    csv_path: *const c_char,
    has_header: bool,
    delimiter: u8,
    directed: bool,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument("null out_graph".into()));
        }
        let path_str = unsafe { cstr_to_str(csv_path, "csv_path")? };
        let delim = if delimiter == 0 { b',' } else { delimiter };
        let g = import_csv(Path::new(path_str), has_header, delim, directed)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Import an existing graph from a CSV/TSV edge list with explicit column names
/// and/or companion `nodes_csv_path` (`opts` may be NULL for defaults).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_csv_ex(
    csv_path: *const c_char,
    opts: *const TgCsvEdgeOptions,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument("null out_graph".into()));
        }
        let path_str = unsafe { cstr_to_str(csv_path, "csv_path")? };
        unsafe {
            *out_graph = ptr::null_mut();
        }
        let (parsed, mode) = unsafe { parse_csv_edge_opts(opts)? };
        let g = import_csv_with(Path::new(path_str), &parsed, mode)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Inspect both CSV loaders without creating a graph or cache. Free with tg_string_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_csv_json(
    csv_path: *const c_char,
    opts: *const TgCsvEdgeOptions,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(Error::InvalidArgument("null out_json".into()));
        }
        unsafe {
            *out_json = ptr::null_mut();
        }
        let path = Path::new(unsafe { cstr_to_str(csv_path, "csv_path")? });
        let (opts, _) = unsafe { parse_csv_edge_opts(opts)? };
        let report = preflight_import(
            GraphSource::Csv { path, opts: &opts },
            &PreflightOpts::default(),
        )?;
        let raw = alloc_c_string(report.to_json()?)?;
        unsafe {
            *out_json = raw;
        }
        Ok(())
    })
}

/// Strings are borrowed for the duration of the call. Null options select Auto.
#[repr(C)]
pub struct TgCatalogOptions {
    pub version: u32,
    pub struct_size: u32,
    pub flags: u32,
    pub mode: *const c_char,
    pub chunk_nodes: usize,
    pub host_limit_bytes: usize,
}

unsafe fn catalog_options(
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

unsafe fn import_catalog(
    path: *const c_char,
    format: &str,
    opts: *const TgCatalogOptions,
    out_graph: *mut *mut TgGraph,
) -> Result<(), Error> {
    if out_graph.is_null() {
        return Err(Error::InvalidArgument("null out_graph".into()));
    }
    unsafe {
        *out_graph = ptr::null_mut();
    }
    let path = Path::new(unsafe { cstr_to_str(path, "path")? });
    let (mode, chunk_nodes, limits) = unsafe { catalog_options(opts)? };
    let source = CatalogSource::from_format(format, path, chunk_nodes)?;
    let inner = ExecutionPlanner::default().import(GraphSource::Catalog(source), mode, &limits)?;
    unsafe {
        *out_graph = Box::into_raw(Box::new(TgGraph { inner }));
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_graphar(
    root_dir: *const c_char,
    opts: *const TgCatalogOptions,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe { import_catalog(root_dir, "graphar", opts, out_graph) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_ipc(
    ipc_path: *const c_char,
    opts: *const TgCatalogOptions,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe { import_catalog(ipc_path, "ipc", opts, out_graph) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_catalog_json(
    path: *const c_char,
    format: *const c_char,
    opts: *const TgCatalogOptions,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(Error::InvalidArgument("null out_json".into()));
        }
        unsafe {
            *out_json = ptr::null_mut();
        }
        let path = Path::new(unsafe { cstr_to_str(path, "path")? });
        let format = unsafe { cstr_to_str(format, "format")? };
        let (_, chunk_nodes, limits) = unsafe { catalog_options(opts)? };
        let source = CatalogSource::from_format(format, path, chunk_nodes)?;
        let report = preflight_import(GraphSource::Catalog(source), &limits)?;
        let raw = alloc_c_string(report.to_json()?)?;
        unsafe {
            *out_json = raw;
        }
        Ok(())
    })
}

/// The C caller owns all columns until this synchronous import returns.
/// Valid non-empty columns must point to initialized, aligned arrays.
unsafe fn import_edge_columns(
    hint: usize,
    endpoints: [*const u32; 2],
    weights: *const f32,
    timestamps_ms: Option<*const i64>,
    num_edges: usize,
    directed: bool,
    out_graph: *mut *mut TgGraph,
) -> tg_core::Result<()> {
    if out_graph.is_null() {
        return Err(Error::InvalidArgument("null out_graph".into()));
    }
    unsafe {
        *out_graph = std::ptr::null_mut();
    }
    unsafe fn borrow<'a, T>(ptr: *const T, len: usize) -> tg_core::Result<&'a [T]> {
        if len == 0 {
            return Ok(&[]);
        }
        if ptr.is_null() || !ptr.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
            return Err(Error::InvalidArgument(
                "null, unaligned or oversized edge column".into(),
            ));
        }
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    }
    let columns = unsafe {
        tg_core::EdgeColumns::new(
            borrow(endpoints[0], num_edges)?,
            borrow(endpoints[1], num_edges)?,
            if weights.is_null() {
                None
            } else {
                Some(borrow(weights, num_edges)?)
            },
            timestamps_ms
                .map(|ptr| borrow(ptr, num_edges))
                .transpose()?,
        )?
    };
    let source = GraphSource::EdgeColumns {
        num_nodes_hint: (hint != 0).then_some(hint),
        columns,
        directed,
    };
    let inner =
        ExecutionPlanner::default().import(source, LoadMode::Full, &PreflightOpts::default())?;
    unsafe {
        *out_graph = Box::into_raw(Box::new(TgGraph { inner }));
    }
    Ok(())
}

/// Import an existing graph from in-memory `(src_ids, dst_ids, weights)` edge arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_edges(
    num_nodes_hint: usize,
    src_ids: *const u32,
    dst_ids: *const u32,
    weights: *const f32,
    num_edges: usize,
    directed: bool,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe {
        import_edge_columns(
            num_nodes_hint,
            [src_ids, dst_ids],
            weights,
            None,
            num_edges,
            directed,
            out_graph,
        )
    })
}

/// Import a temporal graph from `(src, dst, weight, timestamp_ms)` arrays (`tg_import_temporal_edges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_temporal_edges(
    num_nodes_hint: usize,
    src_ids: *const u32,
    dst_ids: *const u32,
    weights: *const f32,
    timestamps_ms: *const i64,
    num_edges: usize,
    directed: bool,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe {
        import_edge_columns(
            num_nodes_hint,
            [src_ids, dst_ids],
            weights,
            Some(timestamps_ms),
            num_edges,
            directed,
            out_graph,
        )
    })
}

/// Import an existing graph directly from CSR arrays (`indptr`, `indices`, `weights`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_csr(
    num_nodes: usize,
    indptr: *const i64,
    indptr_len: usize,
    indices: *const u32,
    weights: *const f32,
    num_edges: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null out_graph in tg_import_csr".into(),
            ));
        }
        unsafe {
            *out_graph = std::ptr::null_mut();
        }
        if indptr.is_null()
            || !indptr.is_aligned()
            || num_nodes > u32::MAX as usize
            || num_nodes.checked_add(1) != Some(indptr_len)
            || indptr_len > isize::MAX as usize / size_of::<i64>()
            || num_edges > isize::MAX as usize / size_of::<u32>()
            || (num_edges > 0
                && (indices.is_null()
                    || weights.is_null()
                    || !indices.is_aligned()
                    || !weights.is_aligned()))
        {
            return Err(Error::InvalidArgument("invalid CSR input arrays".into()));
        }
        // Borrow for this synchronous call. The planner reserves the complete
        // graph before the first copy of any caller-owned column.
        let source = GraphSource::Csr {
            num_nodes,
            indptr: unsafe { slice::from_raw_parts(indptr, indptr_len) },
            indices: if num_edges == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(indices, num_edges) }
            },
            weights: if num_edges == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(weights, num_edges) }
            },
        };
        let g = ExecutionPlanner::default().import(
            source,
            LoadMode::Full,
            &PreflightOpts::default(),
        )?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Export [`TgGraph`] to an Apache GraphAr chunked Parquet directory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_export_graphar(
    graph: *const TgGraph,
    root_dir: *const c_char,
    chunk_nodes: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument("null graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let dir = unsafe { cstr_to_str(root_dir, "root_dir")? };
        export_graphar(g, Path::new(dir), chunk_nodes)
    })
}

/// Export [`TgGraph`] to 64-byte aligned Arrow IPC files.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_export_ipc(graph: *const TgGraph, ipc_path: *const c_char) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument("null graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let path_str = unsafe { cstr_to_str(ipc_path, "ipc_path")? };
        export_ipc(g, Path::new(path_str))
    })
}

/// Export top `max_edges` highest-weight edges of [`TgGraph`] to CSV.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_export_csv(
    graph: *const TgGraph,
    csv_path: *const c_char,
    max_edges: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument("null graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let path_str = unsafe { cstr_to_str(csv_path, "csv_path")? };
        export_csv(g, Path::new(path_str), max_edges)
    })
}

// ============================================================================
// 2. LOAD FEATURES / VECTORS & BUILD GRAPHS (`tg_load_*` -> `tg_build_*`)
// ============================================================================

unsafe fn read_features(
    path: *const c_char,
    opts: *const TgFeatureLoadOptions,
    out: *mut *mut TgFeatureSet,
    load: fn(&Path, &FeatureLoadOpts) -> tg_core::Result<FeatureSet>,
) -> tg_core::Result<()> {
    if out.is_null() {
        return Err(Error::InvalidArgument("null out_features".into()));
    }
    unsafe { out.write(ptr::null_mut()) };
    let parsed = unsafe { parse_feature_opts(opts)? };
    let file = unsafe { cstr_to_str(path, "feature path")? };
    let inner = load(Path::new(file), &parsed)?;
    unsafe { out.write(Box::into_raw(Box::new(TgFeatureSet { inner }))) };
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_load_features_csv(
    path: *const c_char,
    opts: *const TgFeatureLoadOptions,
    out_features: *mut *mut TgFeatureSet,
) -> TgStatus {
    ffi_guard(|| unsafe { read_features(path, opts, out_features, load_features_csv) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_load_features_parquet(
    path: *const c_char,
    opts: *const TgFeatureLoadOptions,
    out_features: *mut *mut TgFeatureSet,
) -> TgStatus {
    ffi_guard(|| unsafe { read_features(path, opts, out_features, load_features_parquet) })
}

/// Encode pre-tokenized integer CSR feature sets into a rarity-ordered [`TgFeatureSet`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_encode_features_csr(
    num_nodes: usize,
    indptr: *const i64,
    indptr_len: usize,
    indices: *const u32,
    indices_len: usize,
    weighted_idf: bool,
    out_features: *mut *mut TgFeatureSet,
) -> TgStatus {
    ffi_guard(|| {
        if indptr.is_null() || out_features.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer passed to tg_encode_features_csr".into(),
            ));
        }
        if indices_len > 0 && indices.is_null() {
            return Err(Error::InvalidArgument(
                "indices pointer is null with non-zero indices_len".into(),
            ));
        }
        let indptr_slice = unsafe { slice::from_raw_parts(indptr, indptr_len) };
        let indices_slice = if indices_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(indices, indices_len) }
        };
        let fs = encode_features_csr(num_nodes, indptr_slice, indices_slice, weighted_idf)?;
        unsafe {
            *out_features = Box::into_raw(Box::new(TgFeatureSet { inner: fs }));
        }
        Ok(())
    })
}

/// Query `(num_nodes, num_features)` from [`TgFeatureSet`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_features_dimensions(
    features: *const TgFeatureSet,
    out_num_nodes: *mut usize,
    out_num_features: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if features.is_null() || out_num_nodes.is_null() || out_num_features.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let fs = unsafe { &(*features).inner };
        unsafe {
            *out_num_nodes = fs.num_nodes();
            *out_num_features = fs.num_features();
        }
        Ok(())
    })
}

/// Query whether a [`TgFeatureSet`] streams Arrow IPC shards on demand from disk.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_features_is_disk_scanned(
    features: *const TgFeatureSet,
    out_disk_scanned: *mut bool,
) -> TgStatus {
    ffi_guard(|| {
        if features.is_null() || out_disk_scanned.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let fs = unsafe { &(*features).inner };
        unsafe {
            *out_disk_scanned = fs.is_disk_scanned();
        }
        Ok(())
    })
}

/// Release a [`TgFeatureSet`] handle. Safe to call with NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_features_free(features: *mut TgFeatureSet) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !features.is_null() {
            unsafe {
                drop(Box::from_raw(features));
            }
        }
    }));
}

/// Load and L2-normalize a row-major `num_nodes x dim` `f32` embedding matrix into [`TgVectorSet`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_load_vectors(
    flat_data: *const f32,
    total_floats: usize,
    dim: usize,
    out_vectors: *mut *mut TgVectorSet,
) -> TgStatus {
    ffi_guard(|| {
        if out_vectors.is_null() {
            return Err(Error::InvalidArgument("null out_vectors".into()));
        }
        if total_floats > 0 && flat_data.is_null() {
            return Err(Error::InvalidArgument("null flat_data".into()));
        }
        let slice_f32 = if total_floats == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(flat_data, total_floats) }
        };
        let vs = load_vectors(slice_f32, dim, None)?;
        unsafe {
            *out_vectors = Box::into_raw(Box::new(TgVectorSet { inner: vs }));
        }
        Ok(())
    })
}

/// Release a [`TgVectorSet`] handle. Safe to call with NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_vectors_free(vectors: *mut TgVectorSet) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vectors.is_null() {
            unsafe {
                drop(Box::from_raw(vectors));
            }
        }
    }));
}

// ============================================================================
// 3. ROUTINE GRAPH PROPERTIES, QUERIES, SUBGRAPHS & ZERO-COPY VIEWS
// ============================================================================

/// Query whether a [`TgGraph`] is backed by `< 1 MB` on-demand disk chunks (`tg_scan_*`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_is_disk_scanned(
    graph: *const TgGraph,
    out_disk_scanned: *mut bool,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_disk_scanned.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        unsafe {
            *out_disk_scanned = g.is_disk_scanned();
        }
        Ok(())
    })
}

/// Query out-degree of `node_id`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_degree(
    graph: *const TgGraph,
    node_id: usize,
    out_degree: *mut u32,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_degree.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let deg = g.degree(node_id)?;
        unsafe {
            *out_degree = deg;
        }
        Ok(())
    })
}

/// Query whether edge `(src, dst)` exists and optionally write its weight (`0.0` if absent).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_has_edge(
    graph: *const TgGraph,
    src: usize,
    dst: usize,
    out_exists: *mut bool,
    out_weight: *mut f32,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_exists.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let maybe_w = g.edge_weight(src, dst)?;
        unsafe {
            *out_exists = maybe_w.is_some();
            if !out_weight.is_null() {
                *out_weight = maybe_w.unwrap_or(0.0);
            }
        }
        Ok(())
    })
}

/// Extract the $k$-hop neighborhood induced subgraph around `seeds` into a new in-memory [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_subgraph(
    graph: *const TgGraph,
    seeds: *const u32,
    seeds_len: usize,
    hops: usize,
    out_subgraph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_subgraph.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        if seeds_len > 0 && seeds.is_null() {
            return Err(Error::InvalidArgument("null seeds pointer".into()));
        }
        let seed_slice = if seeds_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(seeds, seeds_len) }
        };
        let g = unsafe { &(*graph).inner };
        let sub = g.subgraph(seed_slice, hops)?;
        unsafe {
            *out_subgraph = Box::into_raw(Box::new(TgGraph { inner: sub }));
        }
        Ok(())
    })
}

/// Borrow $O(1)$ zero-copy raw CSR pointers (`indptr`, `indices`, `weights`) from an `InMemory` [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_as_raw_csr(
    graph: *const TgGraph,
    out_num_nodes: *mut usize,
    out_num_edges: *mut usize,
    out_indptr: *mut *const i64,
    out_indices: *mut *const u32,
    out_weights: *mut *const f32,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_num_nodes.is_null()
            || out_num_edges.is_null()
            || out_indptr.is_null()
            || out_indices.is_null()
            || out_weights.is_null()
        {
            return Err(Error::InvalidArgument("null output pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let csr = g.as_csr()?;
        unsafe {
            *out_num_nodes = csr.num_nodes;
            *out_num_edges = csr.num_edges();
            *out_indptr = csr.indptr.as_ptr();
            *out_indices = csr.indices.as_ptr();
            *out_weights = csr.weights.as_ptr();
        }
        Ok(())
    })
}

/// Export CSR arrays (`indptr`, `indices`, `weights`) via the Apache Arrow C Data Interface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_export_arrow_csr(
    graph: *const TgGraph,
    out_indptr_array: *mut FFI_ArrowArray,
    out_indptr_schema: *mut FFI_ArrowSchema,
    out_indices_array: *mut FFI_ArrowArray,
    out_indices_schema: *mut FFI_ArrowSchema,
    out_weights_array: *mut FFI_ArrowArray,
    out_weights_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_indptr_array.is_null()
            || out_indptr_schema.is_null()
            || out_indices_array.is_null()
            || out_indices_schema.is_null()
            || out_weights_array.is_null()
            || out_weights_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null Arrow C Data Interface pointer".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let view = g.as_arrow_csr()?;

        let (ip_arr, ip_sch) = to_ffi(&view.indptr.into_data())?;
        let (id_arr, id_sch) = to_ffi(&view.indices.into_data())?;
        let (wt_arr, wt_sch) = to_ffi(&view.weights.into_data())?;

        unsafe {
            *out_indptr_array = ip_arr;
            *out_indptr_schema = ip_sch;
            *out_indices_array = id_arr;
            *out_indices_schema = id_sch;
            *out_weights_array = wt_arr;
            *out_weights_schema = wt_sch;
        }
        Ok(())
    })
}

// ============================================================================
// 4. CENTRALITY & GRAPH MINING ALGORITHMS
// ============================================================================

/// Compute normalized degree centrality on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_degree_centrality(
    graph: *const TgGraph,
    weighted: bool,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_scores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_scores.is_null() || out_scores_schema.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let scores = g.degree_centrality_on(weighted, resolve_c_engine(engine)?)?;
        let scores_column = columns::retain(g.resource_budget(), scores)?;
        unsafe {
            scores_column.publish(out_scores, out_scores_schema);
        }
        Ok(())
    })
}

/// Compute projection-free Personalized PageRank directly on [`TgFeatureSet`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_features_implicit_ppr(
    features: *const TgFeatureSet,
    seed_nodes: *const u32,
    seed_len: usize,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    engine: TgEngine,
    out_node_scores: *mut FFI_ArrowArray,
    out_node_scores_schema: *mut FFI_ArrowSchema,
    out_feature_scores: *mut FFI_ArrowArray,
    out_feature_scores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if features.is_null()
            || seed_nodes.is_null()
            || out_node_scores.is_null()
            || out_node_scores_schema.is_null()
            || out_feature_scores.is_null()
            || out_feature_scores_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_features_implicit_ppr".into(),
            ));
        }
        let fs = unsafe { &(*features).inner };
        let seeds = unsafe { slice::from_raw_parts(seed_nodes, seed_len) };
        let res = fs.implicit_ppr_on(seeds, alpha, max_iters, tol_l1, resolve_c_engine(engine)?)?;
        let node_scores_column = columns::retain(tg_core::process_budget(), res.node_scores)?;
        let feature_scores_column = columns::retain(tg_core::process_budget(), res.entity_scores)?;
        unsafe {
            node_scores_column.publish(out_node_scores, out_node_scores_schema);
            feature_scores_column.publish(out_feature_scores, out_feature_scores_schema);
        }
        Ok(())
    })
}

/// Compute Betweenness Centrality (`k_samples == 0` runs exact Brandes; `> 0` runs pivot sampling).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_betweenness_centrality(
    graph: *const TgGraph,
    k_samples: usize,
    normalized: bool,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_scores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_scores.is_null() || out_scores_schema.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let k_opt = if k_samples == 0 {
            None
        } else {
            Some(k_samples)
        };
        let scores = g.betweenness_centrality_on(k_opt, normalized, resolve_c_engine(engine)?)?;
        let scores_column = columns::retain(g.resource_budget(), scores)?;
        unsafe {
            scores_column.publish(out_scores, out_scores_schema);
        }
        Ok(())
    })
}

/// Compute Closeness (`harmonic == false`) or Harmonic (`harmonic == true`) Centrality.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_closeness_centrality(
    graph: *const TgGraph,
    k_samples: usize,
    harmonic: bool,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_scores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_scores.is_null() || out_scores_schema.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let k_opt = if k_samples == 0 {
            None
        } else {
            Some(k_samples)
        };
        let eng = resolve_c_engine(engine)?;
        let scores = if harmonic {
            g.harmonic_centrality_on(k_opt, eng)?
        } else {
            g.closeness_centrality_on(k_opt, eng)?
        };
        let scores_column = columns::retain(g.resource_budget(), scores)?;
        unsafe {
            scores_column.publish(out_scores, out_scores_schema);
        }
        Ok(())
    })
}

/// Compute Single-Source Shortest Paths (`Delta-Stepping` + `Dijkstra`) from `source`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_sssp(
    graph: *const TgGraph,
    source: u32,
    delta: f32,
    engine: TgEngine,
    out_distances: *mut FFI_ArrowArray,
    out_distances_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_distances.is_null() || out_distances_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_sssp".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let dist = g.sssp_on(source, delta, resolve_c_engine(engine)?)?;
        let distances_column = dist.into_column()?;
        unsafe {
            distances_column.publish(out_distances, out_distances_schema);
        }
        Ok(())
    })
}

/// Compute Weakly Connected Components (`wcc`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_wcc(
    graph: *const TgGraph,
    engine: TgEngine,
    out_components: *mut FFI_ArrowArray,
    out_components_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_components.is_null() || out_components_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_wcc".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let comps = g.wcc_on(resolve_c_engine(engine)?)?;
        let components_column = comps.into_column()?;
        unsafe {
            components_column.publish(out_components, out_components_schema);
        }
        Ok(())
    })
}

/// Compute Strongly Connected Components (`scc`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_scc(
    graph: *const TgGraph,
    engine: TgEngine,
    out_components: *mut FFI_ArrowArray,
    out_components_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_components.is_null() || out_components_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_scc".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let comps = g.scc_on(resolve_c_engine(engine)?)?;
        let components_column = comps.into_column()?;
        unsafe {
            components_column.publish(out_components, out_components_schema);
        }
        Ok(())
    })
}

/// Compute DAG Topological Sort (`toposort`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_toposort(
    graph: *const TgGraph,
    engine: TgEngine,
    out_order: *mut FFI_ArrowArray,
    out_order_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_order.is_null() || out_order_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_toposort".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let order = g.toposort_on(resolve_c_engine(engine)?)?;
        let order_column = order.into_column()?;
        unsafe {
            order_column.publish(out_order, out_order_schema);
        }
        Ok(())
    })
}

/// Compute multi-level Leiden community clustering on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_leiden(
    graph: *const TgGraph,
    resolution: f32,
    engine: TgEngine,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
    out_modularity: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || out_num_communities.is_null()
            || out_modularity.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_leiden".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.leiden_on(
            resolution,
            tg_runtime::QualityObjective::Modularity,
            resolve_c_engine(engine)?,
        )?;
        let labels_column = columns::retain(g.resource_budget(), res.labels)?;
        unsafe {
            labels_column.publish(out_labels, out_labels_schema);
            *out_num_communities = res.num_communities;
            *out_modularity = res.modularity;
        }
        Ok(())
    })
}

/// Compute fast multi-level Louvain community clustering on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_louvain(
    graph: *const TgGraph,
    resolution: f32,
    engine: TgEngine,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
    out_modularity: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || out_num_communities.is_null()
            || out_modularity.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_louvain".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.louvain_on(resolution, resolve_c_engine(engine)?)?;
        let labels_column = columns::retain(g.resource_budget(), res.labels)?;
        unsafe {
            labels_column.publish(out_labels, out_labels_schema);
            *out_num_communities = res.num_communities;
            *out_modularity = res.modularity;
        }
        Ok(())
    })
}

/// Compute parallel weighted Label Propagation (`lpa`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_lpa(
    graph: *const TgGraph,
    max_iters: u32,
    engine: TgEngine,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || out_num_communities.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_lpa".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.lpa_on(max_iters, resolve_c_engine(engine)?)?;
        let labels_column = columns::retain(g.resource_budget(), res.labels)?;
        unsafe {
            labels_column.publish(out_labels, out_labels_schema);
            *out_num_communities = res.num_communities;
        }
        Ok(())
    })
}

/// Compute K-Core decomposition (`k_core`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_k_core(
    graph: *const TgGraph,
    engine: TgEngine,
    out_cores: *mut FFI_ArrowArray,
    out_cores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_cores.is_null() || out_cores_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_k_core".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let cores = g.k_core_on(resolve_c_engine(engine)?)?;
        let cores_column = columns::retain(g.resource_budget(), cores)?;
        unsafe {
            cores_column.publish(out_cores, out_cores_schema);
        }
        Ok(())
    })
}

/// Compute Degree-Ordered DAG triangle counts & local clustering coefficients on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_triangles(
    graph: *const TgGraph,
    engine: TgEngine,
    out_total_triangles: *mut u64,
    out_per_node_triangles: *mut FFI_ArrowArray,
    out_per_node_triangles_schema: *mut FFI_ArrowSchema,
    out_local_clustering: *mut FFI_ArrowArray,
    out_local_clustering_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_total_triangles.is_null()
            || out_per_node_triangles.is_null()
            || out_per_node_triangles_schema.is_null()
            || out_local_clustering.is_null()
            || out_local_clustering_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_triangles".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.triangles_on(resolve_c_engine(engine)?)?;
        let per_node_triangles_column = res.per_node_triangles.into_column()?;
        let local_clustering_column = res.local_clustering.into_column()?;
        unsafe {
            *out_total_triangles = res.total_triangles;
            per_node_triangles_column
                .publish(out_per_node_triangles, out_per_node_triangles_schema);
            local_clustering_column.publish(out_local_clustering, out_local_clustering_schema);
        }
        Ok(())
    })
}

/// Release a [`TgGraph`] handle (and any cached GPU VRAM buffers). Safe to call with NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_free(graph: *mut TgGraph) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !graph.is_null() {
            unsafe {
                drop(Box::from_raw(graph));
            }
        }
    }));
}

// ============================================================================
// 4. TOPOLOGY QUERIES, OPERATORS AND VERTEX NAMES FOR C, C++ AND GO
// ============================================================================

/// Neighbors of `node_id` as parallel `indices` and `weights` buffers (`tg_graph_neighbors`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_neighbors(
    graph: *const TgGraph,
    node_id: usize,
    out_indices: *mut FFI_ArrowArray,
    out_indices_schema: *mut FFI_ArrowSchema,
    out_weights: *mut FFI_ArrowArray,
    out_weights_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_indices.is_null()
            || out_indices_schema.is_null()
            || out_weights.is_null()
            || out_weights_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_neighbors".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let (indices, weights) = g.neighbors(node_id)?;
        let indices_column = columns::retain(g.resource_budget(), indices)?;
        let weights_column = columns::retain(g.resource_budget(), weights)?;
        unsafe {
            indices_column.publish(out_indices, out_indices_schema);
            weights_column.publish(out_weights, out_weights_schema);
        }
        Ok(())
    })
}

/// Degree histogram where entry `d` counts the nodes of degree `d` (`tg_graph_degree_histogram`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_degree_histogram(
    graph: *const TgGraph,
    out_histogram: *mut FFI_ArrowArray,
    out_histogram_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_histogram.is_null() || out_histogram_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_degree_histogram".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let histogram = g.degree_histogram()?;
        let histogram_column = columns::retain(g.resource_budget(), histogram)?;
        unsafe {
            histogram_column.publish(out_histogram, out_histogram_schema);
        }
        Ok(())
    })
}

/// Reversed-edge copy of the graph; isolated vertices keep their ids (`tg_graph_transpose`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_transpose(
    graph: *const TgGraph,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_transpose".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let transposed = g.transpose()?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: transposed }));
        }
        Ok(())
    })
}

/// Subgraph induced by `nodes`; ids outside the graph are rejected (`tg_graph_induced_subgraph`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_induced_subgraph(
    graph: *const TgGraph,
    nodes: *const u32,
    nodes_len: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_induced_subgraph".into(),
            ));
        }
        if nodes_len > 0 && nodes.is_null() {
            return Err(Error::InvalidArgument("null nodes pointer".into()));
        }
        let keep = if nodes_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(nodes, nodes_len) }
        };
        let g = unsafe { &(*graph).inner };
        let sub = g.induced_subgraph(keep)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: sub }));
        }
        Ok(())
    })
}

/// Copy of the graph keeping edges with `weight >= min_weight` (`tg_graph_filter_edges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_filter_edges(
    graph: *const TgGraph,
    min_weight: f32,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_filter_edges".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let filtered = g.filter_edges(min_weight)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: filtered }));
        }
        Ok(())
    })
}

/// Filter edges by their timestamp range.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_filter_time_window(
    graph: *const TgGraph,
    min_ts_ms: i64,
    max_ts_ms: i64,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_filter_time_window".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let sub = g.filter_time_window(min_ts_ms, max_ts_ms)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: sub }));
        }
        Ok(())
    })
}

/// Incrementally insert or update `(src, dst, weight)` edges via the delta overlay (`tg_graph_add_edges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_add_edges(
    graph: *mut TgGraph,
    src_ids: *const u32,
    dst_ids: *const u32,
    weights: *const f32,
    num_edges: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument(
                "null graph pointer in tg_graph_add_edges".into(),
            ));
        }
        if num_edges > 0 && (src_ids.is_null() || dst_ids.is_null()) {
            return Err(Error::InvalidArgument(
                "null src_ids or dst_ids with non-zero num_edges".into(),
            ));
        }
        let mut triples = Vec::with_capacity(num_edges);
        if num_edges > 0 {
            let srcs = unsafe { slice::from_raw_parts(src_ids, num_edges) };
            let dsts = unsafe { slice::from_raw_parts(dst_ids, num_edges) };
            if weights.is_null() {
                for i in 0..num_edges {
                    triples.push((srcs[i], dsts[i], 1.0_f32));
                }
            } else {
                let wts = unsafe { slice::from_raw_parts(weights, num_edges) };
                for i in 0..num_edges {
                    triples.push((srcs[i], dsts[i], wts[i]));
                }
            }
        }
        let g = unsafe { &mut (*graph).inner };
        g.add_edges(&triples)
    })
}

/// Incrementally insert or update timestamped `(src, dst, weight, timestamp_ms)` edges (`tg_graph_add_temporal_edges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_add_temporal_edges(
    graph: *mut TgGraph,
    src_ids: *const u32,
    dst_ids: *const u32,
    weights: *const f32,
    timestamps_ms: *const i64,
    num_edges: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument(
                "null graph pointer in tg_graph_add_temporal_edges".into(),
            ));
        }
        if num_edges > 0 && (src_ids.is_null() || dst_ids.is_null() || timestamps_ms.is_null()) {
            return Err(Error::InvalidArgument(
                "null src_ids, dst_ids, or timestamps_ms with non-zero num_edges".into(),
            ));
        }
        let mut quads = Vec::with_capacity(num_edges);
        if num_edges > 0 {
            let srcs = unsafe { slice::from_raw_parts(src_ids, num_edges) };
            let dsts = unsafe { slice::from_raw_parts(dst_ids, num_edges) };
            let tss = unsafe { slice::from_raw_parts(timestamps_ms, num_edges) };
            if weights.is_null() {
                for i in 0..num_edges {
                    quads.push((srcs[i], dsts[i], 1.0_f32, tss[i]));
                }
            } else {
                let wts = unsafe { slice::from_raw_parts(weights, num_edges) };
                for i in 0..num_edges {
                    quads.push((srcs[i], dsts[i], wts[i], tss[i]));
                }
            }
        }
        let g = unsafe { &mut (*graph).inner };
        g.add_temporal_edges(&quads)
    })
}

/// Incrementally delete `(src, dst)` edges via delta tombstones (`tg_graph_remove_edges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_remove_edges(
    graph: *mut TgGraph,
    src_ids: *const u32,
    dst_ids: *const u32,
    num_edges: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument(
                "null graph pointer in tg_graph_remove_edges".into(),
            ));
        }
        if num_edges > 0 && (src_ids.is_null() || dst_ids.is_null()) {
            return Err(Error::InvalidArgument(
                "null src_ids or dst_ids with non-zero num_edges".into(),
            ));
        }
        let mut pairs = Vec::with_capacity(num_edges);
        if num_edges > 0 {
            let srcs = unsafe { slice::from_raw_parts(src_ids, num_edges) };
            let dsts = unsafe { slice::from_raw_parts(dst_ids, num_edges) };
            for i in 0..num_edges {
                pairs.push((srcs[i], dsts[i]));
            }
        }
        let g = unsafe { &mut (*graph).inner };
        g.remove_edges(&pairs)
    })
}

/// Explicitly compact pending delta edges into the base 64-byte aligned CSR (`tg_graph_compact`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_compact(graph: *mut TgGraph) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument(
                "null graph pointer in tg_graph_compact".into(),
            ));
        }
        let g = unsafe { &mut (*graph).inner };
        g.compact()
    })
}

/// Query number of uncompacted delta entries currently buffered (`tg_graph_pending_delta_edges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_pending_delta_edges(
    graph: *const TgGraph,
    out_pending_edges: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_pending_edges.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_pending_delta_edges".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        unsafe {
            *out_pending_edges = g.pending_delta_edges();
        }
        Ok(())
    })
}

fn mst_options(
    engine: TgEngine,
    algorithm: *const c_char,
) -> Result<tg_runtime::MstOptions, Error> {
    let algorithm = if algorithm.is_null() {
        None
    } else {
        Some(unsafe { cstr_to_str(algorithm, "algorithm")? }.parse()?)
    };
    let engine = match engine {
        TgEngine::Default => None,
        other => Some(resolve_c_engine(other)?),
    };
    Ok(tg_runtime::MstOptions { algorithm, engine })
}

/// Explain without opening an adjacency block. Release the returned JSON with tg_string_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_explain_mst_json(
    graph: *const TgGraph,
    engine: TgEngine,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(Error::InvalidArgument("null MST plan pointer".into()));
        }
        unsafe {
            *out_json = ptr::null_mut();
        }
        if graph.is_null() {
            return Err(Error::InvalidArgument("null MST graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let plan = g.explain_mst(mst_options(engine, algorithm)?)?;
        unsafe {
            *out_json = alloc_c_string(plan.to_json()?)?;
        }
        Ok(())
    })
}

/// One Arrow struct with non-null src, dst and weight children. The consumer
/// owns both top-level release callbacks, independently of the graph handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_mst_run(
    graph: *const TgGraph,
    engine: TgEngine,
    algorithm: *const c_char,
    out_array: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
    out_execution_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        use arrow::datatypes::{DataType, Field};
        use std::sync::Arc;
        if !out_execution_json.is_null() {
            unsafe {
                *out_execution_json = ptr::null_mut();
            }
        }
        if graph.is_null() || out_array.is_null() || out_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_mst_run".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let edges = g.mst_with(mst_options(engine, algorithm)?)?;
        // Interleaved Rust tuples require one column projection. Admit it
        // while the forest is still resident, then transfer all arrays to C.
        let budget = g.resource_budget();
        let mut src = budget.allocate_output(edges.len())?;
        let mut dst = budget.allocate_output(edges.len())?;
        let mut weights = budget.allocate_output(edges.len())?;
        for (i, &(s, d, w)) in edges.iter().enumerate() {
            src[i] = s;
            dst[i] = d;
            weights[i] = w;
        }
        let array = StructArray::try_new(
            vec![
                Field::new("src", DataType::UInt32, false),
                Field::new("dst", DataType::UInt32, false),
                Field::new("weight", DataType::Float32, false),
            ]
            .into(),
            vec![
                Arc::new(src.into_array()),
                Arc::new(dst.into_array()),
                Arc::new(weights.into_array()),
            ],
            None,
        )?;
        let (array, schema) = to_ffi(&array.into_data())?;
        // Finish fallible conversion before releasing either Arrow owner to C.
        if !out_execution_json.is_null() {
            let json = alloc_c_string(edges.execution.to_json()?)?;
            unsafe {
                *out_execution_json = json;
            }
        }
        unsafe {
            ptr::write(out_array, array);
            ptr::write(out_schema, schema);
        }
        Ok(())
    })
}

/// Point-to-point `A*` path search (`tg_graph_astar`).
///
/// When no path exists, `out_found` is set to `false`, `out_distance` to `0` and the path buffer to
/// an empty buffer; the call still returns [`TgStatus::Ok`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_astar(
    graph: *const TgGraph,
    source: u32,
    target: u32,
    engine: TgEngine,
    out_found: *mut bool,
    out_distance: *mut f32,
    out_path: *mut FFI_ArrowArray,
    out_path_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_found.is_null()
            || out_distance.is_null()
            || out_path.is_null()
            || out_path_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_astar".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let found =
            g.astar_with_heuristic_on(source, target, |_| 0.0, resolve_c_engine(engine)?)?;
        let (found, distance, path) = match found {
            Some((distance, path)) => (true, distance, path),
            None => (false, 0., Vec::new()),
        };
        let path_column = columns::retain(g.resource_budget(), path)?;
        unsafe {
            *out_found = found;
            *out_distance = distance;
            path_column.publish(out_path, out_path_schema);
        }
        Ok(())
    })
}

/// Cut vertices whose removal disconnects a component (`tg_graph_articulation_points`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_articulation_points(
    graph: *const TgGraph,
    engine: TgEngine,
    out_points: *mut FFI_ArrowArray,
    out_points_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_points.is_null() || out_points_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_articulation_points".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let points = g.articulation_points_on(resolve_c_engine(engine)?)?;
        let points_column = columns::retain(g.resource_budget(), points)?;
        unsafe {
            points_column.publish(out_points, out_points_schema);
        }
        Ok(())
    })
}

/// Bridge edges as parallel `src` and `dst` buffers (`tg_graph_bridges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bridges(
    graph: *const TgGraph,
    engine: TgEngine,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_bridges".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bridges = g.bridges_on(resolve_c_engine(engine)?)?;
        let mut src = g.resource_budget().allocate_output(bridges.len())?;
        let mut dst = g.resource_budget().allocate_output(bridges.len())?;
        for (i, (u, v)) in bridges.into_iter().enumerate() {
            src[i] = u;
            dst[i] = v;
        }
        let src_column = src.into_column()?;
        let dst_column = dst.into_column()?;
        unsafe {
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
        }
        Ok(())
    })
}

/// Harmonic centrality; `k_samples = 0` runs exact Brandes (`tg_graph_harmonic_centrality`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_harmonic_centrality(
    graph: *const TgGraph,
    k_samples: usize,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_scores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_scores.is_null() || out_scores_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_harmonic_centrality".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let samples = if k_samples == 0 {
            None
        } else {
            Some(k_samples)
        };
        let scores = g.harmonic_centrality_on(samples, resolve_c_engine(engine)?)?;
        let scores_column = columns::retain(g.resource_budget(), scores)?;
        unsafe {
            scores_column.publish(out_scores, out_scores_schema);
        }
        Ok(())
    })
}

/// Local clustering coefficient per node (`tg_graph_clustering_coefficient`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_clustering_coefficient(
    graph: *const TgGraph,
    engine: TgEngine,
    out_coefficients: *mut FFI_ArrowArray,
    out_coefficients_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_coefficients.is_null() || out_coefficients_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_clustering_coefficient".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let coefficients_column = g
            .clustering_coefficient_on(resolve_c_engine(engine)?)?
            .into_column()?;
        unsafe {
            coefficients_column.publish(out_coefficients, out_coefficients_schema);
        }
        Ok(())
    })
}

/// Vertex names loaded from CSV or GraphAr, or an empty list when the graph has none.
///
/// The returned array is owned by the caller and must be released with [`tg_node_names_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_node_names(
    graph: *const TgGraph,
    out_names: *mut *mut *mut c_char,
    out_count: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_names.is_null() || out_count.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_node_names".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let mut pointers: Vec<*mut c_char> = match g.node_names() {
            Some(names) => names
                .iter()
                .map(|name| {
                    // NUL cannot appear in a CString, so replace it before allocating.
                    CString::new(name.replace('\0', " "))
                        .map(CString::into_raw)
                        .unwrap_or(ptr::null_mut())
                })
                .collect(),
            None => Vec::new(),
        };
        let count = pointers.len();
        pointers.shrink_to_fit();
        let raw = Box::into_raw(pointers.into_boxed_slice()) as *mut *mut c_char;
        unsafe {
            *out_count = count;
            *out_names = if count == 0 { ptr::null_mut() } else { raw };
        }
        Ok(())
    })
}

/// Free an array returned by [`tg_graph_node_names`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_node_names_free(names: *mut *mut c_char, count: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if names.is_null() || count == 0 {
            return;
        }
        let slice = unsafe { slice::from_raw_parts_mut(names, count) };
        for pointer in slice.iter_mut() {
            if !pointer.is_null() {
                drop(unsafe { CString::from_raw(*pointer) });
            }
        }
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(names, count)) });
    }));
}

/// Pure zero-compute export of an interactive Cosmograph (`@cosmograph/cosmos`) HTML viewer to `html_path`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_export_html(
    graph: *const TgGraph,
    html_path: *const c_char,
    max_nodes: usize,
    max_edges: usize,
    coords_x: *const f32,
    coords_y: *const f32,
    communities: *const u32,
    node_scores: *const f32,
    attr_len: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument(
                "null graph pointer in tg_export_html".into(),
            ));
        }
        let path_str = unsafe { cstr_to_str(html_path, "html_path")? };
        let g = unsafe { &(*graph).inner };
        let mut opts = VizOpts::new()
            .with_max_nodes(if max_nodes == 0 { 100_000 } else { max_nodes })
            .with_max_edges(if max_edges == 0 { 500_000 } else { max_edges });
        if !coords_x.is_null() || !coords_y.is_null() {
            if coords_x.is_null() || coords_y.is_null() {
                return Err(Error::InvalidArgument(
                    "both coords_x and coords_y must be non-null when passing coordinates".into(),
                ));
            }
            let xs = unsafe { slice::from_raw_parts(coords_x, attr_len) }.to_vec();
            let ys = unsafe { slice::from_raw_parts(coords_y, attr_len) }.to_vec();
            opts = opts.with_coords(xs, ys);
        }
        if !communities.is_null() {
            let cs = unsafe { slice::from_raw_parts(communities, attr_len) }.to_vec();
            opts = opts.with_communities(cs);
        }
        if !node_scores.is_null() {
            let sc = unsafe { slice::from_raw_parts(node_scores, attr_len) }.to_vec();
            opts = opts.with_node_scores(sc);
        }
        export_html_with(g, Path::new(path_str), &opts)
    })
}

/// Explicitly compute 2D Barnes-Hut ForceAtlas2 layout coordinates (`out_x`, `out_y`) for [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_layout_forceatlas2(
    graph: *const TgGraph,
    iterations: u32,
    communities: *const u32,
    communities_len: usize,
    out_x: *mut FFI_ArrowArray,
    out_x_schema: *mut FFI_ArrowSchema,
    out_y: *mut FFI_ArrowArray,
    out_y_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_x.is_null()
            || out_x_schema.is_null()
            || out_y.is_null()
            || out_y_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_layout_forceatlas2".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let comm_slice = if communities.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(communities, communities_len) })
        };
        let layout = g.layout_forceatlas2_with(iterations, comm_slice)?;
        let x_column = columns::retain(g.resource_budget(), layout.x)?;
        let y_column = columns::retain(g.resource_budget(), layout.y)?;
        unsafe {
            x_column.publish(out_x, out_x_schema);
            y_column.publish(out_y, out_y_schema);
        }
        Ok(())
    })
}

/// Build a [`TgGraph`] from JSON-encoded [`NodeFeatureTable`] and [`EdgeKernelSpec`] on `engine`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_build_edges_json(
    nodes_json: *const c_char,
    spec_json: *const c_char,
    engine: TgEngine,
    out_dir: *const c_char,
    work_dir: *const c_char,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null out_graph in tg_build_edges_json".into(),
            ));
        }
        unsafe { *out_graph = std::ptr::null_mut() };
        let nodes_raw = unsafe { cstr_to_str(nodes_json, "nodes_json")? };
        let spec_raw = unsafe { cstr_to_str(spec_json, "spec_json")? };
        let nodes = NodeFeatureTable::from_json(nodes_raw)?;
        let spec = EdgeKernelSpec::from_json(spec_raw)?;
        let eng = resolve_c_engine(engine)?;
        let g = ExecutionPlanner::default().build_edges(
            &nodes,
            &spec,
            eng,
            parse_optional_path(out_dir, "out_dir")?,
            parse_optional_path(work_dir, "work_dir")?,
        )?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Refine, re-orient, filter, and attach Arrow edge attributes over an existing [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_map_edges_kernel_json(
    graph: *const TgGraph,
    nodes_json: *const c_char,
    spec_json: *const c_char,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_map_edges_kernel_json".into(),
            ));
        }
        let spec_raw = unsafe { cstr_to_str(spec_json, "spec_json")? };
        let spec = EdgeKernelSpec::from_json(spec_raw)?;
        let nodes_opt = if nodes_json.is_null() {
            None
        } else {
            let s = unsafe { cstr_to_str(nodes_json, "nodes_json")? };
            if s.trim().is_empty() {
                None
            } else {
                Some(NodeFeatureTable::from_json(s)?)
            }
        };
        let g = unsafe { &(*graph).inner };
        let mapped = g.map_edges_kernel(nodes_opt.as_ref(), &spec)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: mapped }));
        }
        Ok(())
    })
}

/// Run synchronous programmable message passing ([`PropagateSpec`]) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_propagate_json(
    graph: *const TgGraph,
    spec_json: *const c_char,
    engine: TgEngine,
    out_states: *mut FFI_ArrowArray,
    out_states_schema: *mut FFI_ArrowSchema,
    out_channels: *mut usize,
    out_iterations: *mut u32,
    out_residual_l1: *mut f32,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_states.is_null() || out_states_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_propagate_json".into(),
            ));
        }
        let spec_raw = unsafe { cstr_to_str(spec_json, "spec_json")? };
        let mut spec = PropagateSpec::from_json(spec_raw)?;
        if let Some(ref mut nt) = spec.node_features {
            nt.ensure_derived_caches()?;
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.propagate_on(&spec, eng)?;
        let states_column = columns::retain(g.resource_budget(), res.states)?;
        unsafe {
            states_column.publish(out_states, out_states_schema);
            if !out_channels.is_null() {
                *out_channels = res.channels;
            }
            if !out_iterations.is_null() {
                *out_iterations = res.iterations;
            }
            if !out_residual_l1.is_null() {
                *out_residual_l1 = res.residual_l1;
            }
        }
        Ok(())
    })
}

/// Create a zero-edge factorized [`TgImplicitGraph`] ($O(N \cdot D)$ RAM).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_create(
    num_nodes: usize,
    dim: usize,
    query_factors: *const f32,
    query_len: usize,
    key_factors: *const f32,
    key_len: usize,
    feature_map_json: *const c_char,
    out_implicit: *mut *mut TgImplicitGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_implicit.is_null() || (query_len > 0 && query_factors.is_null()) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_implicit_graph_create".into(),
            ));
        }
        let q_slice = if query_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(query_factors, query_len) }
        };
        let k_slice = if key_factors.is_null() || key_len == 0 {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(key_factors, key_len) })
        };
        let fmap = if feature_map_json.is_null() {
            ImplicitFeatureMap::Identity
        } else {
            let s = unsafe { cstr_to_str(feature_map_json, "feature_map_json")? };
            if s.trim().is_empty() {
                ImplicitFeatureMap::Identity
            } else {
                ImplicitFeatureMap::from_json(s)?
            }
        };
        let ig = ImplicitGraph::from_factors(num_nodes, dim, q_slice, k_slice, fmap, None)?;
        unsafe {
            *out_implicit = Box::into_raw(Box::new(TgImplicitGraph { inner: ig }));
        }
        Ok(())
    })
}

/// Materialize the Top-$K$ explicit [`TgGraph`] from a [`TgImplicitGraph`] without $O(N^2)$ memory allocation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_materialize_topk(
    implicit_graph: *const TgImplicitGraph,
    top_k: usize,
    threshold_tau: f32,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if implicit_graph.is_null() || out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_implicit_graph_materialize_topk".into(),
            ));
        }
        let ig = unsafe { &(*implicit_graph).inner };
        let g = ig.materialize_topk(top_k, threshold_tau)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Free a [`TgImplicitGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_free(implicit_graph: *mut TgImplicitGraph) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !implicit_graph.is_null() {
            unsafe {
                drop(Box::from_raw(implicit_graph));
            }
        }
    }));
}

unsafe fn parse_pg_edge_opts(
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

/// Stream a single-pass linear merge of base CSR + pending delta mutations directly to Arrow IPC files.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_compact_to_ipc(
    graph: *const TgGraph,
    ipc_path: *const c_char,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument(
                "null graph in tg_graph_compact_to_ipc".into(),
            ));
        }
        let p = unsafe { cstr_to_str(ipc_path, "ipc_path")? };
        let g = unsafe { &(*graph).inner };
        g.compact_to_ipc(Path::new(p))
    })
}

/// Import an existing graph from PostgreSQL via `COPY (<query>) TO STDOUT (FORMAT BINARY)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_pg(
    dsn: *const c_char,
    query: *const c_char,
    directed: bool,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null out_graph in tg_import_pg".into(),
            ));
        }
        unsafe {
            *out_graph = ptr::null_mut();
        }
        let dsn_s = unsafe { cstr_to_str(dsn, "dsn")? };
        let query_s = unsafe { cstr_to_str(query, "query")? };
        let g = import_pg(dsn_s, query_s, directed)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Import an existing graph from PostgreSQL with [`TgPgEdgeOptions`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_pg_ex(
    dsn: *const c_char,
    query: *const c_char,
    opts: *const TgPgEdgeOptions,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null out_graph in tg_import_pg_ex".into(),
            ));
        }
        unsafe {
            *out_graph = ptr::null_mut();
        }
        let dsn_s = unsafe { cstr_to_str(dsn, "dsn")? };
        let query_s = unsafe { cstr_to_str(query, "query")? };
        let (pg_opts, mode, limits) = unsafe { parse_pg_edge_opts(opts)? };
        let g = ExecutionPlanner::default().import(
            GraphSource::Postgres {
                dsn: dsn_s,
                query: query_s,
                opts: &pg_opts,
            },
            mode,
            &limits,
        )?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Zero timeout performs a local probe without any database access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_pg_json(
    dsn: *const c_char,
    query: *const c_char,
    opts: *const TgPgEdgeOptions,
    explain_timeout_ms: u32,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(Error::InvalidArgument("null out_json".into()));
        }
        unsafe {
            *out_json = ptr::null_mut();
        }
        let dsn = unsafe { cstr_to_str(dsn, "dsn")? };
        let query = unsafe { cstr_to_str(query, "query")? };
        let (pg_opts, _, mut limits) = unsafe { parse_pg_edge_opts(opts)? };
        limits.pg_plan_timeout_ms = (explain_timeout_ms != 0).then_some(explain_timeout_ms);
        let report = preflight_import(
            GraphSource::Postgres {
                dsn,
                query,
                opts: &pg_opts,
            },
            &limits,
        )?;
        let raw = alloc_c_string(report.to_json()?)?;
        unsafe {
            *out_json = raw;
        }
        Ok(())
    })
}

/// Stream `pgvector` or `float4[]` / `float8[]` embeddings from PostgreSQL into [`TgVectorSet`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_load_vectors_pg(
    dsn: *const c_char,
    query: *const c_char,
    out_vectors: *mut *mut TgVectorSet,
    out_num_nodes: *mut usize,
    out_dim: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if out_vectors.is_null() {
            return Err(Error::InvalidArgument(
                "null out_vectors in tg_load_vectors_pg".into(),
            ));
        }
        let dsn_s = unsafe { cstr_to_str(dsn, "dsn")? };
        let query_s = unsafe { cstr_to_str(query, "query")? };
        let vs = load_vectors_pg(dsn_s, query_s)?;
        let n = vs.num_nodes();
        let d = vs.dim();
        unsafe {
            if !out_num_nodes.is_null() {
                *out_num_nodes = n;
            }
            if !out_dim.is_null() {
                *out_dim = d;
            }
            *out_vectors = Box::into_raw(Box::new(TgVectorSet { inner: vs }));
        }
        Ok(())
    })
}

/// Bulk-write edges of `graph` into PostgreSQL `table` via `COPY ... FROM STDIN (FORMAT BINARY)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_export_pg(
    graph: *const TgGraph,
    dsn: *const c_char,
    table: *const c_char,
    out_rows: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument("null graph in tg_export_pg".into()));
        }
        let g = unsafe { &(*graph).inner };
        let dsn_s = unsafe { cstr_to_str(dsn, "dsn")? };
        let table_s = unsafe { cstr_to_str(table, "table")? };
        let rows = export_pg(g, dsn_s, table_s)?;
        if !out_rows.is_null() {
            unsafe {
                *out_rows = rows;
            }
        }
        Ok(())
    })
}

/// Bulk-write per-vertex `f32` scores (`(node_id, score)`) into PostgreSQL `table` via binary `COPY`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_export_node_scores_pg(
    graph: *const TgGraph,
    dsn: *const c_char,
    table: *const c_char,
    scores: *const f32,
    scores_len: usize,
    out_rows: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || (scores.is_null() && scores_len > 0) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_export_node_scores_pg".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let dsn_s = unsafe { cstr_to_str(dsn, "dsn")? };
        let table_s = unsafe { cstr_to_str(table, "table")? };
        let score_slice = if scores_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(scores, scores_len) }
        };
        let rows = export_node_scores_pg(g, dsn_s, table_s, score_slice)?;
        if !out_rows.is_null() {
            unsafe {
                *out_rows = rows;
            }
        }
        Ok(())
    })
}

/// Bulk-write per-vertex `u32` labels (`(node_id, label)`) into PostgreSQL `table` via binary `COPY`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_export_node_labels_pg(
    graph: *const TgGraph,
    dsn: *const c_char,
    table: *const c_char,
    labels: *const u32,
    labels_len: usize,
    out_rows: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || (labels.is_null() && labels_len > 0) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_export_node_labels_pg".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let dsn_s = unsafe { cstr_to_str(dsn, "dsn")? };
        let table_s = unsafe { cstr_to_str(table, "table")? };
        let label_slice = if labels_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(labels, labels_len) }
        };
        let rows = export_node_labels_pg(g, dsn_s, table_s, label_slice)?;
        if !out_rows.is_null() {
            unsafe {
                *out_rows = rows;
            }
        }
        Ok(())
    })
}

fn vec_u8_into_buf(mut v: Vec<u8>) -> TgByteBuffer {
    let buf = TgByteBuffer {
        data: v.as_mut_ptr(),
        len: v.len(),
        cap: v.capacity(),
    };
    std::mem::forget(v);
    buf
}

/// Free a [`TgByteBuffer`] returned by TideGraph FFI calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_byte_buffer_free(buf: TgByteBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.data.is_null() && buf.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(buf.data, buf.len, buf.cap));
            }
        }
    }));
}

/// Return `true` when `libtidegraph_ffi` was compiled with `--features postgres`.
#[unsafe(no_mangle)]
pub extern "C" fn tg_has_postgres_backend() -> bool {
    catch_unwind(has_postgres_backend).unwrap_or(false)
}

/// Return `true` when `libtidegraph_ffi` was compiled with `--features redb`.
#[unsafe(no_mangle)]
pub extern "C" fn tg_has_redb_backend() -> bool {
    catch_unwind(has_redb_backend).unwrap_or(false)
}

/// Return `true` when `libtidegraph_ffi` was compiled with `--features object-store`.
#[unsafe(no_mangle)]
pub extern "C" fn tg_has_object_store_backend() -> bool {
    catch_unwind(has_object_store_backend).unwrap_or(false)
}

/// Import an Apache GraphAr `gar/v1` graph directly from an `object_store` URI (`--features object-store`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_graphar_uri(
    uri: *const c_char,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null out_graph in tg_import_graphar_uri".into(),
            ));
        }
        let uri_s = unsafe { cstr_to_str(uri, "uri")? };
        let g = import_graphar_uri(uri_s)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Import an in-memory graph with compact 16-bit vertex types, 16-bit edge types, and 64-bit `edge_seq_id`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_import_typed_edges(
    num_nodes_hint: usize,
    src_ids: *const u32,
    dst_ids: *const u32,
    weights: *const f32,
    edge_types: *const u16,
    edge_seq_ids: *const i64,
    num_edges: usize,
    node_types: *const u16,
    node_types_len: usize,
    directed: bool,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null()
            || (num_edges > 0 && (src_ids.is_null() || dst_ids.is_null()))
            || (node_types_len > 0 && node_types.is_null())
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_import_typed_edges".into(),
            ));
        }
        let srcs = if num_edges == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(src_ids, num_edges) }
        };
        let dsts = if num_edges == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(dst_ids, num_edges) }
        };
        let wts = if num_edges == 0 || weights.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(weights, num_edges) })
        };
        let ets = if num_edges == 0 || edge_types.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(edge_types, num_edges) })
        };
        let seqs = if num_edges == 0 || edge_seq_ids.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(edge_seq_ids, num_edges) })
        };

        let mut tuples = Vec::with_capacity(num_edges);
        for i in 0..num_edges {
            let w = wts.map_or(1.0_f32, |s| s[i]);
            let et = ets.map_or(0_u16, |s| s[i]);
            let sq = seqs.map_or(0_i64, |s| s[i]);
            tuples.push((srcs[i], dsts[i], w, et, sq));
        }
        let nt_vec = if node_types_len == 0 {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(node_types, node_types_len) }.to_vec())
        };
        let hint = (num_nodes_hint > 0).then_some(num_nodes_hint);
        let g = import_typed_edges(hint, &tuples, nt_vec, directed)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: g }));
        }
        Ok(())
    })
}

/// Incrementally insert or overwrite typed provenance edges `(src, dst, weight, edge_type, edge_seq_id)` in $O(1)$ per edge.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_add_typed_edges(
    graph: *mut TgGraph,
    src_ids: *const u32,
    dst_ids: *const u32,
    weights: *const f32,
    edge_types: *const u16,
    edge_seq_ids: *const i64,
    num_edges: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || (num_edges > 0 && (src_ids.is_null() || dst_ids.is_null())) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_add_typed_edges".into(),
            ));
        }
        if num_edges == 0 {
            return Ok(());
        }
        let srcs = unsafe { slice::from_raw_parts(src_ids, num_edges) };
        let dsts = unsafe { slice::from_raw_parts(dst_ids, num_edges) };
        let wts =
            (!weights.is_null()).then(|| unsafe { slice::from_raw_parts(weights, num_edges) });
        let ets = (!edge_types.is_null())
            .then(|| unsafe { slice::from_raw_parts(edge_types, num_edges) });
        let seqs = (!edge_seq_ids.is_null())
            .then(|| unsafe { slice::from_raw_parts(edge_seq_ids, num_edges) });

        let mut tuples = Vec::with_capacity(num_edges);
        for i in 0..num_edges {
            tuples.push((
                srcs[i],
                dsts[i],
                wts.map_or(1.0_f32, |s| s[i]),
                ets.map_or(0_u16, |s| s[i]),
                seqs.map_or(0_i64, |s| s[i]),
            ));
        }
        let g = unsafe { &mut (*graph).inner };
        g.add_typed_edges(&tuples)
    })
}

/// Set or override compact 16-bit vertex types `(node_id, node_type)` on `graph`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_set_node_types(
    graph: *mut TgGraph,
    node_ids: *const u32,
    node_types: *const u16,
    count: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || (count > 0 && (node_ids.is_null() || node_types.is_null())) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_set_node_types".into(),
            ));
        }
        if count == 0 {
            return Ok(());
        }
        let ids = unsafe { slice::from_raw_parts(node_ids, count) };
        let nts = unsafe { slice::from_raw_parts(node_types, count) };
        let pairs: Vec<(u32, u16)> = ids.iter().copied().zip(nts.iter().copied()).collect();
        let g = unsafe { &mut (*graph).inner };
        g.set_node_types(&pairs)
    })
}

/// Serialize `u32` vertex IDs into standard portable 32-bit `RoaringBitmap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_encode_roaring(
    nodes: *const u32,
    nodes_len: usize,
    out_bytes: *mut TgByteBuffer,
) -> TgStatus {
    ffi_guard(|| {
        if out_bytes.is_null() || (nodes.is_null() && nodes_len > 0) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_encode_roaring".into(),
            ));
        }
        let slice = if nodes_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(nodes, nodes_len) }
        };
        let encoded = encode_roaring(slice)?;
        unsafe {
            *out_bytes = vec_u8_into_buf(encoded);
        }
        Ok(())
    })
}

/// Deserialize standard portable 32-bit `RoaringBitmap` bytes into sorted `u32` vertex IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_decode_roaring(
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_nodes: *mut FFI_ArrowArray,
    out_nodes_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if out_nodes.is_null()
            || out_nodes_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
        {
            return Err(Error::InvalidArgument(
                "null or empty buffer in tg_decode_roaring".into(),
            ));
        }
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let nodes = decode_roaring(bytes)?;
        let nodes_column = columns::retain(tg_core::process_budget(), nodes)?;
        unsafe {
            nodes_column.publish(out_nodes, out_nodes_schema);
        }
        Ok(())
    })
}

/// Extract induced subgraph over vertices present in portable `RoaringBitmap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_filter_nodes_roaring(
    graph: *const TgGraph,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_graph.is_null() || roaring_bytes.is_null() || bytes_len == 0 {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_filter_nodes_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let sub = g.filter_nodes_roaring(bytes)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: sub }));
        }
        Ok(())
    })
}

/// Extract $k$-hop neighborhood subgraph around `seeds` restricted strictly to `roaring_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_subgraph_roaring(
    graph: *const TgGraph,
    seeds: *const u32,
    seeds_len: usize,
    hops: usize,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_graph.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
            || (seeds.is_null() && seeds_len > 0)
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_subgraph_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let seed_slice = if seeds_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(seeds, seeds_len) }
        };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let sub = g.subgraph_roaring(seed_slice, hops, bytes)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: sub }));
        }
        Ok(())
    })
}

/// Breadth-First Search hop distances restricted strictly to vertices in `roaring_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bfs_roaring(
    graph: *const TgGraph,
    source: u32,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_hops: *mut FFI_ArrowArray,
    out_hops_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_hops.is_null()
            || out_hops_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_bfs_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let hops = g.bfs_roaring(source, bytes)?;
        let hops_column = columns::retain(g.resource_budget(), hops)?;
        unsafe {
            hops_column.publish(out_hops, out_hops_schema);
        }
        Ok(())
    })
}

/// Leiden community detection restricted to vertices in `roaring_bytes` (`u32::MAX` outside).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_leiden_roaring(
    graph: *const TgGraph,
    resolution: f32,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
    out_modularity: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_leiden_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let res = g.leiden_roaring(resolution, bytes)?;
        let labels_column = columns::retain(g.resource_budget(), res.labels)?;
        unsafe {
            if !out_num_communities.is_null() {
                *out_num_communities = res.num_communities;
            }
            if !out_modularity.is_null() {
                *out_modularity = res.modularity;
            }
            labels_column.publish(out_labels, out_labels_schema);
        }
        Ok(())
    })
}

/// Open or create an embedded pure-Rust `redb` [`TgMetaStore`] at `db_path` (`--features redb`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_store_open(
    db_path: *const c_char,
    out_store: *mut *mut TgMetaStore,
) -> TgStatus {
    ffi_guard(|| {
        if out_store.is_null() {
            return Err(Error::InvalidArgument(
                "null out_store in tg_meta_store_open".into(),
            ));
        }
        let p = unsafe { cstr_to_str(db_path, "db_path")? };
        let store = LocalMetaStore::open(Path::new(p))?;
        unsafe {
            *out_store = Box::into_raw(Box::new(TgMetaStore { inner: store }));
        }
        Ok(())
    })
}

/// Free a [`TgMetaStore`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_store_free(store: *mut TgMetaStore) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !store.is_null() {
            unsafe {
                drop(Box::from_raw(store));
            }
        }
    }));
}

/// Intern external string/UUID vertex keys into dense `0..N-1` `u32` IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_intern_nodes(
    store: *const TgMetaStore,
    keys: *const *const c_char,
    keys_len: usize,
    out_ids: *mut FFI_ArrowArray,
    out_ids_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null()
            || out_ids.is_null()
            || out_ids_schema.is_null()
            || (keys.is_null() && keys_len > 0)
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_intern_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let mut refs = Vec::with_capacity(keys_len);
        if keys_len > 0 {
            let ptrs = unsafe { slice::from_raw_parts(keys, keys_len) };
            for &kp in ptrs {
                refs.push(unsafe { cstr_to_str(kp, "key")? });
            }
        }
        let ids = s.intern_nodes(&refs)?;
        let ids_column = columns::retain(tg_core::process_budget(), ids)?;
        unsafe {
            ids_column.publish(out_ids, out_ids_schema);
        }
        Ok(())
    })
}

/// Resolve an external vertex key to its dense `u32` ID (`*out_found == false` if absent).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_lookup_id(
    store: *const TgMetaStore,
    key: *const c_char,
    out_found: *mut bool,
    out_id: *mut u32,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_found.is_null() || out_id.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_lookup_id".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let k = unsafe { cstr_to_str(key, "key")? };
        match s.lookup_id(k)? {
            Some(id) => unsafe {
                *out_found = true;
                *out_id = id;
            },
            None => unsafe {
                *out_found = false;
                *out_id = 0;
            },
        }
        Ok(())
    })
}

/// Resolve a dense `u32` vertex ID back to its external key (`*out_key` freed via [`tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_lookup_key(
    store: *const TgMetaStore,
    node_id: u32,
    out_found: *mut bool,
    out_key: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_found.is_null() || out_key.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_lookup_key".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        match s.lookup_key(node_id)? {
            Some(k) => {
                let raw = alloc_c_string(k)?;
                unsafe {
                    *out_found = true;
                    *out_key = raw;
                }
            }
            None => unsafe {
                *out_found = false;
                *out_key = ptr::null_mut();
            },
        }
        Ok(())
    })
}

/// Total number of unique vertices currently interned in `store`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_num_nodes(
    store: *const TgMetaStore,
    out_num_nodes: *mut u32,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_num_nodes.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_num_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let count = s.num_interned_nodes()?;
        unsafe {
            *out_num_nodes = count;
        }
        Ok(())
    })
}

/// Persist the latest upstream change sequence (`last_seq_id`) and optional snapshot file path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_set_watermark(
    store: *const TgMetaStore,
    graph_name: *const c_char,
    last_seq_id: i64,
    snapshot_path: *const c_char,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() {
            return Err(Error::InvalidArgument(
                "null store in tg_meta_set_watermark".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let gname = unsafe { cstr_to_str(graph_name, "graph_name")? };
        let snap = parse_optional_string(snapshot_path, "snapshot_path")?;
        s.set_watermark(gname, last_seq_id, snap.as_deref())
    })
}

/// Read persisted watermark JSON for `graph_name` (`*out_json == NULL` if absent; free via [`tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_get_watermark_json(
    store: *const TgMetaStore,
    graph_name: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_json.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_get_watermark_json".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let gname = unsafe { cstr_to_str(graph_name, "graph_name")? };
        match s.get_watermark(gname)? {
            Some(wm) => {
                let json = serde_json::to_string(&wm).map_err(|e| {
                    Error::InvalidArgument(format!("failed to serialize watermark JSON: {}", e))
                })?;
                let raw = alloc_c_string(json)?;
                unsafe {
                    *out_json = raw;
                }
            }
            None => unsafe {
                *out_json = ptr::null_mut();
            },
        }
        Ok(())
    })
}

/// Intern external string/UUID vertex keys scoped to multi-tenant `space_id`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_intern_space_nodes(
    store: *const TgMetaStore,
    space_id: *const c_char,
    keys: *const *const c_char,
    keys_len: usize,
    out_ids: *mut FFI_ArrowArray,
    out_ids_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null()
            || out_ids.is_null()
            || out_ids_schema.is_null()
            || (keys_len > 0 && keys.is_null())
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_intern_space_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let sid = unsafe { cstr_to_str(space_id, "space_id")? };
        let mut refs = Vec::with_capacity(keys_len);
        if keys_len > 0 {
            let raw_slice = unsafe { slice::from_raw_parts(keys, keys_len) };
            for &ptr_k in raw_slice {
                refs.push(unsafe { cstr_to_str(ptr_k, "keys[i]")? });
            }
        }
        let ids = s.intern_space_nodes(sid, &refs)?;
        let ids_column = columns::retain(tg_core::process_budget(), ids)?;
        unsafe {
            ids_column.publish(out_ids, out_ids_schema);
        }
        Ok(())
    })
}

/// Batch-resolve `ids` (`u32`) back to external vertex keys inside `space_id` (`O(K log N)`).
/// Free `*out_keys` via [`tg_node_names_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_resolve_space_nodes(
    store: *const TgMetaStore,
    space_id: *const c_char,
    ids: *const u32,
    ids_len: usize,
    out_keys: *mut *mut *mut c_char,
    out_count: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null()
            || out_keys.is_null()
            || out_count.is_null()
            || (ids_len > 0 && ids.is_null())
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_resolve_space_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let sid = unsafe { cstr_to_str(space_id, "space_id")? };
        let id_slice = if ids_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(ids, ids_len) }
        };
        let keys = s.resolve_space_nodes(sid, id_slice)?;
        let count = keys.len();
        if count == 0 {
            unsafe {
                *out_count = 0;
                *out_keys = ptr::null_mut();
            }
            return Ok(());
        }
        let mut pointers: Vec<*mut c_char> = keys
            .into_iter()
            .map(|k| {
                CString::new(k.replace('\0', " "))
                    .map(CString::into_raw)
                    .unwrap_or(ptr::null_mut())
            })
            .collect();
        pointers.shrink_to_fit();
        let raw = Box::into_raw(pointers.into_boxed_slice()) as *mut *mut c_char;
        unsafe {
            *out_count = count;
            *out_keys = raw;
        }
        Ok(())
    })
}

/// Single-source negative-weight shortest paths + reachable negative-cycle detection (`bellman_ford`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bellman_ford(
    graph: *const TgGraph,
    source: u32,
    engine: TgEngine,
    out_has_negative_cycle: *mut bool,
    out_distances: *mut FFI_ArrowArray,
    out_distances_schema: *mut FFI_ArrowSchema,
    out_predecessors: *mut FFI_ArrowArray,
    out_predecessors_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_has_negative_cycle.is_null()
            || out_distances.is_null()
            || out_distances_schema.is_null()
            || out_predecessors.is_null()
            || out_predecessors_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_bellman_ford".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.bellman_ford_on(source, eng)?;
        let distances_column = columns::retain(g.resource_budget(), res.distances)?;
        let predecessors_column = columns::retain(g.resource_budget(), res.predecessors)?;
        unsafe {
            *out_has_negative_cycle = res.has_negative_cycle;
            distances_column.publish(out_distances, out_distances_schema);
            predecessors_column.publish(out_predecessors, out_predecessors_schema);
        }
        Ok(())
    })
}

/// Yen's Top-$K$ loopless simple shortest paths packed into CSR-style flat buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_k_shortest_paths(
    graph: *const TgGraph,
    source: u32,
    target: u32,
    k: usize,
    engine: TgEngine,
    out_distances: *mut FFI_ArrowArray,
    out_distances_schema: *mut FFI_ArrowSchema,
    out_path_offsets: *mut FFI_ArrowArray,
    out_path_offsets_schema: *mut FFI_ArrowSchema,
    out_path_nodes: *mut FFI_ArrowArray,
    out_path_nodes_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_distances.is_null()
            || out_distances_schema.is_null()
            || out_path_offsets.is_null()
            || out_path_offsets_schema.is_null()
            || out_path_nodes.is_null()
            || out_path_nodes_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_k_shortest_paths".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let paths = g.k_shortest_paths_on(source, target, k, eng)?;
        let budget = g.resource_budget();
        let overflow = || Error::InvalidArgument("path columns exceed UInt32 range".into());
        let total_nodes = paths
            .iter()
            .try_fold(0u32, |count, p| {
                count.checked_add(u32::try_from(p.nodes.len()).ok()?)
            })
            .ok_or_else(overflow)?;
        let mut distances = budget.allocate_output(paths.len())?;
        let mut indptr =
            budget.allocate_output::<u32>(paths.len().checked_add(1).ok_or_else(overflow)?)?;
        let mut flat_nodes = budget.allocate_output(total_nodes as usize)?;
        for (i, p) in paths.into_iter().enumerate() {
            distances[i] = p.distance;
            let start = indptr[i] as usize;
            let end = start + p.nodes.len();
            flat_nodes[start..end].copy_from_slice(&p.nodes);
            indptr[i + 1] = end as u32;
        }
        let distances_column = distances.into_column()?;
        let path_offsets_column = indptr.into_column()?;
        let path_nodes_column = flat_nodes.into_column()?;
        unsafe {
            distances_column.publish(out_distances, out_distances_schema);
            path_offsets_column.publish(out_path_offsets, out_path_offsets_schema);
            path_nodes_column.publish(out_path_nodes, out_path_nodes_schema);
        }
        Ok(())
    })
}

/// Iterative cycle witness extraction (`*out_has_cycle == false` when acyclic).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_find_cycle(
    graph: *const TgGraph,
    has_source: bool,
    source: u32,
    engine: TgEngine,
    out_has_cycle: *mut bool,
    out_cycle: *mut FFI_ArrowArray,
    out_cycle_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_has_cycle.is_null()
            || out_cycle.is_null()
            || out_cycle_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_find_cycle".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let src_opt = has_source.then_some(source);
        let cycle = g.find_cycle_on(src_opt, eng)?;
        let found = cycle.is_some();
        let nodes = cycle.unwrap_or_default();
        let cycle_column = columns::retain(g.resource_budget(), nodes)?;
        unsafe {
            *out_has_cycle = found;
            cycle_column.publish(out_cycle, out_cycle_schema);
        }
        Ok(())
    })
}

/// Dinic maximum `s-t` flow and minimum `s-t` cut partition (`1` for `S`, `0` for `V \ S`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_max_flow(
    graph: *const TgGraph,
    source: u32,
    sink: u32,
    engine: TgEngine,
    out_max_flow: *mut f64,
    out_source_partition: *mut FFI_ArrowArray,
    out_source_partition_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_max_flow.is_null()
            || out_source_partition.is_null()
            || out_source_partition_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_max_flow".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.max_flow_on(source, sink, eng)?;
        let mut part = g
            .resource_budget()
            .allocate_output(res.source_partition.len())?;
        for (slot, value) in part.iter_mut().zip(res.source_partition) {
            *slot = u8::from(value);
        }
        let source_partition_column = part.into_column()?;
        unsafe {
            *out_max_flow = res.max_flow;
            source_partition_column.publish(out_source_partition, out_source_partition_schema);
        }
        Ok(())
    })
}

/// Wang-Cheng triangle-support K-Truss edge decomposition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_k_truss(
    graph: *const TgGraph,
    engine: TgEngine,
    out_max_truss: *mut u32,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
    out_trussness: *mut FFI_ArrowArray,
    out_trussness_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_max_truss.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
            || out_trussness.is_null()
            || out_trussness_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_k_truss".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.k_truss_on(eng)?;
        let m = res.edges.len();
        let mut src = g.resource_budget().allocate_output(m)?;
        let mut dst = g.resource_budget().allocate_output(m)?;
        let mut truss = g.resource_budget().allocate_output(m)?;
        for (i, e) in res.edges.into_iter().enumerate() {
            src[i] = e.src;
            dst[i] = e.dst;
            truss[i] = e.trussness;
        }
        let src_column = src.into_column()?;
        let dst_column = dst.into_column()?;
        let trussness_column = truss.into_column()?;
        unsafe {
            *out_max_truss = res.max_truss;
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
            trussness_column.publish(out_trussness, out_trussness_schema);
        }
        Ok(())
    })
}

/// Welsh-Powell degree-descending greedy proper vertex coloring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_greedy_coloring(
    graph: *const TgGraph,
    engine: TgEngine,
    out_num_colors: *mut u32,
    out_colors: *mut FFI_ArrowArray,
    out_colors_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_num_colors.is_null()
            || out_colors.is_null()
            || out_colors_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_greedy_coloring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.greedy_coloring_on(eng)?;
        let colors_column = columns::retain(g.resource_budget(), res.colors)?;
        unsafe {
            *out_num_colors = res.num_colors;
            colors_column.publish(out_colors, out_colors_schema);
        }
        Ok(())
    })
}

/// Parallel topological link prediction scores over `(src_ids[i], dst_ids[i])` candidate pairs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_link_prediction(
    graph: *const TgGraph,
    src_ids: *const u32,
    dst_ids: *const u32,
    num_pairs: usize,
    metric: TgLinkPredictionMetric,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_scores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_scores.is_null()
            || out_scores_schema.is_null()
            || (num_pairs > 0 && (src_ids.is_null() || dst_ids.is_null()))
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_link_prediction".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let m = resolve_c_lp_metric(metric);
        let pairs: Vec<(u32, u32)> = if num_pairs == 0 {
            Vec::new()
        } else {
            let s = unsafe { slice::from_raw_parts(src_ids, num_pairs) };
            let d = unsafe { slice::from_raw_parts(dst_ids, num_pairs) };
            s.iter().copied().zip(d.iter().copied()).collect()
        };
        let scores = g.link_prediction_on(&pairs, m, eng)?;
        let scores_column = columns::retain(g.resource_budget(), scores)?;
        unsafe {
            scores_column.publish(out_scores, out_scores_schema);
        }
        Ok(())
    })
}

/// Edmonds Blossom general-graph maximum-weight matching.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_max_weight_matching(
    graph: *const TgGraph,
    max_cardinality: bool,
    engine: TgEngine,
    out_total_weight: *mut f64,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
    out_weights: *mut FFI_ArrowArray,
    out_weights_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_total_weight.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
            || out_weights.is_null()
            || out_weights_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_max_weight_matching".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.max_weight_matching_on(max_cardinality, eng)?;
        let (src_column, dst_column, weights_column) =
            columns::weighted_edges(g.resource_budget(), res.pairs)?;
        unsafe {
            *out_total_weight = res.total_weight;
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
            weights_column.publish(out_weights, out_weights_schema);
        }
        Ok(())
    })
}

/// Kou-Markowsky-Berman 2-approximation Steiner Minimum Tree over `terminals`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_steiner_tree(
    graph: *const TgGraph,
    terminals: *const u32,
    terminals_len: usize,
    engine: TgEngine,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
    out_weights: *mut FFI_ArrowArray,
    out_weights_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
            || out_weights.is_null()
            || out_weights_schema.is_null()
            || (terminals_len > 0 && terminals.is_null())
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_steiner_tree".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let term_slice = if terminals_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(terminals, terminals_len) }
        };
        let edges = g.steiner_tree_on(term_slice, eng)?;
        let (src_column, dst_column, weights_column) =
            columns::weighted_edges(g.resource_budget(), edges)?;
        unsafe {
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
            weights_column.publish(out_weights, out_weights_schema);
        }
        Ok(())
    })
}

/// Fit an Exponential Random Graph Model (`ERGM`) from JSON [`ErgmFitOpts`], writing JSON
/// [`ErgmFitResult`] into `*out_result_json` (free via `tg_string_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ergm_fit_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    engine: TgEngine,
    out_result_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || opts_json.is_null() || out_result_json.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_ergm_fit_json".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let opts_str = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let eng = resolve_c_engine(engine)?;
        let json_out = g.ergm_fit_json(opts_str, eng)?;
        let c_str = CString::new(json_out)
            .map_err(|_| Error::InvalidArgument("ErgmFitResult contained interior NUL".into()))?;
        unsafe {
            *out_result_json = c_str.into_raw();
        }
        Ok(())
    })
}

/// Simulate a new binary simple [`TgGraph`] from an Exponential Random Graph Model via Tie-No-Tie (`TNT`) MCMC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ergm_simulate_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    engine: TgEngine,
    out_sim_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || opts_json.is_null() || out_sim_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_ergm_simulate_json".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let opts_str = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let eng = resolve_c_engine(engine)?;
        let sim_g = g.ergm_simulate_json(opts_str, eng)?;
        unsafe {
            *out_sim_graph = Box::into_raw(Box::new(TgGraph { inner: sim_g }));
        }
        Ok(())
    })
}

/// Evaluate ERGM Goodness-of-Fit diagnostics (`ergm_gof`) from JSON [`ErgmGofOpts`], writing JSON
/// [`ErgmGofResult`] into `*out_result_json` (free via `tg_string_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ergm_gof_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    engine: TgEngine,
    out_result_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || opts_json.is_null() || out_result_json.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_ergm_gof_json".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let opts_str = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let eng = resolve_c_engine(engine)?;
        let json_out = g.ergm_gof_json(opts_str, eng)?;
        let c_str = CString::new(json_out)
            .map_err(|_| Error::InvalidArgument("ErgmGofResult contained interior NUL".into()))?;
        unsafe {
            *out_result_json = c_str.into_raw();
        }
        Ok(())
    })
}
