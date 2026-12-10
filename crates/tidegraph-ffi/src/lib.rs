//! Pure C99 ABI boundary (`include/tidegraph.h`) for TideGraph.
//!
//! Every exported `extern "C"` function wraps execution inside [`std::panic::catch_unwind`] so no
//! Rust panic can ever unwind across the FFI boundary into Go, Python, or C++ hosts.

#![allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    linker_messages
)]

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::slice;

use arrow::array::Array;
use arrow::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use tidegraph_analytics::AnalyticsBackend;
use tidegraph_core::{
    load_edges_csv, load_entity_sets_csv, load_graphar, save_graphar, to_csv_top_edges,
    BipartiteEntitySets, CsrSimGraph, TideGraphError,
};
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{ClusterMode, Context, ContextConfig, JaccardBuildOptions};

thread_local! {
    static LAST_FFI_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(msg: impl Into<String>) {
    let clean = msg.into().replace('\0', " ");
    if let Ok(cstr) = CString::new(clean) {
        LAST_FFI_ERROR.with(|slot| {
            *slot.borrow_mut() = cstr;
        });
    }
}

/// C-ABI return status codes (`TgStatus`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgStatus {
    /// Operation succeeded.
    Ok = 0,
    /// Null pointer, out-of-range index, or invalid configuration value.
    InvalidArgument = 1,
    /// Disk, Parquet, or Arrow IPC `mmap` I/O failure.
    IoError = 2,
    /// Requested GPU or external C-ABI plugin is unavailable on this machine.
    BackendUnavailable = 3,
    /// Distributed Arrow Flight transport or internal runtime error.
    RuntimeError = 4,
    /// Unexpected Rust panic intercepted safely at FFI boundary.
    PanicCaught = 99,
}

/// C-ABI compute device selector (`TgDevice`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgDevice {
    /// Automatically choose GPU if available, otherwise CPU SIMD.
    Auto = 0,
    /// Multi-core CPU flat CSR / SWAR POPCNT SIMD.
    CpuSimd = 1,
    /// Multi-core CPU RoaringBitmap compressed prefix postings.
    CpuRoaring = 2,
    /// Cross-vendor GPU backend.
    Gpu = 3,
}

impl From<TgDevice> for ComputeDevice {
    fn from(d: TgDevice) -> Self {
        match d {
            TgDevice::Auto => Self::Auto,
            TgDevice::CpuSimd => Self::CpuSimd,
            TgDevice::CpuRoaring => Self::CpuRoaring,
            TgDevice::Gpu => Self::Gpu,
        }
    }
}

/// C-ABI Jaccard construction precision mode (`TgSimilarityMode`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgSimilarityMode {
    /// Lossless exact rarity-prefix filtered Jaccard.
    Exact = 0,
    /// 64-byte DOPH 4-bit MinHash signature approximate Jaccard.
    ApproxDoph = 1,
}

impl From<TgSimilarityMode> for SimilarityMode {
    fn from(m: TgSimilarityMode) -> Self {
        match m {
            TgSimilarityMode::Exact => Self::Exact,
            TgSimilarityMode::ApproxDoph => Self::ApproxDoph,
        }
    }
}

/// Opaque FFI handle wrapping [`Context`].
pub struct TgContext {
    inner: Context,
}

/// Opaque FFI handle wrapping [`BipartiteEntitySets`].
pub struct TgBipartite {
    inner: BipartiteEntitySets,
}

/// Opaque FFI handle wrapping [`CsrSimGraph`].
pub struct TgSimGraph {
    inner: CsrSimGraph,
}

/// Owned `f32` vector buffer allocated by Rust and freed via [`tg_f32_buffer_free`].
#[repr(C)]
pub struct TgF32Buffer {
    /// Pointer to contiguous `f32` elements.
    pub data: *mut f32,
    /// Number of valid elements.
    pub len: usize,
    /// Original Rust `Vec` capacity for safe deallocation.
    pub cap: usize,
}

/// Owned `u32` vector buffer allocated by Rust and freed via [`tg_u32_buffer_free`].
#[repr(C)]
pub struct TgU32Buffer {
    /// Pointer to contiguous `u32` elements.
    pub data: *mut u32,
    /// Number of valid elements.
    pub len: usize,
    /// Original Rust `Vec` capacity for safe deallocation.
    pub cap: usize,
}

fn map_err_to_status(err: TideGraphError) -> TgStatus {
    set_last_error(err.to_string());
    match err {
        TideGraphError::InvalidArgument(_) => TgStatus::InvalidArgument,
        TideGraphError::Io(_) | TideGraphError::Arrow(_) | TideGraphError::Parquet(_) => {
            TgStatus::IoError
        }
        TideGraphError::BackendNotAvailable { .. } => TgStatus::BackendUnavailable,
        TideGraphError::Json(_) | TideGraphError::Runtime(_) | TideGraphError::Internal(_) => {
            TgStatus::RuntimeError
        }
    }
}

fn ffi_guard<F>(f: F) -> TgStatus
where
    F: FnOnce() -> Result<(), TideGraphError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => TgStatus::Ok,
        Ok(Err(e)) => map_err_to_status(e),
        Err(_) => {
            set_last_error("caught unexpected panic across C-ABI boundary");
            TgStatus::PanicCaught
        }
    }
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, TideGraphError> {
    if ptr.is_null() {
        return Err(TideGraphError::InvalidArgument(format!(
            "null C string pointer for '{}'",
            name
        )));
    }
    // SAFETY: Caller guarantees null-terminated valid C string pointer.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| TideGraphError::InvalidArgument(format!("invalid UTF-8 in '{}': {}", name, e)))
}

fn vec_f32_into_buf(mut v: Vec<f32>) -> TgF32Buffer {
    let buf = TgF32Buffer {
        data: v.as_mut_ptr(),
        len: v.len(),
        cap: v.capacity(),
    };
    std::mem::forget(v);
    buf
}

fn vec_u32_into_buf(mut v: Vec<u32>) -> TgU32Buffer {
    let buf = TgU32Buffer {
        data: v.as_mut_ptr(),
        len: v.len(),
        cap: v.capacity(),
    };
    std::mem::forget(v);
    buf
}

/// Return a pointer to the thread-local null-terminated error message for the last failed call on this thread.
#[no_mangle]
pub extern "C" fn tg_last_error_message() -> *const c_char {
    LAST_FFI_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Create a local or distributed [`TgContext`].
///
/// - `work_dir`: optional path for NVMe Arrow IPC `mmap` double buffering (pass NULL for pure in-memory).
#[no_mangle]
pub unsafe extern "C" fn tg_context_new(
    device: TgDevice,
    tile_nodes: usize,
    max_net_bw_bps: u64,
    work_dir: *const c_char,
    out_ctx: *mut *mut TgContext,
) -> TgStatus {
    ffi_guard(|| {
        if out_ctx.is_null() {
            return Err(TideGraphError::InvalidArgument("out_ctx is null".into()));
        }
        let work_dir_opt = if work_dir.is_null() {
            None
        } else {
            let s = unsafe { cstr_to_str(work_dir, "work_dir")? };
            if s.is_empty() {
                None
            } else {
                Some(s.into())
            }
        };

        let cfg = ContextConfig {
            cluster: ClusterMode::Local,
            device: device.into(),
            analytics_backend: AnalyticsBackend::Auto,
            max_net_bw_bps,
            tile_nodes: if tile_nodes == 0 { 250_000 } else { tile_nodes },
            work_dir: work_dir_opt,
        };
        let ctx = Context::new(cfg)?;
        unsafe {
            *out_ctx = Box::into_raw(Box::new(TgContext { inner: ctx }));
        }
        Ok(())
    })
}

/// Release a [`TgContext`] handle. Safe to call with NULL.
#[no_mangle]
pub unsafe extern "C" fn tg_context_free(ctx: *mut TgContext) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ctx.is_null() {
            unsafe {
                drop(Box::from_raw(ctx));
            }
        }
    }));
}

/// Encode pre-tokenized CSR entity sets (`indptr` of length `num_nodes + 1`, `indices` of length `nnz`)
/// into rarity-ordered [`TgBipartite`] sets.
#[no_mangle]
pub unsafe extern "C" fn tg_encode_bipartite_csr(
    ctx: *const TgContext,
    num_nodes: usize,
    indptr: *const i64,
    indptr_len: usize,
    indices: *const u32,
    indices_len: usize,
    weighted_idf: bool,
    out_bipartite: *mut *mut TgBipartite,
) -> TgStatus {
    ffi_guard(|| {
        if ctx.is_null() || indptr.is_null() || out_bipartite.is_null() {
            return Err(TideGraphError::InvalidArgument(
                "null pointer passed to tg_encode_bipartite_csr".into(),
            ));
        }
        if indices_len > 0 && indices.is_null() {
            return Err(TideGraphError::InvalidArgument(
                "indices pointer is null with non-zero indices_len".into(),
            ));
        }
        let ctx_ref = unsafe { &(*ctx).inner };
        let indptr_slice = unsafe { slice::from_raw_parts(indptr, indptr_len) };
        let indices_slice = if indices_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(indices, indices_len) }
        };

        let bi = ctx_ref.encode_csr_sets(num_nodes, indptr_slice, indices_slice, weighted_idf)?;
        unsafe {
            *out_bipartite = Box::into_raw(Box::new(TgBipartite { inner: bi }));
        }
        Ok(())
    })
}

/// Load and rarity-encode entity sets from a Parquet file on disk.
#[no_mangle]
pub unsafe extern "C" fn tg_load_entity_sets_parquet(
    ctx: *const TgContext,
    parquet_path: *const c_char,
    node_col: *const c_char,
    entities_col: *const c_char,
    weighted_idf: bool,
    out_bipartite: *mut *mut TgBipartite,
) -> TgStatus {
    ffi_guard(|| {
        if ctx.is_null() || out_bipartite.is_null() {
            return Err(TideGraphError::InvalidArgument(
                "null context or out_bipartite".into(),
            ));
        }
        let ctx_ref = unsafe { &(*ctx).inner };
        let path_str = unsafe { cstr_to_str(parquet_path, "parquet_path")? };
        let node_c = unsafe { cstr_to_str(node_col, "node_col")? };
        let ent_c = unsafe { cstr_to_str(entities_col, "entities_col")? };

        let bi = ctx_ref.load_entity_sets(Path::new(path_str), node_c, ent_c, weighted_idf)?;
        unsafe {
            *out_bipartite = Box::into_raw(Box::new(TgBipartite { inner: bi }));
        }
        Ok(())
    })
}

/// Query `(num_nodes, num_entities)` from a [`TgBipartite`] handle.
#[no_mangle]
pub unsafe extern "C" fn tg_bipartite_dimensions(
    bipartite: *const TgBipartite,
    out_num_nodes: *mut usize,
    out_num_entities: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if bipartite.is_null() || out_num_nodes.is_null() || out_num_entities.is_null() {
            return Err(TideGraphError::InvalidArgument("null pointer".into()));
        }
        let bi = unsafe { &(*bipartite).inner };
        unsafe {
            *out_num_nodes = bi.num_nodes;
            *out_num_entities = bi.num_entities;
        }
        Ok(())
    })
}

/// Release a [`TgBipartite`] handle. Safe to call with NULL.
#[no_mangle]
pub unsafe extern "C" fn tg_bipartite_free(bipartite: *mut TgBipartite) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !bipartite.is_null() {
            unsafe {
                drop(Box::from_raw(bipartite));
            }
        }
    }));
}

/// Build a Top-K Jaccard similarity graph using Ping-Pong double-buffered tile streaming.
#[no_mangle]
pub unsafe extern "C" fn tg_build_jaccard_graph(
    ctx: *const TgContext,
    bipartite: *const TgBipartite,
    top_k: usize,
    threshold_tau: f32,
    mode: TgSimilarityMode,
    save_graphar_dir: *const c_char,
    out_graph: *mut *mut TgSimGraph,
) -> TgStatus {
    ffi_guard(|| {
        if ctx.is_null() || bipartite.is_null() || out_graph.is_null() {
            return Err(TideGraphError::InvalidArgument(
                "null pointer in tg_build_jaccard_graph".into(),
            ));
        }
        let ctx_ref = unsafe { &(*ctx).inner };
        let bi_ref = unsafe { &(*bipartite).inner };
        let save_dir = if save_graphar_dir.is_null() {
            None
        } else {
            let s = unsafe { cstr_to_str(save_graphar_dir, "save_graphar_dir")? };
            if s.is_empty() {
                None
            } else {
                Some(s.into())
            }
        };

        let opts = JaccardBuildOptions {
            top_k,
            threshold_tau,
            mode: mode.into(),
            tile_nodes: None,
            save_graphar_dir: save_dir,
        };
        let graph = ctx_ref.build_jaccard_graph(bi_ref, &opts)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgSimGraph { inner: graph }));
        }
        Ok(())
    })
}

/// Execute projection-free Personalized PageRank directly on [`TgBipartite`].
#[no_mangle]
pub unsafe extern "C" fn tg_compute_implicit_ppr(
    ctx: *const TgContext,
    bipartite: *const TgBipartite,
    seed_nodes: *const u32,
    seed_len: usize,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    out_node_scores: *mut TgF32Buffer,
    out_entity_scores: *mut TgF32Buffer,
) -> TgStatus {
    ffi_guard(|| {
        if ctx.is_null()
            || bipartite.is_null()
            || seed_nodes.is_null()
            || out_node_scores.is_null()
            || out_entity_scores.is_null()
        {
            return Err(TideGraphError::InvalidArgument(
                "null pointer in tg_compute_implicit_ppr".into(),
            ));
        }
        let ctx_ref = unsafe { &(*ctx).inner };
        let bi_ref = unsafe { &(*bipartite).inner };
        let seeds = unsafe { slice::from_raw_parts(seed_nodes, seed_len) };

        let res = ctx_ref.compute_implicit_ppr(bi_ref, seeds, alpha, max_iters, tol_l1)?;
        unsafe {
            *out_node_scores = vec_f32_into_buf(res.node_scores);
            *out_entity_scores = vec_f32_into_buf(res.entity_scores);
        }
        Ok(())
    })
}

/// Execute multi-level Leiden community clustering on a [`TgSimGraph`].
#[no_mangle]
pub unsafe extern "C" fn tg_compute_leiden(
    ctx: *const TgContext,
    graph: *const TgSimGraph,
    resolution: f32,
    out_labels: *mut TgU32Buffer,
    out_num_communities: *mut usize,
    out_modularity: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if ctx.is_null()
            || graph.is_null()
            || out_labels.is_null()
            || out_num_communities.is_null()
            || out_modularity.is_null()
        {
            return Err(TideGraphError::InvalidArgument(
                "null pointer in tg_compute_leiden".into(),
            ));
        }
        let ctx_ref = unsafe { &(*ctx).inner };
        let g_ref = unsafe { &(*graph).inner };
        let res = ctx_ref.compute_leiden(g_ref, resolution)?;
        unsafe {
            *out_labels = vec_u32_into_buf(res.labels);
            *out_num_communities = res.num_communities;
            *out_modularity = res.modularity;
        }
        Ok(())
    })
}

/// Execute PageRank on a [`TgSimGraph`].
#[no_mangle]
pub unsafe extern "C" fn tg_compute_pagerank(
    ctx: *const TgContext,
    graph: *const TgSimGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    out_scores: *mut TgF32Buffer,
) -> TgStatus {
    ffi_guard(|| {
        if ctx.is_null() || graph.is_null() || out_scores.is_null() {
            return Err(TideGraphError::InvalidArgument(
                "null pointer in tg_compute_pagerank".into(),
            ));
        }
        let ctx_ref = unsafe { &(*ctx).inner };
        let g_ref = unsafe { &(*graph).inner };
        let res = ctx_ref.compute_pagerank(g_ref, alpha, max_iters, tol_l1)?;
        unsafe {
            *out_scores = vec_f32_into_buf(res.scores);
        }
        Ok(())
    })
}

/// Borrow $O(1)$ zero-copy raw CSR pointers (`indptr`, `indices`, `weights`) from [`TgSimGraph`].
///
/// Returned pointers remain valid until `tg_sim_graph_free(graph)` is called.
#[no_mangle]
pub unsafe extern "C" fn tg_sim_graph_as_raw_csr(
    graph: *const TgSimGraph,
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
            return Err(TideGraphError::InvalidArgument(
                "null output pointer".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        unsafe {
            *out_num_nodes = g.num_nodes;
            *out_num_edges = g.num_edges();
            *out_indptr = g.indptr.as_ptr();
            *out_indices = g.indices.as_ptr();
            *out_weights = g.weights.as_ptr();
        }
        Ok(())
    })
}

/// Export CSR arrays (`indptr`, `indices`, `weights`) via the standard **Arrow C Data Interface**
/// (`FFI_ArrowArray` + `FFI_ArrowSchema`) for zero-copy cross-language ownership handoff.
#[no_mangle]
pub unsafe extern "C" fn tg_sim_graph_export_arrow_csr(
    graph: *const TgSimGraph,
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
            return Err(TideGraphError::InvalidArgument(
                "null Arrow FFI output pointer".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let indptr_arr = arrow_array::Int64Array::from(g.indptr.clone());
        let indices_arr = arrow_array::UInt32Array::from(g.indices.clone());
        let weights_arr = arrow_array::Float32Array::from(g.weights.clone());

        let (ip_a, ip_s) = to_ffi(&indptr_arr.into_data())?;
        let (id_a, id_s) = to_ffi(&indices_arr.into_data())?;
        let (wt_a, wt_s) = to_ffi(&weights_arr.into_data())?;

        unsafe {
            ptr::write(out_indptr_array, ip_a);
            ptr::write(out_indptr_schema, ip_s);
            ptr::write(out_indices_array, id_a);
            ptr::write(out_indices_schema, id_s);
            ptr::write(out_weights_array, wt_a);
            ptr::write(out_weights_schema, wt_s);
        }
        Ok(())
    })
}

/// Persist [`TgSimGraph`] to an Apache GraphAr directory.
#[no_mangle]
pub unsafe extern "C" fn tg_save_graphar(
    graph: *const TgSimGraph,
    root_dir: *const c_char,
    chunk_nodes: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(TideGraphError::InvalidArgument("null graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let dir = unsafe { cstr_to_str(root_dir, "root_dir")? };
        save_graphar(g, Path::new(dir), chunk_nodes)
    })
}

/// Load [`TgSimGraph`] from an Apache GraphAr directory.
#[no_mangle]
pub unsafe extern "C" fn tg_load_graphar(
    root_dir: *const c_char,
    out_graph: *mut *mut TgSimGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(TideGraphError::InvalidArgument("null out_graph".into()));
        }
        let dir = unsafe { cstr_to_str(root_dir, "root_dir")? };
        let g = load_graphar(Path::new(dir))?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgSimGraph { inner: g }));
        }
        Ok(())
    })
}

/// Load a general graph directly from a CSV edge list (`src,dst` or `src,dst,weight`).
#[no_mangle]
pub unsafe extern "C" fn tg_load_edges_csv(
    csv_path: *const c_char,
    has_header: bool,
    delimiter: u8,
    directed: bool,
    out_graph: *mut *mut TgSimGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(TideGraphError::InvalidArgument("null out_graph".into()));
        }
        let path_str = unsafe { cstr_to_str(csv_path, "csv_path")? };
        let delim = if delimiter == 0 { b',' } else { delimiter };
        let g = load_edges_csv(Path::new(path_str), has_header, delim, directed)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgSimGraph { inner: g }));
        }
        Ok(())
    })
}

/// Build a [`TgSimGraph`] directly from in-memory `(src_ids, dst_ids, weights)` arrays.
///
/// If `weights` is NULL, every edge defaults to weight `1.0`. Pass `num_nodes_hint = 0` to infer vertex count.
#[no_mangle]
pub unsafe extern "C" fn tg_build_graph_from_edges(
    num_nodes_hint: usize,
    src_ids: *const u32,
    dst_ids: *const u32,
    weights: *const f32,
    num_edges: usize,
    directed: bool,
    out_graph: *mut *mut TgSimGraph,
) -> TgStatus {
    ffi_guard(|| {
        if out_graph.is_null() {
            return Err(TideGraphError::InvalidArgument("null out_graph".into()));
        }
        if num_edges > 0 && (src_ids.is_null() || dst_ids.is_null()) {
            return Err(TideGraphError::InvalidArgument(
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
        let hint = if num_nodes_hint == 0 {
            None
        } else {
            Some(num_nodes_hint)
        };
        let g = CsrSimGraph::from_edges(hint, &triples, directed)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgSimGraph { inner: g }));
        }
        Ok(())
    })
}

/// Load sparse feature sets from a 2-column CSV file (`node_id,feat1|feat2|feat3`) into [`TgBipartite`].
#[no_mangle]
pub unsafe extern "C" fn tg_load_entity_sets_csv(
    csv_path: *const c_char,
    has_header: bool,
    delimiter: u8,
    item_sep: u8,
    weighted_idf: bool,
    out_bipartite: *mut *mut TgBipartite,
) -> TgStatus {
    ffi_guard(|| {
        if out_bipartite.is_null() {
            return Err(TideGraphError::InvalidArgument("null out_bipartite".into()));
        }
        let path_str = unsafe { cstr_to_str(csv_path, "csv_path")? };
        let delim = if delimiter == 0 { b',' } else { delimiter };
        let sep = if item_sep == 0 { '|' } else { item_sep as char };
        let bi = load_entity_sets_csv(Path::new(path_str), has_header, delim, sep, weighted_idf)?;
        unsafe {
            *out_bipartite = Box::into_raw(Box::new(TgBipartite { inner: bi }));
        }
        Ok(())
    })
}

/// Export top `max_edges` highest-weight edges to a summary CSV report.
#[no_mangle]
pub unsafe extern "C" fn tg_sim_graph_to_csv(
    graph: *const TgSimGraph,
    csv_path: *const c_char,
    max_edges: usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(TideGraphError::InvalidArgument("null graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let path_str = unsafe { cstr_to_str(csv_path, "csv_path")? };
        to_csv_top_edges(g, None, Path::new(path_str), max_edges)
    })
}

/// Release a [`TgSimGraph`] handle. Safe to call with NULL.
#[no_mangle]
pub unsafe extern "C" fn tg_sim_graph_free(graph: *mut TgSimGraph) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !graph.is_null() {
            unsafe {
                drop(Box::from_raw(graph));
            }
        }
    }));
}

/// Free a [`TgF32Buffer`] returned by TideGraph FFI routines.
#[no_mangle]
pub unsafe extern "C" fn tg_f32_buffer_free(buf: TgF32Buffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.data.is_null() && buf.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(buf.data, buf.len, buf.cap));
            }
        }
    }));
}

/// Free a [`TgU32Buffer`] returned by TideGraph FFI routines.
#[no_mangle]
pub unsafe extern "C" fn tg_u32_buffer_free(buf: TgU32Buffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.data.is_null() && buf.cap > 0 {
            unsafe {
                drop(Vec::from_raw_parts(buf.data, buf.len, buf.cap));
            }
        }
    }));
}
