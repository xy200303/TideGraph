//! One versioned options layout for all local and named similarity builders.
use super::{
    Error, TgEngine, TgFeatureSet, TgGraph, TgStatus, TgVectorSet, checked_options, ffi_guard,
    parse_optional_path, parse_optional_string, resolve_c_engine,
};
use std::ffi::c_char;
use tg_runtime::{BuildOpts, VectorPrecision};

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

unsafe fn options(raw: *const TgBuildOptions, default_tau: f32) -> Result<BuildOpts, Error> {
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
unsafe fn build<T>(
    input: *const T,
    raw: *const TgBuildOptions,
    engine: TgEngine,
    out_graph: *mut *mut TgGraph,
    default_tau: f32,
    execute: impl FnOnce(&T, BuildOpts, tg_runtime::Engine) -> tg_core::Result<tg_runtime::Graph>,
) -> tg_core::Result<()> {
    if out_graph.is_null() {
        return Err(Error::InvalidArgument("null graph output".into()));
    }
    unsafe { *out_graph = std::ptr::null_mut() };
    let source = unsafe { input.as_ref() }
        .ok_or_else(|| Error::InvalidArgument("null build input".into()))?;
    let opts = unsafe { options(raw, default_tau)? };
    let inner = execute(source, opts, resolve_c_engine(engine)?)?;
    unsafe { *out_graph = Box::into_raw(Box::new(TgGraph { inner })) };
    Ok(())
}

/// # Safety
/// The handle and any supplied option fields must remain valid for the call.
/// On success the caller owns the graph and releases it with tg_graph_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_build_jaccard(
    features: *const TgFeatureSet,
    opts: *const TgBuildOptions,
    engine: TgEngine,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe {
        build(
            features,
            opts,
            engine,
            out_graph,
            0.30,
            |source, opts, eng| source.inner.build_jaccard_on(&opts, eng),
        )
    })
}

/// # Safety
/// The handle and any supplied option fields must remain valid for the call.
/// On success the caller owns the graph and releases it with tg_graph_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_build_minhash(
    features: *const TgFeatureSet,
    opts: *const TgBuildOptions,
    engine: TgEngine,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe {
        build(
            features,
            opts,
            engine,
            out_graph,
            0.30,
            |source, opts, eng| source.inner.build_minhash_on(&opts, eng),
        )
    })
}

/// # Safety
/// The handle and any supplied option fields must remain valid for the call.
/// On success the caller owns the graph and releases it with tg_graph_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_build_cosine_knn(
    vectors: *const TgVectorSet,
    opts: *const TgBuildOptions,
    engine: TgEngine,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe {
        build(
            vectors,
            opts,
            engine,
            out_graph,
            0.45,
            |source, opts, eng| source.inner.build_cosine_knn_on(&opts, eng),
        )
    })
}

/// # Safety
/// The handle and any supplied option fields must remain valid for the call.
/// On success the caller owns the graph and releases it with tg_graph_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_build_cosine_knn_f16(
    vectors: *const TgVectorSet,
    opts: *const TgBuildOptions,
    engine: TgEngine,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| unsafe {
        build(
            vectors,
            opts,
            engine,
            out_graph,
            0.45,
            |source, opts, eng| {
                source
                    .inner
                    .build_cosine_knn_on(&opts.with_precision(VectorPrecision::F16), eng)
            },
        )
    })
}
