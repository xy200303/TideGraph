//! Feature/vector loaders and Jaccard, MinHash, and Cosine KNN Top-K graph construction.
#![allow(unused_imports)]

use crate::buffers::{TgByteBuffer, alloc_c_string, vec_u8_into_buf};
use crate::columns;
use crate::columns::{IntoColumn, retain, weighted_edges};
use crate::error::TgStatus;
use crate::guard::ffi_guard;
use crate::handles::{TgFeatureSet, TgGraph, TgImplicitGraph, TgMetaStore, TgVectorSet};
use crate::options::{
    TgBuildOptions, TgCatalogOptions, TgCsvEdgeOptions, TgEngine, TgFeatureLoadOptions,
    TgPgEdgeOptions, catalog_options, cstr_to_str, parse_build_opts, parse_csv_edge_opts,
    parse_feature_opts, parse_optional_path, parse_optional_string, parse_pg_edge_opts,
    resolve_c_engine,
};
use arrow::array::{Array, StructArray};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
use std::ffi::CString;
use std::os::raw::c_char;
use std::path::Path;
use std::{ptr, slice};
use tg_core::{ArrowEdgeOpts, CsvEdgeOpts, Error, FeatureLoadOpts, PgEdgeOpts, RecordBatch};
use tg_distributed::connect_cluster;
use tg_runtime::{BuildOpts, VectorPrecision};
use tg_runtime::{
    CatalogSource, EdgeKernelSpec, Engine, ExecutionPlanner, FeatureSet, Graph, GraphSource,
    ImplicitFeatureMap, ImplicitGraph, LinkPredictionMetric, LoadMode, LocalMetaStore, MstOptions,
    NodeFeatureTable, PreflightOpts, PropagateSpec, QualityObjective, VectorSet, VizOpts,
    build_from_kernel_on, compact_to_ipc, current_engine, decode_roaring, encode_features_csr,
    encode_roaring, ensure_builtin_backends, export_csv, export_graphar, export_html_with,
    export_ipc, export_node_labels_pg, export_node_scores_pg, export_pg, has_object_store_backend,
    has_postgres_backend, has_redb_backend, import_csr, import_csv, import_csv_with, import_edges,
    import_graphar, import_graphar_uri, import_ipc, import_pg, import_pg_with,
    import_temporal_edges, import_typed_edges, list_backends_json, load_features_csv,
    load_features_parquet, load_vectors, load_vectors_pg, preflight_import, reset_engine,
    resolve_engine, set_engine, set_engine_by_name,
};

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
    let opts = unsafe { parse_build_opts(raw, default_tau)? };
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
