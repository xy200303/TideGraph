//! CSV, GraphAr, Arrow IPC, PostgreSQL, object-store URI, and raw memory topology imports.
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
use tg_runtime::VectorPrecision;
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
    ffi_guard(|| unsafe { inspect_csv(csv_path, opts, ptr::null(), ptr::null(), out_json) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_csv_for_json(
    csv_path: *const c_char,
    opts: *const TgCsvEdgeOptions,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| unsafe { inspect_csv(csv_path, opts, target_op, algorithm, out_json) })
}

unsafe fn inspect_csv(
    csv_path: *const c_char,
    opts: *const TgCsvEdgeOptions,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> Result<(), Error> {
    if out_json.is_null() {
        return Err(Error::InvalidArgument("null out_json".into()));
    }
    unsafe {
        *out_json = ptr::null_mut();
    }
    let target_op = unsafe { crate::options::preflight_target(target_op, algorithm) }?;
    let path = Path::new(unsafe { cstr_to_str(csv_path, "csv_path")? });
    let (opts, _) = unsafe { parse_csv_edge_opts(opts)? };
    let report = preflight_import(
        GraphSource::Csv { path, opts: &opts },
        &PreflightOpts {
            target_op,
            ..Default::default()
        },
    )?;
    let raw = alloc_c_string(report.to_json()?)?;
    unsafe {
        *out_json = raw;
    }
    Ok(())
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
    ffi_guard(|| unsafe { inspect_catalog(path, format, opts, ptr::null(), ptr::null(), out_json) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_catalog_for_json(
    path: *const c_char,
    format: *const c_char,
    opts: *const TgCatalogOptions,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| unsafe { inspect_catalog(path, format, opts, target_op, algorithm, out_json) })
}

unsafe fn inspect_catalog(
    path: *const c_char,
    format: *const c_char,
    opts: *const TgCatalogOptions,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> Result<(), Error> {
    if out_json.is_null() {
        return Err(Error::InvalidArgument("null out_json".into()));
    }
    unsafe {
        *out_json = ptr::null_mut();
    }
    let target_op = unsafe { crate::options::preflight_target(target_op, algorithm) }?;
    let path = Path::new(unsafe { cstr_to_str(path, "path")? });
    let format = unsafe { cstr_to_str(format, "format")? };
    let (_, chunk_nodes, limits) = unsafe { catalog_options(opts)? };
    let source = CatalogSource::from_format(format, path, chunk_nodes)?;
    let report = preflight_import(
        GraphSource::Catalog(source),
        &PreflightOpts {
            target_op,
            ..limits
        },
    )?;
    let raw = alloc_c_string(report.to_json()?)?;
    unsafe {
        *out_json = raw;
    }
    Ok(())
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
    ffi_guard(|| unsafe {
        inspect_pg(
            dsn,
            query,
            opts,
            explain_timeout_ms,
            ptr::null(),
            ptr::null(),
            out_json,
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_preflight_pg_for_json(
    dsn: *const c_char,
    query: *const c_char,
    opts: *const TgPgEdgeOptions,
    explain_timeout_ms: u32,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| unsafe {
        inspect_pg(
            dsn,
            query,
            opts,
            explain_timeout_ms,
            target_op,
            algorithm,
            out_json,
        )
    })
}

unsafe fn inspect_pg(
    dsn: *const c_char,
    query: *const c_char,
    opts: *const TgPgEdgeOptions,
    explain_timeout_ms: u32,
    target_op: *const c_char,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> Result<(), Error> {
    if out_json.is_null() {
        return Err(Error::InvalidArgument("null out_json".into()));
    }
    unsafe {
        *out_json = ptr::null_mut();
    }
    let target_op = unsafe { crate::options::preflight_target(target_op, algorithm) }?;
    let dsn = unsafe { cstr_to_str(dsn, "dsn")? };
    let query = unsafe { cstr_to_str(query, "query")? };
    let (pg_opts, _, mut limits) = unsafe { parse_pg_edge_opts(opts)? };
    limits.target_op = target_op;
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
}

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
