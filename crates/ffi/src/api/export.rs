//! GraphAr, Arrow IPC, CSV, and PostgreSQL topology / score / label exports.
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
