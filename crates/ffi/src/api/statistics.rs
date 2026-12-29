//! Statistical network inference (`ERGM` fit, simulation, and goodness-of-fit).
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

/// Evaluate ERGM Goodness-of-Fit diagnostics (`ergm_gof`) from JSON [`tg_runtime::ErgmGofOpts`], writing JSON
/// [`tg_runtime::ErgmGofResult`] into `*out_result_json` (free via [`crate::tg_string_free`]).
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
