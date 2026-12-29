//! Bipartite `tg_features_implicit_ppr` and matrix-free `TgImplicitGraph` operations.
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
