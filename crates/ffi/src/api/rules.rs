//! JSON-serialized programmable edge kernels (`tg_build_edges_json`, `tg_graph_map_edges_kernel_json`) and propagation.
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
