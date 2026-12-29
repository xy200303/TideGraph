//! Standalone 2D Barnes-Hut ForceAtlas2 layout and interactive HTML export.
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
