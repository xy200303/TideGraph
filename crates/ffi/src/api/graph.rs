//! Topology queries, neighborhood extraction, dynamic delta mutations, and IPC compaction.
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
