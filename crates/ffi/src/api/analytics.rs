//! Traversal, connectivity, MST, cuts, community detection, and combinatorial CSR solvers.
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
pub unsafe extern "C" fn tg_graph_sssp(
    graph: *const TgGraph,
    source: u32,
    delta: f32,
    engine: TgEngine,
    out_distances: *mut FFI_ArrowArray,
    out_distances_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_distances.is_null() || out_distances_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_sssp".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let dist = g.sssp_on(source, delta, resolve_c_engine(engine)?)?;
        let distances_column = dist.into_column()?;
        unsafe {
            distances_column.publish(out_distances, out_distances_schema);
        }
        Ok(())
    })
}

/// Compute Weakly Connected Components (`wcc`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_wcc(
    graph: *const TgGraph,
    engine: TgEngine,
    out_components: *mut FFI_ArrowArray,
    out_components_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_components.is_null() || out_components_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_wcc".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let comps = g.wcc_on(resolve_c_engine(engine)?)?;
        let components_column = comps.into_column()?;
        unsafe {
            components_column.publish(out_components, out_components_schema);
        }
        Ok(())
    })
}

/// Compute Strongly Connected Components (`scc`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_scc(
    graph: *const TgGraph,
    engine: TgEngine,
    out_components: *mut FFI_ArrowArray,
    out_components_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_components.is_null() || out_components_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_scc".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let comps = g.scc_on(resolve_c_engine(engine)?)?;
        let components_column = comps.into_column()?;
        unsafe {
            components_column.publish(out_components, out_components_schema);
        }
        Ok(())
    })
}

/// Compute DAG Topological Sort (`toposort`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_toposort(
    graph: *const TgGraph,
    engine: TgEngine,
    out_order: *mut FFI_ArrowArray,
    out_order_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_order.is_null() || out_order_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_toposort".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let order = g.toposort_on(resolve_c_engine(engine)?)?;
        let order_column = order.into_column()?;
        unsafe {
            order_column.publish(out_order, out_order_schema);
        }
        Ok(())
    })
}

/// Compute multi-level Leiden community clustering on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_leiden(
    graph: *const TgGraph,
    resolution: f32,
    engine: TgEngine,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
    out_modularity: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || out_num_communities.is_null()
            || out_modularity.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_leiden".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.leiden_on(
            resolution,
            tg_runtime::QualityObjective::Modularity,
            resolve_c_engine(engine)?,
        )?;
        let labels_column = columns::retain(g.resource_budget(), res.labels)?;
        unsafe {
            labels_column.publish(out_labels, out_labels_schema);
            *out_num_communities = res.num_communities;
            *out_modularity = res.modularity;
        }
        Ok(())
    })
}

/// Compute fast multi-level Louvain community clustering on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_louvain(
    graph: *const TgGraph,
    resolution: f32,
    engine: TgEngine,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
    out_modularity: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || out_num_communities.is_null()
            || out_modularity.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_louvain".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.louvain_on(resolution, resolve_c_engine(engine)?)?;
        let labels_column = columns::retain(g.resource_budget(), res.labels)?;
        unsafe {
            labels_column.publish(out_labels, out_labels_schema);
            *out_num_communities = res.num_communities;
            *out_modularity = res.modularity;
        }
        Ok(())
    })
}

/// Compute parallel weighted Label Propagation (`lpa`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_lpa(
    graph: *const TgGraph,
    max_iters: u32,
    engine: TgEngine,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || out_num_communities.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_lpa".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.lpa_on(max_iters, resolve_c_engine(engine)?)?;
        let labels_column = columns::retain(g.resource_budget(), res.labels)?;
        unsafe {
            labels_column.publish(out_labels, out_labels_schema);
            *out_num_communities = res.num_communities;
        }
        Ok(())
    })
}

/// Compute K-Core decomposition (`k_core`) on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_k_core(
    graph: *const TgGraph,
    engine: TgEngine,
    out_cores: *mut FFI_ArrowArray,
    out_cores_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_cores.is_null() || out_cores_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_k_core".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let cores = g.k_core_on(resolve_c_engine(engine)?)?;
        let cores_column = columns::retain(g.resource_budget(), cores)?;
        unsafe {
            cores_column.publish(out_cores, out_cores_schema);
        }
        Ok(())
    })
}

/// Compute Degree-Ordered DAG triangle counts & local clustering coefficients on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_triangles(
    graph: *const TgGraph,
    engine: TgEngine,
    out_total_triangles: *mut u64,
    out_per_node_triangles: *mut FFI_ArrowArray,
    out_per_node_triangles_schema: *mut FFI_ArrowSchema,
    out_local_clustering: *mut FFI_ArrowArray,
    out_local_clustering_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_total_triangles.is_null()
            || out_per_node_triangles.is_null()
            || out_per_node_triangles_schema.is_null()
            || out_local_clustering.is_null()
            || out_local_clustering_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_triangles".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.triangles_on(resolve_c_engine(engine)?)?;
        let per_node_triangles_column = res.per_node_triangles.into_column()?;
        let local_clustering_column = res.local_clustering.into_column()?;
        unsafe {
            *out_total_triangles = res.total_triangles;
            per_node_triangles_column
                .publish(out_per_node_triangles, out_per_node_triangles_schema);
            local_clustering_column.publish(out_local_clustering, out_local_clustering_schema);
        }
        Ok(())
    })
}

fn mst_options(
    engine: TgEngine,
    algorithm: *const c_char,
) -> Result<tg_runtime::MstOptions, Error> {
    let algorithm = if algorithm.is_null() {
        None
    } else {
        Some(unsafe { cstr_to_str(algorithm, "algorithm")? }.parse()?)
    };
    let engine = match engine {
        TgEngine::Default => None,
        other => Some(resolve_c_engine(other)?),
    };
    Ok(tg_runtime::MstOptions { algorithm, engine })
}

/// Explain without opening an adjacency block. Release the returned JSON with tg_string_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_explain_mst_json(
    graph: *const TgGraph,
    engine: TgEngine,
    algorithm: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(Error::InvalidArgument("null MST plan pointer".into()));
        }
        unsafe {
            *out_json = ptr::null_mut();
        }
        if graph.is_null() {
            return Err(Error::InvalidArgument("null MST graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let plan = g.explain_mst(mst_options(engine, algorithm)?)?;
        unsafe {
            *out_json = alloc_c_string(plan.to_json()?)?;
        }
        Ok(())
    })
}

/// One Arrow struct with non-null src, dst and weight children. The consumer
/// owns both top-level release callbacks, independently of the graph handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_mst_run(
    graph: *const TgGraph,
    engine: TgEngine,
    algorithm: *const c_char,
    out_array: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
    out_execution_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        use arrow::datatypes::{DataType, Field};
        use std::sync::Arc;
        if !out_execution_json.is_null() {
            unsafe {
                *out_execution_json = ptr::null_mut();
            }
        }
        if graph.is_null() || out_array.is_null() || out_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_mst_run".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let edges = g.mst_with(mst_options(engine, algorithm)?)?;
        // Interleaved Rust tuples require one column projection. Admit it
        // while the forest is still resident, then transfer all arrays to C.
        let budget = g.resource_budget();
        let mut src = budget.allocate_output(edges.len())?;
        let mut dst = budget.allocate_output(edges.len())?;
        let mut weights = budget.allocate_output(edges.len())?;
        for (i, &(s, d, w)) in edges.iter().enumerate() {
            src[i] = s;
            dst[i] = d;
            weights[i] = w;
        }
        let array = StructArray::try_new(
            vec![
                Field::new("src", DataType::UInt32, false),
                Field::new("dst", DataType::UInt32, false),
                Field::new("weight", DataType::Float32, false),
            ]
            .into(),
            vec![
                Arc::new(src.into_array()),
                Arc::new(dst.into_array()),
                Arc::new(weights.into_array()),
            ],
            None,
        )?;
        let (array, schema) = to_ffi(&array.into_data())?;
        // Finish fallible conversion before releasing either Arrow owner to C.
        if !out_execution_json.is_null() {
            let json = alloc_c_string(edges.execution.to_json()?)?;
            unsafe {
                *out_execution_json = json;
            }
        }
        unsafe {
            ptr::write(out_array, array);
            ptr::write(out_schema, schema);
        }
        Ok(())
    })
}

/// Point-to-point `A*` path search (`tg_graph_astar`).
///
/// When no path exists, `out_found` is set to `false`, `out_distance` to `0` and the path buffer to
/// an empty buffer; the call still returns [`TgStatus::Ok`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_astar(
    graph: *const TgGraph,
    source: u32,
    target: u32,
    engine: TgEngine,
    out_found: *mut bool,
    out_distance: *mut f32,
    out_path: *mut FFI_ArrowArray,
    out_path_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_found.is_null()
            || out_distance.is_null()
            || out_path.is_null()
            || out_path_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_astar".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let found =
            g.astar_with_heuristic_on(source, target, |_| 0.0, resolve_c_engine(engine)?)?;
        let (found, distance, path) = match found {
            Some((distance, path)) => (true, distance, path),
            None => (false, 0., Vec::new()),
        };
        let path_column = columns::retain(g.resource_budget(), path)?;
        unsafe {
            *out_found = found;
            *out_distance = distance;
            path_column.publish(out_path, out_path_schema);
        }
        Ok(())
    })
}

/// Cut vertices whose removal disconnects a component (`tg_graph_articulation_points`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_articulation_points(
    graph: *const TgGraph,
    engine: TgEngine,
    out_points: *mut FFI_ArrowArray,
    out_points_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_points.is_null() || out_points_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_articulation_points".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let points = g.articulation_points_on(resolve_c_engine(engine)?)?;
        let points_column = columns::retain(g.resource_budget(), points)?;
        unsafe {
            points_column.publish(out_points, out_points_schema);
        }
        Ok(())
    })
}

/// Bridge edges as parallel `src` and `dst` buffers (`tg_graph_bridges`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bridges(
    graph: *const TgGraph,
    engine: TgEngine,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_bridges".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bridges = g.bridges_on(resolve_c_engine(engine)?)?;
        let mut src = g.resource_budget().allocate_output(bridges.len())?;
        let mut dst = g.resource_budget().allocate_output(bridges.len())?;
        for (i, (u, v)) in bridges.into_iter().enumerate() {
            src[i] = u;
            dst[i] = v;
        }
        let src_column = src.into_column()?;
        let dst_column = dst.into_column()?;
        unsafe {
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bellman_ford(
    graph: *const TgGraph,
    source: u32,
    engine: TgEngine,
    out_has_negative_cycle: *mut bool,
    out_distances: *mut FFI_ArrowArray,
    out_distances_schema: *mut FFI_ArrowSchema,
    out_predecessors: *mut FFI_ArrowArray,
    out_predecessors_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_has_negative_cycle.is_null()
            || out_distances.is_null()
            || out_distances_schema.is_null()
            || out_predecessors.is_null()
            || out_predecessors_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_bellman_ford".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.bellman_ford_on(source, eng)?;
        let distances_column = columns::retain(g.resource_budget(), res.distances)?;
        let predecessors_column = columns::retain(g.resource_budget(), res.predecessors)?;
        unsafe {
            *out_has_negative_cycle = res.has_negative_cycle;
            distances_column.publish(out_distances, out_distances_schema);
            predecessors_column.publish(out_predecessors, out_predecessors_schema);
        }
        Ok(())
    })
}

/// Yen's Top-$K$ loopless simple shortest paths packed into CSR-style flat buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_k_shortest_paths(
    graph: *const TgGraph,
    source: u32,
    target: u32,
    k: usize,
    engine: TgEngine,
    out_distances: *mut FFI_ArrowArray,
    out_distances_schema: *mut FFI_ArrowSchema,
    out_path_offsets: *mut FFI_ArrowArray,
    out_path_offsets_schema: *mut FFI_ArrowSchema,
    out_path_nodes: *mut FFI_ArrowArray,
    out_path_nodes_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_distances.is_null()
            || out_distances_schema.is_null()
            || out_path_offsets.is_null()
            || out_path_offsets_schema.is_null()
            || out_path_nodes.is_null()
            || out_path_nodes_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_k_shortest_paths".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let paths = g.k_shortest_paths_on(source, target, k, eng)?;
        let budget = g.resource_budget();
        let overflow = || Error::InvalidArgument("path columns exceed UInt32 range".into());
        let total_nodes = paths
            .iter()
            .try_fold(0u32, |count, p| {
                count.checked_add(u32::try_from(p.nodes.len()).ok()?)
            })
            .ok_or_else(overflow)?;
        let mut distances = budget.allocate_output(paths.len())?;
        let mut indptr =
            budget.allocate_output::<u32>(paths.len().checked_add(1).ok_or_else(overflow)?)?;
        let mut flat_nodes = budget.allocate_output(total_nodes as usize)?;
        for (i, p) in paths.into_iter().enumerate() {
            distances[i] = p.distance;
            let start = indptr[i] as usize;
            let end = start + p.nodes.len();
            flat_nodes[start..end].copy_from_slice(&p.nodes);
            indptr[i + 1] = end as u32;
        }
        let distances_column = distances.into_column()?;
        let path_offsets_column = indptr.into_column()?;
        let path_nodes_column = flat_nodes.into_column()?;
        unsafe {
            distances_column.publish(out_distances, out_distances_schema);
            path_offsets_column.publish(out_path_offsets, out_path_offsets_schema);
            path_nodes_column.publish(out_path_nodes, out_path_nodes_schema);
        }
        Ok(())
    })
}

/// Iterative cycle witness extraction (`*out_has_cycle == false` when acyclic).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_find_cycle(
    graph: *const TgGraph,
    has_source: bool,
    source: u32,
    engine: TgEngine,
    out_has_cycle: *mut bool,
    out_cycle: *mut FFI_ArrowArray,
    out_cycle_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_has_cycle.is_null()
            || out_cycle.is_null()
            || out_cycle_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_find_cycle".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let src_opt = has_source.then_some(source);
        let cycle = g.find_cycle_on(src_opt, eng)?;
        let found = cycle.is_some();
        let nodes = cycle.unwrap_or_default();
        let cycle_column = columns::retain(g.resource_budget(), nodes)?;
        unsafe {
            *out_has_cycle = found;
            cycle_column.publish(out_cycle, out_cycle_schema);
        }
        Ok(())
    })
}

/// Dinic maximum `s-t` flow and minimum `s-t` cut partition (`1` for `S`, `0` for `V \ S`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_max_flow(
    graph: *const TgGraph,
    source: u32,
    sink: u32,
    engine: TgEngine,
    out_max_flow: *mut f64,
    out_source_partition: *mut FFI_ArrowArray,
    out_source_partition_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_max_flow.is_null()
            || out_source_partition.is_null()
            || out_source_partition_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_max_flow".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.max_flow_on(source, sink, eng)?;
        let mut part = g
            .resource_budget()
            .allocate_output(res.source_partition.len())?;
        for (slot, value) in part.iter_mut().zip(res.source_partition) {
            *slot = u8::from(value);
        }
        let source_partition_column = part.into_column()?;
        unsafe {
            *out_max_flow = res.max_flow;
            source_partition_column.publish(out_source_partition, out_source_partition_schema);
        }
        Ok(())
    })
}

/// Wang-Cheng triangle-support K-Truss edge decomposition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_k_truss(
    graph: *const TgGraph,
    engine: TgEngine,
    out_max_truss: *mut u32,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
    out_trussness: *mut FFI_ArrowArray,
    out_trussness_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_max_truss.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
            || out_trussness.is_null()
            || out_trussness_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_k_truss".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.k_truss_on(eng)?;
        let m = res.edges.len();
        let mut src = g.resource_budget().allocate_output(m)?;
        let mut dst = g.resource_budget().allocate_output(m)?;
        let mut truss = g.resource_budget().allocate_output(m)?;
        for (i, e) in res.edges.into_iter().enumerate() {
            src[i] = e.src;
            dst[i] = e.dst;
            truss[i] = e.trussness;
        }
        let src_column = src.into_column()?;
        let dst_column = dst.into_column()?;
        let trussness_column = truss.into_column()?;
        unsafe {
            *out_max_truss = res.max_truss;
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
            trussness_column.publish(out_trussness, out_trussness_schema);
        }
        Ok(())
    })
}

/// Welsh-Powell degree-descending greedy proper vertex coloring.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_greedy_coloring(
    graph: *const TgGraph,
    engine: TgEngine,
    out_num_colors: *mut u32,
    out_colors: *mut FFI_ArrowArray,
    out_colors_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_num_colors.is_null()
            || out_colors.is_null()
            || out_colors_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_greedy_coloring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.greedy_coloring_on(eng)?;
        let colors_column = columns::retain(g.resource_budget(), res.colors)?;
        unsafe {
            *out_num_colors = res.num_colors;
            colors_column.publish(out_colors, out_colors_schema);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_max_weight_matching(
    graph: *const TgGraph,
    max_cardinality: bool,
    engine: TgEngine,
    out_total_weight: *mut f64,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
    out_weights: *mut FFI_ArrowArray,
    out_weights_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_total_weight.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
            || out_weights.is_null()
            || out_weights_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_max_weight_matching".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let res = g.max_weight_matching_on(max_cardinality, eng)?;
        let (src_column, dst_column, weights_column) =
            columns::weighted_edges(g.resource_budget(), res.pairs)?;
        unsafe {
            *out_total_weight = res.total_weight;
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
            weights_column.publish(out_weights, out_weights_schema);
        }
        Ok(())
    })
}

/// Kou-Markowsky-Berman 2-approximation Steiner Minimum Tree over `terminals`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_steiner_tree(
    graph: *const TgGraph,
    terminals: *const u32,
    terminals_len: usize,
    engine: TgEngine,
    out_src: *mut FFI_ArrowArray,
    out_src_schema: *mut FFI_ArrowSchema,
    out_dst: *mut FFI_ArrowArray,
    out_dst_schema: *mut FFI_ArrowSchema,
    out_weights: *mut FFI_ArrowArray,
    out_weights_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_src.is_null()
            || out_src_schema.is_null()
            || out_dst.is_null()
            || out_dst_schema.is_null()
            || out_weights.is_null()
            || out_weights_schema.is_null()
            || (terminals_len > 0 && terminals.is_null())
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_steiner_tree".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let eng = resolve_c_engine(engine)?;
        let term_slice = if terminals_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(terminals, terminals_len) }
        };
        let edges = g.steiner_tree_on(term_slice, eng)?;
        let (src_column, dst_column, weights_column) =
            columns::weighted_edges(g.resource_budget(), edges)?;
        unsafe {
            src_column.publish(out_src, out_src_schema);
            dst_column.publish(out_dst, out_dst_schema);
            weights_column.publish(out_weights, out_weights_schema);
        }
        Ok(())
    })
}
