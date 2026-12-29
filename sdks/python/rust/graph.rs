//! `PyGraph` handle and unified `#[pymethods]` registration table.
#![allow(unused_imports)]

use crate::analytics::{MatchingResult, MstOutput, TrussResult};
use crate::batches::PyCancellationToken;
use crate::engine::parse_py_engine;
use crate::error::{
    BackendUnavailableError, BackendUnsupportedError, BudgetExceededError, InvalidArgumentError,
    IoError, TideGraphError, TideGraphRuntimeError, on_thread, to_py_err,
};
use crate::features::{PyFeatureSet, PyVectorSet};
use crate::io::{
    f32_payload, try_extract_array_interface_f32, try_extract_array_interface_u32, u32_payload,
};
use crate::learning;
use crate::rules::extract_node_feature_table;
use crate::zero_copy::{BufferDType, PyArrowRecordBatchView, PyBufferView, extract_arrow_batches};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow_array::RecordBatch;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyString};
use std::path::PathBuf;
use std::sync::Arc;
use tidegraph::{
    self as tg, CsvEdgeOpts, EdgeKernelSpec, Engine, Error, FeatureLoadOpts, Graph,
    ImplicitFeatureMap, ImplicitGraph, LocalMetaStore, NodeFeatureTable, PropagateSpec,
    QualityObjective, VizOpts,
};

#[pyclass(name = "NativeGraph")]
pub struct PyGraph {
    pub(crate) inner: Graph,
}

#[pymethods]
impl PyGraph {
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    #[getter]
    fn logical_num_edges(&self) -> usize {
        self.inner.logical_num_edges()
    }

    #[getter]
    fn num_self_loops(&self) -> usize {
        self.inner.num_self_loops()
    }

    #[getter]
    fn is_directed(&self) -> bool {
        self.inner.is_directed()
    }

    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[getter]
    fn is_disk_scanned(&self) -> bool {
        self.inner.is_disk_scanned()
    }

    #[getter]
    fn density(&self) -> f64 {
        self.inner.density()
    }

    #[getter]
    fn average_degree(&self) -> f64 {
        self.inner.average_degree()
    }

    #[getter]
    fn max_degree(&self) -> PyResult<u32> {
        self.inner.max_degree().map_err(to_py_err)
    }

    fn clear_gpu_cache(&self) {
        self.inner.clear_gpu_cache();
    }

    fn degree(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        self.degree_impl(py, node_id)
    }

    fn in_degree(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        self.in_degree_impl(py, node_id)
    }

    fn out_degree(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        self.out_degree_impl(py, node_id)
    }

    fn weighted_degree(&self, py: Python<'_>, node_id: usize) -> PyResult<f32> {
        self.weighted_degree_impl(py, node_id)
    }

    fn degrees(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        self.degrees_impl(py)
    }

    fn degree_histogram(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        self.degree_histogram_impl(py)
    }

    fn neighbors(&self, py: Python<'_>, node_id: usize) -> PyResult<(Vec<u32>, Vec<f32>)> {
        self.neighbors_impl(py, node_id)
    }

    fn has_edge(&self, py: Python<'_>, src: usize, dst: usize) -> PyResult<bool> {
        self.has_edge_impl(py, src, dst)
    }

    fn edge_weight(&self, py: Python<'_>, src: usize, dst: usize) -> PyResult<Option<f32>> {
        self.edge_weight_impl(py, src, dst)
    }

    #[pyo3(signature = (seeds, hops=1))]
    fn subgraph(&self, py: Python<'_>, seeds: Vec<u32>, hops: usize) -> PyResult<Self> {
        self.subgraph_impl(py, seeds, hops)
    }

    fn induced_subgraph(&self, py: Python<'_>, nodes: Vec<u32>) -> PyResult<Self> {
        self.induced_subgraph_impl(py, nodes)
    }

    fn filter_edges(&self, py: Python<'_>, min_weight: f32) -> PyResult<Self> {
        self.filter_edges_impl(py, min_weight)
    }

    fn to_undirected(&self, py: Python<'_>) -> PyResult<Self> {
        self.to_undirected_impl(py)
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Self> {
        self.transpose_impl(py)
    }

    fn csr_arrays(&self, py: Python<'_>) -> PyResult<(Vec<i64>, Vec<u32>, Vec<f32>)> {
        self.csr_arrays_impl(py)
    }

    fn csr_buffers(&self, py: Python<'_>) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)> {
        self.csr_buffers_impl(py)
    }

    fn node_names(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
        self.node_names_impl(py)
    }

    fn csr_views(&self, py: Python<'_>) -> PyResult<(PyBufferView, PyBufferView, PyBufferView)> {
        self.csr_views_impl(py)
    }

    fn timestamps_view(&self, py: Python<'_>) -> PyResult<Option<PyBufferView>> {
        self.timestamps_view_impl(py)
    }

    #[pyo3(signature=(fanouts,direction,replacement,cutoff_ms,random_seed,max_bytes,cancellation))]
    fn neighbor_sampler(
        &self,
        py: Python<'_>,
        fanouts: Vec<Option<usize>>,
        direction: &str,
        replacement: bool,
        cutoff_ms: Option<i64>,
        random_seed: u64,
        max_bytes: Option<usize>,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<learning::PyNeighborSampler> {
        self.neighbor_sampler_impl(
            py,
            fanouts,
            direction,
            replacement,
            cutoff_ms,
            random_seed,
            max_bytes,
            cancellation,
        )
    }

    fn host_memory_usage(&self, py: Python<'_>) -> PyResult<(usize, usize, usize)> {
        self.host_memory_usage_impl(py)
    }

    fn edge_index_view(&self, py: Python<'_>) -> PyResult<PyBufferView> {
        self.edge_index_view_impl(py)
    }

    fn pyg_views(
        &self,
        py: Python<'_>,
    ) -> PyResult<(usize, PyBufferView, PyBufferView, Option<PyBufferView>)> {
        self.pyg_views_impl(py)
    }

    #[getter]
    fn pending_delta_edges(&self) -> usize {
        self.pending_delta_edges_impl()
    }

    #[getter]
    fn has_timestamps(&self) -> bool {
        self.has_timestamps_impl()
    }

    fn add_edges(&mut self, py: Python<'_>, edges: Vec<(u32, u32, f32)>) -> PyResult<()> {
        self.add_edges_impl(py, edges)
    }

    fn add_temporal_edges(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u32, u32, f32, i64)>,
    ) -> PyResult<()> {
        self.add_temporal_edges_impl(py, edges)
    }

    fn remove_edges(&mut self, py: Python<'_>, pairs: Vec<(u32, u32)>) -> PyResult<()> {
        self.remove_edges_impl(py, pairs)
    }

    fn remove_edges_by_id(&mut self, py: Python<'_>, ids: Vec<(u32, u32, i64)>) -> PyResult<()> {
        self.remove_edges_by_id_impl(py, ids)
    }

    #[pyo3(signature=(ipc_path, *, cancellation=None))]
    fn compact_disk(
        &mut self,
        py: Python<'_>,
        ipc_path: &str,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<()> {
        self.compact_disk_impl(py, ipc_path, cancellation)
    }

    fn compact(&mut self, py: Python<'_>) -> PyResult<()> {
        self.compact_impl(py)
    }

    fn add_typed_edges(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u32, u32, f32, u16, i64)>,
    ) -> PyResult<()> {
        self.add_typed_edges_impl(py, edges)
    }

    fn set_node_types(&mut self, py: Python<'_>, updates: Vec<(u32, u16)>) -> PyResult<()> {
        self.set_node_types_impl(py, updates)
    }

    fn node_type(&self, node_id: usize) -> PyResult<u16> {
        self.node_type_impl(node_id)
    }

    fn compact_to_ipc(&self, py: Python<'_>, ipc_path: &str) -> PyResult<()> {
        self.compact_to_ipc_impl(py, ipc_path)
    }

    fn set_auto_compact_threshold(&mut self, threshold_edges: usize) {
        self.set_auto_compact_threshold_impl(threshold_edges)
    }

    fn filter_nodes_roaring(&self, py: Python<'_>, roaring_bytes: &[u8]) -> PyResult<Self> {
        self.filter_nodes_roaring_impl(py, roaring_bytes)
    }

    #[pyo3(signature = (seeds, roaring_bytes, hops=1))]
    fn subgraph_roaring(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        roaring_bytes: &[u8],
        hops: usize,
    ) -> PyResult<Self> {
        self.subgraph_roaring_impl(py, seeds, roaring_bytes, hops)
    }

    fn bfs_roaring(&self, py: Python<'_>, source: u32, roaring_bytes: &[u8]) -> PyResult<Vec<u32>> {
        self.bfs_roaring_impl(py, source, roaring_bytes)
    }

    #[pyo3(signature = (roaring_bytes, alpha=0.85, max_iters=50, tol_l1=1e-6))]
    fn pagerank_roaring(
        &self,
        py: Python<'_>,
        roaring_bytes: &[u8],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> PyResult<Vec<f32>> {
        self.pagerank_roaring_impl(py, roaring_bytes, alpha, max_iters, tol_l1)
    }

    #[pyo3(signature = (seeds, roaring_bytes, alpha=0.85, max_iters=50, tol_l1=1e-6))]
    fn ppr_roaring(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        roaring_bytes: &[u8],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> PyResult<Vec<f32>> {
        self.ppr_roaring_impl(py, seeds, roaring_bytes, alpha, max_iters, tol_l1)
    }

    #[pyo3(signature = (roaring_bytes, resolution=1.0))]
    fn leiden_roaring(
        &self,
        py: Python<'_>,
        roaring_bytes: &[u8],
        resolution: f32,
    ) -> PyResult<(Vec<u32>, f64)> {
        self.leiden_roaring_impl(py, roaring_bytes, resolution)
    }

    fn edge_timestamp_ms(&self, py: Python<'_>, src: usize, dst: usize) -> PyResult<Option<i64>> {
        self.edge_timestamp_ms_impl(py, src, dst)
    }

    fn filter_time_window(&self, py: Python<'_>, min_ts_ms: i64, max_ts_ms: i64) -> PyResult<Self> {
        self.filter_time_window_impl(py, min_ts_ms, max_ts_ms)
    }

    #[pyo3(signature = (data=None))]
    fn set_node_properties(
        &mut self,
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.set_node_properties_impl(py, data)
    }

    #[pyo3(signature = (data=None))]
    fn set_edge_properties(
        &mut self,
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.set_edge_properties_impl(py, data)
    }

    fn node_properties(&self, py: Python<'_>) -> PyResult<Option<PyArrowRecordBatchView>> {
        self.node_properties_impl(py)
    }

    fn edge_properties(&self, py: Python<'_>) -> PyResult<Option<PyArrowRecordBatchView>> {
        self.edge_properties_impl(py)
    }

    #[pyo3(signature = (root_dir, chunk_nodes=250_000))]
    fn export_graphar(&self, py: Python<'_>, root_dir: &str, chunk_nodes: usize) -> PyResult<()> {
        self.export_graphar_impl(py, root_dir, chunk_nodes)
    }

    fn export_ipc(&self, py: Python<'_>, ipc_path: &str) -> PyResult<()> {
        self.export_ipc_impl(py, ipc_path)
    }

    #[pyo3(signature = (csv_path, max_edges=1_000))]
    fn export_csv(&self, py: Python<'_>, csv_path: &str, max_edges: usize) -> PyResult<()> {
        self.export_csv_impl(py, csv_path, max_edges)
    }

    fn export_pg(&self, py: Python<'_>, dsn: &str, table: &str) -> PyResult<usize> {
        self.export_pg_impl(py, dsn, table)
    }

    fn export_node_scores_pg(
        &self,
        py: Python<'_>,
        dsn: &str,
        table: &str,
        scores: Vec<f32>,
    ) -> PyResult<usize> {
        self.export_node_scores_pg_impl(py, dsn, table, scores)
    }

    fn export_node_labels_pg(
        &self,
        py: Python<'_>,
        dsn: &str,
        table: &str,
        labels: Vec<u32>,
    ) -> PyResult<usize> {
        self.export_node_labels_pg_impl(py, dsn, table, labels)
    }

    #[pyo3(signature = (iterations=120, communities=None))]
    fn layout_forceatlas2(
        &self,
        py: Python<'_>,
        iterations: u32,
        communities: Option<Vec<u32>>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.layout_forceatlas2_impl(py, iterations, communities)
    }

    #[pyo3(signature = (
        title="TideGraph Network Explorer",
        coords=None,
        communities=None,
        node_scores=None,
        max_nodes=100_000,
        max_edges=500_000,
        dark_mode=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn to_html(
        &self,
        py: Python<'_>,
        title: &str,
        coords: Option<(Vec<f32>, Vec<f32>)>,
        communities: Option<Vec<u32>>,
        node_scores: Option<Vec<f32>>,
        max_nodes: usize,
        max_edges: usize,
        dark_mode: bool,
    ) -> PyResult<String> {
        self.to_html_impl(
            py,
            title,
            coords,
            communities,
            node_scores,
            max_nodes,
            max_edges,
            dark_mode,
        )
    }

    #[pyo3(signature = (
        html_path,
        title="TideGraph Network Explorer",
        coords=None,
        communities=None,
        node_scores=None,
        max_nodes=100_000,
        max_edges=500_000,
        dark_mode=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn export_html(
        &self,
        py: Python<'_>,
        html_path: &str,
        title: &str,
        coords: Option<(Vec<f32>, Vec<f32>)>,
        communities: Option<Vec<u32>>,
        node_scores: Option<Vec<f32>>,
        max_nodes: usize,
        max_edges: usize,
        dark_mode: bool,
    ) -> PyResult<()> {
        self.export_html_impl(
            py,
            html_path,
            title,
            coords,
            communities,
            node_scores,
            max_nodes,
            max_edges,
            dark_mode,
        )
    }

    #[pyo3(signature = (weighted=false, engine=None))]
    fn degree_centrality(
        &self,
        py: Python<'_>,
        weighted: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.degree_centrality_impl(py, weighted, engine)
    }

    #[pyo3(signature = (max_iters=100, tol=1e-6, engine=None))]
    fn eigenvector_centrality(
        &self,
        py: Python<'_>,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.eigenvector_centrality_impl(py, max_iters, tol, engine)
    }

    #[pyo3(signature = (alpha=0.1, beta=1.0, max_iters=100, tol=1e-6, engine=None))]
    fn katz_centrality(
        &self,
        py: Python<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.katz_centrality_impl(py, alpha, beta, max_iters, tol, engine)
    }

    #[pyo3(signature = (alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None))]
    fn pagerank(
        &self,
        py: Python<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.pagerank_impl(py, alpha, max_iters, tol_l1, engine)
    }

    #[pyo3(signature = (alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None))]
    fn pagerank_view(
        &self,
        py: Python<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<PyBufferView> {
        self.pagerank_view_impl(py, alpha, max_iters, tol_l1, engine)
    }

    #[pyo3(signature = (*, alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None, host_limit_bytes=None, scratch_limit_bytes=None, scratch_dir=None, chunk_cache_limit_bytes=None))]
    fn explain_pagerank_batches_json(
        &self,
        py: Python<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
        scratch_dir: Option<PathBuf>,
        chunk_cache_limit_bytes: Option<usize>,
    ) -> PyResult<String> {
        self.explain_pagerank_batches_json_impl(
            py,
            alpha,
            max_iters,
            tol_l1,
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
        )
    }

    #[pyo3(signature = (visit, *, alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None, host_limit_bytes=None, scratch_limit_bytes=None, scratch_dir=None, chunk_cache_limit_bytes=None, cancellation=None))]
    fn pagerank_batches_json(
        &self,
        py: Python<'_>,
        visit: Py<PyAny>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
        scratch_dir: Option<PathBuf>,
        chunk_cache_limit_bytes: Option<usize>,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<String> {
        self.pagerank_batches_json_impl(
            py,
            visit,
            alpha,
            max_iters,
            tol_l1,
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
            cancellation,
        )
    }

    #[pyo3(signature = (seeds, alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None))]
    fn ppr(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.ppr_impl(py, seeds, alpha, max_iters, tol_l1, engine)
    }

    #[pyo3(signature = (seeds, alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None))]
    fn ppr_view(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<PyBufferView> {
        self.ppr_view_impl(py, seeds, alpha, max_iters, tol_l1, engine)
    }

    #[pyo3(signature = (max_iters=100, tol=1e-6, engine=None))]
    fn hits(
        &self,
        py: Python<'_>,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.hits_impl(py, max_iters, tol, engine)
    }

    #[pyo3(signature = (k_samples=None, normalized=true, engine=None))]
    fn betweenness_centrality(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        normalized: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.betweenness_centrality_impl(py, k_samples, normalized, engine)
    }

    #[pyo3(signature = (k_samples=None, engine=None))]
    fn closeness_centrality(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.closeness_centrality_impl(py, k_samples, engine)
    }

    #[pyo3(signature = (k_samples=None, engine=None))]
    fn harmonic_centrality(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.harmonic_centrality_impl(py, k_samples, engine)
    }

    #[pyo3(signature = (source, engine=None))]
    fn bfs(&self, py: Python<'_>, source: u32, engine: Option<&str>) -> PyResult<Vec<u32>> {
        self.bfs_impl(py, source, engine)
    }

    #[pyo3(signature = (source, *, engine=None, host_limit_bytes=None, scratch_limit_bytes=None, scratch_dir=None, chunk_cache_limit_bytes=None))]
    fn explain_bfs_batches_json(
        &self,
        py: Python<'_>,
        source: u32,
        engine: Option<&str>,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
        scratch_dir: Option<PathBuf>,
        chunk_cache_limit_bytes: Option<usize>,
    ) -> PyResult<String> {
        self.explain_bfs_batches_json_impl(
            py,
            source,
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
        )
    }

    #[pyo3(signature = (source, visit, *, engine=None, host_limit_bytes=None, scratch_limit_bytes=None, scratch_dir=None, chunk_cache_limit_bytes=None, cancellation=None))]
    fn bfs_batches_json(
        &self,
        py: Python<'_>,
        source: u32,
        visit: Py<PyAny>,
        engine: Option<&str>,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
        scratch_dir: Option<PathBuf>,
        chunk_cache_limit_bytes: Option<usize>,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<String> {
        self.bfs_batches_json_impl(
            py,
            source,
            visit,
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
            cancellation,
        )
    }

    #[pyo3(signature = (*, engine=None, host_limit_bytes=None, scratch_limit_bytes=None, scratch_dir=None))]
    fn explain_wcc_batches_json(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
        scratch_dir: Option<PathBuf>,
    ) -> PyResult<String> {
        self.explain_wcc_batches_json_impl(
            py,
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
        )
    }

    #[pyo3(signature = (visit, *, engine=None, host_limit_bytes=None, scratch_limit_bytes=None, scratch_dir=None, cancellation=None))]
    fn wcc_batches_json(
        &self,
        py: Python<'_>,
        visit: Py<PyAny>,
        engine: Option<&str>,
        host_limit_bytes: Option<usize>,
        scratch_limit_bytes: Option<usize>,
        scratch_dir: Option<PathBuf>,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<String> {
        self.wcc_batches_json_impl(
            py,
            visit,
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            cancellation,
        )
    }

    #[pyo3(signature = (source, delta=0.5, engine=None))]
    fn sssp(
        &self,
        py: Python<'_>,
        source: u32,
        delta: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.sssp_impl(py, source, delta, engine)
    }

    #[pyo3(signature = (source, target, engine=None))]
    fn astar(
        &self,
        py: Python<'_>,
        source: u32,
        target: u32,
        engine: Option<&str>,
    ) -> PyResult<Option<(f32, Vec<u32>)>> {
        self.astar_impl(py, source, target, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn wcc(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        self.wcc_impl(py, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn scc(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        self.scc_impl(py, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn toposort(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        self.toposort_impl(py, engine)
    }

    #[pyo3(signature = (*, algorithm=None, engine=None, report=false))]
    fn mst_run(
        &self,
        py: Python<'_>,
        algorithm: Option<&str>,
        engine: Option<&str>,
        report: bool,
    ) -> PyResult<MstOutput> {
        self.mst_run_impl(py, algorithm, engine, report)
    }

    #[pyo3(signature = (*, algorithm=None, engine=None))]
    fn explain_mst_json(
        &self,
        py: Python<'_>,
        algorithm: Option<&str>,
        engine: Option<&str>,
    ) -> PyResult<String> {
        self.explain_mst_json_impl(py, algorithm, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn articulation_points(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        self.articulation_points_impl(py, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn bridges(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<(u32, u32)>> {
        self.bridges_impl(py, engine)
    }

    #[pyo3(signature = (resolution=1.0, objective="modularity", engine=None))]
    fn leiden(
        &self,
        py: Python<'_>,
        resolution: f32,
        objective: &str,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, f64)> {
        self.leiden_impl(py, resolution, objective, engine)
    }

    #[pyo3(signature = (resolution=1.0, engine=None))]
    fn louvain(
        &self,
        py: Python<'_>,
        resolution: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, f64)> {
        self.louvain_impl(py, resolution, engine)
    }

    #[pyo3(signature = (max_iters=30, engine=None))]
    fn lpa(
        &self,
        py: Python<'_>,
        max_iters: u32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, usize)> {
        self.lpa_impl(py, max_iters, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn k_core(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        self.k_core_impl(py, engine)
    }

    #[pyo3(signature = (engine=None))]
    #[allow(clippy::type_complexity)]
    fn triangles(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<(u64, Vec<u64>, Vec<f32>, f64, f64)> {
        self.triangles_impl(py, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn clustering_coefficient(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<f32>> {
        self.clustering_coefficient_impl(py, engine)
    }

    #[pyo3(signature = (source, engine=None))]
    fn bellman_ford(
        &self,
        py: Python<'_>,
        source: u32,
        engine: Option<&str>,
    ) -> PyResult<(bool, Vec<f32>, Vec<u32>)> {
        self.bellman_ford_impl(py, source, engine)
    }

    #[pyo3(signature = (source, target, k=5, engine=None))]
    fn k_shortest_paths(
        &self,
        py: Python<'_>,
        source: u32,
        target: u32,
        k: usize,
        engine: Option<&str>,
    ) -> PyResult<Vec<(f32, Vec<u32>)>> {
        self.k_shortest_paths_impl(py, source, target, k, engine)
    }

    #[pyo3(signature = (source=None, engine=None))]
    fn find_cycle(
        &self,
        py: Python<'_>,
        source: Option<u32>,
        engine: Option<&str>,
    ) -> PyResult<Option<Vec<u32>>> {
        self.find_cycle_impl(py, source, engine)
    }

    #[pyo3(signature = (source, sink, engine=None))]
    fn max_flow(
        &self,
        py: Python<'_>,
        source: u32,
        sink: u32,
        engine: Option<&str>,
    ) -> PyResult<(f64, Vec<bool>)> {
        self.max_flow_impl(py, source, sink, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn k_truss(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<TrussResult> {
        self.k_truss_impl(py, engine)
    }

    #[pyo3(signature = (engine=None))]
    fn greedy_coloring(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<(u32, Vec<u32>)> {
        self.greedy_coloring_impl(py, engine)
    }

    #[pyo3(signature = (pairs, metric="adamic_adar", engine=None))]
    fn link_prediction(
        &self,
        py: Python<'_>,
        pairs: Vec<(u32, u32)>,
        metric: &str,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        self.link_prediction_impl(py, pairs, metric, engine)
    }

    #[pyo3(signature = (max_cardinality=false, engine=None))]
    fn max_weight_matching(
        &self,
        py: Python<'_>,
        max_cardinality: bool,
        engine: Option<&str>,
    ) -> PyResult<MatchingResult> {
        self.max_weight_matching_impl(py, max_cardinality, engine)
    }

    #[pyo3(signature = (terminals, engine=None))]
    fn steiner_tree(
        &self,
        py: Python<'_>,
        terminals: Vec<u32>,
        engine: Option<&str>,
    ) -> PyResult<Vec<(u32, u32, f32)>> {
        self.steiner_tree_impl(py, terminals, engine)
    }

    #[pyo3(signature = (spec_json, nodes=None, node_name_col=None, vectors=None, vector_dim=None, sparse_features=None, engine=None))]
    fn map_edges_kernel(
        &self,
        py: Python<'_>,
        spec_json: &str,
        nodes: Option<&Bound<'_, PyAny>>,
        node_name_col: Option<&str>,
        vectors: Option<&Bound<'_, PyAny>>,
        vector_dim: Option<usize>,
        sparse_features: Option<&PyFeatureSet>,
        engine: Option<&str>,
    ) -> PyResult<PyGraph> {
        self.map_edges_kernel_impl(
            py,
            spec_json,
            nodes,
            node_name_col,
            vectors,
            vector_dim,
            sparse_features,
            engine,
        )
    }

    #[pyo3(signature = (spec_json, init_state, channels=1, nodes=None, node_name_col=None, vectors=None, vector_dim=None, sparse_features=None, engine=None))]
    fn propagate_kernel(
        &self,
        py: Python<'_>,
        spec_json: &str,
        init_state: &Bound<'_, PyAny>,
        channels: usize,
        nodes: Option<&Bound<'_, PyAny>>,
        node_name_col: Option<&str>,
        vectors: Option<&Bound<'_, PyAny>>,
        vector_dim: Option<usize>,
        sparse_features: Option<&PyFeatureSet>,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, usize, u32, f32)> {
        self.propagate_kernel_impl(
            py,
            spec_json,
            init_state,
            channels,
            nodes,
            node_name_col,
            vectors,
            vector_dim,
            sparse_features,
            engine,
        )
    }

    #[pyo3(signature = (
        anchors,
        alpha=0.85,
        eps=1e-4,
        degree_penalty=0.5,
        reverse_weight_scale=0.7,
        max_nodes=48,
        max_edges=128,
        max_hops=3,
        bridge_anchors=true,
        node_type_mask=0,
        edge_type_mask=0,
        roaring_mask=None,
        time_half_life_ms=None,
        reference_ts_ms=None,
        time_window_ms=None,
        causal_order="none",
        max_hop_lag_ms=None,
        engine=None
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn context_subgraph(
        &self,
        py: Python<'_>,
        anchors: Vec<(u32, f32)>,
        alpha: f32,
        eps: f32,
        degree_penalty: f32,
        reverse_weight_scale: f32,
        max_nodes: usize,
        max_edges: usize,
        max_hops: usize,
        bridge_anchors: bool,
        node_type_mask: u64,
        edge_type_mask: u64,
        roaring_mask: Option<Vec<u8>>,
        time_half_life_ms: Option<i64>,
        reference_ts_ms: Option<i64>,
        time_window_ms: Option<(i64, i64)>,
        causal_order: &str,
        max_hop_lag_ms: Option<i64>,
        engine: Option<&str>,
    ) -> PyResult<(
        Vec<(u32, Option<String>, u16, f32, f32, f32, u32, bool, bool)>,
        Vec<(u32, u32, f32, u16, i64, Option<i64>, bool)>,
        PyGraph,
    )> {
        self.context_subgraph_impl(
            py,
            anchors,
            alpha,
            eps,
            degree_penalty,
            reverse_weight_scale,
            max_nodes,
            max_edges,
            max_hops,
            bridge_anchors,
            node_type_mask,
            edge_type_mask,
            roaring_mask,
            time_half_life_ms,
            reference_ts_ms,
            time_window_ms,
            causal_order,
            max_hop_lag_ms,
            engine,
        )
    }

    #[pyo3(signature = (
        seeds,
        max_hops=4,
        max_nodes=64,
        max_edges=192,
        order="non_decreasing",
        time_window_ms=None,
        max_hop_lag_ms=None,
        node_type_mask=0,
        edge_type_mask=0,
        roaring_mask=None,
        engine=None
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn causal_subgraph(
        &self,
        py: Python<'_>,
        seeds: Vec<(u32, Option<i64>)>,
        max_hops: usize,
        max_nodes: usize,
        max_edges: usize,
        order: &str,
        time_window_ms: Option<(i64, i64)>,
        max_hop_lag_ms: Option<i64>,
        node_type_mask: u64,
        edge_type_mask: u64,
        roaring_mask: Option<Vec<u8>>,
        engine: Option<&str>,
    ) -> PyResult<(
        Vec<(u32, Option<String>, u16, Option<i64>, u32)>,
        Vec<(u32, u32, f32, u16, i64, Option<i64>, bool)>,
        PyGraph,
    )> {
        self.causal_subgraph_impl(
            py,
            seeds,
            max_hops,
            max_nodes,
            max_edges,
            order,
            time_window_ms,
            max_hop_lag_ms,
            node_type_mask,
            edge_type_mask,
            roaring_mask,
            engine,
        )
    }

    #[pyo3(signature = (labels, group_count, method, engine=None, cancellation=None))]
    fn sbm_fit_json(
        &self,
        py: Python<'_>,
        labels: &Bound<'_, PyAny>,
        group_count: usize,
        method: &str,
        engine: Option<&str>,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<String> {
        self.sbm_fit_json_impl(py, labels, group_count, method, engine, cancellation)
    }

    #[pyo3(signature = (opts_json, engine=None))]
    fn ergm_fit_json(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<String> {
        self.ergm_fit_json_impl(py, opts_json, engine)
    }

    #[pyo3(signature = (opts_json, engine=None))]
    fn ergm_simulate_json(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<PyGraph> {
        self.ergm_simulate_json_impl(py, opts_json, engine)
    }

    #[pyo3(signature = (opts_json, engine=None))]
    fn ergm_gof_json(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<String> {
        self.ergm_gof_json_impl(py, opts_json, engine)
    }
}
