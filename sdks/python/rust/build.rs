//! Feature/vector loaders, `PyImplicitGraph`, and subgraph/delta mutation helpers.
#![allow(unused_imports)]

use crate::batches;
use crate::batches::PyCancellationToken;
use crate::engine::parse_py_engine;
use crate::error::{
    BackendUnavailableError, BackendUnsupportedError, BudgetExceededError, InvalidArgumentError,
    IoError, TideGraphError, TideGraphRuntimeError, on_thread, to_py_err,
};
use crate::features::{PyFeatureSet, PyVectorSet};
use crate::graph::PyGraph;
use crate::io::{
    f32_payload, try_extract_array_interface_f32, try_extract_array_interface_u32, u32_payload,
};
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

#[pyfunction]
#[pyo3(signature=(csv_path,has_header=true,delimiter=",",item_sep="|",weighted_idf=true,node_col=None,features_col=None,mode="auto",tile_nodes=250_000,cache_dir=None,host_limit_bytes=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_load_features_csv(
    py: Python<'_>,
    csv_path: &str,
    has_header: bool,
    delimiter: &str,
    item_sep: &str,
    weighted_idf: bool,
    node_col: Option<String>,
    features_col: Option<String>,
    mode: &str,
    tile_nodes: usize,
    cache_dir: Option<String>,
    host_limit_bytes: Option<usize>,
) -> PyResult<PyFeatureSet> {
    if delimiter.len() != 1 || item_sep.chars().count() != 1 {
        return Err(to_py_err(Error::InvalidArgument(
            "expected a single byte delimiter and one item separator".into(),
        )));
    }
    let opts = FeatureLoadOpts {
        has_header,
        delimiter: delimiter.as_bytes()[0],
        item_sep: item_sep.chars().next().unwrap_or('|'),
        weighted_idf,
        node_col,
        features_col,
        mode: mode.parse().map_err(to_py_err)?,
        tile_nodes,
        cache_dir: cache_dir.map(PathBuf::from),
        host_limit_bytes,
        ..Default::default()
    };
    on_thread(py, move || {
        let inner = tg::load_features_csv(&PathBuf::from(csv_path), &opts)?;
        Ok(PyFeatureSet { inner })
    })
}

#[pyfunction]
#[pyo3(signature=(parquet_path,node_col=None,features_col=None,weighted_idf=true,mode="auto",tile_nodes=250_000,cache_dir=None,host_limit_bytes=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_load_features_parquet(
    py: Python<'_>,
    parquet_path: &str,
    node_col: Option<String>,
    features_col: Option<String>,
    weighted_idf: bool,
    mode: &str,
    tile_nodes: usize,
    cache_dir: Option<String>,
    host_limit_bytes: Option<usize>,
) -> PyResult<PyFeatureSet> {
    let opts = FeatureLoadOpts {
        node_col,
        features_col,
        weighted_idf,
        mode: mode.parse().map_err(to_py_err)?,
        tile_nodes,
        cache_dir: cache_dir.map(PathBuf::from),
        host_limit_bytes,
        ..Default::default()
    };
    on_thread(py, move || {
        let inner = tg::load_features_parquet(&PathBuf::from(parquet_path), &opts)?;
        Ok(PyFeatureSet { inner })
    })
}

#[pyfunction]
#[pyo3(signature = (node_names, feature_sets, weighted_idf=true))]
pub fn py_encode_features_slice(
    py: Python<'_>,
    node_names: Vec<String>,
    feature_sets: Vec<Vec<String>>,
    weighted_idf: bool,
) -> PyResult<PyFeatureSet> {
    on_thread(py, move || {
        let fs = tg::encode_features_slice(&node_names, &feature_sets, weighted_idf)?;
        Ok(PyFeatureSet { inner: fs })
    })
}

#[pyfunction]
#[pyo3(signature = (flat_data, dim, node_names=None))]
pub fn py_load_vectors(
    py: Python<'_>,
    flat_data: &Bound<'_, PyAny>,
    dim: usize,
    node_names: Option<Vec<String>>,
) -> PyResult<PyVectorSet> {
    let values = f32_payload(flat_data, "flat_data")?;
    on_thread(py, move || {
        let vs = tg::load_vectors(&values, dim, node_names)?;
        Ok(PyVectorSet { inner: vs })
    })
}

#[pyclass(name = "NativeImplicitGraph")]
#[derive(Clone)]
pub struct PyImplicitGraph {
    inner: ImplicitGraph,
    raw_dim: usize,
}

#[pymethods]
impl PyImplicitGraph {
    #[new]
    #[pyo3(signature = (num_nodes, dim, query_factors, key_factors=None, feature_map_json=None, node_names=None))]
    fn new(
        py: Python<'_>,
        num_nodes: usize,
        dim: usize,
        query_factors: &Bound<'_, PyAny>,
        key_factors: Option<&Bound<'_, PyAny>>,
        feature_map_json: Option<&str>,
        node_names: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let q_vec = f32_payload(query_factors, "query_factors")?;
        let k_vec = match key_factors {
            Some(k) if !k.is_none() => Some(f32_payload(k, "key_factors")?),
            _ => None,
        };
        let fmap = match feature_map_json {
            Some(s) if !s.trim().is_empty() => {
                ImplicitFeatureMap::from_json(s).map_err(to_py_err)?
            }
            _ => ImplicitFeatureMap::Identity,
        };
        on_thread(py, move || {
            let ig = ImplicitGraph::from_factors(
                num_nodes,
                dim,
                &q_vec,
                k_vec.as_deref(),
                fmap,
                node_names,
            )?;
            Ok(Self {
                inner: ig,
                raw_dim: dim,
            })
        })
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn raw_dim(&self) -> usize {
        self.raw_dim
    }

    #[getter]
    fn effective_dim(&self) -> usize {
        self.inner.latent_dim()
    }

    #[getter]
    fn is_symmetric(&self) -> bool {
        self.inner.is_symmetric()
    }

    fn out_degrees(&self) -> Vec<f32> {
        self.inner.out_degrees().to_vec()
    }

    fn in_degrees(&self) -> Vec<f32> {
        self.inner.in_degrees().to_vec()
    }

    fn spmv_forward(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
        let xv = f32_payload(x, "x")?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.spmv_forward(&xv))
    }

    fn spmv_transpose(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
        let xv = f32_payload(x, "x")?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.spmv_transpose(&xv))
    }

    #[pyo3(signature = (alpha=0.85, max_iters=50, tol_l1=1e-6))]
    fn pagerank(
        &self,
        py: Python<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> PyResult<Vec<f32>> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            Ok(inner.pagerank(alpha, max_iters, tol_l1)?.scores.into_vec())
        })
    }

    #[pyo3(signature = (seeds, alpha=0.85, max_iters=50, tol_l1=1e-6))]
    fn ppr(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> PyResult<Vec<f32>> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            Ok(inner
                .ppr(&seeds, alpha, max_iters, tol_l1)?
                .scores
                .into_vec())
        })
    }

    #[pyo3(signature = (max_iters=50, tol=1e-6))]
    fn hits(&self, py: Python<'_>, max_iters: u32, tol: f32) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let r = inner.hits(max_iters, tol)?;
            Ok((r.hubs.into_vec(), r.authorities.into_vec()))
        })
    }

    #[pyo3(signature = (max_iters=100, tol=1e-6))]
    fn eigenvector_centrality(
        &self,
        py: Python<'_>,
        max_iters: u32,
        tol: f32,
    ) -> PyResult<Vec<f32>> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            Ok(inner
                .eigenvector_centrality(max_iters, tol)?
                .scores
                .into_vec())
        })
    }

    #[pyo3(signature = (alpha=0.1, beta=1.0, max_iters=100, tol=1e-6))]
    fn katz_centrality(
        &self,
        py: Python<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> PyResult<Vec<f32>> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            Ok(inner
                .katz_centrality(alpha, beta, max_iters, tol)?
                .scores
                .into_vec())
        })
    }

    #[pyo3(signature = (signal, channels=1, alpha=0.5, steps=3))]
    fn diffuse(
        &self,
        py: Python<'_>,
        signal: &Bound<'_, PyAny>,
        channels: usize,
        alpha: f32,
        steps: u32,
    ) -> PyResult<Vec<f32>> {
        let sig = f32_payload(signal, "signal")?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.diffuse(&sig, channels, alpha, steps))
    }

    #[pyo3(signature = (top_k=16, threshold_tau=0.0))]
    fn materialize_topk(
        &self,
        py: Python<'_>,
        top_k: usize,
        threshold_tau: f32,
    ) -> PyResult<PyGraph> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.materialize_topk(top_k, threshold_tau)?;
            Ok(PyGraph { inner: g })
        })
    }
}

#[pyfunction]
pub fn py_load_vectors_pg(py: Python<'_>, dsn: &str, query: &str) -> PyResult<PyVectorSet> {
    let dsn_s = dsn.to_string();
    let query_s = query.to_string();
    on_thread(py, move || {
        let vs = tg::load_vectors_pg(&dsn_s, &query_s)?;
        Ok(PyVectorSet { inner: vs })
    })
}

impl PyGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn degree_impl(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.degree(node_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn in_degree_impl(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.in_degree(node_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn out_degree_impl(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.out_degree(node_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn weighted_degree_impl(&self, py: Python<'_>, node_id: usize) -> PyResult<f32> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.weighted_degree(node_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn degrees_impl(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.degrees())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn degree_histogram_impl(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.degree_histogram())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn neighbors_impl(
        &self,
        py: Python<'_>,
        node_id: usize,
    ) -> PyResult<(Vec<u32>, Vec<f32>)> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.neighbors(node_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn has_edge_impl(&self, py: Python<'_>, src: usize, dst: usize) -> PyResult<bool> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.has_edge(src, dst))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn edge_weight_impl(
        &self,
        py: Python<'_>,
        src: usize,
        dst: usize,
    ) -> PyResult<Option<f32>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.edge_weight(src, dst))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn subgraph_impl(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        hops: usize,
    ) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.subgraph(&seeds, hops)?;
            Ok(Self { inner: sub })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn induced_subgraph_impl(&self, py: Python<'_>, nodes: Vec<u32>) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.induced_subgraph(&nodes)?;
            Ok(Self { inner: sub })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn filter_edges_impl(&self, py: Python<'_>, min_weight: f32) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.filter_edges(min_weight)?;
            Ok(Self { inner: sub })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn to_undirected_impl(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.to_undirected()?;
            Ok(Self { inner: g })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transpose_impl(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.transpose()?;
            Ok(Self { inner: g })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pending_delta_edges_impl(&self) -> usize {
        self.inner.pending_delta_edges()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn has_timestamps_impl(&self) -> bool {
        self.inner.has_timestamps()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_edges_impl(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u32, u32, f32)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.add_edges(&edges))
            .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_temporal_edges_impl(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u32, u32, f32, i64)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.add_temporal_edges(&edges))
            .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn remove_edges_impl(
        &mut self,
        py: Python<'_>,
        pairs: Vec<(u32, u32)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.remove_edges(&pairs))
            .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn remove_edges_by_id_impl(
        &mut self,
        py: Python<'_>,
        ids: Vec<(u32, u32, i64)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(move || {
            graph.apply_edit(tg::GraphEdit::RemoveById(tg::EdgeTargets::tuples(&ids)))
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compact_disk_impl(
        &mut self,
        py: Python<'_>,
        ipc_path: &str,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        let token = batches::token(cancellation);
        let path = PathBuf::from(ipc_path);
        py.allow_threads(move || graph.compact_disk(&path, &token))
            .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compact_impl(&mut self, py: Python<'_>) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.compact()).map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_typed_edges_impl(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u32, u32, f32, u16, i64)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.add_typed_edges(&edges))
            .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_node_types_impl(
        &mut self,
        py: Python<'_>,
        updates: Vec<(u32, u16)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.set_node_types(&updates))
            .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn node_type_impl(&self, node_id: usize) -> PyResult<u16> {
        self.inner.node_type(node_id).map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compact_to_ipc_impl(&self, py: Python<'_>, ipc_path: &str) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.compact_to_ipc(&PathBuf::from(ipc_path)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_auto_compact_threshold_impl(&mut self, threshold_edges: usize) {
        self.inner.set_auto_compact_threshold(threshold_edges);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn filter_nodes_roaring_impl(
        &self,
        py: Python<'_>,
        roaring_bytes: &[u8],
    ) -> PyResult<Self> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            let sub = inner.filter_nodes_roaring(&mask)?;
            Ok(Self { inner: sub })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn subgraph_roaring_impl(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        roaring_bytes: &[u8],
        hops: usize,
    ) -> PyResult<Self> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            let sub = inner.subgraph_roaring(&seeds, hops, &mask)?;
            Ok(Self { inner: sub })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn edge_timestamp_ms_impl(
        &self,
        py: Python<'_>,
        src: usize,
        dst: usize,
    ) -> PyResult<Option<i64>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.edge_timestamp_ms(src, dst))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn filter_time_window_impl(
        &self,
        py: Python<'_>,
        min_ts_ms: i64,
        max_ts_ms: i64,
    ) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.filter_time_window(min_ts_ms, max_ts_ms)?;
            Ok(Self { inner: sub })
        })
    }
}
