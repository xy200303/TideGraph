//! Thin PyO3 native extension binding the `tidegraph` facade to Python (`import tidegraph as tg`).
//! Zero compute or scheduling logic is duplicated here.

#![allow(clippy::too_many_arguments, linker_messages)]

mod batches;
mod features;
mod learning;
use features::{PyFeatureSet, PyVectorSet};
mod training;
use batches::PyCancellationToken;
mod plugin_bridge;
mod zero_copy;

use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tidegraph::{
    self as tg, CsvEdgeOpts, EdgeKernelSpec, Engine, Error, FeatureLoadOpts, Graph,
    ImplicitFeatureMap, ImplicitGraph, LocalMetaStore, NodeFeatureTable, PropagateSpec,
    QualityObjective, VizOpts,
};

use plugin_bridge::{
    PyClusterHandle, PyWorkerServer, py_connect_cluster, py_current_engine, py_list_backends_json,
    py_register_backend, py_register_inproc_cluster, py_serve_worker_blocking, py_start_worker,
    py_unregister_backend,
};
use zero_copy::{
    PyArrowRecordBatchView, PyBufferView, extract_arrow_batches, try_extract_array_interface_f32,
    try_extract_array_interface_u32,
};

create_exception!(_native, TideGraphError, PyException);
create_exception!(_native, InvalidArgumentError, TideGraphError);
create_exception!(_native, IoError, TideGraphError);
create_exception!(_native, BackendUnavailableError, TideGraphError);
create_exception!(_native, BackendUnsupportedError, TideGraphError);
create_exception!(_native, TideGraphRuntimeError, TideGraphError);
create_exception!(_native, BudgetExceededError, TideGraphRuntimeError);

pub(crate) fn to_py_err(err: Error) -> PyErr {
    let message = err.to_string();
    match err {
        Error::Cancelled => pyo3::exceptions::PyInterruptedError::new_err(message),
        Error::VersionUnavailable { .. } => pyo3::exceptions::PyLookupError::new_err(message),
        Error::InvalidArgument(_) => InvalidArgumentError::new_err(message),
        Error::Io(_) | Error::Csv(_) | Error::Arrow(_) | Error::Parquet(_) => {
            IoError::new_err(message)
        }
        Error::BackendNotAvailable { .. } => BackendUnavailableError::new_err(message),
        Error::BackendUnsupported { .. } => BackendUnsupportedError::new_err(message),
        Error::BudgetExceeded {
            worker,
            resource,
            requested_bytes,
            available_bytes,
        } => {
            let (kind, id) = match resource {
                tg::Resource::Host => ("host", None),
                tg::Resource::Device(id) => ("device", Some(id)),
                tg::Resource::Scratch(id) => ("scratch", Some(id)),
                tg::Resource::Flight => ("flight", None),
            };
            // Preserve the native reservation failure without parsing display text.
            let error = BudgetExceededError::new_err(message);
            let details = Python::with_gil(|py| {
                let value = error.value(py);
                value.setattr("worker", worker)?;
                value.setattr("resource", kind)?;
                value.setattr("resource_id", id)?;
                value.setattr("requested_bytes", requested_bytes)?;
                value.setattr("available_bytes", available_bytes)
            });
            match details {
                Ok(()) => error,
                Err(err) => err,
            }
        }
        Error::Json(_) | Error::Runtime(_) | Error::Internal(_) => {
            TideGraphRuntimeError::new_err(message)
        }
    }
}

/// Run `f` on the calling thread with the GIL released.
///
/// Every native call that can take longer than a few microseconds goes through here, so other
/// Python threads keep running and `Ctrl-C` reaches the interpreter.
fn on_thread<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> tg::Result<T> + Send,
{
    py.allow_threads(f).map_err(to_py_err)
}

/// Decode a little-endian `bytes`/`bytearray` payload into `f32` values.
///
/// The wheel is built for the 3.10 limited API, which has no buffer-protocol entry point, so bulk
/// data crosses as raw bytes: `numpy.asarray(x, dtype='<f4').tobytes()` and `array.array('f')`
/// both fit, and one Python call replaces per-element conversion.
fn f32_payload(value: &Bound<'_, PyAny>, argument: &str) -> PyResult<Vec<f32>> {
    if let Ok(bytes) = value.downcast::<PyBytes>() {
        let raw = bytes.as_bytes();
        if raw.len() % 4 != 0 {
            return Err(InvalidArgumentError::new_err(format!(
                "{argument} must contain a whole number of f32 values"
            )));
        }
        return Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect());
    }
    if let Some(arr) = try_extract_array_interface_f32(value)? {
        return Ok(arr);
    }
    value.extract::<Vec<f32>>()
}

/// Decode a little-endian `bytes`/`bytearray` or NumPy `uint32` payload into `u32` values.
fn u32_payload(value: &Bound<'_, PyAny>, argument: &str) -> PyResult<Vec<u32>> {
    if let Ok(bytes) = value.downcast::<PyBytes>() {
        let raw = bytes.as_bytes();
        if raw.len() % 4 != 0 {
            return Err(InvalidArgumentError::new_err(format!(
                "{argument} must contain a whole number of u32 values"
            )));
        }
        return Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect());
    }
    if let Some(arr) = try_extract_array_interface_u32(value)? {
        return Ok(arr);
    }
    value.extract::<Vec<u32>>()
}

fn parse_py_engine(engine: Option<&str>) -> PyResult<Engine> {
    tg::ensure_builtin_backends().map_err(to_py_err)?;
    match engine {
        None => tg::resolve_engine(None).map_err(to_py_err),
        Some(name) => Engine::parse_str(name).map_err(to_py_err),
    }
}

type MstOutput = (Vec<(u32, u32, f32)>, Option<String>);
type TrussResult = (u32, Vec<(u32, u32, u32)>);
type MatchingResult = (f64, Vec<(u32, u32, f32)>);

fn mst_options(algorithm: Option<&str>, engine: Option<&str>) -> PyResult<tg::MstOptions> {
    Ok(tg::MstOptions {
        algorithm: algorithm.map(str::parse).transpose().map_err(to_py_err)?,
        engine: engine
            .map(Engine::parse_str)
            .transpose()
            .map_err(to_py_err)?,
    })
}

fn extract_node_feature_table(
    py: Python<'_>,
    nodes: Option<&Bound<'_, PyAny>>,
    node_name_col: Option<&str>,
    vectors: Option<&Bound<'_, PyAny>>,
    vector_dim: Option<usize>,
    sparse_features: Option<&PyFeatureSet>,
    num_nodes_hint: Option<usize>,
) -> PyResult<Option<NodeFeatureTable>> {
    let has_any = nodes.is_some_and(|n| !n.is_none())
        || vectors.is_some_and(|v| !v.is_none())
        || sparse_features.is_some();
    if !has_any {
        return Ok(num_nodes_hint.map(NodeFeatureTable::new));
    }

    let mut table = if let Some(n_obj) = nodes
        && !n_obj.is_none()
    {
        let batches = extract_arrow_batches(py, n_obj)?;
        NodeFeatureTable::from_arrow_batches(batches.as_slice(), node_name_col)
            .map_err(to_py_err)?
    } else if let Some(v_obj) = vectors
        && !v_obj.is_none()
    {
        let inferred_n = if let Ok(vs) = v_obj.downcast::<PyVectorSet>() {
            vs.borrow().inner.num_nodes()
        } else {
            let dim = vector_dim.ok_or_else(|| {
                InvalidArgumentError::new_err(
                    "vector_dim is required when passing raw f32 vectors without a VectorSet",
                )
            })?;
            if dim == 0 {
                return Err(InvalidArgumentError::new_err("vector_dim must be >= 1"));
            }
            let flat = f32_payload(v_obj, "vectors")?;
            if flat.len() % dim != 0 {
                return Err(InvalidArgumentError::new_err(format!(
                    "vectors length {} is not divisible by vector_dim {}",
                    flat.len(),
                    dim
                )));
            }
            flat.len() / dim
        };
        NodeFeatureTable::new(inferred_n)
    } else if let Some(fs) = sparse_features {
        NodeFeatureTable::new(fs.inner.num_nodes())
    } else {
        NodeFeatureTable::new(num_nodes_hint.unwrap_or(0))
    };

    if let Some(v_obj) = vectors
        && !v_obj.is_none()
    {
        if let Ok(vs) = v_obj.downcast::<PyVectorSet>() {
            table = table
                .with_dense_vector_set(vs.borrow().inner.as_dense_arc())
                .map_err(to_py_err)?;
        } else {
            let dim = vector_dim.ok_or_else(|| {
                InvalidArgumentError::new_err("vector_dim is required when passing raw f32 vectors")
            })?;
            let flat = f32_payload(v_obj, "vectors")?;
            table = table.with_raw_vectors(dim, flat).map_err(to_py_err)?;
        }
    }

    if let Some(fs) = sparse_features {
        let bip = fs.inner.to_bipartite_arc().map_err(to_py_err)?;
        table = table.with_sparse_feature_set(bip).map_err(to_py_err)?;
    }

    Ok(Some(table))
}

#[pyclass(name = "NativeGraph")]
#[derive(Clone)]
pub struct PyGraph {
    inner: Graph,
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
        let inner = self.inner.clone();
        on_thread(py, move || inner.degree(node_id))
    }

    fn in_degree(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.in_degree(node_id))
    }

    fn out_degree(&self, py: Python<'_>, node_id: usize) -> PyResult<u32> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.out_degree(node_id))
    }

    fn weighted_degree(&self, py: Python<'_>, node_id: usize) -> PyResult<f32> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.weighted_degree(node_id))
    }

    fn degrees(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.degrees())
    }

    fn degree_histogram(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.degree_histogram())
    }

    fn neighbors(&self, py: Python<'_>, node_id: usize) -> PyResult<(Vec<u32>, Vec<f32>)> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.neighbors(node_id))
    }

    fn has_edge(&self, py: Python<'_>, src: usize, dst: usize) -> PyResult<bool> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.has_edge(src, dst))
    }

    fn edge_weight(&self, py: Python<'_>, src: usize, dst: usize) -> PyResult<Option<f32>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.edge_weight(src, dst))
    }

    #[pyo3(signature = (seeds, hops=1))]
    fn subgraph(&self, py: Python<'_>, seeds: Vec<u32>, hops: usize) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.subgraph(&seeds, hops)?;
            Ok(Self { inner: sub })
        })
    }

    fn induced_subgraph(&self, py: Python<'_>, nodes: Vec<u32>) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.induced_subgraph(&nodes)?;
            Ok(Self { inner: sub })
        })
    }

    fn filter_edges(&self, py: Python<'_>, min_weight: f32) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.filter_edges(min_weight)?;
            Ok(Self { inner: sub })
        })
    }

    fn to_undirected(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.to_undirected()?;
            Ok(Self { inner: g })
        })
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.transpose()?;
            Ok(Self { inner: g })
        })
    }

    fn csr_arrays(&self, py: Python<'_>) -> PyResult<(Vec<i64>, Vec<u32>, Vec<f32>)> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let csr = inner.as_csr()?;
            Ok((csr.indptr.clone(), csr.indices.clone(), csr.weights.clone()))
        })
    }

    /// Zero-copy friendly CSR export: three little-endian `bytes` payloads.
    ///
    /// `numpy.frombuffer(payload, dtype='<i8')` views them without copying and without a
    /// per-element Python object.
    fn csr_buffers(&self, py: Python<'_>) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)> {
        let inner = self.inner.clone();
        let (indptr, indices, weights) = on_thread(py, move || {
            let csr = inner.as_csr()?;
            Ok((
                csr.indptr
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<u8>>(),
                csr.indices
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<u8>>(),
                csr.weights
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ))
        })?;
        Ok((
            PyBytes::new(py, &indptr).unbind(),
            PyBytes::new(py, &indices).unbind(),
            PyBytes::new(py, &weights).unbind(),
        ))
    }

    fn node_names(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.load_node_names())
    }

    /// True zero-copy CSR `BufferView` triple `(indptr, indices, weights)` implementing
    /// `__array_interface__`, `__dlpack__`, and `__arrow_c_array__`.
    fn csr_views(&self, py: Python<'_>) -> PyResult<(PyBufferView, PyBufferView, PyBufferView)> {
        let inner = self.inner.clone();
        let csr = on_thread(py, move || inner.shared_csr())?;
        Ok(PyBufferView::from_csr_triple(csr))
    }

    /// True zero-copy millisecond edge timestamp `BufferView` (`Int64`, length `num_edges`) if attached.
    fn timestamps_view(&self, py: Python<'_>) -> PyResult<Option<PyBufferView>> {
        let inner = self.inner.clone();
        let csr = on_thread(py, move || inner.shared_csr())?;
        Ok(PyBufferView::from_csr_timestamps(csr))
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
        let options = tg::SampleOptions {
            fanouts,
            direction: match direction {
                "in" => tg::SampleDirection::Incoming,
                "out" => tg::SampleDirection::Outgoing,
                _ => {
                    return Err(InvalidArgumentError::new_err(
                        "direction must be 'in' or 'out'",
                    ));
                }
            },
            replacement,
            cutoff_ms,
            random_seed,
            max_bytes: max_bytes.unwrap_or(usize::MAX),
            cancellation: batches::token(cancellation),
        };
        on_thread(py, || {
            self.inner
                .neighbor_sampler(options)
                .map(learning::PyNeighborSampler)
        })
    }

    fn host_memory_usage(&self, py: Python<'_>) -> PyResult<(usize, usize, usize)> {
        on_thread(py, || {
            let usage = self
                .inner
                .view()?
                .resource_budget()
                .usage(tg::Resource::Host)?;
            Ok((usage.reserved_bytes, usage.resident_bytes, usage.peak_bytes))
        })
    }

    /// Allocates the two endpoint rows once, then shares them through DLPack.
    fn edge_index_view(&self, py: Python<'_>) -> PyResult<PyBufferView> {
        on_thread(py, || {
            self.inner
                .as_csr()?
                .edge_index_i64()
                .map(PyBufferView::from_edge_index)
        })
    }

    /// All fields refer to one immutable CSR, including when there are pending updates.
    fn pyg_views(
        &self,
        py: Python<'_>,
    ) -> PyResult<(usize, PyBufferView, PyBufferView, Option<PyBufferView>)> {
        on_thread(py, || {
            let csr = self.inner.shared_csr()?;
            let index = PyBufferView::from_edge_index(csr.edge_index_i64()?);
            let timestamps = PyBufferView::from_csr_timestamps(csr.clone());
            let nodes = csr.num_nodes;
            let (_, _, weights) = PyBufferView::from_csr_triple(csr);
            Ok((nodes, index, weights, timestamps))
        })
    }

    #[getter]
    fn pending_delta_edges(&self) -> usize {
        self.inner.pending_delta_edges()
    }

    #[getter]
    fn has_timestamps(&self) -> bool {
        self.inner.has_timestamps()
    }

    fn add_edges(&mut self, py: Python<'_>, edges: Vec<(u32, u32, f32)>) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.add_edges(&edges))
            .map_err(to_py_err)
    }

    fn add_temporal_edges(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u32, u32, f32, i64)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.add_temporal_edges(&edges))
            .map_err(to_py_err)
    }

    fn remove_edges(&mut self, py: Python<'_>, pairs: Vec<(u32, u32)>) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.remove_edges(&pairs))
            .map_err(to_py_err)
    }

    fn remove_edges_by_id(&mut self, py: Python<'_>, ids: Vec<(u32, u32, i64)>) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(move || {
            graph.apply_edit(tg::GraphEdit::RemoveById(tg::EdgeTargets::tuples(&ids)))
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature=(ipc_path, *, cancellation=None))]
    fn compact_disk(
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

    fn compact(&mut self, py: Python<'_>) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.compact()).map_err(to_py_err)
    }

    fn add_typed_edges(
        &mut self,
        py: Python<'_>,
        edges: Vec<(u32, u32, f32, u16, i64)>,
    ) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.add_typed_edges(&edges))
            .map_err(to_py_err)
    }

    fn set_node_types(&mut self, py: Python<'_>, updates: Vec<(u32, u16)>) -> PyResult<()> {
        let graph = &mut self.inner;
        py.allow_threads(|| graph.set_node_types(&updates))
            .map_err(to_py_err)
    }

    fn node_type(&self, node_id: usize) -> PyResult<u16> {
        self.inner.node_type(node_id).map_err(to_py_err)
    }

    fn compact_to_ipc(&self, py: Python<'_>, ipc_path: &str) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.compact_to_ipc(&PathBuf::from(ipc_path)))
    }

    fn set_auto_compact_threshold(&mut self, threshold_edges: usize) {
        self.inner.set_auto_compact_threshold(threshold_edges);
    }

    fn filter_nodes_roaring(&self, py: Python<'_>, roaring_bytes: &[u8]) -> PyResult<Self> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            let sub = inner.filter_nodes_roaring(&mask)?;
            Ok(Self { inner: sub })
        })
    }

    #[pyo3(signature = (seeds, roaring_bytes, hops=1))]
    fn subgraph_roaring(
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

    fn bfs_roaring(&self, py: Python<'_>, source: u32, roaring_bytes: &[u8]) -> PyResult<Vec<u32>> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || inner.bfs_roaring(source, &mask))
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
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            Ok(inner
                .pagerank_roaring(alpha, max_iters, tol_l1, &mask)?
                .scores
                .into_vec())
        })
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
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            Ok(inner
                .ppr_roaring(&seeds, alpha, max_iters, tol_l1, &mask)?
                .scores
                .into_vec())
        })
    }

    #[pyo3(signature = (roaring_bytes, resolution=1.0))]
    fn leiden_roaring(
        &self,
        py: Python<'_>,
        roaring_bytes: &[u8],
        resolution: f32,
    ) -> PyResult<(Vec<u32>, f64)> {
        let inner = self.inner.clone();
        let mask = roaring_bytes.to_vec();
        on_thread(py, move || {
            let res = inner.leiden_roaring(resolution, &mask)?;
            Ok((res.labels, res.modularity))
        })
    }

    fn edge_timestamp_ms(&self, py: Python<'_>, src: usize, dst: usize) -> PyResult<Option<i64>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.edge_timestamp_ms(src, dst))
    }

    fn filter_time_window(&self, py: Python<'_>, min_ts_ms: i64, max_ts_ms: i64) -> PyResult<Self> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let sub = inner.filter_time_window(min_ts_ms, max_ts_ms)?;
            Ok(Self { inner: sub })
        })
    }

    #[pyo3(signature = (data=None))]
    fn set_node_properties(
        &mut self,
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let merged = match data {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                let batches = extract_arrow_batches(py, obj)?;
                tg::concat_record_batches(batches.as_slice()).map_err(to_py_err)?
            }
        };
        let graph = &mut self.inner;
        py.allow_threads(|| graph.set_node_properties(merged))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (data=None))]
    fn set_edge_properties(
        &mut self,
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let merged = match data {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                let batches = extract_arrow_batches(py, obj)?;
                tg::concat_record_batches(batches.as_slice()).map_err(to_py_err)?
            }
        };
        let graph = &mut self.inner;
        py.allow_threads(|| graph.set_edge_properties(merged))
            .map_err(to_py_err)
    }

    fn node_properties(&self, py: Python<'_>) -> PyResult<Option<PyArrowRecordBatchView>> {
        let inner = self.inner.clone();
        let opt = on_thread(py, move || Ok(inner.node_properties()?.cloned()))?;
        Ok(opt.map(PyArrowRecordBatchView::new))
    }

    fn edge_properties(&self, py: Python<'_>) -> PyResult<Option<PyArrowRecordBatchView>> {
        let inner = self.inner.clone();
        let opt = on_thread(py, move || Ok(inner.edge_properties()?.cloned()))?;
        Ok(opt.map(PyArrowRecordBatchView::new))
    }

    #[pyo3(signature = (root_dir, chunk_nodes=250_000))]
    fn export_graphar(&self, py: Python<'_>, root_dir: &str, chunk_nodes: usize) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.export_graphar(&PathBuf::from(root_dir), chunk_nodes)
        })
    }

    fn export_ipc(&self, py: Python<'_>, ipc_path: &str) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.export_ipc(&PathBuf::from(ipc_path)))
    }

    #[pyo3(signature = (csv_path, max_edges=1_000))]
    fn export_csv(&self, py: Python<'_>, csv_path: &str, max_edges: usize) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.export_csv(&PathBuf::from(csv_path), max_edges)
        })
    }

    fn export_pg(&self, py: Python<'_>, dsn: &str, table: &str) -> PyResult<usize> {
        let inner = self.inner.clone();
        let dsn_s = dsn.to_string();
        let table_s = table.to_string();
        on_thread(py, move || inner.export_pg(&dsn_s, &table_s))
    }

    fn export_node_scores_pg(
        &self,
        py: Python<'_>,
        dsn: &str,
        table: &str,
        scores: Vec<f32>,
    ) -> PyResult<usize> {
        let inner = self.inner.clone();
        let dsn_s = dsn.to_string();
        let table_s = table.to_string();
        on_thread(py, move || {
            inner.export_node_scores_pg(&dsn_s, &table_s, &scores)
        })
    }

    fn export_node_labels_pg(
        &self,
        py: Python<'_>,
        dsn: &str,
        table: &str,
        labels: Vec<u32>,
    ) -> PyResult<usize> {
        let inner = self.inner.clone();
        let dsn_s = dsn.to_string();
        let table_s = table.to_string();
        on_thread(py, move || {
            inner.export_node_labels_pg(&dsn_s, &table_s, &labels)
        })
    }

    #[pyo3(signature = (iterations=120, communities=None))]
    fn layout_forceatlas2(
        &self,
        py: Python<'_>,
        iterations: u32,
        communities: Option<Vec<u32>>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let layout = inner.layout_forceatlas2_with(iterations, communities.as_deref())?;
            Ok((layout.x, layout.y))
        })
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
        let mut opts = VizOpts::new()
            .with_title(title)
            .with_max_nodes(max_nodes)
            .with_max_edges(max_edges)
            .with_dark_mode(dark_mode);
        if let Some((xs, ys)) = coords {
            opts = opts.with_coords(xs, ys);
        }
        if let Some(c) = communities {
            opts = opts.with_communities(c);
        }
        if let Some(s) = node_scores {
            opts = opts.with_node_scores(s);
        }
        let inner = self.inner.clone();
        on_thread(py, move || inner.to_html_with(&opts))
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
        let mut opts = VizOpts::new()
            .with_title(title)
            .with_max_nodes(max_nodes)
            .with_max_edges(max_edges)
            .with_dark_mode(dark_mode);
        if let Some((xs, ys)) = coords {
            opts = opts.with_coords(xs, ys);
        }
        if let Some(c) = communities {
            opts = opts.with_communities(c);
        }
        if let Some(s) = node_scores {
            opts = opts.with_node_scores(s);
        }
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.export_html_with(&PathBuf::from(html_path), &opts)
        })
    }

    // Centrality Suite
    #[pyo3(signature = (weighted=false, engine=None))]
    fn degree_centrality(
        &self,
        py: Python<'_>,
        weighted: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.degree_centrality_on(weighted, eng))
    }

    #[pyo3(signature = (max_iters=100, tol=1e-6, engine=None))]
    fn eigenvector_centrality(
        &self,
        py: Python<'_>,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .eigenvector_centrality_on(max_iters, tol, eng)
                .map(|r| r.scores.into_vec())
        })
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
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .katz_centrality_on(alpha, beta, max_iters, tol, eng)
                .map(|r| r.scores.into_vec())
        })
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
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .pagerank_on(alpha, max_iters, tol_l1, eng)
                .map(|r| r.scores.into_vec())
        })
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
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .pagerank_on(alpha, max_iters, tol_l1, eng)
                .map(|r| PyBufferView::from_scores(r.scores))
        })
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
        let opts = batches::options(
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
            None,
        )?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .explain_pagerank_batches(
                    tg::PageRankParams {
                        alpha,
                        max_iters,
                        tol_l1,
                    },
                    opts,
                )?
                .to_json()
        })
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
        let opts = batches::options(
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
            cancellation,
        )?;
        let inner = self.inner.clone();
        batches::deliver(py, visit, move |emit| {
            inner
                .pagerank_batches(
                    tg::PageRankParams {
                        alpha,
                        max_iters,
                        tol_l1,
                    },
                    opts,
                    emit,
                )?
                .to_json()
        })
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
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .ppr_on(&seeds, alpha, max_iters, tol_l1, eng)
                .map(|r| r.scores.into_vec())
        })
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
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .ppr_on(&seeds, alpha, max_iters, tol_l1, eng)
                .map(|r| PyBufferView::from_scores(r.scores))
        })
    }

    #[pyo3(signature = (max_iters=100, tol=1e-6, engine=None))]
    fn hits(
        &self,
        py: Python<'_>,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.hits_on(max_iters, tol, eng)?;
            Ok((res.hubs.into_vec(), res.authorities.into_vec()))
        })
    }

    #[pyo3(signature = (k_samples=None, normalized=true, engine=None))]
    fn betweenness_centrality(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        normalized: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.betweenness_centrality_on(k_samples, normalized, eng)
        })
    }

    #[pyo3(signature = (k_samples=None, engine=None))]
    fn closeness_centrality(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.closeness_centrality_on(k_samples, eng))
    }

    #[pyo3(signature = (k_samples=None, engine=None))]
    fn harmonic_centrality(
        &self,
        py: Python<'_>,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.harmonic_centrality_on(k_samples, eng))
    }

    // Traversal, Connectivity, Trees & Community
    #[pyo3(signature = (source, engine=None))]
    fn bfs(&self, py: Python<'_>, source: u32, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.bfs_on(source, eng).map(|hops| hops.into_vec())
        })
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
        let opts = batches::options(
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
            None,
        )?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.explain_bfs_batches(source, opts)?.to_json()
        })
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
        let opts = batches::options(
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            chunk_cache_limit_bytes,
            cancellation,
        )?;
        let inner = self.inner.clone();
        batches::deliver(py, visit, move |emit| {
            inner.bfs_batches(source, opts, emit)?.to_json()
        })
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
        let opts = batches::options(
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            None,
            None,
        )?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.explain_wcc_batches(opts)?.to_json())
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
        let opts = batches::options(
            engine,
            host_limit_bytes,
            scratch_limit_bytes,
            scratch_dir,
            None,
            cancellation,
        )?;
        let inner = self.inner.clone();
        batches::deliver(py, visit, move |emit| {
            inner.wcc_batches(opts, emit)?.to_json()
        })
    }

    #[pyo3(signature = (source, delta=0.5, engine=None))]
    fn sssp(
        &self,
        py: Python<'_>,
        source: u32,
        delta: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.sssp_on(source, delta, eng).map(tg::ResultBuffer::into_vec))
    }

    #[pyo3(signature = (source, target, engine=None))]
    fn astar(
        &self,
        py: Python<'_>,
        source: u32,
        target: u32,
        engine: Option<&str>,
    ) -> PyResult<Option<(f32, Vec<u32>)>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.astar_with_heuristic_on(source, target, |_| 0.0, eng)
        })
    }

    #[pyo3(signature = (engine=None))]
    fn wcc(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.wcc_on(eng).map(tg::ResultBuffer::into_vec)
        })
    }

    #[pyo3(signature = (engine=None))]
    fn scc(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.scc_on(eng).map(tg::ResultBuffer::into_vec))
    }

    #[pyo3(signature = (engine=None))]
    fn toposort(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.toposort_on(eng).map(tg::ResultBuffer::into_vec))
    }

    #[pyo3(signature = (*, algorithm=None, engine=None, report=false))]
    fn mst_run(
        &self,
        py: Python<'_>,
        algorithm: Option<&str>,
        engine: Option<&str>,
        report: bool,
    ) -> PyResult<MstOutput> {
        let opts = mst_options(algorithm, engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let forest = inner.mst_with(opts)?;
            let execution = report.then(|| forest.execution.to_json()).transpose()?;
            Ok((forest.into_edges(), execution))
        })
    }

    #[pyo3(signature = (*, algorithm=None, engine=None))]
    fn explain_mst_json(
        &self,
        py: Python<'_>,
        algorithm: Option<&str>,
        engine: Option<&str>,
    ) -> PyResult<String> {
        let opts = mst_options(algorithm, engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.explain_mst(opts)?.to_json())
    }

    #[pyo3(signature = (engine=None))]
    fn articulation_points(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.articulation_points_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    fn bridges(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<(u32, u32)>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.bridges_on(eng))
    }

    #[pyo3(signature = (resolution=1.0, objective="modularity", engine=None))]
    fn leiden(
        &self,
        py: Python<'_>,
        resolution: f32,
        objective: &str,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, f64)> {
        let obj = match objective.to_ascii_lowercase().as_str() {
            "modularity" => QualityObjective::Modularity,
            "cpm" => QualityObjective::Cpm,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown Leiden objective '{}'; expected 'modularity' or 'cpm'",
                    other
                )));
            }
        };
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.leiden_on(resolution, obj, eng)?;
            Ok((res.labels, res.modularity))
        })
    }

    #[pyo3(signature = (resolution=1.0, engine=None))]
    fn louvain(
        &self,
        py: Python<'_>,
        resolution: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, f64)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.louvain_on(resolution, eng)?;
            Ok((res.labels, res.modularity))
        })
    }

    #[pyo3(signature = (max_iters=30, engine=None))]
    fn lpa(
        &self,
        py: Python<'_>,
        max_iters: u32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<u32>, usize)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.lpa_on(max_iters, eng)?;
            Ok((res.labels, res.num_communities))
        })
    }

    #[pyo3(signature = (engine=None))]
    fn k_core(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.k_core_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    #[allow(clippy::type_complexity)]
    fn triangles(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<(u64, Vec<u64>, Vec<f32>, f64, f64)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.triangles_on(eng)?;
            Ok((
                res.total_triangles,
                res.per_node_triangles.into_vec(),
                res.local_clustering.into_vec(),
                res.average_clustering,
                res.transitivity,
            ))
        })
    }

    #[pyo3(signature = (engine=None))]
    fn clustering_coefficient(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            Ok(inner.clustering_coefficient_on(eng)?.into_vec())
        })
    }

    #[pyo3(signature = (source, engine=None))]
    fn bellman_ford(
        &self,
        py: Python<'_>,
        source: u32,
        engine: Option<&str>,
    ) -> PyResult<(bool, Vec<f32>, Vec<u32>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.bellman_ford_on(source, eng)?;
            Ok((res.has_negative_cycle, res.distances, res.predecessors))
        })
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
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let paths = inner.k_shortest_paths_on(source, target, k, eng)?;
            Ok(paths.into_iter().map(|p| (p.distance, p.nodes)).collect())
        })
    }

    #[pyo3(signature = (source=None, engine=None))]
    fn find_cycle(
        &self,
        py: Python<'_>,
        source: Option<u32>,
        engine: Option<&str>,
    ) -> PyResult<Option<Vec<u32>>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.find_cycle_on(source, eng))
    }

    #[pyo3(signature = (source, sink, engine=None))]
    fn max_flow(
        &self,
        py: Python<'_>,
        source: u32,
        sink: u32,
        engine: Option<&str>,
    ) -> PyResult<(f64, Vec<bool>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.max_flow_on(source, sink, eng)?;
            Ok((res.max_flow, res.source_partition))
        })
    }

    #[pyo3(signature = (engine=None))]
    fn k_truss(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<TrussResult> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.k_truss_on(eng)?;
            let edges = res
                .edges
                .into_iter()
                .map(|e| (e.src, e.dst, e.trussness))
                .collect();
            Ok((res.max_truss, edges))
        })
    }

    #[pyo3(signature = (engine=None))]
    fn greedy_coloring(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<(u32, Vec<u32>)> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.greedy_coloring_on(eng)?;
            Ok((res.num_colors, res.colors))
        })
    }

    #[pyo3(signature = (pairs, metric="adamic_adar", engine=None))]
    fn link_prediction(
        &self,
        py: Python<'_>,
        pairs: Vec<(u32, u32)>,
        metric: &str,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine)?;
        let m = tidegraph::LinkPredictionMetric::parse_str(metric).map_err(to_py_err)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.link_prediction_on(&pairs, m, eng))
    }

    #[pyo3(signature = (max_cardinality=false, engine=None))]
    fn max_weight_matching(
        &self,
        py: Python<'_>,
        max_cardinality: bool,
        engine: Option<&str>,
    ) -> PyResult<MatchingResult> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.max_weight_matching_on(max_cardinality, eng)?;
            Ok((res.total_weight, res.pairs))
        })
    }

    #[pyo3(signature = (terminals, engine=None))]
    fn steiner_tree(
        &self,
        py: Python<'_>,
        terminals: Vec<u32>,
        engine: Option<&str>,
    ) -> PyResult<Vec<(u32, u32, f32)>> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.steiner_tree_on(&terminals, eng))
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
        let spec = EdgeKernelSpec::from_json(spec_json).map_err(to_py_err)?;
        let eng = parse_py_engine(engine)?;
        let nt_opt = extract_node_feature_table(
            py,
            nodes,
            node_name_col,
            vectors,
            vector_dim,
            sparse_features,
            None,
        )?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let mapped = inner.map_edges_kernel_on(nt_opt.as_ref(), &spec, eng)?;
            Ok(PyGraph { inner: mapped })
        })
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
        let mut spec = PropagateSpec::from_json(spec_json).map_err(to_py_err)?;
        spec.init_state = f32_payload(init_state, "init_state")?;
        spec.channels = channels.max(1);
        spec.node_features = extract_node_feature_table(
            py,
            nodes,
            node_name_col,
            vectors,
            vector_dim,
            sparse_features,
            None,
        )?;
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.propagate_on(&spec, eng)?;
            Ok((res.states, res.channels, res.iterations, res.residual_l1))
        })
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
        let co = match causal_order.trim().to_ascii_lowercase().as_str() {
            "" | "none" => tg::CausalTimeOrder::None,
            "non_decreasing" | "nondecreasing" | "gte" | ">=" => tg::CausalTimeOrder::NonDecreasing,
            "strictly_increasing" | "strictlyincreasing" | "gt" | ">" => {
                tg::CausalTimeOrder::StrictlyIncreasing
            }
            other => {
                return Err(to_py_err(tg::Error::InvalidArgument(format!(
                    "unknown causal_order '{}'",
                    other
                ))));
            }
        };
        let opts = tg::ContextSubgraphOpts {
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
            causal_order: co,
            max_hop_lag_ms,
        };
        let engine = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.context_subgraph_on(&opts, engine)?;
            let nodes = res
                .nodes
                .into_iter()
                .map(|n| {
                    (
                        n.node_id,
                        n.external_id,
                        n.node_type,
                        n.anchor_score,
                        n.ppr_score,
                        n.fused_score,
                        n.hop,
                        n.is_anchor,
                        n.is_bridge,
                    )
                })
                .collect();
            let edges = res
                .edges
                .into_iter()
                .map(|e| {
                    (
                        e.src,
                        e.dst,
                        e.weight,
                        e.edge_type,
                        e.edge_seq_id,
                        e.timestamp_ms,
                        e.is_bridge,
                    )
                })
                .collect();
            Ok((
                nodes,
                edges,
                PyGraph {
                    inner: res.subgraph,
                },
            ))
        })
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
        let co = match order.trim().to_ascii_lowercase().as_str() {
            "" | "non_decreasing" | "nondecreasing" | "gte" | ">=" => {
                tg::CausalTimeOrder::NonDecreasing
            }
            "strictly_increasing" | "strictlyincreasing" | "gt" | ">" => {
                tg::CausalTimeOrder::StrictlyIncreasing
            }
            other => {
                return Err(to_py_err(tg::Error::InvalidArgument(format!(
                    "unknown causal order '{}'",
                    other
                ))));
            }
        };
        let opts = tg::CausalSubgraphOpts {
            seeds,
            max_hops,
            max_nodes,
            max_edges,
            order: co,
            time_window_ms,
            max_hop_lag_ms,
            node_type_mask,
            edge_type_mask,
            roaring_mask,
        };
        let engine = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.causal_subgraph_on(&opts, engine)?;
            let nodes = res
                .nodes
                .into_iter()
                .map(|n| {
                    (
                        n.node_id,
                        n.external_id,
                        n.node_type,
                        n.earliest_arrival_ts_ms,
                        n.hop,
                    )
                })
                .collect();
            let edges = res
                .edges
                .into_iter()
                .map(|e| {
                    (
                        e.src,
                        e.dst,
                        e.weight,
                        e.edge_type,
                        e.edge_seq_id,
                        e.timestamp_ms,
                        e.is_bridge,
                    )
                })
                .collect();
            Ok((
                nodes,
                edges,
                PyGraph {
                    inner: res.subgraph,
                },
            ))
        })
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
        let mut opts = tg::SbmFitOptions::new(method.parse().map_err(to_py_err)?);
        opts.engine = engine
            .map(Engine::parse_str)
            .transpose()
            .map_err(to_py_err)?;
        opts.cancellation = batches::token(cancellation);
        opts.cancellation.check().map_err(to_py_err)?;
        let labels = u32_payload(labels, "labels")?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let groups = inner.sbm_groups(&labels, group_count)?;
            inner.sbm_fit(&groups, opts)?.to_json()
        })
    }

    #[pyo3(signature = (opts_json, engine=None))]
    fn ergm_fit_json(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<String> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.ergm_fit_json(&opts_json, eng))
    }

    #[pyo3(signature = (opts_json, engine=None))]
    fn ergm_simulate_json(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<PyGraph> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.ergm_simulate_json(&opts_json, eng)?;
            Ok(PyGraph { inner: g })
        })
    }

    #[pyo3(signature = (opts_json, engine=None))]
    fn ergm_gof_json(
        &self,
        py: Python<'_>,
        opts_json: String,
        engine: Option<&str>,
    ) -> PyResult<String> {
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.ergm_gof_json(&opts_json, eng))
    }
}

#[pyfunction]
fn py_set_engine(engine: &str) -> PyResult<()> {
    tg::ensure_builtin_backends().map_err(to_py_err)?;
    let eng = Engine::parse_str(engine).map_err(to_py_err)?;
    tg::set_engine(eng);
    Ok(())
}

#[pyfunction]
fn py_reset_engine() {
    tg::reset_engine();
}

#[pyfunction]
fn py_push_scoped_engine(engine: &str) -> PyResult<()> {
    tg::ensure_builtin_backends().map_err(to_py_err)?;
    let eng = Engine::parse_str(engine).map_err(to_py_err)?;
    tg::push_scoped_engine(eng);
    Ok(())
}

#[pyfunction]
fn py_pop_scoped_engine() {
    tg::pop_scoped_engine();
}

mod import_source;

#[pyfunction]
#[pyo3(signature = (edges, directed=false, num_nodes=None))]
fn py_import_edges(
    py: Python<'_>,
    edges: Vec<(u32, u32, f32)>,
    directed: bool,
    num_nodes: Option<usize>,
) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::import_edges(num_nodes, &edges, directed)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
#[pyo3(signature = (edges, directed=false, num_nodes=None))]
fn py_import_temporal_edges(
    py: Python<'_>,
    edges: Vec<(u32, u32, f32, i64)>,
    directed: bool,
    num_nodes: Option<usize>,
) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::import_temporal_edges(num_nodes, &edges, directed)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
fn py_import_csr(
    py: Python<'_>,
    num_nodes: usize,
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::import_csr(num_nodes, indptr, indices, weights)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
#[pyo3(signature=(csv_path,has_header=true,delimiter=",",item_sep="|",weighted_idf=true,node_col=None,features_col=None,mode="auto",tile_nodes=250_000,cache_dir=None,host_limit_bytes=None))]
#[allow(clippy::too_many_arguments)]
fn py_load_features_csv(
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
fn py_load_features_parquet(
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
fn py_encode_features_slice(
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
fn py_load_vectors(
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

/// Build a graph from raw little-endian `u32`/`f32` payloads instead of a Python tuple list.
#[pyfunction]
#[pyo3(signature = (src, dst, weights=None, directed=false, num_nodes=None))]
fn py_import_edges_bytes(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    directed: bool,
    num_nodes: Option<usize>,
) -> PyResult<PyGraph> {
    let sources = u32_payload(src, "src")?;
    let destinations = u32_payload(dst, "dst")?;
    if sources.len() != destinations.len() {
        return Err(InvalidArgumentError::new_err(
            "src and dst must hold the same number of node ids",
        ));
    }
    let weight_values = match weights {
        Some(payload) => {
            let parsed = f32_payload(payload, "weights")?;
            if parsed.len() != sources.len() {
                return Err(InvalidArgumentError::new_err(
                    "weights must hold one value per edge",
                ));
            }
            Some(parsed)
        }
        None => None,
    };
    on_thread(py, move || {
        let mut edges = Vec::with_capacity(sources.len());
        for index in 0..sources.len() {
            let weight = weight_values
                .as_ref()
                .map_or(1.0f32, |values| values[index]);
            edges.push((sources[index], destinations[index], weight));
        }
        let g = tg::import_edges(num_nodes, &edges, directed)?;
        Ok(PyGraph { inner: g })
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
#[pyo3(signature = (spec_json, nodes=None, node_name_col=None, vectors=None, vector_dim=None, sparse_features=None, num_nodes=None, engine=None, out_dir=None, work_dir=None))]
fn py_build_from_kernel(
    py: Python<'_>,
    spec_json: &str,
    nodes: Option<&Bound<'_, PyAny>>,
    node_name_col: Option<&str>,
    vectors: Option<&Bound<'_, PyAny>>,
    vector_dim: Option<usize>,
    sparse_features: Option<&PyFeatureSet>,
    num_nodes: Option<usize>,
    engine: Option<&str>,
    out_dir: Option<PathBuf>,
    work_dir: Option<PathBuf>,
) -> PyResult<PyGraph> {
    let spec = EdgeKernelSpec::from_json(spec_json).map_err(to_py_err)?;
    let table = extract_node_feature_table(
        py,
        nodes,
        node_name_col,
        vectors,
        vector_dim,
        sparse_features,
        num_nodes,
    )?
    .ok_or_else(|| {
        InvalidArgumentError::new_err(
            "build_edges requires at least one of nodes, vectors, sparse_features, or num_nodes",
        )
    })?;
    let eng = parse_py_engine(engine)?;
    on_thread(py, move || {
        let g =
            tg::ExecutionPlanner::default().build_edges(&table, &spec, eng, out_dir, work_dir)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
fn py_load_vectors_pg(py: Python<'_>, dsn: &str, query: &str) -> PyResult<PyVectorSet> {
    let dsn_s = dsn.to_string();
    let query_s = query.to_string();
    on_thread(py, move || {
        let vs = tg::load_vectors_pg(&dsn_s, &query_s)?;
        Ok(PyVectorSet { inner: vs })
    })
}

#[pyfunction]
fn py_has_postgres_backend() -> bool {
    tg::has_postgres_backend()
}

#[pyfunction]
fn py_has_redb_backend() -> bool {
    tg::has_redb_backend()
}

#[pyfunction]
fn py_has_object_store_backend() -> bool {
    tg::has_object_store_backend()
}

#[pyfunction]
fn py_import_graphar_uri(py: Python<'_>, uri: &str) -> PyResult<PyGraph> {
    let uri_s = uri.to_string();
    on_thread(py, move || {
        let g = tg::import_graphar_uri(&uri_s)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
#[pyo3(signature = (edges, directed=false, num_nodes=None, node_types=None))]
fn py_import_typed_edges(
    py: Python<'_>,
    edges: Vec<(u32, u32, f32, u16, i64)>,
    directed: bool,
    num_nodes: Option<usize>,
    node_types: Option<Vec<u16>>,
) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::import_typed_edges(num_nodes, &edges, node_types, directed)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
fn py_encode_roaring<'py>(py: Python<'py>, nodes: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
    let encoded = tg::encode_roaring(&nodes).map_err(to_py_err)?;
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
fn py_decode_roaring(py: Python<'_>, roaring_bytes: &[u8]) -> PyResult<Vec<u32>> {
    let raw = roaring_bytes.to_vec();
    on_thread(py, move || tg::decode_roaring(&raw))
}

#[pyclass(name = "NativeMetaStore")]
#[derive(Clone)]
pub struct PyMetaStore {
    inner: LocalMetaStore,
}

#[pymethods]
impl PyMetaStore {
    #[new]
    fn new(py: Python<'_>, db_path: &str) -> PyResult<Self> {
        let p = PathBuf::from(db_path);
        on_thread(py, move || {
            let store = LocalMetaStore::open(&p)?;
            Ok(Self { inner: store })
        })
    }

    fn intern_nodes(&self, py: Python<'_>, keys: Vec<String>) -> PyResult<Vec<u32>> {
        let store = self.inner.clone();
        on_thread(py, move || {
            let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            store.intern_nodes(&refs)
        })
    }

    fn lookup_id(&self, py: Python<'_>, key: &str) -> PyResult<Option<u32>> {
        let store = self.inner.clone();
        let k = key.to_string();
        on_thread(py, move || store.lookup_id(&k))
    }

    fn lookup_key(&self, py: Python<'_>, node_id: u32) -> PyResult<Option<String>> {
        let store = self.inner.clone();
        on_thread(py, move || store.lookup_key(node_id))
    }

    #[getter]
    fn num_nodes(&self, py: Python<'_>) -> PyResult<u32> {
        let store = self.inner.clone();
        on_thread(py, move || store.num_interned_nodes())
    }

    #[pyo3(signature = (graph_name, last_seq_id, snapshot_path=None))]
    fn set_watermark(
        &self,
        py: Python<'_>,
        graph_name: &str,
        last_seq_id: i64,
        snapshot_path: Option<String>,
    ) -> PyResult<()> {
        let store = self.inner.clone();
        let gname = graph_name.to_string();
        on_thread(py, move || {
            store.set_watermark(&gname, last_seq_id, snapshot_path.as_deref())
        })
    }

    #[allow(clippy::type_complexity)]
    fn get_watermark(
        &self,
        py: Python<'_>,
        graph_name: &str,
    ) -> PyResult<Option<(String, i64, Option<String>, i64)>> {
        let store = self.inner.clone();
        let gname = graph_name.to_string();
        on_thread(py, move || {
            Ok(store.get_watermark(&gname)?.map(|w| {
                (
                    w.graph_name,
                    w.last_seq_id,
                    w.snapshot_path,
                    w.updated_at_ms,
                )
            }))
        })
    }

    fn intern_space_nodes(
        &self,
        py: Python<'_>,
        space_id: &str,
        keys: Vec<String>,
    ) -> PyResult<Vec<u32>> {
        let store = self.inner.clone();
        let sid = space_id.to_string();
        on_thread(py, move || {
            let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            store.intern_space_nodes(&sid, &refs)
        })
    }

    fn resolve_space_nodes(
        &self,
        py: Python<'_>,
        space_id: &str,
        ids: Vec<u32>,
    ) -> PyResult<Vec<String>> {
        let store = self.inner.clone();
        let sid = space_id.to_string();
        on_thread(py, move || store.resolve_space_nodes(&sid, &ids))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    let py = m.py();
    m.add("TideGraphError", py.get_type::<TideGraphError>())?;
    m.add(
        "InvalidArgumentError",
        py.get_type::<InvalidArgumentError>(),
    )?;
    m.add("IoError", py.get_type::<IoError>())?;
    m.add(
        "BackendUnavailableError",
        py.get_type::<BackendUnavailableError>(),
    )?;
    m.add(
        "BackendUnsupportedError",
        py.get_type::<BackendUnsupportedError>(),
    )?;
    m.add(
        "TideGraphRuntimeError",
        py.get_type::<TideGraphRuntimeError>(),
    )?;
    m.add("BudgetExceededError", py.get_type::<BudgetExceededError>())?;
    m.add_class::<PyCancellationToken>()?;
    m.add_class::<PyGraph>()?;
    m.add_class::<learning::PyNeighborSampler>()?;
    m.add_class::<training::PyTrainingSnapshot>()?;
    m.add_class::<training::PyTrainingWriter>()?;
    m.add_class::<learning::PyNeighborBatch>()?;
    m.add_class::<learning::PyNeighborBatches>()?;
    m.add_class::<PyImplicitGraph>()?;
    m.add_class::<PyFeatureSet>()?;
    m.add_class::<PyVectorSet>()?;
    m.add_class::<PyMetaStore>()?;
    m.add_class::<PyBufferView>()?;
    m.add_class::<PyArrowRecordBatchView>()?;
    m.add_class::<plugin_bridge::PyBackendRegistration>()?;
    m.add_class::<PyClusterHandle>()?;
    m.add_class::<PyWorkerServer>()?;
    m.add_function(wrap_pyfunction!(py_set_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_current_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_reset_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_push_scoped_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_pop_scoped_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_register_backend, m)?)?;
    m.add_function(wrap_pyfunction!(py_unregister_backend, m)?)?;
    m.add_function(wrap_pyfunction!(py_list_backends_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_connect_cluster, m)?)?;
    m.add_function(wrap_pyfunction!(py_register_inproc_cluster, m)?)?;
    m.add_function(wrap_pyfunction!(py_start_worker, m)?)?;
    m.add_function(wrap_pyfunction!(py_serve_worker_blocking, m)?)?;
    m.add_class::<import_source::PyImportSource>()?;
    m.add_function(wrap_pyfunction!(py_import_edges, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_temporal_edges, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_edges_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_csr, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_features_csv, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_features_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_features_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_vectors_pg, m)?)?;
    m.add_function(wrap_pyfunction!(py_has_postgres_backend, m)?)?;
    m.add_function(wrap_pyfunction!(py_has_redb_backend, m)?)?;
    m.add_function(wrap_pyfunction!(py_has_object_store_backend, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_graphar_uri, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_typed_edges, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_roaring, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_roaring, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_from_kernel, m)?)?;
    Ok(())
}
