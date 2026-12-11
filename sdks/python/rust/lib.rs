//! Thin PyO3 native extension binding the `tidegraph` facade to Python (`import tidegraph as tg`).
//! Zero compute or scheduling logic is duplicated here.

use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tidegraph::{
    self as tg, BuildOpts, CsvEdgeOpts, CsvFeatureOpts, Engine, Error, FeatureSet, Graph,
    QualityObjective, RingCluster, VectorSet,
};

create_exception!(_native, TideGraphError, PyException);
create_exception!(_native, InvalidArgumentError, TideGraphError);
create_exception!(_native, IoError, TideGraphError);
create_exception!(_native, BackendUnavailableError, TideGraphError);
create_exception!(_native, BackendUnsupportedError, TideGraphError);
create_exception!(_native, TideGraphRuntimeError, TideGraphError);

fn to_py_err(err: Error) -> PyErr {
    let message = err.to_string();
    match err {
        Error::InvalidArgument(_) => InvalidArgumentError::new_err(message),
        Error::Io(_) | Error::Csv(_) | Error::Arrow(_) | Error::Parquet(_) => {
            IoError::new_err(message)
        }
        Error::BackendNotAvailable { .. } => BackendUnavailableError::new_err(message),
        Error::BackendUnsupported { .. } => BackendUnsupportedError::new_err(message),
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
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect());
    }
    value.extract::<Vec<f32>>()
}

/// Decode a little-endian `bytes`/`bytearray` payload into `u32` values.
fn u32_payload(value: &Bound<'_, PyAny>, argument: &str) -> PyResult<Vec<u32>> {
    if let Ok(bytes) = value.downcast::<PyBytes>() {
        let raw = bytes.as_bytes();
        if raw.len() % 4 != 0 {
            return Err(InvalidArgumentError::new_err(format!(
                "{argument} must contain a whole number of u32 values"
            )));
        }
        return Ok(raw
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect());
    }
    value.extract::<Vec<u32>>()
}

fn parse_py_engine(engine: Option<&str>, ring: Option<&PyRingCluster>) -> PyResult<Engine> {
    if let Some(r) = ring {
        return Ok(Engine::Ring(r.inner.clone()));
    }
    match engine {
        None => tg::resolve_engine(None).map_err(to_py_err),
        Some(name) => Engine::parse_str(name).map_err(to_py_err),
    }
}

#[pyclass(name = "NativeRingCluster")]
#[derive(Clone)]
pub struct PyRingCluster {
    inner: RingCluster,
}

#[pymethods]
impl PyRingCluster {
    #[getter]
    fn local_rank(&self) -> usize {
        self.inner.local_rank
    }

    #[getter]
    fn max_net_bw_bps(&self) -> u64 {
        self.inner.max_net_bw_bps
    }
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
    fn max_degree(&self) -> u32 {
        self.inner.max_degree()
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

    // Centrality Suite
    #[pyo3(signature = (weighted=false, engine=None))]
    fn degree_centrality(
        &self,
        py: Python<'_>,
        weighted: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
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
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .eigenvector_centrality_on(max_iters, tol, eng)
                .map(|r| r.scores)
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
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .katz_centrality_on(alpha, beta, max_iters, tol, eng)
                .map(|r| r.scores)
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
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .pagerank_on(alpha, max_iters, tol_l1, eng)
                .map(|r| r.scores)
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
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner
                .ppr_on(&seeds, alpha, max_iters, tol_l1, eng)
                .map(|r| r.scores)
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
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.hits_on(max_iters, tol, eng)?;
            Ok((res.hubs, res.authorities))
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
        let eng = parse_py_engine(engine, None)?;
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
        let eng = parse_py_engine(engine, None)?;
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
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.harmonic_centrality_on(k_samples, eng))
    }

    // Traversal, Connectivity, Trees & Community
    #[pyo3(signature = (source, engine=None))]
    fn bfs(&self, py: Python<'_>, source: u32, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.bfs_on(source, eng))
    }

    #[pyo3(signature = (source, delta=0.5, engine=None))]
    fn sssp(
        &self,
        py: Python<'_>,
        source: u32,
        delta: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.sssp_on(source, delta, eng))
    }

    #[pyo3(signature = (source, target, engine=None))]
    fn astar(
        &self,
        py: Python<'_>,
        source: u32,
        target: u32,
        engine: Option<&str>,
    ) -> PyResult<Option<(f32, Vec<u32>)>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.astar_with_heuristic_on(source, target, |_| 0.0, eng)
        })
    }

    #[pyo3(signature = (engine=None))]
    fn wcc(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.wcc_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    fn scc(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.scc_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    fn toposort(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.toposort_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    fn mst(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<(u32, u32, f32)>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.mst_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    fn articulation_points(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.articulation_points_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    fn bridges(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<(u32, u32)>> {
        let eng = parse_py_engine(engine, None)?;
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
        let eng = parse_py_engine(engine, None)?;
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
        let eng = parse_py_engine(engine, None)?;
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
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.lpa_on(max_iters, eng)?;
            Ok((res.labels, res.num_communities))
        })
    }

    #[pyo3(signature = (engine=None))]
    fn k_core(&self, py: Python<'_>, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || inner.k_core_on(eng))
    }

    #[pyo3(signature = (engine=None))]
    fn triangles(
        &self,
        py: Python<'_>,
        engine: Option<&str>,
    ) -> PyResult<(u64, Vec<u64>, Vec<f32>, f64, f64)> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.triangles_on(eng)?;
            Ok((
                res.total_triangles,
                res.per_node_triangles,
                res.local_clustering,
                res.average_clustering,
                res.transitivity,
            ))
        })
    }

    fn clustering_coefficient(&self, py: Python<'_>) -> PyResult<Vec<f32>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.clustering_coefficient())
    }
}

#[pyclass(name = "NativeFeatureSet")]
#[derive(Clone)]
pub struct PyFeatureSet {
    inner: FeatureSet,
}

#[pymethods]
impl PyFeatureSet {
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn num_features(&self) -> usize {
        self.inner.num_features()
    }

    #[getter]
    fn is_disk_scanned(&self) -> bool {
        self.inner.is_disk_scanned()
    }

    fn node_names(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.load_node_names())
    }

    #[pyo3(signature = (seeds, alpha=0.85, max_iters=30, tol_l1=1e-6, engine=None))]
    fn implicit_ppr(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.implicit_ppr_on(&seeds, alpha, max_iters, tol_l1, eng)?;
            Ok((res.node_scores, res.entity_scores))
        })
    }

    #[pyo3(signature = (top_k=32, threshold_tau=0.30, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, engine=None, ring=None))]
    fn build_jaccard(
        &self,
        py: Python<'_>,
        top_k: usize,
        threshold_tau: f32,
        tile_nodes: usize,
        out_dir: Option<String>,
        return_disk_scanned: bool,
        engine: Option<&str>,
        ring: Option<&PyRingCluster>,
    ) -> PyResult<PyGraph> {
        let mut opts = BuildOpts::new(top_k, threshold_tau)
            .with_tile_nodes(tile_nodes)
            .with_disk_scanned_output(return_disk_scanned);
        if let Some(d) = out_dir {
            opts = opts.with_out_dir(d);
        }
        let eng = parse_py_engine(engine, ring)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.build_jaccard_on(&opts, eng)?;
            Ok(PyGraph { inner: g })
        })
    }

    #[pyo3(signature = (top_k=32, threshold_tau=0.30, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, engine=None, ring=None))]
    fn build_minhash(
        &self,
        py: Python<'_>,
        top_k: usize,
        threshold_tau: f32,
        tile_nodes: usize,
        out_dir: Option<String>,
        return_disk_scanned: bool,
        engine: Option<&str>,
        ring: Option<&PyRingCluster>,
    ) -> PyResult<PyGraph> {
        let mut opts = BuildOpts::new(top_k, threshold_tau)
            .with_tile_nodes(tile_nodes)
            .with_disk_scanned_output(return_disk_scanned);
        if let Some(d) = out_dir {
            opts = opts.with_out_dir(d);
        }
        let eng = parse_py_engine(engine, ring)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.build_minhash_on(&opts, eng)?;
            Ok(PyGraph { inner: g })
        })
    }
}

#[pyclass(name = "NativeVectorSet")]
#[derive(Clone)]
pub struct PyVectorSet {
    inner: VectorSet,
}

#[pymethods]
impl PyVectorSet {
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[pyo3(signature = (top_k=32, threshold_tau=0.45, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, engine=None))]
    fn build_cosine_knn(
        &self,
        py: Python<'_>,
        top_k: usize,
        threshold_tau: f32,
        tile_nodes: usize,
        out_dir: Option<String>,
        return_disk_scanned: bool,
        engine: Option<&str>,
    ) -> PyResult<PyGraph> {
        let mut opts = BuildOpts::new(top_k, threshold_tau)
            .with_tile_nodes(tile_nodes)
            .with_disk_scanned_output(return_disk_scanned);
        if let Some(d) = out_dir {
            opts = opts.with_out_dir(d);
        }
        let eng = parse_py_engine(engine, None)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.build_cosine_knn_on(&opts, eng)?;
            Ok(PyGraph { inner: g })
        })
    }
}

#[pyfunction]
fn py_set_engine(engine: &str) -> PyResult<()> {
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
    let eng = Engine::parse_str(engine).map_err(to_py_err)?;
    tg::push_scoped_engine(eng);
    Ok(())
}

#[pyfunction]
fn py_pop_scoped_engine() {
    tg::pop_scoped_engine();
}

#[pyfunction]
#[pyo3(signature = (peers, local_rank, max_net_bw_bps=157_286_400))]
fn py_connect_ring(
    peers: Vec<String>,
    local_rank: usize,
    max_net_bw_bps: u64,
) -> PyResult<PyRingCluster> {
    let inner = tg::connect_ring(peers, local_rank, max_net_bw_bps).map_err(to_py_err)?;
    Ok(PyRingCluster { inner })
}

#[pyfunction]
#[pyo3(signature = (
    csv_path,
    has_header=true,
    delimiter=",",
    directed=false,
    src_col=None,
    dst_col=None,
    weight_col=None,
    nodes_csv=None,
    node_col=None,
    nodes_has_header=true
))]
#[allow(clippy::too_many_arguments)]
fn py_import_csv(
    py: Python<'_>,
    csv_path: &str,
    has_header: bool,
    delimiter: &str,
    directed: bool,
    src_col: Option<String>,
    dst_col: Option<String>,
    weight_col: Option<String>,
    nodes_csv: Option<String>,
    node_col: Option<String>,
    nodes_has_header: bool,
) -> PyResult<PyGraph> {
    let delim = delimiter.as_bytes().first().copied().unwrap_or(b',');
    let opts = CsvEdgeOpts {
        has_header,
        delimiter: delim,
        directed,
        src_col,
        dst_col,
        weight_col,
        nodes_path: nodes_csv.map(PathBuf::from),
        node_col,
        nodes_has_header,
        ..CsvEdgeOpts::default()
    };
    on_thread(py, move || {
        let g = tg::import_csv_with(&PathBuf::from(csv_path), &opts)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
#[pyo3(signature = (
    csv_path,
    has_header=true,
    delimiter=",",
    directed=false,
    src_col=None,
    dst_col=None,
    weight_col=None,
    nodes_csv=None,
    node_col=None,
    nodes_has_header=true,
    chunk_nodes=250_000,
    cache_dir=None
))]
#[allow(clippy::too_many_arguments)]
fn py_scan_csv(
    py: Python<'_>,
    csv_path: &str,
    has_header: bool,
    delimiter: &str,
    directed: bool,
    src_col: Option<String>,
    dst_col: Option<String>,
    weight_col: Option<String>,
    nodes_csv: Option<String>,
    node_col: Option<String>,
    nodes_has_header: bool,
    chunk_nodes: usize,
    cache_dir: Option<String>,
) -> PyResult<PyGraph> {
    let delim = delimiter.as_bytes().first().copied().unwrap_or(b',');
    let opts = CsvEdgeOpts {
        has_header,
        delimiter: delim,
        directed,
        src_col,
        dst_col,
        weight_col,
        nodes_path: nodes_csv.map(PathBuf::from),
        node_col,
        nodes_has_header,
        chunk_nodes: chunk_nodes.max(1),
        cache_dir: cache_dir.map(PathBuf::from),
    };
    on_thread(py, move || {
        let g = tg::scan_csv_with(&PathBuf::from(csv_path), &opts)?;
        Ok(PyGraph { inner: g })
    })
}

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
fn py_import_graphar(py: Python<'_>, root_dir: &str) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::import_graphar(&PathBuf::from(root_dir))?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
fn py_import_ipc_mmap(py: Python<'_>, ipc_path: &str) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::import_ipc_mmap(&PathBuf::from(ipc_path))?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
fn py_scan_graphar(py: Python<'_>, root_dir: &str) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::scan_graphar(&PathBuf::from(root_dir))?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
#[pyo3(signature = (ipc_path, chunk_nodes=250_000))]
fn py_scan_ipc(py: Python<'_>, ipc_path: &str, chunk_nodes: usize) -> PyResult<PyGraph> {
    on_thread(py, move || {
        let g = tg::scan_ipc(&PathBuf::from(ipc_path), chunk_nodes)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
#[pyo3(signature = (
    csv_path,
    has_header=true,
    delimiter=",",
    item_sep="|",
    weighted_idf=true,
    node_col=None,
    features_col=None
))]
fn py_load_features_csv(
    py: Python<'_>,
    csv_path: &str,
    has_header: bool,
    delimiter: &str,
    item_sep: &str,
    weighted_idf: bool,
    node_col: Option<String>,
    features_col: Option<String>,
) -> PyResult<PyFeatureSet> {
    let delim = delimiter.as_bytes().first().copied().unwrap_or(b',');
    let sep = item_sep.chars().next().unwrap_or('|');
    let opts = CsvFeatureOpts {
        has_header,
        delimiter: delim,
        item_sep: sep,
        weighted_idf,
        node_col,
        features_col,
        ..CsvFeatureOpts::default()
    };
    on_thread(py, move || {
        let fs = tg::load_features_csv_with(&PathBuf::from(csv_path), &opts)?;
        Ok(PyFeatureSet { inner: fs })
    })
}

#[pyfunction]
#[pyo3(signature = (
    csv_path,
    has_header=true,
    delimiter=",",
    item_sep="|",
    weighted_idf=true,
    node_col=None,
    features_col=None,
    tile_nodes=250_000,
    cache_dir=None
))]
#[allow(clippy::too_many_arguments)]
fn py_scan_features_csv(
    py: Python<'_>,
    csv_path: &str,
    has_header: bool,
    delimiter: &str,
    item_sep: &str,
    weighted_idf: bool,
    node_col: Option<String>,
    features_col: Option<String>,
    tile_nodes: usize,
    cache_dir: Option<String>,
) -> PyResult<PyFeatureSet> {
    let delim = delimiter.as_bytes().first().copied().unwrap_or(b',');
    let sep = item_sep.chars().next().unwrap_or('|');
    let opts = CsvFeatureOpts {
        has_header,
        delimiter: delim,
        item_sep: sep,
        weighted_idf,
        node_col,
        features_col,
        tile_nodes: tile_nodes.max(1),
        cache_dir: cache_dir.map(PathBuf::from),
    };
    on_thread(py, move || {
        let fs = tg::scan_features_csv_with(&PathBuf::from(csv_path), &opts)?;
        Ok(PyFeatureSet { inner: fs })
    })
}

#[pyfunction]
#[pyo3(signature = (parquet_path, node_col, features_col, weighted_idf=true))]
fn py_load_features_parquet(
    py: Python<'_>,
    parquet_path: &str,
    node_col: &str,
    features_col: &str,
    weighted_idf: bool,
) -> PyResult<PyFeatureSet> {
    on_thread(py, move || {
        let fs = tg::load_features_parquet(
            &PathBuf::from(parquet_path),
            node_col,
            features_col,
            weighted_idf,
        )?;
        Ok(PyFeatureSet { inner: fs })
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
    m.add_class::<PyGraph>()?;
    m.add_class::<PyFeatureSet>()?;
    m.add_class::<PyVectorSet>()?;
    m.add_class::<PyRingCluster>()?;
    m.add_function(wrap_pyfunction!(py_set_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_reset_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_push_scoped_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_pop_scoped_engine, m)?)?;
    m.add_function(wrap_pyfunction!(py_connect_ring, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_csv, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan_csv, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_edges, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_edges_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_csr, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_graphar, m)?)?;
    m.add_function(wrap_pyfunction!(py_import_ipc_mmap, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan_graphar, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_features_csv, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan_features_csv, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_features_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_features_slice, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_vectors, m)?)?;
    Ok(())
}
