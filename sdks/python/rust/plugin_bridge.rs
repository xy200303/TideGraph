//! Host-language Python [`AnalyticsPlugin`] bridge (`PyAnalyticsPluginBridge`) and single-process
//! `tg-distributed` worker/cluster PyO3 wrappers.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, ClusterHandle,
    CommunityResult, Engine, Error, GraphStorageView, GraphView, HitsResult, PageRankResult,
    Support, TriangleResult, WorkerServer,
};

/// Per-`Graph` cache entry storing projected Python graph handles keyed by backend plugin name.
#[derive(Default)]
struct PyCachedGraphHandles {
    by_plugin: Mutex<HashMap<String, Py<PyAny>>>,
}

fn parse_analytics_op(raw: &str) -> tg::Result<AnalyticsOp> {
    let lower = raw.trim().to_ascii_lowercase();
    for op in AnalyticsOp::ALL {
        if op.as_str() == lower {
            return Ok(op);
        }
    }
    Err(Error::InvalidArgument(format!(
        "unknown analytics operator '{}'",
        raw
    )))
}

fn parse_backend_tier(raw: &str) -> tg::Result<BackendTier> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "local_cpu" | "cpu" => Ok(BackendTier::LocalCpu),
        "local_gpu" | "gpu" => Ok(BackendTier::LocalGpu),
        "external_plugin" | "plugin" => Ok(BackendTier::ExternalPlugin),
        "distributed" | "cluster" => Ok(BackendTier::Distributed),
        other => Err(Error::InvalidArgument(format!(
            "unknown backend tier '{}'; expected distributed, external_plugin, local_cpu, or local_gpu",
            other
        ))),
    }
}

/// Bridges a Python backend adapter (such as `GraphScopeBackend`) directly into Rust's
/// [`tg::BackendRegistry`] so `engine="..."`, `use_engine(...)`, `set_engine(...)`, and
/// `TIDEGRAPH_ENGINE=...` all route uniformly with strict `supports()` enforcement.
pub struct PyAnalyticsPluginBridge {
    name: String,
    tier: BackendTier,
    supported: HashSet<AnalyticsOp>,
    handler: Py<PyAny>,
}

impl PyAnalyticsPluginBridge {
    pub fn new(
        name: String,
        tier: BackendTier,
        supported_ops: Vec<String>,
        handler: Py<PyAny>,
    ) -> tg::Result<Self> {
        let trimmed = name.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            return Err(Error::InvalidArgument(
                "backend name must not be empty".into(),
            ));
        }
        let mut supported = HashSet::with_capacity(supported_ops.len());
        for op_str in supported_ops {
            supported.insert(parse_analytics_op(&op_str)?);
        }
        Ok(Self {
            name: trimmed,
            tier,
            supported,
            handler,
        })
    }

    fn acquire_prepared_graph(&self, py: Python<'_>, g: &GraphView<'_>) -> tg::Result<Py<PyAny>> {
        let holder = g.cache.get_or_try_init::<PyCachedGraphHandles, _>(|| {
            Ok(Arc::new(PyCachedGraphHandles::default()))
        })?;
        if let Ok(guard) = holder.by_plugin.lock() {
            if let Some(existing) = guard.get(&self.name) {
                return Ok(existing.clone_ref(py));
            }
        }

        let info = PyDict::new(py);
        info.set_item("num_nodes", g.num_nodes())
            .map_err(|e| Error::Runtime(e.to_string()))?;
        info.set_item("num_edges", g.num_edges())
            .map_err(|e| Error::Runtime(e.to_string()))?;
        info.set_item("directed", g.is_directed())
            .map_err(|e| Error::Runtime(e.to_string()))?;

        match g.storage {
            GraphStorageView::InMemory(frag) => {
                info.set_item("mode", "in_memory")
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                let mut indptr_bytes = Vec::with_capacity(frag.csr.indptr.len() * 8);
                for &v in &frag.csr.indptr {
                    indptr_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let mut indices_bytes = Vec::with_capacity(frag.csr.indices.len() * 4);
                for &v in &frag.csr.indices {
                    indices_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let mut weights_bytes = Vec::with_capacity(frag.csr.weights.len() * 4);
                for &v in &frag.csr.weights {
                    weights_bytes.extend_from_slice(&v.to_le_bytes());
                }
                info.set_item("indptr", PyBytes::new(py, &indptr_bytes))
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                info.set_item("indices", PyBytes::new(py, &indices_bytes))
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                info.set_item("weights", PyBytes::new(py, &weights_bytes))
                    .map_err(|e| Error::Runtime(e.to_string()))?;
            }
            GraphStorageView::DiskScanned(cat) => {
                info.set_item("mode", "disk_scanned")
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                info.set_item("is_graphar", cat.is_graphar())
                    .map_err(|e| Error::Runtime(e.to_string()))?;
                info.set_item("root_dir", cat.backing_path().to_string_lossy().as_ref())
                    .map_err(|e| Error::Runtime(e.to_string()))?;
            }
        }

        let handler_bound = self.handler.bind(py);
        let prepared = if handler_bound.hasattr("prepare_graph").unwrap_or(false) {
            handler_bound
                .call_method1("prepare_graph", (info,))
                .map_err(|e| Error::Runtime(format!("{} prepare_graph failed: {}", self.name, e)))?
                .unbind()
        } else {
            info.into_any().unbind()
        };

        if let Ok(mut guard) = holder.by_plugin.lock() {
            guard.insert(self.name.clone(), prepared.clone_ref(py));
        }
        Ok(prepared)
    }

    fn map_py_err(&self, op: AnalyticsOp, err: PyErr) -> Error {
        Error::Runtime(format!(
            "backend '{}' failed on '{}': {}",
            self.name,
            op.as_str(),
            err
        ))
    }
}

impl AnalyticsPlugin for PyAnalyticsPluginBridge {
    fn name(&self) -> &str {
        &self.name
    }

    fn tier(&self) -> BackendTier {
        self.tier
    }

    fn check_available(&self) -> std::result::Result<(), String> {
        Python::with_gil(|py| {
            let bound = self.handler.bind(py);
            if bound.hasattr("check_available").unwrap_or(false) {
                bound
                    .call_method0("check_available")
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            } else {
                Ok(())
            }
        })
    }

    fn supports(&self, op: AnalyticsOp, _backing: BackingKind) -> Support {
        if self.supported.contains(&op) {
            Support::Full
        } else {
            Support::None("operator is not declared in Python backend plugin's supported_ops")
        }
    }

    fn degree_centrality(&self, g: &GraphView<'_>, weighted: bool) -> tg::Result<Vec<f32>> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            self.handler
                .bind(py)
                .call_method1("degree_centrality", (handle, weighted))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::DegreeCentrality, e))
        })
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> tg::Result<PageRankResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("eigenvector_centrality", (handle, max_iters, tol))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::EigenvectorCentrality, e))?;
            Ok(PageRankResult {
                scores,
                iterations: max_iters,
                residual_l1: 0.0,
            })
        })
    }

    fn katz_centrality(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
    ) -> tg::Result<PageRankResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("katz_centrality", (handle, alpha, beta, max_iters, tol))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::KatzCentrality, e))?;
            Ok(PageRankResult {
                scores,
                iterations: max_iters,
                residual_l1: 0.0,
            })
        })
    }

    fn pagerank(
        &self,
        g: &GraphView<'_>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> tg::Result<PageRankResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("pagerank", (handle, alpha, max_iters, tol_l1))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::PageRank, e))?;
            Ok(PageRankResult {
                scores,
                iterations: max_iters,
                residual_l1: 0.0,
            })
        })
    }

    fn ppr(
        &self,
        g: &GraphView<'_>,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> tg::Result<PageRankResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("ppr", (handle, seeds.to_vec(), alpha, max_iters, tol_l1))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Ppr, e))?;
            Ok(PageRankResult {
                scores,
                iterations: max_iters,
                residual_l1: 0.0,
            })
        })
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> tg::Result<HitsResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let (hubs, authorities) = self
                .handler
                .bind(py)
                .call_method1("hits", (handle, max_iters, tol))
                .and_then(|v| v.extract::<(Vec<f32>, Vec<f32>)>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Hits, e))?;
            Ok(HitsResult {
                hubs,
                authorities,
                iterations: max_iters,
                residual_l1: 0.0,
            })
        })
    }

    fn bfs(&self, g: &GraphView<'_>, source: u32) -> tg::Result<Vec<u32>> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            self.handler
                .bind(py)
                .call_method1("bfs", (handle, source))
                .and_then(|v| v.extract::<Vec<u32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Bfs, e))
        })
    }

    fn sssp(&self, g: &GraphView<'_>, source: u32, delta: f32) -> tg::Result<Vec<f32>> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            self.handler
                .bind(py)
                .call_method1("sssp", (handle, source, delta))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Sssp, e))
        })
    }

    fn wcc(&self, g: &GraphView<'_>) -> tg::Result<Vec<u32>> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            self.handler
                .bind(py)
                .call_method1("wcc", (handle,))
                .and_then(|v| v.extract::<Vec<u32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Wcc, e))
        })
    }

    fn louvain(&self, g: &GraphView<'_>, resolution: f32) -> tg::Result<CommunityResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let (mut labels, modularity) = self
                .handler
                .bind(py)
                .call_method1("louvain", (handle, resolution))
                .and_then(|v| v.extract::<(Vec<u32>, f64)>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Louvain, e))?;
            let num_communities = tg::compact_labels_inplace(&mut labels);
            Ok(CommunityResult {
                labels,
                num_communities,
                modularity,
            })
        })
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> tg::Result<CommunityResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let mut labels = self
                .handler
                .bind(py)
                .call_method1("lpa", (handle, max_iters))
                .and_then(|v| v.extract::<Vec<u32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Lpa, e))?;
            let num_communities = tg::compact_labels_inplace(&mut labels);
            Ok(CommunityResult {
                labels,
                num_communities,
                modularity: 0.0,
            })
        })
    }

    fn k_core(&self, g: &GraphView<'_>) -> tg::Result<Vec<u32>> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            self.handler
                .bind(py)
                .call_method1("k_core", (handle,))
                .and_then(|v| v.extract::<Vec<u32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::KCore, e))
        })
    }

    fn triangles(&self, g: &GraphView<'_>) -> tg::Result<TriangleResult> {
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let (
                total_triangles,
                per_node_triangles,
                local_clustering,
                average_clustering,
                transitivity,
            ) = self
                .handler
                .bind(py)
                .call_method1("triangles", (handle,))
                .and_then(|v| v.extract::<(u64, Vec<u64>, Vec<f32>, f64, f64)>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Triangles, e))?;
            Ok(TriangleResult {
                total_triangles,
                per_node_triangles,
                local_clustering,
                average_clustering,
                transitivity,
            })
        })
    }

    fn clustering_coefficient(&self, g: &GraphView<'_>) -> tg::Result<Vec<f32>> {
        Python::with_gil(|py| {
            let bound = self.handler.bind(py);
            if bound.hasattr("clustering_coefficient").unwrap_or(false) {
                let handle = self.acquire_prepared_graph(py, g)?;
                bound
                    .call_method1("clustering_coefficient", (handle,))
                    .and_then(|v| v.extract::<Vec<f32>>())
                    .map_err(|e| self.map_py_err(AnalyticsOp::ClusteringCoefficient, e))
            } else {
                Ok(self.triangles(g)?.local_clustering)
            }
        })
    }
}

#[pyclass(name = "NativeClusterHandle")]
#[derive(Clone)]
pub struct PyClusterHandle {
    pub(crate) inner: ClusterHandle,
}

#[pymethods]
impl PyClusterHandle {
    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_string()
    }

    #[getter]
    fn world_size(&self) -> usize {
        self.inner.world_size()
    }

    #[getter]
    fn peers(&self) -> Vec<String> {
        self.inner.peers().to_vec()
    }

    fn ping_all(&self, py: Python<'_>) -> PyResult<()> {
        let inner = self.inner.clone();
        py.allow_threads(move || inner.ping_all())
            .map_err(super::to_py_err)
    }

    /// Return `(tx_bytes, rx_bytes, messages_sent)`.
    fn stats(&self) -> (u64, u64, u64) {
        let s = self.inner.stats();
        (s.tx_bytes, s.rx_bytes, s.messages_sent)
    }
}

#[pyclass(name = "NativeWorkerServer")]
pub struct PyWorkerServer {
    inner: Mutex<Option<WorkerServer>>,
    addr: String,
}

#[pymethods]
impl PyWorkerServer {
    #[getter]
    fn addr(&self) -> String {
        self.addr.clone()
    }

    /// Return `(tx_bytes, rx_bytes, messages_handled)`.
    fn stats(&self) -> (u64, u64, u64) {
        if let Ok(guard) = self.inner.lock() {
            if let Some(ref srv) = *guard {
                let s = srv.stats();
                return (s.tx_bytes, s.rx_bytes, s.messages_sent);
            }
        }
        (0, 0, 0)
    }

    fn shutdown(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(mut srv) = guard.take() {
                srv.shutdown();
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (name, supported_ops, handler, tier="distributed"))]
pub fn py_register_backend(
    name: String,
    supported_ops: Vec<String>,
    handler: Py<PyAny>,
    tier: &str,
) -> PyResult<()> {
    tg::ensure_builtin_backends();
    let parsed_tier = parse_backend_tier(tier).map_err(super::to_py_err)?;
    let bridge = PyAnalyticsPluginBridge::new(name, parsed_tier, supported_ops, handler)
        .map_err(super::to_py_err)?;
    tg::register_analytics_plugin(Arc::new(bridge));
    Ok(())
}

#[pyfunction]
pub fn py_unregister_backend(name: &str) -> bool {
    tg::ensure_builtin_backends();
    tg::unregister_plugin(name)
}

#[pyfunction]
pub fn py_list_backends_json() -> PyResult<String> {
    tg::ensure_builtin_backends();
    tg::list_backends_json().map_err(super::to_py_err)
}

#[pyfunction]
pub fn py_current_engine() -> PyResult<String> {
    tg::ensure_builtin_backends();
    tg::current_engine()
        .map(|e| e.as_str().to_string())
        .map_err(super::to_py_err)
}

#[pyfunction]
#[pyo3(signature = (peers, name="distributed", token=None, checkpoint_dir=None, checkpoint_interval=10))]
pub fn py_connect_cluster(
    peers: Vec<String>,
    name: &str,
    token: Option<String>,
    checkpoint_dir: Option<String>,
    checkpoint_interval: u32,
) -> PyResult<PyClusterHandle> {
    let inner = tg::connect_cluster_with_options(tg::ClusterOptions {
        peers,
        name: Some(name.to_string()),
        auth_token: token,
        checkpoint_dir: checkpoint_dir.map(std::path::PathBuf::from),
        checkpoint_interval,
    })
    .map_err(super::to_py_err)?;
    Ok(PyClusterHandle { inner })
}

#[pyfunction]
#[pyo3(signature = (world_size, name="distributed", worker_engine="cpu"))]
pub fn py_register_inproc_cluster(
    world_size: usize,
    name: &str,
    worker_engine: &str,
) -> PyResult<PyClusterHandle> {
    tg::ensure_builtin_backends();
    let local_eng = Engine::parse_str(worker_engine).map_err(super::to_py_err)?;
    let inner = tg::register_inproc_cluster_with_engine(world_size, Some(name), local_eng)
        .map_err(super::to_py_err)?;
    Ok(PyClusterHandle { inner })
}

#[pyfunction]
#[pyo3(signature = (listen_addr="127.0.0.1:0", engine="auto", token=None))]
pub fn py_start_worker(
    listen_addr: &str,
    engine: &str,
    token: Option<String>,
) -> PyResult<PyWorkerServer> {
    tg::ensure_builtin_backends();
    let local_eng = Engine::parse_str(engine).map_err(super::to_py_err)?;
    let srv = match token {
        Some(t) => WorkerServer::spawn_with_token(listen_addr, local_eng, Some(t)),
        None => WorkerServer::spawn(listen_addr, local_eng),
    }
    .map_err(super::to_py_err)?;
    let addr = srv.local_addr().to_string();
    Ok(PyWorkerServer {
        inner: Mutex::new(Some(srv)),
        addr,
    })
}

#[pyfunction]
#[pyo3(signature = (listen_addr="0.0.0.0:7687", engine="auto", token=None))]
pub fn py_serve_worker_blocking(
    py: Python<'_>,
    listen_addr: &str,
    engine: &str,
    token: Option<String>,
) -> PyResult<()> {
    tg::ensure_builtin_backends();
    let local_eng = Engine::parse_str(engine).map_err(super::to_py_err)?;
    let addr_owned = listen_addr.to_string();
    py.allow_threads(move || match token {
        Some(t) => WorkerServer::serve_blocking_with_token(&addr_owned, local_eng, Some(t)),
        None => WorkerServer::serve_blocking(&addr_owned, local_eng),
    })
    .map_err(super::to_py_err)
}
