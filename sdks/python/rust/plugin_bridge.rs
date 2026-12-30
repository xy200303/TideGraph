//! Host-language Python [`AnalyticsPlugin`] bridge (`PyAnalyticsPluginBridge`) and single-process
//! `tg-distributed` worker/cluster PyO3 wrappers.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, ClusterHandle,
    CommunityResult, Engine, Error, GraphStorageView, GraphView, HitsResult, PageRankResult,
    Support, TriangleResult, WorkerServer,
};

/// Projection identity is tied to the concrete Python adapter. A weak key
/// cannot resurrect a retired adapter even when its name is reused.
struct Projection {
    identity: Weak<()>,
    handle: Py<PyAny>,
}

#[derive(Default)]
struct PyCachedGraphHandles {
    by_plugin: Mutex<HashMap<String, Projection>>,
}

fn into_exact_buffer<T: Copy>(
    output: tg::Reservation,
    expected_len: usize,
    values: Vec<T>,
) -> tg::Result<tg::ResultBuffer<T>> {
    if values.capacity() == expected_len {
        return output.into_buffer(values);
    }
    let mut exact = Vec::new();
    exact
        .try_reserve_exact(expected_len)
        .map_err(|e| Error::Runtime(format!("cannot allocate exact output column: {e}")))?;
    exact.extend_from_slice(&values);
    drop(values);
    output.into_buffer(exact)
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
    identity: Arc<()>,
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
            identity: Arc::new(()),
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
        if let Ok(guard) = holder.by_plugin.lock()
            && let Some(existing) = guard.get(&self.name)
            && existing.identity.ptr_eq(&Arc::downgrade(&self.identity))
        {
            return Ok(existing.handle.clone_ref(py));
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
            let retired = guard.insert(
                self.name.clone(),
                Projection {
                    identity: Arc::downgrade(&self.identity),
                    handle: prepared.clone_ref(py),
                },
            );
            drop(guard);
            drop(retired);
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

    fn degree_centrality(
        &self,
        g: &GraphView<'_>,
        weighted: bool,
    ) -> tg::Result<tg::ResultBuffer<f32>> {
        let values = Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            self.handler
                .bind(py)
                .call_method1("degree_centrality", (handle, weighted))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::DegreeCentrality, e))
        })?;
        g.resource_budget()
            .reserve_output::<f32>(values.capacity())?
            .into_buffer(values)
    }

    fn eigenvector_centrality(
        &self,
        g: &GraphView<'_>,
        max_iters: u32,
        tol: f32,
    ) -> tg::Result<PageRankResult> {
        let output = g.resource_budget().reserve_output::<f32>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("eigenvector_centrality", (handle, max_iters, tol))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::EigenvectorCentrality, e))?;
            if scores.len() != g.num_nodes() {
                return Err(tg::Error::InvalidArgument(
                    "plugin returned the wrong score count".into(),
                ));
            }
            Ok(PageRankResult {
                scores: output.into_buffer(scores)?,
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
        let output = g.resource_budget().reserve_output::<f32>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("katz_centrality", (handle, alpha, beta, max_iters, tol))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::KatzCentrality, e))?;
            if scores.len() != g.num_nodes() {
                return Err(tg::Error::InvalidArgument(
                    "plugin returned the wrong score count".into(),
                ));
            }
            Ok(PageRankResult {
                scores: output.into_buffer(scores)?,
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
        let output = g.resource_budget().reserve_output::<f32>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("pagerank", (handle, alpha, max_iters, tol_l1))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::PageRank, e))?;
            if scores.len() != g.num_nodes() {
                return Err(tg::Error::InvalidArgument(
                    "plugin returned the wrong score count".into(),
                ));
            }
            Ok(PageRankResult {
                scores: output.into_buffer(scores)?,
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
        let output = g.resource_budget().reserve_output::<f32>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let scores = self
                .handler
                .bind(py)
                .call_method1("ppr", (handle, seeds.to_vec(), alpha, max_iters, tol_l1))
                .and_then(|v| v.extract::<Vec<f32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Ppr, e))?;
            if scores.len() != g.num_nodes() {
                return Err(tg::Error::InvalidArgument(
                    "plugin returned the wrong score count".into(),
                ));
            }
            Ok(PageRankResult {
                scores: output.into_buffer(scores)?,
                iterations: max_iters,
                residual_l1: 0.0,
            })
        })
    }

    fn hits(&self, g: &GraphView<'_>, max_iters: u32, tol: f32) -> tg::Result<HitsResult> {
        let mut quota = g
            .resource_budget()
            .reserve_output::<[f32; 2]>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let (hubs, authorities) = self
                .handler
                .bind(py)
                .call_method1("hits", (handle, max_iters, tol))
                .and_then(|v| v.extract::<(Vec<f32>, Vec<f32>)>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Hits, e))?;
            if hubs.len() != g.num_nodes() || authorities.len() != g.num_nodes() {
                return Err(tg::Error::InvalidArgument(
                    "plugin returned the wrong HITS dimensions".into(),
                ));
            }
            Ok(HitsResult {
                hubs: quota.take_buffer(hubs)?,
                authorities: quota.take_buffer(authorities)?,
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
        let output = g.resource_budget().reserve_output::<u32>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let (mut labels, modularity) = self
                .handler
                .bind(py)
                .call_method1("louvain", (handle, resolution))
                .and_then(|v| v.extract::<(Vec<u32>, f64)>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Louvain, e))?;
            if labels.len() != g.num_nodes() {
                return Err(Error::InvalidArgument(
                    "plugin louvain column length mismatch".into(),
                ));
            }
            let num_communities = tg::compact_labels_inplace(&g.workspace(), &mut labels)?;
            Ok(CommunityResult {
                labels: into_exact_buffer(output, g.num_nodes(), labels)?,
                num_communities,
                modularity,
            })
        })
    }

    fn lpa(&self, g: &GraphView<'_>, max_iters: u32) -> tg::Result<CommunityResult> {
        let output = g.resource_budget().reserve_output::<u32>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let mut labels = self
                .handler
                .bind(py)
                .call_method1("lpa", (handle, max_iters))
                .and_then(|v| v.extract::<Vec<u32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::Lpa, e))?;
            if labels.len() != g.num_nodes() {
                return Err(Error::InvalidArgument(
                    "plugin lpa column length mismatch".into(),
                ));
            }
            let num_communities = tg::compact_labels_inplace(&g.workspace(), &mut labels)?;
            Ok(CommunityResult {
                labels: into_exact_buffer(output, g.num_nodes(), labels)?,
                num_communities,
                modularity: 0.0,
            })
        })
    }

    fn k_core(&self, g: &GraphView<'_>) -> tg::Result<tg::ResultBuffer<u32>> {
        let output = g.resource_budget().reserve_output::<u32>(g.num_nodes())?;
        Python::with_gil(|py| {
            let handle = self.acquire_prepared_graph(py, g)?;
            let cores = self
                .handler
                .bind(py)
                .call_method1("k_core", (handle,))
                .and_then(|v| v.extract::<Vec<u32>>())
                .map_err(|e| self.map_py_err(AnalyticsOp::KCore, e))?;
            if cores.len() != g.num_nodes() {
                return Err(Error::InvalidArgument(
                    "plugin k_core column length mismatch".into(),
                ));
            }
            into_exact_buffer(output, g.num_nodes(), cores)
        })
    }

    fn triangles(&self, g: &GraphView<'_>) -> tg::Result<TriangleResult> {
        let mut output = g
            .resource_budget()
            .reserve_output::<[u32; 3]>(g.num_nodes())?;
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
            if per_node_triangles.len() != g.num_nodes() || local_clustering.len() != g.num_nodes()
            {
                return Err(Error::InvalidArgument(
                    "plugin triangle column length mismatch".into(),
                ));
            }
            Ok(TriangleResult {
                total_triangles,
                per_node_triangles: output.take_buffer(per_node_triangles)?,
                local_clustering: output.take_buffer(local_clustering)?,
                average_clustering,
                transitivity,
            })
        })
    }

    fn clustering_coefficient(&self, g: &GraphView<'_>) -> tg::Result<tg::ResultBuffer<f32>> {
        Python::with_gil(|py| {
            let bound = self.handler.bind(py);
            if bound.hasattr("clustering_coefficient").unwrap_or(false) {
                let handle = self.acquire_prepared_graph(py, g)?;
                let output = g.resource_budget().reserve_output::<f32>(g.num_nodes())?;
                let coefficients = bound
                    .call_method1("clustering_coefficient", (handle,))
                    .and_then(|v| v.extract::<Vec<f32>>())
                    .map_err(|e| self.map_py_err(AnalyticsOp::ClusteringCoefficient, e))?;
                if coefficients.len() != g.num_nodes() {
                    return Err(Error::InvalidArgument(
                        "plugin clustering column length mismatch".into(),
                    ));
                }
                output.into_buffer(coefficients)
            } else {
                Ok(self.triangles(g)?.local_clustering)
            }
        })
    }
}

#[pyclass(name = "NativeBackendRegistration", frozen)]
pub struct PyBackendRegistration(tg::BackendRegistration);

#[pymethods]
impl PyBackendRegistration {
    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.0.generation()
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
    fn registration(&self) -> PyBackendRegistration {
        PyBackendRegistration(self.inner.registration().clone())
    }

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

    fn stats(&self) -> HashMap<&'static str, u64> {
        let s = self.inner.stats();
        let builds = self.inner.top_k_stats();
        HashMap::from([
            ("tx_bytes", s.tx_bytes),
            ("rx_bytes", s.rx_bytes),
            ("messages_sent", s.messages_sent),
            ("release_failures", self.inner.release_failures()),
            ("top_k_installed_bytes", builds.installed_bytes),
            ("top_k_candidate_pages", builds.candidate_pages),
            ("top_k_dictionary_pages", builds.dictionary_pages),
            ("top_k_task_bytes", builds.task_bytes),
            ("top_k_anchor_tasks", builds.anchor_tasks),
            ("top_k_checkpoint_hits", builds.checkpoint_hits),
            ("top_k_result_pages", builds.result_pages),
            ("top_k_result_bytes", builds.result_bytes),
            ("top_k_partition_receipts", builds.partition_receipts),
            ("top_k_receipt_bytes", builds.receipt_bytes),
        ])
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

    fn stats(&self) -> PyResult<HashMap<&'static str, u64>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| super::to_py_err(Error::Internal("worker state lock poisoned".into())))?;
        let server = guard
            .as_ref()
            .ok_or_else(|| super::to_py_err(Error::InvalidArgument("worker is closed".into())))?;
        let s = server.stats();
        let m = server.mount_stats();
        let io = server.top_k_io();
        Ok(HashMap::from([
            ("tx_bytes", s.tx_bytes),
            ("rx_bytes", s.rx_bytes),
            ("messages_handled", s.messages_sent),
            (
                "installed_partitions",
                server.installed_partitions().map_err(super::to_py_err)? as u64,
            ),
            ("mount_chunks", m.chunks),
            ("mount_decoded_bytes", m.decoded_bytes),
            ("mount_object_gets", m.object_gets),
            ("mount_object_body_bytes", m.object_body_bytes),
            ("top_k_candidate_hits", io.hits),
            ("top_k_candidate_evictions", io.evictions),
            ("top_k_candidate_reads", io.reads),
            ("top_k_candidate_read_bytes", io.read_bytes),
            ("top_k_candidate_writes", io.writes),
            ("top_k_candidate_written_bytes", io.written_bytes),
        ]))
    }

    fn shutdown(&self) {
        let server = self.inner.lock().ok().and_then(|mut guard| guard.take());
        if let Some(mut server) = server {
            server.shutdown();
        }
    }
}

#[pyfunction]
#[pyo3(signature = (name, supported_ops, handler, tier="distributed",replace=None))]
pub fn py_register_backend(
    name: String,
    supported_ops: Vec<String>,
    handler: Py<PyAny>,
    tier: &str,
    replace: Option<&PyBackendRegistration>,
) -> PyResult<PyBackendRegistration> {
    tg::ensure_builtin_backends().map_err(super::to_py_err)?;
    let parsed_tier = parse_backend_tier(tier).map_err(super::to_py_err)?;
    let bridge = PyAnalyticsPluginBridge::new(name, parsed_tier, supported_ops, handler)
        .map_err(super::to_py_err)?;
    let registry = tg::global_registry();
    let group = tg::BackendPlugins::analytics(Arc::new(bridge));
    let token = match replace {
        None => registry.register(group),
        Some(previous) => registry.replace(&previous.0, group),
    }
    .map_err(super::to_py_err)?;
    Ok(PyBackendRegistration(token))
}

#[pyfunction]
pub fn py_unregister_backend(owner: &PyBackendRegistration) -> bool {
    tg::unregister_plugin(&owner.0)
}

#[pyfunction]
pub fn py_list_backends_json() -> PyResult<String> {
    tg::list_backends_json().map_err(super::to_py_err)
}

#[pyfunction]
pub fn py_current_engine() -> PyResult<String> {
    tg::ensure_builtin_backends().map_err(super::to_py_err)?;
    tg::current_engine()
        .map(|e| e.as_str().to_string())
        .map_err(super::to_py_err)
}

#[pyfunction]
#[pyo3(signature = (peers, name="distributed", token=None, checkpoint_dir=None, checkpoint_interval=10, shared_root=None))]
pub fn py_connect_cluster(
    peers: Vec<String>,
    name: &str,
    token: Option<String>,
    checkpoint_dir: Option<String>,
    checkpoint_interval: u32,
    shared_root: Option<std::path::PathBuf>,
) -> PyResult<PyClusterHandle> {
    let inner = tg::connect_cluster_with_options(tg::ClusterOptions {
        peers,
        name: Some(name.to_string()),
        auth_token: token,
        checkpoint_dir: checkpoint_dir.map(std::path::PathBuf::from),
        checkpoint_interval,
        shared_root,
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
    tg::ensure_builtin_backends().map_err(super::to_py_err)?;
    let local_eng = Engine::parse_str(worker_engine).map_err(super::to_py_err)?;
    let inner = tg::register_inproc_cluster_with_engine(world_size, Some(name), local_eng)
        .map_err(super::to_py_err)?;
    Ok(PyClusterHandle { inner })
}

#[pyfunction]
#[pyo3(signature = (listen_addr="127.0.0.1:0", engine="auto", token=None, shared_root=None, output_root=None, scratch_dir=None))]
pub fn py_start_worker(
    listen_addr: &str,
    engine: &str,
    token: Option<String>,
    shared_root: Option<std::path::PathBuf>,
    output_root: Option<std::path::PathBuf>,
    scratch_dir: Option<std::path::PathBuf>,
) -> PyResult<PyWorkerServer> {
    tg::ensure_builtin_backends().map_err(super::to_py_err)?;
    let local_eng = Engine::parse_str(engine).map_err(super::to_py_err)?;
    let srv = match (shared_root, output_root, scratch_dir) {
        (None, None, None) => match token {
            Some(t) => WorkerServer::spawn_with_token(listen_addr, local_eng, Some(t)),
            None => WorkerServer::spawn(listen_addr, local_eng),
        },
        (reads, writes, scratch) => {
            let mut storage =
                tg::WorkerStorage::new(reads.as_deref(), Vec::new()).map_err(super::to_py_err)?;
            if let Some(root) = writes {
                storage = storage.with_output_root(&root).map_err(super::to_py_err)?;
            }
            if let Some(root) = scratch {
                storage = storage.with_scratch_dir(&root).map_err(super::to_py_err)?;
            }
            let token = token.or_else(|| {
                std::env::var("TIDEGRAPH_JOIN_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
            WorkerServer::spawn_with_storage(listen_addr, local_eng, token, storage)
        }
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
    tg::ensure_builtin_backends().map_err(super::to_py_err)?;
    let local_eng = Engine::parse_str(engine).map_err(super::to_py_err)?;
    let addr_owned = listen_addr.to_string();
    py.allow_threads(move || match token {
        Some(t) => WorkerServer::serve_blocking_with_token(&addr_owned, local_eng, Some(t)),
        None => WorkerServer::serve_blocking(&addr_owned, local_eng),
    })
    .map_err(super::to_py_err)
}
