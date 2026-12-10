//! Thin PyO3 native extension binding `tidegraph-runtime` to Python (`import tidegraph as tg`).

use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tidegraph_analytics::AnalyticsBackend;
use tidegraph_core::{
    load_graphar, save_graphar, to_csv_top_edges, BipartiteEntitySets, CsrSimGraph, TideGraphError,
};
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{ClusterMode, Context, ContextConfig, JaccardBuildOptions};

fn to_py_err(err: TideGraphError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyclass(name = "NativeSimGraph")]
pub struct PySimGraph {
    inner: CsrSimGraph,
    node_names: Option<Vec<String>>,
}

#[pymethods]
impl PySimGraph {
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    fn csr_arrays(&self) -> (Vec<i64>, Vec<u32>, Vec<f32>) {
        (
            self.inner.indptr.clone(),
            self.inner.indices.clone(),
            self.inner.weights.clone(),
        )
    }

    fn save_graphar(&self, root_dir: &str, chunk_nodes: usize) -> PyResult<()> {
        save_graphar(&self.inner, &PathBuf::from(root_dir), chunk_nodes).map_err(to_py_err)
    }

    fn to_csv(&self, path: &str, max_edges: usize) -> PyResult<()> {
        to_csv_top_edges(
            &self.inner,
            self.node_names.as_deref(),
            &PathBuf::from(path),
            max_edges,
        )
        .map_err(to_py_err)
    }
}

#[pyclass(name = "NativeBipartiteSet")]
pub struct PyBipartiteSet {
    inner: BipartiteEntitySets,
}

#[pymethods]
impl PyBipartiteSet {
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    #[getter]
    fn num_entities(&self) -> usize {
        self.inner.num_entities
    }
}

#[pyclass(name = "NativeContext")]
pub struct PyContext {
    inner: Context,
}

#[pymethods]
impl PyContext {
    #[new]
    #[pyo3(signature = (device="auto", tile_nodes=250_000, max_net_bw_bps=157_286_400, work_dir=None))]
    fn new(
        device: &str,
        tile_nodes: usize,
        max_net_bw_bps: u64,
        work_dir: Option<String>,
    ) -> PyResult<Self> {
        let dev = match device {
            "auto" => ComputeDevice::Auto,
            "cpu" | "cpu_simd" => ComputeDevice::CpuSimd,
            "cpu_roaring" => ComputeDevice::CpuRoaring,
            "gpu" => ComputeDevice::Gpu,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported device '{}'",
                    other
                )))
            }
        };
        let cfg = ContextConfig {
            cluster: ClusterMode::Local,
            device: dev,
            analytics_backend: AnalyticsBackend::Auto,
            max_net_bw_bps,
            tile_nodes,
            work_dir: work_dir.map(PathBuf::from),
        };
        let inner = Context::new(cfg).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn encode_string_sets(
        &self,
        node_names: Vec<String>,
        entity_sets: Vec<Vec<String>>,
        weighted_idf: bool,
    ) -> PyResult<PyBipartiteSet> {
        let bi = self
            .inner
            .encode_string_sets(&node_names, &entity_sets, weighted_idf)
            .map_err(to_py_err)?;
        Ok(PyBipartiteSet { inner: bi })
    }

    fn load_entity_sets(
        &self,
        source: &str,
        node_col: &str,
        entities_col: &str,
        weighted_idf: bool,
    ) -> PyResult<PyBipartiteSet> {
        let bi = self
            .inner
            .load_entity_sets(&PathBuf::from(source), node_col, entities_col, weighted_idf)
            .map_err(to_py_err)?;
        Ok(PyBipartiteSet { inner: bi })
    }

    #[pyo3(signature = (bipartite, top_k=50, threshold_tau=0.3, mode="exact", save_path=None))]
    fn build_jaccard_graph(
        &self,
        bipartite: &PyBipartiteSet,
        top_k: usize,
        threshold_tau: f32,
        mode: &str,
        save_path: Option<String>,
    ) -> PyResult<PySimGraph> {
        let sim_mode = match mode {
            "exact" => SimilarityMode::Exact,
            "approx" | "doph" => SimilarityMode::ApproxDoph,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported mode '{}'",
                    other
                )))
            }
        };
        let opts = JaccardBuildOptions {
            top_k,
            threshold_tau,
            mode: sim_mode,
            tile_nodes: None,
            save_graphar_dir: save_path.map(PathBuf::from),
        };
        let graph = self
            .inner
            .build_jaccard_graph(&bipartite.inner, &opts)
            .map_err(to_py_err)?;
        Ok(PySimGraph {
            inner: graph,
            node_names: bipartite.inner.node_names.clone(),
        })
    }

    fn compute_implicit_ppr(
        &self,
        bipartite: &PyBipartiteSet,
        seed_nodes: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let res = self
            .inner
            .compute_implicit_ppr(&bipartite.inner, &seed_nodes, alpha, max_iters, tol_l1)
            .map_err(to_py_err)?;
        Ok((res.node_scores, res.entity_scores))
    }

    fn compute_leiden(&self, graph: &PySimGraph, resolution: f32) -> PyResult<(Vec<u32>, f64)> {
        let res = self
            .inner
            .compute_leiden(&graph.inner, resolution)
            .map_err(to_py_err)?;
        Ok((res.labels, res.modularity))
    }

    fn load_graphar(&self, root_dir: &str) -> PyResult<PySimGraph> {
        let g = load_graphar(&PathBuf::from(root_dir)).map_err(to_py_err)?;
        Ok(PySimGraph {
            inner: g,
            node_names: None,
        })
    }

    #[pyo3(signature = (csv_path, has_header=true, delimiter=",", directed=false))]
    fn load_edges_csv(
        &self,
        csv_path: &str,
        has_header: bool,
        delimiter: &str,
        directed: bool,
    ) -> PyResult<PySimGraph> {
        let delim = delimiter.as_bytes().first().copied().unwrap_or(b',');
        let g = self
            .inner
            .load_edges_csv(&PathBuf::from(csv_path), has_header, delim, directed)
            .map_err(to_py_err)?;
        let names = g.node_names.clone();
        Ok(PySimGraph {
            inner: g,
            node_names: names,
        })
    }

    #[pyo3(signature = (edges, directed=false, num_nodes=None))]
    fn build_graph_from_edges(
        &self,
        edges: Vec<(u32, u32, f32)>,
        directed: bool,
        num_nodes: Option<usize>,
    ) -> PyResult<PySimGraph> {
        let g = self
            .inner
            .build_graph_from_edges(num_nodes, &edges, directed)
            .map_err(to_py_err)?;
        Ok(PySimGraph {
            inner: g,
            node_names: None,
        })
    }

    #[pyo3(signature = (csv_path, has_header=true, delimiter=",", item_sep="|", weighted_idf=true))]
    fn load_entity_sets_csv(
        &self,
        csv_path: &str,
        has_header: bool,
        delimiter: &str,
        item_sep: &str,
        weighted_idf: bool,
    ) -> PyResult<PyBipartiteSet> {
        let delim = delimiter.as_bytes().first().copied().unwrap_or(b',');
        let sep = item_sep.chars().next().unwrap_or('|');
        let bi = self
            .inner
            .load_entity_sets_csv(&PathBuf::from(csv_path), has_header, delim, sep, weighted_idf)
            .map_err(to_py_err)?;
        Ok(PyBipartiteSet { inner: bi })
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyContext>()?;
    m.add_class::<PyBipartiteSet>()?;
    m.add_class::<PySimGraph>()?;
    Ok(())
}
