//! Thin PyO3 native extension binding the `tidegraph` facade to Python (`import tidegraph as tg`).
//! Zero compute or scheduling logic is duplicated here.

use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tidegraph::{
    self as tg, BuildOpts, CsvEdgeOpts, CsvFeatureOpts, Engine, Error, FeatureSet, Graph,
    QualityObjective, RingCluster, VectorSet,
};

fn to_py_err(err: Error) -> PyErr {
    PyValueError::new_err(err.to_string())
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

    fn degree(&self, node_id: usize) -> PyResult<u32> {
        self.inner.degree(node_id).map_err(to_py_err)
    }

    fn in_degree(&self, node_id: usize) -> PyResult<u32> {
        self.inner.in_degree(node_id).map_err(to_py_err)
    }

    fn out_degree(&self, node_id: usize) -> PyResult<u32> {
        self.inner.out_degree(node_id).map_err(to_py_err)
    }

    fn weighted_degree(&self, node_id: usize) -> PyResult<f32> {
        self.inner.weighted_degree(node_id).map_err(to_py_err)
    }

    fn degrees(&self) -> PyResult<Vec<u32>> {
        self.inner.degrees().map_err(to_py_err)
    }

    fn degree_histogram(&self) -> PyResult<Vec<u64>> {
        self.inner.degree_histogram().map_err(to_py_err)
    }

    fn neighbors(&self, node_id: usize) -> PyResult<(Vec<u32>, Vec<f32>)> {
        self.inner.neighbors(node_id).map_err(to_py_err)
    }

    fn has_edge(&self, src: usize, dst: usize) -> PyResult<bool> {
        self.inner.has_edge(src, dst).map_err(to_py_err)
    }

    fn edge_weight(&self, src: usize, dst: usize) -> PyResult<Option<f32>> {
        self.inner.edge_weight(src, dst).map_err(to_py_err)
    }

    #[pyo3(signature = (seeds, hops=1))]
    fn subgraph(&self, seeds: Vec<u32>, hops: usize) -> PyResult<Self> {
        let sub = self.inner.subgraph(&seeds, hops).map_err(to_py_err)?;
        Ok(Self { inner: sub })
    }

    fn induced_subgraph(&self, nodes: Vec<u32>) -> PyResult<Self> {
        let sub = self.inner.induced_subgraph(&nodes).map_err(to_py_err)?;
        Ok(Self { inner: sub })
    }

    fn filter_edges(&self, min_weight: f32) -> PyResult<Self> {
        let sub = self.inner.filter_edges(min_weight).map_err(to_py_err)?;
        Ok(Self { inner: sub })
    }

    fn to_undirected(&self) -> PyResult<Self> {
        let g = self.inner.to_undirected().map_err(to_py_err)?;
        Ok(Self { inner: g })
    }

    fn transpose(&self) -> PyResult<Self> {
        let g = self.inner.transpose().map_err(to_py_err)?;
        Ok(Self { inner: g })
    }

    fn csr_arrays(&self) -> PyResult<(Vec<i64>, Vec<u32>, Vec<f32>)> {
        let csr = self.inner.as_csr().map_err(to_py_err)?;
        Ok((csr.indptr.clone(), csr.indices.clone(), csr.weights.clone()))
    }

    fn node_names(&self) -> PyResult<Option<Vec<String>>> {
        self.inner.load_node_names().map_err(to_py_err)
    }

    #[pyo3(signature = (root_dir, chunk_nodes=250_000))]
    fn export_graphar(&self, root_dir: &str, chunk_nodes: usize) -> PyResult<()> {
        self.inner
            .export_graphar(&PathBuf::from(root_dir), chunk_nodes)
            .map_err(to_py_err)
    }

    fn export_ipc(&self, ipc_path: &str) -> PyResult<()> {
        self.inner
            .export_ipc(&PathBuf::from(ipc_path))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (csv_path, max_edges=1_000))]
    fn export_csv(&self, csv_path: &str, max_edges: usize) -> PyResult<()> {
        self.inner
            .export_csv(&PathBuf::from(csv_path), max_edges)
            .map_err(to_py_err)
    }

    // Centrality Suite
    #[pyo3(signature = (weighted=false, engine=None))]
    fn degree_centrality(&self, weighted: bool, engine: Option<&str>) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .degree_centrality_on(weighted, eng)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (max_iters=100, tol=1e-6, engine=None))]
    fn eigenvector_centrality(
        &self,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .eigenvector_centrality_on(max_iters, tol, eng)
            .map(|r| r.scores)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (alpha=0.1, beta=1.0, max_iters=100, tol=1e-6, engine=None))]
    fn katz_centrality(
        &self,
        alpha: f32,
        beta: f32,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .katz_centrality_on(alpha, beta, max_iters, tol, eng)
            .map(|r| r.scores)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None))]
    fn pagerank(
        &self,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .pagerank_on(alpha, max_iters, tol_l1, eng)
            .map(|r| r.scores)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (seeds, alpha=0.85, max_iters=50, tol_l1=1e-6, engine=None))]
    fn ppr(
        &self,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .ppr_on(&seeds, alpha, max_iters, tol_l1, eng)
            .map(|r| r.scores)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (max_iters=100, tol=1e-6, engine=None))]
    fn hits(
        &self,
        max_iters: u32,
        tol: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let eng = parse_py_engine(engine, None)?;
        let res = self.inner.hits_on(max_iters, tol, eng).map_err(to_py_err)?;
        Ok((res.hubs, res.authorities))
    }

    #[pyo3(signature = (k_samples=None, normalized=true, engine=None))]
    fn betweenness_centrality(
        &self,
        k_samples: Option<usize>,
        normalized: bool,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .betweenness_centrality_on(k_samples, normalized, eng)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (k_samples=None, engine=None))]
    fn closeness_centrality(
        &self,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .closeness_centrality_on(k_samples, eng)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (k_samples=None, engine=None))]
    fn harmonic_centrality(
        &self,
        k_samples: Option<usize>,
        engine: Option<&str>,
    ) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .harmonic_centrality_on(k_samples, eng)
            .map_err(to_py_err)
    }

    // Traversal, Connectivity, Trees & Community
    #[pyo3(signature = (source, engine=None))]
    fn bfs(&self, source: u32, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.bfs_on(source, eng).map_err(to_py_err)
    }

    #[pyo3(signature = (source, delta=0.5, engine=None))]
    fn sssp(&self, source: u32, delta: f32, engine: Option<&str>) -> PyResult<Vec<f32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.sssp_on(source, delta, eng).map_err(to_py_err)
    }

    #[pyo3(signature = (source, target, engine=None))]
    fn astar(
        &self,
        source: u32,
        target: u32,
        engine: Option<&str>,
    ) -> PyResult<Option<(f32, Vec<u32>)>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner
            .astar_with_heuristic_on(source, target, |_| 0.0, eng)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (engine=None))]
    fn wcc(&self, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.wcc_on(eng).map_err(to_py_err)
    }

    #[pyo3(signature = (engine=None))]
    fn scc(&self, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.scc_on(eng).map_err(to_py_err)
    }

    #[pyo3(signature = (engine=None))]
    fn toposort(&self, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.toposort_on(eng).map_err(to_py_err)
    }

    #[pyo3(signature = (engine=None))]
    fn mst(&self, engine: Option<&str>) -> PyResult<Vec<(u32, u32, f32)>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.mst_on(eng).map_err(to_py_err)
    }

    #[pyo3(signature = (engine=None))]
    fn articulation_points(&self, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.articulation_points_on(eng).map_err(to_py_err)
    }

    #[pyo3(signature = (engine=None))]
    fn bridges(&self, engine: Option<&str>) -> PyResult<Vec<(u32, u32)>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.bridges_on(eng).map_err(to_py_err)
    }

    #[pyo3(signature = (resolution=1.0, objective="modularity", engine=None))]
    fn leiden(
        &self,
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
        let res = self
            .inner
            .leiden_on(resolution, obj, eng)
            .map_err(to_py_err)?;
        Ok((res.labels, res.modularity))
    }

    #[pyo3(signature = (resolution=1.0, engine=None))]
    fn louvain(&self, resolution: f32, engine: Option<&str>) -> PyResult<(Vec<u32>, f64)> {
        let eng = parse_py_engine(engine, None)?;
        let res = self.inner.louvain_on(resolution, eng).map_err(to_py_err)?;
        Ok((res.labels, res.modularity))
    }

    #[pyo3(signature = (max_iters=30, engine=None))]
    fn lpa(&self, max_iters: u32, engine: Option<&str>) -> PyResult<(Vec<u32>, usize)> {
        let eng = parse_py_engine(engine, None)?;
        let res = self.inner.lpa_on(max_iters, eng).map_err(to_py_err)?;
        Ok((res.labels, res.num_communities))
    }

    #[pyo3(signature = (engine=None))]
    fn k_core(&self, engine: Option<&str>) -> PyResult<Vec<u32>> {
        let eng = parse_py_engine(engine, None)?;
        self.inner.k_core_on(eng).map_err(to_py_err)
    }

    #[pyo3(signature = (engine=None))]
    fn triangles(&self, engine: Option<&str>) -> PyResult<(u64, Vec<u64>, Vec<f32>, f64, f64)> {
        let eng = parse_py_engine(engine, None)?;
        let res = self.inner.triangles_on(eng).map_err(to_py_err)?;
        Ok((
            res.total_triangles,
            res.per_node_triangles,
            res.local_clustering,
            res.average_clustering,
            res.transitivity,
        ))
    }

    fn clustering_coefficient(&self) -> PyResult<Vec<f32>> {
        self.inner.clustering_coefficient().map_err(to_py_err)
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

    fn node_names(&self) -> PyResult<Option<Vec<String>>> {
        self.inner.load_node_names().map_err(to_py_err)
    }

    #[pyo3(signature = (seeds, alpha=0.85, max_iters=30, tol_l1=1e-6, engine=None))]
    fn implicit_ppr(
        &self,
        seeds: Vec<u32>,
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Option<&str>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let eng = parse_py_engine(engine, None)?;
        let res = self
            .inner
            .implicit_ppr_on(&seeds, alpha, max_iters, tol_l1, eng)
            .map_err(to_py_err)?;
        Ok((res.node_scores, res.entity_scores))
    }

    #[pyo3(signature = (top_k=32, threshold_tau=0.30, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, engine=None, ring=None))]
    fn build_jaccard(
        &self,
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
        let g = self.inner.build_jaccard_on(&opts, eng).map_err(to_py_err)?;
        Ok(PyGraph { inner: g })
    }

    #[pyo3(signature = (top_k=32, threshold_tau=0.30, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, engine=None, ring=None))]
    fn build_minhash(
        &self,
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
        let g = self.inner.build_minhash_on(&opts, eng).map_err(to_py_err)?;
        Ok(PyGraph { inner: g })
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
        let g = self
            .inner
            .build_cosine_knn_on(&opts, eng)
            .map_err(to_py_err)?;
        Ok(PyGraph { inner: g })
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
    let g = tg::import_csv_with(&PathBuf::from(csv_path), &opts).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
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
    let g = tg::scan_csv_with(&PathBuf::from(csv_path), &opts).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
}

#[pyfunction]
#[pyo3(signature = (edges, directed=false, num_nodes=None))]
fn py_import_edges(
    edges: Vec<(u32, u32, f32)>,
    directed: bool,
    num_nodes: Option<usize>,
) -> PyResult<PyGraph> {
    let g = tg::import_edges(num_nodes, &edges, directed).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
}

#[pyfunction]
fn py_import_csr(
    num_nodes: usize,
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
) -> PyResult<PyGraph> {
    let g = tg::import_csr(num_nodes, indptr, indices, weights).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
}

#[pyfunction]
fn py_import_graphar(root_dir: &str) -> PyResult<PyGraph> {
    let g = tg::import_graphar(&PathBuf::from(root_dir)).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
}

#[pyfunction]
fn py_import_ipc_mmap(ipc_path: &str) -> PyResult<PyGraph> {
    let g = tg::import_ipc_mmap(&PathBuf::from(ipc_path)).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
}

#[pyfunction]
fn py_scan_graphar(root_dir: &str) -> PyResult<PyGraph> {
    let g = tg::scan_graphar(&PathBuf::from(root_dir)).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
}

#[pyfunction]
#[pyo3(signature = (ipc_path, chunk_nodes=250_000))]
fn py_scan_ipc(ipc_path: &str, chunk_nodes: usize) -> PyResult<PyGraph> {
    let g = tg::scan_ipc(&PathBuf::from(ipc_path), chunk_nodes).map_err(to_py_err)?;
    Ok(PyGraph { inner: g })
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
    let fs = tg::load_features_csv_with(&PathBuf::from(csv_path), &opts).map_err(to_py_err)?;
    Ok(PyFeatureSet { inner: fs })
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
    let fs = tg::scan_features_csv_with(&PathBuf::from(csv_path), &opts).map_err(to_py_err)?;
    Ok(PyFeatureSet { inner: fs })
}

#[pyfunction]
#[pyo3(signature = (parquet_path, node_col, features_col, weighted_idf=true))]
fn py_load_features_parquet(
    parquet_path: &str,
    node_col: &str,
    features_col: &str,
    weighted_idf: bool,
) -> PyResult<PyFeatureSet> {
    let fs = tg::load_features_parquet(
        &PathBuf::from(parquet_path),
        node_col,
        features_col,
        weighted_idf,
    )
    .map_err(to_py_err)?;
    Ok(PyFeatureSet { inner: fs })
}

#[pyfunction]
#[pyo3(signature = (node_names, feature_sets, weighted_idf=true))]
fn py_encode_features_slice(
    node_names: Vec<String>,
    feature_sets: Vec<Vec<String>>,
    weighted_idf: bool,
) -> PyResult<PyFeatureSet> {
    let fs =
        tg::encode_features_slice(&node_names, &feature_sets, weighted_idf).map_err(to_py_err)?;
    Ok(PyFeatureSet { inner: fs })
}

#[pyfunction]
#[pyo3(signature = (flat_data, dim, node_names=None))]
fn py_load_vectors(
    flat_data: Vec<f32>,
    dim: usize,
    node_names: Option<Vec<String>>,
) -> PyResult<PyVectorSet> {
    let vs = tg::load_vectors(&flat_data, dim, node_names).map_err(to_py_err)?;
    Ok(PyVectorSet { inner: vs })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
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
