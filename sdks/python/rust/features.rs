//! Feature and vector handles forward construction options to the Rust planner.
use super::{InvalidArgumentError, PyGraph, on_thread, parse_py_engine};
use pyo3::prelude::*;
use std::path::PathBuf;
use tidegraph::{BuildOpts, FeatureSet, VectorPrecision, VectorSet};

pub(super) fn options(
    top_k: usize,
    threshold_tau: f32,
    tile_nodes: usize,
    out_dir: Option<PathBuf>,
    work_dir: Option<PathBuf>,
    disk: bool,
    neighbors: &str,
) -> PyResult<BuildOpts> {
    Ok(BuildOpts {
        neighbors: neighbors.parse().map_err(super::to_py_err)?,
        out_dir,
        work_dir,
        ..BuildOpts::new(top_k, threshold_tau)
            .with_tile_nodes(tile_nodes)
            .with_disk_scanned_output(disk)
    })
}

#[pyclass(name = "NativeFeatureSet")]
#[derive(Clone)]
pub struct PyFeatureSet {
    pub(super) inner: FeatureSet,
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
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let res = inner.implicit_ppr_on(&seeds, alpha, max_iters, tol_l1, eng)?;
            Ok((res.node_scores.into_vec(), res.entity_scores.into_vec()))
        })
    }

    #[pyo3(signature = (top_k=32, threshold_tau=0.30, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, engine=None, work_dir=None, neighbors="directed"))]
    fn build_jaccard(
        &self,
        py: Python<'_>,
        top_k: usize,
        threshold_tau: f32,
        tile_nodes: usize,
        out_dir: Option<PathBuf>,
        return_disk_scanned: bool,
        engine: Option<&str>,
        work_dir: Option<PathBuf>,
        neighbors: &str,
    ) -> PyResult<PyGraph> {
        let opts = options(
            top_k,
            threshold_tau,
            tile_nodes,
            out_dir,
            work_dir,
            return_disk_scanned,
            neighbors,
        )?;
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.build_jaccard_on(&opts, eng)?;
            Ok(PyGraph { inner: g })
        })
    }

    #[pyo3(signature = (top_k=32, threshold_tau=0.30, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, engine=None, work_dir=None, neighbors="directed"))]
    fn build_minhash(
        &self,
        py: Python<'_>,
        top_k: usize,
        threshold_tau: f32,
        tile_nodes: usize,
        out_dir: Option<PathBuf>,
        return_disk_scanned: bool,
        engine: Option<&str>,
        work_dir: Option<PathBuf>,
        neighbors: &str,
    ) -> PyResult<PyGraph> {
        let opts = options(
            top_k,
            threshold_tau,
            tile_nodes,
            out_dir,
            work_dir,
            return_disk_scanned,
            neighbors,
        )?;
        let eng = parse_py_engine(engine)?;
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
    pub(super) inner: VectorSet,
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

    #[pyo3(signature = (top_k=32, threshold_tau=0.45, tile_nodes=250_000, out_dir=None, return_disk_scanned=false, precision="f32", engine=None, work_dir=None, neighbors="directed"))]
    #[allow(clippy::too_many_arguments)]
    fn build_cosine_knn(
        &self,
        py: Python<'_>,
        top_k: usize,
        threshold_tau: f32,
        tile_nodes: usize,
        out_dir: Option<PathBuf>,
        return_disk_scanned: bool,
        precision: &str,
        engine: Option<&str>,
        work_dir: Option<PathBuf>,
        neighbors: &str,
    ) -> PyResult<PyGraph> {
        let prec = match precision.trim().to_ascii_lowercase().as_str() {
            "f32" | "float32" => VectorPrecision::F32,
            "f16" | "float16" | "fp16" => VectorPrecision::F16,
            other => {
                return Err(InvalidArgumentError::new_err(format!(
                    "unsupported cosine KNN precision `{other}`; expected 'f32' or 'f16'"
                )));
            }
        };
        let opts = options(
            top_k,
            threshold_tau,
            tile_nodes,
            out_dir,
            work_dir,
            return_disk_scanned,
            neighbors,
        )?
        .with_precision(prec);
        let eng = parse_py_engine(engine)?;
        let inner = self.inner.clone();
        on_thread(py, move || {
            let g = inner.build_cosine_knn_on(&opts, eng)?;
            Ok(PyGraph { inner: g })
        })
    }
}
