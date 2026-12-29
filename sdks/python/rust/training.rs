//! Training metadata is opaque JSON. Exactly one Arrow batch crosses each
//! write call. Graph identity, sampling, publication and recovery stay in TG.
use super::{
    PyCancellationToken, PyGraph,
    batches::token,
    learning::{PyNeighborBatch, PyNeighborSampler},
    on_thread, parse_py_engine, tg,
    zero_copy::extract_partition,
};
use pyo3::prelude::*;
use std::path::PathBuf;

#[pyclass(name = "NativeTrainingWriter")]
pub(super) struct PyTrainingWriter(Option<tg::TrainingWriter>);

fn closed() -> tg::Error {
    tg::Error::InvalidArgument("training writer closed".into())
}

#[pymethods]
impl PyTrainingWriter {
    #[new]
    #[pyo3(signature=(graph, root, revision, cancellation=None))]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        root: PathBuf,
        revision: &str,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<Self> {
        let cancel = token(cancellation);
        on_thread(py, || {
            let v = tg::TrainingRevision::from_json(revision)?;
            Ok(Self(Some(graph.inner.training_writer(&root, v, &cancel)?)))
        })
    }

    fn write_partition(
        &mut self,
        py: Python<'_>,
        revision: &str,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let batch = extract_partition(py, data)?;
        on_thread(py, || {
            let v = tg::TrainingRevision::from_json(revision)?;
            self.0.as_mut().ok_or_else(closed)?.write_arrow(&v, &batch)
        })
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<String> {
        on_thread(py, || self.0.take().ok_or_else(closed)?.finish()?.to_json())
    }

    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| drop(self.0.take()))
    }
}

#[pyclass(name = "NativeTrainingSnapshot", frozen)]
pub(super) struct PyTrainingSnapshot {
    snapshot: tg::TrainingSnapshot,
    graph: tg::Graph,
}

#[pymethods]
impl PyTrainingSnapshot {
    #[new]
    #[pyo3(signature=(graph, root, checkpoint, model_checkpoint, cancellation=None))]
    fn new(
        py: Python<'_>,
        graph: &PyGraph,
        root: PathBuf,
        checkpoint: &str,
        model_checkpoint: u64,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<Self> {
        let cancel = token(cancellation);
        on_thread(py, || {
            let receipt = tg::TrainingCheckpoint::from_json(checkpoint)?;
            let snapshot =
                graph
                    .inner
                    .restore_training(&root, &receipt, model_checkpoint, &cancel)?;
            Ok(Self {
                graph: graph.inner.clone(),
                snapshot,
            })
        })
    }

    #[staticmethod]
    #[pyo3(signature=(root, checkpoint, cancellation=None))]
    fn retire(
        py: Python<'_>,
        root: PathBuf,
        checkpoint: &str,
        cancellation: Option<&PyCancellationToken>,
    ) -> PyResult<()> {
        let cancel = token(cancellation);
        on_thread(py, || {
            tg::TrainingCheckpoint::from_json(checkpoint)?.retire(&root, &cancel)
        })
    }

    fn training_prefix(
        &self,
        py: Python<'_>,
        sampler: &PyNeighborSampler,
        seeds: Vec<u32>,
    ) -> PyResult<PyNeighborBatch> {
        on_thread(py, || {
            self.snapshot
                .training_prefix(&sampler.0, &seeds)
                .map(PyNeighborBatch::from)
        })
    }

    #[pyo3(signature=(out_dir, top_k, threshold_tau, tile_nodes, work_dir=None, engine=None, cancellation=None, neighbors="directed"))]
    fn build_cosine_knn(
        &self,
        py: Python<'_>,
        out_dir: PathBuf,
        top_k: usize,
        threshold_tau: f32,
        tile_nodes: usize,
        work_dir: Option<PathBuf>,
        engine: Option<&str>,
        cancellation: Option<&PyCancellationToken>,
        neighbors: &str,
    ) -> PyResult<PyGraph> {
        let engine = parse_py_engine(engine)?;
        let cancel = token(cancellation);
        let opts = super::features::options(
            top_k,
            threshold_tau,
            tile_nodes,
            Some(out_dir),
            work_dir,
            true,
            neighbors,
        )?;
        on_thread(py, || {
            let source = tg::TopKSource::FrozenEmbeddings {
                graph: &self.graph,
                snapshot: &self.snapshot,
            };
            let result = tg::ExecutionPlanner::default().build_top_k_stream(
                source,
                &opts,
                Some(engine),
                &cancel,
            )?;
            Ok(PyGraph {
                inner: result.graph,
            })
        })
    }
}
