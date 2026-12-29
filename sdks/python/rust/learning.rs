//! One view per Rust-owned column. A Python batch never retains the graph.
use super::{PyBufferView, PyGraph, on_thread, tg};
use pyo3::prelude::*;

#[pyclass(name = "NativeNeighborSampler", frozen)]
pub(super) struct PyNeighborSampler(pub tg::NeighborSampler);

#[pymethods]
impl PyNeighborSampler {
    fn excluding_edges(
        &self,
        py: Python<'_>,
        pairs: Vec<(u32, u32)>,
        exclude_reverse: bool,
    ) -> PyResult<Self> {
        on_thread(py, || {
            self.0.excluding_edges(&pairs, exclude_reverse).map(Self)
        })
    }

    fn sample(&self, py: Python<'_>, seeds: Vec<u32>, prefix: bool) -> PyResult<PyNeighborBatch> {
        on_thread(py, || {
            let b = if prefix {
                self.0.sample_prefix(&seeds)?
            } else {
                self.0.sample(&seeds)?
            };
            Ok(PyNeighborBatch::from(b))
        })
    }

    fn prefetch(
        &self,
        py: Python<'_>,
        seeds: Vec<u32>,
        batch_size: usize,
        depth: usize,
        limit_bytes: usize,
    ) -> PyResult<PyNeighborBatches> {
        on_thread(py, || {
            self.0
                .prefetch(seeds, batch_size, depth, limit_bytes)
                .map(|reader| PyNeighborBatches(std::sync::Mutex::new(reader)))
        })
    }
}

#[pyclass(name = "NativeNeighborBatches", frozen)]
pub(super) struct PyNeighborBatches(std::sync::Mutex<tg::NeighborBatches>);

impl PyNeighborBatches {
    fn reader(&self) -> tg::Result<std::sync::MutexGuard<'_, tg::NeighborBatches>> {
        self.0
            .lock()
            .map_err(|_| tg::Error::Runtime("neighbor reader lock poisoned".into()))
    }
}

#[pymethods]
impl PyNeighborBatches {
    fn next_batch(&self, py: Python<'_>) -> PyResult<Option<PyNeighborBatch>> {
        on_thread(py, || {
            self.reader()?
                .next()
                .transpose()
                .map(|b| b.map(PyNeighborBatch::from))
        })
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        on_thread(py, || self.reader()?.close().map(|_| ()))
    }
}

impl From<tg::NeighborBatch> for PyNeighborBatch {
    fn from(b: tg::NeighborBatch) -> Self {
        let payload_bytes = b.payload_bytes();
        let (features, labels, split, rows) = match b.rows {
            Some(rows) => {
                let rows = std::sync::Arc::new(rows);
                let (x, y, s) = PyBufferView::from_training(rows.clone());
                (Some(x), Some(y), Some(s), Some(rows))
            }
            None => (None, None, None, None),
        };
        Self {
            features,
            labels,
            split,
            rows,
            snapshot: b.snapshot,
            node_ids: PyBufferView::from_ids(b.node_ids),
            seed_positions: PyBufferView::from_ids(b.seed_positions),
            hop_indptr: PyBufferView::from_ids(b.hop_indptr),
            edge_index: PyBufferView::from_edge_index(b.edge_index),
            weights: PyBufferView::from_scores(b.weights),
            timestamps_ms: b.timestamps_ms.map(PyBufferView::from_ids),
            payload_bytes,
            peak_bytes: b.peak_bytes,
            chunk_reads: b.chunk_reads,
        }
    }
}

#[pyclass(name = "NativeNeighborBatch", frozen)]
pub(super) struct PyNeighborBatch {
    snapshot: tg::SampleSnapshot,
    rows: Option<std::sync::Arc<tg::SampledRows>>,
    #[pyo3(get)]
    features: Option<PyBufferView>,
    #[pyo3(get)]
    labels: Option<PyBufferView>,
    #[pyo3(get)]
    split: Option<PyBufferView>,
    #[pyo3(get)]
    node_ids: PyBufferView,
    #[pyo3(get)]
    seed_positions: PyBufferView,
    #[pyo3(get)]
    hop_indptr: PyBufferView,
    #[pyo3(get)]
    edge_index: PyBufferView,
    #[pyo3(get)]
    weights: PyBufferView,
    #[pyo3(get)]
    timestamps_ms: Option<PyBufferView>,
    #[pyo3(get)]
    payload_bytes: usize,
    #[pyo3(get)]
    peak_bytes: usize,
    #[pyo3(get)]
    chunk_reads: usize,
}

#[pymethods]
impl PyNeighborBatch {
    #[getter]
    fn training_checkpoint(&self) -> PyResult<Option<String>> {
        self.rows
            .as_ref()
            .and_then(|r| r.checkpoint())
            .map(tg::TrainingCheckpoint::to_json)
            .transpose()
            .map_err(super::to_py_err)
    }

    fn matches_graph(&self, graph: &PyGraph) -> PyResult<bool> {
        self.snapshot
            .matches_graph(&graph.inner)
            .map_err(super::to_py_err)
    }
}

use crate::batches::PyCancellationToken;
use crate::learning;
use crate::{InvalidArgumentError, batches};

impl crate::graph::PyGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn neighbor_sampler_impl(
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
}
