//! Thin PyO3 native extension binding the `tidegraph` facade to Python (`import tidegraph as tg`).
#![allow(clippy::too_many_arguments, linker_messages)]

mod analytics;
mod batches;
mod build;
mod engine;
mod error;
mod features;
mod graph;
mod import_source;
mod io;
mod learning;
mod plugin_bridge;
mod rules;
mod statistics;
mod training;
mod zero_copy;

use batches::PyCancellationToken;
use build::{
    PyImplicitGraph, py_encode_features_slice, py_load_features_csv, py_load_features_parquet,
    py_load_vectors, py_load_vectors_pg,
};
pub(crate) use engine::parse_py_engine;
use engine::{py_pop_scoped_engine, py_push_scoped_engine, py_reset_engine, py_set_engine};
pub(crate) use error::{
    BackendUnavailableError, BackendUnsupportedError, BudgetExceededError, InvalidArgumentError,
    IoError, TideGraphError, TideGraphRuntimeError, on_thread, to_py_err,
};
use features::{PyFeatureSet, PyVectorSet};
pub(crate) use graph::PyGraph;
use io::{
    PyMetaStore, py_decode_roaring, py_encode_roaring, py_has_object_store_backend,
    py_has_postgres_backend, py_has_redb_backend, py_import_csr, py_import_edges,
    py_import_edges_bytes, py_import_graphar_uri, py_import_temporal_edges, py_import_typed_edges,
};
use plugin_bridge::{
    PyClusterHandle, PyWorkerServer, py_connect_cluster, py_current_engine, py_list_backends_json,
    py_register_backend, py_register_inproc_cluster, py_serve_worker_blocking, py_start_worker,
    py_unregister_backend,
};
use pyo3::prelude::*;
use rules::py_build_from_kernel;
pub(crate) use std::path::PathBuf;
pub(crate) use tidegraph::{self as tg, CsvEdgeOpts, Engine, Error};
use zero_copy::{PyArrowRecordBatchView, PyBufferView};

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
