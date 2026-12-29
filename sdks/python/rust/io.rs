//! Memory/URI topology imports, Arrow property/view bridges, exports, HTML layout, and `PyMetaStore`.
#![allow(unused_imports)]

use crate::batches::PyCancellationToken;
use crate::engine::parse_py_engine;
use crate::error::{
    BackendUnavailableError, BackendUnsupportedError, BudgetExceededError, InvalidArgumentError,
    IoError, TideGraphError, TideGraphRuntimeError, on_thread, to_py_err,
};
use crate::features::{PyFeatureSet, PyVectorSet};
use crate::graph::PyGraph;
use crate::rules::extract_node_feature_table;
use crate::zero_copy::{BufferDType, PyArrowRecordBatchView, PyBufferView, extract_arrow_batches};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow_array::RecordBatch;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyString};
use std::path::PathBuf;
use std::slice;
use std::sync::Arc;
use tidegraph::{
    self as tg, CsvEdgeOpts, EdgeKernelSpec, Engine, Error, FeatureLoadOpts, Graph,
    ImplicitFeatureMap, ImplicitGraph, LocalMetaStore, NodeFeatureTable, PropagateSpec,
    QualityObjective, VizOpts,
};

/// Decode a little-endian `bytes`/`bytearray` payload into `f32` values.
///
/// The wheel is built for the 3.10 limited API, which has no buffer-protocol entry point, so bulk
/// data crosses as raw bytes: `numpy.asarray(x, dtype='<f4').tobytes()` and `array.array('f')`
/// both fit, and one Python call replaces per-element conversion.
pub(crate) fn f32_payload(value: &Bound<'_, PyAny>, argument: &str) -> PyResult<Vec<f32>> {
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
pub(crate) fn u32_payload(value: &Bound<'_, PyAny>, argument: &str) -> PyResult<Vec<u32>> {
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

pub(crate) fn py_dict_to_record_batch(dict: &Bound<'_, PyDict>) -> PyResult<RecordBatch> {
    let mut fields = Vec::with_capacity(dict.len());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(dict.len());
    let mut expected_len: Option<usize> = None;

    for (k_obj, v_obj) in dict.iter() {
        let col_name: String = k_obj.extract()?;
        let items: Vec<Bound<'_, PyAny>> = v_obj.extract()?;
        if let Some(len) = expected_len {
            if items.len() != len {
                return Err(InvalidArgumentError::new_err(format!(
                    "column `{col_name}` length ({}) does not match table length ({len})",
                    items.len()
                )));
            }
        } else {
            expected_len = Some(items.len());
        }

        let first_non_null = items.iter().find(|v| !v.is_none());
        if let Some(sample) = first_non_null {
            if sample.is_instance_of::<PyBool>() {
                let vals: Vec<Option<bool>> = items
                    .iter()
                    .map(|v| v.extract::<Option<bool>>())
                    .collect::<PyResult<_>>()?;
                fields.push(Field::new(&col_name, DataType::Boolean, true));
                columns.push(Arc::new(BooleanArray::from(vals)));
            } else if sample.is_instance_of::<PyInt>() {
                let any_float = items
                    .iter()
                    .any(|v| !v.is_none() && v.is_instance_of::<PyFloat>());
                if any_float {
                    let vals: Vec<Option<f64>> = items
                        .iter()
                        .map(|v| v.extract::<Option<f64>>())
                        .collect::<PyResult<_>>()?;
                    fields.push(Field::new(&col_name, DataType::Float64, true));
                    columns.push(Arc::new(Float64Array::from(vals)));
                } else {
                    let vals: Vec<Option<i64>> = items
                        .iter()
                        .map(|v| v.extract::<Option<i64>>())
                        .collect::<PyResult<_>>()?;
                    fields.push(Field::new(&col_name, DataType::Int64, true));
                    columns.push(Arc::new(Int64Array::from(vals)));
                }
            } else if sample.is_instance_of::<PyFloat>() {
                let vals: Vec<Option<f64>> = items
                    .iter()
                    .map(|v| v.extract::<Option<f64>>())
                    .collect::<PyResult<_>>()?;
                fields.push(Field::new(&col_name, DataType::Float64, true));
                columns.push(Arc::new(Float64Array::from(vals)));
            } else if sample.is_instance_of::<PyString>() {
                let vals: Vec<Option<String>> = items
                    .iter()
                    .map(|v| v.extract::<Option<String>>())
                    .collect::<PyResult<_>>()?;
                fields.push(Field::new(&col_name, DataType::Utf8, true));
                columns.push(Arc::new(StringArray::from(vals)));
            } else {
                return Err(InvalidArgumentError::new_err(format!(
                    "unsupported Python value type in column `{col_name}`"
                )));
            }
        } else {
            let vals: Vec<Option<&str>> = vec![None; items.len()];
            fields.push(Field::new(&col_name, DataType::Utf8, true));
            columns.push(Arc::new(StringArray::from(vals)));
        }
    }

    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|e| InvalidArgumentError::new_err(format!("Arrow RecordBatch error: {e}")))
}

/// Try reading a contiguous 1D/ND NumPy `__array_interface__` buffer without copying via Python lists.
pub fn try_extract_array_interface_f32(value: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f32>>> {
    let Ok(iface_any) = value.getattr("__array_interface__") else {
        return Ok(None);
    };
    let Ok(iface) = iface_any.downcast::<PyDict>() else {
        return Ok(None);
    };
    if let Some(strides) = iface.get_item("strides")?
        && !strides.is_none()
    {
        return Ok(None);
    }
    let Some(typestr_obj) = iface.get_item("typestr")? else {
        return Ok(None);
    };
    let typestr: String = typestr_obj.extract()?;
    if typestr != BufferDType::Float32.numpy_typestr() {
        return Ok(None);
    }
    let Some(shape_obj) = iface.get_item("shape")? else {
        return Ok(None);
    };
    let shape: Vec<usize> = shape_obj.extract()?;
    let count = shape
        .iter()
        .copied()
        .fold(1_usize, |acc, d| acc.saturating_mul(d));
    if count == 0 {
        return Ok(Some(Vec::new()));
    }
    let Some(data_obj) = iface.get_item("data")? else {
        return Ok(None);
    };
    let (ptr_usize, _ro): (usize, bool) = data_obj.extract()?;
    if ptr_usize == 0 {
        return Ok(None);
    }
    let slice = unsafe { slice::from_raw_parts(ptr_usize as *const f32, count) };
    Ok(Some(slice.to_vec()))
}

/// Try reading a contiguous 1D NumPy `__array_interface__` `u32` buffer directly.
pub fn try_extract_array_interface_u32(value: &Bound<'_, PyAny>) -> PyResult<Option<Vec<u32>>> {
    let Ok(iface_any) = value.getattr("__array_interface__") else {
        return Ok(None);
    };
    let Ok(iface) = iface_any.downcast::<PyDict>() else {
        return Ok(None);
    };
    if let Some(strides) = iface.get_item("strides")?
        && !strides.is_none()
    {
        return Ok(None);
    }
    let Some(typestr_obj) = iface.get_item("typestr")? else {
        return Ok(None);
    };
    let typestr: String = typestr_obj.extract()?;
    if typestr != BufferDType::UInt32.numpy_typestr() {
        return Ok(None);
    }
    let Some(shape_obj) = iface.get_item("shape")? else {
        return Ok(None);
    };
    let shape: Vec<usize> = shape_obj.extract()?;
    let count = shape
        .iter()
        .copied()
        .fold(1_usize, |acc, d| acc.saturating_mul(d));
    if count == 0 {
        return Ok(Some(Vec::new()));
    }
    let Some(data_obj) = iface.get_item("data")? else {
        return Ok(None);
    };
    let (ptr_usize, _ro): (usize, bool) = data_obj.extract()?;
    if ptr_usize == 0 {
        return Ok(None);
    }
    let slice = unsafe { slice::from_raw_parts(ptr_usize as *const u32, count) };
    Ok(Some(slice.to_vec()))
}

#[pyfunction]
#[pyo3(signature = (edges, directed=false, num_nodes=None))]
pub fn py_import_edges(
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
pub fn py_import_temporal_edges(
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
pub fn py_import_csr(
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

/// Build a graph from raw little-endian `u32`/`f32` payloads instead of a Python tuple list.
#[pyfunction]
#[pyo3(signature = (src, dst, weights=None, directed=false, num_nodes=None))]
pub fn py_import_edges_bytes(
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

#[pyfunction]
pub fn py_has_postgres_backend() -> bool {
    tg::has_postgres_backend()
}

#[pyfunction]
pub fn py_has_redb_backend() -> bool {
    tg::has_redb_backend()
}

#[pyfunction]
pub fn py_has_object_store_backend() -> bool {
    tg::has_object_store_backend()
}

#[pyfunction]
pub fn py_import_graphar_uri(py: Python<'_>, uri: &str) -> PyResult<PyGraph> {
    let uri_s = uri.to_string();
    on_thread(py, move || {
        let g = tg::import_graphar_uri(&uri_s)?;
        Ok(PyGraph { inner: g })
    })
}

#[pyfunction]
#[pyo3(signature = (edges, directed=false, num_nodes=None, node_types=None))]
pub fn py_import_typed_edges(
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
pub fn py_encode_roaring<'py>(py: Python<'py>, nodes: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
    let encoded = tg::encode_roaring(&nodes).map_err(to_py_err)?;
    Ok(PyBytes::new(py, &encoded))
}

#[pyfunction]
pub fn py_decode_roaring(py: Python<'_>, roaring_bytes: &[u8]) -> PyResult<Vec<u32>> {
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

impl PyGraph {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn csr_arrays_impl(
        &self,
        py: Python<'_>,
    ) -> PyResult<(Vec<i64>, Vec<u32>, Vec<f32>)> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            let csr = inner.as_csr()?;
            Ok((csr.indptr.clone(), csr.indices.clone(), csr.weights.clone()))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn csr_buffers_impl(
        &self,
        py: Python<'_>,
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)> {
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn node_names_impl(&self, py: Python<'_>) -> PyResult<Option<Vec<String>>> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.load_node_names())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn csr_views_impl(
        &self,
        py: Python<'_>,
    ) -> PyResult<(PyBufferView, PyBufferView, PyBufferView)> {
        let inner = self.inner.clone();
        let csr = on_thread(py, move || inner.shared_csr())?;
        Ok(PyBufferView::from_csr_triple(csr))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn timestamps_view_impl(&self, py: Python<'_>) -> PyResult<Option<PyBufferView>> {
        let inner = self.inner.clone();
        let csr = on_thread(py, move || inner.shared_csr())?;
        Ok(PyBufferView::from_csr_timestamps(csr))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn host_memory_usage_impl(&self, py: Python<'_>) -> PyResult<(usize, usize, usize)> {
        on_thread(py, || {
            let usage = self
                .inner
                .view()?
                .resource_budget()
                .usage(tg::Resource::Host)?;
            Ok((usage.reserved_bytes, usage.resident_bytes, usage.peak_bytes))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn edge_index_view_impl(&self, py: Python<'_>) -> PyResult<PyBufferView> {
        on_thread(py, || {
            self.inner
                .as_csr()?
                .edge_index_i64()
                .map(PyBufferView::from_edge_index)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pyg_views_impl(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_node_properties_impl(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_edge_properties_impl(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn node_properties_impl(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<PyArrowRecordBatchView>> {
        let inner = self.inner.clone();
        let opt = on_thread(py, move || Ok(inner.node_properties()?.cloned()))?;
        Ok(opt.map(PyArrowRecordBatchView::new))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn edge_properties_impl(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<PyArrowRecordBatchView>> {
        let inner = self.inner.clone();
        let opt = on_thread(py, move || Ok(inner.edge_properties()?.cloned()))?;
        Ok(opt.map(PyArrowRecordBatchView::new))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_graphar_impl(
        &self,
        py: Python<'_>,
        root_dir: &str,
        chunk_nodes: usize,
    ) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.export_graphar(&PathBuf::from(root_dir), chunk_nodes)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_ipc_impl(&self, py: Python<'_>, ipc_path: &str) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || inner.export_ipc(&PathBuf::from(ipc_path)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_csv_impl(
        &self,
        py: Python<'_>,
        csv_path: &str,
        max_edges: usize,
    ) -> PyResult<()> {
        let inner = self.inner.clone();
        on_thread(py, move || {
            inner.export_csv(&PathBuf::from(csv_path), max_edges)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_pg_impl(&self, py: Python<'_>, dsn: &str, table: &str) -> PyResult<usize> {
        let inner = self.inner.clone();
        let dsn_s = dsn.to_string();
        let table_s = table.to_string();
        on_thread(py, move || inner.export_pg(&dsn_s, &table_s))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_node_scores_pg_impl(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_node_labels_pg_impl(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layout_forceatlas2_impl(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn to_html_impl(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_html_impl(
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
}
