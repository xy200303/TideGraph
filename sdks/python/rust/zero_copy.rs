//! Zero-copy memory bridges across Python's Stable ABI (`abi3-py310`):
//! - **Apache Arrow PyCapsule Interface** (`__arrow_c_array__`, `__arrow_c_stream__`) for zero-copy
//!   interchange with `pyarrow`, `polars`, `duckdb`, `nanoarrow`, and `pandas >= 2.2`.
//! - **DLPack v0.8 (`dltensor` PyCapsule)** (`__dlpack__`, `__dlpack_device__`) for zero-copy
//!   tensor handoff to `torch.from_dlpack`, `numpy.from_dlpack`, `cupy`, `jax`, and PyTorch Geometric.
//! - **NumPy Array Interface v3** (`__array_interface__`) for zero-copy `numpy.asarray(view)` and
//!   `scipy.sparse.csr_array` construction without copying CSR buffers.

use std::any::Any;
use std::ffi::{CStr, c_void};
use std::panic::AssertUnwindSafe;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayData, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray, StructArray,
};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
use arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow_array::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_buffer::Buffer;
use arrow_buffer::alloc::Allocation;
use arrow_schema::{DataType, Field, Schema};
use pyo3::exceptions::{PyBufferError, PyNotImplementedError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyString, PyTuple};
use tidegraph::CsrGraph;

use crate::{InvalidArgumentError, TideGraphRuntimeError};

const DLPACK_CAPSULE_NAME: &CStr = c"dltensor";
const ARROW_SCHEMA_CAPSULE_NAME: &CStr = c"arrow_schema";
const ARROW_ARRAY_CAPSULE_NAME: &CStr = c"arrow_array";
const ARROW_STREAM_CAPSULE_NAME: &CStr = c"arrow_array_stream";

const K_DL_CPU: i32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferDType {
    UInt8,
    Int64,
    UInt32,
    Float32,
}

impl BufferDType {
    pub const fn name(self) -> &'static str {
        match self {
            Self::UInt8 => "uint8",
            Self::Int64 => "int64",
            Self::UInt32 => "uint32",
            Self::Float32 => "float32",
        }
    }

    pub const fn itemsize(self) -> usize {
        match self {
            Self::UInt8 => 1,
            Self::Int64 => 8,
            Self::UInt32 | Self::Float32 => 4,
        }
    }

    pub const fn numpy_typestr(self) -> &'static str {
        if cfg!(target_endian = "little") {
            match self {
                Self::Int64 => "<i8",
                Self::UInt8 => "|u1",
                Self::UInt32 => "<u4",
                Self::Float32 => "<f4",
            }
        } else {
            match self {
                Self::Int64 => ">i8",
                Self::UInt8 => "|u1",
                Self::UInt32 => ">u4",
                Self::Float32 => ">f4",
            }
        }
    }

    pub const fn dlpack_dtype(self) -> DLDataType {
        match self {
            Self::UInt8 => DLDataType {
                code: 1,
                bits: 8,
                lanes: 1,
            },
            Self::Int64 => DLDataType {
                code: 0, // kDLInt
                bits: 64,
                lanes: 1,
            },
            Self::UInt32 => DLDataType {
                code: 1, // kDLUInt
                bits: 32,
                lanes: 1,
            },
            Self::Float32 => DLDataType {
                code: 2, // kDLFloat
                bits: 32,
                lanes: 1,
            },
        }
    }

    pub fn arrow_data_type(self) -> DataType {
        match self {
            Self::UInt8 => DataType::UInt8,
            Self::Int64 => DataType::Int64,
            Self::UInt32 => DataType::UInt32,
            Self::Float32 => DataType::Float32,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

struct DlpackOwnerCtx {
    _keepalive: Arc<dyn Any + Send + Sync>,
    shape: Box<[i64]>,
    strides: Box<[i64]>,
}

unsafe extern "C" fn dlpack_managed_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    let boxed = unsafe { Box::from_raw(managed) };
    if !boxed.manager_ctx.is_null() {
        let _ = unsafe { Box::from_raw(boxed.manager_ctx as *mut DlpackOwnerCtx) };
    }
}

unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    let name_ptr = unsafe { ffi::PyCapsule_GetName(capsule) };
    if name_ptr.is_null() {
        return;
    }
    let name = unsafe { CStr::from_ptr(name_ptr) };
    // Consumers rename the capsule to "used_dltensor" upon taking ownership.
    if name == DLPACK_CAPSULE_NAME {
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, DLPACK_CAPSULE_NAME.as_ptr()) };
        if !ptr.is_null() {
            unsafe { dlpack_managed_deleter(ptr as *mut DLManagedTensor) };
        } else {
            unsafe { ffi::PyErr_Clear() };
        }
    }
}

unsafe extern "C" fn arrow_schema_capsule_destructor(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, ARROW_SCHEMA_CAPSULE_NAME.as_ptr()) };
    if !ptr.is_null() {
        let _ = unsafe { Box::from_raw(ptr as *mut FFI_ArrowSchema) };
    } else {
        unsafe { ffi::PyErr_Clear() };
    }
}

unsafe extern "C" fn arrow_array_capsule_destructor(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, ARROW_ARRAY_CAPSULE_NAME.as_ptr()) };
    if !ptr.is_null() {
        let _ = unsafe { Box::from_raw(ptr as *mut FFI_ArrowArray) };
    } else {
        unsafe { ffi::PyErr_Clear() };
    }
}

unsafe extern "C" fn arrow_stream_capsule_destructor(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, ARROW_STREAM_CAPSULE_NAME.as_ptr()) };
    if !ptr.is_null() {
        let _ = unsafe { Box::from_raw(ptr as *mut FFI_ArrowArrayStream) };
    } else {
        unsafe { ffi::PyErr_Clear() };
    }
}

fn new_capsule(
    py: Python<'_>,
    ptr: *mut c_void,
    name: &'static CStr,
    destructor: ffi::PyCapsule_Destructor,
) -> PyResult<PyObject> {
    let raw = unsafe { ffi::PyCapsule_New(ptr, name.as_ptr(), Some(destructor)) };
    let bound = unsafe { Bound::from_owned_ptr_or_err(py, raw)? };
    Ok(bound.unbind())
}

struct ArrowKeepAlive(#[allow(dead_code)] AssertUnwindSafe<Arc<dyn Any + Send + Sync>>);

fn get_capsule_ptr(
    py: Python<'_>,
    capsule: &Bound<'_, PyAny>,
    name: &'static CStr,
    label: &str,
) -> PyResult<*mut c_void> {
    let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule.as_ptr(), name.as_ptr()) };
    if ptr.is_null() {
        if let Some(err) = PyErr::take(py) {
            return Err(InvalidArgumentError::new_err(format!(
                "invalid {label} PyCapsule: {err}"
            )));
        }
        return Err(InvalidArgumentError::new_err(format!(
            "null pointer inside {label} PyCapsule"
        )));
    }
    Ok(ptr)
}

/// Read-only zero-copy buffer view pinning the underlying Rust `Arc<CsrGraph>` (or `Arc<Vec<T>>`)
/// and simultaneously implementing `__dlpack__`, `__array_interface__`, and `__arrow_c_array__`.
#[pyclass(name = "BufferView", frozen)]
#[derive(Clone)]
pub struct PyBufferView {
    keepalive: Arc<dyn Any + Send + Sync>,
    ptr: usize,
    shape: Vec<usize>,
    dtype: BufferDType,
}

impl PyBufferView {
    /// A score view owns only the returned column, never the graph or its scratch.
    pub fn from_scores(scores: tidegraph::ResultBuffer<f32>) -> Self {
        let ptr = scores.as_ptr() as usize;
        let shape = vec![scores.len()];
        Self {
            keepalive: Arc::new(scores),
            ptr,
            shape,
            dtype: BufferDType::Float32,
        }
    }

    pub fn from_ids(values: tidegraph::ResultBuffer<i64>) -> Self {
        Self {
            ptr: values.as_ptr() as usize,
            shape: vec![values.len()],
            dtype: BufferDType::Int64,
            keepalive: Arc::new(values),
        }
    }

    /// A tensor may outlive the Python batch. Keep the revision lock and
    /// training columns alive through every array and DLPack consumer.
    pub fn from_training(rows: Arc<tidegraph::SampledRows>) -> (Self, Self, Self) {
        let n = rows.labels.len();
        let features = Self {
            ptr: rows.features.as_ptr() as usize,
            shape: vec![n, rows.feature_width],
            dtype: BufferDType::Float32,
            keepalive: rows.clone(),
        };
        let labels = Self {
            ptr: rows.labels.as_ptr() as usize,
            shape: vec![n],
            dtype: BufferDType::Int64,
            keepalive: rows.clone(),
        };
        let split = Self {
            ptr: rows.split.as_ptr() as usize,
            shape: vec![n],
            dtype: BufferDType::UInt8,
            keepalive: rows,
        };
        (features, labels, split)
    }

    pub fn from_csr_triple(csr: Arc<CsrGraph>) -> (Self, Self, Self) {
        let indptr_ptr = csr.indptr.as_ptr() as usize;
        let indptr_len = csr.indptr.len();
        let indices_ptr = csr.indices.as_ptr() as usize;
        let indices_len = csr.indices.len();
        let weights_ptr = csr.weights.as_ptr() as usize;
        let weights_len = csr.weights.len();

        let owner: Arc<dyn Any + Send + Sync> = csr;
        (
            Self {
                keepalive: Arc::clone(&owner),
                ptr: indptr_ptr,
                shape: vec![indptr_len],
                dtype: BufferDType::Int64,
            },
            Self {
                keepalive: Arc::clone(&owner),
                ptr: indices_ptr,
                shape: vec![indices_len],
                dtype: BufferDType::UInt32,
            },
            Self {
                keepalive: owner,
                ptr: weights_ptr,
                shape: vec![weights_len],
                dtype: BufferDType::Float32,
            },
        )
    }

    pub fn from_csr_timestamps(csr: Arc<CsrGraph>) -> Option<Self> {
        let ts = csr.timestamps_ms.as_ref()?;
        let ptr = ts.as_ptr() as usize;
        let len = ts.len();
        let owner: Arc<dyn Any + Send + Sync> = csr;
        Some(Self {
            keepalive: owner,
            ptr,
            shape: vec![len],
            dtype: BufferDType::Int64,
        })
    }

    /// Keep the Rust output reservation alive through the last tensor consumer.
    pub fn from_edge_index(coo: tidegraph::ResultBuffer<i64>) -> Self {
        Self {
            ptr: coo.as_ptr() as usize,
            shape: vec![2, coo.len() / 2],
            dtype: BufferDType::Int64,
            keepalive: Arc::new(coo),
        }
    }

    fn total_elements(&self) -> usize {
        self.shape
            .iter()
            .copied()
            .fold(1_usize, |acc, d| acc.saturating_mul(d))
    }

    fn byte_len(&self) -> usize {
        self.total_elements().saturating_mul(self.dtype.itemsize())
    }
}

#[pymethods]
impl PyBufferView {
    fn __len__(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.name()
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.dtype.itemsize()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.byte_len()
    }

    #[getter]
    fn data_ptr(&self) -> usize {
        self.ptr
    }

    fn to_bytes(&self, py: Python<'_>) -> Py<PyBytes> {
        let len = self.byte_len();
        if len == 0 {
            return PyBytes::new(py, &[]).unbind();
        }
        let raw = unsafe { slice::from_raw_parts(self.ptr as *const u8, len) };
        PyBytes::new(py, raw).unbind()
    }

    /// NumPy `__array_interface__` v3 zero-copy read-only view (`np.asarray(view)`).
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("version", 3)?;
        dict.set_item("shape", PyTuple::new(py, &self.shape)?)?;
        dict.set_item("typestr", self.dtype.numpy_typestr())?;
        let ptr_for_numpy = if self.byte_len() == 0 && self.ptr == 0 {
            self.dtype.itemsize()
        } else {
            self.ptr
        };
        dict.set_item("data", (ptr_for_numpy, true))?;
        Ok(dict)
    }

    /// DLPack device descriptor `(kDLCPU=1, device_id=0)`.
    fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    /// DLPack v0.8 zero-copy tensor handoff (`torch.from_dlpack`, `np.from_dlpack`).
    #[pyo3(signature = (stream=None, *, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<&Bound<'_, PyAny>>,
        max_version: Option<&Bound<'_, PyAny>>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<PyObject> {
        let _ = (stream, max_version);
        if let Some(dev) = dl_device
            && dev != (K_DL_CPU, 0)
        {
            return Err(PyBufferError::new_err(format!(
                "CPU BufferView cannot export DLPack directly to device {dev:?}; expected (1, 0)"
            )));
        }

        let nbytes = self.byte_len();
        let (keepalive, data_ptr): (Arc<dyn Any + Send + Sync>, *mut c_void) = if copy == Some(true)
        {
            let mut cloned = vec![0_u8; nbytes];
            if nbytes > 0 {
                let src = unsafe { slice::from_raw_parts(self.ptr as *const u8, nbytes) };
                cloned.copy_from_slice(src);
            }
            let arc_bytes = Arc::new(cloned);
            let ptr = if nbytes == 0 {
                ptr::null_mut()
            } else {
                arc_bytes.as_ptr() as *mut c_void
            };
            (arc_bytes, ptr)
        } else {
            let ptr = if nbytes == 0 {
                ptr::null_mut()
            } else {
                self.ptr as *mut c_void
            };
            (Arc::clone(&self.keepalive), ptr)
        };

        let shape_i64: Box<[i64]> = self
            .shape
            .iter()
            .map(|&d| d as i64)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut strides_vec = vec![1_i64; shape_i64.len()];
        if shape_i64.len() >= 2 {
            for i in (0..shape_i64.len() - 1).rev() {
                strides_vec[i] = strides_vec[i + 1].saturating_mul(shape_i64[i + 1]);
            }
        }
        let strides_i64 = strides_vec.into_boxed_slice();

        let mut owner_ctx = Box::new(DlpackOwnerCtx {
            _keepalive: keepalive,
            shape: shape_i64,
            strides: strides_i64,
        });
        let shape_ptr = owner_ctx.shape.as_mut_ptr();
        let strides_ptr = owner_ctx.strides.as_mut_ptr();
        let ndim = owner_ctx.shape.len() as i32;
        let ctx_raw = Box::into_raw(owner_ctx) as *mut c_void;

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: data_ptr,
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim,
                dtype: self.dtype.dlpack_dtype(),
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx: ctx_raw,
            deleter: Some(dlpack_managed_deleter),
        });
        let managed_raw = Box::into_raw(managed) as *mut c_void;
        match new_capsule(
            py,
            managed_raw,
            DLPACK_CAPSULE_NAME,
            dlpack_capsule_destructor,
        ) {
            Ok(cap) => Ok(cap),
            Err(err) => {
                unsafe { dlpack_managed_deleter(managed_raw as *mut DLManagedTensor) };
                Err(err)
            }
        }
    }

    /// Apache Arrow PyCapsule Interface (`__arrow_c_array__`) zero-copy 1D array export.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyObject, PyObject)> {
        if self.shape.len() != 1 {
            return Err(InvalidArgumentError::new_err(
                "__arrow_c_array__ requires a 1D BufferView; use __dlpack__ or __array_interface__ for 2D views",
            ));
        }
        let own_dt = self.dtype.arrow_data_type();
        if let Some(req) = requested_schema
            && !req.is_none()
        {
            let schema_ptr =
                get_capsule_ptr(py, req, ARROW_SCHEMA_CAPSULE_NAME, "requested_schema")?;
            let schema_ref = unsafe { &*(schema_ptr as *const FFI_ArrowSchema) };
            let requested_dt = DataType::try_from(schema_ref)
                .map_err(|e| InvalidArgumentError::new_err(e.to_string()))?;
            if requested_dt != own_dt {
                return Err(PyNotImplementedError::new_err(format!(
                    "in-place cast from {own_dt:?} to {requested_dt:?} is delegated to the consumer"
                )));
            }
        }

        let len = self.shape[0];
        let byte_len = self.byte_len();
        let buffer = if byte_len == 0 {
            Buffer::from(&[])
        } else {
            let non_null = NonNull::new(self.ptr as *mut u8).ok_or_else(|| {
                InvalidArgumentError::new_err("null pointer in non-empty BufferView")
            })?;
            let alloc: Arc<dyn Allocation> = Arc::new(ArrowKeepAlive(AssertUnwindSafe(
                Arc::clone(&self.keepalive),
            )));
            unsafe { Buffer::from_custom_allocation(non_null, byte_len, alloc) }
        };
        let array_data = ArrayData::try_new(own_dt, len, None, 0, vec![buffer], vec![])
            .map_err(|e| TideGraphRuntimeError::new_err(e.to_string()))?;
        export_array_data_to_capsules(py, &array_data)
    }
}

fn export_array_data_to_capsules(
    py: Python<'_>,
    array_data: &ArrayData,
) -> PyResult<(PyObject, PyObject)> {
    let (ffi_array, ffi_schema) =
        to_ffi(array_data).map_err(|e| TideGraphRuntimeError::new_err(e.to_string()))?;
    let schema_raw = Box::into_raw(Box::new(ffi_schema)) as *mut c_void;
    let schema_cap = match new_capsule(
        py,
        schema_raw,
        ARROW_SCHEMA_CAPSULE_NAME,
        arrow_schema_capsule_destructor,
    ) {
        Ok(c) => c,
        Err(err) => {
            let _ = unsafe { Box::from_raw(schema_raw as *mut FFI_ArrowSchema) };
            return Err(err);
        }
    };
    let array_raw = Box::into_raw(Box::new(ffi_array)) as *mut c_void;
    let array_cap = match new_capsule(
        py,
        array_raw,
        ARROW_ARRAY_CAPSULE_NAME,
        arrow_array_capsule_destructor,
    ) {
        Ok(c) => c,
        Err(err) => {
            let _ = unsafe { Box::from_raw(array_raw as *mut FFI_ArrowArray) };
            return Err(err);
        }
    };
    Ok((schema_cap, array_cap))
}

/// Zero-copy Apache Arrow `RecordBatch` view implementing both `__arrow_c_array__` and
/// `__arrow_c_stream__` for `pyarrow`, `polars`, and `duckdb`.
#[pyclass(name = "ArrowRecordBatchView", frozen)]
#[derive(Clone)]
pub struct PyArrowRecordBatchView {
    pub(crate) batch: RecordBatch,
}

impl PyArrowRecordBatchView {
    pub fn new(batch: RecordBatch) -> Self {
        Self { batch }
    }
}

#[pymethods]
impl PyArrowRecordBatchView {
    #[getter]
    fn num_rows(&self) -> usize {
        self.batch.num_rows()
    }

    #[getter]
    fn num_columns(&self) -> usize {
        self.batch.num_columns()
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyObject, PyObject)> {
        if let Some(req) = requested_schema
            && !req.is_none()
        {
            return Err(PyNotImplementedError::new_err(
                "requested_schema casting on RecordBatch is delegated to the consumer",
            ));
        }
        let struct_arr = StructArray::from(self.batch.clone());
        export_array_data_to_capsules(py, &struct_arr.into_data())
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        if let Some(req) = requested_schema
            && !req.is_none()
        {
            return Err(PyNotImplementedError::new_err(
                "requested_schema casting on RecordBatch stream is delegated to the consumer",
            ));
        }
        let schema = self.batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(self.batch.clone())], schema);
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        let stream_raw = Box::into_raw(Box::new(stream)) as *mut c_void;
        match new_capsule(
            py,
            stream_raw,
            ARROW_STREAM_CAPSULE_NAME,
            arrow_stream_capsule_destructor,
        ) {
            Ok(c) => Ok(c),
            Err(err) => {
                let _ = unsafe { Box::from_raw(stream_raw as *mut FFI_ArrowArrayStream) };
                Err(err)
            }
        }
    }
}

fn extract_struct_array(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<StructArray> {
    let pair = data.call_method0("__arrow_c_array__")?;
    let (schema_cap, array_cap): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
    let schema_ptr = get_capsule_ptr(py, &schema_cap, ARROW_SCHEMA_CAPSULE_NAME, "arrow_schema")?
        as *mut FFI_ArrowSchema;
    let array_ptr = get_capsule_ptr(py, &array_cap, ARROW_ARRAY_CAPSULE_NAME, "arrow_array")?
        as *mut FFI_ArrowArray;
    let owned_schema = unsafe { ptr::replace(schema_ptr, FFI_ArrowSchema::empty()) };
    let owned_array = unsafe { ptr::replace(array_ptr, FFI_ArrowArray::empty()) };
    let array_data = unsafe { from_ffi(owned_array, &owned_schema) }
        .map_err(|e| InvalidArgumentError::new_err(format!("Arrow C array error: {e}")))?;
    if !matches!(array_data.data_type(), DataType::Struct(_)) {
        return Err(InvalidArgumentError::new_err(format!(
            "expected tabular Struct Arrow array (e.g. RecordBatch), got {:?}",
            array_data.data_type()
        )));
    }
    let struct_arr = StructArray::from(array_data);
    Ok(struct_arr)
}

/// Reject unbounded streams and null parent records before converting to a batch.
pub fn extract_partition(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<RecordBatch> {
    if let Ok(view) = data.downcast::<PyArrowRecordBatchView>() {
        return Ok(view.get().batch.clone());
    }
    if !data.hasattr("__arrow_c_array__")? {
        return Err(InvalidArgumentError::new_err(
            "expected one Arrow RecordBatch",
        ));
    }
    let array = extract_struct_array(py, data)?;
    if arrow_array::Array::null_count(&array) != 0 {
        return Err(InvalidArgumentError::new_err("null training record"));
    }
    Ok(RecordBatch::from(&array))
}

/// Keep borrowed Arrow pages charged until their consumer releases them.
pub fn extract_arrow_batches(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
) -> PyResult<tidegraph::ArrowPages> {
    extract_arrow_pages(py, data, &tidegraph::CancellationToken::default())
}

/// Pull under the GIL, then let TG process the page before requesting another.
pub(super) fn fold_arrow_stream<T: Send>(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cancel: &tidegraph::CancellationToken,
    mut state: T,
    mut feed: impl FnMut(T, RecordBatch) -> tidegraph::Result<T> + Send,
) -> PyResult<T> {
    cancel.check().map_err(crate::to_py_err)?;
    let cap = data.call_method0("__arrow_c_stream__")?;
    let ptr = get_capsule_ptr(py, &cap, ARROW_STREAM_CAPSULE_NAME, "arrow_array_stream")?
        as *mut FFI_ArrowArrayStream;
    // Transfer the stream exactly once, leaving an empty capsule for Python.
    let owned = unsafe { ptr::replace(ptr, FFI_ArrowArrayStream::empty()) };
    let mut reader = ArrowArrayStreamReader::try_new(owned)
        .map_err(|e| InvalidArgumentError::new_err(format!("Arrow stream error: {e}")))?;
    let mut seen = false;
    loop {
        py.check_signals()?;
        cancel.check().map_err(crate::to_py_err)?;
        let item = reader.next();
        let eof = item.is_none();
        let batch = match item {
            Some(item) => item.map_err(|e| {
                InvalidArgumentError::new_err(format!("Arrow stream batch error: {e}"))
            })?,
            None if !seen => RecordBatch::new_empty(reader.schema()),
            None => break,
        };
        state = crate::on_thread(py, || feed(state, batch))?;
        if eof {
            break;
        }
        seen = true;
    }
    Ok(state)
}

pub(super) fn extract_arrow_pages(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cancel: &tidegraph::CancellationToken,
) -> PyResult<tidegraph::ArrowPages> {
    cancel.check().map_err(crate::to_py_err)?;
    let mut pages = tidegraph::ArrowPages::new(None, usize::MAX).map_err(crate::to_py_err)?;
    if let Ok(view) = data.downcast::<PyArrowRecordBatchView>() {
        pages
            .push(view.get().batch.clone())
            .map_err(crate::to_py_err)?;
        return Ok(pages);
    }

    if data.hasattr("__arrow_c_stream__")? {
        return fold_arrow_stream(py, data, cancel, pages, |mut pages, batch| {
            pages.push(batch)?;
            Ok(pages)
        });
    }

    if data.hasattr("__arrow_c_array__")? {
        let struct_arr = extract_struct_array(py, data)?;
        let batch = RecordBatch::from(&struct_arr);
        pages.push(batch).map_err(crate::to_py_err)?;
        return Ok(pages);
    }

    if let Ok(dict) = data.downcast::<PyDict>() {
        pages
            .push(py_dict_to_record_batch(dict)?)
            .map_err(crate::to_py_err)?;
        return Ok(pages);
    }

    Err(InvalidArgumentError::new_err(
        "expected an Arrow-compatible table/batch implementing `__arrow_c_stream__` or `__arrow_c_array__` \
         (pyarrow.Table, RecordBatch, polars.DataFrame, duckdb relation, pandas.DataFrame) or a column dict",
    ))
}

fn py_dict_to_record_batch(dict: &Bound<'_, PyDict>) -> PyResult<RecordBatch> {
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
