//! Hand off fixed-width vectors without exposing Rust's allocation layout.
//! Prepare *all* fallible owners before writing any output or scalar.
use arrow::{
    array::{Array, Float32Array, UInt8Array, UInt32Array, UInt64Array},
    ffi::{FFI_ArrowArray, FFI_ArrowSchema, to_ffi},
};
use std::sync::Arc;
use tg_core::{ResourceBudget, Result, ResultBuffer};

pub(crate) struct Column(FFI_ArrowArray, FFI_ArrowSchema);

impl Column {
    /// SAFETY: slots are writable, distinct, empty and valid for this call.
    pub(crate) unsafe fn publish(self, array: *mut FFI_ArrowArray, schema: *mut FFI_ArrowSchema) {
        unsafe {
            array.write(self.0);
            schema.write(self.1);
        }
    }

    pub(crate) fn into_pair(self) -> (FFI_ArrowArray, FFI_ArrowSchema) {
        (self.0, self.1)
    }
}

pub(crate) trait IntoColumn {
    type Values: Array;
    fn into_array(self) -> Self::Values;
    fn into_column(self) -> Result<Column>
    where
        Self: Sized,
    {
        let (array, schema) = to_ffi(&self.into_array().into_data())?;
        Ok(Column(array, schema))
    }
}

macro_rules! numeric_column {
    ($native:ty, $array:ty) => {
        impl IntoColumn for ResultBuffer<$native> {
            type Values = $array;
            fn into_array(self) -> Self::Values {
                self.into_arrow()
            }
        }
    };
}

numeric_column!(f32, Float32Array);
numeric_column!(u32, UInt32Array);
numeric_column!(u64, UInt64Array);
numeric_column!(u8, UInt8Array);

pub(crate) fn weighted_edges(
    budget: &Arc<ResourceBudget>,
    edges: Vec<(u32, u32, f32)>,
) -> Result<(Column, Column, Column)> {
    let mut src = budget.allocate_output(edges.len())?;
    let mut dst = budget.allocate_output(edges.len())?;
    let mut weights = budget.allocate_output(edges.len())?;
    for (i, (s, d, w)) in edges.into_iter().enumerate() {
        src[i] = s;
        dst[i] = d;
        weights[i] = w;
    }
    Ok((
        src.into_column()?,
        dst.into_column()?,
        weights.into_column()?,
    ))
}

/// A Vec-returning kernel has already transferred ownership to its caller.
/// Account its actual capacity for the duration of the external borrow.
/// Producers returning ResultBuffer transfer their existing grant directly.
pub(crate) fn retain<T: Copy>(budget: &Arc<ResourceBudget>, values: Vec<T>) -> Result<Column>
where
    ResultBuffer<T>: IntoColumn,
{
    budget
        .reserve_output::<T>(values.capacity())?
        .into_buffer(values)?
        .into_column()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TgGraph, TgStatus, tg_graph_neighbors};
    use arrow::ffi::from_ffi;
    use tg_core::{CsrGraph, Resource::Host};

    #[test]
    fn partial_admission_publishes_nothing_and_retry_pins_each_column() -> Result<()> {
        let budget = ResourceBudget::new("ffi-neighbors", [(Host, 1 << 20)]);
        let csr = CsrGraph::from_edges(Some(3), &[(0, 1, 1.), (0, 2, 2.)], true)?;
        let bytes = csr.estimated_heap_bytes();
        let graph = TgGraph {
            inner: tg_runtime::Graph::from_csr(
                csr.retain_import_quota(budget.reserve(&[(Host, bytes)])?)?,
            ),
        };
        let mut ids = FFI_ArrowArray::empty();
        let mut ids_schema = FFI_ArrowSchema::empty();
        let mut weights = FFI_ArrowArray::empty();
        let mut weights_schema = FFI_ArrowSchema::empty();
        let capacity = |bytes: usize| Some((5 * bytes).div_ceil(4));
        budget.set_limit(Host, capacity(bytes + 15))?;
        let status = unsafe {
            tg_graph_neighbors(
                &graph,
                0,
                &mut ids,
                &mut ids_schema,
                &mut weights,
                &mut weights_schema,
            )
        };
        assert_eq!(status, TgStatus::BudgetExceeded);
        assert!(ids.is_released() && weights.is_released());
        assert_eq!(budget.usage(Host)?.reserved_bytes, bytes);
        assert_eq!(budget.usage(Host)?.peak_bytes, bytes + 8);
        budget.set_limit(Host, capacity(bytes + 16))?;
        let status = unsafe {
            tg_graph_neighbors(
                &graph,
                0,
                &mut ids,
                &mut ids_schema,
                &mut weights,
                &mut weights_schema,
            )
        };
        assert_eq!(status, TgStatus::Ok);
        drop(graph);
        assert_eq!(budget.usage(Host)?.resident_bytes, 16);
        let ids = UInt32Array::from(unsafe { from_ffi(ids, &ids_schema) }?);
        let weights = Float32Array::from(unsafe { from_ffi(weights, &weights_schema) }?);
        drop((ids_schema, weights_schema));
        assert_eq!(ids.values().as_ref(), &[1, 2]);
        drop(ids);
        assert_eq!(budget.usage(Host)?.resident_bytes, 8);
        assert_eq!(weights.values().as_ref(), &[1., 2.]);
        drop(weights);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        Ok(())
    }
}
