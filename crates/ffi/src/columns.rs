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

    #[test]
    fn k_core_and_lpa_ffi_transfer_grant_across_drop_orders_and_failures() -> Result<()> {
        use crate::{TgEngine, tg_graph_k_core, tg_graph_lpa};

        let n = 64usize;
        let edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();
        let csr = CsrGraph::from_edges(Some(n), &edges, false)?;
        let base = csr.estimated_heap_bytes();
        let col_bytes = n * size_of::<u32>();
        // Undirected KCoreCsr currently reserves `(4*n + min(n-1, edges) + 1) * 4` bytes,
        // and transfers `4*n` directly to FFI without any extra `columns::retain` reservation.
        let kcore_ws = (4 * n + (n - 1) + 1) * size_of::<u32>();
        let capacity = |bytes: usize| Some((5 * bytes).div_ceil(4));

        // 1. Null-pointer and budget failures publish nothing and leave zero leaked quota.
        let budget = ResourceBudget::new("ffi-community", [(Host, 1 << 20)]);
        let graph = TgGraph {
            inner: tg_runtime::Graph::from_csr(
                csr.clone()
                    .retain_import_quota(budget.reserve(&[(Host, base)])?)?,
            ),
        };
        let mut cores_ffi = FFI_ArrowArray::empty();
        let mut cores_schema = FFI_ArrowSchema::empty();
        assert_eq!(
            unsafe {
                tg_graph_k_core(
                    &graph,
                    TgEngine::Cpu,
                    std::ptr::null_mut(),
                    &mut cores_schema,
                )
            },
            TgStatus::InvalidArgument
        );
        budget.set_limit(Host, capacity(base + kcore_ws - 1))?;
        assert_eq!(
            unsafe { tg_graph_k_core(&graph, TgEngine::Cpu, &mut cores_ffi, &mut cores_schema) },
            TgStatus::BudgetExceeded
        );
        assert!(cores_ffi.is_released());
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);

        let mut lpa_ffi = FFI_ArrowArray::empty();
        let mut lpa_schema = FFI_ArrowSchema::empty();
        let mut num_comms = 999usize;
        budget.set_limit(Host, capacity(base + col_bytes - 1))?;
        assert_eq!(
            unsafe {
                tg_graph_lpa(
                    &graph,
                    3,
                    TgEngine::Cpu,
                    &mut lpa_ffi,
                    &mut lpa_schema,
                    &mut num_comms,
                )
            },
            TgStatus::BudgetExceeded
        );
        assert!(lpa_ffi.is_released());
        assert_eq!(num_comms, 999);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);

        // 2. Exact K-core workspace budget admits FFI delivery with zero re-reservation,
        // and releasing the Arrow array before dropping the graph returns to `base`.
        budget.set_limit(Host, capacity(base + kcore_ws))?;
        assert_eq!(
            unsafe { tg_graph_k_core(&graph, TgEngine::Cpu, &mut cores_ffi, &mut cores_schema) },
            TgStatus::Ok
        );
        assert_eq!(budget.usage(Host)?.peak_bytes, base + kcore_ws);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base + col_bytes);
        drop((cores_ffi, cores_schema));
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);

        // 3. Export both K-core and LPA, drop `TgGraph` FIRST, slice one Arrow array,
        // and verify quota is retained until the very last Arrow consumer drops.
        budget.set_limit(Host, capacity(base + 64 * 1024))?;
        let mut cores_ffi = FFI_ArrowArray::empty();
        let mut cores_schema = FFI_ArrowSchema::empty();
        let mut lpa_ffi = FFI_ArrowArray::empty();
        let mut lpa_schema = FFI_ArrowSchema::empty();
        let mut num_comms = 0usize;
        assert_eq!(
            unsafe { tg_graph_k_core(&graph, TgEngine::Cpu, &mut cores_ffi, &mut cores_schema) },
            TgStatus::Ok
        );
        assert_eq!(
            unsafe {
                tg_graph_lpa(
                    &graph,
                    3,
                    TgEngine::Cpu,
                    &mut lpa_ffi,
                    &mut lpa_schema,
                    &mut num_comms,
                )
            },
            TgStatus::Ok
        );
        assert!(num_comms >= 1);
        drop(graph);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 2 * col_bytes);

        let cores_arr = UInt32Array::from(unsafe { from_ffi(cores_ffi, &cores_schema) }?);
        let lpa_arr = UInt32Array::from(unsafe { from_ffi(lpa_ffi, &lpa_schema) }?);
        drop((cores_schema, lpa_schema));
        assert!(cores_arr.values().iter().all(|&c| c == 1));
        let cores_slice = cores_arr.slice(8, 16);
        drop(cores_arr);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 2 * col_bytes);
        drop(lpa_arr);
        assert_eq!(budget.usage(Host)?.reserved_bytes, col_bytes);
        assert_eq!(cores_slice.len(), 16);
        drop(cores_slice);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        Ok(())
    }
}
