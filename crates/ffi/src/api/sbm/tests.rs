use super::*;
use crate::{TgEngine, TgGraph, TgStatus, sbm::fit::SbmFitOptions};
use arrow::{
    array::{Array, Float64Array, StructArray, UInt32Array},
    ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi},
};
use std::ptr;
use tg_core::Error;
use tg_core::{CsrGraph, Resource::Host, ResourceBudget, Result};
use tg_runtime::{Graph, SbmMethod};

#[test]
fn sbm_admission_is_atomic_and_owners_outlive_graph() -> Result<()> {
    let budget = ResourceBudget::new("ffi-sbm", [(Host, 1 << 20)]);
    let csr = CsrGraph::from_edges(Some(4), &[(0, 1, 1.), (1, 2, 1.)], false)?;
    let bytes = csr.estimated_heap_bytes();
    let graph = TgGraph {
        inner: Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, bytes)])?)?),
    };
    let labels = [0, 0, 1, 2];
    let mut opts = SbmFitOptions::new(SbmMethod::AnalyticMle);
    opts.engine = Some(tg_runtime::Engine::Cpu);
    let plan = graph
        .inner
        .explain_sbm_fit(&graph.inner.sbm_groups(&labels, 3)?, opts)?;
    let mut sizes = FFI_ArrowArray::empty();
    let mut sizes_schema = FFI_ArrowSchema::empty();
    let mut pairs = FFI_ArrowArray::empty();
    let mut pairs_schema = FFI_ArrowSchema::empty();
    let (mut possible, mut observed) = (99, 99);
    // Three u64 group sizes, six rows of two u32, two u64 and one f64, one bitmap byte.
    let projection = 3 * 8 + 6 * 32 + 1;
    let peak = bytes + plan.output_bytes + projection;
    for (input, limit, engine, expected) in [
        (
            UInt32Array::from(vec![Some(0), None, Some(1), Some(2)]),
            peak,
            TgEngine::Cpu,
            TgStatus::InvalidArgument,
        ),
        (
            UInt32Array::from(labels.to_vec()),
            peak,
            TgEngine::Gpu,
            TgStatus::BackendUnsupported,
        ),
        (
            UInt32Array::from(labels.to_vec()),
            peak - 1,
            TgEngine::Cpu,
            TgStatus::BudgetExceeded,
        ),
        (
            UInt32Array::from(labels.to_vec()),
            peak,
            TgEngine::Cpu,
            TgStatus::Ok,
        ),
    ] {
        budget.set_limit(Host, Some((limit * 5).div_ceil(4)))?;
        let (mut array, schema) = to_ffi(&input.into_data())?;
        let status = unsafe {
            tg_graph_sbm_fit(
                &graph,
                &mut array,
                &schema,
                3,
                c"analytic_mle".as_ptr(),
                engine,
                &mut sizes,
                &mut sizes_schema,
                &mut pairs,
                &mut pairs_schema,
                &mut possible,
                &mut observed,
                ptr::null_mut(),
            )
        };
        assert!(array.is_released());
        if engine == TgEngine::Gpu {
            assert!(matches!(
                status,
                TgStatus::BackendUnsupported | TgStatus::BackendUnavailable
            ));
        } else {
            assert_eq!(status, expected);
        }
        if status != TgStatus::Ok {
            assert!(sizes.is_released() && pairs.is_released());
            assert_eq!((possible, observed), (99, 99));
            assert_eq!(budget.usage(Host)?.reserved_bytes, bytes);
        }
    }
    drop(graph);
    assert_eq!((possible, observed), (6, 2));
    assert_eq!(budget.usage(Host)?.resident_bytes, projection);
    drop((sizes, sizes_schema));
    assert_eq!(budget.usage(Host)?.resident_bytes, projection - 24);
    let table = StructArray::from(unsafe { from_ffi(pairs, &pairs_schema) }?);
    let p = table
        .column(4)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| Error::Internal("wrong probability type".into()))?;
    assert!(p.is_null(2) && p.is_null(5));
    assert!(p.is_valid(3) && p.value(3) == 0.0);
    drop((table, pairs_schema));
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}
