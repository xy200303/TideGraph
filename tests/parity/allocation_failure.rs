//! Only this test executable injects an allocator refusal. A distinctive
//! layout targets the fallible edge_index allocation on the calling thread.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ptr,
};
use tidegraph::{CsrGraph, Error, Graph, Resource::Host, ResourceBudget, Result, SampleOptions};

const DEGREE: usize = 4093;
const INDEX_BYTES: usize = DEGREE * 2 * size_of::<i64>();
thread_local! {
    static REFUSE_INDEX: Cell<bool> = const { Cell::new(false) };
}

struct RefuseOnce;
#[global_allocator]
static HEAP: RefuseOnce = RefuseOnce;

// SAFETY: only alloc may refuse by returning null. The thread-local flag
// has a const initializer and no destructor. No callback logs or allocates.
// All successful allocations and their original layouts go to System.
unsafe impl GlobalAlloc for RefuseOnce {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == INDEX_BYTES
            && layout.align() == align_of::<i64>()
            && REFUSE_INDEX
                .try_with(|flag| flag.replace(false))
                .unwrap_or(false)
        {
            return ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[test]
fn failed_column_allocation_preserves_an_older_batch_and_allows_retry() -> Result<()> {
    let budget = ResourceBudget::new("sample-fault", [(Host, 4 << 20)]);
    let edges: Vec<_> = (1..=DEGREE as u32).map(|u| (u, 0, 1.)).collect();
    let csr = CsrGraph::from_edges(Some(DEGREE + 1), &edges, true)?;
    let base = csr.estimated_heap_bytes();
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let sampler = graph.neighbor_sampler(SampleOptions::default())?;
    let first = sampler.sample(&[0])?;
    let held = budget.usage(Host)?;
    assert_eq!(held.reserved_bytes, base + first.payload_bytes());
    assert_eq!(held.resident_bytes, held.reserved_bytes);

    REFUSE_INDEX.with(|flag| flag.set(true));
    let failed = sampler.sample(&[0]);
    let missed = REFUSE_INDEX.with(|flag| flag.replace(false));
    assert!(!missed, "the edge_index allocation was not intercepted");
    assert!(matches!(failed, Err(Error::Runtime(_))), "{failed:?}");
    let after = budget.usage(Host)?;
    assert_eq!(after.reserved_bytes, held.reserved_bytes);
    assert_eq!(after.resident_bytes, held.resident_bytes);
    assert!(after.peak_bytes >= held.reserved_bytes + INDEX_BYTES);
    let second = sampler.sample(&[0])?;
    assert_eq!(first.edge_index, second.edge_index);
    assert_eq!(first.weights, second.weights);
    drop((second, graph, sampler));
    let index = first.edge_index;
    drop((
        first.node_ids,
        first.seed_positions,
        first.hop_indptr,
        first.weights,
    ));
    assert_eq!(index.len(), 2 * DEGREE);
    assert_eq!(budget.usage(Host)?.reserved_bytes, INDEX_BYTES);
    drop(index);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Host)?.resident_bytes, 0);
    Ok(())
}
