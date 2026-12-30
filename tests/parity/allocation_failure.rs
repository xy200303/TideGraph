//! Only this test executable injects an allocator refusal. A distinctive
//! layout targets the fallible edge_index allocation on the calling thread.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ptr,
};
use tidegraph::{
    CsrGraph, Error, Graph, Resource::Host, ResourceBudget, Result, SampleOptions, Workspace,
};

const DEGREE: usize = 4093;
const INDEX_BYTES: usize = DEGREE * 2 * size_of::<i64>();
const WORKSPACE_GROW_ELEMS: usize = 4111;
const WORKSPACE_GROW_BYTES: usize = WORKSPACE_GROW_ELEMS * size_of::<u32>();
const NAME_BYTES: usize = 1_048_579;
thread_local! {
    static NAME_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REFUSE_SIZE: Cell<usize> = const { Cell::new(0) };
    static REFUSE_INDEX: Cell<bool> = const { Cell::new(false) };
    static REFUSE_WORKSPACE_GROW: Cell<bool> = const { Cell::new(false) };
}

fn refuse(size: usize, align: usize) -> bool {
    align == align_of::<u32>()
        && REFUSE_SIZE
            .try_with(|s| {
                if s.get() != size {
                    return false;
                }
                s.set(0);
                true
            })
            .unwrap_or(false)
}

struct RefuseOnce;
#[global_allocator]
static HEAP: RefuseOnce = RefuseOnce;

// SAFETY: only alloc and realloc may refuse by returning null. The thread-local
// flags have const initializers and no destructors. No callback logs or allocates.
// All successful allocations and their original layouts go to System.
unsafe impl GlobalAlloc for RefuseOnce {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == NAME_BYTES {
            let _ = NAME_ALLOCS.try_with(|n| n.set(n.get() + 1));
        }
        if refuse(layout.size(), layout.align()) {
            return ptr::null_mut();
        }
        if layout.size() == INDEX_BYTES
            && layout.align() == align_of::<i64>()
            && REFUSE_INDEX
                .try_with(|flag| flag.replace(false))
                .unwrap_or(false)
        {
            return ptr::null_mut();
        }
        if layout.size() == WORKSPACE_GROW_BYTES
            && layout.align() == align_of::<u32>()
            && REFUSE_WORKSPACE_GROW
                .try_with(|flag| flag.replace(false))
                .unwrap_or(false)
        {
            return ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if refuse(new_size, layout.align()) {
            return ptr::null_mut();
        }
        if new_size == WORKSPACE_GROW_BYTES
            && layout.align() == align_of::<u32>()
            && REFUSE_WORKSPACE_GROW
                .try_with(|flag| flag.replace(false))
                .unwrap_or(false)
        {
            return ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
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

#[test]
fn workspace_buffer_alloc_and_realloc_failures_roll_back_quota_and_preserve_data() -> Result<()> {
    let budget = ResourceBudget::new("workspace-fault", [(Host, 1 << 20)]);
    let ws = Workspace::new(&budget);

    // 1. Initial `alloc` failure rolls back newly admitted bytes completely.
    REFUSE_WORKSPACE_GROW.with(|flag| flag.set(true));
    let failed_init = ws.with_capacity::<u32>(WORKSPACE_GROW_ELEMS);
    assert!(!REFUSE_WORKSPACE_GROW.with(|flag| flag.replace(false)));
    assert!(matches!(failed_init, Err(Error::Runtime(_))));
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // 2. Non-empty `realloc` failure preserves existing elements and rolls back only the failed delta.
    let mut buf = ws.buffer::<u32>()?;
    buf.resize(32, 0x5A5A_u32)?;
    buf[0] = 101;
    buf[31] = 909;
    let held_before = budget.usage(Host)?.reserved_bytes;
    assert_eq!(held_before, 32 * size_of::<u32>());

    REFUSE_WORKSPACE_GROW.with(|flag| flag.set(true));
    let failed_grow = buf.try_reserve_exact(WORKSPACE_GROW_ELEMS - 32);
    assert!(!REFUSE_WORKSPACE_GROW.with(|flag| flag.replace(false)));
    assert!(matches!(failed_grow, Err(Error::Runtime(_))));
    assert_eq!(buf.len(), 32);
    assert_eq!(buf[0], 101);
    assert_eq!(buf[31], 909);
    assert_eq!(budget.usage(Host)?.reserved_bytes, held_before);

    // 3. Subsequent retry after allocator recovers succeeds and hands off result cleanly.
    buf.try_reserve_exact(WORKSPACE_GROW_ELEMS - 32)?;
    assert_eq!(buf.capacity(), WORKSPACE_GROW_ELEMS);
    assert_eq!(budget.usage(Host)?.reserved_bytes, WORKSPACE_GROW_BYTES);
    let result = buf.into_result()?;
    assert_eq!(result.len(), 32);
    assert_eq!(result[0], 101);
    assert_eq!(result[31], 909);
    assert_eq!(budget.usage(Host)?.reserved_bytes, WORKSPACE_GROW_BYTES);
    drop(result);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn optional_growth_retries_minimum_for_buffers_and_heaps() -> Result<()> {
    let budget = ResourceBudget::new("optional-growth", [(Host, 1 << 20)]);
    let ws = Workspace::new(&budget);
    let mut buf = ws.alloc_filled(1024, 7_u32)?;
    REFUSE_SIZE.with(|f| f.set(8192));
    buf.push(9)?;
    assert_eq!(REFUSE_SIZE.with(Cell::get), 0);
    assert_eq!(buf.capacity(), 1025);
    assert_eq!(buf[1024], 9);
    assert_eq!(buf.reserved_bytes(), 4100);
    drop(buf);
    let mut heap = ws.priority_queue::<u32>()?;
    heap.reserve(1024)?;
    for n in 0..1024 {
        heap.push(n)?;
    }
    REFUSE_SIZE.with(|f| f.set(8192));
    heap.reserve(1)?;
    assert_eq!(REFUSE_SIZE.with(Cell::get), 0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 4100);
    assert_eq!(heap.pop(), Some(1023));
    drop(heap);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn compaction_failure_cannot_abort_handoff() -> Result<()> {
    const CHILD: &str = "TG_TEST_WORKSPACE_COMPACTION";
    if std::env::var_os(CHILD).is_none() {
        let child = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "compaction_failure_cannot_abort_handoff",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        assert!(child.status.success(), "{child:?}");
        assert!(String::from_utf8_lossy(&child.stdout).contains("handoff completed"));
        return Ok(());
    }
    let budget = ResourceBudget::new("shrink-fault", [(Host, 1 << 20)]);
    let ws = Workspace::new(&budget);
    let mut buf = ws.alloc_filled(1024, 17_u32)?;
    buf.truncate(32);
    REFUSE_SIZE.with(|f| f.set(128));
    buf.shrink_to_fit()?;
    assert_eq!(REFUSE_SIZE.with(Cell::get), 0);
    assert_eq!(buf.capacity(), 1024);
    assert_eq!(buf.reserved_bytes(), 4096);
    let ptr = buf.as_slice().as_ptr();
    REFUSE_SIZE.with(|f| f.set(128));
    let col = buf.into_result()?;
    assert_eq!(REFUSE_SIZE.with(|f| f.replace(0)), 128);
    assert_eq!(col.as_ptr(), ptr);
    assert_eq!(col.as_slice(), &[17; 32]);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 4096);
    drop(col);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    println!("handoff completed");
    Ok(())
}

#[test]
fn simulation_admits_the_entire_csr_before_copying_metadata() -> Result<()> {
    use tidegraph::{Engine, ErgmOptions, ErgmSimulateOpts, ErgmTerm};
    let budget = ResourceBudget::new("simulation-output", [(Host, 32 << 20)]);
    let n = 1024;
    let edges = (1..n as u32).map(|v| (v - 1, v, 1.)).collect::<Vec<_>>();
    let mut csr = CsrGraph::from_edges(Some(n), &edges, true)?;
    let mut names = (0..n).map(|x| x.to_string()).collect::<Vec<_>>();
    names[0] = "x".repeat(NAME_BYTES);
    csr.node_names = Some(names);
    csr.node_types = Some(vec![42; n]);
    let base = csr.estimated_heap_bytes();
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let mut opts = ErgmSimulateOpts::new(vec![ErgmTerm::Edges], vec![-5.0]);
    opts.start_from_observed = true;
    opts.burn_in = 0;
    let simulate = || graph.ergm_simulate_with(&opts, ErgmOptions::new().with_engine(Engine::Cpu));
    budget.set_limit(Host, Some(((base + (256 << 10)) * 5).div_ceil(4)))?;
    NAME_ALLOCS.set(0);
    assert!(matches!(
        simulate(),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(NAME_ALLOCS.get(), 0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    budget.set_limit(Host, Some(32 << 20))?;
    let result = simulate()?;
    assert_eq!(NAME_ALLOCS.get(), 1);
    let output = result.as_csr()?;
    assert_eq!(output.node_names, graph.as_csr()?.node_names);
    assert_eq!(output.node_types, graph.as_csr()?.node_types);
    assert_eq!(
        budget.usage(Host)?.reserved_bytes,
        base + output.estimated_heap_bytes()
    );
    drop(result);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}

#[test]
fn refused_optional_scratch_releases_its_lease_and_skips_the_optimization() -> Result<()> {
    let budget = ResourceBudget::new("optional", [(Host, 1 << 20)]);
    let ws = Workspace::new(&budget);
    REFUSE_SIZE.set(1024 * size_of::<f32>());
    assert!(ws.try_alloc_spare(1024, 0.0_f32)?.is_none());
    assert_eq!(REFUSE_SIZE.get(), 0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert!(ws.try_alloc_spare(1024, 0.0_f32)?.is_some());
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}
