//! Focused release benchmark measuring Leiden & Louvain dynamic workspace peak, output retention,
//! heap allocation count, and execution latency across caveman-clique and skewed power-law graphs (`#11`).

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use tidegraph::{
    self as tg, CsrGraph, Engine, Graph, QualityObjective, Resource, ResourceBudget, Result,
};

struct CountingAlloc;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn build_skewed_clustered_graph(
    num_clusters: usize,
    cluster_size: usize,
) -> (usize, Vec<(u32, u32, f32)>) {
    let n = num_clusters * cluster_size + 16; // +16 hubs & isolated vertices
    let mut edges = Vec::with_capacity(num_clusters * cluster_size * 8);
    for c in 0..num_clusters {
        let base = (c * cluster_size) as u32;
        for u in 0..cluster_size as u32 {
            // Ring + 3 local chords + self-loop on cluster anchor
            let v1 = (u + 1) % cluster_size as u32;
            let v2 = (u + 2) % cluster_size as u32;
            let v3 = (u + 5) % cluster_size as u32;
            edges.push((base + u, base + v1, 2.0));
            edges.push((base + u, base + v2, 1.5));
            edges.push((base + u, base + v3, 1.2));
            if u == 0 {
                edges.push((base, base, 1.0));
            }
        }
        // Inter-cluster bridge + skewed global hub attachments
        let next_base = (((c + 1) % num_clusters) * cluster_size) as u32;
        edges.push((base, next_base, 0.2));
        let hub = (num_clusters * cluster_size + (c % 4)) as u32;
        edges.push((hub, base, 0.15));
        if c % 2 == 0 {
            edges.push((hub, base + 1, 0.15)); // parallel-hub attachment
        }
    }
    (n, edges)
}

fn measure<F>(runs: usize, mut f: F) -> Result<(u128, usize, tg::CommunityResult)>
where
    F: FnMut() -> Result<tg::CommunityResult>,
{
    let mut samples = Vec::with_capacity(runs);
    let mut last_allocs = 0usize;
    let mut last_out = None;
    for _ in 0..runs {
        let before = ALLOC_CALLS.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let out = f()?;
        let elapsed = t0.elapsed().as_micros();
        let after = ALLOC_CALLS.load(Ordering::Relaxed);
        samples.push(elapsed);
        last_allocs = after.saturating_sub(before);
        last_out = Some(out);
    }
    samples.sort_unstable();
    let out = last_out.ok_or_else(|| tg::Error::InvalidArgument("runs must be >= 1".into()))?;
    Ok((samples[runs / 2], last_allocs, out))
}

fn main() -> Result<()> {
    let (n, edges) = build_skewed_clustered_graph(500, 40); // N = 20,016
    let csr_louv = CsrGraph::from_edges(Some(n), &edges, false)?;
    let base = csr_louv.estimated_heap_bytes();

    let louv_budget = ResourceBudget::new("bench-louvain", [(Resource::Host, 128 << 20)]);
    let g_louv = Graph::from_csr(
        csr_louv.retain_import_quota(louv_budget.reserve(&[(Resource::Host, base)])?)?,
    );
    let (louv_us, louv_allocs, louv_res) = measure(7, || g_louv.louvain_on(1.0, Engine::Cpu))?;
    let louv_ws_peak = louv_budget.usage(Resource::Host)?.peak_bytes - base;
    let louv_out_held = louv_budget.usage(Resource::Host)?.reserved_bytes - base;

    let csr_leid = CsrGraph::from_edges(Some(n), &edges, false)?;
    let leid_budget = ResourceBudget::new("bench-leiden", [(Resource::Host, 128 << 20)]);
    let g_leid = Graph::from_csr(
        csr_leid.retain_import_quota(leid_budget.reserve(&[(Resource::Host, base)])?)?,
    );
    let (leid_us, leid_allocs, leid_res) = measure(7, || {
        g_leid.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)
    })?;
    let leid_ws_peak = leid_budget.usage(Resource::Host)?.peak_bytes - base;
    let leid_out_held = leid_budget.usage(Resource::Host)?.reserved_bytes - base;

    println!(
        "louvain(N={n},E={}): p50_ms={:.3} ws_peak_B={louv_ws_peak} output_held_B={louv_out_held} alloc_calls={louv_allocs} comms={} Q={:.4}",
        edges.len(),
        louv_us as f64 / 1000.0,
        louv_res.num_communities,
        louv_res.modularity,
    );
    println!(
        "leiden(N={n},E={}): p50_ms={:.3} ws_peak_B={leid_ws_peak} output_held_B={leid_out_held} alloc_calls={leid_allocs} comms={} Q={:.4}",
        edges.len(),
        leid_us as f64 / 1000.0,
        leid_res.num_communities,
        leid_res.modularity,
    );
    drop((louv_res, leid_res));
    Ok(())
}
