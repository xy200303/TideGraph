//! Focused release benchmark comparing Brandes betweenness centrality throughput and workspace
//! footprint across 1-slot tight budget vs multi-slot normal headroom (`#12`).

use std::time::Instant;
use tidegraph::{
    self as tg, BatchOptions, CsrGraph, Engine, Graph, Resource, ResourceBudget, Result,
};

fn build_powerlaw_like_graph(n: usize) -> Vec<(u32, u32, f32)> {
    let mut edges = Vec::with_capacity(n * 4);
    let mut state = 0x2026_1212_u64;
    let hubs = [0u32, 1, 2, 3, 7, 15, 31, 63];
    for u in 0..n as u32 {
        edges.push((u, (u + 1) % n as u32, 1.0));
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let h = hubs[((state >> 32) as usize) % hubs.len()] % (n as u32);
        if h != u {
            edges.push((u, h, 1.0));
        }
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((state >> 33) as u32) % (n as u32);
        if v != u {
            edges.push((u, v, 1.0));
        }
    }
    edges
}

fn median_us<T>(runs: usize, mut f: impl FnMut() -> Result<T>) -> Result<(T, u128)> {
    let mut samples = Vec::with_capacity(runs);
    let mut last = None;
    for _ in 0..runs {
        drop(last.take());
        let t0 = Instant::now();
        let out = f()?;
        samples.push(t0.elapsed().as_micros());
        last = Some(out);
    }
    samples.sort_unstable();
    let out = last.ok_or_else(|| tg::Error::InvalidArgument("runs must be >= 1".into()))?;
    Ok((out, samples[runs / 2]))
}

fn main() -> Result<()> {
    let n = 4_000_usize;
    let edges = build_powerlaw_like_graph(n);
    let opts = BatchOptions {
        engine: Some(Engine::Cpu),
        ..BatchOptions::default()
    };

    // 1. Multi-slot normal memory path (exact Brandes over 4,000 pivots)
    let csr_multi = CsrGraph::from_edges(Some(n), &edges, false)?;
    let base = csr_multi.estimated_heap_bytes();
    let multi_budget = ResourceBudget::new("brandes-multi", [(Resource::Host, 64 << 20)]);
    let g_multi = Graph::from_csr(
        csr_multi.retain_import_quota(multi_budget.reserve(&[(Resource::Host, base)])?)?,
    );
    let ((scores_multi, stats_multi), multi_us) =
        median_us(5, || g_multi.betweenness_centrality_with(None, true, &opts))?;
    let multi_ws_peak = multi_budget.usage(Resource::Host)?.peak_bytes - base;
    let multi_out_held = multi_budget.usage(Resource::Host)?.reserved_bytes - base;

    // 2. 1-slot tight budget (`4*N + 32*N = 36*N = 144,000 B`)
    let one_slot_ws = n * 36;
    let csr_one = CsrGraph::from_edges(Some(n), &edges, false)?;
    let one_budget = ResourceBudget::new(
        "brandes-one",
        [(Resource::Host, ((base + one_slot_ws) * 5).div_ceil(4))],
    );
    let g_one = Graph::from_csr(
        csr_one.retain_import_quota(one_budget.reserve(&[(Resource::Host, base)])?)?,
    );
    let ((scores_one, stats_one), one_us) =
        median_us(3, || g_one.betweenness_centrality_with(None, true, &opts))?;
    let one_ws_peak = one_budget.usage(Resource::Host)?.peak_bytes - base;
    let max_diff = scores_multi
        .iter()
        .zip(scores_one.iter())
        .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));

    println!(
        "brandes_exact(N={n},E={}): multi_slots={}/{} multi_ws_peak_B={multi_ws_peak} out_held_B={multi_out_held} multi_p50_ms={:.3} | one_slot={}/{} one_ws_peak_B={one_ws_peak} one_p50_ms={:.3} max_diff={max_diff:.2e}",
        edges.len(),
        stats_multi.slots_initialized,
        stats_multi.max_live_slots,
        multi_us as f64 / 1000.0,
        stats_one.slots_initialized,
        stats_one.max_live_slots,
        one_us as f64 / 1000.0,
    );
    Ok(())
}
