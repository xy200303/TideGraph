//! Focused release benchmark measuring ERGM dynamic workspace peak, wave-bounded MCMC memory,
//! and execution latency (`#14`).

use std::time::Instant;
use tidegraph::{
    self as tg, CsrGraph, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmOptions, ErgmSimulateOpts,
    ErgmTerm, Resource, ResourceBudget, Result,
};

fn ring_chord_edges(n: usize) -> Vec<(u32, u32, f32)> {
    let mut edges = Vec::with_capacity(n * 3);
    for u in 0..n {
        edges.push((u as u32, ((u + 1) % n) as u32, 1.0));
        if u % 2 == 0 {
            edges.push((u as u32, ((u + 3) % n) as u32, 1.0));
        }
        if u % 3 == 0 {
            edges.push((u as u32, ((u + 7) % n) as u32, 1.0));
        }
    }
    edges
}

fn median_us<T>(runs: usize, mut f: impl FnMut() -> Result<T>) -> Result<(T, u128)> {
    let mut samples = Vec::with_capacity(runs);
    let mut last = None;
    for _ in 0..runs {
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
    let n = 120_usize;
    let edges = ring_chord_edges(n);

    // 1. Exact MPLE: cached design matrix vs tight-budget CSR cursor streaming
    let mut mple_opts = ErgmFitOpts::new(
        vec![
            ErgmTerm::Edges,
            ErgmTerm::TwoStar,
            ErgmTerm::Gwesp { decay: 0.5 },
        ],
        ErgmMethod::Mple,
    );
    mple_opts.l2_penalty = 1e-2;
    mple_opts.seed = 42;

    let csr_fast = CsrGraph::from_edges(Some(n), &edges, false)?;
    let base = csr_fast.estimated_heap_bytes();
    let fast_budget = ResourceBudget::new("ergm-fast", [(Resource::Host, 64 << 20)]);
    let g_fast = tg::Graph::from_csr(
        csr_fast.retain_import_quota(fast_budget.reserve(&[(Resource::Host, base)])?)?,
    );
    let (fast_mple, fast_mple_us) =
        median_us(7, || g_fast.ergm_fit_with(&mple_opts, ErgmOptions::new()))?;
    let fast_mple_peak = fast_budget.usage(Resource::Host)?.peak_bytes - base;

    let csr_stream = CsrGraph::from_edges(Some(n), &edges, false)?;
    let stream_budget = ResourceBudget::new(
        "ergm-stream",
        [(Resource::Host, ((base + 32_768) * 5).div_ceil(4))],
    );
    let g_stream = tg::Graph::from_csr(
        csr_stream.retain_import_quota(stream_budget.reserve(&[(Resource::Host, base)])?)?,
    );
    let (stream_mple, stream_mple_us) =
        median_us(7, || g_stream.ergm_fit_with(&mple_opts, ErgmOptions::new()))?;
    let stream_mple_peak = stream_budget.usage(Resource::Host)?.peak_bytes - base;

    // 2. 8-chain MCMC-MLE: full parallel chains vs wave-bounded chains
    let mut mcmle_opts = ErgmFitOpts::new(
        vec![ErgmTerm::Edges, ErgmTerm::Gwesp { decay: 0.5 }],
        ErgmMethod::McmcMle,
    );
    mcmle_opts.l2_penalty = 1e-2;
    mcmle_opts.mcmc_phases = 3;
    mcmle_opts.mcmc_burn_in = 2_000;
    mcmle_opts.mcmc_samples = 512;
    mcmle_opts.mcmc_interval = 32;
    mcmle_opts.mcmc_chains = 8;
    mcmle_opts.seed = 42;

    let csr_mc_fast = CsrGraph::from_edges(Some(64), &ring_chord_edges(64), false)?;
    let base64 = csr_mc_fast.estimated_heap_bytes();
    let mc_fast_budget = ResourceBudget::new("mcmle-fast", [(Resource::Host, 64 << 20)]);
    let g_mc_fast = tg::Graph::from_csr(
        csr_mc_fast.retain_import_quota(mc_fast_budget.reserve(&[(Resource::Host, base64)])?)?,
    );
    let (mc_fast, mc_fast_us) = median_us(3, || {
        g_mc_fast.ergm_fit_with(&mcmle_opts, ErgmOptions::new())
    })?;
    let mc_fast_peak = mc_fast_budget.usage(Resource::Host)?.peak_bytes - base64;

    let csr_mc_wave = CsrGraph::from_edges(Some(64), &ring_chord_edges(64), false)?;
    let mc_wave_budget = ResourceBudget::new(
        "mcmle-wave",
        [(Resource::Host, ((base64 + 26_624) * 5).div_ceil(4))],
    );
    let g_mc_wave = tg::Graph::from_csr(
        csr_mc_wave.retain_import_quota(mc_wave_budget.reserve(&[(Resource::Host, base64)])?)?,
    );
    let (mc_wave, mc_wave_us) = median_us(3, || {
        g_mc_wave.ergm_fit_with(&mcmle_opts, ErgmOptions::new())
    })?;
    let mc_wave_peak = mc_wave_budget.usage(Resource::Host)?.peak_bytes - base64;

    // 3. Simulate & GOF latency + peak workspace
    let theta: Vec<f64> = mc_fast.estimates.iter().map(|e| e.theta).collect();
    let sim_opts = ErgmSimulateOpts::new(mcmle_opts.terms.clone(), theta.clone());
    let (sim_out, sim_us) = median_us(5, || {
        g_mc_fast.ergm_simulate_with(&sim_opts, ErgmOptions::new())
    })?;
    let sim_retained = mc_fast_budget.usage(Resource::Host)?.reserved_bytes - base64;
    drop(sim_out);

    let mut gof_opts = ErgmGofOpts::new(mcmle_opts.terms, theta);
    gof_opts.nsim = 32;
    gof_opts.burn_in = 2_000;
    gof_opts.interval = 64;
    gof_opts.mcmc_chains = 8;
    let (gof_out, gof_us) =
        median_us(3, || g_mc_fast.ergm_gof_with(&gof_opts, ErgmOptions::new()))?;

    println!(
        "exact_mple(N=120,D={}): cached_peak_B={fast_mple_peak} cached_p50_ms={:.3} streamed_peak_B={stream_mple_peak} streamed_p50_ms={:.3} theta_diff={:.2e}",
        fast_mple.evaluated_dyads,
        fast_mple_us as f64 / 1000.0,
        stream_mple_us as f64 / 1000.0,
        (fast_mple.estimates[0].theta - stream_mple.estimates[0].theta).abs(),
    );
    println!(
        "mcmc_mle(N=64,chains=8,samples=512): parallel_peak_B={mc_fast_peak} parallel_p50_ms={:.3} wave_peak_B={mc_wave_peak} wave_p50_ms={:.3} theta_diff={:.2e}",
        mc_fast_us as f64 / 1000.0,
        mc_wave_us as f64 / 1000.0,
        (mc_fast.estimates[0].theta - mc_wave.estimates[0].theta).abs(),
    );
    println!(
        "simulate(N=64,burn=25000): p50_ms={:.3} retained_csr_B={sim_retained}; gof(N=64,nsim={}): p50_ms={:.3}",
        sim_us as f64 / 1000.0,
        gof_out.nsim,
        gof_us as f64 / 1000.0,
    );
    Ok(())
}
