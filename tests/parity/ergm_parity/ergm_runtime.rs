//! Runtime execution provenance, dynamic workspace bounds, mid-solve cancellation,
//! and explicit backend / materialization failure contracts for ERGM (`#14`).

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};
use tg_core::artifact::staging_dir;
use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendPlugins, BackendTier, BackingKind,
    CancellationToken, CsrGraph, ERGM_CONTRACT_VERSION, Engine, ErgmAccess, ErgmEntry, ErgmFitOpts,
    ErgmGofOpts, ErgmKernel, ErgmMethod, ErgmOptions, ErgmSimulateOpts, ErgmTerm, Error,
    Implementation, LoadMode, Resource, ResourceBudget, Result, Support,
};

fn mount_budgeted_graph(
    name: &str,
    limit_bytes: usize,
    num_nodes: usize,
    edges: &[(u32, u32, f32)],
    directed: bool,
) -> Result<(Arc<ResourceBudget>, tg::Graph, usize)> {
    let csr = CsrGraph::from_edges(Some(num_nodes), edges, directed)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new(name, [(Resource::Host, limit_bytes)]);
    let retained = csr.retain_import_quota(budget.reserve(&[(Resource::Host, base)])?)?;
    Ok((budget, tg::Graph::from_csr(retained), base))
}

fn ring_chord_edges(n: usize) -> Vec<(u32, u32, f32)> {
    let mut edges = Vec::with_capacity(n * 2);
    for u in 0..n {
        edges.push((u as u32, ((u + 1) % n) as u32, 1.0));
        if u % 2 == 0 {
            edges.push((u as u32, ((u + 3) % n) as u32, 1.0));
        }
    }
    edges
}

#[test]
fn plan_and_execution_records_track_requested_and_actual_methods_and_kernels() -> Result<()> {
    let edges = ring_chord_edges(18);
    let (budget, graph, base) =
        mount_budgeted_graph("ergm-provenance", 16 << 20, 18, &edges, false)?;
    let original_counts = graph.edge_counts();

    // 1. Dry-run plans perform zero heap reservations on the worker budget.
    let mut exact_opts = ErgmFitOpts::new(
        vec![ErgmTerm::Edges, ErgmTerm::Gwesp { decay: 0.5 }],
        ErgmMethod::Mple,
    );
    exact_opts.l2_penalty = 1e-2;
    exact_opts.seed = 101;

    let fit_plan = graph.explain_ergm_fit(&exact_opts, ErgmOptions::new())?;
    assert_eq!(fit_plan.model, "ergm");
    assert_eq!(fit_plan.op, "ergm_fit");
    assert_eq!(fit_plan.requested_method, Some(ErgmMethod::Mple));
    assert_eq!(fit_plan.neg_sample_ratio, Some(0));
    assert_eq!(fit_plan.access, ErgmAccess::Resident);
    assert_eq!(fit_plan.binding.backend, "cpu");
    assert_eq!(fit_plan.binding.kernel, "ergm_mple_cpu");
    assert_eq!(fit_plan.binding.contract_version, ERGM_CONTRACT_VERSION);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);

    // 2. Exact MPLE vs Sampled MPLE vs MCMC-MLE provenance.
    let earlier = budget.reserve(&[(Resource::Host, 1 << 20)])?;
    drop(earlier);
    let exact_out = graph.ergm_fit_with(&exact_opts, ErgmOptions::new())?;
    assert_eq!(
        exact_out.execution.budget_lifetime_host_peak_bytes,
        base + (1 << 20)
    );
    let json = exact_out.execution.to_json()?;
    assert!(json.contains("budget_lifetime_host_peak_bytes"));
    assert!(!json.contains("peak_reserved_bytes"));
    assert_eq!(
        exact_out.execution.plan.requested_method,
        Some(ErgmMethod::Mple)
    );
    assert_eq!(exact_out.execution.actual_method, "exact_mple");
    assert_eq!(exact_out.execution.plan.binding.kernel, "ergm_mple_cpu");
    assert_eq!(exact_out.execution.evaluated_nodes, 18);
    assert_eq!(exact_out.execution.evaluated_dyads, Some(18 * 17 / 2));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);

    let mut sampled_opts = exact_opts.clone();
    sampled_opts.neg_sample_ratio = 2;
    let sampled_out = graph.ergm_fit_with(&sampled_opts, ErgmOptions::new())?;
    assert_eq!(
        sampled_out.execution.plan.requested_method,
        Some(ErgmMethod::Mple)
    );
    assert_eq!(sampled_out.execution.actual_method, "sampled_mple");
    assert_eq!(sampled_out.execution.plan.binding.kernel, "ergm_mple_cpu");
    assert!(sampled_out.evaluated_dyads < (18 * 17 / 2));

    let mut mcmle_opts = ErgmFitOpts::new(
        vec![ErgmTerm::Edges, ErgmTerm::Gwesp { decay: 0.5 }],
        ErgmMethod::McmcMle,
    );
    mcmle_opts.l2_penalty = 1e-2;
    mcmle_opts.mcmc_phases = 2;
    mcmle_opts.mcmc_burn_in = 400;
    mcmle_opts.mcmc_samples = 256;
    mcmle_opts.mcmc_interval = 20;
    mcmle_opts.mcmc_chains = 4;
    mcmle_opts.seed = 101;
    let mcmle_out =
        graph.ergm_fit_with(&mcmle_opts, ErgmOptions::new().with_engine(Engine::Cpu))?;
    assert_eq!(
        mcmle_out.execution.plan.requested_method,
        Some(ErgmMethod::McmcMle)
    );
    assert_eq!(mcmle_out.execution.actual_method, "mcmc_mle");
    assert_eq!(mcmle_out.execution.plan.binding.backend, "cpu");
    assert_eq!(mcmle_out.execution.plan.binding.kernel, "ergm_mcmc_mle_cpu");
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);

    // 3. Simulation retains its output CSR quota while live and releases it on drop.
    let theta: Vec<f64> = mcmle_out.estimates.iter().map(|e| e.theta).collect();
    let mut sim_opts = ErgmSimulateOpts::new(mcmle_opts.terms.clone(), theta.clone());
    sim_opts.burn_in = 600;
    sim_opts.seed = 55;
    let sim_plan = graph.explain_ergm_simulate(&sim_opts, ErgmOptions::new())?;
    assert_eq!(sim_plan.binding.kernel, "ergm_simulate_cpu");
    let sim_out = graph.ergm_simulate_with(&sim_opts, ErgmOptions::new())?;
    assert_eq!(sim_out.execution.actual_method, "tnt_mcmc");
    assert_eq!(sim_out.execution.plan.binding.kernel, "ergm_simulate_cpu");
    assert_eq!(sim_out.num_nodes(), 18);
    assert!(
        budget.usage(Resource::Host)?.reserved_bytes > base,
        "simulated Graph must retain its own CSR import quota while alive"
    );
    drop(sim_out);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);

    // 4. GOF execution record and DiskScanned plan inspection.
    let mut gof_opts = ErgmGofOpts::new(mcmle_opts.terms.clone(), theta);
    gof_opts.nsim = 16;
    gof_opts.burn_in = 300;
    gof_opts.interval = 24;
    gof_opts.mcmc_chains = 4;
    gof_opts.seed = 88;
    let gof_out = graph.ergm_gof_with(&gof_opts, ErgmOptions::new())?;
    assert_eq!(gof_out.execution.actual_method, "tnt_mcmc_gof");
    assert_eq!(gof_out.execution.plan.binding.kernel, "ergm_gof_cpu");
    assert_eq!(gof_out.nsim, 16);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);
    assert_eq!(graph.edge_counts(), original_counts);

    let dir = staging_dir(&std::env::temp_dir())?;
    let ipc = dir.join("ergm_disk_plan");
    graph.export_ipc(&ipc)?;
    let disk_graph = tg::import_ipc(&ipc, 6, LoadMode::Lazy)?;
    let disk_plan = disk_graph.explain_ergm_fit(&exact_opts, ErgmOptions::new())?;
    assert_eq!(disk_plan.access, ErgmAccess::Materialize);
    assert!(disk_plan.conversion.is_some());
    drop(disk_graph);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn pre_execution_and_mid_solve_cancellation_release_quotas_and_preserve_input() -> Result<()> {
    let edges = ring_chord_edges(48);
    let (budget, graph, base) = mount_budgeted_graph("ergm-cancel", 64 << 20, 48, &edges, false)?;
    let snapshot_counts = graph.edge_counts();

    let mut mple_opts = ErgmFitOpts::new(
        vec![
            ErgmTerm::Edges,
            ErgmTerm::Triangles,
            ErgmTerm::Gwesp { decay: 0.5 },
        ],
        ErgmMethod::Mple,
    );
    mple_opts.bootstrap_reps = 120;
    mple_opts.max_iters = 40;

    let mut mcmle_opts = ErgmFitOpts::new(
        vec![ErgmTerm::Edges, ErgmTerm::Gwesp { decay: 0.5 }],
        ErgmMethod::McmcMle,
    );
    mcmle_opts.mcmc_phases = 16;
    mcmle_opts.mcmc_burn_in = 500_000;
    mcmle_opts.mcmc_samples = 4_096;
    mcmle_opts.mcmc_interval = 1_024;
    mcmle_opts.mcmc_chains = 4;

    let mut sim_opts =
        ErgmSimulateOpts::new(vec![ErgmTerm::Edges, ErgmTerm::Triangles], vec![-1.5, 0.2]);
    sim_opts.burn_in = 10_000_000;

    let mut gof_opts = ErgmGofOpts::new(
        vec![ErgmTerm::Edges, ErgmTerm::Gwesp { decay: 0.5 }],
        vec![-1.5, 0.2],
    );
    gof_opts.nsim = 64;
    gof_opts.burn_in = 1_000_000;
    gof_opts.interval = 65_536;
    gof_opts.mcmc_chains = 4;

    // A. Pre-execution cancellation across fit (MPLE & MCMLE), simulate, GOF, and masked entry.
    let pre_cancelled = CancellationToken::default();
    pre_cancelled.cancel();
    let run_pre = ErgmOptions::new().with_cancellation(pre_cancelled);
    let mask = tg::encode_roaring(&[0, 1, 2, 3, 4, 5])?;
    assert!(matches!(
        graph.ergm_fit_with(&mple_opts, run_pre.clone()),
        Err(Error::Cancelled)
    ));
    assert!(matches!(
        graph.ergm_fit_with(&mcmle_opts, run_pre.clone()),
        Err(Error::Cancelled)
    ));
    assert!(matches!(
        graph.ergm_simulate_with(&sim_opts, run_pre.clone()),
        Err(Error::Cancelled)
    ));
    assert!(matches!(
        graph.ergm_gof_with(&gof_opts, run_pre.clone()),
        Err(Error::Cancelled)
    ));
    assert!(matches!(
        graph.ergm_fit_masked_with(mple_opts.clone(), &mask, run_pre.clone()),
        Err(Error::Cancelled)
    ));
    assert!(matches!(
        graph.ergm_gof_masked_with(gof_opts.clone(), &mask, run_pre),
        Err(Error::Cancelled)
    ));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);

    // B. Mid-solve cancellation across MCMC-MLE, Simulate, GOF, and Bootstrap MPLE.
    let check_mid_cancel = |run_fn: &dyn Fn(CancellationToken) -> Result<()>| -> Result<()> {
        let token = CancellationToken::default();
        let trigger = token.clone();
        let killer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            trigger.cancel();
        });
        let started = Instant::now();
        let outcome = run_fn(token);
        killer.join().expect("cancel thread");
        assert!(
            matches!(outcome, Err(Error::Cancelled)),
            "expected Err(Error::Cancelled), got {outcome:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "mid-solve cancellation took too long: {:?}",
            started.elapsed()
        );
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);
        assert_eq!(graph.edge_counts(), snapshot_counts);
        Ok(())
    };

    // Use a larger graph for MPLE + bootstrap so IRLS is guaranteed still running at 10ms.
    let big_edges = ring_chord_edges(240);
    let (big_budget, big_graph, big_base) =
        mount_budgeted_graph("ergm-cancel-mple", 64 << 20, 240, &big_edges, false)?;
    {
        let token = CancellationToken::default();
        let trigger = token.clone();
        let killer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(8));
            trigger.cancel();
        });
        let res = big_graph.ergm_fit_with(&mple_opts, ErgmOptions::new().with_cancellation(token));
        killer.join().expect("cancel mple thread");
        assert!(matches!(res, Err(Error::Cancelled)));
        assert_eq!(big_budget.usage(Resource::Host)?.reserved_bytes, big_base);
    }

    check_mid_cancel(&|tok| {
        graph
            .ergm_fit_with(&mcmle_opts, ErgmOptions::new().with_cancellation(tok))
            .map(|_| ())
    })?;
    check_mid_cancel(&|tok| {
        graph
            .ergm_simulate_with(&sim_opts, ErgmOptions::new().with_cancellation(tok))
            .map(|_| ())
    })?;
    check_mid_cancel(&|tok| {
        graph
            .ergm_gof_with(&gof_opts, ErgmOptions::new().with_cancellation(tok))
            .map(|_| ())
    })?;

    Ok(())
}

#[test]
fn workspace_pressure_preserves_exact_statistical_semantics_and_rolls_back_on_denial() -> Result<()>
{
    let n = 64_usize;
    let edges = ring_chord_edges(n);
    let (ref_budget, ref_graph, _) = mount_budgeted_graph("ergm-ref", 64 << 20, n, &edges, false)?;
    let _ = &ref_budget;

    // 1. Exact MPLE under tight budget that rejects `Design::Cached` (`2016 * 3 * 8 = 48,384 B`
    //    values + `24,192 B` dyads = `72,576 B` cache) must fall back to CSR-streamed `Design::Full`
    //    with the EXACT same `method_used = "exact_mple"`, `evaluated_dyads = 2016`, and parameters!
    let mut exact_opts = ErgmFitOpts::new(
        vec![
            ErgmTerm::Edges,
            ErgmTerm::TwoStar,
            ErgmTerm::Gwesp { decay: 0.4 },
        ],
        ErgmMethod::Mple,
    );
    exact_opts.l2_penalty = 1e-2;
    exact_opts.seed = 314;
    let ref_exact = ref_graph.ergm_fit_with(&exact_opts, ErgmOptions::new())?;

    let (tight_budget, tight_graph, tight_base) =
        mount_budgeted_graph("ergm-tight-mple", 64 << 20, n, &edges, false)?;
    // Allow `SimpleErgmGraph` (~6 KB), reject `72 KB` cached design matrix -> forces `Design::Full`.
    tight_budget.set_limit(
        Resource::Host,
        Some(((tight_base + 24_576) * 5).div_ceil(4)),
    )?;
    let streamed_exact = tight_graph.ergm_fit_with(&exact_opts, ErgmOptions::new())?;
    assert_eq!(streamed_exact.method_used, "exact_mple");
    assert_eq!(streamed_exact.evaluated_dyads, ref_exact.evaluated_dyads);
    for (a, b) in streamed_exact.estimates.iter().zip(&ref_exact.estimates) {
        assert!((a.theta - b.theta).abs() < 1e-7);
        assert!((a.std_error - b.std_error).abs() < 1e-7);
    }
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        tight_base
    );

    // 2. Sampled MPLE MUST NEVER silently reduce `neg_sample_ratio` when `dyads` exceeds budget.
    let mut sampled_opts = exact_opts.clone();
    sampled_opts.neg_sample_ratio = 8; // 96 pos + 768 neg = 864 dyads
    let ref_sampled = ref_graph.ergm_fit_with(&sampled_opts, ErgmOptions::new())?;
    assert_eq!(ref_sampled.method_used, "sampled_mple");
    assert_eq!(ref_sampled.evaluated_dyads, 864);

    // Tight enough to allow `dyads` (~10 KB + 12 KB hash guard) while rejecting `values` (~21 KB),
    // verifying `Design::Sampled` keeps all 864 dyads!
    tight_budget.set_limit(
        Resource::Host,
        Some(((tight_base + 32_768) * 5).div_ceil(4)),
    )?;
    let uncached_sampled = tight_graph.ergm_fit_with(&sampled_opts, ErgmOptions::new())?;
    assert_eq!(uncached_sampled.method_used, "sampled_mple");
    assert_eq!(uncached_sampled.evaluated_dyads, 864);
    for (a, b) in uncached_sampled
        .estimates
        .iter()
        .zip(&ref_sampled.estimates)
    {
        assert!((a.theta - b.theta).abs() < 1e-7);
    }

    // Tighter than `SimpleErgmGraph` + `dyads` -> must fail with `BudgetExceeded` and zero leak!
    tight_budget.set_limit(Resource::Host, Some(((tight_base + 8_192) * 5).div_ceil(4)))?;
    assert!(matches!(
        tight_graph.ergm_fit_with(&sampled_opts, ErgmOptions::new()),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        tight_base
    );

    // 3. Multi-chain MCMC-MLE & GOF under wave-bounded memory pressure vs 8-chain unrestricted:
    //    when budget fits 1-2 concurrent `DynamicErgmGraph` chains + draw matrix (not all 8 at once),
    //    wave stepping produces BIT-IDENTICAL estimates, t-ratios, ESS, and GOF bins!
    let mut mcmle_opts = ErgmFitOpts::new(
        vec![ErgmTerm::Edges, ErgmTerm::Gwesp { decay: 0.4 }],
        ErgmMethod::McmcMle,
    );
    mcmle_opts.l2_penalty = 1e-2;
    mcmle_opts.mcmc_phases = 2;
    mcmle_opts.mcmc_burn_in = 300;
    mcmle_opts.mcmc_samples = 256;
    mcmle_opts.mcmc_interval = 16;
    mcmle_opts.mcmc_chains = 8;
    mcmle_opts.seed = 2026;
    let ref_mcmle = ref_graph.ergm_fit_with(&mcmle_opts, ErgmOptions::new())?;

    // Single chain needs ~2 KB row headers + ~4 KB edge guards + ~4 KB draw table + ~6 KB SimpleErgmGraph.
    // Setting usable allowance to `tight_base + 22 KB` rejects 8 simultaneous chains (>48 KB) while
    // admitting smaller waves without altering chain count, samples, or PRNG streams!
    tight_budget.set_limit(
        Resource::Host,
        Some(((tight_base + 22_528) * 5).div_ceil(4)),
    )?;
    let wave_mcmle = tight_graph.ergm_fit_with(&mcmle_opts, ErgmOptions::new())?;
    assert_eq!(wave_mcmle.method_used, ref_mcmle.method_used);
    assert_eq!(wave_mcmle.precision_note, ref_mcmle.precision_note);
    assert_eq!(wave_mcmle.evaluated_dyads, ref_mcmle.evaluated_dyads);
    assert_eq!(wave_mcmle.iterations, ref_mcmle.iterations);
    assert_eq!(wave_mcmle.converged, ref_mcmle.converged);
    assert_eq!(wave_mcmle.degeneracy_warning, ref_mcmle.degeneracy_warning);
    assert!((wave_mcmle.log_likelihood - ref_mcmle.log_likelihood).abs() < 1e-12);
    for (a, b) in wave_mcmle.estimates.iter().zip(&ref_mcmle.estimates) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.observed_stat, b.observed_stat);
        assert!((a.theta - b.theta).abs() < 1e-12);
        assert!((a.std_error - b.std_error).abs() < 1e-12);
        assert!((a.mcmc_t_ratio.unwrap() - b.mcmc_t_ratio.unwrap()).abs() < 1e-12);
        assert!((a.mcmc_lag1_autocorr.unwrap() - b.mcmc_lag1_autocorr.unwrap()).abs() < 1e-12);
        assert!((a.mcmc_ess.unwrap() - b.mcmc_ess.unwrap()).abs() < 1e-12);
    }
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        tight_base
    );

    let mut gof_opts = ErgmGofOpts::new(
        mcmle_opts.terms.clone(),
        ref_mcmle.estimates.iter().map(|e| e.theta).collect(),
    );
    gof_opts.nsim = 24;
    gof_opts.burn_in = 200;
    gof_opts.interval = 16;
    gof_opts.mcmc_chains = 8;
    gof_opts.seed = 909;
    let ref_gof = ref_graph.ergm_gof_with(&gof_opts, ErgmOptions::new())?;
    tight_budget.set_limit(
        Resource::Host,
        Some(((tight_base + 30_720) * 5).div_ceil(4)),
    )?;
    let wave_gof = tight_graph.ergm_gof_with(&gof_opts, ErgmOptions::new())?;
    assert_eq!(*wave_gof, *ref_gof);
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        tight_base
    );

    // 4. Dynamic mid-chain edge expansion exceeding budget during `ergm_simulate` (starting sparse,
    //    driving density toward clique with `theta_edges = +12.0` where clique needs ~2,016 * 40 B = ~80 KB):
    //    fails cleanly mid-TNT with `BudgetExceeded` and leaves `reserved_bytes == tight_base`!
    let mut dense_sim = ErgmSimulateOpts::new(vec![ErgmTerm::Edges], vec![12.0]);
    dense_sim.start_from_observed = true;
    dense_sim.burn_in = 5_000;
    dense_sim.seed = 7;
    tight_budget.set_limit(
        Resource::Host,
        Some(((tight_base + 18_432) * 5).div_ceil(4)),
    )?;
    assert!(matches!(
        tight_graph.ergm_simulate_with(&dense_sim, ErgmOptions::new()),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        tight_base
    );

    // Raising budget afterwards allows the exact same dense simulation to succeed!
    tight_budget.set_limit(Resource::Host, Some(4 << 20))?;
    let sim_ok = tight_graph.ergm_simulate_with(&dense_sim, ErgmOptions::new())?;
    assert!(sim_ok.num_edges() > edges.len() * 2);
    drop(sim_ok);
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        tight_base
    );
    Ok(())
}

#[test]
fn explicit_gpu_and_malformed_ergm_registrations_fail_fast() -> Result<()> {
    let graph = tg::import_edges(Some(6), &[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], false)?;
    let fit_opts = ErgmFitOpts::new(vec![ErgmTerm::Edges], ErgmMethod::Mple);
    let sim_opts = ErgmSimulateOpts::new(vec![ErgmTerm::Edges], vec![-0.5]);
    let gof_opts = ErgmGofOpts::new(vec![ErgmTerm::Edges], vec![-0.5]);

    for gpu in [Engine::Gpu, Engine::GpuWgpu, Engine::GpuCuda] {
        let run = ErgmOptions::new().with_engine(gpu);
        for res in [
            graph.explain_ergm_fit(&fit_opts, run.clone()).map(|_| ()),
            graph.ergm_fit_with(&fit_opts, run.clone()).map(|_| ()),
            graph.ergm_simulate_with(&sim_opts, run.clone()).map(|_| ()),
            graph.ergm_gof_with(&gof_opts, run).map(|_| ()),
        ] {
            assert!(
                matches!(
                    res,
                    Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
                ),
                "explicit GPU ERGM request must fail fast: {res:?}"
            );
        }
    }

    // Registry validation rejects duplicate or mismatched `Implementation::Ergm` entries.
    struct DummyPlugin {
        entries: Vec<Implementation>,
    }
    impl AnalyticsPlugin for DummyPlugin {
        fn name(&self) -> &str {
            "ergm_contract_validation_test"
        }
        fn tier(&self) -> BackendTier {
            BackendTier::ExternalPlugin
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn supports(&self, _: AnalyticsOp, _: BackingKind) -> Support {
            Support::Full
        }
        fn implementations(&self) -> &[Implementation] {
            &self.entries
        }
    }

    let dummy_fit = ErgmKernel {
        contract_version: ERGM_CONTRACT_VERSION,
        name: "dummy_mple",
        op: AnalyticsOp::ErgmFit,
        method: Some(ErgmMethod::Mple),
        entry: ErgmEntry::FitCsr(|_, _, _| Err(Error::Cancelled)),
    };
    let mut bad_version = dummy_fit;
    bad_version.contract_version = 0;

    let mut mismatched_op = dummy_fit;
    mismatched_op.op = AnalyticsOp::ErgmGof;

    let reg = tg::global_registry();
    for bad_entries in [
        vec![Implementation::Ergm(bad_version)],
        vec![Implementation::Ergm(mismatched_op)],
        vec![
            Implementation::Ergm(dummy_fit),
            Implementation::Ergm(dummy_fit),
        ],
    ] {
        assert!(matches!(
            reg.register(BackendPlugins::analytics(Arc::new(DummyPlugin {
                entries: bad_entries
            }))),
            Err(Error::InvalidArgument(_))
        ));
    }
    Ok(())
}
