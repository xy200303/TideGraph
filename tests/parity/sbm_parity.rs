//! Independent dyad enumeration for the fully observed Bernoulli block model.
//! The oracle never reads a CSR row, calls a TG projection or uses a packed index.
use tidegraph::{self as tg, Engine, Error, Result, SbmFitOptions, SbmMethod, SbmUnavailable};

fn opts() -> SbmFitOptions {
    let mut opts = SbmFitOptions::new(SbmMethod::AnalyticMle);
    opts.engine = Some(Engine::Cpu);
    opts
}

const EDGES: &[(u32, u32, f32)] = &[
    (0, 1, 1.),
    (1, 2, 1.),
    (0, 3, 1.),
    (1, 4, 1.),
    (2, 5, 1.),
    (3, 4, 1.),
];
const GROUPS: &[u32] = &[0, 0, 0, 1, 1, 1];

fn compare(
    graph: &tg::Graph,
    edges: &[(u32, u32, f32)],
    labels: &[u32],
    groups: usize,
) -> Result<()> {
    let bound = graph.sbm_groups(labels, groups)?;
    let fit = graph.sbm_fit(&bound, opts())?;
    let n = labels.len();
    assert_eq!(fit.possible_dyads, (n * n - n) as u64 / 2);
    assert_eq!(fit.observed_edges, edges.len() as u64);
    assert_eq!(fit.pairs.len(), groups * (groups + 1) / 2);
    assert_eq!(fit.execution.plan.method, SbmMethod::AnalyticMle);
    assert_eq!(fit.execution.plan.binding.backend, "cpu");
    assert_eq!(
        fit.execution.plan.access == tg::SbmAccess::Chunks,
        graph.is_disk_scanned()
    );
    assert_eq!(
        fit.execution.chunks_read,
        graph.as_disk_catalog_arc().map_or(0, |c| c.num_chunks)
    );
    for a in 0..groups {
        for b in 0..groups {
            let mut total = 0;
            let mut observed = 0;
            for u in 0..n {
                for v in u + 1..n {
                    let (x, y) = (labels[u] as usize, labels[v] as usize);
                    if (x, y) != (a, b) && (x, y) != (b, a) {
                        continue;
                    }
                    total += 1;
                    if edges.iter().any(|&(i, j, _)| {
                        (i as usize, j as usize) == (u, v) || (j as usize, i as usize) == (u, v)
                    }) {
                        observed += 1;
                    }
                }
            }
            let cell = fit
                .pair(a, b)
                .ok_or_else(|| Error::Internal("missing group pair".into()))?;
            assert_eq!(fit.pair(b, a), Some(cell));
            assert_eq!(
                (cell.possible_dyads, cell.observed_edges),
                (total, observed)
            );
            if total == 0 {
                assert_eq!(cell.probability, None);
                assert_eq!(cell.reason, Some(SbmUnavailable::NoDyads));
            } else {
                assert!(
                    cell.probability
                        .is_some_and(|p| (p - observed as f64 / total as f64).abs() <= 1e-12)
                );
                assert_eq!(cell.reason, None);
            }
        }
    }
    assert_eq!(fit.pair(groups, 0), None);
    Ok(())
}

#[test]
fn six_nodes_permutations_and_zero_denominators() -> Result<()> {
    let graph = tg::import_edges(Some(6), EDGES, false)?;
    compare(&graph, EDGES, GROUPS, 2)?;
    let fit = graph.sbm_fit(&graph.sbm_groups(GROUPS, 2)?, opts())?;
    assert_eq!(fit.group_sizes, [3, 3]);
    assert_eq!(
        fit.pairs.iter().map(|p| p.probability).collect::<Vec<_>>(),
        [Some(2. / 3.), Some(1. / 3.), Some(1. / 3.)]
    );
    let json: serde_json::Value = serde_json::from_str(&fit.to_json()?)?;
    assert_eq!(json["execution"]["plan"]["method"], "analytic_mle");
    compare(&graph, EDGES, &[1, 1, 1, 0, 0, 0], 2)?;
    let perm = [1, 5, 0, 2, 4, 3];
    let moved = EDGES
        .iter()
        .map(|&(a, b, w)| (perm[a as usize], perm[b as usize], w))
        .collect::<Vec<_>>();
    let mut labels = [0u32; 6];
    for (u, &v) in perm.iter().enumerate() {
        labels[v as usize] = GROUPS[u];
    }
    let permuted = tg::import_edges(Some(6), &moved, false)?;
    compare(&permuted, &moved, &labels, 2)?;
    assert_eq!(
        permuted
            .sbm_fit(&permuted.sbm_groups(&labels, 2)?, opts())?
            .pairs,
        fit.pairs
    );
    let isolated = tg::import_edges(Some(7), EDGES, false)?;
    compare(&isolated, EDGES, &[0, 0, 0, 1, 1, 1, 2], 4)?;
    compare(&tg::import_edges(Some(1), &[], false)?, &[], &[0], 1)?;
    compare(&tg::import_edges(Some(0), &[], false)?, &[], &[], 2)?;
    let unsorted = tg_core::CsrGraph::new_with_direction(
        4,
        vec![0, 2, 3, 4, 4],
        vec![2, 1, 0, 0],
        vec![1.; 4],
        false,
    )?;
    compare(
        &tg::Graph::from_csr(unsorted),
        &[(0, 1, 1.), (0, 2, 1.)],
        &[0, 0, 1, 1],
        2,
    )?;
    assert_eq!("analytic_mle".parse::<SbmMethod>()?, SbmMethod::AnalyticMle);
    assert!("auto".parse::<SbmMethod>().is_err());
    Ok(())
}

#[test]
fn every_four_node_graph_and_two_group_assignment() -> Result<()> {
    for bits in 0u32..64 {
        let mut edge = 0;
        let mut edges = Vec::new();
        for u in 0..4 {
            for v in u + 1..4 {
                if bits & (1 << edge) != 0 {
                    edges.push((u, v, 1.));
                }
                edge += 1;
            }
        }
        let graph = tg::import_edges(Some(4), &edges, false)?;
        for groups in 0u32..16 {
            let labels = [0, 1, 2, 3].map(|u| (groups >> u) & 1u32);
            compare(&graph, &edges, &labels, 2)?;
        }
    }
    Ok(())
}

#[test]
fn disk_scan_with_zero_materialization_and_invalid_inputs() -> Result<()> {
    const CHILD: &str = "TG_SBM_SUBPROCESS";
    if std::env::var_os(CHILD).is_none() {
        let child = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "disk_scan_with_zero_materialization_and_invalid_inputs",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
            .output()?;
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "{} {}",
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
        return Ok(());
    }
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let mut star = Vec::new();
    for v in 1u32..66 {
        star.push(((v & (v - 1)) / 2, v, 1.));
        if v > 1 && (v & (v - 1)) / 2 != 0 {
            star.push((0, v, 1.));
        }
    }
    let labels: Vec<u32> = (0..67).map(|i| i % 3).collect();
    let sources = [
        ("six", tg::import_edges(Some(6), EDGES, false)?),
        ("hub", tg::import_edges(Some(67), &star, false)?),
        ("directed", tg::import_edges(Some(6), EDGES, true)?),
        (
            "temporal",
            tg::import_temporal_edges(Some(6), &[(0, 1, 1., 42)], false)?,
        ),
        ("loop", tg::import_edges(Some(6), &[(2, 2, 1.)], false)?),
        (
            "parallel",
            tg::import_edges(Some(6), &[(0, 1, 1.), (1, 0, 1.)], false)?,
        ),
        (
            "weighted",
            tg::import_edges(Some(6), &[(1, 0, 0.5)], false)?,
        ),
    ];
    for (case, mem) in sources {
        let dir = root.join(case);
        let prefix = dir.join("snapshot");
        mem.export_graphar(&dir, 5)?;
        mem.export_ipc(&prefix)?;
        for graph in [
            mem,
            tg::import_ipc(&prefix, 2, tg::LoadMode::Lazy)?,
            tg::import_graphar(&dir, tg::LoadMode::Lazy)?,
        ] {
            assert_eq!(graph.has_timestamps(), case == "temporal");
            match case {
                "six" => compare(&graph, EDGES, GROUPS, 2)?,
                "hub" => compare(&graph, &star, &labels, 3)?,
                _ => {
                    let groups = graph.sbm_groups(GROUPS, 2)?;
                    if matches!(case, "directed" | "temporal" | "loop") {
                        assert!(
                            matches!(
                                graph.explain_sbm_fit(&groups, opts()),
                                Err(Error::InvalidArgument(_))
                            ),
                            "{case}"
                        );
                    }
                    assert!(
                        matches!(
                            graph.sbm_fit(&groups, opts()),
                            Err(Error::InvalidArgument(_))
                        ),
                        "{case}"
                    );
                }
            }
        }
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn group_columns_are_snapshot_bound_and_engines_are_strict() -> Result<()> {
    let mut graph = tg::import_edges(Some(6), EDGES, false)?;
    let groups = graph.sbm_groups(GROUPS, 2)?;
    assert!(graph.sbm_groups(&GROUPS[1..], 2).is_err());
    assert!(graph.sbm_groups(&[0, 0, 0, 1, 1, u32::MAX], 2).is_err());
    assert!(graph.sbm_groups(GROUPS, 0).is_err());
    assert!(graph.sbm_groups(GROUPS, u32::MAX as usize).is_err());
    let other = tg::import_edges(Some(6), EDGES, false)?;
    assert!(matches!(
        other.explain_sbm_fit(&groups, opts()),
        Err(Error::InvalidArgument(_))
    ));
    let immutable = graph.clone();
    graph.add_edges(&[(0, 5, 1.)])?;
    assert!(matches!(
        graph.sbm_fit(&groups, opts()),
        Err(Error::InvalidArgument(_))
    ));
    graph.compact()?;
    assert!(matches!(
        graph.sbm_fit(&groups, opts()),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(immutable.sbm_fit(&groups, opts())?.observed_edges, 6);
    let _cluster = tg::register_inproc_cluster(2, Some("sbm_test_mesh"))?;
    for engine in [
        Engine::Gpu,
        Engine::named("sbm_test_mesh"),
        Engine::named("not_installed_sbm"),
    ] {
        let mut explicit = opts();
        explicit.engine = Some(engine);
        assert!(matches!(
            immutable.sbm_fit(&groups, explicit),
            Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
        ));
    }
    let mut auto = opts();
    auto.engine = Some(Engine::Auto);
    assert_eq!(
        immutable
            .sbm_fit(&groups, auto)?
            .execution
            .plan
            .binding
            .backend,
        "cpu"
    );
    assert!(serde_json::from_str::<SbmMethod>(r#""auto""#).is_err());
    Ok(())
}

#[test]
fn budget_cancellation_and_result_lifetime() -> Result<()> {
    use tg::Resource::Host;
    let graph = tg::import_edges(Some(6), EDGES, false)?;
    let groups = graph.sbm_groups(GROUPS, 2)?;
    let budget = tg::ResourceBudget::new("sbm-test", [(Host, 0)]);
    let planner = tg::ExecutionPlanner::new(budget.clone());
    let plan = planner.explain_sbm_fit(&graph, &groups, opts())?;
    assert_eq!(plan.memory_watermark_pct, 80);
    assert_eq!(plan.peak_bytes, plan.workspace_bytes + plan.output_bytes);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    budget.set_limit(Host, Some(((plan.output_bytes - 1) * 5).div_ceil(4)))?;
    assert!(matches!(
        planner.run_sbm_fit(&graph, &groups, opts()),
        Err(Error::BudgetExceeded { .. })
    ));
    budget.set_limit(Host, Some((plan.output_bytes * 5).div_ceil(4)))?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert!(plan.output_bytes < plan.peak_bytes);
    let cancelled = opts();
    cancelled.cancellation.cancel();
    assert!(matches!(
        planner.run_sbm_fit(&graph, &groups, cancelled),
        Err(Error::Cancelled)
    ));
    let fit = planner.run_sbm_fit(&graph, &groups, opts())?;
    assert_eq!(budget.usage(Host)?.resident_bytes, plan.output_bytes);
    assert!(matches!(
        planner.run_sbm_fit(&graph, &groups, opts()),
        Err(Error::BudgetExceeded { .. })
    ));
    drop(fit);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    let bad = tg::import_edges(Some(6), &[(0, 1, 0.5)], false)?;
    let labels = bad.sbm_groups(GROUPS, 2)?;
    assert!(matches!(
        planner.run_sbm_fit(&bad, &labels, opts()),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn withdrawing_sbm_leaves_ergm_operational() -> Result<()> {
    use std::sync::Arc;
    use tg::{AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, Implementation, Support};
    const NAME: &str = "isolated_sbm_registration";
    // Only replace a private test backend, never the global CPU registration.
    struct Delegate {
        cpu: Arc<dyn AnalyticsPlugin>,
        entries: Vec<Implementation>,
    }
    impl AnalyticsPlugin for Delegate {
        fn name(&self) -> &str {
            NAME
        }
        fn tier(&self) -> BackendTier {
            BackendTier::ExternalPlugin
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn implementations(&self) -> &[Implementation] {
            &self.entries
        }
        fn supports(&self, op: AnalyticsOp, _: BackingKind) -> Support {
            if op == AnalyticsOp::ErgmFit || (op == AnalyticsOp::SbmFit && !self.entries.is_empty())
            {
                Support::Full
            } else {
                Support::None("unsupported test registration")
            }
        }
        fn ergm_fit(
            &self,
            g: &tg::GraphView<'_>,
            opts: &tg::ErgmFitOpts,
        ) -> Result<tg::ErgmFitResult> {
            self.cpu.ergm_fit(g, opts)
        }
    }
    let graph = tg::import_edges(Some(6), EDGES, false)?;
    let groups = graph.sbm_groups(GROUPS, 2)?;
    let reg = tg::global_registry();
    let (cpu, registered, _) = reg.resolve_sbm(
        &Engine::Cpu,
        SbmMethod::AnalyticMle,
        BackingKind::InMemory,
        graph.num_edges(),
        graph.backend_cache(),
    )?;
    let method = tg::ErgmFitOpts::new(vec![tg::ErgmTerm::Edges], tg::ErgmMethod::Mple);
    let baseline = graph.ergm_fit_on(&method, Engine::Cpu)?;
    let mut requested = opts();
    requested.engine = Some(Engine::named(NAME));
    let bind = |entries: Vec<Implementation>| {
        tg::BackendPlugins::analytics(Arc::new(Delegate {
            cpu: cpu.clone(),
            entries,
        }))
    };
    let good = Implementation::Sbm(registered);
    let mut registration = reg.register(bind(vec![good]))?;
    let fit = graph.sbm_fit(&groups, requested.clone())?;
    assert_eq!(fit.execution.plan.binding.backend, NAME);
    let mut unnamed = registered;
    unnamed.name = "";
    for (rejected, expected) in [
        (vec![Implementation::Sbm(unnamed)], "empty kernel name"),
        (vec![good, good], "duplicate Sbm("),
    ] {
        assert!(matches!(
            reg.replace(&registration, bind(rejected)),
            Err(Error::InvalidArgument(reason)) if reason.contains(NAME) && reason.contains(expected) && reason.contains("AnalyticMle") && reason.contains("InMemory")
        ));
        let run = graph.sbm_fit(&groups, requested.clone())?;
        assert_eq!(
            run.execution.plan.binding.backend_generation,
            registration.generation()
        );
    }
    let stale = registration;
    registration = reg.replace(&stale, bind(Vec::new()))?;
    assert!(!reg.unregister(&stale));
    assert!(matches!(
        graph.sbm_fit(&groups, requested.clone()),
        Err(Error::BackendUnsupported { .. })
    ));
    assert_eq!(graph.ergm_fit_on(&method, Engine::named(NAME))?, baseline);
    let mut cancel = registered;
    cancel.entry = tg::SbmEntry::Csr(|_, _, token| {
        token.cancellation().cancel();
        Err(Error::Cancelled)
    });
    registration = reg.replace(&registration, bind(vec![Implementation::Sbm(cancel)]))?;
    let budget = tg::ResourceBudget::new("cancel", [(tg::Resource::Host, 1 << 20)]);
    let planner = tg::ExecutionPlanner::new(budget.clone());
    assert!(matches!(
        planner.run_sbm_fit(&graph, &groups, requested.clone()),
        Err(Error::Cancelled)
    ));
    assert_eq!(budget.usage(tg::Resource::Host)?.reserved_bytes, 0);
    let mut invalid = registered;
    invalid.entry = tg::SbmEntry::Csr(|_, _, ws| {
        let pairs = [(0, 0, 3, 2), (0, 1, 9, 3), (1, 1, 3, 1)].map(
            |(left, right, possible_dyads, observed_edges)| tg::SbmPair {
                left,
                right,
                possible_dyads,
                observed_edges,
                probability: Some(f64::NAN),
                reason: None,
            },
        );
        Ok(tg::SbmEstimates {
            group_sizes: ws.copy(&[3, 3])?.into_result()?,
            pairs: ws.copy(&pairs)?.into_result()?,
            possible_dyads: 15,
            observed_edges: 6,
        })
    });
    registration = reg.replace(&registration, bind(vec![Implementation::Sbm(invalid)]))?;
    requested.cancellation = tg::CancellationToken::default();
    assert!(matches!(
        planner.run_sbm_fit(&graph, &groups, requested.clone()),
        Err(Error::Internal(_))
    ));
    assert_eq!(budget.usage(tg::Resource::Host)?.reserved_bytes, 0);
    assert!(reg.unregister(&registration));
    assert!(matches!(
        graph.sbm_fit(&groups, requested),
        Err(Error::BackendNotAvailable { .. })
    ));
    Ok(())
}
