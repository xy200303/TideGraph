//! Independent edge-list reference, with no access to TG's CSC or paged reader.
use tg_core::artifact::staging_dir;
use tidegraph::CatalogSource;
use tidegraph::{CsrGraph, Engine, Error, Graph, Resource::Host, ResourceBudget, Result};

type Edge = (u32, u32, f32);
const NODES: usize = 67;
const TOL: f32 = 0.0005;
const STEPS: u32 = 12;

fn product(edges: &[Edge], column: &[f64], transpose: bool) -> Vec<f64> {
    let mut result = vec![0.; NODES];
    for &(u, v, w) in edges {
        let (src, dst) = if transpose { (u, v) } else { (v, u) };
        result[dst as usize] += column[src as usize] * f64::from(w);
    }
    result
}

fn normalize(values: &mut [f64]) {
    let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in values {
        *x /= norm;
    }
}

fn l1(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

fn compare(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        assert!((f64::from(x) - y).abs() < 3e-6, "node {i}: {x} vs {y}");
    }
}

fn verify(graph: &Graph, edges: &[Edge]) -> Result<()> {
    let initial = 1. / (NODES as f64).sqrt();
    let hits = graph.hits_on(STEPS, TOL, Engine::Cpu)?;
    let mut hubs = vec![initial; NODES];
    let mut auth = hubs.clone();
    for i in 1..=STEPS {
        let mut next_a = product(edges, &hubs, true);
        normalize(&mut next_a);
        let mut next_h = product(edges, &next_a, false);
        normalize(&mut next_h);
        let diff = l1(&auth, &next_a) + l1(&hubs, &next_h);
        if diff <= f64::from(TOL) || i == STEPS {
            assert_eq!(hits.iterations, i);
            assert!((f64::from(hits.residual_l1) - diff).abs() < 5e-6);
            compare(&hits.hubs, &next_h);
            compare(&hits.authorities, &next_a);
            break;
        }
        auth = next_a;
        hubs = next_h;
    }
    drop(hits);

    for katz in [false, true] {
        let mut current = vec![if katz { 0. } else { initial }; NODES];
        let result = if katz {
            graph.katz_centrality_on(0.03125, 0.75, STEPS, TOL, Engine::Cpu)?
        } else {
            graph.eigenvector_centrality_on(STEPS, TOL, Engine::Cpu)?
        };
        for i in 1..=STEPS {
            let mut next = product(edges, &current, true);
            if katz {
                for x in &mut next {
                    *x = 0.03125 * *x + 0.75;
                }
            } else {
                normalize(&mut next);
            }
            let diff = l1(&next, &current);
            if diff <= f64::from(TOL) || i == STEPS {
                assert_eq!(result.iterations, i);
                assert!((f64::from(result.residual_l1) - diff).abs() < 5e-6);
                if katz {
                    normalize(&mut next);
                }
                compare(&result.scores, &next);
                break;
            }
            current = next;
        }
    }
    Ok(())
}

#[test]
fn directed_hub_across_pages_preserves_both_hits_directions_and_iteration_order() -> Result<()> {
    // Two isolates, a self-loop, unequal parallel weights, and a heavy row.
    let mut edges = vec![(0, 0, 0.5), (0, 1, 0.25), (64, 0, 2.)];
    for v in 1..=64u32 {
        edges.push((0, v, 1.));
        edges.push((v, v & (v - 1), 0.5));
    }
    let graph = Graph::from_csr(CsrGraph::from_edges(Some(NODES), &edges, true)?);
    verify(&graph, &edges)?;
    let root = staging_dir(&std::env::temp_dir())?;
    let ipc = root.join("graph");
    let graphar = root.join("ar");
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&graphar, 16)?;
    for source in [
        CatalogSource::Ipc {
            prefix: &ipc,
            chunk_nodes: 16,
        },
        CatalogSource::GraphAr { root_dir: &graphar },
    ] {
        let index = source.mount_bytes(source.index_bytes()?)?;
        let budget = ResourceBudget::new("spectral", [(Host, 1 << 25)]);
        let disk = source.open()?.retain_mount(
            budget.reserve(&[(Host, index)])?,
            index,
            budget.clone(),
        )?;
        let single = disk.single_window_bytes()?;
        let minimum = disk.fit_sweep(0)?.window_bytes();
        let one = disk.fit_sweep(single)?;
        assert!(!one.prefetch() && one.page_entries().is_none());
        assert_eq!(one.window_bytes(), single);
        assert!(disk.fit_sweep(2 * single)?.prefetch());
        assert_eq!(disk.fit_sweep(minimum)?.page_entries(), Some(1));
        let mounted = Graph::from_catalog(disk);
        for window in [minimum, single, 2 * single] {
            let peak = index + 12 * NODES + window;
            budget.set_limit(Host, Some((peak * 5).div_ceil(4)))?;
            verify(&mounted, &edges)?;
            assert_eq!(budget.usage(Host)?.reserved_bytes, index);
            assert_eq!(budget.usage(Host)?.peak_bytes, peak);
        }
        drop(mounted);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn native_registration_checks_layout_version_and_private_columns() -> Result<()> {
    use std::sync::Arc;
    use tidegraph::{
        self as tg, Implementation,
        spectral::{self, Entry, Kernel, Work},
    };
    struct External(Vec<Implementation>);
    impl tg::AnalyticsPlugin for External {
        fn name(&self) -> &str {
            "spectral-parity"
        }
        fn tier(&self) -> tg::BackendTier {
            tg::BackendTier::LocalCpu
        }
        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }
        fn supports(&self, _: tg::AnalyticsOp, _: tg::BackingKind) -> tg::Support {
            tg::Support::Full
        }
        fn implementations(&self) -> &[Implementation] {
            &self.0
        }
    }

    let stream = Kernel {
        name: "external_hits_ooc_stream",
        contract_version: spectral::CONTRACT_VERSION,
        entry: Entry::Stream(|_, _, _| panic!("stream kernel received a resident graph")),
    };
    let register = |entries| tg::register_analytics_plugin(Arc::new(External(entries)));
    let invalid = Implementation::Hits(Kernel {
        contract_version: 0,
        ..stream
    });
    let disk = Implementation::Hits(stream);
    assert!(matches!(
        register(vec![invalid]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        register(vec![disk, disk]),
        Err(Error::InvalidArgument(_))
    ));

    let graph = tg::import_edges(Some(2), &[(0, 1, 1.)], true)?;
    let owner = register(vec![disk])?;
    let engine = Engine::named(owner.name());
    assert!(matches!(graph.hits_on(1, TOL, engine.clone()),
        Err(Error::BackendUnsupported { reason, .. }) if reason.contains("missing spectral kernel")));
    assert!(tg::unregister_plugin(&owner));

    let pull = Implementation::Hits(Kernel {
        name: "invalid_hits_cpu",
        entry: Entry::Pull(|_, _, _, columns| {
            columns[0].clear();
            Ok(Work::default())
        }),
        ..stream
    });
    let owner = register(vec![pull, disk])?;
    assert!(matches!(graph.hits_on(1, TOL, engine.clone()),
        Err(Error::Internal(reason)) if reason.contains("resized")));
    assert!(tg::unregister_plugin(&owner));
    assert!(matches!(
        graph.hits_on(1, TOL, engine),
        Err(Error::BackendNotAvailable { .. })
    ));
    Ok(())
}

#[test]
fn empty_inputs_and_bad_parameters_do_not_create_spurious_scores() -> Result<()> {
    for nodes in [0, 5] {
        let graph = Graph::from_csr(CsrGraph::from_edges(Some(nodes), &[], true)?);
        assert!(matches!(
            graph.katz_centrality_on(f32::NAN, 1., 2, TOL, Engine::Cpu),
            Err(Error::InvalidArgument(_))
        ));
        assert!(graph.as_csr()?.cached_incoming_csc().is_none());
        let hits = graph.hits_on(STEPS, TOL, Engine::Cpu)?;
        assert_eq!(hits.iterations, if nodes == 0 { 0 } else { 2 });
        assert_eq!(hits.residual_l1, 0.);
        assert_eq!(hits.hubs, vec![0.; nodes]);
        assert_eq!(hits.authorities, vec![0.; nodes]);
        let eig = graph.eigenvector_centrality_on(STEPS, TOL, Engine::Cpu)?;
        assert_eq!(eig.iterations, u32::from(nodes > 0));
        assert_eq!(eig.scores, vec![0.; nodes]);
        assert_eq!(eig.residual_l1, 0.);
        let katz = graph.katz_centrality_on(0.1, 0., STEPS, TOL, Engine::Cpu)?;
        assert_eq!(katz.iterations, u32::from(nodes > 0));
        assert_eq!(katz.scores, vec![0.; nodes]);
        #[cfg(not(feature = "gpu"))]
        assert!(matches!(
            graph.hits_on(1, TOL, Engine::Gpu),
            Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
        ));
    }
    Ok(())
}
