use super::{Engine, Result, tg};

// Exact binary fractions. A direct edge is improved by less than 1e-7
// after the first frontier has run. Check propagation through zero weights,
// both regular rows and a cooperative GPU row, and a very distant bucket.
#[test]
fn strict_relaxation_and_sparse_bucket_range() -> Result<()> {
    let tiny = 2f32.powi(-26);
    let n = 4200;
    let mut edges = vec![
        (0, 1400, tiny),
        (0, 2800, tiny * 3.),
        (0, 2801, tiny * 3.),
        (1400, 2800, tiny),
        (1400, 2801, tiny),
        (2800, 2802, 0.),
        (2801, 2803, 0.),
        (2803, 2801, 0.),
        (0, 1398, f32::MAX),
        (1398, 1399, 0.),
    ];
    edges.extend((1..=128).map(|u| (u, 2800, 1.)));
    let mut expected = vec![f32::INFINITY; n];
    expected[0] = 0.;
    expected[1400] = tiny;
    expected[2800..2804].fill(2. * tiny);
    expected[1398..1400].fill(f32::MAX);
    let graph = tg::import_edges(Some(n), &edges, true)?;
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("paths");
    graph.export_ipc(&prefix)?;
    let disk = tg::import_ipc(&prefix, 1024, tg::LoadMode::Lazy)?;
    let mesh = tg::register_inproc_cluster_with_engine(3, Some("sssp-strict"), Engine::Cpu)?;
    let check = |g: &tg::Graph, delta: f32, engine: Engine| -> Result<()> {
        let got = g.sssp_on(0, delta, engine.clone())?;
        assert_eq!(got.len(), n);
        for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "{engine:?} step {delta} vertex {i}");
        }
        Ok(())
    };
    for delta in [0., 1., tiny / 2., f32::MIN_POSITIVE] {
        check(&graph, delta, Engine::Cpu)?;
    }
    for g in [&graph, &disk] {
        check(g, 0., Engine::Cpu)?;
        check(g, 1., mesh.engine())?;
        if tg::has_wgpu_backend() {
            check(g, 1., Engine::GpuWgpu)?;
        }
    }
    assert!(mesh.unregister());
    if tg::has_wgpu_backend() {
        let gpu =
            tg::register_inproc_cluster_with_engine(3, Some("sssp-strict-wgpu"), Engine::GpuWgpu)?;
        check(&graph, 1., gpu.engine())?;
        assert!(gpu.unregister());
    }
    for delta in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            graph.sssp_on(0, delta, Engine::Cpu),
            Err(tg::Error::InvalidArgument(_))
        ));
    }
    if tg::has_wgpu_backend() {
        let single = tg::import_edges(Some(1), &[(0, 0, -1.)], true)?;
        let path = root.join("single");
        single.export_ipc(&path)?;
        let bad = tg::import_ipc(&path, 1, tg::LoadMode::Lazy)?;
        assert!(matches!(
            bad.sssp_on(0, 1., Engine::GpuWgpu),
            Err(tg::Error::InvalidArgument(_))
        ));
    }
    drop(disk);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn astar_dynamic_workspace_grows_frontier_and_cleans_up_on_budget_denial() -> Result<()> {
    use tg::{CsrGraph, Error, Graph, Resource::Host, ResourceBudget};

    // Super-hub 0 fans out to 256 spokes (1..=256) with decreasing weights so the frontier queue
    // grows dynamically across hub relaxations, while spoke 256 leads along a 16-hop chain to target.
    let n = 273usize;
    let target = (n - 1) as u32;
    let mut edges = Vec::new();
    for v in 1..=256u32 {
        edges.push((0, v, 300.0 - v as f32));
        edges.push((v, target, 1000.0));
    }
    for u in 256..target {
        edges.push((u, u + 1, 1.0));
    }

    let csr = CsrGraph::from_edges(Some(n), &edges, true)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("astar-dynamic", [(Host, 8 << 20)]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let set_free = |free: usize| budget.set_limit(Host, Some(((base + free) * 5).div_ceil(4)));

    // 1. Zero headroom rejects before allocating state arrays and leaves zero residue.
    set_free(0)?;
    assert!(matches!(
        g.astar_with_heuristic_on(0, target, |_| 0.0, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // 2. Enough headroom for `g_score` (4N) + `parent` (4N) + `closed` (N) = 9N bytes,
    // plus 1 initial heap entry (8 B), but NOT enough for the 256-entry hub frontier (2048 B):
    // fails mid-expansion during dynamic PriorityQueue growth and rolls back completely to `base`!
    let fixed_arrays = n * (size_of::<f32>() + size_of::<u32>() + size_of::<u8>());
    set_free(fixed_arrays + 64)?;
    assert!(matches!(
        g.astar_with_heuristic_on(0, target, |_| 0.0, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // 3. Sufficient headroom admits dynamic frontier growth and dynamic path buffer reconstruction,
    // matches exact shortest path (cost = (300 - 256) + 16 = 60.0), and releases all scratch to `base`.
    set_free(fixed_arrays + 16 * 1024)?;
    let (cost, path) = g
        .astar_with_heuristic_on(0, target, |u| (target - u) as f32 * 0.5, Engine::Cpu)?
        .ok_or_else(|| Error::Internal("expected reachable A* path".into()))?;
    assert!((cost - 60.0).abs() < 1e-5);
    assert_eq!(path.first().copied(), Some(0));
    assert_eq!(path.get(1).copied(), Some(256));
    assert_eq!(path.last().copied(), Some(target));
    assert_eq!(path.len(), 18);
    let held = path.len() * size_of::<u32>();
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + held);
    let single = g
        .astar_with_heuristic_on(0, 0, |_| 0.0, Engine::Cpu)?
        .ok_or_else(|| Error::Internal("missing self path".into()))?
        .1;
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + held + 4);
    drop(single);
    let arrow = path.into_arrow();
    let last = arrow.slice(1, 1);
    drop((g, arrow));
    assert_eq!(last.value(0), 256);
    assert_eq!(budget.usage(Host)?.reserved_bytes, held);
    drop(last);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}
