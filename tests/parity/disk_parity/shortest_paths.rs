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
    // MAX includes the last edge in the light pass, so no heavy phase or
    // settled set is needed. Keep the same distance oracle for both paths.
    for delta in [0., 1., tiny / 2., f32::MIN_POSITIVE, f32::MAX] {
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
            disk.validate_sssp_engine(delta, Engine::Cpu),
            Err(tg::Error::InvalidArgument(_))
        ));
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

fn serial_brandes_reference(
    n: usize,
    edges: &[(u32, u32, f32)],
    directed: bool,
    k_samples: Option<usize>,
    normalized: bool,
) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let mut adj = vec![Vec::<usize>::new(); n];
    for &(u, v, _) in edges {
        adj[u as usize].push(v as usize);
        if !directed && u != v {
            adj[v as usize].push(u as usize);
        }
    }
    for row in &mut adj {
        row.sort_unstable();
    }
    let pivots: Vec<usize> = match k_samples {
        None => (0..n).collect(),
        Some(k) if k >= n => (0..n).collect(),
        Some(0) => Vec::new(),
        Some(k) => {
            let step = (n as f64) / (k as f64);
            let mut p: Vec<usize> = (0..k)
                .map(|i| ((i as f64 * step).floor() as usize).min(n - 1))
                .collect();
            p.sort_unstable();
            p.dedup();
            p
        }
    };
    let mut total = vec![0.0_f64; n];
    let mut order = Vec::with_capacity(n);
    let mut dist = vec![-1_i32; n];
    let mut sigma = vec![0.0_f64; n];
    let mut delta = vec![0.0_f64; n];
    let mut preds = vec![Vec::<usize>::new(); n];

    for &s in &pivots {
        order.clear();
        dist.fill(-1);
        sigma.fill(0.0);
        delta.fill(0.0);
        for p in &mut preds {
            p.clear();
        }
        dist[s] = 0;
        sigma[s] = 1.0;
        order.push(s);
        let mut head = 0_usize;
        while head < order.len() {
            let v = order[head];
            head += 1;
            let dv = dist[v];
            for &w in &adj[v] {
                if dist[w] < 0 {
                    dist[w] = dv + 1;
                    order.push(w);
                }
                if dist[w] == dv + 1 {
                    sigma[w] += sigma[v];
                    preds[w].push(v);
                }
            }
        }
        for &w in order.iter().rev() {
            for &v in &preds[w] {
                delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w]);
            }
            if w != s {
                total[w] += delta[w];
            }
        }
    }

    let mut scale = (n as f64) / (pivots.len() as f64);
    if !directed {
        scale *= 0.5;
    }
    if normalized && n > 2 {
        let denom = if directed {
            (n - 1) as f64 * (n - 2) as f64
        } else {
            (n - 1) as f64 * (n - 2) as f64 * 0.5
        };
        scale /= denom;
    }
    total.into_iter().map(|v| (v * scale) as f32).collect()
}

#[test]
fn brandes_betweenness_scales_slot_concurrency_by_budget_and_matches_serial_reference() -> Result<()>
{
    use tg::{
        BatchOptions, CancellationToken, CsrGraph, Error, Graph, Resource::Host, ResourceBudget,
    };

    // 1. Exact Issue #12 reproduction: 1,024-node chain graph with 0 B free headroom MUST reject
    //    `betweenness_centrality_on` with `BudgetExceeded` and leave `reserved_bytes == base`.
    let n = 1024usize;
    let chain_edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();
    let csr = CsrGraph::from_edges(Some(n), &chain_edges, false)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("brandes-chain", [(Host, 16 << 20)]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let set_free = |free: usize| budget.set_limit(Host, Some(((base + free) * 5).div_ceil(4)));

    set_free(0)?;
    assert!(budget.reserve(&[(Host, 1)]).is_err());
    assert!(matches!(
        g.betweenness_centrality_on(Some(4), true, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    let out_bytes = n * size_of::<f32>(); // 4,096 B
    let pivots_bytes = 4 * size_of::<u32>(); // 16 B for `Some(4)`
    let one_slot_bytes = n * (size_of::<u32>() + size_of::<i32>() + 3 * size_of::<f64>()); // 32 * N = 32,768 B
    let exact_one_slot_ws = out_bytes + pivots_bytes + one_slot_bytes; // 36,880 B

    // 1 byte short of 1 slot -> rejected cleanly without reducing `k_samples` or leaking bytes!
    set_free(exact_one_slot_ws - 1)?;
    assert!(matches!(
        g.betweenness_centrality_on(Some(4), true, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Exact 1-slot budget: succeeds sequentially reusing 1 slot across all 4 pivots!
    let opts_cpu = BatchOptions {
        engine: Some(Engine::Cpu),
        ..BatchOptions::default()
    };
    set_free(exact_one_slot_ws)?;
    let (scores_1, stats_1) = g.betweenness_centrality_with(Some(4), true, &opts_cpu)?;
    assert_eq!(stats_1.pivots_evaluated, 4);
    assert_eq!(stats_1.slots_initialized, 1);
    assert_eq!(stats_1.max_live_slots, 1);
    assert_eq!(scores_1.len(), n);
    // While `scores_1` is alive, ONLY `out_bytes` (`4,096 B`) remains reserved!
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + out_bytes);
    let expected_chain_k4 = serial_brandes_reference(n, &chain_edges, false, Some(4), true);
    for (i, (&got, &exp)) in scores_1.iter().zip(&expected_chain_k4).enumerate() {
        assert!(
            (got - exp).abs() < 1e-6,
            "chain 1-slot vertex {i}: got={got}, exp={exp}"
        );
    }
    drop(scores_1);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Exact 2-slot budget: admits at most 2 simultaneously live slots, matches 1-slot scores
    // to `< 1e-6`, and holds only `4,096 B` after returning.
    let exact_two_slot_ws = out_bytes + pivots_bytes + 2 * one_slot_bytes;
    set_free(exact_two_slot_ws)?;
    let (scores_2, stats_2) = g.betweenness_centrality_with(Some(4), true, &opts_cpu)?;
    assert_eq!(stats_2.pivots_evaluated, 4);
    assert_eq!(stats_2.slots_initialized, stats_2.max_live_slots);
    assert!((1..=2).contains(&stats_2.slots_initialized));
    for (i, (&got, &exp)) in scores_2.iter().zip(&expected_chain_k4).enumerate() {
        assert!(
            (got - exp).abs() < 1e-6,
            "chain 2-slot vertex {i}: got={got}, exp={exp}"
        );
    }
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + out_bytes);

    // Generous budget with 32 pivots: never allocates more slots than `min(num_threads, pivots)`!
    budget.set_limit(Host, Some(16 << 20))?;
    let (scores_32, stats_32) = g.betweenness_centrality_with(Some(32), true, &opts_cpu)?;
    assert_eq!(stats_32.pivots_evaluated, 32);
    assert_eq!(stats_32.slots_initialized, stats_32.max_live_slots);
    assert!((1..=32).contains(&stats_32.slots_initialized));
    assert_eq!(stats_2.slots_initialized, stats_32.slots_initialized.min(2));
    // Both `scores_2` and `scores_32` live simultaneously -> `2 * 4,096 = 8,192 B` retained!
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 2 * out_bytes);
    drop((scores_2, scores_32));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Cancellation releases all reservations cleanly.
    let cancel = CancellationToken::default();
    cancel.cancel();
    let opts_cancelled = BatchOptions {
        engine: Some(Engine::Cpu),
        cancellation: cancel,
        ..BatchOptions::default()
    };
    assert!(matches!(
        g.betweenness_centrality_with(None, true, &opts_cancelled),
        Err(Error::Cancelled)
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // 2. Disconnected multi-component graph + skewed power-law hub graph (directed & undirected,
    //    normalized & unnormalized, exact & sampled, resident & DiskScanned) vs serial reference.
    let disc_n = 96usize;
    let mut disc_edges = Vec::new();
    // Component A: skewed hub 0 + 30 spokes + shortcuts; Component B: 20-node ladder; Component C: isolated nodes.
    for v in 1..31u32 {
        disc_edges.push((0, v, 1.0));
        if v % 2 == 0 && v + 1 < 31 {
            disc_edges.push((v, v + 1, 1.0));
        }
        if v % 5 == 0 {
            disc_edges.push((v, 1, 1.0));
        }
    }
    for u in 40..59u32 {
        disc_edges.push((u, u + 1, 1.0));
        if u + 2 < 60 {
            disc_edges.push((u, u + 2, 1.0));
        }
    }

    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    for directed in [false, true] {
        let mem_g = tg::import_edges(Some(disc_n), &disc_edges, directed)?;
        let ipc_path = root.join(if directed { "disc_dir" } else { "disc_undir" });
        mem_g.export_ipc(&ipc_path)?;
        let disk_g = tg::import_ipc(&ipc_path, 16, tg::LoadMode::Lazy)?;

        for normalized in [false, true] {
            for k_opt in [None, Some(15)] {
                let expected =
                    serial_brandes_reference(disc_n, &disc_edges, directed, k_opt, normalized);
                let got_mem = mem_g.betweenness_centrality_on(k_opt, normalized, Engine::Cpu)?;
                let (got_disk, stats) =
                    disk_g.betweenness_centrality_with(k_opt, normalized, &opts_cpu)?;
                assert_eq!(stats.pivots_evaluated, k_opt.unwrap_or(disc_n));
                assert_eq!(stats.slots_initialized, 1);
                for u in 0..disc_n {
                    let tol = expected[u].abs().max(1.0) * 1e-5;
                    assert!(
                        (got_mem[u] - expected[u]).abs() <= tol,
                        "directed={directed} norm={normalized} k={k_opt:?} mem[{u}]={} exp={}",
                        got_mem[u],
                        expected[u]
                    );
                    assert!(
                        (got_disk[u] - expected[u]).abs() <= tol,
                        "directed={directed} norm={normalized} k={k_opt:?} disk[{u}]={} exp={}",
                        got_disk[u],
                        expected[u]
                    );
                }
            }
        }
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn brandes_optional_slots_leave_the_warm_incoming_index_in_place() -> Result<()> {
    use tg::{BatchOptions, CsrGraph, Graph, Resource::Host, ResourceBudget};
    let n = 1024;
    let edges = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect::<Vec<_>>();
    let csr = CsrGraph::from_edges(Some(n), &edges, true)?;
    let budget = ResourceBudget::new("brandes-warm-csc", [(Host, 16 << 20)]);
    let base = csr.estimated_heap_bytes();
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let csr = graph.as_csr()?;
    drop(csr.incoming_csc()?);
    let cached = base + csr.incoming_csc_bytes()?;
    let minimum = cached + 36 * n + 2 * size_of::<u32>();
    budget.set_limit(Host, Some((minimum * 5).div_ceil(4)))?;
    let opts = BatchOptions {
        engine: Some(Engine::Cpu),
        ..Default::default()
    };
    let (scores, stats) = graph.betweenness_centrality_with(Some(2), true, &opts)?;
    assert_eq!(stats.slots_initialized, 1);
    assert_eq!(stats.pivots_evaluated, 2);
    assert!(csr.cached_incoming_csc().is_some());
    let expected = serial_brandes_reference(n, &edges, true, Some(2), true);
    for (&a, b) in scores.iter().zip(expected) {
        assert!((a - b).abs() < 1e-6);
    }
    drop(scores);
    assert_eq!(budget.usage(Host)?.reserved_bytes, cached);
    drop(graph);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}
