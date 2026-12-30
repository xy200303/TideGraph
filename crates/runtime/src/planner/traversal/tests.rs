use super::*;
use tg_backend::traversal::Distance;
use tg_core::{CsrGraph, ResourceBudget, artifact::staging_dir, export_graph_ipc};

#[test]
fn traversals_share_an_evictable_window_and_release_it_on_error() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let ipc = root.join("zigzag");
    // Three blocks. The unit-weight path alternates across them.
    let sequence = [0u32, 3, 6, 1, 4, 7, 2, 5, 8];
    let mut edges: Vec<_> = sequence
        .windows(2)
        .map(|pair| (pair[0], pair[1], 1.))
        .collect();
    edges.extend([(0, 4, 13.), (0, 8, 20.), (0, 3, 2.)]);
    let graph = CsrGraph::from_edges(Some(9), &edges, true)?;
    export_graph_ipc(&graph, &ipc)?;
    {
        let budget = ResourceBudget::new("traversal", [(Host, 1 << 20)]);
        let disk = DiskGraphCatalog::scan_ipc(&ipc, 3)?.retain_mount(
            budget.reserve(&[(Host, 8)])?,
            8,
            budget.clone(),
        )?;
        let full = disk.single_window_bytes()?;
        let min_page = disk.fit_selected_scan(0)?.window_bytes()?;
        let graph = Graph::from_catalog(disk);
        let (dist, io) = graph.shortest_paths(0, 0., Engine::Cpu)?;
        assert_eq!(dist, [0., 3., 6., 1., 4., 7., 2., 5., 8.]);
        assert_eq!((io.reads, io.cache_hits), (6, 3));
        let dist = dist.into_vec();
        let (order, io) = graph.topological_order(Engine::Cpu)?;
        assert_eq!(order, sequence);
        assert_eq!((io.reads, io.cache_hits), (3, 9));
        assert_eq!(budget.usage(Host)?.reserved_bytes, 8 + 9 * 4);
        drop(order);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 8);
        let minimum = 8 + full + 9 * 8;
        budget.set_limit(Host, Some((minimum * 5).div_ceil(4)))?;
        let (plain, io) = graph.topological_order(Engine::Cpu)?;
        assert_eq!(plain, sequence);
        assert_eq!(io.cache_peak_bytes, 0);
        drop(plain);
        assert_eq!(graph.shortest_paths(0, 0., Engine::Cpu)?.0, dist);
        // Fail on queue growth, after admitting the first distance and block.
        let one = 8 + full + 9 * 4 + size_of::<Distance>();
        budget.set_limit(Host, Some((one * 5).div_ceil(4)))?;
        assert!(matches!(
            graph.shortest_paths(0, 0., Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        let (paged, io) = graph.topological_order(Engine::Cpu)?;
        assert_eq!(paged, sequence);
        assert!(io.pages_read > 0);
        drop(paged);
        budget.set_limit(Host, Some(((8 + min_page + 9 * 8 - 1) * 5).div_ceil(4)))?;
        assert!(matches!(
            graph.topological_order(Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, 8);
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn parallel_waves_keep_minima_and_retry_after_heap_rejection() -> Result<()> {
    let n = 4096;
    // Two broad waves with 512 arcs competing for each of 64 destinations.
    // All arcs follow node order. One topological pass is an independent oracle.
    let mut edges = Vec::new();
    for u in 1..=512 {
        edges.push((0, u, (u % 7) as f32 / 8.));
        for v in 513..577 {
            edges.push((u, v, ((u * 17 + v * 13) % 53) as f32 / 8.));
        }
    }
    for u in 513..577 {
        edges.extend([(u, 577, 32.), (u, 578, (577 - u) as f32 / 4.)]);
    }
    edges.extend([(0, 579, 100.), (578, 579, 2.)]);
    edges.sort_unstable_by_key(|e| e.0);
    let mut expected = vec![f32::INFINITY; n];
    expected[0] = 0.;
    for &(u, v, w) in &edges {
        expected[v as usize] = expected[v as usize].min(expected[u as usize] + w);
    }
    let g = CsrGraph::from_edges(Some(n), &edges, true)?;
    let base = g.estimated_heap_bytes();
    let budget = ResourceBudget::new("sssp", [(Host, 4 << 20)]);
    let graph = Graph::from_csr(g.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    for delta in [0., 0.125, 0.5, 1., 7., 1000., f32::MIN_POSITIVE] {
        let got = graph.sssp_on(0, delta, Engine::Cpu)?;
        assert!(got == expected, "delta {delta}");
        assert_eq!(budget.usage(Host)?.reserved_bytes, base + 4 * n);
        drop(got);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    }
    for (delta, bytes) in [(0., 4), (0.125, 21)] {
        // One entry fits. Both algorithms must reject growing the heap.
        let min = base + bytes * n + size_of::<Distance>();
        budget.set_limit(Host, Some((min * 5).div_ceil(4)))?;
        assert!(matches!(
            graph.sssp_on(0, delta, Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        budget.set_limit(Host, Some(4 << 20))?;
        assert!(graph.sssp_on(0, delta, Engine::Cpu)? == expected);
    }
    drop(graph);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}
