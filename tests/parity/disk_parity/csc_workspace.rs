use std::sync::Arc;
use tidegraph::{
    BatchOptions, CsrGraph, Engine, Error, Graph, PageRankParams, Resource::Host, ResourceBudget,
    Result,
};

fn set_capacity(budget: &ResourceBudget, bytes: usize) -> Result<()> {
    budget.set_limit(Host, Some((bytes * 5).div_ceil(4)))
}

fn bounded(csr: CsrGraph) -> Result<(Graph, Arc<ResourceBudget>, usize)> {
    let budget = ResourceBudget::new("csc-parity", [(Host, 1 << 26)]);
    let base = csr.estimated_heap_bytes();
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    Ok((graph, budget, base))
}

#[test]
fn plan_is_read_only_and_pull_admits_shared_and_private_arrays_together() -> Result<()> {
    let n = 512;
    let edges: Vec<_> = (1..n as u32).map(|v| (v, v & (v - 1), 1.0)).collect();
    let (graph, budget, base) = bounded(CsrGraph::from_edges(Some(n), &edges, true)?)?;
    let csr = graph.as_csr()?;
    let csc_bytes = csr.incoming_csc_bytes()?;
    let work = 16 * n + 4 * edges.len();
    set_capacity(&budget, base + csc_bytes + work - 1)?;
    assert!(matches!(graph.pagerank_on(0.5,1,0.,Engine::Cpu),
        Err(Error::BudgetExceeded {resource:Host,requested_bytes,..}) if requested_bytes==csc_bytes+work));
    assert!(csr.cached_incoming_csc().is_none());
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    set_capacity(&budget, base + csc_bytes + work)?;
    let actual = graph.pagerank_on(0.5, 1, 0., Engine::Cpu)?;
    let mut expected = vec![0.5 / n as f32 + 0.5 / (n * n) as f32; n];
    for &(_, v, _) in &edges {
        expected[v as usize] += 0.5 / n as f32;
    }
    assert_eq!(actual.scores, expected);
    assert_eq!(budget.usage(Host)?.peak_bytes, base + csc_bytes + work);
    let pinned = csr.incoming_csc()?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + csc_bytes + 4 * n);
    assert!(matches!(
        graph.pagerank_on(0.5, 1, 0., Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    let scores = actual.scores.into_vec();
    assert_eq!(scores, expected);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + csc_bytes);
    graph.pagerank_on(0.5, 1, 0., Engine::Cpu)?;
    assert!(matches!(graph.ppr_on(&[0],0.5,1,0.,Engine::Cpu),
        Err(Error::BudgetExceeded {resource:Host,requested_bytes,..}) if requested_bytes==work+4*n));
    set_capacity(&budget, base + csc_bytes + work + 4 * n)?;
    let result = graph.ppr_on(&[0], 0.5, 1, 0., Engine::Cpu)?;
    assert_eq!(result.scores[0], 1.0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + csc_bytes + 4 * n);
    drop(result);
    assert!(Arc::ptr_eq(&pinned, &csr.incoming_csc()?));
    set_capacity(&budget, base + csc_bytes)?;
    let params = PageRankParams {
        alpha: 0.5,
        max_iters: 1,
        tol_l1: 0.,
    };
    let opts = BatchOptions {
        engine: Some(Engine::Cpu),
        ..Default::default()
    };
    assert!(matches!(
        graph.explain_pagerank_batches(params, opts.clone()),
        Err(Error::BudgetExceeded { .. })
    ));
    drop(pinned);
    let dry = graph.explain_pagerank_batches(params, opts.clone())?;
    assert_eq!(dry.available_host_bytes, Some(csc_bytes));
    assert!(csr.cached_incoming_csc().is_some());
    let result = graph.pagerank_batches(params, opts, |first, scores| {
        assert_eq!(scores, &expected[first..first + scores.len()]);
        Ok(())
    })?;
    assert_eq!(result.plan.binding.kernel, "pagerank_push_cpu");
    assert!(csr.cached_incoming_csc().is_none());
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(graph);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn hub_push_survives_denied_pull_and_scc_avoids_transpose() -> Result<()> {
    let n = 1025;
    let mut edges = vec![(0, 0, 1.), (0, 1, 2.)];
    for u in 1..=511u32 {
        edges.push((0, u, 1.));
        edges.push((u, 511 + u, 1.));
        edges.push((u, u & (u - 1), 1.));
    }
    edges.push((511, 1024, 1.));
    for directed in [false, true] {
        let (graph, budget, base) = bounded(CsrGraph::from_edges(Some(n), &edges, directed)?)?;
        let csr = graph.as_csr()?;
        let bytes = csr.incoming_csc_bytes()?;
        let mut expected = vec![u32::MAX; n];
        expected[0] = 0;
        expected[1..512].fill(1);
        expected[512..1023].fill(2);
        expected[1024] = 2;
        set_capacity(&budget, base + 4 * n - 1)?;
        assert!(matches!(
            graph.bfs_on(1023, Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        set_capacity(&budget, base + 4 * n)?;
        let isolated = graph.bfs_on(1023, Engine::Cpu)?;
        assert_eq!(isolated[1023], 0);
        assert_eq!(isolated.iter().filter(|&&d| d != u32::MAX).count(), 1);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base + 4 * n);
        drop(isolated);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        assert!(matches!(
            graph.bfs_on(0, Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        set_capacity(&budget, base + 4 * n + 1500)?;
        assert_eq!(graph.bfs_on(0, Engine::Cpu)?, expected);
        assert!(csr.cached_incoming_csc().is_none());
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        // Room for traversal but no additional full index.
        set_capacity(&budget, base + bytes - 1)?;
        assert_eq!(graph.bfs_on(0, Engine::Cpu)?, expected);
        assert!(csr.cached_incoming_csc().is_none());
        let labels = graph.scc_on(Engine::Cpu)?;
        assert!(labels[..512].iter().all(|&v| v == labels[0]));
        assert_eq!(labels[512] == labels[0], !directed);
        assert_ne!(labels[1023], labels[0]);
        assert!(csr.cached_incoming_csc().is_none());
        set_capacity(&budget, base + bytes + 65536)?;
        assert_eq!(graph.bfs_on(0, Engine::Cpu)?, expected);
        assert_eq!(csr.cached_incoming_csc().is_some(), directed);
        assert_eq!(
            budget.release_idle_csc(usize::MAX)?,
            if directed { bytes } else { 0 }
        );
    }
    Ok(())
}

#[test]
fn centralities_share_one_index_and_reserve_only_their_private_columns() -> Result<()> {
    // Every vertex in the directed cycle has one incoming and one outgoing
    // unit edge. Each normalized column is constant, including after one step.
    let n = 513;
    let edges: Vec<_> = (0..n as u32).map(|u| (u, (u + 1) % n as u32, 1.)).collect();
    let (graph, budget, base) = bounded(CsrGraph::from_edges(Some(n), &edges, true)?)?;
    let csr = graph.as_csr()?;
    let shared = base + csr.incoming_csc_bytes()?;
    let column = 4 * n;
    set_capacity(&budget, shared + 2 * column - 1)?;
    assert!(matches!(
        graph.eigenvector_centrality_on(1, 0., Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    assert!(matches!(
        graph.katz_centrality_on(0.1, 1., 1, 0., Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    assert!(csr.cached_incoming_csc().is_none());
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    let check = |v: &[f32]| {
        assert_eq!(v.len(), n);
        let expected = 1.0 / (n as f32).sqrt();
        assert!(v.iter().all(|&x| (x - expected).abs() < 1e-6));
    };
    set_capacity(&budget, shared + 2 * column)?;
    check(&graph.eigenvector_centrality_on(1, 0., Engine::Cpu)?.scores);
    let pinned = csr.incoming_csc()?;
    check(
        &graph
            .katz_centrality_on(0.1, 1., 1, 0., Engine::Cpu)?
            .scores,
    );
    assert_eq!(budget.usage(Host)?.peak_bytes, shared + 2 * column);
    set_capacity(&budget, shared + 3 * column - 1)?;
    assert!(matches!(
        graph.hits_on(1, 0., Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    set_capacity(&budget, shared + 3 * column)?;
    let hit = graph.hits_on(1, 0., Engine::Cpu)?;
    check(&hit.hubs);
    check(&hit.authorities);
    assert!(Arc::ptr_eq(&pinned, &csr.incoming_csc()?));
    assert_eq!(budget.usage(Host)?.peak_bytes, shared + 3 * column);
    assert_eq!(budget.usage(Host)?.reserved_bytes, shared + 2 * column);
    drop(hit.hubs);
    assert_eq!(budget.usage(Host)?.reserved_bytes, shared + column);
    check(&hit.authorities);
    drop(hit.authorities);
    assert_eq!(budget.usage(Host)?.reserved_bytes, shared);
    Ok(())
}

#[test]
fn disk_spectral_outputs_outlive_the_mount_and_return_separate_columns() -> Result<()> {
    use tg_core::{CatalogSource, artifact::staging_dir};
    let root = staging_dir(&std::env::temp_dir())?;
    let ipc = root.join("scores");
    let graphar = root.join("ar");
    let n = 257;
    let edges: Vec<_> = (0..n as u32).map(|u| (u, (u + 1) % n as u32, 1.)).collect();
    let graph = Graph::from_csr(CsrGraph::from_edges(Some(n), &edges, true)?);
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&graphar, 32)?;
    for source in [
        CatalogSource::Ipc {
            prefix: &ipc,
            chunk_nodes: 32,
        },
        CatalogSource::GraphAr { root_dir: &graphar },
    ] {
        let index = source.mount_bytes(source.index_bytes()?)?;
        let budget = ResourceBudget::new("disk scores", [(Host, 1 << 20)]);
        let disk = source.open()?.retain_mount(
            budget.reserve(&[(Host, index)])?,
            index,
            budget.clone(),
        )?;
        let peak = index + disk.fit_sweep(0)?.window_bytes();
        let column = 4 * n;
        let mounted = Graph::from_catalog(disk);
        set_capacity(&budget, peak + 2 * column - 1)?;
        assert!(matches!(
            mounted.eigenvector_centrality_on(1, 0., Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        assert!(matches!(
            mounted.katz_centrality_on(0.1, 1., 1, 0., Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, index);
        set_capacity(&budget, peak + 2 * column)?;
        let eig = mounted.eigenvector_centrality_on(1, 0., Engine::Cpu)?;
        assert_eq!(budget.usage(Host)?.resident_bytes, index + column);
        assert!(matches!(
            mounted.katz_centrality_on(0.1, 1., 1, 0., Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        let reference = eig.scores.into_vec();
        let katz = mounted.katz_centrality_on(0.1, 1., 1, 0., Engine::Cpu)?;
        assert!(
            katz.scores
                .iter()
                .zip(&reference)
                .all(|(x, y)| (x - y).abs() < 1e-6)
        );
        drop(katz);
        set_capacity(&budget, peak + 3 * column - 1)?;
        assert!(matches!(
            mounted.hits_on(1, 0., Engine::Cpu),
            Err(Error::BudgetExceeded { .. })
        ));
        set_capacity(&budget, peak + 3 * column)?;
        let hits = mounted.hits_on(1, 0., Engine::Cpu)?;
        assert_eq!(budget.usage(Host)?.peak_bytes, peak + 3 * column);
        drop(mounted);
        assert_eq!(budget.usage(Host)?.resident_bytes, 2 * column);
        drop(hits.hubs);
        assert_eq!(budget.usage(Host)?.reserved_bytes, column);
        let expected = 1. / (n as f32).sqrt();
        assert!(
            hits.authorities
                .iter()
                .all(|x| (*x - expected).abs() < 1e-6)
        );
        drop(hits.authorities);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn short_bfs_only_holds_the_distance_column() -> Result<()> {
    let n = 4096;
    let edges: Vec<_> = (0..n as u32)
        .flat_map(|u| [1, 23, 1031, 8191].map(|d| (u, (u & !63) + (u + d) % 64, 1.)))
        .collect();
    let (graph, budget, base) = bounded(CsrGraph::from_edges(Some(n), &edges, true)?)?;
    let mut expected = vec![u32::MAX; n];
    expected[0] = 0;
    // Relax the 64-node component independently of the queue implementation.
    for _ in 1..64 {
        for &(u, v, _) in &edges[..64 * 4] {
            expected[v as usize] = expected[v as usize].min(expected[u as usize].saturating_add(1));
        }
    }
    set_capacity(&budget, base + 4 * n - 1)?;
    assert!(matches!(
        graph.bfs_on(0, Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    set_capacity(&budget, base + 4 * n)?;
    let dist = graph.bfs_on(0, Engine::Cpu)?;
    assert_eq!(dist, expected);
    assert_eq!(budget.usage(Host)?.peak_bytes, base + 4 * n);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 4 * n);
    drop(dist);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}

#[test]
fn bfs_promotes_or_restarts_after_a_narrow_prefix() -> Result<()> {
    let n = 2048;
    let mut edges = vec![(0, 1, 1.), (1, 2, 1.), (2, 0, 1.)];
    edges.extend((3..1003).map(|v| (2, v, 1.)));
    edges.extend((3..1003).map(|v| (v, 1003, 1.)));
    let (graph, budget, base) = bounded(CsrGraph::from_edges(Some(n), &edges, true)?)?;
    let mut expected = vec![u32::MAX; n];
    expected[..3].copy_from_slice(&[0, 1, 2]);
    expected[3..1003].fill(3);
    expected[1003] = 4;
    set_capacity(&budget, base + 4 * n)?;
    assert!(matches!(
        graph.bfs_on(0, Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    // A compact frontier fits but the queue does not. Then admit the queue
    // without a CSC to check depth and the first unprocessed index on resume.
    for spare_bytes in [2000, 4 * n] {
        set_capacity(&budget, base + 4 * n + spare_bytes)?;
        assert_eq!(graph.bfs_on(0, Engine::Cpu)?, expected);
        assert!(graph.as_csr()?.cached_incoming_csc().is_none());
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    }
    Ok(())
}

#[test]
fn tarjan_resumes_after_each_child_and_skips_completed_components() -> Result<()> {
    // Each triple has two DFS children with back edges. The edge from
    // the first child to the next triple never has a return path.
    let n = 3 * 1024;
    let mut edges = Vec::new();
    for u in (0..n as u32).step_by(3) {
        edges.extend([
            (u, u + 1, 1.),
            (u, u + 2, 1.),
            (u + 1, u, 1.),
            (u + 2, u, 1.),
        ]);
        if u + 3 < n as u32 {
            edges.extend([(u + 1, u + 3, 1.), (u + 2, u + 3, 1.)]);
        }
    }
    let (graph, budget, base) = bounded(CsrGraph::from_edges(Some(n), &edges, true)?)?;
    let labels = graph.scc_on(Engine::Cpu)?;
    let mut seen = std::collections::HashSet::new();
    let (triples, remainder) = labels.as_chunks::<3>();
    assert!(remainder.is_empty());
    for triple in triples {
        assert!(seen.insert(triple[0]));
        assert_eq!(triple, &[triple[0]; 3]);
    }
    assert_eq!(seen.len(), n / 3);
    drop(labels);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}
