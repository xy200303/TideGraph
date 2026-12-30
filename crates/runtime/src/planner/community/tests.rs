//! Workspace admission, cleanup, and CSR vs DiskScanned parity tests for K-core, LPA, and Triangles.

use crate::Graph;
use std::sync::Arc;
use tg_backend::Engine;
use tg_core::{
    CsrGraph, DiskGraphCatalog, Error, Resource, ResourceBudget, Result, artifact::staging_dir,
    export_graph_ipc,
};

fn build_noisy_superhub_edges(directed: bool) -> (usize, Vec<(u32, u32, f32)>) {
    // 64 vertices:
    // - Clique {0, 1, 2, 3} (core 3, 4 triangles, 3 per clique vertex)
    // - Super-hub 0 connected to leaves 4..60 (56 spokes) + triangle {0, 4, 5}
    // - Self-loops and parallel edges to verify simple-graph projection and budget invariance
    let n = 64usize;
    let mut edges = Vec::new();
    for u in 0..4u32 {
        for v in (u + 1)..4u32 {
            edges.push((u, v, 2.0));
            edges.push((u, v, 1.5)); // duplicate edge
        }
    }
    edges.push((0, 0, 5.0)); // self-loop on super-hub
    edges.push((3, 3, 1.0)); // self-loop on clique vertex
    for leaf in 4..60u32 {
        if directed && leaf % 2 == 1 {
            edges.push((leaf, 0, 1.0)); // incoming arc to super-hub
        } else {
            edges.push((0, leaf, 1.0));
        }
    }
    edges.push((4, 5, 3.0));
    edges.push((5, 4, 0.5)); // reverse/parallel arc
    // Isolated 2-core cycle {60, 61, 62} + isolated singleton 63
    edges.push((60, 61, 4.0));
    edges.push((61, 62, 4.0));
    edges.push((62, 60, 4.0));
    (n, edges)
}

#[test]
fn csr_and_disk_match_across_hubs_loops_and_duplicates() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    for directed in [false, true] {
        let (n, edges) = build_noisy_superhub_edges(directed);
        let csr = CsrGraph::from_edges(Some(n), &edges, directed)?;
        let prefix = dir.join(if directed { "dir" } else { "undir" });
        export_graph_ipc(&csr, &prefix)?;

        let g_mem = Graph::from_csr(csr);
        let g_disk = Graph::from_catalog(DiskGraphCatalog::scan_ipc(&prefix, 7)?);

        let kc_mem = g_mem.k_core_on(Engine::Cpu)?;
        let kc_disk = g_disk.k_core_on(Engine::Cpu)?;
        assert_eq!(kc_mem, kc_disk, "k_core mismatch (directed={directed})");
        assert_eq!(kc_mem[0], 3);
        assert_eq!(kc_mem[1], 3);
        assert_eq!(kc_mem[4], 2);
        assert_eq!(kc_mem[6], 1);
        assert_eq!(kc_mem[60], 2);
        assert_eq!(kc_mem[63], 0);

        let lpa_mem = g_mem.lpa_on(12, Engine::Cpu)?;
        let lpa_disk = g_disk.lpa_on(12, Engine::Cpu)?;
        assert_eq!(
            lpa_mem.labels, lpa_disk.labels,
            "lpa labels mismatch (directed={directed})"
        );
        assert_eq!(lpa_mem.num_communities, lpa_disk.num_communities);
        assert!((lpa_mem.modularity - lpa_disk.modularity).abs() < 1e-6);

        let tri_mem = g_mem.triangles_on(Engine::Cpu)?;
        let tri_disk = g_disk.triangles_on(Engine::Cpu)?;
        assert_eq!(tri_mem.total_triangles, 6);
        assert_eq!(tri_mem.total_triangles, tri_disk.total_triangles);
        assert_eq!(
            &*tri_mem.per_node_triangles, &*tri_disk.per_node_triangles,
            "per_node_triangles mismatch (directed={directed})"
        );
        for (a, b) in tri_mem
            .local_clustering
            .iter()
            .zip(tri_disk.local_clustering.iter())
        {
            assert!((a - b).abs() < 1e-6);
        }
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn tiny_budget_rejects_cleanly_and_triangle_columns_release_independently() -> Result<()> {
    let (n, edges) = build_noisy_superhub_edges(true);
    let base_csr = CsrGraph::from_edges(Some(n), &edges, true)?;
    let csr_bytes = base_csr.estimated_heap_bytes();

    // Mount the CSR under an explicit tight budget (80% watermark) that covers only CSR + 32 bytes.
    let budget = ResourceBudget::new(
        "community_tight",
        [(Resource::Host, ((csr_bytes + 32) * 5).div_ceil(4))],
    );
    let mounted = base_csr.retain_import_quota(budget.reserve(&[(Resource::Host, csr_bytes)])?)?;
    let g = Graph::from_csr(mounted);

    assert!(matches!(
        g.k_core_on(Engine::Cpu),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, csr_bytes);

    assert!(matches!(
        g.lpa_on(8, Engine::Cpu),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, csr_bytes);

    assert!(matches!(
        g.triangles_on(Engine::Cpu),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, csr_bytes);

    // Raise the limit so execution succeeds, then verify independent column release.
    budget.set_limit(Resource::Host, Some(4 << 20))?;
    let u32_bytes = n * size_of::<u32>();
    let with_csc = csr_bytes + g.as_csr()?.incoming_csc_bytes()?;
    let kc_col = g.k_core_on(Engine::Cpu)?;
    let lpa_res = g.lpa_on(8, Engine::Cpu)?;
    assert_eq!(
        budget.usage(Resource::Host)?.reserved_bytes,
        with_csc + 2 * u32_bytes
    );
    drop(kc_col);
    assert_eq!(
        budget.usage(Resource::Host)?.reserved_bytes,
        with_csc + u32_bytes
    );
    drop(lpa_res);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, with_csc);

    let tri = g.triangles_on(Engine::Cpu)?;
    let counts_col = tri.per_node_triangles;
    let cc_col = tri.local_clustering;
    let with_both = budget.usage(Resource::Host)?.reserved_bytes;
    let counts_bytes = n * size_of::<u64>();
    let cc_bytes = n * size_of::<f32>();
    assert!(with_both >= csr_bytes + counts_bytes + cc_bytes);

    drop(counts_col);
    let after_counts_drop = budget.usage(Resource::Host)?.reserved_bytes;
    assert_eq!(with_both - after_counts_drop, counts_bytes);

    drop(cc_col);
    let after_cc_drop = budget.usage(Resource::Host)?.reserved_bytes;
    assert_eq!(after_counts_drop - after_cc_drop, cc_bytes);

    // `clustering_coefficient_on` drops `per_node_triangles` before returning.
    let cc_only = g.clustering_coefficient_on(Engine::Cpu)?;
    let during_cc_only = budget.usage(Resource::Host)?.reserved_bytes;
    assert_eq!(during_cc_only - after_cc_drop, cc_bytes);
    drop(cc_only);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, after_cc_drop);
    drop(g);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);

    // Also verify DiskScanned cross-chunk tight-budget rejection and recovery.
    let dir = staging_dir(&std::env::temp_dir())?;
    let prefix = dir.join("disk_tight");
    export_graph_ipc(&CsrGraph::from_edges(Some(n), &edges, true)?, &prefix)?;
    let disk_budget = ResourceBudget::new("disk_community_tight", [(Resource::Host, 64)]);
    let disk = DiskGraphCatalog::scan_ipc(&prefix, 7)?.retain_mount(
        disk_budget.reserve(&[(Resource::Host, 8)])?,
        8,
        Arc::clone(&disk_budget),
    )?;
    let g_disk = Graph::from_catalog(disk);
    assert!(matches!(
        g_disk.k_core_on(Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    assert!(matches!(
        g_disk.lpa_on(8, Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    assert!(matches!(
        g_disk.triangles_on(Engine::Cpu),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(disk_budget.usage(Resource::Host)?.reserved_bytes, 8);
    disk_budget.set_limit(Resource::Host, Some(4 << 20))?;
    // Directed out-of-core incoming paging also requires an explicit scratch grant on a custom budget.
    assert!(matches!(
        g_disk.triangles_on(Engine::Cpu),
        Err(Error::BudgetExceeded {
            resource: Resource::Scratch(0),
            ..
        })
    ));
    assert_eq!(disk_budget.usage(Resource::Host)?.reserved_bytes, 8);
    disk_budget.set_limit(Resource::Scratch(0), Some(64 << 10))?;
    assert_eq!(g_disk.triangles_on(Engine::Cpu)?.total_triangles, 6);
    drop(g_disk);
    assert_eq!(disk_budget.usage(Resource::Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
