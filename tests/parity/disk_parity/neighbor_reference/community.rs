use super::reference::Edge;
use super::{Engine, Result, tg};

fn oracle_modularity_and_cpm(
    n: usize,
    edges: &[Edge],
    directed: bool,
    labels: &[u32],
    gamma: f64,
) -> (f64, f64) {
    let num_comm = labels.iter().copied().max().map_or(0, |m| m as usize + 1);
    if n == 0 || num_comm == 0 {
        return (0.0, 0.0);
    }
    let mut arcs = Vec::new();
    for &(u, v, w) in edges {
        if w <= 0.0 || !w.is_finite() {
            continue;
        }
        arcs.push((u as usize, v as usize, w as f64));
        if !directed && u != v {
            arcs.push((v as usize, u as usize, w as f64));
        }
    }
    let total_w: f64 = arcs.iter().map(|a| a.2).sum();
    if total_w <= 0.0 {
        return (0.0, 0.0);
    }
    let mut internal_w = vec![0.0_f64; num_comm];
    let mut tot_strength = vec![0.0_f64; num_comm];
    let mut sizes = vec![0.0_f64; num_comm];
    for u in 0..n {
        sizes[labels[u] as usize] += 1.0;
    }
    for &(u, v, w) in &arcs {
        let cu = labels[u] as usize;
        let cv = labels[v] as usize;
        tot_strength[cu] += 0.5 * w;
        tot_strength[cv] += 0.5 * w;
        if cu == cv {
            internal_w[cu] += w;
        }
    }
    let mut q = 0.0_f64;
    let mut cpm = 0.0_f64;
    for c in 0..num_comm {
        let e_c = internal_w[c] / total_w;
        let a_c = tot_strength[c] / total_w;
        q += e_c - gamma * a_c * a_c;
        let s = sizes[c];
        cpm += 0.5 * internal_w[c] - 0.5 * gamma * s * (s - 1.0);
    }
    (q, cpm)
}

#[test]
fn leiden_and_louvain_respect_host_budget_coarsening_peaks_and_quality_oracles() -> Result<()> {
    use tg::{CsrGraph, Error, Graph, QualityObjective, Resource::Host, ResourceBudget};

    // 1. Exact Issue #11 reproduction: 1,024-node chain graph with 0 B free headroom MUST reject
    //    both Louvain and Leiden with `BudgetExceeded`, and retain 4,096 B per live output column
    //    under normal budget.
    let n = 1024usize;
    let chain_edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();
    let csr = CsrGraph::from_edges(Some(n), &chain_edges, false)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("community-chain", [(Host, 8 << 20)]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let set_free = |free: usize| budget.set_limit(Host, Some(((base + free) * 5).div_ceil(4)));

    set_free(0)?;
    assert!(budget.reserve(&[(Host, 1)]).is_err());
    assert!(matches!(
        g.louvain_on(1.0, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(matches!(
        g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(matches!(
        g.leiden_on(0.05, QualityObjective::Cpm, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Restore normal ceiling: temporary symmetrization & coarsening buffers release upon return,
    // while both live results retain their exact `1024 * 4 = 4096 B` output reservations.
    budget.set_limit(Host, Some(8 << 20))?;
    let a = g.louvain_on(1.0, Engine::Cpu)?;
    let b = g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    assert_eq!((a.labels.len(), b.labels.len()), (n, n));
    let out_bytes = n * size_of::<u32>();
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 2 * out_bytes);
    assert_eq!(budget.usage(Host)?.resident_bytes, base + 2 * out_bytes);
    assert!(budget.usage(Host)?.peak_bytes > base + 2 * out_bytes);
    drop(a);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + out_bytes);
    drop(b);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // 2. Mid-coarsening rejection (where Level 0 `from_csr` fits, but Level 0 + Level 1 coexistence
    //    exceeds the cap), clean rollback to `base`, and idle CSC cache eviction recovery!
    let pairs = 96usize;
    let dense_n = pairs * 2;
    let mut dense_edges = Vec::new();
    // Strong matched pairs `(2i, 2i+1)` form `pairs` communities at Level 0, plus a dense
    // inter-pair background mesh so `coarsen` (`cur_graph` + `next_graph` simultaneously live)
    // requires strictly more workspace than Level 0 `SymGraph::from_csr` alone!
    for i in 0..pairs as u32 {
        dense_edges.push((2 * i, 2 * i + 1, 50.0));
        for j in (i + 1)..pairs as u32 {
            if ((i * 7 + j * 13) % 3) != 0 {
                dense_edges.push((2 * i, 2 * j, 0.25));
                dense_edges.push((2 * i + 1, 2 * j + 1, 0.25));
            }
        }
    }
    let probe_csr = CsrGraph::from_edges(Some(dense_n), &dense_edges, true)?;
    let dense_base = probe_csr.estimated_heap_bytes();
    let csc_bytes = probe_csr.incoming_csc_bytes()?;
    let probe_budget = ResourceBudget::new("community-probe", [(Host, 16 << 20)]);
    let probe_g = Graph::from_csr(
        probe_csr.retain_import_quota(probe_budget.reserve(&[(Host, dense_base)])?)?,
    );
    let full_leiden = probe_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    let full_ws_peak = probe_budget.usage(Host)?.peak_bytes - dense_base;
    drop(full_leiden);

    // Mid-coarsening budget (`65%` of full coexistence peak): rejects cleanly and restores `dense_base`.
    let mid_free = (full_ws_peak * 65) / 100;
    probe_budget.set_limit(Host, Some(((dense_base + mid_free) * 5).div_ceil(4)))?;
    assert!(matches!(
        probe_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(matches!(
        probe_g.louvain_on(1.0, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(probe_budget.usage(Host)?.reserved_bytes, dense_base);

    // Warm an idle CSC cache on `probe_g` and set usable budget to `dense_base + full_ws_peak`
    // (which only fits once `Workspace` evicts the idle `csc_bytes` cache!).
    probe_budget.set_limit(
        Host,
        Some(((dense_base + csc_bytes.max(full_ws_peak) + 4096) * 5).div_ceil(4)),
    )?;
    let csc_handle = probe_g.as_csr()?.incoming_csc()?;
    drop(csc_handle);
    assert!(probe_g.as_csr()?.cached_incoming_csc().is_some());
    probe_budget.set_limit(Host, Some(((dense_base + full_ws_peak) * 5).div_ceil(4)))?;
    let recovered = probe_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    assert!(probe_g.as_csr()?.cached_incoming_csc().is_none());
    assert_eq!(recovered.labels.len(), dense_n);
    drop(recovered);
    assert_eq!(probe_budget.usage(Host)?.reserved_bytes, dense_base);
    drop(probe_g);
    assert_eq!(probe_budget.usage(Host)?.reserved_bytes, 0);

    // 3. Quality & structural invariants on weighted, parallel-edge, self-loop, isolated-node,
    //    and skewed hub+clique graphs across Leiden (Modularity & CPM) and Louvain.
    let empty_g = tg::import_edges(Some(0), &[], false)?;
    assert_eq!(empty_g.leiden(1.0)?.num_communities, 0);
    assert_eq!(empty_g.louvain(1.0)?.num_communities, 0);

    let iso_g = tg::import_edges(Some(16), &[], false)?;
    let iso_res = iso_g.leiden(1.0)?;
    assert_eq!(iso_res.num_communities, 16);
    assert_eq!(iso_res.modularity, 0.0);

    // Skewed graph: 4 weighted cliques (sizes 6, 8, 10, 12) + parallel edges + self-loops +
    // weak hub bridges + 5 isolated vertices.
    let clique_sizes = [6usize, 8, 10, 12];
    let mut skew_edges = Vec::new();
    let mut starts = Vec::new();
    let mut cur_v = 0u32;
    for &sz in &clique_sizes {
        starts.push(cur_v);
        for a in 0..sz as u32 {
            skew_edges.push((cur_v + a, cur_v + a, 2.5)); // self-loop
            for b in (a + 1)..sz as u32 {
                skew_edges.push((cur_v + a, cur_v + b, 3.0));
                if a == 0 && b == 1 {
                    skew_edges.push((cur_v + a, cur_v + b, 1.5)); // parallel edge
                }
            }
        }
        cur_v += sz as u32;
    }
    let hub_id = cur_v;
    cur_v += 1;
    // Hub connects weakly to one representative of each clique.
    for &st in &starts {
        skew_edges.push((hub_id, st, 0.1));
    }
    let total_skew_nodes = (cur_v as usize) + 5; // +5 isolated nodes
    let skew_g = tg::import_edges(Some(total_skew_nodes), &skew_edges, false)?;

    let louv = skew_g.louvain_on(1.0, Engine::Cpu)?;
    let leid_mod = skew_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    let leid_cpm = skew_g.leiden_on(0.2, QualityObjective::Cpm, Engine::Cpu)?;

    let (q_louv, _) =
        oracle_modularity_and_cpm(total_skew_nodes, &skew_edges, false, &louv.labels, 1.0);
    let (q_leid, _) =
        oracle_modularity_and_cpm(total_skew_nodes, &skew_edges, false, &leid_mod.labels, 1.0);
    let (_, cpm_leid) = oracle_modularity_and_cpm(
        total_skew_nodes,
        &skew_edges,
        false,
        &leid_cpm.labels,
        0.2_f32 as f64,
    );
    assert!((louv.modularity - q_louv).abs() < 1e-10);
    assert!((leid_mod.modularity - q_leid).abs() < 1e-10);
    assert!((leid_cpm.modularity - cpm_leid).abs() < 1e-10);
    assert!(leid_mod.modularity > 0.55);

    // Each of the 4 cliques stays cohesive, and each of the 5 isolated nodes forms its own singleton.
    for (&st, &sz) in starts.iter().zip(&clique_sizes) {
        let c0 = leid_mod.labels[st as usize];
        for off in 1..sz {
            assert_eq!(leid_mod.labels[st as usize + off], c0);
        }
    }
    for iso in (cur_v as usize)..total_skew_nodes {
        let my_c = leid_mod.labels[iso];
        assert_eq!(
            leid_mod.labels.iter().filter(|&&c| c == my_c).count(),
            1,
            "isolated vertex {iso} must remain a singleton community"
        );
    }

    // Verify every Leiden community induces a connected component on the undirected simple projection.
    for c_id in 0..leid_mod.num_communities as u32 {
        let members: Vec<usize> = (0..total_skew_nodes)
            .filter(|&u| leid_mod.labels[u] == c_id)
            .collect();
        if members.len() <= 1 {
            continue;
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut q = vec![members[0]];
        seen.insert(members[0]);
        while let Some(u) = q.pop() {
            for &(a, b, w) in &skew_edges {
                if w <= 0.0 || a == b {
                    continue;
                }
                let nbr = if a as usize == u {
                    Some(b as usize)
                } else if b as usize == u {
                    Some(a as usize)
                } else {
                    None
                };
                if let Some(v) = nbr
                    && leid_mod.labels[v] == c_id
                    && seen.insert(v)
                {
                    q.push(v);
                }
            }
        }
        assert_eq!(
            seen.len(),
            members.len(),
            "Leiden community {c_id} must be internally connected"
        );
    }

    Ok(())
}
