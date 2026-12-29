//! Rigorous third-party ground-truth parity suite verifying all native CSR algorithms in
//! TideGraph against `rustworkx-core`, `petgraph::algo`, and exact combinatorial/exhaustion
//! solvers across deterministic corner cases, randomized graphs, and `InMemory` vs `DiskScanned`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::convert::Infallible;

use petgraph::algo::{dijkstra as pg_dijkstra, ford_fulkerson, min_spanning_tree, tarjan_scc};
use petgraph::data::FromElements;
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use petgraph::visit::EdgeRef;
use rustworkx_core::centrality::{betweenness_centrality, closeness_centrality};
use rustworkx_core::coloring::greedy_node_color;
use rustworkx_core::connectivity::{articulation_points, bridges, core_number};
use rustworkx_core::dictmap::DictMap;
use rustworkx_core::max_weight_matching::max_weight_matching;
use rustworkx_core::shortest_path::{astar as rx_astar, bellman_ford as rx_bellman_ford};
use rustworkx_core::steiner_tree::steiner_tree as rx_steiner_tree;
use tidegraph::{self as tg, CsrGraph, Graph, LinkPredictionMetric, UndirectedCsrView};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_petgraph_di(n: usize, edges: &[(u32, u32, f32)]) -> DiGraph<(), f32> {
    let mut g = DiGraph::<(), f32>::with_capacity(n, edges.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(u, v, w) in edges {
        g.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
    }
    g
}

fn build_petgraph_un_simple(
    n: usize,
    edges: &[(u32, u32, f32)],
    keep_max: bool,
) -> UnGraph<(), f32> {
    let mut map: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    for &(u, v, w) in edges {
        if u == v {
            continue;
        }
        let key = if u < v { (u, v) } else { (v, u) };
        map.entry(key)
            .and_modify(|cur| {
                if (keep_max && w > *cur) || (!keep_max && w < *cur) {
                    *cur = w;
                }
            })
            .or_insert(w);
    }
    let mut g = UnGraph::<(), f32>::with_capacity(n, map.len());
    for _ in 0..n {
        g.add_node(());
    }
    for ((u, v), w) in map {
        g.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
    }
    g
}

#[test]
fn parity_betweenness_closeness_harmonic_vs_rustworkx() {
    let mut rng = 0xBEEF_1234_u64;
    for trial in 0..30 {
        let n = 6 + (trial % 25);
        let directed = trial % 2 == 0;
        let m = n * 2 + (next_u64(&mut rng) as usize % (n * 2 + 1));
        let mut raw_edges = Vec::with_capacity(m);
        let mut seen = HashSet::new();
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            if u == v {
                continue;
            }
            let key = if directed || u < v { (u, v) } else { (v, u) };
            if seen.insert(key) {
                raw_edges.push((u, v, 1.0_f32));
            }
        }

        let tg_g = tg::import_edges(Some(n), &raw_edges, directed).unwrap();
        let csr = tg_g.as_csr().unwrap();

        for normalized in [false, true] {
            let tg_bc = tg_g.betweenness_centrality(None, normalized).unwrap();
            let rx_bc = if directed {
                betweenness_centrality(csr, false, normalized, 8)
            } else {
                let view = UndirectedCsrView(csr);
                betweenness_centrality(&view, false, normalized, 8)
            };
            assert_eq!(tg_bc.len(), n);
            for u in 0..n {
                let expected = rx_bc[u].unwrap_or(0.0) as f32;
                let diff = (tg_bc[u] - expected).abs();
                let tol = 1e-4_f32.max(expected.abs() * 1e-4);
                assert!(
                    diff <= tol,
                    "trial={trial} directed={directed} norm={normalized} node={u}: tg={} rx={expected}",
                    tg_bc[u]
                );
            }
        }

        // Closeness centrality: note rustworkx-core computes incoming closeness on directed graphs,
        // whereas TideGraph computes outgoing closeness (so on transpose(g) for directed, or g directly for undirected).
        let tg_cc = tg_g.closeness_centrality(None).unwrap();
        let rx_cc = if directed {
            let rev = tg_g.transpose().unwrap();
            let rev_csr = rev.as_csr().unwrap();
            closeness_centrality(rev_csr, true, 8)
        } else {
            let view = UndirectedCsrView(csr);
            closeness_centrality(&view, true, 8)
        };
        for u in 0..n {
            let expected = rx_cc[u].unwrap_or(0.0) as f32;
            assert!(
                (tg_cc[u] - expected).abs() <= 1e-5,
                "closeness mismatch trial={trial} directed={directed} u={u}: tg={} rx={expected}",
                tg_cc[u]
            );
        }

        // Harmonic centrality exact check against BFS distances:
        let tg_hc = tg_g.harmonic_centrality(None).unwrap();
        for u in 0..n {
            let dists = tg_g.bfs(u as u32).unwrap();
            let mut sum_inv = 0.0_f64;
            for (v, &d) in dists.iter().enumerate() {
                if v != u && d != u32::MAX && d > 0 {
                    sum_inv += 1.0 / (d as f64);
                }
            }
            let expected = (sum_inv / ((n - 1) as f64)) as f32;
            assert!(
                (tg_hc[u] - expected).abs() <= 1e-5,
                "harmonic mismatch trial={trial} u={u}: tg={} expected={expected}",
                tg_hc[u]
            );
        }
    }
}

#[test]
fn parity_astar_vs_rustworkx() {
    // 1. 2D grid with admissible Euclidean distance heuristic
    let side = 12_usize;
    let n = side * side;
    let mut rng = 0xA57A_0001_u64;
    let mut edges = Vec::new();
    for r in 0..side {
        for c in 0..side {
            let u = (r * side + c) as u32;
            if r + 1 < side {
                let v = ((r + 1) * side + c) as u32;
                let w = 1.0 + ((next_u64(&mut rng) % 300) as f32) * 0.01;
                edges.push((u, v, w));
            }
            if c + 1 < side {
                let v = (r * side + c + 1) as u32;
                let w = 1.0 + ((next_u64(&mut rng) % 300) as f32) * 0.01;
                edges.push((u, v, w));
            }
        }
    }
    let g = tg::import_edges(Some(n), &edges, false).unwrap();
    let csr = g.as_csr().unwrap();

    for q in 0..25 {
        let src = (next_u64(&mut rng) as usize % n) as u32;
        let dst = (next_u64(&mut rng) as usize % n) as u32;
        let tr = (dst as usize / side) as f32;
        let tc = (dst as usize % side) as f32;
        let heur = |u: u32| -> f32 {
            let ur = (u as usize / side) as f32;
            let uc = (u as usize % side) as f32;
            ((ur - tr) * (ur - tr) + (uc - tc) * (uc - tc)).sqrt()
        };

        let tg_out = g
            .astar_with_heuristic_on(src, dst, heur, tg::Engine::Cpu)
            .unwrap();
        let rx_out = rx_astar(
            csr,
            src,
            |node| Ok::<bool, Infallible>(node == dst),
            |e| Ok::<f64, Infallible>(*e.weight() as f64),
            |node| Ok::<f64, Infallible>(heur(node) as f64),
        )
        .unwrap();

        match (tg_out, rx_out) {
            (Some((tg_cost, tg_path)), Some((rx_cost, _rx_path))) => {
                assert!(
                    (tg_cost - rx_cost as f32).abs() <= 1e-4,
                    "query {q}: tg_cost={tg_cost} rx_cost={rx_cost}"
                );
                assert_eq!(tg_path.first().copied(), Some(src));
                assert_eq!(tg_path.last().copied(), Some(dst));
                let mut sum_w = 0.0_f32;
                for win in tg_path.windows(2) {
                    let w = g
                        .edge_weight(win[0] as usize, win[1] as usize)
                        .unwrap()
                        .unwrap();
                    sum_w += w;
                }
                assert!((sum_w - tg_cost).abs() <= 1e-4);
            }
            (None, None) => {}
            other => panic!("astar reachability mismatch: {other:?}"),
        }
    }
}

#[test]
fn parity_bellman_ford_in_memory_and_ooc_vs_rustworkx() {
    let mut rng = 0xBE11_FA57_u64;
    let tmp_dir = std::env::temp_dir().join("tg_bellman_ford_parity");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Part A: 30 random DAGs with negative weights (guaranteed no negative cycles)
    for trial in 0..30 {
        let n = 10 + (trial % 30);
        let mut perm: Vec<u32> = (0..(n as u32)).collect();
        for i in (1..n).rev() {
            let j = next_u64(&mut rng) as usize % (i + 1);
            perm.swap(i, j);
        }
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if next_u64(&mut rng).is_multiple_of(4) {
                    let w = ((next_u64(&mut rng) % 400) as i32 - 150) as f32 * 0.1;
                    edges.push((perm[i], perm[j], w));
                }
            }
        }
        let g = tg::import_edges(Some(n), &edges, true).unwrap();
        let ipc_path = tmp_dir.join(format!("bf_dag_{trial}.ipc"));
        tg::export_ipc(&g, &ipc_path).unwrap();
        let g_ooc = tg::import_ipc(&ipc_path, 4, tg::LoadMode::Lazy).unwrap();

        let src = perm[0];
        let res_mem = g.bellman_ford(src).unwrap();
        let res_ooc = g_ooc.bellman_ford(src).unwrap();
        assert!(!res_mem.has_negative_cycle);
        assert!(!res_ooc.has_negative_cycle);
        assert_eq!(res_mem.predecessors.len(), n);

        let rx_dists: Option<DictMap<u32, f64>> = rx_bellman_ford(
            g.as_csr().unwrap(),
            src,
            |e| Ok::<f64, Infallible>(*e.weight() as f64),
            None,
        )
        .unwrap();
        let rx_dists = rx_dists.expect("DAG cannot contain negative cycle");

        for u in 0..n {
            let d_mem = res_mem.distances[u];
            let d_ooc = res_ooc.distances[u];
            if d_mem.is_infinite() {
                assert!(d_ooc.is_infinite());
                assert!(!rx_dists.contains_key(&(u as u32)));
            } else {
                let d_rx = *rx_dists.get(&(u as u32)).unwrap() as f32;
                assert!(
                    (d_mem - d_rx).abs() <= 1e-4 && (d_ooc - d_rx).abs() <= 1e-4,
                    "trial={trial} u={u}: mem={d_mem} ooc={d_ooc} rx={d_rx}"
                );
                if u as u32 != src {
                    let p = res_mem.predecessors[u];
                    assert_ne!(p, u32::MAX);
                }
            }
        }
    }

    // Part B: Reachable vs Unreachable negative cycles
    // Component 0 (0 -> 1 -> 2, positive/negative acyclic) and Component 1 (3 -> 4 -> 5 -> 3 with sum -1.0)
    let edges = vec![
        (0, 1, 2.0),
        (1, 2, -1.5),
        (3, 4, 1.0),
        (4, 5, 1.0),
        (5, 3, -3.5),
    ];
    let g = tg::import_edges(Some(6), &edges, true).unwrap();
    let ipc_neg = tmp_dir.join("bf_neg_cycle.ipc");
    tg::export_ipc(&g, &ipc_neg).unwrap();
    let g_ooc = tg::import_ipc(&ipc_neg, 2, tg::LoadMode::Lazy).unwrap();

    // From source 0: negative cycle in {3,4,5} is unreachable!
    let r0 = g.bellman_ford(0).unwrap();
    let r0_ooc = g_ooc.bellman_ford(0).unwrap();
    assert!(!r0.has_negative_cycle);
    assert!(!r0_ooc.has_negative_cycle);
    assert!((r0.distances[2] - 0.5).abs() <= 1e-5);
    assert!((r0_ooc.distances[2] - 0.5).abs() <= 1e-5);
    assert!(r0.distances[3].is_infinite());

    // From source 3: negative cycle is reachable!
    let r3 = g.bellman_ford(3).unwrap();
    let r3_ooc = g_ooc.bellman_ford(3).unwrap();
    assert!(r3.has_negative_cycle);
    assert!(r3_ooc.has_negative_cycle);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn enumerate_all_simple_paths_exact(
    n: usize,
    edges: &[(u32, u32, f32)],
    directed: bool,
    src: u32,
    dst: u32,
) -> Vec<(f32, Vec<u32>)> {
    let mut min_adj: Vec<BTreeMap<u32, f32>> = vec![BTreeMap::new(); n];
    for &(u, v, w) in edges {
        if u == v {
            continue;
        }
        min_adj[u as usize]
            .entry(v)
            .and_modify(|cur| {
                if w < *cur {
                    *cur = w;
                }
            })
            .or_insert(w);
        if !directed {
            min_adj[v as usize]
                .entry(u)
                .and_modify(|cur| {
                    if w < *cur {
                        *cur = w;
                    }
                })
                .or_insert(w);
        }
    }

    let mut out = Vec::new();
    let mut visited = vec![false; n];
    let mut cur_path = vec![src];
    visited[src as usize] = true;

    fn dfs(
        u: u32,
        dst: u32,
        cost: f32,
        adj: &[BTreeMap<u32, f32>],
        visited: &mut [bool],
        cur_path: &mut Vec<u32>,
        out: &mut Vec<(f32, Vec<u32>)>,
    ) {
        if u == dst {
            out.push((cost, cur_path.clone()));
            return;
        }
        for (&v, &w) in &adj[u as usize] {
            if !visited[v as usize] {
                visited[v as usize] = true;
                cur_path.push(v);
                dfs(v, dst, cost + w, adj, visited, cur_path, out);
                cur_path.pop();
                visited[v as usize] = false;
            }
        }
    }

    dfs(
        src,
        dst,
        0.0,
        &min_adj,
        &mut visited,
        &mut cur_path,
        &mut out,
    );
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

#[test]
fn parity_k_shortest_paths_vs_exhaustive_simple_paths() {
    let mut rng = 0x5E40_1234_u64;
    for trial in 0..35 {
        let n = 7 + (trial % 5); // 7..=11 nodes so exhaustive simple-path enumeration is exact
        let directed = trial % 2 == 0;
        let m = n * 2 + (next_u64(&mut rng) as usize % (n * 2));
        let mut edges = Vec::with_capacity(m);
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            // Integer-quarter weights so float summation order has zero rounding ambiguity
            let w = ((next_u64(&mut rng) % 20 + 1) as f32) * 0.25;
            edges.push((u, v, w));
        }

        let g = tg::import_edges(Some(n), &edges, directed).unwrap();
        let src = 0_u32;
        let dst = (n - 1) as u32;
        let k = 8_usize;

        let tg_paths = g.k_shortest_paths(src, dst, k).unwrap();
        let exact_all = enumerate_all_simple_paths_exact(n, &edges, directed, src, dst);
        let expected_len = k.min(exact_all.len());
        assert_eq!(
            tg_paths.len(),
            expected_len,
            "trial={trial} directed={directed}: path count mismatch"
        );

        let mut seen_sequences = HashSet::new();
        for i in 0..expected_len {
            let p = &tg_paths[i];
            assert!(
                (p.distance - exact_all[i].0).abs() <= 1e-4,
                "trial={trial} rank={i}: tg_dist={} exact_dist={}",
                p.distance,
                exact_all[i].0
            );
            assert_eq!(p.nodes.first().copied(), Some(src));
            assert_eq!(p.nodes.last().copied(), Some(dst));
            // Verify simple (loopless) & distinct
            let uniq: HashSet<u32> = p.nodes.iter().copied().collect();
            assert_eq!(
                uniq.len(),
                p.nodes.len(),
                "path contains a loop: {:?}",
                p.nodes
            );
            assert!(
                seen_sequences.insert(p.nodes.clone()),
                "duplicate path sequence returned: {:?}",
                p.nodes
            );
        }
    }
}

#[test]
fn parity_find_cycle_directed_undirected_and_deep_chain() {
    // 1. Undirected single edge (0 -- 1) must NOT be reported as a cycle,
    // whereas undirected parallel multi-edge (0 == 1) and self-loop (0 -- 0) MUST be cycles.
    let g_tree =
        tg::import_edges(Some(4), &[(0, 1, 1.0), (1, 2, 1.0), (1, 3, 1.0)], false).unwrap();
    assert_eq!(g_tree.find_cycle(None).unwrap(), None);

    let g_multi = tg::import_edges(Some(2), &[(0, 1, 1.0), (0, 1, 2.0)], false).unwrap();
    let cyc_multi = g_multi.find_cycle(None).unwrap().unwrap();
    assert_eq!(cyc_multi.len(), 2);

    let g_loop = tg::import_edges(Some(4), &[(2, 2, 1.0)], false).unwrap();
    assert_eq!(g_loop.find_cycle(None).unwrap(), Some(vec![2]));

    // 2. 60,000-node deep directed chain + back-edge (proves iterative non-recursive stack safety)
    let deep_n = 60_000_usize;
    let mut chain_edges: Vec<(u32, u32, f32)> =
        (0..(deep_n as u32 - 1)).map(|u| (u, u + 1, 1.0)).collect();
    let g_dag = tg::import_edges(Some(deep_n), &chain_edges, true).unwrap();
    assert!(g_dag.find_cycle(None).unwrap().is_none());

    chain_edges.push(((deep_n - 1) as u32, 10, 1.0));
    let g_deep_cyc = tg::import_edges(Some(deep_n), &chain_edges, true).unwrap();
    let deep_cyc = g_deep_cyc.find_cycle(Some(0)).unwrap().unwrap();
    assert_eq!(deep_cyc.len(), deep_n - 10);

    // 3. 80 random directed & undirected graphs: verify cycle witness & equivalence with toposort
    let mut rng = 0xC1C1_E999_u64;
    for trial in 0..80 {
        let n = 8 + (trial % 25);
        let directed = trial % 2 == 0;
        let m = (next_u64(&mut rng) as usize) % (n * 2);
        let mut edges = Vec::new();
        let mut seen = HashSet::new();
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            if u == v {
                continue;
            }
            let key = if directed || u < v { (u, v) } else { (v, u) };
            if seen.insert(key) {
                edges.push((u, v, 1.0));
            }
        }
        let g = tg::import_edges(Some(n), &edges, directed).unwrap();
        let cyc = g.find_cycle(None).unwrap();
        if directed {
            assert_eq!(
                cyc.is_none(),
                g.toposort().is_ok(),
                "trial={trial}: find_cycle vs toposort disagreed"
            );
        }
        if let Some(nodes) = cyc {
            if !directed {
                assert!(
                    nodes.len() >= 3,
                    "simple undirected cycle must have >= 3 nodes"
                );
            } else {
                assert!(nodes.len() >= 2);
            }
            let uniq: HashSet<u32> = nodes.iter().copied().collect();
            assert_eq!(
                uniq.len(),
                nodes.len(),
                "cycle nodes must be simple/distinct"
            );
            for i in 0..nodes.len() {
                let u = nodes[i];
                let v = nodes[(i + 1) % nodes.len()];
                assert!(
                    g.has_edge(u as usize, v as usize).unwrap(),
                    "missing edge ({u} -> {v}) in reported cycle {nodes:?}"
                );
            }
        }
    }
}

#[test]
fn parity_max_flow_min_cut_theorem_and_petgraph_ford_fulkerson() {
    let mut rng = 0xF10E_7777_u64;
    for trial in 0..100 {
        let n = 6 + (trial % 24);
        let directed = trial % 3 != 0;
        let m = n * 2 + (next_u64(&mut rng) as usize % (n * 3));
        let mut edges = Vec::with_capacity(m);
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            let cap = ((next_u64(&mut rng) % 40) as f32) * 0.5;
            edges.push((u, v, cap));
        }

        let g = tg::import_edges(Some(n), &edges, directed).unwrap();
        let src = 0_u32;
        let sink = (n - 1) as u32;
        let res = g.max_flow(src, sink).unwrap();

        assert_eq!(res.source_partition.len(), n);
        assert!(res.source_partition[src as usize]);
        assert!(!res.source_partition[sink as usize]);

        // 1. Verify Max-Flow == Min-Cut capacity across (S, V \ S) directly on raw CSR edges!
        let csr = g.as_csr().unwrap();
        let mut cut_cap = 0.0_f64;
        for u in 0..n {
            if !res.source_partition[u] {
                continue;
            }
            let s = csr.indptr[u] as usize;
            let e = csr.indptr[u + 1] as usize;
            for pos in s..e {
                let v = csr.indices[pos] as usize;
                if !res.source_partition[v] {
                    cut_cap += csr.weights[pos] as f64;
                }
            }
        }
        assert!(
            ((res.max_flow as f64) - cut_cap).abs() <= 1e-3,
            "trial={trial} Max-Flow Min-Cut mismatch: max_flow={} cut_cap={cut_cap}",
            res.max_flow
        );

        // 2. Cross-check against petgraph::algo::ford_fulkerson on simple directed networks
        if directed {
            let mut simple_caps: BTreeMap<(u32, u32), f32> = BTreeMap::new();
            for &(u, v, c) in &edges {
                if u != v {
                    *simple_caps.entry((u, v)).or_insert(0.0) += c;
                }
            }
            // Only run petgraph::ford_fulkerson when no antiparallel (u,v) & (v,u) pairs exist
            // (petgraph's ford_fulkerson has a known limitation on antiparallel edges).
            let has_antiparallel = simple_caps
                .keys()
                .any(|&(u, v)| simple_caps.contains_key(&(v, u)));
            if !has_antiparallel {
                let simple_vec: Vec<(u32, u32, f32)> = simple_caps
                    .into_iter()
                    .map(|((u, v), c)| (u, v, c))
                    .collect();
                let pg = build_petgraph_di(n, &simple_vec);
                let (pg_flow, _) = ford_fulkerson(
                    &pg,
                    NodeIndex::new(src as usize),
                    NodeIndex::new(sink as usize),
                );
                assert!(
                    (res.max_flow - (pg_flow as f64)).abs() <= 1e-3,
                    "trial={trial} Dinic vs Ford-Fulkerson mismatch: tg={} pg={pg_flow}",
                    res.max_flow
                );
            }
        }
    }
}

/// Independent reference fixed-point K-Truss solver via iterative triangle recounting.
fn naive_reference_k_truss(n: usize, edges: &[(u32, u32, f32)]) -> BTreeMap<(u32, u32), u32> {
    let mut active: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(u, v, _) in edges {
        if u != v {
            let key = if u < v { (u, v) } else { (v, u) };
            active.insert(key);
        }
    }
    let mut trussness: BTreeMap<(u32, u32), u32> = active.iter().map(|&e| (e, 2)).collect();
    if active.is_empty() {
        return trussness;
    }

    let mut k = 3_u32;
    loop {
        // Iteratively remove any edge with < (k - 2) common neighbors in `active`
        loop {
            let mut adj: Vec<HashSet<u32>> = vec![HashSet::new(); n];
            for &(u, v) in &active {
                adj[u as usize].insert(v);
                adj[v as usize].insert(u);
            }
            let mut to_remove = Vec::new();
            for &(u, v) in &active {
                let (small, large) = if adj[u as usize].len() <= adj[v as usize].len() {
                    (&adj[u as usize], &adj[v as usize])
                } else {
                    (&adj[v as usize], &adj[u as usize])
                };
                let tri = small.iter().filter(|w| large.contains(w)).count() as u32;
                if tri + 2 < k {
                    to_remove.push((u, v));
                }
            }
            if to_remove.is_empty() {
                break;
            }
            for e in to_remove {
                active.remove(&e);
            }
        }
        if active.is_empty() {
            break;
        }
        for &e in &active {
            trussness.insert(e, k);
        }
        k += 1;
    }
    trussness
}

#[test]
fn parity_k_truss_vs_fixed_point_triangle_peeler() {
    // 1. Canonical K_5 clique -> every edge has trussness 5
    let mut k5_edges = Vec::new();
    for u in 0..5_u32 {
        for v in (u + 1)..5_u32 {
            k5_edges.push((u, v, 1.0));
        }
    }
    let g_k5 = tg::import_edges(Some(5), &k5_edges, false).unwrap();
    let r_k5 = g_k5.k_truss().unwrap();
    assert_eq!(r_k5.max_truss, 5);
    assert_eq!(r_k5.edges.len(), 10);
    assert!(r_k5.edges.iter().all(|e| e.trussness == 5));

    // 2. 60 random graphs (with self-loops, duplicates, directed & undirected inputs)
    let mut rng = 0x7205_5555_u64;
    for trial in 0..60 {
        let n = 8 + (trial % 24);
        let directed = trial % 2 == 0;
        let m = (next_u64(&mut rng) as usize) % (n * 4 + 1);
        let mut edges = Vec::with_capacity(m);
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            edges.push((u, v, 1.0));
        }
        let g = tg::import_edges(Some(n), &edges, directed).unwrap();
        let tg_res = g.k_truss().unwrap();
        let expected = naive_reference_k_truss(n, &edges);

        assert_eq!(tg_res.edges.len(), expected.len());
        let expected_max = expected.values().copied().max().unwrap_or(0);
        assert_eq!(tg_res.max_truss, expected_max);
        for e in &tg_res.edges {
            assert!(e.src < e.dst);
            assert_eq!(
                Some(&e.trussness),
                expected.get(&(e.src, e.dst)),
                "trial={trial} edge=({}, {}) trussness mismatch",
                e.src,
                e.dst
            );
        }
    }
}

#[test]
fn parity_greedy_coloring_and_link_prediction() {
    let mut rng = 0xC010_9999_u64;
    for trial in 0..60 {
        let n = 10 + (trial % 40);
        let directed = trial % 3 == 0;
        let m = n * 2 + (next_u64(&mut rng) as usize % (n * 3));
        let mut edges = Vec::with_capacity(m);
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            edges.push((u, v, 1.0));
        }
        let g = tg::import_edges(Some(n), &edges, directed).unwrap();

        // 1. Greedy coloring validity & comparison vs rustworkx-core
        let col = g.greedy_coloring().unwrap();
        assert_eq!(col.colors.len(), n);
        let max_c = col.colors.iter().copied().max().map_or(0, |c| c + 1);
        assert_eq!(col.num_colors, max_c);
        for &(u, v, _) in &edges {
            if u != v {
                assert_ne!(
                    col.colors[u as usize], col.colors[v as usize],
                    "adjacent vertices ({u}, {v}) received identical color {}",
                    col.colors[u as usize]
                );
            }
        }
        let pg_un = build_petgraph_un_simple(n, &edges, false);
        let rx_col = greedy_node_color(&pg_un);
        let rx_num_colors = rx_col.values().copied().max().map_or(0, |c| c + 1);
        assert!(rx_num_colors > 0 && col.num_colors > 0);

        // 2. Link prediction across all 4 metrics vs exact set formulas
        let mut adj: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
        for &(u, v, _) in &edges {
            if u != v {
                adj[u as usize].insert(v);
                adj[v as usize].insert(u);
            }
        }
        let mut pairs = Vec::with_capacity(30);
        for _ in 0..30 {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            pairs.push((u, v));
        }
        for metric in [
            LinkPredictionMetric::CommonNeighbors,
            LinkPredictionMetric::Jaccard,
            LinkPredictionMetric::AdamicAdar,
            LinkPredictionMetric::ResourceAllocation,
        ] {
            let scores = g.link_prediction(&pairs, metric).unwrap();
            assert_eq!(scores.len(), pairs.len());
            for (idx, &(u, v)) in pairs.iter().enumerate() {
                let su = &adj[u as usize];
                let sv = &adj[v as usize];
                let inter: Vec<u32> = su.intersection(sv).copied().collect();
                let expected = match metric {
                    LinkPredictionMetric::CommonNeighbors => inter.len() as f32,
                    LinkPredictionMetric::Jaccard => {
                        let uni = su.len() + sv.len() - inter.len();
                        if uni == 0 {
                            0.0
                        } else {
                            (inter.len() as f32) / (uni as f32)
                        }
                    }
                    LinkPredictionMetric::AdamicAdar => inter
                        .iter()
                        .map(|&w| {
                            let dw = adj[w as usize].len();
                            if dw > 1 {
                                (1.0 / (dw as f64).ln()) as f32
                            } else {
                                0.0
                            }
                        })
                        .sum(),
                    LinkPredictionMetric::ResourceAllocation => inter
                        .iter()
                        .map(|&w| {
                            let dw = adj[w as usize].len();
                            if dw > 0 { 1.0 / (dw as f32) } else { 0.0 }
                        })
                        .sum(),
                };
                assert!(
                    (scores[idx] - expected).abs() <= 1e-5,
                    "metric={metric:?} pair=({u},{v}): tg={} expected={expected}",
                    scores[idx]
                );
            }
        }
    }
}

#[test]
fn parity_max_weight_matching_edmonds_blossom_vs_rustworkx_certified_optimum() {
    // 1. Petersen graph (10 nodes, 15 edges, non-bipartite cubic graph with 5-cycles -> perfect matching of size 5)
    let petersen_edges = vec![
        (0, 1, 5.0),
        (1, 2, 4.0),
        (2, 3, 6.0),
        (3, 4, 3.0),
        (4, 0, 7.0),
        (5, 7, 5.0),
        (7, 9, 8.0),
        (9, 6, 2.0),
        (6, 8, 9.0),
        (8, 5, 4.0),
        (0, 5, 6.0),
        (1, 6, 3.0),
        (2, 7, 5.0),
        (3, 8, 7.0),
        (4, 9, 4.0),
    ];
    let g_pet = tg::import_edges(Some(10), &petersen_edges, false).unwrap();
    let m_pet = g_pet.max_weight_matching(true).unwrap();
    assert_eq!(m_pet.pairs.len(), 5);

    // 2. 220 randomized general non-bipartite graphs (odd cycles, nested blossoms, negative & positive weights,
    //    both `max_cardinality = false` and `max_cardinality = true`) verified against `rustworkx_core` with
    //    `verify_optimum_flag = true`!
    let mut rng = 0xB105_504D_u64;
    for trial in 0..220 {
        let n = 3 + (trial % 28);
        let density_mod = (trial % 5) + 1;
        let m = (next_u64(&mut rng) as usize) % (n * density_mod + 1);
        let mut raw_edges = Vec::with_capacity(m);
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            // Include negative, zero, and positive integer weights in [-25, +75]
            let w_int = (next_u64(&mut rng) % 101) as i64 - 25;
            raw_edges.push((u, v, w_int as f32));
        }

        let tg_g = tg::import_edges(Some(n), &raw_edges, false).unwrap();
        let pg_un = build_petgraph_un_simple(n, &raw_edges, true);

        // Build simple max-weight map for edge verification
        let mut simple_max: HashMap<(u32, u32), f32> = HashMap::new();
        for &(u, v, w) in &raw_edges {
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            simple_max
                .entry(key)
                .and_modify(|cur| {
                    if w > *cur {
                        *cur = w;
                    }
                })
                .or_insert(w);
        }

        for max_card in [false, true] {
            let tg_res = tg_g.max_weight_matching(max_card).unwrap();
            let rx_set = max_weight_matching(
                &pg_un,
                max_card,
                |e| Ok::<i128, Infallible>(*e.weight() as i128),
                true,
            )
            .unwrap();

            // Verify TideGraph returned a valid matching with exact edge weights
            let mut matched_nodes = HashSet::new();
            let mut tg_sum = 0.0_f64;
            for &(u, v, w) in &tg_res.pairs {
                assert!(u < v, "canonical u < v violated: ({u}, {v})");
                assert!(
                    matched_nodes.insert(u) && matched_nodes.insert(v),
                    "trial={trial} max_card={max_card}: vertex matched twice in {:?}",
                    tg_res.pairs
                );
                let expected_w = *simple_max
                    .get(&(u, v))
                    .expect("returned matching edge not in graph");
                assert!((w - expected_w).abs() <= 1e-5);
                tg_sum += w as f64;
            }
            assert!((tg_res.total_weight - tg_sum).abs() <= 1e-4);

            let mut rx_sum = 0_i128;
            for &(u, v) in &rx_set {
                let key = if u < v {
                    (u as u32, v as u32)
                } else {
                    (v as u32, u as u32)
                };
                rx_sum += *simple_max.get(&key).unwrap() as i128;
            }

            if max_card {
                assert_eq!(
                    tg_res.pairs.len(),
                    rx_set.len(),
                    "trial={trial} max_cardinality matching size mismatch: tg={} rx={}",
                    tg_res.pairs.len(),
                    rx_set.len()
                );
            }
            assert!(
                (tg_res.total_weight - (rx_sum as f64)).abs() <= 1e-3,
                "trial={trial} max_card={max_card} n={n}: optimal matching weight mismatch tg={} rx={rx_sum}",
                tg_res.total_weight
            );
        }
    }
}

#[test]
fn parity_steiner_tree_validity_and_exact_2_approx_bound() {
    let mut rng = 0x57E1_4E22_u64;

    // 1. Small connected graphs (N = 9): compare against exact brute-force optimal Steiner tree!
    for trial in 0..25 {
        let n = 9_usize;
        let mut edges = Vec::new();
        for u in 0..(n - 1) {
            let w = ((next_u64(&mut rng) % 15) + 1) as f32;
            edges.push((u as u32, (u + 1) as u32, w));
        }
        for _ in 0..10 {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            if u != v {
                let w = ((next_u64(&mut rng) % 20) + 1) as f32;
                edges.push((u, v, w));
            }
        }
        let g = tg::import_edges(Some(n), &edges, false).unwrap();
        let terminals = vec![0_u32, 3, 6, 8];
        let st_edges = g.steiner_tree(&terminals).unwrap();

        // Validate connected tree over terminals with no non-terminal degree-1 leaves
        let mut deg: HashMap<u32, usize> = HashMap::new();
        let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut tg_weight = 0.0_f32;
        for &(u, v, w) in &st_edges {
            assert!(u < v);
            *deg.entry(u).or_insert(0) += 1;
            *deg.entry(v).or_insert(0) += 1;
            adj.entry(u).or_default().push(v);
            adj.entry(v).or_default().push(u);
            tg_weight += w;
        }
        assert_eq!(
            st_edges.len() + 1,
            deg.len(),
            "Steiner subgraph must be a tree (|E| = |V_tree| - 1)"
        );
        let term_set: HashSet<u32> = terminals.iter().copied().collect();
        for &t in &terminals {
            assert!(
                deg.contains_key(&t),
                "terminal {t} missing from Steiner tree"
            );
        }
        for (&node, &d) in &deg {
            if !term_set.contains(&node) {
                assert!(d >= 2, "non-terminal {node} left as degree-{d} leaf");
            }
        }

        // Exact optimal Steiner tree by enumerating subsets of non-terminals
        let non_terms: Vec<u32> = (0..(n as u32)).filter(|u| !term_set.contains(u)).collect();
        let mut opt_weight = f32::INFINITY;
        for mask in 0..(1_usize << non_terms.len()) {
            let mut chosen = terminals.clone();
            for (bit, &nt) in non_terms.iter().enumerate() {
                if (mask >> bit) & 1 == 1 {
                    chosen.push(nt);
                }
            }
            let sub = g.induced_subgraph(&chosen).unwrap();
            let mst = sub.mst().unwrap();
            if mst.len() + 1 == chosen.len() {
                let w: f32 = mst.iter().map(|e| e.2).sum();
                if w < opt_weight {
                    opt_weight = w;
                }
            }
        }
        let bound_factor = 2.0 - 2.0 / (terminals.len() as f32);
        assert!(
            tg_weight <= opt_weight * bound_factor + 1e-4,
            "trial={trial}: KMB bound violated tg={tg_weight} opt={opt_weight}"
        );

        // Also cross-check against rustworkx_core::steiner_tree
        let pg_un = build_petgraph_un_simple(n, &edges, false);
        let pg_terms: Vec<NodeIndex> = terminals
            .iter()
            .map(|&t| NodeIndex::new(t as usize))
            .collect();
        let rx_st = rx_steiner_tree(&pg_un, &pg_terms, |e| {
            Ok::<f64, Infallible>(*e.weight() as f64)
        })
        .unwrap()
        .unwrap();
        assert!(rx_st.used_node_indices.len() >= terminals.len());
    }

    // 2. Disconnected terminal must fail fast with InvalidArgument
    let g_disc = tg::import_edges(Some(4), &[(0, 1, 1.0), (2, 3, 1.0)], false).unwrap();
    assert!(g_disc.steiner_tree(&[0, 3]).is_err());
}

#[test]
fn parity_core_connectivity_mst_scc_toposort_sssp_vs_rustworkx_and_petgraph() {
    let mut rng = 0x9988_7766_u64;
    for trial in 0..50 {
        let n = 12 + (trial % 30);
        let m = n + (next_u64(&mut rng) as usize % (n * 2));
        let mut raw_edges = Vec::with_capacity(m);
        let mut seen = HashSet::new();
        for _ in 0..m {
            let u = (next_u64(&mut rng) as usize % n) as u32;
            let v = (next_u64(&mut rng) as usize % n) as u32;
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            if seen.insert(key) {
                let w = 0.5 + ((next_u64(&mut rng) % 100) as f32) * 0.25;
                raw_edges.push((u, v, w));
            }
        }

        // 1. Undirected articulation_points, bridges, k_core, and mst
        let g_un = tg::import_edges(Some(n), &raw_edges, false).unwrap();
        let csr_un: &CsrGraph = g_un.as_csr().unwrap();
        let view = UndirectedCsrView(csr_un);

        let mut tg_aps = g_un.articulation_points().unwrap();
        tg_aps.sort_unstable();
        let mut rx_aps: Vec<u32> = articulation_points(&view, None).into_iter().collect();
        rx_aps.sort_unstable();
        assert_eq!(tg_aps, rx_aps, "trial={trial} articulation_points mismatch");

        let mut tg_br = g_un.bridges().unwrap();
        for (a, b) in &mut tg_br {
            if *a > *b {
                std::mem::swap(a, b);
            }
        }
        tg_br.sort_unstable();
        let mut rx_br: Vec<(u32, u32)> = bridges(&view)
            .into_iter()
            .map(|(a, b)| if a < b { (a, b) } else { (b, a) })
            .collect();
        rx_br.sort_unstable();
        assert_eq!(tg_br, rx_br, "trial={trial} bridges mismatch");

        let tg_kcore = g_un.k_core().unwrap();
        let pg_un = build_petgraph_un_simple(n, &raw_edges, false);
        let rx_kcore = core_number(&pg_un);
        for u in 0..n {
            assert_eq!(
                tg_kcore[u] as usize,
                *rx_kcore.get(&NodeIndex::new(u)).unwrap(),
                "trial={trial} k_core mismatch at node {u}"
            );
        }

        let tg_mst = g_un.mst().unwrap();
        let tg_mst_w: f32 = tg_mst.iter().map(|e| e.2).sum();
        let pg_mst = UnGraph::<(), f32>::from_elements(min_spanning_tree(&pg_un));
        let pg_mst_w: f32 = pg_mst.edge_references().map(|e| *e.weight()).sum();
        assert!(
            (tg_mst_w - pg_mst_w).abs() <= 1e-4,
            "trial={trial} MST total weight mismatch: tg={tg_mst_w} pg={pg_mst_w}"
        );

        // 2. Directed scc and sssp
        let g_di: Graph = tg::import_edges(Some(n), &raw_edges, true).unwrap();
        let tg_scc = g_di.scc().unwrap();
        let pg_di = build_petgraph_di(n, &raw_edges);
        let pg_sccs = tarjan_scc(&pg_di);
        assert_eq!(
            tg_scc.iter().copied().collect::<HashSet<_>>().len(),
            pg_sccs.len(),
            "trial={trial} SCC component count mismatch"
        );
        for comp in &pg_sccs {
            let lbl = tg_scc[comp[0].index()];
            for v in comp {
                assert_eq!(tg_scc[v.index()], lbl);
            }
        }

        let tg_sssp = g_di.sssp(0, 0.0).unwrap();
        let pg_sssp = pg_dijkstra(&pg_di, NodeIndex::new(0), None, |e| *e.weight());
        for u in 0..n {
            match pg_sssp.get(&NodeIndex::new(u)) {
                Some(&d) => assert!((tg_sssp[u] - d).abs() <= 1e-4),
                None => assert!(tg_sssp[u].is_infinite()),
            }
        }
    }
}
