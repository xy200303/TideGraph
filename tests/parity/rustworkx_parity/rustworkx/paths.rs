//! Shortest paths (`A*`, Bellman-Ford, Yen K-shortest), cycle, Steiner, and core connectivity parity.
#![allow(unused_imports)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use std::convert::Infallible;

use super::reference::*;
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
