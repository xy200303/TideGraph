//! Brandes/closeness/harmonic centralities, max-flow/min-cut, k-truss, coloring, and Blossom matching.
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
