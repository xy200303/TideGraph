//! `petgraph` / `rustworkx-core` reference graph builders and exact combinatorial solvers.
#![allow(unused_imports)]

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

pub(super) fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn build_petgraph_di(n: usize, edges: &[(u32, u32, f32)]) -> DiGraph<(), f32> {
    let mut g = DiGraph::<(), f32>::with_capacity(n, edges.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(u, v, w) in edges {
        g.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
    }
    g
}

pub(super) fn build_petgraph_un_simple(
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

pub(super) fn enumerate_all_simple_paths_exact(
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

    pub(super) fn dfs(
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

/// Independent reference fixed-point K-Truss solver via iterative triangle recounting.
pub(super) fn naive_reference_k_truss(
    n: usize,
    edges: &[(u32, u32, f32)],
) -> BTreeMap<(u32, u32), u32> {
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
