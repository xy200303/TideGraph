//! Same-process head-to-head Rust benchmark comparing TideGraph's 100% native CSR algorithms
//! against `rustworkx-core 0.18` and `petgraph 0.8` on identical deterministic graphs.
//!
//! Run with:
//!   `cargo run --manifest-path benchmarks/Cargo.toml --release --locked --example rustworkx_head_to_head`

use std::collections::BTreeMap;
use std::convert::Infallible;
use tg_bench::profiler::{TimingStat, measure_runs};

use petgraph::algo::{
    dijkstra as pg_dijkstra, ford_fulkerson, min_spanning_tree, tarjan_scc, toposort as pg_toposort,
};
use petgraph::data::FromElements;
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use rustworkx_core::centrality::{betweenness_centrality, closeness_centrality};
use rustworkx_core::coloring::greedy_node_color;
use rustworkx_core::connectivity::{
    articulation_points, bridges, core_number, find_cycle as rx_find_cycle,
};
use rustworkx_core::dictmap::DictMap;
use rustworkx_core::max_weight_matching::max_weight_matching;
use rustworkx_core::shortest_path::{
    astar as rx_astar, bellman_ford as rx_bellman_ford, k_shortest_path as rx_k_shortest_path,
};
use rustworkx_core::steiner_tree::steiner_tree as rx_steiner_tree;
use tidegraph::{self as tg, Result};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gen_scale_free_simple(n: usize, m_attach: usize, seed: u64) -> Vec<(u32, u32, f32)> {
    let mut rng = seed;
    let init_k = (m_attach + 1).min(n);
    let mut map: BTreeMap<(u32, u32), f32> = BTreeMap::new();
    let mut pool = Vec::with_capacity(n * m_attach * 2 + init_k * init_k);

    for u in 0..init_k {
        for v in (u + 1)..init_k {
            let w = ((next_u64(&mut rng) % 100) + 1) as f32;
            map.insert((u as u32, v as u32), w);
            pool.push(u as u32);
            pool.push(v as u32);
        }
    }
    for u in init_k..n {
        let mut added = 0;
        let mut tries = 0;
        while added < m_attach && tries < m_attach * 8 {
            tries += 1;
            let v = if pool.is_empty() {
                (next_u64(&mut rng) as usize % u) as u32
            } else {
                pool[next_u64(&mut rng) as usize % pool.len()]
            };
            if v as usize == u {
                continue;
            }
            let key = if (u as u32) < v {
                (u as u32, v)
            } else {
                (v, u as u32)
            };
            if let std::collections::btree_map::Entry::Vacant(e) = map.entry(key) {
                let w = ((next_u64(&mut rng) % 100) + 1) as f32;
                e.insert(w);
                pool.push(u as u32);
                pool.push(v);
                added += 1;
            }
        }
    }
    map.into_iter().map(|((u, v), w)| (u, v, w)).collect()
}

fn gen_dag(n: usize, avg_out: usize, seed: u64, allow_negative: bool) -> Vec<(u32, u32, f32)> {
    let mut rng = seed;
    let mut edges = Vec::with_capacity(n * avg_out);
    for u in 0..(n.saturating_sub(1)) {
        let span = (n - 1 - u).min(avg_out * 16).max(1);
        for k in 0..avg_out {
            let offset = 1 + ((next_u64(&mut rng) as usize + k * 7) % span);
            let v = (u + offset).min(n - 1);
            let w = if allow_negative {
                ((next_u64(&mut rng) % 120) as i32 - 30) as f32 * 0.25
            } else {
                1.0 + ((next_u64(&mut rng) % 100) as f32) * 0.25
            };
            edges.push((u as u32, v as u32, w));
        }
    }
    edges
}

fn build_ungraph(n: usize, edges: &[(u32, u32, f32)]) -> UnGraph<(), f32> {
    let mut g = UnGraph::<(), f32>::with_capacity(n, edges.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(u, v, w) in edges {
        g.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
    }
    g
}

fn build_digraph(n: usize, edges: &[(u32, u32, f32)]) -> DiGraph<(), f32> {
    let mut g = DiGraph::<(), f32>::with_capacity(n, edges.len());
    for _ in 0..n {
        g.add_node(());
    }
    for &(u, v, w) in edges {
        g.add_edge(NodeIndex::new(u as usize), NodeIndex::new(v as usize), w);
    }
    g
}

fn print_row(op: &str, dataset: &str, tg: TimingStat, base_name: &str, baseline: TimingStat) {
    let comparable = base_name != "rustworkx::k_walk*";
    let row = serde_json::json!({
        "operator": op, "graph": dataset, "tidegraph": tg, "baseline": base_name,
        "comparison": baseline, "comparable": comparable,
    });
    println!("{row}");
}

fn main() -> Result<()> {
    tg::set_engine(tg::Engine::Cpu);
    // 1. Scale-free 100K nodes, ~400K undirected edges (800K directed arcs)
    let n_100k = 100_000_usize;
    let edges_100k = gen_scale_free_simple(n_100k, 4, 0x100_0001);
    let tg_un_100k = tg::import_edges(Some(n_100k), &edges_100k, false)?;
    let pg_un_100k = build_ungraph(n_100k, &edges_100k);
    let ds_100k = format!("BA ({n_100k}, {})", edges_100k.len());

    // SSSP / Dijkstra
    let tg_sssp = measure_runs(1, 5, "tg_sssp", || tg_un_100k.sssp(0, 0.0))?.0;
    let pg_sssp = measure_runs(1, 5, "pg_sssp", || {
        Ok(pg_dijkstra(&pg_un_100k, NodeIndex::new(0), None, |e| {
            *e.weight()
        }))
    })?
    .0;

    print_row(
        "sssp (Dijkstra/Delta)",
        &ds_100k,
        tg_sssp,
        "petgraph::dijkstra",
        pg_sssp,
    );

    // A* point-to-point
    let target_100k = (n_100k - 1) as u32;
    let tg_astar = measure_runs(1, 5, "tg_astar", || tg_un_100k.astar(0, target_100k))?.0;
    let rx_astar_ms = measure_runs(1, 5, "rx_astar_ms", || {
        Ok({
            rx_astar(
                &pg_un_100k,
                NodeIndex::new(0),
                |v| Ok::<bool, Infallible>(v.index() as u32 == target_100k),
                |e| Ok::<f64, Infallible>(*e.weight() as f64),
                |_| Ok::<f64, Infallible>(0.0),
            )
        })
    })?
    .0;

    print_row(
        "astar (point-to-point)",
        &ds_100k,
        tg_astar,
        "rustworkx::astar",
        rx_astar_ms,
    );

    // K-Core
    let tg_kcore = measure_runs(1, 5, "tg_kcore", || tg_un_100k.k_core())?.0;
    let rx_kcore = measure_runs(1, 5, "rx_kcore", || Ok(core_number(&pg_un_100k)))?.0;
    print_row(
        "k_core",
        &ds_100k,
        tg_kcore,
        "rustworkx::core_num",
        rx_kcore,
    );

    // Articulation Points & Bridges
    let tg_ap = measure_runs(1, 5, "tg_ap", || tg_un_100k.articulation_points())?.0;
    let rx_ap = measure_runs(1, 5, "rx_ap", || Ok(articulation_points(&pg_un_100k, None)))?.0;
    print_row(
        "articulation_points",
        &ds_100k,
        tg_ap,
        "rustworkx::art_pts",
        rx_ap,
    );

    let tg_br = measure_runs(1, 5, "tg_br", || tg_un_100k.bridges())?.0;
    let rx_br = measure_runs(1, 5, "rx_br", || Ok(bridges(&pg_un_100k)))?.0;
    print_row("bridges", &ds_100k, tg_br, "rustworkx::bridges", rx_br);

    // MST
    let tg_mst = measure_runs(1, 5, "tg_mst", || tg_un_100k.mst())?.0;
    let pg_mst = measure_runs(1, 5, "pg_mst", || {
        Ok(UnGraph::<(), f32>::from_elements(min_spanning_tree(&pg_un_100k)).edge_count())
    })?
    .0;

    print_row("mst", &ds_100k, tg_mst, "petgraph::mst", pg_mst);

    // Greedy Coloring
    let tg_col = measure_runs(1, 5, "tg_col", || tg_un_100k.greedy_coloring())?.0;
    let rx_col = measure_runs(1, 5, "rx_col", || Ok(greedy_node_color(&pg_un_100k)))?.0;
    print_row(
        "greedy_coloring",
        &ds_100k,
        tg_col,
        "rustworkx::color",
        rx_col,
    );

    // Steiner Tree (8 terminals on 50K scale-free graph)
    let n_50k = 50_000_usize;
    let edges_50k = gen_scale_free_simple(n_50k, 4, 0x50_0001);
    let tg_un_50k = tg::import_edges(Some(n_50k), &edges_50k, false)?;
    let pg_un_50k = build_ungraph(n_50k, &edges_50k);
    let terms_u32 = [0_u32, 100, 1_500, 7_777, 15_000, 28_000, 39_000, 49_999];
    let terms_pg: Vec<NodeIndex> = terms_u32
        .iter()
        .map(|&t| NodeIndex::new(t as usize))
        .collect();
    let ds_50k = format!("BA ({n_50k}, {}, |T|=8)", edges_50k.len());
    let tg_st = measure_runs(1, 5, "tg_st", || tg_un_50k.steiner_tree(&terms_u32))?.0;
    let rx_st = measure_runs(1, 5, "rx_st", || {
        Ok({
            rx_steiner_tree(&pg_un_50k, &terms_pg, |e| {
                Ok::<f64, Infallible>(*e.weight() as f64)
            })
        })
    })?
    .0;

    print_row(
        "steiner_tree (|T|=8)",
        &ds_50k,
        tg_st,
        "rustworkx::steiner",
        rx_st,
    );

    // 2. Directed 100K DAG / Scale-Free: Toposort, FindCycle, SCC, Bellman-Ford
    let dag_100k = gen_dag(n_100k, 4, 0xDA6_0100, false);
    let tg_dag_100k = tg::import_edges(Some(n_100k), &dag_100k, true)?;
    let pg_dag_100k = build_digraph(n_100k, &dag_100k);
    let ds_dag = format!("DAG ({n_100k}, {})", dag_100k.len());

    let tg_topo = measure_runs(1, 5, "tg_topo", || tg_dag_100k.toposort())?.0;
    let pg_topo = measure_runs(1, 5, "pg_topo", || Ok(pg_toposort(&pg_dag_100k, None)))?.0;
    print_row("toposort", &ds_dag, tg_topo, "petgraph::toposort", pg_topo);

    let tg_cyc = measure_runs(1, 5, "tg_cyc", || tg_dag_100k.find_cycle(None))?.0;
    let rx_cyc = measure_runs(1, 5, "rx_cyc", || Ok(rx_find_cycle(&pg_dag_100k, None)))?.0;
    print_row("find_cycle", &ds_dag, tg_cyc, "rustworkx::cycle", rx_cyc);

    let tg_di_100k = tg::import_edges(Some(n_100k), &edges_100k, true)?;
    let pg_di_100k = build_digraph(n_100k, &edges_100k);
    let tg_scc = measure_runs(1, 5, "tg_scc", || tg_di_100k.scc())?.0;
    let pg_scc = measure_runs(1, 5, "pg_scc", || Ok(tarjan_scc(&pg_di_100k)))?.0;
    print_row("scc (Tarjan)", &ds_100k, tg_scc, "petgraph::tarjan", pg_scc);

    // Negative-weight DAG Bellman-Ford (20K nodes, 80K edges)
    let n_20k = 20_000_usize;
    let dag_neg_20k = gen_dag(n_20k, 4, 0xBF2_0000, true);
    let tg_bf_20k = tg::import_edges(Some(n_20k), &dag_neg_20k, true)?;
    let pg_bf_20k = build_digraph(n_20k, &dag_neg_20k);
    let ds_bf = format!("NegDAG ({n_20k}, {})", dag_neg_20k.len());
    let tg_bf = measure_runs(1, 5, "tg_bf", || tg_bf_20k.bellman_ford(0))?.0;
    let rx_bf = measure_runs(1, 5, "rx_bf", || {
        Ok({
            let out: std::result::Result<Option<DictMap<NodeIndex, f64>>, Infallible> =
                rx_bellman_ford(
                    &pg_bf_20k,
                    NodeIndex::new(0),
                    |e| Ok(*e.weight() as f64),
                    None,
                );
            out
        })
    })?
    .0;

    print_row("bellman_ford", &ds_bf, tg_bf, "rustworkx::bellman", rx_bf);

    // 3. Exact All-Pairs Centrality (Betweenness & Closeness on 2,000-node BA graph)
    let n_2k = 2_000_usize;
    let edges_2k = gen_scale_free_simple(n_2k, 4, 0x2000_BC01);
    let tg_un_2k = tg::import_edges(Some(n_2k), &edges_2k, false)?;
    let pg_un_2k = build_ungraph(n_2k, &edges_2k);
    let ds_2k = format!("BA ({n_2k}, {})", edges_2k.len());

    let tg_bc = measure_runs(1, 5, "tg_bc", || {
        tg_un_2k.betweenness_centrality(None, true)
    })?
    .0;
    let rx_bc = measure_runs(1, 5, "rx_bc", || {
        Ok(betweenness_centrality(&pg_un_2k, false, true, 50))
    })?
    .0;
    print_row(
        "betweenness (exact)",
        &ds_2k,
        tg_bc,
        "rustworkx::brandes",
        rx_bc,
    );

    let tg_cc = measure_runs(1, 5, "tg_cc", || tg_un_2k.closeness_centrality(None))?.0;
    let rx_cc = measure_runs(1, 5, "rx_cc", || {
        Ok(closeness_centrality(&pg_un_2k, true, 50))
    })?
    .0;
    print_row(
        "closeness (exact)",
        &ds_2k,
        tg_cc,
        "rustworkx::close",
        rx_cc,
    );

    // 4. Yen's K-Shortest Loopless Paths (K=5 on 100K BA graph & 2K BA graph)
    // Note: rustworkx::k_shortest_path computes only the scalar length of the k-th walk (allowing cycles)
    // whereas TideGraph computes all 1..=K loopless simple paths with full vertex sequences.
    let tg_ksp_100k = measure_runs(1, 5, "tg_ksp_100k", || {
        tg_un_100k.k_shortest_paths(0, target_100k, 5)
    })?
    .0;
    let rx_ksp_100k = measure_runs(1, 5, "rx_ksp_100k", || {
        Ok({
            let out: std::result::Result<DictMap<NodeIndex, f64>, Infallible> = rx_k_shortest_path(
                &pg_un_100k,
                NodeIndex::new(0),
                Some(NodeIndex::new(n_100k - 1)),
                5,
                |e| Ok(*e.weight() as f64),
            );
            out
        })
    })?
    .0;

    print_row(
        "k_shortest_paths (K=5)",
        &ds_100k,
        tg_ksp_100k,
        "rustworkx::k_walk*",
        rx_ksp_100k,
    );

    // 5. Dinic Max-Flow + Min-Cut vs petgraph::ford_fulkerson (100K DAG)
    let tg_mf = measure_runs(1, 5, "tg_mf", || {
        tg_dag_100k.max_flow(0, (n_100k - 1) as u32)
    })?
    .0;
    let pg_mf = measure_runs(1, 5, "pg_mf", || {
        Ok(ford_fulkerson(&pg_dag_100k, NodeIndex::new(0), NodeIndex::new(n_100k - 1)).0)
    })?
    .0;

    print_row(
        "max_flow (Dinic+MinCut)",
        &ds_dag,
        tg_mf,
        "petgraph::ford_fulk",
        pg_mf,
    );

    // 6. K-Truss & Link Prediction (TideGraph native CSR; not implemented in rustworkx-core / petgraph)
    let tg_ktruss = measure_runs(1, 5, "tg_ktruss", || tg_un_100k.k_truss())?.0;
    println!(
        "{}",
        serde_json::json!({"operator": "k_truss (edge peeling)", "graph": ds_100k, "tidegraph": tg_ktruss, "comparable": false})
    );
    let pairs_100k: Vec<(u32, u32)> = (0..100_000_u32)
        .map(|i| (i, (i * 7 + 13) % 100_000))
        .collect();
    let tg_lp = measure_runs(1, 5, "tg_lp", || {
        tg_un_100k.link_prediction(&pairs_100k, tg::LinkPredictionMetric::AdamicAdar)
    })?
    .0;

    println!(
        "{}",
        serde_json::json!({"operator": "link_prediction (100K)", "graph": ds_100k, "tidegraph": tg_lp, "comparable": false})
    );

    // 7. Edmonds Blossom Maximum-Weight Matching (N = 400 non-bipartite BA graph)
    let n_400 = 400_usize;
    let edges_400 = gen_scale_free_simple(n_400, 3, 0x400_ED01);
    let tg_un_400 = tg::import_edges(Some(n_400), &edges_400, false)?;
    let pg_un_400 = build_ungraph(n_400, &edges_400);
    let ds_400 = format!("BA ({n_400}, {})", edges_400.len());
    let tg_mwm = measure_runs(1, 5, "tg_mwm", || tg_un_400.max_weight_matching(true))?.0;
    let rx_mwm = measure_runs(1, 5, "rx_mwm", || {
        Ok({
            max_weight_matching(
                &pg_un_400,
                true,
                |e| Ok::<i128, Infallible>(*e.weight() as i128),
                false,
            )
        })
    })?
    .0;

    print_row(
        "max_weight_matching",
        &ds_400,
        tg_mwm,
        "rustworkx::blossom",
        rx_mwm,
    );

    Ok(())
}
