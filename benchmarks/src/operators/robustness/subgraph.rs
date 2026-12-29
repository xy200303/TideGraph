//! Anti-hub penalized `ContextSubgraph` and temporal `CausalSubgraph` adversarial evaluations.

use serde::Serialize;
use std::collections::HashSet;
use std::time::Instant;
use tidegraph::{self as tg, CausalSubgraphOpts, CausalTimeOrder, ContextSubgraphOpts};

#[derive(Serialize)]
pub struct ContextSubgraphEval {
    pub total_nodes: usize,
    pub total_edges: usize,
    pub planted_bridge_nodes: Vec<u32>,
    pub naive_2hop_bfs_nodes: usize,
    pub naive_2hop_hub_contamination_pct: f64,
    pub naive_2hop_ms: f64,
    pub unpenalized_ctx_bridge_recall_pct: f64,
    pub unpenalized_ctx_hub_ratio_pct: f64,
    pub penalized_ctx_nodes: usize,
    pub penalized_ctx_edges: usize,
    pub penalized_ctx_bridge_recall_pct: f64,
    pub penalized_ctx_hub_contamination_pct: f64,
    pub penalized_ctx_ms: f64,
    pub sweep_penalties: Vec<PenaltySweepPoint>,
}

#[derive(Serialize)]
pub struct PenaltySweepPoint {
    pub degree_penalty: f32,
    pub bridge_recall_pct: f64,
    pub hub_contamination_pct: f64,
    pub elapsed_ms: f64,
}

#[derive(Serialize)]
pub struct CausalSubgraphEval {
    pub total_nodes: usize,
    pub total_temporal_edges: usize,
    pub injected_backward_traps: usize,
    pub injected_equal_ts_bursts: usize,
    pub injected_stale_lag_traps: usize,
    pub non_decreasing_nodes: usize,
    pub non_decreasing_backward_leaks: usize,
    pub non_decreasing_stale_leaks: usize,
    pub non_decreasing_equal_ts_admitted: usize,
    pub non_decreasing_ms: f64,
    pub strictly_increasing_nodes: usize,
    pub strictly_increasing_backward_leaks: usize,
    pub strictly_increasing_equal_ts_leaks: usize,
    pub strictly_increasing_ms: f64,
}

pub fn eval_context_subgraph_blackhole() -> tg::Result<ContextSubgraphEval> {
    // 20,000-node Knowledge Graph with 3 query anchors (0, 1, 2),
    // 9 planted specific reasoning bridge entities (10..=18, including zero-out-degree sink entities),
    // and 5 black-hole super-hubs (20..=24) each connected to 15,000 background noise entities!
    let n = 20_000_usize;
    let anchors = [0_u32, 1, 2];
    let planted_bridges: Vec<u32> = (10..=18_u32).collect();
    let super_hubs = [20_u32, 21, 22, 23, 24];

    let mut edges: Vec<(u32, u32, f32, u16, i64)> = Vec::with_capacity(90_000);
    let mut seq = 1_i64;
    // Specific high-signal multi-anchor reasoning paths:
    for &(u, v, w) in &[
        (0_u32, 10_u32, 2.5_f32),
        (10, 11, 2.4),
        (1, 11, 2.5), // sink bridge 11 reached by anchors 0 & 1
        (1, 12, 2.3),
        (12, 13, 2.4),
        (2, 13, 2.5), // sink bridge 13 reached by anchors 1 & 2
        (0, 14, 2.2),
        (14, 15, 2.2),
        (15, 2, 2.3),
        (10, 16, 2.0),
        (16, 17, 2.0),
        (17, 18, 2.0),
        (18, 1, 2.1),
    ] {
        edges.push((u, v, w, 1, seq));
        seq += 1;
    }

    // Connect anchors ALSO to the 5 generic black-hole hubs (e.g. "Country: China", "Type: Document"):
    for &a in &anchors {
        for &h in &super_hubs {
            edges.push((a, h, 1.5, 2, seq));
            seq += 1;
            edges.push((h, a, 1.0, 2, seq));
            seq += 1;
        }
    }
    // Each super-hub connects out & in to 15,000 background noise entities (`100..15100`):
    for (hi, &h) in super_hubs.iter().enumerate() {
        for v in (100 + hi * 800)..(15_100 + hi * 800) {
            let vid = (v % (n - 200) + 100) as u32;
            edges.push((h, vid, 1.0, 3, seq));
            seq += 1;
        }
    }

    let g = tg::import_typed_edges(Some(n), &edges, None, true)?;
    let ug = g.to_undirected()?;

    // 1. Naive 2-hop neighborhood around anchors (what naive GraphRAG SQL/Cypher 2-hop expansion returns):
    let t0 = Instant::now();
    let sub_2hop = ug.subgraph(&anchors, 2)?;
    let naive_2hop_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let naive_nodes = sub_2hop.num_nodes();
    let naive_contam = ((naive_nodes.saturating_sub(anchors.len() + planted_bridges.len())) as f64
        / (naive_nodes.max(1) as f64))
        * 100.0;

    let bridge_set: HashSet<u32> = planted_bridges.iter().copied().collect();
    let mut sweep_penalties = Vec::new();
    for &pen in &[0.0_f32, 0.25, 0.50, 0.75, 1.0] {
        let opts = ContextSubgraphOpts {
            anchors: vec![(0, 1.0), (1, 1.0), (2, 1.0)],
            degree_penalty: pen,
            max_nodes: 20,
            max_edges: 64,
            max_hops: 3,
            bridge_anchors: true,
            ..ContextSubgraphOpts::default()
        };
        let t0 = Instant::now();
        let res = g.context_subgraph(&opts)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let hit_bridges = res
            .nodes
            .iter()
            .filter(|nd| bridge_set.contains(&nd.node_id))
            .count();
        let noise_nodes = res.nodes.iter().filter(|nd| nd.node_id >= 20).count();
        sweep_penalties.push(PenaltySweepPoint {
            degree_penalty: pen,
            bridge_recall_pct: (hit_bridges as f64 / planted_bridges.len() as f64) * 100.0,
            hub_contamination_pct: (noise_nodes as f64 / res.nodes.len().max(1) as f64) * 100.0,
            elapsed_ms: ms,
        });
    }

    let unpen = &sweep_penalties[0];
    let best_opts = ContextSubgraphOpts {
        anchors: vec![(0, 1.0), (1, 1.0), (2, 1.0)],
        degree_penalty: 0.75,
        max_nodes: 20,
        max_edges: 64,
        max_hops: 3,
        bridge_anchors: true,
        ..ContextSubgraphOpts::default()
    };
    let t0 = Instant::now();
    let best_res = g.context_subgraph(&best_opts)?;
    let penalized_ctx_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let best_hits = best_res
        .nodes
        .iter()
        .filter(|nd| bridge_set.contains(&nd.node_id))
        .count();
    let best_noise = best_res.nodes.iter().filter(|nd| nd.node_id >= 20).count();

    Ok(ContextSubgraphEval {
        total_nodes: g.num_nodes(),
        total_edges: g.num_edges(),
        planted_bridge_nodes: planted_bridges.clone(),
        naive_2hop_bfs_nodes: naive_nodes,
        naive_2hop_hub_contamination_pct: naive_contam,
        naive_2hop_ms,
        unpenalized_ctx_bridge_recall_pct: unpen.bridge_recall_pct,
        unpenalized_ctx_hub_ratio_pct: unpen.hub_contamination_pct,
        penalized_ctx_nodes: best_res.nodes.len(),
        penalized_ctx_edges: best_res.edges.len(),
        penalized_ctx_bridge_recall_pct: (best_hits as f64 / planted_bridges.len() as f64) * 100.0,
        penalized_ctx_hub_contamination_pct: (best_noise as f64
            / best_res.nodes.len().max(1) as f64)
            * 100.0,
        penalized_ctx_ms,
        sweep_penalties,
    })
}

pub fn eval_causal_subgraph_adversarial() -> tg::Result<CausalSubgraphEval> {
    // 20,000-node temporal event graph:
    // - True strictly-increasing chain: 0 -> 1 -> ... -> 50 (t = 1000, 1010, ..., 1500, step +10ms)
    // - Equal-timestamp burst branches from chain nodes 1..=40 to 1001..=1040 (dt = 0ms)
    // - 5,000 backward time-travel trap edges from chain nodes to 2000..7000 (t_child < t_parent!)
    // - 3,000 excessive-lag stale edges from chain nodes to 8000..11000 (dt = +5,000ms > max_hop_lag_ms=200ms)
    let n = 20_000_usize;
    let mut edges: Vec<(u32, u32, f32, i64)> = Vec::with_capacity(10_000);
    for step in 0..50_u32 {
        let ts = 1000 + (step as i64 + 1) * 10;
        edges.push((step, step + 1, 1.0, ts));
    }
    let burst_count = 40_usize;
    for step in 1..=40_u32 {
        let parent_ts = 1000 + (step as i64) * 10;
        edges.push((step, 1000 + step, 1.0, parent_ts)); // equal timestamp dt = 0!
    }
    let backward_traps = 5_000_usize;
    for i in 0..backward_traps {
        let src = ((i % 49) + 1) as u32;
        let parent_ts = 1000 + (src as i64) * 10;
        let dst = (2000 + i) as u32;
        edges.push((src, dst, 1.0, parent_ts - 5 - ((i % 50) as i64))); // strictly earlier!
    }
    let stale_traps = 3_000_usize;
    for i in 0..stale_traps {
        let src = ((i % 49) + 1) as u32;
        let parent_ts = 1000 + (src as i64) * 10;
        let dst = (8000 + i) as u32;
        edges.push((src, dst, 1.0, parent_ts + 500 + ((i % 1000) as i64))); // lag >= 500ms > 200ms!
    }

    let g = tg::import_temporal_edges(Some(n), &edges, true)?;

    let t0 = Instant::now();
    let nd = g.causal_subgraph(&CausalSubgraphOpts {
        seeds: vec![(0, Some(1000))],
        max_hops: 60,
        max_nodes: 500,
        max_edges: 1_000,
        order: CausalTimeOrder::NonDecreasing,
        max_hop_lag_ms: Some(200),
        ..CausalSubgraphOpts::default()
    })?;
    let non_decreasing_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let nd_back_leaks = nd
        .nodes
        .iter()
        .filter(|x| (2000..7000).contains(&(x.node_id as usize)))
        .count();
    let nd_stale_leaks = nd
        .nodes
        .iter()
        .filter(|x| (8000..11000).contains(&(x.node_id as usize)))
        .count();
    let nd_equal_admitted = nd
        .nodes
        .iter()
        .filter(|x| (1001..=1040).contains(&(x.node_id as usize)))
        .count();

    let t0 = Instant::now();
    let si = g.causal_subgraph(&CausalSubgraphOpts {
        seeds: vec![(0, Some(1000))],
        max_hops: 60,
        max_nodes: 500,
        max_edges: 1_000,
        order: CausalTimeOrder::StrictlyIncreasing,
        max_hop_lag_ms: Some(200),
        ..CausalSubgraphOpts::default()
    })?;
    let strictly_increasing_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let si_back_leaks = si
        .nodes
        .iter()
        .filter(|x| (2000..7000).contains(&(x.node_id as usize)))
        .count();
    let si_equal_leaks = si
        .nodes
        .iter()
        .filter(|x| (1001..=1040).contains(&(x.node_id as usize)))
        .count();

    Ok(CausalSubgraphEval {
        total_nodes: n,
        total_temporal_edges: edges.len(),
        injected_backward_traps: backward_traps,
        injected_equal_ts_bursts: burst_count,
        injected_stale_lag_traps: stale_traps,
        non_decreasing_nodes: nd.nodes.len(),
        non_decreasing_backward_leaks: nd_back_leaks,
        non_decreasing_stale_leaks: nd_stale_leaks,
        non_decreasing_equal_ts_admitted: nd_equal_admitted,
        non_decreasing_ms,
        strictly_increasing_nodes: si.nodes.len(),
        strictly_increasing_backward_leaks: si_back_leaks,
        strictly_increasing_equal_ts_leaks: si_equal_leaks,
        strictly_increasing_ms,
    })
}
