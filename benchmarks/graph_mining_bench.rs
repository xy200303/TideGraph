//! Reproducible all-scale graph construction & information mining benchmark:
//! evaluates rarity IDF feature encoding, projection-free bipartite PPR, streaming Top-K Jaccard
//! co-occurrence graph construction under extreme power-law hub skew, Cosine KNN, and Leiden/K-Core/Triangles.

use std::time::Instant;

use tidegraph::{self as tg, BuildOpts, Engine, Result};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn main() {
    if let Err(e) = run_benchmark() {
        eprintln!("benchmark error: {}", e);
        std::process::exit(1);
    }
}

fn run_benchmark() -> Result<()> {
    let num_nodes: usize = 20_000;
    let num_clusters: usize = 200;
    let top_k: usize = 32;
    let threshold_tau: f32 = 0.35;

    println!(
        "=== TideGraph Power-Law Graph Construction & Mining Benchmark ===\n\
         Nodes: {} | All-pairs search space: {} pairs | Super-hub skew: 80%",
        num_nodes,
        (num_nodes as u64) * ((num_nodes - 1) as u64) / 2
    );

    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    let mut raw_indptr = Vec::with_capacity(num_nodes + 1);
    let mut raw_indices = Vec::with_capacity(num_nodes * 15);
    raw_indptr.push(0_i64);

    for i in 0..num_nodes {
        for hub_id in 0..5_u32 {
            if (next_u64(&mut rng) % 100) < 80 {
                raw_indices.push(hub_id);
            }
        }
        let cid = (i % num_clusters) as u32;
        for m in 0..6_u32 {
            if (next_u64(&mut rng) % 100) < 90 {
                raw_indices.push(100 + cid * 10 + m);
            }
        }
        for _ in 0..3 {
            let bg = 5_000 + (next_u64(&mut rng) % 5_000) as u32;
            raw_indices.push(bg);
        }
        raw_indptr.push(raw_indices.len() as i64);
    }

    let t0 = Instant::now();
    let features = tg::encode_features_csr(num_nodes, &raw_indptr, &raw_indices, true)?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[1] Rarity IDF Feature Encoding: {:.2} ms (unique features: {}, bipartite edges: {})",
        encode_ms,
        features.num_features(),
        features.as_raw().indices.len()
    );

    let t1 = Instant::now();
    let ppr = features.implicit_ppr(&[0], 0.85, 25, 1e-5)?;
    let ppr_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[2] Zero-Materialization Bipartite PPR: {:.2} ms ({} iters, L1 residual {:.2e})",
        ppr_ms, ppr.iterations, ppr.residual_l1
    );

    let t2 = Instant::now();
    let opts = BuildOpts::new(top_k, threshold_tau).with_tile_nodes(5_000);
    let sim_graph = features.build_jaccard_on(&opts, Engine::Cpu)?;
    let build_ms = t2.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[3] Exact Prefix-Filtered Top-{} Jaccard Build (4 Ping-Pong tiles): {:.2} ms (kept edges: {})",
        top_k,
        build_ms,
        sim_graph.num_edges()
    );

    let t3 = Instant::now();
    let leiden = sim_graph.leiden(1.0)?;
    let leiden_ms = t3.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[4] Multi-Level Leiden Community Detection: {:.2} ms (communities: {}, modularity Q: {:.4})",
        leiden_ms, leiden.num_communities, leiden.modularity
    );

    let t4 = Instant::now();
    let tris = sim_graph.triangles_on(Engine::Cpu)?;
    let tri_ms = t4.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[5] Degree-Ordered DAG Triangle Counting: {:.2} ms (triangles: {}, avg clustering: {:.4})",
        tri_ms, tris.total_triangles, tris.average_clustering
    );

    Ok(())
}
