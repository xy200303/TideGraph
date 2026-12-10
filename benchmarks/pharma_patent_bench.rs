//! Synthetic power-law pharma patent gene-target benchmark measuring rarity encoding,
//! streaming Top-K Jaccard construction, projection-free PPR, Leiden clustering, and GraphAr compression.

use std::time::Instant;

use tidegraph_core::{Result, TideGraphError};
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{Context, ContextConfig, JaccardBuildOptions};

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
    let num_patents: usize = 20_000;
    let num_clusters: usize = 200;
    let top_k: usize = 32;
    let threshold_tau: f32 = 0.35;

    println!(
        "=== TideGraph Power-Law Pharma Patent Benchmark ===\n\
         Patents: {} | Naive all-pairs space: {} pairs | Super-hub prevalence: 80%",
        num_patents,
        (num_patents as u64) * ((num_patents - 1) as u64) / 2
    );

    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    let mut raw_indptr = Vec::with_capacity(num_patents + 1);
    let mut raw_indices = Vec::with_capacity(num_patents * 18);
    raw_indptr.push(0_i64);

    for i in 0..num_patents {
        // 5 ubiquitous super-hub genes (IDs 0..5) appearing in 80% of patents
        for hub_id in 0..5_u32 {
            if (next_u64(&mut rng) % 100) < 80 {
                raw_indices.push(hub_id);
            }
        }
        // Therapeutic rare-target cluster signature (6 specific targets per cluster)
        let cid = (i % num_clusters) as u32;
        for m in 0..6_u32 {
            if (next_u64(&mut rng) % 100) < 90 {
                raw_indices.push(100 + cid * 10 + m);
            }
        }
        // 3 long-tail background pathway mentions out of 5,000 genes
        for _ in 0..3 {
            let bg = 5_000 + (next_u64(&mut rng) % 5_000) as u32;
            raw_indices.push(bg);
        }
        raw_indptr.push(raw_indices.len() as i64);
    }

    let ctx = Context::new(ContextConfig {
        device: ComputeDevice::CpuSimd,
        tile_nodes: 5_000,
        ..ContextConfig::default()
    })
    .map_err(|e| TideGraphError::Runtime(e.to_string()))?;

    let t0 = Instant::now();
    let bi = ctx.encode_csr_sets(num_patents, &raw_indptr, &raw_indices, true)?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[1] Rarity IDF Encoding: {:.2} ms (unique entities: {}, bipartite edges: {})",
        encode_ms,
        bi.num_entities,
        bi.indices.len()
    );

    let t1 = Instant::now();
    let ppr = ctx.compute_implicit_ppr(&bi, &[0], 0.85, 25, 1e-5)?;
    let ppr_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[2] Zero-Materialization Bipartite PPR: {:.2} ms ({} iters, L1 residual {:.2e})",
        ppr_ms, ppr.iterations, ppr.residual_l1
    );

    let t2 = Instant::now();
    let sim_graph = ctx.build_jaccard_graph(
        &bi,
        &JaccardBuildOptions {
            top_k,
            threshold_tau,
            mode: SimilarityMode::Exact,
            tile_nodes: Some(5_000),
            save_graphar_dir: None,
        },
    )?;
    let build_ms = t2.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[3] Exact Prefix-Filtered Top-{} Jaccard Build (4 tiles Ping-Pong): {:.2} ms (kept edges: {})",
        top_k,
        build_ms,
        sim_graph.num_edges()
    );

    let t3 = Instant::now();
    let leiden = ctx.compute_leiden(&sim_graph, 1.0)?;
    let leiden_ms = t3.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[4] Multi-Level Leiden Community Detection: {:.2} ms (communities: {}, modularity Q: {:.4})",
        leiden_ms, leiden.num_communities, leiden.modularity
    );

    Ok(())
}
