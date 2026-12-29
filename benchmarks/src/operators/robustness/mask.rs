//! 32-bit `RoaringBitmap` pushdown selectivity and exactness curve.

use crate::datasets::next_u64;
use crate::metrics::max_abs_diff;
use serde::Serialize;
use std::time::Instant;
use tidegraph::{self as tg, Engine};

#[derive(Serialize)]
pub struct RoaringSelectivityPoint {
    pub selectivity_pct: f64,
    pub allowed_nodes: usize,
    pub roaring_bytes: usize,
    pub zero_copy_pr_ms: f64,
    pub materialized_induced_plus_pr_ms: f64,
    pub speedup_vs_materialized: f64,
    pub linf_vs_induced_exact: f64,
}

pub fn eval_roaring_selectivity_curve() -> tg::Result<Vec<RoaringSelectivityPoint>> {
    let n = 50_000_usize;
    let mut rng = 0x70A2_19BB_u64;
    let mut edges = Vec::with_capacity(400_000);
    for _ in 0..400_000 {
        let u = (next_u64(&mut rng) as usize % n) as u32;
        let v = (next_u64(&mut rng) as usize % n) as u32;
        if u != v {
            edges.push((u, v, 1.0_f32));
        }
    }
    let g = tg::import_edges(Some(n), &edges, true)?;
    let mut points = Vec::new();

    for &pct in &[1.0_f64, 5.0, 20.0, 50.0] {
        let k = ((n as f64) * (pct / 100.0)).round() as usize;
        let step = (n / k).max(1);
        let allowed: Vec<u32> = (0..n).step_by(step).take(k).map(|x| x as u32).collect();
        let mask_bytes = tg::encode_roaring(&allowed)?;

        // Warm CSC cache once so steady-state query latency is measured cleanly:
        let _ = g.in_degree(0);
        let t0 = Instant::now();
        let pr_roar = g.pagerank_roaring(0.85, 40, 1e-6, &mask_bytes)?;
        let zero_copy_pr_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let induced = g.filter_nodes_roaring(&mask_bytes)?;
        let pr_ind = induced.pagerank_on(0.85, 40, 1e-6, Engine::Cpu)?;
        let materialized_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let gathered: Vec<f32> = allowed
            .iter()
            .map(|&u| pr_roar.scores[u as usize])
            .collect();
        let linf = max_abs_diff(&gathered, &pr_ind.scores);

        points.push(RoaringSelectivityPoint {
            selectivity_pct: pct,
            allowed_nodes: allowed.len(),
            roaring_bytes: mask_bytes.len(),
            zero_copy_pr_ms,
            materialized_induced_plus_pr_ms: materialized_ms,
            speedup_vs_materialized: materialized_ms / zero_copy_pr_ms.max(0.01),
            linf_vs_induced_exact: linf,
        });
    }
    Ok(points)
}
