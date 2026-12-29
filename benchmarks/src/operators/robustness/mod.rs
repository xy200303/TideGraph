//! End-to-end adversarial robustness, boundary degeneracy, and pathological topology runner.

pub mod input;
pub mod mask;
pub mod mvcc;
pub mod subgraph;
pub mod topology;

use crate::runner::{EphemeralCluster, write_json_pretty};
use input::{DirtyCaseReport, eval_dirty_data_matrix};
use mask::{RoaringSelectivityPoint, eval_roaring_selectivity_curve};
use mvcc::{MvccStressEval, eval_mvcc_concurrent_stress};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use subgraph::{
    CausalSubgraphEval, ContextSubgraphEval, eval_causal_subgraph_adversarial,
    eval_context_subgraph_blackhole,
};
use tidegraph as tg;
use topology::{
    AstarGridEval, BoundaryGraphReport, TopologyBenchReport, run_boundary_and_pathological_suites,
};

#[derive(Serialize)]
pub struct RobustnessReport {
    pub version: String,
    pub has_gpu: bool,
    pub has_flight: bool,
    pub has_redb: bool,
    pub has_object_store: bool,
    pub total_cases_executed: usize,
    pub total_cases_passed: usize,
    pub total_panics: usize,
    pub total_nan_leaks: usize,
    pub dirty_data_matrix: Vec<DirtyCaseReport>,
    pub boundary_degeneracies: Vec<BoundaryGraphReport>,
    pub pathological_topologies: Vec<TopologyBenchReport>,
    pub astar_grid_speedup: AstarGridEval,
    pub context_subgraph_eval: ContextSubgraphEval,
    pub causal_subgraph_eval: CausalSubgraphEval,
    pub mvcc_stress_eval: MvccStressEval,
    pub roaring_selectivity_curve: Vec<RoaringSelectivityPoint>,
}

pub fn run() -> tg::Result<()> {
    let tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("tidegraph_robustness_eval_{tag}"));
    fs::create_dir_all(&tmp_dir)?;

    println!(
        "=== TideGraph v0.5.0 Adversarial Dirty-Data, Boundary & Pathological Topology Suite ==="
    );
    println!(
        "Capabilities: gpu={}, flight={}, redb={}, object_store={}",
        tg::has_gpu_backend(),
        tg::has_flight_transport(),
        tg::has_redb_backend(),
        tg::has_object_store_backend()
    );

    let mut cluster = EphemeralCluster::boot_three_worker("rob_flight_3w", "rob_eval_token")?;
    let dist_engine = cluster.engine();
    // 1. Dirty Data & Numerical Poisoning Matrix
    println!("[1/4] Running dirty-data & numerical-poisoning torture matrix...");
    let dirty_data_matrix = eval_dirty_data_matrix(&tmp_dir, dist_engine.as_ref());
    for d in &dirty_data_matrix {
        println!(
            "  - [{}] {}: {} ({:.2} ms)",
            if d.passed { "PASS" } else { "FAIL" },
            d.id,
            d.detail,
            d.elapsed_ms
        );
    }

    let (boundary_degeneracies, pathological_topologies, astar_grid_speedup) =
        run_boundary_and_pathological_suites(&tmp_dir, dist_engine)?;
    // 4. v0.5.0 Online MVCC, Anti-Hub ContextSubgraph, Temporal CausalSubgraph & Roaring Selectivity
    println!(
        "[4/4] Evaluating v0.5.0 ContextSubgraph, CausalSubgraph, SnapshotSpace MVCC & RoaringBitmap..."
    );
    let context_subgraph_eval = eval_context_subgraph_blackhole()?;
    println!(
        "  - ContextSubgraph: naive_2hop={} nodes ({:.1}% noise) vs penalized={} nodes (recall={:.1}%, noise={:.1}%, {:.2} ms)",
        context_subgraph_eval.naive_2hop_bfs_nodes,
        context_subgraph_eval.naive_2hop_hub_contamination_pct,
        context_subgraph_eval.penalized_ctx_nodes,
        context_subgraph_eval.penalized_ctx_bridge_recall_pct,
        context_subgraph_eval.penalized_ctx_hub_contamination_pct,
        context_subgraph_eval.penalized_ctx_ms
    );
    let causal_subgraph_eval = eval_causal_subgraph_adversarial()?;
    println!(
        "  - CausalSubgraph: NonDecreasing={} nodes (back_leaks={}, stale_leaks={}, equal_admitted={}, {:.2} ms) | Strict={} nodes (equal_leaks={}, {:.2} ms)",
        causal_subgraph_eval.non_decreasing_nodes,
        causal_subgraph_eval.non_decreasing_backward_leaks,
        causal_subgraph_eval.non_decreasing_stale_leaks,
        causal_subgraph_eval.non_decreasing_equal_ts_admitted,
        causal_subgraph_eval.non_decreasing_ms,
        causal_subgraph_eval.strictly_increasing_nodes,
        causal_subgraph_eval.strictly_increasing_equal_ts_leaks,
        causal_subgraph_eval.strictly_increasing_ms
    );
    let mvcc_stress_eval = eval_mvcc_concurrent_stress(&tmp_dir)?;
    println!(
        "  - SnapshotSpace MVCC: {} concurrent reads (p50={:.1}us, p99={:.1}us, violations={}), compact={:.2}ms (holes_reclaimed={}, {} -> {} nodes)",
        mvcc_stress_eval.total_concurrent_reads,
        mvcc_stress_eval.read_p50_us,
        mvcc_stress_eval.read_p99_us,
        mvcc_stress_eval.stale_watermark_violations,
        mvcc_stress_eval.compaction_ms,
        mvcc_stress_eval.reindexed_holes,
        mvcc_stress_eval.nodes_before_compact,
        mvcc_stress_eval.nodes_after_compact
    );
    let roaring_selectivity_curve = eval_roaring_selectivity_curve()?;
    cluster.shutdown();
    let _ = fs::remove_dir_all(&tmp_dir);

    let dirty_passed = dirty_data_matrix.iter().filter(|d| d.passed).count();
    let boundary_ops_tested: usize = boundary_degeneracies
        .iter()
        .map(|b| b.operators_tested)
        .sum();
    let boundary_ops_passed: usize = boundary_degeneracies
        .iter()
        .map(|b| b.operators_passed)
        .sum();
    let topo_passed = pathological_topologies
        .iter()
        .filter(|t| t.invariant_verified)
        .count();
    let v050_checks_total = 4_usize;
    let v050_checks_passed =
        usize::from(context_subgraph_eval.penalized_ctx_bridge_recall_pct >= 85.0)
            + usize::from(
                causal_subgraph_eval.non_decreasing_backward_leaks == 0
                    && causal_subgraph_eval.non_decreasing_stale_leaks == 0
                    && causal_subgraph_eval.strictly_increasing_equal_ts_leaks == 0,
            )
            + usize::from(
                mvcc_stress_eval.stale_watermark_violations == 0
                    && mvcc_stress_eval.reindexed_holes,
            )
            + usize::from(
                roaring_selectivity_curve
                    .iter()
                    .all(|r| r.linf_vs_induced_exact < 1e-4),
            );

    let total_cases_executed = dirty_data_matrix.len()
        + boundary_ops_tested
        + pathological_topologies.len()
        + v050_checks_total;
    let total_cases_passed = dirty_passed + boundary_ops_passed + topo_passed + v050_checks_passed;
    let total_panics = dirty_data_matrix.iter().filter(|d| d.panicked).count()
        + boundary_degeneracies
            .iter()
            .map(|b| b.panics)
            .sum::<usize>();
    let total_nan_leaks = dirty_data_matrix
        .iter()
        .filter(|d| d.nan_or_inf_leaked)
        .count()
        + boundary_degeneracies
            .iter()
            .map(|b| b.nan_leaks)
            .sum::<usize>();

    let report = RobustnessReport {
        version: tg::VERSION.into(),
        has_gpu: tg::has_gpu_backend(),
        has_flight: tg::has_flight_transport(),
        has_redb: tg::has_redb_backend(),
        has_object_store: tg::has_object_store_backend(),
        total_cases_executed,
        total_cases_passed,
        total_panics,
        total_nan_leaks,
        dirty_data_matrix,
        boundary_degeneracies,
        pathological_topologies,
        astar_grid_speedup,
        context_subgraph_eval,
        causal_subgraph_eval,
        mvcc_stress_eval,
        roaring_selectivity_curve,
    };

    let out_path = Path::new("benchmarks/results/latest_robustness_results.json");
    write_json_pretty(out_path, &report)?;
    println!(
        "\n=== Summary: {}/{} passed | panics={} | nan_leaks={} -> {} ===",
        total_cases_passed,
        total_cases_executed,
        total_panics,
        total_nan_leaks,
        out_path.display()
    );
    Ok(())
}
