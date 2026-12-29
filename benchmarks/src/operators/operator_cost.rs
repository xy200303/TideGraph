//! Compare exact candidate strategies for the same rule, including setup and CSR assembly.
//! Run with `tg-bench bench operator_cost`.

use crate::report::{Report, fingerprint};
use std::time::Instant;
use tidegraph::{
    BinaryOp, CandidateBlocking, EdgeKernelSpec, Engine, Error, Graph, KernelExpr,
    NodeFeatureTable, NodeSide, Result, build_from_kernel_on,
};

const NODES: usize = 2048;
const TOP_K: usize = 4;

fn rule() -> EdgeKernelSpec {
    let group = |side| KernelExpr::node_attr(side, "group");
    let tick = |side| KernelExpr::node_attr(side, "tick");
    let same_group = KernelExpr::binary(BinaryOp::Eq, group(NodeSide::U), group(NodeSide::V));
    let later = KernelExpr::binary(BinaryOp::Gt, tick(NodeSide::V), tick(NodeSide::U));
    let dt = KernelExpr::binary(BinaryOp::Sub, tick(NodeSide::V), tick(NodeSide::U));
    let weight = KernelExpr::binary(BinaryOp::Div, KernelExpr::constant(0.5), dt);
    EdgeKernelSpec::new(weight)
        .with_where(KernelExpr::binary(BinaryOp::And, same_group, later))
        .with_top_k(TOP_K)
        .with_tile_nodes(512)
}

// Time increases with node ID. The first K later members are the exact oracle for each row.
fn check_graph(graph: &Graph, groups: &[i64]) -> Result<()> {
    if !graph.is_directed() || graph.num_nodes() != groups.len() {
        return Err(Error::InvalidArgument("unexpected graph metadata".into()));
    }
    let indptr = graph.as_indptr()?;
    let indices = graph.as_indices()?;
    let weights = graph.as_weights()?;
    let mut pos = 0;
    for (u, group) in groups.iter().enumerate() {
        for v in (u + 1..groups.len())
            .filter(|&v| groups[v] == *group)
            .take(TOP_K)
        {
            let weight = 0.5 / (v - u) as f32;
            if indices.get(pos) != Some(&(v as u32)) || weights.get(pos) != Some(&weight) {
                return Err(Error::InvalidArgument(format!(
                    "edge mismatch at ({u}, {v})"
                )));
            }
            pos += 1;
        }
        if indptr[u + 1] != pos as i64 {
            return Err(Error::InvalidArgument(format!(
                "row length mismatch at {u}"
            )));
        }
    }
    Ok(())
}

fn measure(report: &mut Report, case: &str, groups: Vec<i64>) -> Result<()> {
    let nodes = NodeFeatureTable::new(groups.len())
        .with_i64_col("group", groups.clone())?
        .with_f32_col("tick", (0..groups.len()).map(|i| i as f32).collect())?;
    let all = rule();
    let bucket = all.clone().with_blocking(CandidateBlocking::BucketBy {
        col: "group".into(),
    });
    let specs = [all, bucket];
    let hash = fingerprint(groups.iter().copied().map(i64::to_le_bytes));
    let mut samples_ms = [
        Vec::with_capacity(report.samples),
        Vec::with_capacity(report.samples),
    ];
    let mut edges = 0;
    for round in 0..report.warmups + report.samples {
        // Alternate the order to avoid consistently timing one strategy first.
        for i in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            let graph = build_from_kernel_on(&nodes, &specs[i], Engine::Cpu)?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
            check_graph(&graph, &groups)?;
            edges = graph.num_edges();
            if round >= report.warmups {
                samples_ms[i].push(elapsed_ms);
            }
        }
    }
    for (name, times) in ["all_pairs", "bucket_by"].into_iter().zip(samples_ms) {
        report.record(case, name, edges, &hash, times);
    }
    Ok(())
}

pub fn run(report: &mut Report) -> Result<()> {
    measure(
        report,
        "uniform_16",
        (0..NODES).map(|i| (i % 16) as i64).collect(),
    )?;
    measure(
        report,
        "skewed_16",
        (0..NODES)
            .map(|i| if i < 1808 { 0 } else { 1 + (i % 15) as i64 })
            .collect(),
    )?;
    measure(report, "single", vec![0; NODES])
}
