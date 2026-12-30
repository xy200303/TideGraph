//! The attachment tree is the unique MST. Every extra edge is heavier
//! than every tree edge, including repeated endpoints and self-loops.
use crate::report::{Report, fingerprint};
use std::time::Instant;
use tidegraph::{self as tg, Engine, Error, Result};

type Edge = (u32, u32, f32);
const NODES: u32 = 16_384;
const SEED: u64 = 0x5eed_0042;

fn attachment_tree(nodes: u32) -> (Vec<Edge>, Vec<Edge>) {
    let mut state = SEED;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 32) as u32
    };
    // Pick an endpoint uniformly from earlier edges, weighting by degree.
    let mut edges: Vec<Edge> = Vec::with_capacity(5 * nodes as usize);
    edges.push((0, 1, 1.));
    for v in 2..nodes {
        let (a, b, _) = edges[next() as usize % edges.len()];
        let u = if next() & 1 == 0 { a } else { b };
        edges.push((u, v, (next() % 64) as f32));
    }
    let mut expected = edges.clone();
    expected.sort_unstable_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    for _ in 0..4 * nodes {
        edges.push((next() % nodes, next() % nodes, (100 + next() % 64) as f32));
    }
    (edges, expected)
}

fn verify_ties() -> Result<()> {
    let edges = [(0, 1, 1.), (1, 2, 1.), (0, 2, 1.), (3, 4, 2.)];
    let graph = tg::import_edges(Some(6), &edges, false)?;
    let forest = graph.mst_on(Engine::Cpu)?;
    if graph.logical_num_edges() != 4
        || graph.num_edges() != 8
        || *forest != [(0, 1, 1.), (0, 2, 1.), (3, 4, 2.)]
    {
        return Err(Error::InvalidArgument(
            "tied disconnected forest mismatch".into(),
        ));
    }
    Ok(())
}

// Keep the topology fixed when switching between random and light chain weights.
fn weighted_rows(light_chain: bool) -> Vec<Edge> {
    const N: u32 = 65_536;
    let mut state = SEED;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 32) as u32
    };
    let mut edges = Vec::with_capacity(N as usize * 32);
    for u in 0..N {
        let weight = (next() % 65536 + 1) as f32;
        edges.push((
            u,
            (u + 1) % N,
            if light_chain && u + 1 < N { 0. } else { weight },
        ));
        for _ in 1..32 {
            edges.push((u, next() % N, (next() % 65536 + 1) as f32));
        }
    }
    edges
}

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        for suffix in ["indptr.arrow", "edges.arrow"] {
            let _ = std::fs::remove_file(self.0.join("data").with_extension(suffix));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn compare(
    report: &mut Report,
    case: &str,
    nodes: usize,
    input: Vec<Edge>,
    planted: Option<Vec<Edge>>,
) -> Result<()> {
    use tg::{
        MstAlgorithm::{Boruvka, Kruskal},
        MstOptions,
    };
    let hash = fingerprint(
        input
            .iter()
            .flat_map(|(u, v, w)| [u.to_le_bytes(), v.to_le_bytes(), w.to_le_bytes()]),
    );
    let count = input.len();
    let graph = tg::import_edges(Some(nodes), &input, planted.is_none())?;
    drop(input);
    if graph.is_disk_scanned() || graph.logical_num_edges() != count {
        return Err(Error::InvalidArgument("resident graph lost edges".into()));
    }
    let dir = std::env::temp_dir().join(format!("tg-bench-mst-{}-{case}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let scratch = Scratch(dir);
    let prefix = scratch.0.join("data");
    graph.export_ipc(&prefix)?;
    let disk = tg::import_ipc(&prefix, 4096, tg::LoadMode::Lazy)?;
    let opts = |algorithm| MstOptions {
        algorithm: Some(algorithm),
        engine: Some(Engine::Cpu),
    };
    let expected = match planted {
        Some(tree) => tree,
        None => graph.mst_with(opts(Kruskal))?.into_edges(),
    };
    if expected.len() != nodes - 1
        || (case == "light_chain_65536"
            && expected
                .iter()
                .enumerate()
                .any(|(u, &edge)| edge != (u as u32, u as u32 + 1, 0.)))
    {
        return Err(Error::InvalidArgument("invalid spanning tree".into()));
    }
    let variants = [
        ("resident_kruskal", &graph, Kruskal),
        ("resident_boruvka", &graph, Boruvka),
        ("ipc_kruskal", &disk, Kruskal),
        ("ipc_boruvka", &disk, Boruvka),
    ];
    let mut samples = variants.map(|_| Vec::with_capacity(report.samples));
    let mut observations = variants.map(|_| serde_json::Value::Null);
    for round in 0..report.warmups + report.samples {
        for step in 0..variants.len() {
            let i = (round + step) % variants.len();
            let (_, graph, algorithm) = variants[i];
            let start = Instant::now();
            let forest = graph.mst_with(opts(algorithm))?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let trace = &forest.execution;
            let plan = &trace.plan;
            if *forest != expected
                || plan.binding.contract_version != tg::MST_CONTRACT_VERSION
                || plan.requested_algorithm != Some(algorithm)
                || plan.algorithm != algorithm
                || plan.binding.backend != "cpu"
                || trace.actual_algorithm != algorithm
                || trace.actual_kernel != plan.binding.kernel
                || trace.work
                    != (tg::ExecutionWork {
                        kernel_calls: 1,
                        cpu_kernel_calls: 1,
                        full_materializations: u64::from(
                            graph.is_disk_scanned() && algorithm == Kruskal,
                        ),
                        ..Default::default()
                    })
            {
                return Err(Error::InvalidArgument(
                    "MST result or route mismatch".into(),
                ));
            }
            let observed = serde_json::json!({
                "algorithm":trace.actual_algorithm, "backend":plan.binding.backend, "kernel":trace.actual_kernel,
                "contract_version":plan.binding.contract_version, "work":trace.work,
                "access":plan.access, "passes":trace.passes, "chunks_read":trace.chunks_read,
                "entries":plan.entries, "peak_bytes":plan.peak_bytes, "conversion_bytes":plan.conversion.map_or(0, |c| c.required_bytes),
                "workspace_bytes":plan.workspace_bytes, "output_bytes":plan.output_bytes, "window_bytes":plan.window_bytes,
                "conversion_workspace_bytes":plan.conversion_workspace_bytes, "memory_watermark_pct":plan.memory_watermark_pct
            });
            if round > 0 && observations[i] != observed {
                return Err(Error::Runtime("MST route changed between samples".into()));
            }
            observations[i] = observed;
            if round >= report.warmups {
                samples[i].push(ms);
            }
        }
    }
    for ((variant, times), execution) in variants.into_iter().zip(samples).zip(observations) {
        report.record_execution(case, variant.0, count, &hash, times, execution);
    }
    Ok(())
}

pub fn run(report: &mut Report) -> Result<()> {
    verify_ties()?;
    let (input, expected) = attachment_tree(NODES);
    compare(
        report,
        "attachment_16384",
        NODES as usize,
        input,
        Some(expected),
    )?;
    compare(report, "random_65536", 65536, weighted_rows(false), None)?;
    compare(
        report,
        "light_chain_65536",
        65536,
        weighted_rows(true),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tied_and_disconnected() -> Result<()> {
        verify_ties()
    }

    #[test]
    fn planted_tree_is_reproducible() -> Result<()> {
        let (input, expected) = attachment_tree(256);
        assert_eq!(expected.len(), 255);
        assert_eq!(input.len(), 1279);
        assert_eq!(attachment_tree(256).0, input);
        let graph = tg::import_edges(Some(256), &input, false)?;
        assert_eq!(&*graph.mst_on(Engine::Cpu)?, expected.as_slice());
        Ok(())
    }
}
