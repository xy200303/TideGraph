//! Timing includes binding the supplied membership and solving. Generate the
//! graph, build the independent edge-list reference and verify outside timing.
use crate::report::{Report, fingerprint};
use std::{fs, path::PathBuf, time::Instant};
use tidegraph::{self as tg, Engine, Error, LoadMode, Result, SbmFitOptions, SbmMethod};

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_case(
    report: &mut Report,
    case: &str,
    edges: &[(u32, u32, f32)],
    labels: &[u32],
    groups: usize,
    chunk_nodes: usize,
) -> Result<()> {
    let root = std::env::temp_dir().join(format!("tg-bench-sbm-{}-{case}", std::process::id()));
    fs::create_dir(&root)?;
    let fixture = Fixture(root);
    let ipc = fixture.0.join("ipc");
    let archive = fixture.0.join("graphar");
    let digest = fingerprint(
        edges
            .iter()
            .flat_map(|(u, v, w)| [u.to_le_bytes(), v.to_le_bytes(), w.to_le_bytes()])
            .chain(labels.iter().map(|g| g.to_le_bytes()))
            .chain([(groups as u32).to_le_bytes()]),
    );
    let mut sizes = vec![0u64; groups];
    let mut counts = vec![vec![0u64; groups]; groups];
    for &group in labels {
        sizes[group as usize] += 1;
    }
    for &(src, dst, _) in edges {
        let a = labels[src as usize] as usize;
        let b = labels[dst as usize] as usize;
        counts[a][b] += 1;
        if a != b {
            counts[b][a] += 1;
        }
    }
    let resident = tg::import_edges(Some(labels.len()), edges, false)?;
    resident.export_ipc(&ipc)?;
    resident.export_graphar(&archive, chunk_nodes)?;
    for (name, graph) in [
        ("resident", resident),
        ("ipc", tg::import_ipc(&ipc, chunk_nodes, LoadMode::Lazy)?),
        ("graphar", tg::import_graphar(&archive, LoadMode::Lazy)?),
    ] {
        let mut times = Vec::with_capacity(report.samples);
        let mut execution = None;
        let chunks = if name == "resident" {
            0
        } else {
            labels.len().div_ceil(chunk_nodes)
        };
        let kernel = if chunks == 0 {
            "sbm_analytic_cpu"
        } else {
            "sbm_analytic_ooc_stream"
        };
        for i in 0..report.warmups + report.samples {
            let mut opts = SbmFitOptions::new(SbmMethod::AnalyticMle);
            opts.engine = Some(Engine::Cpu);
            let start = Instant::now();
            let bound = graph.sbm_groups(labels, groups)?;
            let fit = graph.sbm_fit(&bound, opts)?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
            if fit.execution.chunks_read != chunks
                || fit.execution.plan.binding.kernel != kernel
                || fit.group_sizes != sizes
                || fit.observed_edges != edges.len() as u64
                || fit.pairs.len() != groups * (groups + 1) / 2
            {
                return Err(Error::Runtime(format!(
                    "SBM route or totals mismatch {case}/{name}"
                )));
            }
            for a in 0..groups {
                for b in 0..=a {
                    let denom = if a == b {
                        sizes[a] * (sizes[a] - 1) / 2
                    } else {
                        sizes[a] * sizes[b]
                    };
                    let expected = counts[a][b];
                    if !fit.pair(a, b).is_some_and(|pair| {
                        pair.observed_edges == expected
                            && pair.possible_dyads == denom
                            && pair.reason.is_none()
                            && pair.probability == Some(expected as f64 / denom as f64)
                    }) {
                        return Err(Error::Runtime(format!(
                            "SBM mismatch {case}/{name} at {a},{b}"
                        )));
                    }
                }
            }
            if i >= report.warmups {
                times.push(elapsed_ms);
                if times.len() == report.samples {
                    execution = Some(serde_json::to_value(&fit)?);
                }
            }
        }
        report.record_execution(
            case,
            name,
            edges.len(),
            &digest,
            times,
            execution.ok_or_else(|| Error::Runtime("missing SBM measurement".into()))?,
        );
    }
    Ok(())
}

pub fn run(report: &mut Report) -> Result<()> {
    run_case(
        report,
        "six",
        &[
            (0, 1, 1.),
            (1, 2, 1.),
            (0, 3, 1.),
            (1, 4, 1.),
            (2, 5, 1.),
            (3, 4, 1.),
        ],
        &[0, 0, 0, 1, 1, 1],
        2,
        2,
    )?;
    let nodes = 16_384u32;
    let mut edges = Vec::with_capacity(2 * nodes as usize);
    for v in 1..nodes {
        let parent = (v & (v - 1)) / 2;
        edges.push((parent, v, 1.));
        if parent != 0 {
            edges.push((0, v, 1.));
        }
    }
    let labels: Vec<_> = (0..nodes).map(|v| v % 8).collect();
    run_case(report, "hub", &edges, &labels, 8, 1024)
}
