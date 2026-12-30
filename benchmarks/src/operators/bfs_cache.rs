//! The same path runs in row order or revisits all blocks eight times.
//! Every invocation starts with an empty decoded cache. OS pages remain warm.
use crate::report::{Report, fingerprint};
use std::{fs, path::PathBuf, time::Instant};
use tidegraph::{self as tg, BatchOptions, Engine, Error, LoadMode, Result};

const BLOCKS: usize = 16;
const ROWS: usize = 512;
const HOPS: usize = 128;
const NODES: usize = BLOCKS * ROWS;

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_case(report: &mut Report, revisit: bool) -> Result<()> {
    let case = if revisit { "revisit" } else { "ordered" };
    let path = std::env::temp_dir().join(format!("tg-bench-bfs-{}-{case}", std::process::id()));
    fs::create_dir(&path)?;
    let root = Fixture(path);
    let node = |i: usize| {
        if revisit {
            (i % BLOCKS) * ROWS + i / BLOCKS
        } else {
            (i / 8) * ROWS + i % 8
        }
    };
    let mut expected = vec![u32::MAX; NODES];
    let mut edges = Vec::with_capacity(HOPS - 1);
    for i in 0..HOPS {
        expected[node(i)] = i as u32;
        if i > 0 {
            edges.push((node(i - 1) as u32, node(i) as u32, 1f32));
        }
    }
    let digest = fingerprint(
        edges
            .iter()
            .flat_map(|(u, v, w)| [u.to_le_bytes(), v.to_le_bytes(), w.to_le_bytes()]),
    );
    let mem = tg::import_edges(Some(NODES), &edges, true)?;
    let prefix = root.0.join("ipc");
    let parquet = root.0.join("graphar");
    mem.export_ipc(&prefix)?;
    mem.export_graphar(&parquet, ROWS)?;
    for (format, graph) in [
        ("ipc", tg::import_ipc(&prefix, ROWS, LoadMode::Lazy)?),
        ("graphar", tg::import_graphar(&parquet, LoadMode::Lazy)?),
    ] {
        for (strategy, cap) in [("window", Some(0)), ("lru", Some(1 << 20)), ("auto", None)] {
            let mut output = vec![0; NODES];
            let mut samples = Vec::with_capacity(report.samples);
            let mut observation = None;
            for i in 0..report.warmups + report.samples {
                let options = BatchOptions {
                    engine: Some(Engine::Cpu),
                    chunk_cache_limit_bytes: cap,
                    ..Default::default()
                };
                let mut cursor = 0;
                let start = Instant::now();
                let stats = graph.bfs_batches(0, options, |first, batch| {
                    if first != cursor {
                        return Err(Error::Runtime("out of order BFS output".into()));
                    }
                    cursor += batch.len();
                    output[first..cursor].copy_from_slice(batch);
                    Ok(())
                })?;
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
                let hits = match (revisit, strategy) {
                    (true, "lru") => HOPS - BLOCKS,
                    (true, "auto") => HOPS - 2 * BLOCKS,
                    _ => 0,
                };
                if cursor != NODES
                    || output != expected
                    || stats.plan.binding.contract_version != tg::BFS_CONTRACT_VERSION
                    || stats.plan.edge_page_entries.is_some()
                    || stats.work.pages_read != stats.work.chunks_read
                    || stats.work.edges_scanned != edges.len() as u64
                    || stats.work.chunk_cache_hits != hits
                    || stats.plan.chunk_cache_on_backtrack != cap.is_none()
                    || (strategy == "auto" && !revisit && stats.work.chunk_cache_peak_bytes != 0)
                    || stats.work.chunks_read + hits != if revisit { HOPS } else { BLOCKS }
                    || stats.work.chunk_cache_peak_bytes > stats.plan.chunk_cache_limit_bytes
                    || stats.plan.binding.backend != "cpu"
                    || stats.plan.binding.kernel != "bfs_ordered_ooc_on_demand"
                {
                    return Err(Error::Runtime(format!(
                        "BFS mismatch: {case}/{format}/{strategy} {stats:?}"
                    )));
                }
                if i >= report.warmups {
                    samples.push(elapsed_ms);
                    observation = Some(stats);
                }
            }
            report.record_execution(
                case,
                &format!("{format}_{strategy}"),
                edges.len(),
                &digest,
                samples,
                serde_json::to_value(observation)?,
            );
        }
    }
    Ok(())
}

pub fn run(report: &mut Report) -> Result<()> {
    run_case(report, false)?;
    run_case(report, true)
}
