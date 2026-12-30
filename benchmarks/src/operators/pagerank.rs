//! Equal edge counts with adjacent versus striped destination pages.
//! Each destination has two predecessors and vertex zero is dangling.
use crate::report::{Report, fingerprint};
use std::{fs, path::PathBuf, time::Instant};
use tidegraph::{
    self as tg, BatchOptions, Engine, Error, LoadMode, PageRankParams, PageRankStorage, Result,
};

const NODES: usize = 8193;
const ROUNDS: u32 = 4;
const ALPHA: f32 = 0.875;
struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Invert the independent assignment of destination pages. Pull from a pair
// of consecutive sources without calling any engine graph operations.
fn reference(striped: bool) -> Vec<f32> {
    let mut score = vec![1.0 / NODES as f32; NODES];
    let alpha = f64::from(ALPHA);
    for _ in 0..ROUNDS {
        let base = (1.0 - alpha + alpha * f64::from(score[0])) / NODES as f64;
        let mut next = vec![base as f32; NODES];
        for (v, value) in next.iter_mut().take(NODES / 2).enumerate() {
            let pair = if striped {
                (v % 1024 / 32) * 128 + (v / 1024) * 32 + v % 32
            } else {
                v
            };
            *value = (base
                + alpha * (f64::from(score[pair * 2 + 1]) + f64::from(score[pair * 2 + 2])))
                as f32;
        }
        score = next;
    }
    score
}

fn run_case(report: &mut Report, striped: bool) -> Result<()> {
    let case = if striped { "striped" } else { "ordered" };
    let root = std::env::temp_dir().join(format!("tg-bench-rank-{}-{case}", std::process::id()));
    fs::create_dir(&root)?;
    let fixture = Fixture(root);
    let prefix = fixture.0.join("graph");
    let scratch = fixture.0.join("pages");
    fs::create_dir(&scratch)?;
    let edges: Vec<_> = (1..NODES as u32)
        .map(|u| {
            let pair = (u - 1) / 2;
            let v = if striped {
                (pair / 32 % 4) * 1024 + (pair / 128) * 32 + pair % 32
            } else {
                pair
            };
            (u, v, 1.0_f32)
        })
        .collect();
    let digest = fingerprint(
        edges
            .iter()
            .flat_map(|(u, v, w)| [u.to_le_bytes(), v.to_le_bytes(), w.to_le_bytes()]),
    );
    let expected = reference(striped);
    tg::import_edges(Some(NODES), &edges, true)?.export_ipc(&prefix)?;
    let disk = tg::import_ipc(&prefix, 512, LoadMode::Lazy)?;
    let params = PageRankParams {
        alpha: ALPHA,
        max_iters: ROUNDS,
        tol_l1: 0.,
    };
    let window = disk
        .explain_pagerank_batches(params, BatchOptions::default())?
        .window_bytes;
    for (name, storage, state_bytes) in [
        ("resident", PageRankStorage::Resident, NODES * 12),
        (
            "paged_scores",
            PageRankStorage::PagedScores,
            NODES * 8 + 13000,
        ),
        ("paged", PageRankStorage::Paged, 38000),
    ] {
        let mut output = vec![0.0; NODES];
        let mut samples = Vec::with_capacity(report.samples);
        let mut execution = None;
        let limit = state_bytes + window;
        for i in 0..report.samples + report.warmups {
            let opts = BatchOptions {
                engine: Some(Engine::Cpu),
                host_limit_bytes: Some((limit * 5).div_ceil(4)),
                chunk_cache_limit_bytes: Some(0),
                scratch_dir: Some(scratch.clone()),
                ..Default::default()
            };
            let mut count = 0;
            let start = Instant::now();
            let stats = disk.pagerank_batches(params, opts, |first, batch| {
                if first != count {
                    return Err(Error::Runtime("nonconsecutive score batch".into()));
                }
                count += batch.len();
                output[first..count].copy_from_slice(batch);
                Ok(())
            })?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
            if count != NODES
                || output != expected
                || stats.work.iterations != ROUNDS
                || stats.work.converged
                || stats.plan.binding.contract_version != tg::PAGERANK_CONTRACT_VERSION
                || stats.plan.storage != storage
                || stats.plan.peak_host_bytes > limit
                || stats.work.chunks_read != 68
                || (stats.io.writes > 0) != (storage != PageRankStorage::Resident)
                || (stats.work.accumulator_io.writes > 0) != (storage == PageRankStorage::Paged)
                || fs::read_dir(&scratch)?.next().is_some()
            {
                return Err(Error::Runtime(format!(
                    "PageRank mismatch: {case}/{name} {stats:?}"
                )));
            }
            if i >= report.warmups {
                samples.push(elapsed_ms);
                execution = Some(stats);
            }
        }
        report.record_execution(
            case,
            name,
            edges.len(),
            &digest,
            samples,
            serde_json::to_value(execution)?,
        );
    }
    Ok(())
}

pub fn run(report: &mut Report) -> Result<()> {
    run_case(report, false)?;
    run_case(report, true)
}
