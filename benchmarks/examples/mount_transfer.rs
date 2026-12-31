//! A/B test with the same GraphAr input, worker pool and PageRank parameters.
//! Use the isolated working directory populated by the competitor_bench example.

use std::path::Path;

use serde_json::json;
use tg_bench::runner::write_json_pretty;
use tidegraph::{self as tg, ClusterOptions, Engine, Error, Result, WorkerServer};

fn main() -> Result<()> {
    let root = Path::new("fixtures").canonicalize()?;
    let input = root.join("sf_100k.graphar");
    let graph = tg::import_graphar(&input, tg::LoadMode::Lazy)?;
    let reference =
        tg::import_graphar(&input, tg::LoadMode::Full)?.pagerank_on(0.85, 50, 1e-6, Engine::Cpu)?;
    let mut samples = Vec::new();
    for count in 2..=4 {
        let token = format!("loopback-test-{}-{count}", std::process::id());
        let mut workers = (0..count)
            .map(|_| {
                WorkerServer::spawn_with_storage(
                    "127.0.0.1:0",
                    Engine::Cpu,
                    Some(token.clone()),
                    tg::WorkerStorage::new(Some(&root), vec![])?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let connect = |direct: bool| {
            tg::connect_cluster_with_options(ClusterOptions {
                name: Some(format!("graphar_{count}_{direct}")),
                peers: workers.iter().map(|w| w.local_addr().to_string()).collect(),
                auth_token: Some(token.clone()),
                shared_root: direct.then(|| root.clone()),
                ..Default::default()
            })
        };
        let shipped = connect(false)?;
        let shared = connect(true)?;
        let decoded = || {
            workers
                .iter()
                .map(|w| w.mount_stats().decoded_bytes)
                .sum::<u64>()
        };
        for run in 0..6 {
            for direct in [run % 2 == 0, run % 2 != 0] {
                let cluster = if direct { &shared } else { &shipped };
                let prior = cluster.stats();
                let before = decoded();
                let start = std::time::Instant::now();
                let result = graph.pagerank_on(0.85, 50, 1e-6, cluster.engine())?;
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                let worker_bytes = decoded() - before;
                let after = cluster.stats();
                let mut error = 0.0_f64;
                for (&a, &b) in reference.scores.iter().zip(result.scores.iter()) {
                    if !a.is_finite() || !b.is_finite() {
                        return Err(Error::Runtime("non-finite rank".into()));
                    }
                    error = error.max((f64::from(a) - f64::from(b)).abs());
                }
                if (worker_bytes > 0) != direct
                    || result.scores.len() != reference.scores.len()
                    || error > 1e-5
                {
                    return Err(Error::Runtime("unexpected mount path or rank error".into()));
                }
                if run > 0 {
                    samples.push(json!({
                        "workers": count, "direct": direct, "run": run, "time_ms": elapsed_ms,
                        "worker_decoded_bytes": worker_bytes, "tx_bytes": after.tx_bytes - prior.tx_bytes,
                        "rx_bytes": after.rx_bytes - prior.rx_bytes, "max_abs_error": error,
                    }));
                }
            }
        }
        shipped.unregister();
        shared.unregister();
        for worker in &mut workers {
            worker.shutdown();
        }
    }
    write_json_pretty(Path::new("benchmarks/results/mount.json"), &samples)
}
