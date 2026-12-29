//! Run the low-budget test in its own process. Its limits must not affect
//! any simultaneous tests or rely on previously populated high water marks.
use super::{EDGES, Engine, Mesh, MountRoot, Result, WorkerServer, fs, tg};
use tg_core::{Resource, process_budget};

fn check(scores: &[f32], steps: u32, seeds: &[u32]) {
    // Independent f64 edge-list implementation. All other vertices dangle.
    let mut initial = vec![0.; scores.len()];
    for &seed in seeds {
        initial[seed as usize] += 1. / seeds.len() as f64;
    }
    let mut current = initial.clone();
    let mut next = vec![0.; scores.len()];
    for _ in 0..steps {
        let dangling: f64 = current
            .iter()
            .enumerate()
            .filter(|(u, _)| !matches!(u, 0 | 1 | 3 | 4))
            .map(|(_, x)| *x)
            .sum();
        for (v, x) in next.iter_mut().zip(&initial) {
            *v = x * (0.15 + 0.85 * dangling);
        }
        for (u, v, _) in EDGES {
            next[v as usize] += 0.85 * current[u as usize] / if u == 0 { 2. } else { 1. };
        }
        std::mem::swap(&mut next, &mut current);
    }
    for (&actual, expected) in scores.iter().zip(current) {
        assert!((f64::from(actual) - expected).abs() < 1e-6);
    }
}

#[test]
fn multi_owner_restart_pages_keep_seed_weights_and_generation() -> Result<()> {
    let mesh = Mesh::new("paged-ppr-owners", true)?;
    let cluster = &mesh.cluster;
    let rows = 3 * 65_537;
    let seeds = [65_536, 0, 0, 65_537, 131_073, 196_610, 1];
    let graph = tg::import_edges(Some(rows), &EDGES, true)?;
    let first = graph.ppr_on(&seeds, 0.85, 2, 0., cluster.engine())?;
    check(&first.scores, 2, &seeds);
    let stats = cluster.pull_stats();
    assert_eq!(
        (
            stats.teleport_pages,
            stats.checkpoint_pages,
            stats.result_bytes
        ),
        (6, 6, 0)
    );
    let mut reordered = seeds;
    reordered.reverse();
    let resumed = graph.ppr_on(&reordered, 0.85, 5, 0., cluster.engine())?;
    check(&resumed.scores, 5, &seeds);
    let stats = cluster.pull_stats();
    assert_eq!(
        (
            stats.teleport_pages,
            stats.checkpoint_pages,
            stats.restored_pages
        ),
        (12, 12, 6)
    );
    assert_eq!((stats.rounds, stats.restored_bytes), (5, 4 * rows as u64));
    mesh.verify_traffic();
    let local = tg::register_inproc_cluster(3, Some("inproc-ppr-owners"))?;
    let full = graph.ppr_on(&seeds, 0.85, 5, 0., local.engine())?;
    check(&full.scores, 5, &seeds);
    assert_eq!(resumed.scores, full.scores);
    assert!(local.unregister());
    Ok(())
}

#[test]
fn checkpoint_fits_below_a_single_column_and_recovers_after_disk_rejection() -> Result<()> {
    const ISOLATED: &str = "TG_TEST_PAGED_PULL_BUDGET";
    if std::env::var_os(ISOLATED).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "remote_pull::checkpoint::checkpoint_fits_below_a_single_column_and_recovers_after_disk_rejection", "--nocapture"])
            .env(ISOLATED, "1")
            .env("RAYON_NUM_THREADS", "1")
            .env("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let tmp = MountRoot::new()?;
    let name = "isolated-ppr-budget";
    let rows = 3 * 65_536 + 1;
    let seeds = [0, 65_536, 65_536, 196_608, 1];
    let dir = tmp.0.join("graph");
    let root = tmp.0.join("checkpoints");
    tg::import_edges(Some(rows), &EDGES, true)?.export_graphar(&dir, 65_536)?;
    let graph = tg::import_graphar(&dir, tg::LoadMode::Lazy)?;
    let worker = WorkerServer::spawn_with_storage(
        "127.0.0.1:0",
        Engine::Cpu,
        Some(name.into()),
        tg::WorkerStorage::new(Some(&tmp.0), vec![])?,
    )?;
    let cluster = tg::connect_cluster_with_options(tg::ClusterOptions {
        name: Some(name.into()),
        peers: vec![worker.local_addr().to_string()],
        auth_token: Some(name.into()),
        shared_root: Some(tmp.0.clone()),
        checkpoint_dir: Some(root.clone()),
        checkpoint_interval: 2,
    })?;
    let budget = process_budget();
    let limit = 700 * 1024;
    assert!(limit < rows * 4);
    budget.set_limit(Resource::Flight, Some(limit))?;
    let run = |steps| graph.ppr_on(&seeds, 0.85, steps, 0., cluster.engine());
    let initial = run(2)?;
    check(&initial.scores, 2, &seeds);
    let file = fs::read_dir(&root)?
        .next()
        .ok_or_else(|| tg::Error::Internal("missing checkpoint".into()))??
        .path()
        .join("scores.arrow");
    let original = fs::read(&file)?;
    assert!(original.len() > limit);
    assert_eq!(cluster.pull_stats().checkpoint_pages, 4);
    // Change the only score in the final page without damaging the Arrow
    // framing. Every page can be staged, but no restore may be committed.
    let last = initial.scores[rows - 1].to_le_bytes();
    let position = original
        .windows(last.len())
        .rposition(|w| w == last)
        .ok_or_else(|| tg::Error::Internal("last score missing from checkpoint".into()))?;
    let mut damaged = original.clone();
    damaged[position] ^= 1;
    fs::write(&file, &damaged)?;
    let error = run(4)
        .err()
        .ok_or_else(|| tg::Error::Internal("corrupt checkpoint accepted".into()))?;
    assert!(error.to_string().contains("checksum mismatch"), "{error}");
    assert_eq!(cluster.pull_stats().restored_pages, 0);
    assert_eq!(cluster.pull_stats().rounds, 2);
    assert_eq!(worker.installed_partitions()?, 0);
    assert_eq!(budget.usage(Resource::Flight)?.reserved_bytes, 0);
    assert_eq!(fs::read(&file)?, damaged);
    fs::write(&file, &original)?;
    let before = budget.usage(Resource::Scratch(0))?;
    assert_eq!(before.reserved_bytes, 0);
    budget.set_limit(Resource::Scratch(0), Some(1))?;
    let error = run(4)
        .err()
        .ok_or_else(|| tg::Error::Internal("1-byte scratch accepted replacement".into()))?;
    assert!(
        matches!(
            error,
            tg::Error::BudgetExceeded {
                resource: Resource::Scratch(0),
                ..
            }
        ),
        "{error}"
    );
    assert_eq!(worker.installed_partitions()?, 0);
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    assert_eq!(fs::read(&file)?, original);
    budget.set_limit(Resource::Scratch(0), before.limit_bytes)?;
    let prior = cluster.pull_stats();
    let resumed = run(5)?;
    check(&resumed.scores, 5, &seeds);
    let stats = cluster.pull_stats();
    assert_eq!(
        (
            stats.rounds - prior.rounds,
            stats.restored_pages - prior.restored_pages
        ),
        (3, 4)
    );
    assert_eq!(worker.installed_partitions()?, 0);
    let usage = budget.usage(Resource::Flight)?;
    assert!(usage.peak_bytes <= limit && usage.peak_bytes > 256 * 1024);
    assert_eq!(usage.reserved_bytes, 0);
    eprintln!(
        "paged PPR: raw {} bytes, file {} bytes, limit {limit}, peak {}, scratch peak {}",
        rows * 4,
        original.len(),
        usage.peak_bytes,
        budget.usage(Resource::Scratch(0))?.peak_bytes
    );
    assert!(cluster.unregister());
    Ok(())
}
