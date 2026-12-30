//! End the test process with live locks and no destructors at both publication
//! boundaries. Use fresh job numbers, output leases and workers after restart.
use super::*;
use crate::protocol::OP_TOP_K_WRITE;
use std::{fs, path::Path, process::Command};
use tg_core::{CancellationToken, StreamingGraphArWriter};

const PHASE: &str = "TG_TEST_PARTITION_COMMIT_EXIT";
const ROOT: &str = "TG_TEST_PARTITION_COMMIT_ROOT";

pub(crate) fn interrupt_last_commit(plan: Plan, root: &Path) -> Result<()> {
    if std::env::var(PHASE).as_deref() == Ok("tile") {
        // The other Flight worker must have committed its last assigned
        // tile. The original in-process fixture submits owners serially.
        if std::env::var_os("TG_TEST_RECOVERY_CHILD").is_some() {
            let last = tg_backend::top_k_range(plan.tiles(), plan.workers, 0)?.end - 1;
            let marker = format!("tile-{last}.json");
            let start = std::time::Instant::now();
            while !fs::read_dir(root)?
                .flatten()
                .any(|d| d.path().join(&marker).is_file())
            {
                assert!(
                    start.elapsed().as_secs() < 60,
                    "other worker never committed its last tile"
                );
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }
        std::process::exit(41);
    }
    Ok(())
}

fn build(root: &Path, destination: &str, job: u64, rename_node: bool) -> Result<usize> {
    tg_runtime::ensure_builtin_backends()?;
    let plan = Plan { job, ..plan() };
    let mut writer =
        StreamingGraphArWriter::new(&root.join(destination), plan.nodes, plan.tile_nodes)?;
    let mut names = ["a", "b", "c", "d"].map(String::from);
    if rename_node {
        names.swap(0, 1);
    }
    writer.write_node_names(&names)?;
    let output = writer.share(root, plan.identity()?, true, &CancellationToken::default())?;
    let storage = WorkerStorage::default().with_output_root(root)?;
    let mut hits = 0;
    for rank in 0..plan.workers {
        let workers = Workers::default();
        let submit = |op, body| workers.handle(&Engine::Cpu, op, job, body, &storage);
        submit(
            OP_TOP_K_START,
            serde_json::to_vec(&Start {
                plan,
                rank,
                output: Some(output.clone()),
            })?
            .into(),
        )?;
        let mut snapshot = plan.identity()?;
        for index in 0..plan.pages() {
            let bytes = ipc::encode(job, index, Data::Vectors(vector()))?.into_bytes();
            snapshot = advance(&snapshot, &page_id(&bytes));
            submit(OP_TOP_K_INSTALL, bytes.clone())?;
            // The transport can repeat the last page without changing the key.
            if job.is_multiple_of(2) {
                submit(OP_TOP_K_INSTALL, bytes)?;
            }
        }
        let reply = submit(
            OP_TOP_K_WRITE,
            serde_json::to_vec(&Task {
                version: VERSION,
                job,
                index: rank,
                snapshot: &snapshot,
            })?
            .into(),
        )?;
        let receipt: Completion = serde_json::from_slice(&reply)?;
        assert_eq!(receipt.snapshot, snapshot);
        let range = tg_backend::top_k_range(plan.tiles(), plan.workers, rank)?;
        let part = writer.bind_shared(receipt.partition, range, plan.top_k)?;
        writer.accept_partition(part)?;
        hits += receipt.checkpoint_hits;
        workers.release(job)?;
    }
    if std::env::var(PHASE).as_deref() == Ok("manifest") {
        assert_eq!(hits, 3);
        std::process::exit(42);
    }
    let graph = writer.finish_and_scan(true)?;
    assert_eq!((graph.num_chunks, graph.num_edges), (4, 8));
    for u in 0..4 {
        let block = graph.read_chunk(u)?;
        let (actual, weights) = block.neighbors_of_global(u);
        assert!(
            actual
                .iter()
                .copied()
                .eq((0..4).filter(|&v| v != u as u32).take(2))
        );
        assert_eq!(weights, [1., 1.]);
    }
    Ok(hits)
}

fn commits(root: &Path) -> Result<Vec<(usize, Vec<u8>)>> {
    let mut found = Vec::new();
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if !path.join("writer.lock").is_file() {
            continue;
        }
        for index in 0..4 {
            let marker = path.join(format!("tile-{index}.json"));
            if marker.is_file() {
                let bytes = fs::read(marker)?;
                let commit: serde_json::Value = serde_json::from_slice(&bytes)?;
                assert_eq!(commit["generation"], 0);
                assert_eq!(commit["start_node"], index);
                assert_eq!(commit["rows"], 1);
                found.push((index, bytes));
            }
        }
    }
    found.sort();
    Ok(found)
}

#[test]
fn partition_restart() -> Result<()> {
    if let Some(path) = std::env::var_os(ROOT) {
        let job = if std::env::var(PHASE).as_deref() == Ok("tile") {
            100
        } else {
            101
        };
        build(Path::new(&path), "result", job, false)?;
        panic!("failed to reach interruption");
    }
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let mut previous = Vec::new();
    let exact = exact_test_path!(partition_restart);
    for (phase, code, expected) in [("tile", 41, 3), ("manifest", 42, 4)] {
        let child = Command::new(std::env::current_exe()?)
            .args(["--exact", &exact, "--nocapture"])
            .env(PHASE, phase)
            .env(ROOT, &root)
            .output()?;
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert!(
            stdout.contains("running 1 test"),
            "restart child ({exact}, phase={phase}) matched 0 tests: {stdout} {}",
            String::from_utf8_lossy(&child.stderr)
        );
        assert_eq!(
            child.status.code(),
            Some(code),
            "{}",
            String::from_utf8_lossy(&child.stderr)
        );
        assert!(!root.join("result").exists());
        let saved = commits(&root)?;
        assert_eq!(saved.len(), expected);
        assert_eq!(&saved[..previous.len()], previous.as_slice());
        previous = saved;
    }
    assert_eq!(build(&root, "result", 102, false)?, 4);
    assert_eq!(commits(&root)?, previous);
    assert_eq!(build(&root, "different-labels", 103, true)?, 0);
    fs::remove_dir_all(root)?;
    Ok(())
}
