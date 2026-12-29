//! End a real Flight worker before its last tile commit, then end the next
//! controller after accepting both receipts. No failure switches in the daemon.
mod processes;
use crate::{ClusterOptions, WorkerServer, WorkerStorage, connect_cluster_with_options};
use processes::{Session, mark, wait};
use std::{collections::BTreeMap, fs, path::Path};
use tg_backend::{DistributedFeatureBuilder, Engine, TopKInput, TopKRequest, VectorPrecision};
use tg_core::{CancellationToken, Result, StreamingGraphArWriter, artifact::write_new};
use tg_runtime::{BuildOpts, ExecutionPlanner, TopKSource};

const NODES: usize = 129;
const TILE: usize = 16;
const TILES: usize = NODES.div_ceil(TILE);
const K: usize = 4;
const PHASES: [&str; 3] = ["tile", "manifest", "finish"];

#[test]
fn flight_partition_restart() -> Result<()> {
    processes::run()
}

fn serve(session: &Session, phase: &str, rank: usize) -> Result<()> {
    let dir = session.root.join(phase);
    let output = session.root.join("output");
    let mut worker = WorkerServer::spawn_with_storage(
        &session.bind(rank),
        Engine::Cpu,
        Some(session.token()?),
        WorkerStorage::default().with_output_root(&output)?,
    )?;
    // Keep only the address class. A changed summary must not turn a
    // loopback run into external evidence, even if a worker exits early.
    let binding = if worker.local_addr().ip().to_canonical().is_loopback() {
        "loopback"
    } else {
        "external"
    };
    write_new(&dir.join(format!("bind-{rank}")), binding.as_bytes())?;
    write_new(
        &dir.join(format!("port-{rank}")),
        worker.local_addr().port().to_string().as_bytes(),
    )?;
    mark(&dir, &format!("ready-{rank}"))?;
    wait(&session.root, &dir.join("stop"))?;
    worker.shutdown();
    let stats = worker.stats();
    assert!(stats.messages_sent > 0);
    write_new(
        &dir.join(format!("worker-{rank}.json")),
        &serde_json::to_vec(&stats)?,
    )?;
    Ok(())
}

fn build(session: &Session, phase: &str) -> Result<()> {
    let dir = session.root.join(phase);
    let root = session.root.join("output");
    let target = root.join("graph");
    let cluster = connect_cluster_with_options(ClusterOptions {
        peers: session.endpoints(&dir)?,
        name: Some("recovery-test".into()),
        auth_token: Some(session.token()?),
        shared_root: Some(root.clone()),
        ..Default::default()
    })?;
    let cancel = CancellationToken::default();
    let mut data = [1.0; NODES];
    data[0] = 0.;
    let vectors = tg_runtime::load_vectors(&data, 1, None)?;
    let opts = BuildOpts::new(K, 0.5)
        .with_tile_nodes(TILE)
        .with_work_dir(&root)
        .with_out_dir(target.clone())
        .with_disk_scanned_output(true);
    let execute = || {
        ExecutionPlanner::default().build_top_k_stream(
            TopKSource::Normalized(&vectors),
            &opts,
            Some(cluster.engine()),
            &cancel,
        )
    };
    match phase {
        "tile" => {
            assert!(
                execute().is_err(),
                "worker disappeared without failing the build"
            );
            assert!(!target.try_exists()?);
        }
        "manifest" => {
            // Own the writer here to stop precisely between acceptance and
            // finish. Use the same registered builder as the public call.
            let mut writer = StreamingGraphArWriter::new(&target, NODES, TILE)?;
            let request = TopKRequest {
                shared_checkpoints: true,
                top_k: K,
                tile_nodes: TILE,
                threshold_tau: 0.5,
                input: TopKInput::Vectors {
                    vectors: &vectors.as_dense_arc(),
                    precision: VectorPrecision::F32,
                },
            };
            let receipts = cluster.plugin.write_top_k(request, &mut writer, &cancel)?;
            assert_eq!(receipts.len(), 2);
            for (rank, receipt) in receipts.into_iter().enumerate() {
                assert_eq!(
                    receipt.partition.chunks(),
                    tg_backend::top_k_range(TILES, 2, rank)?
                );
                writer.accept_partition(receipt.partition)?;
            }
            report(&dir, &cluster, phase)?;
            assert!(!target.try_exists()?);
            std::process::exit(42);
        }
        "finish" => {
            let run = execute()?;
            assert_eq!((run.checkpoint_hits, run.written_tiles), (TILES, TILES));
            assert_eq!(run.partitions.len(), 2);
            let mut start = 0;
            for (rank, part) in run.partitions.iter().enumerate() {
                assert_eq!(
                    (part.rank, part.start_node, part.tiles),
                    (rank, start, part.checkpoint_hits)
                );
                start += part.num_nodes;
            }
            assert_eq!(start, NODES);
            // Only the verifier opens the published GraphAr. During the
            // build the controller receives no edge columns.
            let catalog = run
                .graph
                .as_disk_catalog_arc()
                .ok_or_else(|| super::invalid("expected GraphAr"))?;
            assert_eq!(
                (catalog.num_nodes, catalog.num_edges, catalog.num_chunks),
                (NODES, (NODES - 1) * K, TILES)
            );
            for i in 0..TILES {
                let block = catalog.read_chunk(i)?;
                assert_eq!(block.start_node, i * TILE);
                assert_eq!(block.num_nodes, TILE.min(NODES - i * TILE));
                for u in block.start_node..block.start_node + block.num_nodes {
                    let (ids, weights) = block.neighbors_of_global(u);
                    // Every nonzero row ties with 127 others, including the
                    // single-row tail. The zero row must remain isolated.
                    let expected = (1..NODES)
                        .filter(|&v| u != 0 && u != v)
                        .take(K)
                        .map(|v| v as u32);
                    assert!(
                        ids.iter().copied().eq(expected),
                        "wrong neighbors for node {u}"
                    );
                    assert!(weights.iter().all(|&w| w == 1.));
                }
            }
        }
        _ => unreachable!(),
    }
    report(&dir, &cluster, phase)?;
    assert!(cluster.unregister());
    Ok(())
}

fn report(dir: &Path, c: &crate::ClusterHandle, phase: &str) -> Result<()> {
    let stats = c.top_k_stats();
    assert_eq!((stats.result_pages, stats.result_bytes), (0, 0));
    assert_eq!(stats.candidate_pages, 2);
    if phase == "tile" {
        assert_eq!(stats.partition_receipts, 1);
        assert_eq!(stats.checkpoint_hits, 0);
        assert!(c.release_failures() > 0);
    } else {
        assert_eq!(c.release_failures(), 0);
        assert_eq!(stats.partition_receipts, 2);
        let tasks = u64::from(phase == "manifest");
        assert_eq!(
            (stats.anchor_tasks, stats.checkpoint_hits),
            (tasks, TILES as u64 - tasks)
        );
    }
    let record = serde_json::json!({"phase":phase,"payload":stats,"transport":c.stats(),"cleanup_failures":c.release_failures()});
    write_new(
        &dir.join("controller.json"),
        &serde_json::to_vec_pretty(&record)?,
    )?;
    Ok(())
}

type Commits = BTreeMap<usize, (String, Vec<u8>)>;

fn commits(root: &Path, count: usize) -> Result<Commits> {
    let mut seen = Commits::new();
    let mut partitions = 0;
    for item in fs::read_dir(root)? {
        let path = item?.path();
        if !path.join("writer.lock").is_file() {
            continue;
        }
        partitions += 1;
        let mut owner = None;
        let mut generations = 0;
        for entry in fs::read_dir(&path)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name
                .to_str()
                .ok_or_else(|| super::invalid("non-UTF8 checkpoint name"))?;
            if !name.starts_with("tile-") {
                continue;
            }
            if entry.file_type()?.is_dir() {
                assert!(name.ends_with("-0"), "extra generation");
                generations += 1;
                continue;
            }
            let bytes = fs::read(entry.path())?;
            let record: serde_json::Value = serde_json::from_slice(&bytes)?;
            let index = record["index"]
                .as_u64()
                .ok_or_else(|| super::invalid("tile index"))? as usize;
            assert!(index < count);
            let rows = TILE.min(NODES - index * TILE);
            assert_eq!(name, format!("tile-{index}.json"));
            assert!(path.join(format!("tile-{index}-0")).is_dir());
            assert_eq!(record["generation"], 0);
            assert_eq!(record["start_node"], index * TILE);
            assert_eq!(record["rows"], rows);
            assert_eq!(record["edges"], (rows - usize::from(index == 0)) * K);
            let rank = usize::from(index >= TILES.div_ceil(2));
            assert_eq!(*owner.get_or_insert(rank), rank);
            let job = record["job"]
                .as_str()
                .ok_or_else(|| super::invalid("checkpoint identity"))?
                .to_owned();
            assert!(
                seen.insert(index, (job, bytes)).is_none(),
                "duplicate source tile"
            );
        }
        let expected = tg_backend::top_k_range(
            TILES,
            2,
            owner.ok_or_else(|| super::invalid("empty partition"))?,
        )?;
        assert_eq!(generations, expected.filter(|&i| i < count).count());
    }
    assert_eq!(partitions, 2);
    assert_eq!(seen.len(), count);
    Ok(seen)
}
