//! Independent reference for builds sharing a Flight cluster with analytics.
//! All vectors in a class have dot product 1, others have dot product 0.
//! Their three smallest other IDs are the expected result under ties.
use super::{Engine, MountRoot, Result, WorkerServer, tg};
use std::path::Path;

pub(super) fn check_output(
    cluster: &tg::ClusterHandle,
    root: &Path,
    expected_kernels: [&str; 3],
) -> Result<()> {
    let n = 131;
    let mut data = vec![0.; 7 * n];
    for i in 0..n - 1 {
        data[7 * i + i % 7] = 1.;
    }
    let vectors = tg::load_vectors(&data, 7, None)?;
    let opts = tg::BuildOpts::new(3, 0.5)
        .with_tile_nodes(17)
        .with_out_dir(root.join("knn"))
        .with_disk_scanned_output(true);
    let run = tg::ExecutionPlanner::default().build_top_k_stream(
        tg::TopKSource::Normalized(&vectors),
        &opts,
        Some(cluster.engine()),
        &tg::CancellationToken::default(),
    )?;
    let kernels = run
        .partitions
        .iter()
        .map(|p| p.kernel.as_str())
        .collect::<Vec<_>>();
    assert_eq!(kernels, expected_kernels);
    let catalog = run
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| tg::Error::Internal("expected disk output".into()))?;
    assert_eq!(
        (catalog.num_nodes, catalog.num_edges, catalog.num_chunks),
        (n, 390, 8)
    );
    let mut rows = 0;
    for chunk in 0..catalog.num_chunks {
        let block = catalog.read_chunk(chunk)?;
        assert_eq!(block.start_node, rows);
        for u in rows..rows + block.num_nodes {
            let (ids, weights) = block.neighbors_of_global(u);
            if u == n - 1 {
                assert!(ids.is_empty());
                continue;
            }
            let expected = (u % 7..n - 1)
                .step_by(7)
                .filter(|&v| v != u)
                .take(3)
                .map(|v| v as u32);
            assert!(
                ids.iter().copied().eq(expected),
                "unexpected neighbors at {u}: {ids:?}"
            );
            assert_eq!(weights, [1.; 3]);
        }
        rows += block.num_nodes;
    }
    assert_eq!(rows, n);
    let stats = cluster.top_k_stats();
    assert_eq!(stats.result_bytes, 0);
    assert_eq!(stats.partition_receipts, 3);
    assert_eq!(stats.candidate_pages, 3);
    assert_eq!(stats.anchor_tasks, 8);
    assert_eq!(cluster.release_failures(), 0);
    eprintln!("{} shared Top-K: {kernels:?} {stats:?}", cluster.name());
    check_resume(cluster, root, opts, &vectors, &mut data)
}

fn check_resume(
    cluster: &tg::ClusterHandle,
    root: &Path,
    opts: tg::BuildOpts,
    vectors: &tg::VectorSet,
    data: &mut [f32],
) -> Result<()> {
    use std::fs;
    let opts = opts.with_work_dir(root);
    let build = |name: &str, input: &tg::VectorSet, hits: usize| -> Result<_> {
        let before = cluster.top_k_stats();
        let run = tg::ExecutionPlanner::default().build_top_k_stream(
            tg::TopKSource::Normalized(input),
            &opts.clone().with_out_dir(root.join(name)),
            Some(cluster.engine()),
            &tg::CancellationToken::default(),
        )?;
        let after = cluster.top_k_stats();
        assert_eq!(after.result_bytes, before.result_bytes);
        assert_eq!(after.result_pages, before.result_pages);
        assert_eq!(after.partition_receipts - before.partition_receipts, 3);
        assert_eq!((run.written_tiles, run.checkpoint_hits), (8, hits));
        assert_eq!(after.checkpoint_hits - before.checkpoint_hits, hits as u64);
        assert_eq!(after.anchor_tasks - before.anchor_tasks, (8 - hits) as u64);
        assert!(run.plan.checkpoint_estimate_bytes > 0);
        let catalog = run
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| tg::Error::Internal("missing restored graph".into()))?;
        let mut start = 0;
        for index in 0..8 {
            let chunk = catalog.read_chunk(index)?;
            assert_eq!(chunk.start_node, start);
            for u in start..start + chunk.num_nodes {
                let (ids, weights) = chunk.neighbors_of_global(u);
                let changed = name == "changed";
                let range = usize::from(changed)..130;
                let expected = range
                    .clone()
                    .filter(|&v| range.contains(&u) && v != u && v % 7 == u % 7)
                    .take(3)
                    .map(|v| v as u32);
                assert!(ids.iter().copied().eq(expected), "bad row {u} in {name}");
                assert!(weights.iter().all(|&w| w == 1.0));
            }
            start += chunk.num_nodes;
        }
        assert_eq!(start, 131);
        Ok(run.partitions)
    };
    let original = build("saved", vectors, 0)?;
    let mut last = None;
    for item in fs::read_dir(root)? {
        let path = item?.path();
        if path.join("tile-7.json").is_file() {
            assert!(last.replace(path).is_none());
        }
    }
    let last = last.ok_or_else(|| tg::Error::Internal("missing final commit".into()))?;
    // Reproduce the persisted state after generation rename but before
    // commit rename. Recovery must preserve the uncommitted generation.
    fs::rename(last.join("tile-7.json"), last.join("tile-7-0/commit.tmp"))?;
    let repaired = build("repaired", vectors, 7)?;
    assert!(last.join("tile-7-0/commit.tmp").is_file());
    assert!(last.join("tile-7-1/tile.edges.arrow").is_file());
    let warm = build("warm", vectors, 8)?;
    for ((a, b), c) in original.iter().zip(&repaired).zip(&warm) {
        assert_eq!(a.digest, b.digest);
        assert_eq!(a.digest, c.digest);
        assert_eq!(c.checkpoint_hits, c.tiles);
    }
    // The first candidate changed, so even distant source ranges must miss.
    data[0] = 0.;
    let changed = tg::load_vectors(data, 7, None)?;
    build("changed", &changed, 0)?;
    eprintln!(
        "{} checkpoint hits 0/7/8/0 with zero result pages",
        cluster.name()
    );
    Ok(())
}

const DIM: usize = 600_000;
const NODES: usize = 9;
pub(super) const CANDIDATE_BYTES: usize = NODES * (DIM * size_of::<f32>() + 1);

/// One candidate per transport page. Two of the three processes have less
/// host capacity than the candidate set. All must agree on the same scores.
pub(super) fn check_spill(cluster: &tg::ClusterHandle, root: &Path) -> Result<()> {
    let mut data = vec![0.; NODES * DIM];
    for u in 0..NODES {
        data[u * DIM + u % 3] = 1.;
    }
    let vectors = tg::load_vectors(&data, DIM, None)?;
    drop(data);
    let opts = tg::BuildOpts::new(2, 0.5)
        .with_tile_nodes(1)
        .with_out_dir(root.join("spill-knn"))
        .with_disk_scanned_output(true);
    let before = cluster.top_k_stats();
    let graph = vectors.build_cosine_knn_on(&opts, cluster.engine())?;
    let catalog = graph
        .as_disk_catalog_arc()
        .ok_or_else(|| tg::Error::Internal("expected disk output".into()))?;
    assert_eq!(
        (catalog.num_nodes, catalog.num_edges, catalog.num_chunks),
        (NODES, 18, NODES)
    );
    for u in 0..NODES {
        let block = catalog.read_chunk(u)?;
        assert_eq!((block.start_node, block.num_nodes), (u, 1));
        let (ids, weights) = block.neighbors_of_global(u);
        let expected = (u % 3..NODES)
            .step_by(3)
            .filter(|&v| v != u)
            .map(|v| v as u32);
        assert!(ids.iter().copied().eq(expected), "row {u}: {ids:?}");
        assert_eq!(weights, [1.; 2]);
    }
    let after = cluster.top_k_stats();
    assert_eq!(after.result_bytes, before.result_bytes);
    assert_eq!(after.partition_receipts - before.partition_receipts, 3);
    assert_eq!(after.candidate_pages - before.candidate_pages, 27);
    assert_eq!(after.anchor_tasks - before.anchor_tasks, 9);
    assert_eq!(cluster.release_failures(), 0);
    Ok(())
}

#[test]
fn mixed_workers_publish_shared_output() -> Result<()> {
    if !tg::has_wgpu_backend() {
        eprintln!("physical wgpu unavailable, mixed Top-K unverified");
        return Ok(());
    }
    let dir = MountRoot::new()?;
    let token = Some("top-k-mixed".to_owned());
    let storage = tg::WorkerStorage::default().with_output_root(&dir.0)?;
    let mut workers = [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu]
        .into_iter()
        .map(|engine| {
            WorkerServer::spawn_with_storage("127.0.0.1:0", engine, token.clone(), storage.clone())
        })
        .collect::<Result<Vec<_>>>()?;
    let cluster = tg::connect_cluster_with_options(tg::ClusterOptions {
        peers: workers.iter().map(|w| w.local_addr().to_string()).collect(),
        name: Some("mixed-topk".into()),
        shared_root: Some(dir.0.clone()),
        auth_token: token,
        ..Default::default()
    })?;
    let result = check_output(&cluster, &dir.0, ["wgpu", "cpu_simd", "wgpu"]);
    assert!(cluster.unregister());
    drop(cluster);
    for worker in &mut workers {
        worker.shutdown();
        assert_eq!(worker.installed_partitions()?, 0);
        let io = worker.top_k_io();
        assert!(io.hits > 0);
        assert_eq!((io.writes, io.reads), (0, 0));
    }
    result
}
