//! Worker-owned output ranges are compared to a separate, resident reference.
use std::fs;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};
use tidegraph::{
    self as tg, BuildOpts, CancellationToken, Engine, Error, ExecutionPlanner,
    Resource::{Host, Scratch},
    ResourceBudget, Result, TopKExecution, TopKSource,
};

struct Root(PathBuf);
impl Root {
    fn new(name: &str) -> Result<Self> {
        let root = std::env::temp_dir().join(format!("tg-owners-{}-{name}", std::process::id()));
        fs::create_dir(&root)?;
        Ok(Self(root))
    }
    fn opts(&self, name: &str) -> BuildOpts {
        BuildOpts::new(5, 0.05)
            .with_tile_nodes(17)
            .with_minhash_seed(453)
            .with_out_dir(self.0.join(name))
            .with_work_dir(self.0.join("jobs"))
            .with_disk_scanned_output(true)
    }
}
impl Drop for Root {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn quota() -> Arc<ResourceBudget> {
    ResourceBudget::new("shared", [(Host, 128 << 20), (Scratch(0), 128 << 20)])
}

fn compare_disk(run: &TopKExecution, reference: &tg::CsrGraph) -> Result<()> {
    let disk = run
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("missing disk output".into()))?;
    assert_eq!(disk.num_nodes, reference.num_nodes);
    assert_eq!(disk.num_edges, reference.num_edges());
    assert_eq!(disk.directed, reference.directed);
    assert_eq!(disk.load_node_names()?, reference.node_names);
    let mut start = 0;
    let mut edges = 0;
    let mut tile = 0;
    for (rank, p) in run.partitions.iter().enumerate() {
        assert_eq!((p.rank, p.start_node), (rank, start));
        assert_ne!(p.digest, [0; 32]);
        assert!(p.num_nodes > 0 && p.num_nodes < disk.num_nodes);
        assert!(p.largest_tile_edges <= run.plan.top_k * run.plan.tile_nodes);
        let mut part_edges = 0;
        for _ in 0..p.tiles {
            let batch = disk.read_chunk(tile)?;
            assert_eq!(batch.start_node, start);
            for u in start..start + batch.num_nodes {
                let (ids, weights) = batch.neighbors_of_global(u);
                let span = reference.indptr[u] as usize..reference.indptr[u + 1] as usize;
                assert_eq!(ids, &reference.indices[span.clone()]);
                assert_eq!(weights, &reference.weights[span]);
                part_edges += ids.len();
            }
            start += batch.num_nodes;
            tile += 1;
        }
        assert_eq!(p.edges, part_edges);
        assert_eq!(p.start_node + p.num_nodes, start);
        edges += p.edges;
    }
    assert_eq!(
        (start, edges, tile),
        (disk.num_nodes, disk.num_edges, disk.num_chunks)
    );
    assert_eq!(run.written_tiles, tile);
    Ok(())
}

fn sources(dir: &Root) -> Result<(tg::FeatureSet, tg::FeatureSet, tg::VectorSet)> {
    let n = 131usize;
    let labels: Vec<_> = (0..n).map(|u| format!("node{u}")).collect();
    let mut data = vec![0f32; n * 7];
    let mut sets = vec![Vec::new(); n];
    let mut input = String::from("id,features\n");
    for u in 0..n {
        if u != n - 1 {
            let group = u % 7;
            data[u * 7 + group] = 2.;
            sets[u].push("hub".to_owned());
            sets[u].push(format!("g{group}"));
            for bit in 1..7 {
                if u.is_multiple_of(1 << bit) {
                    sets[u].push(format!("f{bit}"));
                }
            }
        }
        input.push_str(&format!("node{u},{}\n", sets[u].join("|")));
    }
    let csv = dir.0.join("input.csv");
    fs::write(&csv, input)?;
    let shards = tg::load_features_csv(
        &csv,
        &tg::FeatureLoadOpts::new()
            .with_mode(tidegraph::LoadMode::Lazy)
            .with_header(true)
            .with_columns("id", "features")
            .with_item_sep('|')
            .with_weighted_idf(false)
            .with_tile_nodes(11)
            .with_cache_dir(dir.0.join("shards")),
    )?;
    let features = tg::encode_features_slice(&labels, &sets, false)?;
    let vectors = tg::load_vectors(&data, 7, Some(labels.clone()))?;
    Ok((shards, features, vectors))
}

#[test]
fn shared_topk_compares_all_sources_and_replays_committed_tiles() -> Result<()> {
    let dir = Root::new("sources")?;
    let cluster = tg::register_inproc_cluster(3, Some("owners-sources"))?;
    let quota = quota();
    let planner = ExecutionPlanner::new(Arc::clone(&quota));
    let (shards, features, vectors) = sources(&dir)?;
    let full = BuildOpts::new(5, 0.05)
        .with_tile_nodes(31)
        .with_minhash_seed(453);
    for (name, source, reference, resident) in [
        (
            "cosine",
            TopKSource::Normalized(&vectors),
            vectors.build_cosine_knn_on(&full, Engine::Cpu)?,
            vectors.build_cosine_knn_on(&full, cluster.engine())?,
        ),
        (
            "jaccard",
            TopKSource::Features {
                features: &shards,
                mode: tg::SimilarityMode::Exact,
            },
            features.build_jaccard_on(&full, Engine::Cpu)?,
            shards.build_jaccard_on(&full, cluster.engine())?,
        ),
        (
            "minhash",
            TopKSource::Features {
                features: &shards,
                mode: tg::SimilarityMode::ApproxDoph,
            },
            features.build_minhash_on(&full, Engine::Cpu)?,
            features.build_minhash_on(&full, cluster.engine())?,
        ),
    ] {
        let csr = reference.as_csr()?;
        let other = resident.as_csr()?;
        assert_eq!(csr.indptr, other.indptr);
        assert_eq!(csr.indices, other.indices);
        assert_eq!(csr.weights, other.weights);
        let opts = dir.opts(name);
        let token = CancellationToken::default();
        let run = planner.build_top_k_stream(source, &opts, Some(cluster.engine()), &token)?;
        assert_eq!(
            (
                run.plan.partition_workers,
                run.written_tiles,
                run.checkpoint_hits
            ),
            (3, 8, 0)
        );
        assert_eq!(run.plan.cluster.as_deref(), Some(cluster.name()));
        assert_eq!(run.plan.kernel, "cpu_simd");
        assert_eq!(
            run.partitions.iter().map(|p| p.tiles).collect::<Vec<_>>(),
            [3, 3, 2]
        );
        compare_disk(&run, csr)?;
        let next = opts.with_out_dir(dir.0.join(format!("{name}-retry")));
        let retry = planner.build_top_k_stream(source, &next, Some(cluster.engine()), &token)?;
        assert_eq!(retry.checkpoint_hits, 8);
        for (p, q) in run.partitions.iter().zip(&retry.partitions) {
            assert_eq!(q.checkpoint_hits, q.tiles);
            assert_eq!(p.digest, q.digest);
        }
        compare_disk(&retry, csr)?;
    }
    assert_eq!(quota.usage(Host)?.reserved_bytes, 0);
    assert_eq!(quota.usage(Scratch(0))?.reserved_bytes, 0);
    let stats = cluster.stats();
    assert_eq!(
        (stats.tx_bytes, stats.rx_bytes, stats.messages_sent),
        (0, 0, 0)
    );
    Ok(())
}

#[test]
fn shared_topk_cancellation_resume_and_exact_joint_admission() -> Result<()> {
    let dir = Root::new("cancel")?;
    let cluster = tg::register_inproc_cluster(3, Some("owners-cancel"))?;
    let opts = dir.opts("out").with_tile_nodes(3);
    let quota = quota();
    let planner = ExecutionPlanner::new(Arc::clone(&quota));
    let stop = CancellationToken::default();
    let calls = AtomicUsize::new(0);
    let mut data = [0.; 26];
    for u in 0..13 {
        data[u * 2 + u % 2] = 1.;
    }
    let read = |start: usize, buf: &mut [f32]| {
        assert!(buf.len() <= 6);
        buf.copy_from_slice(&data[start * 2..start * 2 + buf.len()]);
        // Five fingerprint reads followed by 5x5 comparison reads. At
        // least one source range cannot have committed when this fires.
        if calls.fetch_add(1, Relaxed) == 29 {
            stop.cancel();
        }
        Ok(buf.len())
    };
    let source = TopKSource::Cosine {
        num_nodes: 13,
        dim: 2,
        read: &read,
    };
    let run = |cancel: &CancellationToken| {
        planner.build_top_k_stream(source, &opts, Some(cluster.engine()), cancel)
    };
    let plan = planner.plan_top_k_stream(source, &opts, Some(cluster.engine()))?;
    let local = planner.plan_top_k_stream(source, &opts, Some(Engine::Cpu))?;
    assert_eq!(plan.partition_workers, 3);
    assert_eq!(
        plan.peak_host_bytes - plan.metadata_bytes,
        3 * (local.peak_host_bytes - local.metadata_bytes)
    );
    assert_eq!(plan.scratch_bytes()?, local.scratch_bytes()?);
    let limit = (plan.peak_host_bytes * 5).div_ceil(4);
    quota.set_limit(Host, Some(limit - 1))?;
    assert!(matches!(
        run(&stop),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    quota.set_limit(Host, Some(limit))?;
    quota.set_limit(Scratch(0), Some(plan.scratch_bytes()? - 1))?;
    assert!(matches!(
        run(&stop),
        Err(Error::BudgetExceeded {
            resource: Scratch(0),
            ..
        })
    ));
    assert_eq!(calls.load(Relaxed), 0);
    assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    quota.set_limit(Scratch(0), Some(plan.scratch_bytes()?))?;
    assert!(matches!(run(&stop), Err(Error::Cancelled)));
    assert_eq!(calls.load(Relaxed), 30);
    assert_eq!(quota.usage(Host)?.reserved_bytes, 0);
    assert_eq!(quota.usage(Scratch(0))?.reserved_bytes, 0);
    assert!(!dir.0.join("out").exists());
    assert_eq!(fs::read_dir(&dir.0)?.count(), 1);
    let job = fs::read_dir(dir.0.join("jobs"))?
        .next()
        .ok_or_else(|| Error::Internal("missing job".into()))??
        .path();
    let committed = (0..5)
        .filter(|i| job.join(format!("tile-{i}.json")).exists())
        .count();
    assert!((2..5).contains(&committed));
    let resumed = run(&CancellationToken::default())?;
    assert_eq!(resumed.checkpoint_hits, committed);
    assert_eq!(calls.load(Relaxed), 30 + 5 + 5 * (5 - committed));
    let reference = tg::load_vectors(&data, 2, None)?
        .build_cosine_knn_on(&BuildOpts::new(5, 0.05), Engine::Cpu)?;
    compare_disk(&resumed, reference.as_csr()?)?;
    assert_eq!(quota.usage(Host)?.peak_bytes, plan.peak_host_bytes);
    assert_eq!(quota.usage(Scratch(0))?.reserved_bytes, 0);
    drop(resumed);
    assert_eq!(quota.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn shared_topk_replacement_unregister_and_small_sources() -> Result<()> {
    let dir = Root::new("registry")?;
    let name = "owners-replace";
    let initial = tg::register_inproc_cluster(2, Some(name))?;
    let original = tg::global_registry()
        .distributed_builder(name)?
        .ok_or_else(|| Error::Internal("missing registered builder".into()))?;
    let planner = ExecutionPlanner::new(quota());
    let data = [1f32, 1., 1., 0., 0.];
    let vectors = tg::load_vectors(&data, 1, None)?;
    let source = TopKSource::Normalized(&vectors);
    let opts = dir.opts("out").with_tile_nodes(250000);
    let plan = || planner.plan_top_k_stream(source, &opts, Some(initial.engine()));
    assert_eq!((plan()?.partition_workers, plan()?.tile_nodes), (2, 3));
    assert!(matches!(
        tg::register_inproc_cluster(8, Some(name)),
        Err(Error::InvalidArgument(_))
    ));
    let current = initial.replace_inproc(8, Engine::Cpu)?;
    assert!(!initial.unregister());
    assert!(initial.replace_inproc(9, Engine::Cpu).is_err());
    assert_eq!(original.shared_top_k(), Some((2, Engine::Cpu)));
    assert_eq!((plan()?.partition_workers, plan()?.tile_nodes), (5, 1));
    for policy in [tg::NeighborPolicy::Union, tg::NeighborPolicy::Mutual] {
        let mut paired = dir.opts(&format!("out-{policy:?}")).with_neighbors(policy);
        paired.top_k = 1;
        let result = planner.build_top_k_stream(
            source,
            &paired,
            Some(current.engine()),
            &CancellationToken::default(),
        )?;
        assert_eq!(result.partitions.len(), 5);
        assert_eq!(result.partitions.iter().map(|p| p.edges).sum::<usize>(), 3);
        assert_eq!(
            result.graph.logical_num_edges(),
            if policy == tg::NeighborPolicy::Union {
                2
            } else {
                1
            }
        );
        assert_eq!(result.written_tiles, 5);
        assert!(!result.graph.is_directed());
        let full = BuildOpts::new(paired.top_k, paired.threshold_tau).with_neighbors(policy);
        let single = vectors.build_cosine_knn_on(&full, Engine::Cpu)?;
        let distributed = vectors.build_cosine_knn_on(&full, current.engine())?;
        let cat = result
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("missing catalog".into()))?;
        for u in 0..5 {
            let csr = single.as_csr()?;
            let span = csr.indptr[u] as usize..csr.indptr[u + 1] as usize;
            let tile = cat.read_chunk(u)?;
            let (ids, weights) = tile.neighbors_of_global(u);
            assert_eq!(ids, &csr.indices[span.clone()]);
            assert_eq!(weights, &csr.weights[span]);
        }
        assert_eq!(distributed.as_csr()?.indices, single.as_csr()?.indices);
        assert_eq!(distributed.as_csr()?.indptr, single.as_csr()?.indptr);
    }
    let disk = vectors.build_cosine_knn_on(&opts, current.engine())?;
    assert_eq!((disk.num_nodes(), disk.num_edges()), (5, 6));
    let empty = tg::load_vectors(&[], 1, None)?;
    let empty_opts = dir.opts("empty");
    let run = planner.build_top_k_stream(
        TopKSource::Normalized(&empty),
        &empty_opts,
        Some(current.engine()),
        &CancellationToken::default(),
    )?;
    assert_eq!((run.written_tiles, run.partitions.len()), (0, 0));
    assert_eq!(
        empty
            .build_cosine_knn_on(&BuildOpts::default(), current.engine())?
            .num_nodes(),
        0
    );
    assert!(current.unregister());
    assert!(tg::global_registry().distributed_builder(name)?.is_none());
    assert!(matches!(plan(), Err(Error::BackendNotAvailable { .. })));
    assert!(
        vectors
            .build_cosine_knn_on(&BuildOpts::default(), initial.engine())
            .is_err()
    );
    Ok(())
}

#[test]
fn shared_topk_seals_reject_gaps_replay_corruption_and_cancel() -> Result<()> {
    let dir = Root::new("seals")?;
    let new = |name: &str| tg::StreamingGraphArWriter::new(&dir.0.join(name), 4, 2);
    let token = CancellationToken::default();
    let tile = tg::CsrGraph::new_tile(2, vec![0, 1, 2], vec![2, 3], vec![1., 1.])?;
    {
        let mut writer = new("gap")?;
        assert!(writer.partition(0..0).is_err());
        assert!(writer.partition(1..3).is_err());
        let mut tail = writer.partition(1..2)?;
        assert!(tail.write_tile(0, &tile).is_err());
        tail.write_tile(1, &tile)?;
        assert!(writer.partition(1..2)?.write_tile(1, &tile).is_err());
        let receipt = tail.seal(&token)?;
        assert!(writer.accept_partition(receipt).is_err());
        let mut part = writer.partition(0..2)?;
        part.write_tile(0, &tile)?;
        assert!(part.seal(&token).is_err());
        assert!(writer.finish_and_scan(true).is_err());
    }
    let stale = {
        let writer = new("stale")?;
        let mut part = writer.partition(0..1)?;
        part.write_tile(0, &tile)?;
        part.seal(&token)?
    };
    {
        let mut writer = new("stale")?;
        assert!(writer.accept_partition(stale).is_err());
    }
    {
        let writer = new("corrupt")?;
        let mut part = writer.partition(0..1)?;
        part.write_tile(0, &tile)?;
        let root = fs::read_dir(&dir.0)?
            .next()
            .ok_or_else(|| Error::Internal("missing output stage".into()))??
            .path();
        let path = root.join("edge/node_sim_node/ordered_by_source/adj_list/chunk0.parquet");
        let mut payload = fs::read(&path)?;
        payload[0] ^= 1;
        fs::write(&path, payload)?;
        assert!(
            matches!(part.seal(&token),Err(Error::InvalidArgument(m)) if m.contains("checksum"))
        );
    }
    {
        let mut writer = new("cancel")?;
        let mut part = writer.partition(0..2)?;
        for i in 0..2 {
            part.write_tile(i, &tile)?;
        }
        let receipt = part.seal(&token)?;
        writer.accept_partition(receipt)?;
        token.cancel();
        assert!(matches!(
            writer.finish_cancellable(true, &token),
            Err(Error::Cancelled)
        ));
    }
    assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    Ok(())
}

#[cfg(feature = "flight")]
#[test]
fn shared_topk_flight_traffic_and_remote_limits() -> Result<()> {
    let dir = Root::new("flight")?;
    let mut workers = (0..3)
        .map(|_| tg::WorkerServer::spawn("127.0.0.1:0", Engine::Cpu))
        .collect::<Result<Vec<_>>>()?;
    let cluster = tg::connect_cluster(
        workers.iter().map(|w| w.local_addr().to_string()).collect(),
        Some("owners-flight"),
    )?;
    cluster.ping_all()?;
    let labels: Vec<_> = (0..13).map(|u| format!("u{u}")).collect();
    let sets: Vec<_> = (0..13).map(|u| vec![format!("g{}", u % 2)]).collect();
    let features = tg::encode_features_slice(&labels, &sets, false)?;
    let mut data = [0.; 26];
    for u in 0..13 {
        data[2 * u + u % 2] = 1.;
    }
    let vectors = tg::load_vectors(&data, 2, None)?;
    let opts = BuildOpts::new(3, 0.1);
    // There are more source tasks than workers. Each worker needs all
    // candidates, but no task itself carries any candidates or IDF.
    for (name, columns) in [
        ("cosine", 0),
        ("cosine-f16", 0),
        ("jaccard", 1),
        ("minhash", 1),
    ] {
        let mut installed = None;
        for (size, pages) in [(5, 3u64), (2, 7)] {
            let request = opts
                .clone()
                .with_tile_nodes(size)
                .with_minhash_seed(453)
                .with_f16(name == "cosine-f16");
            let build = |engine| match name {
                "cosine" | "cosine-f16" => vectors.build_cosine_knn_on(&request, engine),
                "jaccard" => features.build_jaccard_on(&request, engine),
                _ => features.build_minhash_on(&request, engine),
            };
            let reference = build(Engine::Cpu)?;
            let before = cluster.stats();
            let initial = cluster.top_k_stats();
            let remote = build(cluster.engine())?;
            let after = cluster.stats();
            let stats = cluster.top_k_stats();
            let expected = reference.as_csr()?;
            let actual = remote.as_csr()?;
            assert_eq!(actual.indptr, expected.indptr);
            assert_eq!(actual.indices, expected.indices);
            assert_eq!(actual.weights, expected.weights);
            assert_eq!(actual.num_edges(), 39);
            assert_eq!(stats.candidate_pages - initial.candidate_pages, 3);
            assert_eq!(
                stats.dictionary_pages - initial.dictionary_pages,
                columns * 3
            );
            assert_eq!(stats.anchor_tasks - initial.anchor_tasks, pages);
            assert_eq!(stats.result_pages - initial.result_pages, pages);
            let tasks = stats.task_bytes - initial.task_bytes;
            assert!(tasks < pages * 160);
            let installs = stats.installed_bytes - initial.installed_bytes;
            assert_eq!(*installed.get_or_insert(installs), installs);
            let result = stats.result_bytes - initial.result_bytes;
            let frames = after.messages_sent - before.messages_sent;
            assert_eq!(frames, 3 * (2 + columns) + pages + 3);
            let tx = after.tx_bytes - before.tx_bytes;
            let rx = after.rx_bytes - before.rx_bytes;
            // Only a compact plan per worker remains after accounting
            // for application bodies and the existing exchange headers.
            assert!((tx - 12 * frames - installs - tasks) < 3 * 512);
            assert_eq!(rx, 12 * frames + result + 64 * 3 * (2 + columns));
            eprintln!(
                "{name}: {pages} anchors, {frames} frames, {tx} tx, {rx} rx, {installs} inputs, {tasks} control, {result} CSR"
            );
            assert!(
                workers
                    .iter()
                    .all(|w| w.installed_partitions().is_ok_and(|n| n == 0))
            );
        }
    }
    assert_eq!(cluster.release_failures(), 0);
    let before = cluster.stats();
    for outcome in [
        vectors.build_cosine_knn_on(&dir.opts("out"), cluster.engine()),
        vectors.build_cosine_knn_on(
            &opts.clone().with_neighbors(tg::NeighborPolicy::Mutual),
            cluster.engine(),
        ),
        features.build_jaccard_on(&opts.with_work_dir(dir.0.join("jobs")), cluster.engine()),
    ] {
        assert!(matches!(outcome, Err(Error::BackendUnsupported { .. })));
    }
    assert_eq!(before.messages_sent, cluster.stats().messages_sent);
    assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    assert!(cluster.unregister());
    drop(cluster);
    for worker in &mut workers {
        worker.shutdown();
    }
    Ok(())
}

#[test]
fn shared_topk_keeps_bound_owners_during_registry_replacement() -> Result<()> {
    let dir = Root::new("running")?;
    let name = "owners-running";
    let original = tg::register_inproc_cluster(3, Some(name))?;
    let replacement = std::sync::OnceLock::new();
    let planner = ExecutionPlanner::new(quota());
    let opts = dir.opts("first");
    let token = CancellationToken::default();
    let mut data = [0.; 26];
    for u in 0..13 {
        data[2 * u + u % 2] = 1.;
    }
    let calls = AtomicUsize::new(0);
    let read = |start: usize, buf: &mut [f32]| {
        // Three fingerprints precede the first read by a bound worker.
        if calls.fetch_add(1, Relaxed) == 3 {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| -> Result<()> {
                        assert!(original.unregister());
                        assert!(tg::global_registry().distributed_builder(name)?.is_none());
                        assert!(
                            replacement
                                .set(tg::register_inproc_cluster(5, Some(name))?)
                                .is_ok()
                        );
                        Ok(())
                    })
                    .join()
                    .map_err(|_| Error::Internal("registration thread failed".into()))?
            })?;
        }
        buf.copy_from_slice(&data[start * 2..start * 2 + buf.len()]);
        Ok(buf.len())
    };
    let source = TopKSource::Cosine {
        num_nodes: 13,
        dim: 2,
        read: &read,
    };
    let execute = |opts: &BuildOpts| {
        planner.build_top_k_stream(source, opts, Some(original.engine()), &token)
    };
    let first = execute(&opts)?;
    assert_eq!((first.partitions.len(), first.plan.tile_nodes), (3, 5));
    assert_eq!(calls.load(Relaxed), 3 + 3 * 3);
    let second = execute(&opts.with_out_dir(dir.0.join("second")))?;
    assert_eq!((second.partitions.len(), second.plan.tile_nodes), (5, 3));
    assert_eq!(second.checkpoint_hits, 0);
    assert_eq!(calls.load(Relaxed), 3 + 3 * 3 + 5 + 5 * 5);
    let reference = tg::load_vectors(&data, 2, None)?
        .build_cosine_knn_on(&BuildOpts::new(5, 0.05), Engine::Cpu)?;
    compare_disk(&first, reference.as_csr()?)?;
    compare_disk(&second, reference.as_csr()?)?;
    assert!(
        replacement
            .get()
            .is_some_and(|cluster| cluster.unregister())
    );
    Ok(())
}

#[cfg(feature = "flight")]
#[test]
fn shared_topk_flight_writes_only_owned_graphar_chunks() -> Result<()> {
    let dir = Root::new("flight-out")?;
    let (shards, features, vectors) = sources(&dir)?;
    let (root, token) = (&dir.0, Some("flight-output".to_owned()));
    let mut workers = (0..4)
        .map(|i| {
            let mut storage = tg::WorkerStorage::new(Some(root), Vec::new())?;
            if i != 3 {
                storage = storage.with_output_root(root)?;
            }
            tg::WorkerServer::spawn_with_storage("127.0.0.1:0", Engine::Cpu, token.clone(), storage)
        })
        .collect::<Result<Vec<_>>>()?;
    let connect = |first: usize, name: &str| {
        tg::connect_cluster_with_options(tg::ClusterOptions {
            peers: workers[first..first + 3]
                .iter()
                .map(|w| w.local_addr().to_string())
                .collect(),
            name: Some(name.into()),
            auth_token: token.clone(),
            shared_root: Some(root.clone()),
            ..Default::default()
        })
    };
    let cluster = connect(0, "flight-topk-writers")?;
    let spec = tg::EdgeKernelSpec::new(tg::KernelExpr::node_attr(tg::NodeSide::V, "score"))
        .with_top_k(2)
        .with_tile_nodes(3);
    let values: Vec<_> = (0..13).map(|id| (id % 5) as f32).collect();
    let nodes = tg::NodeFeatureTable::new(13)
        .with_f32_col("score", values.clone())?
        .with_i64_col("unused", vec![42; 13])?;
    let reference = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
    let calls = std::cell::Cell::new(0);
    let read = |start: usize, data: &mut [f32]| {
        calls.set(calls.get() + 1);
        data.copy_from_slice(&values[start..start + data.len()]);
        Ok(data.len())
    };
    let unused = |_: usize, _: &mut [i64]| -> Result<usize> {
        Err(Error::Internal("unused column read".into()))
    };
    let columns = [
        tg::RuleColumn::F32("score", &read),
        tg::RuleColumn::I64("unused", &unused),
    ];
    for (name, source) in [
        (
            "remote-rule",
            TopKSource::Rule {
                nodes: &nodes,
                spec: &spec,
            },
        ),
        (
            "remote-reader",
            TopKSource::RuleBlocks {
                num_nodes: 13,
                columns: &columns,
                spec: &spec,
            },
        ),
    ] {
        let out = root.join(name);
        let opts = BuildOpts::from_rule(&spec).with_out_dir(out.clone());
        let before = cluster.top_k_stats();
        let run = ExecutionPlanner::new(quota()).build_top_k_stream(
            source,
            &opts,
            Some(cluster.engine()),
            &CancellationToken::default(),
        )?;
        assert_eq!(run.partitions.len(), 3);
        compare_disk(&run, reference.as_csr()?)?;
        let after = cluster.top_k_stats();
        assert_eq!(after.partition_receipts - before.partition_receipts, 3);
        assert_eq!(after.result_pages, before.result_pages);
        assert_eq!(after.installed_bytes, before.installed_bytes);
        assert!(!out.join(".tg-rule-input.arrow").exists());
    }
    assert_eq!(calls.get(), 5);
    let retry_rule = |name: &str, table: &tg::NodeFeatureTable, rule: &tg::EdgeKernelSpec| {
        let opts = BuildOpts::from_rule(rule)
            .with_out_dir(root.join(name))
            .with_work_dir(root);
        ExecutionPlanner::new(quota()).build_top_k_stream(
            TopKSource::Rule {
                nodes: table,
                spec: rule,
            },
            &opts,
            Some(cluster.engine()),
            &CancellationToken::default(),
        )
    };
    let cold = retry_rule("rule-cold", &nodes, &spec)?;
    assert_eq!(cold.checkpoint_hits, 0);
    let before = cluster.top_k_stats();
    let warm = retry_rule("rule-warm", &nodes, &spec)?;
    assert_eq!(warm.checkpoint_hits, 5);
    compare_disk(&warm, reference.as_csr()?)?;
    assert_eq!(cluster.top_k_stats().anchor_tasks, before.anchor_tasks);
    assert_eq!(
        cluster.top_k_stats().checkpoint_hits - before.checkpoint_hits,
        5
    );
    let projected = spec
        .clone()
        .with_edge_attr(
            "sender",
            tg::KernelExpr::node_attr(tg::NodeSide::U, "score"),
        )
        .with_edge_attr("actual", tg::KernelExpr::EdgeWeight);
    let projected_run = retry_rule("rule-fields", &nodes, &projected)?;
    let expected = tg::build_from_kernel_on(&nodes, &projected, Engine::Cpu)?;
    assert_eq!(
        projected_run.graph.edge_properties()?,
        expected.edge_properties()?
    );
    let changed = tg::NodeFeatureTable::new(13).with_f32_col("score", vec![1.; 13])?;
    let fresh = retry_rule("rule-changed", &changed, &spec)?;
    assert_eq!(fresh.checkpoint_hits, 0);
    compare_disk(
        &fresh,
        tg::build_from_kernel_on(&changed, &spec, Engine::Cpu)?.as_csr()?,
    )?;
    assert_eq!(
        retry_rule("rule-k", &nodes, &spec.clone().with_top_k(1))?.checkpoint_hits,
        0
    );
    let denied = connect(1, "flight-topk-readonly")?;
    let planner = ExecutionPlanner::new(quota());
    let cancel = CancellationToken::default();
    let opts = BuildOpts::new(5, 0.05)
        .with_minhash_seed(453)
        .with_tile_nodes(7);
    let disk = |name: &str| {
        opts.clone()
            .with_out_dir(root.join(name))
            .with_disk_scanned_output(true)
    };
    let source = TopKSource::Normalized(&vectors);
    let initial = fs::read_dir(root)?.count();
    let failed =
        planner.build_top_k_stream(source, &disk("denied"), Some(denied.engine()), &cancel);
    assert!(failed.is_err());
    assert_eq!(denied.top_k_stats().installed_bytes, 0);
    assert_eq!(fs::read_dir(root)?.count(), initial);
    assert_eq!(denied.release_failures(), 0);
    assert!(
        workers
            .iter()
            .all(|w| w.installed_partitions().is_ok_and(|n| n == 0))
    );
    let messages = cluster.stats().messages_sent;
    for reject in [
        dir.opts("local-checkpoint"),
        disk("paired").with_neighbors(tg::NeighborPolicy::Union),
        disk("shards/nested"),
        disk("shards"),
    ] {
        assert!(
            planner
                .build_top_k_stream(source, &reject, Some(cluster.engine()), &cancel)
                .is_err()
        );
    }
    assert_eq!(cluster.stats().messages_sent, messages);
    assert_eq!(fs::read_dir(root)?.count(), initial);
    for (name, source, reference) in [
        (
            "cosine",
            source,
            vectors.build_cosine_knn_on(&opts, Engine::Cpu)?,
        ),
        (
            "cosine-f16",
            source,
            vectors.build_cosine_knn_on(&opts.clone().with_f16(true), Engine::Cpu)?,
        ),
        (
            "jaccard",
            TopKSource::Features {
                features: &shards,
                mode: tg::SimilarityMode::Exact,
            },
            features.build_jaccard_on(&opts, Engine::Cpu)?,
        ),
        (
            "minhash",
            TopKSource::Features {
                features: &shards,
                mode: tg::SimilarityMode::ApproxDoph,
            },
            features.build_minhash_on(&opts, Engine::Cpu)?,
        ),
    ] {
        let request = disk(name)
            .with_f16(name == "cosine-f16")
            .with_work_dir(root);
        let before = cluster.top_k_stats();
        let network = cluster.stats();
        let plan = planner.plan_top_k_stream(source, &request, Some(cluster.engine()))?;
        assert_eq!(cluster.stats().messages_sent, network.messages_sent);
        assert_eq!(
            (
                plan.partition_workers,
                plan.tiles,
                plan.heap_bytes,
                plan.tile_bytes
            ),
            (3, 19, 0, 0)
        );
        let run = planner.build_top_k_stream(source, &request, Some(cluster.engine()), &cancel)?;
        assert_eq!(run.plan.cluster.as_deref(), Some(cluster.name()));
        assert_eq!(
            run.partitions.iter().map(|p| p.tiles).collect::<Vec<_>>(),
            [7, 6, 6]
        );
        assert_eq!(run.checkpoint_hits, 0);
        compare_disk(&run, reference.as_csr()?)?;
        assert!(!root.join(name).join(".tg-topk-lease").exists());
        let after = cluster.top_k_stats();
        let end = cluster.stats();
        let frames = end.messages_sent - network.messages_sent;
        let input_pages = after.dictionary_pages - before.dictionary_pages + after.candidate_pages
            - before.candidate_pages;
        assert_eq!(frames, 3 + input_pages + 3 + 3);
        assert_eq!(after.partition_receipts - before.partition_receipts, 3);
        assert_eq!(after.anchor_tasks - before.anchor_tasks, 19);
        assert_eq!(after.result_pages, 0);
        assert_eq!(after.result_bytes, 0);
        let receipts = after.receipt_bytes - before.receipt_bytes;
        assert!(receipts < 3 * 1024);
        let rx = end.rx_bytes - network.rx_bytes;
        assert_eq!(rx, frames * 12 + (3 + input_pages) * 64 + receipts);
        eprintln!(
            "GraphAr {name}: {frames} frames, {} tx, {rx} rx, {} inputs, {receipts} receipts, {} edges",
            end.tx_bytes - network.tx_bytes,
            after.installed_bytes - before.installed_bytes,
            run.graph.num_edges()
        );
        let resume = request.with_out_dir(root.join(format!("{name}-recovered")));
        let recovered =
            planner.build_top_k_stream(source, &resume, Some(cluster.engine()), &cancel)?;
        assert_eq!(recovered.checkpoint_hits, 19);
        compare_disk(&recovered, reference.as_csr()?)?;
        let retried = cluster.top_k_stats();
        assert_eq!(retried.anchor_tasks, after.anchor_tasks);
        assert_eq!(retried.checkpoint_hits - after.checkpoint_hits, 19);
        assert_eq!(retried.partition_receipts - after.partition_receipts, 3);
        assert_eq!((retried.result_pages, retried.result_bytes), (0, 0));
        assert!(
            workers
                .iter()
                .all(|w| w.installed_partitions().is_ok_and(|n| n == 0))
        );
    }
    assert_eq!(cluster.release_failures(), 0);
    for handle in [denied, cluster] {
        assert!(handle.unregister());
    }
    for worker in &mut workers {
        worker.shutdown();
    }
    Ok(())
}
