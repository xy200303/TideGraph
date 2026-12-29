use std::{
    cell::Cell,
    fs,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};
use tidegraph::{
    self as tg, BuildOpts, CancellationToken, Engine, Error, ExecutionPlanner,
    Resource::{Host, Scratch},
    ResourceBudget, Result, ScoredRows, TopKSource,
};

mod pairing;
mod rule_rows;

struct Temp(PathBuf);
impl Temp {
    fn new(test: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("tg-topk-{}-{test}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
    fn opts(&self, name: &str) -> BuildOpts {
        BuildOpts::new(2, 0.1)
            .with_tile_nodes(3)
            .with_out_dir(self.0.join(name))
            .with_disk_scanned_output(true)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn budget() -> Arc<ResourceBudget> {
    ResourceBudget::new("test-topk", [(Host, 128 << 20), (Scratch(0), 128 << 20)])
}

fn submit(rows: &mut ScoredRows<'_>) -> Result<()> {
    for u in rows.source_range() {
        rows.offer(u, u, 1.)?;
        rows.offer(u, (u + 1) % 7, 0.2)?;
        rows.offer(u, (u + 1) % 7, 0.95)?;
        rows.offer(u, (u + 2) % 7, 0.5)?;
        rows.offer(u, (u + 3) % 7, 0.5)?;
        rows.offer(u, (u + 4) % 7, 0.01)?;
    }
    Ok(())
}

fn check_scores(graph: &tg::Graph) -> Result<()> {
    let disk = graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("missing catalog".into()))?;
    assert_eq!(
        (disk.num_nodes, disk.num_edges, disk.num_chunks),
        (7, 14, 3)
    );
    let mut visited = 0;
    for i in 0..3 {
        let tile = disk.read_chunk(i)?;
        assert_eq!(tile.start_node, visited);
        for u in tile.start_node..tile.start_node + tile.num_nodes {
            let (indices, weights) = tile.neighbors_of_global(u);
            let mut reference = [((u + 1) % 7, 0.95), (((u + 2) % 7).min((u + 3) % 7), 0.5)];
            reference.sort_by_key(|&(v, _)| v);
            assert_eq!(indices, reference.map(|(v, _)| v as u32));
            assert_eq!(weights, reference.map(|(_, w)| w));
            visited += 1;
        }
    }
    assert_eq!(visited, 7);
    Ok(())
}

#[test]
fn joint_admission_precedes_input_or_output_and_keeps_only_catalog_quota() -> Result<()> {
    let dir = Temp::new("bounds")?;
    let opts = dir.opts("out");
    let budget = budget();
    let planner = ExecutionPlanner::new(Arc::clone(&budget));
    let calls = Cell::new(0);
    let read = |rows: &mut ScoredRows<'_>| {
        calls.set(calls.get() + 1);
        submit(rows)
    };
    let src = TopKSource::Scores {
        num_nodes: 7,
        read: &read,
    };
    let plan = planner.plan_top_k_stream(src, &opts, Some(Engine::Cpu))?;
    assert_eq!((plan.tiles, plan.heap_bytes, plan.tile_bytes), (3, 60, 92));
    let run =
        || planner.build_top_k_stream(src, &opts, Some(Engine::Cpu), &CancellationToken::default());
    let cap = (plan.peak_host_bytes * 5).div_ceil(4);
    budget.set_limit(Host, Some(cap - 1))?;
    assert!(
        matches!(run(),Err(Error::BudgetExceeded{resource:Host,requested_bytes,..}) if requested_bytes==plan.peak_host_bytes)
    );
    assert!(matches!(
        planner.build_top_k_stream(src, &opts, Some(Engine::Gpu), &CancellationToken::default()),
        Err(Error::BackendUnsupported { .. })
    ));
    assert_eq!(calls.get(), 0);
    assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    budget.set_limit(Host, Some(cap))?;
    let result = run()?;
    assert_eq!(calls.get(), 3);
    assert_eq!(result.largest_tile_edges, 6);
    assert_eq!(result.checkpoint_hits, 0);
    check_scores(&result.graph)?;
    let usage = budget.usage(Host)?;
    assert_eq!(usage.peak_bytes, plan.peak_host_bytes);
    assert!(usage.reserved_bytes > 0 && usage.reserved_bytes < 4096);
    assert_eq!(usage.reserved_bytes, usage.resident_bytes);
    drop(result);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn interrupted_last_block_resumes_once_and_conflicting_destination_is_untouched() -> Result<()> {
    let dir = Temp::new("resume")?;
    let opts = dir.opts("out").with_work_dir(dir.0.join("jobs"));
    let budget = budget();
    let planner = ExecutionPlanner::new(Arc::clone(&budget));
    let cancel = CancellationToken::default();
    let calls = Cell::new(0);
    let read = |rows: &mut ScoredRows<'_>| {
        calls.set(calls.get() + 1);
        submit(rows)?;
        if calls.get() == 6 {
            cancel.cancel();
        }
        Ok(())
    };
    let source = TopKSource::Scores {
        num_nodes: 7,
        read: &read,
    };
    assert!(matches!(
        planner.build_top_k_stream(source, &opts, Some(Engine::Cpu), &cancel),
        Err(Error::Cancelled)
    ));
    assert_eq!(calls.get(), 6);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    assert!(!dir.0.join("out").exists());
    let stable = TopKSource::Scores {
        num_nodes: 7,
        read: &submit,
    };
    let token = CancellationToken::default();
    {
        let restored = planner.build_top_k_stream(stable, &opts, Some(Engine::Cpu), &token)?;
        assert_eq!(restored.checkpoint_hits, 2);
        check_scores(&restored.graph)?;
    }
    let occupied = dir.0.join("occupied");
    let conflict = dir.opts("occupied").with_work_dir(dir.0.join("other-jobs"));
    calls.set(0);
    let publish_race = |rows: &mut ScoredRows<'_>| {
        calls.set(calls.get() + 1);
        if calls.get() == 6 {
            fs::write(&occupied, b"existing user artifact")?;
        }
        submit(rows)
    };
    let competing = TopKSource::Scores {
        num_nodes: 7,
        read: &publish_race,
    };
    assert!(
        planner
            .build_top_k_stream(competing, &conflict, Some(Engine::Cpu), &token)
            .is_err()
    );
    assert_eq!(fs::read(&occupied)?, b"existing user artifact");
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    let recovery = conflict.with_out_dir(dir.0.join("recovered"));
    let restored = planner.build_top_k_stream(stable, &recovery, Some(Engine::Cpu), &token)?;
    assert_eq!(restored.checkpoint_hits, 3);
    check_scores(&restored.graph)?;
    // The second reader changes the candidate stream. None of the old rows may be reused.
    let new_read = |rows: &mut ScoredRows<'_>| {
        submit(rows)?;
        if rows.source_range().contains(&0) {
            rows.offer(0, 6, 1.)?;
        }
        Ok(())
    };
    let changed = planner.build_top_k_stream(
        TopKSource::Scores {
            num_nodes: 7,
            read: &new_read,
        },
        &recovery.with_out_dir(dir.0.join("changed")),
        Some(Engine::Cpu),
        &token,
    )?;
    assert_eq!(changed.checkpoint_hits, 0);
    assert_eq!(changed.graph.edge_weight(0, 6)?, Some(1.));
    check_scores(&restored.graph)?;
    Ok(())
}

#[test]
fn cosine_replays_bounded_file_blocks_and_matches_independent_f64_reference() -> Result<()> {
    let dir = Temp::new("vectors")?;
    let path = dir.0.join("input.f32");
    let vectors: [[f32; 2]; 8] = [
        [1., 0.],
        [0., 1.],
        [2., 0.],
        [0., 0.],
        [-1., 0.],
        [3., 4.],
        [4., 3.],
        [1., 0.],
    ];
    let data = vectors.as_flattened();
    fs::write(
        &path,
        data.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let calls = AtomicUsize::new(0);
    let read = |first: usize, buffer: &mut [f32]| -> Result<usize> {
        assert!(buffer.len() <= 6);
        calls.fetch_add(1, Relaxed);
        let mut file = fs::File::open(&path)?;
        file.seek(SeekFrom::Start((first * 8) as u64))?;
        for x in buffer.iter_mut() {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes)?;
            *x = f32::from_le_bytes(bytes);
        }
        Ok(buffer.len())
    };
    let opts = dir.opts("knn").with_work_dir(dir.0.join("jobs"));
    let source = TopKSource::Cosine {
        num_nodes: 8,
        dim: 2,
        read: &read,
    };
    let budget = budget();
    let planner = ExecutionPlanner::new(Arc::clone(&budget));
    let plan = planner.plan_top_k_stream(source, &opts, Some(Engine::Cpu))?;
    assert_eq!(calls.load(Relaxed), 0);
    assert_eq!((plan.input_slots, plan.input_bytes), (3, 81));
    let token = CancellationToken::default();
    let result = planner.build_top_k_stream(source, &opts, Some(Engine::Cpu), &token)?;
    assert_eq!(calls.load(Relaxed), 12);
    assert_eq!(result.local_heap_peak_bytes, Some(3 * (2 * 8 + 4)));
    assert_eq!(result.local_kernel_peak_bytes, Some(0));
    assert!(matches!(result.local_input_peak_bytes, Some(54..=81)));
    let disk = result
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("resident KNN".into()))?;
    let resident = tg::load_vectors(data, 2, None)?
        .build_cosine_knn_on(&BuildOpts::new(2, 0.1).with_tile_nodes(3), Engine::Cpu)?;
    let csr = resident.as_csr()?;
    for i in 0..3 {
        let block = disk.read_chunk(i)?;
        for u in block.start_node..block.start_node + block.num_nodes {
            let [a, b] = vectors[u].map(f64::from);
            let mut reference = Vec::new();
            for (v, row) in vectors.iter().enumerate() {
                let [c, d] = row.map(f64::from);
                let score = (a * c + b * d) / (a.hypot(b) * c.hypot(d));
                if u != v && score >= 0.1 {
                    reference.push((v as u32, score));
                }
            }
            reference.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            reference.truncate(2);
            reference.sort_by_key(|r| r.0);
            let (indices, weights) = block.neighbors_of_global(u);
            assert_eq!(indices.len(), reference.len());
            for (j, (v, value)) in reference.into_iter().enumerate() {
                assert_eq!(indices[j], v);
                assert!((weights[j] as f64 - value).abs() < 1e-6);
            }
            let slice = csr.indptr[u] as usize..csr.indptr[u + 1] as usize;
            assert_eq!(indices, &csr.indices[slice.clone()]);
            assert_eq!(weights, &csr.weights[slice]);
        }
    }
    let retry = planner.build_top_k_stream(
        source,
        &opts.with_out_dir(dir.0.join("retry")),
        Some(Engine::Cpu),
        &token,
    )?;
    assert_eq!(retry.checkpoint_hits, 3);
    assert_eq!(retry.local_input_peak_bytes, Some(0));
    assert_eq!(retry.local_heap_peak_bytes, Some(0));
    assert_eq!(retry.local_kernel_peak_bytes, None);
    assert_eq!(calls.load(Relaxed), 15);
    Ok(())
}

#[test]
fn changed_or_short_vector_blocks_and_bad_scores_never_publish() -> Result<()> {
    let dir = Temp::new("errors")?;
    let budget = budget();
    let planner = ExecutionPlanner::new(Arc::clone(&budget));
    let token = CancellationToken::default();
    let opts = dir.opts("failed");
    let calls = AtomicUsize::new(0);
    let mutate = |_: usize, out: &mut [f32]| {
        out.fill(calls.fetch_add(1, Relaxed) as f32);
        Ok(out.len())
    };
    for source in [
        TopKSource::Cosine {
            num_nodes: 4,
            dim: 2,
            read: &mutate,
        },
        TopKSource::Cosine {
            num_nodes: 4,
            dim: 2,
            read: &|_, _| Ok(1),
        },
        TopKSource::Scores {
            num_nodes: 4,
            read: &|r| r.offer(3, 0, 1.),
        },
        TopKSource::Scores {
            num_nodes: 4,
            read: &|r| r.offer(0, 4, 1.),
        },
        TopKSource::Scores {
            num_nodes: 4,
            read: &|r| r.offer(0, 1, f32::NAN),
        },
    ] {
        assert!(matches!(
            planner.build_top_k_stream(source, &opts, Some(Engine::Cpu), &token),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    }
    Ok(())
}

#[test]
fn sharded_jaccard_and_minhash_preserve_ids_across_unaligned_input_blocks() -> Result<()> {
    let dir = Temp::new("features")?;
    let names: Vec<_> = (0..67).map(|u| format!("user-{u}")).collect();
    let sets: Vec<Vec<String>> = (0..67usize)
        .map(|u| {
            if u == 66 {
                return Vec::new();
            }
            let mut row = vec!["hub".to_string()];
            for bit in 0..6 {
                if u.is_multiple_of(1 << bit) {
                    row.push(format!("b{bit}"));
                }
            }
            row.push(format!("g{}", u % 5));
            row
        })
        .collect();
    let mut text = String::from("id,features\n");
    for (name, values) in names.iter().zip(&sets) {
        text.push_str(&format!("{name},{}\n", values.join("|")));
    }
    let path = dir.0.join("features.csv");
    fs::write(&path, text)?;
    let data = tg::encode_features_slice(&names, &sets, false)?;
    let disk = tg::load_features_csv(
        &path,
        &tg::FeatureLoadOpts::new()
            .with_mode(tidegraph::LoadMode::Lazy)
            .with_header(true)
            .with_columns("id", "features")
            .with_item_sep('|')
            .with_weighted_idf(false)
            .with_tile_nodes(11)
            .with_cache_dir(dir.0.join("shards")),
    )?;
    assert_eq!(disk.num_nodes(), 67);
    let opts = BuildOpts::new(5, 0.05)
        .with_tile_nodes(17)
        .with_minhash_seed(57);
    for (name, mode, engine) in [
        ("simd", tg::SimilarityMode::Exact, Engine::CpuSimd),
        ("roaring", tg::SimilarityMode::Exact, Engine::CpuRoaring),
        ("minhash", tg::SimilarityMode::ApproxDoph, Engine::CpuSimd),
    ] {
        let full = match mode {
            tg::SimilarityMode::Exact => data.build_jaccard_on(&opts, engine.clone())?,
            tg::SimilarityMode::ApproxDoph => data.build_minhash_on(&opts, engine.clone())?,
        };
        let csr = full.as_csr()?;
        let local = opts
            .clone()
            .with_disk_scanned_output(true)
            .with_out_dir(dir.0.join(name))
            .with_work_dir(dir.0.join("resume"));
        let bounded = budget();
        let planner = ExecutionPlanner::new(Arc::clone(&bounded));
        let source = TopKSource::Features {
            features: &disk,
            mode,
        };
        let run = planner.build_top_k_stream(
            source,
            &local,
            Some(engine),
            &CancellationToken::default(),
        )?;
        assert_eq!(run.written_tiles, 4);
        assert_eq!(run.plan.input_slots, 3);
        assert_eq!(run.plan.peak_host_bytes, bounded.usage(Host)?.peak_bytes);
        let cat = run
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("missing feature catalog".into()))?;
        assert_eq!(cat.load_node_names()?.as_ref(), Some(&names));
        for block in 0..cat.num_chunks {
            let tile = cat.read_chunk(block)?;
            for u in tile.start_node..tile.start_node + tile.num_nodes {
                let (indices, weights) = tile.neighbors_of_global(u);
                let range = csr.indptr[u] as usize..csr.indptr[u + 1] as usize;
                assert_eq!(indices, &csr.indices[range.clone()]);
                assert_eq!(weights, &csr.weights[range]);
                if mode == tg::SimilarityMode::Exact {
                    let mut expected = Vec::new();
                    for (v, other) in sets.iter().enumerate() {
                        if v == u {
                            continue;
                        }
                        let inter = other.iter().filter(|x| sets[u].contains(x)).count();
                        let union = sets[u].len() + other.len() - inter;
                        let score = inter as f32 / union as f32;
                        if score >= 0.05 {
                            expected.push((v as u32, score));
                        }
                    }
                    expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    expected.truncate(5);
                    expected.sort_by_key(|r| r.0);
                    assert_eq!(indices.len(), expected.len());
                    for (i, (v, weight)) in expected.into_iter().enumerate() {
                        assert_eq!((indices[i], weights[i]), (v, weight));
                    }
                }
            }
        }
        drop(cat);
        drop(run);
        assert_eq!(bounded.usage(Host)?.reserved_bytes, 0);
    }
    Ok(())
}

#[test]
fn final_cancellation_discards_staged_graph_and_empty_disk_build_stays_lazy() -> Result<()> {
    let dir = Temp::new("finalize")?;
    let destination = dir.0.join("never-published");
    let mut writer = tg::StreamingGraphArWriter::new(&destination, 2, 2)?;
    let tile = tg::CsrGraph::new_tile(2, vec![0, 1, 2], vec![1, 0], vec![1., 1.])?;
    writer.write_tile(0, &tile)?;
    let cancel = CancellationToken::default();
    cancel.cancel();
    assert!(matches!(
        writer.finish_cancellable(true, &cancel),
        Err(Error::Cancelled)
    ));
    assert!(!destination.exists());
    assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    let opts = dir.opts("empty");
    let graph = tg::load_vectors(&[], 3, None)?.build_cosine_knn_on(&opts, Engine::Cpu)?;
    assert_eq!(graph.num_nodes(), 0);
    assert!(graph.as_disk_catalog_arc().is_some());
    Ok(())
}

#[test]
fn scratch_quota_covers_staging_and_checkpoints_before_reading() -> Result<()> {
    let dir = Temp::new("scratch")?;
    let quota = budget();
    let planner = ExecutionPlanner::new(Arc::clone(&quota));
    let opts = dir.opts("graph").with_work_dir(dir.0.join("resume"));
    let calls = Cell::new(0);
    let token = CancellationToken::default();
    let read = |rows: &mut ScoredRows<'_>| {
        calls.set(calls.get() + 1);
        assert!(quota.usage(Scratch(0))?.reserved_bytes > 0);
        submit(rows)
    };
    let src = TopKSource::Scores {
        num_nodes: 7,
        read: &read,
    };
    let plan = planner.plan_top_k_stream(src, &opts, Some(Engine::Cpu))?;
    assert!(plan.checkpoint_estimate_bytes > 0);
    let bytes = plan.scratch_bytes()?;
    assert!(bytes > plan.output_estimate_bytes);
    let run = || planner.build_top_k_stream(src, &opts, Some(Engine::Cpu), &token);
    for limit in [None, Some(plan.output_estimate_bytes), Some(bytes - 1)] {
        quota.set_limit(Scratch(0), limit)?;
        assert!(matches!(run(), Err(Error::BudgetExceeded {
            resource: Scratch(0), requested_bytes, ..
        }) if requested_bytes == bytes));
    }
    quota.set_limit(Scratch(0), Some(bytes))?;
    let other = quota.reserve(&[(Scratch(0), 1)])?;
    assert!(matches!(run(), Err(Error::BudgetExceeded {
        resource: Scratch(0), available_bytes: Some(n), ..
    }) if n == bytes-1));
    assert_eq!(calls.get(), 0);
    assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    assert_eq!(quota.usage(Host)?.peak_bytes, 0);
    assert_eq!(quota.usage(Scratch(0))?.reserved_bytes, 1);
    drop(other);
    let result = run()?;
    check_scores(&result.graph)?;
    assert_eq!(calls.get(), 6);
    let usage = quota.usage(Scratch(0))?;
    assert_eq!((usage.peak_bytes, usage.reserved_bytes), (bytes, 0));
    assert!(quota.usage(Host)?.resident_bytes > 0);
    Ok(())
}

#[test]
fn zipf_groups_keep_the_same_neighbors_across_chunk_boundaries() -> Result<()> {
    // Feature frequency falls as 128/rank. The first class produces a large
    // tie across many tiles. Singletons have no neighbors above threshold.
    const DIM: usize = 67;
    const K: usize = 7;
    const TILE: usize = 37;
    let dir = Temp::new("zipf")?;
    let mut groups = Vec::new();
    for rank in 1..=DIM {
        groups.extend(std::iter::repeat_n(rank - 1, 128 / rank));
    }
    let n = groups.len();
    let mut vectors = vec![0.; n * DIM];
    let mut csv = String::from("id,features\n");
    let mut labels = Vec::with_capacity(n);
    let mut sets = Vec::with_capacity(n);
    for (u, &g) in groups.iter().enumerate() {
        vectors[u * DIM + g] = 1.;
        labels.push(format!("node{u}"));
        sets.push(vec![format!("f{g}")]);
        csv.push_str(&format!("node{u},f{g}\n"));
    }
    let file = dir.0.join("zipf.csv");
    fs::write(&file, csv)?;
    let shards = tg::load_features_csv(
        &file,
        &tg::FeatureLoadOpts::new()
            .with_mode(tidegraph::LoadMode::Lazy)
            .with_header(true)
            .with_columns("id", "features")
            .with_weighted_idf(false)
            .with_tile_nodes(53)
            .with_cache_dir(dir.0.join("features")),
    )?;
    let features = tg::encode_features_slice(&labels, &sets, false)?;
    let resident = tg::load_vectors(&vectors, DIM, None)?;
    let options = BuildOpts::new(K, 0.5).with_tile_nodes(41);
    let read = |start: usize, buf: &mut [f32]| {
        assert!(buf.len() <= TILE * DIM);
        buf.copy_from_slice(&vectors[start * DIM..start * DIM + buf.len()]);
        Ok(buf.len())
    };
    let quota = budget();
    let planner = ExecutionPlanner::new(Arc::clone(&quota));
    let cases = [
        (
            "cosine",
            TopKSource::Cosine {
                num_nodes: n,
                dim: DIM,
                read: &read,
            },
            resident.build_cosine_knn_on(&options, Engine::Cpu)?,
        ),
        (
            "jaccard",
            TopKSource::Features {
                features: &shards,
                mode: tg::SimilarityMode::Exact,
            },
            features.build_jaccard_on(&options, Engine::Cpu)?,
        ),
    ];
    for (name, source, full) in cases {
        let opts = options
            .clone()
            .with_tile_nodes(TILE)
            .with_out_dir(dir.0.join(name))
            .with_disk_scanned_output(true);
        let result = planner.build_top_k_stream(
            source,
            &opts,
            Some(Engine::Cpu),
            &CancellationToken::default(),
        )?;
        assert_eq!(result.local_heap_peak_bytes, Some(result.plan.heap_bytes));
        assert!(
            result
                .local_input_peak_bytes
                .is_some_and(|v| v > 0 && v <= result.plan.input_bytes)
        );
        assert!(
            result
                .local_tile_peak_bytes
                .is_some_and(|v| v > 0 && v <= result.plan.tile_bytes)
        );
        if name == "cosine" {
            assert_eq!(result.local_kernel_peak_bytes, Some(0));
        } else {
            // Sorted one-feature groups also leave most postings lists empty.
            let bytes = (DIM + 1) * size_of::<usize>() + TILE * 4;
            assert!(
                result
                    .local_kernel_peak_bytes
                    .is_some_and(|v| v >= bytes + TILE * 8 && v <= result.plan.kernel_bytes)
            );
        }
        let disk = result
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("expected Zipf catalog".into()))?;
        let csr = full.as_csr()?;
        assert!(disk.directed && csr.directed);
        let mut expected = Vec::with_capacity(K);
        let mut visited = 0;
        for i in 0..disk.num_chunks {
            let tile = disk.read_chunk(i)?;
            for u in tile.start_node..tile.start_node + tile.num_nodes {
                assert_eq!(u, visited);
                expected.clear();
                expected.extend(
                    groups
                        .iter()
                        .enumerate()
                        .filter(|(v, g)| u != *v && groups[u] == **g)
                        .take(K)
                        .map(|(v, _)| v as u32),
                );
                let (indices, weights) = tile.neighbors_of_global(u);
                let span = csr.indptr[u] as usize..csr.indptr[u + 1] as usize;
                assert_eq!(indices, expected, "{name} row {u}");
                assert_eq!(indices, &csr.indices[span.clone()]);
                assert_eq!(weights, &csr.weights[span]);
                assert!(weights.iter().all(|&w| w == 1.));
                visited += 1;
            }
        }
        assert_eq!(visited, n);
    }
    assert_eq!(quota.usage(Host)?.reserved_bytes, 0);
    assert_eq!(quota.usage(Scratch(0))?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn full_heap_rejects_dominated_candidates_without_losing_duplicate_improvements() -> Result<()> {
    const N: usize = 53;
    let dir = Temp::new("duplicate-scores")?;
    let read = |block: &mut ScoredRows<'_>| {
        for u in block.source_range() {
            for round in 0..4 {
                for v in (0..N).rev() {
                    let weight = ((u * 31 + v * (round + 3) + round) % 13) as f32;
                    block.offer(u, v, weight)?;
                }
            }
        }
        Ok(())
    };
    let result = ExecutionPlanner::default().build_top_k_stream(
        TopKSource::Scores {
            num_nodes: N,
            read: &read,
        },
        &dir.opts("table"),
        Some(Engine::Cpu),
        &CancellationToken::default(),
    )?;
    let catalog = result
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("missing output".into()))?;
    let mut expected = Vec::with_capacity(N);
    for i in 0..catalog.num_chunks {
        let block = catalog.read_chunk(i)?;
        for u in block.start_node..block.start_node + block.num_nodes {
            expected.clear();
            for v in 0..N {
                if v == u {
                    continue;
                }
                let best = (0..4)
                    .map(|r| (u * 31 + v * (r + 3) + r) % 13)
                    .max()
                    .unwrap_or(0);
                expected.push((v as u32, best));
            }
            expected.sort_unstable_by_key(|&(v, w)| (std::cmp::Reverse(w), v));
            expected.truncate(2);
            expected.sort_unstable();
            let (indices, weights) = block.neighbors_of_global(u);
            assert_eq!(indices.len(), 2);
            for (j, &(v, w)) in expected.iter().enumerate() {
                assert_eq!((indices[j], weights[j]), (v, w as f32));
            }
        }
    }
    Ok(())
}
