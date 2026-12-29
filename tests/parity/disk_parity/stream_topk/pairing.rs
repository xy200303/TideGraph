use super::*;
use tg::NeighborPolicy::{Directed, Mutual, Union};

#[test]
fn pair_merge_uses_actual_ranges_with_tenfold_prediction_errors() -> Result<()> {
    let dir = Temp::new("pair-forecast")?;
    let n = 191;
    let k = 10;
    // Eight sources per bucket predict 160 records. A cycle has just 16.
    // The first eight hubs receive 8 * 190 choices on top of their 80.
    for (name, hubs, entries) in [("cycle", false, 16), ("hubs", true, 1600)] {
        let opts = BuildOpts::new(k, 0.)
            .with_neighbors(Union)
            .with_tile_nodes(8)
            .with_disk_scanned_output(true)
            .with_out_dir(dir.0.join(name));
        let budget = budget();
        let planner = ExecutionPlanner::new(budget.clone());
        let held = Cell::new(0);
        let read = |rows: &mut ScoredRows<'_>| {
            held.set(budget.usage(Host)?.reserved_bytes);
            for u in rows.source_range() {
                if hubs {
                    for v in (0..=k).filter(|v| *v != u).take(k) {
                        rows.offer(u, v, 1.)?;
                    }
                } else {
                    rows.offer(u, (u + 1) % n, 1.)?;
                }
            }
            Ok(())
        };
        let src = TopKSource::Scores {
            num_nodes: n,
            read: &read,
        };
        let plan = planner.plan_top_k_stream(src, &opts, Some(Engine::Cpu))?;
        assert_eq!(plan.pair_bucket_entries, 160);
        assert!(plan.scoring_host_bytes < plan.merge_host_bytes);
        if !hubs {
            // The forecast would reject this job before calling the reader.
            budget.set_limit(Host, Some(((plan.merge_host_bytes - 1) * 5).div_ceil(4)))?;
        }
        let run = planner.build_top_k_stream(
            src,
            &opts,
            Some(Engine::Cpu),
            &CancellationToken::default(),
        )?;
        assert_eq!(held.get(), plan.scoring_host_bytes);
        assert_eq!(run.plan.pair_bucket_entries, entries);
        assert_eq!(run.pair_bucket_peak_entries, entries);
        assert_eq!(run.plan.merge_host_bytes > plan.merge_host_bytes, hubs);
        assert_eq!(run.plan.peak_host_bytes, budget.usage(Host)?.peak_bytes);
        assert_eq!(run.plan.peak_host_bytes, run.plan.merge_host_bytes);
        eprintln!(
            "{name} scoring={} predicted={} merge={}",
            held.get(),
            plan.merge_host_bytes,
            run.plan.merge_host_bytes
        );
        let disk = run
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("missing GraphAr".into()))?;
        for i in 0..disk.num_chunks {
            let tile = disk.read_chunk(i)?;
            for u in tile.start_node..tile.start_node + tile.num_nodes {
                let expected = (0..n).filter(|&v| {
                    if hubs {
                        u != v && u.min(v) < k
                    } else {
                        v == (u + 1) % n || u == (v + 1) % n
                    }
                });
                let (ids, weights) = tile.neighbors_of_global(u);
                assert!(ids.iter().map(|&v| v as usize).eq(expected));
                assert!(weights.iter().all(|&w| w == 1.));
            }
        }
        drop(disk);
        drop(run);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    }
    Ok(())
}

#[test]
fn pairing_joins_choices_across_chunks_and_reuses_only_directed_checkpoints() -> Result<()> {
    let dir = Temp::new("pair-selection")?;
    let planner = ExecutionPlanner::new(budget());
    let edges = [
        (0, 1, -0.),
        (1, 0, 0.),
        (1, 2, -0.4),
        (2, 1, -0.5),
        (2, 4, 0.3),
        (4, 6, 0.9),
        (3, 4, 1.),
        (5, 4, 0.2),
    ];
    let read = |rows: &mut ScoredRows<'_>| {
        for (u, v, w) in edges {
            if rows.source_range().contains(&u) {
                rows.offer(u, v, w)?;
            }
        }
        Ok(())
    };
    let src = TopKSource::Scores {
        num_nodes: 7,
        read: &read,
    };
    for (policy, count) in [(Directed, 8), (Union, 6), (Mutual, 2)] {
        let opts = BuildOpts::new(2, -1.)
            .with_tile_nodes(2)
            .with_out_dir(dir.0.join(format!("{policy:?}")))
            .with_disk_scanned_output(true)
            .with_work_dir(dir.0.join("checkpoints"))
            .with_neighbors(policy);
        let run = planner.build_top_k_stream(
            src,
            &opts,
            Some(Engine::Cpu),
            &CancellationToken::default(),
        )?;
        assert_eq!(run.checkpoint_hits, if policy == Directed { 0 } else { 4 });
        assert_eq!(run.graph.logical_num_edges(), count);
        assert_eq!(run.graph.num_self_loops(), 0);
        let disk = run
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("missing catalog".into()))?;
        assert_eq!(disk.directed, policy == Directed);
        assert_eq!(
            disk.num_edges,
            if disk.directed { count } else { 2 * count }
        );
        for i in 0..disk.num_chunks {
            let tile = disk.read_chunk(i)?;
            for u in tile.start_node..tile.start_node + tile.num_nodes {
                let (ids, weights) = tile.neighbors_of_global(u);
                let expected: Vec<_> = (0..7)
                    .filter_map(|v| {
                        let score = |a, b| edges.iter().find(|e| (e.0, e.1) == (a, b)).map(|e| e.2);
                        let w = match (policy, score(u, v), score(v, u)) {
                            (Directed, x, _) => x,
                            (_, Some(x), Some(y)) => {
                                Some(if x.total_cmp(&y).is_lt() { y } else { x })
                            }
                            (Union, x, y) => x.or(y),
                            _ => None,
                        }?;
                        Some((v as u32, w.to_bits()))
                    })
                    .collect();
                assert!(
                    ids.iter()
                        .copied()
                        .zip(weights.iter().map(|w| w.to_bits()))
                        .eq(expected)
                );
            }
        }
    }
    Ok(())
}

#[test]
fn zipf_pairs_preserve_names_and_membership_for_all_local_builders() -> Result<()> {
    let dir = Temp::new("zipf-pairs")?;
    let groups: Vec<_> = (1..=33)
        .flat_map(|rank| std::iter::repeat_n(rank - 1, 48 / rank))
        .collect();
    let n = groups.len();
    let names: Vec<_> = (0..n).map(|u| format!("id-{u}")).collect();
    let sets: Vec<_> = groups.iter().map(|g| vec![format!("group-{g}")]).collect();
    let mut data = vec![0.; n * 33];
    for (u, &g) in groups.iter().enumerate() {
        data[u * 33 + g] = 1.;
    }
    let vectors = tg::load_vectors(&data, 33, Some(names.clone()))?;
    let features = tg::encode_features_slice(&names, &sets, false)?;
    let k = 4;
    let picks: Vec<Vec<_>> = groups
        .iter()
        .enumerate()
        .map(|(u, g)| {
            (0..n)
                .filter(|&v| v != u && groups[v] == *g)
                .take(k)
                .collect()
        })
        .collect();
    let build = |kind: &str, opts: &BuildOpts, engine: Engine| match kind {
        "cosine" => vectors.build_cosine_knn_on(opts, engine),
        "jaccard" => features.build_jaccard_on(opts, engine),
        _ => features.build_minhash_on(opts, engine),
    };
    for policy in [Union, Mutual] {
        let resident = BuildOpts::new(k, 0.9)
            .with_neighbors(policy)
            .with_tile_nodes(17);
        for kind in ["cosine", "jaccard", "minhash"] {
            let full = build(kind, &resident, Engine::Cpu)?;
            let disk_opts = resident
                .clone()
                .with_tile_nodes(13)
                .with_disk_scanned_output(true)
                .with_out_dir(dir.0.join(format!("{kind}-{policy:?}")));
            let disk = build(kind, &disk_opts, Engine::Cpu)?;
            let cat = disk
                .as_disk_catalog_arc()
                .ok_or_else(|| Error::Internal("missing catalog".into()))?;
            let csr = full.as_csr()?;
            assert!(!csr.directed && !cat.directed);
            assert_eq!(csr.node_names.as_ref(), Some(&names));
            assert_eq!(disk.load_node_names()?.as_ref(), Some(&names));
            let mut expected_entries = 0;
            for i in 0..cat.num_chunks {
                let tile = cat.read_chunk(i)?;
                for u in tile.start_node..tile.start_node + tile.num_nodes {
                    let expected: Vec<_> = (0..n)
                        .filter(|&v| {
                            let a = picks[u].contains(&v);
                            let b = picks[v].contains(&u);
                            if policy == Union { a || b } else { a && b }
                        })
                        .map(|v| v as u32)
                        .collect();
                    expected_entries += expected.len();
                    let span = csr.indptr[u] as usize..csr.indptr[u + 1] as usize;
                    let (ids, w) = tile.neighbors_of_global(u);
                    assert_eq!(ids, expected, "{kind} {policy:?} row {u}");
                    assert_eq!(csr.indices[span.clone()], expected);
                    assert_eq!(w, &csr.weights[span]);
                }
            }
            assert_eq!(full.logical_num_edges() * 2, expected_entries);
            assert_eq!(disk.logical_num_edges() * 2, expected_entries);
            if !cfg!(feature = "gpu") {
                assert!(matches!(
                    build(kind, &resident, Engine::Gpu),
                    Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn hub_is_read_only_after_increasing_the_merge_reservation() -> Result<()> {
    let dir = Temp::new("pair-hub")?;
    let opts = BuildOpts::new(1, 0.)
        .with_tile_nodes(8)
        .with_neighbors(Union)
        .with_out_dir(dir.0.join("out"))
        .with_disk_scanned_output(true);
    let budget = budget();
    let planner = ExecutionPlanner::new(budget.clone());
    let reads = Cell::new(0);
    let read = |rows: &mut ScoredRows<'_>| {
        reads.set(reads.get() + 1);
        for u in rows.source_range() {
            rows.offer(u, usize::from(u == 0), 1.)?;
        }
        Ok(())
    };
    let n = 257;
    let src = TopKSource::Scores {
        num_nodes: n,
        read: &read,
    };
    let plan = planner.plan_top_k_stream(src, &opts, Some(Engine::Cpu))?;
    let run =
        || planner.build_top_k_stream(src, &opts, Some(Engine::Cpu), &CancellationToken::default());
    assert_eq!(plan.pair_bucket_entries, 16);
    assert_eq!(plan.pair_scratch_bytes, n * 24 + plan.tiles * 8192);
    budget.set_limit(Scratch(0), Some(plan.scratch_bytes()? - 1))?;
    assert!(matches!(
        run(),
        Err(Error::BudgetExceeded {
            resource: Scratch(0),
            ..
        })
    ));
    assert_eq!(reads.get(), 0);
    budget.set_limit(Scratch(0), Some(128 << 20))?;
    budget.set_limit(Host, Some((plan.peak_host_bytes * 5).div_ceil(4)))?;
    assert!(matches!(
        run(),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(reads.get(), plan.tiles);
    assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    budget.set_limit(Host, Some(128 << 20))?;
    let result = run()?;
    assert_eq!(result.pair_bucket_peak_entries, n + 8);
    assert_eq!(result.plan.pair_bucket_entries, n + 8);
    assert!(result.plan.peak_host_bytes > plan.peak_host_bytes);
    assert_eq!(budget.usage(Host)?.peak_bytes, result.plan.peak_host_bytes);
    let disk = result
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("missing catalog".into()))?;
    assert_eq!(disk.read_chunk(0)?.neighbors_of_global(0).0.len(), n - 1);
    assert_eq!(disk.num_edges, 2 * (n - 1));
    assert!(!dir.0.join("out/pairs").exists());
    Ok(())
}

#[test]
fn skewed_reverse_runs_share_scratch_and_stream_a_hub_across_row_groups() -> Result<()> {
    // Every vertex picks the first K other IDs. Only the initial K+1
    // vertices reciprocate. The largest reverse bucket spans ten runs.
    let n = 32_801usize;
    let k = 9usize;
    let tile_nodes = 1024usize;
    let dir = Temp::new("pair-runs")?;
    let read = |rows: &mut ScoredRows<'_>| {
        for u in rows.source_range() {
            let end = if u <= k { k + 1 } else { k };
            for v in 0..end {
                if u != v {
                    rows.offer(u, v, if u < v { 0.75 } else { 0.5 })?;
                }
            }
        }
        Ok(())
    };
    let src = TopKSource::Scores {
        num_nodes: n,
        read: &read,
    };
    for (name, policy) in [("union", Union), ("mutual", Mutual)] {
        let opts = BuildOpts::new(k, 0.)
            .with_tile_nodes(tile_nodes)
            .with_neighbors(policy)
            .with_out_dir(dir.0.join(name))
            .with_disk_scanned_output(true);
        let budget = budget();
        let planner = ExecutionPlanner::new(budget.clone());
        let plan = planner.plan_top_k_stream(src, &opts, Some(Engine::Cpu))?;
        let run = || {
            planner.build_top_k_stream(src, &opts, Some(Engine::Cpu), &CancellationToken::default())
        };
        let initial = plan.scratch_bytes()?;
        let spill = n * k * 12 + 4096;
        let host = plan.peak_host_bytes + (3 << 20);
        budget.set_limit(Host, Some((host * 5).div_ceil(4)))?;
        if policy == Union {
            budget.set_limit(Scratch(0), Some(initial + spill - 1))?;
            assert!(matches!(
                run(),
                Err(Error::BudgetExceeded {
                    resource: Scratch(0),
                    ..
                })
            ));
            assert!(!dir.0.join(name).exists());
            assert_eq!(fs::read_dir(&dir.0)?.count(), 0);
            assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
            assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
        }
        budget.set_limit(Scratch(0), Some(initial + spill))?;
        let result = run()?;
        assert_eq!(result.pair_bucket_peak_entries, (n + tile_nodes) * k);
        assert_eq!(result.plan.pair_sort_bytes, spill);
        assert_eq!(result.plan.scratch_bytes()?, initial + spill);
        assert!(result.plan.peak_host_bytes <= host);
        assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
        assert!(!dir.0.join(name).join("pairs").exists());
        let disk = result
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("missing catalog".into()))?;
        let expected = if policy == Union {
            k * (2 * n - k - 1)
        } else {
            k * (k + 1)
        };
        assert_eq!(disk.num_edges, expected);
        assert_eq!(result.graph.logical_num_edges(), expected / 2);
        eprintln!(
            "{name} entries={} peak_host_bytes={} pair_sort_bytes={} output={expected}",
            result.pair_bucket_peak_entries,
            result.plan.peak_host_bytes,
            result.plan.pair_sort_bytes
        );
        for idx in 0..disk.num_chunks {
            let tile = disk.read_chunk(idx)?;
            for u in tile.start_node..tile.start_node + tile.num_nodes {
                let (indices, weights) = tile.neighbors_of_global(u);
                let end = match policy {
                    Union if u < k => n,
                    Union => k,
                    _ if u <= k => k + 1,
                    _ => 0,
                };
                assert_eq!(indices.len(), end - usize::from(u < end));
                assert_eq!(weights.len(), indices.len());
                for (i, (&v, &w)) in indices.iter().zip(weights).enumerate() {
                    assert_eq!(v as usize, i + usize::from(i >= u));
                    assert_eq!(w, if u.max(v as usize) <= k { 0.75 } else { 0.5 });
                }
            }
        }
    }
    Ok(())
}
