use tidegraph::{CsrGraph, Error, Graph, Resource::Host, ResourceBudget, Result};

#[test]
fn coo_owns_exactly_two_rows_and_preserves_csr_order() -> Result<()> {
    let csr = CsrGraph::from_temporal_edges(
        Some(5),
        &[(2, 1, 3., 30), (0, 1, 1., 10), (1, 3, 2., 20)],
        true,
    )?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("coo", [(Host, ((base + 47) * 5).div_ceil(4))]);
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let csr = graph.as_csr()?;
    assert!(matches!(
        csr.edge_index_i64(),
        Err(Error::BudgetExceeded {
            requested_bytes: 48,
            ..
        })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    budget.set_limit(Host, Some(((base + 48) * 5).div_ceil(4)))?;
    let index = csr.edge_index_i64()?;
    assert_eq!(budget.usage(Host)?.peak_bytes, base + 48);
    assert_eq!(csr.weights, [1., 2., 3.]);
    assert_eq!(csr.timestamps_ms.as_deref(), Some([10, 20, 30].as_slice()));
    drop(graph);
    assert_eq!(budget.usage(Host)?.resident_bytes, 48);
    assert_eq!(index, [0, 1, 2, 1, 3, 1]);
    drop(index);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn coo_rejects_invalid_rows_and_nonlocal_endpoints() -> Result<()> {
    let mut csr = CsrGraph::from_edges(Some(4), &[(0, 1, 1.), (1, 1, 2.)], false)?;
    let n = csr.num_edges();
    let coo = csr.edge_index_i64()?;
    assert_eq!(coo.len(), 2 * n);
    assert_eq!(&coo[n..], &[1, 0, 1]);
    csr.indptr[1] = -1;
    assert!(csr.edge_index_i64().is_err());
    assert!(
        CsrGraph::new_tile(1, vec![0, 1], vec![2], vec![1.])?
            .edge_index_i64()
            .is_err()
    );
    assert!(
        CsrGraph::from_edges(Some(3), &[], true)?
            .edge_index_i64()?
            .is_empty()
    );
    Ok(())
}

use tidegraph::{CatalogSource, ExecutionWork, NeighborBatch, SampleDirection, SampleOptions};

fn temporal() -> Result<Graph> {
    Ok(Graph::from_csr(CsrGraph::from_temporal_edges(
        Some(5),
        &[(0, 1, 1., 10), (2, 1, 3., 30), (1, 3, 2., 10)],
        true,
    )?))
}

#[test]
fn batch_diagnostics_report_column_sizes_without_sample_values() -> Result<()> {
    let graph = Graph::from_csr(CsrGraph::from_temporal_edges(
        Some(2),
        &[(0, 1, 8_765_421., 1_700_987_654_321)],
        true,
    )?);
    let sampler = graph.neighbor_sampler(SampleOptions::default())?;
    let batch = sampler.sample(&[1])?;
    assert_eq!(batch.weights, [8_765_421.]);
    assert_eq!(
        batch.timestamps_ms.as_deref(),
        Some([1_700_987_654_321].as_slice())
    );
    assert_eq!(batch.payload_bytes(), (2 + 1 + 2 + 2 + 1) * 8 + 4);
    let diagnostic = format!("{batch:?}");
    assert!(diagnostic.contains("payload_bytes: 68"));
    for private in ["8765421", "1700987654321"] {
        assert!(!diagnostic.contains(private));
    }
    Ok(())
}

fn check_temporal(graph: &Graph) -> Result<()> {
    let options = SampleOptions {
        cutoff_ms: Some(20),
        ..Default::default()
    };
    let sampler = graph.neighbor_sampler(options.clone())?;
    let batch = sampler.sample(&[1, 4])?;
    assert!(batch.matches_graph(graph)?);
    assert!(!batch.matches_graph(&temporal()?)?);
    assert_eq!(batch.node_ids, [0, 1, 4]);
    assert_eq!(batch.seed_positions, [1, 2]);
    assert_eq!(batch.hop_indptr, [0, 1]);
    assert_eq!(batch.edge_index, [0, 1]);
    assert_eq!(batch.weights, [1.]);
    assert_eq!(batch.timestamps_ms.as_deref(), Some([10].as_slice()));
    // Hide the reverse of 0->1. The other predecessor is after the cutoff.
    let hidden = sampler.excluding_edges(&[(1, 0)], true)?.sample(&[1])?;
    assert!(hidden.edge_index.is_empty());
    assert_eq!(hidden.node_ids, [1]);
    compare(
        &batch,
        &sampler.excluding_edges(&[(1, 0)], false)?.sample(&[1, 4])?,
    );
    let empty = sampler.sample(&[4, 4])?;
    assert_eq!(empty.node_ids, [4]);
    assert_eq!(empty.seed_positions, [0, 0]);
    assert!(empty.edge_index.is_empty());
    let out = graph
        .neighbor_sampler(SampleOptions {
            direction: SampleDirection::Outgoing,
            fanouts: vec![None, None],
            cutoff_ms: Some(10),
            ..Default::default()
        })?
        .sample(&[0, 4, 0])?;
    assert_eq!(out.node_ids, [0, 1, 3, 4]);
    assert_eq!(out.seed_positions, [0, 3, 0]);
    assert_eq!(out.edge_index, [0, 1, 1, 2]);
    assert_eq!(out.hop_indptr, [0, 1, 2]);
    assert_eq!(out.weights, [1., 2.]);
    assert!(sampler.sample(&[]).is_err());
    assert!(sampler.sample(&[5]).is_err());
    options.cancellation.cancel();
    assert!(matches!(sampler.sample(&[0]), Err(Error::Cancelled)));
    Ok(())
}

#[test]
fn temporal_seeds_and_snapshot_identity() -> Result<()> {
    let mut graph = temporal()?;
    check_temporal(&graph)?;
    assert!(graph.as_csr()?.cached_incoming_csc().is_none());
    let _pinned = graph.as_csr()?.incoming_csc()?;
    check_temporal(&graph)?;
    let sampler = graph.neighbor_sampler(SampleOptions::default())?;
    graph.remove_edges(&[(0, 1)])?;
    assert!(graph.neighbor_sampler(SampleOptions::default()).is_err());
    graph.compact()?;
    let batch = sampler.sample(&[1])?;
    assert_eq!(batch.weights, [1., 3.]);
    assert!(!batch.matches_graph(&graph)?);
    Ok(())
}

fn compare(a: &NeighborBatch, b: &NeighborBatch) {
    assert_eq!(a.node_ids, b.node_ids);
    assert_eq!(a.seed_positions, b.seed_positions);
    assert_eq!(a.hop_indptr, b.hop_indptr);
    assert_eq!(a.edge_index, b.edge_index);
    assert_eq!(a.weights, b.weights);
    assert_eq!(a.timestamps_ms.as_deref(), b.timestamps_ms.as_deref());
}

pub(super) fn sample_files(root: &std::path::Path) -> Result<()> {
    let ipc = root.join("sample_time");
    let ar = root.join("sample_ar");
    let graph = temporal()?;
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&ar, 2)?;
    for source in [
        CatalogSource::GraphAr { root_dir: &ar },
        CatalogSource::Ipc {
            prefix: &ipc,
            chunk_nodes: 1,
        },
    ] {
        let mounted = Graph::from_catalog(source.open()?);
        check_temporal(&mounted)?;
        early_stop(&mounted)?;
    }
    let static_graph = static_hub()?;
    let training = training_hub()?;
    let prefix = root.join("partition_hub");
    static_graph.export_ipc(&prefix)?;
    for chunk_nodes in [17, 128] {
        let mounted = Graph::from_catalog(
            CatalogSource::Ipc {
                prefix: &prefix,
                chunk_nodes,
            }
            .open()?,
        );
        for direction in [SampleDirection::Incoming, SampleDirection::Outgoing] {
            for replacement in [false, true] {
                let options = range_options(direction, replacement);
                let partitioned = tidegraph::RangePartitioner.neighbor_sampler(
                    &static_graph,
                    7,
                    options.clone(),
                )?;
                let seeds = [514, 0, 1, 0, 501, 260];
                let disk = mounted.neighbor_sampler(options.clone())?;
                compare(&disk.sample(&seeds)?, &partitioned.sample(&seeds)?);
                let expected = training.neighbor_sampler(options)?.sample(&seeds)?;
                for source in [disk, partitioned] {
                    let held = source
                        .excluding_edges(&[(501, 1)], false)?
                        .excluding_edges(&[(1, 0), (260, 0), (0, 0)], true)?;
                    compare(&expected, &held.sample(&seeds)?);
                }
            }
        }
    }
    let mut edges: Vec<_> = (1..513).map(|v| (v, 0, v as f32, i64::from(v))).collect();
    edges.extend((2..513).map(|v| (v, v & (v - 1), 1., 1)));
    let graph = Graph::from_csr(CsrGraph::from_temporal_edges(Some(514), &edges, true)?);
    let ipc = root.join("sample_hub");
    let ar = root.join("sample_hub_ar");
    graph.export_ipc(&ipc)?;
    graph.export_graphar(&ar, 128)?;
    for replacement in [false, true] {
        let opts = SampleOptions {
            fanouts: vec![Some(11), Some(2)],
            replacement,
            random_seed: 37,
            cutoff_ms: Some(70),
            ..Default::default()
        };
        let reference = graph.neighbor_sampler(opts.clone())?.sample(&[0, 513, 0])?;
        assert_eq!(reference.hop_indptr[1], 11);
        assert_eq!(reference.seed_positions[0], reference.seed_positions[2]);
        let _csc = graph.as_csr()?.incoming_csc()?;
        compare(
            &reference,
            &graph.neighbor_sampler(opts.clone())?.sample(&[0, 513, 0])?,
        );
        for source in [
            CatalogSource::GraphAr { root_dir: &ar },
            CatalogSource::Ipc {
                prefix: &ipc,
                chunk_nodes: 16,
            },
            CatalogSource::Ipc {
                prefix: &ipc,
                chunk_nodes: 147,
            },
        ] {
            let disk = Graph::from_catalog(source.open()?);
            let sampler = disk.neighbor_sampler(opts.clone())?;
            let batch = sampler.sample(&[0, 513, 0])?;
            compare(&reference, &batch);
            assert!(batch.chunk_reads > 0);
            let outgoing = disk.neighbor_sampler(SampleOptions {
                direction: SampleDirection::Outgoing,
                ..Default::default()
            })?;
            let first = outgoing.sample(&[3, 2, 3])?;
            assert_eq!(first.chunk_reads, 2, "one shared source block, two passes");
        }
    }
    Ok(())
}

#[test]
fn quota_split_and_repeated_draws() -> Result<()> {
    let csr = CsrGraph::from_edges(Some(9), &[(0, 1, 9.), (2, 3, 11.)], true)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("sample", [(Host, 1 << 20)]);
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    assert!(
        graph
            .neighbor_sampler(SampleOptions {
                cutoff_ms: Some(0),
                ..Default::default()
            })
            .is_err()
    );
    let mut opts = SampleOptions {
        replacement: true,
        fanouts: vec![Some(4)],
        ..Default::default()
    };
    let batch = graph.neighbor_sampler(opts.clone())?.sample(&[1])?;
    assert_eq!(batch.weights, [9.; 4]);
    assert!(batch.timestamps_ms.is_none());
    opts.max_bytes = batch.peak_bytes;
    drop(batch);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    let sampler = graph.neighbor_sampler(opts.clone())?;
    assert!(matches!(
        sampler.sample(&[1, 3]),
        Err(Error::BudgetExceeded { .. })
    ));
    let first = sampler.sample_prefix(&[1, 3])?;
    assert_eq!(first.seed_positions, [1]);
    assert_eq!(first.weights, [9.; 4]);
    assert_eq!(
        budget.usage(Host)?.resident_bytes,
        base + 8 * (2 + 1 + 2 + 8) + 4 * 4
    );
    drop(first);
    opts.max_bytes -= 1;
    assert!(matches!(
        graph.neighbor_sampler(opts)?.sample_prefix(&[1]),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    let all = graph
        .neighbor_sampler(SampleOptions {
            fanouts: vec![Some(9)],
            ..Default::default()
        })?
        .sample(&[1, 3])?;
    assert_eq!(all.weights, [9., 11.]);
    Ok(())
}

#[test]
fn node_tables_bind_names_versions_and_time_before_sampling() -> Result<()> {
    use tidegraph::{NodeKeys, TableVersion, TrainingTables, TrainingVersions};
    let graph = Graph::from_csr(
        CsrGraph::from_temporal_edges(Some(3), &[(0, 1, 1., 1), (2, 1, 3., 3)], true)?
            .with_node_names(Some(["A", "B", "C"].map(String::from).to_vec()))?,
    );
    let version = |revision| TableVersion {
        revision,
        through_ms: Some(10),
    };
    let versions = TrainingVersions {
        features: version(11),
        labels: version(12),
        split: version(13),
    };
    let features = [3., 30., 1., 10., 2., 20.];
    let tables = TrainingTables {
        features: graph.bind_node_table(
            NodeKeys::Names(&["C", "A", "B"]),
            &features,
            2,
            versions.features,
        )?,
        labels: graph.bind_node_table(
            NodeKeys::Names(&["B", "C", "A"]),
            &[200, 300, 100],
            1,
            versions.labels,
        )?,
        split: graph.bind_node_table(
            NodeKeys::Global(&[2, 1, 0]),
            &[0, 2, 1],
            1,
            versions.split,
        )?,
    };
    let options = SampleOptions {
        cutoff_ms: Some(10),
        ..Default::default()
    };
    let sampler = graph.neighbor_sampler(options.clone())?;
    let b = sampler.training_prefix(&[1, 1], &tables, versions)?;
    assert_eq!(b.node_ids, [0, 1, 2]);
    assert_eq!(b.seed_positions, [1, 1]);
    let rows = b
        .rows
        .as_ref()
        .ok_or_else(|| Error::Internal("missing training data".into()))?;
    assert_eq!(rows.versions, versions);
    assert_eq!(rows.feature_width, 2);
    assert_eq!(rows.features, [1., 10., 2., 20., 3., 30.]);
    assert_eq!(rows.labels, [100, 200, 300]);
    assert_eq!(rows.split, [1, 2, 0]);
    let train = sampler.excluding_edges(&[(1, 2)], true)?;
    let subset = train.training_prefix(&[1], &tables, versions)?;
    assert_eq!(subset.node_ids, [0, 1]);
    assert_eq!(subset.weights, [1.]);
    let subset_rows = subset
        .rows
        .as_ref()
        .ok_or_else(|| Error::Internal("missing filtered training data".into()))?;
    assert_eq!(subset_rows.features, [1., 10., 2., 20.]);
    assert_eq!(subset_rows.labels, [100, 200]);
    // A matching revision alone is insufficient for a derived feature.
    for through_ms in [Some(11), None] {
        let derived = TrainingVersions {
            features: TableVersion {
                through_ms,
                ..versions.features
            },
            ..versions
        };
        let future = TrainingTables {
            features: graph.bind_node_table(
                NodeKeys::Names(&["C", "A", "B"]),
                &features,
                2,
                derived.features,
            )?,
            labels: graph.bind_node_table(
                NodeKeys::Global(&[0, 1, 2]),
                &[100, 200, 300],
                1,
                versions.labels,
            )?,
            split: graph.bind_node_table(
                NodeKeys::Global(&[0, 1, 2]),
                &[1, 2, 0],
                1,
                versions.split,
            )?,
        };
        assert!(matches!(train.training_prefix(&[1], &future, derived),
            Err(Error::InvalidArgument(message)) if message.contains("cutoff")));
    }
    let mismatch = TrainingVersions {
        labels: version(14),
        ..versions
    };
    assert!(sampler.training_prefix(&[1], &tables, mismatch).is_err());
    let other = temporal()?.neighbor_sampler(options.clone())?;
    assert!(other.training_prefix(&[1], &tables, versions).is_err());
    let earlier = graph.neighbor_sampler(SampleOptions {
        cutoff_ms: Some(9),
        ..options.clone()
    })?;
    assert!(earlier.training_prefix(&[1], &tables, versions).is_err());
    for keys in [["A", "A", "C"], ["A", "B", "D"]] {
        assert!(
            graph
                .bind_node_table(NodeKeys::Names(&keys), &features, 2, versions.features)
                .is_err()
        );
    }
    assert!(
        graph
            .bind_node_table(
                NodeKeys::Global(&[0, 2, 1]),
                &features,
                3,
                versions.features
            )
            .is_err()
    );
    assert!(
        graph
            .bind_node_table(
                NodeKeys::Global(&[0, 2, 2]),
                &features,
                2,
                versions.features
            )
            .is_err()
    );
    assert!(
        graph
            .bind_node_table(NodeKeys::Global(&[0, 2]), &features, 2, versions.features)
            .is_err()
    );
    let plain = sampler.sample(&[1])?;
    let limited = graph.neighbor_sampler(SampleOptions {
        max_bytes: plain.peak_bytes,
        ..options
    })?;
    assert!(matches!(
        limited.training_prefix(&[1], &tables, versions),
        Err(Error::BudgetExceeded { .. })
    ));
    Ok(())
}

#[test]
fn a_live_sampler_does_not_pin_idle_csc_or_change_parallel_edges() -> Result<()> {
    let csr = CsrGraph::from_temporal_edges(
        Some(4),
        &[(0, 2, 1., 10), (0, 2, 2., 20), (1, 2, 3., 30)],
        true,
    )?;
    let bytes = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("sampling-csc", [(Host, 1 << 20)]);
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, bytes)])?)?);
    let _ = graph.as_csr()?.incoming_csc()?;
    let sampler = graph.neighbor_sampler(SampleOptions {
        cutoff_ms: Some(20),
        ..Default::default()
    })?;
    let a = sampler.sample(&[2])?;
    assert_eq!(a.weights, [1., 2.]);
    assert_eq!(a.timestamps_ms.as_deref(), Some([10, 20].as_slice()));
    assert!(budget.release_idle_csc(usize::MAX)? > 0);
    assert!(graph.as_csr()?.cached_incoming_csc().is_none());
    compare(&a, &sampler.sample(&[2])?);
    assert!(graph.as_csr()?.cached_incoming_csc().is_none());
    Ok(())
}

#[test]
fn full_layout_counters_distinguish_reuse_from_conversion() -> Result<()> {
    let graph = temporal()?;
    let csr = graph.as_csr()?;
    let before = ExecutionWork::current();
    let _coo = csr.edge_index_i64()?;
    let _reverse = csr.transpose()?;
    let _index = csr.incoming_csc()?;
    let _warm = csr.incoming_csc()?;
    let work = before.since();
    assert_eq!(work.full_coo_exports, 1);
    assert_eq!(work.full_transposes, 1);
    assert_eq!(work.full_csc_builds, 1);
    Ok(())
}

// Invoked by disk_execution_without_implicit_csr in a dedicated process.
fn early_stop(graph: &Graph) -> Result<()> {
    let catalog = graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("expected lazy graph".into()))?;
    let budget = catalog.resource_budget();
    let base = budget.usage(Host)?.reserved_bytes;
    let before = ExecutionWork::current();
    for direction in [SampleDirection::Incoming, SampleDirection::Outgoing] {
        let sampler = graph.neighbor_sampler(SampleOptions {
            direction,
            cutoff_ms: Some(20),
            ..Default::default()
        })?;
        let reference = sampler.sample(&[1, 4, 1])?;
        let seeds = [1, 4, 1].repeat(12);
        let seed_bytes = seeds.capacity() * size_of::<u32>();
        let limit = seed_bytes + reference.peak_bytes + reference.payload_bytes();
        let mut stream = sampler.prefetch(seeds, 3, 2, limit)?;
        for _ in 0..3 {
            let batch = stream
                .next()
                .transpose()?
                .ok_or_else(|| Error::Internal("short stream".into()))?;
            compare(&reference, &batch);
            assert!(batch.chunk_reads > 0);
            assert!(batch.matches_graph(graph)?);
        }
        let stats = stream.close()?;
        assert_eq!(stats.delivered_batches, 3);
        assert!((3..=5).contains(&stats.produced_batches));
        assert_eq!(stats.peak_pending_batches, 2);
        assert_eq!(stats.peak_inflight_bytes, limit);
        assert!(stats.chunk_reads >= 3 * reference.chunk_reads);
        assert_eq!(stats.work, ExecutionWork::default());
        assert!(stream.next().is_none());
        assert_eq!(stats, stream.close()?);
        assert_eq!(
            budget.usage(Host)?.reserved_bytes,
            base + reference.payload_bytes()
        );
        compare(&reference, &sampler.sample(&[1, 4, 1])?);
    }
    assert_eq!(before.since(), ExecutionWork::default());
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}

#[test]
fn prefetch_respects_byte_limit_on_splits_and_cancels_only_its_reader() -> Result<()> {
    let csr = CsrGraph::from_edges(Some(4), &[(0, 1, 1.), (2, 3, 3.)], true)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("prefetch", [(Host, 1 << 20)]);
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let options = SampleOptions {
        replacement: true,
        fanouts: vec![Some(7)],
        ..Default::default()
    };
    let sampler = graph.neighbor_sampler(options.clone())?;
    let one = sampler.sample(&[1])?.peak_bytes;
    let limit = 4 * size_of::<u32>() + one;
    assert!(sampler.prefetch(vec![1], 0, 2, limit).is_err());
    assert!(sampler.prefetch(vec![1], 1, 0, limit).is_err());
    assert!(sampler.prefetch(vec![1, 5], 1, 1, limit).is_err());
    let mut oversized = Vec::with_capacity(limit);
    oversized.push(1);
    assert!(matches!(
        sampler.prefetch(oversized, 1, 1, limit),
        Err(Error::BudgetExceeded { .. })
    ));
    let mut stream = sampler.prefetch(vec![1, 3, 1, 3], 4, 3, limit)?;
    for expected in [1., 3., 1., 3.] {
        let batch = stream
            .next()
            .transpose()?
            .ok_or_else(|| Error::Internal("short stream".into()))?;
        assert_eq!(batch.weights, [expected; 7]);
        assert_eq!(batch.seed_positions.len(), 1);
    }
    assert!(stream.next().is_none());
    let stats = stream.close()?;
    assert_eq!(stats.peak_inflight_bytes, limit);
    assert_eq!(stats.peak_pending_batches, 1);
    assert_eq!(stats.delivered_batches, 4);
    let mut failed = sampler.prefetch(vec![1, 3, 1, 3], 4, 3, limit - 1)?;
    assert!(matches!(
        failed.next(),
        Some(Err(Error::BudgetExceeded { .. }))
    ));
    assert!(failed.next().is_none());
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    let mut keep = sampler.prefetch(vec![1; 32], 1, 2, 8192)?;
    let mut abandoned = sampler.prefetch(vec![3; 32], 1, 1, 8192)?;
    let batch = abandoned
        .next()
        .transpose()?
        .ok_or_else(|| Error::Internal("short stream".into()))?;
    drop(abandoned);
    assert_eq!(batch.weights, [3.; 7]);
    assert!(matches!(keep.next(), Some(Ok(_))));
    options.cancellation.cancel();
    assert!(matches!(keep.next(), Some(Err(Error::Cancelled))));
    assert!(keep.next().is_none());
    assert_eq!(
        budget.usage(Host)?.reserved_bytes,
        base + batch.payload_bytes()
    );
    drop(batch);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}

fn static_hub() -> Result<Graph> {
    hub_with_edges(true)
}

fn training_hub() -> Result<Graph> {
    hub_with_edges(false)
}

fn hub_with_edges(include_held_out: bool) -> Result<Graph> {
    let mut edges = Vec::new();
    for v in 1..514 {
        edges.push((v, 0, v as f32));
        edges.push((0, v, -(v as f32)));
        edges.push((v, v & (v - 1), v as f32 + 0.5));
    }
    if include_held_out {
        edges.extend([(0, 0, 0.), (501, 1, 19.), (501, 1, 21.)]);
    } else {
        edges.retain(|&(u, v, _)| !matches!((u, v), (0, 1) | (1, 0) | (260, 0) | (0, 260)));
    }
    Ok(Graph::from_csr(CsrGraph::from_edges(
        Some(515),
        &edges,
        true,
    )?))
}

#[test]
fn held_out_links_are_invisible_before_counting_and_drawing() -> Result<()> {
    let graph = static_hub()?;
    let reference = training_hub()?;
    let seeds = [514, 0, 1, 0, 501, 260];
    for direction in [SampleDirection::Outgoing, SampleDirection::Incoming] {
        for fanouts in [vec![None, None], vec![Some(13), Some(3)]] {
            for replacement in [true, false] {
                let opts = SampleOptions {
                    fanouts: fanouts.clone(),
                    ..range_options(direction, replacement)
                };
                let expected = reference.neighbor_sampler(opts.clone())?.sample(&seeds)?;
                let sampler = graph
                    .neighbor_sampler(opts.clone())?
                    .excluding_edges(&[(501, 1), (501, 1)], false)?
                    .excluding_edges(&[(1, 0), (260, 0), (0, 0)], true)?;
                compare(&expected, &sampler.sample(&seeds)?);
                let partitioned = tidegraph::RangePartitioner
                    .neighbor_sampler(&graph, 7, opts)?
                    .excluding_edges(&[(501, 1)], false)?
                    .excluding_edges(&[(1, 0), (260, 0), (0, 0)], true)?;
                compare(&expected, &partitioned.sample(&seeds)?);
            }
        }
    }
    Ok(())
}

#[test]
fn held_out_pairs_share_the_worker_budget_until_the_last_sampler_drops() -> Result<()> {
    let csr = CsrGraph::from_edges(Some(3), &[(0, 1, 1.)], true)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("links", [(Host, 1 << 20)]);
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let sampler = graph.neighbor_sampler(SampleOptions::default())?;
    assert!(matches!(
        sampler.excluding_edges(&[(1, 3)], false),
        Err(Error::InvalidArgument(_))
    ));
    budget.set_limit(Host, Some(((base + 15) * 5).div_ceil(4)))?;
    assert!(matches!(
        sampler.excluding_edges(&[(0, 1)], true),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    budget.set_limit(Host, Some(((base + 16) * 5).div_ceil(4)))?;
    let held = sampler.excluding_edges(&[(0, 1)], true)?;
    let reader = held.clone();
    drop(held);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 16);
    drop(reader);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}

fn range_options(direction: SampleDirection, replacement: bool) -> SampleOptions {
    SampleOptions {
        direction,
        replacement,
        fanouts: vec![Some(13), Some(3)],
        random_seed: 41,
        ..Default::default()
    }
}

#[test]
fn range_sampling_preserves_global_ids_draws_and_parallel_edges() -> Result<()> {
    use tidegraph::RangePartitioner;
    let graph = static_hub()?;
    let seeds = [514, 0, 1, 0, 501, 260];
    for direction in [SampleDirection::Outgoing, SampleDirection::Incoming] {
        for replacement in [false, true] {
            let options = range_options(direction, replacement);
            let direct = graph.neighbor_sampler(options.clone())?;
            let reference = direct.sample(&seeds)?;
            let reversed: Vec<_> = seeds.iter().rev().copied().collect();
            let reverse_reference = direct.sample(&reversed)?;
            assert_eq!(reference.edge_index, reverse_reference.edge_index);
            assert_eq!(reference.weights, reverse_reference.weights);
            for parts in [1, 3, 7, 16] {
                let partitioned =
                    RangePartitioner.neighbor_sampler(&graph, parts, options.clone())?;
                let mut stream = partitioned.prefetch(seeds.repeat(3), seeds.len(), 2, 64 << 10)?;
                compare(&reverse_reference, &partitioned.sample(&reversed)?);
                for _ in 0..3 {
                    let batch = stream
                        .next()
                        .transpose()?
                        .ok_or_else(|| Error::Internal("short partition stream".into()))?;
                    assert!(batch.matches_graph(&graph)?);
                    compare(&reference, &batch);
                }
                assert!(stream.next().is_none());
            }
        }
    }
    let all = RangePartitioner
        .neighbor_sampler(&graph, 3, SampleOptions::default())?
        .sample(&[1, 514, 1])?;
    assert_eq!(all.weights, [-1., 19., 21.]);
    assert_eq!(all.node_ids, [0, 1, 501, 514]);
    assert_eq!(all.seed_positions, [1, 3, 1]);
    assert_eq!(all.edge_index, [0, 2, 2, 1, 1, 1]);
    assert!(matches!(
        RangePartitioner.neighbor_sampler(&temporal()?, 2, SampleOptions::default()),
        Err(Error::BackendUnsupported { .. })
    ));
    assert!(
        RangePartitioner
            .neighbor_sampler(&graph, 0, SampleOptions::default())
            .is_err()
    );
    Ok(())
}

#[test]
fn range_sampler_uses_source_quota_and_keeps_outputs_independent() -> Result<()> {
    use tidegraph::RangePartitioner;
    let csr = CsrGraph::from_edges(Some(4), &[(0, 3, 1.), (3, 0, 2.)], true)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("partition sampler", [(Host, (5 * base).div_ceil(4))]);
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    assert!(matches!(
        RangePartitioner.neighbor_sampler(&graph, 2, SampleOptions::default()),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    budget.set_limit(Host, Some(1 << 20))?;
    let sampler = RangePartitioner.neighbor_sampler(&graph, 2, SampleOptions::default())?;
    assert!(budget.usage(Host)?.resident_bytes > base);
    drop(graph);
    let batch = sampler.sample(&[0])?;
    assert_eq!(batch.weights, [2.]);
    drop(sampler);
    assert_eq!(budget.usage(Host)?.reserved_bytes, batch.payload_bytes());
    drop(batch);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[cfg(feature = "flight")]
#[test]
fn remote_sample_pages_keep_global_order_and_release_after_last_clone() -> Result<()> {
    use tidegraph::{Engine, SampleDirection, SampleOptions, WorkerServer, connect_cluster};
    let workers = (0..2)
        .map(|_| WorkerServer::spawn("127.0.0.1:0", Engine::Cpu))
        .collect::<Result<Vec<_>>>()?;
    let cluster = connect_cluster(
        workers.iter().map(|w| w.local_addr().to_string()).collect(),
        Some("sampler-pages"),
    )?;
    let edges = (1..65540u32)
        .flat_map(|v| [(0, v, v as f32), (v, 0, 0.5)])
        .collect::<Vec<_>>();
    let graph = Graph::from_csr(CsrGraph::from_edges(Some(65541), &edges, true)?);
    for direction in [SampleDirection::Incoming, SampleDirection::Outgoing] {
        let opts = SampleOptions {
            direction,
            fanouts: vec![Some(23), Some(2)],
            random_seed: 457,
            ..Default::default()
        };
        let seeds = [0, 65540, 60000, 1, 0];
        let expected = graph.neighbor_sampler(opts.clone())?.sample(&seeds)?;
        let sampler = cluster.neighbor_sampler(&graph, opts)?;
        let copy = sampler.clone();
        drop(sampler);
        assert!(
            workers
                .iter()
                .all(|w| w.installed_partitions().is_ok_and(|n| n == 1))
        );
        let got = copy.sample(&seeds)?;
        assert!(got.matches_graph(&graph)?);
        assert_eq!(got.node_ids, expected.node_ids);
        assert_eq!(got.edge_index, expected.edge_index);
        assert_eq!(got.weights, expected.weights);
        assert_eq!(got.hop_indptr, expected.hop_indptr);
        drop(copy);
        assert!(
            workers
                .iter()
                .all(|w| w.installed_partitions().is_ok_and(|n| n == 0))
        );
    }
    assert!(cluster.unregister());
    Ok(())
}

#[cfg(feature = "flight")]
#[test]
fn remote_sample_resume_requires_same_snapshot_and_keeps_exclusions() -> Result<()> {
    use tidegraph::{Engine, SampleDirection, SampleOptions, WorkerServer, connect_cluster};
    let mut old = WorkerServer::spawn("127.0.0.1:0", Engine::Cpu)?;
    let lost = connect_cluster(vec![old.local_addr().to_string()], Some("lost-sampler"))?;
    let graph = tidegraph::import_edges(
        Some(5),
        &[(0, 1, 2.), (0, 2, 3.), (0, 3, 4.), (2, 4, 5.)],
        true,
    )?;
    let options = SampleOptions {
        direction: SampleDirection::Outgoing,
        fanouts: vec![Some(2), None],
        random_seed: 301,
        ..Default::default()
    };
    let previous = lost
        .neighbor_sampler(&graph, options)?
        .excluding_edges(&[(0, 3)], false)?;
    let seeds = [0, 2, 0];
    let expected = previous.sample(&seeds)?;
    old.shutdown();
    assert!(previous.sample(&seeds).is_err());
    let peers = [
        WorkerServer::spawn("127.0.0.1:0", Engine::Cpu)?,
        WorkerServer::spawn("127.0.0.1:0", Engine::Cpu)?,
    ];
    let new = connect_cluster(
        peers.iter().map(|w| w.local_addr().to_string()).collect(),
        Some("new-sampler"),
    )?;
    let changed = tidegraph::import_edges(Some(5), &[(0, 3, 4.)], true)?;
    assert!(new.resume_neighbor_sampler(&changed, &previous).is_err());
    for worker in &peers {
        assert_eq!(worker.installed_partitions()?, 0);
    }
    let sampler = new.resume_neighbor_sampler(&graph, &previous)?;
    drop(previous);
    let actual = sampler.sample(&seeds)?;
    assert_eq!(actual.node_ids, expected.node_ids);
    assert_eq!(actual.edge_index, expected.edge_index);
    assert_eq!(actual.weights, expected.weights);
    assert_eq!(actual.hop_indptr, expected.hop_indptr);
    assert!(!actual.node_ids.contains(&3));
    drop(sampler);
    for worker in &peers {
        assert_eq!(worker.installed_partitions()?, 0);
    }
    assert!(lost.unregister() && new.unregister());
    Ok(())
}
