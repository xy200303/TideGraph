use super::*;
use arrow_array::{ArrayRef, Int64Array, RecordBatch};

fn id(src: u32, dst: u32, edge_seq_id: i64) -> EdgeIdentity {
    EdgeIdentity {
        src,
        dst,
        edge_seq_id,
    }
}

fn parallel(directed: bool) -> Result<CsrGraph> {
    let (indptr, indices, seqs) = if directed {
        (vec![0, 4, 4, 4], vec![0, 1, 1, 1], vec![7, 7, 8, 9])
    } else {
        (
            vec![0, 4, 7, 7],
            vec![0, 1, 1, 1, 0, 0, 0],
            vec![7, 7, 8, 9, 9, 8, 7],
        )
    };
    let weights = seqs.iter().map(|&seq| seq as f32).collect();
    CsrGraph::new_with_direction(3, indptr, indices, weights, directed)?
        .with_edge_seq_ids(Some(seqs))
}

fn visible(snap: &GraphSnapshot, u: usize, incoming: bool) -> Result<Vec<(u32, i64)>> {
    let mut edges = Vec::new();
    let mut collect = |v, _, _, _, seq| edges.push((v, seq));
    if incoming {
        snap.visit_incoming_row(u, &mut collect)?;
    } else {
        snap.visit_outgoing_row(u, &mut collect);
    }
    edges.sort_unstable();
    Ok(edges)
}

#[test]
fn streamed_removals_retain_only_the_sealed_arrays() -> Result<()> {
    use crate::{Resource::Host, ResourceBudget};
    use arrow_array::UInt32Array;
    let budget = ResourceBudget::new("edits", [(Host, 65536)]);
    let begin = |rows, limit| RemovalBatch::new(11, false, rows, budget.clone(), limit);
    let page = |src, dst, id| -> Result<RecordBatch> {
        Ok(RecordBatch::try_from_iter([
            ("src", Arc::new(UInt32Array::from(vec![src])) as ArrayRef),
            ("dst", Arc::new(UInt32Array::from(vec![dst])) as ArrayRef),
            (
                "edge_seq_id",
                Arc::new(Int64Array::from(vec![id])) as ArrayRef,
            ),
        ])?)
    };
    assert!(begin(usize::MAX, 65536).is_err());
    assert!(begin(1, 0).is_err());
    assert!(begin(2, 65536)?.push(page(0, 1, 8)?)?.finish().is_err());
    assert!(
        begin(1, 65536)?
            .push(page(0, 1, 8)?)?
            .push(page(0, 1, 9)?)
            .is_err()
    );
    assert!(
        begin(2, 65536)?
            .push(page(0, 1, 8)?)?
            .push(page(1, 0, 8)?)?
            .finish()
            .is_err()
    );
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    let batch = begin(2, 65536)?.push(page(1, 0, 8)?)?;
    let held = budget.usage(Host)?.reserved_bytes;
    let batch = batch.push(page(0, 0, 7)?)?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, held);
    let sealed = Arc::new(batch.finish()?);
    assert_eq!(sealed.entry_count(), 3);
    let resident = budget.usage(Host)?;
    assert!(resident.resident_bytes > 0 && resident.resident_bytes < held);
    assert_eq!(resident.resident_bytes, resident.reserved_bytes);
    let parent = GraphSnapshot::from_base(Arc::new(parallel(false)?), 10);
    let next = parent.with_appended_segment(sealed, None)?;
    assert_eq!(visible(&next, 0, false)?, [(1, 7), (1, 9)]);
    assert_eq!(budget.usage(Host)?.reserved_bytes, resident.resident_bytes);
    drop(next);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn validation_charges_the_largest_parallel_group_to_the_parent() -> Result<()> {
    use crate::{Resource::Host, ResourceBudget};
    let budget = ResourceBudget::new("match", [(Host, 64 << 10)]);
    let graph = CsrGraph::new_with_direction(
        3,
        vec![0, 200, 200, 200],
        [vec![1; 128], vec![2; 72]].concat(),
        vec![1.; 200],
        true,
    )?
    .with_edge_seq_ids(Some((1..=200).collect()))?;
    let bytes = graph.estimated_heap_bytes();
    let graph = graph.retain_import_quota(budget.reserve(&[(Host, bytes)])?)?;
    let space = SnapshotSpace::new("match", GraphSnapshot::from_base(Arc::new(graph), 10));
    let before = space.load();
    let ids: Vec<_> = (1..=200)
        .map(|n| id(0, if n <= 128 { 1 } else { 2 }, n))
        .collect();
    let limit = |extra: usize| ((bytes + extra) * 100).div_ceil(80);
    budget.set_limit(Host, Some(limit(127)))?;
    assert!(matches!(
        space.remove_edges_by_id(&before, 11, &ids),
        Err(Error::BudgetExceeded {
            resource: Host,
            requested_bytes: 128,
            ..
        })
    ));
    assert!(Arc::ptr_eq(&before, &space.load()));
    budget.set_limit(Host, Some(limit(128)))?;
    let mut missing = ids.clone();
    missing[199].edge_seq_id = 201;
    assert!(matches!(
        space.remove_edges_by_id(&before, 11, &missing),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, bytes);
    let after = space.remove_edges_by_id(&before, 11, &ids)?;
    assert_eq!(after.edge_counts().entries, 0);
    assert_eq!(budget.usage(Host)?.peak_bytes, bytes + 128);
    assert_eq!(budget.usage(Host)?.reserved_bytes, bytes);
    Ok(())
}

#[test]
fn targeted_removals_obey_pair_history_and_orientation() -> Result<()> {
    for directed in [true, false] {
        let graph = parallel(directed)?;
        let sp = SnapshotSpace::new("pairs", GraphSnapshot::from_base(Arc::new(graph), 10));
        let before = sp.load();
        let pair = if directed { id(0, 1, 8) } else { id(1, 0, 8) };
        for invalid in [
            vec![id(0, 1, 0)],
            vec![pair, id(0, 1, 8)],
            vec![pair, id(0, 1, 17)],
            vec![id(3, 1, 1)],
        ] {
            assert!(sp.remove_edges_by_id(&before, 11, &invalid).is_err());
            assert!(Arc::ptr_eq(&before, &sp.load()));
        }
        let v11 = sp.remove_edges_by_id(&before, 11, &[pair])?;
        assert!(Arc::ptr_eq(&before.base, &v11.base));
        assert_eq!(
            visible(&before, 0, false)?,
            [(0, 7), (1, 7), (1, 8), (1, 9)]
        );
        assert_eq!(visible(&v11, 0, false)?, [(0, 7), (1, 7), (1, 9)]);
        assert_eq!(visible(&v11, 1, true)?, [(0, 7), (0, 9)]);
        assert_eq!(
            v11.edge_counts(),
            EdgeCounts {
                entries: if directed { 3 } else { 5 },
                logical: 3,
                self_loops: 1
            }
        );
        assert!(sp.remove_edges_by_id(&before, 12, &[id(0, 1, 9)]).is_err());
        assert!(sp.remove_edges_by_id(&v11, 12, &[pair]).is_err());
        assert!(sp.apply_delta(11, &[], &[(0, 1)], &[], None).is_err());
        let v12 = sp.remove_edges_by_id(&v11, 12, &[id(0, 0, 7), id(0, 1, 7)])?;
        assert_eq!(v12.edge_counts().logical, 1);
        assert_eq!(v12.edge_counts().self_loops, 0);
        assert_eq!(v12.materialize_csr()?.edge_counts(), v12.edge_counts());
        let update = DeltaEdgeRecord {
            src: 0,
            dst: 1,
            weight: 1.,
            timestamp_ms: None,
            edge_type: 1,
            edge_seq_id: 8,
        };
        let v13 = sp.apply_delta(13, &[update], &[], &[], None)?;
        assert_eq!(visible(&v13, 1, true)?, [(0, 8)]);
        assert!(sp.remove_edges_by_id(&v13, 14, &[id(0, 1, 9)]).is_err());
        let empty = sp.remove_edges_by_id(&v13, 14, &[pair])?;
        assert_eq!(empty.edge_counts().entries, 0);
        assert!(visible(&empty, 0, false)?.is_empty());
        assert!(visible(&empty, 1, true)?.is_empty());
        let restored = sp.apply_delta(15, &[update], &[], &[], None)?;
        assert_eq!(restored.materialize_csr()?.edge_counts().logical, 1);
        let (fresh, _) = sp.compact(false, 0.5, 1, None, None)?;
        assert_eq!(fresh.applied_seq, restored.applied_seq);
        assert_ne!(fresh.local_revision(), restored.local_revision());
        assert!(sp.remove_edges_by_id(&restored, 16, &[pair]).is_err());
        assert_eq!(
            sp.remove_edges_by_id(&fresh, 16, &[pair])?
                .edge_counts()
                .entries,
            0
        );
    }
    Ok(())
}

#[test]
fn ambiguous_provenance_or_missing_reverse_rejects_the_entire_batch() -> Result<()> {
    for seqs in [vec![7, 7, 7, 9, 9, 7, 7], vec![7, 7, 8, 9, 9, 8, 1]] {
        let graph = parallel(false)?.with_edge_seq_ids(Some(seqs))?;
        let sp = SnapshotSpace::new("ambiguous", GraphSnapshot::from_base(Arc::new(graph), 1));
        let before = sp.load();
        assert!(
            sp.remove_edges_by_id(&before, 2, &[id(0, 0, 7), id(0, 1, 7)])
                .is_err()
        );
        assert!(Arc::ptr_eq(&before, &sp.load()));
    }
    Ok(())
}

fn props(values: Vec<i64>) -> Result<RecordBatch> {
    Ok(RecordBatch::try_from_iter([(
        "value",
        Arc::new(Int64Array::from(values)) as ArrayRef,
    )])?)
}

fn values(batch: &Option<RecordBatch>) -> Result<Vec<Option<i64>>> {
    let values = batch
        .as_ref()
        .and_then(|b| b.column(0).as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| Error::Internal("missing Int64 property".into()))?;
    Ok(values.iter().collect())
}

#[test]
fn compaction_aligns_properties_for_unsorted_rows_new_edges_and_reindex() -> Result<()> {
    let graph = CsrGraph::new_with_direction(
        5,
        vec![0, 0, 4, 4, 4, 4],
        vec![4, 3, 4, 4],
        vec![2., 3., 4., 5.],
        true,
    )?
    .with_edge_seq_ids(Some(vec![22, 33, 44, 55]))?
    .with_edge_types(Some(vec![2, 3, 4, 5]))?
    .with_timestamps_ms(Some(vec![102, 103, 104, 105]))?
    .with_node_properties(Some(props(vec![0, 10, 20, 30, 40])?))?
    .with_edge_properties(Some(props(vec![202, 203, 204, 205])?))?;
    let sp = SnapshotSpace::new("props", GraphSnapshot::from_base(Arc::new(graph), 1))
        .with_thresholds(2, 1024);
    let parent = sp.load();
    sp.remove_edges_by_id(&parent, 2, &[id(1, 4, 44)])?;
    let update = DeltaEdgeRecord {
        src: 1,
        dst: 6,
        weight: 6.,
        timestamp_ms: Some(106),
        edge_type: 6,
        edge_seq_id: 66,
    };
    let next = sp.apply_delta(3, &[update], &[], &[], None)?;
    assert!(next.segments.is_empty());
    assert_eq!(
        values(&next.base.node_properties)?,
        [Some(0), Some(10), Some(20), Some(30), Some(40), None, None]
    );
    let (fresh, reindexed) = sp.compact(true, 0.25, 1, None, None)?;
    assert!(reindexed);
    let csr = &fresh.base;
    assert_eq!(
        values(&csr.node_properties)?,
        [Some(10), Some(30), Some(40), None]
    );
    assert_eq!(
        values(&csr.edge_properties)?,
        [Some(203), Some(202), Some(205), None]
    );
    assert_eq!(csr.indices.as_slice(), &[1, 2, 2, 3]);
    assert_eq!(csr.weights.as_slice(), &[3., 2., 5., 6.]);
    assert_eq!(
        csr.edge_seq_ids.as_deref(),
        Some([33, 22, 55, 66].as_slice())
    );
    assert_eq!(csr.edge_types.as_deref(), Some([3, 2, 5, 6].as_slice()));
    assert_eq!(
        csr.timestamps_ms.as_deref(),
        Some([103, 102, 105, 106].as_slice())
    );
    assert_eq!(
        values(&parent.base.edge_properties)?,
        [Some(202), Some(203), Some(204), Some(205)]
    );
    Ok(())
}

#[test]
fn concurrent_deletes_commit_only_one_child_of_the_same_parent() -> Result<()> {
    let sp = SnapshotSpace::new(
        "concurrent",
        GraphSnapshot::from_base(Arc::new(parallel(false)?), 1),
    );
    let parent = sp.load();
    let barrier = std::sync::Barrier::new(2);
    let results = std::thread::scope(|scope| {
        let remove = |seq, edge| {
            barrier.wait();
            sp.remove_edges_by_id(&parent, seq, &[id(0, 1, edge)])
        };
        let a = scope.spawn(move || remove(2, 7));
        let b = scope.spawn(move || remove(3, 9));
        (a.join(), b.join())
    });
    let (Ok(a), Ok(b)) = results else {
        return Err(Error::Internal("writer panicked".into()));
    };
    assert_ne!(a.is_ok(), b.is_ok());
    let latest = sp.load();
    assert_eq!(latest.edge_counts().logical, 3);
    let retry = if a.is_ok() { 9 } else { 7 };
    let final_snapshot = sp.remove_edges_by_id(&latest, 4, &[id(0, 1, retry)])?;
    assert_eq!(visible(&final_snapshot, 1, true)?, [(0, 8)]);
    assert_eq!(visible(&parent, 1, true)?, [(0, 7), (0, 8), (0, 9)]);
    Ok(())
}

#[test]
fn ipc_refuses_attribute_loss_after_a_pending_delta() -> Result<()> {
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let manager = SpaceManager::new(root.clone(), None, 4, 60_000);
    let graph = parallel(true)?.with_edge_properties(Some(props(vec![0, 10, 20, 30])?))?;
    manager.mount_space("attributes", graph, 1, None, None)?;
    let sp = manager.get_or_wake_space("attributes")?;
    let v2 = sp.remove_edges_by_id(&sp.load(), 2, &[id(0, 1, 8)])?;
    assert!(manager.hibernate_space("attributes").is_err());
    assert!(Arc::ptr_eq(&v2, &sp.load()));
    assert!(!manager.space_info("attributes")?.hibernated);
    assert_eq!(
        values(&v2.materialize_csr()?.edge_properties)?,
        [Some(0), Some(10), Some(30)]
    );
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn compaction_shares_the_import_budget_with_pinned_readers() -> Result<()> {
    use crate::{Resource::Host, ResourceBudget};
    let budget = ResourceBudget::new("pinned", [(Host, 64 << 10)]);
    let graph = parallel(true)?;
    let base_bytes = graph.estimated_heap_bytes();
    let retained = graph.retain_import_quota(budget.reserve(&[(Host, base_bytes)])?)?;
    let space = SnapshotSpace::new("quota", GraphSnapshot::from_base(Arc::new(retained), 1))
        .with_thresholds(1, 1);
    let old = space.load();
    let shared = old.materialize_csr_arc()?;
    assert!(Arc::ptr_eq(&shared, &old.base));
    drop(shared);
    let limit = (base_bytes * 100).div_ceil(80);
    budget.set_limit(Host, Some(limit))?;
    assert!(matches!(
        space.remove_edges_by_id(&old, 2, &[id(0, 1, 8)]),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(Arc::ptr_eq(&old, &space.load()));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base_bytes);
    budget.set_limit(Host, Some(64 << 10))?;
    let new = space.remove_edges_by_id(&old, 2, &[id(0, 1, 8)])?;
    let new_bytes = new.base.estimated_heap_bytes();
    assert!(Arc::ptr_eq(new.base.resource_budget(), &budget));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base_bytes + new_bytes);
    drop(old);
    assert_eq!(budget.usage(Host)?.reserved_bytes, new_bytes);
    drop(new);
    drop(space);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn frozen_batch_projects_rows_and_reuses_incoming_permutation() -> Result<()> {
    let empty = MicroDeltaSegment::build(7, &[], &[], &[], false)?;
    assert_eq!(empty.seq_id(), 7);
    assert_eq!(empty.out_indptr, [0]);
    assert_eq!(empty.in_indptr, [0]);

    let edges = [
        (7, 2, 1., Some(17), 1, 90),
        (4, 2, 2., None, 2, 91),
        (7, 2, 3., Some(-1), 3, 92),
        (4, 1, 4., None, 4, 93),
    ];
    let seg = crate::GraphEdit::Full(&edges).seal(8, true)?;
    assert_eq!(seg.min_num_nodes(), 8);
    assert_eq!(seg.out_nodes, [4, 7]);
    assert_eq!(seg.out_indptr, [0, 2, 3]);
    assert_eq!(seg.indices, [1, 2, 2]);
    assert_eq!(seg.weights, [4., 2., 3.]);
    assert_eq!(seg.edge_seq_ids, [93, 91, 92]);
    assert_eq!(seg.timestamps_ms.as_deref(), Some([0, 0, -1].as_slice()));
    assert_eq!(seg.in_nodes, [1, 2]);
    assert_eq!(seg.in_indptr, [0, 1, 3]);
    assert_eq!(seg.incoming_range(2), Some((1, 3)));
    let incoming =
        crate::GraphEdit::Weighted(&[(2, 4, 1.), (1, 5, 2.), (6, 0, 3.)]).seal(9, true)?;
    assert_eq!(incoming.in_edge_pos, [2, 1, 0]);
    assert_eq!(incoming.in_indptr, [0, 1, 2, 3]);

    let tuples = [(7, 2, 92), (4, 1, 93)];
    let deleted =
        crate::GraphEdit::RemoveById(crate::EdgeTargets::tuples(&tuples)).seal(10, false)?;
    assert_eq!(
        deleted.removed_edges(),
        &[id(1, 4, 93), id(2, 7, 92), id(4, 1, 93), id(7, 2, 92)]
    );
    Ok(())
}
