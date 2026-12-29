use super::*;
use std::fs;
use tg_core::{artifact::staging_dir, export_graph_graphar, export_graph_ipc};

fn graph() -> Result<CsrGraph> {
    CsrGraph::from_temporal_edges(
        Some(7),
        &[
            (0, 2, 1., -1),
            (0, 2, 2., 7),
            (0, 3, 1., 0),
            (0, 4, 4., 1),
            (2, 0, 0., 2),
            (3, 3, 2., 3),
            (4, 0, 3., 4),
            (4, 2, 1., 5),
        ],
        true,
    )
}

#[test]
fn direct_read_matches_all_resident_columns_and_releases_windows() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let graph = graph()?;
    let ipc = root.join("index");
    let gar = root.join("graph");
    export_graph_graphar(&graph, &gar, 2)?;
    export_graph_ipc(&graph, &ipc)?;
    for cat in [
        DiskGraphCatalog::scan_ipc(&ipc, 2)?,
        DiskGraphCatalog::scan_graphar(&gar)?,
    ] {
        let key = Input::Disk(&cat).fingerprint()?;
        for world in [1, 3, 8] {
            let resident = RangePartitioner.partition_csr(&graph, world)?;
            for (rank, expected) in resident.iter().enumerate() {
                let mut shard = Input::Disk(&cat).build(rank, world, Some(&key))?;
                assert_eq!(shard.snapshot.take().as_ref(), Some(&key));
                assert!(expected.same_partition(&shard));
                assert_eq!(expected.data_bytes(), shard.data_bytes());
            }
        }
    }
    let cat = DiskGraphCatalog::scan_ipc(&ipc, 2)?;
    let expected = RangePartitioner.partition_csr(&graph, 3)?.remove(0);
    let required = 1 + cat.single_window_bytes()? + expected.data_bytes();
    // The first pass may borrow spare space, but pass two has exactly one
    // required window. All nonlocal state must fit in this fixed amount.
    for room in [required - 1, required] {
        let limit = (room * 5).div_ceil(4);
        let budget = ResourceBudget::new("disk-owner", [(Resource::Host, limit)]);
        let mounted =
            cat.clone()
                .retain_mount(budget.reserve(&[(Resource::Host, 1)])?, 1, budget.clone())?;
        let shard = load_partition_shard_from_catalog(&mounted, 0, 3);
        if room == required {
            let shard = shard?;
            assert_eq!(
                budget.usage(Resource::Host)?.resident_bytes,
                1 + expected.data_bytes()
            );
            assert_eq!(budget.usage(Resource::Host)?.peak_bytes, required);
            assert_eq!(shard.out_indices, expected.out_indices);
        } else {
            assert!(matches!(shard, Err(Error::BudgetExceeded { .. })));
        }
        drop(mounted);
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
    }
    drop(cat);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn snapshot_includes_timestamp_and_vertex_mapping_outside_owned_range() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let source = |index: usize, mut graph: CsrGraph| -> Result<DiskGraphCatalog> {
        graph.node_names = Some(
            (0..graph.num_nodes)
                .map(|i| format!("node-{}", i + usize::from(index == 2)))
                .collect(),
        );
        let dir = root.join(index.to_string());
        export_graph_graphar(&graph, &dir, 2)?;
        DiskGraphCatalog::scan_graphar(&dir)
    };
    let a = source(0, graph()?)?;
    let key = Input::Disk(&a).fingerprint()?;
    let mut changed = graph()?;
    changed
        .timestamps_ms
        .as_mut()
        .ok_or_else(|| Error::Internal("missing timestamps".into()))?[0] += 1;
    let b = source(1, changed)?;
    let c = source(2, graph()?)?;
    for cat in [&b, &c] {
        assert_ne!(key, Input::Disk(cat).fingerprint()?);
        assert!(Input::Disk(cat).build(2, 3, Some(&key)).is_err());
        assert!(
            consistent(vec![
                load_partition_shard_from_catalog(&a, 0, 3)?,
                load_partition_shard_from_catalog(cat, 1, 3)?
            ])
            .is_err()
        );
    }
    fs::remove_dir_all(root)?;
    Ok(())
}
