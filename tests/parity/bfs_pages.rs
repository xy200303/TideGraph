use super::bfs_workspace::{compare, reference};
use std::fs;
use tg_core::artifact::staging_dir;
use tidegraph::{self as tg, BatchOptions, Engine, Error, LoadMode, Result, VertexStorage};

fn raw(usable: usize) -> usize {
    (usable * 5).div_ceil(4)
}

#[test]
fn selected_hubs_cross_pages_and_skip_inactive_partitions() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    let dir = root.join("archive");
    let prefix = root.join("mapped");
    let n = 16_391;
    let chunk = 4096;
    let mut edges = vec![
        (0, 0, 1.),
        (0, 8193, 0.),
        (8193, 12288, 1.),
        (12288, 12289, 1.),
    ];
    // Same destination can span a page, and the following active row can
    // start in the very same page as the hub's final fragment.
    for v in 1..4096u32 {
        for weight in 1..=9 {
            edges.push((0, v, weight as f32));
        }
        if v % 101 == 1 {
            edges.push((v, 12288, 1.));
        }
    }
    for rank in 1..=64u32 {
        for v in 0..2048 / rank {
            edges.push((rank, v.min(rank), 1.));
        }
    }
    let reachable_edges = edges.len();
    edges.extend([(4096, 8193, 1.), (16384, 0, 1.)]);
    let expected = reference(n, &edges, true);
    let mem = tg::import_edges(Some(n), &edges, true)?;
    mem.export_graphar(&dir, chunk)?;
    mem.export_ipc(&prefix)?;
    let archive = tg::import_graphar(&dir, LoadMode::Lazy)?;
    let mapped = tg::import_ipc(&prefix, chunk, LoadMode::Lazy)?;
    let adj = dir.join("edge/node_sim_node/ordered_by_source/adj_list");
    // The graph is already mounted. Opening either inactive partition is a failure.
    fs::remove_file(adj.join("chunk1.parquet"))?;
    fs::remove_file(adj.join("chunk4.parquet"))?;
    for (name, disk) in [("graphar", &archive), ("ipc", &mapped)] {
        let flat = compare(disk, BatchOptions::default(), &expected)?;
        let frontier = flat.plan.frontier_bytes;
        assert!(flat.plan.edge_page_entries.is_none());
        assert_eq!(disk.bfs_on(0, Engine::Cpu)?, expected);
        for (usable, storage) in [
            (4 * n + frontier + 38_000, VertexStorage::Resident),
            (frontier + 34_000, VertexStorage::Paged),
        ] {
            let opts = BatchOptions {
                engine: Some(Engine::Cpu),
                host_limit_bytes: Some(raw(usable)),
                scratch_dir: Some(scratch.clone()),
                ..Default::default()
            };
            let seen = compare(disk, opts, &expected)?;
            assert_eq!(seen.plan.binding.contract_version, 3);
            assert_eq!(seen.plan.storage, storage);
            assert!(
                seen.plan
                    .edge_page_entries
                    .is_some_and(|limit| limit <= 1024)
            );
            assert!(seen.plan.peak_host_bytes <= usable);
            assert!(usable < flat.plan.window_bytes);
            assert_eq!(seen.plan.chunk_cache_limit_bytes, 0);
            assert_eq!(seen.work.chunk_cache_hits, 0);
            assert_eq!(seen.work.chunk_cache_peak_bytes, 0);
            assert_eq!(seen.work.chunks_read, 5);
            assert!(seen.work.pages_read > 36);
            assert_eq!(seen.work.edges_scanned, reachable_edges as u64);
            assert_eq!(seen.work.dense_levels, 1);
            assert_eq!(seen.work.sparse_levels, 3);
            assert_eq!(fs::read_dir(&scratch)?.count(), 0);
            eprintln!(
                "{name} BFS {storage:?} edges={} full={} window={} entries={:?} pages={} peak={}",
                seen.work.edges_scanned,
                flat.plan.window_bytes,
                seen.plan.window_bytes,
                seen.plan.edge_page_entries,
                seen.work.pages_read,
                seen.plan.peak_host_bytes
            );
        }
    }
    // A reachable partition fails after earlier levels have discovered nodes.
    // No prefix of that tentative distance column may escape.
    fs::remove_file(adj.join("chunk3.parquet"))?;
    let failed = archive.bfs_batches(
        0,
        BatchOptions {
            engine: Some(Engine::Cpu),
            host_limit_bytes: Some(raw(36_000)),
            scratch_dir: Some(scratch.clone()),
            ..Default::default()
        },
        |_, _| panic!("unexpected partial delivery"),
    );
    assert!(failed.is_err());
    assert_eq!(fs::read_dir(scratch)?.count(), 0);
    drop((archive, mapped));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn selected_page_cancellation_and_ordering() -> Result<()> {
    struct Selection<'a> {
        ids: std::vec::IntoIter<usize>,
        cancel: Option<&'a tg::CancellationToken>,
        calls: usize,
    }
    impl tg::RowSelection for Selection<'_> {
        fn next_source(&mut self) -> Result<Option<usize>> {
            Ok(self.ids.next())
        }
        fn accept(&mut self, source: usize, ids: &[u32], weights: &[f32]) -> Result<()> {
            assert_eq!(source, 1);
            assert_eq!(ids, &[3]);
            assert_eq!(weights, &[2.]);
            self.calls += 1;
            if let Some(token) = self.cancel {
                token.cancel();
            }
            Ok(())
        }
    }
    let root = staging_dir(&std::env::temp_dir())?;
    let dir = root.join("split");
    let prefix = root.join("mapped");
    let mem = tg::import_edges(Some(6), &[(1, 3, 2.), (1, 3, 2.), (1, 3, 2.)], true)?;
    mem.export_graphar(&dir, 6)?;
    mem.export_ipc(&prefix)?;
    for graph in [
        tg::import_graphar(&dir, LoadMode::Lazy)?,
        tg::import_ipc(&prefix, 6, LoadMode::Lazy)?,
    ] {
        let catalog = graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("expected lazy graph".into()))?;
        let scan = catalog.fit_selected_scan(33)?;
        assert_eq!(scan.page_entries(), Some(1));
        let mut reader = tg::SelectedRows::pages(scan)?;
        let token = tg::CancellationToken::default();
        let mut selection = Selection {
            ids: vec![1].into_iter(),
            cancel: Some(&token),
            calls: 0,
        };
        assert!(matches!(
            reader.visit(&mut selection, &token),
            Err(Error::Cancelled)
        ));
        assert_eq!(selection.calls, 1);
        for ids in [vec![1, 1], vec![1, 0], vec![6]] {
            let mut selection = Selection {
                ids: ids.into_iter(),
                cancel: None,
                calls: 0,
            };
            assert!(matches!(
                reader.visit(&mut selection, &Default::default()),
                Err(Error::InvalidArgument(_))
            ));
        }
        let mut selection = Selection {
            ids: vec![0, 1, 5].into_iter(),
            cancel: None,
            calls: 0,
        };
        reader.visit(&mut selection, &Default::default())?;
        assert_eq!(selection.calls, 3);
    }
    fs::remove_dir_all(root)?;
    Ok(())
}
