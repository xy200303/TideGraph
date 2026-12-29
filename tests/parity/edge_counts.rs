//! Public counts have the same meaning in resident and lazy snapshots.
use std::fs;
use tidegraph::{self as tg, EdgeCounts, Result};

#[test]
fn seven_edge_multisets_round_trip_without_losing_loops() -> Result<()> {
    let cases: &[&[(u32, u32)]] = &[
        &[],
        &[(0, 1)],
        &[(0, 0)],
        &[(0, 1), (0, 1)],
        &[(0, 1), (1, 0)],
        &[(0, 1), (1, 0), (1, 1)],
        &[(1, 1), (1, 1)],
    ];
    let root = std::env::temp_dir().join(format!(
        "tg-counts-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| tg::Error::Internal(e.to_string()))?
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    let nodes = root.join("nodes.csv");
    fs::write(&nodes, "id\n0\n1\n2\n")?;
    for (case, records) in cases.iter().enumerate() {
        let rows = records
            .iter()
            .enumerate()
            .map(|(i, &(u, v))| (u, v, 1. + i as f32))
            .collect::<Vec<_>>();
        let loops = records.iter().filter(|(u, v)| u == v).count();
        for directed in [true, false] {
            let graph = tg::import_edges(Some(3), &rows, directed)?;
            let entries = if directed {
                records.len()
            } else {
                2 * records.len() - loops
            };
            let counts = EdgeCounts {
                entries,
                logical: records.len(),
                self_loops: loops,
            };
            let dir = root.join(format!("case-{case}-{directed}"));
            graph.export_graphar(&dir, 1)?;
            let prefix = dir.join("copy");
            graph.export_ipc(&prefix)?;
            let csv = dir.join("edges.csv");
            let mut text = String::from("u,v,w\n");
            for (u, v, w) in &rows {
                text.push_str(&format!("{u},{v},{w}\n"));
            }
            fs::write(&csv, text)?;
            let opts = tg::CsvEdgeOpts::new()
                .with_nodes_csv(&nodes, Some("id"))
                .with_directed(directed)
                .with_cache_dir(root.join("cache"))
                .with_chunk_nodes(1);
            for g in [
                &graph,
                &tg::import_graphar(&dir, tg::LoadMode::Lazy)?,
                &tg::import_graphar(&dir, tg::LoadMode::Full)?,
                &tg::import_ipc(&prefix, 1, tg::LoadMode::Lazy)?,
                &tg::import_ipc(&prefix, tg::DEFAULT_IPC_CHUNK_NODES, tg::LoadMode::Full)?,
                &tg::import_csv_with(&csv, &opts, tidegraph::LoadMode::Full)?,
                &tg::import_csv_with(&csv, &opts, tidegraph::LoadMode::Lazy)?,
            ] {
                assert_eq!(g.is_directed(), directed);
                assert_eq!(g.num_nodes(), 3);
                assert_eq!(g.edge_counts(), counts);
                assert_eq!(g.num_edges(), entries);
                assert_eq!(g.logical_num_edges(), records.len());
                assert_eq!(g.num_self_loops(), loops);
                assert_eq!(
                    g.degrees()?.iter().map(|&d| d as usize).sum::<usize>(),
                    entries
                );
                assert_eq!(g.degree(2)?, 0);
            }
        }
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn invalid_mirrors_cannot_be_published() -> Result<()> {
    let raw = |destinations, weights| {
        tg::CsrGraph::new_with_direction(3, vec![0, 2, 4, 4], destinations, weights, false)
    };
    let mut graph = raw(vec![1, 1, 0, 0], vec![1., 2., 2., 1.])?;
    graph.timestamps_ms = Some(vec![1, 2, 2, 1]);
    assert!(graph.validate_undirected().is_ok());
    graph.timestamps_ms = Some(vec![1, 2, 1, 2]);
    assert!(graph.validate_undirected().is_err());
    graph.timestamps_ms = Some(vec![1, 2, 2]);
    assert!(graph.validate_undirected().is_err());
    assert!(raw(vec![1, 1, 0, 0], vec![1., 2., 2., 3.]).is_err());
    assert!(raw(vec![1, 1, 2, 2], vec![1., 1., 1., 1.]).is_err());
    Ok(())
}

#[test]
fn delta_counts_match_compaction_for_parallel_entries() -> Result<()> {
    for directed in [true, false] {
        let mut graph = tg::import_edges(
            Some(3),
            &[(0, 1, 1.), (0, 1, 2.), (2, 2, 1.), (2, 2, 2.)],
            directed,
        )?;
        let old = graph.clone();
        graph.add_edges(&[(0, 1, 3.)])?;
        graph.remove_edges(&[(2, 2)])?;
        let counts = EdgeCounts {
            entries: if directed { 1 } else { 2 },
            logical: 1,
            self_loops: 0,
        };
        assert_eq!(graph.edge_counts(), counts);
        assert!(graph.pending_delta_edges() > 0);
        graph.compact()?;
        assert_eq!(graph.edge_counts(), counts);
        assert_eq!(old.logical_num_edges(), 4);
        assert_eq!(old.num_self_loops(), 2);
    }
    Ok(())
}
