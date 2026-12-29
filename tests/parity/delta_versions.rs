//! Pinned readers, exact multiedge removal and immutable disk compaction.
use super::*;
use std::path::{Path, PathBuf};
use tg::{
    CancellationToken, CsrGraph, EdgeIdentity, Graph,
    LoadMode::Lazy,
    Resource::{Host, Scratch},
    ResourceBudget,
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Result<Self> {
        Ok(Self(tg_core::artifact::staging_dir(&std::env::temp_dir())?))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn id(src: u32, dst: u32, edge_seq_id: i64) -> EdgeIdentity {
    EdgeIdentity {
        src,
        dst,
        edge_seq_id,
    }
}

fn variants(root: &Path, g: Graph) -> Result<[Graph; 3]> {
    let ipc = root.join("source");
    let ar = root.join("graphar");
    g.export_ipc(&ipc)?;
    g.export_graphar(&ar, 3)?;
    Ok([
        g,
        tg::import_ipc(&ipc, 3, Lazy)?,
        tg::import_graphar(&ar, Lazy)?,
    ])
}

fn check_fields(g: &Graph) -> Result<()> {
    assert_eq!(g.num_nodes(), 10);
    assert_eq!(g.degrees()?, [1, 1, 0, 0, 1, 0, 0, 0, 0, 1]);
    assert_eq!(g.max_degree()?, 1);
    assert_eq!(g.logical_num_edges(), 2);
    assert_eq!(g.num_self_loops(), 0);
    assert_eq!(g.node_type(0)?, 11);
    assert_eq!(g.node_type(3)?, 4);
    assert_eq!(g.node_type(7)?, 0);
    assert_eq!(g.node_type(9)?, 22);
    for (u, v, w, ts, ty, seq) in [
        (0, 1, 2., -17, 2, 42),
        (1, 0, 2., -17, 2, 42),
        (4, 9, -3., i64::MAX, 6, 99),
        (9, 4, -3., i64::MAX, 6, 99),
    ] {
        assert_eq!(g.neighbors(u)?, (vec![v as u32], vec![w]));
        assert_eq!(g.edge_timestamp_ms(u, v)?, Some(ts));
        if let Some(c) = g.as_disk_catalog_arc() {
            let block = c.read_chunk(u / c.chunk_nodes)?;
            let (pos, _) = block.row_span_of_global(u);
            assert_eq!(
                (block.edge_type_at(pos), block.edge_seq_id_at(pos)),
                (ty, seq)
            );
        } else {
            let csr = g.as_csr()?;
            let pos = csr.indptr[u] as usize;
            assert_eq!(csr.edge_type_at(pos), ty);
            assert_eq!(csr.edge_seq_id_at(pos), seq);
        }
    }
    Ok(())
}

fn parallel_edges(root: &Path) -> Result<()> {
    let base = Graph::from_csr(CsrGraph::from_typed_observations(
        Some(5),
        &[
            (0, 1, 1., 1, 41),
            (0, 1, 2., 2, 42),
            (0, 0, 3., 3, 41),
            (0, 2, 4., 4, 44),
            (2, 3, 5., 4, 45),
        ],
        Some(vec![1, 2, 3, 4, 5]),
        false,
        Some(&[31, -17, 32, 33, 34]),
    )?);
    for (i, mut g) in variants(root, base)?.into_iter().enumerate() {
        let old = g.clone();
        assert_eq!(old.max_degree()?, 4);
        let target = id(1, 0, 41);
        for invalid in [
            vec![target, id(0, 1, 41)],
            vec![target, id(0, 2, 0)],
            vec![target, id(0, 2, 41)],
        ] {
            assert!(g.remove_edges_by_id(&invalid).is_err());
            assert_eq!(g.edge_counts(), old.edge_counts());
            assert_eq!(g.neighbors(0)?, old.neighbors(0)?);
        }
        g.remove_edges_by_id(&[target, id(0, 0, 41)])?;
        assert!(g.remove_edges_by_id(&[target]).is_err());
        assert_eq!(g.edge_weight(1, 0)?, Some(2.));
        assert_eq!(g.edge_timestamp_ms(0, 1)?, Some(-17));
        assert_eq!(g.max_degree()?, 2);
        assert_eq!(g.logical_num_edges(), 3);
        assert_eq!(g.num_self_loops(), 0);
        g.add_typed_edges(&[(0, 2, 8., 9, 91)])?;
        g.remove_edges_by_id(&[id(2, 0, 91)])?;
        assert!(!g.has_edge(0, 2)?);
        g.remove_edges(&[(2, 3)])?;
        g.add_full_edges(&[(4, 9, -3., Some(i64::MAX), 6, 99)])?;
        g.set_node_types(&[(0, 11), (9, 22)])?;
        check_fields(&g)?;
        assert_eq!(old.num_nodes(), 5);
        assert_eq!(old.logical_num_edges(), 5);
        if g.is_disk_scanned() {
            assert!(g.compact().is_err());
            let out = root.join(format!("merged-{i}"));
            let prepared = g.prepare_disk_compaction(&out, &CancellationToken::default())?;
            g.install_disk_compaction(prepared)?;
            assert_eq!(g.pending_delta_edges(), 0);
            check_fields(&g)?;
            let graphar = root.join(format!("rebased-{i}"));
            g.export_graphar(&graphar, 2)?;
            check_fields(&tg::import_graphar(&graphar, Lazy)?)?;
        } else {
            g.compact()?;
            check_fields(&g)?;
        }
    }
    Ok(())
}

fn snapshot_readers(root: &Path) -> Result<()> {
    let base = tg::import_edges(
        Some(8),
        &[
            (0, 1, 1.),
            (0, 2, 1.),
            (1, 3, 1.),
            (2, 4, 1.),
            (3, 5, 1.),
            (4, 5, 1.),
            (5, 5, 1.),
            (6, 0, 1.),
        ],
        true,
    )?;
    let cancel = CancellationToken::default();
    cancel.cancel();
    for (i, mut g) in variants(root, base)?.into_iter().enumerate().skip(1) {
        let old = g.clone();
        g.add_temporal_edges(&[(2, 5, 4., 51)])?;
        let worker = g.clone();
        let path = root.join(format!("next-{i}"));
        assert!(worker.prepare_disk_compaction(&path, &cancel).is_err());
        assert!(!path.with_extension("indptr.arrow").exists());
        let live = CancellationToken::default();
        let stale = std::thread::scope(|scope| -> Result<tg::DiskCompaction> {
            let rebase = scope.spawn(|| worker.prepare_disk_compaction(&path, &live));
            g.add_edges(&[(0, 5, 1.)])?;
            rebase
                .join()
                .map_err(|_| Error::Internal("rebase panicked".into()))?
        })?;
        assert!(g.install_disk_compaction(stale).is_err());
        assert!(g.prepare_disk_compaction(&path, &live).is_err());
        assert_eq!(old.bfs_on(0, Engine::Cpu)?[5], 3);
        let expected = worker.bfs_on(0, Engine::Cpu)?;
        assert_eq!(expected[5], 2);
        let mut pages = Vec::new();
        worker.bfs_batches(0, tg::BatchOptions::default(), |start, values| {
            assert_eq!(start, pages.len());
            pages.extend_from_slice(values);
            Ok(())
        })?;
        assert_eq!(pages, expected.as_slice());
        assert_eq!(
            tg::import_ipc(&path, 2, Lazy)?.bfs_on(0, Engine::Cpu)?[5],
            2
        );
        assert_eq!(g.bfs_on(0, Engine::Cpu)?[5], 1);
        assert_eq!(g.edge_timestamp_ms(0, 5)?, Some(0));
        let bad = root.join(format!("changed-{i}"));
        let prepared = g.prepare_disk_compaction(&bad, &live)?;
        fs::write(bad.with_extension("names.arrow"), b"unexpected")?;
        assert!(g.install_disk_compaction(prepared).is_err());
        assert!(g.pending_delta_edges() > 0);
        let ready = g.prepare_disk_compaction(&root.join(format!("latest-{i}")), &live)?;
        g.install_disk_compaction(ready)?;
        assert_eq!(g.bfs_on(0, Engine::Cpu)?[5], 1);
        assert_eq!(g.edge_timestamp_ms(2, 5)?, Some(51));
        assert_eq!(g.pending_delta_edges(), 0);
    }
    Ok(())
}

#[test]
fn zero_materialization() -> Result<()> {
    if std::env::var_os("TG_DELTA_CHILD").is_none() {
        assert!(
            Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "delta_versions::zero_materialization",
                    "--nocapture"
                ])
                .env("TG_DELTA_CHILD", "1")
                .env("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
                .status()?
                .success()
        );
        return Ok(());
    }
    let before = tg::ExecutionWork::current();
    parallel_edges(&Temp::new()?.0)?;
    snapshot_readers(&Temp::new()?.0)?;
    assert_eq!(before.since().full_materializations, 0);
    Ok(())
}

#[test]
fn reject_ambiguous_and_stale_source() -> Result<()> {
    let root = Temp::new()?;
    let base = Graph::from_csr(CsrGraph::from_typed_observations(
        Some(3),
        &[(0, 1, 1., 1, 7), (0, 1, 4., 2, 7)],
        None,
        true,
        None,
    )?);
    for mut g in variants(&root.0, base)? {
        assert!(g.remove_edges_by_id(&[id(0, 1, 7)]).is_err());
        assert_eq!(g.logical_num_edges(), 2);
        g.remove_edges(&[(0, 1)])?;
        assert_eq!(g.max_degree()?, 0);
        g.add_edges(&[(2, 2, 1.)])?;
        assert_eq!(g.num_self_loops(), 1);
    }
    let prefix = root.0.join("source");
    let mut g = tg::import_ipc(&prefix, 1, Lazy)?;
    g.remove_edges(&[(0, 1)])?;
    fs::write(prefix.with_extension("names.arrow"), b"unexpected")?;
    assert!(g.add_edges(&[(2, 2, 1.)]).is_err());
    assert_eq!(g.logical_num_edges(), 0);
    assert!(g.compact_to_ipc(&root.0.join("forbidden")).is_err());
    Ok(())
}

#[test]
fn bounded_rebase_and_rollback() -> Result<()> {
    let root = Temp::new()?;
    let prefix = root.0.join("source");
    let out = root.0.join("next");
    let n = 4096;
    let degree = 256;
    super::export_stream::projected_graph(n, degree)?.export_ipc(&prefix)?;
    let limit = 4 << 20;
    let budget = ResourceBudget::new("compaction", [(Host, limit), (Scratch(0), 0)]);
    let mut g = tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg::CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 32,
        }),
        Lazy,
        &tg::PreflightOpts::default(),
    )?;
    let before = tg::ExecutionWork::current();
    let mount = budget.usage(Host)?.reserved_bytes;
    let pct = budget.usage(Host)?.watermark_pct as usize;
    budget.set_limit(Host, Some((mount * 100).div_ceil(pct)))?;
    assert!(g.add_edges(&[(1, 1, -7.)]).is_err());
    assert_eq!(budget.usage(Host)?.reserved_bytes, mount);
    assert_eq!(g.pending_delta_edges(), 0);
    budget.set_limit(Host, Some(limit))?;
    g.add_edges(&[(1, 1, -7.)])?;
    let pinned = g.clone();
    let edited = budget.usage(Host)?.reserved_bytes;
    assert!(edited > mount);
    let token = CancellationToken::default();
    assert!(g.prepare_disk_compaction(&out, &token).is_err());
    assert_eq!(budget.usage(Host)?.reserved_bytes, edited);
    assert!(!out.with_extension("indptr.arrow").exists());
    budget.set_limit(Scratch(0), Some(64 << 20))?;
    let ready = g.prepare_disk_compaction(&out, &token)?;
    g.install_disk_compaction(ready)?;
    assert_eq!(pinned.pending_delta_edges(), 1);
    assert_eq!(g.pending_delta_edges(), 0);
    assert_eq!(g.edge_weight(1, 1)?, Some(-7.));
    assert_eq!(g.logical_num_edges(), n * degree + 1);
    assert_eq!(before.since().full_materializations, 0);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    let peak = budget.usage(Host)?.peak_bytes;
    let raw = (n + 1) * 8 + n * degree * 8;
    eprintln!(
        "delta host_peak_bytes={peak} raw_bytes={raw} mount_bytes={mount} edited_bytes={edited}"
    );
    assert!(peak <= limit * pct / 100 && limit < raw);
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, edited);
    drop(pinned);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn repeated_compaction_releases_every_unpinned_generation() -> Result<()> {
    let root = Temp::new()?;
    let path = |i: usize| root.0.join(format!("generation-{i:02}"));
    let first = path(0);
    tg::import_edges(Some(4), &[(0, 1, 0.), (2, 3, 7.)], true)?.export_ipc(&first)?;
    let budget = ResourceBudget::new("repeated", [(Host, 4 << 20), (Scratch(0), 8 << 20)]);
    let mut writer = tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg::CatalogSource::Ipc {
            prefix: &first,
            chunk_nodes: 2,
        }),
        Lazy,
        &tg::PreflightOpts::default(),
    )?;
    let before = tg::ExecutionWork::current();
    let pinned = writer.clone();
    let original = budget.usage(Host)?.reserved_bytes;
    let mut steady_bytes = None;
    let cancel = CancellationToken::default();
    const GENERATIONS: usize = 12;
    const BATCHES: usize = 16;
    for generation in 1..=GENERATIONS {
        let last = generation * BATCHES;
        for value in last - BATCHES + 1..=last {
            writer.add_edges(&[(0, 1, value as f32)])?;
        }
        let reader = writer.clone();
        assert_eq!(reader.pending_delta_edges(), BATCHES);
        writer.compact_disk(&path(generation), &cancel)?;
        assert_eq!(writer.pending_delta_edges(), 0);
        assert_eq!(reader.edge_weight(0, 1)?, Some(last as f32));
        assert_eq!(writer.edge_weight(0, 1)?, Some(last as f32));
        assert_eq!(pinned.edge_weight(0, 1)?, Some(0.));
        let held = budget.usage(Host)?.reserved_bytes;
        drop(reader);
        let current = budget.usage(Host)?.reserved_bytes;
        assert!(current < held);
        // All generated filenames and all column shapes have the same size.
        assert_eq!(*steady_bytes.get_or_insert(current), current);
        assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    }
    drop(writer);
    assert_eq!(budget.usage(Host)?.reserved_bytes, original);
    drop(pinned);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(before.since().full_materializations, 0);
    for generation in 0..=GENERATIONS {
        let reopened = tg::import_ipc(&path(generation), 1, Lazy)?;
        assert_eq!(
            reopened.edge_weight(0, 1)?,
            Some((generation * BATCHES) as f32)
        );
        assert_eq!(reopened.edge_weight(2, 3)?, Some(7.));
    }
    Ok(())
}

#[test]
fn first_occurrence_survives_unsorted_rows_and_new_columns() -> Result<()> {
    let root = Temp::new()?;
    let base = Graph::from_csr(
        CsrGraph::new_with_direction(
            5,
            vec![0, 5, 7, 7, 7, 7],
            vec![4, 1, 3, 1, 1, 4, 2],
            vec![8., 1., 7., 2., 3., 4., 2.],
            true,
        )?
        .with_edge_seq_ids(Some(vec![8, 11, 7, 12, 13, 14, 15]))?
        .with_timestamps_ms(Some(vec![81, 101, 71, 102, 103, 104, 105]))?,
    );
    for mut g in variants(&root.0, base)? {
        assert_eq!(g.edge_weight(0, 1)?, Some(1.));
        assert_eq!(g.edge_timestamp_ms(0, 1)?, Some(101));
        g.add_edges(&[(0, 2, 5.)])?;
        assert_eq!(g.edge_timestamp_ms(0, 2)?, Some(0));
        assert_eq!(
            g.neighbors(0)?,
            (vec![1, 1, 1, 2, 3, 4], vec![1., 2., 3., 5., 7., 8.])
        );
        g.remove_edges_by_id(&[id(0, 1, 11)])?;
        assert_eq!(g.edge_weight(0, 1)?, Some(2.));
        assert_eq!(g.edge_timestamp_ms(0, 1)?, Some(102));
        assert_eq!(g.neighbors(1)?, (vec![4, 2], vec![4., 2.]));
        assert!(g.remove_edges(&[(1, 2), (u32::MAX, 0)]).is_err());
        assert_eq!(g.neighbors(1)?, (vec![4, 2], vec![4., 2.]));
        assert_eq!(
            g.neighbors(0)?,
            (vec![1, 1, 2, 3, 4], vec![2., 3., 5., 7., 8.])
        );
    }
    Ok(())
}

#[test]
fn empty_growth_names_and_snapshot_keys() -> Result<()> {
    let root = Temp::new()?;
    for mut g in variants(&root.0, tg::import_edges(Some(0), &[], false)?)? {
        g.set_node_types(&[(7, 42)])?;
        assert_eq!(g.num_nodes(), 8);
        assert_eq!(g.node_type(7)?, 42);
        assert_eq!(g.degrees()?, [0; 8]);
        g.add_edges(&[(1, 7, -1.)])?;
        g.add_temporal_edges(&[(5, 2, 1., 9001)])?;
        assert_eq!(g.edge_timestamp_ms(7, 1)?, Some(0));
        assert_eq!(g.edge_timestamp_ms(2, 5)?, Some(9001));
        g.remove_edges(&[(7, 1), (5, 2)])?;
        assert_eq!(g.max_degree()?, 0);
    }
    let names = vec!["南".to_owned(), "北".to_owned()];
    let source = Graph::from_csr(
        CsrGraph::new_with_direction(2, vec![0, 1, 1], vec![1], vec![1.], true)?
            .with_node_names(Some(names.clone()))?,
    );
    let root = Temp::new()?;
    let token = CancellationToken::default();
    for (i, mut g) in variants(&root.0, source)?.into_iter().enumerate().skip(1) {
        let old = g.clone();
        let original = g.snapshot_fingerprint(&token)?;
        assert!(g.add_edges(&[(1, 2, 8.)]).is_err());
        assert_eq!(original, g.snapshot_fingerprint(&token)?);
        g.add_edges(&[(0, 1, 8.)])?;
        let edited = g.snapshot_fingerprint(&token)?;
        assert_ne!(original, edited);
        g.set_node_types(&[(1, 3)])?;
        let typed = g.snapshot_fingerprint(&token)?;
        g.set_node_types(&[(1, 9)])?;
        assert_ne!(typed, g.snapshot_fingerprint(&token)?);
        assert_eq!(old.snapshot_fingerprint(&token)?, original);
        let ready = g.prepare_disk_compaction(&root.0.join(format!("names-{i}")), &token)?;
        g.install_disk_compaction(ready)?;
        assert_eq!(
            g.as_disk_catalog_arc()
                .ok_or_else(|| Error::Internal("expected disk".into()))?
                .load_node_names()?
                .as_ref(),
            Some(&names)
        );
        assert_eq!(g.node_type(1)?, 9);
    }
    Ok(())
}
