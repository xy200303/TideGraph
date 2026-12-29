//! Work directories can outlive a process. Compare outputs to a separate, clean build.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use tidegraph::{BuildOpts, Engine, FeatureSet, Graph, encode_features_slice};

mod import_fidelity;

struct Root(PathBuf);

impl Root {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "tg-resume-{}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn features(values: &[&str], idf: bool, prefix: &str) -> FeatureSet {
    let names = (0..values.len())
        .map(|n| format!("{prefix}{n}"))
        .collect::<Vec<_>>();
    let rows = values
        .iter()
        .map(|x| vec![x.to_string()])
        .collect::<Vec<_>>();
    encode_features_slice(&names, &rows, idf).unwrap()
}

fn equal(a: &Graph, b: &Graph) {
    let x = a.as_csr().unwrap();
    let y = b.as_csr().unwrap();
    assert_eq!(x.indptr, y.indptr);
    assert_eq!(x.indices, y.indices);
    assert_eq!(x.weights, y.weights);
    assert_eq!(x.node_names, y.node_names);
}

#[test]
fn changing_feature_rows_cannot_reuse_completed_tiles() {
    let root = Root::new();
    let other = Root::new();
    let opts = BuildOpts::new(2, 0.5)
        .with_tile_nodes(4)
        .with_work_dir(&root.0);
    let build = |f: &FeatureSet, o: &BuildOpts| f.build_jaccard_on(o, Engine::Cpu).unwrap();
    let first = build(&features(&["X", "X", "Y", "Y"], false, "n"), &opts);
    let changed = features(&["X", "Y", "X", "Y"], false, "n");
    let second = build(&changed, &opts);
    assert_eq!(first.as_csr().unwrap().indices[0], 1);
    assert_eq!(second.as_csr().unwrap().indices[0], 2);
    equal(
        &second,
        &build(&changed, &opts.clone().with_work_dir(&other.0)),
    );
}

fn jobs(root: &Root) -> Vec<PathBuf> {
    fs::read_dir(&root.0)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir() && p.join("owner").is_file())
        .collect()
}

#[test]
fn tile_commits_recover_only_invalid_partitions() {
    let root = Root::new();
    let data = features(&["x", "y", "x", "y", "x"], false, "n");
    let opts = BuildOpts::new(2, 0.5).with_tile_nodes(2);
    let fresh = data.build_jaccard_on(&opts, Engine::Cpu).unwrap();
    let opts = opts.with_work_dir(&root.0);
    let run = || equal(&fresh, &data.build_jaccard_on(&opts, Engine::Cpu).unwrap());
    let sentinel = root.0.join("manifest.json");
    fs::write(&sentinel, b"unrelated").unwrap();
    run();
    let mut dirs = jobs(&root);
    assert_eq!(dirs.len(), 1);
    let dir = dirs.pop().unwrap();
    let commits = || {
        (0..3)
            .map(|i| fs::read(dir.join(format!("tile-{i}.json"))).unwrap())
            .collect::<Vec<_>>()
    };
    let first = commits();
    run();
    assert_eq!(commits(), first, "cross-tile destinations must be reusable");
    let damaged = dir.join("tile-1-0/tile.edges.arrow");
    fs::write(&damaged, b"truncated").unwrap();
    run();
    let repaired = commits();
    assert_eq!(first[0], repaired[0]);
    assert_ne!(first[1], repaired[1]);
    assert_eq!(first[2], repaired[2]);
    let file = dir.join("tile-0-0/tile.indptr.arrow");
    let mut bytes = fs::read(&file).unwrap();
    bytes[12] ^= 1;
    fs::write(file, bytes).unwrap();
    fs::write(dir.join("tile-2.json"), b"{}").unwrap();
    run();
    let restored = commits();
    assert_ne!(restored[0], repaired[0]);
    assert_ne!(restored[2], repaired[2]);
    assert_eq!(restored[1], repaired[1]);
    // Simulate both an unfinished write and a completed directory without a commit.
    fs::create_dir(dir.join(".stage-999-1")).unwrap();
    fs::write(dir.join(".stage-999-1/tile.edges.arrow"), b"partial").unwrap();
    fs::remove_file(dir.join("tile-0.json")).unwrap();
    run();
    assert_ne!(commits()[0], restored[0]);
    assert_eq!(commits()[1..], restored[1..]);
    assert_eq!(
        fs::read(dir.join(".stage-999-1/tile.edges.arrow")).unwrap(),
        b"partial"
    );
    assert_eq!(fs::read(sentinel).unwrap(), b"unrelated");
}

#[test]
fn checkpoint_job_separates_semantics_mapping_and_float_bits() {
    let root = Root::new();
    let rows = ["x", "x", "x", "y", "y"];
    let data = features(&rows, false, "n");
    let opts = BuildOpts::new(2, 0.5)
        .with_tile_nodes(2)
        .with_work_dir(&root.0);
    let exact = |f: &FeatureSet, o: &BuildOpts| f.build_jaccard_on(o, Engine::Cpu).unwrap();
    exact(&data, &opts);
    exact(&features(&rows, true, "n"), &opts);
    exact(&features(&rows, false, "other"), &opts);
    exact(&data, &opts.clone().with_f16(true));
    let mut changed = opts.clone();
    changed.threshold_tau = f32::from_bits(opts.threshold_tau.to_bits() + 1);
    exact(&data, &changed);
    data.build_minhash_on(&opts, Engine::Cpu).unwrap();
    data.build_minhash_on(&opts.clone().with_minhash_seed(123), Engine::Cpu)
        .unwrap();
    assert_eq!(jobs(&root).len(), 7);
    changed.threshold_tau = -0.0;
    exact(&data, &changed);
    changed.threshold_tau = 0.0;
    exact(&data, &changed);
    assert_eq!(jobs(&root).len(), 8);
}

#[test]
fn stream_checkpoint_hits_require_matching_inputs_and_current_commits() -> tidegraph::Result<()> {
    use tidegraph::{CancellationToken, ExecutionPlanner, LoadMode, SimilarityMode::*, TopKSource};

    let work = Root::new();
    let outputs = Root::new();
    let rows = ["x", "x", "x", "y", "y"];
    let data = features(&rows, false, "n");
    let opts = BuildOpts::new(2, 0.5).with_tile_nodes(2);
    let planner = ExecutionPlanner::default();
    let run = |name: &str,
               features: &FeatureSet,
               mode,
               base: &BuildOpts,
               hits: usize|
     -> tidegraph::Result<()> {
        let expected = match mode {
            Exact => features.build_jaccard_on(base, Engine::Cpu)?,
            ApproxDoph => features.build_minhash_on(base, Engine::Cpu)?,
        };
        let path = outputs.0.join(name);
        let request = base
            .clone()
            .with_disk_scanned_output(true)
            .with_work_dir(&work.0)
            .with_out_dir(&path);
        let result = planner.build_top_k_stream(
            TopKSource::Features { features, mode },
            &request,
            Some(Engine::Cpu),
            &CancellationToken::default(),
        )?;
        assert_eq!(result.written_tiles, 3, "{name}");
        assert_eq!(result.checkpoint_hits, hits, "{name}");
        equal(
            &expected,
            &tidegraph::import_graphar(&path, LoadMode::Full)?,
        );
        Ok(())
    };

    run("initial", &data, Exact, &opts, 0)?;
    run("unchanged", &data, Exact, &opts, 3)?;
    let dirs = jobs(&work);
    assert_eq!(dirs.len(), 1);
    let job = &dirs[0];
    let marker = job.join("tile-0.json");
    let original = fs::read(&marker)?;
    // Keep the valid generation, file sizes and checksum. The version alone
    // must invalidate an obsolete commit. A missing job must also be a miss.
    let mut old: serde_json::Value = serde_json::from_slice(&original)?;
    old["format"] = 0.into();
    fs::write(&marker, serde_json::to_vec(&old)?)?;
    run("old-version", &data, Exact, &opts, 2)?;
    let mut missing: serde_json::Value = serde_json::from_slice(&fs::read(&marker)?)?;
    missing.as_object_mut().unwrap().remove("job").unwrap();
    fs::write(&marker, serde_json::to_vec(&missing)?)?;
    fs::write(job.join("tile-1-0/tile.edges.arrow"), b"partial")?;
    let last = fs::read(job.join("tile-2.json"))?;
    run("partial", &data, Exact, &opts, 1)?;
    assert_eq!(fs::read(job.join("tile-2.json"))?, last);
    run("repaired", &data, Exact, &opts, 3)?;

    run("idf", &features(&rows, true, "n"), Exact, &opts, 0)?;
    run("mapping", &features(&rows, false, "other"), Exact, &opts, 0)?;
    run("precision", &data, Exact, &opts.clone().with_f16(true), 0)?;
    let mut threshold = opts.clone();
    threshold.threshold_tau = f32::from_bits(opts.threshold_tau.to_bits() + 1);
    run("threshold", &data, Exact, &threshold, 0)?;
    run("minhash", &data, ApproxDoph, &opts, 0)?;
    run(
        "seed",
        &data,
        ApproxDoph,
        &opts.clone().with_minhash_seed(123),
        0,
    )?;
    run("original", &data, Exact, &opts, 3)?;
    Ok(())
}

#[test]
fn vector_build_can_resume_directly_into_disk_output() {
    let root = Root::new();
    let data = tidegraph::load_vectors(&[1., 0., 0., 1., 1., 0., 0., 1., 1., 0.], 2, None).unwrap();
    let opts = BuildOpts::new(2, 0.5).with_tile_nodes(2);
    let expected = data.build_cosine_knn_on(&opts, Engine::Cpu).unwrap();
    for name in ["first", "second"] {
        let out = root.0.join(name);
        let build = opts
            .clone()
            .with_work_dir(&root.0)
            .with_out_dir(&out)
            .with_disk_scanned_output(true);
        let actual = data.build_cosine_knn_on(&build, Engine::Cpu).unwrap();
        assert!(actual.is_disk_scanned());
        equal(
            &expected,
            &tidegraph::import_graphar(&out, tidegraph::LoadMode::Full).unwrap(),
        );
    }
    assert_eq!(jobs(&root).len(), 1);
}

#[test]
fn csv_cache_preserves_readers_user_files_and_edge_columns() {
    use tidegraph::{CsvEdgeOpts, import_csv_with};
    let root = Root::new();
    let csv = root.0.join("graph.csv");
    let nodes = root.0.join("nodes.csv");
    let user = root.0.join("existing");
    fs::create_dir(&user).unwrap();
    fs::write(user.join("note"), "mine").unwrap();
    fs::write(&nodes, "node\na\nb\nc\nd\n").unwrap();
    fs::write(
        &csv,
        "u,v,w,t,other\na,c,2,42,7\na,c,1,11,6\nc,a,3,-2,5\nb,b,4,10,4\nb,b,5,5,3\n",
    )
    .unwrap();
    let opts = CsvEdgeOpts::new()
        .with_columns("u", "v", Some("w"))
        .with_nodes_csv(&nodes, Some("node"))
        .with_timestamp_col("t")
        .with_chunk_nodes(2)
        .with_cache_dir(&root.0);
    let open = |o: &CsvEdgeOpts| {
        import_csv_with(&csv, o, tidegraph::LoadMode::Lazy)
            .unwrap()
            .as_disk_catalog_arc()
            .unwrap()
    };
    let original = open(&opts);
    let expected = import_csv_with(&csv, &opts, tidegraph::LoadMode::Full).unwrap();
    assert_eq!(expected.num_edges(), 8);
    assert_eq!(
        original.read_chunk(0).unwrap().timestamps_ms.as_deref(),
        Some(&[-2, 11, 42, 5, 10][..])
    );
    let check = |loaded: &tidegraph::CsrGraph| {
        let reference = expected.as_csr().unwrap();
        assert_eq!(loaded.indptr, reference.indptr);
        assert_eq!(loaded.indices, reference.indices);
        assert_eq!(loaded.weights, reference.weights);
        assert_eq!(loaded.timestamps_ms, reference.timestamps_ms);
        assert_eq!(loaded.node_names, reference.node_names);
        assert_eq!(loaded.directed, reference.directed);
    };
    check(&original.materialize_in_memory().unwrap());
    let export = root.0.join("out");
    expected.export_graphar(&export, 1).unwrap();
    check(
        tidegraph::import_graphar(&export, tidegraph::LoadMode::Full)
            .unwrap()
            .as_csr()
            .unwrap(),
    );
    let prefix = root.0.join("ipc");
    expected.export_ipc(&prefix).unwrap();
    check(
        &tidegraph::import_ipc(&prefix, 1, tidegraph::LoadMode::Lazy)
            .unwrap()
            .as_disk_catalog_arc()
            .unwrap()
            .materialize_in_memory()
            .unwrap(),
    );
    assert_eq!(open(&opts).backing_path(), original.backing_path());
    let other = open(&opts.clone().with_timestamp_col("other"));
    assert_ne!(other.backing_path(), original.backing_path());
    assert_eq!(
        other.read_chunk(0).unwrap().timestamps_ms.as_deref(),
        Some(&[5, 6, 7, 3, 4][..])
    );
    let directed = open(&opts.clone().with_directed(true));
    assert_ne!(directed.backing_path(), original.backing_path());
    assert_eq!(directed.num_edges, 5);
    fs::write(&nodes, "node\nd\nb\nc\na\n").unwrap();
    assert_ne!(open(&opts).backing_path(), original.backing_path());
    fs::write(&csv, "u,v,w,t,other\na,c,1,invalid,0\n").unwrap();
    assert!(import_csv_with(&csv, &opts, tidegraph::LoadMode::Lazy).is_err());
    check(&original.materialize_in_memory().unwrap());
    assert_eq!(fs::read(user.join("note")).unwrap(), b"mine");
    assert_eq!(fs::read_dir(&user).unwrap().count(), 1);
}

#[test]
fn feature_scans_and_full_import_reject_truncated_named_rows() {
    use tidegraph::{FeatureLoadOpts, LoadMode, load_features_csv};
    let root = Root::new();
    let input = root.0.join("features.csv");
    let opts = FeatureLoadOpts::new()
        .with_columns("id", "features")
        .with_cache_dir(root.0.join("cache"));
    for text in [
        "features,id\nred\n",
        "id,features\na\n",
        "id,features\n,red\n",
    ] {
        fs::write(&input, text).unwrap();
        for mode in [LoadMode::Full, LoadMode::Lazy] {
            assert!(matches!(
                load_features_csv(&input, &opts.clone().with_mode(mode)),
                Err(tidegraph::Error::InvalidArgument(_))
            ));
        }
    }
    fs::write(&input, "features,id\nred,a\n,b\n").unwrap();
    for mode in [LoadMode::Full, LoadMode::Lazy] {
        assert_eq!(
            load_features_csv(&input, &opts.clone().with_mode(mode))
                .unwrap()
                .num_nodes(),
            2
        );
    }
}

#[test]
fn concurrent_csv_scans_share_one_complete_generation() {
    let root = Root::new();
    let csv = root.0.join("edges.csv");
    fs::write(&csv, "a,b,w\nA,B,1\n").unwrap();
    let opts = tidegraph::CsvEdgeOpts::new().with_cache_dir(&root.0);
    std::thread::scope(|scope| {
        for _ in 0..5 {
            scope.spawn(|| {
                let g = tidegraph::import_csv_with(&csv, &opts, tidegraph::LoadMode::Lazy).unwrap();
                assert_eq!(g.num_edges(), 2);
                assert_eq!(
                    g.as_disk_catalog_arc()
                        .unwrap()
                        .read_chunk(0)
                        .unwrap()
                        .indices,
                    vec![1, 0]
                );
            });
        }
    });
    assert_eq!(jobs(&root).len(), 1);
}

fn staged_writer(path: &std::path::Path) -> tidegraph::StreamingGraphArWriter {
    let mut writer = tidegraph::StreamingGraphArWriter::new(path, 2, 1).unwrap();
    let row = tidegraph::CsrGraph::new_tile(1, vec![0, 1], vec![1], vec![1.]).unwrap();
    writer.write_tile(0, &row).unwrap();
    writer
}

#[test]
fn process_exit_during_output_never_exposes_partial_graph() {
    const CHILD: &str = "TG_TEST_GRAPHAR_OUTPUT";
    if let Some(path) = std::env::var_os(CHILD) {
        let _writer = staged_writer(std::path::Path::new(&path));
        std::process::exit(86);
    }
    let root = Root::new();
    let path = root.0.join("snapshot");
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "process_exit_during_output_never_exposes_partial_graph",
        ])
        .env(CHILD, &path)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(86));
    assert!(!path.exists());

    let abandoned = staged_writer(&path);
    assert!(abandoned.finish_and_scan(true).is_err());
    assert!(!path.exists());

    let mut winner = staged_writer(&path);
    let mut loser = staged_writer(&path);
    let row = tidegraph::CsrGraph::new_tile(1, vec![0, 0], vec![], vec![]).unwrap();
    winner.write_tile(1, &row).unwrap();
    loser.write_tile(1, &row).unwrap();
    winner
        .write_node_names(&["first".into(), "second".into()])
        .unwrap();
    let snapshot = winner.finish_and_scan(true).unwrap();
    assert_eq!(snapshot.num_edges, 1);
    assert!(loser.finish_and_scan(true).is_err());
    assert!(tidegraph::StreamingGraphArWriter::new(&path, 2, 1).is_err());
    let graph = tidegraph::import_edges(Some(2), &[(0, 0, 2.)], true).unwrap();
    assert!(graph.export_graphar(&path, 2).is_err());
    assert_eq!(
        snapshot.load_node_names().unwrap().unwrap(),
        ["first", "second"]
    );
    assert_eq!(
        tidegraph::import_graphar(&path, tidegraph::LoadMode::Full)
            .unwrap()
            .num_self_loops(),
        0
    );
}

#[test]
fn malformed_vertex_labels_fail_before_publication() {
    let root = Root::new();
    let dst = root.0.join("snapshot");
    let src = root.0.join("labels");
    let row = tidegraph::CsrGraph::new_tile(1, vec![0, 0], vec![], vec![]).unwrap();
    for labels in ["one\n", "one\ntwo\nthree\n", "o\rne\ntwo\n"] {
        fs::write(&src, labels).unwrap();
        let mut writer = staged_writer(&dst);
        writer.copy_node_names_file(&src).unwrap();
        writer.write_tile(1, &row).unwrap();
        assert!(writer.finish_and_scan(true).is_err());
        assert!(!dst.exists());
        assert_eq!(fs::read_to_string(&src).unwrap(), labels);
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);
    }
    let writer = staged_writer(&dst);
    assert!(writer.write_node_names(&["one".into()]).is_err());
    assert!(
        writer
            .write_node_names(&["one\n".into(), "two".into()])
            .is_err()
    );
    drop(writer);
    fs::create_dir(&dst).unwrap();
    fs::write(dst.join("note"), "mine").unwrap();
    assert!(tidegraph::StreamingGraphArWriter::new(&dst, 2, 1).is_err());
    assert_eq!(fs::read_to_string(dst.join("note")).unwrap(), "mine");
}

#[test]
fn conversion_reservation_lasts_until_release_and_rolls_back_on_read_error() {
    use tidegraph::{Error, Resource::Host, ResourceBudget};
    let root = Root::new();
    let graph =
        tidegraph::import_temporal_edges(Some(3), &[(0, 1, 1., 101), (1, 1, 1., 102)], false)
            .unwrap();
    let gar = root.0.join("snapshot");
    let ipc = root.0.join("prefix");
    graph.export_graphar(&gar, 1).unwrap();
    graph.export_ipc(&ipc).unwrap();
    let required = 8 + 3 * 12 + 3 * (8 + 8);
    let budget = ResourceBudget::new("test", [(Host, 0)]);
    for disk in [
        tidegraph::import_graphar(&gar, tidegraph::LoadMode::Lazy).unwrap(),
        tidegraph::import_ipc(&ipc, 1, tidegraph::LoadMode::Lazy).unwrap(),
    ] {
        let catalog = disk.as_disk_catalog_arc().unwrap();
        assert_eq!(catalog.csr_storage_bytes().unwrap(), required);
        let peak = required + catalog.materialization_workspace().unwrap().0;
        let cap = (peak * 5).div_ceil(4);
        budget.set_limit(Host, Some(cap - 1)).unwrap();
        assert!(matches!(
            catalog.materialize_with_budget("cpu", "test", &budget),
            Err(Error::BudgetExceeded { .. })
        ));
        budget.set_limit(Host, Some(cap)).unwrap();
        let pin = catalog
            .materialize_with_budget("cpu", "test", &budget)
            .unwrap();
        assert!(std::sync::Arc::ptr_eq(pin.resource_budget(), &budget));
        assert_eq!(
            pin.timestamps_ms.as_deref(),
            Some([101, 101, 102].as_slice())
        );
        assert_eq!(budget.usage(Host).unwrap().reserved_bytes, required);
        let again = catalog.materialize_with_budget("cpu", "test", &budget);
        assert!(matches!(
            again,
            Err(Error::BudgetExceeded {
                available_bytes: Some(remaining),
                ..
            }) if remaining == peak - required
        ));
        drop(pin);
        assert_eq!(budget.usage(Host).unwrap().reserved_bytes, 0);
    }
    let catalog = tidegraph::import_graphar(&gar, tidegraph::LoadMode::Lazy)
        .unwrap()
        .as_disk_catalog_arc()
        .unwrap();
    fs::write(
        gar.join("edge/node_sim_node/ordered_by_source/adj_list/chunk1.parquet"),
        b"corrupt",
    )
    .unwrap();
    let peak = required + catalog.materialization_workspace().unwrap().0;
    let cap = (peak * 5).div_ceil(4);
    budget.set_limit(Host, Some(cap - 1)).unwrap();
    assert!(matches!(
        catalog.materialize_with_budget("cpu", "test", &budget),
        Err(Error::BudgetExceeded { .. })
    ));
    budget.set_limit(Host, Some(cap)).unwrap();
    assert!(matches!(
        catalog.materialize_with_budget("cpu", "test", &budget),
        Err(Error::Parquet(_))
    ));
    assert_eq!(budget.usage(Host).unwrap().reserved_bytes, 0);
}

fn properties(values: Vec<Option<&str>>) -> tidegraph::Result<tidegraph::RecordBatch> {
    use arrow_array::StringArray;
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;
    let schema = Schema::new(vec![Field::new("annotation", DataType::Utf8, true)]);
    Ok(tidegraph::RecordBatch::try_new(
        Arc::new(schema),
        vec![Arc::new(StringArray::from(values))],
    )?)
}

#[test]
fn graphar_keeps_arrow_properties_in_csr_order() -> tidegraph::Result<()> {
    use tidegraph as tg;
    let root = Root::new();
    let gar = root.0.join("graph");
    let ipc = root.0.join("ipc/snapshot");
    let graph = tg::import_edges(Some(4), &[(1, 2, 0.5), (0, 1, 1.), (1, 2, 1.)], true)?
        .with_node_properties(Some(properties(vec![
            Some("a"),
            Some("b"),
            None,
            Some("isolated"),
        ])?))?
        .with_edge_properties(Some(properties(vec![
            Some("0 to 1"),
            None,
            Some("parallel"),
        ])?))?;
    graph.export_graphar(&gar, 1)?;
    let copy = tg::import_graphar(&gar, tg::LoadMode::Full)?;
    assert_eq!(graph.node_properties()?, copy.node_properties()?);
    assert_eq!(graph.edge_properties()?, copy.edge_properties()?);
    assert_eq!(graph.as_indices()?, copy.as_indices()?);
    {
        let lazy = tg::import_graphar(&gar, tg::LoadMode::Lazy)?;
        assert_eq!(graph.node_properties()?, lazy.node_properties()?);
        assert_eq!(graph.edge_properties()?, lazy.edge_properties()?);
    }
    assert!(graph.export_ipc(&ipc).is_err());
    assert!(!root.0.join("ipc").exists());
    fs::write(gar.join("tg_edge_properties.arrow"), b"truncated")?;
    assert!(tg::import_graphar(&gar, tg::LoadMode::Lazy).is_err());
    Ok(())
}

#[cfg(feature = "object-store")]
#[test]
fn object_store_and_local_readers_reject_the_same_damaged_layouts() -> tidegraph::Result<()> {
    use tidegraph as tg;
    let root = Root::new();
    let gar = root.0.join("temporal");
    let graph = tg::import_temporal_edges(
        Some(3),
        &[(0, 1, 0.5, 101), (0, 1, 0.5, 102), (1, 1, 1., 103)],
        false,
    )?;
    let graph = graph.with_node_properties(Some(properties(vec![
        Some("alpha"),
        None,
        Some("isolated"),
    ])?))?;
    graph.export_graphar(&gar, 1)?;
    let uri = format!("memory://validation-{}", std::process::id());
    let meta = gar.join("tidegraph.graph.yml");
    let text = fs::read_to_string(&meta)?;
    let publish = |header: &str| -> tg::Result<()> {
        fs::write(&meta, header)?;
        tg::put_memory_object(
            &format!("{uri}/tidegraph.graph.yml"),
            header.as_bytes().to_vec(),
        )
    };
    for invalid in [
        text.replace("directed: false\n", ""),
        text.replace("self_loops: 1", "self_loops: 0"),
        format!("{text}edge_num: 500\n"),
        text.replace("expanded-csr-v1", "legacy"),
    ] {
        publish(&invalid)?;
        assert!(tg::import_graphar(&gar, tg::LoadMode::Lazy).is_err());
        assert!(tg::read_graphar_meta_uri(&uri).is_err());
    }
    publish(&text)?;
    for part in ["offset", "adj_list"] {
        for chunk in 0..3 {
            let key = format!("edge/node_sim_node/ordered_by_source/{part}/chunk{chunk}.parquet");
            tg::put_memory_object(&format!("{uri}/{key}"), fs::read(gar.join(key))?)?;
        }
    }
    assert!(tg::import_graphar_uri(&uri).is_err());
    tg::put_memory_object(
        &format!("{uri}/tg_node_properties.arrow"),
        fs::read(gar.join("tg_node_properties.arrow"))?,
    )?;
    // Compare the same Arrow sidecar through the streamed object-store
    // reader, the in-process blob store and the ordinary catalog.
    let header = || tg_core::artifact::Fingerprint::new("test/graphar-header/v1");
    let mut local = header();
    tg_core::DiskGraphCatalog::scan_graphar(&gar)?.snapshot_header(&mut local)?;
    let digest = local.finish();
    let file_uri = gar
        .to_str()
        .ok_or_else(|| tg::Error::InvalidArgument("non-UTF8 test directory".into()))?;
    for source in [uri.as_str(), file_uri] {
        use tg_core::object_store_io::{ObjectReadCounters, RemoteGraphAr};
        let counts = std::sync::Arc::new(ObjectReadCounters::default());
        let store = RemoteGraphAr::open_observed(source, Some(counts.clone()))?;
        let mut sidecars = header();
        store.snapshot_header(&mut sidecars)?;
        assert_eq!(sidecars.finish(), digest);
        assert_eq!(counts.gets(), 3);
        assert_eq!(
            counts.body_bytes(),
            2 * text.len() as u64 + fs::metadata(gar.join("tg_node_properties.arrow"))?.len()
        );
    }
    let remote = tg::import_graphar_uri(&uri)?;
    assert_eq!(remote.node_properties()?, graph.node_properties()?);
    assert_eq!(remote.edge_counts(), graph.edge_counts());
    assert_eq!(
        remote.as_csr()?.timestamps_ms,
        graph.as_csr()?.timestamps_ms
    );
    publish(&text.replace("timestamps_ms: true", "timestamps_ms: false"))?;
    assert!(tg::load_graphar_chunk_uri(&uri, 0).is_err());
    assert!(tg::import_graphar_uri(&uri).is_err());
    assert!(tg::import_graphar(&gar, tg::LoadMode::Full).is_err());
    let sibling = format!("{uri}-other");
    tg::put_memory_object(&format!("{sibling}/tidegraph.graph.yml"), text.into_bytes())?;
    assert!(tg::clear_memory_objects("memory://").is_err());
    tg::clear_memory_objects(&uri)?;
    assert!(tg::read_graphar_meta_uri(&sibling).is_ok());
    let counters = std::sync::Arc::new(tg_core::object_store_io::ObjectReadCounters::default());
    assert!(
        tg_core::object_store_io::RemoteGraphAr::open_observed(&uri, Some(counters.clone()))
            .is_err()
    );
    assert_eq!(counters.gets(), 1);
    assert_eq!(counters.body_bytes(), 0);
    tg::clear_memory_objects(&sibling)?;
    Ok(())
}
