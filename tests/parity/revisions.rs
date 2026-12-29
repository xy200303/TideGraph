//! Receipt recovery and retirement use separate processes and real files.
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use tidegraph::{
    CancellationToken, CatalogSource, CsrGraph, Error, Graph,
    Resource::{Host, Scratch},
    ResourceBudget, Result, SampleOptions, TableVersion, TrainingCheckpoint, TrainingKind,
    TrainingRevision, TrainingVersions,
};

struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("tg-revisions-{}-{name}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn version(revision: u64) -> TableVersion {
    TableVersion {
        revision,
        through_ms: Some(10),
    }
}

fn tables(revision: u64) -> TrainingRevision {
    TrainingRevision {
        dataset: 3,
        revision,
        topology: 31,
        id_mapping: 9,
        partitioning: 34,
        model_checkpoint: 70 + revision,
        versions: TrainingVersions {
            features: version(10 + revision),
            labels: version(20 + revision),
            split: version(30 + revision),
        },
        kind: TrainingKind::Tables,
        cutoff_ms: Some(10),
        partition_nodes: 2,
        width: 2,
    }
}

fn csr(weight: f32, first: &str) -> Result<CsrGraph> {
    CsrGraph::from_temporal_edges(
        Some(5),
        &[(0, 1, weight, 10), (2, 1, 3., 9), (3, 1, 2., 11)],
        true,
    )?
    .with_node_names(Some([first, "B", "C", "D", "E"].map(String::from).to_vec()))
}

fn publish(root: &Path, graph: &Graph, index: u64) -> Result<TrainingCheckpoint> {
    let v = tables(index);
    let mut writer = graph.training_writer(root, v, &CancellationToken::default())?;
    let x = index as f32;
    writer.write_tables(&v, &[1, 0], &[x, 1., x, 0.], &[11, 10], &[0, 1])?;
    writer.write_tables(&v, &[3, 2], &[x, 3., x, 2.], &[13, 12], &[1, 2])?;
    writer.write_tables(&v, &[4], &[x, 4.], &[14], &[2])?;
    writer.finish()
}

fn reopen(root: &Path) -> Result<Graph> {
    Ok(Graph::from_catalog(
        CatalogSource::GraphAr {
            root_dir: &root.join("source"),
        }
        .open()?,
    ))
}

fn read_batch(
    root: &Path,
    graph: &Graph,
    checkpoint: &TrainingCheckpoint,
) -> Result<tidegraph::NeighborBatch> {
    let reader = graph.restore_training(
        root,
        checkpoint,
        checkpoint.revision.model_checkpoint,
        &CancellationToken::default(),
    )?;
    let sampler = graph.neighbor_sampler(SampleOptions {
        cutoff_ms: Some(10),
        ..Default::default()
    })?;
    let b = reader.training_prefix(&sampler, &[1, 4])?;
    assert_eq!(b.node_ids, [0, 1, 2, 4]);
    assert_eq!(b.timestamps_ms.as_deref(), Some([10, 9].as_slice()));
    let rows = b
        .rows
        .as_ref()
        .ok_or_else(|| Error::Internal("no training rows".into()))?;
    let x = checkpoint.revision.revision as f32;
    assert_eq!(rows.checkpoint(), Some(checkpoint));
    assert_eq!(rows.versions, checkpoint.revision.versions);
    assert_eq!(rows.features, [x, 0., x, 1., x, 2., x, 4.]);
    assert_eq!(rows.labels, [10, 11, 12, 14]);
    assert_eq!(rows.split, [1, 0, 2, 2]);
    Ok(b)
}

#[test]
fn concurrent_publication() -> Result<()> {
    let cancel = CancellationToken::default();
    if let Some(dir) = std::env::var_os("TG_TRAIN_CHILD") {
        let root = PathBuf::from(dir);
        let old = serde_json::from_slice(&fs::read(root.join("one.json"))?)?;
        let graph = reopen(&root)?;
        let new = publish(&root, &graph, 2)?;
        read_batch(&root, &graph, &old)?;
        read_batch(&root, &graph, &new)?;
        // Only the parent's batch still owns a read lock.
        assert!(matches!(
            old.retire(&root, &cancel),
            Err(Error::VersionUnavailable { .. })
        ));
        fs::write(root.join("two.json"), serde_json::to_vec(&new)?)?;
        return Ok(());
    }
    let temp = Temp::new("publish")?;
    let root = &temp.0;
    Graph::from_csr(csr(1., "A")?).export_graphar(&root.join("source"), 2)?;
    let graph = reopen(root)?;
    let old = publish(root, &graph, 1)?;
    fs::write(root.join("one.json"), serde_json::to_vec(&old)?)?;
    let held = read_batch(root, &graph, &old)?;
    let status = Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "revisions::concurrent_publication",
            "--nocapture",
        ])
        .env("TG_TRAIN_CHILD", root)
        .env("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
        .status()?;
    assert!(status.success());
    let new = serde_json::from_slice(&fs::read(root.join("two.json"))?)?;
    let graph = reopen(root)?;
    read_batch(root, &graph, &old)?;
    read_batch(root, &graph, &new)?;
    assert!(old.retire(root, &cancel).is_err());
    assert_eq!(held.rows.as_ref().and_then(|r| r.checkpoint()), Some(&old));
    drop(held);
    old.retire(root, &cancel)?;
    assert!(matches!(
        read_batch(root, &graph, &old),
        Err(Error::VersionUnavailable { .. })
    ));
    assert!(publish(root, &graph, 1).is_err());
    read_batch(root, &graph, &new)?;
    Ok(())
}

fn data_dir(root: &Path, revision: u64) -> Result<PathBuf> {
    for entry in fs::read_dir(root)? {
        let data = entry?.path().join("data");
        let path = data.join("manifest.json");
        if path.is_file()
            && serde_json::from_slice::<serde_json::Value>(&fs::read(path)?)?["revision"]["revision"]
                == revision
        {
            return Ok(data);
        }
    }
    Err(Error::Internal("no manifest".into()))
}

#[test]
fn refuses_mixed_pages_graph_or_model() -> Result<()> {
    let temp = Temp::new("identity")?;
    let root = &temp.0;
    let graph = Graph::from_csr(csr(1., "A")?);
    let old = publish(root, &graph, 1)?;
    let new = publish(root, &graph, 2)?;
    let cancel = CancellationToken::default();
    let restore = |g: &Graph, model| g.restore_training(root, &old, model, &cancel);
    for result in [
        restore(&graph, 72),
        restore(&Graph::from_csr(csr(1., "Z")?), 71),
        restore(&Graph::from_csr(csr(2., "A")?), 71),
    ] {
        assert!(matches!(result, Err(Error::VersionUnavailable { .. })));
    }
    let reader = restore(&graph, 71)?;
    assert!(
        reader
            .training_prefix(&graph.neighbor_sampler(Default::default())?, &[1])
            .is_err()
    );
    let sampler = graph.neighbor_sampler(SampleOptions {
        cutoff_ms: Some(10),
        ..Default::default()
    })?;
    let from = data_dir(root, 2)?.join("part-1.arrow");
    let to = data_dir(root, 1)?.join("part-1.arrow");
    fs::copy(from, &to)?;
    assert!(matches!(
        reader.training_prefix(&sampler, &[1]),
        Err(Error::VersionUnavailable { .. })
    ));
    assert!(matches!(
        restore(&graph, 71),
        Err(Error::VersionUnavailable { .. })
    ));
    fs::remove_file(to)?;
    assert!(matches!(
        restore(&graph, 71),
        Err(Error::VersionUnavailable { .. })
    ));
    read_batch(root, &graph, &new)?;
    Ok(())
}

#[test]
fn write_rollback_and_budget_lifetimes() -> Result<()> {
    let temp = Temp::new("rollback")?;
    let root = &temp.0;
    let csr = csr(1., "A")?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("training", [(Host, 2 << 20), (Scratch(0), 2 << 20)]);
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let cancel = CancellationToken::default();
    let v = tables(1);
    for through_ms in [None, Some(11)] {
        let mut bad = v;
        bad.versions.features.through_ms = through_ms;
        assert!(graph.training_writer(root, bad, &cancel).is_err());
    }
    let mut writer = graph.training_writer(root, v, &cancel)?;
    assert!(graph.training_writer(root, v, &cancel).is_err());
    assert!(
        writer
            .write_tables(&tables(2), &[0, 1], &[1.; 4], &[1; 2], &[0; 2])
            .is_err()
    );
    assert!(
        writer
            .write_tables(&v, &[0, 0], &[1.; 4], &[1; 2], &[0; 2])
            .is_err()
    );
    assert!(
        writer
            .write_tables(&v, &[0, 1], &[1.; 3], &[1; 2], &[0; 2])
            .is_err()
    );
    assert!(
        writer
            .write_tables(&v, &[0, 1], &[f32::NAN; 4], &[1; 2], &[0; 2])
            .is_err()
    );
    writer.write_tables(&v, &[0, 1], &[1.; 4], &[1; 2], &[0; 2])?;
    cancel.cancel();
    assert!(matches!(writer.finish(), Err(Error::Cancelled)));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    budget.set_limit(Scratch(0), Some(0))?;
    assert!(matches!(
        publish(root, &graph, 1),
        Err(Error::BudgetExceeded { .. })
    ));
    budget.set_limit(Scratch(0), Some(2 << 20))?;
    let checkpoint = publish(root, &graph, 1)?;
    let batch = read_batch(root, &graph, &checkpoint)?;
    assert!(budget.usage(Host)?.reserved_bytes > base);
    drop(batch);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}

fn frozen(root: &Path, graph: &Graph, revision: u64) -> Result<TrainingCheckpoint> {
    let v = TrainingRevision {
        kind: TrainingKind::FrozenEmbeddings(version(75)),
        ..tables(revision)
    };
    let mut writer = graph.training_writer(root, v, &CancellationToken::default())?;
    writer.write_embeddings(&v, &[1, 0], &[1., 0., 1., 0.])?;
    writer.write_embeddings(&v, &[2, 3], &[0., 1., 0., 1.])?;
    writer.write_embeddings(&v, &[4], &[-1., 0.])?;
    writer.finish()
}

#[test]
fn embedding_rebuild_is_atomic_and_revision_scoped() -> Result<()> {
    use tidegraph::{BuildOpts, Engine, ExecutionPlanner, TopKSource};
    let temp = Temp::new("frozen")?;
    let root = &temp.0;
    let cancel = CancellationToken::default();
    Graph::from_csr(csr(1., "A")?).export_graphar(&root.join("source"), 2)?;
    let graph = reopen(root)?;
    let v1 = frozen(root, &graph, 1)?;
    let old = graph.restore_training(root, &v1, 71, &cancel)?;
    let planner = ExecutionPlanner::default();
    let build = |g: &Graph, snapshot: &tidegraph::TrainingSnapshot, name: &str| {
        let opts = BuildOpts::new(1, 0.5)
            .with_tile_nodes(3)
            .with_disk_scanned_output(true)
            .with_out_dir(root.join(name))
            .with_work_dir(root.join("resume"));
        planner.build_top_k_stream(
            TopKSource::FrozenEmbeddings { graph: g, snapshot },
            &opts,
            Some(Engine::Cpu),
            &cancel,
        )
    };
    assert!(matches!(
        build(&reopen(root)?, &old, "mismatch"),
        Err(Error::VersionUnavailable { .. })
    ));
    assert!(!root.join("mismatch").exists());
    let result = build(&graph, &old, "first")?;
    assert_eq!(result.checkpoint_hits, 0);
    assert!(result.plan.input_bytes > 65536);
    assert_eq!((result.graph.num_nodes(), result.graph.num_edges()), (5, 4));
    for (u, v) in [(0, 1), (1, 0), (2, 3), (3, 2)] {
        assert_eq!(result.graph.edge_weight(u, v)?, Some(1.));
    }
    let names = result
        .graph
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("expected disk graph".into()))?
        .load_node_names()?;
    assert_eq!(
        names,
        Some(["A", "B", "C", "D", "E"].map(String::from).to_vec())
    );
    assert_eq!(
        serde_json::from_slice::<TrainingCheckpoint>(&fs::read(
            root.join("first/tg_training.json")
        )?)?,
        v1
    );
    let v = TrainingRevision {
        kind: TrainingKind::FrozenEmbeddings(version(75)),
        ..tables(2)
    };
    let mut partial = graph.training_writer(root, v, &cancel)?;
    partial.write_embeddings(&v, &[0, 1], &[1.; 4])?;
    assert!(matches!(
        partial.finish(),
        Err(Error::VersionUnavailable { .. })
    ));
    assert_eq!(build(&graph, &old, "retry")?.checkpoint_hits, 2);

    // Identical floating point input from a new model must not reuse v1 work.
    let v2 = frozen(root, &graph, 2)?;
    let current = graph.restore_training(root, &v2, 72, &cancel)?;
    assert_eq!(build(&graph, &current, "second")?.checkpoint_hits, 0);
    fs::remove_file(data_dir(root, 2)?.join("part-2.arrow"))?;
    assert!(matches!(
        build(&graph, &current, "broken"),
        Err(Error::VersionUnavailable { .. })
    ));
    assert!(!root.join("broken").exists());
    assert_eq!(build(&graph, &old, "still-old")?.checkpoint_hits, 2);
    assert_eq!(graph.num_edges(), 3);
    assert_eq!(result.graph.edge_weight(3, 2)?, Some(1.));
    Ok(())
}

#[test]
fn batch_diagnostics_hide_training_values_and_connection_options() -> Result<()> {
    use tidegraph::ClusterOptions;
    let temp = Temp::new("stats")?;
    let root = &temp.0;
    let cancel = CancellationToken::default();
    let graph = Graph::from_csr(csr(971_733., "tg-node-canary")?);
    let v = TrainingRevision {
        partition_nodes: 5,
        ..tables(1)
    };
    let mut writer = graph.training_writer(root, v, &cancel)?;
    writer.write_tables(
        &v,
        &[0, 1, 2, 3, 4],
        &[862_347.; 10],
        &[246_813_579; 5],
        &[2; 5],
    )?;
    let receipt = writer.finish()?;
    let training = graph.restore_training(root, &receipt, 71, &cancel)?;
    let sampler = graph.neighbor_sampler(SampleOptions {
        cutoff_ms: Some(10),
        ..Default::default()
    })?;
    let batch = training.training_prefix(&sampler, &[1, 4])?;
    // IDs, seed positions, hop bounds, COO, weights, time, features, labels and split.
    let bytes = 4 * 8 + 2 * 8 + 2 * 8 + 4 * 8 + 2 * 4 + 2 * 8 + 8 * 4 + 4 * 8 + 4;
    assert_eq!(batch.payload_bytes(), bytes);
    let options = ClusterOptions {
        auth_token: Some("tg-token-canary".into()),
        peers: vec!["tg-peer-canary".into()],
        shared_root: Some("tg-root-canary".into()),
        ..Default::default()
    };
    let diagnostic = format!("{options:#?} {batch:?} {:#?}", batch.rows);
    assert!(diagnostic.contains("payload_bytes: 188"));
    for marker in ["canary", "971733", "862347", "246813579"] {
        assert!(!diagnostic.contains(marker));
    }
    Ok(())
}
