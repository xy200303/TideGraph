//! Export tests run with implicit conversion forbidden. Reopen every snapshot
//! through a different chunk geometry and compare raw columns and multiplicity.
use super::*;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use tg::{
    CsrGraph, Graph,
    LoadMode::{Full, Lazy},
    Resource::{Host, Scratch},
    ResourceBudget,
};

struct Root(PathBuf);
impl Root {
    fn new(case: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("tg-export-{case}-{}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Root {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture(directed: bool) -> Result<Graph> {
    let n = 131;
    let mut edges = vec![
        (0, 0, -0.0, 0),
        (0, 0, 0.0, -1),
        (0, 1, 0.12345679, -2),
        (1, 0, -1., 3),
    ];
    for u in 0..126u32 {
        for k in 1..=125 / (u + 1) {
            let v = (u + k) % 126;
            edges.push((u, v, (u % 7) as f32, 1735000000000 + i64::from(u + k)));
        }
    }
    let g = tg::import_temporal_edges(Some(n), &edges, directed)?;
    let base = g.as_csr()?.clone();
    let ts = base
        .timestamps_ms
        .as_ref()
        .ok_or_else(|| Error::Internal("missing timestamps in fixture".into()))?;
    let types = ts.iter().map(|t| *t as u16).collect();
    let ids = ts.iter().map(|t| *t * 2).collect();
    let names = (0..n).map(|i| format!("点,{i}\"a")).collect();
    Ok(Graph::from_csr(
        base.with_node_names(Some(names))?
            .with_node_types(Some((0..n).map(|i| i as u16).collect()))?
            .with_edge_types(Some(types))?
            .with_edge_seq_ids(Some(ids))?,
    ))
}

fn compare(actual: &Graph, expected: &Graph) -> Result<()> {
    assert_eq!(actual.logical_num_edges(), expected.logical_num_edges());
    assert_eq!(actual.num_self_loops(), expected.num_self_loops());
    let a = actual.as_csr()?;
    let b = expected.as_csr()?;
    assert_eq!(a.directed, b.directed);
    assert_eq!(a.indptr, b.indptr);
    assert_eq!(a.indices, b.indices);
    assert!(
        a.weights
            .iter()
            .map(|v| v.to_bits())
            .eq(b.weights.iter().map(|v| v.to_bits()))
    );
    assert_eq!(a.timestamps_ms, b.timestamps_ms);
    assert_eq!(a.edge_seq_ids, b.edge_seq_ids);
    assert_eq!(a.edge_types, b.edge_types);
    assert_eq!(a.node_names, b.node_names);
    assert_eq!(a.node_types, b.node_types);
    Ok(())
}

#[test]
fn zero_ceiling_roundtrip() -> Result<()> {
    if std::env::var_os("TG_EXPORT_CHILD").is_none() {
        let status = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "export_stream::zero_ceiling_roundtrip",
                "--nocapture",
            ])
            .env("TG_EXPORT_CHILD", "1")
            .env("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    for (case, g) in [
        ("directed", fixture(true)?),
        ("undirected", fixture(false)?),
        ("empty", tg::import_edges(Some(0), &[], false)?),
        ("isolates", tg::import_edges(Some(18), &[], true)?),
    ] {
        let dir = Root::new(case)?;
        let root = &dir.0;
        g.export_graphar(&root.join("source"), 13)?;
        g.export_ipc(&root.join("input"))?;
        g.export_csv(&root.join("expect.csv"), 17)?;
        for (i, graph) in [
            tg::import_graphar(&root.join("source"), Lazy)?,
            tg::import_ipc(&root.join("input"), 11, Lazy)?,
        ]
        .into_iter()
        .enumerate()
        {
            let ar = root.join(format!("graph-{i}"));
            let ipc = root.join(format!("stream-{i}"));
            let compact = root.join(format!("compact-{i}"));
            let csv = root.join(format!("out-{i}.csv"));
            let before = tg::ExecutionWork::current();
            graph.export_csv(&csv, 17)?;
            graph.export_graphar(&ar, if i == 0 { 7 } else { 29 })?;
            graph.export_ipc(&ipc)?;
            graph.compact_to_ipc(&compact)?;
            assert_eq!(before.since().full_materializations, 0);
            assert_eq!(fs::read(csv)?, fs::read(root.join("expect.csv"))?);
            compare(&tg::import_graphar(&ar, Full)?, &g)?;
            assert!(!ar.join("mirrors").exists());
            for prefix in [&ipc, &compact] {
                let scan = tg::import_ipc(prefix, 19, Lazy)?;
                let catalog = scan
                    .as_disk_catalog_arc()
                    .ok_or_else(|| Error::Internal("lazy IPC loaded into memory".into()))?;
                assert_eq!(catalog.degrees_stream()?, g.as_csr()?.degrees);
                for u in 0..g.num_nodes() {
                    assert_eq!(catalog.out_degree_on_demand(u)?, g.as_csr()?.degrees[u]);
                }
                compare(&tg::import_ipc(prefix, 23, Full)?, &g)?;
            }
        }
    }
    Ok(())
}

#[test]
fn csv_ties_quoting_and_roundtrip_f32() -> Result<()> {
    let dir = Root::new("quoted")?;
    let g = tg::import_edges(
        Some(4),
        &[
            (2, 0, 3.),
            (0, 3, 3.),
            (0, 2, 3.),
            (1, 0, 0.12345679),
            (0, 0, -1.),
        ],
        true,
    )?;
    let named = Graph::from_csr(g.as_csr()?.clone().with_node_names(Some(vec![
        "zero,0".into(),
        "one".into(),
        "two\"".into(),
        "three".into(),
    ]))?);
    let p = dir.0.join("snapshot");
    named.export_graphar(&p, 2)?;
    let lazy = tg::import_graphar(&p, Lazy)?;
    let out = dir.0.join("out.csv");
    lazy.export_csv(&out, 4)?;
    assert_eq!(
        fs::read_to_string(&out)?,
        concat!(
            "source,destination,weight\n",
            "\"zero,0\",\"two\"\"\",3\n",
            "\"zero,0\",three,3\n",
            "\"two\"\"\",\"zero,0\",3\n",
            "one,\"zero,0\",0.12345679\n"
        )
    );
    assert!(
        matches!(lazy.export_csv(&out, 0),Err(Error::InvalidArgument(reason)) if reason.contains("already exists"))
    );
    assert!(fs::read_to_string(out)?.contains("three"));
    let empty = dir.0.join("empty.csv");
    lazy.export_csv(&empty, 0)?;
    assert_eq!(fs::read_to_string(empty)?, "source,destination,weight\n");
    let cut = dir.0.join("cut.csv");
    g.export_csv(&cut, 1)?;
    assert_eq!(
        fs::read_to_string(cut)?,
        "source,destination,weight\n0,2,3\n"
    );
    Ok(())
}

pub(super) fn projected_graph(n: usize, degree: usize) -> Result<Graph> {
    Ok(Graph::from_csr(CsrGraph::new(
        n,
        (0..=n).map(|i| (i * degree) as i64).collect(),
        (0..n * degree)
            .map(|i| ((i / degree + 1 + i % degree) % n) as u32)
            .collect(),
        (0..n * degree).map(|i| (i % degree) as f32).collect(),
    )?))
}

#[test]
fn immutable_ipc_survives_repeated_resident_and_delta_exports() -> Result<()> {
    let root = Root::new("owned")?;
    let original = root.0.join("base");
    let next = root.0.join("delta");
    let nodes = 33_000;
    let graph = projected_graph(nodes, 1)?;
    let mut g = Graph::from_csr(
        graph
            .as_csr()?
            .clone()
            .with_node_types(Some(vec![5; nodes]))?
            .with_node_names(Some((0..nodes).map(|id| format!("v-{id}")).collect()))?,
    );
    g.export_ipc(&original)?;
    let pinned = tg::import_ipc(&original, 1024, Lazy)?;
    g.add_edges(&[(nodes as u32, 0, 12.)])?;
    assert!(g.compact_to_ipc(&original).is_err());
    assert!(graph.export_ipc(&original).is_err());
    g.compact_to_ipc(&next)?;
    assert_eq!(pinned.num_nodes(), nodes);
    let before = tg::import_ipc(&original, 8191, Full)?;
    let after = tg::import_ipc(&next, 8191, Full)?;
    assert_eq!(before.num_nodes(), nodes);
    assert_eq!(after.num_nodes(), nodes + 1);
    assert_eq!(
        before.as_csr()?.node_names.as_ref().map(|v| v.len()),
        Some(nodes)
    );
    assert_eq!(
        after
            .as_csr()?
            .node_names
            .as_ref()
            .and_then(|v| v.last())
            .map(String::as_str),
        Some("33000")
    );
    assert_eq!(after.as_csr()?.node_type(nodes), 0);
    assert_eq!(after.as_csr()?.node_type(nodes - 1), 5);
    assert_eq!(after.num_edges(), nodes + 1);
    Ok(())
}

#[test]
fn resident_csv_uses_owner_budget() -> Result<()> {
    let dir = Root::new("resident")?;
    let graph = CsrGraph::from_edges(Some(2), &[(0, 1, 1.)], true)?;
    let held = graph.estimated_heap_bytes();
    let budget = ResourceBudget::new("owner", [(Host, 1 << 20), (Scratch(0), 0)]);
    let graph = Graph::from_csr(graph.retain_import_quota(budget.reserve(&[(Host, held)])?)?);
    let out = dir.0.join("out.csv");
    assert!(matches!(
        graph.export_csv(&out, 1),
        Err(Error::BudgetExceeded {
            resource: Scratch(0),
            ..
        })
    ));
    assert!(!out.exists());
    budget.set_limit(Scratch(0), Some(1 << 20))?;
    graph.export_csv(&out, 1)?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, held);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn export_larger_than_host_limit() -> Result<()> {
    let dir = Root::new("limited")?;
    let path = dir.0.join("input");
    let out = dir.0.join("output");
    let csv = dir.0.join("large.csv");
    let expected = projected_graph(4096, 256)?;
    expected.export_ipc(&path)?;
    drop(expected);
    let budget = ResourceBudget::new("limited", [(Host, 4 << 20), (Scratch(0), 64 << 20)]);
    let g = tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg::CatalogSource::Ipc {
            prefix: &path,
            chunk_nodes: 32,
        }),
        Lazy,
        &tg::PreflightOpts::default(),
    )?;
    let held = budget.usage(Host)?.reserved_bytes;
    let before = tg::ExecutionWork::current();
    g.export_csv(&csv, 3)?;
    g.export_ipc(&out)?;
    assert_eq!(before.since().full_materializations, 0);
    assert!(budget.usage(Host)?.peak_bytes <= 4 << 20);
    assert_eq!(budget.usage(Host)?.reserved_bytes, held);
    assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(
        fs::read_to_string(csv)?,
        "source,destination,weight\n0,256,255\n1,257,255\n2,258,255\n"
    );
    compare(
        &tg::import_ipc(&out, 37, Full)?,
        &projected_graph(4096, 256)?,
    )
}

#[test]
fn long_row_crosses_parquet_groups_and_empty_batches() -> Result<()> {
    let dir = Root::new("long")?;
    let graph = Graph::from_csr(CsrGraph::new(
        5,
        vec![0, 0, 65539, 65539, 65540, 65540],
        vec![3; 65540],
        (0..65540).map(|i| i as f32).collect(),
    )?);
    let input = dir.0.join("input");
    let output = dir.0.join("output");
    let ipc = dir.0.join("split");
    graph.export_graphar(&input, 1)?;
    tg::import_graphar(&input, Lazy)?.export_ipc(&ipc)?;
    let copy = tg::import_ipc(&ipc, 2, Lazy)?;
    copy.export_graphar(&output, 3)?;
    compare(&tg::import_ipc(&ipc, 3, Full)?, &graph)?;
    compare(&tg::import_graphar(&output, Full)?, &graph)
}

#[test]
fn preserve_nullable_properties_across_rechunk() -> Result<()> {
    use arrow_array::{Array, DictionaryArray, StringArray, types::Int32Type};
    use arrow_schema::{DataType, Field, Schema};
    let props = |values: Vec<Option<&str>>| {
        tg::RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("note", DataType::Utf8, true)])),
            vec![Arc::new(StringArray::from(values))],
        )
    };
    let categories: DictionaryArray<Int32Type> = [Some("a"), None, Some("a"), Some("b")]
        .into_iter()
        .collect();
    let nodes = tg::RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "class",
            categories.data_type().clone(),
            true,
        )])),
        vec![Arc::new(categories)],
    )?;
    let dir = Root::new("fields")?;
    let input = dir.0.join("input");
    let output = dir.0.join("output");
    let g = tg::import_edges(Some(4), &[(0, 1, 1.), (1, 2, 2.), (1, 2, 3.)], true)?
        .with_node_properties(Some(nodes))?
        .with_edge_properties(Some(props(vec![None, Some("a"), Some("b")])?))?;
    g.export_graphar(&input, 1)?;
    let mut lazy = tg::import_graphar(&input, Lazy)?;
    assert!(lazy.export_ipc(&dir.0.join("scalar")).is_err());
    // Read both base tables before editing. Other versions must not observe
    // the cached order of this snapshot, even if the row count is unchanged.
    assert_eq!(lazy.edge_properties()?, g.edge_properties()?);
    assert_eq!(lazy.node_properties()?, g.node_properties()?);
    let mut edited = lazy.clone();
    edited.remove_edges(&[(0, 1)])?;
    edited.add_edges(&[(3, 4, 5.)])?;
    let new_edges = props(vec![Some("a"), Some("b"), None])?;
    assert_eq!(edited.edge_properties()?, Some(&new_edges));
    let new_nodes = edited
        .node_properties()?
        .ok_or_else(|| Error::Internal("missing edited node properties".into()))?
        .clone();
    assert_eq!(new_nodes.num_rows(), 5);
    assert!(new_nodes.column(0).is_null(4));
    assert_eq!(lazy.edge_properties()?, g.edge_properties()?);
    let materialized = edited
        .as_disk_catalog_arc()
        .ok_or_else(|| Error::Internal("expected disk graph".into()))?
        .materialize_in_memory()?;
    assert_eq!(materialized.edge_properties, Some(new_edges.clone()));
    assert_eq!(materialized.node_properties, Some(new_nodes.clone()));
    lazy.set_node_types(&[(1, 9)])?;
    assert_eq!(lazy.node_type(1)?, 9);
    assert_eq!(lazy.logical_num_edges(), 3);
    assert_eq!(fs::read_dir(&dir.0)?.count(), 1);
    lazy.export_graphar(&output, 3)?;
    for name in ["tg_node_properties.arrow", "tg_edge_properties.arrow"] {
        assert_eq!(fs::read(input.join(name))?, fs::read(output.join(name))?);
    }
    let actual = tg::import_graphar(&output, Full)?;
    assert_eq!(actual.node_type(1)?, 9);
    assert_eq!(actual.node_properties()?, g.node_properties()?);
    assert_eq!(actual.edge_properties()?, g.edge_properties()?);
    let dest = dir.0.join("property-compact");
    let cancelled = tg::CancellationToken::default();
    cancelled.cancel();
    assert!(edited.compact_disk(&dest, &cancelled).is_err());
    assert!(!dest.exists());
    let pinned = edited.clone();
    edited.compact_disk(&dest, &tg::CancellationToken::default())?;
    for snapshot in [pinned, edited, tg::import_graphar(&dest, Full)?] {
        assert_eq!(snapshot.edge_properties()?, Some(&new_edges));
        assert_eq!(snapshot.node_properties()?, Some(&new_nodes));
        assert_eq!(snapshot.neighbors(3)?.0, vec![4]);
    }
    let mut expected = g;
    expected.set_node_types(&[(1, 9)])?;
    compare(&actual, &expected)
}

#[test]
fn disagreeing_mirrors_with_equal_counts_never_publish() -> Result<()> {
    let dir = Root::new("mirror")?;
    let root = &dir.0;
    for (name, stamp) in [("original", 1), ("other", 2)] {
        tg::import_temporal_edges(Some(2), &[(0, 1, 1., stamp), (0, 1, 1., 0)], false)?
            .export_graphar(&root.join(name), 1)?;
    }
    let path = "edge/node_sim_node/ordered_by_source/adj_list/chunk1.parquet";
    let source = root.join("original");
    fs::copy(root.join("other").join(path), source.join(path))?;
    let lazy = tg::import_graphar(&source, Lazy)?;
    for result in [
        lazy.export_ipc(&root.join("ipc")),
        lazy.export_graphar(&root.join("ar"), 2),
        lazy.export_csv(&root.join("edges.csv"), 1),
    ] {
        assert!(
            matches!(result, Err(Error::InvalidArgument(ref e)) if e.contains("mirrored")),
            "{result:?}"
        );
    }
    assert_eq!(fs::read_dir(root)?.count(), 2);
    Ok(())
}

fn mounted(path: &Path, budget: &Arc<ResourceBudget>) -> Result<Graph> {
    tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg::CatalogSource::GraphAr { root_dir: path }),
        Lazy,
        &tg::PreflightOpts::default(),
    )
}

#[test]
fn refused_capacity_damaged_tail_and_existing_files_never_publish() -> Result<()> {
    let dir = Root::new("rollback")?;
    let root = &dir.0;
    let source = root.join("source");
    fixture(false)?.export_graphar(&source, 10)?;
    let budget = ResourceBudget::new("export", [(Host, 64 << 20), (Scratch(0), 64 << 20)]);
    let g = mounted(&source, &budget)?;
    let held = budget.usage(Host)?.reserved_bytes;
    let attempt = |i| match i {
        0 => g.export_graphar(&root.join("other"), 11),
        1 => g.export_ipc(&root.join("output")),
        _ => g.export_csv(&root.join("edges.csv"), 2),
    };
    for resource in [Host, Scratch(0)] {
        let limit = if resource == Host { held * 2 } else { 0 };
        budget.set_limit(resource, Some(limit))?;
        for i in 0..3 {
            assert!(
                matches!(attempt(i),Err(Error::BudgetExceeded{resource:res,..}) if res==resource)
            );
            assert_eq!(budget.usage(Host)?.reserved_bytes, held);
            assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
            assert_eq!(fs::read_dir(root)?.count(), 1);
        }
        budget.set_limit(resource, Some(64 << 20))?;
    }
    let existing = root.join("output.timestamps.arrow");
    fs::write(&existing, b"sentinel")?;
    assert!(
        matches!(attempt(1),Err(Error::InvalidArgument(reason)) if reason.contains("already exists"))
    );
    assert_eq!(fs::read(&existing)?, b"sentinel");
    assert_eq!(fs::read_dir(root)?.count(), 2);
    fs::remove_file(existing)?;
    let adj = source.join("edge/node_sim_node/ordered_by_source/adj_list");
    fs::write(adj.join("chunk13.parquet"), b"truncated")?;
    for i in 0..3 {
        assert!(attempt(i).is_err());
        assert_eq!(fs::read_dir(root)?.count(), 1);
        assert_eq!(budget.usage(Host)?.reserved_bytes, held);
        assert_eq!(budget.usage(Scratch(0))?.reserved_bytes, 0);
    }
    Ok(())
}
