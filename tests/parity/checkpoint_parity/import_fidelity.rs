//! Compare external labels and whole edge records, including multiplicity.
//! Disk results are inspected one source chunk at a time without materialization.
use super::Root;
use std::fs;
use tidegraph::{CsvEdgeOpts, Graph, LoadMode, Result, import_csv_with};

const NAMES: [&str; 3] = ["南", "北", "孤立"];
const CASES: &[&[(usize, usize)]] = &[
    &[],
    &[(0, 1)],
    &[(0, 0)],
    &[(0, 1), (0, 1)],
    &[(0, 1), (1, 0)],
    &[(0, 1), (1, 0), (1, 1)],
    &[(1, 1), (1, 1)],
    &[(0, 1), (0, 1), (1, 0), (1, 1), (1, 1), (0, 1)],
];

type Row = (usize, usize, f32, i64);
fn records(case: &[(usize, usize)]) -> Vec<Row> {
    // Two parallel edges carry the exact same payload, another has an
    // earlier timestamp. Preserve bits above f64's consecutive integer range.
    let fields = [
        (1.25, (1_i64 << 55) + 1),
        (2.5, -5),
        (3.75, 0),
        (4., 5),
        (5., 5),
        (1.25, (1_i64 << 55) + 1),
    ];
    case.iter()
        .zip(fields)
        .map(|(&(u, v), (w, t))| (u, v, w, t))
        .collect()
}

fn verify(graph: &Graph, records: &[Row], directed: bool, mode: LoadMode) -> Result<()> {
    assert_eq!(graph.is_disk_scanned(), mode == LoadMode::Lazy);
    assert_eq!(graph.is_directed(), directed);
    assert_eq!(graph.num_nodes(), 3);
    assert_eq!(graph.logical_num_edges(), records.len());
    assert_eq!(
        graph.num_self_loops(),
        records.iter().filter(|r| r.0 == r.1).count()
    );
    let names = graph.load_node_names()?.unwrap();
    let mut names_sorted = names.iter().map(String::as_str).collect::<Vec<_>>();
    names_sorted.sort_unstable();
    let mut expected_names = NAMES;
    expected_names.sort_unstable();
    assert_eq!(names_sorted, expected_names);
    let mut expected = Vec::new();
    for &(u, v, w, t) in records {
        expected.push((NAMES[u], NAMES[v], w.to_bits(), t));
        if !directed && u != v {
            expected.push((NAMES[v], NAMES[u], w.to_bits(), t));
        }
    }
    assert_eq!(graph.num_edges(), expected.len());
    let mut actual = Vec::new();
    let mut checked = 0;
    let mut check_block =
        |start: usize, indptr: &[i64], indices: &[u32], weights: &[f32], times: Option<&[i64]>| {
            assert_eq!(checked, start);
            assert_eq!(indices.len(), weights.len());
            let times = times.unwrap();
            assert_eq!(times.len(), indices.len());
            assert_eq!(indptr[0], 0);
            assert_eq!(indptr.last().copied(), Some(indices.len() as i64));
            for row in indptr.windows(2) {
                assert!(row[0] <= row[1]);
                for edge in row[0] as usize..row[1] as usize {
                    actual.push((
                        names[checked].as_str(),
                        names[indices[edge] as usize].as_str(),
                        weights[edge].to_bits(),
                        times[edge],
                    ));
                }
                checked += 1;
            }
        };
    if let Some(disk) = graph.as_disk_catalog_arc() {
        assert_eq!(disk.num_chunks, 3);
        for i in 0..disk.num_chunks {
            let tile = disk.read_chunk(i)?;
            check_block(
                tile.start_node,
                &tile.indptr,
                &tile.indices,
                &tile.weights,
                tile.timestamps_ms.as_deref(),
            );
        }
    } else {
        let csr = graph.as_csr()?;
        check_block(
            0,
            &csr.indptr,
            &csr.indices,
            &csr.weights,
            csr.timestamps_ms.as_deref(),
        );
    }
    assert_eq!(checked, 3);
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn csv_temporal_multisets() -> Result<()> {
    let root = Root::new();
    let nodes = root.0.join("nodes.csv");
    let edges = root.0.join("edges.csv");
    fs::write(&nodes, "id\n孤立\n南\n北\n")?;
    for case in CASES {
        let records = records(case);
        let mut csv = String::from("u,v,w,t\n");
        for &(u, v, w, t) in &records {
            csv.push_str(&format!("{},{},{w},{t}\n", NAMES[u], NAMES[v]));
        }
        fs::write(&edges, csv)?;
        for directed in [false, true] {
            let opts = CsvEdgeOpts::new()
                .with_columns("u", "v", Some("w"))
                .with_timestamp_col("t")
                .with_nodes_csv(&nodes, Some("id"))
                .with_chunk_nodes(1)
                .with_directed(directed)
                .with_cache_dir(root.0.join("cache"));
            for mode in [LoadMode::Full, LoadMode::Lazy] {
                verify(
                    &import_csv_with(&edges, &opts, mode)?,
                    &records,
                    directed,
                    mode,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "postgres")]
#[test]
#[ignore = "scripts/test_pg_import.py --parity runs a private PostgreSQL cluster"]
fn postgres_temporal_multisets() -> Result<()> {
    use tidegraph::{PgEdgeOpts, import_pg_with};
    let dsn = std::env::var("TG_EPHEMERAL_PG_DSN").unwrap();
    let root = Root::new();
    for case in CASES {
        let records = records(case);
        let query = if records.is_empty() {
            "SELECT NULL::text, NULL::text, NULL::real, NULL::bigint WHERE false".to_owned()
        } else {
            let values = records
                .iter()
                .map(|&(u, v, w, t)| {
                    format!("('{}','{}',{w}::real,{t}::bigint)", NAMES[u], NAMES[v])
                })
                .collect::<Vec<_>>()
                .join(",");
            format!("SELECT * FROM (VALUES {values}) AS e(u,v,w,t)")
        };
        for directed in [false, true] {
            let nodes =
                "SELECT id FROM (VALUES (2,'南'),(1,'北'),(3,'孤立')) AS n(i,id) ORDER BY i";
            let opts = PgEdgeOpts::new()
                .with_nodes_query(Some(nodes.to_owned()))
                .with_chunk_nodes(1)
                .with_directed(directed)
                .with_cache_dir(&root.0);
            for mode in [LoadMode::Full, LoadMode::Lazy] {
                verify(
                    &import_pg_with(&dsn, &query, &opts, mode)?,
                    &records,
                    directed,
                    mode,
                )?;
            }
        }
    }
    Ok(())
}
