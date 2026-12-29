use super::*;
use crate::planner::tests::planner;
use arrow_array::{
    Array, ArrayRef, Float32Array, Int64Array, StringArray, TimestampMicrosecondArray,
    TimestampSecondArray, UInt32Array,
};
use tg_core::artifact::staging_dir;

mod forward;

fn batch(columns: Vec<(&str, ArrayRef)>) -> Result<RecordBatch> {
    Ok(RecordBatch::try_from_iter(columns)?)
}

#[test]
fn sliced_pages_project_parallel_rows_with_nulls_and_timezone() -> Result<()> {
    let data = batch(vec![
        (
            "src",
            Arc::new(StringArray::from(vec!["unused", "a", "a", "b", "a"])),
        ),
        (
            "dst",
            Arc::new(StringArray::from(vec!["unused", "b", "a", "a", "b"])),
        ),
        (
            "weight",
            Arc::new(Float32Array::from(vec![0., 2., 5., 3., 4.])),
        ),
        (
            "when",
            Arc::new(
                TimestampMicrosecondArray::from(vec![0, 3000, 1000, -1, 3000]).with_timezone("UTC"),
            ),
        ),
        (
            "note",
            Arc::new(StringArray::from(vec![
                None,
                Some("two"),
                None,
                Some("three"),
                Some("four"),
            ])),
        ),
    ])?;
    let pages = [data.slice(1, 2), data.slice(3, 2)];
    let opts = ArrowEdgeOpts {
        directed: false,
        num_nodes_hint: Some(3),
        timestamp_col: Some("when".into()),
        weight_col: Some("weight".into()),
        ..Default::default()
    };
    let source = GraphSource::Arrow {
        batches: &pages,
        opts: &opts,
    };
    let planner = planner(1 << 28);
    let report = planner.preflight_import(source, &Default::default())?;
    assert!(report.scan_verdict.is_none());
    assert_eq!(report.source_stats.self_loops, 1);
    assert_eq!(report.source_stats.entries, 7);
    assert!(matches!(
        planner.import(source, LoadMode::Lazy, &Default::default()),
        Err(Error::InvalidArgument(_))
    ));
    let peak = report.required_host_bytes(LoadMode::Full)?;
    let capacity = (peak * 5).div_ceil(4);
    let limits = |bytes| PreflightOpts {
        host_limit_bytes: Some(bytes),
        ..Default::default()
    };
    for mode in [LoadMode::Auto, LoadMode::Full] {
        assert!(matches!(
            planner.import(source, mode, &limits(capacity - 1)),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    }
    let graph = planner.import(source, LoadMode::Auto, &limits(capacity))?;
    let csr = graph.as_csr()?;
    assert_eq!(
        csr.node_names
            .as_ref()
            .ok_or_else(|| Error::Internal("missing node labels".into()))?,
        &["a", "b", "2"]
    );
    assert_eq!(csr.indptr, [0, 4, 7, 7]);
    assert_eq!(csr.weights, [5., 3., 2., 4., 3., 2., 4.]);
    assert_eq!(
        csr.timestamps_ms.as_deref(),
        Some(&[1, -1, 3, 3, -1, 3, 3][..])
    );
    let props = csr
        .edge_properties
        .as_ref()
        .ok_or_else(|| Error::Internal("missing edge properties".into()))?;
    let orig = props
        .column(0)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .ok_or_else(|| Error::Internal("missing timestamp downcast".into()))?;
    assert_eq!(orig.timezone(), Some("UTC"));
    assert_eq!(orig.value(1), -1);
    let notes = props
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| Error::Internal("missing note downcast".into()))?;
    assert_eq!(
        notes.iter().collect::<Vec<_>>(),
        [
            None,
            Some("three"),
            Some("two"),
            Some("four"),
            Some("three"),
            Some("two"),
            Some("four")
        ]
    );
    assert_eq!(
        planner.budget.usage(Resource::Host)?.resident_bytes,
        csr.estimated_heap_bytes()
    );
    drop(graph);
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn named_buckets_keep_parallel_ties_mirrors_and_isolates() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let n = 100;
    let data = batch(vec![
        (
            "src",
            Arc::new(StringArray::from_iter_values((0..n).map(|_| "a"))),
        ),
        (
            "dst",
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| if i == 1 { "a" } else { "b" }),
            )),
        ),
        ("w", Arc::new(UInt32Array::from_iter_values(0..n))),
        (
            "t",
            Arc::new(Int64Array::from_iter_values(
                (0..n).map(|i| -i64::from(i % 3)),
            )),
        ),
    ])?;
    let pages = [data.slice(0, 51), data.slice(51, 49)];
    let cache = dir.join("cache");
    let opts = ArrowEdgeOpts {
        directed: false,
        num_nodes_hint: Some(3),
        timestamp_col: Some("t".into()),
        weight_col: Some("w".into()),
        retain_extra_properties: false,
        cache_dir: Some(cache.clone()),
        chunk_nodes: 1,
        ..Default::default()
    };
    let source = GraphSource::Arrow {
        batches: &pages,
        opts: &opts,
    };
    let planner = planner(1 << 28);
    let limits = PreflightOpts::default();
    let report = planner.preflight_import(source, &limits)?;
    assert_eq!(report.source_stats.max_bucket_entries, 100);
    assert!(matches!(
        planner.import(
            source,
            LoadMode::Lazy,
            &PreflightOpts {
                scratch_limit_bytes: Some(0),
                ..limits
            }
        ),
        Err(Error::BudgetExceeded {
            resource: Resource::Scratch(0),
            ..
        })
    ));
    assert!(!cache.exists());
    let resident = planner.import(source, LoadMode::Full, &limits)?;
    let csr = resident.as_csr()?;
    let forward = |mode| -> Result<crate::Graph> {
        let stream = planner.arrow_stream(opts.clone(), mode, limits, usize::MAX);
        Ok(pages
            .iter()
            .cloned()
            .try_fold(stream, ArrowStream::push)?
            .finish()?
            .into_graph())
    };
    let streamed = forward(LoadMode::Full)?;
    let reference = streamed.as_csr()?;
    assert_eq!(reference.node_names, csr.node_names);
    assert_eq!(reference.indptr, csr.indptr);
    assert_eq!(reference.indices, csr.indices);
    assert_eq!(reference.weights, csr.weights);
    assert_eq!(reference.timestamps_ms, csr.timestamps_ms);
    drop(streamed);
    for graph in [
        planner.import(source, LoadMode::Lazy, &limits)?,
        forward(LoadMode::Lazy)?,
    ] {
        let cat = graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("missing disk mount".into()))?;
        assert_eq!(graph.logical_num_edges(), 100);
        assert_eq!(graph.num_edges(), 199);
        assert_eq!(cat.load_node_names()?, csr.node_names);
        for i in 0..3 {
            let chunk = cat.read_chunk(i)?;
            let range = csr.indptr[i] as usize..csr.indptr[i + 1] as usize;
            assert_eq!(chunk.indices, csr.indices[range.clone()]);
            assert_eq!(chunk.weights, csr.weights[range.clone()]);
            assert_eq!(
                chunk.timestamps_ms.as_deref(),
                Some(
                    &csr.timestamps_ms
                        .as_ref()
                        .ok_or_else(|| Error::Internal("missing timestamps".into()))?[range]
                )
            );
        }
    }
    drop(resident);
    let input = ArrowInput::inspect(&pages, &opts, |_| Ok(()))?;
    opts.cancellation.cancel();
    assert!(input.build_lazy().is_err());
    assert!(planner.import(source, LoadMode::Full, &limits).is_err());
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    assert_eq!(
        planner.budget.usage(Resource::Scratch(0))?.reserved_bytes,
        0
    );
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn sparse_numeric_ids_choose_buckets_without_sizing_a_dictionary_by_id() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let pages = [batch(vec![
        ("src", Arc::new(UInt32Array::from(vec![0]))),
        ("dst", Arc::new(UInt32Array::from(vec![1_099_999]))),
    ])?];
    let opts = ArrowEdgeOpts {
        chunk_nodes: 32_768,
        cache_dir: Some(dir.join("cache")),
        ..Default::default()
    };
    let source = GraphSource::Arrow {
        batches: &pages,
        opts: &opts,
    };
    let planner = planner(1 << 28);
    let limits = PreflightOpts {
        host_limit_bytes: Some(16 << 20),
        ..Default::default()
    };
    let report = planner.preflight_import(source, &limits)?;
    assert_eq!(report.recommendation, Some(LoadMode::Lazy));
    assert!(matches!(
        planner.import(source, LoadMode::Full, &limits),
        Err(Error::BudgetExceeded { .. })
    ));
    assert_eq!(planner.budget.usage(Resource::Host)?.peak_bytes, 0);
    let graph = planner.import(source, LoadMode::Auto, &limits)?;
    assert!(graph.is_disk_scanned());
    assert_eq!(graph.num_nodes(), 1_100_000);
    assert_eq!(graph.num_edges(), 1);
    assert!(planner.budget.usage(Resource::Host)?.peak_bytes <= 13_421_772);
    drop(graph);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn rejects_inconsistent_or_lossy_fields_before_publication() -> Result<()> {
    let a = Arc::new(UInt32Array::from(vec![1])) as ArrayRef;
    let b = Arc::new(UInt32Array::from(vec![2])) as ArrayRef;
    let pair = || vec![("src", a.clone()), ("dst", b.clone())];
    let planner = planner(1 << 28);
    let check = |batches: &[RecordBatch], opts: &ArrowEdgeOpts| -> Result<()> {
        let source = GraphSource::Arrow { batches, opts };
        assert!(
            planner
                .import(source, LoadMode::Auto, &Default::default())
                .is_err()
        );
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    };
    let opts = ArrowEdgeOpts::default();
    check(
        &[
            batch(pair())?,
            batch(vec![("dst", a.clone()), ("src", b.clone())])?,
        ],
        &opts,
    )?;
    check(
        &[batch(vec![
            ("src", a.clone()),
            ("dst", b.clone()),
            ("dst", b.clone()),
        ])?],
        &opts,
    )?;
    check(
        &[batch(vec![
            ("src", a.clone()),
            ("dst", Arc::new(StringArray::from(vec!["b"]))),
        ])?],
        &opts,
    )?;
    check(
        &[batch(pair())?],
        &opts.clone().with_num_nodes_hint(Some(2)),
    )?;
    check(
        &[batch(pair())?],
        &opts.clone().with_weight_col(Some("src".into())),
    )?;
    let mut fields = pair();
    fields.push(("ts", Arc::new(TimestampSecondArray::from(vec![i64::MAX]))));
    check(
        &[batch(fields)?],
        &opts.clone().with_timestamp_col(Some("ts".into())),
    )?;
    let mut fields = pair();
    fields.push(("w", Arc::new(Float32Array::from(vec![None]))));
    check(&[batch(fields)?], &opts.with_weight_col(Some("w".into())))?;
    Ok(())
}
