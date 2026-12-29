use super::*;

#[test]
fn forward_pages_are_released_and_auto_spills_once() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let planner = planner(1 << 28);
    let opts = ArrowEdgeOpts {
        directed: false,
        chunk_nodes: 4,
        cache_dir: Some(dir.join("cache")),
        ..Default::default()
    };
    let limits = PreflightOpts {
        host_limit_bytes: Some(16 << 20),
        ..Default::default()
    };
    let page = || -> Result<RecordBatch> {
        let src = UInt32Array::from_iter_values((0..8192).map(|i| i % 256));
        let dst = UInt32Array::from_iter_values((1..=8192).map(|i| i % 256));
        batch(vec![("src", Arc::new(src)), ("dst", Arc::new(dst))])
    };
    let cap = page()?.get_array_memory_size();
    let mut stream = planner.arrow_stream(opts.clone(), LoadMode::Auto, limits, cap);
    let mut spilled = false;
    for i in 0..32 {
        let input = page()?;
        let src = Arc::downgrade(input.column(0));
        stream = stream.push(input)?;
        assert!(src.upgrade().is_none());
        let scratch = planner.budget.usage(Resource::Scratch(0))?.reserved_bytes;
        if i == 0 {
            assert_eq!(scratch, 0);
        }
        if spilled {
            assert!(scratch > 0);
        } else if scratch > 0 {
            let host = planner.budget.usage(Resource::Host)?;
            assert!(host.reserved_bytes < host.peak_bytes);
            spilled = true;
        }
    }
    assert!(spilled);
    let graph = stream.finish()?.into_graph();
    assert!(graph.is_disk_scanned());
    assert_eq!(graph.num_nodes(), 256);
    assert_eq!(graph.logical_num_edges(), 32 * 8192);
    assert_eq!(graph.num_edges(), 64 * 8192);
    assert!(planner.budget.usage(Resource::Host)?.peak_bytes <= 13_421_772);
    drop(graph);
    for (mode, scratch) in [(LoadMode::Full, None), (LoadMode::Auto, Some(0))] {
        let stream = planner.arrow_stream(
            opts.clone(),
            mode,
            PreflightOpts {
                scratch_limit_bytes: scratch,
                ..limits
            },
            cap,
        );
        let result = (0..32).try_fold(stream, |stream, _| stream.push(page()?));
        assert!(matches!(result, Err(Error::BudgetExceeded { .. })));
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(
            planner.budget.usage(Resource::Scratch(0))?.reserved_bytes,
            0
        );
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn rejected_stream_cannot_publish_a_prefix() -> Result<()> {
    let dir = staging_dir(&std::env::temp_dir())?;
    let planner = planner(1 << 28);
    let opts = ArrowEdgeOpts {
        cache_dir: Some(dir.join("cache")),
        ..Default::default()
    };
    let make = |name| {
        batch(vec![
            ("src", Arc::new(UInt32Array::from(vec![0]))),
            (name, Arc::new(UInt32Array::from(vec![1]))),
        ])
    };
    let cap = make("dst")?.get_array_memory_size();
    let start = |cap| planner.arrow_stream(opts.clone(), LoadMode::Lazy, Default::default(), cap);
    assert!(matches!(
        start(cap - 1).push(make("dst")?),
        Err(Error::BudgetExceeded { .. })
    ));
    assert!(!dir.join("cache").exists());
    let stream = start(cap).push(make("dst")?)?;
    assert!(stream.push(make("other")?).is_err());
    let stream = start(cap).push(make("dst")?)?;
    opts.cancellation.cancel();
    assert!(stream.finish().is_err());
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    assert_eq!(
        planner.budget.usage(Resource::Scratch(0))?.reserved_bytes,
        0
    );
    assert_eq!(std::fs::read_dir(dir.join("cache"))?.count(), 0);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
