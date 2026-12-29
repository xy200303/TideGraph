use super::*;
use tg::RuleColumn;

fn copy<T: Copy>(values: &[T], start: usize, out: &mut [T]) -> Result<usize> {
    out.copy_from_slice(&values[start..start + out.len()]);
    Ok(out.len())
}

#[test]
fn pages_preserve_ties_ranges_and_local_to_global_indices() -> Result<()> {
    let root = Temp::new("paged-rules")?;
    let t = 1_i64 << 55;
    let ticks = [
        t + 2,
        t,
        t + 1,
        t + 1,
        t + 4,
        t + 5,
        t + 7,
        i64::MIN,
        i64::MAX,
        t + 1,
        t + 1,
    ];
    let bits = [-0., 0., -0., 0., 1., 1., 2., 1., 3., 0., -0.];
    let score = [3., 2., 2., 0., 4., 5., 8., 4., 7., 3., 9.];
    let nodes = NodeFeatureTable::new(ticks.len())
        .with_i64_col("time", ticks.to_vec())?
        .with_f32_col("bits", bits.to_vec())?
        .with_f32_col("score", score.to_vec())?;
    let planner = ExecutionPlanner::new(budget());
    let cols = [
        RuleColumn::F32("bits", &|start, out| copy(&bits, start, out)),
        RuleColumn::I64("time", &|start, out| copy(&ticks, start, out)),
        RuleColumn::F32("score", &|start, out| copy(&score, start, out)),
    ];
    for (i, blocking) in [
        CandidateBlocking::BucketBy { col: "bits".into() },
        CandidateBlocking::BucketBy { col: "time".into() },
        CandidateBlocking::WindowBy {
            col: "time".into(),
            window: 1.,
            forward_only: true,
        },
        CandidateBlocking::WindowBy {
            col: "score".into(),
            window: 1.,
            forward_only: false,
        },
        CandidateBlocking::WindowBy {
            col: "bits".into(),
            window: 0.,
            forward_only: true,
        },
    ]
    .into_iter()
    .enumerate()
    {
        for direction in [
            EdgeDirectionMode::Forward,
            EdgeDirectionMode::Reverse,
            EdgeDirectionMode::Undirected,
        ] {
            let spec = EdgeKernelSpec::new(Expr::node_attr(NodeSide::V, "score"))
                .with_top_k(3)
                .with_tile_nodes(3)
                .with_threshold_tau(1.5)
                .with_direction(direction)
                .with_blocking(blocking.clone());
            let expected = tg::build_from_kernel_on(&nodes, &spec, Engine::Cpu)?;
            let opts = options(&root, &format!("out-{i}-{direction:?}"), &spec);
            let work = RuleWork::current();
            let result = planner.build_top_k_stream(
                TopKSource::RuleBlocks {
                    num_nodes: ticks.len(),
                    columns: &cols,
                    spec: &spec,
                },
                &opts,
                Some(Engine::Cpu),
                &CancellationToken::default(),
            )?;
            assert_eq!(result.checkpoint_hits, 0);
            compare_rows(&result.graph, &expected)?;
            let stats = result
                .rule_pages
                .ok_or_else(|| Error::Internal("missing page stats".into()))?;
            assert_eq!(stats.staged_bytes, ticks.len() * 20);
            assert_eq!(stats.source_reads, 4);
            assert_eq!(stats.target_reads + stats.skipped_pairs, 16);
            assert_eq!(work.since().tile_pairs, stats.target_reads as u64);
            assert_eq!(work.since().expressions_compiled, 1);
        }
    }
    Ok(())
}

#[test]
fn one_large_bucket_commits_only_after_the_last_target_page() -> Result<()> {
    let root = Temp::new("paged-bucket")?;
    let planner = ExecutionPlanner::new(budget());
    let value = Cell::new(90.);
    let calls = Cell::new(0);
    let bucket = |_: usize, out: &mut [i64]| {
        calls.set(calls.get() + 1);
        out.fill(42);
        Ok(out.len())
    };
    let scores = |start: usize, out: &mut [f32]| {
        out.fill(2.);
        if start == 9 {
            out[0] = value.get();
        }
        Ok(out.len())
    };
    let columns = [
        RuleColumn::I64("group", &bucket),
        RuleColumn::F32("score", &scores),
    ];
    let spec = weighted().with_blocking(CandidateBlocking::BucketBy {
        col: "group".into(),
    });
    let src = TopKSource::RuleBlocks {
        num_nodes: 10,
        columns: &columns,
        spec: &spec,
    };
    let run = |name, hits| -> Result<()> {
        calls.set(0);
        let work = RuleWork::current();
        let result = planner.build_top_k_stream(
            src,
            &options(&root, name, &spec),
            None,
            &CancellationToken::default(),
        )?;
        assert_eq!(result.checkpoint_hits, hits);
        assert_eq!(calls.get(), 4);
        assert_eq!(
            work.since().expressions_compiled,
            if hits == 4 { 0 } else { 2 }
        );
        let disk = result
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("expected disk".into()))?;
        for block in 0..disk.num_chunks {
            let page = disk.read_chunk(block)?;
            for u in page.start_node..page.start_node + page.num_nodes {
                let (ids, w) = page.neighbors_of_global(u);
                if u == 9 {
                    assert_eq!(ids, [0, 1]);
                    assert_eq!(w, [2., 2.]);
                } else {
                    assert_eq!(ids, [u32::from(u == 0), 9]);
                    assert_eq!(w, [2., value.get()]);
                }
            }
        }
        Ok(())
    };
    run("initial", 0)?;
    run("same", 4)?;
    value.set(101.);
    run("changed", 0)?;
    Ok(())
}

#[test]
fn pages_fail_closed_on_budget_cancellation_or_short_columns() -> Result<()> {
    let root = Temp::new("paged-errors")?;
    let quota = budget();
    let planner = ExecutionPlanner::new(quota.clone());
    let spec = EdgeKernelSpec::new(Expr::constant(1.))
        .with_top_k(1)
        .with_tile_nodes(3)
        .with_blocking(CandidateBlocking::BucketBy { col: "key".into() });
    let opts = options(&root, "never", &spec);
    let calls = Cell::new(0);
    let token = CancellationToken::default();
    let stop = Cell::new(false);
    let reader = |start: usize, out: &mut [i64]| {
        calls.set(calls.get() + 1);
        if start != 0 && stop.get() {
            token.cancel();
        }
        Ok(out.len() - usize::from(start != 0 && !stop.get()))
    };
    let columns = [RuleColumn::I64("key", &reader)];
    let src = TopKSource::RuleBlocks {
        num_nodes: 10,
        columns: &columns,
        spec: &spec,
    };
    let plan = planner.plan_top_k_stream(src, &opts, None)?;
    assert_eq!(
        (plan.input_bytes, plan.index_bytes, plan.staged_input_bytes),
        (48, 12, 120)
    );
    let run = || planner.build_top_k_stream(src, &opts, None, &token);
    quota.set_limit(Scratch(0), Some(plan.scratch_bytes()? - 1))?;
    assert!(matches!(
        run(),
        Err(Error::BudgetExceeded {
            resource: Scratch(0),
            ..
        })
    ));
    quota.set_limit(Scratch(0), Some(plan.scratch_bytes()?))?;
    let cap = (plan.peak_host_bytes * 5).div_ceil(4);
    quota.set_limit(Host, Some(cap - 1))?;
    assert!(matches!(
        run(),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    quota.set_limit(Host, Some(cap))?;
    assert!(
        planner
            .plan_top_k_stream(src, &opts, Some(Engine::Gpu))
            .is_err()
    );
    assert_eq!(calls.get(), 0);
    assert!(matches!(run(), Err(Error::InvalidArgument(_))));
    stop.set(true);
    assert!(matches!(run(), Err(Error::Cancelled)));
    assert_eq!(calls.get(), 4);
    assert_eq!(fs::read_dir(&root.0)?.count(), 0);
    assert_eq!(quota.usage(Host)?.reserved_bytes, 0);
    assert_eq!(quota.usage(Scratch(0))?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn tampered_page_is_rejected_before_scoring_or_publishing() -> Result<()> {
    use std::io::Write;
    let root = Temp::new("paged-corrupt")?;
    let quota = budget();
    let planner = ExecutionPlanner::new(quota.clone());
    let spec = EdgeKernelSpec::new(Expr::constant(1.))
        .with_top_k(1)
        .with_tile_nodes(3)
        .with_blocking(CandidateBlocking::BucketBy { col: "key".into() });
    for (name, position) in [("value", 0), ("permutation", 24)] {
        let opts = BuildOpts::from_rule(&spec).with_out_dir(root.0.join(name));
        let reader = |start: usize, values: &mut [i64]| -> Result<usize> {
            values.fill(7);
            if start == 3 {
                let mut found = 0;
                for entry in fs::read_dir(&root.0)? {
                    let scratch = entry?.path().join("state");
                    if scratch.is_file() {
                        let mut file = fs::OpenOptions::new().write(true).open(scratch)?;
                        file.seek(SeekFrom::Start(position))?;
                        file.write_all(&[255; 4])?;
                        found += 1;
                    }
                }
                assert_eq!(found, 1);
            }
            Ok(values.len())
        };
        let columns = [RuleColumn::I64("key", &reader)];
        let work = RuleWork::current();
        let result = planner.build_top_k_stream(
            TopKSource::RuleBlocks {
                num_nodes: 6,
                columns: &columns,
                spec: &spec,
            },
            &opts,
            Some(Engine::Cpu),
            &CancellationToken::default(),
        );
        assert!(
            matches!(result,Err(Error::InvalidArgument(msg)) if msg.contains("source changed"))
        );
        assert_eq!(work.since().tile_pairs, 0);
        assert_eq!(fs::read_dir(&root.0)?.count(), 0);
        assert_eq!(quota.usage(Host)?.reserved_bytes, 0);
        assert_eq!(quota.usage(Scratch(0))?.reserved_bytes, 0);
    }
    Ok(())
}

#[test]
fn window_order_uses_exact_ticks_then_global_ids() -> Result<()> {
    let root = Temp::new("page-window")?;
    let planner = ExecutionPlanner::new(budget());
    let t = 1_i64 << 55;
    let ticks = [t + 2, t, t + 1, t + 1, t + 4, t + 5, t + 7];
    let columns = [RuleColumn::I64("key", &|start, values| {
        copy(&ticks, start, values)
    })];
    for (direction, links) in [
        (
            EdgeDirectionMode::Forward,
            [(1, 2), (1, 3), (2, 0), (2, 3), (3, 0), (4, 5)],
        ),
        (
            EdgeDirectionMode::Reverse,
            [(0, 2), (0, 3), (2, 1), (3, 1), (3, 2), (5, 4)],
        ),
    ] {
        let spec = EdgeKernelSpec::new(Expr::constant(1.))
            .with_top_k(3)
            .with_tile_nodes(3)
            .with_direction(direction)
            .with_blocking(CandidateBlocking::WindowBy {
                col: "key".into(),
                window: 1.,
                forward_only: true,
            });
        let opts = options(&root, &format!("window-{direction:?}"), &spec);
        let result = planner.build_top_k_stream(
            TopKSource::RuleBlocks {
                num_nodes: ticks.len(),
                columns: &columns,
                spec: &spec,
            },
            &opts,
            Some(Engine::Cpu),
            &CancellationToken::default(),
        )?;
        let disk = result
            .graph
            .as_disk_catalog_arc()
            .ok_or_else(|| Error::Internal("disk".into()))?;
        let mut actual = Vec::new();
        for i in 0..disk.num_chunks {
            let page = disk.read_chunk(i)?;
            for u in page.start_node..page.start_node + page.num_nodes {
                actual.extend(page.neighbors_of_global(u).0.iter().map(|&v| (u, v)));
            }
        }
        assert_eq!(actual, links);
    }
    Ok(())
}
