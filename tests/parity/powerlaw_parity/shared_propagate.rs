use tidegraph::{
    self as tg, CsrGraph, Error, Graph, KernelExpr, NodeSide, PropagateSpec, Resource::Host,
    ResourceBudget, Result,
};

#[test]
fn state_capacity_is_independent_of_owner_count() -> Result<()> {
    // Make state dominate per-owner preparation, even for eleven owners.
    let n = 4096;
    let edges: Vec<_> = (1..66).flat_map(|v| [(v, 0, 1.), (0, v, 1.)]).collect();
    let slots = n * 2 * 2 * 4;
    let physical = |bytes: usize| (bytes * 5).div_ceil(4);
    let spec = PropagateSpec::new(
        (0..n).flat_map(|_| [1., 2.]).collect(),
        KernelExpr::CurrentState { side: NodeSide::U },
    )
    .with_channels(2)
    .with_max_iters(2);
    for parts in [1, 4, 11] {
        let cluster = tg::register_inproc_cluster(parts, Some(&format!("states-{parts}")))?;
        let csr = CsrGraph::from_edges(Some(n), &edges, true)?;
        let base = csr.estimated_heap_bytes();
        let budget = ResourceBudget::new("shared-rules", [(Host, 8 << 20)]);
        let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
        let _index = graph.as_csr()?.incoming_csc()?;
        let pinned = budget.usage(Host)?.reserved_bytes;
        // The owner descriptors are live in both runs. One extra channel
        // must add exactly two f32 columns, regardless of partition count.
        let single =
            PropagateSpec::new(vec![1.; n], KernelExpr::CurrentState { side: NodeSide::U })
                .with_max_iters(2);
        graph.propagate_on(&single, cluster.engine())?;
        let peak = budget.usage(Host)?.peak_bytes + slots / 2;
        budget.set_limit(Host, Some(physical(peak - 1)))?;
        assert!(matches!(
            graph.propagate_on(&spec, cluster.engine()),
            Err(Error::BudgetExceeded{requested_bytes,available_bytes:Some(left),..}) if requested_bytes == left + 1
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, pinned);
        budget.set_limit(Host, Some(physical(peak)))?;
        let out = graph.propagate_on(&spec, cluster.engine())?;
        assert_eq!(out.iterations, 2);
        // After two synchronous sums, each connected row has 65 length-two walks.
        for row in out.states.as_chunks::<2>().0.iter().take(66) {
            assert_eq!(*row, [65., 130.]);
        }
        assert!(out.states[132..].iter().all(|&x| x == 0.));
        assert_eq!(budget.usage(Host)?.peak_bytes, peak);
        assert_eq!(budget.usage(Host)?.reserved_bytes, pinned);
        assert_eq!(cluster.stats(), Default::default());
        cluster.unregister();
    }
    Ok(())
}

#[test]
fn propagation_worker_quota_is_checked_before_upload_and_dispatch() -> Result<()> {
    const CHILD: &str = "TG_TEST_PROPAGATE_WORKER_GPU";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "shared_propagate::propagation_worker_quota_is_checked_before_upload_and_dispatch",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    if !tg::has_wgpu_backend() {
        eprintln!("no physical wgpu adapter, worker device quota unmeasured");
        return Ok(());
    }
    let budget = tg_core::process_budget();
    let device = tg::Resource::Device(0);
    let g = tg::import_edges(Some(3), &[(0, 1, 1.)], true)?;
    let spec = PropagateSpec::new(
        vec![1., 2., 3.],
        KernelExpr::CurrentState { side: NodeSide::U },
    )
    .with_max_iters(1);
    let c =
        tg::register_inproc_cluster_with_engine(1, Some("propagate-quota"), tg::Engine::GpuWgpu)?;
    // 5 packed adjacency words, one weight, three placeholder words,
    // four three-word state buffers. Dispatch adds a 12-word uniform.
    for (limit, phase) in [(104, "propagate_shard"), (164, "propagate_step")] {
        budget.set_limit(device, Some(limit))?;
        let rejected = g.propagate_on(&spec, c.engine());
        assert!(
            matches!(&rejected,Err(Error::BackendUnsupported{algorithm,..}) if algorithm==phase),
            "{rejected:?}"
        );
        assert_eq!(budget.usage(device)?.reserved_bytes, 0);
    }
    budget.set_limit(device, Some(165))?;
    assert_eq!(g.propagate_on(&spec, c.engine())?.states, [0., 1., 0.]);
    assert_eq!(budget.usage(device)?.peak_bytes, 132);
    assert_eq!(budget.usage(device)?.reserved_bytes, 0);
    assert!(c.unregister());
    eprintln!("physical propagation device bytes: 84 resident + 48 dispatch, 132 peak");
    Ok(())
}

#[test]
fn explicit_wgpu_shards_do_not_switch_to_cpu() -> Result<()> {
    let edges: Vec<_> = (1..=65).map(|v| (v, 0, 1.)).collect();
    let graph = tg::import_edges(Some(68), &edges, true)?;
    let spec = PropagateSpec::new(vec![1.; 68], KernelExpr::CurrentState { side: NodeSide::U })
        .with_max_iters(1);
    let cluster =
        tg::register_inproc_cluster_with_engine(3, Some("propagate-wgpu"), tg::Engine::GpuWgpu)?;
    let result = graph.propagate_on(&spec, cluster.engine());
    assert_eq!(cluster.stats(), Default::default());
    cluster.unregister();
    if tg::has_wgpu_backend() {
        let out = result?;
        assert_eq!(out.iterations, 1);
        assert_eq!(out.states[0], 65.);
        assert_eq!(&out.states[1..], &[0.; 67]);
        eprintln!("propagate: three explicit wgpu owners matched the star reference");
    } else {
        assert!(matches!(
            result,
            Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
        ));
        eprintln!("propagate: explicit unavailable adapter rejected");
    }
    Ok(())
}
