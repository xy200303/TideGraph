//! Separate integration binary so no other test can pre-initialize the process registry.
use tidegraph as tg;

#[test]
fn cold_start_registry_includes_cpu_without_a_graph() -> tg::Result<()> {
    let before = tg::list_backends();
    for name in ["cpu", "cpu_simd", "cpu_roaring"] {
        assert!(before.iter().any(|b| b.name == name && b.available));
    }
    assert!(tg::global_registry().has_named_backend("cpu"));
    let wgpu = before
        .iter()
        .find(|p| p.name == "wgpu")
        .ok_or_else(|| tg::Error::Internal("wgpu not listed".into()))?;
    assert_eq!(wgpu.generation, u64::from(cfg!(feature = "gpu")));
    assert_eq!(wgpu.has_shard, cfg!(feature = "gpu"));
    assert!(!wgpu.kernel_ops.contains(&"map_edges".to_owned()));
    assert!(
        before
            .iter()
            .any(|p| p.name == "cpu_simd" && p.kernel_ops.contains(&"map_edges".to_owned()))
    );
    assert_eq!(
        before
            .iter()
            .filter(|b| b.name.starts_with("cpu") && b.generation == 1)
            .count(),
        3
    );
    let json = tg::list_backends_json()?;
    let _graph = tg::import_edges(Some(1), &[], false)?;
    assert_eq!(json, tg::list_backends_json()?);
    Ok(())
}

#[test]
fn cuda_only_advertises_native_kernels() {
    let registry = tg::global_registry();
    let engine = tg::Engine::GpuCuda;
    let before = registry.list_backends();
    let cuda = before.iter().find(|b| b.name == "cuda");
    assert!(cuda.is_some_and(|backend| {
        backend.analytics_ops.is_empty()
            && !backend
                .kernel_ops
                .iter()
                .any(|name| name == tg::KernelOp::CustomEdgeKernel.as_str())
            && backend
                .kernel_ops
                .iter()
                .any(|name| name == tg::KernelOp::CosineKnn.as_str())
    }));
    for backing in [tg::BackingKind::InMemory, tg::BackingKind::DiskScanned] {
        for op in tg::AnalyticsOp::ALL {
            assert!(
                matches!(registry.resolve_analytics(&engine, op, backing, 1, None),
                    Err(tg::Error::BackendUnsupported { backend, .. }) if backend == "cuda"
                )
            );
        }
    }
    assert!(
        matches!(registry.resolve_kernel(&engine, tg::KernelOp::CustomEdgeKernel, 1, 1),
            Err(tg::Error::BackendUnsupported { backend, .. }) if backend == "cuda"
        )
    );
    assert!(
        matches!(registry.resolve_shard_plugin(&engine, tg::ShardOp::Pull, 1),
            Err(tg::Error::BackendNotAvailable { backend, .. }) if backend == "cuda"
        )
    );
}
