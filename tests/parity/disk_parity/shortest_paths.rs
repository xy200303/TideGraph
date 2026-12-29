use super::{Engine, Result, tg};

// Exact binary fractions. A direct edge is improved by less than 1e-7
// after the first frontier has run. Check propagation through zero weights,
// both regular rows and a cooperative GPU row, and a very distant bucket.
#[test]
fn strict_relaxation_and_sparse_bucket_range() -> Result<()> {
    let tiny = 2f32.powi(-26);
    let n = 4200;
    let mut edges = vec![
        (0, 1400, tiny),
        (0, 2800, tiny * 3.),
        (0, 2801, tiny * 3.),
        (1400, 2800, tiny),
        (1400, 2801, tiny),
        (2800, 2802, 0.),
        (2801, 2803, 0.),
        (2803, 2801, 0.),
        (0, 1398, f32::MAX),
        (1398, 1399, 0.),
    ];
    edges.extend((1..=128).map(|u| (u, 2800, 1.)));
    let mut expected = vec![f32::INFINITY; n];
    expected[0] = 0.;
    expected[1400] = tiny;
    expected[2800..2804].fill(2. * tiny);
    expected[1398..1400].fill(f32::MAX);
    let graph = tg::import_edges(Some(n), &edges, true)?;
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("paths");
    graph.export_ipc(&prefix)?;
    let disk = tg::import_ipc(&prefix, 1024, tg::LoadMode::Lazy)?;
    let mesh = tg::register_inproc_cluster_with_engine(3, Some("sssp-strict"), Engine::Cpu)?;
    let check = |g: &tg::Graph, delta: f32, engine: Engine| -> Result<()> {
        let got = g.sssp_on(0, delta, engine.clone())?;
        assert_eq!(got.len(), n);
        for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "{engine:?} step {delta} vertex {i}");
        }
        Ok(())
    };
    for delta in [0., 1., tiny / 2., f32::MIN_POSITIVE] {
        check(&graph, delta, Engine::Cpu)?;
    }
    for g in [&graph, &disk] {
        check(g, 0., Engine::Cpu)?;
        check(g, 1., mesh.engine())?;
        if tg::has_wgpu_backend() {
            check(g, 1., Engine::GpuWgpu)?;
        }
    }
    assert!(mesh.unregister());
    if tg::has_wgpu_backend() {
        let gpu =
            tg::register_inproc_cluster_with_engine(3, Some("sssp-strict-wgpu"), Engine::GpuWgpu)?;
        check(&graph, 1., gpu.engine())?;
        assert!(gpu.unregister());
    }
    for delta in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            graph.sssp_on(0, delta, Engine::Cpu),
            Err(tg::Error::InvalidArgument(_))
        ));
    }
    if tg::has_wgpu_backend() {
        let single = tg::import_edges(Some(1), &[(0, 0, -1.)], true)?;
        let path = root.join("single");
        single.export_ipc(&path)?;
        let bad = tg::import_ipc(&path, 1, tg::LoadMode::Lazy)?;
        assert!(matches!(
            bad.sssp_on(0, 1., Engine::GpuWgpu),
            Err(tg::Error::InvalidArgument(_))
        ));
    }
    drop(disk);
    std::fs::remove_dir_all(root)?;
    Ok(())
}
