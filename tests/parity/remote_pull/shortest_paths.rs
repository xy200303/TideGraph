use super::{Engine, Mesh, Result, tg};

// Four active cut edges collapse to two IDs. A third partition has an
// incoming path to the source but no reachable vertex from that source.
fn fixture() -> Result<tg::Graph> {
    tg::import_edges(
        Some(8),
        &[
            (0, 1, 1.),
            (0, 2, 2.),
            (1, 3, 4.),
            (1, 4, 7.),
            (2, 3, 5.),
            (2, 4, 1.),
            (3, 5, 0.),
            (4, 5, 1.),
            (5, 5, 0.),
            (6, 0, 1.),
        ],
        true,
    )
}

pub(super) fn check_cut(c: &tg::ClusterHandle, remote: bool) -> Result<()> {
    let graph = fixture()?;
    let before = c.pull_stats();
    let inf = u32::MAX;
    assert_eq!(graph.bfs_on(0, c.engine())?, [0, 1, 1, 2, 2, 3, inf, inf]);
    let bfs = c.pull_stats();
    assert_eq!(bfs.rounds - before.rounds, 4);
    assert_eq!(bfs.boundary_batches - before.boundary_batches, 1);
    assert_eq!(bfs.boundary_value_bytes - before.boundary_value_bytes, 8);
    assert_eq!(bfs.peer_requests - before.peer_requests, u64::from(remote));
    assert_eq!(bfs.result_bytes - before.result_bytes, 32);
    eprintln!(
        "W5 BFS: 8 ID bytes, {} / {} peer bytes",
        bfs.peer_tx_bytes - before.peer_tx_bytes,
        bfs.peer_rx_bytes - before.peer_rx_bytes
    );

    assert_eq!(
        graph.sssp_on(0, 1., c.engine())?,
        [0., 1., 2., 5., 3., 4., f32::INFINITY, f32::INFINITY]
    );
    let weighted = c.pull_stats();
    assert_eq!(weighted.rounds - bfs.rounds, 4);
    assert_eq!(weighted.boundary_batches - bfs.boundary_batches, 1);
    assert_eq!(weighted.boundary_value_bytes - bfs.boundary_value_bytes, 16);
    assert_eq!(
        weighted.peer_requests - bfs.peer_requests,
        u64::from(remote)
    );
    assert_eq!(weighted.result_bytes - bfs.result_bytes, 32);
    eprintln!(
        "W5 SSSP: 16 value bytes, {} / {} peer bytes",
        weighted.peer_tx_bytes - bfs.peer_tx_bytes,
        weighted.peer_rx_bytes - bfs.peer_rx_bytes
    );

    let (a, b) = std::thread::scope(|scope| {
        let a = scope.spawn(|| graph.bfs_on(0, c.engine()));
        let b = graph.bfs_on(6, c.engine());
        (
            a.join()
                .unwrap_or_else(|_| Err(tg::Error::Internal("concurrent BFS panicked".into()))),
            b,
        )
    });
    assert_eq!(a?, [0, 1, 1, 2, 2, 3, inf, inf]);
    assert_eq!(b?, [1, 2, 2, 3, 3, 4, 0, inf]);
    let after = c.pull_stats();
    assert_eq!(after.boundary_batches - weighted.boundary_batches, 3);
    assert_eq!(
        after.boundary_value_bytes - weighted.boundary_value_bytes,
        20
    );
    assert_eq!(
        after.peer_requests - weighted.peer_requests,
        3 * u64::from(remote)
    );
    assert_eq!(c.release_failures(), 0);
    Ok(())
}

#[test]
fn paths_exchange_only_active_cut_targets() -> Result<()> {
    let c = tg::register_inproc_cluster_with_engine(3, Some("paths-inproc"), Engine::Cpu)?;
    check_cut(&c, false)?;
    assert!(c.unregister());
    let mesh = Mesh::new("paths-cut", false)?;
    check_cut(&mesh.cluster, true)?;
    mesh.verify_traffic();
    if tg::has_wgpu_backend() {
        let mixed = Mesh::with_engines(
            "paths-cut-mixed",
            false,
            [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
        )?;
        check_cut(&mixed.cluster, true)?;
        mixed.verify_traffic();
    }
    Ok(())
}

#[test]
fn paged_superhub_uses_the_tail_once() -> Result<()> {
    let width = 65537u32;
    let edges: Vec<_> = (width..2 * width)
        .map(|v| (0, v, (v - width) as f32))
        .collect();
    let g = tg::import_edges(Some(3 * width as usize), &edges, true)?;
    let mesh = Mesh::new("paths-pages", false)?;
    let c = &mesh.cluster;
    let hops = g.bfs_on(0, c.engine())?;
    let costs = g.sssp_on(0, 1., c.engine())?;
    for i in 0..3 * width {
        let (b, d) = if i == 0 {
            (0, 0.)
        } else if (width..2 * width).contains(&i) {
            (1, (i - width) as f32)
        } else {
            (u32::MAX, f32::INFINITY)
        };
        assert_eq!((hops[i as usize], costs[i as usize]), (b, d));
    }
    let stats = c.pull_stats();
    assert_eq!(
        (
            stats.peer_requests,
            stats.boundary_batches,
            stats.boundary_value_bytes
        ),
        (4, 4, 12 * u64::from(width))
    );
    mesh.verify_traffic();
    Ok(())
}

#[test]
fn shorter_cross_partition_path_reopens_a_visited_target() -> Result<()> {
    let tiny = 2f32.powi(-26);
    let g = tg::import_edges(
        Some(6),
        &[
            (0, 4, 3. * tiny),
            (0, 2, tiny),
            (2, 4, tiny),
            (4, 5, 0.),
            (5, 4, 0.),
        ],
        true,
    )?;
    let check = |mesh: Mesh| -> Result<()> {
        assert_eq!(
            g.sssp_on(0, 1., mesh.cluster.engine())?,
            [0., f32::INFINITY, tiny, f32::INFINITY, 2. * tiny, 2. * tiny]
        );
        assert_eq!(mesh.cluster.release_failures(), 0);
        mesh.verify_traffic();
        Ok(())
    };
    check(Mesh::new("sssp-precise", false)?)?;
    if tg::has_wgpu_backend() {
        check(Mesh::with_engines(
            "sssp-precise-mixed",
            false,
            [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
        )?)?;
    }
    Ok(())
}
