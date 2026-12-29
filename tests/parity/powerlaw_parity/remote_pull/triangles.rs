//! The same three remote vertices at different graph sizes. A worker
//! requesting the complete DAG, or one request per edge, fails the counters.
use super::{Engine, Mesh, Result, tg};

pub(super) fn check_cut(cluster: &tg::ClusterHandle, width: u32) -> Result<()> {
    let n = 3 * width;
    let t = 2 * width;
    let mut edges = vec![
        (0, width, 3.),
        (width, t, 1.),
        (t, 0, 2.),
        (0, width, 1.),
        (width, 0, 2.),
        (t, t, 1.),
    ];
    // Add only local stars. The triangle remains the sole closed triple.
    for base in [0, width, t] {
        edges.extend((2..width).map(|i| (base + 1, base + i, 1.)));
    }
    let graph = tg::import_edges(Some(n as usize), &edges, true)?;
    let before = cluster.pull_stats();
    let got = graph.triangles_on(cluster.engine())?;
    assert_eq!(got.total_triangles, 1);
    for i in 0..n as usize {
        let present = i.is_multiple_of(width as usize);
        assert_eq!(got.per_node_triangles[i], u64::from(present));
        assert_eq!(got.local_clustering[i], if present { 1. } else { 0. });
    }
    let after = cluster.pull_stats();
    // Six directed subscriptions. Equal degree gives 0 < width < 2*width.
    // Only the middle row is read (ordinal, length and one target).
    assert_eq!(after.rounds - before.rounds, 2);
    assert_eq!(after.peer_requests - before.peer_requests, 7);
    assert_eq!(after.boundary_batches - before.boundary_batches, 7);
    assert_eq!(after.boundary_value_bytes - before.boundary_value_bytes, 36);
    assert_eq!(
        after.result_bytes - before.result_bytes,
        12 * (u64::from(n) + 2)
    );
    assert_eq!(cluster.release_failures(), 0);
    eprintln!(
        "triangles {n} vertices, {} edges, 36 peer payload bytes, {} encoded request bytes, {} encoded response bytes",
        edges.len(),
        after.peer_tx_bytes - before.peer_tx_bytes,
        after.peer_rx_bytes - before.peer_rx_bytes
    );
    Ok(())
}

#[test]
fn only_selected_rows_cross_the_cut() -> Result<()> {
    let mesh = Mesh::new("triangle-cut", false)?;
    for width in [2, 8192] {
        check_cut(&mesh.cluster, width)?;
    }
    mesh.verify_traffic();
    if tg::has_wgpu_backend() {
        let mesh = Mesh::with_engines(
            "triangle-mixed",
            false,
            [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
        )?;
        check_cut(&mesh.cluster, 257)?;
        mesh.verify_traffic();
    }
    Ok(())
}

#[test]
fn many_origins_share_one_remote_row_and_empty_ranks_send_nothing() -> Result<()> {
    let mesh = Mesh::new("triangle-hubs", false)?;
    let c = &mesh.cluster;
    let tiny = tg::import_edges(Some(2), &[(1, 1, 1.)], true)?;
    assert_eq!(tiny.triangles_on(c.engine())?.total_triangles, 0);
    let before = c.pull_stats();
    assert_eq!(before.peer_requests, 0);
    let width = 65_537u32;
    let mut edges = vec![(width, 2 * width, 1.)];
    for u in 0..width {
        edges.extend([(u, width, 1.), (2 * width, u, 2.)]);
    }
    let graph = tg::import_edges(Some(3 * width as usize), &edges, true)?;
    let got = graph.triangles_on(c.engine())?;
    assert_eq!(got.total_triangles, u64::from(width));
    assert!(
        got.per_node_triangles[..width as usize]
            .iter()
            .all(|&x| x == 1)
    );
    for v in [width, 2 * width] {
        assert_eq!(got.per_node_triangles[v as usize], u64::from(width))
    }
    let after = c.pull_stats();
    // Two hub subscriptions span two pages. Four singletons and one
    // selected one-entry row suffice for all 65,537 sources.
    assert_eq!(after.peer_requests - before.peer_requests, 9);
    assert_eq!(
        after.boundary_value_bytes - before.boundary_value_bytes,
        4 * (2 * u64::from(width) + 4) + 12
    );
    assert_eq!(
        after.result_bytes - before.result_bytes,
        12 * (3 * u64::from(width) + 2)
    );
    mesh.verify_traffic();
    Ok(())
}
