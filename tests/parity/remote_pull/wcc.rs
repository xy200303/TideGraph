//! Local forest reduction over real Flight streams. No TG reference
//! algorithm is needed for the chain, hub and isolated-node fixtures.
use super::{Engine, Mesh, Result, tg};

/// The first two rings are joined by four arcs using three mirror slots.
/// The third ring has no path to them. Changing ring size adds no mirrors.
pub(super) fn check_processes(
    cluster: &tg::ClusterHandle,
    graph: &tg::Graph,
    width: u32,
) -> Result<()> {
    let before = cluster.wcc_stats();
    let labels = graph.wcc_on(cluster.engine())?;
    assert_eq!(labels.len(), (3 * width) as usize);
    for (i, &id) in labels.iter().enumerate() {
        assert_eq!(id, u32::from(i >= (2 * width) as usize));
    }
    let after = cluster.wcc_stats();
    let bytes = after.value_bytes - before.value_bytes;
    assert_eq!(after.mirror_nodes - before.mirror_nodes, 3);
    assert_eq!(after.result_pages - before.result_pages, 3);
    assert_eq!(bytes, 12 * u64::from(width) + 24);
    assert_eq!(cluster.release_failures(), 0);
    eprintln!(
        "WCC across three processes: {} nodes, {bytes} value bytes",
        labels.len()
    );
    Ok(())
}

#[test]
fn diameter_and_parallel_edges_do_not_increase_result_traffic() -> Result<()> {
    let m = 65_537u32;
    let n = 3 * m - 1;
    let mesh = Mesh::new("wcc-long-chain", false)?;
    let mut edges = Vec::with_capacity(n as usize + 1024);
    for u in 0..n - 2 {
        edges.push((u, u + 1, 1.));
    }
    for pass in 1..=2 {
        if pass == 2 {
            edges.extend(std::iter::repeat_n((m - 1, m, 2.), 1024));
        }
        let graph = tg::import_edges(Some(n as usize), &edges, true)?;
        let labels = graph.wcc_on(mesh.cluster.engine())?;
        assert!(labels[..n as usize - 1].iter().all(|&id| id == 0));
        assert_eq!(labels[n as usize - 1], 1);
        let stats = mesh.cluster.wcc_stats();
        assert_eq!(stats.partitions, 3 * pass);
        assert_eq!(stats.owned_nodes, n as u64 * pass);
        assert_eq!(stats.mirror_nodes, 2 * pass);
        // Each worker returns a full page and a tail. In the final
        // partition, that tail consists of just a remote source.
        assert_eq!(stats.result_pages, 6 * pass);
        assert_eq!(stats.value_bytes, (4 * n as u64 + 16) * pass);
        assert_eq!(mesh.cluster.release_failures(), 0);
        mesh.verify_traffic();
        eprintln!(
            "WCC chain: {n} nodes, {} edges, cumulative {stats:?}",
            edges.len()
        );
    }
    Ok(())
}

#[test]
fn empty_owner_and_mixed_workers_keep_dense_global_ids() -> Result<()> {
    let tiny = Mesh::new("wcc-empty-owner", false)?;
    let graph = tg::import_edges(Some(2), &[(1, 0, 1.)], true)?;
    assert_eq!(graph.wcc_on(tiny.cluster.engine())?.as_slice(), &[0, 0]);
    let stats = tiny.cluster.wcc_stats();
    assert_eq!(
        (stats.result_pages, stats.mirror_nodes, stats.value_bytes),
        (3, 1, 16)
    );
    tiny.verify_traffic();

    let m = 513;
    let n = m * 3;
    // Every non-isolated vertex belongs to an even or odd component.
    // Hubs in ranks 0 and 2 receive edges from all workers.
    let mut edges = Vec::new();
    for u in 0..n - 1 {
        let hub = if u % 2 == 0 { 0 } else { 2 * m + 1 };
        edges.push((u, hub, 1.));
        edges.push((hub, u, 2.));
        edges.push((u, hub, 3.));
        if u >= 2 {
            edges.push((u, u - 2, 4.));
        }
    }
    let graph = tg::import_edges(Some(n as usize), &edges, true)?;
    let expected: Vec<u32> = (0..n - 1).map(|u| u % 2).chain([2]).collect();
    let local = tg::register_inproc_cluster_with_engine(3, Some("wcc-gpu"), Engine::GpuWgpu)?;
    if !tg::has_wgpu_backend() {
        let err = graph.wcc_on(local.engine());
        assert!(local.unregister());
        assert!(matches!(err, Err(tg::Error::BackendNotAvailable { .. })));
        eprintln!("No physical wgpu device, explicit WCC rejected");
        return Ok(());
    }
    let labels = graph.wcc_on(local.engine());
    assert!(local.unregister());
    assert_eq!(labels?, expected);
    let mixed = Mesh::with_engines(
        "wcc-mixed",
        false,
        [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
    )?;
    let prefix = mixed.root.join("wcc");
    graph.export_ipc(&prefix)?;
    let lazy = tg::import_ipc(&prefix, 128, tg::LoadMode::Lazy)?;
    for g in [&graph, &lazy] {
        assert_eq!(g.wcc_on(mixed.cluster.engine())?, expected);
    }
    mixed.verify_traffic();
    eprintln!(
        "Physical wgpu WCC and mixed Flight: {:?}",
        mixed.cluster.wcc_stats()
    );
    Ok(())
}
