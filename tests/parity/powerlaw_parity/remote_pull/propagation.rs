use super::{Engine, Mesh, Result, tg};
use tg::{KernelExpr, NodeSide, PropagateDirection, PropagateSpec};

pub(super) fn check_directions(cluster: &tg::ClusterHandle) -> Result<()> {
    use PropagateDirection::*;
    let edges = [
        (0, 2, 1.),
        (0, 3, 1.),
        (1, 3, 1.),
        (2, 4, 1.),
        (4, 0, 1.),
        (5, 0, 1.),
    ];
    let graph = tg::import_edges(Some(6), &edges, true)?;
    for (direction, mirrors, pairs) in [(OutToIn, 5, 3), (InToOut, 4, 3), (Undirected, 9, 6)] {
        let mut values: Vec<f32> = (1..=18).map(|x| x as f32).collect();
        let spec = PropagateSpec::new(
            values.clone(),
            KernelExpr::CurrentState { side: NodeSide::U },
        )
        .with_direction(direction)
        .with_channels(3)
        .with_max_iters(4);
        for _ in 0..4 {
            let mut next = vec![0.; 18];
            for &(u, v, _) in &edges {
                let (u, v) = (u as usize, v as usize);
                for c in 0..3 {
                    if direction != InToOut {
                        next[3 * v + c] += values[3 * u + c];
                    }
                    if direction != OutToIn {
                        next[3 * u + c] += values[3 * v + c];
                    }
                }
            }
            values = next;
        }
        let start = cluster.pull_stats();
        let result = graph.propagate_on(&spec, cluster.engine())?;
        let end = cluster.pull_stats();
        assert_eq!(result.states, values, "{direction:?}");
        assert_eq!(result.iterations, 4);
        assert_eq!(
            end.boundary_value_bytes - start.boundary_value_bytes,
            3 * mirrors * 3 * 4
        );
        assert_eq!(end.boundary_batches - start.boundary_batches, 3 * pairs);
        assert_eq!(end.peer_requests - start.peer_requests, 3 * pairs);
        assert_eq!(end.result_bytes - start.result_bytes, 72);
        eprintln!(
            "propagation {direction:?} 4 rounds, {} boundary bytes, {} peer pages",
            end.boundary_value_bytes - start.boundary_value_bytes,
            end.peer_requests - start.peer_requests
        );
    }
    let local = PropagateSpec::new(vec![1.; 6], KernelExpr::CurrentState { side: NodeSide::V })
        .with_max_iters(4);
    let before = cluster.pull_stats();
    let got = graph.propagate_on(&local, cluster.engine())?;
    let after = cluster.pull_stats();
    assert_eq!(got.states, [16., 0., 1., 16., 1., 0.]);
    assert_eq!(got.iterations, 4);
    assert_eq!(before.peer_requests, after.peer_requests);
    assert_eq!(before.boundary_value_bytes, after.boundary_value_bytes);
    Ok(())
}

#[test]
fn propagation_direct_pages_in_all_directions() -> Result<()> {
    let mesh = Mesh::new("prop-directions", false)?;
    check_directions(&mesh.cluster)?;
    mesh.verify_traffic();
    if tg::has_wgpu_backend() {
        let mixed = Mesh::with_engines(
            "prop-directions-mixed",
            false,
            [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
        )?;
        check_directions(&mixed.cluster)?;
        mixed.verify_traffic();
    }
    Ok(())
}

#[test]
fn propagation_splits_a_multichannel_boundary_inside_a_row() -> Result<()> {
    let width = 65536 / 3 + 2u32;
    let n = 3 * width as usize;
    let edges: Vec<_> = (0..width)
        .flat_map(|i| [(i, i, 1.), (i, width, 1.)])
        .collect();
    let graph = tg::import_edges(Some(n), &edges, true)?;
    let mut init = vec![0.; n * 3];
    for row in init.as_chunks_mut::<3>().0.iter_mut().take(width as usize) {
        row.copy_from_slice(&[1., 2., 3.]);
    }
    let spec = PropagateSpec::new(init, KernelExpr::CurrentState { side: NodeSide::U })
        .with_channels(3)
        .with_max_iters(2);
    let mesh = Mesh::new("prop-rows", false)?;
    let out = graph.propagate_on(&spec, mesh.cluster.engine())?;
    assert_eq!(out.iterations, 2);
    let mut expected = spec.init_state;
    let start = width as usize * 3;
    expected[start..start + 3].copy_from_slice(&[
        width as f32,
        2. * width as f32,
        3. * width as f32,
    ]);
    assert_eq!(out.states, expected);
    let stats = mesh.cluster.pull_stats();
    assert_eq!((stats.peer_requests, stats.boundary_batches), (2, 2));
    assert_eq!(stats.boundary_value_bytes, 12 * u64::from(width));
    assert_eq!(stats.result_bytes, n as u64 * 12);
    mesh.verify_traffic();
    Ok(())
}

#[test]
fn propagation_rounds_balance_worker_traffic() -> Result<()> {
    let mesh = Mesh::new("propagate-round-accounting", false)?;
    let edges = [
        (0, 2, 1.),
        (0, 3, 1.),
        (1, 3, 1.),
        (2, 4, 1.),
        (4, 0, 1.),
        (5, 0, 1.),
    ];
    let graph = tg::import_edges(Some(6), &edges, true)?;
    let mut counts = Vec::new();
    for rounds in [1, 3] {
        let spec = PropagateSpec::new(vec![1.; 12], KernelExpr::CurrentState { side: NodeSide::U })
            .with_channels(2)
            .with_max_iters(rounds);
        let expected = graph.propagate_on(&spec, Engine::Cpu)?;
        let start = mesh.cluster.stats();
        let base = mesh.cluster.pull_stats();
        let actual = graph.propagate_on(&spec, mesh.cluster.engine())?;
        let end = mesh.cluster.stats();
        let stats = mesh.cluster.pull_stats();
        let extra = u64::from(rounds - 1);
        assert_eq!(stats.boundary_batches - base.boundary_batches, 3 * extra);
        assert_eq!(
            stats.boundary_value_bytes - base.boundary_value_bytes,
            5 * 2 * 4 * extra
        );
        assert_eq!(stats.peer_requests - base.peer_requests, 3 * extra);
        assert_eq!(stats.result_bytes - base.result_bytes, 6 * 2 * 4);
        assert_eq!(actual.states, expected.states);
        assert_eq!(actual.iterations, rounds);
        mesh.verify_traffic();
        counts.push(end.messages_sent - start.messages_sent);
    }
    // Setup and release each run once. Two extra rounds issue one call per owner.
    assert_eq!(counts[1] - counts[0], 6);
    Ok(())
}

#[test]
fn propagation_owner_rows_and_small_cross_partition_cut() -> Result<()> {
    let mesh = Mesh::new("propagate-sparse-cut", false)?;
    let n = 12_288;
    let channels = 16;
    let mut edges: Vec<_> = (0..n as u32).map(|u| (u, (u + 1) % n as u32, 1.)).collect();
    for base in [0, 4096, 8192] {
        edges.extend((1..=65).map(|u| (base + u, base, 1.)));
    }
    let graph = tg::import_edges(Some(n), &edges, true)?;
    let initial: Vec<_> = (0..n * channels).map(|i| (i % 31) as f32).collect();
    let mut expected = vec![0.; initial.len()];
    for &(u, v, _) in &edges {
        for c in 0..channels {
            expected[v as usize * channels + c] += initial[u as usize * channels + c];
        }
    }
    let spec = PropagateSpec::new(initial, KernelExpr::CurrentState { side: NodeSide::U })
        .with_channels(channels)
        .with_max_iters(1);
    let before = mesh.cluster.stats();
    let out = graph.propagate_on(&spec, mesh.cluster.engine())?;
    assert_eq!(out.states, expected);
    let after = mesh.cluster.stats();
    // Even including topology installation and cleanup, the new request
    // stream is smaller than the old broadcasting of numeric columns alone.
    let sent = after.tx_bytes - before.tx_bytes;
    let received = after.rx_bytes - before.rx_bytes;
    assert!(sent < (3 * n * (channels + 3) * 4) as u64);
    eprintln!(
        "propagation sparse cut sent={sent} received={received} calls={}",
        after.messages_sent - before.messages_sent
    );
    mesh.verify_traffic();

    let mut spec = spec;
    spec.max_iters = 3;
    let base = mesh.cluster.pull_stats();
    for _ in 1..3 {
        let mut next = vec![0.; n * channels];
        for &(u, v, _) in &edges {
            for c in 0..channels {
                next[v as usize * channels + c] += expected[u as usize * channels + c];
            }
        }
        expected = next;
    }
    let longer = graph.propagate_on(&spec, mesh.cluster.engine())?;
    assert_eq!(longer.states, expected);
    assert_eq!(longer.iterations, 3);
    let traffic = mesh.cluster.pull_stats();
    let end = mesh.cluster.stats();
    let more_tx = (end.tx_bytes - after.tx_bytes).abs_diff(sent);
    let more_rx = (end.rx_bytes - after.rx_bytes).abs_diff(received);
    assert_eq!(traffic.boundary_batches - base.boundary_batches, 6);
    assert_eq!(traffic.peer_requests - base.peer_requests, 6);
    assert_eq!(
        traffic.boundary_value_bytes - base.boundary_value_bytes,
        384
    );
    assert_eq!(
        traffic.result_bytes - base.result_bytes,
        4 * n as u64 * channels as u64
    );
    // Two more steps should be independent of the 786,432-byte result.
    assert!(more_tx < 8192 && more_rx < 8192);
    eprintln!(
        "propagation sparse cut +2 rounds controller={more_tx}/{more_rx} peer={}/{}",
        traffic.peer_tx_bytes - base.peer_tx_bytes,
        traffic.peer_rx_bytes - base.peer_rx_bytes
    );
    mesh.verify_traffic();

    // The third worker owns zero rows and must participate in the reduction.
    let tiny = tg::import_edges(Some(2), &[(0, 1, 1.)], true)?;
    let spec = PropagateSpec::new(vec![2., 3.], KernelExpr::CurrentState { side: NodeSide::U })
        .with_max_iters(1);
    assert_eq!(
        tiny.propagate_on(&spec, mesh.cluster.engine())?.states,
        [0., 2.]
    );
    mesh.verify_traffic();
    Ok(())
}
