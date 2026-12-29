//! A three-worker mesh and a separate-process run enforce the same
//! symmetric subscription counts. Compare the numeric payload and real RPCs.
use super::{Engine, Mesh, Result, tg};

pub(super) fn check_processes(c: &tg::ClusterHandle, g: &tg::Graph) -> Result<()> {
    let before = c.pull_stats();
    assert_eq!(g.k_core_on(c.engine())?, g.k_core_on(Engine::Cpu)?);
    let expected = g.lpa_on(2, Engine::Cpu)?;
    let got = g.lpa_on(2, c.engine())?;
    assert_eq!(got.labels, expected.labels);
    assert!((got.modularity - expected.modularity).abs() < 1e-8);
    let after = c.pull_stats();
    let phases = after.rounds - before.rounds + 1;
    assert!(phases <= 8, "partition-local peeling took {phases} phases");
    assert_eq!(after.peer_requests - before.peer_requests, phases * 2);
    assert_eq!(
        after.boundary_value_bytes - before.boundary_value_bytes,
        phases * 16
    );
    assert_eq!(
        after.result_bytes - before.result_bytes,
        g.num_nodes() as u64 * 16
    );
    assert_eq!(c.release_failures(), 0);
    eprintln!(
        "K-core and LPA across three processes: {} nodes, {phases} phases, 16 boundary bytes per phase",
        g.num_nodes()
    );
    Ok(())
}

fn check_star(mesh: &Mesh) -> Result<()> {
    let c = &mesh.cluster;
    let mut edges = vec![(0, 0, 2.), (2, 2, 1.)];
    for u in 1..8 {
        edges.extend([(0, u, 5.), (u, 0, 3.), (0, u, 2.)]);
    }
    // One hub and seven leaves, one isolate. A self-loop never adds a
    // neighbor. Each non-owner rank requests the hub once.
    let g = tg::import_edges(Some(9), &edges, true)?;
    assert_eq!(g.k_core_on(c.engine())?, [1, 1, 1, 1, 1, 1, 1, 1, 0]);
    let first = c.pull_stats();
    assert_eq!(
        (
            first.rounds,
            first.boundary_batches,
            first.boundary_value_bytes,
            first.result_bytes
        ),
        (2, 8, 56, 36)
    );
    mesh.verify_traffic();
    let got = g.lpa_on(1, c.engine())?;
    // Round 1: hub selects node 1, all seven leaves select hub 0.
    assert_eq!(got.labels, [0, 1, 1, 1, 1, 1, 1, 1, 2]);
    assert_eq!(got.num_communities, 3);
    let want = 3. / 73. - (37f64 / 73.).powi(2) - (36f64 / 73.).powi(2);
    assert!(
        (got.modularity - want).abs() < 1e-8,
        "{} vs {want}",
        got.modularity
    );
    let stats = c.pull_stats();
    assert_eq!(
        (
            stats.rounds,
            stats.peer_requests,
            stats.boundary_value_bytes,
            stats.result_bytes
        ),
        (3, 16, 112, 144)
    );
    assert_eq!(c.release_failures(), 0);
    mesh.verify_traffic();
    Ok(())
}

#[test]
fn symmetric_slots_and_final_labels_match_in_mixed_mesh() -> Result<()> {
    check_star(&Mesh::new("neighbors-cpu", false)?)?;
    if tg::has_wgpu_backend() {
        check_star(&Mesh::with_engines(
            "neighbors-mixed",
            false,
            [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
        )?)?;
    }
    Ok(())
}

#[test]
fn one_way_tail_is_exact_and_empty_owners_send_no_pages() -> Result<()> {
    let mesh = Mesh::new("neighbor-pages", false)?;
    let c = &mesh.cluster;
    let tiny = tg::import_edges(Some(2), &[(1, 1, 2.)], true)?;
    assert_eq!(tiny.k_core_on(c.engine())?, [0, 0]);
    let tiny_result = tiny.lpa_on(3, c.engine())?;
    assert_eq!(tiny_result.labels, [0, 1]);
    assert_eq!(tiny_result.modularity, 0.);
    let start = c.pull_stats();
    assert_eq!(start.peer_requests, 0);
    let width = 65_537u32;
    let edges: Vec<_> = (0..width).map(|i| (i, 2 * width - i - 1, 1.)).collect();
    let graph = tg::import_edges(Some(3 * width as usize), &edges, true)?;
    let core = graph.k_core_on(c.engine())?;
    assert!(core[..2 * width as usize].iter().all(|&x| x == 1));
    assert!(core[2 * width as usize..].iter().all(|&x| x == 0));
    let labels = graph.lpa_on(1, c.engine())?;
    let cpu = graph.lpa_on(1, Engine::Cpu)?;
    assert_eq!(labels.labels, cpu.labels);
    assert!((labels.modularity - cpu.modularity).abs() < 1e-8);
    let end = c.pull_stats();
    assert_eq!(end.peer_requests - start.peer_requests, 12);
    assert_eq!(
        end.boundary_value_bytes - start.boundary_value_bytes,
        24 * u64::from(width)
    );
    assert_eq!(end.result_bytes - start.result_bytes, 48 * u64::from(width));
    mesh.verify_traffic();
    Ok(())
}
