use super::*;
use crate::{Resource::Host, ResourceBudget, snapshot::GraphSnapshot};
use petgraph::{
    Direction,
    visit::{EdgeRef, IntoEdgesDirected, IntoNeighborsDirected},
};
use std::sync::Barrier;

fn graph() -> Result<CsrGraph> {
    // Empty rows and columns, a self-loop and two distinct parallel edges.
    CsrGraph::new(
        6,
        vec![0, 1, 2, 2, 4, 4, 5],
        vec![4, 1, 4, 4, 4],
        vec![1., 2., 3., 4., 5.],
    )
}

fn raw(usable: usize) -> Option<usize> {
    Some((usable * 5).div_ceil(4))
}

fn bounded() -> Result<(CsrGraph, Arc<ResourceBudget>, usize, usize)> {
    let graph = graph()?;
    let base = graph.estimated_heap_bytes();
    let bytes = graph.incoming_csc_bytes()?;
    let budget = ResourceBudget::new("csc", [(Host, 1024)]);
    budget.set_limit(Host, raw(base + bytes))?;
    let graph = graph.retain_import_quota(budget.reserve(&[(Host, base)])?)?;
    Ok((graph, budget, base, bytes))
}

#[test]
fn one_cold_build_eight_readers_and_release_after_graph_drop() -> Result<()> {
    let (graph, budget, base, bytes) = bounded()?;
    let start = Barrier::new(8);
    let readers = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    graph.incoming_csc()
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| Error::Internal("index reader panicked".into()))?
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let index = &readers[0];
    assert!(readers.iter().all(|r| Arc::ptr_eq(index, r)));
    assert_eq!(index.indptr, [0, 0, 1, 1, 1, 5, 5]);
    assert_eq!(index.in_degrees, [0, 1, 0, 0, 4, 0]);
    assert_eq!(index.srcs, [1, 0, 3, 3, 5]);
    assert_eq!(index.edge_ids, [1, 0, 2, 3, 4]);
    assert_eq!(index.storage_bytes(), bytes);
    assert_eq!(graph.estimated_heap_bytes(), base + bytes);
    assert_eq!(budget.usage(Host)?.peak_bytes, base + bytes);
    assert_eq!(budget.usage(Host)?.resident_bytes, base + bytes);
    assert_eq!(budget.release_idle_csc(bytes)?, 0);
    assert!(graph.clone().cached_incoming_csc().is_none());
    drop(graph);
    assert_eq!(budget.usage(Host)?.reserved_bytes, bytes);
    assert_eq!(index.edge_ids[4], 4);
    drop(readers);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn optional_growth_cannot_displace_an_index_and_mandatory_work_rechecks_pressure() -> Result<()> {
    let (graph, budget, base, bytes) = bounded()?;
    let owner = graph.incoming_csc()?;
    let weak = Arc::downgrade(&owner);
    assert_eq!(budget.plannable_host_bytes(Some(1024))?, Some(0));
    assert!(budget.reserve(&[(Host, 1)]).is_err());
    drop(owner);
    assert_eq!(budget.plannable_host_bytes(Some(1024))?, Some(bytes));
    assert!(budget.reserve_spare(&[(Host, 1)], || []).is_err());
    assert!(budget.reserve(&[(Host, bytes + 1)]).is_err());
    assert!(weak.upgrade().is_some());
    let mut probes = 0;
    let reservation = budget.reserve_measured(&[(Host, bytes)], || {
        probes += 1;
        [(Host, 1024)]
    })?;
    assert_eq!(probes, 2);
    assert!(weak.upgrade().is_none());
    assert!(graph.cached_incoming_csc().is_none());
    assert_eq!(budget.usage(Host)?.resident_bytes, base);
    drop(reservation);
    assert_eq!(graph.in_degree(4)?, 4);
    let mut probes = 0;
    let denied = budget.reserve_measured(&[(Host, bytes)], || {
        probes += 1;
        [(Host, if probes == 1 { 1024 } else { 0 })]
    });
    assert!(matches!(denied, Err(Error::BudgetExceeded { .. })));
    assert_eq!(probes, 2);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    Ok(())
}

#[test]
fn quota_failure_is_retryable_and_petgraph_retains_edge_identity() -> Result<()> {
    let (graph, budget, base, bytes) = bounded()?;
    budget.set_limit(Host, raw(base + bytes - 1))?;
    assert!(matches!(
        graph.incoming_csc(),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(graph.cached_incoming_csc().is_none());
    for warm in [false, true] {
        if warm {
            budget.set_limit(Host, raw(base + bytes))?;
        }
        let mut neighbors = (&graph).neighbors_directed(4, Direction::Incoming);
        assert_eq!(neighbors.len(), 4);
        assert_eq!(neighbors.next(), Some(0));
        assert_eq!(neighbors.len(), 3);
        assert_eq!(budget.release_idle_csc(bytes)?, 0);
        assert_eq!(neighbors.collect::<Vec<_>>(), [3, 3, 5]);
        let edges: Vec<_> = (&graph)
            .edges_directed(4, Direction::Incoming)
            .map(|e| (e.id(), e.source(), e.target(), *e.weight()))
            .collect();
        assert_eq!(
            edges,
            [(0, 0, 4, 1.), (2, 3, 4, 3.), (3, 3, 4, 4.), (4, 5, 4, 5.)]
        );
        assert_eq!(graph.cached_incoming_csc().is_some(), warm);
    }
    assert_eq!(budget.release_idle_csc(1)?, bytes);
    let snap = GraphSnapshot::from_base(Arc::new(graph), 0);
    budget.set_limit(Host, raw(base))?;
    let mut count = 0;
    let refused = snap.visit_incoming_row(4, |_, _, _, _, _| count += 1);
    assert!(matches!(refused, Err(Error::BudgetExceeded { .. })));
    assert_eq!(count, 0);
    budget.set_limit(Host, raw(base + bytes))?;
    snap.visit_incoming_row(4, |_, _, _, _, _| count += 1)?;
    assert_eq!(count, 4);
    Ok(())
}

#[test]
fn rectangular_tiles_do_not_publish_an_invalid_index() -> Result<()> {
    let graph = CsrGraph::new_tile(1, vec![0, 1], vec![7], vec![1.])?;
    assert!(matches!(
        graph.incoming_csc(),
        Err(Error::InvalidArgument(_))
    ));
    assert!(graph.cached_incoming_csc().is_none());
    let empty = CsrGraph::new(0, vec![0], Vec::new(), Vec::new())?;
    assert_eq!(empty.incoming_csc()?.indptr, [0]);
    Ok(())
}
