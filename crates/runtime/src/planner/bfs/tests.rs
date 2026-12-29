use super::*;
use crate::GraphSource;
use tg_core::{
    CatalogSource, CsrGraph, LoadMode, Resource::Host, ResourceBudget, artifact::staging_dir,
    export_graph_ipc,
};

#[test]
fn measured_pressure_after_binding_changes_only_the_unopened_workspace() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("star");
    let n = 32_773;
    let edges: Vec<_> = (1..n as u32).map(|v| (0, v, 1.)).collect();
    export_graph_ipc(&CsrGraph::from_edges(Some(n), &edges, true)?, &prefix)?;
    let raw = |usable: usize| (usable * 5).div_ceil(4);
    let capacity = 4 << 20;
    let pool = ResourceBudget::new(
        "bfs",
        [(Host, raw(capacity)), (Resource::Scratch(0), 1 << 20)],
    );
    let planner = ExecutionPlanner::new(pool.clone());
    let graph = planner.import(
        GraphSource::Catalog(CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: n,
        }),
        LoadMode::Lazy,
        &Default::default(),
    )?;
    let base = pool.usage(Host)?.reserved_bytes;
    let opts = BatchOptions {
        engine: Some(Engine::Cpu),
        scratch_dir: Some(root.clone()),
        ..Default::default()
    };
    let job = || planner.ordered_bfs(&graph, 0, &opts);
    let mut flat = job()?;
    let mut paged = job()?;
    let mut denied = job()?;
    let binding = flat.plan.binding.clone();
    assert_eq!(flat.plan.edge_page_entries, None);
    let compete = |room: usize| pool.reserve(&[(Host, capacity - base - room)]);
    let floor = flat.plan.frontier_bytes;
    let busy = compete(floor)?;
    assert!(matches!(
        planner.execute_bfs(&graph, &mut denied, &opts, false),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(pool.usage(Host)?.reserved_bytes, capacity - floor);
    drop(busy);
    let busy = compete(floor + 4 * n + 65_536)?;
    let (Values::Flat(dist), work) = planner.execute_bfs(&graph, &mut flat, &opts, false)? else {
        panic!("distances should fit");
    };
    assert_eq!(binding, flat.plan.binding);
    assert_eq!(flat.plan.edge_page_entries, Some(2048));
    assert_eq!(work.edges_scanned, (n - 1) as u64);
    assert_eq!(work.chunks_read, 1);
    assert!(work.pages_read > 1);
    assert_eq!(dist[0], 0);
    assert!(dist[1..].iter().all(|&v| v == 1));
    drop(dist);
    let whole = graph.bfs_on(0, Engine::Cpu)?;
    assert_eq!(whole[n - 1], 1);
    assert_eq!(pool.usage(Host)?.reserved_bytes, capacity - floor - 65_536);
    let arrow = whole.into_arrow();
    let borrowed = arrow.slice(n - 1, 1);
    drop(arrow);
    assert_eq!(borrowed.value(0), 1);
    assert_eq!(pool.usage(Host)?.reserved_bytes, capacity - floor - 65_536);
    drop((borrowed, busy));
    let busy = compete(floor + 36_000)?;
    // A whole-column request cannot turn into a paged result.
    assert!(matches!(
        graph.bfs_on(0, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    let (Values::Paged(mut dist), work) = planner.execute_bfs(&graph, &mut paged, &opts, false)?
    else {
        panic!("expected a paged column");
    };
    assert_eq!(binding, paged.plan.binding);
    assert_eq!(paged.plan.storage, VertexStorage::Paged);
    assert!(paged.plan.peak_host_bytes <= floor + 36_000);
    assert_eq!(work.edges_scanned, (n - 1) as u64);
    assert_eq!(dist.output_page(0)?[0], 0);
    assert!(dist.output_page(32)?.iter().all(|&v| v == 1));
    drop((busy, dist));
    assert_eq!(pool.usage(Host)?.reserved_bytes, base);
    assert_eq!(pool.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    drop(graph);
    assert_eq!(pool.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    Ok(())
}
