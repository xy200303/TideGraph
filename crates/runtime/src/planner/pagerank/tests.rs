use super::*;
use tg_backend::Engine;
use tg_core::{
    CancellationToken, CsrGraph, Resource::Host, ResourceBudget, artifact::staging_dir,
    export_graph_ipc,
};

#[test]
fn ppr_reuses_blocks_and_rejects_before_reading_when_short() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("example");
    let n = 4096;
    let graph = CsrGraph::from_edges(
        Some(n),
        &[(0, 1024, 1.), (1024, 2048, 1.), (2048, 0, 1.)],
        true,
    )?;
    export_graph_ipc(&graph, &prefix)?;
    let budget = ResourceBudget::new("worker", [(Host, 1 << 20)]);
    let disk = DiskGraphCatalog::scan_ipc(&prefix, 1024)?.retain_mount(
        budget.reserve(&[(Host, 1)])?,
        1,
        Arc::clone(&budget),
    )?;
    let needed = 1 + disk.single_window_bytes()? + 12 * n;
    let smallest = 1 + window(Some(&disk), 0)?.0 + 12 * n;
    let g = Graph::from_catalog(disk);
    let planner = ExecutionPlanner::new(Arc::clone(&budget));
    let params = PageRankParams {
        alpha: 0.5,
        max_iters: 4,
        tol_l1: 0.,
    };
    let options = BatchOptions {
        engine: Some(Engine::Cpu),
        ..Default::default()
    };
    let bind = || planner.bind_pagerank(&g, params, &options, None);
    let run =
        |job: &mut Bound| planner.execute_rank(&g, job, &CancellationToken::default(), Some(&[0]));
    let (Values::Flat(scores), work) = run(&mut bind()?)? else {
        panic!("expected full scores")
    };
    assert_eq!(
        (work.iterations, work.chunks_read, work.chunk_cache_hits),
        (4, 4, 12)
    );
    assert_eq!(
        (scores[0], scores[1024], scores[2048]),
        (0.5625, 0.3125, 0.125)
    );
    let mut job = bind()?;
    let binding = job.plan.binding.clone();
    let set = |bytes: usize| budget.set_limit(Host, Some((bytes * 5).div_ceil(4)));
    let ppr = || g.ppr_on(&[0], 0.5, 4, 0., Engine::Cpu);
    set(needed)?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, 1 + 4 * n);
    assert!(matches!(
        ppr(),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    let transferred = scores.into_vec();
    let (Values::Flat(single), work) = run(&mut bind()?)? else {
        panic!("expected full scores")
    };
    assert_eq!(single, transferred);
    assert_eq!(budget.usage(Host)?.resident_bytes, 1 + 4 * n);
    assert_eq!((work.chunks_read, work.chunk_cache_hits), (16, 0));
    drop(single);
    // A competing allocation changed the limit after planning. Only resize
    // the unopened input window. The registered implementation stays pinned.
    set(smallest)?;
    let (Values::Flat(small), work) = run(&mut job)? else {
        panic!("expected full scores")
    };
    assert_eq!(job.plan.binding, binding);
    assert_eq!(job.plan.edge_page_entries, Some(1));
    assert_eq!(job.plan.peak_host_bytes, smallest - 1);
    assert_eq!(work.chunk_cache_hits, 0);
    assert_eq!(small, transferred);
    drop(small);
    assert_eq!(ppr()?.scores, transferred);
    set(smallest - 1)?;
    assert!(matches!(
        ppr(),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, 1);
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    Ok(())
}
