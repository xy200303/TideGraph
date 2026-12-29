use super::*;
use tg_core::{NeighborPolicy::Union, Resource::Host};

#[test]
fn merge_retains_live_pages_and_releases_scoring_to_another_job() -> Result<()> {
    let opts = BuildOpts::new(2, 0.)
        .with_neighbors(Union)
        .with_tile_nodes(128)
        .with_out_dir(std::env::temp_dir().join("unused-topk-output"));
    // Three 6 MiB input slots while scoring, none during the pair merge.
    let plan = TopKPlan::new(&opts, "test", 512, 6 << 20, false)?.finish_stages()?;
    let scoring = plan.scoring_host_bytes;
    let merge = plan.merge_peak(64)?;
    let freed = scoring.checked_sub(merge).ok_or_else(overflow)?;
    assert!(freed > 8 << 20);
    let budget = ResourceBudget::new(
        "phase-test",
        [
            (Host, (scoring * 5).div_ceil(4)),
            (Resource::Scratch(0), 64 << 20),
        ],
    );
    let mut first = plan.admit(&budget, &opts)?;
    assert_eq!(budget.usage(Host)?.reserved_bytes, scoring);
    assert!(matches!(
        budget.reserve(&[(Host, freed)]),
        Err(Error::BudgetExceeded { .. })
    ));
    first.admit_pairs(64, 0, &opts)?;
    assert_eq!(first.plan.peak_host_bytes, scoring);
    assert_eq!(first.plan.merge_host_bytes, merge);
    assert_eq!(budget.usage(Host)?.reserved_bytes, merge);
    let second = std::thread::scope(|s| {
        s.spawn(|| budget.reserve_measured(&[(Host, freed)], Headroom::measure_host))
            .join()
            .map_err(|_| Error::Internal("second task panicked".into()))?
    })?;
    assert!(matches!(
        budget.reserve(&[(Host, 1)]),
        Err(Error::BudgetExceeded { .. })
    ));
    drop(first);
    assert_eq!(budget.usage(Host)?.reserved_bytes, freed);
    drop(second);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    assert_eq!(budget.usage(Resource::Scratch(0))?.reserved_bytes, 0);
    Ok(())
}
