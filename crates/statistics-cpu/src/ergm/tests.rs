use super::design::Design;
use super::mple::{CACHE_DYAD_MATRIX_MAX_ROWS, fit_mple_with_cache};
use super::observation::SimpleErgmGraph;
use super::terms::{PreparedTerm, prepare_terms};
use tg_core::{CsrGraph, Result, Workspace, process_budget};
use tg_statistics::{ErgmFitOpts, ErgmMethod, ErgmTerm};

#[test]
fn cached_and_bounded_fits_share_the_objective_and_uncertainty() -> Result<()> {
    let ws = Workspace::new(process_budget());
    for directed in [false, true] {
        let graph = CsrGraph::from_edges(
            Some(12),
            &[
                (0, 1, 1.),
                (1, 0, 1.),
                (0, 2, 1.),
                (2, 1, 1.),
                (2, 4, 1.),
                (6, 8, 1.),
                (4, 4, 1.),
            ],
            directed,
        )?;
        let raw = vec![
            ErgmTerm::Edges,
            if directed {
                ErgmTerm::Mutual
            } else {
                ErgmTerm::TwoStar
            },
        ];
        let (terms, gwesp) = prepare_terms(&ws, &raw, 12, directed, None)?;
        let g = SimpleErgmGraph::from_csr(&graph, &ws, gwesp)?;
        let stats = g.observed_stats(&ws, &terms)?;
        let mut opts = ErgmFitOpts::new(raw.clone(), ErgmMethod::Mple);
        opts.l2_penalty = 0.1;
        opts.seed = 77;
        for ratio in [0, 1] {
            opts.neg_sample_ratio = ratio;
            for reps in [0, 4] {
                opts.bootstrap_reps = reps;
                let cached = fit_mple_with_cache(&ws, &g, &raw, &terms, &stats, &opts, 2048)?;
                let streamed = fit_mple_with_cache(&ws, &g, &raw, &terms, &stats, &opts, 0)?;
                assert_eq!(cached.evaluated_dyads, streamed.evaluated_dyads);
                assert_eq!(cached.method_used, streamed.method_used);
                assert!(cached.converged && streamed.converged);
                assert!((cached.log_likelihood - streamed.log_likelihood).abs() < 1e-7);
                for (a, b) in cached.estimates.iter().zip(&streamed.estimates) {
                    assert!((a.theta - b.theta).abs() < 1e-7);
                    assert!((a.std_error - b.std_error).abs() < 1e-7);
                }
                for (a, b) in cached.covariance.iter().zip(&streamed.covariance) {
                    assert!((a - b).abs() < 1e-7);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn full_design_over_cache_limit_has_no_dyad_or_feature_arrays() -> Result<()> {
    let ws = Workspace::new(process_budget());
    let graph = CsrGraph::from_edges(Some(2_001), &[(1, 2, 1.)], false)?;
    let g = SimpleErgmGraph::from_csr(&graph, &ws, false)?;
    let terms = [PreparedTerm::Edges];
    let design = Design::prepare(
        &g,
        &ws,
        &terms,
        true,
        2_000_999,
        42,
        CACHE_DYAD_MATRIX_MAX_ROWS,
    )?;
    assert!(matches!(design, Design::Full { .. }));
    assert_eq!(design.len(), 2_001_000);
    let counts = design.try_fold(
        &ws,
        || Ok((0u64, 0u64)),
        |(pairs, edges), d, x| {
            *pairs += 1;
            *edges += u64::from(d.is_edge);
            assert_eq!(x, [1.0]);
        },
        |(a, b), (c, d)| (a + c, b + d),
    )?;
    assert_eq!(counts, (2_001_000, 1));
    Ok(())
}
