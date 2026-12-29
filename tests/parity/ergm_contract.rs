//! Public statistical contracts independent of ERGM's internal data structures.
use tidegraph::{
    self as tg, Engine, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmSimulateOpts, ErgmTerm, Error,
    Result,
};

fn mple(ratio: usize) -> ErgmFitOpts {
    let mut opts = ErgmFitOpts::new(vec![ErgmTerm::Edges], ErgmMethod::Mple);
    opts.neg_sample_ratio = ratio;
    opts.l2_penalty = 1e-3;
    opts.seed = 77;
    opts
}

#[test]
fn explicit_sampling_is_stable_across_the_half_million_dyad_boundary() -> Result<()> {
    let rows: Vec<_> = (0..20).map(|u| (u, u + 1, 1.0)).collect();
    for nodes in [1000usize, 1001] {
        let graph = tg::import_edges(Some(nodes), &rows, false)?;
        let population = (nodes * (nodes - 1) / 2) as u64;
        for (ratio, expected, count) in [
            (0, "exact_mple", population),
            (1, "sampled_mple", 40),
            (10, "sampled_mple", 220),
            (30_000, "exact_mple", population),
        ] {
            let fit = graph.ergm_fit_on(&mple(ratio), Engine::Cpu)?;
            assert_eq!(fit.method_used, expected);
            assert_eq!(fit.evaluated_dyads, count);
            assert_eq!(fit.num_edges, 20);
            assert_eq!(fit.num_nodes, nodes);
        }
    }
    Ok(())
}

#[test]
fn model_projection_counts_dyads_without_mutating_the_source() -> Result<()> {
    let graph = tg::import_edges(
        Some(4),
        &[(0, 1, 1.), (0, 1, 2.), (1, 0, 3.), (1, 1, 4.), (1, 2, 5.)],
        false,
    )?;
    let original = graph.edge_counts();
    assert_eq!(
        (original.entries, original.logical, original.self_loops),
        (9, 5, 1)
    );
    let mut opts = mple(0);
    opts.l2_penalty = 0.;
    let fit = graph.ergm_fit_on(&opts, Engine::Cpu)?;
    assert_eq!(
        (fit.num_nodes, fit.num_edges, fit.evaluated_dyads),
        (4, 2, 6)
    );
    assert_eq!(fit.estimates[0].observed_stat, 2.);
    assert!((fit.estimates[0].theta - (2.0_f64 / 4.).ln()).abs() < 1e-7);
    assert_eq!(graph.edge_counts(), original);
    Ok(())
}

#[test]
fn terms_must_match_the_direction_of_the_model() -> Result<()> {
    for (directed, term) in [(false, ErgmTerm::Mutual), (true, ErgmTerm::TwoStar)] {
        let graph = tg::import_edges(Some(4), &[(0, 1, 1.), (1, 0, 1.)], directed)?;
        let mut opts = mple(0);
        opts.terms.push(term);
        assert!(matches!(
            graph.ergm_fit_on(&opts, Engine::Cpu),
            Err(Error::InvalidArgument(_))
        ));
    }
    Ok(())
}

#[test]
fn estimator_is_required_before_dispatch_and_sampling_is_opt_in() -> Result<()> {
    let graph = tg::import_edges(Some(3), &[(0, 1, 1.)], false)?;
    for invalid in [
        r#"{"terms":["edges"]}"#,
        r#"{"terms":["edges"],"method":"auto"}"#,
        r#"{"terms":["edges"],"method":"mple","neg_sample_ratio":-1}"#,
    ] {
        assert!(matches!(
            graph.ergm_fit_json(invalid, Engine::Gpu),
            Err(Error::InvalidArgument(_))
        ));
    }
    assert!(ErgmMethod::parse_str("auto").is_err());
    for method in ["mple", "mcmc_mle"] {
        let expected = ErgmMethod::parse_str(method)?;
        let opts: ErgmFitOpts = serde_json::from_value(serde_json::json!({
            "terms":["edges"], "method":method
        }))
        .expect("valid fit options");
        assert_eq!(opts.method, expected);
        assert_eq!(opts.neg_sample_ratio, 0);
        let rust_opts = ErgmFitOpts::new(vec![ErgmTerm::Edges], expected);
        assert_eq!(rust_opts.neg_sample_ratio, 0);
        let json = serde_json::to_string(&rust_opts).expect("fit options are serializable");
        let decoded: ErgmFitOpts = serde_json::from_str(&json).expect("round trip");
        assert_eq!(decoded.method, expected);
        assert_eq!(decoded.neg_sample_ratio, 0);
    }
    Ok(())
}

#[test]
fn json_defaults_match_typed_simulation_fit_and_gof() -> serde_json::Result<()> {
    let config = r#"{"terms":["edges"],"theta":[-0.5]}"#;
    let simulate: ErgmSimulateOpts = serde_json::from_str(config)?;
    let gof: ErgmGofOpts = serde_json::from_str(config)?;
    let fit: ErgmFitOpts = serde_json::from_str(r#"{"terms":["edges"],"method":"mple"}"#)?;
    assert_eq!(simulate.burn_in, 25_000);
    assert_eq!(gof.burn_in, 20_000);
    assert_eq!(fit.mcmc_burn_in, 20_000);
    assert_eq!(
        serde_json::to_value(simulate)?,
        serde_json::to_value(ErgmSimulateOpts::new(vec![ErgmTerm::Edges], vec![-0.5]))?
    );
    assert_eq!(
        serde_json::to_value(gof)?,
        serde_json::to_value(ErgmGofOpts::new(vec![ErgmTerm::Edges], vec![-0.5]))?
    );
    assert_eq!(
        serde_json::to_value(fit)?,
        serde_json::to_value(ErgmFitOpts::new(vec![ErgmTerm::Edges], ErgmMethod::Mple))?
    );
    Ok(())
}
