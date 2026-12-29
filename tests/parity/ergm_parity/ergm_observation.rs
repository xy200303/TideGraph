//! Reference data is already projected. No runtime subgraph or mask helper is
//! used to construct the expected statistics.
use tg_core::artifact::staging_dir;
use tidegraph::{
    self as tg, Engine, ErgmFitOpts, ErgmGofOpts, ErgmMethod, ErgmTerm, Error, LoadMode, Result,
};

fn fit(values: &[f64], types: Option<Vec<u32>>) -> ErgmFitOpts {
    let mut opts = ErgmFitOpts::new(
        vec![
            ErgmTerm::Edges,
            ErgmTerm::NodeOutCov {
                name: None,
                values: values.to_vec(),
            },
            ErgmTerm::NodeInCov {
                name: None,
                values: values.to_vec(),
            },
            ErgmTerm::AbsDiff {
                name: None,
                values: values.to_vec(),
            },
            ErgmTerm::NodeMatch {
                name: None,
                values: types,
            },
        ],
        ErgmMethod::Mple,
    );
    opts.l2_penalty = 0.1;
    opts
}

fn gof(opts: &ErgmFitOpts) -> ErgmGofOpts {
    let mut samples = ErgmGofOpts::new(opts.terms.clone(), vec![0.; opts.terms.len()]);
    samples.nsim = 12;
    samples.burn_in = 20;
    samples.interval = 3;
    samples.mcmc_chains = 1;
    samples.seed = 42;
    samples
}

#[test]
fn noncontiguous_ids_and_node_types_match_an_independent_graph() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let ipc = root.join("network");
    let gar = root.join("graphar");
    let mut source = tg::import_edges(
        Some(5),
        &[(0, 1, 1.), (1, 2, 1.), (2, 0, 1.), (2, 3, 1.), (3, 4, 1.)],
        true,
    )?;
    source.set_node_types(&[(0, 9), (1, 9), (2, 9), (3, 11), (4, 11)])?;
    source.export_graphar(&gar, 2)?;
    source.export_ipc(&ipc)?;
    let observed = tg::import_edges(Some(4), &[(1, 0, 1.), (1, 2, 1.), (2, 3, 1.)], true)?;
    let reference = fit(&[2., 7., 13., 43.], Some(vec![9, 9, 11, 11]));
    let expected = observed.ergm_fit_on(&reference, Engine::Cpu)?;
    let bins = observed.ergm_gof_on(&gof(&reference), Engine::Cpu)?;
    let stats: Vec<_> = expected.estimates.iter().map(|e| e.observed_stat).collect();
    assert_eq!(stats, [3., 27., 58., 41., 2.]);
    let mask = tg::encode_roaring(&[4, 2, 3, 0, 2])?;
    for graph in [
        source,
        tg::import_ipc(&ipc, 2, LoadMode::Lazy)?,
        tg::import_graphar(&gar, LoadMode::Lazy)?,
    ] {
        for types in [Some(vec![9, 9, 9, 11, 11]), None] {
            let opts = fit(&[2., 99., 7., 13., 43.], types);
            let simulated = graph.ergm_gof_masked_on(gof(&opts), &mask, Engine::Cpu)?;
            let got = graph.ergm_fit_masked_on(opts, &mask, Engine::Cpu)?;
            assert_eq!(got, expected);
            assert_eq!(simulated, bins);
            assert_eq!(graph.num_nodes(), 5);
        }
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn invalid_observations_cannot_silently_select_another_population() -> Result<()> {
    let graph = tg::import_edges(Some(4), &[(0, 1, 1.), (1, 3, 1.)], true)?;
    let full = fit(&[1., 2., 3., 8.], Some(vec![1, 1, 2, 2]));
    let valid = tg::encode_roaring(&[0, 1, 3])?;
    let mut trailing = valid.clone();
    trailing.push(0);
    let rejects = |opts: ErgmFitOpts, mask: &[u8]| {
        assert!(matches!(
            graph.ergm_gof_masked_on(gof(&opts), mask, Engine::Cpu),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            graph.ergm_fit_masked_on(opts, mask, Engine::Cpu),
            Err(Error::InvalidArgument(_))
        ));
    };
    for mask in [
        vec![],
        tg::encode_roaring(&[])?,
        tg::encode_roaring(&[0, 1, 3, 4])?,
        tg::encode_roaring(&[0, 1, 2, 3, 4])?,
        trailing,
    ] {
        rejects(full.clone(), &mask);
    }
    rejects(fit(&[1., 2., 8.], Some(vec![1, 1, 2, 2])), &valid);
    rejects(fit(&[1., 2., 3., 8.], Some(vec![1, 1, 2])), &valid);
    rejects(fit(&[1., 2., f64::NAN, 8.], Some(vec![1, 1, 2, 2])), &valid);
    for term in [
        r#"{"term":"edges","values":[1]}"#,
        r#""edges:2""#,
        r#"{"term":"nodecov","values":[1,2],"value":[1]}"#,
    ] {
        assert!(serde_json::from_str::<ErgmTerm>(term).is_err(), "{term}");
    }
    Ok(())
}

#[test]
fn induced_topology_reuses_decoded_rows_and_releases_the_mount_budget() -> Result<()> {
    use tg_core::{DiskGraphCatalog, Resource::Host, ResourceBudget};
    let root = staging_dir(&std::env::temp_dir())?;
    let ipc = root.join("sparse");
    let graph = tg::import_edges(
        Some(8),
        &[(0, 2, 1.), (0, 7, 3.), (2, 6, 4.), (6, 0, 2.), (6, 7, 5.)],
        true,
    )?;
    graph.export_ipc(&ipc)?;
    {
        let budget = ResourceBudget::new("induced", [(Host, 1 << 20)]);
        let disk = DiskGraphCatalog::scan_ipc(&ipc, 2)?.retain_mount(
            budget.reserve(&[(Host, 8)])?,
            8,
            budget.clone(),
        )?;
        let ids = [0, 2, 6];
        for bad in [
            &[0, 0][..],
            &[2, 0],
            &[0, 8],
            &[],
            &[0, 1, 2, 3, 4, 5, 6, 7],
        ] {
            assert!(matches!(
                disk.project_induced_topology(bad, false),
                Err(Error::InvalidArgument(_))
            ));
        }
        let (retained, io) = disk.project_induced_topology(&ids, false)?;
        assert_eq!((io.reads, io.cache_hits), (3, 3));
        assert!(io.cache_peak_bytes > 0);
        let output = retained.estimated_heap_bytes();
        assert_eq!(budget.usage(Host)?.resident_bytes, 8 + output);
        let expected = retained.indices.clone();
        assert_eq!(expected, [1, 2, 0]);
        drop(retained);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 8);
        let minimum = 8 + output + disk.single_window_bytes()?;
        // Supply exactly enough after the configured 80% watermark.
        budget.set_limit(Host, Some((minimum * 5).div_ceil(4)))?;
        let (uncached, io) = disk.project_induced_topology(&ids, false)?;
        assert_eq!((io.reads, io.cache_hits, io.cache_peak_bytes), (6, 0, 0));
        assert_eq!(uncached.indices, expected);
        drop(uncached);
        budget.set_limit(Host, Some(((minimum - 1) * 5).div_ceil(4)))?;
        assert!(matches!(
            disk.project_induced_topology(&ids, false),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(budget.usage(Host)?.reserved_bytes, 8);
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}
