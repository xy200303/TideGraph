use super::super::terms::prepare_terms;
use super::*;
use tg_core::process_budget;
use tg_statistics::ErgmTerm;

fn terms_for(directed: bool) -> Vec<ErgmTerm> {
    let values = vec![0.25, 1.25, 1.5, 2.0];
    let mut raw = vec![
        ErgmTerm::Edges,
        ErgmTerm::Triangles,
        ErgmTerm::Gwdegree { decay: 0.5 },
        ErgmTerm::Gwesp { decay: 0.5 },
        ErgmTerm::NodeMatch {
            name: None,
            values: Some(vec![0, 1, 1, 0]),
        },
        ErgmTerm::NodeCov {
            name: None,
            values: values.clone(),
        },
        ErgmTerm::AbsDiff {
            name: None,
            values: values.clone(),
        },
    ];
    if directed {
        raw.extend([
            ErgmTerm::Mutual,
            ErgmTerm::OutStar2,
            ErgmTerm::InStar2,
            ErgmTerm::TwoPath,
            ErgmTerm::CyclicTriads,
            ErgmTerm::NodeOutCov {
                name: None,
                values: values.clone(),
            },
            ErgmTerm::NodeInCov { name: None, values },
        ]);
    } else {
        raw.push(ErgmTerm::TwoStar);
    }
    raw
}

#[test]
fn every_toggle_matches_recount_and_preserves_edge_index() -> Result<()> {
    let ws = Workspace::new(process_budget());
    for directed in [false, true] {
        let raw = terms_for(directed);
        let (terms, _) = prepare_terms(&ws, &raw, 4, directed, None)?;
        let mut chain = DynamicErgmGraph::empty(&ws, 4, directed, 0)?;
        let mut delta = vec![0.; terms.len()];
        let pairs: Vec<_> = (0u32..4)
            .flat_map(|u| (0u32..4).map(move |v| (u, v)))
            .filter(|&(u, v)| u != v && (directed || u < v))
            .collect();
        for step in 1..=(1usize << pairs.len()) {
            let index = if step == 1usize << pairs.len() {
                pairs.len() - 1
            } else {
                step.trailing_zeros() as usize
            };
            let (u, v) = pairs[index];
            let remove = chain.has_canonical_edge(u, v);
            let before = chain.compute_full_stats(&terms);
            chain.eval_change_stats(&terms, u as usize, v as usize, remove, &mut delta);
            if remove {
                chain.remove_canonical_edge(u, v);
            } else {
                chain.insert_canonical_edge(u, v)?;
            }
            let after = chain.compute_full_stats(&terms);
            for (k, term) in raw.iter().enumerate() {
                let expected = if remove {
                    before[k] - after[k]
                } else {
                    after[k] - before[k]
                };
                assert!(
                    (expected - delta[k]).abs() < 1e-10,
                    "{term:?} directed={directed}, step={step}, expected={expected}, delta={}",
                    delta[k]
                );
            }
            assert_eq!(chain.edge_index.len(), chain.active_edges.len());
            for (i, edge) in chain.active_edges.iter().enumerate() {
                assert_eq!(chain.edge_index.get(edge), Some(&i));
            }
        }
        assert!(chain.active_edges.is_empty());
    }
    Ok(())
}

#[test]
fn rejected_additions_and_deletions_do_not_mutate_the_chain() -> Result<()> {
    let ws = Workspace::new(process_budget());
    for directed in [false, true] {
        for dense in [false, true] {
            let mut chain = DynamicErgmGraph::empty(&ws, 4, directed, 0)?;
            if dense {
                for u in 0..4 {
                    for v in 0..4 {
                        if u != v && (directed || u < v) {
                            chain.insert_canonical_edge(u, v)?;
                        }
                    }
                }
            }
            let terms = [PreparedTerm::Edges];
            let mut stats = chain.compute_full_stats(&terms);
            let before = stats.clone();
            let out = chain.out_nbrs.clone();
            let incoming = chain.in_nbrs.clone();
            let active = chain.active_edges.as_slice().to_vec();
            let index = chain.edge_index.clone();
            let theta = if dense { 1e6 } else { -1e6 };
            chain.run_tnt_steps(
                &ws,
                &terms,
                &[theta],
                128,
                &mut stats,
                &mut [0.],
                &mut FastRng::from_seed(77, 1),
            )?;
            assert_eq!(stats, before);
            assert_eq!(chain.out_nbrs, out);
            assert_eq!(chain.in_nbrs, incoming);
            assert_eq!(chain.active_edges.as_slice(), active.as_slice());
            assert_eq!(chain.edge_index, index);
        }
    }
    Ok(())
}
